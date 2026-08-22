package com.dristi.examwatch

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.dristi.examwatch.camera.FrameConverter
import com.dristi.examwatch.databinding.ActivityMainBinding
import com.dristi.examwatch.infer.OnnxPoseEngine
import com.dristi.examwatch.infer.PoseEngine
import com.dristi.examwatch.logic.BoxTracker
import com.dristi.examwatch.logic.HeadDirection
import com.dristi.examwatch.logic.HeadTracker
import com.dristi.examwatch.ui.OverlayView
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Real-time on-device person detection + body pose + head-direction overlay.
 *
 * Threading, which is most of what this class is actually about:
 *   - CameraX delivers frames on [analysisExecutor], a DEDICATED SINGLE thread. All
 *     conversion and inference happens there; the main thread only ever receives a
 *     finished immutable [OverlayView.Overlay] snapshot.
 *   - `STRATEGY_KEEP_ONLY_LATEST` means CameraX DROPS frames while we are busy rather
 *     than queueing them. That is the point: a queue makes the overlay lag behind the
 *     preview by however long the backlog is, which looks broken even at a decent FPS.
 *   - Every [ImageProxy] is closed in a `finally`. Miss one and the pipeline stalls
 *     after about three frames when the image reader runs out of buffers.
 */
class MainActivity : AppCompatActivity() {

    private companion object {
        const val TAG = "ExamWatch"

        /**
         * Both use cases are pinned to 4:3 so the preview's aspect ratio cannot silently
         * disagree with the analysed frame's. A mismatch here is invisible in code review
         * and shows up as boxes that are offset or scaled slightly wrong.
         */
        val ASPECT = AspectRatio.RATIO_4_3
    }

    private lateinit var binding: ActivityMainBinding

    private var cameraProvider: ProcessCameraProvider? = null

    // Written on the main thread (camera flip), read on the analysis thread to decide
    // whether to mirror. @Volatile so the analysis thread cannot see a stale value and
    // mirror a frame the wrong way for an unbounded number of frames.
    @Volatile
    private var lensFacing = CameraSelector.LENS_FACING_BACK

    // Single-thread executor: inference is serialised by construction, so the engine
    // and all tracker state below need no locking.
    private lateinit var analysisExecutor: ExecutorService

    private val converter = FrameConverter()
    private var engine: PoseEngine? = null
    private val engineFailed = AtomicBoolean(false)

    // Tracker state. Touched ONLY from analysisExecutor.
    private val boxTracker = BoxTracker()
    private val headTracker = HeadTracker()

    // FPS, measured as an EMA over inter-frame intervals so it does not jitter wildly.
    private var lastFrameNs = 0L
    private var fpsEma = 0f

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            showPermissionPanel(false)
            startCamera()
        } else {
            // Explicitly NOT a crash: show a clear, actionable message.
            showPermissionPanel(true, getString(R.string.perm_denied))
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        analysisExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "examwatch-infer").apply { priority = Thread.NORM_PRIORITY + 1 }
        }

        binding.switchButton.setOnClickListener { toggleCamera() }
        binding.permissionButton.setOnClickListener {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
        binding.statusText.text = getString(R.string.status_loading)

        if (hasCameraPermission()) {
            showPermissionPanel(false)
            startCamera()
        } else {
            showPermissionPanel(true, getString(R.string.perm_rationale))
        }
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED

    private fun showPermissionPanel(show: Boolean, message: String? = null) {
        binding.permissionPanel.visibility = if (show) View.VISIBLE else View.GONE
        if (message != null) binding.permissionText.text = message
    }

    // =====================================================================
    // CameraX wiring
    // =====================================================================

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                cameraProvider = future.get()
                bindUseCases()
            } catch (t: Throwable) {
                Log.e(TAG, "camera provider failed", t)
                binding.statusText.text = "Camera init failed: ${t.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindUseCases() {
        val provider = cameraProvider ?: return

        val resolution = ResolutionSelector.Builder()
            .setAspectRatioStrategy(
                if (ASPECT == AspectRatio.RATIO_4_3) AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
                else AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY,
            )
            .build()

        val preview = Preview.Builder()
            .setResolutionSelector(resolution)
            .build()
            .also { it.setSurfaceProvider(binding.previewView.surfaceProvider) }

        val analysis = ImageAnalysis.Builder()
            .setResolutionSelector(resolution)
            // Drop frames instead of queueing them -- see the class doc.
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            // RGBA_8888 lets CameraX do the YUV->RGB conversion in native code, which
            // avoids a hand-written plane/stride conversion (the usual source of green
            // or skewed frames). FrameConverter still has a stride-correct YUV fallback
            // for devices that refuse this.
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        analysis.setAnalyzer(analysisExecutor) { image -> onFrame(image) }

        val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()

        try {
            provider.unbindAll()
            provider.bindToLifecycle(this, selector, preview, analysis)
        } catch (t: Throwable) {
            Log.e(TAG, "bindToLifecycle failed", t)
            binding.statusText.text = "Camera bind failed: ${t.message}"
        }
    }

    private fun toggleCamera() {
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
            CameraSelector.LENS_FACING_FRONT
        } else {
            CameraSelector.LENS_FACING_BACK
        }
        // Identities and yaw history belong to the old view of the scene; carrying them
        // across a lens flip would produce bogus "sustained turn" flags on frame one.
        analysisExecutor.execute {
            boxTracker.reset()
            headTracker.reset()
        }
        binding.overlayView.clear()
        bindUseCases()
    }

    // =====================================================================
    // Per-frame pipeline -- runs on analysisExecutor, never the main thread
    // =====================================================================

    private fun onFrame(image: ImageProxy) {
        try {
            if (engineFailed.get()) return

            val eng = engine ?: run {
                try {
                    OnnxPoseEngine.create(this).also { engine = it }
                } catch (t: Throwable) {
                    // One clear message, then stop trying: retrying every frame would
                    // spam the log and hide the real cause.
                    engineFailed.set(true)
                    Log.e(TAG, "engine init failed", t)
                    runOnUiThread {
                        binding.statusText.text = "Model load failed: ${t.message}"
                        Toast.makeText(this, "Model load failed: ${t.message}", Toast.LENGTH_LONG)
                            .show()
                    }
                    return
                }
            }

            val mirror = lensFacing == CameraSelector.LENS_FACING_FRONT
            val frame = converter.toUprightRgb(image, mirror)
            val result = eng.analyze(frame)

            // Timestamp for the sustained-turn clock. Wall-clock seconds from the
            // monotonic nano clock; using frame indices instead would make HOLD_S
            // depend on FPS, which is exactly the bug HeadTracker exists to avoid.
            val nowNs = System.nanoTime()
            val tSec = nowNs / 1_000_000_000.0f

            val ids = boxTracker.assign(result.persons.map { it.box })
            val items = ArrayList<OverlayView.Item>(result.persons.size)
            for (i in result.persons.indices) {
                val p = result.persons[i]
                val head = HeadDirection.compute(p.kpX, p.kpY, p.kpScore)
                val state = headTracker.update(ids[i], tSec, head)
                items.add(
                    OverlayView.Item(
                        id = ids[i],
                        box = p.box,
                        kpX = p.kpX,
                        kpY = p.kpY,
                        kpScore = p.kpScore,
                        head = head,
                        sustained = state.sustained,
                        holdS = state.holdS,
                    ),
                )
            }
            headTracker.evictStale(tSec)

            // FPS from inter-frame intervals, EMA-smoothed. This measures END-TO-END
            // throughput including dropped frames, which is the honest number for a
            // real-time claim -- not 1000/inference_ms.
            if (lastFrameNs != 0L) {
                val dt = (nowNs - lastFrameNs) / 1_000_000_000.0f
                if (dt > 0f) {
                    val inst = 1f / dt
                    fpsEma = if (fpsEma == 0f) inst else fpsEma * 0.8f + inst * 0.2f
                }
            }
            lastFrameNs = nowNs

            val snapshot = OverlayView.Overlay(
                items = items,
                srcWidth = result.srcWidth,
                srcHeight = result.srcHeight,
                fps = fpsEma,
                detectMs = result.detectMs,
                poseMs = result.poseMs,
                engineInfo = eng.description,
            )
            runOnUiThread {
                binding.overlayView.submit(snapshot)
                binding.statusText.text =
                    "%.1f fps  det %d ms  pose %d ms  n=%d"
                        .format(fpsEma, result.detectMs, result.poseMs, items.size)
            }
        } catch (t: Throwable) {
            // A single bad frame must not kill the pipeline.
            Log.e(TAG, "frame failed", t)
        } finally {
            // MUST happen on every path. Without it the image reader exhausts its
            // buffers after a couple of frames and analysis silently stops.
            image.close()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        // Close the engine on the thread that used it, then shut the executor down.
        analysisExecutor.execute { runCatching { engine?.close() } }
        analysisExecutor.shutdown()
        cameraProvider?.unbindAll()
    }
}
