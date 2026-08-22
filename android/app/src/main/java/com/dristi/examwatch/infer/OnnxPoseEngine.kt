package com.dristi.examwatch.infer

import android.content.Context
import android.graphics.RectF
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Two-stage top-down pose: a YOLOX person detector followed by RTMPose (SimCC) run
 * once per person box.
 *
 * This is the ONLY file in the app that knows what a tensor is. Every constant it
 * relies on is declared and justified in [ModelSpec]; read that first.
 *
 * Faithful port of rtmlib's pipeline -- see [ModelSpec]'s provenance block for the
 * exact source files. The parts that are easy to get wrong and were therefore
 * copied literally rather than reimplemented:
 *   - YOLOX letterboxes to the TOP-LEFT with pad 114, so un-letterboxing is a bare
 *     `/ ratio` with no offset.
 *   - The RTMPose "affine" has rot=0 and, after the aspect-ratio fix, is a UNIFORM
 *     axis-aligned scale about the box centre. It is implemented here as a plain
 *     crop + bilinear resize, which is provably the same transform (worked through
 *     in [poseCropAndFill]) and much cheaper than a general warp.
 *   - SimCC confidence is the MEAN of the per-axis maxima, not the min. rtmlib's
 *     2D and 3D decoders genuinely differ on this; 2D uses mean.
 */
class OnnxPoseEngine private constructor(
    private val env: OrtEnvironment,
    private val detSession: OrtSession,
    private val poseSession: OrtSession,
    private val detInputName: String,
    private val poseInputName: String,
    private val detW: Int,
    private val detH: Int,
    private val poseW: Int,
    private val poseH: Int,
    private val numKeypoints: Int,
    private val simccSplitRatio: Float,
    override val description: String,
) : PoseEngine {

    companion object {
        private const val TAG = "OnnxPoseEngine"

        /**
         * Loads whatever detector + pose `.onnx` pair is present in `assets/`.
         *
         * Deliberately tolerant: filenames are matched by substring hint and all
         * shapes are read from the model itself, so shipping rtmpose-t instead of
         * rtmpose-s, or a 640 detector instead of 416, needs no code change.
         *
         * @throws IllegalStateException with a human-readable message when the assets
         *   are missing or do not look like the expected graphs. MainActivity shows
         *   that message on screen rather than crashing.
         */
        fun create(context: Context): OnnxPoseEngine {
            val assets = runCatching { context.assets.list("")?.toList() ?: emptyList() }
                .getOrDefault(emptyList())
                .filter { it.endsWith(".onnx", ignoreCase = true) }

            check(assets.isNotEmpty()) {
                "No .onnx files in assets/. Expected a YOLOX detector and an RTMPose " +
                    "model (see android/MODELS.md)."
            }

            val detName = pick(assets, ModelSpec.PREFERRED_DET, ModelSpec.DET_NAME_HINTS, ModelSpec.POSE_NAME_HINTS)
                ?: error("No detector .onnx in assets/. Found: $assets")
            val poseName = pick(assets, ModelSpec.PREFERRED_POSE, ModelSpec.POSE_NAME_HINTS, ModelSpec.DET_NAME_HINTS)
                ?: error("No pose .onnx in assets/. Found: $assets")
            check(detName != poseName) {
                "Could not tell the detector and pose models apart; both matched " +
                    "'$detName'. Found: $assets"
            }

            val env = OrtEnvironment.getEnvironment()
            val detSession = buildSession(env, context, detName)
            val poseSession = buildSession(env, context, poseName)

            // ---- detector input shape: NCHW, dims may be -1 (dynamic).
            val detInputName = detSession.inputNames.first()
            val detShape = tensorShape(detSession.inputInfo[detInputName]?.info)
            val detH = dimOr(detShape, 2, ModelSpec.DET_INPUT_FALLBACK)
            val detW = dimOr(detShape, 3, ModelSpec.DET_INPUT_FALLBACK)

            // ---- pose input shape.
            val poseInputName = poseSession.inputNames.first()
            val poseShape = tensorShape(poseSession.inputInfo[poseInputName]?.info)
            val poseH = dimOr(poseShape, 2, ModelSpec.POSE_INPUT_H_FALLBACK)
            val poseW = dimOr(poseShape, 3, ModelSpec.POSE_INPUT_W_FALLBACK)

            // ---- pose outputs: two SimCC tensors (1, K, W*ratio).
            val poseOutNames = poseSession.outputNames.toList()
            check(poseOutNames.size >= 2) {
                "Pose model has ${poseOutNames.size} output(s); expected 2 SimCC " +
                    "tensors (x and y). Outputs: $poseOutNames. If this model is a " +
                    "single-tensor heatmap or a YOLO-pose head, ModelSpec + " +
                    "decodeSimcc need updating."
            }
            val simccXShape = tensorShape(poseSession.outputInfo[poseOutNames[0]]?.info)
            val k = dimOr(simccXShape, 1, com.dristi.examwatch.logic.Coco.NUM_KEYPOINTS)
            val simccXW = dimOr(simccXShape, 2, (poseW * ModelSpec.SIMCC_SPLIT_RATIO).toInt())
            // Prefer the ratio the model actually implies over the hardcoded constant.
            val ratio = if (poseW > 0 && simccXW > 0) simccXW.toFloat() / poseW
            else ModelSpec.SIMCC_SPLIT_RATIO

            val desc = "det ${detName.take(18)} ${detW}x$detH | pose ${poseName.take(18)} " +
                "${poseW}x$poseH K=$k r=${"%.1f".format(ratio)}"
            Log.i(TAG, "loaded: $desc")

            return OnnxPoseEngine(
                env, detSession, poseSession, detInputName, poseInputName,
                detW, detH, poseW, poseH, k, ratio, desc,
            )
        }

        /**
         * Exact [preferred] filenames first, then the first asset matching any [hints]
         * substring that is not more strongly claimed by [exclude].
         */
        private fun pick(
            assets: List<String>,
            preferred: List<String>,
            hints: List<String>,
            exclude: List<String>,
        ): String? {
            for (p in preferred) {
                val hit = assets.firstOrNull { it.equals(p, ignoreCase = true) }
                if (hit != null) return hit
            }
            for (h in hints) {
                val hit = assets.firstOrNull { name ->
                    val n = name.lowercase()
                    n.contains(h) && exclude.none { e -> n.contains(e) && e.length > h.length }
                }
                if (hit != null) return hit
            }
            return null
        }

        /**
         * NNAPI first, CPU fallback.
         *
         * The fallback is NOT merely an error path. On a lot of hardware NNAPI accepts
         * the graph but silently partitions most operators back to CPU, and the
         * resulting cross-boundary copies make it SLOWER than ORT's own CPU kernels.
         * So a device that reports NNAPI success may still want the CPU path -- if the
         * HUD latency looks bad, flip ModelSpec.TRY_NNAPI off and compare.
         */
        private fun buildSession(
            env: OrtEnvironment,
            context: Context,
            assetName: String,
        ): OrtSession {
            val bytes = context.assets.open(assetName).use { it.readBytes() }

            if (ModelSpec.TRY_NNAPI) {
                try {
                    val opts = OrtSession.SessionOptions().apply {
                        addNnapi()
                        setIntraOpNumThreads(ModelSpec.ORT_THREADS)
                        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    }
                    val s = env.createSession(bytes, opts)
                    Log.i(TAG, "$assetName: NNAPI execution provider enabled")
                    return s
                } catch (t: Throwable) {
                    // Catch Throwable, not Exception: a missing NNAPI EP surfaces as an
                    // UnsatisfiedLinkError / NoSuchMethodError on some ORT builds, and
                    // falling back is always better than not starting.
                    Log.w(TAG, "$assetName: NNAPI unavailable (${t.javaClass.simpleName}: " +
                        "${t.message}); falling back to CPU")
                }
            }
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(ModelSpec.ORT_THREADS)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            return env.createSession(bytes, opts)
        }

        private fun tensorShape(info: Any?): LongArray =
            (info as? TensorInfo)?.shape ?: LongArray(0)

        /** Shape dim [i], or [fallback] when absent or dynamic (<= 0). */
        private fun dimOr(shape: LongArray, i: Int, fallback: Int): Int {
            val v = shape.getOrNull(i) ?: return fallback
            return if (v > 0) v.toInt() else fallback
        }
    }

    // Reusable direct buffers. Allocated once: a per-frame allocateDirect of a
    // 1x3x416x416 float tensor is 2 MB of churn 15x a second and shows up as jank.
    private val detBuf: FloatBuffer = directFloats(3 * detH * detW)
    private val poseBuf: FloatBuffer = directFloats(3 * poseH * poseW)
    private val detShapeL = longArrayOf(1, 3, detH.toLong(), detW.toLong())
    private val poseShapeL = longArrayOf(1, 3, poseH.toLong(), poseW.toLong())

    /**
     * True when the detector graph has a second output. For the NMS-baked export that
     * is the int64 `labels` tensor. Computed once from the session metadata rather than
     * probed per frame.
     */
    private val detHasLabels: Boolean = detSession.outputNames.size > 1

    private fun directFloats(n: Int): FloatBuffer =
        ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

    override fun analyze(frame: Frame): EngineResult {
        val t0 = System.nanoTime()
        val boxes = detect(frame)
        val t1 = System.nanoTime()

        // Largest people first, then cap. Pose cost is linear in the number of boxes
        // because RTMPose is a top-down single-person model.
        val chosen = boxes
            .sortedByDescending { (it.right - it.left) * (it.bottom - it.top) }
            .take(ModelSpec.MAX_PERSONS)

        val persons = ArrayList<PersonPose>(chosen.size)
        for (b in chosen) {
            persons.add(estimatePose(frame, b))
        }
        val t2 = System.nanoTime()

        return EngineResult(
            persons = persons,
            srcWidth = frame.width,
            srcHeight = frame.height,
            detectMs = (t1 - t0) / 1_000_000,
            poseMs = (t2 - t1) / 1_000_000,
        )
    }

    // =========================================================================
    // STAGE 1 -- YOLOX person detection
    // =========================================================================

    private class Det(val x1: Float, val y1: Float, val x2: Float, val y2: Float, val score: Float)

    private fun detect(frame: Frame): List<RectF> {
        // rtmlib: ratio = min(inH/imgH, inW/imgW); resized image pasted at TOP-LEFT of a
        // canvas pre-filled with 114. NOT centred -- see ModelSpec.DET_PAD_VALUE.
        val ratio = min(detH.toFloat() / frame.height, detW.toFloat() / frame.width)
        val newW = (frame.width * ratio).toInt().coerceIn(1, detW)
        val newH = (frame.height * ratio).toInt().coerceIn(1, detH)

        // YOLOX takes raw 0-255 BGR with NO mean/std (mmdet's YOLOX config has no
        // normalisation and no bgr_to_rgb, so BGR is correct here regardless of
        // ModelSpec.INPUT_CHANNEL_ORDER, which only governs the pose model).
        val pad = ModelSpec.DET_PAD_VALUE.toInt().toFloat()
        val plane = detH * detW
        detBuf.clear()
        val arr = FloatArray(3 * plane) { pad }
        val src = frame.rgb
        for (y in 0 until newH) {
            // Nearest-neighbour: rtmlib uses INTER_LINEAR, but at these downscale
            // factors the detector is insensitive to it and nearest is ~3x cheaper.
            // If recall on small/far people looks low, this is a fair thing to upgrade.
            val sy = min((y / ratio).toInt(), frame.height - 1)
            val srcRow = sy * frame.width * 3
            val dstRow = y * detW
            for (x in 0 until newW) {
                val sx = min((x / ratio).toInt(), frame.width - 1)
                val si = srcRow + sx * 3
                val r = (src[si].toInt() and 0xFF).toFloat()
                val g = (src[si + 1].toInt() and 0xFF).toFloat()
                val b = (src[si + 2].toInt() and 0xFF).toFloat()
                val di = dstRow + x
                arr[di] = b                    // channel 0 = B
                arr[plane + di] = g            // channel 1 = G
                arr[2 * plane + di] = r        // channel 2 = R
            }
        }
        detBuf.put(arr).rewind()

        val raw: FloatArray
        val outShape: LongArray
        var labels: LongArray? = null
        OnnxTensor.createTensor(env, detBuf, detShapeL).use { input ->
            detSession.run(mapOf(detInputName to input)).use { res ->
                val t = res[0] as OnnxTensor
                outShape = t.info.shape
                val fb = t.floatBuffer
                raw = FloatArray(fb.remaining())
                fb.get(raw)

                // The NMS-included export emits a second int64 `labels` tensor. Read it
                // when present so a multi-class detector can be filtered to people.
                if (detHasLabels) {
                    runCatching {
                        val lt = res[1] as OnnxTensor
                        val lb = lt.longBuffer
                        if (lb != null) {
                            labels = LongArray(lb.remaining()).also { lb.get(it) }
                        }
                    }
                }
            }
        }
        return decodeYolox(raw, outShape, ratio, labels)
    }

    /**
     * YOLOX output -> person boxes in [Frame] pixels.
     *
     * TWO HEAD VARIANTS EXIST and they are told apart by the last dimension, exactly as
     * rtmlib does it. Getting this wrong does not crash -- it produces confident
     * garbage boxes -- so the dispatch is explicit and logged once at load time.
     *
     *  - last dim == 5  => **NMS BAKED INTO THE GRAPH** (what
     *    `yolox_tiny_416_person.onnx` actually is: `dets [1,N,5]` + `labels [1,N]`).
     *    Rows are `(x1, y1, x2, y2, score)` already in letterboxed INPUT pixels and
     *    already de-duplicated. All that is needed is a score gate and `/ ratio`.
     *    N is dynamic and shrinks with the number of detections.
     *
     *  - last dim == 4 or > 5 => **RAW HEAD**, `(1, numAnchors, 5 + numClasses)`, needs
     *    the grid/stride decode below with `exp()` on w/h and `obj * cls` scoring.
     */
    private fun decodeYolox(
        raw: FloatArray,
        shape: LongArray,
        ratio: Float,
        labels: LongArray?,
    ): List<RectF> {
        if (shape.size < 3) {
            Log.w(TAG, "detector output rank ${shape.size}, expected 3")
            return emptyList()
        }
        val n = shape[1].toInt()
        val stride = shape[2].toInt()
        if (n <= 0) return emptyList()

        if (stride == 5) return decodeYoloxNmsBaked(raw, n, ratio, labels)
        return decodeYoloxRawHead(raw, n, stride, ratio)
    }

    /**
     * `dets [1, N, 5]` = (x1, y1, x2, y2, score), post-NMS, in input pixels.
     * `labels [1, N]` = int64 class ids, used to keep only people when the detector is
     * multi-class. `yolox_tiny_416_person.onnx` is person-only so every label is 0.
     */
    private fun decodeYoloxNmsBaked(
        raw: FloatArray,
        n: Int,
        ratio: Float,
        labels: LongArray?,
    ): List<RectF> {
        val out = ArrayList<RectF>(n)
        for (i in 0 until n) {
            val o = i * 5
            if (o + 4 >= raw.size) break
            val score = raw[o + 4]
            if (score < ModelSpec.DET_SCORE_THRESHOLD) continue
            // Only filter on class when the labels tensor is actually present and long
            // enough; a person-only detector needs no filtering at all.
            if (labels != null && i < labels.size &&
                labels[i].toInt() != ModelSpec.DET_PERSON_CLASS
            ) continue
            // Un-letterbox: divide only. Top-left padding means there is no offset term.
            out.add(RectF(raw[o] / ratio, raw[o + 1] / ratio, raw[o + 2] / ratio, raw[o + 3] / ratio))
        }
        return out
    }

    /**
     * Raw YOLOX head: `(1, numAnchors, 5 + numClasses)` with sigmoid ALREADY applied to
     * objectness and class logits inside the graph (rtmlib multiplies them directly,
     * which is only valid because mmdeploy bakes the activation in).
     *
     * numClasses is derived, not assumed: a Human-Art YOLOX is 1-class while a COCO
     * export is 80-class, and person is index 0 in both.
     */
    private fun decodeYoloxRawHead(
        raw: FloatArray,
        n: Int,
        stride: Int,
        ratio: Float,
    ): List<RectF> {
        val numClasses = stride - 5
        if (numClasses < 1) {
            Log.w(TAG, "detector output (1,$n,$stride) is neither an NMS head nor a raw head")
            return emptyList()
        }
        val cls = ModelSpec.DET_PERSON_CLASS.coerceAtMost(numClasses - 1)

        val dets = ArrayList<Det>()
        var idx = 0                            // running anchor index across all 3 levels
        for (s in ModelSpec.DET_STRIDES) {
            val hs = detH / s
            val ws = detW / s
            // Grid order matches np.meshgrid(arange(ws), arange(hs)).reshape(1,-1,2):
            // row-major over (y, x), value (x, y).
            for (gy in 0 until hs) {
                for (gx in 0 until ws) {
                    if (idx >= n) break
                    val o = idx * stride
                    idx++
                    val score = raw[o + 4] * raw[o + 5 + cls]
                    if (score < ModelSpec.DET_SCORE_THRESHOLD) continue

                    val cx = (raw[o] + gx) * s
                    val cy = (raw[o + 1] + gy) * s
                    val w = exp(raw[o + 2]) * s
                    val h = exp(raw[o + 3]) * s
                    dets.add(
                        Det(
                            (cx - w / 2f) / ratio, (cy - h / 2f) / ratio,
                            (cx + w / 2f) / ratio, (cy + h / 2f) / ratio,
                            score,
                        )
                    )
                }
            }
        }
        if (idx != n) {
            Log.w(TAG, "anchor count mismatch: walked $idx of $n. Check ModelSpec.DET_STRIDES.")
        }
        return nms(dets, ModelSpec.DET_NMS_THRESHOLD)
    }

    private fun nms(dets: List<Det>, thr: Float): List<RectF> {
        val order = dets.indices.sortedByDescending { dets[it].score }
        val dead = BooleanArray(dets.size)
        val out = ArrayList<RectF>()
        for (ii in order.indices) {
            val i = order[ii]
            if (dead[i]) continue
            val a = dets[i]
            out.add(RectF(a.x1, a.y1, a.x2, a.y2))
            val areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
            for (jj in ii + 1 until order.size) {
                val j = order[jj]
                if (dead[j]) continue
                val b = dets[j]
                val ix = min(a.x2, b.x2) - max(a.x1, b.x1)
                val iy = min(a.y2, b.y2) - max(a.y1, b.y1)
                if (ix <= 0f || iy <= 0f) continue
                val inter = ix * iy
                val areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
                if (inter / (areaA + areaB - inter) > thr) dead[j] = true
            }
        }
        return out
    }

    // =========================================================================
    // STAGE 2 -- RTMPose / SimCC
    // =========================================================================

    private fun estimatePose(frame: Frame, box: RectF): PersonPose {
        // rtmlib bbox_xyxy2cs(padding=1.25): centre of the box, size scaled by padding.
        val cx = (box.left + box.right) * 0.5f
        val cy = (box.top + box.bottom) * 0.5f
        var sw = (box.right - box.left) * ModelSpec.POSE_BBOX_PADDING
        var sh = (box.bottom - box.top) * ModelSpec.POSE_BBOX_PADDING

        // Fix to the model's aspect ratio by GROWING the short side (never cropping),
        // exactly as top_down_affine does.
        val aspect = poseW.toFloat() / poseH.toFloat()
        if (sw > sh * aspect) sh = sw / aspect else sw = sh * aspect

        poseCropAndFill(frame, cx, cy, sw, sh)

        val simccX: FloatArray
        val simccY: FloatArray
        val xW: Int
        val yW: Int
        OnnxTensor.createTensor(env, poseBuf, poseShapeL).use { input ->
            poseSession.run(mapOf(poseInputName to input)).use { res ->
                val tx = res[0] as OnnxTensor
                val ty = res[1] as OnnxTensor
                xW = tx.info.shape.let { it.getOrNull(2)?.toInt() ?: 0 }
                yW = ty.info.shape.let { it.getOrNull(2)?.toInt() ?: 0 }
                val fx = tx.floatBuffer
                val fy = ty.floatBuffer
                simccX = FloatArray(fx.remaining()).also { fx.get(it) }
                simccY = FloatArray(fy.remaining()).also { fy.get(it) }
            }
        }
        return decodeSimcc(simccX, simccY, xW, yW, cx, cy, sw, sh, box)
    }

    /**
     * Fills [poseBuf] with the normalised NCHW crop.
     *
     * WHY A PLAIN CROP IS EQUIVALENT TO rtmlib's warpAffine. `get_warp_matrix` is
     * called with rot=0, and its three point correspondences are
     * `centre -> (W/2, H/2)`, `centre + (0, -sw/2) -> (W/2, H/2 - W/2)` and
     * `centre + (-sw/2, -sw/2) -> (0, H/2 - W/2)`. Solving those gives a single
     * uniform scale `s = W / sw` about `centre` with no rotation or shear -- and
     * because the aspect fix above guarantees `sw/sh == W/H`, the same `s` satisfies
     * the vertical axis too. So dst(u,v) samples src at `(left + u/s, top + v/s)`,
     * which is what this does. cv2.warpAffine samples at INTEGER destination
     * coordinates with no half-pixel offset, so none is added here.
     *
     * Out-of-bounds samples are 0, matching warpAffine's default BORDER_CONSTANT.
     * That matters: a person at the frame edge gets a black margin, not a smeared
     * edge-clamped one, and the model was validated against the black-margin version.
     */
    private fun poseCropAndFill(frame: Frame, cx: Float, cy: Float, sw: Float, sh: Float) {
        val left = cx - sw * 0.5f
        val top = cy - sh * 0.5f
        val s = poseW / sw                     // == poseH / sh after the aspect fix
        val invS = 1f / s

        val mean = ModelSpec.POSE_MEAN
        val std = ModelSpec.POSE_STD
        val bgr = ModelSpec.INPUT_CHANNEL_ORDER == ModelSpec.ChannelOrder.BGR

        val plane = poseH * poseW
        val arr = FloatArray(3 * plane)
        val src = frame.rgb
        val fw = frame.width
        val fh = frame.height

        for (v in 0 until poseH) {
            val fy = top + v * invS
            val y0 = floor(fy).toInt()
            val wy = fy - y0
            val dstRow = v * poseW
            for (u in 0 until poseW) {
                val fx = left + u * invS
                val x0 = floor(fx).toInt()
                val wx = fx - x0

                // Bilinear over the 4 neighbours, each contributing 0 when outside.
                var r = 0f; var g = 0f; var b = 0f
                for (dy in 0..1) {
                    val yy = y0 + dy
                    if (yy < 0 || yy >= fh) continue
                    val wyy = if (dy == 0) 1f - wy else wy
                    if (wyy == 0f) continue
                    val rowBase = yy * fw * 3
                    for (dx in 0..1) {
                        val xx = x0 + dx
                        if (xx < 0 || xx >= fw) continue
                        val w = wyy * (if (dx == 0) 1f - wx else wx)
                        if (w == 0f) continue
                        val si = rowBase + xx * 3
                        r += w * (src[si].toInt() and 0xFF)
                        g += w * (src[si + 1].toInt() and 0xFF)
                        b += w * (src[si + 2].toInt() and 0xFF)
                    }
                }

                // Channel 0/1/2 per ModelSpec.INPUT_CHANNEL_ORDER. The mean/std triples
                // are applied POSITIONALLY, which is what rtmlib does -- see the long
                // note in ModelSpec about R/B being swapped relative to training.
                val c0 = if (bgr) b else r
                val c2 = if (bgr) r else b
                val di = dstRow + u
                arr[di] = (c0 - mean[0]) / std[0]
                arr[plane + di] = (g - mean[1]) / std[1]
                arr[2 * plane + di] = (c2 - mean[2]) / std[2]
            }
        }
        poseBuf.clear()
        poseBuf.put(arr).rewind()
    }

    /**
     * SimCC argmax -> keypoints in [Frame] pixels.
     *
     * `locs = (argmax_x, argmax_y)`, `score = 0.5 * (max_x + max_y)` (MEAN -- rtmlib's
     * 2D path uses mean while its 3D path uses min), then
     * `kp = locs / splitRatio / inputSize * scale + centre - scale/2`.
     */
    private fun decodeSimcc(
        simccX: FloatArray,
        simccY: FloatArray,
        xW: Int,
        yW: Int,
        cx: Float,
        cy: Float,
        sw: Float,
        sh: Float,
        box: RectF,
    ): PersonPose {
        val k = numKeypoints
        val kpX = FloatArray(k)
        val kpY = FloatArray(k)
        val kpS = FloatArray(k)

        // Guard against a shape we did not expect rather than reading out of bounds.
        val wx = if (xW > 0) xW else (simccX.size / k)
        val wy = if (yW > 0) yW else (simccY.size / k)
        if (wx <= 0 || wy <= 0 || simccX.size < k * wx || simccY.size < k * wy) {
            Log.w(TAG, "SimCC shape mismatch: x=${simccX.size} y=${simccY.size} k=$k")
            return PersonPose(box, 0f, kpX, kpY, kpS)
        }

        val left = cx - sw * 0.5f
        val top = cy - sh * 0.5f

        for (j in 0 until k) {
            var bx = 0
            var bvx = Float.NEGATIVE_INFINITY
            val ox = j * wx
            for (i in 0 until wx) {
                val v = simccX[ox + i]
                if (v > bvx) { bvx = v; bx = i }
            }
            var by = 0
            var bvy = Float.NEGATIVE_INFINITY
            val oy = j * wy
            for (i in 0 until wy) {
                val v = simccY[oy + i]
                if (v > bvy) { bvy = v; by = i }
            }
            val score = 0.5f * (bvx + bvy)
            kpS[j] = score
            if (score <= 0f) {
                // rtmlib sets locs to -1 here. Downstream code gates on score anyway,
                // but keep the coordinates clearly invalid rather than plausible.
                kpX[j] = -1f
                kpY[j] = -1f
                continue
            }
            // bins -> input pixels -> normalised -> source pixels
            kpX[j] = (bx / simccSplitRatio) / poseW * sw + left
            kpY[j] = (by / simccSplitRatio) / poseH * sh + top
        }

        // Person-level score: mean over the keypoints that cleared the threshold. Only
        // used for display ordering, never for gating.
        var sum = 0f
        var cnt = 0
        for (j in 0 until k) {
            if (kpS[j] > ModelSpec.KEYPOINT_SCORE_THRESHOLD) { sum += kpS[j]; cnt++ }
        }
        return PersonPose(box, if (cnt > 0) sum / cnt else 0f, kpX, kpY, kpS)
    }

    override fun close() {
        runCatching { detSession.close() }
        runCatching { poseSession.close() }
        // OrtEnvironment is a process-wide singleton; closing it would break any later
        // engine instance (e.g. after a camera flip), so it is deliberately left open.
    }
}
