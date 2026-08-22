package com.dristi.examwatch.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import com.dristi.examwatch.infer.ModelSpec
import com.dristi.examwatch.logic.Coco
import com.dristi.examwatch.logic.HeadDirection
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Draws the whole demo: person boxes, stable IDs, COCO-17 skeletons, head direction
 * labels and gaze arrows, the sustained-turn alert, and the FPS/latency HUD.
 *
 * The view holds NO model state. It is handed a finished [Overlay] snapshot and a
 * source frame size, and it maps coordinates itself via [mapToView] -- the single
 * transform in the app. Everything drawn is in "upright source frame" pixels as
 * produced by `FrameConverter`, which has already applied rotation and the
 * front-camera mirror, so this file never thinks about either.
 *
 * NEVER DRAWN AT (0,0). Absent keypoints arrive as score ~0 with placeholder
 * coordinates. A limb drawn to (0,0) produces the signature diagonal line to the
 * screen corner that ruins a pose overlay, so every joint passes BOTH a confidence
 * gate and a positive-coordinate gate, and a limb requires BOTH ends to pass.
 */
class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    /** One person, ready to draw. Coordinates are in source-frame pixels. */
    class Item(
        val id: Int,
        val box: RectF,
        val kpX: FloatArray,
        val kpY: FloatArray,
        val kpScore: FloatArray,
        val head: HeadDirection.Head,
        /** Non-null once the turn has been held past the threshold: this is the alert. */
        val sustained: HeadDirection.Dir?,
        val holdS: Float,
    )

    /** An immutable snapshot. Swapped in wholesale so the draw pass never tears. */
    class Overlay(
        val items: List<Item>,
        val srcWidth: Int,
        val srcHeight: Int,
        val fps: Float,
        val detectMs: Long,
        val poseMs: Long,
        val engineInfo: String,
    )

    private companion object {
        // Colours follow pipeline/overlay.py's visual language so a phone screenshot
        // and a desktop render read as the same product. Note the Python file is BGR
        // (OpenCV); these are the same colours as Android ARGB.
        val LIMB = Color.rgb(0, 230, 0)        // green body limbs
        val HEAD_C = Color.rgb(0, 255, 255)    // cyan face links -- the part we reason about
        val JOINT = Color.rgb(255, 200, 0)     // amber joints
        val WRIST_C = Color.rgb(255, 0, 255)   // magenta wrists (hands are a later phase)
        val BOX = Color.rgb(255, 255, 0)       // yellow boxes: the owner asked for yellow by name
        val ALERT = Color.rgb(255, 40, 40)     // sustained turn-away
        val FWD_C = Color.rgb(255, 255, 0)
        val DOWN_C = Color.rgb(255, 200, 0)
        val TURN_C = Color.rgb(255, 140, 0)

        const val ARROW_HEAD_FRAC = 0.35f
    }

    private var overlay: Overlay? = null

    // Paints are allocated once. Allocating in onDraw is the standard way to make a
    // custom view stutter.
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }
    private val limbPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val jointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val arrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val labelBg = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(170, 0, 0, 0)
    }
    private val labelText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 26f
        typeface = android.graphics.Typeface.MONOSPACE
    }
    private val hudText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 30f
        typeface = android.graphics.Typeface.MONOSPACE
    }

    // Scratch, reused every frame.
    private val tmpBox = RectF()

    fun submit(o: Overlay) {
        overlay = o
        postInvalidateOnAnimation()
    }

    fun clear() {
        overlay = null
        postInvalidateOnAnimation()
    }

    // =====================================================================
    // THE COORDINATE TRANSFORM -- the one place source pixels become view pixels
    // =====================================================================

    private enum class Fit { FIT_CENTER, FILL_CENTER }

    /** Must match `app:scaleType` on the PreviewView in activity_main.xml. */
    private val previewFit = Fit.FIT_CENTER

    private var scale = 1f
    private var offX = 0f
    private var offY = 0f

    /**
     * Source-frame pixels -> view pixels. THE ONLY transform in the app; [mapX] and
     * [mapY] apply what this computes.
     *
     * By the time coordinates reach here, `FrameConverter` has ALREADY handled the two
     * hardest parts:
     *   - **rotation**: the frame was rotated by `imageInfo.rotationDegrees` during
     *     conversion, so `srcWidth`/`srcHeight` are already the upright dimensions and
     *     match the preview's orientation.
     *   - **front-camera mirror**: the frame was flipped horizontally for the front
     *     camera, matching what `PreviewView` displays. Mirroring pixels rather than
     *     coordinates also keeps the head heuristic's viewer-frame LEFT/RIGHT labels
     *     correct without a sign flip.
     *
     * So all that remains is **aspect-ratio letterboxing**, and it must reproduce
     * `PreviewView`'s scale type EXACTLY or every box sits slightly off:
     *   - `fitCenter` (what activity_main.xml sets): scale by `min`, letterbox with
     *     equal bars on the two short sides. The whole frame stays visible.
     *   - `fillCenter` (the CameraX default): scale by `max` and crop. If you change
     *     the XML you MUST change [previewFit] to match, or you get the classic
     *     "boxes are offset by exactly the letterbox margin" bug.
     *
     * `Preview` and `ImageAnalysis` are additionally pinned to the same 4:3 aspect
     * ratio in `MainActivity`, so the preview's own aspect ratio cannot silently
     * disagree with the analysed frame's.
     */
    private fun updateTransform(srcW: Int, srcH: Int) {
        if (srcW <= 0 || srcH <= 0) return
        val sx = width.toFloat() / srcW
        val sy = height.toFloat() / srcH
        scale = if (previewFit == Fit.FIT_CENTER) min(sx, sy) else max(sx, sy)
        offX = (width - srcW * scale) * 0.5f
        offY = (height - srcH * scale) * 0.5f
    }

    private fun mapX(x: Float) = x * scale + offX
    private fun mapY(y: Float) = y * scale + offY

    // =====================================================================
    // DRAW
    // =====================================================================

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val o = overlay ?: return
        updateTransform(o.srcWidth, o.srcHeight)

        // Stroke widths scale a little with the preview so the overlay reads as
        // annotation on a big screen and stays visible on a small one.
        val k = (min(width, height) / 720f).coerceIn(0.7f, 2.0f)
        limbPaint.strokeWidth = 3f * k
        arrowPaint.strokeWidth = 4f * k
        boxPaint.strokeWidth = 3f * k
        val jointR = 4f * k

        for (item in o.items) {
            val flagged = item.sustained != null
            drawBox(canvas, item, flagged, k)
            drawSkeleton(canvas, item, jointR)
            drawHeadArrow(canvas, item, flagged, k)
        }
        drawHud(canvas, o)
    }

    private fun drawBox(canvas: Canvas, item: Item, flagged: Boolean, k: Float) {
        tmpBox.set(
            mapX(item.box.left), mapY(item.box.top),
            mapX(item.box.right), mapY(item.box.bottom),
        )
        boxPaint.color = if (flagged) ALERT else BOX
        canvas.drawRect(tmpBox, boxPaint)

        // Label: stable ID, head direction, and the hold time once the flag fires.
        val dirLabel = item.head.dir.label
        val text = if (flagged) {
            "#${item.id} ${item.sustained!!.label} ${"%.1f".format(item.holdS)}s TURNED AWAY"
        } else {
            "#${item.id} $dirLabel"
        }

        labelText.textSize = 26f * k
        val tw = labelText.measureText(text)
        val th = labelText.textSize
        // Keep the label on screen: above the box normally, inside it at the top edge.
        var ly = tmpBox.top - 6f * k
        if (ly - th < 0) ly = tmpBox.top + th + 6f * k
        val lx = tmpBox.left.coerceIn(0f, max(0f, width - tw - 8f * k))

        canvas.drawRect(lx - 4f * k, ly - th, lx + tw + 4f * k, ly + 6f * k, labelBg)
        labelText.color = if (flagged) ALERT else Color.WHITE
        canvas.drawText(text, lx, ly, labelText)
    }

    private fun drawSkeleton(canvas: Canvas, item: Item, jointR: Float) {
        val x = item.kpX
        val y = item.kpY
        val s = item.kpScore
        val n = min(Coco.NUM_KEYPOINTS, min(x.size, min(y.size, s.size)))

        // BOTH gates: confidence AND a positive coordinate. See the class doc.
        fun ok(j: Int): Boolean =
            j < n && s[j] > ModelSpec.KEYPOINT_SCORE_THRESHOLD && x[j] > 0f && y[j] > 0f

        limbPaint.color = LIMB
        for (link in Coco.SKELETON) {
            val a = link[0]
            val b = link[1]
            if (ok(a) && ok(b)) {
                canvas.drawLine(mapX(x[a]), mapY(y[a]), mapX(x[b]), mapY(y[b]), limbPaint)
            }
        }

        // One neck line to the shoulder midpoint, replacing the two nose->shoulder
        // limbs that would otherwise draw a big filled-looking triangle on the chest.
        if (ok(Coco.L_SHO) && ok(Coco.R_SHO) && ok(Coco.NOSE)) {
            val mx = (x[Coco.L_SHO] + x[Coco.R_SHO]) * 0.5f
            val my = (y[Coco.L_SHO] + y[Coco.R_SHO]) * 0.5f
            canvas.drawLine(
                mapX(mx), mapY(my), mapX(x[Coco.NOSE]), mapY(y[Coco.NOSE]), limbPaint,
            )
        }

        limbPaint.color = HEAD_C
        for (link in Coco.HEAD_LINKS) {
            val a = link[0]
            val b = link[1]
            if (ok(a) && ok(b)) {
                canvas.drawLine(mapX(x[a]), mapY(y[a]), mapX(x[b]), mapY(y[b]), limbPaint)
            }
        }

        for (j in 0 until n) {
            if (!ok(j)) continue
            val isWrist = j == Coco.L_WRI || j == Coco.R_WRI
            jointPaint.color = if (isWrist) WRIST_C else JOINT
            canvas.drawCircle(
                mapX(x[j]), mapY(y[j]), if (isWrist) jointR + 1.5f else jointR, jointPaint,
            )
        }
        if (ok(Coco.NOSE)) {
            jointPaint.color = Color.WHITE
            canvas.drawCircle(mapX(x[Coco.NOSE]), mapY(y[Coco.NOSE]), jointR, jointPaint)
        }
    }

    /**
     * Short arrow from the nose along (yaw, down). Length grows with |yaw| so a big
     * turn is obvious at a glance without printing a degree figure the heuristic
     * cannot justify -- see HeadDirection's docs on why there is no calibrated angle.
     */
    private fun drawHeadArrow(canvas: Canvas, item: Item, flagged: Boolean, k: Float) {
        val head = item.head
        if (head.dir == HeadDirection.Dir.UNKNOWN) return
        val nx = item.kpX.getOrNull(Coco.NOSE) ?: return
        val ny = item.kpY.getOrNull(Coco.NOSE) ?: return
        val ns = item.kpScore.getOrNull(Coco.NOSE) ?: return
        if (ns <= ModelSpec.KEYPOINT_SCORE_THRESHOLD || nx <= 0f || ny <= 0f) return

        var dx = head.yaw
        var dy = max(head.down, 0f) * 0.8f
        var norm = hypot(dx, dy)
        if (norm < 1e-3f) {
            // FWD with no pitch cue: nod the arrow downward rather than drawing nothing.
            dx = 0f; dy = 1f; norm = 1f
        }

        // Scale the arrow off the person's own size so it works for near and far people.
        val personScale = item.box.height() * scale
        val len = max(20f * k, personScale * (0.10f + 0.14f * min(abs(head.yaw), 1.2f)))

        val x0 = mapX(nx)
        val y0 = mapY(ny)
        val x1 = x0 + len * dx / norm
        val y1 = y0 + len * dy / norm

        arrowPaint.color = when {
            flagged -> ALERT
            head.dir == HeadDirection.Dir.FWD -> FWD_C
            head.dir == HeadDirection.Dir.DOWN -> DOWN_C
            else -> TURN_C
        }
        canvas.drawLine(x0, y0, x1, y1, arrowPaint)

        // Arrowhead: two short barbs rotated +/-25 deg off the shaft.
        val hl = len * ARROW_HEAD_FRAC
        val ux = (x1 - x0) / len
        val uy = (y1 - y0) / len
        val ca = 0.9063f   // cos 25
        val sa = 0.4226f   // sin 25
        canvas.drawLine(x1, y1, x1 - hl * (ux * ca - uy * sa), y1 - hl * (uy * ca + ux * sa), arrowPaint)
        canvas.drawLine(x1, y1, x1 - hl * (ux * ca + uy * sa), y1 - hl * (uy * ca - ux * sa), arrowPaint)
    }

    /**
     * FPS + per-stage latency. This is a real-time proof of concept, so the number is
     * part of the deliverable, not debug chrome.
     */
    private fun drawHud(canvas: Canvas, o: Overlay) {
        val k = (min(width, height) / 720f).coerceIn(0.7f, 2.0f)
        hudText.textSize = 28f * k

        var flagged = 0
        var fwd = 0; var left = 0; var right = 0; var down = 0; var unknown = 0
        for (it in o.items) {
            if (it.sustained != null) flagged++
            when (it.head.dir) {
                HeadDirection.Dir.FWD -> fwd++
                HeadDirection.Dir.LEFT -> left++
                HeadDirection.Dir.RIGHT -> right++
                HeadDirection.Dir.DOWN -> down++
                HeadDirection.Dir.UNKNOWN -> unknown++
            }
        }

        val lines = listOf(
            "%.1f fps   det %d ms   pose %d ms".format(o.fps, o.detectMs, o.poseMs),
            "people ${o.items.size}   FLAGGED $flagged",
            "FWD $fwd  LEFT $left  RIGHT $right  DOWN $down  ? $unknown",
            "head dir = VIEWER frame (LEFT = toward left of screen)",
            o.engineInfo,
        )

        // Bottom-left, above the flip button, on a translucent slab.
        val lh = hudText.textSize * 1.35f
        val blockH = lh * lines.size
        val pad = 10f * k
        val top = height - blockH - pad * 2 - 8f * k
        var maxW = 0f
        for (l in lines) maxW = max(maxW, hudText.measureText(l))
        canvas.drawRect(pad, top, pad + maxW + pad * 2, top + blockH + pad, labelBg)

        var y = top + lh
        for (l in lines) {
            hudText.color = if (flagged > 0 && l.contains("FLAGGED")) ALERT else Color.WHITE
            canvas.drawText(l, pad * 2, y, hudText)
            y += lh
        }
    }
}
