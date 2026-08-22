package com.dristi.examwatch.infer

import android.graphics.RectF
import java.io.Closeable

/**
 * An upright RGB frame. "Upright" means the rotation implied by
 * `ImageProxy.imageInfo.rotationDegrees` has ALREADY been applied, so [width] and
 * [height] are the dimensions a human would see and every coordinate the engine
 * emits is in this same space. Doing the rotation once, here, is what keeps
 * `CoordTransform` down to a scale-and-mirror.
 *
 * Pixels are tightly packed, 3 bytes per pixel, R then G then B, row-major with no
 * row padding. Bytes are unsigned 0-255 stored in Kotlin's signed [Byte], so always
 * read them through `.toInt() and 0xFF`.
 */
class Frame(
    @JvmField val rgb: ByteArray,
    @JvmField val width: Int,
    @JvmField val height: Int,
) {
    init {
        require(rgb.size >= width * height * 3) {
            "buffer too small: ${rgb.size} < ${width * height * 3}"
        }
    }
}

/**
 * One detected person: box in [Frame] pixel space plus COCO-17 keypoints in the
 * same space.
 *
 * Keypoint arrays are always length 17. An absent keypoint has score ~0 and
 * coordinates that must not be trusted -- callers gate on
 * `HeadDirection.KP_CONF` AND on a positive coordinate before drawing anything.
 */
class PersonPose(
    @JvmField val box: RectF,
    @JvmField val score: Float,
    @JvmField val kpX: FloatArray,
    @JvmField val kpY: FloatArray,
    @JvmField val kpScore: FloatArray,
)

/** One frame's worth of inference output, plus the timings the HUD displays. */
class EngineResult(
    @JvmField val persons: List<PersonPose>,
    @JvmField val srcWidth: Int,
    @JvmField val srcHeight: Int,
    @JvmField val detectMs: Long,
    @JvmField val poseMs: Long,
)

/**
 * The seam between "camera plumbing + drawing" and "models".
 *
 * Everything model-specific -- file names, tensor layouts, normalisation, letterbox
 * convention, SimCC decode -- lives behind this interface in [OnnxPoseEngine] and
 * [ModelSpec]. Nothing else in the app knows a model exists. If the shipped `.onnx`
 * files turn out to differ from what [ModelSpec] documents, those two files are the
 * only ones that need editing.
 */
interface PoseEngine : Closeable {
    /** Blocking. Call only from the analysis executor, never the main thread. */
    fun analyze(frame: Frame): EngineResult

    /** One-line human-readable description of what actually loaded, for the HUD. */
    val description: String
}
