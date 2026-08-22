package com.dristi.examwatch.camera

import android.graphics.ImageFormat
import androidx.camera.core.ImageProxy
import com.dristi.examwatch.infer.Frame

/**
 * `ImageProxy` -> upright, correctly-oriented [Frame].
 *
 * WHICH INPUT FORMAT THIS APP USES: `ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888`,
 * requested in `CameraController`. CameraX does the YUV_420_888 -> RGBA conversion
 * in native code, which is both faster and far less error-prone than doing the
 * plane/stride arithmetic by hand -- getting `uvPixelStride` wrong is the classic
 * cause of green or diagonally-skewed frames. [convertYuv420] below is kept as a
 * documented fallback for the case where a device refuses RGBA output, and it does
 * handle row and pixel strides properly.
 *
 * THREE THINGS HAPPEN IN ONE PASS, on purpose:
 *   1. de-stride  -- RGBA plane rowStride is usually > width*4 and must not be assumed
 *   2. rotate     -- by `imageInfo.rotationDegrees`, so downstream code never rotates
 *   3. mirror     -- horizontally, for the front camera only
 *
 * WHY MIRROR HERE RATHER THAN IN THE DRAW TRANSFORM. CameraX mirrors the front-camera
 * PREVIEW by default so it behaves like a mirror. If inference ran on the unmirrored
 * sensor image, then every x coordinate would need flipping at draw time AND the head
 * heuristic's yaw sign would need inverting and its LEFT/RIGHT labels swapping,
 * because those labels are defined in the VIEWER's frame. Mirroring the pixels once,
 * here, makes model space identical to what the user sees, so the labels stay honest
 * and [CoordTransform] stays a pure scale-and-centre. Doing it in the same copy loop
 * costs nothing -- it is one index subtraction.
 */
class FrameConverter {

    // Reused across frames. Safe because analyze() is synchronous on the single
    // analysis thread and the overlay only ever receives coordinates, never pixels.
    private var out: ByteArray = ByteArray(0)
    private var planeScratch: ByteArray = ByteArray(0)

    /**
     * @param image  the frame; NOT closed here -- the caller owns it and must close it
     *               in a `finally`
     * @param mirror true for the front camera
     */
    fun toUprightRgb(image: ImageProxy, mirror: Boolean): Frame {
        val srcW = image.width
        val srcH = image.height
        val rot = ((image.imageInfo.rotationDegrees % 360) + 360) % 360

        // A 90/270 rotation swaps the output dimensions.
        val dstW = if (rot == 90 || rot == 270) srcH else srcW
        val dstH = if (rot == 90 || rot == 270) srcW else srcH

        val need = dstW * dstH * 3
        if (out.size < need) out = ByteArray(need)
        val dst = out

        when (image.format) {
            ImageFormat.FLEX_RGBA_8888, android.graphics.PixelFormat.RGBA_8888 ->
                convertRgba(image, dst, srcW, srcH, dstW, rot, mirror)
            else ->
                convertYuv420(image, dst, srcW, srcH, dstW, rot, mirror)
        }
        return Frame(dst, dstW, dstH)
    }

    /**
     * Maps a source pixel to its destination index, applying rotation then mirroring.
     *
     * Rotation is CLOCKWISE by `rot`, which is what `rotationDegrees` means: the
     * amount the buffer must be rotated to appear upright. Derivations, verified on a
     * 2x1 image:
     * ```
     *   0   : dx = sx,              dy = sy
     *   90  : dx = (srcH-1) - sy,   dy = sx
     *   180 : dx = (srcW-1) - sx,   dy = (srcH-1) - sy
     *   270 : dx = sy,              dy = (srcW-1) - sx
     * ```
     * Mirroring then flips dx within the DESTINATION width, after rotation, because
     * the user's mirror axis is the screen's vertical axis, not the sensor's.
     */
    private fun dstIndex(
        sx: Int, sy: Int, srcW: Int, srcH: Int, dstW: Int, rot: Int, mirror: Boolean,
    ): Int {
        var dx: Int
        val dy: Int
        when (rot) {
            90 -> { dx = srcH - 1 - sy; dy = sx }
            180 -> { dx = srcW - 1 - sx; dy = srcH - 1 - sy }
            270 -> { dx = sy; dy = srcW - 1 - sx }
            else -> { dx = sx; dy = sy }
        }
        if (mirror) dx = dstW - 1 - dx
        return (dy * dstW + dx) * 3
    }

    /** RGBA_8888: a single plane, pixelStride 4, rowStride >= width*4. */
    private fun convertRgba(
        image: ImageProxy, dst: ByteArray, srcW: Int, srcH: Int, dstW: Int,
        rot: Int, mirror: Boolean,
    ) {
        val plane = image.planes[0]
        val buf = plane.buffer
        val rowStride = plane.rowStride
        val pixStride = plane.pixelStride

        // Pull the whole plane into a byte[] once: ByteBuffer.get(int) on a direct
        // buffer is a JNI-ish call per byte and dominates the cost otherwise.
        val size = buf.remaining()
        if (planeScratch.size < size) planeScratch = ByteArray(size)
        val src = planeScratch
        buf.get(src, 0, size)

        for (sy in 0 until srcH) {
            var si = sy * rowStride
            for (sx in 0 until srcW) {
                val di = dstIndex(sx, sy, srcW, srcH, dstW, rot, mirror)
                dst[di] = src[si]          // R
                dst[di + 1] = src[si + 1]  // G
                dst[di + 2] = src[si + 2]  // B
                si += pixStride            // skip A
            }
        }
    }

    /**
     * YUV_420_888 -> RGB fallback.
     *
     * Correct stride handling is the whole point of this function:
     *   - the Y plane has its own `rowStride`, usually > width
     *   - the U and V planes are subsampled 2x in both axes, so they are indexed at
     *     (sy/2, sx/2)
     *   - U/V `pixelStride` is 2 on the very common NV21/NV12-backed layouts, where U
     *     and V are INTERLEAVED in one buffer, and 1 when they are truly planar.
     *     Assuming 1 is what produces the classic green cast.
     */
    private fun convertYuv420(
        image: ImageProxy, dst: ByteArray, srcW: Int, srcH: Int, dstW: Int,
        rot: Int, mirror: Boolean,
    ) {
        val yP = image.planes[0]
        val uP = image.planes[1]
        val vP = image.planes[2]

        val yBuf = yP.buffer
        val uBuf = uP.buffer
        val vBuf = vP.buffer

        val yRow = yP.rowStride
        val yPix = yP.pixelStride
        val uRow = uP.rowStride
        val uPix = uP.pixelStride
        val vRow = vP.rowStride
        val vPix = vP.pixelStride

        for (sy in 0 until srcH) {
            val uvRowY = sy / 2
            for (sx in 0 until srcW) {
                val uvColX = sx / 2

                val y = (yBuf.get(sy * yRow + sx * yPix).toInt() and 0xFF)
                val u = (uBuf.get(uvRowY * uRow + uvColX * uPix).toInt() and 0xFF) - 128
                val v = (vBuf.get(uvRowY * vRow + uvColX * vPix).toInt() and 0xFF) - 128

                // BT.601 full-range, integer approximation.
                val y1 = y - 16
                val r = (298 * y1 + 409 * v + 128) shr 8
                val g = (298 * y1 - 100 * u - 208 * v + 128) shr 8
                val b = (298 * y1 + 516 * u + 128) shr 8

                val di = dstIndex(sx, sy, srcW, srcH, dstW, rot, mirror)
                dst[di] = r.coerceIn(0, 255).toByte()
                dst[di + 1] = g.coerceIn(0, 255).toByte()
                dst[di + 2] = b.coerceIn(0, 255).toByte()
            }
        }
    }
}
