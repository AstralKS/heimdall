package com.dristi.examwatch.logic

import android.graphics.RectF

/**
 * Greedy IoU tracker. Just enough to keep a person's index label and their head
 * history attached to the same human across frames.
 *
 * This is NOT a real MOT tracker -- no motion model, no appearance embedding, no
 * Kalman filter. It exists because [HeadTracker] needs a stable key to accumulate
 * yaw history against, and because a box label that renumbers every frame looks
 * broken on screen. For a handful of near-stationary seated people at 10-20 fps,
 * IoU association is sufficient and costs nothing. Fast lateral movement or two
 * people crossing will swap IDs; that is an accepted limitation of the PoC.
 */
class BoxTracker(
    /** Below this IoU a detection is a new person rather than a continuation. */
    private val iouThreshold: Float = 0.3f,
    /** Keep an unmatched track alive this many frames so a one-frame miss does not renumber. */
    private val maxAge: Int = 8,
) {

    private class Track(var id: Int, var box: RectF, var age: Int)

    private val tracks = ArrayList<Track>()
    private var nextId = 1

    /**
     * @param boxes detections for this frame, in upright analysis-frame pixels
     * @return one track id per input box, in the same order
     */
    fun assign(boxes: List<RectF>): IntArray {
        val out = IntArray(boxes.size) { -1 }
        val trackTaken = BooleanArray(tracks.size)

        // Score every (detection, track) pair, then take them best-first. Greedy over a
        // sorted pair list rather than per-detection argmax, so one detection cannot
        // steal a track that another detection matches far better.
        data class Pair3(val det: Int, val trk: Int, val iou: Float)
        val pairs = ArrayList<Pair3>()
        for (d in boxes.indices) {
            for (t in tracks.indices) {
                val iou = iou(boxes[d], tracks[t].box)
                if (iou >= iouThreshold) pairs.add(Pair3(d, t, iou))
            }
        }
        pairs.sortByDescending { it.iou }

        for (p in pairs) {
            if (out[p.det] != -1 || trackTaken[p.trk]) continue
            out[p.det] = tracks[p.trk].id
            trackTaken[p.trk] = true
            tracks[p.trk].box = boxes[p.det]
            tracks[p.trk].age = 0
        }

        // Unmatched detections become new tracks.
        for (d in boxes.indices) {
            if (out[d] == -1) {
                val id = nextId++
                tracks.add(Track(id, boxes[d], 0))
                out[d] = id
            }
        }

        // Age out tracks that went unmatched for too long.
        for (t in tracks.indices) if (!trackTaken[t]) tracks[t].age++
        tracks.removeAll { it.age > maxAge }

        return out
    }

    fun reset() {
        tracks.clear()
        nextId = 1
    }

    private fun iou(a: RectF, b: RectF): Float {
        val ix = minOf(a.right, b.right) - maxOf(a.left, b.left)
        val iy = minOf(a.bottom, b.bottom) - maxOf(a.top, b.top)
        if (ix <= 0f || iy <= 0f) return 0f
        val inter = ix * iy
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union <= 0f) 0f else inter / union
    }
}
