package com.dristi.examwatch.logic

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Per-track head history -> sustained-turn flag. Direct port of
 * `pipeline/pose_overlay.py` `HeadTracker`.
 *
 * WHY THIS EXISTS. "Looking at a neighbour" is a HELD turn. A single frame of LEFT
 * is head-scratching, a glance at the clock, or keypoint noise, and flagging it
 * would make the demo cry wolf several times a second. So a lateral direction only
 * counts once it has survived [holdS].
 *
 * [FRAC] < 1 is the important subtlety: requiring *every* frame in the window to
 * agree means one flickered frame resets the clock, which at 30 samples/s happens
 * constantly and the flag never fires. Requiring 70% agreement over the trailing
 * stretch is what makes this stable on real footage.
 */
class HeadTracker(private val holdS: Float = HOLD_S) {

    companion object {
        /** How much history to keep per track. */
        const val WIN_S = 2.0f
        /** A turn must be held this long before it is misbehaviour rather than a glance. */
        const val HOLD_S = 0.5f
        /** Fraction of the trailing stretch that must agree with the candidate direction. */
        const val FRAC = 0.7f
        /** Never flag on fewer than this many samples, however long the wall-clock gap. */
        const val MIN_N = 3
        /** Drop a track's history once it has not been seen for this long. */
        private const val EVICT_S = 3.0f
    }

    /** @param sustained LEFT or RIGHT once held long enough, else null. */
    data class State(
        val sustained: HeadDirection.Dir? = null,
        val holdS: Float = 0f,
        val move: Float = 0f,
        val n: Int = 0,
    )

    private class Sample(val t: Float, val yaw: Float, val dir: HeadDirection.Dir)

    private val history = HashMap<Int, ArrayDeque<Sample>>()
    private val lastSeen = HashMap<Int, Float>()

    /**
     * @param tid track id
     * @param tSeconds monotonic timestamp in seconds
     */
    fun update(tid: Int, tSeconds: Float, head: HeadDirection.Head): State {
        val h = history.getOrPut(tid) { ArrayDeque() }
        lastSeen[tid] = tSeconds
        h.addLast(Sample(tSeconds, head.yaw, head.dir))

        // Trim to the rolling window. Keep at least one sample so a track that
        // reappears after a long gap still has a starting point.
        while (h.size > 1 && tSeconds - h.first().t > WIN_S) h.removeFirst()

        val n = h.size

        // Head-movement micro-metric: stddev of yaw over the window, normalised so
        // 1.0 is "constantly swinging". Display only, never gates the flag.
        val move = if (n > 2) {
            var mean = 0f
            for (s in h) mean += s.yaw
            mean /= n
            var sq = 0f
            for (s in h) { val d = s.yaw - mean; sq += d * d }
            (sqrt(sq / n) / 0.5f).coerceIn(0f, 1f)
        } else 0f

        if (n < MIN_N) return State(null, 0f, move, n)

        // Candidate = whichever lateral direction dominates the window.
        var nLeft = 0
        var nRight = 0
        for (s in h) {
            if (s.dir == HeadDirection.Dir.LEFT) nLeft++
            else if (s.dir == HeadDirection.Dir.RIGHT) nRight++
        }
        if (nLeft == 0 && nRight == 0) return State(null, 0f, move, n)
        // Counter.most_common breaks ties by insertion order; LEFT is inserted first
        // in the Python version's Counter for a left-leaning window, and the tie case
        // is vanishingly rare and visually identical either way.
        val cand = if (nRight > nLeft) HeadDirection.Dir.RIGHT else HeadDirection.Dir.LEFT

        // The turn must still be happening RIGHT NOW, not merely have dominated the
        // window two seconds ago. Checking the last two samples (not just the last)
        // tolerates a single dropped frame at the head of the deque.
        val list = h.toList()
        val lastDir = list[n - 1].dir
        val prevDir = list[n - 2].dir
        if (cand != lastDir && cand != prevDir) return State(null, 0f, move, n)

        // Walk backwards and remember the EARLIEST index at which the trailing stretch
        // still holds FRAC agreement -- i.e. the longest recent run that is
        // predominantly `cand`.
        var first = -1
        var cnt = 0
        var match = 0
        for (i in n - 1 downTo 0) {
            cnt++
            if (list[i].dir == cand) match++
            if (match.toFloat() / cnt >= FRAC) first = i
        }
        if (first < 0) return State(null, 0f, move, n)

        val heldFor = list[n - 1].t - list[first].t
        val stretch = n - first
        val sustained = if (heldFor >= holdS && stretch >= MIN_N) cand else null
        return State(sustained, heldFor, move, n)
    }

    /** Call once per frame so vanished tracks do not leak. */
    fun evictStale(nowSeconds: Float) {
        val it = lastSeen.entries.iterator()
        while (it.hasNext()) {
            val e = it.next()
            if (abs(nowSeconds - e.value) > EVICT_S) {
                history.remove(e.key)
                it.remove()
            }
        }
    }

    fun reset() {
        history.clear()
        lastSeen.clear()
    }
}
