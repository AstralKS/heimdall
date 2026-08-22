package com.dristi.examwatch.logic

import com.dristi.examwatch.logic.Coco.L_EAR
import com.dristi.examwatch.logic.Coco.L_EYE
import com.dristi.examwatch.logic.Coco.L_SHO
import com.dristi.examwatch.logic.Coco.NOSE
import com.dristi.examwatch.logic.Coco.R_EAR
import com.dristi.examwatch.logic.Coco.R_EYE
import com.dristi.examwatch.logic.Coco.R_SHO
import kotlin.math.abs
import kotlin.math.hypot

/**
 * Head direction from COCO-17 keypoints. Direct port of `pipeline/pose_overlay.py`
 * `head_dir()`; every constant below is a measurement from this project's own
 * footage, not a guess, so DO NOT "tune" them without re-running that file's
 * self-test block.
 *
 * WHY A KEYPOINT HEURISTIC AND NOT A HEAD-POSE NET. Phase 3.1 of this project ran
 * 6DRepNet on this corpus and its own label-free mirror test failed it:
 * reports/k_headpose/phase3_headpose.json records "UNRELIABLE: mirror test
 * disagrees by 25.5 deg median", and 44.0 deg on the sub-40px back-row heads. So
 * there is no accurate angle available to lose here. What Phase 3.3 DID establish
 * is that the pose model is reliable on exactly the parts this file uses: nose
 * 0.947-0.957 and shoulders 0.964-0.969 mean confidence even in the sub-120px
 * person bucket. This code therefore derives a DIRECTION (a discrete label plus a
 * sign) from strong keypoints rather than an angle from a weak model, and never
 * reports a degree figure it cannot defend.
 *
 * SIGN CONVENTION, derived once so nobody flips it later. Camera at +z, image x
 * rightward. A person facing the lens has their own right side on the VIEWER's
 * left (x < 0). Rotate the head by t about the vertical axis
 * (x' = x cos t + z sin t, z' = -x sin t + z cos t):
 * ```
 *   nose     (0, R) -> x' = +R sin t   protrudes, so it swings furthest
 *   left ear (+R,0) -> z' = -R sin t   t>0 pushes it BEHIND the head -> occluded
 *   right ear(-R,0) -> z' = +R sin t   t>0 brings it toward the lens -> visible
 * ```
 * so `t > 0` <=> nose right of the eye/shoulder midline <=> ONLY THE RIGHT EAR
 * VISIBLE <=> the face points toward the VIEWER'S RIGHT. Verified on
 * samples/speedtest/DSC_0098.MOV f252 where the two cues are independent and
 * agreed on all 9 detected students, ground-truthed by eye on zoomed head crops.
 *
 * LABELS ARE VIEWER-FRAME ("LEFT" means toward the left of the image) because a
 * human reviewer is looking at the screen, not sitting in the chair.
 */
object HeadDirection {

    /** Below this a keypoint is not a usable feature input. Matches pose.py. */
    const val KP_CONF = 0.5f

    /**
     * Measured on DSC_0098 f252: a visible ear scores 0.63-0.97, an occluded one
     * 0.16-0.35. 0.45 sits in the empty gap between those two populations.
     */
    const val EAR_CONF = 0.45f

    // --- head geometry scales. Each denominator is the measured full-turn magnitude
    // of that cue on DSC_0098 f252, so a cue score of 1.0 means "as turned as the
    // most turned student in that frame".
    private const val DX_SHO = 0.30f
    private const val DX_EYE = 0.55f
    private const val DEAR = 0.60f

    // Shoulders are the most confident keypoints, so they carry the most weight.
    private const val W_SHO = 1.0f
    private const val W_EYE = 0.6f
    private const val W_EAR = 0.8f

    /** |yaw| at or above this reads as LEFT/RIGHT rather than FWD. */
    const val YAW_T = 0.55f

    // (shoulder_mid.y - nose.y) / shoulder_width: 0.54 measured on an upright
    // student, -0.11 on one bowed over their paper.
    private const val UP_REF = 0.45f
    private const val UP_SPAN = 0.45f
    private const val DOWN_T = 0.55f

    private const val SCORE_CLIP = 1.6f

    /** Discrete viewer-frame head direction. UNKNOWN is a real answer, not a failure. */
    enum class Dir { FWD, LEFT, RIGHT, DOWN, UNKNOWN;
        val label: String get() = if (this == UNKNOWN) "?" else name
    }

    /**
     * @param dir   viewer-frame label
     * @param yaw   SIGNED SCORE, not degrees (no calibrated angle exists for this
     *              corpus, so none is invented). Negative = viewer-left.
     * @param down  pitch score; >= [DOWN_T] means bowed over the desk.
     * @param nCues how many independent cues contributed. 0 => UNKNOWN.
     */
    data class Head(
        val dir: Dir,
        val yaw: Float,
        val down: Float,
        val nCues: Int,
    )

    private val UNKNOWN_HEAD = Head(Dir.UNKNOWN, 0f, 0f, 0)

    /**
     * @param kpX  17 x-coordinates, any consistent pixel space
     * @param kpY  17 y-coordinates
     * @param kpS  17 confidences
     */
    fun compute(kpX: FloatArray, kpY: FloatArray, kpS: FloatArray): Head {
        // (0,0) is how absent keypoints are emitted; it is never a real landmark, so
        // gate on a positive coordinate as well as on confidence.
        fun ok(j: Int): Boolean = kpS[j] > KP_CONF && kpX[j] > 0f && kpY[j] > 0f

        var weightSum = 0f
        var termSum = 0f
        var nCues = 0
        var hasUp = false
        var up = 0f

        // --- cue 1: nose offset from the shoulder midpoint, in shoulder widths.
        if (ok(L_SHO) && ok(R_SHO)) {
            val smidX = (kpX[L_SHO] + kpX[R_SHO]) / 2f
            val smidY = (kpY[L_SHO] + kpY[R_SHO]) / 2f
            val sw = hypot(kpX[L_SHO] - kpX[R_SHO], kpY[L_SHO] - kpY[R_SHO])
            if (sw > 4f && ok(NOSE)) {
                val sho = (kpX[NOSE] - smidX) / sw
                termSum += W_SHO * (sho / DX_SHO)
                weightSum += W_SHO
                nCues++
                // Pitch cue rides along with the shoulder cue because it needs the
                // same two keypoints plus the nose.
                up = (smidY - kpY[NOSE]) / sw
                hasUp = true
            }
        }

        // --- cue 2: nose offset from the eye midpoint, in inter-ocular distances.
        if (ok(L_EYE) && ok(R_EYE) && ok(NOSE)) {
            val emidX = (kpX[L_EYE] + kpX[R_EYE]) / 2f
            val iod = hypot(kpX[L_EYE] - kpX[R_EYE], kpY[L_EYE] - kpY[R_EYE])
            if (iod > 3f) {
                val eye = (kpX[NOSE] - emidX) / iod
                termSum += W_EYE * (eye / DX_EYE)
                weightSum += W_EYE
                nCues++
            }
        }

        // --- cue 3: ear-visibility asymmetry.
        // This cue needs no nose and survives a head turned far enough to hide it,
        // which is exactly the case the two offset cues lose. Gated on at least ONE
        // ear being confidently visible: two weak ears mean "covered" (hijab, niqab,
        // long hair) or "too small to tell", NOT "facing forward". Getting that gate
        // wrong is how a covered head gets mislabelled FWD.
        val cl = kpS[L_EAR]
        val cr = kpS[R_EAR]
        if (maxOf(cl, cr) > EAR_CONF) {
            val ear = (cr - cl) / DEAR   // +ve: right ear seen -> face points viewer-right
            termSum += W_EAR * ear
            weightSum += W_EAR
            nCues++
        }

        if (nCues == 0 || weightSum <= 0f) return UNKNOWN_HEAD

        val yaw = (termSum / weightSum).coerceIn(-SCORE_CLIP, SCORE_CLIP)
        val down = if (hasUp) (UP_REF - up) / UP_SPAN else 0f

        // Lateral wins over pitch ON PURPOSE: every student in an exam has their head
        // down over a paper, so DOWN is the resting state and a lateral turn is the
        // event. A turned-AND-bowed head still reads as turned; the arrow keeps the pitch.
        val dir = when {
            abs(yaw) >= YAW_T -> if (yaw < 0f) Dir.LEFT else Dir.RIGHT
            down >= DOWN_T -> Dir.DOWN
            else -> Dir.FWD
        }
        return Head(dir, yaw, down, nCues)
    }
}
