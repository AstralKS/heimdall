package com.dristi.examwatch.logic

/**
 * COCO-17 keypoint layout and the limb set used by the overlay.
 *
 * Index order is the standard COCO whole-body-17 order that both YOLO-pose and
 * RTMPose emit, and matches `notebooks/kaggle/examcheat_pose/pose.py` in this repo.
 */
object Coco {
    const val NOSE = 0
    const val L_EYE = 1
    const val R_EYE = 2
    const val L_EAR = 3
    const val R_EAR = 4
    const val L_SHO = 5
    const val R_SHO = 6
    const val L_ELB = 7
    const val R_ELB = 8
    const val L_WRI = 9
    const val R_WRI = 10
    const val L_HIP = 11
    const val R_HIP = 12
    const val L_KNE = 13
    const val R_KNE = 14
    const val L_ANK = 15
    const val R_ANK = 16

    const val NUM_KEYPOINTS = 17

    val WRISTS = intArrayOf(L_WRI, R_WRI)

    /**
     * Body limbs. This is the repo's `SKEL` MINUS the (0,5) and (0,6) nose->shoulder
     * pairs: those two lines draw a big filled-looking triangle over every person's
     * chest and swamp a multi-person frame (see reports/k_pose/pose_V4_*.jpg).
     * A single neck line to the shoulder midpoint, drawn separately in OverlayView,
     * carries the same information at a third of the ink.
     */
    val SKELETON = arrayOf(
        intArrayOf(L_SHO, R_SHO),
        intArrayOf(L_SHO, L_ELB), intArrayOf(L_ELB, L_WRI),
        intArrayOf(R_SHO, R_ELB), intArrayOf(R_ELB, R_WRI),
        intArrayOf(L_SHO, L_HIP), intArrayOf(R_SHO, R_HIP),
        intArrayOf(L_HIP, R_HIP),
        intArrayOf(L_HIP, L_KNE), intArrayOf(L_KNE, L_ANK),
        intArrayOf(R_HIP, R_KNE), intArrayOf(R_KNE, R_ANK),
    )

    /** Face links, drawn in a different colour because this is the part we reason about. */
    val HEAD_LINKS = arrayOf(
        intArrayOf(NOSE, L_EYE), intArrayOf(NOSE, R_EYE),
        intArrayOf(L_EYE, L_EAR), intArrayOf(R_EYE, R_EAR),
    )
}
