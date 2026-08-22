package com.dristi.examwatch.infer

/**
 * THE MODEL CONTRACT. Every assumption this app makes about the `.onnx` files in
 * `app/src/main/assets/` is written down here, in one place, so it can be checked
 * against `android/MODELS.md` without reading any other file.
 *
 * ============================================================================
 * PROVENANCE / TODO
 * ============================================================================
 * `android/MODELS.md` did not exist when this was written, so the contract below
 * was derived from the actual source of the models being harvested by
 * `android/scripts/01_harvest_rtmlib.py` -- namely **rtmlib**, whose exact
 * pre/post-processing was read out of the installed package:
 *   - rtmlib/tools/base.py                              (tensor layout)
 *   - rtmlib/tools/object_detection/yolox.py            (letterbox + YOLOX decode)
 *   - rtmlib/tools/pose_estimation/rtmpose.py           (affine + SimCC decode)
 *   - rtmlib/tools/pose_estimation/pre_processings.py   (bbox->center/scale, warp)
 *   - rtmlib/tools/pose_estimation/post_processings.py  (get_simcc_maximum)
 * That script also saved a reference run to `android/scripts/_ref_kpts.npy` /
 * `_ref_scores.npy`, which is the ground truth this port should be diffed against.
 *
 * TODO(reconcile): when `android/MODELS.md` lands, check it against these four
 * things and nothing else needs to change elsewhere in the app:
 *   1. [DET_NAME_HINTS] / [POSE_NAME_HINTS] -- do the asset filenames still match?
 *   2. [DET_PAD_VALUE], [DET_STRIDES], class layout -- which YOLOX head variant? The
 *      shipped `yolox_tiny_416_person.onnx` was INSPECTED and has NMS baked in
 *      (`dets [1,N,5]` + `labels [1,N]`), so `decodeYolox` dispatches on the output's
 *      last dimension and supports both that and the raw grid head.
 *   3. [POSE_MEAN] / [POSE_STD] / [INPUT_CHANNEL_ORDER] -- see the BGR note below.
 *   4. [SIMCC_SPLIT_RATIO] -- and note the code prefers the value *derived* from
 *      the model's own output width, so a 1.0/2.0 change is picked up automatically.
 *
 * Input/output SHAPES are deliberately NOT hardcoded: [OnnxPoseEngine] reads them
 * from the ONNX session metadata at load time and only falls back to the constants
 * here when an axis is dynamic. That makes the app tolerate rtmpose-t vs -s vs -m
 * and yolox 416 vs 640 without a code change.
 *
 * ============================================================================
 * THE ONE SUBTLETY THAT SILENTLY COSTS ACCURACY
 * ============================================================================
 * rtmlib feeds OpenCV-native **BGR** straight into the network and applies the
 * ImageNet mean/std triples in that BGR order (see rtmlib/tools/base.py: there is no
 * cvtColor anywhere in its pipeline). mmpose, however, TRAINED RTMPose with
 * `bgr_to_rgb=True`, i.e. the model wants RGB. So rtmlib is effectively swapping the
 * R and B channels relative to training. It still works well in practice -- the R and
 * B means differ by only ~20/255 -- and, crucially, the `_ref_kpts.npy` reference in
 * this repo was produced BY rtmlib.
 *
 * So: [INPUT_CHANNEL_ORDER] defaults to BGR to reproduce the reference bit-for-bit.
 * Flip it to RGB to match how the model was trained. Worth A/B-ing on device; it is
 * a one-line change and it is the single most likely cause of "keypoints are subtly
 * but consistently off".
 */
object ModelSpec {

    // ------------------------------------------------------------------ discovery
    /**
     * EXACT filenames tried first, in order. This exists because `assets/` currently
     * holds FIVE models including two that this code cannot decode (see the warning
     * below), so leaving the choice to substring matching would be a coin flip.
     *
     * As shipped, assets/ contains:
     * ```
     *   yolox_tiny_416_person.onnx    <- USED. YOLOX raw head, decodeYolox handles it.
     *   rtmpose_t_256x192_body17.onnx <- USED. SimCC, 13 MB, fastest.
     *   rtmpose_s_256x192_body17.onnx        SimCC, 22 MB, more accurate, ~1.6x slower.
     *   yolo11n_320.onnx              <- INCOMPATIBLE, see below
     *   yolo11n_640.onnx              <- INCOMPATIBLE, see below
     * ```
     *
     * WARNING -- THE yolo11n FILES WILL NOT WORK WITH [OnnxPoseEngine]. Ultralytics
     * YOLO11 has a fundamentally different head from YOLOX: its output is
     * `(1, 4 + numClasses, numAnchors)` -- CHANNEL-FIRST, i.e. transposed relative to
     * YOLOX's `(1, numAnchors, 5 + numClasses)` -- it has NO objectness channel, and
     * its box values are already decoded to xywh in input pixels rather than being
     * grid/stride offsets needing `exp()`. Feeding one to `decodeYolox` would not
     * crash; it would produce confident garbage boxes, which is worse. If you want to
     * use them, write a separate decoder and select it explicitly here.
     *
     * rtmpose_t is preferred over rtmpose_s for the live demo because pose cost is
     * paid once PER PERSON; swap the two lines to trade FPS for accuracy.
     */
    val PREFERRED_DET = listOf("yolox_tiny_416_person.onnx")
    val PREFERRED_POSE = listOf(
        "rtmpose_t_256x192_body17.onnx",
        "rtmpose_s_256x192_body17.onnx",
    )

    /**
     * Fallback: asset filenames matched case-insensitively by substring, in order, used
     * only when nothing in [PREFERRED_DET] / [PREFERRED_POSE] is present. Note "yolo"
     * is deliberately absent from the detector hints so a yolo11n file is never picked
     * up by accident.
     */
    val DET_NAME_HINTS = listOf("yolox", "rtmdet")
    val POSE_NAME_HINTS = listOf("rtmpose", "simcc", "pose")

    // ------------------------------------------------------------------- detector
    /**
     * Fallback detector input size, used ONLY if the ONNX declares a dynamic H/W.
     * The mmdeploy YOLOX SDK exports are fixed at 416x416, in which case this is
     * ignored and 416 is used.
     *
     * TUNING KNOB: this is the main real-time lever. 320 costs roughly (320/416)^2
     * ~= 0.59x the detector time. Drop it before you drop [MAX_PERSONS].
     */
    const val DET_INPUT_FALLBACK = 320

    /**
     * YOLOX letterbox pad value. rtmlib fills the padded canvas with a constant 114
     * (mid-grey) and pastes the resized image at the TOP-LEFT corner -- NOT centred.
     * That asymmetry matters: un-letterboxing is a bare `/ ratio` with no offset
     * term. Centre-padding here and forgetting the offset there is a classic
     * everything-is-shifted bug.
     */
    const val DET_PAD_VALUE: Byte = 114

    /** FPN strides of the three YOLOX heads, concatenated in this order. */
    val DET_STRIDES = intArrayOf(8, 16, 32)

    /** YOLOX is fed raw 0-255 pixel values -- NO mean/std. rtmlib passes mean=std=None. */
    const val DET_NORMALISE = false

    /**
     * Class index treated as "person". Correct for both a 1-class Human-Art detector
     * and an 80-class COCO detector, since COCO puts person at 0.
     */
    const val DET_PERSON_CLASS = 0

    const val DET_SCORE_THRESHOLD = 0.45f
    const val DET_NMS_THRESHOLD = 0.45f

    /**
     * Hard cap on how many people get a pose. Pose cost is LINEAR in this, because
     * RTMPose is a top-down single-person model run once per box. Boxes are sorted
     * by area so the nearest/largest people win.
     */
    const val MAX_PERSONS = 4

    // ----------------------------------------------------------------------- pose
    /** Fallback RTMPose input, W x H. RTMPose-body7 is 192x256 (portrait). */
    const val POSE_INPUT_W_FALLBACK = 192
    const val POSE_INPUT_H_FALLBACK = 256

    /**
     * Box padding before the top-down crop. rtmlib's `bbox_xyxy2cs(padding=1.25)`.
     * Wrong value here => the person is cropped too tight or too loose and EVERY
     * keypoint drifts.
     */
    const val POSE_BBOX_PADDING = 1.25f

    /** Applied in [INPUT_CHANNEL_ORDER] order. See the class doc. */
    val POSE_MEAN = floatArrayOf(123.675f, 116.28f, 103.53f)
    val POSE_STD = floatArrayOf(58.395f, 57.12f, 57.375f)

    enum class ChannelOrder { BGR, RGB }

    /** Defaults to BGR to match rtmlib and `_ref_kpts.npy`. See the class doc. */
    val INPUT_CHANNEL_ORDER = ChannelOrder.BGR

    /**
     * SimCC bins per pixel. Only a FALLBACK: the engine prefers
     * `simccXWidth / poseInputW`, read from the model, so a re-export with a
     * different ratio is handled without touching this.
     */
    const val SIMCC_SPLIT_RATIO = 2.0f

    /** Keypoints below this are not drawn and not fed to the head heuristic. */
    const val KEYPOINT_SCORE_THRESHOLD = 0.5f

    // -------------------------------------------------------------- runtime knobs
    /**
     * Try the NNAPI execution provider first, falling back to plain CPU. See
     * [OnnxPoseEngine.buildSession] for why this is best-effort: on many devices
     * NNAPI silently partitions most of the graph back to CPU and ends up SLOWER
     * than the pure-CPU XNNPACK path, so the fallback is not just an error path.
     */
    const val TRY_NNAPI = true

    /** ORT intra-op threads. 4 is a reasonable default for a modern big.LITTLE SoC. */
    const val ORT_THREADS = 4
}
