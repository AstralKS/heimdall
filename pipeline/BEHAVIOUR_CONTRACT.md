# Behaviour engine — data contracts

Frozen interfaces between the two passes. Pass A (`signals.py`) is expensive and runs once per
clip; pass B (`baseline.py` → `patterns.py` → `correlate.py` → `events.py` → `alert_overlay.py`)
runs in seconds and is where threshold iteration happens. Nothing in pass B may re-open the video
except `events.py` (evidence cutting) and `alert_overlay.py` (rendering).

Two rules apply to every module here, inherited from `windows.py` and paid for in measurements:

1. **Absence is a feature, not a gap.** A missing sample is a missing row — never interpolated,
   never zero-filled. A student bent double is missed by the detector, and that is itself a posture.
2. **No absolute pixel or angle threshold may gate a rule.** `head_dir` labels 91–97% of
   observations LEFT/RIGHT on this footage and `|yaw|` medians 1.27–1.60 against a 1.60 clip
   ceiling, because these cameras are corner-mounted and a profile view is the resting state. Every
   rule threshold is in **MAD units of that student's own baseline**. Absolute values are carried
   for audit only, in fields explicitly marked so.

---

## 1. `signals.jsonl` — one JSON object per line, one line per `(sid, t)` observation

Time-ordered by `t`, then `sid`. Rows exist **only** where the student was observed.

All lengths are scale-free. `/box_h` = divided by that observation's box height, `/sho_w_px` = by
that observation's shoulder width in px, `/pitch` = by the clip's measured seat pitch. A field is
`null` when its inputs were not confident enough — `null` means "not measured", never "zero".

| field | type | meaning |
|---|---|---|
| `t` | float | seconds from clip start |
| `f` | int | source frame index (for evidence cutting / rendering) |
| `sid` | int | seat-anchored `Student_ID`, ≥ 0 |
| `tid` | int | ByteTrack id, −1 if the detection was untracked |
| `yaw` | float | signed head-turn score, + = face toward **viewer-right**, clipped ±1.6 |
| `down` | float | head-pitch score, higher = head lower |
| `dir` | str | `FWD`/`LEFT`/`RIGHT`/`DOWN`/`?` (viewer frame) |
| `n_cues` | int | 0–3 head cues that contributed; 0 ⇒ `yaw`/`down` carry no information |
| `ear_l`, `ear_r` | float | ear keypoint confidences (used by `HEAD_TURN_EXTREME`) |
| `sho_w` | float or null | shoulder width `/box_h` — shrinks as the torso rotates away |
| `sho_tilt` | float or null | shoulder-line angle from horizontal, **degrees**, signed, ±90 |
| `torso_len` | float or null | \|shoulder_mid − hip_mid\| `/box_h` |
| `h_rel` | float | box height `/pitch` — standing grows it, bending shrinks it |
| `aspect` | float | box_w / box_h |
| `dx`, `dy` | float | (centroid − seat centre) `/pitch`; +dy is **down** the image |
| `speed` | float or null | \|Δcentroid\| `/pitch` per second; null on the first row and across any gap > 2 samples |
| `wl_vis`, `wr_vis` | float | wrist keypoint confidences (L/R in **COCO** naming = the person's own left/right) |
| `wl_dx`,`wl_dy`,`wr_dx`,`wr_dy` | float or null | (wrist − shoulder_mid) `/box_h`; +dy = below the shoulders |
| `wl_head`, `wr_head` | float or null | dist(wrist, head centre) `/sho_w_px` |
| `wl_hip`, `wr_hip` | float or null | (wrist_y − hip_mid_y) `/box_h`; + = below the hip line |
| `hands_vis` | int | wrists with conf > 0.5, i.e. 0/1/2 |
| `nn_d` | float or null | dist(my head, nearest **other** head) `/pitch`; null when alone in frame |
| `nn_sid` | int | that neighbour's sid, −1 if none |
| `nn_side` | int | +1 if the neighbour is to viewer-right of me, −1 left, 0 none |
| `toward_nn` | float or null | my centroid offset from seat, projected onto the direction of `nn_sid`, in pitch units. + = leaning at them |
| `conf` | float | detection confidence |
| `box_h_px` | float | **audit only — never a rule input.** Absolute box height |
| `cx_px`, `cy_px` | float | **audit only.** Raw-frame centroid, for drawing |

## 2. `signals_meta.json`

```jsonc
{
  "file": "05.mkv", "path": "...", "size": [w, h], "fps": 25.0,
  "n_frames": 2210, "duration_s": 88.4,
  "sig_hz": 5.0, "stride": 5, "achieved_hz": 5.0, "n_scanned": 442,
  "seats": [[x, y], ...],            // reference (stabilised) coords, reading order
  "n_seats": 13, "seat_pitch_px": 197.4, "peak_concurrent": 13,
  "id_metrics": { ... },             // seats.id_metrics verbatim
  "frame_counts": [[t, n_det], ...], // per scanned sample: how many people were visible (TRACKING_LOSS)
  "sid_first_t": {"0": 0.4, ...}, "sid_last_t": {"0": 88.0, ...},
  "sid_n_obs": {"0": 430, ...},
  "warmup_s": 20.0,                  // min(20, 0.25 * duration)
  "unanchored_tids": [7, 12],        // tracks whose anchor never matched a seat -> staff candidates
  "latency_s": {"median": 0.24, "p95": 0.31},
  "weights": "yolo11n-pose.pt", "imgsz": 1280, "stabilize": true,
  "seek_fix_applied": true, "leading_bad_frames": 22
}
```

## 3. `baseline.py` output — z-scores aligned to the signal rows

`zscores(rows, meta, signals=(...)) -> list[dict]`, same length and order as `rows`, each dict:

```jsonc
{ "t": 12.4, "sid": 4,
  "z":   {"yaw": 3.81, "sho_w": -2.05, ...},   // (x - med) / (1.4826 * MAD), sign preserved
  "med": {"yaw": 0.92, ...},                   // the causal baseline in effect at this t
  "mad": {"yaw": 0.11, ...},                   // robust scale actually used (floored, see below)
  "ready": {"yaw": true, ...},                 // >= MIN_N samples behind this t
  "warm": false }                              // t < warmup_s: no rule may fire
```

Absent inputs propagate as absent: if `rows[i]["sho_w"] is None` then `z["sho_w"]` is `None`.

## 4. `Event` — what `patterns.py` emits and `correlate.py` rewrites

```jsonc
{ "id": "ev0007",                       // assigned in events.py, stable sort order
  "pattern": "HEAD_TURN_SUSTAINED",
  "gaokao": [1, 2],
  "sid": 4, "seat_xy": [x, y],
  "t0": 31.4, "t1": 36.8, "hold_s": 5.4,
  "peak_t": 33.2, "peak_f": 830, "peak_dev": 4.7,   // peak_dev in MAD units
  "coverage": 0.86,                     // observed samples / expected samples in [t0, t1]
  "severity": "med",                    // rule-declared: low | med | high
  "confidence": 0.62,                   // triage score in [0,1], see below. NOT a probability
  "attrs": {"side": "RIGHT", "nn_sid": 5},
  "role": "student",                    // or "staff" -> downgraded, never dropped
  "co_firing": ["TORSO_ROTATION"],
  "text": "Student 4 held a turn toward student 5 for 5.4 s (4.7 MAD)" }
```

`confidence = clip(0.25*dev_term + 0.30*hold_term + 0.20*coverage + 0.25*co_term, 0, 1)` with
`dev_term = min(peak_dev / (2*thr_mad), 1)`, `hold_term = min(hold_s / (2*min_hold_s), 1)`,
`co_term = min(len(co_firing) / 2, 1)`; `role == "staff"` multiplies by 0.35. It is a **triage
score, not a verdict** — the same language the README uses for the anomaly scorer.

## 5. `events.json`

```jsonc
{ "clip": "05.mkv", "duration_s": 88.4, "n_seats": 13,
  "generated": "...", "rules": [ ... ],        // the rule table actually used, verbatim
  "quality": { ... },                          // label-free numbers for SUMMARY.md
  "events": [ Event + {"clip_path": "alerts/ev0007.mp4", "still_path": "alerts/ev0007.jpg",
                       "clip_t0": 23.2, "clip_t1": 43.2} ] }
```

Evidence clips are **20 s centred on `peak_t`**, clamped to the clip, re-encoded `mp4v`. The still
is the `peak_f` frame with that student's box, id, and the firing pattern chips drawn.

## 6. Naming and house style

- No emoji. ASCII in code. Comments explain **why**, and cite the measurement or report path when a
  number is a threshold.
- Every module ends with a `if __name__ == "__main__":` self-test that builds a **synthetic** case
  with a known answer, asserts it, prints what it measured, and only then touches real data —
  the pattern in `windows.py:__main__` and `seats.py:__main__`.
- `from __future__ import annotations` at the top. Type hints on public functions. No new
  third-party dependency beyond `cv2`, `numpy`, `scipy`, `ultralytics`.
- Never write to `reports/demo35_ORIG/` or `reports/demo35_scored_ORIG/`.
