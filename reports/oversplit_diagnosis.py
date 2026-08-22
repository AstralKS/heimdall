"""Is n_seats still falling at the top of the merge_frac sweep? (Phase 2.2 over-split diagnosis)

Settles the MERGE_FRACS question in notebooks/modal/pipeline_app.py: for the 71/521 videos whose
plateau-elbow selection returned the sweep MAXIMUM (merge_frac 4.0), has n_seats plateaued (=> the
cannot-link constraint is vetoing duplicate-detection fragments, a different bug) or is it still
falling (=> the sweep range is merely too short)?

Pure analysis of reports/modal_corpus.json. No video processing, no re-runs.
Run: PYTHONUTF8=1 PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe reports/oversplit_diagnosis.py
"""
import json
import statistics as st
from collections import Counter
from pathlib import Path

from scipy.stats import mannwhitneyu

SRC, DST = Path("reports/modal_corpus.json"), Path("reports/oversplit_diagnosis.json")
TOP, MID, LO, OVER = 4.0, 3.0, 2.0, 1.2
P = print
VERDICT = ("STILL FALLING by the plan's letter (71/71), but the test as written is CIRCULAR and the"
 " magnitude is negligible: median drop 3.0->4.0 is 1 seat, 26/71 clipped videos land EXACTLY on the"
 " physical floor n_seats==peak_concurrent, only 6/71 exceed seats_per_peak 1.2. Duplicate detection"
 " is NOT SUPPORTED: both of its signatures go null once track count is controlled"
 " (dets_per_frame/peak AUC 0.52-0.60, cannot_link_density AUC 0.43-0.48, all p>0.3), and every raw"
 " separation is explained by clipped videos simply being more crowded (peak median 17 vs 11, bare"
 " peak_concurrent AUC 0.721). So neither the radius nor the cannot-link veto is a live bug for"
 " 65/71. For the 6 real over-splits radius is asymptotically hopeless (extrapolated merge_frac"
 " 16-128 to reach peak), which points AWAY from radius -- but the saved fields cannot see"
 " within-frame duplicates at all, so that residual mechanism stays formally undecided.")
NOTES = {
 "flag_is_tautological": "mf_at_boundary is TRUE iff n_seats(3.0)>n_seats(4.0): the elbow takes the"
 " smallest merge_frac reaching the sweep minimum, so ANY strict drop at the last step forces"
 " boundary selection whatever its size (71/71 clipped drop, 0/450 non-clipped). Asking whether the"
 " clipped set is still falling is circular -- direction is fixed by the definition, so only"
 " MAGNITUDE and distance-to-floor carry information.",
 "peak_concurrent_is_a_det_count": "id_metrics builds per_frame as a LIST of sids, so"
 " peak_concurrent = max DETECTIONS per frame, not max distinct people (verified invariant across"
 " all 11 sweep rows of all 521 videos). Duplicate boxes INFLATE it, so (a) dets_per_frame/peak is"
 " bounded by 1 and can never exceed a peak-based expectation, and (b) seats_per_peak is biased DOWN"
 " by duplicates: a video where every student got two boxes reads seats_per_peak 1.0 and looks"
 " perfect. A blind spot, not a result.",
 "what_would_settle_it": "The radius-independent floor on n_seats is the chromatic number (>= max"
 " clique) of the cannot-link co-occurrence graph. Only its vertex count (n_track_ids) and edge count"
 " (cannot_link_pairs) are saved, and the edge-only bound k>=n^2/(n^2-2m) is far too weak to bind"
 " (1.33-4.74 vs actual n_seats 14-26). Needed, all cheap: (1) build_seats' own peak_concurrent = max"
 " distinct TRACK IDS per frame, whose gap to the det-count version IS the duplicate-box rate; (2)"
 " greedy colouring / max clique of the cannot-link matrix; (3) same-frame box IoU distribution.",
 "confounds": "Clipped videos are more crowded (peak median 17 vs 11) and V5-enriched (26.9% of V5"
 " clipped vs 6.3% of V3). V5/DSC_0197.MOV read 2 frames/1 det/0 tracks -> the corpus's only negative"
 " excess; non-clipped, so it perturbs no clipped statistic.",
 "q4_conclusion": "DOES NOT SUPPORT duplicate detection, and the support it appears to give"
 " unstratified is an artefact. Raw AUCs separate (n_track_ids/peak 0.756, switch_rate 0.716,"
 " dets_per_frame 0.715) but so does bare peak_concurrent (0.721) and duration (0.604): clipped"
 " videos are just more crowded. The two metrics that are duplicate SIGNATURES rather than crowding"
 " proxies both go null inside track-count strata -- dets_per_frame/peak AUC 0.595/0.569/0.517/0.564"
 " (p 0.43/0.32/0.78/0.58) and cannot_link_density AUC 0.164/0.477/0.461/0.426 (p 0.002/0.73/0.52/"
 "0.52, the one significant bin holding only 6 clipped videos). cannot_link_density's headline AUC"
 " 0.273 is therefore mostly the C(n,2) normalisation reacting to clipped videos having more tracks"
 " (median 24 vs 14), NOT extra co-occurrence edges. This is an unsupported null, not a positive"
 " refutation: see peak_concurrent_is_a_det_count -- duplicates cancel out of every ratio built on"
 " peak_concurrent, so these fields are structurally blind to the mechanism.",
}
RATIOS = [("n_track_ids_per_peak", lambda r: r["n_track_ids"] / max(r["peak_concurrent"], 1)),
          ("switch_rate", lambda r: r["switch_rate"]),
          ("dets_per_frame", lambda r: r["n_dets"] / max(r["n_frames_read"], 1)),
          ("dets_per_frame_over_peak",
           lambda r: r["n_dets"] / max(r["n_frames_read"], 1) / max(r["peak_concurrent"], 1)),
          ("cannot_link_density", lambda r: r["cannot_link_pairs"]
           / max(r["n_track_ids"] * (r["n_track_ids"] - 1) / 2, 1)),
          ("peak_concurrent_CONFOUND", lambda r: r["peak_concurrent"]),
          ("duration_s_CONFOUND", lambda r: r["duration_s"])]
DROPS = ("n_seats_drop_2.0_to_4.0", "n_seats_drop_3.0_to_4.0")


def sw(r, mf, k="n_seats"):
    return next(e[k] for e in r["merge_sweep"] if e["merge_frac"] == mf)


def dist(xs, dec=3):
    xs = [round(x, dec) for x in xs]
    z = sum(1 for x in xs if x <= 0)
    return {"n": len(xs), "median": st.median(xs), "mean": round(st.fmean(xs), dec), "min": min(xs),
            "max": max(xs), "n_zero_or_less": z, "n_positive": len(xs) - z,
            "frac_zero": round(z / len(xs), 4),
            "hist": {str(k): v for k, v in sorted(Counter(xs).items())}}


def block(g):
    """Q1 + Q2: plateau test on n_seats and seats_per_peak, plus distance to the physical floor."""
    return {"n_videos": len(g), "phases": dict(sorted(Counter(r["phase"] for r in g).items())),
            DROPS[0]: dist(sw(r, LO) - sw(r, TOP) for r in g),
            DROPS[1]: dist(sw(r, MID) - sw(r, TOP) for r in g),
            "seats_per_peak_at_2.0": dist(sw(r, LO, "seats_per_peak") for r in g),
            "seats_per_peak_at_4.0": dist(sw(r, TOP, "seats_per_peak") for r in g),
            "seats_per_peak_drop_2.0_to_4.0": dist(
                sw(r, LO, "seats_per_peak") - sw(r, TOP, "seats_per_peak") for r in g),
            "n_seats_minus_peak_at_4.0": dist(sw(r, TOP) - r["peak_concurrent"] for r in g),
            "n_at_physical_floor": sum(1 for r in g if sw(r, TOP) <= r["peak_concurrent"])}


def compare(a, b, f, label):
    """Medians + Mann-Whitney U + AUC of f as a classifier of "clipped"."""
    xa, xb = [f(r) for r in a], [f(r) for r in b]
    u, p = mannwhitneyu(xa, xb, alternative="two-sided")
    return {"metric": label, "median_clipped": round(st.median(xa), 4),
            "median_nonclipped": round(st.median(xb), 4), "mwu_u": round(float(u), 1),
            "mwu_p": float(f"{p:.3e}"), "auc": round(float(u) / (len(xa) * len(xb)), 4)}


def row(r):
    """Q5 row + how much excess-over-peak a DOUBLING of the radius (2.0->4.0) actually bought."""
    e2, e4 = sw(r, LO) - r["peak_concurrent"], sw(r, TOP) - r["peak_concurrent"]
    n, m = r["n_track_ids"], r["cannot_link_pairs"]
    return {"phase": r["phase"], "file": r["file"], "n_seats_at_4.0": sw(r, TOP),
            "seats_per_peak_at_4.0": sw(r, TOP, "seats_per_peak"),
            "peak_concurrent": r["peak_concurrent"], "n_track_ids": n,
            "switch_rate": r["switch_rate"], "cannot_link_pairs": m,
            "seat_pitch_px": r["seat_pitch_px"], "duration_s": r["duration_s"],
            "n_seats_at_2.0_3.0_4.0": [sw(r, LO), sw(r, MID), sw(r, TOP)],
            "excess_over_peak_at_2.0": e2, "excess_over_peak_at_4.0": e4,
            "frac_excess_closed_by_doubling": round((e2 - e4) / e2, 3) if e2 > 0 else None,
            # EXTRAPOLATION ONLY, at the observed 2.0->4.0 rate; the real decay decelerates
            "extrapolated_merge_frac_to_reach_peak": round(TOP * 2 ** (e4 / (e2 - e4)), 1)
            if e2 > e4 and e4 > 0 else (TOP if e4 <= 0 else None),
            # rigorous but WEAK floor on any clustering of the cannot-link graph: k >= n^2/(n^2-2m)
            "edge_count_lower_bound_on_n_seats": round(n * n / (n * n - 2 * m), 2)
            if n * n > 2 * m else None}


def main():
    vids = json.load(open(SRC))["videos"]
    good = [r for r in vids if r.get("merge_sweep")]
    clip = [r for r in good if r["mf_at_boundary"]]
    nonc = [r for r in good if not r["mf_at_boundary"]]
    spp4 = lambda r: sw(r, TOP, "seats_per_peak")                            # noqa: E731
    over = sorted([r for r in clip if spp4(r) > OVER], key=lambda r: -spp4(r))
    pm = st.median([r["peak_concurrent"] for r in good])
    strat = {t: {"n_clipped": len(a), "n_nonclipped": len(b),
                 "tests": [compare(a, b, f, n) for n, f in RATIOS[:4]]}
             for t, k in (("peak_le_median", lambda r: r["peak_concurrent"] <= pm),
                          ("peak_gt_median", lambda r: r["peak_concurrent"] > pm))
             for a, b in [([r for r in clip if k(r)], [r for r in nonc if k(r)])]}
    # cannot_link_density divides by C(n,2) and clipped videos have more tracks (median 24 vs 14),
    # so it MUST be re-tested inside track-count strata before any of its signal is believed.
    tstrat = {f"n_track_ids_{lo}_{hi}": {"n_clipped": len(a), "n_nonclipped": len(b),
              "tests": [compare(a, b, f, n) for n, f in RATIOS[3:5]]
              if min(len(a), len(b)) >= 5 else "too few videos in stratum"}
              for lo, hi in ((3, 12), (13, 20), (21, 30), (31, 10 ** 9))
              for a, b in [([r for r in clip if lo <= r["n_track_ids"] <= hi],
                            [r for r in nonc if lo <= r["n_track_ids"] <= hi])]}
    out = {
     "source": str(SRC), "sweep_merge_fracs": [e["merge_frac"] for e in good[0]["merge_sweep"]],
     "n_records": len(vids), "n_analyzed": len(good), "verdict": VERDICT, "caveats": NOTES,
     "excluded": [{"phase": r["phase"], "file": r["file"], "error": r.get("error")}
                  for r in vids if not r.get("merge_sweep")],
     "n_clipped_at_4.0": len(clip), "frac_clipped": round(len(clip) / len(good), 4),
     "sid_collision_veto_rows_fired": sum(e["sid_collisions"] > 0 for r in good
                                          for e in r["merge_sweep"]),
     "sweep_rows_total": len(good) * len(good[0]["merge_sweep"]),
     "q1_q2_clipped_71": block(clip), "q1_q2_control_all_521": block(good),
     "q1_q2_control_nonclipped_450": block(nonc),
     "q3_oversplit_at_4.0": {
      "threshold": OVER, "clipped_n_over": len(over),
      "clipped_frac_over": round(len(over) / len(clip), 4),
      "clipped_phases_of_over": dict(sorted(Counter(r["phase"] for r in over).items())),
      "clipped_phase_base_rates": dict(sorted(Counter(r["phase"] for r in clip).items())),
      "corpus_phase_base_rates": dict(sorted(Counter(r["phase"] for r in good).items())),
      "nonclipped_n_over": sum(spp4(r) > OVER for r in nonc),
      "all_521_n_over": sum(spp4(r) > OVER for r in good),
      "frac_of_excess_closed_by_doubling_radius": dist(
       [(sw(r, LO) - sw(r, TOP)) / (sw(r, LO) - r["peak_concurrent"])
        for r in clip if sw(r, LO) - r["peak_concurrent"] > 0], 4),
      "the_over_split_videos": [row(r) for r in over]},
     "q4_duplicate_detection_test": {
      "n_clipped": len(clip), "n_nonclipped": len(nonc), "conclusion": NOTES["q4_conclusion"],
      "tests": [compare(clip, nonc, f, n) for n, f in RATIOS],
      "crowding_stratified_control": {"peak_median": pm, **strat},
      "track_count_stratified_control": tstrat},
     "q5_worst_10_clipped_by_seats_per_peak_at_4.0":
        [row(r) for r in sorted(clip, key=lambda r: -spp4(r))[:10]]}
    DST.write_text(json.dumps(out, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ printed summary (ascii)
    P(f"=== OVER-SPLIT DIAGNOSIS: {len(good)} videos analysed, {len(clip)} clipped at merge_frac "
      f"4.0 ({out['frac_clipped']:.1%}) ===\nclipped phases {out['q1_q2_clipped_71']['phases']}  "
      f"corpus {out['q1_q2_control_all_521']['phases']}\n\n[0] THE FLAG IS TAUTOLOGICAL: clipped "
      f"with drop(3.0->4.0)>0 = {len(clip)}/{len(clip)}; non-clipped = 0/{len(nonc)}.  "
      f"sid_collisions veto fired on {out['sid_collision_veto_rows_fired']}/"
      f"{out['sweep_rows_total']} sweep rows (never).")
    for k, lbl in (("q1_q2_clipped_71", "CLIPPED(71)"), ("q1_q2_control_all_521", "ALL(521)")):
        b = out[k]
        P(f"\n[1] {lbl}")
        for f in DROPS:
            d = b[f]
            P(f"    {f:24s} median={d['median']:<4} plateaued={d['n_zero_or_less']:>3} "
              f"falling={d['n_positive']:>3} max={d['max']}  hist={d['hist']}")
        P(f"[2] {lbl} seats_per_peak median 2.0={b['seats_per_peak_at_2.0']['median']} -> 4.0="
          f"{b['seats_per_peak_at_4.0']['median']}  drop median="
          f"{b['seats_per_peak_drop_2.0_to_4.0']['median']}  plateaued="
          f"{b['seats_per_peak_drop_2.0_to_4.0']['n_zero_or_less']}/{b['n_videos']}\n    "
          f"n_seats-peak @4.0 hist={b['n_seats_minus_peak_at_4.0']['hist']}  AT PHYSICAL FLOOR="
          f"{b['n_at_physical_floor']}/{b['n_videos']}")
    q = out["q3_oversplit_at_4.0"]
    P(f"\n[3] seats_per_peak > {OVER} at mf=4.0: clipped {q['clipped_n_over']}/{len(clip)} "
      f"({q['clipped_frac_over']:.1%}) phases={q['clipped_phases_of_over']} | non-clipped "
      f"{q['nonclipped_n_over']}/{len(nonc)} | all521 {q['all_521_n_over']}/{len(good)}\n    frac of"
      f" excess-over-peak closed by DOUBLING radius 2.0->4.0: median="
      f"{q['frac_of_excess_closed_by_doubling_radius']['median']}")
    for w in q["the_over_split_videos"]:
        P(f"    {w['phase']}/{w['file']:16s} excess {w['excess_over_peak_at_2.0']:2d}->"
          f"{w['excess_over_peak_at_4.0']:2d} closed={w['frac_excess_closed_by_doubling']}  "
          f"extrapolated mf to reach peak ~{w['extrapolated_merge_frac_to_reach_peak']}  "
          f"edge-bound={w['edge_count_lower_bound_on_n_seats']}")
    P("\n[4] clipped vs non-clipped  (AUC 0.5 = no separation)")
    for t in out["q4_duplicate_detection_test"]["tests"]:
        P(f"    {t['metric']:26s} clip={t['median_clipped']:>9}  non={t['median_nonclipped']:>9}"
          f"  AUC={t['auc']:.3f}  p={t['mwu_p']:.2e}")
    for tag, s in strat.items():
        P(f"    -- crowding {tag} (n={s['n_clipped']}/{s['n_nonclipped']}): "
          + ", ".join(f"{x['metric']}={x['auc']:.3f}" for x in s["tests"]))
    for tag, s in tstrat.items():
        P(f"    -- {tag} (n={s['n_clipped']}/{s['n_nonclipped']}): "
          + (", ".join(f"{x['metric']}={x['auc']:.3f}(p={x['mwu_p']:.2f})" for x in s["tests"])
             if isinstance(s["tests"], list) else s["tests"]))
    P("\n[5] worst 10 clipped by seats_per_peak @4.0\n    phase file                 ns4  spp4 peak"
      " ntid  switch   clp  ns@2/3/4")
    for w in out["q5_worst_10_clipped_by_seats_per_peak_at_4.0"]:
        P(f"    {w['phase']:5s} {w['file']:20s} {w['n_seats_at_4.0']:3d} "
          f"{w['seats_per_peak_at_4.0']:.3f} {w['peak_concurrent']:4d} {w['n_track_ids']:4d} "
          f"{w['switch_rate']:7.4f} {w['cannot_link_pairs']:5d}  {w['n_seats_at_2.0_3.0_4.0']}")
    P(f"\nVERDICT: {VERDICT}\nwrote {DST}")


if __name__ == "__main__":
    main()
