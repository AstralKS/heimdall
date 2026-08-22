"""Plan 4.5 -- the deployment fit: B1 + B2 + Fusion fitted on ALL of tier 2, persisted, reloadable.

WHAT THIS IS. Every stage of the pipeline existed already except one object: a FITTED scorer.
`pipeline/demo.py` accepts `scorer=`, and with `scorer=None` the orchestrator's null scorer stamps
every window `category='unscored'`, which is why every demo so far reports exactly that. This file
fits the three pieces once, writes them under `models/anomaly/`, and `load_scorer()` rebuilds them
from disk into the `score_fn(x, mask, meta)` callable the orchestrator wants.

WHAT THIS MODEL IS WORTH -- the only honest description, and it is repeated in the demo's `note=`:
  pooled out-of-fold AP 0.4735 against chance 0.3373, ROC-AUC 0.6552, label-permutation p = 0.0515,
  95% bootstrap CI 0.308-0.652 -- a CI that INCLUDES chance.
It is marginally better than chance and it is NOT validated. Those numbers are COPIED from
`reports/b1_tier2.json` (grouped 5-fold CV over appearance groups, 765 s); nothing here recomputes or
improves them, and no number produced by this file is a capability estimate.

NO HELD-OUT FOLD, DELIBERATELY. B1 is fitted on all 83 bags / 139 windows with the same
hyperparameters `b1_tier2.run_cv` used for its primary row (ch=24, seed=0, and `b1_mil.fit`'s
defaults k_top=3, epochs=120, lr=3e-3, margin=1.0, lam_sparse=8e-3, aug=True). Two reasons, both
stated so neither can be mistaken for an oversight: (1) a deployment model uses all the data it has,
and the CV above -- not this fit -- is the estimate of what it can do; (2) there is no leakage path
into anything the demo shows. Tier 2 is 83 224x224 single-student crops from ExamCheat-MultiV's
real-hall set; the demo is tier-1 corpus footage (V4/DSC_0098.MOV, full hall, 10 seats) that
contributes no crop to tier 2. The in-sample AP below is in-sample. It is a fit diagnostic.

B2's q IS NOT AN OPTIMUM AND IS NOT PRESENTED AS ONE. Plan 4.3's sweep never settled: held-out AUC
was MONOTONE increasing in q (0.782 / 0.819 / 0.846 / 0.873 / 0.892 over q = 0.05..0.40, spread
0.110 > the pre-committed 0.10) so the honesty guard fired and B2 was DEMOTED to a diagnostic /
novelty channel with no q selected. This file therefore uses `b2_normality.fit`'s shipped default
q = 0.20 as a declared convention, not a measured winner. The sweep is re-measured on the real
tier-2 windows below purely as a diagnostic -- it is in-sample, so it cannot reinstate B2, and it is
never allowed to choose q.

DOMAIN SHIFT INTO THE DEMO, unquantified and therefore stated rather than absorbed. Calibration
windows are T=50 (10 s at 5 Hz) from 224x224 crops detected at imgsz 640. The demo's windows are
T=20 (4 s at 5 Hz) from a 1920x1080 hall at imgsz 1280. The fusion's percentile maps are fitted on
tier-2 score distributions, so a demo window's percentile means "where this sits among tier-2
windows", not among comparable ones. How far that shift moves the operating point is not measured.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models import b2_normality as b2                                          # noqa: E402
from models.b1_mil import TopKMIL, average_precision, roc_auc                  # noqa: E402
from models.b1_mil import fit as b1_fit, predict as b1_predict                 # noqa: E402
from models.b1_tier2 import load_tier2                                         # noqa: E402
from models.fusion import CATEGORIES, Fusion, make_score_fn                    # noqa: E402

OUT = Path(__file__).resolve().parent / "anomaly"
CH, K_TOP, SEED = 24, 3, 0            # run_cv's primary row: ch=24, seed=0, k_top from fit's default
Q_B2 = 0.20                           # b2_normality.fit's shipped default -- see the docstring
# Copied verbatim from reports/b1_tier2.json["primary"]. Not recomputed here.
CV = {"pooled_oof_ap": 0.4734991694222928, "pooled_oof_auc": 0.6551948051948052,
      "ci95": [0.30814388119590536, 0.6524004899677889], "perm_p": 0.0514948505149485,
      "chance": 0.3373493975903614, "mean_train_ap": 0.647588061226662, "gap": 0.1740888918043692,
      "protocol": "grouped 5-fold CV, appearance groups at cosine 0.95, reports/b1_tier2.json",
      "verdict": "NOT validated: the 95% CI includes chance and permutation p = 0.0515"}


# ------------------------------------------------------------------ the scorer callable

def _score_fn(net: TopKMIL, gauss: b2.TrimmedGaussian, fusion: Fusion):
    """One construction used by both the in-memory and the reloaded scorer, so the round-trip check
    below compares storage and nothing else."""

    @torch.no_grad()
    def b1_fn(x, mask):
        net.eval()                                    # dropout lives in the head; eval or it is noise
        return net(torch.as_tensor(np.asarray(x, np.float32)),
                   torch.as_tensor(np.asarray(mask, np.float32))).numpy()

    def b2_fn(x, mask):
        return gauss.score(b2.describe(np.asarray(x), np.asarray(mask))[0])

    return make_score_fn(fusion, b1_fn, b2_fn)


def load_scorer(d: Path = OUT):
    """Rebuild B1 + B2 + Fusion from disk and return exactly what `make_score_fn` returns.

    Fusion is rebuilt by re-running `Fusion.fit` on the SAVED calibration triples rather than by
    unpickling its internals: the fit is deterministic (asserted in fusion.py's self-test) and its
    state is three step functions that are far easier to get subtly wrong by hand than to rebuild.
    The derived quantities are then checked against the values written at fit time -- a silently
    mis-saved threshold would change every category while every number still looked plausible.
    """
    cfg = json.loads((d / "scorer.json").read_text(encoding="utf-8"))
    # The comparison below is done through json, not on the live objects: json turns the numeric
    # precision-target keys into strings, so a naive `==` reports a mismatch that is pure encoding.
    # Measured on the first run of this file -- the check fired, and it was the check that was wrong.
    net = TopKMIL(**cfg["b1_arch"])
    net.load_state_dict(torch.load(d / "b1_topkmil.pt", map_location="cpu"))
    net.eval()

    z = np.load(d / "b2_trimmed_gaussian.npz")
    gauss = b2.TrimmedGaussian(z["mu"], z["cov_inv"], float(z["logdet"]), z["center"], z["scale"],
                               float(z["q"]), float(z["thr"]), int(z["n_fit"]), int(z["n_kept"]),
                               [], int(z["n_iter"]))

    c = np.load(d / "fusion_cal.npz")
    fusion = Fusion(**cfg["fusion_args"])
    rep = fusion.fit(c["b1"], c["b2"], c["y"])
    got = {"w": fusion.w, "nov_cut": round(float(fusion._nov_cut), 12),
           "thresholds": rep["thresholds"]}
    got = json.loads(json.dumps(got))
    if got != cfg["fusion_state"]:
        raise RuntimeError(f"fusion state changed on reload: {got} != {cfg['fusion_state']}")
    return _score_fn(net, gauss, fusion)


# ------------------------------------------------------------------ the fit

def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    D = load_tier2()
    n_win, T, d_in = D["x"].shape
    bags = np.array(sorted(set(D["bag"].tolist())))
    y_bag, y_win = D["y_bag"], D["y_bag"][D["bag"]]
    xt, mt, bt = torch.as_tensor(D["x"]), torch.as_tensor(D["mask"]), torch.as_tensor(D["bag"])

    print(f"tier 2: windows {D['x'].shape} bags {len(bags)} "
          f"({int(y_bag.sum())} cheat / {int((1 - y_bag).sum())} normal) "
          f"window positives {int(y_win.sum())}")

    # ---- B1: all bags, no held-out fold (see the docstring; this is the deployment fit)
    t0 = time.time()
    net = b1_fit(xt, mt, bt, torch.as_tensor(y_bag), torch.as_tensor(bags),
                 ch=CH, seed=SEED, d_in=d_in)
    s_bag, s_inst = b1_predict(net, xt, mt, bt, torch.as_tensor(bags))
    ap_bag_in = average_precision(y_bag, s_bag)
    ap_win_in = average_precision(y_win, s_inst)
    print(f"[B1] fitted on ALL {len(bags)} bags in {time.time() - t0:.1f}s | "
          f"params {sum(p.numel() for p in net.parameters()):,} | "
          f"IN-SAMPLE bag AP {ap_bag_in:.4f} AUC {roc_auc(y_bag, s_bag):.4f} | "
          f"IN-SAMPLE window AP {ap_win_in:.4f}")
    print(f"     IN-SAMPLE. NOT a capability estimate. The estimate is the CV: OOF AP "
          f"{CV['pooled_oof_ap']:.4f} vs chance {CV['chance']:.4f}, perm p {CV['perm_p']:.4f}, "
          f"CI {CV['ci95'][0]:.3f}-{CV['ci95'][1]:.3f} (includes chance).")

    # ---- B2: trimmed Gaussian on the same windows' descriptors
    desc, usable = b2.describe(D["x"], D["mask"])
    gauss = b2.fit(desc[usable], q=Q_B2)
    s2 = gauss.score(desc)
    print(f"[B2] descriptor {desc.shape} | usable for the covariance {int(usable.sum())}/{n_win} "
          f"(< {b2.MIN_OBS} observed cells excluded from the fit, still scored) | "
          f"q {Q_B2} kept {gauss.n_kept} iters {gauss.n_iter} thr {gauss.thr:.2f} | "
          f"flag rate {float(gauss.flag(desc).mean()):.3f}")
    # DIAGNOSTIC ONLY. In-sample, on real windows, and it does NOT select q. 4.3 demoted B2 and
    # refused to pick a q post hoc; that stands until a HELD-OUT sweep on real windows exists.
    swp = [(q, round(average_precision(y_win, b2.fit(desc[usable], q=q).score(desc)), 4))
           for q in b2.QS]
    print(f"     in-sample q sweep (DIAGNOSTIC, selects nothing): "
          f"{ {q: a for q, a in swp} } vs chance AP {y_win.mean():.4f}")

    # ---- Fusion on the window-level scores with the bag label carried down to each window
    fus_args = {"per_student": False}
    fusion = Fusion(**fus_args)
    rep = fusion.fit(s_inst, s2, y_win)
    print(f"[F]  w selected {rep['w_selected']} (b2_used {rep['b2_used']}) | "
          f"AP b1 {rep['ap_b1_alone']} b2 {rep['ap_b2_alone']} fused {rep['ap_fused']} "
          f"gain {rep['gain_over_b1']} | bootstrap veto wins "
          f"{rep['bootstrap']['frac_resamples_fused_wins']} (needs >= 0.95)")
    print(f"     w sweep {rep['w_sweep']}")
    for tgt, th in rep["thresholds"].items():
        print(f"     precision target {tgt}: {th}")
    if not rep["b2_used"]:
        print("     B2 CONTRIBUTED NOTHING: w=0.0 was kept, so the fused score IS B1's percentile. "
              "Not overridden. The novelty channel still reports B2 separately.")

    # ---- persist
    torch.save(net.state_dict(), OUT / "b1_topkmil.pt")
    np.savez(OUT / "b2_trimmed_gaussian.npz", mu=gauss.mu, cov_inv=gauss.cov_inv,
             logdet=gauss.logdet, center=gauss.center, scale=gauss.scale, q=gauss.q, thr=gauss.thr,
             n_fit=gauss.n_fit, n_kept=gauss.n_kept, n_iter=gauss.n_iter)
    np.savez(OUT / "fusion_cal.npz", b1=s_inst.astype(np.float64), b2=s2.astype(np.float64),
             y=y_win.astype(np.float64))
    prov = {"fitted_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_bags": int(len(bags)),
            "n_windows": int(n_win), "T": int(T), "d_in": int(d_in),
            "n_bag_pos": int(y_bag.sum()), "n_window_pos": int(y_win.sum()),
            "held_out_fold": None, "b1_hparams": {"ch": CH, "k_top": K_TOP, "seed": SEED,
                                                  "epochs": 120, "lr": 3e-3, "margin": 1.0,
                                                  "lam_sparse": 8e-3, "aug": True},
            "in_sample_bag_ap": round(float(ap_bag_in), 4),
            "in_sample_window_ap": round(float(ap_win_in), 4),
            "in_sample_note": "in-sample, NOT a capability estimate",
            "cv_copied_from_reports_b1_tier2_json": CV,
            "b2_q": Q_B2, "b2_q_note": "code default; 4.3's sweep never settled and demoted B2",
            "b2_q_sweep_in_sample_diagnostic": {q: a for q, a in swp},
            "w_selected": rep["w_selected"], "b2_used": rep["b2_used"],
            "fusion": {k: rep[k] for k in ("ap_b1_alone", "ap_b2_alone", "ap_fused",
                                           "gain_over_b1", "bootstrap", "thresholds",
                                           "novelty_cut_pct", "n_cal", "n_pos_cal")},
            "elapsed_s": round(time.time() - t_all, 1)}
    (OUT / "scorer.json").write_text(json.dumps(
        {"b1_arch": {"d_in": int(d_in), "ch": CH, "k_top": K_TOP, "p_drop": 0.2},
         "fusion_args": fus_args,
         "fusion_state": {"w": fusion.w, "nov_cut": round(float(fusion._nov_cut), 12),
                          "thresholds": rep["thresholds"]},
         "provenance": prov}, indent=1), encoding="utf-8")

    # ---- persistence round trip: identical scores before and after, not merely similar
    probe = slice(0, min(24, n_win))
    meta = [{"sid": i, "coverage": float(D["cov"][i]), "t0": 0.0} for i in range(*probe.indices(n_win))]
    before = _score_fn(net, gauss, fusion)(D["x"][probe], D["mask"][probe], meta)
    after = load_scorer()(D["x"][probe], D["mask"][probe], meta)
    bad = [(i, k, before[i][k], after[i][k]) for i in range(len(before))
           for k in before[i] if before[i][k] != after[i][k]]
    if bad:
        raise RuntimeError(f"reload changed {len(bad)} field(s), e.g. {bad[:3]}")
    print(f"[P]  round trip: {len(before)} windows x {len(before[0])} fields identical after reload "
          f"| files {sorted(p.name for p in OUT.iterdir())}")

    print("\nPROVENANCE " + json.dumps(prov, indent=1))
    cats = {c: sum(1 for r in before if r["category"] == c) for c in CATEGORIES}
    print(f"\nsanity, calibration windows scored through the reloaded scorer: {cats} "
          f"(these are tier-2 crops, not the demo)")
    return prov


if __name__ == "__main__":
    main()
