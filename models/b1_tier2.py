"""Plan 4.2 — B1's REAL fit: TopKMIL on the tier-2 labelled windows (83 crops, 28 cheat / 55 normal).

Everything before this file was harness validation on synthetic bags. This is the only supervised
number in the project measured on real footage, so the protocol is pre-committed and nothing here
tunes toward a better score:

  * Splits are grouped by APPEARANCE (cosine >= 0.95 single-linkage over each crop's 768-d thumbnail
    signature, the same union-find the extraction kernel used). `phase` is constant across all 83
    crops so phase holdout is unavailable; 0.90 chains 30 crops into one component, which would put
    31% of the windows in one fold, so 0.95 it is (76 groups, largest 4, 72 singletons).
  * A bag is a crop. No bag straddles a split -- asserted below, and true by construction since a
    bag has exactly one group.
  * Grouped 5-fold CV, per-fold AP plus pooled out-of-fold AP with a bootstrap CI over bags.
  * The negative control from the synthetic self-test: shuffle TRAIN bag labels, refit, score against
    TRUE test labels, 3 seeds. If it lands near the true-label AP the result is meaningless.
  * Train AP and test AP are reported separately everywhere, because the synthetic harness measured
    generalisation gaps up to +0.652 at this bag count.

MIL CAVEAT, measured: the windows-per-crop histogram is {1:42, 2:30, 3:8, 4:2, 5:1}. For 42 of 83
bags there is exactly one instance, so "multiple-instance" degenerates to plain instance
classification for half the data, and the top-K pooling can only matter on the other 41.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.b1_mil import average_precision, fit, predict, roc_auc  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "reports" / "k_tier2"
OUT = Path(__file__).resolve().parent.parent / "reports" / "b1_tier2.json"
THR_SIG, K_FOLDS, N_BOOT = 0.95, 5, 2000


# ------------------------------------------------------------------ data

def load_tier2(d: Path = DATA) -> dict:
    """One record per crop. `coverage` is n_obs/T, read from the per-window meta, not recomputed."""
    X, M, BAG, COV, DOM, Y, SIG, NAMES = [], [], [], [], [], [], [], []
    for bi, f in enumerate(sorted(d.glob("tier2_*.npz"))):
        z = np.load(f, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        n = z["x"].shape[0]
        assert len(meta) == n == z["mask"].shape[0] == z["label"].shape[0]
        assert len(set(z["label"].tolist())) == 1, f"{f.name}: mixed labels inside one bag"
        X.append(z["x"]); M.append(z["mask"])
        BAG += [bi] * n
        COV += [float(m["coverage"]) for m in meta]
        DOM += [bool(m["is_dominant_sid"]) for m in meta]
        Y.append(int(z["label"][0])); SIG.append(z["sig"]); NAMES.append(f.stem)
    return {"x": np.concatenate(X).astype(np.float32), "mask": np.concatenate(M).astype(np.float32),
            "bag": np.array(BAG), "cov": np.array(COV, np.float32), "dom": np.array(DOM),
            "y_bag": np.array(Y), "sig": np.stack(SIG), "names": NAMES}


def appearance_groups(sig: np.ndarray, thr: float = THR_SIG) -> np.ndarray:
    """Single-linkage transitive closure of cosine >= thr -- identical to the extraction kernel."""
    s = sig / np.maximum(np.linalg.norm(sig, axis=1, keepdims=True), 1e-9)
    parent = list(range(len(s)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(s @ s.T >= thr, 1))):
        parent[find(int(i))] = find(int(j))
    root: dict[int, int] = {}
    return np.array([root.setdefault(find(i), len(root)) for i in range(len(s))])


def grouped_folds(groups: np.ndarray, k: int = K_FOLDS) -> np.ndarray:
    """GroupKFold: largest group to the currently smallest fold. Deterministic, no shuffling."""
    sizes = sorted(((int((groups == g).sum()), int(g)) for g in np.unique(groups)), reverse=True)
    load, gf = [0] * k, {}
    for n, g in sizes:
        f = int(np.argmin(load))
        gf[g], load[f] = f, load[f] + n
    return np.array([gf[int(g)] for g in groups])


# ------------------------------------------------------------------ metrics

def bootstrap_ci(y: np.ndarray, s: np.ndarray, n: int = N_BOOT, seed: int = 0) -> list[float]:
    """Percentile CI over BAGS (the sampling unit), draws with <2 classes discarded."""
    rs = np.random.default_rng(seed)
    aps = []
    for _ in range(n):
        i = rs.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            aps.append(average_precision(y[i], s[i]))
    return [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5)), len(aps)]


def perm_p(y: np.ndarray, s: np.ndarray, n: int = 10000, seed: int = 0) -> dict:
    """Label-permutation null for the pooled OOF AP: P(AP_null >= AP_observed).

    Needed because the bootstrap CI answers "how precise is this AP", not "is it above chance", and
    at 28 positives those two questions have different answers.
    """
    rs = np.random.default_rng(seed)
    obs = average_precision(y, s)
    null = np.array([average_precision(rs.permutation(y), s) for _ in range(n)])
    return {"p": float((int((null >= obs).sum()) + 1) / (n + 1)), "null_mean": float(null.mean()),
            "null_p95": float(np.percentile(null, 95))}


def f1_confusion(y: np.ndarray, s: np.ndarray) -> dict:
    best = None
    for t in np.unique(s):
        p = (s >= t).astype(int)
        tp, fp = int((p * y).sum()), int((p * (1 - y)).sum())
        fn, tn = int(((1 - p) * y).sum()), int(((1 - p) * (1 - y)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if best is None or f1 > best["f1"]:
            best = {"thr": float(t), "f1": float(f1), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}
    return best


# ------------------------------------------------------------------ CV

def subset(D: dict, which: str) -> np.ndarray:
    if which == "all":
        return np.ones(len(D["bag"]), bool)
    if which == "dominant":
        return D["dom"].copy()
    if which == "cov>=0.3":
        return D["cov"] >= 0.3
    raise ValueError(which)


def run_cv(D: dict, folds: np.ndarray, which: str, ch: int, *, shuffle_seed: int | None = None,
           seed: int = 0) -> dict:
    """Grouped CV. Returns per-fold train/test AP and the pooled out-of-fold scores."""
    keep = subset(D, which)
    bag, y_bag = D["bag"][keep], D["y_bag"]
    live = np.array(sorted(set(bag.tolist())))                 # bags that still have >=1 window
    F_of_win = folds[bag]                                      # fold of the bag each window belongs to
    xt = torch.as_tensor(D["x"][keep]); mt = torch.as_tensor(D["mask"][keep])
    bt = torch.as_tensor(bag)
    oof_s, oof_y, oof_b, per_fold = [], [], [], []
    for f in range(K_FOLDS):
        te_b = np.array([b for b in live if folds[b] == f])
        tr_b = np.array([b for b in live if folds[b] != f])
        assert not (set(te_b.tolist()) & set(tr_b.tolist())), "a bag straddles the split"
        ytr = y_bag[tr_b].copy()
        if shuffle_seed is not None:
            ytr = ytr[np.random.default_rng(shuffle_seed + 100 * f).permutation(len(ytr))]
        if ytr.sum() == 0 or ytr.sum() == len(ytr) or len(te_b) == 0:
            per_fold.append({"fold": f, "skipped": "degenerate train/test labels"})
            continue
        trm, tem = np.isin(bag, tr_b), np.isin(bag, te_b)
        assert not (trm & tem).any(), "a window is in both splits"
        assert (trm | tem).all(), "a window fell out of both splits"
        assert len(set(F_of_win[trm].tolist()) & set(F_of_win[tem].tolist())) == 0, \
            "a bag's windows are split across folds"
        t0 = time.time()
        net = fit(xt[trm], mt[trm], bt[trm], torch.as_tensor(ytr), torch.as_tensor(tr_b),
                  ch=ch, seed=seed, d_in=D["x"].shape[2])
        s_tr, _ = predict(net, xt[trm], mt[trm], bt[trm], torch.as_tensor(tr_b))
        s_te, _ = predict(net, xt[tem], mt[tem], bt[tem], torch.as_tensor(te_b))
        yte = y_bag[te_b]
        ap_tr = average_precision(ytr, s_tr)
        ap_te = average_precision(yte, s_te) if 0 < yte.sum() < len(yte) else float("nan")
        per_fold.append({"fold": f, "n_train": len(tr_b), "n_test": len(te_b),
                         "test_pos": int(yte.sum()), "train_ap": ap_tr, "test_ap": ap_te,
                         "test_auc": roc_auc(yte, s_te) if 0 < yte.sum() < len(yte) else float("nan"),
                         "chance": float(yte.mean()), "secs": round(time.time() - t0, 1)})
        oof_s.append(s_te); oof_y.append(yte); oof_b.append(te_b)
    s, y = np.concatenate(oof_s), np.concatenate(oof_y)
    tr_aps = [p["train_ap"] for p in per_fold if "train_ap" in p]
    te_aps = [p["test_ap"] for p in per_fold if "test_ap" in p and np.isfinite(p["test_ap"])]
    ap = average_precision(y, s)
    return {"which": which, "ch": ch, "shuffle_seed": shuffle_seed,
            "n_windows": int(keep.sum()), "n_bags": len(live), "n_pos": int(y.sum()),
            "chance": float(y.mean()), "pooled_oof_ap": ap, "ci95": bootstrap_ci(y, s),
            "pooled_oof_auc": roc_auc(y, s), "mean_fold_test_ap": float(np.mean(te_aps)),
            "mean_train_ap": float(np.mean(tr_aps)), "gap": float(np.mean(tr_aps)) - ap,
            "confusion_f1max": f1_confusion(y, s), "perm_null": perm_p(y, s), "per_fold": per_fold,
            "oof_bags": np.concatenate(oof_b).tolist(), "oof_scores": s.tolist(),
            "oof_y": y.astype(int).tolist()}


def line(r: dict, tag: str) -> None:
    lo, hi, nb = r["ci95"]
    print(f"  {tag:26s} bags {r['n_bags']:3d} win {r['n_windows']:3d} | OOF AP {r['pooled_oof_ap']:.3f} "
          f"[{lo:.3f},{hi:.3f}] AUC {r['pooled_oof_auc']:.3f} | train AP {r['mean_train_ap']:.3f} "
          f"gap {r['gap']:+.3f} | chance {r['chance']:.3f} perm p {r['perm_null']['p']:.4f}",
          flush=True)


if __name__ == "__main__":
    t_all = time.time()
    D = load_tier2()
    G = appearance_groups(D["sig"])
    F = grouped_folds(G)
    npb = np.bincount(D["bag"])
    hist = {int(k): int(v) for k, v in sorted(zip(*np.unique(npb, return_counts=True)))}
    gsz = np.bincount(G)
    print(f"windows {D['x'].shape} mask {D['mask'].shape} | bags {len(D['y_bag'])} "
          f"({int(D['y_bag'].sum())} cheat / {int((1 - D['y_bag']).sum())} normal)")
    print(f"groups@{THR_SIG} {len(gsz)} largest {gsz.max()} singletons {int((gsz == 1).sum())} | "
          f"windows/bag {hist} | single-instance bags {hist.get(1, 0)}")
    print("fold sizes " + str([{"f": f, "bags": int((F == f).sum()),
                               "pos": int(D["y_bag"][F == f].sum())} for f in range(K_FOLDS)]))
    print(f"coverage: dominant mean {D['cov'][D['dom']].mean():.3f} n={int(D['dom'].sum())} | "
          f"non-dominant mean {D['cov'][~D['dom']].mean():.3f} n={int((~D['dom']).sum())}")
    hi = D["cov"] >= 0.3
    print(f"subset overlap: dominant&cov>=0.3 {int((D['dom'] & hi).sum())} | "
          f"dominant&cov<0.3 {int((D['dom'] & ~hi).sum())} | "
          f"non-dominant&cov>=0.3 {int((~D['dom'] & hi).sum())}")

    print("\n[1] PRIMARY: all windows, ch=24")
    main = run_cv(D, F, "all", 24)
    line(main, "true labels ch=24")
    for p in main["per_fold"]:
        print(f"    fold {p['fold']} n_te {p['n_test']:2d} pos {p['test_pos']:2d} "
              f"train AP {p['train_ap']:.3f} test AP {p['test_ap']:.3f} "
              f"chance {p['chance']:.3f} ({p['secs']}s)")
    c = main["confusion_f1max"]
    print(f"  F1-max {c['f1']:.3f} at thr {c['thr']:.3f}: tp {c['tp']} fp {c['fp']} "
          f"fn {c['fn']} tn {c['tn']} (P {c['precision']:.3f} R {c['recall']:.3f})")

    print("\n[2] NEGATIVE CONTROL: shuffled TRAIN labels, scored on TRUE test labels")
    ctrl = [run_cv(D, F, "all", 24, shuffle_seed=s) for s in (7, 8, 9)]
    for s, r in zip((7, 8, 9), ctrl):
        line(r, f"shuffle seed {s}")
    cap = [r["pooled_oof_ap"] for r in ctrl]
    print(f"  shuffled mean {np.mean(cap):.3f} spread {max(cap) - min(cap):.3f}  "
          f"(true {main['pooled_oof_ap']:.3f}, chance {main['chance']:.3f})")

    print("\n[3] ABLATION coverage (ch=24)")
    abl_cov = {w: (main if w == "all" else run_cv(D, F, w, 24)) for w in
               ("all", "dominant", "cov>=0.3")}
    for w, r in abl_cov.items():
        line(r, w)

    print("\n[4] ABLATION capacity (all windows)")
    abl_ch = {"24": main, "8": run_cv(D, F, "all", 8)}
    for k, r in abl_ch.items():
        line(r, f"ch={k}")

    OUT.write_text(json.dumps({
        "data": {"n_bags": len(D["y_bag"]), "n_windows": int(D["x"].shape[0]),
                 "bag_pos": int(D["y_bag"].sum()), "window_pos": int(D["y_bag"][D["bag"]].sum()),
                 "sig_threshold": THR_SIG, "n_groups": len(gsz), "largest_group": int(gsz.max()),
                 "singletons": int((gsz == 1).sum()), "windows_per_bag_hist": hist,
                 "groups": G.tolist(), "folds": F.tolist(), "names": D["names"]},
        "primary": main, "negative_control": ctrl,
        "ablation_coverage": abl_cov, "ablation_capacity": abl_ch,
        "elapsed_s": round(time.time() - t_all, 1)}, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}  ({time.time() - t_all:.0f}s total)")
