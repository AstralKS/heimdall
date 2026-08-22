"""Plan 4.3 -- B2, the unsupervised normality head: trimmed-likelihood one-class fit per student.

WHAT THIS IS. B1 needs labels and there are only 83 of them. B2 needs none: it learns what this
student in this seat normally looks like and scores how far a window departs from that. Cheatomaly's
premise, with one change forced by measurement.

THE CHANGE, AND WHY. The plan originally said "fit B2 on normal-only footage". That is not available:
tier 1 was measured to carry phones in 10-55% of frames per video, and V4 is a staged phone session
outright. There is no clean subset to fit on, and a plain Gaussian fitted on contaminated data moves
its own mean onto the anomalies and then calls them normal. So the fit is TRIMMED: iteratively keep
the (1-q) fraction with the highest likelihood, refit on that subset, repeat. This is the concentration
step from Rousseeuw & Van Driessen's FAST-MCD, and its guarantee -- the trimmed objective cannot
increase -- is asserted in the self-test, not assumed.

q IS SWEPT, NOT CHOSEN. q in {0.05, 0.10, 0.20, 0.30, 0.40} per the plan. `sweep_q` implements the
plan's own honesty guard: if held-out performance is not stable across the sweep, the correct verdict
is that B2 is a diagnostic/novelty signal and not a detector, and the function returns that verdict
in words rather than letting a caller quietly pick the best q.

WHY A DESCRIPTOR AND NOT THE RAW TENSOR. A window is [T=50, D=7] = 350 numbers. A full-covariance
Gaussian there needs >350 windows just to be invertible, and trimming throws away another 40%.
`describe` pools each feature over the OBSERVED cells into 4 statistics plus 2 window-level ones
(30 numbers for D=7), which is estimable at real corpus sizes and stays auditable -- every dimension
has a name, printed by the self-test.

ABSENCE IS A FEATURE, NOT PADDING. The measured A1 failure mode is that a student bent fully double
toward the floor is invisible to the detector, so `mask == 0` is evidence, not missing data. Two of
the descriptor's dimensions are observed-fraction and longest-gap; pooling never interpolates across
a gap, and the self-test asserts that changing only the mask changes the score.

NO IDENTITY LEAKAGE. `windows.py` already divides position by seat and scale by the student's own
median box height, and keeps absolute `seat_xy`/`scale_px` in metadata. Nothing here touches metadata.
"""

from __future__ import annotations

import numpy as np

try:                                     # single source of truth for the metrics; b1_mil owns them
    from .b1_mil import average_precision, roc_auc
except ImportError:                       # so `python models/b2_normality.py` works too
    from b1_mil import average_precision, roc_auc

FEATS = ("dx", "dy", "h_rel", "aspect", "area_rel", "speed", "conf")   # mirrors windows.py FEATS
STATS = ("mean", "std", "peak", "jerk")   # per feature, over observed cells only
QS = (0.05, 0.10, 0.20, 0.30, 0.40)       # the plan's sweep
MIN_OBS = 5                               # a window with fewer observed cells has no usable std/jerk


# ------------------------------------------------------------------ descriptor

def desc_names(d: int) -> list[str]:
    f = FEATS if d == len(FEATS) else tuple(f"f{i}" for i in range(d))
    return [f"{a}_{s}" for a in f for s in STATS] + ["obs_frac", "gap_max_frac"]


def describe(x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[N,T,D] + [N,T] -> descriptors [N, 4D+2] and a `usable` bool [N].

    `usable` is False when a window has < MIN_OBS observed cells: its std and jerk are then noise,
    so it must not enter a covariance estimate. It is still scored -- an unusable window is exactly
    the "student vanished" case B2 is supposed to react to, and silently dropping it would hide that.
    """
    x = np.asarray(x, dtype=np.float64)
    m = np.asarray(mask, dtype=np.float64)
    n, t, d = x.shape
    out = np.zeros((n, 4 * d + 2), dtype=np.float64)
    n_obs = m.sum(1)
    for i in range(n):
        obs = m[i] > 0
        k = int(obs.sum())
        v = x[i][obs]                                            # [k, D], gaps removed not filled
        if k:
            mu = v.mean(0)
            sd = v.std(0) if k > 1 else np.zeros(d)
            peak = np.abs(v - mu).max(0)
            # first difference between CONSECUTIVE OBSERVED cells: windows.py already refuses to
            # define speed across a gap, and averaging a jump over a 3 s absence would invent motion.
            idx = np.flatnonzero(obs)
            adj = np.diff(idx) == 1
            jerk = (np.abs(np.diff(v, axis=0))[adj].mean(0)
                    if adj.any() else np.zeros(d))
            out[i, :4 * d] = np.stack([mu, sd, peak, jerk], axis=1).ravel()
        out[i, 4 * d] = k / t
        out[i, 4 * d + 1] = _gap_max(obs) / t
    return out, n_obs >= MIN_OBS


def _gap_max(obs: np.ndarray) -> int:
    best = cur = 0
    for v in obs:
        cur = 0 if v else cur + 1
        best = max(best, cur)
    return best


# ------------------------------------------------------------------ trimmed-likelihood Gaussian

def _psd_inv(c: np.ndarray, shrink: float, floor: float = 1e-6) -> tuple[np.ndarray, float]:
    """Shrunk toward a scaled identity, then eigen-floored. Both are needed: shrinkage keeps the
    estimate sane when the kept subset is small, the floor keeps it invertible when a descriptor
    column is constant (obs_frac is exactly 1.0 for every window in a clean clip)."""
    p = c.shape[0]
    c = (1.0 - shrink) * c + shrink * (np.trace(c) / p) * np.eye(p)
    w, v = np.linalg.eigh(c)
    w = np.clip(w, floor * max(float(w.max()), 1e-12), None)
    return (v / w) @ v.T, float(np.log(w).sum())


class TrimmedGaussian:
    """Fitted by concentration. `score` is the negative log-likelihood: higher = more abnormal."""

    def __init__(self, mu, cov_inv, logdet, center, scale, q, thr, n_fit, n_kept, hist, n_iter):
        self.mu, self.cov_inv, self.logdet = mu, cov_inv, logdet
        self.center, self.scale = center, scale
        self.q, self.thr = q, thr
        self.n_fit, self.n_kept, self.hist, self.n_iter = n_fit, n_kept, hist, n_iter

    def _z(self, desc):
        return (np.asarray(desc, dtype=np.float64) - self.center) / self.scale

    def maha2(self, desc) -> np.ndarray:
        u = self._z(desc) - self.mu
        return np.einsum("ij,jk,ik->i", u, self.cov_inv, u)

    def score(self, desc) -> np.ndarray:
        p = len(self.mu)
        return 0.5 * (self.maha2(desc) + self.logdet + p * np.log(2 * np.pi))

    def flag(self, desc) -> np.ndarray:
        return self.score(desc) > self.thr


def _nll(z: np.ndarray, mu: np.ndarray, cov: np.ndarray, shrink: float):
    cov_inv, logdet = _psd_inv(cov, shrink)
    u = z - mu
    d2 = np.einsum("ij,jk,ik->i", u, cov_inv, u)
    return 0.5 * (d2 + logdet + z.shape[1] * np.log(2 * np.pi)), cov_inv, logdet


def fit(desc: np.ndarray, q: float = 0.20, max_iter: int = 50, shrink: float = 0.10,
        thr_quantile: float = 0.99) -> TrimmedGaussian:
    """Trimmed-likelihood fit by concentration. Keeps h = round((1-q)*n) windows, floored at p+1 so
    the covariance is estimable at all. Init is median/MAD, i.e. already robust, so the first step
    starts from a location contamination has not moved.

    `hist` records the objective at three points per iteration -- before the C-step, after it, and
    after the M-step -- because the two steps have different guarantees and lumping them together
    hides which one misbehaves. The C-step (take the h smallest NLL) can only lower the objective,
    exactly. The M-step is the Gaussian MLE on the kept set, hence ddof=0 and not np.cov's default
    ddof=1 -- with ddof=1 it is NOT the minimiser and the objective was measured to rise by up to
    1.5e-4 relative. `shrink` still perturbs it; the self-test measures that cost instead of
    assuming it away.
    """
    x = np.asarray(desc, dtype=np.float64)
    n, p = x.shape
    center = np.median(x, axis=0)
    scale = 1.4826 * np.median(np.abs(x - center), axis=0)
    scale[scale < 1e-9] = 1.0                                    # constant column -> leave as-is
    z = (x - center) / scale
    h = max(int(round((1.0 - q) * n)), min(p + 1, n))
    mu = np.median(z, axis=0)
    cov = np.diag(np.maximum(np.median(np.abs(z - mu), axis=0) * 1.4826, 1e-6) ** 2)
    keep = None
    hist: list[dict] = []
    for _ in range(max_iter):
        nll, _, _ = _nll(z, mu, cov, shrink)
        new = np.argsort(nll, kind="stable")[:h]
        row = {"obj_pre_c": None if keep is None else float(nll[keep].sum()),
               "obj_post_c": float(nll[new].sum())}
        done = keep is not None and np.array_equal(np.sort(new), np.sort(keep))
        keep = new
        mu = z[keep].mean(0)
        cov = np.atleast_2d(np.cov(z[keep], rowvar=False, ddof=0)) if len(keep) > 1 else cov
        nll2, cov_inv, logdet = _nll(z, mu, cov, shrink)
        row["obj_post_m"] = float(nll2[keep].sum())
        hist.append(row)
        if done:
            break
    g = TrimmedGaussian(mu, cov_inv, logdet, center, scale, q, np.inf, n, h, hist, len(hist))
    g.thr = float(np.quantile(g.score(x[keep]), thr_quantile))   # threshold from the KEPT set only
    return g


def concentration_audit(m: TrimmedGaussian) -> dict:
    """Did the two steps do what they are supposed to? Returns measured violations, not a verdict.

    `c_viol`/`m_viol` are the largest INCREASE either step caused, absolute and relative to the run's
    total objective decrease. `bookkeeping` checks the identity obj_pre_c[k+1] == obj_post_m[k] --
    same parameters, same kept set, so any difference at all means the history is mislabelled and the
    other two numbers mean nothing.
    """
    h = m.hist
    c = max([r["obj_post_c"] - r["obj_pre_c"] for r in h if r["obj_pre_c"] is not None], default=0.0)
    mv = max(r["obj_post_m"] - r["obj_post_c"] for r in h)
    book = max([abs(h[i + 1]["obj_pre_c"] - h[i]["obj_post_m"]) for i in range(len(h) - 1)],
               default=0.0)
    drop = h[0]["obj_post_c"] - h[-1]["obj_post_m"]
    return {"n_iter": len(h), "total_drop": drop, "c_viol": c, "m_viol": mv,
            "bookkeeping": book, "m_viol_frac_of_drop": mv / max(abs(drop), 1e-12)}


def fit_per_group(desc: np.ndarray, groups, q: float = 0.20, min_n: int = 30, **kw) -> dict:
    """One model per Student_ID where there is enough data, global model otherwise.

    Per-student is the design's intent (normality is personal), but a student seen in one 9 s clip
    has ~2 windows. `min_n` decides, and the returned dict reports which groups actually got their
    own model so a downstream claim of "personalised" can be checked rather than trusted.
    """
    g = np.asarray(groups)
    models = {"__global__": fit(desc, q=q, **kw)}
    own = []
    for k in np.unique(g):
        sel = g == k
        if int(sel.sum()) >= min_n:
            models[k] = fit(desc[sel], q=q, **kw)
            own.append(k)
    return {"models": models, "per_student": own, "n_groups": int(len(np.unique(g))),
            "frac_own_model": round(len(own) / max(len(np.unique(g)), 1), 3)}


def score_per_group(bundle: dict, desc: np.ndarray, groups) -> np.ndarray:
    g = np.asarray(groups)
    out = np.empty(len(desc))
    for k in np.unique(g):
        sel = g == k
        out[sel] = bundle["models"].get(k, bundle["models"]["__global__"]).score(desc[sel])
    return out


# ------------------------------------------------------------------ the plan's q-sweep guard

def sweep_q(desc_tr: np.ndarray, desc_te: np.ndarray, y_te: np.ndarray, qs=QS,
            spread_max: float = 0.10, **kw) -> dict:
    """Fit at every q, evaluate on held-out labels, and apply the plan's demotion rule.

    The rule exists because a one-class model whose ranking flips with a nuisance parameter has not
    learned normality -- it has learned one arbitrary trimming. `spread_max` is on AUC because AUC is
    prevalence-free and the sweep changes nothing about prevalence.
    """
    rows = []
    for q in qs:
        m = fit(desc_tr, q=q, **kw)
        s = m.score(desc_te)
        rows.append({"q": q, "auc": round(roc_auc(y_te, s), 4), "ap": round(average_precision(y_te, s), 4),
                     "n_kept": m.n_kept, "n_iter": m.n_iter, "flag_rate": round(float(m.flag(desc_te).mean()), 4)})
    aucs = [r["auc"] for r in rows]
    spread = float(max(aucs) - min(aucs))
    stable = spread <= spread_max
    return {"rows": rows, "auc_spread": round(spread, 4), "auc_min": min(aucs), "auc_max": max(aucs),
            "chance_ap": round(float(np.mean(y_te)), 4), "stable": stable,
            "verdict": (f"STABLE across q: AUC {min(aucs):.3f}-{max(aucs):.3f} "
                        f"(spread {spread:.3f} <= {spread_max})" if stable else
                        f"UNSTABLE across q: AUC {min(aucs):.3f}-{max(aucs):.3f} "
                        f"(spread {spread:.3f} > {spread_max}) -> B2 is a diagnostic/novelty "
                        f"signal, NOT a detector")}


# ------------------------------------------------------------------ self-test

if __name__ == "__main__":
    T, D = 50, 7                                     # win_s=10 at feat_hz=5, windows.py's contract

    def synth(n=600, p_anom=0.25, seed=0):
        """Real [N,T,D] windows, not descriptors: this exercises `describe` too. An anomaly is a
        lateral excursion toward a neighbour, and half of them also go INVISIBLE mid-window (the
        measured bent-double failure), so the mask carries part of the evidence.

        The excursion amplitude is drawn from a range that straddles the noise floor on purpose.
        An earlier version used a fixed 0.45 and every configuration scored AP 1.000, which makes the
        q-sweep undiscriminating and the whole test useless as a regression probe: a saturated metric
        cannot get worse. At uniform(0.05, 0.20) against a dx sd of 0.06 the weakest anomalies are
        genuinely ambiguous, so the sweep has something to separate.
        """
        rng = np.random.default_rng(seed)
        X = np.zeros((n, T, D), dtype=np.float32)
        M = np.ones((n, T), dtype=np.float32)
        y = (rng.random(n) < p_anom).astype(int)
        for i in range(n):
            X[i, :, 0] = rng.normal(0, 0.06, T)
            X[i, :, 1] = rng.normal(0, 0.05, T)
            X[i, :, 2] = 1.0 + rng.normal(0, 0.03, T)
            X[i, :, 3] = 0.5 + rng.normal(0, 0.02, T)
            X[i, :, 4] = 0.5 + rng.normal(0, 0.03, T)
            X[i, :, 5] = np.abs(rng.normal(0, 0.02, T))
            X[i, :, 6] = 0.85 + rng.normal(0, 0.03, T)
            M[i] = (rng.random(T) > 0.10).astype(np.float32)      # baseline detector dropout
            M[i, 0] = 1.0
            if y[i]:
                a = int(rng.integers(5, T - 20))
                amp = float(rng.uniform(0.05, 0.20))
                X[i, a:a + 15, 0] += amp
                X[i, a, 5] += amp / 2
                if rng.random() < 0.5:
                    M[i, a + 4:a + 8] = 0.0                      # bent double -> invisible
        return X, M, y

    Xtr, Mtr, ytr = synth(600, 0.25, seed=0)                     # CONTAMINATED, like tier 1
    Xte, Mte, yte = synth(400, 0.25, seed=1)
    dtr, utr = describe(Xtr, Mtr)
    dte, _ = describe(Xte, Mte)
    names = desc_names(D)
    print(f"windows train {Xtr.shape} test {Xte.shape}  descriptor {dtr.shape} "
          f"({len(names)} named dims)  usable_for_fit {utr.mean():.1%}")
    print(f"train contamination {ytr.mean():.1%} (unknown to the fit) | test {yte.mean():.1%}")
    print(f"dims: {', '.join(names[:6])}, ..., {', '.join(names[-2:])}")

    print("\n[1] does trimming survive contamination that breaks the naive fit?")
    clean_mu = dtr[ytr == 0].mean(0)
    naive = fit(dtr, q=0.0)
    trim = fit(dtr, q=0.30)
    sc = np.maximum(np.abs(clean_mu), 1e-6)
    e_n = float(np.abs((naive.mu * naive.scale + naive.center - clean_mu) / sc).mean())
    e_t = float(np.abs((trim.mu * trim.scale + trim.center - clean_mu) / sc).mean())
    print(f"  mean rel. error vs the clean-subset mean: naive(q=0) {e_n:.4f} | trimmed(q=0.30) {e_t:.4f}")
    assert e_t < e_n, f"trimming did not improve the location estimate ({e_t:.4f} vs {e_n:.4f})"

    print("\n[2] held-out anomaly ranking, trimmed vs naive")
    for tag, m in (("naive q=0.00", naive), ("trimmed q=0.30", trim)):
        s = m.score(dte)
        print(f"  {tag:16s} AP {average_precision(yte, s):.3f} AUC {roc_auc(yte, s):.3f} "
              f"flag_rate {m.flag(dte).mean():.3f}  (chance AP {yte.mean():.3f})")
    s_t = trim.score(dte)
    assert roc_auc(yte, s_t) > 0.70, f"trimmed AUC {roc_auc(yte, s_t):.3f} is not a signal"

    print("\n[3] the plan's q sweep and its demotion rule")
    sw = sweep_q(dtr, dte, yte)
    for r in sw["rows"]:
        print(f"  q={r['q']:.2f} kept={r['n_kept']:3d} iters={r['n_iter']:2d} "
              f"AP {r['ap']:.3f} AUC {r['auc']:.3f} flag_rate {r['flag_rate']:.3f}")
    print(f"  VERDICT: {sw['verdict']}")

    print("\n[4] concentration: which step is exact, and what does the regulariser cost?")
    print("    C-step (keep the h smallest NLL) must be exact. The M-step is the Gaussian MLE, so it")
    print("    is exact only at shrink=0; at the production shrink it must still cost ~nothing.")
    for shrink in (0.0, 0.10):
        for q in QS:
            a = concentration_audit(fit(dtr, q=q, shrink=shrink))
            print(f"  shrink={shrink:.2f} q={q:.2f} iters={a['n_iter']:2d} "
                  f"drop {a['total_drop']:9.1f} | C-step viol {a['c_viol']:+.2e} | "
                  f"M-step viol {a['m_viol']:+.2e} ({a['m_viol_frac_of_drop']:+.2e} of drop) | "
                  f"bookkeeping {a['bookkeeping']:.2e}")
            assert a["bookkeeping"] < 1e-9, "history mislabelled; the other numbers are meaningless"
            assert a["c_viol"] <= 1e-9, f"C-step RAISED the objective by {a['c_viol']:.2e}"
            assert a["total_drop"] > 0, "the fit did not lower its own objective at all"
            if shrink == 0.0:
                assert a["m_viol"] <= 1e-9, (f"M-step is not the MLE: objective rose "
                                             f"{a['m_viol']:.2e} with no regularisation")
            else:
                assert a["m_viol_frac_of_drop"] < 0.01, (
                    f"shrinkage is fighting the objective: M-step cost "
                    f"{a['m_viol_frac_of_drop']:.2%} of the total decrease")

    print("\n[5] is the mask evidence or decoration?")
    Xa = Xte[:200].copy()
    Ma, Mb = Mte[:200].copy(), Mte[:200].copy()
    Mb[:, 15:35] = 0.0                                  # same pixels, 20 cells declared unobserved
    da, _ = describe(Xa, Ma)
    db, _ = describe(Xa, Mb)
    sa, sb = trim.score(da), trim.score(db)
    print(f"  identical x, 20/50 cells blanked -> mean score {sa.mean():.2f} -> {sb.mean():.2f} "
          f"(mean delta {np.mean(sb - sa):+.2f}, max |delta| {np.abs(sb - sa).max():.2f})")
    assert np.abs(sb - sa).max() > 1e-6, "mask is decorative: blanking observations changed nothing"
    assert np.mean(sb - sa) > 0, "vanishing from the frame LOWERED the abnormality score"

    print("\n[6] NEGATIVE CONTROL - no anomalies anywhere, labels are noise")
    Xn, Mn, _ = synth(600, 0.0, seed=5)
    Xm, Mm, _ = synth(400, 0.0, seed=6)
    dn, _ = describe(Xn, Mn)
    dm, _ = describe(Xm, Mm)
    yfake = (np.random.default_rng(11).random(len(dm)) < 0.25).astype(int)
    s_null = fit(dn, q=0.30).score(dm)
    auc_null = roc_auc(yfake, s_null)
    print(f"  AUC against random labels on anomaly-free data {auc_null:.3f} (must be ~0.5)")
    assert abs(auc_null - 0.5) < 0.10, f"scores separate noise: AUC {auc_null:.3f}"

    print("\n[7] per-student models and determinism")
    grp = np.arange(len(dtr)) % 12                       # 12 seats, 50 windows each
    b = fit_per_group(dtr, grp, q=0.30, min_n=30)
    gte = np.arange(len(dte)) % 12
    s_g = score_per_group(b, dte, gte)
    print(f"  {len(b['per_student'])}/{b['n_groups']} groups got their own model "
          f"(frac {b['frac_own_model']}) | per-student AUC {roc_auc(yte, s_g):.3f} "
          f"vs global {roc_auc(yte, s_t):.3f}")
    assert np.allclose(fit(dtr, q=0.30).score(dte), s_t, atol=1e-12), "fit is not deterministic"

    print(f"\ndescriptor dims {dtr.shape[1]} | trimmed q=0.30 AUC {roc_auc(yte, s_t):.3f} "
          f"AP {average_precision(yte, s_t):.3f} | q-sweep spread {sw['auc_spread']:.3f}")
    print("all assertions passed")
