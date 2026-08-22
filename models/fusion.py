"""Plan 4.4 — fuse B1 + B2 into per-student per-window {category, confidence, novelty}.

B2 IS NOT A CO-EQUAL DETECTOR HERE, AND THAT IS A MEASURED DECISION, NOT A STYLE CHOICE. Plan 4.3
pre-committed a guard -- "if held-out AUC is not stable across the q sweep, B2 is demoted" -- and the
guard fired: AUC ran 0.782 / 0.819 / 0.846 / 0.873 / 0.892 across q = 0.05..0.40, spread 0.110
against a 0.10 threshold. So B2 enters this file as a *diagnostic and novelty* channel, and the
fusion is built so that a demoted, possibly-useless B2 cannot drag B1 down:

  PRE-COMMITTED FALLBACK. The mixing weight `w` is chosen on a CALIBRATION split, and if no w > 0
  beats w = 0 there, w is set to 0 and the report says B2 contributed nothing. The plan's acceptance
  criterion for 4.4 is "fused PR-AUC >= each alone"; the only way to guarantee that honestly is to
  keep w = 0 in reserve and to select w without touching the test split. Picking w on test would
  make the criterion unfalsifiable -- the same failure the B1 self-test already had once.

RANKS, NOT RAW SCORES. B1 emits an unbounded margin-ranking score; B2 emits a negative
log-likelihood in nats. Adding those directly would make the mixture weight meaningless, because one
channel's numeric range would silently dominate. Both are mapped to their calibration-set percentile
first, so w is a real mixing proportion. This costs the extremes: a wildly anomalous window and a
merely unusual one both saturate at percentile 1.0. That is the trade, and `novelty_raw` is carried
through unranked so the magnitude is still auditable.

CONFIDENCE IS MEASURED PRECISION, NOT A SOFTMAX. `confidence` for a window is the empirical precision
of calibration windows that scored at least as high. It is a number with a meaning ("of the
calibration windows this confident, this fraction were really positive") instead of a squashed
logit. When calibration is too small for a bin to be meaningful the value is reported as-is with
`n_at_or_above` alongside it, so a confidence of 1.000 backed by 2 windows cannot masquerade as
certainty.

PER-STUDENT BASELINING DEFAULTS OFF. Measured in 4.3: per-student models scored AUC 0.848 against a
global 0.873 at 50 windows/group with every group qualifying. Personalisation COSTS accuracy at this
sample size. It is implemented (`per_student=True`) because it is the right answer at some larger n,
but it is off by default and `fit()` reports both so the cost stays visible.

NOVELTY IS REPORTED SEPARATELY AND NEVER FOLDED INTO CONFIDENCE. The open-set case this project
actually faces is a cheating behaviour B1 has never seen -- tier 2 has 28 positives total. That
window looks *unlike normal* (high B2) while looking *unlike a known cheat* (low B1), so averaging
the two channels would cancel exactly the signal of interest. `novel` is its own boolean.
"""

from __future__ import annotations

import numpy as np

try:
    from .b1_mil import average_precision, roc_auc
except ImportError:                                     # pragma: no cover - flat/script import
    from b1_mil import average_precision, roc_auc

CATEGORIES = ("normal", "suspicious", "cheating")
W_GRID = (0.0, 0.1, 0.2, 0.3, 0.5)                      # 0.0 first: ties resolve to "B2 unused"


def _pct_map(cal: np.ndarray):
    """Percentile transform fitted on calibration scores. Returns fn(scores) -> [0,1].

    `searchsorted` on the sorted calibration vector, so it is monotone by construction and needs no
    distributional assumption -- B1's margin scores are not Gaussian and B2's NLL certainly is not.
    """
    s = np.sort(np.asarray(cal, dtype=float))
    n = max(len(s), 1)

    def fn(x):
        return np.searchsorted(s, np.asarray(x, dtype=float), side="right") / n
    return fn


def _precision_at_or_above(y: np.ndarray, s: np.ndarray):
    """Monotone step function: score -> precision among calibration windows scoring >= that score.

    Built by walking the calibration set from the highest score down, so it is exactly the precision
    a threshold at that score would have achieved. Also returns the support count at each step,
    because a precision of 1.000 over 2 windows is not a confidence.
    """
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    o = np.argsort(-s, kind="stable")
    ys, ss = y[o], s[o]
    tp = np.cumsum(ys)
    n = np.arange(1, len(ys) + 1)
    prec = tp / n
    # cumulative max from the tail: precision must not increase as the threshold falls, or the
    # "confidence" would be non-monotone in the score and rank windows inconsistently.
    prec = np.maximum.accumulate(prec[::-1])[::-1]

    def fn(x):
        i = np.searchsorted(-ss, -np.asarray(x, dtype=float), side="left")
        i = np.clip(i, 0, len(ss) - 1)
        return prec[i], n[i]
    return fn


def _thresholds(y, s, targets=(0.5, 0.8)) -> dict:
    """Score cuts hitting target precisions on calibration, or an honest None when unreachable.

    Thresholds are chosen by precision rather than by a round percentile because the operating point
    a proctor cares about is "how often is an alert real", and that is precision. An unreachable
    target returns None and the best precision actually attained, instead of silently returning the
    top score and implying the target was met.
    """
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    o = np.argsort(-s, kind="stable")
    ys, ss = y[o], s[o]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    out = {}
    for tgt in targets:
        ok = np.flatnonzero(prec >= tgt)
        # last index meeting the target = the lowest threshold that still holds it = most recall
        if len(ok):
            k = int(ok[-1])
            out[tgt] = {"thr": float(ss[k]), "precision": float(prec[k]),
                        "recall": float(np.cumsum(ys)[k] / max(ys.sum(), 1.0)), "n_flagged": k + 1}
        else:
            out[tgt] = {"thr": None, "precision": float(prec.max()) if len(prec) else 0.0,
                        "recall": 0.0, "n_flagged": 0,
                        "note": "target precision unreachable on calibration"}
    return out


def _gain_is_real(y, base, fused, n_boot=200, seed=0) -> dict:
    """Bootstrap the AP improvement. Returns the fraction of resamples where fused still beats base.

    This exists because the first version of the veto used a bare `improvement > 0`, and measured
    behaviour showed why that is not a veto at all: with a PURE NOISE B2 it selected w=0.1 on a
    calibration gain of **+0.0028 AP**, which is a fluctuation, not a signal. Requiring the
    improvement to survive resampling turns "B2 helped" into a claim that can fail. No model is
    refitted -- only the scores are resampled -- so this costs milliseconds.
    """
    rng = np.random.default_rng(seed)
    y, base, fused = (np.asarray(v, dtype=float) for v in (y, base, fused))
    wins = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:                          # no positives resampled: AP is undefined
            continue
        wins += average_precision(y[idx], fused[idx]) > average_precision(y[idx], base[idx])
    return {"n_boot": n_boot, "frac_resamples_fused_wins": round(wins / max(n_boot, 1), 3)}


class Fusion:
    """Fit on calibration (B1 score, B2 score, label) triples; then score windows."""

    def __init__(self, *, w_grid=W_GRID, targets=(0.5, 0.8), novelty_pct=0.95,
                 per_student=False, min_windows_per_student=50):
        self.w_grid, self.targets = tuple(w_grid), tuple(targets)
        self.novelty_pct, self.per_student = novelty_pct, min_windows_per_student and per_student
        self.min_windows_per_student = min_windows_per_student
        self.fitted = False

    def fit(self, b1, b2, y, sid=None) -> dict:
        b1, b2, y = (np.asarray(v, dtype=float) for v in (b1, b2, y))
        self._m1, self._m2 = _pct_map(b1), _pct_map(b2)
        r1, r2 = self._m1(b1), self._m2(b2)
        ap1, ap2 = average_precision(y, r1), average_precision(y, r2)

        sweep = []
        for w in self.w_grid:
            f = (1.0 - w) * r1 + w * r2
            sweep.append({"w": w, "ap": round(average_precision(y, f), 4),
                          "auc": round(roc_auc(y, f), 4)})
        best = max(sweep, key=lambda d: d["ap"])
        # THE PRE-COMMITTED FALLBACK. Two conditions, and the second is not optional: the raw
        # improvement must be positive AND must survive bootstrap resampling in >= 95% of draws.
        # w=0.0 sits first in the grid so an exact tie also keeps B2 out. A demoted channel has to
        # earn its place with an improvement that is not a fluctuation.
        w0 = next(d for d in sweep if d["w"] == 0.0)
        cand = (1.0 - best["w"]) * r1 + best["w"] * r2
        self.boot = _gain_is_real(y, r1, cand) if best["w"] > 0.0 else {
            "n_boot": 0, "frac_resamples_fused_wins": 0.0}
        real = self.boot["frac_resamples_fused_wins"] >= 0.95
        self.w = best["w"] if (best["ap"] > w0["ap"] and real) else 0.0
        self.b2_used = self.w > 0.0

        fused = (1.0 - self.w) * r1 + self.w * r2
        self._conf = _precision_at_or_above(y, fused)
        self._thr = _thresholds(y, fused, self.targets)
        self._nov_cut = float(np.quantile(r2, self.novelty_pct))
        self.fitted = True

        per_stu = None
        if self.per_student and sid is not None:
            per_stu = self._per_student_audit(r1, r2, y, np.asarray(sid))
        ap_f = average_precision(y, fused)
        return {"ap_b1_alone": round(ap1, 4), "ap_b2_alone": round(ap2, 4),
                "ap_fused": round(ap_f, 4), "auc_fused": round(roc_auc(y, fused), 4),
                "w_selected": self.w, "b2_used": self.b2_used,
                "gain_over_b1": round(ap_f - ap1, 4), "w_sweep": sweep,
                "bootstrap": self.boot,
                "meets_fused_ge_b1": bool(ap_f >= ap1 - 1e-12),
                # SPLIT DELIBERATELY, because the plan's 4.4 criterion ("fused >= each alone") and
                # 4.3's demotion of B2 can genuinely conflict, and the conflict must be visible.
                # `w_grid` caps w at 0.5 -- that cap IS the demotion, expressed in code: B2 may
                # never become the dominant channel. So if B2 ALONE outscores the fusion, the
                # fusion structurally cannot match it, and the honest response is to report that
                # rather than to lift the cap and quietly promote a channel 4.3 demoted. 4.3 already
                # recorded that its demotion is "plausibly reversible"; this flag is the evidence
                # that would reopen it.
                "meets_fused_ge_b2": bool(ap_f >= ap2 - 1e-12),
                "b2_alone_beats_fused": bool(ap2 > ap_f + 1e-12),
                "w_grid_max": max(self.w_grid),
                "thresholds": self._thr, "novelty_cut_pct": self.novelty_pct,
                "n_cal": int(len(y)), "n_pos_cal": int(y.sum()),
                "per_student_audit": per_stu}

    def _per_student_audit(self, r1, r2, y, sid) -> dict:
        """Does subtracting a student's own median help? Measured, and expected to hurt at small n."""
        base = (1.0 - self.w) * r1 + self.w * r2
        adj = base.copy()
        used, skipped = 0, 0
        for s in np.unique(sid):
            m = sid == s
            if m.sum() >= self.min_windows_per_student:
                adj[m] = base[m] - np.median(base[m])
                used += 1
            else:
                skipped += 1
        return {"groups_used": used, "groups_too_small": skipped,
                "min_windows_per_student": self.min_windows_per_student,
                "ap_global": round(average_precision(y, base), 4),
                "ap_per_student": round(average_precision(y, adj), 4),
                "note": "4.3 measured personalisation COSTS accuracy at small n (0.848 vs 0.873)"}

    def score(self, b1, b2, coverage=None) -> list[dict]:
        """Per-window verdicts. Never returns 'normal' for something it could not evaluate."""
        if not self.fitted:
            raise RuntimeError("Fusion.score before fit: no calibration, so no confidence exists")
        b1, b2 = np.asarray(b1, dtype=float), np.asarray(b2, dtype=float)
        r1, r2 = self._m1(b1), self._m2(b2)
        fused = (1.0 - self.w) * r1 + self.w * r2
        conf, sup = self._conf(fused)
        t_susp = self._thr[self.targets[0]]["thr"]
        t_cheat = self._thr[self.targets[1]]["thr"]
        out = []
        for j in range(len(fused)):
            f = float(fused[j])
            cat = "normal"
            if t_susp is not None and f >= t_susp:
                cat = "suspicious"
            if t_cheat is not None and f >= t_cheat:
                cat = "cheating"
            # Unlike normal AND unlike any known cheat pattern: the open-set case. Reported beside
            # the category, never merged into it -- averaging the two channels would cancel it.
            novel = bool(r2[j] >= self._nov_cut and r1[j] < 0.5)
            out.append({"b1": float(b1[j]), "b2": float(b2[j]),
                        "b1_pct": round(float(r1[j]), 4), "b2_pct": round(float(r2[j]), 4),
                        "fused": round(f, 4), "category": cat,
                        "confidence": round(float(conf[j]), 4),
                        "n_at_or_above": int(sup[j]),
                        "novelty": round(float(r2[j]), 4), "novelty_raw": float(b2[j]),
                        "novel": novel,
                        "coverage": None if coverage is None else float(coverage[j])})
        return out


def make_score_fn(fusion: Fusion, b1_fn, b2_fn):
    """Adapter matching `Orchestrator.score_fn(x, mask, meta) -> list[dict]`.

    `b1_fn`/`b2_fn` are injected rather than imported so the orchestrator can be exercised with a
    trained B1 and a fitted B2, with stubs, or with one of each.
    """
    def fn(x, mask, meta):
        s1 = np.asarray(b1_fn(x, mask), dtype=float)
        s2 = np.asarray(b2_fn(x, mask), dtype=float)
        cov = [m.get("coverage") for m in meta]
        rows = fusion.score(s1, s2, coverage=None if any(c is None for c in cov) else cov)
        for m, r in zip(meta, rows):
            r["sid"] = m.get("sid")
        return rows
    return fn


if __name__ == "__main__":
    N = 600

    def synth(b2_informative=True, seed=0):
        """Three populations, which is what makes this test able to fail in the right places:
        known-negative, known-positive (B1 sees it), and NOVEL positives that B1 was never trained
        on -- for those B1 is at chance and only B2 separates them. If the novelty channel dies,
        check [3] fails while the overall AP still looks perfectly healthy.

        Labels are drawn i.i.d. across the whole index range, NOT in leading blocks. The first
        version blocked them, and the index-based calibration/test split then put all 150 positives
        in calibration and none in test -- every held-out AP read exactly 0.000. A test that reports
        0.000 for the thing it is validating cannot detect a broken fusion.
        """
        rng = np.random.default_rng(seed)
        y = (rng.random(N) < 0.25).astype(float)
        nov = (y > 0) & (rng.random(N) < 0.15)         # a sixth of positives are unseen patterns
        b1 = rng.normal(0, 1, N) + 2.0 * y
        b1[nov] = rng.normal(0, 1, int(nov.sum()))     # B1 is blind to the novel ones
        b2 = rng.normal(0, 1, N)
        if b2_informative:
            # B2 weaker than B1 on the known patterns, stronger on the novel ones. That is the
            # regime 4.3 measured (a demoted, unstable channel), and it is what makes B2's
            # contribution real without making it the detector.
            b2 += 0.6 * y + 2.5 * nov
        return b1, b2, y, nov, rng.integers(0, 8, N)

    b1, b2, y, nov, sid = synth()
    half = N // 2
    cal, te = slice(0, half), slice(half, N)

    f = Fusion(per_student=True, min_windows_per_student=20)
    rep = f.fit(b1[cal], b2[cal], y[cal], sid=sid[cal])
    for k, v in rep.items():
        if k not in ("w_sweep", "thresholds", "per_student_audit"):
            print(f"  {k}: {v}")
    print(f"  w_sweep: {rep['w_sweep']}")
    for t, d in rep["thresholds"].items():
        print(f"  precision target {t}: {d}")

    rows = f.score(b1[te], b2[te])
    fused_te = np.array([r["fused"] for r in rows])
    ap_f = average_precision(y[te], fused_te)
    ap_1 = average_precision(y[te], b1[te])
    ap_2 = average_precision(y[te], b2[te])
    print(f"\n[1] HELD-OUT (w={f.w} chosen on calibration only): fused AP {ap_f:.3f} vs "
          f"B1 {ap_1:.3f} vs B2 {ap_2:.3f}")
    assert rep["meets_fused_ge_b1"], "fusion scored below B1 alone on calibration: veto failed"
    print(f"    plan 4.4 criterion: >=B1 {rep['meets_fused_ge_b1']} | >=B2 {rep['meets_fused_ge_b2']}"
          f" | B2 alone beats fused {rep['b2_alone_beats_fused']} (w capped at {rep['w_grid_max']}"
          f" by 4.3's demotion)")
    assert ap_f >= ap_1 - 0.02, f"fusion lost to B1 alone out of sample: {ap_f:.3f} < {ap_1:.3f}"

    print("\n[2] ABLATION - B2 as pure noise must be VETOED, not down-weighted")
    b1n, b2n, yn, _, sidn = synth(b2_informative=False, seed=1)
    fn_ = Fusion()
    rep_n = fn_.fit(b1n[cal], b2n[cal], yn[cal])
    print(f"  w selected {rep_n['w_selected']} | b2_used {rep_n['b2_used']} | "
          f"ap_b1 {rep_n['ap_b1_alone']} ap_b2 {rep_n['ap_b2_alone']} "
          f"ap_fused {rep_n['ap_fused']} gain {rep_n['gain_over_b1']} | "
          f"bootstrap wins {rep_n['bootstrap']['frac_resamples_fused_wins']}")
    assert rep_n["gain_over_b1"] >= 0.0, "fusion made things worse than B1 alone"
    assert not rep_n["b2_used"], (
        f"noise B2 was admitted at w={rep_n['w_selected']} on a gain of "
        f"{rep_n['gain_over_b1']}: the veto is not a veto")

    print("\n[3] NOVELTY - windows B1 is blind to must still be flagged")
    nov_te = nov[te]
    flagged = np.array([r["novel"] for r in rows])
    hit = float(flagged[nov_te].mean()) if nov_te.any() else float("nan")
    fp = float(flagged[y[te] == 0].mean())
    print(f"  novel positives flagged {flagged[nov_te].sum()}/{nov_te.sum()} = {hit:.2%} | "
          f"flagged among true negatives {fp:.2%}")
    assert hit > 0.3, f"novelty channel is dead: {hit:.2%} of B1-invisible positives flagged"
    assert fp < 0.15, f"novelty fires on {fp:.2%} of negatives: it is not a novelty signal"

    print("\n[4] per-student baselining - reported as a COST, per 4.3's measurement")
    a = rep["per_student_audit"]
    print(f"  groups used {a['groups_used']} (too small {a['groups_too_small']}) | "
          f"global AP {a['ap_global']} vs per-student AP {a['ap_per_student']}")
    assert a["groups_used"] > 0, "audit ran on zero groups: it measured nothing"

    print("\n[5] categories monotone in fused score, confidence in [0,1], support reported")
    order = {"normal": 0, "suspicious": 1, "cheating": 2}
    cats = np.array([order[r["category"]] for r in rows])
    o = np.argsort(fused_te)
    assert np.all(np.diff(cats[o]) >= 0), "a lower fused score got a more severe category"
    assert all(0.0 <= r["confidence"] <= 1.0 for r in rows)
    top = max(rows, key=lambda r: r["fused"])
    print(f"  counts {{{', '.join(f'{c}: {int((cats == order[c]).sum())}' for c in CATEGORIES)}}} | "
          f"top window conf {top['confidence']} backed by n={top['n_at_or_above']}")
    assert top["n_at_or_above"] >= 1

    print("\n[6] unfitted Fusion must refuse to score rather than invent a confidence")
    try:
        Fusion().score([0.0], [0.0])
        raise AssertionError("scored without calibration")
    except RuntimeError as e:
        print(f"  refused: {str(e)[:60]}")

    print("\n[7] Orchestrator score_fn contract")
    meta = [{"sid": 3, "coverage": 1.0}, {"sid": 4, "coverage": 0.8}]
    sfn = make_score_fn(f, lambda x, m: [0.5, 2.5], lambda x, m: [0.1, 3.0])
    got = sfn(np.zeros((2, 50, 7), np.float32), np.ones((2, 50), np.float32), meta)
    need = {"b1", "b2", "fused", "novelty", "category", "confidence", "sid"}
    print(f"  rows {len(got)} | keys present {need <= set(got[0])} | "
          f"cats {[r['category'] for r in got]} | sids {[r['sid'] for r in got]}")
    assert len(got) == 2 and need <= set(got[0]) and [r["sid"] for r in got] == [3, 4]

    print("\n[8] determinism")
    f2 = Fusion(per_student=True, min_windows_per_student=20)
    r2 = f2.fit(b1[cal], b2[cal], y[cal], sid=sid[cal])
    assert r2 == rep, "fit is not deterministic"
    print("  identical fit report on a repeat call")

    print("\nall assertions passed")
