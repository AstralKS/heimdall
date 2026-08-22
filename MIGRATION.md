# Migrating this workspace to a new machine

This repo is a **complete copy of `D:\Signal2` except for 3.3 GB of files that are
either reconstructible or larger than GitHub's 100 MB per-file hard limit.** This
file lists every one of them with its measured size and the exact command to get
it back, so nothing is silently missing.

Local total was **13 GB / 4011 files**. What is in the repo is **~1.2 GB**.

## 1. Restore the environment

```bash
py -3.13 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

`requirements.txt` is a `pip freeze` of the working CPU-only venv (120 packages,
torch CPU build — this machine has no CUDA: AMD Vega 3, 5.9 GB RAM).

**Redirect the caches before running anything**, because they are large and the
original C: drive was 92% full:

```bash
export HF_HOME=D:/Signal2/.cache/hf TORCH_HOME=D:/Signal2/.cache/torch
```

Every CLI must be prefixed `PYTHONUTF8=1 PYTHONIOENCODING=utf-8` — Windows
cp1252 stdout crashes on the non-ASCII in these reports.

## 2. Credentials — NOT in this repo, by design

None of these are committed. Recreate them on the new machine:

| what | original location | how to restore |
|---|---|---|
| Kaggle API token | `.cache/kaggle/kaggle.json` | download a fresh token from kaggle.com/settings. **Username is `astralks` (lowercase)** — *not* the HuggingFace `ASTRALK`; a wrong username makes `kernels push` fail with a misleading **409 Conflict** |
| HuggingFace token | `C:\Users\<user>\.cache\huggingface\token` | `huggingface-cli login` (needs `canReadGatedRepos`, `repo.write`, `job.write`) |
| Modal token | `C:\Users\<user>\.modal.toml` | `modal token new`. Active profile was `signal2`, workspace `asuraswrath2012` |
| GitHub | `gh` keyring | `gh auth login` |

## 3. Excluded files, with sizes and restore commands

| path | size | why excluded | restore |
|---|---|---|---|
| `.venv/` | 1.7 GB | reconstructible | see §1 |
| `.cache/` | 2.8 GB | HF/torch/pip caches + **credentials** | re-downloads on first use |
| `raw/examcheat/examcheating-multiv-video-based-dataset.zip` | 5.20 GB | partial download of a corpus that is **never used locally** | don't. Measured: local download runs at **0.38 MiB/s → 14.3 h ETA**, versus **~11 min** of Kaggle kernel time to probe all 786 files in-cloud. Read it via a Kaggle kernel on the mounted copy, or the Modal volume |
| `Dataset_labelled.zip` | 908 MB | public dataset | Roboflow `megh-desai/cctv-fraud-detection-1yo3b`. Detector warm-up only — **never use its official split, it is 100% leaked** |
| `BACK CAMERA.zip` | 597 MB | verified an exact filename subset of the above, and the plan says to delete it | don't restore |
| `weights/clip/ViT-B-32.pt` | 354 MB | re-downloadable | fetched automatically by `open_clip`/HF on first use |
| `reports/demo35_modal` | 138 MB | **over GitHub's 100 MB hard limit**. This is the Modal T4 overlay bundle (3 videos) | regenerate: `modal run notebooks/modal/pipeline_app.py::demo` |
| `reports/demo35_synth.mp4` | 78.7 MB | synthetic random-noise clip, regenerated in seconds | `PYTHONUTF8=1 ./.venv/Scripts/python.exe -m pipeline.demo` (writes it, then self-tests against it) |
| `*.kaggle-partial` | tiny | Kaggle CLI resume stubs | n/a |

**Nothing else was dropped.** The sample videos (`samples/speedtest/*.MOV`,
29–39 MB each), all crop sets, all `reports/*.json`, all overlay mp4s under
100 MB, the contact sheets and `results/images/` are all present.

## 4. Where to start reading

1. `STREAM2_IMPLEMENTATION_PLAN.md` — the task list, with per-task measured status
   and every 🔴 finding that contradicts an earlier assumption.
2. `RUNNING.md` — the chronological verdict log. Longer, and the place where the
   raw numbers live.
3. `pipeline/orchestrator.py` — the live path; its `__main__` self-test runs on a
   synthetic clip with no GPU and no weights.

## 5. Two things that are true and easy to misread

- **B1 is not a validated detector.** Pooled OOF AP **0.473**, CI95
  [0.308, 0.652], permutation **p = 0.0515** against a null whose mean is 0.370
  and 95th percentile is 0.475. It ships as a weak, honestly-labelled signal.
- **The 10 s latency ceiling is hardware-dependent.** Met on a Modal T4 (worst
  alert delay 3.1–5.1 s); **failed** on this local CPU (12.591 s, detect alone
  3.627 s/frame). The 2–3 s target is unreachable at `hop_s=5` on any device,
  because the decision cadence itself is 5 s.
