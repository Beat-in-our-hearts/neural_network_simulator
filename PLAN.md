# IWS for ICRA 2026 World Model Track — Detailed Plan (Clean Slate)

**Workspace:** `/root/nas/iws_workspace`  (fresh, no inherited state)
**Algorithm:** [Interactive World Sim (IWS)](https://github.com/WangYixuan12/interactive_world_sim) — 3-stage Latent World Model.
**Compare against:** EVAC baseline ([repo](https://github.com/AgibotTech/AgiBotWorldChallengeICRA2026-WorldModelBaseline)) — Latent Diffusion @ 320×512, ~2.3B params.
**Evaluator:** EWMBench (PSNR / SSIM / scene_consistency / trajectory_consistency / semantics / diversity).
**Dataset:** [AgiBotWorldChallenge-2026/WorldModel](https://huggingface.co/datasets/agibot-world/AgiBotWorldChallenge-2026/tree/main/WorldModel) — 10 tasks, 30k+ trajectories.
**Hardware:** 2× NVIDIA L40S (46 GB each).

---

## 0. ⚠️ Timing

| Date | Event |
|---|---|
| 2026-02-28 | Online server live |
| 2026-04-20 | **Online submission deadline (passed)** |
| 2026-04-30 | Online results announced (in 2 days) |
| 2026-06-01 | Offline real-robot finals @ ICRA |
| **2026-04-28** | **Today** |

→ Plan assumes target = (a) research / paper follow-up to beat baseline metrics, and/or (b) prep for offline finals. **Please confirm**.

---

## 1. Goals

| Metric | EVAC official | IWS target |
|---|---|---|
| PSNR | 20.98 | ≥ 21.5 |
| Scene Consistency | 0.9013 | ≥ 0.91 |
| nDTW (trajectory) | 0.9065 | ≥ 0.91 |
| Diversity / Semantics / SSIM | — | report |

**Secondary:** parameter count (IWS << EVAC), inference speed (consistency sampling ≈4 steps vs DDIM 27).
**Stretch:** per-task breakdown across all 10 tasks; ablations.

---

## 2. Workspace Layout

```
/root/nas/iws_workspace/
├── PLAN.md                         ← this file
├── README.md                       ← quickstart
├── third_party/
│   ├── interactive_world_sim/      ← fresh git clone (pinned SHA)
│   └── ICRA26WM_baseline/          ← fresh git clone of AgiBot baseline
│       └── EWMBench/               ← inside baseline repo
├── env/
│   └── .venv/                      ← uv-managed Python 3.12 env
├── data/
│   ├── raw/                        ← downloaded AgiBotWorld HDF5 + videos
│   ├── processed/                  ← normalized, indexed zarr cache
│   ├── splits/                     ← train/val task lists (json)
│   └── gt_for_ewmbench/            ← GT in EWMBench's expected layout
├── weights/
│   ├── clip/                       ← OpenCLIP for EWMBench semantics
│   ├── dinov2/                     ← EWMBench scene_consistency
│   ├── yolo_world/                 ← EWMBench trajectory
│   └── qwen2.5_vl/                 ← EWMBench captioner
├── configs/
│   ├── algorithm/{stage1,stage2,stage3}.yaml
│   ├── dataset/{agibot_pooled,agibot_task_<id>}.yaml
│   └── experiment/{stage1,stage2,stage3}.yaml
├── src/
│   ├── data/
│   │   ├── download_agibot.py
│   │   ├── reorganize_to_iws.py    ← raw HDF5 → IWS dataset format
│   │   ├── build_zarr_cache.py
│   │   └── verify_dataset.py
│   ├── train/
│   │   └── train.py                ← thin wrapper around iws/main.py
│   ├── inference/
│   │   ├── rollout.py              ← model.predict over val episodes
│   │   └── to_ewmbench_format.py   ← write predictions in EWMBench layout
│   └── evaluation/
│       ├── run_ewmbench.sh
│       └── compare.py              ← IWS vs EVAC delta tables
├── scripts/                        ← one-line bash wrappers
│   ├── 00_setup.sh
│   ├── 01_download_data.sh
│   ├── 02_reorganize.sh
│   ├── 10_train_stage1.sh
│   ├── 20_train_stage2.sh
│   ├── 30_train_stage3.sh
│   ├── 40_infer.sh
│   └── 50_eval.sh
├── checkpoints/
│   └── <run_name>/{stage1,stage2,stage3}/best.ckpt
├── outputs/
│   ├── infer/                      ← predicted videos
│   └── ewmbench/                   ← per-model metric JSONs
├── logs/                           ← stdout/stderr per run
└── docs/
    ├── BENCHMARK.md                ← live results
    ├── DECISIONS.md                ← design choices + rationale
    └── ABLATIONS.md
```

---

## 3. IWS vs EVAC — Architectural Contrast

| Axis | EVAC (baseline) | IWS (ours) |
|---|---|---|
| Architecture | Latent Diffusion (3D UNet, action ⨯ traj-map ⨯ raymap) | 3-stage: AE → Latent Dynamics (Diffusion Forcing) → Decoder finetune |
| Params | ~2.3B (1.5B trainable) | ~200M total |
| Resolution | 320×512 | 256×256 (planned) |
| Action dim | 14 (delta_action) | 16 (joint+gripper, configurable) |
| Conditioning | Cross-attn + concat + raymaps + traj maps | FiLM-like, action-only (raymaps optional via ControlNet) |
| Sampling | DDIM 27 steps | Consistency: dyn ~1 step + dec ~3 steps |
| Train cost | DeepSpeed multi-GPU | Single L40S per stage feasible |

**Bet:** IWS's 3-stage decomposition + Diffusion Forcing + consistency sampling can match EVAC quality at ~10% the parameters and >5× faster sampling, *if* (1) we close the resolution gap, (2) action conditioning is faithful, and (3) Stage-1 reconstruction is near-perfect before Stage-2.

---

## 4. Phased Plan

### **P0 — Bootstrap (½ day)**

- Create `/root/nas/iws_workspace/` tree.
- Write `.env`:
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  export HF_HOME=/root/nas/iws_workspace/.cache/hf
  export PROJECT_DIR=/root/nas/iws_workspace
  export PYTHONPATH=$PROJECT_DIR:$PROJECT_DIR/third_party/interactive_world_sim
  export CUDA_VISIBLE_DEVICES=0,1
  ```
- Clone fresh:
  - `git clone https://github.com/WangYixuan12/interactive_world_sim third_party/interactive_world_sim` → record HEAD SHA in `docs/DECISIONS.md`.
  - `git clone https://github.com/AgibotTech/AgiBotWorldChallengeICRA2026-WorldModelBaseline third_party/ICRA26WM_baseline` (we use only its EWMBench + reference configs).
- Build env via `uv`:
  ```bash
  cd third_party/interactive_world_sim
  uv venv ../../env/.venv --python 3.12
  source ../../env/.venv/bin/activate
  uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126/
  uv pip install -e .
  ```
- Smoke test: `python -c "from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import LatentWorldModel; print('ok')"`.

**Deliverable:** `bash scripts/00_setup.sh` is idempotent and prints "ok".

---

### **P1 — Data acquisition (1 day, network bound)**

Download AgiBotWorldChallenge-2026 / WorldModel split via `huggingface_hub` (HF mirror is set in env):

```bash
huggingface-cli download agibot-world/AgiBotWorldChallenge-2026 \
  --repo-type dataset \
  --include "WorldModel/*" \
  --local-dir data/raw
```

Estimated size: ~hundreds of GB (10 tasks × 3000+ trajectories with videos + HDF5). Use `--max-workers` and check disk room (`df -h /root/nas` first).

Deliverable: `data/raw/WorldModel/task_<id>/episode_<j>/{video.mp4, proprio_stats.h5, …}` for all 10 tasks.

---

### **P2 — Data adapter (2 days)**

Write `src/data/reorganize_to_iws.py` to convert AgiBot HDF5 → the layout IWS's dataset class expects.

Inferred AgiBot HDF5 schema (typical for this challenge):
- `state/joint/position`: (T, 14)
- `state/effector/position`: (T, 2) gripper widths
- video: separate `.mp4` per camera view (`head_color`, `left_hand`, `right_hand`)

Plan:

1. **Inspect** one episode → `src/data/inspect_actions.py` prints schema + ranges → save to `docs/data_audit.md`.
2. **Build IWS-compatible adapter** `src/data/agibot_dataset.py` extending `BaseImageDataset`:
   - load video via `decord`
   - load actions: concat joint(14) + effector(2) → 16D, optionally compute `delta_action`
   - sequence sampler: configurable horizon, context_length=2
3. **Compute global normalizer** across all 10 tasks once (joint and effector ranges differ across tasks; per-task normalizers leak into eval).
4. **Cache to zarr** for fast loading: `src/data/build_zarr_cache.py` → `data/processed/agibot_pooled.zarr`.
5. **Train/val split**: per-task 90/10 split, deterministic (seed=42), and **freeze split** in `data/splits/` so all runs are comparable.
6. **Verify**: `src/data/verify_dataset.py` asserts shapes, action ranges, frame counts; visualizes one sample with action timeline overlay.

**Risk:** schema drift between tasks. Mitigation: schema check in `verify_dataset.py` for every episode.

---

### **P3 — End-to-end sanity (1 day, single task, low res)**

Goal: prove pipeline works **before** spending GPU on full-res.

- Pick `task_367` (or smallest task by trajectory count) at **64×64**.
- Stage 1: 50k steps. Pass = val PSNR > 22.
- Stage 2: 10k steps. Pass = no crash, val sample looks structured.
- Stage 3: 5k steps.
- Inference rollout for 1 episode → quick visual check (`docs/qualitative_p3.md`).

**Pass criterion:** working pipeline + reasonable single-task numbers. Baseline-level metrics not required yet.

---

### **P4 — Full-resolution training, pooled 10 tasks (~7 days)**

**Resolution decision:** train at **256×256**. Rationale:
- Closer to baseline's 320×512 than 64.
- Fits 2× L40S at bs=1 with `accumulate_grad_batches=4`.
- Eval can be done at common resolution by downscaling EVAC outputs (or upscaling ours) — record this in `BENCHMARK.md`.
- Optional later push to 320×512 if memory allows after Stage-1 freezes.

**Config overrides:**
```yaml
dataset.resolution: 256
algorithm.num_latent_downsample: 3   # latent stays 32×32
algorithm.action_dim: 16
algorithm.delta_action: true         # match baseline conditioning
experiment.training.batch_size: 1
experiment.training.optim.accumulate_grad_batches: 4
experiment.training.precision: 16-mixed
```

**Stage budget on 2× L40S:**

| Stage | Steps | Wall (2 GPU) | Output |
|---|---|---|---|
| 1 (AE, horizon=1) | 200k | ~24 h | `checkpoints/pooled/stage1/best.ckpt` |
| 2 (Dynamics, horizon=10, val_horizon=200) | 300k | ~48 h | `…/stage2/best.ckpt` |
| 3 (Decoder finetune, horizon=1) | 100k | ~12 h | `…/stage3/best.ckpt` |

**Empirical guidance from upstream:** Stage 1 reconstruction must be **near-perfect** (val PSNR ~26+) before starting Stage 2. If Stage 1 plateaus low, pause and add LPIPS / raise `enc_dim`.

**Logging:** W&B online if available, otherwise `mode: offline` with `WANDB_DIR=logs/wandb`. Sync later.

**Checkpoint hygiene:** `every_n_train_steps=20000`; symlink `best.ckpt` driven by val/psnr; keep last 3 checkpoints to limit disk.

---

### **P5 — Inference (1 day)**

Write `src/inference/rollout.py`:
- Load Stage-3 ckpt + Hydra config.
- For each task, for each val episode, generate N=3 predictions (matches baseline's N=3):
  1. Encode init context (2 frames) via Stage-1 encoder.
  2. Roll out latent dynamics conditioned on h5 actions for the GT episode length (~50 frames).
  3. Decode → uint8 `THWC`.
- Save to `outputs/infer/<run_name>/task_<id>/episode_<j>/pred_<k>.mp4`.

`src/inference/to_ewmbench_format.py`: format/rename to whatever EWMBench expects (mirror what EVAC's official inference produces — derive from baseline repo).

Sanity: 1 episode side-by-side IWS vs EVAC vs GT → save GIF in `docs/qualitative.md`.

---

### **P6 — Evaluation & comparison (½ day)**

```bash
bash src/evaluation/run_ewmbench.sh IWS \
  outputs/infer/<run_name> \
  data/gt_for_ewmbench
```

`src/evaluation/compare.py`:
- Read `outputs/ewmbench/IWS/*.json` and (if available) the EVAC reference numbers from the baseline repo's README.
- Emit per-task and overall delta tables → `docs/BENCHMARK.md` (auto-overwritten each run).
- Radar chart (matplotlib) per task.

---

### **P7 — Iteration & ablations (rolling, priority order)**

| # | Ablation | Hypothesis | Cost |
|---|---|---|---|
| 1 | `delta_action: true` vs `false` | Match baseline's action representation | retrain Stage 2 only (~48 h) |
| 2 | Stage-2 horizon 10 → 16 → 32 | Long-horizon consistency improves nDTW | retrain Stage 2 |
| 3 | **Geometric prior via ControlNet** (raymaps + traj maps) — IWS already has `cm_controlnet.py` | Biggest expected win on scene_consistency / nDTW | retrain Stage 2 |
| 4 | Multi-view (`head_color` + `left_hand` + `right_hand`) | Richer spatial cue | retrain all stages |
| 5 | Per-task LoRA fine-tune on Stage 3 | Task specialization | 5k steps × 10 tasks (~5 h total) |
| 6 | Sampling steps `dyn 1→4`, `dec 3→10` | Trade speed for quality | inference-only |

Each ablation: one row in `docs/ABLATIONS.md` with delta vs pooled-base; keep rejected ones too.

---

### **P8 — Submission packaging (only if a window opens, or for offline finals)**

- Freeze Stage-3 ckpt + config under `release/`.
- Inspect HF Space `app.py` ([here](https://huggingface.co/spaces/agibot-world/ICRA26WM)) → write a matching `inference_entrypoint.py`.
- Build minimal Docker; smoke-test locally.
- `README.md`: reproducibility checklist (data hash, ckpt hash, config diff vs upstream IWS).

---

## 5. Resource Budget

| Phase | Wall-clock (2× L40S) |
|---|---|
| P0–P2 | 3-4 days (data download dominates) |
| P3 | 1 day |
| P4 | 6-7 days |
| P5–P6 | 1.5 days |
| P7 (per ablation) | 2-4 days |
| **First comparable result** | **~12-14 days** |

If targeting **offline finals (Jun 1)**: feasible with margin.

---

## 6. Decisions to Confirm

1. **Goal**: research follow-up, offline finals, or both? Affects scope of P7.
2. **Resolution**: 256 (recommended) vs 320×512 (apples-to-apples with EVAC)?
3. **Pooled vs per-task** training: pooled w/ per-task LoRA FT (recommended) vs strict per-task?
4. **Disk space for raw data**: confirm `df -h /root/nas` shows ≥ 1 TB free before P1 download.
5. **W&B**: online or offline?
6. **Action representation**: start with `delta_action: true` (match baseline) or `false` (IWS default)?

---

## 7. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Disk full during P1 | check `df -h` first; download per-task and verify before next |
| HF download throttled | mirror `https://hf-mirror.com` already set; resumable via `huggingface-cli` |
| OOM at 256² | grad checkpointing + bs=1 accum=4; fall back to 192² |
| Stage 1 plateaus | add LPIPS, raise enc_dim, longer warmup |
| Action dim mismatch in val h5 vs train | enforce schema check in `verify_dataset.py` |
| EWMBench expects specific layout / FPS | derive layout from baseline's official inference script in `third_party/ICRA26WM_baseline/` |
| Symlink crash in upstream `iws/main.py` (known issue) | patch on first hit, pin patched commit |
| AgiBot HDF5 schema differs across tasks | per-episode schema validator |

---

## 8. Immediate Next Step

If you approve, I'll execute P0:

1. Create `.env` and `README.md`.
2. Clone IWS + AgiBot baseline into `third_party/`.
3. Build `.venv` with `uv`.
4. Smoke-test imports.

Then await your answers to the §6 questions before kicking off P1 (data download).
