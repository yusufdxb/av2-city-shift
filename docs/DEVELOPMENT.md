# Development

Study design, model, closed-loop test, deployment, debugging history, reproduction commands and data license, moved from the front-page README.

## Design

**Leave one city out.** For each of the six cities (Austin, Dearborn, Miami, Palo Alto, Pittsburgh, Washington DC), a model is trained on the other five. Its comparator is a model trained on all six. Both see the same number of training scenarios (128,000) for the same number of steps, and both are scored on the *same* validation scenarios from the held-out city, so they differ only in whether that city was in training and in the random draw of training scenarios (which the three seeds vary). Three seeds per arm; the seeds vary both initialisation and the training-sample draw.

| Arm | Role | Runs |
|---|---|---|
| LOCO-*c* | treatment: trained without city *c* | 6 cities x 3 seeds |
| ALL | control: trained on all six cities, same size | 3 seeds |
| NOMAP | positive control: map input removed, must be clearly worse | 1 |
| Random rejection | sham for H2, rejects the same 20% dose | analysis only |
| Oracle rejection | reference for H2: rejects the 20% with the largest true error (seed-averaged minFDE) | analysis only |

**Statistics.** Pooled effects are means over the six city folds. Each hypothesis is decided by a scenario-level paired bootstrap CI (10,000 draws, resampling within each city) at the Bonferroni level for the four-hypothesis family, 98.75%, together with its magnitude bar. An exact sign-flip test over folds is reported as fold consistency only: with six folds its two-sided floor is 2/64 = 0.031, which no multiplicity correction over four tests can pass. The registration originally used that test with Holm correction; the error was caught by an external code review before any confirmatory scoring and is recorded as deviation 3.

## Model

A 1.44M-parameter query-based transformer, small enough to train in about 35 minutes on a single desktop GPU:

- **Agents:** up to 32 agents, 5 s of history each, encoded by a temporal 1D convolution. Everything is expressed in the focal agent's frame.
- **Map:** up to 128 lane centerlines and crosswalks, each resampled to 20 points and encoded with a PointNet.
- **Scene encoder:** 3 pre-LN transformer layers over all agent and map tokens.
- **Decoder:** 6 learned mode queries cross-attend to the scene, and each emits a 6 s trajectory and a probability.
- **Training:** winner-takes-all regression plus mode classification, AdamW with a cosine schedule, bf16 autocast.

Pilot model on a held-out development slice of the training split (not the validation split, not a study result; source: [`reports/pilot/dev_metrics.json`](../reports/pilot/dev_metrics.json)):

| minADE (m) | minFDE (m) | Miss rate | brier-minFDE |
|---|---|---|---|
| 0.929 | 1.555 | 0.223 | 2.179 |

For context only: the Argoverse 2 paper's strongest baseline, WIMP, reports minFDE 2.90 and miss rate 0.42 at K=6 on vehicles, and 2022 leaderboard entries report brier-minFDE 1.92 to 2.16 on the test set. These are different splits and agent mixes, so the comparison is indicative, not a benchmark claim.

## Closed-loop test (Stage 2)

Open-loop accuracy cannot say whether an error matters: a 3 m miss on a car 80 m away changes nothing, a 1 m miss on a car cutting in changes everything. Stage 2 puts the predictor in a loop:

1. At 5 s the self-driving car's own logged track is handed to a planner. The other agents replay their logs and do not react.
   **The planner is privileged by design:** it follows the human driver's *future* path and its speed is capped at the human's future maximum speed plus 1 m/s. It only chooses how fast to go along that path. This makes Stage 2 a paired sensitivity test of one planner to its forecasts, not a general driving benchmark.
2. Every second, the planner forecasts up to 16 nearby agents, ranked by how close they come to the car's route. It picks one of 11 constant-acceleration speed profiles along the car's logged path and executes it for 1 s.
3. The drive is scored against where every agent actually went. The outcomes are an at-fault collision (exact oriented-box overlap, agent ahead of the car) or an unnecessary hard brake (at or below -4 m/s² when the human driver never braked that hard).

Development-slice numbers for every control are in [`reports/pilot/stage2_dev_summary.json`](../reports/pilot/stage2_dev_summary.json). Controls: an oracle planner given the true futures (ceiling), constant-velocity and "everyone stands still" forecasts (floors, and a positive control), and a replay of the human's own drive (collision-checker calibration, must be below 1%).

## Deployment

The model exports to ONNX and TensorRT. The gate compares engines against a true FP32 reference on 2,000 validation scenarios, using the confirmatory all-city seed-0 model on an idle desktop GPU (source: [`reports/confirmatory/deploy_report.json`](../reports/confirmatory/deploy_report.json)):

| | minFDE change | Miss rate change | Batch 1 (p50) | Batch 32 (p50) |
|---|---|---|---|---|
| PyTorch FP32 | reference | reference | 1.32 ms | 3.35 ms |
| TensorRT FP32 | 0.0% (paths within 0.14 mm) | 0.0% | 0.59 ms | 1.97 ms |
| TensorRT FP16 | +0.13% | -0.64% | 0.39 ms | 0.97 ms |

Gate: pass (FP32 within 1 cm; FP16 within 1% on minFDE and miss rate). The FP16 aggregate barely moves, but the largest single-coordinate difference across the 2,000 scenes is 1.45 m, on one mode of one scene. The latency figures time the predictor alone, not the closed-loop serving path (scene building and planning run on the CPU). FP16 is 3.4x faster than PyTorch at batch 1 and 3.5x at batch 32.

**The whole serving path, not just the model** ([report](../reports/serving/serving_report.json)): one closed-loop replan (select agents, build inputs, batch up to 16 agents into one inference, plan), measured over 23,988 replans of 3,998 development-slice drives on an otherwise idle GPU. Median milliseconds per replan:

| | PyTorch FP32 | TensorRT FP32 | TensorRT FP16 |
|---|---|---|---|
| Inference | 2.08 | 1.29 | 0.79 |
| Input building (CPU) | 1.07 | 1.06 | 1.05 |
| Planning (CPU, numpy) | 5.35 | 5.33 | 5.33 |
| End to end | 9.10 | 8.26 | 7.78 |

TensorRT FP16 makes inference 2.6x faster but the replan only 1.17x faster: the numpy planner is about 69% of the time, so it, not the model, is the next thing to optimise. FP16 changes the chosen acceleration in 1.8% of replans and the final outcome (collision or unnecessary hard brake) in 0.48% of drives (19 of 3,998). Once a decision diverges, later inputs differ too, so the largest per-agent trajectory differences in the report (up to 26.6 m on one mode) include that closed-loop drift and are not pure FP16 rounding.

**Serving the fix** ([report](../reports/serving/serving_policies_report.json)): the same benchmark with the forecast policies from Stages 3 and 4 inserted before planning (closed loop v2 scoring). Because PATCH replaces stopped agents' forecasts with constant velocity anyway, those agents can skip the model entirely; that cut the agents sent to inference from 293,134 to 109,357 (63% fewer). Median milliseconds per replan:

| Policy | PyTorch FP32 | TensorRT FP16 |
|---|---|---|
| None (focal-only model) | 9.01 | 7.72 |
| PATCH | 9.02 | 7.73 |
| PATCH, stopped agents skip inference | 7.73 | 6.66 |
| TRIM | 9.05 | 7.76 |

The fix is free, and served with skipped inference it makes the TensorRT FP16 replan 14% faster. Under PATCH, TensorRT FP16 and PyTorch FP32 disagree on the final outcome of 3 of 3,998 drives (0.075%), against 19 (0.48%) without it. Planning (5.3 ms) remains the bottleneck.


## What broke along the way

Every one of these was found by a diagnostic before any change was made, and each is recorded in the pre-registration's deviations log. The last one was found after the results were in.

1. **Training diverged at about step 6,000.** The loss jumped from 4.0 to 10.5 and never recovered. Logging showed the gradient norm climbing from about 20 to 5e7, and the focal token's RMS growing from 1.7 to 17.5 over 5,600 steps. Cause: pre-LN transformer stacks were built without a final LayerNorm, so the residual stream grew without bound. After adding one, the RMS stays at 1.0.
2. **The six modes were interchangeable.** The mode-probability loss sat at log 6 even when memorising 512 scenarios. The mode queries were initialised at std 0.02 against scene tokens of RMS about 1, so dropout noise swamped mode identity. A single-seed ablation on the overfit test isolated it. Raising the query init to std 1.0 took development miss rate from 0.68 to 0.43 at 10k steps.
3. **The "FP32" deployment reference was not FP32.** PyTorch lets cuDNN convolutions use TF32 by default, which moved the GPU reference 14 cm from a CPU FP32 reference. TensorRT FP32 is within 0.2 mm of true FP32.
4. **The FP16 engine returned NaN on 94% of scenes.**
   - Not an overflow: pure FP16 in PyTorch was clean, and pinning LayerNorm or softmax to FP32 did not help.
   - Exposing intermediate tensors (which prevents layer fusion) made the NaN vanish.
   - The clean scenes were exactly the ones with no padded lanes. A padded lane is all zeros, and its direction is computed as 0 / (0 + 1e-6). The fused FP16 kernel flushes 1e-6 to zero, the resulting 0/0 NaN enters attention as a value vector, and zero attention weight times NaN is still NaN.
   - Fix: padded lanes get a dummy 1 m polyline before inference. Outputs are unchanged in FP32 (0.0 m difference).
5. **The oracle planner crashed.** Given perfect futures, it still hit 3 of 200 scenarios. A trace showed a stopped 12 m bus outside the 12 agents nearest the car (ranked by centre distance) until it was 12 m away at 13 m/s. Ranking agents by distance to the car's route instead brought oracle collisions from 1.5% to 0.2%.
6. **The human driver "hard braked" in 41% of drives.** This was noise in the logged velocity channel. Speed derived from smoothed positions flags 0.2%.
7. **The post-run audit caught an analysis bug.** An independent recomputation matched every headline number except H2 and H3 (0.3338 vs 0.3330). The per-seed column matcher selected columns by suffix, so asking for `min_fde` also picked up `brier_min_fde`, and the oracle ranking was a blend of the two. With an exact match and a regression test, H2 is 0.3330 and H3 is +0.0052; no decision changed. Both outputs are kept (deviation 4).


## Reproduce

**Check the published numbers without retraining.** The row-level tables are attached to GitHub releases. They are derived from Argoverse 2 and carry its CC BY-NC-SA 4.0 license, not the code's MIT license. Each audit script is an independent plain pandas/numpy recomputation that imports nothing from `cityshift`.

```bash
pip install -e ".[dev]"
# Stage 1 and 2 (H1 to H4, positive controls): per-scenario tables, release v1.0
gh release download v1.0 -R yusufdxb/av2-city-shift -p per-scenario-results.tar.gz && tar xzf per-scenario-results.tar.gz
python scripts/audit_recompute.py evals
# Stage 3a and 3 (H5 to H9, closed-loop controls): per-agent and per-scenario tables, release v1.1
gh release download v1.1 -R yusufdxb/av2-city-shift -p stage3-per-row-results.tar.gz && tar xzf stage3-per-row-results.tar.gz
python scripts/audit_stage3.py      # verifies reports/stage3/SHA256SUMS, exits non-zero on any mismatch > 1e-9
# Stage 4 (H10 to H13): closed-loop, open-loop and risk tables plus the replication pool IDs, release v1.2
gh release download v1.2 -R yusufdxb/av2-city-shift -p stage4-per-row-results.tar.gz && tar xzf stage4-per-row-results.tar.gz
python scripts/audit_stage4.py
# every registered decision (H1 to H13): gates, fresh bootstrap intervals, components and verdicts; needs all three releases unpacked (about 2 min)
python scripts/audit_decisions.py
# exploratory planner sweep tables for model seeds 0 to 2 (reports/sensitivity/summary.json is their summary), release v1.4
gh release download v1.4 -R yusufdxb/av2-city-shift -p exploratory-sweep-3seed.tar.gz && tar xzf exploratory-sweep-3seed.tar.gz
sha256sum -c reports/sensitivity/SHA256SUMS && PYTHONPATH=src python scripts/summarize_sensitivity.py
# exploratory mechanism audit (per-decision and per-agent rows for seeds 0 to 2), release v1.4
gh release download v1.4 -R yusufdxb/av2-city-shift -p exploratory-mechanism.tar.gz && tar xzf exploratory-mechanism.tar.gz
(cd reports/mechanism && sha256sum -c SHA256SUMS) && python scripts/summarize_mechanism.py --seeds 0,1,2
```

**Follow-ups A to E, release v1.5.** The release assets and their exact row-file locations are listed in the [release inventory](../reports/followups/release_v1.5.json). A includes the production and parity tables with their `.report.json` files; E includes all parts and the stored stop-line diagnostics. The replay asset supplies B/C and D's Stage 3 and Stage 4 rows. Historical A and E runs have no validated manifests; this gap is recorded in the inventory rather than filled retrospectively. Checksums verify the bytes, not historical settings ([checksums](../reports/followups/SHA256SUMS), [inventory](../reports/followups/release_v1.5.json)).

```bash
# first unpack the v1.1 and v1.2 tables above
gh release download v1.5 -R yusufdxb/av2-city-shift -p study-a-row-results.tar.gz \
  -p study-e-row-results.tar.gz -p followup-replay-rows.tar.gz
for asset in study-a-row-results.tar.gz study-e-row-results.tar.gz followup-replay-rows.tar.gz; do tar xzf "$asset"; done
sha256sum -c reports/followups/SHA256SUMS   # from the repository root
mkdir -p /tmp/cityshift-followups
CUDA_VISIBLE_DEVICES='' python -m cityshift.study_a --rows runs/followups/study_a.parquet \
  --parity runs/followups/study_a_parity.parquet.report.json --out /tmp/cityshift-followups/study_a.json
CUDA_VISIBLE_DEVICES='' python scripts/analyze_followups.py --out /tmp/cityshift-followups/summary.json
CUDA_VISIBLE_DEVICES='' python scripts/analyze_censored.py --out /tmp/cityshift-followups/censored.json
CUDA_VISIBLE_DEVICES='' python -m cityshift.study_e --parts runs/followups/study_e --out /tmp/cityshift-followups/study_e.json
# Compare with reports/followups/study_a.json, summary.json, study_e.json and reports/censored/summary.json.
```

Future A and E runs record settings, source and checkpoint hashes, pool selection and package versions, and refuse to reuse an output location with different recorded settings or fingerprints, or with no manifest. E also validates existing part membership and columns before skipping a chunk ([manifest validation](../src/cityshift/run_manifest.py), [A runner](../src/cityshift/followup_a.py), [E runner](../src/cityshift/followup_e.py)). The full-rerun commands below spell out the runner configuration; use a fresh output location for the historical tables ([A report](../reports/followups/study_a.json), [release inventory](../reports/followups/release_v1.5.json)).

**Full rerun.**

```bash
pip install -e ".[dev,deploy,figures]"   # plus s5cmd (https://github.com/peak/s5cmd) for the download
# data: ~53 GB (train + val), public bucket
s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/motion-forecasting/train/*" data/raw/train/
s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/motion-forecasting/val/*"   data/raw/val/
python -m cityshift.preprocess --raw data/raw --out data/pp --split train
python -m cityshift.preprocess --raw data/raw --out data/pp --split val

ROOT=data/pp scripts/run_confirmatory.sh 128000     # 22 training runs; exits non-zero if any run failed
ROOT=data/pp scripts/evaluate_all.sh                # Stage 1 scoring + analysis
RAW=data/raw/val scripts/run_stage2.sh              # Stage 2 closed loop + analysis
# Stage 3a: every validation agent, baselines + ALL + LOCO checkpoints, then the H5/H6 analysis
PYTHONPATH=src python -m cityshift.multiagent_eval --root data/pp --raw data/raw/val --split val \
  --baseline CV LANE STATIC \
  $(for s in 0 1 2; do echo --checkpoint ALL_s$s=runs/ALL/seed$s/model.pt; \
    for c in austin dearborn miami palo-alto pittsburgh washington-dc; do \
      echo --checkpoint LOCO-${c}_s$s=runs/LOCO-$c/seed$s/model.pt; done; done) \
  --out evals/stage3a/per_agent.parquet
PYTHONPATH=src python -m cityshift.analysis_stage3a --parquet evals/stage3a/per_agent.parquet --out evals/stage3a/results.json
scripts/run_stage3.sh data/raw/train data/raw/val data/pp data/pp_multi   # Stage 3: MULTI training, H7 to H9
scripts/run_stage4.sh data/raw/train data/pp data/pp_multi                # Stage 4: MIX training, H10 to H13
python -m cityshift.export_trt --root data/pp --ckpt runs/ALL/seed0/model.pt --out evals/deploy
python scripts/bench_serving.py --raw data/raw/train --focal-root data/pp            # serving path -> reports/serving/serving_report.json
python scripts/bench_serving_policies.py --raw data/raw/train --focal-root data/pp   # forecast policies -> serving_policies_report.json
python scripts/parity_patch_skip.py --raw data/raw/train                             # PATCH vs PATCH-skip-inference parity
# exploratory (not registered), after Stage 4: mechanism audit and planner sweep on the replication pool
for s in 0 1 2; do PYTHONPATH=src python -m cityshift.mechanism --raw data/raw/train --seed $s \
  --out reports/mechanism/mechanism_audit_seed$s.json; done
PYTHONPATH=src python scripts/summarize_mechanism.py --seeds 0,1,2
PYTHONPATH=src python -m cityshift.sensitivity --raw data/raw/train --seed 0 --out runs/sensitivity/sweep_seed0.parquet
for s in 1 2; do PYTHONPATH=src python -m cityshift.sensitivity --raw data/raw/train --seed $s --arms ALL,PATCH \
  --out runs/sensitivity/sweep_seed$s.parquet; done   # about 70 to 85 min per seed
PYTHONPATH=src python scripts/summarize_sensitivity.py
PYTHONPATH=src python -m cityshift.replay --raw data/raw/train --out runs/followups/replay_rows.parquet   # CPU, about 1 min
PYTHONPATH=src python scripts/analyze_followups.py   # stopped agents that move off; route-end censoring
PYTHONPATH=src python -m cityshift.replay --stage 3 --raw data/raw/val --out runs/followups/replay_rows_stage3.parquet
PYTHONPATH=src python scripts/analyze_censored.py    # every registered closed-loop component on the route (study D)
PYTHONPATH=src python -m cityshift.followup_a --raw data/raw/train --arms ALL --limit 100 --device cuda \
  --seeds 0,1,2 --chunk 1000 --workers 20 --out runs/followups/rerun/study_a_parity.parquet   # GPU parity gate
PYTHONPATH=src python -m cityshift.followup_a --raw data/raw/train --arms TRIMNF,PATCHSUB --device cuda \
  --seeds 0,1,2 --chunk 1000 --workers 20 --out runs/followups/rerun/study_a.parquet          # study A, GPU
PYTHONPATH=src python -m cityshift.study_a --rows runs/followups/rerun/study_a.parquet \
  --parity runs/followups/rerun/study_a_parity.parquet.report.json
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python scripts/pilot_stopline.py --raw data/raw/train     # stop-line pilot, CPU, development scenes
PYTHONPATH=src python -m cityshift.followup_e --raw data/raw/train --out-dir runs/followups/rerun/study_e \
  --device cuda --seeds 0,1,2 --chunk 500 --workers 16 --mem-fraction 0.25   # study E, GPU, resumable
PYTHONPATH=src python -m cityshift.study_e --parts runs/followups/rerun/study_e
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python scripts/diagnose_stopline.py --raw data/raw/train \
  --parts runs/followups/rerun/study_e   # stop-line compliance
python scripts/plot_results.py --root data/pp        # the figures in docs/figures
pytest -q   # the 40 scene-builder checks are generated only when the raw training data is present
```

| Path | What it is |
|---|---|
| `src/cityshift/preprocess.py` | raw scenarios to fixed-shape agent-centric arrays |
| `src/cityshift/scene.py` | the same input builder for any agent at any time step (used in closed loop; tested equal to preprocessing) |
| `src/cityshift/model.py`, `train.py` | predictor and training loop |
| `src/cityshift/evaluate.py`, `analysis.py` | Stage 1 scoring, uncertainty signals, pre-registered statistics |
| `src/cityshift/closedloop.py`, `analysis_stage2.py` | Stage 2 harness and statistics |
| `src/cityshift/export_trt.py` | ONNX and TensorRT export with the parity gate |
| `docs/preregistration/` | the five registrations (Stages 1, 2, 3a, 3, 4) and their deviation logs |

## Data and license

Argoverse 2 data is © 2021 Argo AI, LLC, provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only, with attribution and share-alike. This repository contains no dataset files, only code that downloads and processes them. The code in this repository is MIT licensed (see [`LICENSE`](../LICENSE)); that license does not extend to the data or to anything derived from it. This project is not affiliated with or endorsed by Argo AI.

```bibtex
@inproceedings{wilson2021argoverse2,
  title     = {Argoverse 2: Next Generation Datasets for Self-Driving Perception and Forecasting},
  author    = {Wilson, Benjamin and Qi, William and Agarwal, Tanmay and Lambert, John and Singh, Jagjeet and
               Khandelwal, Siddhesh and Pan, Bowen and Kumar, Ratnesh and Hartnett, Andrew and
               Kaesemodel Pontes, Jhony and Ramanan, Deva and Carr, Peter and Hays, James},
  booktitle = {Neural Information Processing Systems Datasets and Benchmarks Track},
  year      = {2021}
}
```

## Quick start and code map

```bash
pip install -e ".[dev]"
# check the published numbers without retraining (row-level tables are attached to GitHub releases)
gh release download v1.2 -R yusufdxb/av2-city-shift -p stage4-per-row-results.tar.gz && tar xzf stage4-per-row-results.tar.gz
python scripts/audit_stage4.py       # recomputes the replication results from the released tables
pytest -q                            # 40 scene-builder checks are generated only when the raw training data is present
```

`audit_stage4.py` is the independent recomputation for the fresh-scene replication; it imports nothing from the package. The other audit scripts, the full rerun and the data download are in [docs/DEVELOPMENT.md](DEVELOPMENT.md#reproduce).

- `src/cityshift/model.py`, `train.py`: a 1.44M-parameter query-based transformer predictor and its training loop.
- `src/cityshift/closedloop.py` and later variants: the closed-loop planning harness that scores collisions and hard brakes.
- `src/cityshift/export_trt.py`: ONNX and TensorRT export with a parity gate.
- `scripts/audit_*.py`: independent recomputation of every registered decision from the released tables.
- `docs/preregistration/`: the registrations and their deviation logs.
