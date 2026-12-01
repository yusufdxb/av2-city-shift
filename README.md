# City Shift

[![CI](https://github.com/yusufdxb/av2-city-shift/actions/workflows/ci.yml/badge.svg)](https://github.com/yusufdxb/av2-city-shift/actions/workflows/ci.yml)

A pre-registered study on the [Argoverse 2 motion forecasting dataset](https://www.argoverse.org/av2.html) of a learned predictor that made a planner brake for parked cars. It finds the failure, fixes it, replicates the fix on fresh scenes against a dose-matched sham, and reports the fixes that failed.

<a href="https://youtu.be/X_JOo6AltDY"><img src="https://img.youtube.com/vi/X_JOo6AltDY/maxresdefault.jpg" alt="21-second demo: the model predicts parked cars will drive off, the car brakes for them, and the stopped-agent fix lets it drive through" width="270"></a>

*21-second demo (YouTube): real outputs of one trained model on an Argoverse 2 scene.*

## Headline result

**Unnecessary hard brakes cut by 44.9% with a pre-registered fix for a trajectory predictor that made the planner brake for parked cars.**<br><sub>Closed-loop log-replay simulation on 8,140 fresh Argoverse 2 scenes no compared model trained on (99.375% CI 37.7 to 51.4%); collisions within the registered +0.3 pp margin; 41.0 pp beyond a dose-matched sham.</sub>

## What it does

- Finds that the predictor misses parked cars far more than constant velocity does.
- Fixes it with a constant-velocity forecast for stopped agents, replicated on fresh scenes.
- Reports the fixes that failed, plus a TensorRT path and independent audit scripts.

## Results

| Measure | Value | Basis |
|---|---|---|
| Unnecessary hard brakes, fix vs original model | 44.9% fewer | 8,140 fresh scenes; CI 37.7 to 51.4% |
| Reduction beyond a dose-matched sham | 41.0 pp | CI 32.8 to 50.2 pp |
| Collision change from the fix | +0.04 pp | Margin +0.3 pp; CI -0.14 to +0.22 pp |
| Reduction on a disjoint 10,000-scene reserve | 61.2% | Stop-line harness; 29.3 pp beyond sham; CI 55.5 to 66.4% |
| Stopped-agent miss rate, model vs constant velocity | 0.52 vs 0.09 | Stopped non-focal agents; CI +0.424 to +0.436 (difference) |
| Retraining on all scored agents, hard brakes | 1.1% more | No reduction; reduction CI -6.3 to +3.6% |
| Miss rate in an unseen city | +5.3% | 98.75% CI 3.3 to 7.2%; 6 cities |
| Planning failures in an unseen city | +4.3% | Below the registered +10% bar |

## Quick start

```bash
pip install -e ".[dev]"
# check the published numbers without retraining (row-level tables are attached to GitHub releases)
gh release download v1.2 -R yusufdxb/av2-city-shift -p stage4-per-row-results.tar.gz && tar xzf stage4-per-row-results.tar.gz
python scripts/audit_stage4.py       # recomputes the replication results from the released tables
pytest -q                            # 40 scene-builder checks are generated only when the raw training data is present
```

`audit_stage4.py` is the independent recomputation for the fresh-scene replication; it imports nothing from the package. The other audit scripts, the full rerun and the data download are in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#reproduce).

## Architecture

- `src/cityshift/model.py`, `train.py`: a 1.44M-parameter query-based transformer predictor and its training loop.
- `src/cityshift/closedloop.py` and later variants: the closed-loop planning harness that scores collisions and hard brakes.
- `src/cityshift/export_trt.py`: ONNX and TensorRT export with a parity gate.
- `scripts/audit_*.py`: independent recomputation of every registered decision from the released tables.
- `docs/preregistration/`: the registrations and their deviation logs.

## Validation

| Check | Result | Where |
|---|---|---|
| Registered hypotheses | 13 original, plus later replication and scope tests | [docs/preregistration](docs/preregistration) |
| Training runs | 37 completed | [docs/RESULTS.md](docs/RESULTS.md) |
| Independent recomputation, extension | Checks cohorts, gates and verdicts | `scripts/audit_v2.py` |
| Independent recomputation | Re-derives all 13 original registered decisions | `scripts/audit_decisions.py` |
| Collision-checker calibration | 0.42% at-fault on replayed human drives | Needs below 1% |
| Stand-still forecast control | Collides 5.2x as often as the model | Needs at least 2x |
| TensorRT FP16 vs FP32 reference | Within 1% on minFDE and miss rate | Deployment gate |
| Unit tests and lint | Run in CI | `.github/workflows/ci.yml` |

## Limitations

- The closed loop is a privileged harness, not a driving simulator: speed-only planning along the human's logged route, other agents replay their logs, and the window is 6 s.
- 77 to 84% of at-fault collisions happen after the car passes the end of the logged route. Scored only on the route, the registered collision control fails, so the collision margin mostly measures driving past the route end, and route-only collision results are weak evidence.
- These experiments do not establish collision safety. Hard braking is a proxy: the simulated car braked while the logged human did not.
- One dataset, six US cities, a small model. Intervals are conditional on these cities and trained checkpoints, and do not capture retraining variance.
- The stopped-agent failure is model- and horizon-dependent: a stronger model does not show it, the small model does not show it at two-second endpoints, and the stronger model's planning claims are uninterpretable.

## Documentation

- [docs/RESULTS.md](docs/RESULTS.md): the full study summary, every hypothesis and its bar, all result tables, and the exploratory follow-ups.
- [docs/VALIDATION.md](docs/VALIDATION.md): all limitations and the audit trail.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): design, model, closed-loop test, deployment, what broke, reproduction commands and data license.
- [docs/v2.md](docs/v2.md): the extension evidence guide.
- [docs/preregistration/](docs/preregistration): registrations and deviation logs.

MIT license, see [LICENSE](LICENSE). Argoverse 2 data is CC BY-NC-SA 4.0 and is not covered by it; see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#data-and-license).
