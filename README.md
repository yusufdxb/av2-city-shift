# City Shift

A self-driving planner kept braking hard for parked cars. This repository finds out why, fixes it, and tests the fix on scenes no model had seen.

<a href="https://youtu.be/X_JOo6AltDY"><img src="docs/figures/street.png" alt="Before: red strips show where the model expected parked cars to go, and the blue car brakes. After: the same street with the fix, and it drives on."></a>
<sub>One Argoverse 2 scene, rendered from recorded positions and the model's own forecasts. Red: forecasts for parked cars that enter our lane. <a href="https://youtu.be/X_JOo6AltDY">21-second demo</a></sub>

| | Before | After |
|---|---|---|
| Scenes with a needless hard brake, of 8,140 held-out scenes | 7.9% | **4.4%** |
| Same change on the same number of random agents (control) | 7.9% | 7.8% |

Simulated driving on recorded scenes, mean of three trained models. Per city the cut averages 44.9% (99.375% CI 37.7 to 51.4%).

## What I built

- A 1.44M-parameter transformer that forecasts traffic, trained on six US cities, and a closed-loop harness that turns forecasts into braking.
- The diagnosis: benchmarks score one interesting agent per scene, but the planner reacts to all of them. On stopped cars the model misses 52% of the time, constant velocity 9%. Each path into the lane is unlikely; the planner adds them up and brakes.
- The fix: a constant-velocity forecast for stopped cars. It also removes 63% of the model calls.
- The proof: hypotheses and pass marks registered before scoring, and audit scripts that recompute every verdict without importing the package.
- Deployment: ONNX and TensorRT export behind a parity gate.

## How it works

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/flow-dark.svg"><img src="docs/figures/flow-light.svg" alt="Recorded scene to transformer. Moving agents keep its forecast, stopped agents get a constant-velocity forecast, then the planner decides."></picture>

The planner replans every second and weighs collision probability against progress, so small risks count.

## Check the result yourself

```bash
pip install -e ".[dev]"
gh release download v1.2 -R yusufdxb/av2-city-shift -p stage4-per-row-results.tar.gz
tar xzf stage4-per-row-results.tar.gz
python scripts/audit_stage4.py
```

This recomputes the headline from the released per-scene tables. No GPU or dataset needed.

## Evidence

[Results, including the fixes that failed](docs/RESULTS.md) · [Scope, limitations and audit trail](docs/VALIDATION.md) · [Pre-registrations](docs/preregistration) · [Model, harness and reproduction](docs/DEVELOPMENT.md) · [Extension study](docs/v2.md)

MIT license. Argoverse 2 data and the scene shown: CC BY-NC-SA 4.0.
