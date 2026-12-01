# The Amazing Race — Autonomous RC Car + SketchDrive

Real-time autonomous control of a mini FPV RC car: the car watches the track through its own camera, finds the dashed center line, and drives as many laps as it can in one minute without leaving the lane. No human in the loop.

**Course project extension — SketchDrive:** while the car drives, anyone can draw obstacles (a tree, a ramp, a barrier) on the track map from their phone. The obstacle appears in the simulator in real time, and the car has to see it in its camera and avoid it, slow down, or stop.

> Introduction to Software Engineering (OOP/OOD), Ariel University
> Exercise 4 + Course project (track 5.1–5.4: improve one of the assignments)
> **Status:** 📝 Proposal — waiting for lecturer approval

---

## Part A — The base system (Exercise 4)

### The problem

Given the live video feed from a first-person-view (FPV) camera on a mini RC car, compute steering (Wheel %) and throttle (Speed %) in real time so the car completes as many laps as possible in 60 seconds while staying on the track.

- **Pass bar:** one full lap in under 60 seconds with no lane exit.
- **Goal:** maximize laps in 60 seconds.
- **Constraints:** fully autonomous; the track may change, so driving is reactive (vision only); the project must stay simple enough for any student to run (KISS).

### How it works

```
 Frame source ──► Perception ──► Planner ──► Controller ──► Actuator
 (sim / camera /   (BEV, road     (path,       (Pure Pursuit,   (sim / car /
  video file)       mask, dash     look-ahead,  Wheel %,         none in replay)
                    chain)         speed)       Speed %)
```

1. **Frame source** delivers the latest frame (no queue, so no growing delay).
2. **Perception** undistorts the frame, warps it to a bird's-eye view (BEV), segments the road, detects the white center-line dashes and chains them into a path.
3. **Planner** picks a look-ahead point on the path and sets speed from how far ahead the path is visible and how sharply it curves.
4. **Controller** turns the look-ahead point into a steering angle with Pure Pursuit and maps it to Wheel % (50 = straight) and Speed %.
5. **Actuator** sends the command to the simulator or the car (UDP, with a 200 ms watchdog that stops the car if commands stop).

The same code runs in three modes, chosen in config:

| Mode | Source | Commands go to | Use |
| --- | --- | --- | --- |
| `sim` | Simulator | Simulator | Develop, tune, test |
| `replay` | Recorded video | Nowhere (overlay only) | Check perception on real footage |
| `real` | Car camera | Car | Race |

---

## Part B — Course project: SketchDrive (live sketched obstacles)

### Why this extension

In Exercise 4 the track is static: the driver never meets anything unexpected. SketchDrive turns the simulator into an interactive test environment (and a game — "Physical gaming"): one person draws obstacles from the phone, the autonomous car tries to survive the minute.

### How it works

```
 USER FLOW (on demand)
 TrackMapCanvas ──sketch──► SketchClassifier ──add_obstacle──► SimWorld
 (phone: draw on the map,    (tree / ramp /                    (appears in the
  or tap the FPV view)        barrier / unknown)                next frame)
                                                                   │ every frame
 DRIVING PIPELINE (every frame)                                    ▼
 Actuator ◄── Controller ◄── Planner ◄────────── Perception ◄── FrameSource
 (sim/UDP)    (Pure Pursuit)  (target path +      (dash chain +
                               behavior)           obstacle detector)
```

1. The operator draws on the top-down track map in the phone UI (or taps a spot on the FPV view, projected to the floor through the homography).
2. A small CNN classifies the sketch (≥ 70% confidence, otherwise the user picks from the top-2). A toolbox is always available as a fallback.
3. `ObstacleFactory` builds a `Tree`, `Ramp` or `Barrier` in world coordinates. Placement rules: max width = half the road, minimum distance in front of the car.
4. `SimWorld` adds it; it appears in the next rendered frame.
5. **The driver never reads the simulator's obstacle list.** It must detect obstacles from pixels:
   - **Baseline (Must):** classic CV — obstacle colors inside the road mask.
   - **Upgrade (Should):** YOLOv8n, which also knows the obstacle type.
6. The planner picks a behavior: **Cruise** (no obstacle), **Avoid** (lateral offset inside the road), **SlowDown** (ramp), **Stop** (no room on either side). Then it returns to the center line.
7. **Obstacle memory (Should):** obstacles are remembered by position along the track, so the next lap starts avoiding before the obstacle is even visible.

**Example:** the car drives straight at 60%. A tree is drawn on the right half of the road. It appears within a second, is detected (conf 0.9), the planner switches to *Avoid*: Wheel 40%, Speed 45%. After the tree, the car returns to the center line.

### OOP design

| Pattern | Where | Why |
| --- | --- | --- |
| Strategy | `FrameSource`, `Actuator` | Same driving code on the simulator, video and car |
| Strategy | `Behavior` (Cruise, Avoid, SlowDown, Stop) | Each behavior tested alone; new ones plug in |
| State | `Planner` | Clean transitions, no steering jumps between frames |
| Observer | `EventBus` | Editor doesn't know the world or the recorder |
| Factory | `ObstacleFactory` | One place maps "tree" → class |
| Template Method | `Obstacle` (abstract) | Shared skeleton; each type defines `blocks_path()`, `speed_limit()`, `render()` |

Adding a new obstacle type = one new class + registration. Nothing else changes (Open/Closed).

### Models

| | Sketch classifier | Obstacle detector |
| --- | --- | --- |
| Baseline | Toolbox (no model) | Classic CV: color + size inside the road mask |
| Model | Small CNN (PyTorch), 28×28 input | YOLOv8n (Ultralytics), fine-tuned |
| Data | [Quick, Draw!](https://quickdraw.withgoogle.com/data) + ~200 self-drawn ramps | ~3,000 frames **auto-labeled from simulator ground truth** |
| Target | ≥ 85% accuracy | mAP@0.5 ≥ 0.80, ≥ 10 detections/s on CPU |

### Benchmark

10 fixed JSON scenarios (1–5 obstacles each):

| Config | Meaning |
| --- | --- |
| A | Ex4 driver, no obstacles (baseline) |
| B | Ex4 driver, with obstacles (how much obstacles hurt) |
| C1 | SketchDrive, classic detection |
| C2 | SketchDrive, YOLO |
| C3 | C2 + obstacle memory |

Metrics: laps/min, collisions, lane exits, steering jerk, frame time. Optuna tunes the avoidance parameters against this score.

**Success criteria:** all Must requirements work live · C1: 0 collisions in ≥ 9/10 scenarios · C1 laps ≥ 70% of A · pipeline stays ≥ 25 FPS and ≤ 100 ms latency with obstacles · green CI, ≥ 70% coverage.

### Milestones

- [ ] **M1 – Approval:** SRS + README approved, form submitted (requires Ex4 driving a full lap in the simulator)
- [ ] **M2 – Obstacles in the simulator:** `Obstacle` classes, factory, `SimWorld.add_obstacle`, JSON scenarios
- [ ] **M3 – Phone editor:** track-map canvas, toolbox, delete/clear, placement rules
- [ ] **M4 – Classic detection + avoidance:** avoid / stop / return to center, overlay, CSV ← *minimum for the demo*
- [ ] **M5 – First benchmark:** configs A, B, C1
- [ ] **M6 – Models:** sketch classifier, auto-labeled dataset, YOLO, slow down for ramps
- [ ] **M7 – Memory & tuning:** obstacle memory, Optuna, configs C2, C3
- [ ] **M8 – Demo:** recorded video, results in this README. *Stretch:* two-player mode, chaos mode, track memory

---

## Tech stack

| Layer | Choice |
| --- | --- |
| Language | Python 3.11 |
| Vision | OpenCV, NumPy |
| Server | FastAPI, uvicorn, WebSocket |
| Web UI | Plain HTML/JS (no build step), canvas for sketching |
| Config | YAML |
| Tuning | Optuna |
| Models | PyTorch (sketch CNN), Ultralytics YOLOv8n |
| Tests | pytest, pytest-cov, GitHub Actions |

## Repository layout

```
src/
  core/         interfaces and shared types (FrameSource, Actuator, Obstacle)
  perception/   calibration, BEV warp, road mask, dash chain, obstacle detector
  planning/     planner, behaviors/, obstacle memory, track memory
  control/      bicycle model, Pure Pursuit, speed policy
  editor/       sketch classifier, obstacle factory
  sources/      camera, video file
  sim/          simulator, SimWorld, obstacle rendering
  actuators/    car (UDP), null
  server/       FastAPI app + static web UI (track-map canvas)
  recorder/     video and CSV writers
tools/          calibration, BEV point picker, tuning, benchmark, dataset export
models/         trained weights
configs/        sim.yaml, replay.yaml, real.yaml
scenarios/      JSON obstacle scenarios
tests/          unit tests, golden frames, simulator scenarios
docs/           SRS, ADRs, benchmark reports, AI usage log
runs/           recordings (git-ignored)
```

## Quick start

> Commands will be finalized once the code is in place.

```bash
pip install -r requirements.txt
python -m src.main --config configs/sim.yaml
```

Then open `http://<laptop-ip>:8000` on a phone connected to the same Wi-Fi. The obstacle editor is on the same page as the live video.

## Recordings

Every run is saved to `runs/<timestamp>/`:

- `original.mp4`: the raw source video
- `overlay.mp4`: center path (yellow), Wheel/Speed, obstacle boxes, current behavior
- `commands.csv`: `time, frame, wheel, speed` at the source frame rate (unchanged Ex4 format)
- `telemetry.csv`: confidence, visible path length, latency, mode, `obstacle_kind`, `obstacle_conf`, `behavior`
- `events.csv`: obstacle added/removed, with time and position
- `config.yaml`: the exact config used

## Testing strategy

Unit tests for geometry, control math, factory and placement rules (mocks instead of real models) · golden-frame tests for perception · model evaluation after every training · simulator regression scenarios in CI (fail on score drop) · replay checks on every new real recording · integration tests for latency, watchdog and e-stop · the live demo as acceptance.

## Results

_To be filled after the races and the benchmark: laps per minute, collisions per config, best lap time, links to demo videos._

## Team

_Names, IDs and roles._

## Documents

- 📄 SRS: `docs/SRS.md`
- 📐 ADRs: `docs/adr/`
- 📊 Benchmark reports: `docs/benchmark/`
- 🤖 AI usage log: `docs/AI_USAGE.md` (per course policy)

## References

- Course repo: <https://github.com/benmoshe/Intro2SE>
- Car-control starting point: <https://github.com/naomital/my-car-control>
