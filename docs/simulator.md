# Simulator and measuring tools

Setup (once), Python 3.11:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

If pip reports an SSL certificate error, add `--use-feature=truststore`.

| Command (prefix with `.venv\Scripts\python`) | What it does |
| --- | --- |
| `-m tools.drive` | Drive by keyboard: A/D steer, W/S speed, SPACE stop, R restart, Q quit (English keyboard) |
| `-m tools.drive --camera --steer 27` | Watch it drive by camera only, with wheels that turn 27° |
| `-m tools.drive --camera --steer 27 --scenario scenarios/s08_slalom.json` | The same, with obstacles on the road. Keys 1/2/3 add a tree/barrier/ramp ahead, X removes all |
| `-m tools.benchmark` | Laps, collisions and lane exits on the 10 scenarios (several minutes) |
| `-m tools.replay "media/original (3).mp4"` | Run lane detection on a real video, saved in `runs/replay/` |
| `-m tools.drive --auto` | Watch a driver that knows the true line (testing only) |
| `-m tools.drive --variation 5` | Another random sheet: shape, color, width, dashes |
| `-m tools.measure_sim` | Turning circle, speeds, stopping distances, laps per minute |
| `-m tools.measure_sheet photo.jpg --size 70 100` | Measure a sheet from a phone photo |
| `-m tools.calibrate_camera board.mp4 --square 2.5` | Lens settings from a chessboard video |
| `-m pytest` | Run the tests |

Add `--reverse` to `drive` or `measure_sim` for the other driving direction.

`configs/driver.yaml` holds the driver settings. `configs/sim.yaml` marks each number as measured, estimated or a guess.

## How it finds the road

1. The frame is flattened to a to-scale view of the floor from above.
2. Thin marks that stand out from their surroundings are kept, dark or light, so the sheet color
   does not matter.
3. Short marks are dashes, long ones are solid lines. Dashes are linked into a path that never
   crosses a solid line.
4. With fewer than two dashes in view, it stays half a lane from the nearest solid line. If that
   is hidden too, it follows the last seen path for half a second, then stops. There is no
   time limit while a solid line is in view.

Known limits: if the car is already off the sheet, it may follow the outer line from the wrong
side. On the printed grey mat, colored patterns are sometimes mistaken for dashes.

## Obstacles

- **In the simulator:** trees, barriers and ramps (`src/sim/obstacles.py`). A new one appears in the
  next frame. It may be at most half a lane wide and must leave 15 cm of free road in front of the
  car, otherwise it is refused with the reason. A new kind is one class plus one line in
  `src/editor/obstacle_factory.py`. The 10 test layouts are in `scenarios/`.
- **Seeing them:** by color, from the camera picture only. The colors (teal, blue, violet) are almost
  absent from all our recordings. In samples of 7 real videos there was no confirmed false obstacle
  on the road, but the lens sometimes shows a violet glare, so violet is the riskiest color. An obstacle counts after 3 frames in a row, and is remembered
  until the car has passed it, because the camera cannot see what is beside the car.
- **What the car does** (`src/planning/`): `avoid` moves the path aside inside the lane,
  `slow_down` is for ramps, `stop` is for a road with no room on either side, `cruise` is the rest.
  In bends it leaves extra room for the front corner, which swings outward.
- The numbers to tune are in `configs/driver.yaml`, under `detection` and `avoidance`.

The simulated car drives through what it hits, and the collision is only counted.

Results: [benchmark/first.md](benchmark/first.md). They assume wheels that turn 27°, see below.
The real car does not use obstacle avoidance yet.

## Turning circle

On `pink_1`, the cheating driver stays in the 12 cm lane at 30% speed only with a full-lock
circle of 20 cm or less; at 21 cm it already leaves the lane. The circles we have, from another
team, are about 31 cm (left) and 26 cm (right). A driver that swings wider before each bend may
do somewhat better. Measure our own car first. If the circle really is that wide, it will need
to reverse in the U-turns, which the SRS currently leaves out of scope.

## Not included yet

The phone page for drawing obstacles, and the learned models. For the real car, see [real-car.md](real-car.md).
