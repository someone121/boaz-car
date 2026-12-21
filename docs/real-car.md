# Driving the real car

Do the [setup](simulator.md) first, while you still have internet. Then join the car's Wi-Fi.
Commands start with `.venv\Scripts\python`. Add `--fake` to any of them to practice without a car.

Charge the car first. If it drops off Wi-Fi, Windows quietly returns to another known network
(such as the university's), so look at the Wi-Fi icon before every run.

## First time, in this order

1. **Wheels in the air:** `-m tools.car check`. It saves one camera picture, turns the wheels,
   spins the motor gently and asks what you saw. For each "n" it says which value to change in
   `configs/real.yaml`. The last step goes silent on purpose, to see if the car stops by itself.
   If the motor did not move, `-m tools.car motor` raises the power step by step.
2. **On the floor, about half a meter free ahead:** `-m tools.car latency`. Five short pushes,
   then it prints the value for `command_latency_s` in `configs/sim.yaml`.
3. **Turning circle:** `-m tools.car drive`. Press A until the wheel is 0, then W until it moves.
   Measure the circle made by the middle of the rear axle. Repeat with D until the wheel is 100.
4. **By camera:** `-m tools.car drive --camera --speed 20`. Check that the yellow line sits on the
   dashes, then press G.

Turning circle to steering angle: `angle = atan(2 * 4.0 / diameter_cm)`, in degrees. Put it in
`max_steer_left_deg` and `max_steer_right_deg` in `configs/sim.yaml`. 20 cm is about 22 degrees.

## Keys

SPACE stop, Q or Esc quit, G go (with `--camera`). By hand: A/D steer, C center, W/S
faster/slower. The video window must be in front and the keyboard in English, or the keys,
SPACE included, do nothing. By hand, the car keeps its last speed until you change it.

## What stops the car

- SPACE, Q, closing the window, or a crash of the program.
- No new picture for 0.3 s. With `--camera` it then waits for G.
- The driving loop hangs: the stop goes out within about 0.2 s.
- If Wi-Fi drops, our "stop" cannot arrive. Only the car itself can stop then, which is what the
  last step of `check` tests.

Speed never goes above `max_speed_pct` in `configs/real.yaml`.

## What is saved

Each `drive` makes a folder `runs/<time>/`: `raw.mp4`, `overlay.mp4`, `commands.csv`
(`time,frame,wheel,speed`), `telemetry.csv` and copies of the settings. `mode` in the telemetry is
`chain` (dashes), `wall` (half a lane from a solid line), `memory`, `stop` or `manual`.
