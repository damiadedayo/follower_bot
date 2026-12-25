# follower_bot: CNN vs colour-threshold object following (ROS 2 + Gazebo)

A simulated differential-drive robot with a 160x120 camera keeps a red ball (r = 0.15 m) centred and about 0.75 m away. A hand-written HSV colour-threshold detector is the baseline. A small CNN trained only on simulator ground truth replaces the detector. Everything else, including the control law, is identical, so any difference comes from the detector.

**Headline result.** In closed loop, over 30 paired seeds, the CNN reproduces the HSV baseline: 30/30 successes each, +0.02 deg tracking error, and it stops 0.03 m closer. It does **not** beat HSV in this clean world, and I do not claim it does. It reaches the 0.85 m band 0.24 s later in 30/30 seeds; the cause is localised but unresolved (see Limitations).

![demo](docs/demo.gif) <!-- TODO: screen-record with the gz-gui alias -->

## Stack

WSL2 Ubuntu 22.04, ROS 2 Humble, Gazebo Fortress (`ign`, not `gz`), `ros_gz` bridge. Training on a Google Colab T4 (torch 2.14.1+cu130). Inference on laptop CPU (torch 2.14.1+cpu, numpy 1.21.5). No local GPU.

## Setup

```
sudo apt install -y ros-humble-ros-gz ros-humble-cv-bridge python3-opencv python3-pip
cd ~/ros2_ws/src && git clone <this repo> follower_bot
python3 -m pip install --user torch torchvision --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --user "numpy<2"
python3 -c "import numpy, torch, cv_bridge; print(numpy.__version__, torch.__version__)"   # 1.21.5 2.14.1+cpu
cd ~/ros2_ws && colcon build --packages-select follower_bot && source install/setup.bash
```

Gotchas that cost time:
- **NumPy 2 breaks Humble's cv_bridge.** Keep `numpy<2`.
- **`pip install --user torch` can pull `setuptools 78.x` into `~/.local` and break `colcon build`** (`canonicalize_version() got an unexpected keyword argument 'strip_trailing_zero'`). Fix: `python3 -m pip uninstall -y setuptools`, then check that `python3 -c "import setuptools; print(setuptools.__version__)"` prints `59.6.0`. It can return after a later `pip install --user`.
- **Render engine must be `ogre`, not `ogre2`**, in WSL2 (`--render-engine ogre` and `<render_engine>ogre</render_engine>` in the SDF).
- Gazebo's server can survive SIGTERM. `pkill -9 -f "ign gazebo"` clears it.
- Use PIDs, not `%1` job numbers, to stop nodes; two nodes on `/cmd_vel` silently contaminate runs.

## Run

```
ros2 launch follower_bot sim.launch.py gui:=false &
ros2 run follower_bot hsv_follower      # baseline
ros2 run follower_bot nn_follower       # CNN (loads models/model.pt)
```

## Method

**World.** 160x120 R8G8B8 camera at 15 Hz, 60 deg horizontal FOV (focal length 138.56 px), mounted 0.21 m ahead of the robot origin at ball-centre height. Ball r = 0.15 m.

**HSV baseline.** Threshold red, take centroid and area, then a P-controller: `angular = clamp(-1.2 * err)`, `linear = clamp(1.5e-4 * (2500 - area))`, rotate to search if the ball is lost. Target area 2500 px corresponds to about 0.75 m.

**CNN.** Input is 3x120x160 RGB plus two CoordConv channels. Four conv blocks (3x3, ReLU, maxpool; 16, 32, 64, 64 channels), `AdaptiveAvgPool2d((3,4))`, Linear 768 to 128 to 3. Output is `[visibility logit, bearing/30, distance/4]`. Loss is BCE on visibility plus MSE on bearing and distance, masked to visible frames. 159,619 parameters.

**Control-law parity.** The NN node converts its `(bearing, distance)` outputs into the `(cx, cy, area)` that `detect_red` returns, then runs a verbatim copy of the HSV control block. Converter check on ground-truth inputs (n = 1755 unclipped frames): centroid error median 0.14 px, p99 0.80 px; area ratio median 1.000.

**Data.** Dataset v1: 3000 static scenes (2977 usable), ball placed relative to the camera, 80% bearing U(-33, 33) deg and 20% at |bearing| 40-180 deg, distance U(0.4, 4.0) m. Split 2083 train / 447 val / 447 test. Ground-truth labels come from simulator poses.

**Process.** Specs with numeric pass thresholds were written first and frozen. Changes made after seeing data are flagged. Predictions were written before each run and graded afterwards.

## Results

### Phase 7: open-loop training (val, visible n = 375, 3 seeds)

| config | bearing MAE (deg) | distance MAE (m) |
|---|---|---|
| mean predictor (control) | 16.06 | 0.891 |
| HSV open-loop | 0.597 | 0.175 |
| **CNN, 3x4 pooling grid (final)** | **0.319 +- 0.047** | **0.0450 +- 0.0018** |
| CNN, 1x1 global pooling | 0.566 +- 0.030 | 0.0760 +- 0.0090 |
| CNN, 3x4 + horizontal flip | 0.282 +- 0.049 | 0.0492 +- 0.0016 |

Controls: shuffled-label training collapses to a near-constant predictor (bearing 14.8 deg, within 10% of the mean predictor), so there is no label leak. A 64-frame overfit test passed (bearing 0.47 deg, thin margin against the 0.5 deg limit). Visibility accuracy was 1.000 on val and test.

**Test split, evaluated once** (visible n = 347): bearing 0.304 +- 0.065 deg, distance 0.0466 +- 0.0020 m. HSV on the same split: 0.468 deg, 0.199 m. Final model is the seed with the lowest val loss.

HSV is slightly better than the CNN on clean central frames (bearing about 0.1 deg within +-10 deg) and much worse at |bearing| > 25 deg and at 3-4 m range, where HSV distance error is 0.31 m against 0.056 m for the CNN. The CNN's error is nearly flat across the range.

### Phase 8: closed loop (30 paired seeds, spec v2.0)

Start: ball at distance U(1, 3) m and bearing U(-25, 25) deg, same 30 seeds for both followers, 40 s of sim time. Success at T: distance 0.75 +- 0.10 m, |bearing error| <= 3 deg, ball not displaced. Results are from `results/phase8_eval2.csv`.

| metric | HSV | CNN | paired NN - HSV (bootstrap 95% CI) |
|---|---|---|---|
| success | 30/30 (Wilson [0.886, 1.000]) | 30/30 (Wilson [0.886, 1.000]) | no seed where only one succeeded |
| target loss | 0/30 | 0/30 | n/a |
| final distance (m) | 0.7484 +- 0.0002 | 0.7194 +- 0.0076 | -0.0289 [-0.0315, -0.0261], NN closer in 30/30 |
| tracking error (deg, t >= 5 s) | 0.205 +- 0.013 | 0.228 +- 0.050 | +0.0232 [+0.0082, +0.0375] |
| settle time (s) | median 4.9 | median 5.2 | +0.2427 [+0.2233, +0.2607], NN later in 30/30 |
| final bearing (deg) | -0.204 | -0.224 | -0.0206 [-0.0369, -0.0031] |

CNN inference time under sim load: p50 about 5-10 ms against a 66 ms frame period (inference only, not camera-to-command).

**Reading.** The CNN matches HSV on success. It stops 0.03 m closer, a tracking-error difference of 0.02 deg is 0.05 px (detectable, practically nothing), and its seed-to-seed spread is four times larger. Success is at the ceiling, so this clean world cannot separate the two. HSV is near-exact for a plain red ball in a deterministic world, and the closed-loop starts stay inside its best regime, so the CNN's open-loop advantages (edge bearings, long range) are never visited.

**Supported claim:** a CNN trained only on simulator ground truth reproduces the colour-threshold baseline in closed loop (30/30 paired seeds, same controller). **Not supported:** that the CNN is better.

### Where the 0.24 s settle delay forms

Time for the CNN to reach each distance, minus HSV, paired per seed (median):

| level | d <= 2.0 | 1.5 | 1.2 | 1.0 | 0.9 | 0.85 |
|---|---|---|---|---|---|---|
| NN - HSV (s) | +0.002 | +0.008 | +0.006 | +0.056 | +0.182 | +0.247 |

There is no startup delay (-0.001 s at the first 0.1 m) and no cruise-speed deficit. The gap forms in the last 0.35 m, where speed is 0.1-0.17 m/s. Ruled out by measurement: inference latency (6-10 ms; a latency would shift every level equally), static distance bias (val bias +0.006 m on-axis near 0.75 m), and a lower local gain (the CNN's distance slope near the target is 1.076 +- 0.023, steeper than truth, not shallower).

## Reproduce

```
OUT=eval2 tools/run_eval.sh hsv && simcheck
OUT=eval2 tools/run_eval.sh nn  && simcheck
python3 tools/analyze.py ~/runs/eval2.csv
python3 tools/phase_times.py ~/runs        # reads eval_steps_*; for eval2 rename the stem
```

Training: Colab cells in `notebooks/phase7_train.py` (TODO: save from the Colab runtime; they reset). Dataset v1 collection and audit scripts are under `tools/` (`collect.py`, `audit.py`, `make_manifest.py`, `run_collect.sh`).

## Limitations

- Fixed camera and ball height; clean, deterministic world with no sensor noise.
- Static-scene training data only; the closed-loop evaluation start distribution equals the training distribution.
- Success is at ceiling (30/30 each), so success cannot separate the followers.
- The CNN's distance reads about 0.03 m off at its stopping point. Val bias near 0.75 m is +0.006 m on-axis, with per-frame errors from -0.038 to +0.055 m, so this is consistent with one point on the error curve, not a systematic bias.
- **Unresolved:** the CNN reaches the 0.85 m band 0.24 s later in 30/30 seeds. Localised to the final 0.35 m of the approach; not explained by latency or static distance bias. A live speed-versus-distance comparison from the step files is the next check if this matters.
- Latency reported is inference only, not camera-to-command.
- One nominal condition. The Phase 7 test split was used once.
- HSV target-distance inconsistency unresolved: 0.737 (`score.py`) vs 0.752 (formula); evaluation uses 0.75 +- 0.10 m.
- Demo video and the 5-worst-episode videos are still to do.

## Next

Dataset v2 for robustness: lighting changes, a red-ish distractor, floor texture, a held-out condition split, brightness augmentation, then the same evaluation pipeline per condition. This is where HSV should fail and the CNN has a real chance to win. The HSV baseline may need a fair tuning pass under the new conditions.
