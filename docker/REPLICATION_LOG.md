---
venue: ICRA
year: 2026
repo: namwob44__Psychic
url: https://github.com/namwob44/Psychic
commit: 0470fe6
paper: Human Motion Intent Inferencing in Teleoperation Through a SINDy Paradigm
languages: Python
ros: ROS 1 Noetic (RoboStack, Python 3.11)
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/demo/run_demo.bash, docker/demo/psychic_recorder.py, docker/demo/psychic_offline_eval.py
base_image: mambaorg/micromamba:1.5.10-jammy
gpu_required: "no"
data: bundled (WE_Trial2.csv, one two-goal trial with 3 trajectories)
demo: "authors' psychic_example.launch replays bundled trajectory 1 at 20 Hz into psychic_infer_node, a recorder checks goals/maps/paths; offline script computes jumps, goal switches and SINDy 1-step RSS on the 3 bundled trajectories vs Tables I and III"
run_command: docker build -t osrr/namwob44__psychic:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/namwob44__psychic:demo
result: partial
result_detail: "ROS node runs headless on the bundled trial (839 poses, ~830 goal msgs, 103-114 non-empty 64k-voxel maps; final goal-det on a known goal in 4/5 runs, run 3 FAIL from a measurement-window error in my recorder); upstream NaN bug kills the predicted-trajectory timer in 2/5 runs; offline on 3 trajectories (gmean): jumps 31.3 vs 16.59, switches det 22.6 vs 28.84, disc 680 vs 474, NN 48.2 vs 11.81, 1-step RSS SINDy-det 0.57 vs 0.26 m^2 (trajectory 1 alone 0.28); 3/7 within 2x; SINDy 1-step equals a stay-in-place baseline (0.57 vs 0.56)"
fixes: RoboStack ROS Noetic on Python 3.11 (pysindy a064736 needs numpy>=2, scikit-learn 1.7.0 needs Python>=3.10, CMakeLists needs CMake>=4.1.2); numpy 2.2 pip-installed over RoboStack's 1.26; nounset off while sourcing devel/setup.bash; recorder window limited to the recorded pass (after run 1, again after run 3)
image_size: 2.65 GB
build_minutes: 4
work_minutes: 75
date: "2026-12-20"
---

## Summary

Psychic is a ROS 1 (rospy) package for teleoperation intent inference. Each Cartesian dimension of the hand trajectory is modelled as a jump-drift-diffusion process. It estimates Kramers-Moyal coefficients, flags jumps with an ECOD-style outlier test, and gates a detection goal (goal-det) and a discovery goal (goal-disc). PySINDy fits each KM term, and probabilistic reachability maps and MAP predicted trajectories are built on a voxel grid. I containerised it on RoboStack ROS Noetic (Python 3.11, CMake 4.1), because the README's pinned pysindy commit and scikit-learn 1.7.0 cannot run on Ubuntu's Noetic (Python 3.8). The authors' launch file runs headless on their bundled trial and publishes every output. An offline script runs the same `Psychic` class on all three trajectories of the bundled file and compares the results with Tables I and III.

The result is **partial**. Only one trial (3 trajectories) of the paper's 600 is public, and the repository has no evaluation scripts or NLL baseline, so I reconstructed the counting and RSS rules myself. 3 of 7 metrics land within a factor 2 of the paper's two-goal geometric means. The 1-step RSS geometric mean is 2.2x the paper's value, and SINDy's 1-step prediction is no better than a stay-in-place baseline. I also found an upstream bug: a division by zero in a NumPy scalar makes the reachability maps all-NaN, which kills the predicted-trajectory timer thread. This happened in 2 of 5 runs.

## Repository

- `psychic_ros/src/psychic/physical_sindy_intent_inference_ROS_class.py` (1510 lines): class `Psychic` (`find_goals`, `run_psychic_model_fit`, `run_psychic_reachability_set_det/disc`, `pdf_one_step_from_sindy`, `goal_posterior_from_sindy_grid`).
- `psychic_ros/src/psychic/read_traj_files.py`: CSV reader that splits a trial file into 3 trajectories at time gaps > 5 s.
- `psychic_ros/scripts/ros_node_mockup.py` (`psychic_infer_node`) and `data_repeater_node.py` (replays trajectory 1 of `WE_Trial2.csv` at 20 Hz in a loop); `launch/psychic_example.launch`.
- Bundled data: `test_subject_data/subject_data/WE_Trial2.csv`, 2540 rows read by numpy; `pandas.read_csv` takes row 1 as a header. Columns: goal xyz (0-2), hand xyz (12-14), time (last). The three trajectories have 877, 1393 and 270 samples (58.2, 97.0 and 16.4 s), at a 0.050 s median step, with 3, 4 and 4 known goals.
- No Dockerfile, no tests, no evaluation scripts. One commit (0470fe6).

## Steps

1. Read the README, the code and the paper (arXiv 2511.08377, text extracted with `pdftotext`). Paper targets (two-goal rows, geometric means over 240 trajectories):
   - Table I: jumps detected 16.59 [14.59, 18.88]; goal switches NN 11.81, goal-det 28.84, goal-disc 474.36.
   - Table III: offline 1-step user-trajectory RSS of 0.26 [0.21, 0.32] m^2 for each of SINDy-det, SINDy-disc and SINDy-NN; NLL-NN 2.51 m^2.
   The paper's other 597 trajectories come from three earlier studies and are not released ("We requested recorded operator motion", Fig. 6).
2. **Pass criterion, written before the first run:**
   - ROS check: the authors' launch runs one pass of trajectory 1 at 20 Hz. It must publish goal messages, the last goal_detection of the pass must sit on a known goal coordinate in x, y and z (within 1 mm), at least one probability map must be non-empty, the predicted det/disc paths must be finite and non-empty, and nothing may crash.
   - Paper comparison (decides success vs partial): the geometric mean over the 3 bundled trajectories of each metric above must be within a factor 2 of the paper's two-goal geometric mean.
3. Base image: the README needs `pysindy@a064736`, whose pyproject asks for numpy>=2 and so Python>=3.9, and `scikit-learn==1.7.0`, which needs Python>=3.10. `CMakeLists.txt` asks for `cmake_minimum_required(VERSION 4.1.2)`. Ubuntu `ros:noetic` has Python 3.8 and CMake 3.16, so I used RoboStack (`robostack-staging` + conda-forge) ROS Noetic with Python 3.11 and CMake 4.1 in `mambaorg/micromamba:1.5.10-jammy`. The `__pycache__/*.cpython-311.pyc` files in the repo suggest the authors also ran Python 3.11. RoboStack pins numpy 1.26, so pip installs numpy 2.2.6 over it. rospy and `sensor_msgs.point_cloud2` are pure Python and work with it.
4. Build: `catkin_make -j3 -DCMAKE_POLICY_VERSION_MINIMUM=3.5` worked on the first try. About 3 min; rebuilds take seconds.
5. Run 0: `devel/setup.sh: line 16: ZSH_VERSION: unbound variable`. Fixed by turning nounset off while sourcing.
6. Run 1: ROS RESULT FAIL, last goal_detection `[0, 0, 0]`. The repeater raises `reset_pose_vector` at the end of the pass, the node then calls `reset_pose_vectors()` (sets `g_det=[0,0,0]`), and my recorder stopped only after that. This was an error in my measurement window, not in the method. I changed the recorder to ignore the all-zero sentinel. The criterion is unchanged.
7. Runs 2 and 3: run 2 PASS. Run 3 FAIL, last goal_detection `[0.5, 0.0, 0.0]`: after the reset, `find_goals` fills `g_det` one dimension at a time while the 20 Hz publisher reads it, so a half-updated goal of the next pass got through. I changed the recorder again so it stores goal messages only while `reset_pose_vector` is below the number of passes. The criterion is unchanged; runs 1 and 3 stay FAIL in this log.
8. Runs 4 and 5: both PASS. But only 4 and 16 predicted-trajectory messages were published, against 210-217 in runs 1-3. The roslaunch log of both runs shows `ValueError: All-NaN slice encountered` in a timer thread, after `RuntimeWarning: divide by zero encountered in scalar divide` at `physical_sindy_intent_inference_ROS_class.py:1345` and `invalid value encountered in multiply` at line 1149.
   - Diagnosis, from the code and these warnings: `lam = np.maximum(0.0, float(model_jump.predict(...)))` (line 1339) is a NumPy scalar. When the SINDy jump model predicts <= 0, `1/(3*lam/25)` (line 1345) gives `inf` with a warning instead of the `ZeroDivisionError` that the `try/except` expects.
   - Effect: `w = exp(-inf) * inf` gives NaN densities (line 1149), so the whole map is NaN. `np.nanargmax` in `get_predicted_trajectory_from_maps` (line 240) then raises, and the rospy Timer thread for `publish_map_traj` dies for the rest of the run.
   - It depends on timing, because the model fits run asynchronously. My recorder change in step 7 only touches the goal topics, and the node logs the exception, so I do not think the change caused it. Not confirmed with an instrumented run.
9. The offline evaluation is deterministic: identical numbers in all 5 runs.

## Result

ROS part (authors' launch, one pass of trajectory 1, runs 1 to 5, console logs kept locally):

| run | ROS RESULT | hand msgs | goal-det msgs | non-empty maps (64000 voxels) | path msgs det/disc | last goal-det | timer crash |
|---|---|---|---|---|---|---|---|
| 1 | FAIL (recorder window, see step 6) | 839 | 834 | 104/104 | 210/210 | [0,0,0] (after reset) | no |
| 2 | PASS | 839 | 830 | 114/114 | 217/217 | [0.5, -0.156, 0.12] | no |
| 3 | FAIL (recorder window, see step 7) | 839 | 832 | 104/105 | 212/212 | [0.5, 0, 0] (half reset) | no |
| 4 | PASS | 840 | 821 | 106/111 | 4/4 | [0.5, -0.156, 0.12] | yes |
| 5 | PASS | 839 | 830 | 103/103 | 16/16 | [0.5, -0.39, 0.12] | yes |

Online prediction error from the published MAP trajectory, mean Euclidean distance to the replayed hand position (my own metric, informative only). Run 2, goal-det: 0.104 / 0.139 / 0.179 / 0.236 m at 0.1 / 0.5 / 1 / 2 s, against 0.019 / 0.074 / 0.107 / 0.140 m for staying in place. Psychic's predicted path is further from the truth than a stay-in-place guess at every horizon in every run.

Offline part (identical in all runs; excerpt from run 2):

```
[offline]   totals: {"jumps": 33, "sw_nn": 33, "sw_det": 15, "sw_disc": 963, "rss_det": 0.2848, "rss_disc": 0.2823, "rss_nn": 0.2847, "rss_stay": 0.2839}
[offline]   totals: {"jumps": 62, "sw_nn": 100, "sw_det": 45, "sw_disc": 1306, "rss_det": 1.5042, "rss_disc": 1.496, "rss_nn": 1.4951, "rss_stay": 1.4985}
[offline]   totals: {"jumps": 15, "sw_nn": 34, "sw_det": 17, "sw_disc": 250, "rss_det": 0.4364, "rss_disc": 0.4421, "rss_nn": 0.4107, "rss_stay": 0.4072}
[offline] metric            ours(gmean of 3)   paper(two-goal gmean)  within 2x
[offline] jumps detected            31.3087            16.5900       True
[offline] switches NN               48.2315            11.8100      False
[offline] switches goal-det         22.5554            28.8400       True
[offline] switches goal-disc       679.9910           474.3600       True
[offline] 1-step RSS SINDy-det       0.5718             0.2600      False
[offline] 1-step RSS SINDy-disc      0.5715             0.2600      False
[offline] 1-step RSS SINDy-NN        0.5592             0.2600      False
[offline] stay-in-place RSS baseline gmean: 0.5574 m^2
[demo] OFFLINE: finite=True, 3/7 metrics within 2x of the paper
[demo] RESULT: PASS (ROS pipeline checks passed; offline evaluation finite; see the comparison table above)
```

| metric (two-goal) | paper (Table) | ours: traj 1 / 2 / 3 | ours gmean | within 2x |
|---|---|---|---|---|
| jumps detected (sum over x, y, z) | 16.59 [14.59, 18.88] (I) | 33 / 62 / 15 | 31.3 | yes |
| goal switches NN | 11.81 [10.52, 13.25] (I) | 33 / 100 / 34 | 48.2 | no |
| goal switches goal-det | 28.84 [25.57, 32.53] (I) | 15 / 45 / 17 | 22.6 | yes |
| goal switches goal-disc | 474.36 [416.14, 540.72] (I) | 963 / 1306 / 250 | 680 | yes |
| offline 1-step RSS SINDy-det (m^2) | 0.26 [0.21, 0.32] (III) | 0.285 / 1.504 / 0.436 | 0.572 | no |
| offline 1-step RSS SINDy-disc (m^2) | 0.26 [0.21, 0.32] (III) | 0.282 / 1.496 / 0.442 | 0.572 | no |
| offline 1-step RSS SINDy-NN (m^2) | 0.26 [0.21, 0.32] (III) | 0.285 / 1.495 / 0.411 | 0.559 | no |
| stay-in-place baseline (m^2) | (none) | 0.284 / 1.499 / 0.407 | 0.557 | (none) |

Per-dimension jump counts are 11/11/11 (traj 1), 20/20/22 and 5/5/5. The SINDy drift fits are small and different in each dimension, e.g. traj 1 x: `0.137 x - 0.229 x^2` (det), `-0.135 (u-x) + 0.762 (u-x)^2` (disc).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/namwob44__Psychic.git
cd namwob44__Psychic
docker build --progress=plain -t osrr/namwob44__psychic:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_psychic osrr/namwob44__psychic:demo
# keep the JSON summaries and roslaunch log:
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e DEMO_OUT=/out -v <out>:/out osrr/namwob44__psychic:demo
```

One run takes about 3 minutes on 3 CPUs. The data is bundled in the repository.

## Limitations / notes

- **Data:** 1 of the paper's ~240 two-goal trials (3 trajectories). The single-goal data and the other studies are not public, so I compared only the two-goal rows. A per-trajectory value is not expected to fall inside the CI of a 240-trajectory geometric mean, so I used the factor-2 band instead.
- **Metric definitions are mine.** The repository has no evaluation code:
  - jumps = count of `S_jump == 1` from `Get_robust_outliers_v2`, summed over x, y, z;
  - switches = number of changes of the per-dimension goal series (`g_closest`, `g_mid`, nearest known coordinate), summed over dimensions;
  - 1-step RSS = MAP of `pdf_one_step_from_sindy` on a 0.5 mm grid (x_t ± 0.15 m), summed over steps and dimensions, after an offline fit on the whole trajectory with `find_goals` + `run_psychic_model_fit`.
  If the paper counted in 3D, per dimension or over different windows, the numbers would change. The traj-1 RSS (0.285 m^2) is close to 0.26 m^2, while the long traj 2 (97 s) pushes the geometric mean up.
- **SINDy vs a trivial baseline:** at 1-step (0.05 s) SINDy prediction equals a stay-in-place baseline within 1-2 %, because the fitted drift is about 0.01 m/s. The paper notes that MAP 1-step predictors are "nearly indistinguishable from user input". Online, the published MAP trajectory was worse than staying in place at 0.1-2 s horizons (my own metric).
- **Not replicated:** the NLL baseline (Tables II-III NLL rows), the online-mode statistics, the ANOVA, and the goal-trajectory RSS of Table II. None of these are in the repository.
- **Upstream bugs found** (not patched, offered for the upstream PR):
  1. `goal_posterior_from_sindy_grid`, line 1345: the division by zero on a NumPy scalar is not caught by the `try/except`, so a jump-rate prediction <= 0 makes the whole map NaN and kills the `publish_map_traj` timer thread via `nanargmax` (line 240). Seen in 2/5 runs. The intended fallback (`1/(3*smallest_normal/25)`) would also overflow to inf in float32, so a real fix needs a finite cap or skipping the jump terms.
  2. `g_det`/`g_disc` are updated one dimension at a time without a lock, while the 20 Hz goal publisher reads them, so half-updated goals can be published (seen at a pass reset in run 3).
  3. Stopping roslaunch with SIGINT prints `publish() to a closed topic` from a timer (harmless).
- My recorder's measurement window was corrected twice (after runs 1 and 3); the pass criterion itself never changed. All runs are reported.
- `--cpus=3` for every container; `catkin_make -j3`, `MAKEFLAGS=-j3`. CPU only; no GPU path is needed. pysindy reports version `2.0.0rc3` for commit a064736.
- Build logs, the console logs of runs 1-5 and the paper text were kept in a local working folder (not included).

## Reviewer note (2026-12-20)

Checked: runs 2, 4 and 5 print `[demo] RESULT: PASS`, runs 1 and 3 `FAIL` on `goal_det_on_known_goal`. `CMakeLists.txt:1` requires CMake 4.1.2, and `physical_sindy_intent_inference_ROS_class.py:1345` (`lam = 1/(3*lam/25)`) and `:240` (`np.nanargmax`) are as described.

The demo PASS lines came after two fixes to our own recorder (runs 1 and 3 kept as FAIL in the log). That PASS checks only that the ROS pipeline produces sensible output; it is not a paper criterion. The result stays `partial`: only 1 of the paper's 600 trials is public, the metrics are our own reconstruction (no evaluation scripts were released), only 3 of 7 compared values are within 2x of the paper, and SINDy's 1-step prediction is no better than a stay-in-place baseline on this trial. The NaN/inf path at line 1345 is read from the code and warnings, not confirmed with an instrumented run.

Also checked while preparing this branch: pysindy commit a064736 declares `numpy>=2.0` in its pyproject.toml (numpy 2 needs Python >= 3.9), and scikit-learn 1.7.0 declares `requires_python >=3.10`, so Ubuntu's `ros:noetic` (Python 3.8) cannot install the README's versions. The predicted-path message counts per run (det/disc) are 210, 217, 212, 4 and 16, as in the table. Both run 4 and run 5 show `ValueError: All-NaN slice encountered` in the captured console output; the two RuntimeWarnings (lines 1345 and 1149) appear in the captured excerpt of run 4 only, because the demo prints just a filtered summary of the roslaunch log. In `find_goals` (lines 289-290) `g_disc`/`g_det` are written one dimension at a time outside any lock, and `get_detection_goal`/`get_discovery_goal` (lines 182-186) return the same lists without a lock to the 0.05 s `publish_goals` timer (`ros_node_mockup.py` lines 48 and 77-84).
