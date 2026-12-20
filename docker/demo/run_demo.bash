#!/usr/bin/env bash
# Headless demo of Psychic (ICRA 2026) on the bundled two-goal trial WE_Trial2.csv.
#  1. ROS: the authors' launch file psychic_example.launch (data repeater at 20 Hz +
#     psychic_infer_node) runs for DEMO_PASSES passes of trajectory 1 while
#     psychic_recorder.py records goal_detection/goal_discovery, predicted trajectories
#     and probability maps, and checks them ("[demo] ROS RESULT").
#  2. Offline: psychic_offline_eval.py runs the Psychic class on the three trajectories
#     of the file (jumps, goal switches, offline SINDy 1-step RSS) and compares with
#     Tables I and III of the paper ("[demo] OFFLINE").
# Environment: DEMO_PASSES [1], DEMO_ROS_TIMEOUT [240] s, DEMO_OUT [mktemp -d],
#              DEMO_SKIP_ROS [0], DEMO_SKIP_OFFLINE [0].
set -u
DEMO_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
WS="${CATKIN_WS:-/home/mambauser/catkin_ws}"
OUT="${DEMO_OUT:-$(mktemp -d)}"
mkdir -p "${OUT}"
export ROS_HOME="${OUT}/ros_home"
export ROS_LOG_DIR="${OUT}/ros_log"

# devel/setup.bash reads unset variables, so source it with nounset off
set +u
# shellcheck disable=SC1091
source "${WS}/devel/setup.bash"
set -u
echo "[demo] output folder: ${OUT}"
python -c "import numpy, sklearn, pysindy, sys; print('[demo] python', sys.version.split()[0], 'numpy', numpy.__version__, 'sklearn', sklearn.__version__, 'pysindy', pysindy.__version__)"

ros_rc=0
if [[ "${DEMO_SKIP_ROS:-0}" != "1" ]]; then
    roslaunch psychic_ros psychic_example.launch > "${OUT}/roslaunch.log" 2>&1 &
    LAUNCH_PID=$!
    for _ in $(seq 1 60); do
        rostopic list 2>/dev/null | grep -q /psychic_infer_node/goal_detection && break
        sleep 1
    done
    python "${DEMO_DIR}/psychic_recorder.py" "${OUT}"
    ros_rc=$?
    kill -INT "${LAUNCH_PID}" 2>/dev/null
    wait "${LAUNCH_PID}" 2>/dev/null
    echo "[demo] roslaunch log (errors/tracebacks):"
    grep -E -i "traceback|error|exception" "${OUT}/roslaunch.log" | sort | uniq -c | head -20
fi

off_rc=0
if [[ "${DEMO_SKIP_OFFLINE:-0}" != "1" ]]; then
    python "${DEMO_DIR}/psychic_offline_eval.py" "${WS}/src/psychic_ros" "${OUT}"
    off_rc=$?
fi

if [[ ${ros_rc} -eq 0 && ${off_rc} -eq 0 ]]; then
    echo "[demo] RESULT: PASS (ROS pipeline checks passed; offline evaluation finite; see the comparison table above)"
    exit 0
fi
echo "[demo] RESULT: FAIL (ros rc=${ros_rc}, offline rc=${off_rc})"
exit 1
