#!/usr/bin/env python3
"""Records the outputs of the upstream psychic_infer_node while psychic_data_repeater_node
replays the bundled trial, then checks them.

Stops when the repeater has finished DEMO_PASSES passes (it raises the
/psychic_infer_node/reset_pose_vector parameter at the end of each pass) or after
DEMO_ROS_TIMEOUT seconds. Writes ros_summary.json to the output folder given as argv[1]
and prints "[demo] ROS RESULT: PASS|FAIL".

PASS (fixed before the first run) needs all of:
  * the inference node published goal_detection and goal_discovery messages;
  * the last goal_detection of the pass lies, in every dimension, on a known goal
    coordinate (1 mm);
  * at least one non-empty probability_maps point cloud and non-empty, finite
    predicted_trajectory_det / predicted_trajectory_disc paths were published.
The online prediction errors printed afterwards are informative only (own metric).
"""
import json
import os
import sys

import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32MultiArray


class Recorder(object):
    def __init__(self, passes, timeout):
        self.passes = passes
        self.timeout = timeout
        self.hand = []          # (stamp, x, y, z)
        self.goal_det = []      # (stamp, x, y, z)
        self.goal_disc = []
        self.paths = {"det": [], "disc": []}   # (stamp, array (n, 4): x, y, z, dt)
        self.maps = []          # (stamp, n_points)
        self.known_goals = None
        rospy.Subscriber("hand_features", PoseStamped, self.hand_cb, queue_size=100)
        rospy.Subscriber("seen_goals", Float32MultiArray, self.goals_cb, queue_size=10)
        rospy.Subscriber("/psychic_infer_node/goal_detection", PoseStamped,
                         lambda m: self.goal_cb(m, self.goal_det), queue_size=100)
        rospy.Subscriber("/psychic_infer_node/goal_discovery", PoseStamped,
                         lambda m: self.goal_cb(m, self.goal_disc), queue_size=100)
        rospy.Subscriber("/psychic_infer_node/predicted_trajectory_det", Path,
                         lambda m: self.path_cb(m, "det"), queue_size=100)
        rospy.Subscriber("/psychic_infer_node/predicted_trajectory_disc", Path,
                         lambda m: self.path_cb(m, "disc"), queue_size=100)
        rospy.Subscriber("/psychic_infer_node/probability_maps", PointCloud2, self.map_cb,
                         queue_size=10)

    @staticmethod
    def pose(msg):
        p = msg.pose.position
        return (msg.header.stamp.to_sec(), p.x, p.y, p.z)

    def goal_cb(self, msg, store):
        # keep only goals published during the recorded passes: the repeater raises
        # reset_pose_vector before the inference node resets, so this cut is on the safe side
        if rospy.get_param("/psychic_infer_node/reset_pose_vector", 0) < self.passes:
            store.append(self.pose(msg))

    def hand_cb(self, msg):
        self.hand.append(self.pose(msg))

    def goals_cb(self, msg):
        arr = np.asarray(msg.data, dtype=np.float64)
        self.known_goals = arr.reshape(msg.layout.dim[0].size, msg.layout.dim[1].size)

    def path_cb(self, msg, key):
        t0 = msg.header.stamp.to_sec()
        arr = np.array([[ps.pose.position.x, ps.pose.position.y, ps.pose.position.z,
                         ps.header.stamp.to_sec() - t0] for ps in msg.poses])
        self.paths[key].append((t0, arr))

    def map_cb(self, msg):
        n = sum(1 for _ in pc2.read_points(msg, field_names=("x",), skip_nans=True))
        self.maps.append((msg.header.stamp.to_sec(), n))

    def wait(self):
        start = rospy.get_time()
        rate = rospy.Rate(2)
        while not rospy.is_shutdown():
            done = rospy.get_param("/psychic_infer_node/reset_pose_vector", 0) >= self.passes
            if done or rospy.get_time() - start > self.timeout:
                return done
            rate.sleep()
        return False


def horizon_errors(hand, paths, horizon):
    """Mean Euclidean error of the path pose nearest to `horizon` s ahead against the
    replayed hand position at that time, and the same for a stay-in-place prediction."""
    if len(hand) < 2 or not paths:
        return None
    h = np.asarray(hand)
    order = np.argsort(h[:, 0])
    h = h[order]
    err, err0 = [], []
    for t0, arr in paths:
        if arr.size == 0:
            continue
        k = int(np.argmin(np.abs(arr[:, 3] - horizon)))
        target_t = t0 + arr[k, 3]
        if target_t > h[-1, 0] or t0 < h[0, 0]:
            continue
        truth = np.array([np.interp(target_t, h[:, 0], h[:, j]) for j in (1, 2, 3)])
        now = np.array([np.interp(t0, h[:, 0], h[:, j]) for j in (1, 2, 3)])
        err.append(np.linalg.norm(arr[k, :3] - truth))
        err0.append(np.linalg.norm(now - truth))
    if not err:
        return None
    return {"horizon_s": horizon, "n": len(err), "psychic_mean_m": float(np.mean(err)),
            "stay_in_place_mean_m": float(np.mean(err0))}


def main():
    out_dir = sys.argv[1]
    passes = int(os.environ.get("DEMO_PASSES", "1"))
    timeout = float(os.environ.get("DEMO_ROS_TIMEOUT", "240"))
    rospy.init_node("psychic_demo_recorder")
    rec = Recorder(passes, timeout)
    finished = rec.wait()

    paths_ok = {}
    for key in ("det", "disc"):
        good = [a for _, a in rec.paths[key] if a.size and np.all(np.isfinite(a))]
        paths_ok[key] = len(good)
    nonempty_maps = sum(1 for _, n in rec.maps if n > 0)

    # Goal messages are only stored while the pass runs (goal_cb). g_det starts as the
    # sentinel [0, 0, 0] until find_goals has run, so those first messages are skipped.
    goal_on_known = False
    last_det = None
    frac_on_known = None
    if rec.goal_det and rec.known_goals is not None:
        det = np.asarray(rec.goal_det)[:, 1:]
        in_pass = det[np.any(det != 0.0, axis=1)]
        on_known = np.array([all(np.min(np.abs(rec.known_goals[:, j] - row[j])) < 1e-3
                                 for j in range(3)) for row in in_pass], dtype=bool)
        if len(in_pass):
            last_det = in_pass[-1]
            goal_on_known = bool(on_known[-1])
            frac_on_known = float(np.mean(on_known))

    def switches(series):
        if len(series) < 2:
            return 0
        a = np.asarray(series)[:, 1:]
        return int(np.sum(np.any(np.abs(np.diff(a, axis=0)) > 1e-6, axis=1)))

    summary = {
        "passes_finished": finished,
        "hand_msgs": len(rec.hand),
        "goal_det_msgs": len(rec.goal_det),
        "goal_disc_msgs": len(rec.goal_disc),
        "goal_det_changes": switches(rec.goal_det),
        "goal_disc_changes": switches(rec.goal_disc),
        "last_goal_det": None if last_det is None else last_det.tolist(),
        "goal_det_msgs_on_known_goal_fraction": frac_on_known,
        "last_goal_disc": list(rec.goal_disc[-1][1:]) if rec.goal_disc else None,
        "known_goals": None if rec.known_goals is None else rec.known_goals.tolist(),
        "prob_map_msgs": len(rec.maps),
        "prob_map_nonempty": nonempty_maps,
        "prob_map_points_median": float(np.median([n for _, n in rec.maps])) if rec.maps else 0,
        "path_msgs_det": len(rec.paths["det"]),
        "path_msgs_disc": len(rec.paths["disc"]),
        "path_finite_nonempty": paths_ok,
        "online_errors_det": [horizon_errors(rec.hand, rec.paths["det"], hz) for hz in (0.1, 0.5, 1.0, 2.0)],
        "online_errors_disc": [horizon_errors(rec.hand, rec.paths["disc"], hz) for hz in (0.1, 0.5, 1.0, 2.0)],
    }
    checks = {
        "goal_msgs": len(rec.goal_det) > 0 and len(rec.goal_disc) > 0,
        "goal_det_on_known_goal": goal_on_known,
        "prob_maps_nonempty": nonempty_maps > 0,
        "paths_finite": paths_ok["det"] > 0 and paths_ok["disc"] > 0,
    }
    summary["checks"] = checks
    with open(os.path.join(out_dir, "ros_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    ok = all(checks.values())
    print("[demo] ROS RESULT: %s (checks %s)" % ("PASS" if ok else "FAIL", checks))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
