#!/usr/bin/env python3
"""Offline evaluation of Psychic on the bundled two-goal trial (WE_Trial2.csv).

Uses the upstream Psychic class and GetTrajectoryData reader unchanged. For each of the
three trajectories in the file (split by the reader at gaps > 5 s):
  * KM coefficients, ECOD jump detection and goal gating on the whole trajectory
    (Psychic.find_goals, the code path the ROS node runs on every pose);
  * number of detected jumps (S_jump == 1), summed over x, y, z, and per dimension;
  * number of goal switches for nearest neighbour (NN), goal-det and goal-disc;
  * offline SINDy fit (Psychic.run_psychic_model_fit) and 1-step prediction of the user
    trajectory: MAP of pdf_one_step_from_sindy on a 0.5 mm grid around x_t, with the
    NN / goal-det / goal-disc goal as control input; RSS summed over steps and x, y, z
    (m^2), plus a stay-in-place baseline.
Paper numbers (two-goal rows): Table I jumps 16.59 [14.59, 18.88], goal switches NN 11.81,
goal-det 28.84, goal-disc 474.36; Table III offline 1-step RSS SINDy-det 0.26 [0.21, 0.32],
SINDy-disc 0.26, SINDy-NN 0.26, NLL-NN 2.51 m^2. The paper's values are geometric means
over 240 trajectories and the counting rules are not in the repository, so the comparison
below (within a factor of two of the paper's geometric mean) is indicative.

Usage: psychic_offline_eval.py <psychic_ros package dir> <output dir>
"""
import json
import os
import sys
import warnings

import numpy as np

PAPER = {"jumps": 16.59, "sw_nn": 11.81, "sw_det": 28.84, "sw_disc": 474.36,
         "rss_det": 0.26, "rss_disc": 0.26, "rss_nn": 0.26}
BOUNDS = {"x": [-0.1, 0.7], "y": [-0.7, 0.1], "z": [-0.1, 0.7]}


def changes(a):
    a = np.asarray(a, dtype=float)
    return int(np.sum(np.abs(np.diff(a)) > 1e-9))


def evaluate_segment(Psychic, seg):
    goals = seg[np.sort(np.unique(seg[:, :3], axis=0, return_index=True)[1]), :3]
    X = seg[:, 3:6].astype(float)
    t_abs = seg[:, 6].astype(float)
    P = Psychic("map", 0.02, 2, 4, BOUNDS)
    try:
        P.Xt_rows = X.tolist()
        P.t_vector = t_abs.tolist()
        for row in goals:
            key = tuple(np.round(row, 3))
            if key not in P.known_goal_set:
                P.known_goal_set.add(key)
                P.known_goals.append(key)
        P.find_goals()
        P.run_psychic_model_fit()

        t = t_abs - t_abs.min()
        res = {"n_samples": int(len(X)), "duration_s": float(t[-1]),
               "known_goals": goals.tolist(), "per_dim": []}
        tot = {"jumps": 0, "sw_nn": 0, "sw_det": 0, "sw_disc": 0,
               "rss_det": 0.0, "rss_disc": 0.0, "rss_nn": 0.0, "rss_stay": 0.0}
        for d in range(3):
            Xt = X[:, d]
            st = P.dim_state[d]
            ms = P.model_state[d]
            dim_goals = st.dim_goals
            # same calls as Psychic.find_goals, kept to read S_jump
            dX, D1, _, _, _, _, _, lambda_jump, _, lam_mu = P.get_KM_coefficients(Xt, t)
            _, _, S_jump, _, _, _, _ = P.get_dispersion_and_movement_of_trajectory(
                dX, D1, Xt, dim_goals, lam_mu, lambda_jump)
            nn = dim_goals[np.argmin(np.abs(Xt[:-1, None] - dim_goals[None, :]), axis=1)]
            n_j = int(np.sum(S_jump >= 1))
            sw = {"nn": changes(nn), "det": changes(st.g_closest), "disc": changes(st.g_mid)}

            # offline 1-step prediction of the user trajectory
            rss = {"det": 0.0, "disc": 0.0, "nn": 0.0}
            dts = np.diff(t)
            grid_off = np.arange(-0.15, 0.15 + 1e-9, 0.0005)
            n_pred = len(Xt) - 1
            for i in range(n_pred):
                if dts[i] <= 0:
                    continue
                x0 = np.array([[Xt[i]]])
                grid = Xt[i] + grid_off
                for key, u, model in (("det", st.g_closest[i], ms.drift_model_det),
                                      ("disc", st.g_mid[i], ms.drift_model_disc),
                                      ("nn", nn[i], ms.drift_model_det)):
                    pref = "det" if key in ("det", "nn") else "disc"
                    dens = P.pdf_one_step_from_sindy(
                        x0, grid, float(dts[i]), model_drift=model,
                        model_diff=getattr(ms, "diff_model_" + pref),
                        model_jump=getattr(ms, "jump_model_" + pref),
                        u_candidate=u,
                        model_jump_var=getattr(ms, "jump_diff_model_" + pref),
                        diffusion_is_variance_rate=True, min_var=3e-6)
                    pred = grid[int(np.nanargmax(np.ravel(dens)))]
                    rss[key] += (pred - Xt[i + 1]) ** 2
            rss_stay = float(np.sum(np.diff(Xt) ** 2))
            res["per_dim"].append({
                "dim": "xyz"[d], "goal_coords": dim_goals.tolist(), "jumps": n_j,
                "switches": sw, "rss_m2": rss, "rss_stay_m2": rss_stay,
                "drift_det": str(ms.drift_model_det.equations()),
                "drift_disc": str(ms.drift_model_disc.equations()),
            })
            tot["jumps"] += n_j
            tot["sw_nn"] += sw["nn"]
            tot["sw_det"] += sw["det"]
            tot["sw_disc"] += sw["disc"]
            for k in rss:
                tot["rss_" + k] += float(rss[k])
            tot["rss_stay"] += rss_stay
        res["totals"] = tot
        return res
    finally:
        P.pool.shutdown(wait=True)


def main():
    pkg_dir, out_dir = sys.argv[1], sys.argv[2]
    sys.path.insert(0, os.path.join(pkg_dir, "src"))
    warnings.filterwarnings("ignore")
    from psychic.physical_sindy_intent_inference_ROS_class import Psychic
    from psychic.read_traj_files import GetTrajectoryData

    reader = GetTrajectoryData(base_path=os.path.join(pkg_dir, "src/psychic/test_subject_data/"),
                               threshold=5)
    reader.process_folders()
    segs = reader.results["subject_data"]["WE_Trial2.csv"]

    results = []
    for k, seg in enumerate(segs):
        r = evaluate_segment(Psychic, seg)
        r["segment"] = k + 1
        results.append(r)
        tt = r["totals"]
        print("[offline] traj %d: %d samples, %.1f s, %d known goals" %
              (k + 1, r["n_samples"], r["duration_s"], len(r["known_goals"])))
        for pd in r["per_dim"]:
            print("[offline]   %s: jumps %d, switches %s, 1-step RSS %s, stay %.4f" %
                  (pd["dim"], pd["jumps"], pd["switches"],
                   {a: round(b, 4) for a, b in pd["rss_m2"].items()}, pd["rss_stay_m2"]))
            print("[offline]     drift det: %s | disc: %s" % (pd["drift_det"], pd["drift_disc"]))
        print("[offline]   totals: " + json.dumps({a: round(b, 4) for a, b in tt.items()}))

    def gmean(key):
        v = np.array([r["totals"][key] for r in results], dtype=float)
        return float(np.exp(np.mean(np.log(np.maximum(v, 1e-12)))))

    print("[offline] metric            ours(gmean of 3)   paper(two-goal gmean)  within 2x")
    compare = {}
    for key, label in (("jumps", "jumps detected"), ("sw_nn", "switches NN"),
                       ("sw_det", "switches goal-det"), ("sw_disc", "switches goal-disc"),
                       ("rss_det", "1-step RSS SINDy-det"), ("rss_disc", "1-step RSS SINDy-disc"),
                       ("rss_nn", "1-step RSS SINDy-NN")):
        ours = gmean(key)
        ok = PAPER[key] / 2 <= ours <= PAPER[key] * 2
        compare[key] = {"ours": ours, "paper": PAPER[key], "within_2x": ok}
        print("[offline] %-22s %10.4f %18.4f %10s" % (label, ours, PAPER[key], ok))
    print("[offline] stay-in-place RSS baseline gmean: %.4f m^2" % gmean("rss_stay"))
    finite = all(np.isfinite(r["totals"][k]) for r in results for k in r["totals"])
    with open(os.path.join(out_dir, "offline_summary.json"), "w") as f:
        json.dump({"segments": results, "compare": compare}, f, indent=1)
    n_ok = sum(c["within_2x"] for c in compare.values())
    print("[demo] OFFLINE: finite=%s, %d/%d metrics within 2x of the paper" %
          (finite, n_ok, len(compare)))
    sys.exit(0 if finite else 1)


if __name__ == "__main__":
    main()
