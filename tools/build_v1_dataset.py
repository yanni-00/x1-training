"""Build the V1 dataset: V0 + mirrored clips, with steady-state label overrides.

For start clips (``起步``) static/accelerating frames get the steady body-frame
velocity reached in ``[t+25, t+75]``; for stop clips (``停步``) frames whose
speed reaches rest within the next 25 frames get a zero command. Everything
else keeps the standard centered 25-frame mean label.

Writes ``datasets/f1_slow_walk_v1_mirror/packed`` (56 clips / 10108 frames) and
``velocity_label_override.npy`` + ``velocity_label_mask.npy`` sidecars.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from mirror_packed import mirror_index, mirror_root
from analyze_velocity_labels import quat_apply_inverse

CLIP_KEYS = ("joint_pos.npy", "joint_vel.npy", "root_pos_w.npy", "root_quat_w.npy",
             "root_lin_vel_w.npy", "root_ang_vel_w.npy")


def steady_speed(lv, ends, t0, t1, t2):
    """Mean body yaw speed between t1..t2, expressed in the frame at t0."""
    lo, hi = min(t1, len(lv) - 1), min(max(t2, t1 + 1), len(lv))
    seg = lv[lo:hi]
    return seg.mean(0)


def body_speed(q, lv, av, t0, t1, t2):
    v = steady_speed(lv, None, t0, t1, t2)
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v0", type=Path, default=Path("datasets/f1_slow_walk_v1/packed"))
    ap.add_argument("--csv", type=Path,
                    default=Path("../../../../oma-runs/f1-29dof-supermimic/reference_audit/train.csv"))
    ap.add_argument("--out", type=Path, default=Path("datasets/f1_slow_walk_v1_mirror/packed"))
    args = ap.parse_args()

    names = json.loads((args.v0 / "joint_names.json").read_text(encoding="utf-8"))
    mnames = json.loads((args.v0 / "motion_names.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(args.csv.open(encoding="utf-8-sig")))
    assert len(rows) == len(mnames), (len(rows), len(mnames))
    perm, sign = mirror_index(names)

    data = {k: np.load(args.v0 / k) for k in CLIP_KEYS}
    ends = np.load(args.v0 / "motion_ends.npy")
    starts = np.r_[0, ends[:-1]]
    lv, q = data["root_lin_vel_w.npy"], data["root_quat_w.npy"]

    speed = np.linalg.norm(lv[:, :2], axis=1)
    override = np.zeros((len(lv), 3), np.float32)
    mask = np.zeros(len(lv), np.uint8)

    def centered(fwd: bool) -> np.ndarray:
        from analyze_velocity_labels import window_mean
        vb = quat_apply_inverse(q, window_mean(lv, ends, 25, fwd).astype(np.float64))
        av = data["root_ang_vel_w.npy"]
        wb = quat_apply_inverse(q, window_mean(av, ends, 25, fwd).astype(np.float64))
        return np.stack([vb[:, 0], vb[:, 1], wb[:, 2]], 1)

    base = centered(False)
    for ci, (s, e, r) in enumerate(zip(starts, ends, rows)):
        group = r["group"]
        if "起步" in group:
            for t in range(s, e):
                if speed[t] < 0.05 and t + 25 < e:
                    v = lv[min(t + 25, e - 1):min(t + 75, e)].mean(0)
                    vb = quat_apply_inverse(q[t:t + 1], v[None].astype(np.float64))[0]
                    override[t] = [vb[0], vb[1], 0.0]
                    mask[t] = 1
        elif "停步" in group:
            for t in range(s, e):
                fut = speed[t:min(t + 25, e)]
                if len(fut) and fut.min() < 0.05:
                    override[t] = 0.0
                    mask[t] = 1

    # apply overrides to V0 base labels for reporting and to mirror half
    vb0 = base.copy()
    vb0[mask == 1] = override[mask == 1]

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    p2, q2, v2, a2 = mirror_root(data["root_pos_w.npy"], q, lv, data["root_ang_vel_w.npy"])
    mirrored = {
        "joint_pos.npy": data["joint_pos.npy"][:, perm] * sign,
        "joint_vel.npy": data["joint_vel.npy"][:, perm] * sign,
        "root_pos_w.npy": p2,
        "root_quat_w.npy": q2,
        "root_lin_vel_w.npy": v2,
        "root_ang_vel_w.npy": a2,
    }
    for k in CLIP_KEYS:
        np.save(out / k, np.concatenate([data[k], mirrored[k]]).astype(np.float32))
    dur = ends - starts
    np.save(out / "motion_ends.npy", np.concatenate([ends, ends + ends[-1]]))
    (out / "joint_names.json").write_text(json.dumps(names, indent=1), encoding="utf-8")
    # Disambiguate the five same-id W073 clips by role (motion_names.json stores
    # bare ids, so upstream consumers would otherwise collapse them).
    roles = {20: "W073_stand", 21: "W073_start", 22: "W073_stop1",
             23: "W073_stop2", 25: "W073_turnR"}
    unique = [roles.get(i, n) for i, n in enumerate(mnames)]
    (out / "motion_names.json").write_text(
        json.dumps(unique + [f"{m}_mirror" for m in unique], indent=1), encoding="utf-8")

    # overrides for the concatenated set: V0 override + mirrored override
    ov = np.concatenate([override, override])  # mirror preserves yaw speed, wz sign flips below
    ov[len(override):, 1] *= -1
    ov[len(override):, 2] *= -1
    mk = np.concatenate([mask, mask])
    np.save(out / "velocity_label_override.npy", ov.astype(np.float32))
    np.save(out / "velocity_label_mask.npy", mk.astype(np.uint8))
    print(f"[v1] wrote {out}: frames={len(ov)} clips={2*len(mnames)} "
          f"override_frames={int(mk.sum())}")


if __name__ == "__main__":
    main()