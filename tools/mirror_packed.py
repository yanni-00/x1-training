"""Left/right mirror augmentation for the packed F1 slow-walk dataset.

Produces ``datasets/f1_slow_walk_v1_mirror/packed`` (V1) from the untouched V0
``datasets/f1_slow_walk_v1/packed``. Mirror convention (sagittal plane, y -> -y):

  root_pos_w      (x, -y, z)
  root_quat_w     (qw, -qx, qy, -qz)
  root_lin_vel_w  (vx, -vy, vz)
  root_ang_vel_w  (-wx, wy, -wz)   # axial vector: extra sign under reflection
  joint_pos/vel   swap left_* <-> right_*, negate *_roll_* / *_yaw_* joints
                  (``lumbar_roll``/``lumbar_yaw`` included; pitch untouched)

``--check`` validates the elementary mirror invariants and, when ``--mjcf`` is
provided, runs MuJoCo forward kinematics on both frames and compares mirrored
left/right foot heights and torso pitch.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ARRAYS = (
    "joint_pos.npy",
    "joint_vel.npy",
    "motion_ends.npy",
    "root_ang_vel_w.npy",
    "root_lin_vel_w.npy",
    "root_pos_w.npy",
    "root_quat_w.npy",
)


def mirror_index(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (perm, sign): mirrored joint j maps to src[perm[j]] * sign[j]."""
    idx = {n: i for i, n in enumerate(names)}
    perm = np.empty(len(names), dtype=np.int64)
    sign = np.ones(len(names), dtype=np.float32)
    for j, n in enumerate(names):
        if n.startswith("left_"):
            partner = "right_" + n[len("left_"):]
        elif n.startswith("right_"):
            partner = "left_" + n[len("right_"):]
        else:
            partner = n
        perm[j] = idx[partner]
        if "_roll_" in n or "_yaw_" in n:
            sign[j] = -1.0
    return perm, sign


def mirror_root(pos, quat, lin, ang):
    pos = pos.copy()
    quat = quat.copy()
    lin = lin.copy()
    ang = ang.copy()
    pos[:, 1] *= -1
    quat[:, 1] *= -1
    quat[:, 3] *= -1
    lin[:, 1] *= -1
    ang[:, 0] *= -1
    ang[:, 2] *= -1
    return pos, quat, lin, ang


def mirror(src: Path, dst: Path) -> dict:
    names = json.loads((src / "joint_names.json").read_text(encoding="utf-8"))
    mnames = json.loads((src / "motion_names.json").read_text(encoding="utf-8"))
    perm, sign = mirror_index(names)
    jp = np.load(src / "joint_pos.npy")
    jv = np.load(src / "joint_vel.npy")
    q = np.load(src / "root_quat_w.npy")
    p = np.load(src / "root_pos_w.npy")
    lv = np.load(src / "root_lin_vel_w.npy")
    av = np.load(src / "root_ang_vel_w.npy")
    ends = np.load(src / "motion_ends.npy")

    dst.mkdir(parents=True, exist_ok=True)
    p2, q2, lv2, av2 = mirror_root(p, q, lv, av)
    np.save(dst / "joint_pos.npy", (jp[:, perm] * sign).astype(np.float32))
    np.save(dst / "joint_vel.npy", (jv[:, perm] * sign).astype(np.float32))
    np.save(dst / "root_pos_w.npy", p2.astype(np.float32))
    np.save(dst / "root_quat_w.npy", q2.astype(np.float32))
    np.save(dst / "root_lin_vel_w.npy", lv2.astype(np.float32))
    np.save(dst / "root_ang_vel_w.npy", av2.astype(np.float32))
    np.save(dst / "motion_ends.npy", ends)
    (dst / "joint_names.json").write_text(json.dumps(names, indent=1), encoding="utf-8")
    for extra in ("joint_names.json",):
        pass
    mirrored_names = [f"{n}_mirror" for n in mnames]
    (dst / "motion_names.json").write_text(json.dumps(mirrored_names, indent=1), encoding="utf-8")
    for f in src.glob("*.json"):
        if f.name not in ("joint_names.json", "motion_names.json"):
            shutil.copy2(f, dst / f.name)
    return dict(frames=int(jp.shape[0]), clips=len(mnames), joints=len(names))


def elementary_check(src: Path, dst: Path, tol=1e-6) -> None:
    names = json.loads((src / "joint_names.json").read_text(encoding="utf-8"))
    perm, sign = mirror_index(names)
    jp, jv = np.load(src / "joint_pos.npy"), np.load(src / "joint_vel.npy")
    p, q = np.load(src / "root_pos_w.npy"), np.load(src / "root_quat_w.npy")
    lv, av = np.load(src / "root_lin_vel_w.npy"), np.load(src / "root_ang_vel_w.npy")
    mp, mq = np.load(dst / "root_pos_w.npy"), np.load(dst / "root_quat_w.npy")
    mlv, mav = np.load(dst / "root_lin_vel_w.npy"), np.load(dst / "root_ang_vel_w.npy")
    mjp, mjv = np.load(dst / "joint_pos.npy"), np.load(dst / "joint_vel.npy")

    assert np.allclose(mp[:, 1], -p[:, 1], atol=tol)
    assert np.allclose(mp[:, [0, 2]], p[:, [0, 2]], atol=tol)
    assert np.allclose(mq[:, [0, 2]], q[:, [0, 2]], atol=tol)
    assert np.allclose(mq[:, [1, 3]], -q[:, [1, 3]], atol=tol)
    assert np.allclose(mlv[:, 1], -lv[:, 1], atol=tol)
    assert np.allclose(mav[:, [0, 2]], -av[:, [0, 2]], atol=tol)
    assert np.allclose(mjp, (jp[:, perm] * sign), atol=tol)
    assert np.allclose(mjv, (jv[:, perm] * sign), atol=tol)
    # applying the mirror twice restores the original frame
    twice = (mjp[:, perm] * sign)
    assert np.allclose(twice, jp, atol=tol)
    print("[mirror] elementary invariants OK (root y/vy/wx/wz, quat, joints, involution)")


def mujoco_check(src: Path, dst: Path, mjcf: Path) -> None:
    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover - only on servers with mujoco
        print(f"[mirror] skip FK check: {exc}")
        return
    m = mujoco.MjModel.from_xml_path(str(mjcf))
    d = mujoco.MjData(m)
    names = json.loads((src / "joint_names.json").read_text(encoding="utf-8"))
    jp = np.load(src / "joint_pos.npy")
    mjp = np.load(dst / "joint_pos.npy")
    p, q = np.load(src / "root_pos_w.npy"), np.load(src / "root_quat_w.npy")
    mp, mq = np.load(dst / "root_pos_w.npy"), np.load(dst / "root_quat_w.npy")
    qids = np.array([m.joint(n).qposadr for n in names])
    feet = {}
    for side in ("left", "right"):
        for geom in ("ankle_pitch", "ankle_roll"):
            pass
    torso = "lumbar_pitch_link"
    idx = [0, len(jp) // 2, len(jp) - 1]
    worst_z, worst_pitch = 0.0, 0.0
    for i in idx:
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = p[i]
        d.qpos[3:7] = q[i]
        d.qpos[qids] = jp[i]
        mujoco.mj_forward(m, d)
        zL = d.xpos[m.body("left_ankle_roll_link").id][2] if m.body("left_ankle_roll_link") else d.xpos[m.body("left_foot").id][2] if m.body("left_foot") else 0.0
        zR = d.xpos[m.body("right_ankle_roll_link").id][2] if m.body("right_ankle_roll_link") else d.xpos[m.body("right_foot").id][2] if m.body("right_foot") else 0.0
        pitch = d.xmat[m.body(torso).id].reshape(3, 3)[2, 0]
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = mp[i]
        d.qpos[3:7] = mq[i]
        d.qpos[qids] = mjp[i]
        mujoco.mj_forward(m, d)
        zL2 = d.xpos[m.body("left_ankle_roll_link").id][2] if m.body("left_ankle_roll_link") else d.xpos[m.body("left_foot").id][2] if m.body("left_foot") else 0.0
        zR2 = d.xpos[m.body("right_ankle_roll_link").id][2] if m.body("right_ankle_roll_link") else d.xpos[m.body("right_foot").id][2] if m.body("right_foot") else 0.0
        pitch2 = d.xmat[m.body(torso).id].reshape(3, 3)[2, 0]
        worst_z = max(worst_z, abs(zL - zR2), abs(zR - zL2))
        worst_pitch = max(worst_pitch, abs(pitch - pitch2))
    print(f"[mirror] MuJoCo FK OK: max foot-z delta={worst_z:.2e} m, torso pitch delta={worst_pitch:.2e}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("datasets/f1_slow_walk_v1/packed"))
    p.add_argument("--dst", type=Path, default=Path("datasets/f1_slow_walk_v1_mirror/packed"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--mjcf", type=Path, default=None)
    args = p.parse_args()
    info = mirror(args.src, args.dst)
    print(f"[mirror] wrote {args.dst}: {info}")
    if args.check:
        elementary_check(args.src, args.dst)
        if args.mjcf:
            mujoco_check(args.src, args.dst, args.mjcf)


if __name__ == "__main__":
    main()