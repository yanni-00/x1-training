"""Compare centered vs forward velocity-label windows on a packed dataset.

Emits a per-bin table (vx in 0.05 m/s steps, straight-ish |wz|<0.25) with frame
counts, near-zero instantaneous share, and the mean future 0.5 s speed change.
No noise is added; only the label window changes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vectors v into the body frame given wxyz quats q (both [N,*])."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    qvec = np.stack([x, y, z], -1)
    t = 2.0 * np.cross(qvec, v)
    return v - w[:, None] * t + np.cross(qvec, t)


def window_mean(track: np.ndarray, ends: np.ndarray, n: int, forward: bool) -> np.ndarray:
    out = np.empty_like(track, dtype=np.float64)
    starts = np.r_[0, ends[:-1]]
    for s, e in zip(starts, ends):
        clip = track[s:e]
        idx = np.arange(e - s)
        if forward:
            off = np.arange(n)
        else:
            off = np.arange(n) - n // 2
        ii = np.clip(idx[:, None] + off[None, :], 0, e - s - 1)
        out[s:e] = clip[ii].mean(1)
    return out


def summarize(root: Path, tag: str) -> None:
    ends = np.load(root / "motion_ends.npy")
    q = np.load(root / "root_quat_w.npy")
    lv = np.load(root / "root_lin_vel_w.npy")
    av = np.load(root / "root_ang_vel_w.npy")
    names = json.loads((root / "motion_names.json").read_text(encoding="utf-8"))
    speed = np.linalg.norm(lv[:, :2], axis=1)
    n = len(lv)

    def cmd(nwin: int, forward: bool) -> np.ndarray:
        vb = quat_apply_inverse(q, window_mean(lv, ends, nwin, forward).astype(np.float64))
        wb = quat_apply_inverse(q, window_mean(av, ends, nwin, forward).astype(np.float64))
        return np.stack([vb[:, 0], vb[:, 1], wb[:, 2]], 1)

    centered = cmd(25, False)
    fwd = cmd(25, True)
    # future 0.5 s change of instantaneous speed, clipped per clip
    dvx25 = np.zeros(n)
    starts = np.r_[0, ends[:-1]]
    for s, e in zip(starts, ends):
        seg = speed[s:e]
        fut = np.r_[seg[25:], np.repeat(seg[-1:], 25)]
        dvx25[s:e] = fut - seg
    print(f"\n== {tag} ==")
    print(f"{'vx bin':>12} {'frames':>6} {'near0':>6} {'dvx25':>7} {'centered mean':>13} {'forward mean':>13}")
    edges = np.arange(0.0, 0.5001, 0.05)
    for lo, hi in zip(edges[:-1], edges[1:]):
        c = centered[:, 0]
        m = (c >= lo) & (c < hi) & (np.abs(centered[:, 2]) < 0.25)
        if not m.any():
            continue
        near0 = float((speed[m] < 0.05).mean())
        dv = float(dvx25[m].mean())
        print(
            f"[{lo:.2f},{hi:.2f}) {m.sum():6d} {near0:6.2f} {dv:+7.3f} "
            f"{centered[m, 0].mean():13.3f} {fwd[m, 0].mean():13.3f}"
        )
    # how many centered-bin frames move to a different forward bin
    cb = np.clip((centered[:, 0] / 0.05).astype(int), 0, 9)
    fb = np.clip((fwd[:, 0] / 0.05).astype(int), 0, 9)
    moved = (cb != fb).mean()
    print(f"frames whose 0.05-bin changes under forward window: {moved * 100:.1f}%")
    print(f"clips: {len(names)}  frames: {n}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v0", type=Path, default=Path("datasets/f1_slow_walk_v1/packed"))
    p.add_argument("--v1", type=Path, default=Path("datasets/f1_slow_walk_v1_mirror/packed"))
    args = p.parse_args()
    summarize(args.v0, "V0 original (centered vs forward labels)")
    if args.v1.exists():
        summarize(args.v1, "V1 mirrored")


if __name__ == "__main__":
    main()