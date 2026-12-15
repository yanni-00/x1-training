"""Pack audited F1-29 slow-walk segments (train / validation CSV) into mjlab packed format.

Reads `oma-runs/f1-29dof-supermimic/reference_audit/{train,validation}.csv`, verifies each
source `.npz` SHA256, checks 50 Hz rate and exact joint order against `f1_29.xml`, slices
each segment `[a:b]`, and writes a self-contained `packed/` directory directly readable by
`mjlab.tasks.tracking.mdp.commands.MotionLoader`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

EXP_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXP_ROOT.parents[3]
DEFAULT_AUDIT_DIR = PROJECT_ROOT / "oma-runs" / "f1-29dof-supermimic" / "reference_audit"
DEFAULT_XML = (
  EXP_ROOT
  / "mjlab_research"
  / "src"
  / "mjlab"
  / "asset_zoo"
  / "robots"
  / "weichai_f1_29"
  / "xmls"
  / "f1_29.xml"
)
DEFAULT_OUT = EXP_ROOT / "datasets" / "f1_slow_walk_v1"

FIELDS = (
  "root_pos_w",
  "root_quat_w",
  "root_lin_vel_w",
  "root_ang_vel_w",
  "joint_pos",
  "joint_vel",
)


def sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def load_xml_joints(xml_path: Path) -> list[str]:
  tree = ET.parse(xml_path)
  joints = [
    j.attrib["name"]
    for j in tree.findall(".//joint")
    if j.attrib.get("type", "hinge") != "free"
  ]
  if len(joints) != 29:
    raise ValueError(f"Expected 29 hinge joints in {xml_path}, got {len(joints)}")
  return joints


def quat_apply_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  qvec = np.stack([-x, -y, -z], axis=-1)
  t = 2.0 * np.cross(qvec, v)
  return v + w[:, None] * t + np.cross(qvec, t)


def pack_split(
  csv_path: Path,
  out_dir: Path,
  xml_joints: list[str],
  project_root: Path,
  expected_fps: int = 50,
) -> dict:
  rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
  if not rows:
    raise ValueError(f"Empty CSV: {csv_path}")

  out_dir.mkdir(parents=True, exist_ok=True)
  sha_cache: dict[Path, str] = {}
  buckets: dict[str, list[np.ndarray]] = {f: [] for f in FIELDS}
  lengths: list[int] = []
  motion_names: list[str] = []
  vxs, vys, wzs = [], [], []
  still_frames = 0

  for row in rows:
    npz_path = project_root / row["npz"]
    if not npz_path.exists():
      raise FileNotFoundError(f"Missing source npz: {npz_path}")
    if npz_path not in sha_cache:
      sha_cache[npz_path] = sha256_file(npz_path)
    if sha_cache[npz_path] != row["sha256"]:
      raise ValueError(
        f"SHA256 mismatch for {npz_path}: got {sha_cache[npz_path]}, expected {row['sha256']}"
      )

    a, b = int(row["a"]), int(row["b"])
    if b <= a:
      raise ValueError(f"Invalid slice [{a}:{b}] in {row}")

    with np.load(npz_path) as z:
      fps = int(np.asarray(z["fps"]).item())
      if fps != expected_fps:
        raise ValueError(f"Expected fps={expected_fps} in {npz_path}, got {fps}")
      src_joints = z["joint_names"].tolist()
      if set(src_joints) != set(xml_joints):
        raise ValueError(f"Joint set mismatch in {npz_path}")
      reorder = [src_joints.index(name) for name in xml_joints]

      seg_len = b - a
      root_pos = np.asarray(z["root_pos_w"][a:b], dtype=np.float32)
      root_quat = np.asarray(z["root_quat_w"][a:b], dtype=np.float32)
      root_lin = np.asarray(z["root_lin_vel_w"][a:b], dtype=np.float32)
      root_ang = np.asarray(z["root_ang_vel_w"][a:b], dtype=np.float32)
      jpos = np.asarray(z["joint_pos"][a:b][:, reorder], dtype=np.float32)
      jvel = np.asarray(z["joint_vel"][a:b][:, reorder], dtype=np.float32)

      # Normalize quaternion unit length defensively.
      qnorm = np.linalg.norm(root_quat, axis=-1, keepdims=True)
      if np.any(qnorm < 1e-6):
        raise ValueError(f"Degenerate quaternion in {npz_path}[{a}:{b}]")
      root_quat = root_quat / qnorm

      for name, arr in (
        ("root_pos_w", root_pos),
        ("root_quat_w", root_quat),
        ("root_lin_vel_w", root_lin),
        ("root_ang_vel_w", root_ang),
        ("joint_pos", jpos),
        ("joint_vel", jvel),
      ):
        if arr.shape[0] != seg_len or not np.isfinite(arr).all():
          raise ValueError(f"Invalid/non-finite {name} in {npz_path}[{a}:{b}]")
        buckets[name].append(arr)

      # Compute 25-frame centered mean body-frame velocity stats (matching task_spec.py).
      half = 12
      idx = np.clip(np.arange(seg_len)[:, None] + np.arange(-half, half + 1)[None, :], 0, seg_len - 1)
      q64 = root_quat.astype(np.float64)
      vm = root_lin.astype(np.float64)[idx].mean(axis=1)
      wm = root_ang.astype(np.float64)[idx].mean(axis=1)
      vb = quat_apply_inv(q64, vm)
      wb = quat_apply_inv(q64, wm)
      vxs.append(vb[:, 0])
      vys.append(vb[:, 1])
      wzs.append(wb[:, 2])
      still_frames += int((((vb[:, 0] ** 2 + vb[:, 1] ** 2) < 0.05**2) & (np.abs(wb[:, 2]) < 0.10)).sum())

    lengths.append(seg_len)
    clip_id = row.get("id") or f"{npz_path.stem}_{a}_{b}"
    motion_names.append(clip_id)

  ends = np.cumsum(np.asarray(lengths, dtype=np.int64))
  np.save(out_dir / "motion_ends.npy", ends)
  (out_dir / "joint_names.json").write_text(json.dumps(xml_joints, indent=2), encoding="utf-8")
  (out_dir / "motion_names.json").write_text(json.dumps(motion_names, indent=2), encoding="utf-8")

  field_shapes: dict[str, list[int]] = {}
  total_bytes = 0
  for field in FIELDS:
    merged = np.concatenate(buckets[field], axis=0)
    out_file = out_dir / f"{field}.npy"
    np.save(out_file, merged)
    field_shapes[field] = list(merged.shape)
    total_bytes += out_file.stat().st_size

  vx = np.concatenate(vxs)
  vy = np.concatenate(vys)
  wz = np.concatenate(wzs)
  total_frames = int(ends[-1])
  summary = {
    "source_csv": str(csv_path.relative_to(project_root)).replace("\\", "/"),
    "source_csv_sha256": sha256_file(csv_path),
    "clips": len(rows),
    "unique_npz": len(sha_cache),
    "total_frames": total_frames,
    "duration_sec": round(total_frames / expected_fps, 2),
    "fps": expected_fps,
    "still_frames": still_frames,
    "still_ratio": round(still_frames / total_frames, 4),
    "field_shapes": field_shapes,
    "packed_bytes": total_bytes,
    "velocity_25f_stats": {
      k: {
        "min": round(float(np.min(a)), 4),
        "p1": round(float(np.percentile(a, 1)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p99": round(float(np.percentile(a, 99)), 4),
        "max": round(float(np.max(a)), 4),
      }
      for k, a in (("vx", vx), ("vy", vy), ("wz", wz))
    },
  }
  return summary


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
  parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
  parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
  args = parser.parse_args()

  xml_joints = load_xml_joints(args.xml)
  train_summary = pack_split(
    args.audit_dir / "train.csv", args.out / "packed", xml_joints, PROJECT_ROOT
  )
  val_summary = pack_split(
    args.audit_dir / "validation.csv", args.out / "packed_val", xml_joints, PROJECT_ROOT
  )
  manifest = {
    "dataset": "f1_slow_walk_v1",
    "xml": str(args.xml.relative_to(EXP_ROOT)).replace("\\", "/"),
    "joint_count": len(xml_joints),
    "train": train_summary,
    "validation": val_summary,
  }
  manifest_path = args.out / "manifest.json"
  manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
  print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
