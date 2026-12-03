"""Build the runtime ankle-workspace table from the deployment ankle map (one-time offline tool).

Reads the byte-identical copies of the deployment files
  configs/ankle_map/ankle_f1.yaml          (geometry, tolerances, provenance)
  configs/ankle_map/ankle_trans_f1_new.yaml (344 x 343 joint FK table)
re-proves every C++ LoadModel invariant in float64 NumPy, then writes
  configs/ankle_map/ankle_table_f1.npz   (runtime table, never re-parses YAML)
  configs/ankle_map/ankle_model.bin      (same numbers for the C++ consistency probe)
  configs/ankle_map/provenance.json      (source hashes + effective limit settings)

The C++ source of truth is
  dcu_driver_module/src/ankle_transmission.cc  (LoadModel / LookupError / Limit)
  dcu_driver_module/src/ankle_kinematics.cc    (closed-form IK)
Any drift between this tool and those files is caught by the C++ probe comparison.

Usage:
  python tools/build_ankle_limit_table.py \
      --map configs/ankle_map/ankle_f1.yaml \
      --table configs/ankle_map/ankle_trans_f1_new.yaml \
      --out-dir configs/ankle_map
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

TWO_PI = 2.0 * np.pi


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_yaml(path):
    import yaml
    text = Path(path).read_text(encoding='utf-8')
    try:
        from yaml import CLoader  # type: ignore
    except ImportError:
        return yaml.safe_load(text)
    return yaml.load(text, Loader=CLoader)


def parse_geometry(node):
    out = np.zeros((2, 11), dtype=np.float64)
    for k in range(2):
        branch = node[k]
        motor = np.asarray(branch['motor_center'], dtype=np.float64)
        foot = np.asarray(branch['foot_attachment'], dtype=np.float64)
        if motor.shape != (3,) or foot.shape != (3,):
            raise ValueError('Invalid ankle point coordinates')
        out[k, 0:3] = motor
        out[k, 3:6] = foot
        out[k, 6] = float(branch['radius'])
        out[k, 7] = float(branch['rod_length'])
        out[k, 8] = float(branch['zero_angle'])
        out[k, 9] = float(branch['assembly_sign'])
        out[k, 10] = float(branch['motor_direction'])
    if not np.all(np.isfinite(out)):
        raise ValueError('Non-finite geometry value')
    if not np.all(out[:, 6] > 0) or not np.all(out[:, 7] > 0):
        raise ValueError('Radius and rod length must be positive')
    if not np.all(np.isin(out[:, 9], (-1.0, 1.0))) or not np.all(np.isin(out[:, 10], (-1.0, 1.0))):
        raise ValueError('Assembly sign / motor direction must be +1 or -1')
    return out


def rotate(foot, q):
    """Port of ankle_kinematics.cc rotate(); q = (pitch, roll), foot shape (..., 3)."""
    c5, s5 = np.cos(q[..., 0]), np.sin(q[..., 0])
    c6, s6 = np.cos(q[..., 1]), np.sin(q[..., 1])
    y = c6 * foot[..., 1] - s6 * foot[..., 2]
    z = s6 * foot[..., 1] + c6 * foot[..., 2]
    return np.stack((c5 * foot[..., 0] + s5 * z, y, -s5 * foot[..., 0] + c5 * z), axis=-1)


def constraint_residual(geometry, q, motor):
    """Port of ankle_kinematics.cc constraint_residual(); geometry (2, 11), q/motor (..., 2)."""
    residual = np.empty(q.shape[:-1] + (2,), dtype=np.float64)
    for i in range(2):
        b = geometry[i]
        p = rotate(b[3:6], q)
        theta = b[8] + b[10] * motor[..., i]
        d0 = p[..., 0] - b[0]
        d1 = p[..., 1] - b[1] + b[6] * np.sin(theta)
        d2 = p[..., 2] - b[2] - b[6] * np.cos(theta)
        residual[..., i] = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2) - b[7]
    return residual


def inverse_position(geometry, q):
    """Port of ankle_kinematics.cc inverse_position(); returns (motor, ok)."""
    motor = np.empty(q.shape[:-1] + (2,), dtype=np.float64)
    ok = np.ones(q.shape[:-1], dtype=bool)
    for i in range(2):
        b = geometry[i]
        p = rotate(b[3:6], q)
        dx = p[..., 0] - b[0]
        dy = p[..., 1] - b[1]
        dz = b[2] - p[..., 2]
        a = 2.0 * b[6] * dy
        c = 2.0 * b[6] * dz
        rhs = b[7] * b[7] - dx * dx - dy * dy - dz * dz - b[6] * b[6]
        rho = np.hypot(a, c)
        ok &= rho > 1e-15
        with np.errstate(invalid='ignore', divide='ignore'):
            argument = rhs / rho
        ok &= (argument >= -1.0 - 1e-12) & (argument <= 1.0 + 1e-12)
        theta = np.arctan2(a, c) + b[9] * np.arccos(np.clip(argument, -1.0, 1.0))
        with np.errstate(invalid='ignore', divide='ignore'):
            raw = (theta - b[8]) / b[10]
        # IEEE remainder (quotient rounded half to even), as std::remainder.
        motor[..., i] = raw - TWO_PI * np.round(raw / TWO_PI)
    return motor, ok


def load_table(path, rows, columns):
    table = load_yaml(path)
    if not isinstance(table, dict) or len(table) != rows * columns:
        raise ValueError('Incomplete ankle FK table')
    values = np.empty((rows, columns, 2), dtype=np.float64)
    loaded = np.zeros((rows, columns), dtype=bool)
    for key, entry in table.items():
        parts = key.split('_')
        if len(parts) != 3 or parts[0] != 'qm5qm6':
            raise ValueError('Invalid ankle FK table key: ' + key)
        i, j = int(parts[1]), int(parts[2])
        if not (1 <= i <= rows and 1 <= j <= columns):
            raise ValueError('Invalid ankle FK table key: ' + key)
        if loaded[i - 1, j - 1]:
            raise ValueError('Duplicate ankle FK table key: ' + key)
        values[i - 1, j - 1] = (float(entry['q5']), float(entry['q6']))
        loaded[i - 1, j - 1] = True
    if not loaded.all():
        raise ValueError('Missing ankle FK node')
    if not np.all(np.isfinite(values)):
        raise ValueError('Non-finite ankle FK table value')
    return values


def validate(map_data, table, rows, columns):
    left = map_data['left']
    right = map_data['right']
    origin = map_data['origin']
    step = map_data['step']
    tol = map_data['tolerances']

    i = np.arange(rows)[:, None]
    j = np.arange(columns)[None, :]
    motor = np.stack((origin[0] + i * step + np.zeros_like(j, dtype=np.float64),
                      origin[1] + j * step + np.zeros_like(i, dtype=np.float64)), axis=-1)

    # Right-frame residual against the configured physical geometry.
    residual = constraint_residual(right, table, motor)
    if np.max(np.abs(residual)) > tol['node_length_tolerance_m']:
        raise ValueError('Ankle FK table does not match configured physical geometry '
                         f'(max residual {np.max(np.abs(residual)):.3e})')

    # Left/right mirror geometry must match the shared table.
    left_q = np.stack((table[..., 0], -table[..., 1]), axis=-1)
    left_m = -motor
    residual = constraint_residual(left, left_q, left_m)
    if np.max(np.abs(residual)) > tol['node_length_tolerance_m']:
        raise ValueError('Left/right mirror geometry does not match shared ankle FK table '
                         f'(max residual {np.max(np.abs(residual)):.3e})')

    # The published nodes must sit on the current IK assembly branch.
    back, ok = inverse_position(right, table)
    if not ok.all() or np.max(np.abs(back - motor)) >= tol['inverse_motor_tolerance_rad']:
        raise ValueError('Ankle FK table node does not match current IK branch (right)')
    back_left, ok_left = inverse_position(left, left_q)
    if not ok_left.all() or np.max(np.abs(back_left - left_m)) >= tol['inverse_motor_tolerance_rad']:
        raise ValueError('Ankle FK table node does not match current IK branch (left)')


def write_model_bin(path, map_data, table):
    rows, columns = table.shape[:2]
    geometry = np.concatenate((map_data['left'].reshape(-1), map_data['right'].reshape(-1)))
    tolerances = np.array([
        map_data['tolerances']['node_length_tolerance_m'],
        map_data['tolerances']['inverse_motor_tolerance_rad'],
        map_data['tolerances']['interpolated_length_tolerance_m'],
        map_data['tolerances']['joint_roundtrip_tolerance_rad'],
        map_data['tolerances']['coordinate_epsilon'],
    ], dtype=np.float64)
    with Path(path).open('wb') as stream:
        stream.write(np.array([rows, columns], dtype=np.int32).tobytes())
        stream.write(geometry.astype(np.float64).tobytes())
        stream.write(np.asarray(map_data['origin'], dtype=np.float64).tobytes())
        stream.write(np.array([map_data['step']], dtype=np.float64).tobytes())
        stream.write(tolerances.tobytes())
        stream.write(table.astype(np.float64).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--map', default='configs/ankle_map/ankle_f1.yaml')
    parser.add_argument('--table', default='configs/ankle_map/ankle_trans_f1_new.yaml')
    parser.add_argument('--out-dir', default='configs/ankle_map')
    args = parser.parse_args()

    map_path = Path(args.map).resolve(strict=True)
    table_path = Path(args.table).resolve(strict=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = load_yaml(map_path)
    if config.get('schema_version') != 1:
        raise ValueError('Unsupported F1 ankle configuration schema')
    info = config['table']
    rows, columns = int(info['rows']), int(info['columns'])
    if rows < 2 or columns < 2:
        raise ValueError('Invalid ankle table dimensions')
    origin = [float(value) for value in info['motor_origin_rad']]
    step = float(info['motor_step_rad'])
    tolerances = {key: float(info[key]) for key in (
        'node_length_tolerance_m', 'inverse_motor_tolerance_rad',
        'interpolated_length_tolerance_m', 'joint_roundtrip_tolerance_rad',
        'coordinate_epsilon')}
    if not all(np.isfinite(list(tolerances.values()))) or not all(value > 0 for value in tolerances.values()):
        raise ValueError('Invalid ankle numerical setting')
    if not all(np.isfinite(origin)) or not (np.isfinite(step) and step > 0):
        raise ValueError('Invalid ankle table origin/step')

    map_data = {
        'left': parse_geometry(config['left_geometry']),
        'right': parse_geometry(config['right_geometry']),
        'origin': origin,
        'step': step,
        'tolerances': tolerances,
    }
    table = load_table(table_path, rows, columns)
    validate(map_data, table, rows, columns)

    npz_path = out_dir / 'ankle_table_f1.npz'
    np.savez(npz_path,
             rows=np.int64(rows), columns=np.int64(columns),
             origin=np.asarray(origin, dtype=np.float64), step=np.float64(step),
             left_geometry=map_data['left'], right_geometry=map_data['right'],
             table=table,
             **{key: np.float64(value) for key, value in tolerances.items()})

    bin_path = out_dir / 'ankle_model.bin'
    write_model_bin(bin_path, map_data, table)

    yaml_provenance = config.get('provenance', {})
    provenance = {
        'schema_version': 1,
        'revision': config.get('revision'),
        'map_source': {'path': map_path.name,
                       'source_path': os.path.relpath(map_path, Path.cwd()),
                       'sha256': sha256(map_path)},
        'table_source': {'path': table_path.name,
                         'source_path': os.path.relpath(table_path, Path.cwd()),
                         'sha256': sha256(table_path)},
        'npz_sha256': sha256(npz_path),
        'model_bin_sha256': sha256(bin_path),
        'geometry_sha256': yaml_provenance.get('geometry_sha256'),
        'table_yaml_provenance_sha256': yaml_provenance.get('table_sha256'),
        'lookup_report_sha256': yaml_provenance.get('lookup_report_sha256'),
        'joint_limit_rad': 0.523599,
        'margin_rad': 0.07,
        'deploy_config_ref': '1_deploy_F1_weilai/src/module/control_module/cfg/rl_x1.yaml:275',
        'grid': {'rows': rows, 'columns': columns},
    }
    (out_dir / 'provenance.json').write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    # Table provenance in the YAML must describe the same bytes that were copied in.
    if provenance['table_yaml_provenance_sha256'] != provenance['table_source']['sha256']:
        raise ValueError('Copied table YAML differs from its recorded provenance hash')
    print(f'[ankle-map] rows={rows} columns={columns} npz={npz_path} '
          f'npz_sha256={provenance["npz_sha256"]}', flush=True)
    print(f'[ankle-map] bin={bin_path} bin_sha256={provenance["model_bin_sha256"]}', flush=True)
    print(f'[ankle-map] map_sha256={provenance["map_source"]["sha256"]} '
          f'table_sha256={provenance["table_source"]["sha256"]}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())