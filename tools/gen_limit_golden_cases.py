"""Generate the ankle-limiter consistency cases shared by the C++ probe and the torch port.

Output CSV columns: id, side (1=left, 0=right), pitch, roll.

Case groups (owner order: left/right feet, edge points, real out-of-bounds targets):
  G1 dense grid over [-0.62, 0.62]^2 step 0.01, both sides
  G2 real-machine raw ankle targets from deploy walk_diag CSVs (pos_des_raw_*_ankle_*)
  G3 edge set: neutral, box corners, margin band, 45-degree tie, tiny radii, non-finite
  G4 randomized disc + workspace annulus
  M  mirrored counterpart of every G1/G3 point on the opposite side

Usage:
  python tools/gen_limit_golden_cases.py --walk-diag-dir ../../../../1_deploy_F1_weilai/test_log/20261202 \
      --out oma-work/golden_cases.csv
"""
import argparse
import csv
import math
from pathlib import Path

GRID_LOW, GRID_HIGH, GRID_STEP = -0.62, 0.62, 0.01
BOX = 0.523599
MARGIN = 0.07
DEFAULT_ANKLE_PITCH = -0.20350064
REAL_COLUMNS = {
    'left': ('pos_des_raw_left_ankle_pitch_joint', 'pos_des_raw_left_ankle_roll_joint'),
    'right': ('pos_des_raw_right_ankle_pitch_joint', 'pos_des_raw_right_ankle_roll_joint'),
}


def fmt(value):
    if isinstance(value, str):
        return value
    if math.isnan(value):
        return 'nan'
    if math.isinf(value):
        return 'inf' if value > 0 else '-inf'
    return format(value, '.17g')


def grid(side):
    count = int(round((GRID_HIGH - GRID_LOW) / GRID_STEP)) + 1
    for i in range(count):
        pitch = GRID_LOW + i * GRID_STEP
        for j in range(count):
            roll = GRID_LOW + j * GRID_STEP
            yield pitch, roll


def edges(side):
    points = [(0.0, 0.0), (DEFAULT_ANKLE_PITCH, 0.0), (DEFAULT_ANKLE_PITCH, 0.0)]
    for angle in range(8):
        theta = angle * math.pi / 4.0
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        direction_max = max(abs(cos_t), abs(sin_t))
        box_radius = BOX / direction_max
        for radius in (box_radius, box_radius + MARGIN, box_radius - MARGIN,
                       box_radius + 1e-9, box_radius - 1e-9):
            points.append((radius * cos_t, radius * sin_t))
    points.extend([
        (BOX, 0.0), (-BOX, 0.0), (0.0, BOX), (0.0, -BOX),
        (0.45, 0.45), (-0.45, -0.45), (0.45, -0.45), (-0.45, 0.45),
        (1e-12, 0.0), (0.0, 1e-12), (1e-6, 1e-6), (0.74, 0.0), (0.0, 0.74),
        (float('nan'), 0.1), (0.2, float('inf')), (float('-inf'), 0.0),
        (BOX - MARGIN, 0.0), (0.0, BOX - MARGIN),
    ])
    return points


def randomized(seed=5):
    import random
    rng = random.Random(seed)
    points = []
    for _ in range(100000):
        radius = 0.9 * math.sqrt(rng.random())
        theta = rng.uniform(-math.pi, math.pi)
        points.append((radius * math.cos(theta), radius * math.sin(theta)))
    for _ in range(50000):
        radius = rng.uniform(0.4, 0.75)
        theta = rng.uniform(-math.pi, math.pi)
        points.append((radius * math.cos(theta), radius * math.sin(theta)))
    return points


def real_targets(directory, cap):
    rows = []
    files = sorted(Path(directory).rglob('walk_diag_*.csv'))
    if not files:
        print(f'[golden] no walk_diag CSVs under {directory}', flush=True)
        return rows
    for path in files:
        with path.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            missing = [name for pair in REAL_COLUMNS.values() for name in pair
                       if name not in columns]
            if missing:
                print(f'[golden] skip {path.name}: missing {missing}', flush=True)
                continue
            for row in reader:
                for side, (pitch_name, roll_name) in REAL_COLUMNS.items():
                    try:
                        pitch = float(row[pitch_name])
                        roll = float(row[roll_name])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(pitch) and math.isfinite(roll):
                        rows.append((side, pitch, roll))
    if len(rows) > cap:
        stride = int(math.ceil(len(rows) / cap))
        rows = rows[::stride]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--walk-diag-dir',
                        default=str(Path('../../../../1_deploy_F1_weilai/test_log/20261202')),
                        help='deploy walk_diag CSV directory (or parent to recurse)')
    parser.add_argument('--real-cap', type=int, default=200000)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counter = 0

    def emit(writer, side_name, pitch, roll):
        nonlocal counter
        writer.writerow([counter, 1 if side_name == 'left' else 0, fmt(pitch), fmt(roll)])
        counter += 1

    with out.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'side', 'pitch', 'roll'])
        for side_name in ('left', 'right'):
            for pitch, roll in grid(side_name):
                emit(writer, side_name, pitch, roll)
        for side_name, pitch, roll in real_targets(args.walk_diag_dir, args.real_cap):
            emit(writer, side_name, pitch, roll)
        for side_name in ('left', 'right'):
            for pitch, roll in edges(side_name):
                emit(writer, side_name, pitch, roll)
        for side_name in ('left', 'right'):
            for pitch, roll in randomized():
                emit(writer, side_name, pitch, roll)
        # Mirror counterparts of the grid and edge points on the opposite side.
        for side_name, other in (('left', 'right'), ('right', 'left')):
            points = list(grid(side_name)) + edges(side_name)
            for pitch, roll in points:
                emit(writer, other, pitch, -roll)
    print(f'[golden] wrote {counter} cases -> {out}', flush=True)


if __name__ == '__main__':
    main()