"""Replay the shared step-event tracker over Q3 joint CSVs (offline, CPU).

Usage:
  python tools/analyze_step_events.py --csv-dir <replay dir> [--case ...]
Per case prints cadence, chatter/early-touchdown rates, step length, swing peak.
Uses the exact tracker the training env and replay use.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from humanoid.f1_step_events import StepEventStats, StepEventTracker  # noqa: E402

CASES = ('walk_lateral_turn_stop_25s', 'stand_zero', 'cold_left_p0', 'cold_left_p05',
         'cold_right_p0', 'cold_right_p05', 'forward_then_stop', 'turn_then_stop',
         'lateral_then_stop')


def find_csv(base, case):
    for path in (base / f'{case}_joints.csv',
                 base / 'play_main' / f'{case}_joints.csv',
                 base / 'play_diag' / f'{case}_joints.csv',
                 base / 'play_trans' / f'{case}_joints.csv'):
        if path.exists():
            return path
    return None


def run_case(path, dt=0.01, stand_threshold=0.05):
    rows = list(csv.DictReader(path.open(encoding='utf-8', newline='')))
    tracker = StepEventTracker(1, 'cpu', dt)
    stats = StepEventStats(1, 'cpu')
    for row in rows:
        force = torch.tensor([[float(row['foot_fz_l']), float(row['foot_fz_r'])]])
        xy = torch.tensor([[[float(row['foot_x_l']), float(row['foot_y_l'])],
                            [float(row['foot_x_r']), float(row['foot_y_r'])]]
                           ], dtype=torch.float64)
        z = torch.tensor([[float(row['foot_z_l']), float(row['foot_z_r'])]])
        s = math.sin(2 * math.pi * float(row['phase']))
        double_support = abs(s) < 0.1
        stance = torch.tensor([[s >= 0 or double_support, s < 0 or double_support]])
        commands = [float(row[key]) for key in ('cmd_x', 'cmd_y', 'cmd_yaw')]
        moving = torch.tensor([math.hypot(*commands) > stand_threshold])
        batch = tracker.update(force, xy, z, stance)
        stats.update(batch, dt, moving)
        if int(row.get('terminated', 0)):
            break
    summary = stats.summary(torch.tensor([0]))
    steps = float(stats.steps[0])
    return {key: float(value[0]) if torch.is_tensor(value) else value
            for key, value in summary.items()} | {'steps': steps,
                                                   'samples': len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv-dir', required=True)
    parser.add_argument('--case', default=None)
    args = parser.parse_args()
    base = Path(args.csv_dir)
    cases = args.case.split(',') if args.case else CASES
    out = {}
    for case in cases:
        path = find_csv(base, case)
        if not path:
            out[case] = None
            continue
        out[case] = run_case(path)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())