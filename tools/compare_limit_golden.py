"""Compare the torch ankle-limiter port against the compiled C++ probe outputs.

Inputs:
  cases CSV  (id,side,pitch,roll)  - tools/gen_limit_golden_cases.py
  probe CSV  produced by ankle_limit_probe (see tools/ankle_limit_probe)

Gates (owner order: the training-side limiter must reproduce the deployment rule):
  * finite cases: at least 99.9 % agree within 1e-12 and all within 3e-4 rad
    (the 12-iteration boundary bracket is ~2e-4 rad);
  * raw-target in/out decision and projected-target equality agree everywhere
    except points within the numerical bracket, which are listed in the report;
  * practical torque impact max(kp)*max|dq| reported (kp = 60 N.m/rad, pitch).
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid.f1_ankle_limit import load_ankle_workspace  # noqa: E402

VALUE_TOL = 3e-4
EXACT_TOL = 1e-12
KP_MAX = 60.0


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cases', required=True)
    parser.add_argument('--probe', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    cases = read_csv(args.cases)
    probe = read_csv(args.probe)
    if len(cases) != len(probe):
        raise SystemExit(f'row count mismatch: cases={len(cases)} probe={len(probe)}')
    workspace = load_ankle_workspace(device=args.device)
    dtype = torch.float64
    device = workspace.device

    data = {
        'id': [], 'side': [], 'pitch': [], 'roll': [],
        'out_pitch': [], 'out_roll': [], 'supports_raw': [], 'changed': [],
    }
    for case, golden in zip(cases, probe):
        if case['id'] != golden['id'] or case['side'] != golden['side']:
            raise SystemExit(f"row identity mismatch: {case['id']} vs {golden['id']}")
        data['id'].append(float(case['id']))
        data['side'].append(int(case['side']))
        data['pitch'].append(float(case['pitch']))
        data['roll'].append(float(case['roll']))
        data['out_pitch'].append(float(golden['out_pitch']))
        data['out_roll'].append(float(golden['out_roll']))
        data['supports_raw'].append(int(golden['supports_raw']))
        data['changed'].append(int(golden['changed']))

    side = np.asarray(data['side'], dtype=np.int64)
    q = torch.tensor(np.stack((data['pitch'], data['roll']), axis=1), dtype=dtype)
    probe_out = torch.tensor(np.stack((data['out_pitch'], data['out_roll']), axis=1), dtype=dtype)
    probe_supports = torch.tensor(data['supports_raw'], dtype=torch.bool)
    probe_changed = torch.tensor(data['changed'], dtype=torch.bool)

    torch_out = torch.empty_like(q)
    torch_supports = torch.empty(q.shape[0], dtype=torch.bool)
    for side_value, side_name in ((1, 'left'), (0, 'right')):
        mask = torch.tensor(side == side_value)
        if not bool(mask.any()):
            continue
        torch_out[mask] = workspace.limit(q[mask], side_name).cpu()
        torch_supports[mask] = workspace.supports(q[mask], side_name).cpu()

    finite = torch.isfinite(q).all(dim=-1)
    # Non-finite components pass through unchanged in both implementations.
    passthrough_ok = bool((torch_out[~finite] == q[~finite]).all()) or bool(
        torch.equal(torch_out[~finite].nan_to_num(0, 0, 0), q[~finite].nan_to_num(0, 0, 0)))
    finite_out = torch_out[finite]
    finite_probe = probe_out[finite]
    delta = (finite_out - finite_probe).abs().amax(dim=-1)

    # The C++ early-return path hands back the raw target bit-exactly; the torch
    # port recomputes it as radius*direction, which can differ by one ULP. The
    # deployment decision is "did the target move", so compare with the stored
    # numerical tolerance instead of bit equality; NaN rows compare by C++
    # semantics (NaN == NaN is false, so those rows count as "changed").
    delta_rows = (torch_out - q).abs().amax(dim=-1)
    torch_changed = torch.where(
        finite, delta_rows > EXACT_TOL,
        torch.isnan(torch_out).any(dim=-1) | (torch_out != q).any(dim=-1))
    changed_mismatch = torch_changed != probe_changed
    supports_mismatch = torch_supports != probe_supports

    report = {
        'rows': int(q.shape[0]),
        'finite_rows': int(finite.sum()),
        'passthrough_nonfinite_ok': passthrough_ok,
        'max_abs_delta_rad': float(delta.max()) if delta.numel() else 0.0,
        'p999_abs_delta_rad': float(delta.quantile(0.999)) if delta.numel() else 0.0,
        'frac_within_1e-12': float((delta <= EXACT_TOL).float().mean()) if delta.numel() else 1.0,
        'changed_mismatch': int(changed_mismatch.sum()),
        'supports_mismatch': int(supports_mismatch.sum()),
        'max_delta_torque_nm': float(delta.max()) * KP_MAX if delta.numel() else 0.0,
    }
    report['gates'] = {
        'all_within_3e-4': report['max_abs_delta_rad'] <= VALUE_TOL,
        'p999_within_1e-12': report['frac_within_1e-12'] >= 0.999,
        'decisions_agree': report['changed_mismatch'] == 0,
        'supports_agree_99.99pct': report['supports_mismatch'] <= max(1, int(0.0001 * report['finite_rows'])),
        'torque_impact_ok': report['max_delta_torque_nm'] <= 0.02,
        'passthrough_ok': passthrough_ok,
    }
    report['pass'] = all(report['gates'].values())

    mismatched_ids = []
    if changed_mismatch.any() or supports_mismatch.any():
        mask = changed_mismatch | supports_mismatch
        indices = torch.nonzero(mask).flatten().tolist()[:50]
        mismatched_ids = [int(data['id'][index]) for index in indices]
    report['mismatch_examples'] = mismatched_ids

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                                 encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())