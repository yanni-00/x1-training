"""Offline pre-deployment Jacobian & stand_zero stability gate for F1 100 Hz policies.

Catches overly aggressive high-frequency feedback gains (such as the 2026-12-10
5 Hz self-excitation caused by tight [2,12]/[0,10] ms + 2 ms LPF training) BEFORE
running the policy on the physical F1 robot.

Supports both ONNX (.onnx) and PyTorch (.pt) checkpoints, plus optional replay
stand_zero_joints.csv for standing oscillation gating.

Usage:
  python tools/check_policy_jacobian_gate.py --model <path/to/model.onnx_or_pt> \
      [--stand-csv <path/to/stand_zero_joints.csv>]
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid.f1_stage2_v3_spec import JACOBIAN_GATES  # noqa: E402


def _make_evaluator(model_path):
    path = Path(model_path).expanduser().resolve(strict=True)
    if path.suffix.lower() == '.onnx':
        import onnxruntime as ort
        sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name

        def eval_fn(obs_np):
            return sess.run([out_name], {in_name: obs_np.astype(np.float32)})[0][0]

        return eval_fn

    if path.suffix.lower() == '.pt':
        for optional in ('wandb', 'tensorboard', 'tensorboardX'):
            sys.modules.setdefault(optional, types.ModuleType(optional))
        tb = types.ModuleType('torch.utils.tensorboard')
        tb.SummaryWriter = object
        sys.modules.setdefault('torch.utils.tensorboard', tb)
        import torch
        from humanoid.algo.ppo.actor_critic_f1_equivariant import ActorCriticF1Equivariant

        saved = torch.load(str(path), map_location='cpu')
        ac = ActorCriticF1Equivariant(
            num_short_obs=47 * 5,
            num_proprio_obs=47,
            num_critic_obs=73 * 3,
            num_actions=12,
            mirror_commands_scale=[2.0, 2.0, 1.0],
            mirror_stand_threshold=0.05,
            in_channels=66,
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[768, 256, 128],
            init_noise_std=1.0,
        )
        ac.load_state_dict(saved['model_state_dict'], strict=True)
        ac.eval()

        def eval_fn(obs_np):
            with torch.no_grad():
                return ac.act_inference(torch.from_numpy(obs_np.astype(np.float32))).numpy()[0]

        return eval_fn

    raise ValueError(f'Unsupported model extension: {path.suffix}')


def evaluate_policy_jacobians(model_path):
    eval_fn = _make_evaluator(model_path)

    # Standing equilibrium obs: 66 identical frames (sin=0, cos=1, cmd=0)
    stand_slot = np.zeros(47, dtype=np.float32)
    stand_slot[1] = 1.0
    stand_obs = np.tile(stand_slot, (66, 1))

    # Walking equilibrium obs: vx=0.4 (scaled x2 -> 0.8), cycle=0.7 s, stride 20 ms
    t_hist = np.arange(-65, 1) * 0.02
    walk_obs = np.zeros((66, 47), dtype=np.float32)
    walk_obs[:, 0] = np.sin(2.0 * np.pi * t_hist / 0.7)
    walk_obs[:, 1] = np.cos(2.0 * np.pi * t_hist / 0.7)
    walk_obs[:, 2] = 0.4 * 2.0

    def deriv(base_obs, cols, eps, n_hist):
        xp = base_obs.copy()
        xm = base_obs.copy()
        for c in cols:
            xp[-n_hist:, c] += eps
            xm[-n_hist:, c] -= eps
        return (eval_fn(xp.reshape(1, 3102)) - eval_fn(xm.reshape(1, 3102))) / (2.0 * eps)

    def group_impulse_norm(base_obs, cols, eps):
        J = [deriv(base_obs, (c,), eps, 1) for c in cols]
        return float(np.linalg.norm(np.array(J)))

    stand_d_lap_d_dq_lap = float(deriv(stand_obs, (21, 27), 0.05, 3)[4])
    stand_d_lap_d_q_lap = float(deriv(stand_obs, (9, 15), 0.02, 5)[4])
    stand_d_lhp_d_gy = float(deriv(stand_obs, (42,), 0.2, 5)[0])
    walk_d_lhp_d_gy = float(deriv(walk_obs, (42,), 0.2, 5)[0])
    walk_d_lap_d_dq_lap = float(deriv(walk_obs, (21, 27), 0.05, 3)[4])
    walk_d_lap_d_q_lap = float(deriv(walk_obs, (9, 15), 0.02, 5)[4])
    stand_impulse_ang_vel = group_impulse_norm(stand_obs, range(41, 44), 0.1)
    walk_impulse_ang_vel = group_impulse_norm(walk_obs, range(41, 44), 0.1)

    return {
        'stand_d_lap_d_dq_lap': stand_d_lap_d_dq_lap,
        'stand_abs_d_lap_d_dq_lap': abs(stand_d_lap_d_dq_lap),
        'stand_d_lap_d_q_lap': stand_d_lap_d_q_lap,
        'stand_d_lhp_d_gy': stand_d_lhp_d_gy,
        'walk_d_lhp_d_gy': walk_d_lhp_d_gy,
        'walk_d_lap_d_dq_lap': walk_d_lap_d_dq_lap,
        'walk_d_lap_d_q_lap': walk_d_lap_d_q_lap,
        'stand_impulse_ang_vel_norm': stand_impulse_ang_vel,
        'walk_impulse_ang_vel_norm': walk_impulse_ang_vel,
    }


def evaluate_stand_zero_csv(csv_path):
    rows = [r for r in csv.DictReader(Path(csv_path).open('r', encoding='utf-8'))
            if float(r['time_s']) >= 0.5]
    if not rows:
        raise ValueError('No rows with time_s >= 0.5 in stand_zero CSV')

    def pp_sd(col):
        vals = [float(r[col]) for r in rows]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))
        return max(vals) - min(vals), sd

    lap_des_pp, _ = pp_sd('left_ankle_pitch_joint_des')
    _, lap_tau_sd = pp_sd('left_ankle_pitch_joint_torque_nm')
    pitch_pp, _ = pp_sd('base_pitch')
    return {
        'sim_stand_zero_lap_des_pp_deg': lap_des_pp,
        'sim_stand_zero_lap_tau_sd_nm': lap_tau_sd,
        'sim_stand_zero_pitch_pp_deg': pitch_pp,
    }


def check_gates(metrics, stand_metrics=None, gates=JACOBIAN_GATES):
    checks = [
        ('stand_abs_d_lap_d_dq_lap', metrics['stand_abs_d_lap_d_dq_lap'], '<=', gates['stand_abs_d_lap_d_dq_lap_max']),
        ('walk_d_lhp_d_gy', metrics['walk_d_lhp_d_gy'], '<=', gates['walk_d_lhp_d_gy_max']),
        ('stand_impulse_ang_vel_norm', metrics['stand_impulse_ang_vel_norm'], '<=', gates['stand_impulse_ang_vel_norm_max']),
        ('walk_impulse_ang_vel_norm', metrics['walk_impulse_ang_vel_norm'], '<=', gates['walk_impulse_ang_vel_norm_max']),
    ]
    if stand_metrics:
        checks.extend([
            ('sim_stand_zero_lap_des_pp_deg', stand_metrics['sim_stand_zero_lap_des_pp_deg'], '<=', gates['sim_stand_zero_lap_des_pp_deg_max']),
            ('sim_stand_zero_lap_tau_sd_nm', stand_metrics['sim_stand_zero_lap_tau_sd_nm'], '<=', gates['sim_stand_zero_lap_tau_sd_nm_max']),
        ])
    results = []
    all_pass = True
    for name, val, op, limit in checks:
        ok = val <= limit
        all_pass = all_pass and ok
        results.append({'metric': name, 'value': round(val, 4), 'op': op, 'limit': limit, 'pass': ok})
    return all_pass, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Path to .onnx or .pt policy checkpoint')
    parser.add_argument('--stand-csv', default=None, help='Optional stand_zero_joints.csv from train-lag replay')
    parser.add_argument('--json-out', default=None, help='Optional JSON report output path')
    args = parser.parse_args()

    metrics = evaluate_policy_jacobians(args.model)
    stand_metrics = evaluate_stand_zero_csv(args.stand_csv) if args.stand_csv else None
    passed, checks = check_gates(metrics, stand_metrics)

    report = {
        'model': str(Path(args.model).resolve()),
        'passed': passed,
        'checks': checks,
        'metrics': {k: round(v, 4) for k, v in metrics.items()},
        'stand_metrics': {k: round(v, 4) for k, v in stand_metrics.items()} if stand_metrics else None,
    }
    print(f'=== JACOBIAN & STABILITY GATE: {"PASS" if passed else "FAIL"} ({Path(args.model).name}) ===')
    for c in checks:
        tag = 'PASS' if c['pass'] else 'FAIL'
        print(f'  [{tag}] {c["metric"]:32s}: {c["value"]:8.4f} {c["op"]} {c["limit"]}')
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    raise SystemExit(0 if passed else 2)


if __name__ == '__main__':
    main()
