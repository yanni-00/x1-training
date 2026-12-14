"""Local checks for the ankle workspace limiter (CPU float64, no Isaac Gym).

Run as ``python tests/test_ankle_limit.py`` or under pytest. The compiled C++
probe comparison is a separate server-side gate (tools/compare_limit_golden.py).
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid.f1_ankle_limit import (  # noqa: E402
    BOUNDARY_SEARCH_ITERATIONS,
    DEFAULT_MAP_DIR,
    SIDES,
    load_ankle_workspace,
)
from tools.build_ankle_limit_table import inverse_position as numpy_inverse  # noqa: E402

TWO_PI = 2.0 * np.pi
MARGIN = 0.07
JOINT_LIMIT = 0.523599


def _workspace():
    return load_ankle_workspace()


def test_provenance_refused_on_tamper():
    workspace = _workspace()
    tmp = Path(tempfile.mkdtemp())
    try:
        for item in Path(DEFAULT_MAP_DIR).iterdir():
            shutil.copy(item, tmp / item.name)
        npz = tmp / 'ankle_table_f1.npz'
        data = dict(np.load(npz))
        data['table'] = data['table'].copy()
        data['table'][0, 0, 0] += 1e-6
        np.savez(npz, **data)
        raised = False
        try:
            load_ankle_workspace(tmp)
        except ValueError:
            raised = True
        assert raised, 'tampered npz must be refused'
        return workspace
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_operating_points_supported():
    workspace = _workspace()
    for side in SIDES:
        for target in ((0.0, 0.0), (-0.20350064, 0.0), (-0.28649936, 0.0)):
            probe = torch.tensor([target], dtype=torch.float64)
            assert bool(workspace.supports(probe, side).all()), (side, target)


def test_nonfinite_and_zero_passthrough():
    workspace = _workspace()
    q = torch.tensor([[float('nan'), 0.1], [0.2, float('inf')], [0.0, 0.0],
                      [-0.0, -0.0]], dtype=torch.float64)
    for side in SIDES:
        out = workspace.limit(q, side)
        # C++ returns non-finite inputs unchanged, component by component.
        assert torch.isnan(out[0, 0]) and out[0, 1].item() == 0.1
        assert out[1, 0].item() == 0.2 and bool(torch.isinf(out[1, 1]))
        assert bool((out[2:] == 0).all())


def test_box_clamp_and_inside_targets():
    workspace = _workspace()
    safe = torch.tensor([[0.3, 0.2], [-0.20350064, 0.0], [0.1, -0.1]], dtype=torch.float64)
    edge = torch.tensor([[0.6, 0.0], [0.0, 0.6], [-0.6, 0.35]], dtype=torch.float64)
    for side in SIDES:
        limited_safe, info = workspace.limit_with_info(safe, side)
        # C++ early return: compliant targets are handed back bit-exactly.
        assert torch.equal(limited_safe, safe), side
        assert bool(info['early_return'].all()), side
        limited = workspace.limit(edge, side)
        radius = torch.hypot(limited[:, 0], limited[:, 1])
        assert bool((radius <= JOINT_LIMIT - MARGIN + 1e-9).all()), side
        # The projected point stays inside the workspace by construction.
        assert bool(workspace.supports(limited, side).all()), side


def test_compliant_grid_returns_bit_exact():
    workspace = _workspace()
    values = torch.linspace(-0.32, 0.32, 33, dtype=torch.float64)
    grid = torch.stack(torch.meshgrid(values, values, indexing='ij'), dim=-1).reshape(-1, 2)
    for side in SIDES:
        limited, info = workspace.limit_with_info(grid, side)
        early = info['early_return']
        # The C++ early return hands the raw target back bit-exactly (no ULP drift).
        assert bool(early.any()), side
        assert torch.equal(limited[early], grid[early]), side
        delta = (limited - grid).abs().amax(dim=-1)
        assert float(delta[early].max()) == 0.0, side
        # Interior targets far from the margin band are all early returns; a
        # supported target inside the margin band may still be projected inward.
        projected = delta > 1e-12
        assert bool((~projected[early]).all()), side
        assert bool(projected.any()), side


def test_margin_band_projection_is_counted():
    workspace = _workspace()
    # Along +pitch the workspace boundary is beyond the joint box; targets inside
    # the box but within margin_rad of the box edge are supported and projected.
    edge = torch.tensor([[0.5, 0.0], [-0.5, 0.0]], dtype=torch.float64)
    for side in SIDES:
        raw_supported = workspace.supports(edge, side)
        limited, info = workspace.limit_with_info(edge, side)
        delta = (limited - edge).abs().amax(dim=-1)
        assert bool(raw_supported.all()), side
        assert bool((delta > 1e-12).all()), side
        assert bool((~info['early_return']).all()), side


def test_mirror_equivariance():
    workspace = _workspace()
    generator = torch.Generator().manual_seed(5)
    q = (torch.rand(512, 2, generator=generator, dtype=torch.float64) - 0.5) * 1.2
    limited_left = workspace.limit(q, 'left')
    mirrored_right = workspace.limit(torch.stack((q[:, 0], -q[:, 1]), dim=-1), 'right')
    mirrored_right = torch.stack((mirrored_right[:, 0], -mirrored_right[:, 1]), dim=-1)
    assert torch.allclose(limited_left, mirrored_right, atol=1e-12, rtol=0), \
        (limited_left - mirrored_right).abs().max().item()


def test_support_is_radial_prefix():
    workspace = _workspace()
    directions = 256
    angles = torch.linspace(0, TWO_PI, directions + 1, dtype=torch.float64)[:-1]
    radii = torch.linspace(0.0, 0.75, 400, dtype=torch.float64)
    direction = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
    q = (direction[:, None, :] * radii[None, :, None]).reshape(-1, 2)
    for side in SIDES:
        support = workspace.supports(q, side).reshape(directions, -1)
        transitions = (support[:, 1:] & ~support[:, :-1]).sum().item()
        assert transitions == 0, f'{side}: {transitions} false->true flips along rays'


def test_ieee_remainder_matches_std_semantics():
    # std::remainder uses a half-to-even quotient; torch.round is half to even.
    values = np.array([2.5, -2.5, 3.5, -3.5, 7.1, -7.1], dtype=np.float64)
    torch_value = (torch.tensor(values) - 2.0 * torch.pi
                   * torch.round(torch.tensor(values) / (2.0 * torch.pi))).numpy()
    numpy_value = values - 2.0 * np.pi * np.round(values / (2.0 * np.pi))
    assert np.allclose(torch_value, numpy_value, atol=0.0, rtol=0.0)
    assert int(np.round(2.5)) == 2 and int(torch.round(torch.tensor(2.5)).item()) == 2
    assert int(np.round(3.5)) == 4 and int(torch.round(torch.tensor(3.5)).item()) == 4


def test_ik_matches_numpy_port():
    workspace = _workspace()
    generator = torch.Generator().manual_seed(7)
    q = (torch.rand(2000, 2, generator=generator, dtype=torch.float64) - 0.5) * 1.0
    for side in SIDES:
        motor_torch, ok_torch = workspace._inverse_position(side, q)
        geometry = workspace._geometry[side].cpu().numpy()
        motor_numpy, ok_numpy = numpy_inverse(geometry, q.cpu().numpy())
        assert np.array_equal(ok_torch.cpu().numpy(), ok_numpy)
        valid = ok_numpy
        assert np.allclose(motor_torch.cpu().numpy()[valid], motor_numpy[valid],
                           atol=1e-12, rtol=0), np.abs(
            motor_torch.cpu().numpy()[valid] - motor_numpy[valid]).max()


def test_true_boundary_not_clipped_by_margin():
    workspace = _workspace()
    q = torch.tensor([[0.2, 0.0], [0.0, 0.2], [-0.2, 0.05]], dtype=torch.float64)
    for side in SIDES:
        boundary = workspace.boundary_radius(q, side)
        radius = torch.hypot(q[:, 0], q[:, 1])
        assert bool((boundary > radius + MARGIN).all()), side
        # Interior supported targets therefore report a margin above the 0.07 rad
        # limiter band instead of a clipped floor.
        assert bool(((boundary - radius) > MARGIN).all()), side
        assert bool(workspace.supports(q, side).all()), side


def test_evaluation_trace_format():
    workspace = _workspace()
    q = torch.tensor([[0.6, 0.2], [-0.6, -0.2]], dtype=torch.float64)
    for side in SIDES:
        limited, info = workspace.limit_with_info(q, side)
        assert info['used_search'].shape == (2,)
        assert bool((info['boundary_radius'] >= 0).all())
        assert bool(info['supports_limited'].all())
        assert limited.shape == (2, 2)


def test_declared_delta_gate_devices():
    """The declaration gate is exercised on the server (needs Isaac Gym imports)."""
    try:
        import isaacgym  # noqa: F401
    except ImportError:
        print('[skip] declared-delta gate requires Isaac Gym (run on the training server)')
        return
    from humanoid.envs.f1.f1_stage2_ankle_limit_100hz import (
        assert_only_declared_deltas,
        stage2_configs,
    )
    from humanoid.f1_contract import CONFIG_ROOT, read_json, validate_identification
    from humanoid.envs.f1.f1_identified_forward_progress_100hz import identified_configs
    physical = validate_identification(read_json(CONFIG_ROOT / 'parameter_identification.json'))
    r14_cfg, r14_ppo = identified_configs(physical)
    for group in ('A', 'B'):
        cfg, ppo = stage2_configs(physical, group)
        assert_only_declared_deltas(r14_cfg, cfg, ppo, group, r14_ppo)


def main():
    tests = [(name, value) for name, value in sorted(globals().items())
             if name.startswith('test_') and callable(value)]
    for name, test in tests:
        test()
        print(f'[ok] {name}')
    print(f'[done] {len(tests)} checks passed')


if __name__ == '__main__':
    main()