"""F1 ankle joint-target workspace limiter (training-side mirror of the deployment rule).

Ports, line for line, the C++ limiter used on the real machine:
  dcu_driver_module/src/ankle_transmission.cc   (LookupError / MatchesTarget / Limit)
  dcu_driver_module/src/ankle_kinematics.cc     (inverse_position / constraint_residual)
with geometry, FK table and tolerances taken from byte-identical copies of
  dcu_driver_module/cfg/ankle_f1.yaml + ankle_trans_f1_new.yaml
committed under ``configs/ankle_map/`` (hashes re-verified at load time).

Coordinate contract (identical to deployment):
  q = (pitch, roll) in the URDF joint frame of each ankle;
  the FK table stores the RIGHT frame; a left-foot lookup negates the motor
  pair before the table and negates the recovered roll afterwards.

The limiter works in float64 internally. Callers in the simulator pass float32
tensors; everything reported for acceptance is recomputed in float64 offline.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from humanoid.f1_contract import CONFIG_ROOT

TWO_PI = 2.0 * torch.pi
SIDES = ('left', 'right')
BOUNDARY_SEARCH_ITERATIONS = 12
DEFAULT_JOINT_LIMIT_RAD = 0.523599
DEFAULT_MARGIN_RAD = 0.07
DEFAULT_MAP_DIR = CONFIG_ROOT / 'ankle_map'

# Working-point checks run at load: neutral and the 005 default ankle pose.
LOAD_CHECK_TARGETS = ((0.0, 0.0), (-0.20350064, 0.0))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


class AnkleWorkspace:
    """Vectorised ``AnkleTargetLimiter`` over a batch of (pitch, roll) targets."""

    def __init__(self, rows, columns, origin, step, left_geometry, right_geometry,
                 table, tolerances, joint_limit_rad=DEFAULT_JOINT_LIMIT_RAD,
                 margin_rad=DEFAULT_MARGIN_RAD, device='cpu'):
        if int(rows) < 2 or int(columns) < 2:
            raise ValueError('Invalid ankle table dimensions')
        if not (np.isfinite(joint_limit_rad) and joint_limit_rad > 0):
            raise ValueError('Invalid ankle joint limit')
        if not (np.isfinite(margin_rad) and 0 <= margin_rad < joint_limit_rad):
            raise ValueError('Invalid ankle margin')
        self.device = torch.device(device)
        dtype = torch.float64
        self.dtype = dtype
        self.rows, self.columns = int(rows), int(columns)
        self.origin = torch.as_tensor(origin, dtype=dtype, device=self.device)
        self.step = torch.as_tensor(float(step), dtype=dtype, device=self.device)
        self.joint_limit = float(joint_limit_rad)
        self.margin = float(margin_rad)
        tolerances = dict(tolerances)
        table = np.asarray(table, dtype=np.float64)
        tolerances = {key: float(value) for key, value in tolerances.items()}
        self.node_tolerance = tolerances['node_length_tolerance_m']
        self.inverse_motor_tolerance = tolerances['inverse_motor_tolerance_rad']
        self.interpolation_tolerance = tolerances['interpolated_length_tolerance_m']
        self.roundtrip_tolerance = tolerances['joint_roundtrip_tolerance_rad']
        self.epsilon = tolerances['coordinate_epsilon']
        self._geometry = {
            'left': torch.as_tensor(left_geometry, dtype=dtype, device=self.device),
            'right': torch.as_tensor(right_geometry, dtype=dtype, device=self.device),
        }
        for side, geometry in self._geometry.items():
            if tuple(geometry.shape) != (2, 11) or not torch.isfinite(geometry).all():
                raise ValueError('Invalid ankle geometry for ' + side)
        # Branch fields, both branches at once: shapes (2,), (2, 3).
        self._radius = {s: g[:, 6] for s, g in self._geometry.items()}
        self._length = {s: g[:, 7] for s, g in self._geometry.items()}
        self._zero = {s: g[:, 8] for s, g in self._geometry.items()}
        self._sign = {s: g[:, 9] for s, g in self._geometry.items()}
        self._direction = {s: g[:, 10] for s, g in self._geometry.items()}
        self._motor = {s: g[:, 0:3] for s, g in self._geometry.items()}
        self._foot = {s: g[:, 3:6] for s, g in self._geometry.items()}
        table = torch.as_tensor(table, dtype=dtype, device=self.device)
        if tuple(table.shape) != (self.rows, self.columns, 2):
            raise ValueError('Ankle FK table shape does not match its dimensions')
        self.table = table
        self._table_flat = table.reshape(-1, 2).contiguous()
        self._last = torch.as_tensor([self.rows - 1, self.columns - 1],
                                     dtype=dtype, device=self.device)
        # Plain Python bound for the gather guard: never sync the GPU per lookup.
        self._last_max = float(max(self.rows - 1, self.columns - 1))

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def _rotate(foot, q):
        """Port of ankle_kinematics.cc rotate(); foot (2, 3), q (N, 2) -> (N, 2, 3)."""
        c5, s5 = torch.cos(q[:, 0]).unsqueeze(-1), torch.sin(q[:, 0]).unsqueeze(-1)
        c6, s6 = torch.cos(q[:, 1]).unsqueeze(-1), torch.sin(q[:, 1]).unsqueeze(-1)
        f0, f1, f2 = foot[:, 0].unsqueeze(0), foot[:, 1].unsqueeze(0), foot[:, 2].unsqueeze(0)
        y = c6 * f1 - s6 * f2
        z = s6 * f1 + c6 * f2
        return torch.stack((c5 * f0 + s5 * z, y, -s5 * f0 + c5 * z), dim=-1)

    def constraint_residual(self, side, q, motor):
        """Port of ankle_kinematics.cc constraint_residual(); q, motor (N, 2) -> (N, 2)."""
        geometry = self._geometry[side]
        p = self._rotate(geometry[:, 3:6], q)
        theta = geometry[:, 8] + geometry[:, 10] * motor
        d0 = p[..., 0] - geometry[:, 0]
        d1 = p[..., 1] - geometry[:, 1] + geometry[:, 6] * torch.sin(theta)
        d2 = p[..., 2] - geometry[:, 2] - geometry[:, 6] * torch.cos(theta)
        return torch.sqrt(d0 * d0 + d1 * d1 + d2 * d2) - geometry[:, 7]

    def _inverse_position(self, side, q):
        """Port of ankle_kinematics.cc inverse_position(); returns motor (N, 2), ok (N,)."""
        geometry = self._geometry[side]
        p = self._rotate(geometry[:, 3:6], q)
        dx = p[..., 0] - geometry[:, 0]
        dy = p[..., 1] - geometry[:, 1]
        dz = geometry[:, 2] - p[..., 2]
        radius = geometry[:, 6]
        a = 2.0 * radius * dy
        c = 2.0 * radius * dz
        rhs = (geometry[:, 7] ** 2 - dx * dx - dy * dy - dz * dz - radius ** 2)
        rho = torch.hypot(a, c)
        ok = rho > 1e-15
        safe_rho = torch.where(ok, rho, torch.ones_like(rho))
        argument = rhs / safe_rho
        ok = ok & (argument >= -1.0 - 1e-12) & (argument <= 1.0 + 1e-12)
        theta = torch.atan2(a, c) + geometry[:, 9] * torch.acos(argument.clamp(-1.0, 1.0))
        raw = (theta - geometry[:, 8]) / geometry[:, 10]
        # std::remainder: quotient rounded half to even; torch.remainder is floor-mod.
        motor = raw - TWO_PI * torch.round(raw / TWO_PI)
        return motor, ok.all(dim=-1)

    def _lookup(self, side, motor):
        """Port of ankle_transmission.cc LookupError(); returns q (N, 2), ok (N,)."""
        m = -motor if side == 'left' else motor
        u = (m - self.origin.unsqueeze(0)) / self.step
        ok = (u >= -self.epsilon).all(dim=-1) & (u <= self._last + self.epsilon).all(dim=-1)
        # Guard gather indices against non-finite lanes (masked out by ``ok``).
        u = torch.nan_to_num(u, nan=0.0, posinf=self._last_max,
                             neginf=0.0).clamp(min=0.0).minimum(self._last)
        base = torch.floor(u).clamp(max=self._last - 1.0).to(torch.long)
        fraction = u - base.to(self.dtype)
        i, j = base[:, 0], base[:, 1]
        index = i * self.columns + j
        a, b = fraction[:, 0], fraction[:, 1]
        weights = (((1 - a) * (1 - b))[:, None], (a * (1 - b))[:, None],
                   ((1 - a) * b)[:, None], (a * b)[:, None])
        nodes = (index, index + self.columns, index + 1, index + self.columns + 1)
        q = torch.zeros(motor.shape[0], 2, dtype=self.dtype, device=self.device)
        for weight, node in zip(weights, nodes):
            q = q + weight * self._table_flat[node]
        residual = self.constraint_residual('right', q, m).abs().amax(dim=-1)
        ok = ok & (residual <= self.interpolation_tolerance)
        if side == 'left':
            q = torch.stack((q[:, 0], -q[:, 1]), dim=-1)
        return q, ok

    # ------------------------------------------------------------------ supports
    def supports(self, q, side):
        """Port of AnkleTargetLimiter::Supports(); q (N, 2) -> (N,) bool."""
        q = q.to(dtype=self.dtype)
        finite = torch.isfinite(q).all(dim=-1)
        safe = torch.where(finite.unsqueeze(-1), q, torch.zeros_like(q))
        motor, ok_ik = self._inverse_position(side, safe)
        motor = torch.where(ok_ik.unsqueeze(-1), motor, torch.zeros_like(motor))
        recovered, ok_lookup = self._lookup(side, motor)
        roundtrip = (recovered - safe).abs().amax(dim=-1)
        return finite & ok_ik & ok_lookup & (roundtrip <= self.roundtrip_tolerance)

    # ------------------------------------------------------------------ limiter
    def limit_with_info(self, q, side):
        """Port of AnkleTargetLimiter::Limit(); returns limited (N, 2) and diagnostics."""
        q = q.to(dtype=self.dtype)
        finite = torch.isfinite(q).all(dim=-1)
        safe = torch.where(finite.unsqueeze(-1), q, torch.zeros_like(q))
        radius = torch.hypot(safe[:, 0], safe[:, 1])
        zero = radius == 0
        direction = safe / torch.where(zero, torch.ones_like(radius), radius).unsqueeze(-1)
        maximum = direction.abs().amax(dim=-1)

        def at_radius(r):
            return torch.stack((r * direction[:, 0], r * direction[:, 1]), dim=-1)

        # Zero-radius lanes are returned unchanged below; keep their arithmetic finite.
        maximum = torch.where(maximum > 0, maximum, torch.ones_like(maximum))
        box_radius = self.joint_limit / maximum
        end = torch.minimum(box_radius, radius + self.margin)
        supports_end = self.supports(at_radius(end), side)
        supports_raw = self.supports(safe, side)
        # C++ early return: a compliant raw target inside the margin band is handed
        # back unchanged (bit-exact); reproduce that branch explicitly so training
        # statistics never count rounding as a projection.
        early_return = supports_end & (radius + self.margin <= box_radius) & supports_raw
        search = ~supports_end
        inside = torch.zeros_like(end)
        for _ in range(BOUNDARY_SEARCH_ITERATIONS):
            mid = (inside + end) * 0.5
            support_mid = self.supports(at_radius(mid), side)
            inside = torch.where(search & support_mid, mid, inside)
            end = torch.where(search & ~support_mid, mid, end)
        end = torch.where(search, inside, end)

        limited_radius = torch.clamp(end - self.margin, min=0.0).minimum(radius)
        limited = at_radius(limited_radius)
        supports_limited = self.supports(limited, side)
        out = torch.where(supports_limited.unsqueeze(-1), limited, torch.zeros_like(limited))
        out = torch.where(early_return.unsqueeze(-1), q, out)
        out = torch.where((finite & ~zero).unsqueeze(-1), out, q)
        info = {
            'finite': finite,
            'zero': zero,
            'radius': radius,
            'boundary_radius': end,
            'used_search': search,
            'supports_end': supports_end,
            'supports_raw': supports_raw,
            'supports_limited': supports_limited,
            'early_return': early_return & finite & ~zero,
        }
        return out, info

    def limit(self, q, side):
        limited, _ = self.limit_with_info(q, side)
        return limited

    def boundary_radius(self, q, side, upper=1.5, iterations=16):
        """True workspace boundary along the ray from neutral through q.

        Independent of the joint box and of the configured margin (unlike
        ``limit_with_info()['boundary_radius']``, whose search end is capped at
        ``min(box, radius+margin)`` and therefore clips interior margins). Used
        for the feedback-margin evidence in replay.
        """
        q = q.to(dtype=self.dtype)
        finite = torch.isfinite(q).all(dim=-1)
        safe = torch.where(finite.unsqueeze(-1), q, torch.zeros_like(q))
        radius = torch.hypot(safe[:, 0], safe[:, 1])
        zero = radius == 0
        direction = safe / torch.where(zero, torch.ones_like(radius), radius).unsqueeze(-1)

        def at_radius(r):
            return torch.stack((r * direction[:, 0], r * direction[:, 1]), dim=-1)

        low = torch.zeros_like(radius)
        high = torch.full_like(radius, float(upper))
        high_supported = self.supports(at_radius(high), side)
        # Finite workspace expected; if the cap itself is supported the boundary
        # is reported at the cap (callers see margin >= upper/2 only as a floor).
        for _ in range(int(iterations)):
            mid = (low + high) * 0.5
            supported = self.supports(at_radius(mid), side) & ~high_supported
            low = torch.where(supported, mid, low)
            high = torch.where(supported, high, mid)
        boundary = torch.where(high_supported, torch.full_like(radius, float(upper)), low)
        return torch.where(finite & ~zero, boundary, torch.zeros_like(boundary))

    def limit_pair(self, q_left, q_right):
        """Limit both ankles; returns ((N, 2) left, (N, 2) right)."""
        return self.limit(q_left, 'left'), self.limit(q_right, 'right')

    def motor_margin(self, q, side):
        """Signed distance (rad) from actual ankle pose q to nearest FK table motor edge.

        Single closed-form IK pass (GPU-fast, no bisection). Positive inside the FK
        motor rectangle; negative if outside table bounds or IK-unreachable.
        """
        q = q.to(dtype=self.dtype)
        finite = torch.isfinite(q).all(dim=-1)
        safe = torch.where(finite.unsqueeze(-1), q, torch.zeros_like(q))
        motor, ok_ik = self._inverse_position(side, safe)
        m_tab = -motor if side == 'left' else motor
        hi = self.origin + self._last * self.step
        d_lo = m_tab - self.origin.unsqueeze(0)
        d_hi = hi.unsqueeze(0) - m_tab
        margin = torch.minimum(d_lo, d_hi).amin(dim=-1)
        valid = finite & ok_ik
        return torch.where(valid, margin, torch.full_like(margin, -self.joint_limit))


def load_ankle_workspace(directory=None, device='cpu', joint_limit_rad=None,
                         margin_rad=None, verify=True):
    """Load the committed map, re-verify hashes and assert the operating points."""
    directory = Path(directory) if directory is not None else Path(DEFAULT_MAP_DIR)
    provenance = json.loads((directory / 'provenance.json').read_text(encoding='utf-8'))
    npz_path = directory / 'ankle_table_f1.npz'
    if verify:
        digest = _sha256(npz_path)
        if digest != provenance['npz_sha256']:
            raise ValueError('Ankle table npz hash differs from the recorded provenance')
        for source in ('map_source', 'table_source'):
            entry = provenance[source]
            path = directory / Path(entry['path']).name
            if path.exists() and _sha256(path) != entry['sha256']:
                raise ValueError(f'Ankle {source} yaml hash differs from the recorded provenance')
    with np.load(npz_path) as data:
        workspace = AnkleWorkspace(
            rows=int(data['rows']), columns=int(data['columns']),
            origin=np.asarray(data['origin'], dtype=np.float64),
            step=float(data['step']),
            left_geometry=np.asarray(data['left_geometry'], dtype=np.float64),
            right_geometry=np.asarray(data['right_geometry'], dtype=np.float64),
            table=np.asarray(data['table'], dtype=np.float64),
            tolerances={key: float(data[key]) for key in (
                'node_length_tolerance_m', 'inverse_motor_tolerance_rad',
                'interpolated_length_tolerance_m', 'joint_roundtrip_tolerance_rad',
                'coordinate_epsilon')},
            joint_limit_rad=(DEFAULT_JOINT_LIMIT_RAD if joint_limit_rad is None else joint_limit_rad),
            margin_rad=(DEFAULT_MARGIN_RAD if margin_rad is None else margin_rad),
            device=device)
    for side in SIDES:
        for target in LOAD_CHECK_TARGETS:
            probe = torch.tensor([target], dtype=torch.float64, device=workspace.device)
            if not bool(workspace.supports(probe, side).all()):
                raise ValueError(f'Ankle target {target} unsupported on {side} map; '
                                 'refusing to train against a stale map')
    return workspace