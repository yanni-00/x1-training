"""Bug-fixed pairwise stride consistency & pitch FFT judge for F1 100 Hz replays.

Fixes the two unit bugs found in earlier judge_metrics.py:
  1. base_yaw in *_joints.csv is in degrees (-180..180); converted to radians
     before cos/sin projection (with automatic unit check).
  2. base_pitch in *_joints.csv is already in degrees; no duplicate *180/pi
     scaling, and reports the true 0.7-1.0 Hz band peak alongside 0.84 Hz.

Supports both forward_only_joints.csv and walk_lateral_turn_stop_25s_joints.csv
(automatically selects steady pure-forward segment t >= t_fwd_start + 1.0 s).
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def _angles_are_degrees(rows) -> bool:
    max_yaw = max(abs(float(r['base_yaw'])) for r in rows)
    max_pitch = max(abs(float(r['base_pitch'])) for r in rows)
    return max_yaw > 6.5 or max_pitch > 1.5


def _select_steady_forward(rows, settle_s=1.0):
    fwd = [
        r for r in rows
        if float(r.get('cmd_x', 0.4)) > 0.3
        and abs(float(r.get('cmd_y', 0.0))) < 0.01
        and abs(float(r.get('cmd_yaw', 0.0))) < 0.01
    ]
    if not fwd:
        fwd = rows
    t0 = float(fwd[0]['time_s'])
    return [r for r in fwd if float(r['time_s']) >= t0 + settle_s]


def _yaw_rad(row, is_deg: bool) -> float:
    val = float(row['base_yaw'])
    return math.radians(val) if is_deg else val


def _double_ankle_fwd(row, side: str, is_deg: bool) -> float:
    other = 'r' if side == 'l' else 'l'
    yaw = _yaw_rad(row, is_deg)
    dx = float(row[f'foot_x_{side}']) - float(row[f'foot_x_{other}'])
    dy = float(row[f'foot_y_{side}']) - float(row[f'foot_y_{other}'])
    return math.cos(yaw) * dx + math.sin(yaw) * dy


def _swings_for_side(rows, side: str, is_deg: bool, off_n=5.0, min_frames=5):
    swings = []
    in_air = False
    start = 0
    stance_seen = 0
    for i, row in enumerate(rows):
        fz = float(row[f'foot_fz_{side}'])
        if not in_air:
            if fz >= off_n:
                stance_seen += 1
            elif stance_seen >= 5:
                in_air = True
                start = i
        else:
            if fz >= off_n:
                in_air = False
                stance_seen = 0
                dur = i - start
                if dur >= min_frames:
                    peak_sep = max(_double_ankle_fwd(rows[j], side, is_deg) for j in range(start, i))
                    y0 = _yaw_rad(rows[start], is_deg)
                    dx = float(rows[i][f'foot_x_{side}']) - float(rows[start][f'foot_x_{side}'])
                    dy = float(rows[i][f'foot_y_{side}']) - float(rows[start][f'foot_y_{side}'])
                    adv = math.cos(y0) * dx + math.sin(y0) * dy
                    swings.append((start, peak_sep, adv, dur))
    return swings


def _pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _pitch_fft_deg(steady_rows, is_deg: bool, fs=100.0):
    vals = np.asarray([float(r['base_pitch']) for r in steady_rows], dtype=float)
    if not is_deg:
        vals = np.rad2deg(vals)
    if len(vals) < 200:
        return None, None, None, None, None
    x = vals - vals.mean()
    n = len(x)
    spec = np.abs(np.fft.rfft(x)) * 2.0 / n
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= 0.7) & (freqs <= 1.0)
    if not band.any():
        return None, None, None, round(float(vals.mean()), 3), round(float(vals.std()), 3)
    idx = int(np.argmax(spec[band]))
    band_amp = float(spec[band][idx])
    band_freq = float(freqs[band][idx])
    i084 = int(np.argmin(np.abs(freqs - 0.84)))
    amp084 = float(spec[i084])
    return (
        round(amp084, 4),
        round(band_amp, 4),
        round(band_freq, 3),
        round(float(vals.mean()), 3),
        round(float(vals.std()), 3),
    )


def evaluate_csv(csv_path: Path) -> dict:
    rows = list(csv.DictReader(csv_path.open(encoding='utf-8', newline='')))
    is_deg = _angles_are_degrees(rows)
    steady = _select_steady_forward(rows, settle_s=1.0)
    vx = np.asarray([float(r['base_vel_x']) for r in steady], dtype=float)
    report = {
        'csv': str(csv_path.resolve()),
        'angles_unit_detected': 'deg' if is_deg else 'rad',
        'steady_rows': len(steady),
        'vx_mean': round(float(vx.mean()), 4),
        'vx_std': round(float(vx.std()), 4),
    }
    for side in ('l', 'r'):
        swings = _swings_for_side(steady, side, is_deg)
        last = swings[-9:]
        peaks = [s[1] for s in last]
        advs = [s[2] for s in last]
        report[f'double_ankle_peak_mean_cm_{side}'] = round(float(np.mean(peaks)) * 100.0, 2) if peaks else None
        report[f'double_ankle_peak_std_cm_{side}'] = round(float(np.std(peaks, ddof=1)) * 100.0, 2) if len(peaks) >= 2 else None
        report[f'foot_adv_mean_cm_{side}'] = round(float(np.mean(advs)) * 100.0, 2) if advs else None
        report[f'foot_adv_std_cm_{side}'] = round(float(np.std(advs, ddof=1)) * 100.0, 2) if len(advs) >= 2 else None
        report[f'adjacent_step_r_{side}'] = round(_pearson(peaks[:-1], peaks[1:]), 3) if len(peaks) >= 3 else None
        report[f'swings_{side}'] = len(swings)

    a084, band, freq, p_mean, p_std = _pitch_fft_deg(steady, is_deg)
    report['pitch_mean_deg'] = p_mean
    report['pitch_std_deg'] = p_std
    report['pitch_084_amp_deg'] = a084
    report['pitch_band_07_10_amp_deg'] = band
    report['pitch_band_07_10_peak_hz'] = freq
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--json-out', required=True)
    args = parser.parse_args()
    report = evaluate_csv(Path(args.csv))
    Path(args.json_out).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
