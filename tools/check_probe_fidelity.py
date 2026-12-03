"""Fail if the probe copy drifted from the deployment limiter sources.

Compares, byte for byte, every function that defines the limiter rule between
  dcu_driver_module/src/ankle_transmission.cc  (original)
  tools/ankle_limit_probe/src/ankle_transmission.cc  (probe copy)
and requires ankle_kinematics.cc/.h to be copied verbatim. The only allowed
differences are the binary LoadModel replacement and the two mechanical header
edits documented in make_probe.py.

Usage:
  python tools/check_probe_fidelity.py --deploy-src ../../../../1_deploy_F1_weilai/src/module/dcu_driver_module
"""
import argparse
import hashlib
import sys
from pathlib import Path

PROBE = Path(__file__).resolve().parent / 'ankle_limit_probe'
FUNCTIONS = ('AnkleTargetLimiter::AnkleTargetLimiter', 'AnkleTargetLimiter::Supports',
             'AnkleTargetLimiter::Limit', 'MatchesTarget', 'LookupError', 'Lookup')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def function_body(source, signature):
    start = source.find(signature)
    if start < 0:
        raise SystemExit(f'function not found: {signature}')
    brace = source.find('{', start)
    if brace < 0:
        raise SystemExit(f'no body for: {signature}')
    depth = 0
    for index in range(brace, len(source)):
        char = source[index]
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return source[start:index + 1]
    raise SystemExit(f'unbalanced braces for: {signature}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--deploy-src',
                        default=str(Path('../../../../1_deploy_F1_weilai/src/module/dcu_driver_module')))
    args = parser.parse_args()
    deploy = Path(args.deploy_src).resolve(strict=True)

    original_cc = (deploy / 'src/ankle_transmission.cc').read_text(encoding='utf-8')
    probe_cc = (PROBE / 'src/ankle_transmission.cc').read_text(encoding='utf-8')
    problems = []
    for signature in FUNCTIONS:
        try:
            left = function_body(original_cc, signature)
            right = function_body(probe_cc, signature)
        except SystemExit as error:
            problems.append(str(error))
            continue
        if left != right:
            problems.append(f'function body drifted: {signature}')

    for relative in ('src/ankle_kinematics.cc',):
        if sha256(deploy / relative) != sha256(PROBE / relative):
            problems.append(f'not copied verbatim: {relative}')

    deploy_header = (deploy / 'include/dcu_driver_module/ankle_kinematics.h').read_text(encoding='utf-8')
    probe_header = (PROBE / 'include/dcu_driver_module/ankle_kinematics.h').read_text(encoding='utf-8')
    if deploy_header != probe_header:
        problems.append('ankle_kinematics.h differs from the deployment header')

    probe_transmission_header = (PROBE / 'include/dcu_driver_module/ankle_transmission.h').read_text(encoding='utf-8')
    deploy_transmission_header = (deploy / 'include/dcu_driver_module/ankle_transmission.h').read_text(encoding='utf-8')
    expected = deploy_transmission_header.replace(' private:\n  bool Supports',
                                                  ' public:\n  bool Supports', 1)
    if probe_transmission_header != expected:
        problems.append('ankle_transmission.h changed beyond making Supports public')

    if problems:
        print('[fidelity] FAIL')
        for problem in problems:
            print('  -', problem)
        return 1
    print('[fidelity] OK: limiter functions, kinematics and header edits are exact')
    return 0


if __name__ == '__main__':
    sys.exit(main())