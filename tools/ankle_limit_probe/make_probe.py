"""Build the C++ ankle-limiter consistency probe from the deployment sources.

The probe exists to prove that the torch port in humanoid/f1_ankle_limit.py
matches the exact rule the real machine runs. It reuses the deployment code:

  * ankle_kinematics.h/.cc are copied VERBATIM.
  * ankle_transmission.cc is copied with exactly one change: the YAML
    ``LoadModel`` (which needs yaml-cpp) is replaced by a loader for the binary
    ``ankle_model.bin`` produced by tools/build_ankle_limit_table.py.  The binary
    loader keeps every ``Require`` validation of the original LoadModel
    (node residual, left/right mirror residual, IK-branch roundtrip).
  * ankle_transmission.h is copied with two mechanical edits: the Eigen include
    of transmission.h is dropped (unused there) and ``Supports`` is made public
    so the probe can report boolean agreement. ``Limit`` itself stays private,
    unchanged.

tools/check_probe_fidelity.py re-extracts the limiter functions from the
original files and fails if any of them drifted.

Usage:
  python tools/ankle_limit_probe/make_probe.py \
      --deploy-src ../../../../1_deploy_F1_weilai/src/module/dcu_driver_module \
      --out tools/ankle_limit_probe
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

LOADER = r'''
std::shared_ptr<const AnkleModel> LoadModel(const std::string& path) {
  const auto config_path=std::filesystem::absolute(path).lexically_normal();
  static std::mutex cache_mutex;
  static std::unordered_map<std::string,std::weak_ptr<const AnkleModel>> cache;
  std::lock_guard<std::mutex> lock(cache_mutex);
  if (auto shared=cache[config_path.string()].lock()) return shared;

  std::ifstream stream(config_path, std::ios::binary);
  Require(static_cast<bool>(stream), "Cannot open binary ankle model");
  auto read_doubles=[&](std::vector<double>& values, std::size_t count) {
    values.resize(count);
    stream.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(count*sizeof(double)));
    Require(static_cast<bool>(stream), "Truncated binary ankle model");
  };
  std::array<std::int32_t,2> dims{};
  stream.read(reinterpret_cast<char*>(dims.data()),
              static_cast<std::streamsize>(2*sizeof(std::int32_t)));
  Require(static_cast<bool>(stream), "Truncated binary ankle model header");
  auto model=std::make_shared<AnkleModel>();
  model->rows=static_cast<std::size_t>(dims[0]);
  model->columns=static_cast<std::size_t>(dims[1]);
  Require(dims[0]>=2 && dims[1]>=2, "Invalid ankle table dimensions");
  std::vector<double> geometry{};
  read_doubles(geometry,44);
  model->left=ankle::unpack(geometry.data(),22);
  {
    std::array<double,22> right_values{};
    std::copy(geometry.begin()+22,geometry.end(),right_values.begin());
    model->right=ankle::unpack(right_values.data(),22);
  }
  std::vector<double> origin_step{};
  read_doubles(origin_step,3);
  model->origin={origin_step[0],origin_step[1]};
  Require(Finite(model->origin), "Non-finite ankle table origin");
  model->step=origin_step[2];
  Require(std::isfinite(model->step) && model->step>0, "Invalid ankle step");
  std::vector<double> tolerances{};
  read_doubles(tolerances,5);
  model->node_tolerance=tolerances[0];
  model->inverse_motor_tolerance=tolerances[1];
  model->interpolation_tolerance=tolerances[2];
  model->roundtrip_tolerance=tolerances[3];
  model->epsilon=tolerances[4];
  for (double value: tolerances) Require(std::isfinite(value) && value>0,"Invalid ankle numerical setting");
  const auto count=model->rows*model->columns;
  std::vector<double> packed{};
  read_doubles(packed,count*2);
  model->table.resize(count);
  for (std::size_t index=0;index<count;++index) {
    const ankle::Vec2 q{packed[2*index],packed[2*index+1]};
    Require(Finite(q),"Non-finite ankle FK table value");
    const std::size_t i=index/model->columns,j=index%model->columns;
    const ankle::Vec2 m{model->origin[0]+static_cast<double>(i)*model->step,
                        model->origin[1]+static_cast<double>(j)*model->step};
    Require(Maximum(ankle::constraint_residual(model->right,q,m))<=model->node_tolerance,
            "Ankle FK table does not match configured physical geometry");
    const ankle::Vec2 left_q{q[0],-q[1]},left_m{-m[0],-m[1]};
    Require(Maximum(ankle::constraint_residual(model->left,left_q,left_m))<=model->node_tolerance,
            "Left/right mirror geometry does not match shared ankle FK table");
    const auto right_back=ankle::inverse_position(model->right,q);
    const auto left_back=ankle::inverse_position(model->left,left_q);
    Require(Maximum({right_back[0]-m[0],right_back[1]-m[1]})<model->inverse_motor_tolerance &&
            Maximum({left_back[0]-left_m[0],left_back[1]-left_m[1]})<model->inverse_motor_tolerance,
            "Ankle FK table node does not match current IK assembly branch");
    model->table[index]=q;
  }
  cache[config_path.string()]=model;
  return model;
}
'''

MAIN = r'''// Auto-generated by tools/ankle_limit_probe/make_probe.py - do not edit.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "dcu_driver_module/ankle_transmission.h"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: ankle_limit_probe model.bin cases.csv output.csv\n";
    return 2;
  }
  namespace ankle = xyber_x1_infer::dcu_driver_module::ankle;
  xyber_x1_infer::dcu_driver_module::AnkleTargetLimiter limiter(argv[1], 0.523599, 0.07);
  std::ifstream input(argv[2]);
  std::ofstream output(argv[3]);
  if (!input || !output) {
    std::cerr << "cannot open cases/output\n";
    return 2;
  }
  output << "id,side,in_pitch,in_roll,out_pitch,out_roll,supports_raw,supports_limited,changed\n";
  output << std::setprecision(17);
  std::string line;
  std::getline(input, line);  // header
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    std::stringstream row(line);
    std::string id_text, side_text, pitch_text, roll_text;
    std::getline(row, id_text, ',');
    std::getline(row, side_text, ',');
    std::getline(row, pitch_text, ',');
    std::getline(row, roll_text, ',');
    const int side = std::stoi(side_text);
    const bool left = side != 0;
    const ankle::Vec2 target{std::stod(pitch_text), std::stod(roll_text)};
    const ankle::Vec2 limited = limiter.Limit(target, left);
    const bool raw_supported = limiter.Supports(target, left);
    const bool limited_supported = limiter.Supports(limited, left);
    const bool changed = !(limited[0] == target[0] && limited[1] == target[1]);
    output << id_text << ',' << side << ','
           << target[0] << ',' << target[1] << ','
           << limited[0] << ',' << limited[1] << ','
           << (raw_supported ? 1 : 0) << ',' << (limited_supported ? 1 : 0) << ','
           << (changed ? 1 : 0) << '\n';
  }
  return 0;
}
'''

BUILD = r'''#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra \
  -I"$here/include" \
  "$here/src/ankle_kinematics.cc" "$here/src/ankle_transmission.cc" "$here/src/main.cc" \
  -o "$here/ankle_limit_probe"
echo "[probe] built $here/ankle_limit_probe"
'''


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def remove_function(source, signature):
    start = source.find(signature)
    if start < 0:
        raise SystemExit(f'function not found: {signature}')
    brace = source.find('{', start)
    depth = 0
    for index in range(brace, len(source)):
        if source[index] == '{':
            depth += 1
        elif source[index] == '}':
            depth -= 1
            if depth == 0:
                return source[:start] + source[index + 1:]
    raise SystemExit(f'unbalanced braces: {signature}')


def replace_load_model(source):
    # The YAML helpers are only used by the YAML LoadModel; the probe loader does
    # not need them, so they are dropped together with the function.
    source = remove_function(source, 'double Positive(const YAML::Node& node)')
    source = remove_function(source, 'ankle::Geometry ParseGeometry(const YAML::Node& node)')
    start = source.find('std::shared_ptr<const AnkleModel> LoadModel(')
    if start < 0:
        raise SystemExit('LoadModel definition not found in ankle_transmission.cc')
    end = source.find('const char* LookupError(', start)
    if end < 0:
        raise SystemExit('LookupError definition not found after LoadModel')
    return source[:start] + LOADER.strip() + '\n\n' + source[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--deploy-src',
                        default=str(Path('../../../../1_deploy_F1_weilai/src/module/dcu_driver_module')))
    parser.add_argument('--out', default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    deploy = Path(args.deploy_src).resolve(strict=True)
    out = Path(args.out).resolve()
    (out / 'include' / 'dcu_driver_module').mkdir(parents=True, exist_ok=True)
    (out / 'src').mkdir(parents=True, exist_ok=True)

    sources = {
        'ankle_kinematics.h': deploy / 'include/dcu_driver_module/ankle_kinematics.h',
        'ankle_transmission.h': deploy / 'include/dcu_driver_module/ankle_transmission.h',
        'transmission.h': deploy / 'include/dcu_driver_module/transmission.h',
        'ankle_kinematics.cc': deploy / 'src/ankle_kinematics.cc',
        'ankle_transmission.cc': deploy / 'src/ankle_transmission.cc',
    }
    manifest = {name: sha256(path) for name, path in sources.items()}

    kinematics_h = sources['ankle_kinematics.h'].read_text(encoding='utf-8')
    (out / 'include/ankle_kinematics_manifest.json').write_text(
        json.dumps({'ankle_kinematics.h': manifest['ankle_kinematics.h']}, indent=2) + '\n',
        encoding='utf-8')
    (out / 'include/dcu_driver_module/ankle_kinematics.h').write_text(kinematics_h, encoding='utf-8')
    (out / 'src/ankle_kinematics.cc').write_text(
        sources['ankle_kinematics.cc'].read_text(encoding='utf-8'), encoding='utf-8')

    transmission = sources['transmission.h'].read_text(encoding='utf-8')
    transmission = transmission.replace('#include <eigen3/Eigen/Dense>\n', '')
    (out / 'include/dcu_driver_module/transmission.h').write_text(transmission, encoding='utf-8')

    header = sources['ankle_transmission.h'].read_text(encoding='utf-8')
    header = header.replace(' private:\n  bool Supports',
                            ' public:\n  bool Supports', 1)
    (out / 'include/dcu_driver_module/ankle_transmission.h').write_text(header, encoding='utf-8')

    source = sources['ankle_transmission.cc'].read_text(encoding='utf-8')
    source = source.replace('#include "yaml-cpp/yaml.h"\n', '#include <fstream>\n#include <cstdint>\n')
    source = replace_load_model(source)
    (out / 'src/ankle_transmission.cc').write_text(source, encoding='utf-8')

    (out / 'src/main.cc').write_text(MAIN, encoding='utf-8')
    (out / 'build.sh').write_text(BUILD, encoding='utf-8')
    (out / 'manifest.json').write_text(json.dumps({
        'deploy_root': str(deploy),
        'original_sha256': manifest,
        'loader_replaced': True,
        'supports_made_public': True,
        'eigen_include_stripped': True,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'[probe] probe sources written to {out}', flush=True)
    for name, digest in manifest.items():
        print(f'[probe] {name} sha256={digest}', flush=True)


if __name__ == '__main__':
    main()