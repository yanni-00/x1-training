#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra \
  -I"$here/include" \
  "$here/src/ankle_kinematics.cc" "$here/src/ankle_transmission.cc" "$here/src/main.cc" \
  -o "$here/ankle_limit_probe"
echo "[probe] built $here/ankle_limit_probe"
