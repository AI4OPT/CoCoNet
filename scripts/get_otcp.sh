#!/bin/bash
# OT-CP and OT-CP+ run the authors' own code. This fetches it at the commit the experiments used into
# third_party/OTCP (not part of this repository).
set -e
cd "$(dirname "$0")/.."
if [ ! -d third_party/OTCP ]; then
  git clone https://github.com/gauthierthurin/OTCP.git third_party/OTCP
fi
git -C third_party/OTCP checkout -q a0a991f
echo "third_party/OTCP at $(git -C third_party/OTCP rev-parse --short HEAD)"
