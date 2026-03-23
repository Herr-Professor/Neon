#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <build-dir> <config.json>"
  exit 1
fi

build_dir="$1"
config_path="$2"

"${build_dir}/neon_run" --config "${config_path}"

