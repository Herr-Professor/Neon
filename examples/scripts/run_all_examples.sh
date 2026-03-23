#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <build-dir>"
  exit 1
fi

build_dir="$1"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/../.." && pwd)"

configs=(
  "${repo_dir}/examples/configs/case_a_homogeneous.json"
  "${repo_dir}/examples/configs/case_b_dielectric_slab.json"
  "${repo_dir}/examples/configs/case_c_resonant_cavity.json"
  "${repo_dir}/examples/configs/case_d_plasmonic_inclusion.json"
)

for config in "${configs[@]}"; do
  echo "Running ${config}"
  "${build_dir}/neon_run" --config "${config}"
done

