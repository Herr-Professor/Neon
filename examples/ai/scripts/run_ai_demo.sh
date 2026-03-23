#!/usr/bin/env bash
set -euo pipefail

build_dir="${1:-./build}"
python_bin="${2:-./.venv/bin/python}"

"${python_bin}" examples/ai/scripts/generate_dataset.py --config examples/ai/configs/slab_dataset_demo.json --build-dir "${build_dir}"
"${python_bin}" examples/ai/scripts/generate_dataset.py --config examples/ai/configs/slab_dataset_ood_probe.json --build-dir "${build_dir}"
"${python_bin}" examples/ai/scripts/train_surrogate.py --config examples/ai/configs/slab_surrogate_train.json
"${python_bin}" examples/ai/scripts/evaluate_surrogate.py --config examples/ai/configs/slab_surrogate_eval.json
"${python_bin}" examples/ai/scripts/run_inverse_design.py --config examples/ai/configs/slab_inverse_design_demo.json --build-dir "${build_dir}"
