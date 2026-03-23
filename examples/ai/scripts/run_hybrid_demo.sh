#!/usr/bin/env bash
set -euo pipefail

build_dir="${1:-./build}"
python_bin="${2:-./.venv/bin/python}"

if [[ ! -f output/ai/slab_surrogate/best_checkpoint.pt || ! -f output/ai/slab_family_dataset/dataset_metadata.json || ! -f output/ai/slab_family_dataset_ood/dataset_metadata.json ]]; then
  ./examples/ai/scripts/run_ai_demo.sh "${build_dir}" "${python_bin}"
fi
"${python_bin}" examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_demo.json
"${python_bin}" examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_ood_probe.json
"${python_bin}" examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train.json
"${python_bin}" examples/ai/scripts/evaluate_hybrid_model.py --config examples/ai/configs/slab_hybrid_eval.json
"${python_bin}" examples/ai/scripts/train_surrogate.py --config examples/ai/configs/slab_surrogate_train_limited.json
"${python_bin}" examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train_limited.json
"${python_bin}" examples/ai/scripts/evaluate_hybrid_model.py --config examples/ai/configs/slab_hybrid_eval_limited.json
"${python_bin}" examples/ai/scripts/run_hybrid_ablation.py --config examples/ai/configs/slab_hybrid_ablation_limited.json
"${python_bin}" examples/ai/scripts/run_hybrid_inverse_design.py --config examples/ai/configs/slab_hybrid_inverse_design_demo.json --build-dir "${build_dir}"
