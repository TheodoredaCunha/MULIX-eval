#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_bin="${MULIX_PYTHON:-/venv/main/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    python_bin=$(command -v python3)
fi
script=evaluate_retrieval.py
check='import sys; sys.path.insert(0, "mulix"); from classify import MuLiX; from transformers import EncodecModel'
if [[ "${1:-}" == "--clap" ]]; then
    shift
    script=evaluate_clap.py
    check='from transformers import ClapModel, ClapProcessor'
elif [[ ! -f mulix/requirements.txt || ! -f mulix/model.safetensors ]]; then
    echo "Download MuLiX first (see README.md, New SSH server)." >&2
    exit 1
fi

export PYTHONPATH="$PWD/.mulix-packages${PYTHONPATH:+:$PYTHONPATH}"
check_model() {
    "$python_bin" -c "$check"
}

if ! diagnostic=$(check_model 2>&1); then
    if [[ "$diagnostic" != *"operator torchvision::nms does not exist"* ]] ||
       [[ "$("$python_bin" -c 'import torch; print(torch.__version__)')" != "2.8.0+cu128" ]]; then
        echo "$diagnostic" >&2
        exit 1
    fi
    echo "Installing torchvision for PyTorch 2.8.0 + CUDA 12.8 in .mulix-packages/"
    "$python_bin" -m pip install --no-deps --upgrade --target .mulix-packages \
        --index-url https://download.pytorch.org/whl/cu128 torchvision==0.23.0+cu128
    check_model
fi
exec "$python_bin" "$script" "$@"
