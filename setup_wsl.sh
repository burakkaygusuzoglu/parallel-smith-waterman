#!/bin/bash
# One-time setup on Ubuntu / WSL2: compilers, MPI, plotting, and nvcc in ./.venv
set -e
cd "$(dirname "$0")"
sudo apt-get update
sudo apt-get install -y build-essential openmpi-bin libopenmpi-dev time git \
     python3-matplotlib python3-numpy python3-venv
export PATH=$PATH:/usr/lib/wsl/lib
if nvidia-smi; then
    python3 -m venv .venv
    .venv/bin/pip install nvidia-cuda-nvcc==13.5.79.post1 nvidia-cuda-runtime nvidia-cuda-crt
    dir=$(dirname "$(find "$PWD/.venv" -path '*bin/nvcc' | head -1)")
    echo "export PATH=\$PATH:/usr/lib/wsl/lib:\"$dir\"" > env.sh
    source env.sh
    nvcc --version
else
    echo "No NVIDIA driver visible: only the CPU versions will be built"
fi
echo "setup finished"
