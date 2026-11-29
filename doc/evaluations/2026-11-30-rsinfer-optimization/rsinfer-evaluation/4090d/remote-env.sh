root_dir=/root/autodl-tmp/rsinfer-ab
cd "$root_dir"
export CUDA_HOME="$root_dir/venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$root_dir/venv/bin:$CUDA_HOME/bin:/root/miniconda3/bin:$PATH"
export CPATH="$CUDA_HOME/include"
export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
export TORCH_EXTENSIONS_DIR="$root_dir/torch-extensions"
export FLASHINFER_WORKSPACE_BASE="$root_dir"
export PYTHONPATH="$root_dir/base/engine:$root_dir/base"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MAX_JOBS=4 HF_HUB_OFFLINE=1

export LIBRARY_PATH="$CUDA_HOME/lib"
