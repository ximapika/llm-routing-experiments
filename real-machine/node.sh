#!/usr/bin/env bash
# Start a single role, with isolated caches. The enclosing launcher owns its timeout.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
[[ "$here" == "$root/src/true-machine" ]] || exit 2
job="$root/jobs/${1:?trial name required}"
role=${2:?rank or control}
[[ $1 =~ ^[a-zA-Z0-9_-]+$ && -d "$job" ]] || exit 2
shift 2
[[ $role == control || $role =~ ^[0-9]+$ ]] || exit 2
cd "$root"
work="$root/cache/$role"
export HOME="$work/home" TMPDIR="$work/t" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$work/xdg" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=5
mkdir -p "$TMPDIR" "$HOME" "$XDG_CACHE_HOME"
export PYTHONPATH="$root/src" LLM_ROUTING_HBM_MIB=97871 LLM_ROUTING_GPU_KV_TOKENS=629824
if [[ $role == control ]]; then
    export CUDA_VISIBLE_DEVICES=""
    exec "$root/env/gpu/bin/python" -B "$here/coordinator.py" "$job" "$@"
fi
export MODEL="${MODEL:-$root/model}"
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$root/env/gpu/bin:$CUDA_HOME/bin:$PATH"
export CUDA_CACHE_PATH="$work/cuda" HF_HOME="$work/hf" MPLCONFIGDIR="$work/mpl"
export VLLM_CACHE_ROOT="$work/vllm" TRITON_CACHE_DIR="$work/triton" NUMBA_CACHE_DIR="$work/numba"
export TORCH_EXTENSIONS_DIR="$work/extensions" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export FLASHINFER_WORKSPACE_BASE="$work/fi" VLLM_RPC_BASE_PATH="$TMPDIR"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ATTENTION_BACKEND=FLASHINFER
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 WANDB_DISABLED=true HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false GLOO_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
unset VLLM_FRONTIER_CPU_PROBE_LOG_PATH
mkdir -p "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
[[ -f "$MODEL/config.json" && -x "$root/env/gpu/bin/python" ]]
if [[ ! -d "$work/fi" && -d "$root/flashinfer-cache" ]]; then
    cp -a "$root/flashinfer-cache/." "$work/fi"
fi
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version \
    --format=csv,noheader,nounits >"$job/gpu-$role.csv"
awk -F, '$3 !~ /NVIDIA H20/ || $5+0>1024 || $6+0>5 {exit 1} END {if(NR!=8)exit 1}' "$job/gpu-$role.csv"
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
    echo "Compute process present, leaving GPUs untouched" >&2
    exit 1
fi
exec "$root/env/gpu/bin/python" -B "$here/worker.py" "$job" "$role"
