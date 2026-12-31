#!/usr/bin/env bash
# Launch one persistent role. All paths except CUDA and the base Python are on the job NAS.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
base=$(cd "$here/../.." && pwd -P)
cd "$base"
name=${1:?unique run name}
role=${2:?rank or control}
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ && "$role" =~ ^(control|[0-9]|1[01])$ ]]
job="$base/jobs/$name"
[[ -d "$job" && ! -e "$job/stop" ]]
shift 2
set -C
exec > "$job/$role.log" 2>&1
set +C
trap 'echo "$?" > "$job/$role.status"' EXIT
date -u
hostname
ref="${A100_REF:-$base/../llm-routing-a100-20261228}"
work="$base/cache/$role"
export MODEL="${MODEL:-$base/../main/models/Qwen3-235B-A22B}"
if [[ "${LIVE_WORKLOAD:-w1}" = w2 ]]; then
    unset W1_DATA
    export W2_DATA="${W2_DATA:-$base/data}"
    controller=w2_controller.py
else
    [[ "${LIVE_WORKLOAD:-w1}" = w1 ]]
    unset W2_DATA
    export W1_DATA="${W1_DATA:-$ref/single-window-20261229/kv1}"
    controller=w1_controller.py
fi
export HOME="$work/home" TMPDIR="$work/t" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$work/xdg" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=4
export PYTHONHASHSEED=0 PYTHONPATH="$here:$here/..:$base/connector:$base/deps"
export LLM_ROUTING_HBM_MIB=81920 LLM_ROUTING_GPU_KV_TOKENS=322816
mkdir -p "$TMPDIR" "$HOME" "$XDG_CACHE_HOME"
py="$ref/venv/bin/python"
if [[ "$role" == control ]]; then
    export CUDA_VISIBLE_DEVICES=""
    "$py" -B "$here/$controller" "$job" "$@"
    exit
fi
export CUDA_HOME=/usr/local/cuda-12.6 TORCH_CUDA_ARCH_LIST=8.0
export LD_LIBRARY_PATH="$CUDA_HOME/compat:${LD_LIBRARY_PATH:-}"
export PATH="$ref/venv/bin:$CUDA_HOME/bin:$PATH"
export CUDA_CACHE_PATH="$work/cuda" HF_HOME="$work/hf" MPLCONFIGDIR="$work/mpl"
export VLLM_CACHE_ROOT="$work/vllm" TRITON_CACHE_DIR="$work/triton" NUMBA_CACHE_DIR="$work/numba"
export TORCH_EXTENSIONS_DIR="$work/extensions" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export FLASHINFER_WORKSPACE_BASE="$work/fi"
# LMCache appends a UUID and a role name. Linux limits UNIX socket paths to 107 bytes.
export VLLM_RPC_BASE_PATH=$(mktemp -d /tmp/w1.XXXXXXXX)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ATTENTION_BACKEND=FLASHINFER
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 WANDB_DISABLED=true HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
export LMCACHE_TRACK_USAGE=false LMCACHE_INTERNAL_API_SERVER_ENABLED=False LMCACHE_LOG_LEVEL=WARNING
export LMCACHE_LOCAL_CPU=True LMCACHE_MAX_LOCAL_CPU_SIZE=64 LMCACHE_CHUNK_SIZE=256
unset VLLM_FRONTIER_CPU_PROBE_LOG_PATH
mkdir -p "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
if [[ ! -d "$work/fi" ]]; then cp -a "$ref/fi" "$work/fi"; fi
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version \
    --format=csv,noheader,nounits > "$job/gpu-$role.csv"
awk -F, '$3 !~ /A100-SXM4-80GB/ || $4+0!=81920 || $5+0>1024 || $6+0>5 {exit 1} END {if(NR!=8)exit 1}' "$job/gpu-$role.csv"
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ ! "$apps" =~ [0-9] ]]
"$py" -B "$here/worker.py" "$job" "$role"
