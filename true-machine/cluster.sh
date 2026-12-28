#!/usr/bin/env bash
# Local helper, only ssh/scp. Prepare the remote workspace and venv once before running.
set -euo pipefail
umask 077
root=${TRUE_MACHINE_ROOT:?set TRUE_MACHINE_ROOT to the shared workspace path}
[[ "$root" =~ ^(/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*)+$ ]] || exit 2
read -r -a hosts <<< "${H20_SSH_HOSTS:?set H20_SSH_HOSTS to four space-separated SSH aliases}"
[[ ${#hosts[@]} == 4 ]] || exit 2
for target in "${hosts[@]}"; do
    [[ "$target" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || exit 2
done
controller=${hosts[0]}
run=${1:?unique job name required}
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
repeats=${REPEATS:-1}
[[ "$repeats" =~ ^([1-9]|10)$ ]] || exit 2
host=${CONTROLLER_IP:-$(ssh -G "$controller" | awk '$1=="hostname"{print $2}')}
[[ "$host" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || exit 2
out=$(cd "$(dirname "$0")" && pwd -P)/runs/$run
test ! -e "$out" || exit 2
mkdir -p "$out"
for n in 0 1 2 3; do
    ssh "${hosts[n]}" "test -x $root/env/gpu/bin/python && test -f $root/src/true-machine/launch.sh && nvidia-smi --query-gpu=uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits" >"$out/node-$n.csv"
    awk -F, '$2 !~ /NVIDIA H20/ || $3+0>1024 || $4+0>5 {exit 1} END {if(NR!=8)exit 1}' "$out/node-$n.csv"
done
[[ $(cut -d, -f1 "$out"/node-*.csv | sort -u | wc -l) -eq 32 ]] || exit 1
ssh "$controller" "umask 077; mkdir $root/jobs/$run"
script="$root/src/true-machine/launch.sh"
ssh "$controller" "bash $script $run control --host $host --repeats $repeats" &
pids=("$!")
for n in 0 1 2 3; do
    ssh "${hosts[n]}" "bash $script $run $n" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if [[ $status != 0 ]]; then
    echo "Check $root/jobs/$run/*.log on the shared volume" >&2
    exit 1
fi
# Only completed, generated test data. Never copy the handshake key, models or caches.
scp "$controller:$root/jobs/$run/*.json" "$controller:$root/jobs/$run/gpu-*.csv" "$out/"
echo "$out"
