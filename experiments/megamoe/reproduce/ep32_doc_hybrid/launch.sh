#!/usr/bin/env bash
# Invoke independently on each of four qualified/reserved nodes. No SSH/queue/kill.
set -euo pipefail
node="${1:?node rank0..3}"; output="${2:?new shared absolute RUN directory}"
[[ "$node" =~ ^[0-3]$ && "$output" = /* ]]
: "${EP32_SOURCE:?frozen source}"
: "${EP32_BUILD:?verified private build/venv}"
: "${EP32_CANN_ENV:?CANN9.2.0 set_env.sh}"
: "${EP32_FRAMEWORK_PYTHON:?base framework Python}"
: "${EP32_HOSTS:?four comma-separated IPv4 addresses in rank order}"
: "${EP32_PORT:?unused master TCP port; next port also unused}"
: "${SHMEM_ROOT:?pinned SDK}"
[[ "$EP32_PORT" =~ ^[0-9]+$ ]] && ((EP32_PORT >= 1024 && EP32_PORT < 65535))
IFS=, read -r -a hosts <<< "$EP32_HOSTS"
[[ "${#hosts[@]}" == 4 ]]
tools="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$EP32_CANN_ENV"
source "$tools/recipe.sh"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE HCCL_SOCKET_IFNAME
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_IF_IP="${hosts[$node]}" MASTER_ADDR="${hosts[0]}"
export GLOO_SOCKET_IFNAME
GLOO_SOCKET_IFNAME=$(ip -o -4 addr | awk -v h="$HCCL_IF_IP" 'index($4,h"/")==1 {sub(/@.*/,"",$2);print $2;exit}')
test -n "$GLOO_SOCKET_IFNAME"
export HCCL_CONNECT_TIMEOUT=300 SHMEM_UDMA_CONNECT_TIMEOUT_MS=300000
export NODE_RANK="$node" DEEPEP_SHMEM_ENDPOINT="tcp://${MASTER_ADDR}:$((EP32_PORT + 1))"
export CONDA_PREFIX="$(dirname "$(dirname "$EP32_FRAMEWORK_PYTHON")")"
export LD_LIBRARY_PATH="$SHMEM_ROOT/lib:$(dirname "$(dirname "$EP32_FRAMEWORK_PYTHON")")/lib:${LD_LIBRARY_PATH:-}"
python="$EP32_BUILD/venv/bin/python"
test -x "$python"
mkdir -p -- "$output"
node_output="$output/node-$node"
mkdir -- "$node_output" # exclusive node reservation: no repeated RUN ID
trap 'rc=$?; printf "%s\n" "$rc" > "$node_output/exitcode"; exit "$rc"' EXIT
export ASCEND_PROCESS_LOG_PATH="$node_output/plog"
cd -- "$output"
"$python" -I "$tools/repro.py" identity --source "$EP32_SOURCE" --output "$node_output/launch-identity.json" > "$node_output/preflight.log" 2>&1
npu-smi info > "$node_output/npu-before.txt"
timeout --signal=TERM --kill-after=30s 1800 "$python" -I -m torch.distributed.run \
    --nnodes=4 --nproc-per-node=8 --node-rank="$node" \
    --master-addr="$MASTER_ADDR" --master-port="$EP32_PORT" --max-restarts=0 \
    "$tools/repro.py" run --source "$EP32_SOURCE" --output "$output" > "$node_output/torchrun.log" 2>&1
npu-smi info > "$node_output/npu-after.txt"
printf 'Node%s completed; retain logs and run offline verify after all four exits.\n' "$node"
