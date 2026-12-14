#!/bin/bash
# Launch one batch of model-family arm fits in parallel.
#
# Usage:
#   bash run_batch.sh "0" "nasc e14" "nb2d bp3r poisson gaussian" 1
#
# Arguments:
#   $1  seeds (space separated, quoted)
#   $2  datasets (space separated, quoted)
#   $3  arms (space separated, quoted)
#   $4  native_bp flag: 1 to add --native-bp to BP3R fits, 0 otherwise
#
# Each job writes its own log under logs/<dataset>_<arm>_seed<seed>.log.
# The script waits for all jobs and prints a summary with exit codes.
set -u

SEEDS=${1:-0}
DATASETS=${2:-"nasc e14"}
ARMS=${3:-"nb2d bp3r poisson gaussian"}
NATIVE_BP=${4:-1}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SUB=$(cd "${HERE}/.." && pwd)
PY=${PYTHON:-python3}

mkdir -p "${SUB}/logs"
pids=()
names=()

for seed in ${SEEDS}; do
  for ds in ${DATASETS}; do
    for arm in ${ARMS}; do
      log="${SUB}/logs/${ds}_${arm}_seed${seed}.log"
      extra=""
      if [ "${arm}" = "bp3r" ] && [ "${NATIVE_BP}" = "1" ]; then
        extra="--native-bp"
      fi
      echo "[launch] ${ds} ${arm} seed=${seed} log=${log}"
      CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
      OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} \
      NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-8} \
      BURSTKIN_NTHREADS=${BURSTKIN_NTHREADS:-8} \
        "${PY}" "${HERE}/run_arm.py" \
        --dataset "${ds}" --arm "${arm}" --seed "${seed}" --force ${extra} --device cpu \
        > "${log}" 2>&1 &
      pids+=("$!")
      names+=("${ds}_${arm}_seed${seed}")
    done
  done
done

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "[ok] ${names[$i]}"
  else
    code=$?
    echo "[FAIL ${code}] ${names[$i]}"
    status=1
  fi
done
exit ${status}
