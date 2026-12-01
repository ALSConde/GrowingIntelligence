#!/bin/bash
# Ablações de budget_per_step e need_signal (3 seeds, paralelismo via jobs no shell).
#   bash run_abl_budget_need.sh             -> roda budget e need
#   bash run_abl_budget_need.sh budget      -> roda só budget_per_step
#   bash run_abl_budget_need.sh need        -> roda só need_signal
# Variáveis de ambiente:
#   DATASET=cifar100                      dataset alvo (padrão: cifar100)
#   ARCH=rwe_att                          arquitetura (padrão: rwe_att)
#   STRATEGY=lwf                          estratégia (padrão: lwf)
#   SEEDS="1 2 3"                         seeds executadas (padrão: 1 2 3)
#   BUDGETS="0.02 0.05 0.10 0.25"         valores de --budget_per_step
#   NEED_SIGNALS="usage uniform"          valores de --need_signal
#   PAR=2                                 experimentos simultâneos (padrão: 1)
#   EXTRA=""                              flags extras repassadas ao final de cada comando
#   DRY=1                                 só imprime os comandos sem executar
# Estágios: budget need

DATASET=${DATASET:-cifar100}
ARCH=${ARCH:-rwe_att}
STRATEGY=${STRATEGY:-lwf}
SEEDS=${SEEDS:-"1 2 3"}
BUDGETS=${BUDGETS:-"0.02 0.05 0.10 0.25"}
NEED_SIGNALS=${NEED_SIGNALS:-"usage uniform"}
PAR=${PAR:-1}
EXTRA=${EXTRA:-""}

PIDS=()
FAIL=0

wait_slot() {
  while [ "${#PIDS[@]}" -ge "$PAR" ]; do
    local next_pids=()
    for pid in "${PIDS[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        next_pids+=("$pid")
      else
        wait "$pid" || FAIL=1
      fi
    done
    PIDS=("${next_pids[@]}")
    [ "${#PIDS[@]}" -ge "$PAR" ] && sleep 0.2
  done
}

flush_jobs() {
  for pid in "${PIDS[@]}"; do
    wait "$pid" || FAIL=1
  done
  PIDS=()
  if [ "$FAIL" -ne 0 ]; then
    echo "ERRO: um ou mais processos falharam." >&2
    exit 1
  fi
}

run_job() {
  echo "+ $*"
  if [ -z "$DRY" ]; then
    if [ "$PAR" -le 1 ]; then
      "$@" || exit 1
    else
      wait_slot
      "$@" &
      PIDS+=("$!")
    fi
  fi
}

stage_budget() {
  for b in $BUDGETS; do
    run_job python src/run_experiment.py \
      --dataset "$DATASET" \
      --arch "$ARCH" \
      --strategy "$STRATEGY" \
      --seeds $SEEDS \
      --budget_per_step "$b" \
      --out_dir "results/${DATASET}/${ARCH}_${STRATEGY}_b${b}" \
      $EXTRA
  done
  flush_jobs
}

stage_need() {
  for n in $NEED_SIGNALS; do
    run_job python src/run_experiment.py \
      --dataset "$DATASET" \
      --arch "$ARCH" \
      --strategy "$STRATEGY" \
      --seeds $SEEDS \
      --need_signal "$n" \
      --out_dir "results/${DATASET}/${ARCH}_${STRATEGY}_${n}" \
      $EXTRA
  done
  flush_jobs
}

STAGES=${*:-budget need}
for s in $STAGES; do
  if declare -f "stage_$s" > /dev/null; then
    echo "##### estágio: $s"
    "stage_$s"
  else
    echo "ERRO: estágio desconhecido '$s'" >&2
    exit 1
  fi
done