#!/bin/bash
# FeTrIL (extrator congelado após a etapa 0 + pseudo-features por translação + LinearSVC).
# Mesmo protocolo/seeds/ordem de classes dos demais métodos. Rode a partir da raiz do projeto:
#   bash src/run_fetril.sh                              # CIFAR-100, 10 seeds
#   EXTRA="--epochs 60 --width_mult 1.5" PAR=4 bash src/run_fetril.sh   # mesmas flags do run_all
#   VARIANTS=1 bash src/run_fetril.sh                   # + FeTrIL_fc, FeTrIL_rand, k=5, distância euclidiana
#   FIRSTHALF=1 bash src/run_fetril.sh                  # protocolo do artigo: 50 classes + 5 etapas de 10
#   DATASET=mnist bash src/run_fetril.sh                # Split MNIST (MLP)
#   SMOKE=1 DRY=1 ...                                   # teste do fluxo / só imprime os comandos
DATASET=${DATASET:-cifar100}
EXTRA=${EXTRA:-""}
PAR=${PAR:-2}
ARCH=rcnn; [ "$DATASET" = "mnist" ] && ARCH=mlp
if [ -n "$SMOKE" ]; then EXTRA="$EXTRA --smoke"; fi
if [ -n "$FIRSTHALF" ]; then EXTRA="$EXTRA --first_half --n_exp 6"; fi

run() { echo "+ python $*"; if [ -z "$DRY" ]; then python "$@" || exit 1; fi; }
matrix() { run src/run_matrix.py --dataset $DATASET $EXTRA "$@" --parallel $PAR; }

matrix --archs $ARCH --strategies fetril
if [ -n "$VARIANTS" ]; then
  matrix --archs $ARCH --strategies fetril --fetril_head fc
  matrix --archs $ARCH --strategies fetril --fetril_select rand
  matrix --archs $ARCH --strategies fetril --fetril_k 5
  matrix --archs $ARCH --strategies fetril --fetril_sim euclid
fi
