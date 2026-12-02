#!/bin/bash
# Varredura da receita no treino conjunto (limite superior). Uma mudança por vez; 3 seeds cada.
# CIFAR-100:  bash sweep_joint.sh [ARCH]                  (padrão rcnn_att) ; depois: python report_joint.py
# MNIST:      DATASET=mnist bash sweep_joint.sh [ARCH]    (padrão mlp_att)  ; depois: python report_joint.py results/sweep_joint_mnist
# Variáveis: SWEEP_EXTRA="..." (flags extras em todos os runs, ex.: "--smoke --epochs 1 --device cpu"), OUT=pasta
DATASET=${DATASET:-cifar100}
SEEDS="1 2 3"
if [ "$DATASET" = "mnist" ]; then
  ARCH=${1:-mlp_att}; OUT=${OUT:-results/sweep_joint_mnist}
else
  ARCH=${1:-rcnn_att}; OUT=${OUT:-results/sweep_joint}
fi
run() {  # nome, args...
  name=$1; shift
  python src/run_experiment.py --dataset $DATASET --arch $ARCH --strategy joint --seeds $SEEDS \
      --quiet --out_dir $OUT/$name "$@" $SWEEP_EXTRA || exit 1
}
if [ "$DATASET" = "mnist" ]; then
  # no MLP a receita v2 = cosseno + AdamW + atenção de slots + embedding fixo de 128 (protótipos); GAP é só da CNN
  run 0_legacy            --recipe legacy
  run 1_cosine            --recipe legacy --lr_schedule cosine
  run 2_v2                --recipe v2
  run 3_v2_30ep           --recipe v2 --epochs 30
  run 4_v2_30ep_wide      --recipe v2 --epochs 30 --width_mult 1.5
  run 5_v2_30ep_ls        --recipe v2 --epochs 30 --label_smoothing 0.1
  # controles: atenção legada (chaves da memória cruas; instável no MLP) e MLP sem atenção
  run 6_v2_append         --recipe v2 --mem_mode append --mem_guard none
  run 7_v2_sem_atencao    --recipe v2 --arch mlp
  run 8_v2_sem_embedding  --recipe v2 --emb_dim 0 --classifier linear
else
  run 0_legacy            --recipe legacy
  run 1_cosine            --recipe legacy --lr_schedule cosine
  run 2_cosine_60ep       --recipe legacy --lr_schedule cosine --epochs 60
  run 3_cosine_gap        --recipe legacy --lr_schedule cosine --pool gap
  run 4_cosine_gap_wd     --recipe legacy --lr_schedule cosine --pool gap --weight_decay 0.01
  run 5_v2                --recipe v2
  run 6_v2_60ep           --recipe v2 --epochs 60
  run 7_v2_60ep_wide      --recipe v2 --epochs 60 --width_mult 1.5
  run 8_v2_60ep_ls        --recipe v2 --epochs 60 --label_smoothing 0.1
fi
