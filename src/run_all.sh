#!/bin/bash
# Matriz de experimentos na receita v2 (Split CIFAR-100, 10 seeds, retomada automática).
#   bash run_all_v2.sh              -> todos os estágios, em ordem
#   bash run_all_v2.sh we fixed     -> só os estágios listados
# Variáveis de ambiente:
#   DATASET=mnist         Split MNIST (MLP) em vez de CIFAR-100; os estágios abl_guard/abl_proto não se aplicam
#   EXTRA="--epochs 60 --width_mult 1.5"   flags para TODOS os runs (o que o sweep do joint decidir);
#                         as flags de cada estágio (ex.: a largura do `matched`) têm prioridade
#   PAR=4                 execuções simultâneas na mesma GPU (cada uma = 1 seed de 1 configuração)
#   PAR_DER=2             idem para os estágios der/orth (DER é bem mais pesado; padrão: min(PAR,2))
#   DRY=1                 só imprime os comandos
#   SMOKE=1               dados sintéticos (teste do fluxo; pastas terminam em _smoke)
# Estágios: we fixed matched joint der orth abl_lr abl_guard abl_proto
DATASET=${DATASET:-cifar100}   # cifar100 | mnist
if [ "$DATASET" = "mnist" ]; then       # Split MNIST: só MLP (as partes CNN/embedding/memória de slots não existem)
  A_WE="mwe mwe_att"; A_FIX="mlp mlp_att"; WE_PLAIN=mwe; WE_ATT=mwe_att; FAM_PLAIN=mlp; FAM_ATT=mlp_att
  NCLS=10; DER_BB="--backbone mlp"; MATCH_ARCH_FLAGS=""
else
  A_WE="rwe rwe_att"; A_FIX="rcnn rcnn_att"; WE_PLAIN=rwe; WE_ATT=rwe_att; FAM_PLAIN=rcnn; FAM_ATT=rcnn_att
  NCLS=100; DER_BB="--backbone res"; MATCH_ARCH_FLAGS="--pool gap --emb_dim 128"
fi
STRATS=${STRATS:-"naive ewc si lwf lwm er agem"}   # pode ser restringido, ex.: STRATS="lwf"
EXTRA=${EXTRA:-""}
SFX=""
if [ -n "$SMOKE" ]; then EXTRA="$EXTRA --smoke"; SFX="_smoke"; fi

PAR=${PAR:-1}
PAR_DER=${PAR_DER:-$(( PAR < 2 ? PAR : 2 ))}

run() { echo "+ python $*"; if [ -z "$DRY" ]; then python "$@" || exit 1; fi; }
# $EXTRA vem ANTES dos argumentos do estágio: em argparse vale a última ocorrência
matrix() { run src/run_matrix.py --dataset $DATASET $EXTRA "$@" --parallel $CUR_PAR; }
CUR_PAR=$PAR

# largura da CNN fixa que iguala o nº FINAL de parâmetros do WE (receita v2: pool gap + emb 128)
width_for() {  # $1 = família (rcnn|rcnn_att)  $2 = diretório de resultados do WE
  if [ -n "$DRY" ]; then echo "<largura_$1>"; return; fi
  python src/match_width.py --results "$2" --family $1 --n_classes $NCLS $MATCH_ARCH_FLAGS \
    | sed -n 's/.*--width_mult \([0-9.]*\).*/\1/p'
}

stage_we()      { matrix --archs $A_WE --strategies $STRATS; }
stage_fixed()   { matrix --archs $A_FIX --strategies $STRATS; }
stage_matched() {  # precisa do estágio we pronto (usa os parâmetros finais do LwF)
  W=$(width_for $FAM_PLAIN results/$DATASET/${WE_PLAIN}_lwf_v2$SFX)
  WA=$(width_for $FAM_ATT results/$DATASET/${WE_ATT}_lwf_v2$SFX)
  echo "# larguras: $FAM_PLAIN=$W  $FAM_ATT=$WA"
  if [ -z "$DRY" ] && { [ -z "$W" ] || [ -z "$WA" ]; }; then
    echo "ERRO: não consegui calcular as larguras (rode o estágio 'we' antes)"; exit 1
  fi
  matrix --archs $FAM_PLAIN --strategies $STRATS --width_mult $W  --tag_suffix _matched
  matrix --archs $FAM_ATT   --strategies $STRATS --width_mult $WA --tag_suffix _matched
}
stage_joint()   { matrix --archs $A_FIX --strategies joint; }
stage_der() {      # referências COM replay (100 exemplares/classe, como ER/A-GEM)
  CUR_PAR=$PAR_DER
  matrix --strategies der orth_der $DER_BB
  matrix --strategies der orth_der $DER_BB --extra_prune
}
stage_orth() {     # checagens do Orth-DER: memória do artigo (20/classe) e variante reescalada
  CUR_PAR=$PAR_DER
  matrix --strategies der orth_der $DER_BB --extra_prune --mem_per_class 20 --tag_suffix _mem20
  matrix --strategies orth_der $DER_BB --extra_prune --orth_reduce norm
}
stage_abl_lr() {   # decaimento de LR por geração + controle sem expansão (por etapa)
  for f in 0.9 0.7 0.5; do
    matrix --archs $WE_ATT  --strategies lwf er --lr_decay $f
    matrix --archs $FAM_ATT --strategies lwf er --lr_decay $f --lr_decay_on step
  done
}
stage_abl_guard() {  # proteção da memória de slots
  if [ "$DATASET" = "mnist" ]; then echo "(não se aplica ao MNIST: a memória de slots é só das arquiteturas residuais)"; return; fi
  for g in none importance projection; do
    matrix --archs rwe_att --strategies lwf er --mem_guard $g --tag_suffix _guard$g
  done
  matrix --archs rwe_att --strategies lwf er --att_mem_gain 4 --tag_suffix _gain4
  matrix --archs rwe_att --strategies lwf er --mem_mode append --mem_guard none --tag_suffix _append
}
stage_abl_proto() {  # protótipos sem compensação de deriva (as duas cabeças já saem em todo run)
  if [ "$DATASET" = "mnist" ]; then echo "(não se aplica ao MNIST: o classificador de protótipos é só das arquiteturas residuais)"; return; fi
  matrix --archs rwe_att --strategies naive lwf er --no_proto_sdc --tag_suffix _nosdc
}

STAGES=${@:-we fixed matched joint der orth abl_lr abl_guard abl_proto}
for s in $STAGES; do echo "##### estágio: $s"; CUR_PAR=$PAR; stage_$s; done
echo "Resumo: python summarize.py results/$DATASET/${WE_ATT}_lwf_v2 results/$DATASET/${FAM_ATT}_lwf_v2_matched --baseline results/$DATASET/${FAM_ATT}_lwf_v2_matched"
