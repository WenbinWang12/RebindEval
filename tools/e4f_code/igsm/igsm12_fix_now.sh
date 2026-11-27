#!/bin/bash
# A800, iGSM 1.2B: rescore every failed curve job with
# surface_eval_scale_opfix.py (legacy checker raise at sol_op < n_op scored as incorrect; completed steps are kept),
# then write E1_ANALYSIS (final + AUC) and E1_ANALYSIS/MATCHED (G2 at matched fit).
R=/home/wenbin/Muon_reasoning
V=$R/scripts/rr_surface_v5_scale_20261024
G=$R/reports/RR_SURFACE_V5_SCALE_20261024/1.2b
PY=/home/wenbin/Muon_reasoning/venv/bin/python
LOG=$G/LAUNCH.log
REST=20,30,45,70,100,150,220,320,460
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export WANDB_MODE=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
say() { echo "$(date '+%F %T') $*" >> $LOG; }
free_gpu() {
  for g in 0 1 2 3; do
    [ "$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1024 ] || continue
    flock -n /tmp/rr_surface_gpu$g.lock true && { echo $g; return; }
  done
}
# rescoring starts at once on idle GPUs (the chain's last curve job may still run); analyses wait for "curves complete"
cd $V
for cell in $(grep "curve scoring failed" $LOG | awk '{print $6}' | sort -u); do
  C=$(grep -l "\"id\": \"$cell\"" $G/lr/CAMPAIGN.json $G/lr_ext/CAMPAIGN.json $G/e1/CAMPAIGN.json | head -1)
  until g=$(free_gpu); [ -n "$g" ]; do sleep 60; done
  say "rescoring curve steps of $cell on gpu$g with surface_eval_scale_opfix.py"
  ( CUDA_VISIBLE_DEVICES=$g flock -n /tmp/rr_surface_gpu$g.lock $PY -I surface_eval_scale_opfix.py --campaign $C --cell $cell \
      --delete-weights --steps $REST >> $G/curves/lane_opfix_$g.log 2>&1; say "opfix rescoring $cell finished (rc $?)" ) &
  sleep 90
done
wait
until grep -q "curves complete" $LOG; do sleep 60; done
cd /tmp
CS="--campaign $G/lr/CAMPAIGN.json --campaign $G/lr_ext/CAMPAIGN.json --campaign $G/e1/CAMPAIGN.json"
$PY -I $V/analyze_e1.py $CS --out $G/E1_ANALYSIS/curves > $G/E1_ANALYSIS.log 2>&1 && \
  $PY -I $V/scale_e1_analyze.py $CS --curves $G/E1_ANALYSIS/curves/curves_long.csv --decision $G/decision/LR_DECISION.json \
      --out $G/E1_ANALYSIS >> $G/E1_ANALYSIS.log 2>&1
rc=$?; say "E1_ANALYSIS written (rc $rc)"
$PY -I $V/scale_matched.py $CS --curves $G/E1_ANALYSIS/curves/curves_long.csv --decision $G/decision/LR_DECISION.json \
    --out $G/E1_ANALYSIS/MATCHED > $G/E1_ANALYSIS/MATCHED.log 2>&1
rc=$?; say "E1_ANALYSIS/MATCHED written (rc $rc)"
