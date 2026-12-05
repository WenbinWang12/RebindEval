#!/bin/bash
# Compile the offset-32 (query depth 10-13) data with the unmodified generator, then audit it with the
# unmodified auditor. CPU only. Written 2026-12-06.
R=/home/wenbin/Muon_reasoning
D=$R/scripts/rr_vartrace_v3_harder_20261203
NEW=$R/data/rr_vartrace_v3_harder_d1013
PY=$R/venv/bin/python3
cd $D
for w in 0 1 2; do
  $PY -I vt3h_generate.py --world $w --rotation $w --seed 20261022 --family-offset 32 --out $NEW/w$w \
    > $NEW/gen_d1013_w$w.log 2> $NEW/gen_d1013_w$w.err || { echo "generate w$w failed" >> $NEW/compile.status; exit 1; }
  echo "generated w$w $(date '+%F %T')" >> $NEW/compile.status
done
for w in 0 1 2; do for r in anchor_cov perm_cov anchor_unc perm_unc; do
  $PY -I vt3_audit.py --data $NEW/w$w/$r > $NEW/audit_w${w}_$r.log 2>&1 || { echo "audit w$w/$r failed" >> $NEW/compile.status; exit 1; }
done; done
echo "ALL DONE $(date '+%F %T')" >> $NEW/compile.status
