#!/bin/bash
# 2026-11-25. Brings what E4F iGSM 520M needs from the A100 server to this container (Hugging Face is not reachable
# here). Needs a forwarded ssh agent. Never overwrites an existing file. Files are byte copies; paths recorded in the
# A100 campaign and data manifests stay valid through a path alias (/home/wenbin/Muon_reasoning -> the volume).
set -u
P=/WUrbane/Muon/Muon_reasoning
SRC=/home/wenbin/Muon_reasoning
H=wenbin@8.130.9.139
SSH="ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ConnectTimeout=20 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$P/env/ssh/known_hosts"
bash $P/env/setup_container.sh > /dev/null
mkdir -p /home/wenbin
[ -e $SRC ] || ln -s $P $SRC
ls -ld $SRC /research/nfs_liu_1736/wang.21020/Muon_reasoning | awk '{print $9, $10, $11}'
echo "$(date '+%F %T %Z') small files"
$SSH $H "cd $SRC && tar cf - --exclude=__pycache__ scripts/rr_e4f_igsm_20261121 scripts/rr_e4f_stage_tools_20261121 scripts/rr_surface_v5_scale_20261024 scripts/rr_surface_v4_e1s_20261021 scripts/rr_surface_v3_20261021 scripts/reeval_v2_20261020 scripts/review_eval_20261020 scripts/rr_surface_v1_20261020 Muon_Rare_Composition_Pilot_v1 iGSM_legacy_a1ed1d0 data/rr_surface_v4_E1s data/rr_surface_v3_SC_o20261022 data/rr_surface_v4_E1s_selection reports/RR_SURFACE_V5_SCALE_20261024/EXPECTED_SOURCES_520m.json reports/RR_SURFACE_V5_SCALE_20261024/520m/e1/CAMPAIGN.json reports/RR_SURFACE_V5_SCALE_20261024/520m/decision reports/RR_SURFACE_V4_E1S_20261021/DATA_AUDIT.json reports/RR_SURFACE_V4_E1S_20261021/STOP_EQUIV_adamw_c680.json reports/RR_SURFACE_V4_E1S_20261021/STOP_EQUIV_muon_k2_w030.json reports/RR_SURFACE_V4_E1S_20261021/STOP_EQUIV_muon_w045.json reports/RR_SURFACE_V4_E1S_20261021/STOP_EQUIV_muon_w100.json reports/RR_E4F_20261121/DESIGN_E4F.json reports/RR_E4F_20261121/REGISTRATION_E4F.json reports/RR_E4F_20261121/E4F_SHARES_a100.json" | tar xf - --skip-old-files -C $P
echo "small files rc=$? $(date '+%T')"
CH=$((400*1024*1024))
for m in adamw_520m_4 muon_520m_4; do
  d=$P/models/$m
  if [ -f "$d/model.safetensors" ]; then echo "$m: already here"; continue; fi
  mkdir -p "$d/.parts"
  $SSH $H "cd $SRC/models/$m && tar cf - --exclude=model.safetensors ." | tar xf - --skip-old-files -C "$d"
  size=$($SSH $H "stat -c %s $SRC/models/$m/model.safetensors")
  echo "$size" > "$d/.parts/SIZE"
  n=$(( (size + CH - 1) / CH ))
  echo "$m: size=$size parts=$n"
  for i in $(seq 0 $((n-1))); do
    (
      part=$d/.parts/part$(printf %02d "$i")
      if [ "$i" -lt $((n-1)) ]; then want=$CH; else want=$(( size - (n-1)*CH )); fi
      for try in 1 2 3 4 5 6; do
        $SSH $H "tail -c +$(( i*CH + 1 )) $SRC/models/$m/model.safetensors | head -c $CH" > "$part" 2>/dev/null
        [ "$(stat -c %s "$part")" = "$want" ] && exit 0
        sleep 3
      done
      echo "PART_FAILED $m $i"
    ) &
    sleep 1
  done
done
wait
rc=0
for m in adamw_520m_4 muon_520m_4; do
  d=$P/models/$m
  if [ -d "$d/.parts" ]; then
    cat "$d"/.parts/part?? > "$d/model.safetensors.tmp"
    got=$(stat -c %s "$d/model.safetensors.tmp"); want=$(cat "$d/.parts/SIZE")
    if [ "$got" = "$want" ]; then mv "$d/model.safetensors.tmp" "$d/model.safetensors"; rm -rf "$d/.parts"; else echo "$m: size $got != $want"; rc=1; continue; fi
  fi
  sum=$(sha256sum "$d/model.safetensors" | cut -c1-64)
  listed=$(grep -E "model\.safetensors" "$d/SHA256SUMS" 2>/dev/null | cut -c1-64)
  echo "$m: bytes $(stat -c %s "$d/model.safetensors") sha256 $sum listed-in-SHA256SUMS ${listed:-none}"
  if [ -n "$listed" ] && [ "$listed" != "$sum" ]; then rc=1; fi
done
if [ $rc = 0 ]; then echo "$(date '+%F %T %Z') PULL_OK"; else echo "$(date '+%F %T %Z') PULL_FAILED"; fi
