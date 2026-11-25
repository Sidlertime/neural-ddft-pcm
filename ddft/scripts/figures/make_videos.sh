#!/bin/bash
# Render the profile videos of the talk from the final evaluations (experiments/final.yaml).
# Run from neural-ddft-pcm/ddft after scripts/reproduce/evaluate.py; needs ffmpeg. Output folder: $1 (default results/videos).
set -e
OUT=${1:-results/videos}; mkdir -p "$OUT"
D=../data/lj_data; E=results/final/eval; S=scripts/figures
O='#eb6834'; B='#2a78d6'; G='#1a9e77'; K='#8a8a8a'
# MD vs PCM-only vs end-to-end (report method), 3a
python $S/video_runs.py --md $D/ref_3a_full_langevin_01/avg_2000 --label 3a --out "$OUT/md_pcm_e2e_3a.mp4" --runs \
  "$E/baseline/3a_full:PCM only:$O" "$E/T1/3a_full_min/3a_full:end-to-end (hybrid):$B"
# unseen gausin1: 3a-only vs joint end-to-end model
python $S/video_runs.py --md $D/ref_gausin1_trueT_langevin_01/avg_500 --label "gausin1 (unseen)" --out "$OUT/md_pcm_joint_gausin1.mp4" --runs \
  "$E/baseline/gausin1_trueT:PCM only:$O" "$E/T1/3a_full_min/gausin1_trueT:end-to-end, 3a only:$B" \
  "$E/T1/joint4_full_min/gausin1_trueT:end-to-end, joint 4:$G"
# 3a: end-to-end vs force labels vs mixed loss
python $S/video_runs.py --md $D/ref_3a_full_langevin_01/avg_2000 --label 3a --out "$OUT/md_pcm_models_3a.mp4" --runs \
  "$E/baseline/3a_full:PCM only:$O" "$E/T1/3a_full_min/3a_full:end-to-end:$K" \
  "$E/T2/3a_full_labels_inverted_min/3a_full:inverted labels:$B" "$E/T3/3a_full_mixed_inverted_lw1e-2/3a_full:mixed (labels + solver):$G"
# current and force split of the end-to-end model, 3a
python $S/video_flux_split.py --md $D/ref_3a_full_langevin_01/avg_2000 --pcm $E/baseline/3a_full \
  --hybrid $E/T1/3a_full_min/3a_full --out "$OUT/flux_split_3a.mp4"
