#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CARD=2
RUN=/root/zhang/pspkv-mixed-opt-$(date +%Y%m%d-%H%M%S)
PREVIOUS=/root/zhang/pspkv-mixed-int8-cube-20261123/assets/libpspkv-mixed-cube-pair-fixed.so
PHASE=all
OPT=all
PREVIOUS_OPT=none
ROUNDS=3
MODEL_SPLITS=
PREFILL_WRITER=legacy
OUT=32
SHAPES=1x512,1x32768,8x512,8x32768
VARIANTS=native,previous_fp16,previous_int8,optimized_fp16,optimized_int8
BUILD=true
CONTAINER=
while [[ $# -gt 0 ]]; do
  case "$1" in
    --card) CARD=$2; shift 2 ;;
    --run-dir) RUN=$2; shift 2 ;;
    --previous-library) PREVIOUS=$2; shift 2 ;;
    --phase) PHASE=$2; shift 2 ;;
    --optimization) OPT=$2; shift 2 ;;
    --previous-optimization) PREVIOUS_OPT=$2; shift 2 ;;
    --rounds) ROUNDS=$2; shift 2 ;;
    --model-splits) MODEL_SPLITS=$2; shift 2 ;;
    --prefill-writer) PREFILL_WRITER=$2; shift 2 ;;
    --output-tokens) OUT=$2; shift 2 ;;
    --shapes) SHAPES=$2; shift 2 ;;
    --variants) VARIANTS=$2; shift 2 ;;
    --skip-build) BUILD=false; shift ;;
    --container) CONTAINER=$2; shift 2 ;;
    *) echo "Usage: $0 [--card N] [--run-dir DIR] [--phase all|build|verify|kernel|model|summary] [--optimization all|certificate|controls|pipeline|cast] [--skip-build]" >&2; exit 2 ;;
  esac
done
[[ $CARD =~ ^[0-9]+$ && $ROUNDS =~ ^[1-9][0-9]*$ && $OUT =~ ^[1-9][0-9]*$ && -f $PREVIOUS ]] || exit 2
case "$PHASE" in all|build|verify|kernel|model|summary) ;; *) exit 2 ;; esac
case "$OPT" in all|certificate|controls|pipeline|cast|rows|adaptive|rows_adaptive|query|rows_query|pmax|rows_pmax|codec|stream|resident|stream_resident|dual|dual_resident|deep|dual_trace|deep_trace|vscale|vscale_trace|vscale_warm|vscale_warm_trace|group2|group2_serial|group2_events|group2_pack|group2_pipe|group2_batch|group2_batch_events|group2_direct|group2_direct_batch|group2_direct_pipe|group2_compact|group2_direct_compact|group2_exchange|group2_direct_exchange|group4|group4_prefetch|group4_rect|group4_events|group4_pbridge|group4_restore|group4_bridge_restore|group4_resident|group4_softmax|group4_softmax_bridge|group4_softmax_resident|group4_guard|group4_command|group4_fused|group4_banks|group4_banks_events|group4_ring|group4_ring_events|group4_value|group4_banks_value|group4_banks_events_value|group4_ring_value|group4_ring_events_value|group4_banks_pipe|group4_banks_pipe_value|group4_ring_pipe_value|group4_exchange|group4_exchange_value|group4_exchange_banks_value|group4_exchange_banks_events_value|group4_exchange_ring_value|group4_exchange_banks_pipe_value|group4_exchange_ring_pipe_value|group4_cert_q|group4_cert_p|group4_cert_qp|group4_binary_q|group4_binary_p|group4_binary_qp|group4_binary_qp_plain|group4_chunk_softmax|group4_chunk|group4_chunk_cert|group4_chunk_binary|group4_chunk_plain|group4_fixed2|group4_vscale_batch|group4_fixed2_vscale_batch|group4_fixed2_chunk|group4_unity|group4_fixed2_unity|group4_vscale_batch_unity|group4_fixed2_vscale_batch_unity|group4_wait_trace|group4_wait_fenced|group4_p_proven|group4_p_proven_trace|group4_score2|group4_score2_trace|group4_score2_p_proven|group4_score2_p_proven_trace|group4_p_pipeline|group4_p_pipeline_proven|group4_p_pipeline_trace|group4_p_pipeline_proven_trace|group4_p_pipeline_bridge|group4_p_pipeline_l1|group4_p_pipeline_batch|group4_p_pipeline_l1_batch|group4_p_pipeline_l1_batch_trace|group4_p_pipeline_l1_static|group4_p_pipeline_l1_static_batch|group4_q_publish|group4_q_publish_row_bounds|group4_q_publish_row_bounds_trace|group4_q_publish_row_bounds_q_batch|group4_q_publish_row_bounds_q_batch_trace|group4_q_double_buffer|group4_q_double_buffer_trace|group4_kv_lookahead|group4_kv_lookahead_trace|group4_p_direct_publish|group4_p_direct_publish_trace|group4_q_publish_row_bounds_packed_v) ;; *) exit 2 ;; esac
case "$PREVIOUS_OPT" in none|all|certificate|controls|pipeline|cast|rows|adaptive|rows_adaptive|query|rows_query|pmax|rows_pmax|codec|stream|resident|stream_resident|dual|dual_resident|deep|dual_trace|deep_trace|vscale|vscale_trace|vscale_warm|vscale_warm_trace|group2|group2_serial|group2_events|group2_pack|group2_pipe|group2_batch|group2_batch_events|group2_direct|group2_direct_batch|group2_direct_pipe|group2_compact|group2_direct_compact|group2_exchange|group2_direct_exchange|group4|group4_prefetch|group4_rect|group4_events|group4_pbridge|group4_restore|group4_bridge_restore|group4_resident|group4_softmax|group4_softmax_bridge|group4_softmax_resident|group4_guard|group4_command|group4_fused|group4_banks|group4_banks_events|group4_ring|group4_ring_events|group4_value|group4_banks_value|group4_banks_events_value|group4_ring_value|group4_ring_events_value|group4_banks_pipe|group4_banks_pipe_value|group4_ring_pipe_value|group4_exchange|group4_exchange_value|group4_exchange_banks_value|group4_exchange_banks_events_value|group4_exchange_ring_value|group4_exchange_banks_pipe_value|group4_exchange_ring_pipe_value|group4_cert_q|group4_cert_p|group4_cert_qp|group4_binary_q|group4_binary_p|group4_binary_qp|group4_binary_qp_plain|group4_chunk_softmax|group4_chunk|group4_chunk_cert|group4_chunk_binary|group4_chunk_plain|group4_fixed2|group4_vscale_batch|group4_fixed2_vscale_batch|group4_fixed2_chunk|group4_unity|group4_fixed2_unity|group4_vscale_batch_unity|group4_fixed2_vscale_batch_unity|group4_wait_trace|group4_wait_fenced|group4_p_proven|group4_p_proven_trace|group4_score2|group4_score2_trace|group4_score2_p_proven|group4_score2_p_proven_trace|group4_p_pipeline|group4_p_pipeline_proven|group4_p_pipeline_trace|group4_p_pipeline_proven_trace|group4_p_pipeline_bridge|group4_p_pipeline_l1|group4_p_pipeline_batch|group4_p_pipeline_l1_batch|group4_p_pipeline_l1_batch_trace|group4_p_pipeline_l1_static|group4_p_pipeline_l1_static_batch|group4_q_publish|group4_q_publish_row_bounds|group4_q_publish_row_bounds_trace|group4_q_publish_row_bounds_q_batch|group4_q_publish_row_bounds_q_batch_trace|group4_q_double_buffer|group4_q_double_buffer_trace|group4_kv_lookahead|group4_kv_lookahead_trace|group4_p_direct_publish|group4_p_direct_publish_trace|group4_q_publish_row_bounds_packed_v) ;; *) exit 2 ;; esac
[[ -z $MODEL_SPLITS || $MODEL_SPLITS =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || exit 2
case "$PREFILL_WRITER" in legacy|direct) ;; *) exit 2 ;; esac
mkdir -p "$RUN/assets" "$RUN/results"
if [[ -f $RUN/assets/libpspkv-mixed-cube-previous.so ]]; then
  cmp -s "$PREVIOUS" "$RUN/assets/libpspkv-mixed-cube-previous.so" || { echo 'Previous library changed'; exit 2; }
else
  cp "$PREVIOUS" "$RUN/assets/libpspkv-mixed-cube-previous.so"
fi
RUNNER=(bash "$SOURCE/run_pspkv_mixed_cube.sh" --card "$CARD" --run-dir "$RUN")
if [[ -n $CONTAINER ]]; then RUNNER+=(--container "$CONTAINER"); fi
if [[ $PHASE == all || $PHASE == build ]]; then
  if $BUILD; then
    [[ ! -f $RUN/assets/libpspkv-mixed-cube.so ]] || { echo 'Choose a fresh run directory or use --skip-build'; exit 2; }
    "${RUNNER[@]}" build
  fi
fi
if [[ $PHASE == all || $PHASE == verify ]]; then
  "${RUNNER[@]}" verify --optimized --output /results/verify-optimized.json
fi
if [[ $PHASE == all || $PHASE == kernel ]]; then
  for family in previous optimized; do
    file="$RUN/results/kernel-$family.json"
    [[ ! -f $file ]] || { echo "Results preserved: $file"; exit 2; }
    library=/assets/libpspkv-mixed-cube-previous.so; extra=()
    if [[ $family == optimized ]]; then
      library=/assets/libpspkv-mixed-cube.so
      extra=(--optimizations "certificate,controls,pipeline,cast,all,$OPT")
    fi
    "${RUNNER[@]}" kernel --library "$library" --kv-heads 8 --group 2 --kv-nmse 4.5e-5 \
      --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
      --shapes 1x512,1x32768,1x131072,16x512,16x32768,8x131072 \
      --rounds 5 --iterations 10 "${extra[@]}" --output "/results/kernel-$family.json" \
      > "$RUN/results/kernel-$family.log" 2>&1
  done
fi
if [[ $PHASE == all || $PHASE == model ]]; then
  IFS=, read -r -a CASES <<< "$SHAPES"
  IFS=, read -r -a MODEL_VARIANTS <<< "$VARIANTS"
  for variant in "${MODEL_VARIANTS[@]}"; do
    case "$variant" in native|previous_fp16|previous_int8|optimized_fp16|optimized_int8) ;; *) exit 2 ;; esac
  done
  for shape in "${CASES[@]}"; do
    [[ $shape =~ ^([1-9][0-9]*)x([1-9][0-9]*)$ ]] || exit 2
    batch=${BASH_REMATCH[1]}; input=${BASH_REMATCH[2]}
    splits=8; bytes=4294967296
    if (( input >= 32768 )); then bytes=8589934592; fi
    if (( batch > 1 && input >= 32768 )); then bytes=34359738368; fi
    if (( batch > 1 && input < 32768 )); then splits=1; fi
    if [[ -n $MODEL_SPLITS ]]; then splits=$MODEL_SPLITS; fi
    for variant in "${MODEL_VARIANTS[@]}"; do
      file="$RUN/results/model-$variant-$shape.json"
      [[ ! -f $file ]] || { echo "Results preserved: $file"; exit 2; }
      engine=cube_int8_pair_pv; policy=adaptive; optimization=$PREVIOUS_OPT; writer=$PREFILL_WRITER
      library=/assets/libpspkv-mixed-cube-previous.so
      if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; writer=legacy; fi
      if [[ $variant == *_fp16 ]]; then engine=cube_fp16; policy=fp16; fi
      if [[ $variant == optimized_* ]]; then
        library=/assets/libpspkv-mixed-cube.so; optimization=$OPT
      fi
      echo "Running $variant: $shape; output=$OUT; optimization=$optimization"
      "${RUNNER[@]}" model --library "$library" --variant "$variant" --engine "$engine" --kv-policy "$policy" \
        --cube-optimization "$optimization" --prefill-writer "$writer" --prefill-engine native --graph --input "$input" --batch "$batch" --output-tokens "$OUT" \
        --rounds "$ROUNDS" --splits "$splits" --kv-bytes "$bytes" --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
        --output "/results/model-$variant-$shape.json" > "$RUN/results/model-$variant-$shape.log" 2>&1
      grep '^SUMMARY' "$RUN/results/model-$variant-$shape.log" || tail -n 2 "$RUN/results/model-$variant-$shape.log"
    done
  done
fi
if [[ $PHASE == all || $PHASE == kernel || $PHASE == model || $PHASE == summary ]]; then
  "${RUNNER[@]}" opt-summary
fi
