#!/usr/bin/env bash
# 신규(2026-12-16): 미래 점유 오차 1 단계(표 29a, 채점 없음)
exec bash scripts/present/one_ablation.sh flog_stage1 ref results/hipad_nusc_c2final_v4hs2_stage1_final_ema.pth --no_record
