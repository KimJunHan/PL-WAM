#!/usr/bin/env bash
# 신규(2026-12-16): B-F K 에서 미래 점유 제거
exec bash scripts/present/one_ablation.sh no_future no_future results/hipad_nusc_c2final_v4hs2_stage3_sft_mcmc_s0/iter_7032_ema.pth 
