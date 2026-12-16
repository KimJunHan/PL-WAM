#!/usr/bin/env bash
# 신규(2026-12-16): A4 검출 융합 끔
exec bash scripts/present/one_ablation.sh off_det off_det results/hipad_nusc_c2final_v4hs2_stage3_sft_mcmc_s0/iter_7032_ema.pth 
