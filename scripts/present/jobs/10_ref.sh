#!/usr/bin/env bash
# 신규(2026-12-16): 기준(파이프라인 최종 평가와 같은 설정, 후보·장면 기록)
exec bash scripts/present/one_ablation.sh ref ref results/hipad_nusc_c2final_v4hs2_stage3_sft_mcmc_s0/iter_7032_ema.pth --dump_scenes scene-0796,scene-0906
