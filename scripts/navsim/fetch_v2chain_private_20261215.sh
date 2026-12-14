#!/bin/bash
# 수정(2026-12-14): 새 파일 — 실행하지 않음(사용자 승인 필요: 비공개 HF SelfDriving-VLA/laq-ad-cloud-v2 에서 내려받기).
#   scripts/navsim/eval_v2chain_20261215.sh 에 필요한데 이 서버에 없고, 공개 자료로 다시 만들 수 없는(옛 서버 navtrain GPU 덤프로 학습한) 작은 파일만 받는다.
#   (1) 교사 체인 출처 검사용 QA 모델 meta(extract_teacher_cache_navsim.py 의 verify_teacher_chain 이 sha256 대조 — 팩 안 qa_meta.json 은 해시가 달라 쓸 수 없음)
#       results/vla_teacher/navsim_qa_full_fold{A,B}/best/qa_meta.json (약 50 KB × 2)
#   (2) 추론 시점 선택 3단계(시드 0): 안전 판정 헤드·규칙, EC 선택 규칙·학습 헤드, 교체 판정기(팩 navsim_epdms90_20261123.tar.zst 안 final/)
#   (3) 참고용 옛 평가 결과 팩(grpo_navsim_safe_20261116 의 navtest·navhard EPDMS — 이번 값과 비교용)
#   토큰: hf stored_tokens 의 'plwam'(SelfDriving-VLA). 화면·로그에 찍지 않는다. 활성 토큰(kimjunhan)은 바꾸지 않는다.
#   사용: bash scripts/navsim/fetch_v2chain_private_20261215.sh
set -euo pipefail
H=/home1/irteam/data-vol1/hfprivate/cloud-v2
R=/home1/irteam/data-vol1/src/HiP-AD/results       # = 저장소 results/
HF_TOKEN=$(python3 -c "import configparser,os;c=configparser.ConfigParser();c.read(os.path.expanduser('~/.cache/huggingface/stored_tokens'));print(c['plwam']['hf_token'])")
export HF_TOKEN
hf download SelfDriving-VLA/laq-ad-cloud-v2 --local-dir "$H" --max-workers 4 --include \
    "results/vla_teacher/navsim_qa_full_foldA/best/qa_meta.json" "results/vla_teacher/navsim_qa_full_foldB/best/qa_meta.json" \
    "results/navsim_safety_scorer_safe_20261117/heads_x/heads.pt" "results/navsim_safety_scorer_safe_20261117/rule_chosen.json" \
    "results/navsim_ec_consistency_20261123/select_s0/chosen.json" "results/navsim_ec_consistency_20261123/select_s0/learned_head.pkl" \
    "packs/results/navsim_epdms90_20261123.tar.zst" "packs/evaluation/grpo_navsim_safe_20261116.tar.zst"
unset HF_TOKEN
# 팩 풀기(새 폴더에만) → results/ 링크
mkdir -p "$H/unpacked"
for p in packs/results/navsim_epdms90_20261123.tar.zst packs/evaluation/grpo_navsim_safe_20261116.tar.zst; do
    zstd -dc "$H/$p" | tar -x -C "$H/unpacked"
done
ls "$H/unpacked/results/navsim_epdms90_20261123/final/"{switch_s0.pkl,chosen_switch.json}
for F in A B; do mkdir -p "$R/vla_teacher/navsim_qa_full_fold$F/best"
    ln -sfn "$H/results/vla_teacher/navsim_qa_full_fold$F/best/qa_meta.json" "$R/vla_teacher/navsim_qa_full_fold$F/best/qa_meta.json"; done
for d in navsim_safety_scorer_safe_20261117 navsim_ec_consistency_20261123; do ln -sfn "$H/results/$d" "$R/$d"; done
ln -sfn "$H/unpacked/results/navsim_epdms90_20261123" "$R/navsim_epdms90_20261123"
mkdir -p /home1/irteam/data-vol1/src/HiP-AD/evaluation
ln -sfn "$H/unpacked/evaluation/grpo_navsim_safe_20261116" /home1/irteam/data-vol1/src/HiP-AD/evaluation/old_grpo_navsim_safe_20261116_ref
# 출처 해시 확인(teacher_meta.base_chain.qa_meta_sha256)
python3 - <<'EOF'
import json, hashlib
for F in "AB":
    m = json.load(open(f"/home1/irteam/data-vol1/hfprivate/cloud-v2/results/vla_teacher/navsim_merged_fold{F}_qa/teacher_meta.json"))
    want = m["base_chain"]["qa_meta_sha256"]
    got = hashlib.sha256(open(f"/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/navsim_qa_full_fold{F}/best/qa_meta.json", "rb").read()).hexdigest()
    print(F, "OK" if got == want else f"불일치 {got[:12]} != {want[:12]}")
    assert got == want
EOF
echo FETCH_DONE
