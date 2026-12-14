#!/usr/bin/env bash
# 수정(2026-12-14): 12-18 자동 백업(사용자 요청). 실행 중 고치지 않는다.
#   시작 조건: results/NUSC_EVAL_DONE 표식이 생기거나 2026-12-18 06:00 이 되면.
#   1) 코드 변경(tools/ scripts/ docs/ configs/ models/ mmdet3d_plugin/)만 커밋 → GitHub 푸시(실패하면 1 시간마다 12-19 24:00 까지 재시도).
#   2) HF kimjunhan/PL-WAM-v4hs2: source/ 스냅샷 + results/backup_paths_20261218.txt 에 적힌 체크포인트 폴더(한 줄에 하나, 저장소 기준 상대 경로).
#   v4HS2 기하정보 언어 모델 체크포인트·캐시는 tools/hf_sync_v4hs2.py 가 이미 계속 올린다.
#   토큰은 ~/.config/laq/tokens.env 와 HF 로그인 저장소에서만 읽고, 로그에 찍지 않는다. 논문 원고는 올리지 않는다(이 저장소에 없음).
set -u
ROOT=/home1/irteam/data-vol1/github/PseudoLanguage-WAM; cd $ROOT
L=results/backup; mkdir -p $L
log(){ echo "[$(date '+%F %T')] $*"; }
exec 9>$L/.backup.lock; flock -n 9 || { log "이미 실행 중"; exit 1; }
DEADLINE=$(date -d '2026-12-18 06:00' +%s)
while [ ! -f results/NUSC_EVAL_DONE ] && [ "$(date +%s)" -lt "$DEADLINE" ]; do sleep 600; done
log "백업 시작 (표식: $( [ -f results/NUSC_EVAL_DONE ] && echo 평가 끝 || echo 시각 도달))"

# 1) 커밋
git add -- tools scripts docs configs models mmdet3d_plugin README.md 2>/dev/null
if ! git diff --cached --quiet; then
  if git diff --cached | grep -qE "hf_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{30}"; then
    log "[중단] 커밋에 토큰처럼 보이는 문자열 → 커밋하지 않음"; git reset -q
  else
    git -c user.name="Junhan Kim" -c user.email="kimjunhan1605@gmail.com" commit -qm "$(date +%F) 자동 백업: 최신 소스

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "커밋 $(git rev-parse --short HEAD)"
  fi
fi

# 2) HF 소스 스냅샷 + 체크포인트
H=$(git rev-parse --short HEAD)
S=$(mktemp -d /home1/irteam/data-vol1/tmp_backup_src.XXXX); git archive HEAD | tar -x -C $S
python3 - "$S" "$H" <<'EOF' >> $L/hf.log 2>&1 && log "HF 소스 업로드 끝" || log "[실패] HF 소스 업로드(로그 $L/hf.log)"
import sys
from huggingface_hub import HfApi
a = HfApi()
print(a.upload_folder(repo_id="kimjunhan/PL-WAM-v4hs2", folder_path=sys.argv[1], path_in_repo="source",
                      commit_message=f"source snapshot git {sys.argv[2]} (12-18 backup)"))
EOF
rm -rf "$S"
if [ -f results/backup_paths_20261218.txt ]; then
  while read -r p; do
    [ -z "$p" ] && continue; [ -e "$p" ] || { log "없음: $p"; continue; }
    python3 - "$p" <<'EOF' >> $L/hf.log 2>&1 && log "HF 업로드 끝: $p" || log "[실패] HF 업로드: $p"
import sys, os
from huggingface_hub import HfApi
p = sys.argv[1]; a = HfApi()
if os.path.isdir(p):
    a.upload_folder(repo_id="kimjunhan/PL-WAM-v4hs2", folder_path=p, path_in_repo="ckpt_20261218/" + p.strip("/"),
                    commit_message=f"12-18 backup {p}")
else:
    a.upload_file(path_or_fileobj=p, path_in_repo="ckpt_20261218/" + p.strip("/"), repo_id="kimjunhan/PL-WAM-v4hs2",
                  commit_message=f"12-18 backup {p}")
EOF
  done < results/backup_paths_20261218.txt
fi

# 3) GitHub 푸시(재시도)
set -a; source ~/.config/laq/tokens.env; set +a
END=$(date -d '2026-12-20 00:00' +%s)
until git -c credential.helper= -c "http.extraHeader=Authorization: Basic $(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)" push -q origin main 2>>$L/git.log; do
  [ "$(date +%s)" -ge "$END" ] && { log "[실패] GitHub 푸시 포기(토큰 권한 확인: Contents write)"; exit 1; }
  log "GitHub 푸시 실패 → 1 시간 뒤 재시도"; sleep 3600
done
log "GitHub 푸시 끝 $(git rev-parse --short HEAD)"
