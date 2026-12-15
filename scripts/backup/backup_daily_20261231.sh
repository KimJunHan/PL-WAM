#!/usr/bin/env bash
# 신규(2026-12-15): 서버 종료(12-31) 대비 일일 백업 — 사용자: "31일 오후에는 허깅페이스와 깃허브 오버리프에 최신모델 업로드가 모두 끝나야한다".
#   12-19 ~ 12-31 매일 07:00, 마지막 날은 07:00 · 11:00 · 14:00. 실행 중 고치지 않는다. 중지: results/backup/STOP_DAILY.
#   1) 저장소에 커밋된 소스만 올린다(작업 중인 파일은 자동 커밋하지 않음): GitHub push + HF kimjunhan/PL-WAM-v4hs2 source/ 스냅샷.
#   2) results/backup_paths_final.txt 에 적힌 모델·결과(한 줄에 하나, 저장소 기준 상대 경로)를 HF final/ 로. 같은 내용이면 HF 가 다시 올리지 않는다.
#   3) 올린 파일 크기를 HF 목록과 대조해 results/backup/daily_status.txt 에 적는다. 논문 원고·토큰·캐시는 올리지 않는다.
set -u
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
L=results/backup; mkdir -p $L; exec 9>$L/.daily.lock; flock -n 9 || { echo "이미 실행 중"; exit 1; }
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
log(){ echo "[$(date '+%F %T')] $*"; }
run_once(){
  if git log -p origin/main..HEAD | grep -qE "hf_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{30}"; then log "[중단] 커밋에 토큰처럼 보이는 문자열"; return 1; fi
  ( set -a; source ~/.config/laq/tokens.env; set +a
    GIT_TERMINAL_PROMPT=0 git -c credential.helper= -c "http.extraHeader=Authorization: Basic $(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)" push -q origin main ) 2>>$L/git.log && log "GitHub push 끝 $(git rev-parse --short HEAD)" || log "[실패] GitHub push"
  $PY -I - "$(git rev-parse --short HEAD)" <<'EOF'
import os, subprocess, sys, tempfile, time
from huggingface_hub import HfApi
env = dict(l.strip().replace('export ', '').split('=', 1) for l in open(os.path.expanduser('~/.config/laq/tokens.env')) if '=' in l and not l.startswith('#'))
a = HfApi(token=env['HF_TOKEN_KIMJUNHAN'].strip('"\'')); R = 'kimjunhan/PL-WAM-v4hs2'
say = lambda *x: print(time.strftime('[%F %T]'), *x, flush=True)
fail = 0
with tempfile.TemporaryDirectory(dir='/home1/irteam/data-vol1') as d:
    ar = subprocess.Popen(['git', 'archive', 'HEAD'], stdout=subprocess.PIPE); subprocess.check_call(['tar', '-x', '-C', d], stdin=ar.stdout); ar.wait()
    try: a.upload_folder(repo_id=R, folder_path=d, path_in_repo='source', commit_message=f'source {sys.argv[1]}'); say('HF 소스 끝')
    except Exception as e: fail += 1; say('[실패] HF 소스', type(e).__name__, str(e)[:200])
f = 'results/backup_paths_final.txt'; paths = [l.strip() for l in open(f) if l.strip()] if os.path.exists(f) else []
for p in dict.fromkeys(paths):
    if not os.path.exists(p): say('[없음]', p); fail += 1; continue
    try:
        if os.path.isdir(p): a.upload_folder(repo_id=R, folder_path=os.path.realpath(p), path_in_repo='final/' + p.strip('/'), commit_message=f'final {p}',
                                             ignore_patterns=['README.md', '**/README.md'])  # 학습 도구가 만든 README 는 로컬 경로가 적혀 HF 가 폴더 전체를 거부한다
        else: a.upload_file(repo_id=R, path_or_fileobj=os.path.realpath(p), path_in_repo='final/' + p.strip('/'), commit_message=f'final {p}')
    except Exception as e: fail += 1; say('[실패]', p, type(e).__name__, str(e)[:200])
remote = {x.path: x.size for x in a.list_repo_tree(R, recursive=True) if hasattr(x, 'size')}
bad = []
for p in dict.fromkeys(paths):
    fs = [os.path.join(dp, n) for dp, _, ns in os.walk(p, followlinks=True) for n in ns] if os.path.isdir(p) else [p]
    bad += [x for x in fs if os.path.exists(x) and '.cache/' not in x and os.path.basename(x) != 'README.md' and remote.get('final/' + os.path.normpath(x)) != os.path.getsize(x)]
msg = f'모델·결과 경로 {len(paths)} 개, 크기 불일치 {len(bad)}, 실패 {fail}'
say(msg, bad[:5]); open('results/backup/daily_status.txt', 'a').write(time.strftime('%F %T ') + msg + '\n')
EOF
}
[ "${1:-}" = --once ] && { run_once; exit; }
for t in $(for d in $(seq 19 31); do echo "2026-12-${d}T07:00"; done) 2026-12-31T11:00 2026-12-31T14:00; do
  T=$(date -d "$t" +%s); [ $T -lt $(date +%s) ] && continue
  while [ $(date +%s) -lt $T ]; do [ -f $L/STOP_DAILY ] && { log STOP; exit 0; }; sleep 300; done
  log "백업 $t"; run_once
done
