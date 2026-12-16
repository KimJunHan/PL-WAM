#!/usr/bin/env python
"""신규(2026-12-16): nuScenes 학습 체크포인트와 SFT 토큰 값을 HF 에 저장한다(사용자: "소스코드 최신화 업로드와 학습 체크포인트와 SFT 토큰 값 저장을 해두자", 학습 일정은 미루지 않는다).
1) 주행 모델 1단계 → 2단계 → MCMC: 6 시간마다 최신 iter(재개용)와 EMA 를 model 저장소 final/training/<단계>/ 에 덮어쓴다. 단계가 끝나면(표식) 최종 EMA 도 올린다.
2) 토큰 값(캐시 완료 표식 뒤 한 번): 회귀 헤드 쿼리 특징·물체 예측값(reghead/)과 _index 를 tar 로 묶어 비공개 dataset 저장소 v4hs2/tokens/ 에 올린다.
   문맥 토큰(context/, 표본당 12.3 MB, 약 420 GB)은 비공개 한도(100 GB)를 넘으므로 올리지 않는다(로컬 보관).
GPU 를 쓰지 않는다. nice 19 로 실행. 중지: results/backup/STOP_CKPT.
"""
import fcntl, glob, json, os, re, sys, tarfile, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(R)
from huggingface_hub import HfApi
env = dict(l.strip().replace('export ', '').split('=', 1) for l in open(os.path.expanduser('~/.config/laq/tokens.env')) if '=' in l and not l.startswith('#'))
api = HfApi(token=env['HF_TOKEN_KIMJUNHAN'].strip('"\''))
MD, DS, MK = 'kimjunhan/PL-WAM-v4hs2', 'kimjunhan/PL-WAM-v4hs2-data', 'results/nusc_pipeline/markers'
P = 'results/hipad_nusc_c2final_v4hs2_'
ST = [('stage1', P + 'stage1_ddp4', P + 'stage1_final_ema.pth'), ('stage2', P + 'stage2_ddp2', P + 'stage2_final_ema.pth'), ('mcmc', P + 'stage3_sft_mcmc_s0', P + 'stage3_sft_mcmc_s0/iter_7032_ema.pth')]
SF, EVERY = 'results/backup/ckpt_tokens_state.json', 6 * 3600
lock = open('results/backup/.ckpt_tokens.lock', 'w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
say = lambda *x: print(time.strftime('[%F %T]'), *x, flush=True)
st = json.load(open(SF)) if os.path.exists(SF) else {}
def save(k, v):
    st[k] = v; json.dump(st, open(SF + '.tmp', 'w')); os.replace(SF + '.tmp', SF)
def up(p, rp, repo=MD, rt='model'):
    n = os.path.getsize(p); api.upload_file(repo_id=repo, repo_type=rt, path_or_fileobj=os.path.realpath(p), path_in_repo=rp, commit_message=f'save {rp}')
    got = api.get_paths_info(repo, [rp], repo_type=rt)[0].size
    if got != n: raise RuntimeError(f'크기 다름 {rp}: {got} != {n}')
    say('올림', p, '->', rp, f'{n / 1e9:.2f} GB')
def newest(d, pat):
    c = [(int(m.group(1)), f) for f in glob.glob(d + '/*.pth') if (m := re.fullmatch(pat, os.path.basename(f))) and time.time() - os.path.getmtime(f) > 600]
    return max(c) if c else None
def tokens():
    root, tmp = os.path.realpath('data/nuscenes/laq_cache_v4hs2'), 'results/backup/tokens_reghead.tar'
    fs = sorted(glob.glob(root + '/reghead/*.pt')); say('토큰 묶기', len(fs), '표본')
    with tarfile.open(tmp, 'w') as t:
        for f in fs + sorted(glob.glob(root + '/_index/*')): t.add(f, arcname=os.path.relpath(f, root))
    up(tmp, 'v4hs2/tokens/reghead_and_index.tar', DS, 'dataset'); os.remove(tmp)
def once():
    for n, wd, fin in ST:
        if os.path.exists(f'{MK}/{n}.done'):
            if os.path.exists(fin) and st.get(n + '_final') != os.path.getmtime(fin): up(fin, f'final/training/{n}/final_ema.pth'); save(n + '_final', os.path.getmtime(fin))
            continue
        if time.time() - st.get(n + '_t', 0) < EVERY: continue
        a = newest(wd, r'iter_(\d+)\.pth'); b = newest(wd, r'ema_iter_(\d+)\.pth') or newest(wd, r'iter_(\d+)_ema\.pth')
        if not a: continue
        up(a[1], f'final/training/{n}/latest_iter.pth')
        if b: up(b[1], f'final/training/{n}/latest_ema.pth')
        save(n + '_t', time.time()); save(n + '_iter', a[0])
    if os.path.exists(f'{MK}/check.done') and not st.get('tokens'): tokens(); save('tokens', time.time())
while not os.path.exists('results/backup/STOP_CKPT'):
    try: once()
    except Exception as e: say('[실패] 다음 회차에 다시', type(e).__name__, str(e)[:300])
    if '--once' in sys.argv: break
    time.sleep(900)
