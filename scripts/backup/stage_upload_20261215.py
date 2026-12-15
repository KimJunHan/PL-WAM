#!/usr/bin/env python
"""신규(2026-12-15): 단계가 끝날 때마다(사슬의 완료 표식) 그 결과를 HF kimjunhan/PL-WAM-v4hs2 final/ 로 올리고 results/backup_paths_final.txt 에 적는다.
사용자: "오래걸리거나 무거운 자료는 미리 업로드해야한다". backup_daily_20261231.sh 가 같은 목록을 매일 다시 대조한다. 캐시·원고·토큰은 올리지 않는다.
단계를 다시 학습해 표식이 바뀌면 다시 올린다. 중지: results/backup/STOP_STAGE. 사용: python scripts/backup/stage_upload_20261215.py [--dry]
"""
import fcntl, glob, json, os, sys, time
os.chdir('/home1/irteam/data-vol1/github/PseudoLanguage-WAM')
N, NV = 'results/navsim_pipeline_v4hs2', 'results/teacher_v4hs2_navsim'
B, BV = 'results/b2d_pipeline_v4hs2', 'results/teacher_v4hs2_b2d'
vlm = lambda v: [(f'{v}/markers/sft.done', [f'{v}/sft_fold?_s?/final_ema', f'{v}/stage_plan.txt']),
                 (f'{v}/markers/merge.done', [f'{v}/merged_fold?_fp32']), (f'{v}/markers/tau.done', [f'{v}/tau', f'{v}/cache_check*.json'])]
evs = [f'{N}/eval/*/{d}/**/{g}' for d in ('top1', 'sf_ec_ag') for g in ('navsim_pred.pkl', '*.csv', 'score.log')]
STAGES = vlm(NV) + vlm(BV) + [
    (f'{N}/markers/geom.done', [f'{N}/geom']), (f'{N}/markers/stage1.done', ['results/hipad_navsim_c2final_v4hs2_stage1_final_ema.pth']),
    (f'{N}/markers/stage2.done', ['results/hipad_navsim_c2final_v4hs2_stage2_final_ema.pth']),
    (f'{N}/markers/mcmc_targets.done', [f'{N}/mcmc/targets_mcmc.npz']), (f'{N}/markers/sft.done', ['results/hipad_navsim_c2final_v4hs2_stage3_sft_mcmc/iter_25812_ema.pth']),
    (f'{N}/markers/grpo.done', [f'{N}/grpo/run_s0/final_ema.pth']),
    (f'{N}/DONE', [f'{N}/select/heads_x/heads.pt', f'{N}/select/judge/judge.pkl', 'results/navsim_ec_consistency_20261123/select_s0/chosen.json',
                   'results/navsim_ec_consistency_20261123/select_s0/learned_head.pkl', 'results/navsim_safety_scorer_safe_20261117/rule_chosen.json',
                   f'{N}/eval/navhard/navhard_test.py', f'{N}/**/summary_final.json', f'{N}/**/held_eval.json'] + evs),
    (f'{B}/markers/geom.done', [f'{B}/geom']), (f'{B}/markers/stage1.done', ['results/hipad_b2d_c2final_v4hs2_stage1_final_ema.pth']),
    (f'{B}/markers/stage2.done', ['results/hipad_b2d_c2final_v4hs2_stage2_final_ema.pth']), (f'{B}/markers/sft.done', ['results/hipad_b2d_c2final_v4hs2_stage3_sft_mcmc_final_ema.pth']),
    (f'{B}/markers/grpo.done', [f'{B}/grpo/run_s0/final_ema.pth']), (f'{B}/DONE', [f'{B}/closedloop_*/**/*.json', f'{B}/closedloop_*/**/*.csv'])]
L, LIST, STATE, REPO = 'results/backup', 'results/backup_paths_final.txt', 'results/backup/stage_upload_state.json', 'kimjunhan/PL-WAM-v4hs2'
say = lambda *x: print(time.strftime('[%F %T]'), *x, flush=True)
env = dict(l.strip().replace('export ', '').split('=', 1) for l in open(os.path.expanduser('~/.config/laq/tokens.env')) if '=' in l and not l.startswith('#'))
if '--dry' in sys.argv:
    for m, g in STAGES: print(os.path.exists(m), m, g[:2])
    sys.exit()
lock = open(f'{L}/.stage_upload.lock', 'w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
from huggingface_hub import HfApi
api = HfApi(token=env['HF_TOKEN_KIMJUNHAN'].strip('"\''))
while not os.path.exists(f'{L}/STOP_STAGE'):
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    for m, globs in STAGES:
        if not os.path.exists(m) or st.get(m) == os.stat(m).st_mtime: continue
        t = os.stat(m).st_mtime; paths = sorted({p for g in globs for p in glob.glob(g, recursive=True)}); ok = bool(paths)
        for p in paths:
            try:
                if os.path.isdir(p): api.upload_folder(repo_id=REPO, folder_path=os.path.realpath(p), path_in_repo='final/' + p, commit_message=f'final {p}', ignore_patterns=['README.md', '**/README.md'])
                else: api.upload_file(repo_id=REPO, path_or_fileobj=os.path.realpath(p), path_in_repo='final/' + p, commit_message=f'final {p}')
                old = open(LIST).read().split('\n') if os.path.exists(LIST) else []
                if p not in old: open(LIST, 'a').write(p + '\n')
                say('올림', p)
            except Exception as e: ok = False; say('[실패] 다음 회차에 다시', p, type(e).__name__, str(e)[:200])
        if not paths: say('[주의] 표식은 있는데 파일이 없다', m, globs)
        if ok: st[m] = t; json.dump(st, open(STATE + '.tmp', 'w')); os.replace(STATE + '.tmp', STATE)
    time.sleep(900)
