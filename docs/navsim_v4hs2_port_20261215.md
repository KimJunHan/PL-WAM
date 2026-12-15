# v4HS2 NAVSIM 판 준비 (2026-12-15)

nuScenes 에서 학습 중인 v4HS2 를 NAVSIM 에서 바로 시작할 수 있게 준비했다. GPU 는 쓰지 않았고 체인도 실행하지 않았다.
조리법은 nuScenes 와 같다: fp32, SDPA math, LoRA r16/α32, 2+2 에폭, 유효 배치 16(GPU 2 장), β2 0.95, 20 층, CE + 0.1·머리 + 0.1·센서.

## 실행

```
nohup bash scripts/navsim/chain_v4hs2_navsim_20261215.sh > /dev/null 2>&1 &
```

- 순서: targets → da → feats → head → sft → merge → cache → check → tau. 표식·로그는 `results/teacher_v4hs2_navsim/`.
- 기본은 `results/NUSC_EVAL_DONE`(nuScenes 파이프라인 끝)을 기다린다. 바로 시작하려면 `WAIT_FILE=""`.
- 멈춤: `touch results/teacher_v4hs2_navsim/STOP`(새 단계부터). 실패하면 `FAIL` 에 이유를 쓰고 끝난다. 고친 뒤 `FAIL` 을 지우고 다시 실행하면 이어진다.
- 재계산 끄기: `NO_GRAD_CKPT=1`(기본 0 = 재계산 켬). 먼저 `scripts/navsim/measure_grad_ckpt_v4hs2.sh 0,1` 로 잰다(da 단계 뒤).

## 파일 (`tools/teacher_v4hs2_navsim/`)

| 파일 | 하는 일 |
|---|---|
| `head_v4hs2_navsim.py` | 회귀 머리 상속(3 캠, 7 클래스, 1920×1080 투영, 표집 높이) |
| `sft_v4hs2_navsim.py` | 데이터셋, fold 선택, 분모, nuScenes 모듈 치환 |
| `targets_v4hs2_navsim.py`, `da_navsim.py` | 센서 정답, Depth-Anything 깊이 |
| `common_run.py`, `extract_feats_navsim.py` | 20 층 접두 순전파, 머리 사전 학습용 특징 |
| `train_head_v4hs2_navsim.py`, `run_sft_v4hs2_navsim.py` | nuScenes 학습 루프를 그대로 부르는 진입점 |
| `make_cache_inputs.py`, `extract_cache_navsim.py`, `check_cache_navsim.py`, `tau_navsim.py` | 캐시 입력·추출·검사, τ |
| `test_v4hs2_navsim_cpu.py` | CPU 시험 |

병합과 병합 검산은 기존 `merge_v3.py`, `verify_merge_v4hs2.py` 를 그대로 쓴다.

`data/vla_teacher/v4hs2_navsim/` 에 이미 만든 것: LiDAR 정답 133,478 행, 보정값, fold 별 분모, 캐시 입력(navtrain 152,495 · navtest 17,872 · navhard 14,780). DA 정답과 `targets_train.json` 은 GPU 단계 뒤에 생기며, 그 전에는 SFT 가 열리지 않는다.

## nuScenes 와 다른 점

| 항목 | NAVSIM | 이유 |
|---|---|---|
| 입력 | 전방 3 캠 × [t−1.0 s, t], 현재 1,536 토큰 | 기존 NAVSIM 설정 |
| 표집 높이 | −0.035 / 0.965 / 1.965 / 2.965 m | 좌표 원점이 뒤차축이라 지면이 −0.375 m(nuScenes −1.84 m). 지면 위 높이를 같게 맞춤 |
| 센서 정답 행 | SFT 102,364 + 이전 프레임만 31,114 | SFT 는 장면 프레임만 써서 이전 프레임 정답이 없는 표본이 있었다 |
| 레이더 | 없음. 레이더 항은 항상 0 | 시선 속도 출력은 주석 속도로만 배운다 |
| 분모(물체/LiDAR) | A 26.72/23.12, B 26.82/23.31 | NAVSIM 학습 표본에서 계산. 파일이 없으면 멈춤 |
| 이동 물체 가중 평균 w̄ | 1.2597 | NAVSIM 머리 정답에서 계산 |
| 보류 평가 간격 | 1,450 갱신 | 보류 표본이 5,178/3,928 개로 많아 에폭당 약 2 번(nuScenes 와 같은 비율) |
| 캐시 길이 | context 2,468 (영상 1,536 + 글 932) | nuScenes 는 3,999 |
| 영상 경로 | `/mnt/nas2/…` 를 이 서버 경로로 바꿔 읽음 | 기존 v4 적재 함수는 바꾸지 않아 파일을 못 찾는다 |

## CPU 시험 결과

- 실제 표본 fold 당 20 개: 항목·collate 모양, 공동 손실과 역전파(합성 은닉), fold·분할, 머리 사전 학습 2 갱신, τ 채점 모두 통과.
- 머리 입력 투영과 센서 정답 투영을 칸별로 대조: 현재 51,368 칸, 이전 프레임 51,208 칸 모두 깊이가 같다.
- 실제 출발 모델(fold A)로 SFT 1 갱신(재계산 켬) → 이어서 2 단계 1 갱신(`--no_grad_ckpt`) → 병합·검산 → 캐시 1 표본까지 CPU 에서 끝까지 돌았다. 정확도를 보는 시험이 아니다.
- 체인은 가짜 실행기로 STOP, 실패 후 멈춤, SFT 한 번 재개, 이어 실행을 확인했다.

## 아직 GPU 로 확인할 것

1. DA 전체 실행(400,434 장). CPU 로는 240 장만 돌렸다.
2. SFT 의 s/step, 최대 메모리(재계산 켬/끔), DDP 2 장, GPU 에서의 수치 안정.
3. 머리 사전 학습 속도와 수렴, 특징·캐시 추출 속도와 프로세스 수(GPU 당 2).
4. 학습이 끝난 모델의 캐시와 실제 τ.

## 결정이 필요한 것

1. **SFT 시간.** fold 당 4 에폭 = A 11,568 · B 11,748 갱신으로 nuScenes(약 3,264)의 3.5 배다. 지금 nuScenes 속도(46.2 s/갱신)를 그대로 쓰면 약 6 일이다. NAVSIM 은 입력이 짧아(5,428 토큰) 더 빠르겠지만 재 보아야 안다. 2+2 에폭을 유지할지, 줄일지 정해야 한다(`stage_plan.txt`).
2. **머리 사전 학습 길이.** 같은 12,000 갱신이면 NAVSIM 은 약 8.3 에폭(nuScenes 약 29 에폭). 지금은 갱신 수를 같게 두었다.
3. **캐시 범위.** 전부(185,147 프레임)면 약 1.44 TB, 특징은 두 fold 합 약 0.48 TB. 일부만 필요하면 `SPLITS` 로 줄인다.
4. **시선 속도.** 레이더 물체 항을 0 으로 둘지, 주석 속도로 채울지. 지금은 0 이다.
5. **기준점 범위.** 300 질의의 처음 위치는 nuScenes 처럼 반경 50 m 전체인데 NAVSIM 정답은 거의 전방에만 있다(y < 0 은 0.2 %). 조리법을 같게 하려고 그대로 두었다.
6. **fold A 출발 모델 기록.** QA 단계 기록(`qa_meta.json`)이 원래 자리에 없고, 남은 사본은 해시가 기록과 다르다. 그 사본 기준으로는 배정 로그와 겹침이 0 이다. fold B 는 원본으로 확인했고 겹침 0 이다.

navhard 합성 프레임의 이전 프레임은 같은 합성 궤적 안에서만 찾는다. 궤적 첫 프레임은 현재 프레임을 반복한다(dt 0). navtest 와 겹치는 1,066 프레임은 navtest 와 같은 입력을 쓴다. NAVSIM 주행 모델이 새 캐시를 읽는 설정은 이번 범위에 없다.
