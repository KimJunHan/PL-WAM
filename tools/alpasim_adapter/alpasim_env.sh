# 수정(2026-12-14): AlpaSim 설치·실행 환경(새 파일). conda 환경 /home1/irteam/data-vol1/envs/alpasim 에 uv·rust·git-lfs, uv 작업 공간 가상환경은 그 아래 venv.
#   사용: source 이 파일. HF 토큰은 저장된 로그인(~/.cache/huggingface/token)을 그대로 쓴다(HF_TOKEN 을 여기서 설정하지 않는다).
A=/home1/irteam/data-vol1/envs/alpasim
export PATH=$A/bin:$PATH
export UV_PROJECT_ENVIRONMENT=$A/venv UV_CACHE_DIR=$A/uv-cache UV_PYTHON=$A/bin/python3.12 UV_PYTHON_DOWNLOADS=never
export ALPASIM_ROOT=/home1/irteam/data-vol1/github/ext/alpasim
export PYTHONNOUSERSITE=1 CARGO_BUILD_JOBS=8
# 수정(2026-12-14): 서버에 시스템 cc 가 없어 rust 빌드 스크립트 링크가 실패했다 → conda gcc 13 을 링커·C 컴파일러로 쓴다
export CC=$A/bin/x86_64-conda-linux-gnu-gcc CXX=$A/bin/x86_64-conda-linux-gnu-g++
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=$CC
