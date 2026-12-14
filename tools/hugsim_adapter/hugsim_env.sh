# 수정(2026-12-14): 새 서버(kimjunhan-ws2-0) HUGSIM 실행 환경 — conda 환경 /home1/irteam/data-vol1/envs/hugsim(CUDA 11.8 nvcc·gcc 11 은 conda 로 설치,
#   sudo 없음). 설치 명령은 INSTALL_hugsim.md. 사용: source 이 파일
ENV=/home1/irteam/data-vol1/envs/hugsim
export PATH=$ENV/bin:$PATH CUDA_HOME=$ENV
export CC=$ENV/bin/x86_64-conda-linux-gnu-gcc CXX=$ENV/bin/x86_64-conda-linux-gnu-g++ CUDAHOSTCXX=$ENV/bin/x86_64-conda-linux-gnu-g++
export LD_LIBRARY_PATH=$ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# 링크 시점 전용 libcuda 스텁(cuda-driver-dev) — 실행 때는 시스템 드라이버 libcuda.so.1 을 쓴다
export LIBRARY_PATH=$ENV/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}
export TORCH_CUDA_ARCH_LIST="9.0" TCNN_CUDA_ARCHITECTURES=90 MAX_JOBS=8
export HUGSIM_ROOT=/home1/irteam/data-vol1/github/ext/HUGSIM
export HUGSIM_DATA=/home1/irteam/data-vol1/datasets/hugsim
export PYTHONNOUSERSITE=1
