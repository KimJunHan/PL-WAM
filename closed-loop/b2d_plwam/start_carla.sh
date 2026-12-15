#!/usr/bin/env bash
# 신규(2026-12-15): CARLA 0.9.15 서버 하나를 화면 없이 띄운다. start_carla.sh <GPU 번호> <RPC 포트> → 이 프로세스가 서버가 된다(run_220.py 가 새 프로세스 그룹으로 실행).
#   관전 화면만 64×64 로 줄인다(센서 카메라는 자기 크기로 그린다). Vulkan 로더와 화면 없는 EGL 드라이버 설정은 envs/vulkan_only 에 있다(2026-12-15 사용자 승인으로 설치, 카메라 6 대 시험 통과).
V=/home1/irteam/data-vol1/envs/vulkan_only   # /etc 의 libGLX 설정은 libX11 이 없어 실패하므로 libEGL 설정을 쓴다
export LD_LIBRARY_PATH=$V VK_ICD_FILENAMES=$V/nvidia_egl_icd.json __GL_SHADER_DISK_CACHE=1 __GL_SHADER_DISK_CACHE_PATH=/home1/irteam/data-vol1/envs/vulkan_only/glcache; mkdir -p $V/glcache
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR_B2D:-/tmp/claude-500/b2d_xdg}; mkdir -p "$XDG_RUNTIME_DIR"; chmod 700 "$XDG_RUNTIME_DIR"
unset CUDA_VISIBLE_DEVICES
exec /home1/irteam/data-vol1/carla_0915/sim/CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=$2 -graphicsadapter=$1 -ResX=64 -ResY=64 "-ini:Engine:[SystemSettings]:g.TimeoutForBlockOnRenderFence=900000"   # 첫 실행의 셰이더 생성이 기본 60 s 를 넘어 CARLA 가 스스로 멈춘다
