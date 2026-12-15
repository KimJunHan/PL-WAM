#!/usr/bin/env bash
# 신규(2026-12-15): CARLA 0.9.15 서버 하나를 화면 없이 띄운다. start_carla.sh <GPU 번호> <RPC 포트> → 이 프로세스가 서버가 된다(run_220.py 가 새 프로세스 그룹으로 실행).
#   관전 화면만 64×64 로 줄인다(센서 카메라는 자기 크기로 그린다). libvulkan.so.1 이 없으면 CARLA 가 뜨지 않는다 — 설치는 사용자 결정이고 이 스크립트는 설치하지 않는다.
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR_B2D:-/tmp/claude-500/b2d_xdg}; mkdir -p "$XDG_RUNTIME_DIR"; chmod 700 "$XDG_RUNTIME_DIR"
unset CUDA_VISIBLE_DEVICES
exec /home1/irteam/data-vol1/carla_0915/sim/CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=$2 -graphicsadapter=$1 -ResX=64 -ResY=64
