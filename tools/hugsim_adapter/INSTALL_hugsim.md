# HUGSIM install on kimjunhan-ws2-0 (no sudo), 2026-12-14

Official repo: <https://github.com/hyzhou404/HUGSIM> (the repo named in the HUGSIM paper, arXiv 2412.01718). Commit used: `62c690d`.
The upstream install uses pixi. Here a conda env is used with the same pinned versions (`pixi.toml`). Only the packages the closed-loop simulator imports are installed.
Reconstruction-only packages are skipped: UniDepth, pytorch3d, kitti360Scripts, the Waymo reader, flow-vis, apex/InverseForm and jupyter.

The server has no system `gcc`/`nvcc` and no `libcuda.so` link stub. All three come from conda: gcc 11, CUDA 11.8 `cuda-nvcc`, and `cuda-driver-dev` (`lib/stubs/libcuda.so`, used at link time only).
Extensions are built for sm_90 (H200) without a GPU.

```bash
# 0) code
mkdir -p /home1/irteam/data-vol1/github/ext && cd /home1/irteam/data-vol1/github/ext
git clone --recursive https://github.com/hyzhou404/HUGSIM.git      # 62c690d

# 1) env: python 3.11.10 + setuptools 78.1.0 (pixi.toml), gcc 11, CUDA 11.8 toolkit pieces
mamba create -y -p /home1/irteam/data-vol1/envs/hugsim -c nvidia/label/cuda-11.8.0 -c conda-forge \
  python=3.11.10 setuptools=78.1.0 "gcc_linux-64=11.*" "gxx_linux-64=11.*" cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl ninja git
mamba install -y -p /home1/irteam/data-vol1/envs/hugsim -c nvidia/label/cuda-11.8.0 cuda-driver-dev          # libcuda link stub (tinycudann needs -lcuda)
mamba install -y -p /home1/irteam/data-vol1/envs/hugsim -c conda-forge libgomp libgl libegl libglvnd \
  xorg-libx11 xorg-libxext xorg-libxrender xorg-libxfixes xorg-libxi libxcb                               # open3d runtime libs
A=/home1/irteam/data-vol1/github/PseudoLanguage-WAM/tools/hugsim_adapter; source $A/hugsim_env.sh                 # PATH, CUDA_HOME, CC/CXX, LIBRARY_PATH stub, arch 9.0, MAX_JOBS=8

# 2) torch (pixi.toml pins) and the pypi deps the simulator imports
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r $A/configs/hugsim_requirements_sim.txt      # = pixi.toml [pypi-dependencies] minus reconstruction-only items, numpy<2
# constraints for every later pip call: trajdata asks for an unpinned torch>=1.10.2 and pip would replace torch 2.4.1 with a cu13 build
# (constraints file: torch==2.4.1+cu118, torchvision==0.19.1+cu118, numpy<2, zarr<3)
C=$A/configs/hugsim_constraints.txt

# 3) CUDA extensions (nice/ionice, 8 jobs) and source packages
cd $HUGSIM_ROOT
nice -n 19 ionice -c3 pip install --no-build-isolation -c $C ./submodules/simple-knn
nice -n 19 ionice -c3 pip install --no-build-isolation -c $C "gsplat @ git+https://github.com/hyzhou404/HUGSIM_splat.git@main"
nice -n 19 ionice -c3 pip install --no-build-isolation -c $C "tinycudann @ git+https://github.com/NVlabs/tiny-cuda-nn@master#subdirectory=bindings/torch"
nice -n 19 pip install --no-build-isolation -c $C "trajdata @ git+https://github.com/hyzhou404/trajdata.git@main" -e $HUGSIM_ROOT/sim
python -c "import torch, gsplat, simple_knn._C, tinycudann, trajdata, hugsim_env, open3d; print(torch.__version__)"

# 4) data: one nuScenes scene + the released scenarios + one 3DRealCar vehicle (read-only HF download with the stored login)
#    sizes checked first: scenes/nuscenes 7.94 GB in total (19 scenes, 0.31-0.60 GB each); scene-0013 = 424 MB
python -I -c "from huggingface_hub import snapshot_download; snapshot_download('XDimLab/HUGSIM', repo_type='dataset', \
  local_dir='/home1/irteam/data-vol1/datasets/hugsim/_dl', max_workers=2, \
  allow_patterns=['scenarios.zip','scenes/nuscenes/scene-0013.zip','3DRealCar/2024_07_05_10_58_02/*','README.md'])"
cd /home1/irteam/data-vol1/datasets/hugsim && mkdir -p scenes/nuscenes scenarios 3DRealCar
unzip -q _dl/scenes/nuscenes/scene-0013.zip -d scenes/nuscenes && unzip -q _dl/scenarios.zip -d scenarios
ln -sfn ../_dl/3DRealCar/2024_07_05_10_58_02 3DRealCar/2024_07_05_10_58_02
```

Paths for the runner: `tools/hugsim_adapter/configs/nuscenes_base_ws2.yaml`.
Scenario for the plumbing test: `scenarios/nuscenes/scene-0013-easy-00.yaml` (released version: no inserted vehicles, `load_HD_map: false`).

## Run (needs one idle GPU for the simulator, one for the client)

```bash
source tools/hugsim_adapter/hugsim_env.sh
D=$HUGSIM_DATA; A=/home1/irteam/data-vol1/github/PseudoLanguage-WAM/tools/hugsim_adapter
# trivial client (constant 3 m/s straight)
CUDA_VISIBLE_DEVICES=<sim_gpu> python $A/run_hugsim_scene.py --scenario_path $D/scenarios/nuscenes/scene-0013-easy-00.yaml \
  --base_path $A/configs/nuscenes_base_ws2.yaml --camera_path $HUGSIM_ROOT/configs/sim/nuscenes_camera.yaml \
  --kinematic_path $HUGSIM_ROOT/configs/sim/kinematic.yaml --tag trivial --max_steps 40 \
  --client_cmd "python $A/trivial_client.py {out}"
# PL-WAM dry run (VLM = start model merged_foldA_qa, untrained head, constant planner)
... --tag plwam_dry --client_cmd "source /home1/irteam/data-vol1/hipad_env.sh; CUDA_VISIBLE_DEVICES=<ad_gpu> python $A/hugsim_client_plwam.py \
  --output {out} --vlm_path /home1/irteam/data-vol1/hfprivate/nuscenes-v2-teacher/merged_foldA_qa --planner const"
# final evaluation (after SFT + merge + driving-model training): same runner, real weights
... --tag plwam --client_cmd "source /home1/irteam/data-vol1/hipad_env.sh; CUDA_VISIBLE_DEVICES=<ad_gpu> python $A/hugsim_client_plwam.py \
  --output {out} --vlm_path <merged fp32 v4HS2 fold model> --head_ckpt <sft_fold?_last/final_ema/reghead.pt> \
  --planner drive --drive_config configs/nuscenes/dn_final/c2_final_v4hs2/test_seq.py --drive_ckpt <driving model .pth>"
python $A/summarize_run_plwam.py $D/runs/<tag>/scene-0013_easy_00
```

The online path matches the cache extractor `tools/teacher_v4hs2/extract_cache_v4hs2.py`: layer 20, `context_positions` blocks 6..11, `outs[-1]['q']`, bf16, and the `LoadTeacherCacheNuscLightARH` layout.
One known input difference: the cache reads nuScenes JPEGs (1600×900), while HUGSIM renders 800×450. Both are resized bicubic to 896×448.

## HUGSIM controller note (upstream, not changed)

`sim/utils/sim_utils.py:61-65` (`traj2control`) computes each waypoint heading as `arctan2(Δforward, Δright)`. The state it builds is (forward, right, heading), so a straight plan gets heading π/2, not 0.
Measured: a constant 3 m/s straight plan at v = 3 m/s gives (acc, steer_rate) = (0.52, 0.40). The same plan with heading 0 gives (0.00, 0.00).
The original `init` commit (`arctan(Δforward/Δright)`) also gives π/2 for straight plans. Published HUGSIM numbers were therefore produced with this behaviour. The simulator is used unmodified.
