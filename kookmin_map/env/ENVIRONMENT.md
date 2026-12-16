# Runtime environment

This repository runs with Docker Compose. The 2 containers are as follows.

| Service | Image | GPU | Role |
|---|---|---|---|
| `carla` | `carlasim/carla:0.9.15` | GPU0 | CARLA 0.9.15 simulator server (port 2000; experiments in the Kookmin University world use a separate server on 2100) |
| `sv` | `sv-hipad-aw:humble` (built from `docker/Dockerfile`) | GPU1 | ROS 2 Humble + Autoware Universe + HiP-AD venv (`/opt/hipad-venv`) + reinforcement learning |

## Verified versions (2026-11-30)
- Host: Ubuntu 22.04, NVIDIA RTX 3080 Ti × 2, Docker + nvidia-container-toolkit
- Container: Ubuntu 22.04.5, Python 3.10.12, CUDA 11.7 (for compiling extensions) + CUDA 12 from the base image
- Key packages: torch 1.13.0+cu117, mmcv-full 1.7.1, mmdet 2.28.2, mmdet3d 1.0.0rc6, flash_attn 2.7.0.post2, numpy 1.23.5, stable_baselines3 2.3.2, gymnasium 0.29.1, carla 0.9.15
- Full list: `env/requirements-hipad-venv.lock.txt` (`pip freeze --local`; for reference. Follow the order in the Dockerfile to install. mmdet3d and flash-attn need special build options)
- HiP-AD: https://github.com/nullmax-vision/HiP-AD @ `9610ed83a89145433fe77da04a0077b42013994c`
  Download the checkpoint `hipad_stage2.pth` (Bench2Drive) as described in the original repository and place it in `~/hipad_ckpts/` (it is not included in this repository or on HF).

## First installation
```bash
# 1) Host kernel buffers (required for CycloneDDS)
sudo bash docker/install_sysctl.sh
# 2) Build the image (~30 min because flash-attn is built from source)
docker compose build sv
# 3) Location of external data (see volumes in docker-compose.yml)
#    ~/hipad_ckpts/hipad_stage2.pth        HiP-AD checkpoint
#    ~/autoware_data/maps/<Map>/           Autoware and CARLA maps (the Kookmin University map comes from the HF dataset)
cp env/.env.example .env   # edit the values if needed
docker compose up -d
docker compose exec sv bash
```

## Quick check
```bash
python smoke_test.py --dummy                 # load the model + inference on black images (CARLA not needed)
python tests/test_aw_convert.py              # coordinate conversion test
python3 rl/train_compare.py --algo ppo --seed 0 --steps 20000 --reward_v 6 --mods occl,rlag --eval_eps 2   # RL smoke test
```

## Kookmin University CARLA world (experiments S8–S9)
```bash
# Load the Kookmin University OpenDRIVE + props world on the CARLA server at port 2100
AW_CARLA_MAP_DIR=/root/autoware_data/maps/Kookmin_carla_3d python3 scripts/load_kookmin_world.py
```

## HD map pipeline (sonata/hdmap)
GLIM SLAM uses a separate image (`docker/glim.Dockerfile`); the other stages used the host Python (QGIS/GDAL, laspy, Open3D) and `sonata/slam/.venv`. The raw bag (53 GB) and the images are not released because they contain personal information (pedestrian faces, licence plates).
