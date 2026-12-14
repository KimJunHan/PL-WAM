# AlpaSim install on kimjunhan-ws2-0 (no sudo), 2026-12-14

AlpaSim is NVIDIA's closed-loop simulator for the Alpamayo models.
Official repo: <https://github.com/NVlabs/alpasim> (Apache-2.0). Commit used: `cce331e` ("Scenario rules and rollout scoring (v2026.12.1)").
Citation: AlpaSim is cited as `@software{alpasim_2025}` (GitHub, October 2025). It is not a journal or conference paper.
The 2026 challenge is `@misc{alpasim_challenge_2026}` (a Hugging Face space).

## Status

| Part | Status |
|---|---|
| Python workspace (wizard, runtime, controller, physics, driver, eval, transfuser plugin, `utils_rs`) | installed, imports OK |
| NuRec renderer (`nvcr.io/nvidia/nre/nurec-ga:26.10.00`, closed container image) | **cannot run here**: no container runtime works without sudo (see below) |
| Scene data (`nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`, gated) | **not downloaded**: the stored HF account has no access (`GatedRepoError`). The user must request access on the dataset page. Terms were not accepted on the user's behalf. |
| Driver policies (VaVAM, Alpamayo, ...) | not downloaded (not needed for PL-WAM) |
| GPU test | not run (GPUs reserved for the nuScenes pipeline) |

## What blocks a run

1. **Container runtime.** The wizard's only local deploy is `docker compose` (`deploy=local`), plus Slurm+pyxis and Slurm+enroot for clusters.
   On this server:
   - `docker`, `podman`, `apptainer`, `singularity` and `enroot` are not installed. There is no Slurm.
   - The server itself runs inside a container (the root fs is a containerd overlay).
   - Unprivileged user namespaces work (`unshare -Ur true` succeeds), but user `irteam` has no `/etc/subuid` / `/etc/subgid` range. So rootless docker or podman cannot map users.
   - Apptainer 1.6.0 from conda-forge installs and can pull images. `apptainer exec` then fails with `ERROR: Failed to set mount propagation: Permission denied`: the outer container does not allow the mount calls. Same with `--userns`.
   - What is missing: Docker Engine + compose plugin + NVIDIA Container Toolkit, or a container runtime allowed to mount inside this container. Either one needs an administrator. AlpaSim's docs require Docker usable without sudo (docker group).
2. **Scene access.** The dataset is gated. Request access at <https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec> with the account whose token is stored here.
3. The NuRec image itself is pullable anonymously (the `nvcr.io` token endpoint and tag list answer without login; tags `26.10.00`, `26.10`, `latest`). It was not pulled. Its NGC licence terms still apply to whoever pulls it.

Driver 580.196.11 meets the NuRec 26.10 requirement (R580+).

## Scenes, rig and metrics

- **Scenes:** NuRec reconstructions of NVIDIA PhysicalAI-AV drives (USDZ artifacts). Suites: `public_2601` (913 clips, recommended), `public_2601_eval_filtered` (875), `public_2604` (1,606), `public_2507` (legacy). See `data/scenes/README.md`. There are no nuScenes, NAVSIM or Bench2Drive scenes.
- **Camera rig:** NVIDIA Hyperion names (`camera_front_wide_120fov`, `camera_cross_left/right_120fov`, `camera_rear_left/right_70fov`, `camera_front_tele_30fov`, ...). This is not the nuScenes rig.
  A driver can request extra pinhole cameras with `extra_cameras` (`rig_to_camera` + `intrinsics`). The Transfuser plugin does this to get a NAVSIM-like rig (`plugins/transfuser_driver/.../transfuser_configs.yaml`).
- **Metrics** (`docs/OPERATIONS.md`): `collision_at_fault`, `collision_rear`, `offroad` (binary); `dist_to_gt_trajectory` (max over time); `duration_frac_20s`; `avg_dist_between_incidents(_at_fault)`; scenario-rule penalties (stop sign, red light, hold); the AlpaSim score / DrivingScore.

## What PL-WAM would need on AlpaSim

1. A driver plugin (gRPC driver service, like `plugins/transfuser_driver`). It receives camera frames + ego history and returns a trajectory.
2. A six-camera nuScenes-like rig via `extra_cameras`. The rig poses must be given in the AlpaSim rig frame, and the image size must be 1600×900 (or any size, resized to 896×448 for the VLM).
3. The same VLM path as on HUGSIM (`tools/hugsim_adapter/plwam_vlm_online.py`): previous frame 1.0 s back from the driver's frame history, ego state from AlpaSim egomotion, command from the route.
4. A domain caveat: the scenes are a different fleet, cities and sensors (PhysicalAI-AV). The thesis evaluates only on nuScenes, NAVSIM, Bench2Drive and HUGSIM. An AlpaSim run would be out-of-domain and outside the thesis benchmarks.

## Exact commands

```bash
# 0) repo (read-only use of the official code)
mkdir -p /home1/irteam/data-vol1/github/ext && cd /home1/irteam/data-vol1/github/ext
git clone --depth 1 https://github.com/NVlabs/alpasim.git          # commit cce331e

# 1) conda env with uv >= 0.9.17, rust, git-lfs; gcc 13 because the server has no system cc (rust build scripts need a linker)
mamba create -y -p /home1/irteam/data-vol1/envs/alpasim -c conda-forge python=3.12 "uv>=0.9.17" rust git git-lfs
mamba install -y -p /home1/irteam/data-vol1/envs/alpasim -c conda-forge "gcc_linux-64=13.*" "gxx_linux-64=13.*"

# 2) workspace install (protos, utils_rs, all core packages + transfuser plugin, transformers patches)
source /home1/irteam/data-vol1/github/PseudoLanguage-WAM/tools/alpasim_adapter/alpasim_env.sh   # uv venv/cache under envs/alpasim, CC/linker
cd $ALPASIM_ROOT && nice -n 19 ionice -c3 bash -c 'source setup_local_env.sh'                     # ends with "Setup complete"
$UV_PROJECT_ENVIRONMENT/bin/python -c "import alpasim_wizard, alpasim_runtime, alpasim_grpc, utils_rs"

# 3) rootless runtime check (fails here; kept to show what was tried)
mamba create -y -p /home1/irteam/data-vol1/envs/alpasim/apptainer -c conda-forge apptainer squashfuse fuse-overlayfs squashfs-tools
export PATH=/home1/irteam/data-vol1/envs/alpasim/apptainer/bin:$PATH APPTAINER_CACHEDIR=/home1/irteam/data-vol1/envs/alpasim/apptainer-cache
apptainer pull alpine.sif docker://alpine:3.20      # works
apptainer exec alpine.sif true                      # ERROR: Failed to set mount propagation: Permission denied

# 4) once Docker (+compose, NVIDIA Container Toolkit) is provided and HF access is granted, the official tutorial run:
#    bash data/download_vavam_assets.sh --model vavam-b
#    uv run alpasim_wizard deploy=local topology=1gpu driver=vavam wizard.log_dir=$PWD/tutorial
```
