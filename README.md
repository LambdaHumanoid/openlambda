<p align="center">
  <a href="https://github.com/LambdaHumanoid">
    <img src="docs/assets/lambda-humanoid-logo.png" width="240" alt="Lambda-humanoid Team">
  </a>
</p>

<h1 align="center">Openlambda for Generalist Humanoid Learning</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2610.18950"><img src="https://img.shields.io/badge/arXiv-Paper-B31B1B" alt="arXiv Paper"></a>
  <a href="https://lambdahumanoid.github.io/"><img src="https://img.shields.io/badge/Project-Page-6950C8" alt="Project Page"></a>
  <a href="https://huggingface.co/papers/2610.18950"><img src="https://img.shields.io/badge/Hugging_Face-Paper-FFD21E" alt="Hugging Face Paper"></a>
  <a href="https://huggingface.co/lambda-humanoid"><img src="https://img.shields.io/badge/Hugging_Face-lambda--humanoid-FFD21E" alt="Hugging Face lambda-humanoid"></a>
  <a href="https://lambdahumanoid.github.io/#report-video"><img src="https://img.shields.io/badge/Video-Demo-2563EB" alt="Video Demo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-3DA639" alt="License: Apache 2.0"></a>
  <br>
  <a href="https://huggingface.co/lambda-humanoid/lambda0-midtrain-100k"><img src="https://img.shields.io/badge/🤗_Model-Pretrained_checkpoint-FFD21E" alt="Pretrained checkpoint"></a>
  <a href="https://huggingface.co/spaces/lambda-humanoid/HumanVerse-500-Viewer"><img src="https://img.shields.io/badge/🤗_Space-HumanVerse_viewer-FFD21E" alt="HumanVerse viewer"></a>
  <a href="https://github.com/LambdaHumanoid/OnboardMimic"><img src="https://img.shields.io/badge/🚀_WBC-OnboardMimic-181717" alt="OnboardMimic"></a>
  <a href="docs/robot_inference/README.md"><img src="https://img.shields.io/badge/📖_Guide-G1_Tutorial-0EA5E9" alt="Unitree G1 Tutorial"></a>
  <br>
  <a href="https://huggingface.co/lambda-humanoid/lambda0-simple-checkpoints"><img src="https://img.shields.io/badge/🤗_Model-SIMPLE_checkpoints-FFD21E" alt="SIMPLE checkpoints"></a>
  <a href="https://huggingface.co/datasets/lambda-humanoid/lambda0-simple-eval-docker"><img src="https://img.shields.io/badge/🤗_Docker-SIMPLE_eval-FFD21E" alt="SIMPLE evaluation Docker"></a>
  <a href="https://huggingface.co/lambda-humanoid/lambda0-humano100-100k"><img src="https://img.shields.io/badge/🤗_Model-HUMANO_all--in--one-FFD21E" alt="HUMANO all-in-one checkpoint"></a>
  <a href="https://huggingface.co/lambda-humanoid/lambda0-humano-checkpoints"><img src="https://img.shields.io/badge/🤗_Model-HUMANO_per--suite-FFD21E" alt="HUMANO per-suite checkpoints"></a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#results">Results</a> ·
  <a href="#get-started">Get started</a> ·
  <a href="#hardware-setup">Hardware</a> ·
  <a href="#data-alignment">Alignment</a> ·
  <a href="#todo">TODO</a> ·
  <a href="#citation">Citation</a>
</p>

<a id="abstract"></a>
<div align="center">

*λ₀ learns whole-body humanoid loco-manipulation from everyday human experience.*

</div>

<p align="center"><a id="demo"></a>
  <a href="docs/assets/lambda0-demo.mp4">
    <img src="docs/assets/lambda0-demo.gif" width="960" alt="λ₀ demo: human data capture transitions to humanoid object transport">
  </a>
</p>

<a id="news"></a>

## News

- **`2026.12.08`** 🥉 λ₀ ranks **3rd overall** on [LocoManiLab](https://locomanilab.github.io/) with **38.7% success**. Thanks to the LocoManiLab team for running the evaluation! See the [benchmark leaderboard](https://locomanilab.github.io/leaderboard.html).
- **`2026.12.07`** 🥇 λ₀ ranks **1st on both the ID and OOD joint-training leaderboards** of [HUMANO](https://symbiosis-robotics.github.io/HUMANO/benchmark.html), achieving **38.1% ID / 22.6% OOD success with one policy across all eight suites**. Thanks to the HUMANO / Symbiosis Robotics team for running the evaluation! See the [benchmark comparison](#simulation-benchmarks).
- **`2026.12.03`** 🤗 We add **[HUMANO](https://github.com/Symbiosis-Robotics/HUMANO)** (Unitree G1 SONIC + Dex3) data and post-training support, and release the **[HUMANO all-in-one checkpoint](https://huggingface.co/lambda-humanoid/lambda0-humano100-100k)** alongside per-suite **[HUMANO checkpoints](https://huggingface.co/lambda-humanoid/lambda0-humano-checkpoints)**.
- **`2026.11.26`** 🤗 We release the six-task **[SIMPLE checkpoints](https://huggingface.co/lambda-humanoid/lambda0-simple-checkpoints)** and prebuilt **[SIMPLE evaluation Docker image](https://huggingface.co/datasets/lambda-humanoid/lambda0-simple-eval-docker)**. See the [SIMPLE evaluation guide](docs/simple_evaluation.md) to get started.
- **`2026.11.16`** 📖 We release the **Unitree G1 terminal inference runtime and beginner tutorial** (from demonstration recording to policy deployment). See the [inference guide](docs/robot_inference/README.md) ([中文入门教程](docs/robot_inference/tutorial.zh-CN.md)).
- **`2026.11.11`** 🚀 We release **[OnboardMimic](https://github.com/LambdaHumanoid/OnboardMimic)**, an onboard WBC platform that brings **SONIC directly to Unitree G1’s Jetson**.
- **`2026.10.27`** 🤖 Real-robot demonstration collection for Unitree G1 is released. See the [collection guide](data_collection/robot/README.md) ([中文教程](data_collection/robot/docs/tutorial.zh-CN.md)).
- **`2026.10.21`** 🤗 The λ₀ report is featured in [Hugging Face Daily Papers](https://huggingface.co/papers/2610.18950).
- **`2026.10.14`** 🚀 **openlambda** is open-sourced with λ₀ training code, human data collection, motion alignment and [alignment examples](https://github.com/LambdaHumanoid/openlambda/releases/tag/v0.1.1).
- **`2026.10.13`** 📄 The [λ₀ report](https://arxiv.org/abs/2610.18950) is on arXiv: from everyday human experience to humanoid intelligence. The shape of **λ** echoes **人**, the Chinese character for “human”.
- **`2026.09.30`** 📄 [Towards a General Humanoid Loco-Manipulation Model via Egocentric Whole-Body Human Data Pretraining](https://arxiv.org/abs/2610.00438) is on arXiv.
- **`2026.09.29`** 📄 [EgoHumanoid-V2](https://arxiv.org/abs/2609.37181) and [EgoAlign](https://arxiv.org/abs/2609.38046) are on arXiv.

<a id="highlights"></a>

## Highlights

- 🌍 **HumanVerse:** 500 hours of robot-free capture across open-world scenes and tasks, pairing egocentric video with synchronized whole-body and hand motion.
- 🔗 **Robot-aligned data pipeline:** human video and motion are aligned to the robot's camera view and action space ([details](#data-alignment)).
- ⚡ **Cheaper data:** about **3.4×** collection throughput compared with robot teleoperation across representative task families (≈29 s vs. ≈100 s per demonstration).
- 🤖 **Strong transfer on Unitree G1:** **62.5%** real-world success and **80.4%** task progress over four tasks, +22.5 and +25.8 points over the strongest external baseline.

<a id="overview"></a>

## Overview

<p align="center">
  <a href="https://lambdahumanoid.github.io/#overview">
    <img src="docs/assets/lambda-teaser.png" width="1280" alt="λ₀ overview: HumanVerse, three-stage learning, and humanoid loco-manipulation results">
  </a>
</p>

λ₀ couples a shared vision–language backbone with an action expert. It takes a robot camera image, a language instruction and proprioception, and outputs whole-body motion tokens executed by [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) together with hand commands. Training runs in three stages:

| Stage | Data | Purpose |
| :--- | :--- | :--- |
| **I · Egocentric hand-motion pretraining** | Seven existing egocentric human datasets | Learn object interaction and articulated hand motion |
| **II · Robot-aligned whole-body human mid-training** | HumanVerse, aligned to the G1 observation and action spaces | Learn whole-body coordination from human experience |
| **III · Robot post-training** | 600 task-aligned human demonstrations (150 per task, held out from HumanVerse) plus native robot demonstrations | Ground the model in executable robot actions |

<details>
<summary><strong>Full pipeline figure</strong></summary>
<br>
<p align="center">
  <img src="docs/assets/framework.webp" width="1280" alt="λ₀ pipeline: robot-free human demonstrations, visual alignment, coarse-to-fine action alignment, policy learning and zero-shot whole-body loco-manipulation">
</p>
</details>

<a id="results"></a>

## Results

### Real-world evaluation

Real-world evaluation on Unitree G1 across four tasks (Close Laptop, Open Fridge, Pull Curtain, Close Drawer), 40 trials per method.

<table>
<tr>
<td width="50%" valign="top">

| Method | Success (%) | Progress (%) |
| :--- | ---: | ---: |
| GR00T N1.6 | 7.5 | 21.3 |
| Ψ₀ | 10.0 | 31.8 |
| StarVLA | 27.5 | 54.6 |
| π₀.₅ | 40.0 | 54.0 |
| **λ₀ (ours)** | **62.5** | **80.4** |

</td>
<td width="50%" valign="top">

| Training recipe | Success (%) | Progress (%) |
| :--- | ---: | ---: |
| No Stage I or II | 15.0 | 54.0 |
| Stages I + III | 22.5 | 59.9 |
| Stages II + III | 50.0 | 75.9 |
| **Full recipe (I + II + III)** | **62.5** | **80.4** |

</td>
</tr>
</table>

<a id="simulation-benchmarks"></a>

### Simulation benchmarks

Success rates (%, higher is better). Results checked on **2026-12-09**. **Bold** marks the best reported score among the models in each row; **—** means no result is reported in the linked sources for that model and setting. The OpenPI baseline is identified by its model version, **π₀.₅**. Model sizes are shown in billions of parameters (B).

| Benchmark | Tasks | Training / evaluation setting | π₀.₅ (OpenPI)<br>3+B | GR00T N1.7<br>~3B | λ₀ (ours)<br>~2.2B |
| :--- | ---: | :--- | ---: | ---: | ---: |
| [SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE#-simulation-benchmarking-results) | 6 | Core tasks · Levels 0–2 | 51.1 | — | **90.0** |
| [HUMANO](https://symbiosis-robotics.github.io/HUMANO/benchmark.html) | 100 | Joint · ID | — | 19.5 | **38.1** |
| HUMANO | 100 | Joint · OOD (HUMANO-Plus) | — | 14.1 | **22.6** |
| [LocoManiLab](https://locomanilab.github.io/leaderboard.html) | 234 | SONIC · Overall | 36.5 | 35.5 | **38.7** |

- **SIMPLE:** six tasks × three difficulty levels × 10 trials = 180 trials. λ₀ uses the best recorded configuration per task; see [Table 2 and Appendix D.2 of our report](https://arxiv.org/html/2610.18950). The published GR00T baseline is **N1.6 (48.9%)**, not N1.7. See the [evaluation guide](docs/simple_evaluation.md) for the released λ₀ checkpoints and runtime.
- **HUMANO:** **100 tasks across eight suites**. We report the **joint-training** protocol, using one policy across all suites. ID and OOD evaluate the same 100 tasks under different conditions and use the leaderboard's **100-task averages**. The leaderboard also reports ID 8-suite averages separately. [Leaderboard data](https://symbiosis-robotics.github.io/HUMANO/benchmark-data.js).
- **LocoManiLab:** the overall score weights all 234 tasks equally (100 seen tasks, 123 unseen tasks, 11 unseen-scene tasks), using SONIC without domain randomization. It is not the unweighted mean of the three split averages. [Reported scores](https://locomanilab.github.io/media/results/paper-20261017/table2_main_results/summary.csv).

<details>
<summary><strong>LocoManiLab generalization and domain randomization</strong></summary>

| Evaluation setting | Tasks | π₀.₅ (OpenPI)<br>3+B | GR00T N1.7<br>~3B | λ₀ (ours)<br>~2.2B |
| :--- | ---: | ---: | ---: | ---: |
| Seen tasks | 100 | 67.7 | 68.2 | **75.8** |
| Unseen tasks | 123 | **13.3** | 11.5 | 11.1 |
| Unseen scenes | 11 | **11.8** | 6.4 | 9.1 |
| Domain randomization · Overall | 100 | 60.5 | 54.2 | **63.1** |

Domain randomization is evaluated separately on 100 seen tasks across three randomization levels. [Reported randomization scores](https://locomanilab.github.io/media/results/paper-20261017/table3_domain_randomization/summary.csv).

</details>

### Transfer and scaling

- **Zero-shot transfer:** 76.2% progress on long-range loco-manipulation (EgoAlign) and 51.7% on whole-body loco-manipulation (EgoHumanoid-V2).
- **Data scaling:** with a fixed ~2.2B model, going from 5% to 100% of the human data lowers the minimum validation loss by 35.5% on the representative holdout and 40.6% on the clean holdout.

See the [project page](https://lambdahumanoid.github.io/) and the [report](https://arxiv.org/abs/2610.18950) for the full evaluation.

<a id="releases"></a>

## Releases

| Resource | Description | Link |
| :--- | :--- | :--- |
| Pretrained checkpoint | λ₀ after 100k mid-training updates, used to initialize the Stage III example | [🤗 lambda0-midtrain-100k](https://huggingface.co/lambda-humanoid/lambda0-midtrain-100k) |
| SIMPLE checkpoints | Six task-specific λ₀ checkpoints for the SIMPLE core benchmark | [🤗 lambda0-simple-checkpoints](https://huggingface.co/lambda-humanoid/lambda0-simple-checkpoints) |
| SIMPLE evaluation Docker | Prebuilt SIMPLE evaluation runtime image (`lambda0-simple-eval:v1`) | [🤗 lambda0-simple-eval-docker](https://huggingface.co/datasets/lambda-humanoid/lambda0-simple-eval-docker) |
| HumanVerse viewer | Browse 20 HumanVerse excerpts with egocentric RGB video and SMPL body and hand motion | [🤗 HumanVerse-500-Viewer](https://huggingface.co/spaces/lambda-humanoid/HumanVerse-500-Viewer) |
| Alignment examples | Four trajectories with data, reports and replay videos | [examples](data_collection/human/data_alignment/examples) · [v0.1.1 release](https://github.com/LambdaHumanoid/openlambda/releases/tag/v0.1.1) |
| Visual alignment examples | Three recordings with four-stage previews and synchronized motion | [Examples](#vision-alignment) |
| Hardware mounts | STL files for the G1–Revo2 adapters and the head-mounted GoPro bracket | [hardware/assets](data_collection/robot/hardware/assets) |

<a id="get-started"></a>

## Get started

```bash
git clone https://github.com/LambdaHumanoid/openlambda.git
cd openlambda
```

| Task | Guide |
| :--- | :--- |
| Train λ₀ | [Model setup](#lambda0-install) |
| Evaluate λ₀ on SIMPLE | [SIMPLE evaluation guide](docs/simple_evaluation.md) |
| Collect real-robot demonstrations | [G1 recorder and tutorial](data_collection/robot/README.md) |
| Run G1 policy inference from a terminal | [Inference overview](docs/robot_inference/README.md) · [中文入门教程](docs/robot_inference/tutorial.zh-CN.md) |
| Collect human data | [Hardware](#human-data-collection-hardware) → [Environment](#human-collection-environment) → [Recording](#human-data-collection) |
| Align and replay motion | [Environment](#robot-runtime-environment) → [Alignment](#action-alignment) |
| Align egocentric video | [Environment](#vision-alignment-environment) → [Alignment](#vision-alignment) |

### Beginner path: recording to deployment

Follow these stages in order; do not begin with robot execution.

1. **Set up separate environments:** [Python 3.11 model environment](#lambda0-install) with the `serve` extra, plus the [robot/SONIC environments](#robot-runtime-environment) when using hardware.
2. **Record one short demonstration:** follow the [G1 recording tutorial](data_collection/robot/docs/tutorial.zh-CN.md), then verify and export it. Expected export: `data.parquet`, `ego_view.mp4` and `episode.json`. Stopping the recorder does not stop the robot.
3. **Prepare the right data:** an exported aligned episode is directly usable for offline G1 inference. Training additionally needs canonical metadata and `lambda0 prepare`; see the [preparation distinction and expected outputs](docs/robot_inference/tutorial.zh-CN.md#2-录一段样例并准备离线输入). A new recording's statistics must not replace a checkpoint's training normalizer.
4. **Run local offline inference:** obtain a compatible checkpoint, processor and checkpoint-bound normalization bundle, start the existing `lambda0 serve`, then use [`check` and `predict`](docs/robot_inference/tutorial.zh-CN.md#4-用一份-json-连接同一个模型服务). This reads a recorded frame and saves predictions without publishing robot actions.
5. **Initialize the base controller deliberately, preview, then execute the policy:** follow the [terminal runtime guide](docs/robot_inference/tutorial.zh-CN.md#6-实时预览与显式执行). After offline prediction and camera/hand readiness checks, fresh SONIC startup requires an explicit physical controller initialization before live preview: `g1_debug` is only published in CONTROL, not WAIT_FOR_CONTROL. `run` then previews without publishing VLA actions, although the base controller is already active; only `run --execute` requests policy execution after controller, hand-unit and initial-pose gates. Know the [three different meanings of stop](docs/robot_inference/tutorial.zh-CN.md#7-三种停止不可混为一谈).

This guide covers the released tools and commands, not a turnkey hardware deployment. [Real G1 checkpoint inference on a recorded frame has passed](docs/robot_inference/README.md#verification-boundary). Users supply their own G1 task checkpoint, recording and hardware environment; the public SIMPLE checkpoints use a different action contract and cannot substitute for a G1 SONIC task checkpoint. Full on-robot hardware validation is outside this code-and-documentation release.

<a id="model-training"></a>

## λ₀ foundation model

<a id="lambda0-install"></a>
<a id="policy-environment"></a>

### Install and run λ₀

Requires Python 3.11 or 3.12. From the repository root:

```bash
PYTHON=python3.11 bash scripts/install.sh
source .venv/bin/activate
python scripts/test.py -p test_installation.py -v
```

This command selects the package-installation and CLI compatibility checks. To run the full root test suite, also install the robot-client dependencies:

```bash
python -m pip install -r scripts/requirements-robot-inference.txt
python scripts/test.py -v
```

Optional extras: `bash scripts/install.sh serve,tracking` enables HTTP inference and WandB; `fast` adds platform-dependent GPU kernels. Existing environments can still use `python -m pip install -e .` (or `.[serve]`, `.[tracking]`, `.[fast]`) from the repository root.

### Training

| Stage | Data selection | Training config |
| :--- | :--- | :--- |
| I · Pretraining | `configs/lambda0/pretrain/data.json` | `configs/lambda0/pretrain/train.json` |
| II · Mid-training | `configs/lambda0/midtrain/data.example.json` | `configs/lambda0/midtrain/train.json` |
| III · Post-training | `configs/lambda0/posttrain/data.example.json` | `configs/lambda0/posttrain/train.json` |

The Stage III example initializes from the raw weights in the [pretrained checkpoint](https://huggingface.co/lambda-humanoid/lambda0-midtrain-100k). Set `STAGE2_CHECKPOINT_DIR` to its downloaded directory.

From the repository root, set the paths required by the selected config, then prepare data and validate it (Stage I example). Relative paths in JSON configs resolve from the config file; command-line paths resolve from the current working directory:

```bash
python scripts/prepare.py --source-config configs/lambda0/pretrain/data.json \
  --data-root "$DATA_ROOT" --output "$BUNDLE_DIR"
python scripts/train.py --config configs/lambda0/pretrain/train.json --check-only
```

<details>
<summary><strong>Training data format</strong></summary>

Stage I expects first-person video and Parquet `observation.state` and `observation.valid_mask` fields, each with 138 coordinates per frame. Stage II and III examples expect canonical `observation.state`, `observation.valid_mask`, `action`, and `action.valid_mask` fields plus aligned video and metadata; the action and state dimensions follow the selected contract in `src/openlambda/models/action_specs.py`. Defaults are in `src/openlambda/recipes/`; editable examples are in `configs/lambda0/`.

Human collection outputs (`observation.pico.*`, `observation.images.gopro`) and alignment outputs (64-dimensional `action.motion_token`) require conversion before training. Stage II uses a 76-dimensional SONIC/Revo2 action contract, including hand commands. Conversion must supply aligned video, actions, proprioception, timestamps, task text, and validity masks. `lambda0 prepare` only bundles episodes already in the canonical format.

</details>

<a id="hardware-setup"></a>

## Hardware setup

<table width="100%">
<tr>
<td width="50%" valign="top">
<a id="human-data-collection-hardware"></a>
<h3>Human Hardware</h3>
<img src="docs/assets/hardware-human.gif" width="100%" alt="Animated human hardware tour: PICO headset, five body trackers and neck-mounted GoPro">
<details>
<summary>🔴 <strong>PICO 4 Ultra</strong></summary>

- **Tracking:** [PICO 4 Ultra](https://www.picoxr.com/global/products/pico4-ultra) + trackers<br>for whole-body and hand tracking
- **Software:** XRobo&#8203;Toolkit<br>[Setup&nbsp;guide](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/getting_started/vr_teleop_setup.md#step-1-install-xrobotoolkit) · [Python&nbsp;SDK](https://github.com/XR-Robotics/XRoboToolkit-PC-Service-Pybind)
- **Connec&#8203;tion:** same LAN as the PC<br>enable Head, Hand and Send

</details>
<br>
<details>
<summary>🔵 <strong>5× PICO Trackers</strong></summary>

- **Placement:** five trackers<br>both wrists, waist and both ankles
- **Calibration:** PICO Motion Tracker<br>pair and calibrate in the app ([guide](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/getting_started/vr_teleop_setup.md#motion-tracker-calibration))
- **Mode:** Full Body in XRobo&#8203;Toolkit<br>enable Hand tracking ([setup&nbsp;guide](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/getting_started/vr_teleop_setup.md#step-4-connect-the-pico-to-your-workstation))

</details>
<br>
<details>
<summary>🟠 <strong>GoPro</strong></summary>

- **Mount:** neck-mounted bracket<br>Example: [JD listing](https://item.jd.com/product/5qVT4d95gaChewMJeYVDKQ.html)
- **Alignment:** match height, pitch and framing to the robot camera
- **Connec&#8203;tion:** Bluetooth pairing and WiFi setup;<br>WiFi / COHN recording and download ([API](https://github.com/gopro/OpenGoPro))

</details>
</td>
<td width="50%" valign="top">
<a id="robot-data-collection-hardware"></a>
<h3>Robot Hardware</h3>
<img src="docs/assets/hardware-robot.gif" width="100%" alt="Animated robot hardware tour: Unitree G1, BrainCo Revo2 hands and head-mounted GoPro">
<details>
<summary>🟢 <strong>Unitree G1</strong></summary>

- **Platform:** [Unitree G1](https://www.unitree.com/g1/), 29 body DOF<br>excluding hands ([joint&nbsp;layout](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/resources/robots/g1_description/README.md))
- **Control:** [SONIC whole-body controller](https://github.com/NVlabs/GR00T-WholeBodyControl)<br>runs on an external Linux PC
- **Connec&#8203;tion:** wired or WiFi to the PC<br>via the ZMQ bridge

</details>
<br>
<details>
<summary>🔵 <strong>BrainCo Revo2</strong></summary>

- **Hand:** 6 active DOF per hand<br>11 including passive joints ([specs](https://brainco.tech/docs/revolimb-hand/en/revo2/parameters.html))
- **Software:** [official&nbsp;SDK](https://github.com/BrainCoTech/brainco-hand-sdk)<br>hand control and state feedback
- **Mount:** custom G1–Revo2 adapters<br>STL: [part 1](data_collection/robot/hardware/assets/Revo2-G1-1.stl) · [part 2](data_collection/robot/hardware/assets/Revo2-G1-2.stl)

</details>
<br>
<details>
<summary>🟠 <strong>GoPro</strong></summary>

- **Mount:** head-mounted bracket<br>STL: [part 1](data_collection/robot/hardware/assets/G1_GoPro_1.stl) · [part 2](data_collection/robot/hardware/assets/G1_GoPro_2.stl)
- **Alignment:** match height, pitch and framing to the human camera
- **Connec&#8203;tion:** USB control and video to robot;<br>wired / WiFi forwarding to host ([API](https://github.com/gopro/OpenGoPro))

</details>

</td>
</tr>
</table>

<a id="environment-setup"></a>

## Environment setup

Use separate environments for robot control, human collection, visual alignment, and [model training](#lambda0-install).

<a id="prerequisites"></a>

<a id="installation"></a>

<a id="robot-runtime-environment"></a>

<details>
<summary>🤖 <strong>Robot Control &amp; Data Collection</strong></summary>

### Host

Ubuntu 22.04 · NVIDIA driver **580+**.

**1. Install dependencies.**

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl build-essential cmake git git-lfs libgl1 libegl1 libegl-mesa0 libglib2.0-0 ffmpeg libyaml-cpp-dev libeigen3-dev libmsgpack-dev libzmq3-dev nlohmann-json3-dev libssl-dev zlib1g-dev
curl -LsSf https://astral.sh/uv/0.11.14/install.sh | sh
source "$HOME/.local/bin/env"
curl -fL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb
sudo dpkg -i /tmp/cuda-keyring.deb
sudo apt-get update
sudo apt-get install -y --no-install-recommends cuda-minimal-build-12-4
```

**2. Install TensorRT and ONNX Runtime.** Download `TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz` from [NVIDIA](https://developer.nvidia.com/tensorrt/download) to the repository root, then run:

```bash
sudo tar -xzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz -C /opt
curl -fL https://github.com/microsoft/onnxruntime/releases/download/v1.16.3/onnxruntime-linux-x64-1.16.3.tgz -o /tmp/onnxruntime.tgz
sudo tar -xzf /tmp/onnxruntime.tgz -C /opt
```

**3. Install environment.** Repeat the exports when opening a new terminal.

```bash
export TensorRT_ROOT=/opt/TensorRT-10.13.3.9
export onnxruntime_ROOT=/opt/onnxruntime-linux-x64-1.16.3
export CUDAToolkit_ROOT=/usr/local/cuda-12.4
export LD_LIBRARY_PATH="$TensorRT_ROOT/lib:$onnxruntime_ROOT/lib:$CUDAToolkit_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash data_collection/robot/setup/install_host.sh
```

**4. Activate environment.**

```bash
source sonic/.venv/bin/activate
```

### Robot

ARM64 · Ubuntu 20.04 · ROS 2 Foxy · Python 3.8.

**1. Install environment.**

```bash
sudo apt-get update
sudo apt-get install -y python3-dev python3-venv build-essential cmake git python3-colcon-common-extensions ros-foxy-rmw-cyclonedds-cpp ros-foxy-rosidl-generator-dds-idl libyaml-cpp-dev libssl-dev libgl1 libglib2.0-0
bash data_collection/robot/setup/install_robot.sh
```

**2. Activate environment.**

```bash
source /opt/ros/foxy/setup.bash
source .venv-robot/ros_ws/install/setup.bash
source .venv-robot/bin/activate
```

</details>
<br>
<a id="human-collection-environment"></a>

<details>
<summary>👤 <strong>Human Data Collection</strong></summary>

<p>Ubuntu 22.04 · Python 3.10.</p>

**1. Install environment.**

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates python3.10-dev python3.10-venv build-essential cmake git ffmpeg bluez network-manager
bash data_collection/human/setup/install.sh
```

**2. Activate environment.**

```bash
source .venv-human/bin/activate
```

</details>
<br>
<a id="vision-alignment-environment"></a>

<details>
<summary>🎨 <strong>Vision Alignment</strong></summary>

<p></p>

Tested on Linux with a 48 GB NVIDIA GPU. Allow about 35 GB of disk space. Requires [uv](https://docs.astral.sh/uv/getting-started/installation/), FFmpeg, and an NVIDIA driver compatible with CUDA 13.0; reuse these if already installed.

**1. Obtain model access.** Request access to [SAM 3.1](https://huggingface.co/facebook/sam3.1), then authenticate:

```bash
uvx --from huggingface_hub hf auth login
```

**2. Install the environments and models.**

```bash
bash data_collection/human/vision_alignment/setup/install.sh
```

The installer creates two isolated environments under `runtime/vision`: Python 3.12 for segmentation/rendering and Python 3.10 for inpainting. It downloads pinned models and verifies their checksums. The alignment command calls both environments automatically; no manual switching is needed.

Installation scripts, dependency pins, model manifests, and the SAM compatibility patch are in [`data_collection/human/vision_alignment/setup/`](data_collection/human/vision_alignment/setup/). Processing code, tests, and example motion files are in [`data_collection/human/vision_alignment/`](data_collection/human/vision_alignment/).

</details>
<br>

<a id="data-collection"></a>

<a id="human-data-collection"></a>

## Human data collection

**1. Prepare devices.**

Connect the host and PICO headset to the same network. Start the XRoboToolkit PC service on the host and the XRoboToolkit app on the headset, then enable body and hand tracking. Turn on the GoPro, enable Bluetooth pairing and select Video mode; the collector connects it to the host's WiFi network in the next step.

**2. Start recording.**

```bash
lambda-collect-human --task-name "{task_name}" --task "{task_instruction}"
```

Open `http://127.0.0.1:8080`. Enter the host's WiFi credentials if needed, then click **Prepare collection → Start recording → Save episode / Discard episode**. Wait for saving before recording again. Episodes are saved in LeRobot format to `data/{task_name}/`; new recordings append to the dataset.

**3. Check and synchronize data.**

```bash
lambda-sync-human --root "data/{task_name}"
```

Synchronizes motion and video at 50 Hz. Output: `data/{task_name}_synced/`; synchronization and quality reports: `meta/`.

<a id="robot-data-collection"></a>

## Real-robot data collection

Record G1/SONIC/Revo2 demonstrations with a wired GoPro. Video, robot states
and hand targets are saved on G1 during teleoperation, then aligned and exported
as Parquet and MP4 on the workstation.

Follow the [collection guide](data_collection/robot/README.md) or
[中文教程](data_collection/robot/docs/tutorial.zh-CN.md) to record your first episode.
The [data format reference](data_collection/robot/docs/data-format.md) covers the
44D state and 76D action layout for training adapters.

<a id="data-processing"></a>
<a id="data-alignment"></a>

## Data alignment

<a id="action-alignment"></a>

### Action alignment

<p align="center">
  <img src="docs/assets/action-alignment.webp" width="1280" alt="Action alignment: human motion, SONIC rollout initialization, kinematic reference correction with offline IK, dynamics-aware refinement with an MLP response model, aligned robot motion">
</p>

Four [example trajectories](data_collection/human/data_alignment/examples) and their [data, reports, and videos](https://github.com/LambdaHumanoid/openlambda/releases/tag/v0.1.1) are available. Each replay compares motion before (left) and after (right) alignment.

<table>
<tr>
<td width="50%">

https://github.com/user-attachments/assets/c4b43c5d-199a-447b-b0a3-afe6afe76d3e

</td>
<td width="50%">

https://github.com/user-attachments/assets/a7d8f8d4-a22a-40b6-816a-bf562f691720

</td>
</tr>
<tr>
<td width="50%">

https://github.com/user-attachments/assets/403659cc-2f87-4d60-bf84-14bf831a65d7

</td>
<td width="50%">

https://github.com/user-attachments/assets/71c1de99-8f2e-4ee1-875c-fe4be36db618

</td>
</tr>
</table>

**1. Align motion.**

The pipeline performs **human-reference alignment**, **robot-reference alignment**, and **dynamics-aware optimization**. For hand tasks, **H** first corrects SMPL collar, shoulder, and elbow poses using a uniformly scaled virtual body while preserving the original end-effector targets. Foot tasks encode the input SMPL directly without this correction; **K** and **D** retain their joint-space and motion-token optimization.

Place the input recording at `{task_name}/input.parquet`. Set `{endpoints}` to `hands` for hand alignment or `feet` for foot alignment.

```bash
lambda-align \
  --input "{task_name}/input.parquet" \
  --endpoints {endpoints} \
  --output "results/{task_name}"
```

Results are saved under `results/{task_name}/`: `data.parquet` contains the original human SMPL motion and aligned tokens; `run.json` records per-round metrics and the selected round.

**2. Replay motion.**

**SMPL replay:** encode the original human motion online, without human-reference correction, to simulate before alignment.

```bash
lambda-replay \
  --input "{task_name}/data.parquet" \
  --mode smpl \
  --output "results/{task_name}/before"
```

**Token replay:** replay the aligned motion tokens to simulate after alignment.

```bash
lambda-replay \
  --input "{task_name}/data.parquet" \
  --mode token \
  --output "results/{task_name}/after"
```

Each command saves `replay.mp4` in its output directory. Results may vary slightly between runs.

<a id="vision-alignment"></a>

### Visual alignment

The pipeline replaces human arms with rendered **G1 arms** while preserving the original gloves and hand–object contact. **[SAM 3.1](https://github.com/facebookresearch/sam3)** segments human arms and wrist trackers. **[DiffuEraser](https://github.com/lixiaowen-xw/DiffuEraser)** reconstructs the background.

Synchronized joint trajectories drive the G1 model through an approximate virtual camera. Wrist locations and segmentation masks then refine the rendered arms' placement in the image without changing the joint angles.

The examples below demonstrate visual alignment for closing a laptop, opening a fridge, and pulling a curtain. Each row shows **RGB → Mask → Inpainting → Robot-arm rendering**. Download the video and motion files to reproduce the results.

**Close Laptop** · [Video](https://github.com/user-attachments/assets/aee7625e-2b8a-4de2-9e74-f549cf8324f6) · [Motion](https://github.com/LambdaHumanoid/openlambda/raw/refs/heads/main/data_collection/human/vision_alignment/examples/close_laptop/motion.npz)

<table>
<tr>
<th width="25%">Human RGB</th>
<th width="25%">SAM 3.1 Mask</th>
<th width="25%">Inpainting</th>
<th width="25%">Robot-arm Rendering</th>
</tr>
<tr>
<td width="25%">

<img src="docs/assets/vision_alignment/close_laptop/rgb.webp" width="100%" alt="Close Laptop animation">

</td>
<td width="25%">

<img src="docs/assets/vision_alignment/close_laptop/mask.webp" width="100%" alt="Close Laptop animation">

</td>
<td width="25%">

<img src="docs/assets/vision_alignment/close_laptop/inpaint.webp" width="100%" alt="Close Laptop animation">

</td>
<td width="25%">

<img src="docs/assets/vision_alignment/close_laptop/render.webp" width="100%" alt="Close Laptop animation">

</td>
</tr>
</table>

**Open Fridge** · [Video](https://github.com/user-attachments/assets/f6b4d3b5-4d71-417d-8c4b-88fa4739a5a6) · [Motion](https://github.com/LambdaHumanoid/openlambda/raw/refs/heads/main/data_collection/human/vision_alignment/examples/open_fridge/motion.npz)

<table>
<tr>
<th width="25%">Human RGB</th>
<th width="25%">SAM 3.1 Mask</th>
<th width="25%">Inpainting</th>
<th width="25%">Robot-arm Rendering</th>
</tr>
<tr>
<td width="25%">

<img src="docs/assets/vision_alignment/open_fridge/rgb.webp" width="100%" alt="Open Fridge animation">

</td>
<td width="25%">

<img src="docs/assets/vision_alignment/open_fridge/mask.webp" width="100%" alt="Open Fridge animation">

</td>
<td width="25%">

<img src="docs/assets/vision_alignment/open_fridge/inpaint.webp" width="100%" alt="Open Fridge animation">

</td>
<td width="25%">

<img src="docs/assets/vision_alignment/open_fridge/render.webp" width="100%" alt="Open Fridge animation">

</td>
</tr>
</table>

**Pull Curtain** · [Video](https://github.com/user-attachments/assets/073e3d1b-ab19-477b-8bf5-5bdd19e8bfb3) · [Motion](https://github.com/LambdaHumanoid/openlambda/raw/refs/heads/main/data_collection/human/vision_alignment/examples/pull_curtain/motion.npz)

<table>
<tr>
<th width="25%">Human RGB</th>
<th width="25%">SAM 3.1 Mask</th>
<th width="25%">Inpainting</th>
<th width="25%">Robot-arm Rendering</th>
</tr>
<tr>
<td width="25%">

<img src="docs/assets/vision_alignment/pull_curtain/rgb.webp" width="100%" alt="Pull Curtain animation">

</td>
<td width="25%">

<img src="docs/assets/vision_alignment/pull_curtain/mask.webp" width="100%" alt="Pull Curtain animation">

</td>
<td width="25%">

<img src="docs/assets/vision_alignment/pull_curtain/inpaint.webp" width="100%" alt="Pull Curtain animation">

</td>
<td width="25%">

<img src="docs/assets/vision_alignment/pull_curtain/render.webp" width="100%" alt="Pull Curtain animation">

</td>
</tr>
</table>

**Align a recording.**

Save the video as `{task_name}/rgb.mp4` and its synchronized motion as `{task_name}/motion.npz`. The NPZ contains `body_q` (29 G1 joint angles in radians per frame), `joint_names`, and `fps` matching the video.

```bash
runtime/vision/.venv-sam/bin/lambda-visual-align \
  --video "{task_name}/rgb.mp4" \
  --motion "{task_name}/motion.npz" \
  --runtime "runtime/vision" \
  --output "results/{task_name}"
```

Results are saved under `results/{task_name}/`: `aligned.mp4` contains the aligned video; `run.json` records settings and completed stages.

<p></p>

<a id="deployment"></a>

## Inference

`python scripts/serve.py` (also `lambda0 serve`) takes camera observations, language instructions, and proprioceptive state, and returns actions for the checkpoint's configured action space. It does not send actuator commands. Motion-level simulation replay is available under [Action alignment](#action-alignment).

For the six SIMPLE core tasks, use [`scripts/eval_simple.py`](scripts/eval_simple.py) with the prebuilt [SIMPLE evaluation Docker image](https://huggingface.co/datasets/lambda-humanoid/lambda0-simple-eval-docker) and the [six-task SIMPLE checkpoints](https://huggingface.co/lambda-humanoid/lambda0-simple-checkpoints). The [SIMPLE evaluation guide](docs/simple_evaluation.md) covers checkpoint setup, Docker usage, task-specific normalization, evaluation settings and result validation.

For G1/Revo2, use the terminal-only [`scripts/infer_robot.py`](scripts/infer_robot.py) client with the existing model service and [`configs/robot_inference/lambda0_g1.json`](configs/robot_inference/lambda0_g1.json). Start with [offline inference, live preview and explicit execution](docs/robot_inference/README.md), or the [Chinese beginner tutorial](docs/robot_inference/tutorial.zh-CN.md). SONIC, hardware SDKs and weights remain external, separately licensed dependencies; local protocol checks are not evidence of safe physical operation.

<a id="todo"></a>
<a id="workflow--release-checklist"></a>
<a id="release-status"></a>
<a id="data-conversion"></a>
<a id="humanverse"></a>

## Open-source checklist

This checklist covers the code, model assets and documentation included in this release. Full experiment reproduction, a complete six-task benchmark rerun and on-site robot acceptance are not prerequisites for releasing these components. Validation results and limitations are documented separately.

- [x] Human data collection, synchronization and motion alignment
- [x] Real-robot demonstration recording on G1
- [x] Pretrained checkpoint on Hugging Face
- [x] HumanVerse sample data on Hugging Face
- [x] **Hardware guides:** assembly, calibration, connectivity checks and troubleshooting for the human and robot setups
- [x] Visual alignment with SAM 3.1, background inpainting and G1 arm rendering
- [x] **Data conversion:** episode validation and converters from human and robot recordings to the canonical training format
- [x] **Post-training:** complete Stage III post-training and policy evaluation workflows
- [x] **SIMPLE evaluation:** release the evaluation pipeline and a guide for reproducing results on the six SIMPLE core tasks
- [x] **Deployment:** connect policy outputs to the robot controller with runtime monitoring and safety checks
- [x] **Beginner tutorial:** [recording-to-inference guide](#beginner-path-recording-to-deployment), including environment setup, terminal commands, expected outputs, troubleshooting and safety instructions; users provide their own compatible G1 model, recordings and hardware.

> [!NOTE]
> Due to data licensing, privacy and institutional policy constraints, the full pretraining and HumanVerse mid-training datasets are not publicly released at this time. The Stage I and II code and configurations are provided as a reference for the training recipe.

<a id="community"></a>

## Community

<table>
<tr>
<td valign="middle">

Join our WeChat community to discuss humanoid intelligence, human data, and λ₀.

For bug reports and feature requests, please open a [GitHub issue](https://github.com/LambdaHumanoid/openlambda/issues).

</td>
<td width="240" align="center" valign="middle">
  <img src="https://raw.githubusercontent.com/LambdaHumanoid/.github/main/assets/wechat-community-qr.png" width="200" alt="Lambda0 WeChat community QR code">
  <br>
  <sub>微信扫码加入 Lambda0 交流群</sub>
</td>
</tr>
</table>

<a id="citation"></a>

## Citation

If you find λ₀ or openlambda useful in your research, please cite our report:

```bibtex
@misc{lambdahumanoidteam2026lambda0scalingopenworldegocentric,
  title         = {$\lambda_0$: Scaling Open-World Egocentric Human Data for Humanoid Loco-Manipulation},
  author        = {{Lambda-humanoid Team}},
  year          = {2026},
  eprint        = {2610.18950},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.18950},
}
```

### Related works

| Paper | arXiv |
| :--- | :--- |
| **Towards a General Humanoid Loco-Manipulation Model via Egocentric Whole-Body Human Data Pretraining** | [2610.00438](https://arxiv.org/abs/2610.00438) |
| **EgoHumanoid-V2:** Human-to-Humanoid Transfer of Coordinated Whole-Body Skills for Loco-Manipulation | [2609.37181](https://arxiv.org/abs/2609.37181) |
| **EgoAlign:** Bridging the Human-Humanoid Gap for Long-Range Loco-Manipulation | [2609.38046](https://arxiv.org/abs/2609.38046) |

```bibtex
@article{xu2026generalhumanoidlocomanipulationmodel,
  title   = {Towards a General Humanoid Loco-Manipulation Model via Egocentric Whole-Body Human Data Pretraining},
  author  = {Xu, Chongyang and Wu, Zhao and Chen, Jin and Jiang, Yiming and Ye, Jinhui and Jiang, Yuming and Zhang, Shifeng and Feng, Ziliang and Xu, Mu and Chen, Yilun and Lu, Li and Hoi, Steven C. H.},
  journal = {arXiv preprint arXiv:2610.00438},
  year    = {2026}
}

@article{chen2026egohumanoidv2,
  title   = {{EgoHumanoid-V2}: Human-to-Humanoid Transfer of Coordinated Whole-Body Skills for Loco-Manipulation},
  author  = {Chen, Jin and Jiang, Yiming and Xu, Chongyang and Shi, Modi and Peng, Shijia and Chen, Li and Li, Tianyu and Xu, Mu and Chen, Yilun and Hoi, Steven and Li, Hongyang},
  journal = {arXiv preprint arXiv:2609.37181},
  year    = {2026}
}

@article{jiang2026egoalign,
  title   = {{EgoAlign}: Bridging the Human-Humanoid Gap for Long-Range Loco-Manipulation},
  author  = {Jiang, Yiming and Chen, Jin and Xu, Chongyang and Chen, Yilun and Hao, Aimin and He, Yisheng},
  journal = {arXiv preprint arXiv:2609.38046},
  year    = {2026}
}
```

---

<a id="acknowledgments"></a>

## Acknowledgments

openlambda builds on the following open-source projects and prior work. We thank their authors for making them available.

| Area | Projects |
| :--- | :--- |
| Policy learning | [X-VLA](https://github.com/2toinf/X-VLA), [StarVLA](https://github.com/starVLA/starVLA) |
| Whole-body control | [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) |
| Human data collection | [XRoboToolkit](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client), [Open GoPro](https://github.com/gopro/OpenGoPro) |
| Robot data collection | [Unitree G1](https://www.unitree.com/g1/) model files |
| Motion alignment | [EgoHumanoid-V2](https://opendrivelab.com/EgoHumanoid-V2/), [EgoAlign](https://lambdahumanoid.github.io/EgoAlign/) |

See [NOTICE](NOTICE) for detailed source and asset attributions.

<a id="license"></a>

## License

openlambda is released under the [Apache License 2.0](LICENSE).

Third-party components keep their original licenses:

- The Unitree G1 model files in [`data_collection/robot/hardware/model`](data_collection/robot/hardware/model) are licensed under the [BSD 3-Clause License](data_collection/robot/hardware/model/LICENSE).
- SONIC, hardware SDKs and model weights are installed separately and are subject to their own licenses and terms.
