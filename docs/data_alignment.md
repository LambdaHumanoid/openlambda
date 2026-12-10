# Data alignment guide

[← Back to OpenLambda](../README.md#data-alignment)

Set up the [robot runtime](../README.md#robot-runtime-environment) for action alignment and the [vision environment](../README.md#vision-alignment-environment) for visual alignment.

<a id="action-alignment"></a>

## Action alignment

<p align="center">
  <img src="assets/action-alignment.webp" width="1280" alt="Action alignment: human motion, SONIC rollout initialization, kinematic reference correction with offline IK, dynamics-aware refinement with an MLP response model, aligned robot motion">
</p>

Four [example trajectories](../data_collection/human/data_alignment/examples) and their [data, reports, and videos](https://github.com/LambdaHumanoid/openlambda/releases/tag/v0.1.1) are available. Each replay compares motion before (left) and after (right) alignment.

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
  --input "results/{task_name}/data.parquet" \
  --mode smpl \
  --output "results/{task_name}/before"
```

**Token replay:** replay the aligned motion tokens to simulate after alignment.

```bash
lambda-replay \
  --input "results/{task_name}/data.parquet" \
  --mode token \
  --output "results/{task_name}/after"
```

Each command saves `replay.mp4` in its output directory.

<a id="vision-alignment"></a>

## Visual alignment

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

<img src="assets/vision_alignment/close_laptop/rgb.webp" width="100%" alt="Close Laptop animation">

</td>
<td width="25%">

<img src="assets/vision_alignment/close_laptop/mask.webp" width="100%" alt="Close Laptop animation">

</td>
<td width="25%">

<img src="assets/vision_alignment/close_laptop/inpaint.webp" width="100%" alt="Close Laptop animation">

</td>
<td width="25%">

<img src="assets/vision_alignment/close_laptop/render.webp" width="100%" alt="Close Laptop animation">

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

<img src="assets/vision_alignment/open_fridge/rgb.webp" width="100%" alt="Open Fridge animation">

</td>
<td width="25%">

<img src="assets/vision_alignment/open_fridge/mask.webp" width="100%" alt="Open Fridge animation">

</td>
<td width="25%">

<img src="assets/vision_alignment/open_fridge/inpaint.webp" width="100%" alt="Open Fridge animation">

</td>
<td width="25%">

<img src="assets/vision_alignment/open_fridge/render.webp" width="100%" alt="Open Fridge animation">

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

<img src="assets/vision_alignment/pull_curtain/rgb.webp" width="100%" alt="Pull Curtain animation">

</td>
<td width="25%">

<img src="assets/vision_alignment/pull_curtain/mask.webp" width="100%" alt="Pull Curtain animation">

</td>
<td width="25%">

<img src="assets/vision_alignment/pull_curtain/inpaint.webp" width="100%" alt="Pull Curtain animation">

</td>
<td width="25%">

<img src="assets/vision_alignment/pull_curtain/render.webp" width="100%" alt="Pull Curtain animation">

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

