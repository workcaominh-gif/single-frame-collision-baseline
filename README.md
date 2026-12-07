# Naive one-frame collision baseline

The simplest learned model: one RGB frame in, one collision-risk number out, from an ImageNet ResNet18 whose last layer is replaced and fine-tuned. No motion, no vehicle mask, no history. On the official Nexar test it scores AP 0.740 / AUC 0.770 (11.2 M parameters): well above the time-to-collision rule (0.593) and well below every model that sees motion or time (0.82 to 0.89). It answers 'how much do you get from a single picture?'. Full comparison: [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/).

## Demo

<!-- inline-videos -->
**Demo video** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/7ae0d140-0a39-4051-85f6-b4a1c849c46c


[Demo video, mp4](media/demo.mp4). Left: a Nexar clip (10 s). Right: this model's saved risk over time, its warning level (yellow line, 0.073) and danger level (red line, 0.803), the annotator's alert time and the marked collision. Only saved model outputs are drawn (`demo_data/clips.json`); nothing is predicted when you render. Re-render with `python scripts/render_demo.py --out media/demo.mp4`.

| Clip | Kind | Marked | First time at or above the warning level | Peak risk |
|---|---|---|---|---|
| 00665 | collision | collision marked at 8.0 s | 0.07 s | 0.96 |
| 01333 | normal driving | no collision | 0.13 s | 0.84 |
| 00546 | collision | collision marked at 8.0 s | 0.00 s | 1.00 |

These three clips come from our held-out split of Nexar's training videos (fixed seed, not hand-picked), not from the official test. Three clips illustrate behaviour; they are not a measurement. The warning and danger levels come from the comparison site's data file (`thresholds`, computed over 1,344 clips); how they were chosen is not documented in the source files, so treat them as illustrative (unverified). Clips are Nexar's, see NOTICE.md.

## Results

Official Nexar test, 1,344 clips, half ending just before a collision. One training run per model [1][2]. This model in bold; the other rows are the models of [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/), which has the full comparison and the interactive site.

| Rank | System | Params | Public mAP | Private mAP | All AP | All AUC | False alarms at 80% recall |
|---|---|---|---|---|---|---|---|
| 1 | BADAS-Open (V-JEPA 2 ViT-L), run by us | 331.6 M | 0.908 | 0.900 | 0.903 | 0.906 | 15.9% |
| 2 | ViT-S student distilled from BADAS-Open (ours) | 21.9 M | 0.893 | 0.886 | 0.891 | 0.903 | 15.2% |
| 3 | Two-frame (3rd place) + time horizons (ours) | 22.6 M | 0.878 | 0.885 | 0.882 | 0.880 | 19.6% |
| 4 | Two-frame, yes/no labels (ours) | 22.6 M | 0.855 | 0.879 | 0.868 | 0.878 | 18.5% |
| 5 | ViT-S, no teacher (ours) | 21.9 M | 0.848 | 0.855 | 0.857 | 0.867 | 23.5% |
| 6 | Two-frame features + GRU (ours) | 23.6 M | 0.823 | 0.853 | 0.844 | 0.863 | 22.5% |
| 7 | Two-frame + RiskProp (ours) | 22.6 M | 0.805 | 0.816 | 0.819 | 0.812 | 31.1% |
| 8 | X3D-S video network (ours) | 3.0 M | 0.709 | 0.809 | 0.771 | 0.775 | 41.8% |
| **9** | **Naive: one frame (baseline)** | **11.2 M** | **0.737** | **0.750** | **0.740** | **0.770** | **40.2%** |
| 10 | Time-to-collision rule | none | 0.612 | 0.604 | 0.593 | 0.591 | 100% |

Public and private mAP follow Nexar's own grouping; the 'All' columns pool every clip. Parameter counts and the false-alarm column are from [1].

Sources (paths in the private research repo these were extracted from):
1. `docs/BENCHMARK.md`, section 'Current result' (official Nexar test, 1,344 clips; one training run per model).
2. `webui/data/models.js` (the comparison site's per-model official numbers; every number for this model matches [1]).

## What worked / what failed

- A single frame is informative: AP 0.740 against 0.593 for the TTC rule [1].
- Motion matters: flow plus a vehicle mask (two-frame model, yes/no labels) lifts AP to 0.868 and the best video model to 0.891 [1].
- It raises many false alarms: 40.2% of normal clips at 80% recall [1]. In the demo its saved risk peaks at 0.84 on the normal clip 01333 (its warning level is 0.073).
- Single seed; differences around 0.01 between rows are not reliable [1].

## How it works

```mermaid
flowchart LR
    F[one RGB frame 144x256] --> P[pad to square, crop 224, ImageNet normalise]
    P --> R[ResNet18, fc 512 to 1]
    R --> S[sigmoid risk]
    S --> M[average of the last 3 frames]
```

- `fcw_zoo.SingleFrame`: torchvision ResNet18 (ImageNet weights) with `fc` replaced by `Linear(512, 1)`. Only the RGB channels of the stored feature array are used (`prepare_full`): padded to 256x256, cropped to 224, normalised; training adds a random flip, crop offset and photometric jitter.
- Labels (`binary_target`): in a collision clip every frame from the annotator's alert time to the collision is 1 and earlier frames are not used; every frame of a normal clip is 0.
- Training (`train_naive`): AdamW, learning rate 1e-4 for the whole network (1e-3 x 0.1), 4 random frames per clip per epoch, batch 32, 15 epochs; the best validation epoch (false alarms capped at 10%) is kept.
- Scoring: risk at the last frame of each official clip after the 3-frame causal average.

## How to train

Needs the Nexar dataset (about 25 GB of training videos) and a GPU. Features (frames at 10 fps, flow, vehicle masks) are built once by `fcw_lab.build_features` (needs `ultralytics` and a YOLOv8m-seg weight file you supply).
```python
import sys; sys.path.insert(0, "src/fcw")
import fcw_lab as L, fcw_zoo as Z, torch
# df = L.load_metadata(DATA); split = L.make_split(df); L.build_features(df, split, FEAT, yolo)   (see fcw_lab.py)
parts = {p: L.load_clips(FEAT, p) for p in ("train", "val", "test")}
device = torch.device("cuda")
model, best = Z.fit("naive", Z.SingleFrame, Z.train_naive, parts, device, "work", epochs=15)
scores = Z.score_system(model, parts["test"], device)
```
This ran in a Colab notebook (see the zoo repo's `notebooks/`); it was not re-run end to end after the code was copied here (unverified).

## How to run

Commands below were run from a clean shell with Python 3.11 in a virtual environment that already had torch 2.15.0, numpy 2.4.6, opencv 5.1.0 and timm 1.0.31 (versions as in `requirements.txt`); nothing was downloaded for the check. Commands marked (unverified) were not run.

torchvision downloads the ResNet18 ImageNet weights (about 45 MB) on first use; the check here used the copy already in its cache.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke.py                              # builds the model, runs a synthetic batch and one training step
python scripts/render_demo.py --out media/demo.mp4
```


## Checkpoints

No PyTorch weights of this model were found on the machine used to prepare this repo, and none appears in the cloud-drive checkpoint listing (searched by name). See `release/CHECKPOINTS.md` and `release/DRIVE_CHECKPOINTS_WANTED.txt`.

## Data and licences

Nexar Dashcam Collision Prediction dataset (Nexar Open Data License; citation in NOTICE.md). Other third-party code and models are listed in NOTICE.md. Our code is MIT (LICENSE).

## Limitations

- No memory: the same frame always gets the same risk.
- False alarms: it fires on busy normal scenes (40.2% of normal clips flagged at 80% recall).
- Trained and tested on one dashcam source (Nexar); no claim for other cameras or countries.
- One training run, no confidence interval; scored at the last frame of each clip only.

## Citation of work built on

- He et al., Deep Residual Learning for Image Recognition, CVPR 2016 (ResNet18).
- Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
