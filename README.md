# Lyft Motion Prediction for Autonomous Vehicles

**Kaggle Competition:** [Lyft Motion Prediction – Autonomous Vehicles](https://www.kaggle.com/competitions/lyft-motion-prediction-autonomous-vehicles)

This repository contains a PyTorch-based solution for predicting future agent trajectories in autonomous driving scenarios. The project leverages the Lyft Level 5 Prediction dataset and implements a rasterization-based approach combined with deep learning for multi-modal trajectory forecasting.

## Overview

The goal is to predict the future positions of agents (vehicles and pedestrians) over a 5-second horizon, given their historical trajectories and the scene context. The solution outputs multiple plausible future trajectories with associated confidence scores.

### Key Features
- **Rasterization-based representation** – encodes HD-maps, agent history, and scene context as images
- **ResNet backbone** – leverages ImageNet-pretrained ResNet (18/34/50) with multi-channel input
- **Multi-modal predictions** – outputs multiple possible future trajectories (default: 3 modes)
- **Confidence scores** – learns per-mode confidence via softmax
- **Efficient data loading** – worker-safe `LazyAgentDataset` for handling large-scale zarr data
- **Negative multi-log-likelihood loss** – optimizes for multi-modal distribution matching

## Table of Contents
- [Installation](#installation)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Implementation Approach](#implementation-approach)
  - [Data Pipeline](#data-pipeline)
  - [Feature Representation](#feature-representation)
  - [Model Architecture](#model-architecture)
  - [Training Objective](#training-objective)
- [Usage](#usage)
- [Results](#results)

## Installation

### Prerequisites
- Python 3.8+
- PyTorch 1.9+ with CUDA support (optional but recommended)
- See dependencies below

### Setup
```bash
# Clone the repository
git clone https://github.com/Abhyuday-06/Lyft-Motion-Prediction-for-Autonomous-Vehicles
cd Lyft-Motion-Prediction-for-Autonomous-Vehicles

# Install dependencies
pip install torch torchvision
pip install l5kit zarr numpy tqdm
```

## Dataset

Download the Lyft Level 5 Prediction dataset from the [official Lyft page](https://self-driving.lyft.com/level5/prediction/). The dataset includes:
- **train.zarr** – training scenarios (over 16M frames)
- **val.zarr** – validation scenarios
- **test.zarr** – test scenarios for competition submission

Place the extracted zarr files in a `data/` directory:
```
data/
├── train.zarr
├── val.zarr
└── test.zarr
```

### Data Preprocessing
Before training, build the agent mask to filter valid agents:
```bash
python src/build_agents_mask.py --data_root data/
```

This creates an `agents_mask` index for efficient filtering of agents with sufficient historical and future frames.

## Project Structure

```
├── src/
│   ├── model.py                    # LyftMultiModel definition, ResNet backbone, loss function
│   ├── data.py                     # LazyAgentDataset, efficient data loading pipeline
│   ├── train.py                    # Training loop, validation, checkpointing
│   ├── predict.py                  # Inference and submission generation
│   ├── download_data.py            # Kaggle dataset download utility
│   ├── build_agents_mask.py        # Precompute agent availability indices
│   └── agent_motion_config.yaml    # Configuration file (history, future, model params)
├── README.md                       # This file
└── requirements.txt                # Python dependencies (optional)
```

## Implementation Approach

### Data Pipeline

1. **Rasterization**: Each scenario is converted to a multi-channel image:
   - **Semantic channels** – HD-map features (lanes, roads, crosswalks)
   - **History channels** – agent trajectories over past frames (typically 10 frames at 10 Hz)
   - **Agent channel** – current target agent position

2. **Lazy Loading**: The `LazyAgentDataset` class:
   - Loads zarr data on-demand per worker to minimize memory overhead
   - Caches valid agent indices to skip agents with insufficient history/future frames
   - Converts trajectories to float on-device for efficiency

3. **Agent Filtering**:
   - Minimum 10 frames of history (1 second)
   - Minimum 1 frame of future observations
   - Configurable via `MIN_FRAME_HISTORY` and `MIN_FRAME_FUTURE`

### Feature Representation

The rasterized image input combines:
- **Map context** – 3 semantic channels from HD-maps
- **Agent history** – 2×(history_num_frames + 1) channels encoding (x, y) positions over time
- **Total input channels** – 3 + 2×(10+1) = 25 channels (default configuration)

**Rasterization parameters:**
- Pixel size: 0.5 m per pixel
- Image size: 224×224 pixels (covers ~110m × ~110m area around agent)
- Coordinate system: agent-centric (agent at image center)

### Model Architecture

**LyftMultiModel:**

```
Input (B, 25, 224, 224)
    ↓
ResNet Backbone (18/34/50)
  - Modified first conv to accept 25 channels
  - Pretrained ImageNet weights (inflated across extra channels)
    ↓
FC Layer → (B, num_preds + num_modes)
    ↓
Split & Reshape
  - Predictions: (B, num_modes, future_len, 2) – future trajectories
  - Confidences: (B, num_modes) – softmax-normalized mode probabilities
    ↓
Output (multi-modal trajectories + confidences)
```

**Key design choices:**
- **ResNet pretrained weights** – faster convergence, better generalization
- **Channel inflation** – extends RGB weights to 25 channels via tiling + rescaling
- **Mixture Density Network** – outputs K trajectories + confidence scores
- **Softmax confidences** – ensures sum-to-one constraint on mode probabilities

### Training Objective

**Negative Multi-Log-Likelihood (NLL) Loss:**

For each agent trajectory:
```
Loss = -log(Σ_k P(k) * exp(-0.5 * Σ_t ||y_t - ŷ^k_t||²))
```

Where:
- `k` – mode index (typically 3 modes)
- `P(k)` – model's confidence for mode k
- `y_t` – ground truth future position at time t
- `ŷ^k_t` – predicted position for mode k at time t
- `||·||²` – L2 distance (weighted by availability masks)

**Advantages:**
- Naturally handles multi-modality (multiple valid futures)
- Encourages high confidence on correct modes and low confidence on incorrect modes
- Numerically stable via logsumexp

## Usage

All flags below match the argument parsers in `src/`. Run `python src/<script>.py --help` for the full list.

### Training

```bash
# Default config (ResNet-18, 224x224 raster, 10 history frames)
python src/train.py --data-root data/

# The 128px run reported below
python src/train.py \
  --data-root data/ \
  --arch resnet18 \
  --raster-size 128 \
  --batch-size 64 \
  --max-steps 60000 \
  --lr 1e-3 \
  --run-name r18_128
```

Training logs `train_loss` every `--log-every` steps and a validation NLL every `--eval-every` steps (default 2000), writes `<run-name>_history.json`, and saves `<run-name>_best.pt` and `<run-name>_last.pt`. Use `--resume <checkpoint.pt>` to continue a run.

### Inference & Submission

```bash
python src/predict.py \
  --data-root data/ \
  --checkpoint models/r18_128_best.pt \
  --out submissions/submission.csv
```

## Results

Measured from the saved training histories in `models/`. Validation loss is the multi-modal negative log-likelihood (lower is better) on a validation subset, evaluated every 2,500 steps in these runs.

| Run | Backbone | Raster | Steps | Train NLL (last) | Val NLL (best) | Val NLL (last) |
|---|---|---|---:|---:|---:|---:|
| `r18_128` | ResNet-18 | 128x128 | 60,000 | 14.89 | 14.50 (step 57,500) | 14.58 |
| `r18_224` | ResNet-18 | 224x224 | 5,000 (stopped early) | 57.16 | 48.65 | 48.65 |

The 128px run is the only one trained to convergence on this schedule. The 224px run was stopped after 5,000 steps, so the two rows are not a like-for-like comparison.

Not yet done:
- No Kaggle leaderboard score is recorded. The Kaggle inference kernel (`kmeta/`) failed on its last run because the weights dataset was not attached.
- No min-ADE / min-FDE or per-agent-type breakdown has been computed.
- ResNet-34/50 are supported by `src/model.py` but were not trained.
