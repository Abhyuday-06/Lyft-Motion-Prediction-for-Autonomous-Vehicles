"""Competition-protocol evaluation on the full validation set.

Kaggle built its test set with ``l5kit.evaluation.chop_dataset``: every scene is
cut after ``num_frames_to_copy=100`` frames and the agents of the last kept frame
(index ``start + 99``) are scored if ``agents_mask[:, 1] >= MIN_FUTURE_STEPS (10)``.
This script selects exactly those agents from ``validate.zarr`` without writing a
chopped copy, runs the model on them and reports l5kit's own metrics.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader
from tqdm import tqdm

from l5kit.evaluation.metrics import (
    average_displacement_error_oracle,
    final_displacement_error_oracle,
    neg_multi_log_likelihood,
)

from data import LazyAgentDataset, history_vector, images_to_float
from model import LyftMultiModel, pytorch_neg_multi_log_likelihood_batch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def chopped_agent_indices(scene_frame_intervals, frame_agent_intervals, frame_offset):
    """Agent indices of frame ``start + frame_offset`` of every scene, concatenated.

    Scenes with ``frame_offset`` or fewer frames are skipped, as they would have no
    frame at that offset.
    """
    out = []
    for start, end in np.asarray(scene_frame_intervals):
        frame = start + frame_offset
        if frame >= end:
            continue
        a0, a1 = frame_agent_intervals[frame]
        out.append(np.arange(a0, a1, dtype=np.int64))
    if not out:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate(out)


def select_agents(data_root, zarr_key, threshold, frame_offset, min_future, cache_dir):
    stem = zarr_key.replace("/", "_").replace(".zarr", "")
    cache_path = os.path.join(cache_dir, f"{stem}_chop{frame_offset}_th{threshold}_f{min_future}.npy")
    if os.path.exists(cache_path):
        return np.load(cache_path), cache_path
    root = zarr.open(str(Path(data_root) / zarr_key), mode="r")
    scenes = root["scenes"]["frame_index_interval"][:]
    frames = root["frames"]["agent_index_interval"][:]
    idx = chopped_agent_indices(scenes, frames, frame_offset)
    # Same filter as l5kit/evaluation/chop_dataset.py: agents_mask[:, 1] >= min_frame_future.
    mask = zarr.open(str(Path(data_root) / zarr_key / f"agents_mask/{threshold}"), mode="r")
    future = mask.oindex[idx][:, 1]
    idx = idx[future >= min_future]
    os.makedirs(cache_dir, exist_ok=True)
    np.save(cache_path, idx)
    return idx, cache_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=REPO_ROOT)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--zarr-key", default="scenes/validate.zarr")
    parser.add_argument("--frame-offset", type=int, default=99)
    parser.add_argument("--min-future", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-agents", type=int, default=None, help="evaluate only the first N agents (smoke)")
    parser.add_argument("--cache-dir", default=os.path.join(REPO_ROOT, "cache"))
    parser.add_argument("--out", default=None, help="default: reports/<checkpoint stem>_eval.json")
    parser.add_argument("--amp", choices=["fp16", "bf16", "off"], default="fp16")
    args = parser.parse_args()

    t0 = time.time()
    data_root = os.path.abspath(args.data_root)
    os.environ["L5KIT_DATA_FOLDER"] = data_root
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    threshold = cfg["raster_params"]["filter_agents_threshold"]

    idx, cache_path = select_agents(
        data_root, args.zarr_key, threshold, args.frame_offset, args.min_future, args.cache_dir
    )
    n_selected = len(idx)
    scene_iv = zarr.open(str(Path(data_root) / args.zarr_key), mode="r")["scenes"]["frame_index_interval"][:]
    n_scenes = int(np.sum(scene_iv[:, 1] - scene_iv[:, 0] > args.frame_offset))
    if args.max_agents is not None:
        idx = idx[: args.max_agents]
    print(f"agents: {len(idx)} of {n_selected} selected (cache {cache_path})", flush=True)

    dataset = LazyAgentDataset(cfg, data_root, args.zarr_key, agents_indices=idx)
    loader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    model = LyftMultiModel(cfg, pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model = model.to(memory_format=torch.channels_last)
    model.eval()
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "off": None}[args.amp]
    if device.type != "cuda":
        amp_dtype = None

    nll, ade, fde = [], [], []
    torch_nll_sum = 0.0
    with torch.no_grad():
        for data in tqdm(loader):
            inputs = images_to_float(data["image"].to(device, non_blocking=True))
            inputs = inputs.to(memory_format=torch.channels_last)
            history = history_vector(data).to(device) if model.uses_history else None
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                pred, conf = model(inputs, history)
            pred, conf = pred.float(), conf.float()
            gt = data["target_positions"].to(device).float()
            av = data["target_availabilities"].to(device).float()
            torch_nll_sum += pytorch_neg_multi_log_likelihood_batch(gt, pred, conf, av).item() * len(gt)

            pred = pred.cpu().numpy().astype(np.float64)
            conf = conf.cpu().numpy().astype(np.float64)
            conf /= conf.sum(axis=1, keepdims=True)
            gt = gt.cpu().numpy().astype(np.float64)
            av = av.cpu().numpy().astype(np.float64)
            for i in range(len(gt)):
                nll.append(neg_multi_log_likelihood(gt[i], pred[i], conf[i], av[i]))
                ade.append(average_displacement_error_oracle(gt[i], pred[i], conf[i], av[i]))
                fde.append(final_displacement_error_oracle(gt[i], pred[i], conf[i], av[i]))

    nll, ade, fde = np.asarray(nll), np.asarray(ade), np.asarray(fde)
    report = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "step": ck.get("step"),
        "in_training_val_loss": ck.get("val_loss"),
        "vector_history": bool(cfg["model_params"].get("vector_history", False)),
        "zarr_key": args.zarr_key,
        "protocol": (
            f"l5kit chop_dataset protocol: frame start+{args.frame_offset} of every scene, "
            f"agents_mask/{threshold}[:,1] >= {args.min_future} future frames, 3 modes x 50 steps; "
            "metrics from l5kit.evaluation.metrics in float64"
        ),
        "n_scenes": n_scenes,
        "n_agents_selected": int(n_selected),
        "n_agents": int(len(nll)),
        "nll_mean": float(nll.mean()),
        "nll_median": float(np.median(nll)),
        "min_ade": float(ade.mean()),
        "min_fde": float(fde.mean()),
        "torch_nll_mean": float(torch_nll_sum / max(len(nll), 1)),
        "amp": args.amp,
        "wall_time_s": round(time.time() - t0, 1),
    }
    out = args.out or os.path.join(
        REPO_ROOT, "reports", f"{Path(args.checkpoint).stem.replace('_best', '')}_eval.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
