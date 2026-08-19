#!/usr/bin/env python3
"""Video-side CLIP metrics for the scoped DiTCtrl oracle."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import CLIPModel, CLIPProcessor, CLIPVisionModel


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def center_crop_arr(image: Image.Image, image_size: int = 224) -> Image.Image:
    """Match the center-crop implementation shipped with DiTCtrl's CSCV script."""
    while min(*image.size) >= 2 * image_size:
        image = image.resize(tuple(x // 2 for x in image.size), resample=Image.Resampling.BOX)
    scale = image_size / min(*image.size)
    image = image.resize(
        tuple(round(x * scale) for x in image.size),
        resample=Image.Resampling.BICUBIC,
    )
    arr = np.asarray(image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y:crop_y + image_size, crop_x:crop_x + image_size])


def read_frames(video_path: Path) -> list[np.ndarray]:
    reader = imageio.get_reader(str(video_path))
    try:
        frames = [np.asarray(frame) for frame in reader]
    finally:
        reader.close()
    if len(frames) < 2:
        raise RuntimeError(f"{video_path} has fewer than two decodable frames")
    return frames


def _vision_features(
    frames: list[np.ndarray],
    model: CLIPVisionModel,
    device: torch.device,
    batch_size: int = 24,
) -> np.ndarray:
    transform = transforms.Compose(
        [
            transforms.Lambda(lambda im: center_crop_arr(im, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ]
    )
    features: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(frames), batch_size):
            batch = torch.stack(
                [transform(Image.fromarray(frame)) for frame in frames[start:start + batch_size]]
            ).to(device)
            out = model(pixel_values=batch).pooler_output
            features.append(out.detach().float().cpu())
    array = torch.cat(features, dim=0).numpy()
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.clip(norms, 1e-12, None)


def cscv_from_features(features: np.ndarray, cscv_lambda: float) -> tuple[float, float]:
    adjacent = np.sum(features[:-1] * features[1:], axis=1)
    mean_similarity = float(np.mean(adjacent))
    if mean_similarity <= 0:
        raise RuntimeError("mean adjacent CLIP similarity is not positive")
    cscv = float(1.0 / (1.0 + cscv_lambda * np.std(adjacent) / mean_similarity))
    return cscv, mean_similarity


def _text_video_similarity(
    frames: list[np.ndarray],
    prompts: list[str],
    windows: dict[str, list[int]],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    batch_size: int = 24,
) -> float:
    with torch.inference_mode():
        text_inputs = processor(
            text=prompts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        text_features = model.get_text_features(**text_inputs)
        text_features = torch.nn.functional.normalize(text_features.float(), dim=-1)

        selected_frames: list[np.ndarray] = []
        selected_prompt_indices: list[int] = []
        for prompt_index in range(len(prompts)):
            key = f"prompt_{prompt_index}"
            if key not in windows:
                raise KeyError(f"missing scoring window {key}")
            start, end = [int(v) for v in windows[key]]
            end = min(end, len(frames))
            if start >= end:
                raise RuntimeError(f"empty scoring window {key} for {len(frames)} frames")
            selected_frames.extend(frames[start:end])
            selected_prompt_indices.extend([prompt_index] * (end - start))

        similarities: list[torch.Tensor] = []
        for start in range(0, len(selected_frames), batch_size):
            batch_frames = [
                Image.fromarray(frame)
                for frame in selected_frames[start:start + batch_size]
            ]
            image_inputs = processor(images=batch_frames, return_tensors="pt")
            pixel_values = image_inputs["pixel_values"].to(device)
            image_features = model.get_image_features(pixel_values=pixel_values)
            image_features = torch.nn.functional.normalize(image_features.float(), dim=-1)
            idx = torch.tensor(
                selected_prompt_indices[start:start + len(batch_frames)],
                device=device,
                dtype=torch.long,
            )
            similarities.append(torch.sum(image_features * text_features[idx], dim=-1).cpu())

    return float(torch.cat(similarities).mean().item())


def evaluate_video(
    video_path: Path,
    prompts: list[str],
    windows: dict[str, list[int]],
    cscv_lambda: float,
    vision_model: CLIPVisionModel,
    clip_model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
) -> dict:
    frames = read_frames(video_path)
    features = _vision_features(frames, vision_model, device)
    cscv, adjacent_mean = cscv_from_features(features, cscv_lambda)
    text_video = _text_video_similarity(
        frames, prompts, windows, clip_model, processor, device
    )
    return {
        "video_path": str(video_path),
        "frame_count": len(frames),
        "cscv": cscv,
        "image_image_similarity": adjacent_mean,
        "text_video_similarity": text_video,
    }


def paper_references() -> dict:
    # These are comparison metadata from Tables 1 and 4, not generated oracle metrics.
    return {
        "table1": {
            "gen_l_video": {"cscv": 0.6728, "motion_smoothness": 0.9766, "text_image_similarity": 0.3060},
            "free_noise": {"cscv": 0.8437, "motion_smoothness": 0.9722, "text_image_similarity": 0.3269},
            "free_noise_dit": {"cscv": 0.7874, "motion_smoothness": 0.9776, "text_image_similarity": 0.3090},
            "video_infinity": {"cscv": 0.7497, "motion_smoothness": 0.9731, "text_image_similarity": 0.3235},
            "ditctrl_no_kv": {"cscv": 0.8179, "motion_smoothness": 0.9735, "text_image_similarity": 0.3137},
            "ditctrl_full": {"cscv": 0.8490, "motion_smoothness": 0.9780, "text_image_similarity": 0.3068},
        },
        "table4": {
            "isolated": {"cscv": 0.7237, "motion_smoothness": 0.9778, "text_image_similarity": 0.3205},
            "no_kv": {"cscv": 0.8179, "motion_smoothness": 0.9735, "text_image_similarity": 0.3137},
            "no_mask": {"cscv": 0.8492, "motion_smoothness": 0.9776, "text_image_similarity": 0.3066},
            "full": {"cscv": 0.8490, "motion_smoothness": 0.9780, "text_image_similarity": 0.3068},
        },
    }


def evaluate_all(
    submission: Path,
    case_config: dict,
    clip_path: Path,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vision_model = CLIPVisionModel.from_pretrained(
        str(clip_path), local_files_only=True
    ).to(device).eval()
    clip_model = CLIPModel.from_pretrained(
        str(clip_path), local_files_only=True
    ).to(device).eval()
    processor = CLIPProcessor.from_pretrained(str(clip_path), local_files_only=True)

    prompts = case_config["case"]["prompts"]
    seeds = [int(v) for v in case_config["case"]["seeds"]]
    cscv_lambda = float(case_config["paper_sampling"]["cscv_lambda"])
    window_sets = case_config["text_video_scoring"]["prompt_frame_windows"]

    results: dict[str, dict[str, dict]] = {}
    for variant in ("isolated", "no_kv", "no_mask", "full"):
        variant_results: dict[str, dict] = {}
        windows = window_sets["isolated" if variant == "isolated" else "multi_prompt"]
        for seed in seeds:
            video_path = submission / "videos" / variant / f"seed_{seed}.mp4"
            if not video_path.exists():
                raise FileNotFoundError(video_path)
            variant_results[str(seed)] = evaluate_video(
                video_path=video_path,
                prompts=prompts,
                windows=windows,
                cscv_lambda=cscv_lambda,
                vision_model=vision_model,
                clip_model=clip_model,
                processor=processor,
                device=device,
            )
        results[variant] = variant_results

    aggregate = {}
    for variant, per_seed in results.items():
        aggregate[variant] = {
            name: float(np.mean([entry[name] for entry in per_seed.values()]))
            for name in ("cscv", "image_image_similarity", "text_video_similarity")
        }

    return {
        "schema_version": "1.0",
        "scope": {
            "case_id": case_config["case"]["id"],
            "transition_type": case_config["case"]["transition_type"],
            "seeds": seeds,
            "variants": ["isolated", "no_kv", "no_mask", "full"],
            "full_mpvbench": False,
        },
        "metric_definition": {
            "cscv_lambda": cscv_lambda,
            "cscv_feature": "CLIPVisionModel pooler_output with author CSCV preprocessing",
            "image_image_similarity": "mean adjacent cosine over the same normalized vision features",
            "text_video_similarity": "mean projected CLIP image/text cosine over base-prompt windows",
        },
        "paper_reference": paper_references(),
        "results": results,
        "aggregate": aggregate,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", required=True, type=Path)
    parser.add_argument("--case-config", required=True, type=Path)
    parser.add_argument("--clip-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = json.loads(args.case_config.read_text(encoding="utf-8"))
    metrics = evaluate_all(args.submission, config, args.clip_path)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
