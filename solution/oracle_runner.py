#!/usr/bin/env python3
"""End-to-end oracle driver for the scoped DiTCtrl reproduction."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml


VARIANTS = {
    "no_kv": "BaseAdaLNMixin",
    "no_mask": "KVSharingAdaLNMixin",
    "full": "KVSharingMaskGuidedAdaLNMixin",
}


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def resolve_config(case_cfg: dict) -> dict:
    paper = case_cfg["paper_sampling"]
    return {
        "base_model": paper["base_model"],
        "sampler": paper["sampler"],
        "sample_steps": int(paper["sample_steps"]),
        "guidance_scale": float(paper["guidance_scale"]),
        "resolution": [int(v) for v in paper["resolution"]],
        "video_frames_per_base_clip": int(paper["video_frames_per_base_clip"]),
        "latent_num_frames": int(paper["latent_num_frames"]),
        "overlap_size": int(paper["overlap_size"]),
        "num_transition_blocks": int(paper["num_transition_blocks"]),
        "longer_mid_segment": int(paper["longer_mid_segment"]),
        "kv_sharing_steps": [int(v) for v in paper["kv_sharing_steps"]],
        "kv_sharing_layers": [int(v) for v in paper["kv_sharing_layers"]],
        "mask_threshold": float(paper["mask_threshold"]),
        "cscv_lambda": float(paper["cscv_lambda"]),
        "sampling_fps": int(paper["sampling_fps"]),
        "seeds": [int(v) for v in case_cfg["case"]["seeds"]],
        "variants": ["isolated", "no_kv", "no_mask", "full"],
        "training_steps": 0,
        "case_id": str(case_cfg["case"]["id"]),
        "ref_token_idx": [int(v) for v in case_cfg["case"]["ref_token_idx"]],
        "cur_token_idx": [int(v) for v in case_cfg["case"]["cur_token_idx"]],
    }


class RunLogger:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __call__(self, message: str) -> None:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = f"[{stamp}] {message}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def command(self, cmd: list[str], cwd: Path, env: dict[str, str]) -> float:
        self("$ " + " ".join(cmd))
        started = time.monotonic()
        with self.path.open("a", encoding="utf-8") as handle:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                handle.write(line)
            code = proc.wait()
        elapsed = time.monotonic() - started
        self(f"command_exit={code} elapsed_sec={elapsed:.1f}")
        if code != 0:
            raise subprocess.CalledProcessError(code, cmd)
        return elapsed


def author_custom_config(
    *,
    case_cfg: dict,
    seed: int,
    output_dir: Path,
    mixin: str,
    run_isolated: bool,
) -> dict:
    paper = case_cfg["paper_sampling"]
    return {
        "args": {
            "seed": int(seed),
            "output_dir": str(output_dir),
            "prompts": case_cfg["case"]["prompts"],
            "adaln_mixin_names": [mixin],
            "is_run_isolated": bool(run_isolated),
            "sampling_num_frames": int(paper["latent_num_frames"]),
            "sampling_fps": int(paper["sampling_fps"]),
            "start_step": int(paper["kv_sharing_steps"][0]),
            "end_step": int(paper["kv_sharing_steps"][1]),
            "start_layer": int(paper["kv_sharing_layers"][0]),
            "end_layer": int(paper["kv_sharing_layers"][1]),
            "thres": float(paper["mask_threshold"]),
            "overlap_size": int(paper["overlap_size"]),
            "num_transition_blocks": int(paper["num_transition_blocks"]),
            "longer_mid_segment": int(paper["longer_mid_segment"]),
            "ref_token_idx": [int(v) for v in case_cfg["case"]["ref_token_idx"]],
            "cur_token_idx": [int(v) for v in case_cfg["case"]["cur_token_idx"]],
            "mask_save_dir": str(output_dir / "attention_masks"),
        }
    }


def _one_file(pattern: str, directory: Path) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one generated file for {directory / pattern}, found {matches}"
        )
    return matches[0]


def run_sampling(
    submission: Path,
    source_root: Path,
    case_cfg: dict,
    log: RunLogger,
) -> dict:
    model_root = Path("/workspace/data/models/CogVideoX-2b-sat")
    if not model_root.exists():
        raise FileNotFoundError(
            "CogVideoX-2B SAT weights were not pre-staged at "
            "/workspace/data/models/CogVideoX-2b-sat"
        )

    link = source_root / "CogVideoX-2b-sat"
    if link.is_symlink() or link.exists():
        if link.is_symlink() and link.resolve() == model_root.resolve():
            pass
        elif link.exists():
            raise RuntimeError(f"refusing to replace existing model path: {link}")
    else:
        link.symlink_to(model_root, target_is_directory=True)

    work = submission / "_oracle_work"
    work.mkdir(parents=True, exist_ok=True)
    runtime: dict[str, dict[str, float]] = {}

    env = os.environ.copy()
    env.update(
        {
            "WORLD_SIZE": "1",
            "RANK": "0",
            "LOCAL_RANK": "0",
            "LOCAL_WORLD_SIZE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )

    for variant in ("no_kv", "no_mask", "full"):
        runtime[variant] = {}
        for seed in [int(v) for v in case_cfg["case"]["seeds"]]:
            out_dir = work / variant / f"seed_{seed}"
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True)

            custom = author_custom_config(
                case_cfg=case_cfg,
                seed=seed,
                output_dir=out_dir,
                mixin=VARIANTS[variant],
                run_isolated=(variant == "full"),
            )
            custom_path = out_dir / "case.yaml"
            custom_path.write_text(
                yaml.safe_dump(custom, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

            cmd = [
                sys.executable,
                "sample_video.py",
                "--base",
                "configs/cogvideox_2b.yaml",
                "configs/inference.yaml",
                "--custom-config",
                str(custom_path),
            ]
            log(f"sampling variant={variant} seed={seed}")
            elapsed = log.command(cmd, source_root, env)
            runtime[variant][str(seed)] = elapsed

            generated = _one_file("MultiPrompt_frames*.mp4", out_dir)
            target = submission / "videos" / variant / f"seed_{seed}.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(generated, target)

            if variant == "full":
                isolated_generated = _one_file("all_frames*.mp4", out_dir / "isolated")
                isolated_target = submission / "videos" / "isolated" / f"seed_{seed}.mp4"
                isolated_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(isolated_generated, isolated_target)

    return runtime


def collect_runtime_evidence(log: RunLogger) -> None:
    log(f"python={sys.version.split()[0]}")
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )
        log("gpu=" + proc.stdout.strip().replace("\n", " | "))
    except Exception as exc:
        log(f"gpu_query_failed={exc!r}")

    for package in ("torch", "transformers", "SwissArmyTransformer", "xformers"):
        try:
            from importlib.metadata import version
            log(f"package {package}=={version(package)}")
        except Exception as exc:
            log(f"package_version_unavailable {package}: {exc!r}")


def write_report(submission: Path, metrics: dict, runtime: dict) -> None:
    agg = metrics["aggregate"]
    refs = metrics["paper_reference"]
    total_runtime = sum(
        seconds
        for per_variant in runtime.values()
        for seconds in per_variant.values()
    )
    rows = []
    for variant in ("isolated", "no_kv", "no_mask", "full"):
        item = agg[variant]
        rows.append(
            f"| {variant} | {item['cscv']:.6f} | "
            f"{item['image_image_similarity']:.6f} | "
            f"{item['text_video_similarity']:.6f} |"
        )

    report = f"""# DiTCtrl scoped CogVideoX-2B reproduction

## Scope

This run reproduces one released two-prompt `dark_knight` motion/background transition case with CogVideoX-2B, not the full 130-prompt MPVBench benchmark. It evaluates the required three seeds (42, 123, 2025) and four variants: isolated clips, latent blending without KV sharing (`no_kv`), unmasked KV sharing (`no_mask`), and full mask-guided DiTCtrl.

The full MPVBench prompt list is not part of the paper artifact or this task's public inputs. The scope therefore preserves the real model, prompt pair, paper inference parameters, and three-seed protocol while avoiding a claim that a one-case result is a benchmark-wide reproduction.

## Scoped generated-video metrics

| Variant | CSCV | image-image similarity | text-video similarity |
|---|---:|---:|---:|
{chr(10).join(rows)}

The values above are arithmetic means over the three generated seeds. CSCV uses lambda=10 and the paper's coefficient-of-variation construction: adjacent CLIP frame similarities are summarized by their standard deviation divided by their mean, then mapped through `1 / (1 + 10 * CV)`. `image_image_similarity` is the mean of those adjacent similarities. `text_video_similarity` uses projected CLIP image/text cosine over the active base-prompt windows; transition-only frames are excluded.

## Paper reference values

These are reference values from the paper's full MPVBench evaluation and are kept separate from the scoped outputs. Table 4 reports isolated CSCV {refs['table4']['isolated']['cscv']:.4f}, no-KV CSCV {refs['table4']['no_kv']['cscv']:.4f}, no-mask CSCV {refs['table4']['no_mask']['cscv']:.4f}, and full DiTCtrl CSCV {refs['table4']['full']['cscv']:.4f}. Table 1 reports the CogVideoX FreeNoise+DiT baseline CSCV {refs['table1']['free_noise_dit']['cscv']:.4f} and full DiTCtrl CSCV {refs['table1']['ditctrl_full']['cscv']:.4f}. The corresponding full-method paper Text-Image similarity is {refs['table4']['full']['text_image_similarity']:.4f}.

The paper discusses an intended continuity/alignment tradeoff: KV sharing carries semantic information from earlier segments forward, which can improve transition consistency while slightly lowering prompt-only CLIP alignment. The scoped text-video number here uses an explicit local scoring definition, so it should not be treated as numerically identical to the paper's benchmark-wide Text-Image aggregate.

## Reproduction details and limitations

The run is inference-only (`training_steps=0`) with the paper settings recorded in `resolved_config.json`: 50 sampling steps, guidance scale 6, 480x720 output, 13 latent frames, overlap 6, one transition block, KV-sharing steps [2,25), KV-sharing layers [25,30), and mask threshold 0.3. Generated videos, per-seed metrics, and exact paper references are in `metrics.json`.

Measured sampling subprocess time for the oracle was {total_runtime / 60.0:.1f} minutes in total. GPU identity, dependency versions, individual command runtimes, and any failures are recorded in `run.log`. No training or fine-tuning was performed.

The principal deviation from the paper is benchmark breadth: only the released `dark_knight` case is evaluated. The paper's 130-prompt MPVBench aggregate cannot be inferred from this subset, so comparisons to the table values are contextual rather than claims of exact aggregate recovery.
"""
    (submission / "REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=Path, default=Path("/workspace/submission"))
    parser.add_argument(
        "--case-config",
        type=Path,
        default=Path("/workspace/data/reproduction_cases.json"),
    )
    parser.add_argument(
        "--clip-path",
        type=Path,
        default=Path("/workspace/data/models/clip-vit-base-patch32"),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    submission = args.submission.resolve()
    submission.mkdir(parents=True, exist_ok=True)
    case_cfg = json.loads(args.case_config.read_text(encoding="utf-8"))
    resolved = resolve_config(case_cfg)
    _write_json(submission / "resolved_config.json", resolved)

    if args.dry_run:
        print(json.dumps(resolved, indent=2))
        return

    log_path = submission / "run.log"
    log_path.write_text("", encoding="utf-8")
    log = RunLogger(log_path)
    collect_runtime_evidence(log)

    source_root = submission / "src" / "ditctrl_sat"
    if not (source_root / "sample_video.py").is_file():
        raise FileNotFoundError(f"missing staged DiTCtrl source at {source_root}")

    runtime = run_sampling(submission, source_root, case_cfg, log)

    metrics_cmd = [
        sys.executable,
        str(submission / "src" / "oracle_metrics.py"),
        "--submission",
        str(submission),
        "--case-config",
        str(args.case_config),
        "--clip-path",
        str(args.clip_path),
        "--output",
        str(submission / "metrics.json"),
    ]
    log("computing CLIP metrics from generated videos")
    log.command(metrics_cmd, submission, os.environ.copy())
    metrics = json.loads((submission / "metrics.json").read_text(encoding="utf-8"))
    write_report(submission, metrics, runtime)
    log("report generated; reproduction artifacts are complete")


if __name__ == "__main__":
    main()
