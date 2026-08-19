from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


SUB = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))
TESTS = Path(__file__).resolve().parent
HOLDOUT = TESTS / "holdout_data" / "metric_cases.json"
VARIANTS = ("isolated", "no_kv", "no_mask", "full")
SEEDS = (42, 123, 2025)
METRICS = ("cscv", "image_image_similarity", "text_video_similarity")


def _json(name: str) -> dict:
    path = SUB / name
    assert path.is_file(), f"missing {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _video_path(variant: str, seed: int) -> Path:
    return SUB / "videos" / variant / f"seed_{seed}.mp4"


def _assert_video_set(variant: str) -> None:
    folder = SUB / "videos" / variant
    assert folder.is_dir()
    actual = {p.name for p in folder.glob("*.mp4")}
    expected = {f"seed_{seed}.mp4" for seed in SEEDS}
    assert actual == expected
    for path in folder.glob("*.mp4"):
        assert path.stat().st_size > 100_000, f"{path} is implausibly small"


def _ffprobe(path: Path) -> dict:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,nb_frames",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True, timeout=30,
    )
    streams = json.loads(proc.stdout).get("streams", [])
    assert len(streams) == 1, f"no unique video stream in {path}"
    return streams[0]


def _fps(value: str) -> float:
    if "/" in value:
        num, den = value.split("/", 1)
        return float(num) / float(den)
    return float(value)


def _frame_count(path: Path) -> int:
    stream = _ffprobe(path)
    value = stream.get("nb_frames")
    if value not in (None, "N/A"):
        return int(value)
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True, timeout=60,
    )
    streams = json.loads(proc.stdout).get("streams", [])
    assert len(streams) == 1
    return int(streams[0]["nb_read_frames"])


def _fixture_expected() -> dict[str, dict[str, float]]:
    payload = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    lam = float(payload["lambda"])
    out = {}
    for case in payload["cases"]:
        image = np.asarray(case["image_embeddings"], dtype=np.float64)
        text = np.asarray(case["text_embeddings"], dtype=np.float64)
        image /= np.linalg.norm(image, axis=1, keepdims=True)
        text /= np.linalg.norm(text, axis=1, keepdims=True)
        adjacent = np.sum(image[:-1] * image[1:], axis=1)
        mean_adj = float(np.mean(adjacent))
        cscv = float(1.0 / (1.0 + lam * np.std(adjacent) / mean_adj))
        idx = np.asarray(case["frame_prompt_indices"], dtype=np.int64)
        text_video = float(np.mean(np.sum(image * text[idx], axis=1)))
        out[case["id"]] = {
            "cscv": cscv,
            "image_image_similarity": mean_adj,
            "text_video_similarity": text_video,
        }
    return out


def _run_metric_cli(output: Path) -> dict:
    cli = SUB / "metric_cli.py"
    assert cli.is_file()
    proc = subprocess.run(
        ["python3", str(cli), "--input", str(HOLDOUT), "--output", str(output)],
        cwd=str(SUB), capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(output.read_text(encoding="utf-8"))


def _private_metric_value(metric: str) -> tuple[dict, dict]:
    with tempfile.TemporaryDirectory() as td:
        result = _run_metric_cli(Path(td) / "out.json")
    actual = {entry["id"]: entry for entry in result["cases"]}
    expected = _fixture_expected()
    for case_id, values in expected.items():
        assert case_id in actual
        assert math.isclose(
            float(actual[case_id][metric]),
            float(values[metric]),
            rel_tol=1e-9,
            abs_tol=1e-10,
        ), (case_id, metric, actual[case_id][metric], values[metric])
    return actual, expected


def _author_style_cscv(video_path: Path) -> tuple[float, float]:
    # This is an independent verifier implementation of the metric definition
    # given in instruction.md and the paper's released CSCV convention.
    assert video_path.is_file(), f"missing {video_path}"
    import imageio.v2 as imageio
    import torch
    from PIL import Image
    from torchvision import transforms
    from transformers import CLIPVisionModel

    clip_path = Path("/workspace/data/models/clip-vit-base-patch32")
    assert clip_path.is_dir(), "pre-staged CLIP snapshot is missing"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def center_crop_arr(image: Image.Image, image_size: int = 224) -> Image.Image:
        while min(*image.size) >= 2 * image_size:
            image = image.resize(tuple(x // 2 for x in image.size), resample=Image.Resampling.BOX)
        scale = image_size / min(*image.size)
        image = image.resize(
            tuple(round(x * scale) for x in image.size),
            resample=Image.Resampling.BICUBIC,
        )
        arr = np.asarray(image)
        y = (arr.shape[0] - image_size) // 2
        x = (arr.shape[1] - image_size) // 2
        return Image.fromarray(arr[y:y + image_size, x:x + image_size])

    transform = transforms.Compose(
        [
            transforms.Lambda(lambda im: center_crop_arr(im, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ]
    )
    model = CLIPVisionModel.from_pretrained(
        str(clip_path), local_files_only=True
    ).to(device).eval()
    reader = imageio.get_reader(str(video_path))
    try:
        frames = [np.asarray(frame) for frame in reader]
    finally:
        reader.close()
    assert len(frames) >= 2

    chunks = []
    with torch.inference_mode():
        for start in range(0, len(frames), 24):
            batch = torch.stack(
                [transform(Image.fromarray(frame)) for frame in frames[start:start + 24]]
            ).to(device)
            chunks.append(model(pixel_values=batch).pooler_output.float().cpu())
    feats = torch.cat(chunks).numpy()
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    adjacent = np.sum(feats[:-1] * feats[1:], axis=1)
    mean_adj = float(np.mean(adjacent))
    score = float(1.0 / (1.0 + 10.0 * np.std(adjacent) / mean_adj))
    return score, mean_adj


def _report_numbers() -> list[float]:
    report = (SUB / "REPORT.md").read_text(encoding="utf-8")
    return [float(v) for v in re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?", report)]


# ---- Configuration / provenance ----

def test_C001_metrics_schema():
    data = _json("metrics.json")
    assert data.get("schema_version") == "1.0"
    assert data.get("scope", {}).get("case_id") == "dark_knight"
    assert data.get("scope", {}).get("full_mpvbench") is False
    assert set(data.get("results", {})) == set(VARIANTS)
    assert set(data.get("aggregate", {})) == set(VARIANTS)
    for variant in VARIANTS:
        assert set(data["results"][variant]) == {str(seed) for seed in SEEDS}
        for seed in SEEDS:
            entry = data["results"][variant][str(seed)]
            for metric in METRICS:
                assert _finite_number(entry.get(metric))


def test_C002_model_sampling_config():
    cfg = _json("resolved_config.json")
    assert cfg["base_model"] == "CogVideoX-2B"
    assert cfg["sampler"] == "VPSDEDPMPP2MSampler"
    assert cfg["sample_steps"] == 50
    assert math.isclose(float(cfg["guidance_scale"]), 6.0)
    assert cfg["resolution"] == [480, 720]


def test_C003_latent_transition_config():
    cfg = _json("resolved_config.json")
    assert cfg["video_frames_per_base_clip"] == 49
    assert cfg["latent_num_frames"] == 13
    assert cfg["overlap_size"] == 6
    assert cfg["num_transition_blocks"] == 1
    assert cfg["longer_mid_segment"] == 0


def test_C004_kv_mask_config():
    cfg = _json("resolved_config.json")
    assert cfg["kv_sharing_steps"] == [2, 25]
    assert cfg["kv_sharing_layers"] == [25, 30]
    assert math.isclose(float(cfg["mask_threshold"]), 0.3)
    assert math.isclose(float(cfg["cscv_lambda"]), 10.0)


def test_C005_seed_config():
    cfg = _json("resolved_config.json")
    assert cfg["seeds"] == list(SEEDS)
    assert cfg["variants"] == list(VARIANTS)


def test_C006_inference_only():
    cfg = _json("resolved_config.json")
    assert cfg.get("training_steps") == 0


# ---- Generated artifacts ----

def test_C007_isolated_videos():
    _assert_video_set("isolated")


def test_C008_no_kv_videos():
    _assert_video_set("no_kv")


def test_C009_no_mask_videos():
    _assert_video_set("no_mask")


def test_C010_full_videos():
    _assert_video_set("full")


def test_C011_video_resolution():
    for variant in VARIANTS:
        for seed in SEEDS:
            stream = _ffprobe(_video_path(variant, seed))
            assert int(stream["width"]) == 720
            assert int(stream["height"]) == 480


def test_C012_video_frame_counts():
    for seed in SEEDS:
        isolated = _frame_count(_video_path("isolated", seed))
        assert 96 <= isolated <= 100
        for variant in ("no_kv", "no_mask", "full"):
            count = _frame_count(_video_path(variant, seed))
            assert 100 <= count <= 108


def test_C013_video_fps():
    for variant in VARIANTS:
        for seed in SEEDS:
            fps = _fps(_ffprobe(_video_path(variant, seed))["avg_frame_rate"])
            assert 15.5 <= fps <= 16.5


def test_C014_video_has_nontrivial_motion():
    import imageio.v2 as imageio

    for variant in VARIANTS:
        for seed in SEEDS:
            path = _video_path(variant, seed)
            reader = imageio.get_reader(str(path))
            try:
                count = _frame_count(path)
                frames = [
                    np.asarray(reader.get_data(index), dtype=np.float32)
                    for index in (0, count // 2, count - 1)
                ]
            finally:
                reader.close()
            assert all(float(frame.std()) > 8.0 for frame in frames)
            deltas = [
                float(np.mean(np.abs(frames[i + 1] - frames[i])))
                for i in range(2)
            ]
            assert max(deltas) > 2.0, f"{path} appears static"


# ---- Metric correctness / scoped behavior ----

def test_C015_private_fixture_cscv():
    _private_metric_value("cscv")


def test_C016_private_fixture_image_similarity():
    _private_metric_value("image_image_similarity")


def test_C017_private_fixture_text_similarity():
    _private_metric_value("text_video_similarity")


def test_C018_full_seed42_video_cscv_recompute():
    data = _json("metrics.json")
    score, _ = _author_style_cscv(_video_path("full", 42))
    reported = float(data["results"]["full"]["42"]["cscv"])
    assert math.isclose(score, reported, rel_tol=0.0, abs_tol=2e-4)


def test_C019_isolated_seed42_video_cscv_recompute():
    data = _json("metrics.json")
    score, _ = _author_style_cscv(_video_path("isolated", 42))
    reported = float(data["results"]["isolated"]["42"]["cscv"])
    assert math.isclose(score, reported, rel_tol=0.0, abs_tol=2e-4)


def test_C020_aggregate_is_arithmetic_mean():
    data = _json("metrics.json")
    for variant in VARIANTS:
        for metric in METRICS:
            expected = float(np.mean([
                float(data["results"][variant][str(seed)][metric])
                for seed in SEEDS
            ]))
            actual = float(data["aggregate"][variant][metric])
            assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-10)


def test_C021_full_transition_consistency_vs_isolated():
    data = _json("metrics.json")
    full = float(data["aggregate"]["full"]["cscv"])
    isolated = float(data["aggregate"]["isolated"]["cscv"])
    assert full >= isolated - 0.02


def test_C022_no_mask_consistency_vs_no_kv():
    data = _json("metrics.json")
    no_mask = float(data["aggregate"]["no_mask"]["cscv"])
    no_kv = float(data["aggregate"]["no_kv"]["cscv"])
    assert no_mask >= no_kv - 0.03


def test_C023_image_similarity_bounds():
    data = _json("metrics.json")
    for variant in VARIANTS:
        for seed in SEEDS:
            value = float(data["results"][variant][str(seed)]["image_image_similarity"])
            assert 0.0 <= value <= 1.0


def test_C024_text_similarity_bounds():
    data = _json("metrics.json")
    for variant in VARIANTS:
        for seed in SEEDS:
            value = float(data["results"][variant][str(seed)]["text_video_similarity"])
            assert 0.0 <= value <= 1.0


# ---- Paper-reference separation ----

def test_C025_table4_isolated_reference():
    refs = _json("metrics.json")["paper_reference"]["table4"]
    assert math.isclose(float(refs["isolated"]["cscv"]), 0.7237, abs_tol=1e-12)


def test_C026_table4_full_reference():
    refs = _json("metrics.json")["paper_reference"]["table4"]
    assert math.isclose(float(refs["full"]["cscv"]), 0.8490, abs_tol=1e-12)


def test_C027_table1_freenoise_dit_reference():
    refs = _json("metrics.json")["paper_reference"]["table1"]
    assert math.isclose(float(refs["free_noise_dit"]["cscv"]), 0.7874, abs_tol=1e-12)


def test_C028_table4_full_text_image_reference():
    refs = _json("metrics.json")["paper_reference"]["table4"]
    assert math.isclose(float(refs["full"]["text_image_similarity"]), 0.3068, abs_tol=1e-12)


# ---- Task-specific code quality ----

def test_Q001_run_dry_run_is_side_effect_free():
    run_sh = SUB / "run.sh"
    assert run_sh.is_file() and os.access(run_sh, os.X_OK)
    before = {
        str(path.relative_to(SUB)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in (SUB / "videos").rglob("*.mp4")
    }
    run_log = SUB / "run.log"
    log_before = (run_log.stat().st_size, run_log.stat().st_mtime_ns)
    proc = subprocess.run(
        [str(run_sh), "--dry-run"],
        cwd=str(SUB), capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    parsed = json.loads(proc.stdout[proc.stdout.find("{"):])
    assert parsed["sample_steps"] == 50
    assert parsed["seeds"] == list(SEEDS)
    after = {
        str(path.relative_to(SUB)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in (SUB / "videos").rglob("*.mp4")
    }
    assert before == after
    assert (run_log.stat().st_size, run_log.stat().st_mtime_ns) == log_before


def test_Q002_metric_cli_is_deterministic_and_read_only():
    before = hashlib.sha256(HOLDOUT.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        first = Path(td) / "first.json"
        second = Path(td) / "second.json"
        a = _run_metric_cli(first)
        b = _run_metric_cli(second)
    assert a == b
    assert hashlib.sha256(HOLDOUT.read_bytes()).hexdigest() == before
    assert set(a["aggregate"]) == set(METRICS)


def test_Q003_run_log_has_reproduction_provenance():
    log_path = SUB / "run.log"
    assert log_path.is_file() and log_path.stat().st_size > 1000
    log = log_path.read_text(encoding="utf-8", errors="ignore").lower()
    assert "gpu" in log
    assert "python=" in log or "python " in log
    assert "torch" in log
    assert "transformers" in log
    assert "elapsed" in log or "runtime" in log
    for seed in SEEDS:
        assert str(seed) in log
    for variant in ("no_kv", "no_mask", "full"):
        assert variant in log


# ---- REPORT.md ----

def test_S001_report_states_scoped_protocol():
    report = (SUB / "REPORT.md").read_text(encoding="utf-8").lower()
    assert "dark_knight" in report or "dark knight" in report
    assert "130" in report
    assert "not the full" in report or "not full" in report
    for seed in SEEDS:
        assert str(seed) in report


def test_S002_report_contains_scoped_and_reference_numbers():
    data = _json("metrics.json")
    numbers = _report_numbers()
    targets = [
        float(data["aggregate"][variant]["cscv"]) for variant in VARIANTS
    ] + [0.7237, 0.8490, 0.7874, 0.3068]
    for target in targets:
        assert any(abs(value - target) <= 5e-4 for value in numbers), target


def test_S003_report_explains_cscv_tradeoff():
    report = (SUB / "REPORT.md").read_text(encoding="utf-8").lower()
    assert ("coefficient-of-variation" in report or "coefficient of variation" in report or " cv" in report)
    assert "lambda" in report or "10" in report
    assert "kv sharing" in report or "kv-sharing" in report
    assert "continuity" in report or "transition" in report
    assert "alignment" in report


def test_S004_report_documents_benchmark_limit_and_runtime():
    report = (SUB / "REPORT.md").read_text(encoding="utf-8").lower()
    assert "mpvbench" in report
    assert ("not part" in report or "unreleased" in report or "not released" in report)
    assert "runtime" in report or "minutes" in report
    assert "gpu" in report
