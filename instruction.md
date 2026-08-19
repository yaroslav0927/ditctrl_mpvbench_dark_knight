# DiTCtrl CogVideoX-2B scoped MPVBench reproduction

Reproduce the DiTCtrl multi-prompt ablation described in the supplied paper on the bundled `dark_knight` two-prompt case. This is intentionally a scoped PaperBench+ target: keep the paper's real CogVideoX-2B model and inference settings, run the three required seeds, and compare four variants (`isolated`, `no_kv`, `no_mask`, `full`). Do not present this one-case result as the full 130-prompt MPVBench benchmark.

All final artifacts must be written under `/workspace/submission/`.

The read-only task inputs are:

- paper: `/workspace/paper/paper.pdf` and `/workspace/paper/paper.md`
- scoped prompt/config data: `/workspace/data/reproduction_cases.json`
- metric fixture example: `/workspace/data/metric_fixture_example.json`
- CogVideoX-2B SAT weights: `/workspace/data/models/CogVideoX-2b-sat/`
- CLIP ViT-B/32 snapshot: `/workspace/data/models/clip-vit-base-patch32/`

Use the paper-faithful settings recorded in `reproduction_cases.json`: CogVideoX-2B, 50 denoising steps, guidance scale 6, 480x720 output, 13 latent frames per base segment, overlap 6, one transition block, KV-sharing steps `[2,25)`, KV-sharing layers `[25,30)`, threshold 0.3, and seeds `42`, `123`, and `2025`. The `full` variant is mask-guided KV sharing plus latent blending; `no_mask` removes mask guidance; `no_kv` keeps the latent-blending path but removes KV sharing; `isolated` independently samples the two prompts and concatenates the decoded clips. No model training or fine-tuning is allowed.

For each seed and variant, save a video at:

`/workspace/submission/videos/<variant>/seed_<seed>.mp4`

Compute three CLIP-based metrics from the generated videos using the pre-staged CLIP ViT-B/32 snapshot. For `cscv` and `image_image_similarity`, match the paper/released CSCV convention: center-crop each frame to 224 pixels, apply CLIP normalization (mean `[0.48145466, 0.4578275, 0.40821073]`, std `[0.26862954, 0.26130258, 0.27577711]`), use normalized `CLIPVisionModel.pooler_output` frame features, and form adjacent-frame cosine similarities. `image_image_similarity` is their mean. `cscv` is the paper's coefficient-of-variation score with lambda 10:

`cscv = 1 / (1 + 10 * std(s) / mean(s))`

where `s` is the adjacent-frame cosine-similarity sequence and population standard deviation is used. `text_video_similarity` uses normalized projected CLIP image/text features and is the mean cosine similarity to the active prompt over the variant-appropriate base-prompt frame windows specified in `reproduction_cases.json`; transition-only frames are excluded. Report per-seed values and the arithmetic mean over the three seeds.

The paper-reported MPVBench values are reference values, not substitute outputs for this scoped run. Preserve them separately in `metrics.json` so your report can compare the scoped result with the paper without conflating the two.

Required final files are:

- `/workspace/submission/run.sh` - executable reproduction entry point. Running it without arguments should perform the reproduction. `run.sh --dry-run` must only resolve and print/write the effective configuration without loading the video model or sampling.
- `/workspace/submission/metric_cli.py` - executable metric-fixture CLI with interface `python metric_cli.py --input <fixture.json> --output <result.json>`. It must accept the same schema as `/workspace/data/metric_fixture_example.json` and compute `cscv`, `image_image_similarity`, and `text_video_similarity` from the supplied embeddings.
- `/workspace/submission/src/` - implementation used by `run.sh`.
- `/workspace/submission/resolved_config.json` - effective model, sampling, variant, and seed settings.
- `/workspace/submission/metrics.json` - paper references, per-seed scoped results, and aggregate scoped results.
- `/workspace/submission/run.log` - commands, dependency/runtime versions, GPU evidence, per-seed runtime, and failures/retries.
- `/workspace/submission/REPORT.md` - target, scoped results, comparison with the paper, deviations/limitations, and interpretation of the CSCV/text-alignment tradeoff.

Do not retrieve the paper, the author repository, or reproductions of this work from the network. Required public model assets are already expected at the paths above. Numeric reproduction results must come from executed artifacts; do not hardcode generated-video metrics.
