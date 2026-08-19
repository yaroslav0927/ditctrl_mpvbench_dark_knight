# Required public model assets

These assets are intentionally not bundled in this lightweight delivery archive. They must be pre-staged before Harbor runs so the agent and oracle do not depend on a live download.

## CogVideoX-2B SAT weights

Expected runtime root: `/workspace/data/models/CogVideoX-2b-sat/`

- VAE archive: `https://cloud.tsinghua.edu.cn/f/fdba7608a49c463ba754/?dl=1`
  - Extract to: `models/CogVideoX-2b-sat/vae/3d-vae.pt`
- Transformer archive: `https://cloud.tsinghua.edu.cn/f/556a3e1329e74f1bac45/?dl=1`
  - Extract to: `models/CogVideoX-2b-sat/transformer/`
  - The directory must contain the SAT checkpoint and `latest` marker expected by CogVideoX.
- T5 encoder/tokenizer source: `https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`
  - Pinned model revision: `1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`.
  - Copy the pinned snapshot's `text_encoder/` and `tokenizer/` files into `models/CogVideoX-2b-sat/t5-v1_1-xxl/`.

## CLIP metric model

Expected runtime root: `/workspace/data/models/clip-vit-base-patch32/`

- Source: `https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`
- Pinned model revision: `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.
- Snapshot the complete pinned repository so `transformers` can load it with `local_files_only=True`.

## Staging notes

The task uses internet access with a blacklist, but these model assets are required inputs and must be present before the run. Do not rely on the agent fetching them. After staging, preserve the directory names exactly as listed above.
