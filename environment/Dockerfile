FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3-pip \
        python3.10-dev \
        build-essential \
        ninja-build \
        ffmpeg \
        git \
        ca-certificates \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m pip install --no-cache-dir --upgrade \
        pip==24.2 \
        setuptools==75.1.0 \
        wheel==0.44.0

RUN python3.10 -m pip install --no-cache-dir \
        torch==2.4.1 \
        torchvision==0.19.1 \
        torchaudio==2.4.1 \
        --index-url https://download.pytorch.org/whl/cu121

RUN python3.10 -m pip install --no-cache-dir \
        accelerate==0.34.2 \
        albumentations==1.4.18 \
        av==12.3.0 \
        beautifulsoup4==4.12.3 \
        beartype==0.19.0 \
        datasets==3.0.1 \
        deepspeed==0.15.2 \
        diffusers==0.30.3 \
        einops==0.8.0 \
        ftfy==6.2.3 \
        func-timeout==4.3.5 \
        huggingface-hub==0.25.1 \
        imageio==2.35.1 \
        imageio-ffmpeg==0.5.1 \
        kornia==0.7.3 \
        matplotlib==3.9.2 \
        numpy==1.26.4 \
        omegaconf==2.3.0 \
        opencv-python-headless==4.10.0.84 \
        packaging==24.1 \
        Pillow==10.4.0 \
        protobuf==4.25.5 \
        pytorch-lightning==2.4.0 \
        PyYAML==6.0.2 \
        safetensors==0.4.5 \
        scikit-image==0.24.0 \
        scikit-learn==1.5.2 \
        sentencepiece==0.2.0 \
        SwissArmyTransformer==0.4.12 \
        tensorboard==2.17.1 \
        timm==1.0.9 \
        tomesd==0.1.3 \
        torchdiffeq==0.2.4 \
        torchsde==0.2.6 \
        tqdm==4.66.5 \
        transformers==4.44.2 \
        wandb==0.17.5 \
        xformers==0.0.28.post1

WORKDIR /workspace

COPY paper/ /workspace/paper/
COPY data/ /workspace/data/
COPY smoke.sh /usr/local/bin/paperbench-smoke

RUN chmod +x /usr/local/bin/paperbench-smoke \
    && mkdir -p /workspace/submission \
    && /usr/local/bin/paperbench-smoke

# Tests, the oracle solution, and the author repository are intentionally not copied.
