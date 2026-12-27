#!/usr/bin/env python3
from huggingface_hub import snapshot_download

snapshot_download(
    "voxnexusai/VoxNexus-MT-0.6B",
    local_dir="VoxNexus-MT-0.6B",
    allow_patterns=[
        "*.json",
        "*.safetensors",
        "README.md",
        "LICENSE",
        "NOTICE",
        "GEMMA_TERMS",
        "hf_textonly.py",
    ],
)
