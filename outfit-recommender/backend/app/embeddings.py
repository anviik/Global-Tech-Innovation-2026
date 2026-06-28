"""
CLIP embedding service — Phase 1, Step 1.

Wraps openai/clip-vit-base-patch32 from Hugging Face to produce 512-dim L2-normalised
embeddings for both images and text.

Model is loaded once at module import time and reused for every call.
Inference runs on CPU by default; set DEVICE=cuda in .env to use a GPU.

Production note: in a higher-throughput system you'd batch requests and run the model
behind a dedicated inference server (TorchServe, Triton). Here we call it synchronously
from FastAPI — fine for a hackathon demo load, not for production traffic.
"""

import os
from functools import lru_cache
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"
EMBEDDING_DIM = 512
DEVICE = os.getenv("DEVICE", "cpu")


@lru_cache(maxsize=1)
def _load_model() -> tuple[CLIPModel, CLIPProcessor]:
    """Load and cache CLIP model + processor. Called once on first use."""
    model = CLIPModel.from_pretrained(MODEL_ID).to(DEVICE)
    model.eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, processor


def embed_image(image: Image.Image) -> np.ndarray:
    """
    Embed a PIL Image using CLIP's vision encoder.

    Returns a 512-dim float32 numpy array, L2-normalised (unit vector).
    """
    model, processor = _load_model()
    inputs = processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze(0).cpu().numpy().astype(np.float32)


def embed_image_bytes(data: bytes) -> np.ndarray:
    """Convenience wrapper: accepts raw image bytes (e.g. from an HTTP upload)."""
    image = Image.open(BytesIO(data)).convert("RGB")
    return embed_image(image)


def embed_text(text: str) -> np.ndarray:
    """
    Embed a text string using CLIP's text encoder.

    Returns a 512-dim float32 numpy array, L2-normalised.
    Useful for text-based search and occasion filtering.
    """
    model, processor = _load_model()
    inputs = processor(text=[text], return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        features = model.get_text_features(**inputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze(0).cpu().numpy().astype(np.float32)
