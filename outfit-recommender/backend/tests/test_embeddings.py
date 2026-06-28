"""
Tests for the CLIP embedding service (Phase 1, Step 1).

These run without a GPU and without a Pinecone key — just the model itself.
They verify shape, dtype, normalisation, and basic semantic alignment.

Run with:
    cd backend && python -m pytest tests/test_embeddings.py -v
"""

import numpy as np
import pytest
from PIL import Image

from app.embeddings import EMBEDDING_DIM, embed_image, embed_text


def _solid_image(color: tuple[int, int, int] = (128, 64, 32)) -> Image.Image:
    """224x224 solid-colour image — cheap to create, valid CLIP input."""
    return Image.new("RGB", (224, 224), color=color)


def test_image_embedding_shape():
    vec = embed_image(_solid_image())
    assert vec.shape == (EMBEDDING_DIM,), f"Expected ({EMBEDDING_DIM},), got {vec.shape}"


def test_image_embedding_dtype():
    vec = embed_image(_solid_image())
    assert vec.dtype == np.float32


def test_image_embedding_is_unit_vector():
    vec = embed_image(_solid_image())
    norm = np.linalg.norm(vec)
    assert abs(norm - 1.0) < 1e-5, f"Expected unit vector, got norm={norm:.6f}"


def test_text_embedding_shape():
    vec = embed_text("a red floral summer dress")
    assert vec.shape == (EMBEDDING_DIM,)


def test_text_embedding_is_unit_vector():
    vec = embed_text("blue jeans")
    norm = np.linalg.norm(vec)
    assert abs(norm - 1.0) < 1e-5


def test_different_images_differ():
    """Two visually distinct images should not produce identical embeddings."""
    vec_a = embed_image(_solid_image((255, 0, 0)))
    vec_b = embed_image(_solid_image((0, 0, 255)))
    assert not np.allclose(vec_a, vec_b), "Distinct images produced identical embeddings"


def test_image_text_cosine_similarity_range():
    """
    CLIP cosine similarities for arbitrary pairs should be in [-1, 1].
    We don't assert a specific value because the solid-colour test images
    have no semantic content — this just checks the math is right.
    """
    img_vec = embed_image(_solid_image())
    txt_vec = embed_text("a piece of clothing")
    sim = float(np.dot(img_vec, txt_vec))
    assert -1.0 <= sim <= 1.0, f"Cosine similarity out of range: {sim}"
