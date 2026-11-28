"""
Unit tests — ImageProcessor
"""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocessing.image_processor import ImageProcessor


@pytest.fixture
def processor():
    return ImageProcessor(target_size=(128, 128), normalize=False)


def test_preprocess_shape(processor):
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    out = processor.preprocess(img)
    assert out.shape == (128, 128, 3)


def test_preprocess_dtype(processor):
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    out = processor.preprocess(img)
    assert out.dtype == np.float32


def test_preprocess_range(processor):
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    out = processor.preprocess(img)
    assert out.max() <= 1.0 + 1e-6


def test_normalized_range():
    proc = ImageProcessor(target_size=(64, 64), normalize=True)
    img  = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    out  = proc.preprocess(img)
    # Normalized values may fall outside [0, 1] — just check shape and dtype
    assert out.shape == (64, 64, 3)
    assert out.dtype == np.float32


def test_heatmap_shape(processor):
    img  = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    amap = np.random.rand(200, 200).astype(np.float32)
    out  = processor.postprocess_heatmap(amap, img)
    assert out.shape == (128, 128, 3)
    assert out.dtype == np.uint8


def test_create_empty_mask(processor):
    mask = processor.create_empty_mask()
    assert mask.shape == (128, 128)
    assert mask.sum() == 0
