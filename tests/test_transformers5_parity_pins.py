"""Swin2SR must preprocess with the PIL backend and run eager attention, as it did under transformers 4.57.6.
The package loader runs on a tiny random Swin2SR snapshot written here, so no weights are downloaded."""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import swin2sr_super_resolution_pipeline.pipeline as pl  # noqa: E402


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "snapshot"
    root.mkdir()
    config = transformers.Swin2SRConfig(
        image_size=16,
        embed_dim=12,
        depths=[1],
        num_heads=[1],
        window_size=8,
        upscale=pl.UPSCALE,
        upsampler="pixelshuffle",
        mlp_ratio=2.0,
    )
    torch.manual_seed(0)
    transformers.Swin2SRForImageSuperResolution(config).save_pretrained(root)
    transformers.Swin2SRImageProcessor(do_rescale=True, do_pad=True, pad_size=8).save_pretrained(root)
    files = [
        {"path": f.name, "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
        for f in sorted(root.iterdir())
    ]
    manifest = {"modelId": pl.MODEL_ID, "revision": pl.MODEL_REVISION, "files": files}
    (root / pl.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return root


@pytest.mark.skipif(transformers.__version__.startswith("4."), reason="4.x has only the PIL image processor")
def test_the_pipeline_loads_the_pil_image_processor(snapshot, monkeypatch):
    class Refused:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise AssertionError("backend-dependent Swin2SRImageProcessor was loaded")

    # On 5.x the plain name is the torchvision backend if torchvision is installed; the loader must avoid it.
    # transformers replaces its sys.modules entry while loading, so patch the module the loader will import.
    monkeypatch.setattr(sys.modules["transformers"], "Swin2SRImageProcessor", Refused)
    processor = pl.load_image_processor(snapshot, local_files_only=True)
    assert type(processor).__name__ == "Swin2SRImageProcessorPil"
    pl.Swin2SRPipeline.from_pretrained(device="cpu", weights_dir=snapshot)


def test_the_loaded_processor_rescales_and_pads_as_under_4_57_6(snapshot):
    """Bytes times 1/255 rounded once to float32, then symmetric padding to the next multiple of 8 (a full
    extra block where the side is already one). The torchvision backend rounds differently."""
    image = np.random.default_rng(0).integers(0, 256, (19, 24, 3), dtype=np.uint8)
    processor = pl.load_image_processor(snapshot, local_files_only=True)
    pixel_values = processor(images=Image.fromarray(image), return_tensors="pt")["pixel_values"].numpy()
    scaled = (image.astype(np.float64) * (1 / 255)).astype(np.float32)
    expected = np.pad(scaled, ((0, 5), (0, 8), (0, 0)), mode="symmetric").transpose(2, 0, 1)[None]
    assert np.array_equal(pixel_values, expected)


def test_attention_is_eager_as_under_4_57_6(snapshot):
    model = pl.Swin2SRPipeline.from_pretrained(device="cpu", weights_dir=snapshot)._model
    assert {str(m.config._attn_implementation) for m in model.modules() if hasattr(m, "config")} == {"eager"}
