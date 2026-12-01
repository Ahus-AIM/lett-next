from pathlib import Path

import pytest
import torch

from lett_next.submission_cpu import _load_model


def test_hub_export_reloads_with_submitted_logits(tmp_path: Path) -> None:
    pytest.importorskip("huggingface_hub")
    pytest.importorskip("safetensors")

    from lett_next.hub import LETTNeXt
    from scripts.export_hub import export_checkpoint

    checkpoint = Path(__file__).resolve().parents[1] / "artifacts" / "checkpoint.pt"
    export_dir = tmp_path / "model"
    export_checkpoint(checkpoint, export_dir)
    assert (export_dir / "model.safetensors").is_file()
    assert (export_dir / "config.json").is_file()

    restored = LETTNeXt.from_pretrained(export_dir, local_files_only=True, strict=True)
    reference = _load_model(
        checkpoint, model_name="mednextv2_f32", deep_supervision=True
    )

    generator = torch.Generator().manual_seed(43)
    batch = torch.randn((1, 3, 16, 32, 32), generator=generator)
    with torch.inference_mode():
        expected = reference(batch)
        actual = restored(batch)
    assert isinstance(expected, torch.Tensor)
    assert actual.shape == (1, 1, 16, 32, 32)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
