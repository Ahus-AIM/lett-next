from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from lett_next.hub import LETTNeXt


def export_checkpoint(checkpoint_path: Path, output_dir: Path) -> None:
    """Save inference weights and the Hub configuration to a new directory."""
    if output_dir.exists():
        raise FileExistsError(f"The export directory {output_dir} already exists.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint.get("config_snapshot") or checkpoint.get("config") or {}
    model_name = checkpoint.get("model_name") or config.get("model_name")
    if not isinstance(model_name, str):
        raise ValueError("The checkpoint must specify a model name.")

    model = LETTNeXt(
        model_name=model_name,
        deep_supervision=bool(config.get("deep_supervision", False)),
    )
    weights = checkpoint["model_state"]
    if all(key.startswith("module.") for key in weights):
        weights = {key.removeprefix("module."): value for key, value in weights.items()}
    # The anatomy head contributes only to training.
    inference_weights = {
        key: value for key, value in weights.items() if not key.startswith("aux_out.")
    }
    model.network.load_state_dict(inference_weights, strict=True)
    model.eval()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as staging:
        staged_model = Path(staging) / "model"
        model.save_pretrained(staged_model)
        staged_model.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export LETT-NeXt weights for Hugging Face."
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/checkpoint.pt")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
