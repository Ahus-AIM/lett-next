from __future__ import annotations

from huggingface_hub import PyTorchModelHubMixin
from torch import Tensor, nn

from .models import _final_logits, build_model


class LETTNeXt(nn.Module, PyTorchModelHubMixin):
    """Predict lesion logits from prepared CT and RECIST crops."""

    def __init__(
        self,
        model_name: str = "mednextv2_f32",
        in_channels: int = 3,
        deep_supervision: bool = True,
    ) -> None:
        super().__init__()
        self.network = build_model(
            model_name,
            in_channels=in_channels,
            deep_supervision=deep_supervision,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Map [N, 3, Z, Y, X] crops to [N, 1, Z, Y, X] logits."""
        return _final_logits(self.network(x))
