from typing import NamedTuple, Optional
import torch


class EncoderOutput(NamedTuple):
    x: torch.Tensor
    steps_mask: Optional[torch.Tensor] = None
