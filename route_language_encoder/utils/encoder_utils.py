from typing import NamedTuple, Optional
import torch


class EncoderOutput(NamedTuple):
    x: torch.Tensor
    steps_mask: Optional[torch.Tensor] = None


def separate_steps(route_description: str) -> list[str]:
    return [step.strip() for step in route_description.split(";")]
