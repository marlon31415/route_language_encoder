from typing import NamedTuple, Optional
import torch


class EncoderOutput(NamedTuple):
    x: torch.Tensor
    steps_mask: Optional[torch.Tensor] = None


def separate_steps(route_description: str) -> list[str]:
    return [step.strip() for step in route_description.split(";")]


def truncate_route_description(route_description: str, max_route_steps: int) -> str:
    """Drop the leading "depart" step and cap the rest at max_route_steps."""
    steps = separate_steps(route_description)
    return "; ".join(steps[1 : max_route_steps + 1])
