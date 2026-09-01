import re
from typing import NamedTuple

import torch

# "in <N> meters" -- the distance suffix appended to every step but the first.
# Anchored on the trailing unit so it cannot match a roundabout exit ordinal
# ("take exit 2"), which is a bare number with no unit.
_STEP_DISTANCE_RE = re.compile(r"\bin (\d+) meters\b")


class EncoderOutput(NamedTuple):
    """One embedding per route step, plus the padding mask that goes with it.

    ``steps_mask`` follows nn.MultiheadAttention's key_padding_mask convention:
    True marks a padded step.
    """

    x: torch.Tensor
    steps_mask: torch.Tensor


def separate_steps(route_description: str) -> list[str]:
    return [step.strip() for step in route_description.split(";")]


def truncate_route_description(route_description: str, max_route_steps: int) -> str:
    """Drop the leading "depart" step and cap the rest at max_route_steps."""
    steps = separate_steps(route_description)
    return "; ".join(steps[1 : max_route_steps + 1])


def to_cumulative_distances(route_description: str) -> str:
    """Restate each step's distance as the distance from the route start.

    OSRM measures a step's distance from the *previous* maneuver, so
    "Turn left in 80 meters; Turn right in 220 meters" means the right turn is 300 m
    away, not 220 m. The maneuver positions handed to the model alongside the text are
    ego-relative, so the two channels only agree on the first step and disagree by a
    growing offset after that. Accumulating makes the text say what the geometry says.

    Must run before :func:`truncate_route_description`, which drops the leading "Depart"
    step -- the sum has to start at the route origin to mean "distance from ego".

    Steps without a distance (a bare "Depart") are passed through untouched and
    contribute nothing to the running total.
    """
    total = 0
    out = []
    for step in separate_steps(route_description):
        match = _STEP_DISTANCE_RE.search(step)
        if match is None:
            out.append(step)
            continue
        total += int(match.group(1))
        out.append(
            step[: match.start(1)] + str(total) + step[match.end(1) :]
        )
    return "; ".join(out)
