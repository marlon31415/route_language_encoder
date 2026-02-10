# BERT generates token level embeddings.
# Option 1: Run per routing step, mean pool over tokens to get step embeddings
# Option 2: Run over entire route description, mean pool over tokens to get route embedding
#
# BERT models:
#   bert-base-uncased: 110M parameters, 12 layers, 768 hidden dim
#   distilbert-base-uncased: 66M parameters, 6 layers, 768 hidden dim -> Best speed/quality ratio
#   prajjwal1/bert-medium: 41M parameters, 6 layers, 512 hidden dim
#   prajjwal1/bert-small: 29M parameters, 4 layers, 512 hidden dim
#   prajjwal1/bert-mini: 11M parameters, 4 layers, 256 hidden dim
#   prajjwal1/bert-tiny: 4M parameters, 2 layers, 128 hidden dim

import torch
import torch.nn as nn
from timm.layers import Mlp
from transformers import AutoTokenizer, AutoModel

from route_language_encoder.utils.encoder_utils import EncoderOutput


class RouteTextEncoder(nn.Module):
    def __init__(
        self, model_name="prajjwal1/bert-small", freeze=False, max_route_steps=20
    ):
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)

        self.hidden_dim = self.bert.config.hidden_size
        self.steps_position_emb = Mlp(
            in_features=2,
            hidden_features=self.hidden_dim,
            out_features=self.hidden_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )
        self.max_route_steps = max_route_steps

        if freeze:
            for p in self.bert.parameters():
                p.requires_grad = False

    def forward(
        self, route_descriptions, route_maneuver_positions, pool_level="route"
    ) -> EncoderOutput:
        """
        route_descriptions: List[List[str]] - each inner list is a route with multiple steps
        route_maneuver_positions (torch.Tensor): (B, max_steps, 2) positions of maneuvers/steps
        pool_level: "step" or "route"
            - "step": return batched embeddings per step, shape (B, max_steps, H)
            - "route": return one embedding per route, shape (B, H)

        Returns:
            EncoderOutput: NamedTuple containing:
                - x (torch.Tensor): embeddings
                - steps_mask (Optional[torch.Tensor]): mask indicating padding (True=padding, False=valid)
        """
        # Truncate route steps
        assert route_maneuver_positions.shape[1] >= self.max_route_steps, (
            f"route_maneuver_positions must have at least {self.max_route_steps} steps, "
            f"but got {route_maneuver_positions.shape[1]}"
        )
        truncated_routes = [
            route[: self.max_route_steps] for route in route_descriptions
        ]
        # Flatten all steps
        flat_routes = [step for route in truncated_routes for step in route]
        route_lengths = [len(route) for route in truncated_routes]

        enc = self.tokenizer(
            flat_routes, padding=True, truncation=True, return_tensors="pt"
        )

        outputs = self.bert(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
        )

        # (num_steps, T, H)
        token_embeddings = outputs.last_hidden_state

        # Masked mean pooling over tokens
        mask = enc["attention_mask"].unsqueeze(-1)  # (num_steps, T, 1)
        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1)
        step_embeddings = summed / counts  # (num_steps, H)

        # Reshape to (B, max_steps, H) with padding
        max_steps = max(route_lengths)
        batch_size = len(route_lengths)
        padded_embeddings = torch.zeros(
            batch_size, max_steps, self.hidden_dim, device=step_embeddings.device
        )

        # Create mask: True for padding, False for valid steps
        steps_mask = torch.ones(
            batch_size, max_steps, dtype=torch.bool, device=step_embeddings.device
        )

        idx = 0
        for b, length in enumerate(route_lengths):
            padded_embeddings[b, :length] = step_embeddings[idx : idx + length]
            steps_mask[b, :length] = False
            idx += length

        position_input = route_maneuver_positions.to(step_embeddings.device)
        position_input = position_input[:, :max_steps]
        padded_embeddings = padded_embeddings + self.steps_position_emb(position_input)

        if pool_level == "step":
            return EncoderOutput(x=padded_embeddings, steps_mask=steps_mask)

        elif pool_level == "route":
            # Mean pool steps to get route embeddings
            valid_mask = ~steps_mask
            mask = valid_mask.unsqueeze(-1)
            route_embeddings = (padded_embeddings * mask).sum(dim=1) / mask.sum(
                dim=1
            ).clamp(min=1)
            return EncoderOutput(x=route_embeddings)  # (B, H)

        else:
            raise ValueError(f"pool_level must be 'step' or 'route', got {pool_level}")


if __name__ == "__main__":
    encoder = RouteTextEncoder(freeze=False)

    routes = [
        [
            "In 50 meters turn right onto Pine Street.",
            "Continue straight for 200 meters.",
            "Turn left.",
        ],
        [
            "Keep left and merge onto Highway 101.",
        ],
    ]
    route_positions = torch.zeros((2, 3, 2))

    # Step-level embeddings
    step_output = encoder(routes, route_positions, pool_level="step")
    print(f"Step embeddings shape: {step_output.x.shape}")
    print(f"Step mask shape: {step_output.steps_mask.shape}")
    print(f"Step mask: {step_output.steps_mask}")
    # (B, max_steps, 512) → (2, 3, 512) → batch=2, max_steps=3

    # Route-level embeddings
    route_output = encoder(routes, route_positions, pool_level="route")
    print(f"Route embeddings shape: {route_output.x.shape}")
    print(f"Route mask: {route_output.steps_mask}")
    # (2, 512) → 2 routes
