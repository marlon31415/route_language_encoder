import logging
from typing import Optional

from timm.layers import Mlp
import torch
from torch import nn

from route_language_encoder.vocabulary_encoder.vocabulary import (
    VOCAB,
    DISTANCE_VOCAB,
    EXIT_VOCAB,
)
from route_language_encoder.utils.encoder_utils import EncoderOutput, separate_steps

logger = logging.getLogger(__name__)


class VocabularyRouteEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim,
        max_route_steps=20,
        max_step_length=16,
        token_pool="cls",
        token_encoder_layers=2,
        token_encoder_heads=4,
    ):
        super().__init__()

        self.max_route_steps = max_route_steps
        self.max_step_length = max_step_length
        if token_pool not in ("cls", "mean"):
            raise ValueError(f"token_pool must be 'cls' or 'mean', got {token_pool}")
        self.token_pool = token_pool

        self.max_distance_vocab_value = max(DISTANCE_VOCAB.values())
        self.max_distance_key = max(int(k) for k in DISTANCE_VOCAB)
        max_vocab_value = max(
            max(VOCAB.values()), self.max_distance_vocab_value, max(EXIT_VOCAB.values())
        )
        # +1 for zero-indexing, +1 for the out-of-vocabulary numeric bucket
        vocab_size = max_vocab_value + 1 + 1
        self.oov_number_id = max_vocab_value + 1
        self._unknown_words = set()

        self.token_emb = nn.Embedding(vocab_size, hidden_dim)
        # No padding_idx: this table is indexed by slot number, not token id, so
        # padding_idx=0 would permanently zero slot 0 -- which is always [CLS].
        self.token_positional_emb = nn.Embedding(self.max_step_length, hidden_dim)
        self.steps_positional_emb = nn.Embedding(self.max_route_steps, hidden_dim)
        if self.token_pool == "cls":
            # Mean pooling cannot bind a token to its slot: mean(emb + pos) splits into
            # mean(emb) + mean(pos), so word order is unrecoverable and the direction
            # word -- the only part that says left vs right -- is averaged down to 1/T
            # of a vector dominated by [CLS]/in/meters/[SEP], which every step shares.
            # Attention lets the readout weight `left` instead.
            heads = token_encoder_heads
            while heads > 1 and hidden_dim % heads != 0:
                heads -= 1
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=heads,
                dim_feedforward=hidden_dim * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.token_encoder = nn.TransformerEncoder(layer, num_layers=token_encoder_layers)

        # (x, y, cos heading, sin heading). Heading is fed as its cosine/sine rather than
        # the raw angle so the encoding stays continuous across the +/-pi wrap, matching
        # how the scene encoder represents agent and lane orientation.
        self.steps_position_emb = Mlp(
            in_features=4,
            hidden_features=hidden_dim,
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )

    def forward(
        self,
        route_descriptions: list[str],
        route_maneuver_positions: torch.Tensor,
        pool_level: str = "route",
        route_maneuver_headings: Optional[torch.Tensor] = None,
    ) -> EncoderOutput:
        """
        Encodes a batch of route descriptions and generates one embedding per route.
        Args:
            route_descriptions (list[str]): -> route description (str) -> list of steps (str; separated by ';')
            route_maneuver_positions (torch.Tensor): (n_routes, n_maneuvers, 2) Tensor indicating positions of maneuvers/steps in the routes.
            pool_level (str): "step" or "route" to control output granularity.
            route_maneuver_headings (Optional[torch.Tensor]): (n_routes, n_maneuvers) heading of
                travel after each maneuver, in the same ego-local frame as the positions. Zeros
                when unavailable, which the model sees as "pointing straight ahead".
        Returns:
            EncoderOutput: NamedTuple containing:
                - x (torch.Tensor): A tensor of shape (n_routes, hidden_dim) if pool_level is "route",
                                    otherwise (n_routes, n_steps, hidden_dim) representing the encoded route descriptions
                - steps_mask (Optional[torch.Tensor]): A mask tensor indicating valid steps if pool_level is "step", otherwise None
        """
        device = self.token_emb.weight.device
        # ----------------------------
        # Tokenize route descriptions
        # ----------------------------
        # token_ids: [n_routes, n_steps, n_tokens] with n_tokens = n_words
        # tokens_mask: [n_routes, n_steps, n_tokens] -> Convention: True for valid tokens, False for padding
        # steps_mask: [n_routes, n_steps] -> Convention: True for valid steps, False for padding
        token_ids, tokens_mask = self.tokenize_routes(route_descriptions)
        token_ids = token_ids.to(device)
        tokens_mask = tokens_mask.to(device)
        steps_mask = torch.sum(tokens_mask, dim=-1) > 0

        assert route_maneuver_positions.shape[1] >= self.max_route_steps, (
            f"route_maneuver_positions must have at least {self.max_route_steps} steps, "
            f"but got {route_maneuver_positions.shape[1]}"
        )
        route_maneuver_positions = route_maneuver_positions[:, : self.max_route_steps]
        if route_maneuver_headings is None:
            route_maneuver_headings = torch.zeros(
                route_maneuver_positions.shape[:2],
                device=route_maneuver_positions.device,
                dtype=route_maneuver_positions.dtype,
            )
        else:
            route_maneuver_headings = route_maneuver_headings[
                :, : self.max_route_steps
            ].to(device=route_maneuver_positions.device)

        # ----------------------------
        # Process token dimension
        # ----------------------------
        # Positional embeddings for tokens (words in steps)
        step_arange = torch.arange(self.max_step_length, device=device)
        tokens_positional_emb = self.token_positional_emb(step_arange)[
            None, None, :, :
        ]  # [1,1,n_tokens,dim]

        x = (
            self.token_emb(token_ids) + tokens_positional_emb
        )  # [n_routes,n_steps,n_tokens,dim]

        if self.token_pool == "cls":
            x = self._encode_tokens(x, tokens_mask)  # [n_routes,n_steps,dim]
        else:
            # Masked mean pooling over tokens
            tokens_mask_e = tokens_mask.unsqueeze(-1)  # [n_routes,n_steps,n_tokens,1]
            x = (x * tokens_mask_e).sum(dim=2) / tokens_mask_e.sum(dim=2).clamp(
                min=1
            )  # [n_routes,n_steps,dim]

        # ----------------------------
        # Process steps dimension
        # ----------------------------
        # Positional embeddings for routing steps
        steps_arange = torch.arange(self.max_route_steps, device=device)
        steps_positional_emb = self.steps_positional_emb(steps_arange)[
            None, :, :
        ]  # [1,n_steps,dim]
        steps_pose = torch.cat(
            [
                route_maneuver_positions,
                torch.cos(route_maneuver_headings).unsqueeze(-1),
                torch.sin(route_maneuver_headings).unsqueeze(-1),
            ],
            dim=-1,
        )  # [n_routes, n_steps, 4]
        steps_position_emb = self.steps_position_emb(steps_pose)
        x = x + steps_positional_emb + steps_position_emb  # [n_routes,n_steps,dim]
        if pool_level == "step":
            assert x.ndim == 3
            return EncoderOutput(x=x, steps_mask=~steps_mask.bool())

        if pool_level != "route":
            raise ValueError(f"pool_level must be 'step' or 'route', got {pool_level}")

        # Masked mean pooling over steps
        mask = steps_mask.unsqueeze(-1)  # [n_routes,n_steps,1]
        x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # [n_routes,dim]
        assert x.ndim == 2

        return EncoderOutput(x=x)

    def _encode_tokens(
        self, x: torch.Tensor, tokens_mask: torch.Tensor
    ) -> torch.Tensor:
        """Self-attend over the tokens of each step and read out at [CLS].

        Args:
            x: [n_routes, n_steps, n_tokens, dim] token embeddings.
            tokens_mask: [n_routes, n_steps, n_tokens], True for real tokens.
        Returns:
            [n_routes, n_steps, dim]
        """
        n_routes, n_steps, n_tokens, dim = x.shape
        x = x.reshape(n_routes * n_steps, n_tokens, dim)
        pad = ~tokens_mask.reshape(n_routes * n_steps, n_tokens)

        # A padded step has no real tokens at all, and a row that is masked everywhere
        # makes attention softmax over an all -inf row, which is NaN. Leave slot 0
        # attendable for those rows and discard the result afterwards; the step is
        # excluded downstream by steps_mask either way.
        empty = pad.all(dim=1)
        if empty.any():
            pad = pad.clone()
            pad[empty, 0] = False

        x = self.token_encoder(x, src_key_padding_mask=pad)
        x = x[:, 0, :]  # [CLS] sits at slot 0 of every step
        if empty.any():
            x = torch.where(empty.unsqueeze(-1), torch.zeros_like(x), x)
        return x.reshape(n_routes, n_steps, dim)

    def tokenize_routes(
        self, route_descriptions: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Processes and tokenizes a batch of route descriptions.

        Args:
            route_descriptions (list[str]): List of route descriptions, each as a single string.
        Returns (tuple[torch.Tensor, torch.Tensor]):
            token_ids (n_routes, max_route_steps, max_step_length): Token IDs.
            mask (n_routes, max_route_steps, max_step_length): Boolean tensor of the same shape indicating valid tokens.
        """
        n_routes = len(route_descriptions)
        token_ids = torch.full(
            (n_routes, self.max_route_steps, self.max_step_length),
            VOCAB["[PAD]"],
            dtype=torch.long,
        )
        mask = torch.zeros(
            (n_routes, self.max_route_steps, self.max_step_length), dtype=torch.bool
        )

        for r, route in enumerate(route_descriptions):
            steps = separate_steps(route)
            for s, step in enumerate(steps[: self.max_route_steps]):
                tokens = self.tokenize_step(step)[: self.max_step_length]
                token_ids[r, s, : len(tokens)] = torch.tensor(tokens)
                mask[r, s, : len(tokens)] = True
        return token_ids, mask

    def tokenize_step(self, step: str) -> list[int]:
        """
        Tokenizes a single route step into a list of token IDs.
        Args:
            step (str): A single route step as a string.
        Returns:
            list[int]: A list of token IDs representing the tokenized words of the routing step.
        """
        step = step.lower()
        step = step.replace(",", " ,")
        step = step.replace("-", " ")
        words = step.split()
        tokens = [VOCAB["[CLS]"]]

        for w in words:
            if w.isdigit():
                tokens.append(self._number_token(w, previous=tokens[-1]))
            else:
                tokens.append(VOCAB.get(w, VOCAB["[UNK]"]))
                if tokens[-1] == VOCAB["[UNK]"] and w not in self._unknown_words:
                    # Warn once per distinct word: this runs inside forward().
                    self._unknown_words.add(w)
                    logger.warning("unknown word %r during route tokenization", w)

        tokens.append(VOCAB["[SEP]"])
        return tokens

    def _number_token(self, word: str, previous: int) -> int:
        """Map a digit string to a token, using the preceding token to pick the space.

        Every number in the generated grammar is either a roundabout exit ordinal
        ("take exit N") or a distance in metres ("in N meters"). They are disjoint
        quantities and must not share ids: exits are small integers absent from
        DISTANCE_VOCAB, so routing them through it collapsed every exit number onto the
        single out-of-range distance bucket.
        """
        if previous == VOCAB["exit"]:
            return EXIT_VOCAB.get(word, self.oov_number_id)
        if word in DISTANCE_VOCAB:
            return DISTANCE_VOCAB[word]
        value = int(word)
        if value > self.max_distance_key:
            # Saturate rather than falling into the out-of-vocabulary bucket, so a long
            # leg still reads as "far" instead of as an unparseable number.
            return DISTANCE_VOCAB[str(self.max_distance_key)]
        # In range but not a multiple of 10 -- round to the nearest bucket.
        return DISTANCE_VOCAB[str(int(round(value / 10.0)) * 10)]
