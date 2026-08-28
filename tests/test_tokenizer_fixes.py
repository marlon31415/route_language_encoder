"""Regression tests for the numeric-token and readout fixes.

Roundabout exits used to collapse onto the out-of-range distance bucket, which made
"take exit 1" identical to "take exit 4" and to "more than 1000 metres away". Measured
in closed-loop simulation, roundabout scenarios were the worst-scoring bucket by a wide
margin (mean confident-error 0.65 vs 0.16 for a plain turn).
"""
import torch

from route_language_encoder.vocabulary_encoder.encoder import VocabularyRouteEncoder
from route_language_encoder.vocabulary_encoder.vocabulary import (
    DISTANCE_VOCAB,
    EXIT_VOCAB,
    VOCAB,
)

# Every phrase maneuver_to_instruction can emit, from route_description_generation.
PHRASES = [
    "Depart", "Depart heading left", "Depart heading right", "Depart heading straight",
    "Arrive at destination", "Arrive on the left", "Arrive on the right",
    "Arrive on the straight", "Continue", "Continue left", "Continue right",
    "Continue straight", "Continue uturn", "Continue slight left",
    "Continue slight right", "Continue sharp left", "Turn left", "Turn right",
    "Turn straight", "Turn uturn", "Turn slight left", "Turn slight right",
    "Turn sharp left", "Turn sharp right", "Turn left at the end of the road",
    "Turn right at the end of the road", "Turn straight at the end of the road",
    "Road ends", "Enter the roundabout", "At the roundabout, take exit 1",
    "At the roundabout, take exit 2", "At the roundabout, take exit 3",
    "At the roundabout, take exit 4", "At the roundabout, turn left",
    "Keep slight left at the fork", "Keep slight right at the fork", "Keep to the fork",
    "Merge left", "Take the on-ramp left", "Take the off-ramp right",
    "Use the indicated lane",
]


def _encoder(**kw):
    return VocabularyRouteEncoder(hidden_dim=16, max_route_steps=3, **kw)


class TestNumericTokens:
    def test_exit_ordinals_are_distinguishable(self):
        enc = _encoder()
        first = enc.tokenize_step("At the roundabout, take exit 1")
        third = enc.tokenize_step("At the roundabout, take exit 3")
        assert first != third
        assert first[-2] == EXIT_VOCAB["1"]
        assert third[-2] == EXIT_VOCAB["3"]

    def test_exit_ids_never_collide_with_distances(self):
        enc = _encoder()
        distance_tokens = set(enc.tokenize_step("Turn left in 1200 meters"))
        assert not distance_tokens & set(EXIT_VOCAB.values())
        assert not set(EXIT_VOCAB.values()) & set(DISTANCE_VOCAB.values())
        assert not set(EXIT_VOCAB.values()) & set(VOCAB.values())

    def test_long_distance_saturates_instead_of_falling_out_of_vocabulary(self):
        enc = _encoder()
        assert enc.tokenize_step("Turn left in 1200 meters")[-3] == DISTANCE_VOCAB["1000"]

    def test_off_grid_distance_rounds_to_nearest_bucket(self):
        enc = _encoder()
        assert enc.tokenize_step("Turn left in 84 meters")[-3] == DISTANCE_VOCAB["80"]

    def test_every_generated_phrase_is_in_vocabulary_and_fits(self):
        enc = _encoder()
        for phrase in PHRASES:
            for suffix in ("", " in 250 meters"):
                tokens = enc.tokenize_step(phrase + suffix)
                assert VOCAB["[UNK]"] not in tokens, phrase + suffix
                assert len(tokens) <= enc.max_step_length, phrase + suffix
                assert tokens[-1] == VOCAB["[SEP]"], phrase + suffix


class TestTokenReadout:
    def test_mean_pooling_is_order_blind_but_cls_is_not(self):
        """The defect [CLS] readout exists to fix: mean(emb + pos) drops word order."""
        pos = torch.zeros(2, 1, 2)
        scrambled = ["turn left in 80 meters", "80 turn meters in left"]
        for pool, order_sensitive in (("mean", False), ("cls", True)):
            enc = VocabularyRouteEncoder(
                hidden_dim=16, max_route_steps=1, token_pool=pool
            ).eval()
            with torch.no_grad():
                x = enc(scrambled, pos, pool_level="step").x
            diff = float((x[0, 0] - x[1, 0]).abs().max())
            assert (diff > 1e-4) is order_sensitive, (pool, diff)

    def test_fully_padded_step_does_not_produce_nan(self):
        """A one-step route leaves later steps with no real tokens at all."""
        enc = VocabularyRouteEncoder(hidden_dim=16, max_route_steps=3, token_pool="cls").eval()
        with torch.no_grad():
            out = enc(["Arrive at destination in 0 meters"], torch.zeros(1, 3, 2),
                      pool_level="step")
        assert torch.isfinite(out.x).all()
        assert bool(out.steps_mask[0, 1]) and bool(out.steps_mask[0, 2])

    def test_gradients_reach_the_token_encoder(self):
        enc = VocabularyRouteEncoder(hidden_dim=16, max_route_steps=2, token_pool="cls")
        enc(["Turn left in 80 meters; Arrive at destination in 0 meters"],
            torch.zeros(1, 2, 2), pool_level="step").x.sum().backward()
        total = sum(
            p.grad.norm().item() for p in enc.token_encoder.parameters() if p.grad is not None
        )
        assert total > 0


class TestCumulativeDistances:
    """OSRM measures each step from the *previous* maneuver; the positions handed to the
    model alongside the text are ego-relative. Accumulating makes the two agree."""

    def test_distances_accumulate_from_the_route_start(self):
        from route_language_encoder.utils.encoder_utils import to_cumulative_distances

        got = to_cumulative_distances(
            "Depart; Turn left in 80 meters; Turn right in 220 meters; "
            "Arrive at destination in 50 meters"
        )
        assert got == (
            "Depart; Turn left in 80 meters; Turn right in 300 meters; "
            "Arrive at destination in 350 meters"
        )

    def test_roundabout_exit_ordinal_is_not_accumulated(self):
        """"take exit 2" is a bare number; only "in N meters" is a distance."""
        from route_language_encoder.utils.encoder_utils import to_cumulative_distances

        got = to_cumulative_distances(
            "Depart; At the roundabout, take exit 2 in 90 meters; "
            "Arrive on the left in 40 meters"
        )
        assert "take exit 2 in 90 meters" in got
        assert got.endswith("Arrive on the left in 130 meters")

    def test_steps_without_a_distance_pass_through(self):
        from route_language_encoder.utils.encoder_utils import to_cumulative_distances

        assert to_cumulative_distances("Depart") == "Depart"
        assert to_cumulative_distances("") == ""

    def test_accumulated_values_tokenize_to_real_distance_buckets(self):
        """Accumulating pushes values off the raw 10 m grid, so what matters is that the
        tokenizer still snaps them into the distance range rather than the OOV bucket."""
        from route_language_encoder.utils.encoder_utils import (
            separate_steps,
            to_cumulative_distances,
        )

        enc = _encoder()
        distance_ids = set(DISTANCE_VOCAB.values())
        desc = "; ".join(["Depart"] + [f"Turn left in {d} meters" for d in (90, 210, 270)])
        seen = 0
        for step in separate_steps(to_cumulative_distances(desc)):
            if "meters" not in step:
                continue
            # the token before "meters" is the distance
            tokens = enc.tokenize_step(step)
            assert tokens[-3] in distance_ids, step
            assert tokens[-3] != enc.oov_number_id, step
            seen += 1
        assert seen == 3
