import unittest

import torch

from route_language_encoder.vocabulary_encoder.encoder import VocabularyRouteEncoder


class TestVocabularyEncoder(unittest.TestCase):
    def test_step_mask_and_shapes(self):
        encoder = VocabularyRouteEncoder(
            hidden_dim=8, max_route_steps=4, max_step_length=6
        )

        routes = [
            "turn left; continue straight",
            "merge right",
        ]
        route_positions = torch.zeros((2, 4, 2))

        step_output = encoder(routes, route_positions, pool_level="step")
        self.assertEqual(step_output.x.shape, (2, 4, 8))
        self.assertEqual(step_output.steps_mask.shape, (2, 4))
        expected_mask = torch.tensor(
            [
                [False, False, True, True],
                [False, True, True, True],
            ]
        )
        self.assertTrue(torch.equal(step_output.steps_mask, expected_mask))

        route_output = encoder(routes, route_positions, pool_level="route")
        self.assertEqual(route_output.x.shape, (2, 8))
        self.assertIsNone(route_output.steps_mask)

    def test_max_route_steps_truncation(self):
        encoder = VocabularyRouteEncoder(
            hidden_dim=8, max_route_steps=3, max_step_length=6
        )

        routes = [
            "turn left; continue straight; merge right; turn left; continue straight",
            "merge right",
        ]
        route_positions = torch.zeros((2, 6, 2))

        step_output = encoder(routes, route_positions, pool_level="step")
        self.assertEqual(step_output.x.shape, (2, 3, 8))
        self.assertEqual(step_output.steps_mask.shape, (2, 3))
        expected_mask = torch.tensor(
            [
                [False, False, False],
                [False, True, True],
            ]
        )
        self.assertTrue(torch.equal(step_output.steps_mask, expected_mask))


if __name__ == "__main__":
    unittest.main()
