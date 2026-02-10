import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from route_language_encoder.bert_encoder.encoder import RouteTextEncoder


class _DummyTokenizer:
    def __call__(self, texts, padding=True, truncation=True, return_tensors="pt"):
        lengths = [max(1, len(t.split())) for t in texts]
        max_len = max(lengths)
        input_ids = torch.zeros((len(texts), max_len), dtype=torch.long)
        attention_mask = torch.zeros((len(texts), max_len), dtype=torch.long)
        for i, length in enumerate(lengths):
            attention_mask[i, :length] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class _DummyModel:
    def __init__(self, hidden_size=8):
        self.config = SimpleNamespace(hidden_size=hidden_size)

    def parameters(self):
        return []

    def __call__(self, input_ids=None, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        hidden = torch.ones((batch_size, seq_len, self.config.hidden_size))
        return SimpleNamespace(last_hidden_state=hidden)


class TestBertEncoder(unittest.TestCase):
    @patch("route_language_encoder.bert_encoder.encoder.AutoTokenizer.from_pretrained")
    @patch("route_language_encoder.bert_encoder.encoder.AutoModel.from_pretrained")
    def test_step_and_route_outputs(self, mock_model, mock_tokenizer):
        mock_tokenizer.return_value = _DummyTokenizer()
        mock_model.return_value = _DummyModel(hidden_size=8)

        encoder = RouteTextEncoder(model_name="dummy", freeze=True)

        routes = [
            ["turn left", "continue straight"],
            ["merge right"],
        ]
        route_positions = torch.zeros((2, 20, 2))

        step_output = encoder(routes, route_positions, pool_level="step")
        self.assertEqual(step_output.x.shape, (2, 2, 8))
        self.assertEqual(step_output.steps_mask.shape, (2, 2))
        expected_mask = torch.tensor([[False, False], [False, True]])
        self.assertTrue(torch.equal(step_output.steps_mask, expected_mask))

        route_output = encoder(routes, route_positions, pool_level="route")
        self.assertEqual(route_output.x.shape, (2, 8))
        self.assertIsNone(route_output.steps_mask)

    @patch("route_language_encoder.bert_encoder.encoder.AutoTokenizer.from_pretrained")
    @patch("route_language_encoder.bert_encoder.encoder.AutoModel.from_pretrained")
    def test_max_route_steps_truncation(self, mock_model, mock_tokenizer):
        mock_tokenizer.return_value = _DummyTokenizer()
        mock_model.return_value = _DummyModel(hidden_size=8)

        encoder = RouteTextEncoder(model_name="dummy", freeze=False, max_route_steps=2)

        routes = [
            ["turn left", "continue straight", "merge right"],
            ["merge right"],
        ]
        route_positions = torch.zeros((2, 20, 2))

        step_output = encoder(routes, route_positions, pool_level="step")
        self.assertEqual(step_output.x.shape, (2, 2, 8))
        self.assertEqual(step_output.steps_mask.shape, (2, 2))
        expected_mask = torch.tensor([[False, False], [False, True]])
        self.assertTrue(torch.equal(step_output.steps_mask, expected_mask))


if __name__ == "__main__":
    unittest.main()
