"""Small numerical regression tests for the teaching model."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

from llm_inference import (
    AttentionLayer,
    SimpleLLM,
    Tokenizer,
    TransformerBlock,
    generate_text,
    sample_next_token,
)


class TokenizerTests(unittest.TestCase):
    def test_words_punctuation_and_whitespace(self):
        t = Tokenizer()
        ids = t.encode("  HeLLo,\tworld!\nHow are you?!")
        self.assertEqual(ids, [4, 16, 5, 18, 6, 7, 8, 17, 18])
        self.assertEqual(t.decode(ids), "hello, world! how are you?!")
        self.assertEqual(t.encode(t.decode(ids)), ids)
        self.assertEqual(t.encode("  \n"), [])

    def test_unknown_words_special_tokens_and_explicit_space(self):
        t = Tokenizer()
        self.assertEqual(t.encode("<s> weather today. </s>"), [2, 1, 9, 15, 3])
        self.assertEqual(t.encode("<pad> <unk>"), [0, 1])
        self.assertEqual(t.decode([4, 19, 5, 123]), "hello world <unk>")


class SamplingTests(unittest.TestCase):
    def distribution(self, logits, **settings):
        # Capture the actual distribution without estimating it by repeated draws.
        with patch("llm_inference.np.random.choice", return_value=0) as choice:
            sample_next_token(logits, **settings)
        choice.assert_called_once()
        return choice.call_args.kwargs["p"]

    def test_nucleus_includes_crossing_token_in_original_id_order(self):
        logits = np.log([0.25, 0.15, 0.60])
        saved = logits.copy()
        p = self.distribution(logits, top_p=0.7)
        np.testing.assert_allclose(p, [0.25 / 0.85, 0, 0.6 / 0.85])
        np.testing.assert_array_equal(logits, saved)
        self.assertEqual(sample_next_token(logits, top_p=0.5), 2)

    def test_nucleus_stops_at_exact_boundary_and_breaks_ties_by_id(self):
        np.testing.assert_array_equal(self.distribution(np.zeros(4), top_p=0.5), [0.5, 0.5, 0, 0])
        np.testing.assert_array_equal(self.distribution(np.zeros(4), top_k=1), [1, 0, 0, 0])
        p = self.distribution(np.log([0.5, 0.3, 0.2]), top_p=0.8)
        np.testing.assert_allclose(p, [0.625, 0.375, 0])

    def test_nucleus_respects_the_float_just_above_a_boundary(self):
        above_half = np.nextafter(0.5, 1.0)
        for size in (2, 4, 8):
            with self.subTest(size=size):
                exact = self.distribution(np.zeros(size), top_p=0.5)
                higher = self.distribution(np.zeros(size), top_p=above_half)
                self.assertEqual(np.count_nonzero(exact), size // 2)
                self.assertEqual(np.count_nonzero(higher), size // 2 + 1)
        filtered = self.distribution(np.zeros(6), top_k=2, top_p=above_half)
        np.testing.assert_array_equal(filtered, [0.5, 0.5, 0, 0, 0, 0])
        higher = self.distribution(np.log([0.5, 0.3, 0.2]), top_p=np.nextafter(0.8, 1.0))
        np.testing.assert_allclose(higher, [0.5, 0.3, 0.2])

    def test_uniform_nucleus_cutoffs_use_the_full_probability_mass(self):
        for size in (3, 7, 10, 11, 20, 31):
            for count in range(1, size):
                cutoff = count / size
                with self.subTest(size=size, count=count):
                    logits = np.zeros(size)
                    exact = self.distribution(logits, top_p=cutoff)
                    higher = self.distribution(logits, top_p=np.nextafter(cutoff, 1.0))
                    self.assertEqual(np.count_nonzero(exact), count)
                    self.assertEqual(np.count_nonzero(higher), count + 1)

    def test_nucleus_keeps_collectively_significant_small_probabilities(self):
        # Each tail weight is below one ULP at a running sum of 2. Together
        # they put the mass of the first token strictly below one half.
        logits = np.full(100_002, -45.0)
        logits[:2] = 0.0
        p = self.distribution(logits, top_p=0.5)
        self.assertEqual(np.count_nonzero(p), 2)
        np.testing.assert_array_equal(p[:2], [0.5, 0.5])

    def test_temperature_then_top_k_then_renormalized_nucleus(self):
        logits = 2 * np.log([0.5, 0.3, 0.2])
        p = self.distribution(logits, temperature=2, top_k=2, top_p=0.6)
        np.testing.assert_array_equal(p, [1, 0, 0])
        p = self.distribution(logits, temperature=2, top_k=2, top_p=0.7)
        np.testing.assert_allclose(p, [0.625, 0.375, 0])

    def test_disabled_filters_and_large_k_keep_the_same_probabilities(self):
        probs = [0.25, 0.15, 0.6]
        for k, p in [(0, 0), (3, 1), (99, 1)]:
            with self.subTest(k=k, p=p):
                np.testing.assert_allclose(
                    self.distribution(np.log(probs), top_k=k, top_p=p), probs
                )

    def test_extreme_finite_logits_and_masked_entries(self):
        with np.errstate(all="raise"):
            logits = np.array([1e308, -1e308, -np.inf])
            self.assertEqual(sample_next_token(logits, temperature=1e-12), 0)
            p = self.distribution(logits, temperature=1e308)
            np.testing.assert_allclose(p, np.array([np.exp(2), 1, 0]) / (np.exp(2) + 1))
        self.assertEqual(sample_next_token([0, -np.inf]), 0)

    def test_bad_logits_and_settings_fail_before_sampling(self):
        for bad in ([], [[1, 2]], [np.nan], [0, np.inf], [-np.inf], [1j], ["1"]):
            with self.subTest(logits=bad), self.assertRaises(ValueError):
                sample_next_token(np.asarray(bad))
        settings = {
            "temperature": (0, -1, np.nan, np.inf, True),
            "top_k": (-1, 1.5, True),
            "top_p": (-0.2, 1.1, np.nan, True),
        }
        for key, values in settings.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    sample_next_token(np.ones(3), **{key: value})


class ModelTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(17)
        self.model = SimpleLLM(20, 8, 2, 2, 4)

    def test_odd_embedding_uses_unpaired_final_sine(self):
        model = SimpleLLM(20, 9, 3, 1, 4)
        positions = model.positional_encoding
        np.testing.assert_array_equal(positions[0], [0, 1, 0, 1, 0, 1, 0, 1, 0])
        self.assertAlmostEqual(positions[2, -1], np.sin(2 / 10000 ** (8 / 9)))
        self.assertEqual(model.forward(np.array([[2, 4]])).shape, (1, 2, 20))

    def test_dimensions_checked_even_with_optimized_python(self):
        for args in [(0, 8, 2, 1, 4), (20, 0, 2, 1, 4), (20, 8, 0, 1, 4),
                     (20, 8, 3, 1, 4), (20, 8, 2, 0, 4), (20, 8, 2, 1, -1),
                     (20, 8.0, 2, 1, 4), (20, 8, 2, True, 4)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                SimpleLLM(*args)
        with self.assertRaises(ValueError):
            AttentionLayer(7, 2)

    def test_token_bounds_shapes_and_max_length_one(self):
        for ids in ([1, 2], [[[1]]], [[]], np.empty((0, 2), dtype=int),
                    [[-1]], [[20]], [[True]], [[1.0]], [[0, 1, 2, 3, 4]]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.model.forward(np.asarray(ids))
        tiny = SimpleLLM(20, 4, 2, 1, 1)
        self.assertEqual(tiny.forward(np.array([[19]], dtype=np.uint32)).shape, (1, 1, 20))
        with self.assertRaisesRegex(ValueError, "max_seq_len"):
            tiny.forward(np.array([[4, 5]]))

    def test_causal_mask_produces_exact_prefix_means(self):
        mask = self.model.create_causal_mask(3)
        np.testing.assert_array_equal(mask, [[0, -np.inf, -np.inf], [0, 0, -np.inf], [0, 0, 0]])
        layer = AttentionLayer(2, 1)
        q = np.zeros((1, 1, 3, 2))
        v = np.array([[[[1, 3], [3, 5], [8, 13]]]], dtype=float)
        output, weights = layer.scaled_dot_product_attention(q, q, v, mask)
        np.testing.assert_allclose(weights[0, 0], [[1, 0, 0], [0.5, 0.5, 0], [1 / 3] * 3])
        np.testing.assert_allclose(output[0, 0], [[1, 3], [2, 4], [4, 7]])

    def test_identity_projections_preserve_head_order_and_scale(self):
        layer = AttentionLayer(4, 2)
        layer.W_q = layer.W_k = layer.W_v = layer.W_o = np.eye(4)
        x = np.array([[[1, 0, 0, 1], [0, 1, 0, 1]]])
        output, weights = layer.forward(x)
        p = 1 / (1 + np.exp(-1 / np.sqrt(2)))
        np.testing.assert_allclose(weights[0, 0], [[p, 1 - p], [1 - p, p]])
        np.testing.assert_allclose(weights[0, 1], 0.5)
        np.testing.assert_allclose(output[0], [[p, 1 - p, 0, 1], [1 - p, p, 0, 1]])

    def test_residuals_relu_and_normalization_act_per_position(self):
        block = TransformerBlock(embed_dim=2, num_heads=1, ff_dim=2)
        block.attention.W_o.fill(0)
        block.ffn.W1 = np.eye(2)
        block.ffn.W2 = np.diag([-4, 1])
        block.layer_norm2 = np.array([2, 3])
        # First row normalizes to roughly [1, -1], then ReLU and W2 add
        # [-4, 0] before the second normalization. The constant row stays zero.
        result = block.forward(np.array([[[3, 1], [2, 2]]]))
        np.testing.assert_allclose(result[0], [[-2, 3], [0, 0]], atol=2e-6)

    def test_batched_forward_equals_independent_causal_prefixes(self):
        ids = np.array([[4, 5, 6, 7], [4, 5, 1, 2]])
        logits = self.model.forward(ids)
        self.assertEqual(logits.shape, (2, 4, 20))
        self.assertTrue(np.isfinite(logits).all())
        self.assertFalse(np.allclose(logits[0, 2:], logits[1, 2:]))
        for row in range(2):
            for length in range(1, 5):
                prefix = self.model.forward(ids[row:row + 1, :length])
                np.testing.assert_allclose(logits[row, :length], prefix[0], atol=1e-12)

    def test_attention_rejects_wrong_shapes_and_fully_masked_rows(self):
        layer = AttentionLayer(4, 2)
        x = np.ones((1, 3, 4))
        for mask in (np.ones((2, 2)), np.ones((2, 1, 1, 3, 3)),
                     np.ones((3, 3), dtype=bool), [[0, 0, 0], [-np.inf] * 3, [0, 0, 0]]):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                layer.forward(x, mask)
        q = np.ones((1, 2, 3, 2))
        with self.assertRaises(ValueError):
            layer.scaled_dot_product_attention(q, q[:, :1], q)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer()
        self.model = SimpleLLM(20, 8, 2, 1, 4)

    def generate(self, prompt, count, **kwargs):
        with redirect_stdout(io.StringIO()):
            return generate_text(self.model, self.tokenizer, prompt, count, **kwargs)

    def test_uses_last_position_and_stops_at_eos(self):
        logits = np.zeros((1, 2, 20))
        logits[0, 0, 6] = 1
        logits[0, -1, 3] = 1
        with patch.object(self.model, "forward", return_value=logits) as forward:
            self.assertEqual(self.generate("Hello world", 2, top_k=1), "hello world </s>")
        forward.assert_called_once()
        np.testing.assert_array_equal(forward.call_args.args[0], [[4, 5]])

    def test_context_budget_zero_new_and_overlong_prompt(self):
        with patch("llm_inference.sample_next_token", return_value=18) as sample:
            self.assertEqual(self.generate("hello, world", 100), "hello, world!")
            sample.assert_called_once()
            self.assertEqual(self.generate("hello, world!", 100), "hello, world!")
            self.assertEqual(self.generate("Hello", 0), "hello")
            self.assertEqual(self.generate("", 0), "")
            sample.assert_called_once()
        with self.assertRaisesRegex(ValueError, "max_seq_len"):
            self.generate("hello, world!!", 1)
        for bad in (-1, 1.5, True):
            with self.subTest(count=bad), self.assertRaisesRegex(ValueError, "max_new_tokens"):
                self.generate("hello", bad)

    def test_empty_prompt_bootstraps_with_hidden_bos_and_appends_tokens(self):
        with patch.object(self.model, "forward", wraps=self.model.forward) as forward, \
                patch("llm_inference.sample_next_token", side_effect=[4, 5, 3]):
            self.assertEqual(self.generate("  ", 10), "hello world </s>")
        seen = [call.args[0].tolist() for call in forward.call_args_list]
        self.assertEqual(seen, [[[2]], [[2, 4]], [[2, 4, 5]]])


if __name__ == "__main__":
    unittest.main()
