import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaModel

import code_bert_score


class TestSources(unittest.TestCase):
    def setUp(self):
        # A local byte-level tokenizer with RoBERTa special tokens.
        special = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
        vocab = special + sorted(pre_tokenizers.ByteLevel.alphabet())
        backend = Tokenizer(models.BPE({t: i for i, t in enumerate(vocab)}, []))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0))
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, bos_token="<s>", cls_token="<s>", sep_token="</s>",
            eos_token="</s>", pad_token="<pad>", unk_token="<unk>", model_max_length=32,
        )
        self.model = RobertaModel(RobertaConfig(
            vocab_size=len(self.tokenizer), hidden_size=8, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=16, output_hidden_states=True,
        )).eval()

    def score(self, candidates, references, sources, **kwargs):
        with patch("code_bert_score.score.AutoTokenizer.from_pretrained", return_value=self.tokenizer), \
             patch("code_bert_score.score.get_model", return_value=self.model):
            return torch.stack(code_bert_score.score(
                candidates, references, sources=sources, lang="python", device="cpu", **kwargs
            ), dim=-1)

    def test_one_source_per_candidate_with_multiple_references(self):
        for all_layers in (False, True):
            with self.subTest(all_layers=all_layers):
                flat = self.score(["a", "a", "b"], ["d", "a", "c"], ["x", "x", "y"],
                                  all_layers=all_layers)
                expected = torch.stack((flat[..., :2, :].max(dim=-2).values, flat[..., 2, :]), dim=-2)
                grouped = self.score(["a", "b"], [["d", "a"], ["c"]], ["x", "y"],
                                     all_layers=all_layers)
                torch.testing.assert_close(grouped, expected)

    def test_same_joined_input_with_different_source_boundaries(self):
        # Both candidate inputs become "a \nb", but only the first has code.
        actual = self.score(["b", ""], ["b", "c"], ["a", "a \nb"], batch_size=1)
        torch.testing.assert_close(actual[0], torch.ones(4))
        torch.testing.assert_close(actual[1], torch.zeros(4))

    def test_scorer_groups_references_per_layer(self):
        with patch("code_bert_score.scorer.AutoTokenizer.from_pretrained", return_value=self.tokenizer), \
             patch("code_bert_score.scorer.get_model", return_value=self.model):
            scorer = code_bert_score.BERTScorer(lang="python", all_layers=True, device="cpu")
        flat = scorer.score(["a", "a", "b"], ["d", "a", "c"])
        grouped = scorer.score(["a", "b"], [["d", "a"], ["c"]])
        for scores, actual in zip(flat, grouped):
            expected = torch.stack((scores[:, :2].max(dim=1).values, scores[:, 2]), dim=1)
            torch.testing.assert_close(actual, expected)
