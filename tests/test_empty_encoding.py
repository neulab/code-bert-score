import unittest

from tokenizers import Tokenizer, models, processors
from transformers import PreTrainedTokenizerFast

from code_bert_score.utils import sent_encode


class TestEmptyEncoding(unittest.TestCase):
    def test_empty_input_uses_tokenizer_post_processor(self):
        vocab = {"<s>": 0, "</s>": 1, "<unk>": 2}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        backend.post_processor = processors.TemplateProcessing(
            single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 1)]
        )
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
        for text in ("", " \t\n"):
            with self.subTest(text=text):
                self.assertEqual(sent_encode(tokenizer, text), [0, 1])
