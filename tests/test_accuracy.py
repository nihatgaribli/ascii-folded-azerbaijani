from pathlib import Path
import sys
import unittest
from unittest.mock import patch


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "src"), *sys.path]):
    import e3_accuracy


class ByteTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.replace(" ", "").encode("utf-8"))


class EncodeItemTests(unittest.TestCase):
    def test_short_context_crops_the_same_passage_prefix_before_ablation(self):
        rest = ("Question?", "One", "Two", "Three", "Four")
        passage = "short words " * 100 + "şəhər"
        folded = passage.replace("ş", "s").replace("ə", "e")
        variants = [
            (("url", "1", "standard", 0, False, 0), (passage, *rest)),
            (("url", "1", "ascii", 0, True, 0), (folded, *rest)),
        ]
        standard, ascii_folded = e3_accuracy.encode_item(variants, ByteTokenizer(), None, 128)
        self.assertTrue(standard[0][-1])
        self.assertTrue(ascii_folded[0][-1])
        self.assertFalse(ascii_folded[0][4])
        self.assertEqual(standard[1], ascii_folded[1])
        self.assertLess(len(standard[1]), 128)
