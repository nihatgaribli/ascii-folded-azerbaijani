import unittest

from src.strip import LETTER_PAIRS, az_lower, standardize, strip


class StripTests(unittest.TestCase):
    def test_fold_full_alphabet(self):
        self.assertEqual(strip("əı şçğöü Əİ ŞÇĞÖÜ iI"), "ei scgou EI SCGOU iI")

    def test_each_condition_changes_only_its_letter_family(self):
        text = "əƏıİşŞçÇğĞöÖüÜ"
        for condition, (letters, replacements) in LETTER_PAIRS.items():
            with self.subTest(condition=condition):
                self.assertEqual(strip(text, condition), text.replace(letters, replacements))

    def test_normalizes_combining_characters(self):
        text = "I\u0307 i\u0307 ı\u0307 s\u0327 g\u0306 cafe\u0301"
        self.assertEqual(standardize(text), "İ i ı ş ğ café")
        self.assertEqual(strip(text), "I i i s g café")

    def test_fold_is_idempotent(self):
        text = "İŞ ığı, ŞƏHƏR!"
        self.assertEqual(strip(strip(text)), strip(text))

    def test_azerbaijani_lowercase(self):
        self.assertEqual(az_lower("I İ Ə Ş"), "ı i ə ş")
