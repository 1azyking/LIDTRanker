import os
from pathlib import Path
import unittest

from lidtranker import Predictor
from lidtranker.cli import _expand_cifs


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MODELS = os.environ.get("LIDTRANKER_TEST_MODELS")


class UsageTests(unittest.TestCase):
    def test_directory_inputs(self):
        actual = _expand_cifs([EXAMPLES])
        self.assertIn(EXAMPLES / "MnGa2S4.cif", actual)

    @unittest.skipUnless(MODELS, "set LIDTRANKER_TEST_MODELS to a frozen model directory")
    def test_cif_quickstart(self):
        result = Predictor(MODELS).predict(EXAMPLES / "MnGa2S4.cif").set_index("matID")
        self.assertEqual(result.loc["MnGa2S4", "relative_to_reference"], "above")
        self.assertEqual(result.loc["baseline-67", "relative_to_reference"], "reference")

    @unittest.skipUnless(MODELS, "set LIDTRANKER_TEST_MODELS to a frozen model directory")
    def test_embedding_example_no_encoder_needed(self):
        result = Predictor(MODELS).rank_embeddings(EXAMPLES / "candidate_eg_mp.csv", reference=True)
        got = dict(zip(result.matID, result.relative_to_reference))
        self.assertEqual(got["mp-20025-Mn(GaS2)2"], "above")
        self.assertEqual(got["syn-LiPb3GeS4Cl3"], "below")
        self.assertEqual(got["syn-Sn11(PS4)4I10"], "below")
