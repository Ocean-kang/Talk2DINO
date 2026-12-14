import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embedding_utils import (
    collect_embedding_texts,
    missing_embedding_texts,
    validate_embedding_coverage,
)


class EmbeddingCoverageTests(unittest.TestCase):
    def test_collects_raw_caption_missing_from_augmented_pool(self):
        raw_caption = "At the picture is a scene of an outside town."
        raw = [raw_caption, "A second raw caption."]
        raw_pool = [
            {"text": raw_caption, "candidate_id": "raw_0"},
            {"text": "A baseline-only candidate."},
        ]
        augmented_pool = [{"text": "A CoCu concept candidate."}]
        eligible = [{"text": "An eligible phrase."}]

        texts = collect_embedding_texts(raw, raw_pool, augmented_pool, eligible)

        self.assertIn(raw_caption, texts)
        self.assertIn("A baseline-only candidate.", texts)
        self.assertIn("A CoCu concept candidate.", texts)
        self.assertIn("An eligible phrase.", texts)
        self.assertEqual(len(texts), len(set(texts)))

    def test_embedding_coverage_reports_missing_exact_keys(self):
        required = ["raw baseline caption", "CoCu candidate"]
        embeddings = {"CoCu candidate": object()}
        self.assertEqual(missing_embedding_texts(required, embeddings), ["raw baseline caption"])
        with self.assertRaisesRegex(RuntimeError, "raw baseline caption"):
            validate_embedding_coverage(required, embeddings, context="unit test")

    def test_exact_text_is_preserved(self):
        text = " Caption with  intentional spacing. "
        self.assertEqual(collect_embedding_texts([text]), [text])


if __name__ == "__main__":
    unittest.main()
