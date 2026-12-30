import tempfile
import unittest
from pathlib import Path

from src.second_brain import SecondBrain, sample_brain


class TestSecondBrain(unittest.TestCase):
    def setUp(self):
        self.brain = sample_brain()

    def test_add_note_normalises_tags(self):
        note = self.brain.add_note("New idea", "Body", [" ML ", "ml", "AI"])
        self.assertEqual(note.tags, ["ai", "ml"])
        self.assertEqual(len(self.brain), 6)

    def test_empty_title_rejected(self):
        with self.assertRaises(ValueError):
            self.brain.add_note("  ", "Body")

    def test_search_ranks_relevant_note_first(self):
        hits = self.brain.search("how to teach boosting")
        self.assertEqual(hits[0].note.title, "Teaching gradient boosting")
        self.assertGreater(hits[0].score, 0)

    def test_search_with_no_match_returns_empty(self):
        self.assertEqual(self.brain.search("underwater basket weaving"), [])

    def test_related_notes_exclude_self(self):
        related = self.brain.related(1)
        self.assertTrue(related)
        self.assertNotIn(1, [hit.note.id for hit in related])
        self.assertEqual(related[0].note.title, "Teaching gradient boosting")

    def test_tag_filter_and_counts(self):
        self.assertEqual(len(self.brain.notes_with_tag("teaching")), 3)
        self.assertEqual(self.brain.all_tags()["ml"], 3)

    def test_daily_digest(self):
        digest = self.brain.daily_digest("2026-12-30")
        self.assertEqual(len(digest.new_notes), 3)
        self.assertEqual(digest.review_suggestions[0].created, "2026-12-28")
        self.assertIn("Daily digest", digest.to_text())

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brain.json"
            self.brain.save(path)
            loaded = SecondBrain.load(path)
        self.assertEqual(len(loaded), len(self.brain))
        self.assertEqual(loaded.search("boosting")[0].note.title,
                         self.brain.search("boosting")[0].note.title)


if __name__ == "__main__":
    unittest.main()
