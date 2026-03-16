from __future__ import annotations

import unittest

from qwen3_asr_diarization.models import SpeakerTurn, Word
from qwen3_asr_diarization.postprocess import (
    assign_speakers,
    group_utterances,
    restore_surface_tokens,
    smooth_speaker_islands,
)


class PostprocessTests(unittest.TestCase):
    def test_restore_surface_tokens_keeps_punctuation(self) -> None:
        restored = restore_surface_tokens("Привет, мир!", ["Привет", "мир"])
        self.assertEqual(restored, ["Привет,", "мир!"])

    def test_assign_speakers_uses_overlap_not_only_word_start(self) -> None:
        words = [Word(text="hello", start=0.90, end=1.30)]
        turns = [
            SpeakerTurn(start=0.00, end=1.00, speaker="Speaker 00"),
            SpeakerTurn(start=1.00, end=2.00, speaker="Speaker 01"),
        ]

        assigned = assign_speakers(words, turns)
        self.assertEqual(assigned[0].speaker, "Speaker 01")

    def test_smooth_speaker_islands_merges_short_middle_run(self) -> None:
        words = [
            Word(text="one", start=0.0, end=0.2, speaker="Speaker 00", speaker_confidence=0.9),
            Word(text="two", start=0.2, end=0.4, speaker="Speaker 00", speaker_confidence=0.9),
            Word(text="oops", start=0.4, end=0.7, speaker="Speaker 01", speaker_confidence=0.4),
            Word(text="three", start=0.7, end=0.9, speaker="Speaker 00", speaker_confidence=0.9),
        ]

        smoothed = smooth_speaker_islands(words)
        self.assertEqual([word.speaker for word in smoothed], ["Speaker 00"] * 4)

    def test_group_utterances_splits_on_speaker_change(self) -> None:
        words = [
            Word(text="Hello,", start=0.0, end=0.2, speaker="Speaker 00"),
            Word(text="world!", start=0.2, end=0.4, speaker="Speaker 00"),
            Word(text="Hi.", start=0.6, end=0.8, speaker="Speaker 01"),
        ]

        utterances = group_utterances(words)
        self.assertEqual(len(utterances), 2)
        self.assertEqual(utterances[0].text, "Hello, world!")
        self.assertEqual(utterances[1].speaker, "Speaker 01")


if __name__ == "__main__":
    unittest.main()

