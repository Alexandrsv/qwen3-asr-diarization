from __future__ import annotations

import unittest

from qwen3_asr_diarization.pipeline import _should_retry_chunk


class PipelineTests(unittest.TestCase):
    def test_should_retry_when_large_tail_is_unaligned(self) -> None:
        self.assertTrue(_should_retry_chunk(chunk_duration=60.0, covered_until=51.0, retry_depth=0))

    def test_should_not_retry_for_small_tail_gap(self) -> None:
        self.assertFalse(_should_retry_chunk(chunk_duration=60.0, covered_until=55.5, retry_depth=0))

    def test_should_not_retry_when_chunk_is_already_small(self) -> None:
        self.assertFalse(_should_retry_chunk(chunk_duration=30.0, covered_until=20.0, retry_depth=0))

    def test_should_not_retry_past_max_depth(self) -> None:
        self.assertFalse(_should_retry_chunk(chunk_duration=60.0, covered_until=10.0, retry_depth=2))


if __name__ == "__main__":
    unittest.main()
