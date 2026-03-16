from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SAMPLE_RATE = 16_000
DEFAULT_ASR_MODEL = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_PYANNOTE_MODEL = "pyannote/speaker-diarization-community-1"


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str
    source: str = ""

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    speaker: str | None = None
    speaker_confidence: float = 0.0

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)


@dataclass(frozen=True)
class Utterance:
    speaker: str
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class PipelineConfig:
    audio_path: Path
    output_dir: Path
    output_prefix: str
    asr_model: str = DEFAULT_ASR_MODEL
    aligner_model: str = DEFAULT_ALIGNER_MODEL
    diarizer: str = "auto"
    pyannote_model: str = DEFAULT_PYANNOTE_MODEL
    hf_token: str | None = None
    device: str = "cuda"
    dtype: str = "bfloat16"
    attn_implementation: str = "auto"
    batch_size: int = 4
    max_new_tokens: int = 512
    chunk_seconds: float = 170.0
    language: str | None = None
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    merge_gap_seconds: float = 0.25
    min_turn_seconds: float = 0.50
    speech_padding_seconds: float = 0.12


@dataclass(frozen=True)
class PipelineResult:
    config: PipelineConfig
    language: str
    diarizer_used: str
    turns: list[SpeakerTurn] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    utterances: list[Utterance] = field(default_factory=list)
