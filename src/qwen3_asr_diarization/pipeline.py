from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

from .diarization import build_diarizer
from .models import PipelineConfig, PipelineResult, SAMPLE_RATE, Word
from .postprocess import (
    assign_speakers,
    group_utterances,
    restore_surface_tokens,
    smooth_sentence_majority,
    smooth_speaker_islands,
)

_LANGUAGE_ALIASES = {
    "auto": None,
    "ru": "Russian",
    "russian": "Russian",
    "en": "English",
    "english": "English",
    "de": "German",
    "german": "German",
    "fr": "French",
    "french": "French",
    "es": "Spanish",
    "spanish": "Spanish",
    "it": "Italian",
    "italian": "Italian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "zh": "Chinese",
    "chinese": "Chinese",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
}

_MAX_UNALIGNED_TAIL_SECONDS = 6.0
_MIN_RETRY_CHUNK_SECONDS = 30.0
_MAX_RETRY_DEPTH = 2


def _load_audio(audio_path: Path):
    import librosa
    import numpy as np

    waveform, sample_rate = librosa.load(str(audio_path), sr=None, mono=False)
    waveform = np.asarray(waveform, dtype="float32")

    if waveform.ndim == 2:
        if waveform.shape[0] <= 8 and waveform.shape[1] > waveform.shape[0]:
            waveform = waveform.mean(axis=0)
        else:
            waveform = waveform.mean(axis=-1)

    if sample_rate != SAMPLE_RATE:
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=SAMPLE_RATE).astype("float32")

    return waveform.astype("float32")


def _resolve_language(language: str | None) -> str | None:
    if language is None:
        return None
    value = language.strip()
    if not value:
        return None
    lowered = value.lower()
    if lowered in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[lowered]
    return value[:1].upper() + value[1:].lower()


def _torch_dtype(dtype_name: str):
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    try:
        return mapping[dtype_name]
    except KeyError as error:
        raise ValueError(f"Unsupported dtype: {dtype_name}") from error


def _resolve_attn_implementation(device: str, requested: str) -> str | None:
    if requested != "auto":
        return requested
    if not device.startswith("cuda"):
        return None
    if importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


def _device_map(device: str) -> str:
    return "cuda:0" if device.startswith("cuda") else "cpu"


def _last_aligned_second(transcript) -> float:
    items = list(getattr(transcript.time_stamps, "items", []))
    if not items:
        return 0.0
    return float(items[-1].end_time)


def _should_retry_chunk(chunk_duration: float, covered_until: float, retry_depth: int) -> bool:
    if retry_depth >= _MAX_RETRY_DEPTH or chunk_duration <= _MIN_RETRY_CHUNK_SECONDS:
        return False
    return (chunk_duration - covered_until) > _MAX_UNALIGNED_TAIL_SECONDS


def _transcribe_resolved_chunks(model, waveform, language: str | None, chunk_seconds: float, retry_depth: int = 0):
    from qwen_asr.inference.utils import split_audio_into_chunks

    chunks = split_audio_into_chunks(
        wav=waveform,
        sr=SAMPLE_RATE,
        max_chunk_sec=chunk_seconds,
    )
    audio_batch = [(chunk_waveform, SAMPLE_RATE) for chunk_waveform, _ in chunks]
    transcripts = model.transcribe(
        audio=audio_batch,
        language=language,
        return_time_stamps=True,
    )

    resolved = []
    for transcript, (chunk_waveform, offset_seconds) in zip(transcripts, chunks):
        chunk_duration = len(chunk_waveform) / SAMPLE_RATE
        covered_until = _last_aligned_second(transcript)
        if _should_retry_chunk(chunk_duration, covered_until, retry_depth):
            next_chunk_seconds = max(_MIN_RETRY_CHUNK_SECONDS, min(chunk_seconds / 2.0, chunk_duration / 2.0))
            for nested_transcript, nested_offset in _transcribe_resolved_chunks(
                model=model,
                waveform=chunk_waveform,
                language=language,
                chunk_seconds=next_chunk_seconds,
                retry_depth=retry_depth + 1,
            ):
                resolved.append((nested_transcript, offset_seconds + nested_offset))
            continue
        resolved.append((transcript, offset_seconds))

    return resolved


def _transcribe_words(waveform, config: PipelineConfig) -> tuple[str, list[Word]]:
    from qwen_asr import Qwen3ASRModel
    from qwen_asr.inference.utils import merge_languages

    language = _resolve_language(config.language)
    load_kwargs = {
        "forced_aligner": config.aligner_model,
        "forced_aligner_kwargs": {
            "device_map": _device_map(config.device),
            "dtype": _torch_dtype(config.dtype),
        },
        "device_map": _device_map(config.device),
        "dtype": _torch_dtype(config.dtype),
        "max_inference_batch_size": config.batch_size,
        "max_new_tokens": config.max_new_tokens,
    }
    attn_implementation = _resolve_attn_implementation(config.device, config.attn_implementation)
    if attn_implementation is not None:
        load_kwargs["attn_implementation"] = attn_implementation

    model = Qwen3ASRModel.from_pretrained(config.asr_model, **load_kwargs)
    transcripts = _transcribe_resolved_chunks(
        model=model,
        waveform=waveform,
        language=language,
        chunk_seconds=config.chunk_seconds,
    )

    words: list[Word] = []
    languages: list[str] = []
    for transcript, offset_seconds in transcripts:
        languages.append(transcript.language)
        items = list(getattr(transcript.time_stamps, "items", []))
        surface_tokens = restore_surface_tokens(transcript.text, [item.text for item in items])
        for surface, item in zip(surface_tokens, items):
            words.append(
                Word(
                    text=surface,
                    start=round(float(item.start_time) + offset_seconds, 3),
                    end=round(float(item.end_time) + offset_seconds, 3),
                )
            )

    return merge_languages(languages), words


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    waveform = _load_audio(config.audio_path)
    total_duration = len(waveform) / SAMPLE_RATE

    language, words = _transcribe_words(waveform, config)
    diarizer = build_diarizer(
        diarizer_name=config.diarizer,
        pyannote_model=config.pyannote_model,
        hf_token=config.hf_token,
        device=config.device,
        num_speakers=config.num_speakers,
        min_speakers=config.min_speakers,
        max_speakers=config.max_speakers,
        merge_gap_seconds=config.merge_gap_seconds,
        min_turn_seconds=config.min_turn_seconds,
        speech_padding_seconds=config.speech_padding_seconds,
    )
    turns = diarizer.diarize(config.audio_path, waveform, total_duration)

    speaker_words = assign_speakers(words, turns)
    speaker_words = smooth_speaker_islands(speaker_words)
    speaker_words = smooth_sentence_majority(speaker_words)
    utterances = group_utterances(speaker_words)

    return PipelineResult(
        config=config,
        language=language,
        diarizer_used=diarizer.name,
        turns=turns,
        words=speaker_words,
        utterances=utterances,
    )


def _format_srt_timestamp(seconds: float) -> str:
    milliseconds = int(round(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def write_outputs(result: PipelineResult) -> dict[str, Path]:
    output_dir = result.config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / result.config.output_prefix

    txt_path = base.with_suffix(".txt")
    srt_path = base.with_suffix(".srt")
    json_path = base.with_suffix(".json")

    with open(txt_path, "w", encoding="utf-8") as handle:
        previous_speaker = None
        for utterance in result.utterances:
            if utterance.speaker != previous_speaker:
                if previous_speaker is not None:
                    handle.write("\n\n")
                handle.write(f"{utterance.speaker}: ")
                previous_speaker = utterance.speaker
            handle.write(utterance.text.strip())
            handle.write(" ")

    with open(srt_path, "w", encoding="utf-8") as handle:
        for index, utterance in enumerate(result.utterances, start=1):
            handle.write(f"{index}\n")
            handle.write(
                f"{_format_srt_timestamp(utterance.start)} --> {_format_srt_timestamp(utterance.end)}\n"
            )
            handle.write(f"{utterance.speaker}: {utterance.text.strip()}\n\n")

    payload = {
        "audio_path": str(result.config.audio_path),
        "language": result.language,
        "asr_model": result.config.asr_model,
        "aligner_model": result.config.aligner_model,
        "diarizer": result.diarizer_used,
        "turns": [asdict(turn) for turn in result.turns],
        "words": [asdict(word) for word in result.words],
        "utterances": [asdict(utterance) for utterance in result.utterances],
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    return {"txt": txt_path, "srt": srt_path, "json": json_path}
