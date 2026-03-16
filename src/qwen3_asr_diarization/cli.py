from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .models import DEFAULT_ALIGNER_MODEL, DEFAULT_ASR_MODEL, DEFAULT_PYANNOTE_MODEL, PipelineConfig
from .pipeline import run_pipeline, write_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen3-asr-diarize",
        description="Qwen3-ASR transcription with diarization and speaker-aware outputs.",
    )
    parser.add_argument("-a", "--audio", required=True, help="Path to audio/video file.")
    parser.add_argument("-o", "--output-dir", default="outputs", help="Directory for .txt/.srt/.json outputs.")
    parser.add_argument("--output-prefix", default=None, help="Output file prefix. Defaults to input stem.")

    parser.add_argument("--asr-model", default=DEFAULT_ASR_MODEL, help="Qwen3-ASR checkpoint.")
    parser.add_argument("--aligner-model", default=DEFAULT_ALIGNER_MODEL, help="Qwen forced aligner checkpoint.")
    parser.add_argument("--diarizer", default="auto", choices=["auto", "pyannote", "nemo"], help="Diarization backend.")
    parser.add_argument("--pyannote-model", default=DEFAULT_PYANNOTE_MODEL, help="Pyannote checkpoint.")
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN"))

    parser.add_argument("--language", default="auto", help="Language name or ISO alias, e.g. auto, ru, en.")
    parser.add_argument("--device", default="cuda", help="Torch device, e.g. cuda or cpu.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Model dtype for Qwen and the forced aligner.",
    )
    parser.add_argument(
        "--attn-implementation",
        default="auto",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
        help="Attention backend for transformers loading.",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Chunk batch size for Qwen inference.")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Maximum generated tokens per chunk. Use a high limit for long-form audio.",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=60.0,
        help="ASR chunk size before alignment. Smaller chunks usually improve accuracy on long-form audio.",
    )

    parser.add_argument("--num-speakers", type=int, default=None, help="Exact speaker count, if known.")
    parser.add_argument("--min-speakers", type=int, default=None, help="Lower bound for diarization.")
    parser.add_argument("--max-speakers", type=int, default=None, help="Upper bound for diarization.")
    parser.add_argument("--merge-gap-ms", type=int, default=250, help="Merge same-speaker gaps shorter than this.")
    parser.add_argument("--min-turn-ms", type=int, default=500, help="Collapse tiny speaker islands under this.")
    parser.add_argument("--speech-padding-ms", type=int, default=120, help="Pad diarization turns on both sides.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    audio_path = Path(args.audio).expanduser().resolve()
    if not audio_path.exists():
        parser.error(f"Audio file not found: {audio_path}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_prefix = args.output_prefix or audio_path.stem

    config = PipelineConfig(
        audio_path=audio_path,
        output_dir=output_dir,
        output_prefix=output_prefix,
        asr_model=args.asr_model,
        aligner_model=args.aligner_model,
        diarizer=args.diarizer,
        pyannote_model=args.pyannote_model,
        hf_token=args.hf_token,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        chunk_seconds=args.chunk_seconds,
        language=None if args.language == "auto" else args.language,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        merge_gap_seconds=args.merge_gap_ms / 1000.0,
        min_turn_seconds=args.min_turn_ms / 1000.0,
        speech_padding_seconds=args.speech_padding_ms / 1000.0,
    )

    try:
        result = run_pipeline(config)
        paths = write_outputs(result)
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"language: {result.language or 'unknown'}")
    print(f"diarizer: {result.diarizer_used}")
    print(f"utterances: {len(result.utterances)}")
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
