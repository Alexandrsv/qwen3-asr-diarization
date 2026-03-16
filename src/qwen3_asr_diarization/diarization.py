from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .models import SpeakerTurn
from .postprocess import normalize_speaker_name, post_process_turns


class Diarizer(Protocol):
    name: str

    def diarize(self, audio_path: Path, waveform, total_duration: float) -> list[SpeakerTurn]:
        ...


def module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


def resolve_diarizer_name(requested: str) -> str:
    requested = requested.lower()
    if requested == "auto":
        if module_available("pyannote.audio"):
            return "pyannote"
        if module_available("nemo"):
            return "nemo"
        raise RuntimeError(
            "No diarization backend is available. Install `pyannote.audio` or `nemo_toolkit[asr]`."
        )

    if requested == "pyannote" and not module_available("pyannote.audio"):
        raise RuntimeError("`pyannote.audio` is not installed. Use requirements-pyannote.txt.")
    if requested == "nemo" and not module_available("nemo"):
        raise RuntimeError("`nemo_toolkit[asr]` is not installed. Use requirements-nemo.txt.")
    if requested not in {"pyannote", "nemo"}:
        raise RuntimeError(f"Unsupported diarizer: {requested}")

    return requested


@dataclass
class PyannoteDiarizer:
    model_name: str
    hf_token: str | None
    device: str
    num_speakers: int | None
    min_speakers: int | None
    max_speakers: int | None
    merge_gap_seconds: float
    min_turn_seconds: float
    speech_padding_seconds: float
    name: str = "pyannote"

    def __post_init__(self) -> None:
        from pyannote.audio import Pipeline
        import torch

        kwargs = {}
        if self.hf_token:
            kwargs["token"] = self.hf_token

        try:
            self.pipeline = Pipeline.from_pretrained(self.model_name, **kwargs)
        except TypeError:
            legacy_kwargs = {}
            if self.hf_token:
                legacy_kwargs["use_auth_token"] = self.hf_token
            self.pipeline = Pipeline.from_pretrained(self.model_name, **legacy_kwargs)

        if hasattr(self.pipeline, "to"):
            self.pipeline.to(torch.device(self.device))

    def diarize(self, audio_path: Path, waveform, total_duration: float) -> list[SpeakerTurn]:
        kwargs = {}
        if self.num_speakers is not None:
            kwargs["num_speakers"] = self.num_speakers
        else:
            if self.min_speakers is not None:
                kwargs["min_speakers"] = self.min_speakers
            if self.max_speakers is not None:
                kwargs["max_speakers"] = self.max_speakers

        result = self.pipeline(str(audio_path), **kwargs)
        annotation = getattr(result, "exclusive_speaker_diarization", None)
        if annotation is None and isinstance(result, dict):
            annotation = result.get("exclusive_speaker_diarization") or result.get("diarization")
        if annotation is None:
            annotation = result

        turns = [
            SpeakerTurn(
                start=float(segment.start),
                end=float(segment.end),
                speaker=normalize_speaker_name(label),
                source=self.name,
            )
            for segment, _, label in annotation.itertracks(yield_label=True)
        ]

        return post_process_turns(
            turns=turns,
            total_duration=total_duration,
            merge_gap_seconds=self.merge_gap_seconds,
            min_turn_seconds=self.min_turn_seconds,
            speech_padding_seconds=self.speech_padding_seconds,
        )


@dataclass
class NemoMSDDDiarizer:
    device: str
    num_speakers: int | None
    max_speakers: int | None
    merge_gap_seconds: float
    min_turn_seconds: float
    speech_padding_seconds: float
    batch_size: int = 24
    name: str = "nemo"

    def diarize(self, audio_path: Path, waveform, total_duration: float) -> list[SpeakerTurn]:
        import torch
        import torchaudio
        from nemo.collections.asr.models.msdd_models import NeuralDiarizer
        from nemo.collections.asr.parts.utils.speaker_utils import rttm_to_labels
        from omegaconf import OmegaConf

        with tempfile.TemporaryDirectory(prefix="qwen3_asr_diar_") as temp_dir:
            wav_path = os.path.join(temp_dir, "mono_file.wav")
            manifest_path = os.path.join(temp_dir, "manifest.json")

            tensor = torch.from_numpy(waveform).unsqueeze(0)
            torchaudio.save(wav_path, tensor, 16_000, channels_first=True)

            meta = {
                "audio_filepath": wav_path,
                "offset": 0,
                "duration": None,
                "label": "infer",
                "text": "-",
                "num_speakers": self.num_speakers,
                "rttm_filepath": None,
                "uem_filepath": None,
            }
            with open(manifest_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(meta) + "\n")

            config = OmegaConf.create(
                {
                    "name": "ClusterDiarizer",
                    "num_workers": 0,
                    "sample_rate": 16000,
                    "batch_size": 64,
                    "device": self.device,
                    "verbose": False,
                    "diarizer": {
                        "manifest_filepath": manifest_path,
                        "out_dir": temp_dir,
                        "oracle_vad": False,
                        "collar": 0.25,
                        "ignore_overlap": True,
                        "speaker_embeddings": {
                            "model_path": "titanet_large",
                            "parameters": {
                                "window_length_in_sec": [1.5, 1.25, 1.0, 0.75, 0.5],
                                "shift_length_in_sec": [0.75, 0.625, 0.5, 0.375, 0.25],
                                "multiscale_weights": [1, 1, 1, 1, 1],
                                "save_embeddings": True,
                            },
                        },
                        "clustering": {
                            "parameters": {
                                "oracle_num_speakers": self.num_speakers is not None,
                                "max_num_speakers": self.max_speakers or 8,
                                "enhanced_count_thres": 80,
                                "max_rp_threshold": 0.25,
                                "sparse_search_volume": 30,
                                "maj_vote_spk_count": False,
                                "chunk_cluster_count": 50,
                                "embeddings_per_chunk": 10_000,
                            }
                        },
                        "vad": {
                            "model_path": "vad_multilingual_marblenet",
                            "parameters": {
                                "window_length_in_sec": 0.15,
                                "shift_length_in_sec": 0.01,
                                "smoothing": "median",
                                "overlap": 0.5,
                                "onset": 0.8,
                                "offset": 0.6,
                                "pad_onset": 0.1,
                                "pad_offset": -0.05,
                                "min_duration_on": 0,
                                "min_duration_off": 0.2,
                                "filter_speech_first": True,
                            },
                        },
                        "msdd_model": {
                            "model_path": "diar_msdd_telephonic",
                            "parameters": {
                                "use_speaker_model_from_ckpt": True,
                                "infer_batch_size": 25,
                                "sigmoid_threshold": [0.7],
                                "seq_eval_mode": False,
                                "split_infer": True,
                                "diar_window_length": 50,
                                "overlap_infer_spk_limit": 5,
                            },
                        },
                    }
                }
            )

            model = NeuralDiarizer(cfg=config).to(self.device)
            model._initialize_configs(
                manifest_path=manifest_path,
                max_speakers=self.max_speakers or 8,
                num_speakers=self.num_speakers,
                tmpdir=temp_dir,
                batch_size=self.batch_size,
                num_workers=0,
                verbose=False,
            )
            model.clustering_embedding.clus_diar_model._diarizer_params.out_dir = temp_dir
            model.clustering_embedding.clus_diar_model._diarizer_params.manifest_filepath = manifest_path
            model.msdd_model.cfg.test_ds.manifest_filepath = manifest_path
            model.diarize()

            labels = rttm_to_labels(os.path.join(temp_dir, "pred_rttms", "mono_file.rttm"))
            turns: list[SpeakerTurn] = []
            for entry in labels:
                start, end, speaker = entry.split()
                turns.append(
                    SpeakerTurn(
                        start=float(start),
                        end=float(end),
                        speaker=normalize_speaker_name(speaker),
                        source=self.name,
                    )
                )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return post_process_turns(
            turns=turns,
            total_duration=total_duration,
            merge_gap_seconds=self.merge_gap_seconds,
            min_turn_seconds=self.min_turn_seconds,
            speech_padding_seconds=self.speech_padding_seconds,
        )


def build_diarizer(
    diarizer_name: str,
    pyannote_model: str,
    hf_token: str | None,
    device: str,
    num_speakers: int | None,
    min_speakers: int | None,
    max_speakers: int | None,
    merge_gap_seconds: float,
    min_turn_seconds: float,
    speech_padding_seconds: float,
) -> Diarizer:
    resolved = resolve_diarizer_name(diarizer_name)
    if resolved == "pyannote":
        return PyannoteDiarizer(
            model_name=pyannote_model,
            hf_token=hf_token,
            device=device,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            merge_gap_seconds=merge_gap_seconds,
            min_turn_seconds=min_turn_seconds,
            speech_padding_seconds=speech_padding_seconds,
        )

    return NemoMSDDDiarizer(
        device=device,
        num_speakers=num_speakers,
        max_speakers=max_speakers,
        merge_gap_seconds=merge_gap_seconds,
        min_turn_seconds=min_turn_seconds,
        speech_padding_seconds=speech_padding_seconds,
    )
