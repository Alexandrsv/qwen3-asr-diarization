from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from typing import Iterable, Sequence

from .models import SpeakerTurn, Utterance, Word

_NO_SPACE_BEFORE = set(",.!?;:%)]}>»”")
_NO_SPACE_AFTER = set("([{<«“")


def normalize_speaker_name(raw: object) -> str:
    value = str(raw).strip()
    if not value:
        return "Speaker 00"
    if value.lower().startswith("speaker "):
        return value

    match = re.search(r"(\d+)$", value)
    if match:
        return f"Speaker {int(match.group(1)):02d}"

    cleaned = value.replace("_", " ").strip().title()
    return cleaned or "Speaker 00"


def keep_token_char(char: str) -> bool:
    if char == "'":
        return True
    category = unicodedata.category(char)
    return category.startswith("L") or category.startswith("N")


def clean_token(token: str) -> str:
    return "".join(char for char in token if keep_token_char(char))


def restore_surface_tokens(transcript_text: str, aligned_tokens: Sequence[str]) -> list[str]:
    surface_tokens = transcript_text.split()
    if not surface_tokens:
        return list(aligned_tokens)

    aligned = list(aligned_tokens)
    restored: list[str] = []
    cursor = 0

    for token in aligned:
        normalized = clean_token(token).casefold()
        match_index = None
        limit = min(len(surface_tokens), cursor + 6)

        for idx in range(cursor, limit):
            candidate = surface_tokens[idx]
            if clean_token(candidate).casefold() == normalized:
                match_index = idx
                break

        if match_index is not None:
            restored.append(surface_tokens[match_index])
            cursor = match_index + 1
            continue

        if cursor < len(surface_tokens):
            restored.append(surface_tokens[cursor])
            cursor += 1
        else:
            restored.append(token)

    return restored


def post_process_turns(
    turns: Sequence[SpeakerTurn],
    total_duration: float,
    merge_gap_seconds: float,
    min_turn_seconds: float,
    speech_padding_seconds: float,
) -> list[SpeakerTurn]:
    prepared = sorted(
        (
            SpeakerTurn(
                start=max(0.0, min(float(turn.start), total_duration)),
                end=max(0.0, min(float(turn.end), total_duration)),
                speaker=normalize_speaker_name(turn.speaker),
                source=turn.source,
            )
            for turn in turns
            if turn.end > turn.start
        ),
        key=lambda item: (item.start, item.end),
    )

    if not prepared:
        return []

    merged: list[SpeakerTurn] = [prepared[0]]
    for turn in prepared[1:]:
        previous = merged[-1]
        same_speaker = turn.speaker == previous.speaker
        small_gap = turn.start - previous.end <= merge_gap_seconds
        if same_speaker and small_gap:
            merged[-1] = SpeakerTurn(
                start=previous.start,
                end=max(previous.end, turn.end),
                speaker=previous.speaker,
                source=previous.source or turn.source,
            )
            continue
        merged.append(turn)

    collapsed: list[SpeakerTurn] = []
    index = 0
    while index < len(merged):
        current = merged[index]
        if (
            0 < index < len(merged) - 1
            and current.duration <= min_turn_seconds
            and merged[index - 1].speaker == merged[index + 1].speaker
        ):
            previous = collapsed[-1]
            following = merged[index + 1]
            collapsed[-1] = SpeakerTurn(
                start=previous.start,
                end=following.end,
                speaker=previous.speaker,
                source=previous.source,
            )
            index += 2
            continue
        collapsed.append(current)
        index += 1

    padded: list[SpeakerTurn] = []
    for idx, turn in enumerate(collapsed):
        previous_end = padded[-1].end if padded else 0.0
        next_start = collapsed[idx + 1].start if idx + 1 < len(collapsed) else total_duration
        start = max(previous_end, turn.start - speech_padding_seconds)
        end = min(next_start, turn.end + speech_padding_seconds)
        if end <= start:
            continue
        padded.append(
            SpeakerTurn(start=round(start, 3), end=round(end, 3), speaker=turn.speaker, source=turn.source)
        )

    return padded


def assign_speakers(words: Sequence[Word], turns: Sequence[SpeakerTurn]) -> list[Word]:
    if not words:
        return []

    if not turns:
        return [replace(word, speaker="Speaker 00", speaker_confidence=0.0) for word in words]

    assigned: list[Word] = []
    turn_index = 0

    for word in words:
        while turn_index + 1 < len(turns) and turns[turn_index].end <= word.start:
            turn_index += 1

        overlaps: dict[str, float] = {}
        probe = max(0, turn_index - 1)
        while probe < len(turns) and turns[probe].start < word.end:
            turn = turns[probe]
            overlap = max(0.0, min(word.end, turn.end) - max(word.start, turn.start))
            if overlap > 0:
                overlaps[turn.speaker] = overlaps.get(turn.speaker, 0.0) + overlap
            probe += 1

        if overlaps:
            speaker, overlap = max(overlaps.items(), key=lambda item: item[1])
            confidence = overlap / max(word.duration, 1e-3)
        else:
            center = (word.start + word.end) / 2.0
            nearest = min(
                turns,
                key=lambda turn: 0.0
                if turn.start <= center <= turn.end
                else min(abs(center - turn.start), abs(center - turn.end)),
            )
            speaker = nearest.speaker
            confidence = 0.0

        assigned.append(
            replace(
                word,
                speaker=speaker,
                speaker_confidence=round(min(max(confidence, 0.0), 1.0), 3),
            )
        )

    return assigned


def _runs(words: Sequence[Word]) -> list[tuple[int, int]]:
    if not words:
        return []
    ranges = []
    start = 0
    for idx in range(1, len(words)):
        if words[idx].speaker != words[idx - 1].speaker:
            ranges.append((start, idx - 1))
            start = idx
    ranges.append((start, len(words) - 1))
    return ranges


def smooth_speaker_islands(
    words: Sequence[Word],
    max_island_words: int = 3,
    max_island_seconds: float = 1.2,
    max_gap_seconds: float = 1.0,
) -> list[Word]:
    smoothed = list(words)
    if len(smoothed) < 3:
        return smoothed

    changed = True
    while changed:
        changed = False
        runs = _runs(smoothed)
        for run_index, (start, end) in enumerate(runs):
            if run_index == 0 or run_index == len(runs) - 1:
                continue
            prev_start, prev_end = runs[run_index - 1]
            next_start, next_end = runs[run_index + 1]
            speaker = smoothed[start].speaker
            prev_speaker = smoothed[prev_start].speaker
            next_speaker = smoothed[next_start].speaker
            if speaker == prev_speaker or prev_speaker != next_speaker:
                continue

            duration = smoothed[end].end - smoothed[start].start
            avg_confidence = sum(word.speaker_confidence for word in smoothed[start : end + 1]) / (end - start + 1)
            left_gap = smoothed[start].start - smoothed[prev_end].end
            right_gap = smoothed[next_start].start - smoothed[end].end
            if (
                end - start + 1 <= max_island_words
                and duration <= max_island_seconds
                and avg_confidence <= 0.75
                and left_gap <= max_gap_seconds
                and right_gap <= max_gap_seconds
            ):
                for idx in range(start, end + 1):
                    smoothed[idx] = replace(smoothed[idx], speaker=prev_speaker, speaker_confidence=avg_confidence)
                changed = True
                break

    return smoothed


def smooth_sentence_majority(words: Sequence[Word], majority_ratio: float = 0.7, max_outlier_words: int = 2) -> list[Word]:
    if not words:
        return []

    smoothed = list(words)
    sentence_start = 0

    for idx, word in enumerate(words):
        is_boundary = word.text.endswith((".", "!", "?", "…"))
        if not is_boundary and idx + 1 < len(words):
            gap = words[idx + 1].start - word.end
            is_boundary = gap > 0.9
        if not is_boundary and idx + 1 < len(words):
            continue

        sentence = smoothed[sentence_start : idx + 1]
        counts: dict[str, int] = {}
        for token in sentence:
            speaker = token.speaker or "Speaker 00"
            counts[speaker] = counts.get(speaker, 0) + 1

        dominant_speaker, dominant_count = max(counts.items(), key=lambda item: item[1])
        if dominant_count / len(sentence) >= majority_ratio and len(sentence) - dominant_count <= max_outlier_words:
            for sentence_idx in range(sentence_start, idx + 1):
                smoothed[sentence_idx] = replace(smoothed[sentence_idx], speaker=dominant_speaker)

        sentence_start = idx + 1

    return smoothed


def _is_cjk_character(char: str) -> bool:
    if not char:
        return False
    code = ord(char)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def join_tokens(tokens: Iterable[str]) -> str:
    parts: list[str] = []
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if not parts:
            parts.append(token)
            continue

        previous = parts[-1]
        glue = (
            token[0] in _NO_SPACE_BEFORE
            or previous[-1] in _NO_SPACE_AFTER
            or _is_cjk_character(previous[-1])
            or _is_cjk_character(token[0])
        )
        parts.append(token if glue else f" {token}")

    return "".join(parts).strip()


def group_utterances(words: Sequence[Word], max_gap_seconds: float = 0.9, max_words: int = 40) -> list[Utterance]:
    if not words:
        return []

    utterances: list[Utterance] = []
    current_words = [words[0]]

    for word in words[1:]:
        previous = current_words[-1]
        speaker_changed = word.speaker != previous.speaker
        large_gap = word.start - previous.end > max_gap_seconds
        long_line = len(current_words) >= max_words and previous.text.endswith((".", "!", "?", "…"))

        if speaker_changed or large_gap or long_line:
            utterances.append(
                Utterance(
                    speaker=current_words[0].speaker or "Speaker 00",
                    start=round(current_words[0].start, 3),
                    end=round(current_words[-1].end, 3),
                    text=join_tokens(token.text for token in current_words),
                )
            )
            current_words = [word]
            continue

        current_words.append(word)

    utterances.append(
        Utterance(
            speaker=current_words[0].speaker or "Speaker 00",
            start=round(current_words[0].start, 3),
            end=round(current_words[-1].end, 3),
            text=join_tokens(token.text for token in current_words),
        )
    )
    return utterances
