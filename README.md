# Qwen3-ASR Diarization

Минимальный standalone-пайплайн для транскрибации и diarization на базе `Qwen3-ASR`, сделанный как более аккуратная замена для `whisper-diarization`.

Что улучшено относительно старой схемы:

- ASR строится на `Qwen3-ASR` + официальном `Qwen3-ForcedAligner`, а не на Whisper + стороннем forced aligner.
- Спикер для слова назначается по реальному overlap интервала, а не по `word start`, из-за чего меньше ошибок на стыках реплик.
- Короткие ложные переключения спикера сглаживаются после diarization.
- Есть выбор backend-а для diarization: `pyannote` как приоритетный вариант и `NeMo MSDD` как fallback.
- Есть ручные ограничения `--num-speakers/--min-speakers/--max-speakers`, чтобы меньше путать собеседников.

## Рекомендуемая среда

- Python `3.12`
- RTX 4090 `24 GB`
- Для вашей карты разумный дефолт: `Qwen/Qwen3-ASR-1.7B`, `bfloat16`, `batch-size=4`

## Установка

Сначала поднимите `.venv` и поставьте PyTorch под вашу CUDA. Пример для CUDA 12.8:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

База:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Если хотите лучший diarization через pyannote:

```bash
python -m pip install -r requirements-pyannote.txt
```

Если хотите fallback через NeMo:

```bash
python -m pip install -r requirements-nemo.txt
```

## Важное про pyannote

Для `pyannote/speaker-diarization-community-1` обычно нужен Hugging Face token и принятая лицензия на модель.

```bash
export HF_TOKEN=...
```

## Использование

По умолчанию `--language auto`, то есть язык определяется автоматически. Форсировать можно один язык через `--language ru` / `--language en` / `--language German`. Список языков, которые понимает `Qwen3-ASR`: `Chinese, English, Cantonese, Arabic, German, French, Spanish, Portuguese, Indonesian, Italian, Korean, Russian, Thai, Vietnamese, Japanese, Turkish, Hindi, Malay, Dutch, Swedish, Danish, Finnish, Polish, Czech, Filipino, Persian, Greek, Romanian, Hungarian, Macedonian`.

## Команды для копипасты

Минимальный запуск с автоопределением языка:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_auto \
  --diarizer auto
```

Для RTX 4090 с упором в качество:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_17b_pyannote \
  --asr-model Qwen/Qwen3-ASR-1.7B \
  --aligner-model Qwen/Qwen3-ForcedAligner-0.6B \
  --dtype bfloat16 \
  --batch-size 4 \
  --diarizer pyannote
```

Тот же запуск, но без Hugging Face token и с fallback на NeMo:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_17b_nemo \
  --asr-model Qwen/Qwen3-ASR-1.7B \
  --aligner-model Qwen/Qwen3-ForcedAligner-0.6B \
  --dtype bfloat16 \
  --batch-size 4 \
  --diarizer nemo
```

Если знаете точное число спикеров:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_2speakers \
  --diarizer pyannote \
  --num-speakers 2
```

Если нужно только форсировать русский язык:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_ru \
  --language ru \
  --diarizer auto
```

Если знаете только диапазон по спикерам:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_speaker_bounds \
  --diarizer pyannote \
  --min-speakers 2 \
  --max-speakers 4
```

## Выходы

По умолчанию всё пишется в `./outputs`:

- `.txt` — speaker-aware transcript
- `.srt` — сабы с именем спикера
- `.json` — turns, words, utterances для отладки и дальнейшей обработки

## Замечания

- `pyannote` обычно лучше определяет спикеров, чем старый NeMo-пайплайн из `whisper-diarization`.
- Если модель начинает путать двух похожих голосом собеседников, первым делом задайте `--num-speakers`.
- Если на системе нет `flash-attn`, код сам откатится на `sdpa`.
