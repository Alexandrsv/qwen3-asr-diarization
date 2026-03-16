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

Базовый запуск:

```bash
qwen3-asr-diarize \
  --audio /path/to/audio.wav \
  --diarizer auto
```

Для 4090 с упором в качество:

```bash
qwen3-asr-diarize \
  --audio /path/to/audio.wav \
  --asr-model Qwen/Qwen3-ASR-1.7B \
  --aligner-model Qwen/Qwen3-ForcedAligner-0.6B \
  --dtype bfloat16 \
  --batch-size 4 \
  --diarizer pyannote
```

Если знаете точное число спикеров:

```bash
qwen3-asr-diarize \
  --audio /path/to/audio.wav \
  --diarizer pyannote \
  --num-speakers 2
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
