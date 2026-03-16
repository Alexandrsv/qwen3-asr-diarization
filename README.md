# Qwen3-ASR Diarization

Минимальный standalone-пайплайн для транскрибации и diarization на базе `Qwen3-ASR`.

Проект делает:

- `ASR` на `Qwen3-ASR`
- word-level timestamps через официальный `Qwen3-ForcedAligner`
- diarization через `pyannote` или `NeMo`
- speaker-aware выходы в `.txt`, `.srt`, `.json`

Что здесь улучшено относительно типичного `whisper-diarization`-стека:

- спикер назначается по реальному overlap слова с diarization turn, а не по одному `word start`
- короткие ложные переключения спикера сглаживаются post-processing'ом
- длинные чанки ASR не должны молча обрезаться: пайплайн автоматически пере-бивает chunk, если forced alignment заканчивается слишком рано

## Текущие дефолты

Дефолты подобраны под long-form audio и `RTX 4090 24 GB`:

- ASR: `Qwen/Qwen3-ASR-1.7B`
- aligner: `Qwen/Qwen3-ForcedAligner-0.6B`
- dtype: `bfloat16`
- batch size: `4`
- max new tokens: `4096`
- ASR chunk size: `60s`
- language: `auto`

Для плотной русской речи, интервью и подкастов на практике часто лучше `--chunk-seconds 30`.

## Установка

Сначала поднимите `.venv` и поставьте PyTorch под вашу CUDA. Пример для CUDA 12.8:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Базовая установка:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Если нужен diarization через `pyannote`:

```bash
python -m pip install -r requirements-pyannote.txt
```

Если нужен diarization через `NeMo`:

```bash
python -m pip install -r requirements-nemo.txt
```

## Важное про pyannote

Для `pyannote/speaker-diarization-community-1` обычно нужен Hugging Face token и принятая лицензия на модель.

```bash
export HF_TOKEN=...
```

## Поддержка языков

По умолчанию `--language auto`, то есть язык определяется автоматически.

Форсировать можно один язык:

- `--language ru`
- `--language en`
- `--language German`

Список языков, которые понимает `Qwen3-ASR`:
`Chinese, English, Cantonese, Arabic, German, French, Spanish, Portuguese, Indonesian, Italian, Korean, Russian, Thai, Vietnamese, Japanese, Turkish, Hindi, Malay, Dutch, Swedish, Danish, Finnish, Polish, Czech, Filipino, Persian, Greek, Romanian, Hungarian, Macedonian`

## Команды для копипасты

Минимальный запуск с автоопределением языка:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_auto \
  --diarizer auto
```

Рекомендованный запуск для `RTX 4090`:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_17b \
  --asr-model Qwen/Qwen3-ASR-1.7B \
  --aligner-model Qwen/Qwen3-ForcedAligner-0.6B \
  --dtype bfloat16 \
  --batch-size 4 \
  --chunk-seconds 60 \
  --diarizer auto
```

Для русских интервью и плотной речи:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_ru_dense \
  --language ru \
  --chunk-seconds 30 \
  --diarizer auto
```

С `pyannote` и точным числом спикеров:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_pyannote_2spk \
  --diarizer pyannote \
  --num-speakers 2
```

С `NeMo`, если нет `HF_TOKEN`:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_nemo \
  --diarizer nemo
```

Если знаете только диапазон по числу спикеров:

```bash
source .venv/bin/activate
qwen3-asr-diarize \
  --audio "/path/to/audio-or-video.mp4" \
  --output-dir outputs/run_bounds \
  --diarizer pyannote \
  --min-speakers 2 \
  --max-speakers 4
```

## Выходы

По умолчанию всё пишется в `./outputs`:

- `.txt` — speaker-aware transcript
- `.srt` — сабы с именем спикера
- `.json` — turns, words, utterances для отладки и дальнейшей обработки

## Практические замечания

- `pyannote` обычно лучше определяет спикеров, чем `NeMo`, но требует `HF_TOKEN`
- если собеседники похожи по голосу, первым делом задайте `--num-speakers`
- если на системе нет `flash-attn`, код автоматически откатится на `sdpa`
- если вас интересует только максимальное качество текста, а diarization вторична, имеет смысл дополнительно поэкспериментировать с `--chunk-seconds 30`

## Ограничения

- на некоторых файлах `Whisper` всё ещё может давать чуть более чистый raw transcript, чем `Qwen3-ASR-1.7B`
- этот проект делает ставку на связку `ASR + forced alignment + diarization` и на предсказуемое покрытие длинного аудио без молчаливых потерь текста

## Разработка

Быстрая проверка:

```bash
env PYTHONPATH=src python3.12 -m unittest discover -s tests
python3.12 -m compileall src
env PYTHONPATH=src python3.12 -m qwen3_asr_diarization.cli --help
```
