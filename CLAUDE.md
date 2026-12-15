# Video-editor

Автомонтаж коротких роликов (Reels / TikTok / YouTube) из сырых видео и промта. Речь — русская.
Контент: говорящая голова, запись экрана, промо. Музыку и перебивки НЕ добавляем — их кладут на платформе.

## Принцип
**Claude решает, `vedit` исполняет.** Не пиши ffmpeg-команды с нуля — вызывай `vedit`.
Не хватает инструмента — добавь команду в `vedit/` с тестом, а не разовый скрипт.

## Как монтировать
Команда `/edit <проект>` → скилл `.claude/skills/video-edit/SKILL.md` (порядок шагов и критерии качества).

## Где что
- `vedit/` — Python-пакет: `media` (ffprobe), `transcribe` (Whisper), `plan` (что оставить), `refine` (границы по громкости, галлюцинации Whisper), `subtitles` (ASS), `audio` (обработка голоса и громкость), `look` (свет и цвет: анализ, LUT), `render` (ffmpeg), `cli`.
- `presets/fillers_ru.yaml` — слова-паразиты: `always` режутся сами, `contextual` решает Claude.
- `presets/audio.yaml` — обработка звука (`voice` / `screen` / `raw`), цель −14 LUFS.
- `presets/look.yaml` — свет и цвет: доли автокоррекции и стили `natural` / `warm` / `cool` / `contrast` / `soft` (LUT считается из этих чисел).
- `presets/subtitles.yaml` — стили субтитров; `fonts/` — шрифты для них (только с лицензией OFL или похожей).
- `projects/<имя>/` — `inputs/` исходники, `prompt.md` задание, `work/` расшифровки и план, `output/` результат. Не коммитится.
- `docs/ROADMAP.md` — этапы и что дальше.

## Команды
- Установка: `pip install -e '.[dev]'` (нужен ffmpeg). Тесты: `python3 -m pytest -q`.
- Whisper-модели качаются с huggingface.co; `small` — по умолчанию (CPU), `medium` — точнее, в ~3 раза медленнее.

## Правила
- Видео и результаты не коммитить (`projects/*` в `.gitignore`).
- Логи ffmpeg/Whisper — в файл и `tail`; не выводить простыни в контекст.
- Расшифровку читать через `vedit text`, а не сырой JSON.
- Кадры смотреть уменьшенными (`vedit look --preview`, `scale=540:-1`): полноразмерные PNG дорого читать.
