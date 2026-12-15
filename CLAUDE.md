# Video-editor

Автомонтаж коротких роликов (Reels / TikTok / YouTube) из сырых видео и промта. Речь — русская.
Контент: говорящая голова, запись экрана, промо. Музыку и перебивки НЕ добавляем — их кладут на платформе.

## Принцип
**Claude решает, `vedit` исполняет.** Не пиши ffmpeg-команды с нуля — вызывай `vedit`.
Не хватает инструмента — добавь команду в `vedit/` с тестом, а не разовый скрипт.

## Как монтировать
Команда `/edit <проект>` → скилл `.claude/skills/video-edit/SKILL.md` (порядок шагов и критерии качества).

## Где что
- `vedit/` — Python-пакет: `media` (ffprobe), `transcribe` (Whisper), `plan` (что оставить), `refine` (границы по громкости, галлюцинации Whisper), `subtitles` (ASS), `audio` (обработка голоса и громкость), `look` (свет и цвет: анализ, LUT), `faces` (лица, MediaPipe), `track` (траектории окна: сглаживание, мёртвая зона, зумы, область изменений экрана), `compose` (раскладки, кадрирование, сборка куска через Python), `preview` (`frame --preview`, `sheet`), `render` (куски → звук → склейка), `platforms` (пресеты платформ, зоны), `export` (версии под несколько платформ), `cli`.
- `presets/fillers_ru.yaml` — слова-паразиты: `always` режутся сами, `contextual` решает Claude.
- `presets/audio.yaml` — обработка звука (`voice` / `screen` / `raw`), цель −14 LUFS.
- `presets/format.yaml` — кадрирование (мёртвая зона, скорость, правило третей), раскладки `pip` / `pip-full` / `split` / `screen` (панели, полосы субтитров), стили зумов `punch` / `soft` / `snap`.
- `presets/look.yaml` — свет и цвет: доли автокоррекции и стили `natural` / `warm` / `cool` / `contrast` / `soft` (LUT считается из этих чисел).
- `presets/platforms.yaml` — платформы: размер, лимит и «сладкая зона» длительности, безопасные зоны, громкость, кодек, обложка; у чисел — источник и пометка [офиц.] / [пересказ] / [нет].
- `presets/subtitles.yaml` — стили субтитров; `fonts/` — шрифты для них (только с лицензией OFL или похожей).
- `projects/<имя>/` — `inputs/` исходники, `prompt.md` задание, `work/` расшифровки и план, `output/` результат. Не коммитится.
- `docs/ROADMAP.md` — этапы и что дальше.

## Команды
- Установка: `pip install -e '.[dev]'` (нужен ffmpeg). Тесты: `python3 -m pytest -q`.
- Whisper-модели качаются с huggingface.co (файлы — с CDN `us.aws.cdn.hf.co`; у облака общий IP, HF может
  ограничить частоту запросов — повторить позже). `transcribe` сам берёт `medium` для шумной записи, иначе `small`.
- Модель лиц (BlazeFace full range, 1 МБ) качается с storage.googleapis.com в `~/.cache/vedit` при первом
  `vedit frame` / `render --reframe auto`. MediaPipe в Linux без графики требует `libegl1` (`apt-get install -y libegl1 libgles2`).
- Кэш анализа (лица, изменения экрана) — `~/.cache/vedit/faces`, `~/.cache/vedit/activity`; ключ — путь, размер и время изменения файла.

## Правила
- `/edit` спрашивает владельца дважды (анкета, длительность) и ждёт ответа; без владельца — рекомендованное и «не подтверждено владельцем» в `decisions.md` и отчёте.
- Несколько платформ — `vedit export`, а не несколько `render`: общий анализ, звук и куски считаются один раз.
- Видео и результаты не коммитить (`projects/*` в `.gitignore`).
- Логи ffmpeg/Whisper — в файл и `tail`; не выводить простыни в контекст.
- Расшифровку читать через `vedit text`, а не сырой JSON.
- Кадры смотреть уменьшенными (`vedit look --preview`, `vedit frame --preview`, `scale=540:-1`): полноразмерные PNG дорого читать.
- Кадрирование, раскладки и зумы — только через `vedit render` (`--reframe`, `--layout`, `--zoom`); новое поведение — в `presets/format.yaml` и `vedit/compose.py`, не в разовых ffmpeg-командах.
