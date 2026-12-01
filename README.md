<div align="center">

# ЮрТэг

**AI-помощник для работы с архивами договоров**

Десктопное приложение для автоматической обработки юридических документов. Выберите папку с PDF и DOCX, чтобы создать реестр с метаданными.

[Скачать DMG](https://github.com/DKistenev/yurteg/releases) | [Модель на HuggingFace](https://huggingface.co/SuperPuperD/yurteg-1.5b-v3-gguf)

</div>

---

## Что делает

ЮрТэг извлекает метаданные из договоров с помощью локальной модели.

- **Тип документа** — из справочника 30+ типов (договор поставки, аренды, подряда...)
- **Контрагент, стороны** — с нормализацией ИП/ООО
- **Даты** — подписания, начала, окончания
- **Суммы и условия оплаты** — с определением периодичности и направления платежа
- **Особые условия** — штрафы, неустойки, гарантии

## Ключевые фичи

**Реестр договоров** — таблица с фильтрами, поиском, группировкой. Клик по строке открывает карточку документа с превью.

**Проверка по шаблону** — загрузите эталонный договор, система покажет все отклонения (redline). Скачивание DOCX с track changes для Word.

**Версии документов** — автоматическое связывание версий через embeddings. Сравнение с подсветкой изменений.

**Офлайн с первого запуска** — DMG включает Qwen, MiniLM и библиотеки llama.cpp. Приложение хранит реестр на устройстве и запускает модели на этом же компьютере.

## Стек

| Компонент | Технология |
|-----------|-----------|
| UI | NiceGUI + pywebview (native macOS) |
| AI-модель | QWEN 2.5 1.5B ORPO v3 via llama-server (llama.cpp) |
| Квантизация | GGUF Q4_K_M, 940 МБ |
| Embeddings | paraphrase-multilingual-MiniLM-L12-v2 (sentence-transformers) |
| БД | SQLite (per workspace) |
| Билд | PyInstaller → DMG (macOS ARM64) |
| CI/CD | GitHub Actions (проверочная сборка в `improvements`, релиз по тегу `v*`) |

## Архитектура

```
Документ (PDF/DOCX)
    │
    ├── Scanner (извлечение текста)
    ├── AI Extractor (QWEN 1.5B + GBNF grammar → JSON)
    ├── Post-processor (fuzzy-match типов, нормализация, anti-hallucination)
    ├── Validator (confidence через logprobs)
    └── Database (SQLite + embeddings cache)
```

## Системные требования

Офлайн-сборка для Apple Silicon требует macOS 14 или новее. Модели занимают около 1,5 ГБ дискового пространства. Учитывайте также размер DMG, приложения и архива документов.

## Запуск из исходников

```bash
# Клонировать
git clone https://github.com/DKistenev/yurteg.git
cd yurteg

# Окружение
conda create -n yurteg python=3.12 -y
conda activate yurteg
pip install -r requirements.txt

# Подготовить офлайн-файлы для разработки, используя интернет
python scripts/prepare_offline_assets.py

# Запустить приложение локально
PYTHONPATH="." python app/main.py
```

Команда подготовки сохраняет версии с проверенными SHA-256 в `build/offline_assets`. Приложение читает модели из этого каталога, из установленной сборки или из `~/.yurteg/offline_assets`.

## Сборка DMG

```bash
python -m pip install pyinstaller==6.19.0
python scripts/prepare_offline_assets.py
python -m PyInstaller yurteg.spec --noconfirm
dist/YurTag.app/Contents/MacOS/YurTag --verify-offline-install
```

GitHub Actions запускает тесты и проверяет импорт из установленного DMG при обновлении `improvements` и по тегам `v*`. Тег запускает публикацию только после успешной проверки образа. [Workflow выпуска](.github/workflows/build-dmg.yml)

## Замер импорта

```bash
python -m pip install reportlab
python -m scripts.generate_benchmark_corpus /tmp/yurteg-holdout --count 500
python -m scripts.benchmark_import /tmp/yurteg-holdout/documents \
  --golden /tmp/yurteg-holdout/golden.jsonl --limit 100 --workers 5 --slots 1 --progress
```

Для прогона всей пачки задайте `--limit 500`. Замер запускает подготовленные офлайн-модели, создаёт временный реестр и выводит JSON со временем запуска, первой карточки, импорта и повтора. При наличии разметки отчёт разделяет неверные значения, пропуски и значения в полях, которые должны быть пустыми.

Для экспериментов на одной и той же выборке доступны `--profile compact` для короткого промпта, `--profile rules` для явных условий знакомого шаблона и `--model-file /path/to/model.gguf` для другой локальной модели. Формат собственной JSONL-разметки описан в `--help`.

## Модель

Fine-tuned QWEN 2.5 1.5B через ORPO (Odds Ratio Preference Optimization):
- **Датасет:** 1086 примеров, ручная разметка
- **Оценка:** метрики импорта и извлечения можно собрать командой `python -m scripts.benchmark_import` на отдельно размеченных договорах
- **GBNF grammar** ограничивает структуру JSON-ответа модели
- **Post-processing:** fuzzy-match типов, anti-hallucination проверка сумм

Модель: [SuperPuperD/yurteg-1.5b-v3-gguf](https://huggingface.co/SuperPuperD/yurteg-1.5b-v3-gguf)

## Лицензия

MIT
