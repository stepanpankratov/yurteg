"""Generate and validate a synthetic holdout for local import benchmarks."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator
from unicodedata import normalize
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from docx import Document

from modules.extractor import extract_text
from modules.models import FileInfo


@dataclass(frozen=True)
class Template:
    family: str
    contract_type: str
    own_role: str
    other_role: str
    subject: str
    clause: str
    has_total: bool = True
    has_end: bool = True


TEMPLATES = (
    Template("services", "Договор оказания услуг", "Заказчик", "Исполнитель",
             "обследование освещения склада и подготовка отчёта о потреблении энергии",
             "Промежуточные расчёты передаются в виде таблицы. Итоговый отчёт проверяют пять рабочих дней."),
    Template("lease", "Договор аренды", "Арендатор", "Арендодатель",
             "аренда модуля для хранения выставочных стендов в корпусе Б",
             "Доступ к модулю оформляется отдельным списком. Помещение возвращается по акту."),
    Template("supply", "Договор поставки", "Покупатель", "Поставщик",
             "поставка комплектов магнитных держателей для инвентаризации архивных коробок",
             "Местом приёмки служит пункт выдачи северного склада. Неполные комплекты заменяет поставщик."),
    Template("contracting", "Договор подряда", "Заказчик", "Подрядчик",
             "монтаж звукопоглощающих панелей в учебном зале технического центра",
             "После испытаний подписывается акт. Недостатки монтажа устраняются за счёт подрядчика."),
    Template("nda", "Соглашение о конфиденциальности", "Раскрывающая сторона", "Получающая сторона",
             "защита схем и расчётов, полученных при обсуждении модульной акустической перегородки",
             "Получатель ограничивает доступ к схемам участниками переговоров и ведёт журнал выдачи копий.",
             has_total=False),
    Template("loan", "Договор займа", "Заёмщик", "Заимодавец",
             "передача беспроцентного денежного займа для закупки упаковочного инструмента",
             "Досрочный возврат допускается. Об исполнении обязательства стороны сообщают письменно."),
    Template("licensing", "Лицензионный договор", "Лицензиат", "Лицензиар",
             "предоставление простой лицензии на библиотеку пиктограмм для внутреннего каталога",
             "Исходные файлы доступны только указанным сотрудникам. Передача прав третьим лицам исключена."),
    Template("storage", "Договор хранения", "Поклажедатель", "Хранитель",
             "ответственное хранение демонстрационных датчиков с пломбами отправителя",
             "Опись составляют при перекладке в ячейку. Выдача оформляется распиской уполномоченного склада."),
    Template("transport", "Договор перевозки", "Отправитель", "Перевозчик",
             "перевозка учебных макетов между сборочным участком и залом проверки",
             "Перевозчик уведомляет об остановке автомобиля и передаёт получателю путевой лист."),
    Template("framework", "Рамочный договор", "Заказчик", "Партнёр",
             "рамочное взаимодействие по доработке терминального интерфейса для маркировки полок",
             "Виды работ, цены и сроки согласуются для каждой заявки отдельно. Договор заключён без указания срока.",
             has_total=False, has_end=False),
)

_MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)
_FIRST_NAMES = ("Мелория", "Таврион", "Элмера", "Сурвис", "Кеванта", "Лантика", "Нивора", "Ремтон", "Палвис", "Дорвела")
_LAST_NAMES = (
    "Архив", "Акустика", "Аналитика", "Библиотека", "Витрина", "Галерея", "Деталь", "Диспетчер", "Звено", "Контур",
    "Код", "Корпус", "Лаборатория", "Линия", "Маркер", "Модуль", "Навигатор", "Окно", "Отчёт", "Панель",
    "Пиктограмма", "Платформа", "Портал", "Поставка", "Профиль", "Пульт", "Реестр", "Секция", "Склад", "Схема",
    "Таблица", "Терминал", "Техника", "Точка", "Узел", "Фильтр", "Форма", "Холод", "Цепь", "Шкала",
    "Экран", "Эскиз", "Элемент", "Эталон", "Ячейка", "Поток", "Ротор", "Разъём", "Стойка", "Шаблон",
)


@dataclass(frozen=True)
class Case:
    filename: str
    template: Template
    paragraphs: tuple[str, ...]
    fields: dict[str, str | None]


def _spelled_date(value: date) -> str:
    return f"{value.day} {_MONTHS[value.month - 1]} {value.year} года"


def _cases(count: int) -> Iterator[Case]:
    own = 'ООО «Меридиан Приёмка»'
    for index in range(count):
        block, kind = divmod(index, len(TEMPLATES))
        template = TEMPLATES[kind]
        counterparty = f'ООО «{_FIRST_NAMES[kind]} {_LAST_NAMES[block]}»'
        signed = date(2026, 2, 1) + timedelta(days=index % 263)
        starts = signed + timedelta(days=1 + index % 8)
        expires = starts + timedelta(days=50 + 2 * (index % 98))
        expiry_label = expires.strftime("%d.%m.%Y") if block % 2 else _spelled_date(expires)
        folder_copy = f"Экземпляр для нашей организации {own}."
        own_party = f"{own} ({template.own_role})"
        other_party = f"{counterparty} ({template.other_role})"
        parties = (other_party, own_party) if block % 2 else (own_party, other_party)
        party_line = f"Стороны: {parties[0]} и {parties[1]}."
        header = f"{template.contract_type} № КП-УР-{index + 1:04d}"
        signature = f"Подписан {_spelled_date(signed)}. Начало действия {starts:%d.%m.%Y}."
        subject = f"Предмет договора — {template.subject}."
        total = None
        if template.has_total:
            value = f"{38_400 + index * 179:,}".replace(",", " ")
            currency = "EUR" if block % 5 == 3 else "руб."
            total = f"{value} {currency}"
        if template.family == "loan":
            price = f"Фиксированная общая сумма займа составляет {total} Беспроцентная ставка согласована сторонами."
        elif total:
            price = (
                f"Итого по договору: {total} Сумма указана за весь объём."
                if block % 3 == 0 else f"Стороны определили общую цену в размере {total} Стоимость фиксирована."
            )
        elif template.family == "nda":
            price = "Обмен сведениями производится без оплаты. Вознаграждение по соглашению не предусмотрено."
        else:
            price = "Единая стоимость не установлена. Вознаграждение за конкретную заявку указывается в приложении."
        if template.has_end:
            term = (
                f"Последним днём действия договора является {expiry_label}."
                if block % 3 == 0 else f"Срок действия заканчивается {expiry_label}."
            )
        else:
            term = "Фиксированная дата прекращения действия не установлена."
        ordered_clauses = (price, term) if block % 2 else (term, price)
        suffix = "pdf" if (block + kind) % 2 else "docx"
        paragraphs = (header, signature, party_line, folder_copy, subject, *ordered_clauses, template.clause)
        if block % 4 == 2:
            payment = signed + timedelta(days=20)
            paragraphs += (f"Промежуточная проверка назначена на {payment:%d.%m.%Y}. Штраф за утерю пропуска — 900 руб.",)
        yield Case(
            f"contract-{index + 1:04d}.{suffix}", template, paragraphs,
            {
                "contract_type": template.contract_type,
                "counterparty": counterparty,
                "date_end": expires.isoformat() if template.has_end else None,
                "amount": total,
            },
        )


def _write_docx(path: Path, paragraphs: tuple[str, ...]) -> None:
    draft = Document()
    draft.core_properties.author = "YurTeg synthetic benchmark"
    draft.core_properties.created = datetime(2026, 1, 1, tzinfo=timezone.utc)
    draft.core_properties.modified = draft.core_properties.created
    for paragraph in paragraphs:
        draft.add_paragraph(paragraph)
    raw = io.BytesIO()
    draft.save(raw)
    with ZipFile(raw) as document, ZipFile(path, "x", compression=ZIP_DEFLATED) as output:
        for name in sorted(document.namelist()):
            output.writestr(ZipInfo(name), document.read(name), compress_type=ZIP_DEFLATED)


def _resolve_font(value: Path | None) -> Path:
    if value is not None:
        return value.resolve(strict=True)
    candidates = (
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    )
    font = next((candidate for candidate in candidates if candidate.is_file()), None)
    if font is None:
        raise ValueError("Укажите TTF-шрифт с кириллицей через --font")
    return font


def _write_pdf(path: Path, paragraphs: tuple[str, ...]) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import simpleSplit
    from reportlab.pdfgen.canvas import Canvas

    canvas = Canvas(str(path), pagesize=A4, invariant=1)
    text = canvas.beginText(52, A4[1] - 64)
    text.setFont("Benchmark", 11, leading=15)
    for paragraph in paragraphs:
        for line in simpleSplit(paragraph, "Benchmark", 11, A4[0] - 104):
            text.textLine(line)
        text.moveCursor(0, 7)
    canvas.drawText(text)
    canvas.showPage()
    canvas.save()


def _fingerprint(value: str) -> str:
    canonical = " ".join(normalize("NFC", value).casefold().split())
    return hashlib.sha256(canonical.encode()).hexdigest()


def _training_fingerprints(training_dir: Path) -> tuple[set[str], list[str]]:
    fingerprints: set[str] = set()
    inputs = sorted(training_dir.rglob("*.jsonl"))
    if not inputs:
        raise ValueError(f"В каталоге {training_dir} нет JSONL для проверки пересечений")

    def collect(value: object) -> None:
        if isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            if value.get("role") == "user" and isinstance(value.get("content"), str):
                collect(value["content"])
            for key in ("messages", "prompt", "chosen", "rejected", "text", "document"):
                if key in value:
                    collect(value[key])
        elif isinstance(value, str):
            text = value.casefold()
            fingerprints.add(_fingerprint(value))
            for marker in ("текст документа:", "документ:", "текст договора:"):
                if marker in text:
                    fingerprints.add(_fingerprint(text.split(marker, 1)[1]))

    for path in inputs:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    collect(json.loads(line))
    return fingerprints, [path.relative_to(training_dir).as_posix() for path in inputs]


def generate(output_dir: Path, *, count: int, training_dir: Path, font: Path | None) -> dict:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if not 1 <= count <= 500:
        raise ValueError("Размер корпуса должен быть от 1 до 500")
    resolved_font = _resolve_font(font)
    pdfmetrics.registerFont(TTFont("Benchmark", str(resolved_font)))
    seen_in_training, checked_inputs = _training_fingerprints(training_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    documents = output_dir / "documents"
    documents.mkdir()
    fingerprints = set()
    formats: Counter[str] = Counter()
    families: Counter[str] = Counter()
    with (output_dir / "golden.jsonl").open("x", encoding="utf-8") as golden:
        for case in _cases(count):
            file = documents / case.filename
            if file.suffix == ".pdf":
                _write_pdf(file, case.paragraphs)
            else:
                _write_docx(file, case.paragraphs)
            file_digest = hashlib.sha256(file.read_bytes()).hexdigest()
            extracted = extract_text(FileInfo(file, file.name, file.suffix, file.stat().st_size, file_digest))
            fingerprint = _fingerprint(extracted.text)
            if extracted.is_scanned or fingerprint != _fingerprint("\n".join(case.paragraphs)):
                raise ValueError(f"Текст {file.name} изменился при извлечении")
            if fingerprint in fingerprints or fingerprint in seen_in_training:
                raise ValueError(f"Повтор текста {file.name}")
            fingerprints.add(fingerprint)
            formats[file.suffix[1:]] += 1
            families[case.template.family] += 1
            gold = {
                "path": file.name,
                "fields": case.fields,
                "family": case.template.family,
                "text_sha256": fingerprint,
            }
            golden.write(json.dumps(gold, ensure_ascii=False) + "\n")
    manifest = {
        "version": 1,
        "source": "Original synthetic templates in scripts/generate_benchmark_corpus.py",
        "documents": count,
        "formats": dict(sorted(formats.items())),
        "families": dict(sorted(families.items())),
        "pdf_font_sha256": hashlib.sha256(resolved_font.read_bytes()).hexdigest(),
        "exact_text_overlap": 0,
        "checked_training_jsonl": checked_inputs,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Сгенерировать независимые синтетические PDF/DOCX для локального бенчмарка.")
    parser.add_argument("output_dir", type=Path, help="новый каталог для документов, разметки и манифеста")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--training-dir", type=Path, default=Path(__file__).resolve().parents[1] / "dataset" / "training")
    parser.add_argument("--font", type=Path, help="TTF-шрифт с поддержкой кириллицы для PDF")
    args = parser.parse_args()
    try:
        manifest = generate(args.output_dir, count=args.count, training_dir=args.training_dir, font=args.font)
    except ModuleNotFoundError as error:
        if error.name != "reportlab":
            raise
        parser.error("Для генерации PDF установите reportlab через python -m pip install reportlab")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
