"""Единый движок редлайн-DOCX для ЮрТэг.

Сначала сопоставляет абзацы, затем сравнивает слова внутри изменённых абзацев.
Совместим с Microsoft Word 365 (w:ins/w:delText OOXML structure).
"""
import difflib
import io
import re
from itertools import count, zip_longest
from typing import Iterator

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

__all__ = ["generate_redline_docx"]

_AUTHOR = "ЮрТэг"


def _current_date() -> str:
    """Возвращает текущую UTC дату в ISO формате для track changes."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tokenize(text: str) -> list[str]:
    """Разбить текст на токены: слова и пробельные последовательности.

    Пробелы сохраняются как отдельные токены, чтобы track changes не
    склеивал слова при вставке/удалении.
    """
    return re.findall(r"\S+|\s+", text)


def _make_rpr() -> "OxmlElement":  # type: ignore[name-defined]
    """Создать пустой w:rPr элемент для track changes."""
    return OxmlElement("w:rPr")


def _add_del_run(para_p: "OxmlElement", text: str, rev_id: str) -> None:  # type: ignore[name-defined]
    """Добавить w:del блок с w:delText в параграф."""
    del_el = OxmlElement("w:del")
    del_el.set(qn("w:id"), rev_id)
    del_el.set(qn("w:author"), _AUTHOR)
    del_el.set(qn("w:date"), _current_date())

    run_el = OxmlElement("w:r")
    rpr = _make_rpr()
    run_el.append(rpr)

    del_text_el = OxmlElement("w:delText")
    del_text_el.set(qn("xml:space"), "preserve")
    del_text_el.text = text
    run_el.append(del_text_el)

    del_el.append(run_el)
    para_p.append(del_el)


def _add_ins_run(para_p: "OxmlElement", text: str, rev_id: str) -> None:  # type: ignore[name-defined]
    """Добавить w:ins блок с w:t в параграф."""
    ins_el = OxmlElement("w:ins")
    ins_el.set(qn("w:id"), rev_id)
    ins_el.set(qn("w:author"), _AUTHOR)
    ins_el.set(qn("w:date"), _current_date())

    run_el = OxmlElement("w:r")
    rpr = _make_rpr()
    run_el.append(rpr)

    t_el = OxmlElement("w:t")
    t_el.set(qn("xml:space"), "preserve")
    t_el.text = text
    run_el.append(t_el)

    ins_el.append(run_el)
    para_p.append(ins_el)


def _add_plain_run(para_p: "OxmlElement", text: str) -> None:  # type: ignore[name-defined]
    """Добавить обычный run с текстом."""
    run_el = OxmlElement("w:r")
    t_el = OxmlElement("w:t")
    t_el.set(qn("xml:space"), "preserve")
    t_el.text = text
    run_el.append(t_el)
    para_p.append(run_el)


def _process_paragraph(
    doc: Document,
    text_old: str,
    text_new: str,
    id_gen: Iterator[int],
) -> None:
    """Обработать один абзац: word-level diff и запись в doc."""
    tokens_old = _tokenize(text_old)
    tokens_new = _tokenize(text_new)

    matcher = difflib.SequenceMatcher(None, tokens_old, tokens_new, autojunk=False)
    opcodes = matcher.get_opcodes()

    para = doc.add_paragraph()
    para_p = para._p

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            text = "".join(tokens_old[i1:i2])
            _add_plain_run(para_p, text)
        elif tag == "delete":
            text = "".join(tokens_old[i1:i2])
            _add_del_run(para_p, text, str(next(id_gen)))
        elif tag == "insert":
            text = "".join(tokens_new[j1:j2])
            _add_ins_run(para_p, text, str(next(id_gen)))
        elif tag == "replace":
            old_text = "".join(tokens_old[i1:i2])
            new_text = "".join(tokens_new[j1:j2])
            _add_del_run(para_p, old_text, str(next(id_gen)))
            _add_ins_run(para_p, new_text, str(next(id_gen)))



def generate_redline_docx(
    text_old: str, text_new: str, title: str = "Редлайн"
) -> bytes:
    """Генерирует .docx с track changes (w:ins/w:del) для пары текстов.

    Сопоставление абзацев сохраняет неизменённые блоки после вставок и удалений.
    Внутри изменённого абзаца правки выделяются на уровне слов.
    Удалённый контент использует w:delText (критично для Word 365).

    Args:
        text_old: Исходный текст.
        text_new: Новый текст.
        title: Заголовок документа.

    Raises:
        ValueError: если text_old или text_new пустые.

    Returns:
        bytes готового .docx файла.
    """
    if not text_old or not text_new:
        raise ValueError("text_old и text_new должны быть непустыми")
    doc = Document()
    doc.add_heading(title, level=1)

    id_gen = count(1)

    # Разбить по абзацам, обработать каждый отдельно
    paragraphs_old = text_old.split("\n")
    paragraphs_new = text_new.split("\n")
    matcher = difflib.SequenceMatcher(None, paragraphs_old, paragraphs_new, autojunk=False)
    for _, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        for old_paragraph, new_paragraph in zip_longest(
            paragraphs_old[old_start:old_end],
            paragraphs_new[new_start:new_end],
            fillvalue="",
        ):
            _process_paragraph(doc, old_paragraph, new_paragraph, id_gen)

    with io.BytesIO() as buf:
        doc.save(buf)
        return buf.getvalue()
