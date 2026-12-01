import json

from dataset.prepare_orpo_v3 import (
    as_argilla,
    document_fingerprint,
    load_origin_index,
    origin_keys,
    split_train_val,
    write_jsonl,
)


def example(text, *, marker="Текст документа", **provenance):
    return {
        "prompt": [
            {"role": "system", "content": "Извлеки данные"},
            {"role": "user", "content": f"Обработай договор.\n\n{marker}:\n{text}"},
        ],
        "chosen": [{"role": "assistant", "content": "{}"}],
        "rejected": None,
        "_origins": origin_keys(provenance),
    }


def test_split_keeps_transitive_text_and_template_matches_together():
    original = example("Договор А", template_family="supply")
    reformatted = example("ДОГОВОР\tА", marker="Документ", document_id="contract-1")
    template_variant = example("Новая редакция договора", template_family="supply")
    document_variant = example("Оригинал до распознавания", document_id="contract-1")
    independent = example("Трудовой договор")
    examples = [original, reformatted, template_variant, document_variant, independent]

    assert split_train_val(examples, val_ratio=0.2) == (examples[:-1], [independent])
    reversed_train, reversed_val = split_train_val(examples[::-1], val_ratio=0.2)
    assert reversed_train == examples[:-1][::-1]
    assert reversed_val == [independent]


def test_split_recovers_origin_for_truncated_text_and_different_file_formats(tmp_path):
    full_text = "Условия исполнения договора. " * 300
    records = [
        {"input_text": full_text, "source_file": "raw/contract.docx"},
        {"input_text": "Текст из скана", "source_file": "RAW\\CONTRACT.pdf"},
    ]
    path = tmp_path / "source.jsonl"
    write_jsonl(path, records)
    index = load_origin_index(path)

    truncated = example(full_text[:6000])
    scan = example("Текст из скана")
    independent = example("Другой договор")
    assert index[document_fingerprint(truncated)] == index[document_fingerprint(scan)]
    assert split_train_val(
        [truncated, scan, independent], origin_index=index
    ) == ([truncated, scan], [independent])


def test_training_exports_keep_existing_sft_representation_without_provenance(tmp_path):
    row = example("Исходный договор", source_file="contract.doc")
    path = tmp_path / "split.jsonl"
    write_jsonl(path, [row])
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {"prompt", "chosen", "rejected"}

    pair = as_argilla(row)
    assert pair["system"] == row["prompt"][0]["content"]
    assert pair["chosen"] == pair["rejected"] == row["prompt"][1:] + row["chosen"]

    row["rejected"] = [{"role": "assistant", "content": "ошибка"}]
    assert as_argilla(row)["rejected"] == row["prompt"][1:] + row["rejected"]
