"""Извлекает текст и простые признаки из концепций (docx) -> data/concepts.csv.

Запуск: python src/parse_concepts.py --src data/Концепции --out data/concepts.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd
from docx import Document

KEY_RE = re.compile(r"^INITIATIVE-\d+")


def parse_docx(path: Path) -> dict:
    doc = Document(str(path))
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    table_cells = []
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                txt = cell.text.strip()
                if txt:
                    table_cells.append(txt)
    # убираем дубли ячеек (объединённые ячейки в docx повторяются)
    seen, cells = set(), []
    for c in table_cells:
        if c not in seen:
            seen.add(c)
            cells.append(c)
    text = "\n".join(paras + cells)
    n_images = len(doc.inline_shapes)
    headings = [p.text.strip() for p in doc.paragraphs
                if p.style is not None and p.style.name.lower().startswith(("heading", "заголовок")) and p.text.strip()]
    return {
        "concept_text": text,
        "concept_chars": len(text),
        "concept_words": len(text.split()),
        "concept_paragraphs": len(paras),
        "concept_tables": len(doc.tables),
        "concept_images": n_images,
        "concept_headings": len(headings),
        "concept_pages_merged": max(1, text.count("Источник концепции")),
    }


def main(src: Path, out: Path) -> None:
    rows = []
    files = sorted(p for p in src.glob("*.docx") if KEY_RE.match(p.name))
    for k, p in enumerate(files, 1):
        key = KEY_RE.match(p.name).group(0)
        try:
            feats = parse_docx(p)
        except Exception as e:  # битый файл не должен ронять пайплайн
            print("skip", p.name, e)
            continue
        feats["Key"] = key
        rows.append(feats)
        if k % 100 == 0:
            print(f"{k}/{len(files)}")
    df = pd.DataFrame(rows).drop_duplicates("Key")
    df.to_csv(out, index=False)
    print("saved", out, df.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/Концепции")
    ap.add_argument("--out", default="data/concepts.csv")
    a = ap.parse_args()
    main(Path(a.src), Path(a.out))
