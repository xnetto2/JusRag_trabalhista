from __future__ import annotations

import argparse
from pathlib import Path

from pypdf import PdfReader

from rag_common import DATA_DIR, RAW_PAGES, clean_text, ensure_dirs, sha256_bytes, write_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrai cada página dos PDFs para Parquet.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=RAW_PAGES)
    args = parser.parse_args()
    ensure_dirs()

    rows = []
    for path in sorted(args.data_dir.glob("*.pdf")):
        reader = PdfReader(str(path))
        for page_number, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            text = clean_text(raw)
            rows.append({
                "fonte_arquivo": path.name,
                "pagina": page_number,
                "texto": text,
                "caracteres": len(text),
                "content_hash": sha256_bytes(text.encode("utf-8")),
            })
    write_parquet(rows, args.output)
    print(f"{len(rows)} páginas extraídas para {args.output}")


if __name__ == "__main__":
    main()
