from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from pypdf import PdfReader

from rag_common import DATA_DIR, WORK_DIR, ensure_dirs, save_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventaria os PDFs sem modificá-los.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=WORK_DIR / "inventario.json")
    args = parser.parse_args()
    ensure_dirs()

    rows = []
    for path in sorted(args.data_dir.glob("*.pdf")):
        reader = PdfReader(str(path))
        stat = path.stat()
        rows.append({
            "arquivo": path.name,
            "caminho": str(path.resolve()),
            "bytes": stat.st_size,
            "paginas": len(reader.pages),
            "sha256": sha256_file(path),
            "modificado_em": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        })
    if not rows:
        raise SystemExit(f"Nenhum PDF encontrado em {args.data_dir}")
    save_json(rows, args.output)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"\nInventário salvo em: {args.output}")


if __name__ == "__main__":
    main()
