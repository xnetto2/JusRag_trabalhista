from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from rag_common import DOCUMENTS, VALIDATION, read_parquet, write_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="Valida o corpus estruturado.")
    parser.add_argument("--input", type=Path, default=DOCUMENTS)
    parser.add_argument("--output", type=Path, default=VALIDATION)
    parser.add_argument("--expected-per-type", type=int, default=50)
    args = parser.parse_args()
    rows = read_parquet(args.input)
    ids = Counter(r["document_id"] for r in rows)
    hashes = Counter(r["content_hash"] for r in rows)
    report = []

    def add(check: str, ok: bool, detail: str) -> None:
        report.append({"verificacao": check, "status": "OK" if ok else "FALHA", "detalhe": detail})

    for kind in ("sumula", "oj", "irr"):
        count = sum(r["tipo"] == kind for r in rows)
        add(f"quantidade_{kind}", count == args.expected_per_type,
            f"observado={count}; esperado={args.expected_per_type}")
    duplicated_ids = [k for k, v in ids.items() if v > 1]
    add("document_id_unico", not duplicated_ids, f"duplicados={duplicated_ids[:10]}")
    duplicated_hashes = [k for k, v in hashes.items() if v > 1]
    add("conteudo_nao_duplicado", not duplicated_hashes, f"hashes_duplicados={len(duplicated_hashes)}")
    empty = [r["document_id"] for r in rows if len(r["texto_enunciado"].strip()) < 40]
    add("texto_minimo", not empty, f"documentos_problematicos={empty[:10]}")
    bad_pages = [r["document_id"] for r in rows if r["pagina_inicio"] > r["pagina_fim"]]
    add("intervalo_paginas", not bad_pages, f"documentos_problematicos={bad_pages[:10]}")
    missing = [r["document_id"] for r in rows if not r["titulo"]]
    add("titulo_preenchido", not missing, f"documentos_sem_titulo={missing[:10]}")

    write_parquet(report, args.output)
    for item in report:
        print(f"[{item['status']}] {item['verificacao']}: {item['detalhe']}")
    if any(item["status"] == "FALHA" for item in report):
        raise SystemExit(1)
    print(f"Relatório salvo em {args.output}")


if __name__ == "__main__":
    main()
