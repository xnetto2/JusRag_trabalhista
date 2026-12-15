from __future__ import annotations

import argparse
import re
from pathlib import Path

from rag_common import DOCUMENTS, RAW_PAGES, clean_text, read_parquet, search_text, sha256_bytes, write_parquet


SUMULA_START = re.compile(r"(?m)^SUM-(\d+)\s+")
OJ_START = re.compile(r"(?m)^OJ-([A-Z0-9]+)-(\d+)\s+")
IRR_START = re.compile(
    r"(?m)(?<![\d./-])(\d{1,3})\s*(?:\n\s*)?"
    r"(?=(?:IRR-|IncJulgRREmbRep\s*-|RR(?:Ag)?\s*-))"
)


def pages_for(rows: list[dict], name_fragment: str) -> list[dict]:
    selected = [r for r in rows if name_fragment.lower() in r["fonte_arquivo"].lower()]
    return sorted(selected, key=lambda r: r["pagina"])


def joined_pages(pages: list[dict]) -> tuple[str, list[tuple[int, int, int]]]:
    parts, spans, offset = [], [], 0
    for row in pages:
        part = row["texto"] + "\n"
        parts.append(part)
        spans.append((offset, offset + len(part), row["pagina"]))
        offset += len(part)
    return "".join(parts), spans


def page_at(position: int, spans: list[tuple[int, int, int]]) -> int:
    for start, end, page in spans:
        if start <= position < end:
            return page
    return spans[-1][2]


def first_unique_markers(pattern: re.Pattern, text: str, limit: int, key_fn) -> list[re.Match]:
    found, seen = [], set()
    for match in pattern.finditer(text):
        key = key_fn(match)
        if key in seen:
            continue
        seen.add(key)
        found.append(match)
        if len(found) == limit:
            break
    return found


def status_from(text: str) -> str:
    head = text[:600].lower()
    for status in ("cancelada", "alterada", "restaurada", "mantida"):
        if status in head:
            return status
    return "não identificada"


def title_from(text: str, marker: str) -> str:
    lines = [re.sub(r"\s+", " ", x).strip() for x in clean_text(text).splitlines() if x.strip()]
    first = lines[0] if lines else ""
    title = first[len(marker):].strip(" .-") if first.startswith(marker) else first
    if not title and len(lines) > 1:
        title = lines[1]
    return title[:500]


def make_records(text: str, spans: list[tuple[int, int, int]], markers: list[re.Match],
                 kind: str, source: str) -> list[dict]:
    records = []
    for i, marker in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        body = clean_text(text[marker.start():end])
        if kind == "sumula":
            number, orgao, prefix = marker.group(1), "TST", f"SUM-{marker.group(1)}"
            doc_id = f"sumula_tst_{int(number):03d}"
        elif kind == "oj":
            orgao, number = marker.group(1), marker.group(2)
            prefix = f"OJ-{orgao}-{number}"
            doc_id = f"oj_{orgao.lower()}_{int(number):03d}"
        else:
            number, orgao, prefix = marker.group(1), "Tribunal Pleno", marker.group(1)
            doc_id = f"irr_tema_{int(number):03d}"
        records.append({
            "document_id": doc_id,
            "tipo": kind,
            "numero": str(int(number)),
            "orgao": orgao,
            "titulo": title_from(body, prefix),
            "texto_enunciado": body,
            "situacao": status_from(body) if kind != "irr" else "conforme fonte",
            "fonte_arquivo": source,
            "pagina_inicio": page_at(marker.start(), spans),
            "pagina_fim": page_at(max(marker.start(), end - 1), spans),
            "versao_corpus": "teste-50-v1",
            "content_hash": sha256_bytes(body.encode("utf-8")),
            "texto_busca": search_text(body),
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Estrutura até 50 Súmulas, 50 OJs e 50 temas IRR.")
    parser.add_argument("--input", type=Path, default=RAW_PAGES)
    parser.add_argument("--output", type=Path, default=DOCUMENTS)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    pages = read_parquet(args.input)

    legal_pages = pages_for(pages, "Sumula_OJs")
    irr_pages = pages_for(pages, "Precedentes Vinculantes_IRR")
    if not legal_pages or not irr_pages:
        raise SystemExit("Não foi possível localizar os dois PDFs esperados no Parquet de páginas.")

    legal_text, legal_spans = joined_pages(legal_pages)
    irr_text, irr_spans = joined_pages(irr_pages)
    # Um marcador adicional delimita corretamente o fim do 50º registro.
    sum_markers = first_unique_markers(SUMULA_START, legal_text, args.limit + 1, lambda m: int(m.group(1)))
    oj_markers = first_unique_markers(OJ_START, legal_text, args.limit + 1,
                                      lambda m: (m.group(1), int(m.group(2))))
    irr_markers = first_unique_markers(IRR_START, irr_text, args.limit + 1, lambda m: int(m.group(1)))

    rows = []
    rows += make_records(legal_text, legal_spans, sum_markers, "sumula", legal_pages[0]["fonte_arquivo"])[:args.limit]
    rows += make_records(legal_text, legal_spans, oj_markers, "oj", legal_pages[0]["fonte_arquivo"])[:args.limit]
    rows += make_records(irr_text, irr_spans, irr_markers, "irr", irr_pages[0]["fonte_arquivo"])[:args.limit]
    write_parquet(rows, args.output)
    counts = {kind: sum(r["tipo"] == kind for r in rows) for kind in ("sumula", "oj", "irr")}
    print(f"Documentos gravados em {args.output}: {counts}")
    if counts["irr"] < args.limit:
        print("AVISO: o layout do PDF permitiu identificar menos temas IRR que o limite solicitado.")


if __name__ == "__main__":
    main()
