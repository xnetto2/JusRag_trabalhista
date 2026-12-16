"""Índices com chunking FIXO (caracteres + sobreposição), para comparar com o
chunking estrutural (1 enunciado = 1 chunk).

Usa o RecursiveCharacterTextSplitter do LangChain. Cada sub-chunk herda os
metadados do enunciado-pai (tipo, número, órgão, páginas) — o esquema fica
compatível com documentos.parquet, de modo que rag_core.retrieve funciona sem
alteração, apontando --documents/--index-dir para a saída deste script.

Uso:
  python 05b_build_indexes_fixed.py --chunk-size 1000 --overlap 200
  python 05b_build_indexes_fixed.py --chunk-size 500  --overlap 75
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

import rag_core
from rag_common import DOCUMENTS, WORK_DIR, read_parquet, save_json, search_text, sha256_bytes, tokenize, write_parquet


def main() -> None:
    ap = argparse.ArgumentParser(description="Constrói índices com chunking fixo (caracteres + overlap).")
    ap.add_argument("--documents", type=Path, default=DOCUMENTS)
    ap.add_argument("--chunk-size", type=int, default=1000, help="Tamanho do chunk em caracteres.")
    ap.add_argument("--overlap", type=int, default=200, help="Sobreposição em caracteres.")
    ap.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    ap.add_argument("--max-seq-length", type=int, default=512)
    ap.add_argument("--out-dir", type=Path, default=None,
        help="Padrão: rag_data/indexes_fixed_<chunk>_<overlap>")
    args = ap.parse_args()

    out = args.out_dir or (WORK_DIR / f"indexes_fixed_{args.chunk_size}_{args.overlap}")
    out.mkdir(parents=True, exist_ok=True)

    docs = read_parquet(args.documents)
    splitter = RecursiveCharacterTextSplitter(chunk_size=args.chunk_size, chunk_overlap=args.overlap)

    rows = []
    for d in docs:
        frags = splitter.split_text(d["texto_enunciado"]) or [d["texto_enunciado"]]
        for j, frag in enumerate(frags):
            rows.append({
                "document_id": f"{d['document_id']}__c{j}",
                "parent_id": d["document_id"],
                "tipo": d["tipo"],
                "numero": d["numero"],
                "orgao": d["orgao"],
                "titulo": d["titulo"],
                "texto_enunciado": frag,          # texto do sub-chunk (usado no embedding)
                "situacao": d["situacao"],
                "fonte_arquivo": d["fonte_arquivo"],
                "pagina_inicio": d["pagina_inicio"],
                "pagina_fim": d["pagina_fim"],
                "versao_corpus": f"fixo-{args.chunk_size}-{args.overlap}",
                "content_hash": sha256_bytes(frag.encode("utf-8")),
                "texto_busca": search_text(frag),
            })

    chunks_path = out / "chunks.parquet"
    write_parquet(rows, chunks_path)
    n = len(rows)
    print(f"{len(docs)} enunciados -> {n} sub-chunks "
          f"(média {n/len(docs):.2f} chunks/enunciado), em {chunks_path}")

    # BM25 (mesma fórmula do 05_build_indexes.py)
    ids = [r["document_id"] for r in rows]
    tokenized = [tokenize(r["texto_busca"]) for r in rows]
    document_frequency = Counter(term for doc in tokenized for term in set(doc))
    idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
           for term, freq in document_frequency.items()}
    save_json({
        "document_ids": ids,
        "tokens": tokenized,
        "lengths": [len(doc) for doc in tokenized],
        "avgdl": sum(map(len, tokenized)) / n,
        "idf": idf, "k1": 1.5, "b": 0.75,
    }, out / "bm25.json")
    save_json({"document_ids": ids}, out / "metadata.json")
    print(f"Índice BM25 construído para {n} sub-chunks.")

    # Vetorial
    model = rag_core._get_st_model(args.model)
    model.max_seq_length = args.max_seq_length
    vectors = model.encode([r["texto_enunciado"] for r in rows], batch_size=16,
                           normalize_embeddings=True, show_progress_bar=False)
    np.save(out / "embeddings.npy", np.asarray(vectors, dtype=np.float32))
    save_json({"model": args.model, "normalized": True, "dimension": int(vectors.shape[1]),
               "max_seq_length": args.max_seq_length}, out / "vector_config.json")
    print(f"Índice vetorial salvo em {out / 'embeddings.npy'}")


if __name__ == "__main__":
    main()
