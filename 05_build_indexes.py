from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from rag_common import DOCUMENTS, INDEX_DIR, read_parquet, save_json, tokenize


def main() -> None:
    parser = argparse.ArgumentParser(description="Constrói índices BM25 e vetorial.")
    parser.add_argument("--input", type=Path, default=DOCUMENTS)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    parser.add_argument("--max-seq-length", type=int, default=512,
        help="Comprimento máximo em tokens no embedding (padrão do modelo é 128; "
             "512 reduz o truncamento de enunciados longos).")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-vectors", action="store_true")
    args = parser.parse_args()
    rows = read_parquet(args.input)
    args.index_dir.mkdir(parents=True, exist_ok=True)
    ids = [r["document_id"] for r in rows]
    tokenized = [tokenize(r["texto_busca"]) for r in rows]
    document_frequency = Counter(term for doc in tokenized for term in set(doc))
    n = len(rows)
    idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
           for term, freq in document_frequency.items()}
    save_json({
        "document_ids": ids,
        "tokens": tokenized,
        "lengths": [len(doc) for doc in tokenized],
        "avgdl": sum(map(len, tokenized)) / n,
        "idf": idf,
        "k1": 1.5,
        "b": 0.75,
    }, args.index_dir / "bm25.json")
    save_json({"document_ids": ids}, args.index_dir / "metadata.json")
    print(f"Índice BM25 construído para {n} documentos.")

    if not args.skip_vectors:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(args.model)
        model.max_seq_length = args.max_seq_length
        texts = [r["texto_enunciado"] for r in rows]
        vectors = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                               show_progress_bar=True)
        np.save(args.index_dir / "embeddings.npy", np.asarray(vectors, dtype=np.float32))
        save_json({"model": args.model, "normalized": True, "dimension": int(vectors.shape[1]),
                   "max_seq_length": args.max_seq_length},
                  args.index_dir / "vector_config.json")
        print(f"Índice vetorial salvo em {args.index_dir / 'embeddings.npy'}")


if __name__ == "__main__":
    main()
