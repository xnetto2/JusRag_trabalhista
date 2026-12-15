from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Dados"
WORK_DIR = ROOT / "rag_data"
RAW_PAGES = WORK_DIR / "interim" / "paginas_extraidas.parquet"
DOCUMENTS = WORK_DIR / "processed" / "documentos.parquet"
VALIDATION = WORK_DIR / "processed" / "validacao_corpus.parquet"
INDEX_DIR = WORK_DIR / "indexes"


def ensure_dirs() -> None:
    for path in (RAW_PAGES.parent, DOCUMENTS.parent, INDEX_DIR):
        path.mkdir(parents=True, exist_ok=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\uf042", "")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=[a-záéíóúâêôãõç])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def search_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", normalized).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-./][a-z0-9]+)*", search_text(text))


def write_parquet(rows: list[dict], path: Path) -> None:
    if not rows:
        raise ValueError(f"Nenhum registro para gravar em {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def read_parquet(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist()


def save_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))
