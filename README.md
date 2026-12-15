# Protótipo JusRAG-Trabalhista

🔎 **Página animada do pipeline:** https://xnetto2.github.io/JusRag_trabalhista/

O protótipo usa 50 Súmulas, 50 OJs e as primeiras 50 teses/questões IRR
identificáveis, na ordem dos PDFs. Os arquivos originais não são modificados.

## Instalação

```powershell
python -m pip install -r requirements-rag.txt
```

## Pipeline

Execute a partir deste diretório:

```powershell
python 01_inventory.py
python 02_extract_pdf.py
python 03_parse_documents.py
python 04_validate_corpus.py
python 05_build_indexes.py
python 06_query_rag.py "A exigência de antecedentes criminais gera dano moral?"
```

Na primeira execução de `05_build_indexes.py`, o modelo de embeddings será
baixado pelo `sentence-transformers`. Para construir apenas o BM25:

```powershell
python 05_build_indexes.py --skip-vectors
python 06_query_rag.py "pergunta" --mode bm25
```

Modos de recuperação: `bm25`, `vector` e `hybrid` (padrão). A consulta exibe
os documentos, páginas e o prompt fundamentado. Para também gerar uma resposta,
o backend padrão é o **Qwen3-4B** executado localmente (GGUF, via
`llama-cpp-python`):

```powershell
python 06_query_rag.py "pergunta" --generate
```

O caminho do modelo é, por padrão,
`C:\LLMs\Qwen\Qwen3-4B-GGUF\Qwen3-4B-Q4_K_M.gguf`. Para usar outro arquivo,
defina a variável `QWEN_GGUF_PATH` ou passe `--qwen-path`:

```powershell
python 06_query_rag.py "pergunta" --generate --qwen-path "C:\caminho\modelo.gguf"
```

Como alternativa, a geração pode usar a **API Anthropic** (`claude-haiku-4-5`):

```powershell
$env:ANTHROPIC_API_KEY="..."
python 06_query_rag.py "pergunta" --generate --backend anthropic
```

## Saídas

- `rag_data/inventario.json`: inventário e hashes dos PDFs;
- `rag_data/interim/paginas_extraidas.parquet`: extração por página;
- `rag_data/processed/documentos.parquet`: corpus canônico com 150 registros;
- `rag_data/processed/validacao_corpus.parquet`: verificações de qualidade;
- `rag_data/indexes/bm25.json`: índice léxico;
- `rag_data/indexes/embeddings.npy`: matriz vetorial normalizada.

Os números dos temas IRR podem conter lacunas porque a tabela oficial não
apresenta uma sequência contínua. O recorte considera os primeiros 50 registros
identificados, e não os temas numerados estritamente de 1 a 50.
