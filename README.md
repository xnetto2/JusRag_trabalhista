# Protótipo JusRAG-Trabalhista

🔎 **Página animada do pipeline:** https://xnetto2.github.io/JusRag_trabalhista/

**Corpus de trabalho (vigentes):** 899 enunciados vigentes do TST — 305 Súmulas +
384 Orientações Jurisprudenciais + 210 teses de IRR — extraídos dos PDFs oficiais e
filtrados (remoção dos cancelados).

**Base de teste do protótipo:** um recorte equilibrado de 150 enunciados (50
Súmulas + 50 OJs + as primeiras 50 teses/questões IRR identificáveis, na ordem
dos PDFs). Os arquivos originais não são modificados.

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

## Pipeline agêntico (LangGraph)

Para rodar o fluxo completo com auditoria — recuperar → gerar (Qwen3-4B) → auditar
(Claude Haiku 4.5) — use o grafo em `07_agent_graph.py`:

```powershell
python 07_agent_graph.py "pergunta"
```

A auditoria requer `OPENROUTER_API_KEY` no arquivo `.env` (veja `.env.example`);
sem credencial, o passo de auditoria é apenas pulado.

## Saídas

- `rag_data/inventario.json`: inventário e hashes dos PDFs;
- `rag_data/interim/paginas_extraidas.parquet`: extração por página;
- `rag_data/processed/documentos.parquet`: corpus canônico com 150 registros;
- `rag_data/processed/validacao_corpus.parquet`: verificações de qualidade;
- `rag_data/indexes/bm25.json`: índice léxico;
- `rag_data/indexes/embeddings.npy`: matriz vetorial normalizada.

## Avaliação (corpus de 150)

O conjunto de avaliação está em `avaliacao/perguntas_avaliacao.csv`: 60 perguntas
com resposta de referência (*gold*) — 18 Súmulas, 18 OJs, 18 teses de IRR e 6
negativas (fora do corpus, para testar fidelidade/alucinação). O `08_evaluate.py`
roda as perguntas em cada sistema e calcula **ROUGE-L**, **BERTScore** e o
**% de respostas aprovadas** por uma auditoria independente (Claude Haiku 4.5 via
OpenRouter):

```powershell
python 08_evaluate.py --systems bm25_qwen,hybrid_qwen,hybrid_haiku --audit
```

> Todas as tabelas reportam o **ROUGE-L na variante F1** (`fmeasure` do pacote
> `rouge-score`) e o **BERTScore também como F1**.

### Síntese e decisões

Resultados consolidados dos geradores (chunking estrutural, híbrido RRF, `top-k=5`,
auditoria pelo Haiku; 60 perguntas):

| Gerador | ROUGE-L | BERTScore | % aprovado |
|---|---|---|---|
| Qwen3-4B (local, `/no_think`) | 0,410 | 0,757 | 65,0% |
| Qwen3-14B (local, *thinking*) | 0,437 | 0,759 | 95,0% |
| Mistral NeMo 12B (local) | 0,468 | 0,815 | 88,3% |
| Gemma-3-12B (local) | 0,466 | 0,797 | 90,0% |
| Claude Haiku 4.5 (API) | 0,503 | 0,791 | 91,7% |

Achados centrais:

- O **gerador é o principal determinante** da qualidade: 4 B « 12–14 B ≈ Haiku (API).
  Modelos locais de 12 B (NeMo, Gemma) alcançam ou superam o Haiku em métricas semânticas.
- A **estratégia de *chunking* só "importa" com um gerador forte**: com o Qwen3-4B as três
  estratégias empatam (ruído); com o Gemma-3-12B o estrutural lidera e a fragmentação 500/75 derruba a qualidade.
- O **modelo de embedding não é o gargalo**: o Qwen3-Embedding-0.6B não superou o mpnet.

**Decisões adotadas para a fase do corpus completo:**

- **Embedding:** `paraphrase-multilingual-mpnet-base-v2` (suficiente, leve, multilíngue).
- **Chunking:** estrutural (1 enunciado = 1 *chunk*; citação rastreável ao enunciado).
- **Recuperação:** híbrida **BM25 + embeddings via RRF**, `top-k=5`.
- **Auditoria:** **Claude Haiku 4.5** (independente do gerador).
- **Gerador:** **Qwen3-4B em modo *thinking*** — cabe inteiro na RTX 3050 6 GB (sem *offload* →
  rápido e soberano) e o *thinking* eleva a fidelidade; os modelos de 12 B ficam como
  alternativa de maior qualidade (exigem *offload* parcial, mais lento).

Os detalhes de cada ablação estão nas subseções a seguir.

### Comparação de estratégias de *chunking* (eixo principal do estudo)

O foco da avaliação é a **estratégia de recuperação/segmentação**, não o sistema
gerador. A tabela abaixo compara três estratégias de *chunking* do corpus,
mantendo fixos o pipeline (recuperação híbrida + Qwen3-4B local), o `top-k=5` e as
60 perguntas; varia-se apenas o *chunking*. Os índices fixos são gerados por
`05b_build_indexes_fixed.py` (`RecursiveCharacterTextSplitter` do LangChain).

| Estratégia | Nº de chunks | ROUGE-L | BERTScore | % aprovado |
|---|---|---|---|---|
| Estrutural (1 enunciado = 1 chunk) | 150 | 0,391 | 0,750 | 66,7% |
| Fixo 1000 / 200 caracteres | 204 | 0,390 | 0,747 | 73,3% |
| Fixo 500 / 75 caracteres | 302 | 0,381 | 0,749 | 61,7% |

Em ROUGE-L e BERTScore as três estratégias praticamente **empatam** (diferenças
~0,01, dentro do ruído para n=60). O *chunking* **estrutural** é, portanto,
competitivo com o fixo ajustado e ainda preserva a **citação limpa ao enunciado**
— justificativa para adotá-lo num corpus já pré-segmentado em unidades curtas
(Súmulas, OJs e teses de IRR). A fragmentação agressiva (500/75) reduziu a
fidelidade (% aprovado), pois o `top-5` passa a cobrir menos enunciados distintos.

> Observações: BERTScore reportado sem *baseline rescaling* (valores em escala
> crua); as referências *gold* ainda estão em revisão pelo grupo. Reprodução dos
> índices fixos, p. ex.:
>
> ```powershell
> python 05b_build_indexes_fixed.py --chunk-size 1000 --overlap 200
> python 08_evaluate.py --systems hybrid_qwen `
>   --documents rag_data/indexes_fixed_1000_200/chunks.parquet `
>   --index-dir rag_data/indexes_fixed_1000_200 --label fixo_1000_200 --audit
> ```

#### Chunking × gerador (com Gemma-3-12B)

A mesma ablação de *chunking*, agora com o gerador mais forte (Gemma-3-12B;
demais fatores fixos):

| Estratégia | ROUGE-L | BERTScore | % aprovado |
|---|---|---|---|
| Estrutural (1 enunciado = 1 chunk) | 0,466 | 0,797 | 90,0% |
| Fixo 1000 / 200 caracteres | 0,431 | 0,780 | 93,3% |
| Fixo 500 / 75 caracteres | 0,343 | 0,738 | 93,3% |

Achado relevante: com o **Qwen3-4B** as três estratégias empatavam (ruído ~0,01);
com o **Gemma-3-12B** o *chunking* **passa a importar** — o estrutural é claramente
o melhor em ROUGE-L/BERTScore e a fragmentação agressiva (500/75) derruba a
qualidade (ROUGE-L 0,466 → 0,343). Ou seja, um gerador mais capaz aproveita melhor
o contexto completo do enunciado, e a escolha do *chunking* deixa de ser neutra.

Nuance: o `% aprovado` permanece alto (90–93%) mesmo no 500/75 porque a auditoria
mede **fidelidade ao contexto recuperado** (os fragmentos), não a **completude**
frente ao *gold* — no 500/75 o modelo é fiel, porém **incompleto**.

### Comparação de modelos de embedding

Outro eixo de recuperação: mantendo *chunking* estrutural, busca híbrida,
`top-k=5` e o Qwen3-4B como gerador, varia-se apenas o **modelo de embedding**.

| Modelo de embedding | Dim | ROUGE-L | BERTScore | % aprovado |
|---|---|---|---|---|
| paraphrase-multilingual-mpnet-base-v2 | 768 | 0,410 | 0,757 | 68,3% |
| Qwen3-Embedding-0.6B (local) | 1024 | 0,401 | 0,753 | 65,0% |

Resultado contraintuitivo e relevante: o **Qwen3-Embedding-0.6B** (mais recente e
maior) **não superou** o mpnet neste cenário — os dois praticamente **empatam**
(diferenças ~0,01, dentro do ruído para n=60). Reforça o achado da ablação de
*chunking*: num corpus pré-segmentado e com jargão jurídico, a busca híbrida
(BM25 + RRF) já satura e o modelo de embedding **não é o gargalo** — o gerador é o
principal determinante. Na prática, o mpnet (mais leve e rápido) é suficiente.
Ressalvas: a geração usa temperatura 0,2 (introduz variância entre execuções) e o
contexto longo do Qwen3-Embedding fica subutilizado com enunciados curtos.

### Comparação de sistemas

De forma complementar, variando o **gerador** (com *chunking* estrutural e
`top-k=5`):

| Sistema | Recuperação | Geração | ROUGE-L | BERTScore | % aprovado |
|---|---|---|---|---|---|
| `bm25_qwen` | BM25 | Qwen3-4B (local) | 0,384 | 0,745 | 66,7% |
| `hybrid_qwen` | híbrida (RRF) | Qwen3-4B (local) | 0,391 | 0,750 | 66,7% |
| `hybrid_haiku` | híbrida (RRF) | Claude Haiku 4.5 (OpenRouter) | 0,503 | 0,791 | 91,7% |

A geração pelo **Haiku** supera o **Qwen3-4B local** nas três métricas, como
esperado (modelo de API vs. 4B quantizado local). Ressalva: no `hybrid_haiku` o
Haiku **gera e também audita** as respostas (mesma família de modelo), então o
`% aprovado` de 91,7% deve ser lido com cautela; nos sistemas `*_qwen`, gerador
(Qwen) e auditor (Haiku) são modelos distintos — avaliação mais independente.

### Geradores locais: Qwen3-4B × Qwen3-14B × Mistral NeMo 12B × Gemma-3-12B

Variando apenas o **modelo gerador local** (mesma recuperação híbrida, *chunking*
estrutural, `top-k=5`, auditoria pelo Haiku):

| Gerador local | ROUGE-L | BERTScore | % aprovado |
|---|---|---|---|
| Qwen3-4B (Q4_K_M) | 0,410 | 0,757 | 65,0% |
| Qwen3-14B (Q4_K_M) | 0,437 | 0,759 | **95,0%** |
| Mistral NeMo 12B (Q4_K_M) | **0,468** | **0,815** | 88,3% |
| Gemma-3-12B (Q4_K_M) | 0,466 | 0,797 | 90,0% |

O ganho é **nítido** ao passar de 4 B para a classe 10–14 B — sobretudo em
fidelidade (% aprovado). Confirma que, neste pipeline, o **gerador é o principal
determinante** da qualidade. Nuances relevantes:

- **Mistral NeMo** e **Gemma-3-12B** (12 B) lideram em **ROUGE-L/BERTScore** e, locais,
  alcançam ou superam o `hybrid_haiku` (API) em métricas semânticas — o NeMo chega a
  **superar o Haiku em BERTScore (0,815 vs 0,791)**; o Haiku ainda lidera no ROUGE-L (0,503).
- **Qwen3-14B** elevou muito a **fidelidade (65% → 95%)** — o maior % aprovado de todos —
  mas o ROUGE-L/BERTScore ficaram **abaixo** dos dois 12 B (respostas mais cautelosas/concisas
  após o raciocínio tendem a divergir do *gold* completo).

> **Cuidado metodológico (escala intra-família):** o Qwen3-4B foi executado com `/no_think`
> (backend `hybrid_qwen`), enquanto o Qwen3-14B rodou com o raciocínio `<think>` gerado e
> depois removido (backend `hybrid_local`). O par 4 B → 14 B mistura, portanto, **escala +
> configuração de *thinking***; o salto no % aprovado é em parte atribuível ao *thinking*.

Ressalva de hardware: nenhum modelo ≥ 12 B em Q4 cabe inteiro na RTX 3050 6 GB (offload
parcial → inferência mais lenta); a geração usa temperatura 0,2 (variância entre execuções).
Como os geradores locais são auditados pelo Haiku (modelo distinto), seu % aprovado é uma
avaliação mais "limpa" que o 91,7% do `hybrid_haiku` (auto-auditado).

Os números dos temas IRR podem conter lacunas porque a tabela oficial não
apresenta uma sequência contínua. O recorte considera os primeiros 50 registros
identificados, e não os temas numerados estritamente de 1 a 50.

## Avaliação no corpus completo (899 vigentes)

Fase seguinte: avaliação sobre o **corpus completo de enunciados vigentes** do TST —
**899** (305 Súmulas + 384 OJs + 210 IRR), obtido removendo os cancelados do universo
extraído dos PDFs. É um **snapshot datado**: "vigentes" é um alvo móvel (a Resolução
225/2025 cancelou/alterou enunciados e o TST publica novos IRR continuamente), então os
números aproximam — e não cravam — os ~921 oficiais. Corpus em
`rag_data/processed/documentos_vigentes.parquet`; índices (BM25 + mpnet) em
`rag_data/indexes_vigentes/` (gerados por `05_build_indexes.py`).

Gold próprio em **`avaliacao/perguntas_avaliacao_899.csv`**: **100 perguntas** com
resposta de referência (40 Súmulas + 34 OJs + 20 teses de IRR + 6 negativas), ancoradas
nos enunciados vigentes e revisadas pelo grupo.

A configuração emprega o **chunking estrutural** (1 enunciado = 1 *chunk*) — a estratégia
**vencedora na fase de testes do corpus de 150** —, além de recuperação híbrida
(BM25 + mpnet via RRF), `top-k=5` e auditoria pelo Haiku; varia-se apenas o gerador.

### Gerador: Qwen3-4B (*thinking*)

| Configuração | ROUGE-L | BERTScore | % aprovado |
|---|---|---|---|
| Qwen3-4B (*thinking*), `top-k=5` | 0,294 | 0,711 | 63,0% |
| Qwen3-4B (*thinking*), `top-k=11` | 0,294 | 0,711 | 70,0% |

**Efeito do `top-k` (5 × 11):** ROUGE-L e BERTScore ficam **idênticos** (0,294 / 0,711) —
mais contexto não aproxima a resposta do *gold*; já o **% aprovado sobe (63% → 70%)**,
pois com mais trechos cresce a chance de o enunciado correto estar no contexto, tornando a
resposta mais fiel (ressalvas caíram de 12 para 6; reprovados de 25 para 24). O ganho de
fidelidade, porém, vem a custo alto de tempo/compute, e o gargalo segue sendo o gerador de
4 B — por isso o `top-k=5` é mantido como padrão e o ganho real deve vir da troca do gerador.

Reprodução (`top-k=11` usa `--top-k 11 --nctx 16384` para acomodar prompts maiores):

```powershell
python 08_evaluate.py --systems hybrid_local `
  --gguf "C:\LLMs\Qwen\Qwen3-4B-GGUF\Qwen3-4B-Q4_K_M.gguf" --nctx 8192 `
  --documents rag_data/processed/documentos_vigentes.parquet `
  --index-dir rag_data/indexes_vigentes `
  --questions avaliacao/perguntas_avaliacao_899.csv --label q4think_899 --audit
```

Leitura: as métricas caem em relação ao corpus de 150 (ROUGE-L 0,41 → 0,29; aprovado
65% → 63%), como esperado — recuperar o enunciado correto entre **899** candidatos
(`top-5`) é bem mais difícil que entre 150, sobretudo nas **OJs** (384 enunciados, muitos
processuais e semelhantes entre si; ROUGE-L ~0,25 por tipo). É a **linha de base** da fase
de corpus completo.

### Geradores locais no corpus completo (`top-k=5`)

| Gerador | ROUGE-L | BERTScore | % aprovado | Aprov./Ressalva/Reprov. |
|---|---|---|---|---|
| Qwen3-4B (*thinking*) | 0,294 | 0,711 | 63,0% | 63 / 12 / 25 |
| Qwen3-14B (*thinking*) | 0,347 | 0,734 | **90,0%** | 90 / 7 / 3 |
| Gemma-3-12B | 0,369 | 0,746 | 89,0% | 89 / 3 / 8 |
| **Mistral NeMo 12B** | **0,416** | **0,789** | 80,0% | 80 / 6 / 14 |

O **gerador é o principal determinante** também no corpus completo: o salto 4 B → classe
12–14 B é grande (fidelidade 63% → ~90%; reprovados de 25 para 3–8). O **Mistral NeMo 12B
lidera ROUGE-L e BERTScore** (0,416 / 0,789), seguido do Gemma-3-12B — reproduzindo o empate
técnico dessa dupla já observado na fase de 150. Os dois modelos de 12 B são **muito melhores
nas OJs** (ROUGE-L por tipo: NeMo 0,368 e Gemma 0,382, contra 0,316 do 14 B e 0,246 do 4 B),
justamente o tipo mais difícil. Em **fidelidade** (auditoria), porém, o Qwen3-14B e o Gemma
(~90%) superam o NeMo (80%): o NeMo gera respostas semanticamente mais próximas do *gold*, mas
é mais sujeito a ressalvas/reprovações. Confirma o achado da fase de 150. Os modelos de 12–14 B
Q4 (~7–8 GB) exigem *offload* parcial na RTX 3050 6 GB (`--ngl 16`–`24`), com inferência mais lenta.

### Efeito do `top-k` (5 × 11) no corpus de 899

| Gerador | `top-k` | ROUGE-L | BERTScore | % aprovado |
|---|---|---|---|---|
| Qwen3-4B (*thinking*) | 5 | 0,294 | 0,711 | 63,0% |
| Qwen3-4B (*thinking*) | 11 | 0,294 | 0,711 | 70,0% |
| Qwen3-14B (*thinking*) | 5 | 0,347 | 0,734 | 90,0% |
| Qwen3-14B (*thinking*) | 11 | 0,353 | 0,739 | 86,0% |
| Gemma-3-12B | 5 | 0,369 | 0,746 | 89,0% |
| **Gemma-3-12B** | **11** | **0,448** | **0,787** | **91,0%** |
| Mistral NeMo 12B | 5 | 0,416 | 0,789 | 80,0% |
| Mistral NeMo 12B | 11 | 0,435 | 0,800 | 83,0% |

Achado-chave: **o efeito do `top-k` depende da capacidade do gerador**.
- Nos modelos **Qwen** (4 B e 14 B), passar de `k=5` para `11` **não move ROUGE-L/BERTScore**
  (ruído) e o efeito na fidelidade é pequeno/inconsistente (4 B: 63% → 70%; 14 B: 90% → 86%).
- No **Gemma-3-12B**, o `k=11` **melhora as três métricas de forma nítida** (ROUGE-L 0,369 →
  **0,448**; BERTScore 0,746 → **0,787**; aprovado 89% → 91%) — súmulas chegam a 0,526 por tipo.
- No **Mistral NeMo 12B**, o `k=11` melhora as três métricas, mas **de forma modesta** (ROUGE-L
  0,416 → 0,435; BERTScore 0,789 → 0,800; aprovado 80% → 83%): o NeMo já tinha métricas altas
  em `k=5`, sobrando menos margem para o contexto extra render — um ganho decrescente.

Interpretação: um gerador mais forte e com bom aproveitamento de **contexto longo** (Gemma, e
em menor grau o NeMo) converte os trechos extras em respostas mais próximas do *gold*, enquanto
os Qwen só absorvem ruído. Ou seja, `top-k` **interage com o gerador** (assim como o *chunking*).
Recomendação: `top-k=5` como padrão econômico; **`top-k=11` compensa quando o gerador é forte**
(nítido no Gemma, marginal no NeMo), ao custo de mais tempo (*offload* parcial). *(Runs tolerantes
a falhas: `ERRO_AUDITORIA` eventual é contornado pelo retry/try-except sem derrubar a execução.)*

### Reranking (cross-encoder) no corpus de 899

Segunda etapa de recuperação: a busca híbrida traz um **pool maior** (`--pool 30`) e um
**cross-encoder** (`BAAI/bge-reranker-v2-m3`, que lê pergunta + enunciado *juntos*) reordena e
corta no `top-k`. Rodado no gerador mais forte (Gemma-3-12B), cruzando `top-k` × reranking:

| Gerador | Recuperação | top-k | ROUGE-L | BERTScore | % aprovado | OJs (ROUGE-L) |
|---|---|---|---|---|---|---|
| Gemma-3-12B | híbrida (RRF) | 5 | 0,369 | 0,746 | 89,0% | 0,382 |
| Gemma-3-12B | híbrida (RRF) | 11 | 0,448 | 0,787 | 91,0% | — |
| Gemma-3-12B | híbrida + rerank | 5 | 0,403 | 0,764 | **94,0%** | 0,401 |
| **Gemma-3-12B** | **híbrida + rerank** | **11** | **0,461** | **0,794** | 91,0% | **0,439** |

Dois efeitos distintos e combináveis:

1. **Reranking eleva a fidelidade.** Em `k=5`, o rerank sobe o % aprovado de 89% → **94%** (reprovados
   de 8 para 5): ao entregar trechos mais precisos, reduz a alucinação. É a maior **fidelidade** de
   todo o projeto, obtida com contexto *pequeno* — *precisão* da recuperação em vez de *volume*.
2. **`top-k` eleva as métricas semânticas.** Mais contexto (k=11) dá os melhores ROUGE-L/BERTScore.

A **combinação `rerank + k=11` é a melhor configuração geral** em ROUGE-L (**0,461**) e BERTScore
(**0,794**), e crava o **melhor resultado nas OJs** de todo o projeto (0,382 → 0,401 → **0,439**) — o
tipo-gargalo —, confirmando que o problema estava na **recuperação**, não no gerador. A fidelidade
fica em 91% (um pouco abaixo dos 94% do `rerank + k=5`): o contexto maior rende em semântica, mas a
precisão do `k=5` ainda é imbatível em evitar alucinação. Resumindo o *trade-off*: **`rerank + k=5`
para máxima fidelidade; `rerank + k=11` para máxima qualidade semântica.**

**Generaliza para outro gerador?** Repetindo a matriz `top-k` × `rerank` no Mistral NeMo 12B:

| Gerador | Recuperação | top-k | ROUGE-L | BERTScore | % aprovado | OJs (ROUGE-L) |
|---|---|---|---|---|---|---|
| Mistral NeMo 12B | híbrida (RRF) | 5 | 0,416 | 0,789 | 80,0% | 0,368 |
| Mistral NeMo 12B | híbrida (RRF) | 11 | 0,435 | 0,800 | 83,0% | 0,387 |
| Mistral NeMo 12B | híbrida + rerank | 5 | 0,425 | 0,798 | **87,0%** | 0,347 |
| **Mistral NeMo 12B** | **híbrida + rerank** | **11** | **0,446** | **0,806** | 84,0% | **0,401** |

O padrão do Gemma **se repete quase perfeitamente**:
- `rerank + k=11` é a melhor configuração **semântica** do NeMo (ROUGE-L **0,446** e BERTScore
  **0,806**, os maiores), e recupera as **OJs** para 0,401;
- `rerank + k=5` continua **campeão de fidelidade** (87%) — o `k` maior troca um pouco de fidelidade
  (84%) por mais qualidade semântica, exatamente como no Gemma.

Nos **dois geradores fortes em semântica** (Gemma e NeMo), o efeito mais marcante é a **fidelidade**:
o rerank a eleva — de forma especialmente nítida no NeMo em `k=5` (80% → **87%**, +7 pp), seu ponto
fraco. Ressalva pontual: no NeMo o rerank em `k=5` *derruba* as OJs (0,368 → 0,347), efeito que
**some ao usar `k=11`** (volta a 0,401); no Gemma as OJs já subiam em `k=5`. Entre os dois com
`rerank + k=11`, mantém-se o achado histórico: **Gemma lidera ROUGE-L/fidelidade/OJs (0,461 / 91% /
0,439); NeMo lidera BERTScore (0,806).**

**O contraexemplo (Qwen3-14B): quando o rerank não ajuda.** Repetindo o `rerank` em `k=5` no terceiro
gerador de topo:

| Gerador | Recuperação | top-k | ROUGE-L | BERTScore | % aprovado | OJs (ROUGE-L) |
|---|---|---|---|---|---|---|
| Qwen3-14B (*thinking*) | híbrida (RRF) | 5 | 0,347 | 0,734 | **90,0%** | 0,316 |
| Qwen3-14B (*thinking*) | híbrida (RRF) | 11 | 0,353 | 0,739 | 86,0% | — |
| Qwen3-14B (*thinking*) | híbrida + rerank | 5 | 0,348 | 0,733 | 86,0% | 0,303 |
| Qwen3-14B (*thinking*) | híbrida + rerank | 11 | 0,349 | 0,740 | 89,0% | 0,306 |

A matriz 2×2 completa é eloquente: a **semântica fica travada em ~0,35 (ROUGE-L) e ~0,74 (BERTScore)
nas quatro configurações** — **nem o rerank nem o `top-k` movem o Qwen**. A fidelidade oscila em
86–90% sem padrão claro (ruído). Como o contexto recuperado/reranqueado é o mesmo entregue ao
Gemma/NeMo, a diferença está **exclusivamente no gerador**. Isso **reforça o achado central**: o
gerador medeia tudo. O Qwen3-14B (*thinking*) é conservador e fiel, mas **não converte melhor
recuperação em melhor resposta** — exatamente o comportamento já visto no estudo de `top-k` (os Qwen
só "absorvem" contexto extra, sem ganho). É o **gerador que define o teto de qualidade**.

**Conclusão geral do reranking:** o ganho **não é universal** — beneficia os geradores que *aproveitam*
a recuperação (Gemma, NeMo), com efeito forte sobre a **fidelidade**, e é **neutro-a-negativo** no
Qwen3-14B. O ganho semântico, quando existe, é **dependente do gerador e do `top-k`**. Em uma frase:
**o reranking melhora a recuperação, mas só um gerador capaz transforma isso em qualidade.**

> Nota de dados: 2 registros tinham erro de extração (SÚMULA 463 e OJ-SDC-38 absorveram o restante
> do PDF). O enunciado real está no início; o `build_context` passou a **truncar cada trecho em
> 8.000 chars** — preserva todos os 899 enunciados legítimos (o maior tem 8.326) e só poda esses
> outliers, evitando estourar o contexto do gerador. As *embeddings* não foram afetadas (o encoder
> já truncava em 512 tokens).

Próximos passos: redação do artigo (formato SBC) com o conjunto de resultados já consolidado.
