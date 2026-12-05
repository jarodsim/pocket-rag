# Pocket RAG

[English](README.md) | Português (BR)

Sistema RAG (Retrieval-Augmented Generation) local-first para documentos Markdown, construído com LangChain, FastAPI, FAISS, Okapi BM25, NVIDIA AI Endpoints (embeddings e reranking), Cloudflare Workers AI (geração de respostas) e FastMCP.

Arquivos Markdown em `docs/` são indexados incrementalmente em snapshots versionados do FAISS. Tanto a API HTTP quanto o servidor MCP recarregam automaticamente a geração ativa do índice nas consultas seguintes, sem necessidade de reinício. Um worker opcional somente leitura (`trilium-sync`) espelha notas marcadas do Trilium Notes em `docs/trilium/` e aciona a ingestão incremental.

## Arquitetura

Todos os serviços rodam dentro de contêineres construídos a partir da mesma imagem e compartilham quatro volumes nomeados gerenciados pelo Docker (`rag_docs`, `rag_faiss_index`, `rag_metrics`, `rag_runtime`) por padrão — nenhum diretório do host é montado a menos que você sobrescreva explicitamente no `.env`. Escritas são coordenadas via locks de arquivo cooperativos. Nem o `mcp-server` nem o `trilium-sync` chamam a `rag-api` via HTTP; cada contêiner opera diretamente sobre o núcleo Python `app/` e os volumes compartilhados.

```mermaid
flowchart LR
    subgraph Sources["Origens de Documentos"]
        Manual["Uploads Web UI / API / MCP<br/>(ou bind mount opcional do host)"]
        Trilium["Trilium Notes<br/>(ETAPI somente leitura)"]
    end

    subgraph Workers["Contêineres de Ingestão e Sincronização"]
        TSync["trilium-sync<br/>(profile: trilium)"]
        Ingest["app.ingest<br/>(CLI no contêiner / API / MCP / Sync)"]
    end

    subgraph Storage["Volumes Nomeados Compartilhados (ou Overrides do Host)"]
        Docs["rag_docs → /app/docs<br/>(incl. docs/trilium/)"]
        Index["rag_faiss_index → /app/faiss_index<br/>CURRENT + generations/"]
        Runtime["rag_runtime → /app/rag_runtime<br/>faiss_cache/, locks, trilium.json"]
        Metrics["rag_metrics → /app/metrics<br/>metrics.db (SQLite WAL)"]
    end

    subgraph Serving["Interfaces de Consulta e Gestão"]
        API["rag-api (FastAPI :5100)<br/>API REST, Chat UI (/), Dashboard (/dashboard)"]
        MCP["mcp-server (FastMCP)<br/>stdio ou HTTP :8000/mcp (profile: mcp)"]
    end

    subgraph Providers["Provedores Externos de IA"]
        Nvidia["NVIDIA AI Endpoints<br/>Embeddings + Reranker"]
        CF["Cloudflare Workers AI<br/>LLM de Chat"]
    end

    Trilium -->|"GET /etapi (ragSource)"| TSync
    TSync -->|"grava espelho"| Docs
    TSync -->|"aciona"| Ingest
    Manual --> Docs
    Docs --> Ingest
    Ingest -->|"embeddings em lote"| Nvidia
    Ingest -->|"snapshot atômico + CURRENT"| Index
    Ingest -->|"invalida cache + locks"| Runtime

    API -->|"lê CURRENT + BM25"| Index
    API -->|"lê/grava cache semântico"| Runtime
    API -->|"grava métricas assíncronas"| Metrics
    API -->|"importa / remove / ingere"| Ingest

    MCP -->|"lê CURRENT + BM25"| Index
    MCP -->|"lê/grava cache semântico"| Runtime
    MCP -->|"lê métricas"| Metrics
    MCP -->|"importa / remove / ingere"| Ingest

    API -->|"embed da consulta + rerank"| Nvidia
    API -->|"chat completion"| CF
    MCP -->|"embed da consulta + rerank"| Nvidia
    MCP -->|"chat completion"| CF
```

### Serviços de Runtime

| Serviço | Profile Compose | Interface Padrão | Papel |
| :--- | :--- | :--- | :--- |
| `rag-api` | *(padrão)* | `http://localhost:5100` | Servidor FastAPI, interface web de chat e documentos (`/`) e dashboard de métricas (`/dashboard`). |
| `mcp-server` | `mcp` | `http://localhost:8000/mcp` (ou `stdio` local) | Servidor FastMCP com tools de busca RAG, gestão de documentos, configuração, cache e métricas. |
| `trilium-sync` | `trilium` | *(nenhuma)* | Worker de polling somente leitura na ETAPI do Trilium que espelha notas marcadas em `docs/trilium/` e executa a ingestão incremental. |

## Componentes Principais

### 1. Ingestão Incremental e Armazenamento Versionado (`app/ingest.py`, `app/storage.py`)

- **Detecção de alterações**: Varre `docs/**/*.md` e compara o hash SHA-256 e a versão do chunker (`md-header-v1` + `CHUNK_SIZE` e `CHUNK_OVERLAP`) de cada arquivo com o `registry.json` da geração ativa. Apenas arquivos novos, modificados ou inconsistentes são re-embeddados.
- **Chunking de Markdown**: Divide documentos por títulos (`#` até `####`) via `MarkdownHeaderTextSplitter` e aplica `RecursiveCharacterTextSplitter` (padrão: `800` caracteres, `100` de sobreposição). Cada trecho preserva o caminho da seção (`[H1 > H2 > ...]`) no texto e nos metadados.
- **Embeddings em lote com resiliência**: Gera vetores em lotes (padrão `50` chunks) com retry, backoff exponencial, jitter e suporte a `Retry-After` para falhas transitórias e limites HTTP `429`.
- **Gerações atômicas**: Grava cada atualização em `faiss_index/generations/<uuid>/`, valida o índice FAISS e o `registry.json`, registra `pending_cache.json`, atualiza `PREVIOUS` e troca `CURRENT` atomicamente. Se `CURRENT` falhar ao carregar em uma execução posterior, a ingestão faz rollback para `PREVIOUS`. Gerações além de `CURRENT` e `PREVIOUS` são removidas automaticamente.
- **Importação em lote**: Aceita uploads `.md`, `.markdown` e `.zip` (limites: `25 MB` por arquivo, `100 MB` no total, `500` arquivos por ZIP) com proteção contra path traversal.

### 2. Busca Híbrida, Reranking e Geração (`app/retriever.py`, `app/rag.py`)

- **Recarregamento sob demanda**: `VersionedRetriever` lê `faiss_index/CURRENT` a cada requisição e recarrega o índice FAISS junto a um índice Okapi BM25 em memória sempre que a geração ativa muda.
- **Busca híbrida (RRF)**: Combina busca vetorial (FAISS) e lexical (BM25 com normalização de acentos, quebra de `snake_case` e stopwords em português) via Reciprocal Rank Fusion (`HYBRID_SEARCH_K=10`, `RRF_K=60`).
- **Reranking**: Reordena os candidatos com NVIDIA Retrieval Reranker usando `RERANK_MODEL` do `.env` (padrão `RERANK_TOP_N=5`, `RERANK_SCORE_THRESHOLD=-1.0`). Se `RERANK_MODEL` estiver vazio ou ocorrer erro, mantém a ordenação RRF.
- **Geração ancorada no contexto**: Ordena os trechos finais mitigando o efeito *lost-in-the-middle* (`[1º, 3º, 5º, ..., 4º, 2º]`) e gera respostas estritamente a partir do contexto via Cloudflare Workers AI usando `CHAT_MODEL` do `.env` (padrão `CHAT_TEMPERATURE=0.1`, `CHAT_MAX_TOKENS=2048`). Se a geração mudar durante a resposta, a consulta tenta novamente contra o novo snapshot.

### 3. Cache Semântico Associado à Geração (`app/cache.py`)

- Armazena embeddings de perguntas anteriores, respostas, arquivos citados e `sources_ids` dos chunks em um índice FAISS próprio em `rag_runtime/faiss_cache/`.
- Um *cache hit* exige mesma `generation` do índice ativo, TTL válido (`CACHE_TTL_SECONDS=3600`) e distância L2 dentro de `CACHE_DISTANCE_THRESHOLD` (`0.70`).
- Atende leituras em memória e persiste alterações em lote no disco (`CACHE_FLUSH_BATCH_SIZE=10` ou `CACHE_FLUSH_INTERVAL=30` s) com troca atômica de diretório protegida por `rag_runtime/cache.lock`.
- Após cada commit do índice, `pending_cache.json` invalida seletivamente entradas que dependem de chunks alterados ou removidos, ou descarta o cache completo em reconstruções integrais.

### 4. API HTTP, Interface Web e Métricas (`app/main.py`, `app/api_auth.py`, `app/metrics.py`, `app/static/`)

- **Bind seguro por padrão**: no Docker Compose, a porta `5100` fica vinculada apenas a `127.0.0.1` (`${API_BIND_HOST:-127.0.0.1}:5100:5100`). Defina `API_BIND_HOST=0.0.0.0` no `.env` somente em rede confiável ou atrás de proxy reverso com TLS e autenticação habilitada.
- **Autenticação Bearer opcional (`.env.api`)**: copie `.env.api.example` para `.env.api` (carregado apenas pela `rag-api`) e defina `API_TOKEN` (*admin*, leitura e escrita total incluindo endpoints destrutivos) e/ou `API_READONLY_TOKEN` (*somente leitura*, libera `GET /config`, `GET /documents*`, `GET /metrics/*`, `POST /query`; bloqueia mutações com `403`). Defina `API_REQUIRE_AUTH=true` para modo fail-closed na inicialização caso nenhum token esteja configurado. Com autenticação ativa, `GET /`, `GET /dashboard` e `GET /health` permanecem acessíveis para a interface web carregar e solicitar o Bearer token (armazenado em `sessionStorage`).
- **Interface Web**: Chat interativo, diagnóstico por consulta, ajustes em runtime e gerenciador de documentos em `http://localhost:5100/`.
- **Dashboard de Métricas**: Percentis de latência (`p50`, `p95`, `max`), taxa de acerto do cache, consultas mais lentas e histórico de configuração em `http://localhost:5100/dashboard`.
- **Métricas em SQLite WAL**: Eventos gravados de forma assíncrona em lote em `metrics/metrics.db` (fora de `faiss_index/` e `faiss_cache/`, preservando o histórico em reconstruções). O texto da pergunta nunca é salvo — apenas um hash SHA-256 normalizado de 16 caracteres (`q_hash`). Retenção padrão de `90` dias.

| Endpoint | Método | Descrição |
| :--- | :--- | :--- |
| `/`, `/dashboard` | `GET` | Interface web de chat/documentos e dashboard de métricas. |
| `/query` | `POST` | Executa consulta RAG (`{"question": "...", "config": {...}}`). |
| `/health` | `GET` | Geração ativa, total de vetores, entradas em cache e quantidade de documentos. |
| `/documents` | `GET`, `DELETE` | Lista documentos Markdown indexados ou remove arquivo/pasta e reingere. |
| `/documents/content` | `GET` | Lê o conteúdo bruto de um arquivo Markdown (`?path=...`). |
| `/documents/import` | `POST` | Envia arquivos `.md`/`.markdown`/`.zip` com opção `auto_ingest`. |
| `/ingest` | `POST` | Aciona a ingestão incremental (com atualizações opcionais de configuração). |
| `/config`, `/config/reset`, `/config/save-env` | `GET`, `PUT`, `POST` | Consulta, atualiza, reseta ou persiste parâmetros de runtime. |
| `/cache/clear` | `POST` | Limpa completamente o cache semântico. |
| `/metrics/summary`, `/metrics/timeseries` | `GET` | Consulta métricas (`?range=1h\|6h\|24h\|7d\|30d\|90d\|all`). |

### 5. Servidor MCP (`mcp_server.py`, `app/mcp_auth.py`)

O servidor MCP (`pocket-rag`, construído com FastMCP) expõe o sistema RAG diretamente a agentes de IA e clientes MCP via `stdio` ou Streamable HTTP.

#### Autenticação e Autorização (Transporte HTTP)

Os transportes HTTP (`http`, `streamable-http`, `sse`) operam em modo **fail-closed por padrão** e exigem o header RFC 6750 `Authorization: Bearer <token>` validado em tempo constante (`hmac.compare_digest`):

- **`MCP_API_TOKEN`** (*admin*): acesso completo de leitura e escrita (inclui importação/remoção de documentos, ingestão, alterações de configuração e invalidação de cache).
- **`MCP_READONLY_TOKEN`** (*somente leitura*, opcional): acesso a busca, QA, listagem/leitura de documentos, saúde, métricas, leitura de configuração, resources e prompts; chamadas a tools de escrita retornam `PermissionError`.
- **Inicialização fail-closed**: o servidor recusa iniciar em modo HTTP sem pelo menos um token configurado (para testes locais isolados sem token, é preciso definir explicitamente `MCP_ALLOW_UNAUTHENTICATED=true`).
- **Bind seguro por padrão e isolamento de segredos**: no Docker Compose, a porta `8000` fica vinculada apenas a `127.0.0.1` (`${MCP_BIND_HOST:-127.0.0.1}:8000:8000`) e o arquivo `.env.mcp` é carregado exclusivamente no `mcp-server` (assim `rag-api` e `trilium-sync` nunca recebem tokens do MCP). Use `MCP_BIND_HOST=0.0.0.0` no `.env` somente em rede confiável ou atrás de proxy reverso com TLS e tokens fortes.
- **Transporte `stdio`**: roda localmente sem exigir tokens HTTP.

#### Execução do Servidor MCP

- **Em contêiner via HTTP (recomendado, profile `mcp`)** — escuta em `http://127.0.0.1:8000/mcp`:

  1. Copie `.env.mcp.example` para `.env.mcp` e defina `MCP_API_TOKEN` (e opcionalmente `MCP_READONLY_TOKEN`) — por exemplo, gere com `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Mantenha os tokens do MCP fora do `.env` e do Git.
  2. Suba o contêiner:

     ```bash
     docker compose --profile mcp up -d --build mcp-server
     ```

  Compartilha os mesmos volumes Docker e locks da `rag-api` e do `trilium-sync`. É possível combinar profiles (`docker compose --profile trilium --profile mcp up -d --build`).

- **Em contêiner via `stdio`** (quando o cliente MCP exige `stdio` mantendo os dados nos volumes Docker):

  ```bash
  docker compose --profile mcp run --rm -i -e MCP_TRANSPORT=stdio mcp-server python mcp_server.py
  ```

- **Local no host via `stdio` (opcional)** — sem `MCP_TRANSPORT`, `python mcp_server.py` roda diretamente no host. Use em conjunto com o Compose apenas se todos os volumes estiverem mapeados para pastas do host no `.env` e com os paths de runtime configurados (veja [Armazenamento, Volumes e Overrides do Host](#armazenamento-volumes-e-overrides-do-host)).

> [!NOTE]
> Alterações de configuração em runtime (`set_config`, `reset_config`, `save_config`, `PUT /config`, `POST /config/reset`, `POST /config/save-env`) persistem overrides de forma atômica no arquivo compartilhado `rag_runtime/runtime_config.json` (`RUNTIME_CONFIG_PATH`) dentro do volume `rag_runtime`, sendo recarregadas automaticamente por mtime/inode entre `rag-api`, `mcp-server` e `trilium-sync` e preservadas após rebuilds.

#### Exemplo de Configuração em Clientes MCP

**Transporte HTTP (profile `mcp` no Docker Compose com Bearer token):**

```json
{
  "mcpServers": {
    "pocket-rag": {
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {
        "Authorization": "Bearer <MCP_API_TOKEN ou MCP_READONLY_TOKEN>"
      }
    }
  }
}
```

**Transporte `stdio` em contêiner:**

```json
{
  "mcpServers": {
    "pocket-rag": {
      "command": "docker",
      "args": [
        "compose",
        "--profile", "mcp",
        "run", "--rm", "-i",
        "-e", "MCP_TRANSPORT=stdio",
        "mcp-server",
        "python", "mcp_server.py"
      ],
      "cwd": "/caminho/absoluto/para/pocket-rag"
    }
  }
}
```

#### Tools, Resources e Prompts Disponíveis no MCP

Cada tool declara *MCP Tool Annotations* (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) para que clientes MCP diferenciem leituras seguras de operações de escrita ou destrutivas.

| Categoria | Nome | Permissão | Descrição |
| :--- | :--- | :--- | :--- |
| **Busca e QA** | `query_rag` | `readonly` / `admin` | Pipeline completo (cache → busca híbrida → rerank → resposta do LLM + fontes). Aceita `config_overrides` e `debug`. |
| **Busca e QA** | `search_chunks` | `readonly` / `admin` | Busca direta em FAISS/BM25 retornando trechos originais **sem** chamar o LLM de resposta. Mais rápido e econômico para pesquisa por agentes. |
| **Documentos** | `list_documents`, `get_document_content` | `readonly` / `admin` | Lista arquivos/status ou lê o conteúdo Markdown bruto de um `path` relativo em `docs/`. |
| **Documentos** | `import_documents`, `delete_document`, `trigger_ingest` | `admin` | Importa arquivos `.md`/`.zip` em base64, remove arquivos/pastas com reingestão ou aciona a ingestão incremental. |
| **Configuração** | `get_config`, `get_valid_config_keys` | `readonly` / `admin` | Consulta configuração atual, padrões, chaves válidas e status do sistema. |
| **Configuração** | `set_config`, `reset_config`, `save_config` | `admin` | Atualiza, reseta ou salva chaves de configuração de runtime. |
| **Cache e Saúde** | `health_check`, `get_metrics_summary` | `readonly` / `admin` | Verifica status do índice/cache e consulta métricas de performance. |
| **Cache e Saúde** | `clear_semantic_cache`, `invalidate_cache_sources` | `admin` | Limpa o cache semântico ou invalida seletivamente entradas por IDs de chunks. |
| **Resources** | `pocket-rag://config`, `pocket-rag://documents`, `pocket-rag://health` | `readonly` / `admin` | Recursos MCP somente leitura para descoberta de configuração, documentos e saúde do sistema. |
| **Prompt** | `rag_query_prompt` | `readonly` / `admin` | Template de prompt para consultar o sistema RAG com fontes citadas. |

#### Busca Direta no Índice (`search_chunks`)

Use `search_chunks` quando o agente precisar ler os trechos originais indexados sem acionar o LLM de resposta (use `query_rag` para resposta sintetizada ou `get_document_content` para ler o arquivo completo).

| Parâmetro | Padrão | Descrição |
| :--- | :--- | :--- |
| `query` | *(obrigatório)* | Texto de busca. |
| `k` | `8` | Quantidade de trechos retornados (`1`–`50`). |
| `mode` | `"hybrid"` | `"hybrid"` (FAISS + BM25 via RRF), `"vector"` (somente FAISS) ou `"keyword"` (somente BM25; não gera embedding). |
| `rerank` | `false` | Aplica o reranker da NVIDIA aos trechos retornados (adiciona latência). |
| `source` | `null` | Filtro opcional por substring (case-insensitive) no caminho do arquivo de origem. |
| `max_chars` | `1500` | Trunca o texto de cada trecho a esse limite (`0` retorna o trecho inteiro). |

### 6. Sincronização Opcional Trilium Notes → RAG (`app/trilium_client.py`, `app/trilium_sync.py`)

**Não está ativada por padrão.** O serviço `trilium-sync` só roda com o profile `trilium`, sem porta publicada e sem dependência HTTP da `rag-api`.

#### Como Funciona

1. **Snapshot somente leitura via ETAPI**: Consulta o Trilium usando apenas requisições `GET` (sem redirecionamentos e com validação estrita de MIME, UTF-8 e tamanho de resposta).
2. **Seleção por label**: Seleciona notas com a label configurada (`ragSource` por padrão), seja **própria** (`OWNED`) ou **herdada** (`INHERITED`) de uma nota pai com label herdável. Cada nota filha elegível é espelhada com seu próprio `noteId` e conteúdo.
3. **Filtragem e conversão de conteúdo**:
   - **Incluídos**: Notas `text` (`text/html`, `text/markdown`, `text/plain`) e notas `code` (`text/markdown`, `text/plain`). Notas HTML têm tags `<script>`, `<style>` e `<img>` removidas antes da conversão para Markdown.
   - **Excluídos**: Notas protegidas, notas arquivadas, tipos não suportados, anexos, PDFs, imagens e links externos.
4. **Verificação de consistência**: Reconsulta os metadados da ETAPI após baixar todos os conteúdos. Se os metadados mudarem durante o snapshot ou se o limite (`TRILIUM_MAX_NOTES`, padrão `10000`) for atingido, o ciclo é abortado sem gravar nada.
5. **Espelho e ingestão incremental**: Grava cada nota em `docs/trilium/<noteId>.md` sob os locks `rag_runtime/trilium-sync.lock` e `rag_runtime/ingest.lock`, atualiza o manifesto/diário (`rag_runtime/trilium.json`) e aciona a ingestão incremental.
   - Títulos e localização na árvore podem mudar sem alterar a identidade (`noteId`).
   - Retirar a label remove a nota do espelho e do índice ativo, **nunca** a nota original no Trilium.
   - A `rag-api` e o `mcp-server` passam a enxergar a nova geração na próxima consulta, sem reinício.

#### Garantias de Confiabilidade e Segurança

- **Comportamento fail-closed**: Erro de ETAPI, resposta incompleta, manifesto corrompido, presença de symlinks nos caminhos gerenciados, colisão com arquivos manuais em `docs/trilium/` ou mudança de `TRILIUM_URL`/`TRILIUM_LABEL` interrompem o ciclo em vez de interpretar a origem como vazia e apagar documentos.
- **Recuperação por diário (journal)**: Interrupções no meio do ciclo podem deixar `docs/trilium/` à frente do índice (`pending: true`); o próximo ciclo tenta recuperar a ingestão automaticamente. **Não remova `rag_runtime/trilium.json`** para contornar erros — isso perde o registro de propriedade dos arquivos.
- **Consistência eventual**: Falhas remotas mantêm o último índice válido disponível, mas não garantem frescor. O polling é eventualmente consistente, não transacional.
- **Exposição de dados e gestão de segredos**:
  - Antes de executar qualquer ciclo de escrita, confirme URL/versão e limite da ETAPI, rede Docker e notas autorizadas.
  - Uma label herdável em um pai pode selecionar muitas filhas de uma vez: revise todos os IDs exibidos pela simulação (`--dry-run`) antes de ativar a sincronização real.
  - Provedores externos de embeddings e chat recebem o texto das notas selecionadas. Uma exclusão do índice ativo não garante expurgo de snapshots anteriores, cache semântico ou backups.
  - Mantenha `TRILIUM_TOKEN` **somente** em `.env.trilium` (nunca em `.env` nem no Git). Mesmo um cliente que só emite `GET` pode carregar um token com permissões mais amplas na instalação.

#### Passo a Passo para Ativação do Trilium

1. Copie `.env.trilium.example` para `.env.trilium` e preencha `TRILIUM_URL` (URL base acessível pelo contêiner, sem `/etapi`) e `TRILIUM_TOKEN`. Padrões: label `ragSource`, intervalo `300` s após o ciclo anterior, timeout `30` s, teto `10000` notas, estado em `rag_runtime/trilium.json`, lock em `rag_runtime/trilium-sync.lock`.
2. Valide a configuração do Compose sem expor segredos no terminal:

   ```bash
   docker compose --profile trilium config --quiet
   ```

3. Execute uma **simulação somente leitura** antes de qualquer escrita:

   ```bash
   docker compose --profile trilium run --rm trilium-sync \
     python -m app.trilium_sync --once --dry-run
   ```

4. Revise todos os IDs exibidos na simulação. Após autorizar sua nota de teste, rode um ciclo único real:

   ```bash
   docker compose --profile trilium run --rm trilium-sync \
     python -m app.trilium_sync --once
   ```

   Repita sem alterações (confirmando ausência de nova ingestão) e teste uma edição seguida pela retirada da label da nota de teste.
5. Somente após validar o fluxo de ciclo único, ative o polling em segundo plano:

   ```bash
   docker compose --profile trilium up -d --build
   docker compose --profile trilium ps
   docker compose logs trilium-sync
   ```

   *(Esses comandos são instruções para ativação posterior, não uma indicação de que este repositório já esteja sincronizando uma instalação real.)*
6. Para desativar a sincronização sem parar a API nem remover notas já espelhadas:

   ```bash
   docker compose --profile trilium stop trilium-sync
   ```

### Log de Operações (Append-Only e Auditável)

Todas as operações realizadas via **MCP** (ferramentas, recursos e tentativas de autenticação negadas), **API HTTP** (consultas, documentos, configuração, cache, ingestão e falhas `401`/`403`), **Sincronização Trilium** (`trilium-sync`) e **Ingestão CLI** (`python -m app.ingest`) são gravadas em `audit_logs/operations.jsonl` (`AUDIT_LOG_PATH`, volume dedicado `rag_audit_logs` compartilhado entre os serviços).

- **Somente escrita (append-only):** o módulo `app/audit_log.py` abre o arquivo estritamente com `O_APPEND` (+ `O_NOFOLLOW`) e `fsync` sob `FileLock`. Não existe nenhuma operação de exclusão, limpeza, truncamento ou edição na API, no código ou no servidor MCP.
- **Não exposto ao MCP:** nenhuma ferramenta ou recurso MCP lê ou manipula o log de auditoria, evitando que agentes de IA inspecionem ou alterem a trilha de auditoria.
- **Imutabilidade em tempo de execução:** `AUDIT_LOG_ENABLED` e `AUDIT_LOG_PATH` são definidos apenas na inicialização do processo e não podem ser alterados via `/config` ou `set_config`.
- **Integridade com cadeia SHA-256:** cada entrada possui sequência monotônica (`seq`), hash da entrada anterior (`prev_hash`) e seu próprio digest (`entry_hash`). Qualquer edição, remoção ou reordenação externa é detectada na verificação.
- **Privacidade:** segredos, tokens Bearer e conteúdos base64/brutos nunca são gravados; perguntas e buscas são registradas apenas por hash normalizado (`q_hash`) e tamanho (`q_len`).
- **Consulta e verificação (somente leitura):**
  - Endpoints HTTP (exigem `API_TOKEN` de administrador quando a autenticação da API está ativa): `GET /audit` (filtros por `source`, `status`, `action`, `actor_role`, `range`, `search`, `limit`, `offset`) e `GET /audit/verify`.
  - Interface web: seção **Log de operações (append-only)** integrada em `/dashboard`.
  - CLI:
    ```bash
    python -m app.audit_log verify
    python -m app.audit_log list --source mcp --limit 50
    ```
- **Proteção opcional no nível do kernel Linux (`chattr +a`):** ao usar bind mount no host (`AUDIT_LOG_VOLUME=./audit_logs`), é possível aplicar o atributo append-only do sistema de arquivos em `operations.jsonl` (mantendo o lock `.operations.lock` separado e gravável):
  ```bash
  sudo chattr +a ./audit_logs/operations.jsonl
  ```

## Uso Básico (Sem Trilium)

1. Copie `.env.example` para `.env`, preencha as credenciais dos provedores (`NVIDIA_API_KEY`, `CF_ACCOUNT_ID`, `CF_AI_API_TOKEN`) e revise ou ajuste os modelos iniciais (`EMBEDDING_MODEL`, `CHAT_MODEL`, `RERANK_MODEL`). **Não** coloque `TRILIUM_TOKEN` nesse arquivo.
2. Construa e suba a API (`http://localhost:5100`):

   ```bash
   docker compose up -d --build
   ```

   *(Para subir também o servidor MCP em contêiner, rode `docker compose --profile mcp up -d --build`.)*
3. Adicione documentos Markdown por qualquer uma das opções:
   - **Interface Web**: acesse `http://localhost:5100/` e envie arquivos `.md` ou `.zip` (ingeridos automaticamente no volume Docker `rag_docs`).
   - **API HTTP / MCP**: use `POST /documents/import` ou a tool MCP `import_documents`.
   - **Pasta do host (opcional)**: defina `DOCS_VOLUME=./docs` (ou um caminho absoluto) no `.env`, coloque os arquivos `.md` lá, recrie os contêineres e execute:

     ```bash
     docker compose run --rm rag-api python -m app.ingest
     ```

4. Consulte a API:

   ```bash
   curl -X POST http://localhost:5100/query \
     -H 'Content-Type: application/json' \
     -d '{"question":"Qual é a política de reembolso?"}'
   ```

5. Acesse a interface web em `http://localhost:5100/` ou o dashboard de métricas em `http://localhost:5100/dashboard`.

## Armazenamento, Volumes e Overrides do Host

Por padrão, todos os serviços (`rag-api`, `trilium-sync`, `mcp-server`) rodam integralmente a partir da imagem construída e compartilham quatro volumes nomeados gerenciados pelo Docker:

| Variável de Override | Volume Nomeado Padrão | Ponto de Montagem | Conteúdo |
| :--- | :--- | :--- | :--- |
| `DOCS_VOLUME` | `rag_docs` | `/app/docs` | Documentos Markdown (incluindo `docs/trilium/`). |
| `FAISS_INDEX_VOLUME` | `rag_faiss_index` | `/app/faiss_index` | Snapshots versionados do FAISS (`generations/`, `CURRENT`, `PREVIOUS`). |
| `METRICS_VOLUME` | `rag_metrics` | `/app/metrics` | Métricas de performance em SQLite WAL (`metrics.db`). |
| `RUNTIME_VOLUME` | `rag_runtime` | `/app/rag_runtime` | Cache semântico (`faiss_cache/`), locks (`ingest.lock`, `cache.lock`, `trilium-sync.lock`) e `trilium.json`. |

### Montando Diretórios do Host (Opcional)

Para ler ou armazenar qualquer um desses diretórios no host em vez de um volume Docker, defina a variável correspondente no `.env` usando um caminho relativo iniciado por `./` ou um caminho absoluto iniciado por `/` (a substituição vale automaticamente para todos os três serviços, evitando divergências):

```dotenv
DOCS_VOLUME=./docs
# Ou caminho absoluto:
# DOCS_VOLUME=/caminho/no/host/docs
```

Em seguida, recrie os contêineres (`docker compose up -d`).

### Regras Operacionais e de Locking

- Mantenha **`/app/rag_runtime`** montado como um único volume pai. **Não** monte `/app/rag_runtime/faiss_cache` nem arquivos de lock individualmente como volumes separados: o diretório do cache semântico é renomeado atomicamente.
- O cache antigo isolado em `faiss_cache/` pode ser descartado (nunca copie um cache em uso). Preserve `faiss_index/` e seus snapshots.
- **Não** use symlinks no diretório gerenciado `docs/trilium/` nem em seus arquivos.
- Locks de arquivo coordenam apenas processos no mesmo host/daemon Docker; não coordenam hosts independentes.
- **Execução local fora do Docker**: se você rodar processos Python diretamente no host contra o mesmo índice do Compose, mapeie todos os quatro volumes para pastas do host (`DOCS_VOLUME=./docs`, `FAISS_INDEX_VOLUME=./faiss_index`, `METRICS_VOLUME=./metrics`, `RUNTIME_VOLUME=./rag_runtime`), crie `rag_runtime/` antes e configure no `.env`:

  ```dotenv
  CACHE_PATH=rag_runtime/faiss_cache
  CACHE_LOCK_PATH=rag_runtime/cache.lock
  LOCK_PATH=rag_runtime/ingest.lock
  METRICS_PATH=metrics
  ```

  Sem overrides, processos locais preservam os padrões legados (`faiss_cache/`, `.faiss_cache.lock`, `.ingest.lock`). Nunca inicie dois escritores apontando para o mesmo índice com arquivos de lock diferentes. Para rodar `python -m app.trilium_sync` localmente fora do Docker, exporte também as variáveis de `.env.trilium` no ambiente do processo (a CLI não carrega `.env.trilium` automaticamente).

## Principais Variáveis de Ambiente

### Credenciais dos Provedores e Modelos Iniciais (`.env`)

| Variável | Obrigatória | Descrição |
| :--- | :--- | :--- |
| `NVIDIA_API_KEY` | Sim | Chave da API NVIDIA AI Endpoints (embeddings e reranking). |
| `CF_ACCOUNT_ID` | Sim | ID da conta Cloudflare para Workers AI. |
| `CF_AI_API_TOKEN` | Sim | Token da API Cloudflare Workers AI. |
| `EMBEDDING_MODEL` | Sim | Modelo inicial de embeddings NVIDIA (ex.: `nvidia/nemotron-3-embed-1b` no `.env.example`). |
| `CHAT_MODEL` | Sim | Modelo inicial de chat no Cloudflare Workers AI (ex.: `@cf/mistralai/mistral-small-3.1-24b-instruct` no `.env.example`). |
| `RERANK_MODEL` | Não | Modelo inicial de reranking NVIDIA (ex.: `nvidia/nemotron-3.5-rerank-8b` no `.env.example`; vazio desativa o reranking). |
| `RERANK_BASE_URL` | Quando usa rerank | URL base do endpoint de reranking NVIDIA (`https://ai.api.nvidia.com/v1/retrieval` no `.env.example`). |

### Padrões de Runtime e Ajuste (`.env` — carregados do `.env`, sobrescrevíveis via API/MCP)

Todos os padrões de runtime, recuperação, chunking, cache e métricas ficam definidos no `.env` (a partir do `.env.example`) em vez de hardcoded no código.

| Variável | Padrão no `.env.example` | Descrição |
| :--- | :--- | :--- |
| `CHAT_TEMPERATURE` | `0.1` | Temperatura de geração do LLM (`0.0`–`2.0`). |
| `CHAT_MAX_TOKENS` | `2048` | Máximo de tokens gerados pelo Cloudflare Workers AI (`1`–`32768`, ex.: `1024` ou `2048`). |
| `RAG_LANGUAGE` | `pt` | Idioma do prompt e fallbacks: `pt`, `en` ou `auto` (responde no mesmo idioma da pergunta). |
| `RAG_PROMPT_TEMPLATE` | *(vazio)* | Template customizado opcional de prompt (deve conter `{context}` e `{question}`). |
| `BM25_STOPWORDS` | `auto` | Stopwords do BM25: `auto` (acompanha `RAG_LANGUAGE`, usando `pt+en` em `auto`), `pt`, `en`, `pt,en` ou `none`. |
| `RERANK_TOP_N` | `5` | Máximo de chunks mantidos após o reranking. |
| `RERANK_SCORE_THRESHOLD` | `-1.0` | Pontuação mínima (logit) no reranker. |
| `HYBRID_SEARCH_K` | `10` | Candidatos buscados em FAISS e BM25 antes da fusão RRF. |
| `RRF_K` | `60` | Constante de Reciprocal Rank Fusion. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `100` | Tamanho e sobreposição dos chunks em caracteres. |
| `CACHE_ENABLED` | `true` | Ativa ou desativa o cache semântico. |
| `CACHE_DISTANCE_THRESHOLD` | `0.70` | Distância L2 máxima para acerto no cache semântico. |
| `CACHE_TTL_SECONDS` | `3600` | Tempo de vida de cada entrada no cache (em segundos). |
| `CACHE_CLEANUP_INTERVAL` | `30` | Intervalo em segundos entre verificações de expiração do cache. |
| `CACHE_FLUSH_BATCH_SIZE` / `CACHE_FLUSH_INTERVAL` | `10` / `30` | Alterações acumuladas / intervalo máximo em segundos para flush do cache em disco. |
| `METRICS_ENABLED` / `METRICS_RETENTION_DAYS` | `true` / `90` | Ativa métricas SQLite e define a janela de retenção. |
| `API_BIND_HOST` / `MCP_BIND_HOST` | `127.0.0.1` / `127.0.0.1` | Interfaces no host para as portas `5100` (`rag-api`) e `8000` (`mcp-server`) do Compose. |
| `MCP_TRANSPORT` / `MCP_HOST` / `MCP_PORT` | `stdio` / `127.0.0.1` / `8000` | Modo de transporte MCP (`stdio`, `http`, `streamable-http`, `sse`) e endereço interno no contêiner. |
| `DOCS_VOLUME` / `FAISS_INDEX_VOLUME` / `METRICS_VOLUME` / `RUNTIME_VOLUME` | `rag_docs` / `rag_faiss_index` / `rag_metrics` / `rag_runtime` | Volumes do Docker Compose; sobrescreva com `./...` ou `/...` para montar do host. |

### Autenticação da API (`.env.api`, opcional — somente `rag-api`)

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `API_TOKEN` | *(vazio)* | Token Bearer de acesso total (`admin`) da `rag-api` (mantenha exclusivamente em `.env.api`). |
| `API_READONLY_TOKEN` | *(vazio)* | Token Bearer somente leitura da `rag-api` (`GET /config`, `GET /documents*`, `GET /metrics/*`, `POST /query`). |
| `API_REQUIRE_AUTH` | `false` | Quando `true`, a `rag-api` falha em modo fail-closed na inicialização se nenhum token estiver definido. |

### Autenticação do MCP (`.env.mcp` — somente `mcp-server`)

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `MCP_API_TOKEN` | *(vazio)* | Token Bearer de acesso total (`admin`) do MCP HTTP (mantenha exclusivamente em `.env.mcp`). |
| `MCP_READONLY_TOKEN` | *(vazio)* | Token Bearer somente leitura do MCP HTTP (busca/leitura). |
| `MCP_ALLOW_UNAUTHENTICATED` | `false` | Opt-out explícito para testes locais isolados sem autenticação. |

### Sincronização com Trilium (`.env.trilium`)

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `TRILIUM_URL` | *(obrigatória)* | URL base do Trilium sem `/etapi`, acessível pelo contêiner de sync. |
| `TRILIUM_TOKEN` | *(obrigatória)* | Token ETAPI (mantenha exclusivamente em `.env.trilium`). |
| `TRILIUM_LABEL` | `ragSource` | Nome da label que seleciona notas (própria ou herdada). |
| `TRILIUM_SYNC_INTERVAL_SECONDS` | `300` | Intervalo entre ciclos de sincronização em segundos. |
| `TRILIUM_TIMEOUT_SECONDS` | `30` | Timeout de conexão/leitura HTTP para chamadas ETAPI. |
| `TRILIUM_MAX_NOTES` | `10000` | Limite superior de resultados antes de falhar em modo fail-closed. |
| `TRILIUM_STATE_PATH` | `rag_runtime/trilium.json` | Caminho do manifesto e diário de sincronização. |

## Estrutura do Projeto

```text
.
├── app/
│   ├── config.py          # Carregamento de variáveis, validação e fábricas de provedores
│   ├── ingest.py          # Chunking Markdown incremental, embeddings em lote, import/delete
│   ├── storage.py         # Snapshots atômicos FAISS, ponteiros CURRENT/PREVIOUS, rollback
│   ├── retriever.py       # VersionedRetriever, Okapi BM25 em memória, busca híbrida RRF
│   ├── rag.py             # Reranking, montagem de prompt, cadeia LLM, orquestração de consultas
│   ├── cache.py           # Cache semântico FAISS por geração com flush em lote no disco
│   ├── metrics.py         # Gravador assíncrono SQLite WAL e consultas agregadas
│   ├── main.py            # Aplicação FastAPI, endpoints REST e rotas da interface web
│   ├── api_auth.py        # Middleware Bearer opcional e autorização admin/readonly da rag-api
│   ├── mcp_auth.py        # Middleware Bearer fail-closed e autorização admin/readonly do MCP
│   ├── trilium_client.py  # Cliente ETAPI fail-closed somente leitura + conversão HTML → Markdown
│   ├── trilium_sync.py    # Loop de espelhamento com diário e CLI (--once, --dry-run)
│   └── static/            # Interface web de chat (index.html) e dashboard (metrics.html)
├── mcp_server.py          # Servidor FastMCP (stdio / HTTP) compartilhando app/ diretamente
├── docker-compose.yml     # rag-api (padrão), trilium-sync (profile: trilium), mcp-server (profile: mcp)
├── Dockerfile             # Imagem Python 3.14-slim compartilhada por todos os serviços
└── tests/                 # Suíte pytest offline (Compose, MCP, paths de runtime, sync Trilium)
```

## Testes Offline

Instale as dependências de desenvolvimento e execute a suíte de testes:

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

Os testes de Compose usam diretórios temporários com variáveis vazias, sem conexão com Trilium ou provedores de IA. A validação `docker compose config --quiet` não requer daemon em execução. Build de imagem, smoke test com ETAPI real e deploy exigem configuração e autorização à parte.
