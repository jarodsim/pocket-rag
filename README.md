# RAG simples utilizando LangChain, NVidia e Cloudflare Workers AI

## Modelos utilizados

- Embedding - nvidia/nemotron-3-embed-1b
- Chat - @cf/meta/llama-3.1-8b-instruct

_"Porque provedores e modelos diferentes?" Porque não?_

O volume `./faiss_index:/app/faiss_index` do compose persiste o índice FAISS entre
reinicializações do container. O cache semântico (`faiss_cache`) não é montado pelo
compose e, portanto, pode ser recriado sem afetar o índice principal.

FAISS foi utilizado por ser simples de instalar e usar, mas pode ser substituído por outro indexador de vetores, como Milvus, Weaviate, Qdrant, etc.

### Ingestão:
Documento/s -> Chunking -> Embedding -> DB (FAISS) 

### Recuperação:
Query -> Embedding da query -> Busca no DB (FAISS) -> Chat LLM -> Resposta

## Como usar:
1. Clone o repositório
2. Crie o ambiente local e configure as credenciais:
   ```bash
   cp .env.example .env
   mkdir -p docs
   ```
   Preencha `NVIDIA_API_KEY`, `CF_ACCOUNT_ID` e `CF_AI_API_TOKEN` em `.env`.
   Adicione os arquivos Markdown que serão indexados em `docs/`.
3. Gere ou atualize o índice:
   ```bash
   docker compose run --rm rag-api python -m app.ingest
   ```
4. Suba a API:
   ```bash
   docker compose up --build
   ```
5. Teste:
   ```bash
   curl -X POST http://localhost:5100/query \
-H "Content-Type: application/json" \
-d '{"question": "Qual é a política de reembolso?"}'
   ```

Para obter o token do Cloudflare Workers AI:
Acessar sua conta CF > Workers AI > API REST (Usando o API Workers AI REST)

#### Créditos: https://dev.to/gautamvhavle/building-production-rag-systems-from-zero-to-hero-2f1i