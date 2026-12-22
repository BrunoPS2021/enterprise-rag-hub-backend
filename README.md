# Enterprise RAG Hub Backend

Backend API de consulta RAG corporativa construído com **FastAPI**, **LangChain**, **ChromaDB**, embeddings via **Google Gemini** (`models/gemini-embedding-001`), geração via API compatível com OpenAI na **Groq** (`openai/gpt-oss-120b`) e persistência de *snapshot* no **Supabase Storage**.

Este repositório contém **exclusivamente o backend** (sem interface estática embutida), preparado para operar de forma desacoplada de um frontend independente (ex.: React/Vite) e viável no plano gratuito do **Render** (512 MB RAM).

## Arquitetura e Diretrizes

- **Isolamento de contexto:** o prompt de sistema orienta o modelo a responder exclusivamente com base nos trechos recuperados e a sinalizar quando a informação não consta na base.
- **Persistência em disco + snapshot no Supabase:** os diretórios configurados por `DATA_DIR` e `CHROMA_PERSIST_DIR` (ex.: `/tmp/data` e `/tmp/chroma_db` no Render) são restaurados e sincronizados via *snapshot* (`rag_snapshot.tar.gz`) no Supabase Storage para evitar perda de dados em reinícios do container.
- **Reindexação limpa:** o endpoint `POST /ingest` aceita `{"reset": true}` para recriar a coleção vetorial antes de reindexar os documentos e atualizar o *snapshot*.
- **Filtro de relevância e observabilidade:** o `RAGEngine.ask()` aplica `k` e `max_distance` sobre os resultados do ChromaDB, enquanto o middleware adiciona `X-Request-ID` e `X-Response-Time-Ms` aos logs e respostas.
- **CORS para frontend desacoplado:** `CORSMiddleware` habilitado para permitir chamadas de aplicações frontend em origens locais e de produção.

## Endpoints Principais

- `GET /health` — Verifica status do serviço, modelo configurado e diretórios ativos.
- `POST /ingest` — Ingere documentos da pasta configurada em `DATA_DIR` (suporta `{"reset": true}`).
- `POST /ask` — Executa consulta RAG recebendo `question`, `k` e `max_distance`, retornando `answer` e `sources`.
- `GET /metrics` — Exibe métricas básicas da coleção no ChromaDB (`chunks_indexed`, provedores).
- `/visual/...` — Rotas de geração de gráficos e emblemas visuais.

## Configuração (`.env`)

Crie um arquivo `.env` na raiz do projeto (ou configure as variáveis no painel do provedor de deploy):

```env
GROQ_API_KEY=sua_chave_groq
GROQ_MODEL=openai/gpt-oss-120b
GOOGLE_API_KEY=sua_chave_google_gemini
DATA_DIR=./data
CHROMA_PERSIST_DIR=./chroma_db

# Variáveis do Supabase Storage para backup/restauração de snapshot (quando habilitado)
SUPABASE_URL=[https://seu-projeto.supabase.co](https://seu-projeto.supabase.co)
SUPABASE_SERVICE_ROLE_KEY=sua_service_role_key
SUPABASE_BUCKET=rag-hub-storage
```

### Subir a API localmente

```powershell
uvicorn app.main:app --reload
```

### Rodar a suíte de testes

```powershell
python -m pytest -v
```

### Subir via Docker Compose

```powershell
docker compose up --build
```

### Subir via Docker Compose em background e rodar testes no container

```powershell
docker compose up --build -d
docker compose exec rag-hub python -m pytest -v
```