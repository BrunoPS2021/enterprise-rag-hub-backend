import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.rag import RAGEngine
from app.routers.visual import router as visual_router
from app.storage_sync import storage_sync
import os

# Configura nivel de log padrao para exibir metricas e avisos do backend
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("enterprise_rag_hub.backend.api")

# Garante diretorios base e restaura snapshot do Supabase antes de abrir o ChromaDB
Path(settings.DATA_DIR).mkdir(parents=True, exist_ok=True)
Path(settings.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
storage_sync.restore_snapshot(settings.DATA_DIR, settings.CHROMA_PERSIST_DIR)

if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
    os.environ["GOOGLE_API_KEY"] = "ci-dummy-key"

# Instancia unica do motor RAG compartilhada entre os endpoints
rag_engine = RAGEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    storage_sync.restore_snapshot(settings.DATA_DIR, settings.CHROMA_PERSIST_DIR)
    yield


# Inicializa a aplicacao FastAPI do Enterprise RAG Hub Backend
app = FastAPI(
    title="Enterprise RAG Hub Backend",
    description="Backend API de consulta corporativa isolada com ingestao em ChromaDB e Groq.",
    version="1.1.0",
    lifespan=lifespan,
)

# 1. Configura CORS para permitir requisicoes do frontend separado (local e producao)
# Exemplo para restringir:
# allow_origins=[
#     "http://localhost:5173",
#     "http://127.0.0.1:5173",
#     "https://seu-frontend.onrender.com",
# ]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Garante que a pasta de graficos/logos exista e expoe os arquivos em /assets/<arquivo>
charts_dir = Path(settings.DATA_DIR) / "charts"
charts_dir.mkdir(parents=True, exist_ok=True)
app.mount("/assets", StaticFiles(directory=str(charts_dir)), name="assets")

app.include_router(visual_router)


class IngestRequest(BaseModel):
    """Parametros opcionais para a rotina de ingestao de documentos."""

    # Quando true, limpa a base vetorial antes de reindexar os arquivos da pasta data/
    reset: bool = Field(
        default=False,
        description="Limpa a colecao atual antes de indexar os documentos.",
    )


class AskRequest(BaseModel):
    """Payload de entrada para consultas na base documental."""

    question: str = Field(..., min_length=1, description="Pergunta do usuario.")
    k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Quantidade de trechos recuperados do banco vetorial.",
    )

    max_distance: float = Field(
        default=1.2,
        gt=0.0,
        le=5.0,
        description="Distancia maxima permitida para considerar um trecho relevante.",
    )


class AskResponse(BaseModel):
    """Payload de saida contendo a resposta gerada e os arquivos citados."""

    answer: str
    sources: list[str]


@app.get("/health")
def health() -> dict:
    """Verifica se o backend esta ativo e exibe a configuracao basica carregada."""
    return {
        "status": "ok",
        "service": "enterprise-rag-hub-backend",
        "model": settings.GROQ_MODEL,
        "data_dir": settings.DATA_DIR,
        "chroma_persist_dir": settings.CHROMA_PERSIST_DIR,
    }


@app.post("/ingest")
def ingest(request: Optional[IngestRequest] = None) -> dict:
    """Executa a ingestao dos arquivos Markdown da camada de gestao para o ChromaDB."""
    try:
        reset_flag = request.reset if request else False
        result = rag_engine.ingest_directory(
            data_dir=settings.DATA_DIR,
            reset=reset_flag,
        )
        return {"status": "ok", **result}
    except Exception as exc:
        logger.exception("Falha durante a ingestao de documentos.")
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao ingerir documentos: {exc}",
        ) from exc


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Responde a uma pergunta usando exclusivamente o contexto recuperado."""
    # Evita chamadas vazias caso o usuario envie apenas espacos em branco
    cleaned_question = request.question.strip()
    if not cleaned_question:
        raise HTTPException(
            status_code=422,
            detail="A pergunta nao pode conter apenas espacos em branco.",
        )

    try:
        result = rag_engine.ask(
            question=cleaned_question,
            k=request.k,
            max_distance=request.max_distance,
        )
        return AskResponse(**result)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Tempo limite excedido ao consultar o provedor LLM.",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Falha no provedor LLM: {exc}",
        ) from exc
    except ValueError as exc:
        # Indica indisponibilidade de configuracao obrigatoria (ex.: GROQ_API_KEY)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Falha ao processar pergunta no /ask.")
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao processar pergunta: {exc}",
        ) from exc


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        logger.exception("req_id=%s path=%s unhandled_error", request_id, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Erro interno no servidor.", "request_id": request_id},
        )

    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-Ms"] = str(latency_ms)
    logger.info(
        "req_id=%s method=%s path=%s status=%s latency_ms=%s",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        latency_ms,
    )
    return response


@app.get("/metrics")
def get_metrics():
    try:
        chunks_indexed = rag_engine.vectorstore._collection.count()
        return {
            "status": "healthy",
            "service": "enterprise-rag-hub-backend",
            "chunks_indexed": chunks_indexed,
            "vector_db": "ChromaDB",
            "llm_provider": "Groq",
        }
    except Exception as exc:
        logger.exception("Falha ao consultar métricas no ChromaDB")
        raise HTTPException(status_code=503, detail=f"Banco vetorial indisponível: {exc}")