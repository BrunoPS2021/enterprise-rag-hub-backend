import logging
import time
import uuid
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.rag import RAGEngine
from app.routers.visual import router as visual_router
from app.storage_sync import storage_sync
from app.core.security import require_admin_key
# Funções responsáveis por registrar e consultar o histórico sincronizado de /ask
from app.activity_log import get_ask_activity, record_ask_activity
from app.core.security import require_admin_key

# Configura nivel de log padrao para exibir metricas e avisos da aplicacao
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("enterprise_rag_hub.api")

# Garante diretorios base e restaura snapshot do Supabase antes de abrir o ChromaDB
Path(settings.DATA_DIR).mkdir(parents=True, exist_ok=True)
Path(settings.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
storage_sync.restore_snapshot(settings.DATA_DIR, settings.CHROMA_PERSIST_DIR)

# Instancia unica do motor RAG compartilhada entre os endpoints
rag_engine = RAGEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    storage_sync.restore_snapshot(settings.DATA_DIR, settings.CHROMA_PERSIST_DIR)
    yield


# Inicializa a aplicacao FastAPI do Enterprise RAG Hub
app = FastAPI(
    title="Enterprise RAG Hub",
    description="API de consulta corporativa isolada com ingestao em ChromaDB e Groq.",
    version="1.1.0",
    lifespan=lifespan,
)

# 1. Configura CORS para permitir requisicoes do navegador/frontend sem bloqueio
raw_origins = os.getenv("CORS_ORIGINS", "*")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
allow_all = "*" in allowed_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_all else allowed_origins,
    allow_credentials=not allow_all,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Response-Time-Ms"],
)

# 2. Garante que a pasta de graficos/logos exista e expoe os arquivos em /assets/<arquivo>
charts_dir = Path(settings.DATA_DIR) / "charts"
charts_dir.mkdir(parents=True, exist_ok=True)
app.mount("/assets", StaticFiles(directory=str(charts_dir)), name="assets")

# 3. Garante que a pasta do frontend local exista e expoe em /ui (ex.: /ui/index.html)
ui_dir = Path("static")
ui_dir.mkdir(parents=True, exist_ok=True)
app.mount("/ui", StaticFiles(directory=str(ui_dir), html=True), name="ui")

app.include_router(
    visual_router,
    dependencies=[Depends(require_admin_key)],
)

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
    """Verifica se a API esta ativa e exibe a configuracao basica carregada."""
    return {
        "status": "ok",
        "model": settings.GROQ_MODEL,
        "data_dir": settings.DATA_DIR,
        "chroma_persist_dir": settings.CHROMA_PERSIST_DIR,
    }


@app.post("/ingest", dependencies=[Depends(require_admin_key)])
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
def ask(request: AskRequest, http_request: Request) -> AskResponse:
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

        # Recupera request_id e tempo inicial salvos pelo observability_middleware
        req_id = getattr(http_request.state, "request_id", "—")
        start_perf = getattr(http_request.state, "start_time", None)

        # Calcula a latência acumulada até o momento em milissegundos
        latency_ms = (
            round((time.perf_counter() - start_perf) * 1000, 1)
            if start_perf is not None
            else "—"
        )

        # Salva a consulta no log centralizado antes de devolver a resposta ao cliente
        record_ask_activity(
            question=cleaned_question,
            k=request.k,
            max_distance=request.max_distance,
            sources_count=len(result.get("sources", [])),
            request_id=req_id,
            response_time_ms=latency_ms,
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

    # Disponibiliza request_id e instante inicial para as rotas (ex.: /ask registrar no log)
    request.state.request_id = request_id
    request.state.start_time = start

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


@app.get("/metrics", dependencies=[Depends(require_admin_key)])
def get_metrics():
    try:
        chunks_indexed = rag_engine.vectorstore._collection.count()
        return {
            "status": "healthy",
            "chunks_indexed": chunks_indexed,
            "vector_db": "ChromaDB",
            "llm_provider": "Groq",
        }
    except Exception as exc:
        logger.exception("Falha ao consultar métricas no ChromaDB")
        raise HTTPException(status_code=503, detail=f"Banco vetorial indisponível: {exc}")

@app.get("/admin/activity", dependencies=[Depends(require_admin_key)])
def get_admin_activity(limit: int = 50) -> dict:
    """Retorna o histórico recente de consultas /ask (protegido por X-Admin-Key)."""
    items = get_ask_activity(limit=limit)
    return {
        "items": items,
        "total": len(items),
    }