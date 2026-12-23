from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from app.config import settings
from app.main import app, rag_engine

# Chave administrativa usada nos testes para validar rotas protegidas com X-Admin-Key
TEST_ADMIN_KEY = "test-admin-key-123"
ADMIN_HEADERS = {"X-Admin-Key": TEST_ADMIN_KEY}


class FakeEmbeddings(Embeddings):
    """Embeddings determinísticos locais para rodar testes sem rede ou chave externa."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = text.lower()
        reembolso_score = (
            1.0
            if (
                "reembolso" in normalized
                or "diária" in normalized
                or "diaria" in normalized
                or "limite" in normalized
            )
            else 0.0
        )
        length_score = min(len(normalized), 200) / 200.0
        checksum_score = (sum(ord(ch) for ch in normalized) % 97) / 97.0
        return [reembolso_score, length_score, checksum_score]


def _apply_fake_embeddings(
    monkeypatch: pytest.MonkeyPatch, persist_dir: str | None = None
) -> None:
    """Aplica embeddings falsos e recria o vectorstore apontando para o diretório informado."""
    fake_embeddings = FakeEmbeddings()
    monkeypatch.setattr(rag_engine, "embeddings", fake_embeddings)
    if persist_dir is not None:
        monkeypatch.setattr(settings, "CHROMA_PERSIST_DIR", persist_dir)
    rag_engine.vectorstore = rag_engine._create_vectorstore()


@pytest.fixture()
def isolated_rag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isola diretório de dados, ChromaDB temporário, chave do LLM e ADMIN_API_KEY."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Cria um documento corporativo sintético para validar ingestão e consulta
    (data_dir / "politica_teste.md").write_text(
        "# Política de Reembolso\nO limite de diária nacional é de R$ 350,00.",
        encoding="utf-8",
    )

    chroma_dir = tmp_path / "chroma_test"
    monkeypatch.setattr(settings, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_test_key")

    # Configura a chave administrativa para rotas protegidas (/ingest, /metrics)
    monkeypatch.setattr("app.core.security.ADMIN_API_KEY", TEST_ADMIN_KEY)

    # Recria o vectorstore com embeddings falsos apontando para o diretório temporário
    _apply_fake_embeddings(monkeypatch, persist_dir=str(chroma_dir))
    return TestClient(app)


def test_health_endpoint(isolated_rag: TestClient) -> None:
    """Verifica se /health responde com status ok e configurações carregadas."""
    response = isolated_rag.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "model" in payload


def test_ingest_with_reset(isolated_rag: TestClient) -> None:
    """Valida a ingestão inicial e a reindexação limpa com reset=True."""
    first = isolated_rag.post("/ingest", json={"reset": False}, headers=ADMIN_HEADERS)
    assert first.status_code == 200
    assert first.json()["files_loaded"] == 1
    assert first.json()["reset_applied"] is False

    second = isolated_rag.post("/ingest", json={"reset": True}, headers=ADMIN_HEADERS)
    assert second.status_code == 200
    assert second.json()["files_loaded"] == 1
    assert second.json()["reset_applied"] is True


def test_ask_returns_answer_and_sources(
    isolated_rag: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valida o fluxo de busca vetorial e resposta ancorada na fonte."""
    isolated_rag.post("/ingest", json={"reset": True}, headers=ADMIN_HEADERS)

    # Simula a resposta do LLM mantendo a busca real no ChromaDB
    fake_llm = RunnableLambda(
        lambda _input: type(
            "FakeResponse",
            (),
            {"content": "Limite de R$ 350,00 conforme política."},
        )()
    )
    monkeypatch.setattr(rag_engine, "llm", fake_llm)

    response = isolated_rag.post(
        "/ask",
        json={
            "question": "Qual o limite de diária nacional?",
            "k": 2,
            "max_distance": 2.0,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "350,00" in data["answer"]
    assert "politica_teste.md" in data["sources"]


def test_ask_missing_api_key_returns_503(
    isolated_rag: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Garante retorno 503 quando GROQ_API_KEY não está configurada."""
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    response = isolated_rag.post("/ask", json={"question": "Qual a política?"})
    assert response.status_code == 503


def test_ask_out_of_context_returns_refusal(
    isolated_rag: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Garante recusa padrão e sources vazio quando max_distance filtra todos os trechos."""
    isolated_rag.post("/ingest", json={"reset": True}, headers=ADMIN_HEADERS)

    # Se o LLM fosse chamado aqui, o teste falha para provar que o filtro bloqueou antes
    def fail_if_called(_input):
        raise AssertionError("LLM não deveria ser invocado sem contexto relevante.")

    monkeypatch.setattr(rag_engine, "llm", RunnableLambda(fail_if_called))

    response = isolated_rag.post(
        "/ask",
        json={
            "question": "Qual a política de férias em Marte?",
            "k": 2,
            "max_distance": 0.01,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Não encontrei essa informação na base documental cadastrada."
    assert data["sources"] == []


def test_ask_rejects_blank_question():
    """Rejeita perguntas vazias ou compostas apenas por espaços em branco."""
    client = TestClient(app)
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 422


def test_ask_returns_504_on_llm_timeout(monkeypatch):
    """Retorna 504 quando ocorre timeout na consulta ao provedor LLM."""

    def fake_timeout(*args, **kwargs):
        raise TimeoutError("timeout")

    monkeypatch.setattr("app.main.rag_engine.ask", fake_timeout)
    client = TestClient(app)
    resp = client.post("/ask", json={"question": "Qual o prazo de reembolso?"})
    assert resp.status_code == 504


def test_metrics_endpoint_returns_collection_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Valida /metrics com chave administrativa válida e header X-Request-ID."""
    monkeypatch.setattr("app.core.security.ADMIN_API_KEY", TEST_ADMIN_KEY)
    _apply_fake_embeddings(monkeypatch, persist_dir=str(tmp_path / "chroma_metrics"))
    client = TestClient(app)
    resp = client.get("/metrics", headers=ADMIN_HEADERS)
    assert resp.status_code == 200
    body = resp.json()
    assert "chunks_indexed" in body
    assert body["vector_db"] == "ChromaDB"
    assert "X-Request-ID" in resp.headers

from app.activity_log import _activity_logs


def _clear_activity_logs() -> None:
    """Limpa o histórico em memória entre testes para evitar contaminação."""
    _activity_logs.clear()


def test_admin_activity_requires_admin_key(isolated_rag: TestClient) -> None:
    """Garante que GET /admin/activity bloqueia chamadas sem X-Admin-Key válida."""
    _clear_activity_logs()

    # Sem header de autenticação
    no_key = isolated_rag.get("/admin/activity")
    assert no_key.status_code in (401, 403)

    # Com chave inválida
    wrong_key = isolated_rag.get(
        "/admin/activity", headers={"X-Admin-Key": "chave-errada"}
    )
    assert wrong_key.status_code in (401, 403)


def test_ask_records_activity_and_exposes_in_admin_endpoint(
    isolated_rag: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valida que consultas em POST /ask são registradas e retornadas em GET /admin/activity."""
    _clear_activity_logs()
    isolated_rag.post("/ingest", json={"reset": True}, headers=ADMIN_HEADERS)

    # Simula resposta do LLM para não depender de chamada externa
    fake_llm = RunnableLambda(
        lambda _input: type(
            "FakeResponse",
            (),
            {"content": "Limite de R$ 350,00 conforme política."},
        )()
    )
    monkeypatch.setattr(rag_engine, "llm", fake_llm)

    # Dispara uma pergunta com X-Request-ID explícito para conferir a correlação
    ask_resp = isolated_rag.post(
        "/ask",
        json={
            "question": "Qual o limite de diária nacional?",
            "k": 3,
            "max_distance": 2.0,
        },
        headers={"X-Request-ID": "req-test-01"},
    )
    assert ask_resp.status_code == 200

    # Consulta o endpoint administrativo protegido com X-Admin-Key
    activity_resp = isolated_rag.get(
        "/admin/activity?limit=10", headers=ADMIN_HEADERS
    )
    assert activity_resp.status_code == 200

    payload = activity_resp.json()
    assert payload["total"] >= 1
    assert len(payload["items"]) >= 1

    # O registro mais recente deve ficar na primeira posição (appendleft)
    latest = payload["items"][0]
    assert latest["question"] == "Qual o limite de diária nacional?"
    assert latest["k"] == 3
    assert latest["maxDistance"] == 2.0
    assert latest["sourcesCount"] >= 1
    assert latest["requestId"] == "req-test-01"
    assert latest["timestamp"]
    assert latest["responseTimeMs"]

    _clear_activity_logs()