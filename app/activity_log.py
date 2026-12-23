from collections import deque
from datetime import datetime
from threading import Lock
from uuid import uuid4

# Limite máximo de consultas mantidas em memória para evitar crescimento ilimitado
MAX_ACTIVITY_LOGS = 200

# Lock para garantir segurança em chamadas concorrentes no FastAPI
_activity_lock = Lock()

# Fila circular em memória (os itens mais recentes entram na frente via appendleft)
_activity_logs: deque[dict] = deque(maxlen=MAX_ACTIVITY_LOGS)


def record_ask_activity(
    *,
    question: str,
    k: int,
    max_distance: float,
    sources_count: int,
    request_id: str,
    response_time_ms: str | int | float,
) -> dict:
    """Registra uma consulta concluída no /ask para sincronização no painel Admin."""
    entry = {
        "id": f"log-{uuid4().hex[:10]}",
        # Horário formatado no padrão local (HH:MM:SS) para exibição na tabela
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "question": question,
        "k": k,
        "maxDistance": max_distance,
        "sourcesCount": sources_count,
        "requestId": request_id,
        "responseTimeMs": str(response_time_ms),
    }

    with _activity_lock:
        _activity_logs.appendleft(entry)

    return entry


def get_ask_activity(limit: int = 50) -> list[dict]:
    """Retorna as consultas mais recentes registradas desde a inicialização da API."""
    # Garante que `limit` fique sempre dentro de um intervalo seguro (1 a MAX_ACTIVITY_LOGS)
    safe_limit = max(1, min(limit, MAX_ACTIVITY_LOGS))

    with _activity_lock:
        return list(_activity_logs)[:safe_limit]