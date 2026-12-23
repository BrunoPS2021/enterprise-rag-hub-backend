import os
import secrets
from fastapi import Header, HTTPException, status

# Lê a chave administrativa das variáveis de ambiente do servidor (.env / Render).
# Em produção, defina uma chave forte e única no painel de variáveis de ambiente.
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "").strip()


async def require_admin_key(
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key")
) -> None:
    """
    Valida o cabeçalho X-Admin-Key para proteger rotas administrativas.
    Usa `secrets.compare_digest` para evitar ataques de timing.
    """
    if not ADMIN_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ADMIN_API_KEY não configurada no servidor.",
        )

    if not x_admin_key or not secrets.compare_digest(x_admin_key.strip(), ADMIN_API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Chave administrativa inválida ou ausente.",
        )