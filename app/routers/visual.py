from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.config import settings

router = APIRouter(prefix="/visual", tags=["visual"])


class ChartRequest(BaseModel):
    """Payload para geração de gráficos visuais a partir de dados estruturados."""

    title: str = Field(..., min_length=1, max_length=120)
    labels: list[str] = Field(..., min_length=1, max_length=30)
    values: list[float] = Field(..., min_length=1, max_length=30)
    chart_type: Literal["bar", "line"] = "bar"
    save_to_data_dir: bool = False


class BadgeRequest(BaseModel):
    """Payload para geração de emblema/SVG simples de status ou métrica."""

    label: str = Field(..., min_length=1, max_length=40)
    value: str = Field(..., min_length=1, max_length=40)
    color: str = Field(default="#2563eb", pattern=r"^#[0-9a-fA-F]{6}$")


@router.post("/badge", response_class=Response)
def generate_badge(payload: BadgeRequest) -> Response:
    """Retorna um SVG simples de badge/emblema para uso no frontend ou relatórios."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="220" height="28" role="img">'
        '<rect width="110" height="28" fill="#1e293b"/>'
        f'<rect x="110" width="110" height="28" fill="{payload.color}"/>'
        '<text x="55" y="18" fill="#ffffff" font-family="sans-serif" font-size="12" '
        f'text-anchor="middle">{payload.label}</text>'
        '<text x="165" y="18" fill="#ffffff" font-family="sans-serif" font-size="12" '
        f'text-anchor="middle">{payload.value}</text>'
        "</svg>"
    )
    return Response(content=svg, media_type="image/svg+xml")


@router.post("/chart")
def generate_chart(payload: ChartRequest) -> dict:
    """Valida e prepara dados de gráfico; opcionalmente salva JSON em DATA_DIR/charts."""
    if len(payload.labels) != len(payload.values):
        raise HTTPException(
            status_code=422,
            detail="Os campos 'labels' e 'values' devem ter a mesma quantidade de itens.",
        )

    saved_path: str | None = None
    if payload.save_to_data_dir:
        charts_dir = Path(settings.DATA_DIR) / "charts"
        charts_dir.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in payload.title.lower()
        )
        file_path = charts_dir / f"{safe_name or 'chart'}.json"
        file_path.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
        saved_path = str(file_path)

    return {
        "service": settings.SERVICE_NAME,
        "title": payload.title,
        "chart_type": payload.chart_type,
        "points": [
            {"label": label, "value": value}
            for label, value in zip(payload.labels, payload.values)
        ],
        "saved_path": saved_path,
    }