from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon, RegularPolygon
from pydantic import BaseModel, Field

from app.charts import ChartStyle, generate_styled_chart

router = APIRouter(prefix="/visual", tags=["Visual & Graficos"])


def _normalize_png_name(output_name: str, default_name: str) -> str:
    """Garante nome de arquivo seguro (sem diretórios) terminado em .png."""
    raw_name = Path(output_name).name.strip() or default_name
    stem = Path(raw_name).stem or Path(default_name).stem
    return f"{stem}.png"


class ChartStylePayload(BaseModel):
    """Opcoes visuais que o usuario pode personalizar no grafico."""

    chart_type: Literal["bar", "barh", "line", "pie"] = "bar"
    title: str = "Grafico de Dados"
    xlabel: str = ""
    ylabel: str = ""
    primary_color: str = "#38bdf8"
    bg_color: str = "#0f172a"
    panel_color: str = "#1e293b"
    text_color: str = "#f8fafc"
    grid_color: str = "#94a3b8"
    font_family: str = "DejaVu Sans"
    font_size: int = Field(default=10, ge=6, le=28)
    width: float = Field(default=8.5, gt=2.0, le=20.0)
    height: float = Field(default=4.5, gt=2.0, le=15.0)
    dpi: int = Field(default=150, ge=72, le=300)
    show_grid: bool = True


class ChartRequest(BaseModel):
    """Payload enviado para gerar um grafico PNG customizado."""

    labels: list[str] = Field(..., min_length=1)
    values: list[float] = Field(..., min_length=1)
    output_name: str = Field(default="custom_chart.png")
    style: ChartStylePayload = Field(default_factory=ChartStylePayload)


@router.post("/chart")
def create_chart(payload: ChartRequest):
    """Gera um grafico PNG customizado e devolve a imagem diretamente."""
    try:
        style = ChartStyle(
            chart_type=payload.style.chart_type,
            title=payload.style.title,
            xlabel=payload.style.xlabel,
            ylabel=payload.style.ylabel,
            primary_color=payload.style.primary_color,
            bg_color=payload.style.bg_color,
            panel_color=payload.style.panel_color,
            text_color=payload.style.text_color,
            grid_color=payload.style.grid_color,
            font_family=payload.style.font_family,
            font_size=payload.style.font_size,
            figsize=(payload.style.width, payload.style.height),
            dpi=payload.style.dpi,
            show_grid=payload.style.show_grid,
        )
        safe_output_name = _normalize_png_name(payload.output_name, "custom_chart.png")
        out_path = Path(
            generate_styled_chart(
                labels=payload.labels,
                values=payload.values,
                style=style,
                output_name=safe_output_name,
            )
        )
        return FileResponse(path=out_path, media_type="image/png", filename=out_path.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao gerar grafico: {exc}") from exc


# Dataset de fallback caso o usuario peca um grafico sem informar dados nem planilha
DEFAULT_CHART_LABELS = ["SLA Sev-1", "Limite refeição", "Prazo reembolso"]
DEFAULT_CHART_VALUES = [0.654, 0.822, 0.828]


class PromptChartRequest(BaseModel):
    """Entrada simples para pedidos em linguagem natural ('gere o grafico de...')."""

    prompt: str = Field(..., min_length=1, description="Pedido em texto do usuario.")
    labels: list[str] | None = Field(default=None, description="Rotulos opcionais.")
    values: list[float] | None = Field(default=None, description="Valores opcionais.")
    output_name: str = Field(default="prompt_chart.png")
    style: ChartStylePayload = Field(default_factory=ChartStylePayload)


@router.post("/chart/from-prompt")
def create_chart_from_prompt(payload: PromptChartRequest):
    """Gera um grafico usando dados informados ou um dataset default quando omitidos."""
    labels = payload.labels if payload.labels else DEFAULT_CHART_LABELS
    values = payload.values if payload.values else DEFAULT_CHART_VALUES

    style_payload = payload.style.model_copy()
    if style_payload.title == "Grafico de Dados":
        style_payload.title = payload.prompt.strip()[:80]

    try:
        style = ChartStyle(
            chart_type=style_payload.chart_type,
            title=style_payload.title,
            xlabel=style_payload.xlabel,
            ylabel=style_payload.ylabel,
            primary_color=style_payload.primary_color,
            bg_color=style_payload.bg_color,
            panel_color=style_payload.panel_color,
            text_color=style_payload.text_color,
            grid_color=style_payload.grid_color,
            font_family=style_payload.font_family,
            font_size=style_payload.font_size,
            figsize=(style_payload.width, style_payload.height),
            dpi=style_payload.dpi,
            show_grid=style_payload.show_grid,
        )
        safe_output_name = _normalize_png_name(payload.output_name, "prompt_chart.png")
        out_path = Path(
            generate_styled_chart(
                labels=labels,
                values=values,
                style=style,
                output_name=safe_output_name,
            )
        )
        return FileResponse(path=out_path, media_type="image/png", filename=out_path.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao gerar grafico: {exc}") from exc


class LogoRequest(BaseModel):
    """Parametros para geracao local de logo/emblema da marca."""

    brand_name: str = Field(..., min_length=1, description="Nome da marca ou empresa.")
    concept: str = Field(
        default="minimalista, tecnologico, profissional",
        description="Descricao detalhada do estilo, forma, setor e conceito visual.",
    )
    subtitle: str = Field(default="", description="Subtitulo opcional abaixo do nome.")
    primary_color: str = Field(default="#1e293b", description="Cor principal do emblema.")
    secondary_color: str = Field(default="#38bdf8", description="Cor de destaque.")
    bg_color: str = Field(default="#0f172a", description="Cor de fundo quando nao transparente.")
    transparent_bg: bool = Field(default=False, description="Gera PNG com fundo transparente.")
    output_name: str = Field(default="brand_logo.png")


def _is_rocket_lock_concept(concept_text: str) -> bool:
    c = concept_text.lower()
    return "foguete" in c and any(
        k in c for k in ("cadeado", "lock", "seguranca", "segurança")
    )


def _draw_logo_symbol(ax, concept_text: str, primary: str, secondary: str) -> None:
    """Desenha um emblema geometrico adaptado as palavras-chave do conceito."""
    c = concept_text.lower()

    if _is_rocket_lock_concept(c):
        shackle = Arc(
            (0.5, 0.56),
            width=0.22,
            height=0.22,
            angle=0,
            theta1=0,
            theta2=180,
            color=secondary,
            linewidth=3,
            zorder=2,
        )
        ax.add_patch(shackle)

        lock_body = FancyBboxPatch(
            (0.36, 0.34),
            width=0.28,
            height=0.22,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=primary,
            edgecolor=secondary,
            linewidth=2.2,
            alpha=0.9,
            zorder=3,
        )
        ax.add_patch(lock_body)

        rocket_body = Polygon(
            [[0.5, 0.84], [0.45, 0.66], [0.55, 0.66]],
            closed=True,
            facecolor="#ffffff",
            edgecolor=secondary,
            linewidth=1.5,
            zorder=5,
        )
        rocket_fuselage = Polygon(
            [[0.46, 0.66], [0.54, 0.66], [0.54, 0.52], [0.46, 0.52]],
            closed=True,
            facecolor=secondary,
            edgecolor="#ffffff",
            linewidth=1.2,
            zorder=5,
        )
        fin_left = Polygon(
            [[0.46, 0.57], [0.40, 0.50], [0.46, 0.52]],
            closed=True,
            facecolor=primary,
            edgecolor=secondary,
            linewidth=1.2,
            zorder=4,
        )
        fin_right = Polygon(
            [[0.54, 0.57], [0.60, 0.50], [0.54, 0.52]],
            closed=True,
            facecolor=primary,
            edgecolor=secondary,
            linewidth=1.2,
            zorder=4,
        )
        flame = Polygon(
            [[0.475, 0.52], [0.525, 0.52], [0.50, 0.43]],
            closed=True,
            facecolor="#f59e0b",
            edgecolor="none",
            zorder=6,
        )
        ax.add_patch(fin_left)
        ax.add_patch(fin_right)
        ax.add_patch(rocket_fuselage)
        ax.add_patch(rocket_body)
        ax.add_patch(flame)

    elif any(k in c for k in ("hexagono", "rede", "dados", "rag", "ia", "tecnologico", "tech")):
        outer = RegularPolygon(
            (0.5, 0.56),
            numVertices=6,
            radius=0.22,
            orientation=0,
            facecolor=primary,
            edgecolor=secondary,
            linewidth=2.5,
            alpha=0.85,
        )
        inner = RegularPolygon(
            (0.5, 0.56),
            numVertices=6,
            radius=0.14,
            orientation=0,
            facecolor="none",
            edgecolor="#ffffff",
            linewidth=1.2,
            alpha=0.6,
        )
        ax.add_patch(outer)
        ax.add_patch(inner)
    elif any(k in c for k in ("foguete", "crescimento", "impulso", "rapido", "seta", "futuro")):
        tri = Polygon(
            [[0.5, 0.77], [0.33, 0.38], [0.5, 0.46], [0.67, 0.38]],
            closed=True,
            facecolor=secondary,
            edgecolor="#ffffff",
            linewidth=1.5,
            alpha=0.9,
        )
        ring = Circle(
            (0.5, 0.56),
            0.22,
            facecolor=primary,
            edgecolor=secondary,
            linewidth=1.5,
            alpha=0.35,
        )
        ax.add_patch(ring)
        ax.add_patch(tri)
    elif any(k in c for k in ("escudo", "seguranca", "corporativo", "enterprise", "confianca")):
        shield = Polygon(
            [[0.5, 0.77], [0.68, 0.68], [0.64, 0.44], [0.5, 0.34], [0.36, 0.44], [0.32, 0.68]],
            closed=True,
            facecolor=primary,
            edgecolor=secondary,
            linewidth=2.5,
            alpha=0.9,
        )
        ax.add_patch(shield)
    else:
        c1 = Circle(
            (0.5, 0.56),
            0.22,
            facecolor=primary,
            edgecolor=secondary,
            linewidth=2.5,
            alpha=0.85,
        )
        c2 = Circle(
            (0.5, 0.56),
            0.15,
            facecolor="none",
            edgecolor="#ffffff",
            linewidth=1.2,
            alpha=0.55,
        )
        ax.add_patch(c1)
        ax.add_patch(c2)


@router.post("/logo")
def generate_brand_logo(payload: LogoRequest):
    """Gera um logo geometrico estilizado localmente em data/charts/ e retorna o PNG."""
    try:
        output_dir = Path("data/charts")
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = _normalize_png_name(payload.output_name, "brand_logo.png")
        out_path = output_dir / safe_name

        fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
        if not payload.transparent_bg:
            fig.patch.set_facecolor(payload.bg_color)
            ax.set_facecolor(payload.bg_color)
        else:
            fig.patch.set_alpha(0.0)
            ax.set_facecolor("none")

        _draw_logo_symbol(ax, payload.concept, payload.primary_color, payload.secondary_color)

        initial = payload.brand_name.strip()[0].upper()
        initial_y = 0.39 if _is_rocket_lock_concept(payload.concept) else 0.56
        initial_size = 18 if _is_rocket_lock_concept(payload.concept) else 28
        ax.text(
            0.5,
            initial_y,
            initial,
            color="#ffffff",
            fontsize=initial_size,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=7,
        )

        ax.text(
            0.5,
            0.25,
            payload.brand_name.strip().upper(),
            color="#ffffff",
            fontsize=14,
            fontweight="bold",
            ha="center",
            va="center",
        )

        sub_text = payload.subtitle.strip() or payload.concept.split(",")[0].strip().upper()
        if sub_text:
            ax.text(
                0.5,
                0.17,
                sub_text[:48],
                color=payload.secondary_color,
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                va="center",
            )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        plt.savefig(
            out_path,
            dpi=150,
            bbox_inches="tight",
            transparent=payload.transparent_bg,
            facecolor="none" if payload.transparent_bg else payload.bg_color,
        )
        plt.close(fig)

        return FileResponse(path=out_path, media_type="image/png", filename=out_path.name)

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao gerar logo: {exc}") from exc