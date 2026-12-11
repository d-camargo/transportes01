"""Figura B: erro pareado (ΔGEH rede − euclidiano) do PNCT 2024 com IC 95%.

Dot plot horizontal. Cada linha é um par (esquema de validação, recorte); dois
comparadores (euclid_c2 e euclid_exp) por linha, com o IC 95% do ΔGEH do
bootstrap pareado já gravado em kriging_benchmark_justo_metricas.csv.
ΔGEH negativo = a rede erra menos que o euclidiano.

Topo stdlib-only. matplotlib é importado de forma lazy.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from datetime import datetime, timezone
import json
import pathlib
import sys
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.mapa_area_estudo_2025 import (  # noqa: E402  (stdlib-only)
    calcular_sha256,
    caminho_relativo_ao_repo,
    obter_git_commit,
)
from bin.pnct_caminhos import (
    graficos_dir as pnct_graficos_dir,
    resultados_dir as pnct_resultados_dir,
)

RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"
GRAFICOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "graficos"
MANIFEST_PNCT: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "manifest.json"

CSV_METRICAS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.csv"
SAIDA_PNG: pathlib.Path = GRAFICOS_DIR / "erro_pareado_2024.png"
SAIDA_PDF: pathlib.Path = GRAFICOS_DIR / "erro_pareado_2024.pdf"

SCRIPT: str = "bin/fig_erro_pareado_2024.py"

ANO_BASE: str = "2024"
MODELO: str = "rede_exp"
BLOCO: str = "todos"
COMPARADORES: tuple[str, ...] = ("euclid_c2", "euclid_exp")
ESQUEMAS: tuple[tuple[str, str], ...] = (
    ("loocv", "LOOCV"),
    ("bloco_corredor", "Bloco corredor"),
    ("cobertura_ciclo", "Cobertura"),
)
# Limiares conferidos em bin/kriging_benchmark_justo.py (DIAS_PRINCIPAL=240, DIAS_ESTRITO=300, DIAS_MIN_DNIT=7).
RECORTES: tuple[tuple[str, str], ...] = (
    ("principal_ge240", "principal (≥ 240 dias)"),
    ("estrito_ge300", "estrito (≥ 300 dias)"),
    ("todos_ge7", "todos (≥ 7 dias)"),
)

LARGURA_CM: float = 16.0
ALTURA_CM: float = 10.0
FONTE_PT: float = 8.0

DEFAULT_FONTE_URL: str = (
    "https://servicos.dnit.gov.br/dadospnct-api/api/v1/downloads/file?path="
    "Volume%20M%C3%A9dio%20Di%C3%A1rio%20Anual%20%28VMDa%29/2024/VMDa%202024.xlsx"
)
DEFAULT_FONTE_DATA_ACESSO: str = "2026-09-07"


# ---------------------------------------------------------------------------
# Núcleo puro
# ---------------------------------------------------------------------------

def fmt_br(valor: float, casas: int = 1) -> str:
    """Formata número em pt-BR: vírgula decimal e ponto de milhar (sinal menos tipográfico)."""
    s = f"{valor:,.{casas}f}"
    s = s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    return s.replace("-", "−")


def _tem_ic(r: dict[str, Any]) -> bool:
    return all(str(r.get(c, "")).strip() != "" for c in ("delta_geh", "ic_inf", "ic_sup"))


def filtrar_metricas(linhas: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Linhas ano 2024, bloco todos, modelo rede_exp, comparador válido, com delta e IC; ordenadas.

    Ordem: esquema (ESQUEMAS), recorte (RECORTES), comparador (COMPARADORES).
    """
    ord_esq = {k: i for i, (k, _) in enumerate(ESQUEMAS)}
    ord_rec = {k: i for i, (k, _) in enumerate(RECORTES)}
    ord_cmp = {k: i for i, k in enumerate(COMPARADORES)}
    sel = [
        r for r in linhas
        if r.get("ano_base") == ANO_BASE and r.get("bloco_oficial") == BLOCO and r.get("modelo") == MODELO
        and r.get("comparador") in ord_cmp and r.get("esquema") in ord_esq and r.get("recorte") in ord_rec
        and _tem_ic(r)
    ]
    chaves = [(r["esquema"], r["recorte"], r["comparador"]) for r in sel]
    if len(chaves) != len(set(chaves)):
        raise ValueError("Combinação (esquema, recorte, comparador) duplicada no CSV de métricas")
    sel.sort(key=lambda r: (ord_esq[r["esquema"]], ord_rec[r["recorte"]], ord_cmp[r["comparador"]]))
    return sel


def agrupar_linhas(sel: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agrupa por (esquema, recorte): uma linha do gráfico por grupo, com n e os comparadores.

    O n é o de cada linha do CSV; se os dois comparadores divergirem em n, levanta erro.
    """
    rot_esq = dict(ESQUEMAS)
    rot_rec = dict(RECORTES)
    grupos: dict[tuple[str, str], dict[str, Any]] = {}
    for r in sel:
        k = (r["esquema"], r["recorte"])
        g = grupos.setdefault(k, {
            "esquema": r["esquema"], "esquema_rotulo": rot_esq[r["esquema"]],
            "recorte": r["recorte"], "recorte_rotulo": rot_rec[r["recorte"]],
            "n": int(r["n"]), "comparadores": {},
        })
        if int(r["n"]) != g["n"]:
            raise ValueError(f"n divergente entre comparadores em {k}")
        g["comparadores"][r["comparador"]] = {
            "delta": float(r["delta_geh"]), "ic_inf": float(r["ic_inf"]), "ic_sup": float(r["ic_sup"]),
        }
    return list(grupos.values())


def rotulo_linha(g: dict[str, Any]) -> str:
    return f"{g['recorte_rotulo']}, n = {fmt_br(g['n'], 0)}"


def montar_dados_plotados(sel: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Três pontos por linha do CSV (delta, ic_inf, ic_sup): serie = comparador, x = recorte."""
    dados: list[dict[str, Any]] = []
    for r in sel:
        for campo in ("delta_geh", "ic_inf", "ic_sup"):
            dados.append({
                "serie": r["comparador"],
                "x": r["recorte"],
                "y": float(r[campo]),
                "esquema": r["esquema"],
                "campo": campo,
            })
    return dados


# ---------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------

def desenhar(grupos: Sequence[dict[str, Any]], caminho_png: pathlib.Path, caminho_pdf: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": FONTE_PT, "axes.labelsize": FONTE_PT,
        "xtick.labelsize": FONTE_PT, "ytick.labelsize": FONTE_PT, "legend.fontsize": FONTE_PT,
    })
    cinza = "#222222"
    fig, ax = plt.subplots(figsize=(LARGURA_CM / 2.54, ALTURA_CM / 2.54))
    fig.subplots_adjust(left=0.36, right=0.975, top=0.915, bottom=0.255)

    # posições verticais (0 no topo): cabeçalho de esquema + linhas, com folga entre esquemas
    y = 0.0
    posicoes: list[float] = []
    cabecalhos: list[tuple[float, str]] = []
    esq_atual = None
    for g in grupos:
        if g["esquema"] != esq_atual:
            if esq_atual is not None:
                y += 0.55
            cabecalhos.append((y, g["esquema_rotulo"]))
            y += 1.0
            esq_atual = g["esquema"]
        posicoes.append(y)
        y += 1.25

    deslocamento = {"euclid_c2": -0.23, "euclid_exp": 0.23}
    estilo = {
        "euclid_c2": {"marker": "o", "mfc": cinza},
        "euclid_exp": {"marker": "s", "mfc": "white"},
    }
    for g, yy in zip(grupos, posicoes):
        for comp, v in g["comparadores"].items():
            yc = yy + deslocamento[comp]
            ax.plot([v["ic_inf"], v["ic_sup"]], [yc, yc], color=cinza, linewidth=1.1,
                    solid_capstyle="butt", zorder=3)
            for ext in (v["ic_inf"], v["ic_sup"]):
                ax.plot([ext, ext], [yc - 0.09, yc + 0.09], color=cinza, linewidth=1.0, zorder=3)
            ax.plot([v["delta"]], [yc], linestyle="none", marker=estilo[comp]["marker"], markersize=4.8,
                    markerfacecolor=estilo[comp]["mfc"], markeredgecolor=cinza, markeredgewidth=1.0, zorder=4)

    ax.axvline(0.0, color=cinza, linewidth=0.9, zorder=2)

    xs = [v[k] for g in grupos for v in g["comparadores"].values() for k in ("ic_inf", "ic_sup")]
    xmin = min(-16.0, min(xs) - 0.5)
    xmax = max(7.0, max(xs) + 0.5)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(y - 0.4, -0.7)  # invertido: primeira linha no topo

    ax.set_yticks(posicoes)
    ax.set_yticklabels([rotulo_linha(g) for g in grupos])
    ax.tick_params(axis="y", length=0, pad=6)
    for yc, rot in cabecalhos:
        fig.text(0.012, ax.transData.transform((0, yc))[1] / fig.bbox.height, rot, ha="left", va="center",
                fontsize=FONTE_PT, fontweight="bold", color=cinza, clip_on=False)
        ax.axhline(yc, color="#dddddd", linewidth=0.5, zorder=1)

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt_br(v, 0)))
    ax.set_xticks(range(int(xmin // 2 * 2), int(xmax) + 1, 2))
    ax.set_xlabel("ΔGEH (GEH rede − GEH euclidiano)")
    ax.xaxis.grid(True, color="#e2e2e2", linewidth=0.5)
    ax.yaxis.grid(False)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.tick_params(axis="x", length=3, width=0.6)

    ax.text(0.0, 1.015, "← rede melhor", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=FONTE_PT, color=cinza)
    ax.text(1.0, 1.015, "euclidiano melhor →", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FONTE_PT, color=cinza)

    legenda = [
        Line2D([0], [0], marker="o", color=cinza, markerfacecolor=cinza, markeredgecolor=cinza, markersize=5.2,
               linewidth=1.1, label="vs. euclidiano C2 (esférico ou exponencial)"),
        Line2D([0], [0], marker="s", color=cinza, markerfacecolor="white", markeredgecolor=cinza, markersize=5.2,
               linewidth=1.1, label="vs. euclidiano exponencial"),
    ]
    fig.legend(handles=legenda, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               title="Marcador: ΔGEH; barra: intervalo de confiança de 95%", title_fontsize=FONTE_PT)

    caminho_png.parent.mkdir(parents=True, exist_ok=True)
    caminho_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho_png, dpi=300, metadata={"Software": None})
    fig.savefig(caminho_pdf, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)


# ---------------------------------------------------------------------------
# Proveniência e CLI
# ---------------------------------------------------------------------------

def prov_grafico(
    arquivo_origem: dict[str, str],
    grafico: dict[str, str],
    grafico_pdf: dict[str, str],
    sel: Sequence[dict[str, Any]],
    entradas: dict[str, Any],
    fonte_url: str,
    fonte_data_acesso: str,
    gerado_em: str,
) -> dict[str, Any]:
    n_sig = sum(1 for r in sel if float(r["ic_sup"]) < 0.0 or float(r["ic_inf"]) > 0.0)
    return {
        "fonte_url": fonte_url,
        "fonte_data_acesso": fonte_data_acesso,
        "arquivo_origem": {
            "caminho": caminho_relativo_ao_repo(arquivo_origem["caminho"]),
            "sha256": arquivo_origem["sha256"],
        },
        "recorte": (
            f"PNCT VMDa {ANO_BASE}, modelo {MODELO}, bloco_oficial={BLOCO}; comparadores {', '.join(COMPARADORES)}; "
            "esquemas loocv, bloco_corredor, cobertura_ciclo; recortes principal_ge240, estrito_ge300, todos_ge7; "
            f"{len(sel)} combinações com delta_geh e IC 95% preenchidos"
        ),
        "dados_plotados": montar_dados_plotados(sel),
        "grafico": {
            "arquivo": caminho_relativo_ao_repo(grafico["arquivo"]),
            "sha256": grafico["sha256"],
        },
        "grafico_pdf": {
            "arquivo": caminho_relativo_ao_repo(grafico_pdf["arquivo"]),
            "sha256": grafico_pdf["sha256"],
        },
        "alt_sugerido": (
            "Gráfico de pontos horizontal com a diferença de GEH (rede menos euclidiano) e seu intervalo de "
            "confiança de 95%, por esquema de validação (LOOCV, bloco corredor, cobertura) e recorte, "
            f"para dois comparadores euclidianos; {n_sig} de {len(sel)} intervalos não incluem o zero."
        ),
        "entradas": entradas,
        "gerado_em": gerado_em,
        "script": SCRIPT,
    }


def _timestamp_reaproveitado(prov_path: pathlib.Path, sha: str) -> str:
    if prov_path.exists():
        try:
            prev = json.loads(prov_path.read_text(encoding="utf-8"))
            if prev.get("grafico", {}).get("sha256") == sha and prev.get("gerado_em"):
                return str(prev["gerado_em"])
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def executar(
    caminho_metricas: pathlib.Path | None = None,
    saida_png: pathlib.Path | None = None,
    saida_pdf: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    res_dir = pnct_resultados_dir()
    graf_dir = pnct_graficos_dir()
    if caminho_metricas is None:
        caminho_metricas = res_dir / "kriging_benchmark_justo_metricas.csv"
    if saida_png is None:
        saida_png = graf_dir / "erro_pareado_2024.png"
    if saida_pdf is None:
        saida_pdf = graf_dir / "erro_pareado_2024.pdf"

    with open(caminho_metricas, encoding="utf-8") as f:
        sel = filtrar_metricas(list(csv.DictReader(f)))
    if not sel:
        raise ValueError("Nenhuma linha de métricas selecionada")
    grupos = agrupar_linhas(sel)
    desenhar(grupos, saida_png, saida_pdf)
    sha_png = calcular_sha256(saida_png)
    sha_pdf = calcular_sha256(saida_pdf)
    sha_csv = calcular_sha256(caminho_metricas)

    commit = obter_git_commit()
    entradas = {
        "kriging_benchmark_justo_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_metricas), "sha256": sha_csv, "commit": commit,
        }
    }
    fonte_url, fonte_data = DEFAULT_FONTE_URL, DEFAULT_FONTE_DATA_ACESSO
    try:
        man = json.loads(MANIFEST_PNCT.read_text(encoding="utf-8"))
        ent = next(a for a in man["arquivos"] if a.get("arquivo_local") == "raw/pnct-vmda/VMDa_2024.xlsx")
        fonte_url, fonte_data = ent["url"], ent["data_acesso"]
    except Exception:
        pass

    prov_path = saida_png.with_suffix(".prov.json")
    prov = prov_grafico(
        arquivo_origem={"caminho": str(caminho_metricas), "sha256": sha_csv},
        grafico={"arquivo": str(saida_png), "sha256": sha_png},
        grafico_pdf={"arquivo": str(saida_pdf), "sha256": sha_pdf},
        sel=sel, entradas=entradas, fonte_url=fonte_url, fonte_data_acesso=fonte_data,
        gerado_em=_timestamp_reaproveitado(prov_path, sha_png),
    )
    prov_path.write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return sel


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Figura B: erro pareado 2024 (ΔGEH rede − euclidiano).")
    parser.add_argument("--metricas", type=pathlib.Path, default=None)
    parser.add_argument("--saida-png", type=pathlib.Path, default=None)
    parser.add_argument("--saida-pdf", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    sel = executar(
        caminho_metricas=args.metricas,
        saida_png=args.saida_png,
        saida_pdf=args.saida_pdf,
    )
    for r in sel:
        print(r["esquema"], r["recorte"], r["comparador"], r["n"], r["delta_geh"], r["ic_inf"], r["ic_sup"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
