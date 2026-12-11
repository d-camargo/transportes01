"""Figura A: semivariogramas empíricos e ajustados do PNCT 2024 (euclidiano × rede).

Reproduz, a partir dos CSVs do benchmark justo, o semivariograma empírico de
ln(VMDa) dos 60 postos do recorte principal (>= 240 dias) de 2024 nas duas
métricas de distância, e sobrepõe as curvas ajustadas do ajuste global
(esquema cobertura_ciclo). Guarda de consistência: reajustar o modelo nas
matrizes globais tem que reproduzir os parâmetros gravados no CSV.

Linhagens cl_dnit: o benchmark camada 0 não grava ajuste global no CSV de
variogramas; o ajuste é calculado aqui (mesma rotina do benchmark) e os
parâmetros ficam registrados no .prov.json desta saída.

Topo stdlib-only. numpy/scipy/matplotlib são importados de forma lazy.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from datetime import datetime, timezone
import json
import math
import os
import pathlib
import sys
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.leitura_grafico import (  # noqa: E402  (stdlib-only)
    fmt_br as lg_fmt_br,
    gravar_leitura,
    item,
    ler_csv,
)
from bin.mapa_area_estudo_2025 import (  # noqa: E402  (stdlib-only)
    calcular_sha256,
    caminho_relativo_ao_repo,
    obter_git_commit,
    prov_resultado,
)
from bin.pnct_caminhos import (
    eh_cl_dnit,
    graficos_dir as pnct_graficos_dir,
    linhagem as pnct_linhagem,
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"
GRAFICOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "graficos"
MANIFEST_PNCT: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "manifest.json"

CSV_BENCHMARK: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
CSV_DISTANCIAS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_distancias.csv"
CSV_VARIOGRAMAS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_variogramas.csv"
SAIDA_CSV: pathlib.Path = RESULTADOS_DIR / "semivariograma_empirico_2024.csv"
SAIDA_PNG: pathlib.Path = GRAFICOS_DIR / "semivariogramas_2024.png"
SAIDA_PDF: pathlib.Path = GRAFICOS_DIR / "semivariogramas_2024.pdf"

SCRIPT: str = "bin/fig_semivariogramas_2024.py"

ANO_BASE: str = "2024"
RECORTE: str = "principal_ge240"
N_POSTOS_ESPERADO: int = 60
# Espelham bin/kriging_benchmark_justo.py (N_CLASSES, MIN_PARES).
N_CLASSES: int = 10
MIN_PARES: int = 30

# Tolerâncias da guarda (CSV grava 4 casas; o otimizador tem ruído numérico).
TOL_PEPITA: float = 1e-4
TOL_PATAMAR: float = 1e-4
TOL_ALCANCE_M: float = 1.0

TIPOS_DISTANCIA: tuple[str, ...] = ("euclidiana", "rede")
COLUNAS_CSV: tuple[str, ...] = (
    "ano_base", "tipo_distancia", "classe", "d_media_km", "gamma", "n_pares", "usada_no_ajuste",
)
COLUNAS_CSV_PARAMETROS: tuple[str, ...] = (
    "modelo", "familia", "pepita", "patamar", "alcance_m", "alcance_km", "razao_pepita_patamar",
)

LARGURA_CM: float = 16.0
ALTURA_CM: float = 8.6
FONTE_PT: float = 8.0

DEFAULT_FONTE_URL: str = (
    "https://servicos.dnit.gov.br/dadospnct-api/api/v1/downloads/file?path="
    "Volume%20M%C3%A9dio%20Di%C3%A1rio%20Anual%20%28VMDa%29/2024/VMDa%202024.xlsx"
)
DEFAULT_FONTE_DATA_ACESSO: str = "2026-09-07"


# ---------------------------------------------------------------------------
# Núcleo puro
# ---------------------------------------------------------------------------

def fmt_br(valor: float, casas: int = 2) -> str:
    """Formata número em pt-BR: vírgula decimal e ponto de milhar."""
    s = f"{valor:,.{casas}f}"
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def selecionar_postos(
    linhas_benchmark: Sequence[dict[str, Any]],
    n_esperado: int | None = None,
) -> list[dict[str, Any]]:
    """Os postos (loocv, principal_ge240, 2024) com y = ln(vmda_medido), na ordem do CSV."""
    if n_esperado is None:
        n_esperado = N_POSTOS_ESPERADO
    postos: list[dict[str, Any]] = []
    vistos: set[str] = set()
    for r in linhas_benchmark:
        if (r.get("ano_base"), r.get("esquema"), r.get("recorte")) != (ANO_BASE, "loocv", RECORTE):
            continue
        id_posto = str(r["id_posto"]).strip()
        if id_posto in vistos:
            raise ValueError(f"id_posto duplicado: {id_posto}")
        vistos.add(id_posto)
        vmda = float(r["vmda_medido"])
        if not vmda > 0:
            raise ValueError(f"vmda_medido não positivo no posto {id_posto}: {vmda}")
        postos.append({"id_posto": id_posto, "vmda_medido": vmda, "y_log": math.log(vmda)})
    if len(postos) != n_esperado:
        raise ValueError(f"Esperados {n_esperado} postos, obtidos {len(postos)}")
    return postos


def matrizes_distancia(ids: Sequence[str], linhas_dist: Sequence[dict[str, Any]]) -> tuple[Any, Any]:
    """Matrizes simétricas (euclidiana, rede) em metros, na ordem de `ids`. Par ausente é erro."""
    import numpy as np

    idx = {k: i for i, k in enumerate(ids)}
    n = len(ids)
    de = np.full((n, n), np.nan)
    dr = np.full((n, n), np.nan)
    np.fill_diagonal(de, 0.0)
    np.fill_diagonal(dr, 0.0)
    for r in linhas_dist:
        a, b = r["id_posto_a"], r["id_posto_b"]
        if a in idx and b in idx:
            i, j = idx[a], idx[b]
            de[i, j] = de[j, i] = float(r["d_euclid_m"])
            dr[i, j] = dr[j, i] = float(r["d_rede_m"])
    if np.isnan(de).any() or np.isnan(dr).any():
        raise ValueError("Matriz de distância com pares ausentes ou desconectados")
    return de, dr


def gamma_modelo(h: float, pepita: float, patamar: float, alcance: float, familia: str) -> float:
    """Semivariância teórica, igual a ModeloVariograma.gamma (bin/kriging_benchmark_2025.py).

    `patamar` é o patamar total (pepita + contribuição) e `alcance` é prático
    no exponencial (gamma(a) ~ 95% da contribuição) e o alcance de fato no esférico.
    """
    if h <= 0:
        return 0.0
    c = max(0.0, patamar - pepita)
    if familia in ("exponencial", "exponential"):
        return pepita + c * (1.0 - math.exp(-3.0 * h / alcance))
    if familia in ("esferico", "spherical"):
        if h > alcance:
            return pepita + c
        r = h / alcance
        return pepita + c * (1.5 * r - 0.5 * r**3)
    raise ValueError(f"Família desconhecida: {familia}")


def parametros_ajustados(linhas_variogramas: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Linhas globais de cobertura_ciclo/principal_ge240/2024 por modelo."""
    out: dict[str, dict[str, Any]] = {}
    for r in linhas_variogramas:
        if (r["ano_base"], r["esquema"], r["recorte"], r["dobra"]) != (
            ANO_BASE, "cobertura_ciclo", RECORTE, "global",
        ):
            continue
        out[r["modelo"]] = {
            "familia": r["familia"],
            "pepita": float(r["pepita"]),
            "patamar": float(r["patamar"]),
            "alcance_m": float(r["alcance"]),
        }
    faltam = {"rede_exp", "euclid_exp"} - set(out)
    if faltam:
        raise ValueError(f"Modelos globais ausentes no CSV de variogramas: {sorted(faltam)}")
    return out


def comparar_ajuste(recalculado: dict[str, Any], csv_: dict[str, Any]) -> dict[str, Any]:
    """Compara pepita/patamar/alcance recalculados com o CSV; devolve diferenças e `ok`."""
    d_pep = abs(recalculado["pepita"] - csv_["pepita"])
    d_pat = abs(recalculado["patamar"] - csv_["patamar"])
    d_alc = abs(recalculado["alcance_m"] - csv_["alcance_m"])
    return {
        "dif_pepita": d_pep,
        "dif_patamar": d_pat,
        "dif_alcance_m": d_alc,
        "ok": d_pep <= TOL_PEPITA and d_pat <= TOL_PATAMAR and d_alc <= TOL_ALCANCE_M,
    }


def linhas_empirico(tipo: str, h: Sequence[float], gamma: Sequence[float], n_pares: Sequence[int],
                    min_pares: int = MIN_PARES) -> list[dict[str, str]]:
    """Linhas do CSV de saída para um tipo de distância (h em metros)."""
    linhas: list[dict[str, str]] = []
    for k, (hh, g, n) in enumerate(zip(h, gamma, n_pares), start=1):
        linhas.append({
            "ano_base": ANO_BASE,
            "tipo_distancia": tipo,
            "classe": str(k),
            # str(round(...)) (sem zeros à direita) para que x do prov == célula do CSV
            "d_media_km": str(round(float(hh) / 1000.0, 3)),
            "gamma": str(round(float(g), 6)),
            "n_pares": str(int(n)),
            "usada_no_ajuste": "1" if int(n) >= min_pares else "0",
        })
    return linhas


def montar_dados_plotados(linhas_csv: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Um ponto por classe empírica: serie = tipo de distância, x = d_media_km, y = gamma."""
    return [
        {
            "serie": r["tipo_distancia"],
            "x": str(float(r["d_media_km"])),
            "y": float(r["gamma"]),
            "classe": int(r["classe"]),
        }
        for r in linhas_csv
    ]


# ---------------------------------------------------------------------------
# Cálculo (numpy/scipy)
# ---------------------------------------------------------------------------

def calcular(
    caminho_benchmark: pathlib.Path | None = None,
    caminho_dist: pathlib.Path | None = None,
    caminho_vario: pathlib.Path | None = None,
    n_esperado: int | None = None,
    linhagem_val: str | None = None,
) -> dict[str, Any]:
    """Empíricos, ajuste recalculado e guarda de consistência. Levanta se a guarda falhar."""
    import numpy as np

    from bin.network_kriging_benchmark_2025 import ajustar_dobra_d, variograma_empirico_d

    if linhagem_val is None:
        if caminho_benchmark is not None and "cl_dnit" in str(caminho_benchmark):
            linhagem_val = "cl_dnit"
        else:
            linhagem_val = pnct_linhagem()

    res_dir = pnct_resultados_dir(linhagem_val)
    if caminho_benchmark is None:
        caminho_benchmark = res_dir / "kriging_benchmark_justo.csv"
    if caminho_dist is None:
        caminho_dist = res_dir / "kriging_benchmark_justo_distancias.csv"
    if caminho_vario is None:
        caminho_vario = res_dir / "kriging_benchmark_justo_variogramas.csv"
    if n_esperado is None:
        n_esperado = n_postos_funil(ANO_BASE, "ramo_principal_ge240", linhagem_val=linhagem_val)

    with open(caminho_benchmark, encoding="utf-8") as f:
        postos = selecionar_postos(list(csv.DictReader(f)), n_esperado=n_esperado)
    with open(caminho_dist, encoding="utf-8") as f:
        de, dr = matrizes_distancia([p["id_posto"] for p in postos], list(csv.DictReader(f)))
    # Linhagens cl_dnit: o benchmark camada 0 não grava linhas globais
    # (esquema cobertura_ciclo/dobra global) no CSV de variogramas — o ajuste
    # global é feito AQUI, com a mesma rotina do benchmark, e os parâmetros
    # ficam registrados no .prov.json desta saída.
    ajuste_local = eh_cl_dnit(linhagem_val)
    par_csv: dict[str, dict[str, Any]] = {}
    if not ajuste_local:
        with open(caminho_vario, encoding="utf-8") as f:
            par_csv = parametros_ajustados(list(csv.DictReader(f)))

    y = np.array([p["y_log"] for p in postos], dtype=float)
    linhas: list[dict[str, str]] = []
    guarda: dict[str, Any] = {}
    for tipo, D, modelo_csv in (("euclidiana", de, "euclid_exp"), ("rede", dr, "rede_exp")):
        ve = variograma_empirico_d(D, y, n_classes=N_CLASSES)
        linhas.extend(linhas_empirico(tipo, ve.h, ve.gamma, ve.n_pares))
        res = ajustar_dobra_d(D, y, n_classes=N_CLASSES, min_pares=MIN_PARES)
        if res.modelo is None:
            raise RuntimeError(f"Ajuste global falhou para {tipo}: {res.motivo}")
        recalc = {
            "pepita": float(res.modelo.pepita),
            "patamar": float(res.modelo.patamar),
            "alcance_m": float(res.modelo.alcance),
        }
        if ajuste_local:
            par_csv[modelo_csv] = {
                "familia": str(res.modelo.tipo),
                "pepita": recalc["pepita"],
                "patamar": recalc["patamar"],
                "alcance_m": recalc["alcance_m"],
            }
            guarda[modelo_csv] = {
                "csv": None,
                "recalculado": recalc,
                "ok": True,
                "nota": (
                    "linhagem cl_dnit: sem linhas globais em kriging_benchmark_justo_variogramas.csv; "
                    "ajuste global calculado neste script e registrado no .prov.json"
                ),
            }
        else:
            cmp = comparar_ajuste(recalc, par_csv[modelo_csv])
            guarda[modelo_csv] = {"csv": par_csv[modelo_csv], "recalculado": recalc, **cmp}
    if not ajuste_local and not all(g["ok"] for g in guarda.values()):
        raise RuntimeError(
            "Guarda de consistência falhou: o ajuste recalculado não reproduz o CSV de variogramas "
            "(recorte errado?): " + json.dumps(guarda, default=float)
        )
    return {"linhas": linhas, "parametros": par_csv, "guarda": guarda, "n_postos": len(postos)}


# ---------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------

def _fmt_eixo(casas: int):
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda v, _pos: fmt_br(v, casas))


def desenhar(
    linhas: Sequence[dict[str, str]],
    parametros: dict[str, dict[str, Any]],
    caminho_png: pathlib.Path,
    caminho_pdf: pathlib.Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": FONTE_PT,
        "axes.labelsize": FONTE_PT,
        "xtick.labelsize": FONTE_PT,
        "ytick.labelsize": FONTE_PT,
        "axes.titlesize": FONTE_PT,
        "legend.fontsize": FONTE_PT,
    })
    cinza = "#222222"
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(LARGURA_CM / 2.54, ALTURA_CM / 2.54))
    fig.subplots_adjust(left=0.20, right=0.985, top=0.93, bottom=0.28, wspace=0.07)

    paineis = (
        ("euclidiana", "Distância euclidiana", ("euclid_exp",), 1800.0, 500),
        ("rede", "Distância em rede", ("rede_exp",), 3200.0, 1000),
    )
    for ax, (tipo, titulo, modelos, xmax, passo) in zip(axes, paineis):
        pts = [r for r in linhas if r["tipo_distancia"] == tipo]
        h = np.array([float(r["d_media_km"]) for r in pts])
        g = np.array([float(r["gamma"]) for r in pts])
        n = [int(r["n_pares"]) for r in pts]
        usada = [r["usada_no_ajuste"] == "1" for r in pts]

        # patamar (linha fina pontilhada) e curvas ajustadas
        base = parametros[modelos[0]]
        ax.axhline(base["patamar"], color="#777777", linestyle=(0, (1, 2)), linewidth=0.8, zorder=1)
        hh = np.linspace(0.0, xmax, 400)
        for modelo in modelos:
            p = parametros[modelo]
            curva = [gamma_modelo(x * 1000.0, p["pepita"], p["patamar"], p["alcance_m"], p["familia"]) for x in hh]
            ax.plot(hh, curva, color=cinza, linestyle="-", linewidth=1.3, zorder=2)

        # pontos empíricos: cheios se n >= MIN_PARES, vazados caso contrário
        for x, yv, u in zip(h, g, usada):
            ax.scatter(x, yv, s=22, marker="o", zorder=4, linewidths=0.9, edgecolors=cinza,
                       facecolors=cinza if u else "white")
        # n de pares em duas linhas alternadas no topo do painel (evita colisão com curva e vizinhos)
        for i, (x, k) in enumerate(zip(h, n)):
            perto_borda = x < 0.08 * xmax  # rótulo centrado invadiria o eixo y
            ax.text(0.012 * xmax if perto_borda else x, 1.31 if i % 2 == 0 else 1.22, fmt_br(k, 0),
                    ha="left" if perto_borda else "center", va="center",
                    fontsize=FONTE_PT, color="#444444", zorder=5)

        # anotação dos parâmetros (pepita, patamar, alcance prático)
        txt = (f"Pepita: {fmt_br(base['pepita'], 2)}\n"
               f"Patamar: {fmt_br(base['patamar'], 2)}\n"
               f"Alcance: {fmt_br(base['alcance_m'] / 1000.0, 0)} km")
        ax.text(0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FONTE_PT, color=cinza, linespacing=1.25,
                bbox={"boxstyle": "square,pad=0.35", "facecolor": "white", "edgecolor": "#aaaaaa", "linewidth": 0.5},
                zorder=6)

        ax.set_title(titulo, loc="left", pad=4)
        ax.set_xlim(0.0, xmax)
        ax.set_ylim(0.0, 1.38)
        ax.set_xticks(np.arange(0, xmax + 1, passo))
        ax.xaxis.set_major_formatter(_fmt_eixo(0))
        ax.set_xlabel("Distância (km)")
        ax.yaxis.grid(True, color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.xaxis.grid(False)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        ax.tick_params(axis="both", length=3, width=0.6)

    axes[0].yaxis.set_major_formatter(_fmt_eixo(1))
    axes[0].set_yticks(np.arange(0.0, 1.21, 0.2))
    axes[0].set_ylabel("Semivariância\nde ln(VMDa)\n(adimensional)", rotation=0, ha="right", va="center", labelpad=5)
    axes[1].tick_params(axis="y", labelleft=False)

    tem_vazado = any(r["usada_no_ajuste"] == "0" for r in linhas)
    legenda = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cinza, markeredgecolor=cinza,
               markersize=5, label=f"Classe usada no ajuste (≥ {MIN_PARES} pares)"),
    ]
    if tem_vazado:  # a legenda só anuncia o que existe na figura
        legenda.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=cinza,
                              markersize=5, label=f"Classe fora do ajuste (< {MIN_PARES} pares)"))
    legenda += [
        Line2D([0], [0], color=cinza, lw=1.3, label="Modelo exponencial ajustado"),
        Line2D([0], [0], color="#777777", lw=0.8, linestyle=(0, (1, 2)), label="Patamar"),
        Line2D([0], [0], color="none", label="Números no topo: pares por classe"),
    ]
    fig.legend(handles=legenda, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.5, handlelength=2.2)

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
    linhas_csv: Sequence[dict[str, Any]],
    parametros: dict[str, dict[str, Any]],
    guarda: dict[str, Any],
    entradas: dict[str, Any],
    fonte_url: str,
    fonte_data_acesso: str,
    gerado_em: str,
    n_postos: int = N_POSTOS_ESPERADO,
    curvas_fonte: str = "curvas: ajuste global (esquema cobertura_ciclo)",
) -> dict[str, Any]:
    n_ok = sum(1 for r in linhas_csv if r["usada_no_ajuste"] == "1")
    return {
        "fonte_url": fonte_url,
        "fonte_data_acesso": fonte_data_acesso,
        "arquivo_origem": {
            "caminho": caminho_relativo_ao_repo(arquivo_origem["caminho"]),
            "sha256": arquivo_origem["sha256"],
        },
        "recorte": (
            f"PNCT VMDa {ANO_BASE}, recorte {RECORTE} (>= 240 dias de medição), {n_postos} postos, "
            f"y = ln(VMDa medido); {N_CLASSES} classes de distância, MIN_PARES = {MIN_PARES}; "
            f"{curvas_fonte}"
        ),
        "dados_plotados": montar_dados_plotados(linhas_csv),
        "grafico": {
            "arquivo": caminho_relativo_ao_repo(grafico["arquivo"]),
            "sha256": grafico["sha256"],
        },
        "grafico_pdf": {
            "arquivo": caminho_relativo_ao_repo(grafico_pdf["arquivo"]),
            "sha256": grafico_pdf["sha256"],
        },
        "alt_sugerido": (
            f"Dois painéis com o semivariograma empírico de ln(VMDa) de {n_postos} postos do PNCT 2024, "
            "por distância euclidiana e por distância em rede, com o modelo exponencial ajustado "
            f"sobreposto ({n_ok} de {len(linhas_csv)} classes com pelo menos {MIN_PARES} pares)."
        ),
        "parametros_ajustados": {
            k: parametros[k] for k in ("euclid_exp", "rede_exp")
        },
        "guarda_consistencia": guarda,
        "entradas": entradas,
        "gerado_em": gerado_em,
        "script": SCRIPT,
    }


def _timestamp_reaproveitado(prov_path: pathlib.Path, sha: str) -> str:
    if prov_path.exists():
        try:
            prev = json.loads(prov_path.read_text(encoding="utf-8"))
            if (prev.get("sha256") == sha or prev.get("csv_sha256") == sha
                    or prev.get("grafico", {}).get("sha256") == sha) and prev.get("gerado_em"):
                return str(prev["gerado_em"])
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def gerar_parametros_csv(
    parametros: dict[str, dict[str, Any]],
    saida_csv_params: pathlib.Path,
    prov_existente_grafico: pathlib.Path | None = None,
    caminho_benchmark: pathlib.Path | None = None,
    caminho_dist: pathlib.Path | None = None,
    caminho_vario: pathlib.Path | None = None,
    entradas: dict[str, Any] | None = None,
    versoes: dict[str, str] | None = None,
    commit: str = "",
    root: pathlib.Path = ROOT,
) -> pathlib.Path:
    """Gera semivariogramas_2024_parametros.csv (+ prov) conferido contra parametros_ajustados (Decisões 4, 11)."""
    prov_params: dict[str, Any] = {}
    if prov_existente_grafico is not None and prov_existente_grafico.exists():
        prov_data = json.loads(prov_existente_grafico.read_text(encoding="utf-8"))
        prov_params = prov_data.get("parametros_ajustados", {})
        if entradas is None and prov_data.get("entradas"):
            entradas = dict(prov_data["entradas"])
            if not commit:
                commit = prov_data.get("entradas", {}).get("kriging_benchmark_justo", {}).get("commit", "")

    for mod in ("euclid_exp", "rede_exp"):
        if mod not in parametros:
            raise RuntimeError(f"Modelo {mod} ausente nos parâmetros recalculados: {sorted(parametros)}")
        if prov_params and mod in prov_params:
            p_recalc = parametros[mod]
            p_prov = prov_params[mod]
            dif_pep = abs(p_recalc["pepita"] - p_prov["pepita"])
            dif_pat = abs(p_recalc["patamar"] - p_prov["patamar"])
            dif_alc = abs(p_recalc["alcance_m"] - p_prov["alcance_m"])
            if dif_pep > TOL_PEPITA or dif_pat > TOL_PATAMAR or dif_alc > TOL_ALCANCE_M:
                raise RuntimeError(
                    f"Parâmetros recalculados divergem de parametros_ajustados do prov em {mod}: "
                    f"recalculado={p_recalc}, prov={p_prov}"
                )

    linhas: list[dict[str, str]] = []
    for mod in ("euclid_exp", "rede_exp"):
        p = parametros[mod]
        pep = float(p["pepita"])
        pat = float(p["patamar"])
        alc_m = float(p["alcance_m"])
        alc_km = alc_m / 1000.0
        razao = pep / pat
        linhas.append({
            "modelo": mod,
            "familia": str(p["familia"]),
            "pepita": str(pep),
            "patamar": str(pat),
            "alcance_m": str(alc_m),
            "alcance_km": str(alc_km),
            "razao_pepita_patamar": str(razao),
        })

    saida_csv_params.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_csv_params, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS_CSV_PARAMETROS, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)
    sha_csv = calcular_sha256(saida_csv_params)

    if not commit:
        commit = obter_git_commit()
    if entradas is None:
        entradas = {
            nome: {"caminho": caminho_relativo_ao_repo(p), "sha256": calcular_sha256(p), "commit": commit}
            for nome, p in (
                ("kriging_benchmark_justo", caminho_benchmark),
                ("kriging_benchmark_justo_distancias", caminho_dist),
                ("kriging_benchmark_justo_variogramas", caminho_vario),
            )
            if p is not None and pathlib.Path(p).exists()
        }
    constantes = {
        "ano_base": ANO_BASE,
        "recorte": RECORTE,
        "modelos": ["euclid_exp", "rede_exp"],
        "tol_pepita": TOL_PEPITA,
        "tol_patamar": TOL_PATAMAR,
        "tol_alcance_m": TOL_ALCANCE_M,
    }
    if versoes is None:
        try:
            import numpy
            import scipy
            versoes = {"numpy": numpy.__version__, "scipy": scipy.__version__}
        except Exception:
            versoes = {}

    prov_path = saida_csv_params.with_suffix(".prov.json")
    prov_data = prov_resultado(
        caminho_csv=saida_csv_params,
        sha256_csv=sha_csv,
        n_linhas=len(linhas),
        entradas=entradas,
        constantes=constantes,
        versoes=versoes,
        commit=commit,
        gerado_em=_timestamp_reaproveitado(prov_path, sha_csv),
        script=SCRIPT,
    )
    prov_path.write_text(json.dumps(prov_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return saida_csv_params


def leitura_semivariogramas(
    caminho_csv: pathlib.Path | str | None = None,
    root: pathlib.Path = ROOT,
) -> list[dict[str, Any]]:
    """Monta os itens da chave `leitura` para a figura de semivariogramas (Decisões 4, 11).

    Gera uma frase por modelo (euclid_exp, rede_exp) descrevendo:
    - efeito pepita
    - patamar
    - alcance em km
    - razão pepita/patamar
    """
    if caminho_csv is None:
        caminho_csv = pnct_resultados_dir() / "semivariogramas_2024_parametros.csv"
    p_csv = pathlib.Path(caminho_csv)
    if not p_csv.is_absolute():
        p_csv = root / p_csv

    csv_rel = str(p_csv.resolve().relative_to(root.resolve()))
    linhas = ler_csv(p_csv)
    itens: list[dict[str, Any]] = []

    for mod in ("euclid_exp", "rede_exp"):
        linhas_mod = [r for r in linhas if r["modelo"] == mod]
        if len(linhas_mod) != 1:
            raise ValueError(f"Esperada exatamente 1 linha para o modelo {mod}, obtidas {len(linhas_mod)}")
        r = linhas_mod[0]
        pep = float(r["pepita"])
        pat = float(r["patamar"])
        alc_km = float(r["alcance_km"])
        razao = float(r["razao_pepita_patamar"])

        numeros = [pep, pat, alc_km, razao]
        celulas = [
            {"coluna": "pepita", "filtro": {"modelo": mod}},
            {"coluna": "patamar", "filtro": {"modelo": mod}},
            {"coluna": "alcance_km", "filtro": {"modelo": mod}},
            {"coluna": "razao_pepita_patamar", "filtro": {"modelo": mod}},
        ]
        frase = (
            f"No modelo {mod}, o semivariograma ajustado apresenta efeito pepita de {lg_fmt_br(pep, 2)}, "
            f"patamar de {lg_fmt_br(pat, 2)}, alcance prático de {lg_fmt_br(alc_km, 0)} km "
            f"e razão pepita/patamar de {lg_fmt_br(razao, 2)}."
        )
        itens.append(
            item(
                tipo="estrutura",
                frase=frase,
                numeros=numeros,
                csv=csv_rel,
                celulas=celulas,
                root=root,
            )
        )

    return itens


def executar(
    caminho_benchmark: pathlib.Path | None = None,
    caminho_dist: pathlib.Path | None = None,
    caminho_vario: pathlib.Path | None = None,
    saida_csv: pathlib.Path | None = None,
    saida_png: pathlib.Path | None = None,
    saida_pdf: pathlib.Path | None = None,
    saida_csv_params: pathlib.Path | None = None,
    n_esperado: int | None = None,
) -> dict[str, Any]:
    res_dir = pnct_resultados_dir()
    graf_dir = pnct_graficos_dir()
    if caminho_benchmark is None:
        caminho_benchmark = res_dir / "kriging_benchmark_justo.csv"
    if caminho_dist is None:
        caminho_dist = res_dir / "kriging_benchmark_justo_distancias.csv"
    if caminho_vario is None:
        caminho_vario = res_dir / "kriging_benchmark_justo_variogramas.csv"
    if saida_csv is None:
        saida_csv = res_dir / "semivariograma_empirico_2024.csv"
    if saida_png is None:
        saida_png = graf_dir / "semivariogramas_2024.png"
    if saida_pdf is None:
        saida_pdf = graf_dir / "semivariogramas_2024.pdf"
    if saida_csv_params is None:
        saida_csv_params = res_dir / "semivariogramas_2024_parametros.csv"
    if n_esperado is None:
        n_esperado = n_postos_funil(ANO_BASE, "ramo_principal_ge240")

    res = calcular(caminho_benchmark, caminho_dist, caminho_vario, n_esperado=n_esperado)
    linhas = res["linhas"]

    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS_CSV, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)
    sha_csv = calcular_sha256(saida_csv)

    # a figura usa o CSV gravado (valores arredondados), não os floats internos
    with open(saida_csv, encoding="utf-8") as f:
        linhas_lidas = list(csv.DictReader(f))
    desenhar(linhas_lidas, res["parametros"], saida_png, saida_pdf)
    sha_png = calcular_sha256(saida_png)
    sha_pdf = calcular_sha256(saida_pdf)

    import matplotlib
    import numpy
    import scipy

    commit = obter_git_commit()
    versoes = {"numpy": numpy.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}
    entradas = {
        nome: {"caminho": caminho_relativo_ao_repo(p), "sha256": calcular_sha256(p), "commit": commit}
        for nome, p in (
            ("kriging_benchmark_justo", caminho_benchmark),
            ("kriging_benchmark_justo_distancias", caminho_dist),
            ("kriging_benchmark_justo_variogramas", caminho_vario),
        )
    }
    fonte_url, fonte_data = DEFAULT_FONTE_URL, DEFAULT_FONTE_DATA_ACESSO
    try:
        man = json.loads(MANIFEST_PNCT.read_text(encoding="utf-8"))
        ent = next(a for a in man["arquivos"] if a.get("arquivo_local") == "raw/pnct-vmda/VMDa_2024.xlsx")
        fonte_url, fonte_data = ent["url"], ent["data_acesso"]
    except Exception:
        pass

    constantes = {
        "ano_base": ANO_BASE, "recorte": RECORTE, "n_classes": N_CLASSES, "min_pares": MIN_PARES,
        "tol_pepita": TOL_PEPITA, "tol_patamar": TOL_PATAMAR, "tol_alcance_m": TOL_ALCANCE_M,
        "largura_cm": LARGURA_CM, "altura_cm": ALTURA_CM, "n_postos_esperado": n_esperado,
    }
    prov_csv_path = saida_csv.with_suffix(".prov.json")
    prov_csv = prov_resultado(
        caminho_csv=saida_csv, sha256_csv=sha_csv, n_linhas=len(linhas), entradas=entradas,
        constantes=constantes, versoes=versoes, commit=commit,
        gerado_em=_timestamp_reaproveitado(prov_csv_path, sha_csv), script=SCRIPT,
    )
    prov_csv_path.write_text(json.dumps(prov_csv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    prov_png_path = saida_png.with_suffix(".prov.json")
    prov_png = prov_grafico(
        arquivo_origem={"caminho": str(saida_csv), "sha256": sha_csv},
        grafico={"arquivo": str(saida_png), "sha256": sha_png},
        grafico_pdf={"arquivo": str(saida_pdf), "sha256": sha_pdf},
        linhas_csv=linhas_lidas, parametros=res["parametros"], guarda=res["guarda"],
        entradas=entradas, fonte_url=fonte_url, fonte_data_acesso=fonte_data,
        gerado_em=_timestamp_reaproveitado(prov_png_path, sha_png),
        n_postos=res["n_postos"],
        curvas_fonte=(
            "curvas: ajuste global calculado neste script (linhagem cl_dnit: o CSV de "
            "variogramas do benchmark não tem linhas globais)"
            if any(g.get("csv") is None for g in res["guarda"].values())
            else "curvas: ajuste global (esquema cobertura_ciclo)"
        ),
    )
    prov_png_path.write_text(json.dumps(prov_png, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Gera CSV de parâmetros e grava prov
    gerar_parametros_csv(
        parametros=res["parametros"],
        saida_csv_params=saida_csv_params,
        prov_existente_grafico=prov_png_path,
        caminho_benchmark=caminho_benchmark,
        caminho_dist=caminho_dist,
        caminho_vario=caminho_vario,
        entradas=entradas,
        versoes=versoes,
        commit=commit,
        root=ROOT,
    )

    # Grava chave leitura no prov do gráfico (Decisões 4, 11)
    leitura = leitura_semivariogramas(caminho_csv=saida_csv_params, root=ROOT)
    gravar_leitura(prov_path=prov_png_path, leitura=leitura, script=SCRIPT, root=ROOT)

    return res


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Figura A: semivariogramas 2024 (euclidiano × rede).")
    parser.add_argument("--benchmark", type=pathlib.Path, default=None)
    parser.add_argument("--distancias", type=pathlib.Path, default=None)
    parser.add_argument("--variogramas", type=pathlib.Path, default=None)
    parser.add_argument("--saida-csv", type=pathlib.Path, default=None)
    parser.add_argument("--saida-png", type=pathlib.Path, default=None)
    parser.add_argument("--saida-pdf", type=pathlib.Path, default=None)
    parser.add_argument("--saida-csv-params", type=pathlib.Path, default=None)
    parser.add_argument("--n-postos", type=int, default=None)
    parser.add_argument("--prov", type=pathlib.Path, default=None, help="Caminho do prov a atualizar.")
    parser.add_argument(
        "--so-leitura",
        action="store_true",
        help="Apenas gera o CSV de parâmetros e grava a chave leitura no prov existente sem redesenhar.",
    )
    args = parser.parse_args(argv)

    if args.so_leitura:
        if args.prov:
            p_prov = args.prov
        elif args.saida_png:
            p_prov = args.saida_png.with_suffix(".prov.json")
        elif (pnct_graficos_dir() / "semivariogramas_2024.prov.json").exists() and os.environ.get("PNCT_LINHAGEM"):
            p_prov = pnct_graficos_dir() / "semivariogramas_2024.prov.json"
        elif (ROOT / "bases/pnct-vmda/graficos/cl_dnit/semivariogramas_2024.prov.json").exists():
            p_prov = ROOT / "bases/pnct-vmda/graficos/cl_dnit/semivariogramas_2024.prov.json"
        else:
            p_prov = pnct_graficos_dir() / "semivariogramas_2024.prov.json"

        linhagem_ativa = "cl_dnit" if ("cl_dnit" in str(p_prov) or eh_cl_dnit()) else pnct_linhagem()
        res_dir = pnct_resultados_dir(linhagem_ativa)

        if args.saida_csv_params:
            p_csv_params = args.saida_csv_params
        elif "cl_dnit" in str(p_prov):
            p_csv_params = ROOT / "bases/pnct-vmda/resultados/cl_dnit/semivariogramas_2024_parametros.csv"
        else:
            p_csv_params = res_dir / "semivariogramas_2024_parametros.csv"

        caminho_bench = args.benchmark or (res_dir / "kriging_benchmark_justo.csv")
        caminho_dist = args.distancias or (res_dir / "kriging_benchmark_justo_distancias.csv")
        caminho_vario = args.variogramas or (res_dir / "kriging_benchmark_justo_variogramas.csv")
        n_esp = args.n_postos or n_postos_funil(ANO_BASE, "ramo_principal_ge240", linhagem_val=linhagem_ativa)

        res_calc = calcular(
            caminho_benchmark=caminho_bench,
            caminho_dist=caminho_dist,
            caminho_vario=caminho_vario,
            n_esperado=n_esp,
            linhagem_val=linhagem_ativa,
        )

        gerar_parametros_csv(
            parametros=res_calc["parametros"],
            saida_csv_params=p_csv_params,
            prov_existente_grafico=p_prov,
            caminho_benchmark=caminho_bench,
            caminho_dist=caminho_dist,
            caminho_vario=caminho_vario,
            root=ROOT,
        )

        leitura = leitura_semivariogramas(caminho_csv=p_csv_params, root=ROOT)
        gravar_leitura(prov_path=p_prov, leitura=leitura, script=SCRIPT, root=ROOT)
        print(f"OK: leitura gravada em {caminho_relativo_ao_repo(p_prov)}")
        return 0

    res = executar(
        caminho_benchmark=args.benchmark,
        caminho_dist=args.distancias,
        caminho_vario=args.variogramas,
        saida_csv=args.saida_csv,
        saida_png=args.saida_png,
        saida_pdf=args.saida_pdf,
        saida_csv_params=args.saida_csv_params,
        n_esperado=args.n_postos,
    )
    for modelo, g in res["guarda"].items():
        print(f"guarda {modelo}: csv={g['csv']} recalc={g['recalculado']} ok={g['ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
