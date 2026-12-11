#!/usr/bin/env python3
"""Mapa de erro dos modelos contra o VMDa oficial e contraste entre modelos — ano-base 2024.

Gera a figura com 2 painéis lado a lado (Decisões 5–7):
(a) Network Kriging ÷ VMDa oficial (rede_exp / oficial): 7 classes simétricas em log
    (< 0,50; 0,50–0,67; 0,67–0,91; 0,91–1,10; 1,10–1,50; 1,50–2,00; > 2,00) + sem dado oficial.
(b) Network Kriging ÷ Kriging euclidiano (rede_exp / euclid_exp): 7 classes finas simétricas em log
    (< 0,91; 0,91–0,95; 0,95–0,98; 0,98–1,02; 1,02–1,05; 1,05–1,10; > 1,10), paleta PRGn com
    centro cinza (sem classe "sem dado").
Reusa quadro, inset, escala e norte de bin/mapa_area_estudo_2024.py.

Também gera os resumos tabulares:
- erro_modelos_por_corredor_2024.csv (+ .prov.json), por BR e modelo;
- mapa_erro_modelos_2024_rede_vs_euclid.csv (+ .prov.json), distribuição por classe, total e BR × UF.

Top stdlib-only. Dependências geoespaciais e cartográficas (geopandas, shapely,
matplotlib, pyproj) são importadas de forma lazy no escopo das funções.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from datetime import datetime, timezone
import json
import math
import pathlib
import sys
import tempfile
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin import pnct_cl_dnit_mapa as cld
from bin import pnct_cl_dnit_pontos as pts
from bin.leitura_grafico import fmt_br, gravar_leitura, item, ler_csv, valor_da_celula
from bin.leitura_mapa_erro_2024 import KM_MIN_RANKING, mediana_ponderada_km
from bin.mapa_area_estudo_2024 import (
    calcular_quadro_5880,
    carregar_estados,
    desenhar_escala,
    desenhar_inset,
    desenhar_norte,
    DEFAULT_DIR_STATES,
    ESCALA_KM,
    INSET_H,
    INSET_W,
    INSET_X0,
    INSET_Y0,
)
from bin.mapa_area_estudo_2025 import (
    CRS_METRICO,
    MARGEM_GRAUS,
    caixa_com_margem,
    calcular_sha256,
    caminho_relativo_ao_repo,
    obter_git_commit,
)
from bin.pnct_caminhos import (
    BRS_CL_DNIT,
)
from bin.pnct_cl_dnit_vmda_links import percentil

DEFAULT_PNCT_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda"
DEFAULT_RESULTADOS_DIR: pathlib.Path = DEFAULT_PNCT_DIR / "resultados" / "cl_dnit"
DEFAULT_GRAFICOS_DIR: pathlib.Path = DEFAULT_PNCT_DIR / "graficos" / "cl_dnit"

DEFAULT_LINKS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "vmda_links_modelos_2024.csv"
DEFAULT_LINKS_UF_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "links_uf_regiao_2024.csv"
DEFAULT_POSTOS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "mapa_area_estudo_2024_postos.csv"
DEFAULT_RODOVIAS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "mapa_area_estudo_2024_rodovias.csv"

DEFAULT_RESUMO_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "erro_modelos_por_corredor_2024.csv"
DEFAULT_RESUMO_PROV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "erro_modelos_por_corredor_2024.prov.json"
DEFAULT_REDE_EUCLID_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "mapa_erro_modelos_2024_rede_vs_euclid.csv"
DEFAULT_REDE_EUCLID_PROV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "mapa_erro_modelos_2024_rede_vs_euclid.prov.json"
DEFAULT_TABELA_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "leitura_mapa_erro_2024_por_br_uf.csv"

DEFAULT_SAIDA_PNG: pathlib.Path = DEFAULT_GRAFICOS_DIR / "mapa_erro_modelos_2024.png"
DEFAULT_SAIDA_PDF: pathlib.Path = DEFAULT_GRAFICOS_DIR / "mapa_erro_modelos_2024.pdf"
DEFAULT_SAIDA_PROV: pathlib.Path = DEFAULT_GRAFICOS_DIR / "mapa_erro_modelos_2024.prov.json"

SCRIPT_RELATIVO: str = "bin/mapa_erro_modelos_2024.py"

IDIOMA_PADRAO: str = "pt"
IDIOMAS_VALIDOS: tuple[str, ...] = ("pt", "en")

ROTULOS: dict[str, dict[str, str]] = {
    "pt": {
        "painel_a": "(a) Network Kriging ÷ VMDa oficial",
        "painel_b": "(b) Network Kriging ÷ Kriging euclidiano",
        "leg_posto": "Posto avaliado (n = {n})",
        "leg_sem_dado": "Sem dado oficial",
        "classe_a_lt_0_50": "< 0,50",
        "classe_a_0_50_0_67": "0,50–0,67",
        "classe_a_0_67_0_91": "0,67–0,91",
        "classe_a_0_91_1_10": "0,91–1,10",
        "classe_a_1_10_1_50": "1,10–1,50",
        "classe_a_1_50_2_00": "1,50–2,00",
        "classe_a_gt_2_00": "> 2,00",
        "leg_a_titulo": (
            "(a) VMDa predito pelo Network Kriging ÷ VMDa oficial\n"
            "(classes simétricas em log, limites fixos)"
        ),
        "classe_b_lt_0_91": "< 0,91",
        "classe_b_0_91_0_95": "0,91–0,95",
        "classe_b_0_95_0_98": "0,95–0,98",
        "classe_b_0_98_1_02": "0,98–1,02",
        "classe_b_1_02_1_05": "1,02–1,05",
        "classe_b_1_05_1_10": "1,05–1,10",
        "classe_b_gt_1_10": "> 1,10",
        "leg_b_titulo": (
            "(b) Network Kriging ÷ Kriging euclidiano por link (classes simétricas em log,\n"
            "limites fixos; % da extensão de {km} km, {n_links} links)"
        ),
        "rodape": (
            "Razão por link, 2024: (a) VMDa predito pelo Network Kriging ÷ VMDa oficial; "
            "(b) VMDa predito pelo Network Kriging ÷ VMDa predito pelo Kriging euclidiano. "
            "Predição ilustrativa nos links não monitorados.\n"
            "Fontes: DNIT (Camada VGeo 2024; PNCT/VMDa 2024), IBGE (geobr 2019). "
            "Projeção: Policônica / SIRGAS 2000 (EPSG:5880). Trechos fora do quadro omitidos."
        ),
        "alt_sugerido": (
            "Dois mapas lado a lado da malha dos 10 corredores federais brasileiros em 2024 "
            "({n_links} links, {km} km) com {n_postos} postos avaliados marcados em preto: "
            "(a) razão entre o VMDa predito pelo Network Kriging e o VMDa oficial em escala divergente "
            "simétrica em log (azul abaixo, cinza claro em 0,91–1,10, vermelho acima e cinza neutro para "
            "links sem dado oficial); "
            "(b) razão entre o VMDa predito pelo Network Kriging e o Kriging euclidiano por link em sete "
            "classes finas simétricas em log (roxo onde a rede prediz abaixo do euclidiano, cinza em "
            "0,98–1,02 e verde onde prediz acima), com a porcentagem da extensão em cada classe."
        ),
    },
    "en": {
        "painel_a": "(a) Network Kriging ÷ official AADT",
        "painel_b": "(b) Network Kriging ÷ Euclidean kriging",
        "leg_posto": "Evaluated station (n = {n})",
        "leg_sem_dado": "No official data",
        "classe_a_lt_0_50": "< 0.50",
        "classe_a_0_50_0_67": "0.50–0.67",
        "classe_a_0_67_0_91": "0.67–0.91",
        "classe_a_0_91_1_10": "0.91–1.10",
        "classe_a_1_10_1_50": "1.10–1.50",
        "classe_a_1_50_2_00": "1.50–2.00",
        "classe_a_gt_2_00": "> 2.00",
        "leg_a_titulo": (
            "(a) Network Kriging predicted AADT ÷ official AADT\n"
            "(log-symmetric classes, fixed bounds)"
        ),
        "classe_b_lt_0_91": "< 0.91",
        "classe_b_0_91_0_95": "0.91–0.95",
        "classe_b_0_95_0_98": "0.95–0.98",
        "classe_b_0_98_1_02": "0.98–1.02",
        "classe_b_1_02_1_05": "1.02–1.05",
        "classe_b_1_05_1_10": "1.05–1.10",
        "classe_b_gt_1_10": "> 1.10",
        "leg_b_titulo": (
            "(b) Network Kriging ÷ Euclidean kriging by link (log-symmetric classes,\n"
            "fixed bounds; % of {km} km total length, {n_links} links)"
        ),
        "rodape": (
            "Per-link ratio, 2024: (a) Network Kriging predicted AADT ÷ official AADT; "
            "(b) Network Kriging predicted AADT ÷ Euclidean kriging predicted AADT. "
            "Illustrative prediction on unmonitored links.\n"
            "Sources: DNIT (VGeo layer 2024; PNCT/AADT 2024), IBGE (geobr 2019). "
            "Projection: Polyconic / SIRGAS 2000 (EPSG:5880). Segments outside the frame omitted."
        ),
        "alt_sugerido": (
            "Two side-by-side maps of the 10 Brazilian federal highway corridors in 2024 "
            "({n_links} links, {km} km) with {n_postos} evaluated stations marked in black: "
            "(a) ratio of Network Kriging predicted AADT to official AADT on a log-symmetric "
            "diverging scale (blue below, light gray in 0.91–1.10, red above, and neutral gray for "
            "links with no official data); "
            "(b) per-link ratio of Network Kriging predicted AADT to Euclidean kriging in seven "
            "fine log-symmetric classes (purple where Network Kriging predicts below Euclidean, gray in "
            "0.98–1.02, and green where it predicts above), with the percentage of total length in each class."
        ),
    },
}

CHAVES_ROTULO_CLASSE_ERRO: dict[str, str] = {
    "< 0,50": "classe_a_lt_0_50",
    "0,50–0,67": "classe_a_0_50_0_67",
    "0,67–0,91": "classe_a_0_67_0_91",
    "0,91–1,10": "classe_a_0_91_1_10",
    "1,10–1,50": "classe_a_1_10_1_50",
    "1,50–2,00": "classe_a_1_50_2_00",
    "> 2,00": "classe_a_gt_2_00",
}

# Dimensões da figura dupla (cm)
LARGURA_CM: float = 22.0
ALTURA_CM: float = 14.8

MODELOS: tuple[str, str] = ("rede_exp", "euclid_exp")

CLASSES_RAZAO: tuple[str, ...] = (
    "< 0,50",
    "0,50–0,67",
    "0,67–0,91",
    "0,91–1,10",
    "1,10–1,50",
    "1,50–2,00",
    "> 2,00",
)

ORDEM_CLASSES_ERRO: tuple[str, ...] = ("sem_dado",) + CLASSES_RAZAO

# Paleta divergente simétrica em log (Decisão 3):
# Azul para subestimação (abaixo de 0,91), vermelho para superestimação (acima de 1,10),
# cinza claro para a classe central (0,91–1,10), e cinza neutro para links sem oficial (Decisão 2).
CORES_ERRO: dict[str, str] = {
    "< 0,50": "#2166ac",     # azul escuro (subestimação severa, > 2x abaixo)
    "0,50–0,67": "#4393c3",  # azul médio (subestimação moderada)
    "0,67–0,91": "#92c5de",  # azul claro (subestimação leve)
    "0,91–1,10": "#d0d0d0",  # cinza claro central (concordância próxima, ±10%)
    "1,10–1,50": "#f4a582",  # vermelho claro / salmão (superestimação leve)
    "1,50–2,00": "#d6604d",  # vermelho médio (superestimação moderada)
    "> 2,00": "#b2182b",     # vermelho escuro (superestimação severa, > 2x acima)
    "sem_dado": "#777777",   # cinza neutro para link sem oficial
}

LARGURAS_ERRO: dict[str, float] = {
    "< 0,50": 1.1,
    "0,50–0,67": 0.9,
    "0,67–0,91": 0.8,
    "0,91–1,10": 0.7,
    "1,10–1,50": 0.8,
    "1,50–2,00": 0.9,
    "> 2,00": 1.1,
    "sem_dado": 0.5,
}

ZORDERS_ERRO: dict[str, float] = {
    "sem_dado": 2.0,
    "0,91–1,10": 2.1,
    "0,67–0,91": 2.2,
    "1,10–1,50": 2.2,
    "0,50–0,67": 2.3,
    "1,50–2,00": 2.3,
    "< 0,50": 2.4,
    "> 2,00": 2.4,
}

TITULOS_PAINEIS: tuple[str, str] = (
    ROTULOS[IDIOMA_PADRAO]["painel_a"],
    ROTULOS[IDIOMA_PADRAO]["painel_b"],
)

COLUNAS_CLASSES: tuple[str, str] = (
    "classe_rede_exp",
    "classe_rede_vs_euclid",
)

COLUNAS_RESUMO_ERRO: tuple[str, ...] = (
    "br",
    "modelo",
    "km_com_oficial",
    "mediana_razao",
    "pct_km_menor_0_50",
    "pct_km_0_50_0_67",
    "pct_km_0_67_0_91",
    "pct_km_0_91_1_10",
    "pct_km_1_10_1_50",
    "pct_km_1_50_2_00",
    "pct_km_maior_2_00",
    "pct_km_menor_0_67",
    "pct_km_maior_1_50",
    "top1_id_pnct",
    "top1_km",
    "top1_oficial",
    "top1_predito",
    "top2_id_pnct",
    "top2_km",
    "top2_oficial",
    "top2_predito",
    "top3_id_pnct",
    "top3_km",
    "top3_oficial",
    "top3_predito",
)

RODAPE_TEXTO: str = ROTULOS[IDIOMA_PADRAO]["rodape"]

# ---------------------------------------------------------------------------
# Painel (b): Network Kriging ÷ Kriging euclidiano (Decisões 2–5)
# ---------------------------------------------------------------------------

COR_DIVISAS_UF: str = "#c8c7c0"

CLASSES_REDE_EUCLID: tuple[tuple[str, str], ...] = (
    ("lt_0_91", "< 0,91"),
    ("0_91_0_95", "0,91–0,95"),
    ("0_95_0_98", "0,95–0,98"),
    ("0_98_1_02", "0,98–1,02"),
    ("1_02_1_05", "1,02–1,05"),
    ("1_05_1_10", "1,05–1,10"),
    ("gt_1_10", "> 1,10"),
)

LIMITES_REDE_EUCLID: dict[str, tuple[float | None, float | None]] = {
    "lt_0_91": (None, 0.91),
    "0_91_0_95": (0.91, 0.95),
    "0_95_0_98": (0.95, 0.98),
    "0_98_1_02": (0.98, 1.02),
    "1_02_1_05": (1.02, 1.05),
    "1_05_1_10": (1.05, 1.10),
    "gt_1_10": (1.10, None),
}

# Paleta divergente ColorBrewer PRGn com centro cinza (Decisão 5):
# roxo = rede abaixo do euclidiano, verde = rede acima, cinza = ±2%.
CORES_REDE_EUCLID: dict[str, str] = {
    "lt_0_91": "#762a83",
    "0_91_0_95": "#9970ab",
    "0_95_0_98": "#c2a5cf",
    "0_98_1_02": "#e0e0e0",
    "1_02_1_05": "#a6dba0",
    "1_05_1_10": "#5aae61",
    "gt_1_10": "#1b7837",
}

LARGURAS_REDE_EUCLID: dict[str, float] = {
    "lt_0_91": 1.1,
    "0_91_0_95": 0.9,
    "0_95_0_98": 0.8,
    "0_98_1_02": 0.7,
    "1_02_1_05": 0.8,
    "1_05_1_10": 0.9,
    "gt_1_10": 1.1,
}

ZORDERS_REDE_EUCLID: dict[str, float] = {
    "0_98_1_02": 2.1,
    "0_95_0_98": 2.2,
    "1_02_1_05": 2.2,
    "0_91_0_95": 2.3,
    "1_05_1_10": 2.3,
    "lt_0_91": 2.4,
    "gt_1_10": 2.4,
}

COLUNAS_REDE_EUCLID: tuple[str, ...] = (
    "ano_base",
    "nivel",
    "ordem",
    "classe",
    "rotulo",
    "limite_inf",
    "limite_sup",
    "br",
    "uf",
    "regiao",
    "n_links",
    "km",
    "pct_km",
    "mediana_razao_pond_km",
    "mediana_desvio_abs_pct_pond_km",
    "pct_km_0_91_1_10",
    "rank_abaixo",
    "rank_acima",
)


def luminancia_relativa_wcag(cor_hex: str) -> float:
    """Calcula a luminância relativa WCAG 2.1 de uma cor hex '#RRGGBB'."""
    if not isinstance(cor_hex, str) or len(cor_hex) != 7 or not cor_hex.startswith("#"):
        raise ValueError(f"Cor hex inválida (esperado '#RRGGBB'): {cor_hex!r}")
    try:
        r = int(cor_hex[1:3], 16) / 255.0
        g = int(cor_hex[3:5], 16) / 255.0
        b = int(cor_hex[5:7], 16) / 255.0
    except ValueError as exc:
        raise ValueError(f"Cor hex inválida: {cor_hex!r}") from exc

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def validar_luminancia_paleta_rede_euclid(
    cores: dict[str, str] = CORES_REDE_EUCLID,
    cor_divisas_uf: str = COR_DIVISAS_UF,
) -> dict[str, float]:
    """Guarda de legibilidade em escala de cinza da paleta do painel (b) (Decisão 5).

    Exige:
    (i)   em cada lado, luminância relativa WCAG cai estritamente ao se afastar de 1;
    (ii)  neutro mais claro que a classe mais clara de cada lado por >= 0,05;
    (iii) as 7 luminâncias diferem duas a duas por >= 0,05;
    (iv)  |L(neutro) - L(cor_divisas_uf)| >= 0,10.
    """
    classe_ids = [cid for cid, _ in CLASSES_REDE_EUCLID]
    faltando = [cid for cid in classe_ids if cid not in cores]
    if faltando:
        raise ValueError(f"Classes ausentes na paleta do painel (b): {faltando}")

    lums: dict[str, float] = {cid: luminancia_relativa_wcag(cores[cid]) for cid in classe_ids}

    # (i) Queda estrita ao se afastar de 1 em cada lado
    lado_abaixo = ("0_95_0_98", "0_91_0_95", "lt_0_91")
    for c_perto, c_longe in zip(lado_abaixo, lado_abaixo[1:]):
        if not (lums[c_perto] > lums[c_longe]):
            raise ValueError(
                f"Luminância não cai estritamente no lado abaixo de 1: "
                f"{c_perto} ({lums[c_perto]:.3f}) <= {c_longe} ({lums[c_longe]:.3f})"
            )

    lado_acima = ("1_02_1_05", "1_05_1_10", "gt_1_10")
    for c_perto, c_longe in zip(lado_acima, lado_acima[1:]):
        if not (lums[c_perto] > lums[c_longe]):
            raise ValueError(
                f"Luminância não cai estritamente no lado acima de 1: "
                f"{c_perto} ({lums[c_perto]:.3f}) <= {c_longe} ({lums[c_longe]:.3f})"
            )

    # (ii) Neutro mais claro que a classe mais clara de cada lado por >= 0,05
    lum_neutro = lums["0_98_1_02"]
    for vizinha in ("0_95_0_98", "1_02_1_05"):
        diff = lum_neutro - lums[vizinha]
        if diff < 0.05:
            raise ValueError(
                f"Neutro ({lum_neutro:.3f}) deve ser mais claro que {vizinha} "
                f"({lums[vizinha]:.3f}) por >= 0,05 (obtido {diff:.3f})"
            )

    # (iii) Separação par a par >= 0,05 entre todas as 7 classes
    for i, c1 in enumerate(classe_ids):
        for c2 in classe_ids[i + 1 :]:
            diff = abs(lums[c1] - lums[c2])
            if diff < 0.05:
                raise ValueError(
                    f"Luminâncias de {c1} ({lums[c1]:.3f}) e {c2} ({lums[c2]:.3f}) "
                    f"diferem por {diff:.3f} (< 0,05)"
                )

    # (iv) Separação neutro x divisas das UFs >= 0,10
    lum_divisas = luminancia_relativa_wcag(cor_divisas_uf)
    diff_divisas = abs(lum_neutro - lum_divisas)
    if diff_divisas < 0.10:
        raise ValueError(
            f"Luminância do neutro ({lum_neutro:.3f}) muito próxima das divisas de UF "
            f"{cor_divisas_uf} ({lum_divisas:.3f}): diferença {diff_divisas:.3f} (< 0,10)"
        )

    return lums


validar_luminancia_paleta_rede_euclid()


def classificar_razao_modelos(razao: float | None) -> str:
    """Classifica a razão rede_exp / euclid_exp nas 7 classes finas simétricas em log (Decisão 2)."""
    if razao is None or isinstance(razao, bool) or not math.isfinite(razao) or razao <= 0:
        raise ValueError(f"Razão rede/euclid inválida para o painel (b): {razao!r}")
    if razao < 0.91:
        return "lt_0_91"
    if razao < 0.95:
        return "0_91_0_95"
    if razao < 0.98:
        return "0_95_0_98"
    if razao <= 1.02:
        return "0_98_1_02"
    if razao <= 1.05:
        return "1_02_1_05"
    if razao <= 1.10:
        return "1_05_1_10"
    return "gt_1_10"


def _parse_float_positivo(row: dict[str, Any], campo: str, pid: str) -> float:
    raw = row.get(campo)
    if raw is None or isinstance(raw, bool) or (isinstance(raw, str) and not raw.strip()):
        raise ValueError(f"Link {pid} sem valor em {campo}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Link {pid} com valor inválido em {campo}: {raw!r}") from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"Link {pid} com valor não positivo em {campo}: {val!r}")
    return val


def _linha_rede_euclid(ano_base: int, nivel: str, **campos: str) -> dict[str, str]:
    linha: dict[str, str] = {col: "" for col in COLUNAS_REDE_EUCLID}
    linha["ano_base"] = str(ano_base)
    linha["nivel"] = nivel
    for k, v in campos.items():
        if k not in linha:
            raise KeyError(f"Coluna desconhecida em COLUNAS_REDE_EUCLID: {k}")
        linha[k] = v
    return linha


def resumo_rede_vs_euclid(
    linhas_links: Sequence[dict[str, Any]],
    linhas_uf_regiao: Sequence[dict[str, Any]],
    brs: Sequence[str] = BRS_CL_DNIT,
    ano_base: int = 2024,
    km_min_ranking: float = KM_MIN_RANKING,
) -> list[dict[str, str]]:
    """Calcula a tabela tidy do painel (b) (rede_exp ÷ euclid_exp) (Decisões 3 e 4)."""
    if not linhas_links:
        raise ValueError("linhas_links vazio")

    brs_set = {str(b).strip() for b in brs}

    lookup_uf: dict[str, tuple[str, str]] = {}
    uf_para_regiao: dict[str, str] = {}
    for r in linhas_uf_regiao:
        pid = str(r.get("id_pnct", "")).strip()
        if not pid:
            raise ValueError("Linha sem id_pnct em linhas_uf_regiao")
        if pid in lookup_uf:
            raise ValueError(f"id_pnct duplicado em linhas_uf_regiao: {pid}")
        uf = str(r.get("uf", "")).strip()
        reg = str(r.get("regiao", "")).strip()
        if uf and reg:
            if uf in uf_para_regiao and uf_para_regiao[uf] != reg:
                raise ValueError(
                    f"UF {uf} mapeia para múltiplas regiões: {uf_para_regiao[uf]} e {reg}"
                )
            uf_para_regiao[uf] = reg
        lookup_uf[pid] = (uf, reg)

    ids_vistos: set[str] = set()
    processados: list[dict[str, Any]] = []
    n_por_classe: dict[str, int] = {cid: 0 for cid, _ in CLASSES_REDE_EUCLID}
    km_por_classe: dict[str, float] = {cid: 0.0 for cid, _ in CLASSES_REDE_EUCLID}

    for lk in linhas_links:
        pid = str(lk.get("id_pnct", "")).strip()
        if not pid:
            raise ValueError("Link sem id_pnct")
        if pid in ids_vistos:
            raise ValueError(f"id_pnct duplicado em linhas_links: {pid}")
        ids_vistos.add(pid)

        v_rede = _parse_float_positivo(lk, "vmda_rede_exp", pid)
        v_euclid = _parse_float_positivo(lk, "vmda_euclid_exp", pid)
        km = _parse_float_positivo(lk, "km", pid)

        if pid not in lookup_uf or not lookup_uf[pid][0]:
            raise ValueError(f"Link {pid} sem UF em links_uf_regiao")
        uf, reg = lookup_uf[pid]

        corrs_raw = str(lk.get("corredores", ""))
        corrs = list(dict.fromkeys(c.strip() for c in corrs_raw.split(";") if c.strip() in brs_set))
        if not corrs:
            raise ValueError(f"Link {pid} sem corredor em brs ({corrs_raw!r})")

        razao = v_rede / v_euclid
        cls = classificar_razao_modelos(razao)

        n_por_classe[cls] += 1
        km_por_classe[cls] += km
        processados.append(
            {
                "id_pnct": pid,
                "km": km,
                "razao": razao,
                "classe": cls,
                "uf": uf,
                "regiao": reg,
                "corredores": corrs,
            }
        )

    km_total = sum(lk["km"] for lk in processados)
    linhas_saida: list[dict[str, str]] = []

    # 1. Nível 'classe': 7 linhas sempre presentes na ordem de CLASSES_REDE_EUCLID
    for ordem, (cid, rotulo) in enumerate(CLASSES_REDE_EUCLID, start=1):
        lim_inf, lim_sup = LIMITES_REDE_EUCLID[cid]
        km_cls = km_por_classe[cid]
        pct_cls = 100.0 * km_cls / km_total if km_total > 0 else 0.0
        linhas_saida.append(
            _linha_rede_euclid(
                ano_base,
                "classe",
                ordem=str(ordem),
                classe=cid,
                rotulo=rotulo,
                limite_inf=f"{lim_inf:.2f}" if lim_inf is not None else "",
                limite_sup=f"{lim_sup:.2f}" if lim_sup is not None else "",
                n_links=str(n_por_classe[cid]),
                km=f"{km_cls:.2f}",
                pct_km=f"{pct_cls:.1f}",
            )
        )

    # 2. Nível 'total': 1 linha
    med_razao_total = mediana_ponderada_km([(lk["razao"], lk["km"]) for lk in processados])
    med_desvio_total = mediana_ponderada_km(
        [(100.0 * abs(lk["razao"] - 1.0), lk["km"]) for lk in processados]
    )
    km_0_91_1_10 = sum(lk["km"] for lk in processados if 0.91 <= lk["razao"] <= 1.10)
    pct_0_91_1_10 = 100.0 * km_0_91_1_10 / km_total if km_total > 0 else 0.0
    linhas_saida.append(
        _linha_rede_euclid(
            ano_base,
            "total",
            n_links=str(len(processados)),
            km=f"{km_total:.2f}",
            pct_km="100.0",
            mediana_razao_pond_km=f"{med_razao_total:.3f}",
            mediana_desvio_abs_pct_pond_km=f"{med_desvio_total:.1f}",
            pct_km_0_91_1_10=f"{pct_0_91_1_10:.1f}",
        )
    )

    # 3. Nível 'br_uf': pares (BR, UF) com km >= km_min_ranking, ordenados por (br, uf)
    grupos_br_uf: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for lk in processados:
        for br in lk["corredores"]:
            grupos_br_uf.setdefault((br, lk["uf"]), []).append(lk)

    pares_elegiveis: list[tuple[str, str, str, int, float, float]] = []
    for br, uf in sorted(grupos_br_uf.keys()):
        lks_par = grupos_br_uf[(br, uf)]
        km_par = sum(lk["km"] for lk in lks_par)
        if km_par < km_min_ranking:
            continue
        med_par = mediana_ponderada_km([(lk["razao"], lk["km"]) for lk in lks_par])
        reg_par = uf_para_regiao.get(uf, lks_par[0]["regiao"])
        pares_elegiveis.append((br, uf, reg_par, len(lks_par), km_par, med_par))

    abaixo_ord = sorted(
        [(br, uf, med) for br, uf, _, _, _, med in pares_elegiveis if med < 1.0],
        key=lambda x: (x[2], x[0], x[1]),
    )
    acima_ord = sorted(
        [(br, uf, med) for br, uf, _, _, _, med in pares_elegiveis if med > 1.0],
        key=lambda x: (-x[2], x[0], x[1]),
    )
    rank_abaixo_map = {(br, uf): idx for idx, (br, uf, _) in enumerate(abaixo_ord, start=1)}
    rank_acima_map = {(br, uf): idx for idx, (br, uf, _) in enumerate(acima_ord, start=1)}

    for br, uf, reg_par, n_par, km_par, med_par in pares_elegiveis:
        linhas_saida.append(
            _linha_rede_euclid(
                ano_base,
                "br_uf",
                br=br,
                uf=uf,
                regiao=reg_par,
                n_links=str(n_par),
                km=f"{km_par:.2f}",
                mediana_razao_pond_km=f"{med_par:.3f}",
                rank_abaixo=str(rank_abaixo_map[(br, uf)]) if (br, uf) in rank_abaixo_map else "",
                rank_acima=str(rank_acima_map[(br, uf)]) if (br, uf) in rank_acima_map else "",
            )
        )

    return linhas_saida


def contar_pares_br_uf_abaixo_limiar(
    linhas_links: Sequence[dict[str, Any]],
    linhas_uf_regiao: Sequence[dict[str, Any]],
    brs: Sequence[str] = BRS_CL_DNIT,
    km_min_ranking: float = KM_MIN_RANKING,
) -> int:
    """Conta quantos pares (BR, UF) ficaram abaixo do limiar de extensão para o prov (Decisão 4)."""
    brs_set = {str(b).strip() for b in brs}
    lookup_uf = {str(r.get("id_pnct", "")).strip(): str(r.get("uf", "")).strip() for r in linhas_uf_regiao}
    km_por_par: dict[tuple[str, str], float] = {}
    for lk in linhas_links:
        pid = str(lk.get("id_pnct", "")).strip()
        uf = lookup_uf.get(pid, "")
        km = _parse_float_positivo(lk, "km", pid)
        corrs = list(dict.fromkeys(c.strip() for c in str(lk.get("corredores", "")).split(";") if c.strip() in brs_set))
        for br in corrs:
            km_por_par[(br, uf)] = km_por_par.get((br, uf), 0.0) + km
    return sum(1 for km_par in km_por_par.values() if km_par < km_min_ranking)


def classificar_razao(razao: float | None) -> str:
    """Classifica a razão modelo / oficial nas 7 classes simétricas em log da Decisão 3."""
    if razao is None or math.isnan(razao) or razao <= 0:
        return "sem_dado"
    if razao < 0.50:
        return "< 0,50"
    if razao < 0.67:
        return "0,50–0,67"
    if razao < 0.91:
        return "0,67–0,91"
    if razao <= 1.10:
        return "0,91–1,10"
    if razao <= 1.50:
        return "1,10–1,50"
    if razao <= 2.00:
        return "1,50–2,00"
    return "> 2,00"


def calcular_razoes_links(
    linhas_links: Sequence[dict[str, Any]],
) -> dict[str, dict[str, float | None]]:
    """Calcula razões modelo / oficial por link para rede_exp e euclid_exp (Decisão 2)."""
    res: dict[str, dict[str, float | None]] = {}
    for r in linhas_links:
        pid = str(r["id_pnct"])
        v_ofc = float(r["vmda_oficial"]) if r.get("vmda_oficial") else None
        v_rede = float(r["vmda_rede_exp"]) if r.get("vmda_rede_exp") else None
        v_euclid = float(r["vmda_euclid_exp"]) if r.get("vmda_euclid_exp") else None

        r_rede = (v_rede / v_ofc) if (v_ofc and v_ofc > 0 and v_rede is not None) else None
        r_euclid = (v_euclid / v_ofc) if (v_ofc and v_ofc > 0 and v_euclid is not None) else None

        res[pid] = {
            "oficial": v_ofc,
            "rede_exp": v_rede,
            "euclid_exp": v_euclid,
            "razao_rede_exp": r_rede,
            "razao_euclid_exp": r_euclid,
        }
    return res


def calcular_tabela_resumo(
    linhas_links: Sequence[dict[str, Any]],
    brs: Sequence[str] = BRS_CL_DNIT,
    modelos: Sequence[str] = MODELOS,
) -> list[dict[str, str]]:
    """Gera linhas do resumo tabular de erro por BR e modelo (Decisão 4)."""
    tabela: list[dict[str, str]] = []

    for mod in modelos:
        for br in (*brs, "TOTAL"):
            if br == "TOTAL":
                sub = list(linhas_links)
            else:
                sub = [r for r in linhas_links if br in str(r.get("corredores", "")).split(";")]

            valid = [
                r for r in sub
                if r.get("vmda_oficial") and float(r["vmda_oficial"]) > 0
            ]
            km_com_ofc = sum(float(r["km"]) for r in valid)

            razoes = [float(r[f"vmda_{mod}"]) / float(r["vmda_oficial"]) for r in valid]
            mediana = percentil(razoes, 50.0) if razoes else float("nan")

            km_por_classe = {c: 0.0 for c in CLASSES_RAZAO}
            for r in valid:
                rz = float(r[f"vmda_{mod}"]) / float(r["vmda_oficial"])
                cls = classificar_razao(rz)
                if cls in km_por_classe:
                    km_por_classe[cls] += float(r["km"])

            pct_por_classe = {
                c: (100.0 * km_por_classe[c] / km_com_ofc if km_com_ofc > 0 else 0.0)
                for c in CLASSES_RAZAO
            }

            pct_menor_067 = pct_por_classe["< 0,50"] + pct_por_classe["0,50–0,67"]
            pct_maior_150 = pct_por_classe["1,50–2,00"] + pct_por_classe["> 2,00"]

            # 3 links de maior |log(razão)|
            ranked = sorted(
                valid,
                key=lambda r: abs(math.log(float(r[f"vmda_{mod}"]) / float(r["vmda_oficial"]))),
                reverse=True,
            )
            top3 = ranked[:3]

            linha: dict[str, str] = {
                "br": br,
                "modelo": mod,
                "km_com_oficial": f"{km_com_ofc:.1f}",
                "mediana_razao": f"{mediana:.3f}",
                "pct_km_menor_0_50": f"{pct_por_classe['< 0,50']:.1f}",
                "pct_km_0_50_0_67": f"{pct_por_classe['0,50–0,67']:.1f}",
                "pct_km_0_67_0_91": f"{pct_por_classe['0,67–0,91']:.1f}",
                "pct_km_0_91_1_10": f"{pct_por_classe['0,91–1,10']:.1f}",
                "pct_km_1_10_1_50": f"{pct_por_classe['1,10–1,50']:.1f}",
                "pct_km_1_50_2_00": f"{pct_por_classe['1,50–2,00']:.1f}",
                "pct_km_maior_2_00": f"{pct_por_classe['> 2,00']:.1f}",
                "pct_km_menor_0_67": f"{pct_menor_067:.1f}",
                "pct_km_maior_1_50": f"{pct_maior_150:.1f}",
            }

            for i in range(3):
                idx = i + 1
                if i < len(top3):
                    tk = top3[i]
                    linha[f"top{idx}_id_pnct"] = str(tk["id_pnct"])
                    linha[f"top{idx}_km"] = f"{float(tk['km']):.3f}"
                    linha[f"top{idx}_oficial"] = f"{float(tk['vmda_oficial']):.2f}"
                    linha[f"top{idx}_predito"] = f"{float(tk[f'vmda_{mod}']):.2f}"
                else:
                    linha[f"top{idx}_id_pnct"] = ""
                    linha[f"top{idx}_km"] = ""
                    linha[f"top{idx}_oficial"] = ""
                    linha[f"top{idx}_predito"] = ""

            tabela.append(linha)

    return tabela


def carregar_rotulos_brs(
    caminho_rodovias_csv: pathlib.Path | str = DEFAULT_RODOVIAS_CSV,
) -> list[tuple[str, float, float]]:
    """Carrega posições já otimizadas de rótulo para cada uma das 10 BRs (Decisão 3)."""
    p = pathlib.Path(caminho_rodovias_csv)
    if not p.exists():
        return []

    import pyproj
    transformer = pyproj.Transformer.from_crs("EPSG:4674", CRS_METRICO, always_xy=True)

    rotulos: list[tuple[str, float, float]] = []
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            br = r.get("br", "").strip()
            rot_str = r.get("rotulos", "").strip()
            if rot_str:
                lon_s, lat_s = rot_str.split(";")
                px, py = transformer.transform(float(lon_s), float(lat_s))
                rotulos.append((br, px, py))
    return rotulos


def montar_dados_plotados(linhas_csv: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gera lista de dados plotados para rastreabilidade no .prov.json."""
    return [
        {"serie": None, "x": str(r["id_pnct"]), "y": round(float(r["km"]), 3)}
        for r in linhas_csv
    ]


def prov_resumo_erro(
    caminho_csv: pathlib.Path | str,
    caminho_links_csv: pathlib.Path | str,
    linhas_resumo: Sequence[dict[str, str]],
) -> dict[str, Any]:
    """Monta metadados do arquivo .prov.json do resumo tabular de erro (Decisão 4)."""
    p_csv = pathlib.Path(caminho_csv)
    p_links = pathlib.Path(caminho_links_csv)

    return {
        "script": SCRIPT_RELATIVO,
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "git_commit": obter_git_commit(),
        "entradas": {
            "vmda_links_modelos_2024": {
                "caminho": caminho_relativo_ao_repo(p_links),
                "sha256": calcular_sha256(p_links),
            }
        },
        "saida": {
            "caminho": caminho_relativo_ao_repo(p_csv),
            "sha256": calcular_sha256(p_csv),
        },
        "constantes": {
            "brs_alvo": list(BRS_CL_DNIT),
            "modelos": list(MODELOS),
            "classes_razao": list(CLASSES_RAZAO),
            "n_linhas": len(linhas_resumo),
        },
    }


def prov_rede_vs_euclid(
    caminho_csv: pathlib.Path | str,
    caminho_links_csv: pathlib.Path | str,
    caminho_links_uf_csv: pathlib.Path | str,
    linhas_rede_euclid: Sequence[dict[str, str]],
    n_pares_br_uf_abaixo_do_limiar: int,
    km_min_ranking: float = KM_MIN_RANKING,
) -> dict[str, Any]:
    """Monta metadados do arquivo .prov.json da tabela rede_exp ÷ euclid_exp (Decisão 4)."""
    p_csv = pathlib.Path(caminho_csv)
    p_links = pathlib.Path(caminho_links_csv)
    p_links_uf = pathlib.Path(caminho_links_uf_csv)

    return {
        "script": SCRIPT_RELATIVO,
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "git_commit": obter_git_commit(),
        "entradas": {
            "vmda_links_modelos_2024": {
                "caminho": caminho_relativo_ao_repo(p_links),
                "sha256": calcular_sha256(p_links),
            },
            "links_uf_regiao_2024": {
                "caminho": caminho_relativo_ao_repo(p_links_uf),
                "sha256": calcular_sha256(p_links_uf),
            },
        },
        "saida": {
            "caminho": caminho_relativo_ao_repo(p_csv),
            "sha256": calcular_sha256(p_csv),
        },
        "constantes": {
            "brs_alvo": list(BRS_CL_DNIT),
            "classes_rede_euclid": [
                {
                    "classe": cid,
                    "rotulo": rotulo,
                    "limite_inf": LIMITES_REDE_EUCLID[cid][0],
                    "limite_sup": LIMITES_REDE_EUCLID[cid][1],
                }
                for cid, rotulo in CLASSES_REDE_EUCLID
            ],
            "km_min_ranking": km_min_ranking,
            "convencao_multi_corredor": (
                "Link com múltiplos corredores entra em cada BR de BRS_CL_DNIT "
                "(mesma convenção de bin/leitura_mapa_erro_2024.py)"
            ),
            "n_pares_br_uf_abaixo_do_limiar": n_pares_br_uf_abaixo_do_limiar,
            "n_linhas": len(linhas_rede_euclid),
        },
    }


def _validar_idioma(idioma: str) -> None:
    if idioma not in IDIOMAS_VALIDOS:
        raise ValueError(f"idioma inválido: {idioma}; esperado um de {IDIOMAS_VALIDOS}")


def fmt_num(valor: float | int, casas: int = 1, idioma: str = IDIOMA_PADRAO) -> str:
    """Formata número conforme o idioma (pt-BR ou en-US)."""
    _validar_idioma(idioma)
    if idioma == "pt":
        return fmt_br(float(valor), casas)
    texto = f"{valor:,.{casas}f}"
    if texto.startswith("-") and set(texto[1:]) <= set("0.,"):
        texto = texto[1:]
    return texto


def _escrever_csv_dict(
    caminho: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[Mapping[str, Any]],
) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(colunas))
        writer.writeheader()
        writer.writerows(linhas)


def comparar_csv_em_tmp(
    caminho_versionado: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[Mapping[str, Any]],
) -> str:
    """Decisão 9: grava CSV recalculado em diretório temporário e compara byte a byte com o versionado."""
    if not caminho_versionado.exists():
        raise ValueError(f"Modo en: CSV versionado ausente em {caminho_versionado}")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = pathlib.Path(tmpdir) / caminho_versionado.name
        _escrever_csv_dict(tmp_csv, colunas, linhas)
        if tmp_csv.read_bytes() != caminho_versionado.read_bytes():
            raise ValueError(
                f"Modo en: CSV recalculado difere byte a byte do versionado {caminho_versionado}"
            )
    return calcular_sha256(caminho_versionado)


def _obter_timestamp_reaproveitado(prov_path: pathlib.Path, sha_png: str) -> str:
    if prov_path.exists():
        try:
            prev = json.loads(prov_path.read_text(encoding="utf-8"))
            if prev.get("grafico", {}).get("sha256") == sha_png and prev.get("gerado_em"):
                return str(prev["gerado_em"])
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def prov_grafico_erro(
    caminho_csv: pathlib.Path | str,
    caminho_rede_euclid_csv: pathlib.Path | str,
    linhas_rede_euclid: Sequence[dict[str, Any]],
    caminho_png: pathlib.Path | str,
    caminho_pdf: pathlib.Path | str,
    dados_plotados: list[dict[str, Any]],
    quadro_bounds: tuple[float, float, float, float],
    fonte_url: str,
    fonte_data_acesso: str,
    n_postos: int,
    idioma: str = IDIOMA_PADRAO,
    versao_pt: str | None = None,
    versao_pt_sha256: Mapping[str, str] | None = None,
    recorte: str | None = None,
    gerado_em: str | None = None,
) -> dict[str, Any]:
    """Monta metadados do arquivo .prov.json da figura comparativa de erro (Decisão 8)."""
    _validar_idioma(idioma)
    x_min, y_min, x_max, y_max = quadro_bounds
    p_csv = pathlib.Path(caminho_csv)
    p_rede_euclid = pathlib.Path(caminho_rede_euclid_csv)
    p_png = pathlib.Path(caminho_png)
    p_pdf = pathlib.Path(caminho_pdf)

    tot_rows = [r for r in linhas_rede_euclid if r.get("nivel") == "total"]
    if len(tot_rows) != 1:
        raise ValueError(
            f"Esperada exatamente 1 linha nivel='total' em linhas_rede_euclid, obtidas {len(tot_rows)}"
        )
    tot = tot_rows[0]
    n_links_pt = fmt_br(int(tot["n_links"]), 0)
    km_pt = fmt_br(float(tot["km"]), 0)
    n_postos_pt = fmt_br(n_postos, 0)

    n_links_alt = fmt_num(int(tot["n_links"]), 0, idioma)
    km_alt = fmt_num(float(tot["km"]), 0, idioma)
    n_postos_alt = fmt_num(n_postos, 0, idioma)

    recorte_final = recorte if recorte is not None else (
        f"Brasil (ano-base 2024, linhagem cl_dnit): razão por link nos 10 corredores federais "
        f"({n_links_pt} links, {km_pt} km) em 2 painéis: (a) Network Kriging (rede_exp) ÷ VMDa oficial "
        f"(predição ilustrativa nos links não monitorados) e (b) Network Kriging (rede_exp) ÷ Kriging "
        f"euclidiano (euclid_exp); {n_postos_pt} postos avaliados; bounds EPSG:5880 "
        f"x [{x_min:.1f}, {x_max:.1f}], y [{y_min:.1f}, {y_max:.1f}]"
    )
    alt_sugerido = ROTULOS[idioma]["alt_sugerido"].format(
        n_links=n_links_alt,
        km=km_alt,
        n_postos=n_postos_alt,
    )

    res: dict[str, Any] = {
        "fonte_url": fonte_url,
        "fonte_data_acesso": fonte_data_acesso,
        "arquivo_origem": {
            "caminho": caminho_relativo_ao_repo(p_csv),
            "sha256": calcular_sha256(p_csv),
        },
        "entradas": {
            "rede_vs_euclid": {
                "caminho": caminho_relativo_ao_repo(p_rede_euclid),
                "sha256": calcular_sha256(p_rede_euclid),
            },
        },
        "recorte": recorte_final,
        "dados_plotados": dados_plotados,
        "grafico": {
            "arquivo": caminho_relativo_ao_repo(p_png),
            "sha256": calcular_sha256(p_png),
        },
        "grafico_pdf": {
            "arquivo": caminho_relativo_ao_repo(p_pdf),
            "sha256": calcular_sha256(p_pdf),
        },
        "alt_sugerido": alt_sugerido,
        "gerado_em": gerado_em if gerado_em is not None else datetime.now(timezone.utc).isoformat(),
        "script": SCRIPT_RELATIVO,
        "git_commit": obter_git_commit(),
        "quadro_bounds_5880": {
            "x_min": round(x_min, 3),
            "y_min": round(y_min, 3),
            "x_max": round(x_max, 3),
            "y_max": round(y_max, 3),
        },
        "escala_km": ESCALA_KM,
        "inset": {"x0": INSET_X0, "y0": INSET_Y0, "w": INSET_W, "h": INSET_H},
    }
    if idioma != IDIOMA_PADRAO:
        res["idioma"] = idioma
    if versao_pt is not None:
        res["versao_pt"] = versao_pt
    if versao_pt_sha256 is not None:
        res["versao_pt_sha256"] = dict(versao_pt_sha256)
    return res


def desenhar_mapa_erro_modelos_2024(
    gdf_links: Any,
    postos: Sequence[dict[str, Any]],
    rotulos_br: Sequence[tuple[str, float, float]],
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    estados_raw: Any,
    caminho_png: pathlib.Path | str = DEFAULT_SAIDA_PNG,
    caminho_pdf: pathlib.Path | str = DEFAULT_SAIDA_PDF,
    linhas_rede_euclid: Sequence[dict[str, Any]] | None = None,
    idioma: str = IDIOMA_PADRAO,
) -> None:
    """Desenha a figura com 2 painéis lado a lado em PNG (300 dpi) e PDF vetorial determinístico."""
    _validar_idioma(idioma)
    rot = ROTULOS[idioma]

    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from shapely.geometry import Point, box

    validar_luminancia_paleta_rede_euclid(CORES_REDE_EUCLID, COR_DIVISAS_UF)

    if linhas_rede_euclid is None:
        raise ValueError("linhas_rede_euclid é obrigatório para desenhar o painel (b)")

    tot_rows = [r for r in linhas_rede_euclid if r.get("nivel") == "total"]
    if len(tot_rows) != 1:
        raise ValueError(
            f"Esperada exatamente 1 linha nivel='total' em linhas_rede_euclid, obtidas {len(tot_rows)}"
        )
    tot_row = tot_rows[0]
    cls_map = {str(r["classe"]): r for r in linhas_rede_euclid if r.get("nivel") == "classe"}
    faltando_cls = [cid for cid, _ in CLASSES_REDE_EUCLID if cid not in cls_map]
    if faltando_cls:
        raise ValueError(f"Classes ausentes em linhas_rede_euclid: {faltando_cls}")

    c_png = pathlib.Path(caminho_png)
    c_pdf = pathlib.Path(caminho_pdf)
    c_png.parent.mkdir(parents=True, exist_ok=True)
    c_pdf.parent.mkdir(parents=True, exist_ok=True)

    quadro_box = box(x_min, y_min, x_max, y_max)
    estados_q = gpd.clip(estados_raw, quadro_box)
    links_q = gpd.clip(gdf_links, quadro_box)

    # Postos projetados
    pts_geom = [Point(float(p["lon"]), float(p["lat"])) for p in postos]
    pts_5880 = gpd.GeoSeries(pts_geom, crs="EPSG:4674").to_crs(CRS_METRICO)
    pts_x = [pt.x for pt in pts_5880]
    pts_y = [pt.y for pt in pts_5880]

    largura_in = LARGURA_CM / 2.54
    altura_in = ALTURA_CM / 2.54

    fig, axes = plt.subplots(1, 2, figsize=(largura_in, altura_in))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.24, wspace=0.04)

    titulos_paineis = (rot["painel_a"], rot["painel_b"])
    paineis = list(zip(titulos_paineis, COLUNAS_CLASSES))

    for idx_painel, (ax, (titulo, col_classe)) in enumerate(zip(axes, paineis)):
        ax.set_facecolor("#ffffff")
        ax.set_title(titulo, fontsize=9.0, fontweight="bold", pad=6)

        if col_classe not in links_q.columns:
            raise ValueError(f"Coluna '{col_classe}' ausente em gdf_links")

        # 1. Base estadual
        estados_q.plot(ax=ax, facecolor="#f4f4f0", edgecolor=COR_DIVISAS_UF, linewidth=0.4, zorder=1)

        # 2. Links rodoviários por classe
        if idx_painel == 0:
            for cls in ORDEM_CLASSES_ERRO:
                sub = links_q[links_q[col_classe] == cls]
                if not sub.empty:
                    sub.plot(
                        ax=ax,
                        color=CORES_ERRO[cls],
                        linewidth=LARGURAS_ERRO[cls],
                        zorder=ZORDERS_ERRO[cls],
                    )
        else:
            desconhecidas = set(links_q[col_classe].dropna().unique()) - set(CORES_REDE_EUCLID.keys())
            nulas = int(links_q[col_classe].isna().sum())
            if desconhecidas or nulas:
                raise ValueError(
                    f"Classes inválidas ou ausentes no painel (b) ({col_classe}): "
                    f"desconhecidas={sorted(desconhecidas)}, nulas={nulas}"
                )
            for cid in sorted(CORES_REDE_EUCLID.keys(), key=lambda c: ZORDERS_REDE_EUCLID[c]):
                sub = links_q[links_q[col_classe] == cid]
                if not sub.empty:
                    sub.plot(
                        ax=ax,
                        color=CORES_REDE_EUCLID[cid],
                        linewidth=LARGURAS_REDE_EUCLID[cid],
                        zorder=ZORDERS_REDE_EUCLID[cid],
                    )

        # 3. Postos avaliados (100) como pontos pretos pequenos nos dois painéis (Decisão 6)
        ax.scatter(
            pts_x,
            pts_y,
            s=8,
            color="#111111",
            edgecolor="none",
            zorder=5,
        )

        # 4. Rótulo de cada BR uma vez (como na Figura 1, Decisão 6)
        for br, px, py in rotulos_br:
            ax.text(
                px,
                py,
                f"BR-{br}",
                fontsize=6.5,
                fontweight="semibold",
                color="#333333",
                ha="center",
                va="center",
                zorder=8,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
            )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.apply_aspect()

    # Inset no painel (a) (canto inferior esquerdo)
    desenhar_inset(axes[0], estados_raw, x_min, y_min, x_max, y_max, idioma=idioma)

    # Escala e Norte no painel (b) (canto inferior direito)
    x_cen, y_esc = desenhar_escala(axes[1], x_max, y_min, idioma=idioma)
    desenhar_norte(axes[1], x_cen, y_esc, idioma=idioma)

    # Duas legendas, uma sob cada painel, ancoradas no centro x de cada eixo (Decisão 7)
    pos_a = axes[0].get_position()
    pos_b = axes[1].get_position()
    x_cen_a = 0.5 * (pos_a.x0 + pos_a.x1)
    x_cen_b = 0.5 * (pos_b.x0 + pos_b.x1)
    y_leg_top = min(pos_a.y0, pos_b.y0) - 0.015

    elem_posto_a = Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor="#111111",
        markeredgecolor="none",
        markersize=4.0,
        label=rot["leg_posto"].format(n=len(postos)),
    )
    elem_sem_dado = Line2D(
        [0],
        [0],
        color=CORES_ERRO["sem_dado"],
        lw=LARGURAS_ERRO["sem_dado"],
        label=rot["leg_sem_dado"],
    )
    handles_a = [
        *[
            Line2D(
                [0],
                [0],
                color=CORES_ERRO[cls],
                lw=LARGURAS_ERRO[cls],
                label=rot[CHAVES_ROTULO_CLASSE_ERRO[cls]],
            )
            for cls in CLASSES_RAZAO
        ],
        elem_sem_dado,
        elem_posto_a,
    ]
    leg_a = fig.legend(
        handles=handles_a,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=6.6,
        bbox_to_anchor=(x_cen_a, y_leg_top),
        title=rot["leg_a_titulo"],
        title_fontsize=7.0,
        columnspacing=0.9,
        handlelength=1.4,
        handletextpad=0.45,
        labelspacing=0.4,
        borderaxespad=0.0,
    )
    leg_a.get_title().set_multialignment("center")
    leg_a.get_title().set_fontweight("bold")

    km_tot_fmt = fmt_num(float(tot_row["km"]), 0, idioma)
    n_tot_fmt = fmt_num(int(tot_row["n_links"]), 0, idioma)
    elem_posto_b = Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor="#111111",
        markeredgecolor="none",
        markersize=4.0,
        label=rot["leg_posto"].format(n=len(postos)),
    )
    handles_b = [
        *[
            Line2D(
                [0],
                [0],
                color=CORES_REDE_EUCLID[cid],
                lw=LARGURAS_REDE_EUCLID[cid],
                label=f"{rot[f'classe_b_{cid}']}: {fmt_num(float(cls_map[cid]['pct_km']), 1, idioma)}%",
            )
            for cid, _ in CLASSES_REDE_EUCLID
        ],
        elem_posto_b,
    ]
    leg_b = fig.legend(
        handles=handles_b,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=6.6,
        bbox_to_anchor=(x_cen_b, y_leg_top),
        title=rot["leg_b_titulo"].format(km=km_tot_fmt, n_links=n_tot_fmt),
        title_fontsize=7.0,
        columnspacing=0.9,
        handlelength=1.4,
        handletextpad=0.45,
        labelspacing=0.4,
        borderaxespad=0.0,
    )
    leg_b.get_title().set_multialignment("center")
    leg_b.get_title().set_fontweight("bold")

    # Rodapé obrigatório (Decisão 7)
    rodape_art = fig.text(
        0.5,
        0.012,
        rot["rodape"],
        fontsize=6.3,
        color="#555555",
        ha="center",
        va="bottom",
    )

    # Guarda de sobreposição do layout (Decisão 7)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    caixas_layout = [
        ("eixo_a", axes[0].get_window_extent(renderer=renderer)),
        ("eixo_b", axes[1].get_window_extent(renderer=renderer)),
        ("legenda_a", leg_a.get_window_extent(renderer=renderer)),
        ("legenda_b", leg_b.get_window_extent(renderer=renderer)),
        ("rodape", rodape_art.get_window_extent(renderer=renderer)),
    ]
    for i in range(len(caixas_layout)):
        nome_a, bb_a = caixas_layout[i]
        for j in range(i + 1, len(caixas_layout)):
            nome_b, bb_b = caixas_layout[j]
            if bb_a.overlaps(bb_b):
                plt.close(fig)
                raise ValueError(
                    f"Sobreposição no layout da figura entre {nome_a} "
                    f"({[round(float(v), 1) for v in bb_a.extents]}) e {nome_b} "
                    f"({[round(float(v), 1) for v in bb_b.extents]})"
                )

    # Gravação determinística sem metadados variáveis
    fig.savefig(c_png, dpi=300, bbox_inches="tight", pad_inches=0.04, metadata={"Software": None})
    fig.savefig(
        c_pdf,
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"CreationDate": None, "Creator": None, "Producer": None},
    )
    plt.close(fig)


def leitura_mapa_erro(
    caminho_tabela_csv: pathlib.Path | str = DEFAULT_TABELA_CSV,
    caminho_rede_euclid_csv: pathlib.Path | str = DEFAULT_REDE_EUCLID_CSV,
    root: pathlib.Path = ROOT,
) -> list[dict[str, Any]]:
    """Monta a lista de itens da chave `leitura` do mapa de erro 2024 (Decisões 4, 9, 10).

    Lê a tabela BR × UF (leitura_mapa_erro_2024_por_br_uf.csv) para o painel (a) e o resumo
    rede_exp ÷ euclid_exp (mapa_erro_modelos_2024_rede_vs_euclid.csv) para o painel (b), gerando:
    - 1 item cautela obrigatório (texto fixo sobre divergência vs erro e limiar de postos);
    - Bloco do painel (a) (`rede_exp` ÷ oficial, sem o antigo bloco `euclid_exp` ÷ oficial):
      - 1 item estrutura: BR de maior e menor mediana ponderada, % km < 0,67 e > 1,50;
      - 4 itens divergência: medianas por região, top 3 mais e menos divergentes do ranking
        (extensão >= 100 km), e UFs de maior/menor divergência (extensão >= 100 km);
      - 1 item desempenho: contagem de rodovias e UFs avaliadas (>= 5 postos);
      - 9 itens desempenho: RMSE LOOCV e Bloco de cada BR com status avaliado;
      - 9 itens desempenho: RMSE LOOCV e Bloco de cada UF com status avaliado.
    - Bloco do painel (b) (`rede_exp` ÷ `euclid_exp`, origem em `mapa_erro_modelos_2024_rede_vs_euclid.csv`):
      - 1 item estrutura: n de links, km total, mediana ponderada de |rede/euclid − 1| e % entre 0,91 e 1,10;
      - 1 item estrutura: % da extensão em cada uma das 7 classes na ordem;
      - 1 item divergência: até 3 pares BR × UF com maior afastamento (rede abaixo do euclidiano, >= 100 km);
      - 1 item divergência: até 3 pares BR × UF com maior afastamento (rede acima do euclidiano, >= 100 km).
    """
    p_csv = pathlib.Path(caminho_tabela_csv)
    if not p_csv.is_absolute():
        p_csv = root / p_csv
    if not p_csv.exists():
        raise FileNotFoundError(f"Tabela de leitura BR × UF ausente: {p_csv}")

    p_re_csv = pathlib.Path(caminho_rede_euclid_csv)
    if not p_re_csv.is_absolute():
        p_re_csv = root / p_re_csv
    if not p_re_csv.exists():
        raise FileNotFoundError(f"Resumo rede_exp ÷ euclid_exp ausente: {p_re_csv}")

    try:
        csv_rel = str(p_csv.resolve().relative_to(root.resolve()))
    except ValueError:
        csv_rel = caminho_relativo_ao_repo(p_csv)
    try:
        csv_re_rel = str(p_re_csv.resolve().relative_to(root.resolve()))
    except ValueError:
        csv_re_rel = caminho_relativo_ao_repo(p_re_csv)

    linhas = ler_csv(p_csv)
    linhas_re = ler_csv(p_re_csv)

    def cel(coluna: str, **filtro: Any) -> dict[str, Any]:
        return {"coluna": coluna, "filtro": {k: str(v) for k, v in filtro.items()}}

    def val(coluna: str, **filtro: Any) -> float:
        return valor_da_celula(linhas, cel(coluna, **filtro))

    def val_re(coluna: str, **filtro: Any) -> float:
        return valor_da_celula(linhas_re, cel(coluna, **filtro))

    itens: list[dict[str, Any]] = []

    # 1. Cautela obrigatória (Decisão 10, exatamente 1 item, texto fixo)
    km_total = val("div_km_com_oficial", nivel="total", modelo="rede_exp")
    n_postos_total = val("des_n_postos", nivel="total", modelo="rede_exp")
    frase_cautela = (
        f"Nos links sem contagem a razão mede divergência entre o modelo e o VMDa oficial, "
        f"não erro, porque nenhum dos dois foi validado ali ({fmt_br(km_total, 1)} km com dado oficial); "
        f"desempenho só se afirma com pelo menos 5 postos avaliados ({int(n_postos_total)} postos avaliados no total)."
    )
    itens.append(
        item(
            tipo="cautela",
            frase=frase_cautela,
            numeros=[km_total, n_postos_total],
            csv=csv_rel,
            celulas=[
                cel("div_km_com_oficial", nivel="total", modelo="rede_exp"),
                cel("des_n_postos", nivel="total", modelo="rede_exp"),
            ],
            parametros=[5],
            root=root,
        )
    )

    for mod in ("rede_exp",):
        # 2. Estrutura por BR (Decisão 10)
        brs_linhas = [r for r in linhas if r["modelo"] == mod and r["nivel"] == "br"]
        br_max = max(brs_linhas, key=lambda r: float(r["div_mediana_razao_pond_km"]))["br"]
        br_min = min(brs_linhas, key=lambda r: float(r["div_mediana_razao_pond_km"]))["br"]
        med_max = val("div_mediana_razao_pond_km", nivel="br", br=br_max, modelo=mod)
        med_min = val("div_mediana_razao_pond_km", nivel="br", br=br_min, modelo=mod)
        pct_menor = val("div_pct_km_menor_0_67", nivel="total", modelo=mod)
        pct_maior = val("div_pct_km_maior_1_50", nivel="total", modelo=mod)

        frase_est = (
            f"No modelo {mod}, a BR-{br_max} apresentou a maior mediana ponderada de razão predito/oficial ({fmt_br(med_max, 3)}) "
            f"e a BR-{br_min} a menor ({fmt_br(med_min, 3)}); no total da malha, {fmt_br(pct_menor, 1)}% da extensão "
            f"ficou abaixo de 0,67 e {fmt_br(pct_maior, 1)}% acima de 1,50."
        )
        itens.append(
            item(
                tipo="estrutura",
                frase=frase_est,
                numeros=[med_max, med_min, pct_menor, pct_maior],
                csv=csv_rel,
                celulas=[
                    cel("div_mediana_razao_pond_km", nivel="br", br=br_max, modelo=mod),
                    cel("div_mediana_razao_pond_km", nivel="br", br=br_min, modelo=mod),
                    cel("div_pct_km_menor_0_67", nivel="total", modelo=mod),
                    cel("div_pct_km_maior_1_50", nivel="total", modelo=mod),
                ],
                parametros=[0.67, 1.50],
                root=root,
            )
        )

        # 3. Recortes: mediana de cada grande região (Decisão 10)
        regs = ["CENTRO-OESTE", "NORDESTE", "NORTE", "SUDESTE", "SUL"]
        vals_regs = [val("div_mediana_razao_pond_km", nivel="regiao", regiao=r, modelo=mod) for r in regs]
        frase_reg = (
            f"No modelo {mod}, as medianas ponderadas da razão por grande região foram: "
            f"CENTRO-OESTE ({fmt_br(vals_regs[0], 3)}), NORDESTE ({fmt_br(vals_regs[1], 3)}), "
            f"NORTE ({fmt_br(vals_regs[2], 3)}), SUDESTE ({fmt_br(vals_regs[3], 3)}) e "
            f"SUL ({fmt_br(vals_regs[4], 3)})."
        )
        itens.append(
            item(
                tipo="divergencia",
                frase=frase_reg,
                numeros=vals_regs,
                csv=csv_rel,
                celulas=[cel("div_mediana_razao_pond_km", nivel="regiao", regiao=r, modelo=mod) for r in regs],
                root=root,
            )
        )

        # 4. Recortes: 3 pares BR × UF mais divergentes do ranking (Decisão 10)
        ranked = [r for r in linhas if r["modelo"] == mod and r["nivel"] == "br_uf" and r["div_rank_maior"]]
        top_mais = sorted(ranked, key=lambda r: int(r["div_rank_maior"]))[:3]
        vals_mais = [val("div_mediana_razao_pond_km", nivel="br_uf", br=r["br"], uf=r["uf"], modelo=mod) for r in top_mais]
        frase_mais = (
            f"No modelo {mod}, os três pares BR × UF mais divergentes no ranking com extensão mínima de 100 km foram "
            f"BR-{top_mais[0]['br']} em {top_mais[0]['uf']} ({fmt_br(vals_mais[0], 3)}), "
            f"BR-{top_mais[1]['br']} em {top_mais[1]['uf']} ({fmt_br(vals_mais[1], 3)}) e "
            f"BR-{top_mais[2]['br']} em {top_mais[2]['uf']} ({fmt_br(vals_mais[2], 3)})."
        )
        itens.append(
            item(
                tipo="divergencia",
                frase=frase_mais,
                numeros=vals_mais,
                csv=csv_rel,
                celulas=[cel("div_mediana_razao_pond_km", nivel="br_uf", br=r["br"], uf=r["uf"], modelo=mod) for r in top_mais],
                parametros=[100],
                root=root,
            )
        )

        # 5. Recortes: 3 pares BR × UF menos divergentes do ranking (Decisão 10)
        top_menos = sorted(ranked, key=lambda r: int(r["div_rank_menor"]))[:3]
        vals_menos = [val("div_mediana_razao_pond_km", nivel="br_uf", br=r["br"], uf=r["uf"], modelo=mod) for r in top_menos]
        frase_menos = (
            f"No modelo {mod}, os três pares BR × UF menos divergentes no ranking com extensão mínima de 100 km foram "
            f"BR-{top_menos[0]['br']} em {top_menos[0]['uf']} ({fmt_br(vals_menos[0], 3)}), "
            f"BR-{top_menos[1]['br']} em {top_menos[1]['uf']} ({fmt_br(vals_menos[1], 3)}) e "
            f"BR-{top_menos[2]['br']} em {top_menos[2]['uf']} ({fmt_br(vals_menos[2], 3)})."
        )
        itens.append(
            item(
                tipo="divergencia",
                frase=frase_menos,
                numeros=vals_menos,
                csv=csv_rel,
                celulas=[cel("div_mediana_razao_pond_km", nivel="br_uf", br=r["br"], uf=r["uf"], modelo=mod) for r in top_menos],
                parametros=[100],
                root=root,
            )
        )

        # 6. Recortes: UF de maior e menor divergência com km >= 100 (Decisão 10)
        ufs_100 = [r for r in linhas if r["modelo"] == mod and r["nivel"] == "uf" and float(r["div_km_com_oficial"]) >= 100.0]
        ufs_100_sorted = sorted(ufs_100, key=lambda r: abs(math.log(float(r["div_mediana_razao_pond_km"]))), reverse=True)
        uf_max, uf_min = ufs_100_sorted[0]["uf"], ufs_100_sorted[-1]["uf"]
        val_uf_max = val("div_mediana_razao_pond_km", nivel="uf", uf=uf_max, modelo=mod)
        val_uf_min = val("div_mediana_razao_pond_km", nivel="uf", uf=uf_min, modelo=mod)
        frase_uf = (
            f"No modelo {mod}, entre as unidades da federação com pelo menos 100 km de malha avaliada, "
            f"a maior divergência ocorreu em {uf_max} ({fmt_br(val_uf_max, 3)}) e a menor em {uf_min} ({fmt_br(val_uf_min, 3)})."
        )
        itens.append(
            item(
                tipo="divergencia",
                frase=frase_uf,
                numeros=[val_uf_max, val_uf_min],
                csv=csv_rel,
                celulas=[
                    cel("div_mediana_razao_pond_km", nivel="uf", uf=uf_max, modelo=mod),
                    cel("div_mediana_razao_pond_km", nivel="uf", uf=uf_min, modelo=mod),
                ],
                parametros=[100],
                root=root,
            )
        )

        # 7. Desempenho: contagem de BRs e UFs avaliadas (Decisão 10)
        n_brs_av = val("n_brs_desempenho_avaliado", nivel="total", modelo=mod)
        n_ufs_av = val("n_ufs_desempenho_avaliado", nivel="total", modelo=mod)
        frase_cont = (
            f"No modelo {mod}, exatamente {int(n_brs_av)} rodovias e {int(n_ufs_av)} unidades da federação "
            f"atingiram o status avaliado com pelo menos 5 postos de contagem contínua."
        )
        itens.append(
            item(
                tipo="desempenho",
                frase=frase_cont,
                numeros=[n_brs_av, n_ufs_av],
                csv=csv_rel,
                celulas=[
                    cel("n_brs_desempenho_avaliado", nivel="total", modelo=mod),
                    cel("n_ufs_desempenho_avaliado", nivel="total", modelo=mod),
                ],
                parametros=[5],
                root=root,
            )
        )

        # 8. Desempenho: RMSE LOOCV e Bloco de cada BR avaliada (Decisão 10)
        brs_av = sorted([r for r in linhas if r["modelo"] == mod and r["nivel"] == "br" and r["des_status"] == "avaliado"], key=lambda r: r["br"])
        for r in brs_av:
            b = r["br"]
            n_p = val("des_n_postos", nivel="br", br=b, modelo=mod)
            rmse_l = val("des_rmse_loocv", nivel="br", br=b, modelo=mod)
            rmse_b = val("des_rmse_bloco", nivel="br", br=b, modelo=mod)
            frase_b = (
                f"No modelo {mod}, o corredor BR-{b} com {int(n_p)} postos avaliados registrou "
                f"RMSE LOOCV de {fmt_br(rmse_l, 2)} e RMSE no Bloco Corredor de {fmt_br(rmse_b, 2)}."
            )
            itens.append(
                item(
                    tipo="desempenho",
                    frase=frase_b,
                    numeros=[n_p, rmse_l, rmse_b],
                    csv=csv_rel,
                    celulas=[
                        cel("des_n_postos", nivel="br", br=b, modelo=mod),
                        cel("des_rmse_loocv", nivel="br", br=b, modelo=mod),
                        cel("des_rmse_bloco", nivel="br", br=b, modelo=mod),
                    ],
                    root=root,
                )
            )

        # 9. Desempenho: RMSE LOOCV e Bloco de cada UF avaliada (Decisão 10)
        ufs_av = sorted([r for r in linhas if r["modelo"] == mod and r["nivel"] == "uf" and r["des_status"] == "avaliado"], key=lambda r: r["uf"])
        for r in ufs_av:
            u = r["uf"]
            n_p = val("des_n_postos", nivel="uf", uf=u, modelo=mod)
            rmse_l = val("des_rmse_loocv", nivel="uf", uf=u, modelo=mod)
            rmse_b = val("des_rmse_bloco", nivel="uf", uf=u, modelo=mod)
            frase_u = (
                f"No modelo {mod}, a unidade da federação {u} com {int(n_p)} postos avaliados registrou "
                f"RMSE LOOCV de {fmt_br(rmse_l, 2)} e RMSE no Bloco Corredor de {fmt_br(rmse_b, 2)}."
            )
            itens.append(
                item(
                    tipo="desempenho",
                    frase=frase_u,
                    numeros=[n_p, rmse_l, rmse_b],
                    csv=csv_rel,
                    celulas=[
                        cel("des_n_postos", nivel="uf", uf=u, modelo=mod),
                        cel("des_rmse_loocv", nivel="uf", uf=u, modelo=mod),
                        cel("des_rmse_bloco", nivel="uf", uf=u, modelo=mod),
                    ],
                    root=root,
                )
            )

    # 10. Painel (b): 4 itens com origem em mapa_erro_modelos_2024_rede_vs_euclid.csv (Decisão 9)
    n_links_re = val_re("n_links", nivel="total")
    km_re = val_re("km", nivel="total")
    med_desvio_re = val_re("mediana_desvio_abs_pct_pond_km", nivel="total")
    pct_0_91_1_10_re = val_re("pct_km_0_91_1_10", nivel="total")
    frase_re_tot = (
        f"No painel (b), a razão Network Kriging ÷ Kriging euclidiano existe nos "
        f"{fmt_br(n_links_re, 0)} links da malha ({fmt_br(km_re, 2)} km); a mediana ponderada por km "
        f"de |rede/euclid − 1| é {fmt_br(med_desvio_re, 1)}% e {fmt_br(pct_0_91_1_10_re, 1)}% da "
        f"extensão fica entre 0,91 e 1,10."
    )
    itens.append(
        item(
            tipo="estrutura",
            frase=frase_re_tot,
            numeros=[n_links_re, km_re, med_desvio_re, pct_0_91_1_10_re],
            csv=csv_re_rel,
            celulas=[
                cel("n_links", nivel="total"),
                cel("km", nivel="total"),
                cel("mediana_desvio_abs_pct_pond_km", nivel="total"),
                cel("pct_km_0_91_1_10", nivel="total"),
            ],
            parametros=[0.91, 1.10, 1],
            root=root,
        )
    )

    vals_cls = [val_re("pct_km", nivel="classe", classe=cid) for cid, _ in CLASSES_REDE_EUCLID]
    partes_cls = [
        f"{rotulo} ({fmt_br(pct, 1)}%)"
        for (_, rotulo), pct in zip(CLASSES_REDE_EUCLID, vals_cls)
    ]
    frase_re_cls = (
        "No painel (b), a participação da extensão em cada uma das sete classes de razão "
        "Network Kriging ÷ Kriging euclidiano foi: "
        + ", ".join(partes_cls[:-1])
        + " e "
        + partes_cls[-1]
        + "."
    )
    limites_re = sorted({
        lim
        for lim_inf, lim_sup in LIMITES_REDE_EUCLID.values()
        for lim in (lim_inf, lim_sup)
        if lim is not None
    })
    itens.append(
        item(
            tipo="estrutura",
            frase=frase_re_cls,
            numeros=vals_cls,
            csv=csv_re_rel,
            celulas=[cel("pct_km", nivel="classe", classe=cid) for cid, _ in CLASSES_REDE_EUCLID],
            parametros=limites_re,
            root=root,
        )
    )

    def _juntar_pt(partes: Sequence[str]) -> str:
        if len(partes) == 1:
            return partes[0]
        return ", ".join(partes[:-1]) + " e " + partes[-1]

    prefixo_pares = {1: "o par", 2: "os dois pares", 3: "os três pares"}

    for campo_rank, lado_txt in (
        ("rank_abaixo", "rede abaixo do euclidiano"),
        ("rank_acima", "rede acima do euclidiano"),
    ):
        pares_lado = sorted(
            [r for r in linhas_re if r["nivel"] == "br_uf" and r[campo_rank]],
            key=lambda r: int(r[campo_rank]),
        )[:3]
        if not pares_lado:
            raise ValueError(f"Nenhum par br_uf com {campo_rank} encontrado em {csv_re_rel}")
        vals_lado = [
            val_re("mediana_razao_pond_km", nivel="br_uf", br=r["br"], uf=r["uf"])
            for r in pares_lado
        ]
        partes_lado = [
            f"BR-{r['br']} em {r['uf']} ({fmt_br(v, 3)})"
            for r, v in zip(pares_lado, vals_lado)
        ]
        verbo = "foi" if len(pares_lado) == 1 else "foram"
        frase_lado = (
            f"No painel (b), {prefixo_pares[len(pares_lado)]} BR × UF com extensão mínima de "
            f"{fmt_br(KM_MIN_RANKING, 0)} km de maior afastamento com a {lado_txt} "
            f"{verbo} {_juntar_pt(partes_lado)}."
        )
        itens.append(
            item(
                tipo="divergencia",
                frase=frase_lado,
                numeros=vals_lado,
                csv=csv_re_rel,
                celulas=[
                    cel("mediana_razao_pond_km", nivel="br_uf", br=r["br"], uf=r["uf"])
                    for r in pares_lado
                ],
                parametros=[int(KM_MIN_RANKING)],
                root=root,
            )
        )

    return itens


def executar(
    caminho_links_csv: pathlib.Path | str = DEFAULT_LINKS_CSV,
    caminho_links_uf_csv: pathlib.Path | str = DEFAULT_LINKS_UF_CSV,
    caminho_postos_csv: pathlib.Path | str = DEFAULT_POSTOS_CSV,
    caminho_rodovias_csv: pathlib.Path | str = DEFAULT_RODOVIAS_CSV,
    caminho_resumo_csv: pathlib.Path | str = DEFAULT_RESUMO_CSV,
    caminho_resumo_prov: pathlib.Path | str = DEFAULT_RESUMO_PROV,
    caminho_rede_euclid_csv: pathlib.Path | str = DEFAULT_REDE_EUCLID_CSV,
    caminho_rede_euclid_prov: pathlib.Path | str = DEFAULT_REDE_EUCLID_PROV,
    caminho_tabela_csv: pathlib.Path | str = DEFAULT_TABELA_CSV,
    caminho_png: pathlib.Path | str | None = None,
    caminho_pdf: pathlib.Path | str | None = None,
    caminho_prov: pathlib.Path | str | None = None,
    raw_dir: pathlib.Path = pts.RAW_VMDA_DIR,
    dir_states: pathlib.Path | str = DEFAULT_DIR_STATES,
    gdf_links_pronto: Any | None = None,
    postos_prontos: Sequence[dict[str, Any]] | None = None,
    rotulos_prontos: Sequence[tuple[str, float, float]] | None = None,
    estados_prontos: Any | None = None,
    idioma: str = IDIOMA_PADRAO,
    caminho_prov_pt: pathlib.Path | str | None = None,
) -> list[dict[str, str]]:
    """Executa a geração dos resumos tabulares e do mapa comparativo de erro (Decisões 1–11)."""
    _validar_idioma(idioma)
    sufixo_idioma = "" if idioma == IDIOMA_PADRAO else f"_{idioma}"
    if caminho_png is None:
        caminho_png = DEFAULT_GRAFICOS_DIR / f"mapa_erro_modelos_2024{sufixo_idioma}.png"
    if caminho_pdf is None:
        caminho_pdf = DEFAULT_GRAFICOS_DIR / f"mapa_erro_modelos_2024{sufixo_idioma}.pdf"
    if caminho_prov is None:
        caminho_prov = pathlib.Path(caminho_png).with_suffix(".prov.json")

    import geopandas as gpd

    p_links_csv = pathlib.Path(caminho_links_csv)
    p_links_uf_csv = pathlib.Path(caminho_links_uf_csv)
    p_postos_csv = pathlib.Path(caminho_postos_csv)

    if not p_links_csv.exists():
        raise FileNotFoundError(f"Arquivo de links de predição ausente: {p_links_csv}")
    if not p_links_uf_csv.exists():
        raise FileNotFoundError(f"Arquivo de UF/região dos links ausente: {p_links_uf_csv}")
    if not p_postos_csv.exists():
        raise FileNotFoundError(f"Arquivo de postos avaliados ausente: {p_postos_csv}")

    with open(p_links_csv, encoding="utf-8") as f:
        linhas_links = list(csv.DictReader(f))

    if len(linhas_links) != 2486:
        raise ValueError(f"Esperados 2.486 links de entrada, obtidos {len(linhas_links)}")

    with open(p_links_uf_csv, encoding="utf-8") as f:
        linhas_uf_regiao = list(csv.DictReader(f))

    if postos_prontos is not None:
        postos = list(postos_prontos)
    else:
        with open(p_postos_csv, encoding="utf-8") as f:
            postos = list(csv.DictReader(f))

    if len(postos) != 100:
        raise ValueError(f"Esperados 100 postos avaliados, obtidos {len(postos)}")

    if rotulos_prontos is not None:
        rotulos_br = list(rotulos_prontos)
    else:
        rotulos_br = carregar_rotulos_brs(caminho_rodovias_csv)

    # 1. Resumo tabular por BR e modelo (em modo en: compara em tmp sem escrever em resultados/)
    print("→ 1. Calculando resumo tabular de erro por corredor...")
    resumo_linhas = calcular_tabela_resumo(linhas_links, brs=BRS_CL_DNIT, modelos=MODELOS)

    p_resumo_csv = pathlib.Path(caminho_resumo_csv)
    if idioma == "en":
        comparar_csv_em_tmp(p_resumo_csv, COLUNAS_RESUMO_ERRO, resumo_linhas)
        print(f"   Conferido (modo en): {caminho_resumo_csv} ({len(resumo_linhas)} linhas)")
    else:
        _escrever_csv_dict(p_resumo_csv, COLUNAS_RESUMO_ERRO, resumo_linhas)
        p_resumo_prov = pathlib.Path(caminho_resumo_prov)
        prov_res = prov_resumo_erro(
            caminho_csv=p_resumo_csv,
            caminho_links_csv=p_links_csv,
            linhas_resumo=resumo_linhas,
        )
        with open(p_resumo_prov, "w", encoding="utf-8") as f:
            json.dump(prov_res, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"   Salvo: {caminho_resumo_csv} ({len(resumo_linhas)} linhas)")

    # 1b. Resumo tabular do painel (b): Network Kriging ÷ Kriging euclidiano (Decisões 3–4, 9)
    print("→ 1b. Calculando resumo tabular rede_exp ÷ euclid_exp (Decisão 4)...")
    rede_euclid_linhas = resumo_rede_vs_euclid(
        linhas_links,
        linhas_uf_regiao,
        brs=BRS_CL_DNIT,
        ano_base=2024,
        km_min_ranking=KM_MIN_RANKING,
    )
    n_pares_abaixo = contar_pares_br_uf_abaixo_limiar(
        linhas_links,
        linhas_uf_regiao,
        brs=BRS_CL_DNIT,
        km_min_ranking=KM_MIN_RANKING,
    )

    p_rede_euclid_csv = pathlib.Path(caminho_rede_euclid_csv)
    if idioma == "en":
        sha_rede_euclid = comparar_csv_em_tmp(p_rede_euclid_csv, COLUNAS_REDE_EUCLID, rede_euclid_linhas)
        print(f"   Conferido (modo en): {caminho_rede_euclid_csv} ({len(rede_euclid_linhas)} linhas)")
    else:
        _escrever_csv_dict(p_rede_euclid_csv, COLUNAS_REDE_EUCLID, rede_euclid_linhas)
        sha_rede_euclid = calcular_sha256(p_rede_euclid_csv)
        p_rede_euclid_prov = pathlib.Path(caminho_rede_euclid_prov)
        prov_re = prov_rede_vs_euclid(
            caminho_csv=p_rede_euclid_csv,
            caminho_links_csv=p_links_csv,
            caminho_links_uf_csv=p_links_uf_csv,
            linhas_rede_euclid=rede_euclid_linhas,
            n_pares_br_uf_abaixo_do_limiar=n_pares_abaixo,
            km_min_ranking=KM_MIN_RANKING,
        )
        with open(p_rede_euclid_prov, "w", encoding="utf-8") as f:
            json.dump(prov_re, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"   Salvo: {caminho_rede_euclid_csv} ({len(rede_euclid_linhas)} linhas)")

    # 2. Carrega ou monta o GeoDataFrame dos links com classes dos painéis (a) e (b)
    print("→ 2. Preparando camada espacial dos links...")
    razoes_map = calcular_razoes_links(linhas_links)

    if gdf_links_pronto is not None:
        gdf_links = gdf_links_pronto
    else:
        links_vgeo, _ = pts.ler_camada("2024", raw_dir=raw_dir)
        sel_links = cld.links_malha(links_vgeo, BRS_CL_DNIT)
        if len(sel_links) != 2486:
            raise ValueError(f"Esperados 2.486 links na malha, obtidos {len(sel_links)}")

        geom_list = []
        id_list = []
        cls_rede = []
        cls_rede_euclid = []

        for lk in sel_links:
            pid = str(lk["id_pnct"])
            geom_list.append(lk["geometry"])
            id_list.append(pid)
            rz_info = razoes_map.get(pid, {})
            cls_rede.append(classificar_razao(rz_info.get("razao_rede_exp")))
            v_rede = rz_info.get("rede_exp")
            v_euclid = rz_info.get("euclid_exp")
            razao_mod = (
                (v_rede / v_euclid)
                if (v_rede is not None and v_euclid is not None and v_euclid > 0)
                else None
            )
            cls_rede_euclid.append(classificar_razao_modelos(razao_mod))

        gdf_links = gpd.GeoDataFrame(
            {
                "id_pnct": id_list,
                "classe_rede_exp": cls_rede,
                "classe_rede_vs_euclid": cls_rede_euclid,
            },
            geometry=geom_list,
            crs=CRS_METRICO,
        )

    # 3. Quadro delimitador projetado EPSG:5880
    caixa = caixa_com_margem(postos, margem=MARGEM_GRAUS)
    x_min, y_min, x_max, y_max = calcular_quadro_5880(caixa)
    quadro_bounds = (x_min, y_min, x_max, y_max)

    # 4. Base de UFs
    if estados_prontos is not None:
        estados_raw = estados_prontos
    else:
        estados_raw = carregar_estados(dir_states)

    dados_plotados = montar_dados_plotados(linhas_links)

    if idioma == "en":
        prov_pt_path = (
            pathlib.Path(caminho_prov_pt)
            if caminho_prov_pt is not None
            else DEFAULT_SAIDA_PROV
        )
        if not prov_pt_path.exists():
            raise ValueError(f"Modo en: prov da versão PT ausente em {prov_pt_path}")
        prov_pt = json.loads(prov_pt_path.read_text(encoding="utf-8"))

        pt_png_path = ROOT / prov_pt["grafico"]["arquivo"]
        pt_pdf_path = ROOT / prov_pt["grafico_pdf"]["arquivo"]
        if not pt_png_path.exists() or not pt_pdf_path.exists():
            raise ValueError(f"Modo en: arquivos PT ausentes ({pt_png_path}, {pt_pdf_path})")
        sha_png_pt = calcular_sha256(pt_png_path)
        sha_pdf_pt = calcular_sha256(pt_pdf_path)
        if sha_png_pt != prov_pt["grafico"]["sha256"]:
            raise ValueError(
                f"Modo en: sha256 do PNG PT em disco ({sha_png_pt}) != prov PT ({prov_pt['grafico']['sha256']})"
            )
        if sha_pdf_pt != prov_pt["grafico_pdf"]["sha256"]:
            raise ValueError(
                f"Modo en: sha256 do PDF PT em disco ({sha_pdf_pt}) != prov PT ({prov_pt['grafico_pdf']['sha256']})"
            )

        arq_origem_esperado = {
            "caminho": caminho_relativo_ao_repo(p_links_csv),
            "sha256": calcular_sha256(p_links_csv),
        }
        if prov_pt.get("arquivo_origem") != arq_origem_esperado:
            raise ValueError(
                f"Modo en: arquivo_origem diverge do prov PT ({arq_origem_esperado} != {prov_pt.get('arquivo_origem')})"
            )
        entrada_re_esperada = {
            "caminho": caminho_relativo_ao_repo(p_rede_euclid_csv),
            "sha256": sha_rede_euclid,
        }
        if prov_pt.get("entradas", {}).get("rede_vs_euclid") != entrada_re_esperada:
            raise ValueError(
                f"Modo en: entradas.rede_vs_euclid diverge do prov PT "
                f"({entrada_re_esperada} != {prov_pt.get('entradas', {}).get('rede_vs_euclid')})"
            )
        if dados_plotados != prov_pt.get("dados_plotados"):
            raise ValueError("Modo en: dados_plotados diverge do prov PT")

        print(f"→ 3. Desenhando mapa de erro (en) em {caminho_png}...")
        desenhar_mapa_erro_modelos_2024(
            gdf_links=gdf_links,
            postos=postos,
            rotulos_br=rotulos_br,
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
            estados_raw=estados_raw,
            caminho_png=caminho_png,
            caminho_pdf=caminho_pdf,
            linhas_rede_euclid=rede_euclid_linhas,
            idioma=idioma,
        )

        p_prov = pathlib.Path(caminho_prov)
        sha_png = calcular_sha256(caminho_png)
        print(f"→ 4. Gravando proveniência da figura (en) em {p_prov}...")
        prov_fig = prov_grafico_erro(
            caminho_csv=p_links_csv,
            caminho_rede_euclid_csv=p_rede_euclid_csv,
            linhas_rede_euclid=rede_euclid_linhas,
            caminho_png=caminho_png,
            caminho_pdf=caminho_pdf,
            dados_plotados=dados_plotados,
            quadro_bounds=quadro_bounds,
            fonte_url=prov_pt["fonte_url"],
            fonte_data_acesso=prov_pt["fonte_data_acesso"],
            n_postos=len(postos),
            idioma=idioma,
            versao_pt=caminho_relativo_ao_repo(prov_pt_path),
            versao_pt_sha256={"png": sha_png_pt, "pdf": sha_pdf_pt},
            recorte=prov_pt["recorte"],
            gerado_em=_obter_timestamp_reaproveitado(p_prov, sha_png),
        )
        p_prov.parent.mkdir(parents=True, exist_ok=True)
        with open(p_prov, "w", encoding="utf-8") as f:
            json.dump(prov_fig, f, indent=2, ensure_ascii=False)
            f.write("\n")

        print(f"→ 5. Gravando leitura no prov da figura (en) em {p_prov}...")
        leitura = leitura_mapa_erro(
            caminho_tabela_csv=caminho_tabela_csv,
            caminho_rede_euclid_csv=p_rede_euclid_csv,
            root=ROOT,
        )
        gravar_leitura(prov_path=p_prov, leitura=leitura, script=SCRIPT_RELATIVO, root=ROOT)

        print("✓ Mapa de erro (en) gerado com sucesso!")
        return resumo_linhas

    # 5. Desenha o mapa e salva PNG e PDF (modo pt)
    print(f"→ 3. Desenhando mapa de erro em {caminho_png}...")
    desenhar_mapa_erro_modelos_2024(
        gdf_links=gdf_links,
        postos=postos,
        rotulos_br=rotulos_br,
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        estados_raw=estados_raw,
        caminho_png=caminho_png,
        caminho_pdf=caminho_pdf,
        linhas_rede_euclid=rede_euclid_linhas,
        idioma=idioma,
    )

    # 6. Grava proveniência da figura .prov.json (Decisão 8)
    print(f"→ 4. Gravando proveniência da figura em {caminho_prov}...")
    with open(DEFAULT_PNCT_DIR / "manifest.json", encoding="utf-8") as f:
        manifest_pnct = json.load(f)
    ent_vgeo = next(
        v for v in manifest_pnct["arquivos"]
        if v.get("arquivo_local") == "raw/pnct-vmda/vmda_modelagem_2024.zip"
    )
    fonte_url = str(ent_vgeo.get("url", ""))
    fonte_data_acesso = str(ent_vgeo.get("data_acesso", ""))

    prov_fig = prov_grafico_erro(
        caminho_csv=p_links_csv,
        caminho_rede_euclid_csv=p_rede_euclid_csv,
        linhas_rede_euclid=rede_euclid_linhas,
        caminho_png=caminho_png,
        caminho_pdf=caminho_pdf,
        dados_plotados=dados_plotados,
        quadro_bounds=quadro_bounds,
        fonte_url=fonte_url,
        fonte_data_acesso=fonte_data_acesso,
        n_postos=len(postos),
        idioma=idioma,
    )

    p_prov = pathlib.Path(caminho_prov)
    p_prov.parent.mkdir(parents=True, exist_ok=True)
    with open(p_prov, "w", encoding="utf-8") as f:
        json.dump(prov_fig, f, indent=2, ensure_ascii=False)
        f.write("\n")

    # 7. Grava chave leitura no .prov.json (Decisões 4, 9, 10)
    print(f"→ 5. Gravando leitura no prov da figura em {p_prov}...")
    leitura = leitura_mapa_erro(
        caminho_tabela_csv=caminho_tabela_csv,
        caminho_rede_euclid_csv=p_rede_euclid_csv,
        root=ROOT,
    )
    gravar_leitura(prov_path=p_prov, leitura=leitura, script=SCRIPT_RELATIVO, root=ROOT)

    print("✓ Mapa de erro e resumos gerados com sucesso!")
    return resumo_linhas


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera figura de mapa de erro dos modelos contra oficial 2024.")
    parser.add_argument("--links-csv", type=pathlib.Path, default=DEFAULT_LINKS_CSV)
    parser.add_argument("--links-uf-csv", type=pathlib.Path, default=DEFAULT_LINKS_UF_CSV)
    parser.add_argument("--postos-csv", type=pathlib.Path, default=DEFAULT_POSTOS_CSV)
    parser.add_argument("--rodovias-csv", type=pathlib.Path, default=DEFAULT_RODOVIAS_CSV)
    parser.add_argument("--resumo-csv", type=pathlib.Path, default=DEFAULT_RESUMO_CSV)
    parser.add_argument("--resumo-prov", type=pathlib.Path, default=DEFAULT_RESUMO_PROV)
    parser.add_argument("--rede-euclid-csv", type=pathlib.Path, default=DEFAULT_REDE_EUCLID_CSV)
    parser.add_argument("--rede-euclid-prov", type=pathlib.Path, default=DEFAULT_REDE_EUCLID_PROV)
    parser.add_argument("--tabela-csv", type=pathlib.Path, default=DEFAULT_TABELA_CSV)
    parser.add_argument("--png", type=pathlib.Path, default=None)
    parser.add_argument("--pdf", type=pathlib.Path, default=None)
    parser.add_argument("--prov", type=pathlib.Path, default=None)
    parser.add_argument(
        "--idioma",
        choices=IDIOMAS_VALIDOS,
        default=IDIOMA_PADRAO,
        help="Idioma dos rótulos da figura (padrão: pt; alternativa: en).",
    )
    parser.add_argument(
        "--so-leitura",
        action="store_true",
        help="Apenas grava a chave leitura no prov existente sem redesenhar (Decisão 4).",
    )
    args = parser.parse_args(argv)
    sufixo_idioma = "" if args.idioma == IDIOMA_PADRAO else f"_{args.idioma}"
    prov_dest = args.prov or (
        args.png.with_suffix(".prov.json")
        if args.png is not None
        else DEFAULT_GRAFICOS_DIR / f"mapa_erro_modelos_2024{sufixo_idioma}.prov.json"
    )

    if args.so_leitura:
        print(f"→ Gravando apenas a leitura no prov de {prov_dest}...")
        leitura = leitura_mapa_erro(
            caminho_tabela_csv=args.tabela_csv,
            caminho_rede_euclid_csv=args.rede_euclid_csv,
            root=ROOT,
        )
        gravar_leitura(prov_path=prov_dest, leitura=leitura, script=SCRIPT_RELATIVO, root=ROOT)
        print("✓ Leitura gravada com sucesso no prov!")
        return 0

    executar(
        caminho_links_csv=args.links_csv,
        caminho_links_uf_csv=args.links_uf_csv,
        caminho_postos_csv=args.postos_csv,
        caminho_rodovias_csv=args.rodovias_csv,
        caminho_resumo_csv=args.resumo_csv,
        caminho_resumo_prov=args.resumo_prov,
        caminho_rede_euclid_csv=args.rede_euclid_csv,
        caminho_rede_euclid_prov=args.rede_euclid_prov,
        caminho_tabela_csv=args.tabela_csv,
        caminho_png=args.png,
        caminho_pdf=args.pdf,
        caminho_prov=args.prov,
        idioma=args.idioma,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
