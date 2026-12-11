#!/usr/bin/env python3
"""Casamento das praças de pedágio da ANTT com o cadastro geográfico e a malha do PNCT (Passo 4 do plano).

Decisões 6 e 7 de PLAN.md:
- Casamento de nomes: chave (norm(concessionaria), norm(praca)), com norm = NFKD sem acento,
  maiúsculas, não-alfanumérico -> espaço. Ordem: CSV, depois KMZ. Sem chave, nome único
  no cadastro (so_nome); nome repetido ou ausente -> sem_cadastro.
- BR: dígitos de rodovia -> int, ignorando zeros à esquerda; Acesso... e Saída... -> sem BR (rodovia_nao_br).
- Coordenada: presente nas duas fontes, testa-se cada uma. Só uma passa: fica essa.
  Ambas passam e distam <= 1 km: CSV. Ambas passam e distam > 1 km: motivo=coord_conflito.
  Nenhuma passa: br_divergente se houver link de outra BR <= 200m; senão sem_link_200m.
- Link: links de tipo_link='Rodovia' da mesma BR em EPSG:5880. Mais próximo a <= 200m.
  link_univoco=1 se todos os candidatos a <= 200m têm vmda_total dentro de +-5% do escolhido.
- Classes exclusivas:
  - bidirecional_na_praca (2 sentidos na praça)
  - par_no_mesmo_link (exatamente 1 Crescente e 1 Decrescente da mesma concessionária no mesmo link)
  - link_compartilhado (link recebe outra configuração com >1 praça)
  - sentido_unico (resto, nunca dobrado)

Passo 5 (Decisões 7, 8 e 10): a partir dos dois CSVs de casamento, compara cada unidade
(praça, ou par no mesmo link somado numa unidade só) com o `vmda_total` oficial do link —
toda linha com `natureza=in_sample_nao_valida`, porque a ANTT entra como Count Location e a
concordância é esperada por construção — e com o posto PNCT mais próximo; e mede, sem rodar
kriging, o adensamento por corredor.

Gera:
- bases/antt-volume-pedagio/resultados/casamento_praca_2024.csv (+ .prov.json)
- bases/antt-volume-pedagio/resultados/casamento_praca_posto_2024.csv (+ .prov.json)
- bases/antt-volume-pedagio/resultados/comparacao_link_2024.csv (+ .prov.json)
- bases/antt-volume-pedagio/resultados/comparacao_resumo_2024.csv (+ .prov.json)
- bases/antt-volume-pedagio/resultados/adensamento_corredor_2024.csv (+ .prov.json)

Roda com ~/.venvs/geo/bin/python para a etapa geo (geopandas/pyogrio/shapely),
mas mantém topo stdlib e funções puras importáveis sem dependências geo.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import unicodedata
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Sequence

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# GEH e faixa vêm do benchmark (topo stdlib), conforme a Decisão 8.
from bin.kriging_benchmark_2025 import faixa_geh, geh  # noqa: E402
RESULTADOS_DIR = ROOT / "bases" / "antt-volume-pedagio" / "resultados"
RAW_DIR = ROOT / "raw" / "antt-volume-pedagio"
RAW_PNCT_DIR = ROOT / "raw" / "pnct-vmda"
PNCT_RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados"
SCRIPT_RELATIVO = "bin/antt_pedagio_casamento.py"

TOL_M: float = 200.0
CRS_TRABALHO: str = "EPSG:5880"

COLUNAS_CASAMENTO_PRACA = [
    "concessionaria",
    "praca",
    "fonte_nome",
    "rodovia",
    "br",
    "fonte_coord",
    "lat",
    "lon",
    "lat_csv",
    "lon_csv",
    "lat_kmz",
    "lon_kmz",
    "d_csv_kmz_m",
    "id_pnct",
    "codigo_snv",
    "dist_link_m",
    "n_candidatos_200m",
    "link_univoco",
    "sentidos",
    "ano_completo",
    "volume_total",
    "vmda_366",
    "vmda_dias",
    "volume_sem_moto",
    "volume_mult_zero",
    "razao_sentidos",
    "classe",
    "motivo",
]

COLUNAS_CASAMENTO_POSTO = [
    "concessionaria",
    "praca",
    "id_posto",
    "br",
    "km_praca",
    "km_posto",
    "delta_km",
    "d_m",
    "id_pnct_praca",
    "id_pnct_posto",
    "mesmo_link",
    "vizinho_mais_proximo",
    "vmda_praca",
    "vmda_posto",
]

# --- Passo 5: comparações (Decisões 7 e 8) e adensamento (Decisão 10) -------

#: Os dez corredores federais, no formato de 3 dígitos de `codigo_br`. Mesma
#: lista de `BRS_CORREDORES` em `bin/extrai_pnct_vmda.py` e de `brs_alvo` em
#: `bases/pnct-vmda/resultados/mapa_area_estudo_2024_postos.prov.json` (o teste
#: confere). Não é importada de lá porque aquele módulo importa `openpyxl` no topo.
BRS_CORREDORES: tuple[str, ...] = (
    "050", "101", "116", "135", "153", "158", "163", "364", "376", "381",
)

SENTIDOS: tuple[str, str] = ("Crescente", "Decrescente")
ABREV_SENTIDO = {"Crescente": "cresc", "Decrescente": "decre"}
NATUREZA_OFICIAL = "in_sample_nao_valida"
NATUREZA_POSTO = "descritiva_proximidade"
CLASSES_RESUMO: tuple[str, str] = ("bidirecional_na_praca", "par_no_mesmo_link")
ESTRATOS_OFICIAL: tuple[str, ...] = (
    "todos",
    "referencial",
    "nao_referencial",
    "referencial_link_univoco",
    "referencial_sem_mes_atipico",
)
JANELAS_POSTO_M: tuple[tuple[str, float], ...] = (
    ("janela_2km", 2000.0),
    ("janela_5km", 5000.0),
    ("janela_10km", 10000.0),
)
VOLUMES_RESUMO: tuple[str, str] = ("total", "sem_moto")
RAZAO_EXTENSAO_KM_MIN, RAZAO_EXTENSAO_KM_MAX = 0.9, 1.1

COLUNAS_COMPARACAO_LINK = [
    "unidade",
    "concessionaria",
    "pracas",
    "n_pracas",
    "classe",
    "sentidos",
    "ano_completo",
    "br",
    "id_pnct",
    "classifica",
    "jurisdicao",
    "link_univoco",
    "n_meses_atipicos",
    "volume_total",
    "vmda_praca",
    "vmda_praca_sem_moto",
    "vmda_praca_cresc",
    "vmda_praca_decre",
    "vmda_link",
    "vmda_link_cresc",
    "vmda_link_decre",
    "razao_total",
    "razao_total_sem_moto",
    "geh_total",
    "geh_total_sem_moto",
    "faixa_geh_total",
    "geh_cresc_direto",
    "geh_decre_direto",
    "geh_cresc_cruzado",
    "geh_decre_cruzado",
    "geh_direto",
    "geh_cruzado",
    "sentido_direto_melhor",
    "natureza",
]

COLUNAS_COMPARACAO_RESUMO = [
    "comparador",
    "classe",
    "estrato",
    "volume",
    "n",
    "n_links",
    "razao_p5",
    "razao_p50",
    "razao_p95",
    "geh_mediana",
    "pct_geh_lt5",
    "r_log",
    "n_sentido_avaliado",
    "n_sentido_direto_melhor",
    "natureza",
]

COLUNAS_ADENSAMENTO = [
    "br",
    "n_postos_principal",
    "n_pracas_elegiveis",
    "ext_km",
    "densidade_antes_100km",
    "densidade_depois_100km",
    "dist_mediana_vizinho_antes_km",
    "dist_mediana_vizinho_depois_km",
    "n_links",
    "n_links_com_praca",
    "vmda_mediano_links_com_praca",
    "vmda_mediano_demais_links",
    "ext_km_links_com_praca",
]


# ---------------------------------------------------------------------------
# Funções puras stdlib (Decisões 6 e 7)
# ---------------------------------------------------------------------------

def norm(text: str | None) -> str:
    """Normaliza texto: NFKD sem acento, maiúsculas, não-alfanumérico -> espaço, strip.

    Exemplo: 'AUTOPISTA FERNÃO DIAS' -> 'AUTOPISTA FERNAO DIAS'
             '1 Norte (Mairiporã)' -> '1 NORTE MAIRIPORA'
    """
    if text is None:
        return ""
    nfkd = unicodedata.normalize("NFKD", str(text))
    sem_acento = "".join(c for c in nfkd if not unicodedata.combining(c))
    sub = re.sub(r"[^A-Z0-9]+", " ", sem_acento.upper())
    return " ".join(sub.split())


def extrair_br(rodovia: Any) -> int | None:
    """Extrai o número da BR como inteiro conforme a Decisão 6.

    Regras:
    - Dígitos de rodovia -> int, com zeros à esquerda ignorados ('BR-40' -> 40, '092' -> 92);
    - 'Acesso...' e 'Saída...' -> sem BR (retorna None);
    - Vazio ou sem dígitos válidos -> None.
    """
    if rodovia is None:
        return None
    s = str(rodovia).strip()
    if not s:
        return None
    if re.match(r"^(?:acesso|sa[ií]da)", s, flags=re.IGNORECASE):
        return None
    m = re.search(r"\d+", s)
    if m:
        try:
            val = int(m.group(0))
            return val if val != 0 else None
        except ValueError:
            return None
    return None


def parse_kmz(caminho_ou_bytes: pathlib.Path | bytes | str | io.BufferedIOBase) -> list[dict[str, Any]]:
    """Faz o parse do KMZ de praças de pedágio via zipfile, <coordinates> e <td> da CDATA.

    Mapeia os nomes truncados gerados na conversão Shapefile/KML da ANTT:
    - concession -> concessionaria
    - praca_de_p -> praca_de_pedagio
    - tipo_pista -> tipo_de_pista
    - data_da_in -> data_da_inativacao
    - ano_do_pnv -> ano_do_pnv_snv
    - municipio -> municipal
    """
    if isinstance(caminho_ou_bytes, (str, pathlib.Path)):
        f: Any = pathlib.Path(caminho_ou_bytes).open("rb")
        close_needed = True
    elif isinstance(caminho_ou_bytes, bytes):
        f = io.BytesIO(caminho_ou_bytes)
        close_needed = False
    else:
        f = caminho_ou_bytes
        close_needed = False

    registros: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(f) as z:
            kml_names = [n for n in z.namelist() if n.lower().endswith(".kml")]
            if not kml_names:
                raise ValueError("Nenhum arquivo .kml encontrado no KMZ")
            kml_conteudo = z.read(kml_names[0]).decode("utf-8", errors="replace")

        placemarks = re.findall(r"<Placemark[^>]*>(.*?)</Placemark>", kml_conteudo, re.DOTALL)
        for p in placemarks:
            rec = dict(re.findall(r"<td>(.*?)</td>\s*<td>(.*?)</td>", p))
            coords = re.search(r"<coordinates>\s*([^<]+)\s*</coordinates>", p)
            if coords:
                partes = coords.group(1).strip().split(",")
                try:
                    rec["coord_lon"] = float(partes[0])
                    rec["coord_lat"] = float(partes[1])
                    rec["latitude"] = partes[1].strip()
                    rec["longitude"] = partes[0].strip()
                except (ValueError, IndexError):
                    pass

            # Mapeamento de campos truncados
            if "concession" in rec and "concessionaria" not in rec:
                rec["concessionaria"] = rec["concession"]
            if "praca_de_p" in rec and "praca_de_pedagio" not in rec:
                rec["praca_de_pedagio"] = rec["praca_de_p"]
            if "tipo_pista" in rec and "tipo_de_pista" not in rec:
                rec["tipo_de_pista"] = rec["tipo_pista"]
            if "data_da_in" in rec and "data_da_inativacao" not in rec:
                rec["data_da_inativacao"] = rec["data_da_in"]
            if "ano_do_pnv" in rec and "ano_do_pnv_snv" not in rec:
                rec["ano_do_pnv_snv"] = rec["ano_do_pnv"]
            if "municipio" in rec and "municipal" not in rec:
                rec["municipal"] = rec["municipio"]

            registros.append(rec)
    finally:
        if close_needed:
            f.close()

    return registros


def parse_csv_cadastro(caminho_ou_texto: pathlib.Path | str) -> list[dict[str, Any]]:
    """Lê o CSV oficial de praças de pedágio (dados-dos-praas-de-pedgio.csv)."""
    if isinstance(caminho_ou_texto, pathlib.Path) or (
        isinstance(caminho_ou_texto, str) and "\n" not in caminho_ou_texto and pathlib.Path(caminho_ou_texto).is_file()
    ):
        conteudo = pathlib.Path(caminho_ou_texto).read_text(encoding="latin-1", errors="replace")
    else:
        conteudo = str(caminho_ou_texto)

    reader = csv.DictReader(io.StringIO(conteudo), delimiter=";")
    registros: list[dict[str, Any]] = []
    for r in reader:
        rec = dict(r)
        lat_s = rec.get("latitude", "").strip().replace(",", ".")
        lon_s = rec.get("longitude", "").strip().replace(",", ".")
        try:
            rec["coord_lat"] = float(lat_s)
            rec["coord_lon"] = float(lon_s)
        except ValueError:
            pass
        registros.append(rec)
    return registros


def casar_nome(
    concessionaria: str,
    praca: str,
    csv_by_pair: dict[tuple[str, str], dict[str, Any]],
    kmz_by_pair: dict[tuple[str, str], dict[str, Any]],
    csv_by_name: dict[str, list[dict[str, Any]]],
    kmz_by_name: dict[str, list[dict[str, Any]]],
) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    """Casamento de nome da praça conforme a Decisão 6.

    Ordem:
    1. Chave (norm(concessionaria), norm(praca)):
       - Em ambos: 'csv+kmz'
       - No CSV: 'csv'
       - No KMZ: 'kmz'
    2. Sem chave, busca pelo nome norm(praca):
       - Se único no cadastro: 'so_nome'
       - Se ambíguo (múltiplas concessionárias ou múltiplas ocorrências): 'sem_cadastro'
    3. Ausente: 'sem_cadastro'.

    Retorna:
    (fonte_nome, rec_csv, rec_kmz)
    """
    c_norm = norm(concessionaria)
    p_norm = norm(praca)
    k = (c_norm, p_norm)

    in_csv = k in csv_by_pair
    in_kmz = k in kmz_by_pair

    if in_csv and in_kmz:
        return "csv+kmz", csv_by_pair[k], kmz_by_pair[k]
    if in_csv:
        return "csv", csv_by_pair[k], None
    if in_kmz:
        return "kmz", None, kmz_by_pair[k]

    c_matches = csv_by_name.get(p_norm, [])
    k_matches = kmz_by_name.get(p_norm, [])
    total_matches = len(c_matches) + len(k_matches)

    if total_matches == 0:
        return "sem_cadastro", None, None

    # Verifica ambiguidade: concessionárias distintas ou múltiplos registros no mesmo conjunto
    concessionarias = {
        norm(r.get("concessionaria") or r.get("concession"))
        for r in c_matches + k_matches
    }
    if len(concessionarias) > 1 or len(c_matches) > 1 or len(k_matches) > 1:
        return "sem_cadastro", None, None

    rec_csv = c_matches[0] if c_matches else None
    rec_kmz = k_matches[0] if k_matches else None
    return "so_nome", rec_csv, rec_kmz


def resolver_coordenada(
    pass_csv: bool,
    pass_kmz: bool,
    d_csv_kmz_m: float | None,
    other_br_csv: bool = False,
    other_br_kmz: bool = False,
    tem_csv: bool = True,
    tem_kmz: bool = True,
) -> tuple[str | None, str]:
    """Resolve a escolha de coordenada entre CSV e KMZ e o motivo de descarte (Decisão 6).

    Retorna:
    (fonte_escolhida, motivo)
    fonte_escolhida: 'csv', 'kmz' ou None
    motivo: '', 'coord_conflito', 'br_divergente', 'sem_link_200m'
    """
    if tem_csv and tem_kmz:
        if pass_csv and not pass_kmz:
            return "csv", ""
        if pass_kmz and not pass_csv:
            return "kmz", ""
        if pass_csv and pass_kmz:
            if d_csv_kmz_m is not None and d_csv_kmz_m <= 1000.0:
                return "csv", ""
            return None, "coord_conflito"
        # Nenhuma passou
        if other_br_csv or other_br_kmz:
            return None, "br_divergente"
        return None, "sem_link_200m"

    if tem_csv:
        if pass_csv:
            return "csv", ""
        if other_br_csv:
            return None, "br_divergente"
        return None, "sem_link_200m"

    if tem_kmz:
        if pass_kmz:
            return "kmz", ""
        if other_br_kmz:
            return None, "br_divergente"
        return None, "sem_link_200m"

    return None, "sem_cadastro"


def verificar_link_univoco(
    vmda_escolhido: float | None,
    vmdas_candidatos: Sequence[float | None],
) -> int:
    """Verifica se todos os links candidatos a <= 200 m têm vmda_total dentro de ±5% do escolhido."""
    if vmda_escolhido is None:
        return 0
    if len(vmdas_candidatos) <= 1:
        return 1
    v0 = float(vmda_escolhido)
    lim_inf = 0.95 * v0
    lim_sup = 1.05 * v0
    for v in vmdas_candidatos:
        if v is None:
            return 0
        if not (lim_inf <= float(v) <= lim_sup):
            return 0
    return 1


def classificar_unidades(linhas: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Determina a classe de comparabilidade bidirecional de cada praça (Decisão 7).

    Classes exclusivas:
    - bidirecional_na_praca: exatamente 1 praça com 2 sentidos no link;
    - par_no_mesmo_link: exatamente 1 Crescente e 1 Decrescente da mesma concessionária no mesmo link;
    - link_compartilhado: link recebe outra configuração com mais de 1 praça;
    - sentido_unico: praça com apenas 1 sentido (sem par no link), nunca dobrado.

    Praças sem link mantêm sua classe preliminar (bidirecional_na_praca se 2 sentidos, senão sentido_unico).
    """
    by_link: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(linhas):
        id_pnct = str(row.get("id_pnct") or "").strip()
        motivo = str(row.get("motivo") or "").strip()
        if id_pnct and not motivo:
            by_link[id_pnct].append(idx)

    classes: dict[int, str] = {}
    for id_pnct, indices in by_link.items():
        if len(indices) == 1:
            i = indices[0]
            s = str(linhas[i].get("sentidos") or "")
            if s == "Crescente;Decrescente":
                classes[i] = "bidirecional_na_praca"
            else:
                classes[i] = "sentido_unico"
        elif len(indices) == 2:
            i1, i2 = indices[0], indices[1]
            r1, r2 = linhas[i1], linhas[i2]
            c1 = norm(r1.get("concessionaria"))
            c2 = norm(r2.get("concessionaria"))
            s1 = str(r1.get("sentidos") or "")
            s2 = str(r2.get("sentidos") or "")
            if c1 == c2 and {s1, s2} == {"Crescente", "Decrescente"}:
                classes[i1] = "par_no_mesmo_link"
                classes[i2] = "par_no_mesmo_link"
            else:
                classes[i1] = "link_compartilhado"
                classes[i2] = "link_compartilhado"
        else:
            for i in indices:
                classes[i] = "link_compartilhado"

    resultado: list[dict[str, Any]] = []
    for idx, row in enumerate(linhas):
        r = dict(row)
        if idx in classes:
            r["classe"] = classes[idx]
        else:
            s = str(r.get("sentidos") or "")
            if s == "Crescente;Decrescente":
                r["classe"] = "bidirecional_na_praca"
            else:
                r["classe"] = "sentido_unico"
        resultado.append(r)

    return resultado


def calcular_taxas_degrau(linhas: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Calcula a contagem e a taxa de praças que sobrevivem a cada degrau do funil (Decisão 6).

    Degraus:
    1. nome: praça possui cadastro geográfico (fonte_nome válido)
    2. br: praça possui BR válida identificada
    3. link: casou com link da mesma BR a <= 200m (id_pnct preenchido e motivo vazio)
    4. 12meses: casou com link e possui 12 meses consolidados (ano_completo == '1')
    5. classe: casou com link, 12 meses e classe bidirecional elegível (bidirecional_na_praca ou par_no_mesmo_link)
    6. univoco: casou com link, 12 meses, classe elegível e link_univoco == '1'
    """
    total = len(linhas)
    if total == 0:
        return {}

    n_nome = sum(1 for r in linhas if r.get("fonte_nome") in {"csv", "kmz", "csv+kmz", "so_nome"})
    n_br = sum(1 for r in linhas if str(r.get("br") or "").strip() != "")
    n_link = sum(
        1
        for r in linhas
        if str(r.get("id_pnct") or "").strip() != "" and str(r.get("motivo") or "").strip() == ""
    )
    n_12m = sum(
        1
        for r in linhas
        if str(r.get("id_pnct") or "").strip() != ""
        and str(r.get("motivo") or "").strip() == ""
        and str(r.get("ano_completo") or "").strip() == "1"
    )
    n_classe = sum(
        1
        for r in linhas
        if str(r.get("id_pnct") or "").strip() != ""
        and str(r.get("motivo") or "").strip() == ""
        and str(r.get("ano_completo") or "").strip() == "1"
        and r.get("classe") in {"bidirecional_na_praca", "par_no_mesmo_link"}
    )
    n_univoco = sum(
        1
        for r in linhas
        if str(r.get("id_pnct") or "").strip() != ""
        and str(r.get("motivo") or "").strip() == ""
        and str(r.get("ano_completo") or "").strip() == "1"
        and r.get("classe") in {"bidirecional_na_praca", "par_no_mesmo_link"}
        and str(r.get("link_univoco") or "").strip() == "1"
    )

    return {
        "degrau_nome": {"contagem": n_nome, "total": total, "taxa": round(n_nome / total, 6)},
        "degrau_br": {"contagem": n_br, "total": total, "taxa": round(n_br / total, 6)},
        "degrau_link": {"contagem": n_link, "total": total, "taxa": round(n_link / total, 6)},
        "degrau_12meses": {"contagem": n_12m, "total": total, "taxa": round(n_12m / total, 6)},
        "degrau_classe": {"contagem": n_classe, "total": total, "taxa": round(n_classe / total, 6)},
        "degrau_univoco": {"contagem": n_univoco, "total": total, "taxa": round(n_univoco / total, 6)},
    }


# ---------------------------------------------------------------------------
# Funções puras stdlib do Passo 5 (Decisões 7, 8 e 10)
# ---------------------------------------------------------------------------

def _num(v: Any) -> float | None:
    """Converte célula de CSV em float; vazio, None ou NaN viram None."""
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return None if math.isnan(x) else x


def _fmt(v: float | Decimal | None, casas: int) -> str:
    """Formata número com casas fixas; None vira célula vazia."""
    return "" if v is None else f"{v:.{casas}f}"


def percentil(vals: Sequence[float], p: float) -> float:
    """Percentil por interpolação linear, igual ao default de numpy.percentile (p em [0, 1])."""
    if not vals:
        raise ValueError("vals não pode ser vazio")
    vs = sorted(float(v) for v in vals)
    h = (len(vs) - 1) * p
    i, j = int(math.floor(h)), int(math.ceil(h))
    return vs[i] + (h - i) * (vs[j] - vs[i])


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Correlação de Pearson; None com n < 2 ou variância nula."""
    n = len(x)
    if n < 2 or n != len(y):
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    return sxy / math.sqrt(sxx * syy)


def montar_unidades(
    casamento_rows: Sequence[dict[str, Any]],
    sentido_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Monta as unidades de comparação a partir das praças casadas (Decisão 7).

    - Cada praça casada (id_pnct preenchido, motivo vazio) é uma unidade, exceto
      `par_no_mesmo_link`: as duas praças do par (mesma concessionária, mesmo
      id_pnct) viram UMA unidade, com volumes somados por sentido.
    - VMDa por sentido vem de `vmda_2024_praca_sentido` (`vmda_dias`, `vmda_sem_moto_dias`).
    - `vmda_praca` (total bidirecional) só existe com os dois sentidos presentes:
      sentido único nunca é dobrado nem vira total.
    """
    por_praca: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in sentido_rows:
        s = r["sentido"]
        if s not in SENTIDOS:
            raise ValueError(f"Sentido inesperado em vmda_2024_praca_sentido: {s!r}")
        por_praca[(r["concessionaria"], r["praca"])][s] = r

    grupos: list[list[dict[str, Any]]] = []
    pares: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in casamento_rows:
        if not str(r.get("id_pnct") or "").strip() or str(r.get("motivo") or "").strip():
            continue
        if r["classe"] == "par_no_mesmo_link":
            pares[(norm(r["concessionaria"]), str(r["id_pnct"]))].append(r)
        else:
            grupos.append([r])
    for chave, g in pares.items():
        if len(g) != 2 or {x["sentidos"] for x in g} != set(SENTIDOS):
            raise ValueError(f"Par malformado em {chave}: {[(x['praca'], x['sentidos']) for x in g]}")
        grupos.append(sorted(g, key=lambda x: SENTIDOS.index(x["sentidos"])))

    unidades: list[dict[str, Any]] = []
    for g in grupos:
        vmda: dict[str, Decimal] = {}
        vmda_sm: dict[str, Decimal] = {}
        volume = Decimal(0)
        n_atip = 0
        for r in g:
            linhas_s = por_praca.get((r["concessionaria"], r["praca"]))
            if not linhas_s:
                raise ValueError(f"Praça sem linha em vmda_2024_praca_sentido: {r['concessionaria']} / {r['praca']}")
            for s, rs in linhas_s.items():
                vmda[s] = vmda.get(s, Decimal(0)) + Decimal(rs["vmda_dias"])
                vmda_sm[s] = vmda_sm.get(s, Decimal(0)) + Decimal(rs["vmda_sem_moto_dias"])
                volume += Decimal(rs["volume_total"])
                n_atip += int(rs.get("n_meses_atipicos") or 0)
        bidirecional = all(s in vmda for s in SENTIDOS)
        lats = [_num(r.get("lat")) for r in g]
        lons = [_num(r.get("lon")) for r in g]
        pracas = " + ".join(r["praca"] for r in g)
        unidades.append({
            "unidade": f"{g[0]['concessionaria']} | {pracas}",
            "concessionaria": g[0]["concessionaria"],
            "pracas": pracas,
            "pracas_lista": [r["praca"] for r in g],
            "n_pracas": len(g),
            "classe": g[0]["classe"],
            "sentidos": ";".join(s for s in SENTIDOS if s in vmda),
            "ano_completo": "1" if all(str(r.get("ano_completo")) == "1" for r in g) else "0",
            "br": g[0]["br"],
            "id_pnct": str(g[0]["id_pnct"]),
            "link_univoco": "1" if all(str(r.get("link_univoco")) == "1" for r in g) else "0",
            "n_meses_atipicos": n_atip,
            "volume_total": volume,
            "vmda_praca": (vmda["Crescente"] + vmda["Decrescente"]) if bidirecional else None,
            "vmda_praca_sem_moto": (vmda_sm["Crescente"] + vmda_sm["Decrescente"]) if bidirecional else None,
            "vmda_sentido": {s: vmda.get(s) for s in SENTIDOS},
            "lat": sum(lats) / len(lats) if all(v is not None for v in lats) else None,
            "lon": sum(lons) / len(lons) if all(v is not None for v in lons) else None,
        })
    unidades.sort(key=lambda u: (u["concessionaria"], u["pracas"]))
    return unidades


def geh_por_sentido(
    praca: dict[str, float | None],
    link: dict[str, float | None],
) -> dict[str, Any]:
    """GEH por sentido na ordem direta e na cruzada (Decisão 7).

    Para cada sentido s presente na praça: direto = GEH(link[s], praca[s]);
    cruzado = GEH(link[outro], praca[s]). `geh_direto`/`geh_cruzado` = média
    sobre os sentidos presentes; `sentido_direto_melhor` = 1 se direto < cruzado,
    0 se direto > cruzado, None em empate ou se algum GEH for indefinido.
    Isso testa se os rótulos Crescente/Decrescente são comuns, em vez de supor.
    """
    out: dict[str, Any] = {}
    for s in SENTIDOS:
        out[f"geh_{ABREV_SENTIDO[s]}_direto"] = None
        out[f"geh_{ABREV_SENTIDO[s]}_cruzado"] = None
    out.update({"geh_direto": None, "geh_cruzado": None, "sentido_direto_melhor": None})

    presentes = [s for s in SENTIDOS if praca.get(s) is not None]
    diretos: list[float | None] = []
    cruzados: list[float | None] = []
    for s in presentes:
        outro = SENTIDOS[1 - SENTIDOS.index(s)]
        gd = geh(link.get(s), praca[s])
        gc = geh(link.get(outro), praca[s])
        out[f"geh_{ABREV_SENTIDO[s]}_direto"] = gd
        out[f"geh_{ABREV_SENTIDO[s]}_cruzado"] = gc
        diretos.append(gd)
        cruzados.append(gc)
    if presentes and all(v is not None for v in diretos + cruzados):
        d = sum(diretos) / len(diretos)  # type: ignore[arg-type]
        c = sum(cruzados) / len(cruzados)  # type: ignore[arg-type]
        out["geh_direto"] = d
        out["geh_cruzado"] = c
        out["sentido_direto_melhor"] = 1 if d < c else (0 if d > c else None)
    return out


def comparar_unidade_link(unidade: dict[str, Any], link: dict[str, Any]) -> dict[str, str]:
    """Linha de `comparacao_link_2024`: unidade × link oficial, totais e por sentido.

    Totais (razão praça/oficial e GEH) só para unidade com os dois sentidos;
    sentido único entra só na comparação por sentido. Toda linha leva
    `natureza=in_sample_nao_valida`.
    """
    v_link = _num(link.get("vmda_total"))
    v_link_s = {s: _num(link.get(f"vmda_{ABREV_SENTIDO[s]}")) for s in SENTIDOS}
    v_p = None if unidade["vmda_praca"] is None else float(unidade["vmda_praca"])
    v_p_sm = None if unidade["vmda_praca_sem_moto"] is None else float(unidade["vmda_praca_sem_moto"])

    def _razao(p: float | None, r: float | None) -> float | None:
        return p / r if (p is not None and r is not None and r > 0) else None

    g_tot = geh(v_link, v_p) if v_p is not None else None
    g_tot_sm = geh(v_link, v_p_sm) if v_p_sm is not None else None
    praca_s = {s: (None if v is None else float(v)) for s, v in unidade["vmda_sentido"].items()}
    gs = geh_por_sentido(praca_s, v_link_s)

    return {
        "unidade": unidade["unidade"],
        "concessionaria": unidade["concessionaria"],
        "pracas": unidade["pracas"],
        "n_pracas": str(unidade["n_pracas"]),
        "classe": unidade["classe"],
        "sentidos": unidade["sentidos"],
        "ano_completo": unidade["ano_completo"],
        "br": str(unidade["br"]),
        "id_pnct": unidade["id_pnct"],
        "classifica": str(link.get("classifica") or ""),
        "jurisdicao": str(link.get("jurisdicao") or ""),
        "link_univoco": unidade["link_univoco"],
        "n_meses_atipicos": str(unidade["n_meses_atipicos"]),
        "volume_total": _fmt(unidade["volume_total"], 2),
        "vmda_praca": _fmt(unidade["vmda_praca"], 2),
        "vmda_praca_sem_moto": _fmt(unidade["vmda_praca_sem_moto"], 2),
        "vmda_praca_cresc": _fmt(unidade["vmda_sentido"].get("Crescente"), 2),
        "vmda_praca_decre": _fmt(unidade["vmda_sentido"].get("Decrescente"), 2),
        "vmda_link": _fmt(v_link, 2),
        "vmda_link_cresc": _fmt(v_link_s["Crescente"], 2),
        "vmda_link_decre": _fmt(v_link_s["Decrescente"], 2),
        "razao_total": _fmt(_razao(v_p, v_link), 4),
        "razao_total_sem_moto": _fmt(_razao(v_p_sm, v_link), 4),
        "geh_total": _fmt(g_tot, 4),
        "geh_total_sem_moto": _fmt(g_tot_sm, 4),
        "faixa_geh_total": faixa_geh(g_tot) or "",
        "geh_cresc_direto": _fmt(gs["geh_cresc_direto"], 4),
        "geh_decre_direto": _fmt(gs["geh_decre_direto"], 4),
        "geh_cresc_cruzado": _fmt(gs["geh_cresc_cruzado"], 4),
        "geh_decre_cruzado": _fmt(gs["geh_decre_cruzado"], 4),
        "geh_direto": _fmt(gs["geh_direto"], 4),
        "geh_cruzado": _fmt(gs["geh_cruzado"], 4),
        "sentido_direto_melhor": "" if gs["sentido_direto_melhor"] is None else str(gs["sentido_direto_melhor"]),
        "natureza": NATUREZA_OFICIAL,
    }


def metricas_resumo(itens: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Métricas de uma célula do resumo (Decisão 8).

    Cada item: `praca`, `ref` (float|None), `id_ref` (link ou posto) e,
    opcionalmente, `direto_melhor` ('', '0', '1'). Entram só pares com os
    dois valores > 0. `n=0` devolve a linha com todas as métricas vazias.
    """
    validos = [
        it for it in itens
        if it["praca"] is not None and it["ref"] is not None and it["praca"] > 0 and it["ref"] > 0
    ]
    n = len(validos)
    vazio = {
        "n": str(n), "n_links": "0", "razao_p5": "", "razao_p50": "", "razao_p95": "",
        "geh_mediana": "", "pct_geh_lt5": "", "r_log": "",
        "n_sentido_avaliado": "", "n_sentido_direto_melhor": "",
    }
    if n == 0:
        return vazio
    razoes = [it["praca"] / it["ref"] for it in validos]
    gehs = [geh(it["ref"], it["praca"]) for it in validos]
    r_log = pearson([math.log(it["praca"]) for it in validos], [math.log(it["ref"]) for it in validos])
    out = dict(vazio)
    out.update({
        "n_links": str(len({it["id_ref"] for it in validos})),
        "razao_p5": _fmt(percentil(razoes, 0.05), 4),
        "razao_p50": _fmt(percentil(razoes, 0.50), 4),
        "razao_p95": _fmt(percentil(razoes, 0.95), 4),
        "geh_mediana": _fmt(percentil(gehs, 0.50), 4),  # type: ignore[arg-type]
        "pct_geh_lt5": _fmt(100.0 * sum(1 for g in gehs if g < 5.0) / n, 2),  # type: ignore[operator]
        "r_log": _fmt(r_log, 4),
    })
    if any("direto_melhor" in it for it in validos):
        avaliados = [it for it in validos if it.get("direto_melhor") in {"0", "1"}]
        out["n_sentido_avaliado"] = str(len(avaliados))
        out["n_sentido_direto_melhor"] = str(sum(1 for it in avaliados if it["direto_melhor"] == "1"))
    return out


def _estrato_oficial(linha: dict[str, Any], estrato: str) -> bool:
    ref = linha.get("classifica") == "Referencial"
    if estrato == "todos":
        return True
    if estrato == "referencial":
        return ref
    if estrato == "nao_referencial":
        return not ref
    if estrato == "referencial_link_univoco":
        return ref and str(linha.get("link_univoco")) == "1"
    if estrato == "referencial_sem_mes_atipico":
        return ref and int(linha.get("n_meses_atipicos") or 0) == 0
    raise ValueError(f"Estrato desconhecido: {estrato}")


def gerar_resumo(
    linhas_link: Sequence[dict[str, Any]],
    posto_por_unidade: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    """Monta `comparacao_resumo_2024` em formato longo (Decisão 8).

    Só as classes `bidirecional_na_praca` e `par_no_mesmo_link`, só `ano_completo=1`.
    `link_compartilhado` e `sentido_unico` ficam fora (estão só na tabela por link).
    Oficial: 5 estratos; posto: vizinho mais próximo da unidade em 3 janelas, sem
    escolher janela. Toda combinação tem linha, mesmo com n=0.
    """
    linhas: list[dict[str, str]] = []
    for classe in CLASSES_RESUMO:
        base = [l for l in linhas_link if l["classe"] == classe and str(l["ano_completo"]) == "1"]
        for estrato in ESTRATOS_OFICIAL:
            sel = [l for l in base if _estrato_oficial(l, estrato)]
            for volume in VOLUMES_RESUMO:
                col = "vmda_praca" if volume == "total" else "vmda_praca_sem_moto"
                itens = [
                    {"praca": _num(l[col]), "ref": _num(l["vmda_link"]), "id_ref": l["id_pnct"],
                     "direto_melhor": str(l.get("sentido_direto_melhor") or "")}
                    for l in sel
                ]
                linhas.append({"comparador": "oficial", "classe": classe, "estrato": estrato,
                               "volume": volume, **metricas_resumo(itens), "natureza": NATUREZA_OFICIAL})
        for estrato, lim in JANELAS_POSTO_M:
            sel = [
                l for l in base
                if l["unidade"] in posto_por_unidade and float(posto_por_unidade[l["unidade"]]["d_m"]) <= lim
            ]
            for volume in VOLUMES_RESUMO:
                col = "vmda_praca" if volume == "total" else "vmda_praca_sem_moto"
                itens = [
                    {"praca": _num(l[col]), "ref": _num(posto_por_unidade[l["unidade"]]["vmda_posto"]),
                     "id_ref": posto_por_unidade[l["unidade"]]["id_posto"]}
                    for l in sel
                ]
                linhas.append({"comparador": "posto", "classe": classe, "estrato": estrato,
                               "volume": volume, **metricas_resumo(itens), "natureza": NATUREZA_POSTO})
    return linhas


def posto_mais_proximo_por_unidade(
    unidades: Sequence[dict[str, Any]],
    posto_rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Para cada unidade, o posto mais próximo entre os pares praça × posto ≤ 10 km de suas praças.

    Proximidade não é identidade: pode haver acesso ou entroncamento entre os dois.
    """
    por_praca: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in posto_rows:
        por_praca[(r["concessionaria"], r["praca"])].append(r)
    out: dict[str, dict[str, Any]] = {}
    for u in unidades:
        cands = [r for p in u["pracas_lista"] for r in por_praca.get((u["concessionaria"], p), [])]
        if cands:
            out[u["unidade"]] = min(cands, key=lambda r: (float(r["d_m"]), r["id_posto"]))
    return out


def dist_mediana_vizinho(pontos: Sequence[tuple[float, float]]) -> float | None:
    """Mediana da distância euclidiana de cada ponto ao vizinho mais próximo; None com < 2 pontos."""
    if len(pontos) < 2:
        return None
    dmin = []
    for i, (xi, yi) in enumerate(pontos):
        dmin.append(min(math.hypot(xi - xj, yi - yj) for j, (xj, yj) in enumerate(pontos) if j != i))
    return percentil(dmin, 0.5)


def linha_adensamento(
    br: str,
    pts_postos: Sequence[tuple[float, float]],
    pts_unidades: Sequence[tuple[float, float]],
    links: Sequence[dict[str, Any]],
    ids_links_com_praca: set[str],
) -> dict[str, str]:
    """Linha de `adensamento_corredor_2024` para uma BR (Decisão 10). Nenhum kriging roda.

    `links`: links da BR já filtrados (Federal, Rodovia, vmda_total > 0), cada um com
    `id_pnct`, `extensao` (km) e `vmda_total`. Coordenadas em metros (EPSG:5880).
    """
    ext = sum(float(l["extensao"]) for l in links)
    n_p, n_u = len(pts_postos), len(pts_unidades)
    com = [l for l in links if str(l["id_pnct"]) in ids_links_com_praca]
    demais = [l for l in links if str(l["id_pnct"]) not in ids_links_com_praca]
    d_antes = dist_mediana_vizinho(pts_postos)
    d_depois = dist_mediana_vizinho(list(pts_postos) + list(pts_unidades))
    return {
        "br": br,
        "n_postos_principal": str(n_p),
        "n_pracas_elegiveis": str(n_u),
        "ext_km": _fmt(ext, 3),
        "densidade_antes_100km": _fmt(100.0 * n_p / ext if ext > 0 else None, 4),
        "densidade_depois_100km": _fmt(100.0 * (n_p + n_u) / ext if ext > 0 else None, 4),
        "dist_mediana_vizinho_antes_km": _fmt(None if d_antes is None else d_antes / 1000.0, 3),
        "dist_mediana_vizinho_depois_km": _fmt(None if d_depois is None else d_depois / 1000.0, 3),
        "n_links": str(len(links)),
        "n_links_com_praca": str(len(com)),
        "vmda_mediano_links_com_praca": _fmt(percentil([float(l["vmda_total"]) for l in com], 0.5) if com else None, 2),
        "vmda_mediano_demais_links": _fmt(percentil([float(l["vmda_total"]) for l in demais], 0.5) if demais else None, 2),
        "ext_km_links_com_praca": _fmt(sum(float(l["extensao"]) for l in com), 3),
    }


# ---------------------------------------------------------------------------
# Funções de proveniência e persistência atômica
# ---------------------------------------------------------------------------

def calcular_sha256(caminho: pathlib.Path) -> str:
    """Calcula o hash SHA-256 de um arquivo."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def obter_git_commit(diretorio: pathlib.Path = ROOT) -> str:
    """Obtém o hash do commit HEAD atual ou string vazia se indisponível."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=diretorio,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return ""


def prov_vizinho(caminho_csv: pathlib.Path) -> pathlib.Path:
    """Devolve o caminho do .prov.json vizinho a um CSV."""
    return caminho_csv.with_suffix(".prov.json")


def _timestamp_reaproveitado(prov_path: pathlib.Path, sha: str) -> str:
    """Preserva gerado_em se o arquivo correspondente não tiver mudado de hash."""
    if prov_path.exists():
        try:
            prev = json.loads(prov_path.read_text(encoding="utf-8"))
            if (
                prev.get("sha256") == sha or prev.get("csv_sha256") == sha
            ) and prev.get("gerado_em"):
                return str(prev["gerado_em"])
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def gravar_atomico(caminho_final: pathlib.Path, conteudo: str) -> None:
    """Grava conteúdo em arquivo de forma atômica no mesmo diretório (tmp + os.replace)."""
    caminho_final.parent.mkdir(parents=True, exist_ok=True)
    caminho_tmp = caminho_final.with_name(f"{caminho_final.name}.tmp")
    caminho_tmp.write_text(conteudo, encoding="utf-8")
    os.replace(caminho_tmp, caminho_final)


def salvar_csv_e_prov(
    caminho_csv: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[dict[str, Any]],
    entradas: dict[str, dict[str, Any]],
    constantes: dict[str, Any],
    commit: str,
    script: str = SCRIPT_RELATIVO,
    extra_prov: dict[str, Any] | None = None,
) -> None:
    """Grava CSV e .prov.json vizinho de forma determinística e atômica."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(colunas), lineterminator="\n")
    writer.writeheader()
    for row in linhas:
        writer.writerow({k: row.get(k, "") for k in colunas})
    conteudo_csv = buf.getvalue()

    sha_csv = hashlib.sha256(conteudo_csv.encode("utf-8")).hexdigest()
    caminho_prov = prov_vizinho(caminho_csv)
    gerado_em = _timestamp_reaproveitado(caminho_prov, sha_csv)

    prov_dict: dict[str, Any] = {
        "script": script,
        "gerado_em": gerado_em,
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas),
    }
    if extra_prov:
        prov_dict.update(extra_prov)

    conteudo_prov = json.dumps(prov_dict, indent=2, ensure_ascii=False) + "\n"

    gravar_atomico(caminho_csv, conteudo_csv)
    gravar_atomico(caminho_prov, conteudo_prov)


# ---------------------------------------------------------------------------
# Etapa geo lazy (Decisões 6, 7 e 8)
# ---------------------------------------------------------------------------

def executar_casamento_geo(
    caminho_vmda_praca_csv: pathlib.Path = RESULTADOS_DIR / "vmda_2024_praca.csv",
    caminho_cadastro_csv: pathlib.Path = RAW_DIR / "dados-dos-praas-de-pedgio.csv",
    caminho_cadastro_kmz: pathlib.Path = RAW_DIR / "praca-de-pedagio.kmz",
    caminho_vgeo_zip: pathlib.Path = RAW_PNCT_DIR / "vmda_modelagem_2024.zip",
    caminho_postos_casamento: pathlib.Path = PNCT_RESULTADOS_DIR / "pnct_postos_casamento.csv",
    caminho_postos_medido: pathlib.Path = PNCT_RESULTADOS_DIR / "kriging_benchmark_justo_medido.csv",
    resultados_dir: pathlib.Path = RESULTADOS_DIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Executa o casamento espacial das 174 praças de 2024 com os links da rede e com os postos PNCT."""
    # Imports lazy das bibliotecas geo do venv
    import geopandas as gpd
    import pyogrio
    from shapely.geometry import Point

    # 1. Leitura das 174 praças de 2024
    with open(caminho_vmda_praca_csv, "r", encoding="utf-8") as f:
        pracas_2024 = list(csv.DictReader(f))

    if len(pracas_2024) != 174:
        raise ValueError(f"Esperadas 174 praças em vmda_2024_praca.csv, encontradas {len(pracas_2024)}")

    # 2. Leitura dos dois cadastros
    csv_rows = parse_csv_cadastro(caminho_cadastro_csv)
    kmz_rows = parse_kmz(caminho_cadastro_kmz)

    csv_by_pair = {(norm(r.get("concessionaria")), norm(r.get("praca_de_pedagio"))): r for r in csv_rows}
    csv_by_name = defaultdict(list)
    for r in csv_rows:
        csv_by_name[norm(r.get("praca_de_pedagio"))].append(r)

    kmz_by_pair = {(norm(r.get("concession")), norm(r.get("praca_de_p"))): r for r in kmz_rows}
    kmz_by_name = defaultdict(list)
    for r in kmz_rows:
        kmz_by_name[norm(r.get("praca_de_p"))].append(r)

    # 3. Leitura dos links de Rodovia da modelagem 2024
    z2024 = caminho_vgeo_zip.resolve()
    uri2024 = f"/vsizip/{z2024}/(Camada VGeo) VMDa - Modelagem 2024/(Camada VGeo) VMDa - Modelagem 2024.shp"
    gdf_links = pyogrio.read_dataframe(uri2024, where="tipo_link='Rodovia'")
    gdf_links = gdf_links.to_crs(epsg=5880)

    def _parse_br_link(val: Any) -> int | None:
        if val is None:
            return None
        try:
            n = int(str(val).strip())
            return n if n != 0 else None
        except ValueError:
            return None

    gdf_links["br_int"] = gdf_links["codigo_br"].apply(_parse_br_link)
    sindex = gdf_links.sindex

    def testar_ponto_link(
        pt_5880: Any,
        br_alvo: int,
    ) -> tuple[bool, Any, float | None, Any, bool]:
        """Testa se o ponto encontra link da mesma BR a <= 200m.

        Retorna:
        (passou, link_escolhido, dist_min, candidatos_mesma_br, tem_outra_br_200m)
        """
        buf = pt_5880.buffer(TOL_M)
        possiveis_idx = list(sindex.intersection(buf.bounds))
        if not possiveis_idx:
            return False, None, None, None, False

        matches = gdf_links.iloc[possiveis_idx].copy()
        matches["dist"] = matches.geometry.distance(pt_5880)
        dentro_200 = matches[matches["dist"] <= TOL_M].sort_values(["dist", "id_pnct"])

        if len(dentro_200) == 0:
            return False, None, None, None, False

        cands_br = dentro_200[dentro_200["br_int"] == br_alvo]
        if len(cands_br) > 0:
            escolhido = cands_br.iloc[0]
            return True, escolhido, float(escolhido["dist"]), cands_br, False

        # Não tem candidato da mesma BR, mas tem de outra rodovia a <= 200m
        return False, None, float(dentro_200.iloc[0]["dist"]), None, True

    # 4. Processamento das 174 praças
    linhas_praca_preliminares: list[dict[str, Any]] = []
    pracas_georreferenciadas: dict[tuple[str, str], dict[str, Any]] = {}

    for p in pracas_2024:
        c_nome = p["concessionaria"]
        p_nome = p["praca"]
        k = (norm(c_nome), norm(p_nome))

        fonte_nome, rec_csv, rec_kmz = casar_nome(
            c_nome, p_nome, csv_by_pair, kmz_by_pair, csv_by_name, kmz_by_name
        )

        registro_base: dict[str, Any] = {
            "concessionaria": c_nome,
            "praca": p_nome,
            "fonte_nome": fonte_nome if fonte_nome != "sem_cadastro" else "",
            "rodovia": "",
            "br": "",
            "fonte_coord": "",
            "lat": "",
            "lon": "",
            "lat_csv": "",
            "lon_csv": "",
            "lat_kmz": "",
            "lon_kmz": "",
            "d_csv_kmz_m": "",
            "id_pnct": "",
            "codigo_snv": "",
            "dist_link_m": "",
            "n_candidatos_200m": "0",
            "link_univoco": "",
            "sentidos": p.get("sentidos", ""),
            "ano_completo": p.get("ano_completo", "0"),
            "volume_total": p.get("volume_total", ""),
            "vmda_366": p.get("vmda_366", ""),
            "vmda_dias": p.get("vmda_dias", ""),
            "volume_sem_moto": p.get("volume_sem_moto", ""),
            "volume_mult_zero": p.get("volume_mult_zero", ""),
            "razao_sentidos": p.get("razao_sentidos", ""),
            "classe": "",
            "motivo": "",
        }

        if fonte_nome == "sem_cadastro":
            registro_base["motivo"] = "sem_cadastro"
            linhas_praca_preliminares.append(registro_base)
            continue

        # Extrai rodovia e BR
        rodovia_str = rec_csv["rodovia"] if rec_csv else rec_kmz["rodovia"]
        registro_base["rodovia"] = rodovia_str
        br_num = extrair_br(rodovia_str)

        # Preenche coordenadas disponíveis
        pt_csv_5880 = None
        pt_kmz_5880 = None
        d_csv_kmz_m: float | None = None

        if rec_csv and "coord_lat" in rec_csv and "coord_lon" in rec_csv:
            lat_c = rec_csv["coord_lat"]
            lon_c = rec_csv["coord_lon"]
            registro_base["lat_csv"] = f"{lat_c:.6f}"
            registro_base["lon_csv"] = f"{lon_c:.6f}"
            pt_csv_5880 = gpd.GeoSeries([Point(lon_c, lat_c)], crs="EPSG:4326").to_crs(epsg=5880).iloc[0]

        if rec_kmz and "coord_lat" in rec_kmz and "coord_lon" in rec_kmz:
            lat_k = rec_kmz["coord_lat"]
            lon_k = rec_kmz["coord_lon"]
            registro_base["lat_kmz"] = f"{lat_k:.6f}"
            registro_base["lon_kmz"] = f"{lon_k:.6f}"
            pt_kmz_5880 = gpd.GeoSeries([Point(lon_k, lat_k)], crs="EPSG:4326").to_crs(epsg=5880).iloc[0]

        if pt_csv_5880 is not None and pt_kmz_5880 is not None:
            d_csv_kmz_m = float(pt_csv_5880.distance(pt_kmz_5880))
            registro_base["d_csv_kmz_m"] = f"{d_csv_kmz_m:.2f}"

        if br_num is None:
            registro_base["motivo"] = "rodovia_nao_br"
            linhas_praca_preliminares.append(registro_base)
            continue

        registro_base["br"] = str(br_num)

        # Testa links para coordenadas presentes
        pass_c, link_c, dist_c, cands_c, other_c = (
            testar_ponto_link(pt_csv_5880, br_num)
            if pt_csv_5880 is not None
            else (False, None, None, None, False)
        )
        pass_k, link_k, dist_k, cands_k, other_k = (
            testar_ponto_link(pt_kmz_5880, br_num)
            if pt_kmz_5880 is not None
            else (False, None, None, None, False)
        )

        fonte_escolhida, motivo_coord = resolver_coordenada(
            pass_csv=pass_c,
            pass_kmz=pass_k,
            d_csv_kmz_m=d_csv_kmz_m,
            other_br_csv=other_c,
            other_br_kmz=other_k,
            tem_csv=pt_csv_5880 is not None,
            tem_kmz=pt_kmz_5880 is not None,
        )

        if motivo_coord:
            registro_base["motivo"] = motivo_coord
            linhas_praca_preliminares.append(registro_base)
            continue

        # Sucesso: atribui link e coordenadas escolhidas
        registro_base["fonte_coord"] = fonte_escolhida
        if fonte_escolhida == "csv":
            link_escolhido = link_c
            dist_escolhida = dist_c
            cands_escolhidos = cands_c
            lat_esc = rec_csv["coord_lat"]
            lon_esc = rec_csv["coord_lon"]
            pt_esc_5880 = pt_csv_5880
            km_praca_val = rec_csv.get("km_m")
        else:
            link_escolhido = link_k
            dist_escolhida = dist_k
            cands_escolhidos = cands_k
            lat_esc = rec_kmz["coord_lat"]
            lon_esc = rec_kmz["coord_lon"]
            pt_esc_5880 = pt_kmz_5880
            km_praca_val = rec_kmz.get("km_m")

        registro_base["lat"] = f"{lat_esc:.6f}"
        registro_base["lon"] = f"{lon_esc:.6f}"
        registro_base["id_pnct"] = str(link_escolhido["id_pnct"])
        registro_base["codigo_snv"] = str(link_escolhido["codigo_snv"] or "")
        registro_base["dist_link_m"] = f"{dist_escolhida:.2f}"
        registro_base["n_candidatos_200m"] = str(len(cands_escolhidos))

        # Teste de link unívoco
        vmdas_c = [c.get("vmda_total") for _, c in cands_escolhidos.iterrows()]
        registro_base["link_univoco"] = str(
            verificar_link_univoco(link_escolhido["vmda_total"], vmdas_c)
        )

        linhas_praca_preliminares.append(registro_base)

        # Guarda dados para casamento com postos
        pracas_georreferenciadas[k] = {
            "concessionaria": c_nome,
            "praca": p_nome,
            "br": br_num,
            "pt_5880": pt_esc_5880,
            "km_praca": km_praca_val,
            "id_pnct": str(link_escolhido["id_pnct"]),
            "vmda_dias": p.get("vmda_dias", ""),
        }

    # 5. Classificação final de unidades (Decisão 7)
    linhas_praca_finais = classificar_unidades(linhas_praca_preliminares)

    # 6. Casamento praça × posto (Decisão 8)
    # Postos com ficha no kriging de 2024
    with open(caminho_postos_medido, "r", encoding="utf-8") as f:
        med_postos = {
            r["id_posto"]: r
            for r in csv.DictReader(f)
            if r.get("ano_base") == "2024" and str(r.get("vmda_ficha") or "").strip() != ""
        }

    with open(caminho_postos_casamento, "r", encoding="utf-8") as f:
        cas_postos_all = {
            r["id_posto"]: r
            for r in csv.DictReader(f)
            if r.get("ano_camada") == "2024" and r["id_posto"] in med_postos
        }

    postos_ficha_lista: list[dict[str, Any]] = []
    for pid, r in cas_postos_all.items():
        if r.get("br"):
            try:
                br_i = int(r["br"])
                lon_p = float(r["lon"])
                lat_p = float(r["lat"])
                pt_p_5880 = gpd.GeoSeries([Point(lon_p, lat_p)], crs="EPSG:4326").to_crs(epsg=5880).iloc[0]
                km_posto_val = float(r["km"].replace(",", ".")) if r.get("km") else None
                vmda_f = float(med_postos[pid]["vmda_ficha"])
                postos_ficha_lista.append({
                    "id_posto": pid,
                    "br": br_i,
                    "km": km_posto_val,
                    "id_pnct": str(r.get("id_pnct") or ""),
                    "pt_5880": pt_p_5880,
                    "vmda_ficha": vmda_f,
                })
            except (ValueError, KeyError):
                pass

    linhas_posto: list[dict[str, Any]] = []

    for k, pinfo in pracas_georreferenciadas.items():
        br_p = pinfo["br"]
        pt_praca = pinfo["pt_5880"]
        km_praca_s = pinfo["km_praca"]
        km_p_float: float | None = None
        if km_praca_s:
            try:
                km_p_float = float(str(km_praca_s).replace(",", "."))
            except ValueError:
                pass

        same_br_postos = [pst for pst in postos_ficha_lista if pst["br"] == br_p]
        if not same_br_postos:
            continue

        dists = [(pst, float(pt_praca.distance(pst["pt_5880"]))) for pst in same_br_postos]
        min_pst, min_d = min(dists, key=lambda x: x[1])

        for pst, d in dists:
            if d <= 10000.0:
                is_vizinho = 1 if pst["id_posto"] == min_pst["id_posto"] else 0
                delta_km_str = ""
                if km_p_float is not None and pst["km"] is not None:
                    delta_km_str = f"{abs(km_p_float - pst['km']):.2f}"

                mesmo_link_val = 1 if (pinfo["id_pnct"] and pinfo["id_pnct"] == pst["id_pnct"]) else 0

                linhas_posto.append({
                    "concessionaria": pinfo["concessionaria"],
                    "praca": pinfo["praca"],
                    "id_posto": pst["id_posto"],
                    "br": str(br_p),
                    "km_praca": f"{km_p_float:.2f}" if km_p_float is not None else "",
                    "km_posto": f"{pst['km']:.2f}" if pst["km"] is not None else "",
                    "delta_km": delta_km_str,
                    "d_m": f"{d:.2f}",
                    "id_pnct_praca": pinfo["id_pnct"],
                    "id_pnct_posto": pst["id_pnct"],
                    "mesmo_link": str(mesmo_link_val),
                    "vizinho_mais_proximo": str(is_vizinho),
                    "vmda_praca": pinfo["vmda_dias"],
                    "vmda_posto": f"{pst['vmda_ficha']:.2f}",
                })

    # Ordenação determinística
    linhas_praca_finais.sort(key=lambda r: (r["concessionaria"], r["praca"]))
    linhas_posto.sort(key=lambda r: (r["concessionaria"], r["praca"], float(r["d_m"]), r["id_posto"]))

    return linhas_praca_finais, linhas_posto


def _ler_csv(caminho: pathlib.Path) -> list[dict[str, str]]:
    with open(caminho, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def executar_comparacoes(
    caminho_casamento_praca: pathlib.Path = RESULTADOS_DIR / "casamento_praca_2024.csv",
    caminho_casamento_posto: pathlib.Path = RESULTADOS_DIR / "casamento_praca_posto_2024.csv",
    caminho_vmda_sentido: pathlib.Path = RESULTADOS_DIR / "vmda_2024_praca_sentido.csv",
    caminho_vgeo_zip: pathlib.Path = RAW_PNCT_DIR / "vmda_modelagem_2024.zip",
    caminho_postos_mapa: pathlib.Path = PNCT_RESULTADOS_DIR / "mapa_area_estudo_2024_postos.csv",
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Passo 5: comparacao_link_2024, comparacao_resumo_2024 e adensamento_corredor_2024.

    Lê só os links necessários da camada VGeo 2024 (`where` em id_pnct e em codigo_br).
    Devolve (linhas_link, linhas_resumo, linhas_adensamento, diagnostico).
    """
    import pyogrio  # lazy: só no venv geo
    from pyproj import Transformer

    unidades = montar_unidades(_ler_csv(caminho_casamento_praca), _ler_csv(caminho_vmda_sentido))
    uri = (
        f"/vsizip/{caminho_vgeo_zip.resolve()}/(Camada VGeo) VMDa - Modelagem 2024/"
        "(Camada VGeo) VMDa - Modelagem 2024.shp"
    )

    # 1. Links das unidades casadas (sem geometria)
    ids = sorted({u["id_pnct"] for u in unidades}, key=int)
    df_l = pyogrio.read_dataframe(uri, read_geometry=False, where=f"id_pnct IN ({','.join(ids)})")
    links_by_id = {str(int(r["id_pnct"])): r.to_dict() for _, r in df_l.iterrows()}
    faltando = [i for i in ids if i not in links_by_id]
    if faltando:
        raise ValueError(f"id_pnct ausentes na camada VGeo 2024: {faltando}")
    linhas_link = [comparar_unidade_link(u, links_by_id[u["id_pnct"]]) for u in unidades]

    # 2. Resumo (oficial + posto vizinho)
    posto_por_unidade = posto_mais_proximo_por_unidade(unidades, _ler_csv(caminho_casamento_posto))
    linhas_resumo = gerar_resumo(linhas_link, posto_por_unidade)

    # 3. Adensamento por corredor (Decisão 10)
    lista_brs = ",".join(f"'{b}'" for b in BRS_CORREDORES)
    gdf = pyogrio.read_dataframe(uri, where=f"codigo_br IN ({lista_brs}) AND tipo_link='Rodovia'")
    gdf = gdf.to_crs(CRS_TRABALHO)
    razao_ext = (gdf["extensao"] / (gdf.geometry.length / 1000.0)).median()
    if not (RAZAO_EXTENSAO_KM_MIN <= razao_ext <= RAZAO_EXTENSAO_KM_MAX):
        raise ValueError(f"`extensao` não parece estar em km: mediana extensao/comprimento_km = {razao_ext:.4f}")
    gdf = gdf[(gdf["jurisdicao"] == "Federal") & (gdf["vmda_total"] > 0)]

    tr = Transformer.from_crs("EPSG:4326", CRS_TRABALHO, always_xy=True)
    postos = [
        r for r in _ler_csv(caminho_postos_mapa)
        if r["ano_base"] == "2024" and r["recorte"] == "principal_ge240"
    ]
    elegiveis = [
        u for u in unidades
        if u["classe"] in CLASSES_RESUMO and u["ano_completo"] == "1" and u["vmda_praca"] is not None
    ]
    linhas_aden: list[dict[str, str]] = []
    for br in BRS_CORREDORES:
        pts_p = [tr.transform(float(r["lon"]), float(r["lat"])) for r in postos if r["br"] == br]
        us = [u for u in elegiveis if int(u["br"]) == int(br)]
        if any(u["lat"] is None or u["lon"] is None for u in us):
            raise ValueError(f"Unidade elegível sem coordenada na BR {br}")
        pts_u = [tr.transform(u["lon"], u["lat"]) for u in us]
        sub = gdf[gdf["codigo_br"] == br]
        links = [
            {"id_pnct": str(int(r["id_pnct"])), "extensao": float(r["extensao"]), "vmda_total": float(r["vmda_total"])}
            for _, r in sub.iterrows()
        ]
        linhas_aden.append(linha_adensamento(br, pts_p, pts_u, links, {u["id_pnct"] for u in us}))

    diagnostico = {
        "n_unidades": len(unidades),
        "n_unidades_elegiveis": len(elegiveis),
        "razao_mediana_extensao_por_comprimento_km": round(float(razao_ext), 6),
    }
    return linhas_link, linhas_resumo, linhas_aden, diagnostico


def _entrada(caminho: pathlib.Path) -> dict[str, str]:
    return {"caminho": str(caminho.relative_to(ROOT)), "sha256": calcular_sha256(caminho)}


def gerar_comparacoes(commit: str) -> None:
    """Grava os três CSVs do Passo 5 com .prov.json (entradas de pnct-vmda com sha256)."""
    c_praca = RESULTADOS_DIR / "casamento_praca_2024.csv"
    c_posto = RESULTADOS_DIR / "casamento_praca_posto_2024.csv"
    c_sentido = RESULTADOS_DIR / "vmda_2024_praca_sentido.csv"
    c_vgeo = RAW_PNCT_DIR / "vmda_modelagem_2024.zip"
    c_mapa = PNCT_RESULTADOS_DIR / "mapa_area_estudo_2024_postos.csv"
    for p in (c_praca, c_posto, c_sentido, c_vgeo, c_mapa):
        if not p.exists():
            raise FileNotFoundError(f"Arquivo de entrada não encontrado: {p}")

    print("Executando comparações (link oficial, posto) e adensamento por corredor...")
    linhas_link, linhas_resumo, linhas_aden, diag = executar_comparacoes(
        c_praca, c_posto, c_sentido, c_vgeo, c_mapa
    )

    ent_comp = {
        "casamento_praca_2024.csv": _entrada(c_praca),
        "casamento_praca_posto_2024.csv": _entrada(c_posto),
        "vmda_2024_praca_sentido.csv": _entrada(c_sentido),
        "vmda_modelagem_2024.zip": _entrada(c_vgeo),
    }
    ressalva = (
        "Comparação com o oficial é in-sample: a ANTT entra como Count Location no VMDa 2024 e "
        "não se sabe quais praças o DNIT reteve nem qual versão usou; concordância é esperada "
        "por construção e não valida o modelo."
    )
    params_comp = {
        "ano": 2024,
        "natureza_oficial": NATUREZA_OFICIAL,
        "natureza_posto": NATUREZA_POSTO,
        "vmda_praca": "soma de vmda_dias por sentido (vmda_2024_praca_sentido); par_no_mesmo_link soma as duas praças",
        "total_so_com_dois_sentidos": True,
        "geh": "bin.kriging_benchmark_2025.geh(vmda_link, vmda_praca)",
        "geh_direto_cruzado": "média sobre os sentidos presentes; direto = mesmo rótulo, cruzado = rótulo oposto",
        "ressalva": ressalva,
    }
    salvar_csv_e_prov(
        RESULTADOS_DIR / "comparacao_link_2024.csv", COLUNAS_COMPARACAO_LINK, linhas_link,
        ent_comp, {"ano": 2024, "crs_trabalho": CRS_TRABALHO}, commit,
        extra_prov={"parametros": params_comp, "diagnostico": diag},
    )
    print(f"Salvo: comparacao_link_2024.csv ({len(linhas_link)} linhas)")

    params_resumo = {
        **params_comp,
        "classes": list(CLASSES_RESUMO),
        "estratos_oficial": list(ESTRATOS_OFICIAL),
        "janelas_posto_m": {k: v for k, v in JANELAS_POSTO_M},
        "posto": "vizinho mais próximo da unidade em casamento_praca_posto_2024 (mesma BR, <= 10 km); vmda_ficha 2024",
        "percentil": "interpolação linear (numpy default)",
        "pct_geh_lt5": "percentual 0-100",
        "filtro": "ano_completo=1; pares com praça e referência > 0",
    }
    salvar_csv_e_prov(
        RESULTADOS_DIR / "comparacao_resumo_2024.csv", COLUNAS_COMPARACAO_RESUMO, linhas_resumo,
        ent_comp, {"ano": 2024, "crs_trabalho": CRS_TRABALHO}, commit,
        extra_prov={"parametros": params_resumo},
    )
    print(f"Salvo: comparacao_resumo_2024.csv ({len(linhas_resumo)} linhas)")

    ent_aden = {**ent_comp, "mapa_area_estudo_2024_postos.csv": _entrada(c_mapa)}
    params_aden = {
        "ano": 2024,
        "brs_corredores": list(BRS_CORREDORES),
        "postos": "mapa_area_estudo_2024_postos, ano_base=2024, recorte=principal_ge240",
        "pracas_elegiveis": "unidades bidirecional_na_praca ou par_no_mesmo_link, ano_completo=1, casadas",
        "coordenada_par": "média das coordenadas das duas praças",
        "links": "codigo_br da BR, tipo_link='Rodovia', jurisdicao='Federal', vmda_total>0",
        "extensao_unidade": "km (conferido contra o comprimento da geometria em EPSG:5880)",
        "crs_trabalho": CRS_TRABALHO,
        "kriging_executado": False,
    }
    salvar_csv_e_prov(
        RESULTADOS_DIR / "adensamento_corredor_2024.csv", COLUNAS_ADENSAMENTO, linhas_aden,
        ent_aden, {"ano": 2024, "crs_trabalho": CRS_TRABALHO}, commit,
        extra_prov={"parametros": params_aden, "diagnostico": diag},
    )
    print(f"Salvo: adensamento_corredor_2024.csv ({len(linhas_aden)} linhas)")


def main() -> int:
    """Ponto de entrada para execução do casamento espacial e geração das tabelas e .prov.json."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--so-comparacao", action="store_true",
        help="pula o casamento (Passo 4) e só refaz comparações e adensamento a partir dos CSVs versionados",
    )
    args = ap.parse_args()
    if args.so_comparacao:
        gerar_comparacoes(obter_git_commit())
        return 0

    caminho_vmda_praca_csv = RESULTADOS_DIR / "vmda_2024_praca.csv"
    caminho_cadastro_csv = RAW_DIR / "dados-dos-praas-de-pedgio.csv"
    caminho_cadastro_kmz = RAW_DIR / "praca-de-pedagio.kmz"
    caminho_vgeo_zip = RAW_PNCT_DIR / "vmda_modelagem_2024.zip"
    caminho_postos_casamento = PNCT_RESULTADOS_DIR / "pnct_postos_casamento.csv"
    caminho_postos_medido = PNCT_RESULTADOS_DIR / "kriging_benchmark_justo_medido.csv"

    # Confere existência dos arquivos de entrada
    arquivos_esperados = [
        caminho_vmda_praca_csv,
        caminho_cadastro_csv,
        caminho_cadastro_kmz,
        caminho_vgeo_zip,
        caminho_postos_casamento,
        caminho_postos_medido,
    ]
    for p in arquivos_esperados:
        if not p.exists():
            print(f"ERRO: Arquivo de entrada não encontrado: {p}", file=sys.stderr)
            return 1

    commit = obter_git_commit()

    # Dicionário de entradas de proveniência com sha256
    entradas_prov = {
        "vmda_modelagem_2024.zip": {
            "caminho": str(caminho_vgeo_zip.relative_to(ROOT)),
            "sha256": calcular_sha256(caminho_vgeo_zip),
        },
        "pnct_postos_casamento.csv": {
            "caminho": str(caminho_postos_casamento.relative_to(ROOT)),
            "sha256": calcular_sha256(caminho_postos_casamento),
        },
        "kriging_benchmark_justo_medido.csv": {
            "caminho": str(caminho_postos_medido.relative_to(ROOT)),
            "sha256": calcular_sha256(caminho_postos_medido),
        },
        "dados-dos-praas-de-pedgio.csv": {
            "caminho": str(caminho_cadastro_csv.relative_to(ROOT)),
            "sha256": calcular_sha256(caminho_cadastro_csv),
        },
        "praca-de-pedagio.kmz": {
            "caminho": str(caminho_cadastro_kmz.relative_to(ROOT)),
            "sha256": calcular_sha256(caminho_cadastro_kmz),
        },
        "vmda_2024_praca.csv": {
            "caminho": str(caminho_vmda_praca_csv.relative_to(ROOT)),
            "sha256": calcular_sha256(caminho_vmda_praca_csv),
        },
    }

    print("Executando casamento geo das praças com links e postos...")
    linhas_praca, linhas_posto = executar_casamento_geo(
        caminho_vmda_praca_csv=caminho_vmda_praca_csv,
        caminho_cadastro_csv=caminho_cadastro_csv,
        caminho_cadastro_kmz=caminho_cadastro_kmz,
        caminho_vgeo_zip=caminho_vgeo_zip,
        caminho_postos_casamento=caminho_postos_casamento,
        caminho_postos_medido=caminho_postos_medido,
    )

    taxas_degraus = calcular_taxas_degrau(linhas_praca)

    # 1. Salva casamento_praca_2024.csv
    caminho_saida_praca = RESULTADOS_DIR / "casamento_praca_2024.csv"
    salvar_csv_e_prov(
        caminho_csv=caminho_saida_praca,
        colunas=COLUNAS_CASAMENTO_PRACA,
        linhas=linhas_praca,
        entradas=entradas_prov,
        constantes={
            "ano": 2024,
            "linhas_geradas": len(linhas_praca),
            "tol_distancia_link_m": TOL_M,
            "crs_trabalho": CRS_TRABALHO,
        },
        commit=commit,
        extra_prov={"taxas_degraus": taxas_degraus},
    )
    print(f"Salvo: {caminho_saida_praca} ({len(linhas_praca)} linhas)")

    # 2. Salva casamento_praca_posto_2024.csv
    caminho_saida_posto = RESULTADOS_DIR / "casamento_praca_posto_2024.csv"
    salvar_csv_e_prov(
        caminho_csv=caminho_saida_posto,
        colunas=COLUNAS_CASAMENTO_POSTO,
        linhas=linhas_posto,
        entradas=entradas_prov,
        constantes={
            "ano": 2024,
            "linhas_geradas": len(linhas_posto),
            "janela_maxima_m": 10000.0,
            "crs_trabalho": CRS_TRABALHO,
        },
        commit=commit,
    )
    print(f"Salvo: {caminho_saida_posto} ({len(linhas_posto)} linhas)")

    gerar_comparacoes(commit)

    return 0


if __name__ == "__main__":
    sys.exit(main())
