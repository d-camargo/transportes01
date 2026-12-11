"""Tabela dos corredores do PNCT-VMDa (`corredores_resumo.csv`).

Uma linha por BR (as 10 dos corredores) mais uma linha TOTAL.

Linhagens antigas: UFs, km da malha (SNV 202507A deduplicado, como no benchmark),
km e % de pista dupla (`sg_legenda == 'DUP'`), número de links do SNV, postos contínuos 2024 e 2025_nt
(recorte `principal_ge240` do `kriging_benchmark_justo.csv` da linhagem ativa),
praças de pedágio ANTT e ARTESP (contexto, ver `pnct_pracas_contexto`; colunas
`n_pracas_antt`, `n_pracas_artesp` e o total `n_pracas`), densidade
(postos 2024 + praças do total) por 1.000 km e VMDa oficial médio ponderado por extensão.

Linhagem `cl_dnit` (Decisões 1 e 3): malha da camada VGeo 2024 (links sem Conector pertencentes
aos corredores pela Regra A'); pista dupla da coluna superficie == 'DUP' (sem EOD); alvos do funil da
Decisão 5 (postos contínuos, contados em n_treino_pnct_continua); pontos de treino da BR
(`selecionado_primaria == 1` em `pontos_contagem_<ano>.csv` cuja coluna `corredores` contém a BR — Regra A');
densidade = n_treino_2024 / km × 1000;
linha TOTAL sem dupla contagem: extensão, links distintos, pontos e alvos distintos sobre a união dos
10 corredores (as linhas por BR somam mais que o TOTAL porque trechos coincidentes pertencem a mais de um corredor);
colunas: `br, ufs, km, km_coincidente, km_estadual, km_pista_dupla, pct_pista_dupla, n_links, n_alvos_2024,
n_alvos_2025_nt, n_treino_2024, n_treino_pnct_continua_2024, n_treino_pnct_cobertura_2024, n_treino_antt_2024,
n_treino_artesp_2024, treino_por_1000km_2024, n_treino_2025_nt, vmda_oficial_medio_ponderado,
veiculos_km, posicao_ranking_veic_km`.

`EOD` (pista dupla em obras?) NÃO é somada à pista dupla: o peso dela vai para o
.prov.json (`km_eod_por_br`) para decisão humana (na VGeo não existe EOD).

VMDa oficial: camada VGeo 2024 (`vmda_modelagem_2024.zip`, já em raw/), links com
jurisdicao='Federal', tipo_link='Rodovia' e vmda_total>0, ponderado pela
`extensao` do próprio link VGeo (o join com o SNV por código cobre só parte das
feições, por isso a média não passa pela geometria do SNV).

Topo stdlib-only; geopandas/pyogrio/shapely são importados de forma lazy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

try:  # execução como módulo (bin.x) ou como script
    from bin import pnct_cl_dnit_mapa as cld
    from bin import pnct_pracas_contexto as ppc
    from bin.pnct_caminhos import (
        brs_alvo as pnct_brs_alvo,
        eh_cl_dnit,
        filtrar_malha as pnct_filtrar_malha,
        linhagem as pnct_linhagem,
        resultados_dir as pnct_resultados_dir,
    )
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    from bin import pnct_cl_dnit_mapa as cld
    from bin import pnct_pracas_contexto as ppc
    from bin.pnct_caminhos import (
        brs_alvo as pnct_brs_alvo,
        eh_cl_dnit,
        filtrar_malha as pnct_filtrar_malha,
        linhagem as pnct_linhagem,
        resultados_dir as pnct_resultados_dir,
    )

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_SNV_GEOJSON: pathlib.Path = ROOT / "raw" / "geo-referencia" / "dnit_snv_corredores_202507a.geojson"
DEFAULT_VGEO_ZIP: pathlib.Path = ROOT / "raw" / "pnct-vmda" / "vmda_modelagem_2024.zip"
VGEO_URI_INTERNO: str = (
    "(Camada VGeo) VMDa - Modelagem 2024/(Camada VGeo) VMDa - Modelagem 2024.shp"
)

BRS_ALVO: tuple[str, ...] = ("050", "101", "116", "135", "153", "158", "163", "364", "376", "381")
RECORTE: str = "principal_ge240"
ANOS_POSTOS: tuple[str, str] = ("2024", "2025_nt")
CRS_METRICO: str = "EPSG:5880"

COLUNAS_CSV: tuple[str, ...] = (
    "br",
    "ufs",
    "km",
    "km_pista_dupla",
    "pct_pista_dupla",
    "n_links_snv",
    "n_postos_2024",
    "n_postos_2025_nt",
    "n_pracas_antt",
    "n_pracas_artesp",
    "n_pracas",
    "postos_pracas_por_1000km",
    "vmda_oficial_medio_ponderado",
)

# Linhagem cl_dnit: colunas da Decisão 1 e E (tabela dos corredores pronta para o artigo).
COLUNAS_CSV_CL_DNIT: tuple[str, ...] = (
    "br",
    "ufs",
    "km",
    "km_coincidente",
    "km_estadual",
    "km_pista_dupla",
    "pct_pista_dupla",
    "n_links",
    "n_alvos_2024",
    "n_alvos_2025_nt",
    "n_treino_2024",
    "n_treino_pnct_continua_2024",
    "n_treino_pnct_cobertura_2024",
    "n_treino_antt_2024",
    "n_treino_artesp_2024",
    "treino_por_1000km_2024",
    "n_treino_2025_nt",
    "vmda_oficial_medio_ponderado",
    "veiculos_km",
    "posicao_ranking_veic_km",
)

FONTES_TREINO: tuple[str, ...] = ("pnct_continua", "pnct_cobertura", "antt", "artesp")


# ---------------------------------------------------------------------------
# Núcleo puro
# ---------------------------------------------------------------------------

def contar_postos(linhas_benchmark: Sequence[Mapping[str, Any]], ano_base: str) -> dict[str, int]:
    """Postos contínuos distintos por BR (3 dígitos): recorte principal_ge240, esquema loocv."""
    por_br: dict[str, set[str]] = {}
    for r in linhas_benchmark:
        if (
            str(r.get("ano_base", "")).strip() == ano_base
            and str(r.get("recorte", "")).strip() == RECORTE
            and str(r.get("esquema", "")).strip() == "loocv"
            and str(r.get("tipo", "")).strip() == "continua"
        ):
            br = ppc.normalizar_br(r.get("br", ""))
            por_br.setdefault(br, set()).add(str(r.get("id_posto", "")).strip())
    return {br: len(ids) for br, ids in por_br.items()}


def contar_treino(
    linhas_pontos: Sequence[Mapping[str, Any]],
    brs: Sequence[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Conta pontos de treino da BR (selecionado_primaria == '1') por BR e por fonte.

    Pela Regra A', um ponto pertence a todos os corredores listados em `corredores`
    (separados por ponto e vírgula). Se a coluna `corredores` estiver ausente, usa `br`; se o valor
    for vazio, o ponto não pertence a nenhum corredor e é descartado.
    Devolve {br: {'total': int, 'pnct_continua': int, 'pnct_cobertura': int, 'antt': int, 'artesp': int}},
    incluindo a chave 'TOTAL' com a contagem de pontos distintos que pertencem a pelo menos
    um dos corredores de interesse (brs, ou qualquer se brs for None).
    """
    out: dict[str, dict[str, int]] = {}
    brs_set = set(brs) if brs is not None else None
    distinct_ids: set[str] = set()
    distinct_by_fonte: dict[str, set[str]] = {k: set() for k in FONTES_TREINO}

    for idx, r in enumerate(linhas_pontos):
        if str(r.get("selecionado_primaria", "")).strip() != "1":
            continue
        if "corredores" in r:
            corrs_raw = str(r.get("corredores") or "").strip()
            cands = [ppc.normalizar_br(x) for x in corrs_raw.split(";") if ppc.normalizar_br(x)]
        else:
            b_norm = ppc.normalizar_br(r.get("br", ""))
            cands = [b_norm] if b_norm else []

        if not cands:
            continue

        fonte = str(r.get("fonte", "")).strip()
        p_id = str(r.get("id") or idx)

        pertence_total = False
        for br in cands:
            if brs_set is not None and br not in brs_set:
                continue
            pertence_total = True
            if br not in out:
                out[br] = {k: 0 for k in ("total",) + FONTES_TREINO}
            out[br]["total"] += 1
            if fonte in out[br]:
                out[br][fonte] += 1

        if pertence_total:
            distinct_ids.add(p_id)
            if fonte in distinct_by_fonte:
                distinct_by_fonte[fonte].add(p_id)

    out["TOTAL"] = {
        "total": len(distinct_ids),
        "pnct_continua": len(distinct_by_fonte["pnct_continua"]),
        "pnct_cobertura": len(distinct_by_fonte["pnct_cobertura"]),
        "antt": len(distinct_by_fonte["antt"]),
        "artesp": len(distinct_by_fonte["artesp"]),
    }
    return out


def montar_linhas_cl_dnit(
    malha: Mapping[str, Mapping[str, Any]],
    alvos_2024: Mapping[str, int],
    alvos_2025_nt: Mapping[str, int],
    treino_2024: Mapping[str, Mapping[str, int]],
    treino_2025_nt: Mapping[str, Mapping[str, int]],
    vmda_pares: Mapping[str, Sequence[tuple[float, float]]] | None,
    ranking: Mapping[str, Mapping[str, str]],
    brs: Sequence[str],
    totais_uniao: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Monta linhas formatadas da linhagem cl_dnit (uma por BR + TOTAL).

    Colunas da Decisão 1 e E:
    br, ufs, km, km_coincidente, km_estadual, km_pista_dupla, pct_pista_dupla, n_links, n_alvos_2024,
    n_alvos_2025_nt, n_treino_2024, n_treino_pnct_continua_2024, n_treino_pnct_cobertura_2024,
    n_treino_antt_2024, n_treino_artesp_2024, treino_por_1000km_2024, n_treino_2025_nt,
    vmda_oficial_medio_ponderado, veiculos_km, posicao_ranking_veic_km.

    Alvos são postos contínuos e estão contados em n_treino_pnct_continua_2024.
    Pontos de treino contados pela Regra A' (coluna corredores).
    Densidade = n_treino_2024 / km * 1000.
    Linha TOTAL sem dupla contagem (totais_uniao): extensão, links, pontos e alvos distintos.
    """
    def fmt(v: float | None, casas: int) -> str:
        return "" if v is None else f"{v:.{casas}f}"

    saida: list[dict[str, str]] = []
    tot = {
        "km": 0.0,
        "km_coinc": 0.0,
        "km_est": 0.0,
        "km_dup": 0.0,
        "n_links": 0,
        "alvos_24": 0,
        "alvos_25": 0,
        "tr24_tot": 0,
        "tr24_cont": 0,
        "tr24_cob": 0,
        "tr24_antt": 0,
        "tr24_artesp": 0,
        "tr25_tot": 0,
        "veic_km": 0.0,
    }
    ufs_tot: set[str] = set()
    todos_pares: list[tuple[float, float]] = []

    for br in brs:
        m = malha[br]
        km = m["km"]
        km_coinc = m.get("km_coinc", 0.0)
        km_est = m.get("km_est", 0.0)
        km_dup = m["km_dup"]
        pct_dup = 100.0 * km_dup / km if km > 0 else None
        a24 = alvos_2024.get(br, 0)
        a25 = alvos_2025_nt.get(br, 0)
        t24_br = treino_2024.get(br, {k: 0 for k in ("total",) + FONTES_TREINO})
        t25_br = treino_2025_nt.get(br, {"total": 0})
        pares = list(vmda_pares.get(br, [])) if vmda_pares is not None else []
        todos_pares += pares
        r = ranking.get(br, {"veiculos_km": "", "posicao": ""})
        v_km_num = float(r["veiculos_km"]) if r.get("veiculos_km") else 0.0
        dens = 1000.0 * t24_br.get("total", 0) / km if km > 0 else None

        tot["km"] += km
        tot["km_coinc"] += km_coinc
        tot["km_est"] += km_est
        tot["km_dup"] += km_dup
        tot["n_links"] += m["n_links"]
        tot["alvos_24"] += a24
        tot["alvos_25"] += a25
        tot["tr24_tot"] += t24_br.get("total", 0)
        tot["tr24_cont"] += t24_br.get("pnct_continua", 0)
        tot["tr24_cob"] += t24_br.get("pnct_cobertura", 0)
        tot["tr24_antt"] += t24_br.get("antt", 0)
        tot["tr24_artesp"] += t24_br.get("artesp", 0)
        tot["tr25_tot"] += t25_br.get("total", 0)
        tot["veic_km"] += v_km_num
        ufs_tot |= set(m["ufs"])

        saida.append({
            "br": br,
            "ufs": "/".join(sorted(m["ufs"])),
            "km": fmt(km, 1),
            "km_coincidente": fmt(km_coinc, 1),
            "km_estadual": fmt(km_est, 1),
            "km_pista_dupla": fmt(km_dup, 1),
            "pct_pista_dupla": fmt(pct_dup, 1),
            "n_links": str(m["n_links"]),
            "n_alvos_2024": str(a24),
            "n_alvos_2025_nt": str(a25),
            "n_treino_2024": str(t24_br.get("total", 0)),
            "n_treino_pnct_continua_2024": str(t24_br.get("pnct_continua", 0)),
            "n_treino_pnct_cobertura_2024": str(t24_br.get("pnct_cobertura", 0)),
            "n_treino_antt_2024": str(t24_br.get("antt", 0)),
            "n_treino_artesp_2024": str(t24_br.get("artesp", 0)),
            "treino_por_1000km_2024": fmt(dens, 2),
            "n_treino_2025_nt": str(t25_br.get("total", 0)),
            "vmda_oficial_medio_ponderado": fmt(media_ponderada(pares), 0) if vmda_pares is not None else "",
            "veiculos_km": r.get("veiculos_km", ""),
            "posicao_ranking_veic_km": r.get("posicao", ""),
        })

    if totais_uniao is not None:
        tot["km"] = float(totais_uniao["km"])
        tot["km_coinc"] = float(totais_uniao.get("km_coinc", 0.0))
        tot["km_est"] = float(totais_uniao.get("km_est", 0.0))
        tot["km_dup"] = float(totais_uniao.get("km_dup", 0.0))
        tot["n_links"] = int(totais_uniao["n_links"])
        tot["alvos_24"] = int(totais_uniao.get("alvos_24", tot["alvos_24"]))
        tot["alvos_25"] = int(totais_uniao.get("alvos_25", tot["alvos_25"]))
        tot["tr24_tot"] = int(totais_uniao.get("tr24_tot", tot["tr24_tot"]))
        tot["tr24_cont"] = int(totais_uniao.get("tr24_cont", tot["tr24_cont"]))
        tot["tr24_cob"] = int(totais_uniao.get("tr24_cob", tot["tr24_cob"]))
        tot["tr24_antt"] = int(totais_uniao.get("tr24_antt", tot["tr24_antt"]))
        tot["tr24_artesp"] = int(totais_uniao.get("tr24_artesp", tot["tr24_artesp"]))
        tot["tr25_tot"] = int(totais_uniao.get("tr25_tot", tot["tr25_tot"]))
        if "vmda_pares" in totais_uniao and totais_uniao["vmda_pares"] is not None:
            todos_pares = list(totais_uniao["vmda_pares"])
    else:
        tr24_tot = treino_2024.get("TOTAL")
        if tr24_tot is not None:
            tot["tr24_tot"] = tr24_tot.get("total", tot["tr24_tot"])
            tot["tr24_cont"] = tr24_tot.get("pnct_continua", tot["tr24_cont"])
            tot["tr24_cob"] = tr24_tot.get("pnct_cobertura", tot["tr24_cob"])
            tot["tr24_antt"] = tr24_tot.get("antt", tot["tr24_antt"])
            tot["tr24_artesp"] = tr24_tot.get("artesp", tot["tr24_artesp"])
        tr25_tot = treino_2025_nt.get("TOTAL")
        if tr25_tot is not None:
            tot["tr25_tot"] = tr25_tot.get("total", tot["tr25_tot"])

    pct_tot_dup = 100.0 * tot["km_dup"] / tot["km"] if tot["km"] > 0 else None
    dens_tot = 1000.0 * tot["tr24_tot"] / tot["km"] if tot["km"] > 0 else None

    saida.append({
        "br": "TOTAL",
        "ufs": "/".join(sorted(ufs_tot)),
        "km": fmt(tot["km"], 1),
        "km_coincidente": fmt(tot["km_coinc"], 1),
        "km_estadual": fmt(tot["km_est"], 1),
        "km_pista_dupla": fmt(tot["km_dup"], 1),
        "pct_pista_dupla": fmt(pct_tot_dup, 1),
        "n_links": str(tot["n_links"]),
        "n_alvos_2024": str(tot["alvos_24"]),
        "n_alvos_2025_nt": str(tot["alvos_25"]),
        "n_treino_2024": str(tot["tr24_tot"]),
        "n_treino_pnct_continua_2024": str(tot["tr24_cont"]),
        "n_treino_pnct_cobertura_2024": str(tot["tr24_cob"]),
        "n_treino_antt_2024": str(tot["tr24_antt"]),
        "n_treino_artesp_2024": str(tot["tr24_artesp"]),
        "treino_por_1000km_2024": fmt(dens_tot, 2),
        "n_treino_2025_nt": str(tot["tr25_tot"]),
        "vmda_oficial_medio_ponderado": fmt(media_ponderada(todos_pares), 0) if vmda_pares is not None else "",
        "veiculos_km": f"{tot['veic_km']:.1f}",
        "posicao_ranking_veic_km": "",
    })

    return saida


def media_ponderada(pares: Sequence[tuple[float, float]]) -> float | None:
    """Média de valor ponderada por peso: pares (valor, peso). None se o peso total é zero."""
    den = sum(p for _, p in pares)
    if den <= 0:
        return None
    return sum(v * p for v, p in pares) / den


def montar_linhas(
    malha: Mapping[str, Mapping[str, Any]],
    postos_2024: Mapping[str, int],
    postos_2025_nt: Mapping[str, int],
    pracas_antt: Mapping[str, int],
    pracas_artesp: Mapping[str, int],
    vmda_pares: Mapping[str, Sequence[tuple[float, float]]] | None,
    brs: Sequence[str] = BRS_ALVO,
) -> list[dict[str, str]]:
    """Monta as linhas formatadas (uma por BR + TOTAL).

    `malha[br]` = {km, km_dup, n_links, ufs(set)}. `vmda_pares[br]` = [(vmda, extensao)].
    `n_pracas` = ANTT + ARTESP. TOTAL soma contagens e km; pct e densidade são recomputados sobre os totais; o VMDa
    do total pondera todos os links (não é média das médias).
    """
    def fmt(v: float | None, casas: int) -> str:
        return "" if v is None else f"{v:.{casas}f}"

    def linha(br: str, ufs: str, km: float, km_dup: float, n_links: int,
              p24: int, p25: int, n_ant: int, n_art: int, vmda: float | None) -> dict[str, str]:
        n_pr = n_ant + n_art
        return {
            "br": br,
            "ufs": ufs,
            "km": fmt(km, 1),
            "km_pista_dupla": fmt(km_dup, 1),
            "pct_pista_dupla": fmt(100.0 * km_dup / km if km > 0 else None, 1),
            "n_links_snv": str(n_links),
            "n_postos_2024": str(p24),
            "n_postos_2025_nt": str(p25),
            "n_pracas_antt": str(n_ant),
            "n_pracas_artesp": str(n_art),
            "n_pracas": str(n_pr),
            "postos_pracas_por_1000km": fmt(1000.0 * (p24 + n_pr) / km if km > 0 else None, 2),
            "vmda_oficial_medio_ponderado": fmt(vmda, 0),
        }

    saida: list[dict[str, str]] = []
    tot = {"km": 0.0, "km_dup": 0.0, "n_links": 0, "p24": 0, "p25": 0, "ant": 0, "art": 0}
    ufs_tot: set[str] = set()
    todos_pares: list[tuple[float, float]] = []
    for br in brs:
        m = malha[br]
        p24, p25 = postos_2024.get(br, 0), postos_2025_nt.get(br, 0)
        n_ant, n_art = pracas_antt.get(br, 0), pracas_artesp.get(br, 0)
        pares = list(vmda_pares.get(br, [])) if vmda_pares is not None else []
        todos_pares += pares
        saida.append(linha(br, "/".join(sorted(m["ufs"])), m["km"], m["km_dup"], m["n_links"],
                           p24, p25, n_ant, n_art, media_ponderada(pares) if vmda_pares is not None else None))
        tot["km"] += m["km"]
        tot["km_dup"] += m["km_dup"]
        tot["n_links"] += m["n_links"]
        tot["p24"] += p24
        tot["p25"] += p25
        tot["ant"] += n_ant
        tot["art"] += n_art
        ufs_tot |= set(m["ufs"])
    saida.append(linha("TOTAL", "/".join(sorted(ufs_tot)), tot["km"], tot["km_dup"], tot["n_links"],
                       tot["p24"], tot["p25"], tot["ant"], tot["art"],
                       media_ponderada(todos_pares) if vmda_pares is not None else None))
    return saida


# ---------------------------------------------------------------------------
# Geoespacial / E/S
# ---------------------------------------------------------------------------

def carregar_malha_mantida(caminho_snv: pathlib.Path | str) -> Any:
    """SNV em EPSG:5880, vl_br com 3 dígitos, filtrado pela linhagem ativa e deduplicado (como no mapa)."""
    import geopandas as gpd

    from bin.network_kriging_preteste import FRAC_SUPERPOSICAO, TOL_SUPERPOSICAO_M, deduplicar

    gdf = gpd.read_file(caminho_snv).to_crs(CRS_METRICO)
    gdf["vl_br"] = gdf["vl_br"].astype(str).str.zfill(3)
    feicoes_filtradas = pnct_filtrar_malha([row.to_dict() for _, row in gdf.iterrows()])
    mantidas, _ = deduplicar(
        feicoes_filtradas,
        tol_superposicao=TOL_SUPERPOSICAO_M,
        frac_superposicao=FRAC_SUPERPOSICAO,
    )
    out = gpd.GeoDataFrame(mantidas, crs=CRS_METRICO)
    out["vl_br"] = out["vl_br"].astype(str).str.zfill(3)
    return out


def resumir_malha(gdf_mantidas: Any, brs: Sequence[str] = BRS_ALVO) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Por BR: km, km de pista dupla (DUP), n de links e UFs; e km de EOD à parte."""
    malha: dict[str, dict[str, Any]] = {}
    km_eod: dict[str, float] = {}
    for br in brs:
        sub = gdf_mantidas[gdf_mantidas["vl_br"] == br]
        km = sub.geometry.length / 1000.0
        leg = sub["sg_legenda"].astype(str).str.strip()
        malha[br] = {
            "km": float(km.sum()),
            "km_dup": float(km[leg == "DUP"].sum()),
            "n_links": int(len(sub)),
            "ufs": {str(u) for u in sub["sg_uf"].dropna().unique()},
        }
        km_eod[br] = float(km[leg == "EOD"].sum())
    return malha, km_eod


def ler_vmda_pares(caminho_zip: pathlib.Path | str, brs: Sequence[str] = BRS_ALVO) -> dict[str, list[tuple[float, float]]]:
    """Pares (vmda_total, extensao) por BR da camada VGeo 2024 (Federal, Rodovia, vmda>0)."""
    import pyogrio

    uri = f"/vsizip/{pathlib.Path(caminho_zip).resolve()}/{VGEO_URI_INTERNO}"
    lista = ",".join(f"'{b}'" for b in brs)
    df = pyogrio.read_dataframe(
        uri,
        read_geometry=False,
        columns=["codigo_br", "extensao", "jurisdicao", "tipo_link", "vmda_total"],
        where=f"codigo_br IN ({lista})",
    )
    df = df[(df["jurisdicao"] == "Federal") & (df["tipo_link"] == "Rodovia") & (df["vmda_total"] > 0)]
    out: dict[str, list[tuple[float, float]]] = {b: [] for b in brs}
    for br, vm, ext in zip(df["codigo_br"].astype(str).str.zfill(3), df["vmda_total"], df["extensao"]):
        if br in out:
            out[br].append((float(vm), float(ext)))
    return out


def _sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def executar(
    saida_dir: pathlib.Path | str | None = None,
    caminho_benchmark: pathlib.Path | str | None = None,
    caminho_snv: pathlib.Path | str = DEFAULT_SNV_GEOJSON,
    caminho_vgeo_zip: pathlib.Path | str = DEFAULT_VGEO_ZIP,
    caminho_pracas: pathlib.Path | str = ppc.DEFAULT_CASAMENTO_PRACA_CSV,
    caminho_pracas_artesp: pathlib.Path | str | None = ppc.DEFAULT_CASAMENTO_ARTESP_CSV,
    caminho_pontos_2024: pathlib.Path | str | None = None,
    caminho_pontos_2025_nt: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Gera `corredores_resumo.csv` (+ .prov.json) em `saida_dir` (padrão: resultados_dir())."""
    res_dir = pathlib.Path(saida_dir) if saida_dir else pnct_resultados_dir()
    res_dir.mkdir(parents=True, exist_ok=True)
    cl = eh_cl_dnit(pnct_linhagem())
    brs = tuple(pnct_brs_alvo())
    if cl:
        # cl_dnit: malha = links VGeo das 10 BRs da Decisão 0/B; alvos = funil da Decisão 5.
        caminho_snv = caminho_vgeo_zip
        if caminho_benchmark is None:
            caminho_benchmark = res_dir / "fontes_continua_janelas.csv"
        alvos, links_2024 = cld.carregar_alvos(
            ROOT / "bases" / "pnct-vmda" / "resultados" / "pnct_postos_casamento.csv",
            fontes_csv=pathlib.Path(caminho_benchmark),
            res_dir=res_dir,
        )
        import pyogrio

        uri_vgeo = f"/vsizip/{pathlib.Path(caminho_vgeo_zip).resolve()}/{VGEO_URI_INTERNO}"
        df_vgeo = pyogrio.read_dataframe(
            uri_vgeo,
            read_geometry=False,
            columns=["id_pnct", "superficie", "vmda_total"],
        )
        map_sup = dict(zip(df_vgeo["id_pnct"].astype(str), df_vgeo["superficie"].astype(str).str.strip()))
        map_vmda = dict(zip(df_vgeo["id_pnct"].astype(str), df_vgeo["vmda_total"]))

        for lk in links_2024:
            lk_id = str(lk["id_pnct"])
            lk["superficie"] = map_sup.get(lk_id, "")
            lk["vmda_total"] = map_vmda.get(lk_id, 0.0)

        malha: dict[str, dict[str, Any]] = {}
        vmda: dict[str, list[tuple[float, float]]] = {b: [] for b in brs}
        km_eod: dict[str, float] = {b: 0.0 for b in brs}

        for br in brs:
            # Regra A: links pertencentes ao corredor da BR (sem Conector)
            c_links = [
                lk for lk in links_2024
                if str(lk.get("classifica", "")).strip() != "Conector"
                and br in str(lk.get("corredores", "")).split(";")
            ]
            km_tot = sum(lk["geometry"].length / 1000.0 for lk in c_links)
            km_dup = sum(lk["geometry"].length / 1000.0 for lk in c_links if lk.get("superficie") == "DUP")
            km_est = sum(
                lk["geometry"].length / 1000.0
                for lk in c_links
                if str(lk.get("codigo_br") or lk.get("br") or "").strip().zfill(3) == br
                and str(lk.get("jurisdicao", "")).strip() == "Estadual"
            )
            km_coinc = sum(
                lk["geometry"].length / 1000.0
                for lk in c_links
                if str(lk.get("codigo_br") or lk.get("br") or "").strip().zfill(3) != br
            )
            ufs = {str(lk.get("uf", "")).strip() for lk in c_links if str(lk.get("uf", "")).strip()}
            malha[br] = {
                "km": km_tot,
                "km_dup": km_dup,
                "km_est": km_est,
                "km_coinc": km_coinc,
                "n_links": len(c_links),
                "ufs": ufs,
            }
            for lk in c_links:
                v = lk.get("vmda_total")
                if v is not None and str(v) != "nan" and float(v) > 0:
                    vmda[br].append((float(v), lk["geometry"].length / 1000.0))

        p24_path = pathlib.Path(caminho_pontos_2024) if caminho_pontos_2024 else res_dir / "pontos_contagem_2024.csv"
        p25_path = pathlib.Path(caminho_pontos_2025_nt) if caminho_pontos_2025_nt else res_dir / "pontos_contagem_2025_nt.csv"

        with open(p24_path, encoding="utf-8") as f:
            p24_rows = list(csv.DictReader(f))
        with open(p25_path, encoding="utf-8") as f:
            p25_rows = list(csv.DictReader(f))

        tr24 = contar_treino(p24_rows, brs=brs)
        tr25 = contar_treino(p25_rows, brs=brs)

        a24 = cld.contar_por(alvos["2024"], "br")
        a25 = cld.contar_por(alvos["2025_nt"], "br")
        ranking = cld.ler_ranking("2024")

        # União dos links dos 10 corredores (sem conector, deduplicados - Decisão B)
        sel_uniao = cld.links_malha(links_2024, brs)
        km_uniao = sum(lk["geometry"].length / 1000.0 for lk in sel_uniao)
        km_dup_uniao = sum(lk["geometry"].length / 1000.0 for lk in sel_uniao if lk.get("superficie") == "DUP")
        km_est_uniao = sum(
            lk["geometry"].length / 1000.0
            for lk in sel_uniao
            if str(lk.get("jurisdicao", "")).strip() == "Estadual"
            and any(str(lk.get("codigo_br") or lk.get("br") or "").strip().zfill(3) == b for b in brs)
        )
        km_coinc_uniao = sum(
            lk["geometry"].length / 1000.0
            for lk in sel_uniao
            if str(lk.get("codigo_br") or lk.get("br") or "").strip().zfill(3) not in brs
            or len({b for b in str(lk.get("corredores", "")).split(";") if b in brs}) > 1
        )
        vmda_uniao = [
            (float(lk["vmda_total"]), lk["geometry"].length / 1000.0)
            for lk in sel_uniao
            if lk.get("vmda_total") and str(lk["vmda_total"]) != "nan" and float(lk["vmda_total"]) > 0
        ]
        tr24_tot = tr24.get("TOTAL", {})
        tr25_tot = tr25.get("TOTAL", {})

        totais_uniao = {
            "km": km_uniao,
            "km_coinc": km_coinc_uniao,
            "km_est": km_est_uniao,
            "km_dup": km_dup_uniao,
            "n_links": len(sel_uniao),
            "alvos_24": len(alvos["2024"]),
            "alvos_25": len(alvos["2025_nt"]),
            "tr24_tot": tr24_tot.get("total", 0),
            "tr24_cont": tr24_tot.get("pnct_continua", 0),
            "tr24_cob": tr24_tot.get("pnct_cobertura", 0),
            "tr24_antt": tr24_tot.get("antt", 0),
            "tr24_artesp": tr24_tot.get("artesp", 0),
            "tr25_tot": tr25_tot.get("total", 0),
            "vmda_pares": vmda_uniao,
        }

        linhas = montar_linhas_cl_dnit(
            malha=malha,
            alvos_2024=a24,
            alvos_2025_nt=a25,
            treino_2024=tr24,
            treino_2025_nt=tr25,
            vmda_pares=vmda,
            ranking=ranking,
            brs=brs,
            totais_uniao=totais_uniao,
        )
        colunas = COLUNAS_CSV_CL_DNIT
    else:
        if caminho_benchmark is None:
            caminho_benchmark = pnct_resultados_dir() / "kriging_benchmark_justo.csv"
        with open(caminho_benchmark, encoding="utf-8") as f:
            linhas_bench = list(csv.DictReader(f))
        gdf = carregar_malha_mantida(caminho_snv)
        malha, km_eod = resumir_malha(gdf, brs)
        pr = ppc.preparar_pracas_contexto(
            gdf,
            brs,
            caminho_pracas,
            caminho_cadastro_csv=ppc.DEFAULT_CADASTRO_CSV,
            caminho_cadastro_kmz=ppc.DEFAULT_CADASTRO_KMZ,
            caminho_csv_artesp=caminho_pracas_artesp,
        )
        n_antt = {r["br"]: r["n_entram_antt"] for r in pr["resumo_por_br"]}
        n_artesp = {r["br"]: r["n_entram_artesp"] for r in pr["resumo_por_br"]}
        vmda = ler_vmda_pares(caminho_vgeo_zip, brs)

        p24 = contar_postos(linhas_bench, ANOS_POSTOS[0])
        p25 = contar_postos(linhas_bench, ANOS_POSTOS[1])
        linhas = montar_linhas(malha, p24, p25, n_antt, n_artesp, vmda, brs)
        colunas = COLUNAS_CSV

    p = res_dir / "corredores_resumo.csv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)
    sha = _sha(p)

    if cl:
        prov = {
            "script": "bin/pnct_corredores_tabela.py",
            "gerado_em": datetime.now(timezone.utc).isoformat(),
            "linhagem": pnct_linhagem(),
            "nota": (
                "Na linhagem cl_dnit, praças de pedágio ANTT e ARTESP entram como pontos de treino "
                "selecionados, e os alvos são postos contínuos contados em n_treino_pnct_continua. "
                "As linhas por BR somam mais que o TOTAL porque trechos coincidentes pertencem a mais de um corredor."
            ),
            "definicoes": {
                "km": "comprimento dos links da rodovia na rede VGeo 2024 sem Conector (EPSG:5880), incluindo trechos coincidentes e estaduais (Regra A')",
                "km_coincidente": "extensao dos trechos pertencentes ao corredor por coincidencia no SNV (codigo_br != BR do corredor)",
                "km_estadual": "extensao dos trechos da mesma rodovia sob jurisdicao estadual (codigo_br == BR e jurisdicao == 'Estadual')",
                "pista_dupla": "soma da extensao dos links do corredor com superficie == 'DUP' (VGeo 2024); EOD nao conta",
                "alvos": "alvos do funil da Decisao 5 (>= 240 dias, 1 por link, snap <= 50 m, componente principal), 2024 e 2025_nt (postos continuos; estao contados em n_treino_pnct_continua)",
                "treino": "pontos selecionados (selecionado_primaria == 1) em pontos_contagem_<ano>.csv cuja coluna corredores contem a BR (Regra A'); alvos estao contados em n_treino_pnct_continua",
                "densidade": "n_treino_2024 / km * 1000",
                "vmda_oficial": "VGeo 2024 dos links do corredor com vmda_total > 0, ponderado pela extensao do link VGeo",
                "veiculos_km": "soma de vmda_total x extensao dos links do corredor com vmda > 0 (corredores_ranking_veic_km.csv, 2024)",
                "posicao_ranking_veic_km": "posicao da BR no ranking nacional de veiculos-km de 2024 (Decisao 0 / B)",
                "total": "linha TOTAL sem dupla contagem: extensao, links, pontos e alvos distintos sobre a uniao dos 10 corredores; as linhas por BR somam mais que o TOTAL porque trechos coincidentes pertencem a mais de um corredor",
            },
            "km_eod_por_br": {k: round(v, 1) for k, v in km_eod.items()},
            "brs": list(brs),
            "entradas": {
                "benchmark": str(caminho_benchmark),
                "snv": str(caminho_snv),
                "vgeo_zip": str(caminho_vgeo_zip),
                "ranking": str(res_dir / cld.ARQ_RANKING),
                "pontos_contagem_2024": str(p24_path),
                "pontos_contagem_2025_nt": str(p25_path),
                "alvos_projetados_2024": str(res_dir / "alvos_projetados_2024.csv"),
                "alvos_projetados_2025_nt": str(res_dir / "alvos_projetados_2025_nt.csv"),
            },
            "treino_resumo_2024": {
                "total": tr24_tot.get("total", 0),
                "pnct_continua": tr24_tot.get("pnct_continua", 0),
                "pnct_cobertura": tr24_tot.get("pnct_cobertura", 0),
                "antt": tr24_tot.get("antt", 0),
                "artesp": tr24_tot.get("artesp", 0),
            },
            "treino_resumo_2025_nt": {
                "total": tr25_tot.get("total", 0),
            },
            "csv_sha256": sha,
            "sha256": sha,
            "linhas": len(linhas),
        }
    else:
        prov = {
            "script": "bin/pnct_corredores_tabela.py",
            "gerado_em": datetime.now(timezone.utc).isoformat(),
            "linhagem": pnct_linhagem(),
            "nota": ppc.NOTA_CONTEXTO,
            "definicoes": {
                "km": "comprimento da geometria da malha SNV 202507A deduplicada (EPSG:5880)",
                "pista_dupla": "sg_legenda == 'DUP'; EOD nao somada (ver km_eod_por_br)",
                "postos": f"recorte {RECORTE}, esquema loocv, tipo continua, ano_base 2024 e 2025_nt",
                "densidade": "(n_postos_2024 + n_pracas) por 1.000 km; n_pracas = n_pracas_antt + n_pracas_artesp",
                "vmda_oficial": "VGeo 2024, Federal/Rodovia/vmda_total>0, ponderado pela extensao do link VGeo",
            },
            "km_eod_por_br": {k: round(v, 1) for k, v in km_eod.items()},
            "brs": list(brs),
            "entradas": {
                "benchmark": str(caminho_benchmark),
                "snv": str(caminho_snv),
                "vgeo_zip": str(caminho_vgeo_zip),
                "casamento_praca_2024_antt": str(caminho_pracas),
                "casamento_praca_2024_artesp": pr.get("artesp"),
            },
            "pracas": {
                "entram": len(pr["entram"]),
                "entram_antt": sum(n_antt.values()),
                "entram_artesp": sum(n_artesp.values()),
                "fora": len(pr["fora"]),
                "duplicatas": len(pr["duplicatas"]),
            },
            "csv_sha256": sha,
            "sha256": sha,
            "linhas": len(linhas),
        }
    p.with_suffix(".prov.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tabela dos corredores do PNCT-VMDa (corredores_resumo.csv).")
    ap.add_argument("--saida", type=pathlib.Path, default=None,
                    help="diretório de saída (padrão: resultados_dir() da linhagem ativa)")
    ap.add_argument("--benchmark", type=pathlib.Path, default=None)
    ap.add_argument("--snv", type=pathlib.Path, default=DEFAULT_SNV_GEOJSON)
    ap.add_argument("--vgeo-zip", type=pathlib.Path, default=DEFAULT_VGEO_ZIP)
    ap.add_argument("--pracas", type=pathlib.Path, default=ppc.DEFAULT_CASAMENTO_PRACA_CSV)
    ap.add_argument("--pracas-artesp", type=pathlib.Path, default=ppc.DEFAULT_CASAMENTO_ARTESP_CSV)
    ap.add_argument("--pontos-2024", type=pathlib.Path, default=None)
    ap.add_argument("--pontos-2025-nt", type=pathlib.Path, default=None)
    a = ap.parse_args(argv)
    executar(a.saida, a.benchmark, a.snv, a.vgeo_zip, a.pracas, a.pracas_artesp, a.pontos_2024, a.pontos_2025_nt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
