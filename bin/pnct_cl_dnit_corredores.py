#!/usr/bin/env python3
"""Ranking de corredores por veículos-km na camada VGeo (Passo 2, Decisão 0 do plano cl_dnit).

Os 10 corredores da linhagem `cl_dnit` são as 10 rodovias federais com maior volume
de tráfego em veículos-km no VMDa oficial de 2024: soma de `vmda_total × extensão`
dos links da camada `raw/pnct-vmda/vmda_modelagem_2024.zip` com
`jurisdicao == 'Federal'`, `classifica != 'Conector'` e `vmda_total > 0`, por BR
(`codigo_br`, 3 dígitos), extensão medida em EPSG:5880.

Guarda dura (Decisão 0 / B'): o script FALHA (exit != 0) se o top 10 de 2024 não for
exatamente {040, 050, 101, 116, 153, 163, 262, 364, 376, 381} — conjunto medido
quando da decisão do autor e travado em `pnct_caminhos.BRS_CL_DNIT`. Mudança da
fonte que altere esse conjunto é sinal de dado novo, não de recalcular silencioso.

Saída em `bases/pnct-vmda/resultados/cl_dnit/` (com `.prov.json` vizinho):
  - `corredores_ranking_veic_km.csv`: todas as BRs, por ano da camada
    (2024 e 2025): km, veículos-km, VMDa ponderado e posição.

Topo stdlib-only (pyogrio/shapely importados de forma lazy dentro de `ler_links`).
Uso: ~/.venvs/geo/bin/python bin/pnct_cl_dnit_corredores.py
"""
from __future__ import annotations

import csv
import pathlib
import sys
from collections.abc import Mapping, Sequence
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.antt_pedagio_apuracao import calcular_sha256, obter_git_commit, salvar_csv_e_prov
from bin.pnct_caminhos import (
    BRS_CL_DNIT,
    GEOJSON_NACIONAL,
    brs_do_link,
    carregar_mapa_snv_coinc,
)

RAW_VMDA_DIR = ROOT / "raw" / "pnct-vmda"
RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"
SCRIPT_RELATIVO = "bin/pnct_cl_dnit_corredores.py"

# Caminho do .shp dentro de cada zip da camada VGeo (estruturas medidas em 2026-11)
URI_SHP_POR_ANO: dict[int, str] = {
    2024: "(Camada VGeo) VMDa - Modelagem 2024/(Camada VGeo) VMDa - Modelagem 2024.shp",
    2025: "VMDa - Modelagem 2025/VMDa - Modelagem 2025.shp",
}
ANOS = (2024, 2025)

COLUNAS = ("ano", "br", "km", "veiculos_km", "vmda_ponderado", "posicao")


def carregar_brs_validas(
    caminho_snv: pathlib.Path | str = GEOJSON_NACIONAL,
    links_vgeo: Sequence[Mapping[str, Any]] | None = None,
) -> set[str]:
    """Conjunto de BRs federais válidas no território nacional (SNV + VGeo Federal)."""
    import pyogrio

    df = pyogrio.read_dataframe(caminho_snv, read_geometry=False, columns=["vl_br"])
    snv_brs = {str(b).strip().zfill(3) for b in df["vl_br"].dropna() if str(b).strip()}
    if links_vgeo:
        for lk in links_vgeo:
            if str(lk.get("jurisdicao", "")).strip() == "Federal":
                b = str(lk.get("codigo_br") or lk.get("br") or "").strip()
                if b and b not in ("None", "nan"):
                    snv_brs.add(b.zfill(3))
    return snv_brs


def calcular_ranking(
    links: Sequence[Mapping[str, Any]],
    snv_map: Mapping[str, str] | None = None,
    brs_validas: Sequence[str] | set[str] | None = None,
) -> list[dict[str, str]]:
    """Ranking de veículos-km por BR a partir de links com pertinência ao corredor (Decisão A e B).

    Pertinência A' (bin.pnct_caminhos.brs_do_link): link sem Conector pertence à BR X se
    (1) jurisdicao == 'Federal' e codigo_br == X;
    (1b) codigo_snv começa por XB (BR delegada);
    (2) codigo_snv casa com vl_codigo do SNV cujo ds_coinc contém código XB... (coincidência no SNV).
    Veículos-km = soma de vmda_total * extensao_km para vmda_total > 0.
    """
    soma: dict[str, dict[str, float]] = {}
    validas_set = set(brs_validas) if brs_validas is not None else None

    for lk in links:
        if str(lk.get("classifica", "")).strip() == "Conector":
            continue
        vmda = lk.get("vmda_total")
        if vmda is None or str(vmda) == "nan":
            continue
        vmda_f = float(vmda)
        if vmda_f <= 0:
            continue
        ext_km = float(lk.get("extensao_km", 0.0))
        if ext_km <= 0:
            continue

        brs = brs_do_link(lk, snv_map=snv_map)
        for br in brs:
            if validas_set is not None and br not in validas_set:
                continue
            acc = soma.setdefault(br, {"km": 0.0, "veiculos_km": 0.0})
            acc["km"] += ext_km
            acc["veiculos_km"] += vmda_f * ext_km

    ordenadas = sorted(soma.items(), key=lambda item: (-item[1]["veiculos_km"], item[0]))
    linhas: list[dict[str, str]] = []
    for pos, (br, acc) in enumerate(ordenadas, start=1):
        vmda_pond = acc["veiculos_km"] / acc["km"] if acc["km"] > 0 else 0.0
        linhas.append({
            "br": br,
            "km": f"{acc['km']:.3f}",
            "veiculos_km": f"{acc['veiculos_km']:.1f}",
            "vmda_ponderado": f"{vmda_pond:.2f}",
            "posicao": str(pos),
        })
    return linhas


def top10(ranking: Sequence[Mapping[str, Any]]) -> list[str]:
    """As 10 BRs de melhor posição no ranking (empate de posição impossível: BR é chave)."""
    return [str(r["br"]) for r in ranking[:10]]


def validar_top10(top10_medido: Sequence[str], esperado: Sequence[str] = BRS_CL_DNIT) -> None:
    """Guarda dura da Decisão 0 / B': falha se o top 10 divergir do conjunto travado."""
    if set(top10_medido) != set(esperado):
        raise SystemExit(
            "ERRO DURO: top 10 de veículos-km de 2024 diverge do conjunto da Decisão B'.\n"
            f"  medido : {sorted(top10_medido)}\n"
            f"  travado: {sorted(esperado)}\n"
            "A lista mudou — o autor decide antes de seguir (não trocar o conjunto sozinho)."
        )


def ler_links(ano: int, raw_dir: pathlib.Path = RAW_VMDA_DIR) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Lê a camada VGeo do ano e devolve (links com br/jurisdicao/classifica/vmda/extensão, info de proveniência).

    A extensão é medida da geometria reprojetada em EPSG:5880 (Decisão 0: "extensão
    em EPSG:5880"); a coluna `extensao` da camada vai junto por diagnóstico no prov.
    Links federais elegíveis (Federal, não Conector, vmda_total > 0) sem codigo_br
    ficam fora de toda BR (contados no prov: `elegiveis_sem_br`) — não têm onde entrar.
    """
    import pyogrio

    zip_path = raw_dir / f"vmda_modelagem_{ano}.zip"
    if not zip_path.exists():
        raise SystemExit(f"ERRO DURO: {zip_path} ausente — conferia bases/pnct-vmda/FONTE.md")
    uri = f"/vsizip/{zip_path.resolve()}/{URI_SHP_POR_ANO[ano]}"
    gdf = pyogrio.read_dataframe(uri).to_crs(epsg=5880)

    links: list[dict[str, Any]] = []
    sem_br_elegiveis = 0
    maior_divergencia_extensao = 0.0
    for _, row in gdf.iterrows():
        br_raw = row.get("codigo_br")
        br = str(br_raw).strip().zfill(3) if br_raw is not None and str(br_raw).strip() not in ("", "None", "nan") else ""
        raw_snv = row.get("codigo_snv")
        codigo_snv = (
            str(raw_snv).strip()
            if raw_snv is not None and str(raw_snv).strip() not in ("", "None", "nan")
            else ""
        )
        jurisdicao = "" if row.get("jurisdicao") is None else str(row["jurisdicao"]).strip()
        classifica = "" if row.get("classifica") is None else str(row["classifica"]).strip()
        vmda = row.get("vmda_total")
        vmda_f = float(vmda) if vmda is not None and str(vmda) != "nan" else None
        geom = row.geometry
        ext_km = geom.length / 1000.0 if geom is not None and not geom.is_empty else 0.0
        ext_col = row.get("extensao")
        ext_col_f = float(ext_col) if ext_col is not None and str(ext_col) != "nan" else None
        if ext_col_f is not None and ext_col_f > 0:
            maior_divergencia_extensao = max(maior_divergencia_extensao, abs(ext_km - ext_col_f) / ext_col_f)
        if jurisdicao == "Federal" and classifica != "Conector" and vmda_f is not None and vmda_f > 0 and not br:
            sem_br_elegiveis += 1
        links.append({
            "id_pnct": str(row.get("id_pnct")),
            "codigo_br": br,
            "br": br,
            "codigo_snv": codigo_snv,
            "jurisdicao": jurisdicao,
            "classifica": classifica,
            "vmda_total": vmda_f,
            "extensao_km": ext_km,
        })
    if sem_br_elegiveis:
        print(
            f"AVISO: {sem_br_elegiveis} links federais elegíveis (Federal, não Conector, "
            f"vmda_total > 0) sem codigo_br na camada {ano} — ficam fora do ranking (registrados no prov)",
            file=sys.stderr,
        )
    prov = {
        "caminho": f"raw/pnct-vmda/vmda_modelagem_{ano}.zip",
        "sha256": calcular_sha256(zip_path),
        "links": len(links),
        "elegiveis_sem_br": sem_br_elegiveis,
        "maior_divergencia_relativa_extensao_coluna_vs_5880": round(maior_divergencia_extensao, 6),
    }
    return links, prov


def executar(
    raw_dir: pathlib.Path = RAW_VMDA_DIR,
    saida_dir: pathlib.Path = RESULTADOS_DIR,
    validar: bool = True,
) -> dict[str, Any]:
    linhas: list[dict[str, str]] = []
    provs: dict[str, Any] = {}
    tops: dict[int, list[str]] = {}
    snv_map = carregar_mapa_snv_coinc()

    todos_links: dict[int, list[dict[str, Any]]] = {}
    for ano in ANOS:
        links, prov = ler_links(ano, raw_dir)
        todos_links[ano] = links
        provs[f"camada_{ano}"] = prov

    brs_validas = carregar_brs_validas(links_vgeo=[lk for lks in todos_links.values() for lk in lks])

    for ano in ANOS:
        rk = calcular_ranking(todos_links[ano], snv_map=snv_map, brs_validas=brs_validas)
        tops[ano] = top10(rk)
        linhas.extend({"ano": str(ano), **r} for r in rk)

    linhas.sort(key=lambda r: (int(r["ano"]), int(r["posicao"])))
    saida_dir.mkdir(parents=True, exist_ok=True)
    salvar_csv_e_prov(
        saida_dir / "corredores_ranking_veic_km.csv",
        COLUNAS,
        linhas,
        {"camadas_vgeo": provs},
        {
            "criterio": "soma de vmda_total x extensao (EPSG:5880) dos links pertencentes ao corredor da BR (Decisao A' e B') com vmda_total > 0",
            "anos": list(ANOS),
            "top10_2024_travado": sorted(BRS_CL_DNIT),
            "top10_medido": {str(a): tops[a] for a in ANOS},
            "guarda_top10_2024": "falha se o top 10 de 2024 != conjunto da Decisao B'",
        },
        obter_git_commit(ROOT),
        SCRIPT_RELATIVO,
    )

    if validar:
        validar_top10(tops[2024])

    return {"tops": tops, "n_linhas": len(linhas)}


def main() -> int:
    r = executar()
    for ano, top in r["tops"].items():
        print(f"top 10 veículos-km {ano}: {', '.join(top)}")
    print(f"linhas gravadas (todas as BRs, dois anos): {r['n_linhas']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
