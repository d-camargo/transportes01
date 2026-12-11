"""Insumos da linhagem `cl_dnit` para o mapa e a tabela dos corredores (Passo 5 do plano cl_dnit).

Reusa, sem reimplementar, o que o Passo 2/3 já decidiu: a malha são os links federais da
camada VGeo (sem Conector) das 10 BRs da Decisão 0; os alvos são os do funil da Decisão 5
(`pnct_cl_dnit_pontos.etapas_funil_alvos` + componente principal, a mesma conta do
benchmark); os pontos de treino são os `selecionado_primaria == 1` de `pontos_contagem_<janela>.csv`.

Topo stdlib-only; geopandas/pyogrio/shapely são importados de forma lazy.
"""

from __future__ import annotations

import csv
import math
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

from bin import pnct_cl_dnit_pontos as pts
from bin.pnct_caminhos import (
    BRS_CL_DNIT,
    bloco_do_alvo,
    brs_do_link,
    resultados_dir,
)

JANELAS: tuple[str, ...] = ("2024", "2025_nt")
ARQ_RANKING: str = "corredores_ranking_veic_km.csv"

FONTES_TREINO: dict[str, str] = {
    "pnct_continua": "PNCT contínua",
    "pnct_cobertura": "PNCT cobertura",
    "antt": "praça ANTT",
    "artesp": "praça ARTESP",
}

# Classificação dos links da malha na Figura 1 (Decisões 2–4):
CLASSIFICA_NEUTRA: tuple[str, ...] = (
    "Não Simulável",
    "Não Pavimentada",
    "Travessia - Não Simulável",
)

LIMITES_GEH: dict[str, str] = {
    "A": "GEH < 5",
    "B": "5 ≤ GEH < 10",
    "C": "10 ≤ GEH < 12",
    "D": "GEH ≥ 12",
}

CLASSES_MALHA: tuple[tuple[str, str, str], ...] = (
    ("referencial_geh_a", "referencial", f"a) GEH A ({LIMITES_GEH['A']})"),
    ("referencial_geh_b", "referencial", f"b) GEH B ({LIMITES_GEH['B']})"),
    ("referencial_geh_c", "referencial", f"c) GEH C ({LIMITES_GEH['C']})"),
    ("referencial_geh_d", "referencial", f"d) GEH D ({LIMITES_GEH['D']})"),
    ("simulado", "simulado", 'Links simulados (classifica "-")'),
    ("demais", "neutro", "Demais links (não simulável, não pavimentada, travessia)"),
)

COLUNAS_CLASSES_MALHA: tuple[str, ...] = (
    "ano_base",
    "ordem",
    "grupo",
    "classe",
    "classifica",
    "faixa_geh",
    "limite_geh",
    "n_links",
    "km",
)


def classe_do_link(classifica: str, faixa: str | None = None) -> str:
    """Classifica um link da malha em uma das 6 classes de `CLASSES_MALHA` (Decisão 3).

    Levanta ValueError em quatro casos:
    - `classifica == "Conector"`;
    - `classifica == "Referencial"` sem faixa ou com faixa fora de A–D;
    - link não Referencial com faixa GEH preenchida;
    - qualquer `classifica` desconhecida.
    """
    cl = "" if classifica is None else str(classifica).strip()
    fx = "" if faixa is None else str(faixa).strip()

    if cl == "Conector":
        raise ValueError(f"Link Conector não entra na malha classificada: classifica={cl!r}")

    if cl == "Referencial":
        if not fx:
            raise ValueError(f"Link Referencial sem faixa GEH publicada: faixa={faixa!r}")
        if fx not in LIMITES_GEH:
            raise ValueError(f"Link Referencial com faixa GEH fora de A–D: faixa={fx!r}")
        return f"referencial_geh_{fx.lower()}"

    if cl == "-" or cl in CLASSIFICA_NEUTRA:
        if fx:
            raise ValueError(
                f"Link não Referencial ({cl!r}) não pode ter faixa GEH publicada: faixa={fx!r}"
            )
        return "simulado" if cl == "-" else "demais"

    raise ValueError(f"Classificação de link desconhecida: classifica={cl!r}")


def resumo_classes_malha(
    registros: Sequence[Mapping[str, Any]],
    ano_base: str | int,
) -> list[dict[str, str]]:
    """Agrega `{id_pnct, classifica, faixa_geh, km}` nas 6 classes + `malha_total` (Decisões 3 e 4)."""
    ano_str = str(ano_base).strip()
    contagem: dict[str, int] = {classe: 0 for classe, _, _ in CLASSES_MALHA}
    km_por_classe: dict[str, float] = {classe: 0.0 for classe, _, _ in CLASSES_MALHA}
    vistos: set[str] = set()
    n_total = 0
    km_total = 0.0

    for r in registros:
        id_raw = r["id_pnct"]
        id_key = "" if id_raw is None else str(id_raw).strip()
        if not id_key:
            raise ValueError(f"id_pnct vazio em resumo_classes_malha: {id_raw!r}")
        if id_key in vistos:
            raise ValueError(f"id_pnct duplicado em resumo_classes_malha: {id_key!r}")
        vistos.add(id_key)

        classe = classe_do_link(r["classifica"], r.get("faixa_geh"))
        km_val = float(r["km"])
        if not math.isfinite(km_val) or km_val < 0.0:
            raise ValueError(f"km inválido para id_pnct={id_key!r}: {r['km']!r}")

        contagem[classe] += 1
        km_por_classe[classe] += km_val
        n_total += 1
        km_total += km_val

    linhas: list[dict[str, str]] = []
    classifica_neutra_str = ";".join(CLASSIFICA_NEUTRA)
    for idx, (classe, grupo, _rotulo) in enumerate(CLASSES_MALHA, start=1):
        if grupo == "referencial":
            faixa = classe.rsplit("_", 1)[-1].upper()
            classifica_col = "Referencial"
            faixa_col = faixa
            limite_col = LIMITES_GEH[faixa]
        elif classe == "simulado":
            classifica_col = "-"
            faixa_col = ""
            limite_col = ""
        else:
            classifica_col = classifica_neutra_str
            faixa_col = ""
            limite_col = ""

        linhas.append(
            {
                "ano_base": ano_str,
                "ordem": str(idx),
                "grupo": grupo,
                "classe": classe,
                "classifica": classifica_col,
                "faixa_geh": faixa_col,
                "limite_geh": limite_col,
                "n_links": str(contagem[classe]),
                "km": f"{km_por_classe[classe]:.2f}",
            }
        )

    linhas.append(
        {
            "ano_base": ano_str,
            "ordem": str(len(CLASSES_MALHA) + 1),
            "grupo": "total",
            "classe": "malha_total",
            "classifica": "",
            "faixa_geh": "",
            "limite_geh": "",
            "n_links": str(n_total),
            "km": f"{km_total:.2f}",
        }
    )
    return linhas


def links_malha(links: Sequence[Mapping[str, Any]], brs: Sequence[str] = BRS_CL_DNIT) -> list[Mapping[str, Any]]:
    """Links (sem Conector) pertencentes aos corredores da linhagem (Regra A: federal, estadual ou coincidente)."""
    brs_set = set(brs)
    out: list[Mapping[str, Any]] = []
    for lk in links:
        if str(lk.get("classifica", "")).strip() == "Conector":
            continue
        corr = {b for b in str(lk.get("corredores", "")).split(";") if b}
        if not corr:
            corr = set(brs_do_link(lk))
        if corr.intersection(brs_set):
            out.append(lk)
    return out


def gdf_malha(links: Sequence[Mapping[str, Any]], brs: Sequence[str] = BRS_CL_DNIT) -> Any:
    """GeoDataFrame EPSG:5880 da malha (`vl_br`, `sg_uf`, `id_pnct`, `corredores`, `classifica`, geometria), como o SNV do mapa antigo."""
    import geopandas as gpd

    sel = links_malha(links, brs)
    vl_brs: list[str] = []
    for lk in sel:
        b = str(lk.get("codigo_br") or lk.get("br") or "").strip().zfill(3)
        if b in brs:
            vl_brs.append(b)
        else:
            b_alt = bloco_do_alvo(lk, brs_top10=brs)
            vl_brs.append(b_alt or (list(brs)[0]))

    return gpd.GeoDataFrame(
        {
            "vl_br": vl_brs,
            "sg_uf": [lk.get("uf", "") for lk in sel],
            "id_pnct": [lk["id_pnct"] for lk in sel],
            "corredores": [
                ";".join(b for b in str(lk.get("corredores", "")).split(";") if b)
                or ";".join(brs_do_link(lk))
                for lk in sel
            ],
            "classifica": [str(lk["classifica"]).strip() for lk in sel],
        },
        geometry=[lk["geometry"] for lk in sel],
        crs="EPSG:5880",
    )


def carregar_alvos(
    casamento_csv: pathlib.Path | str,
    raw_dir: pathlib.Path = pts.RAW_VMDA_DIR,
    fontes_csv: pathlib.Path | None = None,
    res_dir: pathlib.Path | None = None,
    camadas: Mapping[str, tuple[list[dict[str, Any]], Any]] | None = None,
) -> tuple[dict[str, list[dict[str, str]]], list[Mapping[str, Any]]]:
    """Alvos (Decisão 5) por janela e os links da camada 2024.

    Alvo = posto do funil final (≥ 240 dias, 1 por link, 10 BRs, snap ≤ 50 m, componente
    principal). Devolve {janela: [{id_posto, id_pnct, br, br_ficha, uf, lon, lat, dias}]} e os
    links 2024 (com geometria). Alvo fora do componente principal ou com snap > 50 m é erro duro,
    como no benchmark.
    """
    # Cache da Decisão 9b: alvos_projetados_<janela>.csv já traz os alvos do funil final (guardas
    # de componente principal e snap ≤ 50 m foram aplicadas na geração); não remonta a rede.
    fontes = pts._ler_csv(fontes_csv or (pts.RESULTADOS_DIR / "fontes_continua_janelas.csv"))
    casamento_rows = pts._ler_csv(pathlib.Path(casamento_csv))
    if camadas is None:
        camadas = {a: pts.ler_camada(a, raw_dir) for a in ("2024", "2025")}
    res = res_dir or resultados_dir("cl_dnit")
    saida: dict[str, list[dict[str, str]]] = {}
    for janela in JANELAS:
        ano = pts.JANELA_ANO_CAMADA[janela]
        links_por_id = {str(lk["id_pnct"]): lk for lk in camadas[ano][0]}
        casam = {
            r["id_posto"]: r for r in casamento_rows
            if r.get("ano_camada") == ano and r.get("tipo") == "continua"
        }
        dias = {r["id_posto"]: r.get("dias_validos") or "0" for r in fontes if r["janela"] == janela}
        alvos = []
        for e in pts._ler_csv(res / f"alvos_projetados_{janela}.csv"):
            if e.get("componente") != pts.COMP_PRINCIPAL or float(e["dist_snap_rede_m"]) > 50:
                raise ValueError(f"Guarda violada ({janela}): alvo {e['id_posto']} fora do principal ou com snap > 50 m")
            cas, lk = casam[e["id_posto"]], links_por_id[e["id_pnct"]]
            alvos.append({
                "ano_base": janela,
                "recorte": "principal_ge240",
                "id_posto": e["id_posto"],
                "id_pnct": e["id_pnct"],
                "br": str(e.get("br") or lk["br"]).strip().zfill(3),
                "br_ficha": str(cas.get("br", "")).strip(),
                "uf": lk["uf"],
                "lon": f"{float(cas['lon']):.6f}",
                "lat": f"{float(cas['lat']):.6f}",
                "dias": str(dias.get(e["id_posto"], "0")),
            })
        alvos.sort(key=lambda a: (int(a["br"]), int(a["id_pnct"])))
        saida[janela] = alvos
    return saida, camadas["2024"][0]


def pontos_treino(janela: str, resultados: pathlib.Path | None = None) -> list[dict[str, str]]:
    """Pontos selecionados da Decisão 3 (`selecionado_primaria == 1`) com coordenada."""
    caminho = (resultados or resultados_dir("cl_dnit")) / f"pontos_contagem_{janela}.csv"
    return [
        r for r in pts._ler_csv(caminho)
        if r.get("selecionado_primaria") == "1" and r.get("lon") and r.get("lat")
    ]


def treino_no_quadro(
    pontos: Sequence[Mapping[str, str]], caixa: tuple[float, float, float, float]
) -> list[Mapping[str, str]]:
    """Pontos com (lon, lat) dentro de (lon_min, lat_min, lon_max, lat_max)."""
    lon_min, lat_min, lon_max, lat_max = caixa
    return [
        p for p in pontos
        if lon_min <= float(p["lon"]) <= lon_max and lat_min <= float(p["lat"]) <= lat_max
    ]


def contar_por(itens: Sequence[Mapping[str, Any]], campo: str) -> dict[str, int]:
    """Contagem por valor de `campo`."""
    out: dict[str, int] = {}
    for it in itens:
        out[str(it[campo])] = out.get(str(it[campo]), 0) + 1
    return out


def ler_ranking(ano: str = "2024", caminho: pathlib.Path | None = None) -> dict[str, dict[str, str]]:
    """{br: linha} do ranking de veículos-km do ano (Decisão 0)."""
    p = caminho or (resultados_dir("cl_dnit") / ARQ_RANKING)
    return {r["br"]: r for r in pts._ler_csv(p) if r["ano"] == str(ano)}
