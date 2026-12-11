"""Resolução de caminhos, diretórios e despachadores por linhagem (Decisões 1, 2 e 3).

Centraliza a seleção entre a linhagem histórica ('legado'), a linhagem corrigida
('geometria_real') e a linhagem de rede existente nacional ('malha_existente')
do PNCT-VMDa, controlada pela variável de ambiente PNCT_LINHAGEM.

Módulo topo stdlib-only.
"""

from __future__ import annotations

import collections
import csv
import math
import os
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
PNCT_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda"
BASE_RESULTADOS_DIR: pathlib.Path = PNCT_DIR / "resultados"
BASE_GRAFICOS_DIR: pathlib.Path = PNCT_DIR / "graficos"

GEOJSON_CORREDORES: pathlib.Path = ROOT / "raw" / "geo-referencia" / "dnit_snv_corredores_202507a.geojson"
GEOJSON_NACIONAL: pathlib.Path = ROOT / "raw" / "geo-referencia" / "dnit_snv_nacional_202507a.geojson"

LINHAGENS_VALIDAS: tuple[str, ...] = (
    "legado",
    "geometria_real",
    "malha_existente",
    "malha_lacunas30",
    "malha_lacunas10",
    "cl_dnit",
    "cl_dnit_todos",
    "cl_dnit_postos",
)
LINHAGEM_PADRAO: str = "legado"
SUBDIR_GEOMETRIA_REAL: str = "geometria_real"
SUBDIR_MALHA_EXISTENTE: str = "malha_existente"
SUBDIR_MALHA_LACUNAS30: str = "malha_lacunas30"
SUBDIR_MALHA_LACUNAS10: str = "malha_lacunas10"
SUBDIR_CL_DNIT: str = "cl_dnit"
SUBDIR_CL_DNIT_TODOS: str = "cl_dnit_todos"
SUBDIR_CL_DNIT_POSTOS: str = "cl_dnit_postos"
LINHAGENS_CL_DNIT: tuple[str, ...] = ("cl_dnit", "cl_dnit_todos", "cl_dnit_postos")

# 10 BRs dos corredores históricos (linhagens congeladas; igual a
# bin/pnct_corredores_tabela.py::BRS_ALVO — a guarda de consistência está em
# tests/test_pnct_cl_dnit.py).
BRS_CORREDORES: tuple[str, ...] = ("050", "101", "116", "135", "153", "158", "163", "364", "376", "381")
# 10 BRs da linhagem cl_dnit (Decisões 0, B e B' do plano cl_dnit, 2026-11-06/07): as 10
# federais com maior volume em veículos-km no VMDa oficial de 2024 (regra A').
# Travadas também em bin/pnct_cl_dnit_corredores.py, que recalcula o ranking e
# falha se o top 10 medido divergir deste conjunto.
BRS_CL_DNIT: tuple[str, ...] = ("040", "050", "101", "116", "153", "163", "262", "364", "376", "381")
RANKING_TOP10_CL_DNIT: tuple[str, ...] = ("101", "116", "381", "364", "163", "153", "050", "040", "376", "262")


def eh_cl_dnit(linhagem_val: str | None = None) -> bool:
    """Retorna True se a linhagem é da família cl_dnit (rede VGeo do DNIT)."""
    lin = linhagem_val if linhagem_val is not None else linhagem()
    if lin not in LINHAGENS_VALIDAS:
        raise ValueError(
            f"Linhagem PNCT inválida: {lin!r}. Valores aceitos: {LINHAGENS_VALIDAS}"
        )
    return lin in LINHAGENS_CL_DNIT


def brs_alvo(linhagem_val: str | None = None) -> tuple[str, ...]:
    """As 10 BRs-alvo da linhagem (Decisão 0 do plano cl_dnit).

    Linhagens cl_dnit*: as 10 federais de maior veículos-km no VMDa 2024
    (BRS_CL_DNIT). Linhagens antigas: as 10 BRs dos corredores históricos
    (BRS_CORREDORES, congeladas).
    """
    lin = linhagem_val if linhagem_val is not None else linhagem()
    if lin not in LINHAGENS_VALIDAS:
        raise ValueError(
            f"Linhagem PNCT inválida: {lin!r}. Valores aceitos: {LINHAGENS_VALIDAS}"
        )
    return BRS_CL_DNIT if lin in LINHAGENS_CL_DNIT else BRS_CORREDORES


def linhagem() -> str:
    """Retorna a linhagem ativa obtida de PNCT_LINHAGEM ('legado' por padrão)."""
    val = os.environ.get("PNCT_LINHAGEM", "").strip()
    if not val:
        return LINHAGEM_PADRAO
    if val not in LINHAGENS_VALIDAS:
        raise ValueError(
            f"Linhagem PNCT inválida: {val!r}. Valores aceitos: {LINHAGENS_VALIDAS}"
        )
    return val


def eh_malha_nacional(linhagem_val: str | None = None) -> bool:
    """Retorna True se a linhagem utiliza a malha nacional (malha_existente, malha_lacunas30, malha_lacunas10)."""
    lin = linhagem_val if linhagem_val is not None else linhagem()
    if lin not in LINHAGENS_VALIDAS:
        raise ValueError(
            f"Linhagem PNCT inválida: {lin!r}. Valores aceitos: {LINHAGENS_VALIDAS}"
        )
    return lin in ("malha_existente", "malha_lacunas30", "malha_lacunas10")


def lacuna_pla_max_km(linhagem_val: str | None = None) -> float:
    """Retorna o limite em km para religamento de lacunas curtas de PLA (Decisões 1 e 2).

    0.0 para 'malha_existente'; 30.0 para 'malha_lacunas30'; 10.0 para 'malha_lacunas10'.
    Levanta ValueError para as demais linhagens ('legado', 'geometria_real').
    """
    lin = linhagem_val if linhagem_val is not None else linhagem()
    if lin == "malha_existente":
        return 0.0
    elif lin == "malha_lacunas30":
        return 30.0
    elif lin == "malha_lacunas10":
        return 10.0
    else:
        raise ValueError(
            f"Linhagem {lin!r} não utiliza regra de lacunas PLA. Válidas: ('malha_existente', 'malha_lacunas30', 'malha_lacunas10')"
        )


def resultados_dir(linhagem_val: str | None = None) -> pathlib.Path:
    """Retorna o diretório de resultados para a linhagem especificada ou ativa."""
    lin = linhagem_val if linhagem_val is not None else linhagem()
    if lin == "geometria_real":
        return BASE_RESULTADOS_DIR / SUBDIR_GEOMETRIA_REAL
    elif lin == "malha_existente":
        return BASE_RESULTADOS_DIR / SUBDIR_MALHA_EXISTENTE
    elif lin == "malha_lacunas30":
        return BASE_RESULTADOS_DIR / SUBDIR_MALHA_LACUNAS30
    elif lin == "malha_lacunas10":
        return BASE_RESULTADOS_DIR / SUBDIR_MALHA_LACUNAS10
    elif lin == "cl_dnit":
        return BASE_RESULTADOS_DIR / SUBDIR_CL_DNIT
    elif lin == "cl_dnit_todos":
        return BASE_RESULTADOS_DIR / SUBDIR_CL_DNIT_TODOS
    elif lin == "cl_dnit_postos":
        return BASE_RESULTADOS_DIR / SUBDIR_CL_DNIT_POSTOS
    elif lin == "legado":
        return BASE_RESULTADOS_DIR
    else:
        raise ValueError(
            f"Linhagem PNCT inválida: {lin!r}. Valores aceitos: {LINHAGENS_VALIDAS}"
        )


def graficos_dir(linhagem_val: str | None = None) -> pathlib.Path:
    """Retorna o diretório de gráficos para a linhagem especificada ou ativa."""
    lin = linhagem_val if linhagem_val is not None else linhagem()
    if lin == "geometria_real":
        return BASE_GRAFICOS_DIR / SUBDIR_GEOMETRIA_REAL
    elif lin == "malha_existente":
        return BASE_GRAFICOS_DIR / SUBDIR_MALHA_EXISTENTE
    elif lin == "malha_lacunas30":
        return BASE_GRAFICOS_DIR / SUBDIR_MALHA_LACUNAS30
    elif lin == "malha_lacunas10":
        return BASE_GRAFICOS_DIR / SUBDIR_MALHA_LACUNAS10
    elif lin == "cl_dnit":
        return BASE_GRAFICOS_DIR / SUBDIR_CL_DNIT
    elif lin == "cl_dnit_todos":
        return BASE_GRAFICOS_DIR / SUBDIR_CL_DNIT_TODOS
    elif lin == "cl_dnit_postos":
        return BASE_GRAFICOS_DIR / SUBDIR_CL_DNIT_POSTOS
    elif lin == "legado":
        return BASE_GRAFICOS_DIR
    else:
        raise ValueError(
            f"Linhagem PNCT inválida: {lin!r}. Valores aceitos: {LINHAGENS_VALIDAS}"
        )


def malha_geojson(linhagem_val: str | None = None) -> pathlib.Path:
    """Retorna o caminho do arquivo GeoJSON de malha para a linhagem (Decisão 2).

    - 'legado' e 'geometria_real': camada dos 10 corredores (dnit_snv_corredores_202507a.geojson).
    - 'malha_existente', 'malha_lacunas30', 'malha_lacunas10': camada federal nacional completa.
    - 'cl_dnit*' NÃO usa GeoJSON do SNV: o grafo é a rede VGeo do DNIT
      (raw/pnct-vmda/vmda_modelagem_<ano>.zip, sem Conector), montada por
      bin/pnct_cl_dnit_pontos.py.
    """
    lin = linhagem_val if linhagem_val is not None else linhagem()
    if eh_malha_nacional(lin):
        return GEOJSON_NACIONAL
    elif lin in ("legado", "geometria_real"):
        return GEOJSON_CORREDORES
    elif eh_cl_dnit(lin):
        raise ValueError(
            f"Linhagem {lin!r} usa a rede VGeo (vmda_modelagem_<ano>.zip), não o GeoJSON do SNV; "
            "o grafo é montado por bin/pnct_cl_dnit_pontos.py"
        )
    else:
        raise ValueError(
            f"Linhagem PNCT inválida: {lin!r}. Valores aceitos: {LINHAGENS_VALIDAS}"
        )


def tem_sup_est_co(val: Any) -> bool:
    """True quando sup_est_co registra rodovia física coincidente (PAV, DUP, EOD, EOP, IMP, LEN...)."""
    if val is None:
        return False
    if isinstance(val, float) and math.isnan(val):
        return False
    s = str(val).strip().lower()
    return s not in ("", "none", "nan", "null")


class ResultadoLacunas:
    """Resultado estruturado da regra de lacunas curtas de PLA (Decisão 2)."""

    def __init__(
        self,
        feicoes_religadas: list[Any],
        linhas_religadas: list[dict[str, Any]],
        linhas_resumo: list[dict[str, Any]],
        cadeias: list[dict[str, Any]],
    ) -> None:
        self.feicoes_religadas = feicoes_religadas
        self.linhas_religadas = linhas_religadas
        self.linhas_resumo = linhas_resumo
        self.cadeias = cadeias

    def __iter__(self):
        return iter(self.feicoes_religadas)

    def __len__(self) -> int:
        return len(self.feicoes_religadas)

    def __getitem__(self, idx: int) -> Any:
        return self.feicoes_religadas[idx]

    def __bool__(self) -> bool:
        return bool(self.feicoes_religadas)


def _obter_campo(f: Any, chave: str, default: Any = "") -> Any:
    """Extrai campo de dicionário, GeoJSON feature dict ou objeto com atributos."""
    if isinstance(f, dict):
        if chave in f:
            v = f[chave]
            if v is not None:
                return v
        if "properties" in f and isinstance(f["properties"], dict):
            props = f["properties"]
            if chave in props:
                v = props[chave]
                if v is not None:
                    return v
        return default
    return getattr(f, chave, default)


def _obter_geometria(f: Any) -> Any:
    """Extrai geometria Shapely de dicionário, GeoJSON feature dict ou objeto."""
    if hasattr(f, "geom_type"):
        return f
    if isinstance(f, dict):
        g = f.get("geometry") or f.get("geom")
        if g is None and "properties" in f and isinstance(f["properties"], dict):
            g = f["properties"].get("geometry") or f["properties"].get("geom")
        return g
    return getattr(f, "geometry", getattr(f, "geom", None))


def lacunas_pla(
    feicoes: Any,
    max_km: float,
) -> ResultadoLacunas:
    """Identifica e religa cadeias de lacunas curtas de PLA na rede (Decisão 2).

    Regras:
    - candidatos = feições que a regra atual remove (ds_superfi == 'PLA' e not tem_sup_est_co);
    - mantidas = feições mantidas pela regra atual (ds_superfi != 'PLA' ou tem_sup_est_co);
    - cadeias = componentes conexos dos candidatos (distância entre geometrias <= 1 m);
    - pontas da cadeia = extremidades (grau 1) do linemerge da cadeia;
    - a cadeia é religada se soma das extensões <= max_km E ao menos duas pontas distintas
      (a > 50 m uma da outra) estão a <= 50 m de alguma feição mantida pela regra atual (tol=50m);
    - demais continuam removidas. Geometria em EPSG:5880.
    """
    try:
        from shapely.geometry import Point
        from shapely.ops import linemerge
        from shapely.strtree import STRtree
    except ImportError as exc:
        raise ImportError(
            "lacunas_pla requer shapely: rode com o interpretador do venv "
            "(~/.venvs/geo/bin/python). O repo nao injeta site-packages do "
            "venv no interpretador corrente (regra do AGENTS.md)."
        ) from exc

    # Normalizar feicoes para lista
    if hasattr(feicoes, "iterrows"):
        lista_feicoes = [row.to_dict() for _, row in feicoes.iterrows()]
    else:
        lista_feicoes = list(feicoes)

    # 1. Separar candidatos e mantidas
    idx_mantidas: list[int] = []
    idx_candidatos: list[int] = []
    geoms_mantidas: list[Any] = []
    geoms_candidatos: list[Any] = []

    for idx, f in enumerate(lista_feicoes):
        sup = str(_obter_campo(f, "ds_superfi") or "").strip().upper()
        co = _obter_campo(f, "sup_est_co")
        geom = _obter_geometria(f)

        if sup == "PLA" and not tem_sup_est_co(co):
            idx_candidatos.append(idx)
            geoms_candidatos.append(geom)
        else:
            idx_mantidas.append(idx)
            if geom is not None and not geom.is_empty:
                geoms_mantidas.append(geom)

    faixas_base = {
        "<= 10 km": {"rel_cad": 0, "rel_km": 0.0, "rem_cad": 0, "rem_km": 0.0},
        "10-30 km": {"rel_cad": 0, "rel_km": 0.0, "rem_cad": 0, "rem_km": 0.0},
        "> 30 km": {"rel_cad": 0, "rel_km": 0.0, "rem_cad": 0, "rem_km": 0.0},
    }

    if not idx_candidatos:
        linhas_resumo = [
            {"faixa_km": k, "cadeias_religadas": 0, "km_religados": "0.000", "cadeias_removidas": 0, "km_removidos": "0.000", "total_cadeias": 0, "total_km": "0.000"}
            for k in ["<= 10 km", "10-30 km", "> 30 km", "total"]
        ]
        return ResultadoLacunas([], [], linhas_resumo, [])

    # 2. Componentes conexos dos candidatos (cadeias)
    # Duas feições na mesma cadeia se a distância entre geometrias <= 1 m
    n_cand = len(idx_candidatos)
    tree_cand = STRtree(geoms_candidatos)
    adj: dict[int, list[int]] = collections.defaultdict(list)

    for i, geom in enumerate(geoms_candidatos):
        if geom is None or geom.is_empty:
            continue
        indices = tree_cand.query(geom.buffer(1.0))
        for j in indices:
            if i < j:
                geom_j = geoms_candidatos[j]
                if geom_j is not None and not geom_j.is_empty and geom.distance(geom_j) <= 1.0:
                    adj[i].append(j)
                    adj[j].append(i)

    visitado = [False] * n_cand
    cadeias_locais: list[list[int]] = []
    for i in range(n_cand):
        if not visitado[i]:
            comp: list[int] = []
            queue = [i]
            visitado[i] = True
            while queue:
                u = queue.pop(0)
                comp.append(u)
                for v in adj[u]:
                    if not visitado[v]:
                        visitado[v] = True
                        queue.append(v)
            cadeias_locais.append(comp)

    # 3. Árvore espacial das feições mantidas
    tree_mantidas = STRtree(geoms_mantidas) if geoms_mantidas else None

    # 4. Avaliar cada cadeia
    cadeias_info: list[dict[str, Any]] = []
    feicoes_religadas: list[Any] = []
    linhas_religadas: list[dict[str, Any]] = []
    faixas = {k: dict(v) for k, v in faixas_base.items()}

    cadeias_locais.sort(key=lambda c_idx: idx_candidatos[c_idx[0]])

    cad_rel_id = 0
    for comp in cadeias_locais:
        comp_geoms = [geoms_candidatos[c] for c in comp if geoms_candidatos[c] is not None and not geoms_candidatos[c].is_empty]
        km_cadeia = sum(g.length / 1000.0 for g in comp_geoms)

        linestrings = []
        for g in comp_geoms:
            if g.geom_type == "LineString":
                linestrings.append(g)
            elif g.geom_type == "MultiLineString":
                linestrings.extend(g.geoms)
            elif hasattr(g, "geoms"):
                for subg in g.geoms:
                    if subg.geom_type == "LineString":
                        linestrings.append(subg)

        pontas: list[Any] = []
        if linestrings:
            merged = linemerge(linestrings)
            lines = merged.geoms if hasattr(merged, "geoms") else [merged]

            pontos_contagem: dict[tuple[float, float], int] = collections.defaultdict(int)
            for line in lines:
                if line is None or line.is_empty or len(line.coords) < 2:
                    continue
                p_start = line.coords[0]
                p_end = line.coords[-1]
                if p_start == p_end:
                    continue
                k_start = (round(p_start[0], 3), round(p_start[1], 3))
                k_end = (round(p_end[0], 3), round(p_end[1], 3))
                pontos_contagem[k_start] += 1
                pontos_contagem[k_end] += 1

            pontas = [Point(k[0], k[1]) for k, grau in pontos_contagem.items() if grau == 1]

        pontas_ligadas: list[Any] = []
        if tree_mantidas is not None:
            for p in pontas:
                idx_near = tree_mantidas.nearest(p)
                if geoms_mantidas[idx_near].distance(p) <= 50.0:
                    pontas_ligadas.append(p)

        tem_duas_distintas = False
        if len(pontas_ligadas) >= 2:
            for i1 in range(len(pontas_ligadas)):
                for i2 in range(i1 + 1, len(pontas_ligadas)):
                    if pontas_ligadas[i1].distance(pontas_ligadas[i2]) > 50.0:
                        tem_duas_distintas = True
                        break
                if tem_duas_distintas:
                    break

        religar = (km_cadeia <= max_km + 1e-6) and tem_duas_distintas

        if km_cadeia <= 10.0 + 1e-6:
            nome_faixa = "<= 10 km"
        elif km_cadeia <= 30.0 + 1e-6:
            nome_faixa = "10-30 km"
        else:
            nome_faixa = "> 30 km"

        if religar:
            cad_rel_id += 1
            nome_cadeia = f"cad_{cad_rel_id:03d}"
            faixas[nome_faixa]["rel_cad"] += 1
            faixas[nome_faixa]["rel_km"] += km_cadeia

            for c in comp:
                idx_real = idx_candidatos[c]
                f = lista_feicoes[idx_real]
                feicoes_religadas.append(f)
                g = geoms_candidatos[c]
                km_f = (g.length / 1000.0) if g is not None else 0.0

                linhas_religadas.append({
                    "cadeia": nome_cadeia,
                    "vl_codigo": str(_obter_campo(f, "vl_codigo") or ""),
                    "vl_br": str(_obter_campo(f, "vl_br") or ""),
                    "sg_uf": str(_obter_campo(f, "sg_uf") or ""),
                    "km_feicao": f"{km_f:.3f}",
                    "km_cadeia": f"{km_cadeia:.3f}",
                    "n_pontas_ligadas": str(len(pontas_ligadas)),
                    "ds_local_i": str(_obter_campo(f, "ds_local_i") or ""),
                    "ds_local_f": str(_obter_campo(f, "ds_local_f") or ""),
                })
        else:
            faixas[nome_faixa]["rem_cad"] += 1
            faixas[nome_faixa]["rem_km"] += km_cadeia

        cadeias_info.append({
            "indices": [idx_candidatos[c] for c in comp],
            "km_cadeia": km_cadeia,
            "n_pontas": len(pontas),
            "n_pontas_ligadas": len(pontas_ligadas),
            "tem_duas_distintas": tem_duas_distintas,
            "religada": religar,
        })

    linhas_resumo: list[dict[str, Any]] = []
    tot_rel_cad = sum(v["rel_cad"] for v in faixas.values())
    tot_rel_km = sum(v["rel_km"] for v in faixas.values())
    tot_rem_cad = sum(v["rem_cad"] for v in faixas.values())
    tot_rem_km = sum(v["rem_km"] for v in faixas.values())

    for nome_faixa in ["<= 10 km", "10-30 km", "> 30 km"]:
        v = faixas[nome_faixa]
        t_cad = v["rel_cad"] + v["rem_cad"]
        t_km = v["rel_km"] + v["rem_km"]
        linhas_resumo.append({
            "faixa_km": nome_faixa,
            "cadeias_religadas": v["rel_cad"],
            "km_religados": f"{v['rel_km']:.3f}",
            "cadeias_removidas": v["rem_cad"],
            "km_removidos": f"{v['rem_km']:.3f}",
            "total_cadeias": t_cad,
            "total_km": f"{t_km:.3f}",
        })

    linhas_resumo.append({
        "faixa_km": "total",
        "cadeias_religadas": tot_rel_cad,
        "km_religados": f"{tot_rel_km:.3f}",
        "cadeias_removidas": tot_rem_cad,
        "km_removidos": f"{tot_rem_km:.3f}",
        "total_cadeias": tot_rel_cad + tot_rem_cad,
        "total_km": f"{tot_rel_km + tot_rem_km:.3f}",
    })

    return ResultadoLacunas(feicoes_religadas, linhas_religadas, linhas_resumo, cadeias_info)


def filtrar_malha(
    feicoes: Any,
    linhagem_val: str | None = None,
) -> Any:
    """Filtra feições da malha rodoviária conforme a linhagem (Decisão 2).

    - 'legado' e 'geometria_real': mantém as feições intactas.
    - 'cl_dnit', 'cl_dnit_todos', 'cl_dnit_postos': mantém as feições intactas (a rede
      VGeo não tem ds_superfi/PLA; a exclusão de Conector é feita em
      bin/pnct_cl_dnit_pontos.py, dono do grafo dessas linhagens).
    - 'malha_existente': trechos com ds_superfi == 'PLA' são mantidos se possuírem
      rodovia física coincidente (sup_est_co) e removidos quando não possuírem.
    - 'malha_lacunas30' e 'malha_lacunas10': aplica a regra de religamento de lacunas curtas
      (limite de 30 km e 10 km, respectivamente).
    """
    lin = linhagem_val if linhagem_val is not None else linhagem()
    if lin not in LINHAGENS_VALIDAS:
        raise ValueError(
            f"Linhagem PNCT inválida: {lin!r}. Valores aceitos: {LINHAGENS_VALIDAS}"
        )
    if lin in ("legado", "geometria_real") or eh_cl_dnit(lin):
        return feicoes

    if lin == "malha_existente":
        if hasattr(feicoes, "loc") and hasattr(feicoes, "columns") and "ds_superfi" in feicoes.columns:
            ds_sup = feicoes["ds_superfi"].astype(str).str.strip().str.upper()
            is_pla = ds_sup == "PLA"
            tem_co = feicoes["sup_est_co"].apply(tem_sup_est_co) if "sup_est_co" in feicoes.columns else False
            remover = is_pla & ~tem_co
            return feicoes.loc[~remover]

        resultado = []
        for f in feicoes:
            sup = str(_obter_campo(f, "ds_superfi") or "").strip().upper()
            co = _obter_campo(f, "sup_est_co")
            if sup == "PLA" and not tem_sup_est_co(co):
                continue
            resultado.append(f)
        return resultado

    # Linhagens novas de lacunas (malha_lacunas30 e malha_lacunas10)
    max_km = lacuna_pla_max_km(lin)
    if not hasattr(feicoes, "iterrows"):
        # materializa uma vez: lacunas_pla e o loop abaixo iteram feicoes
        feicoes = list(feicoes)
    res_lacunas = lacunas_pla(feicoes, max_km=max_km)

    if hasattr(feicoes, "loc") and hasattr(feicoes, "columns") and "ds_superfi" in feicoes.columns:
        idx_religadas = set()
        for c in res_lacunas.cadeias:
            if c["religada"]:
                for idx_loc in c["indices"]:
                    idx_religadas.add(feicoes.index[idx_loc])
        ds_sup = feicoes["ds_superfi"].astype(str).str.strip().str.upper()
        is_pla = ds_sup == "PLA"
        tem_co = feicoes["sup_est_co"].apply(tem_sup_est_co) if "sup_est_co" in feicoes.columns else False
        is_religado = feicoes.index.isin(idx_religadas)
        remover = is_pla & ~tem_co & ~is_religado
        return feicoes.loc[~remover]

    idx_religadas = set()
    for c in res_lacunas.cadeias:
        if c["religada"]:
            idx_religadas.update(c["indices"])

    resultado = []
    for idx, f in enumerate(feicoes):
        sup = str(_obter_campo(f, "ds_superfi") or "").strip().upper()
        co = _obter_campo(f, "sup_est_co")
        if sup == "PLA" and not tem_sup_est_co(co) and idx not in idx_religadas:
            continue
        resultado.append(f)
    return resultado


def projetar(
    grafo: Any,
    pontos: Sequence[Any],
    grafo_original: Any = None,
    linhagem_val: str | None = None,
    **kwargs: Any,
) -> Any:
    """Despacha a projeção de pontos no grafo viário conforme a linhagem ativa (Decisões 1 e 3).

    - 'legado': invoca projetar_pontos(grafo, pontos)
    - 'geometria_real', 'malha_existente', 'malha_lacunas30', 'malha_lacunas10',
      'cl_dnit*', invoca projetar_pontos_geometria_real(grafo, pontos, grafo_original, **kwargs)
    """
    lin = linhagem_val if linhagem_val is not None else linhagem()
    if lin == "geometria_real" or eh_malha_nacional(lin) or eh_cl_dnit(lin):
        from bin.network_kriging_preteste import projetar_pontos_geometria_real

        return projetar_pontos_geometria_real(
            grafo, pontos, grafo_original=grafo_original, **kwargs
        )
    elif lin == "legado":
        from bin.network_kriging_preteste import projetar_pontos

        return projetar_pontos(grafo, pontos)
    else:
        raise ValueError(
            f"Linhagem PNCT inválida: {lin!r}. Valores aceitos: {LINHAGENS_VALIDAS}"
        )


def distancias(
    grafo_ou_proj: Any,
    postos_ou_pontos: Any = None,
    y: Any = None,
    linhagem_val: str | None = None,
    **kwargs: Any,
) -> Any:
    """Despacha o cálculo de distâncias na rede conforme a linhagem ativa (Decisões 1 e 2).

    - 'legado': invoca distancias_rede(grafo_ou_proj, postos_ou_pontos, y=y, **kwargs)
    - 'geometria_real', 'malha_existente', 'malha_lacunas30', 'malha_lacunas10',
      'cl_dnit*': invoca distancias_rede_geometria_real(grafo_ou_proj, postos_ou_pontos, y=y, **kwargs)
    """
    lin = linhagem_val if linhagem_val is not None else linhagem()
    if lin == "geometria_real" or eh_malha_nacional(lin) or eh_cl_dnit(lin):
        from bin.network_kriging_preteste import distancias_rede_geometria_real

        return distancias_rede_geometria_real(
            grafo_ou_proj, postos_ou_pontos, y=y, **kwargs
        )
    elif lin == "legado":
        from bin.network_kriging_preteste import distancias_rede

        return distancias_rede(
            grafo_ou_proj, postos_ou_pontos, y=y, **kwargs
        )
    else:
        raise ValueError(
            f"Linhagem PNCT inválida: {lin!r}. Valores aceitos: {LINHAGENS_VALIDAS}"
        )


def n_postos_funil(
    periodo: str = "2024",
    etapa: str = "ramo_principal_ge240",
    linhagem_val: str | None = None,
) -> int:
    """Lê o número de postos do funil para o período e etapa na linhagem ativa (Decisão 4)."""
    caminho = resultados_dir(linhagem_val) / "kriging_benchmark_justo_funil.csv"
    if not caminho.exists():
        raise FileNotFoundError(
            f"Arquivo de funil não encontrado para a linhagem {linhagem_val or linhagem()}: {caminho}"
        )
    with open(caminho, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("ano_base") == periodo and r.get("etapa") == etapa:
                return int(r["n_postos"])
    raise KeyError(
        f"Etapa {etapa!r} para período {periodo!r} não encontrada em {caminho}"
    )


def n_pares_funil(
    periodo: str = "2024",
    etapa: str = "ramo_principal_ge240",
    linhagem_val: str | None = None,
) -> int:
    """Calcula n * (n - 1) // 2 a partir do número de postos do funil (Decisão 4)."""
    n = n_postos_funil(periodo, etapa, linhagem_val)
    return n * (n - 1) // 2


def n_br_funil(
    periodo: str = "2024",
    etapa: str = "ramo_principal_ge240",
    linhagem_val: str | None = None,
) -> int:
    """Lê o número de BRs distintas do funil para o período e etapa na linhagem ativa."""
    caminho = resultados_dir(linhagem_val) / "kriging_benchmark_justo_funil.csv"
    if not caminho.exists():
        raise FileNotFoundError(
            f"Arquivo de funil não encontrado para a linhagem {linhagem_val or linhagem()}: {caminho}"
        )
    alvos_etapa = {etapa, f"ramo_{etapa}"} if not etapa.startswith("ramo_") else {etapa}
    with open(caminho, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("ano_base") == periodo and r.get("etapa") in alvos_etapa:
                return int(r.get("n_br", 10))
    return 10


# ---------------------------------------------------------------------------
# Pertinência ao corredor (Decisão A do plano cl_dnit, 2026-11-07)
# ---------------------------------------------------------------------------

_CACHE_SNV_COINC: dict[str, str] | None = None


def carregar_mapa_snv_coinc(caminho_snv: pathlib.Path | str | None = None) -> dict[str, str]:
    """Mapa vl_codigo -> ds_coinc do SNV nacional (Decisão A).

    Import lazy de pyogrio (stdlib-only no topo).
    """
    global _CACHE_SNV_COINC
    caminho = pathlib.Path(caminho_snv) if caminho_snv is not None else GEOJSON_NACIONAL
    if caminho == GEOJSON_NACIONAL and _CACHE_SNV_COINC is not None:
        return _CACHE_SNV_COINC
    try:
        import pyogrio
    except ImportError:
        return {}

    if not caminho.exists():
        return {}

    df = pyogrio.read_dataframe(caminho, read_geometry=False, columns=["vl_codigo", "ds_coinc"])
    mapa = dict(zip(df["vl_codigo"].astype(str).str.strip(), df["ds_coinc"].astype(str).str.strip()))
    if caminho == GEOJSON_NACIONAL:
        _CACHE_SNV_COINC = mapa
    return mapa


def _atributo(link: Any, chaves: tuple[str, ...]) -> Any:
    """Primeiro valor não vazio entre as chaves, lido de Mapping, objeto ou linha."""
    for k in chaves:
        if isinstance(link, Mapping):
            v = link.get(k)
        elif hasattr(link, "get"):
            v = link.get(k)
        elif hasattr(link, k):
            v = getattr(link, k)
        else:
            try:
                v = link[k]
            except Exception:
                v = None
        if v is not None and str(v).strip() not in ("", "None", "nan"):
            return v
    return None


def brs_do_link(
    link: Any,
    snv_map: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Retorna as BRs (3 dígitos) a cujo corredor o link VGeo pertence (Decisão A').

    Regras (sem Conector):
    (1) jurisdicao == 'Federal' e codigo_br == X (federal próprio);
    (1b) codigo_snv começa por X seguido de 'B' (trecho do SNV da própria BR, em qualquer jurisdição — BR delegada);
    (2) codigo_snv casa com vl_codigo do SNV cujo ds_coinc contém código XB... (coincidência no SNV).
    Link estadual sem codigo_snv de BR nunca entra.
    """
    classifica = str(_atributo(link, ("classifica",)) or "").strip()
    if classifica == "Conector":
        return ()

    juris = str(_atributo(link, ("jurisdicao",)) or "").strip()
    brs: set[str] = set()

    # Regra 1: federal próprio (jurisdicao == 'Federal' e codigo_br == X)
    if juris == "Federal":
        raw_br = _atributo(link, ("codigo_br", "br"))
        if raw_br is not None:
            br_str = str(raw_br).strip()
            if br_str.isdigit():
                brs.add(br_str.zfill(3))

    # Regra 1b e Regra 2 dependem de codigo_snv
    raw_snv = _atributo(link, ("codigo_snv",))
    if raw_snv is not None:
        snv_code = str(raw_snv).strip()
        # Regra 1b: trecho do SNV da própria BR (qualquer jurisdição — BR delegada)
        if len(snv_code) >= 4 and snv_code[:3].isdigit() and snv_code[3] == "B":
            brs.add(snv_code[:3])

        # Regra 2: coincidência no SNV (só códigos com 'B' na 4ª posição)
        if snv_map is None:
            snv_map = carregar_mapa_snv_coinc()
        ds = snv_map.get(snv_code)
        if ds:
            for part in str(ds).split(";"):
                part = part.strip()
                if len(part) >= 4 and part[:3].isdigit() and part[3] == "B":
                    brs.add(part[:3])

    return tuple(sorted(brs))


def pertence_ao_corredor(
    link: Any,
    br: str,
    snv_map: Mapping[str, str] | None = None,
) -> bool:
    """True se o link pertence ao corredor da BR informada (Decisão A)."""
    br_norm = str(br).strip().zfill(3)
    return br_norm in brs_do_link(link, snv_map=snv_map)


def links_do_corredor(
    gdf: Any,
    br: str,
    snv_map: Mapping[str, str] | None = None,
) -> Any:
    """Filtra feições/linhas que pertencem ao corredor da BR (Decisão A)."""
    br_norm = str(br).strip().zfill(3)
    if hasattr(gdf, "apply") and hasattr(gdf, "loc"):
        mask = gdf.apply(lambda row: br_norm in brs_do_link(row, snv_map=snv_map), axis=1)
        return gdf.loc[mask]
    return [lk for lk in gdf if br_norm in brs_do_link(lk, snv_map=snv_map)]


def bloco_do_alvo(
    link: Any,
    snv_map: Mapping[str, str] | None = None,
    brs_top10: Sequence[str] = BRS_CL_DNIT,
    ranking_ordem: Sequence[str] = RANKING_TOP10_CL_DNIT,
) -> str | None:
    """Determina o bloco do alvo (Decisão C do plano cl_dnit).

    Regra: o codigo_br do link se ele estiver entre os 10;
    senão, a BR de melhor posição no ranking entre as BRs do link.
    Retorna a BR com 3 dígitos, ou None se nenhuma BR do link estiver nos 10.
    """
    juris = str(_atributo(link, ("jurisdicao",)) or "").strip()
    if juris not in ("Municipal", "Distrital"):
        raw_br = _atributo(link, ("codigo_br", "br"))
        if raw_br is not None:
            br_str = str(raw_br).strip().zfill(3)
            if br_str in brs_top10:
                return br_str

    brs = brs_do_link(link, snv_map=snv_map)
    candidatas = [b for b in brs if b in brs_top10]
    if not candidatas:
        return None
    return min(candidatas, key=lambda b: ranking_ordem.index(b) if b in ranking_ordem else 999)


