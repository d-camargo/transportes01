"""Pré-teste e diagnóstico topológico para kriging em rede viária (PNCT 2025).

Núcleo de métodos puros para análise topológica de rede viária (SNV) e pré-teste
de dependência espacial (Network Kriging vs Euclidiano).

Topo stdlib-only. Dependências científicas (numpy, scipy, shapely) são importadas
de forma lazy no escopo das funções correspondentes.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import pathlib
import subprocess
from typing import Any, NamedTuple


ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"
DEFAULT_C2_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_limpo_2025.csv"
DEFAULT_CASAMENTO_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "pnct_postos_casamento.csv"
DEFAULT_GEOJSON: pathlib.Path = ROOT / "raw" / "geo-referencia" / "dnit_snv_corredores_202507a.geojson"
DEFAULT_VMDA_ZIP: pathlib.Path = ROOT / "raw" / "pnct-vmda" / "vmda_modelagem_2025.zip"
DEFAULT_MANIFEST: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "manifest.json"

DEFAULT_SAIDA_PARES: pathlib.Path = DEFAULT_RESULTADOS_DIR / "network_kriging_preteste.csv"
DEFAULT_SAIDA_VARIOGRAMA: pathlib.Path = DEFAULT_RESULTADOS_DIR / "network_kriging_preteste_variograma.csv"
DEFAULT_SAIDA_RESUMO: pathlib.Path = DEFAULT_RESULTADOS_DIR / "network_kriging_preteste_resumo.csv"
DEFAULT_SAIDA_DIAGNOSTICO: pathlib.Path = DEFAULT_RESULTADOS_DIR / "snv_corredores_diagnostico.csv"
DEFAULT_SAIDA_POSTOS: pathlib.Path = DEFAULT_RESULTADOS_DIR / "snv_corredores_postos.csv"
DEFAULT_SAIDA_SUPERPOSICAO: pathlib.Path = DEFAULT_RESULTADOS_DIR / "snv_corredores_superposicao.csv"


# ---------------------------------------------------------------------------
# Constantes do pré-teste e diagnóstico topológico (Decisão 2)
# ---------------------------------------------------------------------------

CRS_METRICO: str = "EPSG:5880"
TOL_SUPERPOSICAO_M: float = 20.0
FRAC_SUPERPOSICAO: float = 0.9
GRADE_NODING_M: float = 1.0
TOLERANCIAS_FOLGA_M: tuple[float, ...] = (0, 10, 50, 100, 500, 1000)
TOL_FOLGA_PRIMARIA_M: float = 50.0
TOL_CORRESP_M: float = 50.0
N_CLASSES: int = 10
MIN_PARES: int = 30
N_PERM: int = 999
SEMENTE: int = 20261019
FRAC_PROXIMOS: float = 0.2
RAZAO_LIMIAR: float = 1.15


# ---------------------------------------------------------------------------
# Estruturas de dados (Decisões 4, 5, 6, 7)
# ---------------------------------------------------------------------------

class Grafo(tuple):
    """Representação de grafo viário como tupla de 4 elementos com atributos acessíveis."""

    def __new__(
        cls,
        nos: dict[int, tuple[float, float]],
        arestas: list[tuple[int, int, float]],
        ligacoes_folga: list[tuple[int, int, float]],
        folgas: list[float],
        geometrias: dict[tuple[int, int], Any] | None = None,
    ) -> Grafo:
        inst = super().__new__(cls, (nos, arestas, ligacoes_folga, folgas))
        inst._geometrias = geometrias or {}
        return inst

    @property
    def nos(self) -> dict[int, tuple[float, float]]:
        return self[0]

    @property
    def arestas(self) -> list[tuple[int, int, float]]:
        return self[1]

    @property
    def ligacoes_folga(self) -> list[tuple[int, int, float]]:
        return self[2]

    @property
    def folgas(self) -> list[float]:
        return self[3]

    @property
    def geometrias(self) -> dict[tuple[int, int], Any]:
        return self._geometrias

    @property
    def graus(self) -> dict[int, int]:
        c: Counter[int] = Counter()
        for u, v, _ in self.arestas:
            c[u] += 1
            c[v] += 1
        return {n: c[n] for n in self.nos}

    @property
    def n_entroncamentos(self) -> int:
        return sum(1 for g in self.graus.values() if g >= 3)

    @property
    def n_pontas(self) -> int:
        return sum(1 for g in self.graus.values() if g == 1)


class Componente(set):
    """Componente conexo do grafo como conjunto de nós com metadados."""

    def __init__(self, nos: Any = (), *, id_comp: str = "", extensao_m: float = 0.0) -> None:
        super().__init__(nos)
        self.id = id_comp
        self.extensao_m = extensao_m
        self.extensao_km = extensao_m / 1000.0


class ListaComponentes(list):
    """Lista ordenada de componentes com índice de busca nó -> componente."""

    def __init__(self, items: Any = ()) -> None:
        super().__init__(items)
        self._mapa_nos: dict[int, str] = {}
        for c in self:
            for n in c:
                self._mapa_nos[n] = c.id

    @property
    def mapa_nos(self) -> dict[int, str]:
        return self._mapa_nos

    def para_no(self, no_id: int) -> str:
        return self._mapa_nos.get(no_id, "")


class PostoProjetado(dict):
    """Posto projetado na rede viária com suporte a chave e atributo."""

    def __init__(
        self,
        id_posto: str,
        no_id: int,
        x_proj: float,
        y_proj: float,
        dist_snap_rede_m: float,
        componente: str,
        x_orig: float = 0.0,
        y_orig: float = 0.0,
        br: str = "",
    ) -> None:
        super().__init__({
            "id_posto": id_posto,
            "no_id": no_id,
            "x_proj": x_proj,
            "y_proj": y_proj,
            "dist_snap_rede_m": dist_snap_rede_m,
            "componente": componente,
            "x_orig": x_orig,
            "y_orig": y_orig,
            "br": br,
        })

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class ResultadoProjecao(tuple):
    """Resultado da projeção de postos sobre o grafo viário."""

    def __new__(cls, grafo: Grafo, postos: list[PostoProjetado]) -> ResultadoProjecao:
        return super().__new__(cls, (grafo, postos))

    @property
    def grafo(self) -> Grafo:
        return self[0]

    @property
    def postos(self) -> list[PostoProjetado]:
        return self[1]


class ParPontos(dict):
    """Par de postos com distâncias e semivariância calculadas."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class ClasseVariograma(dict):
    """Classe de variograma empírico com quantis e envelope."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class ResultadoVeredito(tuple):
    """Veredito do pré-teste (segue / nao_compensa + motivo)."""

    def __new__(cls, decisao: str, motivo: str, **kwargs: Any) -> ResultadoVeredito:
        inst = super().__new__(cls, (decisao, motivo))
        inst._decisao = decisao
        inst._motivo = motivo
        inst._dados = dict(kwargs)
        return inst

    @property
    def veredito(self) -> str:
        return self._decisao

    @property
    def motivo(self) -> str:
        return self._motivo

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            if key == "veredito":
                return self._decisao
            if key == "motivo":
                return self._motivo
            return self._dados[key]
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key == "veredito":
            return self._decisao
        if key == "motivo":
            return self._motivo
        return self._dados.get(key, default)


# ---------------------------------------------------------------------------
# Funções utilitárias de atributo e geometria
# ---------------------------------------------------------------------------

def _get_attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_geometry(obj: Any) -> Any:
    if hasattr(obj, "geom_type"):
        return obj
    if isinstance(obj, dict):
        return obj.get("geometry") or obj.get("geom")
    return getattr(obj, "geometry", getattr(obj, "geom", None))


def _chave_ordenacao_feicao(f: Any) -> tuple[int, int, str]:
    desc = str(_get_attr(f, "desc_coinc", "-") or "-")
    nm = str(_get_attr(f, "nm_tipo_tr", "") or "")
    cod = str(_get_attr(f, "vl_codigo", ""))
    prio_desc = 0 if desc == "-" else 1
    prio_nm = 0 if nm == "Eixo Principal" else 1
    return (prio_desc, prio_nm, cod)


# ---------------------------------------------------------------------------
# 1. Deduplicação de superpostos (Decisão 4)
# ---------------------------------------------------------------------------

def deduplicar(
    feicoes: Sequence[Any],
    tol_superposicao: float = TOL_SUPERPOSICAO_M,
    frac_superposicao: float = FRAC_SUPERPOSICAO,
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Deduplica trechos viários sobrepostos segundo regra determinística da Decisão 4.

    Ordenação: desc_coinc='-' antes de 'Coinc', nm_tipo_tr='Eixo Principal' antes dos
    demais, depois vl_codigo crescente.
    Remove feições cuja extensão tem >= frac_superposicao dentro do buffer de
    tol_superposicao das feições já aceitas.
    """
    import shapely

    feicoes_ord = sorted(feicoes, key=_chave_ordenacao_feicao)
    mantidas: list[Any] = []
    linhas_superposicao: list[dict[str, Any]] = []
    geoms_aceitas: list[Any] = []

    for f in feicoes_ord:
        geom = _get_geometry(f)
        if geom is None or geom.is_empty or geom.length <= 1e-9:
            mantidas.append(f)
            continue

        frac_superposta = 0.0
        if geoms_aceitas:
            tree = shapely.STRtree(geoms_aceitas)
            cands_idx = tree.query(geom.buffer(tol_superposicao))
            if len(cands_idx) > 0:
                cands = [geoms_aceitas[i] for i in cands_idx]
                buf = shapely.unary_union(cands).buffer(tol_superposicao)
                inter = geom.intersection(buf)
                frac_superposta = float(inter.length / geom.length)

        removida = frac_superposta >= frac_superposicao

        if frac_superposta > 1e-6:
            cod = _get_attr(f, "vl_codigo", "")
            br = _get_attr(f, "vl_br", "")
            uf = _get_attr(f, "sg_uf", "")
            desc = _get_attr(f, "desc_coinc", "-")
            ds = _get_attr(f, "ds_coinc", "")
            ext_km = round(geom.length / 1000.0, 6)
            linhas_superposicao.append({
                "vl_codigo": cod,
                "vl_br": br,
                "sg_uf": uf,
                "desc_coinc": desc,
                "ds_coinc": ds,
                "extensao_km": ext_km,
                "frac_superposta": round(frac_superposta, 6),
                "removida": 1 if removida else 0,
            })

        if not removida:
            mantidas.append(f)
            geoms_aceitas.append(geom)

    return mantidas, linhas_superposicao


# ---------------------------------------------------------------------------
# 2. Montagem de grafo e folgas (Decisão 5)
# ---------------------------------------------------------------------------

def montar_grafo(
    linhas: Sequence[Any],
    tol_folga: float = 0.0,
    grade_noding: float = GRADE_NODING_M,
) -> Grafo:
    """Monta grafo viário com noding e ligações virtuais de folga (Decisão 5).

    Aplica set_precision(grade_noding) + unary_union. Para cada nó de grau 1 (ponta),
    calcula a folga até a aresta alheia mais próxima. Se folga <= tol_folga,
    acrescenta aresta virtual com peso igual à folga.
    """
    import shapely
    import shapely.ops

    geoms: list[Any] = []
    for l in linhas:
        g = _get_geometry(l)
        if g is not None and not g.is_empty:
            geoms.append(g)

    if not geoms:
        return Grafo({}, [], [], [])

    if grade_noding > 0:
        geoms = [shapely.set_precision(g, grid_size=grade_noding) for g in geoms]

    union_lines = shapely.unary_union(geoms)
    parts = shapely.get_parts(union_lines)
    base_lines = [p for p in parts if p.geom_type == "LineString" and p.length > 0]

    if not base_lines:
        return Grafo({}, [], [], [])

    # Indexa nós e arestas da rede base
    coord_to_node: dict[tuple[float, float], int] = {}
    nos_base: dict[int, tuple[float, float]] = {}

    def _obter_no(pt_coord: tuple[float, float]) -> int:
        key = (round(pt_coord[0], 4), round(pt_coord[1], 4))
        if key not in coord_to_node:
            nid = len(coord_to_node)
            coord_to_node[key] = nid
            nos_base[nid] = (pt_coord[0], pt_coord[1])
        return coord_to_node[key]

    base_edges: list[tuple[int, int, float, Any]] = []
    for line in base_lines:
        coords = list(line.coords)
        u = _obter_no(coords[0])
        v = _obter_no(coords[-1])
        base_edges.append((u, v, float(line.length), line))

    degrees: Counter[int] = Counter()
    for u, v, _, _ in base_edges:
        degrees[u] += 1
        degrees[v] += 1

    pontas = [n for n, deg in degrees.items() if deg == 1]

    folgas: list[float] = []
    virtual_lines: list[Any] = []

    for n_ponta in pontas:
        c_ponta = nos_base[n_ponta]
        pt_geom = shapely.geometry.Point(c_ponta)

        d_min = float("inf")
        best_edge_line = None

        for u, v, _, edge_line in base_edges:
            if u == n_ponta or v == n_ponta:
                continue
            d = float(pt_geom.distance(edge_line))
            if d > 1e-4 and d < d_min:
                d_min = d
                best_edge_line = edge_line

        if d_min < float("inf"):
            folgas.append(d_min)

        if tol_folga > 0 and d_min <= tol_folga and best_edge_line is not None:
            q_pt = shapely.ops.nearest_points(best_edge_line, pt_geom)[0]
            v_line = shapely.geometry.LineString([pt_geom, q_pt])
            virtual_lines.append(v_line)

    folgas.sort()

    if virtual_lines:
        if grade_noding > 0:
            virtual_lines = [shapely.set_precision(vl, grid_size=grade_noding) for vl in virtual_lines]
        final_union = shapely.unary_union(base_lines + virtual_lines)
        final_parts = [p for p in shapely.get_parts(final_union) if p.geom_type == "LineString" and p.length > 0]
    else:
        final_parts = base_lines

    final_coord_to_node: dict[tuple[float, float], int] = {}
    final_nos: dict[int, tuple[float, float]] = {}

    def _obter_no_final(pt_coord: tuple[float, float]) -> int:
        key = (round(pt_coord[0], 4), round(pt_coord[1], 4))
        if key not in final_coord_to_node:
            nid = len(final_coord_to_node)
            final_coord_to_node[key] = nid
            final_nos[nid] = (pt_coord[0], pt_coord[1])
        return final_coord_to_node[key]

    final_arestas: list[tuple[int, int, float]] = []
    ligacoes_folga: list[tuple[int, int, float]] = []
    geometrias_arestas: dict[tuple[int, int], Any] = {}

    for part in final_parts:
        c_start = (round(part.coords[0][0], 4), round(part.coords[0][1], 4))
        c_end = (round(part.coords[-1][0], 4), round(part.coords[-1][1], 4))
        u = _obter_no_final(c_start)
        v = _obter_no_final(c_end)
        w = float(part.length)
        final_arestas.append((u, v, w))
        geometrias_arestas[(min(u, v), max(u, v))] = part

        if virtual_lines and any(
            vl.equals(part) or (vl.distance(part) < 1e-3 and abs(vl.length - w) < 1e-3)
            for vl in virtual_lines
        ):
            ligacoes_folga.append((u, v, w))

    return Grafo(final_nos, final_arestas, ligacoes_folga, folgas, geometrias_arestas)


# ---------------------------------------------------------------------------
# 3. Componentes conexos (Decisão 5 e 6)
# ---------------------------------------------------------------------------

def componentes(grafo_ou_nos: Any, arestas: Any = None) -> ListaComponentes:
    """Identifica os componentes conexos ordenados por extensão decrescente (c01, c02, ...)."""
    if arestas is None:
        if isinstance(grafo_ou_nos, tuple):
            nos = grafo_ou_nos[0]
            arestas = grafo_ou_nos[1]
        elif hasattr(grafo_ou_nos, "nos") and hasattr(grafo_ou_nos, "arestas"):
            nos = grafo_ou_nos.nos
            arestas = grafo_ou_nos.arestas
        elif isinstance(grafo_ou_nos, dict) and "nos" in grafo_ou_nos:
            nos = grafo_ou_nos["nos"]
            arestas = grafo_ou_nos.get("arestas", [])
        else:
            raise ValueError(f"grafo_ou_nos inválido: {type(grafo_ou_nos)}")
    else:
        nos = grafo_ou_nos

    adj: dict[int, list[tuple[int, float]]] = {n: [] for n in nos}
    for u, v, w in arestas:
        adj[u].append((v, w))
        adj[v].append((u, w))

    visited: set[int] = set()
    raw_comps: list[tuple[set[int], float]] = []

    for n in nos:
        if n not in visited:
            comp_nodes: set[int] = set()
            stack = [n]
            visited.add(n)
            while stack:
                curr = stack.pop()
                comp_nodes.add(curr)
                for neighbor, _ in adj[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        stack.append(neighbor)

            comp_extensao = sum(
                w for u, v, w in arestas
                if u in comp_nodes and v in comp_nodes
            )
            raw_comps.append((comp_nodes, comp_extensao))

    raw_comps.sort(key=lambda item: (item[1], len(item[0])), reverse=True)

    result_comps: list[Componente] = []
    for idx, (c_nodes, c_ext) in enumerate(raw_comps, start=1):
        c_id = f"c{idx:02d}"
        comp_obj = Componente(c_nodes, id_comp=c_id, extensao_m=c_ext)
        result_comps.append(comp_obj)

    return ListaComponentes(result_comps)


# ---------------------------------------------------------------------------
# 4. Projeção de postos na rede (Decisão 6)
# ---------------------------------------------------------------------------

def projetar_pontos(grafo: Grafo, pontos: Sequence[Any]) -> ResultadoProjecao:
    """Projeta pontos sobre a rede viária partindo as arestas correspondentes (Decisão 6).

    AVISO METODOLÓGICO (Decisão 1 do PLAN de 2026-11-05):
    Esta função contém o defeito medido de substituir arestas curvas por cordas retas de 2
    pontos ao dividi-las (geom_sub1 e geom_sub2 como LineString simples entre start->snap
    e snap->end). Consequências medidas:
    1. Snap falso: pontos subsequentes próximos à mesma rodovia são medidos contra a
       corda reta em vez da geometria curva real, podendo inflar a distância de snap em
       centenas de metros e descartar postos indevidamente na tolerância de 50 m.
    2. Encurtamento de rede: a distância de rede (d_rede_m) é encurtada pela perda de
       sinuosidade (cerca de 1,2% na mediana; peso do grafo caindo de ~32.095 km para ~31.854 km).

    Para novas análises e na linhagem 'geometria_real', utilize exclusivamente a função
    corrigida: `projetar_pontos_geometria_real(grafo, pontos)`.
    Esta função `projetar_pontos` é mantida estritamente intacta para assegurar a
    reprodutibilidade byte a byte da linhagem legada (C2 preliminar de 2025).
    """
    import shapely
    import shapely.ops

    nos = dict(grafo.nos)

    # Cada aresta mantida com start_node, end_node, weight, geom
    arestas_info: list[dict[str, Any]] = []
    for idx, (u, v, w) in enumerate(grafo.arestas):
        par_uv = (min(u, v), max(u, v))
        geom_exist = grafo.geometrias.get(par_uv)
        if geom_exist is not None:
            # Identifica se coords[0] é u ou v
            c0 = (geom_exist.coords[0][0], geom_exist.coords[0][1])
            dist_c0_u = math.hypot(c0[0] - nos[u][0], c0[1] - nos[u][1])
            if dist_c0_u < 1e-2:
                start_n, end_n = u, v
            else:
                start_n, end_n = v, u
            g = geom_exist
        else:
            start_n, end_n = u, v
            g = shapely.geometry.LineString([nos[u], nos[v]])

        arestas_info.append({
            "start": start_n,
            "end": end_n,
            "peso": w,
            "geom": g,
        })

    postos_projetados: list[PostoProjetado] = []

    for idx, p in enumerate(pontos):
        id_posto = str(_get_attr(p, "id_posto", _get_attr(p, "id", f"p_{idx:03d}")))
        br = str(_get_attr(p, "vl_br", _get_attr(p, "br", "")))

        geom_p = _get_geometry(p)
        if geom_p is not None and hasattr(geom_p, "x"):
            px, py = float(geom_p.x), float(geom_p.y)
        else:
            px = float(_get_attr(p, "x", 0.0))
            py = float(_get_attr(p, "y", 0.0))

        pt_geom = shapely.geometry.Point(px, py)

        # Encontra aresta mais próxima
        melhor_dist = float("inf")
        melhor_idx = -1
        melhor_snap = None

        for a_idx, a_data in enumerate(arestas_info):
            d = float(pt_geom.distance(a_data["geom"]))
            if d < melhor_dist:
                melhor_dist = d
                melhor_idx = a_idx

        if melhor_idx < 0:
            continue

        a_sel = arestas_info[melhor_idx]
        start_node = a_sel["start"]
        end_node = a_sel["end"]
        edge_geom = a_sel["geom"]

        melhor_snap = shapely.ops.nearest_points(edge_geom, pt_geom)[0]
        snap_x, snap_y = float(melhor_snap.x), float(melhor_snap.y)

        dist_start = math.hypot(snap_x - nos[start_node][0], snap_y - nos[start_node][1])
        dist_end = math.hypot(snap_x - nos[end_node][0], snap_y - nos[end_node][1])

        if dist_start < 1e-3:
            no_proj = start_node
        elif dist_end < 1e-3:
            no_proj = end_node
        else:
            # Cria novo nó partindo a aresta
            no_proj = len(nos)
            nos[no_proj] = (snap_x, snap_y)

            # Divide a aresta respeitando a orientação geométrica start -> end
            d_start = float(edge_geom.project(melhor_snap))
            d_end = float(edge_geom.length - d_start)

            geom_sub1 = shapely.geometry.LineString([nos[start_node], (snap_x, snap_y)])
            geom_sub2 = shapely.geometry.LineString([(snap_x, snap_y), nos[end_node]])

            # Substitui a aresta selecionada pela primeira sub-aresta e adiciona a segunda
            arestas_info[melhor_idx] = {
                "start": start_node,
                "end": no_proj,
                "peso": d_start,
                "geom": geom_sub1,
            }
            arestas_info.append({
                "start": no_proj,
                "end": end_node,
                "peso": d_end,
                "geom": geom_sub2,
            })

        postos_projetados.append(
            PostoProjetado(
                id_posto=id_posto,
                no_id=no_proj,
                x_proj=nos[no_proj][0],
                y_proj=nos[no_proj][1],
                dist_snap_rede_m=melhor_dist,
                componente="",
                x_orig=px,
                y_orig=py,
                br=br,
            )
        )

    # Reconstrói lista de arestas e geometrias
    final_arestas = []
    final_geometrias = {}
    for a_data in arestas_info:
        u, v, w = a_data["start"], a_data["end"], a_data["peso"]
        final_arestas.append((u, v, w))
        final_geometrias[(min(u, v), max(u, v))] = a_data["geom"]

    comps = componentes(nos, final_arestas)
    for p_proj in postos_projetados:
        p_proj.componente = comps.para_no(p_proj.no_id)

    grafo_atualizado = Grafo(nos, final_arestas, grafo.ligacoes_folga, grafo.folgas, final_geometrias)
    return ResultadoProjecao(grafo_atualizado, postos_projetados)


def projetar_pontos_geometria_real(
    grafo: Grafo,
    pontos: Sequence[Any],
    grafo_original: Grafo | None = None,
) -> ResultadoProjecao:
    """Projeta pontos na rede preservando a geometria real e dividindo o peso proporcionalmente (Decisões 1 e 2).

    Corrige o defeito de `projetar_pontos`, que substitui a geometria curva por cordas retas
    de 2 pontos ao dividir arestas, inflando distâncias de snap e encurtando a malha viária.

    Garantias (Decisões 1 e 2 do PLAN de 2026-11-05):
    - A distância e o ponto de snap saem SEMPRE da geometria real da malha (`grafo_original` se
      fornecido, ou `grafo` caso contrário), utilizando STRtree;
    - Preserva sub-geometrias curvas reais via `shapely.ops.substring`;
    - Suporta múltiplas divisões na mesma aresta curva mantendo a soma dos pesos das partes
      estritamente igual ao peso original da aresta, e preservando a distância mínima entre nós
      pré-existentes inalterada;
    - Independente da ordem dos pontos de entrada e dos demais pontos do lote;
    - Nós de saída determinísticos através de ordenação estável por id do ponto e coordenadas;
    - Sob grafo sem pontos, o grafo retornado preserva integralmente nós, arestas e peso total.
    """
    import bisect
    import shapely
    import shapely.geometry
    import shapely.ops
    from shapely.strtree import STRtree

    if not pontos:
        comps = componentes(grafo.nos, grafo.arestas)
        return ResultadoProjecao(grafo, [])

    orig = grafo_original if grafo_original is not None else grafo
    nos: dict[int, tuple[float, float]] = dict(grafo.nos)
    n_orig = len(orig.arestas)
    arestas_atuais = list(grafo.arestas)
    if len(arestas_atuais) < n_orig:
        raise ValueError("grafo tem menos arestas que o grafo_original")

    # Arestas acrescentadas por projeção anterior: indexadas pelo nó de partida
    saida: dict[int, int] = {}
    for k in range(n_orig, len(arestas_atuais)):
        saida[arestas_atuais[k][0]] = k

    geoms: list[Any] = []
    cadeias: list[dict[str, Any]] = []
    usadas = 0
    for i, (u, v, _w) in enumerate(orig.arestas):
        par = (min(u, v), max(u, v))
        g = orig.geometrias.get(par)
        if g is None:
            g = shapely.geometry.LineString([orig.nos[u], orig.nos[v]])
        start = arestas_atuais[i][0]
        if start not in (u, v):
            raise ValueError(f"aresta {i} do grafo não corresponde ao grafo_original")
        end = v if start == u else u
        # Orientação da geometria: coords[0] deve coincidir com `start`
        c0 = g.coords[0]
        if math.hypot(c0[0] - orig.nos[start][0], c0[1] - orig.nos[start][1]) > 1e-2:
            g = shapely.geometry.LineString(list(g.coords)[::-1])
        comprimento = float(g.length)
        ns = [start]
        ws: list[float] = []
        cur = i
        while True:
            a, b, w = arestas_atuais[cur]
            ws.append(w)
            usadas += 1
            ns.append(b)
            if b == end:
                break
            if b not in saida:
                raise ValueError(f"cadeia da aresta {i} interrompida no nó {b}")
            cur = saida[b]
        ss = [0.0]
        for n in ns[1:-1]:
            ss.append(float(g.project(shapely.geometry.Point(nos[n]))))
        ss.append(comprimento)
        for k in range(1, len(ss)):  # Monotonia (nó fora da curva não pode retroceder)
            ss[k] = max(ss[k], ss[k - 1])
        geoms.append(g)
        cadeias.append({"nos": ns, "s": ss, "w": ws})

    if usadas != len(arestas_atuais):
        raise ValueError(
            f"{len(arestas_atuais) - usadas} arestas do grafo não pertencem a nenhuma cadeia"
        )

    arvore = STRtree(geoms)
    TOL_ARCO = 1e-3

    def _chave_ponto(idx: int) -> tuple[str, float, float]:
        p = pontos[idx]
        id_str = str(_get_attr(p, "id_posto", _get_attr(p, "unidade", _get_attr(p, "id", f"pt_{idx:03d}"))))
        geom_p = _get_geometry(p)
        if geom_p is not None and hasattr(geom_p, "x"):
            px, py = float(geom_p.x), float(geom_p.y)
        else:
            px = float(_get_attr(p, "x", 0.0))
            py = float(_get_attr(p, "y", 0.0))
        return (id_str, px, py)

    ordem = sorted(range(len(pontos)), key=_chave_ponto)
    resultado: dict[int, PostoProjetado] = {}

    for idx in ordem:
        p = pontos[idx]
        id_posto = str(_get_attr(p, "id_posto", _get_attr(p, "unidade", _get_attr(p, "id", f"pt_{idx:03d}"))))
        geom_p = _get_geometry(p)
        if geom_p is not None and hasattr(geom_p, "x"):
            px, py = float(geom_p.x), float(geom_p.y)
        else:
            px = float(_get_attr(p, "x", 0.0))
            py = float(_get_attr(p, "y", 0.0))

        br = str(_get_attr(p, "vl_br", _get_attr(p, "br", "")))

        pt = shapely.geometry.Point(px, py)
        i = int(arvore.nearest(pt))
        g = geoms[i]
        dist = float(pt.distance(g))
        s = float(g.project(pt))
        snap = g.interpolate(s)
        ch = cadeias[i]
        k = bisect.bisect_right(ch["s"], s) - 1
        k = max(0, min(k, len(ch["w"]) - 1))
        s0, s1 = ch["s"][k], ch["s"][k + 1]
        if s - s0 <= TOL_ARCO:
            no_proj = ch["nos"][k]
        elif s1 - s <= TOL_ARCO:
            no_proj = ch["nos"][k + 1]
        else:
            no_proj = max(nos) + 1
            nos[no_proj] = (float(snap.x), float(snap.y))
            delta_s = s1 - s0
            frac = (s - s0) / delta_s if delta_s > 0 else 0.5
            w = ch["w"][k]
            ch["nos"].insert(k + 1, no_proj)
            ch["s"].insert(k + 1, s)
            ch["w"][k:k + 1] = [w * frac, w * (1.0 - frac)]

        resultado[idx] = PostoProjetado(
            id_posto=id_posto,
            no_id=no_proj,
            x_proj=nos[no_proj][0],
            y_proj=nos[no_proj][1],
            dist_snap_rede_m=dist,
            componente="",
            x_orig=px,
            y_orig=py,
            br=br,
        )

    final_arestas: list[tuple[int, int, float]] = []
    final_geometrias: dict[tuple[int, int], Any] = {}

    # Primeiro segmento de cada aresta original (índices 0 .. n_orig - 1)
    for g, ch in zip(geoms, cadeias):
        a, b = ch["nos"][0], ch["nos"][1]
        w = ch["w"][0]
        final_arestas.append((a, b, w))
        final_geometrias[(min(a, b), max(a, b))] = shapely.ops.substring(
            g, ch["s"][0], ch["s"][1]
        )

    # Segmentos subsequentes das arestas divididas (índices >= n_orig)
    for g, ch in zip(geoms, cadeias):
        for k in range(1, len(ch["w"])):
            a, b = ch["nos"][k], ch["nos"][k + 1]
            w = ch["w"][k]
            final_arestas.append((a, b, w))
            final_geometrias[(min(a, b), max(a, b))] = shapely.ops.substring(
                g, ch["s"][k], ch["s"][k + 1]
            )

    comps = componentes(nos, final_arestas)
    projetados = [resultado[i] for i in range(len(pontos)) if i in resultado]
    for pp_ in projetados:
        pp_.componente = comps.para_no(pp_.no_id)

    grafo_atualizado = Grafo(
        nos, final_arestas, grafo.ligacoes_folga, grafo.folgas, final_geometrias
    )
    return ResultadoProjecao(grafo_atualizado, projetados)


# ---------------------------------------------------------------------------
# 5. Distâncias pela rede e euclidianas (Decisão 6 e 7)
# ---------------------------------------------------------------------------

def distancias_rede(
    grafo_ou_proj: Any,
    postos_ou_pontos: Any = None,
    y: Any = None,
) -> list[ParPontos]:
    """Calcula distâncias de rede (Dijkstra) e euclidianas para todos os pares de postos.

    AVISO METODOLÓGICO (Decisão 1 do PLAN de 2026-11-05):
    Esta função contém o defeito de somar os pesos de arestas paralelas entre os mesmos nós
    ao construir a matriz de adjacência via scipy.sparse.csr_matrix. É mantida estritamente
    intacta para assegurar a reprodutibilidade byte a byte da linhagem legada ('legado').
    Para a linhagem 'geometria_real', utilize `distancias_rede_geometria_real`.
    """
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph

    if postos_ou_pontos is None:
        grafo = grafo_ou_proj.grafo if hasattr(grafo_ou_proj, "grafo") else grafo_ou_proj[0]
        postos = grafo_ou_proj.postos if hasattr(grafo_ou_proj, "postos") else grafo_ou_proj[1]
    else:
        grafo = grafo_ou_proj
        if len(postos_ou_pontos) > 0 and hasattr(postos_ou_pontos[0], "no_id"):
            postos = postos_ou_pontos
        else:
            _, postos = projetar_pontos(grafo, postos_ou_pontos)

    n_p = len(postos)
    if n_p < 2:
        return []

    # Constrói matriz de adjacência
    max_nid = max(grafo.nos.keys()) if grafo.nos else 0
    n_nodes = max_nid + 1

    row: list[int] = []
    col: list[int] = []
    data: list[float] = []

    for u, v, w in grafo.arestas:
        row.extend([u, v])
        col.extend([v, u])
        data.extend([w, w])

    matriz_adj = sp.csr_matrix((data, (row, col)), shape=(n_nodes, n_nodes))
    node_indices = [p.no_id for p in postos]
    dists_dijkstra = csgraph.dijkstra(matriz_adj, directed=False, indices=node_indices)

    pares: list[ParPontos] = []
    for i in range(n_p):
        p_a = postos[i]
        for j in range(i + 1, n_p):
            p_b = postos[j]
            d_rede = dists_dijkstra[i, p_b.no_id]
            conectado = 1 if np.isfinite(d_rede) else 0

            d_euc = math.hypot(p_a.x_proj - p_b.x_proj, p_a.y_proj - p_b.y_proj)
            d_euc_posto = math.hypot(p_a.x_orig - p_b.x_orig, p_a.y_orig - p_b.y_orig)

            if conectado == 1:
                d_rede_m = float(d_rede)
                if d_euc < 1e-9:
                    razao = 1.0
                else:
                    razao = d_rede_m / d_euc

                if razao < 1.0 - 1e-9:
                    raise ValueError(f"Razão d_rede / d_euclid < 1 detectada: {razao:.6f}")
                razao = max(1.0, float(razao))
            else:
                d_rede_m = None
                razao = None

            semivar = None
            if y is not None:
                if isinstance(y, dict):
                    y_a = y.get(p_a.id_posto)
                    y_b = y.get(p_b.id_posto)
                else:
                    y_a = y[i] if i < len(y) else None
                    y_b = y[j] if j < len(y) else None

                if y_a is not None and y_b is not None:
                    semivar = 0.5 * (float(y_a) - float(y_b)) ** 2

            pares.append(
                ParPontos({
                    "id_posto_a": p_a.id_posto,
                    "id_posto_b": p_b.id_posto,
                    "br_a": p_a.br,
                    "br_b": p_b.br,
                    "mesma_br": 1 if p_a.br and p_a.br == p_b.br else 0,
                    "componente_a": p_a.componente,
                    "componente_b": p_b.componente,
                    "conectado": conectado,
                    "d_euclid_m": d_euc,
                    "d_euclid_posto_m": d_euc_posto,
                    "d_rede_m": d_rede_m,
                    "razao": razao,
                    "semivar": semivar,
                })
            )

    return pares


def distancias_rede_geometria_real(
    grafo_ou_proj: Any,
    postos_ou_pontos: Any = None,
    y: Any = None,
) -> list[ParPontos]:
    """Calcula distâncias de rede (Dijkstra) e euclidianas na linhagem geometria_real (Decisão 1).

    Reduz arestas paralelas ao menor peso por par não ordenado de nós antes do Dijkstra e
    descarta laços u == v, eliminando a inflação indevida de distâncias causada pela soma de
    arestas paralelas no scipy.sparse.csr_matrix. Mantém estritamente idênticas as demais
    guardas e a estrutura de retorno de `distancias_rede`.
    """
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph

    if postos_ou_pontos is None:
        grafo = grafo_ou_proj.grafo if hasattr(grafo_ou_proj, "grafo") else grafo_ou_proj[0]
        postos = grafo_ou_proj.postos if hasattr(grafo_ou_proj, "postos") else grafo_ou_proj[1]
    else:
        grafo = grafo_ou_proj
        if len(postos_ou_pontos) > 0 and hasattr(postos_ou_pontos[0], "no_id"):
            postos = postos_ou_pontos
        else:
            res = projetar_pontos_geometria_real(grafo, postos_ou_pontos)
            grafo, postos = res.grafo, res.postos

    n_p = len(postos)
    if n_p < 2:
        return []

    # Constrói matriz de adjacência reduzindo paralelas ao menor peso
    max_nid = max(grafo.nos.keys()) if grafo.nos else 0
    n_nodes = max_nid + 1

    menores_pesos: dict[tuple[int, int], float] = {}
    for u, v, w in grafo.arestas:
        if u == v:
            continue
        par = (min(u, v), max(u, v))
        peso = float(w)
        if par not in menores_pesos or peso < menores_pesos[par]:
            menores_pesos[par] = peso

    row: list[int] = []
    col: list[int] = []
    data: list[float] = []

    for (u, v), w in menores_pesos.items():
        row.extend([u, v])
        col.extend([v, u])
        data.extend([w, w])

    matriz_adj = sp.csr_matrix((data, (row, col)), shape=(n_nodes, n_nodes))
    node_indices = [p.no_id for p in postos]
    dists_dijkstra = csgraph.dijkstra(matriz_adj, directed=False, indices=node_indices)

    pares: list[ParPontos] = []
    for i in range(n_p):
        p_a = postos[i]
        for j in range(i + 1, n_p):
            p_b = postos[j]
            d_rede = dists_dijkstra[i, p_b.no_id]
            conectado = 1 if np.isfinite(d_rede) else 0

            d_euc = math.hypot(p_a.x_proj - p_b.x_proj, p_a.y_proj - p_b.y_proj)
            d_euc_posto = math.hypot(p_a.x_orig - p_b.x_orig, p_a.y_orig - p_b.y_orig)

            if conectado == 1:
                d_rede_m = float(d_rede)
                if d_euc < 1e-9:
                    razao = 1.0
                else:
                    razao = d_rede_m / d_euc

                if razao < 1.0 - 1e-9:
                    raise ValueError(f"Razão d_rede / d_euclid < 1 detectada: {razao:.6f}")
                razao = max(1.0, float(razao))
            else:
                d_rede_m = None
                razao = None

            semivar = None
            if y is not None:
                if isinstance(y, dict):
                    y_a = y.get(p_a.id_posto)
                    y_b = y.get(p_b.id_posto)
                else:
                    y_a = y[i] if i < len(y) else None
                    y_b = y[j] if j < len(y) else None

                if y_a is not None and y_b is not None:
                    semivar = 0.5 * (float(y_a) - float(y_b)) ** 2

            pares.append(
                ParPontos({
                    "id_posto_a": p_a.id_posto,
                    "id_posto_b": p_b.id_posto,
                    "br_a": p_a.br,
                    "br_b": p_b.br,
                    "mesma_br": 1 if p_a.br and p_a.br == p_b.br else 0,
                    "componente_a": p_a.componente,
                    "componente_b": p_b.componente,
                    "conectado": conectado,
                    "d_euclid_m": d_euc,
                    "d_euclid_posto_m": d_euc_posto,
                    "d_rede_m": d_rede_m,
                    "razao": razao,
                    "semivar": semivar,
                })
            )

    return pares


# ---------------------------------------------------------------------------
# 6. Variograma empírico em classes de igual frequência (Decisão 7)
# ---------------------------------------------------------------------------

def variograma_classes(
    d: Sequence[float],
    semivar: Sequence[float],
    n_classes: int = N_CLASSES,
    min_pares: int = MIN_PARES,
) -> list[ClasseVariograma]:
    """Calcula semivariograma empírico em n_classes de igual frequência (Decisão 7)."""
    import numpy as np

    d_arr = np.asarray(d, dtype=float)
    s_arr = np.asarray(semivar, dtype=float)

    if len(d_arr) != len(s_arr):
        raise ValueError("d e semivar devem ter o mesmo comprimento")

    valid_mask = np.isfinite(d_arr) & np.isfinite(s_arr)
    d_valid = d_arr[valid_mask]
    s_valid = s_arr[valid_mask]

    n_total = len(d_valid)
    if n_total == 0:
        return []

    order = np.argsort(d_valid)
    chunks = np.array_split(order, n_classes)

    classes: list[ClasseVariograma] = []
    for k, chunk_idx in enumerate(chunks, start=1):
        n_p = len(chunk_idx)
        if n_p == 0:
            c = ClasseVariograma({
                "classe": k,
                "h_min": float("nan"),
                "h_max": float("nan"),
                "h_medio": float("nan"),
                "n_pares": 0,
                "gamma": float("nan"),
                "abaixo_min_pares": 1,
                "indices_pares": chunk_idx,
                "env_p025": None,
                "env_p975": None,
                "abaixo_envelope": None,
            })
        else:
            d_c = d_valid[chunk_idx]
            s_c = s_valid[chunk_idx]
            c = ClasseVariograma({
                "classe": k,
                "h_min": float(np.min(d_c)),
                "h_max": float(np.max(d_c)),
                "h_medio": float(np.mean(d_c)),
                "n_pares": int(n_p),
                "gamma": float(np.mean(s_c)),
                "abaixo_min_pares": 1 if n_p < min_pares else 0,
                "indices_pares": chunk_idx,
                "env_p025": None,
                "env_p975": None,
                "abaixo_envelope": None,
            })
        classes.append(c)

    return classes


# ---------------------------------------------------------------------------
# 7. Envelope por permutação (Decisão 7)
# ---------------------------------------------------------------------------

def envelope_permutacao(
    y: Any,
    pares: Any,
    classes_por_metrica: Any,
    n_perm: int = N_PERM,
    semente: int = SEMENTE,
) -> Any:
    """Calcula envelope do variograma por permutações de y com classes fixas (Decisão 7)."""
    import numpy as np

    rng = np.random.default_rng(semente)

    if isinstance(y, dict):
        post_ids = sorted(y.keys())
        y_vals = np.array([float(y[pid]) for pid in post_ids], dtype=float)
        pid_to_idx = {pid: i for i, pid in enumerate(post_ids)}
    else:
        y_vals = np.asarray(y, dtype=float)
        pid_to_idx = {i: i for i in range(len(y_vals))}

    n_posts = len(y_vals)

    is_single_metric = isinstance(classes_por_metrica, list)
    if is_single_metric:
        dict_classes = {"metrica": classes_por_metrica}
        dict_pares = {"metrica": pares}
    else:
        dict_classes = classes_por_metrica
        if isinstance(pares, dict):
            dict_pares = pares
        else:
            dict_pares = {}
            for m in dict_classes:
                if m in ("rede", "euclidiana"):
                    dict_pares[m] = [p for p in pares if getattr(p, "conectado", p.get("conectado", 0)) == 1]
                else:
                    dict_pares[m] = list(pares)

    pair_endpoints: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for m, m_pares in dict_pares.items():
        u_list: list[int] = []
        v_list: list[int] = []
        for p in m_pares:
            pa = getattr(p, "id_posto_a", p.get("id_posto_a"))
            pb = getattr(p, "id_posto_b", p.get("id_posto_b"))
            u_list.append(pid_to_idx[pa])
            v_list.append(pid_to_idx[pb])
        pair_endpoints[m] = (np.array(u_list, dtype=int), np.array(v_list, dtype=int))

    gamma_perms = {
        m: np.zeros((n_perm, len(cls_list)), dtype=float)
        for m, cls_list in dict_classes.items()
    }

    for p in range(n_perm):
        perm = rng.permutation(n_posts)
        y_p = y_vals[perm]

        for m, cls_list in dict_classes.items():
            u_arr, v_arr = pair_endpoints[m]
            semivar_perm = 0.5 * (y_p[u_arr] - y_p[v_arr]) ** 2

            for k, c in enumerate(cls_list):
                idx_c = c.get("indices_pares")
                if idx_c is not None and len(idx_c) > 0:
                    gamma_perms[m][p, k] = np.mean(semivar_perm[idx_c])
                else:
                    gamma_perms[m][p, k] = np.nan

    for m, cls_list in dict_classes.items():
        for k, c in enumerate(cls_list):
            gp = gamma_perms[m][:, k]
            gp_valid = gp[np.isfinite(gp)]
            if len(gp_valid) > 0:
                p025 = float(np.percentile(gp_valid, 2.5))
                p975 = float(np.percentile(gp_valid, 97.5))
                c["env_p025"] = p025
                c["env_p975"] = p975
                gamma_val = c.get("gamma")
                if gamma_val is not None and np.isfinite(gamma_val):
                    c["abaixo_envelope"] = 1 if gamma_val < p025 else 0
                else:
                    c["abaixo_envelope"] = 0
            else:
                c["env_p025"] = float("nan")
                c["env_p975"] = float("nan")
                c["abaixo_envelope"] = 0

    if is_single_metric:
        return dict_classes["metrica"]
    return dict_classes


# ---------------------------------------------------------------------------
# 8. Regra mecânica de veredito (Decisão 7)
# ---------------------------------------------------------------------------

def veredito(
    resumo: Any = None,
    *,
    n_pares_conectados: int | None = None,
    mediana_razao_proximos: float | None = None,
    razao_proxima_de_1: bool | None = None,
    tem_estrutura_rede: bool | None = None,
    tem_estrutura_euclidiana: bool | None = None,
    min_pares: int = MIN_PARES,
    razao_limiar: float = RAZAO_LIMIAR,
) -> ResultadoVeredito:
    """Emite veredito mecânico (segue / nao_compensa) a partir dos critérios R1 e R2 (Decisão 7)."""
    if isinstance(resumo, dict):
        if "rede" in resumo and isinstance(resumo["rede"], dict):
            r_rede = resumo["rede"]
            if n_pares_conectados is None:
                n_pares_conectados = r_rede.get("n_pares", r_rede.get("n_pares_conectados"))
            if mediana_razao_proximos is None:
                mediana_razao_proximos = r_rede.get("mediana_razao_proximos")
            if tem_estrutura_rede is None:
                tem_estrutura_rede = r_rede.get("tem_estrutura")
        if "euclidiana" in resumo and isinstance(resumo["euclidiana"], dict):
            r_euc = resumo["euclidiana"]
            if tem_estrutura_euclidiana is None:
                tem_estrutura_euclidiana = r_euc.get("tem_estrutura")

        if n_pares_conectados is None:
            n_pares_conectados = resumo.get("n_pares_conectados", resumo.get("n_pares"))
        if mediana_razao_proximos is None:
            mediana_razao_proximos = resumo.get("mediana_razao_proximos")
        if razao_proxima_de_1 is None:
            razao_proxima_de_1 = resumo.get("razao_proxima_de_1")
        if tem_estrutura_rede is None:
            tem_estrutura_rede = resumo.get("tem_estrutura_rede")
        if tem_estrutura_euclidiana is None:
            tem_estrutura_euclidiana = resumo.get("tem_estrutura_euclidiana")

    poucos_pares = bool(n_pares_conectados is not None and n_pares_conectados < 3 * min_pares)

    if razao_proxima_de_1 is not None:
        razao_prox = bool(razao_proxima_de_1)
    elif mediana_razao_proximos is not None:
        razao_prox = bool(mediana_razao_proximos <= razao_limiar)
    else:
        razao_prox = False

    r2_rede = bool(tem_estrutura_rede)
    r2_euc = bool(tem_estrutura_euclidiana)

    if r2_rede and not razao_prox and not poucos_pares:
        return ResultadoVeredito("segue", "", n_pares=n_pares_conectados)

    motivos: list[str] = []
    if poucos_pares:
        motivos.append("poucos_pares_conectados")
    if razao_prox:
        motivos.append("razao_proxima_de_1")
    if not r2_rede:
        if not r2_euc:
            motivos.append("sem_estrutura_nenhuma")
        else:
            motivos.append("sem_estrutura_rede")

    return ResultadoVeredito(
        "nao_compensa",
        ";".join(motivos),
        n_pares=n_pares_conectados,
        razao_proxima_de_1=razao_prox,
        tem_estrutura_rede=r2_rede,
        tem_estrutura_euclidiana=r2_euc,
    )


# ---------------------------------------------------------------------------
# 9. Suporte, proveniência e correspondência de postos (Decisões 1, 3, 8)
# ---------------------------------------------------------------------------

def calcular_sha256(caminho: pathlib.Path | str) -> str:
    """Calcula o hash SHA-256 de um arquivo em disco."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def obter_git_commit(cwd: pathlib.Path = ROOT) -> str:
    """Obtém o hash SHA-1 do commit atual do Git."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=cwd,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return ""


def obter_versoes() -> dict[str, str]:
    """Obtém versões instaladas das dependências científicas/espaciais."""
    versoes: dict[str, str] = {}
    for mod_name in ("numpy", "scipy", "pyproj", "shapely", "pyogrio"):
        try:
            mod = __import__(mod_name)
            versoes[mod_name] = getattr(mod, "__version__", "")
        except ImportError:
            pass
    return versoes


def conferir_entradas(
    manifest_path: pathlib.Path,
    entradas: dict[str, pathlib.Path],
) -> dict[str, str]:
    """Confere os hashes SHA-256 das entradas contra o manifest e calcula hashes locais."""
    with open(manifest_path, encoding="utf-8") as f:
        manifest_data = json.load(f)

    arquivos_manifest = {
        a["arquivo_local"]: a["sha256"]
        for a in manifest_data.get("arquivos", [])
        if "arquivo_local" in a and "sha256" in a
    }

    hashes: dict[str, str] = {}
    for nome, path in entradas.items():
        if not path.exists():
            raise ValueError(f"ERRO DURO: arquivo de entrada não existe: {path}")

        sha_real = calcular_sha256(path)
        hashes[nome] = sha_real

        try:
            rel = str(path.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            rel = ""

        if rel in arquivos_manifest:
            sha_esp = arquivos_manifest[rel]
            if sha_real != sha_esp:
                raise ValueError(
                    f"ERRO DURO: sha256 divergente para {rel}: esperado {sha_esp}, obtido {sha_real}"
                )

    return hashes


def correspondencia_postos(
    postos_c2: Sequence[dict[str, Any]],
    casamentos: dict[str, dict[str, Any]],
    links_vgeo: dict[int, Any],
    feicoes_snv_map: dict[str, Any],
    codigos_superpostos: set[str],
    tol_corresp: float = TOL_CORRESP_M,
) -> list[dict[str, Any]]:
    """Monta a correspondência 202401A ↔ 202507A para os postos do recorte (Decisão 3)."""
    import pyproj
    import shapely.geometry

    transformer = pyproj.Transformer.from_crs("EPSG:4674", "EPSG:5880", always_xy=True)

    registros: list[dict[str, Any]] = []
    for p in postos_c2:
        pid = p["id_posto"]
        c_info = casamentos.get(pid)
        if not c_info:
            raise ValueError(f"Posto {pid} não encontrado no casamento")

        id_pnct = int(c_info["id_pnct"])
        snv_link = str(c_info.get("codigo_snv_link", "") or "").strip()
        br = str(c_info.get("br", "") or "").strip()
        uf = str(c_info.get("uf", "") or "").strip()
        versao_snv_posto = str(c_info.get("versao_snv_posto", "") or "").strip()
        n_cands = str(c_info.get("n_candidatos_snv", "") or "").strip()
        classifica = str(c_info.get("classifica_link", "") or "").strip()

        lon = float(c_info["lon"])
        lat = float(c_info["lat"])
        px, py = transformer.transform(lon, lat)
        pt_posto = shapely.geometry.Point(px, py)

        feat_2025 = feicoes_snv_map.get(snv_link)
        if feat_2025 is None:
            corresp = "codigo_ausente"
            vl_2025 = ""
            h_dir = None
            d_p = None
            sup = 0
        else:
            vl_2025 = snv_link
            geom_2025 = _get_geometry(feat_2025)

            link_obj = links_vgeo.get(id_pnct)
            geom_vgeo = getattr(link_obj, "geom", None) if link_obj else None

            coords: list[tuple[float, float]] = []
            if geom_vgeo is not None and not geom_vgeo.is_empty:
                if geom_vgeo.geom_type == "LineString":
                    coords = list(geom_vgeo.coords)
                elif geom_vgeo.geom_type == "MultiLineString":
                    for part in geom_vgeo.geoms:
                        coords.extend(part.coords)

            if coords and geom_2025 is not None and not geom_2025.is_empty:
                h_dir = max(shapely.geometry.Point(c).distance(geom_2025) for c in coords)
            else:
                h_dir = None

            if geom_2025 is not None and not geom_2025.is_empty:
                d_p = float(pt_posto.distance(geom_2025))
            else:
                d_p = None

            if h_dir is not None and h_dir <= tol_corresp:
                corresp = "corresponde"
            else:
                corresp = "codigo_igual_geometria_difere"

            desc = str(_get_attr(feat_2025, "desc_coinc", "-") or "-")
            sup = 1 if desc == "Coinc" or snv_link in codigos_superpostos else 0

        registros.append({
            "id_posto": pid,
            "id_pnct": str(id_pnct),
            "br": br,
            "uf": uf,
            "codigo_snv_link": snv_link,
            "vl_codigo_2025": vl_2025,
            "correspondencia": corresp,
            "hausdorff_dir_m": h_dir,
            "dist_posto_trecho_m": d_p,
            "versao_snv_posto": versao_snv_posto,
            "n_candidatos_snv": n_cands,
            "classifica_link": classifica,
            "superposto": sup,
            "x_5880": px,
            "y_5880": py,
        })

    n_ausentes = sum(1 for r in registros if r["correspondencia"] == "codigo_ausente")
    if n_ausentes > 0:
        raise ValueError(f"ERRO DURO: {n_ausentes} códigos ausentes sem relatar")

    return registros


def gravar_prov_json(
    caminho_csv: pathlib.Path,
    caminho_prov: pathlib.Path,
    entradas_paths: dict[str, pathlib.Path],
    n_linhas: int,
    commit: str,
    constantes: dict[str, Any],
    versoes: dict[str, str],
) -> str:
    """Gera e grava o arquivo de proveniência .prov.json."""
    csv_hash = calcular_sha256(caminho_csv)
    entradas_dict: dict[str, dict[str, Any]] = {}
    for nome, path in entradas_paths.items():
        entradas_dict[nome] = {
            "caminho": str(path.resolve()),
            "sha256": calcular_sha256(path),
            "commit": commit,
        }
    conteudo = {
        "script": "bin/network_kriging_preteste.py",
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas_dict,
        "constantes": constantes,
        "versoes": versoes,
        "csv_sha256": csv_hash,
        "sha256": csv_hash,
        "linhas": n_linhas,
    }
    caminho_prov.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho_prov, "w", encoding="utf-8") as f:
        json.dump(conteudo, f, indent=2)
        f.write("\n")
    return csv_hash


# ---------------------------------------------------------------------------
# 10. Pipeline completo e CLI (Decisões 3, 6, 8)
# ---------------------------------------------------------------------------

def executar_pipeline(
    caminho_c2: pathlib.Path = DEFAULT_C2_CSV,
    caminho_casamento: pathlib.Path = DEFAULT_CASAMENTO_CSV,
    caminho_geojson: pathlib.Path = DEFAULT_GEOJSON,
    caminho_vmda_zip: pathlib.Path = DEFAULT_VMDA_ZIP,
    manifest_path: pathlib.Path = DEFAULT_MANIFEST,
    saida_pares: pathlib.Path = DEFAULT_SAIDA_PARES,
    saida_variograma: pathlib.Path = DEFAULT_SAIDA_VARIOGRAMA,
    saida_resumo: pathlib.Path = DEFAULT_SAIDA_RESUMO,
    saida_diagnostico: pathlib.Path = DEFAULT_SAIDA_DIAGNOSTICO,
    saida_postos: pathlib.Path = DEFAULT_SAIDA_POSTOS,
    saida_superposicao: pathlib.Path = DEFAULT_SAIDA_SUPERPOSICAO,
    semente: int = SEMENTE,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Executa o pipeline completo de diagnóstico topológico e pré-teste."""
    import numpy as np
    import pyogrio
    from bin.pnct_casamento_postos import carregar_camadas

    # 1. Conferência das entradas e hashes SHA-256 (Decisão 8)
    entradas_map = {
        "c2": caminho_c2,
        "postos_casamento": caminho_casamento,
        "dnit_snv_corredores": caminho_geojson,
        "vmda_modelagem_2025": caminho_vmda_zip,
    }
    conferir_entradas(manifest_path, entradas_map)

    # 2. Leitura e reprojeção do GeoJSON SNV dos corredores para EPSG:5880
    gdf_snv = pyogrio.read_dataframe(caminho_geojson).to_crs(epsg=5880)
    feicoes_todas = [row.to_dict() for _, row in gdf_snv.iterrows()]
    extensao_bruta_km = sum(
        _get_geometry(f).length for f in feicoes_todas
        if _get_geometry(f) is not None
    ) / 1000.0

    # 3. Deduplicação de superposição (Decisão 4)
    mantidas, linhas_superposicao = deduplicar(
        feicoes_todas,
        tol_superposicao=TOL_SUPERPOSICAO_M,
        frac_superposicao=FRAC_SUPERPOSICAO,
    )
    codigos_removidos = {
        str(s["vl_codigo"]) for s in linhas_superposicao if s.get("removida") == 1
    }
    extensao_dedup_km = sum(
        _get_geometry(f).length for f in mantidas
        if _get_geometry(f) is not None
    ) / 1000.0

    # 4. Carregar camadas VGeo e postos
    raw_vmda_dir = caminho_vmda_zip.parent
    links24, _ = carregar_camadas(raw_vmda_dir)

    with open(caminho_c2, encoding="utf-8") as f:
        postos_c2 = [r for r in csv.DictReader(f) if r.get("esquema") == "loocv"]

    if len(postos_c2) != 33:
        raise ValueError(f"ERRO DURO: esperados 33 postos do C2, obtidos {len(postos_c2)}")

    with open(caminho_casamento, encoding="utf-8") as f:
        casamentos = {
            r["id_posto"]: r for r in csv.DictReader(f)
            if r.get("ano_camada") == "2025"
        }

    feicoes_snv_map = {
        str(_get_attr(f, "vl_codigo")): f for f in feicoes_todas
    }

    # 5. Montar correspondência 202401A ↔ 202507A (Decisão 3)
    registros_postos = correspondencia_postos(
        postos_c2=postos_c2,
        casamentos=casamentos,
        links_vgeo=links24,
        feicoes_snv_map=feicoes_snv_map,
        codigos_superpostos=codigos_removidos,
        tol_corresp=TOL_CORRESP_M,
    )

    pontos_para_proj = [
        {
            "id_posto": r["id_posto"],
            "br": r["br"],
            "x": r["x_5880"],
            "y": r["y_5880"],
        }
        for r in registros_postos
    ]

    # 6. Diagnóstico topológico por tolerância de snapping (Decisão 5)
    diagnostico_linhas: list[dict[str, Any]] = []
    grafo_primaria: Grafo | None = None
    res_proj_prim: ResultadoProjecao | None = None

    for tol in TOLERANCIAS_FOLGA_M:
        g = montar_grafo(mantidas, tol_folga=tol, grade_noding=GRADE_NODING_M)
        comps = componentes(g)
        proj_t = projetar_pontos(g, pontos_para_proj)
        pares_t = distancias_rede(proj_t)

        n_comps_posto = len(set(p.componente for p in proj_t.postos if p.componente))
        n_pares_con = sum(1 for p in pares_t if p.get("conectado", 0) == 1)
        maior_comp_km = comps[0].extensao_km if comps else 0.0

        if g.folgas:
            f50 = float(np.percentile(g.folgas, 50))
            f90 = float(np.percentile(g.folgas, 90))
        else:
            f50, f90 = 0.0, 0.0

        is_primaria = 1 if tol == TOL_FOLGA_PRIMARIA_M else 0
        diag_row = {
            "tolerancia_m": int(tol),
            "primaria": is_primaria,
            "n_feicoes": len(feicoes_todas),
            "n_removidas_superposicao": len(codigos_removidos),
            "extensao_bruta_km": f"{extensao_bruta_km:.3f}",
            "extensao_dedup_km": f"{extensao_dedup_km:.3f}",
            "n_nos": len(g.nos),
            "n_arestas": len(g.arestas),
            "n_ligacoes_folga": len(g.ligacoes_folga),
            "n_componentes": len(comps),
            "maior_componente_km": f"{maior_comp_km:.3f}",
            "n_entroncamentos": g.n_entroncamentos,
            "n_pontas": g.n_pontas,
            "folga_p50_m": f"{f50:.2f}",
            "folga_p90_m": f"{f90:.2f}",
            "n_componentes_com_posto": n_comps_posto,
            "n_pares_conectados": n_pares_con,
        }
        diagnostico_linhas.append(diag_row)

        if is_primaria == 1:
            grafo_primaria = g
            res_proj_prim = proj_t

    if grafo_primaria is None or res_proj_prim is None:
        raise ValueError("Grafo primário não foi construído")

    n_prim = sum(1 for r in diagnostico_linhas if r["primaria"] == 1)
    if n_prim != 1:
        raise ValueError(f"ERRO DURO: esperada 1 linha primaria=1, obtido {n_prim}")

    # 7. Postos no grafo e tabela de postos (Decisão 6)
    mapa_proj = {p.id_posto: p for p in res_proj_prim.postos}
    linhas_postos: list[dict[str, Any]] = []
    for r in registros_postos:
        p_proj = mapa_proj[r["id_posto"]]
        linhas_postos.append({
            "id_posto": r["id_posto"],
            "id_pnct": r["id_pnct"],
            "br": r["br"],
            "uf": r["uf"],
            "codigo_snv_link": r["codigo_snv_link"],
            "vl_codigo_2025": r["vl_codigo_2025"],
            "correspondencia": r["correspondencia"],
            "hausdorff_dir_m": f"{r['hausdorff_dir_m']:.2f}" if r["hausdorff_dir_m"] is not None else "",
            "dist_posto_trecho_m": f"{r['dist_posto_trecho_m']:.2f}" if r["dist_posto_trecho_m"] is not None else "",
            "dist_snap_rede_m": f"{p_proj.dist_snap_rede_m:.2f}",
            "componente": p_proj.componente,
            "versao_snv_posto": r["versao_snv_posto"],
            "n_candidatos_snv": r["n_candidatos_snv"],
            "classifica_link": r["classifica_link"],
            "superposto": r["superposto"],
        })

    if len(linhas_postos) != 33:
        raise ValueError(f"ERRO DURO: esperadas 33 linhas em postos, obtido {len(linhas_postos)}")

    # 8. Pares de postos, distâncias e semivariância (Decisão 6 e 7)
    y_dict = {
        row["id_posto"]: math.log(float(row["vmda_medido"]))
        for row in postos_c2
    }
    pares = distancias_rede(res_proj_prim, y=y_dict)

    if len(pares) != 528:
        raise ValueError(f"ERRO DURO: esperados 528 pares, obtido {len(pares)}")

    linhas_pares: list[dict[str, Any]] = []
    for p in pares:
        con = p["conectado"]
        if con == 1:
            if p["razao"] < 1.0 - 1e-9:
                raise ValueError(f"ERRO DURO: razão < 1 detectada ({p['razao']})")
        linhas_pares.append({
            "id_posto_a": p["id_posto_a"],
            "id_posto_b": p["id_posto_b"],
            "br_a": p["br_a"],
            "br_b": p["br_b"],
            "mesma_br": p["mesma_br"],
            "componente_a": p["componente_a"],
            "componente_b": p["componente_b"],
            "conectado": con,
            "d_euclid_m": f"{p['d_euclid_m']:.2f}",
            "d_euclid_posto_m": f"{p['d_euclid_posto_m']:.2f}",
            "d_rede_m": f"{p['d_rede_m']:.2f}" if con == 1 else "",
            "razao": f"{p['razao']:.6f}" if con == 1 else "",
            "semivar": f"{p['semivar']:.6f}" if p.get("semivar") is not None else "",
        })

    # 9. Variogramas empíricos e envelope por permutação (Decisão 7)
    pares_con = [p for p in pares if p["conectado"] == 1]
    d_rede = [p["d_rede_m"] for p in pares_con]
    s_rede = [p["semivar"] for p in pares_con]
    cls_rede = variograma_classes(d_rede, s_rede, n_classes=N_CLASSES, min_pares=MIN_PARES)

    d_euc = [p["d_euclid_m"] for p in pares_con]
    s_euc = [p["semivar"] for p in pares_con]
    cls_euc = variograma_classes(d_euc, s_euc, n_classes=N_CLASSES, min_pares=MIN_PARES)

    d_euc_todos = [p["d_euclid_m"] for p in pares]
    s_euc_todos = [p["semivar"] for p in pares]
    cls_euc_todos = variograma_classes(d_euc_todos, s_euc_todos, n_classes=N_CLASSES, min_pares=MIN_PARES)

    classes_dict = {
        "rede": cls_rede,
        "euclidiana": cls_euc,
        "euclidiana_todos": cls_euc_todos,
    }
    pares_dict = {
        "rede": pares_con,
        "euclidiana": pares_con,
        "euclidiana_todos": pares,
    }
    envelope_permutacao(y_dict, pares_dict, classes_dict, n_perm=n_perm, semente=semente)

    linhas_variograma: list[dict[str, Any]] = []
    for metrica, cls_list in classes_dict.items():
        for c in cls_list:
            linhas_variograma.append({
                "metrica": metrica,
                "classe": c["classe"],
                "h_min": f"{c['h_min']:.2f}" if not math.isnan(c["h_min"]) else "",
                "h_max": f"{c['h_max']:.2f}" if not math.isnan(c["h_max"]) else "",
                "h_medio": f"{c['h_medio']:.2f}" if not math.isnan(c["h_medio"]) else "",
                "n_pares": c["n_pares"],
                "gamma": f"{c['gamma']:.6f}" if not math.isnan(c["gamma"]) else "",
                "abaixo_min_pares": c["abaixo_min_pares"],
                "env_p025": f"{c['env_p025']:.6f}" if c["env_p025"] is not None and not math.isnan(c["env_p025"]) else "",
                "env_p975": f"{c['env_p975']:.6f}" if c["env_p975"] is not None and not math.isnan(c["env_p975"]) else "",
                "abaixo_envelope": c["abaixo_envelope"],
            })

    # 10. Resumo e veredito mecânico (Decisão 7)
    pares_con_ord = sorted(pares_con, key=lambda p: p["d_euclid_m"])
    n_prox = int(math.ceil(len(pares_con_ord) * FRAC_PROXIMOS))
    prox = pares_con_ord[:n_prox]
    mediana_razao = float(np.median([p["razao"] for p in prox])) if prox else 1.0

    r2_rede_count = sum(1 for c in cls_rede[:3] if c.get("abaixo_envelope") == 1)
    tem_est_rede = r2_rede_count >= 2

    r2_euc_count = sum(1 for c in cls_euc[:3] if c.get("abaixo_envelope") == 1)
    tem_est_euc = r2_euc_count >= 2

    r2_todos_count = sum(1 for c in cls_euc_todos[:3] if c.get("abaixo_envelope") == 1)
    tem_est_todos = r2_todos_count >= 2

    resumo_dados = {
        "rede": {
            "n_pares": len(pares_con),
            "mediana_razao_proximos": mediana_razao,
            "n_classes_abaixo_envelope_3prim": r2_rede_count,
            "tem_estrutura": tem_est_rede,
        },
        "euclidiana": {
            "n_pares": len(pares_con),
            "mediana_razao_proximos": None,
            "n_classes_abaixo_envelope_3prim": r2_euc_count,
            "tem_estrutura": tem_est_euc,
        },
        "euclidiana_todos": {
            "n_pares": len(pares),
            "mediana_razao_proximos": None,
            "n_classes_abaixo_envelope_3prim": r2_todos_count,
            "tem_estrutura": tem_est_todos,
        },
    }
    v = veredito(resumo_dados)

    linhas_resumo: list[dict[str, Any]] = [
        {
            "metrica": "rede",
            "n_pares": len(pares_con),
            "mediana_razao_proximos": f"{mediana_razao:.4f}",
            "n_classes_abaixo_envelope_3prim": r2_rede_count,
            "tem_estrutura": 1 if tem_est_rede else 0,
            "veredito": "",
            "motivo": "",
        },
        {
            "metrica": "euclidiana",
            "n_pares": len(pares_con),
            "mediana_razao_proximos": "",
            "n_classes_abaixo_envelope_3prim": r2_euc_count,
            "tem_estrutura": 1 if tem_est_euc else 0,
            "veredito": "",
            "motivo": "",
        },
        {
            "metrica": "euclidiana_todos",
            "n_pares": len(pares),
            "mediana_razao_proximos": "",
            "n_classes_abaixo_envelope_3prim": r2_todos_count,
            "tem_estrutura": 1 if tem_est_todos else 0,
            "veredito": "",
            "motivo": "",
        },
        {
            "metrica": "veredito",
            "n_pares": len(pares_con),
            "mediana_razao_proximos": f"{mediana_razao:.4f}",
            "n_classes_abaixo_envelope_3prim": "",
            "tem_estrutura": "",
            "veredito": v.veredito,
            "motivo": v.motivo,
        },
    ]

    # 11. Gravação dos 6 CSVs
    for p_out in (
        saida_superposicao, saida_diagnostico, saida_postos,
        saida_pares, saida_variograma, saida_resumo
    ):
        p_out.parent.mkdir(parents=True, exist_ok=True)

    with open(saida_superposicao, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "vl_codigo", "vl_br", "sg_uf", "desc_coinc", "ds_coinc",
            "extensao_km", "frac_superposta", "removida"
        ], lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_superposicao)

    with open(saida_diagnostico, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "tolerancia_m", "primaria", "n_feicoes", "n_removidas_superposicao",
            "extensao_bruta_km", "extensao_dedup_km", "n_nos", "n_arestas",
            "n_ligacoes_folga", "n_componentes", "maior_componente_km",
            "n_entroncamentos", "n_pontas", "folga_p50_m", "folga_p90_m",
            "n_componentes_com_posto", "n_pares_conectados"
        ], lineterminator="\n")
        w.writeheader()
        w.writerows(diagnostico_linhas)

    with open(saida_postos, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id_posto", "id_pnct", "br", "uf", "codigo_snv_link", "vl_codigo_2025",
            "correspondencia", "hausdorff_dir_m", "dist_posto_trecho_m",
            "dist_snap_rede_m", "componente", "versao_snv_posto",
            "n_candidatos_snv", "classifica_link", "superposto"
        ], lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_postos)

    with open(saida_pares, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id_posto_a", "id_posto_b", "br_a", "br_b", "mesma_br",
            "componente_a", "componente_b", "conectado", "d_euclid_m",
            "d_euclid_posto_m", "d_rede_m", "razao", "semivar"
        ], lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_pares)

    with open(saida_variograma, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "metrica", "classe", "h_min", "h_max", "h_medio", "n_pares",
            "gamma", "abaixo_min_pares", "env_p025", "env_p975", "abaixo_envelope"
        ], lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_variograma)

    with open(saida_resumo, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "metrica", "n_pares", "mediana_razao_proximos",
            "n_classes_abaixo_envelope_3prim", "tem_estrutura", "veredito", "motivo"
        ], lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_resumo)

    # 12. Gravação dos 6 .prov.json
    commit_atual = obter_git_commit(ROOT)
    versoes = obter_versoes()
    constantes_map = {
        "crs_metrico": CRS_METRICO,
        "tol_superposicao_m": TOL_SUPERPOSICAO_M,
        "frac_superposicao": FRAC_SUPERPOSICAO,
        "grade_noding_m": GRADE_NODING_M,
        "tolerancias_folga_m": list(TOLERANCIAS_FOLGA_M),
        "tol_folga_primaria_m": TOL_FOLGA_PRIMARIA_M,
        "tol_corresp_m": TOL_CORRESP_M,
        "n_classes": N_CLASSES,
        "min_pares": MIN_PARES,
        "n_perm": n_perm,
        "semente": semente,
        "frac_proximos": FRAC_PROXIMOS,
        "razao_limiar": RAZAO_LIMIAR,
    }

    prov_sup = saida_superposicao.with_name(saida_superposicao.stem + ".prov.json")
    prov_diag = saida_diagnostico.with_name(saida_diagnostico.stem + ".prov.json")
    prov_pos = saida_postos.with_name(saida_postos.stem + ".prov.json")
    prov_par = saida_pares.with_name(saida_pares.stem + ".prov.json")
    prov_var = saida_variograma.with_name(saida_variograma.stem + ".prov.json")
    prov_res = saida_resumo.with_name(saida_resumo.stem + ".prov.json")

    sha_sup = gravar_prov_json(saida_superposicao, prov_sup, entradas_map, len(linhas_superposicao), commit_atual, constantes_map, versoes)
    sha_diag = gravar_prov_json(saida_diagnostico, prov_diag, entradas_map, len(diagnostico_linhas), commit_atual, constantes_map, versoes)
    sha_pos = gravar_prov_json(saida_postos, prov_pos, entradas_map, len(linhas_postos), commit_atual, constantes_map, versoes)
    sha_par = gravar_prov_json(saida_pares, prov_par, entradas_map, len(linhas_pares), commit_atual, constantes_map, versoes)
    sha_var = gravar_prov_json(saida_variograma, prov_var, entradas_map, len(linhas_variograma), commit_atual, constantes_map, versoes)
    sha_res = gravar_prov_json(saida_resumo, prov_res, entradas_map, len(linhas_resumo), commit_atual, constantes_map, versoes)

    return {
        "n_postos": len(linhas_postos),
        "n_pares": len(linhas_pares),
        "veredito": v.veredito,
        "motivo": v.motivo,
        "sha_superposicao": sha_sup,
        "sha_diagnostico": sha_diag,
        "sha_postos": sha_pos,
        "sha_pares": sha_par,
        "sha_variograma": sha_var,
        "sha_resumo": sha_res,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pré-teste e diagnóstico topológico para kriging em rede viária (PNCT 2025)"
    )
    parser.add_argument("--c2", type=pathlib.Path, default=DEFAULT_C2_CSV)
    parser.add_argument("--casamento", type=pathlib.Path, default=DEFAULT_CASAMENTO_CSV)
    parser.add_argument("--geojson", type=pathlib.Path, default=DEFAULT_GEOJSON)
    parser.add_argument("--vmda-zip", type=pathlib.Path, default=DEFAULT_VMDA_ZIP)
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--saida-pares", type=pathlib.Path, default=DEFAULT_SAIDA_PARES)
    parser.add_argument("--saida-variograma", type=pathlib.Path, default=DEFAULT_SAIDA_VARIOGRAMA)
    parser.add_argument("--saida-resumo", type=pathlib.Path, default=DEFAULT_SAIDA_RESUMO)
    parser.add_argument("--saida-diagnostico", type=pathlib.Path, default=DEFAULT_SAIDA_DIAGNOSTICO)
    parser.add_argument("--saida-postos", type=pathlib.Path, default=DEFAULT_SAIDA_POSTOS)
    parser.add_argument("--saida-superposicao", type=pathlib.Path, default=DEFAULT_SAIDA_SUPERPOSICAO)
    parser.add_argument("--semente", type=int, default=SEMENTE)
    parser.add_argument("--n-perm", type=int, default=N_PERM)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 70)
    print("Pré-teste e diagnóstico topológico para kriging em rede (PNCT 2025)")
    print("=" * 70)
    res = executar_pipeline(
        caminho_c2=args.c2,
        caminho_casamento=args.casamento,
        caminho_geojson=args.geojson,
        caminho_vmda_zip=args.vmda_zip,
        manifest_path=args.manifest,
        saida_pares=args.saida_pares,
        saida_variograma=args.saida_variograma,
        saida_resumo=args.saida_resumo,
        saida_diagnostico=args.saida_diagnostico,
        saida_postos=args.saida_postos,
        saida_superposicao=args.saida_superposicao,
        semente=args.semente,
        n_perm=args.n_perm,
    )
    print(f"Postos analisados:   {res['n_postos']}")
    print(f"Pares calculados:    {res['n_pares']}")
    print(f"Veredito final:      {res['veredito']} (motivo: {res['motivo'] or 'nenhum'})")
    print(f"Superposição CSV:    {args.saida_superposicao} (sha256: {res['sha_superposicao'][:12]}...)")
    print(f"Diagnóstico CSV:     {args.saida_diagnostico} (sha256: {res['sha_diagnostico'][:12]}...)")
    print(f"Postos CSV:          {args.saida_postos} (sha256: {res['sha_postos'][:12]}...)")
    print(f"Pares CSV:           {args.saida_pares} (sha256: {res['sha_pares'][:12]}...)")
    print(f"Variograma CSV:      {args.saida_variograma} (sha256: {res['sha_variograma'][:12]}...)")
    print(f"Resumo CSV:          {args.saida_resumo} (sha256: {res['sha_resumo'][:12]}...)")
    print("=" * 70)


if __name__ == "__main__":
    main()

