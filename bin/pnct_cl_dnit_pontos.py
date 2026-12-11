#!/usr/bin/env python3
"""Pontos de contagem da linhagem cl_dnit sobre a rede VGeo (Passo 2, Decisões 1–4, 7 e 8).

Monta o grafo da rede de modelagem do DNIT (camada VGeo do ano, exceto
`classifica == 'Conector'`, com o mesmo `deduplicar` + `montar_grafo` das linhagens
de geometria real) e gera, por janela (`2024`: ano civil; `2025_nt`: jul/2024–jun/2025),
os pontos de contagem reproduzíveis com dado público:

- PNCT contínua (fonte `pnct_continua`): VMDa e dias da janela de
  `fontes_continua_janelas.csv` (Passo 1); válido com ≥ 7 dias válidos consecutivos
  (regra das NTs); prioridade por dias (NT 001/2026, Tab. 2.3): ≥ 240 → 1,
  120–240 → 3, < 120 → 4;
- PNCT cobertura (fonte `pnct_cobertura`): melhor ciclo da janela em
  `fontes_cobertura_ciclos.csv` (mais dias completos; empate, início mais recente),
  mínimo de 6 dias completos; prioridade 5;
- Praças ANTT (fonte `antt`): VMDa da janela de `vmda_janelas_praca.csv` (Passo 1);
  praça que cobra um sentido só fica FORA (marcada); prioridade ≥ 240 → 2,
  120–240 → 3, < 120 → fora;
- Praças ARTESP (fonte `artesp`): idem, prioridade ≥ 240 → 2, < 240 → fora.

Pontos são casados ao LINK da camada do ano: postos PNCT pelo casamento já existente
(`pnct_postos_casamento.csv`), praças por mesma BR/rodovia a ≤ 200 m (1.000 m para
coordenada ANTT do CSV bruto arredondado, como `bin/pnct_pracas_contexto.py`).
Um ponto por link: maior prioridade; empate, mais dias; persistindo, PNCT; persistindo,
menor id. A primária (`selecionado_primaria=1`) exige link `classifica == 'Referencial'`
na camada do ano (Decisão 3); a sensibilidade `cl_dnit_todos` usa todos os válidos sem
esse filtro. Concordância praça × posto contínuo no mesmo link é descritiva e calculada
ANTES da dedup (Decisão 7) — não filtra nada.

Saídas em `bases/pnct-vmda/resultados/cl_dnit/` (com `.prov.json` vizinho):
- `pontos_contagem_<janela>.csv` — todos os pontos válidos, com motivo de descarte;
- `pontos_descartados_<janela>.csv` — candidatos barrados antes de virar ponto;
- `cobertura_referencial_<janela>.csv` — os 750 (2024) / 703 (2025_nt) links
  Referencial: ganharam ponto público? de qual fonte?
- `concordancia_praca_posto_<janela>.csv` e `concordancia_praca_posto_resumo.csv`;
- `alvos_funil_<janela>.csv` — funil dos alvos (Decisão 5) e `postos_afetados.csv`
  (só quando há alvo fora do componente principal ou com snap > 50 m);
- `grafo_medicao.csv` — componentes do grafo (mesma malha nas duas camadas,
  guardada por assinatura geométrica; o grafo é montado uma vez).

Guardas duras (Decisão 8): nenhum Conector no grafo (por construção, no prov);
igualdade da malha não-Conector entre 2024 e 2025; contagem de Referencial =
750/703; classifica do casamento confere com a camada do ano; alvos fora do
principal viram `postos_afetados.csv` (o gate reprova).

Topo stdlib-only (pyogrio/shapely/pyproj importados de forma lazy).
Uso: ~/.venvs/geo/bin/python bin/pnct_cl_dnit_pontos.py
"""
from __future__ import annotations

import csv
import gc
import hashlib
import math
import pathlib
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.antt_pedagio_apuracao import calcular_sha256, obter_git_commit, salvar_csv_e_prov
from bin.pnct_caminhos import (
    BRS_CL_DNIT,
    bloco_do_alvo,
    brs_do_link,
    carregar_mapa_snv_coinc,
)
from bin.pnct_cl_dnit_corredores import URI_SHP_POR_ANO

PNCT_RESULTADOS = ROOT / "bases" / "pnct-vmda" / "resultados"
RESULTADOS_DIR = PNCT_RESULTADOS / "cl_dnit"
ANTT_RESULTADOS = ROOT / "bases" / "antt-volume-pedagio" / "resultados"
ARTESP_RESULTADOS = ROOT / "bases" / "artesp-volume-pedagio" / "resultados"
RAW_VMDA_DIR = ROOT / "raw" / "pnct-vmda"
SCRIPT_RELATIVO = "bin/pnct_cl_dnit_pontos.py"

# janela -> ano da camada VGeo usada no casamento e na seleção Referencial (Decisão 3)
JANELA_ANO_CAMADA: dict[str, str] = {"2024": "2024", "2025_nt": "2025"}
JANELAS_ISO: dict[str, tuple[str, str]] = {
    "2024": ("2024-01-01", "2024-12-31"),
    "2025_nt": ("2024-07-01", "2025-06-30"),
}
FLAG_CICLO_JANELA: dict[str, str] = {"2024": "na_janela_2024", "2025_nt": "na_janela_2025_nt"}

# Referencial medido nas camadas (Decisão 3 do plano): guarda dura — mudou, investigar.
REFERENCIAL_ESPERADO: dict[str, int] = {"2024": 750, "2025_nt": 703}

MIN_SEQ_CONSECUTIVA = 7      # NTs: mínimo de 7 dias válidos CONSECUTIVOS (contínua)
MIN_DIAS_COBERTURA = 6       # NT: mínimo de 6 dias válidos (cobertura)
MIN_DIAS_ANTT = 120          # abaixo do mínimo da fonte: fora (Decisão 2)
MIN_DIAS_ARTESP = 240
SNAP_MAX_ALVO_M = 50.0       # funil dos alvos (Decisão 5): snap ≤ 50 m
COMP_PRINCIPAL = "c01"
TOL_PRACA_M = 200.0          # praças: mesma BR/rodovia e ≤ 200 m (Decisão 4)
TOL_PRACA_ANTT_CSV_BRUTO_M = 1000.0  # coordenada ANTT do CSV bruto (2 casas): ~1 km

COLUNAS_PONTOS = (
    "id", "fonte", "prioridade", "dias", "janela", "vmda", "id_pnct",
    "classifica", "jurisdicao", "uf", "br", "corredores", "snap_m", "componente",
    "selecionado_primaria", "motivo_descarte", "lon", "lat", "pareada_sentido",
)
TOL_PAREAMENTO_M = 3000.0    # Decisão A: sentidos da mesma praça distam ≤ 3 km
SENTIDOS_COMPLEMENTARES = {
    frozenset(("norte", "sul")), frozenset(("crescente", "decrescente")),
    frozenset(("leste", "oeste")), frozenset(("externo", "interno")),
}
_TOKENS_SENTIDO = {"NORTE", "SUL", "LESTE", "OESTE", "EXTERNA", "INTERNA", "EXTERNO", "INTERNO",
                   "CRESCENTE", "DECRESCENTE", "I", "II"}
COLUNAS_DESCARTE = ("id", "fonte", "janela", "motivo", "detalhe")
COLUNAS_COBERTURA = (
    "id_pnct", "jurisdicao", "uf", "br", "tem_ponto", "fonte", "prioridade", "dias",
)
COLUNAS_CONCORDANCIA = (
    "id_pnct", "fonte_praca", "praca", "sentidos_praca", "id_posto", "vmda_praca",
    "vmda_posto", "razao", "geh",
)
COLUNAS_CONCORDANCIA_RESUMO = (
    "janela", "fonte_praca", "n_pares", "razao_p5", "razao_p50", "razao_p95",
    "geh_mediano", "pct_geh_menor_5",
)
COLUNAS_FUNIL = ("janela", "ordem", "etapa", "regra", "n_postos", "n_links", "n_br")
COLUNAS_GRAFO = ("componente", "n_nos", "km")
COLUNAS_AFETADOS = ("janela", "id_posto", "snap_m", "componente", "motivo")


# ---------------------------------------------------------------------------
# Regras puras (testáveis sem dado bruto): prioridades, dedup, concordância
# ---------------------------------------------------------------------------

def prioridade_pnct_continua(dias: int) -> int:
    """Prioridade do posto contínuo por dias válidos na janela (NT 001/2026, Tab. 2.3)."""
    if dias >= 240:
        return 1
    if dias >= 120:
        return 3
    return 4


def prioridade_antt(dias: int) -> int | None:
    """Prioridade da praça ANTT; None = abaixo do mínimo da fonte (fora)."""
    if dias >= 240:
        return 2
    if dias >= MIN_DIAS_ANTT:
        return 3
    return None


def prioridade_artesp(dias: int) -> int | None:
    """Prioridade da praça ARTESP; None = abaixo do mínimo de 240 dias (fora)."""
    return 2 if dias >= MIN_DIAS_ARTESP else None


def eh_fonte_pnct(fonte: str) -> bool:
    return str(fonte).startswith("pnct")


def chave_ordenacao_ponto(p: Mapping[str, Any]) -> tuple[int, int, int, str]:
    """Menor é melhor: maior prioridade (nº menor), mais dias, fonte PNCT, menor id (Decisão 2)."""
    return (
        int(p["prioridade"]),
        -int(p["dias"]),
        0 if eh_fonte_pnct(p["fonte"]) else 1,
        str(p["id"]),
    )


def motivo_perda(perdedor: Mapping[str, Any], vencedor: Mapping[str, Any]) -> str:
    """Por que o perdedor perdeu o link para o vencedor (Decisão 2: descarte com motivo)."""
    if int(perdedor["prioridade"]) != int(vencedor["prioridade"]):
        return "perdeu_maior_prioridade"
    if int(perdedor["dias"]) != int(vencedor["dias"]):
        return "perdeu_menos_dias"
    if eh_fonte_pnct(vencedor["fonte"]) and not eh_fonte_pnct(perdedor["fonte"]):
        return "perdeu_desempate_pnct"
    return "perdeu_desempate_id"


def escolher_por_link(pontos: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Marca `motivo_descarte` dos perdedores e devolve {id_pnct: vencedor} (Decisão 2).

    Um ponto por link da rede: fica o de maior prioridade; empate, o de mais dias;
    persistindo, o PNCT; persistindo, o menor id. Vencedor fica com motivo vazio.
    """
    por_link: dict[str, list[dict[str, Any]]] = {}
    for p in pontos:
        por_link.setdefault(str(p["id_pnct"]), []).append(p)
    vencedores: dict[str, dict[str, Any]] = {}
    for link, grupo in por_link.items():
        ordenado = sorted(grupo, key=chave_ordenacao_ponto)
        vencedor = ordenado[0]
        vencedor["motivo_descarte"] = ""
        vencedores[link] = vencedor
        for perdedor in ordenado[1:]:
            perdedor["motivo_descarte"] = motivo_perda(perdedor, vencedor)
    return vencedores


def melhor_ciclo(ciclos: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Melhor ciclo de cobertura na janela: mais dias completos; empate, início mais recente."""
    validos = [c for c in ciclos if str(c.get("vmd_ciclo") or "").strip() and float(c["vmd_ciclo"]) > 0]
    if not validos:
        return None
    return max(validos, key=lambda c: (int(c.get("n_dias_completos") or 0), str(c.get("inicio") or "")))


def geh(m: float, c: float) -> float:
    """GEH padrão entre dois volumes (m = posto, c = praça; simétrico)."""
    s = m + c
    return math.sqrt(2.0 * (m - c) ** 2 / s) if s > 0 else float("nan")


def percentil(valores: Sequence[float], q: float) -> float:
    """Percentil com interpolação linear (mesma convenção do numpy padrão)."""
    if not valores:
        return float("nan")
    xs = sorted(valores)
    if len(xs) == 1:
        return xs[0]
    pos = q / 100.0 * (len(xs) - 1)
    baixo = math.floor(pos)
    alto = math.ceil(pos)
    if baixo == alto:
        return xs[int(pos)]
    frac = pos - baixo
    return xs[baixo] * (1.0 - frac) + xs[alto] * frac


def resumo_concordancia(pares: Sequence[Mapping[str, Any]], janela: str) -> list[dict[str, str]]:
    """Resumo por fonte da praça (Decisão 7): n, razão p5/p50/p95, GEH mediano, % GEH < 5."""
    linhas: list[dict[str, str]] = []
    for fonte in sorted({str(p["fonte_praca"]) for p in pares}):
        grupo = [p for p in pares if p["fonte_praca"] == fonte]
        razoes = [float(p["razao"]) for p in grupo]
        gehs = [float(p["geh"]) for p in grupo]
        linhas.append({
            "janela": janela,
            "fonte_praca": fonte,
            "n_pares": str(len(grupo)),
            "razao_p5": f"{percentil(razoes, 5):.3f}",
            "razao_p50": f"{percentil(razoes, 50):.3f}",
            "razao_p95": f"{percentil(razoes, 95):.3f}",
            "geh_mediano": f"{percentil(gehs, 50):.2f}",
            "pct_geh_menor_5": f"{100.0 * sum(1 for g in gehs if g < 5.0) / len(gehs):.1f}",
        })
    return linhas


def rodovia_uf_numero(rodovia: str) -> tuple[str, str] | None:
    """'SP-348' -> ('SP', '348'); vazio ou fora do formato UF-nnn -> None."""
    m = re.fullmatch(r"\s*([A-Z]{2})-(\d{3})\s*", str(rodovia).strip().upper())
    if not m:
        return None
    return m.group(1), m.group(2)


# ---------------------------------------------------------------------------
# Leitura das camadas VGeo e montagem do grafo (lazy: venv geo)
# ---------------------------------------------------------------------------

def ler_camada(
    ano: str,
    raw_dir: pathlib.Path = RAW_VMDA_DIR,
    snv_map: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Lê a camada VGeo do ano em EPSG:5880: dicts por link com id_pnct, br, codigo_snv,
    jurisdicao, classifica, uf, corredores e geometria. Contagem de Conector no prov."""
    import pyogrio

    zip_path = raw_dir / f"vmda_modelagem_{ano}.zip"
    if not zip_path.exists():
        raise SystemExit(f"ERRO DURO: {zip_path} ausente — conferir bases/pnct-vmda/FONTE.md")
    uri = f"/vsizip/{zip_path.resolve()}/{URI_SHP_POR_ANO[int(ano)]}"
    # Decisão 9a: só as colunas usadas; GeoDataFrame bruto descartado assim que os links saem dele
    gdf = pyogrio.read_dataframe(
        uri, columns=["id_pnct", "codigo_br", "codigo_snv", "jurisdicao", "classifica", "unidade_fe"]
    ).to_crs(epsg=5880)
    links: list[dict[str, Any]] = []
    n_conector = 0

    def _txt(v: Any) -> str:
        return "" if v is None else str(v).strip()

    if snv_map is None:
        snv_map = carregar_mapa_snv_coinc()

    for id_pnct, br_raw, snv_raw, jur, cla, uf, geom in zip(
        gdf["id_pnct"].tolist(), gdf["codigo_br"].tolist(), gdf["codigo_snv"].tolist(),
        gdf["jurisdicao"].tolist(), gdf["classifica"].tolist(), gdf["unidade_fe"].tolist(),
        gdf.geometry.tolist(),
    ):
        classifica = _txt(cla)
        if classifica == "Conector":
            n_conector += 1
        br = str(br_raw).strip().zfill(3) if br_raw is not None and str(br_raw).strip() not in ("", "None", "nan") else ""
        codigo_snv = str(snv_raw).strip() if snv_raw is not None and str(snv_raw).strip() not in ("", "None", "nan") else ""
        lk: dict[str, Any] = {
            "id_pnct": str(id_pnct),
            "br": br,
            "codigo_br": br,
            "codigo_snv": codigo_snv,
            "jurisdicao": _txt(jur),
            "classifica": classifica,
            "uf": _txt(uf),
            "geometry": geom,
        }
        brs = brs_do_link(lk, snv_map=snv_map)
        lk["corredores"] = ";".join(brs)
        links.append(lk)
    del gdf
    gc.collect()
    prov = {
        "caminho": f"raw/pnct-vmda/vmda_modelagem_{ano}.zip",
        "sha256": calcular_sha256(zip_path),
        "links": len(links),
        "conectores": n_conector,
    }
    return links, prov


def assinatura_geometrica(links: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """id_pnct -> sha256 do WKB da geometria, dos links NÃO Conector (guarda entre anos)."""
    import shapely

    saida: dict[str, str] = {}
    for lk in links:
        if lk["classifica"] == "Conector":
            continue
        wkb = shapely.to_wkb(lk["geometry"], include_srid=False)
        saida[str(lk["id_pnct"])] = hashlib.sha256(wkb).hexdigest()
    return saida


def montar_rede(links: Sequence[Mapping[str, Any]]) -> tuple[Any, Any, list[dict[str, str]], dict[str, Any]]:
    """Deduplica, monta o grafo (mesmo `montar_grafo`, tol_folga=50 m, noding 1 m) e mede.

    Devolve (grafo, componentes, linhas_da_medicao, constantes_para_prov). Guarda de
    construção: só entra link não Conector — nenhum Conector no grafo.
    """
    from bin.network_kriging_preteste import (
        FRAC_SUPERPOSICAO,
        GRADE_NODING_M,
        TOL_SUPERPOSICAO_M,
        componentes,
        deduplicar,
        montar_grafo,
    )

    feicoes = [dict(lk) for lk in links if lk["classifica"] != "Conector"]
    n_sem_conector = len(feicoes)
    mantidas, _ = deduplicar(feicoes, tol_superposicao=TOL_SUPERPOSICAO_M, frac_superposicao=FRAC_SUPERPOSICAO)
    grafo = montar_grafo(mantidas, tol_folga=50.0, grade_noding=GRADE_NODING_M)
    comps = componentes(grafo)
    medicao = [
        {"componente": c.id, "n_nos": str(len(c)), "km": f"{c.extensao_km:.3f}"}
        for c in comps
    ]
    constantes = {
        "filtro": "links da camada do ano exceto classifica == 'Conector' (Decisão 4)",
        "links_sem_conector": n_sem_conector,
        "conectores_no_grafo": 0,
        "dedup": {"mantidas": len(mantidas), "removidas": n_sem_conector - len(mantidas),
                  "tol_superposicao_m": TOL_SUPERPOSICAO_M, "frac_superposicao": FRAC_SUPERPOSICAO},
        "grafo": {"nos": len(grafo.nos), "arestas": len(grafo.arestas),
                  "tol_folga_m": 50.0, "grade_noding_m": GRADE_NODING_M},
        "componentes": len(comps),
        "km_total": round(sum(c.extensao_km for c in comps), 3),
        "km_c01": round(comps[0].extensao_km, 3) if comps else 0.0,
    }
    return grafo, comps, medicao, constantes


def componente_dos_pontos(grafo: Any, pontos: Sequence[Mapping[str, Any]]) -> dict[str, tuple[str, float]]:
    """Projeta os pontos (id/lon/lat em EPSG:4326) no grafo — mesmo `projetar` das linhagens
    de geometria real — e devolve {id: (componente, dist_snap_rede_m)}."""
    from pyproj import Transformer

    from bin.network_kriging_preteste import projetar_pontos_geometria_real

    tr = Transformer.from_crs("EPSG:4326", "EPSG:5880", always_xy=True)
    entrada = []
    for p in pontos:
        x, y = tr.transform(float(p["lon"]), float(p["lat"]))
        entrada.append({"id_posto": str(p["id"]), "x": x, "y": y})
    resultado = projetar_pontos_geometria_real(grafo, entrada)
    return {pp.id_posto: (pp.componente, float(pp.dist_snap_rede_m)) for pp in resultado.postos}


# ---------------------------------------------------------------------------
# Praças: grupos de casamento por BR (ANTT) e por UF+rodovia (ARTESP)
# ---------------------------------------------------------------------------

Casador = tuple[list[Any], Any, list[dict[str, Any]]]  # (geometrias, STRtree, links)


def montar_casadores(links: Sequence[Mapping[str, Any]]) -> dict[str, dict[Any, Casador]]:
    """Árvores de casamento por grupo: ANTT por BR; ARTESP por (UF, número da rodovia).

    O vizinho mais próximo é buscado SÓ dentro do grupo da praça (mesma BR/rodovia,
    Decisão 4) — nunca na rede toda. Conector não é candidato.
    """
    from shapely.strtree import STRtree

    grupos: dict[str, dict[Any, list[dict[str, Any]]]] = {"ANTT": {}, "ARTESP": {}}
    for lk in links:
        if lk["classifica"] == "Conector":
            continue
        g = lk["geometry"]
        if g is None or g.is_empty:
            continue
        if lk["br"]:
            grupos["ANTT"].setdefault(lk["br"], []).append(lk)
            if lk["uf"]:
                grupos["ARTESP"].setdefault((lk["uf"], lk["br"]), []).append(lk)

    def _arvore(grupo: list[dict[str, Any]]) -> Casador:
        geoms = [l["geometry"] for l in grupo]
        return (geoms, STRtree(geoms), grupo)

    return {
        "ANTT": {br: _arvore(g) for br, g in grupos["ANTT"].items()},
        "ARTESP": {chave: _arvore(g) for chave, g in grupos["ARTESP"].items()},
    }


def casar_praca(
    praca: Mapping[str, Any],
    casador: Casador,
    tolerancia: float,
) -> tuple[dict[str, Any], float] | None:
    """Praça → link mais próximo do grupo, se dentro da tolerância; None caso contrário."""
    import shapely

    geoms, arvore, grupo = casador
    pt = shapely.Point(float(praca["x"]), float(praca["y"]))
    idx = int(arvore.nearest(pt))
    dist = float(pt.distance(geoms[idx]))
    if dist > tolerancia:
        return None
    return grupo[idx], dist


# ---------------------------------------------------------------------------
# Construção dos pontos por fonte
# ---------------------------------------------------------------------------

def _ponto_base(**kw: Any) -> dict[str, Any]:
    p: dict[str, Any] = {c: "" for c in COLUNAS_PONTOS}
    p.update(kw)
    return p


def pontos_pnct_continua(
    janela: str,
    fontes: Mapping[str, Mapping[str, str]],
    casamento: Mapping[str, Mapping[str, str]],
    links_por_id: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Pontos dos postos contínuos na janela (Decisões 1 e 2)."""
    validos: list[dict[str, Any]] = []
    descartes: list[dict[str, str]] = []
    for pid in sorted(fontes):
        f = fontes[pid]
        vmda_s = str(f.get("vmda_janela") or "").strip()
        if not vmda_s or float(vmda_s) <= 0:
            descartes.append({"id": f"pnct_c:{pid}", "fonte": "pnct_continua", "janela": janela,
                              "motivo": "sem_vmda_na_janela", "detalhe": f"dias_validos={f.get('dias_validos', '')}"})
            continue
        seq = str(f.get("maior_seq_consecutiva") or "").strip()
        if not seq or int(seq) < MIN_SEQ_CONSECUTIVA:
            descartes.append({"id": f"pnct_c:{pid}", "fonte": "pnct_continua", "janela": janela,
                              "motivo": "continua_menor_7_consecutivos",
                              "detalhe": f"maior_seq_consecutiva={seq or '0'}"})
            continue
        cas = casamento.get(pid)
        if cas is None or not str(cas.get("id_pnct") or "").strip():
            descartes.append({"id": f"pnct_c:{pid}", "fonte": "pnct_continua", "janela": janela,
                              "motivo": "sem_casamento_link", "detalhe": ""})
            continue
        id_pnct = str(cas["id_pnct"]).strip()
        link = links_por_id.get(id_pnct)
        if link is None:
            raise SystemExit(f"ERRO DURO: posto contínuo {pid} casado ao link {id_pnct} ausente da camada")
        if link["classifica"] == "Conector":
            descartes.append({"id": f"pnct_c:{pid}", "fonte": "pnct_continua", "janela": janela,
                              "motivo": "link_conector", "detalhe": f"id_pnct={id_pnct}"})
            continue
        dias = int(f.get("dias_validos") or 0)
        validos.append(_ponto_base(
            id=f"pnct_c:{pid}", fonte="pnct_continua", prioridade=str(prioridade_pnct_continua(dias)),
            dias=str(dias), janela=janela, vmda=f"{float(vmda_s):.2f}", id_pnct=id_pnct,
            classifica=link["classifica"], jurisdicao=link["jurisdicao"], uf=link["uf"], br=link["br"],
            corredores=link.get("corredores", ""),
            snap_m=f"{float(cas.get('distancia_m') or 0):.2f}",
            lon=float(cas["lon"]), lat=float(cas["lat"]),
        ))
    return validos, descartes


def pontos_pnct_cobertura(
    janela: str,
    ciclos_por_posto: Mapping[str, Sequence[Mapping[str, str]]],
    casamento: Mapping[str, Mapping[str, str]],
    links_por_id: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Pontos dos postos de cobertura: melhor ciclo na janela, mínimo 6 dias (Decisões 1 e 2)."""
    validos: list[dict[str, Any]] = []
    descartes: list[dict[str, str]] = []
    flag = FLAG_CICLO_JANELA[janela]
    for pid in sorted(ciclos_por_posto):
        na_janela = [c for c in ciclos_por_posto[pid] if c.get(flag) == "1"]
        if not na_janela:
            descartes.append({"id": f"pnct_k:{pid}", "fonte": "pnct_cobertura", "janela": janela,
                              "motivo": "sem_ciclo_na_janela", "detalhe": ""})
            continue
        com_vmd = [c for c in na_janela if str(c.get("vmd_ciclo") or "").strip()]
        if not com_vmd:
            descartes.append({"id": f"pnct_k:{pid}", "fonte": "pnct_cobertura", "janela": janela,
                              "motivo": "ciclo_sem_vmd", "detalhe": str(na_janela[0].get("motivo") or "")})
            continue
        acima_min = [c for c in com_vmd if int(c.get("n_dias_completos") or 0) >= MIN_DIAS_COBERTURA]
        if not acima_min:
            dias_str = ";".join(str(c.get("n_dias_completos") or 0) for c in com_vmd)
            descartes.append({"id": f"pnct_k:{pid}", "fonte": "pnct_cobertura", "janela": janela,
                              "motivo": "ciclo_menor_6_dias", "detalhe": dias_str})
            continue
        melhor = melhor_ciclo(acima_min)
        ciclo = str(melhor.get("ciclo") or "")
        cas = casamento.get(pid)
        if cas is None or not str(cas.get("id_pnct") or "").strip():
            descartes.append({"id": f"pnct_k:{pid}:{ciclo}", "fonte": "pnct_cobertura", "janela": janela,
                              "motivo": "sem_casamento_link", "detalhe": f"ciclo={ciclo}"})
            continue
        id_pnct = str(cas["id_pnct"]).strip()
        link = links_por_id.get(id_pnct)
        if link is None:
            raise SystemExit(f"ERRO DURO: posto de cobertura {pid} casado ao link {id_pnct} ausente da camada")
        if link["classifica"] == "Conector":
            descartes.append({"id": f"pnct_k:{pid}:{ciclo}", "fonte": "pnct_cobertura", "janela": janela,
                              "motivo": "link_conector", "detalhe": f"id_pnct={id_pnct}"})
            continue
        validos.append(_ponto_base(
            id=f"pnct_k:{pid}:{ciclo}", fonte="pnct_cobertura", prioridade="5",
            dias=str(int(melhor.get("n_dias_completos") or 0)), janela=janela,
            vmda=f"{float(melhor['vmd_ciclo']):.2f}", id_pnct=id_pnct,
            classifica=link["classifica"], jurisdicao=link["jurisdicao"], uf=link["uf"], br=link["br"],
            corredores=link.get("corredores", ""),
            snap_m=f"{float(cas.get('distancia_m') or 0):.2f}",
            lon=float(cas["lon"]), lat=float(cas["lat"]),
        ))
    return validos, descartes


def nome_sem_sentido(nome: str) -> str:
    """Nome da praça sem o sufixo/termo de sentido (Decisão A): `Arujá Norte` → `ARUJÁ`,
    `1 Norte (Mairiporã)` → `1 (MAIRIPORÃ)`, `P6E` → `P6`, `MORRO II` → `MORRO`. Termos como
    `- Defasada` ficam, de modo que `1 Norte - Defasada` não casa com `1 Sul`."""
    import re

    n = str(nome).upper().strip()
    n = re.sub(r"^(P\d+)[EI]$", r"\1", n)
    return " ".join(t for t in n.split() if t not in _TOKENS_SENTIDO)


def parear_sentidos(
    pracas: Sequence[Mapping[str, Any]],
    vmda_por_chave: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]], list[dict[str, Any]]]:
    """Decisão A: junta praças da MESMA fonte e concessionária/lote, ambas de um sentido só e de
    sentidos complementares, de mesmo nome sem o sufixo de sentido e a ≤ 3 km (x/y em metros).

    Devolve (praças com os pares fundidos, vmda_por_chave com a linha somada, relatório dos pares).
    VMDa = soma; dias = mínimo; coordenada = ponto médio; id = chaves unidas por `+`. Pareia só
    quando há exatamente um candidato (nunca dois nomes do mesmo sentido)."""
    def _um_sentido(pr: Mapping[str, Any]) -> Mapping[str, str] | None:
        linha = vmda_por_chave.get(str(pr["origem"]), {}).get(str(pr["chave"]))
        if linha is None or str(linha.get("um_sentido")) != "1":
            return None
        if pr.get("x") is None or pr.get("y") is None or pr.get("casador") is None:
            return None
        return linha

    cand = [pr for pr in pracas if _um_sentido(pr) is not None]
    usados: set[str] = set()
    pares: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for i, a in enumerate(sorted(cand, key=lambda p: str(p["chave"]))):
        if str(a["chave"]) in usados:
            continue
        sa = str(_um_sentido(a)["sentidos"]).strip().lower()
        achados = []
        for b in cand:
            if b is a or str(b["chave"]) in usados or str(b["origem"]) != str(a["origem"]):
                continue
            if str(b["chave"]).split("|")[0] != str(a["chave"]).split("|")[0]:
                continue
            sb = str(_um_sentido(b)["sentidos"]).strip().lower()
            if frozenset((sa, sb)) not in SENTIDOS_COMPLEMENTARES:
                continue
            if nome_sem_sentido(str(a.get("praca", ""))) != nome_sem_sentido(str(b.get("praca", ""))):
                continue
            if b["casador"] is not a["casador"]:
                continue
            d = ((float(a["x"]) - float(b["x"])) ** 2 + (float(a["y"]) - float(b["y"])) ** 2) ** 0.5
            if d <= TOL_PAREAMENTO_M:
                achados.append((d, b))
        if len(achados) == 1:
            b = achados[0][1]
            usados |= {str(a["chave"]), str(b["chave"])}
            pares.append((a, b))

    fundidas = [dict(p) for p in pracas if str(p["chave"]) not in usados]
    vmda_novo = {o: dict(m) for o, m in vmda_por_chave.items()}
    relatorio: list[dict[str, Any]] = []
    for a, b in pares:
        a, b = sorted((a, b), key=lambda p: str(p["chave"]))
        la = vmda_por_chave[str(a["origem"])][str(a["chave"])]
        lb = vmda_por_chave[str(b["origem"])][str(b["chave"])]
        chave = f"{a['chave']}+{b['chave']}"
        x, y = (float(a["x"]) + float(b["x"])) / 2, (float(a["y"]) + float(b["y"])) / 2
        lon, lat = (float(a["lon"]) + float(b["lon"])) / 2, (float(a["lat"]) + float(b["lat"])) / 2
        m = dict(a)
        m.update(chave=chave, praca=f"{a.get('praca', '')}+{b.get('praca', '')}", x=x, y=y, lon=lon, lat=lat,
                 tolerancia=max(float(a.get("tolerancia", TOL_PRACA_M)), float(b.get("tolerancia", TOL_PRACA_M))),
                 pareada_sentido="1")
        fundidas.append(m)
        soma = float(la["vmda"]) + float(lb["vmda"])
        vmda_novo[str(a["origem"])][chave] = {
            "vmda": f"{soma}", "dias": str(min(int(la["dias"]), int(lb["dias"]))), "um_sentido": "0",
            "sentidos": f"{la.get('sentidos', '')}+{lb.get('sentidos', '')}",
        }
        for k in (a, b):
            vmda_novo[str(a["origem"])].pop(str(k["chave"]), None)
        dist = ((float(a["x"]) - float(b["x"])) ** 2 + (float(a["y"]) - float(b["y"])) ** 2) ** 0.5
        relatorio.append({
            "fonte": str(a["origem"]).lower(), "a": str(a["chave"]), "b": str(b["chave"]),
            "dist_m": round(dist, 1), "vmda_a": float(la["vmda"]), "vmda_b": float(lb["vmda"]),
            "vmda_soma": soma, "dias_a": int(la["dias"]), "dias_b": int(lb["dias"]),
        })
    return fundidas, vmda_novo, relatorio


def pontos_pracas(
    janela: str,
    pracas: Sequence[Mapping[str, Any]],
    vmda_por_chave: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Pontos das praças (ANTT e ARTESP) casadas ao link por BR/rodovia (Decisões 1, 2 e 4).

    Cada praça em `pracas` já vem com: `origem` ('ANTT'/'ARTESP'), `chave` (identificação
    na fonte de volume), `x`/`y` (EPSG:5880) ou `coord_motivo`, `casador` (grupo de links
    da BR/rodovia) ou `motivo_sem_grupo`, `tolerancia` (200 m; 1.000 m para coordenada
    ANTT do CSV bruto) e `praca`. `vmda_por_chave`: {origem: {chave: linha}}.
    """
    validos: list[dict[str, Any]] = []
    descartes: list[dict[str, str]] = []
    for pr in pracas:
        origem = str(pr["origem"])
        fonte = origem.lower()
        chave = str(pr["chave"])
        id_p = f"{fonte}:{chave}"
        linha = vmda_por_chave.get(origem, {}).get(chave)
        if linha is None:
            descartes.append({"id": id_p, "fonte": fonte, "janela": janela,
                              "motivo": "sem_volume_na_janela", "detalhe": ""})
            continue
        if str(linha.get("um_sentido")) == "1":
            descartes.append({"id": id_p, "fonte": fonte, "janela": janela,
                              "motivo": "praca_um_sentido", "detalhe": f"sentidos={linha.get('sentidos', '')}"})
            continue
        vmda = float(linha["vmda"])
        if vmda <= 0:
            descartes.append({"id": id_p, "fonte": fonte, "janela": janela,
                              "motivo": "sem_vmda_na_janela", "detalhe": "vmda=0"})
            continue
        dias = int(linha["dias"])
        if origem == "ANTT":
            prio = prioridade_antt(dias)
            minimo = MIN_DIAS_ANTT
        else:
            prio = prioridade_artesp(dias)
            minimo = MIN_DIAS_ARTESP
        if prio is None:
            descartes.append({"id": id_p, "fonte": fonte, "janela": janela,
                              "motivo": "abaixo_minimo_dias", "detalhe": f"dias={dias} < {minimo}"})
            continue
        if pr.get("x") is None or pr.get("y") is None:
            descartes.append({"id": id_p, "fonte": fonte, "janela": janela,
                              "motivo": "sem_coordenada", "detalhe": str(pr.get("coord_motivo") or "")})
            continue
        if pr.get("casador") is None:
            descartes.append({"id": id_p, "fonte": fonte, "janela": janela,
                              "motivo": str(pr.get("motivo_sem_grupo") or "sem_grupo_casamento"),
                              "detalhe": f"br={pr.get('br', '')} rodovia={pr.get('rodovia', '')}"})
            continue
        casado = casar_praca(pr, pr["casador"], float(pr.get("tolerancia", TOL_PRACA_M)))
        if casado is None:
            descartes.append({"id": id_p, "fonte": fonte, "janela": janela,
                              "motivo": "longe_da_malha",
                              "detalhe": f"tolerancia={float(pr.get('tolerancia', TOL_PRACA_M)):.0f}m"})
            continue
        link, dist = casado
        validos.append(_ponto_base(
            id=id_p, fonte=fonte, prioridade=str(prio), dias=str(dias), janela=janela,
            vmda=f"{vmda:.2f}", id_pnct=str(link["id_pnct"]),
            classifica=link["classifica"], jurisdicao=link["jurisdicao"], uf=link["uf"], br=link["br"],
            corredores=link.get("corredores", ""),
            snap_m=f"{dist:.2f}",
            lon=float(pr["lon"]), lat=float(pr["lat"]),
            praca=str(pr.get("praca", "")), sentidos=str(linha.get("sentidos", "")),
            pareada_sentido=str(pr.get("pareada_sentido", "0")),
        ))
    return validos, descartes


def pares_concordancia(pontos: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Pares praça × posto contínuo no mesmo link, antes da dedup (Decisão 7)."""
    pracas = [p for p in pontos if p["fonte"] in ("antt", "artesp")]
    postos = [p for p in pontos if p["fonte"] == "pnct_continua"]
    por_link: dict[str, list[Mapping[str, Any]]] = {}
    for p in postos:
        por_link.setdefault(str(p["id_pnct"]), []).append(p)
    pares: list[dict[str, str]] = []
    for q in sorted(pracas, key=lambda p: str(p["id"])):
        for posto in por_link.get(str(q["id_pnct"]), []):
            v_praca = float(q["vmda"])
            v_posto = float(posto["vmda"])
            pares.append({
                "id_pnct": str(q["id_pnct"]),
                "fonte_praca": q["fonte"],
                "praca": str(q.get("praca", "")),
                "sentidos_praca": str(q.get("sentidos", "")),
                "id_posto": str(posto["id"]),
                "vmda_praca": f"{v_praca:.2f}",
                "vmda_posto": f"{v_posto:.2f}",
                "razao": f"{(v_praca / v_posto) if v_posto > 0 else float('nan'):.3f}",
                "geh": f"{geh(v_posto, v_praca):.2f}",
            })
    return pares


# ---------------------------------------------------------------------------
# Funil dos alvos (Decisão 5, relato do Passo 2)
# ---------------------------------------------------------------------------

def etapas_funil_alvos(
    fontes: Sequence[Mapping[str, str]],
    casamento: Mapping[str, Mapping[str, str]],
    links_por_id: Mapping[str, Mapping[str, Any]],
    snv_map: Mapping[str, str] | None = None,
) -> list[Mapping[str, Any]]:
    """Etapas 1–5 do funil dos alvos (antes da projeção): medição na janela, casado na
    rede VGeo, nas 10 BRs da Decisão B (pertencente aos corredores — Decisão C), ≥ 240 dias, 1 posto por link."""
    e1 = list(fontes)
    e2: list[dict[str, Any]] = []
    for f in e1:
        cas = casamento.get(f["id_posto"])
        if cas is not None and str(cas.get("id_pnct") or "").strip():
            d = {"id_posto": f["id_posto"], "dias": int(f.get("dias_validos") or 0),
                 "id_pnct": str(cas["id_pnct"]).strip(), "snap_m": float(cas.get("distancia_m") or 0.0)}
            e2.append(d)
    e3: list[dict[str, Any]] = []
    for p in e2:
        lk = links_por_id.get(p["id_pnct"])
        if lk is None:
            continue
        bl = bloco_do_alvo(lk, snv_map=snv_map)
        if bl is not None:
            d = dict(p)
            d["bloco_br"] = bl
            d["br"] = bl
            e3.append(d)
    e4 = [p for p in e3 if p["dias"] >= 240]
    por_link: dict[str, list[Mapping[str, Any]]] = {}
    for p in e4:
        por_link.setdefault(p["id_pnct"], []).append(p)
    e5: list[Mapping[str, Any]] = []
    for _link, grupo in por_link.items():
        e5.append(min(grupo, key=lambda p: (-p["dias"], p["id_posto"])))
    e5.sort(key=lambda p: p["id_posto"])
    return [e1, e2, e3, e4, e5]


def funil_alvos(
    janela: str,
    etapas: Sequence[Sequence[Mapping[str, Any]]],
    componentes_por_posto: Mapping[str, str],
    links_por_id: Mapping[str, Mapping[str, Any]],
    snv_map: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Completa o funil (etapa 6: snap ≤ 50 m e componente principal) e devolve
    (linhas_do_funil, afetados). `etapas` sai de `etapas_funil_alvos`."""
    e1, e2, e3, e4, e5 = etapas
    e6: list[Mapping[str, Any]] = []
    afetados: list[dict[str, str]] = []
    for p in e5:
        comp = componentes_por_posto.get(p["id_posto"], "")
        if p["snap_m"] <= SNAP_MAX_ALVO_M and comp == COMP_PRINCIPAL:
            e6.append(p)
        else:
            motivo = "snap_acima_50m" if p["snap_m"] > SNAP_MAX_ALVO_M else "fora_componente_principal"
            afetados.append({"janela": janela, "id_posto": p["id_posto"],
                             "snap_m": f"{p['snap_m']:.2f}", "componente": comp, "motivo": motivo})

    def _contar(grupo: Sequence[Mapping[str, Any]]) -> tuple[str, str, str]:
        brs = set()
        for g in grupo:
            if not g.get("id_pnct"):
                continue
            if "bloco_br" in g:
                brs.add(g["bloco_br"])
            else:
                lk = links_por_id.get(str(g["id_pnct"]))
                if lk is not None:
                    b = bloco_do_alvo(lk, snv_map=snv_map)
                    if b:
                        brs.add(b)
                    elif lk.get("br"):
                        brs.add(str(lk["br"]))
        brs.discard("")
        return (
            str(len(grupo)),
            str(len({str(g.get("id_pnct") or g.get("id_posto")) for g in grupo})),
            str(len(brs)),
        )

    defs = [
        (1, "medição na janela", "postos contínuos com linha na janela (fontes_continua_janelas)", e1),
        (2, "casados na rede VGeo", "casamento a link da camada do ano (pnct_postos_casamento)", e2),
        (3, "nas 10 BRs da Decisão B", "link pertence ao corredor de alguma das 10 BRs (Regra A: codigo_br próprio em jurisdição federal/estadual, ou trecho coincidente no SNV)", e3),
        (4, "≥ 240 dias", "dias válidos na janela ≥ 240", e4),
        (5, "1 posto por link", "mais dias; empate, menor id_posto", e5),
        (6, "projetado na rede", f"snap ≤ {SNAP_MAX_ALVO_M:.0f} m e componente principal ({COMP_PRINCIPAL})", e6),
    ]
    linhas = []
    for ordem, etapa, regra, grupo in defs:
        np_, nl, nbr = _contar(grupo)
        linhas.append({"janela": janela, "ordem": str(ordem), "etapa": etapa, "regra": regra,
                       "n_postos": np_, "n_links": nl, "n_br": nbr})
    return linhas, afetados


# ---------------------------------------------------------------------------
# Orquestração
# ---------------------------------------------------------------------------

def _linha_ponto(p: Mapping[str, Any]) -> dict[str, Any]:
    """Linha do CSV de pontos; lon/lat (EPSG:4326, 6 casas) alimentam o benchmark (Passo 3)."""
    linha = {c: p.get(c, "") for c in COLUNAS_PONTOS}
    for c in ("lon", "lat"):
        linha[c] = f"{float(p[c]):.6f}" if p.get(c) not in (None, "") else ""
    return linha


def _ler_csv(caminho: pathlib.Path) -> list[dict[str, str]]:
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _sha_entrada(caminho: pathlib.Path) -> dict[str, str]:
    return {"caminho": str(caminho.relative_to(ROOT)), "sha256": calcular_sha256(caminho)}


def _contar_por(itens: Sequence[Mapping[str, Any]], campo: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in itens:
        k = str(it.get(campo, ""))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _preparar_pracas(casadores: dict[str, dict[Any, Casador]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Praças ANTT (com recuperação de coordenada do cadastro) e ARTESP, com casador e tolerância."""
    from bin import pnct_pracas_contexto as ctx

    cadastro_csv = ROOT / "raw" / "antt-volume-pedagio" / "dados-dos-praas-de-pedgio.csv"
    cadastro_kmz = ROOT / "raw" / "antt-volume-pedagio" / "praca-de-pedagio.kmz"
    controle = {
        "antt_cadastro_csv": _sha_entrada(cadastro_csv),
        "antt_cadastro_kmz": _sha_entrada(cadastro_kmz),
        "antt_casamento_praca": _sha_entrada(ANTT_RESULTADOS / "casamento_praca_2024.csv"),
        "artesp_casamento_praca": _sha_entrada(ARTESP_RESULTADOS / "casamento_praca_2024.csv"),
    }

    m_antt = ctx._casamento_antt()
    antt = ctx.completar_coordenadas(
        ctx.ler_pracas(ANTT_RESULTADOS / "casamento_praca_2024.csv"),
        m_antt.parse_csv_cadastro(cadastro_csv),
        m_antt.parse_kmz(cadastro_kmz),
    )
    artesp: list[dict[str, Any]] = []
    for r in _ler_csv(ARTESP_RESULTADOS / "casamento_praca_2024.csv"):
        if r.get("status") != "casada" or not (r.get("lat") and r.get("lon")):
            continue
        artesp.append({
            "origem": "ARTESP",
            "chave": f"{r['lote']}|{r['praca']}",
            "praca": str(r["praca"]),
            "rodovia": str(r.get("rodovia") or "").strip(),
            "lat": float(r["lat"]), "lon": float(r["lon"]),
        })

    pracas: list[dict[str, Any]] = []
    for pr in ctx.projetar_pracas(antt + artesp):
        d = dict(pr)
        origem = str(d.get("origem", "ANTT"))
        if origem == "ANTT":
            d["chave"] = f"{d.get('concessionaria', '')}|{d.get('praca', '')}"
            br = str(d.get("br") or "")
            d["casador"] = casadores["ANTT"].get(br)
            d["motivo_sem_grupo"] = "" if br else "sem_br_no_cadastro"
            if br and d["casador"] is None:
                d["motivo_sem_grupo"] = "sem_link_da_br_na_rede"
            # tolerância por origem da coordenada (Decisão 4): CSV bruto arredondado ~1 km
            d["tolerancia"] = ctx.tolerancia_m(d, TOL_PRACA_M)
        else:
            d["chave"] = str(d.get("chave") or "")
            parse = rodovia_uf_numero(str(d.get("rodovia") or ""))
            if parse is None:
                d["casador"] = None
                d["motivo_sem_grupo"] = "sem_rodovia_no_kmz" if not str(d.get("rodovia") or "").strip() else "rodovia_fora_do_formato"
            else:
                uf, numero = parse
                d["casador"] = casadores["ARTESP"].get((uf, numero))
                d["motivo_sem_grupo"] = "" if d["casador"] is not None else "rodovia_sem_link_na_rede"
            d["tolerancia"] = TOL_PRACA_M
        pracas.append(d)
    return pracas, controle


def _vmda_pracas(janela: str, antt_vmda: Sequence[Mapping[str, str]],
                 artesp_vmda: Sequence[Mapping[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    por_origem: dict[str, dict[str, dict[str, str]]] = {"ANTT": {}, "ARTESP": {}}
    for r in antt_vmda:
        if r["janela"] == janela:
            por_origem["ANTT"][f"{r['concessionaria']}|{r['praca']}"] = {
                "vmda": r["vmda"], "dias": r["dias_calendario"],
                "um_sentido": r.get("cobra_um_sentido", ""), "sentidos": r.get("sentidos", ""),
            }
    for r in artesp_vmda:
        if r["janela"] == janela:
            por_origem["ARTESP"][f"{r['lote']}|{r['praca']}"] = {
                "vmda": r["vmda"], "dias": r["dias_com_dado"],
                "um_sentido": "1" if int(r.get("n_chaves_volume") or 0) < 2 else "0",
                "sentidos": r.get("sentidos", ""),
            }
    return por_origem


def executar(saida_dir: pathlib.Path = RESULTADOS_DIR) -> dict[str, Any]:
    # 1. Entradas versionadas (todas com sha256 no prov)
    cam_fontes_continua = PNCT_RESULTADOS / "cl_dnit" / "fontes_continua_janelas.csv"
    cam_fontes_cobertura = PNCT_RESULTADOS / "cl_dnit" / "fontes_cobertura_ciclos.csv"
    cam_casamento = PNCT_RESULTADOS / "pnct_postos_casamento.csv"
    cam_antt_vmda = ANTT_RESULTADOS / "vmda_janelas_praca.csv"
    cam_artesp_vmda = ARTESP_RESULTADOS / "vmda_janelas_praca.csv"
    for c in (cam_fontes_continua, cam_fontes_cobertura, cam_casamento, cam_antt_vmda, cam_artesp_vmda):
        if not c.exists():
            raise SystemExit(f"ERRO DURO: entrada ausente: {c} — rode o passo 1 (fontes) antes")

    fontes_continua = _ler_csv(cam_fontes_continua)
    fontes_cobertura = _ler_csv(cam_fontes_cobertura)
    casamento_rows = _ler_csv(cam_casamento)
    antt_vmda = _ler_csv(cam_antt_vmda)
    artesp_vmda = _ler_csv(cam_artesp_vmda)

    # 2. Camadas VGeo (geometria em EPSG:5880) + guarda de igualdade da malha entre anos
    camadas: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    for ano in ("2024", "2025"):
        camadas[ano] = ler_camada(ano)
    assinaturas = {ano: assinatura_geometrica(camadas[ano][0]) for ano in ("2024", "2025")}
    if assinaturas["2024"] != assinaturas["2025"]:
        so_24 = set(assinaturas["2024"]) - set(assinaturas["2025"])
        so_25 = set(assinaturas["2025"]) - set(assinaturas["2024"])
        divergentes = sum(1 for k in set(assinaturas["2024"]) & set(assinaturas["2025"])
                          if assinaturas["2024"][k] != assinaturas["2025"][k])
        raise SystemExit(
            "ERRO DURO: a malha não-Conector das camadas VGeo 2024 e 2025 diverge "
            f"(só em 2024: {len(so_24)}; só em 2025: {len(so_25)}; geometria diversa: {divergentes}) — "
            "o plano mede geometria idêntica; dado novo exige revisar a Decisão 4 antes de seguir"
        )

    # 3. Grafo da rede VGeo (montado uma vez; malha guardada igual entre anos) + medição
    grafo, _comps, medicao, prov_rede = montar_rede(camadas["2024"][0])

    # 4. Casadores de praça por camada (não dependem da janela, só dos links do ano)
    casadores_por_ano = {ano: montar_casadores(camadas[ano][0]) for ano in ("2024", "2025")}

    # 5. Loop por janela
    relatorio: dict[str, Any] = {"janelas": {}}
    afetados_todas: list[dict[str, str]] = []
    conc_resumo_todas: list[dict[str, str]] = []
    entradas: dict[str, Any] = {
        "fontes_continua_janelas": _sha_entrada(cam_fontes_continua),
        "fontes_cobertura_ciclos": _sha_entrada(cam_fontes_cobertura),
        "pnct_postos_casamento": _sha_entrada(cam_casamento),
        "antt_vmda_janelas_praca": _sha_entrada(cam_antt_vmda),
        "artesp_vmda_janelas_praca": _sha_entrada(cam_artesp_vmda),
        "camadas_vgeo": {"2024": camadas["2024"][1], "2025": camadas["2025"][1]},
        "grafo": prov_rede,
    }
    constantes: dict[str, Any] = {
        "janelas": {j: {"inicio": JANELAS_ISO[j][0], "fim": JANELAS_ISO[j][1]} for j in JANELA_ANO_CAMADA},
        "rede": "links da camada do ano exceto Conector; dedup + montar_grafo (tol_folga 50 m, noding 1 m), iguais as linhagens de geometria real (Decisão 4)",
        "malha_igual_entre_anos": True,
        "prioridades_nt_2026_tab_2_3": {
            "pnct_continua": "≥240→1; 120–240→3; <120→4; validade: ≥7 dias validos consecutivos",
            "antt": "≥240→2; 120–240→3; <120→ fora",
            "artesp": "≥240→2; <240→ fora",
            "pnct_cobertura": "→5; validade: ≥6 dias completos",
        },
        "um_ponto_por_link": "maior prioridade; empate, mais dias; persistindo, PNCT; persistindo, menor id",
        "primaria": "pontos em link classifica == 'Referencial' da camada do ano (Decisão 3)",
        "pareamento_sentidos": {"tolerancia_m": TOL_PAREAMENTO_M, "regra": "Decisão A: mesma fonte e concessionária/lote, um sentido cada, complementares, mesmo nome sem sufixo de sentido, ≤ 3 km; VMDa soma, dias mínimo, ponto médio"},
        "tolerancia_pracas_m": {"padrao": TOL_PRACA_M, "antt_csv_bruto": TOL_PRACA_ANTT_CSV_BRUTO_M},
        "referencial_esperado": REFERENCIAL_ESPERADO,
        "brs_decisao_0": sorted(BRS_CL_DNIT),
    }

    saida_dir.mkdir(parents=True, exist_ok=True)
    for janela in ("2024", "2025_nt"):
        ano = JANELA_ANO_CAMADA[janela]
        links, _prov_camada = camadas[ano]
        links_por_id = {str(lk["id_pnct"]): lk for lk in links}

        # guarda: classifica do casamento confere com a camada do ano (como no benchmark)
        casam_por_tipo: dict[str, dict[str, dict[str, str]]] = {"continua": {}, "cobertura": {}}
        for r in casamento_rows:
            if r.get("ano_camada") != ano:
                continue
            cl_cas = str(r.get("classifica_link") or "").strip()
            id_p = str(r.get("id_pnct") or "").strip()
            if id_p and cl_cas:
                lk = links_por_id.get(id_p)
                if lk is not None and lk["classifica"] and lk["classifica"] != cl_cas:
                    raise SystemExit(
                        f"ERRO DURO: casamento x camada {ano} divergem no link {id_p}: "
                        f"casamento={cl_cas!r}, camada={lk['classifica']!r}"
                    )
            if r.get("tipo") in casam_por_tipo:
                casam_por_tipo[r["tipo"]][r["id_posto"]] = r

        fontes_j = {r["id_posto"]: r for r in fontes_continua if r["janela"] == janela}
        ciclos: dict[str, list[dict[str, str]]] = {}
        for r in fontes_cobertura:
            ciclos.setdefault(r["id_posto"], []).append(r)

        # praças da camada do ano (casador por BR/rodovia; tolerância por origem da coordenada)
        pracas, prov_pracas = _preparar_pracas(casadores_por_ano[ano])
        vmda_pracas = _vmda_pracas(janela, antt_vmda, artesp_vmda)
        # Decisão A: um nome por sentido → uma praça (antes do descarte `praca_um_sentido`)
        pracas, vmda_pracas, pares_sentido = parear_sentidos(pracas, vmda_pracas)

        validos: list[dict[str, Any]] = []
        descartes: list[dict[str, str]] = []
        v, d = pontos_pnct_continua(janela, fontes_j, casam_por_tipo["continua"], links_por_id)
        validos += v
        descartes += d
        v, d = pontos_pnct_cobertura(janela, ciclos, casam_por_tipo["cobertura"], links_por_id)
        validos += v
        descartes += d
        v, d = pontos_pracas(janela, pracas, vmda_pracas)
        validos += v
        descartes += d
        # praças com volume na janela mas fora do casamento da base: sem localização,
        # registradas como descarte (nada some em silêncio)
        for origem, motivo in (("ANTT", "sem_casamento_cadastro"), ("ARTESP", "sem_casamento_kmz")):
            chaves_conhecidas = {str(pr["chave"]) for pr in pracas if str(pr["origem"]) == origem}
            for chave in sorted(set(vmda_pracas.get(origem, {})) - chaves_conhecidas):
                descartes.append({"id": f"{origem.lower()}:{chave}", "fonte": origem.lower(),
                                  "janela": janela, "motivo": motivo, "detalhe": ""})

        # componente na rede (mesmo `projetar` das linhagens de geometria real)
        comps_por_id = componente_dos_pontos(grafo, validos)
        for p in validos:
            p["componente"] = comps_por_id.get(str(p["id"]), ("",))[0]

        # funil dos alvos (Decisão 5 e C): etapas 1–5 dos dados + etapa 6 com a projeção
        etapas = etapas_funil_alvos(list(fontes_j.values()), casam_por_tipo["continua"], links_por_id)
        proj_alvos = _projetar_alvos(grafo, etapas[4], casam_por_tipo["continua"])
        comp_alvos = {pid: pp.componente for pid, pp in proj_alvos.items()}
        funil, afetados = funil_alvos(janela, etapas, comp_alvos, links_por_id)
        afetados_todas += afetados

        # concordância praça × posto contínuo no mesmo link, ANTES da dedup (Decisão 7)
        conc_pares = pares_concordancia(validos)
        conc_resumo_todas += resumo_concordancia(conc_pares, janela)

        # um ponto por link (Decisão 2) e seleção primária (Decisão 3)
        escolher_por_link(validos)
        for p in validos:
            if p["motivo_descarte"] == "" and p["classifica"] != "Referencial":
                p["motivo_descarte"] = "link_nao_referencial"
            p["selecionado_primaria"] = "1" if p["motivo_descarte"] == "" else "0"

        # cobertura dos links Referencial (Decisão 3) com guarda 750/703
        referenciais = [lk for lk in links if lk["classifica"] == "Referencial"]
        n_ref = len(referenciais)
        if n_ref != REFERENCIAL_ESPERADO[janela]:
            raise SystemExit(
                f"ERRO DURO: {n_ref} links Referencial na camada {ano}; esperado {REFERENCIAL_ESPERADO[janela]} "
                "(Decisão 3) — a camada mudou, investigar antes de seguir"
            )
        vencedores = {str(p["id_pnct"]): p for p in validos if p["motivo_descarte"] == ""}
        cobertura = []
        for lk in sorted(referenciais, key=lambda l: int(l["id_pnct"])):
            ponto = vencedores.get(str(lk["id_pnct"]))
            cobertura.append({
                "id_pnct": str(lk["id_pnct"]), "jurisdicao": lk["jurisdicao"], "uf": lk["uf"],
                "br": lk["br"], "tem_ponto": "1" if ponto else "0",
                "fonte": ponto["fonte"] if ponto else "",
                "prioridade": ponto["prioridade"] if ponto else "",
                "dias": ponto["dias"] if ponto else "",
            })

        relatorio["janelas"][janela] = {
            "validos_por_fonte": _contar_por(validos, "fonte"),
            "validos_por_prioridade": _contar_por(validos, "prioridade"),
            "primaria_por_fonte": _contar_por([p for p in validos if p["selecionado_primaria"] == "1"], "fonte"),
            "referencial": {
                "total": n_ref,
                "com_ponto": sum(1 for c in cobertura if c["tem_ponto"] == "1"),
                "sem_ponto": sum(1 for c in cobertura if c["tem_ponto"] == "0"),
                "com_ponto_por_fonte": _contar_por([c for c in cobertura if c["tem_ponto"] == "1"], "fonte"),
                "por_jurisdicao": _contar_por(cobertura, "jurisdicao"),
            },
            "alvos": {"n": int(funil[-1]["n_postos"]), "funil": funil, "afetados": len(afetados)},
            "concordancia": resumo_concordancia(conc_pares, janela),
            "pares_sentido": pares_sentido,
        }

        entradas_j = {**entradas, "pracas": prov_pracas}
        salvar_csv_e_prov(
            saida_dir / f"pontos_contagem_{janela}.csv", COLUNAS_PONTOS,
            [_linha_ponto(p) for p in validos],
            entradas_j, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO,
        )
        salvar_csv_e_prov(
            saida_dir / f"pontos_descartados_{janela}.csv", COLUNAS_DESCARTE,
            descartes, entradas_j, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO,
        )
        salvar_csv_e_prov(
            saida_dir / f"cobertura_referencial_{janela}.csv", COLUNAS_COBERTURA,
            cobertura, entradas_j, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO,
        )
        salvar_csv_e_prov(
            saida_dir / f"concordancia_praca_posto_{janela}.csv", COLUNAS_CONCORDANCIA,
            conc_pares, entradas_j, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO,
        )
        salvar_csv_e_prov(
            saida_dir / f"alvos_funil_{janela}.csv", COLUNAS_FUNIL,
            funil, entradas_j, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO,
        )
        # Nota: alvos_projetados_<janela>.csv (cache da Decisão 9b) tem um único dono —
        # bin/kriging_benchmark_justo.py, que projeta e grava por linhagem. Este script
        # não o regrava: dois escritores com caminhos de formatação distintos fariam o
        # mesmo arquivo oscilar conforme quem rodou por último.

    salvar_csv_e_prov(
        saida_dir / "concordancia_praca_posto_resumo.csv", COLUNAS_CONCORDANCIA_RESUMO,
        conc_resumo_todas, entradas, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO,
    )
    salvar_csv_e_prov(
        saida_dir / "grafo_medicao.csv", COLUNAS_GRAFO, medicao,
        entradas, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO,
    )
    afetados_path = saida_dir / "postos_afetados.csv"
    if afetados_todas:
        salvar_csv_e_prov(
            afetados_path, COLUNAS_AFETADOS, afetados_todas,
            entradas, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO,
        )
    elif afetados_path.exists():
        afetados_path.unlink()

    relatorio["grafo"] = prov_rede
    relatorio["afetados"] = len(afetados_todas)
    return relatorio


def _projetar_alvos(
    grafo: Any,
    e5: Sequence[Mapping[str, Any]],
    casamento: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    """Projeta os alvos da etapa 5 na rede VGeo e devolve {id_posto: PontoProjetado}."""
    from pyproj import Transformer
    from bin.network_kriging_preteste import projetar_pontos_geometria_real

    tr = Transformer.from_crs("EPSG:4326", "EPSG:5880", always_xy=True)
    entrada = []
    for p in e5:
        cas = casamento[p["id_posto"]]
        x, y = tr.transform(float(cas["lon"]), float(cas["lat"]))
        entrada.append({"id_posto": str(p["id_posto"]), "x": x, "y": y})
    resultado = projetar_pontos_geometria_real(grafo, entrada)
    return {pp.id_posto: pp for pp in resultado.postos}


def _componente_alvos(
    grafo: Any,
    e5: Sequence[Mapping[str, Any]],
    casamento: Mapping[str, Mapping[str, str]],
) -> dict[str, str]:
    """Componente do grafo para cada alvo da etapa 5, projetando a coordenada do posto."""
    return {pid: pp.componente for pid, pp in _projetar_alvos(grafo, e5, casamento).items()}


def main() -> int:
    rel = executar()
    r = rel["grafo"]
    print(
        f"grafo VGeo: {r['links_sem_conector']} links sem Conector; dedup manteve "
        f"{r['dedup']['mantidas']}; {r['grafo']['nos']} nós / {r['grafo']['arestas']} arestas; "
        f"{r['componentes']} componentes; {r['km_total']:.0f} km no total, {r['km_c01']:.0f} km no principal"
    )
    for janela, rj in rel["janelas"].items():
        print(f"\n== janela {janela} ==")
        print(f"pontos válidos por fonte: {rj['validos_por_fonte']}")
        print(f"pontos válidos por prioridade: {rj['validos_por_prioridade']}")
        print(f"primária (Referencial) por fonte: {rj['primaria_por_fonte']}")
        print(
            f"cobertura Referencial: {rj['referencial']['com_ponto']}/{rj['referencial']['total']} "
            f"com ponto público ({rj['referencial']['sem_ponto']} sem); por fonte: {rj['referencial']['com_ponto_por_fonte']}"
        )
        for pr_ in rj["pares_sentido"]:
            print(
                f"  par {pr_['fonte']}: {pr_['a']} + {pr_['b']} dist={pr_['dist_m']} m "
                f"vmda={pr_['vmda_a']:.2f}+{pr_['vmda_b']:.2f}={pr_['vmda_soma']:.2f} dias={pr_['dias_a']}/{pr_['dias_b']}"
            )
        for linha in rj["alvos"]["funil"]:
            print(
                f"  alvos {linha['ordem']}. {linha['etapa']}: n_postos={linha['n_postos']} "
                f"n_links={linha['n_links']}"
            )
        print(f"alvos finais: {rj['alvos']['n']}; afetados (snap>50m ou fora do principal): {rj['alvos']['afetados']}")
        for c in rj["concordancia"]:
            print(
                f"  concordância {c['fonte_praca']}: n={c['n_pares']}, razão p50={c['razao_p50']}, "
                f"GEH mediano={c['geh_mediano']}, %GEH<5={c['pct_geh_menor_5']}"
            )
    print(f"\npostos afetados no total: {rel['afetados']} (postos_afetados.csv {'GERADO — gate reprova' if rel['afetados'] else 'ausente'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
