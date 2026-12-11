"""Pré-teste de dependência espacial no conjunto de treino cl_dnit (D30-02, parecer 30).

Aplica a regra do pré-teste dos 100 postos do manuscrito (envelope de 999
permutações de y entre os pontos, semente 20261019, quantis 2,5%/97,5%, regra
unilateral gamma < env_p025, dependência = 2 das 3 primeiras classes abaixo do
envelope) ao conjunto de treino primário — pontos de contagem em links
Referencial (`selecionado_primaria == 1`) — de 2024 e 2025_nt, nas métricas
rede (d_R) e euclidiana (d_E), com as MESMAS bordas de classe do pré-teste dos
100 postos 2024 (não recalculadas por ano). Informa ainda a razão d_R/d_E
mediana dos pares do treino.

Gates (exit 3 se falhar):
- protocolo: as bordas fixas + envelope aplicados aos 100 postos reproduzem
  `cl_dnit/envelope_permutacao_2024.csv` (+ resumo) célula a célula;
- distância (por ano): os pares do treino cujos dois pontos são postos-alvo do
  benchmark reproduzem `d_rede_m`/`d_euclid_m` de
  `cl_dnit/kriging_benchmark_justo_distancias.csv` (strings de 2 casas).

Topo stdlib-only. numpy/pyproj/pyogrio importados de forma lazy; roda com
`~/.venvs/geo/bin/python`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from decimal import ROUND_HALF_UP, Decimal
import json
import math
import pathlib
import sys
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.fig_semivariogramas_2024 import (  # noqa: E402 (stdlib-only no topo)
    _timestamp_reaproveitado,
    matrizes_distancia,
    selecionar_postos,
)
from bin.mapa_area_estudo_2025 import (  # noqa: E402 (stdlib-only)
    calcular_sha256,
    caminho_relativo_ao_repo,
    obter_git_commit,
    prov_resultado,
)
from bin.network_kriging_preteste import (  # noqa: E402 (stdlib-only no topo)
    N_PERM,
    SEMENTE,
    envelope_permutacao,
)

CL_DNIT_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"
RAW_VMDA_DIR: pathlib.Path = ROOT / "raw" / "pnct-vmda"
RAW_GEO_DIR: pathlib.Path = ROOT / "raw" / "geo-referencia"
RAW_CONTAGENS_DIR: pathlib.Path = ROOT / "raw" / "pnct-contagens"
MANIFEST_PNCT: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "manifest.json"

CSV_PONTOS: dict[str, pathlib.Path] = {
    "2024": CL_DNIT_DIR / "pontos_contagem_2024.csv",
    "2025_nt": CL_DNIT_DIR / "pontos_contagem_2025_nt.csv",
}
CSV_BENCHMARK: pathlib.Path = CL_DNIT_DIR / "kriging_benchmark_justo.csv"
CSV_DISTANCIAS: pathlib.Path = CL_DNIT_DIR / "kriging_benchmark_justo_distancias.csv"
CSV_ENVELOPE: pathlib.Path = CL_DNIT_DIR / "envelope_permutacao_2024.csv"
CSV_ENVELOPE_RESUMO: pathlib.Path = CL_DNIT_DIR / "envelope_permutacao_2024_resumo.csv"

SAIDA_CSV: pathlib.Path = CL_DNIT_DIR / "preteste_dependencia_treino.csv"
SAIDA_CLASSES_CSV: pathlib.Path = CL_DNIT_DIR / "preteste_dependencia_treino_classes.csv"

SCRIPT: str = "bin/preteste_dependencia_treino.py"
LINHAGEM: str = "cl_dnit"
CRS_TRABALHO: str = "EPSG:5880"

JANELAS: tuple[str, ...] = ("2024", "2025_nt")
METRICAS: tuple[str, ...] = ("rede", "euclidiana")
N_TREINO_ESPERADO: dict[str, int] = {"2024": 590, "2025_nt": 595}
ANO_BASE_BORDAS: str = "2024"
N_CLASSES: int = 10
CONJUNTO: str = "treino_primaria_referencial"
BORDAS_ORIGEM: str = "preteste_100_postos_2024"
TOL_FOLGA_REDE_M: float = 1.0

COLUNAS_RESUMO: tuple[str, ...] = (
    "ano_base", "conjunto", "metrica", "n_pontos", "n_pares_total", "n_pares_em_classes",
    "n_classes", "bordas_origem", "h_max_km", "largura_classe_km", "n_perm", "semente",
    "quantil_inferior", "quantil_superior", "regra_rejeicao", "n_classes_avaliadas",
    "limiar_estrutura", "n_classes_abaixo_3prim", "classes_abaixo_3prim", "classes_acima_3prim",
    "tem_estrutura", "veredito", "razao_dr_de_mediana", "razao_dr_de_mediana_3prim",
    "n_pares_razao",
)
COLUNAS_CLASSES: tuple[str, ...] = (
    "ano_base", "metrica", "classe", "borda_inf_km", "borda_sup_km", "d_media_km", "n_pares",
    "gamma_obs", "env_p025", "env_p975", "abaixo_envelope", "acima_envelope",
)


class HardGuardError(ValueError):
    """Violação de guarda dura de integridade ou protocolo (exit 3)."""


# ---------------------------------------------------------------------------
# Funções puras
# ---------------------------------------------------------------------------

def classes_bordas_fixas(dists: Any, sq: Any, bordas: Sequence[float]) -> list[dict[str, Any]]:
    """Classes de distância com bordas FIXAS (Decisão 3).

    Mesma atribuição de `envelope_permutacao_2024.classes_por_distancia`:
    intervalo [e_k, e_{k+1}), a última classe fechada à direita, par acima da
    última borda fora de classe. Classe vazia levanta ValueError. Devolve o
    dicionário (`classe`, `indices_pares`, `n_pares`, `h_medio`, `gamma`) que
    `envelope_permutacao` consome.
    """
    import numpy as np

    d = np.asarray(dists, dtype=float).ravel()
    s = np.asarray(sq, dtype=float).ravel()
    e = [float(b) for b in bordas]
    if len(d) == 0:
        raise ValueError("Vetor de distâncias vazio")
    if len(d) != len(s):
        raise ValueError(f"Tamanho incompatível entre dists ({len(d)}) e sq ({len(s)})")
    if len(e) < 2:
        raise ValueError("São necessárias ao menos 2 bordas")
    if any(not (e[k] < e[k + 1]) for k in range(len(e) - 1)):
        raise ValueError(f"Bordas não estritamente crescentes: {e}")
    n_classes = len(e) - 1
    classes: list[dict[str, Any]] = []
    for k in range(n_classes):
        if k == n_classes - 1:
            mask = (d >= e[k]) & (d <= e[k + 1])
        else:
            mask = (d >= e[k]) & (d < e[k + 1])
        idx = np.where(mask)[0]
        if len(idx) == 0:
            raise ValueError(f"Classe {k + 1} está vazia (0 pares)")
        classes.append({
            "classe": k + 1,
            "indices_pares": idx,
            "n_pares": int(len(idx)),
            "h_medio": float(np.mean(d[idx])),
            "gamma": float(0.5 * np.mean(s[idx])),
        })
    return classes


def bordas_de_dmax(d_max: float, n_classes: int = N_CLASSES) -> list[float]:
    """bordas = linspace(0, d_max/2, n_classes + 1) (Decisão 3)."""
    import numpy as np

    if not d_max > 0:
        raise ValueError(f"d_max deve ser positivo: {d_max}")
    return [float(x) for x in np.linspace(0.0, d_max / 2.0, n_classes + 1)]


def arred4(x: float) -> str:
    """4 casas, ROUND_HALF_UP via Decimal(repr(x)) (Decisão 7)."""
    return str(Decimal(repr(float(x))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def km3(m: float) -> str:
    return f"{float(m) / 1000.0:.3f}"


def linhas_classes(ano: str, metrica: str, classes: Sequence[dict[str, Any]],
                   bordas: Sequence[float]) -> list[dict[str, str]]:
    """Linhas do detalhe por classe, com guarda de empate a 6 casas (como o envelope 2024)."""
    saida: list[dict[str, str]] = []
    for c in classes:
        g, p025, p975 = float(c["gamma"]), float(c["env_p025"]), float(c["env_p975"])
        if any(math.isnan(v) for v in (g, p025, p975)):
            raise HardGuardError(f"NaN em {ano}/{metrica}/classe {c['classe']}")
        if not p025 <= p975:
            raise HardGuardError(f"env_p025 > env_p975 em {ano}/{metrica}/classe {c['classe']}")
        if round(g, 6) in (round(p025, 6), round(p975, 6)):
            raise HardGuardError(f"Empate a 6 casas entre gamma e envelope em {ano}/{metrica}/classe {c['classe']}")
        k = int(c["classe"])
        saida.append({
            "ano_base": ano,
            "metrica": metrica,
            "classe": str(k),
            "borda_inf_km": km3(bordas[k - 1]),
            "borda_sup_km": km3(bordas[k]),
            "d_media_km": str(round(float(c["h_medio"]) / 1000.0, 3)),
            "n_pares": str(int(c["n_pares"])),
            "gamma_obs": str(round(g, 6)),
            "env_p025": str(round(p025, 6)),
            "env_p975": str(round(p975, 6)),
            "abaixo_envelope": "1" if g < p025 else "0",
            "acima_envelope": "1" if g > p975 else "0",
        })
    return saida


def linha_resumo(ano: str, metrica: str, linhas_cls: Sequence[dict[str, str]], params: dict[str, Any],
                 bordas: Sequence[float], n_pontos: int, razao: str, razao_3prim: str,
                 n_pares_razao: int) -> dict[str, str]:
    """Linha do resumo: veredito pela regra unilateral; acima do envelope só informado (Decisão 6)."""
    n_aval = int(params["n_classes_avaliadas"])
    limiar = int(params["limiar_estrutura"])
    prim = [r for r in linhas_cls if int(r["classe"]) <= n_aval]
    abaixo = [r["classe"] for r in prim if r["abaixo_envelope"] == "1"]
    acima = [r["classe"] for r in prim if r["acima_envelope"] == "1"]
    tem = len(abaixo) >= limiar
    return {
        "ano_base": ano,
        "conjunto": CONJUNTO,
        "metrica": metrica,
        "n_pontos": str(n_pontos),
        "n_pares_total": str(n_pontos * (n_pontos - 1) // 2),
        "n_pares_em_classes": str(sum(int(r["n_pares"]) for r in linhas_cls)),
        "n_classes": str(len(linhas_cls)),
        "bordas_origem": BORDAS_ORIGEM,
        "h_max_km": km3(bordas[-1]),
        "largura_classe_km": km3(bordas[1] - bordas[0]),
        "n_perm": str(params["n_perm"]),
        "semente": str(params["semente"]),
        "quantil_inferior": str(params["quantil_inferior"]),
        "quantil_superior": str(params["quantil_superior"]),
        "regra_rejeicao": str(params["regra_rejeicao"]),
        "n_classes_avaliadas": str(n_aval),
        "limiar_estrutura": str(limiar),
        "n_classes_abaixo_3prim": str(len(abaixo)),
        "classes_abaixo_3prim": ";".join(abaixo),
        "classes_acima_3prim": ";".join(acima),
        "tem_estrutura": "1" if tem else "0",
        "veredito": "dependencia" if tem else "sem_dependencia",
        "razao_dr_de_mediana": razao,
        "razao_dr_de_mediana_3prim": razao_3prim,
        "n_pares_razao": str(n_pares_razao),
    }


# ---------------------------------------------------------------------------
# Entradas e gates
# ---------------------------------------------------------------------------

def _ler_csv(caminho: pathlib.Path) -> list[dict[str, str]]:
    with open(caminho, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def conferir_sha256_prov(caminho_csv: pathlib.Path) -> dict[str, str]:
    """sha256 do CSV contra o seu .prov.json (Decisão 2). Divergência → HardGuardError."""
    prov_path = caminho_csv.with_suffix(".prov.json")
    if not caminho_csv.exists() or not prov_path.exists():
        raise HardGuardError(f"Entrada ou prov ausente: {caminho_csv}")
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    esperado = prov.get("csv_sha256") or prov.get("sha256")
    obtido = calcular_sha256(caminho_csv)
    if obtido != esperado:
        raise HardGuardError(f"sha256 de {caminho_csv.name} ({obtido}) diverge do prov ({esperado})")
    return {"caminho": caminho_relativo_ao_repo(caminho_csv), "sha256": obtido,
            "commit": str(prov.get("commit", ""))}


def parametros_protocolo(resumo_env: Sequence[dict[str, str]]) -> dict[str, Any]:
    """Parâmetros do pré-teste dos 100 postos, lidos do resumo e conferidos com os importados."""
    campos = ("n_perm", "semente", "quantil_inferior", "quantil_superior", "regra_rejeicao",
              "limiar_estrutura", "n_classes_avaliadas", "n_classes", "n_postos")
    vals = {c: {r[c] for r in resumo_env} for c in campos}
    if any(len(v) != 1 for v in vals.values()):
        raise HardGuardError(f"Parâmetros divergentes entre métricas no resumo do envelope: {vals}")
    p = {c: v.pop() for c, v in vals.items()}
    if int(p["n_perm"]) != N_PERM or int(p["semente"]) != SEMENTE:
        raise HardGuardError(f"n_perm/semente do resumo ({p['n_perm']}/{p['semente']}) != importados ({N_PERM}/{SEMENTE})")
    if int(p["n_classes"]) != N_CLASSES:
        raise HardGuardError(f"n_classes do resumo ({p['n_classes']}) != {N_CLASSES}")
    if (float(p["quantil_inferior"]), float(p["quantil_superior"])) != (0.025, 0.975):
        raise HardGuardError("Quantis do resumo diferentes de 2,5%/97,5% (os de envelope_permutacao)")
    if p["regra_rejeicao"] != "gamma<env_p025":
        raise HardGuardError(f"Regra de rejeição inesperada: {p['regra_rejeicao']}")
    return {
        "n_perm": N_PERM, "semente": SEMENTE,
        "quantil_inferior": float(p["quantil_inferior"]), "quantil_superior": float(p["quantil_superior"]),
        "regra_rejeicao": p["regra_rejeicao"], "limiar_estrutura": int(p["limiar_estrutura"]),
        "n_classes_avaliadas": int(p["n_classes_avaliadas"]), "n_postos_100": int(p["n_postos"]),
    }


def gate_protocolo(linhas_bench: list[dict[str, str]], linhas_dist: list[dict[str, str]],
                   env_ref: list[dict[str, str]], resumo_ref: list[dict[str, str]],
                   params: dict[str, Any]) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Gate 4: bordas fixas + envelope nos 100 postos reproduzem o envelope 2024 célula a célula."""
    import numpy as np

    from bin.envelope_permutacao_2024 import classes_por_distancia

    postos = selecionar_postos(linhas_bench, n_esperado=params["n_postos_100"])
    ids = [p["id_posto"] for p in postos]
    de, dr = matrizes_distancia(ids, linhas_dist)
    n = len(ids)
    i_idx, j_idx = np.triu_indices(n, k=1)
    y = np.array([p["y_log"] for p in postos], dtype=float)
    sq = (y[i_idx] - y[j_idx]) ** 2
    dists = {"rede": dr[i_idx, j_idx], "euclidiana": de[i_idx, j_idx]}
    bordas = {m: bordas_de_dmax(float(np.max(dists[m]))) for m in METRICAS}
    classes = {m: classes_bordas_fixas(dists[m], sq, bordas[m]) for m in METRICAS}
    # referência: a atribuição é idêntica à de classes_por_distancia
    for m in METRICAS:
        ref = classes_por_distancia(dists[m], sq, N_CLASSES)
        for a, b in zip(classes[m], ref):
            if not np.array_equal(a["indices_pares"], b["indices_pares"]):
                raise HardGuardError(f"Gate de protocolo: classe {a['classe']} ({m}) difere de classes_por_distancia")
    L = [{"id_posto_a": ids[i], "id_posto_b": ids[j]} for i, j in zip(i_idx, j_idx)]
    envelope_permutacao({p["id_posto"]: p["y_log"] for p in postos}, {m: L for m in METRICAS},
                        classes, n_perm=params["n_perm"], semente=params["semente"])
    ref_idx = {(r["metrica"], r["classe"]): r for r in env_ref}
    n_cel = 0
    for m in METRICAS:
        for c in classes[m]:
            r = ref_idx.get((m, str(c["classe"])))
            if r is None:
                raise HardGuardError(f"Gate de protocolo: {m}/classe {c['classe']} ausente na referência")
            calc = {
                "n_pares": str(c["n_pares"]),
                "d_media_km": str(round(c["h_medio"] / 1000.0, 3)),
                "gamma_obs": str(round(c["gamma"], 6)),
                "env_p025": str(round(c["env_p025"], 6)),
                "env_p975": str(round(c["env_p975"], 6)),
                "abaixo_envelope": str(c["abaixo_envelope"]),
            }
            for k, v in calc.items():
                if v != r[k]:
                    raise HardGuardError(f"Gate de protocolo: {m}/classe {c['classe']}/{k}: calc={v} ref={r[k]}")
                n_cel += 1
        prim = [str(c["classe"]) for c in classes[m]
                if c["classe"] <= params["n_classes_avaliadas"] and c["abaixo_envelope"] == 1]
        tem = "1" if len(prim) >= params["limiar_estrutura"] else "0"
        rr = [r for r in resumo_ref if r["metrica"] == m]
        if len(rr) != 1 or rr[0]["classes_abaixo_3prim"] != ";".join(prim) or rr[0]["tem_estrutura"] != tem:
            raise HardGuardError(f"Gate de protocolo: resumo {m} não reproduzido ({';'.join(prim)}, {tem})")
        n_cel += 2
    return bordas, {"aprovado": True, "referencia": caminho_relativo_ao_repo(CSV_ENVELOPE),
                    "n_postos": n, "celulas_conferidas": n_cel}


def treino_do_ano(janela: str, linhas: list[dict[str, str]]) -> list[dict[str, str]]:
    """Pontos de treino primário do ano com as guardas da Decisão 5."""
    from bin.pnct_cl_dnit_pontos import COMP_PRINCIPAL

    sel = [r for r in linhas if r["selecionado_primaria"] == "1"]
    if len(sel) != N_TREINO_ESPERADO[janela]:
        raise HardGuardError(f"{janela}: {len(sel)} pontos de treino, esperados {N_TREINO_ESPERADO[janela]}")
    if any(r["classifica"] != "Referencial" for r in sel):
        raise HardGuardError(f"{janela}: ponto de treino fora de link Referencial")
    if any(r["componente"] != COMP_PRINCIPAL for r in sel):
        raise HardGuardError(f"{janela}: ponto de treino fora de {COMP_PRINCIPAL}")
    if len({r["id_pnct"] for r in sel}) != len(sel) or len({r["id"] for r in sel}) != len(sel):
        raise HardGuardError(f"{janela}: mais de um ponto por link (ou id duplicado)")
    for r in sel:
        if not float(r["vmda"]) > 0 or not r["lon"] or not r["lat"]:
            raise HardGuardError(f"{janela}: ponto de treino com vmda não positivo ou sem lon/lat: {r['id']}")
    return sel


def gate_distancia(janela: str, pares: Sequence[dict[str, Any]], alvos: set[str],
                   ref_dist: dict[tuple[str, str], dict[str, str]]) -> int:
    """Gate 5: pares pool × pool entre postos-alvo reproduzem as distâncias do benchmark (2 casas)."""
    divergentes: list[tuple[float, str, str, str, str, str]] = []
    n_conf = 0
    for p in pares:
        a, b = p["id_posto_a"], p["id_posto_b"]
        if not (a.startswith("pnct_c:") and b.startswith("pnct_c:")):
            continue
        ua, ub = a.split(":", 1)[1], b.split(":", 1)[1]
        if ua not in alvos or ub not in alvos:
            continue
        if p["d_rede_m"] is None:
            raise HardGuardError(f"Gate de distância ({janela}): par alvo desconectado {ua} × {ub}")
        r = ref_dist.get(tuple(sorted((ua, ub))))  # type: ignore[arg-type]
        if r is None:
            raise HardGuardError(f"Gate de distância ({janela}): par alvo {ua} × {ub} ausente na referência")
        for campo in ("d_rede_m", "d_euclid_m"):
            calc = f"{float(p[campo]):.2f}"
            if calc != r[campo]:
                divergentes.append((abs(float(p[campo]) - float(r[campo])), campo, ua, ub, calc, r[campo]))
        n_conf += 1
    if divergentes:
        divergentes.sort(reverse=True)
        top = "\n".join(f"  {c} {ua} × {ub}: calc={v} ref={rf} (|Δ|={d:.4f} m)"
                        for d, c, ua, ub, v, rf in divergentes[:15])
        raise HardGuardError(
            f"Gate de distância ({janela}): {len(divergentes)} células divergentes em {n_conf} pares "
            f"conferidos (tolerância NÃO afrouxada). Maiores diferenças:\n{top}")
    if n_conf == 0:
        raise HardGuardError(f"Gate de distância ({janela}): nenhum par conferido")
    return n_conf


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

def _gravar_csv(caminho: pathlib.Path, colunas: Sequence[str], linhas: Sequence[dict[str, str]]) -> str:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(colunas), lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)
    return calcular_sha256(caminho)


def executar(saida_csv: pathlib.Path = SAIDA_CSV,
             saida_classes_csv: pathlib.Path = SAIDA_CLASSES_CSV) -> dict[str, Any]:
    import gc
    import resource
    import time

    import numpy as np
    import pyproj
    import scipy
    import shapely

    from bin import pnct_cl_dnit_pontos as pts
    from bin.kriging_benchmark_justo import conferir_manifestos
    from bin.pnct_caminhos import distancias as pnct_distancias, projetar as pnct_projetar

    t0 = time.perf_counter()

    # Decisão 2: entradas versionadas conferidas contra os seus provs
    entradas = {
        "pontos_contagem_2024": conferir_sha256_prov(CSV_PONTOS["2024"]),
        "pontos_contagem_2025_nt": conferir_sha256_prov(CSV_PONTOS["2025_nt"]),
        "kriging_benchmark_justo": conferir_sha256_prov(CSV_BENCHMARK),
        "kriging_benchmark_justo_distancias": conferir_sha256_prov(CSV_DISTANCIAS),
        "envelope_permutacao_2024": conferir_sha256_prov(CSV_ENVELOPE),
        "envelope_permutacao_2024_resumo": conferir_sha256_prov(CSV_ENVELOPE_RESUMO),
    }
    linhas_bench = _ler_csv(CSV_BENCHMARK)
    linhas_dist = _ler_csv(CSV_DISTANCIAS)
    env_ref = _ler_csv(CSV_ENVELOPE)
    resumo_ref = _ler_csv(CSV_ENVELOPE_RESUMO)
    params = parametros_protocolo(resumo_ref)

    # Gate 4 (protocolo) — antes de tocar no treino
    bordas, gate_prot = gate_protocolo(linhas_bench, linhas_dist, env_ref, resumo_ref, params)
    print(f"Gate de protocolo aprovado: {gate_prot['celulas_conferidas']} células", flush=True)

    # Brutos conferidos contra os manifests, como o benchmark
    vgeo = {a: RAW_VMDA_DIR / f"vmda_modelagem_{a}.zip" for a in ("2024", "2025")}
    conferir_manifestos(
        RAW_GEO_DIR / "manifest.json", MANIFEST_PNCT, None, vgeo["2024"], vgeo["2025"],
        RAW_VMDA_DIR / "VMDa_2024.xlsx", RAW_VMDA_DIR / "VMDa_2025.xlsx", RAW_CONTAGENS_DIR / "manifest.json",
    )

    # Rede VGeo sem Conector — mesma sequência do ramo cl_dnit de kriging_benchmark_justo.py
    camadas = {a: pts.ler_camada(a, RAW_VMDA_DIR) for a in ("2024", "2025")}
    if pts.assinatura_geometrica(camadas["2024"][0]) != pts.assinatura_geometrica(camadas["2025"][0]):
        raise HardGuardError("A malha não-Conector das camadas VGeo 2024 e 2025 diverge")
    grafo, comps, _medicao, prov_rede = pts.montar_rede(camadas["2024"][0])
    if not comps or comps[0].id != pts.COMP_PRINCIPAL:
        raise HardGuardError("Componente principal do grafo VGeo não é c01")
    if prov_rede["conectores_no_grafo"] != 0:
        raise HardGuardError("Conector no grafo")
    brutos = {f"vmda_modelagem_{a}": {"caminho": camadas[a][1]["caminho"], "sha256": camadas[a][1]["sha256"]}
              for a in ("2024", "2025")}
    del camadas
    gc.collect()
    t_rede = time.perf_counter() - t0
    print(f"Rede montada em {t_rede:.1f} s", flush=True)

    transformer = pyproj.Transformer.from_crs("EPSG:4326", CRS_TRABALHO, always_xy=True)
    ref_dist = {tuple(sorted((r["id_posto_a"], r["id_posto_b"]))): r for r in linhas_dist}

    linhas_res: list[dict[str, str]] = []
    linhas_cls: list[dict[str, str]] = []
    gate_dist: dict[str, Any] = {}
    desempenho: dict[str, Any] = {"rede_s": round(t_rede, 1)}

    for janela in JANELAS:
        t_a = time.perf_counter()
        sel = treino_do_ano(janela, _ler_csv(CSV_PONTOS[janela]))
        alvos = {r["id_posto"] for r in linhas_bench if r["ano_base"] == janela}
        entrada = []
        for r in sel:
            x, y = transformer.transform(float(r["lon"]), float(r["lat"]))
            entrada.append({"id_posto": r["id"], "x": float(x), "y": float(y), "br": str(r["br"] or "").zfill(3)})
        proj = pnct_projetar(grafo, entrada, linhagem_val=LINHAGEM)
        if any(pp.componente != pts.COMP_PRINCIPAL for pp in proj.postos):
            raise HardGuardError(f"{janela}: ponto fora do componente principal na projeção")
        pares = pnct_distancias(proj, linhagem_val=LINHAGEM)
        del proj
        n_conf = gate_distancia(janela, pares, alvos, ref_dist)
        print(f"Gate de distância {janela} aprovado: {n_conf} pares", flush=True)

        ids = sorted(r["id"] for r in sel)
        idx = {k: i for i, k in enumerate(ids)}
        n = len(ids)
        m_rede = np.full((n, n), np.nan)
        m_euc = np.full((n, n), np.nan)
        np.fill_diagonal(m_rede, 0.0)
        np.fill_diagonal(m_euc, 0.0)
        for p in pares:
            if p["d_rede_m"] is None or p["conectado"] != 1:
                raise HardGuardError(f"{janela}: par desconectado {p['id_posto_a']} × {p['id_posto_b']}")
            dr_, de_ = float(p["d_rede_m"]), float(p["d_euclid_m"])
            if de_ == 0.0:
                raise HardGuardError(f"{janela}: d_euclid == 0 em {p['id_posto_a']} × {p['id_posto_b']}")
            if dr_ < de_ - TOL_FOLGA_REDE_M:
                raise HardGuardError(f"{janela}: d_rede < d_euclid − 1 m em {p['id_posto_a']} × {p['id_posto_b']}")
            i, k = idx[p["id_posto_a"]], idx[p["id_posto_b"]]
            m_rede[i, k] = m_rede[k, i] = dr_
            m_euc[i, k] = m_euc[k, i] = de_
        del pares
        gc.collect()
        if np.isnan(m_rede).any() or np.isnan(m_euc).any():
            raise HardGuardError(f"{janela}: matriz de distância incompleta")
        i_idx, j_idx = np.triu_indices(n, k=1)
        dr64, de64 = m_rede[i_idx, j_idx], m_euc[i_idx, j_idx]
        razao = dr64 / de64  # Decisão 7: float64, antes do cast para float32
        # Decisão 1: matrizes float32 como no benchmark, para as classes
        dists = {"rede": dr64.astype(np.float32), "euclidiana": de64.astype(np.float32)}
        y_por_id = {r["id"]: math.log(float(r["vmda"])) for r in sel}
        y = np.array([y_por_id[k] for k in ids], dtype=float)
        sq = (y[i_idx] - y[j_idx]) ** 2
        classes = {m: classes_bordas_fixas(dists[m], sq, bordas[m]) for m in METRICAS}
        L = [{"id_posto_a": ids[i], "id_posto_b": ids[j]} for i, j in zip(i_idx, j_idx)]
        envelope_permutacao(y_por_id, {m: L for m in METRICAS}, classes,
                            n_perm=params["n_perm"], semente=params["semente"])
        idx_3prim = np.concatenate([c["indices_pares"] for c in classes["euclidiana"]
                                    if c["classe"] <= params["n_classes_avaliadas"]])
        r_all = arred4(float(np.median(razao)))
        r_3 = arred4(float(np.median(razao[idx_3prim])))
        for m in METRICAS:
            lc = linhas_classes(janela, m, classes[m], bordas[m])
            linhas_cls.extend(lc)
            linhas_res.append(linha_resumo(janela, m, lc, params, bordas[m], n, r_all, r_3, len(razao)))
        gate_dist[janela] = {"pares_conferidos": n_conf, "n_alvos_ano": len(alvos),
                             "criterio": "f'{d:.2f}' == d_rede_m e d_euclid_m de kriging_benchmark_justo_distancias.csv"}
        desempenho[janela] = {
            "tempo_s": round(time.perf_counter() - t_a, 1),
            "pico_rss_mb_acumulado": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        }
        print(f"{janela}: {desempenho[janela]}", flush=True)

    if len(linhas_res) != 4 or len(linhas_cls) != 40:
        raise HardGuardError(f"Saídas com tamanho inesperado: {len(linhas_res)} / {len(linhas_cls)}")

    sha_res = _gravar_csv(saida_csv, COLUNAS_RESUMO, linhas_res)
    sha_cls = _gravar_csv(saida_classes_csv, COLUNAS_CLASSES, linhas_cls)

    commit = obter_git_commit()
    constantes = {
        "linhagem": LINHAGEM,
        "conjunto": CONJUNTO,
        "filtro_treino": "selecionado_primaria == 1 (links Referencial, componente c01)",
        "y": "ln(vmda)",
        "n_treino_esperado": N_TREINO_ESPERADO,
        "bordas_origem": BORDAS_ORIGEM,
        "bordas_regra": "linspace(0, d_max_100/2, 11) por métrica, d_max_100 sobre os 100 postos 2024 "
                        "(kriging_benchmark_justo.csv loocv/principal_ge240) com distâncias de "
                        "kriging_benchmark_justo_distancias.csv; mesmas bordas nos dois anos",
        "bordas_m": bordas,
        "atribuicao_classe": "[e_k, e_{k+1}), última fechada à direita, par acima de e_10 fora",
        "distancias_classes": "float32 (como as matrizes do benchmark)",
        "n_classes": N_CLASSES,
        "n_perm": params["n_perm"],
        "semente": params["semente"],
        "permutacao": "y entre os pontos do ano, mesma permutação nas duas métricas",
        "quantil_inferior": params["quantil_inferior"],
        "quantil_superior": params["quantil_superior"],
        "regra_rejeicao": params["regra_rejeicao"],
        "regra_veredito": "unilateral: tem_estrutura = 1 se >= limiar_estrutura das classes 1..n_classes_avaliadas "
                          "têm gamma_obs < env_p025; classes acima de env_p975 são informadas à parte "
                          "(classes_acima_3prim) e NÃO entram no veredito",
        "limiar_estrutura": params["limiar_estrutura"],
        "n_classes_avaliadas": params["n_classes_avaliadas"],
        "razao": "mediana de d_rede/d_euclid em float64 sobre todos os pares do treino do ano; "
                 "_3prim sobre os pares das classes 1-3 de d_E; 4 casas ROUND_HALF_UP",
        "crs": CRS_TRABALHO,
        "rede": prov_rede,
    }
    versoes = {"numpy": np.__version__, "pyproj": pyproj.__version__, "scipy": scipy.__version__,
               "shapely": shapely.__version__}
    extras = {
        "brutos": brutos,
        "manifestos_conferidos": "conferir_manifestos (bin/kriging_benchmark_justo.py)",
        "gate_protocolo": gate_prot,
        "gate_distancia": gate_dist,
        "desempenho": desempenho,
    }
    for caminho, sha, n_l in ((saida_csv, sha_res, 4), (saida_classes_csv, sha_cls, 40)):
        prov_path = caminho.with_suffix(".prov.json")
        prov = prov_resultado(
            caminho_csv=caminho, sha256_csv=sha, n_linhas=n_l, entradas=entradas, constantes=constantes,
            versoes=versoes, commit=commit, gerado_em=_timestamp_reaproveitado(prov_path, sha), script=SCRIPT,
        )
        prov.update(extras)
        prov_path.write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"resumo": linhas_res, "classes": linhas_cls, "desempenho": desempenho}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pré-teste de dependência espacial no treino cl_dnit (D30-02).")
    parser.add_argument("--saida-csv", type=pathlib.Path, default=SAIDA_CSV)
    parser.add_argument("--saida-classes", type=pathlib.Path, default=SAIDA_CLASSES_CSV)
    args = parser.parse_args(argv)
    try:
        res = executar(args.saida_csv, args.saida_classes)
    except ValueError as e:  # HardGuardError é ValueError
        print(f"ERRO [exit 3]: {e}", file=sys.stderr)
        return 3
    for r in res["resumo"]:
        print(r["ano_base"], r["metrica"], r["classes_abaixo_3prim"], r["classes_acima_3prim"],
              r["veredito"], r["razao_dr_de_mediana"], r["razao_dr_de_mediana_3prim"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
