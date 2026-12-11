#!/usr/bin/env python3
"""Predição por link de VMDa na malha dos 10 corredores da cl_dnit (Passo 1 do PLAN).

Gera predições ilustrativas de VMDa (2024) para cada link pertencente aos 10 corredores
rodoviários federais sob a Regra A' (2.486 links na união sem repetição), utilizando:
1. Oficial: VMDa oficial do link na camada VGeo 2024 (vmda_total).
2. Network Kriging (rede_exp): Kriging Ordinário sobre distâncias em rede viária
   (menor caminho no grafo VGeo 2024 sem conectores), com ajuste de semivariograma
   exponencial no treino completo (590 postos de contagem selecionados em 2024)
   e retransformação lognormal não-enviesada de Cressie.
3. Kriging Euclidiano (euclid_exp): Kriging Ordinário sobre distâncias euclidianas planas
   (EPSG:5880), com o mesmo treino e retransformação.

Decisões do PLAN (2026-11-08):
- Decisão 1: 1 ponto de predição por link (ponto médio linear em EPSG:5880), projetado
  no grafo da cl_dnit com os mesmos parâmetros dos alvos. Link fora do componente
  principal: sem predição, contado e relatado.
- Decisão 2: Treino = 590 pontos selecionado_primaria == 1 de pontos_contagem_2024.csv, ln(VMDa).
- Decisão 3: Funções de ajuste, classes, famílias, checagem spectral e kriging ordinário
  importadas diretamente do benchmark, sem reimplementar.
- Decisão 4: VMDa oficial do link VGeo.
- Decisão 5: Saídas em bases/pnct-vmda/resultados/cl_dnit/ (com .prov.json vizinho):
  - vmda_links_modelos_2024.csv
  - vmda_links_modelos_2024_resumo.csv
- Decisão 7: Guardas de integridade (links preditos + sem predição = 2.486, VMDa > 0, etc.).

Uso:
  ~/.venvs/geo/bin/python -m bin.pnct_cl_dnit_vmda_links
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import pathlib
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin import pnct_cl_dnit_mapa as cld
from bin import pnct_cl_dnit_pontos as pts
from bin.antt_pedagio_apuracao import calcular_sha256, obter_git_commit, salvar_csv_e_prov
from bin.kriging_benchmark_justo import MIN_PARES, N_CLASSES, TOL_PD
from bin.network_kriging_benchmark_2025 import (
    ajustar_dobra_d,
    checar_pd,
    geh,
    krigar_lognormal_d,
)
from bin.pnct_caminhos import (
    BRS_CL_DNIT,
    resultados_dir,
)

SCRIPT_RELATIVO = "bin/pnct_cl_dnit_vmda_links.py"
RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"
RAW_VMDA_DIR = ROOT / "raw" / "pnct-vmda"

ARQ_LINKS_CSV = "vmda_links_modelos_2024.csv"
ARQ_RESUMO_CSV = "vmda_links_modelos_2024_resumo.csv"

COLUNAS_LINKS: tuple[str, ...] = (
    "id_pnct",
    "corredores",
    "km",
    "vmda_oficial",
    "vmda_rede_exp",
    "var_log_rede_exp",
    "vmda_euclid_exp",
    "var_log_euclid_exp",
    "componente",
)

COLUNAS_RESUMO: tuple[str, ...] = (
    "modelo",
    "classe_vmda",
    "km",
    "pct_km",
    "mediana_razao_oficial",
    "pct_km_geh_menor_5",
)

CLASSES_VMDA: tuple[str, ...] = (
    "0–1.000",
    "1.001–2.500",
    "2.501–5.000",
    "5.001–7.500",
    "7.501–10.000",
    "10.001–15.000",
    "15.001–25.000",
    "25.001–50.000",
    "> 50.000",
)


def classificar_vmda(v: float | None) -> str:
    """Classifica valor de VMDa nas 9 classes oficiais da camada VGeo (Decisão 6)."""
    if v is None or math.isnan(v) or v <= 0:
        return "sem_dado"
    if v <= 1000.0:
        return "0–1.000"
    if v <= 2500.0:
        return "1.001–2.500"
    if v <= 5000.0:
        return "2.501–5.000"
    if v <= 7500.0:
        return "5.001–7.500"
    if v <= 10000.0:
        return "7.501–10.000"
    if v <= 15000.0:
        return "10.001–15.000"
    if v <= 25000.0:
        return "15.001–25.000"
    if v <= 50000.0:
        return "25.001–50.000"
    return "> 50.000"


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
    return xs[baixo] + frac * (xs[alto] - xs[baixo])


def executar(
    saida_dir: pathlib.Path | str | None = None,
    raw_dir: pathlib.Path = RAW_VMDA_DIR,
) -> dict[str, Any]:
    """Executa o pipeline completo de predição por link da cl_dnit."""
    import numpy as np
    import pyproj
    import pyogrio
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph
    from bin.network_kriging_preteste import (
        FRAC_SUPERPOSICAO,
        GRADE_NODING_M,
        TOL_SUPERPOSICAO_M,
        deduplicar,
        montar_grafo,
        projetar_pontos_geometria_real,
    )

    t_inicio = time.perf_counter()
    res_dir = pathlib.Path(saida_dir) if saida_dir else RESULTADOS_DIR
    res_dir.mkdir(parents=True, exist_ok=True)

    print("→ 1. Carregando malha VGeo 2024 e selecionando os links dos corredores...")
    links_vgeo, prov_camada = pts.ler_camada("2024", raw_dir=raw_dir)

    # Carrega vmda_total de todos os links diretamente do shapefile
    zip_path = raw_dir / "vmda_modelagem_2024.zip"
    uri_vgeo = f"/vsizip/{zip_path.resolve()}/(Camada VGeo) VMDa - Modelagem 2024/(Camada VGeo) VMDa - Modelagem 2024.shp"
    df_vgeo = pyogrio.read_dataframe(
        uri_vgeo,
        read_geometry=False,
        columns=["id_pnct", "vmda_total"],
    )
    map_vmda = dict(zip(df_vgeo["id_pnct"].astype(str), df_vgeo["vmda_total"]))
    del df_vgeo

    for lk in links_vgeo:
        lk["vmda_total"] = map_vmda.get(str(lk["id_pnct"]), 0.0)

    # Links dos 10 corredores (Regra A', união sem repetição, sem Conector)
    sel_links = cld.links_malha(links_vgeo, BRS_CL_DNIT)
    if len(sel_links) != 2486:
        raise ValueError(
            f"Guarda Decisão 1 violada: esperados 2.486 links nos corredores, obtidos {len(sel_links)}"
        )
    print(f"   Links selecionados nos 10 corredores: {len(sel_links)}")

    # Conferência do VMDa oficial dos links
    n_sem_oficial = sum(1 for lk in sel_links if lk["vmda_total"] is None or float(lk["vmda_total"]) <= 0)
    if n_sem_oficial > 0:
        print(f"   AVISO (Decisão 4): {n_sem_oficial} links sem VMDa oficial (> 0)")
    else:
        print("   Todos os 2.486 links possuem VMDa oficial válido (> 0).")

    print("→ 2. Carregando pontos de treino (590 selecionado_primaria de 2024)...")
    cam_treino = RESULTADOS_DIR / "pontos_contagem_2024.csv"
    with open(cam_treino, encoding="utf-8") as f:
        tr_rows = [r for r in csv.DictReader(f) if r.get("selecionado_primaria") == "1"]

    if len(tr_rows) != 590:
        raise ValueError(
            f"Guarda Decisão 2 violada: esperados 590 pontos de treino, obtidos {len(tr_rows)}"
        )

    tr_proj = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5880", always_xy=True)
    postos_tr: list[dict[str, Any]] = []
    entrada_tr: list[dict[str, Any]] = []
    for r in tr_rows:
        x, y = tr_proj.transform(float(r["lon"]), float(r["lat"]))
        pid = f"tr:{r['id']}"
        vm = float(r["vmda"])
        item = {
            "id_posto": pid,
            "x": float(x),
            "y": float(y),
            "vmda": vm,
            "y_log": math.log(vm),
        }
        postos_tr.append(item)
        entrada_tr.append({"id_posto": pid, "x": float(x), "y": float(y)})

    print("→ 3. Preparando pontos médios lineares dos links de predição...")
    entrada_pred: list[dict[str, Any]] = []
    links_info: list[dict[str, Any]] = []
    for lk in sel_links:
        geom = lk["geometry"]
        mid = geom.interpolate(0.5, normalized=True)
        lk_id = str(lk["id_pnct"])
        pid = f"pred:{lk_id}"
        km = float(geom.length / 1000.0)
        vm_ofc = float(lk["vmda_total"]) if lk["vmda_total"] is not None else 0.0
        entrada_pred.append({"id_posto": pid, "x": float(mid.x), "y": float(mid.y)})
        links_info.append({
            "id_pnct": lk_id,
            "id_posto": pid,
            "corredores": str(lk.get("corredores", "")),
            "km": km,
            "vmda_oficial": vm_ofc,
        })

    print("→ 4. Montando o grafo da cl_dnit e projetando pontos (treino + predição)...")
    feicoes = [dict(lk) for lk in links_vgeo if lk["classifica"] != "Conector"]
    mantidas, _ = deduplicar(feicoes, tol_superposicao=TOL_SUPERPOSICAO_M, frac_superposicao=FRAC_SUPERPOSICAO)
    del feicoes
    gc.collect()

    t_grafo = time.perf_counter()
    grafo = montar_grafo(mantidas, tol_folga=50.0, grade_noding=GRADE_NODING_M)
    del mantidas
    gc.collect()
    print(f"   Grafo montado em {time.perf_counter() - t_grafo:.1f}s. Nós: {len(grafo.nos)}, Arestas: {len(grafo.arestas)}")

    t_proj = time.perf_counter()
    proj = projetar_pontos_geometria_real(grafo, entrada_tr + entrada_pred)
    del grafo
    gc.collect()
    print(f"   Projeção concluída em {time.perf_counter() - t_proj:.1f}s.")

    # Mapeamento dos pontos projetados
    proj_map = {pp.id_posto: pp for pp in proj.postos}

    # Conferência do treino
    for p in postos_tr:
        pp = proj_map[p["id_posto"]]
        p["no_id"] = pp.no_id
        p["componente"] = pp.componente
        p["x_proj"] = pp.x_proj
        p["y_proj"] = pp.y_proj
        if pp.componente != pts.COMP_PRINCIPAL:
            raise ValueError(f"Guarda violada: ponto de treino {p['id_posto']} fora do componente principal")

    # Componente dos links de predição
    n_pred_c01 = 0
    n_pred_fora = 0
    for lk in links_info:
        pp = proj_map[lk["id_posto"]]
        lk["no_id"] = pp.no_id
        lk["componente"] = pp.componente
        lk["x_proj"] = pp.x_proj
        lk["y_proj"] = pp.y_proj
        if pp.componente == pts.COMP_PRINCIPAL:
            n_pred_c01 += 1
        else:
            n_pred_fora += 1

    print(f"   Links de predição no componente principal: {n_pred_c01}; fora do principal: {n_pred_fora}")

    print("→ 5. Calculando distâncias em rede e euclidianas...")
    # Monta matriz de adjacência da rede projetada
    menores_pesos: dict[tuple[int, int], float] = {}
    for u, v, w in proj.grafo.arestas:
        if u == v:
            continue
        par = (min(u, v), max(u, v))
        peso = float(w)
        if par not in menores_pesos or peso < menores_pesos[par]:
            menores_pesos[par] = peso

    max_nid = max(proj.grafo.nos.keys()) if proj.grafo.nos else 0
    n_nodes = max_nid + 1
    row_adj: list[int] = []
    col_adj: list[int] = []
    data_adj: list[float] = []
    for (u, v), w in menores_pesos.items():
        row_adj.extend([u, v])
        col_adj.extend([v, u])
        data_adj.extend([w, w])
    del menores_pesos
    gc.collect()

    matriz_adj = sp.csr_matrix((data_adj, (row_adj, col_adj)), shape=(n_nodes, n_nodes))
    del row_adj, col_adj, data_adj
    gc.collect()

    tr_node_indices = [p["no_id"] for p in postos_tr]
    t_dijkstra = time.perf_counter()
    dists_tr = csgraph.dijkstra(matriz_adj, directed=False, indices=tr_node_indices)
    del matriz_adj
    gc.collect()
    print(f"   Dijkstra a partir dos {len(tr_node_indices)} pontos de treino em {time.perf_counter() - t_dijkstra:.1f}s.")

    # Matrizes de rede
    D_re_tr = dists_tr[:, tr_node_indices]
    if not np.allclose(D_re_tr, D_re_tr.T) or not np.allclose(np.diag(D_re_tr), 0.0):
        raise ValueError("Guarda violada: D_re_tr assimétrica ou diagonal não nula")
    if not np.all(np.isfinite(D_re_tr)):
        raise ValueError("Guarda violada: distâncias infinitas na rede entre pontos de treino")

    # Coordenadas projetadas
    xy_tr = np.array([[p["x_proj"], p["y_proj"]] for p in postos_tr], dtype=float)
    y_tr = np.array([p["y_log"] for p in postos_tr], dtype=float)

    # Matriz euclidiana de treino
    D_eu_tr = np.hypot(xy_tr[:, 0, None] - xy_tr[None, :, 0], xy_tr[:, 1, None] - xy_tr[None, :, 1])

    print("→ 6. Ajustando semivariogramas no treino completo (Decisão 3)...")
    # (a) rede_exp
    res_re = ajustar_dobra_d(D_re_tr, y_tr, n_classes=N_CLASSES, min_pares=MIN_PARES)
    mod_re = res_re.modelo
    if mod_re is None:
        raise SystemExit(f"ERRO DURO: Ajuste do variograma rede_exp falhou: {res_re.motivo}")
    pd_re = checar_pd(D_re_tr, mod_re, tol_pd=TOL_PD)
    if not pd_re.pd_ok:
        raise SystemExit(
            f"ERRO DURO: Matriz de covariância rede_exp não é positiva-definida: "
            f"autovalor mínimo = {pd_re.min_autovalor:.6e}"
        )
    print(
        f"   rede_exp: pepita={mod_re.pepita:.4f}, patamar={mod_re.patamar:.4f}, "
        f"alcance={mod_re.alcance:.1f} m, sse={mod_re.sse:.4f}, min_autovalor={pd_re.min_autovalor:.6e}"
    )

    # (b) euclid_exp
    res_ee = ajustar_dobra_d(D_eu_tr, y_tr, n_classes=N_CLASSES, min_pares=MIN_PARES)
    mod_ee = res_ee.modelo
    if mod_ee is None:
        raise SystemExit(f"ERRO DURO: Ajuste do variograma euclid_exp falhou: {res_ee.motivo}")
    pd_ee = checar_pd(D_eu_tr, mod_ee, tol_pd=TOL_PD)
    if not pd_ee.pd_ok:
        raise SystemExit(
            f"ERRO DURO: Matriz de covariância euclid_exp não é positiva-definida: "
            f"autovalor mínimo = {pd_ee.min_autovalor:.6e}"
        )
    print(
        f"   euclid_exp: pepita={mod_ee.pepita:.4f}, patamar={mod_ee.patamar:.4f}, "
        f"alcance={mod_ee.alcance:.1f} m, sse={mod_ee.sse:.4f}, min_autovalor={pd_ee.min_autovalor:.6e}"
    )

    print("→ 7. Realizando predições de Kriging Ordinário...")
    # Seleciona links no componente principal para predição
    links_c01 = [lk for lk in links_info if lk["componente"] == pts.COMP_PRINCIPAL]
    c01_node_indices = [lk["no_id"] for lk in links_c01]

    D_re_alvo = dists_tr[:, c01_node_indices]
    del dists_tr
    gc.collect()

    xy_c01 = np.array([[lk["x_proj"], lk["y_proj"]] for lk in links_c01], dtype=float)
    D_eu_alvo = np.hypot(xy_tr[:, 0, None] - xy_c01[None, :, 0], xy_tr[:, 1, None] - xy_c01[None, :, 1])

    t_krig = time.perf_counter()
    z_re, var_re, _mu_re, vmda_re, _ = krigar_lognormal_d(D_re_tr, y_tr, D_re_alvo, mod_re)
    z_ee, var_ee, _mu_ee, vmda_ee, _ = krigar_lognormal_d(D_eu_tr, y_tr, D_eu_alvo, mod_ee)
    print(f"   Kriging para {len(links_c01)} links concluído em {time.perf_counter() - t_krig:.2f}s.")

    # Mapeia predições de volta aos links
    for idx, lk in enumerate(links_c01):
        lk["vmda_rede_exp"] = float(vmda_re[idx])
        lk["var_log_rede_exp"] = float(var_re[idx])
        lk["vmda_euclid_exp"] = float(vmda_ee[idx])
        lk["var_log_euclid_exp"] = float(var_ee[idx])

    for lk in links_info:
        if lk["componente"] != pts.COMP_PRINCIPAL:
            lk["vmda_rede_exp"] = None
            lk["var_log_rede_exp"] = None
            lk["vmda_euclid_exp"] = None
            lk["var_log_euclid_exp"] = None

    print("→ 8. Montando tabelas de saída...")
    # Ordenação determinística por id_pnct numérico
    links_info.sort(key=lambda item: int(item["id_pnct"]))

    linhas_links_csv: list[dict[str, Any]] = []
    for lk in links_info:
        linhas_links_csv.append({
            "id_pnct": lk["id_pnct"],
            "corredores": lk["corredores"],
            "km": f"{lk['km']:.3f}",
            "vmda_oficial": f"{lk['vmda_oficial']:.2f}" if lk["vmda_oficial"] > 0 else "",
            "vmda_rede_exp": f"{lk['vmda_rede_exp']:.2f}" if lk["vmda_rede_exp"] is not None else "",
            "var_log_rede_exp": f"{lk['var_log_rede_exp']:.4f}" if lk["var_log_rede_exp"] is not None else "",
            "vmda_euclid_exp": f"{lk['vmda_euclid_exp']:.2f}" if lk["vmda_euclid_exp"] is not None else "",
            "var_log_euclid_exp": f"{lk['var_log_euclid_exp']:.4f}" if lk["var_log_euclid_exp"] is not None else "",
            "componente": lk["componente"],
        })

    # Resumo por modelo (Decisão 5)
    km_total = sum(lk["km"] for lk in links_info)
    modelos_chaves = ("oficial", "rede_exp", "euclid_exp")
    resumo_modelos_dict: dict[str, Any] = {}
    linhas_resumo_csv: list[dict[str, Any]] = []

    for mod in modelos_chaves:
        col_vmda = f"vmda_{mod}"
        km_por_classe: dict[str, float] = {cls: 0.0 for cls in CLASSES_VMDA}
        razoes: list[float] = []
        km_geh_lt5 = 0.0

        for lk in links_info:
            v = lk.get(col_vmda)
            v_ofc = lk.get("vmda_oficial", 0.0)
            km_val = lk["km"]
            cls = classificar_vmda(v)
            if cls in km_por_classe:
                km_por_classe[cls] += km_val

            if v is not None and v > 0 and v_ofc > 0:
                razoes.append(v / v_ofc)
                g = geh(v, v_ofc)
                if g < 5.0:
                    km_geh_lt5 += km_val

        mediana_razao = percentil(razoes, 50.0) if razoes else float("nan")
        pct_geh_lt5 = 100.0 * km_geh_lt5 / km_total if km_total > 0 else 0.0

        resumo_modelos_dict[mod] = {
            "km_por_classe": {k: round(v, 1) for k, v in km_por_classe.items()},
            "pct_por_classe": {k: round(100.0 * v / km_total, 1) for k, v in km_por_classe.items()},
            "mediana_razao_oficial": round(mediana_razao, 3),
            "pct_km_geh_menor_5": round(pct_geh_lt5, 1),
        }

        for cls in CLASSES_VMDA:
            km_c = km_por_classe[cls]
            pct_c = 100.0 * km_c / km_total if km_total > 0 else 0.0
            linhas_resumo_csv.append({
                "modelo": mod,
                "classe_vmda": cls,
                "km": f"{km_c:.1f}",
                "pct_km": f"{pct_c:.1f}",
                "mediana_razao_oficial": f"{mediana_razao:.3f}",
                "pct_km_geh_menor_5": f"{pct_geh_lt5:.1f}",
            })

    # Medição de tempo e memória
    tempo_total = time.perf_counter() - t_inicio
    pico_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    pico_rss_mb = pico_rss_kb / 1024.0

    print(f"→ 9. Salvando CSVs e arquivos .prov.json (Pico RSS: {pico_rss_mb:.1f} MB, Tempo: {tempo_total:.1f}s)...")
    git_commit = obter_git_commit(ROOT)
    entradas_prov = {
        "vmda_modelagem_2024": {
            "caminho": "raw/pnct-vmda/vmda_modelagem_2024.zip",
            "sha256": calcular_sha256(zip_path),
        },
        "pontos_contagem_2024": {
            "caminho": "bases/pnct-vmda/resultados/cl_dnit/pontos_contagem_2024.csv",
            "sha256": calcular_sha256(cam_treino),
        },
    }

    constantes_prov = {
        "brs_alvo": list(BRS_CL_DNIT),
        "n_links_esperados": 2486,
        "n_links_preditos": n_pred_c01,
        "n_links_sem_predicao": n_pred_fora,
        "n_treino": len(tr_rows),
        "classes_vmda": list(CLASSES_VMDA),
        "variograma_rede_exp": {
            "tipo": mod_re.tipo,
            "pepita": round(mod_re.pepita, 4),
            "patamar": round(mod_re.patamar, 4),
            "alcance_m": round(mod_re.alcance, 1),
            "sse": round(mod_re.sse, 6),
            "min_autovalor": pd_re.min_autovalor,
            "pd_ok": pd_re.pd_ok,
        },
        "variograma_euclid_exp": {
            "tipo": mod_ee.tipo,
            "pepita": round(mod_ee.pepita, 4),
            "patamar": round(mod_ee.patamar, 4),
            "alcance_m": round(mod_ee.alcance, 1),
            "sse": round(mod_ee.sse, 6),
            "min_autovalor": pd_ee.min_autovalor,
            "pd_ok": pd_ee.pd_ok,
        },
        "pico_memoria_mb": round(pico_rss_mb, 1),
        "tempo_total_s": round(tempo_total, 1),
        "resumo_modelos": resumo_modelos_dict,
    }

    salvar_csv_e_prov(
        caminho_csv=res_dir / ARQ_LINKS_CSV,
        colunas=COLUNAS_LINKS,
        linhas=linhas_links_csv,
        entradas=entradas_prov,
        constantes=constantes_prov,
        commit=git_commit,
        script=SCRIPT_RELATIVO,
    )

    salvar_csv_e_prov(
        caminho_csv=res_dir / ARQ_RESUMO_CSV,
        colunas=COLUNAS_RESUMO,
        linhas=linhas_resumo_csv,
        entradas=entradas_prov,
        constantes=constantes_prov,
        commit=git_commit,
        script=SCRIPT_RELATIVO,
    )

    if pico_rss_mb > 4500.0:
        raise ValueError(
            f"Guarda Decisão 7 violada: pico de memória {pico_rss_mb:.1f} MB excede teto de 4.500 MB"
        )

    return {
        "n_links_preditos": n_pred_c01,
        "n_links_sem_predicao": n_pred_fora,
        "variograma_rede_exp": constantes_prov["variograma_rede_exp"],
        "variograma_euclid_exp": constantes_prov["variograma_euclid_exp"],
        "tempo_total_s": tempo_total,
        "pico_memoria_mb": pico_rss_mb,
        "resumo": resumo_modelos_dict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predição por link de VMDa na malha dos 10 corredores.")
    parser.add_argument("--saida-dir", type=pathlib.Path, default=None, help="Diretório de saída.")
    args = parser.parse_args()

    rel = executar(saida_dir=args.saida_dir)
    print("\n" + "=" * 60)
    print("RELATÓRIO DE EXECUÇÃO (Passo 1 / Decisões 1–5, 7):")
    print(f"Links preditos: {rel['n_links_preditos']}")
    print(f"Sem predição: {rel['n_links_sem_predicao']}")
    print("\nParâmetros ajustados:")
    print(f"  rede_exp: {rel['variograma_rede_exp']}")
    print(f"  euclid_exp: {rel['variograma_euclid_exp']}")
    print(f"\nTempo total: {rel['tempo_total_s']:.1f}s")
    print(f"Pico de memória: {rel['pico_memoria_mb']:.1f} MB")
    print("\nResumo da Decisão 5:")
    for mod, st in rel["resumo"].items():
        print(f"  [{mod}] mediana_razao={st['mediana_razao_oficial']}, % GEH<5={st['pct_km_geh_menor_5']}%")
        print(f"    km por classe: {st['km_por_classe']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
