"""Envelope de permutação do semivariograma empírico do PNCT 2024 (R4-04).

Aplica o protocolo do pré-teste de 2025 (999 permutações de y com semente
20261019, mesma permutação para euclidiana e rede, quantis empíricos pontuais
2,5% e 97,5%, regra unilateral gamma < env_p025) aos 60 postos contínuos de
2024 (recorte principal_ge240, 1.770 pares).

Classes reconstruídas com classes_por_distancia e reconciliadas célula a
célula contra bases/pnct-vmda/resultados/semivariograma_empirico_2024.csv.

Topo stdlib-only. numpy é importado de forma lazy dentro das funções.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import json
import math
import pathlib
import sys
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.fig_semivariogramas_2024 import (  # noqa: E402 (stdlib-only no topo)
    ANO_BASE,
    CSV_BENCHMARK,
    CSV_DISTANCIAS,
    N_CLASSES,
    N_POSTOS_ESPERADO,
    RECORTE,
    TIPOS_DISTANCIA,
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
from bin.pnct_caminhos import (
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)
from bin.network_kriging_preteste import (  # noqa: E402 (stdlib-only no topo)
    N_PERM,
    SEMENTE,
    envelope_permutacao,
)
from bin.preteste_permutacao_resumo import (  # noqa: E402 (stdlib-only)
    extrair_parametros_fonte,
)

RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"

CSV_SEMIVARIOGRAMA: pathlib.Path = RESULTADOS_DIR / "semivariograma_empirico_2024.csv"
CSV_RESUMO_PRETESTE: pathlib.Path = RESULTADOS_DIR / "preteste_permutacao_resumo.csv"
FONTE_PRETESTE: pathlib.Path = ROOT / "bin" / "network_kriging_preteste.py"

SAIDA_CSV: pathlib.Path = RESULTADOS_DIR / "envelope_permutacao_2024.csv"
SAIDA_PROV: pathlib.Path = RESULTADOS_DIR / "envelope_permutacao_2024.prov.json"
SAIDA_RESUMO_CSV: pathlib.Path = RESULTADOS_DIR / "envelope_permutacao_2024_resumo.csv"
SAIDA_RESUMO_PROV: pathlib.Path = RESULTADOS_DIR / "envelope_permutacao_2024_resumo.prov.json"

SCRIPT: str = "bin/envelope_permutacao_2024.py"

COLUNAS_ENVELOPE: tuple[str, ...] = (
    "ano_base",
    "recorte",
    "metrica",
    "classe",
    "d_media_km",
    "n_pares",
    "gamma_obs",
    "env_p025",
    "env_p975",
    "abaixo_envelope",
)

COLUNAS_RESUMO: tuple[str, ...] = (
    "ano_base",
    "recorte",
    "metrica",
    "conjunto_pares",
    "n_postos",
    "n_pares_total",
    "n_pares_em_classes",
    "n_classes",
    "n_perm",
    "semente",
    "gerador",
    "versao_numpy",
    "aplicacao_permutacao",
    "quantil_inferior",
    "quantil_superior",
    "metodo_quantil",
    "regra_rejeicao",
    "nivel_significancia",
    "n_classes_abaixo",
    "classes_abaixo",
    "n_classes_avaliadas",
    "n_classes_abaixo_3prim",
    "classes_abaixo_3prim",
    "limiar_estrutura",
    "tem_estrutura",
)


# ---------------------------------------------------------------------------
# Funções puras
# ---------------------------------------------------------------------------

def classes_por_distancia(
    dists: Any,
    sq: Any,
    n_classes: int,
) -> list[dict[str, Any]]:
    """Calcula classes de distância com a regra de variograma_empirico_d (Decisão 3).

    Classes de largura igual h_max / n_classes, onde h_max = d_max / 2.
    Intervalos [edge_k, edge_{k+1}), com a última classe fechada à direita.
    Pares acima de h_max ficam fora de qualquer classe.
    Classe vazia levanta ValueError.
    """
    import numpy as np

    dists_arr = np.asarray(dists, dtype=float).ravel()
    sq_arr = np.asarray(sq, dtype=float).ravel()
    if len(dists_arr) == 0:
        raise ValueError("Vetor de distâncias vazio")
    if len(dists_arr) != len(sq_arr):
        raise ValueError(
            f"Tamanho incompatível entre dists ({len(dists_arr)}) e sq ({len(sq_arr)})"
        )
    if n_classes < 1:
        raise ValueError(f"n_classes deve ser >= 1, obtido {n_classes}")

    d_max = float(np.max(dists_arr))
    if d_max <= 0.0:
        raise ValueError("Distância máxima deve ser positiva")

    h_max = d_max / 2.0
    bin_edges = np.linspace(0.0, h_max, n_classes + 1)

    classes: list[dict[str, Any]] = []
    for k in range(n_classes):
        edge_low = bin_edges[k]
        edge_high = bin_edges[k + 1]
        if k == n_classes - 1:
            mask = (dists_arr >= edge_low) & (dists_arr <= edge_high)
        else:
            mask = (dists_arr >= edge_low) & (dists_arr < edge_high)

        idx = np.where(mask)[0]
        count = len(idx)
        if count == 0:
            raise ValueError(f"Classe {k + 1} está vazia (0 pares)")

        h_mean = float(np.mean(dists_arr[idx]))
        gamma_val = float(0.5 * np.mean(sq_arr[idx]))
        classes.append({
            "classe": k + 1,
            "indices_pares": idx,
            "n_pares": int(count),
            "h_medio": h_mean,
            "gamma": gamma_val,
        })
    return classes


def reconciliar_classes(
    classes: dict[str, Sequence[dict[str, Any]]] | Sequence[dict[str, Any]],
    linhas_ref: Sequence[dict[str, Any]],
    metrica: str | None = None,
) -> None:
    """Valida classes calculadas contra as células publicadas em semivariograma_empirico_2024.csv.

    Confere para cada (métrica, classe):
    - n_pares igual
    - d_media_km (str(round(h_medio / 1000, 3))) igual
    - gamma (str(round(gamma, 6))) igual
    Discrepância levanta ValueError.
    """
    if isinstance(classes, dict):
        itens = [(m, c) for m, cls_list in classes.items() for c in cls_list]
    elif metrica is not None:
        itens = [(metrica, c) for c in classes]
    else:
        itens = [
            (str(c.get("tipo_distancia") or c.get("metrica", "")).strip(), c)
            for c in classes
        ]

    for m, c in itens:
        classe_id = str(c["classe"]).strip()
        candidatas = [
            r for r in linhas_ref
            if str(r.get("tipo_distancia") or r.get("metrica", "")).strip() == m
            and str(r.get("classe", "")).strip() == classe_id
        ]
        if len(candidatas) != 1:
            raise ValueError(
                f"Classe {classe_id} da métrica {m} não encontrada nas linhas de referência"
            )
        r_ref = candidatas[0]

        if int(c["n_pares"]) != int(r_ref["n_pares"]):
            raise ValueError(
                f"n_pares divergente para {m} classe {classe_id}: "
                f"calc={c['n_pares']} != ref={r_ref['n_pares']}"
            )

        if "h_medio" in c:
            d_calc = str(round(float(c["h_medio"]) / 1000.0, 3))
        elif "d_media_km" in c:
            d_calc = str(round(float(c["d_media_km"]), 3))
        else:
            raise ValueError(f"Distância média ausente para {m} classe {classe_id}")

        d_ref = str(r_ref["d_media_km"]).strip()
        if d_calc != d_ref:
            raise ValueError(
                f"d_media_km divergente para {m} classe {classe_id}: "
                f"calc={d_calc} != ref={d_ref}"
            )

        g_val = c.get("gamma") if c.get("gamma") is not None else c.get("gamma_obs")
        if g_val is None:
            raise ValueError(f"gamma ausente para {m} classe {classe_id}")
        g_calc = str(round(float(g_val), 6))
        g_ref = str(round(float(r_ref["gamma"]), 6))
        if g_calc != g_ref:
            raise ValueError(
                f"gamma divergente a 6 casas para {m} classe {classe_id}: "
                f"calc={g_calc} != ref={g_ref}"
            )


def parametros_protocolo(
    texto_fonte_preteste: str,
    linhas_resumo_r116: Sequence[dict[str, Any]],
    *,
    n_perm: int = N_PERM,
    semente: int = SEMENTE,
) -> dict[str, Any]:
    """Extrai e valida os parâmetros do protocolo de envelope por permutação (Decisão 4)."""
    params_fonte = extrair_parametros_fonte(texto_fonte_preteste)

    if n_perm != params_fonte["N_PERM"]:
        raise ValueError(
            f"n_perm importado ({n_perm}) != constante do fonte ({params_fonte['N_PERM']})"
        )
    if semente != params_fonte["SEMENTE"]:
        raise ValueError(
            f"semente importada ({semente}) != constante do fonte ({params_fonte['SEMENTE']})"
        )

    percentis = params_fonte.get("percentis")
    if not percentis or len(percentis) != 2:
        raise ValueError(f"percentis inválidos extraídos do fonte: {percentis}")

    q_inf = percentis[0] / 100.0
    q_sup = percentis[1] / 100.0
    metodo_quantil = str(params_fonte["metodo_quantil"]).strip()
    regra_rejeicao = str(params_fonte["regra_rejeicao"]).strip()

    if not linhas_resumo_r116:
        raise ValueError("linhas_resumo_r116 vazia")

    for i, r in enumerate(linhas_resumo_r116):
        if int(r["n_perm"]) != n_perm:
            raise ValueError(
                f"n_perm divergente na linha {i} do resumo: {r['n_perm']} != {n_perm}"
            )
        if int(r["semente"]) != semente:
            raise ValueError(
                f"semente divergente na linha {i} do resumo: {r['semente']} != {semente}"
            )
        if float(r["quantil_inferior"]) != q_inf:
            raise ValueError(
                f"quantil_inferior divergente na linha {i}: {r['quantil_inferior']} != {q_inf}"
            )
        if float(r["quantil_superior"]) != q_sup:
            raise ValueError(
                f"quantil_superior divergente na linha {i}: {r['quantil_superior']} != {q_sup}"
            )
        if str(r["metodo_quantil"]).strip() != metodo_quantil:
            raise ValueError(
                f"metodo_quantil divergente na linha {i}: {r['metodo_quantil']} != {metodo_quantil}"
            )
        if str(r["regra_rejeicao"]).strip() != regra_rejeicao:
            raise ValueError(
                f"regra_rejeicao divergente na linha {i}: {r['regra_rejeicao']} != {regra_rejeicao}"
            )

    limiares = {int(r["limiar_estrutura"]) for r in linhas_resumo_r116}
    if len(limiares) != 1:
        raise ValueError(f"limiar_estrutura divergente no resumo: {limiares}")
    limiar_estrutura = limiares.pop()

    classes_aval = {int(r["n_classes_avaliadas"]) for r in linhas_resumo_r116}
    if len(classes_aval) != 1:
        raise ValueError(f"n_classes_avaliadas divergente no resumo: {classes_aval}")
    n_classes_avaliadas = classes_aval.pop()

    return {
        "n_perm": n_perm,
        "semente": semente,
        "quantil_inferior": q_inf,
        "quantil_superior": q_sup,
        "percentis": percentis,
        "metodo_quantil": metodo_quantil,
        "regra_rejeicao": regra_rejeicao,
        "limiar_estrutura": limiar_estrutura,
        "n_classes_avaliadas": n_classes_avaliadas,
    }


def linhas_saida(
    classes_por_metrica: dict[str, Sequence[dict[str, Any]]],
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
) -> list[dict[str, str]]:
    """Gera as 20 linhas do CSV de saída ordenadas por (metrica, classe) (Decisões 5 e 6)."""
    linhas: list[dict[str, str]] = []
    for m in TIPOS_DISTANCIA:
        if m not in classes_por_metrica:
            raise ValueError(f"Métrica {m} não encontrada em classes_por_metrica")
        cls_list = classes_por_metrica[m]
        for c in cls_list:
            classe_id = str(c["classe"]).strip()
            p025 = c.get("env_p025")
            p975 = c.get("env_p975")
            if p025 is None or p975 is None:
                raise ValueError(f"Quantis do envelope ausentes para {m} classe {classe_id}")
            p025_f = float(p025)
            p975_f = float(p975)
            if math.isnan(p025_f) or math.isnan(p975_f):
                raise ValueError(f"Quantil NaN para {m} classe {classe_id}")

            g_val = c.get("gamma") if c.get("gamma") is not None else c.get("gamma_obs")
            if g_val is None:
                raise ValueError(f"gamma ausente para {m} classe {classe_id}")
            gamma_f = float(g_val)
            if math.isnan(gamma_f):
                raise ValueError(f"gamma NaN para {m} classe {classe_id}")

            # Guarda da Decisão 5: empate no arredondamento a 6 casas
            if round(gamma_f, 6) == round(p025_f, 6):
                raise ValueError(
                    f"Empate no arredondamento a 6 casas entre gamma ({gamma_f}) e "
                    f"env_p025 ({p025_f}) na métrica {m} classe {classe_id}"
                )

            # Guarda: env_p025 <= env_p975
            if not (p025_f <= p975_f):
                raise ValueError(
                    f"Violação de ordenação dos quantis: env_p025 ({p025_f}) > "
                    f"env_p975 ({p975_f}) na métrica {m} classe {classe_id}"
                )

            if "h_medio" in c:
                d_km_str = str(round(float(c["h_medio"]) / 1000.0, 3))
            elif "d_media_km" in c:
                d_km_str = str(round(float(c["d_media_km"]), 3))
            else:
                raise ValueError(f"Distância média ausente para {m} classe {classe_id}")

            abaixo = c.get("abaixo_envelope")
            if abaixo is None:
                abaixo_val = 1 if gamma_f < p025_f else 0
            else:
                abaixo_val = int(abaixo)

            linhas.append({
                "ano_base": ano_base,
                "recorte": recorte,
                "metrica": m,
                "classe": classe_id,
                "d_media_km": d_km_str,
                "n_pares": str(int(c["n_pares"])),
                "gamma_obs": str(round(gamma_f, 6)),
                "env_p025": str(round(p025_f, 6)),
                "env_p975": str(round(p975_f, 6)),
                "abaixo_envelope": str(abaixo_val),
            })

    if len(linhas) != 20:
        raise ValueError(f"Esperadas 20 linhas na saída do envelope, obtidas {len(linhas)}")
    return linhas


def linhas_resumo(
    linhas_envelope: Sequence[dict[str, Any]] | dict[str, Sequence[dict[str, Any]]],
    params: dict[str, Any],
    versao_numpy: str,
    n_postos: int = N_POSTOS_ESPERADO,
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
) -> list[dict[str, str]]:
    """Gera as 2 linhas do CSV de resumo (uma por métrica) (Decisão 7)."""
    if isinstance(linhas_envelope, dict):
        itens: list[dict[str, Any]] = [
            {"metrica": m, **c}
            for m, cls_list in linhas_envelope.items()
            for c in cls_list
        ]
    else:
        itens = list(linhas_envelope)

    n_pares_total = n_postos * (n_postos - 1) // 2
    n_classes_avaliadas = int(params["n_classes_avaliadas"])
    limiar_estrutura = int(params["limiar_estrutura"])

    resumo: list[dict[str, str]] = []
    for m in TIPOS_DISTANCIA:
        linhas_m = [
            r for r in itens
            if str(r.get("metrica") or r.get("tipo_distancia", "")).strip() == m
        ]
        linhas_m.sort(key=lambda r: int(r["classe"]))
        n_classes = len(linhas_m)
        n_pares_em_classes = sum(int(r["n_pares"]) for r in linhas_m)

        classes_abaixo = [
            str(r["classe"]) for r in linhas_m if int(r["abaixo_envelope"]) == 1
        ]
        n_classes_abaixo = len(classes_abaixo)
        classes_abaixo_str = ";".join(classes_abaixo)

        classes_abaixo_3prim = [
            str(r["classe"]) for r in linhas_m
            if int(r["classe"]) <= n_classes_avaliadas and int(r["abaixo_envelope"]) == 1
        ]
        n_classes_abaixo_3prim = len(classes_abaixo_3prim)
        classes_abaixo_3prim_str = ";".join(classes_abaixo_3prim)

        tem_estrutura = "1" if n_classes_abaixo_3prim >= limiar_estrutura else "0"

        resumo.append({
            "ano_base": ano_base,
            "recorte": recorte,
            "metrica": m,
            "conjunto_pares": "todos_os_pares_mesma_lista_nas_duas_metricas",
            "n_postos": str(n_postos),
            "n_pares_total": str(n_pares_total),
            "n_pares_em_classes": str(n_pares_em_classes),
            "n_classes": str(n_classes),
            "n_perm": str(params["n_perm"]),
            "semente": str(params["semente"]),
            "gerador": "numpy.random.default_rng",
            "versao_numpy": str(versao_numpy),
            "aplicacao_permutacao": "y_entre_postos_mesma_perm_todas_metricas_classes_fixas",
            "quantil_inferior": str(params["quantil_inferior"]),
            "quantil_superior": str(params["quantil_superior"]),
            "metodo_quantil": str(params["metodo_quantil"]),
            "regra_rejeicao": str(params["regra_rejeicao"]),
            "nivel_significancia": str(params["quantil_inferior"]),
            "n_classes_abaixo": str(n_classes_abaixo),
            "classes_abaixo": classes_abaixo_str,
            "n_classes_avaliadas": str(n_classes_avaliadas),
            "n_classes_abaixo_3prim": str(n_classes_abaixo_3prim),
            "classes_abaixo_3prim": classes_abaixo_3prim_str,
            "limiar_estrutura": str(limiar_estrutura),
            "tem_estrutura": tem_estrutura,
        })
    if len(resumo) != 2:
        raise ValueError(f"Esperadas 2 linhas no resumo, obtidas {len(resumo)}")
    return resumo


# ---------------------------------------------------------------------------
# I/O e Execução
# ---------------------------------------------------------------------------

def executar(
    caminho_benchmark: pathlib.Path | None = None,
    caminho_dist: pathlib.Path | None = None,
    caminho_semivario: pathlib.Path | None = None,
    caminho_resumo_preteste: pathlib.Path | None = None,
    caminho_fonte_preteste: pathlib.Path | None = None,
    saida_csv: pathlib.Path | None = None,
    saida_resumo_csv: pathlib.Path | None = None,
    n_esperado: int | None = None,
) -> dict[str, Any]:
    """Executa o envelope de permutação de 2024 e grava os CSVs e .prov.json."""
    import numpy as np

    res_dir = pnct_resultados_dir()
    if caminho_benchmark is None:
        caminho_benchmark = res_dir / "kriging_benchmark_justo.csv"
    if caminho_dist is None:
        caminho_dist = res_dir / "kriging_benchmark_justo_distancias.csv"
    if caminho_semivario is None:
        caminho_semivario = res_dir / "semivariograma_empirico_2024.csv"
    if caminho_resumo_preteste is None:
        caminho_resumo_preteste = RESULTADOS_DIR / "preteste_permutacao_resumo.csv"
    if caminho_fonte_preteste is None:
        caminho_fonte_preteste = FONTE_PRETESTE
    if saida_csv is None:
        saida_csv = res_dir / "envelope_permutacao_2024.csv"
    if saida_resumo_csv is None:
        saida_resumo_csv = res_dir / "envelope_permutacao_2024_resumo.csv"
    if n_esperado is None:
        n_esperado = n_postos_funil(ANO_BASE, "ramo_principal_ge240")

    # 1. Conferência dura do semivariograma publicado contra o seu prov.json
    sha_semivario_calc = calcular_sha256(caminho_semivario)
    prov_semi_path = caminho_semivario.with_suffix(".prov.json")
    if not prov_semi_path.exists():
        raise ValueError(f"Arquivo de proveniência ausente: {prov_semi_path}")
    prov_semi = json.loads(prov_semi_path.read_text(encoding="utf-8"))
    sha_semi_esperado = prov_semi.get("csv_sha256") or prov_semi.get("sha256")
    if sha_semivario_calc != sha_semi_esperado:
        raise ValueError(
            f"sha256 de {caminho_semivario.name} ({sha_semivario_calc}) diverge do seu prov.json ({sha_semi_esperado})"
        )

    # 2. Leitura dos postos e matrizes de distância
    with open(caminho_benchmark, encoding="utf-8") as f:
        postos = selecionar_postos(list(csv.DictReader(f)), n_esperado=n_esperado)
    if len(postos) != n_esperado:
        raise ValueError(f"Esperados {n_esperado} postos, obtidos {len(postos)}")

    ids = [p["id_posto"] for p in postos]
    with open(caminho_dist, encoding="utf-8") as f:
        de, dr = matrizes_distancia(ids, list(csv.DictReader(f)))

    # 3. Leitura e validação dos parâmetros do protocolo
    texto_fonte = caminho_fonte_preteste.read_text(encoding="utf-8")
    with open(caminho_resumo_preteste, encoding="utf-8") as f:
        linhas_resumo_pre = list(csv.DictReader(f))
    params = parametros_protocolo(texto_fonte, linhas_resumo_pre)

    # 4. Construção dos pares e cálculo de classes
    n = len(ids)
    i_idx, j_idx = np.triu_indices(n, k=1)
    L = [{"id_posto_a": ids[i], "id_posto_b": ids[j]} for i, j in zip(i_idx, j_idx)]
    n_esperado_pares = n * (n - 1) // 2
    if len(L) != n_esperado_pares:
        raise ValueError(f"Esperados {n_esperado_pares} pares, obtidos {len(L)}")

    pares = {"euclidiana": L, "rede": L}

    y_arr = np.array([p["y_log"] for p in postos], dtype=float)
    sq = (y_arr[i_idx] - y_arr[j_idx]) ** 2
    dists_euc = de[i_idx, j_idx]
    dists_rede = dr[i_idx, j_idx]

    cls_euc = classes_por_distancia(dists_euc, sq, N_CLASSES)
    cls_rede = classes_por_distancia(dists_rede, sq, N_CLASSES)
    classes_por_metrica = {"euclidiana": cls_euc, "rede": cls_rede}

    # Reconciliação contra semivariograma_empirico_2024.csv
    with open(caminho_semivario, encoding="utf-8") as f:
        linhas_ref_semi = list(csv.DictReader(f))
    reconciliar_classes(classes_por_metrica, linhas_ref_semi)

    # 5. Execução do envelope de permutação (Decisões 1 e 2)
    y_dict = {p["id_posto"]: p["y_log"] for p in postos}
    envelope_permutacao(
        y_dict,
        pares,
        classes_por_metrica,
        n_perm=params["n_perm"],
        semente=params["semente"],
    )

    # 6. Geração das linhas de saída
    linhas_env = linhas_saida(classes_por_metrica, ano_base=ANO_BASE, recorte=RECORTE)
    versao_np = np.__version__
    linhas_res = linhas_resumo(linhas_env, params, versao_numpy=versao_np, n_postos=n)

    # 7. Gravação do CSV de envelope
    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS_ENVELOPE, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_env)
    sha_env = calcular_sha256(saida_csv)

    # 8. Gravação do CSV de resumo
    saida_resumo_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_resumo_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS_RESUMO, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_res)
    sha_res = calcular_sha256(saida_resumo_csv)

    # 9. Proveniência (.prov.json)
    commit = obter_git_commit()
    entradas = {
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": calcular_sha256(caminho_benchmark),
            "commit": commit,
        },
        "kriging_benchmark_justo_distancias": {
            "caminho": caminho_relativo_ao_repo(caminho_dist),
            "sha256": calcular_sha256(caminho_dist),
            "commit": commit,
        },
        "semivariograma_empirico_2024": {
            "caminho": caminho_relativo_ao_repo(caminho_semivario),
            "sha256": sha_semivario_calc,
            "commit": commit,
        },
        "preteste_permutacao_resumo": {
            "caminho": caminho_relativo_ao_repo(caminho_resumo_preteste),
            "sha256": calcular_sha256(caminho_resumo_preteste),
            "commit": commit,
        },
        "network_kriging_preteste_fonte": {
            "caminho": caminho_relativo_ao_repo(caminho_fonte_preteste),
            "sha256": calcular_sha256(caminho_fonte_preteste),
            "commit": commit,
        },
    }

    constantes = {
        "ano_base": ANO_BASE,
        "recorte": RECORTE,
        "n_postos": n_esperado,
        "n_classes": N_CLASSES,
        "n_perm": params["n_perm"],
        "semente": params["semente"],
        "quantil_inferior": params["quantil_inferior"],
        "quantil_superior": params["quantil_superior"],
        "metodo_quantil": params["metodo_quantil"],
        "regra_rejeicao": params["regra_rejeicao"],
        "limiar_estrutura": params["limiar_estrutura"],
        "n_classes_avaliadas": params["n_classes_avaliadas"],
    }
    versoes = {"numpy": versao_np}

    prov_env_path = saida_csv.with_suffix(".prov.json")
    prov_env = prov_resultado(
        caminho_csv=saida_csv,
        sha256_csv=sha_env,
        n_linhas=len(linhas_env),
        entradas=entradas,
        constantes=constantes,
        versoes=versoes,
        commit=commit,
        gerado_em=_timestamp_reaproveitado(prov_env_path, sha_env),
        script=SCRIPT,
    )
    prov_env_path.write_text(
        json.dumps(prov_env, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    prov_res_path = saida_resumo_csv.with_suffix(".prov.json")
    prov_res = prov_resultado(
        caminho_csv=saida_resumo_csv,
        sha256_csv=sha_res,
        n_linhas=len(linhas_res),
        entradas=entradas,
        constantes=constantes,
        versoes=versoes,
        commit=commit,
        gerado_em=_timestamp_reaproveitado(prov_res_path, sha_res),
        script=SCRIPT,
    )
    prov_res_path.write_text(
        json.dumps(prov_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return {
        "linhas_envelope": linhas_env,
        "linhas_resumo": linhas_res,
        "params": params,
        "sha256_envelope": sha_env,
        "sha256_resumo": sha_res,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Envelope de permutação do semivariograma empírico de 2024 (R4-04)."
    )
    parser.add_argument("--benchmark", type=pathlib.Path, default=None)
    parser.add_argument("--distancias", type=pathlib.Path, default=None)
    parser.add_argument("--semivario", type=pathlib.Path, default=None)
    parser.add_argument("--saida-csv", type=pathlib.Path, default=None)
    parser.add_argument("--saida-resumo", type=pathlib.Path, default=None)
    parser.add_argument("--n-postos", type=int, default=None)
    args = parser.parse_args(argv)
    res = executar(
        caminho_benchmark=args.benchmark,
        caminho_dist=args.distancias,
        caminho_semivario=args.semivario,
        saida_csv=args.saida_csv,
        saida_resumo_csv=args.saida_resumo,
        n_esperado=args.n_postos,
    )
    print(
        f"Envelope 2024 gerado com sucesso: {len(res['linhas_envelope'])} classes, "
        f"{len(res['linhas_resumo'])} resumos"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
