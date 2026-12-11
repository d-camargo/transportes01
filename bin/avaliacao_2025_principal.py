#!/usr/bin/env python3
"""Avaliação de 2025 no recorte principal (n = 62) contra o baseline não espacial.

Calcula e audita, a partir das predições gravadas em kriging_benchmark_justo.csv:
1. Baseline não espacial de média global (LOOCV e Bloco Corredor, media_lognormal e mediana);
2. Contrastes de rede_exp e euclid_c2 contra baseline (ΔGEH, ΔRMSE, ΔMAE, ΔMAPE);
3. Cobertura empírica dos intervalos de predição a 90% e 95% (Binomial exato e McNemar);
4. Contraste direto rede_exp vs euclid_c2 no LOOCV (ΔRMSE e ΔMAE);
5. Conferência de reprodução dos números publicados em kriging_benchmark_justo_metricas.csv.

Decisões 1 a 7 e 10 de PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
import pathlib
import statistics
import sys
from typing import Any, Sequence

# Raiz do repositório
ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Imports da base existente (stdlib-only no topo)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    conjunto_pareado,
    ler_postos,
    metricas_pontuais,
    obter_git_commit,
    predizer_baseline,
)
from bin.baseline_nao_espacial import calcular_mape
from bin.pnct_caminhos import (
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)
from bin.bootstrap_loocv_2024_rmse_mae import (
    buscar_linha_origem,
    gravar_atomico,
    verificar_versao_numpy,
)
from bin.cobertura_criterio_b import (
    COLUNAS_CSV,
    binomial_exato_bilateral,
    localizar_linha,
    mcnemar_exato,
)
from bin.fig_calibracao_2024 import (
    checar_ambiguidade_z,
    quantil_normal,
)
from bin.kriging_benchmark_justo import (
    R_BOOT,
    SEMENTE,
    leitura,
)
from bin.network_kriging_benchmark_2025 import delta_pareado_bootstrap

# Caminhos padrão
RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados"
CSV_BENCHMARK = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
CSV_METRICAS = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.csv"

SAIDA_BASELINE = RESULTADOS_DIR / "avaliacao_2025_principal_baseline.csv"
SAIDA_CONTRASTES = RESULTADOS_DIR / "avaliacao_2025_principal_contrastes.csv"
SAIDA_COBERTURA = RESULTADOS_DIR / "avaliacao_2025_principal_cobertura.csv"
SAIDA_CONFERENCIA = RESULTADOS_DIR / "avaliacao_2025_principal_conferencia.csv"

SCRIPT_RELATIVO = "bin/avaliacao_2025_principal.py"

# Parâmetros padrão do recorte 2025_nt principal
ANO_BASE = "2025_nt"
RECORTE = "principal_ge240"
TIPO = "continua"
N_ESPERADO = 62
ESQUEMAS = ("loocv", "bloco_corredor")
RETRANSFORMACOES = ("media_lognormal", "mediana")
MODELOS_INTERPOLADORES = ("rede_exp", "euclid_c2")
SEMENTE_PRINCIPAL = 20261019
SEMENTE_ORIGEM = 20261021

QUANTIL_INF_BOOT = 2.5
QUANTIL_SUP_BOOT = 97.5
NIVEL_CONFIANCA_BOOT = 0.95
TIPO_IC_BOOT = "percentilico"
UNIDADE_REAMOSTRAGEM = "posto"

# Colunas dos 4 CSVs de saída (Decisões 3 a 6)
COLUNAS_BASELINE: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "n",
    "media_vmda_medido",
    "geh_medio",
    "rmse",
    "mae",
    "me",
    "mape",
    "pct_faixa_a",
]

COLUNAS_CONTRASTES: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "comparador",
    "metrica",
    "valor_modelo",
    "valor_comparador",
    "estimativa",
    "ic_inf",
    "ic_sup",
    "leitura",
    "n",
    "unidade_reamostragem",
    "tipo_ic",
    "quantil_inf",
    "quantil_sup",
    "r_boot",
    "semente",
    "papel",
]

COLUNAS_COBERTURA: list[str] = COLUNAS_CSV + ["media_z", "var_z"]

COLUNAS_CONFERENCIA: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "modelo",
    "comparador",
    "semente",
    "delta_geh",
    "ic_inf",
    "ic_sup",
    "leitura",
    "delta_geh_publicado",
    "ic_inf_publicado",
    "ic_sup_publicado",
    "leitura_publicada",
    "bate_ponto",
    "bate_ic",
    "bate_leitura",
    "lastro",
    "papel",
]


# ---------------------------------------------------------------------------
# Funções estatísticas puras
# ---------------------------------------------------------------------------

def delta_mape_bootstrap(
    medidos: Sequence[float],
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    r_boot: int = R_BOOT,
    semente: int = SEMENTE_PRINCIPAL,
) -> tuple[float, float, float]:
    """Calcula a diferença pareada de MAPE (modelo_a - modelo_b) e IC 95% via bootstrap.

    Usa exatamente o mesmo sorteio de delta_pareado_bootstrap:
    np.random.default_rng(semente).integers(0, n, size=(r_boot, n))
    e np.percentile(..., [2.5, 97.5]).
    Ponto: calcular_mape(pred_a, medidos) - calcular_mape(pred_b, medidos).
    Guarda dura: medidos > 0.
    """
    import numpy as np

    med = np.asarray(medidos, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)

    if len(med) != len(a) or len(med) != len(b):
        raise ValueError(
            f"Tamanhos incompatíveis de vetores: med={len(med)}, a={len(a)}, b={len(b)}"
        )
    if len(med) == 0:
        raise ValueError("Conjunto vazio para delta_mape_bootstrap")
    if np.any(med <= 0):
        raise ValueError("Guarda violada: vmda_medido <= 0 detectado em delta_mape_bootstrap")

    n = len(med)
    ape_a = 100.0 * np.abs(a - med) / med
    ape_b = 100.0 * np.abs(b - med) / med
    diff_ape = ape_a - ape_b

    ponto = float(calcular_mape(a, med) - calcular_mape(b, med))

    rng = np.random.default_rng(semente)
    idx = rng.integers(0, n, size=(r_boot, n))
    boot_diff = np.mean(diff_ape[idx], axis=1)

    ic_inf = float(np.percentile(boot_diff, QUANTIL_INF_BOOT))
    ic_sup = float(np.percentile(boot_diff, QUANTIL_SUP_BOOT))

    return ponto, ic_inf, ic_sup


# ---------------------------------------------------------------------------
# Geração das linhas dos 4 artefatos
# ---------------------------------------------------------------------------

def gerar_linhas_baseline(
    postos_por_esquema: dict[str, list[dict[str, Any]]],
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
) -> list[dict[str, str]]:
    """Gera as 12 linhas do baseline não espacial e modelos (Decisão 3)."""
    linhas: list[dict[str, str]] = []

    for esquema in ESQUEMAS:
        postos = postos_por_esquema[esquema]
        preds_base = predizer_baseline(postos, esquema)
        medidos = [float(p["vmda_medido"]) for p in postos]
        media_med = sum(medidos) / len(medidos)
        n_str = str(len(postos))

        for ret in RETRANSFORMACOES:
            for modelo in ("media_global", "rede_exp", "euclid_c2"):
                if modelo == "media_global":
                    preds = [preds_base[str(p["id_posto"])][ret] for p in postos]
                else:
                    col = f"vmda_{modelo}" if ret == "media_lognormal" else f"vmda_{modelo}_mediana"
                    preds = [float(p[col]) for p in postos]

                m = metricas_pontuais(preds, medidos)
                mape = calcular_mape(preds, medidos)

                linhas.append({
                    "ano_base": ano_base,
                    "recorte": recorte,
                    "esquema": esquema,
                    "retransformacao": ret,
                    "modelo": modelo,
                    "n": n_str,
                    "media_vmda_medido": f"{media_med:.2f}",
                    "geh_medio": f"{m['geh_medio']:.4f}",
                    "rmse": f"{m['rmse']:.2f}",
                    "mae": f"{m['mae']:.2f}",
                    "me": f"{m['me']:.2f}",
                    "mape": f"{mape:.2f}",
                    "pct_faixa_a": f"{m['pct_faixa_a']:.1f}",
                })

    if len(linhas) != 12:
        raise ValueError(f"Esperadas 12 linhas de baseline, geradas {len(linhas)}")

    return linhas


def reconciliar_baseline(
    linhas_baseline: Sequence[dict[str, str]],
    linhas_metricas: Sequence[dict[str, str]],
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
) -> None:
    """Valida que em media_lognormal os interpoladores batem string a string com _metricas (Decisão 3)."""
    for esquema in ESQUEMAS:
        for modelo in MODELOS_INTERPOLADORES:
            chave = {
                "ano_base": ano_base,
                "recorte": recorte,
                "esquema": esquema,
                "bloco_oficial": "todos",
                "modelo": modelo,
                "comparador": "",
            }
            row_pub = buscar_linha_origem(linhas_metricas, chave, "kriging_benchmark_justo_metricas.csv")

            row_calc = next(
                r for r in linhas_baseline
                if r["esquema"] == esquema
                and r["retransformacao"] == "media_lognormal"
                and r["modelo"] == modelo
            )

            for col in ("rmse", "mae", "me", "pct_faixa_a"):
                val_calc = row_calc[col]
                val_pub = row_pub[col]
                if val_calc != val_pub:
                    raise ValueError(
                        f"Guarda dura Decisão 3 violada para {esquema} {modelo} em {col}: "
                        f"calculado={val_calc} != publicado={val_pub}"
                    )


def gerar_linhas_contrastes(
    postos_por_esquema: dict[str, list[dict[str, Any]]],
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
    r_boot: int = R_BOOT,
    sementes_papeis: Sequence[tuple[int, str]] = (
        (SEMENTE_PRINCIPAL, "principal"),
        (SEMENTE_ORIGEM, "sensibilidade_semente"),
    ),
) -> list[dict[str, str]]:
    """Gera as 68 linhas de contrastes pareados com bootstrap (Decisão 4)."""
    linhas: list[dict[str, str]] = []

    for semente, papel in sementes_papeis:
        # Item 2: modelos vs media_global (32 linhas por semente)
        for esquema in ESQUEMAS:
            postos = postos_por_esquema[esquema]
            medidos = [float(p["vmda_medido"]) for p in postos]
            n = len(postos)
            n_str = str(n)
            preds_base = predizer_baseline(postos, esquema)

            for ret in RETRANSFORMACOES:
                pb = [preds_base[str(p["id_posto"])][ret] for p in postos]
                m_base = metricas_pontuais(pb, medidos)
                mape_base = calcular_mape(pb, medidos)

                for modelo in MODELOS_INTERPOLADORES:
                    col = f"vmda_{modelo}" if ret == "media_lognormal" else f"vmda_{modelo}_mediana"
                    pm = [float(p[col]) for p in postos]
                    m_mod = metricas_pontuais(pm, medidos)
                    mape_mod = calcular_mape(pm, medidos)

                    res_boot = delta_pareado_bootstrap(medidos, pm, pb, r_boot=r_boot, semente=semente)
                    est_mape, ic_inf_mape, ic_sup_mape = delta_mape_bootstrap(
                        medidos, pm, pb, r_boot=r_boot, semente=semente
                    )

                    metricas_info = [
                        (
                            "delta_geh",
                            f"{m_mod['geh_medio']:.4f}",
                            f"{m_base['geh_medio']:.4f}",
                            f"{res_boot.delta_geh:.4f}",
                            f"{res_boot.ic_inf_geh:.4f}",
                            f"{res_boot.ic_sup_geh:.4f}",
                            leitura(n, res_boot.ic_inf_geh, res_boot.ic_sup_geh, "todos"),
                        ),
                        (
                            "delta_rmse",
                            f"{m_mod['rmse']:.2f}",
                            f"{m_base['rmse']:.2f}",
                            f"{res_boot.delta_rmse:.2f}",
                            f"{res_boot.ic_delta_rmse[0]:.2f}",
                            f"{res_boot.ic_delta_rmse[1]:.2f}",
                            leitura(n, res_boot.ic_delta_rmse[0], res_boot.ic_delta_rmse[1], "todos"),
                        ),
                        (
                            "delta_mae",
                            f"{m_mod['mae']:.2f}",
                            f"{m_base['mae']:.2f}",
                            f"{res_boot.delta_mae:.2f}",
                            f"{res_boot.ic_delta_mae[0]:.2f}",
                            f"{res_boot.ic_delta_mae[1]:.2f}",
                            leitura(n, res_boot.ic_delta_mae[0], res_boot.ic_delta_mae[1], "todos"),
                        ),
                        (
                            "delta_mape",
                            f"{mape_mod:.2f}",
                            f"{mape_base:.2f}",
                            f"{est_mape:.2f}",
                            f"{ic_inf_mape:.2f}",
                            f"{ic_sup_mape:.2f}",
                            leitura(n, ic_inf_mape, ic_sup_mape, "todos"),
                        ),
                    ]

                    for metrica, v_mod, v_comp, est, ic_inf, ic_sup, leit in metricas_info:
                        linhas.append({
                            "ano_base": ano_base,
                            "recorte": recorte,
                            "esquema": esquema,
                            "retransformacao": ret,
                            "modelo": modelo,
                            "comparador": "media_global",
                            "metrica": metrica,
                            "valor_modelo": v_mod,
                            "valor_comparador": v_comp,
                            "estimativa": est,
                            "ic_inf": ic_inf,
                            "ic_sup": ic_sup,
                            "leitura": leit,
                            "n": n_str,
                            "unidade_reamostragem": UNIDADE_REAMOSTRAGEM,
                            "tipo_ic": TIPO_IC_BOOT,
                            "quantil_inf": f"{QUANTIL_INF_BOOT:g}",
                            "quantil_sup": f"{QUANTIL_SUP_BOOT:g}",
                            "r_boot": str(r_boot),
                            "semente": str(semente),
                            "papel": papel,
                        })

        # Item 4: rede_exp vs euclid_c2 no LOOCV, media_lognormal (2 linhas por semente)
        postos_loocv = postos_por_esquema["loocv"]
        medidos_loocv = [float(p["vmda_medido"]) for p in postos_loocv]
        n_loocv = len(postos_loocv)
        n_loocv_str = str(n_loocv)

        p_re = [float(p["vmda_rede_exp"]) for p in postos_loocv]
        p_c2 = [float(p["vmda_euclid_c2"]) for p in postos_loocv]
        m_re = metricas_pontuais(p_re, medidos_loocv)
        m_c2 = metricas_pontuais(p_c2, medidos_loocv)

        res_it4 = delta_pareado_bootstrap(medidos_loocv, p_re, p_c2, r_boot=r_boot, semente=semente)

        it4_metricas = [
            (
                "delta_rmse",
                f"{m_re['rmse']:.2f}",
                f"{m_c2['rmse']:.2f}",
                f"{res_it4.delta_rmse:.2f}",
                f"{res_it4.ic_delta_rmse[0]:.2f}",
                f"{res_it4.ic_delta_rmse[1]:.2f}",
                leitura(n_loocv, res_it4.ic_delta_rmse[0], res_it4.ic_delta_rmse[1], "todos"),
            ),
            (
                "delta_mae",
                f"{m_re['mae']:.2f}",
                f"{m_c2['mae']:.2f}",
                f"{res_it4.delta_mae:.2f}",
                f"{res_it4.ic_delta_mae[0]:.2f}",
                f"{res_it4.ic_delta_mae[1]:.2f}",
                leitura(n_loocv, res_it4.ic_delta_mae[0], res_it4.ic_delta_mae[1], "todos"),
            ),
        ]

        for metrica, v_mod, v_comp, est, ic_inf, ic_sup, leit in it4_metricas:
            linhas.append({
                "ano_base": ano_base,
                "recorte": recorte,
                "esquema": "loocv",
                "retransformacao": "media_lognormal",
                "modelo": "rede_exp",
                "comparador": "euclid_c2",
                "metrica": metrica,
                "valor_modelo": v_mod,
                "valor_comparador": v_comp,
                "estimativa": est,
                "ic_inf": ic_inf,
                "ic_sup": ic_sup,
                "leitura": leit,
                "n": n_loocv_str,
                "unidade_reamostragem": UNIDADE_REAMOSTRAGEM,
                "tipo_ic": TIPO_IC_BOOT,
                "quantil_inf": f"{QUANTIL_INF_BOOT:g}",
                "quantil_sup": f"{QUANTIL_SUP_BOOT:g}",
                "r_boot": str(r_boot),
                "semente": str(semente),
                "papel": papel,
            })

    if len(linhas) != 68:
        raise ValueError(f"Esperadas 68 linhas de contrastes, geradas {len(linhas)}")

    return linhas


def gerar_linhas_cobertura(
    postos_por_esquema: dict[str, list[dict[str, Any]]],
    caminho_metricas: pathlib.Path,
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
    alpha: float = 0.05,
) -> list[dict[str, str]]:
    """Gera as 12 linhas de cobertura empírica e testes de hipótese (Decisão 5)."""
    linhas: list[dict[str, str]] = []
    caminho_metricas_repo = caminho_relativo_ao_repo(caminho_metricas)

    for esquema in ESQUEMAS:
        postos = postos_por_esquema[esquema]
        n = len(postos)
        n_str = str(n)

        # Contagem de postos fora do referencial de ajuste
        n_fora = sum(
            1 for p in postos
            if str(p.get("classifica_link", "")).strip() != "Referencial"
        )
        n_fora_str = str(n_fora)

        # Checagem de ambiguidade e extração de z
        zs_map: dict[str, list[float]] = {}
        for mod in MODELOS_INTERPOLADORES:
            zs = [float(p[f"z_{mod}"]) for p in postos]
            checar_ambiguidade_z(zs, [90, 95])
            zs_map[mod] = zs

        # 1. Quatro testes binomiais exatos: níveis (90, 95) x modelos (rede_exp, euclid_c2)
        for nivel in (90, 95):
            p_nominal = nivel / 100.0
            q = quantil_normal(nivel)
            q_str = f"{q:.4f}"
            n_esp = (n * nivel) / 100.0
            n_esp_str = f"{n_esp:.1f}"
            dp = math.sqrt(n * p_nominal * (1.0 - p_nominal))
            dp_str = f"{dp:.4f}"

            for modelo in MODELOS_INTERPOLADORES:
                zs = zs_map[modelo]
                mz = statistics.fmean(zs)
                vz = statistics.variance(zs)
                mz_str = f"{mz:.4f}"
                vz_str = f"{vz:.4f}"

                n_cob = sum(1 for z in zs if abs(z) <= q)
                n_cob_str = str(n_cob)
                desv_dp = (n_cob - n_esp) / dp
                desv_dp_str = f"{desv_dp:.4f}"
                cob_emp = n_cob / n
                cob_emp_str = f"{cob_emp:.4f}"

                if n_cob < n_esp:
                    sentido = "subcobertura"
                elif n_cob > n_esp:
                    sentido = "sobrecobertura"
                else:
                    sentido = "exata"

                pval = binomial_exato_bilateral(n_cob, n, p_nominal)
                pval_str = f"{pval:.4f}"

                # Localização da linha de métricas para lastro e conferência
                idx_met, row_met = localizar_linha(
                    caminho_metricas,
                    {
                        "ano_base": ano_base,
                        "recorte": recorte,
                        "esquema": esquema,
                        "bloco_oficial": "todos",
                        "modelo": modelo,
                        "comparador": "",
                    },
                )

                # Guardas duras da Decisão 5 contra _metricas
                if mz_str != row_met["media_z"]:
                    raise ValueError(
                        f"Guarda Decisão 5 violada para media_z ({esquema} {modelo}): "
                        f"calculado={mz_str} != publicado={row_met['media_z']}"
                    )
                if vz_str != row_met["var_z"]:
                    raise ValueError(
                        f"Guarda Decisão 5 violada para var_z ({esquema} {modelo}): "
                        f"calculado={vz_str} != publicado={row_met['var_z']}"
                    )
                if nivel == 95:
                    cob95_str = f"{100.0 * cob_emp:.1f}"
                    if cob95_str != row_met["cobertura_95"]:
                        raise ValueError(
                            f"Guarda Decisão 5 violada para cobertura_95 ({esquema} {modelo}): "
                            f"calculado={cob95_str} != publicado={row_met['cobertura_95']}"
                        )

                lastro = f"{caminho_metricas_repo}:{idx_met}"

                linhas.append({
                    "ano_base": ano_base,
                    "recorte": recorte,
                    "esquema": esquema,
                    "teste": "binomial_exato",
                    "modelo": modelo,
                    "nivel_nominal": str(nivel),
                    "quantil": q_str,
                    "n": n_str,
                    "n_cobertos": n_cob_str,
                    "n_cobertos_comparador": "",
                    "n_esperados": n_esp_str,
                    "cobertura_empirica": cob_emp_str,
                    "desvio_padrao_binomial": dp_str,
                    "desvio_em_dp": desv_dp_str,
                    "sentido": sentido,
                    "n_ambos": "",
                    "n_nenhum": "",
                    "b": "",
                    "c": "",
                    "p_valor": pval_str,
                    "leitura": "",
                    "alpha": "",
                    "n_fora_referencial_ajuste": n_fora_str,
                    "nota": "safra_2025_nt_janela_jul2024_jun2025",
                    "lastro_contagem": lastro,
                    "lastro_contagem_aux": "",
                    "media_z": mz_str,
                    "var_z": vz_str,
                })

        # 2. Dois testes de McNemar: níveis 90 e 95 comparando rede_exp vs euclid_c2
        for nivel in (90, 95):
            q = quantil_normal(nivel)
            ind_re = [1 if abs(z) <= q else 0 for z in zs_map["rede_exp"]]
            ind_c2 = [1 if abs(z) <= q else 0 for z in zs_map["euclid_c2"]]

            n_re = sum(ind_re)
            n_c2 = sum(ind_c2)
            ambos = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 1 and ic == 1)
            nenhum = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 0 and ic == 0)
            b = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 1 and ic == 0)
            c = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 0 and ic == 1)

            # Guardas marginais e de integridade do McNemar (Decisão 5)
            if b - c != n_re - n_c2:
                raise ValueError(
                    f"Guarda McNemar violada em {esquema} {nivel}%: b - c ({b - c}) != n_re - n_c2 ({n_re - n_c2})"
                )
            if ambos + nenhum + b + c != n:
                raise ValueError(
                    f"Guarda McNemar violada em {esquema} {nivel}%: soma das partições ({ambos + nenhum + b + c}) != n ({n})"
                )

            pval_mcn = mcnemar_exato(b, c)
            leit_mcn = "diferenca_demonstrada" if pval_mcn < alpha else "diferenca_nao_demonstrada"

            linhas.append({
                "ano_base": ano_base,
                "recorte": recorte,
                "esquema": esquema,
                "teste": "mcnemar_exato",
                "modelo": "rede_exp_vs_euclid_c2",
                "nivel_nominal": str(nivel),
                "quantil": "",
                "n": n_str,
                "n_cobertos": str(n_re),
                "n_cobertos_comparador": str(n_c2),
                "n_esperados": "",
                "cobertura_empirica": "",
                "desvio_padrao_binomial": "",
                "desvio_em_dp": "",
                "sentido": "",
                "n_ambos": str(ambos),
                "n_nenhum": str(nenhum),
                "b": str(b),
                "c": str(c),
                "p_valor": f"{pval_mcn:.4f}",
                "leitura": leit_mcn,
                "alpha": f"{alpha:.2f}",
                "n_fora_referencial_ajuste": n_fora_str,
                "nota": "safra_2025_nt_janela_jul2024_jun2025",
                "lastro_contagem": "",
                "lastro_contagem_aux": "",
                "media_z": "",
                "var_z": "",
            })

    if len(linhas) != 12:
        raise ValueError(f"Esperadas 12 linhas de cobertura, geradas {len(linhas)}")

    return linhas


def gerar_linhas_conferencia(
    postos_por_esquema: dict[str, list[dict[str, Any]]],
    caminho_metricas: pathlib.Path,
    r_boot: int = R_BOOT,
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
    sementes_conferencia: Sequence[tuple[int, str]] = (
        (SEMENTE_ORIGEM, "reproducao_semente_origem"),
        (SEMENTE_PRINCIPAL, "leitura_semente_pedida"),
    ),
) -> list[dict[str, str]]:
    """Gera as 8 linhas de conferência do ΔGEH publicado (Decisão 6)."""
    linhas: list[dict[str, str]] = []
    caminho_metricas_repo = caminho_relativo_ao_repo(caminho_metricas)

    for semente, papel in sementes_conferencia:
        for esquema in ESQUEMAS:
            postos = postos_por_esquema[esquema]
            n = len(postos)
            geh_re = [float(p["geh_rede_exp"]) for p in postos]

            for comparador in ("euclid_c2", "euclid_exp"):
                geh_comp = [float(p[f"geh_{comparador}"]) for p in postos]

                idx_linha, row_pub = localizar_linha(
                    caminho_metricas,
                    {
                        "ano_base": ano_base,
                        "recorte": recorte,
                        "esquema": esquema,
                        "bloco_oficial": "todos",
                        "modelo": "rede_exp",
                        "comparador": comparador,
                    },
                )

                # Bootstrap sobre colunas geh_* (2 argumentos) em sorted(id_posto)
                res = delta_pareado_bootstrap(geh_re, geh_comp, r_boot=r_boot, semente=semente)
                leit = leitura(n, res.ic_inf_geh, res.ic_sup_geh, "todos")

                pt_calc = f"{res.delta_geh:.4f}"
                inf_calc = f"{res.ic_inf_geh:.4f}"
                sup_calc = f"{res.ic_sup_geh:.4f}"

                pt_pub = f"{float(row_pub['delta_geh']):.4f}"
                inf_pub = f"{float(row_pub['ic_inf']):.4f}"
                sup_pub = f"{float(row_pub['ic_sup']):.4f}"
                leit_pub = str(row_pub["leitura"]).strip()

                bate_pt = "sim" if pt_calc == pt_pub else "nao"
                bate_ic = "sim" if (inf_calc == inf_pub and sup_calc == sup_pub) else "nao"
                bate_leit = "sim" if leit == leit_pub else "nao"

                lastro = f"{caminho_metricas_repo}:{idx_linha}"

                linhas.append({
                    "ano_base": ano_base,
                    "recorte": recorte,
                    "esquema": esquema,
                    "modelo": "rede_exp",
                    "comparador": comparador,
                    "semente": str(semente),
                    "delta_geh": pt_calc,
                    "ic_inf": inf_calc,
                    "ic_sup": sup_calc,
                    "leitura": leit,
                    "delta_geh_publicado": pt_pub,
                    "ic_inf_publicado": inf_pub,
                    "ic_sup_publicado": sup_pub,
                    "leitura_publicada": leit_pub,
                    "bate_ponto": bate_pt,
                    "bate_ic": bate_ic,
                    "bate_leitura": bate_leit,
                    "lastro": lastro,
                    "papel": papel,
                })

    if len(linhas) != 8:
        raise ValueError(f"Esperadas 8 linhas de conferência, geradas {len(linhas)}")

    # Guardas duras da Decisão 6 (RuntimeError)
    for r in linhas:
        if r["semente"] == str(SEMENTE_ORIGEM):
            if r["bate_ponto"] != "sim" or r["bate_ic"] != "sim" or r["bate_leitura"] != "sim":
                raise RuntimeError(
                    f"Guarda dura Decisão 6 violada: semente de origem {SEMENTE_ORIGEM} não reproduziu perfeitamente: {r}"
                )
        elif r["semente"] == str(SEMENTE_PRINCIPAL):
            if r["bate_ponto"] != "sim":
                raise RuntimeError(
                    f"Guarda dura Decisão 6 violada: ponto na semente pedida {SEMENTE_PRINCIPAL} divergiu: {r}"
                )

    return linhas


# ---------------------------------------------------------------------------
# Gravação com proveniência e integridade
# ---------------------------------------------------------------------------

def salvar_csv_e_prov(
    caminho_csv: pathlib.Path,
    colunas: list[str],
    linhas: list[dict[str, str]],
    entradas: dict[str, dict[str, str]],
    constantes: dict[str, Any],
    versoes: dict[str, str],
    commit: str,
) -> None:
    """Grava o CSV e seu respectivo .prov.json de forma atômica (Decisão 7)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=colunas, lineterminator="\n")
    writer.writeheader()
    writer.writerows(linhas)
    conteudo_csv = buf.getvalue()

    sha_csv = hashlib.sha256(conteudo_csv.encode("utf-8")).hexdigest()
    caminho_prov = caminho_csv.with_suffix(".prov.json")
    gerado_em = _timestamp_reaproveitado(caminho_prov, sha_csv)

    prov_dict = {
        "script": SCRIPT_RELATIVO,
        "gerado_em": gerado_em,
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": versoes,
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas),
    }

    gravar_atomico(caminho_csv, conteudo_csv)
    gravar_atomico(caminho_prov, json.dumps(prov_dict, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Orquestrador e CLI
# ---------------------------------------------------------------------------

def executar(
    caminho_benchmark: pathlib.Path | None = None,
    caminho_metricas: pathlib.Path | None = None,
    saida_baseline: pathlib.Path | None = None,
    saida_contrastes: pathlib.Path | None = None,
    saida_cobertura: pathlib.Path | None = None,
    saida_conferencia: pathlib.Path | None = None,
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
    n_esperado: int | None = None,
    r_boot: int = R_BOOT,
) -> int:
    """Executa a rotina completa de avaliação e geração dos 4 entregáveis."""
    import numpy as np

    res_dir = pnct_resultados_dir()
    if caminho_benchmark is None:
        caminho_benchmark = res_dir / "kriging_benchmark_justo.csv"
    if caminho_metricas is None:
        caminho_metricas = res_dir / "kriging_benchmark_justo_metricas.csv"
    if saida_baseline is None:
        saida_baseline = res_dir / "avaliacao_2025_principal_baseline.csv"
    if saida_contrastes is None:
        saida_contrastes = res_dir / "avaliacao_2025_principal_contrastes.csv"
    if saida_cobertura is None:
        saida_cobertura = res_dir / "avaliacao_2025_principal_cobertura.csv"
    if saida_conferencia is None:
        saida_conferencia = res_dir / "avaliacao_2025_principal_conferencia.csv"
    if n_esperado is None:
        n_esperado = n_postos_funil(ano_base, "ramo_principal_ge240")

    # 1. Conferência de integridade das entradas (Decisão 1)
    sha_bench = conferir_sha256_prov(caminho_benchmark)
    sha_met = conferir_sha256_prov(caminho_metricas)

    # 2. Guarda dura de versão do NumPy contra o prov de métricas (Decisão 1)
    prov_metricas_path = caminho_metricas.with_suffix(".prov.json")
    if not prov_metricas_path.exists():
        raise FileNotFoundError(f"Arquivo prov de métricas não encontrado: {prov_metricas_path}")
    prov_metricas_data = json.loads(prov_metricas_path.read_text(encoding="utf-8"))

    verificar_versao_numpy(prov_metricas_data, np.__version__)

    # Conferência das constantes de semente e r_boot de origem (Decisão 6)
    const_orig = prov_metricas_data.get("constantes", {})
    if const_orig.get("semente") != SEMENTE:
        raise ValueError(
            f"Constante semente divergente em {prov_metricas_path}: {const_orig.get('semente')} != {SEMENTE}"
        )
    if const_orig.get("r_boot") != R_BOOT:
        raise ValueError(
            f"Constante r_boot divergente em {prov_metricas_path}: {const_orig.get('r_boot')} != {R_BOOT}"
        )

    # 3. Leitura e pareamento dos postos em sorted(id_posto) (Decisão 2)
    with open(caminho_benchmark, encoding="utf-8") as f:
        linhas_bench_brutas = list(csv.DictReader(f))

    with open(caminho_metricas, encoding="utf-8") as f:
        linhas_metricas = list(csv.DictReader(f))

    postos_filtrados = ler_postos(
        linhas_bench_brutas,
        recorte=recorte,
        ano_base=ano_base,
        tipo=TIPO,
        n_esperado=n_esperado,
    )

    postos_por_esquema: dict[str, list[dict[str, Any]]] = {}
    for esq in ESQUEMAS:
        pts = [p for p in postos_filtrados if p["esquema"] == esq]
        pts_par = conjunto_pareado(pts, n_esperado=n_esperado)
        # Guarda: vmda_medido > 0 e z preenchido
        for p in pts_par:
            med = float(p["vmda_medido"])
            if med <= 0:
                raise ValueError(f"Posto {p['id_posto']} com vmda_medido <= 0: {med}")
            for mod in MODELOS_INTERPOLADORES:
                z_raw = p.get(f"z_{mod}")
                if z_raw is None or str(z_raw).strip() == "":
                    raise ValueError(f"Posto {p['id_posto']} com z_{mod} vazio")
        postos_por_esquema[esq] = pts_par

    # 4. Cálculo dos 4 blocos de resultados
    linhas_baseline = gerar_linhas_baseline(
        postos_por_esquema, ano_base=ano_base, recorte=recorte
    )
    reconciliar_baseline(
        linhas_baseline, linhas_metricas, ano_base=ano_base, recorte=recorte
    )

    linhas_contrastes = gerar_linhas_contrastes(
        postos_por_esquema,
        ano_base=ano_base,
        recorte=recorte,
        r_boot=r_boot,
    )

    linhas_cobertura = gerar_linhas_cobertura(
        postos_por_esquema,
        caminho_metricas,
        ano_base=ano_base,
        recorte=recorte,
    )

    linhas_conferencia = gerar_linhas_conferencia(
        postos_por_esquema,
        caminho_metricas,
        r_boot=r_boot,
        ano_base=ano_base,
        recorte=recorte,
    )

    # 5. Montagem da proveniência compartilhada e gravação atômica (Decisão 7)
    commit = obter_git_commit(ROOT)
    entradas = {
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": sha_bench,
        },
        "kriging_benchmark_justo_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_metricas),
            "sha256": sha_met,
        },
    }
    constantes = {
        "ordem_ids": "sorted(id_posto)",
        "semente_principal": SEMENTE_PRINCIPAL,
        "papel_semente_principal": "principal",
        "semente_origem": SEMENTE_ORIGEM,
        "papel_semente_origem": "sensibilidade_semente",
        "r_boot": r_boot,
        "quantil_inf": QUANTIL_INF_BOOT,
        "quantil_sup": QUANTIL_SUP_BOOT,
        "nivel_confianca": NIVEL_CONFIANCA_BOOT,
        "tipo_ic": TIPO_IC_BOOT,
        "unidade_reamostragem": UNIDADE_REAMOSTRAGEM,
        "metodo_delta_mape": "np.random.default_rng(semente).integers(0, n, size=(r_boot, n))",
    }
    versoes = {
        "numpy": np.__version__,
    }

    salvar_csv_e_prov(
        saida_baseline,
        COLUNAS_BASELINE,
        linhas_baseline,
        entradas,
        constantes,
        versoes,
        commit,
    )

    salvar_csv_e_prov(
        saida_contrastes,
        COLUNAS_CONTRASTES,
        linhas_contrastes,
        entradas,
        constantes,
        versoes,
        commit,
    )

    salvar_csv_e_prov(
        saida_cobertura,
        COLUNAS_COBERTURA,
        linhas_cobertura,
        entradas,
        constantes,
        versoes,
        commit,
    )

    salvar_csv_e_prov(
        saida_conferencia,
        COLUNAS_CONFERENCIA,
        linhas_conferencia,
        entradas,
        constantes,
        versoes,
        commit,
    )

    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Configura e processa argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Avaliação de 2025 no recorte principal contra o baseline."
    )
    parser.add_argument(
        "--caminho-benchmark",
        type=pathlib.Path,
        default=None,
        help="Caminho para kriging_benchmark_justo.csv",
    )
    parser.add_argument(
        "--caminho-metricas",
        type=pathlib.Path,
        default=None,
        help="Caminho para kriging_benchmark_justo_metricas.csv",
    )
    parser.add_argument(
        "--saida-baseline",
        type=pathlib.Path,
        default=None,
        help="Caminho de saída para avaliacao_2025_principal_baseline.csv",
    )
    parser.add_argument(
        "--saida-contrastes",
        type=pathlib.Path,
        default=None,
        help="Caminho de saída para avaliacao_2025_principal_contrastes.csv",
    )
    parser.add_argument(
        "--saida-cobertura",
        type=pathlib.Path,
        default=None,
        help="Caminho de saída para avaliacao_2025_principal_cobertura.csv",
    )
    parser.add_argument(
        "--saida-conferencia",
        type=pathlib.Path,
        default=None,
        help="Caminho de saída para avaliacao_2025_principal_conferencia.csv",
    )
    parser.add_argument(
        "--ano-base",
        type=str,
        default=ANO_BASE,
        help="Ano base (default: 2025_nt)",
    )
    parser.add_argument(
        "--recorte",
        type=str,
        default=RECORTE,
        help="Recorte (default: principal_ge240)",
    )
    parser.add_argument(
        "--n-esperado",
        type=int,
        default=None,
        help="Número esperado de postos por esquema (default: funil da linhagem ativa)",
    )
    parser.add_argument(
        "--r-boot",
        type=int,
        default=R_BOOT,
        help="Número de réplicas de bootstrap (default: 2000)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada CLI."""
    args = parse_args(argv)
    return executar(
        caminho_benchmark=args.caminho_benchmark,
        caminho_metricas=args.caminho_metricas,
        saida_baseline=args.saida_baseline,
        saida_contrastes=args.saida_contrastes,
        saida_cobertura=args.saida_cobertura,
        saida_conferencia=args.saida_conferencia,
        ano_base=args.ano_base,
        recorte=args.recorte,
        n_esperado=args.n_esperado,
        r_boot=args.r_boot,
    )


if __name__ == "__main__":
    sys.exit(main())
