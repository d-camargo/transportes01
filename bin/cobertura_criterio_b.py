#!/usr/bin/env python3
"""Teste de cobertura para o critério b) do protocolo experimental (R4-05, parecer 08).

Avalia a cobertura empírica dos intervalos de predição a 90% e 95% para os modelos
rede_exp e euclid_c2 nos esquemas LOOCV e Bloco Corredor (ano-base 2024), aplicando
testes binomiais exatos bilaterais (minlike) e testes pareados de McNemar exato.

Decisões 1 a 8 de PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from typing import Any, Sequence

# Imports da base existente (stdlib-only no topo)
from bin.fig_calibracao_2024 import (
    checar_ambiguidade_z,
    quantil_normal,
    selecionar,
)
from bin.pnct_caminhos import (
    linhagem as pnct_linhagem,
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)
from bin.vies_criterio_b import provar_fora_da_amostra
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    obter_git_commit,
)
from bin.bootstrap_cluster_corredor import formatar_decimal

# Constantes de caminho e escopo (Decisões 1, 7 e 8)
ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados"

CSV_BENCHMARK = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
CSV_CURVA_CALIB = RESULTADOS_DIR / "curva_calibracao_2024.csv"
CSV_CALIB_LOOCV = RESULTADOS_DIR / "calibracao_incerteza_loocv_2024.csv"
CSV_METRICAS = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.csv"

SAIDA_CSV = RESULTADOS_DIR / "cobertura_teste_criterio_b.csv"
SAIDA_PROV = RESULTADOS_DIR / "cobertura_teste_criterio_b.prov.json"
SCRIPT = "bin/cobertura_criterio_b.py"

ANO_BASE = "2024"
RECORTE = "principal_ge240"
TIPO = "continua"
ESQUEMAS = ("loocv", "bloco_corredor")
MODELOS = ("rede_exp", "euclid_c2")
NIVEIS = (90, 95)
ALPHA = 0.05
N_POSTOS_ESPERADO = 60

COLUNAS_CSV = [
    "ano_base",
    "recorte",
    "esquema",
    "teste",
    "modelo",
    "nivel_nominal",
    "quantil",
    "n",
    "n_cobertos",
    "n_cobertos_comparador",
    "n_esperados",
    "cobertura_empirica",
    "desvio_padrao_binomial",
    "desvio_em_dp",
    "sentido",
    "n_ambos",
    "n_nenhum",
    "b",
    "c",
    "p_valor",
    "leitura",
    "alpha",
    "n_fora_referencial_ajuste",
    "nota",
    "lastro_contagem",
    "lastro_contagem_aux",
]


def localizar_linha(
    caminho_csv: pathlib.Path | str,
    filtros: dict[str, str],
) -> tuple[int, dict[str, str]]:
    """Localiza a linha 1-indexada (cabeçalho=1) em caminho_csv que satisfaz todos os filtros.

    Retorna uma tupla (numero_linha_1_indexada, dicionario_da_linha).
    Dispara ValueError se nenhuma linha for encontrada ou se houver duplicidade.
    """
    caminho = pathlib.Path(caminho_csv)
    with open(caminho, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        encontrados: list[tuple[int, dict[str, str]]] = []
        for idx, row in enumerate(reader, start=2):
            if all(str(row.get(k, "")).strip() == str(v).strip() for k, v in filtros.items()):
                encontrados.append((idx, row))
    if not encontrados:
        raise ValueError(f"Nenhuma linha encontrada em {caminho} para os filtros {filtros}")
    if len(encontrados) > 1:
        raise ValueError(f"Mais de uma linha ({len(encontrados)}) encontrada em {caminho} para os filtros {filtros}")
    return encontrados[0]


def indicadores_cobertura(
    linhas: Sequence[dict[str, Any]],
    modelo: str,
    nivel_nominal: int | float,
) -> dict[str, int]:
    """Calcula o indicador binário de cobertura por id_posto (Decisão 2).

    Retorna um dicionário {id_posto: 1 se |z| <= quantil_normal(p) senão 0}.
    Aplica a guarda de ambiguidade em z via checar_ambiguidade_z.
    """
    if modelo not in MODELOS:
        raise ValueError(f"modelo inválido: '{modelo}'; esperado um de {MODELOS}")

    col_z = f"z_{modelo}"
    z_list: list[float] = []
    postos: list[str] = []
    for r in linhas:
        posto = str(r.get("id_posto", "")).strip()
        if not posto:
            raise ValueError(f"linha com id_posto vazio: {r}")
        z_raw = r.get(col_z)
        if z_raw is None or str(z_raw).strip() == "":
            raise ValueError(f"posto {posto} com {col_z} vazio ou ausente")
        try:
            z_val = float(z_raw)
        except (ValueError, TypeError):
            raise ValueError(f"posto {posto} com {col_z} não numérico: '{z_raw}'")
        if not math.isfinite(z_val):
            raise ValueError(f"posto {posto} com {col_z} não finito: {z_val}")
        postos.append(posto)
        z_list.append(z_val)

    checar_ambiguidade_z(z_list, [int(nivel_nominal)])
    q = quantil_normal(nivel_nominal)
    return {posto: (1 if abs(z) <= q else 0) for posto, z in zip(postos, z_list)}


def _binomial_pmf_frac(k: int, n: int, p_frac: Fraction) -> Fraction:
    """Calcula a probabilidade pontual P(X=k) exata como Fraction."""
    return Fraction(math.comb(n, k)) * (p_frac ** k) * ((Fraction(1) - p_frac) ** (n - k))


def binomial_exato_bilateral(k: int, n: int, p: float | Fraction) -> float:
    """Teste binomial exato bilateral pelo método 'minlike' (Decisão 3).

    Calcula a soma das probabilidades P(X=i), X~Bin(n, p), para todo i com
    P(X=i) <= P(X=k) * (1 + 1e-7), replicando a convenção de scipy.stats.binomtest.
    Implementação stdlib exata com fractions.Fraction.
    """
    if k < 0 or k > n or n <= 0:
        raise ValueError(f"k={k}, n={n} inválidos para teste binomial")
    if isinstance(p, Fraction):
        p_frac = p
    elif isinstance(p, (int, str)):
        p_frac = Fraction(p)
    elif isinstance(p, float):
        s = str(p)
        if len(s) <= 12:
            p_frac = Fraction(s)
        else:
            p_frac = Fraction(p).limit_denominator(1_000_000)
    else:
        p_frac = Fraction(p)

    if not (Fraction(0) <= p_frac <= Fraction(1)):
        raise ValueError(f"p={p} deve estar no intervalo [0, 1]")

    if p_frac == Fraction(0):
        return 1.0 if k == 0 else 0.0
    if p_frac == Fraction(1):
        return 1.0 if k == n else 0.0

    pmfs = [_binomial_pmf_frac(i, n, p_frac) for i in range(n + 1)]
    target = pmfs[k]
    target_tol = target * Fraction(10000001, 10000000)
    p_val = sum(pmf for pmf in pmfs if pmf <= target_tol)
    return float(min(Fraction(1), p_val))


def mcnemar_exato(b: int, c: int) -> float:
    """Teste de McNemar exato bilateral para pares discordantes b e c (Decisão 5).

    Calcula min(1, 2 * P(X <= min(b, c))), onde X ~ Bin(b + c, 1/2).
    Se b + c == 0, retorna 1.0.
    """
    if b < 0 or c < 0:
        raise ValueError(f"b={b}, c={c} não podem ser negativos")
    total = b + c
    if total == 0:
        return 1.0
    m = min(b, c)
    p_tail = sum(Fraction(math.comb(total, i)) for i in range(m + 1)) * (Fraction(1, 2) ** total)
    return float(min(Fraction(1), 2 * p_tail))


def linhas_binomiais(
    linhas_ou_dict: Sequence[dict[str, Any]] | dict[str, Sequence[dict[str, Any]]],
    caminho_curva: pathlib.Path | str = CSV_CURVA_CALIB,
    caminho_loocv: pathlib.Path | str = CSV_CALIB_LOOCV,
    caminho_metricas: pathlib.Path | str = CSV_METRICAS,
    n_esperado: int | None = None,
) -> list[dict[str, str]]:
    """Gera as 8 linhas de teste binomial exato (Decisões 3 e 4).

    Ordem: esquema (loocv, bloco_corredor) -> nível (90, 95) -> modelo (rede_exp, euclid_c2).
    """
    if n_esperado is None:
        n_esperado = n_postos_funil("2024", "ramo_principal_ge240")

    if isinstance(linhas_ou_dict, dict):
        grupo_loocv = list(linhas_ou_dict.get("loocv", []))
        grupo_bloco = list(linhas_ou_dict.get("bloco_corredor", []))
    else:
        grupo_loocv = [r for r in linhas_ou_dict if str(r.get("esquema", "")).strip() == "loocv"]
        grupo_bloco = [r for r in linhas_ou_dict if str(r.get("esquema", "")).strip() == "bloco_corredor"]

    grupos = [("loocv", grupo_loocv), ("bloco_corredor", grupo_bloco)]
    linhas_out: list[dict[str, str]] = []

    for esquema, grupo in grupos:
        n = len(grupo)
        if n != n_esperado:
            raise ValueError(f"Esquema {esquema} possui {n} postos (esperado {n_esperado})")

        n_fora_esq = sum(
            1 for p in grupo if p.get("bloco_oficial") and p.get("bloco_oficial") != "referencial_ajuste"
        )

        for nivel in NIVEIS:
            p_val = nivel / 100.0
            n_esp = n * p_val
            dp = math.sqrt(n * p_val * (1.0 - p_val))
            q = quantil_normal(nivel)

            for modelo in MODELOS:
                indicadores = indicadores_cobertura(grupo, modelo, nivel)
                n_cob = sum(indicadores.values())
                desv_dp = (n_cob - n_esp) / dp
                if n_cob < n_esp:
                    sentido = "subcobertura"
                elif n_cob > n_esp:
                    sentido = "sobrecobertura"
                else:
                    sentido = "exata"

                pval = binomial_exato_bilateral(n_cob, n, p_val)

                # Lastro primário em curva_calibracao_2024.csv (Decisão 4)
                idx_curva, row_curva = localizar_linha(caminho_curva, {
                    "ano_base": ANO_BASE,
                    "esquema": esquema,
                    "recorte": RECORTE,
                    "tipo": TIPO,
                    "modelo": modelo,
                    "nivel_nominal": str(nivel),
                })
                if int(row_curva["n_dentro"]) != n_cob:
                    raise ValueError(
                        f"Contagem divergente do lastro em {caminho_curva}:{idx_curva}: "
                        f"n_cobertos={n_cob} != n_dentro={row_curva['n_dentro']}"
                    )
                lastro_curva = f"{caminho_relativo_ao_repo(caminho_curva)}:{idx_curva}"

                # Lastro auxiliar para LOOCV em calibracao_incerteza_loocv_2024.csv
                lastro_aux = ""
                if esquema == "loocv":
                    idx_aux, row_aux = localizar_linha(caminho_loocv, {
                        "ano_base": ANO_BASE,
                        "esquema": "loocv",
                        "recorte": RECORTE,
                        "tipo": TIPO,
                        "modelo": modelo,
                    })
                    col_aux = f"n_dentro_{nivel}"
                    if int(row_aux[col_aux]) != n_cob:
                        raise ValueError(
                            f"Contagem divergente do lastro aux em {caminho_loocv}:{idx_aux}: "
                            f"n_cobertos={n_cob} != {col_aux}={row_aux[col_aux]}"
                        )
                    lastro_aux = f"{caminho_relativo_ao_repo(caminho_loocv)}:{idx_aux}"

                # Conferência de cobertura_95 em kriging_benchmark_justo_metricas.csv
                if nivel == 95:
                    _, row_met = localizar_linha(caminho_metricas, {
                        "ano_base": ANO_BASE,
                        "recorte": RECORTE,
                        "esquema": esquema,
                        "tipo": TIPO,
                        "bloco_oficial": "todos",
                        "modelo": modelo,
                        "comparador": "",
                    })
                    cob_calc = formatar_decimal(100.0 * n_cob / n, 1)
                    cob_pub = formatar_decimal(row_met["cobertura_95"], 1)
                    if cob_pub != cob_calc:
                        raise ValueError(
                            f"cobertura_95 divergente em {caminho_metricas} para {esquema} {modelo}: "
                            f"publicada={cob_pub} != calculada={cob_calc}"
                        )

                linhas_out.append({
                    "ano_base": ANO_BASE,
                    "recorte": RECORTE,
                    "esquema": esquema,
                    "teste": "binomial_exato",
                    "modelo": modelo,
                    "nivel_nominal": str(nivel),
                    "quantil": formatar_decimal(q, 4),
                    "n": str(n),
                    "n_cobertos": str(n_cob),
                    "n_cobertos_comparador": "",
                    "n_esperados": formatar_decimal(n_esp, 1),
                    "cobertura_empirica": formatar_decimal(n_cob / n, 4),
                    "desvio_padrao_binomial": formatar_decimal(dp, 4),
                    "desvio_em_dp": formatar_decimal(desv_dp, 4),
                    "sentido": sentido,
                    "n_ambos": "",
                    "n_nenhum": "",
                    "b": "",
                    "c": "",
                    "p_valor": formatar_decimal(pval, 4),
                    "leitura": "",
                    "alpha": "",
                    "n_fora_referencial_ajuste": str(n_fora_esq),
                    "nota": "assimetrico_in_sample_nao_afeta_contagem",
                    "lastro_contagem": lastro_curva,
                    "lastro_contagem_aux": lastro_aux,
                })

    return linhas_out


def linhas_mcnemar(
    linhas_ou_dict: Sequence[dict[str, Any]] | dict[str, Sequence[dict[str, Any]]],
    alpha: float = ALPHA,
    n_esperado: int | None = None,
) -> list[dict[str, str]]:
    """Gera as 4 linhas de teste pareado de McNemar exato (Decisão 5).

    Ordem: esquema (loocv, bloco_corredor) -> nível (90, 95).
    """
    if n_esperado is None:
        n_esperado = n_postos_funil("2024", "ramo_principal_ge240")

    if isinstance(linhas_ou_dict, dict):
        grupo_loocv = list(linhas_ou_dict.get("loocv", []))
        grupo_bloco = list(linhas_ou_dict.get("bloco_corredor", []))
    else:
        grupo_loocv = [r for r in linhas_ou_dict if str(r.get("esquema", "")).strip() == "loocv"]
        grupo_bloco = [r for r in linhas_ou_dict if str(r.get("esquema", "")).strip() == "bloco_corredor"]

    grupos = [("loocv", grupo_loocv), ("bloco_corredor", grupo_bloco)]
    linhas_out: list[dict[str, str]] = []

    for esquema, grupo in grupos:
        n = len(grupo)
        if n != n_esperado:
            raise ValueError(f"Esquema {esquema} possui {n} postos (esperado {n_esperado})")

        n_fora_esq = sum(
            1 for p in grupo if p.get("bloco_oficial") and p.get("bloco_oficial") != "referencial_ajuste"
        )

        for nivel in NIVEIS:
            ind_re = indicadores_cobertura(grupo, "rede_exp", nivel)
            ind_c2 = indicadores_cobertura(grupo, "euclid_c2", nivel)

            n_re = sum(ind_re.values())
            n_c2 = sum(ind_c2.values())

            ambos = sum(1 for pid in ind_re if ind_re[pid] == 1 and ind_c2[pid] == 1)
            nenhum = sum(1 for pid in ind_re if ind_re[pid] == 0 and ind_c2[pid] == 0)
            b = sum(1 for pid in ind_re if ind_re[pid] == 1 and ind_c2[pid] == 0)
            c = sum(1 for pid in ind_re if ind_re[pid] == 0 and ind_c2[pid] == 1)

            if b - c != n_re - n_c2:
                raise ValueError(f"Guarda McNemar violada: b - c ({b-c}) != n_re - n_c2 ({n_re - n_c2})")
            if ambos + nenhum + b + c != n:
                raise ValueError(
                    f"Guarda McNemar violada: ambos+nenhum+b+c ({ambos+nenhum+b+c}) != n ({n})"
                )

            pval = mcnemar_exato(b, c)
            leitura = "diferenca_demonstrada" if pval < alpha else "diferenca_nao_demonstrada"

            linhas_out.append({
                "ano_base": ANO_BASE,
                "recorte": RECORTE,
                "esquema": esquema,
                "teste": "mcnemar_exato",
                "modelo": "rede_exp_vs_euclid_c2",
                "nivel_nominal": str(nivel),
                "quantil": "",
                "n": str(n),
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
                "p_valor": formatar_decimal(pval, 4),
                "leitura": leitura,
                "alpha": formatar_decimal(alpha, 2),
                "n_fora_referencial_ajuste": str(n_fora_esq),
                "nota": "assimetrico_in_sample_nao_afeta_contagem",
                "lastro_contagem": "",
                "lastro_contagem_aux": "",
            })

    return linhas_out


def executar(
    caminho_benchmark: pathlib.Path | str | None = None,
    caminho_curva: pathlib.Path | str | None = None,
    caminho_loocv: pathlib.Path | str | None = None,
    caminho_metricas: pathlib.Path | str | None = None,
    saida_csv: pathlib.Path | str | None = None,
    saida_prov: pathlib.Path | str | None = None,
) -> dict[str, Any]:
    """Executa o cálculo completo do teste de cobertura (Decisões 1 a 8)."""
    res_dir = pnct_resultados_dir()
    if caminho_benchmark is None:
        caminho_benchmark = res_dir / "kriging_benchmark_justo.csv"
    if caminho_curva is None:
        caminho_curva = res_dir / "curva_calibracao_2024.csv"
    if caminho_loocv is None:
        caminho_loocv = res_dir / "calibracao_incerteza_loocv_2024.csv"
    if caminho_metricas is None:
        caminho_metricas = res_dir / "kriging_benchmark_justo_metricas.csv"
    if saida_csv is None:
        saida_csv = res_dir / "cobertura_teste_criterio_b.csv"
    if saida_prov is None:
        saida_prov = res_dir / "cobertura_teste_criterio_b.prov.json"

    caminho_benchmark = pathlib.Path(caminho_benchmark)
    caminho_curva = pathlib.Path(caminho_curva)
    caminho_loocv = pathlib.Path(caminho_loocv)
    caminho_metricas = pathlib.Path(caminho_metricas)
    saida_csv = pathlib.Path(saida_csv)
    saida_prov = pathlib.Path(saida_prov)

    n_esperado_2024 = n_postos_funil("2024", "ramo_principal_ge240")

    # 1. Conferência de integridade das entradas via prov (Decisão 1)
    sha_bm = conferir_sha256_prov(caminho_benchmark)
    sha_curva = conferir_sha256_prov(caminho_curva)
    sha_loocv = conferir_sha256_prov(caminho_loocv)
    sha_met = conferir_sha256_prov(caminho_metricas)

    # 2. Leitura e validação de postos do benchmark
    with open(caminho_benchmark, encoding="utf-8") as f:
        todas_bm = list(csv.DictReader(f))
    linhas_sel = selecionar(todas_bm)

    with open(caminho_metricas, encoding="utf-8") as f:
        metricas = list(csv.DictReader(f))

    # 3. Prova fora da amostra e guardas de integridade (Decisão 6)
    postos_bloco = [r for r in linhas_sel if r.get("esquema") == "bloco_corredor"]
    provar_fora_da_amostra(postos_bloco, esquema="bloco_corredor", ano_base=ANO_BASE, metricas_pub=metricas)

    if pnct_linhagem() == "legado":
        for esq in ESQUEMAS:
            for mod in MODELOS:
                r_todos = next(
                    r for r in metricas
                    if r.get("ano_base") == ANO_BASE
                    and r.get("recorte") == RECORTE
                    and r.get("esquema") == esq
                    and r.get("tipo") == TIPO
                    and r.get("bloco_oficial") == "todos"
                    and r.get("modelo") == mod
                    and r.get("comparador") == ""
                )
                r_ref = next(
                    r for r in metricas
                    if r.get("ano_base") == ANO_BASE
                    and r.get("recorte") == RECORTE
                    and r.get("esquema") == esq
                    and r.get("tipo") == TIPO
                    and r.get("bloco_oficial") == "referencial_ajuste"
                    and r.get("modelo") == mod
                    and r.get("comparador") == ""
                )
                if r_todos.get("n") != r_ref.get("n") or r_todos.get("cobertura_95") != r_ref.get("cobertura_95"):
                    raise ValueError(
                        f"Divergência entre linhas 'todos' e 'referencial_ajuste' para {esq} {mod}: "
                        f"n ({r_todos.get('n')} vs {r_ref.get('n')}), "
                        f"cobertura_95 ({r_todos.get('cobertura_95')} vs {r_ref.get('cobertura_95')})"
                    )

        n_fora = sum(1 for p in linhas_sel if p.get("bloco_oficial") != "referencial_ajuste")
        if n_fora != 0:
            raise ValueError(
                f"Guarda Decisão 6 violada: existem {n_fora} postos com bloco_oficial != 'referencial_ajuste'"
            )

    # 4. Geração das linhas binomiais e McNemar
    linhas_bio = linhas_binomiais(
        linhas_sel,
        caminho_curva=caminho_curva,
        caminho_loocv=caminho_loocv,
        caminho_metricas=caminho_metricas,
        n_esperado=n_esperado_2024,
    )
    linhas_mcn = linhas_mcnemar(linhas_sel, alpha=ALPHA, n_esperado=n_esperado_2024)

    # 5. Guarda cruzada entre binomiais e McNemar (Decisão 5)
    for esq in ESQUEMAS:
        for nivel in NIVEIS:
            r_bio_re = next(
                r for r in linhas_bio
                if r["esquema"] == esq and r["nivel_nominal"] == str(nivel) and r["modelo"] == "rede_exp"
            )
            r_bio_c2 = next(
                r for r in linhas_bio
                if r["esquema"] == esq and r["nivel_nominal"] == str(nivel) and r["modelo"] == "euclid_c2"
            )
            r_mcn = next(
                r for r in linhas_mcn
                if r["esquema"] == esq and r["nivel_nominal"] == str(nivel)
            )
            if int(r_mcn["n_cobertos"]) != int(r_bio_re["n_cobertos"]):
                raise ValueError(
                    f"Guarda cruzada McNemar/Binomial violada em {esq} {nivel}% para rede_exp: "
                    f"{r_mcn['n_cobertos']} != {r_bio_re['n_cobertos']}"
                )
            if int(r_mcn["n_cobertos_comparador"]) != int(r_bio_c2["n_cobertos"]):
                raise ValueError(
                    f"Guarda cruzada McNemar/Binomial violada em {esq} {nivel}% para euclid_c2: "
                    f"{r_mcn['n_cobertos_comparador']} != {r_bio_c2['n_cobertos']}"
                )

    todas_linhas = linhas_bio + linhas_mcn
    if len(todas_linhas) != 12:
        raise ValueError(f"Esperadas exatamente 12 linhas na saída, obtidas {len(todas_linhas)}")

    # 6. Gravação do CSV
    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    saida_prov.parent.mkdir(parents=True, exist_ok=True)

    with open(saida_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_CSV)
        writer.writeheader()
        writer.writerows(todas_linhas)

    sha_csv = calcular_sha256(saida_csv)

    # 7. Gravação do .prov.json
    commit = obter_git_commit()
    entradas = {
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": sha_bm,
            "commit": commit,
        },
        "curva_calibracao_2024": {
            "caminho": caminho_relativo_ao_repo(caminho_curva),
            "sha256": sha_curva,
            "commit": commit,
        },
        "calibracao_incerteza_loocv_2024": {
            "caminho": caminho_relativo_ao_repo(caminho_loocv),
            "sha256": sha_loocv,
            "commit": commit,
        },
        "kriging_benchmark_justo_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_metricas),
            "sha256": sha_met,
            "commit": commit,
        },
    }
    constantes = {
        "ano_base": ANO_BASE,
        "recorte": RECORTE,
        "tipo": TIPO,
        "n_esperado": n_esperado_2024,
        "esquemas": list(ESQUEMAS),
        "modelos": list(MODELOS),
        "niveis_nominais": list(NIVEIS),
        "alpha": ALPHA,
        "metodo_binomial": "minlike",
        "metodo_mcnemar": "exato_bilateral",
    }
    prov = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_prov, sha_csv),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": {},
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(todas_linhas),
    }
    saida_prov.write_text(
        json.dumps(prov, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "linhas": len(todas_linhas),
        "sha256": sha_csv,
        "saida_csv": saida_csv,
        "saida_prov": saida_prov,
    }


def main() -> None:
    """Ponto de entrada de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Teste de cobertura para o critério b) do protocolo (R4-05, parecer 08)."
    )
    parser.add_argument(
        "--saida-csv",
        type=pathlib.Path,
        default=None,
        help="Caminho do CSV de cobertura de saída",
    )
    parser.add_argument(
        "--saida-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho do prov.json de saída",
    )
    args = parser.parse_args()

    res = executar(
        saida_csv=args.saida_csv,
        saida_prov=args.saida_prov,
    )
    print(
        f"Concluído com sucesso:\n"
        f"  Cobertura: {res['linhas']} linhas (SHA256: {res['sha256'][:12]})\n"
        f"  CSV:  {res['saida_csv']}\n"
        f"  Prov: {res['saida_prov']}"
    )


if __name__ == "__main__":
    main()
