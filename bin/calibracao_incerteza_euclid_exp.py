#!/usr/bin/env python3
"""Teste de cobertura e calibração de incerteza do modelo euclid_exp (D30-03 / R31-01).

Calcula a tabela de cobertura empírica e testes de hipótese (binomial exato e
McNemar exato) comparando rede_exp vs euclid_exp nas quatro configurações do
benchmark PNCT/VMDa:
- LOOCV 2024 (n=100, 9 corredores);
- Bloco Corredor 2024 (n=100, 9 corredores);
- LOOCV 2025_nt (n=94, 10 corredores);
- Bloco Corredor 2025_nt (n=94, 10 corredores).

Decisões 1, 2, 3 e 5 do PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import statistics
import sys
from typing import Any, Sequence

# Raiz do repositório
ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Caminhos padrão (Decisão 1)
DIR_RESULTADOS: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"
CSV_BENCHMARK: pathlib.Path = DIR_RESULTADOS / "kriging_benchmark_justo.csv"
CSV_METRICAS: pathlib.Path = DIR_RESULTADOS / "kriging_benchmark_justo_metricas.csv"
CSV_COB_2024: pathlib.Path = DIR_RESULTADOS / "cobertura_teste_criterio_b.csv"
CSV_COB_2025: pathlib.Path = DIR_RESULTADOS / "avaliacao_2025_principal_cobertura.csv"
CSV_CALIB_LOOCV_2024: pathlib.Path = DIR_RESULTADOS / "calibracao_incerteza_loocv_2024.csv"
CSV_CURVA_CALIB_EE_2024: pathlib.Path = DIR_RESULTADOS / "curva_calibracao_2024_euclid_exp.csv"

SAIDA_CSV: pathlib.Path = DIR_RESULTADOS / "calibracao_incerteza_euclid_exp.csv"
SAIDA_PROV: pathlib.Path = DIR_RESULTADOS / "calibracao_incerteza_euclid_exp.prov.json"
SCRIPT: str = "bin/calibracao_incerteza_euclid_exp.py"

# Importações de funções da base existente (Decisão 1)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    obter_git_commit,
)
from bin.bootstrap_cluster_corredor import (
    agrupar_corredores,
    formatar_decimal,
)
from bin.cobertura_criterio_b import (
    COLUNAS_CSV as COLUNAS_CSV_ORIG,
    binomial_exato_bilateral,
    localizar_linha,
    mcnemar_exato,
)
from bin.fig_calibracao_2024 import (
    checar_ambiguidade_z,
    quantil_normal,
)
from bin.vies_criterio_b_euclid_exp import (
    selecionar_postos,
)

RECORTE: str = "principal_ge240"
TIPO: str = "continua"
ALPHA: float = 0.05
NIVEIS: tuple[int, int] = (90, 95)
ANOS_BASE: tuple[str, str] = ("2024", "2025_nt")
ESQUEMAS: tuple[str, str] = ("loocv", "bloco_corredor")
MODELOS: tuple[str, str] = ("rede_exp", "euclid_exp")

# Formato de avaliacao_2025_principal_cobertura.csv (= COLUNAS_CSV de cobertura_criterio_b + media_z, var_z)
COLUNAS_CSV: list[str] = list(COLUNAS_CSV_ORIG) + ["media_z", "var_z"]


def executar_gate_2(
    postos_particao: dict[tuple[str, str], list[dict[str, Any]]],
    linhas_cob_2024: Sequence[dict[str, Any]],
    linhas_cob_2025: Sequence[dict[str, Any]],
    linhas_calib_loocv_2024: Sequence[dict[str, Any]],
    linhas_curva_calib_2024_ee: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Executa o gate (2) da Decisão 3.

    Audita:
    1) As 24 linhas de cobertura_teste_criterio_b.csv (2024) e avaliacao_2025_principal_cobertura.csv (2025_nt),
       coluna a coluna nas colunas produzidas;
    2) n_dentro_90/95 de rede_exp em calibracao_incerteza_loocv_2024.csv;
    3) Coberturas 90/95 de euclid_exp em curva_calibracao_2024_euclid_exp.csv.

    Se qualquer valor divergir: aborta com exit 3 e relata esperado x obtido.
    """
    detalhes: list[dict[str, Any]] = []

    # 1. 12 linhas de 2024 (cobertura_teste_criterio_b.csv)
    for row in linhas_cob_2024:
        esq = row["esquema"]
        teste = row["teste"]
        nivel = int(row["nivel_nominal"])
        postos = postos_particao[("2024", esq)]
        n = len(postos)
        q = quantil_normal(nivel)
        n_fora = sum(1 for p in postos if str(p.get("bloco_oficial", "")).strip() != "referencial_ajuste")

        if teste == "binomial_exato":
            mod = row["modelo"]
            zs = [float(p[f"z_{mod}"]) for p in postos]
            ncob = sum(1 for z in zs if abs(z) <= q)
            dp = math.sqrt(n * (nivel / 100.0) * (1.0 - nivel / 100.0))
            desv_dp = (ncob - (n * nivel / 100.0)) / dp
            cob_emp = ncob / n
            sentido = (
                "subcobertura"
                if ncob < n * nivel / 100.0
                else ("sobrecobertura" if ncob > n * nivel / 100.0 else "exata")
            )
            pval = binomial_exato_bilateral(ncob, n, nivel / 100.0)

            esperado = {
                "n": row["n"],
                "n_cobertos": row["n_cobertos"],
                "n_esperados": row["n_esperados"],
                "cobertura_empirica": row["cobertura_empirica"],
                "desvio_padrao_binomial": row["desvio_padrao_binomial"],
                "desvio_em_dp": row["desvio_em_dp"],
                "sentido": row["sentido"],
                "p_valor": row["p_valor"],
                "n_fora_referencial_ajuste": row["n_fora_referencial_ajuste"],
            }
            obtido = {
                "n": str(n),
                "n_cobertos": str(ncob),
                "n_esperados": formatar_decimal(n * nivel / 100.0, 1),
                "cobertura_empirica": formatar_decimal(cob_emp, 4),
                "desvio_padrao_binomial": formatar_decimal(dp, 4),
                "desvio_em_dp": formatar_decimal(desv_dp, 4),
                "sentido": sentido,
                "p_valor": formatar_decimal(pval, 4),
                "n_fora_referencial_ajuste": str(n_fora),
            }
        else:
            zs_re = [float(p["z_rede_exp"]) for p in postos]
            zs_c2 = [float(p["z_euclid_c2"]) for p in postos]
            ind_re = [1 if abs(z) <= q else 0 for z in zs_re]
            ind_c2 = [1 if abs(z) <= q else 0 for z in zs_c2]
            b = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 1 and ic == 0)
            c = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 0 and ic == 1)
            ambos = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 1 and ic == 1)
            nenhum = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 0 and ic == 0)
            pval = mcnemar_exato(b, c)
            leit = "diferenca_demonstrada" if pval < ALPHA else "diferenca_nao_demonstrada"

            esperado = {
                "n": row["n"],
                "n_cobertos": row["n_cobertos"],
                "n_cobertos_comparador": row["n_cobertos_comparador"],
                "n_ambos": row["n_ambos"],
                "n_nenhum": row["n_nenhum"],
                "b": row["b"],
                "c": row["c"],
                "p_valor": row["p_valor"],
                "leitura": row["leitura"],
                "alpha": row["alpha"],
                "n_fora_referencial_ajuste": row["n_fora_referencial_ajuste"],
            }
            obtido = {
                "n": str(n),
                "n_cobertos": str(sum(ind_re)),
                "n_cobertos_comparador": str(sum(ind_c2)),
                "n_ambos": str(ambos),
                "n_nenhum": str(nenhum),
                "b": str(b),
                "c": str(c),
                "p_valor": formatar_decimal(pval, 4),
                "leitura": leit,
                "alpha": formatar_decimal(ALPHA, 2),
                "n_fora_referencial_ajuste": str(n_fora),
            }

        for k, v_exp in esperado.items():
            v_obt = obtido[k]
            if v_exp != v_obt:
                print(
                    f"FALHA GATE 2 (Decisão 3): 2024 {esq} {teste} nivel={nivel} campo '{k}'\n"
                    f"Esperado: {v_exp}\n"
                    f"Obtido:   {v_obt}",
                    file=sys.stderr,
                )
                sys.exit(3)

        detalhes.append({
            "ano_base": "2024",
            "esquema": esq,
            "teste": teste,
            "nivel_nominal": nivel,
            "esperado": esperado,
            "obtido": obtido,
            "aprovado": True,
        })

    # 2. 12 linhas de 2025_nt (avaliacao_2025_principal_cobertura.csv)
    for row in linhas_cob_2025:
        esq = row["esquema"]
        teste = row["teste"]
        nivel = int(row["nivel_nominal"])
        postos = postos_particao[("2025_nt", esq)]
        n = len(postos)
        q = quantil_normal(nivel)
        n_fora = sum(1 for p in postos if str(p.get("bloco_oficial", "")).strip() != "referencial_ajuste")

        if teste == "binomial_exato":
            mod = row["modelo"]
            zs = [float(p[f"z_{mod}"]) for p in postos]
            ncob = sum(1 for z in zs if abs(z) <= q)
            dp = math.sqrt(n * (nivel / 100.0) * (1.0 - nivel / 100.0))
            desv_dp = (ncob - (n * nivel / 100.0)) / dp
            cob_emp = ncob / n
            sentido = (
                "subcobertura"
                if ncob < n * nivel / 100.0
                else ("sobrecobertura" if ncob > n * nivel / 100.0 else "exata")
            )
            pval = binomial_exato_bilateral(ncob, n, nivel / 100.0)
            mz = statistics.fmean(zs)
            vz = statistics.variance(zs)

            esperado = {
                "n": row["n"],
                "n_cobertos": row["n_cobertos"],
                "n_esperados": row["n_esperados"],
                "cobertura_empirica": row["cobertura_empirica"],
                "desvio_padrao_binomial": row["desvio_padrao_binomial"],
                "desvio_em_dp": row["desvio_em_dp"],
                "sentido": row["sentido"],
                "p_valor": row["p_valor"],
                "n_fora_referencial_ajuste": row["n_fora_referencial_ajuste"],
                "media_z": row["media_z"],
                "var_z": row["var_z"],
            }
            obtido = {
                "n": str(n),
                "n_cobertos": str(ncob),
                "n_esperados": formatar_decimal(n * nivel / 100.0, 1),
                "cobertura_empirica": formatar_decimal(cob_emp, 4),
                "desvio_padrao_binomial": formatar_decimal(dp, 4),
                "desvio_em_dp": formatar_decimal(desv_dp, 4),
                "sentido": sentido,
                "p_valor": formatar_decimal(pval, 4),
                "n_fora_referencial_ajuste": str(n_fora),
                "media_z": formatar_decimal(mz, 4),
                "var_z": formatar_decimal(vz, 4),
            }
        else:
            zs_re = [float(p["z_rede_exp"]) for p in postos]
            zs_c2 = [float(p["z_euclid_c2"]) for p in postos]
            ind_re = [1 if abs(z) <= q else 0 for z in zs_re]
            ind_c2 = [1 if abs(z) <= q else 0 for z in zs_c2]
            b = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 1 and ic == 0)
            c = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 0 and ic == 1)
            ambos = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 1 and ic == 1)
            nenhum = sum(1 for ir, ic in zip(ind_re, ind_c2) if ir == 0 and ic == 0)
            pval = mcnemar_exato(b, c)
            leit = "diferenca_demonstrada" if pval < ALPHA else "diferenca_nao_demonstrada"

            esperado = {
                "n": row["n"],
                "n_cobertos": row["n_cobertos"],
                "n_cobertos_comparador": row["n_cobertos_comparador"],
                "n_ambos": row["n_ambos"],
                "n_nenhum": row["n_nenhum"],
                "b": row["b"],
                "c": row["c"],
                "p_valor": row["p_valor"],
                "leitura": row["leitura"],
                "alpha": row["alpha"],
                "n_fora_referencial_ajuste": row["n_fora_referencial_ajuste"],
            }
            obtido = {
                "n": str(n),
                "n_cobertos": str(sum(ind_re)),
                "n_cobertos_comparador": str(sum(ind_c2)),
                "n_ambos": str(ambos),
                "n_nenhum": str(nenhum),
                "b": str(b),
                "c": str(c),
                "p_valor": formatar_decimal(pval, 4),
                "leitura": leit,
                "alpha": formatar_decimal(ALPHA, 2),
                "n_fora_referencial_ajuste": str(n_fora),
            }

        for k, v_exp in esperado.items():
            v_obt = obtido[k]
            if v_exp != v_obt:
                print(
                    f"FALHA GATE 2 (Decisão 3): 2025_nt {esq} {teste} nivel={nivel} campo '{k}'\n"
                    f"Esperado: {v_exp}\n"
                    f"Obtido:   {v_obt}",
                    file=sys.stderr,
                )
                sys.exit(3)

        detalhes.append({
            "ano_base": "2025_nt",
            "esquema": esq,
            "teste": teste,
            "nivel_nominal": nivel,
            "esperado": esperado,
            "obtido": obtido,
            "aprovado": True,
        })

    # 3. 2024 LOOCV rede_exp em calibracao_incerteza_loocv_2024.csv
    row_calib_re = next(
        (r for r in linhas_calib_loocv_2024 if r.get("modelo") == "rede_exp" and r.get("esquema") == "loocv"),
        None,
    )
    if row_calib_re is None:
        print("FALHA GATE 2: linha rede_exp LOOCV 2024 não encontrada em calibracao_incerteza_loocv_2024.csv", file=sys.stderr)
        sys.exit(3)

    if row_calib_re["n_dentro_90"] != "96" or row_calib_re["n_dentro_95"] != "98":
        print(
            f"FALHA GATE 2: n_dentro em calibracao_incerteza_loocv_2024.csv divergente "
            f"(90: {row_calib_re['n_dentro_90']} != 96, 95: {row_calib_re['n_dentro_95']} != 98)",
            file=sys.stderr,
        )
        sys.exit(3)

    # 4. 2024 euclid_exp em curva_calibracao_2024_euclid_exp.csv
    auditoria_curva_ee: list[dict[str, Any]] = []
    conferencias_curva = [
        ("loocv", 90, "96.0", "96"),
        ("loocv", 95, "98.0", "98"),
        ("bloco_corredor", 90, "91.0", "91"),
        ("bloco_corredor", 95, "96.0", "96"),
    ]
    for esq, niv, exp_cob, exp_nd in conferencias_curva:
        row_curva = next(
            (
                r for r in linhas_curva_calib_2024_ee
                if r.get("esquema") == esq
                and r.get("modelo") == "euclid_exp"
                and str(r.get("nivel_nominal")) == str(niv)
            ),
            None,
        )
        if row_curva is None:
            print(f"FALHA GATE 2: linha euclid_exp {esq} {niv}% não encontrada em curva_calibracao_2024_euclid_exp.csv", file=sys.stderr)
            sys.exit(3)

        if row_curva["cobertura_empirica"] != exp_cob or row_curva["n_dentro"] != exp_nd:
            print(
                f"FALHA GATE 2: euclid_exp {esq} {niv}% em curva_calibracao_2024_euclid_exp.csv "
                f"obtido cob={row_curva['cobertura_empirica']}, nd={row_curva['n_dentro']} != "
                f"esperado cob={exp_cob}, nd={exp_nd}",
                file=sys.stderr,
            )
            sys.exit(3)

        auditoria_curva_ee.append({
            "esquema": esq,
            "nivel_nominal": niv,
            "cobertura_empirica": row_curva["cobertura_empirica"],
            "n_dentro": row_curva["n_dentro"],
            "aprovado": True,
        })

    return {
        "aprovado": True,
        "linhas_auditadas": len(detalhes),
        "detalhes": detalhes,
        "auditoria_calibracao_loocv_2024_rede_exp": {
            "n_dentro_90": row_calib_re["n_dentro_90"],
            "n_dentro_95": row_calib_re["n_dentro_95"],
            "aprovado": True,
        },
        "auditoria_curva_calibracao_2024_euclid_exp": auditoria_curva_ee,
    }


def executar(
    caminho_benchmark: pathlib.Path = CSV_BENCHMARK,
    caminho_metricas: pathlib.Path = CSV_METRICAS,
    caminho_cob_2024: pathlib.Path = CSV_COB_2024,
    caminho_cob_2025: pathlib.Path = CSV_COB_2025,
    caminho_calib_loocv_2024: pathlib.Path = CSV_CALIB_LOOCV_2024,
    caminho_curva_calib_ee_2024: pathlib.Path = CSV_CURVA_CALIB_EE_2024,
    saida_csv: pathlib.Path = SAIDA_CSV,
    saida_prov: pathlib.Path = SAIDA_PROV,
) -> int:
    """Executa a rotina completa de calibração de incerteza do modelo euclid_exp."""
    # 1. Conferir SHA-256 de todas as entradas contra prov vizinho (Decisão 1)
    sha_benchmark = conferir_sha256_prov(caminho_benchmark)
    sha_metricas = conferir_sha256_prov(caminho_metricas)
    sha_cob_2024 = conferir_sha256_prov(caminho_cob_2024)
    sha_cob_2025 = conferir_sha256_prov(caminho_cob_2025)
    sha_calib_loocv = conferir_sha256_prov(caminho_calib_loocv_2024)
    sha_curva_ee = conferir_sha256_prov(caminho_curva_calib_ee_2024)

    # 2. Ler entradas
    with open(caminho_benchmark, encoding="utf-8") as f:
        linhas_bench = list(csv.DictReader(f))
    with open(caminho_cob_2024, encoding="utf-8") as f:
        linhas_cob_2024 = list(csv.DictReader(f))
    with open(caminho_cob_2025, encoding="utf-8") as f:
        linhas_cob_2025 = list(csv.DictReader(f))
    with open(caminho_calib_loocv_2024, encoding="utf-8") as f:
        linhas_calib_loocv_2024 = list(csv.DictReader(f))
    with open(caminho_curva_calib_ee_2024, encoding="utf-8") as f:
        linhas_curva_calib_ee_2024 = list(csv.DictReader(f))

    # 3. Seleção dos postos e validação das contagens (Decisão 2)
    config_amostras = [
        ("2024", 100, 9),
        ("2025_nt", 94, 10),
    ]
    postos_particao: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for ano, n_exp, n_corr_exp in config_amostras:
        for esq in ESQUEMAS:
            postos = selecionar_postos(linhas_bench, ano, esq)
            if len(postos) != n_exp:
                raise ValueError(
                    f"Guarda Decisão 2 violada para {ano} {esq}: esperado n={n_exp}, obtido n={len(postos)}"
                )
            corredores = agrupar_corredores(postos)
            if len(corredores) != n_corr_exp:
                raise ValueError(
                    f"Guarda Decisão 2 violada para {ano} {esq}: esperado {n_corr_exp} corredores, "
                    f"obtido {len(corredores)}"
                )
            postos_particao[(ano, esq)] = postos

    # 4. Gate (2) da Decisão 3: reprodução estrita das 24 linhas de c2 e calibrações de 2024
    resultado_gate_2 = executar_gate_2(
        postos_particao,
        linhas_cob_2024,
        linhas_cob_2025,
        linhas_calib_loocv_2024,
        linhas_curva_calib_ee_2024,
    )

    # 5. Geração das 24 linhas do entregável calibracao_incerteza_euclid_exp.csv (Decisão 5)
    caminho_metricas_repo = caminho_relativo_ao_repo(caminho_metricas)
    linhas_saida: list[dict[str, Any]] = []

    for ano, n_exp, _ in config_amostras:
        for esq in ESQUEMAS:
            postos = postos_particao[(ano, esq)]
            n = len(postos)
            n_fora = sum(1 for p in postos if str(p.get("bloco_oficial", "")).strip() != "referencial_ajuste")
            nota = (
                "assimetrico_in_sample_nao_afeta_contagem"
                if ano == "2024"
                else "safra_2025_nt_janela_jul2024_jun2025"
            )

            # (a) 4 linhas de teste binomial exato: níveis (90, 95) x modelos (rede_exp, euclid_exp)
            for nivel in NIVEIS:
                p_nominal = nivel / 100.0
                q = quantil_normal(nivel)
                n_esp = n * p_nominal
                dp = math.sqrt(n * p_nominal * (1.0 - p_nominal))

                for mod in MODELOS:
                    zs = [float(p[f"z_{mod}"]) for p in postos]
                    checar_ambiguidade_z(zs, [nivel])
                    mz = statistics.fmean(zs)
                    vz = statistics.variance(zs)
                    n_cob = sum(1 for z in zs if abs(z) <= q)
                    cob_emp = n_cob / n
                    desv_dp = (n_cob - n_esp) / dp
                    sentido = (
                        "subcobertura"
                        if n_cob < n_esp
                        else ("sobrecobertura" if n_cob > n_esp else "exata")
                    )
                    pval = binomial_exato_bilateral(n_cob, n, p_nominal)

                    # Localizar linha em kriging_benchmark_justo_metricas.csv
                    idx_met, row_met = localizar_linha(caminho_metricas, {
                        "ano_base": ano,
                        "recorte": RECORTE,
                        "esquema": esq,
                        "tipo": TIPO,
                        "bloco_oficial": "todos",
                        "modelo": mod,
                        "comparador": "",
                    })

                    mz_str = formatar_decimal(mz, 4)
                    vz_str = formatar_decimal(vz, 4)
                    cob_emp_str = formatar_decimal(cob_emp, 4)

                    # Guardas duras da Decisão 5 contra _metricas
                    if mz_str != row_met["media_z"]:
                        raise ValueError(
                            f"Guarda Decisão 5 violada para media_z ({ano} {esq} {mod}): "
                            f"calculado={mz_str} != publicado={row_met['media_z']}"
                        )
                    if vz_str != row_met["var_z"]:
                        raise ValueError(
                            f"Guarda Decisão 5 violada para var_z ({ano} {esq} {mod}): "
                            f"calculado={vz_str} != publicado={row_met['var_z']}"
                        )
                    if nivel == 95:
                        cob95_str = formatar_decimal(100.0 * cob_emp, 1)
                        if cob95_str != row_met["cobertura_95"]:
                            raise ValueError(
                                f"Guarda Decisão 5 violada para cobertura_95 ({ano} {esq} {mod}): "
                                f"calculado={cob95_str} != publicado={row_met['cobertura_95']}"
                            )

                    lastro = f"{caminho_metricas_repo}:{idx_met}"

                    linhas_saida.append({
                        "ano_base": str(ano),
                        "recorte": RECORTE,
                        "esquema": str(esq),
                        "teste": "binomial_exato",
                        "modelo": str(mod),
                        "nivel_nominal": str(nivel),
                        "quantil": formatar_decimal(q, 4),
                        "n": str(n),
                        "n_cobertos": str(n_cob),
                        "n_cobertos_comparador": "",
                        "n_esperados": formatar_decimal(n_esp, 1),
                        "cobertura_empirica": cob_emp_str,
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
                        "n_fora_referencial_ajuste": str(n_fora),
                        "nota": nota,
                        "lastro_contagem": lastro,
                        "lastro_contagem_aux": "",
                        "media_z": mz_str,
                        "var_z": vz_str,
                    })

            # (b) 2 linhas de teste de McNemar exato: níveis 90 e 95
            for nivel in NIVEIS:
                q = quantil_normal(nivel)
                zs_re = [float(p["z_rede_exp"]) for p in postos]
                zs_ee = [float(p["z_euclid_exp"]) for p in postos]
                checar_ambiguidade_z(zs_re, [nivel])
                checar_ambiguidade_z(zs_ee, [nivel])
                ind_re = [1 if abs(z) <= q else 0 for z in zs_re]
                ind_ee = [1 if abs(z) <= q else 0 for z in zs_ee]
                n_re = sum(ind_re)
                n_ee = sum(ind_ee)
                ambos = sum(1 for ir, ie in zip(ind_re, ind_ee) if ir == 1 and ie == 1)
                nenhum = sum(1 for ir, ie in zip(ind_re, ind_ee) if ir == 0 and ie == 0)
                b = sum(1 for ir, ie in zip(ind_re, ind_ee) if ir == 1 and ie == 0)
                c = sum(1 for ir, ie in zip(ind_re, ind_ee) if ir == 0 and ie == 1)

                # Guardas marginais e de partição
                if b - c != n_re - n_ee:
                    raise ValueError(
                        f"Guarda McNemar violada em {ano} {esq} {nivel}%: b - c ({b - c}) != n_re - n_ee ({n_re - n_ee})"
                    )
                if ambos + nenhum + b + c != n:
                    raise ValueError(
                        f"Guarda McNemar violada em {ano} {esq} {nivel}%: soma das partições ({ambos + nenhum + b + c}) != n ({n})"
                    )

                pval_mcn = mcnemar_exato(b, c)
                leit_mcn = "diferenca_demonstrada" if pval_mcn < ALPHA else "diferenca_nao_demonstrada"

                linhas_saida.append({
                    "ano_base": str(ano),
                    "recorte": RECORTE,
                    "esquema": str(esq),
                    "teste": "mcnemar_exato",
                    "modelo": "rede_exp_vs_euclid_exp",
                    "nivel_nominal": str(nivel),
                    "quantil": "",
                    "n": str(n),
                    "n_cobertos": str(n_re),
                    "n_cobertos_comparador": str(n_ee),
                    "n_esperados": "",
                    "cobertura_empirica": "",
                    "desvio_padrao_binomial": "",
                    "desvio_em_dp": "",
                    "sentido": "",
                    "n_ambos": str(ambos),
                    "n_nenhum": str(nenhum),
                    "b": str(b),
                    "c": str(c),
                    "p_valor": formatar_decimal(pval_mcn, 4),
                    "leitura": leit_mcn,
                    "alpha": formatar_decimal(ALPHA, 2),
                    "n_fora_referencial_ajuste": str(n_fora),
                    "nota": nota,
                    "lastro_contagem": "",
                    "lastro_contagem_aux": "",
                    "media_z": "",
                    "var_z": "",
                })

    if len(linhas_saida) != 24:
        raise ValueError(f"Esperadas exatamente 24 linhas de saída, obtido {len(linhas_saida)}")

    # 6. Gravação atômica do CSV
    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    temp_csv = saida_csv.with_suffix(".tmp.csv")
    with open(temp_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_CSV)
        writer.writeheader()
        writer.writerows(linhas_saida)
    temp_csv.replace(saida_csv)

    sha_csv = calcular_sha256(saida_csv)
    timestamp = _timestamp_reaproveitado(saida_prov, sha_csv)
    commit = obter_git_commit(ROOT)

    # 7. Gravação do .prov.json
    entradas_prov = {
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": sha_benchmark,
            "commit": commit,
        },
        "kriging_benchmark_justo_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_metricas),
            "sha256": sha_metricas,
            "commit": commit,
        },
        "cobertura_teste_criterio_b": {
            "caminho": caminho_relativo_ao_repo(caminho_cob_2024),
            "sha256": sha_cob_2024,
            "commit": commit,
        },
        "avaliacao_2025_principal_cobertura": {
            "caminho": caminho_relativo_ao_repo(caminho_cob_2025),
            "sha256": sha_cob_2025,
            "commit": commit,
        },
        "calibracao_incerteza_loocv_2024": {
            "caminho": caminho_relativo_ao_repo(caminho_calib_loocv_2024),
            "sha256": sha_calib_loocv,
            "commit": commit,
        },
        "curva_calibracao_2024_euclid_exp": {
            "caminho": caminho_relativo_ao_repo(caminho_curva_calib_ee_2024),
            "sha256": sha_curva_ee,
            "commit": commit,
        },
    }

    constantes_prov = {
        "recorte": RECORTE,
        "tipo": TIPO,
        "alpha": ALPHA,
        "niveis": list(NIVEIS),
        "anos_base": list(ANOS_BASE),
        "esquemas": list(ESQUEMAS),
        "modelos": list(MODELOS),
        "n_esperados": {a: n for a, n, _ in config_amostras},
        "n_corredores_esperados": {a: n_c for a, _, n_c in config_amostras},
    }

    prov = {
        "script": SCRIPT,
        "gerado_em": timestamp,
        "commit": commit,
        "entradas": entradas_prov,
        "constantes": constantes_prov,
        "gates": {
            "gate_2_reproducao_c2_cobertura": resultado_gate_2,
        },
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas_saida),
    }

    temp_prov = saida_prov.with_suffix(".tmp.json")
    with open(temp_prov, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
        f.write("\n")
    temp_prov.replace(saida_prov)

    print(f"OK: gerado {caminho_relativo_ao_repo(saida_csv)} (sha256={sha_csv}, {len(linhas_saida)} linhas)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--caminho-benchmark",
        type=pathlib.Path,
        default=CSV_BENCHMARK,
        help="Caminho para kriging_benchmark_justo.csv",
    )
    parser.add_argument(
        "--caminho-metricas",
        type=pathlib.Path,
        default=CSV_METRICAS,
        help="Caminho para kriging_benchmark_justo_metricas.csv",
    )
    parser.add_argument(
        "--caminho-cob-2024",
        type=pathlib.Path,
        default=CSV_COB_2024,
        help="Caminho para cobertura_teste_criterio_b.csv",
    )
    parser.add_argument(
        "--caminho-cob-2025",
        type=pathlib.Path,
        default=CSV_COB_2025,
        help="Caminho para avaliacao_2025_principal_cobertura.csv",
    )
    parser.add_argument(
        "--caminho-calib-loocv",
        type=pathlib.Path,
        default=CSV_CALIB_LOOCV_2024,
        help="Caminho para calibracao_incerteza_loocv_2024.csv",
    )
    parser.add_argument(
        "--caminho-curva-calib-ee",
        type=pathlib.Path,
        default=CSV_CURVA_CALIB_EE_2024,
        help="Caminho para curva_calibracao_2024_euclid_exp.csv",
    )
    parser.add_argument(
        "--saida-csv",
        type=pathlib.Path,
        default=SAIDA_CSV,
        help="Caminho para calibracao_incerteza_euclid_exp.csv",
    )
    parser.add_argument(
        "--saida-prov",
        type=pathlib.Path,
        default=SAIDA_PROV,
        help="Caminho para calibracao_incerteza_euclid_exp.prov.json",
    )
    args = parser.parse_args()

    return executar(
        caminho_benchmark=args.caminho_benchmark,
        caminho_metricas=args.caminho_metricas,
        caminho_cob_2024=args.caminho_cob_2024,
        caminho_cob_2025=args.caminho_cob_2025,
        caminho_calib_loocv_2024=args.caminho_calib_loocv,
        caminho_curva_calib_ee_2024=args.caminho_curva_calib_ee,
        saida_csv=args.saida_csv,
        saida_prov=args.saida_prov,
    )


if __name__ == "__main__":
    sys.exit(main())
