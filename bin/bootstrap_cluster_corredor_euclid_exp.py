#!/usr/bin/env python3
"""Bootstrap por cluster de corredor do modelo euclid_exp (D30-03 / R31-01).

Calcula a tabela de bootstrap por cluster de corredor (ΔGEH e ΔRMSE)
e contraste com bootstrap por posto para rede_exp x euclid_exp
nas quatro configurações do benchmark PNCT/VMDa:
- Bloco Corredor 2024 (n=100 postos, 9 corredores);
- LOOCV 2024 (n=100 postos, 9 corredores);
- Bloco Corredor 2025_nt (n=94 postos, 10 corredores);
- LOOCV 2025_nt (n=94 postos, 10 corredores).

Decisões 1 a 3 e 6 do PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
import math
import pathlib
import random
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
CSV_BOOT_2024_ORIG: pathlib.Path = DIR_RESULTADOS / "bootstrap_cluster_corredor_2024.csv"
CSV_SUBSTITUICAO: pathlib.Path = DIR_RESULTADOS / "euclid_exp_substituicao.csv"

SAIDA_CSV: pathlib.Path = DIR_RESULTADOS / "bootstrap_cluster_corredor_euclid_exp.csv"
SAIDA_PROV: pathlib.Path = DIR_RESULTADOS / "bootstrap_cluster_corredor_euclid_exp.prov.json"
SCRIPT: str = "bin/bootstrap_cluster_corredor_euclid_exp.py"

# Importações de funções da base existente (Decisões 1 e 2)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    obter_git_commit,
)
from bin.bootstrap_cluster_corredor import (
    COLUNAS_BOOT,
    R_BOOT,
    SEMENTE,
    agrupar_corredores,
    formatar_decimal,
    percentil,
)
from bin.vies_criterio_b_euclid_exp import (
    selecionar_postos,
)

# Guardas duras de importação de constantes (Decisão 1)
if R_BOOT != 2000:
    raise ValueError(f"R_BOOT esperado 2000, obtido {R_BOOT}")
if SEMENTE != 20261021:
    raise ValueError(f"SEMENTE esperada 20261021, obtida {SEMENTE}")

RECORTE: str = "principal_ge240"
TIPO: str = "continua"
MODELO_A: str = "rede_exp"
MODELO_B: str = "euclid_exp"

# Formato de bootstrap_cluster_corredor_2024.csv mais coluna 'nota' no fim (Decisão 6)
COLUNAS_CSV: list[str] = list(COLUNAS_BOOT) + ["nota"]


def estatisticas(
    postos: Sequence[dict[str, Any]],
    modelo_a: str = MODELO_A,
    modelo_b: str = MODELO_B,
) -> tuple[float, float]:
    """Calcula estatísticas pontuais (delta_geh, delta_rmse) sobre um conjunto de postos.

    - delta_geh = média(geh_{modelo_a} - geh_{modelo_b}) por posto
    - delta_rmse = sqrt(mean(err_a^2)) - sqrt(mean(err_b^2)),
      com err = vmda_{modelo} - vmda_medido.
    """
    n = len(postos)
    if n == 0:
        raise ValueError("postos não pode ser vazio para cálculo de estatísticas")
    soma_d_geh = 0.0
    soma_err_a_sq = 0.0
    soma_err_b_sq = 0.0
    for p in postos:
        geh_a = float(p[f"geh_{modelo_a}"])
        geh_b = float(p[f"geh_{modelo_b}"])
        soma_d_geh += (geh_a - geh_b)

        vmda_med = float(p["vmda_medido"])
        vmda_a = float(p[f"vmda_{modelo_a}"])
        vmda_b = float(p[f"vmda_{modelo_b}"])
        err_a = vmda_a - vmda_med
        err_b = vmda_b - vmda_med
        soma_err_a_sq += err_a * err_a
        soma_err_b_sq += err_b * err_b

    d_geh = soma_d_geh / n
    rmse_a = math.sqrt(soma_err_a_sq / n)
    rmse_b = math.sqrt(soma_err_b_sq / n)
    d_rmse = rmse_a - rmse_b
    return d_geh, d_rmse


def bootstrap_cluster(
    corredores: Sequence[Sequence[dict[str, Any]]],
    modelo_a: str = MODELO_A,
    modelo_b: str = MODELO_B,
    r_boot: int = R_BOOT,
    semente: int = SEMENTE,
) -> tuple[list[float], list[float]]:
    """Gera réplicas de bootstrap por cluster de corredor (Decisões 1 e 3).

    Por réplica:
    - sorteia len(corredores) corredores com reposição via rng.choice;
    - junta todos os postos dos corredores sorteados;
    - calcula (delta_geh, delta_rmse) sobre os postos da réplica.
    Retorna (boot_geh, boot_rmse).
    """
    if not corredores:
        raise ValueError("corredores não pode ser vazio")
    rng = random.Random(semente)
    n_clusters = len(corredores)
    boot_geh: list[float] = []
    boot_rmse: list[float] = []
    for _ in range(r_boot):
        sorteados = [rng.choice(corredores) for _ in range(n_clusters)]
        postos_replica = [p for corr in sorteados for p in corr]
        dg, dr = estatisticas(postos_replica, modelo_a=modelo_a, modelo_b=modelo_b)
        boot_geh.append(dg)
        boot_rmse.append(dr)
    return boot_geh, boot_rmse


def executar_gate_3(
    postos_2024_bloco: list[dict[str, Any]],
    linhas_boot_2024_orig: Sequence[dict[str, Any]],
    linhas_substituicao: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Executa o gate (3) da Decisão 3.

    1) Reprodução estrita das 2 linhas 'corredor' de bootstrap_cluster_corredor_2024.csv
       (rede_exp x euclid_c2, 2024 bloco_corredor):
       delta_geh: -2.9598 [-4.4476; -0.8354]
       delta_rmse: -279.82 [-477.44; -129.07]
    2) Batimento do delta_rmse por corredor do Bloco 2024 para euclid_exp com
       euclid_exp_substituicao.csv (delta_rmse_corredor = -262.62 [-469.94; -106.58]).

    Se qualquer valor divergir: aborta com exit 3 e relata esperado x obtido.
    """
    corredores_2024 = agrupar_corredores(postos_2024_bloco)

    # 1. c2 reprodução
    pt_geh_c2, pt_rmse_c2 = estatisticas(postos_2024_bloco, modelo_a="rede_exp", modelo_b="euclid_c2")
    boot_geh_c2, boot_rmse_c2 = bootstrap_cluster(
        corredores_2024, modelo_a="rede_exp", modelo_b="euclid_c2", r_boot=R_BOOT, semente=SEMENTE
    )

    orig_geh = next(
        (
            r for r in linhas_boot_2024_orig
            if r.get("ano_base") == "2024"
            and r.get("esquema") == "bloco_corredor"
            and r.get("unidade_reamostragem") == "corredor"
            and r.get("metrica") == "delta_geh"
            and r.get("modelo_b") == "euclid_c2"
        ),
        None,
    )
    orig_rmse = next(
        (
            r for r in linhas_boot_2024_orig
            if r.get("ano_base") == "2024"
            and r.get("esquema") == "bloco_corredor"
            and r.get("unidade_reamostragem") == "corredor"
            and r.get("metrica") == "delta_rmse"
            and r.get("modelo_b") == "euclid_c2"
        ),
        None,
    )

    if orig_geh is None or orig_rmse is None:
        print("ERRO DURO: Linhas de referência de 2024 (c2) não encontradas em bootstrap_cluster_corredor_2024.csv", file=sys.stderr)
        sys.exit(3)

    obt_geh_c2 = {
        "delta": formatar_decimal(pt_geh_c2, 4),
        "ic95_inf": formatar_decimal(percentil(boot_geh_c2, 0.025), 4),
        "ic95_sup": formatar_decimal(percentil(boot_geh_c2, 0.975), 4),
    }
    esp_geh_c2 = {
        "delta": orig_geh["delta"],
        "ic95_inf": orig_geh["ic95_inf"],
        "ic95_sup": orig_geh["ic95_sup"],
    }
    if obt_geh_c2 != esp_geh_c2:
        print(
            f"ERRO DURO: Divergência no gate (3) - c2 delta_geh corredor 2024 bloco:\n"
            f"  Esperado: {esp_geh_c2}\n"
            f"  Obtido:   {obt_geh_c2}",
            file=sys.stderr,
        )
        sys.exit(3)

    obt_rmse_c2 = {
        "delta": formatar_decimal(pt_rmse_c2, 2),
        "ic95_inf": formatar_decimal(percentil(boot_rmse_c2, 0.025), 2),
        "ic95_sup": formatar_decimal(percentil(boot_rmse_c2, 0.975), 2),
    }
    esp_rmse_c2 = {
        "delta": orig_rmse["delta"],
        "ic95_inf": orig_rmse["ic95_inf"],
        "ic95_sup": orig_rmse["ic95_sup"],
    }
    if obt_rmse_c2 != esp_rmse_c2:
        print(
            f"ERRO DURO: Divergência no gate (3) - c2 delta_rmse corredor 2024 bloco:\n"
            f"  Esperado: {esp_rmse_c2}\n"
            f"  Obtido:   {obt_rmse_c2}",
            file=sys.stderr,
        )
        sys.exit(3)

    # 2. euclid_exp batimento com euclid_exp_substituicao.csv
    pt_geh_exp, pt_rmse_exp = estatisticas(postos_2024_bloco, modelo_a="rede_exp", modelo_b="euclid_exp")
    boot_geh_exp, boot_rmse_exp = bootstrap_cluster(
        corredores_2024, modelo_a="rede_exp", modelo_b="euclid_exp", r_boot=R_BOOT, semente=SEMENTE
    )

    subst_bloco_2024 = next(
        (
            r for r in linhas_substituicao
            if r.get("ano_base") == "2024"
            and r.get("esquema") == "bloco_corredor"
        ),
        None,
    )
    if subst_bloco_2024 is None:
        print("ERRO DURO: Linha de referência 2024 bloco_corredor não encontrada em euclid_exp_substituicao.csv", file=sys.stderr)
        sys.exit(3)

    obt_rmse_exp = {
        "delta": formatar_decimal(pt_rmse_exp, 2),
        "ic95_inf": formatar_decimal(percentil(boot_rmse_exp, 0.025), 2),
        "ic95_sup": formatar_decimal(percentil(boot_rmse_exp, 0.975), 2),
    }
    esp_rmse_exp = {
        "delta": subst_bloco_2024["delta_rmse_corredor"],
        "ic95_inf": subst_bloco_2024["ic_inf_rmse_corredor"],
        "ic95_sup": subst_bloco_2024["ic_sup_rmse_corredor"],
    }
    if obt_rmse_exp != esp_rmse_exp:
        print(
            f"ERRO DURO: Divergência no gate (3) - euclid_exp delta_rmse corredor 2024 bloco:\n"
            f"  Esperado (euclid_exp_substituicao.csv): {esp_rmse_exp}\n"
            f"  Obtido:                                 {obt_rmse_exp}",
            file=sys.stderr,
        )
        sys.exit(3)

    return {
        "aprovado": True,
        "detalhes": [
            {
                "teste": "c2_delta_geh_corredor_2024_bloco",
                "esperado": esp_geh_c2,
                "obtido": obt_geh_c2,
                "aprovado": True,
            },
            {
                "teste": "c2_delta_rmse_corredor_2024_bloco",
                "esperado": esp_rmse_c2,
                "obtido": obt_rmse_c2,
                "aprovado": True,
            },
            {
                "teste": "euclid_exp_delta_rmse_corredor_2024_bloco",
                "esperado": esp_rmse_exp,
                "obtido": obt_rmse_exp,
                "aprovado": True,
            },
        ],
    }


def executar(
    caminho_benchmark: pathlib.Path = CSV_BENCHMARK,
    caminho_metricas: pathlib.Path = CSV_METRICAS,
    caminho_boot_2024_orig: pathlib.Path = CSV_BOOT_2024_ORIG,
    caminho_substituicao: pathlib.Path = CSV_SUBSTITUICAO,
    saida_csv: pathlib.Path = SAIDA_CSV,
    saida_prov: pathlib.Path = SAIDA_PROV,
) -> int:
    """Executa o cálculo completo do bootstrap por cluster de corredor para euclid_exp."""
    # 1. Conferir SHA-256 das 4 entradas contra o .prov.json vizinho (Decisão 1)
    sha_benchmark = conferir_sha256_prov(caminho_benchmark)
    sha_metricas = conferir_sha256_prov(caminho_metricas)
    sha_boot_2024_orig = conferir_sha256_prov(caminho_boot_2024_orig)
    sha_substituicao = conferir_sha256_prov(caminho_substituicao)

    # 2. Ler entradas
    with open(caminho_benchmark, encoding="utf-8") as f:
        linhas_bench = list(csv.DictReader(f))
    with open(caminho_metricas, encoding="utf-8") as f:
        linhas_metr = list(csv.DictReader(f))
    with open(caminho_boot_2024_orig, encoding="utf-8") as f:
        linhas_boot_2024_orig = list(csv.DictReader(f))
    with open(caminho_substituicao, encoding="utf-8") as f:
        linhas_substituicao = list(csv.DictReader(f))

    # 3. Selecionar postos e validar contagens (Decisão 2)
    config_amostras = [
        ("2024", 100, 9),
        ("2025_nt", 94, 10),
    ]
    esquemas = ("bloco_corredor", "loocv")

    postos_particao: dict[tuple[str, str], list[dict[str, Any]]] = {}
    corredores_particao: dict[tuple[str, str], list[list[dict[str, Any]]]] = {}

    for ano, n_exp, n_corr_exp in config_amostras:
        for esq in esquemas:
            postos = selecionar_postos(linhas_bench, ano, esq)
            if len(postos) != n_exp:
                raise ValueError(
                    f"Guarda Decisão 2 violada: esperados {n_exp} postos para {ano} {esq}, obtido {len(postos)}"
                )
            corredores = agrupar_corredores(postos)
            if len(corredores) != n_corr_exp:
                raise ValueError(
                    f"Guarda Decisão 2 violada: esperados {n_corr_exp} corredores para {ano} {esq}, obtido {len(corredores)}"
                )
            postos_particao[(ano, esq)] = postos
            corredores_particao[(ano, esq)] = corredores

    # 4. Executar Gate 3 da Decisão 3
    resultado_gate_3 = executar_gate_3(
        postos_particao[("2024", "bloco_corredor")],
        linhas_boot_2024_orig,
        linhas_substituicao,
    )

    # 5. Gerar as 12 linhas canônicas (Decisão 6)
    linhas_saida: list[dict[str, Any]] = []

    for ano, n_exp, n_corr_exp in config_amostras:
        for esq in esquemas:
            postos = postos_particao[(ano, esq)]
            corrs = corredores_particao[(ano, esq)]

            pt_geh, pt_rmse = estatisticas(postos, modelo_a=MODELO_A, modelo_b=MODELO_B)
            boot_geh, boot_rmse = bootstrap_cluster(
                corrs, modelo_a=MODELO_A, modelo_b=MODELO_B, r_boot=R_BOOT, semente=SEMENTE
            )

            # Localizar linha em kriging_benchmark_justo_metricas.csv
            m_posto_candidatas = [
                m for m in linhas_metr
                if m.get("ano_base") == ano
                and m.get("esquema") == esq
                and m.get("recorte") == RECORTE
                and m.get("tipo") == TIPO
                and m.get("bloco_oficial") == "todos"
                and m.get("modelo") == MODELO_A
                and m.get("comparador") == MODELO_B
            ]
            if len(m_posto_candidatas) != 1:
                raise ValueError(
                    f"Linha de métricas de posto não encontrada ou ambígua para {ano} {esq} {MODELO_A} x {MODELO_B}"
                )
            m_posto = m_posto_candidatas[0]

            # Valida que delta_geh pontual bate exatamente com a métrica de posto
            d_geh_str = formatar_decimal(pt_geh, 4)
            if d_geh_str != m_posto["delta_geh"]:
                raise ValueError(
                    f"delta_geh pontual ({d_geh_str}) diverge do publicado em métricas ({m_posto['delta_geh']}) para {ano} {esq}"
                )

            # Valida delta_rmse pontual contra diferença de RMSE publicado
            m_rede = [
                m for m in linhas_metr
                if m.get("ano_base") == ano
                and m.get("esquema") == esq
                and m.get("recorte") == RECORTE
                and m.get("tipo") == TIPO
                and m.get("bloco_oficial") == "todos"
                and m.get("modelo") == MODELO_A
                and m.get("comparador") == ""
            ][0]
            m_ee = [
                m for m in linhas_metr
                if m.get("ano_base") == ano
                and m.get("esquema") == esq
                and m.get("recorte") == RECORTE
                and m.get("tipo") == TIPO
                and m.get("bloco_oficial") == "todos"
                and m.get("modelo") == MODELO_B
                and m.get("comparador") == ""
            ][0]
            diff_rmse_pub = Decimal(m_rede["rmse"]) - Decimal(m_ee["rmse"])
            calc_rmse_dec = Decimal(formatar_decimal(pt_rmse, 2))
            if abs(calc_rmse_dec - diff_rmse_pub) > Decimal("0.01"):
                raise ValueError(
                    f"delta_rmse pontual ({calc_rmse_dec}) diverge do publicado ({diff_rmse_pub}) para {ano} {esq}"
                )

            # 1. Linha delta_geh por corredor
            linhas_saida.append({
                "ano_base": ano,
                "esquema": esq,
                "recorte": RECORTE,
                "tipo": TIPO,
                "modelo_a": MODELO_A,
                "modelo_b": MODELO_B,
                "metrica": "delta_geh",
                "delta": d_geh_str,
                "ic95_inf": formatar_decimal(percentil(boot_geh, 0.025), 4),
                "ic95_sup": formatar_decimal(percentil(boot_geh, 0.975), 4),
                "unidade_reamostragem": "corredor",
                "n_postos": str(len(postos)),
                "n_unidades": str(len(corrs)),
                "r_boot": str(R_BOOT),
                "semente": str(SEMENTE),
                "metodo_ic": "percentil",
                "fonte": "bootstrap_cluster_corredor_euclid_exp.py",
                "nota": "",
            })

            # 2. Linha delta_rmse por corredor
            nota_rmse = (
                "semente_difere_de_euclid_exp_substituicao_20261019"
                if (ano == "2025_nt" and esq == "bloco_corredor")
                else ""
            )
            linhas_saida.append({
                "ano_base": ano,
                "esquema": esq,
                "recorte": RECORTE,
                "tipo": TIPO,
                "modelo_a": MODELO_A,
                "modelo_b": MODELO_B,
                "metrica": "delta_rmse",
                "delta": formatar_decimal(pt_rmse, 2),
                "ic95_inf": formatar_decimal(percentil(boot_rmse, 0.025), 2),
                "ic95_sup": formatar_decimal(percentil(boot_rmse, 0.975), 2),
                "unidade_reamostragem": "corredor",
                "n_postos": str(len(postos)),
                "n_unidades": str(len(corrs)),
                "r_boot": str(R_BOOT),
                "semente": str(SEMENTE),
                "metodo_ic": "percentil",
                "fonte": "bootstrap_cluster_corredor_euclid_exp.py",
                "nota": nota_rmse,
            })

            # 3. Linha delta_geh por posto copiado de _metricas
            linhas_saida.append({
                "ano_base": ano,
                "esquema": esq,
                "recorte": RECORTE,
                "tipo": TIPO,
                "modelo_a": MODELO_A,
                "modelo_b": MODELO_B,
                "metrica": "delta_geh",
                "delta": m_posto["delta_geh"],
                "ic95_inf": m_posto["ic_inf"],
                "ic95_sup": m_posto["ic_sup"],
                "unidade_reamostragem": "posto",
                "n_postos": str(len(postos)),
                "n_unidades": str(len(postos)),
                "r_boot": str(R_BOOT),
                "semente": str(SEMENTE),
                "metodo_ic": "percentil",
                "fonte": "kriging_benchmark_justo_metricas.csv",
                "nota": "",
            })

    if len(linhas_saida) != 12:
        raise ValueError(f"Esperadas exatamente 12 linhas de saída, obtido {len(linhas_saida)}")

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
        "bootstrap_cluster_corredor_2024": {
            "caminho": caminho_relativo_ao_repo(caminho_boot_2024_orig),
            "sha256": sha_boot_2024_orig,
            "commit": commit,
        },
        "euclid_exp_substituicao": {
            "caminho": caminho_relativo_ao_repo(caminho_substituicao),
            "sha256": sha_substituicao,
            "commit": commit,
        },
    }

    constantes_prov = {
        "recorte": RECORTE,
        "tipo": TIPO,
        "modelo_a": MODELO_A,
        "modelo_b": MODELO_B,
        "r_boot": R_BOOT,
        "semente": SEMENTE,
        "metodo_ic": "percentil",
        "anos_base": [a for a, _, _ in config_amostras],
        "esquemas": list(esquemas),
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
            "gate_3_reproducao_c2_e_substituicao": resultado_gate_3,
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
        "--caminho-boot-2024-orig",
        type=pathlib.Path,
        default=CSV_BOOT_2024_ORIG,
        help="Caminho para bootstrap_cluster_corredor_2024.csv",
    )
    parser.add_argument(
        "--caminho-substituicao",
        type=pathlib.Path,
        default=CSV_SUBSTITUICAO,
        help="Caminho para euclid_exp_substituicao.csv",
    )
    parser.add_argument(
        "--saida-csv",
        type=pathlib.Path,
        default=SAIDA_CSV,
        help="Caminho para bootstrap_cluster_corredor_euclid_exp.csv",
    )
    parser.add_argument(
        "--saida-prov",
        type=pathlib.Path,
        default=SAIDA_PROV,
        help="Caminho para bootstrap_cluster_corredor_euclid_exp.prov.json",
    )
    args = parser.parse_args()

    return executar(
        caminho_benchmark=args.caminho_benchmark,
        caminho_metricas=args.caminho_metricas,
        caminho_boot_2024_orig=args.caminho_boot_2024_orig,
        caminho_substituicao=args.caminho_substituicao,
        saida_csv=args.saida_csv,
        saida_prov=args.saida_prov,
    )


if __name__ == "__main__":
    sys.exit(main())
