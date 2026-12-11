#!/usr/bin/env python3
"""Bootstrap por cluster de corredor para ME (2024 e 2025_nt).

Calcula ME e IC 95% do ME por bootstrap de cluster de corredor para os
modelos rede_exp e euclid_c2 nos anos 2024 e 2025_nt (esquemas Bloco Corredor
e LOOCV, retransformação media_lognormal).

Decisões 1 a 6 de PLAN.md (R25-01, parecer 25).
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from typing import Any, Sequence

# Raiz do repositório
ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Caminhos padrão na linhagem cl_dnit (Decisão 3)
RESULTADOS_CL_DNIT: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"
PADRAO_BENCHMARK_CSV: pathlib.Path = RESULTADOS_CL_DNIT / "kriging_benchmark_justo.csv"
PADRAO_METRICAS_CSV: pathlib.Path = RESULTADOS_CL_DNIT / "kriging_benchmark_justo_metricas.csv"
PADRAO_RESUMO_2024_CSV: pathlib.Path = RESULTADOS_CL_DNIT / "vies_criterio_b_resumo.csv"

PADRAO_SAIDA_CSV: pathlib.Path = RESULTADOS_CL_DNIT / "bootstrap_me_corredor.csv"
PADRAO_SAIDA_PROV: pathlib.Path = RESULTADOS_CL_DNIT / "bootstrap_me_corredor.prov.json"
SCRIPT: str = "bin/bootstrap_me_corredor.py"

# Importações de funções e constantes reutilizadas (Decisão 1)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    conjunto_pareado,
    ler_postos,
    obter_git_commit,
)
from bin.bootstrap_cluster_corredor import (
    R_BOOT,
    SEMENTE,
    agrupar_corredores,
    formatar_decimal,
    percentil,
)
from bin.vies_criterio_b import bootstrap_me

# Constantes analíticas do protocolo
RECORTE_PADRAO: str = "principal_ge240"
TIPO_PADRAO: str = "continua"
RETRANSFORMACAO_PADRAO: str = "media_lognormal"
METODO_IC: str = "percentil"
MODELOS: tuple[str, ...] = ("rede_exp", "euclid_c2")

# Ordem canônica das amostras: (ano_base, esquema, n_esperado, n_corredores_esperado)
AMOSTRAS: tuple[tuple[str, str, int, int], ...] = (
    ("2024", "bloco_corredor", 100, 9),
    ("2024", "loocv", 100, 9),
    ("2025_nt", "bloco_corredor", 94, 10),
    ("2025_nt", "loocv", 94, 10),
)

COLUNAS_CSV: list[str] = [
    "ano_base",
    "esquema",
    "retransformacao",
    "modelo",
    "n",
    "n_corredores",
    "me",
    "ic_inf_me",
    "ic_sup_me",
    "ic_contem_zero",
    "me_negativo",
    "esperado_resumo",
    "confere_resumo",
    "r_boot",
    "semente",
    "metodo_ic",
    "lastro_me",
    "lastro_ic_2024",
]


class HardGuardError(ValueError):
    """Violação de guarda dura de integridade ou protocolo (exit 3)."""
    pass


def processar_amostra(
    corredores: Sequence[Sequence[dict[str, Any]]],
    ano_base: str,
    esquema: str,
    r_boot: int = R_BOOT,
    semente: int = SEMENTE,
    modelos: Sequence[str] = MODELOS,
    retransformacao: str = RETRANSFORMACAO_PADRAO,
    metodo_ic: str = METODO_IC,
    lastros: dict[str, tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Calcula estatísticas de bootstrap e avalia conferência com resumo para uma amostra."""
    if not corredores:
        raise HardGuardError("Conjunto de corredores não pode ser vazio")

    combos: dict[str, tuple[str, str]] = {
        mod: (f"vmda_{mod}", "vmda_medido") for mod in modelos
    }
    stats = bootstrap_me(corredores, combos=combos, r_boot=r_boot, semente=semente)

    postos = [p for c in corredores for p in c]
    n = len(postos)
    n_corredores = len(corredores)

    linhas: list[dict[str, str]] = []
    for mod in modelos:
        col_pred = f"vmda_{mod}"
        me = sum(float(p[col_pred]) - float(p["vmda_medido"]) for p in postos) / n
        st = stats[mod]
        inf = float(st["ic_inf_me"])
        sup = float(st["ic_sup_me"])
        cz = "sim" if inf <= 0.0 <= sup else "nao"
        me_neg = "sim" if me < 0.0 else "nao"

        if esquema == "bloco_corredor":
            esperado = "negativo_sem_zero"
            confere = 1 if (me < 0.0 and cz == "nao") else 0
        elif esquema == "loocv":
            esperado = "contem_zero"
            confere = 1 if cz == "sim" else 0
        else:
            esperado = "desconhecido"
            confere = 0

        lastro_me_val = ""
        lastro_ic_val = ""
        if lastros and mod in lastros:
            lastro_me_val, lastro_ic_val = lastros[mod]

        linhas.append({
            "ano_base": str(ano_base),
            "esquema": str(esquema),
            "retransformacao": str(retransformacao),
            "modelo": str(mod),
            "n": str(n),
            "n_corredores": str(n_corredores),
            "me": formatar_decimal(me, 2),
            "ic_inf_me": formatar_decimal(inf, 2),
            "ic_sup_me": formatar_decimal(sup, 2),
            "ic_contem_zero": cz,
            "me_negativo": me_neg,
            "esperado_resumo": esperado,
            "confere_resumo": str(confere),
            "r_boot": str(r_boot),
            "semente": str(semente),
            "metodo_ic": str(metodo_ic),
            "lastro_me": lastro_me_val,
            "lastro_ic_2024": lastro_ic_val,
        })

    return linhas


def executar(
    caminho_benchmark: pathlib.Path = PADRAO_BENCHMARK_CSV,
    caminho_metricas: pathlib.Path = PADRAO_METRICAS_CSV,
    caminho_resumo_2024: pathlib.Path = PADRAO_RESUMO_2024_CSV,
    saida_csv: pathlib.Path = PADRAO_SAIDA_CSV,
    saida_prov: pathlib.Path = PADRAO_SAIDA_PROV,
    r_boot: int = R_BOOT,
    semente: int = SEMENTE,
) -> tuple[pathlib.Path, pathlib.Path, list[dict[str, str]]]:
    """Executa a apuração completa, valida guardas duras e gera CSV + .prov.json."""
    if not caminho_benchmark.exists():
        raise HardGuardError(f"Arquivo de benchmark inexistente: {caminho_benchmark}")
    if not caminho_metricas.exists():
        raise HardGuardError(f"Arquivo de métricas inexistente: {caminho_metricas}")
    if not caminho_resumo_2024.exists():
        raise HardGuardError(f"Arquivo de resumo 2024 inexistente: {caminho_resumo_2024}")

    # Guarda dura: conferência de sha256 contra .prov.json da entrada
    conferir_sha256_prov(caminho_benchmark)

    # Carrega métricas para lastro e conferência dura de ME (cabeçalho=1, linhas de dados iniciam em 2)
    with open(caminho_metricas, encoding="utf-8") as f:
        linhas_metricas_raw = [
            (idx, row) for idx, row in enumerate(csv.DictReader(f), 2)
        ]

    # Carrega resumo de 2024 para gate de protocolo e lastro (cabeçalho=1, linhas de dados iniciam em 2)
    with open(caminho_resumo_2024, encoding="utf-8") as f:
        linhas_resumo_raw = [
            (idx, row) for idx, row in enumerate(csv.DictReader(f), 2)
        ]

    caminho_rel_metricas = caminho_relativo_ao_repo(caminho_metricas)
    caminho_rel_resumo = caminho_relativo_ao_repo(caminho_resumo_2024)

    todas_linhas: list[dict[str, str]] = []

    for ano_b, esq, n_esperado, n_corr_esperado in AMOSTRAS:
        postos_ano = ler_postos(
            caminho_benchmark,
            recorte=RECORTE_PADRAO,
            ano_base=ano_b,
            tipo=TIPO_PADRAO,
        )
        postos_esq = [r for r in postos_ano if r.get("esquema") == esq]
        pareados = conjunto_pareado(postos_esq)

        # Guarda dura: n observado
        if len(pareados) != n_esperado:
            raise HardGuardError(
                f"Guarda Decisão 4 violada: esperado n={n_esperado} para {ano_b} {esq}, obtido {len(pareados)}"
            )

        corredores = agrupar_corredores(pareados)
        # Guarda dura: n_corredores observado
        if len(corredores) != n_corr_esperado:
            raise HardGuardError(
                f"Guarda Decisão 4 violada: esperado n_corredores={n_corr_esperado} para {ano_b} {esq}, obtido {len(corredores)}"
            )

        # Monta mapeamento de lastro e confere ME recalculado contra metricas
        lastros_amostra: dict[str, tuple[str, str]] = {}
        for mod in MODELOS:
            me_calc = sum(float(p[f"vmda_{mod}"]) - float(p["vmda_medido"]) for p in pareados) / len(pareados)
            me_calc_str = formatar_decimal(me_calc, 2)

            # Localiza em kriging_benchmark_justo_metricas.csv
            match_metricas = [
                (idx, row)
                for idx, row in linhas_metricas_raw
                if row.get("ano_base") == ano_b
                and row.get("recorte") == RECORTE_PADRAO
                and row.get("esquema") == esq
                and row.get("tipo") == TIPO_PADRAO
                and row.get("bloco_oficial") == "todos"
                and row.get("modelo") == mod
                and not row.get("comparador")
            ]
            if not match_metricas:
                raise HardGuardError(
                    f"Lastro métricas não encontrado para {ano_b} {esq} {mod} em {caminho_metricas}"
                )
            idx_m, row_m = match_metricas[0]
            lastro_me = f"{caminho_rel_metricas}:{idx_m}"

            # Guarda dura: ME recalculado confere com metricas
            me_pub = row_m.get("me", "")
            if me_calc_str != me_pub:
                raise HardGuardError(
                    f"Guarda Decisão 4 violada: ME recalculado {me_calc_str} diverge do publicado {me_pub} para {ano_b} {esq} {mod}"
                )

            # Localiza em vies_criterio_b_resumo.csv (apenas 2024)
            lastro_ic_2024 = ""
            if ano_b == "2024":
                match_resumo = [
                    (idx, row)
                    for idx, row in linhas_resumo_raw
                    if row.get("ano_base") == "2024"
                    and row.get("recorte") == RECORTE_PADRAO
                    and row.get("esquema") == esq
                    and row.get("retransformacao") == RETRANSFORMACAO_PADRAO
                    and row.get("modelo") == mod
                ]
                if not match_resumo:
                    raise HardGuardError(
                        f"Lastro resumo 2024 não encontrado para {ano_b} {esq} {mod} em {caminho_resumo_2024}"
                    )
                idx_r, _ = match_resumo[0]
                lastro_ic_2024 = f"{caminho_rel_resumo}:{idx_r}"

            lastros_amostra[mod] = (lastro_me, lastro_ic_2024)

        linhas_amostra = processar_amostra(
            corredores,
            ano_base=ano_b,
            esquema=esq,
            r_boot=r_boot,
            semente=semente,
            modelos=MODELOS,
            retransformacao=RETRANSFORMACAO_PADRAO,
            metodo_ic=METODO_IC,
            lastros=lastros_amostra,
        )

        # Guarda dura: Gate de protocolo para 2024
        if ano_b == "2024":
            for lin in linhas_amostra:
                mod = lin["modelo"]
                match_resumo = [
                    row
                    for _, row in linhas_resumo_raw
                    if row.get("ano_base") == "2024"
                    and row.get("recorte") == RECORTE_PADRAO
                    and row.get("esquema") == esq
                    and row.get("retransformacao") == RETRANSFORMACAO_PADRAO
                    and row.get("modelo") == mod
                ]
                row_r = match_resumo[0]
                for campo in ("me", "ic_inf_me", "ic_sup_me"):
                    if lin[campo] != row_r.get(campo):
                        raise HardGuardError(
                            f"Gate de protocolo violado em 2024 {esq} {mod}: {campo} esperado {row_r.get(campo)}, obtido {lin[campo]}"
                        )

        todas_linhas.extend(linhas_amostra)

    if len(todas_linhas) != 8:
        raise HardGuardError(f"Esperadas 8 linhas na saída, obtidas {len(todas_linhas)}")

    # Gravação do CSV de saída
    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_CSV, lineterminator="\n")
        writer.writeheader()
        writer.writerows(todas_linhas)

    sha_csv = calcular_sha256(saida_csv)

    # Proveniência (.prov.json)
    commit = obter_git_commit()
    entradas = {
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": calcular_sha256(caminho_benchmark),
            "commit": commit,
        },
        "kriging_benchmark_justo_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_metricas),
            "sha256": calcular_sha256(caminho_metricas),
            "commit": commit,
        },
        "vies_criterio_b_resumo": {
            "caminho": caminho_relativo_ao_repo(caminho_resumo_2024),
            "sha256": calcular_sha256(caminho_resumo_2024),
            "commit": commit,
        },
    }

    constantes = {
        "r_boot": r_boot,
        "semente": semente,
        "metodo_ic": METODO_IC,
        "retransformacao": RETRANSFORMACAO_PADRAO,
        "recorte": RECORTE_PADRAO,
        "tipo": TIPO_PADRAO,
        "modelos": list(MODELOS),
        "anos_base": ["2024", "2025_nt"],
        "esquemas": ["bloco_corredor", "loocv"],
        "n_esperados": {
            "2024_bloco_corredor": 100,
            "2024_loocv": 100,
            "2025_nt_bloco_corredor": 94,
            "2025_nt_loocv": 94,
        },
        "n_corredores_esperados": {
            "2024_bloco_corredor": 9,
            "2024_loocv": 9,
            "2025_nt_bloco_corredor": 10,
            "2025_nt_loocv": 10,
        },
    }

    prov = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_prov, sha_csv),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(todas_linhas),
    }

    saida_prov.parent.mkdir(parents=True, exist_ok=True)
    saida_prov.write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Decisão 6: Divergência com resumo é achado, não erro
    divergencias = [lin for lin in todas_linhas if lin["confere_resumo"] == "0"]
    if divergencias:
        print(f"ACHADO: {len(divergencias)} linha(s) divergem da frase do resumo:")
        for div in divergencias:
            print(
                f"  - {div['ano_base']} {div['esquema']} {div['modelo']}: "
                f"ME={div['me']} IC=[{div['ic_inf_me']}; {div['ic_sup_me']}] "
                f"esperado={div['esperado_resumo']} obtido_zero={div['ic_contem_zero']}"
            )

    return saida_csv, saida_prov, todas_linhas


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap por cluster de corredor para ME (2024 e 2025_nt)."
    )
    parser.add_argument(
        "--benchmark-csv",
        type=pathlib.Path,
        default=PADRAO_BENCHMARK_CSV,
        help="Caminho do CSV de benchmark.",
    )
    parser.add_argument(
        "--metricas-csv",
        type=pathlib.Path,
        default=PADRAO_METRICAS_CSV,
        help="Caminho do CSV de métricas do benchmark.",
    )
    parser.add_argument(
        "--resumo-2024-csv",
        type=pathlib.Path,
        default=PADRAO_RESUMO_2024_CSV,
        help="Caminho do CSV de resumo do critério b.",
    )
    parser.add_argument(
        "--saida-csv",
        type=pathlib.Path,
        default=PADRAO_SAIDA_CSV,
        help="Caminho do CSV de saída.",
    )
    parser.add_argument(
        "--saida-prov",
        type=pathlib.Path,
        default=PADRAO_SAIDA_PROV,
        help="Caminho do prov.json de saída.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    saida_csv = args.saida_csv
    saida_prov = args.saida_prov
    if saida_csv != PADRAO_SAIDA_CSV and saida_prov == PADRAO_SAIDA_PROV:
        saida_prov = saida_csv.with_suffix(".prov.json")

    try:
        executar(
            caminho_benchmark=args.benchmark_csv,
            caminho_metricas=args.metricas_csv,
            caminho_resumo_2024=args.resumo_2024_csv,
            saida_csv=saida_csv,
            saida_prov=saida_prov,
        )
        return 0
    except HardGuardError as e:
        print(f"ERRO [exit 3]: {e}", file=sys.stderr)
        return 3
    except ValueError as e:
        print(f"ERRO [exit 3]: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
