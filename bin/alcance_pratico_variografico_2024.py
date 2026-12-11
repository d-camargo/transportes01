#!/usr/bin/env python3
"""Semântica do alcance e alcance prático/razão pepita-patamar por dobra (2024, cl_dnit).

R26-01 item 3 (parecer 26), trabalho revista-transportes-anpet.
Decisões 1 a 6 de PLAN.md.

Lê:
- bases/pnct-vmda/resultados/cl_dnit/kriging_benchmark_justo_variogramas.csv
- bases/pnct-vmda/resultados/cl_dnit/parametros_variograficos_resumo.csv
- bases/pnct-vmda/resultados/cl_dnit/semivariogramas_2024_parametros.csv
com SHA-256 conferido contra seus respectivos .prov.json vizinhos (Decisões 2 e 5).

Gera:
- bases/pnct-vmda/resultados/cl_dnit/alcance_pratico_variografico_2024.csv (+ .prov.json)

Roda exclusivamente com a biblioteca padrão (stdlib-only).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import json
import pathlib
import statistics
import sys
from typing import Any, Sequence

# Raiz do repositório
ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Funções utilitárias reaproveitadas de baseline_media_global (Decisão 1)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    obter_git_commit,
)
from bin.pnct_caminhos import n_postos_funil

# Constantes analíticas e escopo (Decisões 2, 3 e 6)
ANO_BASE: str = "2024"
RECORTE: str = "principal_ge240"
SEMANTICA_ALCANCE: str = "alcance_pratico"
FATOR_PARA_PRATICO: int = 1
ESQUEMAS: tuple[str, ...] = ("loocv", "bloco_corredor")
MODELOS: tuple[str, ...] = ("rede_exp", "euclid_exp", "euclid_c2")
N_DOBRAS_ESPERADAS: dict[str, int] = {"loocv": 100, "bloco_corredor": 9}
FAMILIAS_VALIDAS: tuple[str, ...] = ("exponencial", "esferico")
BASE_AJUSTE_DOBRA: str = "pool_treino_primaria"
BASE_AJUSTE_GLOBAL: str = "postos_100"
SCRIPT: str = "bin/alcance_pratico_variografico_2024.py"

# Caminhos padrão da linhagem cl_dnit
RESULTADOS_CL_DNIT: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"
PADRAO_VARIOGRAMAS_CSV: pathlib.Path = RESULTADOS_CL_DNIT / "kriging_benchmark_justo_variogramas.csv"
PADRAO_RESUMO_CSV: pathlib.Path = RESULTADOS_CL_DNIT / "parametros_variograficos_resumo.csv"
PADRAO_SEMIVARIOGRAMAS_CSV: pathlib.Path = RESULTADOS_CL_DNIT / "semivariogramas_2024_parametros.csv"

PADRAO_SAIDA_CSV: pathlib.Path = RESULTADOS_CL_DNIT / "alcance_pratico_variografico_2024.csv"
PADRAO_SAIDA_PROV: pathlib.Path = RESULTADOS_CL_DNIT / "alcance_pratico_variografico_2024.prov.json"

COLUNAS_CSV: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "modelo",
    "n_dobras",
    "familias",
    "semantica_alcance",
    "fator_para_pratico",
    "n_treino_mediana",
    "alcance_pratico_mediana_km",
    "alcance_pratico_min_km",
    "alcance_pratico_max_km",
    "razao_pepita_patamar_mediana",
    "razao_pepita_patamar_min",
    "razao_pepita_patamar_max",
    "base_ajuste_dobra",
    "global_alcance_pratico_km",
    "global_razao_pepita_patamar",
    "global_n_treino",
    "base_ajuste_global",
    "razao_alcance_dobra_sobre_global",
]


class HardGuardError(ValueError):
    """Violação de guarda dura de integridade ou protocolo (exit 3)."""
    pass


def conferir_sha256_prov(caminho_csv: pathlib.Path) -> tuple[str, str]:
    """Calcula SHA-256 do arquivo e confere contra o .prov.json vizinho obrigatório.

    Retorna (sha256_calculado, commit_do_prov).
    Levanta HardGuardError se o .prov.json não existir ou se o hash divergir.
    """
    if not caminho_csv.exists():
        raise HardGuardError(f"Arquivo CSV não encontrado: {caminho_csv}")

    caminho_prov = caminho_csv.with_suffix(".prov.json")
    if not caminho_prov.exists():
        raise HardGuardError(f"Arquivo .prov.json vizinho não encontrado: {caminho_prov}")

    sha_calc = calcular_sha256(caminho_csv)
    try:
        prov = json.loads(caminho_prov.read_text(encoding="utf-8"))
    except Exception as e:
        raise HardGuardError(f"Falha ao ler JSON de proveniência {caminho_prov}: {e}")

    sha_prov = prov.get("csv_sha256") or prov.get("sha256")
    if not sha_prov or sha_calc != sha_prov:
        raise HardGuardError(
            f"SHA-256 divergente em {caminho_csv.name}!\n"
            f"  Esperado (.prov.json): {sha_prov}\n"
            f"  Calculado no arquivo:  {sha_calc}"
        )
    commit = str(prov.get("commit", ""))
    return sha_calc, commit


def calcular_estatisticas_grupo(rows_grupo: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Calcula estatísticas agregadas de um grupo (esquema, modelo) com todas as famílias juntas.

    Aplica as validações da Decisão 4 e 5:
    - motivo vazio
    - famílias válidas
    - campos pepita, patamar, alcance, n_treino numéricos e estritamente válidos
    - razão pepita/patamar calculada dobra a dobra e só depois a mediana
    """
    if not rows_grupo:
        raise HardGuardError("Grupo vazio recebido para cálculo")

    counts = Counter(r.get("familia") for r in rows_grupo)
    for fam in counts:
        if fam not in FAMILIAS_VALIDAS:
            raise HardGuardError(f"Família inválida ou não reconhecida: '{fam}'")

    partes_familias = [f"{fam}:{counts[fam]}" for fam in FAMILIAS_VALIDAS if counts[fam] > 0]
    familias_str = ";".join(partes_familias)

    n_treinos: list[Decimal] = []
    alcances_m: list[Decimal] = []
    razoes_pepita_patamar: list[Decimal] = []

    for r in rows_grupo:
        motivo = str(r.get("motivo") or "").strip()
        if motivo:
            raise HardGuardError(
                f"Linha com motivo preenchido ('{motivo}') na dobra '{r.get('dobra')}', "
                f"modelo '{r.get('modelo')}': falha de ajuste não é permitida"
            )

        for campo in ("pepita", "patamar", "alcance", "n_treino"):
            val_str = str(r.get(campo) or "").strip()
            if not val_str:
                raise HardGuardError(
                    f"Campo obrigatório '{campo}' vazio na dobra '{r.get('dobra')}', modelo '{r.get('modelo')}'"
                )

        try:
            pepita = Decimal(str(r["pepita"]))
            patamar = Decimal(str(r["patamar"]))
            alcance = Decimal(str(r["alcance"]))
            n_tr = Decimal(str(r["n_treino"]))
        except Exception as e:
            raise HardGuardError(
                f"Valor não numérico na dobra '{r.get('dobra')}', modelo '{r.get('modelo')}': {e}"
            )

        if pepita < 0:
            raise HardGuardError(f"pepita < 0 ({pepita}) na dobra '{r.get('dobra')}'")
        if patamar <= 0:
            raise HardGuardError(f"patamar <= 0 ({patamar}) na dobra '{r.get('dobra')}'")
        if patamar < pepita:
            raise HardGuardError(
                f"patamar < pepita ({patamar} < {pepita}) na dobra '{r.get('dobra')}'"
            )
        if alcance <= 0:
            raise HardGuardError(f"alcance <= 0 ({alcance}) na dobra '{r.get('dobra')}'")

        n_treinos.append(n_tr)
        alcances_m.append(alcance)
        razoes_pepita_patamar.append(pepita / patamar)

    # Mediana do n_treino
    med_nt = statistics.median(n_treinos)
    n_treino_mediana_str = str(int(med_nt)) if med_nt == med_nt.to_integral_value() else str(med_nt)

    # Alcance prático em km (alcance_m / 1000)
    med_alc_m = statistics.median(alcances_m)
    med_alc_km = (med_alc_m / Decimal("1000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    min_alc_km = (min(alcances_m) / Decimal("1000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    max_alc_km = (max(alcances_m) / Decimal("1000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    # Razão pepita/patamar dobra a dobra e depois a mediana/min/max
    med_razao = statistics.median(razoes_pepita_patamar).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    min_razao = min(razoes_pepita_patamar).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    max_razao = max(razoes_pepita_patamar).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

    return {
        "n_dobras": len(rows_grupo),
        "familias": familias_str,
        "n_treino_mediana": n_treino_mediana_str,
        "alcance_pratico_mediana_km": str(med_alc_km),
        "alcance_pratico_min_km": str(min_alc_km),
        "alcance_pratico_max_km": str(max_alc_km),
        "razao_pepita_patamar_mediana": str(med_razao),
        "razao_pepita_patamar_min": str(min_razao),
        "razao_pepita_patamar_max": str(max_razao),
    }


def processar_dados(
    caminho_variogramas: pathlib.Path = PADRAO_VARIOGRAMAS_CSV,
    caminho_resumo: pathlib.Path = PADRAO_RESUMO_CSV,
    caminho_semivariogramas: pathlib.Path = PADRAO_SEMIVARIOGRAMAS_CSV,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    """Processa e valida os dados de entrada, retornando as 6 linhas agregadas e metadados de proveniência."""
    # 1. Conferência estrita do SHA-256 das 3 entradas contra seus .prov.json vizinhos
    sha_var, commit_var = conferir_sha256_prov(caminho_variogramas)
    sha_res, commit_res = conferir_sha256_prov(caminho_resumo)
    sha_semi, commit_semi = conferir_sha256_prov(caminho_semivariogramas)

    # 2. Guarda dura: n_postos_funil cl_dnit 2024 principal_ge240 == 100
    n_postos_global = n_postos_funil("2024", "ramo_principal_ge240", "cl_dnit")
    if n_postos_global != 100:
        raise HardGuardError(
            f"Guarda Decisão 5 violada: n_postos_funil cl_dnit esperado 100, obtido {n_postos_global}"
        )

    # 3. Carrega arquivos
    with open(caminho_variogramas, encoding="utf-8") as f:
        linhas_var_raw = list(csv.DictReader(f))

    with open(caminho_resumo, encoding="utf-8") as f:
        linhas_resumo_raw = list(csv.DictReader(f))

    with open(caminho_semivariogramas, encoding="utf-8") as f:
        linhas_semi_raw = list(csv.DictReader(f))

    # Filtra variogramas para o escopo
    linhas_var_escopo = [
        r
        for r in linhas_var_raw
        if r.get("ano_base") == ANO_BASE and r.get("recorte") == RECORTE
    ]

    linhas_saida: list[dict[str, str]] = []

    # 4. Agregação nas 6 combinações canônicas: esquema x modelo
    for esq in ESQUEMAS:
        n_esperado = N_DOBRAS_ESPERADAS[esq]
        for mod in MODELOS:
            sub = [
                r
                for r in linhas_var_escopo
                if r.get("esquema") == esq and r.get("modelo") == mod
            ]

            # Guarda dura: número de dobras
            if len(sub) != n_esperado:
                raise HardGuardError(
                    f"Número de dobras para ({esq}, {mod}) ({len(sub)}) diverge do esperado ({n_esperado})"
                )

            dobras_unicas = set(r.get("dobra") for r in sub)
            if len(dobras_unicas) != n_esperado:
                raise HardGuardError(
                    f"Dobras duplicadas detectadas em ({esq}, {mod}): {len(dobras_unicas)} distintas de {n_esperado}"
                )

            stats = calcular_estatisticas_grupo(sub)

            # Gate de identidade de campo (Decisão 5):
            # Para rede_exp e euclid_exp (ambos esquemas) e euclid_c2 (loocv),
            # o alcance em km recalculado DEVE ser idêntico caractere a caractere ao de parametros_variograficos_resumo.csv
            deve_conferir_resumo = (mod in ("rede_exp", "euclid_exp")) or (esq == "loocv" and mod == "euclid_c2")
            if deve_conferir_resumo:
                match_resumo = [
                    r
                    for r in linhas_resumo_raw
                    if r.get("ano_base") == ANO_BASE
                    and r.get("recorte") == RECORTE
                    and r.get("esquema") == esq
                    and r.get("modelo") == mod
                    and r.get("familia") == "exponencial"
                ]
                if not match_resumo:
                    raise HardGuardError(
                        f"Linha de resumo correspondente não encontrada para ({esq}, {mod}, exponencial) em {caminho_resumo.name}"
                    )
                r_res = match_resumo[0]
                if stats["alcance_pratico_mediana_km"] != r_res.get("alcance_mediana_km"):
                    raise HardGuardError(
                        f"Gate de identidade violado para ({esq}, {mod}): "
                        f"alcance_pratico_mediana_km={stats['alcance_pratico_mediana_km']} != "
                        f"alcance_mediana_km={r_res.get('alcance_mediana_km')}"
                    )
                if stats["alcance_pratico_min_km"] != r_res.get("alcance_min_km"):
                    raise HardGuardError(
                        f"Gate de identidade violado para ({esq}, {mod}): "
                        f"alcance_pratico_min_km={stats['alcance_pratico_min_km']} != "
                        f"alcance_min_km={r_res.get('alcance_min_km')}"
                    )
                if stats["alcance_pratico_max_km"] != r_res.get("alcance_max_km"):
                    raise HardGuardError(
                        f"Gate de identidade violado para ({esq}, {mod}): "
                        f"alcance_pratico_max_km={stats['alcance_pratico_max_km']} != "
                        f"alcance_max_km={r_res.get('alcance_max_km')}"
                    )

            # Global columns (Decisão 6)
            if mod in ("rede_exp", "euclid_exp"):
                match_semi = [r for r in linhas_semi_raw if r.get("modelo") == mod]
                if not match_semi:
                    raise HardGuardError(
                        f"Modelo '{mod}' não encontrado em {caminho_semivariogramas.name}"
                    )
                r_semi = match_semi[0]
                glob_alc_km = str(
                    Decimal(str(r_semi["alcance_km"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                )
                glob_razao = str(
                    Decimal(str(r_semi["razao_pepita_patamar"])).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
                )
                glob_n_treino = str(n_postos_global)
                base_ajuste_global = BASE_AJUSTE_GLOBAL
                razao_dobra_global = str(
                    (Decimal(stats["alcance_pratico_mediana_km"]) / Decimal(glob_alc_km)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                )
            else:
                # euclid_c2 não possui ajuste global
                glob_alc_km = ""
                glob_razao = ""
                glob_n_treino = ""
                base_ajuste_global = ""
                razao_dobra_global = ""

            linha_saida = {
                "ano_base": ANO_BASE,
                "recorte": RECORTE,
                "esquema": esq,
                "modelo": mod,
                "n_dobras": str(stats["n_dobras"]),
                "familias": str(stats["familias"]),
                "semantica_alcance": SEMANTICA_ALCANCE,
                "fator_para_pratico": str(FATOR_PARA_PRATICO),
                "n_treino_mediana": str(stats["n_treino_mediana"]),
                "alcance_pratico_mediana_km": str(stats["alcance_pratico_mediana_km"]),
                "alcance_pratico_min_km": str(stats["alcance_pratico_min_km"]),
                "alcance_pratico_max_km": str(stats["alcance_pratico_max_km"]),
                "razao_pepita_patamar_mediana": str(stats["razao_pepita_patamar_mediana"]),
                "razao_pepita_patamar_min": str(stats["razao_pepita_patamar_min"]),
                "razao_pepita_patamar_max": str(stats["razao_pepita_patamar_max"]),
                "base_ajuste_dobra": BASE_AJUSTE_DOBRA,
                "global_alcance_pratico_km": glob_alc_km,
                "global_razao_pepita_patamar": glob_razao,
                "global_n_treino": glob_n_treino,
                "base_ajuste_global": base_ajuste_global,
                "razao_alcance_dobra_sobre_global": razao_dobra_global,
            }
            linhas_saida.append(linha_saida)

    metadados_entradas = {
        "kriging_benchmark_justo_variogramas": {
            "caminho": caminho_relativo_ao_repo(caminho_variogramas),
            "sha256": sha_var,
            "commit": commit_var,
        },
        "parametros_variograficos_resumo": {
            "caminho": caminho_relativo_ao_repo(caminho_resumo),
            "sha256": sha_res,
            "commit": commit_res,
        },
        "semivariogramas_2024_parametros": {
            "caminho": caminho_relativo_ao_repo(caminho_semivariogramas),
            "sha256": sha_semi,
            "commit": commit_semi,
        },
    }

    return linhas_saida, metadados_entradas


def gravar_csv_e_prov(
    saida_csv: pathlib.Path,
    saida_prov: pathlib.Path,
    linhas: list[dict[str, str]],
    metadados_entradas: dict[str, dict[str, str]],
) -> str:
    """Grava o CSV e seu .prov.json vizinho."""
    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_CSV, lineterminator="\n")
        writer.writeheader()
        for r in linhas:
            writer.writerow(r)

    sha_csv = calcular_sha256(saida_csv)
    commit_atual = obter_git_commit()

    constantes_prov = {
        "ano_base": ANO_BASE,
        "recorte": RECORTE,
        "semantica_alcance": SEMANTICA_ALCANCE,
        "fator_para_pratico": FATOR_PARA_PRATICO,
        "esquemas": list(ESQUEMAS),
        "modelos": list(MODELOS),
        "n_dobras_esperadas": N_DOBRAS_ESPERADAS,
        "base_ajuste_dobra": BASE_AJUSTE_DOBRA,
        "base_ajuste_global": BASE_AJUSTE_GLOBAL,
        "n_postos_funil_2024_cl_dnit": n_postos_funil("2024", "ramo_principal_ge240", "cl_dnit"),
    }

    prov = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_prov, sha_csv),
        "commit": commit_atual,
        "entradas": metadados_entradas,
        "constantes": constantes_prov,
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas),
    }

    saida_prov.parent.mkdir(parents=True, exist_ok=True)
    saida_prov.write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return sha_csv


def executar(
    caminho_variogramas: pathlib.Path = PADRAO_VARIOGRAMAS_CSV,
    caminho_resumo: pathlib.Path = PADRAO_RESUMO_CSV,
    caminho_semivariogramas: pathlib.Path = PADRAO_SEMIVARIOGRAMAS_CSV,
    saida_csv: pathlib.Path = PADRAO_SAIDA_CSV,
    saida_prov: pathlib.Path = PADRAO_SAIDA_PROV,
) -> tuple[pathlib.Path, pathlib.Path, list[dict[str, str]]]:
    """Executa a apuração e gravação das estatísticas de alcance prático e razão."""
    linhas, metadados_entradas = processar_dados(
        caminho_variogramas=caminho_variogramas,
        caminho_resumo=caminho_resumo,
        caminho_semivariogramas=caminho_semivariogramas,
    )

    sha_csv = gravar_csv_e_prov(
        saida_csv=saida_csv,
        saida_prov=saida_prov,
        linhas=linhas,
        metadados_entradas=metadados_entradas,
    )

    # Exibição do relatório (relatório ao sci-team)
    print("=" * 105)
    print("Relatório R26-01: Semântica do alcance e alcance prático/razão pepita-patamar por dobra (2024)")
    print("=" * 105)
    print(f"CSV gerado:  {caminho_relativo_ao_repo(saida_csv)} ({len(linhas)} linhas, sha256={sha_csv[:16]}...)")
    print(f"Prov gerado: {caminho_relativo_ao_repo(saida_prov)}")
    print()
    header_fmt = (
        f"{'esquema':<15} | {'modelo':<10} | {'n_dobras':<8} | {'familias':<23} | "
        f"{'n_tr_med':<8} | {'alcance_pratico_km (med [min - max])':<37} | {'razao_med':<9} | "
        f"{'glob_km':<9} | {'glob_raz':<8} | {'raz_dobra/glob':<14}"
    )
    print(header_fmt)
    print("-" * 155)
    for r in linhas:
        alcance_str = (
            f"{r['alcance_pratico_mediana_km']} "
            f"[{r['alcance_pratico_min_km']} - {r['alcance_pratico_max_km']}]"
        )
        print(
            f"{r['esquema']:<15} | {r['modelo']:<10} | {r['n_dobras']:<8} | {r['familias']:<23} | "
            f"{r['n_treino_mediana']:<8} | {alcance_str:<37} | {r['razao_pepita_patamar_mediana']:<9} | "
            f"{r['global_alcance_pratico_km']:<9} | {r['global_razao_pepita_patamar']:<8} | "
            f"{r['razao_alcance_dobra_sobre_global']:<14}"
        )
    print("=" * 155)

    return saida_csv, saida_prov, linhas


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Semântica do alcance e alcance prático/razão pepita-patamar por dobra (2024, cl_dnit)."
    )
    parser.add_argument(
        "--variogramas-csv",
        type=pathlib.Path,
        default=PADRAO_VARIOGRAMAS_CSV,
        help="Caminho do CSV de variogramas do benchmark justo.",
    )
    parser.add_argument(
        "--resumo-csv",
        type=pathlib.Path,
        default=PADRAO_RESUMO_CSV,
        help="Caminho do CSV de resumo de parâmetros variográficos.",
    )
    parser.add_argument(
        "--semivariogramas-csv",
        type=pathlib.Path,
        default=PADRAO_SEMIVARIOGRAMAS_CSV,
        help="Caminho do CSV de parâmetros de semivariogramas 2024.",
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
            caminho_variogramas=args.variogramas_csv,
            caminho_resumo=args.resumo_csv,
            caminho_semivariogramas=args.semivariogramas_csv,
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
