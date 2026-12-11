#!/usr/bin/env python3
"""Distribuição dos postos por faixa GEH para os quatro modelos do PNCT/VMDa (D30-03 e R31-01).

Conta a distribuição dos postos por faixa GEH (A, B, C, D) para 4 modelos × 2 esquemas × 2 anos,
na linhagem cl_dnit, recorte principal_ge240, retransformação media_lognormal (ou nao_se_aplica
para o oficial), confere a Faixa A contra as linhas publicadas na base e contra as afirmações
do manuscrito (parecer 32, R31-01/D30-03), e grava:
- bases/pnct-vmda/resultados/cl_dnit/faixas_geh_modelos.csv
- bases/pnct-vmda/resultados/cl_dnit/faixas_geh_modelos.prov.json

Decisões 1 a 3 de PLAN.md.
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

# Caminhos padrão (Decisão 1)
DIR_RESULTADOS: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"
CSV_BENCHMARK: pathlib.Path = DIR_RESULTADOS / "kriging_benchmark_justo.csv"
CSV_METRICAS: pathlib.Path = DIR_RESULTADOS / "kriging_benchmark_justo_metricas.csv"
CSV_BASELINE: pathlib.Path = DIR_RESULTADOS / "baseline_media_global.csv"
CSV_AVAL_2025: pathlib.Path = DIR_RESULTADOS / "avaliacao_2025_principal_baseline.csv"

SAIDA_CSV: pathlib.Path = DIR_RESULTADOS / "faixas_geh_modelos.csv"
SAIDA_PROV: pathlib.Path = DIR_RESULTADOS / "faixas_geh_modelos.prov.json"
SCRIPT: str = "bin/faixas_geh_modelos.py"

# Imports sem cópia da base existente (Decisão 1)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    obter_git_commit,
    predizer_baseline,
)
from bin.kriging_benchmark_2025 import faixa_geh, geh

RECORTE: str = "principal_ge240"
TIPO: str = "continua"

ANOS_ORDEM: tuple[str, ...] = ("2024", "2025_nt")
ESQUEMAS_ORDEM: tuple[str, ...] = ("loocv", "bloco_corredor")
MODELOS_ORDEM: tuple[str, ...] = ("oficial", "media_global", "euclid_exp", "rede_exp")

# Limites das faixas segundo as Notas Técnicas do PNCT (Tabela 6.1)
FAIXAS_INFO: tuple[tuple[str, str, str], ...] = (
    ("A", "0", "5"),
    ("B", "5", "10"),
    ("C", "10", "12"),
    ("D", "12", ""),
)

# Constante MANUSCRITO (Decisão 3):
# Afirmações sob teste citadas do parecer 32 (itens R31-01 e D30-03) e do pedido do sci-team.
# Não são dados. Aplicam-se apenas à faixa A das combinações pedidas.
MANUSCRITO: dict[tuple[str, str, str], str] = {
    # (ano_base, esquema, modelo): valor_manuscrito
    ("2024", "bloco_corredor", "euclid_exp"): "2.0",
    ("2025_nt", "loocv", "euclid_exp"): "9.6",
    ("2024", "bloco_corredor", "rede_exp"): "6.0",
    ("2025_nt", "loocv", "rede_exp"): "7.4",
    ("2024", "loocv", "rede_exp"): "10.0",
    ("2024", "loocv", "oficial"): "85.0",
    ("2024", "bloco_corredor", "oficial"): "85.0",
    ("2025_nt", "loocv", "oficial"): "84.0",
    ("2025_nt", "bloco_corredor", "oficial"): "84.0",
}

COLUNAS_CSV: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "modelo",
    "retransformacao",
    "faixa",
    "geh_inf",
    "geh_sup",
    "n",
    "n_total",
    "percentual",
    "fonte_postos",
    "origem",
    "pct_publicado",
    "confere_publicado",
    "valor_manuscrito",
    "confere_manuscrito",
    "nota",
]


def filtrar_postos_pareados(
    linhas_benchmark: Sequence[dict[str, Any]],
    ano_base: str,
    esquema: str,
    recorte: str = RECORTE,
    tipo: str = TIPO,
) -> list[dict[str, Any]]:
    """Filtra postos pareados de kriging_benchmark_justo.csv com guardas duras (Decisão 2)."""
    pts = [
        r for r in linhas_benchmark
        if r.get("ano_base") == str(ano_base)
        and r.get("esquema") == str(esquema)
        and r.get("recorte") == str(recorte)
        and r.get("tipo") == str(tipo)
        and not r.get("motivo_rede_exp")
        and not r.get("motivo_euclid_c2")
        and not r.get("motivo_euclid_exp")
    ]

    n_esperado = 100 if ano_base == "2024" else 94
    if len(pts) != n_esperado:
        raise ValueError(
            f"Guarda Decisão 2 violada para {ano_base} {esquema}: esperado n={n_esperado}, obtido {len(pts)}"
        )

    return pts


def localizar_origem_publicada(
    ano_base: str,
    esquema: str,
    modelo: str,
    linhas_metricas: Sequence[tuple[int, dict[str, str]]],
    nome_metricas: str,
    linhas_baseline: Sequence[tuple[int, dict[str, str]]],
    nome_baseline: str,
    linhas_aval_2025: Sequence[tuple[int, dict[str, str]]],
    nome_aval_2025: str,
    recorte: str = RECORTE,
    tipo: str = TIPO,
) -> tuple[str, str]:
    """Localiza a linha publicada em arquivo:linha e obtém o pct_faixa_a publicado (Decisão 3).

    Retorna (origem, pct_publicado). Se houver zero ou mais de uma linha correspondente,
    retorna ("", "").
    """
    if modelo in ("rede_exp", "euclid_exp", "oficial"):
        matches = [
            (idx, r) for idx, r in linhas_metricas
            if r.get("ano_base") == ano_base
            and r.get("recorte") == recorte
            and r.get("esquema") == esquema
            and r.get("tipo") == tipo
            and r.get("bloco_oficial") == "todos"
            and r.get("modelo") == modelo
            and not r.get("comparador")
        ]
        if len(matches) == 1:
            idx, r = matches[0]
            return f"{nome_metricas}:{idx}", r.get("pct_faixa_a", "")
    elif modelo == "media_global":
        if ano_base == "2024":
            matches = [
                (idx, r) for idx, r in linhas_baseline
                if r.get("ano_base") == ano_base
                and r.get("recorte") == recorte
                and r.get("esquema") == esquema
                and r.get("retransformacao") == "media_lognormal"
                and r.get("modelo") == modelo
                and r.get("metrica") == "pct_faixa_a"
                and not r.get("comparador")
            ]
            if len(matches) == 1:
                idx, r = matches[0]
                return f"{nome_baseline}:{idx}", r.get("valor", "")
        elif ano_base == "2025_nt":
            matches = [
                (idx, r) for idx, r in linhas_aval_2025
                if r.get("ano_base") == ano_base
                and r.get("recorte") == recorte
                and r.get("esquema") == esquema
                and r.get("retransformacao") == "media_lognormal"
                and r.get("modelo") == modelo
            ]
            if len(matches) == 1:
                idx, r = matches[0]
                return f"{nome_aval_2025}:{idx}", r.get("pct_faixa_a", "")

    return "", ""


def calcular_faixas_bloco(
    postos: Sequence[dict[str, Any]],
    esquema: str,
    ano_base: str,
    modelo: str,
    linhas_metricas: Sequence[tuple[int, dict[str, str]]],
    nome_metricas: str,
    linhas_baseline: Sequence[tuple[int, dict[str, str]]],
    nome_baseline: str,
    linhas_aval_2025: Sequence[tuple[int, dict[str, str]]],
    nome_aval_2025: str,
    recorte: str = RECORTE,
    tipo: str = TIPO,
    manuscrito: dict[tuple[str, str, str], str] = MANUSCRITO,
) -> list[dict[str, str]]:
    """Calcula a distribuição por faixas GEH para um modelo × esquema × ano (Decisões 2 e 3)."""
    n_total = len(postos)
    n_esperado = 100 if ano_base == "2024" else 94
    if n_total != n_esperado:
        raise ValueError(
            f"Guarda Decisão 2 violada para {ano_base} {esquema}: n={n_total} != {n_esperado}"
        )

    retransformacao = "nao_se_aplica" if modelo == "oficial" else "media_lognormal"

    if modelo == "media_global":
        preds_baseline = predizer_baseline(postos, esquema)
        fonte_postos = "bin/baseline_media_global.py:predizer_baseline"
    else:
        preds_baseline = {}
        fonte_postos = f"kriging_benchmark_justo.csv#vmda_{modelo}"

    counts: dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0}

    for p in postos:
        id_posto = str(p.get("id_posto", ""))
        vmda_medido = float(p["vmda_medido"])

        if modelo in ("rede_exp", "euclid_exp"):
            predito = float(p[f"vmda_{modelo}"])
            faixa_col = p.get(f"faixa_{modelo}")
        elif modelo == "oficial":
            predito = float(p["vmda_oficial"])
            faixa_col = p.get("faixa_oficial")
        elif modelo == "media_global":
            predito = float(preds_baseline[id_posto]["media_lognormal"])
            faixa_col = None
        else:
            raise ValueError(f"Modelo desconhecido: {modelo}")

        g = geh(predito, vmda_medido)
        if g is None:
            print(f"ERRO DURO: GEH indefinido para posto {id_posto}", file=sys.stderr)
            sys.exit(4)

        f_calc = faixa_geh(g)
        if f_calc is None:
            print(f"ERRO DURO: Faixa GEH indefinida para posto {id_posto}", file=sys.stderr)
            sys.exit(4)

        # Verificação contra a coluna existente (Decisão 2)
        if faixa_col is not None and f_calc != faixa_col:
            print(
                f"ERRO DURO: Faixa recalculada ({f_calc}) diverge da coluna ({faixa_col}) "
                f"para {modelo} {ano_base} {esquema} posto {id_posto}",
                file=sys.stderr,
            )
            sys.exit(4)

        counts[f_calc] += 1

    soma_n = sum(counts.values())
    if soma_n != n_total:
        raise ValueError(
            f"Guarda Decisão 3 violada: soma dos n ({soma_n}) != n_total ({n_total})"
        )

    origem, pct_publicado = localizar_origem_publicada(
        ano_base=ano_base,
        esquema=esquema,
        modelo=modelo,
        linhas_metricas=linhas_metricas,
        nome_metricas=nome_metricas,
        linhas_baseline=linhas_baseline,
        nome_baseline=nome_baseline,
        linhas_aval_2025=linhas_aval_2025,
        nome_aval_2025=nome_aval_2025,
        recorte=recorte,
        tipo=tipo,
    )

    linhas_bloco: list[dict[str, str]] = []
    for faixa_nome, g_inf, g_sup in FAIXAS_INFO:
        n_faixa = counts[faixa_nome]
        pct_str = f"{100.0 * n_faixa / n_total:.1f}"

        if faixa_nome == "A":
            origem_f = origem
            pct_pub_f = pct_publicado
            confere_pub_f = "sim" if (bool(origem_f) and pct_str == pct_pub_f) else "nao"

            v_manuscrito = manuscrito.get((ano_base, esquema, modelo), "")
            confere_man_f = ("sim" if pct_str == v_manuscrito else "nao") if v_manuscrito else ""
        else:
            origem_f = ""
            pct_pub_f = ""
            confere_pub_f = ""
            v_manuscrito = ""
            confere_man_f = ""

        nota_partes: list[str] = []
        if modelo == "oficial":
            nota_partes.append("vmda_oficial_dnit_sem_validacao_cruzada_igual_nos_dois_esquemas")
        if faixa_nome in ("C", "D"):
            nota_partes.append("limites_nt_pnct_10_12_pedido_citava_15")
        if faixa_nome == "A" and confere_pub_f == "nao":
            if not origem_f:
                nota_partes.append("origem_nao_encontrada_ou_multipla")
            else:
                nota_partes.append("percentual_diverge_do_publicado")
        if v_manuscrito and confere_man_f == "nao":
            nota_partes.append("percentual_diverge_do_manuscrito")

        nota = ";".join(nota_partes)

        linhas_bloco.append({
            "ano_base": ano_base,
            "recorte": recorte,
            "esquema": esquema,
            "modelo": modelo,
            "retransformacao": retransformacao,
            "faixa": faixa_nome,
            "geh_inf": g_inf,
            "geh_sup": g_sup,
            "n": str(n_faixa),
            "n_total": str(n_total),
            "percentual": pct_str,
            "fonte_postos": fonte_postos,
            "origem": origem_f,
            "pct_publicado": pct_pub_f,
            "confere_publicado": confere_pub_f,
            "valor_manuscrito": v_manuscrito,
            "confere_manuscrito": confere_man_f,
            "nota": nota,
        })

    return linhas_bloco


def executar(
    caminho_benchmark: pathlib.Path = CSV_BENCHMARK,
    caminho_metricas: pathlib.Path = CSV_METRICAS,
    caminho_baseline: pathlib.Path = CSV_BASELINE,
    caminho_aval_2025: pathlib.Path = CSV_AVAL_2025,
    saida_csv: pathlib.Path = SAIDA_CSV,
    saida_prov: pathlib.Path = SAIDA_PROV,
) -> int:
    """Executa a apuração das distribuições por faixa GEH e gravação dos arquivos."""
    # 1. Conferência estrita de SHA256 contra .prov.json (Decisão 1)
    try:
        sha_bench = conferir_sha256_prov(caminho_benchmark)
        sha_met = conferir_sha256_prov(caminho_metricas)
        sha_base = conferir_sha256_prov(caminho_baseline)
        sha_aval = conferir_sha256_prov(caminho_aval_2025)
    except ValueError as e:
        print(f"ERRO: SHA-256 divergente em arquivo de entrada: {e}", file=sys.stderr)
        sys.exit(3)

    # 2. Leitura dos arquivos de entrada
    with open(caminho_benchmark, encoding="utf-8") as f:
        linhas_bench = list(csv.DictReader(f))

    with open(caminho_metricas, encoding="utf-8") as f:
        linhas_met = [(idx, row) for idx, row in enumerate(csv.DictReader(f), 2)]

    with open(caminho_baseline, encoding="utf-8") as f:
        linhas_base = [(idx, row) for idx, row in enumerate(csv.DictReader(f), 2)]

    with open(caminho_aval_2025, encoding="utf-8") as f:
        linhas_aval = [(idx, row) for idx, row in enumerate(csv.DictReader(f), 2)]

    # 3. Geração das 64 linhas na ordem estrita (Decisões 2 e 3)
    linhas_saida: list[dict[str, str]] = []
    for ano in ANOS_ORDEM:
        for esq in ESQUEMAS_ORDEM:
            postos = filtrar_postos_pareados(linhas_bench, ano_base=ano, esquema=esq)
            for mod in MODELOS_ORDEM:
                linhas_bloco = calcular_faixas_bloco(
                    postos=postos,
                    esquema=esq,
                    ano_base=ano,
                    modelo=mod,
                    linhas_metricas=linhas_met,
                    nome_metricas=caminho_metricas.name,
                    linhas_baseline=linhas_base,
                    nome_baseline=caminho_baseline.name,
                    linhas_aval_2025=linhas_aval,
                    nome_aval_2025=caminho_aval_2025.name,
                )
                linhas_saida.extend(linhas_bloco)

    if len(linhas_saida) != 64:
        raise ValueError(f"Total de linhas geradas ({len(linhas_saida)}) != 64")

    # 4. Gravação atômica do CSV
    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    temp_csv = saida_csv.with_suffix(".tmp.csv")
    with open(temp_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_CSV)
        writer.writeheader()
        writer.writerows(linhas_saida)
    temp_csv.replace(saida_csv)

    sha_csv = calcular_sha256(saida_csv)
    commit = obter_git_commit(ROOT)
    timestamp = _timestamp_reaproveitado(saida_prov, sha_csv)

    # 5. Montagem e gravação atômica do manifesto .prov.json (Decisão 1)
    prov = {
        "script": SCRIPT,
        "gerado_em": timestamp,
        "commit": commit,
        "entradas": {
            "kriging_benchmark_justo": {
                "caminho": caminho_relativo_ao_repo(caminho_benchmark),
                "sha256": sha_bench,
            },
            "kriging_benchmark_justo_metricas": {
                "caminho": caminho_relativo_ao_repo(caminho_metricas),
                "sha256": sha_met,
            },
            "baseline_media_global": {
                "caminho": caminho_relativo_ao_repo(caminho_baseline),
                "sha256": sha_base,
            },
            "avaliacao_2025_principal_baseline": {
                "caminho": caminho_relativo_ao_repo(caminho_aval_2025),
                "sha256": sha_aval,
            },
        },
        "constantes": {
            "recorte": RECORTE,
            "tipo": TIPO,
            "n_esperado_2024": 100,
            "n_esperado_2025_nt": 94,
            "limites_geh": [5, 10, 12],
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
        "--caminho-baseline",
        type=pathlib.Path,
        default=CSV_BASELINE,
        help="Caminho para baseline_media_global.csv",
    )
    parser.add_argument(
        "--caminho-aval-2025",
        type=pathlib.Path,
        default=CSV_AVAL_2025,
        help="Caminho para avaliacao_2025_principal_baseline.csv",
    )
    parser.add_argument(
        "--saida-csv",
        type=pathlib.Path,
        default=SAIDA_CSV,
        help="Caminho para faixas_geh_modelos.csv",
    )
    parser.add_argument(
        "--saida-prov",
        type=pathlib.Path,
        default=SAIDA_PROV,
        help="Caminho para faixas_geh_modelos.prov.json",
    )
    args = parser.parse_args()

    return executar(
        caminho_benchmark=args.caminho_benchmark,
        caminho_metricas=args.caminho_metricas,
        caminho_baseline=args.caminho_baseline,
        caminho_aval_2025=args.caminho_aval_2025,
        saida_csv=args.saida_csv,
        saida_prov=args.saida_prov,
    )


if __name__ == "__main__":
    sys.exit(main())
