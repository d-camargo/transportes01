#!/usr/bin/env python3
"""Auditoria e lastro dos valores de ME da Tabela 2 para euclid_exp e comparadores (R31-03).

Recalcula o Mean Error (ME) a partir dos dados por posto de kriging_benchmark_justo.csv,
localiza a linha publicada em CSVs da base cl_dnit e confere contra o valor citado
no manuscrito (parecer-31.md, item R31-03).

O valor do manuscrito é a AFIRMAÇÃO SOB TESTE, citada do parecer 31 (R31-03). Não é dado.

Decisões 1 a 5 de PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
import json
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
CSV_BASELINE: pathlib.Path = DIR_RESULTADOS / "avaliacao_2025_principal_baseline.csv"
CSV_VIES: pathlib.Path = DIR_RESULTADOS / "vies_criterio_b_resumo_euclid_exp.csv"

SAIDA_CSV: pathlib.Path = DIR_RESULTADOS / "me_tabela2_euclid_exp.csv"
SAIDA_PROV: pathlib.Path = DIR_RESULTADOS / "me_tabela2_euclid_exp.prov.json"
SCRIPT: str = "bin/me_tabela2_euclid_exp.py"

# Imports sem cópia da base existente (Decisão 1)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    obter_git_commit,
    predizer_baseline,
)

RECORTE: str = "principal_ge240"
TIPO: str = "continua"

# Constante ALVOS (Decisão 2):
# Os nove alvos do parecer 31 (item R31-03).
# valor_manuscrito é a afirmação sob teste citada do parecer 31, não é dado.
ALVOS: tuple[dict[str, str], ...] = (
    {
        "ano_base": "2024",
        "esquema": "loocv",
        "modelo": "oficial",
        "retransformacao": "nao_se_aplica",
        "valor_manuscrito": "-195.74",
    },
    {
        "ano_base": "2024",
        "esquema": "loocv",
        "modelo": "euclid_exp",
        "retransformacao": "media_lognormal",
        "valor_manuscrito": "-1824.93",
    },
    {
        "ano_base": "2025_nt",
        "esquema": "loocv",
        "modelo": "euclid_exp",
        "retransformacao": "media_lognormal",
        "valor_manuscrito": "-1858.75",
    },
    {
        "ano_base": "2025_nt",
        "esquema": "loocv",
        "modelo": "rede_exp",
        "retransformacao": "media_lognormal",
        "valor_manuscrito": "-1646.00",
    },
    {
        "ano_base": "2025_nt",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp",
        "retransformacao": "media_lognormal",
        "valor_manuscrito": "-3172.50",
    },
    {
        "ano_base": "2025_nt",
        "esquema": "bloco_corredor",
        "modelo": "euclid_exp",
        "retransformacao": "media_lognormal",
        "valor_manuscrito": "-3132.30",
    },
    {
        "ano_base": "2025_nt",
        "esquema": "loocv",
        "modelo": "media_global",
        "retransformacao": "media_lognormal",
        "valor_manuscrito": "-199.17",
    },
    {
        "ano_base": "2025_nt",
        "esquema": "bloco_corredor",
        "modelo": "media_global",
        "retransformacao": "media_lognormal",
        "valor_manuscrito": "-245.72",
    },
    {
        "ano_base": "2024",
        "esquema": "bloco_corredor",
        "modelo": "euclid_exp",
        "retransformacao": "mediana",
        "valor_manuscrito": "-5483.96",
    },
)

COLUNAS_CSV: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "modelo",
    "retransformacao",
    "n",
    "valor_manuscrito",
    "me_recalculado",
    "me_publicado",
    "origem",
    "confere_recalculo",
    "confere_manuscrito",
    "lastro",
    "nota",
]


def filtrar_postos_pareados(
    linhas_benchmark: Sequence[dict[str, Any]],
    ano_base: str,
    esquema: str,
    recorte: str = RECORTE,
    tipo: str = TIPO,
) -> list[dict[str, Any]]:
    """Filtra postos pareados de kriging_benchmark_justo.csv com guardas duras (Decisão 3)."""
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
            f"Guarda Decisão 3 violada para {ano_base} {esquema}: esperado n={n_esperado}, obtido {len(pts)}"
        )

    return pts


def recalcular_me(
    postos: Sequence[dict[str, Any]],
    esquema: str,
    modelo: str,
    retransformacao: str,
) -> float:
    """Recalcula o ME a partir dos dados por posto (Decisão 3)."""
    medidos = [float(p["vmda_medido"]) for p in postos]

    if modelo in ("rede_exp", "euclid_exp"):
        if retransformacao == "media_lognormal":
            col = f"vmda_{modelo}"
        elif retransformacao == "mediana":
            col = f"vmda_{modelo}_mediana"
        else:
            raise ValueError(f"Retransformação inválida para {modelo}: {retransformacao}")
        preditos = [float(p[col]) for p in postos]
    elif modelo == "oficial":
        preditos = [float(p["vmda_oficial"]) for p in postos]
    elif modelo == "media_global":
        preds_base = predizer_baseline(postos, esquema)
        preditos = [float(preds_base[str(p["id_posto"])][retransformacao]) for p in postos]
    else:
        raise ValueError(f"Modelo não suportado para recálculo de ME: {modelo}")

    erros = [p - m for p, m in zip(preditos, medidos)]
    return statistics.mean(erros)


def localizar_origem_publicada(
    alvo: dict[str, str],
    linhas_metricas: Sequence[tuple[int, dict[str, str]]],
    nome_metricas: str,
    linhas_baseline: Sequence[tuple[int, dict[str, str]]],
    nome_baseline: str,
    linhas_vies: Sequence[tuple[int, dict[str, str]]],
    nome_vies: str,
    recorte: str = RECORTE,
    tipo: str = TIPO,
) -> tuple[str, str]:
    """Localiza a linha publicada em arquivo:linha e obtém o ME publicado (Decisão 4).

    Retorna (origem, me_publicado). Se houver zero ou mais de uma linha correspondente,
    retorna ("", "").
    """
    ano = alvo["ano_base"]
    esq = alvo["esquema"]
    mod = alvo["modelo"]
    ret = alvo["retransformacao"]

    if mod in ("rede_exp", "euclid_exp", "oficial") and ret in ("media_lognormal", "nao_se_aplica"):
        arquivo = nome_metricas
        matches = [
            (idx, row) for idx, row in linhas_metricas
            if row.get("ano_base") == ano
            and row.get("recorte") == recorte
            and row.get("esquema") == esq
            and row.get("tipo") == tipo
            and row.get("bloco_oficial") == "todos"
            and row.get("modelo") == mod
            and not row.get("comparador")
        ]
    elif mod == "media_global":
        arquivo = nome_baseline
        matches = [
            (idx, row) for idx, row in linhas_baseline
            if row.get("ano_base") == ano
            and row.get("recorte") == recorte
            and row.get("esquema") == esq
            and row.get("retransformacao") == ret
            and row.get("modelo") == mod
        ]
    elif mod == "euclid_exp" and ret == "mediana":
        arquivo = nome_vies
        matches = [
            (idx, row) for idx, row in linhas_vies
            if row.get("ano_base") == ano
            and row.get("recorte") == recorte
            and row.get("esquema") == esq
            and row.get("retransformacao") == ret
            and row.get("modelo") == mod
            and row.get("unidade_reamostragem") == "corredor"
        ]
    else:
        matches = []
        arquivo = ""

    if len(matches) == 1:
        idx, row = matches[0]
        return f"{arquivo}:{idx}", row.get("me", "")
    return "", ""


def avaliar_alvo(
    alvo: dict[str, str],
    linhas_benchmark: Sequence[dict[str, Any]],
    linhas_metricas: Sequence[tuple[int, dict[str, str]]],
    nome_metricas: str,
    linhas_baseline: Sequence[tuple[int, dict[str, str]]],
    nome_baseline: str,
    linhas_vies: Sequence[tuple[int, dict[str, str]]],
    nome_vies: str,
    recorte: str = RECORTE,
    tipo: str = TIPO,
) -> dict[str, str]:
    """Avalia um alvo: recálculo, busca de lastro publicado e confronto (Decisão 5)."""
    ano = alvo["ano_base"]
    esq = alvo["esquema"]
    mod = alvo["modelo"]
    ret = alvo["retransformacao"]
    v_manuscrito = alvo["valor_manuscrito"]

    postos = filtrar_postos_pareados(
        linhas_benchmark,
        ano_base=ano,
        esquema=esq,
        recorte=recorte,
        tipo=tipo,
    )
    n = len(postos)

    me_calc = recalcular_me(postos, esquema=esq, modelo=mod, retransformacao=ret)
    me_recalculado_str = f"{me_calc:.2f}"

    origem, me_publicado = localizar_origem_publicada(
        alvo=alvo,
        linhas_metricas=linhas_metricas,
        nome_metricas=nome_metricas,
        linhas_baseline=linhas_baseline,
        nome_baseline=nome_baseline,
        linhas_vies=linhas_vies,
        nome_vies=nome_vies,
        recorte=recorte,
        tipo=tipo,
    )

    confere_recalculo = "sim" if (me_publicado and me_recalculado_str == me_publicado) else "nao"
    confere_manuscrito = "sim" if (me_publicado and me_publicado == v_manuscrito) else "nao"
    lastro = "sim" if (confere_recalculo == "sim" and confere_manuscrito == "sim" and bool(origem)) else "nao"

    # Nota fixa por regra (Decisão 5)
    nota_partes: list[str] = []
    if mod == "oficial":
        nota_partes.append("vmda_oficial_dnit_sem_validacao_cruzada_igual_nos_dois_esquemas")
    elif ano == "2025_nt" and esq == "bloco_corredor" and mod == "media_global":
        nota_partes.append("fontes_anteriores_-65.07_e_-693.18_sao_recorte_todos_2025_n16")

    if lastro == "nao":
        motivos: list[str] = []
        if confere_recalculo != "sim":
            motivos.append("me_recalculado_diverge_do_publicado")
        if confere_manuscrito != "sim":
            motivos.append("me_publicado_diverge_do_manuscrito")
        if not origem:
            motivos.append("origem_nao_encontrada_ou_multipla")
        nota_partes.extend(motivos)

    return {
        "ano_base": ano,
        "recorte": recorte,
        "esquema": esq,
        "modelo": mod,
        "retransformacao": ret,
        "n": str(n),
        "valor_manuscrito": v_manuscrito,
        "me_recalculado": me_recalculado_str,
        "me_publicado": me_publicado,
        "origem": origem,
        "confere_recalculo": confere_recalculo,
        "confere_manuscrito": confere_manuscrito,
        "lastro": lastro,
        "nota": ";".join(nota_partes),
    }


def executar(
    caminho_benchmark: pathlib.Path = CSV_BENCHMARK,
    caminho_metricas: pathlib.Path = CSV_METRICAS,
    caminho_baseline: pathlib.Path = CSV_BASELINE,
    caminho_vies: pathlib.Path = CSV_VIES,
    saida_csv: pathlib.Path = SAIDA_CSV,
    saida_prov: pathlib.Path = SAIDA_PROV,
) -> int:
    """Executa a rotina de conferência de ME e geração da tabela de lastro."""
    # 1. Conferência estrita de SHA256 contra .prov.json (Decisão 1)
    try:
        sha_bench = conferir_sha256_prov(caminho_benchmark)
        sha_met = conferir_sha256_prov(caminho_metricas)
        sha_base = conferir_sha256_prov(caminho_baseline)
        sha_vies = conferir_sha256_prov(caminho_vies)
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

    with open(caminho_vies, encoding="utf-8") as f:
        linhas_vi = [(idx, row) for idx, row in enumerate(csv.DictReader(f), 2)]

    # 3. Avaliação dos 9 alvos (Decisões 2 a 5)
    linhas_saida: list[dict[str, str]] = []
    for alvo in ALVOS:
        linha = avaliar_alvo(
            alvo=alvo,
            linhas_benchmark=linhas_bench,
            linhas_metricas=linhas_met,
            nome_metricas=caminho_metricas.name,
            linhas_baseline=linhas_base,
            nome_baseline=caminho_baseline.name,
            linhas_vies=linhas_vi,
            nome_vies=caminho_vies.name,
        )
        linhas_saida.append(linha)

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
            "avaliacao_2025_principal_baseline": {
                "caminho": caminho_relativo_ao_repo(caminho_baseline),
                "sha256": sha_base,
            },
            "vies_criterio_b_resumo_euclid_exp": {
                "caminho": caminho_relativo_ao_repo(caminho_vies),
                "sha256": sha_vies,
            },
        },
        "constantes": {
            "recorte": RECORTE,
            "tipo": TIPO,
            "n_esperado_2024": 100,
            "n_esperado_2025_nt": 94,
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
        help="Caminho para avaliacao_2025_principal_baseline.csv",
    )
    parser.add_argument(
        "--caminho-vies",
        type=pathlib.Path,
        default=CSV_VIES,
        help="Caminho para vies_criterio_b_resumo_euclid_exp.csv",
    )
    parser.add_argument(
        "--saida-csv",
        type=pathlib.Path,
        default=SAIDA_CSV,
        help="Caminho para me_tabela2_euclid_exp.csv",
    )
    parser.add_argument(
        "--saida-prov",
        type=pathlib.Path,
        default=SAIDA_PROV,
        help="Caminho para me_tabela2_euclid_exp.prov.json",
    )
    args = parser.parse_args()

    return executar(
        caminho_benchmark=args.caminho_benchmark,
        caminho_metricas=args.caminho_metricas,
        caminho_baseline=args.caminho_baseline,
        caminho_vies=args.caminho_vies,
        saida_csv=args.saida_csv,
        saida_prov=args.saida_prov,
    )


if __name__ == "__main__":
    sys.exit(main())
