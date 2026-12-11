#!/usr/bin/env python3
"""Diagnóstico de viés (ME) do modelo euclid_exp para o critério b) (D30-03 / R31-01).

Calcula a tabela de ME e diagnósticos de viés para rede_exp e euclid_exp
nas quatro configurações do benchmark PNCT/VMDa:
- Bloco Corredor 2024 (n=100, 9 corredores);
- LOOCV 2024 (n=100, 9 corredores);
- Bloco Corredor 2025_nt (n=94, 10 corredores);
- LOOCV 2025_nt (n=94, 10 corredores).

Para cada configuração, avalia duas retransformações (media_lognormal e mediana)
e duas unidades de reamostragem bootstrap (corredor e posto).

Decisões 1 a 4 do PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
import json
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
CSV_RESUMO_ORIG: pathlib.Path = DIR_RESULTADOS / "vies_criterio_b_resumo.csv"

SAIDA_CSV: pathlib.Path = DIR_RESULTADOS / "vies_criterio_b_resumo_euclid_exp.csv"
SAIDA_PROV: pathlib.Path = DIR_RESULTADOS / "vies_criterio_b_resumo_euclid_exp.prov.json"
SCRIPT: str = "bin/vies_criterio_b_euclid_exp.py"

# Importações de funções já consolidadas (Decisão 1)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    obter_git_commit,
)
from bin.bootstrap_cluster_corredor import (
    R_BOOT,
    SEMENTE,
    agrupar_corredores,
    formatar_decimal,
    percentil,
)
from bin.vies_criterio_b import (
    bootstrap_me,
    loco,
    metricas_vies,
)

# Guardas duras de importação de constantes (Decisão 1)
if R_BOOT != 2000:
    raise ValueError(f"R_BOOT esperado 2000, obtido {R_BOOT}")
if SEMENTE != 20261021:
    raise ValueError(f"SEMENTE esperada 20261021, obtida {SEMENTE}")

RECORTE: str = "principal_ge240"
TIPO: str = "continua"

COLUNAS_CSV: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "n",
    "n_corredores",
    "unidade_reamostragem",
    "media_vmda_medido",
    "me",
    "me_relativo",
    "mse",
    "u_m",
    "erro_mediano",
    "ic_inf_me",
    "ic_sup_me",
    "ic_contem_zero",
    "loco_me_min",
    "loco_me_max",
    "loco_n_troca_sinal",
    "r_boot",
    "semente",
    "validacao",
    "lastro_me",
    "lastro_me_benchmark",
    "nota",
]


def bootstrap_me_posto(
    postos: Sequence[dict[str, Any]],
    combos: dict[Any, tuple[str, str]],
    r_boot: int = R_BOOT,
    semente: int = SEMENTE,
) -> dict[Any, dict[str, Any]]:
    """Gera IC95% do ME por bootstrap pareado por posto (Decisão 4).

    Utiliza um RNG novo com a semente fixada para sortear os mesmos índices
    entre todos os modelos e retransformações da amostra (amostragem pareada).
    """
    n = len(postos)
    if n == 0:
        raise ValueError("Conjunto de postos não pode ser vazio para bootstrap_me_posto")

    rng = random.Random(semente)
    replicas_idx = [[rng.randrange(n) for _ in range(n)] for _ in range(r_boot)]
    medidos = [float(p["vmda_medido"]) for p in postos]

    resultado: dict[Any, dict[str, Any]] = {}
    for k, (col_pred, _) in combos.items():
        preds = [float(p[col_pred]) for p in postos]
        diffs = [p - m for p, m in zip(preds, medidos)]
        vals = [sum(diffs[i] for i in idx) / n for idx in replicas_idx]
        inf = percentil(vals, 0.025)
        sup = percentil(vals, 0.975)
        cz = "sim" if inf <= 0.0 <= sup else "nao"
        resultado[k] = {
            "ic_inf_me": inf,
            "ic_sup_me": sup,
            "ic_contem_zero": cz,
            "r_boot": r_boot,
            "semente": semente,
        }
    return resultado


def selecionar_postos(
    linhas: Sequence[dict[str, Any]],
    ano_base: str,
    esquema: str,
    recorte: str = RECORTE,
    tipo: str = TIPO,
) -> list[dict[str, Any]]:
    """Filtra e ordena os postos da partição (Decisão 2).

    Guarda dura: motivo_rede_exp, motivo_euclid_c2 e motivo_euclid_exp vazios.
    Ordenação canônica por id_posto.
    """
    # Filtro de origem (sem exigir euclid_exp) para checar impacto
    postos_orig = [
        r for r in linhas
        if r.get("ano_base") == str(ano_base)
        and r.get("esquema") == str(esquema)
        and r.get("recorte") == str(recorte)
        and r.get("tipo") == str(tipo)
        and not r.get("motivo_rede_exp")
        and not r.get("motivo_euclid_c2")
    ]
    # Filtro completo com euclid_exp
    postos = [
        r for r in postos_orig
        if not r.get("motivo_euclid_exp")
    ]
    if len(postos) != len(postos_orig):
        raise ValueError(
            f"Guarda Decisão 2 violada: filtro euclid_exp removeu postos "
            f"({len(postos_orig)} -> {len(postos)}) para {ano_base} {esquema}"
        )

    postos_ord = sorted(postos, key=lambda x: str(x["id_posto"]))
    return postos_ord


def localizar_lastro_benchmark(
    linhas_metricas_raw: Sequence[str],
    caminho_metricas: pathlib.Path,
    ano_base: str,
    esquema: str,
    modelo: str,
    me_calculado: float,
) -> str:
    """Localiza a linha em kriging_benchmark_justo_metricas.csv (Decisão 4).

    Valida que o ME da linha coincide com o calculado na precisão de 2 casas.
    """
    caminho_rel = caminho_relativo_ao_repo(caminho_metricas)
    for idx, l in enumerate(linhas_metricas_raw, 1):
        if idx == 1:
            continue
        parts = l.strip().split(",")
        if (
            len(parts) >= 11
            and parts[0] == str(ano_base)
            and parts[1] == RECORTE
            and parts[2] == str(esquema)
            and parts[3] == TIPO
            and parts[4] == "todos"
            and parts[5] == str(modelo)
            and parts[6] == ""
        ):
            me_pub = formatar_decimal(float(parts[10]), 2)
            me_calc = formatar_decimal(me_calculado, 2)
            if me_pub != me_calc:
                raise ValueError(
                    f"Guarda Decisão 4 violada: ME em {caminho_rel}:{idx} ({me_pub}) "
                    f"diverge do calculado ({me_calc}) para {ano_base} {esquema} {modelo}"
                )
            return f"{caminho_rel}:{idx}"
    raise ValueError(
        f"Lastro benchmark não encontrado em {caminho_metricas} para "
        f"{ano_base} {esquema} {modelo}"
    )


def executar_gate_1(
    postos_2024_map: dict[str, list[dict[str, Any]]],
    resumo_orig_linhas: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Executa o gate (1) da Decisão 3: reprodução estrita das 8 linhas de 2024.

    Cobre rede_exp e euclid_c2 nos 2 esquemas × 2 retransformações, comparando
    me, ic_inf_me, ic_sup_me, ic_contem_zero, loco_me_min/max, loco_n_troca_sinal,
    mse, u_m, erro_mediano na precisão exata do CSV de origem.
    """
    esquemas = ("bloco_corredor", "loocv")
    retransformacoes = ("media_lognormal", "mediana")
    modelos = ("rede_exp", "euclid_c2")

    detalhes: list[dict[str, Any]] = []

    for esq in esquemas:
        postos = postos_2024_map[esq]
        corredores = agrupar_corredores(postos)
        combos: dict[tuple[str, str], tuple[str, str]] = {}
        for ret in retransformacoes:
            for mod in modelos:
                col = f"vmda_{mod}" if ret == "media_lognormal" else f"vmda_{mod}_mediana"
                combos[(ret, mod)] = (col, "vmda_medido")

        boot_corredor = bootstrap_me(corredores, combos=combos, r_boot=R_BOOT, semente=SEMENTE)

        for ret in retransformacoes:
            for mod in modelos:
                col = f"vmda_{mod}" if ret == "media_lognormal" else f"vmda_{mod}_mediana"
                preds = [float(p[col]) for p in postos]
                medidos = [float(p["vmda_medido"]) for p in postos]
                m_vies = metricas_vies(preds, medidos)
                _, res_l = loco(
                    postos,
                    col_pred_ou_erro=col,
                    col_medido="vmda_medido",
                    me_completo=m_vies["me"],
                )
                b_info = boot_corredor[(ret, mod)]

                orig = next(
                    (
                        r for r in resumo_orig_linhas
                        if r.get("ano_base") == "2024"
                        and r.get("esquema") == esq
                        and r.get("retransformacao") == ret
                        and r.get("modelo") == mod
                    ),
                    None,
                )
                if orig is None:
                    print(
                        f"ERRO: Linha de referência 2024 {esq} {ret} {mod} não encontrada no CSV de origem!",
                        file=sys.stderr,
                    )
                    sys.exit(3)

                esperado = {
                    "me": orig["me"],
                    "ic_inf_me": orig["ic_inf_me"],
                    "ic_sup_me": orig["ic_sup_me"],
                    "ic_contem_zero": orig["ic_contem_zero"],
                    "loco_me_min": orig["loco_me_min"],
                    "loco_me_max": orig["loco_me_max"],
                    "loco_n_troca_sinal": orig["loco_n_troca_sinal"],
                    "mse": orig["mse"],
                    "u_m": orig["u_m"],
                    "erro_mediano": orig["erro_mediano"],
                }
                obtido = {
                    "me": formatar_decimal(m_vies["me"], 2),
                    "ic_inf_me": formatar_decimal(b_info["ic_inf_me"], 2),
                    "ic_sup_me": formatar_decimal(b_info["ic_sup_me"], 2),
                    "ic_contem_zero": b_info["ic_contem_zero"],
                    "loco_me_min": formatar_decimal(res_l["loco_me_min"], 2),
                    "loco_me_max": formatar_decimal(res_l["loco_me_max"], 2),
                    "loco_n_troca_sinal": str(res_l["loco_n_troca_sinal"]),
                    "mse": formatar_decimal(m_vies["mse"], 2),
                    "u_m": formatar_decimal(m_vies["u_m"], 4),
                    "erro_mediano": formatar_decimal(m_vies["erro_mediano"], 2),
                }

                for k, v_exp in esperado.items():
                    v_obt = obtido[k]
                    if v_exp != v_obt:
                        print(
                            f"FALHA GATE 1 (Decisão 3): 2024 {esq} {ret} {mod} campo '{k}'\n"
                            f"Esperado: {v_exp}\n"
                            f"Obtido:   {v_obt}",
                            file=sys.stderr,
                        )
                        sys.exit(3)

                detalhes.append({
                    "esquema": esq,
                    "retransformacao": ret,
                    "modelo": mod,
                    "esperado": esperado,
                    "obtido": obtido,
                    "aprovado": True,
                })

    return {
        "aprovado": True,
        "linhas_auditadas": len(detalhes),
        "campos": [
            "me",
            "ic_inf_me",
            "ic_sup_me",
            "ic_contem_zero",
            "loco_me_min",
            "loco_me_max",
            "loco_n_troca_sinal",
            "mse",
            "u_m",
            "erro_mediano",
        ],
        "detalhes": detalhes,
    }


def executar(
    caminho_benchmark: pathlib.Path = CSV_BENCHMARK,
    caminho_metricas: pathlib.Path = CSV_METRICAS,
    caminho_resumo_orig: pathlib.Path = CSV_RESUMO_ORIG,
    saida_csv: pathlib.Path = SAIDA_CSV,
    saida_prov: pathlib.Path = SAIDA_PROV,
) -> int:
    """Executa o cálculo completo do diagnóstico de viés para euclid_exp (Decisões 1–4)."""
    # 1. Conferir SHA-256 das 3 entradas contra prov vizinho (Decisão 1)
    sha_benchmark = conferir_sha256_prov(caminho_benchmark)
    sha_metricas = conferir_sha256_prov(caminho_metricas)
    sha_resumo_orig = conferir_sha256_prov(caminho_resumo_orig)

    # 2. Ler entradas
    with open(caminho_benchmark, encoding="utf-8") as f:
        linhas_bench = list(csv.DictReader(f))
    with open(caminho_metricas, encoding="utf-8") as f:
        linhas_metricas_raw = f.readlines()
    with open(caminho_resumo_orig, encoding="utf-8") as f:
        linhas_resumo_orig = list(csv.DictReader(f))

    # 3. Seleção dos postos e validação das contagens (Decisão 2)
    config_amostras = [
        ("2024", 100, 9),
        ("2025_nt", 94, 10),
    ]
    esquemas = ("bloco_corredor", "loocv")
    retransformacoes = ("media_lognormal", "mediana")
    modelos = ("rede_exp", "euclid_exp")
    unidades = ("corredor", "posto")

    postos_particao: dict[tuple[str, str], list[dict[str, Any]]] = {}
    corredores_particao: dict[tuple[str, str], list[list[dict[str, Any]]]] = {}

    for ano, n_exp, n_corr_exp in config_amostras:
        for esq in esquemas:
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
            corredores_particao[(ano, esq)] = corredores

    # 4. Gate (1) da Decisão 3: reprodução estrita das 8 linhas de 2024 de c2 e rede_exp
    postos_2024_map = {
        "bloco_corredor": postos_particao[("2024", "bloco_corredor")],
        "loocv": postos_particao[("2024", "loocv")],
    }
    resultado_gate_1 = executar_gate_1(postos_2024_map, linhas_resumo_orig)

    # 5. Geração das 32 linhas do resumo euclid_exp (Decisão 4)
    linhas_saida: list[dict[str, Any]] = []

    for ano, n_exp, n_corr_exp in config_amostras:
        for esq in esquemas:
            postos = postos_particao[(ano, esq)]
            corredores = corredores_particao[(ano, esq)]
            medidos = [float(p["vmda_medido"]) for p in postos]

            # (a) Bootstrap por cluster de corredor
            combos_corredor: dict[tuple[str, str], tuple[str, str]] = {}
            for ret in retransformacoes:
                for mod in modelos:
                    col = f"vmda_{mod}" if ret == "media_lognormal" else f"vmda_{mod}_mediana"
                    combos_corredor[(ret, mod)] = (col, "vmda_medido")
            boot_corredor = bootstrap_me(corredores, combos=combos_corredor, r_boot=R_BOOT, semente=SEMENTE)

            # (b) Bootstrap pareado por posto
            combos_posto: dict[tuple[str, str], tuple[str, str]] = {}
            for ret in retransformacoes:
                for mod in modelos:
                    col = f"vmda_{mod}" if ret == "media_lognormal" else f"vmda_{mod}_mediana"
                    combos_posto[(ret, mod)] = (col, "vmda_medido")
            boot_posto = bootstrap_me_posto(postos, combos=combos_posto, r_boot=R_BOOT, semente=SEMENTE)

            for ret in retransformacoes:
                for mod in modelos:
                    col = f"vmda_{mod}" if ret == "media_lognormal" else f"vmda_{mod}_mediana"
                    preds = [float(p[col]) for p in postos]

                    # Métricas de viés pontuais
                    m_vies = metricas_vies(preds, medidos)

                    # LOCO
                    _, res_l = loco(
                        postos,
                        col_pred_ou_erro=col,
                        col_medido="vmda_medido",
                        me_completo=m_vies["me"],
                    )

                    # Lastro benchmark nas linhas media_lognormal
                    if ret == "media_lognormal":
                        lastro_bench = localizar_lastro_benchmark(
                            linhas_metricas_raw,
                            caminho_metricas,
                            ano_base=ano,
                            esquema=esq,
                            modelo=mod,
                            me_calculado=m_vies["me"],
                        )
                    else:
                        lastro_bench = ""

                    nota = "poucos_corredores_ic_instavel" if n_corr_exp < 8 else ""

                    for unid in unidades:
                        b_info = boot_corredor[(ret, mod)] if unid == "corredor" else boot_posto[(ret, mod)]

                        linha = {
                            "ano_base": str(ano),
                            "recorte": RECORTE,
                            "esquema": str(esq),
                            "retransformacao": str(ret),
                            "modelo": str(mod),
                            "n": str(n_exp),
                            "n_corredores": str(n_corr_exp),
                            "unidade_reamostragem": unid,
                            "media_vmda_medido": formatar_decimal(m_vies["media_vmda_medido"], 2),
                            "me": formatar_decimal(m_vies["me"], 2),
                            "me_relativo": formatar_decimal(m_vies["me_relativo"], 4),
                            "mse": formatar_decimal(m_vies["mse"], 2),
                            "u_m": formatar_decimal(m_vies["u_m"], 4),
                            "erro_mediano": formatar_decimal(m_vies["erro_mediano"], 2),
                            "ic_inf_me": formatar_decimal(b_info["ic_inf_me"], 2),
                            "ic_sup_me": formatar_decimal(b_info["ic_sup_me"], 2),
                            "ic_contem_zero": b_info["ic_contem_zero"],
                            "loco_me_min": formatar_decimal(res_l["loco_me_min"], 2),
                            "loco_me_max": formatar_decimal(res_l["loco_me_max"], 2),
                            "loco_n_troca_sinal": str(res_l["loco_n_troca_sinal"]),
                            "r_boot": str(R_BOOT),
                            "semente": str(SEMENTE),
                            "validacao": "fora_da_amostra",
                            "lastro_me": "",
                            "lastro_me_benchmark": lastro_bench,
                            "nota": nota,
                        }
                        linhas_saida.append(linha)

    if len(linhas_saida) != 32:
        raise ValueError(f"Esperadas exatamente 32 linhas de saída, obtido {len(linhas_saida)}")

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
        "vies_criterio_b_resumo": {
            "caminho": caminho_relativo_ao_repo(caminho_resumo_orig),
            "sha256": sha_resumo_orig,
            "commit": commit,
        },
    }

    constantes_prov = {
        "r_boot": R_BOOT,
        "semente": SEMENTE,
        "recorte": RECORTE,
        "tipo": TIPO,
        "unidades_reamostragem": list(unidades),
        "anos_base": [a for a, _, _ in config_amostras],
        "esquemas": list(esquemas),
        "retransformacoes": list(retransformacoes),
        "modelos": list(modelos),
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
            "gate_1_reproducao_c2_2024": resultado_gate_1,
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
        "--caminho-resumo-orig",
        type=pathlib.Path,
        default=CSV_RESUMO_ORIG,
        help="Caminho para vies_criterio_b_resumo.csv",
    )
    parser.add_argument(
        "--saida-csv",
        type=pathlib.Path,
        default=SAIDA_CSV,
        help="Caminho para vies_criterio_b_resumo_euclid_exp.csv",
    )
    parser.add_argument(
        "--saida-prov",
        type=pathlib.Path,
        default=SAIDA_PROV,
        help="Caminho para vies_criterio_b_resumo_euclid_exp.prov.json",
    )
    args = parser.parse_args()

    return executar(
        caminho_benchmark=args.caminho_benchmark,
        caminho_metricas=args.caminho_metricas,
        caminho_resumo_orig=args.caminho_resumo_orig,
        saida_csv=args.saida_csv,
        saida_prov=args.saida_prov,
    )


if __name__ == "__main__":
    sys.exit(main())
