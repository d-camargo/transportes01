#!/usr/bin/env python3
"""Consolidação única dos contrastes pareados rede_exp − euclid_exp no PNCT/VMDa.

Trabalho `revista-transportes-anpet` (Orientador, 2026-12-02).
Gera a tabela de auditoria única com 12 linhas (2 anos-base × 2 esquemas × 3 métricas:
delta_geh, delta_rmse, delta_mae) para o recorte `principal_ge240` (n = 100 em 2024;
n = 94 em 2025_nt), por bootstrap pareado posto a posto (2000 réplicas, sementes
20261021 em 2024 e 20261019 em 2025_nt).

Decisões de projeto:
- 1: Topo stdlib-only (numpy entra lazy via delta_pareado_bootstrap); reutilização de
     bin/euclid_exp_substituicao.py e bin/network_kriging_benchmark_2025.py.
- 2: Uma semente por caso: forma de 3 argumentos para delta_rmse/delta_mae na ordem
     do CSV kriging_benchmark_justo.csv (2 casas, ROUND_HALF_UP, igual a
     euclid_exp_substituicao.py) e forma de 2 argumentos sobre geh_rede_exp/geh_euclid_exp
     ordenados por id_posto ascendente para delta_geh (4 casas, f"{x:.4f}", igual a
     kriging_benchmark_justo.py). Em LOOCV as ordens coincidem; em Bloco Corredor
     divergem (CSV ordenado por dobra, id_posto), sobre o mesmo conjunto de postos.
- 3: Gates duros de reconciliação (sys.exit(3)): G1 (RMSE/MAE vs euclid_exp_substituicao.csv),
     G2 (estimativa de delta_geh vs kriging_benchmark_justo_metricas.csv), G3 (IC de
     delta_geh 2024 vs kriging_benchmark_justo_metricas.csv) e registro G4 (IC antigo de
     delta_geh 2025_nt na semente 20261021 no .prov.json).
- 4: CSV contrastes_rede_vs_euclid_exp.csv com 12 linhas e 23 colunas na ordem definida.
- 5: Prov contrastes_rede_vs_euclid_exp.prov.json com entradas, constantes, ordem_postos,
     gates, ic_geh_2025_semente_benchmark, versoes.numpy e sha256.
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
from datetime import datetime, timezone
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.euclid_exp_substituicao import (  # noqa: E402
    CSV_BENCHMARK,
    CSV_METRICAS,
    DIR_RESULTADOS,
    QUANTIL_INF,
    QUANTIL_SUP,
    R_BOOT,
    RECORTE,
    SAIDA_SUBSTITUICAO_CSV,
    SEMENTE_2024,
    SEMENTE_2025,
    TIPO,
    calcular_sha256,
    formatar_decimal,
    ler_csv,
    obter_git_commit,
    selecionar_postos,
)

SAIDA_CSV = DIR_RESULTADOS / "contrastes_rede_vs_euclid_exp.csv"
SAIDA_PROV = DIR_RESULTADOS / "contrastes_rede_vs_euclid_exp.prov.json"

SCRIPT_REL = "bin/contrastes_rede_vs_euclid_exp.py"
FUNCAO_REF = "network_kriging_benchmark_2025.delta_pareado_bootstrap"
MODELO_A = "rede_exp"
MODELO_B = "euclid_exp"
NIVEL_CONFIANCA = "0.95"
TIPO_IC = "percentilico"
UNIDADE_REAMOSTRAGEM = "posto"
N_ESPERADOS: dict[str, int] = {"2024": 100, "2025_nt": 94}

CASOS: list[tuple[str, str, int]] = [
    ("2024", "loocv", SEMENTE_2024),
    ("2024", "bloco_corredor", SEMENTE_2024),
    ("2025_nt", "loocv", SEMENTE_2025),
    ("2025_nt", "bloco_corredor", SEMENTE_2025),
]

COLUNAS: list[str] = [
    "ano_base",
    "esquema",
    "recorte",
    "metrica",
    "modelo_a",
    "modelo_b",
    "estimativa",
    "ic_inf",
    "ic_sup",
    "unidade_metrica",
    "leitura",
    "nivel_confianca",
    "tipo_ic",
    "r_boot",
    "semente",
    "n_postos",
    "unidade_reamostragem",
    "script",
    "funcao",
    "arquivo_resultado",
    "chave_resultado",
    "sha256",
    "situacao",
]


def conferir_entradas() -> dict[str, dict[str, str]]:
    """Confere existência e SHA-256 das três entradas contra seus .prov.json vizinhos."""
    entradas_cfg = [
        ("kriging_benchmark_justo", CSV_BENCHMARK),
        ("kriging_benchmark_justo_metricas", CSV_METRICAS),
        ("euclid_exp_substituicao", SAIDA_SUBSTITUICAO_CSV),
    ]
    resultado: dict[str, dict[str, str]] = {}
    for chave, caminho_csv in entradas_cfg:
        if not caminho_csv.exists():
            print(f"ERRO DURO: arquivo de entrada ausente: {caminho_csv}", file=sys.stderr)
            sys.exit(3)
        caminho_prov = caminho_csv.with_suffix(".prov.json")
        if not caminho_prov.exists():
            print(f"ERRO DURO: prov vizinho ausente para: {caminho_csv}", file=sys.stderr)
            sys.exit(3)

        sha_calculado = calcular_sha256(caminho_csv)
        with open(caminho_prov, encoding="utf-8") as f:
            prov_data = json.load(f)

        sha_esperado = prov_data.get("csv_sha256") or prov_data.get("sha256")
        if not sha_esperado or sha_calculado != sha_esperado:
            print(
                f"ERRO DURO: divergência de sha256 em {caminho_csv.name}:\n"
                f"  esperado no prov: {sha_esperado}\n"
                f"  obtido no disco:  {sha_calculado}",
                file=sys.stderr,
            )
            sys.exit(3)

        resultado[chave] = {
            "caminho": str(caminho_csv.relative_to(ROOT)),
            "sha256": sha_calculado,
            "commit": prov_data.get("commit", ""),
        }
    return resultado


def _buscar_linha_unica(
    linhas: list[dict[str, str]],
    filtro: dict[str, str],
    descricao: str,
) -> dict[str, str]:
    """Localiza exatamente uma linha que satisfaz o filtro exato; erro duro caso contrário."""
    encontradas = [
        r for r in linhas if all(r.get(k, "").strip() == v for k, v in filtro.items())
    ]
    if len(encontradas) != 1:
        print(
            f"ERRO DURO: esperava 1 linha em {descricao} para {filtro}, obtido={len(encontradas)}",
            file=sys.stderr,
        )
        sys.exit(3)
    return encontradas[0]


def _classificar_leitura(ic_inf: float, ic_sup: float) -> str:
    """Classifica o contraste segundo o IC 95% (negativo favorece rede_exp)."""
    if ic_sup < 0:
        return "melhor"
    if ic_inf > 0:
        return "pior"
    return "empate"


def _formatar_chave(filtro: dict[str, str]) -> str:
    """Formata filtro no padrão k=v;k=v de bootstrap_bloco_2024_auditoria.csv."""
    return ";".join(f"{k}={v}" for k, v in filtro.items())


def executar() -> int:
    """Recalcula, reconcilia (G1–G3) e grava contrastes_rede_vs_euclid_exp.csv + .prov.json."""
    entradas_prov = conferir_entradas()

    linhas_bench = ler_csv(CSV_BENCHMARK)
    linhas_metr = ler_csv(CSV_METRICAS)
    linhas_sub = ler_csv(SAIDA_SUBSTITUICAO_CSV)

    import numpy as np

    from bin.network_kriging_benchmark_2025 import delta_pareado_bootstrap

    arq_sub_rel = entradas_prov["euclid_exp_substituicao"]["caminho"]
    sha_sub = entradas_prov["euclid_exp_substituicao"]["sha256"]
    arq_metr_rel = entradas_prov["kriging_benchmark_justo_metricas"]["caminho"]
    sha_metr = entradas_prov["kriging_benchmark_justo_metricas"]["sha256"]

    linhas_saida: list[dict[str, str]] = []
    g1_itens: dict[str, dict[str, Any]] = {}
    g2_itens: dict[str, dict[str, Any]] = {}
    g3_itens: dict[str, dict[str, Any]] = {}
    ic_geh_2025_bench: dict[str, dict[str, Any]] = {}
    ordem_coincide_por_caso: dict[str, bool] = {}

    for ano_base, esquema, semente in CASOS:
        caso_id = f"{ano_base}_{esquema}"
        pts = selecionar_postos(linhas_bench, ano_base, esquema)
        n = len(pts)
        n_esperado = N_ESPERADOS[ano_base]
        if n != n_esperado:
            print(
                f"ERRO DURO: n_postos={n} em {caso_id}, esperado={n_esperado}",
                file=sys.stderr,
            )
            sys.exit(3)

        pts_geh = sorted(pts, key=lambda p: p["id_posto"])
        ids_vmda = [p["id_posto"] for p in pts]
        ids_geh = [p["id_posto"] for p in pts_geh]
        assert len(ids_vmda) == len(set(ids_vmda)), f"id_posto duplicado em {caso_id}"
        assert len(ids_geh) == len(set(ids_geh)), f"id_posto duplicado em GEH de {caso_id}"
        assert set(ids_geh) == set(ids_vmda), (
            f"Conjunto de id_posto diverge entre GEH e RMSE/MAE em {caso_id}"
        )
        assert len(ids_geh) == len(ids_vmda) == n, (
            f"Tamanho de id_posto diverge em {caso_id}: "
            f"geh={len(ids_geh)}, vmda={len(ids_vmda)}, n={n}"
        )
        ordem_coincide_por_caso[caso_id] = ids_geh == ids_vmda

        # 1. ΔRMSE e ΔMAE — forma de 3 argumentos na ordem do CSV (idêntica a euclid_exp_substituicao.py)
        med = [float(p["vmda_medido"]) for p in pts]
        rede = [float(p["vmda_rede_exp"]) for p in pts]
        exp = [float(p["vmda_euclid_exp"]) for p in pts]
        res_vmda = delta_pareado_bootstrap(med, rede, exp, r_boot=R_BOOT, semente=semente)

        delta_rmse_str = formatar_decimal(res_vmda.delta_rmse, 2)
        ic_inf_rmse_str = formatar_decimal(res_vmda.ic_delta_rmse[0], 2)
        ic_sup_rmse_str = formatar_decimal(res_vmda.ic_delta_rmse[1], 2)
        leitura_rmse = _classificar_leitura(res_vmda.ic_delta_rmse[0], res_vmda.ic_delta_rmse[1])

        delta_mae_str = formatar_decimal(res_vmda.delta_mae, 2)
        ic_inf_mae_str = formatar_decimal(res_vmda.ic_delta_mae[0], 2)
        ic_sup_mae_str = formatar_decimal(res_vmda.ic_delta_mae[1], 2)
        leitura_mae = _classificar_leitura(res_vmda.ic_delta_mae[0], res_vmda.ic_delta_mae[1])

        # 2. ΔGEH — forma de 2 argumentos sobre geh_rede_exp e geh_euclid_exp
        # ordenados por id_posto ascendente (idêntica a kriging_benchmark_justo.py)
        geh_rede = [float(p["geh_rede_exp"]) for p in pts_geh]
        geh_exp = [float(p["geh_euclid_exp"]) for p in pts_geh]
        res_geh = delta_pareado_bootstrap(geh_rede, geh_exp, r_boot=R_BOOT, semente=semente)

        delta_geh_str = f"{res_geh.delta_geh_medio:.4f}"
        ic_inf_geh_str = f"{res_geh.ic_inf_geh:.4f}"
        ic_sup_geh_str = f"{res_geh.ic_sup_geh:.4f}"
        leitura_geh = _classificar_leitura(res_geh.ic_inf_geh, res_geh.ic_sup_geh)

        # Gate G1: reconciliação RMSE/MAE + metadados com euclid_exp_substituicao.csv
        filtro_sub = {
            "ano_base": ano_base,
            "esquema": esquema,
            "recorte": RECORTE,
        }
        row_sub = _buscar_linha_unica(linhas_sub, filtro_sub, "euclid_exp_substituicao.csv")

        esp_g1 = {
            "delta_rmse": row_sub["delta_rmse"],
            "ic_inf_rmse": row_sub["ic_inf_rmse"],
            "ic_sup_rmse": row_sub["ic_sup_rmse"],
            "delta_mae": row_sub["delta_mae"],
            "ic_inf_mae": row_sub["ic_inf_mae"],
            "ic_sup_mae": row_sub["ic_sup_mae"],
            "semente": row_sub["semente"],
            "r_boot": row_sub["r_boot"],
            "n_postos": row_sub["n_postos"],
        }
        obt_g1 = {
            "delta_rmse": delta_rmse_str,
            "ic_inf_rmse": ic_inf_rmse_str,
            "ic_sup_rmse": ic_sup_rmse_str,
            "delta_mae": delta_mae_str,
            "ic_inf_mae": ic_inf_mae_str,
            "ic_sup_mae": ic_sup_mae_str,
            "semente": str(semente),
            "r_boot": str(R_BOOT),
            "n_postos": str(n),
        }
        for campo in esp_g1:
            if esp_g1[campo] != obt_g1[campo]:
                print(
                    f"ERRO DURO: Gate G1 falhou em {caso_id} campo {campo}: "
                    f"esperado={esp_g1[campo]}, obtido={obt_g1[campo]}",
                    file=sys.stderr,
                )
                sys.exit(3)
        g1_itens[caso_id] = {"esperado": esp_g1, "obtido": obt_g1, "aprovado": True}

        # Gate G2: estimativa de ΔGEH com kriging_benchmark_justo_metricas.csv
        filtro_metr = {
            "ano_base": ano_base,
            "recorte": RECORTE,
            "esquema": esquema,
            "tipo": TIPO,
            "bloco_oficial": "todos",
            "modelo": MODELO_A,
            "comparador": MODELO_B,
        }
        row_metr = _buscar_linha_unica(
            linhas_metr, filtro_metr, "kriging_benchmark_justo_metricas.csv"
        )

        esp_g2 = {"delta_geh": row_metr["delta_geh"]}
        obt_g2 = {"delta_geh": delta_geh_str}
        if esp_g2["delta_geh"] != obt_g2["delta_geh"]:
            print(
                f"ERRO DURO: Gate G2 falhou em {caso_id} campo delta_geh: "
                f"esperado={esp_g2['delta_geh']}, obtido={obt_g2['delta_geh']}",
                file=sys.stderr,
            )
            sys.exit(3)
        g2_itens[caso_id] = {"esperado": esp_g2, "obtido": obt_g2, "aprovado": True}

        # Gate G3 (2024) e registro G4 (2025_nt)
        if ano_base == "2024":
            esp_g3 = {"ic_inf": row_metr["ic_inf"], "ic_sup": row_metr["ic_sup"]}
            obt_g3 = {"ic_inf": ic_inf_geh_str, "ic_sup": ic_sup_geh_str}
            for campo in ("ic_inf", "ic_sup"):
                if esp_g3[campo] != obt_g3[campo]:
                    print(
                        f"ERRO DURO: Gate G3 falhou em {caso_id} campo {campo}: "
                        f"esperado={esp_g3[campo]}, obtido={obt_g3[campo]}",
                        file=sys.stderr,
                    )
                    sys.exit(3)
            g3_itens[caso_id] = {"esperado": esp_g3, "obtido": obt_g3, "aprovado": True}
            situacao_geh = "reproduz"
        else:
            ic_geh_2025_bench[esquema] = {
                "semente_benchmark": SEMENTE_2024,
                "delta_geh": row_metr["delta_geh"],
                "ic_inf": row_metr["ic_inf"],
                "ic_sup": row_metr["ic_sup"],
                "semente_nova": semente,
                "ic_inf_novo": ic_inf_geh_str,
                "ic_sup_novo": ic_sup_geh_str,
            }
            situacao_geh = "ic_novo_semente_20261019"

        base_comum = {
            "ano_base": ano_base,
            "esquema": esquema,
            "recorte": RECORTE,
            "modelo_a": MODELO_A,
            "modelo_b": MODELO_B,
            "nivel_confianca": NIVEL_CONFIANCA,
            "tipo_ic": TIPO_IC,
            "r_boot": str(R_BOOT),
            "semente": str(semente),
            "n_postos": str(n),
            "unidade_reamostragem": UNIDADE_REAMOSTRAGEM,
            "script": SCRIPT_REL,
            "funcao": FUNCAO_REF,
        }

        chave_metr = _formatar_chave(filtro_metr)
        chave_sub = _formatar_chave(filtro_sub)

        linhas_saida.append(
            {
                **base_comum,
                "metrica": "delta_geh",
                "estimativa": delta_geh_str,
                "ic_inf": ic_inf_geh_str,
                "ic_sup": ic_sup_geh_str,
                "unidade_metrica": "geh",
                "leitura": leitura_geh,
                "arquivo_resultado": arq_metr_rel,
                "chave_resultado": chave_metr,
                "sha256": sha_metr,
                "situacao": situacao_geh,
            }
        )
        linhas_saida.append(
            {
                **base_comum,
                "metrica": "delta_rmse",
                "estimativa": delta_rmse_str,
                "ic_inf": ic_inf_rmse_str,
                "ic_sup": ic_sup_rmse_str,
                "unidade_metrica": "veic_dia",
                "leitura": leitura_rmse,
                "arquivo_resultado": arq_sub_rel,
                "chave_resultado": chave_sub,
                "sha256": sha_sub,
                "situacao": "reproduz",
            }
        )
        linhas_saida.append(
            {
                **base_comum,
                "metrica": "delta_mae",
                "estimativa": delta_mae_str,
                "ic_inf": ic_inf_mae_str,
                "ic_sup": ic_sup_mae_str,
                "unidade_metrica": "veic_dia",
                "leitura": leitura_mae,
                "arquivo_resultado": arq_sub_rel,
                "chave_resultado": chave_sub,
                "sha256": sha_sub,
                "situacao": "reproduz",
            }
        )

    with open(SAIDA_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS)
        writer.writeheader()
        writer.writerows(linhas_saida)

    sha_saida = calcular_sha256(SAIDA_CSV)
    prov = {
        "script": SCRIPT_REL,
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": obter_git_commit(),
        "entradas": entradas_prov,
        "constantes": {
            "recorte": RECORTE,
            "tipo": TIPO,
            "r_boot": R_BOOT,
            "semente_2024": SEMENTE_2024,
            "semente_2025": SEMENTE_2025,
            "quantil_inf": QUANTIL_INF,
            "quantil_sup": QUANTIL_SUP,
            "nivel_confianca": 0.95,
            "n_esperados": N_ESPERADOS,
        },
        "ordem_postos": {
            "delta_geh": "id_posto ascendente (igual a bin/kriging_benchmark_justo.py)",
            "delta_rmse_mae": (
                "ordem do CSV kriging_benchmark_justo.csv "
                "(dobra, id_posto; igual a bin/euclid_exp_substituicao.py)"
            ),
            "coincide_por_caso": ordem_coincide_por_caso,
            "nota": (
                "O conjunto de id_posto é idêntico nas três métricas em todos os casos. "
                "Em LOOCV a ordem coincide (dobra == id_posto); em Bloco Corredor a ordem "
                "diverge porque dobra == br no CSV, de modo que ΔGEH (ordenado por id_posto) "
                "e ΔRMSE/ΔMAE (ordem do CSV) usam a mesma semente sobre permutações "
                "distintas do mesmo conjunto de postos."
            ),
        },
        "gates": {
            "G1": {"itens": g1_itens, "aprovado": True},
            "G2": {"itens": g2_itens, "aprovado": True},
            "G3": {"itens": g3_itens, "aprovado": True},
        },
        "ic_geh_2025_semente_benchmark": ic_geh_2025_bench,
        "versoes": {
            "numpy": np.__version__,
        },
        "csv_sha256": sha_saida,
        "sha256": sha_saida,
        "linhas": len(linhas_saida),
    }

    with open(SAIDA_PROV, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"OK: gerado {SAIDA_CSV.relative_to(ROOT)} (sha256={sha_saida}, linhas={len(linhas_saida)})")
    return 0


def main() -> int:
    return executar()


if __name__ == "__main__":
    sys.exit(main())
