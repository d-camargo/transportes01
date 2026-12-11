#!/usr/bin/env python3
"""ΔRMSE pareado por cluster de corredor com agregação por corredor explícita (R5-01, parecer 05).

Consolida, sem reexecutar o benchmark de kriging:
1. Decomposição do Bloco Corredor de 2024 (n=60 postos, 10 corredores) por corredor:
   SSE e RMSE dos modelos rede_exp e euclid_c2, e o delta_rmse por corredor
   (descrição, não estimando do efeito);
2. Resumo agregado sobre o conjunto de postos dos corredores sorteados
   (RMSE_agregado = sqrt(Σ SSE / Σ n)), com delta_rmse e IC 95% percentil
   (R=2000 réplicas, semente 20261021). Reconcilia exatamente com a linha já
   publicada em bootstrap_cluster_corredor_2024.csv (commit 69cc050).

Gera:
- bases/pnct-vmda/resultados/bootstrap_cluster_rmse_2024.csv (+ .prov.json)
- bases/pnct-vmda/resultados/bootstrap_cluster_rmse_2024_resumo.csv (+ .prov.json)

Roda exclusivamente com a biblioteca padrão (stdlib-only).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
import pathlib
import sys
from typing import Any, Sequence

from bin.pnct_caminhos import (
    resultados_dir as pnct_resultados_dir,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.bootstrap_cluster_corredor import (
    ANO_BASE,
    CSV_BENCHMARK,
    CSV_METRICAS,
    MODELO_A,
    MODELO_B,
    R_BOOT,
    RECORTE,
    RESULTADOS,
    SEMENTE,
    TIPO,
    agrupar_corredores,
    bootstrap_cluster,
    calcular_sha256,
    estatisticas,
    formatar_decimal,
    gravar_csv,
    obter_git_commit,
    percentil,
    prov_vizinho,
    selecionar,
)

FONTE_BOOT_CORREDOR: pathlib.Path = ROOT / "bin" / "bootstrap_cluster_corredor.py"
CSV_BOOT_CORREDOR: pathlib.Path = RESULTADOS / "bootstrap_cluster_corredor_2024.csv"

CSV_SAIDA_CORREDOR: pathlib.Path = RESULTADOS / "bootstrap_cluster_rmse_2024.csv"
CSV_SAIDA_RESUMO: pathlib.Path = RESULTADOS / "bootstrap_cluster_rmse_2024_resumo.csv"

ESTIMANDO: str = "rmse_agregado_sobre_postos"

COLUNAS_CORREDOR: tuple[str, ...] = (
    "ano_base",
    "esquema",
    "recorte",
    "tipo",
    "modelo_a",
    "modelo_b",
    "br",
    "n_postos",
    "sse_rede_exp",
    "sse_euclid_c2",
    "rmse_rede_exp",
    "rmse_euclid_c2",
    "delta_rmse",
)

COLUNAS_RESUMO: tuple[str, ...] = (
    "ano_base",
    "esquema",
    "recorte",
    "tipo",
    "modelo_a",
    "modelo_b",
    "n_postos",
    "n_unidades",
    "rmse_rede_exp",
    "rmse_euclid_c2",
    "delta_rmse",
    "ic95_inf",
    "ic95_sup",
    "unidade_reamostragem",
    "r_boot",
    "semente",
    "metodo_ic",
    "estimando",
    "n_corredores_delta_positivo",
)


# ---------------------------------------------------------------------------
# Funções puras (Decisões 3 e 4)
# ---------------------------------------------------------------------------

def agregar_por_corredor(
    corredores: Sequence[Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Calcula métricas de erro por corredor no Bloco Corredor (Decisão 3).

    Para cada corredor em corredores:
    - br: string do código da BR;
    - n_postos: número de postos do corredor (int);
    - sse_rede_exp: float, soma dos erros quadráticos do modelo_a (rede_exp);
    - sse_euclid_c2: float, soma dos erros quadráticos do modelo_b (euclid_c2);
    - rmse_rede_exp: float, sqrt(sse_rede_exp / n_postos);
    - rmse_euclid_c2: float, sqrt(sse_euclid_c2 / n_postos);
    - delta_rmse: float, rmse_rede_exp - rmse_euclid_c2.

    Erro = vmda_modelo - vmda_medido, como em estatísticas.
    """
    if not corredores:
        raise ValueError("corredores não pode ser vazio")

    resultado: list[dict[str, Any]] = []
    for corr in corredores:
        n = len(corr)
        if n == 0:
            raise ValueError("corredor não pode ser vazio")

        br = str(corr[0].get("br", "")).strip()
        if not br:
            raise ValueError("linha com br vazio ao agregar por corredor")

        for p in corr:
            p_br = str(p.get("br", "")).strip()
            if p_br != br:
                raise ValueError(
                    f"posto com br divergente no corredor {br}: {p_br}"
                )

        sse_a = 0.0
        sse_b = 0.0
        for p in corr:
            vmda_med = float(p["vmda_medido"])
            vmda_a = float(p[f"vmda_{MODELO_A}"])
            vmda_b = float(p[f"vmda_{MODELO_B}"])
            err_a = vmda_a - vmda_med
            err_b = vmda_b - vmda_med
            sse_a += err_a * err_a
            sse_b += err_b * err_b

        rmse_a = math.sqrt(sse_a / n)
        rmse_b = math.sqrt(sse_b / n)
        delta_rmse = rmse_a - rmse_b

        resultado.append(
            {
                "br": br,
                "n_postos": n,
                "sse_rede_exp": sse_a,
                "sse_euclid_c2": sse_b,
                "rmse_rede_exp": rmse_a,
                "rmse_euclid_c2": rmse_b,
                "delta_rmse": delta_rmse,
            }
        )

    return resultado


def rmse_agregado(
    agregados: Sequence[dict[str, Any]],
) -> tuple[float, float, float]:
    """Calcula (rmse_a, rmse_b, delta) a partir das somas Σ sse / Σ n dos corredores (Decisão 3)."""
    if not agregados:
        raise ValueError("agregados não pode ser vazio")

    soma_n = sum(int(a["n_postos"]) for a in agregados)
    if soma_n == 0:
        raise ValueError("soma de n_postos não pode ser zero")

    soma_sse_a = sum(float(a["sse_rede_exp"]) for a in agregados)
    soma_sse_b = sum(float(a["sse_euclid_c2"]) for a in agregados)

    rmse_a = math.sqrt(soma_sse_a / soma_n)
    rmse_b = math.sqrt(soma_sse_b / soma_n)
    delta = rmse_a - rmse_b
    return rmse_a, rmse_b, delta


def reconciliar_agregado(delta_agregado: float, pontual_rmse: float) -> None:
    """Reconciliação 4(a): rmse_agregado vs estatisticas(bloco)[1]."""
    diff = abs(delta_agregado - pontual_rmse)
    if diff >= 1e-6:
        raise ValueError(
            f"reconciliação (a) falhou: delta agregado ({delta_agregado}) "
            f"!= estatísticas ({pontual_rmse}) (|diff|={diff:.2e} >= 1e-6)"
        )


def reconciliar_metricas(
    rmse_a: float,
    rmse_b: float,
    linhas_metricas: Sequence[dict[str, Any]],
) -> dict[str, str]:
    """Reconciliação 4(b): rmse_a e rmse_b contra kriging_benchmark_justo_metricas.csv."""
    linhas_bloco = [
        m
        for m in linhas_metricas
        if str(m.get("ano_base", "")).strip() == ANO_BASE
        and str(m.get("recorte", "")).strip() == RECORTE
        and str(m.get("esquema", "")).strip() == "bloco_corredor"
        and str(m.get("tipo", "")).strip() == TIPO
        and str(m.get("bloco_oficial", "")).strip() == "todos"
    ]
    m_rede = [
        m
        for m in linhas_bloco
        if str(m.get("modelo", "")).strip() == MODELO_A
        and str(m.get("comparador", "")).strip() == ""
    ]
    m_euclid = [
        m
        for m in linhas_bloco
        if str(m.get("modelo", "")).strip() == MODELO_B
        and str(m.get("comparador", "")).strip() == ""
    ]
    if len(m_rede) != 1 or len(m_euclid) != 1:
        raise ValueError(
            f"linhas de modelos não encontradas em métricas: "
            f"{MODELO_A}={len(m_rede)}, {MODELO_B}={len(m_euclid)}"
        )

    rmse_pub_a = Decimal(str(m_rede[0].get("rmse", "")).strip())
    rmse_pub_b = Decimal(str(m_euclid[0].get("rmse", "")).strip())
    calc_rmse_a = Decimal(formatar_decimal(rmse_a, 2))
    calc_rmse_b = Decimal(formatar_decimal(rmse_b, 2))

    if abs(calc_rmse_a - rmse_pub_a) > Decimal("0.01"):
        raise ValueError(
            f"reconciliação (b) falhou para {MODELO_A}: "
            f"calculado ({calc_rmse_a}) != publicado ({rmse_pub_a})"
        )
    if abs(calc_rmse_b - rmse_pub_b) > Decimal("0.01"):
        raise ValueError(
            f"reconciliação (b) falhou para {MODELO_B}: "
            f"calculado ({calc_rmse_b}) != publicado ({rmse_pub_b})"
        )

    return {
        f"rmse_{MODELO_A}": str(rmse_pub_a),
        f"rmse_{MODELO_B}": str(rmse_pub_b),
    }


def reconciliar_resumo(
    delta_str: str,
    ic95_inf_str: str,
    ic95_sup_str: str,
    linhas_boot: Sequence[dict[str, Any]],
) -> dict[str, str]:
    """Reconciliação 4(c): delta e IC contra a linha delta_rmse de bootstrap_cluster_corredor_2024.csv."""
    linhas_delta_rmse = [
        b
        for b in linhas_boot
        if str(b.get("ano_base", "")).strip() == ANO_BASE
        and str(b.get("esquema", "")).strip() == "bloco_corredor"
        and str(b.get("recorte", "")).strip() == RECORTE
        and str(b.get("tipo", "")).strip() == TIPO
        and str(b.get("modelo_a", "")).strip() == MODELO_A
        and str(b.get("modelo_b", "")).strip() == MODELO_B
        and str(b.get("metrica", "")).strip() == "delta_rmse"
        and str(b.get("unidade_reamostragem", "")).strip() == "corredor"
    ]
    if len(linhas_delta_rmse) != 1:
        raise ValueError(
            f"esperada exatamente 1 linha metrica=delta_rmse e "
            f"unidade_reamostragem=corredor em bootstrap_cluster_corredor_2024.csv; "
            f"encontradas {len(linhas_delta_rmse)}"
        )

    alvo = linhas_delta_rmse[0]
    pub_delta = str(alvo.get("delta", "")).strip()
    pub_inf = str(alvo.get("ic95_inf", "")).strip()
    pub_sup = str(alvo.get("ic95_sup", "")).strip()

    if str(delta_str).strip() != pub_delta:
        raise ValueError(
            f"reconciliação (c) falhou para delta: "
            f"calculado ({delta_str}) != publicado ({pub_delta})"
        )
    if str(ic95_inf_str).strip() != pub_inf:
        raise ValueError(
            f"reconciliação (c) falhou para ic95_inf: "
            f"calculado ({ic95_inf_str}) != publicado ({pub_inf})"
        )
    if str(ic95_sup_str).strip() != pub_sup:
        raise ValueError(
            f"reconciliação (c) falhou para ic95_sup: "
            f"calculado ({ic95_sup_str}) != publicado ({pub_sup})"
        )

    return {
        "delta": pub_delta,
        "ic95_inf": pub_inf,
        "ic95_sup": pub_sup,
    }


# ---------------------------------------------------------------------------
# I/O e execução principal
# ---------------------------------------------------------------------------

def _ler_json(caminho: pathlib.Path) -> dict[str, Any]:
    with open(caminho, "r", encoding="utf-8") as f:
        return json.load(f)


def _ler_csv(caminho: pathlib.Path) -> list[dict[str, str]]:
    with open(caminho, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def validar_entradas(
    caminhos_csv: Sequence[pathlib.Path],
) -> dict[pathlib.Path, str]:
    """Confere que arquivos e seus .prov.json existem e valida o sha256 de cada CSV contra seu .prov.json (Decisão 2)."""
    shas: dict[pathlib.Path, str] = {}
    for caminho_csv in caminhos_csv:
        if not caminho_csv.exists():
            raise FileNotFoundError(f"arquivo de entrada não encontrado: {caminho_csv}")
        p_prov = prov_vizinho(caminho_csv)
        if not p_prov.exists():
            raise FileNotFoundError(f"prov.json vizinho não encontrado: {p_prov}")
        prov = _ler_json(p_prov)
        esperado = prov.get("csv_sha256")
        calculado = calcular_sha256(caminho_csv)
        if calculado != esperado:
            raise ValueError(
                f"SHA-256 divergente em {caminho_csv.name}!\n"
                f"  Esperado (.prov.json): {esperado}\n"
                f"  Calculado no arquivo:  {calculado}"
            )
        shas[caminho_csv] = calculado
    return shas


def executar(
    resultados_dir: pathlib.Path | None = None,
    csv_benchmark: pathlib.Path | None = None,
    csv_metricas: pathlib.Path | None = None,
    csv_boot_corredor: pathlib.Path | None = None,
    csv_saida_corredor: pathlib.Path | None = None,
    csv_saida_resumo: pathlib.Path | None = None,
) -> int:
    res_dir = resultados_dir if resultados_dir is not None else pnct_resultados_dir()
    caminho_benchmark = csv_benchmark if csv_benchmark is not None else res_dir / "kriging_benchmark_justo.csv"
    caminho_metricas = csv_metricas if csv_metricas is not None else res_dir / "kriging_benchmark_justo_metricas.csv"
    caminho_boot_corredor = csv_boot_corredor if csv_boot_corredor is not None else res_dir / "bootstrap_cluster_corredor_2024.csv"
    caminho_saida_corredor = csv_saida_corredor if csv_saida_corredor is not None else res_dir / "bootstrap_cluster_rmse_2024.csv"
    caminho_saida_resumo = csv_saida_resumo if csv_saida_resumo is not None else res_dir / "bootstrap_cluster_rmse_2024_resumo.csv"

    commit = obter_git_commit(ROOT)
    prov_saida_corredor = prov_vizinho(caminho_saida_corredor)
    prov_saida_resumo = prov_vizinho(caminho_saida_resumo)

    if not FONTE_BOOT_CORREDOR.exists():
        print(
            f"ERRO: arquivo de fonte não encontrado: {FONTE_BOOT_CORREDOR}",
            file=sys.stderr,
        )
        return 1

    caminhos_entrada_csv = (
        caminho_benchmark,
        caminho_metricas,
        caminho_boot_corredor,
    )

    try:
        shas = validar_entradas(caminhos_entrada_csv)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERRO DURO: {e}", file=sys.stderr)
        return 1

    prov_bench = _ler_json(prov_vizinho(caminho_benchmark))
    prov_metr = _ler_json(prov_vizinho(caminho_metricas))
    prov_boot = _ler_json(prov_vizinho(caminho_boot_corredor))

    try:
        linhas_bench = _ler_csv(caminho_benchmark)
        linhas_metr = _ler_csv(caminho_metricas)
        linhas_boot = _ler_csv(caminho_boot_corredor)

        bloco_linhas = selecionar(linhas_bench, "bloco_corredor")
        corredores = agrupar_corredores(bloco_linhas)

        pontual_geh, pontual_rmse = estatisticas(bloco_linhas)
        agregados = agregar_por_corredor(corredores)
        rmse_a, rmse_b, delta_agregado = rmse_agregado(agregados)

        # 4(a) Reconciliação com estatisticas(bloco)[1]
        reconciliar_agregado(delta_agregado, pontual_rmse)

        # 4(b) Reconciliação com kriging_benchmark_justo_metricas.csv
        reconciliar_metricas(rmse_a, rmse_b, linhas_metr)

        # Bootstrap por cluster para obter IC do delta_rmse
        boot_geh, boot_rmse = bootstrap_cluster(corredores, R_BOOT, SEMENTE)
        ic_rmse_inf = percentil(boot_rmse, 0.025)
        ic_rmse_sup = percentil(boot_rmse, 0.975)

        delta_str = formatar_decimal(delta_agregado, 2)
        ic95_inf_str = formatar_decimal(ic_rmse_inf, 2)
        ic95_sup_str = formatar_decimal(ic_rmse_sup, 2)

        # 4(c) Reconciliação com bootstrap_cluster_corredor_2024.csv
        reconciliar_resumo(delta_str, ic95_inf_str, ic95_sup_str, linhas_boot)

        # Saída 1: bootstrap_cluster_rmse_2024.csv
        linhas_saida_corredor: list[dict[str, Any]] = []
        for r in agregados:
            linhas_saida_corredor.append(
                {
                    "ano_base": ANO_BASE,
                    "esquema": "bloco_corredor",
                    "recorte": RECORTE,
                    "tipo": TIPO,
                    "modelo_a": MODELO_A,
                    "modelo_b": MODELO_B,
                    "br": r["br"],
                    "n_postos": r["n_postos"],
                    "sse_rede_exp": formatar_decimal(r["sse_rede_exp"], 2),
                    "sse_euclid_c2": formatar_decimal(r["sse_euclid_c2"], 2),
                    "rmse_rede_exp": formatar_decimal(r["rmse_rede_exp"], 2),
                    "rmse_euclid_c2": formatar_decimal(r["rmse_euclid_c2"], 2),
                    "delta_rmse": formatar_decimal(r["delta_rmse"], 2),
                }
            )

        # Saída 2: bootstrap_cluster_rmse_2024_resumo.csv
        n_corredores_delta_positivo = sum(
            1 for r in linhas_saida_corredor if Decimal(r["delta_rmse"]) > 0
        )
        linhas_saida_resumo: list[dict[str, Any]] = [
            {
                "ano_base": ANO_BASE,
                "esquema": "bloco_corredor",
                "recorte": RECORTE,
                "tipo": TIPO,
                "modelo_a": MODELO_A,
                "modelo_b": MODELO_B,
                "n_postos": len(bloco_linhas),
                "n_unidades": len(corredores),
                "rmse_rede_exp": formatar_decimal(rmse_a, 2),
                "rmse_euclid_c2": formatar_decimal(rmse_b, 2),
                "delta_rmse": delta_str,
                "ic95_inf": ic95_inf_str,
                "ic95_sup": ic95_sup_str,
                "unidade_reamostragem": "corredor",
                "r_boot": R_BOOT,
                "semente": SEMENTE,
                "metodo_ic": "percentil",
                "estimando": ESTIMANDO,
                "n_corredores_delta_positivo": n_corredores_delta_positivo,
            }
        ]

    except ValueError as e:
        print(f"ERRO DURO: {e}", file=sys.stderr)
        return 1

    sha_corredor = gravar_csv(
        caminho_saida_corredor, COLUNAS_CORREDOR, linhas_saida_corredor
    )
    sha_resumo = gravar_csv(
        caminho_saida_resumo, COLUNAS_RESUMO, linhas_saida_resumo
    )

    entradas = {
        "kriging_benchmark_justo": {
            "caminho": str(caminho_benchmark.resolve()),
            "sha256": shas[caminho_benchmark],
            "commit": prov_bench.get("commit", ""),
        },
        "kriging_benchmark_justo_prov": {
            "caminho": str(prov_vizinho(caminho_benchmark).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_benchmark)),
        },
        "kriging_benchmark_justo_metricas": {
            "caminho": str(caminho_metricas.resolve()),
            "sha256": shas[caminho_metricas],
            "commit": prov_metr.get("commit", ""),
        },
        "kriging_benchmark_justo_metricas_prov": {
            "caminho": str(prov_vizinho(caminho_metricas).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_metricas)),
        },
        "bootstrap_cluster_corredor": {
            "caminho": str(caminho_boot_corredor.resolve()),
            "sha256": shas[caminho_boot_corredor],
            "commit": prov_boot.get("commit", ""),
        },
        "bootstrap_cluster_corredor_prov": {
            "caminho": str(prov_vizinho(caminho_boot_corredor).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_boot_corredor)),
        },
        "bootstrap_cluster_corredor_fonte": {
            "caminho": str(FONTE_BOOT_CORREDOR.resolve()),
            "sha256": calcular_sha256(FONTE_BOOT_CORREDOR),
        },
    }

    constantes_corredor = {
        "ano_base": ANO_BASE,
        "esquema": "bloco_corredor",
        "recorte": RECORTE,
        "tipo": TIPO,
        "modelo_a": MODELO_A,
        "modelo_b": MODELO_B,
    }
    prov_corredor = {
        "script": "bin/bootstrap_cluster_rmse_2024.py",
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes_corredor,
        "csv_sha256": sha_corredor,
        "sha256": sha_corredor,
        "linhas": len(linhas_saida_corredor),
    }
    with open(prov_saida_corredor, "w", encoding="utf-8") as f:
        json.dump(prov_corredor, f, indent=2, ensure_ascii=False)
        f.write("\n")

    constantes_resumo = {
        "ano_base": ANO_BASE,
        "esquema": "bloco_corredor",
        "recorte": RECORTE,
        "tipo": TIPO,
        "modelo_a": MODELO_A,
        "modelo_b": MODELO_B,
        "r_boot": R_BOOT,
        "semente": SEMENTE,
        "metodo_ic": "percentil",
        "estimando": ESTIMANDO,
    }
    prov_resumo = {
        "script": "bin/bootstrap_cluster_rmse_2024.py",
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes_resumo,
        "csv_sha256": sha_resumo,
        "sha256": sha_resumo,
        "linhas": len(linhas_saida_resumo),
    }
    with open(prov_saida_resumo, "w", encoding="utf-8") as f:
        json.dump(prov_resumo, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"OK: {len(linhas_saida_corredor)} linhas em {caminho_saida_corredor.relative_to(ROOT)}")
    print(f"OK: {len(linhas_saida_resumo)} linhas em {caminho_saida_resumo.relative_to(ROOT)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados-dir", type=pathlib.Path, default=None)
    parser.add_argument("--benchmark", type=pathlib.Path, default=None)
    parser.add_argument("--metricas", type=pathlib.Path, default=None)
    parser.add_argument("--boot-corredor", type=pathlib.Path, default=None)
    parser.add_argument("--saida-corredor", type=pathlib.Path, default=None)
    parser.add_argument("--saida-resumo", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    return executar(
        resultados_dir=args.resultados_dir,
        csv_benchmark=args.benchmark,
        csv_metricas=args.metricas,
        csv_boot_corredor=args.boot_corredor,
        csv_saida_corredor=args.saida_corredor,
        csv_saida_resumo=args.saida_resumo,
    )


if __name__ == "__main__":
    sys.exit(main())
