#!/usr/bin/env python3
"""Substituição do euclid_c2 pelo euclid_exp no benchmark do PNCT/VMDa (D30-03).

Item D30-03 do parecer 30 do trabalho `revista-transportes-anpet`.
Executa a consolidação metodológica da troca do modelo de kriging euclidiano
com seleção automática de variograma (`euclid_c2`) pelo modelo fixado na família
exponencial (`euclid_exp`).

Decisões de projeto:
- 1: Script topo stdlib-only, numpy lazy; entradas fixas conferidas contra prov.
- 2: Seleção dos postos de kriging_benchmark_justo.csv (100 em 2024, 94 em 2025_nt).
- 3: Contagem de famílias de variogramas de kriging_benchmark_justo_variogramas.csv.
- 4: Gates de protocolo estritos (reprodução de c2) antes de calcular euclid_exp.
- 5: Protocolo de bootstrap pareado por posto (todos) e por corredor (bloco).
- 6: Cálculo do múltiplo de limiar de viés sob retransformação mediana.
- 7: Confirmação das métricas existentes sem regravar a tabela de métricas.
- 8: Geração de euclid_exp_substituicao.csv e euclid_exp_substituicao_metricas.csv com provs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Sequence

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DIR_RESULTADOS = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"

CSV_BENCHMARK = DIR_RESULTADOS / "kriging_benchmark_justo.csv"
CSV_METRICAS = DIR_RESULTADOS / "kriging_benchmark_justo_metricas.csv"
CSV_VARIOGRAMAS = DIR_RESULTADOS / "kriging_benchmark_justo_variogramas.csv"
CSV_BOOT_LOOCV_2024 = DIR_RESULTADOS / "bootstrap_loocv_2024_rmse_mae.csv"
CSV_CONTRASTES_2025 = DIR_RESULTADOS / "avaliacao_2025_principal_contrastes.csv"
CSV_BOOT_CLUSTER_2024 = DIR_RESULTADOS / "bootstrap_cluster_rmse_2024_resumo.csv"
CSV_LIMIAR_VIES = DIR_RESULTADOS / "limiar_vies_criterio_b.csv"

SAIDA_SUBSTITUICAO_CSV = DIR_RESULTADOS / "euclid_exp_substituicao.csv"
SAIDA_SUBSTITUICAO_PROV = DIR_RESULTADOS / "euclid_exp_substituicao.prov.json"
SAIDA_METRICAS_CSV = DIR_RESULTADOS / "euclid_exp_substituicao_metricas.csv"
SAIDA_METRICAS_PROV = DIR_RESULTADOS / "euclid_exp_substituicao_metricas.prov.json"

RECORTE = "principal_ge240"
TIPO = "continua"
R_BOOT = 2000
SEMENTE_2024 = 20261021
SEMENTE_2025 = 20261019
QUANTIL_INF = 2.5
QUANTIL_SUP = 97.5
LIMIAR_RELATIVO = 0.05
COMMIT_CONTEUDO_METRICAS = "9275c1f"
NOTA_COMMIT = (
    "O commit 6aae333 citado no pedido não alterou "
    "kriging_benchmark_justo_metricas.csv (conteúdo idêntico ao fixado em 9275c1f)."
)

COLUNAS_SUBSTITUICAO = [
    "ano_base",
    "esquema",
    "recorte",
    "n_postos",
    "dobras_com_exponencial",
    "dobras_total",
    "familias_outras_c2",
    "rmse_rede_exp",
    "rmse_euclid_exp",
    "delta_rmse",
    "ic_inf_rmse",
    "ic_sup_rmse",
    "leitura_rmse",
    "mae_rede_exp",
    "mae_euclid_exp",
    "delta_mae",
    "ic_inf_mae",
    "ic_sup_mae",
    "leitura_mae",
    "unidade_reamostragem",
    "r_boot",
    "semente",
    "delta_rmse_corredor",
    "ic_inf_rmse_corredor",
    "ic_sup_rmse_corredor",
    "n_corredores",
    "gate_corredor",
    "media_vmda_medido",
    "limiar_me_abs",
    "me_mediana_euclid_exp",
    "multiplo_limiar",
    "multiplo_limiar_c2",
    "multiplo_limiar_media_lognormal",
]

COLUNAS_METRICAS = [
    "ano_base",
    "esquema",
    "n",
    "rmse",
    "mae",
    "me",
    "pct_faixa_a",
    "media_z",
    "var_z",
    "cobertura_95",
    "delta_geh_vs_rede",
    "ic_inf_geh",
    "ic_sup_geh",
    "confere",
    "lastro_metricas",
    "commit_conteudo",
]


def calcular_sha256(caminho: pathlib.Path) -> str:
    """Calcula o hash SHA-256 de um arquivo em disco."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def obter_git_commit(cwd: pathlib.Path = ROOT) -> str:
    """Obtém o hash SHA-1 do commit HEAD atual."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=cwd,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return ""


def formatar_decimal(valor: float | Decimal | None, casas: int) -> str:
    """Formata valor float com arredondamento ROUND_HALF_UP exato."""
    if valor is None:
        return ""
    d = Decimal(repr(float(valor)))
    casas_str = "0." + "0" * casas if casas > 0 else "0"
    return str(d.quantize(Decimal(casas_str), rounding=ROUND_HALF_UP))


def ler_csv(caminho: pathlib.Path) -> list[dict[str, str]]:
    """Lê CSV como lista de dicionários string."""
    with open(caminho, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def conferir_entradas() -> dict[str, dict[str, str]]:
    """Confere hash SHA-256 de todas as entradas contra seus .prov.json vizinhos (Decisão 1)."""
    entradas_cfg = [
        ("kriging_benchmark_justo", CSV_BENCHMARK),
        ("kriging_benchmark_justo_metricas", CSV_METRICAS),
        ("kriging_benchmark_justo_variogramas", CSV_VARIOGRAMAS),
        ("bootstrap_loocv_2024_rmse_mae", CSV_BOOT_LOOCV_2024),
        ("avaliacao_2025_principal_contrastes", CSV_CONTRASTES_2025),
        ("bootstrap_cluster_rmse_2024_resumo", CSV_BOOT_CLUSTER_2024),
        ("limiar_vies_criterio_b", CSV_LIMIAR_VIES),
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

        caminho_rel = str(caminho_csv.relative_to(ROOT))
        resultado[chave] = {
            "caminho": caminho_rel,
            "sha256": sha_calculado,
            "commit": prov_data.get("commit", ""),
        }

    return resultado


def selecionar_postos(
    linhas: list[dict[str, str]], ano_base: str, esquema: str, n_esperado_metricas: int | None = None
) -> list[dict[str, str]]:
    """Filtra postos do benchmark conforme Decisão 2 com guardas duras."""
    selecionados = [
        r
        for r in linhas
        if r.get("ano_base", "").strip() == ano_base
        and r.get("esquema", "").strip() == esquema
        and r.get("recorte", "").strip() == RECORTE
        and r.get("tipo", "").strip() == TIPO
        and not r.get("motivo_rede_exp", "").strip()
        and not r.get("motivo_euclid_c2", "").strip()
        and not r.get("motivo_euclid_exp", "").strip()
    ]

    n_esperado = 100 if ano_base == "2024" else 94
    if len(selecionados) != n_esperado:
        print(
            f"ERRO DURO: n_postos={len(selecionados)} para {ano_base}/{esquema}, esperado={n_esperado}",
            file=sys.stderr,
        )
        sys.exit(3)

    if n_esperado_metricas is not None and len(selecionados) != n_esperado_metricas:
        print(
            f"ERRO DURO: n_postos={len(selecionados)} diverge de _metricas={n_esperado_metricas}",
            file=sys.stderr,
        )
        sys.exit(3)

    return selecionados


def contar_familias_c2(
    linhas_vario: list[dict[str, str]], ano_base: str, esquema: str, n_postos: int
) -> tuple[int, int, str]:
    """Conta dobras com família exponencial para euclid_c2 e euclid_exp (Decisão 3)."""
    sub_c2 = [
        r
        for r in linhas_vario
        if r.get("ano_base", "").strip() == ano_base
        and r.get("esquema", "").strip() == esquema
        and r.get("recorte", "").strip() == RECORTE
        and r.get("modelo", "").strip() == "euclid_c2"
    ]
    sub_exp = [
        r
        for r in linhas_vario
        if r.get("ano_base", "").strip() == ano_base
        and r.get("esquema", "").strip() == esquema
        and r.get("recorte", "").strip() == RECORTE
        and r.get("modelo", "").strip() == "euclid_exp"
    ]

    dobras_c2_set = {r.get("dobra", "").strip() for r in sub_c2}
    if len(dobras_c2_set) != len(sub_c2):
        print(f"ERRO DURO: dobra duplicada em _variogramas para c2 {ano_base}/{esquema}", file=sys.stderr)
        sys.exit(3)

    dobras_exp_set = {r.get("dobra", "").strip() for r in sub_exp}
    if len(dobras_exp_set) != len(sub_exp):
        print(f"ERRO DURO: dobra duplicada em _variogramas para exp {ano_base}/{esquema}", file=sys.stderr)
        sys.exit(3)

    if esquema == "loocv" and len(sub_c2) != n_postos:
        print(
            f"ERRO DURO: dobras LOOCV={len(sub_c2)} diverge de n_postos={n_postos}",
            file=sys.stderr,
        )
        sys.exit(3)

    # Guarda: euclid_exp é 100% exponencial em todas as dobras
    nao_exp = [r for r in sub_exp if r.get("familia", "").strip() != "exponencial"]
    if nao_exp:
        print(
            f"ERRO DURO: euclid_exp não é exponencial em 100% das dobras ({len(nao_exp)} não-exponenciais)",
            file=sys.stderr,
        )
        sys.exit(3)

    dobras_total = len(sub_c2)
    dobras_com_exponencial = sum(1 for r in sub_c2 if r.get("familia", "").strip() == "exponencial")

    outras_contagem: dict[str, int] = {}
    for r in sub_c2:
        fam = r.get("familia", "").strip()
        if fam != "exponencial":
            outras_contagem[fam] = outras_contagem.get(fam, 0) + 1

    itens_outras = [f"{k}:{v}" for k, v in sorted(outras_contagem.items())]
    familias_outras = ";".join(itens_outras)

    return dobras_com_exponencial, dobras_total, familias_outras


def cluster_bootstrap_corredor(
    corredores: Sequence[Sequence[dict[str, Any]]],
    modelo_b: str,
    r_boot: int = R_BOOT,
    semente: int = SEMENTE_2024,
) -> tuple[float, float, float]:
    """Executa cluster bootstrap por corredor para delta_rmse (Decisões 1 e 5).

    Reusa bcr.agrupar_corredores, bcr.bootstrap_cluster e bcr.percentil de
    bin/bootstrap_cluster_rmse_2024.py.
    """
    from bin import bootstrap_cluster_rmse_2024 as bcr

    # Adapta dicionários se modelo_b != 'euclid_c2' para que bcr.estatisticas leia
    # os valores do modelo_b pretendido
    corredores_adaptados: list[list[dict[str, Any]]] = []
    for corr in corredores:
        c_novo: list[dict[str, Any]] = []
        for p in corr:
            p_dict = dict(p)
            if modelo_b != "euclid_c2":
                p_dict["vmda_euclid_c2"] = p[f"vmda_{modelo_b}"]
                p_dict["geh_euclid_c2"] = p[f"geh_{modelo_b}"]
            c_novo.append(p_dict)
        corredores_adaptados.append(c_novo)

    # Cálculo pontual agregado sobre postos
    postos_todos = [p for c in corredores_adaptados for p in c]
    _, delta_pontual = bcr.estatisticas(postos_todos)

    boot_geh, boot_rmse = bcr.bootstrap_cluster(corredores_adaptados, r_boot=r_boot, semente=semente)
    ic_inf = bcr.percentil(boot_rmse, QUANTIL_INF / 100.0)
    ic_sup = bcr.percentil(boot_rmse, QUANTIL_SUP / 100.0)

    return delta_pontual, ic_inf, ic_sup


def executar_gates_decisao_4(
    linhas_bench: list[dict[str, str]],
    linhas_boot_loocv_2024: list[dict[str, str]],
    linhas_contrastes_2025: list[dict[str, str]],
    linhas_boot_cluster_2024: list[dict[str, str]],
    linhas_limiar_vies: list[dict[str, str]],
) -> dict[str, Any]:
    """Executa os gates de protocolo reproduzindo exatamente o par c2 (Decisão 4)."""
    from bin.network_kriging_benchmark_2025 import delta_pareado_bootstrap
    from bin import bootstrap_cluster_rmse_2024 as bcr

    # Gate 4(a): 2024 LOOCV
    pts_loocv_2024 = selecionar_postos(linhas_bench, "2024", "loocv")
    med_24 = [float(p["vmda_medido"]) for p in pts_loocv_2024]
    rede_24 = [float(p["vmda_rede_exp"]) for p in pts_loocv_2024]
    c2_24 = [float(p["vmda_euclid_c2"]) for p in pts_loocv_2024]

    res_4a = delta_pareado_bootstrap(med_24, rede_24, c2_24, r_boot=R_BOOT, semente=SEMENTE_2024)
    obt_4a = {
        "delta_rmse": formatar_decimal(res_4a.delta_rmse, 2),
        "ic_inf_rmse": formatar_decimal(res_4a.ic_delta_rmse[0], 2),
        "ic_sup_rmse": formatar_decimal(res_4a.ic_delta_rmse[1], 2),
        "delta_mae": formatar_decimal(res_4a.delta_mae, 2),
        "ic_inf_mae": formatar_decimal(res_4a.ic_delta_mae[0], 2),
        "ic_sup_mae": formatar_decimal(res_4a.ic_delta_mae[1], 2),
    }

    row_rmse_24 = next(
        r for r in linhas_boot_loocv_2024 if r.get("estatistica") == "delta_rmse"
    )
    row_mae_24 = next(
        r for r in linhas_boot_loocv_2024 if r.get("estatistica") == "delta_mae"
    )
    esp_4a = {
        "delta_rmse": row_rmse_24["estimativa"],
        "ic_inf_rmse": row_rmse_24["ic_inf"],
        "ic_sup_rmse": row_rmse_24["ic_sup"],
        "delta_mae": row_mae_24["estimativa"],
        "ic_inf_mae": row_mae_24["ic_inf"],
        "ic_sup_mae": row_mae_24["ic_sup"],
    }

    for k in esp_4a:
        if esp_4a[k] != obt_4a[k]:
            print(
                f"ERRO DURO: Gate 4(a) falhou para {k}: esperado={esp_4a[k]}, obtido={obt_4a[k]}",
                file=sys.stderr,
            )
            sys.exit(3)

    # Gate 4(b): 2025_nt LOOCV
    pts_loocv_2025 = selecionar_postos(linhas_bench, "2025_nt", "loocv")
    med_25 = [float(p["vmda_medido"]) for p in pts_loocv_2025]
    rede_25 = [float(p["vmda_rede_exp"]) for p in pts_loocv_2025]
    c2_25 = [float(p["vmda_euclid_c2"]) for p in pts_loocv_2025]

    res_4b = delta_pareado_bootstrap(med_25, rede_25, c2_25, r_boot=R_BOOT, semente=SEMENTE_2025)
    obt_4b = {
        "delta_rmse": formatar_decimal(res_4b.delta_rmse, 2),
        "ic_inf_rmse": formatar_decimal(res_4b.ic_delta_rmse[0], 2),
        "ic_sup_rmse": formatar_decimal(res_4b.ic_delta_rmse[1], 2),
        "delta_mae": formatar_decimal(res_4b.delta_mae, 2),
        "ic_inf_mae": formatar_decimal(res_4b.ic_delta_mae[0], 2),
        "ic_sup_mae": formatar_decimal(res_4b.ic_delta_mae[1], 2),
    }

    row_rmse_25 = next(
        r
        for r in linhas_contrastes_2025
        if r.get("metrica") == "delta_rmse"
        and r.get("comparador") == "euclid_c2"
        and r.get("retransformacao") == "media_lognormal"
        and r.get("papel") == "principal"
    )
    row_mae_25 = next(
        r
        for r in linhas_contrastes_2025
        if r.get("metrica") == "delta_mae"
        and r.get("comparador") == "euclid_c2"
        and r.get("retransformacao") == "media_lognormal"
        and r.get("papel") == "principal"
    )
    esp_4b = {
        "delta_rmse": row_rmse_25["estimativa"],
        "ic_inf_rmse": row_rmse_25["ic_inf"],
        "ic_sup_rmse": row_rmse_25["ic_sup"],
        "delta_mae": row_mae_25["estimativa"],
        "ic_inf_mae": row_mae_25["ic_inf"],
        "ic_sup_mae": row_mae_25["ic_sup"],
    }

    for k in esp_4b:
        if esp_4b[k] != obt_4b[k]:
            print(
                f"ERRO DURO: Gate 4(b) falhou para {k}: esperado={esp_4b[k]}, obtido={obt_4b[k]}",
                file=sys.stderr,
            )
            sys.exit(3)

    # Gate 4(c): 2024 Bloco Corredor
    pts_bloco_2024 = selecionar_postos(linhas_bench, "2024", "bloco_corredor")
    corredores_24 = bcr.agrupar_corredores(pts_bloco_2024)
    d_cor_24, ic_inf_cor_24, ic_sup_cor_24 = cluster_bootstrap_corredor(
        corredores_24, modelo_b="euclid_c2", r_boot=R_BOOT, semente=SEMENTE_2024
    )
    obt_4c = {
        "delta_rmse": formatar_decimal(d_cor_24, 2),
        "ic_inf_rmse": formatar_decimal(ic_inf_cor_24, 2),
        "ic_sup_rmse": formatar_decimal(ic_sup_cor_24, 2),
    }

    row_cluster_24 = linhas_boot_cluster_2024[0]
    esp_4c = {
        "delta_rmse": row_cluster_24["delta_rmse"],
        "ic_inf_rmse": row_cluster_24["ic95_inf"],
        "ic_sup_rmse": row_cluster_24["ic95_sup"],
    }

    for k in esp_4c:
        if esp_4c[k] != obt_4c[k]:
            print(
                f"ERRO DURO: Gate 4(c) falhou para {k}: esperado={esp_4c[k]}, obtido={obt_4c[k]}",
                file=sys.stderr,
            )
            sys.exit(3)

    # Gate 4(d): Múltiplo do limiar sob mediana para euclid_c2
    obt_4d: dict[str, dict[str, str]] = {}
    esp_4d: dict[str, dict[str, str]] = {}

    for esq in ("loocv", "bloco_corredor"):
        pts_d = selecionar_postos(linhas_bench, "2024", esq)
        v_med = [float(p["vmda_medido"]) for p in pts_d]
        v_c2_med = [float(p["vmda_euclid_c2_mediana"]) for p in pts_d]
        media_med = statistics.fmean(v_med)
        limiar_abs = LIMIAR_RELATIVO * media_med
        me_c2 = statistics.fmean([c - m for c, m in zip(v_c2_med, v_med)])
        mult_c2 = abs(me_c2) / limiar_abs

        obt_4d[esq] = {
            "media": formatar_decimal(media_med, 2),
            "me": formatar_decimal(me_c2, 2),
            "multiplo": formatar_decimal(mult_c2, 4),
        }

        row_lim = next(
            r
            for r in linhas_limiar_vies
            if r.get("ano_base") == "2024"
            and r.get("esquema") == esq
            and r.get("modelo") == "euclid_c2"
            and r.get("retransformacao") == "mediana"
        )
        esp_4d[esq] = {
            "media": row_lim["media_vmda_medido"],
            "me": row_lim["me"],
            "multiplo": row_lim["razao_me_limiar"],
        }

        for k in ("media", "me", "multiplo"):
            if esp_4d[esq][k] != obt_4d[esq][k]:
                print(
                    f"ERRO DURO: Gate 4(d) falhou para {esq} campo {k}: "
                    f"esperado={esp_4d[esq][k]}, obtido={obt_4d[esq][k]}",
                    file=sys.stderr,
                )
                sys.exit(3)

    return {
        "gate_4a_loocv_2024": {"esperado": esp_4a, "obtido": obt_4a, "aprovado": True},
        "gate_4b_loocv_2025_nt": {"esperado": esp_4b, "obtido": obt_4b, "aprovado": True},
        "gate_4c_bloco_2024": {"esperado": esp_4c, "obtido": obt_4c, "aprovado": True},
        "gate_4d_limiar_c2_mediana": {"esperado": esp_4d, "obtido": obt_4d, "aprovado": True},
    }


def confirmar_metricas(
    linhas_bench: list[dict[str, str]], linhas_metr: list[dict[str, str]]
) -> list[dict[str, Any]]:
    """Confere as métricas publicadas do euclid_exp contra cálculo direto dos postos (Decisão 7)."""
    linhas_confirmacao: list[dict[str, Any]] = []

    for ano_base, esq in (
        ("2024", "loocv"),
        ("2024", "bloco_corredor"),
        ("2025_nt", "loocv"),
        ("2025_nt", "bloco_corredor"),
    ):
        pts = selecionar_postos(linhas_bench, ano_base, esq)
        n = len(pts)
        med = [float(p["vmda_medido"]) for p in pts]
        exp = [float(p["vmda_euclid_exp"]) for p in pts]
        z = [float(p["z_euclid_exp"]) for p in pts]

        err = [e - m for e, m in zip(exp, med)]
        rmse_calc = formatar_decimal(math.sqrt(sum(e**2 for e in err) / n), 2)
        mae_calc = formatar_decimal(sum(abs(e) for e in err) / n, 2)
        me_calc = formatar_decimal(sum(err) / n, 2)
        pct_a_calc = formatar_decimal(100.0 * sum(1 for p in pts if p["faixa_euclid_exp"] == "A") / n, 1)
        media_z_calc = formatar_decimal(statistics.fmean(z), 4)
        var_z_calc = formatar_decimal(statistics.variance(z), 4)
        cob_95_calc = formatar_decimal(100.0 * sum(1 for v in z if abs(v) <= 1.960) / n, 1)

        # Localiza linha do modelo euclid_exp em _metricas
        idx_modelo = -1
        row_modelo: dict[str, str] = {}
        for i, r in enumerate(linhas_metr, start=2):
            if (
                r.get("ano_base") == ano_base
                and r.get("esquema") == esq
                and r.get("bloco_oficial") == "todos"
                and r.get("modelo") == "euclid_exp"
                and not r.get("comparador", "").strip()
            ):
                idx_modelo = i
                row_modelo = r
                break

        if not row_modelo:
            print(f"ERRO DURO: linha modelo=euclid_exp não encontrada em _metricas para {ano_base}/{esquema}", file=sys.stderr)
            sys.exit(3)

        # Localiza linha do delta_geh em _metricas
        idx_delta = -1
        row_delta: dict[str, str] = {}
        for i, r in enumerate(linhas_metr, start=2):
            if (
                r.get("ano_base") == ano_base
                and r.get("esquema") == esq
                and r.get("bloco_oficial") == "todos"
                and r.get("modelo") == "rede_exp"
                and r.get("comparador") == "euclid_exp"
            ):
                idx_delta = i
                row_delta = r
                break

        if not row_delta:
            print(f"ERRO DURO: linha delta_geh não encontrada em _metricas para {ano_base}/{esquema}", file=sys.stderr)
            sys.exit(3)

        conferencias = [
            ("rmse", rmse_calc, row_modelo["rmse"]),
            ("mae", mae_calc, row_modelo["mae"]),
            ("me", me_calc, row_modelo["me"]),
            ("pct_faixa_a", pct_a_calc, row_modelo["pct_faixa_a"]),
            ("media_z", media_z_calc, row_modelo["media_z"]),
            ("var_z", var_z_calc, row_modelo["var_z"]),
            ("cobertura_95", cob_95_calc, row_modelo["cobertura_95"]),
        ]

        for nome_m, val_calc, val_pub in conferencias:
            if val_calc != val_pub:
                print(
                    f"ERRO DURO: divergência em {ano_base}/{esquema} métrica {nome_m}: "
                    f"calculado={val_calc}, publicado={val_pub}",
                    file=sys.stderr,
                )
                sys.exit(3)

        lastro_met = f"bases/pnct-vmda/resultados/cl_dnit/kriging_benchmark_justo_metricas.csv:{idx_delta}"
        linhas_confirmacao.append(
            {
                "ano_base": ano_base,
                "esquema": esq,
                "n": str(n),
                "rmse": row_modelo["rmse"],
                "mae": row_modelo["mae"],
                "me": row_modelo["me"],
                "pct_faixa_a": row_modelo["pct_faixa_a"],
                "media_z": row_modelo["media_z"],
                "var_z": row_modelo["var_z"],
                "cobertura_95": row_modelo["cobertura_95"],
                "delta_geh_vs_rede": row_delta["delta_geh"],
                "ic_inf_geh": row_delta["ic_inf"],
                "ic_sup_geh": row_delta["ic_sup"],
                "confere": "1",
                "lastro_metricas": lastro_met,
                "commit_conteudo": COMMIT_CONTEUDO_METRICAS,
            }
        )

    return linhas_confirmacao


def executar() -> int:
    """Executa a consolidação completa da substituição do euclid_c2 pelo euclid_exp."""
    entradas_prov = conferir_entradas()

    linhas_bench = ler_csv(CSV_BENCHMARK)
    linhas_metr = ler_csv(CSV_METRICAS)
    linhas_vario = ler_csv(CSV_VARIOGRAMAS)
    linhas_boot_loocv_2024 = ler_csv(CSV_BOOT_LOOCV_2024)
    linhas_contrastes_2025 = ler_csv(CSV_CONTRASTES_2025)
    linhas_boot_cluster_2024 = ler_csv(CSV_BOOT_CLUSTER_2024)
    linhas_limiar_vies = ler_csv(CSV_LIMIAR_VIES)

    # Executa gates de protocolo estritos da Decisão 4
    gates_resultado = executar_gates_decisao_4(
        linhas_bench,
        linhas_boot_loocv_2024,
        linhas_contrastes_2025,
        linhas_boot_cluster_2024,
        linhas_limiar_vies,
    )
    print("Gates da Decisão 4 aprovados com sucesso.", flush=True)

    # Confirmação das métricas existentes (Decisão 7)
    linhas_metricas_saida = confirmar_metricas(linhas_bench, linhas_metr)
    print("Métricas do euclid_exp confirmadas (confere = 1).", flush=True)

    from bin.network_kriging_benchmark_2025 import delta_pareado_bootstrap
    from bin import bootstrap_cluster_rmse_2024 as bcr
    from bin.limiar_vies_criterio_b import LIMIAR_ME_RELATIVO

    linhas_substituicao_saida: list[dict[str, str]] = []

    casos = [
        ("2024", "loocv", SEMENTE_2024),
        ("2024", "bloco_corredor", SEMENTE_2024),
        ("2025_nt", "loocv", SEMENTE_2025),
        ("2025_nt", "bloco_corredor", SEMENTE_2025),
    ]

    for ano_base, esq, semente in casos:
        pts = selecionar_postos(linhas_bench, ano_base, esq)
        n = len(pts)

        # 1. Contagem de dobras e famílias de variogramas (Decisão 3)
        dobras_com_exp, dobras_total, fam_outras = contar_familias_c2(linhas_vario, ano_base, esq, n)

        # 2. Bootstrap pareado por posto (Decisão 5)
        med = [float(p["vmda_medido"]) for p in pts]
        rede = [float(p["vmda_rede_exp"]) for p in pts]
        exp = [float(p["vmda_euclid_exp"]) for p in pts]

        res_posto = delta_pareado_bootstrap(med, rede, exp, r_boot=R_BOOT, semente=semente)
        rmse_rede_str = formatar_decimal(math.sqrt(sum((r - m)**2 for r, m in zip(rede, med)) / n), 2)
        rmse_exp_str = formatar_decimal(math.sqrt(sum((e - m)**2 for e, m in zip(exp, med)) / n), 2)
        mae_rede_str = formatar_decimal(sum(abs(r - m) for r, m in zip(rede, med)) / n, 2)
        mae_exp_str = formatar_decimal(sum(abs(e - m) for e, m in zip(exp, med)) / n, 2)

        delta_rmse_str = formatar_decimal(res_posto.delta_rmse, 2)
        ic_inf_rmse_str = formatar_decimal(res_posto.ic_delta_rmse[0], 2)
        ic_sup_rmse_str = formatar_decimal(res_posto.ic_delta_rmse[1], 2)
        leitura_rmse = (
            "melhor"
            if res_posto.ic_delta_rmse[1] < 0
            else ("pior" if res_posto.ic_delta_rmse[0] > 0 else "empate")
        )

        delta_mae_str = formatar_decimal(res_posto.delta_mae, 2)
        ic_inf_mae_str = formatar_decimal(res_posto.ic_delta_mae[0], 2)
        ic_sup_mae_str = formatar_decimal(res_posto.ic_delta_mae[1], 2)
        leitura_mae = (
            "melhor"
            if res_posto.ic_delta_mae[1] < 0
            else ("pior" if res_posto.ic_delta_mae[0] > 0 else "empate")
        )

        # 3. Bootstrap por corredor (só Bloco Corredor) (Decisão 5)
        if esq == "bloco_corredor":
            corredores = bcr.agrupar_corredores(pts)
            n_corr = len(corredores)
            d_corr, ic_inf_corr, ic_sup_corr = cluster_bootstrap_corredor(
                corredores, modelo_b="euclid_exp", r_boot=R_BOOT, semente=semente
            )
            delta_rmse_corr_str = formatar_decimal(d_corr, 2)
            ic_inf_corr_str = formatar_decimal(ic_inf_corr, 2)
            ic_sup_corr_str = formatar_decimal(ic_sup_corr, 2)
            n_corredores_str = str(n_corr)
            gate_corredor_str = "aprovado" if ano_base == "2024" else "sem_referencia"
        else:
            delta_rmse_corr_str = ""
            ic_inf_corr_str = ""
            ic_sup_corr_str = ""
            n_corredores_str = ""
            gate_corredor_str = ""

        # 4. Múltiplos do limiar (Decisão 6)
        media_med = statistics.fmean(med)
        limiar_me_abs = LIMIAR_ME_RELATIVO * media_med

        mediana_exp = [float(p["vmda_euclid_exp_mediana"]) for p in pts]
        me_mediana_exp = statistics.fmean([e - m for e, m in zip(mediana_exp, med)])
        mult_limiar_exp = abs(me_mediana_exp) / limiar_me_abs

        mediana_c2 = [float(p["vmda_euclid_c2_mediana"]) for p in pts]
        me_mediana_c2 = statistics.fmean([c - m for c, m in zip(mediana_c2, med)])
        mult_limiar_c2 = abs(me_mediana_c2) / limiar_abs if (limiar_abs := limiar_me_abs) else 0.0

        me_lognormal_exp = statistics.fmean([e - m for e, m in zip(exp, med)])
        mult_limiar_lognorm = abs(me_lognormal_exp) / limiar_me_abs

        linhas_substituicao_saida.append(
            {
                "ano_base": ano_base,
                "esquema": esq,
                "recorte": RECORTE,
                "n_postos": str(n),
                "dobras_com_exponencial": str(dobras_com_exp),
                "dobras_total": str(dobras_total),
                "familias_outras_c2": fam_outras,
                "rmse_rede_exp": rmse_rede_str,
                "rmse_euclid_exp": rmse_exp_str,
                "delta_rmse": delta_rmse_str,
                "ic_inf_rmse": ic_inf_rmse_str,
                "ic_sup_rmse": ic_sup_rmse_str,
                "leitura_rmse": leitura_rmse,
                "mae_rede_exp": mae_rede_str,
                "mae_euclid_exp": mae_exp_str,
                "delta_mae": delta_mae_str,
                "ic_inf_mae": ic_inf_mae_str,
                "ic_sup_mae": ic_sup_mae_str,
                "leitura_mae": leitura_mae,
                "unidade_reamostragem": "posto",
                "r_boot": str(R_BOOT),
                "semente": str(semente),
                "delta_rmse_corredor": delta_rmse_corr_str,
                "ic_inf_rmse_corredor": ic_inf_corr_str,
                "ic_sup_rmse_corredor": ic_sup_corr_str,
                "n_corredores": n_corredores_str,
                "gate_corredor": gate_corredor_str,
                "media_vmda_medido": formatar_decimal(media_med, 2),
                "limiar_me_abs": formatar_decimal(limiar_me_abs, 2),
                "me_mediana_euclid_exp": formatar_decimal(me_mediana_exp, 2),
                "multiplo_limiar": formatar_decimal(mult_limiar_exp, 4),
                "multiplo_limiar_c2": formatar_decimal(mult_limiar_c2, 4),
                "multiplo_limiar_media_lognormal": formatar_decimal(mult_limiar_lognorm, 4),
            }
        )

    # Gravação dos dois CSVs
    with open(SAIDA_SUBSTITUICAO_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_SUBSTITUICAO)
        writer.writeheader()
        writer.writerows(linhas_substituicao_saida)
    sha_substituicao = calcular_sha256(SAIDA_SUBSTITUICAO_CSV)

    with open(SAIDA_METRICAS_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_METRICAS)
        writer.writeheader()
        writer.writerows(linhas_metricas_saida)
    sha_metricas = calcular_sha256(SAIDA_METRICAS_CSV)

    commit_head = obter_git_commit()
    timestamp_geracao = datetime.now(timezone.utc).isoformat()

    constantes_prov = {
        "recorte": RECORTE,
        "tipo": TIPO,
        "r_boot": R_BOOT,
        "semente_2024": SEMENTE_2024,
        "semente_2025": SEMENTE_2025,
        "quantil_inf": QUANTIL_INF,
        "quantil_sup": QUANTIL_SUP,
        "limiar_relativo": LIMIAR_RELATIVO,
        "commit_conteudo_metricas": COMMIT_CONTEUDO_METRICAS,
    }

    prov_substituicao = {
        "script": "bin/euclid_exp_substituicao.py",
        "gerado_em": timestamp_geracao,
        "commit": commit_head,
        "entradas": entradas_prov,
        "constantes": constantes_prov,
        "gates_decisao_4": gates_resultado,
        "nota_commit": NOTA_COMMIT,
        "csv_sha256": sha_substituicao,
        "sha256": sha_substituicao,
        "linhas": len(linhas_substituicao_saida),
    }

    prov_metricas = {
        "script": "bin/euclid_exp_substituicao.py",
        "gerado_em": timestamp_geracao,
        "commit": commit_head,
        "entradas": entradas_prov,
        "constantes": constantes_prov,
        "gates_decisao_4": gates_resultado,
        "nota_commit": NOTA_COMMIT,
        "csv_sha256": sha_metricas,
        "sha256": sha_metricas,
        "linhas": len(linhas_metricas_saida),
    }

    with open(SAIDA_SUBSTITUICAO_PROV, "w", encoding="utf-8") as f:
        json.dump(prov_substituicao, f, indent=2, ensure_ascii=False)
        f.write("\n")

    with open(SAIDA_METRICAS_PROV, "w", encoding="utf-8") as f:
        json.dump(prov_metricas, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"OK: gerado {SAIDA_SUBSTITUICAO_CSV.relative_to(ROOT)} (sha256={sha_substituicao})")
    print(f"OK: gerado {SAIDA_METRICAS_CSV.relative_to(ROOT)} (sha256={sha_metricas})")
    return 0


def main() -> int:
    return executar()


if __name__ == "__main__":
    sys.exit(main())
