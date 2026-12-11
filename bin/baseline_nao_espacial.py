#!/usr/bin/env python3
"""Baseline não espacial com MAE, ME, MAPE e % Faixa A (R7-02, parecer 09).

Calcula as métricas de erro do preditor não espacial (média global e mediana
retransformadas por dobra) sob LOOCV e Bloco Corredor, e compara lado a lado
com os interpoladores espaciais (rede_exp e euclid_c2) em 2024 e 2025.

Decisões 1 a 6 de PLAN.md.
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

from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    conjunto_pareado,
    ler_postos,
    metricas_pontuais,
    obter_git_commit,
    predizer_baseline,
)
from bin.bootstrap_cluster_corredor import formatar_decimal
from bin.pnct_caminhos import (
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

# Caminhos padrão
RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"
CSV_BENCHMARK_2024: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
CSV_BENCHMARK_2025: pathlib.Path = RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"
CSV_BASELINE_GLOBAL: pathlib.Path = RESULTADOS_DIR / "baseline_media_global.csv"
CSV_LIMIAR: pathlib.Path = RESULTADOS_DIR / "limiar_vies_criterio_b.csv"

SAIDA_CSV: pathlib.Path = RESULTADOS_DIR / "baseline_nao_espacial.csv"
SAIDA_PROV: pathlib.Path = RESULTADOS_DIR / "baseline_nao_espacial.prov.json"
SCRIPT: str = "bin/baseline_nao_espacial.py"

# Decisão 6: Colunas na ordem exata
COLUNAS: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "n",
    "media_vmda_medido",
    "mae",
    "me",
    "mape",
    "pct_faixa_a",
    "rmse",
    "delta_mae",
    "delta_mape",
    "delta_pct_faixa_a",
    "delta_abs_me",
    "supera_media_global_mae",
    "supera_media_global_mape",
    "supera_media_global_faixa_a",
    "supera_media_global_abs_me",
    "criterio_b",
    "lastro_baseline",
    "lastro_limiar",
    "nota",
]


def calcular_mape(
    preds: Sequence[float],
    medidos: Sequence[float],
) -> float:
    """Calcula o MAPE (Mean Absolute Percentage Error) em % (Decisão 3).

    MAPE = 100 * mean(|p - m| / m).
    Guarda dura: todo vmda_medido deve ser estritamente positivo (> 0).
    Zero ou negativo levanta ValueError.
    """
    if len(preds) != len(medidos):
        raise ValueError(
            f"Tamanhos incompatíveis de predições ({len(preds)}) e medidos ({len(medidos)})"
        )
    if len(preds) == 0:
        raise ValueError("Conjunto vazio para cálculo de MAPE")

    soma_rel = 0.0
    for p, m in zip(preds, medidos):
        m_val = float(m)
        if m_val <= 0.0:
            raise ValueError(
                f"vmda_medido deve ser estritamente positivo (> 0), obtido {m_val}"
            )
        p_val = float(p)
        soma_rel += abs(p_val - m_val) / m_val

    return 100.0 * (soma_rel / len(preds))


def comparar_com_baseline(
    m_modelo: dict[str, Any],
    m_base: dict[str, Any],
) -> dict[str, Any]:
    """Calcula os deltas e os indicadores de superação vs baseline (Decisão 4).

    Convenção de sinal: modelo - media_global.
    - delta_mae = mae_modelo - mae_base
    - delta_mape = mape_modelo - mape_base
    - delta_pct_faixa_a = pct_faixa_a_modelo - pct_faixa_a_base
    - delta_abs_me = |me_modelo| - |me_base|
    - supera_media_global_mae: 'sim' se delta_mae < 0 senão 'nao'
    - supera_media_global_mape: 'sim' se delta_mape < 0 senão 'nao'
    - supera_media_global_faixa_a: 'sim' se delta_pct_faixa_a > 1e-9, 'empate' se == 0, senão 'nao'
    - supera_media_global_abs_me: 'sim' se delta_abs_me < 0 senão 'nao'
    """
    mae_mod = float(m_modelo["mae"])
    mae_base = float(m_base["mae"])
    delta_mae = mae_mod - mae_base

    mape_mod = float(m_modelo["mape"])
    mape_base = float(m_base["mape"])
    delta_mape = mape_mod - mape_base

    pct_mod = float(m_modelo.get("pct_faixa_a", m_modelo.get("pct_geh_menor_5", 0.0)))
    pct_base = float(m_base.get("pct_faixa_a", m_base.get("pct_geh_menor_5", 0.0)))
    delta_pct_faixa_a = pct_mod - pct_base

    me_mod = float(m_modelo["me"])
    me_base = float(m_base["me"])
    delta_abs_me = abs(me_mod) - abs(me_base)

    supera_mae = "sim" if delta_mae < 0.0 else "nao"
    supera_mape = "sim" if delta_mape < 0.0 else "nao"
    if delta_pct_faixa_a > 1e-9:
        supera_faixa_a = "sim"
    elif abs(delta_pct_faixa_a) <= 1e-9:
        supera_faixa_a = "empate"
    else:
        supera_faixa_a = "nao"
    supera_abs_me = "sim" if delta_abs_me < 0.0 else "nao"

    return {
        "delta_mae": delta_mae,
        "delta_mape": delta_mape,
        "delta_pct_faixa_a": delta_pct_faixa_a,
        "delta_abs_me": delta_abs_me,
        "supera_media_global_mae": supera_mae,
        "supera_media_global_mape": supera_mape,
        "supera_media_global_faixa_a": supera_faixa_a,
        "supera_media_global_abs_me": supera_abs_me,
    }


def localizar_lastro_baseline(
    caminho_csv: pathlib.Path | str,
    ano_base: str,
    recorte: str,
    esquema: str,
    retransformacao: str,
    modelo: str,
    linhas_cache: Sequence[str] | None = None,
) -> str:
    """Localiza a linha física (1-indexada) da métrica mae em baseline_media_global.csv (Decisão 6)."""
    caminho = pathlib.Path(caminho_csv)
    if linhas_cache is not None:
        linhas = list(linhas_cache)
    else:
        with open(caminho, encoding="utf-8") as f:
            linhas = f.readlines()

    caminho_rel = caminho_relativo_ao_repo(caminho)
    for idx, l in enumerate(linhas, 1):
        if idx == 1:
            continue
        parts = l.strip().split(",")
        if (
            len(parts) >= 7
            and parts[0] == str(ano_base)
            and parts[1] == str(recorte)
            and parts[2] == str(esquema)
            and parts[3] == str(retransformacao)
            and parts[4] == str(modelo)
            and parts[5] == ""
            and parts[6] == "mae"
        ):
            return f"{caminho_rel}:{idx}"
    raise ValueError(
        f"Lastro baseline não encontrado em {caminho} para {ano_base} {recorte} {esquema} {retransformacao} {modelo}"
    )


def localizar_lastro_limiar(
    caminho_csv: pathlib.Path | str,
    ano_base: str,
    recorte: str,
    esquema: str,
    retransformacao: str,
    modelo: str,
    linhas_cache: Sequence[str] | None = None,
) -> str:
    """Localiza a linha física (1-indexada) correspondente em limiar_vies_criterio_b.csv (Decisão 6)."""
    caminho = pathlib.Path(caminho_csv)
    if linhas_cache is not None:
        linhas = list(linhas_cache)
    else:
        with open(caminho, encoding="utf-8") as f:
            linhas = f.readlines()

    caminho_rel = caminho_relativo_ao_repo(caminho)
    for idx, l in enumerate(linhas, 1):
        if idx == 1:
            continue
        parts = l.strip().split(",")
        if (
            len(parts) >= 5
            and parts[0] == str(ano_base)
            and parts[1] == str(recorte)
            and parts[2] == str(esquema)
            and parts[3] == str(retransformacao)
            and parts[4] == str(modelo)
        ):
            return f"{caminho_rel}:{idx}"
    raise ValueError(
        f"Lastro limiar não encontrado em {caminho} para {ano_base} {recorte} {esquema} {retransformacao} {modelo}"
    )


def reconciliar_com_publicado(
    metricas_calculadas: Sequence[dict[str, Any]] | dict[tuple[str, str, str, str, str], dict[str, Any]],
    origem_baseline: pathlib.Path | str | Sequence[dict[str, Any]] = CSV_BASELINE_GLOBAL,
) -> None:
    """Reconcilia as métricas recalculadas contra baseline_media_global.csv (Decisão 5).

    Conferência cobre as 24 combinações:
    - mae, me, rmse recalculados conferidos dentro de 0.01 (+ margem float);
    - pct_faixa_a recalculado conferido dentro de 0.05 (+ margem float);
    - n recontado confere exatamente (60/60/32/16).

    Divergência dispara ValueError.
    """
    if isinstance(origem_baseline, (str, pathlib.Path)):
        with open(origem_baseline, encoding="utf-8") as f:
            linhas_pub = list(csv.DictReader(f))
    else:
        linhas_pub = list(origem_baseline)

    pub_map: dict[tuple[str, str, str, str, str, str], tuple[float, int]] = {}
    for r in linhas_pub:
        if r.get("comparador", "") == "" and r.get("valor", "").strip() != "":
            chave = (
                str(r["ano_base"]),
                str(r["recorte"]),
                str(r["esquema"]),
                str(r["retransformacao"]),
                str(r["modelo"]),
                str(r["metrica"]),
            )
            pub_map[chave] = (float(r["valor"]), int(r["n"]))

    if isinstance(metricas_calculadas, dict):
        itens = [
            {"ano_base": k[0], "recorte": k[1], "esquema": k[2], "retransformacao": k[3], "modelo": k[4], **v}
            for k, v in metricas_calculadas.items()
        ]
    else:
        itens = list(metricas_calculadas)

    for item in itens:
        ano = str(item["ano_base"])
        rec = str(item["recorte"])
        esq = str(item["esquema"])
        ret = str(item["retransformacao"])
        mod = str(item["modelo"])
        prefixo = (ano, rec, esq, ret, mod)

        for metrica, tol in (("mae", 0.01), ("me", 0.01), ("rmse", 0.01), ("pct_faixa_a", 0.05)):
            chave_met = (*prefixo, metrica)
            if chave_met not in pub_map:
                raise ValueError(f"Métrica {chave_met} ausente do baseline publicado")
            val_pub, n_pub = pub_map[chave_met]
            val_calc = float(item[metrica])

            if abs(val_calc - val_pub) > tol + 1e-6:
                raise ValueError(
                    f"Reconciliação violada para {chave_met}: recalculado {val_calc:.4f} "
                    f"diverge do publicado {val_pub} por mais de {tol}"
                )

            if "n" in item and int(item["n"]) != n_pub:
                raise ValueError(
                    f"Guarda n violada na reconciliação para {prefixo}: recalculado {item['n']} != publicado {n_pub}"
                )


def selecionar_amostras(
    caminho_benchmark_2024: pathlib.Path | str | None = None,
    caminho_benchmark_2025: pathlib.Path | str | None = None,
) -> list[tuple[str, str, str, list[dict[str, Any]], list[dict[str, Any]], int]]:
    """Carrega os postos das 4 amostras e filtra o conjunto pareado (Decisões 1 e 2).

    Reproduz a seleção de bin/limiar_vies_criterio_b.py::medias_recontadas:
    - 2024 principal_ge240 bloco_corredor (n_esperado=n_esperado_2024)
    - 2024 principal_ge240 loocv (n_esperado=n_esperado_2024)
    - 2025 todos loocv (n_esperado=32)
    - 2025 todos bloco_corredor (n_esperado=16)

    Retorna lista de tuplas: (ano_base, recorte, esquema, postos_esquema, postos_pareados, n_esperado).
    """
    res_dir = pnct_resultados_dir()
    if caminho_benchmark_2024 is None:
        caminho_benchmark_2024 = res_dir / "kriging_benchmark_justo.csv"
    if caminho_benchmark_2025 is None:
        caminho_benchmark_2025 = (
            res_dir / "network_kriging_benchmark_2025.csv"
            if (res_dir / "network_kriging_benchmark_2025.csv").exists()
            else RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"
        )

    n_esperado_2024 = n_postos_funil("2024", "ramo_principal_ge240")

    postos_2024 = ler_postos(
        caminho_benchmark_2024,
        recorte="principal_ge240",
        ano_base="2024",
        tipo="continua",
        n_esperado=n_esperado_2024,
    )
    postos_2025 = ler_postos(
        caminho_benchmark_2025,
        recorte="todos",
        n_esperado=33,
    )

    config_amostras = [
        (
            "2024",
            "principal_ge240",
            "bloco_corredor",
            [p for p in postos_2024 if p["esquema"] == "bloco_corredor"],
            n_esperado_2024,
        ),
        (
            "2024",
            "principal_ge240",
            "loocv",
            [p for p in postos_2024 if p["esquema"] == "loocv"],
            n_esperado_2024,
        ),
        (
            "2025",
            "todos",
            "loocv",
            [p for p in postos_2025 if p["esquema"] == "loocv"],
            32,
        ),
        (
            "2025",
            "todos",
            "bloco_corredor",
            [p for p in postos_2025 if p["esquema"] == "bloco_corredor"],
            16,
        ),
    ]

    resultado = []
    for ano_b, rec, esq, postos_esq, n_exp in config_amostras:
        pareados = conjunto_pareado(postos_esq, n_esperado=n_exp)
        if len(pareados) != n_exp:
            raise ValueError(
                f"Guarda n violada para {ano_b} {esq}: esperado {n_exp}, obtido {len(pareados)}"
            )
        resultado.append((ano_b, rec, esq, postos_esq, pareados, n_exp))

    return resultado


def executar(
    caminho_baseline_global: pathlib.Path | str | None = None,
    caminho_limiar: pathlib.Path | str | None = None,
    caminho_benchmark_2024: pathlib.Path | str | None = None,
    caminho_benchmark_2025: pathlib.Path | str | None = None,
    saida_csv: pathlib.Path | str | None = None,
    saida_prov: pathlib.Path | str | None = None,
) -> dict[str, Any]:
    """Executa o cálculo completo do baseline não espacial com MAE, ME, MAPE e % Faixa A."""
    res_dir = pnct_resultados_dir()
    if caminho_baseline_global is None:
        caminho_baseline_global = res_dir / "baseline_media_global.csv"
    if caminho_limiar is None:
        caminho_limiar = res_dir / "limiar_vies_criterio_b.csv"
    if caminho_benchmark_2024 is None:
        caminho_benchmark_2024 = res_dir / "kriging_benchmark_justo.csv"
    if caminho_benchmark_2025 is None:
        caminho_benchmark_2025 = (
            res_dir / "network_kriging_benchmark_2025.csv"
            if (res_dir / "network_kriging_benchmark_2025.csv").exists()
            else RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"
        )
    if saida_csv is None:
        saida_csv = res_dir / "baseline_nao_espacial.csv"
    if saida_prov is None:
        saida_prov = res_dir / "baseline_nao_espacial.prov.json"

    caminho_baseline_global = pathlib.Path(caminho_baseline_global)
    caminho_limiar = pathlib.Path(caminho_limiar)
    caminho_benchmark_2024 = pathlib.Path(caminho_benchmark_2024)
    caminho_benchmark_2025 = pathlib.Path(caminho_benchmark_2025)
    saida_csv = pathlib.Path(saida_csv)
    saida_prov = pathlib.Path(saida_prov)

    n_esperado_2024 = n_postos_funil("2024", "ramo_principal_ge240")

    # 1. Conferir SHA256 das entradas contra os respectivos .prov.json (Decisões 5 e 6)
    sha_baseline = conferir_sha256_prov(caminho_baseline_global)
    sha_limiar = conferir_sha256_prov(caminho_limiar)
    sha_b2024 = conferir_sha256_prov(caminho_benchmark_2024)
    sha_b2025 = conferir_sha256_prov(caminho_benchmark_2025)

    # 2. Ler limiar_vies_criterio_b.csv (para obter ordem das 24 linhas e critério b)
    with open(caminho_limiar, encoding="utf-8") as f:
        linhas_limiar_raw = f.readlines()
        pub_limiar = list(csv.DictReader(linhas_limiar_raw))

    if len(pub_limiar) != 24:
        raise ValueError(
            f"Esperadas 24 linhas no limiar de viés, obtido {len(pub_limiar)}"
        )

    # Ler linhas de baseline_media_global.csv para cache de lastro
    with open(caminho_baseline_global, encoding="utf-8") as f:
        linhas_baseline_raw = f.readlines()

    # 3. Carregar e filtrar amostras
    amostras = selecionar_amostras(
        caminho_benchmark_2024=caminho_benchmark_2024,
        caminho_benchmark_2025=caminho_benchmark_2025,
    )

    medias_amostras: dict[tuple[str, str, str], float] = {}
    metricas_map: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}

    for ano_b, rec, esq, postos_esq, pareados, n_exp in amostras:
        preds_base_map = predizer_baseline(postos_esq, esq)
        medidos = [float(p["vmda_medido"]) for p in pareados]
        media_medidos = statistics.fmean(medidos)
        medias_amostras[(ano_b, rec, esq)] = media_medidos

        for ret in ("media_lognormal", "mediana"):
            preds_base = [preds_base_map[p["id_posto"]][ret] for p in pareados]
            col_re = "vmda_rede_exp" if ret == "media_lognormal" else "vmda_rede_exp_mediana"
            col_c2 = "vmda_euclid_c2" if ret == "media_lognormal" else "vmda_euclid_c2_mediana"
            preds_re = [float(p[col_re]) for p in pareados]
            preds_c2 = [float(p[col_c2]) for p in pareados]

            m_base = metricas_pontuais(preds_base, medidos)
            m_base["mape"] = calcular_mape(preds_base, medidos)
            m_base["n"] = n_exp

            m_re = metricas_pontuais(preds_re, medidos)
            m_re["mape"] = calcular_mape(preds_re, medidos)
            m_re["n"] = n_exp

            m_c2 = metricas_pontuais(preds_c2, medidos)
            m_c2["mape"] = calcular_mape(preds_c2, medidos)
            m_c2["n"] = n_exp

            metricas_map[(ano_b, rec, esq, ret, "media_global")] = m_base
            metricas_map[(ano_b, rec, esq, ret, "rede_exp")] = m_re
            metricas_map[(ano_b, rec, esq, ret, "euclid_c2")] = m_c2

    # 4. Reconciliação compulsória contra o baseline publicado (Decisão 5)
    reconciliar_com_publicado(metricas_map, caminho_baseline_global)

    # 5. Montar as 24 linhas de saída na mesma ordem de chaves do limiar
    linhas_saida: list[dict[str, str]] = []
    for r_lim in pub_limiar:
        ano = str(r_lim["ano_base"])
        rec = str(r_lim["recorte"])
        esq = str(r_lim["esquema"])
        ret = str(r_lim["retransformacao"])
        mod = str(r_lim["modelo"])

        chave_amostra = (ano, rec, esq)
        if chave_amostra not in medias_amostras:
            raise ValueError(f"Amostra desconhecida no limiar: {chave_amostra}")
        media_recontada = medias_amostras[chave_amostra]

        # Guarda de média e n contra o limiar (Decisão 6)
        media_fmt = formatar_decimal(media_recontada, 2)
        if str(r_lim["media_vmda_medido"]).strip() != media_fmt:
            raise ValueError(
                f"Guarda media violada para {chave_amostra}: esperado {media_fmt}, "
                f"obtido {r_lim['media_vmda_medido']}"
            )

        chave_mod = (ano, rec, esq, ret, mod)
        chave_base = (ano, rec, esq, ret, "media_global")
        if chave_mod not in metricas_map or chave_base not in metricas_map:
            raise ValueError(f"Métricas ausentes para {chave_mod}")

        m_mod = metricas_map[chave_mod]
        m_base = metricas_map[chave_base]

        if int(r_lim["n"]) != m_mod["n"]:
            raise ValueError(
                f"Guarda n violada para {chave_mod}: esperado {m_mod['n']}, obtido {r_lim['n']}"
            )

        if mod == "media_global":
            delta_mae = ""
            delta_mape = ""
            delta_pct_faixa_a = ""
            delta_abs_me = ""
            supera_mae = ""
            supera_mape = ""
            supera_faixa_a = ""
            supera_abs_me = ""
        else:
            comp = comparar_com_baseline(m_mod, m_base)
            delta_mae = formatar_decimal(comp["delta_mae"], 2)
            delta_mape = formatar_decimal(comp["delta_mape"], 2)
            delta_pct_faixa_a = formatar_decimal(comp["delta_pct_faixa_a"], 1)
            delta_abs_me = formatar_decimal(comp["delta_abs_me"], 2)
            supera_mae = str(comp["supera_media_global_mae"])
            supera_mape = str(comp["supera_media_global_mape"])
            supera_faixa_a = str(comp["supera_media_global_faixa_a"])
            supera_abs_me = str(comp["supera_media_global_abs_me"])

        lastro_b = localizar_lastro_baseline(
            caminho_baseline_global,
            ano_base=ano,
            recorte=rec,
            esquema=esq,
            retransformacao=ret,
            modelo=mod,
            linhas_cache=linhas_baseline_raw,
        )
        lastro_l = localizar_lastro_limiar(
            caminho_limiar,
            ano_base=ano,
            recorte=rec,
            esquema=esq,
            retransformacao=ret,
            modelo=mod,
            linhas_cache=linhas_limiar_raw,
        )

        nota = (
            "poucos_corredores"
            if (ano == "2025" and esq == "bloco_corredor")
            else "mape_metrica_nova"
        )

        linha = {
            "ano_base": ano,
            "recorte": rec,
            "esquema": esq,
            "retransformacao": ret,
            "modelo": mod,
            "n": str(m_mod["n"]),
            "media_vmda_medido": media_fmt,
            "mae": formatar_decimal(m_mod["mae"], 2),
            "me": formatar_decimal(m_mod["me"], 2),
            "mape": formatar_decimal(m_mod["mape"], 2),
            "pct_faixa_a": formatar_decimal(m_mod["pct_faixa_a"], 1),
            "rmse": formatar_decimal(m_mod["rmse"], 2),
            "delta_mae": delta_mae,
            "delta_mape": delta_mape,
            "delta_pct_faixa_a": delta_pct_faixa_a,
            "delta_abs_me": delta_abs_me,
            "supera_media_global_mae": supera_mae,
            "supera_media_global_mape": supera_mape,
            "supera_media_global_faixa_a": supera_faixa_a,
            "supera_media_global_abs_me": supera_abs_me,
            "criterio_b": str(r_lim["criterio_b"]),
            "lastro_baseline": lastro_b,
            "lastro_limiar": lastro_l,
            "nota": nota,
        }
        linhas_saida.append(linha)

    if len(linhas_saida) != 24:
        raise ValueError(
            f"Esperadas 24 linhas geradas, obtido {len(linhas_saida)}"
        )

    # 6. Gravação do CSV de saída
    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS, lineterminator="\n")
        writer.writeheader()
        for row in linhas_saida:
            writer.writerow(row)

    sha_csv = calcular_sha256(saida_csv)

    # 7. Proveniência (.prov.json)
    commit = obter_git_commit(ROOT)
    entradas = {
        "baseline_media_global": {
            "caminho": caminho_relativo_ao_repo(caminho_baseline_global),
            "sha256": sha_baseline,
            "commit": commit,
        },
        "limiar_vies_criterio_b": {
            "caminho": caminho_relativo_ao_repo(caminho_limiar),
            "sha256": sha_limiar,
            "commit": commit,
        },
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark_2024),
            "sha256": sha_b2024,
            "commit": commit,
        },
        "network_kriging_benchmark_2025": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark_2025),
            "sha256": sha_b2025,
            "commit": commit,
        },
    }

    constantes = {
        "formulas": {
            "mae": "mean(|p - m|)",
            "me": "mean(p - m)",
            "mape": "100 * mean(|p - m| / m)",
            "pct_faixa_a": "100 * sum(1 for geh < 5) / n",
            "rmse": "sqrt(mean((p - m)^2))",
            "delta_mae": "mae_modelo - mae_base",
            "delta_mape": "mape_modelo - mape_base",
            "delta_pct_faixa_a": "pct_faixa_a_modelo - pct_faixa_a_base",
            "delta_abs_me": "abs(me_modelo) - abs(me_base)",
            "supera_media_global_mae": "sim se delta_mae < 0 senao nao",
            "supera_media_global_mape": "sim se delta_mape < 0 senao nao",
            "supera_media_global_faixa_a": "sim se delta_pct_faixa_a > 0 senao empate se == 0 senao nao",
            "supera_media_global_abs_me": "sim se delta_abs_me < 0 senao nao",
        },
        "anos_base": ["2024", "2025"],
        "esquemas": ["bloco_corredor", "loocv"],
        "retransformacoes": ["media_lognormal", "mediana"],
        "modelos": ["rede_exp", "euclid_c2", "media_global"],
        "n_esperado": {
            "2024_bloco_corredor": n_esperado_2024,
            "2024_loocv": n_esperado_2024,
            "2025_loocv": 32,
            "2025_bloco_corredor": 16,
        },
    }

    prov = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_prov, sha_csv),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": {},
        "saida_csv": str(saida_csv),
        "saida_prov": str(saida_prov),
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas_saida),
    }

    saida_prov.write_text(
        json.dumps(prov, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return prov


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Gera baseline_nao_espacial.csv e .prov.json (R7-02)."
    )
    parser.add_argument(
        "--baseline-global",
        type=pathlib.Path,
        default=None,
        help="Caminho para baseline_media_global.csv",
    )
    parser.add_argument(
        "--limiar",
        type=pathlib.Path,
        default=None,
        help="Caminho para limiar_vies_criterio_b.csv",
    )
    parser.add_argument(
        "--benchmark-2024",
        type=pathlib.Path,
        default=None,
        help="Caminho para kriging_benchmark_justo.csv",
    )
    parser.add_argument(
        "--benchmark-2025",
        type=pathlib.Path,
        default=None,
        help="Caminho para network_kriging_benchmark_2025.csv",
    )
    parser.add_argument(
        "--saida-csv",
        type=pathlib.Path,
        default=None,
        help="Caminho do CSV de saída",
    )
    parser.add_argument(
        "--saida-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho do .prov.json de saída",
    )

    args = parser.parse_args(argv)

    try:
        prov = executar(
            caminho_baseline_global=args.baseline_global,
            caminho_limiar=args.limiar,
            caminho_benchmark_2024=args.benchmark_2024,
            caminho_benchmark_2025=args.benchmark_2025,
            saida_csv=args.saida_csv,
            saida_prov=args.saida_prov,
        )
        print(
            f"Gerado {prov['saida_csv']} ({prov['linhas']} linhas, sha256={prov['sha256'][:8]}...)"
        )
        print(f"Gerado {prov['saida_prov']}")
        return 0
    except Exception as e:
        print(f"Erro ao executar baseline_nao_espacial: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
