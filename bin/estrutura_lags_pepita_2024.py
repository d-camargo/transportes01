#!/usr/bin/env python3
"""Estrutura de lags do ajuste WLS e pepita no limite do LOOCV de 2024 (R5-02, parecer 05).

Consolida, sem reexecutar o benchmark de kriging:
1. Estrutura de lags do ajuste variográfico global WLS (n=60 postos, recorte principal_ge240):
   10 classes de largura igual entre 0 e d_max/2 por métrica (euclidiana e rede),
   com n_pares, d_min_km, d_media_km, d_max_km, limite_inf_km, limite_sup_km,
   gamma, peso_wls e usada_no_ajuste (todas >= MIN_PARES=30).
2. Limite inferior do parâmetro pepita nas 60 dobras do LOOCV para rede_exp e euclid_c2:
   contagem de dobras com pepita textualmente 0.0000 (|pepita| < 5e-5), mediana,
   mínimo e máximo, critério e distribuição por famílias variográficas ajustadas.

Gera:
- bases/pnct-vmda/resultados/estrutura_lags_ajuste_wls_2024.csv (+ .prov.json)
- bases/pnct-vmda/resultados/pepita_limite_loocv_2024.csv (+ .prov.json)

Roda exclusivamente com a biblioteca padrão (stdlib-only).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
import pathlib
import statistics
import subprocess
import sys
from typing import Any, Sequence

from bin.pnct_caminhos import (
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTADOS = ROOT / "bases" / "pnct-vmda" / "resultados"
FONTE_BENCHMARK = ROOT / "bin" / "kriging_benchmark_justo.py"
CSV_BENCHMARK = RESULTADOS / "kriging_benchmark_justo.csv"
CSV_DISTANCIAS = RESULTADOS / "kriging_benchmark_justo_distancias.csv"
CSV_VARIOGRAMAS = RESULTADOS / "kriging_benchmark_justo_variogramas.csv"
CSV_REF_EMPIRICO = RESULTADOS / "semivariograma_empirico_2024.csv"
CSV_REF_RESUMO = RESULTADOS / "parametros_variograficos_resumo.csv"

CSV_SAIDA_LAGS = RESULTADOS / "estrutura_lags_ajuste_wls_2024.csv"
CSV_SAIDA_PEPITA = RESULTADOS / "pepita_limite_loocv_2024.csv"

# Constantes do benchmark (Decisões 1 e 3)
# N_CLASSES e MIN_PARES espelham bin/kriging_benchmark_justo.py L33-34
ANO_BASE: str = "2024"
ESQUEMA: str = "loocv"
RECORTE: str = "principal_ge240"
TIPO: str = "continua"
N_POSTOS_ESPERADO: int = 60
N_CLASSES: int = 10
MIN_PARES: int = 30
MODELOS_PEPITA: tuple[str, ...] = ("rede_exp", "euclid_c2")
REGRA_CLASSES: str = "largura_igual_0_a_metade_dmax"
CRITERIO_ZERO: str = "pepita_4casas_igual_0.0000"

COLUNAS_LAGS: tuple[str, ...] = (
    "metrica",
    "classe",
    "n_pares",
    "d_min_km",
    "d_media_km",
    "d_max_km",
    "usada_no_ajuste",
    "ano_base",
    "recorte",
    "n_postos",
    "limite_inf_km",
    "limite_sup_km",
    "gamma",
    "peso_wls",
    "regra_classes",
)

COLUNAS_PEPITA: tuple[str, ...] = (
    "modelo",
    "n_dobras_pepita_zero",
    "n_dobras_total",
    "pepita_mediana",
    "pepita_min",
    "pepita_max",
    "ano_base",
    "esquema",
    "recorte",
    "criterio_zero",
    "familias",
)


# ---------------------------------------------------------------------------
# Utilitários de hash, git, conversão e gravação (stdlib)
# ---------------------------------------------------------------------------

def calcular_sha256(caminho: pathlib.Path | str) -> str:
    """Calcula o hash SHA-256 de um arquivo."""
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


def formatar_decimal(valor: float | int | Decimal | str, casas: int) -> str:
    """Arredonda com ROUND_HALF_UP para o número fixado de casas decimais."""
    if isinstance(valor, Decimal):
        d = valor
    elif isinstance(valor, float):
        d = Decimal(repr(valor))
    else:
        d = Decimal(str(valor))
    padrao = "0." + "0" * casas if casas > 0 else "0"
    return str(d.quantize(Decimal(padrao), rounding=ROUND_HALF_UP))


def prov_vizinho(caminho_csv: pathlib.Path) -> pathlib.Path:
    """Caminho do .prov.json vizinho a um CSV."""
    return caminho_csv.with_suffix(".prov.json")


def verificar_sha_prov(caminho_csv: pathlib.Path) -> str:
    """Guarda dura da Decisão 2: confere se sha256 do CSV bate com seu .prov.json."""
    if not caminho_csv.exists():
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {caminho_csv}")
    p_prov = prov_vizinho(caminho_csv)
    if not p_prov.exists():
        raise FileNotFoundError(f"Arquivo .prov.json vizinho não encontrado: {p_prov}")
    sha_real = calcular_sha256(caminho_csv)
    with open(p_prov, "r", encoding="utf-8") as f:
        dados_prov = json.load(f)
    sha_prov = dados_prov.get("csv_sha256") or dados_prov.get("sha256")
    if sha_real != sha_prov:
        raise ValueError(
            f"SHA-256 divergente em {caminho_csv.name}: real {sha_real} != prov {sha_prov}"
        )
    return sha_real


def gravar_csv(
    caminho: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[dict[str, Any]],
) -> str:
    """Grava linhas em formato CSV e retorna o hash SHA-256 do arquivo gerado."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(colunas), lineterminator="\n")
        writer.writeheader()
        for r in linhas:
            writer.writerow({k: r.get(k, "") for k in colunas})
    return calcular_sha256(caminho)


# ---------------------------------------------------------------------------
# Funções puras (Decisões 2 a 7)
# ---------------------------------------------------------------------------

def selecionar_postos(
    linhas: Sequence[dict[str, Any]],
    n_esperado: int | None = None,
) -> list[dict[str, Any]]:
    """Filtra postos do benchmark e aplica guardas duras de integridade (Decisão 2).

    Filtro:
    - ano_base == ANO_BASE ("2024")
    - esquema == ESQUEMA ("loocv")
    - recorte == RECORTE ("principal_ge240")
    - tipo == TIPO ("continua"), se a coluna existir

    Guardas duras:
    - exatamente n_esperado postos distintos;
    - vmda_medido > 0 e finito;
    - y_log = ln(vmda_medido).
    """
    if n_esperado is None:
        n_esperado = n_postos_funil(ANO_BASE, "ramo_principal_ge240")
    postos: list[dict[str, Any]] = []
    vistos: set[str] = set()
    for r in linhas:
        if (
            str(r.get("ano_base", "")).strip() != ANO_BASE
            or str(r.get("esquema", "")).strip() != ESQUEMA
            or str(r.get("recorte", "")).strip() != RECORTE
        ):
            continue
        if "tipo" in r and str(r.get("tipo", "")).strip() != TIPO:
            continue
        id_posto = str(r.get("id_posto", "")).strip()
        if not id_posto:
            raise ValueError("id_posto vazio encontrado")
        if id_posto in vistos:
            raise ValueError(f"id_posto duplicado: {id_posto}")
        vistos.add(id_posto)
        vmda_str = str(r.get("vmda_medido", "")).strip()
        if not vmda_str:
            raise ValueError(f"vmda_medido vazio no posto {id_posto}")
        vmda = float(vmda_str)
        if not (vmda > 0 and math.isfinite(vmda)):
            raise ValueError(f"vmda_medido não positivo ou não finito no posto {id_posto}: {vmda}")
        postos.append({
            "id_posto": id_posto,
            "vmda_medido": vmda,
            "y_log": math.log(vmda),
        })
    if len(postos) != n_esperado:
        raise ValueError(
            f"Esperados {n_esperado} postos para {ANO_BASE}/{ESQUEMA}/{RECORTE}, "
            f"obtidos {len(postos)}"
        )
    return postos


def pares(
    ids: Sequence[dict[str, Any]] | dict[str, float] | set[str] | Sequence[str],
    linhas_dist: Sequence[dict[str, Any]],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Pares não ordenados entre os postos, retornando (pares_euclid, pares_rede).

    Cada par é uma tupla (distancia_m, diff2), onde diff2 = (y_a - y_b)^2.
    Aplica guardas duras:
    - exatamente n*(n-1)/2 pares não ordenados (1.770 para n=60);
    - d_euclid_m e d_rede_m > 0 e finitos;
    - nenhum par duplicado.
    """
    if isinstance(ids, dict):
        map_y = {str(k): float(v) for k, v in ids.items()}
        id_set = set(map_y.keys())
    elif isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], dict):
        map_y = {
            str(r["id_posto"]): float(r.get("y_log", math.log(float(r["vmda_medido"]))))
            for r in ids
        }
        id_set = set(map_y.keys())
    else:
        id_set = {str(x) for x in ids}
        map_y = {x: 0.0 for x in id_set}

    n = len(id_set)
    esperado = n * (n - 1) // 2

    vistos: set[tuple[str, str]] = set()
    pares_e: list[tuple[float, float]] = []
    pares_r: list[tuple[float, float]] = []

    for r in linhas_dist:
        a = str(r.get("id_posto_a", "")).strip()
        b = str(r.get("id_posto_b", "")).strip()
        if a not in id_set or b not in id_set or a == b:
            continue
        par_chave = (min(a, b), max(a, b))
        if par_chave in vistos:
            raise ValueError(f"Par duplicado na matriz de distâncias: {par_chave}")
        vistos.add(par_chave)

        de = float(r["d_euclid_m"])
        dr = float(r["d_rede_m"])
        if not (de > 0 and math.isfinite(de)):
            raise ValueError(f"d_euclid_m inválido ({de}) para par {par_chave}")
        if not (dr > 0 and math.isfinite(dr)):
            raise ValueError(f"d_rede_m inválido ({dr}) para par {par_chave}")

        diff2 = (map_y[a] - map_y[b]) ** 2
        pares_e.append((de, diff2))
        pares_r.append((dr, diff2))

    if len(vistos) != esperado:
        raise ValueError(
            f"Pares ausentes na matriz de distâncias: esperados {esperado}, obtidos {len(vistos)}"
        )

    return pares_e, pares_r


def classes(
    dists_e_dif2: Sequence[tuple[float, float]],
    n_classes: int = N_CLASSES,
    min_pares: int = MIN_PARES,
    tol_borda_m: float = 0.001,
) -> list[dict[str, Any]]:
    """Calcula classes de largura igual entre 0 e d_max/2 (Decisão 3).

    Classes semiabertas [lo, hi), com a última fechada [lo, hi]. Classes vazias
    são descartadas e a numeração segue a ordem das classes não vazias mantidas.
    Guarda de borda: erro duro se algum par estiver a menos de tol_borda_m de uma
    borda interna (garante determinismo float numpy x Python). A tolerância
    padrão é a precisão do CSV de distâncias (1 mm): ambos os lados da
    comparação (aqui em Python puro e o semivariograma empírico do
    fig_semivariogramas_2024 em numpy) leem o MESMO CSV arredondado ao
    milímetro, e a ambiguidade float de um valor da ordem de 1e6 m é ~1e-4 m —
    o padrão anterior de 1,0 m, calibrado nos pares das linhagens antigas,
    disparava falso-positivo na cl_dnit (par a 0,6 m de uma borda) sem risco
    real de bucketing divergente.
    """
    if not dists_e_dif2:
        raise ValueError("Lista de pares vazia para cálculo de classes")

    d_max = max(d for d, _ in dists_e_dif2)
    if not (d_max > 0 and math.isfinite(d_max)):
        raise ValueError(f"d_max não positivo ou não finito: {d_max}")

    h_max = d_max / 2.0
    largura = h_max / float(n_classes)
    bordas_internas = [k * largura for k in range(1, n_classes)]

    if tol_borda_m > 0:
        for d, _ in dists_e_dif2:
            for b in bordas_internas:
                if abs(d - b) < tol_borda_m:
                    raise ValueError(
                        f"Par com distância {d:.3f} m está a menos de {tol_borda_m} m "
                        f"da borda interna {b:.3f} m"
                    )

    resultado: list[dict[str, Any]] = []
    classe_num = 1
    for k in range(n_classes):
        lo_k = k * largura
        hi_k = (k + 1) * largura
        if k == n_classes - 1:
            pares_k = [p for p in dists_e_dif2 if lo_k <= p[0] <= hi_k]
        else:
            pares_k = [p for p in dists_e_dif2 if lo_k <= p[0] < hi_k]

        if not pares_k:
            continue

        n = len(pares_k)
        d_km_list = [p[0] / 1000.0 for p in pares_k]
        diff2_list = [p[1] for p in pares_k]

        d_min_km = min(d_km_list)
        d_media_km = sum(d_km_list) / float(n)
        d_max_km = max(d_km_list)
        gamma = sum(diff2_list) / (2.0 * float(n))
        peso_wls = float(n) / (gamma ** 2) if gamma > 0 else 0.0
        usada = "1" if n >= min_pares else "0"

        resultado.append({
            "classe": classe_num,
            "n_pares": n,
            "d_min_km": formatar_decimal(d_min_km, 3),
            "d_media_km": str(round(d_media_km, 3)),
            "d_max_km": formatar_decimal(d_max_km, 3),
            "usada_no_ajuste": usada,
            "limite_inf_km": formatar_decimal(lo_k / 1000.0, 3),
            "limite_sup_km": formatar_decimal(hi_k / 1000.0, 3),
            "gamma": formatar_decimal(gamma, 6),
            "peso_wls": formatar_decimal(peso_wls, 2),
        })
        classe_num += 1

    return resultado


def resumo_pepita(
    linhas_vario: Sequence[dict[str, Any]],
    modelo: str,
    ano_base: str = ANO_BASE,
    esquema: str = ESQUEMA,
    recorte: str = RECORTE,
    n_esperado: int | None = None,
) -> dict[str, Any]:
    """Resumo estatístico do parâmetro pepita no LOOCV para o modelo (Decisões 2 e 6).

    Critério zero: textualmente '0.0000' (|pepita| < 5e-5).
    Famílias: contagem por família em ordem alfabética (ex.: 'esferico=7;exponencial=53').
    """
    if n_esperado is None:
        n_esperado = n_postos_funil(ano_base, "ramo_principal_ge240")
    linhas_mod = [
        r for r in linhas_vario
        if str(r.get("ano_base", "")).strip() == ano_base
        and str(r.get("esquema", "")).strip() == esquema
        and str(r.get("recorte", "")).strip() == recorte
        and str(r.get("modelo", "")).strip() == modelo
    ]
    if len(linhas_mod) != n_esperado:
        raise ValueError(
            f"Esperadas exatamente {n_esperado} dobras para modelo={modelo}, obtidas {len(linhas_mod)}"
        )
    dobras_vistas: set[str] = set()
    valores_pepita: list[float] = []
    contagem_zero = 0
    contagem_familias: dict[str, int] = {}

    for r in linhas_mod:
        dobra = str(r.get("dobra", "")).strip()
        if not dobra:
            raise ValueError(f"Dobra vazia para modelo={modelo}")
        if dobra in dobras_vistas:
            raise ValueError(f"Dobra duplicada para modelo={modelo}: {dobra}")
        dobras_vistas.add(dobra)

        motivo = str(r.get("motivo", "")).strip()
        if motivo:
            raise ValueError(f"Motivo não vazio para modelo={modelo}, dobra={dobra}: {motivo}")

        pep_str = str(r.get("pepita", "")).strip()
        if not pep_str:
            raise ValueError(f"Pepita vazia para modelo={modelo}, dobra={dobra}")
        val = Decimal(pep_str)
        if not (val >= Decimal("0")):
            raise ValueError(f"Pepita inválida ({pep_str}) para modelo={modelo}, dobra={dobra}")

        if pep_str == "0.0000":
            contagem_zero += 1

        valores_pepita.append(val)

        fam = str(r.get("familia", "")).strip()
        if not fam:
            raise ValueError(f"Família vazia para modelo={modelo}, dobra={dobra}")
        contagem_familias[fam] = contagem_familias.get(fam, 0) + 1

    familias_str = ";".join(f"{k}={v}" for k, v in sorted(contagem_familias.items()))
    mediana = statistics.median(valores_pepita)
    p_min = min(valores_pepita)
    p_max = max(valores_pepita)

    return {
        "modelo": modelo,
        "n_dobras_pepita_zero": contagem_zero,
        "n_dobras_total": len(linhas_mod),
        "pepita_mediana": formatar_decimal(mediana, 4),
        "pepita_min": formatar_decimal(p_min, 4),
        "pepita_max": formatar_decimal(p_max, 4),
        "ano_base": ano_base,
        "esquema": esquema,
        "recorte": recorte,
        "criterio_zero": CRITERIO_ZERO,
        "familias": familias_str,
    }


def reconciliar_lags(
    linhas_saida: Sequence[dict[str, Any]],
    linhas_ref: Sequence[dict[str, Any]],
) -> None:
    """Valida as 20 classes de lags contra semivariograma_empirico_2024.csv (Decisão 4)."""
    if len(linhas_saida) != 20:
        raise ValueError(f"Esperadas 20 linhas na saída de lags, obtidas {len(linhas_saida)}")
    for r_calc in linhas_saida:
        metrica = str(r_calc["metrica"]).strip()
        classe = str(r_calc["classe"]).strip()
        candidatas = [
            r for r in linhas_ref
            if str(r.get("tipo_distancia", "")).strip() == metrica
            and str(r.get("classe", "")).strip() == classe
            and str(r.get("ano_base", "")).strip() == ANO_BASE
        ]
        if len(candidatas) != 1:
            raise ValueError(
                f"Classe {classe} da métrica {metrica} não encontrada no CSV de referência"
            )
        r_ref = candidatas[0]

        if int(r_calc["n_pares"]) != int(r_ref["n_pares"]):
            raise ValueError(
                f"n_pares divergente para {metrica} classe {classe}: "
                f"calc={r_calc['n_pares']} != ref={r_ref['n_pares']}"
            )
        if str(r_calc["usada_no_ajuste"]).strip() != str(r_ref["usada_no_ajuste"]).strip():
            raise ValueError(
                f"usada_no_ajuste divergente para {metrica} classe {classe}: "
                f"calc={r_calc['usada_no_ajuste']} != ref={r_ref['usada_no_ajuste']}"
            )
        if str(r_calc["d_media_km"]).strip() != str(r_ref["d_media_km"]).strip():
            raise ValueError(
                f"d_media_km divergente para {metrica} classe {classe}: "
                f"calc={r_calc['d_media_km']} != ref={r_ref['d_media_km']}"
            )
        g_calc = formatar_decimal(r_calc["gamma"], 6)
        g_ref = formatar_decimal(r_ref["gamma"], 6)
        if g_calc != g_ref:
            raise ValueError(
                f"gamma divergente a 6 casas para {metrica} classe {classe}: "
                f"calc={g_calc} != ref={g_ref}"
            )


def reconciliar_pepita(
    linhas_saida: Sequence[dict[str, Any]],
    linhas_ref: Sequence[dict[str, Any]],
    n_esperado: int | None = None,
) -> None:
    """Valida o resumo de pepita contra parametros_variograficos_resumo.csv (Decisão 4)."""
    if n_esperado is None:
        n_esperado = n_postos_funil(ANO_BASE, "ramo_principal_ge240")

    ref_loocv = [
        r for r in linhas_ref
        if str(r.get("ano_base", "")).strip() == ANO_BASE
        and str(r.get("esquema", "")).strip() == ESQUEMA
        and str(r.get("recorte", "")).strip() == RECORTE
    ]

    # rede_exp
    linhas_rede = [r for r in ref_loocv if str(r.get("modelo", "")).strip() == "rede_exp"]
    if not linhas_rede:
        raise ValueError("Modelo rede_exp ausente no resumo de variogramas")
    n_dobras_rede = sum(int(r["n_dobras"]) for r in linhas_rede)
    if n_dobras_rede != n_esperado:
        raise ValueError(f"Soma de dobras rede_exp no resumo ({n_dobras_rede}) != {n_esperado}")
    saida_rede = [r for r in linhas_saida if str(r.get("modelo", "")).strip() == "rede_exp"]
    if len(saida_rede) != 1:
        raise ValueError("Linha rede_exp ausente na saída de pepita")
    sr = saida_rede[0]
    r_rede = linhas_rede[0]
    if sr["pepita_mediana"] != r_rede["pepita_mediana"]:
        raise ValueError(
            f"rede_exp pepita_mediana diverge: {sr['pepita_mediana']} != {r_rede['pepita_mediana']}"
        )
    if sr["pepita_min"] != r_rede["pepita_min"]:
        raise ValueError(
            f"rede_exp pepita_min diverge: {sr['pepita_min']} != {r_rede['pepita_min']}"
        )
    if sr["pepita_max"] != r_rede["pepita_max"]:
        raise ValueError(
            f"rede_exp pepita_max diverge: {sr['pepita_max']} != {r_rede['pepita_max']}"
        )

    # euclid_c2
    linhas_c2 = [r for r in ref_loocv if str(r.get("modelo", "")).strip() == "euclid_c2"]
    if not linhas_c2:
        raise ValueError("Modelo euclid_c2 ausente no resumo de variogramas")
    n_dobras_c2 = sum(int(r["n_dobras"]) for r in linhas_c2)
    if n_dobras_c2 != n_esperado:
        raise ValueError(f"Soma de dobras euclid_c2 no resumo ({n_dobras_c2}) != {n_esperado}")
    saida_c2 = [r for r in linhas_saida if str(r.get("modelo", "")).strip() == "euclid_c2"]
    if len(saida_c2) != 1:
        raise ValueError("Linha euclid_c2 ausente na saída de pepita")
    sc2 = saida_c2[0]
    menor_min = formatar_decimal(min(float(r["pepita_min"]) for r in linhas_c2), 4)
    maior_max = formatar_decimal(max(float(r["pepita_max"]) for r in linhas_c2), 4)
    if sc2["pepita_min"] != menor_min:
        raise ValueError(f"euclid_c2 pepita_min diverge: {sc2['pepita_min']} != {menor_min}")
    if sc2["pepita_max"] != maior_max:
        raise ValueError(f"euclid_c2 pepita_max diverge: {sc2['pepita_max']} != {maior_max}")


# ---------------------------------------------------------------------------
# Execução principal (I/O, geração e gravação com .prov.json)
# ---------------------------------------------------------------------------

def executar(
    caminho_benchmark: pathlib.Path | None = None,
    caminho_dist: pathlib.Path | None = None,
    caminho_vario: pathlib.Path | None = None,
    caminho_ref_empirico: pathlib.Path | None = None,
    caminho_ref_resumo: pathlib.Path | None = None,
    saida_lags: pathlib.Path | None = None,
    saida_pepita: pathlib.Path | None = None,
    n_esperado: int | None = None,
) -> int:
    """Executa a consolidação determinística de lags e pepita de 2024."""
    res_dir = pnct_resultados_dir()
    caminho_benchmark = caminho_benchmark if caminho_benchmark is not None else res_dir / "kriging_benchmark_justo.csv"
    caminho_dist = caminho_dist if caminho_dist is not None else res_dir / "kriging_benchmark_justo_distancias.csv"
    caminho_vario = caminho_vario if caminho_vario is not None else res_dir / "kriging_benchmark_justo_variogramas.csv"
    caminho_ref_empirico = caminho_ref_empirico if caminho_ref_empirico is not None else res_dir / "semivariograma_empirico_2024.csv"
    caminho_ref_resumo = caminho_ref_resumo if caminho_ref_resumo is not None else res_dir / "parametros_variograficos_resumo.csv"
    saida_lags = saida_lags if saida_lags is not None else res_dir / "estrutura_lags_ajuste_wls_2024.csv"
    saida_pepita = saida_pepita if saida_pepita is not None else res_dir / "pepita_limite_loocv_2024.csv"

    if n_esperado is None:
        n_esperado = n_postos_funil(ANO_BASE, "ramo_principal_ge240")

    # 1. Conferência de integridade das entradas via proveniência (Decisão 2)
    shas = {
        caminho_benchmark: verificar_sha_prov(caminho_benchmark),
        caminho_dist: verificar_sha_prov(caminho_dist),
        caminho_vario: verificar_sha_prov(caminho_vario),
        caminho_ref_empirico: verificar_sha_prov(caminho_ref_empirico),
        caminho_ref_resumo: verificar_sha_prov(caminho_ref_resumo),
    }

    # Leitura dos CSVs de entrada
    with open(caminho_benchmark, "r", encoding="utf-8") as f:
        linhas_benchmark = list(csv.DictReader(f))
    with open(caminho_dist, "r", encoding="utf-8") as f:
        linhas_dist = list(csv.DictReader(f))
    with open(caminho_vario, "r", encoding="utf-8") as f:
        linhas_vario = list(csv.DictReader(f))
    with open(caminho_ref_empirico, "r", encoding="utf-8") as f:
        linhas_ref_empirico = list(csv.DictReader(f))
    with open(caminho_ref_resumo, "r", encoding="utf-8") as f:
        linhas_ref_resumo = list(csv.DictReader(f))

    # 2. Filtragem e estruturação de postos e pares
    postos = selecionar_postos(linhas_benchmark, n_esperado=n_esperado)
    pares_e, pares_r = pares(postos, linhas_dist)

    # 3. Cálculo das classes de lags (Decisões 3 e 5)
    classes_e = classes(pares_e, n_classes=N_CLASSES, min_pares=MIN_PARES)
    classes_r = classes(pares_r, n_classes=N_CLASSES, min_pares=MIN_PARES)

    linhas_saida_lags: list[dict[str, Any]] = []
    for metrica, classes_metrica in (("euclidiana", classes_e), ("rede", classes_r)):
        for r in classes_metrica:
            linhas_saida_lags.append({
                "metrica": metrica,
                "classe": str(r["classe"]),
                "n_pares": str(r["n_pares"]),
                "d_min_km": r["d_min_km"],
                "d_media_km": r["d_media_km"],
                "d_max_km": r["d_max_km"],
                "usada_no_ajuste": r["usada_no_ajuste"],
                "ano_base": ANO_BASE,
                "recorte": RECORTE,
                "n_postos": str(len(postos)),
                "limite_inf_km": r["limite_inf_km"],
                "limite_sup_km": r["limite_sup_km"],
                "gamma": r["gamma"],
                "peso_wls": r["peso_wls"],
                "regra_classes": REGRA_CLASSES,
            })

    # Reconciliação dos lags (Decisão 4)
    reconciliar_lags(linhas_saida_lags, linhas_ref_empirico)

    # 4. Cálculo do resumo de pepita (Decisões 6 e 7)
    linhas_saida_pepita: list[dict[str, Any]] = []
    for mod in MODELOS_PEPITA:
        res_p = resumo_pepita(linhas_vario, mod, n_esperado=n_esperado)
        linhas_saida_pepita.append({
            "modelo": mod,
            "n_dobras_pepita_zero": str(res_p["n_dobras_pepita_zero"]),
            "n_dobras_total": str(res_p["n_dobras_total"]),
            "pepita_mediana": res_p["pepita_mediana"],
            "pepita_min": res_p["pepita_min"],
            "pepita_max": res_p["pepita_max"],
            "ano_base": res_p["ano_base"],
            "esquema": res_p["esquema"],
            "recorte": res_p["recorte"],
            "criterio_zero": res_p["criterio_zero"],
            "familias": res_p["familias"],
        })

    # Reconciliação da pepita (Decisão 4)
    reconciliar_pepita(linhas_saida_pepita, linhas_ref_resumo, n_esperado=n_esperado)

    # 5. Gravação dos arquivos CSV
    sha_lags = gravar_csv(saida_lags, COLUNAS_LAGS, linhas_saida_lags)
    sha_pepita = gravar_csv(saida_pepita, COLUNAS_PEPITA, linhas_saida_pepita)

    # 6. Gravação da proveniência (.prov.json)
    commit = obter_git_commit()
    prov_benchmark = json.loads(prov_vizinho(caminho_benchmark).read_text(encoding="utf-8"))
    prov_dist = json.loads(prov_vizinho(caminho_dist).read_text(encoding="utf-8"))
    prov_vario = json.loads(prov_vizinho(caminho_vario).read_text(encoding="utf-8"))
    prov_empirico = json.loads(prov_vizinho(caminho_ref_empirico).read_text(encoding="utf-8"))
    prov_resumo = json.loads(prov_vizinho(caminho_ref_resumo).read_text(encoding="utf-8"))

    entradas = {
        "kriging_benchmark_justo": {
            "caminho": str(caminho_benchmark.resolve()),
            "sha256": shas[caminho_benchmark],
            "commit": prov_benchmark.get("commit", ""),
        },
        "kriging_benchmark_justo_prov": {
            "caminho": str(prov_vizinho(caminho_benchmark).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_benchmark)),
        },
        "kriging_benchmark_justo_distancias": {
            "caminho": str(caminho_dist.resolve()),
            "sha256": shas[caminho_dist],
            "commit": prov_dist.get("commit", ""),
        },
        "kriging_benchmark_justo_distancias_prov": {
            "caminho": str(prov_vizinho(caminho_dist).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_dist)),
        },
        "kriging_benchmark_justo_variogramas": {
            "caminho": str(caminho_vario.resolve()),
            "sha256": shas[caminho_vario],
            "commit": prov_vario.get("commit", ""),
        },
        "kriging_benchmark_justo_variogramas_prov": {
            "caminho": str(prov_vizinho(caminho_vario).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_vario)),
        },
        "semivariograma_empirico_2024": {
            "caminho": str(caminho_ref_empirico.resolve()),
            "sha256": shas[caminho_ref_empirico],
            "commit": prov_empirico.get("commit", ""),
        },
        "semivariograma_empirico_2024_prov": {
            "caminho": str(prov_vizinho(caminho_ref_empirico).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_ref_empirico)),
        },
        "parametros_variograficos_resumo": {
            "caminho": str(caminho_ref_resumo.resolve()),
            "sha256": shas[caminho_ref_resumo],
            "commit": prov_resumo.get("commit", ""),
        },
        "parametros_variograficos_resumo_prov": {
            "caminho": str(prov_vizinho(caminho_ref_resumo).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_ref_resumo)),
        },
        "kriging_benchmark_justo_fonte": {
            "caminho": str(FONTE_BENCHMARK.resolve()),
            "sha256": calcular_sha256(FONTE_BENCHMARK),
        },
    }

    constantes_lags = {
        "ano_base": ANO_BASE,
        "esquema": ESQUEMA,
        "recorte": RECORTE,
        "tipo": TIPO,
        "n_classes": N_CLASSES,
        "min_pares": MIN_PARES,
        "regra_classes": REGRA_CLASSES,
    }
    prov_lags = {
        "script": "bin/estrutura_lags_pepita_2024.py",
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes_lags,
        "csv_sha256": sha_lags,
        "sha256": sha_lags,
        "linhas": len(linhas_saida_lags),
    }
    with open(prov_vizinho(saida_lags), "w", encoding="utf-8") as f:
        json.dump(prov_lags, f, indent=2, ensure_ascii=False)
        f.write("\n")

    constantes_pepita = {
        "ano_base": ANO_BASE,
        "esquema": ESQUEMA,
        "recorte": RECORTE,
        "modelos": list(MODELOS_PEPITA),
        "criterio_zero": CRITERIO_ZERO,
    }
    prov_pepita = {
        "script": "bin/estrutura_lags_pepita_2024.py",
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes_pepita,
        "csv_sha256": sha_pepita,
        "sha256": sha_pepita,
        "linhas": len(linhas_saida_pepita),
    }
    with open(prov_vizinho(saida_pepita), "w", encoding="utf-8") as f:
        json.dump(prov_pepita, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"OK: {len(linhas_saida_lags)} linhas em {saida_lags.relative_to(ROOT)}")
    print(f"OK: {len(linhas_saida_pepita)} linhas em {saida_pepita.relative_to(ROOT)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=pathlib.Path, default=None)
    parser.add_argument("--distancias", type=pathlib.Path, default=None)
    parser.add_argument("--variogramas", type=pathlib.Path, default=None)
    parser.add_argument("--empirico", type=pathlib.Path, default=None)
    parser.add_argument("--resumo", type=pathlib.Path, default=None)
    parser.add_argument("--saida-lags", type=pathlib.Path, default=None)
    parser.add_argument("--saida-pepita", type=pathlib.Path, default=None)
    parser.add_argument("--n-postos", type=int, default=None)
    args = parser.parse_args(argv)
    return executar(
        caminho_benchmark=args.benchmark,
        caminho_dist=args.distancias,
        caminho_vario=args.variogramas,
        caminho_ref_empirico=args.empirico,
        caminho_ref_resumo=args.resumo,
        saida_lags=args.saida_lags,
        saida_pepita=args.saida_pepita,
        n_esperado=args.n_postos,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
