#!/usr/bin/env python3
"""Bootstrap por cluster de corredor e Moran dos ΔGEH de 2024 (R5-01, parecer 05).

Consolida, sem reexecutar o benchmark de kriging:
1. Bootstrap por cluster de corredor no Bloco Corredor de 2024 (n=60 postos, 10
   corredores), modelos rede_exp x euclid_c2: reamostragem dos 10 corredores com
   reposição (R=2000 réplicas, semente 20261021), calculando IC 95% percentílico
   para ΔGEH e ΔRMSE, confrontado com o IC posto-a-posto já publicado.
2. Índice I de Moran dos ΔGEH pareados do LOOCV de 2024 (n=60 postos, 1770 pares)
   sob duas matrizes W padronizadas na linha: inv_d_rede e mesma_br (999 permutações).

Gera:
- bases/pnct-vmda/resultados/bootstrap_cluster_corredor_2024.csv (+ .prov.json)
- bases/pnct-vmda/resultados/moran_delta_geh_loocv_2024.csv (+ .prov.json)

Roda exclusivamente com a biblioteca padrão (stdlib-only).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
import pathlib
import random
import statistics
import subprocess
import sys
from typing import Any, Sequence

from bin.pnct_caminhos import (
    n_br_funil,
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTADOS = ROOT / "bases" / "pnct-vmda" / "resultados"
FONTE_BENCHMARK = ROOT / "bin" / "kriging_benchmark_justo.py"
CSV_BENCHMARK = RESULTADOS / "kriging_benchmark_justo.csv"
CSV_METRICAS = RESULTADOS / "kriging_benchmark_justo_metricas.csv"
CSV_DISTANCIAS = RESULTADOS / "kriging_benchmark_justo_distancias.csv"
CSV_SAIDA_BOOT = RESULTADOS / "bootstrap_cluster_corredor_2024.csv"
CSV_SAIDA_MORAN = RESULTADOS / "moran_delta_geh_loocv_2024.csv"

ANO_BASE: str = "2024"
RECORTE: str = "principal_ge240"
TIPO: str = "continua"
MODELO_A: str = "rede_exp"
MODELO_B: str = "euclid_c2"
R_BOOT: int = 2000
SEMENTE: int = 20261021
N_PERM: int = 999

COLUNAS_BOOT: tuple[str, ...] = (
    "ano_base",
    "esquema",
    "recorte",
    "tipo",
    "modelo_a",
    "modelo_b",
    "metrica",
    "delta",
    "ic95_inf",
    "ic95_sup",
    "unidade_reamostragem",
    "n_postos",
    "n_unidades",
    "r_boot",
    "semente",
    "metodo_ic",
    "fonte",
)

COLUNAS_MORAN: tuple[str, ...] = (
    "ano_base",
    "esquema",
    "recorte",
    "tipo",
    "variavel",
    "pesos",
    "padronizacao",
    "n_postos",
    "n_pares",
    "n_isolados",
    "moran_i",
    "esperado_i",
    "media_perm",
    "dp_perm",
    "z_perm",
    "p_perm",
    "n_perm",
    "semente",
)


# ---------------------------------------------------------------------------
# Utilitários de hash, git, conversão e gravação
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

def selecionar(
    linhas: Sequence[dict[str, Any]],
    esquema: str,
    n_esperado: int | None = None,
) -> list[dict[str, Any]]:
    """Filtra linhas do benchmark e aplica guardas duras de integridade (Decisão 2).

    Filtro:
    - ano_base == ANO_BASE ("2024")
    - esquema == esquema ("bloco_corredor" ou "loocv")
    - recorte == RECORTE ("principal_ge240")
    - tipo == TIPO ("continua")

    Guardas duras:
    - exatamente n_esperado linhas (conforme funil da linhagem ativa);
    - id_posto único entre as linhas selecionadas;
    - motivo_<modelo_a> e motivo_<modelo_b> vazios;
    - colunas numéricas preenchidas e finitas: geh_rede_exp, geh_euclid_c2,
      vmda_medido, vmda_rede_exp, vmda_euclid_c2;
    - se esquema == "bloco_corredor":
        - dobra == br em todas as linhas;
        - exatamente 10 corredores distintos.
    """
    if n_esperado is None:
        n_esperado = n_postos_funil(ANO_BASE, "ramo_principal_ge240")

    selecionadas = [
        r for r in linhas
        if str(r.get("ano_base", "")).strip() == ANO_BASE
        and str(r.get("esquema", "")).strip() == esquema
        and str(r.get("recorte", "")).strip() == RECORTE
        and str(r.get("tipo", "")).strip() == TIPO
    ]

    if len(selecionadas) != n_esperado:
        raise ValueError(
            f"esperadas exatamente {n_esperado} linhas para ano_base={ANO_BASE}, esquema={esquema}, "
            f"recorte={RECORTE}, tipo={TIPO}; encontradas {len(selecionadas)}"
        )

    postos_vistos: set[str] = set()
    for r in selecionadas:
        posto = str(r.get("id_posto", "")).strip()
        if not posto:
            raise ValueError(f"linha no esquema {esquema} com id_posto vazio")
        if posto in postos_vistos:
            raise ValueError(f"id_posto duplicado no esquema {esquema}: {posto}")
        postos_vistos.add(posto)

        for mod in (MODELO_A, MODELO_B):
            col_motivo = f"motivo_{mod}"
            motivo = str(r.get(col_motivo, "")).strip()
            if motivo:
                raise ValueError(
                    f"linha {posto} com {col_motivo} preenchido: '{motivo}'"
                )

        colunas_num = (
            f"geh_{MODELO_A}",
            f"geh_{MODELO_B}",
            "vmda_medido",
            f"vmda_{MODELO_A}",
            f"vmda_{MODELO_B}",
        )
        for col in colunas_num:
            val_raw = r.get(col)
            if val_raw is None or str(val_raw).strip() == "":
                raise ValueError(f"linha {posto} com {col} vazio ou ausente")
            try:
                v = float(val_raw)
            except (ValueError, TypeError):
                raise ValueError(f"linha {posto} com {col} não numérico: '{val_raw}'")
            if not math.isfinite(v):
                raise ValueError(f"linha {posto} com {col} não finito: {v}")

    if esquema == "bloco_corredor":
        corredores_vistos: set[str] = set()
        for r in selecionadas:
            dobra = str(r.get("dobra", "")).strip()
            br = str(r.get("br", "")).strip()
            if dobra != br:
                raise ValueError(
                    f"linha {r.get('id_posto')} no bloco_corredor com dobra != br: dobra={dobra}, br={br}"
                )
            corredores_vistos.add(br)
        n_corr_exp = n_br_funil(ANO_BASE, RECORTE)
        if len(corredores_vistos) != n_corr_exp:
            raise ValueError(
                f"esperados exatamente {n_corr_exp} corredores no bloco_corredor, encontrados {len(corredores_vistos)}"
            )

    return selecionadas


def agrupar_corredores(
    linhas: Sequence[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Agrupa linhas por corredor (br) ordenando corredores por int(br) e postos por id_posto (Decisão 3)."""
    grupos: dict[str, list[dict[str, Any]]] = {}
    for r in linhas:
        br = str(r.get("br", "")).strip()
        if not br:
            raise ValueError("linha com br vazio ao agrupar corredores")
        grupos.setdefault(br, []).append(r)

    chaves_ordenadas = sorted(grupos.keys(), key=lambda k: int(k))
    resultado: list[list[dict[str, Any]]] = []
    for k in chaves_ordenadas:
        postos = sorted(grupos[k], key=lambda x: str(x.get("id_posto", "")).strip())
        resultado.append(postos)
    return resultado


def estatisticas(postos: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """Calcula estatísticas pontuais (delta_geh, delta_rmse) sobre um conjunto de postos (Decisão 3).

    - delta_geh = média(geh_rede_exp - geh_euclid_c2) por posto
    - delta_rmse = sqrt(mean(err_rede^2)) - sqrt(mean(err_euclid^2)),
      com erro = vmda_* - vmda_medido.
    """
    n = len(postos)
    if n == 0:
        raise ValueError("postos não pode ser vazio para cálculo de estatísticas")
    soma_d_geh = 0.0
    soma_err_a_sq = 0.0
    soma_err_b_sq = 0.0
    for p in postos:
        geh_a = float(p[f"geh_{MODELO_A}"])
        geh_b = float(p[f"geh_{MODELO_B}"])
        soma_d_geh += (geh_a - geh_b)

        vmda_med = float(p["vmda_medido"])
        vmda_a = float(p[f"vmda_{MODELO_A}"])
        vmda_b = float(p[f"vmda_{MODELO_B}"])
        err_a = vmda_a - vmda_med
        err_b = vmda_b - vmda_med
        soma_err_a_sq += err_a * err_a
        soma_err_b_sq += err_b * err_b

    d_geh = soma_d_geh / n
    rmse_a = math.sqrt(soma_err_a_sq / n)
    rmse_b = math.sqrt(soma_err_b_sq / n)
    d_rmse = rmse_a - rmse_b
    return d_geh, d_rmse


def bootstrap_cluster(
    corredores: Sequence[Sequence[dict[str, Any]]],
    r_boot: int = R_BOOT,
    semente: int = SEMENTE,
) -> tuple[list[float], list[float]]:
    """Gera réplicas de bootstrap por cluster de corredor (Decisão 3).

    Por réplica:
    - sorteia len(corredores) corredores com reposição via rng.choice;
    - junta todos os postos dos corredores sorteados;
    - calcula (delta_geh, delta_rmse) sobre os postos da réplica.
    Retorna (boot_geh, boot_rmse).
    """
    if not corredores:
        raise ValueError("corredores não pode ser vazio")
    rng = random.Random(semente)
    n_clusters = len(corredores)
    boot_geh: list[float] = []
    boot_rmse: list[float] = []
    for _ in range(r_boot):
        sorteados = [rng.choice(corredores) for _ in range(n_clusters)]
        postos_replica = [p for corr in sorteados for p in corr]
        dg, dr = estatisticas(postos_replica)
        boot_geh.append(dg)
        boot_rmse.append(dr)
    return boot_geh, boot_rmse


def percentil(vals: Sequence[float], p: float) -> float:
    """Interpolação linear do percentil idêntica a numpy.percentile default (Decisão 3).

    h = (N - 1) * p, com p em [0, 1].
    Interpola linearmente entre os vizinhos.
    """
    if not vals:
        raise ValueError("vals não pode ser vazio")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p deve estar em [0.0, 1.0], recebido {p}")
    vs = sorted(float(v) for v in vals)
    n = len(vs)
    if n == 1:
        return vs[0]
    h = (n - 1) * p
    i = int(math.floor(h))
    j = int(math.ceil(h))
    frac = h - i
    return vs[i] + frac * (vs[j] - vs[i])


def validar_distancias(
    ids: Sequence[str],
    linhas_dist: Sequence[dict[str, Any]],
) -> tuple[dict[tuple[str, str], float], int]:
    """Valida integridade dos pares de distância e monta mapa de distâncias em rede (Decisão 2).

    Exige para cada par não ordenado dos postos:
    - exatamente uma linha em linhas_dist;
    - conectado == 1;
    - d_rede_m > 0 e finito;
    - total de pares == n*(n-1)/2.

    Retorna (mapa_distancias, n_pares).
    """
    id_set = set(str(pid).strip() for pid in ids)
    n = len(id_set)
    esperado = n * (n - 1) // 2
    mapa: dict[tuple[str, str], float] = {}
    pares_vistos: set[tuple[str, str]] = set()

    for row in linhas_dist:
        pa = str(row.get("id_posto_a", "")).strip()
        pb = str(row.get("id_posto_b", "")).strip()
        if pa in id_set and pb in id_set:
            if pa == pb:
                raise ValueError(f"auto-par em distâncias: {pa}")
            par = tuple(sorted([pa, pb]))
            if par in pares_vistos:
                raise ValueError(f"par de postos duplicado em distâncias: {par}")
            pares_vistos.add(par)

            conectado = str(row.get("conectado", "")).strip()
            if conectado != "1":
                raise ValueError(f"par {par} não conectado: conectado={conectado}")

            d_raw = row.get("d_rede_m")
            if d_raw is None or str(d_raw).strip() == "":
                raise ValueError(f"par {par} com d_rede_m vazio")
            try:
                d_val = float(d_raw)
            except (ValueError, TypeError):
                raise ValueError(f"par {par} com d_rede_m não numérico: '{d_raw}'")
            if d_val <= 0 or not math.isfinite(d_val):
                raise ValueError(f"par {par} com d_rede_m inválido: {d_val}")

            mapa[(pa, pb)] = d_val
            mapa[(pb, pa)] = d_val

    if len(pares_vistos) != esperado:
        raise ValueError(
            f"pares de distâncias incompletos: esperados {esperado}, encontrados {len(pares_vistos)}"
        )

    return mapa, len(pares_vistos)


def matriz_pesos(
    ids: Sequence[str],
    tipo_pesos: str,
    *,
    distancias: dict[tuple[str, str], float] | Sequence[dict[str, Any]] | None = None,
    br_por_id: dict[str, str] | Sequence[dict[str, Any]] | None = None,
) -> list[list[float]]:
    """Monta matriz de pesos W padronizada na linha (Decisão 6).

    Tipos de pesos suportados:
    - 'inv_d_rede': w_ij = 1 / d_rede_m (i != j)
    - 'mesma_br': w_ij = 1 se mesmo br (i != j)

    Padronização na linha: cada linha é dividida pela sua soma.
    Linha isolada (soma zero) permanece com zeros.
    """
    n = len(ids)
    if n == 0:
        raise ValueError("ids não pode ser vazio")

    W = [[0.0] * n for _ in range(n)]

    if tipo_pesos == "inv_d_rede":
        if distancias is None:
            raise ValueError("distâncias necessárias para 'inv_d_rede'")
        if isinstance(distancias, dict):
            d_map = distancias
        else:
            d_map, _ = validar_distancias(ids, distancias)

        for i in range(n):
            for j in range(n):
                if i != j:
                    d = d_map.get((ids[i], ids[j]))
                    if d is None or d <= 0:
                        raise ValueError(f"distância ausente ou <= 0 para ({ids[i]}, {ids[j]})")
                    W[i][j] = 1.0 / d

    elif tipo_pesos == "mesma_br":
        if br_por_id is None:
            raise ValueError("br_por_id necessário para 'mesma_br'")
        if isinstance(br_por_id, dict):
            br_map = br_por_id
        else:
            br_map = {str(r["id_posto"]).strip(): str(r["br"]).strip() for r in br_por_id}

        for i in range(n):
            for j in range(n):
                if i != j and br_map[ids[i]] == br_map[ids[j]]:
                    W[i][j] = 1.0
    else:
        raise ValueError(f"tipo de pesos desconhecido: '{tipo_pesos}'")

    for i in range(n):
        s = sum(W[i])
        if s > 0:
            W[i] = [w / s for w in W[i]]

    return W


def moran(vals: Sequence[float], W: Sequence[Sequence[float]]) -> float:
    """Calcula o índice I de Moran para um vetor vals e matriz W (Decisão 6).

    I = (n / S0) * (sum_{i,j} w_{ij} z_i z_j) / sum_i z_i^2, com z_i = x_i - media(x).
    """
    n = len(vals)
    if n < 2:
        raise ValueError("moran exige pelo menos 2 observações")
    if len(W) != n or any(len(row) != n for row in W):
        raise ValueError(f"W deve ser uma matriz quadrada {n}x{n}")

    media = sum(vals) / n
    z = [v - media for v in vals]
    z2ss = sum(zi * zi for zi in z)
    if z2ss <= 1e-15:
        raise ValueError("variância nula no vetor para cálculo de Moran")

    s0 = sum(sum(row) for row in W)
    if s0 <= 0:
        raise ValueError("soma dos pesos S0 é <= 0")

    inum = sum(W[i][j] * z[i] * z[j] for i in range(n) for j in range(n))
    return (n / s0) * (inum / z2ss)


def moran_permutacao(
    vals: Sequence[float],
    W: Sequence[Sequence[float]],
    n_perm: int = N_PERM,
    semente: int = SEMENTE,
) -> dict[str, Any]:
    """Calcula Moran I e inferência por permutação com uma instância de random.Random por W (Decisão 6)."""
    n = len(vals)
    I_obs = moran(vals, W)
    E_I = -1.0 / (n - 1)
    n_isolados = sum(1 for row in W if sum(row) == 0.0)

    rng = random.Random(semente)
    I_perms: list[float] = []
    for _ in range(n_perm):
        copia = list(vals)
        rng.shuffle(copia)
        I_perms.append(moran(copia, W))

    n_ge = sum(1 for ip in I_perms if ip >= I_obs)
    p_perm = (1.0 + n_ge) / (n_perm + 1.0)
    med_perm = statistics.mean(I_perms)
    dp_perm = statistics.stdev(I_perms)
    z_perm = (I_obs - med_perm) / dp_perm if dp_perm > 0 else 0.0

    return {
        "moran_i": I_obs,
        "esperado_i": E_I,
        "n_isolados": n_isolados,
        "media_perm": med_perm,
        "dp_perm": dp_perm,
        "z_perm": z_perm,
        "p_perm": p_perm,
        "n_perm": n_perm,
        "semente": semente,
    }


def reconciliar(
    pontual_geh: float,
    pontual_rmse: float,
    linhas_metricas: Sequence[dict[str, Any]],
) -> dict[str, str]:
    """Reconcilia as métricas pontuais contra o arquivo já publicado (Decisão 4)."""
    linhas_bloco = [
        m for m in linhas_metricas
        if str(m.get("ano_base", "")).strip() == ANO_BASE
        and str(m.get("recorte", "")).strip() == RECORTE
        and str(m.get("esquema", "")).strip() == "bloco_corredor"
        and str(m.get("tipo", "")).strip() == TIPO
        and str(m.get("bloco_oficial", "")).strip() == "todos"
    ]
    comp = [
        m for m in linhas_bloco
        if str(m.get("modelo", "")).strip() == MODELO_A
        and str(m.get("comparador", "")).strip() == MODELO_B
    ]
    if len(comp) != 1:
        raise ValueError(
            f"linha de métricas publicada não encontrada para modelo={MODELO_A}, comparador={MODELO_B}"
        )
    m_comp = comp[0]
    calc_geh = formatar_decimal(pontual_geh, 4)
    pub_geh = str(m_comp.get("delta_geh", "")).strip()
    if calc_geh != pub_geh:
        raise ValueError(
            f"reconciliação falhou para delta_geh: calculado ({calc_geh}) != publicado ({pub_geh})"
        )

    m_rede = [
        m for m in linhas_bloco
        if str(m.get("modelo", "")).strip() == MODELO_A
        and str(m.get("comparador", "")).strip() == ""
    ]
    m_euclid = [
        m for m in linhas_bloco
        if str(m.get("modelo", "")).strip() == MODELO_B
        and str(m.get("comparador", "")).strip() == ""
    ]
    if len(m_rede) != 1 or len(m_euclid) != 1:
        raise ValueError(
            f"linhas de modelos publicadas não encontradas para modelo={MODELO_A} ou {MODELO_B}"
        )

    rmse_rede = Decimal(str(m_rede[0].get("rmse", "")).strip())
    rmse_euclid = Decimal(str(m_euclid[0].get("rmse", "")).strip())
    diff_pub = rmse_rede - rmse_euclid
    calc_rmse = Decimal(formatar_decimal(pontual_rmse, 2))
    if abs(calc_rmse - diff_pub) > Decimal("0.01"):
        raise ValueError(
            f"reconciliação falhou para delta_rmse: calculado ({calc_rmse}) != publicado ({diff_pub})"
        )

    return {
        "delta_geh": pub_geh,
        "ic_inf_posto": str(m_comp.get("ic_inf", "")).strip(),
        "ic_sup_posto": str(m_comp.get("ic_sup", "")).strip(),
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


def executar(
    resultados_dir: pathlib.Path | None = None,
    csv_benchmark: pathlib.Path | None = None,
    csv_metricas: pathlib.Path | None = None,
    csv_distancias: pathlib.Path | None = None,
    csv_saida_boot: pathlib.Path | None = None,
    csv_saida_moran: pathlib.Path | None = None,
) -> int:
    res_dir = resultados_dir if resultados_dir is not None else pnct_resultados_dir()
    caminho_benchmark = csv_benchmark if csv_benchmark is not None else res_dir / "kriging_benchmark_justo.csv"
    caminho_metricas = csv_metricas if csv_metricas is not None else res_dir / "kriging_benchmark_justo_metricas.csv"
    caminho_distancias = csv_distancias if csv_distancias is not None else res_dir / "kriging_benchmark_justo_distancias.csv"
    caminho_saida_boot = csv_saida_boot if csv_saida_boot is not None else res_dir / "bootstrap_cluster_corredor_2024.csv"
    caminho_saida_moran = csv_saida_moran if csv_saida_moran is not None else res_dir / "moran_delta_geh_loocv_2024.csv"

    commit = obter_git_commit(ROOT)
    prov_saida_boot = prov_vizinho(caminho_saida_boot)
    prov_saida_moran = prov_vizinho(caminho_saida_moran)

    arquivos_entrada = (
        FONTE_BENCHMARK,
        caminho_benchmark,
        caminho_metricas,
        caminho_distancias,
        prov_vizinho(caminho_benchmark),
        prov_vizinho(caminho_metricas),
        prov_vizinho(caminho_distancias),
    )
    for caminho in arquivos_entrada:
        if not caminho.exists():
            print(f"ERRO: arquivo de entrada não encontrado: {caminho}", file=sys.stderr)
            return 1

    prov_bench = _ler_json(prov_vizinho(caminho_benchmark))
    prov_metr = _ler_json(prov_vizinho(caminho_metricas))
    prov_dist = _ler_json(prov_vizinho(caminho_distancias))

    shas: dict[pathlib.Path, str] = {}
    for caminho_csv, prov in (
        (caminho_benchmark, prov_bench),
        (caminho_metricas, prov_metr),
        (caminho_distancias, prov_dist),
    ):
        esperado = prov.get("csv_sha256")
        calculado = calcular_sha256(caminho_csv)
        if calculado != esperado:
            print(
                f"ERRO DURO: SHA-256 divergente em {caminho_csv.name}!\n"
                f"  Esperado (.prov.json): {esperado}\n"
                f"  Calculado no arquivo:  {calculado}",
                file=sys.stderr,
            )
            return 1
        shas[caminho_csv] = calculado

    try:
        linhas_bench = _ler_csv(caminho_benchmark)
        linhas_metr = _ler_csv(caminho_metricas)
        linhas_dist = _ler_csv(caminho_distancias)

        # -------------------------------------------------------------------
        # 1. Bloco Corredor (Bootstrap por cluster)
        # -------------------------------------------------------------------
        bloco_linhas = selecionar(linhas_bench, "bloco_corredor")
        corredores = agrupar_corredores(bloco_linhas)

        pontual_geh, pontual_rmse = estatisticas(bloco_linhas)
        rec = reconciliar(pontual_geh, pontual_rmse, linhas_metr)

        boot_geh, boot_rmse = bootstrap_cluster(corredores, R_BOOT, SEMENTE)
        ic_geh_inf = percentil(boot_geh, 0.025)
        ic_geh_sup = percentil(boot_geh, 0.975)
        ic_rmse_inf = percentil(boot_rmse, 0.025)
        ic_rmse_sup = percentil(boot_rmse, 0.975)

        n_postos_bloco = len(bloco_linhas)
        n_corredores = len(corredores)

        linhas_saida_boot: list[dict[str, Any]] = [
            {
                "ano_base": ANO_BASE,
                "esquema": "bloco_corredor",
                "recorte": RECORTE,
                "tipo": TIPO,
                "modelo_a": MODELO_A,
                "modelo_b": MODELO_B,
                "metrica": "delta_geh",
                "delta": formatar_decimal(pontual_geh, 4),
                "ic95_inf": formatar_decimal(ic_geh_inf, 4),
                "ic95_sup": formatar_decimal(ic_geh_sup, 4),
                "unidade_reamostragem": "corredor",
                "n_postos": n_postos_bloco,
                "n_unidades": n_corredores,
                "r_boot": R_BOOT,
                "semente": SEMENTE,
                "metodo_ic": "percentil",
                "fonte": "bootstrap_cluster_corredor.py",
            },
            {
                "ano_base": ANO_BASE,
                "esquema": "bloco_corredor",
                "recorte": RECORTE,
                "tipo": TIPO,
                "modelo_a": MODELO_A,
                "modelo_b": MODELO_B,
                "metrica": "delta_rmse",
                "delta": formatar_decimal(pontual_rmse, 2),
                "ic95_inf": formatar_decimal(ic_rmse_inf, 2),
                "ic95_sup": formatar_decimal(ic_rmse_sup, 2),
                "unidade_reamostragem": "corredor",
                "n_postos": n_postos_bloco,
                "n_unidades": n_corredores,
                "r_boot": R_BOOT,
                "semente": SEMENTE,
                "metodo_ic": "percentil",
                "fonte": "bootstrap_cluster_corredor.py",
            },
            {
                "ano_base": ANO_BASE,
                "esquema": "bloco_corredor",
                "recorte": RECORTE,
                "tipo": TIPO,
                "modelo_a": MODELO_A,
                "modelo_b": MODELO_B,
                "metrica": "delta_geh",
                "delta": rec["delta_geh"],
                "ic95_inf": rec["ic_inf_posto"],
                "ic95_sup": rec["ic_sup_posto"],
                "unidade_reamostragem": "posto",
                "n_postos": n_postos_bloco,
                "n_unidades": n_postos_bloco,
                "r_boot": R_BOOT,
                "semente": SEMENTE,
                "metodo_ic": "percentil",
                "fonte": "kriging_benchmark_justo_metricas.csv",
            },
        ]

        # -------------------------------------------------------------------
        # 2. LOOCV (Moran dos ΔGEH)
        # -------------------------------------------------------------------
        loocv_linhas = selecionar(linhas_bench, "loocv")
        loocv_linhas.sort(key=lambda x: str(x.get("id_posto", "")).strip())
        loocv_ids = [str(x["id_posto"]).strip() for x in loocv_linhas]
        n_postos_loocv = len(loocv_ids)

        d_map, n_pares = validar_distancias(loocv_ids, linhas_dist)
        vals_loocv = [
            float(x[f"geh_{MODELO_A}"]) - float(x[f"geh_{MODELO_B}"])
            for x in loocv_linhas
        ]

        linhas_saida_moran: list[dict[str, Any]] = []
        for pesos_nome in ("inv_d_rede", "mesma_br"):
            W = matriz_pesos(
                loocv_ids,
                pesos_nome,
                distancias=d_map,
                br_por_id=loocv_linhas,
            )
            m_res = moran_permutacao(vals_loocv, W, n_perm=N_PERM, semente=SEMENTE)
            linhas_saida_moran.append(
                {
                    "ano_base": ANO_BASE,
                    "esquema": "loocv",
                    "recorte": RECORTE,
                    "tipo": TIPO,
                    "variavel": "delta_geh",
                    "pesos": pesos_nome,
                    "padronizacao": "linha",
                    "n_postos": n_postos_loocv,
                    "n_pares": n_pares,
                    "n_isolados": m_res["n_isolados"],
                    "moran_i": formatar_decimal(m_res["moran_i"], 4),
                    "esperado_i": formatar_decimal(m_res["esperado_i"], 4),
                    "media_perm": formatar_decimal(m_res["media_perm"], 4),
                    "dp_perm": formatar_decimal(m_res["dp_perm"], 4),
                    "z_perm": formatar_decimal(m_res["z_perm"], 4),
                    "p_perm": formatar_decimal(m_res["p_perm"], 3),
                    "n_perm": N_PERM,
                    "semente": SEMENTE,
                }
            )

    except ValueError as e:
        print(f"ERRO DURO: {e}", file=sys.stderr)
        return 1

    sha_boot = gravar_csv(caminho_saida_boot, COLUNAS_BOOT, linhas_saida_boot)
    sha_moran = gravar_csv(caminho_saida_moran, COLUNAS_MORAN, linhas_saida_moran)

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
        "kriging_benchmark_justo_distancias": {
            "caminho": str(caminho_distancias.resolve()),
            "sha256": shas[caminho_distancias],
            "commit": prov_dist.get("commit", ""),
        },
        "kriging_benchmark_justo_distancias_prov": {
            "caminho": str(prov_vizinho(caminho_distancias).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_distancias)),
        },
        "kriging_benchmark_justo_fonte": {
            "caminho": str(FONTE_BENCHMARK.resolve()),
            "sha256": calcular_sha256(FONTE_BENCHMARK),
        },
    }

    constantes_boot = {
        "ano_base": ANO_BASE,
        "esquema": "bloco_corredor",
        "recorte": RECORTE,
        "tipo": TIPO,
        "modelo_a": MODELO_A,
        "modelo_b": MODELO_B,
        "r_boot": R_BOOT,
        "semente": SEMENTE,
        "metodo_ic": "percentil",
    }
    prov_boot = {
        "script": "bin/bootstrap_cluster_corredor.py",
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes_boot,
        "csv_sha256": sha_boot,
        "sha256": sha_boot,
        "linhas": len(linhas_saida_boot),
    }
    with open(prov_saida_boot, "w", encoding="utf-8") as f:
        json.dump(prov_boot, f, indent=2, ensure_ascii=False)
        f.write("\n")

    constantes_moran = {
        "ano_base": ANO_BASE,
        "esquema": "loocv",
        "recorte": RECORTE,
        "tipo": TIPO,
        "modelo_a": MODELO_A,
        "modelo_b": MODELO_B,
        "variavel": "delta_geh",
        "padronizacao": "linha",
        "n_perm": N_PERM,
        "semente": SEMENTE,
    }
    prov_moran = {
        "script": "bin/bootstrap_cluster_corredor.py",
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes_moran,
        "csv_sha256": sha_moran,
        "sha256": sha_moran,
        "linhas": len(linhas_saida_moran),
    }
    with open(prov_saida_moran, "w", encoding="utf-8") as f:
        json.dump(prov_moran, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"OK: {len(linhas_saida_boot)} linhas em {caminho_saida_boot.relative_to(ROOT)}")
    print(f"OK: {len(linhas_saida_moran)} linhas em {caminho_saida_moran.relative_to(ROOT)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados-dir", type=pathlib.Path, default=None)
    parser.add_argument("--benchmark", type=pathlib.Path, default=None)
    parser.add_argument("--metricas", type=pathlib.Path, default=None)
    parser.add_argument("--distancias", type=pathlib.Path, default=None)
    parser.add_argument("--saida-boot", type=pathlib.Path, default=None)
    parser.add_argument("--saida-moran", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    return executar(
        resultados_dir=args.resultados_dir,
        csv_benchmark=args.benchmark,
        csv_metricas=args.metricas,
        csv_distancias=args.distancias,
        csv_saida_boot=args.saida_boot,
        csv_saida_moran=args.saida_moran,
    )


if __name__ == "__main__":
    sys.exit(main())
