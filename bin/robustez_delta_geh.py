#!/usr/bin/env python3
"""Robustez dos contrastes de ΔGEH no recorte principal (2024 e 2025_nt).

Mede a robustez dos contrastes de ΔGEH no recorte principal_ge240 a partir das
predições gravadas em kriging_benchmark_justo.csv, sem refazer modelo e sem
alterar arquivos existentes:
1. Resumo por célula (8 células: ano_base x esquema x comparador) com ΔGEH,
   mediana, extremos de LOO, remoção dos 5 extremos de cada lado, e teste de Wilcoxon
   (exato condicional via programação dinâmica sobre 2*posto e controle assintótico normal);
2. Decomposição LOO (488 linhas);
3. 5 maiores ganhos da rede e 5 maiores ganhos do euclidiano por célula (80 linhas);
4. Conferência dos 8 ΔGEH e do Moran de 2024 (16 linhas);
5. Moran dos ΔGEH pareados no LOOCV de 2025_nt (pesos inv_d_rede e mesma_br, 2 linhas).

Decisões 1 a 9 de PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
import pathlib
import statistics
import sys
from typing import Any, Sequence

# Raiz do repositório
ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.bootstrap_cluster_corredor import (
    validar_distancias,
    matriz_pesos,
    moran_permutacao,
    formatar_decimal,
    COLUNAS_MORAN,
    N_PERM,
    SEMENTE,
    prov_vizinho,
    calcular_sha256,
    obter_git_commit,
)
from bin.baseline_media_global import (
    conferir_sha256_prov,
    _timestamp_reaproveitado,
    caminho_relativo_ao_repo,
)
from bin.pnct_caminhos import (
    n_br_funil,
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

# Caminhos padrão
RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"
CSV_BENCHMARK: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
CSV_METRICAS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.csv"
CSV_DISTANCIAS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_distancias.csv"
CSV_MORAN_2024: pathlib.Path = RESULTADOS_DIR / "moran_delta_geh_loocv_2024.csv"

SCRIPT_RELATIVO: str = "bin/robustez_delta_geh.py"
RECORTE: str = "principal_ge240"
TIPO: str = "continua"
MODELO: str = "rede_exp"
COMPARADORES: tuple[str, ...] = ("euclid_c2", "euclid_exp")
ESQUEMAS: tuple[str, ...] = ("loocv", "bloco_corredor")
ANOS_ESPERADOS: tuple[tuple[str, int], ...] = (
    ("2024", 60),
    ("2025_nt", 62),
)

COLUNAS_RESUMO: tuple[str, ...] = (
    "ano_base",
    "recorte",
    "esquema",
    "tipo",
    "modelo",
    "comparador",
    "n",
    "delta_geh",
    "mediana_delta",
    "loo_min",
    "loo_min_id_pnct",
    "loo_min_br",
    "loo_min_uf",
    "loo_max",
    "loo_max_id_pnct",
    "loo_max_br",
    "loo_max_uf",
    "delta_geh_sem_5_rede",
    "delta_geh_sem_5_euclid",
    "n_rede_melhor",
    "n_euclid_melhor",
    "n_empate",
    "wilcoxon_n",
    "wilcoxon_w_pos",
    "wilcoxon_w_neg",
    "n_empates_abs",
    "wilcoxon_z",
    "wilcoxon_p_exato",
    "wilcoxon_p_normal",
)

COLUNAS_LOO: tuple[str, ...] = (
    "ano_base",
    "recorte",
    "esquema",
    "comparador",
    "n",
    "id_posto",
    "id_pnct",
    "br",
    "uf",
    "delta_geh_posto",
    "delta_geh_sem_posto",
)

COLUNAS_EXTREMOS: tuple[str, ...] = (
    "ano_base",
    "recorte",
    "esquema",
    "comparador",
    "grupo",
    "ordem",
    "id_posto",
    "id_pnct",
    "br",
    "uf",
    "delta_geh_posto",
)

COLUNAS_CONFERENCIA: tuple[str, ...] = (
    "item",
    "ano_base",
    "recorte",
    "esquema",
    "comparador",
    "pesos",
    "metrica",
    "valor_recalculado",
    "valor_publicado",
    "bate",
    "lastro",
)


# ---------------------------------------------------------------------------
# Gravação atômica e proveniência (Decisões 1 e 9)
# ---------------------------------------------------------------------------

def gravar_atomico(caminho_final: pathlib.Path, conteudo: str) -> None:
    """Grava conteúdo em arquivo de forma atômica no mesmo diretório (tmp + os.replace)."""
    caminho_final.parent.mkdir(parents=True, exist_ok=True)
    caminho_tmp = caminho_final.with_name(f"{caminho_final.name}.tmp")
    caminho_tmp.write_text(conteudo, encoding="utf-8")
    os.replace(caminho_tmp, caminho_final)


def salvar_csv_e_prov(
    caminho_csv: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[dict[str, Any]],
    entradas: dict[str, dict[str, Any]],
    constantes: dict[str, Any],
    commit: str,
    script: str = SCRIPT_RELATIVO,
) -> None:
    """Grava CSV e .prov.json vizinho de forma atômica (Decisão 9)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(colunas), lineterminator="\n")
    writer.writeheader()
    for r in linhas:
        writer.writerow({k: r.get(k, "") for k in colunas})
    conteudo_csv = buf.getvalue()

    sha_csv = hashlib.sha256(conteudo_csv.encode("utf-8")).hexdigest()
    caminho_prov = prov_vizinho(caminho_csv)
    gerado_em = _timestamp_reaproveitado(caminho_prov, sha_csv)

    prov_dict = {
        "script": script,
        "gerado_em": gerado_em,
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": {"python": sys.version.split()[0]},
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas),
    }

    gravar_atomico(caminho_csv, conteudo_csv)
    gravar_atomico(caminho_prov, json.dumps(prov_dict, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Seleção e guardas do recorte (Decisão 2)
# ---------------------------------------------------------------------------

def selecionar_recorte(
    linhas: Sequence[dict[str, Any]],
    ano_base: str,
    esquema: str,
    n_esperado: int,
    recorte: str = RECORTE,
    tipo: str = TIPO,
) -> list[dict[str, Any]]:
    """Filtra linhas do benchmark e aplica guardas duras de integridade (Decisão 2).

    Filtro:
    - ano_base == ano_base
    - esquema == esquema
    - recorte == recorte ("principal_ge240")
    - tipo == tipo ("continua")
    (sem filtrar bloco_oficial, incluindo o posto fora_amostra de 2025_nt)

    Guardas duras:
    - len(selecionadas) == n_esperado (60 ou 62);
    - id_posto único e não vazio;
    - motivo_* vazio para rede_exp, euclid_c2 e euclid_exp;
    - geh_* presentes, finitos e numéricos para rede_exp, euclid_c2 e euclid_exp;
    - id_pnct, br, uf não vazios;
    - se esquema == "bloco_corredor": dobra == br e exatamente 10 corredores distintos.

    Retorna linhas ordenadas por sorted(id_posto).
    """
    selecionadas = [
        r for r in linhas
        if str(r.get("ano_base", "")).strip() == ano_base
        and str(r.get("esquema", "")).strip() == esquema
        and str(r.get("recorte", "")).strip() == recorte
        and str(r.get("tipo", "")).strip() == tipo
    ]

    if len(selecionadas) != n_esperado:
        raise ValueError(
            f"Esperadas exatamente {n_esperado} linhas para ano_base={ano_base}, "
            f"esquema={esquema}, recorte={recorte}, tipo={tipo}; encontradas {len(selecionadas)}"
        )

    postos_vistos: set[str] = set()
    for r in selecionadas:
        posto = str(r.get("id_posto", "")).strip()
        if not posto:
            raise ValueError(f"Linha no esquema {esquema} com id_posto vazio")
        if posto in postos_vistos:
            raise ValueError(f"id_posto duplicado no esquema {esquema}: {posto}")
        postos_vistos.add(posto)

        for mod in ("rede_exp", "euclid_c2", "euclid_exp"):
            col_motivo = f"motivo_{mod}"
            motivo = str(r.get(col_motivo, "")).strip()
            if motivo:
                raise ValueError(
                    f"Posto {posto} com {col_motivo} preenchido: '{motivo}'"
                )

            col_geh = f"geh_{mod}"
            val_raw = r.get(col_geh)
            if val_raw is None or str(val_raw).strip() == "":
                raise ValueError(f"Posto {posto} com {col_geh} vazio ou ausente")
            try:
                v = float(val_raw)
            except (ValueError, TypeError):
                raise ValueError(f"Posto {posto} com {col_geh} não numérico: '{val_raw}'")
            if not math.isfinite(v):
                raise ValueError(f"Posto {posto} com {col_geh} não finito: {v}")

        for col in ("id_pnct", "br", "uf"):
            val_str = str(r.get(col, "")).strip()
            if not val_str:
                raise ValueError(f"Posto {posto} com {col} vazio")

    if esquema == "bloco_corredor":
        corredores_vistos: set[str] = set()
        for r in selecionadas:
            dobra = str(r.get("dobra", "")).strip()
            br = str(r.get("br", "")).strip()
            if dobra != br:
                raise ValueError(
                    f"Posto {r.get('id_posto')} no bloco_corredor com dobra != br: dobra={dobra}, br={br}"
                )
            corredores_vistos.add(br)
        n_corr_exp = n_br_funil(ano_base, recorte)
        if len(corredores_vistos) != n_corr_exp:
            raise ValueError(
                f"Esperados exatamente {n_corr_exp} corredores no bloco_corredor, encontrados {len(corredores_vistos)}"
            )

    selecionadas.sort(key=lambda x: str(x.get("id_posto", "")).strip())
    return selecionadas


# ---------------------------------------------------------------------------
# Teste de Wilcoxon dos postos com sinal (Decisão 6)
# ---------------------------------------------------------------------------

def wilcoxon_postos_sinal(d: Sequence[float]) -> dict[str, Any]:
    """Calcula o teste dos postos com sinal de Wilcoxon bilateral (Decisão 6).

    - Arredonda d a 4 casas decimais antes de ranquear para eliminar ruído flutuante.
    - Descarte de d == 0 (zero_method 'wilcox').
    - Postos médios para empates em |d|.
    - w_pos: soma dos postos com d > 0 (euclidiano melhor).
    - w_neg: soma dos postos com d < 0 (rede melhor).
    - wilcoxon_p_exato: distribuição exata condicional por programação dinâmica
      sobre 2 * posto (inteiro Python). p = min(1.0, 2 * cauda_menor / 2^n).
    - wilcoxon_p_normal: z = (w_pos - n(n+1)/4) / sqrt(n(n+1)(2n+1)/24 - sum(t^3-t)/48),
      sem correção de continuidade; p = erfc(|z| / sqrt(2)).
    """
    d_round = [round(float(x), 4) for x in d]
    n_pos = sum(1 for x in d_round if x > 0)
    n_neg = sum(1 for x in d_round if x < 0)
    n_zero = sum(1 for x in d_round if x == 0.0)

    d_nonzero = [x for x in d_round if x != 0.0]
    n = len(d_nonzero)
    if n == 0:
        raise ValueError("d não pode ser vazio ou conter apenas zeros")

    indexed = sorted(enumerate(d_nonzero), key=lambda x: abs(x[1]))
    ranks = [0.0] * n
    i = 0
    t_groups: list[int] = []
    while i < n:
        j = i
        val_i = abs(indexed[i][1])
        while j < n and abs(indexed[j][1]) == val_i:
            j += 1
        tie_count = j - i
        t_groups.append(tie_count)
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j

    w_pos = sum(r for r, val in zip(ranks, d_nonzero) if val > 0)
    w_neg = sum(r for r, val in zip(ranks, d_nonzero) if val < 0)

    # Programação dinâmica sobre 2 * posto
    int_ranks = [int(round(2 * r)) for r in ranks]
    w_min_int = min(int(round(2 * w_pos)), int(round(2 * w_neg)))

    dp = [0] * (w_min_int + 1)
    dp[0] = 1
    for ir in int_ranks:
        for s in range(w_min_int, ir - 1, -1):
            dp[s] += dp[s - ir]

    count_tail = sum(dp)
    p_exato = min(1.0, (2.0 * count_tail) / (2 ** n))

    # Aproximação normal (controle)
    e_w = n * (n + 1) / 4.0
    tie_term = sum(t**3 - t for t in t_groups)
    var_w = (n * (n + 1) * (2 * n + 1) / 24.0) - (tie_term / 48.0)
    se = math.sqrt(var_w) if var_w > 0 else 0.0
    z = (w_pos - e_w) / se if se > 0 else 0.0
    p_normal = math.erfc(abs(z) / math.sqrt(2.0))

    n_empates_abs = sum(1 for t in t_groups if t > 1)

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_zero": n_zero,
        "w_pos": w_pos,
        "w_neg": w_neg,
        "n_empates_abs": n_empates_abs,
        "z": z,
        "p_exato": p_exato,
        "p_normal": p_normal,
    }


# ---------------------------------------------------------------------------
# Moran dos ΔGEH pareados no LOOCV (Decisão 7)
# ---------------------------------------------------------------------------

def calcular_moran_loocv(
    linhas_loocv: Sequence[dict[str, Any]],
    linhas_dist: Sequence[dict[str, Any]],
    ano_base: str,
    n_esperado: int,
    n_perm: int = N_PERM,
    semente: int = SEMENTE,
) -> list[dict[str, str]]:
    """Calcula Moran dos ΔGEH pareados no LOOCV para um dado ano (Decisão 7)."""
    postos = sorted(linhas_loocv, key=lambda x: str(x.get("id_posto", "")).strip())
    ids = [str(x["id_posto"]).strip() for x in postos]
    if len(ids) != n_esperado:
        raise ValueError(
            f"Esperados {n_esperado} postos no LOOCV de {ano_base}, encontrados {len(ids)}"
        )

    d_map, n_pares = validar_distancias(ids, linhas_dist)
    vals = [float(x[f"geh_{MODELO}"]) - float(x["geh_euclid_c2"]) for x in postos]

    linhas_moran: list[dict[str, str]] = []
    for pesos_nome in ("inv_d_rede", "mesma_br"):
        W = matriz_pesos(ids, pesos_nome, distancias=d_map, br_por_id=postos)
        m_res = moran_permutacao(vals, W, n_perm=n_perm, semente=semente)
        linhas_moran.append(
            {
                "ano_base": ano_base,
                "esquema": "loocv",
                "recorte": RECORTE,
                "tipo": TIPO,
                "variavel": "delta_geh",
                "pesos": pesos_nome,
                "padronizacao": "linha",
                "n_postos": str(len(ids)),
                "n_pares": str(n_pares),
                "n_isolados": str(m_res["n_isolados"]),
                "moran_i": formatar_decimal(m_res["moran_i"], 4),
                "esperado_i": formatar_decimal(m_res["esperado_i"], 4),
                "media_perm": formatar_decimal(m_res["media_perm"], 4),
                "dp_perm": formatar_decimal(m_res["dp_perm"], 4),
                "z_perm": formatar_decimal(m_res["z_perm"], 4),
                "p_perm": formatar_decimal(m_res["p_perm"], 3),
                "n_perm": str(n_perm),
                "semente": str(semente),
            }
        )
    return linhas_moran


# ---------------------------------------------------------------------------
# Execução e orquestração principal (Decisões 1 a 9)
# ---------------------------------------------------------------------------

def executar(
    caminho_benchmark: pathlib.Path | None = None,
    caminho_metricas: pathlib.Path | None = None,
    caminho_distancias: pathlib.Path | None = None,
    caminho_moran_2024: pathlib.Path | None = None,
    saida_dir: pathlib.Path | None = None,
) -> int:
    """Executa o cálculo de robustez de ΔGEH e gera os 5 CSVs e 5 .prov.json."""
    res_dir = pnct_resultados_dir()
    if caminho_benchmark is None:
        caminho_benchmark = res_dir / "kriging_benchmark_justo.csv"
    if caminho_metricas is None:
        caminho_metricas = res_dir / "kriging_benchmark_justo_metricas.csv"
    if caminho_distancias is None:
        caminho_distancias = res_dir / "kriging_benchmark_justo_distancias.csv"
    if caminho_moran_2024 is None:
        caminho_moran_2024 = res_dir / "moran_delta_geh_loocv_2024.csv"
    if saida_dir is None:
        saida_dir = res_dir

    n_2024 = n_postos_funil("2024", "ramo_principal_ge240")
    n_2025 = n_postos_funil("2025_nt", "ramo_principal_ge240")
    anos_esperados = (
        ("2024", n_2024),
        ("2025_nt", n_2025),
    )

    # 1. Conferência de integridade dos arquivos de entrada (Decisão 1)
    sha_bench = conferir_sha256_prov(caminho_benchmark)
    sha_met = conferir_sha256_prov(caminho_metricas)
    sha_dist = conferir_sha256_prov(caminho_distancias)
    sha_moran_2024 = conferir_sha256_prov(caminho_moran_2024)

    commit = obter_git_commit(ROOT)

    entradas = {
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": sha_bench,
        },
        "kriging_benchmark_justo_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_metricas),
            "sha256": sha_met,
        },
        "kriging_benchmark_justo_distancias": {
            "caminho": caminho_relativo_ao_repo(caminho_distancias),
            "sha256": sha_dist,
        },
        "moran_delta_geh_loocv_2024": {
            "caminho": caminho_relativo_ao_repo(caminho_moran_2024),
            "sha256": sha_moran_2024,
        },
    }

    constantes = {
        "ordem_ids": "sorted(id_posto)",
        "n_perm": N_PERM,
        "semente": SEMENTE,
        "metodo_wilcoxon": (
            "wilcoxon_postos_sinal (exato condicional via programacao dinamica sobre "
            "2*posto; controle normal assintotico sem correcao de continuidade)"
        ),
        "nota_semente": (
            "A semente so atua no Moran; LOO, remocao de extremos e Wilcoxon "
            "sao deterministicos."
        ),
    }

    # Leitura das entradas
    with open(caminho_benchmark, "r", encoding="utf-8") as f:
        linhas_bench = list(csv.DictReader(f))

    with open(caminho_distancias, "r", encoding="utf-8") as f:
        linhas_dist = list(csv.DictReader(f))

    # Leitura de métricas com número de linha física para lastro
    with open(caminho_metricas, "r", encoding="utf-8") as f:
        linhas_met_texto = f.readlines()
    reader_met = list(csv.DictReader(linhas_met_texto))
    mapa_metricas_pub: dict[tuple[str, str, str, str, str, str, str], tuple[str, str]] = {}
    for idx_fisica, row_m in enumerate(reader_met, start=2):
        chave = (
            str(row_m.get("ano_base", "")).strip(),
            str(row_m.get("recorte", "")).strip(),
            str(row_m.get("esquema", "")).strip(),
            str(row_m.get("tipo", "")).strip(),
            str(row_m.get("bloco_oficial", "")).strip(),
            str(row_m.get("modelo", "")).strip(),
            str(row_m.get("comparador", "")).strip(),
        )
        lastro = f"{caminho_relativo_ao_repo(caminho_metricas)}:{idx_fisica}"
        mapa_metricas_pub[chave] = (str(row_m.get("delta_geh", "")).strip(), lastro)

    # Leitura de Moran 2024 com número de linha física para lastro
    with open(caminho_moran_2024, "r", encoding="utf-8") as f:
        linhas_moran_texto = f.readlines()
    reader_moran_2024 = list(csv.DictReader(linhas_moran_texto))
    mapa_moran_2024_pub: dict[str, tuple[dict[str, str], str]] = {}
    for idx_fisica, row_moran in enumerate(reader_moran_2024, start=2):
        pesos_k = str(row_moran.get("pesos", "")).strip()
        lastro = f"{caminho_relativo_ao_repo(caminho_moran_2024)}:{idx_fisica}"
        mapa_moran_2024_pub[pesos_k] = (row_moran, lastro)

    # Estruturas para geração dos CSVs
    linhas_resumo: list[dict[str, str]] = []
    linhas_loo: list[dict[str, str]] = []
    linhas_extremos: list[dict[str, str]] = []
    postos_loocv_por_ano: dict[str, list[dict[str, Any]]] = {}

    # Processamento das 8 células na ordem fixada
    for ano_base, n_esp in anos_esperados:
        for esquema in ESQUEMAS:
            postos = selecionar_recorte(linhas_bench, ano_base, esquema, n_esp)
            if esquema == "loocv":
                postos_loocv_por_ano[ano_base] = postos

            for comp in COMPARADORES:
                n = len(postos)
                diffs: list[float] = [
                    float(p[f"geh_{MODELO}"]) - float(p[f"geh_{comp}"])
                    for p in postos
                ]

                soma_diffs = sum(diffs)
                d_medio = soma_diffs / n
                mediana_d = statistics.median(diffs)

                # LOO
                loos: list[float] = [
                    (soma_diffs - di) / (n - 1)
                    for di in diffs
                ]

                # Registros de LOO
                for p, di, l_val in zip(postos, diffs, loos):
                    linhas_loo.append(
                        {
                            "ano_base": ano_base,
                            "recorte": RECORTE,
                            "esquema": esquema,
                            "comparador": comp,
                            "n": str(n),
                            "id_posto": str(p["id_posto"]).strip(),
                            "id_pnct": str(p["id_pnct"]).strip(),
                            "br": str(p["br"]).strip(),
                            "uf": str(p["uf"]).strip(),
                            "delta_geh_posto": formatar_decimal(di, 4),
                            "delta_geh_sem_posto": formatar_decimal(l_val, 4),
                        }
                    )

                # Identificação de loo_min e loo_max
                # loo_min_* identifica o posto retirado cuja remoção produziu o menor LOO
                idx_loo_min = min(range(n), key=lambda i: (loos[i], str(postos[i]["id_posto"]).strip()))
                idx_loo_max = max(range(n), key=lambda i: (loos[i], str(postos[i]["id_posto"]).strip()))

                p_loo_min = postos[idx_loo_min]
                p_loo_max = postos[idx_loo_max]

                # Extremos: 5 maiores ganhos da rede e 5 maiores ganhos do euclidiano
                indexed_d = list(enumerate(diffs))
                # maior_ganho_rede: mais negativos primeiro
                top5_rede = sorted(indexed_d, key=lambda x: (x[1], str(postos[x[0]]["id_posto"]).strip()))[:5]
                # maior_ganho_euclid: mais positivos primeiro
                top5_euclid = sorted(indexed_d, key=lambda x: (-x[1], str(postos[x[0]]["id_posto"]).strip()))[:5]

                # Guarda dura de extremos (Decisão 4)
                for ord_idx, (orig_i, di) in enumerate(top5_rede, start=1):
                    p = postos[orig_i]
                    if di >= 0:
                        raise RuntimeError(
                            f"Guarda dura Decisão 4 violada: posto {p['id_posto']} em maior_ganho_rede "
                            f"tem d_i >= 0 ({di})"
                        )
                    linhas_extremos.append(
                        {
                            "ano_base": ano_base,
                            "recorte": RECORTE,
                            "esquema": esquema,
                            "comparador": comp,
                            "grupo": "maior_ganho_rede",
                            "ordem": str(ord_idx),
                            "id_posto": str(p["id_posto"]).strip(),
                            "id_pnct": str(p["id_pnct"]).strip(),
                            "br": str(p["br"]).strip(),
                            "uf": str(p["uf"]).strip(),
                            "delta_geh_posto": formatar_decimal(di, 4),
                        }
                    )

                for ord_idx, (orig_i, di) in enumerate(top5_euclid, start=1):
                    p = postos[orig_i]
                    if di <= 0:
                        raise RuntimeError(
                            f"Guarda dura Decisão 4 violada: posto {p['id_posto']} em maior_ganho_euclid "
                            f"tem d_i <= 0 ({di})"
                        )
                    linhas_extremos.append(
                        {
                            "ano_base": ano_base,
                            "recorte": RECORTE,
                            "esquema": esquema,
                            "comparador": comp,
                            "grupo": "maior_ganho_euclid",
                            "ordem": str(ord_idx),
                            "id_posto": str(p["id_posto"]).strip(),
                            "id_pnct": str(p["id_pnct"]).strip(),
                            "br": str(p["br"]).strip(),
                            "uf": str(p["uf"]).strip(),
                            "delta_geh_posto": formatar_decimal(di, 4),
                        }
                    )

                # Médias sem os 5 extremos
                set_rede5 = set(x[0] for x in top5_rede)
                set_euclid5 = set(x[0] for x in top5_euclid)
                sem_5_rede = sum(diffs[i] for i in range(n) if i not in set_rede5) / (n - 5)
                sem_5_euclid = sum(diffs[i] for i in range(n) if i not in set_euclid5) / (n - 5)

                # Wilcoxon
                w_res = wilcoxon_postos_sinal(diffs)

                # Contagens e partição
                n_rede_melhor = w_res["n_neg"]
                n_euclid_melhor = w_res["n_pos"]
                n_empate = w_res["n_zero"]
                if n_rede_melhor + n_euclid_melhor + n_empate != n:
                    raise RuntimeError(
                        f"Guarda de partição violada: {n_rede_melhor} + {n_euclid_melhor} + {n_empate} != {n}"
                    )

                linhas_resumo.append(
                    {
                        "ano_base": ano_base,
                        "recorte": RECORTE,
                        "esquema": esquema,
                        "tipo": TIPO,
                        "modelo": MODELO,
                        "comparador": comp,
                        "n": str(n),
                        "delta_geh": formatar_decimal(d_medio, 4),
                        "mediana_delta": formatar_decimal(mediana_d, 4),
                        "loo_min": formatar_decimal(loos[idx_loo_min], 4),
                        "loo_min_id_pnct": str(p_loo_min["id_pnct"]).strip(),
                        "loo_min_br": str(p_loo_min["br"]).strip(),
                        "loo_min_uf": str(p_loo_min["uf"]).strip(),
                        "loo_max": formatar_decimal(loos[idx_loo_max], 4),
                        "loo_max_id_pnct": str(p_loo_max["id_pnct"]).strip(),
                        "loo_max_br": str(p_loo_max["br"]).strip(),
                        "loo_max_uf": str(p_loo_max["uf"]).strip(),
                        "delta_geh_sem_5_rede": formatar_decimal(sem_5_rede, 4),
                        "delta_geh_sem_5_euclid": formatar_decimal(sem_5_euclid, 4),
                        "n_rede_melhor": str(n_rede_melhor),
                        "n_euclid_melhor": str(n_euclid_melhor),
                        "n_empate": str(n_empate),
                        "wilcoxon_n": str(w_res["n"]),
                        "wilcoxon_w_pos": formatar_decimal(w_res["w_pos"], 1),
                        "wilcoxon_w_neg": formatar_decimal(w_res["w_neg"], 1),
                        "n_empates_abs": str(w_res["n_empates_abs"]),
                        "wilcoxon_z": formatar_decimal(w_res["z"], 4),
                        "wilcoxon_p_exato": formatar_decimal(w_res["p_exato"], 4),
                        "wilcoxon_p_normal": formatar_decimal(w_res["p_normal"], 4),
                    }
                )

    # 2. Moran de 2025_nt (Decisão 7)
    linhas_moran_2025_nt = calcular_moran_loocv(
        postos_loocv_por_ano["2025_nt"],
        linhas_dist,
        ano_base="2025_nt",
        n_esperado=n_2025,
        n_perm=N_PERM,
        semente=SEMENTE,
    )

    # 3. Conferência (Decisão 8)
    linhas_conferencia: list[dict[str, str]] = []

    # 3.1 Conferência dos 8 ΔGEH
    for r_res in linhas_resumo:
        chave_met = (
            r_res["ano_base"],
            r_res["recorte"],
            r_res["esquema"],
            r_res["tipo"],
            "todos",
            r_res["modelo"],
            r_res["comparador"],
        )
        if chave_met not in mapa_metricas_pub:
            raise RuntimeError(f"Chave não encontrada em métricas publicadas: {chave_met}")
        val_pub, lastro_met = mapa_metricas_pub[chave_met]
        val_rec = r_res["delta_geh"]
        bate = "sim" if val_rec == val_pub else "nao"
        linhas_conferencia.append(
            {
                "item": "delta_geh",
                "ano_base": r_res["ano_base"],
                "recorte": r_res["recorte"],
                "esquema": r_res["esquema"],
                "comparador": r_res["comparador"],
                "pesos": "",
                "metrica": "delta_geh",
                "valor_recalculado": val_rec,
                "valor_publicado": val_pub,
                "bate": bate,
                "lastro": lastro_met,
            }
        )

    # 3.2 Conferência do Moran de 2024
    moran_2024_recalc = calcular_moran_loocv(
        postos_loocv_por_ano["2024"],
        linhas_dist,
        ano_base="2024",
        n_esperado=n_2024,
        n_perm=N_PERM,
        semente=SEMENTE,
    )
    mapa_moran_2024_rec = {r["pesos"]: r for r in moran_2024_recalc}

    for pesos_k in ("inv_d_rede", "mesma_br"):
        if pesos_k not in mapa_moran_2024_pub:
            raise RuntimeError(f"Pesos {pesos_k} não encontrados em moran_delta_geh_loocv_2024.csv")
        pub_dict, lastro_moran = mapa_moran_2024_pub[pesos_k]
        rec_dict = mapa_moran_2024_rec[pesos_k]

        for met in ("moran_i", "esperado_i", "z_perm", "p_perm"):
            val_rec = rec_dict[met]
            val_pub = str(pub_dict.get(met, "")).strip()
            bate = "sim" if val_rec == val_pub else "nao"
            linhas_conferencia.append(
                {
                    "item": "moran_2024",
                    "ano_base": "2024",
                    "recorte": RECORTE,
                    "esquema": "loocv",
                    "comparador": "euclid_c2",
                    "pesos": pesos_k,
                    "metrica": met,
                    "valor_recalculado": val_rec,
                    "valor_publicado": val_pub,
                    "bate": bate,
                    "lastro": lastro_moran,
                }
            )

    # Guarda dura da conferência: qualquer "nao" aborta antes de gravar (Decisão 8)
    divergencias = [r for r in linhas_conferencia if r["bate"] != "sim"]
    if divergencias:
        raise RuntimeError(
            f"Guarda dura Decisão 8 violada: {len(divergencias)} itens da conferência divergiram: {divergencias}"
        )

    n_loo_esperado = (n_2024 + n_2025) * 4
    if len(linhas_resumo) != 8:
        raise RuntimeError(f"Resumo deve conter exatamente 8 linhas, obteve {len(linhas_resumo)}")
    if len(linhas_loo) != n_loo_esperado:
        raise RuntimeError(f"LOO deve conter exatamente {n_loo_esperado} linhas, obteve {len(linhas_loo)}")
    if len(linhas_extremos) != 80:
        raise RuntimeError(f"Extremos deve conter exatamente 80 linhas, obteve {len(linhas_extremos)}")
    if len(linhas_conferencia) != 16:
        raise RuntimeError(f"Conferência deve conter exatamente 16 linhas, obteve {len(linhas_conferencia)}")
    if len(linhas_moran_2025_nt) != 2:
        raise RuntimeError(f"Moran 2025_nt deve conter exatamente 2 linhas, obteve {len(linhas_moran_2025_nt)}")

    # 4. Gravação atômica dos 5 CSVs e seus .prov.json vizinhos
    saida_dir.mkdir(parents=True, exist_ok=True)

    salvar_csv_e_prov(
        saida_dir / "robustez_delta_geh_resumo.csv",
        COLUNAS_RESUMO,
        linhas_resumo,
        entradas,
        constantes,
        commit,
    )
    salvar_csv_e_prov(
        saida_dir / "robustez_delta_geh_loo.csv",
        COLUNAS_LOO,
        linhas_loo,
        entradas,
        constantes,
        commit,
    )
    salvar_csv_e_prov(
        saida_dir / "robustez_delta_geh_extremos.csv",
        COLUNAS_EXTREMOS,
        linhas_extremos,
        entradas,
        constantes,
        commit,
    )
    salvar_csv_e_prov(
        saida_dir / "robustez_delta_geh_conferencia.csv",
        COLUNAS_CONFERENCIA,
        linhas_conferencia,
        entradas,
        constantes,
        commit,
    )
    salvar_csv_e_prov(
        saida_dir / "moran_delta_geh_loocv_2025_nt.csv",
        COLUNAS_MORAN,
        linhas_moran_2025_nt,
        entradas,
        constantes,
        commit,
    )

    print("Robustez de ΔGEH concluída com sucesso:")
    print(f"- {saida_dir / 'robustez_delta_geh_resumo.csv'} ({len(linhas_resumo)} linhas)")
    print(f"- {saida_dir / 'robustez_delta_geh_loo.csv'} ({len(linhas_loo)} linhas)")
    print(f"- {saida_dir / 'robustez_delta_geh_extremos.csv'} ({len(linhas_extremos)} linhas)")
    print(f"- {saida_dir / 'robustez_delta_geh_conferencia.csv'} ({len(linhas_conferencia)} linhas)")
    print(f"- {saida_dir / 'moran_delta_geh_loocv_2025_nt.csv'} ({len(linhas_moran_2025_nt)} linhas)")

    return 0


# ---------------------------------------------------------------------------
# CLI (Decisão 1)
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Configura e processa argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Robustez dos contrastes de ΔGEH no recorte principal (2024 e 2025_nt)."
    )
    parser.add_argument(
        "--saida-dir",
        type=pathlib.Path,
        default=None,
        help="Diretório de saída dos CSVs e .prov.json (padrão: bases/pnct-vmda/resultados/)",
    )
    parser.add_argument(
        "--benchmark",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo.csv",
    )
    parser.add_argument(
        "--metricas",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo_metricas.csv",
    )
    parser.add_argument(
        "--distancias",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo_distancias.csv",
    )
    parser.add_argument(
        "--moran-2024",
        type=pathlib.Path,
        default=None,
        help="Caminho de moran_delta_geh_loocv_2024.csv",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada de linha de comando."""
    args = parse_args(argv)
    return executar(
        caminho_benchmark=args.benchmark,
        caminho_metricas=args.metricas,
        caminho_distancias=args.distancias,
        caminho_moran_2024=args.moran_2024,
        saida_dir=args.saida_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
