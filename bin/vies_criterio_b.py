#!/usr/bin/env python3
"""Diagnóstico de viés (ME) para o critério b) do protocolo (R1-04, parecer 08).

Calcula a tabela única de ME e diagnósticos de viés para rede_exp, euclid_c2 e
media_global (baseline) em quatro amostras:
- Bloco Corredor 2024 (n=60, 10 corredores);
- LOOCV 2024 (n=60, 10 corredores);
- LOOCV 2025 (n=32, 9 corredores);
- Bloco Corredor 2025 (n=16, 6 corredores).

Decisões 1 a 9 de PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import pathlib
import random
import statistics
import subprocess
import sys
from typing import Any, Sequence

# Raiz do repositório
ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Caminhos padrão
RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"
CSV_BENCHMARK_2024: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
CSV_METRICAS_2024: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.csv"
CSV_BENCHMARK_2025: pathlib.Path = RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"
CSV_METRICAS_2025: pathlib.Path = RESULTADOS_DIR / "network_kriging_benchmark_2025_metricas.csv"
CSV_BASELINE: pathlib.Path = RESULTADOS_DIR / "baseline_media_global.csv"

SAIDA_RESUMO_CSV: pathlib.Path = RESULTADOS_DIR / "vies_criterio_b_resumo.csv"
SAIDA_RESUMO_PROV: pathlib.Path = RESULTADOS_DIR / "vies_criterio_b_resumo.prov.json"
SAIDA_LOCO_CSV: pathlib.Path = RESULTADOS_DIR / "vies_criterio_b_loco.csv"
SAIDA_LOCO_PROV: pathlib.Path = RESULTADOS_DIR / "vies_criterio_b_loco.prov.json"
SCRIPT: str = "bin/vies_criterio_b.py"

# Importações de funções já medidas e consolidadas (Decisão 1 e 5)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    conjunto_pareado,
    ler_postos,
    obter_git_commit,
    predizer_baseline,
)
from bin.pnct_caminhos import (
    linhagem as pnct_linhagem,
    n_br_funil,
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)
from bin.bootstrap_cluster_corredor import (
    R_BOOT,
    SEMENTE,
    agrupar_corredores,
    formatar_decimal,
    percentil,
)
from bin.kriging_benchmark_limpo_2025 import dobras

# Guardas duras de importação de constantes (Decisão 5)
if R_BOOT != 2000:
    raise ValueError(f"R_BOOT esperado 2000, obtido {R_BOOT}")
if SEMENTE != 20261021:
    raise ValueError(f"SEMENTE esperada 20261021, obtida {SEMENTE}")

COLUNAS_RESUMO: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "n",
    "n_corredores",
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

COLUNAS_LOCO: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "br_removido",
    "n_removidos",
    "n_restante",
    "me_completo",
    "me_sem",
    "me_relativo_sem",
    "mesmo_sinal",
]


# ---------------------------------------------------------------------------
# Funções puras (Decisões 2, 3, 4, 5, 6, 7, 9)
# ---------------------------------------------------------------------------

def metricas_vies(
    preds_ou_erros: Sequence[float],
    medidos: Sequence[float] | float | None = None,
    *,
    erros: Sequence[float] | None = None,
    media_medido: float | None = None,
) -> dict[str, float]:
    """Calcula métricas de viés sobre predições ou resíduos (Decisão 3).

    Com e_i = pred_i - medido_i:
    - me = mean(e)
    - media_vmda_medido = mean(medido)
    - me_relativo = me / media_vmda_medido (fração)
    - mse = mean(e²)
    - u_m = me² / mse (proporção de viés de Theil em [0, 1])
    - erro_mediano = median(e)
    """
    if erros is not None:
        errs = [float(e) for e in erros]
        if medidos is not None:
            if isinstance(medidos, (int, float)):
                m_med = float(medidos)
            else:
                m_med = statistics.mean(float(m) for m in medidos)
        elif media_medido is not None:
            m_med = float(media_medido)
        else:
            m_med = 1.0
    elif medidos is None:
        errs = [float(e) for e in preds_ou_erros]
        m_med = float(media_medido) if media_medido is not None else 1.0
    elif isinstance(medidos, (int, float)):
        errs = [float(e) for e in preds_ou_erros]
        m_med = float(medidos)
    else:
        errs = [float(p) - float(m) for p, m in zip(preds_ou_erros, medidos)]
        m_med = statistics.mean(float(m) for m in medidos)

    n = len(errs)
    if n == 0:
        raise ValueError("Conjunto vazio para cálculo de métricas de viés")

    me = sum(errs) / n
    mse = sum(e * e for e in errs) / n
    u_m = (me * me) / mse if mse > 0 else 0.0
    u_m = min(1.0, max(0.0, u_m))
    erro_med = statistics.median(errs)
    me_rel = me / m_med if m_med != 0 else 0.0

    return {
        "me": me,
        "media_vmda_medido": m_med,
        "me_relativo": me_rel,
        "mse": mse,
        "u_m": u_m,
        "erro_mediano": erro_med,
        "mediana": erro_med,
    }


def provar_fora_da_amostra(
    pontos_ou_dobras: Sequence[Any],
    esquema: str = "bloco_corredor",
    ano_base: str | None = None,
    metricas_pub: Sequence[dict[str, Any]] | None = None,
) -> None:
    """Prova mecanicamente que o esquema bloco_corredor é out-of-sample (Decisão 2).

    Guardas duras:
    (a) Para cada dobra, nenhuma BR dos postos de teste aparece no treino;
    (b) O nome da dobra é igual à coluna 'dobra' de cada posto de teste;
    Para 2024:
    (c) Todos os postos pareados têm bloco_oficial == 'referencial_ajuste' (se coluna existir);
    (d) Em kriging_benchmark_justo_metricas.csv, as linhas 'todos' e 'referencial_ajuste'
        de rede_exp e euclid_c2 (bloco_corredor e loocv, comparador='') têm n/rmse/mae/me idênticos.
    """
    if not pontos_ou_dobras:
        raise ValueError("Conjunto vazio para prova de fora da amostra")

    primeiro = pontos_ou_dobras[0]
    if hasattr(primeiro, "treino") and hasattr(primeiro, "teste"):
        lista_dobras = list(pontos_ou_dobras)
        pontos = [p for d in lista_dobras for p in d.teste]
    else:
        pontos = list(pontos_ou_dobras)
        lista_dobras = dobras(pontos, esquema)

    # (a) Nenhuma BR dos postos de teste aparece no treino
    for d in lista_dobras:
        brs_teste = {
            str(p.get("br") if isinstance(p, dict) else getattr(p, "br", "")).strip()
            for p in d.teste
        }
        brs_treino = {
            str(p.get("br") if isinstance(p, dict) else getattr(p, "br", "")).strip()
            for p in d.treino
        }
        inter = brs_teste.intersection(brs_treino)
        if inter:
            raise ValueError(
                f"Guarda Decisão 2(a) violada: dobra '{d.nome}' contém BRs de teste no treino: {inter}"
            )
        # (b) O nome da dobra é igual à coluna dobra dos postos de teste
        for p in d.teste:
            d_col = p.get("dobra") if isinstance(p, dict) else getattr(p, "dobra", None)
            if d_col is not None and str(d_col).strip() != "" and str(d_col) != str(d.nome):
                raise ValueError(
                    f"Guarda Decisão 2(b) violada: posto com dobra '{d_col}' != dobra '{d.nome}'"
                )

    if str(ano_base) == "2024" and pnct_linhagem() == "legado":
        # (c) Todos os postos pareados estão em bloco_oficial=referencial_ajuste
        for p in pontos:
            if isinstance(p, dict) and "bloco_oficial" in p:
                if p["bloco_oficial"] != "referencial_ajuste":
                    raise ValueError(
                        f"Guarda Decisão 2(c) violada: posto com bloco_oficial='{p['bloco_oficial']}' != 'referencial_ajuste'"
                    )

        # (d) Em kriging_benchmark_justo_metricas.csv, as linhas 'todos' e 'referencial_ajuste' têm n/rmse/mae/me idênticos
        if metricas_pub is not None:
            for esq in ("loocv", "bloco_corredor"):
                for mod in ("rede_exp", "euclid_c2"):
                    r_todos = next(
                        (
                            r for r in metricas_pub
                            if r.get("ano_base") == "2024"
                            and r.get("recorte") == "principal_ge240"
                            and r.get("tipo") == "continua"
                            and r.get("bloco_oficial") == "todos"
                            and r.get("esquema") == esq
                            and r.get("modelo") == mod
                            and r.get("comparador") == ""
                        ),
                        None,
                    )
                    r_ref = next(
                        (
                            r for r in metricas_pub
                            if r.get("ano_base") == "2024"
                            and r.get("recorte") == "principal_ge240"
                            and r.get("tipo") == "continua"
                            and r.get("bloco_oficial") == "referencial_ajuste"
                            and r.get("esquema") == esq
                            and r.get("modelo") == mod
                            and r.get("comparador") == ""
                        ),
                        None,
                    )
                    if r_todos is None or r_ref is None:
                        raise ValueError(
                            f"Linhas todos/referencial_ajuste não encontradas para {esq} {mod}"
                        )
                    for campo in ("n", "rmse", "mae", "me"):
                        if r_todos[campo] != r_ref[campo]:
                            raise ValueError(
                                f"Guarda Decisão 2(d) violada para {esq} {mod} campo {campo}: "
                                f"'{r_todos[campo]}' != '{r_ref[campo]}'"
                            )


def reconciliar_me(
    me_calculado: float | Sequence[dict[str, Any]],
    me_esperado: float | Sequence[dict[str, Any]] | None = None,
    tol: float = 0.01,
    rotulo: str = "",
    **kwargs: Any,
) -> None:
    """Verifica se ME recalculado coincide com o publicado dentro da tolerância (Decisão 4)."""
    if isinstance(me_calculado, (int, float)) and isinstance(me_esperado, (int, float)):
        diff = abs(float(me_calculado) - float(me_esperado))
        if diff > tol + 1e-9:
            raise ValueError(
                f"Reconciliação de ME falhou para '{rotulo}': calculado={me_calculado}, "
                f"esperado={me_esperado}, diff={diff:.6f} > tol={tol}"
            )
        return

    # Se for reconciliação de lista completa de linhas do resumo
    if isinstance(me_calculado, Sequence) and isinstance(me_esperado, Sequence):
        pub_2024 = kwargs.get("metricas_2024", [])
        pub_2025 = kwargs.get("metricas_2025", [])

        unrounded_me = kwargs.get("unrounded_me", {})
        for r in me_calculado:
            ano = r["ano_base"]
            esq = r["esquema"]
            ret = r["retransformacao"]
            mod = r["modelo"]
            me_val = unrounded_me.get((str(ano), str(esq), str(ret), str(mod)), float(r["me"]))

            # 1. Reconciliação baseline
            base_row = next(
                (
                    b for b in me_esperado
                    if b.get("ano_base") == str(ano)
                    and b.get("esquema") == str(esq)
                    and b.get("retransformacao") == str(ret)
                    and b.get("modelo") == str(mod)
                    and b.get("metrica") == "me"
                    and b.get("comparador") == ""
                ),
                None,
            )
            if base_row is None:
                raise ValueError(
                    f"Linha de baseline não encontrada para {ano} {esq} {ret} {mod}"
                )
            b_val = float(base_row["valor"])
            if abs(me_val - b_val) > 0.01 + 1e-6:
                raise ValueError(
                    f"Reconciliação baseline falhou para {ano} {esq} {ret} {mod}: {me_val} vs {b_val}"
                )
            if int(r["n"]) != int(base_row["n"]):
                raise ValueError(
                    f"Reconciliação n baseline falhou para {ano} {esq} {ret} {mod}: {r['n']} vs {base_row['n']}"
                )

            # 2. Reconciliação benchmark (media_lognormal e interpoladores)
            if ret == "media_lognormal" and mod in ("rede_exp", "euclid_c2"):
                if str(ano) == "2024":
                    m_row = next(
                        (
                            m for m in pub_2024
                            if m.get("ano_base") == "2024"
                            and m.get("recorte") == "principal_ge240"
                            and m.get("tipo") == "continua"
                            and m.get("bloco_oficial") == "todos"
                            and m.get("esquema") == esq
                            and m.get("modelo") == mod
                            and m.get("comparador") == ""
                        ),
                        None,
                    )
                    if m_row is None:
                        raise ValueError(f"Métrica 2024 não encontrada para {esq} {mod}")
                    m_val = float(m_row["me"])
                    if abs(me_val - m_val) > 0.01 + 1e-6:
                        raise ValueError(
                            f"Reconciliação benchmark 2024 falhou para {esq} {mod}: {me_val} vs {m_val}"
                        )
                elif str(ano) == "2025":
                    m_row = next(
                        (
                            m for m in pub_2025
                            if m.get("esquema") == esq
                            and m.get("recorte") == "todos"
                            and m.get("modelo") == mod
                            and m.get("metrica") == "me"
                        ),
                        None,
                    )
                    if m_row is None:
                        raise ValueError(f"Métrica 2025 não encontrada para {esq} {mod}")
                    m_val = float(m_row["valor"])
                    if abs(me_val - m_val) > 2e-4:
                        raise ValueError(
                            f"Reconciliação benchmark 2025 falhou para {esq} {mod}: {me_val} vs {m_val}"
                        )


def localizar_lastro(
    caminho_csv: pathlib.Path | str,
    ano_base: str,
    esquema: str,
    retransformacao: str,
    modelo: str,
    tipo_lastro: str = "baseline",
    linhas_cache: Sequence[str] | None = None,
) -> str:
    """Localiza a referência de lastro arquivo:linha (1-indexada, cabeçalho=1) (Decisão 7)."""
    caminho = pathlib.Path(caminho_csv)
    if linhas_cache is not None:
        linhas = list(linhas_cache)
    else:
        with open(caminho, encoding="utf-8") as f:
            linhas = f.readlines()

    caminho_rel = caminho_relativo_ao_repo(caminho)

    if tipo_lastro == "baseline":
        for idx, l in enumerate(linhas, 1):
            if idx == 1:
                continue
            parts = l.strip().split(",")
            if (
                len(parts) >= 7
                and parts[0] == str(ano_base)
                and parts[2] == str(esquema)
                and parts[3] == str(retransformacao)
                and parts[4] == str(modelo)
                and parts[5] == ""
                and parts[6] == "me"
            ):
                return f"{caminho_rel}:{idx}"
        raise ValueError(
            f"Lastro baseline não encontrado em {caminho} para {ano_base} {esquema} {retransformacao} {modelo}"
        )

    elif tipo_lastro == "benchmark":
        if retransformacao != "media_lognormal" or modelo not in ("rede_exp", "euclid_c2"):
            return ""
        if str(ano_base) == "2024":
            for idx, l in enumerate(linhas, 1):
                if idx == 1:
                    continue
                parts = l.strip().split(",")
                if (
                    len(parts) >= 7
                    and parts[0] == "2024"
                    and parts[1] == "principal_ge240"
                    and parts[2] == str(esquema)
                    and parts[3] == "continua"
                    and parts[4] == "todos"
                    and parts[5] == str(modelo)
                    and parts[6] == ""
                ):
                    return f"{caminho_rel}:{idx}"
        elif str(ano_base) == "2025":
            for idx, l in enumerate(linhas, 1):
                if idx == 1:
                    continue
                parts = l.strip().split(",")
                if (
                    len(parts) >= 4
                    and parts[0] == str(esquema)
                    and parts[1] == "todos"
                    and parts[2] == str(modelo)
                    and parts[3] == "me"
                ):
                    return f"{caminho_rel}:{idx}"
        raise ValueError(
            f"Lastro benchmark não encontrado em {caminho} para {ano_base} {esquema} {retransformacao} {modelo}"
        )

    raise ValueError(f"Tipo de lastro desconhecido: '{tipo_lastro}'")


def bootstrap_me(
    corredores: Sequence[Sequence[dict[str, Any]]],
    combos: dict[Any, tuple[Any, str]] | Sequence[str] | str | None = None,
    r_boot: int = R_BOOT,
    semente: int = SEMENTE,
) -> dict[Any, dict[str, Any]]:
    """Gera IC95% do ME por bootstrap por cluster de corredor (Decisão 5)."""
    if not corredores:
        raise ValueError("Conjunto de corredores não pode ser vazio")

    rng = random.Random(semente)
    n_clusters = len(corredores)

    # Caso unitário / erro direto
    if combos is None or isinstance(combos, str):
        col_err = combos if isinstance(combos, str) else "erro"
        boot_vals: list[float] = []
        for _ in range(r_boot):
            sorteados = [rng.choice(corredores) for _ in range(n_clusters)]
            replica = [p for c in sorteados for p in c]
            n_rep = len(replica)
            me_rep = sum(float(p[col_err]) for p in replica) / n_rep
            boot_vals.append(me_rep)
        inf = percentil(boot_vals, 0.025)
        sup = percentil(boot_vals, 0.975)
        cz = "sim" if inf <= 0.0 <= sup else "nao"
        return {
            "ic_inf_me": inf,
            "ic_sup_me": sup,
            "ic_contem_zero": cz,
            "n_corredores": n_clusters,
            "r_boot": r_boot,
            "semente": semente,
        }

    # Caso combos seja um dicionário {chave: (preds_ou_col, col_medido)}
    boot_dist: dict[Any, list[float]] = {k: [] for k in combos}
    for _ in range(r_boot):
        sorteados = [rng.choice(corredores) for _ in range(n_clusters)]
        replica = [p for c in sorteados for p in c]
        n_rep = len(replica)
        medidos_rep = [float(p["vmda_medido"]) for p in replica]

        for k, (preds_k, _) in combos.items():
            if isinstance(preds_k, str):
                preds_rep = [float(p[preds_k]) for p in replica]
            else:
                preds_rep = [preds_k[str(p["id_posto"])] for p in replica]
            me_rep = sum(p - m for p, m in zip(preds_rep, medidos_rep)) / n_rep
            boot_dist[k].append(me_rep)

    resultado: dict[Any, dict[str, Any]] = {}
    for k, vals in boot_dist.items():
        inf = percentil(vals, 0.025)
        sup = percentil(vals, 0.975)
        cz = "sim" if inf <= 0.0 <= sup else "nao"
        resultado[k] = {
            "ic_inf_me": inf,
            "ic_sup_me": sup,
            "ic_contem_zero": cz,
            "n_corredores": n_clusters,
            "r_boot": r_boot,
            "semente": semente,
        }
    return resultado


def loco(
    pontos: Sequence[dict[str, Any]],
    col_pred_ou_erro: str = "erro",
    col_medido: str | None = "vmda_medido",
    ano_base: str = "",
    recorte: str = "",
    esquema: str = "",
    retransformacao: str = "",
    modelo: str = "",
    me_completo: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Calcula leave-one-corridor-out (LOCO) para os postos pareados (Decisão 6)."""
    if not pontos:
        raise ValueError("Conjunto de postos vazio para LOCO")

    erros: list[float] = []
    medidos: list[float] = []
    for p in pontos:
        if col_medido is not None and col_medido in p:
            med = float(p[col_medido])
            if col_pred_ou_erro in p:
                pred = float(p[col_pred_ou_erro])
                e = pred - med
            else:
                e = float(p.get("erro", 0.0))
        elif "erro" in p:
            e = float(p["erro"])
            med = float(p.get("vmda_medido", 1.0))
        else:
            e = float(p.get(col_pred_ou_erro, 0.0))
            med = 1.0
        erros.append(e)
        medidos.append(med)

    if me_completo is None:
        me_completo = statistics.mean(erros)

    unique_brs = sorted(
        {str(p.get("br", "")).strip() for p in pontos},
        key=lambda x: int(x) if x.isdigit() else x,
    )

    linhas_loco: list[dict[str, Any]] = []
    loco_mes: list[float] = []
    n_troca = 0

    for br in unique_brs:
        rem = [i for i, p in enumerate(pontos) if str(p.get("br", "")).strip() == str(br)]
        rest = [i for i, p in enumerate(pontos) if str(p.get("br", "")).strip() != str(br)]
        n_rem = len(rem)
        n_rest = len(rest)
        if n_rest == 0:
            raise ValueError(f"Remoção da BR {br} deixou 0 postos restantes")

        errs_rest = [erros[i] for i in rest]
        med_rest = [medidos[i] for i in rest]
        me_sem = statistics.mean(errs_rest)
        media_med_sem = statistics.mean(med_rest)
        me_rel_sem = me_sem / media_med_sem if media_med_sem != 0 else 0.0

        if (me_completo > 0 and me_sem > 0) or (me_completo < 0 and me_sem < 0):
            mesmo_sinal = "sim"
        else:
            mesmo_sinal = "nao"

        if mesmo_sinal == "nao":
            n_troca += 1

        loco_mes.append(me_sem)
        linhas_loco.append({
            "ano_base": str(ano_base),
            "recorte": str(recorte),
            "esquema": str(esquema),
            "retransformacao": str(retransformacao),
            "modelo": str(modelo),
            "br_removido": str(br),
            "n_removidos": str(n_rem),
            "n_restante": str(n_rest),
            "me_completo": formatar_decimal(me_completo, 2),
            "me_sem": formatar_decimal(me_sem, 2),
            "me_relativo_sem": formatar_decimal(me_rel_sem, 4),
            "mesmo_sinal": mesmo_sinal,
        })

    resumo = {
        "loco_me_min": min(loco_mes),
        "loco_me_max": max(loco_mes),
        "loco_n_troca_sinal": n_troca,
    }
    return linhas_loco, resumo


# ---------------------------------------------------------------------------
# Execução completa com I/O
# ---------------------------------------------------------------------------

def executar(
    caminho_benchmark_2024: pathlib.Path | None = None,
    caminho_metricas_2024: pathlib.Path | None = None,
    caminho_benchmark_2025: pathlib.Path | None = None,
    caminho_metricas_2025: pathlib.Path | None = None,
    caminho_baseline: pathlib.Path | None = None,
    saida_resumo_csv: pathlib.Path | None = None,
    saida_resumo_prov: pathlib.Path | None = None,
    saida_loco_csv: pathlib.Path | None = None,
    saida_loco_prov: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Executa o cálculo completo do diagnóstico de viés (Decisões 1 a 8)."""
    res_dir = pnct_resultados_dir()
    if caminho_benchmark_2024 is None:
        caminho_benchmark_2024 = res_dir / "kriging_benchmark_justo.csv"
    if caminho_metricas_2024 is None:
        caminho_metricas_2024 = res_dir / "kriging_benchmark_justo_metricas.csv"
    if caminho_benchmark_2025 is None:
        caminho_benchmark_2025 = res_dir / "network_kriging_benchmark_2025.csv" if (res_dir / "network_kriging_benchmark_2025.csv").exists() else RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"
    if caminho_metricas_2025 is None:
        caminho_metricas_2025 = res_dir / "network_kriging_benchmark_2025_metricas.csv" if (res_dir / "network_kriging_benchmark_2025_metricas.csv").exists() else RESULTADOS_DIR / "network_kriging_benchmark_2025_metricas.csv"
    if caminho_baseline is None:
        caminho_baseline = res_dir / "baseline_media_global.csv"
    if saida_resumo_csv is None:
        saida_resumo_csv = res_dir / "vies_criterio_b_resumo.csv"
    if saida_resumo_prov is None:
        saida_resumo_prov = saida_resumo_csv.with_suffix(".prov.json")
    if saida_loco_csv is None:
        saida_loco_csv = res_dir / "vies_criterio_b_loco.csv"
    if saida_loco_prov is None:
        saida_loco_prov = saida_loco_csv.with_suffix(".prov.json")

    n_esperado_2024 = n_postos_funil("2024", "ramo_principal_ge240")
    n_corr_exp_2024 = n_br_funil("2024", "ramo_principal_ge240")

    # 1. Conferir SHA256 das 5 entradas contra .prov.json (Decisão 1)
    sha_b2024 = conferir_sha256_prov(caminho_benchmark_2024)
    sha_m2024 = conferir_sha256_prov(caminho_metricas_2024)
    sha_b2025 = conferir_sha256_prov(caminho_benchmark_2025)
    sha_m2025 = conferir_sha256_prov(caminho_metricas_2025)
    sha_base = conferir_sha256_prov(caminho_baseline)

    # 2. Ler os postos e arquivos de referência
    postos_2024 = ler_postos(
        caminho_benchmark_2024,
        recorte="principal_ge240",
        ano_base="2024",
        tipo="continua",
        n_esperado=n_esperado_2024,
    )
    with open(caminho_metricas_2024, encoding="utf-8") as f:
        pub_2024 = list(csv.DictReader(f))

    postos_2025 = ler_postos(
        caminho_benchmark_2025,
        recorte="todos",
        n_esperado=33,
    )
    with open(caminho_metricas_2025, encoding="utf-8") as f:
        pub_2025 = list(csv.DictReader(f))

    with open(caminho_baseline, encoding="utf-8") as f:
        linhas_baseline_raw = f.readlines()
        pub_baseline = list(csv.DictReader(linhas_baseline_raw))

    with open(caminho_metricas_2024, encoding="utf-8") as f:
        linhas_m2024_raw = f.readlines()
    with open(caminho_metricas_2025, encoding="utf-8") as f:
        linhas_m2025_raw = f.readlines()

    # 3. Definição das quatro amostras na ordem canônica (Objetivo e Decisão 8)
    config_amostras = [
        ("2024", "principal_ge240", "bloco_corredor", [p for p in postos_2024 if p["esquema"] == "bloco_corredor"], n_esperado_2024, n_corr_exp_2024),
        ("2024", "principal_ge240", "loocv", [p for p in postos_2024 if p["esquema"] == "loocv"], n_esperado_2024, n_corr_exp_2024),
        ("2025", "todos", "loocv", [p for p in postos_2025 if p["esquema"] == "loocv"], 32, 9),
        ("2025", "todos", "bloco_corredor", [p for p in postos_2025 if p["esquema"] == "bloco_corredor"], 16, 6),
    ]

    retransformacoes = ("media_lognormal", "mediana")
    modelos = ("rede_exp", "euclid_c2", "media_global")

    linhas_resumo: list[dict[str, Any]] = []
    linhas_loco: list[dict[str, Any]] = []
    unrounded_me: dict[tuple[str, str, str, str], float] = {}

    for ano_b, rec, esq, postos_esq, n_exp, n_corr_exp in config_amostras:
        pareados = conjunto_pareado(postos_esq, n_esperado=n_exp)
        corredores = agrupar_corredores(pareados)
        if len(corredores) != n_corr_exp:
            raise ValueError(
                f"Guarda violada para {ano_b} {esq}: esperado {n_corr_exp} corredores, obtido {len(corredores)}"
            )

        # Prova mecânica out-of-sample (Decisão 2)
        if esq == "bloco_corredor":
            provar_fora_da_amostra(
                postos_esq,
                esquema=esq,
                ano_base=ano_b,
                metricas_pub=pub_2024 if ano_b == "2024" else None,
            )

        # Predições do baseline sobre todas as dobras
        preds_base_map = predizer_baseline(postos_esq, esq)
        medidos = [float(p["vmda_medido"]) for p in pareados]

        # Montagem dos combos para bootstrap pareado (Decisão 5)
        combos_boot: dict[tuple[str, str], tuple[Any, str]] = {}
        for ret in retransformacoes:
            preds_base_dict = {
                str(p["id_posto"]): preds_base_map[p["id_posto"]][ret]
                for p in pareados
            }
            combos_boot[(ret, "media_global")] = (preds_base_dict, "vmda_medido")

            col_re = "vmda_rede_exp" if ret == "media_lognormal" else "vmda_rede_exp_mediana"
            combos_boot[(ret, "rede_exp")] = (col_re, "vmda_medido")

            col_c2 = "vmda_euclid_c2" if ret == "media_lognormal" else "vmda_euclid_c2_mediana"
            combos_boot[(ret, "euclid_c2")] = (col_c2, "vmda_medido")

        boot_stats = bootstrap_me(corredores, combos=combos_boot, r_boot=R_BOOT, semente=SEMENTE)

        for ret in retransformacoes:
            for mod in modelos:
                if mod == "media_global":
                    preds = [preds_base_map[p["id_posto"]][ret] for p in pareados]
                    preds_loco_dict = {
                        str(p["id_posto"]): preds_base_map[p["id_posto"]][ret]
                        for p in pareados
                    }
                    col_pred_name = "pred_base"
                    # Injeta pred_base temporário nos pontos para LOCO
                    pontos_para_loco = [
                        dict(p, pred_base=preds_base_map[p["id_posto"]][ret])
                        for p in pareados
                    ]
                else:
                    col_mod = f"vmda_{mod}" if ret == "media_lognormal" else f"vmda_{mod}_mediana"
                    preds = [float(p[col_mod]) for p in pareados]
                    col_pred_name = col_mod
                    pontos_para_loco = pareados

                # Métricas de viés pontuais (Decisão 3)
                m_vies = metricas_vies(preds, medidos)
                unrounded_me[(str(ano_b), str(esq), str(ret), str(mod))] = m_vies["me"]

                # LOCO (Decisão 6)
                linhas_l, resumo_l = loco(
                    pontos=pontos_para_loco,
                    col_pred_ou_erro=col_pred_name,
                    col_medido="vmda_medido",
                    ano_base=ano_b,
                    recorte=rec,
                    esquema=esq,
                    retransformacao=ret,
                    modelo=mod,
                    me_completo=m_vies["me"],
                )
                linhas_loco.extend(linhas_l)

                # Estatísticas do bootstrap
                b_info = boot_stats[(ret, mod)]

                # Lastro (Decisão 7)
                lastro_b = localizar_lastro(
                    caminho_baseline,
                    ano_base=ano_b,
                    esquema=esq,
                    retransformacao=ret,
                    modelo=mod,
                    tipo_lastro="baseline",
                    linhas_cache=linhas_baseline_raw,
                )
                caminho_bench = caminho_metricas_2024 if ano_b == "2024" else caminho_metricas_2025
                linhas_bench = linhas_m2024_raw if ano_b == "2024" else linhas_m2025_raw
                lastro_bench = localizar_lastro(
                    caminho_bench,
                    ano_base=ano_b,
                    esquema=esq,
                    retransformacao=ret,
                    modelo=mod,
                    tipo_lastro="benchmark",
                    linhas_cache=linhas_bench,
                )

                # Nota (Decisões 2 e 5)
                if ano_b == "2024" and mod in ("rede_exp", "euclid_c2"):
                    nota = "assimetrico_in_sample_refere_se_a_oficial_x_medido"
                elif len(corredores) < 8:
                    nota = "poucos_corredores_ic_instavel"
                else:
                    nota = ""

                linhas_resumo.append({
                    "ano_base": str(ano_b),
                    "recorte": str(rec),
                    "esquema": str(esq),
                    "retransformacao": str(ret),
                    "modelo": str(mod),
                    "n": str(n_exp),
                    "n_corredores": str(n_corr_exp),
                    "media_vmda_medido": formatar_decimal(m_vies["media_vmda_medido"], 2),
                    "me": formatar_decimal(m_vies["me"], 2),
                    "me_relativo": formatar_decimal(m_vies["me_relativo"], 4),
                    "mse": formatar_decimal(m_vies["mse"], 2),
                    "u_m": formatar_decimal(m_vies["u_m"], 4),
                    "erro_mediano": formatar_decimal(m_vies["erro_mediano"], 2),
                    "ic_inf_me": formatar_decimal(b_info["ic_inf_me"], 2),
                    "ic_sup_me": formatar_decimal(b_info["ic_sup_me"], 2),
                    "ic_contem_zero": b_info["ic_contem_zero"],
                    "loco_me_min": formatar_decimal(resumo_l["loco_me_min"], 2),
                    "loco_me_max": formatar_decimal(resumo_l["loco_me_max"], 2),
                    "loco_n_troca_sinal": str(resumo_l["loco_n_troca_sinal"]),
                    "r_boot": str(R_BOOT),
                    "semente": str(SEMENTE),
                    "validacao": "fora_da_amostra",
                    "lastro_me": lastro_b,
                    "lastro_me_benchmark": lastro_bench,
                    "nota": nota,
                })

    # Guardas de contagem total (Decisão 8)
    n_loco_esperado = (n_corr_exp_2024 * 12) + 90
    if len(linhas_resumo) != 24:
        raise ValueError(f"Esperadas 24 linhas no resumo, obtido {len(linhas_resumo)}")
    if len(linhas_loco) != n_loco_esperado:
        raise ValueError(f"Esperadas {n_loco_esperado} linhas no LOCO, obtido {len(linhas_loco)}")

    # Reconciliação dura de todos os ME contra o publicado (Decisão 4)
    reconciliar_me(
        linhas_resumo,
        pub_baseline,
        metricas_2024=pub_2024,
        metricas_2025=pub_2025,
        unrounded_me=unrounded_me,
    )

    # 4. Gravação do CSV de resumo
    saida_resumo_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_resumo_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS_RESUMO, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_resumo)

    sha_resumo = calcular_sha256(saida_resumo_csv)

    # 5. Gravação do CSV LOCO
    saida_loco_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_loco_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS_LOCO, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_loco)

    sha_loco = calcular_sha256(saida_loco_csv)

    # 6. Proveniência (.prov.json)
    commit = obter_git_commit()
    entradas = {
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark_2024),
            "sha256": sha_b2024,
            "commit": commit,
        },
        "kriging_benchmark_justo_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_metricas_2024),
            "sha256": sha_m2024,
            "commit": commit,
        },
        "network_kriging_benchmark_2025": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark_2025),
            "sha256": sha_b2025,
            "commit": commit,
        },
        "network_kriging_benchmark_2025_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_metricas_2025),
            "sha256": sha_m2025,
            "commit": commit,
        },
        "baseline_media_global": {
            "caminho": caminho_relativo_ao_repo(caminho_baseline),
            "sha256": sha_base,
            "commit": commit,
        },
    }

    constantes = {
        "r_boot": R_BOOT,
        "semente": SEMENTE,
        "origem_constantes": "importadas de bin.bootstrap_cluster_corredor",
        "convencao_erro": "e_i = pred_i - medido_i (negativo = subestima)",
        "formulas": {
            "me": "mean(e)",
            "media_vmda_medido": "mean(medido)",
            "me_relativo": "me / media_vmda_medido (fracao)",
            "mse": "mean(e^2)",
            "u_m": "me^2 / mse",
            "erro_mediano": "median(e)",
        },
        "limiar_poucos_corredores": 8,
        "anos_base": ["2024", "2025"],
        "esquemas": ["bloco_corredor", "loocv"],
        "retransformacoes": list(retransformacoes),
        "modelos": list(modelos),
        "n_esperados": {
            "2024_bloco_corredor": n_esperado_2024,
            "2024_loocv": n_esperado_2024,
            "2025_loocv": 32,
            "2025_bloco_corredor": 16,
        },
        "n_corredores_esperados": {
            "2024_bloco_corredor": n_corr_exp_2024,
            "2024_loocv": n_corr_exp_2024,
            "2025_loocv": 9,
            "2025_bloco_corredor": 6,
        },
    }

    prov_resumo = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_resumo_prov, sha_resumo),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": {},
        "csv_sha256": sha_resumo,
        "sha256": sha_resumo,
        "linhas": len(linhas_resumo),
    }
    saida_resumo_prov.write_text(
        json.dumps(prov_resumo, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    prov_loco = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_loco_prov, sha_loco),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": {},
        "csv_sha256": sha_loco,
        "sha256": sha_loco,
        "linhas": len(linhas_loco),
    }
    saida_loco_prov.write_text(
        json.dumps(prov_loco, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "resumo_linhas": len(linhas_resumo),
        "loco_linhas": len(linhas_loco),
        "resumo_sha256": sha_resumo,
        "loco_sha256": sha_loco,
        "prov_resumo": prov_resumo,
        "prov_loco": prov_loco,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnóstico de viés (ME) para o critério b) do protocolo (R1-04)."
    )
    parser.add_argument("--benchmark-2024", type=pathlib.Path, default=None)
    parser.add_argument("--metricas-2024", type=pathlib.Path, default=None)
    parser.add_argument("--benchmark-2025", type=pathlib.Path, default=None)
    parser.add_argument("--metricas-2025", type=pathlib.Path, default=None)
    parser.add_argument("--baseline", type=pathlib.Path, default=None)
    parser.add_argument(
        "--saida-resumo-csv",
        type=pathlib.Path,
        default=None,
        help="Caminho do CSV de resumo de saída",
    )
    parser.add_argument(
        "--saida-resumo-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho do prov.json do resumo",
    )
    parser.add_argument(
        "--saida-loco-csv",
        type=pathlib.Path,
        default=None,
        help="Caminho do CSV de LOCO de saída",
    )
    parser.add_argument(
        "--saida-loco-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho do prov.json do LOCO",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Ponto de entrada de linha de comando."""
    args = parse_args(argv)

    res = executar(
        caminho_benchmark_2024=args.benchmark_2024,
        caminho_metricas_2024=args.metricas_2024,
        caminho_benchmark_2025=args.benchmark_2025,
        caminho_metricas_2025=args.metricas_2025,
        caminho_baseline=args.baseline,
        saida_resumo_csv=args.saida_resumo_csv,
        saida_resumo_prov=args.saida_resumo_prov,
        saida_loco_csv=args.saida_loco_csv,
        saida_loco_prov=args.saida_loco_prov,
    )
    print(
        f"Concluído com sucesso:\n"
        f"  Resumo: {res['resumo_linhas']} linhas (SHA256: {res['resumo_sha256'][:12]})\n"
        f"  LOCO:   {res['loco_linhas']} linhas (SHA256: {res['loco_sha256'][:12]})"
    )


if __name__ == "__main__":
    main()
