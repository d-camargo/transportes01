#!/usr/bin/env python3
"""Baseline não espacial (média global) para os benchmarks de 2024 e 2025 (R7-02).

Calcula o modelo de referência não espacial (predição constante = média global dos
ln(VMDa) do treino da dobra, retransformada, sem variância de predição) sob o mesmo
protocolo dos interpoladores nas mesmas dobras (LOOCV e Bloco Corredor), nos mesmos
postos e com as mesmas métricas de erro pontual do benchmark.

Decisões 1 a 8 de PLAN.md.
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
import statistics
import subprocess
import sys
from typing import Any, Sequence

from bin.pnct_caminhos import (
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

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

SAIDA_CSV_PADRAO: pathlib.Path = RESULTADOS_DIR / "baseline_media_global.csv"
SAIDA_PROV_PADRAO: pathlib.Path = RESULTADOS_DIR / "baseline_media_global.prov.json"
SCRIPT: str = "bin/baseline_media_global.py"

COLUNAS_SAIDA: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "comparador",
    "metrica",
    "valor",
    "ic_inf",
    "ic_sup",
    "leitura",
    "n",
    "r_boot",
    "semente",
    "nota",
]


# ---------------------------------------------------------------------------
# Funções utilitárias de proveniência e git
# ---------------------------------------------------------------------------

def calcular_sha256(caminho: pathlib.Path | str) -> str:
    """Calcula o hash SHA-256 de um arquivo."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def obter_git_commit(cwd: pathlib.Path = ROOT) -> str:
    """Obtém o hash SHA-1 do commit atual do Git."""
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


def caminho_relativo_ao_repo(p: pathlib.Path | str) -> str:
    """Converte o caminho para formato relativo à raiz do repositório."""
    path = pathlib.Path(p)
    if path.is_absolute():
        try:
            return path.relative_to(ROOT).as_posix()
        except ValueError:
            return str(path)
    return path.as_posix()


def _timestamp_reaproveitado(prov_path: pathlib.Path, sha: str) -> str:
    """Preserva gerado_em se o arquivo correspondente não tiver mudado de sha."""
    if prov_path.exists():
        try:
            prev = json.loads(prov_path.read_text(encoding="utf-8"))
            if (
                prev.get("sha256") == sha or prev.get("csv_sha256") == sha
            ) and prev.get("gerado_em"):
                return str(prev["gerado_em"])
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def conferir_sha256_prov(caminho_csv: pathlib.Path) -> str:
    """Calcula o sha256 do CSV e confere contra seu .prov.json, se existir (Decisão 1)."""
    sha_calc = calcular_sha256(caminho_csv)
    caminho_prov = caminho_csv.with_suffix(".prov.json")
    if caminho_prov.exists():
        try:
            prov = json.loads(caminho_prov.read_text(encoding="utf-8"))
            sha_prov = prov.get("csv_sha256") or prov.get("sha256")
            if sha_prov and sha_prov != sha_calc:
                raise ValueError(
                    f"SHA256 divergente para {caminho_csv}: calculado {sha_calc}, prov {sha_prov}"
                )
        except Exception as e:
            if isinstance(e, ValueError):
                raise
    return sha_calc


def prov_resultado(
    caminho_csv: str | pathlib.Path,
    sha256_csv: str,
    n_linhas: int,
    entradas: dict[str, dict[str, Any]],
    constantes: dict[str, Any],
    versoes: dict[str, str] | None = None,
    commit: str = "",
    gerado_em: str | None = None,
    script: str = SCRIPT,
) -> dict[str, Any]:
    """Monta a estrutura de proveniência para CSVs em resultados/ (Decisão 7)."""
    if gerado_em is None:
        gerado_em = datetime.now(timezone.utc).isoformat()
    return {
        "script": script,
        "gerado_em": gerado_em,
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": versoes or {},
        "csv_sha256": sha256_csv,
        "sha256": sha256_csv,
        "linhas": n_linhas,
    }


# ---------------------------------------------------------------------------
# Funções puras (Decisões 1–6)
# ---------------------------------------------------------------------------

def ler_postos(
    origem: pathlib.Path | str | Sequence[dict[str, Any]],
    recorte: str,
    ano_base: str | None = None,
    tipo: str | None = None,
    n_esperado: int | None = None,
) -> list[dict[str, Any]]:
    """Lê e filtra os postos de um CSV de benchmark (Decisão 1).

    Aplica os filtros de recorte, ano_base e tipo. Se n_esperado for fornecido,
    valida que loocv e bloco_corredor contêm exatamente n_esperado postos e
    que os conjuntos de id_posto são idênticos nos dois esquemas.
    """
    if isinstance(origem, (str, pathlib.Path)):
        with open(origem, encoding="utf-8") as f:
            linhas = list(csv.DictReader(f))
    else:
        linhas = list(origem)

    filtradas: list[dict[str, Any]] = []
    for r in linhas:
        if r.get("recorte") != recorte:
            continue
        if ano_base is not None and r.get("ano_base", "") != str(ano_base):
            continue
        if tipo is not None and r.get("tipo", "") != str(tipo):
            continue
        filtradas.append(r)

    if n_esperado is not None:
        loocv = [r for r in filtradas if r.get("esquema") == "loocv"]
        bloco = [r for r in filtradas if r.get("esquema") == "bloco_corredor"]
        if len(loocv) != n_esperado:
            raise ValueError(
                f"Guarda Decisão 1 violada: esperados {n_esperado} postos em loocv, obtido {len(loocv)}"
            )
        if len(bloco) != n_esperado:
            raise ValueError(
                f"Guarda Decisão 1 violada: esperados {n_esperado} postos em bloco_corredor, obtido {len(bloco)}"
            )
        ids_loocv = {r["id_posto"] for r in loocv}
        ids_bloco = {r["id_posto"] for r in bloco}
        if ids_loocv != ids_bloco:
            raise ValueError(
                "Guarda Decisão 1 violada: conjuntos de id_posto divergem entre loocv e bloco_corredor"
            )

    return filtradas


def predizer_baseline(
    pontos: Sequence[dict[str, Any]],
    esquema: str,
) -> dict[str, dict[str, Any]]:
    """Gera predições do baseline não espacial por dobra (Decisões 2 e 3).

    Em cada dobra, y_tr = ln(vmda_medido) do treino; ȳ = mean(y_tr); s² = var(y_tr, ddof=1).
    Devolve para cada id_posto as duas retransformações:
    - media_lognormal: exp(ȳ + s²/2)
    - mediana: exp(ȳ)

    Aplica guardas duras: treino não vazio, teste e treino disjuntos, e batimento
    do nome da dobra contra a coluna 'dobra' do posto (se presente).
    """
    from bin.kriging_benchmark_limpo_2025 import dobras

    lista_dobras = dobras(pontos, esquema)
    predicoes: dict[str, dict[str, Any]] = {}

    for d in lista_dobras:
        if not d.treino:
            raise ValueError(f"Dobra '{d.nome}': conjunto de treino vazio")

        ids_treino = {p["id_posto"] for p in d.treino}
        ids_teste = {p["id_posto"] for p in d.teste}
        if not ids_teste.isdisjoint(ids_treino):
            raise ValueError(
                f"Dobra '{d.nome}': interseção não vazia entre treino e teste"
            )

        y_tr = [math.log(float(p["vmda_medido"])) for p in d.treino]
        y_bar = statistics.mean(y_tr)
        s2 = statistics.variance(y_tr) if len(y_tr) > 1 else 0.0

        p_lognormal = math.exp(y_bar + s2 / 2.0)
        p_mediana = math.exp(y_bar)

        for pt in d.teste:
            id_p = str(pt["id_posto"])
            if "dobra" in pt and pt["dobra"] and str(pt["dobra"]) != str(d.nome):
                raise ValueError(
                    f"Guarda Decisão 2 violada para posto {id_p}: dobra esperada '{pt['dobra']}', obtida '{d.nome}'"
                )
            predicoes[id_p] = {
                "media_lognormal": p_lognormal,
                "mediana": p_mediana,
                "dobra": str(d.nome),
            }

    return predicoes


def conjunto_pareado(
    postos: Sequence[dict[str, Any]],
    n_esperado: int | None = None,
) -> list[dict[str, Any]]:
    """Filtra o conjunto pareado com predições válidas nos interpoladores (Decisão 4).

    Critério: motivo vazio e vmda preenchido em rede_exp e euclid_c2.
    Retorna postos ordenados por id_posto. Valida n_esperado contra o publicado.
    """
    pareados: list[dict[str, Any]] = []
    for r in postos:
        val_re = not r.get("motivo_rede_exp") and r.get("vmda_rede_exp", "").strip() != ""
        val_c2 = not r.get("motivo_euclid_c2") and r.get("vmda_euclid_c2", "").strip() != ""
        if val_re and val_c2:
            pareados.append(r)

    pareados_ord = sorted(pareados, key=lambda x: str(x["id_posto"]))

    if n_esperado is not None and len(pareados_ord) != n_esperado:
        raise ValueError(
            f"Guarda Decisão 4 violada: esperado n={n_esperado}, obtido n={len(pareados_ord)}"
        )

    return pareados_ord


def metricas_pontuais(
    preds_ou_pares: Sequence[float] | Sequence[tuple[float, float]],
    medidos: Sequence[float] | None = None,
) -> dict[str, float]:
    """Calcula métricas pontuais de erro e distribuição GEH (Decisão 6).

    Retorna: geh_medio, pct_faixa_a, pct_faixa_b, pct_faixa_c, pct_faixa_d,
    rmse, mae, me.
    """
    from bin.kriging_benchmark_2025 import faixa_geh, geh

    if medidos is None:
        pares = list(preds_ou_pares)  # type: ignore
        preds = [p[0] for p in pares]
        med = [p[1] for p in pares]
    else:
        preds = list(preds_ou_pares)  # type: ignore
        med = list(medidos)

    n = len(preds)
    if n == 0:
        raise ValueError("Conjunto vazio para cálculo de métricas pontuais")

    gehs: list[float] = []
    faixas: list[str] = []
    errs: list[float] = []

    for p, m in zip(preds, med):
        g = geh(float(p), float(m))
        if g is None:
            raise ValueError(f"GEH indefinido para predição={p}, medido={m}")
        gehs.append(g)
        f_g = faixa_geh(g) or "D"
        faixas.append(f_g)
        errs.append(float(p) - float(m))

    return {
        "geh_medio": sum(gehs) / n,
        "pct_faixa_a": 100.0 * sum(1 for f in faixas if f == "A") / n,
        "pct_faixa_b": 100.0 * sum(1 for f in faixas if f == "B") / n,
        "pct_faixa_c": 100.0 * sum(1 for f in faixas if f == "C") / n,
        "pct_faixa_d": 100.0 * sum(1 for f in faixas if f == "D") / n,
        "rmse": math.sqrt(sum(e * e for e in errs) / n),
        "mae": sum(abs(e) for e in errs) / n,
        "me": sum(errs) / n,
    }


def reconciliar_publicado(
    ano_base: str,
    esquema: str,
    postos_pareados: Sequence[dict[str, Any]],
    metricas_publicadas: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Reconcilia as métricas recalculadas contra os valores publicados (Decisão 5).

    Verifica:
    - Posto a posto: geh e faixa_geh coincidem com as colunas do CSV (tolerância 1e-4).
    - Agregado: rmse, mae, me dentro de 1 unidade na última casa publicada;
      pct_faixa_a exato na precisão gravada;
      delta_geh de rede_exp vs euclid_c2 bate com o publicado (tolerância 1e-4).

    Divergência dispara ValueError com exit ≠ 0.
    """
    from bin.kriging_benchmark_2025 import faixa_geh, geh

    n = len(postos_pareados)
    if n == 0:
        raise ValueError(f"Reconciliação {ano_base}/{esquema}: conjunto pareado vazio")

    # 1. Posto a posto
    for r in postos_pareados:
        id_p = r["id_posto"]
        med = float(r["vmda_medido"])
        for mod in ("rede_exp", "euclid_c2"):
            val_mod = float(r[f"vmda_{mod}"])
            g = geh(val_mod, med)
            if g is None:
                raise ValueError(f"Posto {id_p} {mod}: GEH indefinido")
            g_csv = float(r[f"geh_{mod}"])
            if abs(g - g_csv) > 1e-4:
                raise ValueError(
                    f"Posto {id_p} {mod}: GEH recalculado ({g:.4f}) diverge do CSV ({g_csv:.4f})"
                )
            f_calc = faixa_geh(g)
            f_csv = r[f"faixa_{mod}"]
            if f_calc != f_csv:
                raise ValueError(
                    f"Posto {id_p} {mod}: Faixa GEH recalculada ({f_calc}) diverge do CSV ({f_csv})"
                )

    # 2. Agregado por modelo
    medidos = [float(r["vmda_medido"]) for r in postos_pareados]
    reconciliados: dict[str, Any] = {}

    if str(ano_base) == "2024":
        for mod in ("rede_exp", "euclid_c2"):
            preds = [float(r[f"vmda_{mod}"]) for r in postos_pareados]
            m = metricas_pontuais(preds, medidos)
            pub = next(
                r for r in metricas_publicadas
                if r.get("ano_base") == "2024"
                and r.get("recorte") == "principal_ge240"
                and r.get("tipo") == "continua"
                and r.get("bloco_oficial") == "todos"
                and r.get("esquema") == esquema
                and r.get("modelo") == mod
                and r.get("comparador") == ""
            )
            # Tolerância de 0.01 (+ margem float) para 2 casas
            if abs(m["rmse"] - float(pub["rmse"])) > 0.01 + 1e-6:
                raise ValueError(
                    f"2024 {esquema} {mod}: RMSE recalculado ({m['rmse']:.2f}) diverge do publicado ({pub['rmse']})"
                )
            if abs(m["mae"] - float(pub["mae"])) > 0.01 + 1e-6:
                raise ValueError(
                    f"2024 {esquema} {mod}: MAE recalculado ({m['mae']:.2f}) diverge do publicado ({pub['mae']})"
                )
            if abs(m["me"] - float(pub["me"])) > 0.01 + 1e-6:
                raise ValueError(
                    f"2024 {esquema} {mod}: ME recalculado ({m['me']:.2f}) diverge do publicado ({pub['me']})"
                )
            if f"{m['pct_faixa_a']:.1f}" != pub["pct_faixa_a"]:
                raise ValueError(
                    f"2024 {esquema} {mod}: % faixa A ({m['pct_faixa_a']:.1f}) diverge do publicado ({pub['pct_faixa_a']})"
                )
            reconciliados[mod] = m

        pub_delta = next(
            r for r in metricas_publicadas
            if r.get("ano_base") == "2024"
            and r.get("recorte") == "principal_ge240"
            and r.get("tipo") == "continua"
            and r.get("bloco_oficial") == "todos"
            and r.get("esquema") == esquema
            and r.get("modelo") == "rede_exp"
            and r.get("comparador") == "euclid_c2"
        )
        delta_calc = reconciliados["rede_exp"]["geh_medio"] - reconciliados["euclid_c2"]["geh_medio"]
        if abs(delta_calc - float(pub_delta["delta_geh"])) > 1e-4:
            raise ValueError(
                f"2024 {esquema}: ΔGEH recalculado ({delta_calc:.4f}) diverge do publicado ({pub_delta['delta_geh']})"
            )
        reconciliados["delta_geh"] = delta_calc

    elif str(ano_base) == "2025":
        pub_esq = [
            r for r in metricas_publicadas
            if r.get("recorte") == "todos" and r.get("esquema") == esquema
        ]
        for mod in ("rede_exp", "euclid_c2"):
            preds = [float(r[f"vmda_{mod}"]) for r in postos_pareados]
            m = metricas_pontuais(preds, medidos)
            pub_rmse = float(next(r for r in pub_esq if r["modelo"] == mod and r["metrica"] == "rmse")["valor"])
            pub_mae = float(next(r for r in pub_esq if r["modelo"] == mod and r["metrica"] == "mae")["valor"])
            pub_me = float(next(r for r in pub_esq if r["modelo"] == mod and r["metrica"] == "me")["valor"])
            pub_pct = float(next(r for r in pub_esq if r["modelo"] == mod and r["metrica"] == "pct_geh_menor_5")["valor"])

            # Tolerância de 0.0001 (+ margem float) para 4 casas
            if abs(m["rmse"] - pub_rmse) > 0.0001 + 1e-6:
                raise ValueError(
                    f"2025 {esquema} {mod}: RMSE recalculado ({m['rmse']:.4f}) diverge do publicado ({pub_rmse:.4f})"
                )
            if abs(m["mae"] - pub_mae) > 0.0001 + 1e-6:
                raise ValueError(
                    f"2025 {esquema} {mod}: MAE recalculado ({m['mae']:.4f}) diverge do publicado ({pub_mae:.4f})"
                )
            if abs(m["me"] - pub_me) > 0.0001 + 1e-6:
                raise ValueError(
                    f"2025 {esquema} {mod}: ME recalculado ({m['me']:.4f}) diverge do publicado ({pub_me:.4f})"
                )
            if abs(m["pct_faixa_a"] - pub_pct) > 1e-4:
                raise ValueError(
                    f"2025 {esquema} {mod}: % faixa A recalculada ({m['pct_faixa_a']:.4f}) diverge do publicado ({pub_pct:.4f})"
                )
            reconciliados[mod] = m

        pub_delta = float(next(
            r for r in pub_esq
            if r["modelo"] == "rede_exp_vs_euclid_c2" and r["metrica"] == "delta_geh_medio"
        )["valor"])
        delta_calc = reconciliados["rede_exp"]["geh_medio"] - reconciliados["euclid_c2"]["geh_medio"]
        if abs(delta_calc - pub_delta) > 1e-4:
            raise ValueError(
                f"2025 {esquema}: ΔGEH recalculado ({delta_calc:.4f}) diverge do publicado ({pub_delta:.4f})"
            )
        reconciliados["delta_geh"] = delta_calc

    return reconciliados


def linhas_saida(
    ano_base: str,
    recorte: str,
    esquema: str,
    retransformacao: str,
    medidos: Sequence[float],
    preds_media_global: Sequence[float],
    preds_rede_exp: Sequence[float],
    preds_euclid_c2: Sequence[float],
    r_boot: int,
    semente: int,
) -> list[dict[str, Any]]:
    """Gera as 33 linhas de saída de um bloco ano × esquema × retransformação (Decisões 6 e 7).

    Ordem do bloco:
    - media_global (comparador=''): 8 métricas pontuais + calibracao_incerteza (nota=nao_aplicavel...)
    - rede_exp (comparador=''): 8 métricas pontuais
    - rede_exp (comparador='media_global'): 4 métricas de delta pareado
    - euclid_c2 (comparador=''): 8 métricas pontuais
    - euclid_c2 (comparador='media_global'): 4 métricas de delta pareado
    """
    from bin.kriging_benchmark_justo import leitura
    from bin.network_kriging_benchmark_2025 import delta_pareado_bootstrap

    n = len(medidos)
    linhas: list[dict[str, Any]] = []

    def _linha(
        modelo: str,
        comparador: str,
        metrica: str,
        valor: str,
        ic_inf: str = "",
        ic_sup: str = "",
        leit: str = "",
        r_b: str = "",
        sem: str = "",
        nota: str = "",
    ) -> dict[str, Any]:
        return {
            "ano_base": str(ano_base),
            "recorte": str(recorte),
            "esquema": str(esquema),
            "retransformacao": str(retransformacao),
            "modelo": str(modelo),
            "comparador": str(comparador),
            "metrica": str(metrica),
            "valor": str(valor),
            "ic_inf": str(ic_inf),
            "ic_sup": str(ic_sup),
            "leitura": str(leit),
            "n": str(n),
            "r_boot": str(r_b),
            "semente": str(sem),
            "nota": str(nota),
        }

    # 1. media_global
    m_base = metricas_pontuais(preds_media_global, medidos)
    linhas.append(_linha("media_global", "", "geh_medio", f"{m_base['geh_medio']:.4f}"))
    linhas.append(_linha("media_global", "", "pct_faixa_a", f"{m_base['pct_faixa_a']:.1f}"))
    linhas.append(_linha("media_global", "", "pct_faixa_b", f"{m_base['pct_faixa_b']:.1f}"))
    linhas.append(_linha("media_global", "", "pct_faixa_c", f"{m_base['pct_faixa_c']:.1f}"))
    linhas.append(_linha("media_global", "", "pct_faixa_d", f"{m_base['pct_faixa_d']:.1f}"))
    linhas.append(_linha("media_global", "", "rmse", f"{m_base['rmse']:.2f}"))
    linhas.append(_linha("media_global", "", "mae", f"{m_base['mae']:.2f}"))
    linhas.append(_linha("media_global", "", "me", f"{m_base['me']:.2f}"))
    linhas.append(_linha(
        "media_global", "", "calibracao_incerteza", "",
        nota="nao_aplicavel_sem_variancia_de_predicao"
    ))

    # 2. rede_exp
    m_re = metricas_pontuais(preds_rede_exp, medidos)
    linhas.append(_linha("rede_exp", "", "geh_medio", f"{m_re['geh_medio']:.4f}"))
    linhas.append(_linha("rede_exp", "", "pct_faixa_a", f"{m_re['pct_faixa_a']:.1f}"))
    linhas.append(_linha("rede_exp", "", "pct_faixa_b", f"{m_re['pct_faixa_b']:.1f}"))
    linhas.append(_linha("rede_exp", "", "pct_faixa_c", f"{m_re['pct_faixa_c']:.1f}"))
    linhas.append(_linha("rede_exp", "", "pct_faixa_d", f"{m_re['pct_faixa_d']:.1f}"))
    linhas.append(_linha("rede_exp", "", "rmse", f"{m_re['rmse']:.2f}"))
    linhas.append(_linha("rede_exp", "", "mae", f"{m_re['mae']:.2f}"))
    linhas.append(_linha("rede_exp", "", "me", f"{m_re['me']:.2f}"))

    boot_re = delta_pareado_bootstrap(
        medidos, preds_rede_exp, preds_media_global, r_boot=r_boot, semente=semente
    )
    leit_geh_re = leitura(n, boot_re.ic_inf_geh, boot_re.ic_sup_geh, "todos")
    leit_rmse_re = leitura(n, boot_re.ic_delta_rmse[0], boot_re.ic_delta_rmse[1], "todos")
    leit_mae_re = leitura(n, boot_re.ic_delta_mae[0], boot_re.ic_delta_mae[1], "todos")

    linhas.append(_linha(
        "rede_exp", "media_global", "delta_geh_medio",
        f"{boot_re.delta_geh_medio:.4f}",
        ic_inf=f"{boot_re.ic_inf_geh:.4f}",
        ic_sup=f"{boot_re.ic_sup_geh:.4f}",
        leit=leit_geh_re,
        r_b=str(r_boot),
        sem=str(semente),
    ))
    linhas.append(_linha(
        "rede_exp", "media_global", "delta_rmse",
        f"{boot_re.delta_rmse:.2f}",
        ic_inf=f"{boot_re.ic_delta_rmse[0]:.2f}",
        ic_sup=f"{boot_re.ic_delta_rmse[1]:.2f}",
        leit=leit_rmse_re,
        r_b=str(r_boot),
        sem=str(semente),
    ))
    linhas.append(_linha(
        "rede_exp", "media_global", "delta_mae",
        f"{boot_re.delta_mae:.2f}",
        ic_inf=f"{boot_re.ic_delta_mae[0]:.2f}",
        ic_sup=f"{boot_re.ic_delta_mae[1]:.2f}",
        leit=leit_mae_re,
        r_b=str(r_boot),
        sem=str(semente),
    ))
    linhas.append(_linha(
        "rede_exp", "media_global", "n_modelo_melhor_geh",
        str(int(boot_re.n_rede_melhor_geh)),
        r_b=str(r_boot),
        sem=str(semente),
    ))

    # 3. euclid_c2
    m_c2 = metricas_pontuais(preds_euclid_c2, medidos)
    linhas.append(_linha("euclid_c2", "", "geh_medio", f"{m_c2['geh_medio']:.4f}"))
    linhas.append(_linha("euclid_c2", "", "pct_faixa_a", f"{m_c2['pct_faixa_a']:.1f}"))
    linhas.append(_linha("euclid_c2", "", "pct_faixa_b", f"{m_c2['pct_faixa_b']:.1f}"))
    linhas.append(_linha("euclid_c2", "", "pct_faixa_c", f"{m_c2['pct_faixa_c']:.1f}"))
    linhas.append(_linha("euclid_c2", "", "pct_faixa_d", f"{m_c2['pct_faixa_d']:.1f}"))
    linhas.append(_linha("euclid_c2", "", "rmse", f"{m_c2['rmse']:.2f}"))
    linhas.append(_linha("euclid_c2", "", "mae", f"{m_c2['mae']:.2f}"))
    linhas.append(_linha("euclid_c2", "", "me", f"{m_c2['me']:.2f}"))

    boot_c2 = delta_pareado_bootstrap(
        medidos, preds_euclid_c2, preds_media_global, r_boot=r_boot, semente=semente
    )
    leit_geh_c2 = leitura(n, boot_c2.ic_inf_geh, boot_c2.ic_sup_geh, "todos")
    leit_rmse_c2 = leitura(n, boot_c2.ic_delta_rmse[0], boot_c2.ic_delta_rmse[1], "todos")
    leit_mae_c2 = leitura(n, boot_c2.ic_delta_mae[0], boot_c2.ic_delta_mae[1], "todos")

    linhas.append(_linha(
        "euclid_c2", "media_global", "delta_geh_medio",
        f"{boot_c2.delta_geh_medio:.4f}",
        ic_inf=f"{boot_c2.ic_inf_geh:.4f}",
        ic_sup=f"{boot_c2.ic_sup_geh:.4f}",
        leit=leit_geh_c2,
        r_b=str(r_boot),
        sem=str(semente),
    ))
    linhas.append(_linha(
        "euclid_c2", "media_global", "delta_rmse",
        f"{boot_c2.delta_rmse:.2f}",
        ic_inf=f"{boot_c2.ic_delta_rmse[0]:.2f}",
        ic_sup=f"{boot_c2.ic_delta_rmse[1]:.2f}",
        leit=leit_rmse_c2,
        r_b=str(r_boot),
        sem=str(semente),
    ))
    linhas.append(_linha(
        "euclid_c2", "media_global", "delta_mae",
        f"{boot_c2.delta_mae:.2f}",
        ic_inf=f"{boot_c2.ic_delta_mae[0]:.2f}",
        ic_sup=f"{boot_c2.ic_delta_mae[1]:.2f}",
        leit=leit_mae_c2,
        r_b=str(r_boot),
        sem=str(semente),
    ))
    linhas.append(_linha(
        "euclid_c2", "media_global", "n_modelo_melhor_geh",
        str(int(boot_c2.n_rede_melhor_geh)),
        r_b=str(r_boot),
        sem=str(semente),
    ))

    return linhas


# ---------------------------------------------------------------------------
# Execução completa com I/O
# ---------------------------------------------------------------------------

def obter_n_publicado(
    metricas_pub: Sequence[dict[str, Any]],
    ano_base: str,
    esquema: str,
) -> int:
    """Extrai o n publicado para o conjunto pareado (Decisão 4)."""
    if str(ano_base) == "2024":
        for r in metricas_pub:
            if (
                r.get("ano_base") == "2024"
                and r.get("recorte") == "principal_ge240"
                and r.get("tipo") == "continua"
                and r.get("bloco_oficial") == "todos"
                and r.get("esquema") == esquema
                and r.get("modelo") == "rede_exp"
                and r.get("comparador") == ""
            ):
                return int(r["n"])
    elif str(ano_base) == "2025":
        for r in metricas_pub:
            if (
                r.get("recorte") == "todos"
                and r.get("esquema") == esquema
                and r.get("modelo") == "rede_exp"
                and r.get("metrica") == "rmse"
            ):
                return int(r["n"])
    raise ValueError(
        f"Não foi possível extrair n publicado para ano_base={ano_base}, esquema={esquema}"
    )


def executar(
    caminho_benchmark_2024: pathlib.Path | None = None,
    caminho_metricas_2024: pathlib.Path | None = None,
    caminho_benchmark_2025: pathlib.Path | None = None,
    caminho_metricas_2025: pathlib.Path | None = None,
    saida_csv: pathlib.Path | None = None,
    saida_prov: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Executa o pipeline completo do baseline não espacial com I/O."""
    res_dir = pnct_resultados_dir()
    if caminho_benchmark_2024 is None:
        caminho_benchmark_2024 = res_dir / "kriging_benchmark_justo.csv"
    if caminho_metricas_2024 is None:
        caminho_metricas_2024 = res_dir / "kriging_benchmark_justo_metricas.csv"
    if caminho_benchmark_2025 is None:
        caminho_benchmark_2025 = RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"
    if caminho_metricas_2025 is None:
        caminho_metricas_2025 = RESULTADOS_DIR / "network_kriging_benchmark_2025_metricas.csv"
    if saida_csv is None:
        saida_csv = res_dir / "baseline_media_global.csv"
    if saida_prov is None:
        saida_prov = res_dir / "baseline_media_global.prov.json"

    import numpy as np
    from bin.kriging_benchmark_justo import (
        R_BOOT as R_BOOT_2024,
        SEMENTE as SEMENTE_2024,
    )
    from bin.network_kriging_benchmark_2025 import (
        R_BOOT as R_BOOT_2025,
        SEMENTE as SEMENTE_2025,
    )

    # 1. Conferir SHA256 das entradas contra .prov.json (Decisão 1)
    sha_b2024 = conferir_sha256_prov(caminho_benchmark_2024)
    sha_m2024 = conferir_sha256_prov(caminho_metricas_2024)
    sha_b2025 = conferir_sha256_prov(caminho_benchmark_2025)
    sha_m2025 = conferir_sha256_prov(caminho_metricas_2025)

    # 2. Ler os postos e métricas publicadas
    n_esperado_2024 = n_postos_funil("2024", "ramo_principal_ge240")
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

    # 3. Processar blocos e reconciliar
    esquemas = ("loocv", "bloco_corredor")
    retransformacoes = ("media_lognormal", "mediana")
    todas_linhas: list[dict[str, Any]] = []

    config_anos = [
        ("2024", "principal_ge240", postos_2024, pub_2024, R_BOOT_2024, SEMENTE_2024),
        ("2025", "todos", postos_2025, pub_2025, R_BOOT_2025, SEMENTE_2025),
    ]

    for ano_b, rec, postos_ano, pub_ano, r_boot_ano, semente_ano in config_anos:
        for esq in esquemas:
            postos_esq = [r for r in postos_ano if r["esquema"] == esq]
            n_pub = obter_n_publicado(pub_ano, ano_b, esq)
            pareados = conjunto_pareado(postos_esq, n_esperado=n_pub)

            # Reconciliação dura contra o publicado (Decisão 5)
            reconciliar_publicado(ano_b, esq, pareados, pub_ano)

            # Predição do baseline sobre todas as dobras (Decisões 2 e 3)
            preds_base_map = predizer_baseline(postos_esq, esq)

            medidos = [float(r["vmda_medido"]) for r in pareados]

            for ret in retransformacoes:
                preds_base = [preds_base_map[r["id_posto"]][ret] for r in pareados]
                col_re = "vmda_rede_exp" if ret == "media_lognormal" else "vmda_rede_exp_mediana"
                col_c2 = "vmda_euclid_c2" if ret == "media_lognormal" else "vmda_euclid_c2_mediana"
                preds_re = [float(r[col_re]) for r in pareados]
                preds_c2 = [float(r[col_c2]) for r in pareados]

                bloco_linhas = linhas_saida(
                    ano_base=ano_b,
                    recorte=rec,
                    esquema=esq,
                    retransformacao=ret,
                    medidos=medidos,
                    preds_media_global=preds_base,
                    preds_rede_exp=preds_re,
                    preds_euclid_c2=preds_c2,
                    r_boot=r_boot_ano,
                    semente=semente_ano,
                )
                todas_linhas.extend(bloco_linhas)

    if len(todas_linhas) != 264:
        raise ValueError(
            f"Guarda Decisão 6 violada: esperadas 264 linhas na saída, obtido {len(todas_linhas)}"
        )

    # 4. Gravação do CSV de saída
    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS_SAIDA, lineterminator="\n")
        w.writeheader()
        w.writerows(todas_linhas)

    sha_csv = calcular_sha256(saida_csv)

    # 5. Proveniência (.prov.json)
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
    }

    constantes = {
        "anos_base": ["2024", "2025"],
        "esquemas": list(esquemas),
        "retransformacoes": list(retransformacoes),
        "conjunto_pareado": "rede_exp_e_euclid_c2_validos",
        "r_boot_2024": R_BOOT_2024,
        "semente_2024": SEMENTE_2024,
        "r_boot_2025": R_BOOT_2025,
        "semente_2025": SEMENTE_2025,
        "n_2024_loocv": n_esperado_2024,
        "n_2024_bloco_corredor": n_esperado_2024,
        "n_2025_loocv": 32,
        "n_2025_bloco_corredor": 16,
    }
    versoes = {"numpy": np.__version__}

    prov = prov_resultado(
        caminho_csv=saida_csv,
        sha256_csv=sha_csv,
        n_linhas=len(todas_linhas),
        entradas=entradas,
        constantes=constantes,
        versoes=versoes,
        commit=commit,
        gerado_em=_timestamp_reaproveitado(saida_prov, sha_csv),
        script=SCRIPT,
    )
    saida_prov.write_text(
        json.dumps(prov, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "linhas": todas_linhas,
        "n_linhas": len(todas_linhas),
        "sha256": sha_csv,
        "prov": prov,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Gera o baseline não espacial (média global) para os benchmarks de 2024 e 2025."
    )
    parser.add_argument("--benchmark-2024", type=pathlib.Path, default=None)
    parser.add_argument("--metricas-2024", type=pathlib.Path, default=None)
    parser.add_argument("--saida-csv", type=pathlib.Path, default=None)
    parser.add_argument("--saida-prov", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    executar(
        caminho_benchmark_2024=args.benchmark_2024,
        caminho_metricas_2024=args.metricas_2024,
        saida_csv=args.saida_csv,
        saida_prov=args.saida_prov,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
