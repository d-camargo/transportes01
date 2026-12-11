"""Comparação metodológica entre linhagens legado e geometria_real do PNCT (Decisão 7).

Gera cinco artefatos auditáveis sob bases/pnct-vmda/resultados/geometria_real/:
1. comparacao_linhagens_funil.csv: degrau a degrau, por período e recorte, legado × novo.
2. comparacao_linhagens_metricas.csv: período × esquema × retransformação × modelo, n,
   RMSE, MAE, ME, MAPE, GEH mediano e médio, % Faixa A, cobertura, legado × novo.
3. comparacao_linhagens_contrastes.csv: cada contraste, estimativa, IC e leitura,
   legado × novo, com coluna leitura_mudou.
4. comparacao_mesmos_postos.csv: métricas nos mesmos postos do recorte legado,
   treinados na amostra nova. Separa o efeito da composição do efeito de mais
   dados de treino. É descritivo.
5. postos_incluidos.csv: cada posto novo, BR, UF, dias, VMDa medido, VMDa oficial,
   snap legado e snap real, sem filtro por concordância.

Módulo topo stdlib-only.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import pathlib
import statistics
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PNCT_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda"
RESULTADOS_LEGADO: pathlib.Path = PNCT_DIR / "resultados"
RESULTADOS_NOVO: pathlib.Path = PNCT_DIR / "resultados" / "geometria_real"

PERIODOS: tuple[str, ...] = ("2024", "2025_nt")
ESQUEMAS: tuple[str, ...] = ("loocv", "bloco_corredor")
RETRANSFORMACOES: tuple[str, ...] = ("media_lognormal", "mediana")
MODELOS: tuple[str, ...] = ("media_global", "rede_exp", "euclid_c2", "euclid_exp")
RECORTE_PRINCIPAL: str = "principal_ge240"

# Colunas dos 5 artefatos da Decisão 7
COLUNAS_FUNIL: list[str] = [
    "ano_base",
    "tipo",
    "ordem",
    "etapa",
    "regra",
    "aplicado_sobre",
    "n_postos_legado",
    "n_postos_novo",
    "delta_postos",
    "n_links_legado",
    "n_links_novo",
    "delta_links",
    "n_br_legado",
    "n_br_novo",
    "delta_br",
]

COLUNAS_METRICAS: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "n_legado",
    "rmse_legado",
    "mae_legado",
    "me_legado",
    "mape_legado",
    "geh_mediano_legado",
    "geh_medio_legado",
    "pct_faixa_a_legado",
    "cobertura_legado",
    "n_novo",
    "rmse_novo",
    "mae_novo",
    "me_novo",
    "mape_novo",
    "geh_mediano_novo",
    "geh_medio_novo",
    "pct_faixa_a_novo",
    "cobertura_novo",
    "delta_rmse",
    "delta_mae",
    "delta_me",
    "delta_mape",
    "delta_geh_mediano",
    "delta_geh_medio",
    "delta_pct_faixa_a",
]

COLUNAS_CONTRASTES: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "comparador",
    "metrica",
    "estimativa_legado",
    "ic_inf_legado",
    "ic_sup_legado",
    "leitura_legado",
    "estimativa_novo",
    "ic_inf_novo",
    "ic_sup_novo",
    "leitura_novo",
    "leitura_mudou",
    "n_legado",
    "n_novo",
]

COLUNAS_MESMOS_POSTOS: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "n",
    "media_vmda_medido",
    "geh_medio",
    "geh_mediano",
    "rmse",
    "mae",
    "me",
    "mape",
    "pct_faixa_a",
    "cobertura",
    "n_legado",
    "rmse_legado",
    "mae_legado",
    "me_legado",
    "mape_legado",
    "geh_mediano_legado",
    "geh_medio_legado",
    "pct_faixa_a_legado",
    "cobertura_legado",
    "delta_rmse",
    "delta_mae",
    "delta_geh_medio",
]

COLUNAS_POSTOS_INCLUIDOS: list[str] = [
    "ano_base",
    "id_posto",
    "id_pnct",
    "br",
    "uf",
    "dias",
    "vmda_medido",
    "vmda_oficial",
    "snap_legado_m",
    "snap_real_m",
]


# ---------------------------------------------------------------------------
# Funções de suporte estatístico e proveniência (stdlib-only)
# ---------------------------------------------------------------------------

def calcular_sha256(caminho: pathlib.Path) -> str:
    """Calcula hash SHA-256 de arquivo em disco."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(65536), b""):
            h.update(bloco)
    return h.hexdigest()


def obter_git_commit(cwd: pathlib.Path) -> str:
    """Obtém o hash SHA-1 do commit HEAD atual."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "desconhecido"


def calcular_leitura_mudou(leitura_legado: str | None, leitura_novo: str | None) -> int:
    """Indica se a leitura qualitativa de veredito mudou entre as linhagens (Decisão 7)."""
    leg = (leitura_legado or "").strip()
    nov = (leitura_novo or "").strip()
    if not leg and not nov:
        return 0
    return 1 if leg != nov else 0


def calcular_geh(pred: float, med: float) -> float:
    """Calcula estatística GEH para um par predito/medido."""
    soma = pred + med
    if soma <= 0.0:
        return 0.0
    diff = pred - med
    return math.sqrt(2.0 * (diff * diff) / soma)


def calcular_metricas_bloco(
    preds: Sequence[float],
    medidos: Sequence[float],
    z_scores: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    """Calcula as métricas descritivas completas para uma série de predições e observações."""
    n = len(preds)
    if n == 0:
        raise ValueError("Conjunto vazio para cálculo de métricas")
    if len(medidos) != n:
        raise ValueError(f"Tamanhos divergentes: len(preds)={n} != len(medidos)={len(medidos)}")

    errs = [float(p) - float(m) for p, m in zip(preds, medidos)]
    abs_errs = [abs(e) for e in errs]
    sq_errs = [e * e for e in errs]

    rmse = math.sqrt(sum(sq_errs) / n)
    mae = sum(abs_errs) / n
    me = sum(errs) / n

    # MAPE
    for m in medidos:
        if m <= 0.0:
            raise ValueError(f"vmda_medido <= 0 ({m}) impede cálculo de MAPE")
    mape = (100.0 / n) * sum(abs(p - m) / m for p, m in zip(preds, medidos))

    gehs = [calcular_geh(float(p), float(m)) for p, m in zip(preds, medidos)]
    geh_medio = sum(gehs) / n
    geh_mediano = statistics.median(gehs)
    pct_faixa_a = (100.0 / n) * sum(1 for g in gehs if g < 5.0)
    media_vmda = sum(medidos) / n

    cobertura_str = ""
    if z_scores is not None and len(z_scores) == n:
        z_validos = [z for z in z_scores if z is not None]
        if len(z_validos) == n:
            cob_count = sum(1 for z in z_validos if abs(z) <= 1.960)
            cobertura_str = f"{(100.0 * cob_count / n):.1f}"

    return {
        "n": n,
        "media_vmda_medido": f"{media_vmda:.2f}",
        "geh_medio": f"{geh_medio:.4f}",
        "geh_mediano": f"{geh_mediano:.4f}",
        "rmse": f"{rmse:.2f}",
        "mae": f"{mae:.2f}",
        "me": f"{me:.2f}",
        "mape": f"{mape:.2f}",
        "pct_faixa_a": f"{pct_faixa_a:.1f}",
        "cobertura": cobertura_str,
    }


def gravar_csv_e_prov(
    caminho_csv: pathlib.Path,
    colunas: list[str],
    linhas: list[dict[str, Any]],
    entradas: dict[str, dict[str, str]],
    constantes: dict[str, Any],
) -> None:
    """Grava o CSV e seu respectivo .prov.json de forma atômica."""
    caminho_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = caminho_csv.with_suffix(caminho_csv.suffix + ".tmp")
    with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=colunas)
        writer.writeheader()
        for r in linhas:
            writer.writerow({k: r.get(k, "") for k in colunas})
    os.replace(tmp_csv, caminho_csv)

    sha_csv = calcular_sha256(caminho_csv)
    prov = {
        "script": "bin/pnct_comparacao_linhagens.py",
        "gerado_em": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "commit": obter_git_commit(ROOT),
        "entradas": entradas,
        "constantes": constantes,
        "versoes": {
            "python": sys.version.split()[0],
        },
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas),
    }

    caminho_prov = caminho_csv.with_suffix(".prov.json")
    tmp_prov = caminho_prov.with_suffix(caminho_prov.suffix + ".tmp")
    with open(tmp_prov, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_prov, caminho_prov)


# ---------------------------------------------------------------------------
# 1. comparacao_linhagens_funil.csv
# ---------------------------------------------------------------------------

def gerar_comparacao_funil(
    dir_legado: pathlib.Path = RESULTADOS_LEGADO,
    dir_novo: pathlib.Path = RESULTADOS_NOVO,
) -> list[dict[str, Any]]:
    """Gera comparação degrau a degrau do funil legado contra novo (Decisão 7)."""
    p_leg = dir_legado / "kriging_benchmark_justo_funil.csv"
    p_nov = dir_novo / "kriging_benchmark_justo_funil.csv"

    with open(p_leg, encoding="utf-8") as f:
        linhas_leg = list(csv.DictReader(f))
    with open(p_nov, encoding="utf-8") as f:
        linhas_nov = list(csv.DictReader(f))

    mapa_nov = {
        (r["ano_base"], int(r["ordem"]), r["etapa"]): r
        for r in linhas_nov
    }

    resultado: list[dict[str, Any]] = []
    for r_leg in linhas_leg:
        chave = (r_leg["ano_base"], int(r_leg["ordem"]), r_leg["etapa"])
        if chave not in mapa_nov:
            raise KeyError(f"Etapa {chave} não encontrada no funil novo")
        r_nov = mapa_nov[chave]

        np_leg = int(r_leg["n_postos"])
        np_nov = int(r_nov["n_postos"])
        nl_leg = int(r_leg["n_links"])
        nl_nov = int(r_nov["n_links"])
        nbr_leg = int(r_leg["n_br"])
        nbr_nov = int(r_nov["n_br"])

        resultado.append({
            "ano_base": r_leg["ano_base"],
            "tipo": r_leg.get("tipo", "continua"),
            "ordem": int(r_leg["ordem"]),
            "etapa": r_leg["etapa"],
            "regra": r_leg.get("regra", ""),
            "aplicado_sobre": r_leg.get("aplicado_sobre", ""),
            "n_postos_legado": np_leg,
            "n_postos_novo": np_nov,
            "delta_postos": np_nov - np_leg,
            "n_links_legado": nl_leg,
            "n_links_novo": nl_nov,
            "delta_links": nl_nov - nl_leg,
            "n_br_legado": nbr_leg,
            "n_br_novo": nbr_nov,
            "delta_br": nbr_nov - nbr_leg,
        })

    resultado.sort(key=lambda r: (r["ano_base"], r["ordem"]))
    return resultado


# ---------------------------------------------------------------------------
# 2. comparacao_linhagens_metricas.csv
# ---------------------------------------------------------------------------

def extrair_predicoes_e_metricas(
    linhas_kriging: Sequence[dict[str, Any]],
    ano_base: str,
    esquema: str,
    recorte: str,
    retransformacao: str,
    modelo: str,
    predicoes_baseline_cache: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Extrai predições para uma configuração de modelo e calcula métricas completas."""
    postos = [
        r for r in linhas_kriging
        if r["ano_base"] == ano_base and r["esquema"] == esquema and r["recorte"] == recorte
    ]
    if not postos:
        raise ValueError(f"Nenhum posto encontrado para {ano_base} {esquema} {recorte}")

    medidos = [float(p["vmda_medido"]) for p in postos]

    if modelo == "media_global":
        if predicoes_baseline_cache is None:
            from bin.baseline_media_global import predizer_baseline
            predicoes_baseline_cache = predizer_baseline(postos, esquema)  # type: ignore

        preds = [predicoes_baseline_cache[str(p["id_posto"])][retransformacao] for p in postos]
        z_scores = None
    else:
        col_v = f"vmda_{modelo}" if retransformacao == "media_lognormal" else f"vmda_{modelo}_mediana"
        col_z = f"z_{modelo}"
        preds = [float(p[col_v]) for p in postos]
        z_scores = [float(p[col_z]) if p.get(col_z) not in (None, "") else None for p in postos]

    return calcular_metricas_bloco(preds, medidos, z_scores)


def gerar_comparacao_metricas(
    dir_legado: pathlib.Path = RESULTADOS_LEGADO,
    dir_novo: pathlib.Path = RESULTADOS_NOVO,
    periodos: Sequence[str] = PERIODOS,
    esquemas: Sequence[str] = ESQUEMAS,
    retransformacoes: Sequence[str] = RETRANSFORMACOES,
    modelos: Sequence[str] = MODELOS,
    recorte: str = RECORTE_PRINCIPAL,
) -> list[dict[str, Any]]:
    """Gera comparação período × esquema × retransformação × modelo (Decisão 7)."""
    p_krig_leg = dir_legado / "kriging_benchmark_justo.csv"
    p_krig_nov = dir_novo / "kriging_benchmark_justo.csv"

    with open(p_krig_leg, encoding="utf-8") as f:
        linhas_krig_leg = list(csv.DictReader(f))
    with open(p_krig_nov, encoding="utf-8") as f:
        linhas_krig_nov = list(csv.DictReader(f))

    from bin.baseline_media_global import predizer_baseline

    linhas_saida: list[dict[str, Any]] = []

    for ano in periodos:
        for esq in esquemas:
            postos_leg = [
                r for r in linhas_krig_leg
                if r["ano_base"] == ano and r["esquema"] == esq and r["recorte"] == recorte
            ]
            postos_nov = [
                r for r in linhas_krig_nov
                if r["ano_base"] == ano and r["esquema"] == esq and r["recorte"] == recorte
            ]

            base_cache_leg = predizer_baseline(postos_leg, esq)
            base_cache_nov = predizer_baseline(postos_nov, esq)

            for ret in retransformacoes:
                for mod in modelos:
                    m_leg = extrair_predicoes_e_metricas(
                        linhas_krig_leg, ano, esq, recorte, ret, mod, base_cache_leg
                    )
                    m_nov = extrair_predicoes_e_metricas(
                        linhas_krig_nov, ano, esq, recorte, ret, mod, base_cache_nov
                    )

                    d_rmse = float(m_nov["rmse"]) - float(m_leg["rmse"])
                    d_mae = float(m_nov["mae"]) - float(m_leg["mae"])
                    d_me = float(m_nov["me"]) - float(m_leg["me"])
                    d_mape = float(m_nov["mape"]) - float(m_leg["mape"])
                    d_gmed = float(m_nov["geh_mediano"]) - float(m_leg["geh_mediano"])
                    d_gavg = float(m_nov["geh_medio"]) - float(m_leg["geh_medio"])
                    d_fa = float(m_nov["pct_faixa_a"]) - float(m_leg["pct_faixa_a"])

                    linhas_saida.append({
                        "ano_base": ano,
                        "recorte": recorte,
                        "esquema": esq,
                        "retransformacao": ret,
                        "modelo": mod,
                        "n_legado": m_leg["n"],
                        "rmse_legado": m_leg["rmse"],
                        "mae_legado": m_leg["mae"],
                        "me_legado": m_leg["me"],
                        "mape_legado": m_leg["mape"],
                        "geh_mediano_legado": m_leg["geh_mediano"],
                        "geh_medio_legado": m_leg["geh_medio"],
                        "pct_faixa_a_legado": m_leg["pct_faixa_a"],
                        "cobertura_legado": m_leg["cobertura"],
                        "n_novo": m_nov["n"],
                        "rmse_novo": m_nov["rmse"],
                        "mae_novo": m_nov["mae"],
                        "me_novo": m_nov["me"],
                        "mape_novo": m_nov["mape"],
                        "geh_mediano_novo": m_nov["geh_mediano"],
                        "geh_medio_novo": m_nov["geh_medio"],
                        "pct_faixa_a_novo": m_nov["pct_faixa_a"],
                        "cobertura_novo": m_nov["cobertura"],
                        "delta_rmse": f"{d_rmse:.2f}",
                        "delta_mae": f"{d_mae:.2f}",
                        "delta_me": f"{d_me:.2f}",
                        "delta_mape": f"{d_mape:.2f}",
                        "delta_geh_mediano": f"{d_gmed:.4f}",
                        "delta_geh_medio": f"{d_gavg:.4f}",
                        "delta_pct_faixa_a": f"{d_fa:.1f}",
                    })

    linhas_saida.sort(key=lambda r: (r["ano_base"], r["esquema"], r["retransformacao"], r["modelo"]))
    return linhas_saida


# ---------------------------------------------------------------------------
# 3. comparacao_linhagens_contrastes.csv
# ---------------------------------------------------------------------------

def gerar_comparacao_contrastes(
    dir_legado: pathlib.Path = RESULTADOS_LEGADO,
    dir_novo: pathlib.Path = RESULTADOS_NOVO,
    recorte: str = RECORTE_PRINCIPAL,
) -> list[dict[str, Any]]:
    """Gera confrontos pareados com IC e leitura entre linhagens (Decisão 7)."""
    linhas_saida: list[dict[str, Any]] = []

    # 1. Contrastes do Kriging Justo (rede_exp vs euclid_c2 / euclid_exp)
    p_met_leg = dir_legado / "kriging_benchmark_justo_metricas.csv"
    p_met_nov = dir_novo / "kriging_benchmark_justo_metricas.csv"

    with open(p_met_leg, encoding="utf-8") as f:
        met_leg = [r for r in csv.DictReader(f) if r.get("comparador") and r.get("recorte") == recorte]
    with open(p_met_nov, encoding="utf-8") as f:
        met_nov = [r for r in csv.DictReader(f) if r.get("comparador") and r.get("recorte") == recorte]

    mapa_met_nov = {
        (r["ano_base"], r["esquema"], r.get("bloco_oficial", "todos"), r["modelo"], r["comparador"]): r
        for r in met_nov
    }

    for r_l in met_leg:
        # Apenas bloco 'todos' para a comparação primária não redundante
        bloco = r_l.get("bloco_oficial", "todos")
        if bloco != "todos":
            continue
        chave = (r_l["ano_base"], r_l["esquema"], bloco, r_l["modelo"], r_l["comparador"])
        if chave in mapa_met_nov:
            r_n = mapa_met_nov[chave]
            mudou = calcular_leitura_mudou(r_l.get("leitura"), r_n.get("leitura"))
            linhas_saida.append({
                "ano_base": r_l["ano_base"],
                "recorte": recorte,
                "esquema": r_l["esquema"],
                "retransformacao": "media_lognormal",
                "modelo": r_l["modelo"],
                "comparador": r_l["comparador"],
                "metrica": "delta_geh",
                "estimativa_legado": r_l.get("delta_geh", ""),
                "ic_inf_legado": r_l.get("ic_inf", ""),
                "ic_sup_legado": r_l.get("ic_sup", ""),
                "leitura_legado": r_l.get("leitura", ""),
                "estimativa_novo": r_n.get("delta_geh", ""),
                "ic_inf_novo": r_n.get("ic_inf", ""),
                "ic_sup_novo": r_n.get("ic_sup", ""),
                "leitura_novo": r_n.get("leitura", ""),
                "leitura_mudou": mudou,
                "n_legado": int(r_l["n"]),
                "n_novo": int(r_n["n"]),
            })

    # 2. Contrastes da Avaliação 2025 Principal (papel='principal')
    p_av_leg = dir_legado / "avaliacao_2025_principal_contrastes.csv"
    p_av_nov = dir_novo / "avaliacao_2025_principal_contrastes.csv"

    if p_av_leg.exists() and p_av_nov.exists():
        with open(p_av_leg, encoding="utf-8") as f:
            av_leg = [r for r in csv.DictReader(f) if r.get("papel") == "principal"]
        with open(p_av_nov, encoding="utf-8") as f:
            av_nov = [r for r in csv.DictReader(f) if r.get("papel") == "principal"]

        mapa_av_nov = {
            (
                r["ano_base"],
                r["esquema"],
                r["retransformacao"],
                r["modelo"],
                r["comparador"],
                r["metrica"],
            ): r
            for r in av_nov
        }

        for r_l in av_leg:
            chave_av = (
                r_l["ano_base"],
                r_l["esquema"],
                r_l["retransformacao"],
                r_l["modelo"],
                r_l["comparador"],
                r_l["metrica"],
            )
            if chave_av in mapa_av_nov:
                r_n = mapa_av_nov[chave_av]
                mudou = calcular_leitura_mudou(r_l.get("leitura"), r_n.get("leitura"))
                linhas_saida.append({
                    "ano_base": r_l["ano_base"],
                    "recorte": recorte,
                    "esquema": r_l["esquema"],
                    "retransformacao": r_l["retransformacao"],
                    "modelo": r_l["modelo"],
                    "comparador": r_l["comparador"],
                    "metrica": r_l["metrica"],
                    "estimativa_legado": r_l.get("estimativa", ""),
                    "ic_inf_legado": r_l.get("ic_inf", ""),
                    "ic_sup_legado": r_l.get("ic_sup", ""),
                    "leitura_legado": r_l.get("leitura", ""),
                    "estimativa_novo": r_n.get("estimativa", ""),
                    "ic_inf_novo": r_n.get("ic_inf", ""),
                    "ic_sup_novo": r_n.get("ic_sup", ""),
                    "leitura_novo": r_n.get("leitura", ""),
                    "leitura_mudou": mudou,
                    "n_legado": int(r_l["n"]),
                    "n_novo": int(r_n["n"]),
                })

    # 3. Contrastes de 2024 do baseline_media_global.csv
    p_bg_leg = dir_legado / "baseline_media_global.csv"
    p_bg_nov = dir_novo / "baseline_media_global.csv"

    if p_bg_leg.exists() and p_bg_nov.exists():
        with open(p_bg_leg, encoding="utf-8") as f:
            bg_leg = [
                r for r in csv.DictReader(f)
                if r.get("ano_base") == "2024" and r.get("comparador") == "media_global" and r.get("recorte") == recorte
            ]
        with open(p_bg_nov, encoding="utf-8") as f:
            bg_nov = [
                r for r in csv.DictReader(f)
                if r.get("ano_base") == "2024" and r.get("comparador") == "media_global" and r.get("recorte") == recorte
            ]

        mapa_bg_nov = {
            (
                r["ano_base"],
                r["esquema"],
                r["retransformacao"],
                r["modelo"],
                r["comparador"],
                r["metrica"],
            ): r
            for r in bg_nov
        }

        for r_l in bg_leg:
            chave_bg = (
                r_l["ano_base"],
                r_l["esquema"],
                r_l["retransformacao"],
                r_l["modelo"],
                r_l["comparador"],
                r_l["metrica"],
            )
            if chave_bg in mapa_bg_nov:
                r_n = mapa_bg_nov[chave_bg]
                mudou = calcular_leitura_mudou(r_l.get("leitura"), r_n.get("leitura"))
                linhas_saida.append({
                    "ano_base": r_l["ano_base"],
                    "recorte": recorte,
                    "esquema": r_l["esquema"],
                    "retransformacao": r_l["retransformacao"],
                    "modelo": r_l["modelo"],
                    "comparador": r_l["comparador"],
                    "metrica": r_l["metrica"],
                    "estimativa_legado": r_l.get("valor", ""),
                    "ic_inf_legado": r_l.get("ic_inf", ""),
                    "ic_sup_legado": r_l.get("ic_sup", ""),
                    "leitura_legado": r_l.get("leitura", ""),
                    "estimativa_novo": r_n.get("valor", ""),
                    "ic_inf_novo": r_n.get("ic_inf", ""),
                    "ic_sup_novo": r_n.get("ic_sup", ""),
                    "leitura_novo": r_n.get("leitura", ""),
                    "leitura_mudou": mudou,
                    "n_legado": int(r_l["n"]),
                    "n_novo": int(r_n["n"]),
                })

    linhas_saida.sort(key=lambda r: (
        r["ano_base"],
        r["esquema"],
        r["retransformacao"],
        r["modelo"],
        r["comparador"],
        r["metrica"],
    ))
    return linhas_saida


# ---------------------------------------------------------------------------
# 4. comparacao_mesmos_postos.csv
# ---------------------------------------------------------------------------

def calcular_metricas_mesmos_postos(
    linhas_kriging_legado: Sequence[dict[str, Any]],
    linhas_kriging_novo: Sequence[dict[str, Any]],
    ano_base: str,
    esquema: str,
    recorte: str,
    retransformacao: str,
    modelo: str,
    predicoes_baseline_cache_novo: dict[str, dict[str, float]] | None = None,
    predicoes_baseline_cache_legado: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Calcula métricas estritamente nos postos do legado, treinados na amostra nova (Decisão 7).

    Guarda metodológica essencial:
    - O subconjunto de avaliação é estritamente o conjunto de postos legados (n=60 em 2024, n=62 em 2025_nt).
    - As predições vêm do modelo treinado sobre a amostra expandida completa da linhagem nova.
    - O posto alvo NÃO participa de seu próprio conjunto de treino (garantia out-of-sample).
    """
    postos_leg = [
        r for r in linhas_kriging_legado
        if r["ano_base"] == ano_base and r["esquema"] == esquema and r["recorte"] == recorte
    ]
    ids_legados = {r["id_posto"] for r in postos_leg}
    n_leg = len(ids_legados)
    if n_leg == 0:
        raise ValueError(f"Nenhum posto legado encontrado para {ano_base} {esquema} {recorte}")

    postos_nov_todos = [
        r for r in linhas_kriging_novo
        if r["ano_base"] == ano_base and r["esquema"] == esquema and r["recorte"] == recorte
    ]

    # Filtra estritamente os postos legados dentro da predição nova
    postos_nov_mesmos = [p for p in postos_nov_todos if p["id_posto"] in ids_legados]
    if len(postos_nov_mesmos) != n_leg:
        raise ValueError(
            f"Nem todos os {n_leg} postos legados foram encontrados na linhagem nova "
            f"(encontrados {len(postos_nov_mesmos)})"
        )

    # 1. Métricas da linhagem legado (referência descritiva)
    m_leg = extrair_predicoes_e_metricas(
        linhas_kriging_legado, ano_base, esquema, recorte, retransformacao, modelo, predicoes_baseline_cache_legado
    )

    # 2. Métricas nos mesmos postos sob o modelo treinado na nova amostra
    medidos = [float(p["vmda_medido"]) for p in postos_nov_mesmos]

    if modelo == "media_global":
        if predicoes_baseline_cache_novo is None:
            from bin.baseline_media_global import predizer_baseline
            predicoes_baseline_cache_novo = predizer_baseline(postos_nov_todos, esquema)  # type: ignore

        preds = [predicoes_baseline_cache_novo[str(p["id_posto"])][retransformacao] for p in postos_nov_mesmos]
        z_scores = None
    else:
        col_v = f"vmda_{modelo}" if retransformacao == "media_lognormal" else f"vmda_{modelo}_mediana"
        col_z = f"z_{modelo}"
        preds = [float(p[col_v]) for p in postos_nov_mesmos]
        z_scores = [float(p[col_z]) if p.get(col_z) not in (None, "") else None for p in postos_nov_mesmos]

    m_mesmos = calcular_metricas_bloco(preds, medidos, z_scores)

    d_rmse = float(m_mesmos["rmse"]) - float(m_leg["rmse"])
    d_mae = float(m_mesmos["mae"]) - float(m_leg["mae"])
    d_gavg = float(m_mesmos["geh_medio"]) - float(m_leg["geh_medio"])

    return {
        "ano_base": ano_base,
        "recorte": recorte,
        "esquema": esquema,
        "retransformacao": retransformacao,
        "modelo": modelo,
        "n": m_mesmos["n"],
        "media_vmda_medido": m_mesmos["media_vmda_medido"],
        "geh_medio": m_mesmos["geh_medio"],
        "geh_mediano": m_mesmos["geh_mediano"],
        "rmse": m_mesmos["rmse"],
        "mae": m_mesmos["mae"],
        "me": m_mesmos["me"],
        "mape": m_mesmos["mape"],
        "pct_faixa_a": m_mesmos["pct_faixa_a"],
        "cobertura": m_mesmos["cobertura"],
        "n_legado": m_leg["n"],
        "rmse_legado": m_leg["rmse"],
        "mae_legado": m_leg["mae"],
        "me_legado": m_leg["me"],
        "mape_legado": m_leg["mape"],
        "geh_mediano_legado": m_leg["geh_mediano"],
        "geh_medio_legado": m_leg["geh_medio"],
        "pct_faixa_a_legado": m_leg["pct_faixa_a"],
        "cobertura_legado": m_leg["cobertura"],
        "delta_rmse": f"{d_rmse:.2f}",
        "delta_mae": f"{d_mae:.2f}",
        "delta_geh_medio": f"{d_gavg:.4f}",
    }


def gerar_comparacao_mesmos_postos(
    dir_legado: pathlib.Path = RESULTADOS_LEGADO,
    dir_novo: pathlib.Path = RESULTADOS_NOVO,
    periodos: Sequence[str] = PERIODOS,
    esquemas: Sequence[str] = ESQUEMAS,
    retransformacoes: Sequence[str] = RETRANSFORMACOES,
    modelos: Sequence[str] = MODELOS,
    recorte: str = RECORTE_PRINCIPAL,
) -> list[dict[str, Any]]:
    """Gera o arquivo descritivo de mesmos postos treinados na amostra nova (Decisão 7)."""
    p_krig_leg = dir_legado / "kriging_benchmark_justo.csv"
    p_krig_nov = dir_novo / "kriging_benchmark_justo.csv"

    with open(p_krig_leg, encoding="utf-8") as f:
        linhas_krig_leg = list(csv.DictReader(f))
    with open(p_krig_nov, encoding="utf-8") as f:
        linhas_krig_nov = list(csv.DictReader(f))

    from bin.baseline_media_global import predizer_baseline

    linhas_saida: list[dict[str, Any]] = []

    for ano in periodos:
        for esq in esquemas:
            postos_leg = [
                r for r in linhas_krig_leg
                if r["ano_base"] == ano and r["esquema"] == esq and r["recorte"] == recorte
            ]
            postos_nov = [
                r for r in linhas_krig_nov
                if r["ano_base"] == ano and r["esquema"] == esq and r["recorte"] == recorte
            ]

            base_cache_leg = predizer_baseline(postos_leg, esq)
            base_cache_nov = predizer_baseline(postos_nov, esq)

            for ret in retransformacoes:
                for mod in modelos:
                    r = calcular_metricas_mesmos_postos(
                        linhas_krig_leg,
                        linhas_krig_nov,
                        ano,
                        esq,
                        recorte,
                        ret,
                        mod,
                        base_cache_nov,
                        base_cache_leg,
                    )
                    linhas_saida.append(r)

    linhas_saida.sort(key=lambda r: (r["ano_base"], r["esquema"], r["retransformacao"], r["modelo"]))
    return linhas_saida


# ---------------------------------------------------------------------------
# 5. postos_incluidos.csv
# ---------------------------------------------------------------------------

def obter_snap_map(
    cache_snaps: dict[str, tuple[float, float]] | None = None,
) -> dict[str, tuple[float, float]]:
    """Calcula (snap_legado_m, snap_real_m) para os postos usando o grafo SNV."""
    if cache_snaps is not None:
        return cache_snaps

    import pyogrio
    import pyproj
    from bin.network_kriging_preteste import (
        deduplicar,
        montar_grafo,
        projetar_pontos,
        projetar_pontos_geometria_real,
    )

    snv_geojson = ROOT / "raw" / "geo-referencia" / "dnit_snv_corredores_202507a.geojson"
    if not snv_geojson.exists():
        raise FileNotFoundError(f"GeoJSON do SNV não encontrado: {snv_geojson}")

    gdf = pyogrio.read_dataframe(snv_geojson).to_crs(epsg=5880)
    feicoes = [row.to_dict() for _, row in gdf.iterrows()]
    mantidas, _ = deduplicar(feicoes, tol_superposicao=1.0, frac_superposicao=0.90)
    grafo = montar_grafo(mantidas, tol_folga=50.0, grade_noding=1.0)

    casamento_csv = ROOT / "bases" / "pnct-vmda" / "resultados" / "pnct_postos_casamento.csv"
    with open(casamento_csv, encoding="utf-8") as f:
        linhas_casamento = list(csv.DictReader(f))

    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5880", always_xy=True)
    postos_unicos_proj: dict[str, dict[str, Any]] = {}
    for r in linhas_casamento:
        pid = r["id_posto"]
        if pid not in postos_unicos_proj:
            lon_f = float(r["lon"])
            lat_f = float(r["lat"])
            x_m, y_m = transformer.transform(lon_f, lat_f)
            postos_unicos_proj[pid] = {
                "id_posto": pid,
                "br": r.get("br", ""),
                "x": float(x_m),
                "y": float(y_m),
            }

    pts = list(postos_unicos_proj.values())
    res_leg = projetar_pontos(grafo, pts)
    res_real = projetar_pontos_geometria_real(grafo, pts)

    map_leg = {p.id_posto: float(p.dist_snap_rede_m) for p in res_leg.postos}
    map_real = {p.id_posto: float(p.dist_snap_rede_m) for p in res_real.postos}

    return {pid: (map_leg[pid], map_real[pid]) for pid in postos_unicos_proj}


def gerar_postos_incluidos(
    dir_legado: pathlib.Path = RESULTADOS_LEGADO,
    dir_novo: pathlib.Path = RESULTADOS_NOVO,
    snap_map: dict[str, tuple[float, float]] | None = None,
    periodos: Sequence[str] = PERIODOS,
    recorte: str = RECORTE_PRINCIPAL,
) -> list[dict[str, Any]]:
    """Identifica cada posto novo do recorte principal com snap legado e real (Decisão 7)."""
    p_krig_leg = dir_legado / "kriging_benchmark_justo.csv"
    p_krig_nov = dir_novo / "kriging_benchmark_justo.csv"
    p_medido = dir_legado / "kriging_benchmark_justo_medido.csv"

    with open(p_krig_leg, encoding="utf-8") as f:
        linhas_krig_leg = list(csv.DictReader(f))
    with open(p_krig_nov, encoding="utf-8") as f:
        linhas_krig_nov = list(csv.DictReader(f))

    mapa_medido: dict[tuple[str, str], dict[str, Any]] = {}
    if p_medido.exists():
        with open(p_medido, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                mapa_medido[(r["id_posto"], r["ano_base"])] = r

    if snap_map is None:
        try:
            snap_map = obter_snap_map()
        except Exception:
            snap_map = {}

    linhas_saida: list[dict[str, Any]] = []

    for ano in periodos:
        leg_ids = {
            r["id_posto"] for r in linhas_krig_leg
            if r["ano_base"] == ano and r["esquema"] == "loocv" and r["recorte"] == recorte
        }
        nov_dict = {
            r["id_posto"]: r for r in linhas_krig_nov
            if r["ano_base"] == ano and r["esquema"] == "loocv" and r["recorte"] == recorte
        }

        novos_ids = set(nov_dict.keys()) - leg_ids

        for pid in novos_ids:
            row = nov_dict[pid]
            m_info = mapa_medido.get((pid, ano), {})

            if ano == "2024":
                dias_val = m_info.get("dias_ficha") or m_info.get("dias_vmdm_civil") or "0"
            else:
                dias_val = m_info.get("dias_janela") or m_info.get("dias_vmdm_civil") or "0"

            s_leg, s_real = snap_map.get(pid, (9999.0, 9999.0))

            v_med = float(row["vmda_medido"])
            v_ofc = float(row["vmda_oficial"]) if row.get("vmda_oficial") else None

            linhas_saida.append({
                "ano_base": ano,
                "id_posto": pid,
                "id_pnct": row.get("id_pnct", ""),
                "br": int(row["br"]),
                "uf": row.get("uf", ""),
                "dias": int(dias_val),
                "vmda_medido": f"{v_med:.2f}",
                "vmda_oficial": f"{v_ofc:.2f}" if v_ofc is not None else "",
                "snap_legado_m": f"{s_leg:.2f}",
                "snap_real_m": f"{s_real:.2f}",
            })

    linhas_saida.sort(key=lambda r: (r["ano_base"], r["br"], r["id_posto"]))
    return linhas_saida


# ---------------------------------------------------------------------------
# Execução completa do pipeline de comparação
# ---------------------------------------------------------------------------

def executar_comparacao(
    dir_legado: pathlib.Path = RESULTADOS_LEGADO,
    dir_novo: pathlib.Path = RESULTADOS_NOVO,
    snap_map: dict[str, tuple[float, float]] | None = None,
    prefixo: str = "",
) -> dict[str, pathlib.Path]:
    """Gera os 5 arquivos de comparação de linhagens e seus .prov.json (Decisão 7)."""
    dir_novo.mkdir(parents=True, exist_ok=True)

    entradas_comuns = {
        "kriging_benchmark_justo_legado": {
            "caminho": str(dir_legado / "kriging_benchmark_justo.csv"),
            "sha256": calcular_sha256(dir_legado / "kriging_benchmark_justo.csv"),
        },
        "kriging_benchmark_justo_novo": {
            "caminho": str(dir_novo / "kriging_benchmark_justo.csv"),
            "sha256": calcular_sha256(dir_novo / "kriging_benchmark_justo.csv"),
        },
        "kriging_benchmark_justo_funil_legado": {
            "caminho": str(dir_legado / "kriging_benchmark_justo_funil.csv"),
            "sha256": calcular_sha256(dir_legado / "kriging_benchmark_justo_funil.csv"),
        },
        "kriging_benchmark_justo_funil_novo": {
            "caminho": str(dir_novo / "kriging_benchmark_justo_funil.csv"),
            "sha256": calcular_sha256(dir_novo / "kriging_benchmark_justo_funil.csv"),
        },
    }

    constantes_comuns = {
        "recorte_principal": RECORTE_PRINCIPAL,
        "periodos": list(PERIODOS),
        "esquemas": list(ESQUEMAS),
        "retransformacoes": list(RETRANSFORMACOES),
        "modelos": list(MODELOS),
        "limite_snap_m": 50.0,
    }

    # 1. comparacao_linhagens_funil.csv
    f_funil = dir_novo / f"{prefixo}comparacao_linhagens_funil.csv"
    linhas_funil = gerar_comparacao_funil(dir_legado, dir_novo)
    gravar_csv_e_prov(f_funil, COLUNAS_FUNIL, linhas_funil, entradas_comuns, constantes_comuns)

    # 2. comparacao_linhagens_metricas.csv
    f_metricas = dir_novo / f"{prefixo}comparacao_linhagens_metricas.csv"
    linhas_metricas = gerar_comparacao_metricas(dir_legado, dir_novo)
    gravar_csv_e_prov(f_metricas, COLUNAS_METRICAS, linhas_metricas, entradas_comuns, constantes_comuns)

    # 3. comparacao_linhagens_contrastes.csv
    f_contrastes = dir_novo / f"{prefixo}comparacao_linhagens_contrastes.csv"
    linhas_contrastes = gerar_comparacao_contrastes(dir_legado, dir_novo)
    gravar_csv_e_prov(f_contrastes, COLUNAS_CONTRASTES, linhas_contrastes, entradas_comuns, constantes_comuns)

    # 4. comparacao_mesmos_postos.csv
    f_mesmos = dir_novo / f"{prefixo}comparacao_mesmos_postos.csv"
    linhas_mesmos = gerar_comparacao_mesmos_postos(dir_legado, dir_novo)
    gravar_csv_e_prov(f_mesmos, COLUNAS_MESMOS_POSTOS, linhas_mesmos, entradas_comuns, constantes_comuns)

    # 5. postos_incluidos.csv
    f_incluidos = dir_novo / f"{prefixo}postos_incluidos.csv"
    linhas_incluidos = gerar_postos_incluidos(dir_legado, dir_novo, snap_map=snap_map)
    gravar_csv_e_prov(f_incluidos, COLUNAS_POSTOS_INCLUIDOS, linhas_incluidos, entradas_comuns, constantes_comuns)

    return {
        "funil": f_funil,
        "metricas": f_metricas,
        "contrastes": f_contrastes,
        "mesmos_postos": f_mesmos,
        "postos_incluidos": f_incluidos,
    }


def resolver_dir_linhagem(val: str | pathlib.Path | None, padrao: pathlib.Path) -> pathlib.Path:
    """Resolve linhagem PNCT ('legado', 'geometria_real', 'malha_existente', 'malha_lacunas30', 'malha_lacunas10') ou caminho em disco."""
    if val is None:
        return padrao
    if isinstance(val, pathlib.Path):
        return val
    val_str = str(val).strip()
    if not val_str:
        return padrao
    from bin.pnct_caminhos import LINHAGENS_VALIDAS, resultados_dir
    if val_str in LINHAGENS_VALIDAS:
        return resultados_dir(val_str)
    return pathlib.Path(val_str)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Comparação metodológica entre linhagens do PNCT (Decisões 5 e 7)"
    )
    parser.add_argument(
        "--base",
        default=None,
        help="Linhagem base ('legado', 'geometria_real', 'malha_existente', 'malha_lacunas30', 'malha_lacunas10') ou diretório base (padrão: legado)",
    )
    parser.add_argument(
        "--nova",
        default=None,
        help="Linhagem nova ('legado', 'geometria_real', 'malha_existente', 'malha_lacunas30', 'malha_lacunas10') ou diretório novo (padrão: geometria_real)",
    )
    parser.add_argument(
        "--prefixo",
        default="",
        help="Prefixo a adicionar aos nomes dos arquivos gerados (padrão: '')",
    )
    parser.add_argument(
        "--dir-legado",
        type=pathlib.Path,
        default=None,
        help="Diretório de resultados da linhagem legado (compatibilidade)",
    )
    parser.add_argument(
        "--dir-novo",
        type=pathlib.Path,
        default=None,
        help="Diretório de resultados da linhagem geometria_real (compatibilidade)",
    )
    args = parser.parse_args(argv)
    dir_b = resolver_dir_linhagem(args.base if args.base is not None else args.dir_legado, RESULTADOS_LEGADO)
    dir_n = resolver_dir_linhagem(args.nova if args.nova is not None else args.dir_novo, RESULTADOS_NOVO)
    args.dir_base = dir_b
    args.dir_nova = dir_n
    if args.dir_legado is None:
        args.dir_legado = dir_b
    if args.dir_novo is None:
        args.dir_novo = dir_n
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    dir_base = args.dir_base
    dir_nova = args.dir_nova
    print("=" * 70)
    print("Executando Comparação de Linhagens PNCT (Decisões 5 e 7)")
    print(f"Diretório Base: {dir_base}")
    print(f"Diretório Novo: {dir_nova}")
    if args.prefixo:
        print(f"Prefixo:        {args.prefixo}")
    print("=" * 70)

    res = executar_comparacao(dir_base, dir_nova, prefixo=args.prefixo)
    for chave, caminho in res.items():
        print(f"[{chave}] -> {caminho}")

    print("\nComparação de linhagens concluída com sucesso.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
