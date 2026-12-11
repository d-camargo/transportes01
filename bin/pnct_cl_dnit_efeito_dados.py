#!/usr/bin/env python3
"""Efeito dos dados na linhagem cl_dnit (Decisão B do plano cl_dnit de 2026-11-06).

Compara, nos MESMOS postos (junção por `id_posto`), a linhagem treinada com mais dados
contra `cl_dnit_postos` (treino = só os alvos):

  - `cl_dnit      − cl_dnit_postos`
  - `cl_dnit_todos − cl_dnit_postos`

Para `rede_exp` e `euclid_exp`, esquemas `loocv` e `bloco_corredor`, anos `2024` e `2025_nt`,
recorte `principal_ge240`, retransformação `media_lognormal`: Δ de GEH médio, RMSE e MAE
(negativo = mais dados melhoram), IC 95% bootstrap pareado por posto (R_BOOT=2000,
semente 20261019) e `leitura` pela mesma regra mecânica dos contrastes
(`bin.kriging_benchmark_justo.leitura`).

Saída: bases/pnct-vmda/resultados/cl_dnit/efeito_dados_contrastes.csv (+ .prov.json).

Uso: ~/.venvs/geo/bin/python bin/pnct_cl_dnit_efeito_dados.py
"""
from __future__ import annotations

import csv
import hashlib
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.antt_pedagio_apuracao import obter_git_commit, salvar_csv_e_prov
from bin.kriging_benchmark_justo import leitura
from bin.network_kriging_benchmark_2025 import delta_pareado_bootstrap

RES = ROOT / "bases" / "pnct-vmda" / "resultados"
SAIDA = RES / "cl_dnit" / "efeito_dados_contrastes.csv"
SCRIPT_RELATIVO = "bin/pnct_cl_dnit_efeito_dados.py"

BASE = "cl_dnit_postos"
NOVAS = ("cl_dnit", "cl_dnit_todos")
MODELOS = ("rede_exp", "euclid_exp")
ESQUEMAS = ("loocv", "bloco_corredor")
ANOS = ("2024", "2025_nt")
RECORTE = "principal_ge240"
RETRANSFORMACAO = "media_lognormal"
METRICAS = ("delta_geh", "delta_rmse", "delta_mae")
R_BOOT = 2000
SEMENTE = 20261019

COLUNAS = (
    "ano_base", "recorte", "esquema", "retransformacao", "modelo", "comparacao", "metrica",
    "valor_nova", "valor_base", "estimativa", "ic_inf", "ic_sup", "leitura", "n",
    "unidade_reamostragem", "tipo_ic", "quantil_inf", "quantil_sup", "r_boot", "semente",
)


def _ler(linhagem: str) -> list[dict[str, str]]:
    with open(RES / linhagem / "kriging_benchmark_justo.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _indexar(linhas: list[dict[str, str]], ano: str, esq: str, modelo: str) -> dict[str, dict[str, str]]:
    """Postos válidos (predição presente e sem motivo) do recorte, por id_posto."""
    col_v, col_m = f"vmda_{modelo}", f"motivo_{modelo}"
    return {
        r["id_posto"]: r for r in linhas
        if r["ano_base"] == ano and r["esquema"] == esq and r["recorte"] == RECORTE
        and r[col_v] and not r[col_m]
    }


def calcular_contrastes(
    base: list[dict[str, str]],
    nova: list[dict[str, str]],
    comparacao: str,
    r_boot: int = R_BOOT,
    semente: int = SEMENTE,
) -> list[dict[str, Any]]:
    """Δ = nova − base, nos postos válidos nas duas linhagens (junção por id_posto)."""
    import numpy as np

    saida: list[dict[str, Any]] = []
    for ano in ANOS:
        for esq in ESQUEMAS:
            for mod in MODELOS:
                b = _indexar(base, ano, esq, mod)
                n_ = _indexar(nova, ano, esq, mod)
                ids = sorted(set(b) & set(n_))
                med = [float(n_[i]["vmda_medido"]) for i in ids]
                for i, m in zip(ids, med):
                    if abs(float(b[i]["vmda_medido"]) - m) > 1e-6:
                        raise ValueError(f"vmda_medido diverge entre linhagens no posto {i} ({ano} {esq})")
                col = f"vmda_{mod}"
                pn = [float(n_[i][col]) for i in ids]
                pb = [float(b[i][col]) for i in ids]
                res = delta_pareado_bootstrap(med, pn, pb, r_boot=r_boot, semente=semente)
                med_a, pn_a, pb_a = np.array(med), np.array(pn), np.array(pb)

                def geh(p: Any, m: Any) -> Any:
                    s = p + m
                    return np.where(s > 0, np.sqrt(2.0 * (p - m) ** 2 / np.where(s > 0, s, 1.0)), 0.0)

                vals = {
                    "delta_geh": (float(np.mean(geh(pn_a, med_a))), float(np.mean(geh(pb_a, med_a))),
                                  res.delta_geh_medio, res.ic_delta_geh),
                    "delta_rmse": (float(np.sqrt(np.mean((pn_a - med_a) ** 2))),
                                   float(np.sqrt(np.mean((pb_a - med_a) ** 2))),
                                   res.delta_rmse, res.ic_delta_rmse),
                    "delta_mae": (float(np.mean(np.abs(pn_a - med_a))), float(np.mean(np.abs(pb_a - med_a))),
                                  res.delta_mae, res.ic_delta_mae),
                }
                for metrica in METRICAS:
                    vn, vb, est, (lo, hi) = vals[metrica]
                    saida.append({
                        "ano_base": ano, "recorte": RECORTE, "esquema": esq,
                        "retransformacao": RETRANSFORMACAO, "modelo": mod, "comparacao": comparacao,
                        "metrica": metrica,
                        "valor_nova": f"{vn:.4f}" if metrica == "delta_geh" else f"{vn:.2f}",
                        "valor_base": f"{vb:.4f}" if metrica == "delta_geh" else f"{vb:.2f}",
                        "estimativa": f"{est:.4f}" if metrica == "delta_geh" else f"{est:.2f}",
                        "ic_inf": f"{lo:.4f}" if metrica == "delta_geh" else f"{lo:.2f}",
                        "ic_sup": f"{hi:.4f}" if metrica == "delta_geh" else f"{hi:.2f}",
                        "leitura": leitura(len(ids), lo, hi, "todos"),
                        "n": len(ids), "unidade_reamostragem": "posto", "tipo_ic": "percentilico",
                        "quantil_inf": "2.5", "quantil_sup": "97.5", "r_boot": r_boot, "semente": semente,
                    })
    return saida


def executar() -> list[dict[str, Any]]:
    base = _ler(BASE)
    linhas: list[dict[str, Any]] = []
    entradas: dict[str, dict[str, str]] = {}
    for lin in (BASE, *NOVAS):
        p = RES / lin / "kriging_benchmark_justo.csv"
        entradas[lin] = {"caminho": str(p.relative_to(ROOT)), "sha256": _sha(p)}
    for nova in NOVAS:
        linhas += calcular_contrastes(base, _ler(nova), f"{nova}-{BASE}")
    constantes = {
        "delta": "nova - cl_dnit_postos; negativo = mais dados melhoram",
        "juncao": "id_posto, postos validos nas duas linhagens",
        "recorte": RECORTE, "retransformacao": RETRANSFORMACAO,
        "modelos": list(MODELOS), "esquemas": list(ESQUEMAS), "anos": list(ANOS),
        "r_boot": R_BOOT, "semente": SEMENTE,
        "leitura": "bin.kriging_benchmark_justo.leitura (IC 95% percentilico, N_MIN=10)",
    }
    salvar_csv_e_prov(SAIDA, COLUNAS, linhas, entradas, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO)
    return linhas


def main() -> int:
    linhas = executar()
    print(f"{len(linhas)} linhas em {SAIDA.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
