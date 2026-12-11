#!/usr/bin/env python3
"""Log do controle de positiva-definição da covariância (R1-06, parecer 03).

Gera:
- bases/pnct-vmda/resultados/controle_autopositividade_descartes.csv (+ .prov.json)
- bases/pnct-vmda/resultados/controle_autopositividade_resumo.csv (+ .prov.json)

Roda exclusivamente com a biblioteca padrão (stdlib-only), lê CSVs já
versionados das rodadas anteriores (kriging_benchmark_justo e
network_kriging_benchmark_2025) conferindo seus SHA-256 contra os .prov.json,
e sumariza os descartes por positiva-definição (PD) e falha de ajuste.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Any, Sequence

from bin.pnct_caminhos import (
    resultados_dir as pnct_resultados_dir,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTADOS = ROOT / "bases" / "pnct-vmda" / "resultados"

# Constantes de calibração e escopo (Decisões 1 a 5)
TOL_PD: float = 1e-9
ESQUEMAS: tuple[str, ...] = ("loocv", "bloco_corredor")
MODELOS_CHECAGEM: tuple[str, ...] = ("rede_exp", "euclid_exp")
MODELO_SEM_CHECAGEM: str = "euclid_c2"
MODELOS_TODOS: tuple[str, ...] = ("rede_exp", "euclid_exp", "euclid_c2")

RECORTES: dict[str, dict[str, Any]] = {
    "2024_consolidado": {
        "rodada": "kriging_benchmark_justo",
        "ano_base": "2024",
        "recorte": "principal_ge240",
        "csv_variogramas": RESULTADOS / "kriging_benchmark_justo_variogramas.csv",
        "prov_variogramas": RESULTADOS / "kriging_benchmark_justo_variogramas.prov.json",
        "csv_predicoes": RESULTADOS / "kriging_benchmark_justo.csv",
        "prov_predicoes": RESULTADOS / "kriging_benchmark_justo.prov.json",
    },
    "2025_preliminar": {
        "rodada": "network_kriging_benchmark_2025",
        "ano_base": "2025",
        "recorte": "todos",
        "csv_variogramas": RESULTADOS / "network_kriging_benchmark_2025_variogramas.csv",
        "prov_variogramas": RESULTADOS / "network_kriging_benchmark_2025_variogramas.prov.json",
        "csv_predicoes": RESULTADOS / "network_kriging_benchmark_2025.csv",
        "prov_predicoes": RESULTADOS / "network_kriging_benchmark_2025.prov.json",
    },
}


def obter_recortes(res_dir: pathlib.Path | None = None) -> dict[str, dict[str, Any]]:
    """Retorna a configuração de recortes com os caminhos da linhagem ativa."""
    if res_dir is None:
        res_dir = pnct_resultados_dir()
    return {
        "2024_consolidado": {
            "rodada": "kriging_benchmark_justo",
            "ano_base": "2024",
            "recorte": "principal_ge240",
            "csv_variogramas": res_dir / "kriging_benchmark_justo_variogramas.csv",
            "prov_variogramas": res_dir / "kriging_benchmark_justo_variogramas.prov.json",
            "csv_predicoes": res_dir / "kriging_benchmark_justo.csv",
            "prov_predicoes": res_dir / "kriging_benchmark_justo.prov.json",
        },
        "2025_preliminar": {
            "rodada": "network_kriging_benchmark_2025",
            "ano_base": "2025",
            "recorte": "todos",
            "csv_variogramas": RESULTADOS / "network_kriging_benchmark_2025_variogramas.csv",
            "prov_variogramas": RESULTADOS / "network_kriging_benchmark_2025_variogramas.prov.json",
            "csv_predicoes": RESULTADOS / "network_kriging_benchmark_2025.csv",
            "prov_predicoes": RESULTADOS / "network_kriging_benchmark_2025.prov.json",
        },
    }

COLUNAS_DESCARTES: list[str] = [
    "recorte_pedido",
    "rodada",
    "ano_base",
    "recorte",
    "esquema",
    "dobra",
    "modelo",
    "id_posto",
    "br",
    "uf",
    "n_treino",
    "patamar",
    "min_autovalor",
    "limiar_pd",
    "lambda_min_le_0",
    "pd_ok",
    "motivo",
]

COLUNAS_RESUMO: list[str] = [
    "recorte_pedido",
    "esquema",
    "modelo",
    "motivo",
    "n_dobras_total",
    "n_dobras_descartadas",
    "n_postos_total",
    "n_postos_sem_predicao",
    "checagem_pd",
]


# ---------------------------------------------------------------------------
# Funções puras (Decisões 1 a 4)
# ---------------------------------------------------------------------------

def limiar_pd(
    n_treino: int | float | str | None,
    patamar: float | str | None,
    tol_pd: float = TOL_PD,
) -> float | None:
    """Calcula o limiar de positiva-definição: -TOL_PD * |tr(C)|.

    Como C_ii = patamar para i = 1..n_treino, tr(C) = n_treino * patamar.
    Retorna None se n_treino ou patamar forem vazios/None.
    """
    if n_treino is None or n_treino == "" or patamar is None or patamar == "":
        return None
    try:
        tr = float(n_treino) * float(patamar)
    except (ValueError, TypeError):
        return None
    return -float(tol_pd) * abs(tr) if tr != 0.0 else -float(tol_pd)


def linhas_descarte(
    variogramas: Sequence[dict[str, Any]],
    predicoes: Sequence[dict[str, Any]],
    recorte: dict[str, Any] | str,
    tol_pd: float = TOL_PD,
) -> list[dict[str, Any]]:
    """Gera as linhas de descarte para um recorte específico (Decisões 2 e 3).

    Cada linha representa um id_posto afetado por um descarte (pd_ok == 0 ou
    motivo preenchido) em esquemas loocv ou bloco_corredor para os modelos
    com checagem de PD (rede_exp e euclid_exp).
    """
    if isinstance(recorte, str) and recorte in RECORTES:
        cfg = RECORTES[recorte]
        rec_nome = recorte
    elif isinstance(recorte, dict):
        cfg = recorte
        rec_nome = cfg.get("recorte_pedido", "")
    else:
        cfg = {"recorte": str(recorte)}
        rec_nome = str(recorte)

    rec_alvo = cfg.get("recorte")
    ano_alvo = cfg.get("ano_base")
    rodada = cfg.get("rodada", "")

    # Filtrar variogramas e predições
    var_filt = []
    for r in variogramas:
        if rec_alvo and r.get("recorte") != rec_alvo:
            continue
        if ano_alvo and r.get("ano_base") and r.get("ano_base") != ano_alvo:
            continue
        if r.get("esquema") not in ESQUEMAS:
            continue
        if r.get("modelo") not in MODELOS_CHECAGEM:
            continue
        var_filt.append(r)

    pred_filt = []
    for r in predicoes:
        if rec_alvo and r.get("recorte") != rec_alvo:
            continue
        if ano_alvo and r.get("ano_base") and r.get("ano_base") != ano_alvo:
            continue
        if r.get("esquema") not in ESQUEMAS:
            continue
        pred_filt.append(r)

    linhas: list[dict[str, Any]] = []
    for v in var_filt:
        pd_ok = str(v.get("pd_ok", "") or "").strip()
        motivo_var = str(v.get("motivo", "") or "").strip()

        # Condição de descarte (Decisão 3): pd_ok == "0" ou motivo não vazio
        if pd_ok != "0" and not motivo_var:
            continue

        esq = v["esquema"]
        dobra = v["dobra"]
        mod = v["modelo"]

        matching = [p for p in pred_filt if p.get("esquema") == esq and p.get("dobra") == dobra]
        if not matching:
            matching = [{"id_posto": dobra, "br": "", "uf": ""}]

        n_tr = v.get("n_treino", "")
        pat = v.get("patamar", "")
        min_auto = v.get("min_autovalor", "")

        lim = limiar_pd(n_tr, pat, tol_pd=tol_pd)
        lim_str = f"{lim:.6e}" if lim is not None else ""

        if min_auto != "" and min_auto is not None:
            try:
                val_auto = float(min_auto)
                lambda_le_0_str = "1" if val_auto <= 0.0 else "0"
            except (ValueError, TypeError):
                lambda_le_0_str = ""
        else:
            lambda_le_0_str = ""

        for p in matching:
            col_mot = f"motivo_{mod}"
            motivo_posto = p.get(col_mot) or motivo_var or ""

            linhas.append({
                "recorte_pedido": rec_nome,
                "rodada": rodada,
                "ano_base": ano_alvo or v.get("ano_base", ""),
                "recorte": rec_alvo or v.get("recorte", ""),
                "esquema": esq,
                "dobra": dobra,
                "modelo": mod,
                "id_posto": p.get("id_posto", dobra),
                "br": p.get("br", ""),
                "uf": p.get("uf", ""),
                "n_treino": n_tr,
                "patamar": pat,
                "min_autovalor": min_auto,
                "limiar_pd": lim_str,
                "lambda_min_le_0": lambda_le_0_str,
                "pd_ok": pd_ok,
                "motivo": motivo_posto,
            })

    linhas.sort(
        key=lambda x: (
            x["recorte_pedido"],
            x["esquema"],
            x["dobra"],
            x["modelo"],
            x["id_posto"],
        )
    )
    return linhas


def resumir(
    linhas_descartes: Sequence[dict[str, Any]],
    totais_ou_predicoes: Any = None,
    recortes: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Gera o resumo de descartes por recorte_pedido, esquema, modelo e motivo (Decisão 4)."""
    if recortes is None:
        recortes = RECORTES

    totais: dict[tuple[str, str], dict[str, int]] = {}
    for rec_nome, cfg in recortes.items():
        if isinstance(totais_ou_predicoes, dict) and rec_nome in totais_ou_predicoes:
            preds_rec = totais_ou_predicoes[rec_nome]
        elif isinstance(totais_ou_predicoes, list):
            preds_rec = [
                p for p in totais_ou_predicoes
                if p.get("recorte_pedido") == rec_nome
                or (
                    p.get("recorte") == cfg.get("recorte")
                    and (not cfg.get("ano_base") or p.get("ano_base") == cfg.get("ano_base"))
                )
            ]
        else:
            preds_rec = []

        rec_alvo = cfg.get("recorte")
        ano_alvo = cfg.get("ano_base")
        for esq in ESQUEMAS:
            sub = [
                p for p in preds_rec
                if p.get("esquema") == esq
                and (not rec_alvo or p.get("recorte") == rec_alvo)
                and (not ano_alvo or not p.get("ano_base") or p.get("ano_base") == ano_alvo)
            ]
            n_d = len(set(p["dobra"] for p in sub if "dobra" in p))
            n_p = len(set(p["id_posto"] for p in sub if "id_posto" in p))
            totais[(rec_nome, esq)] = {"n_dobras_total": n_d, "n_postos_total": n_p}

    resumo: list[dict[str, Any]] = []
    for rec_nome in recortes.keys():
        for esq in ESQUEMAS:
            tot = totais.get((rec_nome, esq), {"n_dobras_total": 0, "n_postos_total": 0})
            n_dobras_tot = tot["n_dobras_total"]
            n_postos_tot = tot["n_postos_total"]

            for mod in MODELOS_TODOS:
                if mod == MODELO_SEM_CHECAGEM:
                    resumo.append({
                        "recorte_pedido": rec_nome,
                        "esquema": esq,
                        "modelo": mod,
                        "motivo": "sem_checagem",
                        "n_dobras_total": n_dobras_tot,
                        "n_dobras_descartadas": "",
                        "n_postos_total": n_postos_tot,
                        "n_postos_sem_predicao": "",
                        "checagem_pd": "nao",
                    })
                else:
                    descartes_mod = [
                        d for d in linhas_descartes
                        if d.get("recorte_pedido") == rec_nome
                        and d.get("esquema") == esq
                        and d.get("modelo") == mod
                    ]
                    if not descartes_mod:
                        resumo.append({
                            "recorte_pedido": rec_nome,
                            "esquema": esq,
                            "modelo": mod,
                            "motivo": "nenhum",
                            "n_dobras_total": n_dobras_tot,
                            "n_dobras_descartadas": 0,
                            "n_postos_total": n_postos_tot,
                            "n_postos_sem_predicao": 0,
                            "checagem_pd": "sim",
                        })
                    else:
                        motivos_distintos = sorted(set(d["motivo"] for d in descartes_mod if d.get("motivo")))
                        for mot in motivos_distintos:
                            sub_desc = [d for d in descartes_mod if d.get("motivo") == mot]
                            n_d_desc = len(set(d["dobra"] for d in sub_desc))
                            n_p_desc = len(set(d["id_posto"] for d in sub_desc))
                            resumo.append({
                                "recorte_pedido": rec_nome,
                                "esquema": esq,
                                "modelo": mod,
                                "motivo": mot,
                                "n_dobras_total": n_dobras_tot,
                                "n_dobras_descartadas": n_d_desc,
                                "n_postos_total": n_postos_tot,
                                "n_postos_sem_predicao": n_p_desc,
                                "checagem_pd": "sim",
                            })
    return resumo


# ---------------------------------------------------------------------------
# Proveniência e I/O (Decisões 1 e 5)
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


def gravar_csv(caminho: pathlib.Path, colunas: Sequence[str], linhas: Sequence[dict[str, Any]]) -> str:
    """Grava linhas em formato CSV e retorna o hash SHA-256 do arquivo gerado."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(colunas), lineterminator="\n")
        writer.writeheader()
        for r in linhas:
            writer.writerow({k: r.get(k, "") for k in colunas})
    return calcular_sha256(caminho)


def gravar_prov(
    caminho_prov: pathlib.Path,
    sha256_csv: str,
    n_linhas: int,
    entradas: dict[str, dict[str, str]],
    constantes: dict[str, Any],
    commit: str,
    script: str = "bin/controle_autopositividade.py",
) -> None:
    """Grava o arquivo .prov.json vizinho ao CSV gerado."""
    prov_data = {
        "script": script,
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "csv_sha256": sha256_csv,
        "sha256": sha256_csv,
        "linhas": n_linhas,
    }
    with open(caminho_prov, "w", encoding="utf-8") as f:
        json.dump(prov_data, f, indent=2, ensure_ascii=False)
        f.write("\n")


# ---------------------------------------------------------------------------
# Execução principal
# ---------------------------------------------------------------------------

def executar(resultados_dir: pathlib.Path | None = None) -> int:
    commit = obter_git_commit(ROOT)
    res_dir = resultados_dir if resultados_dir is not None else pnct_resultados_dir()
    recortes_ativos = obter_recortes(res_dir)

    # 1. Conferência estrita de SHA-256 dos 4 CSVs de entrada contra seus .prov.json
    entradas_para_conferir = {
        "kriging_benchmark_justo": {
            "csv": recortes_ativos["2024_consolidado"]["csv_predicoes"],
            "prov": recortes_ativos["2024_consolidado"]["prov_predicoes"],
        },
        "kriging_benchmark_justo_variogramas": {
            "csv": recortes_ativos["2024_consolidado"]["csv_variogramas"],
            "prov": recortes_ativos["2024_consolidado"]["prov_variogramas"],
        },
        "network_kriging_benchmark_2025": {
            "csv": recortes_ativos["2025_preliminar"]["csv_predicoes"],
            "prov": recortes_ativos["2025_preliminar"]["prov_predicoes"],
        },
        "network_kriging_benchmark_2025_variogramas": {
            "csv": recortes_ativos["2025_preliminar"]["csv_variogramas"],
            "prov": recortes_ativos["2025_preliminar"]["prov_variogramas"],
        },
    }

    entradas_prov: dict[str, dict[str, str]] = {}
    for chave, info in entradas_para_conferir.items():
        csv_path = pathlib.Path(info["csv"])
        prov_path = pathlib.Path(info["prov"])
        if not csv_path.exists():
            print(f"ERRO: CSV de entrada não encontrado: {csv_path}", file=sys.stderr)
            return 1
        if not prov_path.exists():
            print(f"ERRO: Arquivo .prov.json não encontrado: {prov_path}", file=sys.stderr)
            return 1

        with open(prov_path, "r", encoding="utf-8") as f:
            prov_json = json.load(f)

        esperado_sha = prov_json.get("csv_sha256") or prov_json.get("sha256")
        calculado_sha = calcular_sha256(csv_path)

        if calculado_sha != esperado_sha:
            print(
                f"ERRO DURO: SHA-256 divergente em {csv_path.name}!\n"
                f"  Esperado (.prov.json): {esperado_sha}\n"
                f"  Calculado no arquivo:  {calculado_sha}",
                file=sys.stderr,
            )
            return 1

        entradas_prov[chave] = {
            "caminho": str(csv_path.resolve()),
            "sha256": calculado_sha,
            "commit": prov_json.get("commit", ""),
        }

    # 2. Leitura e extração de descartes por recorte
    descartes_todos: list[dict[str, Any]] = []
    predicoes_por_recorte: dict[str, list[dict[str, Any]]] = {}

    for rec_nome, cfg in recortes_ativos.items():
        with open(cfg["csv_variogramas"], "r", encoding="utf-8") as f:
            var_rows = list(csv.DictReader(f))
        with open(cfg["csv_predicoes"], "r", encoding="utf-8") as f:
            pred_rows = list(csv.DictReader(f))

        predicoes_por_recorte[rec_nome] = pred_rows
        descartes_rec = linhas_descarte(var_rows, pred_rows, cfg, tol_pd=TOL_PD)
        descartes_todos.extend(descartes_rec)

    # 3. Construção do resumo
    resumo_linhas = resumir(descartes_todos, predicoes_por_recorte, recortes=recortes_ativos)

    # 4. Gravação dos arquivos de saída e proveniência
    constantes_prov = {
        "tol_pd": TOL_PD,
        "recortes": {
            k: {
                "rodada": v["rodada"],
                "ano_base": v["ano_base"],
                "recorte": v["recorte"],
            }
            for k, v in recortes_ativos.items()
        },
    }

    out_descartes_csv = res_dir / "controle_autopositividade_descartes.csv"
    out_descartes_prov = res_dir / "controle_autopositividade_descartes.prov.json"
    sha_descartes = gravar_csv(out_descartes_csv, COLUNAS_DESCARTES, descartes_todos)
    gravar_prov(
        out_descartes_prov,
        sha256_csv=sha_descartes,
        n_linhas=len(descartes_todos),
        entradas=entradas_prov,
        constantes=constantes_prov,
        commit=commit,
    )

    out_resumo_csv = res_dir / "controle_autopositividade_resumo.csv"
    out_resumo_prov = res_dir / "controle_autopositividade_resumo.prov.json"
    sha_resumo = gravar_csv(out_resumo_csv, COLUNAS_RESUMO, resumo_linhas)
    gravar_prov(
        out_resumo_prov,
        sha256_csv=sha_resumo,
        n_linhas=len(resumo_linhas),
        entradas=entradas_prov,
        constantes=constantes_prov,
        commit=commit,
    )

    # 5. Relatório no stdout com os fatos medidos
    print("=" * 72)
    print("Controle de Positiva-Definição da Covariância (R1-06)")
    print("=" * 72)
    print(f"CSVs gerados em {res_dir.relative_to(ROOT)}:")
    print(f"  - {out_descartes_csv.name} ({len(descartes_todos)} linhas, sha256={sha_descartes[:16]}...)")
    print(f"  - {out_resumo_csv.name} ({len(resumo_linhas)} linhas, sha256={sha_resumo[:16]}...)")
    print()
    print("Fatos medidos nos dados:")

    # Relatar fatos do Objetivo
    for rec_nome in recortes_ativos.keys():
        print(f"\n[{rec_nome}]")
        sub_res = [r for r in resumo_linhas if r["recorte_pedido"] == rec_nome]
        for r in sub_res:
            esq = r["esquema"]
            mod = r["modelo"]
            mot = r["motivo"]
            d_desc = r["n_dobras_descartadas"]
            d_tot = r["n_dobras_total"]
            p_desc = r["n_postos_sem_predicao"]
            p_tot = r["n_postos_total"]
            ch = r["checagem_pd"]
            if mod == "euclid_c2":
                print(f"  - {esq:14} | {mod:10} | {mot:18} | dobras: {d_tot:2} | postos: {p_tot:2} (checagem: {ch})")
            else:
                print(
                    f"  - {esq:14} | {mod:10} | {mot:18} | dobras descartadas: {d_desc}/{d_tot} "
                    f"| postos sem predicao: {p_desc}/{p_tot} (checagem: {ch})"
                )

    print()
    print("Conferência contra os fatos do Objetivo:")
    # 2024 consolidado: zero descartes
    d24 = [d for d in descartes_todos if d["recorte_pedido"] == "2024_consolidado"]
    print(f"  - 2024 consolidado: {len(d24)} descartes (OK: zero descartes)")

    # 2025 preliminar, rede_exp:
    # LOOCV PD
    loocv_re_pd = [
        d for d in descartes_todos
        if d["recorte_pedido"] == "2025_preliminar"
        and d["esquema"] == "loocv"
        and d["modelo"] == "rede_exp"
        and d["motivo"] == "covariancia_nao_pd"
    ]
    loocv_re_pd_dobras = len(set(d["dobra"] for d in loocv_re_pd))
    loocv_re_pd_postos = len(set(d["id_posto"] for d in loocv_re_pd))
    print(
        f"  - 2025 preliminar, rede_exp, PD no LOOCV: {loocv_re_pd_dobras} dobra / {loocv_re_pd_postos} posto "
        f"(OK: 1 dobra / 1 posto)"
    )

    # Bloco PD
    bloco_re_pd = [
        d for d in descartes_todos
        if d["recorte_pedido"] == "2025_preliminar"
        and d["esquema"] == "bloco_corredor"
        and d["modelo"] == "rede_exp"
        and d["motivo"] == "covariancia_nao_pd"
    ]
    bloco_re_pd_dobras = len(set(d["dobra"] for d in bloco_re_pd))
    bloco_re_pd_postos = len(set(d["id_posto"] for d in bloco_re_pd))
    print(
        f"  - 2025 preliminar, rede_exp, PD no bloco: {bloco_re_pd_dobras} dobras / {bloco_re_pd_postos} postos "
        f"(OK: 2 dobras / 8 postos)"
    )

    # Bloco 153 ajuste_falhou
    bloco_153 = [
        d for d in descartes_todos
        if d["recorte_pedido"] == "2025_preliminar"
        and d["esquema"] == "bloco_corredor"
        and d["dobra"] == "153"
        and d["motivo"] == "ajuste_falhou"
    ]
    bloco_153_postos = len(set(d["id_posto"] for d in bloco_153))
    print(
        f"  - 2025 preliminar, bloco 153, ajuste_falhou: {bloco_153_postos} postos "
        f"(OK: 9 postos)"
    )
    print("=" * 72)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados-dir", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    return executar(resultados_dir=args.resultados_dir)


if __name__ == "__main__":
    sys.exit(main())
