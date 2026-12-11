#!/usr/bin/env python3
"""UF/região dos links e tabela BR × UF do mapa de erro 2024 (Decisões 5–9).

1. Extrai UF e grande região dos 2.486 links da camada VGeo 2024:
   - `bases/pnct-vmda/resultados/cl_dnit/links_uf_regiao_2024.csv` (+ `.prov.json`)
   - Dependência pyogrio estritamente lazy (usada apenas nesta etapa com venv geo).

2. Calcula tabela analítica de divergência e desempenho por BR × UF:
   - `bases/pnct-vmda/resultados/cl_dnit/leitura_mapa_erro_2024_por_br_uf.csv` (+ `.prov.json`)
   - 100% stdlib a partir dos CSVs versionados (links, links_uf_regiao, benchmark).
   - Níveis: br, uf, regiao, br_uf, total para os modelos rede_exp e euclid_exp.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import pathlib
import subprocess
import sys
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.pnct_caminhos import BRS_CL_DNIT
from bin.pnct_cl_dnit_vmda_links import percentil

DEFAULT_PNCT_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda"
DEFAULT_RESULTADOS_DIR: pathlib.Path = DEFAULT_PNCT_DIR / "resultados" / "cl_dnit"
DEFAULT_RAW_ZIP: pathlib.Path = ROOT / "raw" / "pnct-vmda" / "vmda_modelagem_2024.zip"

DEFAULT_LINKS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "vmda_links_modelos_2024.csv"
DEFAULT_BENCHMARK_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_justo.csv"
DEFAULT_BENCHMARK_METRICAS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_justo_metricas.csv"
DEFAULT_RESUMO_ERRO_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "erro_modelos_por_corredor_2024.csv"

DEFAULT_LINKS_UF_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "links_uf_regiao_2024.csv"
DEFAULT_LINKS_UF_PROV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "links_uf_regiao_2024.prov.json"

DEFAULT_TABELA_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "leitura_mapa_erro_2024_por_br_uf.csv"
DEFAULT_TABELA_PROV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "leitura_mapa_erro_2024_por_br_uf.prov.json"

SCRIPT_RELATIVO: str = "bin/leitura_mapa_erro_2024.py"

MODELOS: tuple[str, str] = ("rede_exp", "euclid_exp")
NIVEIS: tuple[str, ...] = ("br", "uf", "regiao", "br_uf", "total")
KM_MIN_RANKING: float = 100.0
N_MIN_POSTOS: int = 5

COLUNAS_LINKS_UF: list[str] = ["id_pnct", "uf", "regiao", "codigo_snv"]

COLUNAS_TABELA: list[str] = [
    "nivel",
    "br",
    "uf",
    "regiao",
    "modelo",
    "div_n_links",
    "div_km_com_oficial",
    "div_mediana_razao_pond_km",
    "div_mediana_razao_links",
    "div_pct_km_menor_0_67",
    "div_pct_km_maior_1_50",
    "div_top1_id_pnct",
    "div_top1_km",
    "div_top1_oficial",
    "div_top1_predito",
    "div_top1_razao",
    "div_top2_id_pnct",
    "div_top2_km",
    "div_top2_oficial",
    "div_top2_predito",
    "div_top2_razao",
    "div_top3_id_pnct",
    "div_top3_km",
    "div_top3_oficial",
    "div_top3_predito",
    "div_top3_razao",
    "div_rank_maior",
    "div_rank_menor",
    "des_n_postos",
    "des_status",
    "des_rmse_loocv",
    "des_mae_loocv",
    "des_me_loocv",
    "des_mediana_razao_medido_loocv",
    "des_rmse_bloco",
    "des_mae_bloco",
    "des_me_bloco",
    "des_mediana_razao_medido_bloco",
    "n_ufs_com_link",
    "n_ufs_desempenho_avaliado",
    "n_brs_desempenho_avaliado",
]


def calcular_sha256(caminho: pathlib.Path) -> str:
    """Calcula o hash SHA-256 de um arquivo em disco."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def obter_git_commit() -> str:
    """Obtém o hash do commit atual via git (curto ou completo)."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "desconhecido"


def caminho_relativo_ao_repo(caminho: pathlib.Path) -> str:
    """Retorna caminho relativo à raiz do repositório."""
    try:
        return str(caminho.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(caminho)


# ---------------------------------------------------------------------------
# Decisão 5: Extração espacial de links_uf_regiao_2024.csv (lazy pyogrio)
# ---------------------------------------------------------------------------

def extrair_links_uf_regiao(
    caminho_raw_zip: pathlib.Path | str = DEFAULT_RAW_ZIP,
    caminho_links_csv: pathlib.Path | str = DEFAULT_LINKS_CSV,
    caminho_saida_csv: pathlib.Path | str = DEFAULT_LINKS_UF_CSV,
    caminho_saida_prov: pathlib.Path | str = DEFAULT_LINKS_UF_PROV,
) -> list[dict[str, str]]:
    """Extrai UF e grande região dos 2.486 links do VGeo 2024 (Decisão 5)."""
    p_zip = pathlib.Path(caminho_raw_zip)
    p_links_csv = pathlib.Path(caminho_links_csv)
    p_out_csv = pathlib.Path(caminho_saida_csv)
    p_out_prov = pathlib.Path(caminho_saida_prov)

    if not p_zip.exists():
        raise FileNotFoundError(f"Arquivo VGeo bruto ausente: {p_zip}")
    if not p_links_csv.exists():
        raise FileNotFoundError(f"Arquivo de links de predição ausente: {p_links_csv}")

    with open(p_links_csv, encoding="utf-8") as f:
        linhas_links = list(csv.DictReader(f))

    if len(linhas_links) != 2486:
        raise ValueError(f"Esperados 2.486 links em {p_links_csv}, obtidos {len(linhas_links)}")

    ids_alvo = [str(r["id_pnct"]) for r in linhas_links]

    # Import lazy do pyogrio (só nesta etapa que lê o zip)
    import pyogrio

    uri = f"/vsizip/{p_zip.resolve()}/(Camada VGeo) VMDa - Modelagem 2024/(Camada VGeo) VMDa - Modelagem 2024.shp"
    df = pyogrio.read_dataframe(
        uri,
        columns=["id_pnct", "unidade_fe", "regiao", "codigo_snv"],
    )
    df["id_pnct_str"] = df["id_pnct"].astype(str)
    lookup: dict[str, Any] = {row["id_pnct_str"]: row for _, row in df.iterrows()}

    linhas_saida: list[dict[str, str]] = []
    ufs_encontradas: set[str] = set()
    regioes_encontradas: set[str] = set()
    n_sem_snv = 0
    n_snv_conferidos = 0

    for pid in ids_alvo:
        if pid not in lookup:
            raise ValueError(f"Link {pid} não encontrado na camada VGeo 2024")
        row = lookup[pid]
        uf = str(row["unidade_fe"]).strip() if row["unidade_fe"] is not None else ""
        reg = str(row["regiao"]).strip() if row["regiao"] is not None else ""
        snv_raw = row["codigo_snv"]
        snv = str(snv_raw).strip() if snv_raw is not None and str(snv_raw).strip() not in ("", "None", "nan") else ""

        if not uf or uf == "EX":
            raise ValueError(f"Link {pid} tem UF inválida: {uf!r}")
        if not reg:
            raise ValueError(f"Link {pid} tem região vazia")

        ufs_encontradas.add(uf)
        regioes_encontradas.add(reg)

        if not snv:
            n_sem_snv += 1
        else:
            n_snv_conferidos += 1
            # Posições 5-6 do SNV (ex.: 116BMG1370 -> 'MG')
            uf_snv = snv[4:6] if len(snv) >= 6 else ""
            if uf_snv != uf:
                raise ValueError(
                    f"ERRO DURO (Decisão 5): SNV '{snv}' diverge de unidade_fe '{uf}' no link {pid}"
                )

        linhas_saida.append({
            "id_pnct": pid,
            "uf": uf,
            "regiao": reg,
            "codigo_snv": snv,
        })

    if len(ufs_encontradas) != 22:
        raise ValueError(f"Esperadas 22 UFs, encontradas {len(ufs_encontradas)}: {sorted(ufs_encontradas)}")
    if n_sem_snv != 2:
        raise ValueError(f"Esperados 2 links sem SNV, encontrados {n_sem_snv}")

    # Salva CSV
    p_out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(p_out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_LINKS_UF)
        writer.writeheader()
        writer.writerows(linhas_saida)

    # Salva prov
    prov = {
        "script": SCRIPT_RELATIVO,
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "git_commit": obter_git_commit(),
        "entradas": {
            "vmda_modelagem_2024": {
                "caminho": caminho_relativo_ao_repo(p_zip),
                "sha256": calcular_sha256(p_zip),
            },
            "vmda_links_modelos_2024": {
                "caminho": caminho_relativo_ao_repo(p_links_csv),
                "sha256": calcular_sha256(p_links_csv),
            },
        },
        "saida": {
            "caminho": caminho_relativo_ao_repo(p_out_csv),
            "sha256": calcular_sha256(p_out_csv),
        },
        "constantes": {
            "n_links": len(linhas_saida),
            "n_ufs": len(ufs_encontradas),
            "n_regioes": len(regioes_encontradas),
            "n_sem_snv": n_sem_snv,
            "n_snv_conferidos": n_snv_conferidos,
            "n_snv_divergentes": 0,
            "ufs": sorted(ufs_encontradas),
            "regioes": sorted(regioes_encontradas),
        },
    }
    with open(p_out_prov, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return linhas_saida


# ---------------------------------------------------------------------------
# Decisões 6–8: Métricas stdlib de divergência e desempenho
# ---------------------------------------------------------------------------

def mediana_ponderada_km(razoes_e_kms: Sequence[tuple[float, float]]) -> float:
    """Calcula a mediana ponderada por km (Decisão 7).

    Menor razão em que o km acumulado, em ordem crescente de razão, atinge 50% do km.
    """
    if not razoes_e_kms:
        return float("nan")
    ordenados = sorted(razoes_e_kms, key=lambda x: x[0])
    total_km = sum(km for _, km in ordenados)
    if total_km <= 0:
        return float("nan")
    alvo = 0.5 * total_km
    acum = 0.0
    for rz, km in ordenados:
        acum += km
        if acum >= alvo:
            return rz
    return ordenados[-1][0]


def classificar_status_postos(n: int, n_min: int = N_MIN_POSTOS) -> str:
    """Classifica o status de desempenho por contagem de postos avaliados (Decisão 8)."""
    if n >= n_min:
        return "avaliado"
    if n >= 1:
        return "n insuficiente"
    return "sem posto"


def calcular_metricas_desempenho(
    postos: Sequence[dict[str, Any]],
    modelo: str,
) -> tuple[float, float, float, float]:
    """Calcula RMSE, MAE, ME e mediana da razão predito/medido para postos avaliados."""
    medidos = [float(p["vmda_medido"]) for p in postos]
    preditos = [float(p[f"vmda_{modelo}"]) for p in postos]
    errs = [pr - m for pr, m in zip(preditos, medidos)]
    razoes = [pr / m for pr, m in zip(preditos, medidos)]
    n = len(errs)
    rmse = math.sqrt(sum(e**2 for e in errs) / n)
    mae = sum(abs(e) for e in errs) / n
    me = sum(errs) / n
    mediana_razao = percentil(razoes, 50.0)
    return rmse, mae, me, mediana_razao


def calcular_tabela_br_uf(
    linhas_links: Sequence[dict[str, Any]],
    linhas_uf_regiao: Sequence[dict[str, Any]],
    linhas_benchmark: Sequence[dict[str, Any]],
    brs: Sequence[str] = BRS_CL_DNIT,
    modelos: Sequence[str] = MODELOS,
    km_min_ranking: float = KM_MIN_RANKING,
    n_min_postos: int = N_MIN_POSTOS,
) -> list[dict[str, str]]:
    """Gera a tabela analítica completa por BR × UF nos 5 níveis (Decisões 6–9)."""
    # 1. Mapeamento dos links com UF e região
    lookup_uf: dict[str, dict[str, str]] = {
        str(r["id_pnct"]): {
            "uf": str(r["uf"]).strip(),
            "regiao": str(r["regiao"]).strip(),
            "codigo_snv": str(r.get("codigo_snv", "")).strip(),
        }
        for r in linhas_uf_regiao
    }

    # Guarda: cada UF mapeia para exatamente 1 região
    uf_para_regiao: dict[str, str] = {}
    for r in linhas_uf_regiao:
        uf = str(r["uf"]).strip()
        reg = str(r["regiao"]).strip()
        if uf in uf_para_regiao and uf_para_regiao[uf] != reg:
            raise ValueError(f"UF {uf} mapeia para múltiplas regiões: {uf_para_regiao[uf]} e {reg}")
        uf_para_regiao[uf] = reg

    todas_ufs = sorted(uf_para_regiao.keys())
    todas_regioes = sorted(set(uf_para_regiao.values()))
    brs_set = set(brs)

    # 2. Associa links aos seus corredores alvo e UF/região
    links_enriquecidos: list[dict[str, Any]] = []
    for lk in linhas_links:
        pid = str(lk["id_pnct"])
        info = lookup_uf[pid]
        corrs = [c.strip() for c in str(lk.get("corredores", "")).split(";") if c.strip() in brs_set]
        item = dict(lk)
        item["uf"] = info["uf"]
        item["regiao"] = info["regiao"]
        item["corredores_alvo"] = corrs
        links_enriquecidos.append(item)

    # Pares (br, uf) existentes nos links
    pares_br_uf_links: set[tuple[str, str]] = set()
    for lk in links_enriquecidos:
        uf = lk["uf"]
        for b in lk["corredores_alvo"]:
            pares_br_uf_links.add((b, uf))
    pares_br_uf_ordenados = sorted(pares_br_uf_links)

    # 3. Postos do benchmark: recorte 2024 continua (100 postos)
    postos_2024 = [
        r for r in linhas_benchmark
        if r["ano_base"] == "2024" and r["recorte"] == "principal_ge240" and r["tipo"] == "continua"
    ]
    postos_loocv = [r for r in postos_2024 if r["esquema"] == "loocv"]
    postos_bloco = [r for r in postos_2024 if r["esquema"] == "bloco_corredor"]

    if len(postos_loocv) != 100 or len(postos_bloco) != 100:
        raise ValueError(
            f"Esperados 100 postos em LOOCV e 100 em Bloco Corredor, "
            f"obtidos {len(postos_loocv)} e {len(postos_bloco)}"
        )

    # Enriquece postos com a região da UF
    for p in postos_loocv:
        p["regiao"] = uf_para_regiao[p["uf"]]
    for p in postos_bloco:
        p["regiao"] = uf_para_regiao[p["uf"]]

    # 4. Estruturação dos grupos nos 5 níveis
    # nivel, br, uf, regiao, links_do_grupo, postos_loocv_grupo, postos_bloco_grupo
    grupos_definicao: list[tuple[str, str, str, str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]] = []

    # Nível 'br'
    for b in brs:
        lks = [lk for lk in links_enriquecidos if b in lk["corredores_alvo"]]
        pts_l = [p for p in postos_loocv if p["br"] == b]
        pts_b = [p for p in postos_bloco if p["br"] == b]
        grupos_definicao.append(("br", b, "", "", lks, pts_l, pts_b))

    # Nível 'uf'
    for u in todas_ufs:
        lks = [lk for lk in links_enriquecidos if lk["uf"] == u]
        pts_l = [p for p in postos_loocv if p["uf"] == u]
        pts_b = [p for p in postos_bloco if p["uf"] == u]
        grupos_definicao.append(("uf", "", u, uf_para_regiao[u], lks, pts_l, pts_b))

    # Nível 'regiao'
    for r in todas_regioes:
        lks = [lk for lk in links_enriquecidos if lk["regiao"] == r]
        pts_l = [p for p in postos_loocv if p["regiao"] == r]
        pts_b = [p for p in postos_bloco if p["regiao"] == r]
        grupos_definicao.append(("regiao", "", "", r, lks, pts_l, pts_b))

    # Nível 'br_uf'
    for b, u in pares_br_uf_ordenados:
        lks = [lk for lk in links_enriquecidos if b in lk["corredores_alvo"] and lk["uf"] == u]
        pts_l = [p for p in postos_loocv if p["br"] == b and p["uf"] == u]
        pts_b = [p for p in postos_bloco if p["br"] == b and p["uf"] == u]
        grupos_definicao.append(("br_uf", b, u, uf_para_regiao[u], lks, pts_l, pts_b))

    # Nível 'total'
    grupos_definicao.append(("total", "", "", "", list(links_enriquecidos), list(postos_loocv), list(postos_bloco)))

    # Contagens agregadas para a linha TOTAL (Decisão 9)
    ufs_com_link_count = len(todas_ufs)
    ufs_avaliadas_count = sum(1 for u in todas_ufs if sum(1 for p in postos_loocv if p["uf"] == u) >= n_min_postos)
    brs_avaliadas_count = sum(1 for b in brs if sum(1 for p in postos_loocv if p["br"] == b) >= n_min_postos)

    # 5. Cálculo das linhas da tabela por modelo
    linhas_tabela: list[dict[str, str]] = []

    for mod in modelos:
        linhas_do_modelo: list[dict[str, str]] = []
        # Guarda para ranking BR × UF
        ranking_candidatos: list[tuple[int, float]] = []  # (indice_linha_modelo, dev)

        for nivel, b_val, u_val, r_val, lks, pts_l, pts_b in grupos_definicao:
            # 5a. Divergência
            valid = [lk for lk in lks if lk.get("vmda_oficial") and float(lk["vmda_oficial"]) > 0]
            n_links = len(valid)
            km_com_ofc = sum(float(lk["km"]) for lk in valid)

            razoes_kms = [
                (float(lk[f"vmda_{mod}"]) / float(lk["vmda_oficial"]), float(lk["km"]))
                for lk in valid
            ]
            razoes_puras = [rz for rz, _ in razoes_kms]

            med_pond = mediana_ponderada_km(razoes_kms) if razoes_kms else float("nan")
            med_links = percentil(razoes_puras, 50.0) if razoes_puras else float("nan")

            km_menor_067 = sum(km for rz, km in razoes_kms if rz < 0.67)
            km_maior_150 = sum(km for rz, km in razoes_kms if rz > 1.50)

            pct_menor_067 = (100.0 * km_menor_067 / km_com_ofc) if km_com_ofc > 0 else 0.0
            pct_maior_150 = (100.0 * km_maior_150 / km_com_ofc) if km_com_ofc > 0 else 0.0

            # Top 3 links de maior |ln(razão)|
            ranked_links = sorted(
                valid,
                key=lambda lk: abs(math.log(float(lk[f"vmda_{mod}"]) / float(lk["vmda_oficial"]))),
                reverse=True,
            )
            top3 = ranked_links[:3]

            # 5b. Desempenho
            n_postos = len(pts_l)
            status_postos = classificar_status_postos(n_postos, n_min=n_min_postos)

            if status_postos == "avaliado":
                rmse_l, mae_l, me_l, med_rz_l = calcular_metricas_desempenho(pts_l, mod)
                rmse_b, mae_b, me_b, med_rz_b = calcular_metricas_desempenho(pts_b, mod)
                s_rmse_l, s_mae_l, s_me_l, s_med_l = f"{rmse_l:.2f}", f"{mae_l:.2f}", f"{me_l:.2f}", f"{med_rz_l:.3f}"
                s_rmse_b, s_mae_b, s_me_b, s_med_b = f"{rmse_b:.2f}", f"{mae_b:.2f}", f"{me_b:.2f}", f"{med_rz_b:.3f}"
            else:
                s_rmse_l, s_mae_l, s_me_l, s_med_l = "", "", "", ""
                s_rmse_b, s_mae_b, s_me_b, s_med_b = "", "", "", ""

            # 5c. Monta a linha base
            linha: dict[str, str] = {
                "nivel": nivel,
                "br": b_val,
                "uf": u_val,
                "regiao": r_val,
                "modelo": mod,
                "div_n_links": str(n_links),
                "div_km_com_oficial": f"{km_com_ofc:.1f}",
                "div_mediana_razao_pond_km": f"{med_pond:.3f}" if not math.isnan(med_pond) else "",
                "div_mediana_razao_links": f"{med_links:.3f}" if not math.isnan(med_links) else "",
                "div_pct_km_menor_0_67": f"{pct_menor_067:.1f}",
                "div_pct_km_maior_1_50": f"{pct_maior_150:.1f}",
            }

            for i in range(3):
                idx = i + 1
                if i < len(top3):
                    tk = top3[i]
                    ofc_v = float(tk["vmda_oficial"])
                    pred_v = float(tk[f"vmda_{mod}"])
                    rz_v = pred_v / ofc_v
                    linha[f"div_top{idx}_id_pnct"] = str(tk["id_pnct"])
                    linha[f"div_top{idx}_km"] = f"{float(tk['km']):.3f}"
                    linha[f"div_top{idx}_oficial"] = f"{ofc_v:.2f}"
                    linha[f"div_top{idx}_predito"] = f"{pred_v:.2f}"
                    linha[f"div_top{idx}_razao"] = f"{rz_v:.3f}"
                else:
                    linha[f"div_top{idx}_id_pnct"] = ""
                    linha[f"div_top{idx}_km"] = ""
                    linha[f"div_top{idx}_oficial"] = ""
                    linha[f"div_top{idx}_predito"] = ""
                    linha[f"div_top{idx}_razao"] = ""

            linha["div_rank_maior"] = ""
            linha["div_rank_menor"] = ""

            linha["des_n_postos"] = str(n_postos)
            linha["des_status"] = status_postos
            linha["des_rmse_loocv"] = s_rmse_l
            linha["des_mae_loocv"] = s_mae_l
            linha["des_me_loocv"] = s_me_l
            linha["des_mediana_razao_medido_loocv"] = s_med_l
            linha["des_rmse_bloco"] = s_rmse_b
            linha["des_mae_bloco"] = s_mae_b
            linha["des_me_bloco"] = s_me_b
            linha["des_mediana_razao_medido_bloco"] = s_med_b

            if nivel == "total":
                linha["n_ufs_com_link"] = str(ufs_com_link_count)
                linha["n_ufs_desempenho_avaliado"] = str(ufs_avaliadas_count)
                linha["n_brs_desempenho_avaliado"] = str(brs_avaliadas_count)
            else:
                linha["n_ufs_com_link"] = ""
                linha["n_ufs_desempenho_avaliado"] = ""
                linha["n_brs_desempenho_avaliado"] = ""

            # Elegibilidade para o ranking BR × UF
            idx_linha = len(linhas_do_modelo)
            if nivel == "br_uf" and km_com_ofc >= km_min_ranking and not math.isnan(med_pond):
                dev = abs(math.log(med_pond))
                ranking_candidatos.append((idx_linha, dev))

            linhas_do_modelo.append(linha)

        # 5d. Atribui ranks aos pares BR × UF elegíveis (Decisão 7)
        # div_rank_maior: 1 = maior divergência (|ln| decrescente)
        rank_maior_ord = sorted(ranking_candidatos, key=lambda x: -x[1])
        for pos, (idx_l, _) in enumerate(rank_maior_ord, start=1):
            linhas_do_modelo[idx_l]["div_rank_maior"] = str(pos)

        # div_rank_menor: 1 = mais próximo de 1 (|ln| crescente)
        rank_menor_ord = sorted(ranking_candidatos, key=lambda x: x[1])
        for pos, (idx_l, _) in enumerate(rank_menor_ord, start=1):
            linhas_do_modelo[idx_l]["div_rank_menor"] = str(pos)

        linhas_tabela.extend(linhas_do_modelo)

    return linhas_tabela


def prov_leitura_mapa_erro(
    caminho_csv: pathlib.Path,
    caminho_links_csv: pathlib.Path,
    caminho_links_uf_csv: pathlib.Path,
    caminho_benchmark_csv: pathlib.Path,
    caminho_benchmark_metricas_csv: pathlib.Path,
    caminho_resumo_erro_csv: pathlib.Path,
    linhas_tabela: Sequence[dict[str, str]],
) -> dict[str, Any]:
    """Monta metadados do arquivo .prov.json da tabela BR × UF (Decisão 9)."""
    return {
        "script": SCRIPT_RELATIVO,
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "git_commit": obter_git_commit(),
        "entradas": {
            "vmda_links_modelos_2024": {
                "caminho": caminho_relativo_ao_repo(caminho_links_csv),
                "sha256": calcular_sha256(caminho_links_csv),
            },
            "links_uf_regiao_2024": {
                "caminho": caminho_relativo_ao_repo(caminho_links_uf_csv),
                "sha256": calcular_sha256(caminho_links_uf_csv),
            },
            "kriging_benchmark_justo": {
                "caminho": caminho_relativo_ao_repo(caminho_benchmark_csv),
                "sha256": calcular_sha256(caminho_benchmark_csv),
            },
            "kriging_benchmark_justo_metricas": {
                "caminho": caminho_relativo_ao_repo(caminho_benchmark_metricas_csv),
                "sha256": calcular_sha256(caminho_benchmark_metricas_csv),
            },
            "erro_modelos_por_corredor_2024": {
                "caminho": caminho_relativo_ao_repo(caminho_resumo_erro_csv),
                "sha256": calcular_sha256(caminho_resumo_erro_csv),
            },
        },
        "saida": {
            "caminho": caminho_relativo_ao_repo(caminho_csv),
            "sha256": calcular_sha256(caminho_csv),
        },
        "constantes": {
            "modelos": list(MODELOS),
            "niveis": list(NIVEIS),
            "km_min_ranking": KM_MIN_RANKING,
            "n_min_postos": N_MIN_POSTOS,
            "n_linhas": len(linhas_tabela),
            "regras": ["Decisao 5", "Decisao 6", "Decisao 7", "Decisao 8", "Decisao 9"],
        },
    }


def executar(
    caminho_raw_zip: pathlib.Path = DEFAULT_RAW_ZIP,
    caminho_links_csv: pathlib.Path = DEFAULT_LINKS_CSV,
    caminho_links_uf_csv: pathlib.Path = DEFAULT_LINKS_UF_CSV,
    caminho_links_uf_prov: pathlib.Path = DEFAULT_LINKS_UF_PROV,
    caminho_benchmark_csv: pathlib.Path = DEFAULT_BENCHMARK_CSV,
    caminho_benchmark_metricas_csv: pathlib.Path = DEFAULT_BENCHMARK_METRICAS_CSV,
    caminho_resumo_erro_csv: pathlib.Path = DEFAULT_RESUMO_ERRO_CSV,
    caminho_tabela_csv: pathlib.Path = DEFAULT_TABELA_CSV,
    caminho_tabela_prov: pathlib.Path = DEFAULT_TABELA_PROV,
    forcar_extracao_vgeo: bool = False,
) -> None:
    """Executa o pipeline completo: gera links_uf_regiao e tabela BR × UF com provs."""
    # 1. Gera ou verifica links_uf_regiao_2024.csv
    if forcar_extracao_vgeo or not caminho_links_uf_csv.exists() or not caminho_links_uf_prov.exists():
        print("→ 1. Extraindo UF e grande região dos links a partir da camada VGeo 2024 (Decisão 5)...")
        extrair_links_uf_regiao(
            caminho_raw_zip=caminho_raw_zip,
            caminho_links_csv=caminho_links_csv,
            caminho_saida_csv=caminho_links_uf_csv,
            caminho_saida_prov=caminho_links_uf_prov,
        )
        print(f"   Salvo: {caminho_links_uf_csv} (+ .prov.json)")
    else:
        print(f"→ 1. Reusando {caminho_links_uf_csv} já existente.")

    # 2. Gera a tabela BR × UF (100% stdlib)
    print("→ 2. Calculando tabela de leitura do mapa de erro por BR × UF (Decisões 6–9)...")
    with open(caminho_links_csv, encoding="utf-8") as f:
        linhas_links = list(csv.DictReader(f))
    with open(caminho_links_uf_csv, encoding="utf-8") as f:
        linhas_links_uf = list(csv.DictReader(f))
    with open(caminho_benchmark_csv, encoding="utf-8") as f:
        linhas_benchmark = list(csv.DictReader(f))

    linhas_tabela = calcular_tabela_br_uf(
        linhas_links=linhas_links,
        linhas_uf_regiao=linhas_links_uf,
        linhas_benchmark=linhas_benchmark,
    )

    caminho_tabela_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho_tabela_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_TABELA)
        writer.writeheader()
        writer.writerows(linhas_tabela)

    prov_tab = prov_leitura_mapa_erro(
        caminho_csv=caminho_tabela_csv,
        caminho_links_csv=caminho_links_csv,
        caminho_links_uf_csv=caminho_links_uf_csv,
        caminho_benchmark_csv=caminho_benchmark_csv,
        caminho_benchmark_metricas_csv=caminho_benchmark_metricas_csv,
        caminho_resumo_erro_csv=caminho_resumo_erro_csv,
        linhas_tabela=linhas_tabela,
    )
    with open(caminho_tabela_prov, "w", encoding="utf-8") as f:
        json.dump(prov_tab, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"   Salvo: {caminho_tabela_csv} ({len(linhas_tabela)} linhas) (+ .prov.json)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera links_uf_regiao_2024 e leitura_mapa_erro_2024_por_br_uf.")
    parser.add_argument("--forcar-vgeo", action="store_true", help="Força releitura do shapefile bruto VGeo.")
    args = parser.parse_args()

    executar(forcar_extracao_vgeo=args.forcar_vgeo)


if __name__ == "__main__":
    main()
