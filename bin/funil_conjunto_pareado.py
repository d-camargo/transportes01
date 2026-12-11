#!/usr/bin/env python3
"""Funil consolidado do conjunto pareado do Bloco Corredor 2025 (R14-01, parecer 14).

Levanta a composição do conjunto pareado rede × euclidiano do Bloco Corredor 2025
(2025_nt, principal_ge240, n = 62, ΔGEH −4,6032) e reconcilia com o benchmark de
rede 2025 (C2 limpo, 33 postos, 17 sem predição em rede).

Gera:
- bases/pnct-vmda/resultados/funil_conjunto_pareado.csv + .prov.json
- bases/pnct-vmda/resultados/funil_conjunto_pareado_postos.csv + .prov.json

Decisões 1 a 6 de PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
from typing import Any, Sequence

# Raiz do repositório
ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Helpers da infraestrutura existente (stdlib-only)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    obter_git_commit,
)
from bin.pnct_caminhos import (
    eh_cl_dnit,
    linhagem as pnct_linhagem,
    resultados_dir as pnct_resultados_dir,
)
from bin.kriging_benchmark_justo import (
    bloco_oficial,
    dias_para_corte,
    obter_dias,
    um_posto_por_link,
)

# Caminhos padrão (Decisões 1 e 5)
RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados"

CSV_JUSTO = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
CSV_MEDIDO = RESULTADOS_DIR / "kriging_benchmark_justo_medido.csv"
CSV_FUNIL = RESULTADOS_DIR / "kriging_benchmark_justo_funil.csv"
CSV_JUSTO_METRICAS = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.csv"
CSV_NET_2025 = RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"
CSV_NET_METRICAS = RESULTADOS_DIR / "network_kriging_benchmark_2025_metricas.csv"
CSV_LIMPO_2025 = RESULTADOS_DIR / "kriging_benchmark_limpo_2025.csv"

SAIDA_FUNIL_CSV = RESULTADOS_DIR / "funil_conjunto_pareado.csv"
SAIDA_FUNIL_PROV = RESULTADOS_DIR / "funil_conjunto_pareado.prov.json"
SAIDA_POSTOS_CSV = RESULTADOS_DIR / "funil_conjunto_pareado_postos.csv"
SAIDA_POSTOS_PROV = RESULTADOS_DIR / "funil_conjunto_pareado_postos.prov.json"

SCRIPT = "bin/funil_conjunto_pareado.py"

COLUNAS_FUNIL = [
    "bloco",
    "ordem",
    "etapa",
    "criterio_2024",
    "criterio_2025",
    "n_2024",
    "n_2025",
    "fonte",
]

COLUNAS_POSTOS = [
    "id_posto",
    "br",
    "em_rede_c2_2025",
    "motivo_rede_bloco_2025",
    "em_par_justo_2025",
    "em_par_justo_2024",
    "em_estrito_justo_2025",
    "etapa_descarte_justo_2025",
    "etapa_descarte_justo_2024",
]

# Linhagens cl_dnit: sem benchmark de rede C2 2025 e sem recorte estrito_ge300
# (Decisão 5 do plano cl_dnit: só o recorte principal_ge240). O arquivo posto a
# posto reduz-se aos pares do benchmark justo nos dois anos-base.
COLUNAS_POSTOS_CL_DNIT = [
    "id_posto",
    "br",
    "em_par_justo_2024",
    "em_par_justo_2025",
]


def gravar_csv_atomico(
    caminho_final: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[dict[str, Any]],
) -> str:
    """Grava CSV de forma atômica (tmp + os.replace) e retorna seu SHA-256."""
    caminho_final.parent.mkdir(parents=True, exist_ok=True)
    caminho_tmp = caminho_final.with_name(f"{caminho_final.name}.tmp.{os.getpid()}")
    try:
        with open(caminho_tmp, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(colunas))
            writer.writeheader()
            writer.writerows(linhas)
        os.replace(caminho_tmp, caminho_final)
    finally:
        if caminho_tmp.exists():
            try:
                caminho_tmp.unlink()
            except OSError:
                pass
    return calcular_sha256(caminho_final)


def gravar_json_atomico(caminho_final: pathlib.Path, dados: dict[str, Any]) -> None:
    """Grava JSON de forma atômica (tmp + os.replace)."""
    caminho_final.parent.mkdir(parents=True, exist_ok=True)
    caminho_tmp = caminho_final.with_name(f"{caminho_final.name}.tmp.{os.getpid()}")
    try:
        conteudo = json.dumps(dados, indent=2, ensure_ascii=False) + "\n"
        caminho_tmp.write_text(conteudo, encoding="utf-8")
        os.replace(caminho_tmp, caminho_final)
    finally:
        if caminho_tmp.exists():
            try:
                caminho_tmp.unlink()
            except OSError:
                pass


def ler_csv_dicts(caminho: pathlib.Path) -> list[dict[str, str]]:
    """Lê CSV completo como lista de dicionários string -> string."""
    with open(caminho, mode="r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def classificar_descarte_posto(
    pid: str,
    medido_dict: dict[str, dict[str, Any]],
    postos_par: set[str],
    postos_um_link: set[str],
    ano_base: str,
) -> str:
    """Identifica a primeira etapa de descarte no funil principal_ge240 (Decisão 4)."""
    if pid in postos_par:
        return ""
    if pid not in medido_dict:
        return "ausente de _medido"
    p = medido_dict[pid]
    if not p.get("vmda_oficial", "").strip():
        return "sem VMDa oficial"
    if obter_dias(p, ano_base) < 7:
        return "< 7"
    if dias_para_corte(p, ano_base, 240) < 240:
        return "< 240"
    if bloco_oficial(p.get("classifica")) == "excluir":
        return "Não Simulável"
    if pid not in postos_um_link:
        return "perdeu desempate"
    return "não projetado"


def construir_entradas_manifest(
    caminhos: list[pathlib.Path], commit: str
) -> dict[str, dict[str, Any]]:
    """Monta o bloco 'entradas' com sha256 e caminho relativo."""
    entradas: dict[str, dict[str, Any]] = {}
    for caminho in caminhos:
        chave = caminho.stem
        entradas[chave] = {
            "caminho": caminho_relativo_ao_repo(caminho),
            "sha256": calcular_sha256(caminho),
            "commit": commit,
        }
    return entradas


def _funil_linha_cl_dnit(
    linhas_funil: list[dict[str, str]], ano: str, ordem: int
) -> dict[str, str]:
    """Linha do funil cl_dnit para (ano, ordem); KeyError se ausente."""
    for r in linhas_funil:
        if r["ano_base"] == ano and int(r["ordem"]) == ordem:
            return r
    raise KeyError(f"Etapa de ordem {ordem} não encontrada no funil para ano {ano} (linhagem cl_dnit)")


def executar_cl_dnit(
    caminho_justo: pathlib.Path,
    caminho_medido: pathlib.Path,
    caminho_funil: pathlib.Path,
    caminho_justo_metricas: pathlib.Path,
    saida_funil_csv: pathlib.Path,
    saida_funil_prov: pathlib.Path,
    saida_postos_csv: pathlib.Path,
    saida_postos_prov: pathlib.Path,
) -> dict[str, Any]:
    """Funil consolidado do conjunto pareado para as linhagens cl_dnit.

    Diferenças conscientes em relação às linhagens antigas (plano cl_dnit):
    - o funil do benchmark tem as ordens 1-6 próprias (rede VGeo, 10 BRs da
      Decisão 0) e o ramo 11 = principal_ge240; NÃO existem o recorte
      estrito_ge300 nem o benchmark de rede C2 2025, então os blocos
      justo_cadeia_funil, rede_c2_2025, intersecao e reconciliacao não se
      aplicam e não são gerados;
    - a guarda de consistência recalcula o >= 240 dias do _medido contra a
      ordem 4 do funil (na linhagem antiga era a ordem 6).
    """
    linhas_justo = ler_csv_dicts(caminho_justo)
    linhas_medido = ler_csv_dicts(caminho_medido)
    linhas_funil = ler_csv_dicts(caminho_funil)
    linhas_metricas = ler_csv_dicts(caminho_justo_metricas)

    medido_por_ano: dict[str, dict[str, dict[str, str]]] = {
        "2024": {},
        "2025_nt": {},
    }
    for r in linhas_medido:
        medido_por_ano.setdefault(r["ano_base"], {})[r["id_posto"]] = r

    def _principal(ano: str, esquema: str) -> list[dict[str, str]]:
        return [
            r for r in linhas_justo
            if r["ano_base"] == ano and r["recorte"] == "principal_ge240" and r["esquema"] == esquema
        ]

    principal = {
        (ano, esq): _principal(ano, esq)
        for ano in ("2024", "2025_nt")
        for esq in ("loocv", "bloco_corredor")
    }
    pids_principal = {
        (ano, esq): {r["id_posto"] for r in principal[(ano, esq)]}
        for (ano, esq) in principal
    }

    # Guardas (Decisão 3 do R14-01, adaptadas ao funil cl_dnit)
    guardas: dict[str, Any] = {}
    for ano in ("2024", "2025_nt"):
        linha_ordem4 = _funil_linha_cl_dnit(linhas_funil, ano, 4)
        n_funil_240 = int(linha_ordem4["n_postos"])
        # cl_dnit conta dias na janela (dias_janela) para os dois anos-base —
        # o _medido da linhagem não popula dias_ficha/dias_vmdm_civil.
        com_ofc = [r for r in medido_por_ano[ano].values() if r["vmda_oficial"].strip()]
        ge7 = [r for r in com_ofc if int(r["dias_janela"]) >= 7]
        ge240 = [r for r in ge7 if int(r["dias_janela"]) >= 240]
        if len(ge240) != n_funil_240:
            raise ValueError(
                f"Guarda 1 falhou ({ano}): etapa ordem 4 (>= 240 dias) recomputada ({len(ge240)}) "
                f"!= funil ({n_funil_240})"
            )
        guardas[f"g1_ge240_{ano}"] = {"funil_ordem4": n_funil_240, "recomputado_medido": len(ge240)}

        pids_loocv = pids_principal[(ano, "loocv")]
        if len(pids_loocv) != len(principal[(ano, "loocv")]):
            raise ValueError(f"Guarda 2 falhou ({ano}): id_posto duplicado no LOOCV principal")
        links_alvos = {r["id_pnct"] for r in principal[(ano, "loocv")]}
        if len(links_alvos) != len(principal[(ano, "loocv")]):
            raise ValueError(
                f"Guarda 2 falhou ({ano}): mais de um alvo por link no recorte principal"
            )
        guardas[f"g2_um_por_link_{ano}"] = {"alvos": len(pids_loocv), "links": len(links_alvos)}

        linha_ramo11 = _funil_linha_cl_dnit(linhas_funil, ano, 11)
        if int(linha_ramo11["n_postos"]) != len(pids_loocv):
            raise ValueError(
                f"Guarda 3 falhou ({ano}): ramo 11 ({linha_ramo11['n_postos']}) != postos do recorte ({len(pids_loocv)})"
            )
        guardas[f"g3_ramo11_{ano}"] = {
            "ramo11": int(linha_ramo11["n_postos"]),
            "recorte": len(pids_loocv),
        }

    delta_geh_linha = None
    for r in linhas_metricas:
        if (
            r["ano_base"] == "2025_nt"
            and r["recorte"] == "principal_ge240"
            and r["esquema"] == "bloco_corredor"
            and r["modelo"] == "rede_exp"
            and r["comparador"] == "euclid_c2"
            and r["tipo"] == "continua"
            and r["bloco_oficial"] == "todos"
        ):
            delta_geh_linha = r
            break
    if not delta_geh_linha:
        raise ValueError("Linha delta_geh não encontrada em kriging_benchmark_justo_metricas.csv (cl_dnit)")
    n_par_metricas = int(delta_geh_linha["n"])
    if n_par_metricas != len(pids_principal[("2025_nt", "bloco_corredor")]):
        raise ValueError(
            f"Guarda 4 falhou: postos no par ({len(pids_principal[('2025_nt', 'bloco_corredor')])}) "
            f"!= n da métrica ({n_par_metricas})"
        )
    guardas["g4_par_metricas_2025"] = {
        "n_metricas": n_par_metricas,
        "delta_geh": str(delta_geh_linha["delta_geh"]).strip(),
        "n_par_benchmark": len(pids_principal[("2025_nt", "bloco_corredor")]),
    }

    # Bloco justo_principal_ge240: ordens 1-6 do funil cl_dnit + pares do justo
    linhas_tabela_funil: list[dict[str, Any]] = []
    bloco_justo = "justo_principal_ge240"
    for ordem in (1, 2, 3, 4, 5, 6):
        l24 = _funil_linha_cl_dnit(linhas_funil, "2024", ordem)
        l25 = _funil_linha_cl_dnit(linhas_funil, "2025_nt", ordem)
        linhas_tabela_funil.append({
            "bloco": bloco_justo,
            "ordem": ordem,
            "etapa": l24["etapa"],
            "criterio_2024": l24["regra"],
            "criterio_2025": l25["regra"],
            "n_2024": int(l24["n_postos"]),
            "n_2025": int(l25["n_postos"]),
            "fonte": f"kriging_benchmark_justo_funil.csv:ordem={ordem}",
        })
    for ordem, esquema in ((7, "loocv"), (8, "bloco_corredor")):
        n24 = len([r for r in principal[("2024", esquema)] if r["delta_geh_rede_vs_euclid_c2"].strip()])
        n25 = len([r for r in principal[("2025_nt", esquema)] if r["delta_geh_rede_vs_euclid_c2"].strip()])
        linhas_tabela_funil.append({
            "bloco": bloco_justo,
            "ordem": ordem,
            "etapa": f"par rede × euclid_c2 no {esquema}",
            "criterio_2024": "postos com delta_geh_rede_vs_euclid_c2 preenchido",
            "criterio_2025": "postos com delta_geh_rede_vs_euclid_c2 preenchido",
            "n_2024": n24,
            "n_2025": n25,
            "fonte": f"kriging_benchmark_justo.csv:esquema={esquema},recorte=principal_ge240",
        })

    # Posto a posto: uniao dos pares 2024 x 2025
    mapa_br: dict[str, str] = {}
    for (ano, esq), rows in principal.items():
        for r in rows:
            mapa_br.setdefault(r["id_posto"], r.get("br", ""))
    uniao_pids = sorted(
        pids_principal[("2024", "bloco_corredor")] | pids_principal[("2025_nt", "bloco_corredor")]
    )
    linhas_tabela_postos: list[dict[str, Any]] = [
        {
            "id_posto": pid,
            "br": mapa_br.get(pid, ""),
            "em_par_justo_2024": 1 if pid in pids_principal[("2024", "bloco_corredor")] else 0,
            "em_par_justo_2025": 1 if pid in pids_principal[("2025_nt", "bloco_corredor")] else 0,
        }
        for pid in uniao_pids
    ]

    sha_funil_csv = gravar_csv_atomico(saida_funil_csv, COLUNAS_FUNIL, linhas_tabela_funil)
    sha_postos_csv = gravar_csv_atomico(saida_postos_csv, COLUNAS_POSTOS_CL_DNIT, linhas_tabela_postos)

    commit = obter_git_commit(ROOT)
    entradas = construir_entradas_manifest(
        [caminho_justo, caminho_medido, caminho_funil, caminho_justo_metricas],
        commit,
    )
    prov_comum = {
        "script": SCRIPT,
        "commit": commit,
        "entradas": entradas,
        "constantes": {
            "dias_min_principal": 240,
            "tol_proj_m": 50.0,
            "nota": (
                "linhagem cl_dnit: sem recorte estrito_ge300 e sem benchmark de rede C2 2025 "
                "(blocos justo_cadeia_funil, rede_c2_2025, intersecao e reconciliacao não se aplicam)"
            ),
        },
        "guardas": guardas,
        "versoes": {},
    }
    prov_funil = {
        **prov_comum,
        "gerado_em": _timestamp_reaproveitado(saida_funil_prov, sha_funil_csv),
        "csv_sha256": sha_funil_csv,
        "sha256": sha_funil_csv,
        "linhas": len(linhas_tabela_funil),
    }
    gravar_json_atomico(saida_funil_prov, prov_funil)
    prov_postos = {
        **prov_comum,
        "gerado_em": _timestamp_reaproveitado(saida_postos_prov, sha_postos_csv),
        "constantes": {
            **prov_comum["constantes"],
            "n_uniao_postos": len(linhas_tabela_postos),
            "n_justo_principal_2024": len(pids_principal[("2024", "bloco_corredor")]),
            "n_justo_principal_2025": len(pids_principal[("2025_nt", "bloco_corredor")]),
        },
        "csv_sha256": sha_postos_csv,
        "sha256": sha_postos_csv,
        "linhas": len(linhas_tabela_postos),
    }
    gravar_json_atomico(saida_postos_prov, prov_postos)

    return {
        "linhas_funil": len(linhas_tabela_funil),
        "linhas_postos": len(linhas_tabela_postos),
        "sha_funil": sha_funil_csv,
        "sha_postos": sha_postos_csv,
        "saida_funil_csv": saida_funil_csv,
        "saida_funil_prov": saida_funil_prov,
        "saida_postos_csv": saida_postos_csv,
        "saida_postos_prov": saida_postos_prov,
    }


def executar(
    caminho_justo: pathlib.Path | None = None,
    caminho_medido: pathlib.Path | None = None,
    caminho_funil: pathlib.Path | None = None,
    caminho_justo_metricas: pathlib.Path | None = None,
    caminho_net_2025: pathlib.Path = CSV_NET_2025,
    caminho_net_metricas: pathlib.Path = CSV_NET_METRICAS,
    caminho_limpo_2025: pathlib.Path = CSV_LIMPO_2025,
    saida_funil_csv: pathlib.Path | None = None,
    saida_funil_prov: pathlib.Path | None = None,
    saida_postos_csv: pathlib.Path | None = None,
    saida_postos_prov: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Executa a construção e auditoria do funil conjunto pareado (Decisões 1 a 6)."""
    res_dir = pnct_resultados_dir()
    if caminho_justo is None:
        caminho_justo = res_dir / "kriging_benchmark_justo.csv"
    if caminho_medido is None:
        caminho_medido = res_dir / "kriging_benchmark_justo_medido.csv"
    if caminho_funil is None:
        caminho_funil = res_dir / "kriging_benchmark_justo_funil.csv"
    if caminho_justo_metricas is None:
        caminho_justo_metricas = res_dir / "kriging_benchmark_justo_metricas.csv"
    if saida_funil_csv is None:
        saida_funil_csv = res_dir / "funil_conjunto_pareado.csv"
    if saida_funil_prov is None:
        saida_funil_prov = res_dir / "funil_conjunto_pareado.prov.json"
    if saida_postos_csv is None:
        saida_postos_csv = res_dir / "funil_conjunto_pareado_postos.csv"
    if saida_postos_prov is None:
        saida_postos_prov = res_dir / "funil_conjunto_pareado_postos.prov.json"
    # Linhagens cl_dnit: funil e guardas proprios (sem estrito_ge300 e sem
    # benchmark de rede C2 2025) — ver executar_cl_dnit.
    if eh_cl_dnit(pnct_linhagem()):
        return executar_cl_dnit(
            caminho_justo=caminho_justo,
            caminho_medido=caminho_medido,
            caminho_funil=caminho_funil,
            caminho_justo_metricas=caminho_justo_metricas,
            saida_funil_csv=saida_funil_csv,
            saida_funil_prov=saida_funil_prov,
            saida_postos_csv=saida_postos_csv,
            saida_postos_prov=saida_postos_prov,
        )
    # 1. Leitura dos dados de entrada
    linhas_justo = ler_csv_dicts(caminho_justo)
    linhas_medido = ler_csv_dicts(caminho_medido)
    linhas_funil = ler_csv_dicts(caminho_funil)
    linhas_justo_metricas = ler_csv_dicts(caminho_justo_metricas)
    linhas_net_2025 = ler_csv_dicts(caminho_net_2025)
    linhas_net_metricas = ler_csv_dicts(caminho_net_metricas)
    linhas_limpo_2025 = ler_csv_dicts(caminho_limpo_2025)

    # Dicionários e recortes
    medido_2024 = {r["id_posto"]: r for r in linhas_medido if r["ano_base"] == "2024"}
    medido_2025 = {r["id_posto"]: r for r in linhas_medido if r["ano_base"] == "2025_nt"}

    justo_principal_2024_bc = [
        r
        for r in linhas_justo
        if r["ano_base"] == "2024"
        and r["recorte"] == "principal_ge240"
        and r["esquema"] == "bloco_corredor"
    ]
    justo_principal_2025_bc = [
        r
        for r in linhas_justo
        if r["ano_base"] == "2025_nt"
        and r["recorte"] == "principal_ge240"
        and r["esquema"] == "bloco_corredor"
    ]

    justo_principal_2024_loocv = [
        r
        for r in linhas_justo
        if r["ano_base"] == "2024"
        and r["recorte"] == "principal_ge240"
        and r["esquema"] == "loocv"
    ]
    justo_principal_2025_loocv = [
        r
        for r in linhas_justo
        if r["ano_base"] == "2025_nt"
        and r["recorte"] == "principal_ge240"
        and r["esquema"] == "loocv"
    ]

    justo_estrito_2024_bc = [
        r
        for r in linhas_justo
        if r["ano_base"] == "2024"
        and r["recorte"] == "estrito_ge300"
        and r["esquema"] == "bloco_corredor"
    ]
    justo_estrito_2025_bc = [
        r
        for r in linhas_justo
        if r["ano_base"] == "2025_nt"
        and r["recorte"] == "estrito_ge300"
        and r["esquema"] == "bloco_corredor"
    ]

    pids_principal_2024 = set(r["id_posto"] for r in justo_principal_2024_bc)
    pids_principal_2025 = set(r["id_posto"] for r in justo_principal_2025_bc)
    pids_estrito_2024 = set(r["id_posto"] for r in justo_estrito_2024_bc)
    pids_estrito_2025 = set(r["id_posto"] for r in justo_estrito_2025_bc)

    # Benchmark de rede 2025 (C2 limpo)
    net_bloco = [
        r
        for r in linhas_net_2025
        if r["esquema"] == "bloco_corredor" and r["recorte"] == "todos"
    ]
    net_loocv = [
        r
        for r in linhas_net_2025
        if r["esquema"] == "loocv" and r["recorte"] == "todos"
    ]

    pids_net_c2_2025 = set(r["id_posto"] for r in net_bloco)
    net_com_z = [r for r in net_bloco if r["z_rede_exp"].strip() != ""]
    net_sem_z = [r for r in net_bloco if r["z_rede_exp"].strip() == ""]
    pids_sem_rede_bloco = set(r["id_posto"] for r in net_sem_z)

    net_ajuste_falhou = [
        r for r in net_sem_z if r["motivo_rede_exp"] == "ajuste_falhou"
    ]
    net_cov_nao_pd = [
        r for r in net_sem_z if r["motivo_rede_exp"] == "covariancia_nao_pd"
    ]

    # Recomputação sobre _medido (Decisão 1 e 2)
    def _recomputar_passos_medido(
        m_dict: dict[str, dict[str, Any]], ano_base: str
    ) -> tuple[int, int, int, set[str]]:
        com_ofc = [r for r in m_dict.values() if r["vmda_oficial"].strip()]
        ge7 = [r for r in com_ofc if obter_dias(r, ano_base) >= 7]
        ge240 = [r for r in ge7 if dias_para_corte(r, ano_base, 240) >= 240]
        sem_ns = [
            r for r in ge240 if bloco_oficial(r.get("classifica")) != "excluir"
        ]
        um_link = um_posto_por_link(sem_ns, ano_base)
        return len(ge240), len(sem_ns), len(um_link), set(r["id_posto"] for r in um_link)

    n_recomp_ge240_2024, n_recomp_ns_2024, n_recomp_link_2024, pids_um_link_2024 = (
        _recomputar_passos_medido(medido_2024, "2024")
    )
    n_recomp_ge240_2025, n_recomp_ns_2025, n_recomp_link_2025, pids_um_link_2025 = (
        _recomputar_passos_medido(medido_2025, "2025_nt")
    )

    # Leituras de _funil.csv
    def _funil_val(ano: str, ordem: int) -> int:
        for r in linhas_funil:
            if r["ano_base"] == ano and int(r["ordem"]) == ordem:
                return int(r["n_postos"])
        raise KeyError(f"Etapa de ordem {ordem} não encontrada no funil para ano {ano}")

    n_funil_etapa4_2024 = _funil_val("2024", 4)
    n_funil_etapa4_2025 = _funil_val("2025_nt", 4)
    n_funil_etapa6_2024 = _funil_val("2024", 6)
    n_funil_etapa6_2025 = _funil_val("2025_nt", 6)
    n_funil_etapa10_2024 = _funil_val("2024", 10)
    n_funil_etapa10_2025 = _funil_val("2025_nt", 10)
    n_funil_ramo11_2024 = _funil_val("2024", 11)
    n_funil_ramo11_2025 = _funil_val("2025_nt", 11)

    # Métrica ΔGEH −4,6032 do justo
    delta_geh_linha = None
    for r in linhas_justo_metricas:
        if (
            r["ano_base"] == "2025_nt"
            and r["recorte"] == "principal_ge240"
            and r["esquema"] == "bloco_corredor"
            and r["modelo"] == "rede_exp"
            and r["comparador"] == "euclid_c2"
            and r["tipo"] == "continua"
            and r["bloco_oficial"] == "todos"
        ):
            delta_geh_linha = r
            break
    if not delta_geh_linha:
        raise ValueError("Linha delta_geh -4.6032 não encontrada em kriging_benchmark_justo_metricas.csv")

    n_par_justo_metricas_2025 = int(delta_geh_linha["n"])
    delta_geh_val_str = str(delta_geh_linha["delta_geh"]).strip()

    # Métrica de rede 2025 bloco_corredor
    n_par_net_metricas = None
    for r in linhas_net_metricas:
        if (
            r["esquema"] == "bloco_corredor"
            and r["recorte"] == "todos"
            and r["modelo"] == "rede_exp"
            and r["metrica"] == "rmse"
        ):
            n_par_net_metricas = int(r["n"])
            break
    if n_par_net_metricas is None:
        raise ValueError("Métrica rmse de rede no bloco_corredor não encontrada em network_kriging_benchmark_2025_metricas.csv")

    # 2. Guardas duras (Decisão 3)
    if n_recomp_ge240_2024 != n_funil_etapa6_2024:
        raise ValueError(
            f"Guarda 1 falhou (2024): etapa >= 240 recomputada ({n_recomp_ge240_2024}) != funil ({n_funil_etapa6_2024})"
        )
    if n_recomp_ge240_2025 != n_funil_etapa6_2025:
        raise ValueError(
            f"Guarda 1 falhou (2025_nt): etapa >= 240 recomputada ({n_recomp_ge240_2025}) != funil ({n_funil_etapa6_2025})"
        )

    if not pids_principal_2024.issubset(pids_um_link_2024):
        raise ValueError("Guarda 2 falhou: ramo principal 2024 não é subconjunto de '1 posto por link'")
    if not pids_principal_2025.issubset(pids_um_link_2025):
        raise ValueError("Guarda 2 falhou: ramo principal 2025 não é subconjunto de '1 posto por link'")

    if n_funil_ramo11_2024 != len(pids_principal_2024):
        raise ValueError(
            f"Guarda 3 falhou (2024): ramo 11 ({n_funil_ramo11_2024}) != postos do recorte ({len(pids_principal_2024)})"
        )
    if n_funil_ramo11_2025 != len(pids_principal_2025):
        raise ValueError(
            f"Guarda 3 falhou (2025_nt): ramo 11 ({n_funil_ramo11_2025}) != postos do recorte ({len(pids_principal_2025)})"
        )

    if len(pids_principal_2025) != n_par_justo_metricas_2025:
        raise ValueError(
            f"Guarda 4 falhou: postos no par ({len(pids_principal_2025)}) != n da métrica justa ({n_par_justo_metricas_2025})"
        )

    if n_funil_etapa10_2024 != len(pids_estrito_2024):
        raise ValueError(
            f"Guarda 5 falhou (2024): etapa 10 do funil ({n_funil_etapa10_2024}) != estrito_ge300 ({len(pids_estrito_2024)})"
        )
    if n_funil_etapa10_2025 != len(pids_estrito_2025):
        raise ValueError(
            f"Guarda 5 falhou (2025_nt): etapa 10 do funil ({n_funil_etapa10_2025}) != estrito_ge300 ({len(pids_estrito_2025)})"
        )

    # 16 + 17 = 33 derivado da fatia, nunca digitado
    if len(net_com_z) + len(net_sem_z) != len(net_bloco):
        raise ValueError(
            f"Guarda 6 falhou: {len(net_com_z)} (com z) + {len(net_sem_z)} (sem z) != {len(net_bloco)} (total fatia)"
        )

    # 3. Montagem das linhas do funil consolidado (Decisão 2)
    linhas_tabela_funil: list[dict[str, Any]] = []

    # Bloco: justo_principal_ge240
    bloco_justo = "justo_principal_ge240"
    etapas_1a5 = [
        (1, "cadastro", "postos contínuos cadastrados no PNCT", "postos contínuos cadastrados no PNCT", "kriging_benchmark_justo_funil.csv:etapa=cadastro"),
        (2, "casado", "posto casado a link rodoviário", "posto casado a link rodoviário", "kriging_benchmark_justo_funil.csv:etapa=casado"),
        (3, "nos corredores", "link pertencente aos 10 corredores", "link pertencente aos 10 corredores", "kriging_benchmark_justo_funil.csv:etapa=nos corredores"),
        (
            4,
            "link com VMDa oficial do ano",
            "link com VMDa oficial publicado na camada VGeo (ano civil 2024, ano_camada=2024)",
            "link com VMDa oficial publicado na camada VGeo (janela jul/2024–jun/2025, ano_camada=2025)",
            "kriging_benchmark_justo_funil.csv:etapa=link com VMDa oficial do ano",
        ),
        (5, "medição ≥ 7 dias", "medição válida com pelo menos 7 dias", "medição válida com pelo menos 7 dias", "kriging_benchmark_justo_funil.csv:etapa=medição ≥ 7 dias"),
    ]
    for ord_num, et_nome, crit_24, crit_25, fonte_str in etapas_1a5:
        linhas_tabela_funil.append({
            "bloco": bloco_justo,
            "ordem": ord_num,
            "etapa": et_nome,
            "criterio_2024": crit_24,
            "criterio_2025": crit_25,
            "n_2024": _funil_val("2024", ord_num),
            "n_2025": _funil_val("2025_nt", ord_num),
            "fonte": fonte_str,
        })

    linhas_tabela_funil.append({
        "bloco": bloco_justo,
        "ordem": 6,
        "etapa": "≥ 240 dias",
        "criterio_2024": "`diasConsiderados` da ficha anual 2024",
        "criterio_2025": "ΣNºDias `_vmdm` jul/2024–jun/2025",
        "n_2024": n_recomp_ge240_2024,
        "n_2025": n_recomp_ge240_2025,
        "fonte": "recomputado:dias_para_corte>=240",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_justo,
        "ordem": 7,
        "etapa": "Não Simulável excluído",
        "criterio_2024": "exclusão de trechos Não Simuláveis ou Travessia",
        "criterio_2025": "exclusão de trechos Não Simuláveis ou Travessia",
        "n_2024": n_recomp_ns_2024,
        "n_2025": n_recomp_ns_2025,
        "fonte": "recomputado:bloco_oficial!=excluir",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_justo,
        "ordem": 8,
        "etapa": "1 posto por link",
        "criterio_2024": "desempate de links com múltiplos postos (maior dias, menor id_posto)",
        "criterio_2025": "desempate de links com múltiplos postos (maior dias, menor id_posto)",
        "n_2024": n_recomp_link_2024,
        "n_2025": n_recomp_link_2025,
        "fonte": "recomputado:um_posto_por_link",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_justo,
        "ordem": 9,
        "etapa": "projetado na rede",
        "criterio_2024": "inferido: posto da etapa anterior ausente do recorte; projeção ≤ 50 m na componente principal, lida do SNV em `raw/`",
        "criterio_2025": "inferido: posto da etapa anterior ausente do recorte; projeção ≤ 50 m na componente principal, lida do SNV em `raw/`",
        "n_2024": n_funil_ramo11_2024,
        "n_2025": n_funil_ramo11_2025,
        "fonte": "kriging_benchmark_justo_funil.csv:ramo_principal_ge240",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_justo,
        "ordem": 10,
        "etapa": "par rede × euclid_c2 no LOOCV",
        "criterio_2024": "postos com delta_geh_rede_vs_euclid_c2 preenchido no LOOCV",
        "criterio_2025": "postos com delta_geh_rede_vs_euclid_c2 preenchido no LOOCV",
        "n_2024": len([r for r in justo_principal_2024_loocv if r["delta_geh_rede_vs_euclid_c2"].strip()]),
        "n_2025": len([r for r in justo_principal_2025_loocv if r["delta_geh_rede_vs_euclid_c2"].strip()]),
        "fonte": "kriging_benchmark_justo.csv:esquema=loocv,recorte=principal_ge240",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_justo,
        "ordem": 11,
        "etapa": "par rede × euclid_c2 no bloco_corredor",
        "criterio_2024": "postos com delta_geh_rede_vs_euclid_c2 preenchido no bloco_corredor",
        "criterio_2025": "postos com delta_geh_rede_vs_euclid_c2 preenchido no bloco_corredor",
        "n_2024": len([r for r in justo_principal_2024_bc if r["delta_geh_rede_vs_euclid_c2"].strip()]),
        "n_2025": len([r for r in justo_principal_2025_bc if r["delta_geh_rede_vs_euclid_c2"].strip()]),
        "fonte": "kriging_benchmark_justo.csv:esquema=bloco_corredor,recorte=principal_ge240",
    })

    # Bloco: justo_cadeia_funil
    bloco_cadeia = "justo_cadeia_funil"
    etapas_cadeia = [
        (1, 6, "≥ 240", "representatividade mínima DNIT (≥ 240 dias)", "representatividade mínima DNIT (≥ 240 dias)"),
        (2, 7, "≥ 300", "representatividade estrita (≥ 300 dias)", "representatividade estrita (≥ 300 dias)"),
        (3, 8, "Não Simulável excluído", "exclusão de trechos Não Simuláveis (sobre cadeia ≥ 300)", "exclusão de trechos Não Simuláveis (sobre cadeia ≥ 300)"),
        (4, 9, "1 posto por link", "desempate de links com múltiplos postos (sobre cadeia ≥ 300)", "desempate de links com múltiplos postos (sobre cadeia ≥ 300)"),
        (5, 10, "projetado na rede", "cadeia ≥ 300 (= estrito_ge300): projeção válida no grafo SNV (≤ 50 m) na componente principal", "cadeia ≥ 300 (= estrito_ge300): projeção válida no grafo SNV (≤ 50 m) na componente principal"),
    ]
    for ord_bloco, ord_orig, et_nome, c24, c25 in etapas_cadeia:
        linhas_tabela_funil.append({
            "bloco": bloco_cadeia,
            "ordem": ord_bloco,
            "etapa": et_nome,
            "criterio_2024": c24,
            "criterio_2025": c25,
            "n_2024": _funil_val("2024", ord_orig),
            "n_2025": _funil_val("2025_nt", ord_orig),
            "fonte": f"kriging_benchmark_justo_funil.csv:etapa={et_nome}",
        })

    # Bloco: rede_c2_2025
    bloco_rede = "rede_c2_2025"
    pids_limpo_2025 = set(r["id_posto"] for r in linhas_limpo_2025 if r["esquema"] == "loocv")
    pids_net_loocv_com_z = [r for r in net_loocv if r["z_rede_exp"].strip() != ""]
    pids_net_loocv_par = [r for r in net_loocv if r["delta_geh_rede_vs_euclid_c2"].strip() != ""]

    linhas_tabela_funil.append({
        "bloco": bloco_rede,
        "ordem": 1,
        "etapa": "universo_c2_limpo",
        "criterio_2024": "",
        "criterio_2025": "universo do C2 limpo 2025 (ficha 2025 jan–out)",
        "n_2024": "",
        "n_2025": len(pids_limpo_2025),
        "fonte": "kriging_benchmark_limpo_2025.csv:esquema=loocv",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_rede,
        "ordem": 2,
        "etapa": "rede_com_z_loocv",
        "criterio_2024": "",
        "criterio_2025": "postos com predição na rede (z preenchido) no LOOCV",
        "n_2024": "",
        "n_2025": len(pids_net_loocv_com_z),
        "fonte": "network_kriging_benchmark_2025.csv:esquema=loocv,recorte=todos",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_rede,
        "ordem": 3,
        "etapa": "par_loocv",
        "criterio_2024": "",
        "criterio_2025": "pareado rede × euclid_c2 no LOOCV",
        "n_2024": "",
        "n_2025": len(pids_net_loocv_par),
        "fonte": "network_kriging_benchmark_2025.csv:esquema=loocv,recorte=todos",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_rede,
        "ordem": 4,
        "etapa": "rede_com_z_bloco_corredor",
        "criterio_2024": "",
        "criterio_2025": "postos com predição na rede (z preenchido) no bloco_corredor",
        "n_2024": "",
        "n_2025": len(net_com_z),
        "fonte": "network_kriging_benchmark_2025.csv:esquema=bloco_corredor,recorte=todos",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_rede,
        "ordem": 5,
        "etapa": "sem_rede_bloco_corredor",
        "criterio_2024": "",
        "criterio_2025": f"postos sem predição na rede no bloco_corredor ({len(net_sem_z)} = {len(net_ajuste_falhou)} ajuste_falhou + {len(net_cov_nao_pd)} covariancia_nao_pd)",
        "n_2024": "",
        "n_2025": len(net_sem_z),
        "fonte": "network_kriging_benchmark_2025.csv:esquema=bloco_corredor,recorte=todos",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_rede,
        "ordem": 6,
        "etapa": "sem_rede_ajuste_falhou",
        "criterio_2024": "",
        "criterio_2025": "descarte por falha de ajuste variográfico no bloco_corredor",
        "n_2024": "",
        "n_2025": len(net_ajuste_falhou),
        "fonte": "network_kriging_benchmark_2025.csv:motivo_rede_exp=ajuste_falhou",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_rede,
        "ordem": 7,
        "etapa": "sem_rede_covariancia_nao_pd",
        "criterio_2024": "",
        "criterio_2025": "descarte por matriz de covariância não positiva definida no bloco_corredor",
        "n_2024": "",
        "n_2025": len(net_cov_nao_pd),
        "fonte": "network_kriging_benchmark_2025.csv:motivo_rede_exp=covariancia_nao_pd",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_rede,
        "ordem": 8,
        "etapa": "par_bloco_corredor",
        "criterio_2024": "",
        "criterio_2025": "pareado rede × euclid_c2 no bloco_corredor (n da linha de métricas)",
        "n_2024": "",
        "n_2025": n_par_net_metricas,
        "fonte": "network_kriging_benchmark_2025_metricas.csv:esquema=bloco_corredor,recorte=todos,modelo=rede_exp,metrica=rmse",
    })

    # Bloco: intersecao
    bloco_inter = "intersecao"
    inter_rede_c2_justo_2025 = pids_net_c2_2025 & pids_principal_2025
    inter_sem_rede_justo_2025 = pids_sem_rede_bloco & pids_principal_2025
    inter_rede_c2_justo_estrito = pids_net_c2_2025 & pids_estrito_2025
    inter_justo_2024_2025 = pids_principal_2024 & pids_principal_2025
    sem_rede_fora_62 = pids_sem_rede_bloco - pids_principal_2025

    linhas_tabela_funil.append({
        "bloco": bloco_inter,
        "ordem": 1,
        "etapa": "rede_c2_2025_inter_justo_principal_2025",
        "criterio_2024": "",
        "criterio_2025": "rede_c2_2025 ∩ justo_principal_2025",
        "n_2024": "",
        "n_2025": len(inter_rede_c2_justo_2025),
        "fonte": "recomputado:intersecao",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_inter,
        "ordem": 2,
        "etapa": "sem_rede_bloco_inter_justo_principal_2025",
        "criterio_2024": "",
        "criterio_2025": "sem_rede_bloco ∩ justo_principal_2025",
        "n_2024": "",
        "n_2025": len(inter_sem_rede_justo_2025),
        "fonte": "recomputado:intersecao",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_inter,
        "ordem": 3,
        "etapa": "rede_c2_2025_inter_justo_estrito_2025",
        "criterio_2024": "",
        "criterio_2025": "rede_c2_2025 ∩ justo_estrito_2025",
        "n_2024": "",
        "n_2025": len(inter_rede_c2_justo_estrito),
        "fonte": "recomputado:intersecao",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_inter,
        "ordem": 4,
        "etapa": "justo_principal_2024_inter_justo_principal_2025",
        "criterio_2024": "justo_principal_2024 ∩ justo_principal_2025",
        "criterio_2025": "justo_principal_2024 ∩ justo_principal_2025",
        "n_2024": len(inter_justo_2024_2025),
        "n_2025": len(inter_justo_2024_2025),
        "fonte": "recomputado:intersecao",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_inter,
        "ordem": 5,
        "etapa": f"sem_rede_bloco_fora_par_{len(pids_principal_2025)}",
        "criterio_2024": "",
        "criterio_2025": f"sem_rede_bloco fora do par de {len(pids_principal_2025)}",
        "n_2024": "",
        "n_2025": len(sem_rede_fora_62),
        "fonte": "recomputado:diferenca",
    })

    # Bloco: reconciliacao
    bloco_rec = "reconciliacao"
    linhas_tabela_funil.append({
        "bloco": bloco_rec,
        "ordem": 1,
        "etapa": "delta_geh_justo_bloco_corredor_2025",
        "criterio_2024": "",
        "criterio_2025": f"delta_geh = {delta_geh_val_str} (par de {len(pids_principal_2025)} com rede em todos)",
        "n_2024": "",
        "n_2025": len(pids_principal_2025),
        "fonte": "kriging_benchmark_justo_metricas.csv:2025_nt,principal_ge240,bloco_corredor,rede_exp,euclid_c2",
    })
    linhas_tabela_funil.append({
        "bloco": bloco_rec,
        "ordem": 2,
        "etapa": "par_rede_bloco_corredor_2025",
        "criterio_2024": "",
        "criterio_2025": f"n pareado rede × euclid_c2 no bloco corredor ({len(net_sem_z)} descartados por falha/não-pd)",
        "n_2024": "",
        "n_2025": n_par_net_metricas,
        "fonte": "network_kriging_benchmark_2025_metricas.csv:esquema=bloco_corredor,recorte=todos,modelo=rede_exp,metrica=rmse",
    })

    # 4. Montagem das linhas posto a posto (Decisão 4)
    mapa_net_postos = {r["id_posto"]: r for r in net_bloco}
    mapa_justo_2024 = {r["id_posto"]: r for r in justo_principal_2024_bc}
    mapa_justo_2025 = {r["id_posto"]: r for r in justo_principal_2025_bc}

    uniao_pids = sorted(pids_net_c2_2025 | pids_principal_2025 | pids_principal_2024)

    linhas_tabela_postos: list[dict[str, Any]] = []
    for pid in uniao_pids:
        # Recuperar BR do posto
        br_val = ""
        if pid in mapa_net_postos:
            br_val = mapa_net_postos[pid].get("br", "")
        elif pid in mapa_justo_2025:
            br_val = mapa_justo_2025[pid].get("br", "")
        elif pid in mapa_justo_2024:
            br_val = mapa_justo_2024[pid].get("br", "")
        elif pid in medido_2025:
            br_val = medido_2025[pid].get("br", "")
        elif pid in medido_2024:
            br_val = medido_2024[pid].get("br", "")

        em_rede = 1 if pid in pids_net_c2_2025 else 0
        motivo_rede = mapa_net_postos[pid].get("motivo_rede_exp", "") if pid in mapa_net_postos else ""

        em_justo_25 = 1 if pid in pids_principal_2025 else 0
        em_justo_24 = 1 if pid in pids_principal_2024 else 0
        em_estrito_25 = 1 if pid in pids_estrito_2025 else 0

        descarte_25 = classificar_descarte_posto(
            pid, medido_2025, pids_principal_2025, pids_um_link_2025, "2025_nt"
        )
        descarte_24 = classificar_descarte_posto(
            pid, medido_2024, pids_principal_2024, pids_um_link_2024, "2024"
        )

        linhas_tabela_postos.append({
            "id_posto": pid,
            "br": br_val,
            "em_rede_c2_2025": em_rede,
            "motivo_rede_bloco_2025": motivo_rede,
            "em_par_justo_2025": em_justo_25,
            "em_par_justo_2024": em_justo_24,
            "em_estrito_justo_2025": em_estrito_25,
            "etapa_descarte_justo_2025": descarte_25,
            "etapa_descarte_justo_2024": descarte_24,
        })

    # 5. Gravação atômica dos CSVs
    sha_funil_csv = gravar_csv_atomico(saida_funil_csv, COLUNAS_FUNIL, linhas_tabela_funil)
    sha_postos_csv = gravar_csv_atomico(saida_postos_csv, COLUNAS_POSTOS, linhas_tabela_postos)

    # 6. Gravação atômica dos arquivos .prov.json (Decisão 5)
    commit = obter_git_commit(ROOT)
    entradas_comuns = construir_entradas_manifest(
        [
            caminho_justo,
            caminho_medido,
            caminho_funil,
            caminho_justo_metricas,
            caminho_net_2025,
            caminho_net_metricas,
            caminho_limpo_2025,
        ],
        commit,
    )

    divergencia_etapa4 = {
        "descricao": (
            "Batimento entre etapa 4 de kriging_benchmark_justo_funil.csv "
            "e contagem com vmda_oficial em kriging_benchmark_justo_medido.csv"
        ),
        "ano_2024": {
            "funil_etapa4": n_funil_etapa4_2024,
            "recomputado_medido": len([r for r in medido_2024.values() if r["vmda_oficial"].strip()]),
            "divergencia": n_funil_etapa4_2024 != len([r for r in medido_2024.values() if r["vmda_oficial"].strip()]),
        },
        "ano_2025_nt": {
            "funil_etapa4": n_funil_etapa4_2025,
            "funil_etapa3_nos_corredores": _funil_val("2025_nt", 3),
            "recomputado_medido": len([r for r in medido_2025.values() if r["vmda_oficial"].strip()]),
            "divergencia_funil_vs_medido": n_funil_etapa4_2025 != len([r for r in medido_2025.values() if r["vmda_oficial"].strip()]),
            "nota": (
                "Plano registrou apontamento de 300 × 299 na etapa 4; "
                "verificado que etapa 3 (nos corredores) tem 300 e etapa 4 tem 299 "
                "tanto em _funil.csv quanto em _medido.csv."
            ),
        },
    }

    prov_funil = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_funil_prov, sha_funil_csv),
        "commit": commit,
        "entradas": entradas_comuns,
        "constantes": {
            "dias_min_principal": 240,
            "dias_min_estrito": 300,
            "dias_min_dnit": 7,
            "tol_proj_m": 50.0,
        },
        "divergencia_etapa4": divergencia_etapa4,
        "versoes": {},
        "csv_sha256": sha_funil_csv,
        "sha256": sha_funil_csv,
        "linhas": len(linhas_tabela_funil),
    }
    gravar_json_atomico(saida_funil_prov, prov_funil)

    prov_postos = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_postos_prov, sha_postos_csv),
        "commit": commit,
        "entradas": entradas_comuns,
        "constantes": {
            "n_uniao_postos": len(linhas_tabela_postos),
            "n_net_c2_2025": len(pids_net_c2_2025),
            "n_justo_principal_2025": len(pids_principal_2025),
            "n_justo_principal_2024": len(pids_principal_2024),
            "n_sem_rede_bloco_2025": len(pids_sem_rede_bloco),
            "n_sem_rede_em_par_62": len(inter_sem_rede_justo_2025),
            "n_sem_rede_fora_par_62": len(sem_rede_fora_62),
        },
        "versoes": {},
        "csv_sha256": sha_postos_csv,
        "sha256": sha_postos_csv,
        "linhas": len(linhas_tabela_postos),
    }
    gravar_json_atomico(saida_postos_prov, prov_postos)

    return {
        "linhas_funil": len(linhas_tabela_funil),
        "linhas_postos": len(linhas_tabela_postos),
        "sha_funil": sha_funil_csv,
        "sha_postos": sha_postos_csv,
        "saida_funil_csv": saida_funil_csv,
        "saida_funil_prov": saida_funil_prov,
        "saida_postos_csv": saida_postos_csv,
        "saida_postos_prov": saida_postos_prov,
    }


def main() -> None:
    """Ponto de entrada de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Gera funil consolidado e arquivo posto a posto para o Bloco Corredor 2025 (R14-01)."
    )
    parser.add_argument(
        "--caminho-justo",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo.csv",
    )
    parser.add_argument(
        "--caminho-medido",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo_medido.csv",
    )
    parser.add_argument(
        "--caminho-funil",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo_funil.csv",
    )
    parser.add_argument(
        "--caminho-justo-metricas",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo_metricas.csv",
    )
    parser.add_argument(
        "--caminho-net-2025",
        type=pathlib.Path,
        default=CSV_NET_2025,
        help="Caminho de network_kriging_benchmark_2025.csv",
    )
    parser.add_argument(
        "--caminho-net-metricas",
        type=pathlib.Path,
        default=CSV_NET_METRICAS,
        help="Caminho de network_kriging_benchmark_2025_metricas.csv",
    )
    parser.add_argument(
        "--caminho-limpo-2025",
        type=pathlib.Path,
        default=CSV_LIMPO_2025,
        help="Caminho de kriging_benchmark_limpo_2025.csv",
    )
    parser.add_argument(
        "--saida-funil-csv",
        type=pathlib.Path,
        default=None,
        help="Caminho do funil_conjunto_pareado.csv",
    )
    parser.add_argument(
        "--saida-funil-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho do funil_conjunto_pareado.prov.json",
    )
    parser.add_argument(
        "--saida-postos-csv",
        type=pathlib.Path,
        default=None,
        help="Caminho do funil_conjunto_pareado_postos.csv",
    )
    parser.add_argument(
        "--saida-postos-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho do funil_conjunto_pareado_postos.prov.json",
    )
    args = parser.parse_args()

    res = executar(
        caminho_justo=args.caminho_justo,
        caminho_medido=args.caminho_medido,
        caminho_funil=args.caminho_funil,
        caminho_justo_metricas=args.caminho_justo_metricas,
        caminho_net_2025=args.caminho_net_2025,
        caminho_net_metricas=args.caminho_net_metricas,
        caminho_limpo_2025=args.caminho_limpo_2025,
        saida_funil_csv=args.saida_funil_csv,
        saida_funil_prov=args.saida_funil_prov,
        saida_postos_csv=args.saida_postos_csv,
        saida_postos_prov=args.saida_postos_prov,
    )
    print("Concluído com sucesso (exit 0):")
    print(f"  Funil CSV:        {res['linhas_funil']} linhas ({res['saida_funil_csv']})")
    print(f"  Funil PROV:       {res['saida_funil_prov']}")
    print(f"  Postos CSV:       {res['linhas_postos']} linhas ({res['saida_postos_csv']})")
    print(f"  Postos PROV:      {res['saida_postos_prov']}")
    print(f"  SHA256 funil:     {res['sha_funil'][:16]}...")
    print(f"  SHA256 postos:    {res['sha_postos'][:16]}...")


if __name__ == "__main__":
    main()
