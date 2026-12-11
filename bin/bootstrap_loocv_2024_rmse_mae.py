#!/usr/bin/env python3
"""Bootstrap pareado posto a posto de ΔRMSE e ΔMAE no LOOCV 2024 (R10-02, parecer 10).

Calcula os intervalos de confiança bootstrap pareados posto a posto para ΔRMSE e ΔMAE
entre rede_exp e euclid_c2 no esquema LOOCV do ano-base 2024 (recorte principal_ge240, n=60).
Reproduz o protocolo de kriging_benchmark_justo_metricas.csv (2.000 réplicas, semente 20261021,
IC percentílico 2,5/97,5) e confere o gate duro de reprodução contra o ΔGEH publicado.

Decisões 1 a 4 de PLAN.md.
Topo stdlib-only. NumPy é importado de forma lazy nas funções que executam o cálculo numérico.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

# Raiz do repositório
ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin import kriging_benchmark_justo as kriging_mod
from bin.pnct_caminhos import (
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

# Caminhos padrão dos artefatos
RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"

CSV_POSTO_METRICAS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.csv"
PROV_POSTO_METRICAS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.prov.json"

CSV_JUSTO_POSTOS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
PROV_JUSTO_POSTOS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo.prov.json"

SAIDA_CSV: pathlib.Path = RESULTADOS_DIR / "bootstrap_loocv_2024_rmse_mae.csv"
SAIDA_PROV: pathlib.Path = RESULTADOS_DIR / "bootstrap_loocv_2024_rmse_mae.prov.json"
SCRIPT_RELATIVO: str = "bin/bootstrap_loocv_2024_rmse_mae.py"

# Constantes do intervalo de confiança (Decisão 2)
QUANTIL_INF: float = 2.5
QUANTIL_SUP: float = 97.5
TIPO_IC: str = "percentilico"
UNIDADE_REAMOSTRAGEM: str = "posto"
GERADOR_RNG: str = "numpy.random.default_rng"
FUNCAO_BOOTSTRAP: str = "network_kriging_benchmark_2025.delta_pareado_bootstrap"

# Chave fixa do LOOCV 2024 (Decisão 2)
ANO_BASE: str = "2024"
ESQUEMA: str = "loocv"
RECORTE: str = "principal_ge240"
TIPO: str = "continua"
BLOCO_OFICIAL: str = "todos"
MODELO_A: str = "rede_exp"
MODELO_B: str = "euclid_c2"

# Decisão 2: Colunas na ordem exata
COLUNAS: list[str] = [
    "ano_base",
    "esquema",
    "recorte",
    "tipo",
    "estatistica",
    "modelo_a",
    "modelo_b",
    "n_postos",
    "valor_a",
    "valor_b",
    "estimativa",
    "ic_inf",
    "ic_sup",
    "unidade_reamostragem",
    "tipo_ic",
    "quantil_inf",
    "quantil_sup",
    "nivel_confianca",
    "r_boot",
    "semente",
    "gerador_rng",
    "funcao",
    "leitura",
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


def gravar_atomico(caminho_final: pathlib.Path, conteudo: str) -> None:
    """Grava conteúdo em arquivo de forma atômica no mesmo diretório (tmp + os.replace)."""
    caminho_final.parent.mkdir(parents=True, exist_ok=True)
    caminho_tmp = caminho_final.with_name(f"{caminho_final.name}.tmp")
    caminho_tmp.write_text(conteudo, encoding="utf-8")
    os.replace(caminho_tmp, caminho_final)


# ---------------------------------------------------------------------------
# Regras de negócio e guardas duras
# ---------------------------------------------------------------------------

def calcular_nivel_confianca(
    quantil_inf: float = QUANTIL_INF,
    quantil_sup: float = QUANTIL_SUP,
) -> float:
    """Deriva o nível nominal de confiança a partir dos quantis inferior e superior.

    Exemplo: (97.5 - 2.5) / 100.0 = 0.95 (Decisões 2 e 3).
    """
    if quantil_sup <= quantil_inf:
        raise ValueError(
            f"quantil_sup ({quantil_sup}) deve ser estritamente maior que quantil_inf ({quantil_inf})"
        )
    return (quantil_sup - quantil_inf) / 100.0


def parse_chave_filtro(chave: str | dict[str, str]) -> dict[str, str]:
    """Converte string de chave 'k=v;k=v' em dicionário de filtros."""
    if isinstance(chave, dict):
        return dict(chave)
    filtros: dict[str, str] = {}
    for part in chave.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Formato de chave inválido: '{part}' em '{chave}'")
        k, v = part.split("=", 1)
        filtros[k.strip()] = v.strip()
    return filtros


def buscar_linha_origem(
    linhas: Sequence[dict[str, str]],
    chave: str | dict[str, str],
    nome_origem: str = "",
) -> dict[str, str]:
    """Busca exatamente uma linha que satisfaça a chave composta.

    Guarda dura: se houver 0 ou mais de 1 linha correspondente,
    levanta ValueError com a chave identificadora.
    """
    filtros = parse_chave_filtro(chave)
    matches = [
        r for r in linhas
        if all(str(r.get(k, "")).strip() == v for k, v in filtros.items())
    ]
    origem_str = f" em {nome_origem}" if nome_origem else ""
    chave_str = chave if isinstance(chave, str) else ";".join(f"{k}={v}" for k, v in chave.items())

    if len(matches) == 0:
        raise ValueError(f"Nenhuma linha encontrada para a chave '{chave_str}'{origem_str}")
    if len(matches) > 1:
        raise ValueError(
            f"Mais de uma linha ({len(matches)}) encontrada para a chave '{chave_str}'{origem_str}"
        )
    return dict(matches[0])


def verificar_constantes_origem(
    prov_metricas: dict[str, Any],
    r_boot: int = kriging_mod.R_BOOT,
    semente: int = kriging_mod.SEMENTE,
) -> None:
    """Verifica se r_boot e semente importados batem com o .prov.json de origem.

    Guarda dura (Decisão 2): se divergirem de constantes.r_boot ou
    constantes.semente do .prov.json de origem, levanta ValueError.
    """
    constantes = prov_metricas.get("constantes", {})
    r_boot_prov = constantes.get("r_boot")
    semente_prov = constantes.get("semente")
    if r_boot_prov != r_boot:
        raise ValueError(
            f"Divergência de r_boot no benchmark de métricas: módulo={r_boot}, prov={r_boot_prov}"
        )
    if semente_prov != semente:
        raise ValueError(
            f"Divergência de semente no benchmark de métricas: módulo={semente}, prov={semente_prov}"
        )


def verificar_versao_numpy(
    prov_metricas: dict[str, Any],
    versao_atual: str,
) -> None:
    """Confere a versão do NumPy contra o .prov.json de origem.

    Guarda dura (Decisão 3): levanta ValueError se divergir.
    """
    versao_esperada = prov_metricas.get("versoes", {}).get("numpy")
    if versao_esperada and versao_atual != versao_esperada:
        raise ValueError(
            f"Versão do NumPy divergente: ambiente={versao_atual}, prov={versao_esperada}"
        )


def verificar_sha256_origem(
    caminho_arquivo: pathlib.Path,
    prov_origem: dict[str, Any],
) -> str:
    """Confere hash SHA-256 do arquivo em disco contra o csv_sha256 do .prov.json.

    Guarda dura (Decisão 2): se divergirem, levanta ValueError.
    """
    sha_disco = calcular_sha256(caminho_arquivo)
    sha_prov = prov_origem.get("csv_sha256") or prov_origem.get("sha256")
    if sha_disco != sha_prov:
        raise ValueError(
            f"Divergência de sha256 para {caminho_arquivo.name}: disco={sha_disco}, prov={sha_prov}"
        )
    return sha_disco


def extrair_postos_validos(
    linhas_justo: Sequence[dict[str, Any]],
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
    esquema: str = ESQUEMA,
    tipo: str = TIPO,
    modelos: dict[str, tuple[str, str, str, str, str]] | None = None,
) -> list[str]:
    """Retorna lista de ids_posto válidos ordenados (sorted).

    Filtra as linhas pelo quarteto (ano_base, recorte, esquema, tipo).
    Descarta postos com motivo_<m> preenchido ou vmda_<m> vazio para
    qualquer modelo de MODELOS_KRIGING, e descarta quem tem vmda_oficial vazio.
    """
    if modelos is None:
        modelos = kriging_mod.MODELOS_KRIGING

    rows_b = [
        r for r in linhas_justo
        if str(r.get("ano_base", "")).strip() == ano_base
        and str(r.get("recorte", "")).strip() == recorte
        and str(r.get("esquema", "")).strip() == esquema
        and str(r.get("tipo", "")).strip() == tipo
    ]

    validos: set[str] | None = None
    for mod, (v_col, _g, _f, _z, m_col) in modelos.items():
        postos_mod = {
            str(r.get("id_posto", "")).strip()
            for r in rows_b
            if not str(r.get(m_col, "")).strip() and str(r.get(v_col, "")).strip()
        }
        validos = postos_mod if validos is None else (validos & postos_mod)

    postos_ofc = {
        str(r.get("id_posto", "")).strip()
        for r in rows_b
        if str(r.get("vmda_oficial", "")).strip()
    }
    return sorted((validos or set()) & postos_ofc)


def verificar_gate_reproducao(
    delta_geh_recalc: str,
    ic_inf_geh_recalc: str,
    ic_sup_geh_recalc: str,
    rmse_rede_recalc: str,
    mae_rede_recalc: str,
    rmse_comp_recalc: str,
    mae_comp_recalc: str,
    delta_geh_pub: str,
    ic_inf_geh_pub: str,
    ic_sup_geh_pub: str,
    rmse_rede_pub: str,
    mae_rede_pub: str,
    rmse_comp_pub: str,
    mae_comp_pub: str,
) -> None:
    """Aplica o gate de reprodução duro (Decisão 3).

    Verifica se ΔGEH e IC, bem como os RMSE/MAE individuais recalculados
    são idênticos aos publicados no benchmark de métricas.
    Se algum valor divergir, levanta RuntimeError.
    """
    divergencias: list[str] = []
    if delta_geh_recalc != delta_geh_pub:
        divergencias.append(f"delta_geh: recalc={delta_geh_recalc}, pub={delta_geh_pub}")
    if ic_inf_geh_recalc != ic_inf_geh_pub:
        divergencias.append(f"ic_inf_geh: recalc={ic_inf_geh_recalc}, pub={ic_inf_geh_pub}")
    if ic_sup_geh_recalc != ic_sup_geh_pub:
        divergencias.append(f"ic_sup_geh: recalc={ic_sup_geh_recalc}, pub={ic_sup_geh_pub}")
    if rmse_rede_recalc != rmse_rede_pub:
        divergencias.append(f"rmse_rede_exp: recalc={rmse_rede_recalc}, pub={rmse_rede_pub}")
    if mae_rede_recalc != mae_rede_pub:
        divergencias.append(f"mae_rede_exp: recalc={mae_rede_recalc}, pub={mae_rede_pub}")
    if rmse_comp_recalc != rmse_comp_pub:
        divergencias.append(f"rmse_euclid_c2: recalc={rmse_comp_recalc}, pub={rmse_comp_pub}")
    if mae_comp_recalc != mae_comp_pub:
        divergencias.append(f"mae_euclid_c2: recalc={mae_comp_recalc}, pub={mae_comp_pub}")

    if divergencias:
        msg = "Gate de reprodução falhou (divergência em relação aos valores publicados):\n  "
        msg += "\n  ".join(divergencias)
        raise RuntimeError(msg)


def formatar_csv(linhas: Sequence[dict[str, str]]) -> str:
    """Gera string CSV com cabeçalho nas colunas oficiais e quebra de linha LF (\\n)."""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=COLUNAS, lineterminator="\n")
    writer.writeheader()
    for row in linhas:
        writer.writerow(row)
    return output.getvalue()


# ---------------------------------------------------------------------------
# Pipeline de execução
# ---------------------------------------------------------------------------

def executar(
    caminho_justo_postos: pathlib.Path | str | None = None,
    caminho_justo_prov: pathlib.Path | str | None = None,
    caminho_posto_metricas: pathlib.Path | str | None = None,
    caminho_posto_prov: pathlib.Path | str | None = None,
    saida_csv: pathlib.Path | str | None = None,
    saida_prov: pathlib.Path | str | None = None,
    r_boot: int = kriging_mod.R_BOOT,
    semente: int = kriging_mod.SEMENTE,
) -> dict[str, Any]:
    """Executa o cálculo bootstrap de ΔRMSE e ΔMAE no LOOCV 2024 e grava artefatos."""
    res_dir = pnct_resultados_dir()
    if caminho_justo_postos is None:
        caminho_justo_postos = res_dir / "kriging_benchmark_justo.csv"
    if caminho_justo_prov is None:
        caminho_justo_prov = res_dir / "kriging_benchmark_justo.prov.json"
    if caminho_posto_metricas is None:
        caminho_posto_metricas = res_dir / "kriging_benchmark_justo_metricas.csv"
    if caminho_posto_prov is None:
        caminho_posto_prov = res_dir / "kriging_benchmark_justo_metricas.prov.json"
    if saida_csv is None:
        saida_csv = res_dir / "bootstrap_loocv_2024_rmse_mae.csv"
    if saida_prov is None:
        saida_prov = res_dir / "bootstrap_loocv_2024_rmse_mae.prov.json"

    caminho_justo_postos = pathlib.Path(caminho_justo_postos)
    caminho_justo_prov = pathlib.Path(caminho_justo_prov)
    caminho_posto_metricas = pathlib.Path(caminho_posto_metricas)
    caminho_posto_prov = pathlib.Path(caminho_posto_prov)
    saida_csv = pathlib.Path(saida_csv)
    saida_prov = pathlib.Path(saida_prov)

    # 1. Leitura dos .prov.json e conferência de constantes de origem (Decisão 2)
    prov_metricas = json.loads(caminho_posto_prov.read_text(encoding="utf-8"))
    prov_justo = json.loads(caminho_justo_prov.read_text(encoding="utf-8"))

    verificar_constantes_origem(prov_metricas, r_boot=r_boot, semente=semente)

    # 2. Conferência da versão do NumPy (Decisão 3)
    try:
        import numpy as np
        versao_numpy = str(np.__version__)
    except ImportError as err:
        raise RuntimeError("numpy não está disponível no interpretador atual") from err

    verificar_versao_numpy(prov_metricas, versao_numpy)

    # 3. Conferência de integridade SHA-256 dos insumos contra os .prov.json (Decisão 2)
    sha_metricas = verificar_sha256_origem(caminho_posto_metricas, prov_metricas)
    sha_justo = verificar_sha256_origem(caminho_justo_postos, prov_justo)

    # 4. Leitura dos CSVs de entrada
    with open(caminho_posto_metricas, encoding="utf-8") as f:
        linhas_metricas = list(csv.DictReader(f))
    with open(caminho_justo_postos, encoding="utf-8") as f:
        linhas_justo = list(csv.DictReader(f))

    # 5. Localização das linhas de referência no benchmark de métricas publicado
    chave_comp = (
        f"ano_base={ANO_BASE};recorte={RECORTE};esquema={ESQUEMA};"
        f"tipo={TIPO};bloco_oficial={BLOCO_OFICIAL};"
        f"modelo={MODELO_A};comparador={MODELO_B}"
    )
    linha_comp = buscar_linha_origem(
        linhas_metricas, chave_comp, nome_origem=str(caminho_posto_metricas)
    )

    chave_rede = (
        f"ano_base={ANO_BASE};recorte={RECORTE};esquema={ESQUEMA};"
        f"tipo={TIPO};bloco_oficial={BLOCO_OFICIAL};"
        f"modelo={MODELO_A};comparador="
    )
    linha_rede = buscar_linha_origem(
        linhas_metricas, chave_rede, nome_origem=str(caminho_posto_metricas)
    )

    chave_comp2 = (
        f"ano_base={ANO_BASE};recorte={RECORTE};esquema={ESQUEMA};"
        f"tipo={TIPO};bloco_oficial={BLOCO_OFICIAL};"
        f"modelo={MODELO_B};comparador="
    )
    linha_comp2 = buscar_linha_origem(
        linhas_metricas, chave_comp2, nome_origem=str(caminho_posto_metricas)
    )

    n_esperado = int(linha_comp["n"])
    pub_delta_geh = linha_comp["delta_geh"].strip()
    pub_ic_inf_geh = linha_comp["ic_inf"].strip()
    pub_ic_sup_geh = linha_comp["ic_sup"].strip()
    pub_rmse_rede = linha_rede["rmse"].strip()
    pub_mae_rede = linha_rede["mae"].strip()
    pub_rmse_comp = linha_comp2["rmse"].strip()
    pub_mae_comp = linha_comp2["mae"].strip()

    # 6. Interseção de postos válidos em sorted(ids) (Decisão 3)
    ids = extrair_postos_validos(
        linhas_justo,
        ano_base=ANO_BASE,
        recorte=RECORTE,
        esquema=ESQUEMA,
        tipo=TIPO,
    )
    n_funil = n_postos_funil(ANO_BASE, "ramo_principal_ge240")
    if len(ids) != n_funil or len(ids) != n_esperado:
        raise ValueError(
            f"Esperados {n_funil} postos válidos (e iguais a n={n_esperado} de métricas), obtidos {len(ids)}"
        )

    rows_b = [
        r for r in linhas_justo
        if str(r.get("ano_base", "")).strip() == ANO_BASE
        and str(r.get("recorte", "")).strip() == RECORTE
        and str(r.get("esquema", "")).strip() == ESQUEMA
        and str(r.get("tipo", "")).strip() == TIPO
    ]
    d_ofc = {r["id_posto"]: r for r in rows_b if r.get("vmda_oficial")}
    d_rede = {r["id_posto"]: r for r in rows_b if not r.get("motivo_rede_exp") and r.get("vmda_rede_exp")}
    d_comp = {r["id_posto"]: r for r in rows_b if not r.get("motivo_euclid_c2") and r.get("vmda_euclid_c2")}

    medido = np.array([float(d_ofc[i]["vmda_medido"]) for i in ids])
    vmda_rede = np.array([float(d_rede[i]["vmda_rede_exp"]) for i in ids])
    vmda_comp = np.array([float(d_comp[i]["vmda_euclid_c2"]) for i in ids])

    # 7. Execução do bootstrap pareado (Decisão 3)
    from bin.network_kriging_benchmark_2025 import delta_pareado_bootstrap

    res = delta_pareado_bootstrap(
        medido,
        vmda_rede,
        vmda_comp,
        r_boot=r_boot,
        semente=semente,
    )

    # Recalcula delta_geh a partir dos GEH por posto para reproduzir o protocolo
    # idêntico ao de kriging_benchmark_justo.py (que consome as colunas de GEH)
    geh_rede = [float(d_rede[i]["geh_rede_exp"]) for i in ids]
    geh_comp = [float(d_comp[i]["geh_euclid_c2"]) for i in ids]
    res_geh = delta_pareado_bootstrap(
        geh_rede,
        geh_comp,
        r_boot=r_boot,
        semente=semente,
    )

    # 8. Cálculo de métricas pontuais e formatação dos valores
    err_r = vmda_rede - medido
    err_c = vmda_comp - medido
    rmse_r = float(np.sqrt(np.mean(err_r**2)))
    mae_r = float(np.mean(np.abs(err_r)))
    rmse_c = float(np.sqrt(np.mean(err_c**2)))
    mae_c = float(np.mean(np.abs(err_c)))

    rmse_r_str = f"{rmse_r:.2f}"
    mae_r_str = f"{mae_r:.2f}"
    rmse_c_str = f"{rmse_c:.2f}"
    mae_c_str = f"{mae_c:.2f}"

    recalc_delta_geh = f"{res_geh.delta_geh_medio:.4f}"
    recalc_ic_inf_geh = f"{res_geh.ic_inf_geh:.4f}"
    recalc_ic_sup_geh = f"{res_geh.ic_sup_geh:.4f}"

    if res.delta_rmse is None or res.ic_delta_rmse[0] is None or res.ic_delta_rmse[1] is None:
        raise ValueError("delta_rmse não pôde ser calculado (n insuficiente ou nulos)")
    if res.delta_mae is None or res.ic_delta_mae[0] is None or res.ic_delta_mae[1] is None:
        raise ValueError("delta_mae não pôde ser calculado (n insuficiente ou nulos)")

    delta_rmse_str = f"{res.delta_rmse:.2f}"
    ic_inf_rmse_str = f"{res.ic_delta_rmse[0]:.2f}"
    ic_sup_rmse_str = f"{res.ic_delta_rmse[1]:.2f}"
    leitura_rmse = kriging_mod.leitura(
        len(ids), res.ic_delta_rmse[0], res.ic_delta_rmse[1], BLOCO_OFICIAL
    )

    delta_mae_str = f"{res.delta_mae:.2f}"
    ic_inf_mae_str = f"{res.ic_delta_mae[0]:.2f}"
    ic_sup_mae_str = f"{res.ic_delta_mae[1]:.2f}"
    leitura_mae = kriging_mod.leitura(
        len(ids), res.ic_delta_mae[0], res.ic_delta_mae[1], BLOCO_OFICIAL
    )

    nivel_conf_str = f"{calcular_nivel_confianca(QUANTIL_INF, QUANTIL_SUP):.2f}"
    q_inf_str = f"{QUANTIL_INF:g}"
    q_sup_str = f"{QUANTIL_SUP:g}"
    n_postos_str = str(len(ids))
    r_boot_str = str(r_boot)
    semente_str = str(semente)

    linha_delta_rmse = {
        "ano_base": ANO_BASE,
        "esquema": ESQUEMA,
        "recorte": RECORTE,
        "tipo": TIPO,
        "estatistica": "delta_rmse",
        "modelo_a": MODELO_A,
        "modelo_b": MODELO_B,
        "n_postos": n_postos_str,
        "valor_a": rmse_r_str,
        "valor_b": rmse_c_str,
        "estimativa": delta_rmse_str,
        "ic_inf": ic_inf_rmse_str,
        "ic_sup": ic_sup_rmse_str,
        "unidade_reamostragem": UNIDADE_REAMOSTRAGEM,
        "tipo_ic": TIPO_IC,
        "quantil_inf": q_inf_str,
        "quantil_sup": q_sup_str,
        "nivel_confianca": nivel_conf_str,
        "r_boot": r_boot_str,
        "semente": semente_str,
        "gerador_rng": GERADOR_RNG,
        "funcao": FUNCAO_BOOTSTRAP,
        "leitura": leitura_rmse,
    }

    linha_delta_mae = {
        "ano_base": ANO_BASE,
        "esquema": ESQUEMA,
        "recorte": RECORTE,
        "tipo": TIPO,
        "estatistica": "delta_mae",
        "modelo_a": MODELO_A,
        "modelo_b": MODELO_B,
        "n_postos": n_postos_str,
        "valor_a": mae_r_str,
        "valor_b": mae_c_str,
        "estimativa": delta_mae_str,
        "ic_inf": ic_inf_mae_str,
        "ic_sup": ic_sup_mae_str,
        "unidade_reamostragem": UNIDADE_REAMOSTRAGEM,
        "tipo_ic": TIPO_IC,
        "quantil_inf": q_inf_str,
        "quantil_sup": q_sup_str,
        "nivel_confianca": nivel_conf_str,
        "r_boot": r_boot_str,
        "semente": semente_str,
        "gerador_rng": GERADOR_RNG,
        "funcao": FUNCAO_BOOTSTRAP,
        "leitura": leitura_mae,
    }
    linhas_saida = [linha_delta_rmse, linha_delta_mae]

    # 9. Gravação atômica do CSV (sempre executada para diagnóstico - Decisão 3)
    conteudo_csv = formatar_csv(linhas_saida)
    gravar_atomico(saida_csv, conteudo_csv)

    # 10. Gate duro de reprodução (Decisão 3)
    verificar_gate_reproducao(
        delta_geh_recalc=recalc_delta_geh,
        ic_inf_geh_recalc=recalc_ic_inf_geh,
        ic_sup_geh_recalc=recalc_ic_sup_geh,
        rmse_rede_recalc=rmse_r_str,
        mae_rede_recalc=mae_r_str,
        rmse_comp_recalc=rmse_c_str,
        mae_comp_recalc=mae_c_str,
        delta_geh_pub=pub_delta_geh,
        ic_inf_geh_pub=pub_ic_inf_geh,
        ic_sup_geh_pub=pub_ic_sup_geh,
        rmse_rede_pub=pub_rmse_rede,
        mae_rede_pub=pub_mae_rede,
        rmse_comp_pub=pub_rmse_comp,
        mae_comp_pub=pub_mae_comp,
    )

    # 11. Proveniência (.prov.json - Decisão 4)
    commit = obter_git_commit(ROOT)
    sha_csv = calcular_sha256(saida_csv)

    entradas = {
        "kriging_benchmark_justo_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_posto_metricas),
            "sha256": sha_metricas,
            "commit": commit,
        },
        "kriging_benchmark_justo_metricas_prov": {
            "caminho": caminho_relativo_ao_repo(caminho_posto_prov),
            "sha256": calcular_sha256(caminho_posto_prov),
            "commit": commit,
        },
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_justo_postos),
            "sha256": sha_justo,
            "commit": commit,
        },
        "kriging_benchmark_justo_prov": {
            "caminho": caminho_relativo_ao_repo(caminho_justo_prov),
            "sha256": calcular_sha256(caminho_justo_prov),
            "commit": commit,
        },
    }

    constantes = {
        "quantil_inf": QUANTIL_INF,
        "quantil_sup": QUANTIL_SUP,
        "nivel_confianca": calcular_nivel_confianca(QUANTIL_INF, QUANTIL_SUP),
        "tipo_ic": TIPO_IC,
        "r_boot": r_boot,
        "semente": semente,
    }

    reproducao = {
        "delta_geh": {
            "publicado": {
                "delta_geh": pub_delta_geh,
                "ic_inf": pub_ic_inf_geh,
                "ic_sup": pub_ic_sup_geh,
            },
            "recalculado": {
                "delta_geh": recalc_delta_geh,
                "ic_inf": recalc_ic_inf_geh,
                "ic_sup": recalc_ic_sup_geh,
            },
            "reproduz": (
                pub_delta_geh == recalc_delta_geh
                and pub_ic_inf_geh == recalc_ic_inf_geh
                and pub_ic_sup_geh == recalc_ic_sup_geh
            ),
        },
        "rmse_rede_exp": {
            "publicado": pub_rmse_rede,
            "recalculado": rmse_r_str,
            "reproduz": pub_rmse_rede == rmse_r_str,
        },
        "mae_rede_exp": {
            "publicado": pub_mae_rede,
            "recalculado": mae_r_str,
            "reproduz": pub_mae_rede == mae_r_str,
        },
        "rmse_euclid_c2": {
            "publicado": pub_rmse_comp,
            "recalculado": rmse_c_str,
            "reproduz": pub_rmse_comp == rmse_c_str,
        },
        "mae_euclid_c2": {
            "publicado": pub_mae_comp,
            "recalculado": mae_c_str,
            "reproduz": pub_mae_comp == mae_c_str,
        },
    }

    prov = {
        "script": caminho_relativo_ao_repo(pathlib.Path(__file__)),
        "gerado_em": _timestamp_reaproveitado(saida_prov, sha_csv),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": {"numpy": versao_numpy},
        "reproducao": reproducao,
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas_saida),
    }

    conteudo_prov = json.dumps(prov, indent=2, ensure_ascii=False) + "\n"
    gravar_atomico(saida_prov, conteudo_prov)

    return prov


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Bootstrap pareado posto a posto de ΔRMSE e ΔMAE no LOOCV 2024 (R10-02, parecer 10)."
    )
    parser.add_argument(
        "--saida-csv",
        type=pathlib.Path,
        default=None,
        help="Caminho do CSV de saída",
    )
    parser.add_argument(
        "--saida-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho do .prov.json de saída",
    )
    parser.add_argument(
        "--justo-postos",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo.csv",
    )
    parser.add_argument(
        "--justo-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo.prov.json",
    )
    parser.add_argument(
        "--posto-metricas",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo_metricas.csv",
    )
    parser.add_argument(
        "--posto-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho de kriging_benchmark_justo_metricas.prov.json",
    )
    args = parser.parse_args(argv)

    try:
        prov = executar(
            caminho_justo_postos=args.justo_postos,
            caminho_justo_prov=args.justo_prov,
            caminho_posto_metricas=args.posto_metricas,
            caminho_posto_prov=args.posto_prov,
            saida_csv=args.saida_csv,
            saida_prov=args.saida_prov,
        )
        destino_csv = args.saida_csv or (pnct_resultados_dir() / "bootstrap_loocv_2024_rmse_mae.csv")
        destino_prov = args.saida_prov or (pnct_resultados_dir() / "bootstrap_loocv_2024_rmse_mae.prov.json")
        print(f"Sucesso: {destino_csv} ({prov['linhas']} linhas) e {destino_prov} gerados.")
        return 0
    except Exception as err:
        sys.stderr.write(f"Erro: {err}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
