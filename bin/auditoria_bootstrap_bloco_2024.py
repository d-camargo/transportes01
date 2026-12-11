#!/usr/bin/env python3
"""Auditoria de procedência dos bootstraps do Bloco Corredor 2024 (R10-02, parecer 10).

Consolida os parâmetros exatos e o lastro reproduzível para os 4 intervalos de
confiança citados no manuscrito ANPET para o esquema Bloco Corredor de 2024:
1. posto_geh_euclid_c2 (ΔGEH, rede_exp vs euclid_c2, unidade posto)
2. posto_geh_euclid_exp (ΔGEH, rede_exp vs euclid_exp, unidade posto)
3. corredor_geh_euclid_c2 (ΔGEH, rede_exp vs euclid_c2, unidade corredor)
4. corredor_rmse_euclid_c2 (ΔRMSE, rede_exp vs euclid_c2, unidade corredor)

Decisões 1 a 4 de PLAN.md.
Topo stdlib-only. NumPy é importado de forma lazy nas funções de reprodução por posto.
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

from bin import bootstrap_cluster_corredor as cluster_mod
from bin import kriging_benchmark_justo as kriging_mod
from bin.pnct_caminhos import (
    n_br_funil,
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

# Caminhos padrão dos artefatos
RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"

CSV_POSTO_METRICAS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.csv"
PROV_POSTO_METRICAS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.prov.json"

CSV_CORREDOR: pathlib.Path = RESULTADOS_DIR / "bootstrap_cluster_corredor_2024.csv"
PROV_CORREDOR: pathlib.Path = RESULTADOS_DIR / "bootstrap_cluster_corredor_2024.prov.json"

CSV_RESUMO: pathlib.Path = RESULTADOS_DIR / "bootstrap_cluster_rmse_2024_resumo.csv"
PROV_RESUMO: pathlib.Path = RESULTADOS_DIR / "bootstrap_cluster_rmse_2024_resumo.prov.json"

CSV_JUSTO_POSTOS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
PROV_JUSTO_POSTOS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo.prov.json"

SAIDA_CSV: pathlib.Path = RESULTADOS_DIR / "bootstrap_bloco_2024_auditoria.csv"
SAIDA_PROV: pathlib.Path = RESULTADOS_DIR / "bootstrap_bloco_2024_auditoria.prov.json"
SCRIPT_RELATIVO: str = "bin/auditoria_bootstrap_bloco_2024.py"

# Constantes do intervalo de confiança (Decisão 2)
QUANTIL_INF: float = 2.5
QUANTIL_SUP: float = 97.5
TIPO_IC: str = "percentilico"

# Decisão 2: Colunas na ordem exata
COLUNAS: list[str] = [
    "ic_id",
    "estatistica",
    "modelo_a",
    "modelo_b",
    "estimativa",
    "ic_inf",
    "ic_sup",
    "unidade_reamostragem",
    "n_postos",
    "n_unidades",
    "tipo_ic",
    "quantil_inf",
    "quantil_sup",
    "nivel_confianca",
    "r_boot",
    "semente",
    "gerador_rng",
    "script",
    "funcao",
    "arquivo_resultado",
    "chave_resultado",
    "arquivo_resultado_sha256",
    "ic_inf_reproduzido",
    "ic_sup_reproduzido",
    "reproduz",
]

# Definição dos 4 ICs auditados (Decisões 1 e 2)
ITENS_AUDITORIA: list[dict[str, Any]] = [
    {
        "ic_id": "posto_geh_euclid_c2",
        "estatistica": "delta_geh",
        "modelo_a": "rede_exp",
        "modelo_b": "euclid_c2",
        "unidade_reamostragem": "posto",
        "n_postos": "60",
        "n_unidades": "60",
        "gerador_rng": "numpy.random.default_rng",
        "script": "bin/kriging_benchmark_justo.py",
        "funcao": "network_kriging_benchmark_2025.delta_pareado_bootstrap",
        "origem_tipo": "posto",
        "chave_resultado": (
            "ano_base=2024;recorte=principal_ge240;esquema=bloco_corredor;"
            "tipo=continua;bloco_oficial=todos;modelo=rede_exp;comparador=euclid_c2"
        ),
        "coluna_estimativa": "delta_geh",
        "coluna_ic_inf": "ic_inf",
        "coluna_ic_sup": "ic_sup",
    },
    {
        "ic_id": "posto_geh_euclid_exp",
        "estatistica": "delta_geh",
        "modelo_a": "rede_exp",
        "modelo_b": "euclid_exp",
        "unidade_reamostragem": "posto",
        "n_postos": "60",
        "n_unidades": "60",
        "gerador_rng": "numpy.random.default_rng",
        "script": "bin/kriging_benchmark_justo.py",
        "funcao": "network_kriging_benchmark_2025.delta_pareado_bootstrap",
        "origem_tipo": "posto",
        "chave_resultado": (
            "ano_base=2024;recorte=principal_ge240;esquema=bloco_corredor;"
            "tipo=continua;bloco_oficial=todos;modelo=rede_exp;comparador=euclid_exp"
        ),
        "coluna_estimativa": "delta_geh",
        "coluna_ic_inf": "ic_inf",
        "coluna_ic_sup": "ic_sup",
    },
    {
        "ic_id": "corredor_geh_euclid_c2",
        "estatistica": "delta_geh",
        "modelo_a": "rede_exp",
        "modelo_b": "euclid_c2",
        "unidade_reamostragem": "corredor",
        "n_postos": "60",
        "n_unidades": "10",
        "gerador_rng": "random.Random",
        "script": "bin/bootstrap_cluster_corredor.py",
        "funcao": "bootstrap_cluster_corredor.bootstrap_cluster",
        "origem_tipo": "corredor",
        "chave_resultado": (
            "ano_base=2024;esquema=bloco_corredor;recorte=principal_ge240;"
            "tipo=continua;modelo_a=rede_exp;modelo_b=euclid_c2;"
            "unidade_reamostragem=corredor;metrica=delta_geh"
        ),
        "coluna_estimativa": "delta",
        "coluna_ic_inf": "ic95_inf",
        "coluna_ic_sup": "ic95_sup",
    },
    {
        "ic_id": "corredor_rmse_euclid_c2",
        "estatistica": "delta_rmse",
        "modelo_a": "rede_exp",
        "modelo_b": "euclid_c2",
        "unidade_reamostragem": "corredor",
        "n_postos": "60",
        "n_unidades": "10",
        "gerador_rng": "random.Random",
        "script": "bin/bootstrap_cluster_corredor.py",
        "funcao": "bootstrap_cluster_corredor.bootstrap_cluster",
        "origem_tipo": "corredor",
        "chave_resultado": (
            "ano_base=2024;esquema=bloco_corredor;recorte=principal_ge240;"
            "tipo=continua;modelo_a=rede_exp;modelo_b=euclid_c2;"
            "unidade_reamostragem=corredor;metrica=delta_rmse"
        ),
        "coluna_estimativa": "delta",
        "coluna_ic_inf": "ic95_inf",
        "coluna_ic_sup": "ic95_sup",
    },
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
    prov_posto: dict[str, Any],
    prov_corredor: dict[str, Any],
    r_boot_posto: int = kriging_mod.R_BOOT,
    semente_posto: int = kriging_mod.SEMENTE,
    r_boot_corredor: int = cluster_mod.R_BOOT,
    semente_corredor: int = cluster_mod.SEMENTE,
) -> None:
    """Verifica se r_boot e semente importados batem com os .prov.json de origem.

    Guarda dura (Decisão 2): se divergirem de constantes.r_boot ou
    constantes.semente do .prov.json de origem, levanta ValueError.
    """
    c_posto = prov_posto.get("constantes", {})
    if c_posto.get("r_boot") != r_boot_posto:
        raise ValueError(
            f"Divergência de r_boot no benchmark de posto: módulo={r_boot_posto}, prov={c_posto.get('r_boot')}"
        )
    if c_posto.get("semente") != semente_posto:
        raise ValueError(
            f"Divergência de semente no benchmark de posto: módulo={semente_posto}, prov={c_posto.get('semente')}"
        )

    c_corr = prov_corredor.get("constantes", {})
    if c_corr.get("r_boot") != r_boot_corredor:
        raise ValueError(
            f"Divergência de r_boot no benchmark de corredor: módulo={r_boot_corredor}, prov={c_corr.get('r_boot')}"
        )
    if c_corr.get("semente") != semente_corredor:
        raise ValueError(
            f"Divergência de semente no benchmark de corredor: módulo={semente_corredor}, prov={c_corr.get('semente')}"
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


def verificar_guardas_cruzadas(
    linha_ic1: dict[str, str],
    linha_ic4: dict[str, str],
    linhas_corredor: Sequence[dict[str, str]],
    linhas_resumo: Sequence[dict[str, str]],
) -> None:
    """Aplica as guardas cruzadas do plano (Decisão 3).

    - O IC 4 tem que ser idêntico (string) a ic95_inf/ic95_sup de bootstrap_cluster_rmse_2024_resumo.csv.
    - A linha unidade=posto de bootstrap_cluster_corredor_2024.csv tem que ser idêntica ao IC 1.
    """
    # Guarda cruzada 1: IC 4 contra resumo
    resumo_matches = [
        r for r in linhas_resumo
        if r.get("ano_base") == "2024"
        and r.get("esquema") == "bloco_corredor"
        and r.get("modelo_a") == "rede_exp"
        and r.get("modelo_b") == "euclid_c2"
    ]
    if len(resumo_matches) != 1:
        raise ValueError(
            f"Esperada exatamente 1 linha no resumo de RMSE para bloco_corredor 2024, achadas {len(resumo_matches)}"
        )
    res_linha = resumo_matches[0]
    res_inf = res_linha.get("ic95_inf", "").strip()
    res_sup = res_linha.get("ic95_sup", "").strip()
    ic4_inf = linha_ic4.get("ic_inf", "").strip()
    ic4_sup = linha_ic4.get("ic_sup", "").strip()
    if res_inf != ic4_inf or res_sup != ic4_sup:
        raise ValueError(
            f"Guarda cruzada do IC 4 falhou contra resumo: resumo=[{res_inf}; {res_sup}], IC 4=[{ic4_inf}; {ic4_sup}]"
        )

    # Guarda cruzada 2: linha unidade=posto em bootstrap_cluster_corredor_2024.csv contra IC 1
    posto_matches = [
        r for r in linhas_corredor
        if r.get("unidade_reamostragem") == "posto"
    ]
    if len(posto_matches) != 1:
        raise ValueError(
            f"Esperada exatamente 1 linha unidade=posto em bootstrap_cluster_corredor_2024.csv, achadas {len(posto_matches)}"
        )
    posto_linha = posto_matches[0]
    p_inf = posto_linha.get("ic95_inf", "").strip()
    p_sup = posto_linha.get("ic95_sup", "").strip()
    ic1_inf = linha_ic1.get("ic_inf", "").strip()
    ic1_sup = linha_ic1.get("ic_sup", "").strip()
    if p_inf != ic1_inf or p_sup != ic1_sup:
        raise ValueError(
            f"Guarda cruzada do IC 1 falhou contra linha posto do cluster: cluster(posto)=[{p_inf}; {p_sup}], IC 1=[{ic1_inf}; {ic1_sup}]"
        )


# ---------------------------------------------------------------------------
# Reprodução de bootstraps (Decisão 3)
# ---------------------------------------------------------------------------

def reproduzir_bootstrap_posto(
    linhas_justo: Sequence[dict[str, Any]],
    r_boot: int = kriging_mod.R_BOOT,
    semente: int = kriging_mod.SEMENTE,
    n_esperado: int = 60,
) -> dict[str, tuple[str, str]]:
    """Reproduz os ICs do bootstrap por posto chamando delta_pareado_bootstrap."""
    from bin.network_kriging_benchmark_2025 import delta_pareado_bootstrap

    rows_b = [
        r for r in linhas_justo
        if str(r.get("ano_base")) == "2024"
        and str(r.get("recorte")) == "principal_ge240"
        and str(r.get("esquema")) == "bloco_corredor"
        and str(r.get("tipo")) == "continua"
    ]

    modelos = {
        "rede_exp": ("vmda_rede_exp", "geh_rede_exp", "motivo_rede_exp"),
        "euclid_c2": ("vmda_euclid_c2", "geh_euclid_c2", "motivo_euclid_c2"),
        "euclid_exp": ("vmda_euclid_exp", "geh_euclid_exp", "motivo_euclid_exp"),
    }
    validos: set[str] | None = None
    por_modelo: dict[str, dict[str, dict[str, Any]]] = {}
    for mod, (v_col, _g, m_col) in modelos.items():
        d = {r["id_posto"]: r for r in rows_b if not r.get(m_col) and r.get(v_col)}
        por_modelo[mod] = d
        validos = set(d) if validos is None else (validos & set(d))
    d_ofc = {r["id_posto"]: r for r in rows_b if r.get("vmda_oficial")}
    ids = sorted((validos or set()) & set(d_ofc))

    if len(ids) != n_esperado:
        raise ValueError(f"Esperados {n_esperado} postos válidos para reprodução do posto, obtidos {len(ids)}")

    reprod: dict[str, tuple[str, str]] = {}
    for comp in ("euclid_c2", "euclid_exp"):
        geh_a = [float(por_modelo["rede_exp"][i]["geh_rede_exp"]) for i in ids]
        geh_b = [float(por_modelo[comp][i][f"geh_{comp}"]) for i in ids]
        res = delta_pareado_bootstrap(geh_a, geh_b, r_boot=r_boot, semente=semente)
        ic_id = f"posto_geh_{comp}"
        reprod[ic_id] = (f"{res.ic_inf_geh:.4f}", f"{res.ic_sup_geh:.4f}")

    return reprod


def reproduzir_bootstrap_corredor(
    linhas_justo: Sequence[dict[str, Any]],
    r_boot: int = cluster_mod.R_BOOT,
    semente: int = cluster_mod.SEMENTE,
    n_esperado: int = 60,
) -> dict[str, tuple[str, str]]:
    """Reproduz os ICs do bootstrap por cluster de corredor para delta_geh e delta_rmse."""
    from bin.bootstrap_cluster_corredor import (
        agrupar_corredores,
        bootstrap_cluster,
        percentil,
        selecionar,
    )

    linhas_sel = selecionar(linhas_justo, "bloco_corredor", n_esperado=n_esperado)
    if len(linhas_sel) != n_esperado:
        raise ValueError(f"Esperadas {n_esperado} linhas selecionadas para bloco_corredor, obtidas {len(linhas_sel)}")
    corredores = agrupar_corredores(linhas_sel)
    n_corr_exp = n_br_funil("2024", "ramo_principal_ge240")
    if len(corredores) != n_corr_exp:
        raise ValueError(f"Esperados {n_corr_exp} corredores agrupados, obtidos {len(corredores)}")

    boot_geh, boot_rmse = bootstrap_cluster(corredores, r_boot=r_boot, semente=semente)
    ic_inf_geh = percentil(boot_geh, 0.025)
    ic_sup_geh = percentil(boot_geh, 0.975)
    ic_inf_rmse = percentil(boot_rmse, 0.025)
    ic_sup_rmse = percentil(boot_rmse, 0.975)

    return {
        "corredor_geh_euclid_c2": (f"{ic_inf_geh:.4f}", f"{ic_sup_geh:.4f}"),
        "corredor_rmse_euclid_c2": (f"{ic_inf_rmse:.2f}", f"{ic_sup_rmse:.2f}"),
    }


# ---------------------------------------------------------------------------
# Montagem das linhas de auditoria
# ---------------------------------------------------------------------------

def montar_linhas_auditoria(
    linhas_posto: Sequence[dict[str, str]],
    caminho_rel_posto: str,
    sha_posto: str,
    linhas_corredor: Sequence[dict[str, str]],
    caminho_rel_corredor: str,
    sha_corredor: str,
    reprod_posto: dict[str, tuple[str, str]],
    reprod_corredor: dict[str, tuple[str, str]],
    r_boot_posto: int = kriging_mod.R_BOOT,
    semente_posto: int = kriging_mod.SEMENTE,
    r_boot_corredor: int = cluster_mod.R_BOOT,
    semente_corredor: int = cluster_mod.SEMENTE,
    n_esperado: int = 60,
) -> list[dict[str, str]]:
    """Monta as 4 linhas da tabela de auditoria conforme Decisões 1 e 2."""
    nivel_conf_str = f"{calcular_nivel_confianca(QUANTIL_INF, QUANTIL_SUP):.2f}"
    q_inf_str = f"{QUANTIL_INF:g}"
    q_sup_str = f"{QUANTIL_SUP:g}"

    linhas_saida: list[dict[str, str]] = []

    for item in ITENS_AUDITORIA:
        origem_tipo = item["origem_tipo"]
        if origem_tipo == "posto":
            origem_linhas = linhas_posto
            origem_arquivo = caminho_rel_posto
            origem_sha = sha_posto
            r_boot_val = str(r_boot_posto)
            semente_val = str(semente_posto)
            reprod_inf, reprod_sup = reprod_posto[item["ic_id"]]
        elif origem_tipo == "corredor":
            origem_linhas = linhas_corredor
            origem_arquivo = caminho_rel_corredor
            origem_sha = sha_corredor
            r_boot_val = str(r_boot_corredor)
            semente_val = str(semente_corredor)
            reprod_inf, reprod_sup = reprod_corredor[item["ic_id"]]
        else:
            raise ValueError(f"Tipo de origem desconhecido: {origem_tipo}")

        linha_origem = buscar_linha_origem(
            origem_linhas,
            item["chave_resultado"],
            nome_origem=origem_arquivo,
        )

        estimativa_pub = str(linha_origem[item["coluna_estimativa"]]).strip()
        ic_inf_pub = str(linha_origem[item["coluna_ic_inf"]]).strip()
        ic_sup_pub = str(linha_origem[item["coluna_ic_sup"]]).strip()

        reproduz_flag = "1" if (reprod_inf == ic_inf_pub and reprod_sup == ic_sup_pub) else "0"

        n_unidades_val = str(n_esperado) if origem_tipo == "posto" else item["n_unidades"]
        row = {
            "ic_id": item["ic_id"],
            "estatistica": item["estatistica"],
            "modelo_a": item["modelo_a"],
            "modelo_b": item["modelo_b"],
            "estimativa": estimativa_pub,
            "ic_inf": ic_inf_pub,
            "ic_sup": ic_sup_pub,
            "unidade_reamostragem": item["unidade_reamostragem"],
            "n_postos": str(n_esperado),
            "n_unidades": n_unidades_val,
            "tipo_ic": TIPO_IC,
            "quantil_inf": q_inf_str,
            "quantil_sup": q_sup_str,
            "nivel_confianca": nivel_conf_str,
            "r_boot": r_boot_val,
            "semente": semente_val,
            "gerador_rng": item["gerador_rng"],
            "script": item["script"],
            "funcao": item["funcao"],
            "arquivo_resultado": origem_arquivo,
            "chave_resultado": item["chave_resultado"],
            "arquivo_resultado_sha256": origem_sha,
            "ic_inf_reproduzido": reprod_inf,
            "ic_sup_reproduzido": reprod_sup,
            "reproduz": reproduz_flag,
        }
        linhas_saida.append(row)

    if len(linhas_saida) != 4:
        raise ValueError(f"Esperadas exatamente 4 linhas de auditoria, geradas {len(linhas_saida)}")

    return linhas_saida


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
    caminho_posto_metricas: pathlib.Path | str | None = None,
    caminho_posto_prov: pathlib.Path | str | None = None,
    caminho_corredor: pathlib.Path | str | None = None,
    caminho_corredor_prov: pathlib.Path | str | None = None,
    caminho_resumo: pathlib.Path | str | None = None,
    caminho_resumo_prov: pathlib.Path | str | None = None,
    caminho_justo_postos: pathlib.Path | str | None = None,
    caminho_justo_prov: pathlib.Path | str | None = None,
    saida_csv: pathlib.Path | str | None = None,
    saida_prov: pathlib.Path | str | None = None,
    n_esperado: int | None = None,
) -> dict[str, Any]:
    """Executa o pipeline completo da auditoria dos bootstraps 2024."""
    res_dir = pnct_resultados_dir()
    caminho_posto_metricas = pathlib.Path(caminho_posto_metricas if caminho_posto_metricas is not None else res_dir / "kriging_benchmark_justo_metricas.csv")
    caminho_posto_prov = pathlib.Path(caminho_posto_prov if caminho_posto_prov is not None else res_dir / "kriging_benchmark_justo_metricas.prov.json")
    caminho_corredor = pathlib.Path(caminho_corredor if caminho_corredor is not None else res_dir / "bootstrap_cluster_corredor_2024.csv")
    caminho_corredor_prov = pathlib.Path(caminho_corredor_prov if caminho_corredor_prov is not None else res_dir / "bootstrap_cluster_corredor_2024.prov.json")
    caminho_resumo = pathlib.Path(caminho_resumo if caminho_resumo is not None else res_dir / "bootstrap_cluster_rmse_2024_resumo.csv")
    caminho_resumo_prov = pathlib.Path(caminho_resumo_prov if caminho_resumo_prov is not None else res_dir / "bootstrap_cluster_rmse_2024_resumo.prov.json")
    caminho_justo_postos = pathlib.Path(caminho_justo_postos if caminho_justo_postos is not None else res_dir / "kriging_benchmark_justo.csv")
    caminho_justo_prov = pathlib.Path(caminho_justo_prov if caminho_justo_prov is not None else res_dir / "kriging_benchmark_justo.prov.json")
    saida_csv = pathlib.Path(saida_csv if saida_csv is not None else res_dir / "bootstrap_bloco_2024_auditoria.csv")
    saida_prov = pathlib.Path(saida_prov if saida_prov is not None else res_dir / "bootstrap_bloco_2024_auditoria.prov.json")

    if n_esperado is None:
        n_esperado = n_postos_funil("2024", "ramo_principal_ge240")

    # 1. Leitura dos .prov.json e conferência de constantes de origem (Decisão 2)
    prov_posto = json.loads(caminho_posto_prov.read_text(encoding="utf-8"))
    prov_corredor = json.loads(caminho_corredor_prov.read_text(encoding="utf-8"))
    prov_resumo = json.loads(caminho_resumo_prov.read_text(encoding="utf-8"))
    prov_justo = json.loads(caminho_justo_prov.read_text(encoding="utf-8"))

    verificar_constantes_origem(
        prov_posto,
        prov_corredor,
        r_boot_posto=kriging_mod.R_BOOT,
        semente_posto=kriging_mod.SEMENTE,
        r_boot_corredor=cluster_mod.R_BOOT,
        semente_corredor=cluster_mod.SEMENTE,
    )

    # 2. Conferência de integridade SHA-256 de cada entrada contra seu prov (Decisão 2)
    sha_posto = verificar_sha256_origem(caminho_posto_metricas, prov_posto)
    sha_corredor = verificar_sha256_origem(caminho_corredor, prov_corredor)
    verificar_sha256_origem(caminho_resumo, prov_resumo)
    verificar_sha256_origem(caminho_justo_postos, prov_justo)

    # 3. Leitura dos CSVs de dados
    with open(caminho_posto_metricas, encoding="utf-8") as f:
        linhas_posto_raw = list(csv.DictReader(f))
    with open(caminho_corredor, encoding="utf-8") as f:
        linhas_corredor_raw = list(csv.DictReader(f))
    with open(caminho_resumo, encoding="utf-8") as f:
        linhas_resumo_raw = list(csv.DictReader(f))
    with open(caminho_justo_postos, encoding="utf-8") as f:
        linhas_justo_raw = list(csv.DictReader(f))

    # 4. Reprodução dos bootstraps (Decisão 3)
    reprod_posto = reproduzir_bootstrap_posto(
        linhas_justo_raw,
        r_boot=kriging_mod.R_BOOT,
        semente=kriging_mod.SEMENTE,
        n_esperado=n_esperado,
    )
    reprod_corredor = reproduzir_bootstrap_corredor(
        linhas_justo_raw,
        r_boot=cluster_mod.R_BOOT,
        semente=cluster_mod.SEMENTE,
        n_esperado=n_esperado,
    )

    # 5. Montagem das 4 linhas de auditoria
    linhas_saida = montar_linhas_auditoria(
        linhas_posto=linhas_posto_raw,
        caminho_rel_posto=caminho_relativo_ao_repo(caminho_posto_metricas),
        sha_posto=sha_posto,
        linhas_corredor=linhas_corredor_raw,
        caminho_rel_corredor=caminho_relativo_ao_repo(caminho_corredor),
        sha_corredor=sha_corredor,
        reprod_posto=reprod_posto,
        reprod_corredor=reprod_corredor,
        r_boot_posto=kriging_mod.R_BOOT,
        semente_posto=kriging_mod.SEMENTE,
        r_boot_corredor=cluster_mod.R_BOOT,
        semente_corredor=cluster_mod.SEMENTE,
        n_esperado=n_esperado,
    )

    # 6. Conferência das guardas cruzadas
    linha_ic1 = next(r for r in linhas_saida if r["ic_id"] == "posto_geh_euclid_c2")
    linha_ic4 = next(r for r in linhas_saida if r["ic_id"] == "corredor_rmse_euclid_c2")
    verificar_guardas_cruzadas(
        linha_ic1=linha_ic1,
        linha_ic4=linha_ic4,
        linhas_corredor=linhas_corredor_raw,
        linhas_resumo=linhas_resumo_raw,
    )

    # 7. Gravação atômica do CSV (sempre executada para diagnóstico)
    conteudo_csv = formatar_csv(linhas_saida)
    gravar_atomico(saida_csv, conteudo_csv)

    # 8. Gate duro de reprodução (Decisão 3)
    falhas = [r for r in linhas_saida if r["reproduz"] != "1"]
    if falhas:
        msg = f"{len(falhas)} linha(s) com falha na reprodução do IC:\n"
        for f in falhas:
            msg += (
                f"  {f['ic_id']}: publicado=[{f['ic_inf']}, {f['ic_sup']}], "
                f"reproduzido=[{f['ic_inf_reproduzido']}, {f['ic_sup_reproduzido']}]\n"
            )
        raise RuntimeError(msg)

    # 9. Proveniência (.prov.json - Decisão 4)
    commit = obter_git_commit(ROOT)
    sha_csv = calcular_sha256(saida_csv)

    entradas = {
        "kriging_benchmark_justo_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_posto_metricas),
            "sha256": sha_posto,
            "commit": commit,
        },
        "kriging_benchmark_justo_metricas_prov": {
            "caminho": caminho_relativo_ao_repo(caminho_posto_prov),
            "sha256": calcular_sha256(caminho_posto_prov),
            "commit": commit,
        },
        "bootstrap_cluster_corredor_2024": {
            "caminho": caminho_relativo_ao_repo(caminho_corredor),
            "sha256": sha_corredor,
            "commit": commit,
        },
        "bootstrap_cluster_corredor_2024_prov": {
            "caminho": caminho_relativo_ao_repo(caminho_corredor_prov),
            "sha256": calcular_sha256(caminho_corredor_prov),
            "commit": commit,
        },
        "bootstrap_cluster_rmse_2024_resumo": {
            "caminho": caminho_relativo_ao_repo(caminho_resumo),
            "sha256": calcular_sha256(caminho_resumo),
            "commit": commit,
        },
        "bootstrap_cluster_rmse_2024_resumo_prov": {
            "caminho": caminho_relativo_ao_repo(caminho_resumo_prov),
            "sha256": calcular_sha256(caminho_resumo_prov),
            "commit": commit,
        },
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_justo_postos),
            "sha256": calcular_sha256(caminho_justo_postos),
            "commit": commit,
        },
        "kriging_benchmark_justo_prov": {
            "caminho": caminho_relativo_ao_repo(caminho_justo_prov),
            "sha256": calcular_sha256(caminho_justo_prov),
            "commit": commit,
        },
    }

    try:
        import numpy as np
        versao_numpy = str(np.__version__)
    except ImportError:
        versao_numpy = ""

    constantes = {
        "quantil_inf": QUANTIL_INF,
        "quantil_sup": QUANTIL_SUP,
        "nivel_confianca": calcular_nivel_confianca(QUANTIL_INF, QUANTIL_SUP),
        "tipo_ic": TIPO_IC,
        "n_postos": n_esperado,
        "r_boot": kriging_mod.R_BOOT,
        "semente": kriging_mod.SEMENTE,
        "r_boot_posto": kriging_mod.R_BOOT,
        "semente_posto": kriging_mod.SEMENTE,
        "r_boot_corredor": cluster_mod.R_BOOT,
        "semente_corredor": cluster_mod.SEMENTE,
    }

    prov = {
        "script": caminho_relativo_ao_repo(pathlib.Path(__file__)),
        "gerado_em": _timestamp_reaproveitado(saida_prov, sha_csv),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": {"numpy": versao_numpy} if versao_numpy else {},
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas_saida),
        "caminho_csv": str(saida_csv),
        "caminho_prov": str(saida_prov),
    }

    conteudo_prov = json.dumps(prov, indent=2, ensure_ascii=False) + "\n"
    gravar_atomico(saida_prov, conteudo_prov)

    return prov


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Auditoria de procedência dos bootstraps do Bloco Corredor 2024 (R10-02, parecer 10)."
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
    parser.add_argument(
        "--corredor",
        type=pathlib.Path,
        default=None,
        help="Caminho de bootstrap_cluster_corredor_2024.csv",
    )
    parser.add_argument(
        "--corredor-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho de bootstrap_cluster_corredor_2024.prov.json",
    )
    parser.add_argument(
        "--resumo",
        type=pathlib.Path,
        default=None,
        help="Caminho de bootstrap_cluster_rmse_2024_resumo.csv",
    )
    parser.add_argument(
        "--resumo-prov",
        type=pathlib.Path,
        default=None,
        help="Caminho de bootstrap_cluster_rmse_2024_resumo.prov.json",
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
        "--n-postos",
        type=int,
        default=None,
        help="Número esperado de postos",
    )

    args = parser.parse_args(argv)

    try:
        prov = executar(
            caminho_posto_metricas=args.posto_metricas,
            caminho_posto_prov=args.posto_prov,
            caminho_corredor=args.corredor,
            caminho_corredor_prov=args.corredor_prov,
            caminho_resumo=args.resumo,
            caminho_resumo_prov=args.resumo_prov,
            caminho_justo_postos=args.justo_postos,
            caminho_justo_prov=args.justo_prov,
            saida_csv=args.saida_csv,
            saida_prov=args.saida_prov,
            n_esperado=args.n_postos,
        )
        print(f"Gerado {prov['caminho_csv']} ({prov['linhas']} linhas, sha256={prov['sha256'][:8]}...)")
        print(f"Gerado {prov['caminho_prov']}")
        return 0
    except Exception as e:
        sys.stderr.write(f"Erro ao executar auditoria_bootstrap_bloco_2024: {e}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
