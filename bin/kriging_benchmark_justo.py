"""Benchmark justo de Kriging (Euclidiano e em Rede) × VMDa Oficial (PNCT, ano-base 2024).

Núcleo de ingestão, reconciliação, modelagem geoestatística em rede e no espaço
euclidiano, e validação do benchmark comparativo justo contra as modelagens do DNIT
nos 10 corredores federais.

Dependências científicas e geoespaciais (numpy, scipy, geopandas, pyproj, pyogrio, openpyxl)
são importadas exclusivamente de forma lazy nos pontos onde seu uso for estritamente
necessário, preservando o topo e os testes unitários leves (stdlib-only).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import pathlib
from collections.abc import Sequence
from typing import Any

from bin.pnct_caminhos import (
    distancias as pnct_distancias,
    eh_cl_dnit,
    eh_malha_nacional,
    filtrar_malha,
    lacuna_pla_max_km,
    lacunas_pla,
    linhagem as pnct_linhagem,
    malha_geojson,
    projetar as pnct_projetar,
    resultados_dir as pnct_resultados_dir,
    tem_sup_est_co,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados"
DEFAULT_RAW_DIR = ROOT / "raw"
DEFAULT_RAW_GEO_DIR = DEFAULT_RAW_DIR / "geo-referencia"
DEFAULT_RAW_PNCT_VMDA_DIR = DEFAULT_RAW_DIR / "pnct-vmda"
DEFAULT_RAW_CONTAGENS_DIR = DEFAULT_RAW_DIR / "pnct-contagens"

# Constantes da Decisão 2
# Herdadas
N_CLASSES: int = 10
MIN_PARES: int = 30
R_BOOT: int = 2000
N_MIN: int = 10
TOL_PD: float = 1e-9
CRS_TRABALHO: str = "EPSG:5880"

# Novas
SEMENTE: int = 20261021
TOL_PROJ_M: float = 50.0  # tolerância primária do pré-teste
DIAS_MIN_DNIT: int = 7
DIAS_PRINCIPAL: int = 240
DIAS_ESTRITO: int = 300
# Tolerância empírica de reconciliação de ficha física (veíc./dia).
# O VMDm mensal publica inteiros já arredondados; a composição ponderada
# acumula resíduo de discretização medido de até 3,35 veíc./dia nos 262
# postos com ficha 2024 (3,29 restrito aos corredores; máximo 2,67 nos 33
# postos com ficha 2025).
TOL_FICHA: float = 4.0
JANELA_2025: tuple[tuple[int, int], tuple[int, int]] = ((2024, 7), (2025, 6))

MESES_EXTENSO: dict[str, int] = {
    "janeiro": 1,
    "fevereiro": 2,
    "março": 3,
    "marco": 3,
    "abril": 4,
    "maio": 5,
    "junho": 6,
    "julho": 7,
    "agosto": 8,
    "setembro": 9,
    "outubro": 10,
    "novembro": 11,
    "dezembro": 12,
}


class PontoBenchmark(dict):
    """Ponto de benchmark com acesso flexível por chave e atributo."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            if name == "x_orig":
                return self.get("x", 0.0)
            if name == "y_orig":
                return self.get("y", 0.0)
            raise AttributeError(f"'PontoBenchmark' não tem o atributo '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def obter_dias(posto: dict[str, Any], ano_base: str = "2024") -> int:
    """Extrai contagem de dias representativos do posto conforme o ano_base.

    Cadeia por ano_base, parando no primeiro valor positivo (Decisão 4):
    - 2024: ``dias_ficha`` (diasConsiderados da ficha) → ``dias`` →
      ``dias_vmdm_civil`` (postos monitorados sem ficha anual, recorte
      ``todos_ge7``);
    - 2025_nt: ``dias_janela`` (ΣNºDias em jul/2024–jun/2025, que é o medido
      do ano-base) → ``dias``.
    """
    if ano_base == "2025_nt":
        chaves = ("dias_janela", "dias")
    else:
        chaves = ("dias_ficha", "dias", "dias_vmdm_civil")

    for k in chaves:
        if k in posto and posto[k] is not None:
            try:
                valor = int(posto[k])
            except (ValueError, TypeError):
                continue
            if valor > 0:
                return valor
    return 0


def dias_para_corte(posto: dict[str, Any], ano_base: str, dias_min: int) -> int:
    """Dias usados no corte do funil (Decisão 4).

    Em 2024, os cortes ≥ 240 usam exclusivamente o `diasConsiderados` da ficha
    ("o dias é o `diasConsiderados` da ficha"); o corte ≥ 7 aceita o ΣNºDias do
    `_vmdm.csv` para postos sem ficha. Em 2025_nt, sempre o ΣNºDias da janela.
    """
    if ano_base == "2024" and dias_min >= DIAS_PRINCIPAL:
        try:
            return int(posto.get("dias_ficha") or 0)
        except (ValueError, TypeError):
            return 0
    return obter_dias(posto, ano_base)


def ler_vmdm(texto: str) -> list[tuple[int, int, float]]:
    """Lê linhas Total de um arquivo _vmdm.csv.

    Retorna lista de tuplas (mes: 1..12, dias: int, vmdm: float).
    Processa apenas as linhas com Sentido == 'Total'.
    Lança ValueError se o mês for desconhecido.
    """
    texto = texto.lstrip("\ufeff")
    linhas: list[tuple[int, int, float]] = []
    leitor = csv.reader(io.StringIO(texto), delimiter=";")
    for row in leitor:
        if len(row) < 4:
            continue
        if row[1].strip().lower() != "total":
            continue
        mes_raw = row[0].strip()
        mes_norm = mes_raw.lower()
        if not mes_norm or mes_norm not in MESES_EXTENSO:
            raise ValueError(f"Mês desconhecido no VMDm: '{mes_raw}'")
        mes = MESES_EXTENSO[mes_norm]
        dias = int(row[2].strip())
        vmdm = float(row[3].strip().replace(",", "."))
        linhas.append((mes, dias, vmdm))
    return linhas


def medido_janela(
    meses_por_ano: dict[int, list[tuple[int, int, float]]],
    inicio: tuple[int, int],
    fim: tuple[int, int],
) -> tuple[float | None, int]:
    """Calcula a média ponderada do VMDm por dias dentro da janela [inicio, fim] (inclusive).

    inicio e fim são tuplas (ano, mes).
    Retorna (valor_ponderado, total_dias). Se total_dias == 0, retorna (None, 0).
    """
    soma_vol: float = 0.0
    soma_dias: int = 0

    for ano, lista_meses in sorted(meses_por_ano.items()):
        for mes, dias, vmdm in lista_meses:
            if inicio <= (ano, mes) <= fim:
                soma_vol += dias * vmdm
                soma_dias += dias

    if soma_dias == 0:
        return (None, 0)

    return (soma_vol / soma_dias, soma_dias)


def conferir_ficha(
    valor: float | None,
    dias: int,
    ficha_total: float | int,
    ficha_dias: int,
    tol: float = TOL_FICHA,
) -> None:
    """Aplica a guarda dura da Decisão 3 comparando a medição do ano civil com a ficha física.

    Lança ValueError se os dias divergirem ou se o valor ponderado divergir do
    total da ficha em mais de tol veíc./dia.
    """
    if valor is None:
        raise ValueError("Valor medido ausente para posto com ficha física.")

    if dias != ficha_dias:
        raise ValueError(
            f"Dias divergentes da ficha: medido={dias}, ficha={ficha_dias}"
        )

    delta = abs(valor - float(ficha_total))
    if delta > tol:
        raise ValueError(
            f"VMDa divergente da ficha: medido={valor:.4f}, ficha={ficha_total:.4f}, "
            f"delta={delta:.4f} > tolerância={tol}"
        )


def bloco_oficial(classifica: str | None) -> str:
    """Determina o bloco de comparação oficial com base na classificação funcional do trecho.

    Retorna:
    - 'referencial_ajuste' para links com classifica == 'Referencial'
    - 'fora_amostra' para links com classifica == '-'
    - 'excluir' para links com 'Não Simulável', 'Travessia', outros ou vazios.
    """
    if classifica is None:
        return "excluir"

    c = str(classifica).strip()
    c_lower = c.lower()

    if "não simulável" in c_lower or "nao simulavel" in c_lower or "travessia" in c_lower:
        return "excluir"

    if c == "Referencial":
        return "referencial_ajuste"

    if c == "-":
        return "fora_amostra"

    return "excluir"


def um_posto_por_link(
    postos: Sequence[dict[str, Any]],
    ano_base: str = "2024",
) -> list[dict[str, Any]]:
    """Garante no máximo um posto por link rodoviário (id_pnct).

    Se houver mais de um posto no mesmo link, seleciona o de maior número de
    dias. Em caso de empate em dias, desempata pelo menor id_posto lexicográfico.
    """
    por_link: dict[str, list[dict[str, Any]]] = {}
    for p in postos:
        link = str(p.get("id_pnct") or p.get("link") or "")
        por_link.setdefault(link, []).append(p)

    selecionados: list[dict[str, Any]] = []
    for link, grupo in por_link.items():
        if len(grupo) == 1:
            selecionados.append(grupo[0])
            continue

        def _chave_desempate(posto: dict[str, Any]) -> tuple[int, str]:
            dias_val = obter_dias(posto, ano_base)
            pid = str(posto.get("id_posto") or posto.get("id") or "")
            return (-dias_val, pid)

        melhor = min(grupo, key=_chave_desempate)
        selecionados.append(melhor)

    return selecionados


def _contar(grupo: Sequence[dict[str, Any]]) -> tuple[int, int, int]:
    """Conta postos únicos, links únicos e BRs únicas."""
    n_postos = len({str(p.get("id_posto") or p.get("id") or i) for i, p in enumerate(grupo)})
    n_links = len({str(p.get("id_pnct") or p.get("link")) for p in grupo if p.get("id_pnct") or p.get("link")})
    n_br = len({str(p.get("br")) for p in grupo if p.get("br")})
    return n_postos, n_links, n_br


def aplicar_funil(
    postos: Sequence[dict[str, Any]],
    ano_base: str = "2024",
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Aplica o funil de seleção cumulativo e extrai os recortes da Decisão 8.

    Retorna:
    - linhas_funil: lista de dicts com as 10 etapas cumulativas mais as linhas dos ramos
      de cada recorte (ano_base, tipo, ordem, etapa, regra, aplicado_sobre, n_postos, n_links, n_br).
    - recortes: dicionário contendo os postos selecionados para cada recorte:
      'principal_ge240', 'estrito_ge300', 'todos_ge7'.
    """
    tipo = "continua"

    # Etapa 1: Cadastro
    s1_cadastro = [p for p in postos if p.get("tipo", tipo) == tipo]

    # Etapa 2: Casado
    s2_casado = [
        p for p in s1_cadastro
        if p.get("casado", True) and (p.get("id_pnct") or p.get("link")) and not p.get("motivo_descarte")
    ]

    # Etapa 3: Nos corredores
    s3_corredores = [
        p for p in s2_casado
        if p.get("corredor", True) and p.get("no_corredor", True)
    ]

    # Etapa 4: Link com VMDa oficial do ano
    s4_oficial = [
        p for p in s3_corredores
        if p.get("vmda_oficial") is not None
    ]

    # Etapa 5: Medição >= 7 dias
    s5_ge7 = [
        p for p in s4_oficial
        if obter_dias(p, ano_base) >= DIAS_MIN_DNIT
    ]

    # Etapa 6: >= 240 dias
    s6_ge240 = [
        p for p in s5_ge7
        if dias_para_corte(p, ano_base, DIAS_PRINCIPAL) >= DIAS_PRINCIPAL
    ]

    # Etapa 7: >= 300 dias
    s7_ge300 = [
        p for p in s6_ge240
        if dias_para_corte(p, ano_base, DIAS_ESTRITO) >= DIAS_ESTRITO
    ]

    # Etapa 8: Não Simulável excluído (sobre s7_ge300 no funil estrito cumulativo)
    s8_sem_ns = [
        p for p in s7_ge300
        if bloco_oficial(p.get("classifica") or p.get("classifica_link")) != "excluir"
        and not p.get("nao_simulavel")
    ]

    # Etapa 9: 1 posto por link
    s9_um_posto = um_posto_por_link(s8_sem_ns, ano_base)

    # Etapa 10: Projetado na rede
    s10_rede = [
        p for p in s9_um_posto
        if p.get("projetado_rede") is True
    ]

    # Construção dos recortes a partir da base (etapa 4 com VMDa oficial nos corredores)
    def _filtrar_recorte(candidatos: list[dict[str, Any]], dias_min: int) -> list[dict[str, Any]]:
        passo_dias = [p for p in candidatos if dias_para_corte(p, ano_base, dias_min) >= dias_min]
        passo_ns = [
            p for p in passo_dias
            if bloco_oficial(p.get("classifica") or p.get("classifica_link")) != "excluir"
            and not p.get("nao_simulavel")
        ]
        passo_um = um_posto_por_link(passo_ns, ano_base)
        passo_rede = [p for p in passo_um if p.get("projetado_rede") is True]
        return passo_rede

    rec_principal = _filtrar_recorte(s4_oficial, DIAS_PRINCIPAL)
    rec_estrito = _filtrar_recorte(s4_oficial, DIAS_ESTRITO)
    rec_todos = _filtrar_recorte(s4_oficial, DIAS_MIN_DNIT)

    recortes = {
        "principal_ge240": rec_principal,
        "estrito_ge300": rec_estrito,
        "todos_ge7": rec_todos,
    }

    # Montagem das linhas do funil
    definicoes_etapas = [
        (1, "cadastro", "postos contínuos cadastrados no PNCT", "universo", s1_cadastro),
        (2, "casado", "posto casado a link rodoviário", "cadastro", s2_casado),
        (3, "nos corredores", "link pertencente aos 10 corredores", "casado", s3_corredores),
        (4, "link com VMDa oficial do ano", "link com VMDa oficial publicado na camada VGeo", "nos corredores", s4_oficial),
        (5, "medição ≥ 7 dias", "medição válida com pelo menos 7 dias", "link com VMDa oficial do ano", s5_ge7),
        (6, "≥ 240", "representatividade mínima DNIT (≥ 240 dias)", "medição ≥ 7 dias", s6_ge240),
        (7, "≥ 300", "representatividade estrita (≥ 300 dias)", "≥ 240", s7_ge300),
        (8, "Não Simulável excluído", "exclusão de trechos Não Simuláveis", "≥ 300", s8_sem_ns),
        (9, "1 posto por link", "desempate de links com múltiplos postos", "Não Simulável excluído", s9_um_posto),
        (10, "projetado na rede", "projeção válida no grafo SNV (≤ 50 m) na componente principal", "1 posto por link", s10_rede),
    ]

    linhas_funil: list[dict[str, Any]] = []
    for ordem, etapa, regra, aplicado_sobre, grupo in definicoes_etapas:
        np, nl, nbr = _contar(grupo)
        linhas_funil.append({
            "ano_base": ano_base,
            "tipo": tipo,
            "ordem": ordem,
            "etapa": etapa,
            "regra": regra,
            "aplicado_sobre": aplicado_sobre,
            "n_postos": np,
            "n_links": nl,
            "n_br": nbr,
        })

    # Linhas-ramo que dão o n final de cada recorte
    ramos_definicoes = [
        (11, "ramo_principal_ge240", "recorte principal (dias ≥ 240, sem NS, 1 posto/link, rede)", "link com VMDa oficial do ano", rec_principal),
        (12, "ramo_estrito_ge300", "recorte estrito (dias ≥ 300, sem NS, 1 posto/link, rede)", "link com VMDa oficial do ano", rec_estrito),
        (13, "ramo_todos_ge7", "recorte sensibilidade (dias ≥ 7, sem NS, 1 posto/link, rede)", "link com VMDa oficial do ano", rec_todos),
    ]

    for ordem, etapa, regra, aplicado_sobre, grupo in ramos_definicoes:
        np, nl, nbr = _contar(grupo)
        linhas_funil.append({
            "ano_base": ano_base,
            "tipo": tipo,
            "ordem": ordem,
            "etapa": etapa,
            "regra": regra,
            "aplicado_sobre": aplicado_sobre,
            "n_postos": np,
            "n_links": nl,
            "n_br": nbr,
        })

    return linhas_funil, recortes


def leitura(
    n: int,
    ic_inf: float | None,
    ic_sup: float | None,
    bloco: str,
    n_min: int = N_MIN,
) -> str:
    """Regra mecânica de leitura de veredito baseada no IC 95% bootstrap pareado (Decisão 7).

    - Em 'referencial_ajuste', a leitura é sempre 'assimetrico_in_sample'.
    - Se n < n_min ou intervalo de confiança ausente, retorna 'n_insuficiente'.
    - Se ic_sup < 0, o primeiro modelo foi estritamente melhor: 'melhor'.
    - Se ic_inf > 0, o primeiro modelo foi estritamente pior: 'pior'.
    - Se o IC contém zero (ic_inf <= 0 <= ic_sup), retorna 'sem_diferenca_demonstrada'.
    """
    if bloco == "referencial_ajuste":
        return "assimetrico_in_sample"

    if n < n_min or ic_inf is None or ic_sup is None:
        return "n_insuficiente"

    if ic_sup < 0:
        return "melhor"
    if ic_inf > 0:
        return "pior"
    return "sem_diferenca_demonstrada"


# ---------------------------------------------------------------------------
# Verificadores de hash e integridade de insumos
# ---------------------------------------------------------------------------

def _calcular_sha256(caminho: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def conferir_manifestos(
    caminho_geo_manifest: pathlib.Path,
    caminho_pnct_manifest: pathlib.Path,
    caminho_geojson: pathlib.Path | None,
    caminho_vgeo_2024: pathlib.Path,
    caminho_vgeo_2025: pathlib.Path,
    caminho_xlsx_2024: pathlib.Path,
    caminho_xlsx_2025: pathlib.Path,
    caminho_raw_manifest: pathlib.Path,
) -> None:
    """Confere rigorosamente os hashes SHA-256 de todas as fontes brutas contra os manifests."""
    with open(caminho_geo_manifest, encoding="utf-8") as f:
        m_geo = json.load(f)
    if caminho_geojson is not None:  # cl_dnit* usa a rede VGeo, não o GeoJSON do SNV
        chave_geo = "dnit_snv_nacional" if eh_malha_nacional(pnct_linhagem()) else "dnit_snv_corredores"
        exp_geo = m_geo["arquivos"][chave_geo]["sha256"]
        obt_geo = _calcular_sha256(caminho_geojson)
        if obt_geo != exp_geo:
            raise ValueError(f"Hash divergente no GeoJSON SNV ({chave_geo}): esperado {exp_geo}, obtido {obt_geo}")

    with open(caminho_pnct_manifest, encoding="utf-8") as f:
        m_pnct = json.load(f)
    arquivos_pnct = {a["arquivo_local"]: a["sha256"] for a in m_pnct.get("arquivos", [])}

    checar = [
        (caminho_vgeo_2024, "raw/pnct-vmda/vmda_modelagem_2024.zip"),
        (caminho_vgeo_2025, "raw/pnct-vmda/vmda_modelagem_2025.zip"),
        (caminho_xlsx_2024, "raw/pnct-vmda/VMDa_2024.xlsx"),
        (caminho_xlsx_2025, "raw/pnct-vmda/VMDa_2025.xlsx"),
        (caminho_raw_manifest, "raw/pnct-contagens/manifest.json"),
    ]
    for p, rel in checar:
        exp_h = arquivos_pnct.get(rel)
        if exp_h:
            obt_h = _calcular_sha256(p)
            if obt_h != exp_h:
                raise ValueError(f"Hash divergente em {rel}: esperado {exp_h}, obtido {obt_h}")


# ---------------------------------------------------------------------------
# Métricas agregadas e leitura mecânica (Decisões 6 e 7)
# ---------------------------------------------------------------------------

MODELOS_KRIGING: dict[str, tuple[str, str, str, str, str]] = {
    "rede_exp": ("vmda_rede_exp", "geh_rede_exp", "faixa_rede_exp", "z_rede_exp", "motivo_rede_exp"),
    "euclid_c2": ("vmda_euclid_c2", "geh_euclid_c2", "faixa_euclid_c2", "z_euclid_c2", "motivo_euclid_c2"),
    "euclid_exp": ("vmda_euclid_exp", "geh_euclid_exp", "faixa_euclid_exp", "z_euclid_exp", "motivo_euclid_exp"),
}

COLUNAS_METRICAS = [
    "ano_base", "recorte", "esquema", "tipo", "bloco_oficial", "modelo", "comparador",
    "n", "rmse", "mae", "me", "pct_faixa_a", "delta_geh", "ic_inf", "ic_sup",
    "leitura", "motivo", "media_z", "var_z", "cobertura_95",
]


def calcular_metricas(
    linhas_benchmark: list[dict[str, Any]],
    concorda_por_posto: dict[tuple[str, str], str],
    r_boot: int = R_BOOT,
    semente: int = SEMENTE,
) -> list[dict[str, Any]]:
    """Calcula as métricas agregadas do benchmark (Decisões 6 e 7, passo 4).

    Formato longo: uma linha por (ano_base, recorte, esquema, tipo,
    bloco_oficial, modelo[, comparador]) com n, RMSE, MAE, ME, % faixa A,
    calibração de z, e — nas linhas de comparação — ΔGEH médio, IC 95%
    bootstrap pareado e a leitura mecânica da Decisão 7.

    As métricas de modelo são calculadas sobre os postos válidos em TODOS os
    modelos de kriging (interseção), garantindo comparabilidade. Blocos com
    n < N_MIN têm os valores suprimidos (`n_insuficiente`).
    """
    import numpy as np
    from bin.kriging_benchmark_limpo_2025 import calibracao
    from bin.network_kriging_benchmark_2025 import delta_pareado_bootstrap

    grupos: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for r in linhas_benchmark:
        grupos.setdefault((r["ano_base"], r["recorte"], r["esquema"], r["tipo"]), []).append(r)

    linhas: list[dict[str, Any]] = []

    def _linha(
        chave: tuple[str, str, str, str, str],
        modelo: str,
        comparador: str,
        n: int,
        motivo: str = "",
        **vals: Any,
    ) -> dict[str, Any]:
        row = dict.fromkeys(COLUNAS_METRICAS, "")
        row.update({
            "ano_base": chave[0],
            "recorte": chave[1],
            "esquema": chave[2],
            "tipo": chave[3],
            "bloco_oficial": chave[4],
            "modelo": modelo,
            "comparador": comparador,
            "n": n,
            "leitura": "assimetrico_in_sample" if chave[4] == "referencial_ajuste" else "",
            "motivo": motivo,
        })
        row.update(vals)
        return row

    for (ano_b, rec, esq, tipo), rows in grupos.items():
        blocos: list[str] = ["todos"]
        blocos += [b for b in ("referencial_ajuste", "fora_amostra") if any(r["bloco_oficial"] == b for r in rows)]
        for bloco in blocos:
            chave = (ano_b, rec, esq, tipo, bloco)
            rows_b = [r for r in rows if bloco == "todos" or r["bloco_oficial"] == bloco]

            # Interseção de postos válidos em todos os modelos de kriging
            validos: set[str] | None = None
            por_modelo: dict[str, dict[str, dict[str, Any]]] = {}
            for mod, (v_col, _g, _f, _z, m_col) in MODELOS_KRIGING.items():
                d = {r["id_posto"]: r for r in rows_b if not r[m_col] and r[v_col]}
                por_modelo[mod] = d
                validos = set(d) if validos is None else (validos & set(d))
            d_ofc = {r["id_posto"]: r for r in rows_b if r["vmda_oficial"]}
            ids = sorted((validos or set()) & set(d_ofc))
            n = len(ids)
            suficiente = n >= N_MIN

            # Linhas de modelo (métricas sobre o mesmo conjunto)
            if not suficiente:
                for mod in (*MODELOS_KRIGING, "oficial"):
                    linhas.append(_linha(chave, mod, "", n, motivo="n_insuficiente"))
            else:
                medidos = np.array([float(d_ofc[i]["vmda_medido"]) for i in ids])
                for mod in (*MODELOS_KRIGING, "oficial"):
                    if mod == "oficial":
                        preds = np.array([float(d_ofc[i]["vmda_oficial"]) for i in ids])
                        faixas = [d_ofc[i]["faixa_oficial"] for i in ids]
                        z_vals: list[float] = []
                    else:
                        v_col, _g, _f, z_col, _m = MODELOS_KRIGING[mod]
                        preds = np.array([float(por_modelo[mod][i][v_col]) for i in ids])
                        faixas = [por_modelo[mod][i][f"faixa_{mod}"] for i in ids]
                        z_vals = [float(por_modelo[mod][i][z_col]) for i in ids]
                    err = preds - medidos
                    extras: dict[str, Any] = {
                        "rmse": f"{float(np.sqrt(np.mean(err ** 2))):.2f}",
                        "mae": f"{float(np.mean(np.abs(err))):.2f}",
                        "me": f"{float(np.mean(err)):.2f}",
                        "pct_faixa_a": f"{100.0 * sum(1 for f in faixas if f == 'A') / n:.1f}",
                    }
                    if mod != "oficial":
                        cal = calibracao(z_vals)
                        if cal.get("motivo", "") == "":
                            extras["media_z"] = f"{cal['media_z']:.4f}"
                            extras["var_z"] = f"{cal['var_z']:.4f}"
                            extras["cobertura_95"] = f"{cal['cobertura_95']:.1f}"
                    linhas.append(_linha(chave, mod, "", n, **extras))

            # Comparações pareadas (Decisão 7)
            pares: list[tuple[str, str]] = [("rede_exp", "euclid_c2"), ("rede_exp", "euclid_exp")]
            if bloco == "fora_amostra":
                pares += [(mod, "oficial") for mod in MODELOS_KRIGING]

            for mod_a, mod_b in pares:
                if not suficiente:
                    leitura_bloco = leitura(n, None, None, bloco)
                    linhas.append(_linha(chave, mod_a, mod_b, n, motivo="n_insuficiente", leitura=leitura_bloco))
                    continue
                if mod_b == "oficial":
                    geh_a = [float(por_modelo[mod_a][i][f"geh_{mod_a}"]) for i in ids]
                    geh_b = [float(d_ofc[i]["geh_oficial"]) for i in ids]
                else:
                    geh_a = [float(por_modelo[mod_a][i][f"geh_{mod_a}"]) for i in ids]
                    geh_b = [float(por_modelo[mod_b][i][f"geh_{mod_b}"]) for i in ids]
                res = delta_pareado_bootstrap(geh_a, geh_b, r_boot=r_boot, semente=semente)
                linhas.append(_linha(
                    chave, mod_a, mod_b, n,
                    delta_geh=f"{res.delta_geh_medio:.4f}" if res.delta_geh_medio is not None else "",
                    ic_inf=f"{res.ic_inf_geh:.4f}" if res.ic_inf_geh is not None else "",
                    ic_sup=f"{res.ic_sup_geh:.4f}" if res.ic_sup_geh is not None else "",
                    leitura=leitura(n, res.ic_inf_geh, res.ic_sup_geh, bloco),
                ))

            # Diagnóstico de concordância de faixa publicada (Decisão 6)
            if bloco == "referencial_ajuste" and tipo == "continua":
                conc = [concorda_por_posto.get((ano_b, r["id_posto"]), "") for r in rows_b]
                conc = [c for c in conc if c != ""]
                n_c = len(conc)
                if n_c > 0:
                    linhas.append(_linha(
                        chave, "concordancia_faixa_publicada", "faixa_geh", n_c,
                        pct_faixa_a=f"{100.0 * sum(1 for c in conc if c == '1') / n_c:.1f}",
                    ))
                else:
                    linhas.append(_linha(chave, "concordancia_faixa_publicada", "faixa_geh", 0, motivo="sem_faixa_publicada"))

    ano_ord = {"2024": 0, "2025_nt": 1}
    esq_ord = {"loocv": 0, "bloco_corredor": 1, "cobertura_ciclo": 2}
    rec_ord = {"principal_ge240": 0, "estrito_ge300": 1, "todos_ge7": 2}
    bloco_ord = {"todos": 0, "referencial_ajuste": 1, "fora_amostra": 2}
    mod_ord = {"rede_exp": 0, "euclid_c2": 1, "euclid_exp": 2, "oficial": 3, "concordancia_faixa_publicada": 4}
    linhas.sort(key=lambda r: (
        ano_ord.get(r["ano_base"], 9),
        rec_ord.get(r["recorte"], 9),
        esq_ord.get(r["esquema"], 9),
        0 if r["tipo"] == "continua" else 1,
        bloco_ord.get(r["bloco_oficial"], 9),
        mod_ord.get(r["modelo"], 9),
        r["comparador"],
    ))
    return linhas




def _modelar_dobras(
    anos_bases_map: Sequence[tuple[str, dict[str, list[Any]]]],
    ctx_por_ano: dict[str, tuple[dict[str, int], Any, Any]],
    postos_cobertura_2024: Sequence[dict[str, Any]],
    dobras_fn: Any,
    recortes_nomes: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Modelagem geoestatística (Kriging euclidiano e em rede) por dobra (passo 11 do pipeline).

    `ctx_por_ano[ano]` = (índice id_posto -> linha, matriz de rede, matriz euclidiana);
    `dobras_fn(pontos_alvo, esquema, ano_base)` devolve as dobras (treino/teste).
    """
    import numpy as np
    from bin.kriging_benchmark_limpo_2025 import (
        ajustar_dobra,
        faixa_geh,
        geh,
        krigar_lognormal,
    )
    from bin.network_kriging_benchmark_2025 import (
        ajustar_dobra_d,
        checar_pd,
        krigar_lognormal_d,
    )

    linhas_benchmark: list[dict[str, Any]] = []
    linhas_variogramas: list[dict[str, Any]] = []

    esquemas = ["loocv", "bloco_corredor"]

    for ano_b, recs_b in anos_bases_map:
        id_dist_idx, matriz_rede, matriz_euclid = ctx_por_ano[ano_b]
        for rec_nome in recortes_nomes:
            pts_brutos = recs_b.get(rec_nome, [])
            pts_rec = [PontoBenchmark(p) for p in pts_brutos]
            for p in pts_rec:
                p.y_log = math.log(p.vmda_medido)

            n_rec = len(pts_rec)
            if n_rec == 0:
                continue

            for esq in esquemas:
                dobras_esq = dobras_fn(pts_rec, esq, ano_b)
                for d in dobras_esq:
                    # Guarda dura: nenhum posto de teste no treino da sua dobra
                    ids_tr = {p.id_posto for p in d.treino}
                    ids_te = {p.id_posto for p in d.teste}
                    if not ids_te.isdisjoint(ids_tr):
                        raise ValueError(f"Guarda dura violada: vazamento de teste no treino da dobra {d.nome}")

                    tr_idx = [id_dist_idx[p.id_posto] for p in d.treino]
                    xy_tr = np.array([[p.x, p.y] for p in d.treino], dtype=float)
                    y_tr = np.array([p.y_log for p in d.treino], dtype=float)

                    # (a) euclid_c2
                    res_c2 = ajustar_dobra(xy_tr, y_tr, n_classes=N_CLASSES, min_pares=MIN_PARES)
                    mod_c2 = res_c2.modelo
                    linhas_variogramas.append({
                        "ano_base": ano_b,
                        "esquema": esq,
                        "recorte": rec_nome,
                        "dobra": d.nome,
                        "modelo": "euclid_c2",
                        "familia": mod_c2.tipo if mod_c2 else "",
                        "pepita": f"{mod_c2.pepita:.4f}" if mod_c2 else "",
                        "patamar": f"{mod_c2.patamar:.4f}" if mod_c2 else "",
                        "alcance": f"{mod_c2.alcance:.4f}" if mod_c2 else "",
                        "sse": f"{mod_c2.sse:.6f}" if mod_c2 else "",
                        "n_treino": res_c2.n_treino,
                        "n_classes_usadas": res_c2.n_classes_usadas,
                        "min_autovalor": "",
                        "pd_ok": "",
                        "motivo": res_c2.motivo or "",
                    })

                    # (b) euclid_exp
                    D_eu_tr = matriz_euclid[np.ix_(tr_idx, tr_idx)]
                    res_ee = ajustar_dobra_d(D_eu_tr, y_tr, n_classes=N_CLASSES, min_pares=MIN_PARES)
                    mod_ee = res_ee.modelo
                    if mod_ee is not None:
                        pd_ee = checar_pd(D_eu_tr, mod_ee, tol_pd=TOL_PD)
                        min_eig_ee = f"{pd_ee.min_autovalor:.6e}"
                        pd_ok_ee = "1" if pd_ee.pd_ok else "0"
                        motivo_ee = "" if pd_ee.pd_ok else "covariancia_nao_pd"
                    else:
                        pd_ee = None
                        min_eig_ee = ""
                        pd_ok_ee = ""
                        motivo_ee = res_ee.motivo or "ajuste_falhou"

                    linhas_variogramas.append({
                        "ano_base": ano_b,
                        "esquema": esq,
                        "recorte": rec_nome,
                        "dobra": d.nome,
                        "modelo": "euclid_exp",
                        "familia": mod_ee.tipo if mod_ee else "",
                        "pepita": f"{mod_ee.pepita:.4f}" if mod_ee else "",
                        "patamar": f"{mod_ee.patamar:.4f}" if mod_ee else "",
                        "alcance": f"{mod_ee.alcance:.4f}" if mod_ee else "",
                        "sse": f"{mod_ee.sse:.6f}" if mod_ee else "",
                        "n_treino": res_ee.n_treino,
                        "n_classes_usadas": res_ee.n_classes_usadas,
                        "min_autovalor": min_eig_ee,
                        "pd_ok": pd_ok_ee,
                        "motivo": motivo_ee,
                    })

                    # (c) rede_exp
                    D_re_tr = matriz_rede[np.ix_(tr_idx, tr_idx)]
                    res_re = ajustar_dobra_d(D_re_tr, y_tr, n_classes=N_CLASSES, min_pares=MIN_PARES)
                    mod_re = res_re.modelo
                    if mod_re is not None:
                        pd_re = checar_pd(D_re_tr, mod_re, tol_pd=TOL_PD)
                        min_eig_re = f"{pd_re.min_autovalor:.6e}"
                        pd_ok_re = "1" if pd_re.pd_ok else "0"
                        motivo_re = "" if pd_re.pd_ok else "covariancia_nao_pd"
                    else:
                        pd_re = None
                        min_eig_re = ""
                        pd_ok_re = ""
                        motivo_re = res_re.motivo or "ajuste_falhou"

                    linhas_variogramas.append({
                        "ano_base": ano_b,
                        "esquema": esq,
                        "recorte": rec_nome,
                        "dobra": d.nome,
                        "modelo": "rede_exp",
                        "familia": mod_re.tipo if mod_re else "",
                        "pepita": f"{mod_re.pepita:.4f}" if mod_re else "",
                        "patamar": f"{mod_re.patamar:.4f}" if mod_re else "",
                        "alcance": f"{mod_re.alcance:.4f}" if mod_re else "",
                        "sse": f"{mod_re.sse:.6f}" if mod_re else "",
                        "n_treino": res_re.n_treino,
                        "n_classes_usadas": res_re.n_classes_usadas,
                        "min_autovalor": min_eig_re,
                        "pd_ok": pd_ok_re,
                        "motivo": motivo_re,
                    })

                    # Predição em cada alvo de teste
                    for target in d.teste:
                        t_idx = id_dist_idx[target.id_posto]
                        g_ofc = geh(target.vmda_oficial, target.vmda_medido)
                        fg_ofc = faixa_geh(g_ofc) or ""

                        # Predição euclid_c2
                        if mod_c2 is not None:
                            y_c2, var_c2, mu_c2, vk_c2, vkm_c2 = krigar_lognormal(
                                xy_tr, y_tr, [target.x, target.y], mod_c2
                            )
                            y_c2_f = float(y_c2)
                            var_c2_f = float(var_c2)
                            mu_c2_f = float(mu_c2)
                            vk_c2_f = float(vk_c2)
                            vkm_c2_f = float(vkm_c2)
                            sigma_c2 = math.sqrt(var_c2_f) if var_c2_f > 0.0 else 0.0
                            z_c2_f = (target.y_log - y_c2_f) / sigma_c2 if sigma_c2 > 0.0 else None
                            gk_c2_f = geh(vk_c2_f, target.vmda_medido)
                            fg_c2 = faixa_geh(gk_c2_f) or ""
                            motivo_c2_pt = ""
                        else:
                            y_c2_f = var_c2_f = mu_c2_f = vk_c2_f = vkm_c2_f = z_c2_f = gk_c2_f = None
                            fg_c2 = ""
                            motivo_c2_pt = res_c2.motivo or "ajuste_falhou"

                        # Predição euclid_exp
                        if mod_ee is not None and pd_ee is not None and pd_ee.pd_ok:
                            d_alvo_ee = matriz_euclid[tr_idx, t_idx]
                            y_ee, var_ee, mu_ee, vk_ee, vkm_ee = krigar_lognormal_d(
                                D_eu_tr, y_tr, d_alvo_ee, mod_ee
                            )
                            y_ee_f = float(y_ee)
                            var_ee_f = float(var_ee)
                            mu_ee_f = float(mu_ee)
                            vk_ee_f = float(vk_ee)
                            vkm_ee_f = float(vkm_ee)
                            sigma_ee = math.sqrt(var_ee_f) if var_ee_f > 0.0 else 0.0
                            z_ee_f = (target.y_log - y_ee_f) / sigma_ee if sigma_ee > 0.0 else None
                            gk_ee_f = geh(vk_ee_f, target.vmda_medido)
                            fg_ee = faixa_geh(gk_ee_f) or ""
                            motivo_ee_pt = ""
                        else:
                            y_ee_f = var_ee_f = mu_ee_f = vk_ee_f = vkm_ee_f = z_ee_f = gk_ee_f = None
                            fg_ee = ""
                            motivo_ee_pt = motivo_ee

                        # Predição rede_exp
                        if mod_re is not None and pd_re is not None and pd_re.pd_ok:
                            d_alvo_re = matriz_rede[tr_idx, t_idx]
                            y_re, var_re, mu_re, vk_re, vkm_re = krigar_lognormal_d(
                                D_re_tr, y_tr, d_alvo_re, mod_re
                            )
                            y_re_f = float(y_re)
                            var_re_f = float(var_re)
                            mu_re_f = float(mu_re)
                            vk_re_f = float(vk_re)
                            vkm_re_f = float(vkm_re)
                            sigma_re = math.sqrt(var_re_f) if var_re_f > 0.0 else 0.0
                            z_re_f = (target.y_log - y_re_f) / sigma_re if sigma_re > 0.0 else None
                            gk_re_f = geh(vk_re_f, target.vmda_medido)
                            fg_re = faixa_geh(gk_re_f) or ""
                            motivo_re_pt = ""
                        else:
                            y_re_f = var_re_f = mu_re_f = vk_re_f = vkm_re_f = z_re_f = gk_re_f = None
                            fg_re = ""
                            motivo_re_pt = motivo_re

                        delta_c2 = f"{gk_re_f - gk_c2_f:.4f}" if (gk_re_f is not None and gk_c2_f is not None) else ""
                        delta_ee = f"{gk_re_f - gk_ee_f:.4f}" if (gk_re_f is not None and gk_ee_f is not None) else ""
                        delta_ofc = f"{gk_re_f - g_ofc:.4f}" if (gk_re_f is not None and g_ofc is not None) else ""

                        linhas_benchmark.append({
                            "ano_base": ano_b,
                            "esquema": esq,
                            "recorte": rec_nome,
                            "dobra": d.nome,
                            "tipo": "continua",
                            "id_posto": target.id_posto,
                            "id_pnct": target.id_pnct,
                            "br": target.br,
                            "uf": target.uf,
                            "bloco_oficial": target.bloco_oficial,
                            "classifica_link": target.classifica_link,
                            "snv_distante": target.snv_distante,
                            "n_candidatos_snv": target.n_candidatos_snv,
                            "nao_simulavel": target.nao_simulavel,
                            "superposto": target.superposto,
                            "vmda_medido": f"{target.vmda_medido:.2f}",
                            "vmda_oficial": f"{target.vmda_oficial:.2f}" if target.vmda_oficial is not None else "",
                            # rede_exp
                            "y_rede_exp": f"{y_re_f:.4f}" if y_re_f is not None else "",
                            "var_rede_exp": f"{var_re_f:.4f}" if var_re_f is not None else "",
                            "mu_rede_exp": f"{mu_re_f:.4f}" if mu_re_f is not None else "",
                            "vmda_rede_exp": f"{vk_re_f:.4f}" if vk_re_f is not None else "",
                            "vmda_rede_exp_mediana": f"{vkm_re_f:.4f}" if vkm_re_f is not None else "",
                            "z_rede_exp": f"{z_re_f:.4f}" if z_re_f is not None else "",
                            "geh_rede_exp": f"{gk_re_f:.4f}" if gk_re_f is not None else "",
                            "faixa_rede_exp": fg_re,
                            "motivo_rede_exp": motivo_re_pt,
                            # euclid_c2
                            "y_euclid_c2": f"{y_c2_f:.4f}" if y_c2_f is not None else "",
                            "var_euclid_c2": f"{var_c2_f:.4f}" if var_c2_f is not None else "",
                            "mu_euclid_c2": f"{mu_c2_f:.4f}" if mu_c2_f is not None else "",
                            "vmda_euclid_c2": f"{vk_c2_f:.4f}" if vk_c2_f is not None else "",
                            "vmda_euclid_c2_mediana": f"{vkm_c2_f:.4f}" if vkm_c2_f is not None else "",
                            "z_euclid_c2": f"{z_c2_f:.4f}" if z_c2_f is not None else "",
                            "geh_euclid_c2": f"{gk_c2_f:.4f}" if gk_c2_f is not None else "",
                            "faixa_euclid_c2": fg_c2,
                            "motivo_euclid_c2": motivo_c2_pt,
                            # euclid_exp
                            "y_euclid_exp": f"{y_ee_f:.4f}" if y_ee_f is not None else "",
                            "var_euclid_exp": f"{var_ee_f:.4f}" if var_ee_f is not None else "",
                            "mu_euclid_exp": f"{mu_ee_f:.4f}" if mu_ee_f is not None else "",
                            "vmda_euclid_exp": f"{vk_ee_f:.4f}" if vk_ee_f is not None else "",
                            "vmda_euclid_exp_mediana": f"{vkm_ee_f:.4f}" if vkm_ee_f is not None else "",
                            "z_euclid_exp": f"{z_ee_f:.4f}" if z_ee_f is not None else "",
                            "geh_euclid_exp": f"{gk_ee_f:.4f}" if gk_ee_f is not None else "",
                            "faixa_euclid_exp": fg_ee,
                            "motivo_euclid_exp": motivo_ee_pt,
                            # oficial e deltas
                            "geh_oficial": f"{g_ofc:.4f}" if g_ofc is not None else "",
                            "faixa_oficial": fg_ofc,
                            "delta_geh_rede_vs_euclid_c2": delta_c2,
                            "delta_geh_rede_vs_euclid_exp": delta_ee,
                            "delta_geh_rede_vs_oficial": delta_ofc,
                        })

            # Modelo global para Cobertura (apenas ano-base 2024)
            if ano_b == "2024" and len(postos_cobertura_2024) > 0:
                tr_glob_idx = [id_dist_idx[p.id_posto] for p in pts_rec]
                xy_glob = np.array([[p.x, p.y] for p in pts_rec], dtype=float)
                y_glob = np.array([p.y_log for p in pts_rec], dtype=float)

                # Ajuste global dos 3 modelos
                res_c2_glob = ajustar_dobra(xy_glob, y_glob, n_classes=N_CLASSES, min_pares=MIN_PARES)
                mod_c2_glob = res_c2_glob.modelo

                D_eu_glob = matriz_euclid[np.ix_(tr_glob_idx, tr_glob_idx)]
                res_ee_glob = ajustar_dobra_d(D_eu_glob, y_glob, n_classes=N_CLASSES, min_pares=MIN_PARES)
                mod_ee_glob = res_ee_glob.modelo
                pd_ee_glob = checar_pd(D_eu_glob, mod_ee_glob, tol_pd=TOL_PD) if mod_ee_glob else None

                D_re_glob = matriz_rede[np.ix_(tr_glob_idx, tr_glob_idx)]
                res_re_glob = ajustar_dobra_d(D_re_glob, y_glob, n_classes=N_CLASSES, min_pares=MIN_PARES)
                mod_re_glob = res_re_glob.modelo
                pd_re_glob = checar_pd(D_re_glob, mod_re_glob, tol_pd=TOL_PD) if mod_re_glob else None

                # Registro dos variogramas globais
                linhas_variogramas.append({
                    "ano_base": ano_b,
                    "esquema": "cobertura_ciclo",
                    "recorte": rec_nome,
                    "dobra": "global",
                    "modelo": "euclid_c2",
                    "familia": mod_c2_glob.tipo if mod_c2_glob else "",
                    "pepita": f"{mod_c2_glob.pepita:.4f}" if mod_c2_glob else "",
                    "patamar": f"{mod_c2_glob.patamar:.4f}" if mod_c2_glob else "",
                    "alcance": f"{mod_c2_glob.alcance:.4f}" if mod_c2_glob else "",
                    "sse": f"{mod_c2_glob.sse:.6f}" if mod_c2_glob else "",
                    "n_treino": res_c2_glob.n_treino,
                    "n_classes_usadas": res_c2_glob.n_classes_usadas,
                    "min_autovalor": "",
                    "pd_ok": "",
                    "motivo": res_c2_glob.motivo or "",
                })
                linhas_variogramas.append({
                    "ano_base": ano_b,
                    "esquema": "cobertura_ciclo",
                    "recorte": rec_nome,
                    "dobra": "global",
                    "modelo": "euclid_exp",
                    "familia": mod_ee_glob.tipo if mod_ee_glob else "",
                    "pepita": f"{mod_ee_glob.pepita:.4f}" if mod_ee_glob else "",
                    "patamar": f"{mod_ee_glob.patamar:.4f}" if mod_ee_glob else "",
                    "alcance": f"{mod_ee_glob.alcance:.4f}" if mod_ee_glob else "",
                    "sse": f"{mod_ee_glob.sse:.6f}" if mod_ee_glob else "",
                    "n_treino": res_ee_glob.n_treino,
                    "n_classes_usadas": res_ee_glob.n_classes_usadas,
                    "min_autovalor": f"{pd_ee_glob.min_autovalor:.6e}" if pd_ee_glob else "",
                    "pd_ok": "1" if (pd_ee_glob and pd_ee_glob.pd_ok) else "0" if pd_ee_glob else "",
                    "motivo": "" if (pd_ee_glob and pd_ee_glob.pd_ok) else "covariancia_nao_pd" if pd_ee_glob else res_ee_glob.motivo or "ajuste_falhou",
                })
                linhas_variogramas.append({
                    "ano_base": ano_b,
                    "esquema": "cobertura_ciclo",
                    "recorte": rec_nome,
                    "dobra": "global",
                    "modelo": "rede_exp",
                    "familia": mod_re_glob.tipo if mod_re_glob else "",
                    "pepita": f"{mod_re_glob.pepita:.4f}" if mod_re_glob else "",
                    "patamar": f"{mod_re_glob.patamar:.4f}" if mod_re_glob else "",
                    "alcance": f"{mod_re_glob.alcance:.4f}" if mod_re_glob else "",
                    "sse": f"{mod_re_glob.sse:.6f}" if mod_re_glob else "",
                    "n_treino": res_re_glob.n_treino,
                    "n_classes_usadas": res_re_glob.n_classes_usadas,
                    "min_autovalor": f"{pd_re_glob.min_autovalor:.6e}" if pd_re_glob else "",
                    "pd_ok": "1" if (pd_re_glob and pd_re_glob.pd_ok) else "0" if pd_re_glob else "",
                    "motivo": "" if (pd_re_glob and pd_re_glob.pd_ok) else "covariancia_nao_pd" if pd_re_glob else res_re_glob.motivo or "ajuste_falhou",
                })

                # Predição para cada posto de cobertura
                for target_cob in postos_cobertura_2024:
                    t_idx = id_dist_idx[target_cob["id_posto"]]
                    g_ofc = geh(target_cob["vmda_oficial"], target_cob["vmda_medido"])
                    fg_ofc = faixa_geh(g_ofc) or ""

                    # euclid_c2
                    if mod_c2_glob is not None:
                        y_c2, var_c2, mu_c2, vk_c2, vkm_c2 = krigar_lognormal(
                            xy_glob, y_glob, [target_cob["x"], target_cob["y"]], mod_c2_glob
                        )
                        y_c2_f = float(y_c2)
                        var_c2_f = float(var_c2)
                        mu_c2_f = float(mu_c2)
                        vk_c2_f = float(vk_c2)
                        vkm_c2_f = float(vkm_c2)
                        sigma_c2 = math.sqrt(var_c2_f) if var_c2_f > 0.0 else 0.0
                        z_c2_f = (math.log(target_cob["vmda_medido"]) - y_c2_f) / sigma_c2 if sigma_c2 > 0.0 else None
                        gk_c2_f = geh(vk_c2_f, target_cob["vmda_medido"])
                        fg_c2 = faixa_geh(gk_c2_f) or ""
                        motivo_c2_pt = ""
                    else:
                        y_c2_f = var_c2_f = mu_c2_f = vk_c2_f = vkm_c2_f = z_c2_f = gk_c2_f = None
                        fg_c2 = ""
                        motivo_c2_pt = res_c2_glob.motivo or "ajuste_falhou"

                    # euclid_exp
                    if mod_ee_glob is not None and pd_ee_glob is not None and pd_ee_glob.pd_ok:
                        d_alvo_ee = matriz_euclid[tr_glob_idx, t_idx]
                        y_ee, var_ee, mu_ee, vk_ee, vkm_ee = krigar_lognormal_d(
                            D_eu_glob, y_glob, d_alvo_ee, mod_ee_glob
                        )
                        y_ee_f = float(y_ee)
                        var_ee_f = float(var_ee)
                        mu_ee_f = float(mu_ee)
                        vk_ee_f = float(vk_ee)
                        vkm_ee_f = float(vkm_ee)
                        sigma_ee = math.sqrt(var_ee_f) if var_ee_f > 0.0 else 0.0
                        z_ee_f = (math.log(target_cob["vmda_medido"]) - y_ee_f) / sigma_ee if sigma_ee > 0.0 else None
                        gk_ee_f = geh(vk_ee_f, target_cob["vmda_medido"])
                        fg_ee = faixa_geh(gk_ee_f) or ""
                        motivo_ee_pt = ""
                    else:
                        y_ee_f = var_ee_f = mu_ee_f = vk_ee_f = vkm_ee_f = z_ee_f = gk_ee_f = None
                        fg_ee = ""
                        motivo_ee_pt = "" if (pd_ee_glob and pd_ee_glob.pd_ok) else "covariancia_nao_pd" if pd_ee_glob else res_ee_glob.motivo or "ajuste_falhou"

                    # rede_exp
                    if mod_re_glob is not None and pd_re_glob is not None and pd_re_glob.pd_ok:
                        d_alvo_re = matriz_rede[tr_glob_idx, t_idx]
                        y_re, var_re, mu_re, vk_re, vkm_re = krigar_lognormal_d(
                            D_re_glob, y_glob, d_alvo_re, mod_re_glob
                        )
                        y_re_f = float(y_re)
                        var_re_f = float(var_re)
                        mu_re_f = float(mu_re)
                        vk_re_f = float(vk_re)
                        vkm_re_f = float(vkm_re)
                        sigma_re = math.sqrt(var_re_f) if var_re_f > 0.0 else 0.0
                        z_re_f = (math.log(target_cob["vmda_medido"]) - y_re_f) / sigma_re if sigma_re > 0.0 else None
                        gk_re_f = geh(vk_re_f, target_cob["vmda_medido"])
                        fg_re = faixa_geh(gk_re_f) or ""
                        motivo_re_pt = ""
                    else:
                        y_re_f = var_re_f = mu_re_f = vk_re_f = vkm_re_f = z_re_f = gk_re_f = None
                        fg_re = ""
                        motivo_re_pt = "" if (pd_re_glob and pd_re_glob.pd_ok) else "covariancia_nao_pd" if pd_re_glob else res_re_glob.motivo or "ajuste_falhou"

                    delta_c2 = f"{gk_re_f - gk_c2_f:.4f}" if (gk_re_f is not None and gk_c2_f is not None) else ""
                    delta_ee = f"{gk_re_f - gk_ee_f:.4f}" if (gk_re_f is not None and gk_ee_f is not None) else ""
                    delta_ofc = f"{gk_re_f - g_ofc:.4f}" if (gk_re_f is not None and g_ofc is not None) else ""

                    linhas_benchmark.append({
                        "ano_base": ano_b,
                        "esquema": "cobertura_ciclo",
                        "recorte": rec_nome,
                        "dobra": "global",
                        "tipo": "cobertura",
                        "id_posto": target_cob["id_posto"],
                        "id_pnct": target_cob["id_pnct"],
                        "br": target_cob["br"],
                        "uf": target_cob["uf"],
                        "bloco_oficial": target_cob["bloco_oficial"],
                        "classifica_link": target_cob["classifica_link"],
                        "snv_distante": target_cob["snv_distante"],
                        "n_candidatos_snv": target_cob["n_candidatos_snv"],
                        "nao_simulavel": target_cob["nao_simulavel"],
                        "superposto": target_cob["superposto"],
                        "vmda_medido": f"{target_cob['vmda_medido']:.2f}",
                        "vmda_oficial": f"{target_cob['vmda_oficial']:.2f}" if target_cob["vmda_oficial"] is not None else "",
                        # rede_exp
                        "y_rede_exp": f"{y_re_f:.4f}" if y_re_f is not None else "",
                        "var_rede_exp": f"{var_re_f:.4f}" if var_re_f is not None else "",
                        "mu_rede_exp": f"{mu_re_f:.4f}" if mu_re_f is not None else "",
                        "vmda_rede_exp": f"{vk_re_f:.4f}" if vk_re_f is not None else "",
                        "vmda_rede_exp_mediana": f"{vkm_re_f:.4f}" if vkm_re_f is not None else "",
                        "z_rede_exp": f"{z_re_f:.4f}" if z_re_f is not None else "",
                        "geh_rede_exp": f"{gk_re_f:.4f}" if gk_re_f is not None else "",
                        "faixa_rede_exp": fg_re,
                        "motivo_rede_exp": motivo_re_pt,
                        # euclid_c2
                        "y_euclid_c2": f"{y_c2_f:.4f}" if y_c2_f is not None else "",
                        "var_euclid_c2": f"{var_c2_f:.4f}" if var_c2_f is not None else "",
                        "mu_euclid_c2": f"{mu_c2_f:.4f}" if mu_c2_f is not None else "",
                        "vmda_euclid_c2": f"{vk_c2_f:.4f}" if vk_c2_f is not None else "",
                        "vmda_euclid_c2_mediana": f"{vkm_c2_f:.4f}" if vkm_c2_f is not None else "",
                        "z_euclid_c2": f"{z_c2_f:.4f}" if z_c2_f is not None else "",
                        "geh_euclid_c2": f"{gk_c2_f:.4f}" if gk_c2_f is not None else "",
                        "faixa_euclid_c2": fg_c2,
                        "motivo_euclid_c2": motivo_c2_pt,
                        # euclid_exp
                        "y_euclid_exp": f"{y_ee_f:.4f}" if y_ee_f is not None else "",
                        "var_euclid_exp": f"{var_ee_f:.4f}" if var_ee_f is not None else "",
                        "mu_euclid_exp": f"{mu_ee_f:.4f}" if mu_ee_f is not None else "",
                        "vmda_euclid_exp": f"{vk_ee_f:.4f}" if vk_ee_f is not None else "",
                        "vmda_euclid_exp_mediana": f"{vkm_ee_f:.4f}" if vkm_ee_f is not None else "",
                        "z_euclid_exp": f"{z_ee_f:.4f}" if z_ee_f is not None else "",
                        "geh_euclid_exp": f"{gk_ee_f:.4f}" if gk_ee_f is not None else "",
                        "faixa_euclid_exp": fg_ee,
                        "motivo_euclid_exp": motivo_ee_pt,
                        # oficial e deltas
                        "geh_oficial": f"{g_ofc:.4f}" if g_ofc is not None else "",
                        "faixa_oficial": fg_ofc,
                        "delta_geh_rede_vs_euclid_c2": delta_c2,
                        "delta_geh_rede_vs_euclid_exp": delta_ee,
                        "delta_geh_rede_vs_oficial": delta_ofc,
                    })

    return linhas_benchmark, linhas_variogramas


def executar_pipeline(
    resultados_dir: pathlib.Path | None = None,
    raw_geo_dir: pathlib.Path = DEFAULT_RAW_GEO_DIR,
    raw_vmda_dir: pathlib.Path = DEFAULT_RAW_PNCT_VMDA_DIR,
    raw_contagens_dir: pathlib.Path = DEFAULT_RAW_CONTAGENS_DIR,
    semente: int = SEMENTE,
    r_boot: int = R_BOOT,
) -> dict[str, Any]:
    """Executa o pipeline completo do benchmark justo de kriging."""
    if resultados_dir is None:
        resultados_dir = pnct_resultados_dir()
    import numpy as np
    import openpyxl
    import pyogrio
    import pyproj
    import zipfile
    from bin.kriging_benchmark_limpo_2025 import (
        ajustar_dobra,
        dobras,
        geh,
        faixa_geh,
        gravar_prov_json,
        krigar_lognormal,
        obter_git_commit,
        obter_versoes,
    )
    from bin.network_kriging_benchmark_2025 import (
        ajustar_dobra_d,
        checar_pd,
        krigar_lognormal_d,
    )
    from bin.network_kriging_preteste import (
        componentes,
        deduplicar,
        montar_grafo,
        projetar_pontos,
        GRADE_NODING_M,
        TOL_SUPERPOSICAO_M,
        FRAC_SUPERPOSICAO,
    )

    resultados_dir.mkdir(parents=True, exist_ok=True)

    # 1. Conferência dos manifests e arquivos brutos
    geo_manifest_path = raw_geo_dir / "manifest.json"
    pnct_manifest_path = ROOT / "bases" / "pnct-vmda" / "manifest.json"
    snv_geojson_path = malha_geojson()
    vgeo_2024_zip = raw_vmda_dir / "vmda_modelagem_2024.zip"
    vgeo_2025_zip = raw_vmda_dir / "vmda_modelagem_2025.zip"
    xlsx_2024_path = raw_vmda_dir / "VMDa_2024.xlsx"
    xlsx_2025_path = raw_vmda_dir / "VMDa_2025.xlsx"
    contagens_manifest_path = raw_contagens_dir / "manifest.json"

    conferir_manifestos(
        geo_manifest_path,
        pnct_manifest_path,
        snv_geojson_path,
        vgeo_2024_zip,
        vgeo_2025_zip,
        xlsx_2024_path,
        xlsx_2025_path,
        contagens_manifest_path,
    )

    with open(contagens_manifest_path, encoding="utf-8") as f:
        manifest_contagens = json.load(f)

    # 2. Leitura dos CSVs auxiliares da base
    caminho_c1 = DEFAULT_RESULTADOS_DIR / "resultados_kriging_benchmark_2025.csv"
    with open(caminho_c1, encoding="utf-8") as f:
        c1_map = {r["id_pnct"]: r for r in csv.DictReader(f)}

    caminho_casamento = DEFAULT_RESULTADOS_DIR / "pnct_postos_casamento.csv"
    with open(caminho_casamento, encoding="utf-8") as f:
        linhas_casamento = list(csv.DictReader(f))

    caminho_comparacao = DEFAULT_RESULTADOS_DIR / "pnct_postos_vmda_comparacao.csv"
    with open(caminho_comparacao, encoding="utf-8") as f:
        linhas_comparacao = list(csv.DictReader(f))

    # 3. Leitura e checagem das camadas VGeo (via pyogrio /vsizip/)
    uri_vgeo_2024 = f"/vsizip/{vgeo_2024_zip.resolve()}/(Camada VGeo) VMDa - Modelagem 2024/(Camada VGeo) VMDa - Modelagem 2024.shp"
    uri_vgeo_2025 = f"/vsizip/{vgeo_2025_zip.resolve()}/VMDa - Modelagem 2025/VMDa - Modelagem 2025.shp"

    gdf_vgeo_2024 = pyogrio.read_dataframe(uri_vgeo_2024, read_geometry=False)
    gdf_vgeo_2025 = pyogrio.read_dataframe(uri_vgeo_2025, read_geometry=False)

    vgeo_map_2024: dict[str, dict[str, Any]] = {}
    for _, row in gdf_vgeo_2024.iterrows():
        id_str = str(row.get("id_pnct") or row.get("ID") or "").strip()
        if id_str:
            vgeo_map_2024[id_str] = {
                "classifica": str(row.get("classifica") or "").strip(),
                "vmda_total": float(row.get("vmda_total")) if row.get("vmda_total") is not None else None,
            }

    vgeo_map_2025: dict[str, dict[str, Any]] = {}
    for _, row in gdf_vgeo_2025.iterrows():
        id_str = str(row.get("id_pnct") or row.get("ID") or "").strip()
        if id_str:
            vgeo_map_2025[id_str] = {
                "classifica": str(row.get("classifica") or "").strip(),
                "vmda_total": float(row.get("vmda_total")) if row.get("vmda_total") is not None else None,
            }

    # Guardas da VGeo contra casamento e comparação
    for r in linhas_casamento:
        ano_c = r.get("ano_camada", "")
        id_p = r.get("id_pnct", "")
        cl_cas = r.get("classifica_link", "").strip()
        vgeo_m = vgeo_map_2024 if ano_c == "2024" else vgeo_map_2025
        if id_p in vgeo_m and cl_cas:
            cl_vg = vgeo_m[id_p]["classifica"]
            if cl_vg and cl_vg != cl_cas:
                raise ValueError(
                    f"Guarda VGeo violada em {id_p} ({ano_c}): casamento={cl_cas}, VGeo={cl_vg}"
                )

    for r in linhas_comparacao:
        ano_c = r.get("ano", "")
        id_p = r.get("id_pnct", "")
        vp_raw = r.get("vmda_publicado", "")
        if vp_raw and str(vp_raw).strip() != "":
            vp = float(vp_raw)
            vgeo_m = vgeo_map_2024 if ano_c == "2024" else vgeo_map_2025
            if id_p in vgeo_m and vgeo_m[id_p]["vmda_total"] is not None:
                vg_tot = vgeo_m[id_p]["vmda_total"]
                if abs(vg_tot - vp) > 0.05:
                    raise ValueError(
                        f"Guarda VGeo violada em {id_p} ({ano_c}): comparacao={vp}, VGeo={vg_tot}"
                    )

    # 4. Leitura do GEH das planilhas oficiais
    wb24 = openpyxl.load_workbook(xlsx_2024_path, read_only=True)
    ws24 = wb24["SNV202401A"]
    h24 = list(next(ws24.iter_rows(values_only=True)))
    id_col_24 = h24.index("ID")
    geh_col_24 = h24.index("GEH")
    geh_pub_2024: dict[str, str] = {}
    for row in ws24.iter_rows(values_only=True):
        if row[id_col_24] is not None and row[geh_col_24] is not None:
            geh_pub_2024[str(row[id_col_24]).strip()] = str(row[geh_col_24]).strip()
    wb24.close()

    wb25 = openpyxl.load_workbook(xlsx_2025_path, read_only=True)
    ws25 = wb25["VMDa2025_SNV202401A"]
    h25 = list(next(ws25.iter_rows(values_only=True)))
    id_col_25 = h25.index("ID")
    geh_col_25 = h25.index("GEH")
    geh_pub_2025: dict[str, str] = {}
    for row in ws25.iter_rows(values_only=True):
        if row[id_col_25] is not None and row[geh_col_25] is not None:
            geh_pub_2025[str(row[id_col_25]).strip()] = str(row[geh_col_25]).strip()
    wb25.close()

    # 5. Construção do grafo viário com noding e projeção de postos
    gdf_snv = pyogrio.read_dataframe(snv_geojson_path).to_crs(epsg=5880)
    feicoes_todas = [row.to_dict() for _, row in gdf_snv.iterrows()]
    feicoes_filtradas = filtrar_malha(feicoes_todas)

    # Guarda 1 da Decisão 3: Nenhum PLA sem sup_est_co (exceto lacunas religadas nas linhagens novas)
    if pnct_linhagem() == "malha_existente":
        n_pla_invalido = sum(
            1 for f in feicoes_filtradas
            if str(f.get("ds_superfi") or "").strip().upper() == "PLA"
            and not tem_sup_est_co(f.get("sup_est_co"))
        )
        if n_pla_invalido > 0:
            raise ValueError(
                f"Guarda Decisão 3 violada: {n_pla_invalido} trechos PLA sem sup_est_co restaram na malha!"
            )
    elif pnct_linhagem() in ("malha_lacunas30", "malha_lacunas10"):
        caminho_rel = resultados_dir / "lacunas_pla_religadas.csv"
        if caminho_rel.exists():
            with open(caminho_rel, encoding="utf-8") as _rf:
                codigos_religados = {r["vl_codigo"] for r in csv.DictReader(_rf)}
        else:
            res_lac = lacunas_pla(feicoes_todas, max_km=lacuna_pla_max_km())
            codigos_religados = {r["vl_codigo"] for r in res_lac.linhas_religadas}

        plas_nao_religados = [
            f.get("vl_codigo") for f in feicoes_filtradas
            if str(f.get("ds_superfi") or "").strip().upper() == "PLA"
            and not tem_sup_est_co(f.get("sup_est_co"))
            and f.get("vl_codigo") not in codigos_religados
        ]
        if plas_nao_religados:
            raise ValueError(
                f"Guarda Decisão 3 violada: {len(plas_nao_religados)} trechos PLA sem sup_est_co "
                f"não pertencem a cadeias religadas: {plas_nao_religados[:10]}"
            )

    mantidas, _ = deduplicar(
        feicoes_filtradas,
        tol_superposicao=TOL_SUPERPOSICAO_M,
        frac_superposicao=FRAC_SUPERPOSICAO,
    )
    grafo_snv = montar_grafo(mantidas, tol_folga=50.0, grade_noding=GRADE_NODING_M)
    comps = componentes(grafo_snv)
    if not comps:
        raise ValueError("Nenhum componente encontrado no grafo SNV")
    id_comp_principal = comps[0].id

    # Coleta de todos os postos para projeção (contínuos e cobertura de ambos os anos)
    transformer = pyproj.Transformer.from_crs("EPSG:4326", CRS_TRABALHO, always_xy=True)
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

    proj_resultado = pnct_projetar(grafo_snv, list(postos_unicos_proj.values()))
    snap_map = {
        p.id_posto: (p.dist_snap_rede_m, p.componente, p.no_id, p.x_proj, p.y_proj)
        for p in proj_resultado.postos
    }

    # 6. Reconciliação dos contínuos com fichas e VMDm
    manifest_postos = manifest_contagens.get("postos", {})

    def _processar_continuos(ano_base: str) -> list[dict[str, Any]]:
        ano_camada = "2024" if ano_base == "2024" else "2025"
        cand_casamento = [
            r for r in linhas_casamento
            if r.get("ano_camada") == ano_camada and r.get("tipo") == "continua"
        ]

        lista_postos: list[dict[str, Any]] = []
        for r in cand_casamento:
            pid = r["id_posto"]
            id_pnct = r.get("id_pnct", "").strip()
            no_corredor = (id_pnct in c1_map)
            c1_info = c1_map.get(id_pnct, {})
            br_num = int(c1_info.get("br") or r.get("br") or 0)
            uf_sigla = str(c1_info.get("uf") or r.get("uf") or "")
            classif = str(r.get("classifica_link") or c1_info.get("classificacao") or "").strip()
            v_ofc = float(c1_info["vmda_oficial"]) if (no_corredor and c1_info.get("vmda_oficial")) else None

            # Ficha física
            json_path = raw_contagens_dir / "detalhes" / "continua" / f"{pid}.json"
            dias_ficha = 0
            vmda_ficha = None
            if json_path.exists():
                with open(json_path, encoding="utf-8") as jf:
                    f_data = json.load(jf)
                vmdas_f = [v for v in f_data.get("vmda", []) if v.get("ano") == (2024 if ano_base == "2024" else 2025)]
                if vmdas_f:
                    dias_ficha = int(vmdas_f[0].get("diasConsiderados", 0))
                    vmda_ficha = float(vmdas_f[0].get("total", 0.0))

            # _vmdm.csv nos zips
            zip_path = raw_contagens_dir / "zips" / "continua" / f"{pid}.zip"
            dias_civil = 0
            vmda_civil = None
            dias_jan = 0
            vmda_jan = None

            if zip_path.exists():
                with zipfile.ZipFile(zip_path) as z:
                    membros_info = manifest_postos.get(f"continua/{pid}", {}).get("membros", {})
                    meses_por_ano: dict[int, list[tuple[int, int, float]]] = {}
                    for ano_v in (2024, 2025):
                        v_names = [n for n in z.namelist() if n.endswith("_vmdm.csv") and str(ano_v) in n]
                        if not v_names:
                            continue
                        vname = v_names[0]
                        vbytes = z.read(vname)
                        if vname in membros_info:
                            sha_m = hashlib.sha256(vbytes).hexdigest()
                            if sha_m != membros_info[vname]:
                                raise ValueError(f"SHA divergente no membro {vname}: {sha_m}")
                        meses_por_ano[ano_v] = ler_vmdm(vbytes.decode("utf-8-sig", errors="replace"))

                    # Ano civil da camada: 2024 para o ano-base 2024, 2025 para 2025_nt
                    ano_civil = 2024 if ano_base == "2024" else 2025
                    vmda_civil, dias_civil = medido_janela(
                        {ano_civil: meses_por_ano.get(ano_civil, [])},
                        (ano_civil, 1),
                        (ano_civil, 12),
                    )

                    # Janela móvel jul/2024 a jun/2025
                    vmda_jan, dias_jan = medido_janela(
                        meses_por_ano,
                        JANELA_2025[0],
                        JANELA_2025[1],
                    )

            # Guarda da ficha (Decisão 3): o ano civil da camada reproduz a ficha
            if vmda_ficha is not None and dias_ficha > 0:
                conferir_ficha(vmda_civil, dias_civil, vmda_ficha, dias_ficha, tol=TOL_FICHA)

            # Snap na rede
            snap_d, snap_comp, no_id, xp, yp = snap_map.get(pid, (9999.0, "", -1, 0.0, 0.0))
            proj_ok = (snap_d <= TOL_PROJ_M and snap_comp == id_comp_principal)

            # Medido oficial de benchmark
            if ano_base == "2024":
                v_med = vmda_ficha if vmda_ficha is not None else vmda_civil
            else:
                v_med = vmda_jan

            p_item = {
                "id_posto": pid,
                "id_pnct": id_pnct,
                "br": br_num,
                "uf": uf_sigla,
                "tipo": "continua",
                "ano_base": ano_base,
                "classifica": classif,
                "classifica_link": classif,
                "bloco_oficial": bloco_oficial(classif),
                "casado": bool(id_pnct),
                "corredor": no_corredor,
                "no_corredor": no_corredor,
                "vmda_oficial": v_ofc,
                "vmda_medido": v_med,
                "dias_ficha": dias_ficha,
                "vmda_ficha": vmda_ficha,
                "dias_vmdm_civil": dias_civil,
                "vmda_vmdm_civil": vmda_civil,
                "dias_janela": dias_jan,
                "vmda_janela": vmda_jan,
                "dist_snap_rede_m": snap_d,
                "componente": snap_comp,
                "no_id": no_id,
                "x_proj": xp,
                "y_proj": yp,
                "x": postos_unicos_proj[pid]["x"],
                "y": postos_unicos_proj[pid]["y"],
                "projetado_rede": proj_ok,
                "snv_distante": int(r.get("snv_distante") or 0),
                "n_candidatos_snv": int(r.get("n_candidatos_snv") or 1),
                "nao_simulavel": 1 if bloco_oficial(classif) == "excluir" else 0,
                "superposto": 0,
            }
            lista_postos.append(p_item)
        return lista_postos

    postos_2024 = _processar_continuos("2024")
    postos_2025 = _processar_continuos("2025_nt")

    # 7. Postos de Cobertura (Ano-base 2024)
    postos_cobertura_2024: list[dict[str, Any]] = []
    for r in linhas_comparacao:
        if r.get("ano") == "2024" and r.get("tipo") == "cobertura":
            id_pnct = r.get("id_pnct", "").strip()
            if id_pnct in c1_map:
                pid = r["id_posto"]
                c1_info = c1_map[id_pnct]
                v_med_raw = r.get("valor_medido", "")
                v_med = float(v_med_raw) if v_med_raw else 0.0
                v_ofc = float(c1_info["vmda_oficial"]) if c1_info.get("vmda_oficial") else 0.0
                classif = r.get("classifica_link", "").strip()
                snap_d, snap_comp, no_id, xp, yp = snap_map.get(pid, (9999.0, "", -1, 0.0, 0.0))
                proj_ok = (snap_d <= TOL_PROJ_M and snap_comp == id_comp_principal)

                postos_cobertura_2024.append({
                    "id_posto": pid,
                    "id_pnct": id_pnct,
                    "br": int(c1_info.get("br") or 0),
                    "uf": str(c1_info.get("uf") or ""),
                    "tipo": "cobertura",
                    "ano_base": "2024",
                    "classifica": classif,
                    "classifica_link": classif,
                    "bloco_oficial": bloco_oficial(classif),
                    "vmda_oficial": v_ofc,
                    "vmda_medido": v_med,
                    "dist_snap_rede_m": snap_d,
                    "componente": snap_comp,
                    "no_id": no_id,
                    "x_proj": xp,
                    "y_proj": yp,
                    "x": postos_unicos_proj[pid]["x"],
                    "y": postos_unicos_proj[pid]["y"],
                    "projetado_rede": proj_ok,
                    "snv_distante": 0,
                    "n_candidatos_snv": 1,
                    "nao_simulavel": 1 if bloco_oficial(classif) == "excluir" else 0,
                    "superposto": 0,
                })

    postos_cobertura_2024.sort(key=lambda p: str(p["id_posto"]))

    # 8. Aplicação do Funil
    linhas_funil_2024, recortes_2024 = aplicar_funil(postos_2024, ano_base="2024")
    linhas_funil_2025, recortes_2025 = aplicar_funil(postos_2025, ano_base="2025_nt")
    todas_linhas_funil = linhas_funil_2024 + linhas_funil_2025

    # Guardas da Decisão 6 para a nova linhagem (param o pipeline se violadas)
    caminho_legacy_bench = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_justo.csv"
    caminho_geo_real_bench = ROOT / "bases" / "pnct-vmda" / "resultados" / "geometria_real" / "kriging_benchmark_justo.csv"
    if eh_malha_nacional(pnct_linhagem()) and caminho_geo_real_bench.exists():
        with open(caminho_geo_real_bench, encoding="utf-8") as _grf:
            _linhas_gr = list(csv.DictReader(_grf))
        _gr_2024 = {
            r["id_posto"]
            for r in _linhas_gr
            if r.get("ano_base") == "2024"
            and r.get("recorte") == "principal_ge240"
            and r.get("esquema") == "loocv"
        }
        _gr_2025 = {
            r["id_posto"]
            for r in _linhas_gr
            if r.get("ano_base") == "2025_nt"
            and r.get("recorte") == "principal_ge240"
            and r.get("esquema") == "loocv"
        }
        _novos_2024 = {p["id_posto"] for p in recortes_2024.get("principal_ge240", [])}
        _novos_2025 = {p["id_posto"] for p in recortes_2025.get("principal_ge240", [])}

        _faltam_2024 = _gr_2024 - _novos_2024
        _faltam_2025 = _gr_2025 - _novos_2025
        _todos_faltam = _faltam_2024 | _faltam_2025

        caminho_afetados = resultados_dir / "postos_afetados.csv"
        if _todos_faltam:
            linhas_afetados = []
            for pid in sorted(_todos_faltam):
                snap_d, snap_comp, _, _, _ = snap_map.get(pid, (9999.0, "", -1, 0.0, 0.0))
                motivos = []
                if snap_d > TOL_PROJ_M:
                    motivos.append(f"snap_distante ({snap_d:.1f} m > 50 m)")
                if snap_comp != id_comp_principal:
                    motivos.append(f"fora_componente_principal ({snap_comp})")
                anos_af = []
                if pid in _faltam_2024:
                    anos_af.append("2024")
                if pid in _faltam_2025:
                    anos_af.append("2025_nt")
                rc = next((r for r in linhas_casamento if r.get("id_posto") == pid), {})
                linhas_afetados.append({
                    "id": pid,
                    "br": rc.get("br", ""),
                    "uf": rc.get("uf", ""),
                    "km": rc.get("km_posto") or rc.get("km") or "",
                    "motivo": f"{'; '.join(motivos)} [anos: {', '.join(anos_af)}]",
                    "distancia_eixo_m": f"{snap_d:.2f}",
                    "trecho_mais_proximo": "",
                    "ds_superfi": "",
                })
            with open(caminho_afetados, "w", newline="", encoding="utf-8") as _af:
                writer = csv.DictWriter(_af, fieldnames=["id", "br", "uf", "km", "motivo", "distancia_eixo_m", "trecho_mais_proximo", "ds_superfi"])
                writer.writeheader()
                for r in linhas_afetados:
                    writer.writerow(r)
            raise ValueError(
                f"Guarda Decisão 3 violada: {len(_todos_faltam)} postos de geometria_real ausentes no novo recorte "
                f"(gravado em {caminho_afetados}): {sorted(_todos_faltam)}"
            )
        else:
            if caminho_afetados.exists():
                caminho_afetados.unlink()
    elif pnct_linhagem() == "geometria_real" and caminho_legacy_bench.exists():
        with open(caminho_legacy_bench, encoding="utf-8") as _lf:
            _linhas_leg = list(csv.DictReader(_lf))
        _leg_2024 = {
            r["id_posto"]
            for r in _linhas_leg
            if r.get("ano_base") == "2024"
            and r.get("recorte") == "principal_ge240"
            and r.get("esquema") == "loocv"
        }
        _leg_2025 = {
            r["id_posto"]
            for r in _linhas_leg
            if r.get("ano_base") == "2025_nt"
            and r.get("recorte") == "principal_ge240"
            and r.get("esquema") == "loocv"
        }
        _novos_2024 = {p["id_posto"] for p in recortes_2024.get("principal_ge240", [])}
        _novos_2025 = {p["id_posto"] for p in recortes_2025.get("principal_ge240", [])}

        _faltam_2024 = _leg_2024 - _novos_2024
        if _faltam_2024:
            raise ValueError(
                f"Guarda Decisão 6 violada: {len(_faltam_2024)} postos legados de 2024 ausentes no novo recorte: {sorted(_faltam_2024)}"
            )
        _faltam_2025 = _leg_2025 - _novos_2025
        if _faltam_2025:
            raise ValueError(
                f"Guarda Decisão 6 violada: {len(_faltam_2025)} postos legados de 2025_nt ausentes no novo recorte: {sorted(_faltam_2025)}"
            )

    # 9. Geração de _medido.csv
    linhas_medido: list[dict[str, Any]] = []
    for grupo_p, ano_b, geh_pub_m in [
        (postos_2024, "2024", geh_pub_2024),
        (postos_2025, "2025_nt", geh_pub_2025),
    ]:
        for p in grupo_p:
            g_calc = geh(p["vmda_oficial"], p["vmda_medido"])
            f_calc = faixa_geh(g_calc) or ""
            f_pub = geh_pub_m.get(p["id_pnct"], "")
            concorda = ""
            if p["classifica"] == "Referencial" and f_pub and f_calc:
                concorda = "1" if f_calc == f_pub else "0"

            linhas_medido.append({
                "id_posto": p["id_posto"],
                "id_pnct": p["id_pnct"],
                "br": p["br"],
                "tipo": p["tipo"],
                "ano_base": ano_b,
                "classifica": p["classifica"],
                "dias_ficha": p["dias_ficha"] if p["dias_ficha"] else "",
                "vmda_ficha": f"{p['vmda_ficha']:.2f}" if p["vmda_ficha"] is not None else "",
                "dias_vmdm_civil": p["dias_vmdm_civil"] if p["dias_vmdm_civil"] else "",
                "vmda_vmdm_civil": f"{p['vmda_vmdm_civil']:.2f}" if p["vmda_vmdm_civil"] is not None else "",
                "dias_janela": p["dias_janela"] if p["dias_janela"] else "",
                "vmda_janela": f"{p['vmda_janela']:.2f}" if p["vmda_janela"] is not None else "",
                "vmda_oficial": f"{p['vmda_oficial']:.2f}" if p["vmda_oficial"] is not None else "",
                "geh_calc": f"{g_calc:.4f}" if g_calc is not None else "",
                "faixa_calc": f_calc,
                "faixa_publicada": f_pub,
                "concorda_faixa": concorda,
            })

    # 10. Seleção de postos únicos participantes dos recortes e cálculo de distâncias
    postos_benchmark_map: dict[str, PontoBenchmark] = {}
    for r_dict in (recortes_2024, recortes_2025):
        for lista_r in r_dict.values():
            for p in lista_r:
                pid = p["id_posto"]
                if pid not in postos_benchmark_map:
                    postos_benchmark_map[pid] = PontoBenchmark(p)

    for p in postos_cobertura_2024:
        pid = p["id_posto"]
        if pid not in postos_benchmark_map:
            postos_benchmark_map[pid] = PontoBenchmark(p)

    lista_postos_dist = sorted(postos_benchmark_map.values(), key=lambda p: str(p.id_posto))
    pares_dist = pnct_distancias(proj_resultado.grafo, lista_postos_dist)

    # Construção e checagem das matrizes globais de distâncias (Guardas duras)
    n_pts_dist = len(lista_postos_dist)
    id_dist_idx = {p.id_posto: i for i, p in enumerate(lista_postos_dist)}

    matriz_rede = np.zeros((n_pts_dist, n_pts_dist), dtype=float)
    matriz_euclid = np.zeros((n_pts_dist, n_pts_dist), dtype=float)

    linhas_distancias: list[dict[str, Any]] = []
    for par in pares_dist:
        i = id_dist_idx[par["id_posto_a"]]
        j = id_dist_idx[par["id_posto_b"]]
        d_re = float(par["d_rede_m"])
        d_eu = float(par["d_euclid_m"])

        matriz_rede[i, j] = d_re
        matriz_rede[j, i] = d_re
        matriz_euclid[i, j] = d_eu
        matriz_euclid[j, i] = d_eu

        linhas_distancias.append({
            "id_posto_a": par["id_posto_a"],
            "id_posto_b": par["id_posto_b"],
            "br_a": par["br_a"],
            "br_b": par["br_b"],
            "mesma_br": par["mesma_br"],
            "componente": par["componente_a"],
            "conectado": par["conectado"],
            "d_euclid_m": f"{d_eu:.2f}",
            "d_rede_m": f"{d_re:.2f}",
            "razao": f"{par['razao']:.6f}" if par["razao"] is not None else "",
        })

    # Guardas duras das matrizes
    if not np.allclose(matriz_rede, matriz_rede.T):
        raise ValueError("Guarda dura violada: Matriz de distâncias em rede não é simétrica")
    if not np.allclose(np.diag(matriz_rede), 0.0):
        raise ValueError("Guarda dura violada: Diagonal da matriz de rede não é nula")
    if not np.allclose(matriz_euclid, matriz_euclid.T):
        raise ValueError("Guarda dura violada: Matriz de distâncias euclidiana não é simétrica")
    if not np.allclose(np.diag(matriz_euclid), 0.0):
        raise ValueError("Guarda dura violada: Diagonal da matriz euclidiana não é nula")
    if not np.all(np.isfinite(matriz_rede)):
        raise ValueError("Guarda dura violada: Pares desconectados detectados na matriz de rede")
    diff_rede_euclid = matriz_rede - matriz_euclid
    if np.any(diff_rede_euclid < -1.0):
        min_viol = float(np.min(diff_rede_euclid))
        raise ValueError(
            f"Guarda Decisão 6 violada: d_rede_m menor que d_euclid_m em mais de 1 m: {min_viol:.3f} m"
        )

    # Guarda Decisão 3: nenhuma distância de malha_lacunas30 ou malha_lacunas10 maior que a de malha_existente (+ 1 m)
    if pnct_linhagem() in ("malha_lacunas30", "malha_lacunas10"):
        caminho_dist_ex = ROOT / "bases" / "pnct-vmda" / "resultados" / "malha_existente" / "kriging_benchmark_justo_distancias.csv"
        if caminho_dist_ex.exists():
            with open(caminho_dist_ex, encoding="utf-8") as _fex:
                map_dist_ex = {
                    (r["id_posto_a"], r["id_posto_b"]): float(r["d_rede_m"])
                    for r in csv.DictReader(_fex)
                }
            violacoes_dist = []
            for par in linhas_distancias:
                chave_p = (par["id_posto_a"], par["id_posto_b"])
                if chave_p in map_dist_ex:
                    d_ex = map_dist_ex[chave_p]
                    d_nova = float(par["d_rede_m"])
                    if d_nova > d_ex + 1.0:
                        violacoes_dist.append((chave_p, d_nova, d_ex))
            if violacoes_dist:
                primeiras = violacoes_dist[:5]
                raise ValueError(
                    f"Guarda Decisão 3 violada: {len(violacoes_dist)} distâncias em {pnct_linhagem()} "
                    f"maiores que em malha_existente (+ 1 m). Exemplos: {primeiras}"
                )

    # Guarda Decisão 3:
    # Para cada período, recalcular as distâncias do recorte principal_ge240 projetando
    # só os postos dele e comparar com as da matriz global; diferença > 0.01 m para o script.
    if pnct_linhagem() == "geometria_real" or eh_malha_nacional(pnct_linhagem()):
        for ano_guarda, recs_guarda in [("2024", recortes_2024), ("2025_nt", recortes_2025)]:
            pts_principal = recs_guarda.get("principal_ge240", [])
            if not pts_principal:
                continue
            res_isolado = pnct_projetar(grafo_snv, pts_principal)
            pares_isolados = pnct_distancias(res_isolado)
            max_diff = 0.0
            for par_iso in pares_isolados:
                pid_a = par_iso["id_posto_a"]
                pid_b = par_iso["id_posto_b"]
                d_iso = float(par_iso["d_rede_m"])
                idx_a = id_dist_idx[pid_a]
                idx_b = id_dist_idx[pid_b]
                d_glob = matriz_rede[idx_a, idx_b]
                diff_d = abs(d_iso - d_glob)
                if diff_d > max_diff:
                    max_diff = diff_d
                if diff_d > 0.01:
                    raise ValueError(
                        f"Guarda Decisão 3 violada ({ano_guarda}): diferença de {diff_d:.4f} m > 0.01 m "
                        f"no par ({pid_a}, {pid_b}) entre projeção isolada ({d_iso:.2f} m) "
                        f"e matriz global ({d_glob:.2f} m)"
                    )
            print(
                f"[Guarda Decisão 3] {ano_guarda}: {len(pts_principal)} postos, "
                f"{len(pares_isolados)} pares validados contra matriz global (max |Δ| = {max_diff:.6f} m <= 0.01 m)"
            )

    # 11. Modelagem geoestatística (Kriging Euclidiano e em Rede)
    ctx_unico = (id_dist_idx, matriz_rede, matriz_euclid)
    linhas_benchmark, linhas_variogramas = _modelar_dobras(
        [("2024", recortes_2024), ("2025_nt", recortes_2025)],
        {"2024": ctx_unico, "2025_nt": ctx_unico},
        postos_cobertura_2024,
        lambda pts_rec, esq, _ano: dobras(pts_rec, esq),
        ("principal_ge240", "estrito_ge300", "todos_ge7"),
    )

    # 11.5 Métricas agregadas e leitura mecânica (passo 4)
    concorda_por_posto = {(r["ano_base"], r["id_posto"]): r["concorda_faixa"] for r in linhas_medido}
    linhas_metricas = calcular_metricas(linhas_benchmark, concorda_por_posto, r_boot=r_boot, semente=semente)

    # 12. Ordenação das saídas
    ano_ord = {"2024": 0, "2025_nt": 1}
    esq_ord = {"loocv": 0, "bloco_corredor": 1, "cobertura_ciclo": 2}
    rec_ord = {"principal_ge240": 0, "estrito_ge300": 1, "todos_ge7": 2}
    mod_ord = {"rede_exp": 0, "euclid_c2": 1, "euclid_exp": 2}

    linhas_benchmark.sort(
        key=lambda r: (
            ano_ord.get(r["ano_base"], 9),
            esq_ord.get(r["esquema"], 9),
            rec_ord.get(r["recorte"], 9),
            str(r["dobra"]),
            str(r["id_posto"]),
        )
    )

    linhas_variogramas.sort(
        key=lambda r: (
            ano_ord.get(r["ano_base"], 9),
            esq_ord.get(r["esquema"], 9),
            rec_ord.get(r["recorte"], 9),
            str(r["dobra"]),
            mod_ord.get(r["modelo"], 9),
        )
    )

    linhas_distancias.sort(
        key=lambda r: (str(r["id_posto_a"]), str(r["id_posto_b"]))
    )

    todas_linhas_funil.sort(
        key=lambda r: (ano_ord.get(r["ano_base"], 9), r["tipo"], int(r["ordem"]))
    )

    linhas_medido.sort(
        key=lambda r: (ano_ord.get(r["ano_base"], 9), r["tipo"], str(r["id_posto"]))
    )

    # 13. Gravação dos 6 CSVs versionados e respectivos .prov.json
    caminho_saida_bench = resultados_dir / "kriging_benchmark_justo.csv"
    caminho_saida_dist = resultados_dir / "kriging_benchmark_justo_distancias.csv"
    caminho_saida_var = resultados_dir / "kriging_benchmark_justo_variogramas.csv"
    caminho_saida_funil = resultados_dir / "kriging_benchmark_justo_funil.csv"
    caminho_saida_medido = resultados_dir / "kriging_benchmark_justo_medido.csv"
    caminho_saida_metricas = resultados_dir / "kriging_benchmark_justo_metricas.csv"

    def _gravar_csv(caminho: pathlib.Path, linhas: list[dict[str, Any]]) -> None:
        if not linhas:
            return
        with open(caminho, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(linhas[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(linhas)

    _gravar_csv(caminho_saida_bench, linhas_benchmark)
    _gravar_csv(caminho_saida_dist, linhas_distancias)
    _gravar_csv(caminho_saida_var, linhas_variogramas)
    _gravar_csv(caminho_saida_funil, todas_linhas_funil)
    _gravar_csv(caminho_saida_medido, linhas_medido)
    _gravar_csv(caminho_saida_metricas, linhas_metricas)

    # Proveniência (.prov.json)
    commit_atual = obter_git_commit(ROOT)
    versoes = obter_versoes()
    chave_snv = "dnit_snv_nacional" if eh_malha_nacional(pnct_linhagem()) else "snv_corredores"
    entradas_map = {
        chave_snv: snv_geojson_path,
        "c1": caminho_c1,
        "casamento": caminho_casamento,
        "comparacao": caminho_comparacao,
        "vgeo_2024": vgeo_2024_zip,
        "vgeo_2025": vgeo_2025_zip,
        "xlsx_2024": xlsx_2024_path,
        "xlsx_2025": xlsx_2025_path,
    }
    constantes_map = {
        "n_classes": N_CLASSES,
        "min_pares": MIN_PARES,
        "r_boot": r_boot,
        "semente": semente,
        "n_min": N_MIN,
        "tol_pd": TOL_PD,
        "tol_proj_m": TOL_PROJ_M,
        "dias_min_dnit": DIAS_MIN_DNIT,
        "dias_principal": DIAS_PRINCIPAL,
        "dias_estrito": DIAS_ESTRITO,
        "tol_ficha": TOL_FICHA,
        "crs_trabalho": CRS_TRABALHO,
    }

    script_name = "bin/kriging_benchmark_justo.py"
    sha_bench = gravar_prov_json(
        caminho_saida_bench,
        caminho_saida_bench.with_name(caminho_saida_bench.stem + ".prov.json"),
        entradas_map,
        len(linhas_benchmark),
        commit_atual,
        constantes_map,
        versoes,
        script=script_name,
    )
    sha_dist = gravar_prov_json(
        caminho_saida_dist,
        caminho_saida_dist.with_name(caminho_saida_dist.stem + ".prov.json"),
        entradas_map,
        len(linhas_distancias),
        commit_atual,
        constantes_map,
        versoes,
        script=script_name,
    )
    sha_var = gravar_prov_json(
        caminho_saida_var,
        caminho_saida_var.with_name(caminho_saida_var.stem + ".prov.json"),
        entradas_map,
        len(linhas_variogramas),
        commit_atual,
        constantes_map,
        versoes,
        script=script_name,
    )
    sha_funil = gravar_prov_json(
        caminho_saida_funil,
        caminho_saida_funil.with_name(caminho_saida_funil.stem + ".prov.json"),
        entradas_map,
        len(todas_linhas_funil),
        commit_atual,
        constantes_map,
        versoes,
        script=script_name,
    )
    sha_medido = gravar_prov_json(
        caminho_saida_medido,
        caminho_saida_medido.with_name(caminho_saida_medido.stem + ".prov.json"),
        entradas_map,
        len(linhas_medido),
        commit_atual,
        constantes_map,
        versoes,
        script=script_name,
    )
    sha_metricas = gravar_prov_json(
        caminho_saida_metricas,
        caminho_saida_metricas.with_name(caminho_saida_metricas.stem + ".prov.json"),
        entradas_map,
        len(linhas_metricas),
        commit_atual,
        constantes_map,
        versoes,
        script=script_name,
    )

    return {
        "linhas_benchmark": len(linhas_benchmark),
        "linhas_distancias": len(linhas_distancias),
        "linhas_variogramas": len(linhas_variogramas),
        "linhas_funil": len(todas_linhas_funil),
        "linhas_medido": len(linhas_medido),
        "linhas_metricas": len(linhas_metricas),
        "sha_benchmark": sha_bench,
        "sha_distancias": sha_dist,
        "sha_variogramas": sha_var,
        "sha_funil": sha_funil,
        "sha_medido": sha_medido,
        "sha_metricas": sha_metricas,
    }


# ---------------------------------------------------------------------------
# Linhagens cl_dnit* (Passo 3 do plano cl_dnit): treino = pontos de contagem da linhagem,
# alvos = postos contínuos principal_ge240 das 10 BRs da Decisão 0, rede = VGeo sem Conector
# ---------------------------------------------------------------------------

JANELAS_CL_DNIT: tuple[str, ...] = ("2024", "2025_nt")
LIMITE_RSS_KB: int = 4500 * 1024  # Decisão 9c: teto 4.500 MB; acima disso o passo falha e relata (sem flag que afrouxe)


def _pertence_ao_corredor_ponto(p: Any, br_norm: str) -> bool:
    """Verifica se o ponto pertence ao corredor br_norm (Decisão C: inclusive coincidentes)."""
    corredores_raw = p.get("corredores") if hasattr(p, "get") else getattr(p, "corredores", None)
    if corredores_raw:
        brs = [b.strip().zfill(3) for b in str(corredores_raw).split(";") if b.strip()]
        if br_norm in brs:
            return True
    p_br = str(p.get("br") if hasattr(p, "get") else getattr(p, "br", "")).strip().zfill(3)
    return p_br == br_norm


def dobras_cl_dnit(
    alvos: Sequence[Any],
    pool: Sequence[Any],
    esquema: str,
) -> list[Any]:
    """Dobras da linhagem cl_dnit* (Decisão 5 e Decisão C): treino = `pool` menos o que o esquema proíbe.

    - 'loocv': para cada alvo, fora do treino o próprio alvo (mesma `estacao`) e qualquer
      ponto no mesmo link (`id_pnct`);
    - 'bloco_corredor': uma dobra por BR dos alvos; fora do treino todos os pontos em link que
      pertence ao corredor do bloco (de qualquer fonte, inclusive coincidentes — Decisão C).
    Guardas duras: nenhum alvo da dobra, nem ponto pertencente ao corredor do bloco, sobra no treino.
    """
    from bin.kriging_benchmark_limpo_2025 import Dobra

    esq = esquema.lower().strip()
    resultado: list[Dobra] = []
    if esq == "loocv":
        for a in alvos:
            treino = [p for p in pool if p["estacao"] != a["estacao"] and p["id_pnct"] != a["id_pnct"]]
            resultado.append(Dobra(nome=str(a["id_posto"]), treino=treino, teste=[a]))
    elif esq == "bloco_corredor":
        for br in sorted({a["br"] for a in alvos}):
            teste = [a for a in alvos if a["br"] == br]
            br_norm = str(br).strip().zfill(3)
            treino = [p for p in pool if not _pertence_ao_corredor_ponto(p, br_norm)]
            resultado.append(Dobra(nome=str(br), treino=treino, teste=teste))
    else:
        raise ValueError(f"Esquema de dobras desconhecido: '{esquema}'. Use 'loocv' ou 'bloco_corredor'.")

    for d in resultado:
        estacoes_te = {a["estacao"] for a in d.teste}
        links_te = {a["id_pnct"] for a in d.teste}
        if any(p["estacao"] in estacoes_te for p in d.treino):
            raise ValueError(f"Guarda dura violada: alvo no treino da própria dobra {d.nome}")
        if esq == "loocv" and any(p["id_pnct"] in links_te for p in d.treino):
            raise ValueError(f"Guarda dura violada: ponto do link do alvo no treino da dobra {d.nome}")
        if esq == "bloco_corredor":
            br_dobra = str(d.teste[0]["br"]).strip().zfill(3)
            if any(_pertence_ao_corredor_ponto(p, br_dobra) for p in d.treino):
                raise ValueError(f"Guarda dura violada: ponto do corredor {br_dobra} no treino da dobra {d.nome}")
    return resultado


def _ler_geh_publicado(caminho: pathlib.Path, aba: str) -> dict[str, str]:
    import openpyxl

    wb = openpyxl.load_workbook(caminho, read_only=True)
    ws = wb[aba]
    cab = list(next(ws.iter_rows(values_only=True)))
    i_id, i_geh = cab.index("ID"), cab.index("GEH")
    saida = {
        str(row[i_id]).strip(): str(row[i_geh]).strip()
        for row in ws.iter_rows(values_only=True)
        if row[i_id] is not None and row[i_geh] is not None
    }
    wb.close()
    return saida


def executar_pipeline_cl_dnit(
    resultados_dir: pathlib.Path | None = None,
    raw_geo_dir: pathlib.Path = DEFAULT_RAW_GEO_DIR,
    raw_vmda_dir: pathlib.Path = DEFAULT_RAW_PNCT_VMDA_DIR,
    raw_contagens_dir: pathlib.Path = DEFAULT_RAW_CONTAGENS_DIR,
    semente: int = SEMENTE,
    r_boot: int = R_BOOT,
) -> dict[str, Any]:
    """Benchmark camada 0 das linhagens cl_dnit, cl_dnit_todos e cl_dnit_postos (Decisões 5, 6 e 9)."""
    import gc
    import resource
    import statistics
    import time

    import numpy as np
    import pyogrio
    import pyproj

    from bin import pnct_cl_dnit_pontos as pts
    from bin.kriging_benchmark_limpo_2025 import (
        faixa_geh,
        geh,
        gravar_prov_json,
        obter_git_commit,
        obter_versoes,
    )

    lin = pnct_linhagem()
    if not eh_cl_dnit(lin):
        raise ValueError(f"Linhagem {lin!r} não é cl_dnit*")
    t_ini = time.perf_counter()
    if resultados_dir is None:
        resultados_dir = pnct_resultados_dir()
    resultados_dir.mkdir(parents=True, exist_ok=True)

    vgeo_zip = {a: raw_vmda_dir / f"vmda_modelagem_{a}.zip" for a in ("2024", "2025")}
    xlsx_2024 = raw_vmda_dir / "VMDa_2024.xlsx"
    xlsx_2025 = raw_vmda_dir / "VMDa_2025.xlsx"
    contagens_manifest = raw_contagens_dir / "manifest.json"
    conferir_manifestos(
        raw_geo_dir / "manifest.json", ROOT / "bases" / "pnct-vmda" / "manifest.json", None,
        vgeo_zip["2024"], vgeo_zip["2025"], xlsx_2024, xlsx_2025, contagens_manifest,
    )

    # 1. Entradas versionadas do Passo 1/2 (pontos de contagem com lon/lat) e casamento
    cam_fontes = pts.PNCT_RESULTADOS / "cl_dnit" / "fontes_continua_janelas.csv"
    cam_casamento = DEFAULT_RESULTADOS_DIR / "pnct_postos_casamento.csv"
    cam_pontos = {j: pts.RESULTADOS_DIR / f"pontos_contagem_{j}.csv" for j in JANELAS_CL_DNIT}
    for c in (cam_fontes, cam_casamento, *cam_pontos.values()):
        if not c.exists():
            raise ValueError(f"Entrada ausente: {c} — rode bin/pnct_cl_dnit_pontos.py antes")
    fontes = pts._ler_csv(cam_fontes)
    casamento_rows = pts._ler_csv(cam_casamento)
    pontos_csv = {j: pts._ler_csv(c) for j, c in cam_pontos.items()}
    for j, linhas in pontos_csv.items():
        if not linhas or "lon" not in linhas[0] or "lat" not in linhas[0]:
            raise ValueError(f"{cam_pontos[j].name} sem colunas lon/lat — regenere com bin/pnct_cl_dnit_pontos.py")

    # 2. Rede VGeo sem Conector (grafo único; malha idêntica nos dois anos, guardada)
    camadas = {a: pts.ler_camada(a, raw_vmda_dir) for a in ("2024", "2025")}
    if pts.assinatura_geometrica(camadas["2024"][0]) != pts.assinatura_geometrica(camadas["2025"][0]):
        raise ValueError("Guarda violada: a malha não-Conector das camadas VGeo 2024 e 2025 diverge")
    grafo, comps, _medicao, prov_rede = pts.montar_rede(camadas["2024"][0])
    if not comps or comps[0].id != pts.COMP_PRINCIPAL:
        raise ValueError("Guarda violada: componente principal do grafo VGeo não é c01")
    if prov_rede["conectores_no_grafo"] != 0:
        raise ValueError("Guarda violada: Conector no grafo")
    # Decisão 9a: depois do grafo e da assinatura, as geometrias das camadas não são mais usadas
    for _links in camadas.values():
        for _lk in _links[0]:
            _lk["geometry"] = None
    gc.collect()

    vmda_oficial: dict[str, dict[str, float | None]] = {}
    for a in ("2024", "2025"):
        uri = f"/vsizip/{vgeo_zip[a].resolve()}/{pts.URI_SHP_POR_ANO[int(a)]}"
        df = pyogrio.read_dataframe(uri, read_geometry=False, columns=["id_pnct", "vmda_total"])
        vmda_oficial[a] = {
            str(i).strip(): (float(v) if v == v else None)
            for i, v in zip(df["id_pnct"].tolist(), df["vmda_total"].tolist())
        }
    geh_pub = {
        "2024": _ler_geh_publicado(xlsx_2024, "SNV202401A"),
        "2025_nt": _ler_geh_publicado(xlsx_2025, "VMDa2025_SNV202401A"),
    }
    transformer = pyproj.Transformer.from_crs("EPSG:4326", CRS_TRABALHO, always_xy=True)

    alvos_por_ano: dict[str, list[PontoBenchmark]] = {}
    pools: dict[str, list[PontoBenchmark]] = {}
    ctx_por_ano: dict[str, tuple[dict[str, int], Any, Any]] = {}
    linhas_funil: list[dict[str, Any]] = []
    linhas_medido: list[dict[str, Any]] = []
    linhas_distancias: dict[tuple[str, str], dict[str, Any]] = {}
    contagem_pool: dict[str, dict[str, Any]] = {}
    tempo_matriz: dict[str, float] = {}
    cache_alvos: dict[str, list[dict[str, Any]]] = {}
    pico_rss_kb = 0

    for janela in JANELAS_CL_DNIT:
        ano = pts.JANELA_ANO_CAMADA[janela]
        links_por_id = {str(lk["id_pnct"]): lk for lk in camadas[ano][0]}
        casam = {
            r["id_posto"]: r for r in casamento_rows
            if r.get("ano_camada") == ano and r.get("tipo") == "continua"
        }
        fontes_j = {r["id_posto"]: r for r in fontes if r["janela"] == janela}

        # 3. Alvos (Decisão 5): funil do Passo 2; qualquer alvo fora do principal reprova
        etapas = pts.etapas_funil_alvos(list(fontes_j.values()), casam, links_por_id)
        comp_alvos = pts._componente_alvos(grafo, etapas[4], casam)
        funil, afetados = pts.funil_alvos(janela, etapas, comp_alvos, links_por_id)
        if afetados:
            raise ValueError(
                f"Guarda violada ({janela}): {len(afetados)} alvos fora do componente principal ou com snap > 50 m: "
                f"{[a['id_posto'] for a in afetados]}"
            )
        alvos: list[PontoBenchmark] = []
        for e in etapas[4]:
            f, cas = fontes_j[e["id_posto"]], casam[e["id_posto"]]
            link = links_por_id[e["id_pnct"]]
            vm = float(f["vmda_janela"])
            vo = vmda_oficial[ano].get(e["id_pnct"])
            if vm <= 0 or vo is None or vo <= 0:
                raise ValueError(f"Alvo {e['id_posto']} ({janela}) sem VMDa medido/oficial positivo: {vm}, {vo}")
            x, y = transformer.transform(float(cas["lon"]), float(cas["lat"]))
            bloco = bloco_oficial(link["classifica"])
            alvo_br = str(e.get("bloco_br") or e.get("br") or link.get("br") or "").strip().zfill(3)
            alvos.append(PontoBenchmark(
                id_posto=e["id_posto"], estacao=e["id_posto"], id_pnct=e["id_pnct"],
                br=alvo_br, uf=link["uf"], tipo="continua", ano_base=janela,
                classifica=link["classifica"], classifica_link=link["classifica"], bloco_oficial=bloco,
                vmda_medido=vm, vmda_oficial=vo, dias=e["dias"], x=float(x), y=float(y),
                snv_distante=0, n_candidatos_snv=1, nao_simulavel=1 if bloco == "excluir" else 0,
                superposto=0, y_log=math.log(vm),
                corredores=link.get("corredores", ""),
            ))
        if len(alvos) != int(funil[-1]["n_postos"]):
            raise ValueError(f"Guarda violada ({janela}): alvos ({len(alvos)}) != funil ({funil[-1]['n_postos']})")
        if len({a.id_pnct for a in alvos}) != len(alvos):
            raise ValueError(f"Guarda violada ({janela}): mais de um alvo por link")
        if {str(a.br).zfill(3) for a in alvos} - set(pts.BRS_CL_DNIT):
            raise ValueError(f"Guarda violada ({janela}): alvo fora das 10 BRs da Decisão B")
        alvos_por_ano[janela] = alvos
        for l in funil:
            linhas_funil.append({
                "ano_base": janela, "tipo": "continua", "ordem": int(l["ordem"]), "etapa": l["etapa"],
                "regra": l["regra"], "aplicado_sobre": "", "n_postos": int(l["n_postos"]),
                "n_links": int(l["n_links"]), "n_br": int(l["n_br"]),
            })
        linhas_funil.append({
            "ano_base": janela, "tipo": "continua", "ordem": 11, "etapa": "ramo_principal_ge240",
            "regra": "alvos do recorte principal (≥ 240 dias, 1 posto/link, 10 BRs da Decisão B, rede VGeo)",
            "aplicado_sobre": "projetado na rede", "n_postos": len(alvos),
            "n_links": len({a.id_pnct for a in alvos}), "n_br": len({a.br for a in alvos}),
        })
        for a in alvos:
            g_calc = geh(a.vmda_oficial, a.vmda_medido)
            f_calc = faixa_geh(g_calc) or ""
            f_pub = geh_pub[janela].get(a.id_pnct, "")
            linhas_medido.append({
                "id_posto": a.id_posto, "id_pnct": a.id_pnct, "br": a.br, "tipo": "continua",
                "ano_base": janela, "classifica": a.classifica, "dias_ficha": "", "vmda_ficha": "",
                "dias_vmdm_civil": "", "vmda_vmdm_civil": "", "dias_janela": a.dias,
                "vmda_janela": f"{a.vmda_medido:.2f}", "vmda_oficial": f"{a.vmda_oficial:.2f}",
                "geh_calc": f"{g_calc:.4f}" if g_calc is not None else "", "faixa_calc": f_calc,
                "faixa_publicada": f_pub,
                "concorda_faixa": ("1" if f_calc == f_pub else "0") if (a.classifica == "Referencial" and f_pub and f_calc) else "",
            })

        # 4. Conjunto de treino da linhagem (Decisões 3 e 6c)
        if lin == "cl_dnit_postos":
            pool = list(alvos)
            n_selecionados, n_fora = len(pool), 0
        else:
            if lin == "cl_dnit":
                sel = [r for r in pontos_csv[janela] if r["selecionado_primaria"] == "1"]
                if any(r["classifica"] != "Referencial" for r in sel):
                    raise ValueError(f"Guarda violada ({janela}): ponto de treino fora de link Referencial")
            else:
                sel = [r for r in pontos_csv[janela] if r["motivo_descarte"] in ("", "link_nao_referencial")]
            n_selecionados = len(sel)
            sel_ok = [r for r in sel if r["componente"] == pts.COMP_PRINCIPAL]
            n_fora = n_selecionados - len(sel_ok)
            if len({r["id_pnct"] for r in sel_ok}) != len(sel_ok):
                raise ValueError(f"Guarda violada ({janela}): mais de um ponto de treino por link")
            pool = []
            for r in sel_ok:
                vm = float(r["vmda"])
                if vm <= 0 or not r["lon"] or not r["lat"] or not r["fonte"] or not r["prioridade"] or not r["dias"]:
                    raise ValueError(f"Guarda violada ({janela}): ponto de treino incompleto: {r['id']}")
                x, y = transformer.transform(float(r["lon"]), float(r["lat"]))
                est = r["id"].split(":", 1)[1] if r["fonte"] == "pnct_continua" else r["id"]
                pool.append(PontoBenchmark(
                    id_posto=r["id"], estacao=est, id_pnct=r["id_pnct"], br=str(r["br"] or "").zfill(3),
                    fonte=r["fonte"], vmda_medido=vm, x=float(x), y=float(y), y_log=math.log(vm),
                    corredores=r.get("corredores", ""),
                ))
        pools[janela] = pool
        por_fonte: dict[str, int] = {}
        for p in pool:
            por_fonte[p.get("fonte", "pnct_continua")] = por_fonte.get(p.get("fonte", "pnct_continua"), 0) + 1
        contagem_pool[janela] = {"selecionados": n_selecionados, "fora_principal": n_fora, "n": len(pool), "por_fonte": por_fonte}

        # 5. Projeção e matrizes de distância (Decisão 9: tempo e memória medidos)
        t_m = time.perf_counter()
        todos = {p.id_posto: p for p in [*pool, *alvos]}
        entrada = [{"id_posto": p.id_posto, "x": p.x, "y": p.y, "br": str(p.br)} for p in todos.values()]
        proj = pnct_projetar(grafo, entrada)
        if any(pp.componente != pts.COMP_PRINCIPAL for pp in proj.postos):
            raise ValueError(f"Guarda violada ({janela}): ponto fora do componente principal na projeção")
        pares = pnct_distancias(proj)
        ids = sorted(todos)
        idx = {i: k for k, i in enumerate(ids)}
        m_rede = np.zeros((len(ids), len(ids)), dtype=np.float32)  # Decisão 9a
        m_euc = np.zeros((len(ids), len(ids)), dtype=np.float32)
        ids_alvos = {a.id_posto for a in alvos}
        menor_folga_m = math.inf  # min(d_rede - d_euclid) em float64, antes do arredondamento a float32
        for par in pares:
            i, k = idx[par["id_posto_a"]], idx[par["id_posto_b"]]
            if par["d_rede_m"] is None:
                raise ValueError(f"Guarda dura violada ({janela}): par desconectado {par['id_posto_a']} × {par['id_posto_b']}")
            menor_folga_m = min(menor_folga_m, float(par["d_rede_m"]) - float(par["d_euclid_m"]))
            m_rede[i, k] = m_rede[k, i] = float(par["d_rede_m"])
            m_euc[i, k] = m_euc[k, i] = float(par["d_euclid_m"])
            if par["id_posto_a"] in ids_alvos and par["id_posto_b"] in ids_alvos:
                a_, b_ = sorted((par["id_posto_a"], par["id_posto_b"]))
                linhas_distancias[(a_, b_)] = {
                    "id_posto_a": a_, "id_posto_b": b_, "br_a": par["br_a"], "br_b": par["br_b"],
                    "mesma_br": par["mesma_br"], "componente": par["componente_a"], "conectado": par["conectado"],
                    "d_euclid_m": f"{par['d_euclid_m']:.2f}", "d_rede_m": f"{par['d_rede_m']:.2f}",
                    "razao": f"{par['razao']:.6f}" if par["razao"] is not None else "",
                }
        del pares
        if not np.allclose(m_rede, m_rede.T) or not np.allclose(np.diag(m_rede), 0.0):
            raise ValueError("Guarda dura violada: matriz de rede assimétrica ou diagonal não nula")
        if not np.allclose(m_euc, m_euc.T) or not np.allclose(np.diag(m_euc), 0.0):
            raise ValueError("Guarda dura violada: matriz euclidiana assimétrica ou diagonal não nula")
        if not np.all(np.isfinite(m_rede)):
            raise ValueError("Guarda dura violada: pares desconectados na matriz de rede")
        if menor_folga_m < -1.0:
            raise ValueError(f"Guarda violada: d_rede < d_euclid em mais de 1 m ({menor_folga_m:.3f} m)")
        # Decisão 9b: cache dos alvos projetados (o mapa e a tabela leem este CSV, sem remontar a rede)
        ids_proj = {pp.id_posto: pp for pp in proj.postos}
        inv = pyproj.Transformer.from_crs(CRS_TRABALHO, "EPSG:4326", always_xy=True)
        cache_rows = []
        for a in sorted(alvos, key=lambda z: z.id_posto):
            pp = ids_proj[a.id_posto]
            lon_a, lat_a = inv.transform(a.x, a.y)
            cache_rows.append({
                "id_posto": a.id_posto, "id_pnct": a.id_pnct, "br": a.br,
                "lon": f"{lon_a:.6f}", "lat": f"{lat_a:.6f}",
                "no_id": pp.no_id, "x_proj": f"{pp.x_proj:.2f}", "y_proj": f"{pp.y_proj:.2f}",
                "dist_snap_rede_m": f"{pp.dist_snap_rede_m:.2f}", "componente": pp.componente,
            })
        cache_alvos[janela] = cache_rows
        del proj
        gc.collect()
        tempo_matriz[janela] = time.perf_counter() - t_m
        pico_rss_kb = max(pico_rss_kb, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if pico_rss_kb > LIMITE_RSS_KB:
            raise ValueError(
                f"Guarda Decisão 9 violada ({janela}): pico de memória {pico_rss_kb / 1024:.0f} MB > "
                f"{LIMITE_RSS_KB / 1024:.0f} MB com {len(todos)} pontos"
            )
        ctx_por_ano[janela] = (idx, m_rede, m_euc)

    # 6. Modelagem por dobra
    n_treino: dict[tuple[str, str], list[int]] = {}

    def _dobras_fn(pts_rec: Sequence[Any], esq: str, ano_b: str) -> list[Any]:
        ds = dobras_cl_dnit(pts_rec, pools[ano_b], esq)
        n_treino.setdefault((ano_b, esq), []).extend(len(d.treino) for d in ds)
        return ds

    linhas_benchmark, linhas_variogramas = _modelar_dobras(
        [(j, {"principal_ge240": alvos_por_ano[j]}) for j in JANELAS_CL_DNIT],
        ctx_por_ano, [], _dobras_fn, ("principal_ge240",),
    )
    concorda_por_posto = {(r["ano_base"], r["id_posto"]): r["concorda_faixa"] for r in linhas_medido}
    linhas_metricas = calcular_metricas(linhas_benchmark, concorda_por_posto, r_boot=r_boot, semente=semente)

    linhas_desempenho: list[dict[str, Any]] = []
    for j in JANELAS_CL_DNIT:
        for esq in ("loocv", "bloco_corredor"):
            ns = n_treino[(j, esq)]
            linhas_desempenho.append({
                "ano_base": j, "esquema": esq, "n_alvos": len(alvos_por_ano[j]),
                "n_pool_selecionado": contagem_pool[j]["selecionados"],
                "n_pool_fora_principal": contagem_pool[j]["fora_principal"],
                "n_pool": contagem_pool[j]["n"], "n_dobras": len(ns),
                "n_treino_min": min(ns), "n_treino_mediana": f"{statistics.median(ns):.1f}", "n_treino_max": max(ns),
                "n_pontos_matriz": len(ctx_por_ano[j][0]),
                "pool_por_fonte": ";".join(f"{k}={v}" for k, v in sorted(contagem_pool[j]["por_fonte"].items())),
            })

    # 7. Ordenação e gravação
    ano_ord = {"2024": 0, "2025_nt": 1}
    esq_ord = {"loocv": 0, "bloco_corredor": 1}
    mod_ord = {"rede_exp": 0, "euclid_c2": 1, "euclid_exp": 2}
    linhas_benchmark.sort(key=lambda r: (ano_ord[r["ano_base"]], esq_ord[r["esquema"]], str(r["dobra"]), str(r["id_posto"])))
    linhas_variogramas.sort(key=lambda r: (ano_ord[r["ano_base"]], esq_ord[r["esquema"]], str(r["dobra"]), mod_ord.get(r["modelo"], 9)))
    linhas_funil.sort(key=lambda r: (ano_ord[r["ano_base"]], r["ordem"]))
    linhas_medido.sort(key=lambda r: (ano_ord[r["ano_base"]], str(r["id_posto"])))
    lista_dist = [linhas_distancias[k] for k in sorted(linhas_distancias)]

    commit_atual = obter_git_commit(ROOT)
    versoes = obter_versoes()
    entradas_map: dict[str, pathlib.Path] = {
        "fontes_continua_janelas": cam_fontes, "casamento": cam_casamento,
        "pontos_contagem_2024": cam_pontos["2024"], "pontos_contagem_2025_nt": cam_pontos["2025_nt"],
        "vgeo_2024": vgeo_zip["2024"], "vgeo_2025": vgeo_zip["2025"], "xlsx_2024": xlsx_2024, "xlsx_2025": xlsx_2025,
    }
    constantes_map: dict[str, Any] = {
        "linhagem": lin, "n_classes": N_CLASSES, "min_pares": MIN_PARES, "r_boot": r_boot, "semente": semente,
        "n_min": N_MIN, "tol_pd": TOL_PD, "crs_trabalho": CRS_TRABALHO, "brs_decisao_0": list(pts.BRS_CL_DNIT),
        "recorte": "principal_ge240", "snap_max_alvo_m": pts.SNAP_MAX_ALVO_M,
        "treino": {
            "cl_dnit": "pontos selecionados na primária (links Referencial), menos o que a dobra proíbe",
            "cl_dnit_todos": "todos os pontos válidos (sem filtro de Referencial), menos o que a dobra proíbe",
            "cl_dnit_postos": "só os alvos (desenho antigo), menos o que a dobra proíbe",
        }[lin],
        "distancias_csv": "somente pares alvo × alvo (a matriz completa fica em memória)",
        "rede": prov_rede,
    }
    script_name = "bin/kriging_benchmark_justo.py"
    saidas: list[tuple[str, list[dict[str, Any]]]] = [
        ("kriging_benchmark_justo", linhas_benchmark),
        ("kriging_benchmark_justo_distancias", lista_dist),
        ("kriging_benchmark_justo_variogramas", linhas_variogramas),
        ("kriging_benchmark_justo_funil", linhas_funil),
        ("kriging_benchmark_justo_medido", linhas_medido),
        ("kriging_benchmark_justo_metricas", linhas_metricas),
        ("kriging_benchmark_justo_desempenho", linhas_desempenho),
    ]
    for j, linhas in cache_alvos.items():
        with open(resultados_dir / f"alvos_projetados_{j}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(linhas)
    resultado: dict[str, Any] = {}
    for nome, linhas in saidas:
        caminho = resultados_dir / f"{nome}.csv"
        with open(caminho, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(linhas)
        const = dict(constantes_map)
        if nome.endswith("desempenho"):  # não determinístico: só no prov, nunca no CSV
            const["tempo_total_s"] = round(time.perf_counter() - t_ini, 1)
            const["tempo_matriz_s"] = {j: round(t, 2) for j, t in tempo_matriz.items()}
            const["pico_rss_mb"] = round(pico_rss_kb / 1024, 1)
        resultado[nome] = gravar_prov_json(
            caminho, caminho.with_name(caminho.stem + ".prov.json"), entradas_map,
            len(linhas), commit_atual, const, versoes, script=script_name,
        )
        resultado["linhas_" + nome] = len(linhas)
    resultado["desempenho"] = {
        "tempo_total_s": round(time.perf_counter() - t_ini, 1),
        "tempo_matriz_s": {j: round(t, 2) for j, t in tempo_matriz.items()},
        "pico_rss_mb": round(pico_rss_kb / 1024, 1),
        "linhas": linhas_desempenho,
        "funil": [l for l in linhas_funil if l["etapa"] == "ramo_principal_ge240" or l["ordem"] <= 6],
    }
    return resultado


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark justo de Kriging (Euclidiano e Rede) × Oficial DNIT (PNCT 2024 e 2025)"
    )
    parser.add_argument("--semente", type=int, default=SEMENTE)
    parser.add_argument("--r-boot", type=int, default=R_BOOT)
    parser.add_argument("--resultados-dir", type=pathlib.Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 70)
    print("Executando Benchmark Justo de Kriging (Euclidiano e Rede) × Oficial DNIT")
    print("=" * 70)
    if eh_cl_dnit(pnct_linhagem()):
        res = executar_pipeline_cl_dnit(
            resultados_dir=args.resultados_dir, semente=args.semente, r_boot=args.r_boot,
        )
        d = res["desempenho"]
        for l in d["funil"]:
            print(f"funil {l['ano_base']} {l['ordem']}. {l['etapa']}: n_postos={l['n_postos']} n_links={l['n_links']} n_br={l['n_br']}")
        for l in d["linhas"]:
            print(
                f"{l['ano_base']} {l['esquema']}: alvos={l['n_alvos']} pool={l['n_pool']} "
                f"(selecionados={l['n_pool_selecionado']}, fora do principal={l['n_pool_fora_principal']}; {l['pool_por_fonte']}) "
                f"dobras={l['n_dobras']} n_treino min/mediana/max={l['n_treino_min']}/{l['n_treino_mediana']}/{l['n_treino_max']}"
            )
        print(f"tempo total {d['tempo_total_s']} s; matrizes {d['tempo_matriz_s']} s; pico de memória {d['pico_rss_mb']} MB")
        print("=" * 70)
        return
    res = executar_pipeline(
        resultados_dir=args.resultados_dir,
        semente=args.semente,
        r_boot=args.r_boot,
    )
    print(f"Benchmark CSV:   {res['linhas_benchmark']} linhas (sha256: {res['sha_benchmark']})")
    print(f"Distâncias CSV:  {res['linhas_distancias']} linhas (sha256: {res['sha_distancias']})")
    print(f"Variogramas CSV: {res['linhas_variogramas']} linhas (sha256: {res['sha_variogramas']})")
    print(f"Funil CSV:       {res['linhas_funil']} linhas (sha256: {res['sha_funil']})")
    print(f"Medido CSV:      {res['linhas_medido']} linhas (sha256: {res['sha_medido']})")
    print(f"Métricas CSV:    {res['linhas_metricas']} linhas (sha256: {res['sha_metricas']})")
    print("=" * 70)


if __name__ == "__main__":
    main()
