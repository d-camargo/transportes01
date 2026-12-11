#!/usr/bin/env python3
"""Casamento dos postos de contagem do PNCT com os links das camadas VGeo (2024 e 2025).

Núcleo stdlib de funções puras para normalização cadastral, regras de decisão
de casamento posto -> link, cálculo do VMD de ciclos de cobertura, conferência
de dias do VMDm contínuo, comparação volumétrica medido vs publicado e
confronto amostral entre postos contados deduzidos por GEH e contagens físicas.

Decisões 2 a 7 de bases/pnct-vmda/METODO-ESPACIAL.md.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import pathlib
import statistics
import sys
import zipfile
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from bin.kriging_benchmark_2025 import faixa_geh, geh
except ImportError:
    from kriging_benchmark_2025 import faixa_geh, geh

TOL_M: float = 200.0
CRS_TRABALHO: str = "EPSG:5880"
DEFAULT_MANIFEST = ROOT / "bases" / "pnct-vmda" / "manifest.json"
DEFAULT_RAW_DIR = ROOT / "raw"
DEFAULT_RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados"
DEFAULT_C1_CSV = DEFAULT_RESULTADOS_DIR / "resultados_kriging_benchmark_2025.csv"


# ---------------------------------------------------------------------------
# Decisão 3: Normalizações cadastrais
# ---------------------------------------------------------------------------


def normalizar_snv(val: Any) -> str | None:
    """Normaliza código SNV: strip().upper(); vazio ou None -> None."""
    if val is None:
        return None
    s = str(val).strip().upper()
    return s if s else None


def normalizar_br(val: Any) -> int | None:
    """Normaliza número da BR: int() da string ('040' -> 40; '000', 0 e vazio -> None)."""
    if val is None:
        return None
    if isinstance(val, int):
        return val if val != 0 else None
    s = str(val).strip()
    if not s:
        return None
    if s.upper().startswith("BR-"):
        s = s[3:].strip()
    elif s.upper().startswith("BR"):
        s = s[2:].strip()
    try:
        n = int(s)
        return n if n != 0 else None
    except ValueError:
        return None


def normalizar_versao(val: Any) -> str | None:
    """Normaliza versaoSnv: '', '-', None, 'null' -> None."""
    if val is None:
        return None
    s = str(val).strip()
    if s in ("", "-", "None", "null"):
        return None
    return s


def ler_ficha(d: dict[str, Any], tipo: str) -> dict[str, Any]:
    """Lê ficha de posto contínuo ou cobertura, unificando coordenadas e campos.

    Unifica latitude/longitude (contínuo) e lat/lng (cobertura) em lat/lon.
    Normaliza snv, br, versaoSnv e uf.
    """
    lat_val = d.get("latitude") if d.get("latitude") is not None else d.get("lat")
    lon_val = d.get("longitude") if d.get("longitude") is not None else (
        d.get("lng") if d.get("lng") is not None else d.get("lon")
    )
    res = dict(d)
    res["tipo"] = tipo
    lat = float(lat_val) if lat_val is not None else None
    lon = float(lon_val) if lon_val is not None else None
    res["lat"] = lat
    res["lon"] = lon
    res["latitude"] = lat
    res["longitude"] = lon
    res["snv_posto"] = normalizar_snv(d.get("snv"))
    res["snv"] = res["snv_posto"]
    res["br_norm"] = normalizar_br(d.get("br"))
    res["br"] = res["br_norm"]
    res["versao_snv_posto"] = normalizar_versao(d.get("versaoSnv"))
    res["versao_snv"] = res["versao_snv_posto"]
    if "uf" in d and d["uf"] is not None:
        res["uf"] = str(d["uf"]).strip().upper()
    return res


# ---------------------------------------------------------------------------
# Decisão 4: Regra de casamento posto -> link
# ---------------------------------------------------------------------------


def casar(
    cand_snv: Sequence[tuple[Any, str | None, float]],
    cand_br: Sequence[tuple[Any, str | None, float]],
    tol: float = TOL_M,
) -> tuple[str | None, Any, str | None, float | None, str | None, int, float | None]:
    """Decide o casamento de um posto com um link da camada vetorial (Decisão 4).

    Ordem de precedência:
    1. cand_snv: links com codigo_snv == snv do posto; escolhe o mais próximo.
       Se distancia <= tol, aceita com metodo='snv'.
    2. Se o código existe mas o mais próximo está a > tol: não aceita o código
       (registra dist_snv e snv_distante=1) e cai para a geometria.
    3. cand_br: links com mesma BR (int) e mesma UF; escolhe o mais próximo.
       Se distancia <= tol, aceita com metodo='geometria'.
    4. Senão não casado:
       - se cand_br existe mas o mais próximo está > tol: motivo='fora_da_tolerancia',
         com a distância ao mais próximo da mesma BR/UF.
       - se cand_br vazio: motivo='sem_link_mesma_br_uf', distancia=None.

    Retorna:
      (metodo, id_pnct, codigo_snv, distancia, motivo, snv_distante, dist_snv)
    """
    snv_distante = 0
    dist_snv = None

    if cand_snv:
        melhor_snv = min(cand_snv, key=lambda c: c[2])
        dist_snv = melhor_snv[2]
        if dist_snv <= tol:
            return ("snv", melhor_snv[0], melhor_snv[1], melhor_snv[2], None, 0, dist_snv)
        else:
            snv_distante = 1

    if cand_br:
        melhor_br = min(cand_br, key=lambda c: c[2])
        if melhor_br[2] <= tol:
            return ("geometria", melhor_br[0], melhor_br[1], melhor_br[2], None, snv_distante, dist_snv)
        else:
            return (None, None, None, melhor_br[2], "fora_da_tolerancia", snv_distante, dist_snv)
    else:
        return (None, None, None, None, "sem_link_mesma_br_uf", snv_distante, dist_snv)


# ---------------------------------------------------------------------------
# Decisão 5: Conferência de dias do contínuo (_vmdm.csv)
# ---------------------------------------------------------------------------


def dias_vmdm(linhas_csv: Iterable[str] | str) -> int:
    """Calcula a soma de 'Nº Dias' das linhas 'Total' de um arquivo _vmdm.csv."""
    if isinstance(linhas_csv, str):
        linhas_csv = linhas_csv.splitlines()

    total_dias = 0
    for line in linhas_csv:
        line = str(line).strip()
        if not line:
            continue
        delim = ";" if ";" in line else ","
        parts = [p.strip() for p in line.split(delim)]
        if len(parts) >= 3 and parts[1].lower() == "total":
            try:
                total_dias += int(float(parts[2]))
            except ValueError:
                pass
    return total_dias


# ---------------------------------------------------------------------------
# Decisão 6: VMD de ciclo de cobertura (sem anualizar)
# ---------------------------------------------------------------------------


def vmd_ciclo(
    linhas_csv: Iterable[str] | str,
) -> tuple[float | None, int, int, str | None]:
    """Calcula o VMD de um ciclo de cobertura a partir do CSV hora a hora (Decisão 6).

    - Dia completo: data em que toda combinação (Sentido, Faixa) presente no CSV
      possui todas as 24 horas 0-23.
    - vmd_ciclo: soma de todos os veículos das classes A-L nos dias completos
      dividida pelo número de dias completos.
    - Dias parciais: descartados do cálculo de volume.
    - Hora duplicada: linha com (Data, Hora, Sentido, Faixa) repetida resulta em
      motivo='hora_duplicada' e vmd=None.
    - Nenhum dia completo: se zero dias completos, motivo='sem_dia_completo' e vmd=None.

    Retorna:
      (vmd, n_dias_completos, n_dias_parciais, motivo)
    """
    if isinstance(linhas_csv, str):
        linhas_csv = linhas_csv.splitlines()

    linhas_iter = iter(linhas_csv)
    try:
        primeiro = next(linhas_iter)
    except StopIteration:
        return (None, 0, 0, "sem_dia_completo")

    todas_linhas = [primeiro]
    todas_linhas.extend(linhas_iter)

    horas_24 = set(range(24))

    idx_header = -1
    delim = ";"
    for i, line in enumerate(todas_linhas):
        line_clean = line.lstrip("\ufeff").strip()
        if not line_clean:
            continue
        d = ";" if ";" in line_clean else ","
        parts = [p.strip().lower() for p in line_clean.split(d)]
        if "data" in parts and "hora" in parts and "sentido" in parts and "faixa" in parts:
            idx_header = i
            delim = d
            break

    if idx_header == -1:
        return (None, 0, 0, "sem_dia_completo")

    linhas_validas = [l.lstrip("\ufeff").strip() for l in todas_linhas[idx_header:] if l.strip()]
    reader = csv.reader(linhas_validas, delimiter=delim)
    header = [col.strip() for col in next(reader)]
    header_lower = [c.lower() for c in header]

    col_data = header_lower.index("data")
    col_hora = header_lower.index("hora")
    col_sentido = header_lower.index("sentido")
    col_faixa = header_lower.index("faixa")

    cols_ignorar = {col_data, col_hora, col_sentido, col_faixa}
    cols_veiculos = [i for i in range(len(header)) if i not in cols_ignorar and header[i]]

    vistos = set()
    combinacoes_totais = set()
    horas_por_dia_comb = {}
    veiculos_por_dia = {}

    for row in reader:
        if not row or len(row) <= max(cols_ignorar):
            continue
        data_str = row[col_data].strip()
        try:
            hora_val = int(row[col_hora].strip())
        except ValueError:
            continue
        sentido_str = row[col_sentido].strip().upper()
        faixa_str = row[col_faixa].strip().upper()
        comb = (sentido_str, faixa_str)
        chave = (data_str, hora_val, sentido_str, faixa_str)

        if chave in vistos:
            return (None, 0, 0, "hora_duplicada")
        vistos.add(chave)

        combinacoes_totais.add(comb)
        if data_str not in horas_por_dia_comb:
            horas_por_dia_comb[data_str] = {}
            veiculos_por_dia[data_str] = 0.0

        if comb not in horas_por_dia_comb[data_str]:
            horas_por_dia_comb[data_str][comb] = set()

        horas_por_dia_comb[data_str][comb].add(hora_val)

        soma_linha = 0.0
        for idx in cols_veiculos:
            if idx < len(row):
                val_str = row[idx].strip()
                if val_str:
                    try:
                        soma_linha += float(val_str)
                    except ValueError:
                        pass
        veiculos_por_dia[data_str] += soma_linha

    if not combinacoes_totais:
        return (None, 0, 0, "sem_dia_completo")

    dias_completos: list[str] = []
    dias_parciais: list[str] = []

    for dia, combs in horas_por_dia_comb.items():
        completo = True
        for comb in combinacoes_totais:
            if comb not in combs or combs[comb] != horas_24:
                completo = False
                break
        if completo:
            dias_completos.append(dia)
        else:
            dias_parciais.append(dia)

    n_completos = len(dias_completos)
    n_parciais = len(dias_parciais)

    if n_completos == 0:
        return (None, 0, n_parciais, "sem_dia_completo")

    soma_vmd = sum(veiculos_por_dia[d] for d in dias_completos)
    vmd = soma_vmd / n_completos
    return (vmd, n_completos, n_parciais, None)


# ---------------------------------------------------------------------------
# Decisão 5: Comparação medido vs publicado
# ---------------------------------------------------------------------------


class ResultadoComparacao(dict):
    """Resultado da comparação entre volume medido e publicado."""

    @property
    def diferenca(self) -> float | None:
        return self.get("diferenca")

    @property
    def diferenca_rel(self) -> float | None:
        return self.get("diferenca_rel")

    @property
    def geh(self) -> float | None:
        return self.get("geh")

    @property
    def faixa_geh(self) -> str | None:
        return self.get("faixa_geh")

    @property
    def igual(self) -> int | None:
        return self.get("igual")


def comparar(
    medido: float | int | None,
    publicado: float | int | None,
) -> ResultadoComparacao:
    """Compara volume medido no posto com volume publicado no link da camada.

    Eq. 2 da Nota Técnica: M = publicado, C = medido.
    - diferenca = medido - publicado
    - diferenca_rel = diferenca / publicado
    - geh = geh(publicado, medido)
    - faixa_geh = faixa_geh(geh)
    - igual = 1 se |diferenca| <= 1.0 senão 0
    """
    if medido is None or publicado is None:
        return ResultadoComparacao(
            diferenca=None,
            diferenca_rel=None,
            geh=None,
            faixa_geh=None,
            igual=None,
        )
    m = float(medido)
    p = float(publicado)
    dif = m - p
    dif_rel = (dif / p) if p != 0.0 else None
    g = geh(p, m)
    fg = faixa_geh(g)
    igual = 1 if abs(dif) <= 1.0 else 0
    return ResultadoComparacao(
        diferenca=dif,
        diferenca_rel=dif_rel,
        geh=g,
        faixa_geh=fg,
        igual=igual,
    )


# ---------------------------------------------------------------------------
# Decisão 7: Confronto amostral (GEH vs contagem)
# ---------------------------------------------------------------------------


class ResultadoConfronto(dict):
    """Resultado da partição entre conjuntos GEH e contagem."""

    @property
    def ambos(self) -> set:
        return self.get("ambos", set())

    @property
    def so_geh(self) -> set:
        return self.get("so_geh", set())

    @property
    def so_contagem(self) -> set:
        return self.get("so_contagem", set())


def confronto(
    ids_geh: Iterable[Any],
    ids_contagem: Iterable[Any],
) -> ResultadoConfronto:
    """Confronta IDs de links com GEH oficial vs links com contagem medida."""
    s_geh = set(ids_geh)
    s_cnt = set(ids_contagem)
    return ResultadoConfronto(
        ambos=s_geh & s_cnt,
        so_geh=s_geh - s_cnt,
        so_contagem=s_cnt - s_geh,
    )


# ---------------------------------------------------------------------------
# Pipeline completo de casamento e conferência (Decisões 1, 4–9)
# ---------------------------------------------------------------------------


def calcular_sha256(caminho: pathlib.Path | str) -> str:
    """Calcula o hash SHA-256 de um arquivo em disco."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def calcular_sha256_bytes(conteudo: bytes) -> str:
    """Calcula o hash SHA-256 de uma sequência de bytes em memória."""
    return hashlib.sha256(conteudo).hexdigest()


def conferir_brutos(
    manifest_base_path: pathlib.Path,
    raw_dir: pathlib.Path,
    c1_csv_path: pathlib.Path,
) -> dict[str, dict[str, str]]:
    """Confere os hashes SHA-256 dos arquivos brutos contra o manifest (Decisão 1)."""
    with open(manifest_base_path, encoding="utf-8") as f:
        m_base = json.load(f)

    arquivos = m_base.get("arquivos", [])
    resultado: dict[str, dict[str, str]] = {}

    alvos = [
        ("zip_2024", "raw/pnct-vmda/vmda_modelagem_2024.zip"),
        ("zip_2025", "raw/pnct-vmda/vmda_modelagem_2025.zip"),
        ("manifest_raw", "raw/pnct-contagens/manifest.json"),
    ]

    for chave, rel_path in alvos:
        entrada = next(
            (a for a in arquivos if a.get("arquivo_local") == rel_path),
            None,
        )
        if not entrada:
            raise SystemExit(f"ERRO DURO: entrada {rel_path} não encontrada em {manifest_base_path}")

        sha_esperado = entrada.get("sha256")
        caminho_local = ROOT / rel_path
        if not caminho_local.exists():
            raise SystemExit(f"ERRO DURO: arquivo bruto não encontrado em {caminho_local}")

        sha_calc = calcular_sha256(caminho_local)
        if sha_calc != sha_esperado:
            raise SystemExit(
                f"ERRO DURO: sha256 divergente para {rel_path}: esperado {sha_esperado}, obtido {sha_calc}"
            )
        resultado[chave] = {
            "caminho": str(caminho_local.resolve()),
            "sha256": sha_calc,
        }

    if c1_csv_path.exists():
        resultado["c1_csv"] = {
            "caminho": str(c1_csv_path.resolve()),
            "sha256": calcular_sha256(c1_csv_path),
        }

    return resultado


def carregar_universo_postos(
    raw_contagens_dir: pathlib.Path,
    manifest_raw: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    """Carrega as 923 fichas dos postos e valida o universo contra zips e manifest."""
    det_cont_dir = raw_contagens_dir / "detalhes" / "continua"
    det_cob_dir = raw_contagens_dir / "detalhes" / "cobertura"
    zip_cont_dir = raw_contagens_dir / "zips" / "continua"
    zip_cob_dir = raw_contagens_dir / "zips" / "cobertura"

    p_cont = sorted(det_cont_dir.glob("*.json"))
    p_cob = sorted(det_cob_dir.glob("*.json"))

    if len(p_cont) != 699:
        raise SystemExit(f"ERRO DURO: esperado 699 postos contínuos, obtido {len(p_cont)}")
    if len(p_cob) != 224:
        raise SystemExit(f"ERRO DURO: esperado 224 postos de cobertura, obtido {len(p_cob)}")

    postos_manifest = manifest_raw.get("postos", {})
    if len(postos_manifest) != 923:
        raise SystemExit(f"ERRO DURO: esperado 923 postos no manifest raw, obtido {len(postos_manifest)}")

    ids_manifest = set(postos_manifest.keys())
    ids_fichas = set(f"continua/{p.stem}" for p in p_cont) | set(f"cobertura/{p.stem}" for p in p_cob)
    z_cont = set(f"continua/{p.stem}" for p in zip_cont_dir.glob("*.zip"))
    z_cob = set(f"cobertura/{p.stem}" for p in zip_cob_dir.glob("*.zip"))
    ids_zips = z_cont | z_cob

    if ids_fichas != ids_manifest:
        raise SystemExit("ERRO DURO: IDs das fichas divergem das chaves do manifest raw")
    if ids_zips != ids_manifest:
        raise SystemExit("ERRO DURO: IDs dos zips divergem das chaves do manifest raw")

    linhas_digest: list[str] = []
    postos: list[dict[str, Any]] = []

    todos_arquivos = [(p, "continua") for p in p_cont] + [(p, "cobertura") for p in p_cob]
    todos_arquivos.sort(key=lambda item: f"{item[1]}/{item[0].name}")

    for arq, tipo in todos_arquivos:
        conteudo = arq.read_bytes()
        sha_arq = calcular_sha256_bytes(conteudo)
        linhas_digest.append(f"{tipo}/{arq.name} {sha_arq}\n")

        d = json.loads(conteudo.decode("utf-8"))
        ficha = ler_ficha(d, tipo)
        chave_raw = f"{tipo}/{arq.stem}"
        ficha["id"] = arq.stem
        ficha["situacao"] = postos_manifest[chave_raw].get("situacao", "")
        ficha["raw_data"] = d
        postos.append(ficha)

    digest_total = hashlib.sha256("".join(linhas_digest).encode("utf-8")).hexdigest()
    return postos, digest_total


class LinkInfo:
    """Informações e geometria de um link rodoviário da camada VGeo."""

    def __init__(
        self,
        id_pnct: int,
        snv: str | None,
        br: int | None,
        uf: str | None,
        classifica: str,
        vmda_total: float | None,
        geom: Any,
    ) -> None:
        self.id_pnct = id_pnct
        self.snv = snv
        self.br = br
        self.uf = uf
        self.classifica = classifica
        self.vmda_total = vmda_total
        self.geom = geom


def carregar_camadas(
    raw_vmda_dir: pathlib.Path,
) -> tuple[dict[int, LinkInfo], dict[int, LinkInfo]]:
    """Lê as duas camadas VGeo dos zips via pyogrio /vsizip/ e valida integridade."""
    import pyogrio

    z2024 = (raw_vmda_dir / "vmda_modelagem_2024.zip").resolve()
    z2025 = (raw_vmda_dir / "vmda_modelagem_2025.zip").resolve()

    uri2024 = f"/vsizip/{z2024}/(Camada VGeo) VMDa - Modelagem 2024/(Camada VGeo) VMDa - Modelagem 2024.shp"
    uri2025 = f"/vsizip/{z2025}/VMDa - Modelagem 2025/VMDa - Modelagem 2025.shp"

    gdf2024 = pyogrio.read_dataframe(uri2024)
    gdf2025 = pyogrio.read_dataframe(uri2025)

    if len(gdf2024) != 37469 or len(gdf2025) != 37469:
        raise SystemExit(
            f"ERRO DURO: contagem de feições inesperada: 2024={len(gdf2024)}, 2025={len(gdf2025)}"
        )

    ids24 = set(gdf2024["id_pnct"])
    ids25 = set(gdf2025["id_pnct"])
    if ids24 != ids25:
        raise SystemExit("ERRO DURO: conjunto de id_pnct diverge entre camadas 2024 e 2025")

    map24 = dict(zip(gdf2024["id_pnct"], gdf2024["codigo_snv"]))
    map25 = dict(zip(gdf2025["id_pnct"], gdf2025["codigo_snv"]))
    for id_p, s24 in map24.items():
        s25 = map25[id_p]
        norm24 = normalizar_snv(s24)
        norm25 = normalizar_snv(s25)
        if norm24 != norm25:
            raise SystemExit(
                f"ERRO DURO: codigo_snv diverge para id_pnct {id_p}: 2024={norm24}, 2025={norm25}"
            )

    gdf2024_5880 = gdf2024.to_crs(epsg=5880)
    gdf2025_5880 = gdf2025.to_crs(epsg=5880)

    links2024: dict[int, LinkInfo] = {}
    for _, row in gdf2024_5880.iterrows():
        id_p = int(row["id_pnct"])
        snv = normalizar_snv(row["codigo_snv"])
        br = normalizar_br(row["codigo_br"])
        uf = str(row["unidade_fe"]).strip().upper() if row["unidade_fe"] is not None else None
        classifica = str(row["classifica"]).strip() if row["classifica"] is not None else ""
        vmda_tot = float(row["vmda_total"]) if row["vmda_total"] is not None else None
        links2024[id_p] = LinkInfo(id_p, snv, br, uf, classifica, vmda_tot, row.geometry)

    links2025: dict[int, LinkInfo] = {}
    for _, row in gdf2025_5880.iterrows():
        id_p = int(row["id_pnct"])
        snv = normalizar_snv(row["codigo_snv"])
        br = normalizar_br(row["codigo_br"])
        uf = str(row["unidade_fe"]).strip().upper() if row["unidade_fe"] is not None else None
        classifica = str(row["classifica"]).strip() if row["classifica"] is not None else ""
        vmda_tot = float(row["vmda_total"]) if row["vmda_total"] is not None else None
        links2025[id_p] = LinkInfo(id_p, snv, br, uf, classifica, vmda_tot, row.geometry)

    return links2024, links2025


def executar_pipeline(
    raw_dir: pathlib.Path = DEFAULT_RAW_DIR,
    manifest_base_path: pathlib.Path = DEFAULT_MANIFEST,
    resultados_dir: pathlib.Path = DEFAULT_RESULTADOS_DIR,
    c1_csv_path: pathlib.Path = DEFAULT_C1_CSV,
    tol: float = TOL_M,
) -> dict[str, Any]:
    """Executa o pipeline completo de casamento e conferência (Decisões 1, 4–9)."""
    # 1. Conferência dos hashes dos arquivos brutos
    info_brutos = conferir_brutos(manifest_base_path, raw_dir, c1_csv_path)

    raw_contagens_dir = raw_dir / "pnct-contagens"
    with open(raw_contagens_dir / "manifest.json", encoding="utf-8") as f:
        manifest_raw = json.load(f)

    # 2. Universo de 923 fichas e digest dos detalhes
    postos, detalhes_digest = carregar_universo_postos(raw_contagens_dir, manifest_raw)
    info_brutos["detalhes_digest"] = {
        "contagem": len(postos),
        "sha256": detalhes_digest,
    }

    # Imports lazy espaciais
    import geopandas as gpd
    import pyogrio
    import shapely
    from shapely.geometry import Point

    # 3. Leitura e reprojeção das camadas VGeo
    raw_vmda_dir = raw_dir / "pnct-vmda"
    links_2024_by_id, links_2025_by_id = carregar_camadas(raw_vmda_dir)

    layers_dict = {
        2024: links_2024_by_id,
        2025: links_2025_by_id,
    }

    # Índices espaciais por código SNV e por (BR, UF)
    indices_camada: dict[int, dict[str, Any]] = {}
    for ano, links_dict in layers_dict.items():
        by_snv: dict[str, list[LinkInfo]] = {}
        by_br_uf: dict[tuple[int, str], list[LinkInfo]] = {}
        for l in links_dict.values():
            if l.snv:
                by_snv.setdefault(l.snv, []).append(l)
            if l.br is not None and l.uf:
                by_br_uf.setdefault((l.br, l.uf), []).append(l)
        indices_camada[ano] = {
            "by_snv": by_snv,
            "by_br_uf": by_br_uf,
            "by_id": links_dict,
        }

    # Reprojeção dos postos para EPSG:5880
    pts_4326 = gpd.GeoSeries([Point(p["lon"], p["lat"]) for p in postos], crs="EPSG:4326")
    pts_5880 = pts_4326.to_crs(epsg=5880)

    # 4. Casamento posto -> link para 2024 e 2025
    casamentos: dict[int, dict[str, dict[str, Any]]] = {2024: {}, 2025: {}}
    linhas_casamento: list[dict[str, Any]] = []

    for ano in (2024, 2025):
        idx_ano = indices_camada[ano]
        by_snv = idx_ano["by_snv"]
        by_br_uf = idx_ano["by_br_uf"]
        by_id = idx_ano["by_id"]

        for i, p in enumerate(postos):
            pt = pts_5880.iloc[i]
            cand_snv = []
            if p["snv"]:
                cand_snv = [(l.id_pnct, l.snv, pt.distance(l.geom)) for l in by_snv.get(p["snv"], [])]
                cand_snv.sort(key=lambda c: (c[2], c[0]))

            cand_br = []
            if p["br"] is not None and p["uf"]:
                cand_br = [(l.id_pnct, l.snv, pt.distance(l.geom)) for l in by_br_uf.get((p["br"], p["uf"]), [])]
                cand_br.sort(key=lambda c: (c[2], c[0]))

            metodo, id_pnct, cod_snv, dist, motivo, snv_dist, dist_s = casar(cand_snv, cand_br, tol=tol)

            classifica_link = by_id[id_pnct].classifica if id_pnct is not None else ""
            res_match = {
                "metodo": metodo,
                "id_pnct": id_pnct,
                "codigo_snv_link": cod_snv,
                "classifica_link": classifica_link,
                "distancia_m": dist,
                "motivo": motivo,
                "snv_distante": snv_dist,
                "dist_snv_m": dist_s,
                "n_candidatos_snv": len(cand_snv),
            }
            casamentos[ano][p["id"]] = res_match

            km_str = str(p["km"]) if p["km"] is not None else ""
            br_str = str(p["br"]) if p["br"] is not None else ""
            dist_str = f"{dist:.2f}" if dist is not None else ""
            dist_s_str = f"{dist_s:.2f}" if dist_s is not None else ""
            id_pnct_str = str(id_pnct) if id_pnct is not None else ""

            linhas_casamento.append({
                "id_posto": p["id"],
                "tipo": p["tipo"],
                "situacao": p["situacao"],
                "uf": p["uf"] or "",
                "br": br_str,
                "km": km_str,
                "lon": f"{p['lon']:.6f}" if p["lon"] is not None else "",
                "lat": f"{p['lat']:.6f}" if p["lat"] is not None else "",
                "snv_posto": p["snv"] or "",
                "versao_snv_posto": p["versao_snv"] or "",
                "versao_snv_camada": "202401A",
                "versao_difere": 1 if p["versao_snv"] != "202401A" else 0,
                "ano_camada": ano,
                "metodo": metodo or "",
                "id_pnct": id_pnct_str,
                "codigo_snv_link": cod_snv or "",
                "classifica_link": classifica_link,
                "distancia_m": dist_str,
                "n_candidatos_snv": len(cand_snv),
                "snv_distante": snv_dist,
                "dist_snv_m": dist_s_str,
                "motivo": motivo or "",
            })

    linhas_casamento.sort(key=lambda r: (int(r["ano_camada"]), r["tipo"], r["id_posto"]))

    # 5. Comparação volumétrica (contínuo e cobertura)
    linhas_comparacao: list[dict[str, Any]] = []
    manifest_postos = manifest_raw.get("postos", {})

    # Postos contínuos
    for p in postos:
        if p["tipo"] != "continua":
            continue
        pid = p["id"]
        chave_posto = f"continua/{pid}"
        membros = manifest_postos.get(chave_posto, {}).get("membros", {})
        zip_path = raw_contagens_dir / "zips" / "continua" / f"{pid}.zip"

        vmda_list = p["raw_data"].get("vmda", [])
        anos_presentes = {it.get("ano"): it for it in vmda_list if it.get("ano") in (2024, 2025)}

        if anos_presentes and zip_path.exists():
            with zipfile.ZipFile(zip_path) as z:
                for ano in (2024, 2025):
                    if ano not in anos_presentes:
                        continue
                    it = anos_presentes[ano]
                    valor_medido = float(it["total"])
                    dias_cons = int(it["diasConsiderados"])
                    repub = it.get("republicado")
                    repub_str = str(repub) if repub is not None else ""

                    vmdm_matches = [k for k in membros if f"/{ano}/" in k and k.endswith("_vmdm.csv")]
                    if vmdm_matches:
                        vmdm_name = vmdm_matches[0]
                        vmdm_bytes = z.read(vmdm_name)
                        vmdm_sha = calcular_sha256_bytes(vmdm_bytes)
                        exp_sha = membros[vmdm_name]
                        if vmdm_sha != exp_sha:
                            raise SystemExit(
                                f"ERRO DURO: sha256 divergente em membro {vmdm_name}: "
                                f"esperado {exp_sha}, obtido {vmdm_sha}"
                            )
                        dias_v = dias_vmdm(vmdm_bytes.decode("utf-8-sig", errors="replace"))
                        dias_vmdm_str = str(dias_v)
                        confere_dias_str = "1" if dias_v == dias_cons else "0"
                    else:
                        dias_vmdm_str = ""
                        confere_dias_str = ""

                    m_info = casamentos[ano][pid]
                    id_pnct = m_info["id_pnct"]
                    if id_pnct is not None:
                        link = layers_dict[ano][id_pnct]
                        comp = comparar(valor_medido, link.vmda_total)
                        vmda_pub_str = f"{link.vmda_total:.2f}" if link.vmda_total is not None else ""
                        dif_str = f"{comp.diferenca:.2f}" if comp.diferenca is not None else ""
                        dif_rel_str = f"{comp.diferenca_rel:.4f}" if comp.diferenca_rel is not None else ""
                        geh_str = f"{comp.geh:.4f}" if comp.geh is not None else ""
                        faixa_str = comp.faixa_geh or ""
                        igual_str = str(comp.igual) if comp.igual is not None else ""
                        motivo_comp = ""
                    else:
                        vmda_pub_str = ""
                        dif_str = ""
                        dif_rel_str = ""
                        geh_str = ""
                        faixa_str = ""
                        igual_str = ""
                        motivo_comp = "posto_nao_casado"

                    linhas_comparacao.append({
                        "id_posto": pid,
                        "tipo": "continua",
                        "ano": ano,
                        "ciclo": "",
                        "tipo_valor": "vmda",
                        "id_pnct": str(id_pnct) if id_pnct is not None else "",
                        "classifica_link": m_info["classifica_link"],
                        "valor_medido": f"{valor_medido:.2f}",
                        "dias_considerados": str(dias_cons),
                        "dias_vmdm": dias_vmdm_str,
                        "confere_dias": confere_dias_str,
                        "n_dias_completos": "",
                        "n_dias_parciais": "",
                        "republicado": repub_str,
                        "vmda_publicado": vmda_pub_str,
                        "diferenca": dif_str,
                        "diferenca_rel": dif_rel_str,
                        "geh": geh_str,
                        "faixa_geh": faixa_str,
                        "igual": igual_str,
                        "motivo": motivo_comp,
                    })

    # Postos de cobertura
    for p in postos:
        if p["tipo"] != "cobertura":
            continue
        pid = p["id"]
        chave_posto = f"cobertura/{pid}"
        membros = manifest_postos.get(chave_posto, {}).get("membros", {})
        zip_path = raw_contagens_dir / "zips" / "cobertura" / f"{pid}.zip"

        coletas_list = p["raw_data"].get("coletas", [])
        if coletas_list and zip_path.exists():
            with zipfile.ZipFile(zip_path) as z:
                for c in coletas_list:
                    ini = str(c.get("inicio", ""))
                    ano = 2024 if ini.startswith("2024") else (2025 if ini.startswith("2025") else None)
                    if not ano:
                        continue
                    ciclo = str(c.get("ciclo", ""))
                    matches = [k for k in membros if f"/{ano}/" in k and (k.endswith(f"_{ciclo}.csv") or f"_{ciclo}.csv" in k)]

                    if not matches:
                        vmd_val = None
                        n_c_str = ""
                        n_p_str = ""
                        motivo_comp = "csv_ausente_no_zip"
                    else:
                        csv_name = matches[0]
                        csv_bytes = z.read(csv_name)
                        csv_sha = calcular_sha256_bytes(csv_bytes)
                        exp_sha = membros[csv_name]
                        if csv_sha != exp_sha:
                            raise SystemExit(
                                f"ERRO DURO: sha256 divergente em membro {csv_name}: "
                                f"esperado {exp_sha}, obtido {csv_sha}"
                            )
                        vmd, n_c, n_p, mot_ciclo = vmd_ciclo(csv_bytes.decode("utf-8-sig", errors="replace"))
                        n_c_str = str(n_c)
                        n_p_str = str(n_p)
                        if mot_ciclo:
                            vmd_val = None
                            motivo_comp = mot_ciclo
                        else:
                            vmd_val = vmd
                            motivo_comp = ""

                    m_info = casamentos[ano][pid]
                    id_pnct = m_info["id_pnct"]

                    if id_pnct is not None:
                        link = layers_dict[ano][id_pnct]
                        vmda_pub_str = f"{link.vmda_total:.2f}" if link.vmda_total is not None else ""
                        if vmd_val is not None:
                            comp = comparar(vmd_val, link.vmda_total)
                            dif_str = f"{comp.diferenca:.2f}" if comp.diferenca is not None else ""
                            dif_rel_str = f"{comp.diferenca_rel:.4f}" if comp.diferenca_rel is not None else ""
                            geh_str = f"{comp.geh:.4f}" if comp.geh is not None else ""
                            faixa_str = comp.faixa_geh or ""
                            igual_str = str(comp.igual) if comp.igual is not None else ""
                        else:
                            dif_str = ""
                            dif_rel_str = ""
                            geh_str = ""
                            faixa_str = ""
                            igual_str = ""
                    else:
                        vmda_pub_str = ""
                        dif_str = ""
                        dif_rel_str = ""
                        geh_str = ""
                        faixa_str = ""
                        igual_str = ""
                        if not motivo_comp:
                            motivo_comp = "posto_nao_casado"

                    linhas_comparacao.append({
                        "id_posto": pid,
                        "tipo": "cobertura",
                        "ano": ano,
                        "ciclo": ciclo,
                        "tipo_valor": "vmd_ciclo_nao_anualizado",
                        "id_pnct": str(id_pnct) if id_pnct is not None else "",
                        "classifica_link": m_info["classifica_link"],
                        "valor_medido": f"{vmd_val:.2f}" if vmd_val is not None else "",
                        "dias_considerados": "",
                        "dias_vmdm": "",
                        "confere_dias": "",
                        "n_dias_completos": n_c_str,
                        "n_dias_parciais": n_p_str,
                        "republicado": "",
                        "vmda_publicado": vmda_pub_str,
                        "diferenca": dif_str,
                        "diferenca_rel": dif_rel_str,
                        "geh": geh_str,
                        "faixa_geh": faixa_str,
                        "igual": igual_str,
                        "motivo": motivo_comp,
                    })

    linhas_comparacao.sort(key=lambda r: (int(r["ano"]), r["tipo"], r["id_posto"], r["ciclo"]))

    # 6. Confronto C1 (Decisão 7)
    if not c1_csv_path.exists():
        raise SystemExit(f"ERRO DURO: CSV do C1 não encontrado em {c1_csv_path}")

    with open(c1_csv_path, encoding="utf-8") as f:
        c1_rows = list(csv.DictReader(f))

    if len(c1_rows) != 2471:
        raise SystemExit(f"ERRO DURO: esperado 2.471 links no C1, obtido {len(c1_rows)}")

    c1_geh_ids = {int(r["id_pnct"]) for r in c1_rows if r.get("geh_oficial") and r["geh_oficial"].strip()}
    if len(c1_geh_ids) != 277:
        raise SystemExit(f"ERRO DURO: esperado 277 links com GEH no C1, obtido {len(c1_geh_ids)}")

    # Identifica postos que possuem medições válidas em 2025 e 2024
    pids_medicao_2025 = {
        r["id_posto"] for r in linhas_comparacao
        if r["ano"] == 2025 and r["valor_medido"] != ""
    }
    pids_medicao_2024 = {
        r["id_posto"] for r in linhas_comparacao
        if r["ano"] == 2024 and r["valor_medido"] != ""
    }
    pids_medicao_2024_2025 = pids_medicao_2024 | pids_medicao_2025

    postos_dict = {p["id"]: p for p in postos}
    postos_casados_2025_by_link: dict[int, list[dict[str, Any]]] = {}
    for pid, m_info in casamentos[2025].items():
        id_l = m_info["id_pnct"]
        if id_l is not None:
            postos_casados_2025_by_link.setdefault(id_l, []).append(postos_dict[pid])

    linhas_c1: list[dict[str, Any]] = []
    for r in c1_rows:
        id_link = int(r["id_pnct"])
        tem_geh_val = 1 if id_link in c1_geh_ids else 0
        geh_of_str = r.get("geh_oficial", "").strip() if tem_geh_val else ""

        p_casados = postos_casados_2025_by_link.get(id_link, [])
        posto_casado_val = 1 if p_casados else 0
        c2025_val = 1 if any(p["id"] in pids_medicao_2025 for p in p_casados) else 0
        c2425_val = 1 if any(p["id"] in pids_medicao_2024_2025 for p in p_casados) else 0

        if tem_geh_val == 1 or posto_casado_val == 1:
            tipos_str = ";".join(sorted(set(p["tipo"] for p in p_casados)))
            ids_str = ";".join(sorted(set(p["id"] for p in p_casados)))
            linhas_c1.append({
                "id_pnct": str(id_link),
                "br": r.get("br", ""),
                "uf": r.get("uf", ""),
                "tem_geh": tem_geh_val,
                "geh_oficial": geh_of_str,
                "contagem_2025": c2025_val,
                "contagem_2024_2025": c2425_val,
                "posto_casado": posto_casado_val,
                "tipos_posto": tipos_str,
                "ids_posto": ids_str,
            })

    linhas_c1.sort(key=lambda r: int(r["id_pnct"]))

    # 7. Resumo longo consolidado (pnct_contagem_resumo.csv)
    linhas_resumo: list[dict[str, Any]] = []

    def add_res(bloco: str, ano: Any, recorte: str, tipo_p: str, metrica: str, valor: Any, n: int) -> None:
        linhas_resumo.append({
            "bloco": bloco,
            "ano": str(ano),
            "recorte": recorte,
            "tipo_posto": tipo_p,
            "metrica": metrica,
            "valor": str(valor),
            "n": int(n),
        })

    # Bloco Casamento
    for ano in (2024, 2025):
        sub_ano = [r for r in linhas_casamento if r["ano_camada"] == ano]
        for t_p in ("todos", "continua", "cobertura"):
            sub_t = sub_ano if t_p == "todos" else [r for r in sub_ano if r["tipo"] == t_p]
            n_tot = len(sub_t)
            cas_tot = sum(1 for r in sub_t if r["metodo"])
            cas_snv = sum(1 for r in sub_t if r["metodo"] == "snv")
            cas_geo = sum(1 for r in sub_t if r["metodo"] == "geometria")
            nao_cas = sum(1 for r in sub_t if not r["metodo"])
            mot_sem_br = sum(1 for r in sub_t if r["motivo"] == "sem_link_mesma_br_uf")
            mot_fora = sum(1 for r in sub_t if r["motivo"] == "fora_da_tolerancia")
            snv_dist = sum(1 for r in sub_t if int(r["snv_distante"]) == 1)
            sd_geo = sum(1 for r in sub_t if int(r["snv_distante"]) == 1 and r["metodo"] == "geometria")
            sd_nao = sum(1 for r in sub_t if int(r["snv_distante"]) == 1 and not r["metodo"])

            add_res("casamento", ano, "nacional", t_p, "n_total", n_tot, n_tot)
            add_res("casamento", ano, "nacional", t_p, "casados_total", cas_tot, n_tot)
            add_res("casamento", ano, "nacional", t_p, "casados_snv", cas_snv, n_tot)
            add_res("casamento", ano, "nacional", t_p, "casados_geometria", cas_geo, n_tot)
            add_res("casamento", ano, "nacional", t_p, "nao_casados_total", nao_cas, n_tot)
            add_res("casamento", ano, "nacional", t_p, "motivo_sem_link_mesma_br_uf", mot_sem_br, n_tot)
            add_res("casamento", ano, "nacional", t_p, "motivo_fora_da_tolerancia", mot_fora, n_tot)
            add_res("casamento", ano, "nacional", t_p, "snv_distante", snv_dist, n_tot)
            add_res("casamento", ano, "nacional", t_p, "snv_distante_casado_geometria", sd_geo, n_tot)
            add_res("casamento", ano, "nacional", t_p, "snv_distante_nao_casado", sd_nao, n_tot)

    # Bloco Comparação
    for ano in (2024, 2025):
        # Contínuo todos
        sub_cont = [r for r in linhas_comparacao if r["tipo"] == "continua" and r["ano"] == ano]
        n_med_cont = len(sub_cont)
        sub_cont_comp = [r for r in sub_cont if r["diferenca"] != ""]
        n_comp_cont = len(sub_cont_comp)
        n_confere = sum(1 for r in sub_cont if r["confere_dias"] == "1")
        mot_pnc_cont = sum(1 for r in sub_cont if r["motivo"] == "posto_nao_casado")
        diffs_rel = [float(r["diferenca_rel"]) for r in sub_cont_comp]
        med_dif_rel = f"{statistics.median(diffs_rel):.4f}" if diffs_rel else ""
        pct_geh_5 = f"{(sum(1 for r in sub_cont_comp if float(r['geh']) < 5.0) / n_comp_cont * 100.0):.4f}" if n_comp_cont else ""
        n_igual = sum(1 for r in sub_cont_comp if r["igual"] == "1")

        add_res("comparacao", ano, "todos", "continua", "n_medicoes", n_med_cont, n_med_cont)
        add_res("comparacao", ano, "todos", "continua", "n_comparados", n_comp_cont, n_med_cont)
        add_res("comparacao", ano, "todos", "continua", "n_confere_dias", n_confere, n_med_cont)
        add_res("comparacao", ano, "todos", "continua", "motivo_posto_nao_casado", mot_pnc_cont, n_med_cont)
        add_res("comparacao", ano, "todos", "continua", "mediana_diferenca_rel", med_dif_rel, n_comp_cont)
        add_res("comparacao", ano, "todos", "continua", "pct_geh_menor_5", pct_geh_5, n_comp_cont)
        add_res("comparacao", ano, "todos", "continua", "n_igual", n_igual, n_comp_cont)

        # Contínuo dias >= 300
        sub_300 = [r for r in sub_cont if r["dias_considerados"] != "" and int(r["dias_considerados"]) >= 300]
        n_med_300 = len(sub_300)
        sub_300_comp = [r for r in sub_300 if r["diferenca"] != ""]
        n_comp_300 = len(sub_300_comp)
        diffs_300 = [float(r["diferenca_rel"]) for r in sub_300_comp]
        med_dif_300 = f"{statistics.median(diffs_300):.4f}" if diffs_300 else ""
        pct_geh_300 = f"{(sum(1 for r in sub_300_comp if float(r['geh']) < 5.0) / n_comp_300 * 100.0):.4f}" if n_comp_300 else ""
        n_igual_300 = sum(1 for r in sub_300_comp if r["igual"] == "1")

        add_res("comparacao", ano, "dias_ge_300", "continua", "n_medicoes", n_med_300, n_med_300)
        add_res("comparacao", ano, "dias_ge_300", "continua", "n_comparados", n_comp_300, n_med_300)
        add_res("comparacao", ano, "dias_ge_300", "continua", "mediana_diferenca_rel", med_dif_300, n_comp_300)
        add_res("comparacao", ano, "dias_ge_300", "continua", "pct_geh_menor_5", pct_geh_300, n_comp_300)
        add_res("comparacao", ano, "dias_ge_300", "continua", "n_igual", n_igual_300, n_comp_300)

        # Cobertura ciclos
        sub_cob = [r for r in linhas_comparacao if r["tipo"] == "cobertura" and r["ano"] == ano]
        n_ciclos = len(sub_cob)
        sub_cob_comp = [r for r in sub_cob if r["diferenca"] != ""]
        n_comp_cob = len(sub_cob_comp)
        diffs_cob = [float(r["diferenca_rel"]) for r in sub_cob_comp]
        med_dif_cob = f"{statistics.median(diffs_cob):.4f}" if diffs_cob else ""
        pct_geh_cob = f"{(sum(1 for r in sub_cob_comp if float(r['geh']) < 5.0) / n_comp_cob * 100.0):.4f}" if n_comp_cob else ""
        n_igual_cob = sum(1 for r in sub_cob_comp if r["igual"] == "1")
        mot_sem_dia = sum(1 for r in sub_cob if r["motivo"] == "sem_dia_completo")
        mot_csv_aus = sum(1 for r in sub_cob if r["motivo"] == "csv_ausente_no_zip")
        mot_pnc_cob = sum(1 for r in sub_cob if r["motivo"] == "posto_nao_casado")

        add_res("comparacao", ano, "ciclos", "cobertura", "n_ciclos", n_ciclos, n_ciclos)
        add_res("comparacao", ano, "ciclos", "cobertura", "n_comparados", n_comp_cob, n_ciclos)
        add_res("comparacao", ano, "ciclos", "cobertura", "mediana_diferenca_rel", med_dif_cob, n_comp_cob)
        add_res("comparacao", ano, "ciclos", "cobertura", "pct_geh_menor_5", pct_geh_cob, n_comp_cob)
        add_res("comparacao", ano, "ciclos", "cobertura", "n_igual", n_igual_cob, n_comp_cob)
        add_res("comparacao", ano, "ciclos", "cobertura", "motivo_sem_dia_completo", mot_sem_dia, n_ciclos)
        add_res("comparacao", ano, "ciclos", "cobertura", "motivo_csv_ausente", mot_csv_aus, n_ciclos)
        add_res("comparacao", ano, "ciclos", "cobertura", "motivo_posto_nao_casado", mot_pnc_cob, n_ciclos)

    # Bloco Confronto C1 (ano 2025, corredores)
    c1_all_ids = {int(r["id_pnct"]) for r in c1_rows}
    c1_variantes = [
        ("medicao_2025", pids_medicao_2025),
        ("medicao_2024_2025", pids_medicao_2024_2025),
        ("posto_casado", set(postos_dict.keys())),
    ]

    for var_nome, pids_filtro in c1_variantes:
        for t_p in ("todos", "continua", "cobertura"):
            links_com_cont = set()
            for id_l in c1_all_ids:
                p_list = postos_casados_2025_by_link.get(id_l, [])
                for p in p_list:
                    if p["id"] in pids_filtro and (t_p == "todos" or p["tipo"] == t_p):
                        links_com_cont.add(id_l)
                        break

            res_conf = confronto(c1_geh_ids, links_com_cont)
            n_geh = len(c1_geh_ids)
            n_cnt = len(links_com_cont)

            add_res(f"confronto_c1_{var_nome}", 2025, "corredores", t_p, "geh_total", n_geh, 2471)
            add_res(f"confronto_c1_{var_nome}", 2025, "corredores", t_p, "contagem_total", n_cnt, 2471)
            add_res(f"confronto_c1_{var_nome}", 2025, "corredores", t_p, "ambos", len(res_conf.ambos), 2471)
            add_res(f"confronto_c1_{var_nome}", 2025, "corredores", t_p, "so_geh", len(res_conf.so_geh), 2471)
            add_res(f"confronto_c1_{var_nome}", 2025, "corredores", t_p, "so_contagem", len(res_conf.so_contagem), 2471)

    # Bloco Confronto Nacional
    for ano in (2024, 2025):
        links_ref = {l.id_pnct: l for l in layers_dict[ano].values() if l.classifica == "Referencial"}
        n_ref = len(links_ref)

        casados_com_med = 0
        ref_continua_casados = 0
        ref_continua_iguais = 0

        pids_ano = pids_medicao_2024 if ano == 2024 else pids_medicao_2025

        for id_ref, l in links_ref.items():
            p_cas = [postos_dict[pid] for pid, m in casamentos[ano].items() if m["id_pnct"] == id_ref]
            if any(p["id"] in pids_ano for p in p_cas):
                casados_com_med += 1

            for p in p_cas:
                if p["tipo"] == "continua" and p["id"] in pids_ano:
                    ref_continua_casados += 1
                    # Acha linha de comparacao desse posto
                    linha_c = next((r for r in linhas_comparacao if r["id_posto"] == p["id"] and r["ano"] == ano), None)
                    if linha_c and linha_c.get("igual") == "1":
                        ref_continua_iguais += 1

        so_ref = n_ref - casados_com_med
        pct_igual_cont = f"{(ref_continua_iguais / ref_continua_casados * 100.0):.4f}" if ref_continua_casados else "0.0000"

        add_res("confronto_nacional", ano, "nacional", "todos", "referencial_total", n_ref, n_ref)
        add_res("confronto_nacional", ano, "nacional", "todos", "casados_com_medicao", casados_com_med, n_ref)
        add_res("confronto_nacional", ano, "nacional", "todos", "so_referencial", so_ref, n_ref)
        add_res("confronto_nacional", ano, "nacional", "continua", "referencial_casados_continua", ref_continua_casados, n_ref)
        add_res("confronto_nacional", ano, "nacional", "continua", "n_igual", ref_continua_iguais, ref_continua_casados)
        add_res("confronto_nacional", ano, "nacional", "continua", "pct_igual", pct_igual_cont, ref_continua_casados)

    # 8. Gravação determinística dos quatro CSVs e .prov.json
    resultados_dir.mkdir(parents=True, exist_ok=True)

    gdal_ver = ".".join(map(str, pyogrio.__gdal_version__)) if hasattr(pyogrio, "__gdal_version__") else "desconhecido"
    versoes = {
        "geopandas": str(gpd.__version__),
        "shapely": str(shapely.__version__),
        "pyogrio": str(pyogrio.__version__),
        "gdal": gdal_ver,
    }

    timestamp_iso = datetime.now(timezone.utc).isoformat()

    def salvar_csv_e_prov(
        caminho_csv: pathlib.Path,
        cabecalho: list[str],
        linhas: list[dict[str, Any]],
        resumo_meta: dict[str, Any] | None = None,
    ) -> str:
        with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cabecalho, lineterminator="\n")
            writer.writeheader()
            writer.writerows(linhas)

        sha_csv = calcular_sha256(caminho_csv)
        prov_dict: dict[str, Any] = {
            "script": "bin/pnct_casamento_postos.py",
            "gerado_em": timestamp_iso,
            "entradas": info_brutos,
            "csv_sha256": sha_csv,
            "sha256": sha_csv,
            "parametros": {
                "tol_m": tol,
                "crs_trabalho": CRS_TRABALHO,
            },
            "versoes": versoes,
        }
        if resumo_meta:
            prov_dict.update(resumo_meta)

        caminho_prov = caminho_csv.with_suffix(".prov.json")
        with open(caminho_prov, "w", encoding="utf-8") as f:
            json.dump(prov_dict, f, indent=2, ensure_ascii=False)
            f.write("\n")

        return sha_csv

    # 1) pnct_postos_casamento.csv
    cab_casamento = [
        "id_posto", "tipo", "situacao", "uf", "br", "km", "lon", "lat",
        "snv_posto", "versao_snv_posto", "versao_snv_camada", "versao_difere",
        "ano_camada", "metodo", "id_pnct", "codigo_snv_link", "classifica_link",
        "distancia_m", "n_candidatos_snv", "snv_distante", "dist_snv_m", "motivo",
    ]
    path_cas = resultados_dir / "pnct_postos_casamento.csv"
    salvar_csv_e_prov(path_cas, cab_casamento, linhas_casamento, {"linhas": len(linhas_casamento)})

    # 2) pnct_postos_vmda_comparacao.csv
    cab_comp = [
        "id_posto", "tipo", "ano", "ciclo", "tipo_valor", "id_pnct",
        "classifica_link", "valor_medido", "dias_considerados", "dias_vmdm",
        "confere_dias", "n_dias_completos", "n_dias_parciais", "republicado",
        "vmda_publicado", "diferenca", "diferenca_rel", "geh", "faixa_geh",
        "igual", "motivo",
    ]
    path_comp = resultados_dir / "pnct_postos_vmda_comparacao.csv"
    salvar_csv_e_prov(path_comp, cab_comp, linhas_comparacao, {"linhas": len(linhas_comparacao)})

    # 3) pnct_contagem_vs_geh_c1.csv
    cab_c1 = [
        "id_pnct", "br", "uf", "tem_geh", "geh_oficial",
        "contagem_2025", "contagem_2024_2025", "posto_casado",
        "tipos_posto", "ids_posto",
    ]
    path_c1 = resultados_dir / "pnct_contagem_vs_geh_c1.csv"
    salvar_csv_e_prov(path_c1, cab_c1, linhas_c1, {"linhas": len(linhas_c1)})

    # 4) pnct_contagem_resumo.csv
    cab_resumo = ["bloco", "ano", "recorte", "tipo_posto", "metrica", "valor", "n"]
    path_res = resultados_dir / "pnct_contagem_resumo.csv"
    salvar_csv_e_prov(path_res, cab_resumo, linhas_resumo, {"linhas": len(linhas_resumo)})

    return {
        "casamentos": len(linhas_casamento),
        "comparacoes": len(linhas_comparacao),
        "confronto_c1": len(linhas_c1),
        "resumo": len(linhas_resumo),
    }


def main() -> None:
    print("Iniciando pipeline de casamento de postos do PNCT...")
    res = executar_pipeline()
    print(
        f"Pipeline concluído com sucesso:\n"
        f"  - pnct_postos_casamento: {res['casamentos']} linhas\n"
        f"  - pnct_postos_vmda_comparacao: {res['comparacoes']} linhas\n"
        f"  - pnct_contagem_vs_geh_c1: {res['confronto_c1']} linhas\n"
        f"  - pnct_contagem_resumo: {res['resumo']} linhas"
    )


if __name__ == "__main__":
    main()
