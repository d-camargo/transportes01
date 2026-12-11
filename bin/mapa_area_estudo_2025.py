"""Mapa da área de estudo e malha rodoviária (PNCT 2025).

Núcleo de métodos puros para seleção de postos, enquadramento espacial,
posicionamento determinístico de rótulos e proveniência (item 3.1 do
manuscrito ANPET).

Topo stdlib-only. Dependências espaciais e científicas (geopandas, shapely,
matplotlib) são importadas de forma lazy no escopo das funções correspondentes.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import pathlib
import subprocess
from typing import Any, NamedTuple

from bin.pnct_caminhos import (
    filtrar_malha,
    graficos_dir as pnct_graficos_dir,
    linhagem as pnct_linhagem,
    resultados_dir as pnct_resultados_dir,
)


ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PNCT_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda"
DEFAULT_RESULTADOS_DIR: pathlib.Path = DEFAULT_PNCT_DIR / "resultados"
DEFAULT_GRAFICOS_DIR: pathlib.Path = DEFAULT_PNCT_DIR / "graficos"

DEFAULT_BENCHMARK_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_limpo_2025.csv"
DEFAULT_CASAMENTO_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "pnct_postos_casamento.csv"
DEFAULT_SNV_GEOJSON: pathlib.Path = ROOT / "raw" / "geo-referencia" / "dnit_snv_corredores_202507a.geojson"
DEFAULT_MANIFEST_GEO: pathlib.Path = ROOT / "raw" / "geo-referencia" / "manifest.json"

DEFAULT_SAIDA_POSTOS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "mapa_area_estudo_postos.csv"
DEFAULT_SAIDA_RODOVIAS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "mapa_area_estudo_rodovias.csv"
DEFAULT_SAIDA_PNG: pathlib.Path = DEFAULT_GRAFICOS_DIR / "mapa_area_estudo_2025.png"
DEFAULT_SAIDA_PDF: pathlib.Path = DEFAULT_GRAFICOS_DIR / "mapa_area_estudo_2025.pdf"


# ---------------------------------------------------------------------------
# Constantes das Decisões 2 a 5
# ---------------------------------------------------------------------------

# Decisão 2: Enquadramento
MARGEM_GRAUS: float = 1.5

# Decisão 3: CRS de plotagem (SIRGAS 2000 / Brazil Polyconic)
CRS_METRICO: str = "EPSG:5880"

# Decisão 4: Elementos visuais e dimensões
AREA_MIN_SIGLA_KM2: float = 15000.0
ESCALA_KM: float = 500.0
LARGURA_CM: float = 16.0

# Decisão 5: Corredores e rótulos determinísticos
BRS_ALVO: tuple[str, ...] = ("050", "101", "116", "135", "153", "158", "163", "364", "376", "381")
L_MIN_ROTULO_KM: float = 400.0
FRACCOES_ROTULO: tuple[float, ...] = (0.5, 0.35, 0.65, 0.2, 0.8, 0.1, 0.9, 0.275, 0.425, 0.575, 0.725)
# Caixa do rótulo em metros (EPSG:5880). Medida uma vez com o renderer do matplotlib:
# texto "BR-381", 6.5 pt, bold, DejaVu Sans, eixo com a escala real da figura (quadro de
# 16 cm de largura, subplots_adjust padrão, aspecto igual => ~7.70 km/px a 100 dpi):
# 6 caracteres = 277 km de largura (46.2 km/char) e 70.6 km de altura. Valores arredondados.
LARGURA_CHAR_ROTULO_M: float = 46_000.0
ALTURA_ROTULO_M: float = 70_000.0
# Raio do marcador do posto (s=26 => ~2.9 pt de raio ~ 31 km) mais folga.
RAIO_POSTO_M: float = 40_000.0
FOLGA_ROTULO_M: float = 10_000.0
# Canto inferior direito reservado (inset + norte + escala), em fração do eixo.
RESERVADA_X_MIN_FRAC: float = 0.73
RESERVADA_Y_MAX_FRAC: float = 0.44

# Contagens e colunas (Decisões 6 e 7)
N_CONTINUOS: int = 33
N_COBERTURA: int = 10
N_TOTAL_POSTOS: int = 43

COLUNAS_CSV_POSTOS: tuple[str, ...] = ("id_posto", "id_pnct", "tipo", "br", "uf", "lon", "lat")
COLUNAS_CSV_RODOVIAS: tuple[str, ...] = (
    "br",
    "n_trechos",
    "extensao_km",
    "extensao_km_no_quadro",
    "n_postos_continuos",
    "n_postos_cobertura",
    "n_rotulos",
    "rotulos",
)

# Metadados de proveniência padrão
DEFAULT_FONTE_URL_SNV: str = (
    "https://geoservicos.inde.gov.br/geoserver/DNIT/ows?service=WFS&version=2.0.0"
    "&request=GetFeature&typeName=DNIT%3Asnv_202507a&outputFormat=application%2Fjson"
    "&srsName=EPSG%3A4674&CQL_FILTER=vl_br+IN+%28%27050%27%2C%27101%27%2C%27116%27%2C"
    "%27135%27%2C%27153%27%2C%27158%27%2C%27163%27%2C%27364%27%2C%27376%27%2C%27381%27%29"
)
DEFAULT_FONTE_DATA_ACESSO_SNV: str = "2026-10-03T15:22:00+00:00"


# ---------------------------------------------------------------------------
# Estruturas e utilitários de suporte
# ---------------------------------------------------------------------------

class Caixa(NamedTuple):
    """Caixa delimitadora (bounding box) em coordenadas geográficas ou métricas."""

    lon_min: float
    lat_min: float
    lon_max: float
    lat_max: float


def calcular_sha256(caminho: pathlib.Path | str) -> str:
    """Calcula o hash SHA-256 de um arquivo em disco."""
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


# ---------------------------------------------------------------------------
# Núcleo puro (Decisões 2, 5, 6, 7, 8)
# ---------------------------------------------------------------------------

def selecionar_postos(
    linhas_benchmark: Sequence[dict[str, Any]],
    linhas_casamento: Sequence[dict[str, Any]],
) -> list[dict[str, str]]:
    """Seleciona e harmoniza os 43 postos de contagem (33 contínuos e 10 cobertura).

    Regras (Decisões 6 e 7):
    - Seleciona linhas_benchmark com esquema 'loocv' (tipo='continuo') e
      'cobertura_ciclo' (tipo='cobertura'). Ignora 'bloco_corredor' e outros esquemas.
    - Normaliza 'br' com zero-padding para 3 dígitos (zfill(3)).
    - Busca coordenadas lon e lat em linhas_casamento por 'id_posto', preferindo
      a linha com ano_camada='2025'.
    - Guardas duras (disparam ValueError):
      * Exatamente 33 postos contínuos e 10 de cobertura.
      * id_posto único no conjunto.
      * Todo posto com coordenada lon/lat válida no casamento.
      * br normalizado pertencente às 10 BRs alvo.
    - Ordenação final por (tipo, br, id_pnct).
    """
    # 1. Mapa de casamento por id_posto, preferindo ano_camada == "2025"
    cas_map: dict[str, dict[str, Any]] = {}
    for r in linhas_casamento:
        id_posto = str(r.get("id_posto", "")).strip()
        if not id_posto:
            continue
        ano_camada = str(r.get("ano_camada", "")).strip()
        if id_posto not in cas_map:
            cas_map[id_posto] = r
        elif ano_camada == "2025" and str(cas_map[id_posto].get("ano_camada", "")).strip() != "2025":
            cas_map[id_posto] = r

    # 2. Filtragem e validação dos esquemas de benchmark
    postos_selecionados: list[dict[str, str]] = []
    postos_vistos: set[str] = set()
    n_continuo = 0
    n_cobertura = 0

    for r in linhas_benchmark:
        esquema = str(r.get("esquema", "")).strip()
        if esquema == "loocv":
            tipo = "continuo"
            n_continuo += 1
        elif esquema == "cobertura_ciclo":
            tipo = "cobertura"
            n_cobertura += 1
        else:
            continue

        id_posto = str(r.get("id_posto", "")).strip()
        if not id_posto:
            raise ValueError("Posto em linhas_benchmark sem id_posto")
        if id_posto in postos_vistos:
            raise ValueError(f"id_posto duplicado no benchmark: {id_posto}")
        postos_vistos.add(id_posto)

        id_pnct = str(r.get("id_pnct", "")).strip()
        uf = str(r.get("uf", "")).strip()

        # Normaliza BR para 3 dígitos
        br_raw = str(r.get("br", "")).strip()
        br = br_raw.zfill(3)
        if br not in BRS_ALVO:
            raise ValueError(
                f"Posto {id_posto} com br={br_raw!r} (normalizado={br!r}) fora das 10 BRs permitidas: {BRS_ALVO}"
            )

        # Busca coordenadas no casamento
        if id_posto not in cas_map:
            raise ValueError(f"Posto {id_posto} não encontrado em linhas_casamento")
        cas = cas_map[id_posto]
        lon_raw = cas.get("lon")
        lat_raw = cas.get("lat")
        if lon_raw is None or lat_raw is None or str(lon_raw).strip() == "" or str(lat_raw).strip() == "":
            raise ValueError(f"Posto {id_posto} sem coordenada no casamento")
        try:
            lon_val = float(lon_raw)
            lat_val = float(lat_raw)
            if math.isnan(lon_val) or math.isnan(lat_val):
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(f"Posto {id_posto} com coordenada inválida: lon={lon_raw}, lat={lat_raw}")

        postos_selecionados.append({
            "id_posto": id_posto,
            "id_pnct": id_pnct,
            "tipo": tipo,
            "br": br,
            "uf": uf,
            "lon": f"{lon_val:.6f}",
            "lat": f"{lat_val:.6f}",
        })

    # 3. Guardas de contagem (Decisão 7)
    if n_continuo != N_CONTINUOS or n_cobertura != N_COBERTURA:
        raise ValueError(
            f"Contagem incorreta de postos: obtido continuo={n_continuo} (esperado {N_CONTINUOS}), "
            f"cobertura={n_cobertura} (esperado {N_COBERTURA})"
        )

    # 4. Ordenação por tipo, br, id_pnct (Decisão 6)
    postos_selecionados.sort(key=lambda p: (p["tipo"], p["br"], p["id_pnct"]))
    return postos_selecionados


def caixa_com_margem(
    pontos_lonlat: Sequence[tuple[float, float]] | Sequence[dict[str, Any]],
    margem: float = MARGEM_GRAUS,
) -> Caixa:
    """Calcula a caixa envolvente com margem fixa aplicada nos quatro lados (Decisão 2).

    Aceita tanto sequência de tuplas (lon, lat) quanto dicionários contendo chaves
    'lon' e 'lat'.
    """
    if not pontos_lonlat:
        raise ValueError("pontos_lonlat não pode ser vazio")

    lons: list[float] = []
    lats: list[float] = []
    for p in pontos_lonlat:
        if isinstance(p, (tuple, list)):
            lons.append(float(p[0]))
            lats.append(float(p[1]))
        elif isinstance(p, dict):
            lons.append(float(p["lon"]))
            lats.append(float(p["lat"]))
        else:
            raise TypeError(f"Elemento inválido em pontos_lonlat: {type(p)}")

    lon_min = min(lons) - margem
    lat_min = min(lats) - margem
    lon_max = max(lons) + margem
    lat_max = max(lats) + margem

    return Caixa(lon_min=lon_min, lat_min=lat_min, lon_max=lon_max, lat_max=lat_max)


Retangulo = tuple[float, float, float, float]


def caixa_rotulo(centro: tuple[float, float], texto: str) -> Retangulo:
    """Caixa (x0, y0, x1, y1) em metros ocupada por um rótulo centrado em `centro` (Decisão 5)."""
    meia_l = len(texto) * LARGURA_CHAR_ROTULO_M / 2.0
    meia_a = ALTURA_ROTULO_M / 2.0
    return (centro[0] - meia_l, centro[1] - meia_a, centro[0] + meia_l, centro[1] + meia_a)


def area_reservada(quadro: Retangulo) -> Retangulo:
    """Retângulo do canto inferior direito (inset + norte + escala) em metros."""
    x_min, y_min, x_max, y_max = quadro
    return (
        x_min + RESERVADA_X_MIN_FRAC * (x_max - x_min),
        y_min,
        x_max,
        y_min + RESERVADA_Y_MAX_FRAC * (y_max - y_min),
    )


def _area_inter(a: Retangulo, b: Retangulo) -> float:
    """Área de interseção de dois retângulos (0 se só se tocam ou não se cruzam)."""
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    return dx * dy if dx > 0 and dy > 0 else 0.0


def _expande(r: Retangulo, m: float) -> Retangulo:
    return (r[0] - m, r[1] - m, r[2] + m, r[3] + m)


def _toca_posto(caixa: Retangulo, posto: tuple[float, float], raio: float) -> bool:
    """True se a caixa intersecta o círculo do posto."""
    nx = min(max(posto[0], caixa[0]), caixa[2])
    ny = min(max(posto[1], caixa[1]), caixa[3])
    return math.hypot(posto[0] - nx, posto[1] - ny) < raio


def _penalidade(
    caixa: Retangulo,
    postos: Sequence[tuple[float, float]],
    caixas_ocupadas: Sequence[Retangulo],
    quadro: Retangulo,
    reservada: Retangulo,
) -> float:
    """Sobreposição total (m2) da caixa com tudo que ela deveria evitar."""
    total = _area_inter(caixa, reservada)
    total += (caixa[2] - caixa[0]) * (caixa[3] - caixa[1]) - _area_inter(caixa, quadro)
    for o in caixas_ocupadas:
        total += _area_inter(caixa, o)
    for px, py in postos:
        total += _area_inter(caixa, (px - RAIO_POSTO_M, py - RAIO_POSTO_M, px + RAIO_POSTO_M, py + RAIO_POSTO_M))
    return total


def escolher_posicao_rotulo(
    candidatos: Sequence[tuple[float, float]],
    texto: str,
    postos: Sequence[tuple[float, float]],
    caixas_ocupadas: Sequence[Retangulo],
    quadro: Retangulo,
    reservada: Retangulo,
    ja_tem_rotulo: bool = False,
) -> tuple[float, float] | None:
    """Escolhe determinísticamente o centro do rótulo (Decisão 5).

    Para cada candidato (ponto sobre a linha, em ordem de FRACCOES_ROTULO) testa o próprio
    ponto e depois o ponto deslocado acima, abaixo, à direita e à esquerda (meia caixa +
    folga). Aceita a primeira caixa que: (a) fica inteira no quadro, (b) não toca a área
    reservada, (c) não intersecta círculo de posto (RAIO_POSTO_M), (d) não intersecta caixa
    já colocada (expandida pela folga). Sem opção válida: devolve None se a BR já tem rótulo
    (`ja_tem_rotulo`), senão o candidato de menor sobreposição total (empate: o primeiro).
    """
    if not candidatos:
        raise ValueError("candidatos não pode ser vazio")
    meia_l = len(texto) * LARGURA_CHAR_ROTULO_M / 2.0
    meia_a = ALTURA_ROTULO_M / 2.0
    dx = meia_l + FOLGA_ROTULO_M
    dy = meia_a + FOLGA_ROTULO_M
    posicoes: list[tuple[float, float]] = []
    for cx, cy in candidatos:
        posicoes.extend([(cx, cy), (cx, cy + dy), (cx, cy - dy), (cx + dx, cy), (cx - dx, cy)])

    for pos in posicoes:
        caixa = caixa_rotulo(pos, texto)
        if not (caixa[0] >= quadro[0] and caixa[1] >= quadro[1] and caixa[2] <= quadro[2] and caixa[3] <= quadro[3]):
            continue
        if _area_inter(caixa, reservada) > 0:
            continue
        if any(_toca_posto(caixa, p, RAIO_POSTO_M) for p in postos):
            continue
        if any(_area_inter(_expande(caixa, FOLGA_ROTULO_M / 2.0), _expande(o, FOLGA_ROTULO_M / 2.0)) > 0 for o in caixas_ocupadas):
            continue
        return pos

    if ja_tem_rotulo:
        return None
    melhor = posicoes[0]
    melhor_pen = _penalidade(caixa_rotulo(melhor, texto), postos, caixas_ocupadas, quadro, reservada)
    for pos in posicoes[1:]:
        pen = _penalidade(caixa_rotulo(pos, texto), postos, caixas_ocupadas, quadro, reservada)
        if pen < melhor_pen:
            melhor, melhor_pen = pos, pen
    return melhor


def linhas_csv_postos(postos: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Gera as linhas formatadas para o CSV de postos (Decisão 6)."""
    linhas: list[dict[str, str]] = []
    for p in postos:
        linhas.append({
            "id_posto": str(p["id_posto"]).strip(),
            "id_pnct": str(p["id_pnct"]).strip(),
            "tipo": str(p["tipo"]).strip(),
            "br": str(p["br"]).strip().zfill(3),
            "uf": str(p["uf"]).strip(),
            "lon": f"{float(p['lon']):.6f}",
            "lat": f"{float(p['lat']):.6f}",
        })
    return linhas


def montar_dados_plotados(postos: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Monta a lista de dados_plotados com 2 entradas por posto (Decisão 8)."""
    dados: list[dict[str, Any]] = []
    for p in postos:
        id_posto = str(p["id_posto"]).strip()
        tipo = str(p["tipo"]).strip()
        lon = float(p["lon"])
        lat = float(p["lat"])
        dados.append({"serie": tipo, "x": id_posto, "y": lon})
        dados.append({"serie": tipo, "x": id_posto, "y": lat})
    return dados


def prov_resultado(
    caminho_csv: str | pathlib.Path,
    sha256_csv: str,
    n_linhas: int,
    entradas: dict[str, dict[str, Any]],
    constantes: dict[str, Any],
    versoes: dict[str, str] | None = None,
    commit: str = "",
    gerado_em: str | None = None,
    script: str = "bin/mapa_area_estudo_2025.py",
) -> dict[str, Any]:
    """Monta a estrutura de proveniência para CSVs em resultados/ (Decisão 6)."""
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


def prov_grafico(
    arquivo_origem: dict[str, str],
    grafico: dict[str, Any],
    grafico_pdf: dict[str, Any],
    postos: Sequence[dict[str, Any]],
    recorte: str,
    alt_sugerido: str,
    fonte_url: str = DEFAULT_FONTE_URL_SNV,
    fonte_data_acesso: str = DEFAULT_FONTE_DATA_ACESSO_SNV,
    fontes: dict[str, Any] | None = None,
    entradas: dict[str, Any] | None = None,
    gerado_em: str | None = None,
    script: str = "bin/mapa_area_estudo_2025.py",
) -> dict[str, Any]:
    """Monta a estrutura de proveniência para a figura (Decisão 8)."""
    if gerado_em is None:
        gerado_em = datetime.now(timezone.utc).isoformat()

    caminho_origem = caminho_relativo_ao_repo(arquivo_origem.get("caminho", ""))
    caminho_png = caminho_relativo_ao_repo(grafico.get("arquivo", ""))
    caminho_pdf = caminho_relativo_ao_repo(grafico_pdf.get("arquivo", ""))

    dados_plotados = montar_dados_plotados(postos)

    res: dict[str, Any] = {
        "fonte_url": fonte_url,
        "fonte_data_acesso": fonte_data_acesso,
        "arquivo_origem": {
            "caminho": caminho_origem,
            "sha256": str(arquivo_origem.get("sha256", "")),
        },
        "recorte": recorte,
        "dados_plotados": dados_plotados,
        "grafico": {
            "arquivo": caminho_png,
            "sha256": str(grafico.get("sha256", "")),
        },
        "grafico_pdf": {
            "arquivo": caminho_pdf,
            "sha256": str(grafico_pdf.get("sha256", "")),
        },
        "alt_sugerido": alt_sugerido,
        "gerado_em": gerado_em,
        "script": script,
    }
    if fontes:
        res["fontes"] = fontes
    if entradas:
        res["entradas"] = entradas
    return res


# ---------------------------------------------------------------------------
# Operações geoespaciais e CLI (Passo 2)
# ---------------------------------------------------------------------------

def conferir_manifest_geo(
    caminho_manifest: pathlib.Path | str = DEFAULT_MANIFEST_GEO,
    caminho_snv: pathlib.Path | str = DEFAULT_SNV_GEOJSON,
    dir_states: pathlib.Path | str = ROOT / "raw" / "geo-referencia" / "states2019",
) -> None:
    """Confere os hashes SHA-256 dos insumos geoespaciais contra o manifest.json (Decisão 7).

    Retorna a entrada `dnit_snv_corredores` do manifest (url, baixado_em, sha256),
    que o prov da figura cita como fonte_url/fonte_data_acesso.
    """
    p_manifest = pathlib.Path(caminho_manifest)
    if not p_manifest.exists():
        raise FileNotFoundError(f"Manifest não encontrado em {p_manifest}")

    with open(p_manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    arquivos = manifest.get("arquivos", {})

    # 1. Confere o GeoJSON do SNV
    p_snv = pathlib.Path(caminho_snv)
    if not p_snv.exists():
        raise FileNotFoundError(f"SNV GeoJSON não encontrado em {p_snv}")
    snv_entry = arquivos.get("dnit_snv_corredores")
    if not snv_entry:
        raise ValueError("Entrada 'dnit_snv_corredores' não encontrada em manifest.json")
    sha_snv_calc = calcular_sha256(p_snv)
    if sha_snv_calc != snv_entry["sha256"]:
        raise ValueError(
            f"SHA-256 do SNV ({sha_snv_calc}) diverge do esperado no manifest ({snv_entry['sha256']})"
        )

    # 2. Confere os GPKGs das UFs
    p_states = pathlib.Path(dir_states)
    if not p_states.exists():
        raise FileNotFoundError(f"Diretório de UFs não encontrado em {p_states}")
    gpkgs = sorted(p_states.glob("*.gpkg"))
    if len(gpkgs) != 27:
        raise ValueError(f"Esperados 27 arquivos GPKG em {p_states}, encontrados {len(gpkgs)}")

    for gpkg in gpkgs:
        rel_posix = gpkg.relative_to(ROOT).as_posix()
        entry = next((v for v in arquivos.values() if v.get("arquivo_local") == rel_posix), None)
        if not entry:
            raise ValueError(f"Arquivo {rel_posix} não registrado no manifest.json")
        sha_calc = calcular_sha256(gpkg)
        if sha_calc != entry["sha256"]:
            raise ValueError(
                f"SHA-256 de {rel_posix} ({sha_calc}) diverge do esperado no manifest ({entry['sha256']})"
            )

    return snv_entry


def gerar_dados_rodovias(
    caminho_snv: pathlib.Path | str,
    postos: Sequence[dict[str, Any]],
    caixa: Caixa,
) -> tuple[list[dict[str, str]], list[tuple[str, tuple[float, float]]], float, float, float, float]:
    """Mede comprimentos geométricos no SNV, enquadra e posiciona rótulos (Decisões 2, 5, 6).

    Retorna:
    - linhas formatadas para mapa_area_estudo_rodovias.csv;
    - lista de tuplas (br, (x_5880, y_5880)) dos rótulos colocados;
    - limites do quadro projetado (x_min, y_min, x_max, y_max).
    """
    import geopandas as gpd
    from pyproj import Transformer
    from shapely.geometry import LineString, MultiLineString, Point, box
    from shapely.ops import linemerge

    p_snv = pathlib.Path(caminho_snv)
    snv = gpd.read_file(p_snv).to_crs(CRS_METRICO)
    # Normaliza vl_br para 3 dígitos ANTES de qualquer filtro: a guarda de
    # conjunto usa zfill, então uma safra sem zero-padding passaria na guarda
    # e perderia trechos no filtro por linha em silêncio.
    snv["vl_br"] = snv["vl_br"].astype(str).str.zfill(3)

    # Guarda dura: todas as 10 BRs alvo presentes no GeoJSON
    vl_br_snv = set(snv["vl_br"].dropna().unique())
    if vl_br_snv != set(BRS_ALVO):
        raise ValueError(
            f"Conjunto de BRs no SNV ({sorted(vl_br_snv)}) diverge das 10 esperadas ({sorted(BRS_ALVO)})"
        )

    snv = filtrar_malha(snv)

    # Quadro delimitador projetado
    geom_box_4674 = box(caixa.lon_min, caixa.lat_min, caixa.lon_max, caixa.lat_max)
    quadro_geom_5880 = gpd.GeoSeries([geom_box_4674], crs="EPSG:4674").to_crs(CRS_METRICO).iloc[0]
    x_min, y_min, x_max, y_max = quadro_geom_5880.bounds
    quadro_box_5880 = box(x_min, y_min, x_max, y_max)

    snv_quadro = gpd.clip(snv, quadro_box_5880)

    # Postos projetados para verificação de distância de rótulo
    pts_geom = [Point(float(p["lon"]), float(p["lat"])) for p in postos]
    pts_5880 = gpd.GeoSeries(pts_geom, crs="EPSG:4674").to_crs(CRS_METRICO)
    posicoes_postos = [(pt.x, pt.y) for pt in pts_5880]
    quadro_m = (x_min, y_min, x_max, y_max)
    reservada = area_reservada(quadro_m)
    caixas_ocupadas: list[Retangulo] = []

    transformer = Transformer.from_crs(CRS_METRICO, "EPSG:4674", always_xy=True)

    linhas_rodovias: list[dict[str, str]] = []
    rotulos_info: list[tuple[str, tuple[float, float]]] = []

    for br in sorted(BRS_ALVO):
        br_total = snv[snv["vl_br"] == br]
        n_trechos = len(br_total)
        u_total = br_total.geometry.union_all()
        extensao_km = u_total.length / 1000.0

        br_quadro = snv_quadro[snv_quadro["vl_br"] == br]
        u_quadro = br_quadro.geometry.union_all()
        extensao_km_no_quadro = u_quadro.length / 1000.0

        n_postos_continuos = sum(1 for p in postos if p["br"] == br and p["tipo"] == "continuo")
        n_postos_cobertura = sum(1 for p in postos if p["br"] == br and p["tipo"] == "cobertura")

        # Partes contínuas no quadro via linemerge
        merged = linemerge(u_quadro)
        if isinstance(merged, LineString):
            partes = [merged]
        elif isinstance(merged, MultiLineString):
            partes = list(merged.geoms)
        else:
            partes = [g for g in getattr(merged, "geoms", []) if isinstance(g, LineString)]

        partes.sort(key=lambda g: g.length, reverse=True)
        partes_alvo = [g for g in partes if (g.length / 1000.0) >= L_MIN_ROTULO_KM]
        if not partes_alvo and partes:
            partes_alvo = [partes[0]]

        rotulos_br: list[tuple[float, float]] = []
        for parte in partes_alvo:
            cands = []
            for f in FRACCOES_ROTULO:
                pt = parte.interpolate(f, normalized=True)
                cands.append((pt.x, pt.y))
            texto = f"BR-{br}"
            pos = escolher_posicao_rotulo(
                cands, texto, posicoes_postos, caixas_ocupadas, quadro_m, reservada,
                ja_tem_rotulo=bool(rotulos_br),
            )
            if pos is None:
                continue
            rotulos_br.append(pos)
            rotulos_info.append((br, pos))
            caixas_ocupadas.append(caixa_rotulo(pos, texto))

        if not rotulos_br:
            raise ValueError(f"Nenhum rótulo posicionado para a BR-{br}")

        rotulos_lonlat = [transformer.transform(x, y) for x, y in rotulos_br]
        rotulos_str = "|".join(f"{lon:.6f};{lat:.6f}" for lon, lat in rotulos_lonlat)

        linhas_rodovias.append({
            "br": br,
            "n_trechos": str(n_trechos),
            "extensao_km": f"{extensao_km:.3f}",
            "extensao_km_no_quadro": f"{extensao_km_no_quadro:.3f}",
            "n_postos_continuos": str(n_postos_continuos),
            "n_postos_cobertura": str(n_postos_cobertura),
            "n_rotulos": str(len(rotulos_br)),
            "rotulos": rotulos_str,
        })

    return linhas_rodovias, rotulos_info, x_min, y_min, x_max, y_max


def desenhar_mapa(
    postos: Sequence[dict[str, Any]],
    rotulos_info: Sequence[tuple[str, tuple[float, float]]],
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    caminho_snv: pathlib.Path | str = DEFAULT_SNV_GEOJSON,
    dir_states: pathlib.Path | str = ROOT / "raw" / "geo-referencia" / "states2019",
    caminho_png: pathlib.Path | str = DEFAULT_SAIDA_PNG,
    caminho_pdf: pathlib.Path | str = DEFAULT_SAIDA_PDF,
) -> None:
    """Gera a figura cartográfica em PNG (300 dpi) e PDF vetorial determinístico (Decisões 4 e 8)."""
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon as PoligonoPlt, Rectangle
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    import pandas as pd
    from shapely.geometry import Point, box

    c_png = pathlib.Path(caminho_png)
    c_pdf = pathlib.Path(caminho_pdf)
    c_png.parent.mkdir(parents=True, exist_ok=True)
    c_pdf.parent.mkdir(parents=True, exist_ok=True)

    # 1. Carrega malha de UFs e recorta no quadro
    p_states = pathlib.Path(dir_states)
    quadro_box = box(x_min, y_min, x_max, y_max)

    estados_raw = gpd.GeoDataFrame(
        pd.concat([gpd.read_file(f) for f in sorted(p_states.glob("*.gpkg"))], ignore_index=True),
        crs="EPSG:4674",
    ).to_crs(CRS_METRICO)
    estados_q = gpd.clip(estados_raw, quadro_box)

    # 2. Carrega SNV e recorta no quadro
    snv_raw = gpd.read_file(caminho_snv).to_crs(CRS_METRICO)
    snv_raw = filtrar_malha(snv_raw)
    snv_q = gpd.clip(snv_raw, quadro_box)

    # 3. Postos projetados
    pts_geom = [Point(float(p["lon"]), float(p["lat"])) for p in postos]
    pts_5880 = gpd.GeoSeries(pts_geom, crs="EPSG:4674").to_crs(CRS_METRICO)

    largura_in = LARGURA_CM / 2.54
    altura_in = largura_in * ((y_max - y_min) / (x_max - x_min))

    fig, ax = plt.subplots(figsize=(largura_in, altura_in))
    fig.subplots_adjust(bottom=0.15)
    INSET_X0, INSET_Y0, INSET_W, INSET_H = 0.75, 0.18, 0.23, 0.24

    # 1. Camada de UFs
    estados_q.plot(ax=ax, facecolor="#f4f4f0", edgecolor="#c8c7c0", linewidth=0.5, zorder=1)

    # 2. Siglas das UFs com área >= AREA_MIN_SIGLA_KM2, fora das caixas dos rótulos BR
    caixas_rotulos = [_expande(caixa_rotulo(pos, f"BR-{br}"), FOLGA_ROTULO_M) for br, pos in rotulos_info]
    for idx, row in estados_raw.iterrows():
        inter = row.geometry.intersection(quadro_box)
        if not inter.is_empty and (inter.area / 1e6) >= AREA_MIN_SIGLA_KM2:
            rp = inter.representative_point()
            if any(c[0] <= rp.x <= c[2] and c[1] <= rp.y <= c[3] for c in caixas_rotulos):
                continue
            ax.text(
                rp.x,
                rp.y,
                row["abbrev_state"],
                color="#b0b0b0",
                fontsize=6.5,
                fontweight="normal",
                ha="center",
                va="center",
                zorder=2,
            )

    # 3. Malha rodoviária
    snv_q.plot(ax=ax, color="#404040", linewidth=0.9, zorder=3)

    # 4. Rótulos das rodovias, centrados exatamente na posição calculada (= CSV)
    for br, (px, py) in rotulos_info:
        ax.text(
            px,
            py,
            f"BR-{br}",
            fontsize=6.5,
            fontweight="semibold",
            color="#333333",
            ha="center",
            va="center",
            zorder=4,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )

    # 5. Postos de contagem
    for p, pt in zip(postos, pts_5880):
        if p["tipo"] == "continuo":
            ax.scatter(
                pt.x,
                pt.y,
                s=22,
                color="#d7191c",
                edgecolor="#400000",
                linewidth=0.5,
                zorder=5,
            )
        else:
            ax.scatter(
                pt.x,
                pt.y,
                s=26,
                facecolor="white",
                edgecolor="#2c7bb6",
                linewidth=1.3,
                marker="^",
                zorder=5,
            )

    # 6. Legenda
    n_cont = sum(1 for p in postos if p["tipo"] == "continuo")
    n_cob = sum(1 for p in postos if p["tipo"] == "cobertura")
    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#d7191c",
            markeredgecolor="#400000",
            markeredgewidth=0.5,
            markersize=5.5,
            label=f"Posto cont\u00ednuo (n = {n_cont})",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor="white",
            markeredgecolor="#2c7bb6",
            markeredgewidth=1.3,
            markersize=6,
            label=f"Posto de cobertura (n = {n_cob})",
        ),
        Line2D(
            [0],
            [0],
            color="#404040",
            lw=1.0,
            label=f"Rodovia federal ({len(BRS_ALVO)} corredores)",
        ),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.05),
    )

    # 7. Barra de escala (500 km), canto inferior direito
    escala_len = ESCALA_KM * 1000.0
    x_esc = x_max - escala_len - 150_000
    y_esc = y_min + 150_000
    x_cen = x_esc + escala_len / 2.0
    ax.plot([x_esc, x_esc + escala_len], [y_esc, y_esc], color="#222222", linewidth=2.0, zorder=6)
    ax.plot([x_esc, x_esc], [y_esc - 25_000, y_esc + 25_000], color="#222222", linewidth=1.2, zorder=6)
    ax.plot([x_esc + escala_len, x_esc + escala_len], [y_esc - 25_000, y_esc + 25_000], color="#222222", linewidth=1.2, zorder=6)
    ax.text(x_cen, y_esc + 35_000, f"{ESCALA_KM:.0f} km", ha="center", va="bottom", fontsize=8, color="#222222", zorder=6)

    # 8. Seta de norte, acima da escala e alinhada ao centro dela; "N" acima da ponta
    y_base = y_esc + 150_000
    y_ponta = y_base + 170_000
    ax.add_patch(PoligonoPlt(
        [(x_cen, y_ponta), (x_cen - 45_000, y_base), (x_cen + 45_000, y_base)],
        closed=True, facecolor="#222222", edgecolor="#222222", linewidth=0.8, zorder=6,
    ))
    ax.text(x_cen, y_ponta + 25_000, "N", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#222222", zorder=6)

    # 9. Mapa de localização encaixado (Brasil inteiro + retângulo do quadro)
    inset = ax.inset_axes([INSET_X0, INSET_Y0, INSET_W, INSET_H])
    estados_raw.plot(ax=inset, facecolor="#e6e6e2", edgecolor="#bdbdb5", linewidth=0.2)
    inset.add_patch(Rectangle(
        (x_min, y_min), x_max - x_min, y_max - y_min,
        facecolor="none", edgecolor="#7f0000", linewidth=0.8, zorder=5,
    ))
    inset.set_axis_off()
    inset.add_patch(Rectangle(
        (0, 0), 1, 1, transform=inset.transAxes, facecolor="white",
        edgecolor="#888888", linewidth=0.5, zorder=-1, clip_on=False,
    ))
    inset.set_zorder(6)

    # 10. Nota de fonte abaixo da legenda
    fig.text(
        0.5,
        0.015,
        "Fontes: DNIT (SNV 202507a, PNCT 2025), IBGE (geobr 2019).\nProje\u00e7\u00e3o: Polyconic / SIRGAS 2000 (EPSG:5880).",
        fontsize=6.5,
        color="#555555",
        ha="center",
        va="bottom",
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_axis_off()

    # Gravação determinística sem timestamps variáveis
    fig.savefig(c_png, dpi=300, bbox_inches="tight", pad_inches=0.04, metadata={"Software": None})
    fig.savefig(
        c_pdf,
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"CreationDate": None, "Creator": None, "Producer": None},
    )
    plt.close(fig)


def executar(
    caminho_benchmark: pathlib.Path | str = DEFAULT_BENCHMARK_CSV,
    caminho_casamento: pathlib.Path | str = DEFAULT_CASAMENTO_CSV,
    caminho_snv: pathlib.Path | str = DEFAULT_SNV_GEOJSON,
    caminho_manifest: pathlib.Path | str = DEFAULT_MANIFEST_GEO,
    dir_states: pathlib.Path | str = ROOT / "raw" / "geo-referencia" / "states2019",
    caminho_saida_postos: pathlib.Path | str | None = None,
    caminho_saida_rodovias: pathlib.Path | str | None = None,
    caminho_saida_png: pathlib.Path | str | None = None,
    caminho_saida_pdf: pathlib.Path | str | None = None,
) -> None:
    """Executa o pipeline completo: validação de manifest, cálculo, gravação e figura."""
    if caminho_saida_postos is None:
        caminho_saida_postos = pnct_resultados_dir() / "mapa_area_estudo_postos.csv"
    if caminho_saida_rodovias is None:
        caminho_saida_rodovias = pnct_resultados_dir() / "mapa_area_estudo_rodovias.csv"
    if caminho_saida_png is None:
        caminho_saida_png = pnct_graficos_dir() / "mapa_area_estudo_2025.png"
    if caminho_saida_pdf is None:
        caminho_saida_pdf = pnct_graficos_dir() / "mapa_area_estudo_2025.pdf"
    # 1. Valida manifest e recolhe url/baixado_em do SNV para o prov da figura
    snv_entry = conferir_manifest_geo(
        caminho_manifest=caminho_manifest,
        caminho_snv=caminho_snv,
        dir_states=dir_states,
    )
    fonte_url = str(snv_entry.get("url") or DEFAULT_FONTE_URL_SNV)
    fonte_data_acesso = str(snv_entry.get("baixado_em") or DEFAULT_FONTE_DATA_ACESSO_SNV)

    # 2. Lê postos de contagem
    p_bench = pathlib.Path(caminho_benchmark)
    p_cas = pathlib.Path(caminho_casamento)
    with open(p_bench, encoding="utf-8") as f:
        linhas_bench = list(csv.DictReader(f))
    with open(p_cas, encoding="utf-8") as f:
        linhas_cas = list(csv.DictReader(f))

    postos = selecionar_postos(linhas_bench, linhas_cas)
    caixa = caixa_com_margem(postos, margem=MARGEM_GRAUS)

    # Guarda dura: todo posto cai dentro da caixa
    for p in postos:
        lon_f = float(p["lon"])
        lat_f = float(p["lat"])
        if not (caixa.lon_min <= lon_f <= caixa.lon_max and caixa.lat_min <= lat_f <= caixa.lat_max):
            raise ValueError(f"Posto {p['id_posto']} fora do quadro delimitador")

    # 3. Grava CSV de postos
    p_postos = pathlib.Path(caminho_saida_postos)
    p_postos.parent.mkdir(parents=True, exist_ok=True)
    linhas_postos = linhas_csv_postos(postos)
    with open(p_postos, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_CSV_POSTOS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas_postos)
    sha_postos = calcular_sha256(p_postos)

    # 4. Mede rodovias e calcula rótulos
    linhas_rodovias, rotulos_info, x_min, y_min, x_max, y_max = gerar_dados_rodovias(
        caminho_snv=caminho_snv,
        postos=postos,
        caixa=caixa,
    )

    # 5. Grava CSV de rodovias
    p_rodovias = pathlib.Path(caminho_saida_rodovias)
    p_rodovias.parent.mkdir(parents=True, exist_ok=True)
    with open(p_rodovias, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_CSV_RODOVIAS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas_rodovias)
    sha_rodovias = calcular_sha256(p_rodovias)

    # 6. Desenha o mapa e grava PNG / PDF
    pathlib.Path(caminho_saida_png).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(caminho_saida_pdf).parent.mkdir(parents=True, exist_ok=True)
    desenhar_mapa(
        postos=postos,
        rotulos_info=rotulos_info,
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        caminho_snv=caminho_snv,
        dir_states=dir_states,
        caminho_png=caminho_saida_png,
        caminho_pdf=caminho_saida_pdf,
    )
    sha_png = calcular_sha256(caminho_saida_png)
    sha_pdf = calcular_sha256(caminho_saida_pdf)

    # 7. Metadados de proveniência
    import geopandas as gpd
    import matplotlib
    import pyproj
    import shapely

    versoes = {
        "pyproj": str(pyproj.__version__),
        "shapely": str(shapely.__version__),
        "geopandas": str(gpd.__version__),
        "matplotlib": str(matplotlib.__version__),
    }

    commit = obter_git_commit()

    constantes = {
        "margem_graus": MARGEM_GRAUS,
        "crs_metrico": CRS_METRICO,
        "area_min_sigla_km2": AREA_MIN_SIGLA_KM2,
        "escala_km": ESCALA_KM,
        "largura_cm": LARGURA_CM,
        "brs_alvo": list(BRS_ALVO),
        "l_min_rotulo_km": L_MIN_ROTULO_KM,
        "fraccoes_rotulo": list(FRACCOES_ROTULO),
        "largura_char_rotulo_m": LARGURA_CHAR_ROTULO_M,
        "altura_rotulo_m": ALTURA_ROTULO_M,
        "raio_posto_m": RAIO_POSTO_M,
        "folga_rotulo_m": FOLGA_ROTULO_M,
        "caixa_final": {
            "lon_min": round(caixa.lon_min, 6),
            "lat_min": round(caixa.lat_min, 6),
            "lon_max": round(caixa.lon_max, 6),
            "lat_max": round(caixa.lat_max, 6),
        },
        "quadro_bounds_5880": {
            "x_min": round(x_min, 3),
            "y_min": round(y_min, 3),
            "x_max": round(x_max, 3),
            "y_max": round(y_max, 3),
        },
    }

    entradas_postos = {
        "kriging_benchmark_limpo_2025": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": calcular_sha256(caminho_benchmark),
            "commit": commit,
        },
        "pnct_postos_casamento": {
            "caminho": caminho_relativo_ao_repo(caminho_casamento),
            "sha256": calcular_sha256(caminho_casamento),
            "commit": commit,
        },
    }

    entradas_rodovias = {
        "dnit_snv_corredores": {
            "caminho": caminho_relativo_ao_repo(caminho_snv),
            "sha256": calcular_sha256(caminho_snv),
            "commit": commit,
        },
        "mapa_area_estudo_postos": {
            "caminho": caminho_relativo_ao_repo(p_postos),
            "sha256": sha_postos,
            "commit": commit,
        },
    }

    entradas_grafico = {
        "mapa_area_estudo_postos": {
            "caminho": caminho_relativo_ao_repo(p_postos),
            "sha256": sha_postos,
            "commit": commit,
        },
        "dnit_snv_corredores": {
            "caminho": caminho_relativo_ao_repo(caminho_snv),
            "sha256": calcular_sha256(caminho_snv),
            "commit": commit,
        },
    }

    fontes = {
        "dnit_snv": {
            "caminho": caminho_relativo_ao_repo(caminho_snv),
            "sha256": calcular_sha256(caminho_snv),
            "url": fonte_url,
            "data_acesso": fonte_data_acesso,
        },
        "geobr_uf": {
            "caminho": caminho_relativo_ao_repo(dir_states),
            "fonte": "IBGE via IPEA/geobr (GPKG legacy, state 2019 simplified)",
        },
        "benchmark": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": calcular_sha256(caminho_benchmark),
        },
    }

    def obter_timestamp(prov_path: pathlib.Path, sha_esperado: str) -> str:
        if prov_path.exists():
            try:
                prev = json.loads(prov_path.read_text(encoding="utf-8"))
                if (
                    prev.get("sha256") == sha_esperado
                    or prev.get("csv_sha256") == sha_esperado
                    or (prev.get("grafico", {}).get("sha256") == sha_esperado)
                ) and prev.get("gerado_em"):
                    return str(prev["gerado_em"])
            except Exception:
                pass
        return datetime.now(timezone.utc).isoformat()

    # Prov postos
    p_prov_postos = p_postos.with_suffix(".prov.json")
    t_postos = obter_timestamp(p_prov_postos, sha_postos)
    dados_prov_postos = prov_resultado(
        caminho_csv=p_postos,
        sha256_csv=sha_postos,
        n_linhas=len(linhas_postos),
        entradas=entradas_postos,
        constantes=constantes,
        versoes=versoes,
        commit=commit,
        gerado_em=t_postos,
    )
    p_prov_postos.write_text(json.dumps(dados_prov_postos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Prov rodovias
    p_prov_rodovias = p_rodovias.with_suffix(".prov.json")
    t_rodovias = obter_timestamp(p_prov_rodovias, sha_rodovias)
    dados_prov_rodovias = prov_resultado(
        caminho_csv=p_rodovias,
        sha256_csv=sha_rodovias,
        n_linhas=len(linhas_rodovias),
        entradas=entradas_rodovias,
        constantes=constantes,
        versoes=versoes,
        commit=commit,
        gerado_em=t_rodovias,
    )
    p_prov_rodovias.write_text(json.dumps(dados_prov_rodovias, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Prov figura
    p_png = pathlib.Path(caminho_saida_png)
    p_pdf = pathlib.Path(caminho_saida_pdf)
    p_prov_grafico = p_png.with_suffix(".prov.json")
    t_grafico = obter_timestamp(p_prov_grafico, sha_png)

    n_cont = sum(1 for p in postos if p["tipo"] == "continuo")
    n_cob = sum(1 for p in postos if p["tipo"] == "cobertura")
    recorte = (
        f"Brasil: 10 corredores federais (BR-050, 101, 116, 135, 153, 158, 163, 364, 376, 381), "
        f"caixa lon [{caixa.lon_min:.2f}, {caixa.lon_max:.2f}], lat [{caixa.lat_min:.2f}, {caixa.lat_max:.2f}], "
        f"{CRS_METRICO}"
    )
    alt_sugerido = (
        f"Mapa da área de estudo cobrindo os 10 corredores rodoviários federais e {len(postos)} "
        f"postos de contagem do PNCT ({n_cont} contínuos e {n_cob} de cobertura)."
    )

    dados_prov_grafico = prov_grafico(
        arquivo_origem={"caminho": str(p_postos), "sha256": sha_postos},
        grafico={"arquivo": str(p_png), "sha256": sha_png},
        grafico_pdf={"arquivo": str(p_pdf), "sha256": sha_pdf},
        postos=postos,
        recorte=recorte,
        alt_sugerido=alt_sugerido,
        fonte_url=fonte_url,
        fonte_data_acesso=fonte_data_acesso,
        fontes=fontes,
        entradas=entradas_grafico,
        gerado_em=t_grafico,
    )
    p_prov_grafico.write_text(json.dumps(dados_prov_grafico, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da CLI."""
    parser = argparse.ArgumentParser(description="Gera o mapa da área de estudo e malha rodoviária (PNCT 2025).")
    parser.add_argument("--benchmark", type=pathlib.Path, default=DEFAULT_BENCHMARK_CSV, help="CSV de benchmark do kriging")
    parser.add_argument("--casamento", type=pathlib.Path, default=DEFAULT_CASAMENTO_CSV, help="CSV de casamento dos postos")
    parser.add_argument("--snv", type=pathlib.Path, default=DEFAULT_SNV_GEOJSON, help="GeoJSON do SNV das 10 BRs")
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST_GEO, help="manifest.json de geo-referencia")
    parser.add_argument("--states-dir", type=pathlib.Path, default=ROOT / "raw" / "geo-referencia" / "states2019", help="Diretório dos GPKGs de UFs")
    parser.add_argument("--saida-postos", type=pathlib.Path, default=None, help="CSV de postos de saída")
    parser.add_argument("--saida-rodovias", type=pathlib.Path, default=None, help="CSV de rodovias de saída")
    parser.add_argument("--saida-png", type=pathlib.Path, default=None, help="Figura PNG de saída")
    parser.add_argument("--saida-pdf", type=pathlib.Path, default=None, help="Figura PDF de saída")

    args = parser.parse_args(argv)
    executar(
        caminho_benchmark=args.benchmark,
        caminho_casamento=args.casamento,
        caminho_snv=args.snv,
        caminho_manifest=args.manifest,
        dir_states=args.states_dir,
        caminho_saida_postos=args.saida_postos,
        caminho_saida_rodovias=args.saida_rodovias,
        caminho_saida_png=args.saida_png,
        caminho_saida_pdf=args.saida_pdf,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
