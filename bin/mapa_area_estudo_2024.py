"""Mapa da área de estudo e malha rodoviária consolidada (PNCT 2024).

Gera a Figura 1 do manuscrito da Revista Transportes (ANPET), item R4-03
do parecer 05: recorte principal do ano-base 2024 com 60 postos contínuos
e malha consolidada dos 10 corredores federais (SNV 202507A deduplicado).

Topo stdlib-only. Dependências geoespaciais e cartográficas (geopandas,
shapely, pyproj, matplotlib) são importadas de forma lazy no escopo das
funções correspondentes.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import csv
from datetime import datetime, timezone
import json
import math
import pathlib
import tempfile
from typing import Any

from bin import pnct_cl_dnit_mapa as cld
from bin import pnct_pracas_contexto
from bin.leitura_grafico import (
    fmt_br as lg_fmt_br,
    gravar_leitura,
    item,
    ler_csv,
)
from bin.pnct_caminhos import (
    brs_alvo as pnct_brs_alvo,
    eh_cl_dnit,
    eh_malha_nacional,
    filtrar_malha,
    graficos_dir as pnct_graficos_dir,
    linhagem as pnct_linhagem,
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)
from bin.mapa_area_estudo_2025 import (
    AREA_MIN_SIGLA_KM2,
    BRS_ALVO,
    CRS_METRICO,
    DEFAULT_FONTE_DATA_ACESSO_SNV,
    DEFAULT_FONTE_URL_SNV,
    ESCALA_KM,
    FOLGA_ROTULO_M,
    FRACCOES_ROTULO,
    L_MIN_ROTULO_KM,
    LARGURA_CM,
    MARGEM_GRAUS,
    RAIO_POSTO_M,
    RESERVADA_X_MIN_FRAC,
    RESERVADA_Y_MAX_FRAC,
    Caixa,
    Retangulo,
    _area_inter,
    _expande,
    _penalidade,
    _toca_posto,
    area_reservada,
    caixa_com_margem,
    caixa_rotulo,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_manifest_geo,
    escolher_posicao_rotulo,
    obter_git_commit,
    prov_resultado,
)


ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PNCT_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda"
DEFAULT_RESULTADOS_DIR: pathlib.Path = DEFAULT_PNCT_DIR / "resultados"
DEFAULT_GRAFICOS_DIR: pathlib.Path = DEFAULT_PNCT_DIR / "graficos"

DEFAULT_BENCHMARK_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_justo.csv"
DEFAULT_CASAMENTO_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "pnct_postos_casamento.csv"
DEFAULT_FUNIL_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_justo_funil.csv"
DEFAULT_DIAGNOSTICO_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "snv_corredores_diagnostico.csv"

DEFAULT_SNV_GEOJSON: pathlib.Path = ROOT / "raw" / "geo-referencia" / "dnit_snv_corredores_202507a.geojson"
DEFAULT_MANIFEST_GEO: pathlib.Path = ROOT / "raw" / "geo-referencia" / "manifest.json"
DEFAULT_DIR_STATES: pathlib.Path = ROOT / "raw" / "geo-referencia" / "states2019"

DEFAULT_SAIDA_POSTOS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "mapa_area_estudo_2024_postos.csv"
DEFAULT_SAIDA_RODOVIAS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "mapa_area_estudo_2024_rodovias.csv"
DEFAULT_SAIDA_PNG: pathlib.Path = DEFAULT_GRAFICOS_DIR / "mapa_area_estudo_2024.png"
DEFAULT_SAIDA_PDF: pathlib.Path = DEFAULT_GRAFICOS_DIR / "mapa_area_estudo_2024.pdf"

N_POSTOS_ESPERADOS: int = 60

# Linhagem cl_dnit: estilo dos pontos de contagem de treino por fonte (rótulo, marcador, cor).
# Nenhum usa o círculo vermelho dos alvos nem o triângulo azul das praças de contexto.
ESTILO_TREINO: dict[str, tuple[str, str, str]] = {
    "pnct_continua": ("PNCT contínua", "s", "#fdae61"),
    "pnct_cobertura": ("PNCT cobertura", "D", "#ffffbf"),
    "antt": ("praça ANTT", "P", "#abdda4"),
    "artesp": ("praça ARTESP", "X", "#b2abd2"),
}

# Linhagem cl_dnit: cores, estilo de malha por classe e marcadores C/D (Decisão 7).
COR_DIVISA_UF: str = "#c8c7c0"
ABA_VMDA_2024: str = "SNV202401A"
ORDEM_DESENHO_CLASSES: tuple[str, ...] = (
    "demais",
    "simulado",
    "referencial_geh_a",
    "referencial_geh_b",
    "referencial_geh_c",
    "referencial_geh_d",
)
ESTILO_CLASSES_MALHA: dict[str, dict[str, Any]] = {
    "demais": {"color": "#b4b4b4", "linewidth": 0.5, "linestyle": "--", "zorder": 2.6},
    "simulado": {"color": "#404040", "linewidth": 0.8, "linestyle": "-", "zorder": 3.0},
    "referencial_geh_a": {"color": "#6baed6", "linewidth": 1.5, "linestyle": "-", "zorder": 3.5},
    "referencial_geh_b": {"color": "#3182bd", "linewidth": 1.5, "linestyle": "-", "zorder": 3.5},
    "referencial_geh_c": {"color": "#08519c", "linewidth": 1.5, "linestyle": "-", "zorder": 3.5},
    "referencial_geh_d": {"color": "#08306b", "linewidth": 1.5, "linestyle": "-", "zorder": 3.5},
}
MARCADOR_GEH: dict[str, dict[str, Any]] = {
    "C": {"marker": "^", "color": "#08519c", "s": 42, "edgecolor": "white", "linewidth": 0.6, "zorder": 7.0},
    "D": {"marker": "v", "color": "#08306b", "s": 42, "edgecolor": "white", "linewidth": 0.6, "zorder": 7.0},
}

# Mapa de localização (inset) no canto inferior esquerdo, em fração do eixo: lá não há malha
# (oceano/Bolívia/Paraguai); no canto inferior direito ele cobria RJ/ES.
INSET_X0: float = 0.02
INSET_Y0: float = 0.03
INSET_W: float = 0.23
INSET_H: float = 0.24
# Sem o inset, o canto inferior direito só guarda a escala e a seta de norte (mesmas medidas do
# desenho): 150 km de folga da borda, escala de ESCALA_KM, seta até ~570 km acima do fundo.
RESERVADA_FOLGA_X_M: float = 175_000.0
RESERVADA_ALTURA_M: float = 600_000.0

COLUNAS_CSV_POSTOS: tuple[str, ...] = (
    "ano_base",
    "recorte",
    "id_posto",
    "id_pnct",
    "br",
    "br_ficha",
    "uf",
    "lon",
    "lat",
)

COLUNAS_CSV_RODOVIAS: tuple[str, ...] = (
    "br",
    "n_feicoes_brutas",
    "n_feicoes_consolidadas",
    "extensao_km_consolidada",
    "extensao_km_no_quadro",
    "n_postos",
    "n_rotulos",
    "n_rotulos_com_sobreposicao",
    "rotulos",
)

COLUNAS_CSV_LEITURA: tuple[str, ...] = (
    "nivel",
    "br",
    "uf",
    "fonte",
    "km",
    "n_postos",
    "n_treino",
)

SCRIPT: str = "bin/mapa_area_estudo_2024.py"

IDIOMA_PADRAO: str = "pt"
IDIOMAS_VALIDOS: tuple[str, ...] = ("pt", "en")

ROTULOS: dict[str, dict[str, str]] = {
    "pt": {
        "escala": "{km} km",
        "norte": "N",
        "treino_pnct_continua": "PNCT contínua",
        "treino_pnct_cobertura": "PNCT cobertura",
        "treino_antt": "praça ANTT",
        "treino_artesp": "praça ARTESP",
        "leg_treino": "Ponto de contagem usado no treino: {rotulo} (n = {n})",
        "leg_alvo_cl": "Posto do PNCT (alvo), recorte principal 2024 (n = {n})",
        "leg_alvo_snv": "Posto de contagem contínua do PNCT, recorte principal 2024 (n = {n})",
        "leg_pontos_titulo": "Pontos",
        "leg_malha_titulo": "Malha dos 10 corredores (rede VGeo do DNIT 2024, sem conectores)",
        "leg_malha_subtitulo": "Links Referencial, faixa GEH publicada pelo DNIT (VMDa 2024)",
        "classe_referencial_geh_a": f"a) GEH A ({cld.LIMITES_GEH['A']})",
        "classe_referencial_geh_b": f"b) GEH B ({cld.LIMITES_GEH['B']})",
        "classe_referencial_geh_c": f"c) GEH C ({cld.LIMITES_GEH['C']})",
        "classe_referencial_geh_d": f"d) GEH D ({cld.LIMITES_GEH['D']})",
        "classe_simulado": 'Links simulados (classifica "-")',
        "classe_demais": "Demais links (não simulável, não pavimentada, travessia)",
        "leg_classe_fmt": "{rotulo}: n = {n}; {km} km",
        "leg_malha_snv": "Malha consolidada dos 10 corredores federais (SNV 202507A, {km} km)",
        "nota_fontes_cl": (
            "Fontes: DNIT (rede VGeo e PNCT/VMDa 2024), ANTT, ARTESP, IBGE (geobr 2019); "
            "faixa GEH: planilha VMDa 2024 do DNIT (aba SNV202401A).\n"
            "Projeção: Policônica / SIRGAS 2000 (EPSG:5880). Trechos fora do quadro omitidos."
        ),
        "nota_fontes_snv": (
            "Fontes: DNIT (SNV 202507A; PNCT/VMDa 2024), IBGE (geobr 2019).\n"
            "Projeção: Policônica / SIRGAS 2000 (EPSG:5880). Trechos fora do quadro omitidos."
        ),
        "alt_sugerido_cl": (
            "Mapa da área de estudo cobrindo os 10 corredores rodoviários da rede VGeo do DNIT "
            "({km_total} km; {n_total} links sem conectores), "
            "classificados em links Referencial por faixa GEH publicada pelo DNIT "
            "(A: {n_a}, B: {n_b}, C: {n_c} com marcador triangular, D: {n_d} com marcador triangular invertido), "
            "links simulados ({n_sim}) e demais links em cinza neutro ({n_demais}), "
            "além dos {n_postos} postos-alvo do PNCT e {n_treino} pontos de contagem usados no treino."
        ),
        "alt_sugerido_snv": (
            "Mapa da área de estudo cobrindo os 10 corredores rodoviários federais "
            "(SNV 202507A consolidado, {km_total} km) e {n_postos} postos de contagem contínua "
            "do PNCT no recorte principal de 2024."
        ),
    },
    "en": {
        "escala": "{km} km",
        "norte": "N",
        "treino_pnct_continua": "PNCT continuous",
        "treino_pnct_cobertura": "PNCT coverage",
        "treino_antt": "ANTT toll plaza",
        "treino_artesp": "ARTESP toll plaza",
        "leg_treino": "Count point used in training: {rotulo} (n = {n})",
        "leg_alvo_cl": "PNCT target station, 2024 main subset (n = {n})",
        "leg_alvo_snv": "PNCT continuous count station, 2024 main subset (n = {n})",
        "leg_pontos_titulo": "Points",
        "leg_malha_titulo": "10-corridor network (DNIT VGeo 2024, excluding connectors)",
        "leg_malha_subtitulo": "Reference links, DNIT published GEH band (AADT 2024)",
        "classe_referencial_geh_a": f"a) GEH A ({cld.LIMITES_GEH['A']})",
        "classe_referencial_geh_b": f"b) GEH B ({cld.LIMITES_GEH['B']})",
        "classe_referencial_geh_c": f"c) GEH C ({cld.LIMITES_GEH['C']})",
        "classe_referencial_geh_d": f"d) GEH D ({cld.LIMITES_GEH['D']})",
        "classe_simulado": 'Simulated links (VGeo class "-")',
        "classe_demais": "Other links (non-simulatable, unpaved, crossing)",
        "leg_classe_fmt": "{rotulo}: n = {n}; {km} km",
        "leg_malha_snv": "Consolidated network of the 10 federal corridors (SNV 202507A, {km} km)",
        "nota_fontes_cl": (
            "Sources: DNIT (VGeo network and PNCT/AADT 2024), ANTT, ARTESP, IBGE (geobr 2019); "
            "GEH band: DNIT 2024 AADT spreadsheet (sheet SNV202401A).\n"
            "Projection: Polyconic / SIRGAS 2000 (EPSG:5880). Segments outside the frame omitted."
        ),
        "nota_fontes_snv": (
            "Sources: DNIT (SNV 202507A; PNCT/AADT 2024), IBGE (geobr 2019).\n"
            "Projection: Polyconic / SIRGAS 2000 (EPSG:5880). Segments outside the frame omitted."
        ),
        "alt_sugerido_cl": (
            "Study area map covering the 10 highway corridors of the DNIT VGeo network "
            "({km_total} km; {n_total} links excluding connectors), "
            "classified into reference links by DNIT published GEH band "
            "(A: {n_a}, B: {n_b}, C: {n_c} with upward triangle marker, D: {n_d} with downward triangle marker), "
            "simulated links ({n_sim}), and other links in neutral gray ({n_demais}), "
            "along with the {n_postos} PNCT target stations and {n_treino} count points used in training."
        ),
        "alt_sugerido_snv": (
            "Study area map covering the 10 federal highway corridors "
            "(consolidated SNV 202507A, {km_total} km) and {n_postos} PNCT continuous count stations "
            "in the 2024 main subset."
        ),
    },
}



# ---------------------------------------------------------------------------
# Núcleo puro (Decisões 2, 6, 7)
# ---------------------------------------------------------------------------

def conferir_provs_insumos(
    caminho_bench: pathlib.Path | str,
    caminho_funil: pathlib.Path | str,
    caminho_casamento: pathlib.Path | str,
    caminho_diagnostico: pathlib.Path | str,
) -> None:
    """Confere os hashes SHA-256 dos 4 CSVs de entrada contra os respectivos .prov.json (Decisão 2)."""
    for p_str in (caminho_bench, caminho_funil, caminho_casamento, caminho_diagnostico):
        p = pathlib.Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Arquivo de entrada não encontrado: {p}")
        prov_path = p.with_suffix(".prov.json")
        if not prov_path.exists():
            raise FileNotFoundError(f"Arquivo .prov.json não encontrado para {p}")
        with open(prov_path, encoding="utf-8") as f:
            prov = json.load(f)
        sha_esperado = prov.get("csv_sha256") or prov.get("sha256")
        if not sha_esperado:
            raise ValueError(f"Campo csv_sha256 ausente no .prov.json de {p.name}")
        sha_calc = calcular_sha256(p)
        if sha_calc != sha_esperado:
            raise ValueError(
                f"SHA-256 de {p.name} ({sha_calc}) diverge do esperado no .prov.json ({sha_esperado})"
            )


def selecionar_postos_2024(
    linhas_benchmark: Sequence[dict[str, Any]],
    linhas_casamento: Sequence[dict[str, Any]],
    linhas_funil: Sequence[dict[str, Any]] | None = None,
    n_postos_esperados: int | None = None,
) -> list[dict[str, str]]:
    """Seleciona e harmoniza os postos contínuos do PNCT 2024 (Decisão 2).

    Regras:
    - Filtra kriging_benchmark_justo.csv por ano_base='2024', recorte='principal_ge240',
      esquema='loocv', tipo='continua'.
    - Exatamente n_postos_esperados e id_pnct distintos.
    - Mesmo conjunto de id_posto que o esquema='bloco_corredor' no mesmo filtro.
    - Validação de BR: zfill(3) dentro das 10 BRs permitidas, e todas as 10 presentes.
    - Batimento com kriging_benchmark_justo_funil.csv (linha ano_base=2024, etapa=ramo_principal_ge240).
    - Coordenadas de pnct_postos_casamento.csv exclusivamente da linha ano_camada='2024'
      de cada id_posto (sem fallback para 2025). id_pnct do casamento igual ao do benchmark.
    - br vem do benchmark; br_ficha da ficha no casamento (auditável).
    - Ordenação final por (int(br), int(id_pnct)).
    """
    if n_postos_esperados is None:
        n_postos_esperados = n_postos_funil("2024", "ramo_principal_ge240")

    # 1. Filtra postos do benchmark sob esquema loocv
    loocv = [
        r for r in linhas_benchmark
        if str(r.get("ano_base", "")).strip() == "2024"
        and str(r.get("recorte", "")).strip() == "principal_ge240"
        and str(r.get("esquema", "")).strip() == "loocv"
        and str(r.get("tipo", "")).strip() == "continua"
    ]

    if len(loocv) != n_postos_esperados:
        raise ValueError(
            f"Contagem incorreta de postos loocv em 2024: obtido {len(loocv)}, esperado {n_postos_esperados}"
        )

    ids_loocv = [str(r.get("id_posto", "")).strip() for r in loocv]
    if len(set(ids_loocv)) != n_postos_esperados:
        raise ValueError("id_posto duplicado no benchmark loocv 2024")

    ids_pnct_loocv = [str(r.get("id_pnct", "")).strip() for r in loocv]
    if len(set(ids_pnct_loocv)) != n_postos_esperados:
        raise ValueError("id_pnct duplicado no benchmark loocv 2024")

    # 2. Confere com esquema bloco_corredor
    bloco = [
        r for r in linhas_benchmark
        if str(r.get("ano_base", "")).strip() == "2024"
        and str(r.get("recorte", "")).strip() == "principal_ge240"
        and str(r.get("esquema", "")).strip() == "bloco_corredor"
        and str(r.get("tipo", "")).strip() == "continua"
    ]
    ids_bloco = set(str(r.get("id_posto", "")).strip() for r in bloco)
    if set(ids_loocv) != ids_bloco:
        raise ValueError("Conjuntos de id_posto diferem entre esquemas loocv e bloco_corredor")

    # 3. Confere BRs presentes
    brs_encontradas: set[str] = set()
    for r in loocv:
        br_val = str(r.get("br", "")).strip().zfill(3)
        if br_val not in BRS_ALVO:
            raise ValueError(f"Posto com br={br_val!r} fora das 10 BRs permitidas: {BRS_ALVO}")
        brs_encontradas.add(br_val)
    if brs_encontradas != set(BRS_ALVO):
        raise ValueError(
            f"Conjunto de BRs no benchmark ({sorted(brs_encontradas)}) diverge das 10 esperadas ({sorted(BRS_ALVO)})"
        )

    # 4. Batimento com funil (se fornecido)
    if linhas_funil is not None:
        linha_funil = next(
            (
                r for r in linhas_funil
                if str(r.get("ano_base", "")).strip() == "2024"
                and str(r.get("etapa", "")).strip() == "ramo_principal_ge240"
            ),
            None,
        )
        if not linha_funil:
            raise ValueError("Linha ano_base=2024, etapa=ramo_principal_ge240 não encontrada no funil")
        if int(linha_funil["n_postos"]) != n_postos_esperados:
            raise ValueError(f"Funil n_postos ({linha_funil['n_postos']}) != {n_postos_esperados}")
        if int(linha_funil["n_links"]) != n_postos_esperados:
            raise ValueError(f"Funil n_links ({linha_funil['n_links']}) != {n_postos_esperados}")
        if int(linha_funil["n_br"]) != len(BRS_ALVO):
            raise ValueError(f"Funil n_br ({linha_funil['n_br']}) != {len(BRS_ALVO)}")

    # 5. Mapa de casamento exclusivo ano_camada=2024
    cas_2024: dict[str, dict[str, Any]] = {}
    for r in linhas_casamento:
        if str(r.get("ano_camada", "")).strip() == "2024":
            pid = str(r.get("id_posto", "")).strip()
            if pid:
                cas_2024[pid] = r

    postos_selecionados: list[dict[str, str]] = []
    for r in loocv:
        pid = str(r.get("id_posto", "")).strip()
        if pid not in cas_2024:
            raise ValueError(f"Posto {pid} não possui registro ano_camada=2024 em linhas_casamento")

        cas = cas_2024[pid]
        id_pnct_bench = str(r.get("id_pnct", "")).strip()
        id_pnct_cas = str(cas.get("id_pnct", "")).strip()
        if id_pnct_bench != id_pnct_cas:
            raise ValueError(
                f"id_pnct diverge entre benchmark ({id_pnct_bench}) e casamento ({id_pnct_cas}) para posto {pid}"
            )

        lon_raw = cas.get("lon")
        lat_raw = cas.get("lat")
        if lon_raw is None or lat_raw is None or str(lon_raw).strip() == "" or str(lat_raw).strip() == "":
            raise ValueError(f"Posto {pid} sem coordenada no casamento 2024")
        try:
            lon_val = float(lon_raw)
            lat_val = float(lat_raw)
            if math.isnan(lon_val) or math.isnan(lat_val):
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(f"Posto {pid} com coordenada inválida: lon={lon_raw}, lat={lat_raw}")

        br_bench = str(r.get("br", "")).strip().zfill(3)
        br_ficha = str(cas.get("br", "")).strip()
        uf = str(r.get("uf", "")).strip()

        postos_selecionados.append({
            "ano_base": "2024",
            "recorte": "principal_ge240",
            "id_posto": pid,
            "id_pnct": id_pnct_bench,
            "br": br_bench,
            "br_ficha": br_ficha,
            "uf": uf,
            "lon": f"{lon_val:.6f}",
            "lat": f"{lat_val:.6f}",
        })

    # 6. Ordenação numérica por (int(br), int(id_pnct))
    postos_selecionados.sort(key=lambda p: (int(p["br"]), int(p["id_pnct"])))
    return postos_selecionados


def validar_malha_contra_diagnostico(
    caminho_diagnostico: pathlib.Path | str,
    n_feicoes_brutas: int,
    n_feicoes_mantidas: int,
    extensao_mantidas_km: float,
) -> None:
    """Valida as métricas da malha deduplicada contra a linha primaria=1 do diagnóstico (Decisão 3)."""
    p_diag = pathlib.Path(caminho_diagnostico)
    with open(p_diag, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        linha_primaria = next((r for r in reader if str(r.get("primaria", "")).strip() == "1"), None)
    if not linha_primaria:
        raise ValueError("Linha primaria=1 não encontrada em snv_corredores_diagnostico.csv")

    esp_brutas = int(linha_primaria["n_feicoes"])
    esp_removidas = int(linha_primaria["n_removidas_superposicao"])
    esp_mantidas = esp_brutas - esp_removidas
    esp_ext_km = float(linha_primaria["extensao_dedup_km"])

    if n_feicoes_brutas != esp_brutas:
        raise ValueError(f"n_feicoes brutas ({n_feicoes_brutas}) != esperado ({esp_brutas})")
    removidas = n_feicoes_brutas - n_feicoes_mantidas
    if removidas != esp_removidas:
        raise ValueError(f"n_removidas_superposicao ({removidas}) != esperado ({esp_removidas})")
    if abs(extensao_mantidas_km - esp_ext_km) > 0.001:
        raise ValueError(
            f"extensao_dedup_km ({extensao_mantidas_km:.4f}) diverge de {esp_ext_km:.4f} por mais de 0.001 km"
        )


def area_reservada_2024(quadro: Retangulo) -> Retangulo:
    """Retângulo do canto inferior direito que abriga só a escala e a seta de norte (em metros)."""
    x_min, y_min, x_max, _ = quadro
    return (x_max - ESCALA_KM * 1000.0 - RESERVADA_FOLGA_X_M, y_min, x_max, y_min + RESERVADA_ALTURA_M)


def calcular_quadro_5880(caixa: Caixa) -> tuple[float, float, float, float]:
    """Calcula os limites projetados (x_min, y_min, x_max, y_max) do quadro em EPSG:5880."""
    import geopandas as gpd
    from shapely.geometry import box

    geom_box_4674 = box(caixa.lon_min, caixa.lat_min, caixa.lon_max, caixa.lat_max)
    quadro_geom_5880 = gpd.GeoSeries([geom_box_4674], crs="EPSG:4674").to_crs(CRS_METRICO).iloc[0]
    return tuple(float(v) for v in quadro_geom_5880.bounds)


def carregar_estados(dir_states: pathlib.Path | str = DEFAULT_DIR_STATES) -> Any:
    """Carrega os estados do Brasil a partir dos geopackages e converte para CRS_METRICO."""
    import geopandas as gpd
    import pandas as pd

    p_states = pathlib.Path(dir_states)
    return gpd.GeoDataFrame(
        pd.concat([gpd.read_file(f) for f in sorted(p_states.glob("*.gpkg"))], ignore_index=True),
        crs="EPSG:4674",
    ).to_crs(CRS_METRICO)


def desenhar_escala(
    ax: Any,
    x_max: float,
    y_min: float,
    escala_km: float = ESCALA_KM,
    zorder: float = 6,
    idioma: str = IDIOMA_PADRAO,
) -> tuple[float, float]:
    """Desenha a escala gráfica de 500 km no canto inferior direito e retorna (x_cen, y_esc)."""
    _validar_idioma(idioma)
    escala_len = escala_km * 1000.0
    x_esc = x_max - escala_len - 150_000
    y_esc = y_min + 150_000
    x_cen = x_esc + escala_len / 2.0
    ax.plot([x_esc, x_esc + escala_len], [y_esc, y_esc], color="#222222", linewidth=2.0, zorder=zorder)
    ax.plot([x_esc, x_esc], [y_esc - 25_000, y_esc + 25_000], color="#222222", linewidth=1.2, zorder=zorder)
    ax.plot([x_esc + escala_len, x_esc + escala_len], [y_esc - 25_000, y_esc + 25_000], color="#222222", linewidth=1.2, zorder=zorder)
    rot_escala = ROTULOS[idioma]["escala"].format(km=formatar_km(escala_km, idioma))
    ax.text(x_cen, y_esc + 35_000, rot_escala, ha="center", va="bottom", fontsize=8, color="#222222", zorder=zorder)
    return x_cen, y_esc


def desenhar_norte(
    ax: Any,
    x_cen: float,
    y_esc: float,
    zorder: float = 6,
    idioma: str = IDIOMA_PADRAO,
) -> None:
    """Desenha a seta de norte alinhada ao centro da escala gráfica."""
    from matplotlib.patches import Polygon as PoligonoPlt

    _validar_idioma(idioma)
    y_base = y_esc + 150_000
    y_ponta = y_base + 170_000
    ax.add_patch(PoligonoPlt(
        [(x_cen, y_ponta), (x_cen - 45_000, y_base), (x_cen + 45_000, y_base)],
        closed=True,
        facecolor="#222222",
        edgecolor="#222222",
        linewidth=0.8,
        zorder=zorder,
    ))
    ax.text(x_cen, y_ponta + 25_000, ROTULOS[idioma]["norte"], ha="center", va="bottom", fontsize=8, fontweight="bold", color="#222222", zorder=zorder)


def desenhar_inset(
    ax: Any,
    estados_raw: Any,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    x0: float = INSET_X0,
    y0: float = INSET_Y0,
    w: float = INSET_W,
    h: float = INSET_H,
    zorder: float = 6,
    idioma: str = IDIOMA_PADRAO,
) -> Any:
    """Desenha o mapa de localização (inset) do Brasil com retângulo da área de estudo."""
    from matplotlib.patches import Rectangle

    _validar_idioma(idioma)
    inset = ax.inset_axes([x0, y0, w, h])
    estados_raw.plot(ax=inset, facecolor="#e6e6e2", edgecolor="#bdbdb5", linewidth=0.2)
    inset.add_patch(Rectangle(
        (x_min, y_min),
        x_max - x_min,
        y_max - y_min,
        facecolor="none",
        edgecolor="#7f0000",
        linewidth=0.8,
        zorder=5,
    ))
    inset.set_axis_off()
    inset.add_patch(Rectangle(
        (0, 0),
        1,
        1,
        transform=inset.transAxes,
        facecolor="white",
        edgecolor="#888888",
        linewidth=0.5,
        zorder=-1,
        clip_on=False,
    ))
    inset.set_zorder(zorder)
    return inset


PASSO_REFINO_M: float = 20_000.0
RAIO_MAX_REFINO_M: float = 400_000.0
MARGEM_ENTRE_ROTULOS_M: float = 25_000.0


def refinar_posicao_rotulo(
    candidatos: Sequence[tuple[float, float]],
    texto: str,
    postos: Sequence[tuple[float, float]],
    caixas_ocupadas: Sequence[Retangulo],
    quadro: Retangulo,
    reservada: Retangulo,
) -> tuple[float, float] | None:
    """Procura, em anéis crescentes (8 direções) ao redor de cada candidato, o ponto mais próximo
    da linha onde o rótulo não sobrepõe nada. Determinístico: raio crescente, depois ordem dos
    candidatos, depois ordem das direções. Devolve None se nada servir até RAIO_MAX_REFINO_M.

    É a segunda tentativa de `escolher_posicao_rotulo`, que só testa deslocamentos de uma
    caixa e cai no "menos pior" onde o corredor é denso em postos e praças.
    """
    direcoes = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
    r = PASSO_REFINO_M
    while r <= RAIO_MAX_REFINO_M:
        for cx, cy in candidatos:
            for ux, uy in direcoes:
                norma = math.hypot(ux, uy)
                pos = (cx + r * ux / norma, cy + r * uy / norma)
                if not rotulo_tem_sobreposicao(pos, texto, postos, caixas_ocupadas, quadro, reservada):
                    return pos
        r += PASSO_REFINO_M
    return None


def _validar_idioma(idioma: str) -> None:
    if idioma not in IDIOMAS_VALIDOS:
        raise ValueError(f"idioma inválido: {idioma}; esperado um de {IDIOMAS_VALIDOS}")


def formatar_km_ptbr(km: float) -> str:
    """Formata quilometragem em pt-BR (ponto de milhar, sem casas): 32082.556 -> '32.083'."""
    return f"{km:,.0f}".replace(",", ".")


def formatar_int_ptbr(n: int) -> str:
    """Formata inteiro em pt-BR (ponto de milhar): 1278 -> '1.278'."""
    return f"{n:,}".replace(",", ".")


def formatar_km(km: float, idioma: str = IDIOMA_PADRAO) -> str:
    """Formata quilometragem conforme o idioma (pt-BR ou en-US, sem casas decimais)."""
    _validar_idioma(idioma)
    if idioma == "pt":
        return formatar_km_ptbr(km)
    return f"{km:,.0f}"


def formatar_int(n: int, idioma: str = IDIOMA_PADRAO) -> str:
    """Formata inteiro conforme o idioma (pt-BR ou en-US)."""
    _validar_idioma(idioma)
    if idioma == "pt":
        return formatar_int_ptbr(n)
    return f"{n:,}"


def _escrever_csv_dict(
    caminho: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[Mapping[str, Any]],
) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(colunas), lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas)


def comparar_csv_em_tmp(
    caminho_versionado: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[Mapping[str, Any]],
) -> str:
    """Decisão 9: grava CSV recalculado em diretório temporário e compara byte a byte com o versionado."""
    if not caminho_versionado.exists():
        raise ValueError(f"Modo en: CSV versionado ausente em {caminho_versionado}")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = pathlib.Path(tmpdir) / caminho_versionado.name
        _escrever_csv_dict(tmp_csv, colunas, linhas)
        if tmp_csv.read_bytes() != caminho_versionado.read_bytes():
            raise ValueError(
                f"Modo en: CSV recalculado difere byte a byte do versionado {caminho_versionado}"
            )
    return calcular_sha256(caminho_versionado)


def luminancia_wcag(cor_hex: str) -> float:
    """Calcula a luminância relativa WCAG 2.x a partir de uma cor hexadecimal #RRGGBB."""
    h = cor_hex.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Cor hexadecimal inválida: {cor_hex!r}")
    canais: list[float] = []
    for i in (0, 2, 4):
        c = int(h[i : i + 2], 16) / 255.0
        canais.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * canais[0] + 0.7152 * canais[1] + 0.0722 * canais[2]


def validar_luminancia_classes(
    estilo: Mapping[str, Mapping[str, Any]] = ESTILO_CLASSES_MALHA,
    cor_divisa: str = COR_DIVISA_UF,
) -> None:
    """Guarda de legibilidade em cinza (Decisão 7).

    Exige:
    - luminância relativa estritamente decrescente A > B > C > D;
    - faixa A mais escura que `demais` em pelo menos 0,05;
    - `demais` diferindo da divisa estadual em pelo menos 0,10.
    """
    la = luminancia_wcag(str(estilo["referencial_geh_a"]["color"]))
    lb = luminancia_wcag(str(estilo["referencial_geh_b"]["color"]))
    lc = luminancia_wcag(str(estilo["referencial_geh_c"]["color"]))
    ld = luminancia_wcag(str(estilo["referencial_geh_d"]["color"]))
    ln = luminancia_wcag(str(estilo["demais"]["color"]))
    ldiv = luminancia_wcag(cor_divisa)

    if not (la > lb > lc > ld):
        raise ValueError(
            f"Guarda de luminância violada (A > B > C > D): "
            f"A={la:.4f}, B={lb:.4f}, C={lc:.4f}, D={ld:.4f}"
        )
    if (ln - la) < 0.05:
        raise ValueError(
            f"Guarda de luminância violada: faixa A ({la:.4f}) precisa ser pelo menos 0,05 "
            f"mais escura que demais ({ln:.4f}); diferença={ln - la:.4f}"
        )
    if abs(ldiv - ln) < 0.10:
        raise ValueError(
            f"Guarda de luminância violada: demais ({ln:.4f}) precisa diferir da divisa "
            f"estadual ({ldiv:.4f}) em pelo menos 0,10; diferença={abs(ldiv - ln):.4f}"
        )


def rotulo_tem_sobreposicao(
    pos: tuple[float, float],
    texto: str,
    postos: Sequence[tuple[float, float]],
    caixas_ocupadas: Sequence[Retangulo],
    quadro: Retangulo,
    reservada: Retangulo,
) -> bool:
    """Verifica se uma posição de rótulo tem sobreposição com quadro, reservada, postos ou caixas (Decisão 4)."""
    cx = caixa_rotulo(pos, texto)
    if not (cx[0] >= quadro[0] and cx[1] >= quadro[1] and cx[2] <= quadro[2] and cx[3] <= quadro[3]):
        return True
    if _area_inter(cx, reservada) > 0:
        return True
    if any(_toca_posto(cx, p, RAIO_POSTO_M) for p in postos):
        return True
    if any(
        _area_inter(_expande(cx, FOLGA_ROTULO_M / 2.0), _expande(o, FOLGA_ROTULO_M / 2.0)) > 0
        for o in caixas_ocupadas
    ):
        return True
    return False


def montar_dados_plotados_2024(postos: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Monta a lista de dados_plotados com 2 entradas por posto (lon e lat), série única (Decisão 7)."""
    dados: list[dict[str, Any]] = []
    for p in postos:
        id_posto = str(p["id_posto"]).strip()
        lon = float(p["lon"])
        lat = float(p["lat"])
        dados.append({"serie": None, "x": id_posto, "y": lon})
        dados.append({"serie": None, "x": id_posto, "y": lat})
    return dados


def prov_grafico_2024(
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
    script: str = "bin/mapa_area_estudo_2024.py",
    caixas_rotulos: dict[str, list[float]] | None = None,
    marcadores_geh: Sequence[Mapping[str, Any]] | None = None,
    idioma: str = IDIOMA_PADRAO,
    versao_pt: str | None = None,
    versao_pt_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Monta a estrutura de proveniência para a figura de 2024 (Decisão 7)."""
    _validar_idioma(idioma)
    if gerado_em is None:
        gerado_em = datetime.now(timezone.utc).isoformat()

    caminho_origem = caminho_relativo_ao_repo(arquivo_origem.get("caminho", ""))
    caminho_png = caminho_relativo_ao_repo(grafico.get("arquivo", ""))
    caminho_pdf = caminho_relativo_ao_repo(grafico_pdf.get("arquivo", ""))

    dados_plotados = montar_dados_plotados_2024(postos)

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
    if caixas_rotulos is not None:
        res["caixas_rotulos"] = caixas_rotulos
    if marcadores_geh is not None:
        res["marcadores_geh"] = [dict(m) for m in marcadores_geh]
    if fontes:
        res["fontes"] = fontes
    if entradas:
        res["entradas"] = entradas
    if idioma != IDIOMA_PADRAO:
        res["idioma"] = idioma
    if versao_pt is not None:
        res["versao_pt"] = versao_pt
    if versao_pt_sha256 is not None:
        res["versao_pt_sha256"] = dict(versao_pt_sha256)
    return res


# ---------------------------------------------------------------------------
# Operações geoespaciais e cartográficas (Decisões 3, 4, 5)
# ---------------------------------------------------------------------------

def gerar_dados_rodovias_2024(
    caminho_snv: pathlib.Path | str,
    caminho_diagnostico: pathlib.Path | str,
    postos: Sequence[dict[str, Any]],
    caixa: Caixa,
    pracas_fn: Callable[[Any], Sequence[Mapping[str, Any]]] | None = None,
    gdf_malha_pronta: Any | None = None,
    brs: Sequence[str] | None = None,
    treino: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[str, tuple[float, float]]], float, float, float, float, Any]:
    """Deduplica SNV, mede extensões no quadro e posiciona rótulos determinísticos (Decisões 3, 4, 6).

    Retorna:
    - linhas formatadas para mapa_area_estudo_2024_rodovias.csv;
    - lista de tuplas (br, (x_5880, y_5880)) dos rótulos colocados;
    - limites do quadro projetado (x_min, y_min, x_max, y_max);
    - GeoDataFrame da malha consolidada mantida.

    `pracas_fn(gdf_mantidas)`, se dada, devolve as praças de contexto (com `x`, `y` em 5880):
    elas e o retângulo do mapa de localização entram como obstáculos do posicionamento
    dos rótulos, para que "BR-xxx" não caia em cima de triângulo nem do inset.

    `gdf_malha_pronta` (linhagem cl_dnit): malha VGeo já filtrada (colunas `vl_br`, `sg_uf`, EPSG:5880);
    dispensa leitura do SNV, filtro e deduplicação. `brs` troca as 10 BRs (padrão: BRS_ALVO).
    """
    import geopandas as gpd
    from pyproj import Transformer
    from shapely.geometry import LineString, MultiLineString, Point, box
    from shapely.ops import linemerge

    from bin.network_kriging_preteste import (
        FRAC_SUPERPOSICAO,
        TOL_SUPERPOSICAO_M,
        deduplicar,
    )

    brs = tuple(brs) if brs is not None else tuple(BRS_ALVO)
    if gdf_malha_pronta is not None:
        gdf_snv = gdf_mantidas = gdf_malha_pronta
        vl_br_snv = set(gdf_snv["vl_br"].dropna().unique())
        if vl_br_snv != set(brs):
            raise ValueError(f"Conjunto de BRs na malha ({sorted(vl_br_snv)}) diverge das esperadas ({sorted(brs)})")
    else:
        # 1. Carrega GeoJSON do SNV e normaliza vl_br
        p_snv = pathlib.Path(caminho_snv)
        gdf_snv = gpd.read_file(p_snv).to_crs(CRS_METRICO)
        gdf_snv["vl_br"] = gdf_snv["vl_br"].astype(str).str.zfill(3)

        vl_br_snv = set(gdf_snv["vl_br"].dropna().unique())
        if vl_br_snv != set(brs):
            raise ValueError(
                f"Conjunto de BRs no SNV ({sorted(vl_br_snv)}) diverge das 10 esperadas ({sorted(brs)})"
            )

        # 2. Deduplicação determinística da malha (Decisão 3)
        feicoes_todas = [row.to_dict() for _, row in gdf_snv.iterrows()]
        feicoes_filtradas = filtrar_malha(feicoes_todas)
        mantidas, _ = deduplicar(
            feicoes_filtradas,
            tol_superposicao=TOL_SUPERPOSICAO_M,
            frac_superposicao=FRAC_SUPERPOSICAO,
        )
        gdf_mantidas = gpd.GeoDataFrame(mantidas, crs=CRS_METRICO)
        gdf_mantidas["vl_br"] = gdf_mantidas["vl_br"].astype(str).str.zfill(3)

    extensao_total_mantidas_km = gdf_mantidas.geometry.union_all().length / 1000.0
    if gdf_malha_pronta is None and not eh_malha_nacional(pnct_linhagem()):
        validar_malha_contra_diagnostico(
            caminho_diagnostico=caminho_diagnostico,
            n_feicoes_brutas=len(gdf_snv),
            n_feicoes_mantidas=len(gdf_mantidas),
            extensao_mantidas_km=extensao_total_mantidas_km,
        )

    # 3. Quadro delimitador projetado em EPSG:5880
    x_min, y_min, x_max, y_max = calcular_quadro_5880(caixa)
    quadro_box_5880 = box(x_min, y_min, x_max, y_max)
    quadro_m = (x_min, y_min, x_max, y_max)
    reservada = area_reservada_2024(quadro_m)

    snv_quadro = gpd.clip(gdf_mantidas, quadro_box_5880)

    # 4. Projeta postos em 5880
    pts_geom = [Point(float(p["lon"]), float(p["lat"])) for p in postos]
    pts_5880 = gpd.GeoSeries(pts_geom, crs="EPSG:4674").to_crs(CRS_METRICO)
    posicoes_postos = [(pt.x, pt.y) for pt in pts_5880]

    # Guardas de posto (Decisão 4)
    for p, pt in zip(postos, posicoes_postos):
        if not (x_min <= pt[0] <= x_max and y_min <= pt[1] <= y_max):
            raise ValueError(f"Posto {p['id_posto']} fora do quadro projetado 5880")

    # Guarda dura da área reservada (Decisão 4): lá ficam mapa de localização,
    # norte e escala — tem que ser oceano/vazio. Se falhar: parar e relatar,
    # sem mexer em RESERVADA_*, MARGEM_GRAUS nem nas constantes de rótulo.
    postos_na_reservada = [
        str(p["id_pnct"]) for p, pt in zip(postos, posicoes_postos)
        if reservada[0] <= pt[0] <= reservada[2] and reservada[1] <= pt[1] <= reservada[3]
    ]
    if postos_na_reservada:
        msg_postos = (
            f"Postos dentro da área reservada (norte/escala): "
            f"id_pnct {postos_na_reservada} — a área tem que ser oceano/vazio (Decisão 4)"
        )
        if pnct_linhagem() == "geometria_real" or eh_malha_nacional(pnct_linhagem()) or eh_cl_dnit(pnct_linhagem()):
            print(f"[AVISO] {msg_postos}")
        else:
            raise ValueError(msg_postos)

    inter_reservada = gdf_mantidas.geometry.intersection(box(*reservada))
    km_na_reservada = inter_reservada.length.sum() / 1000.0
    if km_na_reservada > 0:
        brs_na_reservada = sorted(set(gdf_mantidas.loc[inter_reservada.length > 0, "vl_br"]))
        msg_malha = (
            f"Malha consolidada entra na área reservada (norte/escala): "
            f"{km_na_reservada:.1f} km em {brs_na_reservada} — a área tem que ser oceano/vazio (Decisão 4)"
        )
        if pnct_linhagem() == "geometria_real" or eh_malha_nacional(pnct_linhagem()) or eh_cl_dnit(pnct_linhagem()):
            print(f"[AVISO] {msg_malha}")
        else:
            raise ValueError(msg_malha)

    # Obstáculos dos rótulos além dos postos: praças de contexto (mesmo raio do posto) e inset.
    cl = eh_cl_dnit(pnct_linhagem())
    if cl:
        pts_treino_geom = [Point(float(t["lon"]), float(t["lat"])) for t in (treino or [])]
        if pts_treino_geom:
            pts_treino_5880 = gpd.GeoSeries(pts_treino_geom, crs="EPSG:4674").to_crs(CRS_METRICO)
            posicoes_treino = [(pt.x, pt.y) for pt in pts_treino_5880]
        else:
            posicoes_treino = []
        obstaculos_pontuais = posicoes_postos + posicoes_treino
    else:
        pracas_ctx = list(pracas_fn(gdf_mantidas)) if pracas_fn is not None else []
        obstaculos_pontuais = posicoes_postos + [(float(q["x"]), float(q["y"])) for q in pracas_ctx]
    larg_q, alt_q = x_max - x_min, y_max - y_min
    caixa_inset: Retangulo = (
        x_min + INSET_X0 * larg_q,
        y_min + INSET_Y0 * alt_q,
        x_min + (INSET_X0 + INSET_W) * larg_q,
        y_min + (INSET_Y0 + INSET_H) * alt_q,
    )
    km_no_inset = gdf_mantidas.geometry.intersection(box(*caixa_inset)).length.sum() / 1000.0
    postos_no_inset = [
        str(p["id_pnct"]) for p, pt in zip(postos, posicoes_postos)
        if caixa_inset[0] <= pt[0] <= caixa_inset[2] and caixa_inset[1] <= pt[1] <= caixa_inset[3]
    ]
    if km_no_inset > 0 or postos_no_inset:
        print(f"[AVISO] Mapa de localização cobre {km_no_inset:.1f} km de malha e os postos {postos_no_inset}")
    caixas_ocupadas: list[Retangulo] = [caixa_inset]
    transformer = Transformer.from_crs(CRS_METRICO, "EPSG:4674", always_xy=True)

    linhas_rodovias: list[dict[str, Any]] = []
    rotulos_info: list[tuple[str, tuple[float, float]]] = []

    # 5. Processamento por corredor (Decisões 4, 6)
    for br in sorted(brs):
        if cl and "corredores" in gdf_mantidas.columns:
            mask_tot = gdf_mantidas["corredores"].apply(lambda c: br in str(c).split(";"))
            br_total = gdf_mantidas[mask_tot]
            n_feicoes_brutas = len(gdf_snv[mask_tot])
            n_feicoes_consolidadas = len(br_total)
            mask_q = snv_quadro["corredores"].apply(lambda c: br in str(c).split(";"))
            br_quadro = snv_quadro[mask_q]
        else:
            br_total = gdf_mantidas[gdf_mantidas["vl_br"] == br]
            n_feicoes_brutas = len(gdf_snv[gdf_snv["vl_br"] == br])
            n_feicoes_consolidadas = len(br_total)
            br_quadro = snv_quadro[snv_quadro["vl_br"] == br]
        u_total = br_total.geometry.union_all()
        extensao_km = u_total.length / 1000.0

        u_quadro = br_quadro.geometry.union_all()
        extensao_km_no_quadro = u_quadro.length / 1000.0

        n_postos = sum(1 for p in postos if p["br"] == br)

        merged = linemerge(u_quadro)
        if isinstance(merged, LineString):
            partes = [merged]
        elif isinstance(merged, MultiLineString):
            partes = list(merged.geoms)
        else:
            partes = [g for g in getattr(merged, "geoms", []) if isinstance(g, LineString)]

        partes.sort(key=lambda g: g.length, reverse=True)

        if cl:
            # Em cl_dnit: exatamente 1 rótulo por BR (Decisão 2).
            # Para a BR-153: apenas o eixo principal (partes[0] em TO/GO), sem rotular em SC/RS.
            if br == "153":
                partes_para_testar = [partes[0]]
            else:
                partes_para_testar = [g for g in partes if (g.length / 1000.0) >= 100.0] or [partes[0]]

            texto = f"BR-{br}"
            melhor_pos = None
            melhor_sob = True
            melhor_pen = float("inf")

            for parte in partes_para_testar:
                cands = [parte.interpolate(f, normalized=True) for f in FRACCOES_ROTULO]
                cands_xy = [(pt.x, pt.y) for pt in cands]
                pos = escolher_posicao_rotulo(
                    cands_xy,
                    texto,
                    obstaculos_pontuais,
                    caixas_ocupadas,
                    quadro_m,
                    reservada,
                    ja_tem_rotulo=False,
                )
                if rotulo_tem_sobreposicao(pos, texto, obstaculos_pontuais, caixas_ocupadas, quadro_m, reservada):
                    pos_ref = refinar_posicao_rotulo(
                        cands_xy, texto, obstaculos_pontuais, caixas_ocupadas, quadro_m, reservada
                    )
                    if pos_ref is not None:
                        pos = pos_ref
                sob = rotulo_tem_sobreposicao(pos, texto, obstaculos_pontuais, caixas_ocupadas, quadro_m, reservada)
                if not sob:
                    melhor_pos = pos
                    melhor_sob = False
                    break
                else:
                    pen = _penalidade(caixa_rotulo(pos, texto), obstaculos_pontuais, caixas_ocupadas, quadro_m, reservada)
                    if pen < melhor_pen:
                        melhor_pen = pen
                        melhor_pos = pos

            if melhor_pos is None:
                raise ValueError(f"Nenhum rótulo posicionado para a BR-{br}")

            rotulos_br = [melhor_pos]
            n_com_sobreposicao = 1 if melhor_sob else 0
            rotulos_info.append((br, melhor_pos))
            caixas_ocupadas.append(_expande(caixa_rotulo(melhor_pos, texto), MARGEM_ENTRE_ROTULOS_M))
        else:
            partes_alvo = [g for g in partes if (g.length / 1000.0) >= L_MIN_ROTULO_KM]
            if not partes_alvo and partes:
                partes_alvo = [partes[0]]

            rotulos_br = []
            n_com_sobreposicao = 0
            for parte in partes_alvo:
                cands = [parte.interpolate(f, normalized=True) for f in FRACCOES_ROTULO]
                cands_xy = [(pt.x, pt.y) for pt in cands]
                texto = f"BR-{br}"
                pos = escolher_posicao_rotulo(
                    cands_xy,
                    texto,
                    obstaculos_pontuais,
                    caixas_ocupadas,
                    quadro_m,
                    reservada,
                    ja_tem_rotulo=bool(rotulos_br),
                )
                if pos is None:
                    continue

                if rotulo_tem_sobreposicao(pos, texto, obstaculos_pontuais, caixas_ocupadas, quadro_m, reservada):
                    pos_ref = refinar_posicao_rotulo(
                        cands_xy, texto, obstaculos_pontuais, caixas_ocupadas, quadro_m, reservada
                    )
                    if pos_ref is not None:
                        pos = pos_ref
                if rotulo_tem_sobreposicao(pos, texto, obstaculos_pontuais, caixas_ocupadas, quadro_m, reservada):
                    n_com_sobreposicao += 1

                rotulos_br.append(pos)
                rotulos_info.append((br, pos))
                caixas_ocupadas.append(_expande(caixa_rotulo(pos, texto), MARGEM_ENTRE_ROTULOS_M))

            if not rotulos_br:
                raise ValueError(f"Nenhum rótulo posicionado para a BR-{br}")

        rotulos_lonlat = [transformer.transform(x, y) for x, y in rotulos_br]
        rotulos_str = "|".join(f"{lon:.6f};{lat:.6f}" for lon, lat in rotulos_lonlat)

        linhas_rodovias.append({
            "br": br,
            "n_feicoes_brutas": str(n_feicoes_brutas),
            "n_feicoes_consolidadas": str(n_feicoes_consolidadas),
            "extensao_km_consolidada": f"{extensao_km:.3f}",
            "extensao_km_no_quadro": f"{extensao_km_no_quadro:.3f}",
            "n_postos": str(n_postos),
            "n_rotulos": str(len(rotulos_br)),
            "n_rotulos_com_sobreposicao": str(n_com_sobreposicao),
            "rotulos": rotulos_str,
        })

    return linhas_rodovias, rotulos_info, x_min, y_min, x_max, y_max, gdf_mantidas


def desenhar_mapa_2024(
    postos: Sequence[dict[str, Any]],
    rotulos_info: Sequence[tuple[str, tuple[float, float]]],
    gdf_mantidas: Any,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    extensao_km_malha: float,
    dir_states: pathlib.Path | str = DEFAULT_DIR_STATES,
    caminho_png: pathlib.Path | str = DEFAULT_SAIDA_PNG,
    caminho_pdf: pathlib.Path | str = DEFAULT_SAIDA_PDF,
    pracas: Sequence[dict[str, Any]] | None = None,
    treino: Sequence[Mapping[str, Any]] | None = None,
    texto_malha: str | None = None,
    texto_fontes: str | None = None,
    classes_malha: Sequence[Mapping[str, Any]] | None = None,
    marcadores_geh: Sequence[Mapping[str, Any]] | None = None,
    idioma: str = IDIOMA_PADRAO,
) -> dict[str, list[float]]:
    """Gera a figura cartográfica em PNG (300 dpi) e PDF vetorial determinístico (Decisões 5 e 8).

    Linhagem cl_dnit: `treino` (dicts com `lon`, `lat`, `fonte`) desenha os pontos de contagem usados
    no treino, por fonte, e a legenda passa a distinguir "posto do PNCT (alvo)" desses pontos;
    `classes_malha` e `marcadores_geh` ativam a malha classificada (Referencial A–D, simulado, demais),
    os marcadores C/D e a legenda em duas caixas; `texto_malha`/`texto_fontes` substituem os textos
    da malha SNV e da nota de fontes.
    """
    _validar_idioma(idioma)
    rot = ROTULOS[idioma]

    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon as PoligonoPlt, Rectangle
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    import pandas as pd
    from pyproj import Transformer
    from shapely.geometry import Point, box

    c_png = pathlib.Path(caminho_png)
    c_pdf = pathlib.Path(caminho_pdf)
    c_png.parent.mkdir(parents=True, exist_ok=True)
    c_pdf.parent.mkdir(parents=True, exist_ok=True)

    quadro_box = box(x_min, y_min, x_max, y_max)

    # 1. Base de UFs
    estados_raw = carregar_estados(dir_states)
    estados_q = gpd.clip(estados_raw, quadro_box)

    # 2. Malha consolidada mantida recortada no quadro
    snv_q = gpd.clip(gdf_mantidas, quadro_box)

    # 3. Postos projetados
    pts_geom = [Point(float(p["lon"]), float(p["lat"])) for p in postos]
    pts_5880 = gpd.GeoSeries(pts_geom, crs="EPSG:4674").to_crs(CRS_METRICO)

    largura_in = LARGURA_CM / 2.54
    altura_in = largura_in * ((y_max - y_min) / (x_max - x_min))
    cl = eh_cl_dnit(pnct_linhagem())
    usar_classes = cl and classes_malha is not None

    if usar_classes:
        validar_luminancia_classes(ESTILO_CLASSES_MALHA, COR_DIVISA_UF)
        altura_rodape = 1.50
        altura_fig = altura_in + altura_rodape
        fig, ax = plt.subplots(figsize=(largura_in, altura_fig))
        bottom_frac = altura_rodape / altura_fig
        fig.subplots_adjust(bottom=bottom_frac, top=0.98, left=0.02, right=0.98)
    elif cl:
        altura_fig = altura_in + 1.55
        fig, ax = plt.subplots(figsize=(largura_in, altura_fig))
        bottom_frac = 1.55 / altura_fig
        fig.subplots_adjust(bottom=bottom_frac, top=0.98, left=0.02, right=0.98)
    else:
        fig, ax = plt.subplots(figsize=(largura_in, altura_in))
        fig.subplots_adjust(bottom=0.15)

    # Camada 1: UFs
    estados_q.plot(ax=ax, facecolor="#f4f4f0", edgecolor=COR_DIVISA_UF, linewidth=0.5, zorder=1)

    # Camada 2: Siglas das UFs sem relevo, evitando rótulos BR
    caixas_rotulos_m = [_expande(caixa_rotulo(pos, f"BR-{br}"), FOLGA_ROTULO_M) for br, pos in rotulos_info]
    for _, row in estados_raw.iterrows():
        inter = row.geometry.intersection(quadro_box)
        if not inter.is_empty and (inter.area / 1e6) >= AREA_MIN_SIGLA_KM2:
            rp = inter.representative_point()
            if any(c[0] <= rp.x <= c[2] and c[1] <= rp.y <= c[3] for c in caixas_rotulos_m):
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

    # Camada 3: Malha consolidada (por classe em cl_dnit quando classes_malha é fornecida)
    if usar_classes:
        if "classe_malha" not in snv_q.columns:
            raise ValueError("Coluna 'classe_malha' ausente em gdf_mantidas para desenho classificado")
        for classe in ORDEM_DESENHO_CLASSES:
            sub = snv_q[snv_q["classe_malha"] == classe]
            if sub.empty:
                continue
            est = ESTILO_CLASSES_MALHA[classe]
            sub.plot(
                ax=ax,
                color=est["color"],
                linewidth=est["linewidth"],
                linestyle=est["linestyle"],
                zorder=est["zorder"],
            )
    else:
        snv_q.plot(ax=ax, color="#404040", linewidth=0.9, zorder=3)

    # Camada 4: Rótulos das rodovias (com halo branco e zorder superior em cl_dnit)
    rotulos_artistas: list[tuple[str, Any]] = []
    for br, (px, py) in rotulos_info:
        art = ax.text(
            px,
            py,
            f"BR-{br}",
            fontsize=6.5,
            fontweight="semibold",
            color="#333333",
            ha="center",
            va="center",
            zorder=8 if cl else 4,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )
        rotulos_artistas.append((br, art))

    # Camada 4b (cl_dnit): pontos de contagem usados no treino, por fonte, sob os alvos
    legenda_treino: list[Any] = []
    if treino:
        for fonte, (_rotulo_pt, marcador, cor) in ESTILO_TREINO.items():
            grupo = [t for t in treino if t["fonte"] == fonte]
            if not grupo:
                continue
            g5880 = gpd.GeoSeries(
                [Point(float(t["lon"]), float(t["lat"])) for t in grupo], crs="EPSG:4674"
            ).to_crs(CRS_METRICO)
            ax.scatter(
                [g.x for g in g5880],
                [g.y for g in g5880],
                s=7,
                marker=marcador,
                color=cor,
                edgecolor="#222222",
                linewidth=0.3,
                alpha=0.75 if cl else 0.8,
                zorder=5 if cl else 4.5,
            )
            legenda_treino.append(Line2D(
                [0], [0], marker=marcador, color="none", markerfacecolor=cor, markeredgecolor="#222222",
                markeredgewidth=0.3, markersize=3.5,
                label=rot["leg_treino"].format(
                    rotulo=rot[f"treino_{fonte}"],
                    n=formatar_int(len(grupo), idioma),
                ),
            ))

    # Camada 5: Postos de contagem contínua (alvos em cl_dnit, destacados por cima)
    for pt in pts_5880:
        ax.scatter(
            pt.x,
            pt.y,
            s=16 if cl else 12,
            color="#d7191c",
            edgecolor="#400000",
            linewidth=0.6 if cl else 0.5,
            alpha=0.9 if cl else 0.85,
            zorder=6 if cl else 5,
        )

    # Camada 5b: Praças de pedágio ANTT e ARTESP (só contexto em linhagens antigas)
    if not cl:
        pnct_pracas_contexto.desenhar_pracas(ax, pracas or [])

    # Camada 5c (cl_dnit): marcadores nos pontos médios dos links Referencial GEH C e D (Decisão 7)
    if usar_classes and marcadores_geh:
        tr_marc = Transformer.from_crs("EPSG:4674", CRS_METRICO, always_xy=True)
        for faixa in ("C", "D"):
            grupo_m = [m for m in marcadores_geh if str(m["faixa"]).strip() == faixa]
            if not grupo_m:
                continue
            coords_m = [tr_marc.transform(float(m["lon"]), float(m["lat"])) for m in grupo_m]
            st_m = MARCADOR_GEH[faixa]
            ax.scatter(
                [c[0] for c in coords_m],
                [c[1] for c in coords_m],
                s=st_m["s"],
                marker=st_m["marker"],
                color=st_m["color"],
                edgecolor=st_m["edgecolor"],
                linewidth=st_m["linewidth"],
                zorder=st_m["zorder"],
            )

    # Camada 6: Legenda abaixo do mapa
    handle_alvo = Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor="#d7191c",
        markeredgecolor="#400000",
        markeredgewidth=0.5,
        markersize=4.5,
        label=(
            rot["leg_alvo_cl"].format(n=formatar_int(len(postos), idioma))
            if treino is not None
            else rot["leg_alvo_snv"].format(n=formatar_int(len(postos), idioma))
        ),
    )
    leg_esq: Any = None
    leg_dir: Any = None
    if usar_classes:
        assert classes_malha is not None
        por_classe = {str(r["classe"]): r for r in classes_malha}
        handles_pontos = [handle_alvo, *legenda_treino]
        handles_malha: list[Any] = [
            Line2D(
                [],
                [],
                linestyle="none",
                color="none",
                label=rot["leg_malha_subtitulo"],
            )
        ]
        for classe, _grupo, _rotulo_pt in cld.CLASSES_MALHA:
            if classe not in por_classe:
                raise ValueError(f"Classe ausente em classes_malha: {classe!r}")
            row_c = por_classe[classe]
            n_fmt = formatar_int(int(row_c["n_links"]), idioma)
            km_fmt = formatar_km(float(row_c["km"]), idioma)
            lbl = rot["leg_classe_fmt"].format(rotulo=rot[f"classe_{classe}"], n=n_fmt, km=km_fmt)
            est = ESTILO_CLASSES_MALHA[classe]
            if classe in ("referencial_geh_c", "referencial_geh_d"):
                faixa_m = "C" if classe.endswith("_c") else "D"
                st_m = MARCADOR_GEH[faixa_m]
                handles_malha.append(
                    Line2D(
                        [0],
                        [0],
                        color=est["color"],
                        lw=est["linewidth"],
                        linestyle=est["linestyle"],
                        marker=st_m["marker"],
                        markerfacecolor=st_m["color"],
                        markeredgecolor=st_m["edgecolor"],
                        markeredgewidth=st_m["linewidth"],
                        markersize=6.0,
                        label=lbl,
                    )
                )
            else:
                handles_malha.append(
                    Line2D(
                        [0],
                        [0],
                        color=est["color"],
                        lw=est["linewidth"],
                        linestyle=est["linestyle"],
                        label=lbl,
                    )
                )

        y_leg_top = bottom_frac - 0.014
        leg_esq = fig.legend(
            handles=handles_pontos,
            title=rot["leg_pontos_titulo"],
            loc="upper left",
            bbox_to_anchor=(0.005, y_leg_top),
            frameon=False,
            fontsize=5.6,
            title_fontsize=6.1,
            alignment="left",
            handlelength=1.4,
            handletextpad=0.4,
            labelspacing=0.35,
            borderaxespad=0.0,
        )
        leg_esq.get_title().set_fontweight("bold")

        leg_dir = fig.legend(
            handles=handles_malha,
            title=rot["leg_malha_titulo"],
            loc="upper left",
            bbox_to_anchor=(0.45, y_leg_top),
            frameon=False,
            fontsize=5.6,
            title_fontsize=6.1,
            alignment="left",
            handlelength=1.8,
            handletextpad=0.4,
            labelspacing=0.35,
            borderaxespad=0.0,
        )
        leg_dir.get_title().set_fontweight("bold")
    else:
        legend_elements = [
            handle_alvo,
            Line2D(
                [0],
                [0],
                color="#404040",
                lw=1.0,
                label=texto_malha or rot["leg_malha_snv"].format(km=formatar_km(extensao_km_malha, idioma)),
            ),
        ]
        legend_elements[1:1] = legenda_treino
        if pracas and not cl:
            legend_elements.insert(
                1,
                pnct_pracas_contexto.elemento_legenda_praca(
                    len(pracas),
                    sum(1 for q in pracas if q.get("origem", "ANTT") == "ANTT"),
                    sum(1 for q in pracas if q.get("origem") == "ARTESP"),
                ),
            )
        fig.legend(
            handles=legend_elements,
            loc="lower center",
            ncol=1,
            frameon=False,
            fontsize=7.5,
            bbox_to_anchor=(0.5, 0.04),
        )

    # Camada 7: Escala gráfica de 500 km
    x_cen, y_esc = desenhar_escala(ax, x_max, y_min, idioma=idioma)

    # Camada 8: Seta de norte
    desenhar_norte(ax, x_cen, y_esc, idioma=idioma)

    # Camada 9: Mapa de localização (inset)
    desenhar_inset(ax, estados_raw, x_min, y_min, x_max, y_max, idioma=idioma)

    # Camada 10: Nota de fontes
    nota_art = fig.text(
        0.5,
        0.008 if usar_classes else (0.010 if cl else 0.012),
        texto_fontes or rot["nota_fontes_snv"],
        fontsize=6.0 if usar_classes else 6.5,
        color="#555555",
        ha="center",
        va="bottom",
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_axis_off()

    # Medição das caixas dos rótulos em coordenadas de tela (Decisão 3)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    caixas_rotulos: dict[str, list[float]] = {}
    for br, art in rotulos_artistas:
        bb = art.get_window_extent(renderer=renderer)
        caixas_rotulos[br] = [round(bb.x0, 2), round(bb.y0, 2), round(bb.x1, 2), round(bb.y1, 2)]

    # Guarda de sobreposição do layout inferior (Decisão 8)
    if usar_classes:
        caixas_layout = [
            ("eixo", ax.get_window_extent(renderer=renderer)),
            ("legenda_pontos", leg_esq.get_window_extent(renderer=renderer)),
            ("legenda_malha", leg_dir.get_window_extent(renderer=renderer)),
            ("nota_fontes", nota_art.get_window_extent(renderer=renderer)),
        ]
        for i in range(len(caixas_layout)):
            nome_a, bb_a = caixas_layout[i]
            for j in range(i + 1, len(caixas_layout)):
                nome_b, bb_b = caixas_layout[j]
                if bb_a.overlaps(bb_b):
                    raise ValueError(
                        f"Sobreposição no layout da figura entre {nome_a} "
                        f"({[round(float(v), 1) for v in bb_a.extents]}) e {nome_b} "
                        f"({[round(float(v), 1) for v in bb_b.extents]})"
                    )

    # Gravação determinística sem metadados variáveis
    fig.savefig(c_png, dpi=300, bbox_inches="tight", pad_inches=0.04, metadata={"Software": None})
    fig.savefig(
        c_pdf,
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"CreationDate": None, "Creator": None, "Producer": None},
    )
    plt.close(fig)
    return caixas_rotulos


def gerar_leitura_area_estudo_csv(
    caminho_rodovias: pathlib.Path | str,
    caminho_postos: pathlib.Path | str,
    caminho_links: pathlib.Path | str,
    caminho_links_uf: pathlib.Path | str,
    caminho_treino_pontos: pathlib.Path | str,
    saida_csv: pathlib.Path | str,
    prov_existente_grafico: pathlib.Path | str | None = None,
    entradas: dict[str, Any] | None = None,
    commit: str = "",
    root: pathlib.Path = ROOT,
) -> pathlib.Path:
    """Gera leitura_area_estudo_2024.csv (+ prov) com as guardas da Decisão 11."""
    p_rodovias = pathlib.Path(caminho_rodovias)
    if not p_rodovias.is_absolute():
        p_rodovias = root / p_rodovias
    p_postos = pathlib.Path(caminho_postos)
    if not p_postos.is_absolute():
        p_postos = root / p_postos
    p_links = pathlib.Path(caminho_links)
    if not p_links.is_absolute():
        p_links = root / p_links
    p_links_uf = pathlib.Path(caminho_links_uf)
    if not p_links_uf.is_absolute():
        p_links_uf = root / p_links_uf
    p_treino_pts = pathlib.Path(caminho_treino_pontos)
    if not p_treino_pts.is_absolute():
        p_treino_pts = root / p_treino_pts
    p_saida_csv = pathlib.Path(saida_csv)
    if not p_saida_csv.is_absolute():
        p_saida_csv = root / p_saida_csv
    p_saida_prov = p_saida_csv.with_suffix(".prov.json")

    linhas_postos = ler_csv(p_postos)
    if len(linhas_postos) != 100:
        raise ValueError(f"Total de postos-alvo ({len(linhas_postos)}) != 100")

    linhas_rodovias = ler_csv(p_rodovias)
    brs_lista = [r["br"] for r in linhas_rodovias]
    km_corredores_quadro = sum(float(r["extensao_km_no_quadro"]) for r in linhas_rodovias)
    if round(km_corredores_quadro) != 26982:
        raise ValueError(
            f"Soma de km nos corredores no quadro ({km_corredores_quadro:.3f}) diverge do esperado 26.982"
        )

    linhas_links = ler_csv(p_links)
    linhas_links_uf = ler_csv(p_links_uf)
    uf_map = {r["id_pnct"]: r["uf"] for r in linhas_links_uf}

    km_por_uf: dict[str, float] = {}
    for r in linhas_links:
        id_p = r["id_pnct"]
        uf = uf_map[id_p]
        km_por_uf[uf] = km_por_uf.get(uf, 0.0) + float(r["km"])

    km_total_uf = sum(km_por_uf.values())
    if round(km_total_uf) != 27122:
        raise ValueError(f"Km total por UF ({km_total_uf:.3f}) diverge do esperado 27.122")

    caixa = caixa_com_margem(linhas_postos, margem=MARGEM_GRAUS)
    pontos_brutos = cld.pontos_treino("2024", p_treino_pts.parent)
    treino = cld.treino_no_quadro(
        pontos_brutos, (caixa.lon_min, caixa.lat_min, caixa.lon_max, caixa.lat_max)
    )
    if len(treino) != 589:
        raise ValueError(f"Total de pontos de treino no quadro ({len(treino)}) != 589")

    fontes_esperadas = {"antt": 113, "artesp": 111, "pnct_cobertura": 42, "pnct_continua": 323}
    contagem_fontes = cld.contar_por(treino, "fonte")
    if contagem_fontes != fontes_esperadas:
        raise ValueError(
            f"Contagem por fonte no treino {contagem_fontes} diverge do esperado {fontes_esperadas}"
        )

    postos_por_uf: dict[str, int] = {}
    for p in linhas_postos:
        postos_por_uf[p["uf"]] = postos_por_uf.get(p["uf"], 0) + 1

    treino_por_uf: dict[str, int] = {}
    treino_por_fonte: dict[str, int] = {}
    treino_por_uf_fonte: dict[tuple[str, str], int] = {}
    for t in treino:
        treino_por_uf[t["uf"]] = treino_por_uf.get(t["uf"], 0) + 1
        treino_por_fonte[t["fonte"]] = treino_por_fonte.get(t["fonte"], 0) + 1
        par = (t["uf"], t["fonte"])
        treino_por_uf_fonte[par] = treino_por_uf_fonte.get(par, 0) + 1

    todas_ufs = sorted(set(km_por_uf.keys()) | set(postos_por_uf.keys()) | set(treino_por_uf.keys()))

    linhas_csv: list[dict[str, str]] = []
    # 1. Nível br
    for b in brs_lista:
        r_rod = next(x for x in linhas_rodovias if x["br"] == b)
        linhas_csv.append({
            "nivel": "br",
            "br": b,
            "uf": "",
            "fonte": "",
            "km": f"{float(r_rod['extensao_km_no_quadro']):.3f}",
            "n_postos": str(r_rod["n_postos"]),
            "n_treino": "",
        })

    # 2. Nível uf
    for u in todas_ufs:
        linhas_csv.append({
            "nivel": "uf",
            "br": "",
            "uf": u,
            "fonte": "",
            "km": f"{km_por_uf.get(u, 0.0):.3f}",
            "n_postos": str(postos_por_uf.get(u, 0)),
            "n_treino": str(treino_por_uf.get(u, 0)),
        })

    # 3. Nível fonte
    for f in ("antt", "artesp", "pnct_cobertura", "pnct_continua"):
        linhas_csv.append({
            "nivel": "fonte",
            "br": "",
            "uf": "",
            "fonte": f,
            "km": "",
            "n_postos": "",
            "n_treino": str(treino_por_fonte.get(f, 0)),
        })

    # 4. Nível uf_fonte
    for (u, f), cnt in sorted(treino_por_uf_fonte.items()):
        linhas_csv.append({
            "nivel": "uf_fonte",
            "br": "",
            "uf": u,
            "fonte": f,
            "km": "",
            "n_postos": "",
            "n_treino": str(cnt),
        })

    # 5. Nível total
    linhas_csv.append({
        "nivel": "total",
        "br": "",
        "uf": "",
        "fonte": "",
        "km": f"{km_total_uf:.2f}",
        "n_postos": str(len(linhas_postos)),
        "n_treino": str(len(treino)),
    })

    p_saida_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = p_saida_csv.with_name(p_saida_csv.name + ".tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(COLUNAS_CSV_LEITURA), lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas_csv)
    tmp_csv.replace(p_saida_csv)
    sha_csv = calcular_sha256(p_saida_csv)

    if entradas is None:
        if prov_existente_grafico and pathlib.Path(prov_existente_grafico).exists():
            prov_g = json.loads(pathlib.Path(prov_existente_grafico).read_text(encoding="utf-8"))
            if not commit:
                commit = prov_g.get("entradas", {}).get("mapa_area_estudo_2024_postos", {}).get("commit", "")
        entradas = {
            "mapa_area_estudo_2024_rodovias": {
                "caminho": caminho_relativo_ao_repo(p_rodovias),
                "sha256": calcular_sha256(p_rodovias),
                "commit": commit,
            },
            "mapa_area_estudo_2024_postos": {
                "caminho": caminho_relativo_ao_repo(p_postos),
                "sha256": calcular_sha256(p_postos),
                "commit": commit,
            },
            "vmda_links_modelos_2024": {
                "caminho": caminho_relativo_ao_repo(p_links),
                "sha256": calcular_sha256(p_links),
                "commit": commit,
            },
            "links_uf_regiao_2024": {
                "caminho": caminho_relativo_ao_repo(p_links_uf),
                "sha256": calcular_sha256(p_links_uf),
                "commit": commit,
            },
            "pontos_contagem_2024": {
                "caminho": caminho_relativo_ao_repo(p_treino_pts),
                "sha256": calcular_sha256(p_treino_pts),
                "commit": commit,
            },
        }

    constantes = {
        "ano_base": 2024,
        "recorte": "principal_ge240",
        "guardas_decisao_11": {
            "total_pontos_treino_quadro": 589,
            "pontos_treino_por_fonte": fontes_esperadas,
            "total_postos_avaliados": 100,
            "km_total_uf_arredondado": 27122,
        },
        "diferenca_declarada": {
            "km_total_uf": round(km_total_uf, 3),
            "km_total_corredores_no_quadro": round(km_corredores_quadro, 3),
            "diferenca_km": round(km_total_uf - km_corredores_quadro, 3),
            "explicacao": (
                "Diferença entre a extensão total de links da rede VGeo por UF (27.122 km) "
                "e a soma das extensões dos 10 corredores consolidados recortados ao quadro do mapa (26.982 km)."
            ),
        },
    }

    t_gerado = datetime.now(timezone.utc).isoformat()
    if p_saida_prov.exists():
        try:
            prev = json.loads(p_saida_prov.read_text(encoding="utf-8"))
            if prev.get("sha256") == sha_csv and prev.get("gerado_em"):
                t_gerado = str(prev["gerado_em"])
        except Exception:
            pass

    dados_prov = prov_resultado(
        caminho_csv=p_saida_csv,
        sha256_csv=sha_csv,
        n_linhas=len(linhas_csv),
        entradas=entradas,
        constantes=constantes,
        commit=commit,
        gerado_em=t_gerado,
        script=SCRIPT,
    )
    tmp_prov = p_saida_prov.with_name(p_saida_prov.name + ".tmp")
    tmp_prov.write_text(json.dumps(dados_prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_prov.replace(p_saida_prov)

    return p_saida_csv


def leitura_area_estudo(
    caminho_csv: pathlib.Path | str | None = None,
    root: pathlib.Path = ROOT,
    caminho_classes_csv: pathlib.Path | str | None = None,
) -> list[dict[str, Any]]:
    """Monta os itens da chave `leitura` para o mapa da área de estudo 2024 (Decisões 4, 9, 11).

    Gera achados quantitativos estruturais:
    1. Síntese geral: extensão total por UF (27.122 km), 100 postos avaliados e 589 pontos de treino.
    2. Extensão por corredor: km no quadro de cada uma das 10 BRs.
    3. Extensão por UF: km da malha nos 10 corredores para as 22 UFs com rodovia.
    4. Postos avaliados por UF: distribuição dos 100 postos nas 19 UFs.
    5. Pontos de treino por fonte: distribuição dos 589 pontos nas 4 fontes (antt, artesp, pnct_cobertura, pnct_continua).
    6. Pontos de treino por UF: distribuição dos 589 pontos nas 25 UFs dentro do quadro.
    7. Classificação da malha: contagem de links e extensão (km) nas 6 classes da rede VGeo 2024
       (Referencial por faixa GEH A–D, simulados e demais links) e total da malha sem conectores.
    """
    if caminho_csv is None:
        caminho_csv = pnct_resultados_dir("cl_dnit") / "leitura_area_estudo_2024.csv"
    p_csv = pathlib.Path(caminho_csv)
    if not p_csv.is_absolute():
        p_csv = root / p_csv

    if caminho_classes_csv is None:
        p_classes_csv = p_csv.parent / "mapa_area_estudo_2024_classes_malha.csv"
    else:
        p_classes_csv = pathlib.Path(caminho_classes_csv)
        if not p_classes_csv.is_absolute():
            p_classes_csv = root / p_classes_csv

    csv_rel = caminho_relativo_ao_repo(p_csv.resolve())
    csv_classes_rel = caminho_relativo_ao_repo(p_classes_csv.resolve())
    linhas = ler_csv(p_csv)
    itens: list[dict[str, Any]] = []

    tot = next(r for r in linhas if r["nivel"] == "total")
    km_tot = float(tot["km"])
    n_pos_tot = int(tot["n_postos"])
    n_tre_tot = int(tot["n_treino"])

    # 1. Síntese geral da área de estudo
    frase_tot = (
        f"A área de estudo abrange {lg_fmt_br(km_tot, 0)} km de malha rodoviária federal distribuídos "
        f"pelas unidades da federação (rede VGeo do DNIT 2024), {n_pos_tot} postos de contagem contínua "
        f"avaliados e {n_tre_tot} pontos de contagem de treino dentro do quadro."
    )
    itens.append(
        item(
            tipo="estrutura",
            frase=frase_tot,
            numeros=[km_tot, float(n_pos_tot), float(n_tre_tot)],
            csv=csv_rel,
            celulas=[
                {"coluna": "km", "filtro": {"nivel": "total"}},
                {"coluna": "n_postos", "filtro": {"nivel": "total"}},
                {"coluna": "n_treino", "filtro": {"nivel": "total"}},
            ],
            parametros=[2024],
            root=root,
        )
    )

    # 2. Extensão rodoviária no quadro por corredor
    linhas_br = [r for r in linhas if r["nivel"] == "br"]
    brs_lista = [r["br"] for r in linhas_br]
    partes_br = [
        f"BR-{b} ({lg_fmt_br(float(r['km']), 1)} km)"
        for b in brs_lista
        for r in [next(x for x in linhas_br if x["br"] == b)]
    ]
    frase_br = (
        "A extensão rodoviária no quadro por corredor é: "
        + ", ".join(partes_br[:-1])
        + " e "
        + partes_br[-1]
        + "."
    )
    numeros_br = [float(r["km"]) for b in brs_lista for r in [next(x for x in linhas_br if x["br"] == b)]]
    itens.append(
        item(
            tipo="estrutura",
            frase=frase_br,
            numeros=numeros_br,
            csv=csv_rel,
            celulas=[{"coluna": "km", "filtro": {"nivel": "br", "br": b}} for b in brs_lista],
            root=root,
        )
    )

    # 3. Extensão da malha por UF (22 UFs com rodovia)
    linhas_uf = [r for r in linhas if r["nivel"] == "uf"]
    ufs_com_km = [r["uf"] for r in linhas_uf if float(r["km"]) > 0]
    partes_uf = [
        f"{u} ({lg_fmt_br(float(r['km']), 1)} km)"
        for u in ufs_com_km
        for r in [next(x for x in linhas_uf if x["uf"] == u)]
    ]
    frase_uf = (
        "A extensão da malha nos 10 corredores por UF é: "
        + ", ".join(partes_uf[:-1])
        + " e "
        + partes_uf[-1]
        + "."
    )
    numeros_uf = [float(r["km"]) for u in ufs_com_km for r in [next(x for x in linhas_uf if x["uf"] == u)]]
    itens.append(
        item(
            tipo="estrutura",
            frase=frase_uf,
            numeros=numeros_uf,
            csv=csv_rel,
            celulas=[{"coluna": "km", "filtro": {"nivel": "uf", "uf": u}} for u in ufs_com_km],
            parametros=[10],
            root=root,
        )
    )

    # 4. Postos avaliados por UF (19 UFs)
    ufs_com_pos = [r["uf"] for r in linhas_uf if int(r["n_postos"]) > 0]
    partes_pos = [
        f"{u} ({r['n_postos']})"
        for u in ufs_com_pos
        for r in [next(x for x in linhas_uf if x["uf"] == u)]
    ]
    frase_pos = (
        f"A distribuição dos {n_pos_tot} postos de contagem contínua avaliados por UF é: "
        + ", ".join(partes_pos[:-1])
        + " e "
        + partes_pos[-1]
        + "."
    )
    numeros_pos = [float(n_pos_tot)] + [
        float(r["n_postos"]) for u in ufs_com_pos for r in [next(x for x in linhas_uf if x["uf"] == u)]
    ]
    itens.append(
        item(
            tipo="estrutura",
            frase=frase_pos,
            numeros=numeros_pos,
            csv=csv_rel,
            celulas=[{"coluna": "n_postos", "filtro": {"nivel": "total"}}] + [
                {"coluna": "n_postos", "filtro": {"nivel": "uf", "uf": u}}
                for u in ufs_com_pos
            ],
            root=root,
        )
    )

    # 5. Pontos de treino por fonte
    fontes_ord = ["antt", "artesp", "pnct_cobertura", "pnct_continua"]
    linhas_fonte = [r for r in linhas if r["nivel"] == "fonte"]
    partes_fonte = [
        f"{f} ({r['n_treino']})"
        for f in fontes_ord
        for r in [next(x for x in linhas_fonte if x["fonte"] == f)]
    ]
    frase_fonte = (
        f"A distribuição dos {n_tre_tot} pontos de contagem de treino dentro do quadro por fonte é: "
        + ", ".join(partes_fonte[:-1])
        + " e "
        + partes_fonte[-1]
        + "."
    )
    numeros_fonte = [float(n_tre_tot)] + [
        float(r["n_treino"]) for f in fontes_ord for r in [next(x for x in linhas_fonte if x["fonte"] == f)]
    ]
    itens.append(
        item(
            tipo="estrutura",
            frase=frase_fonte,
            numeros=numeros_fonte,
            csv=csv_rel,
            celulas=[{"coluna": "n_treino", "filtro": {"nivel": "total"}}] + [
                {"coluna": "n_treino", "filtro": {"nivel": "fonte", "fonte": f}}
                for f in fontes_ord
            ],
            root=root,
        )
    )

    # 6. Pontos de treino por UF (25 UFs)
    ufs_com_tre = [r["uf"] for r in linhas_uf if int(r["n_treino"]) > 0]
    partes_tre = [
        f"{u} ({r['n_treino']})"
        for u in ufs_com_tre
        for r in [next(x for x in linhas_uf if x["uf"] == u)]
    ]
    frase_tre = (
        f"A distribuição dos {n_tre_tot} pontos de contagem de treino dentro do quadro por UF é: "
        + ", ".join(partes_tre[:-1])
        + " e "
        + partes_tre[-1]
        + "."
    )
    numeros_tre = [float(n_tre_tot)] + [
        float(r["n_treino"]) for u in ufs_com_tre for r in [next(x for x in linhas_uf if x["uf"] == u)]
    ]
    itens.append(
        item(
            tipo="estrutura",
            frase=frase_tre,
            numeros=numeros_tre,
            csv=csv_rel,
            celulas=[{"coluna": "n_treino", "filtro": {"nivel": "total"}}] + [
                {"coluna": "n_treino", "filtro": {"nivel": "uf", "uf": u}}
                for u in ufs_com_tre
            ],
            root=root,
        )
    )

    # 7. Classificação da malha por classe (Referencial por faixa GEH A–D, simulados e demais links)
    linhas_cl = ler_csv(p_classes_csv)
    por_cl = {r["classe"]: r for r in linhas_cl}
    ordem_cl = [c for c, _, _ in cld.CLASSES_MALHA]
    for c in (*ordem_cl, "malha_total"):
        if c not in por_cl:
            raise ValueError(f"Classe ausente em {csv_classes_rel}: {c!r}")

    tot_cl = por_cl["malha_total"]
    n_tot_cl = int(tot_cl["n_links"])
    km_tot_cl = float(tot_cl["km"])

    rotulos_leitura_cl = {
        "referencial_geh_a": f"Referencial GEH A ({cld.LIMITES_GEH['A']})",
        "referencial_geh_b": f"Referencial GEH B ({cld.LIMITES_GEH['B']})",
        "referencial_geh_c": f"Referencial GEH C ({cld.LIMITES_GEH['C']})",
        "referencial_geh_d": f"Referencial GEH D ({cld.LIMITES_GEH['D']})",
        "simulado": 'simulados (classifica "-")',
        "demais": "demais links (não simulável, não pavimentada, travessia)",
    }
    partes_cl = [
        f"{rotulos_leitura_cl[c]}: {formatar_int_ptbr(int(por_cl[c]['n_links']))} "
        f"{'link' if int(por_cl[c]['n_links']) == 1 else 'links'} "
        f"({lg_fmt_br(float(por_cl[c]['km']), 2)} km)"
        for c in ordem_cl
    ]
    frase_cl = (
        f"Na malha da rede VGeo do DNIT 2024 sem conectores ({formatar_int_ptbr(n_tot_cl)} links; "
        f"{lg_fmt_br(km_tot_cl, 2)} km), a distribuição por classe é: "
        + "; ".join(partes_cl[:-1])
        + "; e "
        + partes_cl[-1]
        + "."
    )
    numeros_cl: list[float] = [float(n_tot_cl), km_tot_cl]
    celulas_cl: list[dict[str, Any]] = [
        {"coluna": "n_links", "filtro": {"classe": "malha_total"}},
        {"coluna": "km", "filtro": {"classe": "malha_total"}},
    ]
    for c in ordem_cl:
        numeros_cl.append(float(por_cl[c]["n_links"]))
        numeros_cl.append(float(por_cl[c]["km"]))
        celulas_cl.append({"coluna": "n_links", "filtro": {"classe": c}})
        celulas_cl.append({"coluna": "km", "filtro": {"classe": c}})

    itens.append(
        item(
            tipo="estrutura",
            frase=frase_cl,
            numeros=numeros_cl,
            csv=csv_classes_rel,
            celulas=celulas_cl,
            parametros=[2024, 5, 10, 12],
            root=root,
        )
    )

    return itens


# ---------------------------------------------------------------------------
# Pipeline e CLI
# ---------------------------------------------------------------------------

def _obter_timestamp_reaproveitado(prov_path: pathlib.Path, sha_esperado: str) -> str:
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


def _alt_sugerido_2024(
    idioma: str,
    cl: bool,
    extensao_km_malha: float,
    n_postos: int,
    n_treino: int = 0,
    linhas_classes: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    rot = ROTULOS[idioma]
    if cl:
        assert linhas_classes is not None
        por_cl = {str(r["classe"]): r for r in linhas_classes}
        return rot["alt_sugerido_cl"].format(
            km_total=formatar_km(float(por_cl["malha_total"]["km"]), idioma),
            n_total=formatar_int(int(por_cl["malha_total"]["n_links"]), idioma),
            n_a=formatar_int(int(por_cl["referencial_geh_a"]["n_links"]), idioma),
            n_b=formatar_int(int(por_cl["referencial_geh_b"]["n_links"]), idioma),
            n_c=formatar_int(int(por_cl["referencial_geh_c"]["n_links"]), idioma),
            n_d=formatar_int(int(por_cl["referencial_geh_d"]["n_links"]), idioma),
            n_sim=formatar_int(int(por_cl["simulado"]["n_links"]), idioma),
            n_demais=formatar_int(int(por_cl["demais"]["n_links"]), idioma),
            n_postos=formatar_int(n_postos, idioma),
            n_treino=formatar_int(n_treino, idioma),
        )
    return rot["alt_sugerido_snv"].format(
        km_total=formatar_km(extensao_km_malha, idioma),
        n_postos=formatar_int(n_postos, idioma),
    )


def executar(
    caminho_benchmark: pathlib.Path | str | None = None,
    caminho_casamento: pathlib.Path | str = DEFAULT_CASAMENTO_CSV,
    caminho_funil: pathlib.Path | str | None = None,
    caminho_diagnostico: pathlib.Path | str = DEFAULT_DIAGNOSTICO_CSV,
    caminho_snv: pathlib.Path | str = DEFAULT_SNV_GEOJSON,
    caminho_manifest: pathlib.Path | str = DEFAULT_MANIFEST_GEO,
    dir_states: pathlib.Path | str = DEFAULT_DIR_STATES,
    caminho_saida_postos: pathlib.Path | str | None = None,
    caminho_saida_rodovias: pathlib.Path | str | None = None,
    caminho_saida_png: pathlib.Path | str | None = None,
    caminho_saida_pdf: pathlib.Path | str | None = None,
    saida_dir: pathlib.Path | str | None = None,
    idioma: str = IDIOMA_PADRAO,
    caminho_prov_pt: pathlib.Path | str | None = None,
) -> None:
    """Executa o pipeline completo para 2024: validações, cálculo, gravação e figura.

    `saida_dir`, se dado, recebe CSVs, .prov.json, PNG e PDF (em modo `en`, os CSVs
    versionados são apenas comparados em diretório temporário contra `resultados/`).
    """
    _validar_idioma(idioma)
    sufixo_idioma = "" if idioma == IDIOMA_PADRAO else f"_{idioma}"

    res_dir = pnct_resultados_dir()
    graf_dir = pnct_graficos_dir()
    cl = eh_cl_dnit(pnct_linhagem())
    brs = tuple(pnct_brs_alvo())
    if saida_dir is not None:
        saida_res = res_dir if idioma == "en" else pathlib.Path(saida_dir)
        saida_graf = pathlib.Path(saida_dir)
    else:
        saida_res, saida_graf = res_dir, graf_dir

    if caminho_benchmark is None:
        caminho_benchmark = res_dir / "kriging_benchmark_justo.csv"
    if caminho_funil is None:
        caminho_funil = res_dir / "kriging_benchmark_justo_funil.csv"
    if caminho_saida_postos is None:
        caminho_saida_postos = saida_res / "mapa_area_estudo_2024_postos.csv"
    if caminho_saida_rodovias is None:
        caminho_saida_rodovias = saida_res / "mapa_area_estudo_2024_rodovias.csv"
    if caminho_saida_png is None:
        caminho_saida_png = saida_graf / f"mapa_area_estudo_2024{sufixo_idioma}.png"
    if caminho_saida_pdf is None:
        caminho_saida_pdf = saida_graf / f"mapa_area_estudo_2024{sufixo_idioma}.pdf"

    pathlib.Path(caminho_saida_png).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(caminho_saida_pdf).parent.mkdir(parents=True, exist_ok=True)

    # 1. Valida proveniência dos 4 CSVs e manifest de geo-referência (Decisão 2)
    if cl:
        # cl_dnit não tem benchmark nem diagnóstico do SNV: os 4 insumos são o funil dos alvos,
        # as medições contínuas, o casamento dos postos e os pontos de contagem de 2024.
        caminho_benchmark = res_dir / "pontos_contagem_2024.csv"
        caminho_funil = res_dir / "alvos_funil_2024.csv"
        caminho_diagnostico = res_dir / "fontes_continua_janelas.csv"
    conferir_provs_insumos(
        caminho_bench=caminho_benchmark,
        caminho_funil=caminho_funil,
        caminho_casamento=caminho_casamento,
        caminho_diagnostico=caminho_diagnostico,
    )
    snv_entry = conferir_manifest_geo(
        caminho_manifest=caminho_manifest,
        caminho_snv=caminho_snv,
        dir_states=dir_states,
    )
    fonte_url = str(snv_entry.get("url") or DEFAULT_FONTE_URL_SNV)
    fonte_data_acesso = str(snv_entry.get("baixado_em") or DEFAULT_FONTE_DATA_ACESSO_SNV)
    k_bench, k_funil, k_diag, k_malha, k_malha_fonte = (
        "kriging_benchmark_justo", "kriging_benchmark_justo_funil", "snv_corredores_diagnostico",
        "dnit_snv_corredores", "dnit_snv",
    )
    caminho_vmda_xlsx: pathlib.Path | None = None
    ent_vmda_xlsx: dict[str, Any] | None = None
    sha_vgeo: str = ""
    sha_vmda_xlsx: str = ""
    if cl:
        # A malha é a camada VGeo 2024 (não o SNV): ela e a data de acesso vêm do manifest do pnct-vmda.
        k_bench, k_funil, k_diag, k_malha, k_malha_fonte = (
            "pontos_contagem_2024", "alvos_funil_2024", "fontes_continua_janelas", "vgeo_2024", "dnit_vgeo",
        )
        caminho_snv = ROOT / "raw" / "pnct-vmda" / "vmda_modelagem_2024.zip"
        caminho_vmda_xlsx = ROOT / "raw" / "pnct-vmda" / "VMDa_2024.xlsx"
        with open(DEFAULT_PNCT_DIR / "manifest.json", encoding="utf-8") as f:
            manifest_pnct = json.load(f)
        ent_vgeo = next(
            v for v in manifest_pnct["arquivos"]
            if v.get("arquivo_local") == "raw/pnct-vmda/vmda_modelagem_2024.zip"
        )
        sha_vgeo = calcular_sha256(caminho_snv)
        if sha_vgeo != ent_vgeo["sha256"]:
            raise ValueError("SHA-256 da camada VGeo 2024 diverge do manifest do pnct-vmda")
        ent_vmda_xlsx = next(
            v for v in manifest_pnct["arquivos"]
            if v.get("arquivo_local") == "raw/pnct-vmda/VMDa_2024.xlsx"
        )
        sha_vmda_xlsx = calcular_sha256(caminho_vmda_xlsx)
        if sha_vmda_xlsx != ent_vmda_xlsx["sha256"]:
            raise ValueError("SHA-256 da planilha VMDa 2024 diverge do manifest do pnct-vmda")
        fonte_url, fonte_data_acesso = str(ent_vgeo["url"]), str(ent_vgeo["data_acesso"])

    # 2. Lê postos de contagem contínua e aplica guardas
    gdf_cl: Any = None
    treino: list[Mapping[str, str]] | None = None
    linhas_classes: list[dict[str, str]] | None = None
    if cl:
        from bin.kriging_benchmark_justo import _ler_geh_publicado

        # Alvos = funil da Decisão 5 (mesma conta do benchmark); malha = links federais VGeo das 10 BRs.
        alvos_por_janela, links_2024 = cld.carregar_alvos(
            caminho_casamento, fontes_csv=pathlib.Path(caminho_diagnostico), res_dir=res_dir
        )
        postos = [{k: a[k] for k in COLUNAS_CSV_POSTOS} for a in alvos_por_janela["2024"]]
        with open(caminho_funil, encoding="utf-8") as f:
            n_funil = int(list(csv.DictReader(f))[-1]["n_postos"])
        if len(postos) != n_funil:
            raise ValueError(f"Alvos recomputados ({len(postos)}) != último passo do funil versionado ({n_funil})")
        gdf_cl = cld.gdf_malha(links_2024, brs)

        # Classificação dos links da malha (Decisões 4 e 5)
        assert caminho_vmda_xlsx is not None
        geh_bruto = _ler_geh_publicado(caminho_vmda_xlsx, ABA_VMDA_2024)
        geh_por_id = {
            str(k).strip(): str(v).strip()
            for k, v in geh_bruto.items()
            if str(k).strip() != "ID" and str(v).strip() != ""
        }
        registros_classes: list[dict[str, Any]] = []
        classes_col: list[str] = []
        for _, row_lk in gdf_cl.iterrows():
            id_pnct = str(row_lk["id_pnct"]).strip()
            classifica = str(row_lk["classifica"]).strip()
            faixa = geh_por_id.get(id_pnct)
            classe = cld.classe_do_link(classifica, faixa)
            km_link = round(float(row_lk.geometry.length) / 1000.0, 3)
            registros_classes.append({
                "id_pnct": id_pnct,
                "classifica": classifica,
                "faixa_geh": faixa,
                "km": km_link,
            })
            classes_col.append(classe)
        gdf_cl = gdf_cl.copy()
        gdf_cl["classe_malha"] = classes_col
        linhas_classes = cld.resumo_classes_malha(registros_classes, ano_base=2024)

        caixa = caixa_com_margem(postos, margem=MARGEM_GRAUS)
        treino = cld.treino_no_quadro(
            cld.pontos_treino("2024", res_dir), (caixa.lon_min, caixa.lat_min, caixa.lon_max, caixa.lat_max)
        )
    else:
        p_bench = pathlib.Path(caminho_benchmark)
        p_cas = pathlib.Path(caminho_casamento)
        p_funil = pathlib.Path(caminho_funil)
        with open(p_bench, encoding="utf-8") as f:
            linhas_bench = list(csv.DictReader(f))
        with open(p_cas, encoding="utf-8") as f:
            linhas_cas = list(csv.DictReader(f))
        with open(p_funil, encoding="utf-8") as f:
            linhas_funil = list(csv.DictReader(f))

        postos = selecionar_postos_2024(linhas_bench, linhas_cas, linhas_funil=linhas_funil)
        caixa = caixa_com_margem(postos, margem=MARGEM_GRAUS)

    for p in postos:
        lon_f = float(p["lon"])
        lat_f = float(p["lat"])
        if not (caixa.lon_min <= lon_f <= caixa.lon_max and caixa.lat_min <= lat_f <= caixa.lat_max):
            raise ValueError(f"Posto {p['id_posto']} fora da caixa delimitadora geográfica")

    # 3. Grava (ou compara em tmp no modo en) CSV de postos
    p_postos = pathlib.Path(caminho_saida_postos)
    if idioma == "en":
        sha_postos = comparar_csv_em_tmp(p_postos, COLUNAS_CSV_POSTOS, postos)
    else:
        _escrever_csv_dict(p_postos, COLUNAS_CSV_POSTOS, postos)
        sha_postos = calcular_sha256(p_postos)

    # 4. Processa malha consolidada, medidas e rótulos determinísticos.
    # As praças de contexto (ANTT e ARTESP) dependem da malha mantida e também são obstáculo dos rótulos:
    # a seleção roda dentro de gerar_dados_rodovias_2024 (via pracas_fn) e o resultado fica aqui.
    res_pracas_cache: dict[str, Any] = {}

    def _pracas_fn(gdf: Any) -> Sequence[Mapping[str, Any]]:
        res_pracas_cache["res"] = pnct_pracas_contexto.preparar_pracas_contexto(
            gdf,
            brs,
            caminho_cadastro_csv=pnct_pracas_contexto.DEFAULT_CADASTRO_CSV,
            caminho_cadastro_kmz=pnct_pracas_contexto.DEFAULT_CADASTRO_KMZ,
            # cl_dnit: a malha VGeo não traz `est_coinc`; a regra das praças ARTESP não se aplica (só ANTT).
            **({"caminho_csv_artesp": None} if gdf_cl is not None else {}),
        )
        return res_pracas_cache["res"]["entram"]

    (
        linhas_rodovias,
        rotulos_info,
        x_min,
        y_min,
        x_max,
        y_max,
        gdf_mantidas,
    ) = gerar_dados_rodovias_2024(
        caminho_snv=caminho_snv,
        caminho_diagnostico=caminho_diagnostico,
        postos=postos,
        caixa=caixa,
        pracas_fn=None if cl else _pracas_fn,
        gdf_malha_pronta=gdf_cl,
        brs=brs,
        treino=treino,
    )

    # 5. Grava (ou compara em tmp no modo en) CSV de rodovias
    p_rodovias = pathlib.Path(caminho_saida_rodovias)
    if idioma == "en":
        sha_rodovias = comparar_csv_em_tmp(p_rodovias, COLUNAS_CSV_RODOVIAS, linhas_rodovias)
    else:
        _escrever_csv_dict(p_rodovias, COLUNAS_CSV_RODOVIAS, linhas_rodovias)
        sha_rodovias = calcular_sha256(p_rodovias)

    # 5b. Praças de pedágio ANTT e ARTESP como contexto (não entram em modelo nem métrica)
    p_classes: pathlib.Path | None = None
    sha_classes: str = ""
    marcadores_geh: list[dict[str, str]] | None = None
    if not cl:
        if idioma != "en":
            res_pracas = res_pracas_cache["res"]
            pnct_pracas_contexto.escrever_csv_pracas(
                res_pracas, p_postos.parent / "mapa_area_estudo_2024_pracas_contexto.csv"
            )
    else:
        assert linhas_classes is not None
        p_classes = saida_res / "mapa_area_estudo_2024_classes_malha.csv"
        if idioma == "en":
            sha_classes = comparar_csv_em_tmp(p_classes, cld.COLUNAS_CLASSES_MALHA, linhas_classes)
        else:
            _escrever_csv_dict(p_classes, cld.COLUNAS_CLASSES_MALHA, linhas_classes)
            sha_classes = calcular_sha256(p_classes)

        # Marcadores C e D no ponto médio em EPSG:5880, com guarda do quadro (Decisão 6)
        from pyproj import Transformer

        tr_5880_4674 = Transformer.from_crs(CRS_METRICO, "EPSG:4674", always_xy=True)
        marcadores_geh = []
        sub_cd = gdf_mantidas[gdf_mantidas["classe_malha"].isin(("referencial_geh_c", "referencial_geh_d"))]
        for _, row_cd in sub_cd.iterrows():
            id_pnct = str(row_cd["id_pnct"]).strip()
            faixa_m = "C" if row_cd["classe_malha"] == "referencial_geh_c" else "D"
            br_m = str(row_cd["vl_br"]).strip().zfill(3)
            pt_m = row_cd.geometry.interpolate(0.5, normalized=True)
            if not (x_min <= pt_m.x <= x_max and y_min <= pt_m.y <= y_max):
                raise ValueError(
                    f"Marcador GEH {faixa_m} (id_pnct={id_pnct}, BR-{br_m}) fora do quadro 5880: "
                    f"({pt_m.x:.1f}, {pt_m.y:.1f})"
                )
            lon_m, lat_m = tr_5880_4674.transform(pt_m.x, pt_m.y)
            marcadores_geh.append({
                "id_pnct": id_pnct,
                "faixa": faixa_m,
                "br": br_m,
                "lon": f"{lon_m:.6f}",
                "lat": f"{lat_m:.6f}",
            })
        marcadores_geh.sort(key=lambda m: int(m["id_pnct"]))

    # 6. Desenha o mapa e grava PNG / PDF determinísticos
    extensao_km_malha = gdf_mantidas.geometry.union_all().length / 1000.0

    if idioma == "en":
        prov_pt_path = (
            pathlib.Path(caminho_prov_pt)
            if caminho_prov_pt is not None
            else (graf_dir / "mapa_area_estudo_2024.prov.json")
        )
        if not prov_pt_path.exists():
            raise ValueError(f"Modo en: prov da versão PT ausente em {prov_pt_path}")
        prov_pt = json.loads(prov_pt_path.read_text(encoding="utf-8"))

        pt_png_path = ROOT / prov_pt["grafico"]["arquivo"]
        pt_pdf_path = ROOT / prov_pt["grafico_pdf"]["arquivo"]
        if not pt_png_path.exists() or not pt_pdf_path.exists():
            raise ValueError(f"Modo en: arquivos PT ausentes ({pt_png_path}, {pt_pdf_path})")
        sha_png_pt = calcular_sha256(pt_png_path)
        sha_pdf_pt = calcular_sha256(pt_pdf_path)
        if sha_png_pt != prov_pt["grafico"]["sha256"]:
            raise ValueError(
                f"Modo en: sha256 do PNG PT em disco ({sha_png_pt}) != prov PT ({prov_pt['grafico']['sha256']})"
            )
        if sha_pdf_pt != prov_pt["grafico_pdf"]["sha256"]:
            raise ValueError(
                f"Modo en: sha256 do PDF PT em disco ({sha_pdf_pt}) != prov PT ({prov_pt['grafico_pdf']['sha256']})"
            )

        arq_origem_esperado = {
            "caminho": caminho_relativo_ao_repo(p_postos),
            "sha256": sha_postos,
        }
        if prov_pt.get("arquivo_origem") != arq_origem_esperado:
            raise ValueError(
                f"Modo en: arquivo_origem diverge do prov PT ({arq_origem_esperado} != {prov_pt.get('arquivo_origem')})"
            )
        if montar_dados_plotados_2024(postos) != prov_pt.get("dados_plotados"):
            raise ValueError("Modo en: dados_plotados diverge do prov PT")
        if cl and marcadores_geh != prov_pt.get("marcadores_geh"):
            raise ValueError("Modo en: marcadores_geh diverge do prov PT")

        p_csv_leitura: pathlib.Path | None = None
        if cl:
            p_csv_leitura = saida_res / "leitura_area_estudo_2024.csv"
            if not p_csv_leitura.exists():
                raise ValueError(f"Modo en: CSV versionado ausente em {p_csv_leitura}")
            p_links = res_dir / "vmda_links_modelos_2024.csv"
            p_links_uf = res_dir / "links_uf_regiao_2024.csv"
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_leitura = pathlib.Path(tmpdir) / p_csv_leitura.name
                gerar_leitura_area_estudo_csv(
                    caminho_rodovias=p_rodovias,
                    caminho_postos=p_postos,
                    caminho_links=p_links,
                    caminho_links_uf=p_links_uf,
                    caminho_treino_pontos=caminho_benchmark,
                    saida_csv=tmp_leitura,
                    prov_existente_grafico=prov_pt_path,
                    root=ROOT,
                )
                if tmp_leitura.read_bytes() != p_csv_leitura.read_bytes():
                    raise ValueError(
                        f"Modo en: CSV recalculado difere byte a byte do versionado {p_csv_leitura}"
                    )

        caixas_rotulos = desenhar_mapa_2024(
            postos=postos,
            rotulos_info=rotulos_info,
            gdf_mantidas=gdf_mantidas,
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
            extensao_km_malha=extensao_km_malha,
            dir_states=dir_states,
            caminho_png=caminho_saida_png,
            caminho_pdf=caminho_saida_pdf,
            pracas=None if cl else res_pracas_cache["res"]["entram"],
            treino=treino,
            texto_malha=None,
            texto_fontes=ROTULOS[idioma]["nota_fontes_cl"] if cl else None,
            classes_malha=linhas_classes if cl else None,
            marcadores_geh=marcadores_geh if cl else None,
            idioma=idioma,
        )
        if cl and caixas_rotulos != prov_pt.get("caixas_rotulos"):
            raise ValueError(
                f"Modo en: caixas_rotulos diverge do prov PT ({caixas_rotulos} != {prov_pt.get('caixas_rotulos')})"
            )

        sha_png = calcular_sha256(caminho_saida_png)
        sha_pdf = calcular_sha256(caminho_saida_pdf)
        p_png = pathlib.Path(caminho_saida_png)
        p_pdf = pathlib.Path(caminho_saida_pdf)
        p_prov_grafico = p_png.with_suffix(".prov.json")
        t_grafico = _obter_timestamp_reaproveitado(p_prov_grafico, sha_png)
        alt_sugerido = _alt_sugerido_2024(
            idioma=idioma,
            cl=cl,
            extensao_km_malha=extensao_km_malha,
            n_postos=len(postos),
            n_treino=len(treino or []),
            linhas_classes=linhas_classes,
        )
        dados_prov_grafico = prov_grafico_2024(
            arquivo_origem=prov_pt["arquivo_origem"],
            grafico={"arquivo": str(p_png), "sha256": sha_png},
            grafico_pdf={"arquivo": str(p_pdf), "sha256": sha_pdf},
            postos=postos,
            recorte=prov_pt["recorte"],
            alt_sugerido=alt_sugerido,
            fonte_url=prov_pt["fonte_url"],
            fonte_data_acesso=prov_pt["fonte_data_acesso"],
            fontes=prov_pt.get("fontes"),
            entradas=prov_pt.get("entradas"),
            gerado_em=t_grafico,
            script=SCRIPT,
            caixas_rotulos=caixas_rotulos if cl else None,
            marcadores_geh=marcadores_geh if cl else None,
            idioma=idioma,
            versao_pt=caminho_relativo_ao_repo(prov_pt_path),
            versao_pt_sha256={"png": sha_png_pt, "pdf": sha_pdf_pt},
        )
        p_prov_grafico.write_text(json.dumps(dados_prov_grafico, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        if cl:
            assert p_csv_leitura is not None and p_classes is not None
            leitura = leitura_area_estudo(caminho_csv=p_csv_leitura, root=ROOT, caminho_classes_csv=p_classes)
            gravar_leitura(prov_path=p_prov_grafico, leitura=leitura, script=SCRIPT, root=ROOT)
        return

    caixas_rotulos = desenhar_mapa_2024(
        postos=postos,
        rotulos_info=rotulos_info,
        gdf_mantidas=gdf_mantidas,
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        extensao_km_malha=extensao_km_malha,
        dir_states=dir_states,
        caminho_png=caminho_saida_png,
        caminho_pdf=caminho_saida_pdf,
        pracas=None if cl else res_pracas_cache["res"]["entram"],
        treino=treino,
        texto_malha=None,
        texto_fontes=ROTULOS[idioma]["nota_fontes_cl"] if cl else None,
        classes_malha=linhas_classes if cl else None,
        marcadores_geh=marcadores_geh if cl else None,
        idioma=idioma,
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
        "ano_base": 2024,
        "recorte": "principal_ge240",
        "n_postos": len(postos),
        "margem_graus": MARGEM_GRAUS,
        "crs_metrico": CRS_METRICO,
        "area_min_sigla_km2": AREA_MIN_SIGLA_KM2,
        "escala_km": ESCALA_KM,
        "largura_cm": LARGURA_CM,
        "brs_alvo": list(brs),
        "l_min_rotulo_km": L_MIN_ROTULO_KM,
        "fraccoes_rotulo": list(FRACCOES_ROTULO),
        "largura_char_rotulo_m": 46000.0,
        "altura_rotulo_m": 70000.0,
        "raio_posto_m": RAIO_POSTO_M,
        "folga_rotulo_m": FOLGA_ROTULO_M,
        "reservada_folga_x_m": RESERVADA_FOLGA_X_M,
        "reservada_altura_m": RESERVADA_ALTURA_M,
        "inset": {"x0": INSET_X0, "y0": INSET_Y0, "w": INSET_W, "h": INSET_H},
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

    totais_rodovias = {
        "n_feicoes_brutas": sum(int(r["n_feicoes_brutas"]) for r in linhas_rodovias),
        "n_feicoes_consolidadas": sum(int(r["n_feicoes_consolidadas"]) for r in linhas_rodovias),
        "extensao_km_consolidada": round(extensao_km_malha, 3),
        "extensao_km_no_quadro": round(sum(float(r["extensao_km_no_quadro"]) for r in linhas_rodovias), 3),
        "n_postos": sum(int(r["n_postos"]) for r in linhas_rodovias),
        "n_rotulos": sum(int(r["n_rotulos"]) for r in linhas_rodovias),
        "n_rotulos_com_sobreposicao": sum(int(r["n_rotulos_com_sobreposicao"]) for r in linhas_rodovias),
    }

    entradas_postos = {
        k_bench: {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": calcular_sha256(caminho_benchmark),
            "commit": commit,
        },
        "pnct_postos_casamento": {
            "caminho": caminho_relativo_ao_repo(caminho_casamento),
            "sha256": calcular_sha256(caminho_casamento),
            "commit": commit,
        },
        k_funil: {
            "caminho": caminho_relativo_ao_repo(caminho_funil),
            "sha256": calcular_sha256(caminho_funil),
            "commit": commit,
        },
    }

    entradas_rodovias = {
        k_malha: {
            "caminho": caminho_relativo_ao_repo(caminho_snv),
            "sha256": calcular_sha256(caminho_snv),
            "commit": commit,
        },
        k_diag: {
            "caminho": caminho_relativo_ao_repo(caminho_diagnostico),
            "sha256": calcular_sha256(caminho_diagnostico),
            "commit": commit,
        },
        "mapa_area_estudo_2024_postos": {
            "caminho": caminho_relativo_ao_repo(p_postos),
            "sha256": sha_postos,
            "commit": commit,
        },
    }

    entradas_grafico = {
        "mapa_area_estudo_2024_postos": {
            "caminho": caminho_relativo_ao_repo(p_postos),
            "sha256": sha_postos,
            "commit": commit,
        },
        "mapa_area_estudo_2024_rodovias": {
            "caminho": caminho_relativo_ao_repo(p_rodovias),
            "sha256": sha_rodovias,
            "commit": commit,
        },
        k_malha: {
            "caminho": caminho_relativo_ao_repo(caminho_snv),
            "sha256": calcular_sha256(caminho_snv),
            "commit": commit,
        },
    }

    fontes = {
        k_malha_fonte: {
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

    # Grava .prov.json de postos
    p_prov_postos = p_postos.with_suffix(".prov.json")
    t_postos = obter_timestamp(p_prov_postos, sha_postos)
    dados_prov_postos = prov_resultado(
        caminho_csv=p_postos,
        sha256_csv=sha_postos,
        n_linhas=len(postos),
        entradas=entradas_postos,
        constantes=constantes,
        versoes=versoes,
        commit=commit,
        gerado_em=t_postos,
        script="bin/mapa_area_estudo_2024.py",
    )
    p_prov_postos.write_text(json.dumps(dados_prov_postos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Grava .prov.json de rodovias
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
        script="bin/mapa_area_estudo_2024.py",
    )
    dados_prov_rodovias["totais"] = totais_rodovias
    p_prov_rodovias.write_text(json.dumps(dados_prov_rodovias, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Grava .prov.json da figura
    p_png = pathlib.Path(caminho_saida_png)
    p_pdf = pathlib.Path(caminho_saida_pdf)
    p_prov_grafico = p_png.with_suffix(".prov.json")
    t_grafico = obter_timestamp(p_prov_grafico, sha_png)

    recorte = (
        f"Brasil (ano-base 2024, recorte principal_ge240): 10 corredores federais "
        f"(BR-050, 101, 116, 135, 153, 158, 163, 364, 376, 381) sobre malha consolidada "
        f"(SNV 202507A deduplicado, {formatar_km_ptbr(extensao_km_malha)} km), quadro EPSG:4674 lon [{caixa.lon_min:.2f}, {caixa.lon_max:.2f}], "
        f"lat [{caixa.lat_min:.2f}, {caixa.lat_max:.2f}], bounds EPSG:5880 x [{x_min:.1f}, {x_max:.1f}], "
        f"y [{y_min:.1f}, {y_max:.1f}]"
    )
    alt_sugerido = (
        f"Mapa da área de estudo cobrindo os 10 corredores rodoviários federais "
        f"(SNV 202507A consolidado, {formatar_km_ptbr(extensao_km_malha)} km) e {len(postos)} postos de contagem contínua "
        f"do PNCT no recorte principal de 2024."
    )

    if cl:
        assert p_classes is not None and linhas_classes is not None
        assert caminho_vmda_xlsx is not None and ent_vmda_xlsx is not None
        p_prov_classes = p_classes.with_suffix(".prov.json")
        t_classes = obter_timestamp(p_prov_classes, sha_classes)
        entradas_classes = {
            "vgeo_2024": {
                "caminho": caminho_relativo_ao_repo(caminho_snv),
                "sha256": sha_vgeo,
                "commit": commit,
            },
            "vmda_2024_xlsx": {
                "caminho": caminho_relativo_ao_repo(caminho_vmda_xlsx),
                "sha256": sha_vmda_xlsx,
                "aba": ABA_VMDA_2024,
                "colunas": ["ID", "GEH"],
                "commit": commit,
            },
        }
        constantes_classes = {
            "ano_base": 2024,
            "crs_metrico": CRS_METRICO,
            "brs_alvo": list(brs),
            "classifica_neutra": list(cld.CLASSIFICA_NEUTRA),
            "limites_geh": dict(cld.LIMITES_GEH),
            "aba_vmda_xlsx": ABA_VMDA_2024,
            "colunas_vmda_xlsx": ["ID", "GEH"],
            "km_arredondamento_link_casas": 3,
            "sem_recorte_quadro": True,
        }
        dados_prov_classes = prov_resultado(
            caminho_csv=p_classes,
            sha256_csv=sha_classes,
            n_linhas=len(linhas_classes),
            entradas=entradas_classes,
            constantes=constantes_classes,
            versoes=versoes,
            commit=commit,
            gerado_em=t_classes,
            script="bin/mapa_area_estudo_2024.py",
        )
        p_prov_classes.write_text(
            json.dumps(dados_prov_classes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        entradas_grafico[k_bench] = {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": calcular_sha256(caminho_benchmark),
            "commit": commit,
        }
        entradas_grafico["mapa_area_estudo_2024_classes_malha"] = {
            "caminho": caminho_relativo_ao_repo(p_classes),
            "sha256": sha_classes,
            "commit": commit,
        }
        fontes["vmda_2024_xlsx"] = {
            "caminho": caminho_relativo_ao_repo(caminho_vmda_xlsx),
            "sha256": sha_vmda_xlsx,
            "url": str(ent_vmda_xlsx["url"]),
            "data_acesso": str(ent_vmda_xlsx["data_acesso"]),
            "aba": ABA_VMDA_2024,
            "colunas": ["ID", "GEH"],
        }
        recorte = (
            f"Brasil (ano-base 2024, recorte principal_ge240, linhagem cl_dnit): 10 corredores "
            f"(BR-{', '.join(b for b in brs)}) sobre a rede VGeo do DNIT 2024 sem conectores "
            f"({formatar_km_ptbr(extensao_km_malha)} km; inclui trechos coincidentes e sob jurisdição estadual); "
            f"{len(postos)} postos-alvo do PNCT e {len(treino or [])} pontos de contagem de treino dentro do quadro "
            f"({', '.join(f'{k}={v}' for k, v in sorted(cld.contar_por(treino or [], 'fonte').items()))}); "
            f"quadro EPSG:4674 lon [{caixa.lon_min:.2f}, {caixa.lon_max:.2f}], lat [{caixa.lat_min:.2f}, {caixa.lat_max:.2f}], "
            f"bounds EPSG:5880 x [{x_min:.1f}, {x_max:.1f}], y [{y_min:.1f}, {y_max:.1f}]"
        )
        por_cl = {r["classe"]: r for r in linhas_classes}
        alt_sugerido = (
            f"Mapa da área de estudo cobrindo os 10 corredores rodoviários da rede VGeo do DNIT "
            f"({formatar_km_ptbr(float(por_cl['malha_total']['km']))} km; "
            f"{formatar_int_ptbr(int(por_cl['malha_total']['n_links']))} links sem conectores), "
            f"classificados em links Referencial por faixa GEH publicada pelo DNIT "
            f"(A: {formatar_int_ptbr(int(por_cl['referencial_geh_a']['n_links']))}, "
            f"B: {formatar_int_ptbr(int(por_cl['referencial_geh_b']['n_links']))}, "
            f"C: {formatar_int_ptbr(int(por_cl['referencial_geh_c']['n_links']))} com marcador triangular, "
            f"D: {formatar_int_ptbr(int(por_cl['referencial_geh_d']['n_links']))} com marcador triangular invertido), "
            f"links simulados ({formatar_int_ptbr(int(por_cl['simulado']['n_links']))}) e demais links em cinza neutro "
            f"({formatar_int_ptbr(int(por_cl['demais']['n_links']))}), além dos {len(postos)} postos-alvo do PNCT e "
            f"{len(treino or [])} pontos de contagem usados no treino."
        )

    dados_prov_grafico = prov_grafico_2024(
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
        script="bin/mapa_area_estudo_2024.py",
        caixas_rotulos=caixas_rotulos if cl else None,
        marcadores_geh=marcadores_geh if cl else None,
    )
    p_prov_grafico.write_text(json.dumps(dados_prov_grafico, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if cl:
        p_csv_leitura = saida_res / "leitura_area_estudo_2024.csv"
        p_links = res_dir / "vmda_links_modelos_2024.csv"
        p_links_uf = res_dir / "links_uf_regiao_2024.csv"
        gerar_leitura_area_estudo_csv(
            caminho_rodovias=p_rodovias,
            caminho_postos=p_postos,
            caminho_links=p_links,
            caminho_links_uf=p_links_uf,
            caminho_treino_pontos=caminho_benchmark,
            saida_csv=p_csv_leitura,
            prov_existente_grafico=p_prov_grafico,
            root=ROOT,
        )
        leitura = leitura_area_estudo(caminho_csv=p_csv_leitura, root=ROOT, caminho_classes_csv=p_classes)
        gravar_leitura(prov_path=p_prov_grafico, leitura=leitura, script=SCRIPT, root=ROOT)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da CLI."""
    parser = argparse.ArgumentParser(
        description="Gera o mapa da área de estudo e malha consolidada do PNCT 2024 (R4-03)."
    )
    parser.add_argument("--benchmark", type=pathlib.Path, default=None, help="CSV de benchmark do kriging 2024")
    parser.add_argument("--casamento", type=pathlib.Path, default=DEFAULT_CASAMENTO_CSV, help="CSV de casamento dos postos")
    parser.add_argument("--funil", type=pathlib.Path, default=None, help="CSV de funil do benchmark")
    parser.add_argument("--diagnostico", type=pathlib.Path, default=DEFAULT_DIAGNOSTICO_CSV, help="CSV de diagnóstico do SNV")
    parser.add_argument("--snv", type=pathlib.Path, default=DEFAULT_SNV_GEOJSON, help="GeoJSON do SNV das 10 BRs")
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST_GEO, help="manifest.json de geo-referencia")
    parser.add_argument("--states-dir", type=pathlib.Path, default=DEFAULT_DIR_STATES, help="Diretório dos GPKGs de UFs")
    parser.add_argument("--saida", type=pathlib.Path, default=None, help="Diretório único de saída (CSVs, prov, PNG, PDF); padrão: diretórios da linhagem")
    parser.add_argument("--saida-postos", type=pathlib.Path, default=None, help="CSV de postos de saída")
    parser.add_argument("--saida-rodovias", type=pathlib.Path, default=None, help="CSV de rodovias de saída")
    parser.add_argument("--saida-png", type=pathlib.Path, default=None, help="Figura PNG de saída")
    parser.add_argument("--saida-pdf", type=pathlib.Path, default=None, help="Figura PDF de saída")
    parser.add_argument("--saida-csv-leitura", type=pathlib.Path, default=None, help="CSV de leitura da área de estudo")
    parser.add_argument(
        "--idioma",
        choices=IDIOMAS_VALIDOS,
        default=IDIOMA_PADRAO,
        help="Idioma dos rótulos da figura (padrão: pt; alternativa: en).",
    )
    parser.add_argument("--prov", type=pathlib.Path, default=None, help="Caminho do prov a atualizar.")
    parser.add_argument(
        "--so-leitura",
        action="store_true",
        help="Apenas gera o CSV de leitura da área de estudo e grava no prov existente sem redesenhar.",
    )

    args = parser.parse_args(argv)
    sufixo_idioma = "" if args.idioma == IDIOMA_PADRAO else f"_{args.idioma}"
    nome_prov = f"mapa_area_estudo_2024{sufixo_idioma}.prov.json"

    if args.so_leitura:
        if args.prov:
            p_prov = args.prov
        elif args.saida_png:
            p_prov = args.saida_png.with_suffix(".prov.json")
        elif (ROOT / f"bases/pnct-vmda/graficos/cl_dnit/{nome_prov}").exists():
            p_prov = ROOT / f"bases/pnct-vmda/graficos/cl_dnit/{nome_prov}"
        else:
            p_prov = pnct_graficos_dir() / nome_prov

        linhagem_ativa = "cl_dnit" if ("cl_dnit" in str(p_prov) or eh_cl_dnit()) else pnct_linhagem()
        res_dir = pnct_resultados_dir(linhagem_ativa)

        p_rodovias = args.saida_rodovias or (res_dir / "mapa_area_estudo_2024_rodovias.csv")
        p_postos = args.saida_postos or (res_dir / "mapa_area_estudo_2024_postos.csv")
        p_links = res_dir / "vmda_links_modelos_2024.csv"
        p_links_uf = res_dir / "links_uf_regiao_2024.csv"
        p_treino = res_dir / "pontos_contagem_2024.csv"
        p_csv_leitura = args.saida_csv_leitura or (res_dir / "leitura_area_estudo_2024.csv")

        if args.idioma != "en":
            gerar_leitura_area_estudo_csv(
                caminho_rodovias=p_rodovias,
                caminho_postos=p_postos,
                caminho_links=p_links,
                caminho_links_uf=p_links_uf,
                caminho_treino_pontos=p_treino,
                saida_csv=p_csv_leitura,
                prov_existente_grafico=p_prov,
                root=ROOT,
            )

        p_classes_leitura = res_dir / "mapa_area_estudo_2024_classes_malha.csv"
        leitura = leitura_area_estudo(caminho_csv=p_csv_leitura, root=ROOT, caminho_classes_csv=p_classes_leitura)
        gravar_leitura(prov_path=p_prov, leitura=leitura, script=SCRIPT, root=ROOT)
        print(f"OK: leitura gravada em {caminho_relativo_ao_repo(p_prov)}")
        return 0
    executar(
        caminho_benchmark=args.benchmark,
        caminho_casamento=args.casamento,
        caminho_funil=args.funil,
        caminho_diagnostico=args.diagnostico,
        caminho_snv=args.snv,
        caminho_manifest=args.manifest,
        dir_states=args.states_dir,
        caminho_saida_postos=args.saida_postos,
        caminho_saida_rodovias=args.saida_rodovias,
        caminho_saida_png=args.saida_png,
        caminho_saida_pdf=args.saida_pdf,
        saida_dir=args.saida,
        idioma=args.idioma,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
