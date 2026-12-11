#!/usr/bin/env python3
"""Mapa comparativo de VMDa nos corredores por modelo — ano-base 2024 (Passo 2 do PLAN).

Gera a figura de apoio com 3 painéis lado a lado (Decisão 6):
1. VMDa oficial (DNIT)
2. Network Kriging (rede_exp)
3. Kriging euclidiano (euclid_exp)

Mesma escala de cores e espessuras nos três painéis para as 9 classes oficiais da
legenda VGeo, paleta sequencial estritamente decrescente em luminância (legível em
escala de cinza). Reusa quadro, inset, escala e norte de bin/mapa_area_estudo_2024.py.

Top stdlib-only. Dependências geoespaciais e cartográficas (geopandas, shapely,
matplotlib, pyogrio) são importadas de forma lazy no escopo das funções.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from datetime import datetime, timezone
import json
import pathlib
import sys
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin import pnct_cl_dnit_mapa as cld
from bin import pnct_cl_dnit_pontos as pts
from bin.mapa_area_estudo_2024 import (
    calcular_quadro_5880,
    carregar_estados,
    desenhar_escala,
    desenhar_inset,
    desenhar_norte,
    DEFAULT_DIR_STATES,
    DEFAULT_MANIFEST_GEO,
    ESCALA_KM,
    INSET_H,
    INSET_W,
    INSET_X0,
    INSET_Y0,
)
from bin.mapa_area_estudo_2025 import (
    CRS_METRICO,
    MARGEM_GRAUS,
    caixa_com_margem,
    calcular_sha256,
    caminho_relativo_ao_repo,
    obter_git_commit,
)
from bin.pnct_caminhos import (
    BRS_CL_DNIT,
    graficos_dir as pnct_graficos_dir,
    resultados_dir as pnct_resultados_dir,
)
from bin.pnct_cl_dnit_vmda_links import (
    CLASSES_VMDA,
    classificar_vmda,
)

DEFAULT_PNCT_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda"
DEFAULT_RESULTADOS_DIR: pathlib.Path = DEFAULT_PNCT_DIR / "resultados" / "cl_dnit"
DEFAULT_GRAFICOS_DIR: pathlib.Path = DEFAULT_PNCT_DIR / "graficos" / "cl_dnit"

DEFAULT_LINKS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "vmda_links_modelos_2024.csv"
DEFAULT_POSTOS_CSV: pathlib.Path = DEFAULT_RESULTADOS_DIR / "mapa_area_estudo_2024_postos.csv"
DEFAULT_SAIDA_PNG: pathlib.Path = DEFAULT_GRAFICOS_DIR / "mapa_vmda_modelos_2024.png"
DEFAULT_SAIDA_PDF: pathlib.Path = DEFAULT_GRAFICOS_DIR / "mapa_vmda_modelos_2024.pdf"
DEFAULT_SAIDA_PROV: pathlib.Path = DEFAULT_GRAFICOS_DIR / "mapa_vmda_modelos_2024.prov.json"

SCRIPT_RELATIVO: str = "bin/mapa_vmda_modelos_2024.py"

# Dimensões da figura tripla (cm)
LARGURA_CM: float = 28.0
ALTURA_CM: float = 13.5

# Paleta sequencial baseada em YlOrRd ajustada para manter luminância estritamente decrescente
# e visibilidade sobre fundo #f4f4f0, legível em escala de cinza (Decisão 6).
CORES_VMDA: dict[str, str] = {
    "0–1.000": "#fed976",
    "1.001–2.500": "#febe59",
    "2.501–5.000": "#fea446",
    "5.001–7.500": "#fd863a",
    "7.501–10.000": "#fc5b2e",
    "10.001–15.000": "#ef3323",
    "15.001–25.000": "#db141e",
    "25.001–50.000": "#c10325",
    "> 50.000": "#970026",
    "sem_dado": "#b0b0b0",
}

# Espessura da linha crescente com a classe de tráfego (Decisão 6)
LARGURAS_VMDA: dict[str, float] = {
    "0–1.000": 0.6,
    "1.001–2.500": 0.8,
    "2.501–5.000": 1.0,
    "5.001–7.500": 1.25,
    "7.501–10.000": 1.5,
    "10.001–15.000": 1.8,
    "15.001–25.000": 2.2,
    "25.001–50.000": 2.7,
    "> 50.000": 3.2,
    "sem_dado": 0.6,
}

ORDEM_CLASSES: tuple[str, ...] = ("sem_dado",) + CLASSES_VMDA

ZORDERS_VMDA: dict[str, float] = {
    cls: 2.0 + 0.1 * i for i, cls in enumerate(ORDEM_CLASSES)
}

TITULOS_PAINEIS: tuple[str, str, str] = (
    "VMDa oficial (DNIT)",
    "Network Kriging (rede_exp)",
    "Kriging euclidiano (euclid_exp)",
)

COLUNAS_CLASSES: tuple[str, str, str] = (
    "classe_oficial",
    "classe_rede_exp",
    "classe_euclid_exp",
)


def conferir_luminancia_monotona() -> bool:
    """Verifica se a paleta é estritamente decrescente em luminância (escala de cinza)."""
    lums = []
    for cls in CLASSES_VMDA:
        h = CORES_VMDA[cls].lstrip("#")
        r, g, b = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        lums.append(lum)
    for i in range(len(lums) - 1):
        if lums[i] <= lums[i + 1]:
            return False
    return True


def montar_dados_plotados(linhas_csv: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gera lista de dados plotados para rastreabilidade no .prov.json."""
    return [
        {"serie": None, "x": str(r["id_pnct"]), "y": round(float(r["km"]), 3)}
        for r in linhas_csv
    ]


def prov_grafico_modelos(
    caminho_csv: pathlib.Path | str,
    caminho_png: pathlib.Path | str,
    caminho_pdf: pathlib.Path | str,
    dados_plotados: list[dict[str, Any]],
    quadro_bounds: tuple[float, float, float, float],
    fonte_url: str,
    fonte_data_acesso: str,
) -> dict[str, Any]:
    """Monta metadados do arquivo .prov.json do gráfico comparativo."""
    x_min, y_min, x_max, y_max = quadro_bounds
    p_csv = pathlib.Path(caminho_csv)
    p_png = pathlib.Path(caminho_png)
    p_pdf = pathlib.Path(caminho_pdf)

    return {
        "fonte_url": fonte_url,
        "fonte_data_acesso": fonte_data_acesso,
        "arquivo_origem": {
            "caminho": caminho_relativo_ao_repo(p_csv),
            "sha256": calcular_sha256(p_csv),
        },
        "recorte": (
            "Brasil (ano-base 2024, linhagem cl_dnit): predição ilustrativa de VMDa nos 10 corredores "
            "federais (2.486 links, 27.122 km) em 3 painéis: oficial DNIT, Network Kriging (rede_exp) e "
            f"Kriging Euclidiano (euclid_exp); 100 postos avaliados; bounds EPSG:5880 x [{x_min:.1f}, {x_max:.1f}], "
            f"y [{y_min:.1f}, {y_max:.1f}]"
        ),
        "dados_plotados": dados_plotados,
        "grafico": {
            "arquivo": caminho_relativo_ao_repo(p_png),
            "sha256": calcular_sha256(p_png),
        },
        "grafico_pdf": {
            "arquivo": caminho_relativo_ao_repo(p_pdf),
            "sha256": calcular_sha256(p_pdf),
        },
        "alt_sugerido": (
            "Três mapas da malha dos 10 corredores federais brasileiros em 2024 comparando o VMDa oficial "
            "do DNIT, o Network Kriging (rede_exp) e o Kriging euclidiano (euclid_exp) sob a mesma escala "
            "de classes de tráfego, com 100 postos contínuos avaliados."
        ),
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "script": SCRIPT_RELATIVO,
        "git_commit": obter_git_commit(),
        "quadro_bounds_5880": {
            "x_min": round(x_min, 3),
            "y_min": round(y_min, 3),
            "x_max": round(x_max, 3),
            "y_max": round(y_max, 3),
        },
        "escala_km": ESCALA_KM,
        "inset": {"x0": INSET_X0, "y0": INSET_Y0, "w": INSET_W, "h": INSET_H},
    }


def desenhar_mapa_modelos_2024(
    gdf_links: Any,
    postos: Sequence[dict[str, Any]],
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    estados_raw: Any,
    caminho_png: pathlib.Path | str = DEFAULT_SAIDA_PNG,
    caminho_pdf: pathlib.Path | str = DEFAULT_SAIDA_PDF,
) -> None:
    """Desenha a figura com 3 painéis lado a lado em PNG (300 dpi) e PDF vetorial determinístico."""
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt
    from shapely.geometry import Point, box

    c_png = pathlib.Path(caminho_png)
    c_pdf = pathlib.Path(caminho_pdf)
    c_png.parent.mkdir(parents=True, exist_ok=True)
    c_pdf.parent.mkdir(parents=True, exist_ok=True)

    quadro_box = box(x_min, y_min, x_max, y_max)
    estados_q = gpd.clip(estados_raw, quadro_box)
    links_q = gpd.clip(gdf_links, quadro_box)

    # Postos projetados
    pts_geom = [Point(float(p["lon"]), float(p["lat"])) for p in postos]
    pts_5880 = gpd.GeoSeries(pts_geom, crs="EPSG:4674").to_crs(CRS_METRICO)
    pts_x = [pt.x for pt in pts_5880]
    pts_y = [pt.y for pt in pts_5880]

    largura_in = LARGURA_CM / 2.54
    altura_in = ALTURA_CM / 2.54

    fig, axes = plt.subplots(1, 3, figsize=(largura_in, altura_in))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.92, bottom=0.22, wspace=0.03)

    paineis = list(zip(TITULOS_PAINEIS, COLUNAS_CLASSES))

    for idx, (ax, (titulo, col_classe)) in enumerate(zip(axes, paineis)):
        ax.set_facecolor("#ffffff")
        ax.set_title(titulo, fontsize=8.5, fontweight="bold", pad=6)

        # 1. Base estadual
        estados_q.plot(ax=ax, facecolor="#f4f4f0", edgecolor="#c8c7c0", linewidth=0.4, zorder=1)

        # 2. Links rodoviários por classe (ordem crescente de volume para que classes altas fiquem por cima)
        for cls in ORDEM_CLASSES:
            sub = links_q[links_q[col_classe] == cls]
            if not sub.empty:
                sub.plot(
                    ax=ax,
                    color=CORES_VMDA[cls],
                    linewidth=LARGURAS_VMDA[cls],
                    zorder=ZORDERS_VMDA[cls],
                )

        # 3. Postos avaliados (100) como pontos pretos pequenos nos três painéis (Decisão 6)
        ax.scatter(
            pts_x,
            pts_y,
            s=8,
            color="#111111",
            edgecolor="none",
            zorder=5,
        )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.set_axis_off()

    # Camada cartográfica de apoio (reuso estrito de mapa_area_estudo_2024):
    # - Inset no painel 0 (canto inferior esquerdo, sobre oceano/países vizinhos)
    desenhar_inset(axes[0], estados_raw, x_min, y_min, x_max, y_max)

    # - Escala e Norte no painel 2 (canto inferior direito, sobre o oceano Atlântico)
    x_cen, y_esc = desenhar_escala(axes[2], x_max, y_min)
    desenhar_norte(axes[2], x_cen, y_esc)

    # Legenda única abaixo (Decisão 6): 6 colunas x 2 linhas ordenadas por linha
    # Linha 1: 0–1.000, 1.001–2.500, 2.501–5.000, 5.001–7.500, 7.501–10.000, Posto avaliado
    # Linha 2: 10.001–15.000, 15.001–25.000, 25.001–50.000, > 50.000, Sem dado oficial
    elem_posto = Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor="#111111",
        markeredgecolor="none",
        markersize=4.5,
        label=f"Posto avaliado (n = {len(postos)})",
    )
    elem_sem_dado = Line2D(
        [0],
        [0],
        color=CORES_VMDA["sem_dado"],
        lw=LARGURAS_VMDA["sem_dado"],
        label="Sem dado oficial",
    )
    elems_classes = [
        Line2D([0], [0], color=CORES_VMDA[cls], lw=LARGURAS_VMDA[cls], label=cls)
        for cls in CLASSES_VMDA
    ]

    # Matplotlib preenche a grade de legenda por coluna: pareamos (linha 0, linha 1) por coluna
    colunas_legend = [
        (elems_classes[0], elems_classes[5]),  # 0–1.000 / 10.001–15.000
        (elems_classes[1], elems_classes[6]),  # 1.001–2.500 / 15.001–25.000
        (elems_classes[2], elems_classes[7]),  # 2.501–5.000 / 25.001–50.000
        (elems_classes[3], elems_classes[8]),  # 5.001–7.500 / > 50.000
        (elems_classes[4], elem_sem_dado),     # 7.501–10.000 / Sem dado oficial
        (elem_posto, None),                    # Posto avaliado
    ]
    legend_elements = []
    for top, bot in colunas_legend:
        legend_elements.append(top)
        if bot is not None:
            legend_elements.append(bot)

    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=7.5,
        bbox_to_anchor=(0.5, 0.08),
        title="Volume Médio Diário Anual (veículos/dia) e postos avaliados:",
        title_fontsize=8.0,
    )

    # Nota de rodapé (Decisão 6)
    fig.text(
        0.5,
        0.015,
        "Nota: Predição ilustrativa nos links não monitorados; o erro dos modelos foi avaliado só nos postos (validação cruzada).\n"
        "Fontes: DNIT (Camada VGeo 2024; PNCT/VMDa 2024), IBGE (geobr 2019). "
        "Projeção: Policônica / SIRGAS 2000 (EPSG:5880). Trechos fora do quadro omitidos.",
        fontsize=6.5,
        color="#555555",
        ha="center",
        va="bottom",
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


def executar(
    caminho_links_csv: pathlib.Path | str = DEFAULT_LINKS_CSV,
    caminho_postos_csv: pathlib.Path | str = DEFAULT_POSTOS_CSV,
    caminho_png: pathlib.Path | str = DEFAULT_SAIDA_PNG,
    caminho_pdf: pathlib.Path | str = DEFAULT_SAIDA_PDF,
    caminho_prov: pathlib.Path | str = DEFAULT_SAIDA_PROV,
    raw_dir: pathlib.Path = pts.RAW_VMDA_DIR,
    dir_states: pathlib.Path | str = DEFAULT_DIR_STATES,
    gdf_links_pronto: Any | None = None,
    postos_prontos: Sequence[dict[str, Any]] | None = None,
    estados_prontos: Any | None = None,
) -> None:
    """Executa o pipeline da Figura comparativa de VMDa dos modelos (Decisão 6)."""
    import geopandas as gpd

    p_links_csv = pathlib.Path(caminho_links_csv)
    p_postos_csv = pathlib.Path(caminho_postos_csv)

    if not p_links_csv.exists():
        raise FileNotFoundError(f"Arquivo de links de predição ausente: {p_links_csv}")
    if not p_postos_csv.exists():
        raise FileNotFoundError(f"Arquivo de postos avaliados ausente: {p_postos_csv}")

    with open(p_links_csv, encoding="utf-8") as f:
        linhas_links = list(csv.DictReader(f))

    if postos_prontos is not None:
        postos = list(postos_prontos)
    else:
        with open(p_postos_csv, encoding="utf-8") as f:
            postos = list(csv.DictReader(f))

    if len(postos) != 100:
        raise ValueError(f"Esperados 100 postos avaliados, obtidos {len(postos)}")

    # 1. Carrega ou monta o GeoDataFrame dos 2.486 links com classes
    if gdf_links_pronto is not None:
        gdf_links = gdf_links_pronto
    else:
        print("→ Carregando malha VGeo 2024...")
        links_vgeo, _ = pts.ler_camada("2024", raw_dir=raw_dir)
        sel_links = cld.links_malha(links_vgeo, BRS_CL_DNIT)
        if len(sel_links) != 2486:
            raise ValueError(f"Esperados 2.486 links na malha, obtidos {len(sel_links)}")

        pred_map = {str(r["id_pnct"]): r for r in linhas_links}

        geom_list = []
        id_list = []
        cls_ofc = []
        cls_rede = []
        cls_euclid = []

        for lk in sel_links:
            pid = str(lk["id_pnct"])
            geom_list.append(lk["geometry"])
            id_list.append(pid)
            r = pred_map.get(pid, {})

            v_ofc = float(r["vmda_oficial"]) if r.get("vmda_oficial") else None
            cls_ofc.append(classificar_vmda(v_ofc))

            v_rede = float(r["vmda_rede_exp"]) if r.get("vmda_rede_exp") else None
            cls_rede.append(classificar_vmda(v_rede))

            v_euclid = float(r["vmda_euclid_exp"]) if r.get("vmda_euclid_exp") else None
            cls_euclid.append(classificar_vmda(v_euclid))

        gdf_links = gpd.GeoDataFrame(
            {
                "id_pnct": id_list,
                "classe_oficial": cls_ofc,
                "classe_rede_exp": cls_rede,
                "classe_euclid_exp": cls_euclid,
            },
            geometry=geom_list,
            crs=CRS_METRICO,
        )

    # 2. Quadro delimitador projetado EPSG:5880
    caixa = caixa_com_margem(postos, margem=MARGEM_GRAUS)
    x_min, y_min, x_max, y_max = calcular_quadro_5880(caixa)
    quadro_bounds = (x_min, y_min, x_max, y_max)

    # 3. Base de UFs
    if estados_prontos is not None:
        estados_raw = estados_prontos
    else:
        estados_raw = carregar_estados(dir_states)

    # 4. Desenha o mapa e salva PNG e PDF
    print(f"→ Gerando PNG e PDF em {caminho_png}...")
    desenhar_mapa_modelos_2024(
        gdf_links=gdf_links,
        postos=postos,
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        estados_raw=estados_raw,
        caminho_png=caminho_png,
        caminho_pdf=caminho_pdf,
    )

    # 5. Gera proveniência .prov.json
    print(f"→ Gravando metadados de proveniência em {caminho_prov}...")
    # Recupera metadados do VGeo do manifest do pnct-vmda
    with open(DEFAULT_PNCT_DIR / "manifest.json", encoding="utf-8") as f:
        manifest_pnct = json.load(f)
    ent_vgeo = next(
        v for v in manifest_pnct["arquivos"]
        if v.get("arquivo_local") == "raw/pnct-vmda/vmda_modelagem_2024.zip"
    )
    fonte_url = str(ent_vgeo.get("url", ""))
    fonte_data_acesso = str(ent_vgeo.get("data_acesso", ""))

    dados_plotados = montar_dados_plotados(linhas_links)
    prov = prov_grafico_modelos(
        caminho_csv=p_links_csv,
        caminho_png=caminho_png,
        caminho_pdf=caminho_pdf,
        dados_plotados=dados_plotados,
        quadro_bounds=quadro_bounds,
        fonte_url=fonte_url,
        fonte_data_acesso=fonte_data_acesso,
    )

    pathlib.Path(caminho_prov).parent.mkdir(parents=True, exist_ok=True)
    with open(caminho_prov, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print("✓ Mapa comparativo gerado com sucesso!")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera figura de comparação de VMDa dos modelos 2024.")
    parser.add_argument("--links-csv", type=pathlib.Path, default=DEFAULT_LINKS_CSV)
    parser.add_argument("--postos-csv", type=pathlib.Path, default=DEFAULT_POSTOS_CSV)
    parser.add_argument("--png", type=pathlib.Path, default=DEFAULT_SAIDA_PNG)
    parser.add_argument("--pdf", type=pathlib.Path, default=DEFAULT_SAIDA_PDF)
    parser.add_argument("--prov", type=pathlib.Path, default=DEFAULT_SAIDA_PROV)
    args = parser.parse_args(argv)

    executar(
        caminho_links_csv=args.links_csv,
        caminho_postos_csv=args.postos_csv,
        caminho_png=args.png,
        caminho_pdf=args.pdf,
        caminho_prov=args.prov,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
