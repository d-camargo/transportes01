"""Praças de pedágio da ANTT e da ARTESP como CONTEXTO no mapa da área de estudo (PNCT-VMDa).

As praças são só contexto visual e descritivo: não entram em nenhum modelo,
métrica ou recorte. Este módulo seleciona as praças que ficam a até a tolerância
da malha dos corredores (distância à geometria real, em EPSG:5880), conta uma vez
as praças de dois sentidos no mesmo ponto (mesma coordenada até TOL_DUP_M) e
desenha a camada.

Origens e regras:
- ANTT (`bases/antt-volume-pedagio`): a BR vem do cadastro; entra se a BR está entre as 10 e a
  praça está a até a tolerância da malha da própria BR.
- ARTESP (`bases/artesp-volume-pedagio`): o KMZ traz a rodovia ESTADUAL, não a BR. A praça só
  entra se a rodovia do KMZ for a estadual coincidente (`est_coinc` da camada dos corredores)
  com uma das 10 BRs, e a distância é medida só até os links da BR que têm essa rodovia em
  `est_coinc`. Isso exclui, por regra, praças e pórticos do Rodoanel (SP-021) que passam
  perto da BR-050 sem serem a BR-050; a BR da praça é a que a geometria indica.
- Tolerância por origem da coordenada: 1.000 m só para praça ANTT cuja coordenada veio do CSV
  bruto do cadastro (arredondado a 2 casas decimais, ~1 km de erro); 200 m para o resto
  (coordenada do casamento, KMZ da ANTT, KMZ da ARTESP). A tolerância aplicada vai no CSV.

Topo stdlib-only; shapely, pyproj e matplotlib são importados de forma lazy.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CADASTRO_CSV: pathlib.Path = ROOT / "raw" / "antt-volume-pedagio" / "dados-dos-praas-de-pedgio.csv"
DEFAULT_CADASTRO_KMZ: pathlib.Path = ROOT / "raw" / "antt-volume-pedagio" / "praca-de-pedagio.kmz"
DEFAULT_MANIFEST_ANTT: pathlib.Path = ROOT / "bases" / "antt-volume-pedagio" / "manifest.json"
DEFAULT_CASAMENTO_PRACA_CSV: pathlib.Path = (
    ROOT / "bases" / "antt-volume-pedagio" / "resultados" / "casamento_praca_2024.csv"
)

DEFAULT_CASAMENTO_ARTESP_CSV: pathlib.Path = (
    ROOT / "bases" / "artesp-volume-pedagio" / "resultados" / "casamento_praca_2024.csv"
)

LIMITE_MALHA_M: float = 200.0
# Coordenada de praça ANTT vinda do CSV bruto (2 casas decimais): erro de ~1 km, tolerância maior.
TOLERANCIA_POR_COORD_ORIGEM_ANTT: dict[str, float] = {"csv_bruto": 1000.0}
TOL_DUP_M: float = 1.0
# CSV e KMZ do cadastro que divergem mais que isto: conflito, a coordenada não é recuperada.
LIMITE_CONFLITO_CADASTRO_M: float = 1000.0
CRS_METRICO: str = "EPSG:5880"

COR_PRACA: str = "#2c7bb6"
COR_BORDA_PRACA: str = "#08306b"
S_PRACA: int = 16

NOTA_CONTEXTO: str = (
    "Praças de pedágio ANTT e ARTESP são apenas contexto: não entram em nenhum modelo nem métrica."
)

COLUNAS_CSV_PRACAS: tuple[str, ...] = (
    "br",
    "origem",
    "praca",
    "concessionaria",
    "codigo_snv",
    "rodovia",
    "lon",
    "lat",
    "status",
    "motivo",
    "dist_malha_m",
    "tolerancia_m",
    "coord_origem",
    "coord_motivo",
    "papel",
)


def normalizar_br(valor: Any) -> str:
    """Normaliza o número da BR para 3 dígitos ('50' -> '050'); vazio se não numérico."""
    s = str(valor).strip()
    if not s.isdigit():
        return ""
    return s.zfill(3)


def ler_pracas(caminho: pathlib.Path | str = DEFAULT_CASAMENTO_PRACA_CSV) -> list[dict[str, Any]]:
    """Lê casamento_praca_2024.csv: uma praça por linha, com lat/lon (None se ausente) e BR normalizada."""
    pracas: list[dict[str, Any]] = []
    with open(caminho, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                lat: float | None = float(r["lat"])
                lon: float | None = float(r["lon"])
            except (KeyError, ValueError):
                lat = lon = None  # fica na lista para ser contada como 'sem_coordenada'
            pracas.append({
                "br": normalizar_br(r.get("br", "")),
                "praca": str(r.get("praca", "")).strip(),
                "concessionaria": str(r.get("concessionaria", "")).strip(),
                "codigo_snv": str(r.get("codigo_snv", "")).strip(),
                "lat": lat,
                "lon": lon,
                "coord_origem": "casamento" if lat is not None else "",
                "origem": "ANTT",
            })
    return pracas


def ler_pracas_artesp(caminho: pathlib.Path | str = DEFAULT_CASAMENTO_ARTESP_CSV) -> list[dict[str, Any]]:
    """Lê o casamento_praca_2024.csv da base ARTESP: uma praça por linha, só as `casada` (com ponto).

    `br` fica vazio (o KMZ traz a rodovia estadual; a BR sai da geometria em `selecionar_pracas`).
    As `sem_kmz` não têm localização e não entram na lista (a base já as contabiliza).
    """
    pracas: list[dict[str, Any]] = []
    with open(caminho, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("status") != "casada":
                continue
            pracas.append({
                "br": "",
                "praca": f"{r['lote']} {r['praca']}".strip(),
                "concessionaria": str(r.get("lote", "")).strip(),
                "codigo_snv": "",
                "rodovia": str(r.get("rodovia", "")).strip(),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "coord_origem": str(r.get("coord_origem", "")).strip() or "kmz_artesp",
                "origem": "ARTESP",
            })
    return pracas


def tolerancia_m(praca: Mapping[str, Any], limite_m: float = LIMITE_MALHA_M) -> float:
    """Tolerância de distância à malha: 1.000 m para praça ANTT com coordenada do CSV bruto
    (arredondada a 2 casas); `limite_m` (200 m) para todas as outras."""
    if str(praca.get("origem", "ANTT")) == "ANTT":
        return TOLERANCIA_POR_COORD_ORIGEM_ANTT.get(str(praca.get("coord_origem", "")), limite_m)
    return limite_m


def rodovias_est_coinc(valor: Any) -> set[str]:
    """Rodovias estaduais de um `est_coinc` do SNV: 'SP-330' -> {'SP-330'}; 'SP-055/193' ->
    {'SP-055', 'SP-193'}; 'Alienado', 'Municipal', vazio ou NaN -> conjunto vazio."""
    import re

    m = re.match(r"^\s*([A-Z]{2})-(\d{3})((?:/\d{3})*)\s*$", str(valor))
    if not m:
        return set()
    uf = m.group(1)
    return {f"{uf}-{m.group(2)}"} | {f"{uf}-{n}" for n in m.group(3).split("/") if n}


def _distancia_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distância esférica (haversine) em metros; basta para decidir conflito de 1 km."""
    from math import asin, cos, radians, sin, sqrt

    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * 6_371_000.0 * asin(sqrt(a))


def _casamento_antt() -> Any:
    """Importa `antt_pedagio_casamento` (parse_csv_cadastro, parse_kmz, casar_nome, norm), lazy."""
    try:
        from bin import antt_pedagio_casamento as m
    except ImportError:  # chamado com bin/ no sys.path (testes)
        import antt_pedagio_casamento as m  # type: ignore[no-redef]
    return m


def _sha256(caminho: pathlib.Path) -> str:
    return hashlib.sha256(pathlib.Path(caminho).read_bytes()).hexdigest()


def conferir_sha_cadastro(
    caminhos: Sequence[pathlib.Path | str],
    manifest: pathlib.Path | str = DEFAULT_MANIFEST_ANTT,
) -> dict[str, str]:
    """Confere o sha256 dos brutos do cadastro contra o manifest da base ANTT; devolve {nome: sha256}.

    Arquivo ausente do manifest ou com hash divergente é erro duro (proveniência).
    """
    entradas = {
        pathlib.PurePosixPath(a["arquivo_local"]).name: a["sha256"]
        for a in json.loads(pathlib.Path(manifest).read_text(encoding="utf-8")).get("arquivos", [])
    }
    shas: dict[str, str] = {}
    for c in caminhos:
        c = pathlib.Path(c)
        sha = _sha256(c)
        if entradas.get(c.name) != sha:
            raise ValueError(f"sha256 de {c.name} diverge do manifest da base ANTT ({manifest})")
        shas[c.name] = sha
    return shas


def completar_coordenadas(
    pracas: Sequence[Mapping[str, Any]],
    linhas_csv: Sequence[Mapping[str, Any]],
    linhas_kmz: Sequence[Mapping[str, Any]],
    limite_conflito_m: float = LIMITE_CONFLITO_CADASTRO_M,
) -> list[dict[str, Any]]:
    """Preenche lat/lon das praças sem coordenada a partir do cadastro bruto da ANTT (CSV e KMZ).

    Só mexe nas praças com lat/lon None; o casamento por nome é o da base ANTT
    (`casar_nome`). Regras: só uma fonte tem coordenada -> usa essa; as duas têm e
    distam até `limite_conflito_m` -> usa o KMZ (6 casas decimais; o CSV vem às vezes
    arredondado a 2); as duas têm e distam mais -> não recupera (`coord_motivo` =
    'coord_conflito_csv_kmz'). Quem não casa no cadastro fica sem coordenada
    (`coord_motivo` = 'sem_cadastro' ou 'cadastro_sem_coordenada'). A coordenada
    recuperada ainda passa pelo teste de 200 m da malha em `selecionar_pracas`.
    """
    m = _casamento_antt()
    csv_by_pair = {(m.norm(r.get("concessionaria")), m.norm(r.get("praca_de_pedagio"))): r for r in linhas_csv}
    csv_by_name: dict[str, list[Mapping[str, Any]]] = {}
    for r in linhas_csv:
        csv_by_name.setdefault(m.norm(r.get("praca_de_pedagio")), []).append(r)
    kmz_by_pair = {(m.norm(r.get("concession")), m.norm(r.get("praca_de_p"))): r for r in linhas_kmz}
    kmz_by_name: dict[str, list[Mapping[str, Any]]] = {}
    for r in linhas_kmz:
        kmz_by_name.setdefault(m.norm(r.get("praca_de_p")), []).append(r)

    saida: list[dict[str, Any]] = []
    for p in pracas:
        d = dict(p)
        if d.get("lat") is not None and d.get("lon") is not None:
            saida.append(d)
            continue
        _, rc, rk = m.casar_nome(
            d.get("concessionaria", ""), d.get("praca", ""), csv_by_pair, kmz_by_pair, csv_by_name, kmz_by_name
        )
        cs = rc if rc is not None and "coord_lat" in rc else None
        ks = rk if rk is not None and "coord_lat" in rk else None
        if rc is None and rk is None:
            d["coord_motivo"] = "sem_cadastro"
        elif cs is None and ks is None:
            d["coord_motivo"] = "cadastro_sem_coordenada"
        elif cs is not None and ks is not None:
            dist = _distancia_m(cs["coord_lat"], cs["coord_lon"], ks["coord_lat"], ks["coord_lon"])
            if dist <= limite_conflito_m:
                d["lat"], d["lon"], d["coord_origem"] = ks["coord_lat"], ks["coord_lon"], "kmz_bruto"
            else:
                d["coord_motivo"] = "coord_conflito_csv_kmz"
        elif ks is not None:
            d["lat"], d["lon"], d["coord_origem"] = ks["coord_lat"], ks["coord_lon"], "kmz_bruto"
        else:
            d["lat"], d["lon"], d["coord_origem"] = cs["coord_lat"], cs["coord_lon"], "csv_bruto"
        saida.append(d)
    return saida


def selecionar_pracas(
    pracas: Sequence[Mapping[str, Any]],
    geoms_por_br: Mapping[str, Sequence[Any]],
    brs_alvo: Sequence[str],
    limite_m: float = LIMITE_MALHA_M,
    tol_dup_m: float = TOL_DUP_M,
    geoms_coinc: Mapping[str, Mapping[str, Sequence[Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Separa praças em (entram, fora, duplicatas).

    Cada praça precisa de `x`, `y` (metros, EPSG:5880) e, se for ANTT, `br`. `geoms_por_br`
    mapeia a BR (3 dígitos) às geometrias da malha dela. Toda praça devolvida leva `origem`
    ('ANTT' se ausente) e `tolerancia_m` (ver `tolerancia_m`). Regras, ANTT:
    1. BR fora das 10 -> fora, motivo 'br_fora_dos_10';
    1b. sem coordenada (x ou y None) -> fora, motivo 'sem_coordenada';
    2. mesma BR e coordenada a até tol_dup_m de uma praça já vista -> duplicata
       (conta uma vez; não é "fora");
    3. distância à malha da BR > tolerância -> fora, motivo 'longe_da_malha'.
    ARTESP (`origem` == 'ARTESP', sem BR; `rodovia` estadual do KMZ; exige `geoms_coinc[br][rodovia]`
    = geometrias dos links da BR cujo `est_coinc` contém a rodovia):
    1. sem rodovia no KMZ -> fora, 'sem_rodovia_no_kmz';
    2. rodovia que não é coincidente com nenhuma das 10 BRs -> fora, 'rodovia_nao_coincidente_com_as_10';
    3. a BR é a de menor distância entre as BRs coincidentes com a rodovia; a distância é medida
       só até os links coincidentes; duplicata e tolerância como na ANTT.
    As praças que entram levam `dist_malha_m`.
    """
    import shapely

    alvo = {normalizar_br(b) for b in brs_alvo}
    arvores: dict[Any, Any] = {}
    entram: list[dict[str, Any]] = []
    fora: list[dict[str, Any]] = []
    dups: list[dict[str, Any]] = []
    vistas: dict[str, list[tuple[float, float]]] = {}

    def dist_a(chave: Any, geoms: Sequence[Any], pt: Any) -> float:
        gs = list(geoms)
        if not gs:
            return float("inf")
        if chave not in arvores:
            arvores[chave] = (shapely.STRtree(gs), gs)
        arvore, lista = arvores[chave]
        return float(pt.distance(lista[int(arvore.nearest(pt))]))

    for p in pracas:
        d = dict(p)
        d.setdefault("origem", "ANTT")
        d["tolerancia_m"] = tolerancia_m(d, limite_m)
        artesp = d["origem"] == "ARTESP"
        br = normalizar_br(d.get("br", ""))
        d["br"] = br
        if not artesp and br not in alvo:
            d["motivo"] = "br_fora_dos_10"
            fora.append(d)
            continue
        if d.get("x") is None or d.get("y") is None:
            d["motivo"] = "sem_coordenada"
            fora.append(d)
            continue
        x, y = float(d["x"]), float(d["y"])
        pt = shapely.Point(x, y)
        if artesp:
            rodovia = str(d.get("rodovia", "")).strip()
            if not rodovia:
                d["motivo"] = "sem_rodovia_no_kmz"
                fora.append(d)
                continue
            candidatas = sorted(b for b in alvo if rodovia in (geoms_coinc or {}).get(b, {}))
            if not candidatas:
                d["motivo"] = "rodovia_nao_coincidente_com_as_10"
                fora.append(d)
                continue
            dists = {b: dist_a((b, rodovia), geoms_coinc[b][rodovia], pt) for b in candidatas}  # type: ignore[index]
            br = min(candidatas, key=lambda b: (dists[b], b))
            d["br"] = br
            dist = dists[br]
        else:
            dist = float("nan")  # calculado depois do teste de duplicata (ANTT)
        if any(((x - vx) ** 2 + (y - vy) ** 2) ** 0.5 <= tol_dup_m for vx, vy in vistas.get(br, [])):
            d["motivo"] = "duplicata_mesmo_ponto"
            dups.append(d)
            continue
        vistas.setdefault(br, []).append((x, y))
        if not artesp:
            dist = dist_a(br, geoms_por_br.get(br, []), pt)
        d["dist_malha_m"] = dist
        if dist <= d["tolerancia_m"]:
            entram.append(d)
        else:
            d["motivo"] = "longe_da_malha"
            fora.append(d)
    return entram, fora, dups


def contar_por_br(
    entram: Sequence[Mapping[str, Any]],
    fora: Sequence[Mapping[str, Any]],
    brs_alvo: Sequence[str],
) -> list[dict[str, Any]]:
    """Resumo por BR alvo: quantas entram (total e por origem) e quantas ficam fora com BR conhecida."""
    linhas = []
    for b in sorted(normalizar_br(x) for x in brs_alvo):
        no_br = [p for p in entram if p["br"] == b]
        linhas.append({
            "br": b,
            "n_entram": len(no_br),
            "n_entram_antt": sum(1 for p in no_br if p.get("origem", "ANTT") == "ANTT"),
            "n_entram_artesp": sum(1 for p in no_br if p.get("origem") == "ARTESP"),
            "n_fora": sum(1 for p in fora if p["br"] == b),
        })
    return linhas


def projetar_pracas(pracas: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Acrescenta x,y em EPSG:5880 às praças (lat/lon em EPSG:4326)."""
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", CRS_METRICO, always_xy=True)
    saida = []
    for p in pracas:
        d = dict(p)
        if d.get("lon") is None or d.get("lat") is None:
            d["x"] = d["y"] = None
        else:
            d["x"], d["y"] = tr.transform(float(d["lon"]), float(d["lat"]))
        saida.append(d)
    return saida


def geoms_por_br_de_gdf(gdf_malha: Any) -> dict[str, list[Any]]:
    """Agrupa as geometrias da malha mantida (GeoDataFrame em EPSG:5880, coluna vl_br) por BR."""
    out: dict[str, list[Any]] = {}
    for br, geom in zip(gdf_malha["vl_br"].astype(str).str.zfill(3), gdf_malha.geometry):
        if geom is not None and not geom.is_empty:
            out.setdefault(br, []).append(geom)
    return out


def geoms_coinc_de_gdf(gdf_malha: Any) -> dict[str, dict[str, list[Any]]]:
    """Geometrias da malha mantida por BR e por rodovia estadual coincidente (`est_coinc`).

    {br: {'SP-330': [geoms dos links da BR cujo est_coinc contém SP-330]}}. Exige a coluna
    `est_coinc` (erro claro se faltar: sem ela não há como aplicar a regra das praças ARTESP).
    """
    if "est_coinc" not in gdf_malha.columns:
        raise KeyError("malha sem a coluna 'est_coinc': necessária para casar praças ARTESP com as BRs")
    out: dict[str, dict[str, list[Any]]] = {}
    for br, est, geom in zip(gdf_malha["vl_br"].astype(str).str.zfill(3), gdf_malha["est_coinc"], gdf_malha.geometry):
        if geom is None or geom.is_empty:
            continue
        for rod in rodovias_est_coinc(est):
            out.setdefault(br, {}).setdefault(rod, []).append(geom)
    return out


def preparar_pracas_contexto(
    gdf_malha: Any,
    brs_alvo: Sequence[str],
    caminho_csv_pracas: pathlib.Path | str = DEFAULT_CASAMENTO_PRACA_CSV,
    caminho_cadastro_csv: pathlib.Path | str | None = None,
    caminho_cadastro_kmz: pathlib.Path | str | None = None,
    caminho_manifest_antt: pathlib.Path | str = DEFAULT_MANIFEST_ANTT,
    caminho_csv_artesp: pathlib.Path | str | None = DEFAULT_CASAMENTO_ARTESP_CSV,
) -> dict[str, Any]:
    """Lê, projeta e seleciona as praças (ANTT e ARTESP) sobre a malha mantida; devolve
    entram/fora/dups/resumo. `caminho_csv_artesp=None` desliga a ARTESP (só ANTT).

    Se `caminho_cadastro_csv` e `caminho_cadastro_kmz` vierem, as praças sem lat/lon no
    casamento tentam recuperar a coordenada do cadastro bruto da ANTT (sha256 conferido
    contra o manifest); o CSV versionado do casamento não é alterado.
    """
    brutas = ler_pracas(caminho_csv_pracas)
    cadastro: dict[str, Any] | None = None
    if caminho_cadastro_csv is not None and caminho_cadastro_kmz is not None:
        shas = conferir_sha_cadastro([caminho_cadastro_csv, caminho_cadastro_kmz], caminho_manifest_antt)
        m = _casamento_antt()
        sem_antes = sum(1 for p in brutas if p["lat"] is None)
        brutas = completar_coordenadas(
            brutas, m.parse_csv_cadastro(pathlib.Path(caminho_cadastro_csv)), m.parse_kmz(pathlib.Path(caminho_cadastro_kmz))
        )
        cadastro = {
            "csv": str(caminho_cadastro_csv),
            "kmz": str(caminho_cadastro_kmz),
            "sha256": shas,
            "sem_coordenada_no_casamento": sem_antes,
            "recuperadas": sum(1 for p in brutas if p.get("coord_origem") in ("csv_bruto", "kmz_bruto")),
        }
    artesp: dict[str, Any] | None = None
    if caminho_csv_artesp is not None:
        pr_artesp = ler_pracas_artesp(caminho_csv_artesp)
        artesp = {"caminho": str(caminho_csv_artesp), "sha256": _sha256(pathlib.Path(caminho_csv_artesp)),
                  "lidas": len(pr_artesp)}
        brutas = brutas + pr_artesp
    proj = projetar_pracas(brutas)
    entram, fora, dups = selecionar_pracas(
        proj, geoms_por_br_de_gdf(gdf_malha), brs_alvo,
        geoms_coinc=geoms_coinc_de_gdf(gdf_malha) if artesp is not None else None,
    )
    return {
        "entram": entram,
        "fora": fora,
        "duplicatas": dups,
        "resumo_por_br": contar_por_br(entram, fora, brs_alvo),
        "n_lidas": len(brutas),
        "caminho_csv_pracas": str(caminho_csv_pracas),
        "cadastro_bruto": cadastro,
        "artesp": artesp,
    }


def escrever_csv_pracas(
    resultado: Mapping[str, Any],
    caminho_csv: pathlib.Path | str,
    script: str = "bin/pnct_pracas_contexto.py",
) -> pathlib.Path:
    """Grava o CSV das praças (todas, com status) e o .prov.json declarando 'só contexto'."""
    p = pathlib.Path(caminho_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    linhas = []
    for status, lista in (
        ("entra", resultado["entram"]),
        ("fora", resultado["fora"]),
        ("duplicata", resultado["duplicatas"]),
    ):
        for q in lista:
            dist = q.get("dist_malha_m")
            tol = q.get("tolerancia_m")
            linhas.append({
                "br": q["br"],
                "origem": q.get("origem", "ANTT"),
                "praca": q.get("praca", ""),
                "concessionaria": q.get("concessionaria", ""),
                "codigo_snv": q.get("codigo_snv", ""),
                "rodovia": q.get("rodovia", ""),
                "lon": "" if q.get("lon") is None else f"{q['lon']:.6f}",
                "lat": "" if q.get("lat") is None else f"{q['lat']:.6f}",
                "status": status,
                "motivo": q.get("motivo", ""),
                "dist_malha_m": "" if dist is None or dist == float("inf") else f"{dist:.1f}",
                "tolerancia_m": "" if tol is None else f"{tol:.0f}",
                "coord_origem": q.get("coord_origem", ""),
                "coord_motivo": q.get("coord_motivo", ""),
                "papel": "contexto_nao_entra_em_modelo",
            })
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS_CSV_PRACAS, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    prov = {
        "script": script,
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "nota": NOTA_CONTEXTO,
        "entradas": {
            "casamento_praca_2024_antt": {"caminho": str(resultado.get("caminho_csv_pracas", ""))},
            "casamento_praca_2024_artesp": resultado.get("artesp"),
        },
        "constantes": {
            "limite_malha_m": LIMITE_MALHA_M,
            "tolerancia_por_coord_origem_antt_m": TOLERANCIA_POR_COORD_ORIGEM_ANTT,
            "tol_dup_m": TOL_DUP_M,
            "crs_metrico": CRS_METRICO,
        },
        "contagens": {
            "lidas": resultado["n_lidas"],
            "entram": len(resultado["entram"]),
            "fora": len(resultado["fora"]),
            "duplicatas": len(resultado["duplicatas"]),
            "entram_por_origem": {
                o: sum(1 for q in resultado["entram"] if q.get("origem", "ANTT") == o) for o in ("ANTT", "ARTESP")
            },
            "entram_com_tolerancia_ampliada": sum(
                1 for q in resultado["entram"] if q.get("tolerancia_m", LIMITE_MALHA_M) > LIMITE_MALHA_M
            ),
            "por_br": list(resultado["resumo_por_br"]),
        },
        "cadastro_bruto": resultado.get("cadastro_bruto"),
        "csv_sha256": sha,
        "sha256": sha,
        "linhas": len(linhas),
    }
    p.with_suffix(".prov.json").write_text(
        json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return p


def desenhar_pracas(ax: Any, pracas: Sequence[Mapping[str, Any]], zorder: int = 5) -> None:
    """Triângulos azuis (forma distinta do círculo dos postos, legível em escala de cinza)."""
    if not pracas:
        return
    ax.scatter(
        [p["x"] for p in pracas],
        [p["y"] for p in pracas],
        s=S_PRACA,
        marker="^",
        color=COR_PRACA,
        edgecolor=COR_BORDA_PRACA,
        linewidth=0.5,
        alpha=0.9,
        zorder=zorder,
    )


def elemento_legenda_praca(n: int, n_antt: int | None = None, n_artesp: int | None = None) -> Any:
    """Item de legenda das praças de pedágio (contexto). Com as contagens por origem, o texto é
    'Praça de pedágio ANTT/ARTESP, contexto (n = N)'; sem elas, só ANTT (compatibilidade)."""
    from matplotlib.lines import Line2D

    if n_antt is None and n_artesp is None:
        rotulo = f"Praça de pedágio ANTT, contexto (n = {n})"
    else:
        rotulo = f"Praça de pedágio ANTT/ARTESP, contexto (n = {n})"
    return Line2D(
        [0],
        [0],
        marker="^",
        color="none",
        markerfacecolor=COR_PRACA,
        markeredgecolor=COR_BORDA_PRACA,
        markeredgewidth=0.5,
        markersize=5.0,
        label=rotulo,
    )
