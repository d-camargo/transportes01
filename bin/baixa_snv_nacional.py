#!/usr/bin/env python3
"""Baixa a malha federal nacional completa do DNIT (SNV 202507a) via WFS INDE (Decisão 1).

Baixa DNIT:snv_202507a inteiro sem CQL_FILTER de BR para:
  raw/geo-referencia/dnit_snv_nacional_202507a.geojson

Registra url, sha256 e data em:
  - raw/geo-referencia/manifest.json
  - bases/pnct-vmda/manifest.json

Idempotente: se o arquivo já existir com o sha256 esperado, não baixa de novo.
Se o hash divergir de download anterior registrado, é ERRO DURO.
Como o WFS derruba conexões em transferências de >100 MB em requisição única,
o script pagina via startIndex e count (Decisão 1: 'Se o WFS paginar ou limitar,
paginar e relatar').
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DESTINO: pathlib.Path = ROOT / "raw" / "geo-referencia" / "dnit_snv_nacional_202507a.geojson"
DEFAULT_MANIFEST_GEO: pathlib.Path = ROOT / "raw" / "geo-referencia" / "manifest.json"
DEFAULT_MANIFEST_PNCT: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "manifest.json"

WFS_BASE_URL: str = "https://geoservicos.inde.gov.br/geoserver/DNIT/ows"
WFS_TYPE_NAME: str = "DNIT:snv_202507a"
VERSAO_SNV: str = "202507a"
PAGE_SIZE: int = 500
MAX_TENTATIVAS: int = 5
BACKOFF_SEGUNDOS: tuple[int, ...] = (2, 5, 10, 20, 30)

# URL canônica sem paginação (registrada no manifest)
URL_CANONICA: str = (
    f"{WFS_BASE_URL}?service=WFS&version=2.0.0&request=GetFeature"
    f"&typeName={urllib.parse.quote(WFS_TYPE_NAME)}&outputFormat=application%2Fjson&srsName=EPSG%3A4674"
)


def calcular_sha256(caminho: pathlib.Path) -> str:
    """Calcula SHA-256 de um arquivo em disco."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def obter_numero_total_features() -> int:
    """Obtém o número de features esperado usando resultType=hits."""
    url = (
        f"{WFS_BASE_URL}?service=WFS&version=2.0.0&request=GetFeature"
        f"&typeName={urllib.parse.quote(WFS_TYPE_NAME)}&resultType=hits"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "dados-pnct-crawler/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        xml_text = resp.read().decode("utf-8")

    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml_text)
    num_matched = root.attrib.get("numberMatched")
    if num_matched is None:
        raise ValueError(f"Atributo numberMatched não encontrado na resposta WFS: {xml_text[:500]}")
    return int(num_matched)


def baixar_pagina(start_index: int, count: int) -> dict:
    """Baixa uma página de feições com retentativas."""
    url = (
        f"{URL_CANONICA}&startIndex={start_index}&count={count}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "dados-pnct-crawler/1.0"})

    for tentativa in range(MAX_TENTATIVAS):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                content = resp.read().decode("utf-8")
                return json.loads(content)
        except Exception as exc:
            if tentativa + 1 < MAX_TENTATIVAS:
                espera = BACKOFF_SEGUNDOS[min(tentativa, len(BACKOFF_SEGUNDOS) - 1)]
                print(
                    f"Aviso: falha na página startIndex={start_index} ({exc}). "
                    f"Tentativa {tentativa + 1}/{MAX_TENTATIVAS}. Aguardando {espera}s...",
                    file=sys.stderr,
                )
                time.sleep(espera)
            else:
                raise RuntimeError(
                    f"Falha definitiva ao baixar página startIndex={start_index} após {MAX_TENTATIVAS} tentativas: {exc}"
                ) from exc
    raise RuntimeError("Código inalcançável")


def baixar_camada_nacional(
    destino: pathlib.Path,
    page_size: int = PAGE_SIZE,
    forcar: bool = False,
    sha_esperado: str | None = None,
) -> tuple[str, int]:
    """Baixa todas as feições paginando o WFS, grava GeoJSON e retorna (sha256, bytes)."""
    if destino.exists() and not forcar:
        sha_atual = calcular_sha256(destino)
        if sha_esperado is not None and sha_atual == sha_esperado:
            print(f"OK (cache): {destino} já existe e sha256 confere ({sha_atual}).")
            return sha_atual, destino.stat().st_size
        elif sha_esperado is not None and sha_atual != sha_esperado:
            print(
                f"Aviso: {destino} em disco ({sha_atual}) diverge do manifest ({sha_esperado}). "
                "Baixando novamente para validar...",
                file=sys.stderr,
            )

    print("Consultando número total de feições via WFS hits...")
    total_esperado = obter_numero_total_features()
    print(f"Total esperado: {total_esperado} feições. Paginando com count={page_size}...")

    todas_feicoes: list[dict] = []
    start_index = 0
    primeira_resposta: dict | None = None

    while start_index < total_esperado:
        pagina = baixar_pagina(start_index, page_size)
        if primeira_resposta is None:
            primeira_resposta = pagina

        feicoes_pag = pagina.get("features", [])
        if not feicoes_pag:
            break

        todas_feicoes.extend(feicoes_pag)
        print(f"  Progresso: baixadas {len(todas_feicoes)}/{total_esperado} feições...")
        start_index += len(feicoes_pag)

    if len(todas_feicoes) != total_esperado:
        raise RuntimeError(
            f"ERRO: esperava {total_esperado} feições, mas recebeu {len(todas_feicoes)}."
        )

    # Validar unicidade dos IDs
    ids_vistos = set()
    for f in todas_feicoes:
        fid = f.get("id")
        if fid in ids_vistos:
            raise RuntimeError(f"ERRO: ID duplicado nas feições WFS: {fid}")
        ids_vistos.add(fid)

    geojson_final = {
        "type": "FeatureCollection",
        "totalFeatures": total_esperado,
        "numberMatched": total_esperado,
        "numberReturned": total_esperado,
        "crs": (primeira_resposta or {}).get("crs", {
            "type": "name",
            "properties": {"name": "urn:ogc:def:crs:EPSG::4674"},
        }),
        "features": todas_feicoes,
    }

    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destino.with_name(destino.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as out:
        json.dump(geojson_final, out, separators=(",", ":"))

    sha_novo = calcular_sha256(tmp_path)
    if sha_esperado is not None and sha_novo != sha_esperado:
        tmp_path.unlink(missing_ok=True)
        raise SystemExit(
            f"ERRO DURO: dnit_snv_nacional mudou na fonte — hash gravado no manifest era "
            f"{sha_esperado}, hash baixado agora é {sha_novo}. Revise conscientemente antes de atualizar."
        )

    tmp_path.replace(destino)
    tam_bytes = destino.stat().st_size
    print(f"Download concluído: {destino} ({tam_bytes} bytes, sha256={sha_novo}).")
    return sha_novo, tam_bytes


def atualizar_manifests(
    destino: pathlib.Path,
    sha256_val: str,
    tam_bytes: int,
    manifest_geo_path: pathlib.Path = DEFAULT_MANIFEST_GEO,
    manifest_pnct_path: pathlib.Path = DEFAULT_MANIFEST_PNCT,
) -> None:
    """Atualiza atomicamente os manifests de geo-referência e do PNCT-VMDa."""
    agora_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    agora_data = agora_iso.split("T")[0]

    try:
        rel_path = str(destino.relative_to(ROOT))
    except ValueError:
        rel_path = str(destino)

    # 1. Manifest geo-referência
    if manifest_geo_path.exists():
        with open(manifest_geo_path, "r", encoding="utf-8") as f:
            m_geo = json.load(f)
    else:
        m_geo = {"slug": "geo-referencia", "arquivos": {}}

    m_geo.setdefault("arquivos", {})["dnit_snv_nacional"] = {
        "arquivo_local": rel_path,
        "baixado_em": agora_iso,
        "fonte": "DNIT/SNV via WFS INDE (geoservicos.inde.gov.br)",
        "sha256": sha256_val,
        "type_name": WFS_TYPE_NAME,
        "url": URL_CANONICA,
        "versao_snv": VERSAO_SNV,
        "nota": "rede federal nacional completa (todas as BRs, sem CQL_FILTER), 7626 trechos — insumo da linhagem malha_existente do PNCT-VMDa",
    }

    tmp_geo = manifest_geo_path.with_name(manifest_geo_path.name + ".tmp")
    with open(tmp_geo, "w", encoding="utf-8") as f:
        json.dump(m_geo, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    tmp_geo.replace(manifest_geo_path)
    print(f"Manifest atualizado: {manifest_geo_path}")

    # 2. Manifest PNCT-VMDa
    if manifest_pnct_path.exists():
        with open(manifest_pnct_path, "r", encoding="utf-8") as f:
            m_pnct = json.load(f)
    else:
        m_pnct = {"slug": "pnct-vmda", "arquivos": []}

    arquivos_pnct = m_pnct.setdefault("arquivos", [])
    entrada_existente = next(
        (a for a in arquivos_pnct if a.get("arquivo_local") == rel_path),
        None,
    )
    if entrada_existente is not None:
        if entrada_existente.get("sha256") != sha256_val:
            raise SystemExit(
                f"ERRO DURO: SHA-256 no manifest PNCT ({entrada_existente.get('sha256')}) "
                f"diverge do hash baixado ({sha256_val})."
            )
        entrada_existente["tamanho_bytes"] = tam_bytes
        entrada_existente["data_acesso"] = agora_data
    else:
        arquivos_pnct.append({
            "ano": 2025,
            "url": URL_CANONICA,
            "arquivo_local": rel_path,
            "tamanho_bytes": tam_bytes,
            "sha256": sha256_val,
            "data_acesso": agora_data,
            "formato": "GEOJSON",
            "tabela_origem": "DNIT:snv_202507a (WFS INDE), malha federal nacional completa, 7626 trechos",
        })

    tmp_pnct = manifest_pnct_path.with_name(manifest_pnct_path.name + ".tmp")
    with open(tmp_pnct, "w", encoding="utf-8") as f:
        json.dump(m_pnct, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp_pnct.replace(manifest_pnct_path)
    print(f"Manifest atualizado: {manifest_pnct_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destino", type=pathlib.Path, default=DEFAULT_DESTINO)
    parser.add_argument("--manifest-geo", type=pathlib.Path, default=DEFAULT_MANIFEST_GEO)
    parser.add_argument("--manifest-pnct", type=pathlib.Path, default=DEFAULT_MANIFEST_PNCT)
    parser.add_argument("--page-size", type=int, default=PAGE_SIZE)
    parser.add_argument("--refazer", action="store_true", help="Força novo download mesmo com cache")
    args = parser.parse_args(argv)

    # Obter sha esperado do manifest se existir
    sha_esperado = None
    if args.manifest_geo.exists():
        with open(args.manifest_geo, "r", encoding="utf-8") as f:
            m = json.load(f)
            sha_esperado = m.get("arquivos", {}).get("dnit_snv_nacional", {}).get("sha256")

    sha_final, tam_bytes = baixar_camada_nacional(
        args.destino,
        page_size=args.page_size,
        forcar=args.refazer,
        sha_esperado=sha_esperado,
    )
    atualizar_manifests(
        args.destino,
        sha_final,
        tam_bytes,
        manifest_geo_path=args.manifest_geo,
        manifest_pnct_path=args.manifest_pnct,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
