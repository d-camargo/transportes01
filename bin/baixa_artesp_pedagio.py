#!/usr/bin/env python3
"""Baixa os brutos da base artesp-volume-pedagio para `raw/artesp-volume-pedagio/` e mantém o
`bases/artesp-volume-pedagio/manifest.json`.

Fonte: portal de dados abertos da ARTESP (https://dadosabertos.artesp.sp.gov.br), licença CC-BY.
Só dois conjuntos, e só os recursos da tabela `RECURSOS` (regra fechada, sem consulta ao catálogo):
  - `volume-de-trafego`: "Tráfego nas praças de pedágio por dia em 2024 e 2025" (RAR com um CSV por lote);
  - `malha-rodoviaria`: os 23 KMZ por lote (rodovia, km, sentido e lat/lon das praças).

Idempotente. Para cada recurso:
  - arquivo ausente: baixa (streaming, teto de 100 MB) e registra url, sha256, tamanho e data;
  - arquivo presente: confere o sha256 contra o manifest; hash divergente = ERRO DURO (nada é
    sobrescrito; apague o arquivo à mão só se quiser rebaixar de propósito);
  - arquivo presente SEM entrada no manifest: só é adotado se `raw/artesp-volume-pedagio/manifest.json`
    (o registro local do download original) trouxer a mesma URL e o mesmo sha256; senão, erro.

Uso: python3 bin/baixa_artesp_pedagio.py
"""
from __future__ import annotations

import email.utils
import hashlib
import json
import os
import pathlib
import re
import sys
import urllib.request
from datetime import date
from typing import Any, Callable

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw" / "artesp-volume-pedagio"
MANIFEST_PATH = ROOT / "bases" / "artesp-volume-pedagio" / "manifest.json"
PORTAL = "https://dadosabertos.artesp.sp.gov.br"
UA = "dados-apuracao"
TETO_BYTES = 100 * 1024 * 1024
LICENCA = "cc-by"

DATASETS = {
    "volume-de-trafego": "63017848-7c66-4a35-9c9a-ad4ef855b9c2",
    "malha-rodoviaria": "d60ee312-79b7-4d2c-9049-a1777ef1d377",
}

# (arquivo, conjunto, recurso_id, nome_recurso)
RECURSOS: tuple[tuple[str, str, str, str], ...] = (
    ("volume_trafego_diario_2024.rar", "volume-de-trafego", "e24563e5-126f-4755-a4cb-843cdac98398", "Tráfego nas praças de pedágio por dia em 2024"),
    ("volume_trafego_diario_2025.rar", "volume-de-trafego", "c00f36cf-8d5f-4a98-9600-6bffd71c8196", "Tráfego nas praças de pedágio por dia em 2025"),
    ('l01.kmz', 'malha-rodoviaria', 'b3e0ca4a-fcd2-4d2b-9c5b-28f16f8d119e', 'KMZ Autoban'),
    ('l06.kmz', 'malha-rodoviaria', 'e03b2b0d-059f-4f21-8c61-0e2254372a7b', 'KMZ Intervias'),
    ('l07.kmz', 'malha-rodoviaria', 'c99ae83e-baaf-4150-82d0-5c88e2992791', 'KMZ Rota das Bandeiras'),
    ('l11.kmz', 'malha-rodoviaria', '2eb11203-6ada-434b-9179-8eb933f01634', 'KMZ Renovias'),
    ('l13.kmz', 'malha-rodoviaria', '92e279f4-f80b-4500-9d78-7b2ea206f116', 'KMZ Colinas'),
    ('l16.kmz', 'malha-rodoviaria', 'bd5c740f-d117-45e2-9927-36b89cdfe8c2', 'KMZ Cart'),
    ('l19.kmz', 'malha-rodoviaria', '568bd8d4-66f9-4bb3-acba-e89d52480d1d', 'KMZ ViaRondon'),
    ('l20.kmz', 'malha-rodoviaria', '5fd8fe8f-e122-4170-ba93-a6b93ace1389', 'KMZ SPVias'),
    ('l21.kmz', 'malha-rodoviaria', 'baf90801-af68-45b8-abbb-3541e0cd9b49', 'KMZ Rodovias do Tiete'),
    ('l22.kmz', 'malha-rodoviaria', '0ce6a39a-f83d-4622-9245-025a7d3c15c0', 'KMZ Ecovias Imigrantes'),
    ('l23.kmz', 'malha-rodoviaria', 'e2763c68-6856-4537-a004-f1960d52c31b', 'KMZ Ecovias Leste Paulista'),
    ('l24.kmz', 'malha-rodoviaria', 'a7d37c93-f612-439a-b1af-b809ae71c1b8', 'KMZ Rodoanel'),
    ('l25.kmz', 'malha-rodoviaria', '364f9ddf-bb1d-4853-a3c9-7e3f0cf2c78f', 'KMZ SPMar'),
    ('l26.kmz', 'malha-rodoviaria', '92027973-48ce-406c-ac92-72258fb894e5', 'KMZ SP Serra'),
    ('l27.kmz', 'malha-rodoviaria', 'fc9d9621-2cd3-435b-9903-60435eda73bb', 'KMZ Tamoios'),
    ('l28.kmz', 'malha-rodoviaria', '0d32e861-63bf-4c21-9cea-8b388a718763', 'KMZ Entrevias'),
    ('l29.kmz', 'malha-rodoviaria', '0006bf89-9366-4a6d-943c-4975d0216fc0', 'KMZ ViaPaulista'),
    ('l30.kmz', 'malha-rodoviaria', '2b1728ba-6c29-4c7b-a04d-ac823286804c', 'KMZ Eixo'),
    ('l31.kmz', 'malha-rodoviaria', '96823d5d-f015-47ee-9c52-ddd079e2937a', 'KMZ Noroeste Paulista'),
    ('l32.kmz', 'malha-rodoviaria', '932b32a6-2b22-4bdf-bf51-3c398fe94df7', 'KMZ Novo Litoral'),
    ('l33.kmz', 'malha-rodoviaria', 'f011fa3c-a0b4-43d0-b1ff-571c6cb3044a', 'KMZ Rota Sorocabana'),
    ('l34.kmz', 'malha-rodoviaria', '4e764449-5859-44d2-ac81-945a76e8ca56', 'KMZ Raposo Castello'),
    ('l35.kmz', 'malha-rodoviaria', 'cb23e58e-bae1-4764-9600-805bf2ee0edf', 'KMZ ViaRaposo'),
)


class ProvenienciaErro(RuntimeError):
    """Hash divergente ou arquivo sem proveniência."""


def url_do_recurso(arquivo: str, conjunto: str, recurso_id: str) -> str:
    return f"{PORTAL}/dataset/{DATASETS[conjunto]}/resource/{recurso_id}/download/{arquivo}"


def sha256_arquivo(caminho: pathlib.Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def baixar(url: str, destino: pathlib.Path, timeout: int = 120) -> dict[str, Any]:
    """Baixa `url` para `destino` (via .tmp). Só aceita URL do portal da ARTESP."""
    if not url.startswith(PORTAL + "/"):
        raise ValueError(f"download só do portal da ARTESP: {url}")
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(destino.name + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    h = hashlib.sha256()
    total = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        last_modified = resp.headers.get("Last-Modified", "")
        while chunk := resp.read(1 << 16):
            total += len(chunk)
            if total > TETO_BYTES:
                tmp.unlink()
                raise ValueError(f"{url} excede o teto de {TETO_BYTES} bytes")
            h.update(chunk)
            out.write(chunk)
    os.replace(tmp, destino)
    last_modified = resp.headers.get("Last-Modified", "")
    if last_modified:
        try:  # HTTP-date -> ISO 8601, para bater com o last_modified do catálogo
            last_modified = email.utils.parsedate_to_datetime(last_modified).isoformat()
        except (TypeError, ValueError):
            pass
    return {"sha256": h.hexdigest(), "tamanho_bytes": total, "last_modified": last_modified}


def _ler_json(p: pathlib.Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def sincronizar(
    raw_dir: pathlib.Path = RAW_DIR,
    manifest_path: pathlib.Path = MANIFEST_PATH,
    recursos: tuple[tuple[str, str, str, str], ...] = RECURSOS,
    baixador: Callable[[str, pathlib.Path], dict[str, Any]] = baixar,
    hoje: str | None = None,
) -> dict[str, Any]:
    """Garante os brutos em `raw_dir` e grava o manifest. Devolve o manifest."""
    hoje = hoje or date.today().isoformat()
    existente = _ler_json(manifest_path)
    por_arquivo = {pathlib.PurePosixPath(a["arquivo_local"]).name: a for a in existente.get("arquivos", [])}
    local = {a["arquivo"]: a for a in _ler_json(raw_dir / "manifest.json").get("arquivos", [])}
    arquivos: list[dict[str, Any]] = []
    for arquivo, conjunto, rid, nome in recursos:
        url = url_do_recurso(arquivo, conjunto, rid)
        destino = raw_dir / arquivo
        reg = por_arquivo.get(arquivo)
        if destino.exists():
            sha = sha256_arquivo(destino)
            if reg is not None:
                if sha != reg["sha256"]:
                    raise ProvenienciaErro(f"{arquivo}: sha256 em disco {sha} != manifest {reg['sha256']}")
                arquivos.append(reg)
                continue
            lo = local.get(arquivo)
            if lo is None or lo.get("url") != url or lo.get("sha256") != sha:
                raise ProvenienciaErro(f"{arquivo} existe em raw/ sem proveniência conferível; apague-o para rebaixar")
            arquivos.append(_entrada(arquivo, conjunto, rid, nome, url, sha, destino.stat().st_size,
                                     lo["data_acesso"], lo.get("last_modified", "")))
            continue
        info = baixador(url, destino)
        if reg is not None and info["sha256"] != reg["sha256"]:
            destino.unlink(missing_ok=True)
            raise ProvenienciaErro(f"{arquivo}: sha256 baixado {info['sha256']} != manifest {reg['sha256']}")
        arquivos.append(reg or _entrada(arquivo, conjunto, rid, nome, url, info["sha256"], info["tamanho_bytes"],
                                        hoje, info.get("last_modified", "")))
    manifest = {
        "slug": "artesp-volume-pedagio",
        "nome": "Tráfego nas Praças de Pedágio e malha rodoviária — ARTESP (SP)",
        "autor": "Agência de Transporte do Estado de São Paulo (ARTESP)",
        "url": PORTAL,
        "periodicidade": "anual (volume diário 2024 e 2025); KMZ atualizados pela agência",
        "descricao": (
            "Volume diário de veículos por praça de pedágio das concessões estaduais paulistas em 2024 e 2025 "
            "e os KMZ por lote da malha rodoviária, de onde se tira a localização das praças."
        ),
        "arquivos": arquivos,
        "series": {},
        "ressalvas": existente.get("ressalvas", {}),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    return manifest


def _entrada(arquivo: str, conjunto: str, rid: str, nome: str, url: str, sha: str, tamanho: int,
             data_acesso: str, last_modified: str) -> dict[str, Any]:
    m = re.fullmatch(r"volume_trafego_diario_(\d{4})\.rar", arquivo)
    return {
        "ano": int(m.group(1)) if m else None,
        "url": url,
        "arquivo_local": f"raw/artesp-volume-pedagio/{arquivo}",
        "tamanho_bytes": tamanho,
        "sha256": sha,
        "data_acesso": data_acesso,
        "formato": arquivo.rsplit(".", 1)[-1].upper(),
        "recurso_id": rid,
        "conjunto": conjunto,
        "last_modified": last_modified,
        "licenca": LICENCA,
        "tabela_origem": nome,
    }


def main() -> int:
    m = sincronizar()
    print(f"{len(m['arquivos'])} recursos conferidos; manifest em {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
