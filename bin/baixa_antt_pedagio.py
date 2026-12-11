#!/usr/bin/env python3
"""Baixa os microdados mensais e cadastro das praças de pedágio da ANTT para `raw/antt-volume-pedagio/`.

Lê package_show da API CKAN da ANTT para os três conjuntos:
  - volume-trafego-equivalente-praca-pedagio
  - volume-trafego-praca-pedagio (irmão)
  - praca-de-pedagio (cadastro geográfico)

Seleciona exatamente 41 recursos por regra fechada (Decisão 3):
  - 14 CSVs anuais (2010-2023) + 3 CSVs mensais consolidados (2024-2026) do volume equivalente (17 CSVs);
  - 14 CSVs anuais (2010-2023) + 3 CSVs mensais consolidados (2024-2026) do volume irmão (17 CSVs);
  - 1 CSV e 1 KMZ do cadastro de praça de pedágio (2 arquivos);
  - 5 PDFs de dicionários de dados (2 do equivalente, 2 do irmão e 1 de praça com last_modified mais recente).

Recusa com erro duro:
  - Microdados diários ('Diário');
  - Recursos em formato JSON;
  - Recurso "2024" sem sufixo;
  - Qualquer recurso com tamanho superior a 60 MB.

Gera bases/antt-volume-pedagio/manifest.json com proveniência completa.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import time
import unicodedata
import urllib.request
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw" / "antt-volume-pedagio"
MANIFEST_PATH = ROOT / "bases" / "antt-volume-pedagio" / "manifest.json"

UA = "dados-apuracao"
TETO_BYTES = 60 * 1024 * 1024  # 60 MB

DATASETS = [
    "volume-trafego-equivalente-praca-pedagio",
    "volume-trafego-praca-pedagio",
    "praca-de-pedagio",
]

API_PACKAGE_SHOW = "https://dados.antt.gov.br/api/3/action/package_show?id={slug}"


def remove_acentos(texto: str) -> str:
    """Normaliza texto removendo acentos e marcas diacríticas."""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    )


def classificar_recurso(conjunto: str, r: dict) -> tuple[bool, str]:
    """Classifica recurso do catálogo retornando (aceito: bool, motivo: str)."""
    fmt = (r.get("format") or "").strip().upper()
    name = (r.get("name") or "").strip()
    name_clean = remove_acentos(name).lower()

    if fmt == "HTML":
        return False, "recusa_formato_html"
    if fmt == "JSON":
        return False, "recusa_formato_json"
    if "diario" in name_clean:
        return False, "recusa_diario"

    size = r.get("size")
    if size is not None and size > TETO_BYTES:
        return False, "recusa_tamanho_acima_60mb"

    if conjunto in ("volume-trafego-equivalente-praca-pedagio", "volume-trafego-praca-pedagio"):
        if fmt == "PDF":
            if "dicionario" in name_clean:
                return True, "dicionario_pdf"
            return False, "recusa_pdf_desconhecido"
        if fmt == "CSV":
            m = re.search(r"\b(20\d\d)\b", name)
            if not m:
                return False, "recusa_ano_nao_encontrado"
            ano = int(m.group(1))
            if 2010 <= ano <= 2023:
                return True, f"volume_csv_{ano}"
            if 2024 <= ano <= 2026:
                if "mensal consolidado" in name_clean:
                    return True, f"volume_csv_{ano}_mensal_consolidado"
                if re.search(r"2024$", name.strip()):
                    return False, "recusa_2024_sem_sufixo"
                return False, "recusa_csv_fora_do_padrao_mensal"
            return False, f"recusa_ano_fora_do_recorte_{ano}"
        return False, f"recusa_formato_desconhecido_{fmt}"

    if conjunto == "praca-de-pedagio":
        if fmt in ("CSV", "KMZ"):
            return True, f"praca_{fmt.lower()}"
        if fmt == "PDF":
            return True, "praca_pdf_candidato"
        return False, f"recusa_formato_desconhecido_{fmt}"

    return False, f"recusa_conjunto_desconhecido_{conjunto}"


def extrair_ano_recurso(conjunto: str, r: dict) -> int | None:
    """Extrai ano de referência de um recurso de volume."""
    fmt = (r.get("format") or "").strip().upper()
    if fmt != "CSV":
        return None
    name = r.get("name") or ""
    m = re.search(r"\b(20\d\d)\b", name)
    if m:
        return int(m.group(1))
    return None


def selecionar_recursos(catalogos: dict[str, dict]) -> list[tuple[str, dict]]:
    """Aplica regra fechada aos catálogos dos 3 conjuntos, retornando lista de (conjunto, recurso)."""
    selecionados: list[tuple[str, dict]] = []
    for ds_slug, pkg in catalogos.items():
        resources = pkg.get("resources", []) if isinstance(pkg, dict) else pkg
        praca_pdfs: list[dict] = []
        for r in resources:
            aceito, motivo = classificar_recurso(ds_slug, r)
            if ds_slug == "praca-de-pedagio" and motivo == "praca_pdf_candidato":
                praca_pdfs.append(r)
            elif aceito:
                selecionados.append((ds_slug, r))
        if praca_pdfs:
            praca_pdfs.sort(key=lambda x: x.get("last_modified") or "", reverse=True)
            selecionados.append((ds_slug, praca_pdfs[0]))

    # Valida teto rígido de 60 MB
    for ds_slug, r in selecionados:
        s = r.get("size")
        if s is not None and s > TETO_BYTES:
            raise ValueError(
                f"Recurso selecionado {r.get('name')!r} excede 60 MB ({s} bytes)"
            )

    return selecionados


def obter_catalogo(ds_slug: str, timeout: int = 30) -> dict:
    """Busca o metadado do dataset na API CKAN da ANTT."""
    url = API_PACKAGE_SHOW.format(slug=ds_slug)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        if not data.get("success"):
            raise RuntimeError(f"Falha ao consultar {ds_slug}: {data}")
        return data["result"]


def sha256_arquivo(caminho: pathlib.Path) -> str:
    """Calcula hash SHA-256 de arquivo em disco."""
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def baixar_recurso(
    url: str,
    destino: pathlib.Path,
    timeout: int = 120,
    max_tentativas: int = 3,
) -> tuple[int, str]:
    """Baixa um arquivo via streaming conferindo limite de 60 MB e calculando SHA-256."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destino.with_name(destino.name + ".tmp")

    tentativa = 0
    while tentativa < max_tentativas:
        tentativa += 1
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                h = hashlib.sha256()
                total_bytes = 0
                with tmp_path.open("wb") as out:
                    while chunk := resp.read(65536):
                        total_bytes += len(chunk)
                        if total_bytes > TETO_BYTES:
                            if tmp_path.exists():
                                tmp_path.unlink()
                            raise ValueError(
                                f"Arquivo baixado excede limite de 60 MB: {total_bytes} bytes"
                            )
                        h.update(chunk)
                        out.write(chunk)
                tmp_path.replace(destino)
                return total_bytes, h.hexdigest()
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if tmp_path.exists():
                tmp_path.unlink()
            if tentativa >= max_tentativas:
                raise RuntimeError(f"Erro ao baixar {url} após {tentativa} tentativas: {e}") from e
            time.sleep(2 * tentativa)

    raise RuntimeError(f"Falha inesperada no download de {url}")


def construir_manifest_dict(arquivos: list[dict]) -> dict:
    """Monta estrutura completa do manifest.json com metadados, mudanças e ressalvas."""
    return {
        "slug": "antt-volume-pedagio",
        "nome": "Volume de Tráfego Equivalente nas Praças de Pedágio — ANTT",
        "autor": "AGÊNCIA NACIONAL DE TRANSPORTES TERRESTRES (ANTT)",
        "url": "https://dados.antt.gov.br/dataset/volume-trafego-equivalente-praca-pedagio",
        "periodicidade": "mensal",
        "descricao": (
            "Microdados mensais de volume de tráfego de veículos físicos e equivalentes "
            "nas praças de pedágio das rodovias federais concedidas, acompanhados de cadastro "
            "georreferenciado e reconciliação entre os conjuntos aberto e irmão."
        ),
        "arquivos": arquivos,
        "series": {},
        "mudancas_metodologicas": [
            {
                "id": "mudanca_taxonomia_categoria_2021",
                "ano_anterior": 2020,
                "ano_mudanca": 2021,
                "harmonizavel": False,
                "descricao": (
                    "Mudança na taxonomia de categoria de veículos: 'Categoria N' "
                    "(2010 a 2020) para 'Veículo Comercial N eixos' (2021 a 2023)."
                ),
            },
            {
                "id": "mudanca_cobranca_2023",
                "ano_anterior": 2022,
                "ano_mudanca": 2023,
                "harmonizavel": False,
                "descricao": (
                    "A coluna de tipo de cobrança é preenchida inteiramente com 'N/I' "
                    "até 2022, mista em 2023 e preenchida a partir de 2024."
                ),
            },
            {
                "id": "mudanca_categoria_eixo_granularidade_2024",
                "ano_anterior": 2023,
                "ano_mudanca": 2024,
                "harmonizavel": False,
                "descricao": (
                    "Adoção do formato mensal consolidado com categoria_eixo numérico "
                    "e mes_ano em formato mm/aaaa (anteriormente dd/mm/aaaa)."
                ),
            },
        ],
        "ressalvas": {
            "mudanca_cobertura": (
                "A cobertura de praças cresce significativamente ao longo da série histórica "
                "(de 58 praças em 2010 a 290 em 2026), de modo que a soma anual não é "
                "comparável entre anos sem a definição de um painel balanceado."
            ),
            "recursos_diarios_e_json_recusados": (
                "Os recursos de microdados diários (acima de 200 MB por ano) e arquivos em "
                "formato JSON foram recusados pelo pipeline por restrições de granularidade e "
                "integridade estrutural."
            ),
            "recurso_2024_antigo": (
                "O recurso original de 2024 sem sufixo (com 306 MB e data de atualização de "
                "maio de 2025) não é baixado, sendo substituído pelo recurso mensal consolidado "
                "de maio de 2026."
            ),
            "multiplicador_zero": (
                "Registros com multiplicador de tarifa zero representam veículos contados "
                "fisicamente (isenção ou não-cobrança) que compõem o volume total, mas não são "
                "detalhados nos dicionários oficiais."
            ),
        },
    }


def executar_pipeline(
    raw_dir: pathlib.Path = RAW_DIR,
    manifest_path: pathlib.Path = MANIFEST_PATH,
    data_acesso: str = "2026-11-04",
) -> None:
    """Executa obtenção dos catálogos, seleção dos 41 recursos, download e geração do manifest."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    print("Consultando API CKAN da ANTT para os 3 conjuntos...")
    catalogos = {ds: obter_catalogo(ds) for ds in DATASETS}

    selecionados = selecionar_recursos(catalogos)
    if len(selecionados) != 41:
        raise RuntimeError(
            f"Seleção retornou {len(selecionados)} arquivos, esperava exatamente 41."
        )

    # Carrega manifest prévio se existir para validar idempotência estrita
    manifest_previo_hashes: dict[str, str] = {}
    # Entradas de outros conjuntos (ex.: SATs, gravadas por bin/baixa_antt_sat.py) são preservadas.
    outros_conjuntos: list[dict] = []
    if manifest_path.exists():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            for a in prev.get("arquivos", []):
                if "arquivo_local" in a and "sha256" in a:
                    manifest_previo_hashes[a["arquivo_local"]] = a["sha256"]
            outros_conjuntos = [a for a in prev.get("arquivos", []) if a.get("conjunto") not in DATASETS]
        except Exception:
            pass

    arquivos_manifest: list[dict] = []
    print(f"Processando {len(selecionados)} recursos selecionados...")

    for conjunto, r in selecionados:
        url = r["url"]
        nome_arquivo = os.path.basename(url)
        caminho_local = raw_dir / nome_arquivo
        rel_local = f"raw/antt-volume-pedagio/{nome_arquivo}"
        fmt = (r.get("format") or "").strip().upper()
        ano = extrair_ano_recurso(conjunto, r)

        if caminho_local.exists():
            sha = sha256_arquivo(caminho_local)
            size = caminho_local.stat().st_size
            # Confere contra hash anterior se houver
            hash_esperado = manifest_previo_hashes.get(rel_local)
            if hash_esperado and hash_esperado != sha:
                raise RuntimeError(
                    f"Hash divergente para {rel_local}: em disco={sha}, esperado={hash_esperado}. "
                    "Erro duro, nunca sobrescreve."
                )
            print(f"  [EXISTE] {nome_arquivo} ({size} bytes, sha={sha[:8]}...)")
        else:
            print(f"  [BAIXANDO] {nome_arquivo}...")
            size, sha = baixar_recurso(url, caminho_local)
            print(f"  [OK] {nome_arquivo} ({size} bytes, sha={sha[:8]}...)")

        registro = {
            "ano": ano,
            "url": url,
            "arquivo_local": rel_local,
            "tamanho_bytes": size,
            "sha256": sha,
            "data_acesso": data_acesso,
            "formato": fmt,
            "recurso_id": r["id"],
            "conjunto": conjunto,
            "last_modified": r.get("last_modified"),
            "tabela_origem": r.get("name"),
        }
        arquivos_manifest.append(registro)

    # Ordenação canônica dos arquivos
    arquivos_manifest.extend(outros_conjuntos)
    arquivos_manifest.sort(
        key=lambda x: (x["conjunto"], x["ano"] or 0, x["arquivo_local"])
    )

    manifest_conteudo = construir_manifest_dict(arquivos_manifest)
    tmp_manifest = manifest_path.with_name("manifest.json.tmp")
    tmp_manifest.write_text(
        json.dumps(manifest_conteudo, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_manifest.replace(manifest_path)
    print(f"Manifest gravado com sucesso em {manifest_path} ({len(arquivos_manifest)} arquivos).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa microdados de pedágio da ANTT e gera manifest.json."
    )
    parser.add_argument(
        "--raw-dir",
        type=pathlib.Path,
        default=RAW_DIR,
        help="Diretório para armazenamento dos brutos",
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=MANIFEST_PATH,
        help="Caminho do manifest.json a gerar",
    )
    args = parser.parse_args()
    executar_pipeline(raw_dir=args.raw_dir, manifest_path=args.manifest)


if __name__ == "__main__":
    main()
