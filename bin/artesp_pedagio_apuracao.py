#!/usr/bin/env python3
"""Apuração do VMDa 2024 por praça da ARTESP e localização das praças (base artesp-volume-pedagio).

Entradas (em `raw/artesp-volume-pedagio/`, hash conferido contra o `manifest.json` da base):
  - `volume_trafego_diario_2024.rar`: um CSV diário por lote (formato RAR, lido por libarchive);
  - `lXX.kmz`: KMZ do conjunto `malha-rodoviaria`, de onde saem rodovia, km, sentido e lat/lon.

Saídas (em `bases/artesp-volume-pedagio/resultados/`, cada uma com `.prov.json` vizinho):
  1. `volume_2024_chave.csv`: (lote, PRACA, SENTIDO) -> dias com dado e passagens;
  2. `vmda_2024_praca.csv`: praça (lote, nome-base) -> passagens somadas nos sentidos / dias com dado;
  3. `kmz_pracas.csv`: cada ponto de praça/pórtico lido dos KMZ e a praça do volume a que casou;
  4. `casamento_praca_2024.csv`: praça do volume -> um ponto (centroide dos sentidos);
  5. `resumo_2024.csv`: uma linha de contagens (praças, casamento, pontos, dias) para o ACHADOS.

Definições:
  - **Passagem** = um veículo, qualquer categoria (soma das colunas LEVE/MOTO/PESADO-EIXOS n) e
    qualquer TIPO_PASSAGEM (VALIDAS + ISENTAS + EVASÃO): é o fluxo que cruza a praça. Sem
    equivalência de eixos (cada veículo conta 1).
  - **VMDa 2024** = passagens somadas em todos os sentidos / dias com dado da praça (um dia conta
    se a praça tem ao menos uma linha nele, em qualquer sentido). Não é VMDa oficial do DNIT e não
    é equivalente ao "volume equivalente" da ANTT. O número de dias fica registrado: praça com
    menos de 366 dias (pórtico novo, praça desativada) tem VMDa de janela parcial.

libarchive é carregada por ctypes (`libarchive.so.13`; no Ubuntu, pacote `libarchive13`). Se não
houver, a leitura falha com `LibarchiveAusente` (não há fallback silencioso e `unrar` não é usado).
"""
from __future__ import annotations

import csv
import ctypes
import ctypes.util
import hashlib
import io
import json
import pathlib
import re
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Iterator, Mapping, Sequence

try:
    from bin import artesp_pedagio_casamento as cas
    from bin.antt_pedagio_apuracao import calcular_sha256, obter_git_commit, salvar_csv_e_prov
except ImportError:  # chamado com bin/ no sys.path
    import artesp_pedagio_casamento as cas  # type: ignore[no-redef]
    from antt_pedagio_apuracao import calcular_sha256, obter_git_commit, salvar_csv_e_prov  # type: ignore[no-redef]

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw" / "artesp-volume-pedagio"
BASE_DIR = ROOT / "bases" / "artesp-volume-pedagio"
MANIFEST_PATH = BASE_DIR / "manifest.json"
RESULTADOS_DIR = BASE_DIR / "resultados"
RAR_NOME = "volume_trafego_diario_2024.rar"
ANO = 2024
DIAS_ANO = 366  # 2024 é bissexto

COLUNAS_FIXAS = ("DATA", "LOTE", "PRACA", "SENTIDO", "TIPO_CABINE", "TIPO_PASSAGEM", "TP_PAGAMENTO")
RE_COLUNA_VEICULO = re.compile(r"^(LEVE|MOTO|PESADO)-EIXOS \d+$")

COLUNAS_CHAVE = ("lote_volume", "lote", "praca_volume", "sentido", "praca", "dias_com_dado", "passagens_total")
COLUNAS_RESUMO = (
    "ano", "linhas_volume", "chaves_lote_praca_sentido", "pracas_volume", "pracas_casadas", "pracas_sem_kmz",
    "pontos_kmz", "pontos_casados", "pontos_sem_praca", "pracas_ano_completo", "pracas_dias_parciais",
)
COLUNAS_VMDA = (
    "lote_volume", "lote", "praca", "nomes_volume", "sentidos", "n_chaves_volume", "dias_com_dado",
    "dias_ano", "ano_completo", "dias_zerados", "dias_divergem_entre_chaves", "primeiro_dia",
    "ultimo_dia", "passagens_total", "vmda_2024",
)


class LibarchiveAusente(RuntimeError):
    """libarchive não pôde ser carregada: não dá para ler o RAR."""


class VolumeInvalido(ValueError):
    """Layout do CSV de volume diferente do esperado."""


# --- RAR por libarchive -----------------------------------------------------------------------

def _carregar_libarchive() -> Any:
    candidatos = ["libarchive.so.13", ctypes.util.find_library("archive") or ""]
    erros = []
    for nome in candidatos:
        if not nome:
            continue
        try:
            la = ctypes.CDLL(nome)
            break
        except OSError as e:
            erros.append(str(e))
    else:
        raise LibarchiveAusente(
            "libarchive não encontrada (tentado libarchive.so.13 e find_library('archive')); "
            "instale o pacote libarchive13 para ler o RAR. " + " | ".join(erros)
        )
    la.archive_read_new.restype = ctypes.c_void_p
    for f in ("archive_read_support_format_all", "archive_read_support_filter_all", "archive_read_free"):
        getattr(la, f).argtypes = [ctypes.c_void_p]
    la.archive_read_open_filename.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    la.archive_read_next_header.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    la.archive_entry_pathname.argtypes = [ctypes.c_void_p]
    la.archive_entry_pathname.restype = ctypes.c_char_p
    la.archive_read_data.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    la.archive_read_data.restype = ctypes.c_ssize_t
    la.archive_error_string.argtypes = [ctypes.c_void_p]
    la.archive_error_string.restype = ctypes.c_char_p
    return la


def ler_arquivo_comprimido(caminho: str | pathlib.Path) -> Iterator[tuple[str, bytes]]:
    """Gera (nome, conteúdo) de cada entrada do arquivo (RAR, ZIP... — o que a libarchive abrir).

    Nada é extraído em disco. Entrada com '..' no caminho é erro duro.
    """
    la = _carregar_libarchive()
    a = la.archive_read_new()
    la.archive_read_support_format_all(a)
    la.archive_read_support_filter_all(a)
    try:
        if la.archive_read_open_filename(a, str(caminho).encode(), 65536) != 0:
            msg = (la.archive_error_string(a) or b"").decode(errors="replace")
            raise VolumeInvalido(f"libarchive não abriu {caminho}: {msg}")
        entrada = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(1 << 20)
        while la.archive_read_next_header(a, ctypes.byref(entrada)) == 0:
            nome = la.archive_entry_pathname(entrada).decode("utf-8", "replace")
            if ".." in nome.split("/"):
                raise VolumeInvalido(f"entrada suspeita no arquivo: {nome!r}")
            partes = bytearray()
            while True:
                n = la.archive_read_data(a, buf, len(buf))
                if n < 0:
                    raise VolumeInvalido(f"erro lendo {nome}: {(la.archive_error_string(a) or b'').decode(errors='replace')}")
                if n == 0:
                    break
                partes += buf.raw[:n]
            if nome.endswith("/"):
                continue
            yield nome, bytes(partes)
    finally:
        la.archive_read_free(a)


# --- Volume -----------------------------------------------------------------------------------

def lote_curto(lote_volume: str) -> str:
    return cas.lote_curto(lote_volume)


def agregar_csv_volume(
    dados: bytes,
    chaves: dict[tuple[str, str, str], dict[str, Any]],
    nome: str = "",
    ano: int = ANO,
) -> dict[str, int]:
    """Acumula um CSV de volume diário em `chaves[(LOTE, PRACA, SENTIDO)]`.

    Cada chave guarda `passagens` (int), `dias` (set de AAAA-MM-DD), `dias_zero` (datas com
    soma 0 em todas as linhas), `por_dia` (dict AAAA-MM-DD -> passagens do dia, usado pelas
    janelas) e `linhas`. Erro duro se o cabeçalho não tem as colunas fixas, se há coluna de
    veículo fora do padrão, valor não inteiro/negativo ou data fora de `ano`.
    Devolve contagens de controle (`linhas`, `linhas_chave_repetida`).
    """
    texto = io.TextIOWrapper(io.BytesIO(dados), encoding="utf-8-sig", newline="")
    leitor = csv.reader(texto)
    cab = next(leitor, None)
    if cab is None:
        raise VolumeInvalido(f"{nome}: CSV vazio")
    cab = [c.strip() for c in cab]
    if tuple(cab[: len(COLUNAS_FIXAS)]) != COLUNAS_FIXAS:
        raise VolumeInvalido(f"{nome}: cabeçalho fora do padrão: {cab[:len(COLUNAS_FIXAS)]}")
    veic = list(range(len(COLUNAS_FIXAS), len(cab)))
    if not veic:
        raise VolumeInvalido(f"{nome}: sem colunas de veículo")
    for j in veic:
        if not RE_COLUNA_VEICULO.match(cab[j]):
            raise VolumeInvalido(f"{nome}: coluna de veículo inesperada {cab[j]!r}")
    vistas: set[int] = set()
    linhas = repetidas = 0
    soma_dia: dict[tuple[str, str, str, str], int] = defaultdict(int)
    for row in leitor:
        if not row:
            continue
        if len(row) != len(cab):
            raise VolumeInvalido(f"{nome}: linha com {len(row)} colunas (esperado {len(cab)}): {row[:4]}")
        data, lote, praca, sentido = row[0].strip(), row[1].strip(), row[2].strip(), row[3].strip()
        if not data.startswith(f"{ano}-") or not re.match(r"^\d{4}-\d{2}-\d{2}$", data):
            raise VolumeInvalido(f"{nome}: data fora de {ano} ou ilegível: {data!r}")
        try:
            vals = [int(row[j]) for j in veic]
        except ValueError as e:
            raise VolumeInvalido(f"{nome}: contagem não inteira em {data} {praca}: {e}") from e
        if min(vals) < 0:
            raise VolumeInvalido(f"{nome}: contagem negativa em {data} {praca}")
        h = hash(tuple(row[:7]) + (data,))
        if h in vistas:
            repetidas += 1
        vistas.add(h)
        total = sum(vals)
        k = (lote, praca, sentido)
        c = chaves.setdefault(k, {"passagens": 0, "dias": set(), "dias_com_passagem": set(), "por_dia": defaultdict(int), "linhas": 0})
        c["passagens"] += total
        c["dias"].add(data)
        if total:
            c["dias_com_passagem"].add(data)
        c["por_dia"][data] += total
        c["linhas"] += 1
        linhas += 1
    return {"linhas": linhas, "linhas_chave_repetida": repetidas}


def apurar_volume(rar: str | pathlib.Path) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    """Lê todos os CSV do RAR. Devolve (chaves, controle)."""
    chaves: dict[tuple[str, str, str], dict[str, Any]] = {}
    controle: dict[str, Any] = {"arquivos_csv": [], "linhas": 0, "linhas_chave_repetida": 0}
    for nome, dados in ler_arquivo_comprimido(rar):
        if not nome.lower().endswith(".csv"):
            raise VolumeInvalido(f"entrada inesperada no RAR: {nome}")
        r = agregar_csv_volume(dados, chaves, nome)
        controle["arquivos_csv"].append(pathlib.PurePosixPath(nome).name)
        controle["linhas"] += r["linhas"]
        controle["linhas_chave_repetida"] += r["linhas_chave_repetida"]
    if not chaves:
        raise VolumeInvalido("RAR sem nenhum CSV de volume")
    controle["arquivos_csv"].sort()
    return chaves, controle


def dividir(num: int, den: int) -> str:
    return str((Decimal(num) / Decimal(den)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def linhas_chave(chaves: Mapping[tuple[str, str, str], Mapping[str, Any]]) -> list[dict[str, str]]:
    out = []
    for (lote, praca, sentido), c in sorted(chaves.items()):
        out.append({
            "lote_volume": lote, "lote": lote_curto(lote), "praca_volume": praca, "sentido": sentido,
            "praca": cas.nome_base_volume(praca), "dias_com_dado": str(len(c["dias"])),
            "passagens_total": str(c["passagens"]),
        })
    return out


def agrupar_pracas(chaves: Mapping[tuple[str, str, str], Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Junta as chaves (lote, PRACA, SENTIDO) em praças (lote curto, nome-base) e calcula o VMDa."""
    grupos: dict[tuple[str, str], list[tuple[tuple[str, str, str], Mapping[str, Any]]]] = defaultdict(list)
    for k, c in chaves.items():
        grupos[(lote_curto(k[0]), cas.nome_base_volume(k[1]))].append((k, c))
    out = []
    for (lote, base), itens in sorted(grupos.items()):
        dias: set[str] = set().union(*(c["dias"] for _, c in itens))
        com_passagem: set[str] = set().union(*(c["dias_com_passagem"] for _, c in itens))
        total = sum(c["passagens"] for _, c in itens)
        out.append({
            "lote_volume": sorted({k[0] for k, _ in itens})[0],
            "lote": lote,
            "praca": base,
            "nomes_volume": ";".join(sorted({k[1] for k, _ in itens})),
            "sentidos": ";".join(sorted({k[2] for k, _ in itens})),
            "n_chaves_volume": str(len(itens)),
            "dias_com_dado": str(len(dias)),
            "dias_ano": str(DIAS_ANO),
            "ano_completo": "1" if len(dias) == DIAS_ANO else "0",
            "dias_zerados": str(len(dias - com_passagem)),
            "dias_divergem_entre_chaves": "1" if any(c["dias"] != dias for _, c in itens) else "0",
            "primeiro_dia": min(dias),
            "ultimo_dia": max(dias),
            "passagens_total": str(total),
            "vmda_2024": dividir(total, len(dias)),
        })
    return out


# --- Proveniência / manifest ------------------------------------------------------------------

def resumir(pracas: Sequence[Mapping[str, Any]], casamento: Sequence[Mapping[str, Any]],
            kmz: Sequence[Mapping[str, Any]], controle: Mapping[str, Any], n_chaves: int) -> dict[str, str]:
    """Contagens de uma linha, todas recomputáveis dos outros CSV."""
    return {
        "ano": str(ANO),
        "linhas_volume": str(controle["linhas"]),
        "chaves_lote_praca_sentido": str(n_chaves),
        "pracas_volume": str(len(pracas)),
        "pracas_casadas": str(sum(1 for r in casamento if r["status"] == "casada")),
        "pracas_sem_kmz": str(sum(1 for r in casamento if r["status"] != "casada")),
        "pontos_kmz": str(len(kmz)),
        "pontos_casados": str(sum(1 for r in kmz if r["praca"])),
        "pontos_sem_praca": str(sum(1 for r in kmz if not r["praca"])),
        "pracas_ano_completo": str(sum(1 for r in pracas if r["ano_completo"] == "1")),
        "pracas_dias_parciais": str(sum(1 for r in pracas if r["ano_completo"] != "1")),
    }


def carregar_manifest(caminho: pathlib.Path = MANIFEST_PATH) -> dict[str, Any]:
    return json.loads(pathlib.Path(caminho).read_text(encoding="utf-8"))


def conferir_bruto(caminho: pathlib.Path, manifest: Mapping[str, Any]) -> str:
    """sha256 do bruto conferido contra o manifest da base; ausência no manifest ou divergência = erro duro."""
    por_nome = {pathlib.PurePosixPath(a["arquivo_local"]).name: a for a in manifest.get("arquivos", [])}
    entrada = por_nome.get(caminho.name)
    if entrada is None:
        raise ValueError(f"{caminho.name} não consta do manifest da base artesp-volume-pedagio")
    sha = calcular_sha256(caminho)
    if sha != entrada["sha256"]:
        raise ValueError(f"sha256 de {caminho.name} diverge do manifest: {sha} != {entrada['sha256']}")
    return sha


def executar(raw_dir: pathlib.Path = RAW_DIR, saida_dir: pathlib.Path = RESULTADOS_DIR,
             manifest_path: pathlib.Path = MANIFEST_PATH) -> dict[str, Any]:
    """Apura o volume, lê os KMZ, casa e grava os 4 CSV (+ .prov.json)."""
    manifest = carregar_manifest(manifest_path)
    rar = raw_dir / RAR_NOME
    entradas: dict[str, dict[str, Any]] = {RAR_NOME: {"caminho": f"raw/artesp-volume-pedagio/{RAR_NOME}",
                                                       "sha256": conferir_bruto(rar, manifest)}}
    kmz_paths = sorted(raw_dir.glob("l[0-9][0-9].kmz"))
    esperados = sorted(pathlib.PurePosixPath(a["arquivo_local"]).name for a in manifest["arquivos"]
                       if a["arquivo_local"].endswith(".kmz"))
    if [p.name for p in kmz_paths] != esperados:
        raise ValueError(f"KMZ em raw/ ({[p.name for p in kmz_paths]}) diferem do manifest ({esperados})")
    pontos: list[dict[str, Any]] = []
    for p in kmz_paths:
        entradas[p.name] = {"caminho": f"raw/artesp-volume-pedagio/{p.name}", "sha256": conferir_bruto(p, manifest)}
        pontos += cas.ler_kmz_pracas(p)

    chaves, controle = apurar_volume(rar)
    pracas = agrupar_pracas(chaves)
    casamento, kmz_linhas = cas.montar_casamento(
        [{"lote": r["lote"], "praca": r["praca"], "nomes_volume": r["nomes_volume"]} for r in pracas], pontos)

    commit = obter_git_commit()
    script = "bin/artesp_pedagio_apuracao.py"
    cons_comuns = {"ano": ANO, "dias_ano_bissexto": DIAS_ANO}
    saida_dir.mkdir(parents=True, exist_ok=True)
    rar_entrada = {RAR_NOME: entradas[RAR_NOME]}
    salvar_csv_e_prov(saida_dir / "volume_2024_chave.csv", COLUNAS_CHAVE, linhas_chave(chaves), rar_entrada,
                      {**cons_comuns, **{k: v for k, v in controle.items() if k != "arquivos_csv"},
                       "arquivos_csv": controle["arquivos_csv"]}, commit, script)
    salvar_csv_e_prov(saida_dir / "vmda_2024_praca.csv", COLUNAS_VMDA, pracas, rar_entrada,
                      {**cons_comuns, "passagem": "soma das categorias LEVE/MOTO/PESADO de VALIDAS+ISENTAS+EVASÃO, sem equivalência de eixos",
                       "dia_com_dado": "dia com ao menos uma linha da praça em algum sentido"}, commit, script)
    kmz_entradas = {k: v for k, v in entradas.items() if k.endswith(".kmz")}
    salvar_csv_e_prov(saida_dir / "kmz_pracas.csv", cas.COLUNAS_KMZ_PRACAS, kmz_linhas, kmz_entradas,
                      {"kmz_lidos": len(kmz_entradas), "pontos": len(kmz_linhas)}, commit,
                      "bin/artesp_pedagio_apuracao.py")
    salvar_csv_e_prov(saida_dir / "casamento_praca_2024.csv", cas.COLUNAS_CASAMENTO_ARTESP, casamento, entradas,
                      {"kmz_extra_por_lote": {k: list(v) for k, v in cas.KMZ_EXTRA_POR_LOTE.items()},
                       "alias_nome": {f"{k[0]}|{k[1]}": v for k, v in cas.ALIAS_NOME.items()},
                       "alias_token": cas.ALIAS_TOKEN, "pracas_volume": len(casamento),
                       "casadas": sum(1 for r in casamento if r["status"] == "casada")},
                      commit, script)
    salvar_csv_e_prov(saida_dir / "resumo_2024.csv", COLUNAS_RESUMO,
                      [resumir(pracas, casamento, kmz_linhas, controle, len(chaves))], entradas,
                      {"nota": "contagens derivadas dos outros CSV desta base"}, commit, script)
    return {"pracas": pracas, "casamento": casamento, "kmz": kmz_linhas, "controle": controle}


def main() -> int:
    r = executar()
    cas_ok = sum(1 for x in r["casamento"] if x["status"] == "casada")
    print(f"praças do volume: {len(r['pracas'])}; casadas com ponto do KMZ: {cas_ok}; "
          f"pontos KMZ: {len(r['kmz'])}; linhas de volume lidas: {r['controle']['linhas']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
