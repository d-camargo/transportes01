#!/usr/bin/env python3
"""VMDa por praça da ARTESP nas duas janelas do plano cl_dnit (Passo 1, Decisão 1).

Janelas (Decisão 1 do plano pnct-vmda/cl_dnit, espelhando as notas técnicas):
  - `2024`: ano civil, 2024-01-01 a 2024-12-31 (NT 005/2025, p. 7);
  - `2025_nt`: 2024-07-01 a 2025-06-30 (NT 001/2026, p. 11).

Fonte: os dois RARs diários do portal público da ARTESP (`volume_trafego_diario_2024.rar`
e `volume_trafego_diario_2025.rar`), lidos por libarchive via o leitor de
`bin/artesp_pedagio_apuracao.py`. A ARTESP é o **substituto público** do dado que o DNIT
recebeu por ofício em 2024 — limitação declarada no plano.

Regra (Decisão 1): VMDa = média simples dos dias com volume na janela — passagens
(categorias LEVE+MOTO+PESADO, qualquer TIPO_PASSAGEM, sem equivalência de eixos) somadas
nos sentidos ÷ dias com dado (dia com ao menos uma linha da praça, em algum sentido),
mesma definição do `vmda_2024_praca.csv` da base, agora restrita a cada janela. Se a
janela 2025_nt não estiver completa nos meses de 2025 disponíveis do portal, isso fica
registrado no `.prov.json` (`meses_disponiveis_2025`).

Saída (com `.prov.json` vizinho): `bases/artesp-volume-pedagio/resultados/vmda_janelas_praca.csv`.

Uso: python3 bin/artesp_pedagio_vmda_janelas.py
"""
from __future__ import annotations

import pathlib
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

try:
    from bin import artesp_pedagio_casamento as cas
    from bin.antt_pedagio_apuracao import calcular_sha256, obter_git_commit, salvar_csv_e_prov
    from bin.artesp_pedagio_apuracao import (
        VolumeInvalido,
        agregar_csv_volume,
        carregar_manifest,
        conferir_bruto,
        ler_arquivo_comprimido,
        lote_curto,
    )
except ImportError:  # chamado com bin/ no sys.path
    import artesp_pedagio_casamento as cas  # type: ignore[no-redef]
    from antt_pedagio_apuracao import calcular_sha256, obter_git_commit, salvar_csv_e_prov  # type: ignore[no-redef]
    from artesp_pedagio_apuracao import (  # type: ignore[no-redef]
        VolumeInvalido,
        agregar_csv_volume,
        carregar_manifest,
        conferir_bruto,
        ler_arquivo_comprimido,
        lote_curto,
    )

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw" / "artesp-volume-pedagio"
BASE_DIR = ROOT / "bases" / "artesp-volume-pedagio"
RESULTADOS_DIR = BASE_DIR / "resultados"
SCRIPT_RELATIVO = "bin/artesp_pedagio_vmda_janelas.py"

RARS = {2024: "volume_trafego_diario_2024.rar", 2025: "volume_trafego_diario_2025.rar"}

# (inicio, fim) em AAAA-MM-DD, inclusivos — mesmas janelas do bin/antt_pedagio_vmda_janelas.py
JANELAS: dict[str, tuple[str, str]] = {
    "2024": ("2024-01-01", "2024-12-31"),
    "2025_nt": ("2024-07-01", "2025-06-30"),
}

COLUNAS = (
    "janela", "inicio", "fim",
    "lote_volume", "lote", "praca", "nomes_volume", "sentidos", "n_chaves_volume",
    "dias_com_dado", "dias_zero", "primeiro_dia", "ultimo_dia",
    "passagens_total", "vmda",
)


def acumular_rars(raw_dir: pathlib.Path = RAW_DIR) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    """Lê os dois RARs em um único dicionario de chaves (LOTE, PRACA, SENTIDO)."""
    chaves: dict[tuple[str, str, str], dict[str, Any]] = {}
    controle: dict[str, Any] = {"linhas": 0, "linhas_chave_repetida": 0, "arquivos_csv": []}
    for ano, rar in RARS.items():
        caminho = raw_dir / rar
        if not caminho.exists():
            raise SystemExit(f"ERRO DURO: {caminho} ausente — rode bin/baixa_artesp_pedagio.py")
        for nome, dados in ler_arquivo_comprimido(caminho):
            if not nome.lower().endswith(".csv"):
                raise VolumeInvalido(f"entrada inesperada no RAR {rar}: {nome}")
            r = agregar_csv_volume(dados, chaves, nome, ano=ano)
            controle["arquivos_csv"].append(f"{rar}:{pathlib.PurePosixPath(nome).name}")
            controle["linhas"] += r["linhas"]
            controle["linhas_chave_repetida"] += r["linhas_chave_repetida"]
    controle["arquivos_csv"].sort()
    return chaves, controle


def apurar_janelas(
    chaves: dict[tuple[str, str, str], dict[str, Any]],
) -> list[dict[str, str]]:
    """Uma linha por (janela, praça): passagens ÷ dias com dado, restrito à janela."""
    grupos: dict[tuple[str, str], list[tuple[tuple[str, str, str], dict[str, Any]]]] = defaultdict(list)
    for k, c in chaves.items():
        grupos[(lote_curto(k[0]), cas.nome_base_volume(k[1]))].append((k, c))

    linhas: list[dict[str, str]] = []
    for janela, (ini, fim) in JANELAS.items():
        for (lote, base), itens in sorted(grupos.items()):
            por_dia: dict[str, int] = defaultdict(int)
            sentidos: set[str] = set()
            nomes: set[str] = set()
            chaves_na_janela: set[tuple[str, str, str]] = set()
            for (lote_vol, praca_vol, sentido), c in itens:
                dias_dentro = [d for d in c["dias"] if ini <= d <= fim]
                if not dias_dentro:
                    continue
                chaves_na_janela.add((lote_vol, praca_vol, sentido))
                nomes.add(praca_vol)
                for d in dias_dentro:
                    por_dia[d] += c["por_dia"][d]
                sentidos.add(sentido)
            if not por_dia:
                continue
            dias = sorted(por_dia)
            passagens = sum(por_dia.values())
            dias_zero = sum(1 for d in dias if por_dia[d] == 0)
            linhas.append({
                "janela": janela,
                "inicio": ini,
                "fim": fim,
                "lote_volume": sorted({k[0] for k in chaves_na_janela})[0],
                "lote": lote,
                "praca": base,
                "nomes_volume": ";".join(sorted(nomes)),
                "sentidos": ";".join(sorted(sentidos)),
                "n_chaves_volume": str(len(chaves_na_janela)),
                "dias_com_dado": str(len(dias)),
                "dias_zero": str(dias_zero),
                "primeiro_dia": dias[0],
                "ultimo_dia": dias[-1],
                "passagens_total": str(passagens),
                "vmda": dividir(passagens, len(dias)),
            })
    linhas.sort(key=lambda r: (r["janela"], r["lote"], r["praca"]))
    return linhas


def dividir(num: int, den: int) -> str:
    return str((Decimal(num) / Decimal(den)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def meses_disponiveis(chaves: dict[tuple[str, str, str], dict[str, Any]], ano: int) -> list[str]:
    """Meses AAAA-MM com dado no ano — para declarar se a janela 2025_nt está completa."""
    meses: set[str] = set()
    for c in chaves.values():
        for d in c["dias"]:
            if d.startswith(f"{ano}-"):
                meses.add(d[:7])
    return sorted(meses)


def executar(raw_dir: pathlib.Path = RAW_DIR, saida_dir: pathlib.Path = RESULTADOS_DIR,
             manifest_path: pathlib.Path = BASE_DIR / "manifest.json") -> dict[str, Any]:
    manifest = carregar_manifest(manifest_path)
    entradas: dict[str, dict[str, Any]] = {}
    for rar in RARS.values():
        entradas[rar] = {"caminho": f"raw/artesp-volume-pedagio/{rar}", "sha256": conferir_bruto(raw_dir / rar, manifest)}

    chaves, controle = acumular_rars(raw_dir)
    linhas = apurar_janelas(chaves)
    meses_2025 = meses_disponiveis(chaves, 2025)
    janela_meses_2025 = [f"2025-{m:02d}" for m in range(1, 7)]
    faltam = [m for m in janela_meses_2025 if m not in meses_2025]

    saida_dir.mkdir(parents=True, exist_ok=True)
    salvar_csv_e_prov(
        saida_dir / "vmda_janelas_praca.csv",
        COLUNAS,
        linhas,
        entradas,
        {
            "janelas": dict(JANELAS),
            "vmda": "passagens (LEVE+MOTO+PESADO, VALIDAS+ISENTAS+EVASAO, sem equivalencia de eixos) somadas nos sentidos / dias com dado na janela",
            "dia_com_dado": "dia com ao menos uma linha da praça em algum sentido, dentro da janela",
            "meses_disponiveis_2025": meses_2025,
            "meses_2025_faltantes_na_janela": faltam,
            "janela_completa_2025_nt": not faltam,
            "linhas_volume": controle["linhas"],
            "arquivos_csv": len(controle["arquivos_csv"]),
        },
        obter_git_commit(ROOT),
        SCRIPT_RELATIVO,
    )
    return {"linhas": linhas, "controle": controle, "meses_2025": meses_2025, "faltam": faltam}


def main() -> int:
    r = executar()
    n24 = sum(1 for l in r["linhas"] if l["janela"] == "2024")
    n25 = sum(1 for l in r["linhas"] if l["janela"] == "2025_nt")
    print(f"praça-janela 2024: {n24}; 2025_nt: {n25}; meses 2025 disponíveis: {len(r['meses_2025'])} (faltam na janela: {r['faltam']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
