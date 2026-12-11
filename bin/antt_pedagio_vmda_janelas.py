#!/usr/bin/env python3
"""VMDa por praça da ANTT nas duas janelas do plano cl_dnit (Passo 1, Decisão 1).

Janelas (Decisão 1 do plano pnct-vmda/cl_dnit, espelhando as notas técnicas):
  - `2024`: ano civil, 01/01/2024 a 31/12/2024 (NT 005/2025, p. 7);
  - `2025_nt`: 01/07/2024 a 30/06/2025 (NT 001/2026, p. 11).

Fonte: conjunto *volume de tráfego equivalente* (`volume_total`, que reconcilia com o
irmão físico — nunca `volume_veiculo_equivalente`), arquivos mensais consolidados de
2024 e 2025. VMDa em **veículos**.

Regra (Decisão 1): VMDa = média simples dos dias com volume na janela — soma do
`volume_total` dos meses com dado ÷ soma dos dias de calendário desses meses, somando
os dois sentidos. Praça que cobra um sentido só na janela é marcada (`cobra_um_sentido`),
nunca dobrada. Moto entra no volume total; `volume_sem_moto` vai em coluna própria.

Saída (com `.prov.json` vizinho): `bases/antt-volume-pedagio/resultados/vmda_janelas_praca.csv`.

Uso: python3 bin/antt_pedagio_vmda_janelas.py
"""
from __future__ import annotations

import calendar
import pathlib
import sys
from collections import defaultdict
from decimal import Decimal
from typing import Any, Iterable

try:
    from bin.antt_pedagio_apuracao import (
        calcular_sha256,
        formatar_decimal,
        ler_volume,
        obter_git_commit,
        salvar_csv_e_prov,
    )
except ImportError:  # chamado com bin/ no sys.path
    from antt_pedagio_apuracao import (  # type: ignore[no-redef]
        calcular_sha256,
        formatar_decimal,
        ler_volume,
        obter_git_commit,
        salvar_csv_e_prov,
    )

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw" / "antt-volume-pedagio"
RESULTADOS_DIR = ROOT / "bases" / "antt-volume-pedagio" / "resultados"
SCRIPT_RELATIVO = "bin/antt_pedagio_vmda_janelas.py"
PREFIXO_EQ = "volume-trafego-equivalente-praca-pedagio"

# (inicio, fim) como tuplas (ano, mes), inclusivas
JANELAS: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "2024": ((2024, 1), (2024, 12)),
    "2025_nt": ((2024, 7), (2025, 6)),
}
JANELAS_ISO = {j: f"{ini[0]:04d}-{ini[1]:02d}-01" for j, (ini, _) in JANELAS.items()}
ARQUIVOS_EQ = {ano: f"{PREFIXO_EQ}-{ano}_mensal_consolidado.csv" for ano in (2024, 2025)}

COLUNAS = (
    "janela", "inicio", "fim",
    "concessionaria", "praca", "sentidos", "n_sentidos", "cobra_um_sentido",
    "n_meses", "meses_na_janela", "dias_calendario",
    "volume_total", "volume_sem_moto",
    "volume_crescente", "dias_crescente", "volume_decrescente", "dias_decrescente",
    "vmda", "vmda_sem_moto",
)


def dias_do_mes(ano: int, mes: int) -> int:
    return calendar.monthrange(ano, mes)[1]


def fim_iso(janela: str) -> str:
    _, (a, m) = JANELAS[janela]
    return f"{a:04d}-{m:02d}-{dias_do_mes(a, m):02d}"


def acumular_por_mes(
    registros: Iterable[dict[str, Any]],
    destino: dict[tuple[str, str], dict[str, Any]],
) -> int:
    """Acumula registros do ler_volume em `destino[(concessionaria, praca)].

    Cada praça guarda: `vol[(ano, mes)]`, `vol_sem_moto[(ano, mes)]` (tipo != moto) e
    `vol_sentido[sentido][(ano, mes)]`. Devolve o número de linhas lidas.
    """
    n = 0
    for r in registros:
        conc = str(r.get("concessionaria", "")).strip()
        praca = str(r.get("praca", "")).strip()
        sentido = str(r.get("sentido", "")).strip()
        am = (int(r["ano_linha"]), int(r["mes"]))
        v = r["volume_total"] if isinstance(r.get("volume_total"), Decimal) else Decimal("0")
        ag = destino.setdefault((conc, praca), {"vol": defaultdict(Decimal), "vol_sem_moto": defaultdict(Decimal), "vol_sentido": defaultdict(lambda: defaultdict(Decimal))})
        ag["vol"][am] += v
        if str(r.get("tipo_norm") or "").strip() != "moto":
            ag["vol_sem_moto"][am] += v
        ag["vol_sentido"][sentido][am] += v
        n += 1
    return n


def na_janela(am: tuple[int, int], janela: str) -> bool:
    ini, fim = JANELAS[janela]
    return ini <= am <= fim


def mascara_meses(meses: list[tuple[int, int]]) -> str:
    return ";".join(f"{a:04d}-{m:02d}" for a, m in meses)


def apurar_janelas(
    praticas: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, str]]:
    """Devolve uma linha por (janela, praça) com VMDa, dias e sentidos na janela."""
    linhas: list[dict[str, str]] = []
    for janela, (ini, fim) in JANELAS.items():
        for (conc, praca), ag in sorted(praticas.items()):
            meses = sorted(am for am in ag["vol"] if ini <= am <= fim)
            if not meses:
                continue  # praça sem nenhum mês com dado na janela
            dias_cal = sum(dias_do_mes(a, m) for a, m in meses)
            v_tot = sum((ag["vol"][am] for am in meses), Decimal("0"))
            v_sem_moto = sum((ag["vol_sem_moto"][am] for am in meses), Decimal("0"))

            sentidos_presentes = sorted(s for s, por_mes in ag["vol_sentido"].items() if any(ini <= am <= fim for am in por_mes))
            n_sentidos = len(sentidos_presentes)
            por_mes_c = ag["vol_sentido"]["Crescente"] if "Crescente" in sentidos_presentes else {}
            v_c = sum((por_mes_c.get(am, Decimal("0")) for am in meses), Decimal("0")) if por_mes_c else None
            dias_c = sum(dias_do_mes(a, m) for a, m in por_mes_c if ini <= (a, m) <= fim)
            por_mes_d = ag["vol_sentido"]["Decrescente"] if "Decrescente" in sentidos_presentes else {}
            v_d = sum((por_mes_d.get(am, Decimal("0")) for am in meses), Decimal("0")) if por_mes_d else None
            dias_d = sum(dias_do_mes(a, m) for a, m in por_mes_d if ini <= (a, m) <= fim)

            linhas.append({
                "janela": janela,
                "inicio": JANELAS_ISO[janela],
                "fim": fim_iso(janela),
                "concessionaria": conc,
                "praca": praca,
                "sentidos": ";".join(sentidos_presentes),
                "n_sentidos": str(n_sentidos),
                "cobra_um_sentido": "1" if n_sentidos < 2 else "0",
                "n_meses": str(len(meses)),
                "meses_na_janela": mascara_meses(meses),
                "dias_calendario": str(dias_cal),
                "volume_total": formatar_decimal(v_tot, 2),
                "volume_sem_moto": formatar_decimal(v_sem_moto, 2),
                "volume_crescente": formatar_decimal(v_c, 2) if v_c is not None else "",
                "dias_crescente": str(dias_c) if v_c is not None else "",
                "volume_decrescente": formatar_decimal(v_d, 2) if v_d is not None else "",
                "dias_decrescente": str(dias_d) if v_d is not None else "",
                "vmda": formatar_decimal(v_tot / Decimal(str(dias_cal)), 2),
                "vmda_sem_moto": formatar_decimal(v_sem_moto / Decimal(str(dias_cal)), 2),
            })
    linhas.sort(key=lambda r: (r["janela"], r["concessionaria"], r["praca"]))
    return linhas


def executar(raw_dir: pathlib.Path = RAW_DIR, saida_dir: pathlib.Path = RESULTADOS_DIR) -> dict[str, Any]:
    praticas: dict[tuple[str, str], dict[str, Any]] = {}
    entradas: dict[str, dict[str, Any]] = {}
    linhas_por_arquivo: dict[str, int] = {}
    for ano, nome in ARQUIVOS_EQ.items():
        caminho = raw_dir / nome
        if not caminho.exists():
            raise SystemExit(f"ERRO DURO: {caminho} ausente — rode bin/baixa_antt_pedagio.py")
        entradas[nome] = {"caminho": f"raw/antt-volume-pedagio/{nome}", "sha256": calcular_sha256(caminho)}
        linhas_por_arquivo[nome] = acumular_por_mes(ler_volume(caminho, PREFIXO_EQ, ano), praticas)

    # Meses com dado fora das duas janelas (ex.: jul-dez/2025 do consolidado de 2025): registrados, não descartados em silêncio.
    meses_fora: dict[tuple[int, int], int] = defaultdict(int)
    uniao = [(2024, 1), (2025, 6)]
    for ag in praticas.values():
        for am in ag["vol"]:
            if not (uniao[0] <= am <= uniao[1]):
                meses_fora[am] += 1

    linhas = apurar_janelas(praticas)
    saida_dir.mkdir(parents=True, exist_ok=True)
    salvar_csv_e_prov(
        saida_dir / "vmda_janelas_praca.csv",
        COLUNAS,
        linhas,
        entradas,
        {
            "janelas": {j: {"inicio": JANELAS_ISO[j], "fim": fim_iso(j)} for j in JANELAS},
            "vmda": "soma de volume_total dos meses com dado / soma dos dias de calendário desses meses, sentidos somados, nunca eixo equivalente",
            "cobra_um_sentido": "praça com menos de 2 sentidos com volume na janela; marcada, nunca dobrada",
            "linhas_por_arquivo": linhas_por_arquivo,
            "meses_com_dado_fora_das_janelas": {f"{a:04d}-{m:02d}": n for (a, m), n in sorted(meses_fora.items())},
            "pracas": len(praticas),
        },
        obter_git_commit(ROOT),
        SCRIPT_RELATIVO,
    )
    return {"linhas": linhas, "pracas": len(praticas)}


def main() -> int:
    r = executar()
    n24 = sum(1 for l in r["linhas"] if l["janela"] == "2024")
    n25 = sum(1 for l in r["linhas"] if l["janela"] == "2025_nt")
    unicas = sum(1 for l in r["linhas"] if l["cobra_um_sentido"] == "1")
    print(f"praças: {r['pracas']}; linhas 2024: {n24}; linhas 2025_nt: {n25}; praça-janela com um sentido só: {unicas}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
