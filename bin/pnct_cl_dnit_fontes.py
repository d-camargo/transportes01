#!/usr/bin/env python3
"""Fontes PNCT do plano cl_dnit: VMDa dos postos contínuos nas duas janelas e VMD dos ciclos
de cobertura (Passo 1, Decisão 1).

Janelas (Decisão 1 do plano pnct-vmda/cl_dnit, espelhando as notas técnicas):
  - `2024`: ano civil, 2024-01-01 a 2024-12-31 (NT 005/2025, p. 7);
  - `2025_nt`: 2024-07-01 a 2025-06-30 (NT 001/2026, p. 11).

Postos contínuos (todos os 699 do país): para cada janela, VMDa = média ponderada por dias
do VMDm mensal (`_vmdm.csv` — regra do `bases/pnct-vmda/FONTE.md`: volume medido em janela
personalizada sai EXCLUSIVAMENTE do `_vmdm.csv`, nunca do `_vtd.csv`), `dias_validos` = ΣNºDias
na janela, e `maior_seq_consecutiva` = maior sequência de dias válidos consecutivos na janela
(datas das linhas Total do `_vtd.csv`; a regra das notas é o mínimo de 7 dias consecutivos).
Guarda dura: quando a ficha 2024 existe, o valor da janela 2024 reproduz a ficha física
(dias exatos; valor na tolerância de arredondamento já medida). A ficha 2025 NÃO é conferida
nem trazida: cobre jan-out/2025, janela diversa da `2025_nt` (FONTE.md, "Janelas temporais
distintas").

Postos de cobertura (todos os 224): VMD de cada ciclo a partir do CSV hora a hora
(`vmd_ciclo` de `bin/pnct_casamento_postos.py`, sem anualizar), com `n_dias_completos`
(a NT exige mínimo de 6 dias válidos) e a que janela(s) a coleta pertence (pelo `inicio`:
janela 2024 se em 2024 civil; janela 2025_nt se em jul/2024-jun/2025 — coleta iniciada em
jul-dez/2024 pertence às duas).

Saídas em `bases/pnct-vmda/resultados/cl_dnit/` (com `.prov.json` vizinho):
  - `fontes_continua_janelas.csv`: uma linha por (posto contínuo, janela);
  - `fontes_cobertura_ciclos.csv`: uma linha por (posto de cobertura, ciclo).

Uso: python3 bin/pnct_cl_dnit_fontes.py
"""
from __future__ import annotations

import calendar
import csv
import datetime as dt
import hashlib
import io
import json
import pathlib
import re
import sys
import zipfile
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.antt_pedagio_apuracao import calcular_sha256, obter_git_commit, salvar_csv_e_prov
from bin.kriging_benchmark_justo import TOL_FICHA, conferir_ficha, ler_vmdm, medido_janela
from bin.pnct_casamento_postos import vmd_ciclo

RAW_CONTAGENS = ROOT / "raw" / "pnct-contagens"
RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"
SCRIPT_RELATIVO = "bin/pnct_cl_dnit_fontes.py"

# (inicio, fim) como (ano, mes) inclusivos; 2025_nt é a JANELA_2025 da NT 001/2026 (p. 11)
JANELAS: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "2024": ((2024, 1), (2024, 12)),
    "2025_nt": ((2024, 7), (2025, 6)),
}
JANELAS_ISO = {
    "2024": ("2024-01-01", "2024-12-31"),
    "2025_nt": ("2024-07-01", "2025-06-30"),
}
ANOS_ZIP = (2024, 2025)

COLUNAS_CONTINUA = (
    "id_posto", "janela", "inicio", "fim",
    "uf", "br", "km", "lat", "lon",
    "arquivos_vmdm", "arquivos_vtd",
    "dias_validos", "vmda_janela", "maior_seq_consecutiva", "dias_vtd_na_janela", "confere_dias_vtd",
    "ficha_dias", "ficha_total", "conferiu_ficha",
)
COLUNAS_COBERTURA = (
    "id_posto", "uf", "br", "km", "lat", "lon",
    "ciclo", "inicio", "fim", "na_janela_2024", "na_janela_2025_nt",
    "n_dias_completos", "n_dias_parciais", "vmd_ciclo", "motivo",
)


def fim_data(janela: str) -> dt.date:
    a, m = JANELAS[janela][1]
    return dt.date(a, m, calendar.monthrange(a, m)[1])


def _datas_janela(janela: str) -> tuple[dt.date, dt.date]:
    ai, mi = JANELAS[janela][0]
    return dt.date(ai, mi, 1), fim_data(janela)


def ler_datas_vtd(texto: str) -> list[dt.date]:
    """Datas das linhas Total do `_vtd.csv` (um dia válido por linha com data)."""
    datas: list[dt.date] = []
    leitor = csv.reader(io.StringIO(texto.lstrip("\ufeff")), delimiter=";")
    for row in leitor:
        if len(row) < 3:
            continue
        dia, sentido = row[0].strip(), row[1].strip()
        if sentido.lower() != "total":
            continue
        m = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", dia)
        if not m:
            continue
        datas.append(dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1))))
    return datas


def maior_sequencia_consecutiva(datas: list[dt.date]) -> int:
    """Maior corrida de dias consecutivos numa lista de datas (regra das NTs: mínimo 7)."""
    if not datas:
        return 0
    ordenadas = sorted(set(datas))
    melhor = atual = 1
    for prev, d in zip(ordenadas, ordenadas[1:]):
        atual = atual + 1 if (d - prev).days == 1 else 1
        melhor = max(melhor, atual)
    return melhor


def _chave_ordenada(ano: int, mes: int) -> tuple[int, int]:
    return (ano, mes)


def _na_janela(ano: int, mes: int, janela: str) -> bool:
    ini, fim = JANELAS[janela]
    return ini <= (ano, mes) <= fim


def processar_continuo(
    pid: str,
    ficha: dict[str, Any],
    zip_path: pathlib.Path,
    membros_esperados: dict[str, str],
) -> list[dict[str, str]]:
    """Duas linhas (uma por janela) de um posto contínuo. Guardas: sha dos membros e ficha 2024."""
    meses_por_ano: dict[int, list[tuple[int, int, float]]] = {}
    datas_por_ano: dict[int, list[dt.date]] = {}
    with zipfile.ZipFile(zip_path) as z:
        nomes = z.namelist()
        for ano in ANOS_ZIP:
            vmdm_names = [n for n in nomes if n.endswith(f"_{ano}_vmdm.csv")]
            if vmdm_names:
                vmdm_sha = hashlib.sha256(z.read(vmdm_names[0])).hexdigest()
                if membros_esperados.get(vmdm_names[0]) not in (None, vmdm_sha):
                    raise SystemExit(f"ERRO DURO: sha256 divergente em {pid} :: {vmdm_names[0]}")
                meses_por_ano[ano] = ler_vmdm(z.read(vmdm_names[0]).decode("utf-8-sig", errors="replace"))
            vtd_names = [n for n in nomes if n.endswith(f"_{ano}_vtd.csv")]
            if vtd_names:
                vtd_sha = hashlib.sha256(z.read(vtd_names[0])).hexdigest()
                if membros_esperados.get(vtd_names[0]) not in (None, vtd_sha):
                    raise SystemExit(f"ERRO DURO: sha256 divergente em {pid} :: {vtd_names[0]}")
                datas_por_ano[ano] = ler_datas_vtd(z.read(vtd_names[0]).decode("utf-8-sig", errors="replace"))

    # Ficha física 2024 (guarda aplicada na janela 2024, mesma do benchmark: TOL_FICHA)
    ficha_2024 = next((v for v in ficha.get("vmda", []) if v.get("ano") == 2024), None)
    ficha_dias = int(ficha_2024.get("diasConsiderados", 0)) if ficha_2024 else 0
    ficha_total = ficha_2024.get("total") if ficha_2024 else None

    linhas: list[dict[str, str]] = []
    for janela in JANELAS:
        ini_d, fim_d = _datas_janela(janela)
        vmda, dias = medido_janela(
            {a: [t for t in meses] for a, meses in meses_por_ano.items()},
            JANELAS[janela][0],
            JANELAS[janela][1],
        )
        datas_na_janela = [d for ano in ANOS_ZIP for d in datas_por_ano.get(ano, []) if ini_d <= d <= fim_d]
        conferiu = ""
        if janela == "2024" and ficha_2024 is not None and ficha_dias > 0:
            conferir_ficha(vmda, dias, float(ficha_total), ficha_dias, tol=TOL_FICHA)
            conferiu = "1"
        linhas.append({
            "id_posto": pid,
            "janela": janela,
            "inicio": JANELAS_ISO[janela][0],
            "fim": JANELAS_ISO[janela][1],
            "uf": str(ficha.get("uf", "")),
            "br": str(ficha.get("br", "")),
            "km": str(ficha.get("km", "")),
            "lat": str(ficha.get("latitude", "")),
            "lon": str(ficha.get("longitude", "")),
            "arquivos_vmdm": ";".join(str(a) for a in sorted(meses_por_ano)),
            "arquivos_vtd": ";".join(str(a) for a in sorted(datas_por_ano)),
            "dias_validos": str(dias),
            "vmda_janela": f"{vmda:.2f}" if vmda is not None else "",
            "maior_seq_consecutiva": str(maior_sequencia_consecutiva(datas_na_janela)) if datas_na_janela else "",
            "dias_vtd_na_janela": str(len(datas_na_janela)),
            "confere_dias_vtd": "1" if dias == len(datas_na_janela) else "0",
            "ficha_dias": str(ficha_dias) if janela == "2024" and ficha_2024 else "",
            "ficha_total": f"{ficha_total}" if janela == "2024" and ficha_2024 else "",
            "conferiu_ficha": conferiu,
        })
    return linhas


def processar_cobertura(
    pid: str,
    ficha: dict[str, Any],
    zip_path: pathlib.Path,
    membros_esperados: dict[str, str],
) -> list[dict[str, str]]:
    """Uma linha por ciclo de coleta, com VMD hora a hora e as janelas a que pertence."""
    linhas: list[dict[str, str]] = []
    coletas = ficha.get("coletas", [])
    if not coletas or not zip_path.exists():
        return linhas
    with zipfile.ZipFile(zip_path) as z:
        nomes = z.namelist()
        for c in sorted(coletas, key=lambda x: str(x.get("ciclo", ""))):
            inicio = str(c.get("inicio", ""))[:10]
            fim = str(c.get("fim", ""))[:10]
            ciclo = str(c.get("ciclo", ""))
            try:
                d_inicio = dt.date.fromisoformat(inicio)
            except ValueError:
                d_inicio = None
            na_2024 = "1" if d_inicio and dt.date(2024, 1, 1) <= d_inicio <= dt.date(2024, 12, 31) else "0"
            na_2025_nt = "1" if d_inicio and dt.date(2024, 7, 1) <= d_inicio <= dt.date(2025, 6, 30) else "0"

            motivo = ""
            vmd_str = n_comp = n_parc = ""
            ano = inicio[:4] if inicio[:4].isdigit() else ""
            matches = [n for n in nomes if n.endswith(f"_{ciclo}.csv")] if ano else []
            matches = [n for n in matches if f"/{ano}/" in n]
            if not matches:
                motivo = "csv_ausente_no_zip"
            else:
                csv_name = matches[0]
                csv_bytes = z.read(csv_name)
                sha = hashlib.sha256(csv_bytes).hexdigest()
                if membros_esperados.get(csv_name) not in (None, sha):
                    raise SystemExit(f"ERRO DURO: sha256 divergente em {pid} :: {csv_name}")
                vmd, n_c, n_p, mot = vmd_ciclo(csv_bytes.decode("utf-8-sig", errors="replace"))
                if mot:
                    motivo = mot
                else:
                    vmd_str = f"{vmd:.2f}"
                    n_comp = str(n_c)
                    n_parc = str(n_p)
            linhas.append({
                "id_posto": pid,
                "uf": str(ficha.get("uf", "")),
                "br": str(ficha.get("br", "")),
                "km": str(ficha.get("km", "")),
                "lat": str(ficha.get("lat", "")),
                "lon": str(ficha.get("lng", "")),
                "ciclo": ciclo,
                "inicio": inicio,
                "fim": fim,
                "na_janela_2024": na_2024,
                "na_janela_2025_nt": na_2025_nt,
                "n_dias_completos": n_comp,
                "n_dias_parciais": n_parc,
                "vmd_ciclo": vmd_str,
                "motivo": motivo,
            })
    return linhas


def executar(raw_dir: pathlib.Path = RAW_CONTAGENS, saida_dir: pathlib.Path = RESULTADOS_DIR) -> dict[str, Any]:
    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"ERRO DURO: {manifest_path} ausente — rode bin/baixa_pnct_contagens.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    postos_manifest = manifest.get("postos", {})

    linhas_continua: list[dict[str, str]] = []
    linhas_cobertura: list[dict[str, str]] = []
    for tipo, esperado in (("continua", 699), ("cobertura", 224)):
        det_dir = raw_dir / "detalhes" / tipo
        pids = sorted(p.stem for p in det_dir.glob("*.json"))
        if len(pids) != esperado:
            raise SystemExit(f"ERRO DURO: esperado {esperado} postos {tipo}, obtido {len(pids)}")
        for pid in pids:
            ficha = json.loads((det_dir / f"{pid}.json").read_text(encoding="utf-8"))
            membros = postos_manifest.get(f"{tipo}/{pid}", {}).get("membros", {})
            zip_path = raw_dir / "zips" / tipo / f"{pid}.zip"
            if tipo == "continua":
                if not zip_path.exists():
                    raise SystemExit(f"ERRO DURO: zip ausente do contínuo {pid}")
                linhas_continua += processar_continuo(pid, ficha, zip_path, membros)
            else:
                linhas_cobertura += processar_cobertura(pid, ficha, zip_path, membros)

    linhas_continua.sort(key=lambda r: (r["id_posto"], r["janela"]))
    linhas_cobertura.sort(key=lambda r: (r["id_posto"], r["ciclo"]))
    saida_dir.mkdir(parents=True, exist_ok=True)
    entradas = {"manifest_contagens": {"caminho": "raw/pnct-contagens/manifest.json", "sha256": calcular_sha256(manifest_path)}}
    constantes = {
        "janelas": {j: {"inicio": JANELAS_ISO[j][0], "fim": JANELAS_ISO[j][1]} for j in JANELAS},
        "vmda_continua": "media ponderada por dias do VMDm mensal (_vmdm.csv), nunca do _vtd.csv (FONTE.md)",
        "dias_validos": "soma de No Dias das linhas Total do _vmdm.csv dentro da janela",
        "maior_seq_consecutiva": "maior corrida de dias consecutivos com linha Total no _vtd.csv dentro da janela; regra das NTs: minimo 7",
        "cobertura_min_dias": 6,
        "cobertura_na_janela": "pela data de inicio da coleta; coleta iniciada em jul-dez/2024 pertence as duas janelas",
        "guarda_ficha_2024": f"janela 2024 reproduz a ficha fisica (dias exatos, tolerancia {TOL_FICHA}) quando a ficha existe",
        "ficha_2025": "nao trazida: cobre jan-out/2025, janela diversa da 2025_nt (FONTE.md)",
        "postos_continua": len(linhas_continua) // 2,
        "postos_cobertura": len({r["id_posto"] for r in linhas_cobertura}),
        "ciclos_cobertura": len(linhas_cobertura),
    }
    salvar_csv_e_prov(saida_dir / "fontes_continua_janelas.csv", COLUNAS_CONTINUA, linhas_continua,
                      entradas, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO)
    salvar_csv_e_prov(saida_dir / "fontes_cobertura_ciclos.csv", COLUNAS_COBERTURA, linhas_cobertura,
                      entradas, constantes, obter_git_commit(ROOT), SCRIPT_RELATIVO)
    return {"continua": linhas_continua, "cobertura": linhas_cobertura}


def main() -> int:
    r = executar()
    n_seq7 = sum(1 for l in r["continua"] if l["maior_seq_consecutiva"] and int(l["maior_seq_consecutiva"]) >= 7)
    n_conf = sum(1 for l in r["continua"] if l["conferiu_ficha"] == "1")
    cic_24 = sum(1 for l in r["cobertura"] if l["na_janela_2024"] == "1")
    cic_25 = sum(1 for l in r["cobertura"] if l["na_janela_2025_nt"] == "1")
    print(f"contínuos: {len(r['continua'])} linhas ({len(r['continua'])//2} postos); fichas 2024 conferidas: {n_conf}; "
          f"janelas com seq >= 7 dias: {n_seq7}; ciclos cobertura: {len(r['cobertura'])} (na janela 2024: {cic_24}; na 2025_nt: {cic_25})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
