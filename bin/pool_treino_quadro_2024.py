#!/usr/bin/env python3
"""Conciliação do pool de treino selecionado 2024 (`cl_dnit`) com o quadro do mapa da área de estudo.

Cruza o pool selecionado (`selecionado_primaria == 1`) em `pontos_contagem_2024.csv`
com o quadro geográfico definido pelos 100 postos-alvo de `mapa_area_estudo_2024_postos.csv`
acrescendo `MARGEM_GRAUS` (1,5° nos quatro lados, via `caixa_com_margem`) e a regra de
inclusão com borda fechada (`<=`) de `pnct_cl_dnit_mapa.treino_no_quadro`.

Gates duros de reconciliação (`sys.exit(3)` em qualquer divergência):
- Gate (a): reconcilia o pool selecionado (total e por fonte) contra
  `kriging_benchmark_justo_desempenho.csv` (`ano_base == 2024`).
- Gate (b): reconcilia os pontos dentro do quadro (total e por fonte) contra
  `leitura_area_estudo_2024.csv` (`nivel == total` e `nivel == fonte`).
- Conferência de SHA-256 contra os `.prov.json` vizinhos (quando presentes) e
  consistência de `constantes.caixa_final` em `mapa_area_estudo_2024_postos.prov.json`.

Saídas versionadas:
- `bases/pnct-vmda/resultados/cl_dnit/pool_treino_quadro_2024.csv`
- `bases/pnct-vmda/resultados/cl_dnit/pool_treino_quadro_2024.prov.json`

Topo estritamente stdlib-only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import json
import math
import pathlib
import sys
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.baseline_media_global import (  # noqa: E402
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    obter_git_commit,
)
from bin.mapa_area_estudo_2025 import (  # noqa: E402
    Caixa,
    MARGEM_GRAUS,
    caixa_com_margem,
)
from bin.pnct_cl_dnit_mapa import (  # noqa: E402
    FONTES_TREINO,
    treino_no_quadro,
)

SCRIPT: str = "bin/pool_treino_quadro_2024.py"
LINHAGEM: str = "cl_dnit"
ANO_BASE: str = "2024"

DIR_RESULTADOS: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados" / LINHAGEM
CSV_PONTOS: pathlib.Path = DIR_RESULTADOS / "pontos_contagem_2024.csv"
CSV_POSTOS: pathlib.Path = DIR_RESULTADOS / "mapa_area_estudo_2024_postos.csv"
CSV_DESEMPENHO: pathlib.Path = DIR_RESULTADOS / "kriging_benchmark_justo_desempenho.csv"
CSV_LEITURA: pathlib.Path = DIR_RESULTADOS / "leitura_area_estudo_2024.csv"

SAIDA_CSV: pathlib.Path = DIR_RESULTADOS / "pool_treino_quadro_2024.csv"
SAIDA_PROV: pathlib.Path = DIR_RESULTADOS / "pool_treino_quadro_2024.prov.json"

FONTES_ORDEM: tuple[str, ...] = tuple(sorted(FONTES_TREINO.keys()))

COLUNAS_CSV: tuple[str, ...] = (
    "linhagem",
    "ano_base",
    "fonte",
    "n_pool",
    "n_dentro_quadro",
    "n_fora_quadro",
    "ids_fora_quadro",
    "ufs_fora_quadro",
    "brs_fora_quadro",
    "quadro_lon_min",
    "quadro_lat_min",
    "quadro_lon_max",
    "quadro_lat_max",
)


def _falha_gate(gate: str, contexto: str, esperado: Any, obtido: Any) -> None:
    """Imprime diagnóstico esperado × obtido em stderr e termina com exit 3."""
    print(
        f"ERRO DURO [{gate}] em {contexto}:\n"
        f"  esperado: {esperado}\n"
        f"  obtido:   {obtido}",
        file=sys.stderr,
    )
    sys.exit(3)


def _ler_csv(caminho: pathlib.Path) -> list[dict[str, str]]:
    with open(caminho, encoding="utf-8", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def parsear_pool_por_fonte(texto: str) -> dict[str, int]:
    """Interpreta `pool_por_fonte` no formato `fonte=n;fonte2=n2`."""
    out: dict[str, int] = {}
    bruto = (texto or "").strip()
    if not bruto:
        raise ValueError("pool_por_fonte vazio")
    for item in bruto.split(";"):
        parte = item.strip()
        if not parte or "=" not in parte:
            raise ValueError(f"Entrada malformada em pool_por_fonte: {parte!r}")
        k, v = parte.split("=", 1)
        chave = k.strip()
        if not chave or chave in out:
            raise ValueError(f"Chave inválida ou duplicada em pool_por_fonte: {chave!r}")
        out[chave] = int(v.strip())
    return out


def _motivo_fora(lon: float, lat: float, caixa: Caixa) -> str:
    """Descreve quais limites da caixa o ponto viola."""
    motivos: list[str] = []
    if lon < caixa.lon_min:
        motivos.append("lon < lon_min")
    if lon > caixa.lon_max:
        motivos.append("lon > lon_max")
    if lat < caixa.lat_min:
        motivos.append("lat < lat_min")
    if lat > caixa.lat_max:
        motivos.append("lat > lat_max")
    return ";".join(motivos)


def classificar_pool_no_quadro(
    pontos_pool: Sequence[Mapping[str, Any]],
    caixa: Caixa,
    linhagem: str = LINHAGEM,
    ano_base: str = ANO_BASE,
    fontes_ordem: Sequence[str] = FONTES_ORDEM,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Classifica os pontos do pool em dentro/fora da caixa (borda inclusa: `<=`).

    Reutiliza diretamente `pnct_cl_dnit_mapa.treino_no_quadro`.
    Devolve `(linhas_csv, pontos_fora_detalhe)` com uma linha por fonte em `fontes_ordem`
    seguida da linha `todas`.
    """
    fontes_validas = set(fontes_ordem)
    vistos: set[str] = set()
    pontos_norm: list[dict[str, str]] = []

    for p in pontos_pool:
        pid = str(p.get("id", "")).strip()
        if not pid:
            raise ValueError(f"Ponto do pool sem id: {p!r}")
        if pid in vistos:
            raise ValueError(f"id duplicado no pool: {pid!r}")
        vistos.add(pid)

        fonte = str(p.get("fonte", "")).strip()
        if fonte not in fontes_validas:
            raise ValueError(f"Fonte desconhecida no pool para id={pid!r}: {fonte!r}")

        lon_raw = str(p.get("lon", "")).strip()
        lat_raw = str(p.get("lat", "")).strip()
        if not lon_raw or not lat_raw:
            raise ValueError(f"Coordenada ausente no pool para id={pid!r}")
        lon_f = float(lon_raw)
        lat_f = float(lat_raw)
        if not (math.isfinite(lon_f) and math.isfinite(lat_f)):
            raise ValueError(f"Coordenada não finita no pool para id={pid!r}: ({lon_raw}, {lat_raw})")

        pontos_norm.append({k: "" if v is None else str(v) for k, v in p.items()})

    caixa_tupla = (caixa.lon_min, caixa.lat_min, caixa.lon_max, caixa.lat_max)
    dentro = treino_no_quadro(pontos_norm, caixa_tupla)
    ids_dentro = {str(p["id"]).strip() for p in dentro}
    fora = [p for p in pontos_norm if str(p["id"]).strip() not in ids_dentro]

    if len(dentro) + len(fora) != len(pontos_norm):
        raise ValueError(
            f"Partição dentro/fora não fecha: {len(dentro)} + {len(fora)} != {len(pontos_norm)}"
        )

    lon_min_s = f"{caixa.lon_min:.6f}"
    lat_min_s = f"{caixa.lat_min:.6f}"
    lon_max_s = f"{caixa.lon_max:.6f}"
    lat_max_s = f"{caixa.lat_max:.6f}"

    linhas_csv: list[dict[str, str]] = []
    soma_pool = 0
    soma_dentro = 0
    soma_fora = 0

    for fonte in fontes_ordem:
        pool_f = [p for p in pontos_norm if p["fonte"].strip() == fonte]
        dentro_f = [p for p in dentro if str(p["fonte"]).strip() == fonte]
        fora_f = sorted(
            (p for p in fora if p["fonte"].strip() == fonte),
            key=lambda r: r["id"].strip(),
        )
        n_pool = len(pool_f)
        n_dentro = len(dentro_f)
        n_fora = len(fora_f)
        if n_pool != n_dentro + n_fora:
            raise ValueError(
                f"Invariante de soma violada na fonte {fonte}: {n_pool} != {n_dentro} + {n_fora}"
            )
        soma_pool += n_pool
        soma_dentro += n_dentro
        soma_fora += n_fora

        linhas_csv.append(
            {
                "linhagem": linhagem,
                "ano_base": ano_base,
                "fonte": fonte,
                "n_pool": str(n_pool),
                "n_dentro_quadro": str(n_dentro),
                "n_fora_quadro": str(n_fora),
                "ids_fora_quadro": ";".join(p["id"].strip() for p in fora_f),
                "ufs_fora_quadro": ";".join(p.get("uf", "").strip() for p in fora_f),
                "brs_fora_quadro": ";".join(p.get("br", "").strip() for p in fora_f),
                "quadro_lon_min": lon_min_s,
                "quadro_lat_min": lat_min_s,
                "quadro_lon_max": lon_max_s,
                "quadro_lat_max": lat_max_s,
            }
        )

    fora_todos = sorted(fora, key=lambda r: r["id"].strip())
    if soma_pool != len(pontos_norm) or soma_dentro != len(dentro) or soma_fora != len(fora_todos):
        raise ValueError(
            "Invariante de soma das fontes violada: "
            f"fontes=({soma_pool}, {soma_dentro}, {soma_fora}) vs "
            f"total=({len(pontos_norm)}, {len(dentro)}, {len(fora_todos)})"
        )

    linhas_csv.append(
        {
            "linhagem": linhagem,
            "ano_base": ano_base,
            "fonte": "todas",
            "n_pool": str(soma_pool),
            "n_dentro_quadro": str(soma_dentro),
            "n_fora_quadro": str(soma_fora),
            "ids_fora_quadro": ";".join(p["id"].strip() for p in fora_todos),
            "ufs_fora_quadro": ";".join(p.get("uf", "").strip() for p in fora_todos),
            "brs_fora_quadro": ";".join(p.get("br", "").strip() for p in fora_todos),
            "quadro_lon_min": lon_min_s,
            "quadro_lat_min": lat_min_s,
            "quadro_lon_max": lon_max_s,
            "quadro_lat_max": lat_max_s,
        }
    )

    pontos_fora_detalhe: list[dict[str, Any]] = []
    for p in fora_todos:
        lon_f = float(p["lon"])
        lat_f = float(p["lat"])
        pontos_fora_detalhe.append(
            {
                "id": p["id"].strip(),
                "fonte": p["fonte"].strip(),
                "id_pnct": p.get("id_pnct", "").strip(),
                "uf": p.get("uf", "").strip(),
                "br": p.get("br", "").strip(),
                "lon": lon_f,
                "lat": lat_f,
                "motivo_fora": _motivo_fora(lon_f, lat_f, caixa),
            }
        )

    return linhas_csv, pontos_fora_detalhe


def conferir_gate_a_desempenho(
    linhas_desempenho: Sequence[Mapping[str, str]],
    n_pool_total: int,
    pool_por_fonte: Mapping[str, int],
    ano_base: str = ANO_BASE,
) -> dict[str, Any]:
    """Gate (a): reconcilia o pool selecionado contra `kriging_benchmark_justo_desempenho.csv`."""
    linhas_ano = [r for r in linhas_desempenho if r.get("ano_base", "").strip() == ano_base]
    if not linhas_ano:
        _falha_gate(
            "GATE_A_DESEMPENHO",
            f"ano_base={ano_base}",
            "ao menos 1 linha",
            "0 linhas encontradas",
        )

    esperado_fontes = {k: int(v) for k, v in pool_por_fonte.items()}
    esquemas_conferidos: list[str] = []

    for r in linhas_ano:
        esq = r.get("esquema", "").strip() or "<sem_esquema>"
        try:
            n_sel_csv = int(r["n_pool_selecionado"])
            n_pool_csv = int(r["n_pool"])
            fontes_csv = parsear_pool_por_fonte(r["pool_por_fonte"])
        except (KeyError, ValueError) as exc:
            _falha_gate(
                "GATE_A_DESEMPENHO",
                f"leitura de esquema={esq}",
                "colunas n_pool_selecionado, n_pool e pool_por_fonte válidas",
                str(exc),
            )

        if n_sel_csv != n_pool_total:
            _falha_gate(
                "GATE_A_DESEMPENHO",
                f"{ano_base}/{esq}/n_pool_selecionado",
                n_pool_total,
                n_sel_csv,
            )
        if n_pool_csv != n_pool_total:
            _falha_gate(
                "GATE_A_DESEMPENHO",
                f"{ano_base}/{esq}/n_pool",
                n_pool_total,
                n_pool_csv,
            )
        if fontes_csv != esperado_fontes:
            _falha_gate(
                "GATE_A_DESEMPENHO",
                f"{ano_base}/{esq}/pool_por_fonte",
                esperado_fontes,
                fontes_csv,
            )
        esquemas_conferidos.append(esq)

    return {
        "aprovado": True,
        "esquemas_conferidos": esquemas_conferidos,
        "n_pool": n_pool_total,
        "pool_por_fonte": esperado_fontes,
    }


def conferir_gate_b_leitura(
    linhas_leitura: Sequence[Mapping[str, str]],
    n_dentro_total: int,
    dentro_por_fonte: Mapping[str, int],
) -> dict[str, Any]:
    """Gate (b): reconcilia o treino dentro do quadro contra `leitura_area_estudo_2024.csv`."""
    totais = [r for r in linhas_leitura if r.get("nivel", "").strip() == "total"]
    if len(totais) != 1:
        _falha_gate(
            "GATE_B_LEITURA",
            "nivel=total",
            "exatamente 1 linha",
            f"{len(totais)} linhas",
        )

    try:
        n_total_csv = int(totais[0]["n_treino"])
    except (KeyError, ValueError) as exc:
        _falha_gate("GATE_B_LEITURA", "nivel=total/n_treino", n_dentro_total, str(exc))

    if n_total_csv != n_dentro_total:
        _falha_gate("GATE_B_LEITURA", "nivel=total/n_treino", n_dentro_total, n_total_csv)

    fontes_csv: dict[str, int] = {}
    for r in linhas_leitura:
        if r.get("nivel", "").strip() != "fonte":
            continue
        fonte = r.get("fonte", "").strip()
        if not fonte or fonte in fontes_csv:
            _falha_gate(
                "GATE_B_LEITURA",
                "nivel=fonte",
                "chaves de fonte únicas e não vazias",
                f"fonte={fonte!r}",
            )
        try:
            fontes_csv[fonte] = int(r["n_treino"])
        except (KeyError, ValueError) as exc:
            _falha_gate("GATE_B_LEITURA", f"nivel=fonte/{fonte}", dentro_por_fonte.get(fonte), str(exc))

    esperado_fontes = {k: int(v) for k, v in dentro_por_fonte.items()}
    if fontes_csv != esperado_fontes:
        _falha_gate("GATE_B_LEITURA", "nivel=fonte", esperado_fontes, fontes_csv)

    return {
        "aprovado": True,
        "n_dentro_quadro": n_dentro_total,
        "dentro_por_fonte": esperado_fontes,
    }


def _conferir_entradas(caminhos: Mapping[str, pathlib.Path]) -> dict[str, dict[str, str]]:
    """Confere existência e SHA-256 (contra `.prov.json` vizinho, se existir) das entradas."""
    entradas: dict[str, dict[str, str]] = {}
    for chave, caminho in caminhos.items():
        if not caminho.exists():
            _falha_gate("ENTRADA_AUSENTE", chave, str(caminho), "arquivo inexistente")
        try:
            sha = conferir_sha256_prov(caminho)
        except ValueError as exc:
            _falha_gate("ENTRADA_SHA256", chave, "sha256 igual ao .prov.json", str(exc))

        commit_entrada = ""
        prov_vizinho = caminho.with_suffix(".prov.json")
        if prov_vizinho.exists():
            try:
                prov_data = json.loads(prov_vizinho.read_text(encoding="utf-8"))
                commit_entrada = str(prov_data.get("commit", ""))
            except Exception as exc:
                _falha_gate("ENTRADA_PROV", chave, "JSON válido", str(exc))

        entradas[chave] = {
            "caminho": caminho_relativo_ao_repo(caminho),
            "sha256": sha,
            "commit": commit_entrada,
        }
    return entradas


def _conferir_caixa_com_prov(caminho_postos: pathlib.Path, caixa: Caixa) -> bool:
    """Confere `caixa` contra `constantes.caixa_final` de `mapa_area_estudo_2024_postos.prov.json`, se presente."""
    prov_path = caminho_postos.with_suffix(".prov.json")
    if not prov_path.exists():
        return False
    prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
    caixa_prov = prov_data.get("constantes", {}).get("caixa_final")
    if not isinstance(caixa_prov, Mapping):
        return False
    for campo in ("lon_min", "lat_min", "lon_max", "lat_max"):
        esperado = float(caixa_prov[campo])
        obtido = float(getattr(caixa, campo))
        if abs(esperado - obtido) > 1e-6:
            _falha_gate(
                "CAIXA_PROV",
                f"mapa_area_estudo_2024_postos.prov.json/{campo}",
                esperado,
                obtido,
            )
    return True


def executar(
    caminho_pontos: pathlib.Path = CSV_PONTOS,
    caminho_postos: pathlib.Path = CSV_POSTOS,
    caminho_desempenho: pathlib.Path = CSV_DESEMPENHO,
    caminho_leitura: pathlib.Path = CSV_LEITURA,
    saida_csv: pathlib.Path = SAIDA_CSV,
    saida_prov: pathlib.Path = SAIDA_PROV,
) -> dict[str, Any]:
    """Executa a conciliação pool × quadro, aplica os gates (a)/(b) e grava CSV + prov."""
    entradas_prov = _conferir_entradas(
        {
            "pontos_contagem_2024": caminho_pontos,
            "mapa_area_estudo_2024_postos": caminho_postos,
            "kriging_benchmark_justo_desempenho": caminho_desempenho,
            "leitura_area_estudo_2024": caminho_leitura,
        }
    )

    postos = _ler_csv(caminho_postos)
    if not postos:
        _falha_gate("POSTOS_VAZIO", caminho_postos.name, "ao menos 1 posto-alvo", 0)
    caixa = caixa_com_margem(postos, margem=MARGEM_GRAUS)
    caixa_conferida_prov = _conferir_caixa_com_prov(caminho_postos, caixa)

    todos_pontos = _ler_csv(caminho_pontos)
    pontos_pool = [r for r in todos_pontos if r.get("selecionado_primaria", "").strip() == "1"]
    if not pontos_pool:
        _falha_gate("POOL_VAZIO", caminho_pontos.name, "ao menos 1 ponto selecionado", 0)

    try:
        linhas_csv, pontos_fora_detalhe = classificar_pool_no_quadro(pontos_pool, caixa)
    except ValueError as exc:
        _falha_gate("CLASSIFICACAO_POOL", caminho_pontos.name, "pontos válidos e consistentes", str(exc))

    por_fonte = {r["fonte"]: r for r in linhas_csv if r["fonte"] != "todas"}
    linha_todas = next(r for r in linhas_csv if r["fonte"] == "todas")

    pool_por_fonte = {f: int(por_fonte[f]["n_pool"]) for f in FONTES_ORDEM}
    dentro_por_fonte = {f: int(por_fonte[f]["n_dentro_quadro"]) for f in FONTES_ORDEM}
    n_pool_total = int(linha_todas["n_pool"])
    n_dentro_total = int(linha_todas["n_dentro_quadro"])

    gate_a = conferir_gate_a_desempenho(
        _ler_csv(caminho_desempenho),
        n_pool_total=n_pool_total,
        pool_por_fonte=pool_por_fonte,
        ano_base=ANO_BASE,
    )
    gate_b = conferir_gate_b_leitura(
        _ler_csv(caminho_leitura),
        n_dentro_total=n_dentro_total,
        dentro_por_fonte=dentro_por_fonte,
    )

    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = saida_csv.with_suffix(".tmp.csv")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUNAS_CSV), lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas_csv)
    tmp_csv.replace(saida_csv)

    sha_csv = calcular_sha256(saida_csv)
    commit = obter_git_commit(ROOT)
    prov = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_prov, sha_csv),
        "commit": commit,
        "entradas": entradas_prov,
        "constantes": {
            "linhagem": LINHAGEM,
            "ano_base": ANO_BASE,
            "filtro_pool": "selecionado_primaria == '1'",
            "margem_graus": MARGEM_GRAUS,
            "regra_inclusao": "lon_min <= lon <= lon_max and lat_min <= lat <= lat_max (pnct_cl_dnit_mapa.treino_no_quadro)",
            "fontes_ordem": list(FONTES_ORDEM),
            "n_postos_quadro": len(postos),
            "caixa_final": {
                "lon_min": round(caixa.lon_min, 6),
                "lat_min": round(caixa.lat_min, 6),
                "lon_max": round(caixa.lon_max, 6),
                "lat_max": round(caixa.lat_max, 6),
            },
            "caixa_conferida_contra_prov_postos": caixa_conferida_prov,
        },
        "pontos_fora_quadro": pontos_fora_detalhe,
        "gates": {
            "gate_a_desempenho": gate_a,
            "gate_b_leitura": gate_b,
        },
        "versoes": {},
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas_csv),
    }

    saida_prov.parent.mkdir(parents=True, exist_ok=True)
    tmp_prov = saida_prov.with_suffix(".tmp.json")
    tmp_prov.write_text(
        json.dumps(prov, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_prov.replace(saida_prov)

    return {
        "csv": saida_csv,
        "prov": saida_prov,
        "sha256": sha_csv,
        "linhas": len(linhas_csv),
        "n_pool": n_pool_total,
        "n_dentro_quadro": n_dentro_total,
        "n_fora_quadro": int(linha_todas["n_fora_quadro"]),
    }


def main() -> int:
    res = executar()
    print(
        f"[OK] Gerado {caminho_relativo_ao_repo(res['csv'])} "
        f"({res['linhas']} linhas; pool={res['n_pool']}, "
        f"dentro={res['n_dentro_quadro']}, fora={res['n_fora_quadro']}; "
        f"sha256={res['sha256'][:12]}...)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
