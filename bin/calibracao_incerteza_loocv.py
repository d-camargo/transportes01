#!/usr/bin/env python3
"""Calibração de incerteza do LOOCV consolidado de 2024 (R4-01, parecer 05).

Consolida, sem reexecutar o benchmark, as métricas de incerteza dos modelos
rede_exp e euclid_c2 sobre os 60 postos contínuos casados do LOOCV de 2024
(recorte principal_ge240, escala log_vmda):
- média dos escores padronizados z (media_z);
- variância amostral de z com ddof=1 (var_z);
- cobertura empírica dos intervalos nominais a 90% e 95% (|z| <= 1.645 e <= 1.960).

Reconcilia os resultados com kriging_benchmark_justo_metricas.csv (gate duro)
e confere sha256 contra os .prov.json das entradas.

Gera:
- bases/pnct-vmda/resultados/calibracao_incerteza_loocv_2024.csv (+ .prov.json)

Roda exclusivamente com a biblioteca padrão (stdlib-only).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
import pathlib
import statistics
import subprocess
import sys
from typing import Any, Sequence

from bin.pnct_caminhos import (
    resultados_dir as pnct_resultados_dir,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTADOS = ROOT / "bases" / "pnct-vmda" / "resultados"
FONTE_BENCHMARK = ROOT / "bin" / "kriging_benchmark_justo.py"
CSV_BENCHMARK = RESULTADOS / "kriging_benchmark_justo.csv"
CSV_METRICAS = RESULTADOS / "kriging_benchmark_justo_metricas.csv"
CSV_SAIDA = RESULTADOS / "calibracao_incerteza_loocv_2024.csv"

ANO_BASE: str = "2024"
ESQUEMA: str = "loocv"
RECORTE: str = "principal_ge240"
TIPO: str = "continua"
MODELOS: tuple[str, ...] = ("rede_exp", "euclid_c2")
ESCALA: str = "log_vmda"

LIMIAR_90: float = 1.645
LIMIAR_95: float = 1.960
ALPHA_90: float = 0.10
ALPHA_95: float = 0.05
TOL_AMBIGUIDADE: float = 5e-5

COLUNAS: tuple[str, ...] = (
    "ano_base",
    "esquema",
    "recorte",
    "tipo",
    "modelo",
    "n",
    "media_z",
    "var_z",
    "n_dentro_90",
    "cobertura_90",
    "n_dentro_95",
    "cobertura_95",
    "limiar_90",
    "limiar_95",
    "escala",
)


# ---------------------------------------------------------------------------
# Utilitários de hash, git, conversão e gravação
# ---------------------------------------------------------------------------

def calcular_sha256(caminho: pathlib.Path | str) -> str:
    """Calcula o hash SHA-256 de um arquivo."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def obter_git_commit(cwd: pathlib.Path = ROOT) -> str:
    """Obtém o hash SHA-1 do commit HEAD atual."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=cwd,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return ""


def formatar_decimal(valor: float | int | Decimal | str, casas: int) -> str:
    """Arredonda com ROUND_HALF_UP para o número fixado de casas decimais."""
    if isinstance(valor, Decimal):
        d = valor
    elif isinstance(valor, float):
        d = Decimal(repr(valor))
    else:
        d = Decimal(str(valor))
    padrao = "0." + "0" * casas if casas > 0 else "0"
    return str(d.quantize(Decimal(padrao), rounding=ROUND_HALF_UP))


def prov_vizinho(caminho_csv: pathlib.Path) -> pathlib.Path:
    """Caminho do .prov.json vizinho a um CSV."""
    return caminho_csv.with_suffix(".prov.json")


def gravar_csv(
    caminho: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[dict[str, Any]],
) -> str:
    """Grava linhas em formato CSV e retorna o hash SHA-256 do arquivo gerado."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(colunas), lineterminator="\n")
        writer.writeheader()
        for r in linhas:
            writer.writerow({k: r.get(k, "") for k in colunas})
    return calcular_sha256(caminho)


# ---------------------------------------------------------------------------
# Funções puras (Decisões 2 a 6)
# ---------------------------------------------------------------------------

def selecionar(linhas: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filtra linhas do benchmark e aplica guardas duras de integridade (Decisão 2).

    Filtro:
    - ano_base == ANO_BASE ("2024")
    - esquema == ESQUEMA ("loocv")
    - recorte == RECORTE ("principal_ge240")
    - tipo == TIPO ("continua")

    Guardas duras:
    - pelo menos 1 linha selecionada;
    - id_posto único entre as linhas selecionadas;
    - para cada modelo em MODELOS:
        - motivo_<modelo> vazio;
        - z_<modelo> presente, não vazio e numérico finito;
    - mesmo conjunto de postos nos dois modelos.
    """
    selecionadas = [
        r for r in linhas
        if str(r.get("ano_base", "")).strip() == ANO_BASE
        and str(r.get("esquema", "")).strip() == ESQUEMA
        and str(r.get("recorte", "")).strip() == RECORTE
        and str(r.get("tipo", "")).strip() == TIPO
    ]
    if not selecionadas:
        raise ValueError(
            f"nenhuma linha encontrada para o filtro ano_base={ANO_BASE}, "
            f"esquema={ESQUEMA}, recorte={RECORTE}, tipo={TIPO}"
        )

    postos_vistos: set[str] = set()
    for r in selecionadas:
        posto = str(r.get("id_posto", "")).strip()
        if not posto:
            raise ValueError("linha selecionada com id_posto vazio")
        if posto in postos_vistos:
            raise ValueError(f"id_posto duplicado no recorte: {posto}")
        postos_vistos.add(posto)

    postos_por_modelo: dict[str, set[str]] = {}
    for mod in MODELOS:
        postos_mod: set[str] = set()
        col_motivo = f"motivo_{mod}"
        col_z = f"z_{mod}"
        for r in selecionadas:
            posto = str(r.get("id_posto", "")).strip()
            motivo = str(r.get(col_motivo, "")).strip()
            if motivo:
                raise ValueError(
                    f"linha {posto} com {col_motivo} preenchido: '{motivo}'"
                )
            z_raw = r.get(col_z)
            if z_raw is None or str(z_raw).strip() == "":
                raise ValueError(f"linha {posto} com {col_z} vazio ou ausente")
            try:
                z_val = float(z_raw)
            except (ValueError, TypeError):
                raise ValueError(f"linha {posto} com {col_z} não numérico: '{z_raw}'")
            if not math.isfinite(z_val):
                raise ValueError(f"linha {posto} com {col_z} não finito: {z_val}")
            postos_mod.add(posto)
        postos_por_modelo[mod] = postos_mod

    mods = list(MODELOS)
    primeiro_posto_set = postos_por_modelo[mods[0]]
    for mod in mods[1:]:
        if postos_por_modelo[mod] != primeiro_posto_set:
            raise ValueError(
                f"conjunto de postos divergente entre {mods[0]} e {mod}: "
                f"{sorted(primeiro_posto_set ^ postos_por_modelo[mod])}"
            )

    return selecionadas


def checar_ambiguidade_z(z: Sequence[float]) -> None:
    """Verifica se algum |z| cai na faixa de ambiguidade de limiar (Decisão 3).

    Gera ValueError se algum |z| estiver:
    - a menos de 5e-5 de um limiar (e com distância > 0);
    - ou estritamente entre o limiar arredondado e o quantil exato da normal.
    """
    norm = statistics.NormalDist()
    q90_exato = norm.inv_cdf(1.0 - ALPHA_90 / 2.0)
    q95_exato = norm.inv_cdf(1.0 - ALPHA_95 / 2.0)

    for zi in z:
        az = abs(zi)
        for lim, q_ex in ((LIMIAR_90, q90_exato), (LIMIAR_95, q95_exato)):
            if min(lim, q_ex) < az < max(lim, q_ex):
                raise ValueError("cobertura depende de arredondamento — rever o plano")
            if 0.0 < abs(az - lim) < TOL_AMBIGUIDADE:
                raise ValueError("cobertura depende de arredondamento — rever o plano")


def calibrar(
    z: Sequence[float],
    *,
    checar_ambiguidade: bool = True,
) -> dict[str, Any]:
    """Calcula estatísticas de calibração para resíduos padronizados z (Decisão 3).

    Métricas calculadas:
    - n (int);
    - media_z (float, ideal 0.0);
    - var_z (float, variância amostral ddof=1, ideal 1.0);
    - n_dentro_90 (int, contagem de |z| <= 1.645);
    - cobertura_90 (float, percentual 100 * n_dentro_90 / n);
    - n_dentro_95 (int, contagem de |z| <= 1.960);
    - cobertura_95 (float, percentual 100 * n_dentro_95 / n);
    - limiar_90 (float);
    - limiar_95 (float).
    """
    if len(z) < 2:
        raise ValueError("calibrar exige pelo menos 2 observações para variância amostral")

    if checar_ambiguidade:
        checar_ambiguidade_z(z)

    n = len(z)
    media = statistics.mean(z)
    var = statistics.variance(z)

    n_d90 = sum(1 for zi in z if abs(zi) <= LIMIAR_90)
    cob_90 = 100.0 * n_d90 / n

    n_d95 = sum(1 for zi in z if abs(zi) <= LIMIAR_95)
    cob_95 = 100.0 * n_d95 / n

    return {
        "n": n,
        "media_z": media,
        "var_z": var,
        "n_dentro_90": n_d90,
        "cobertura_90": cob_90,
        "n_dentro_95": n_d95,
        "cobertura_95": cob_95,
        "limiar_90": LIMIAR_90,
        "limiar_95": LIMIAR_95,
    }


def montar_linha(modelo: str, calib: dict[str, Any]) -> dict[str, Any]:
    """Monta uma linha da tabela de saída a partir das métricas calculadas (Decisão 5)."""
    return {
        "ano_base": ANO_BASE,
        "esquema": ESQUEMA,
        "recorte": RECORTE,
        "tipo": TIPO,
        "modelo": modelo,
        "n": int(calib["n"]),
        "media_z": formatar_decimal(calib["media_z"], 4),
        "var_z": formatar_decimal(calib["var_z"], 4),
        "n_dentro_90": int(calib["n_dentro_90"]),
        "cobertura_90": formatar_decimal(calib["cobertura_90"], 1),
        "n_dentro_95": int(calib["n_dentro_95"]),
        "cobertura_95": formatar_decimal(calib["cobertura_95"], 1),
        "limiar_90": formatar_decimal(calib["limiar_90"], 3),
        "limiar_95": formatar_decimal(calib["limiar_95"], 3),
        "escala": ESCALA,
    }


def reconciliar(
    resultado: Sequence[dict[str, Any]] | dict[str, dict[str, Any]],
    linhas_metricas: Sequence[dict[str, Any]],
) -> None:
    """Reconcilia as métricas calculadas contra as já publicadas (Decisão 4).

    Para cada modelo em MODELOS, localiza a linha no CSV de métricas com:
    - ano_base == ANO_BASE
    - recorte == RECORTE
    - esquema == ESQUEMA
    - tipo == TIPO
    - bloco_oficial == "todos"
    - comparador == ""
    - modelo == modelo

    Exige igualdade estrita de:
    - n
    - media_z (formatado a 4 casas)
    - var_z (formatado a 4 casas)
    - cobertura_95 (formatado a 1 casa)
    Divergência resulta em ValueError.
    """
    if isinstance(resultado, dict):
        mapa_res = dict(resultado)
    else:
        mapa_res = {str(r["modelo"]): r for r in resultado}

    for mod in MODELOS:
        if mod not in mapa_res:
            raise ValueError(f"modelo '{mod}' ausente no resultado a reconciliar")
        r = mapa_res[mod]

        encontradas = [
            m for m in linhas_metricas
            if str(m.get("ano_base", "")).strip() == ANO_BASE
            and str(m.get("recorte", "")).strip() == RECORTE
            and str(m.get("esquema", "")).strip() == ESQUEMA
            and str(m.get("tipo", "")).strip() == TIPO
            and str(m.get("bloco_oficial", "")).strip() == "todos"
            and str(m.get("comparador", "")).strip() == ""
            and str(m.get("modelo", "")).strip() == mod
        ]
        if not encontradas:
            raise ValueError(
                f"linha de métricas publicada não encontrada para modelo '{mod}' "
                f"(ano_base={ANO_BASE}, recorte={RECORTE}, esquema={ESQUEMA}, "
                f"tipo={TIPO}, bloco_oficial=todos, comparador='')"
            )
        if len(encontradas) > 1:
            raise ValueError(
                f"múltiplas linhas ({len(encontradas)}) de métricas para modelo '{mod}'"
            )
        m = encontradas[0]

        # 1. n
        n_calc = int(r["n"])
        n_pub = int(m["n"])
        if n_calc != n_pub:
            raise ValueError(
                f"reconciliação falhou para {mod}: n calculado ({n_calc}) != publicado ({n_pub})"
            )

        # 2. media_z (4 casas)
        media_calc = formatar_decimal(r["media_z"], 4)
        media_pub = formatar_decimal(m["media_z"], 4)
        if media_calc != media_pub:
            raise ValueError(
                f"reconciliação falhou para {mod}: media_z calculada ({media_calc}) != publicada ({media_pub})"
            )

        # 3. var_z (4 casas)
        var_calc = formatar_decimal(r["var_z"], 4)
        var_pub = formatar_decimal(m["var_z"], 4)
        if var_calc != var_pub:
            raise ValueError(
                f"reconciliação falhou para {mod}: var_z calculada ({var_calc}) != publicada ({var_pub})"
            )

        # 4. cobertura_95 (1 casa)
        cob_calc = formatar_decimal(r["cobertura_95"], 1)
        cob_pub = formatar_decimal(m["cobertura_95"], 1)
        if cob_calc != cob_pub:
            raise ValueError(
                f"reconciliação falhou para {mod}: cobertura_95 calculada ({cob_calc}) != publicada ({cob_pub})"
            )


# ---------------------------------------------------------------------------
# I/O e execução principal
# ---------------------------------------------------------------------------

def _ler_json(caminho: pathlib.Path) -> dict[str, Any]:
    with open(caminho, "r", encoding="utf-8") as f:
        return json.load(f)


def _ler_csv(caminho: pathlib.Path) -> list[dict[str, str]]:
    with open(caminho, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def executar(
    resultados_dir: pathlib.Path | None = None,
    csv_benchmark: pathlib.Path | None = None,
    csv_metricas: pathlib.Path | None = None,
    csv_saida: pathlib.Path | None = None,
) -> int:
    res_dir = resultados_dir if resultados_dir is not None else pnct_resultados_dir()
    caminho_benchmark = csv_benchmark if csv_benchmark is not None else res_dir / "kriging_benchmark_justo.csv"
    caminho_metricas = csv_metricas if csv_metricas is not None else res_dir / "kriging_benchmark_justo_metricas.csv"
    caminho_saida = csv_saida if csv_saida is not None else res_dir / "calibracao_incerteza_loocv_2024.csv"
    prov_saida = prov_vizinho(caminho_saida)
    commit = obter_git_commit(ROOT)

    arquivos_entrada = (
        FONTE_BENCHMARK,
        caminho_benchmark,
        caminho_metricas,
        prov_vizinho(caminho_benchmark),
        prov_vizinho(caminho_metricas),
    )
    for caminho in arquivos_entrada:
        if not caminho.exists():
            print(f"ERRO: arquivo de entrada não encontrado: {caminho}", file=sys.stderr)
            return 1

    prov_bench = _ler_json(prov_vizinho(caminho_benchmark))
    prov_metr = _ler_json(prov_vizinho(caminho_metricas))

    shas: dict[pathlib.Path, str] = {}
    for caminho_csv, prov in ((caminho_benchmark, prov_bench), (caminho_metricas, prov_metr)):
        esperado = prov.get("csv_sha256")
        calculado = calcular_sha256(caminho_csv)
        if calculado != esperado:
            print(
                f"ERRO DURO: SHA-256 divergente em {caminho_csv.name}!\n"
                f"  Esperado (.prov.json): {esperado}\n"
                f"  Calculado no arquivo:  {calculado}",
                file=sys.stderr,
            )
            return 1
        shas[caminho_csv] = calculado

    try:
        linhas_bench = _ler_csv(caminho_benchmark)
        linhas_metr = _ler_csv(caminho_metricas)

        selecionadas = selecionar(linhas_bench)

        linhas_saida: list[dict[str, Any]] = []
        for mod in MODELOS:
            zs = [float(r[f"z_{mod}"]) for r in selecionadas]
            calib = calibrar(zs)
            linhas_saida.append(montar_linha(mod, calib))

        reconciliar(linhas_saida, linhas_metr)
    except ValueError as e:
        print(f"ERRO DURO: {e}", file=sys.stderr)
        return 1

    sha_saida = gravar_csv(caminho_saida, COLUNAS, linhas_saida)

    entradas = {
        "kriging_benchmark_justo": {
            "caminho": str(caminho_benchmark.resolve()),
            "sha256": shas[caminho_benchmark],
            "commit": prov_bench.get("commit", ""),
        },
        "kriging_benchmark_justo_prov": {
            "caminho": str(prov_vizinho(caminho_benchmark).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_benchmark)),
        },
        "kriging_benchmark_justo_metricas": {
            "caminho": str(caminho_metricas.resolve()),
            "sha256": shas[caminho_metricas],
            "commit": prov_metr.get("commit", ""),
        },
        "kriging_benchmark_justo_metricas_prov": {
            "caminho": str(prov_vizinho(caminho_metricas).resolve()),
            "sha256": calcular_sha256(prov_vizinho(caminho_metricas)),
        },
        "kriging_benchmark_justo_fonte": {
            "caminho": str(FONTE_BENCHMARK.resolve()),
            "sha256": calcular_sha256(FONTE_BENCHMARK),
        },
    }
    constantes = {
        "ano_base": ANO_BASE,
        "esquema": ESQUEMA,
        "recorte": RECORTE,
        "tipo": TIPO,
        "modelos": list(MODELOS),
        "limiar_90": LIMIAR_90,
        "limiar_95": LIMIAR_95,
        "escala": ESCALA,
    }
    prov = {
        "script": "bin/calibracao_incerteza_loocv.py",
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "csv_sha256": sha_saida,
        "sha256": sha_saida,
        "linhas": len(linhas_saida),
    }
    with open(prov_saida, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"OK: {len(linhas_saida)} linhas em {caminho_saida.relative_to(ROOT)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados-dir", type=pathlib.Path, default=None)
    parser.add_argument("--benchmark", type=pathlib.Path, default=None)
    parser.add_argument("--metricas", type=pathlib.Path, default=None)
    parser.add_argument("--saida", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    return executar(
        resultados_dir=args.resultados_dir,
        csv_benchmark=args.benchmark,
        csv_metricas=args.metricas,
        csv_saida=args.saida,
    )


if __name__ == "__main__":
    sys.exit(main())
