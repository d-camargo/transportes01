#!/usr/bin/env python3
"""Resumo dos parâmetros variográficos entre dobras no benchmark justo do PNCT (R1-08).

Lê bases/pnct-vmda/resultados/kriging_benchmark_justo_variogramas.csv,
confere o SHA-256 contra seu .prov.json vizinho, aplica as guardas duras
(Decisão 4) e sumariza mediana, mínimo e máximo dos parâmetros variográficos
ajustados dobra a dobra para ano_base=2024 e recorte=principal_ge240.

Gera:
- bases/pnct-vmda/resultados/parametros_variograficos_resumo.csv (+ .prov.json)

Roda exclusivamente com a biblioteca padrão (stdlib-only).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import pathlib
import statistics
import subprocess
import sys
from typing import Any, Sequence

from bin.pnct_caminhos import (
    n_br_funil,
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTADOS = ROOT / "bases" / "pnct-vmda" / "resultados"

# Constantes de escopo e ordenação (Decisões 1 e 2)
ANO_BASE: str = "2024"
RECORTE: str = "principal_ge240"
ESQUEMAS: dict[str, int] = {"loocv": 60, "bloco_corredor": 10}
MODELOS: tuple[str, ...] = ("rede_exp", "euclid_exp", "euclid_c2")


def obter_esquemas(linhagem_val: str | None = None) -> dict[str, int]:
    """Retorna a contagem esperada de dobras por esquema para a linhagem ativa."""
    return {
        "loocv": n_postos_funil("2024", "ramo_principal_ge240", linhagem_val),
        "bloco_corredor": n_br_funil("2024", "ramo_principal_ge240", linhagem_val),
    }

COLUNAS: list[str] = [
    "ano_base",
    "esquema",
    "recorte",
    "modelo",
    "familia",
    "n_dobras",
    "pepita_mediana",
    "pepita_min",
    "pepita_max",
    "patamar_mediana",
    "patamar_min",
    "patamar_max",
    "alcance_mediana_km",
    "alcance_min_km",
    "alcance_max_km",
    "sse_mediana",
]


# ---------------------------------------------------------------------------
# Utilitários de hash, git e gravação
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


def gravar_prov(
    caminho_prov: pathlib.Path,
    sha256_csv: str,
    n_linhas: int,
    entradas: dict[str, dict[str, str]],
    constantes: dict[str, Any],
    commit: str,
    script: str = "bin/parametros_variograficos_resumo.py",
) -> None:
    """Grava o arquivo .prov.json vizinho ao CSV gerado."""
    prov_data = {
        "script": script,
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "csv_sha256": sha256_csv,
        "sha256": sha256_csv,
        "linhas": n_linhas,
    }
    with open(caminho_prov, "w", encoding="utf-8") as f:
        json.dump(prov_data, f, indent=2, ensure_ascii=False)
        f.write("\n")


# ---------------------------------------------------------------------------
# Funções puras (Decisões 1 a 4)
# ---------------------------------------------------------------------------

def filtrar(
    linhas: Sequence[dict[str, Any]],
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
    esquemas: Sequence[str] | set[str] | dict[str, int] = ESQUEMAS,
) -> list[dict[str, Any]]:
    """Filtra linhas de variogramas pelo ano_base, recorte e esquemas."""
    esq_set = set(esquemas.keys()) if isinstance(esquemas, dict) else set(esquemas)
    return [
        linha
        for linha in linhas
        if str(linha.get("ano_base")) == str(ano_base)
        and str(linha.get("recorte")) == str(recorte)
        and linha.get("esquema") in esq_set
    ]


def validar(
    linhas: Sequence[dict[str, Any]],
    esquemas: dict[str, int] = ESQUEMAS,
    modelos: Sequence[str] = MODELOS,
) -> None:
    """Valida as guardas duras da Decisão 4. Levanta ValueError com mensagem clara se violada."""
    if not isinstance(esquemas, dict):
        raise ValueError(
            "validar exige esquemas como dict {esquema: n_dobras esperado}; "
            "sequência sem contagem esperada tornaria a guarda de dobras tautológica"
        )
    esquemas_dict = {k: int(v) for k, v in esquemas.items()}

    modelos_set = set(modelos)

    for row in linhas:
        dobra = row.get("dobra")
        mod = row.get("modelo")
        esq = row.get("esquema")
        fam = row.get("familia")

        # 1. Motivo vazio (zero falha de ajuste)
        motivo = str(row.get("motivo") or "").strip()
        if motivo:
            raise ValueError(
                f"Linha com motivo preenchido ('{motivo}') na dobra '{dobra}', "
                f"modelo '{mod}': falha de ajuste não é permitida"
            )

        # 2. Família conhecida
        if fam not in ("exponencial", "esferico"):
            raise ValueError(
                f"Família '{fam}' inválida na dobra '{dobra}', modelo '{mod}'; "
                f"esperado 'exponencial' ou 'esferico'"
            )

        # 3. Modelo conhecido
        if mod not in modelos_set:
            raise ValueError(
                f"Modelo '{mod}' na dobra '{dobra}' não reconhecido; esperado um de {modelos}"
            )

        # 4. Esquema conhecido
        if esq not in esquemas_dict:
            raise ValueError(
                f"Esquema '{esq}' na dobra '{dobra}' não reconhecido; esperado um de {list(esquemas_dict.keys())}"
            )

        # 5. rede_exp e euclid_exp com família estritamente exponencial
        if mod in ("rede_exp", "euclid_exp") and fam != "exponencial":
            raise ValueError(
                f"Modelo '{mod}' na dobra '{dobra}' possui família '{fam}'; esperado apenas 'exponencial'"
            )

        # 6. pd_ok nunca é 0 em rede_exp e euclid_exp (vazio = não aplicável)
        if mod in ("rede_exp", "euclid_exp"):
            pd_raw = row.get("pd_ok")
            pd_str = str(pd_raw).strip() if pd_raw is not None else ""
            if pd_str:
                try:
                    pd_val = Decimal(pd_str)
                except Exception:
                    raise ValueError(
                        f"pd_ok não numérico ('{pd_str}') para modelo '{mod}' na dobra '{dobra}'"
                    )
                if pd_val == 0:
                    raise ValueError(
                        f"pd_ok={pd_str} para modelo '{mod}' na dobra '{dobra}' (esperado pd_ok!=0)"
                    )

        # 7. Valores numéricos de pepita, patamar, alcance, sse
        for campo in ("pepita", "patamar", "alcance", "sse"):
            if campo not in row or row[campo] is None or str(row[campo]).strip() == "":
                raise ValueError(
                    f"Campo '{campo}' ausente ou vazio na dobra '{dobra}', modelo '{mod}'"
                )
            try:
                Decimal(str(row[campo]))
            except Exception as e:
                raise ValueError(
                    f"Campo '{campo}' com valor não numérico ('{row[campo]}') na dobra '{dobra}': {e}"
                )

        pepita = Decimal(str(row["pepita"]))
        patamar = Decimal(str(row["patamar"]))
        alcance = Decimal(str(row["alcance"]))

        if pepita < 0:
            raise ValueError(f"pepita < 0 ({pepita}) na dobra '{dobra}', modelo '{mod}'")
        if patamar < pepita:
            raise ValueError(
                f"patamar < pepita ({patamar} < {pepita}) na dobra '{dobra}', modelo '{mod}'"
            )
        if alcance <= 0:
            raise ValueError(f"alcance <= 0 ({alcance}) na dobra '{dobra}', modelo '{mod}'")

    # 8. Dobras distintas e contagem esperada por (esquema, modelo)
    for esq, n_esperado in esquemas_dict.items():
        for mod in modelos:
            sub = [r for r in linhas if r.get("esquema") == esq and r.get("modelo") == mod]
            dobras = [r.get("dobra") for r in sub]
            dobras_set = set(dobras)
            if len(dobras) != len(dobras_set):
                dups = [d for d in dobras_set if dobras.count(d) > 1]
                raise ValueError(f"Dobra duplicada no esquema '{esq}', modelo '{mod}': {dups}")
            if len(dobras_set) != n_esperado:
                raise ValueError(
                    f"Número de dobras distintas no esquema '{esq}', modelo '{mod}' ({len(dobras_set)}) "
                    f"diverge do esperado ({n_esperado})"
                )
            n_fam = sum(
                len([r for r in sub if r.get("familia") == f])
                for f in ("exponencial", "esferico")
            )
            if n_fam != n_esperado:
                raise ValueError(
                    f"Soma de dobras por família ({n_fam}) diverge do esperado ({n_esperado}) "
                    f"no esquema '{esq}', modelo '{mod}'"
                )


def resumir_grupo(linhas: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Calcula estatísticas agregadas (mediana, min, max) de um grupo homogêneo de dobras."""
    if not linhas:
        raise ValueError("resumir_grupo recebeu lista vazia")

    pepitas = [Decimal(str(r["pepita"])) for r in linhas]
    patamares = [Decimal(str(r["patamar"])) for r in linhas]
    alcances_m = [Decimal(str(r["alcance"])) for r in linhas]
    sses = [Decimal(str(r["sse"])) for r in linhas]

    med_pep = statistics.median(pepitas).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    min_pep = min(pepitas).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    max_pep = max(pepitas).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

    med_pat = statistics.median(patamares).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    min_pat = min(patamares).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    max_pat = max(patamares).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

    mediana_alc_m = statistics.median(alcances_m)
    med_alc_km = (mediana_alc_m / Decimal("1000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    min_alc_km = (min(alcances_m) / Decimal("1000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    max_alc_km = (max(alcances_m) / Decimal("1000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    med_sse = statistics.median(sses).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)

    return {
        "n_dobras": len(linhas),
        "pepita_mediana": str(med_pep),
        "pepita_min": str(min_pep),
        "pepita_max": str(max_pep),
        "patamar_mediana": str(med_pat),
        "patamar_min": str(min_pat),
        "patamar_max": str(max_pat),
        "alcance_mediana_km": str(med_alc_km),
        "alcance_min_km": str(min_alc_km),
        "alcance_max_km": str(max_alc_km),
        "sse_mediana": str(med_sse),
    }


def resumir(
    linhas: Sequence[dict[str, Any]],
    esquemas: Sequence[str] | dict[str, int] = ESQUEMAS,
    modelos: Sequence[str] = MODELOS,
) -> list[dict[str, Any]]:
    """Gera lista de dicts com o resumo de parâmetros variográficos na ordem da Decisão 2."""
    esq_lista = list(esquemas.keys()) if isinstance(esquemas, dict) else list(esquemas)
    familias_ordem = ("exponencial", "esferico")

    resultados: list[dict[str, Any]] = []

    for esq in esq_lista:
        for mod in modelos:
            for fam in familias_ordem:
                sub = [
                    r
                    for r in linhas
                    if r.get("esquema") == esq
                    and r.get("modelo") == mod
                    and r.get("familia") == fam
                ]
                if not sub:
                    continue

                estatisticas = resumir_grupo(sub)
                ano_base = sub[0].get("ano_base", ANO_BASE)
                recorte = sub[0].get("recorte", RECORTE)

                linha_resumo = {
                    "ano_base": str(ano_base),
                    "esquema": esq,
                    "recorte": str(recorte),
                    "modelo": mod,
                    "familia": fam,
                    **estatisticas,
                }
                resultados.append(linha_resumo)

    return resultados


# ---------------------------------------------------------------------------
# Execução principal
# ---------------------------------------------------------------------------

def executar(resultados_dir: pathlib.Path | None = None) -> int:
    commit = obter_git_commit(ROOT)
    res_dir = resultados_dir if resultados_dir is not None else pnct_resultados_dir()

    csv_entrada = res_dir / "kriging_benchmark_justo_variogramas.csv"
    prov_entrada = res_dir / "kriging_benchmark_justo_variogramas.prov.json"
    csv_saida = res_dir / "parametros_variograficos_resumo.csv"
    prov_saida = res_dir / "parametros_variograficos_resumo.prov.json"

    # 1. Conferência estrita do SHA-256 da entrada contra seu .prov.json
    if not csv_entrada.exists():
        print(f"ERRO: CSV de entrada não encontrado: {csv_entrada}", file=sys.stderr)
        return 1
    if not prov_entrada.exists():
        print(f"ERRO: Arquivo .prov.json não encontrado: {prov_entrada}", file=sys.stderr)
        return 1

    with open(prov_entrada, "r", encoding="utf-8") as f:
        prov_in = json.load(f)

    esperado_sha = prov_in.get("csv_sha256") or prov_in.get("sha256")
    calculado_sha = calcular_sha256(csv_entrada)

    if calculado_sha != esperado_sha:
        print(
            f"ERRO DURO: SHA-256 divergente em {csv_entrada.name}!\n"
            f"  Esperado (.prov.json): {esperado_sha}\n"
            f"  Calculado no arquivo:  {calculado_sha}",
            file=sys.stderr,
        )
        return 1

    # 2. Leitura, filtragem e validação
    with open(csv_entrada, "r", encoding="utf-8") as f:
        todas_linhas = list(csv.DictReader(f))

    esquemas_ativos = obter_esquemas()

    linhas_filtradas = filtrar(
        todas_linhas,
        ano_base=ANO_BASE,
        recorte=RECORTE,
        esquemas=esquemas_ativos,
    )

    try:
        validar(linhas_filtradas, esquemas=esquemas_ativos, modelos=MODELOS)
    except ValueError as e:
        print(f"ERRO DURO: Falha na validação das guardas: {e}", file=sys.stderr)
        return 1

    # 3. Resumo por grupo
    linhas_resumo = resumir(linhas_filtradas, esquemas=esquemas_ativos, modelos=MODELOS)

    # Piso estrutural: todo (esquema, modelo) tem ao menos uma família. O total exato depende de
    # quantas dobras caíram no fallback esférico (8 em geometria_real; 7 em cl_dnit), então não é fixo.
    minimo_linhas = len(esquemas_ativos) * len(MODELOS)
    if len(linhas_resumo) < minimo_linhas:
        print(
            f"ERRO DURO: Esperado ao menos {minimo_linhas} linhas no resumo, obtido {len(linhas_resumo)}",
            file=sys.stderr,
        )
        return 1

    # 4. Gravação do CSV e proveniência
    sha_saida = gravar_csv(csv_saida, COLUNAS, linhas_resumo)

    entradas_prov = {
        "kriging_benchmark_justo_variogramas": {
            "caminho": str(csv_entrada.resolve()),
            "sha256": calculado_sha,
            "commit": prov_in.get("commit", ""),
        }
    }
    constantes_prov = {
        "ano_base": ANO_BASE,
        "recorte": RECORTE,
        "esquemas": esquemas_ativos,
        "modelos": list(MODELOS),
    }

    gravar_prov(
        prov_saida,
        sha256_csv=sha_saida,
        n_linhas=len(linhas_resumo),
        entradas=entradas_prov,
        constantes=constantes_prov,
        commit=commit,
    )

    # 5. Relatório no stdout
    print("=" * 80)
    print("Resumo dos Parâmetros Variográficos entre Dobras (R1-08)")
    print("=" * 80)
    print(f"CSV gravado:  {csv_saida.relative_to(ROOT)} ({len(linhas_resumo)} linhas, sha256={sha_saida[:16]}...)")
    print(f"Prov gravado: {prov_saida.relative_to(ROOT)}")
    print()
    print("Linhas geradas:")
    for r in linhas_resumo:
        print(
            f"  - {r['esquema']:14} | {r['modelo']:10} | {r['familia']:11} | "
            f"dobras: {r['n_dobras']:2} | alc_km: {r['alcance_mediana_km']:>7} "
            f"({r['alcance_min_km']:>7} - {r['alcance_max_km']:>7}) | "
            f"pep: {r['pepita_mediana']:>6} ({r['pepita_min']:>6} - {r['pepita_max']:>6}) | "
            f"pat: {r['patamar_mediana']:>6} ({r['patamar_min']:>6} - {r['patamar_max']:>6}) | "
            f"sse: {r['sse_mediana']}"
        )
    print("=" * 80)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados-dir", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    return executar(resultados_dir=args.resultados_dir)


if __name__ == "__main__":
    sys.exit(main())
