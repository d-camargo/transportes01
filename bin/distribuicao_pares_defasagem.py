#!/usr/bin/env python3
"""Distribuição de pares de postos por classe de defasagem (R1-05, parecer 03).

Gera:
- bases/pnct-vmda/resultados/distribuicao_pares_defasagem.csv (+ .prov.json)
- bases/pnct-vmda/resultados/distribuicao_pares_defasagem_resumo.csv (+ .prov.json)

Roda exclusivamente com a biblioteca padrão (stdlib-only), lê CSVs já
versionados das rodadas anteriores (kriging_benchmark_justo e
network_kriging_benchmark_2025) conferindo seus SHA-256 contra os .prov.json,
e calcula a distribuição de pares em classes de 25 km para as distâncias
euclidianas e em rede de menor caminho (Dijkstra sobre componente c01).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import pathlib
import statistics
import subprocess
import sys
from typing import Any, Sequence

from bin.pnct_caminhos import (
    eh_cl_dnit,
    eh_malha_nacional,
    linhagem as pnct_linhagem,
    n_pares_funil,
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTADOS = ROOT / "bases" / "pnct-vmda" / "resultados"

# Constantes de calibração e escopo (Decisões 1 a 5)
LARGURA_KM: float = 25.0

ANOS: dict[str, dict[str, Any]] = {
    "2024": {
        "rodada": "kriging_benchmark_justo",
        "n_postos": 60,
        "n_pares": 1770,
        "csv_postos": RESULTADOS / "kriging_benchmark_justo.csv",
        "prov_postos": RESULTADOS / "kriging_benchmark_justo.prov.json",
        "filtro_postos": {
            "ano_base": "2024",
            "recorte": "principal_ge240",
            "esquema": "loocv",
        },
        "csv_distancias": RESULTADOS / "kriging_benchmark_justo_distancias.csv",
        "prov_distancias": RESULTADOS / "kriging_benchmark_justo_distancias.prov.json",
        "col_euclid": "d_euclid_m",
        "col_rede": "d_rede_m",
    },
    "2025": {
        "rodada": "network_kriging_benchmark_2025",
        "n_postos": 33,
        "n_pares": 528,
        "csv_postos": RESULTADOS / "network_kriging_benchmark_2025.csv",
        "prov_postos": RESULTADOS / "network_kriging_benchmark_2025.prov.json",
        "filtro_postos": {
            "recorte": "todos",
            "esquema": "loocv",
        },
        "csv_distancias": RESULTADOS / "network_kriging_preteste.csv",
        "prov_distancias": RESULTADOS / "network_kriging_preteste.prov.json",
        "col_euclid": "d_euclid_posto_m",
        "col_rede": "d_rede_m",
    },
}


def obter_config_anos(res_dir: pathlib.Path | None = None) -> dict[str, dict[str, Any]]:
    """Retorna a configuração de anos e caminhos conforme a linhagem ativa.

    Linhagens cl_dnit: o bloco 2025 também é nativo da linhagem (os 94 alvos de
    2025_nt do benchmark justo e a matriz de distâncias própria) — o benchmark
    de rede C2 2025 (33 postos) pertence à linhagem legado e não descreve a
    cl_dnit.
    """
    if res_dir is None:
        res_dir = pnct_resultados_dir()
    n_p24 = n_postos_funil("2024", "ramo_principal_ge240")
    n_pares24 = n_pares_funil("2024", "ramo_principal_ge240")
    if eh_cl_dnit(pnct_linhagem()):
        n_p25 = n_postos_funil("2025_nt", "ramo_principal_ge240")
        n_pares25 = n_pares_funil("2025_nt", "ramo_principal_ge240")
        cfg_2025 = {
            "rodada": "kriging_benchmark_justo",
            "n_postos": n_p25,
            "n_pares": n_pares25,
            "csv_postos": res_dir / "kriging_benchmark_justo.csv",
            "prov_postos": res_dir / "kriging_benchmark_justo.prov.json",
            "filtro_postos": {
                "ano_base": "2025_nt",
                "recorte": "principal_ge240",
                "esquema": "loocv",
            },
            "csv_distancias": res_dir / "kriging_benchmark_justo_distancias.csv",
            "prov_distancias": res_dir / "kriging_benchmark_justo_distancias.prov.json",
            "col_euclid": "d_euclid_m",
            "col_rede": "d_rede_m",
        }
    else:
        cfg_2025 = {
            "rodada": "network_kriging_benchmark_2025",
            "n_postos": 33,
            "n_pares": 528,
            "csv_postos": RESULTADOS / "network_kriging_benchmark_2025.csv",
            "prov_postos": RESULTADOS / "network_kriging_benchmark_2025.prov.json",
            "filtro_postos": {
                "recorte": "todos",
                "esquema": "loocv",
            },
            "csv_distancias": RESULTADOS / "network_kriging_preteste.csv",
            "prov_distancias": RESULTADOS / "network_kriging_preteste.prov.json",
            "col_euclid": "d_euclid_posto_m",
            "col_rede": "d_rede_m",
        }
    return {
        "2024": {
            "rodada": "kriging_benchmark_justo",
            "n_postos": n_p24,
            "n_pares": n_pares24,
            "csv_postos": res_dir / "kriging_benchmark_justo.csv",
            "prov_postos": res_dir / "kriging_benchmark_justo.prov.json",
            "filtro_postos": {
                "ano_base": "2024",
                "recorte": "principal_ge240",
                "esquema": "loocv",
            },
            "csv_distancias": res_dir / "kriging_benchmark_justo_distancias.csv",
            "prov_distancias": res_dir / "kriging_benchmark_justo_distancias.prov.json",
            "col_euclid": "d_euclid_m",
            "col_rede": "d_rede_m",
        },
        "2025": cfg_2025,
    }

COLUNAS_PRINCIPAL: list[str] = [
    "ano_base",
    "tipo_distancia",
    "classe_defasagem_km",
    "n_pares",
]

COLUNAS_RESUMO: list[str] = [
    "ano_base",
    "tipo_distancia",
    "n_postos",
    "n_pares",
    "d_min_km",
    "d_mediana_km",
    "d_max_km",
    "n_classes",
    "n_classes_vazias",
    "n_classes_ge30",
]


# ---------------------------------------------------------------------------
# Estruturas e funções puras (Decisões 1 a 4)
# ---------------------------------------------------------------------------

class GradeDistribuicao(list):
    """Lista de classes de distribuição com suporte adicional a acesso por rótulo."""

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, str):
            for r in self:
                if r.get("classe_defasagem_km") == item:
                    return r.get("n_pares")
            raise KeyError(item)
        return super().__getitem__(item)

    def __contains__(self, item: Any) -> bool:
        if isinstance(item, str):
            return any(r.get("classe_defasagem_km") == item for r in self)
        return super().__contains__(item)


def classe(d_km: float, largura: float, d_max_km: float) -> int:
    """Devolve o índice da classe (0-based) e põe o máximo na última classe.

    Os intervalos são semiabertos [largura*k, largura*(k+1)), exceto a última
    classe que fecha na distância máxima (portanto d_km == d_max_km cai nela).
    """
    d_km = float(d_km)
    largura = float(largura)
    d_max_km = float(d_max_km)
    if d_max_km <= 0:
        return 0

    k_max = int(d_max_km // largura)
    if d_max_km % largura == 0 and k_max > 0:
        k_max -= 1

    if d_km >= d_max_km:
        return k_max

    k = max(0, int(d_km // largura))
    return min(k, k_max)


def distribuir(
    distancias_km: Sequence[float],
    largura: float = LARGURA_KM,
) -> GradeDistribuicao:
    """Devolve a grade completa com zeros de 0 até a classe que contém d_max."""
    largura = float(largura)
    if not distancias_km:
        return GradeDistribuicao()

    d_max = float(max(distancias_km))
    k_max = int(d_max // largura)
    if d_max % largura == 0 and k_max > 0:
        k_max -= 1

    contagens = [0] * (k_max + 1)
    for d in distancias_km:
        idx = classe(float(d), largura, d_max)
        contagens[idx] += 1

    grade = GradeDistribuicao()
    for k in range(k_max + 1):
        li = int(round(k * largura))
        ls = int(round((k + 1) * largura))
        grade.append({
            "classe_defasagem_km": f"{li}-{ls}",
            "n_pares": contagens[k],
        })
    return grade


def resumir(
    distancias_km: Sequence[float],
    largura: float = LARGURA_KM,
    n_postos: int | None = None,
) -> dict[str, Any]:
    """Calcula estatísticas descritivas e contagens de classes da distribuição."""
    largura = float(largura)
    n_pares = len(distancias_km)
    if not distancias_km:
        return {
            "n_postos": n_postos or 0,
            "n_pares": 0,
            "d_min_km": 0.0,
            "d_mediana_km": 0.0,
            "d_max_km": 0.0,
            "n_classes": 0,
            "n_classes_vazias": 0,
            "n_classes_ge30": 0,
        }

    if n_postos is None:
        disc = 1 + 8 * n_pares
        r = int(math.isqrt(disc))
        n_postos = (1 + r) // 2 if r * r == disc else 0

    grade = distribuir(distancias_km, largura)
    dists = [float(d) for d in distancias_km]
    return {
        "n_postos": n_postos,
        "n_pares": n_pares,
        "d_min_km": round(min(dists), 2),
        "d_mediana_km": round(statistics.median(dists), 2),
        "d_max_km": round(max(dists), 2),
        "n_classes": len(grade),
        "n_classes_vazias": sum(1 for g in grade if g["n_pares"] == 0),
        "n_classes_ge30": sum(1 for g in grade if g["n_pares"] >= 30),
    }


def pares_do_recorte(
    ids: set[str] | Sequence[str],
    linhas_distancia: Sequence[dict[str, Any]],
    col_euclid: str,
    col_rede: str,
    n_postos_esperado: int | None = None,
) -> list[dict[str, Any]]:
    """Aplica as guardas da Decisão 2 e extrai os pares do recorte."""
    ids_set = set(ids)
    if n_postos_esperado is not None and len(ids_set) != n_postos_esperado:
        raise ValueError(
            f"Número incorreto de postos: esperado {n_postos_esperado}, mas recebeu {len(ids_set)}"
        )
    if len(ids_set) < 2:
        raise ValueError(f"Conjunto de postos insuficiente: {len(ids_set)} (esperado >= 2)")

    n = len(ids_set)
    n_esperado = n * (n - 1) // 2
    todos_pares_esperados = {
        tuple(sorted([a, b])) for a, b in itertools.combinations(ids_set, 2)
    }

    pares_encontrados: dict[tuple[str, str], dict[str, Any]] = {}
    for r in linhas_distancia:
        a = r.get("id_posto_a")
        b = r.get("id_posto_b")
        if a in ids_set and b in ids_set:
            if a == b:
                raise ValueError(f"Par reflexivo encontrado: {a} == {b}")
            par_key = tuple(sorted([a, b]))
            if par_key in pares_encontrados:
                raise ValueError(f"Par duplicado no CSV de distâncias: {par_key}")

            # Guarda: conectado == 1
            if str(r.get("conectado", "")).strip() != "1":
                raise ValueError(
                    f"Par {par_key} desconectado na rede: conectado={r.get('conectado')}"
                )

            # Guarda: componente == c01 (suporta coluna única ou par componente_a/b)
            if "componente" in r:
                if r["componente"] != "c01":
                    raise ValueError(
                        f"Par {par_key} fora de c01: componente={r['componente']}"
                    )
            elif "componente_a" in r and "componente_b" in r:
                if r["componente_a"] != "c01" or r["componente_b"] != "c01":
                    raise ValueError(
                        f"Par {par_key} fora de c01: componente_a={r['componente_a']}, "
                        f"componente_b={r['componente_b']}"
                    )
            else:
                raise ValueError(f"Coluna de componente não encontrada na linha: {r}")

            # Guarda: distâncias > 0
            if col_euclid not in r:
                raise ValueError(f"Coluna euclidiana {col_euclid} ausente na linha: {r}")
            if col_rede not in r:
                raise ValueError(f"Coluna de rede {col_rede} ausente na linha: {r}")

            try:
                d_e = float(r[col_euclid])
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"Distância euclidiana inválida para {par_key}: {r.get(col_euclid)}"
                ) from exc
            try:
                d_r = float(r[col_rede])
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"Distância em rede inválida para {par_key}: {r.get(col_rede)}"
                ) from exc

            if d_e <= 0:
                raise ValueError(f"Distância euclidiana não positiva para {par_key}: {d_e} <= 0")
            if d_r <= 0:
                raise ValueError(f"Distância em rede não positiva para {par_key}: {d_r} <= 0")

            pares_encontrados[par_key] = {
                "id_posto_a": a,
                "id_posto_b": b,
                "d_euclid_m": d_e,
                "d_rede_m": d_r,
                "d_euclid_km": d_e / 1000.0,
                "d_rede_km": d_r / 1000.0,
            }

    faltando = todos_pares_esperados - set(pares_encontrados.keys())
    if faltando:
        raise ValueError(
            f"Faltam {len(faltando)} pares no CSV de distâncias: {sorted(faltando)[:3]}"
        )
    if len(pares_encontrados) != n_esperado:
        raise ValueError(
            f"Número de pares inconsistente: esperado {n_esperado}, obtido {len(pares_encontrados)}"
        )

    return list(pares_encontrados.values())


# ---------------------------------------------------------------------------
# Funções de proveniência e persistência (Decisão 5)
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


def serializar_constantes(obj: Any) -> Any:
    """Converte tipos não-serializáveis como pathlib.Path em tipos JSON válidos."""
    if isinstance(obj, pathlib.Path):
        return str(obj.resolve())
    if isinstance(obj, dict):
        return {k: serializar_constantes(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [serializar_constantes(v) for v in obj]
    return obj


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
    script: str = "bin/distribuicao_pares_defasagem.py",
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
# Execução principal
# ---------------------------------------------------------------------------

def executar(resultados_dir: pathlib.Path | None = None) -> int:
    commit = obter_git_commit(ROOT)
    res_dir = resultados_dir if resultados_dir is not None else pnct_resultados_dir()
    config_anos = obter_config_anos(res_dir)

    # 1. Conferência estrita de SHA-256 dos CSVs de entrada contra seus .prov.json
    # (cl_dnit: o bloco 2025 usa os mesmos arquivos do 2024 — conferidos uma vez só)
    _mesmos_arquivos = config_anos["2025"]["csv_postos"] == config_anos["2024"]["csv_postos"]
    entradas_para_conferir = {
        "kriging_benchmark_justo": {
            "csv": config_anos["2024"]["csv_postos"],
            "prov": config_anos["2024"]["prov_postos"],
        },
        "kriging_benchmark_justo_distancias": {
            "csv": config_anos["2024"]["csv_distancias"],
            "prov": config_anos["2024"]["prov_distancias"],
        },
    }
    if not _mesmos_arquivos:
        entradas_para_conferir["network_kriging_benchmark_2025"] = {
            "csv": config_anos["2025"]["csv_postos"],
            "prov": config_anos["2025"]["prov_postos"],
        }
        entradas_para_conferir["network_kriging_preteste"] = {
            "csv": config_anos["2025"]["csv_distancias"],
            "prov": config_anos["2025"]["prov_distancias"],
        }

    entradas_prov: dict[str, dict[str, str]] = {}
    for chave, info in entradas_para_conferir.items():
        csv_path = pathlib.Path(info["csv"])
        prov_path = pathlib.Path(info["prov"])
        if not csv_path.exists():
            print(f"ERRO: CSV de entrada não encontrado: {csv_path}", file=sys.stderr)
            return 1
        if not prov_path.exists():
            print(f"ERRO: Arquivo .prov.json não encontrado: {prov_path}", file=sys.stderr)
            return 1

        with open(prov_path, "r", encoding="utf-8") as f:
            prov_json = json.load(f)

        esperado_sha = prov_json.get("csv_sha256") or prov_json.get("sha256")
        calculado_sha = calcular_sha256(csv_path)

        if calculado_sha != esperado_sha:
            print(
                f"ERRO DURO: SHA-256 divergente em {csv_path.name}!\n"
                f"  Esperado (.prov.json): {esperado_sha}\n"
                f"  Calculado no arquivo:  {calculado_sha}",
                file=sys.stderr,
            )
            return 1

        entradas_prov[chave] = {
            "caminho": str(csv_path.resolve()),
            "sha256": calculado_sha,
            "commit": prov_json.get("commit", ""),
        }

    # 2. Leitura dos IDs dos postos e aplicação dos filtros
    # 2024
    with open(config_anos["2024"]["csv_postos"], "r", encoding="utf-8") as f:
        linhas_p24 = list(csv.DictReader(f))
    f24 = config_anos["2024"]["filtro_postos"]
    ids_2024 = {
        r["id_posto"]
        for r in linhas_p24
        if all(r.get(k) == v for k, v in f24.items())
    }
    if len(ids_2024) != config_anos["2024"]["n_postos"]:
        print(
            f"ERRO DURO: Esperado {config_anos['2024']['n_postos']} postos para 2024, "
            f"mas filtro obteve {len(ids_2024)}",
            file=sys.stderr,
        )
        return 1

    # 2025
    with open(config_anos["2025"]["csv_postos"], "r", encoding="utf-8") as f:
        linhas_p25 = list(csv.DictReader(f))
    f25 = config_anos["2025"]["filtro_postos"]
    ids_2025 = {
        r["id_posto"]
        for r in linhas_p25
        if all(r.get(k) == v for k, v in f25.items())
    }
    if len(ids_2025) != config_anos["2025"]["n_postos"]:
        print(
            f"ERRO DURO: Esperado {config_anos['2025']['n_postos']} postos para 2025, "
            f"mas filtro obteve {len(ids_2025)}",
            file=sys.stderr,
        )
        return 1

    # 3. Leitura das matrizes de distâncias e guardas de pares
    with open(config_anos["2024"]["csv_distancias"], "r", encoding="utf-8") as f:
        linhas_d24 = list(csv.DictReader(f))
    pares_2024 = pares_do_recorte(
        ids_2024,
        linhas_d24,
        col_euclid=config_anos["2024"]["col_euclid"],
        col_rede=config_anos["2024"]["col_rede"],
        n_postos_esperado=config_anos["2024"]["n_postos"],
    )

    with open(config_anos["2025"]["csv_distancias"], "r", encoding="utf-8") as f:
        linhas_d25 = list(csv.DictReader(f))
    pares_2025 = pares_do_recorte(
        ids_2025,
        linhas_d25,
        col_euclid=config_anos["2025"]["col_euclid"],
        col_rede=config_anos["2025"]["col_rede"],
        n_postos_esperado=config_anos["2025"]["n_postos"],
    )

    # 4. Distribuição em classes e cálculo dos resumos
    recortes_dados = [
        ("2024", "euclidiana", [p["d_euclid_km"] for p in pares_2024], config_anos["2024"]["n_postos"]),
        ("2024", "rede", [p["d_rede_km"] for p in pares_2024], config_anos["2024"]["n_postos"]),
        ("2025", "euclidiana", [p["d_euclid_km"] for p in pares_2025], config_anos["2025"]["n_postos"]),
        ("2025", "rede", [p["d_rede_km"] for p in pares_2025], config_anos["2025"]["n_postos"]),
    ]

    linhas_principal: list[dict[str, Any]] = []
    linhas_resumo: list[dict[str, Any]] = []

    for ano, tipo, dists, n_postos in recortes_dados:
        grade = distribuir(dists, LARGURA_KM)
        for r in grade:
            linhas_principal.append({
                "ano_base": ano,
                "tipo_distancia": tipo,
                "classe_defasagem_km": r["classe_defasagem_km"],
                "n_pares": r["n_pares"],
            })

        res = resumir(dists, LARGURA_KM, n_postos=n_postos)
        linhas_resumo.append({
            "ano_base": ano,
            "tipo_distancia": tipo,
            "n_postos": res["n_postos"],
            "n_pares": res["n_pares"],
            "d_min_km": f"{res['d_min_km']:.2f}",
            "d_mediana_km": f"{res['d_mediana_km']:.2f}",
            "d_max_km": f"{res['d_max_km']:.2f}",
            "n_classes": res["n_classes"],
            "n_classes_vazias": res["n_classes_vazias"],
            "n_classes_ge30": res["n_classes_ge30"],
        })

    # 5. Gravação dos arquivos de saída e proveniência
    constantes_prov = {
        "LARGURA_KM": LARGURA_KM,
        "ANOS": serializar_constantes(config_anos),
    }

    out_principal_csv = res_dir / "distribuicao_pares_defasagem.csv"
    out_principal_prov = res_dir / "distribuicao_pares_defasagem.prov.json"
    sha_principal = gravar_csv(out_principal_csv, COLUNAS_PRINCIPAL, linhas_principal)
    gravar_prov(
        out_principal_prov,
        sha256_csv=sha_principal,
        n_linhas=len(linhas_principal),
        entradas=entradas_prov,
        constantes=constantes_prov,
        commit=commit,
    )

    out_resumo_csv = res_dir / "distribuicao_pares_defasagem_resumo.csv"
    out_resumo_prov = res_dir / "distribuicao_pares_defasagem_resumo.prov.json"
    sha_resumo = gravar_csv(out_resumo_csv, COLUNAS_RESUMO, linhas_resumo)
    gravar_prov(
        out_resumo_prov,
        sha256_csv=sha_resumo,
        n_linhas=len(linhas_resumo),
        entradas=entradas_prov,
        constantes=constantes_prov,
        commit=commit,
    )

    # 6. Relatório no stdout e conferência contra o Objetivo
    print("=" * 72)
    print("Distribuição de Pares de Postos por Classe de Defasagem (R1-05)")
    print("=" * 72)
    print(f"CSVs gerados em {res_dir.relative_to(ROOT)}:")
    print(f"  - {out_principal_csv.name} ({len(linhas_principal)} linhas, sha256={sha_principal[:16]}...)")
    print(f"  - {out_resumo_csv.name} ({len(linhas_resumo)} linhas, sha256={sha_resumo[:16]}...)")
    print()
    print("Fatos medidos nos dados:")

    for r in linhas_resumo:
        ano = r["ano_base"]
        tipo = r["tipo_distancia"]
        np_ = r["n_pares"]
        dmin = r["d_min_km"]
        dmed = r["d_mediana_km"]
        dmax = r["d_max_km"]
        ncl = r["n_classes"]
        nvaz = r["n_classes_vazias"]
        nge30 = r["n_classes_ge30"]
        print(
            f"  - {ano} {tipo:10} | pares: {np_:4} | min: {dmin:7} km | med: {dmed:7} km | "
            f"max: {dmax:7} km | classes: {ncl:3} (vazias: {nvaz:2}, >=30: {nge30})"
        )

    print()
    print("Conferência contra os critérios do Objetivo:")
    # (a) n_pares nos dois tipos
    res_map = {(r["ano_base"], r["tipo_distancia"]): r for r in linhas_resumo}
    assert res_map[("2024", "euclidiana")]["n_pares"] == config_anos["2024"]["n_pares"]
    assert res_map[("2024", "rede")]["n_pares"] == config_anos["2024"]["n_pares"]
    assert res_map[("2025", "euclidiana")]["n_pares"] == config_anos["2025"]["n_pares"]
    assert res_map[("2025", "rede")]["n_pares"] == config_anos["2025"]["n_pares"]
    print(f"  - n_pares: {config_anos['2024']['n_pares']} (2024) e {config_anos['2025']['n_pares']} (2025) nos dois tipos: OK")

    # (b) soma de n_pares por (ano, tipo) no CSV principal bate com o resumo
    for (ano, tipo), r_res in res_map.items():
        soma_principal = sum(
            int(lp["n_pares"])
            for lp in linhas_principal
            if lp["ano_base"] == ano and lp["tipo_distancia"] == tipo
        )
        assert soma_principal == r_res["n_pares"], f"Soma diverge para {ano} {tipo}"
    print("  - soma de n_pares no CSV principal bate com o resumo: OK")

    # (c) máximos
    lin = pnct_linhagem()
    if eh_cl_dnit(lin):
        # Rede VGeo (federal + estadual sem conectores): máximos medidos em
        # 2026-11-06 — 2024: euclid 3589,13 km / rede 4559,63 km; 2025_nt:
        # euclid 3545,41 km / rede 4559,63 km.
        assert 3580 <= float(res_map[("2024", "euclidiana")]["d_max_km"]) <= 3600
        assert 4550 <= float(res_map[("2024", "rede")]["d_max_km"]) <= 4570
        assert 3535 <= float(res_map[("2025", "euclidiana")]["d_max_km"]) <= 3555
        assert 4550 <= float(res_map[("2025", "rede")]["d_max_km"]) <= 4570
    elif config_anos["2024"]["n_postos"] == 60:
        assert 3480 <= float(res_map[("2024", "euclidiana")]["d_max_km"]) <= 3500
        assert 6320 <= float(res_map[("2024", "rede")]["d_max_km"]) <= 6340
    elif eh_malha_nacional(lin):
        assert 3500 <= float(res_map[("2024", "euclidiana")]["d_max_km"]) <= 3700
        assert 4800 <= float(res_map[("2024", "rede")]["d_max_km"]) <= 4900
    else:
        assert 3500 <= float(res_map[("2024", "euclidiana")]["d_max_km"]) <= 3700
        assert 6700 <= float(res_map[("2024", "rede")]["d_max_km"]) <= 6900
    if not eh_cl_dnit(lin):
        assert 2820 <= float(res_map[("2025", "euclidiana")]["d_max_km"]) <= 2830
        assert 4650 <= float(res_map[("2025", "rede")]["d_max_km"]) <= 4720
    print("  - distâncias máximas próximas aos valores esperados: OK")
    print("=" * 72)

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados-dir", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    return executar(resultados_dir=args.resultados_dir)


if __name__ == "__main__":
    sys.exit(main())
