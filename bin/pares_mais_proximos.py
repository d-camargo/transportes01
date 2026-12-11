#!/usr/bin/env python3
"""Diagnóstico de pares geograficamente mais próximos de postos PNCT 2024 (R1-15).

Atende ao item R1-15 da revisão do manuscrito ANPET (parecer 03).
Lê bases/pnct-vmda/resultados/kriging_benchmark_justo.csv e
bases/pnct-vmda/resultados/kriging_benchmark_justo_distancias.csv,
confere o SHA-256 contra os respectivos .prov.json vizinhos, aplica as
guardas duras (Decisões 1 a 5) e avalia a razão entre distância em rede (d_R)
e distância euclidiana (d_E) sob três critérios:
1. primeiro_vizinho_euclid (critério primário formal): primeiro vizinho euclidiano
   de cada um dos 60 postos, deduplicando pares não ordenados;
2. frac_20pct_menor_d_euclid (critério secundário de contraste): 20% dos pares com
   menor d_E (mesma fração adotada no pré-teste preliminar);
3. todos_pares (contraste geral): os 1.770 pares teóricos entre os 60 postos.

Gera:
- bases/pnct-vmda/resultados/pares_mais_proximos_2024.csv (+ .prov.json)
- bases/pnct-vmda/resultados/pares_mais_proximos_2024_resumo.csv (+ .prov.json)

Roda exclusivamente com a biblioteca padrão (stdlib-only).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import pathlib
import statistics
import subprocess
import sys
from typing import Any, Sequence

from bin.pnct_caminhos import (
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTADOS = ROOT / "bases" / "pnct-vmda" / "resultados"

# Constantes de escopo e ordenação (Decisões 2 e 5)
ANO_BASE: str = "2024"
RECORTE: str = "principal_ge240"
ESQUEMA: str = "loocv"
COMPONENTE: str = "c01"
N_POSTOS_ESPERADO: int = 60
N_PARES_ESPERADO: int = 1770  # 60 * 59 // 2

# Fração de pares mais próximos para o critério secundário de contraste (mesmo do pré-teste
# em bin/network_kriging_preteste.py::FRAC_PROXIMOS = 0.2; mantido local para o script ser stdlib-only).
FRAC_PROXIMOS: float = 0.2

# Colunas dos CSVs de saída (Decisão 4)
COLUNAS_PARES: list[str] = [
    "id_posto_a",
    "id_posto_b",
    "br_a",
    "br_b",
    "mesma_br",
    "d_euclid_m",
    "d_rede_m",
    "razao",
    "reciproco",
]

COLUNAS_RESUMO: list[str] = [
    "criterio",
    "ano_base",
    "recorte",
    "componente",
    "n_postos",
    "n_pares",
    "n_reciprocos",
    "d_euclid_max_m",
    "mediana_razao",
    "q1_razao",
    "q3_razao",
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


def conferir_sha256_prov(csv_path: pathlib.Path, prov_path: pathlib.Path) -> tuple[str, str]:
    """Confere o SHA-256 de um arquivo CSV contra seu arquivo .prov.json vizinho."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {csv_path}")
    if not prov_path.exists():
        raise FileNotFoundError(f"Arquivo .prov.json não encontrado: {prov_path}")

    with open(prov_path, "r", encoding="utf-8") as f:
        prov_in = json.load(f)

    esperado_sha = prov_in.get("csv_sha256") or prov_in.get("sha256")
    calculado_sha = calcular_sha256(csv_path)

    if esperado_sha and calculado_sha != esperado_sha:
        raise ValueError(
            f"SHA-256 divergente em {csv_path.name}!\n"
            f"  Esperado (.prov.json): {esperado_sha}\n"
            f"  Calculado no arquivo:  {calculado_sha}"
        )

    commit = prov_in.get("commit", "")
    return calculado_sha, commit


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
    script: str = "bin/pares_mais_proximos.py",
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
# Funções puras (Decisões 2 a 6)
# ---------------------------------------------------------------------------

def extrair_postos_benchmark(
    linhas: Sequence[dict[str, Any]],
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
    esquema: str = ESQUEMA,
) -> list[str]:
    """Extrai lista ordenada de id_posto únicos a partir do benchmark filtrado."""
    postos = set()
    for r in linhas:
        if (
            str(r.get("ano_base")) == str(ano_base)
            and str(r.get("recorte")) == str(recorte)
            and str(r.get("esquema")) == str(esquema)
        ):
            posto_id = str(r.get("id_posto", "")).strip()
            if posto_id:
                postos.add(posto_id)
    return sorted(postos)


def filtrar_pares_postos(
    linhas: Sequence[dict[str, Any]],
    postos: Sequence[str] | set[str],
) -> list[dict[str, Any]]:
    """Filtra pares do CSV de distâncias cujos dois postos pertençam ao conjunto dado."""
    postos_set = set(postos)
    return [
        r
        for r in linhas
        if r.get("id_posto_a") in postos_set and r.get("id_posto_b") in postos_set
    ]


def validar_guardas(
    postos: Sequence[str] | set[str],
    pares: Sequence[dict[str, Any]],
    n_postos_esperado: int = N_POSTOS_ESPERADO,
    componente_esperado: str = COMPONENTE,
) -> None:
    """Valida as guardas duras das Decisões 3 e 5. Levanta ValueError em caso de violação."""
    postos_set = set(postos)
    if len(postos_set) != n_postos_esperado:
        raise ValueError(
            f"Esperado exatamente {n_postos_esperado} postos distintos, obtido {len(postos_set)}"
        )

    n_pares_esperado = n_postos_esperado * (n_postos_esperado - 1) // 2
    if len(pares) != n_pares_esperado:
        raise ValueError(
            f"Esperado exatamente {n_pares_esperado} pares entre os postos, obtido {len(pares)}"
        )

    vistos: set[tuple[str, str]] = set()
    for p in pares:
        pa = str(p.get("id_posto_a", "")).strip()
        pb = str(p.get("id_posto_b", "")).strip()

        if not pa or not pb or pa == pb:
            raise ValueError(f"Par com identificadores de postos inválidos: {p}")
        if pa not in postos_set or pb not in postos_set:
            raise ValueError(f"Posto fora do conjunto no par ({pa}, {pb})")

        # Conectividade e componente
        conectado = str(p.get("conectado", "")).strip()
        if conectado != "1":
            raise ValueError(f"Par ({pa}, {pb}) com conectado != 1 ('{conectado}')")

        comp = str(p.get("componente", "")).strip()
        if comp != componente_esperado:
            raise ValueError(f"Par ({pa}, {pb}) com componente != '{componente_esperado}' ('{comp}')")

        # d_euclid_m > 0
        try:
            d_e = float(p["d_euclid_m"])
        except Exception as e:
            raise ValueError(f"d_euclid_m inválido no par ({pa}, {pb}): {e}")
        if d_e <= 0:
            raise ValueError(f"d_euclid_m <= 0 ({d_e}) no par ({pa}, {pb})")

        # d_rede_m > 0
        try:
            d_r = float(p["d_rede_m"])
        except Exception as e:
            raise ValueError(f"d_rede_m inválido no par ({pa}, {pb}): {e}")
        if d_r <= 0:
            raise ValueError(f"d_rede_m <= 0 ({d_r}) no par ({pa}, {pb})")

        # razao e consistência com d_r / d_e
        try:
            razao = float(p["razao"])
        except Exception as e:
            raise ValueError(f"razao inválida no par ({pa}, {pb}): {e}")

        if razao < 1.0 - 1e-9:
            raise ValueError(f"razao < 1 - 1e-9 ({razao}) no par ({pa}, {pb})")

        if abs(razao - (d_r / d_e)) > 1e-5:
            raise ValueError(
                f"Discrepância na razão no par ({pa}, {pb}): abs({razao} - {d_r}/{d_e}) > 1e-5"
            )

        chave = (min(pa, pb), max(pa, pb))
        if chave in vistos:
            raise ValueError(f"Par duplicado detectado: {chave}")
        vistos.add(chave)


def primeiro_vizinho(pares: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Calcula os pares do critério primário: primeiro vizinho euclidiano deduplicado.

    Para cada posto i, determina nn(i) = argmin_j d_E(i, j).
    Se houver empate de primeiro vizinho, levanta ValueError com a lista dos empatados.
    Deduplica os pares {i, nn(i)} como par não ordenado e anota reciproco = 1 se
    nn(nn(i)) == i, senão 0.
    Retorna lista de pares ordenada por d_euclid_m crescente (e id_posto_a, id_posto_b).
    """
    if not pares:
        return []

    postos = sorted(set(p["id_posto_a"] for p in pares) | set(p["id_posto_b"] for p in pares))
    adj: dict[str, list[tuple[str, float, dict[str, Any]]]] = {p: [] for p in postos}

    for p in pares:
        pa = p["id_posto_a"]
        pb = p["id_posto_b"]
        if pa == pb:
            continue
        d_e = float(p["d_euclid_m"])
        adj[pa].append((pb, d_e, p))
        adj[pb].append((pa, d_e, p))

    nn: dict[str, str] = {}
    nn_par: dict[str, dict[str, Any]] = {}

    for u in postos:
        vizinhos = adj[u]
        if not vizinhos:
            raise ValueError(f"Posto '{u}' não possui nenhum vizinho disponível")
        vizinhos_ord = sorted(vizinhos, key=lambda x: x[1])
        min_d = vizinhos_ord[0][1]

        # Conferência de empates (Decisão 2)
        empatados = [v for v in vizinhos_ord if abs(v[1] - min_d) < 1e-9]
        if len(empatados) > 1:
            lista_empate = [v[0] for v in empatados]
            raise ValueError(
                f"Empate de primeiro vizinho para o posto '{u}': candidatos {lista_empate} "
                f"com d_euclid_m={min_d}"
            )

        nn[u] = empatados[0][0]
        nn_par[u] = empatados[0][2]

    # Construção dos pares não ordenados deduplicados
    pares_dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for u in postos:
        v = nn[u]
        id_a, id_b = (u, v) if u < v else (v, u)
        par_chave = (id_a, id_b)

        if par_chave not in pares_dedup:
            orig = nn_par[u]
            reciproco = 1 if nn.get(v) == u else 0

            # Preserva os atributos originais mapeando br_a para id_a e br_b para id_b
            if orig.get("id_posto_a") == id_a and orig.get("id_posto_b") == id_b:
                br_a = orig.get("br_a", "")
                br_b = orig.get("br_b", "")
            else:
                br_a = orig.get("br_b", "")
                br_b = orig.get("br_a", "")

            pares_dedup[par_chave] = {
                "id_posto_a": id_a,
                "id_posto_b": id_b,
                "br_a": br_a,
                "br_b": br_b,
                "mesma_br": orig.get("mesma_br", ""),
                "d_euclid_m": orig.get("d_euclid_m"),
                "d_rede_m": orig.get("d_rede_m"),
                "razao": orig.get("razao"),
                "reciproco": reciproco,
            }

    # Ordenação final por d_euclid_m crescente (e desempate determinístico por IDs)
    return sorted(
        pares_dedup.values(),
        key=lambda r: (float(r["d_euclid_m"]), str(r["id_posto_a"]), str(r["id_posto_b"])),
    )


def frac_menores(
    pares: Sequence[dict[str, Any]],
    frac: float = FRAC_PROXIMOS,
) -> list[dict[str, Any]]:
    """Seleciona a fração dos pares com menor d_euclid_m (ceil(len * frac))."""
    if not pares:
        return []
    pares_ord = sorted(
        pares,
        key=lambda r: (float(r["d_euclid_m"]), str(r.get("id_posto_a", "")), str(r.get("id_posto_b", ""))),
    )
    n_prox = int(math.ceil(len(pares_ord) * float(frac)))
    return pares_ord[:n_prox]


def resumir(
    pares: Sequence[dict[str, Any]],
    criterio: str,
    ano_base: str = ANO_BASE,
    recorte: str = RECORTE,
    componente: str = COMPONENTE,
    n_postos: int | None = None,
) -> dict[str, Any]:
    """Sumariza contagem, extremos e quantis de d_R/d_E para um dado critério."""
    if n_postos is None:
        postos = set()
        for p in pares:
            if "id_posto_a" in p and p["id_posto_a"]:
                postos.add(str(p["id_posto_a"]))
            if "id_posto_b" in p and p["id_posto_b"]:
                postos.add(str(p["id_posto_b"]))
        np_calc = len(postos)
    else:
        np_calc = int(n_postos)

    n_pares = len(pares)
    if criterio == "primeiro_vizinho_euclid":
        n_reciprocos: Any = sum(1 for p in pares if p.get("reciproco") in (1, "1", True))
    else:
        n_reciprocos = ""

    if pares:
        d_max = max(float(p["d_euclid_m"]) for p in pares)
        d_euclid_max_m = f"{d_max:.2f}"
        razoes = [float(p["razao"]) for p in pares]
        med = statistics.median(razoes)
        mediana_razao = f"{med:.6f}"
        if len(razoes) >= 2:
            qs = statistics.quantiles(razoes, n=4, method="inclusive")
            q1_razao = f"{qs[0]:.6f}"
            q3_razao = f"{qs[2]:.6f}"
        else:
            q1_razao = mediana_razao
            q3_razao = mediana_razao
    else:
        d_euclid_max_m = ""
        mediana_razao = ""
        q1_razao = ""
        q3_razao = ""

    return {
        "criterio": criterio,
        "ano_base": ano_base,
        "recorte": recorte,
        "componente": componente,
        "n_postos": np_calc,
        "n_pares": n_pares,
        "n_reciprocos": n_reciprocos,
        "d_euclid_max_m": d_euclid_max_m,
        "mediana_razao": mediana_razao,
        "q1_razao": q1_razao,
        "q3_razao": q3_razao,
    }


# ---------------------------------------------------------------------------
# Ponto de entrada (I/O e orquestração)
# ---------------------------------------------------------------------------

def executar(
    resultados_dir: pathlib.Path | None = None,
    csv_bench: pathlib.Path | None = None,
    csv_dist: pathlib.Path | None = None,
    csv_pares_saida: pathlib.Path | None = None,
    csv_resumo_saida: pathlib.Path | None = None,
    n_postos_esperado: int | None = None,
) -> int:
    res_dir = resultados_dir if resultados_dir is not None else pnct_resultados_dir()
    if csv_bench is None:
        csv_bench = res_dir / "kriging_benchmark_justo.csv"
    if csv_dist is None:
        csv_dist = res_dir / "kriging_benchmark_justo_distancias.csv"
    if csv_pares_saida is None:
        csv_pares_saida = res_dir / "pares_mais_proximos_2024.csv"
    if csv_resumo_saida is None:
        csv_resumo_saida = res_dir / "pares_mais_proximos_2024_resumo.csv"
    if n_postos_esperado is None:
        n_postos_esperado = n_postos_funil(ANO_BASE, "ramo_principal_ge240")

    commit = obter_git_commit(ROOT)

    prov_bench = csv_bench.with_suffix(".prov.json")
    prov_dist = csv_dist.with_suffix(".prov.json")
    prov_pares_saida = csv_pares_saida.with_suffix(".prov.json")
    prov_resumo_saida = csv_resumo_saida.with_suffix(".prov.json")

    # 1. Conferência estrita do SHA-256 das entradas contra seus .prov.json vizinhos
    try:
        sha_bench, commit_bench = conferir_sha256_prov(csv_bench, prov_bench)
        sha_dist, commit_dist = conferir_sha256_prov(csv_dist, prov_dist)
    except Exception as e:
        print(f"ERRO DURO na conferência de integridade das entradas: {e}", file=sys.stderr)
        return 1

    # 2. Leitura dos CSVs
    with open(csv_bench, "r", encoding="utf-8") as f:
        linhas_bench = list(csv.DictReader(f))
    with open(csv_dist, "r", encoding="utf-8") as f:
        linhas_dist = list(csv.DictReader(f))

    # 3. Filtragem e conferência dos postos e pares
    postos = extrair_postos_benchmark(
        linhas_bench,
        ano_base=ANO_BASE,
        recorte=RECORTE,
        esquema=ESQUEMA,
    )
    pares = filtrar_pares_postos(linhas_dist, postos)

    try:
        validar_guardas(
            postos,
            pares,
            n_postos_esperado=n_postos_esperado,
            componente_esperado=COMPONENTE,
        )
    except ValueError as e:
        print(f"ERRO DURO na validação das guardas: {e}", file=sys.stderr)
        return 1

    # 4. Cálculo dos critérios
    pares_prim = primeiro_vizinho(pares)
    pares_sec = frac_menores(pares, frac=FRAC_PROXIMOS)
    pares_todos = pares

    r_prim = resumir(
        pares_prim,
        "primeiro_vizinho_euclid",
        ano_base=ANO_BASE,
        recorte=RECORTE,
        componente=COMPONENTE,
        n_postos=len(postos),
    )
    r_sec = resumir(
        pares_sec,
        "frac_20pct_menor_d_euclid",
        ano_base=ANO_BASE,
        recorte=RECORTE,
        componente=COMPONENTE,
        n_postos=len(postos),
    )
    r_todos = resumir(
        pares_todos,
        "todos_pares",
        ano_base=ANO_BASE,
        recorte=RECORTE,
        componente=COMPONENTE,
        n_postos=len(postos),
    )

    linhas_resumo = [r_prim, r_sec, r_todos]

    # 5. Gravação dos arquivos de saída e proveniência
    entradas_prov = {
        "kriging_benchmark_justo": {
            "caminho": str(csv_bench.resolve()),
            "sha256": sha_bench,
            "commit": commit_bench,
        },
        "kriging_benchmark_justo_distancias": {
            "caminho": str(csv_dist.resolve()),
            "sha256": sha_dist,
            "commit": commit_dist,
        },
    }
    constantes_prov = {
        "ano_base": ANO_BASE,
        "recorte": RECORTE,
        "esquema": ESQUEMA,
        "componente": COMPONENTE,
        "n_postos_esperado": n_postos_esperado,
        "frac_proximos": FRAC_PROXIMOS,
    }

    sha_pares = gravar_csv(csv_pares_saida, COLUNAS_PARES, pares_prim)
    gravar_prov(
        prov_pares_saida,
        sha256_csv=sha_pares,
        n_linhas=len(pares_prim),
        entradas=entradas_prov,
        constantes=constantes_prov,
        commit=commit,
    )

    sha_resumo = gravar_csv(csv_resumo_saida, COLUNAS_RESUMO, linhas_resumo)
    gravar_prov(
        prov_resumo_saida,
        sha256_csv=sha_resumo,
        n_linhas=len(linhas_resumo),
        entradas=entradas_prov,
        constantes=constantes_prov,
        commit=commit,
    )

    # 6. Relatório no stdout
    print("=" * 80)
    print("Diagnóstico de Pares Mais Próximos — PNCT 2024 (R1-15)")
    print("=" * 80)
    print(f"Pares CSV:   {csv_pares_saida.relative_to(ROOT)} ({len(pares_prim)} pares, sha256={sha_pares[:16]}...)")
    print(f"Pares Prov:  {prov_pares_saida.relative_to(ROOT)}")
    print(f"Resumo CSV:  {csv_resumo_saida.relative_to(ROOT)} ({len(linhas_resumo)} linhas, sha256={sha_resumo[:16]}...)")
    print(f"Resumo Prov: {prov_resumo_saida.relative_to(ROOT)}")
    print()
    print("Resultados por critério:")
    for r in linhas_resumo:
        rec_str = f" | rec: {r['n_reciprocos']:>2}" if r["n_reciprocos"] != "" else " " * 12
        print(
            f"  - {r['criterio']:26} | postos: {r['n_postos']:2} | pares: {r['n_pares']:4}"
            f"{rec_str} | d_E max: {r['d_euclid_max_m']:>10} m | "
            f"mediana: {r['mediana_razao']} (q1: {r['q1_razao']}, q3: {r['q3_razao']})"
        )
    print("=" * 80)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados-dir", type=pathlib.Path, default=None)
    parser.add_argument("--benchmark", type=pathlib.Path, default=None)
    parser.add_argument("--distancias", type=pathlib.Path, default=None)
    parser.add_argument("--saida-pares", type=pathlib.Path, default=None)
    parser.add_argument("--saida-resumo", type=pathlib.Path, default=None)
    parser.add_argument("--n-postos", type=int, default=None)
    args = parser.parse_args(argv)
    return executar(
        resultados_dir=args.resultados_dir,
        csv_bench=args.benchmark,
        csv_dist=args.distancias,
        csv_pares_saida=args.saida_pares,
        csv_resumo_saida=args.saida_resumo,
        n_postos_esperado=args.n_postos,
    )


if __name__ == "__main__":
    sys.exit(main())
