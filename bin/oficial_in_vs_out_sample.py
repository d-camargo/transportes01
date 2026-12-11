#!/usr/bin/env python3
"""Métricas do oficial dentro × fora dos links Referencial (R32-01).

Calcula n, RMSE, MAE, ME e GEH médio para o modelo oficial do DNIT e para
os interpoladores geoestatísticos (rede_exp e euclid_exp) separados por grupo:
- A_referencial: postos em links Referencial do ajuste (bloco_oficial = referencial_ajuste);
- B_fora_referencial: postos fora deles (bloco_oficial != referencial_ajuste);
- B1_nao_simulavel: postos em links Não Simulável (bloco_oficial = excluir);
- B2_sem_classificacao: postos em links sem classificação '-' (bloco_oficial = fora_amostra);
- todos: conjunto completo pareado.

Decisões 1 a 5 de PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import statistics
import sys
from typing import Any, Sequence

# Raiz do repositório
ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Caminhos padrão (Decisão 1)
DIR_RESULTADOS: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"
CSV_BENCHMARK: pathlib.Path = DIR_RESULTADOS / "kriging_benchmark_justo.csv"
CSV_METRICAS: pathlib.Path = DIR_RESULTADOS / "kriging_benchmark_justo_metricas.csv"

SAIDA_CSV: pathlib.Path = DIR_RESULTADOS / "oficial_in_vs_out_sample.csv"
SAIDA_PROV: pathlib.Path = DIR_RESULTADOS / "oficial_in_vs_out_sample.prov.json"
SAIDA_POSTOS_CSV: pathlib.Path = DIR_RESULTADOS / "oficial_fora_referencial_postos.csv"
SAIDA_POSTOS_PROV: pathlib.Path = DIR_RESULTADOS / "oficial_fora_referencial_postos.prov.json"
SCRIPT: str = "bin/oficial_in_vs_out_sample.py"

# Imports sem cópia da base existente (Decisão 1)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    obter_git_commit,
)
from bin.kriging_benchmark_2025 import geh
from bin.me_tabela2_euclid_exp import filtrar_postos_pareados

RECORTE: str = "principal_ge240"
TIPO: str = "continua"

ANOS_ORDEM: tuple[str, ...] = ("2024", "2025_nt")
ESQUEMAS_ORDEM: tuple[str, ...] = ("loocv", "bloco_corredor")
GRUPOS_ORDEM: tuple[str, ...] = (
    "A_referencial",
    "B_fora_referencial",
    "B1_nao_simulavel",
    "B2_sem_classificacao",
    "todos",
)
MODELOS_ORDEM: tuple[str, ...] = ("oficial", "rede_exp", "euclid_exp")

MAPA_MOTIVO_FORA: dict[str, str] = {
    "Não Simulável": "link_classificado_nao_simulavel_no_modelo_dnit",
    "-": "link_sem_classificacao_fora_da_amostra_de_ajuste",
}

COLUNAS_CSV_METRICAS: list[str] = [
    "ano",
    "esquema",
    "grupo",
    "modelo",
    "n",
    "rmse",
    "mae",
    "me",
    "geh_medio",
    "origem_publicada",
    "nota",
]

COLUNAS_CSV_POSTOS: list[str] = [
    "ano",
    "esquema",
    "id_posto",
    "id_pnct",
    "br",
    "uf",
    "bloco_oficial",
    "classifica_link",
    "motivo_fora",
    "vmda_medido",
    "vmda_oficial",
    "vmda_rede_exp",
    "vmda_euclid_exp",
    "geh_oficial",
    "geh_rede_exp",
    "geh_euclid_exp",
]


def conferir_geh_postos(
    postos: Sequence[dict[str, Any]],
    modelos: Sequence[str] = MODELOS_ORDEM,
    tolerancia: float = 1e-3,
) -> None:
    """Confere posto a posto o GEH recalculado contra a coluna geh_<modelo> com tolerância (Decisão 3)."""
    for p in postos:
        medido = float(p["vmda_medido"])
        for mod in modelos:
            predito = float(p[f"vmda_{mod}"])
            geh_calc = geh(predito, medido)
            col_geh = p.get(f"geh_{mod}")
            if not col_geh:
                raise ValueError(
                    f"Coluna geh_{mod} vazia ou ausente no posto {p.get('id_posto')}"
                )
            geh_existente = float(col_geh)
            if abs(geh_calc - geh_existente) > tolerancia:
                raise ValueError(
                    f"Divergência de GEH no posto {p.get('id_posto')} ({mod}): "
                    f"recalculado={geh_calc:.6f}, existente={geh_existente:.6f}"
                )


def separar_grupos(
    postos: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Separa postos nos 5 grupos da Decisão 2 com guardas duras."""
    a = [p for p in postos if p.get("bloco_oficial") == "referencial_ajuste"]
    b = [p for p in postos if p.get("bloco_oficial") != "referencial_ajuste"]
    b1 = [p for p in postos if p.get("bloco_oficial") == "excluir"]
    b2 = [p for p in postos if p.get("bloco_oficial") == "fora_amostra"]

    # Guardas duras da Decisão 2
    if len(a) + len(b) != len(postos):
        raise ValueError(
            f"Guarda A + B = todos violada: len(A)={len(a)}, len(B)={len(b)}, total={len(postos)}"
        )
    if len(b1) + len(b2) != len(b):
        raise ValueError(
            f"Guarda B1 + B2 = B violada: len(B1)={len(b1)}, len(B2)={len(b2)}, len(B)={len(b)}"
        )

    for p in b:
        link = p.get("classifica_link")
        if link not in MAPA_MOTIVO_FORA:
            raise ValueError(
                f"Guarda classifica_link violada no grupo B: posto {p.get('id_posto')} tem link={link!r}"
            )

    return {
        "A_referencial": a,
        "B_fora_referencial": b,
        "B1_nao_simulavel": b1,
        "B2_sem_classificacao": b2,
        "todos": list(postos),
    }


def calcular_metricas_grupo(
    postos: Sequence[dict[str, Any]],
    modelo: str,
) -> tuple[int, str, str, str, str]:
    """Calcula n, rmse, mae, me, geh_medio para um grupo e modelo (Decisão 3).

    Retorna (n, rmse, mae, me, geh_medio) formatados. Se n == 0, as strings ficam vazias.
    """
    n = len(postos)
    if n == 0:
        return (0, "", "", "", "")

    medidos = [float(p["vmda_medido"]) for p in postos]
    preditos = [float(p[f"vmda_{modelo}"]) for p in postos]

    erros = [pred - med for pred, med in zip(preditos, medidos)]
    rmse = math.sqrt(statistics.mean([e**2 for e in erros]))
    mae = statistics.mean([abs(e) for e in erros])
    me = statistics.mean(erros)

    gehs = [geh(pred, med) for pred, med in zip(preditos, medidos)]
    geh_medio = statistics.mean(gehs)

    return (
        n,
        f"{rmse:.2f}",
        f"{mae:.2f}",
        f"{me:.2f}",
        f"{geh_medio:.4f}",
    )


def conferir_origem_publicada(
    ano: str,
    esquema: str,
    grupo: str,
    modelo: str,
    s_rmse: str,
    s_mae: str,
    s_me: str,
    linhas_metricas: Sequence[tuple[int, dict[str, str]]],
    nome_metricas: str,
    recorte: str = RECORTE,
    tipo: str = TIPO,
) -> str:
    """Localiza e confere rigorosamente as métricas publicadas em A_referencial e todos (Decisões 3 e 4).

    Divergência de valor levanta ArithmeticError (exit 5). Para outros grupos, retorna string vazia.
    """
    if grupo not in ("A_referencial", "todos"):
        return ""

    bloco = "referencial_ajuste" if grupo == "A_referencial" else "todos"
    matches = [
        (idx, row)
        for idx, row in linhas_metricas
        if row.get("ano_base") == ano
        and row.get("recorte") == recorte
        and row.get("esquema") == esquema
        and row.get("tipo") == tipo
        and row.get("bloco_oficial") == bloco
        and row.get("modelo") == modelo
        and not row.get("comparador")
    ]

    if len(matches) != 1:
        raise ArithmeticError(
            f"Erro ao localizar origem publicada única para {ano} {esquema} {grupo} {modelo}: "
            f"encontradas {len(matches)} linhas correspondentes."
        )

    idx, pub_row = matches[0]
    pub_rmse = pub_row.get("rmse", "")
    pub_mae = pub_row.get("mae", "")
    pub_me = pub_row.get("me", "")

    if (s_rmse != pub_rmse) or (s_mae != pub_mae) or (s_me != pub_me):
        raise ArithmeticError(
            f"Conferência dura reprovada (exit 5) para {ano} {esquema} {grupo} {modelo}: "
            f"calculado=(rmse={s_rmse}, mae={s_mae}, me={s_me}) vs "
            f"publicado=(rmse={pub_rmse}, mae={pub_mae}, me={pub_me}) em {nome_metricas}:{idx}"
        )

    return f"{nome_metricas}:{idx}"


def construir_nota(
    modelo: str,
    grupo: str,
    n: int,
) -> str:
    """Constrói o campo nota seguindo a Decisão 4."""
    if n == 0:
        return "n_zero"

    partes: list[str] = []
    if modelo == "oficial":
        partes.append("vmda_oficial_dnit_igual_nos_dois_esquemas")
    if grupo == "A_referencial" and modelo == "oficial":
        partes.append("in_sample_links_do_ajuste")
    if n < 5:
        partes.append("n_pequeno_descritivo")

    return ";".join(partes)


def executar(
    caminho_benchmark: pathlib.Path = CSV_BENCHMARK,
    caminho_metricas: pathlib.Path = CSV_METRICAS,
    saida_csv: pathlib.Path = SAIDA_CSV,
    saida_prov: pathlib.Path = SAIDA_PROV,
    saida_postos_csv: pathlib.Path = SAIDA_POSTOS_CSV,
    saida_postos_prov: pathlib.Path = SAIDA_POSTOS_PROV,
) -> int:
    """Executa o cálculo de métricas in vs out sample e gravação dos arquivos."""
    # 1. Conferência estrita de SHA256 contra .prov.json (Decisão 1)
    try:
        sha_bench = conferir_sha256_prov(caminho_benchmark)
        sha_met = conferir_sha256_prov(caminho_metricas)
    except ValueError as e:
        print(f"ERRO: SHA-256 divergente em arquivo de entrada: {e}", file=sys.stderr)
        sys.exit(3)

    # 2. Leitura dos arquivos de entrada
    with open(caminho_benchmark, encoding="utf-8") as f:
        linhas_bench = list(csv.DictReader(f))

    with open(caminho_metricas, encoding="utf-8") as f:
        linhas_met = [(idx, row) for idx, row in enumerate(csv.DictReader(f), 2)]

    linhas_metricas_saida: list[dict[str, str]] = []
    linhas_postos_saida: list[dict[str, str]] = []

    for ano in ANOS_ORDEM:
        for esq in ESQUEMAS_ORDEM:
            try:
                postos_pareados = filtrar_postos_pareados(
                    linhas_bench, ano_base=ano, esquema=esq, recorte=RECORTE, tipo=TIPO
                )
                conferir_geh_postos(postos_pareados)
                grupos = separar_grupos(postos_pareados)
            except ValueError as e:
                print(f"ERRO: Validação estrutural/GEH reprovada: {e}", file=sys.stderr)
                sys.exit(4)

            # Postos fora do referencial (Grupo B) para o arquivo de postos (Decisão 5)
            postos_b = sorted(grupos["B_fora_referencial"], key=lambda p: str(p["id_posto"]))
            for p in postos_b:
                link = p["classifica_link"]
                motivo_fora = MAPA_MOTIVO_FORA[link]
                linhas_postos_saida.append({
                    "ano": ano,
                    "esquema": esq,
                    "id_posto": p["id_posto"],
                    "id_pnct": p["id_pnct"],
                    "br": p["br"],
                    "uf": p["uf"],
                    "bloco_oficial": p["bloco_oficial"],
                    "classifica_link": p["classifica_link"],
                    "motivo_fora": motivo_fora,
                    "vmda_medido": p["vmda_medido"],
                    "vmda_oficial": p["vmda_oficial"],
                    "vmda_rede_exp": p["vmda_rede_exp"],
                    "vmda_euclid_exp": p["vmda_euclid_exp"],
                    "geh_oficial": p["geh_oficial"],
                    "geh_rede_exp": p["geh_rede_exp"],
                    "geh_euclid_exp": p["geh_euclid_exp"],
                })

            # Métricas agregadas por grupo × modelo (Decisões 3 e 4)
            for grp in GRUPOS_ORDEM:
                pts_grp = grupos[grp]
                for mod in MODELOS_ORDEM:
                    n, s_rmse, s_mae, s_me, s_geh = calcular_metricas_grupo(pts_grp, mod)
                    try:
                        origem_pub = conferir_origem_publicada(
                            ano=ano,
                            esquema=esq,
                            grupo=grp,
                            modelo=mod,
                            s_rmse=s_rmse,
                            s_mae=s_mae,
                            s_me=s_me,
                            linhas_metricas=linhas_met,
                            nome_metricas=caminho_metricas.name,
                        )
                    except ArithmeticError as e:
                        print(f"ERRO: Conferência de métricas publicadas falhou: {e}", file=sys.stderr)
                        sys.exit(5)

                    nota = construir_nota(modelo=mod, grupo=grp, n=n)

                    linhas_metricas_saida.append({
                        "ano": ano,
                        "esquema": esq,
                        "grupo": grp,
                        "modelo": mod,
                        "n": str(n),
                        "rmse": s_rmse,
                        "mae": s_mae,
                        "me": s_me,
                        "geh_medio": s_geh,
                        "origem_publicada": origem_pub,
                        "nota": nota,
                    })

    # Guardas de tamanho de saída
    if len(linhas_metricas_saida) != 60:
        print(
            f"ERRO: Esperadas 60 linhas de métricas, geradas {len(linhas_metricas_saida)}",
            file=sys.stderr,
        )
        sys.exit(4)
    if len(linhas_postos_saida) != 18:
        print(
            f"ERRO: Esperadas 18 linhas de postos, geradas {len(linhas_postos_saida)}",
            file=sys.stderr,
        )
        sys.exit(4)

    # 4. Gravação atômica de oficial_in_vs_out_sample.csv
    temp_csv = saida_csv.with_suffix(".tmp.csv")
    with open(temp_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_CSV_METRICAS)
        writer.writeheader()
        writer.writerows(linhas_metricas_saida)
    temp_csv.replace(saida_csv)

    sha_csv_met = calcular_sha256(saida_csv)
    commit = obter_git_commit(ROOT)
    ts_met = _timestamp_reaproveitado(saida_prov, sha_csv_met)

    prov_met = {
        "script": SCRIPT,
        "gerado_em": ts_met,
        "commit": commit,
        "entradas": {
            "kriging_benchmark_justo": {
                "caminho": caminho_relativo_ao_repo(caminho_benchmark),
                "sha256": sha_bench,
            },
            "kriging_benchmark_justo_metricas": {
                "caminho": caminho_relativo_ao_repo(caminho_metricas),
                "sha256": sha_met,
            },
        },
        "constantes": {
            "recorte": RECORTE,
            "tipo": TIPO,
            "n_esperado_2024": 100,
            "n_esperado_2025_nt": 94,
            "anos": list(ANOS_ORDEM),
            "esquemas": list(ESQUEMAS_ORDEM),
            "grupos": list(GRUPOS_ORDEM),
            "modelos": list(MODELOS_ORDEM),
        },
        "csv_sha256": sha_csv_met,
        "sha256": sha_csv_met,
        "linhas": len(linhas_metricas_saida),
    }

    temp_prov = saida_prov.with_suffix(".tmp.json")
    with open(temp_prov, "w", encoding="utf-8") as f:
        json.dump(prov_met, f, indent=2, ensure_ascii=False)
        f.write("\n")
    temp_prov.replace(saida_prov)

    # 5. Gravação atômica de oficial_fora_referencial_postos.csv
    temp_postos_csv = saida_postos_csv.with_suffix(".tmp.csv")
    with open(temp_postos_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_CSV_POSTOS)
        writer.writeheader()
        writer.writerows(linhas_postos_saida)
    temp_postos_csv.replace(saida_postos_csv)

    sha_csv_postos = calcular_sha256(saida_postos_csv)
    ts_postos = _timestamp_reaproveitado(saida_postos_prov, sha_csv_postos)

    prov_postos = {
        "script": SCRIPT,
        "gerado_em": ts_postos,
        "commit": commit,
        "entradas": {
            "kriging_benchmark_justo": {
                "caminho": caminho_relativo_ao_repo(caminho_benchmark),
                "sha256": sha_bench,
            },
        },
        "constantes": {
            "recorte": RECORTE,
            "tipo": TIPO,
            "motivos_fora": MAPA_MOTIVO_FORA,
        },
        "csv_sha256": sha_csv_postos,
        "sha256": sha_csv_postos,
        "linhas": len(linhas_postos_saida),
    }

    temp_postos_prov = saida_postos_prov.with_suffix(".tmp.json")
    with open(temp_postos_prov, "w", encoding="utf-8") as f:
        json.dump(prov_postos, f, indent=2, ensure_ascii=False)
        f.write("\n")
    temp_postos_prov.replace(saida_postos_prov)

    print(
        f"OK: gerado {caminho_relativo_ao_repo(saida_csv)} (sha256={sha_csv_met}, {len(linhas_metricas_saida)} linhas)\n"
        f"OK: gerado {caminho_relativo_ao_repo(saida_postos_csv)} (sha256={sha_csv_postos}, {len(linhas_postos_saida)} linhas)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--caminho-benchmark",
        type=pathlib.Path,
        default=CSV_BENCHMARK,
        help="Caminho para kriging_benchmark_justo.csv",
    )
    parser.add_argument(
        "--caminho-metricas",
        type=pathlib.Path,
        default=CSV_METRICAS,
        help="Caminho para kriging_benchmark_justo_metricas.csv",
    )
    parser.add_argument(
        "--saida-csv",
        type=pathlib.Path,
        default=SAIDA_CSV,
        help="Caminho para oficial_in_vs_out_sample.csv",
    )
    parser.add_argument(
        "--saida-prov",
        type=pathlib.Path,
        default=SAIDA_PROV,
        help="Caminho para oficial_in_vs_out_sample.prov.json",
    )
    parser.add_argument(
        "--saida-postos-csv",
        type=pathlib.Path,
        default=SAIDA_POSTOS_CSV,
        help="Caminho para oficial_fora_referencial_postos.csv",
    )
    parser.add_argument(
        "--saida-postos-prov",
        type=pathlib.Path,
        default=SAIDA_POSTOS_PROV,
        help="Caminho para oficial_fora_referencial_postos.prov.json",
    )
    args = parser.parse_args()

    return executar(
        caminho_benchmark=args.caminho_benchmark,
        caminho_metricas=args.caminho_metricas,
        saida_csv=args.saida_csv,
        saida_prov=args.saida_prov,
        saida_postos_csv=args.saida_postos_csv,
        saida_postos_prov=args.saida_postos_prov,
    )


if __name__ == "__main__":
    sys.exit(main())
