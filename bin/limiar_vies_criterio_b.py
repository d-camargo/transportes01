#!/usr/bin/env python3
"""Aplicação de limiar de 5% do VMDa médio para o critério b) (R1-04, parecer 08).

Calcula o VMDa médio recontado por amostra e aplica o limiar relativo de 5%
a cada uma das 24 linhas do resumo de viés (vies_criterio_b_resumo.csv):
4 amostras x 2 retransformações x 3 modelos.

Decisões 1 a 6 de PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import statistics
import sys
from typing import Any, Sequence

# Raiz do repositório
ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Caminhos padrão
RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"
CSV_RESUMO_VIES: pathlib.Path = RESULTADOS_DIR / "vies_criterio_b_resumo.csv"
CSV_BENCHMARK_2024: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
CSV_BENCHMARK_2025: pathlib.Path = RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"

SAIDA_CSV: pathlib.Path = RESULTADOS_DIR / "limiar_vies_criterio_b.csv"
SAIDA_PROV: pathlib.Path = RESULTADOS_DIR / "limiar_vies_criterio_b.prov.json"
SCRIPT: str = "bin/limiar_vies_criterio_b.py"

# Decisão 1: Constante de método
# decisão do Diego, 2026-10-28, adotada a posteriori (R1-04, parecer 08)
LIMIAR_ME_RELATIVO: float = 0.05
REGRA: str = "abs_me_le_5pct_media_vmda_medido"
ADOTADO: str = "a_posteriori"
TOLERANCIA_AMBIGUIDADE: float = 0.01

# Importações de funções consolidadas (Passo 1)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    conjunto_pareado,
    ler_postos,
    obter_git_commit,
)
from bin.bootstrap_cluster_corredor import formatar_decimal
from bin.pnct_caminhos import (
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

# Decisão 5: Colunas na ordem exata
COLUNAS: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "retransformacao",
    "modelo",
    "n",
    "media_vmda_medido",
    "limiar_relativo",
    "limiar_me_abs",
    "me",
    "me_relativo",
    "abs_me",
    "razao_me_limiar",
    "margem",
    "criterio_b",
    "ic_inf_me",
    "ic_sup_me",
    "ic_contido_no_limiar",
    "regra",
    "adotado",
    "lastro_vies",
    "nota",
]


def medias_recontadas(
    caminho_benchmark_2024: pathlib.Path | str | None = None,
    caminho_benchmark_2025: pathlib.Path | str | None = None,
) -> dict[tuple[str, str, str], tuple[int, float]]:
    """Calcula o VMDa médio recontado para cada uma das 4 amostras (Decisão 3).

    Reproduz a seleção de vies_criterio_b.executar (ler_postos + conjunto_pareado)
    e computa statistics.fmean(vmda_medido) sem arredondar.
    Retorna mapeamento (ano_base, recorte, esquema) -> (n, media_float).
    """
    res_dir = pnct_resultados_dir()
    if caminho_benchmark_2024 is None:
        caminho_benchmark_2024 = res_dir / "kriging_benchmark_justo.csv"
    if caminho_benchmark_2025 is None:
        caminho_benchmark_2025 = (
            res_dir / "network_kriging_benchmark_2025.csv"
            if (res_dir / "network_kriging_benchmark_2025.csv").exists()
            else RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"
        )

    n_esperado_2024 = n_postos_funil("2024", "ramo_principal_ge240")

    postos_2024 = ler_postos(
        caminho_benchmark_2024,
        recorte="principal_ge240",
        ano_base="2024",
        tipo="continua",
        n_esperado=n_esperado_2024,
    )
    postos_2025 = ler_postos(
        caminho_benchmark_2025,
        recorte="todos",
        n_esperado=33,
    )

    config_amostras = [
        (
            "2024",
            "principal_ge240",
            "bloco_corredor",
            [p for p in postos_2024 if p["esquema"] == "bloco_corredor"],
            n_esperado_2024,
        ),
        (
            "2024",
            "principal_ge240",
            "loocv",
            [p for p in postos_2024 if p["esquema"] == "loocv"],
            n_esperado_2024,
        ),
        (
            "2025",
            "todos",
            "loocv",
            [p for p in postos_2025 if p["esquema"] == "loocv"],
            32,
        ),
        (
            "2025",
            "todos",
            "bloco_corredor",
            [p for p in postos_2025 if p["esquema"] == "bloco_corredor"],
            16,
        ),
    ]

    resultado: dict[tuple[str, str, str], tuple[int, float]] = {}
    for ano_b, rec, esq, postos_esq, n_exp in config_amostras:
        pareados = conjunto_pareado(postos_esq, n_esperado=n_exp)
        vmda_medidos = [float(p["vmda_medido"]) for p in pareados]
        if len(vmda_medidos) != n_exp:
            raise ValueError(
                f"Guarda n violada para {ano_b} {esq}: esperado {n_exp}, obtido {len(vmda_medidos)}"
            )
        media = statistics.fmean(vmda_medidos)
        resultado[(ano_b, rec, esq)] = (len(vmda_medidos), media)

    return resultado


def checar_ambiguidade_limiar(
    valor: float,
    limiar: float,
    tolerancia: float = TOLERANCIA_AMBIGUIDADE,
    *,
    permitir_exato: bool = False,
    rotulo: str = "valor",
) -> None:
    """Verifica se um valor cai na faixa de ambiguidade de arredondamento do limiar (Decisão 4).

    Levanta ValueError se |abs(valor) - abs(limiar)| < tolerancia (ou abs(valor - limiar) < tolerancia).
    Se permitir_exato for True, distância estritamente 0.0 é permitida (caso exato na fronteira).
    """
    diff = min(abs(valor - limiar), abs(abs(valor) - abs(limiar)))
    if permitir_exato and diff == 0.0:
        return
    if diff < tolerancia:
        raise ValueError(
            f"Ambiguidade de limiar para {rotulo}: valor {valor} a menos de {tolerancia} "
            f"do limiar {limiar} (distância={diff:.6f})"
        )


def localizar_lastro_resumo(
    caminho_csv: pathlib.Path | str,
    ano_base: str,
    recorte: str,
    esquema: str,
    retransformacao: str,
    modelo: str,
    linhas_cache: Sequence[str] | None = None,
) -> str:
    """Localiza a referência de lastro arquivo:linha (1-indexada, cabeçalho=1) no resumo (Decisão 5)."""
    caminho = pathlib.Path(caminho_csv)
    if linhas_cache is not None:
        linhas = list(linhas_cache)
    else:
        with open(caminho, encoding="utf-8") as f:
            linhas = f.readlines()

    caminho_rel = caminho_relativo_ao_repo(caminho)
    for idx, l in enumerate(linhas, 1):
        if idx == 1:
            continue
        parts = l.strip().split(",")
        if (
            len(parts) >= 5
            and parts[0] == str(ano_base)
            and parts[1] == str(recorte)
            and parts[2] == str(esquema)
            and parts[3] == str(retransformacao)
            and parts[4] == str(modelo)
        ):
            return f"{caminho_rel}:{idx}"
    raise ValueError(
        f"Lastro resumo não encontrado em {caminho} para {ano_base} {recorte} {esquema} {retransformacao} {modelo}"
    )


def aplicar_limiar(
    linha_resumo: dict[str, Any],
    media: float,
    limiar_relativo: float = LIMIAR_ME_RELATIVO,
    *,
    checar_ambiguidade: bool = True,
    lastro_vies: str | None = None,
) -> dict[str, str]:
    """Aplica o limiar relativo a uma linha do diagnóstico de viés (Decisões 4 e 5)."""
    me_val = float(linha_resumo["me"])
    limiar_me_abs = limiar_relativo * media
    abs_me = abs(me_val)
    razao_me_limiar = abs_me / limiar_me_abs if limiar_me_abs > 0 else 0.0
    margem = limiar_me_abs - abs_me
    criterio_b = "atende" if abs_me <= limiar_me_abs else "nao_atende"

    # Leitura mecânica do IC95% (Decisão 4)
    has_ic = (
        "ic_inf_me" in linha_resumo
        and "ic_sup_me" in linha_resumo
        and str(linha_resumo["ic_inf_me"]).strip() != ""
        and str(linha_resumo["ic_sup_me"]).strip() != ""
    )
    if has_ic:
        ic_inf_val = float(linha_resumo["ic_inf_me"])
        ic_sup_val = float(linha_resumo["ic_sup_me"])
        ic_contido_no_limiar = (
            "sim" if (-limiar_me_abs <= ic_inf_val and ic_sup_val <= limiar_me_abs) else "nao"
        )
    else:
        ic_inf_val = None
        ic_sup_val = None
        ic_contido_no_limiar = ""

    # Guarda de ambiguidade (Decisão 4)
    if checar_ambiguidade:
        checar_ambiguidade_limiar(abs_me, limiar_me_abs, rotulo="abs_me", permitir_exato=True)
        if ic_inf_val is not None:
            checar_ambiguidade_limiar(
                ic_inf_val, -limiar_me_abs, rotulo="ic_inf_me", permitir_exato=True
            )
        if ic_sup_val is not None:
            checar_ambiguidade_limiar(
                ic_sup_val, limiar_me_abs, rotulo="ic_sup_me", permitir_exato=True
            )

    # Guarda de coerência (Decisão 4)
    me_rel_pub_str = str(linha_resumo.get("me_relativo", "")).strip()
    me_rel_calc_str = formatar_decimal(me_val / media, 4)
    if me_rel_pub_str:
        u_calc = round(float(me_rel_calc_str) * 10000)
        u_pub = round(float(me_rel_pub_str) * 10000)
        if abs(u_calc - u_pub) > 1:
            raise ValueError(
                f"Guarda de coerência violada: me_relativo calculado ({me_rel_calc_str}) "
                f"diverge do publicado ({me_rel_pub_str}) por mais de 1 unidade na 4ª casa"
            )
        me_rel_gravado = me_rel_pub_str
    else:
        me_rel_gravado = me_rel_calc_str

    lastro_gravado = (
        lastro_vies
        if lastro_vies is not None
        else str(linha_resumo.get("lastro_vies", ""))
    )

    return {
        "ano_base": str(linha_resumo.get("ano_base", "")),
        "recorte": str(linha_resumo.get("recorte", "")),
        "esquema": str(linha_resumo.get("esquema", "")),
        "retransformacao": str(linha_resumo.get("retransformacao", "")),
        "modelo": str(linha_resumo.get("modelo", "")),
        "n": str(linha_resumo.get("n", "")),
        "media_vmda_medido": formatar_decimal(media, 2),
        "limiar_relativo": formatar_decimal(limiar_relativo, 2),
        "limiar_me_abs": formatar_decimal(limiar_me_abs, 2),
        "me": formatar_decimal(me_val, 2),
        "me_relativo": me_rel_gravado,
        "abs_me": formatar_decimal(abs_me, 2),
        "razao_me_limiar": formatar_decimal(razao_me_limiar, 4),
        "margem": formatar_decimal(margem, 2),
        "criterio_b": criterio_b,
        "ic_inf_me": str(linha_resumo.get("ic_inf_me", "")),
        "ic_sup_me": str(linha_resumo.get("ic_sup_me", "")),
        "ic_contido_no_limiar": ic_contido_no_limiar,
        "regra": REGRA,
        "adotado": ADOTADO,
        "lastro_vies": lastro_gravado,
        "nota": str(linha_resumo.get("nota", "")),
    }


def executar(
    caminho_resumo: pathlib.Path | str | None = None,
    caminho_benchmark_2024: pathlib.Path | str | None = None,
    caminho_benchmark_2025: pathlib.Path | str | None = None,
    saida_csv: pathlib.Path | str | None = None,
    saida_prov: pathlib.Path | str | None = None,
    limiar_relativo: float = LIMIAR_ME_RELATIVO,
) -> dict[str, Any]:
    """Executa o cálculo completo do limiar de viés (Decisões 1 a 6)."""
    res_dir = pnct_resultados_dir()
    if caminho_resumo is None:
        caminho_resumo = res_dir / "vies_criterio_b_resumo.csv"
    if caminho_benchmark_2024 is None:
        caminho_benchmark_2024 = res_dir / "kriging_benchmark_justo.csv"
    if caminho_benchmark_2025 is None:
        caminho_benchmark_2025 = (
            res_dir / "network_kriging_benchmark_2025.csv"
            if (res_dir / "network_kriging_benchmark_2025.csv").exists()
            else RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"
        )
    if saida_csv is None:
        saida_csv = res_dir / "limiar_vies_criterio_b.csv"
    if saida_prov is None:
        saida_prov = res_dir / "limiar_vies_criterio_b.prov.json"

    caminho_resumo = pathlib.Path(caminho_resumo)
    caminho_benchmark_2024 = pathlib.Path(caminho_benchmark_2024)
    caminho_benchmark_2025 = pathlib.Path(caminho_benchmark_2025)
    saida_csv = pathlib.Path(saida_csv)
    saida_prov = pathlib.Path(saida_prov)

    # 1. Conferir SHA256 das 3 entradas contra .prov.json (Decisão 2)
    sha_resumo = conferir_sha256_prov(caminho_resumo)
    sha_b2024 = conferir_sha256_prov(caminho_benchmark_2024)
    sha_b2025 = conferir_sha256_prov(caminho_benchmark_2025)

    # 2. VMDa médio recontado por amostra (Decisão 3)
    medias = medias_recontadas(
        caminho_benchmark_2024=caminho_benchmark_2024,
        caminho_benchmark_2025=caminho_benchmark_2025,
    )

    # 3. Ler o resumo publicado (Decisão 2)
    with open(caminho_resumo, encoding="utf-8") as f:
        linhas_resumo_raw = f.readlines()
        pub_resumo = list(csv.DictReader(linhas_resumo_raw))

    if len(pub_resumo) != 24:
        raise ValueError(
            f"Esperadas 24 linhas no resumo de viés, obtido {len(pub_resumo)}"
        )

    commit = obter_git_commit(ROOT)

    linhas_saida: list[dict[str, str]] = []
    for r in pub_resumo:
        ano = str(r["ano_base"])
        rec = str(r["recorte"])
        esq = str(r["esquema"])
        ret = str(r["retransformacao"])
        mod = str(r["modelo"])

        chave = (ano, rec, esq)
        if chave not in medias:
            raise ValueError(f"Amostra desconhecida no resumo: {chave}")
        n_recontado, media_recontada = medias[chave]

        # Guardas de n e média publicada (Decisão 3)
        if int(r["n"]) != n_recontado:
            raise ValueError(
                f"Guarda n violada para {chave}: esperado {n_recontado}, obtido {r['n']}"
            )
        media_fmt = formatar_decimal(media_recontada, 2)
        if str(r["media_vmda_medido"]).strip() != media_fmt:
            raise ValueError(
                f"Guarda media violada para {chave}: esperado {media_fmt}, "
                f"obtido {r['media_vmda_medido']}"
            )

        # Localizar lastro no resumo (Decisão 5)
        lastro = localizar_lastro_resumo(
            caminho_resumo,
            ano_base=ano,
            recorte=rec,
            esquema=esq,
            retransformacao=ret,
            modelo=mod,
            linhas_cache=linhas_resumo_raw,
        )

        # Aplicar limiar
        linha_saida = aplicar_limiar(
            linha_resumo=r,
            media=media_recontada,
            limiar_relativo=limiar_relativo,
            checar_ambiguidade=True,
            lastro_vies=lastro,
        )
        linhas_saida.append(linha_saida)

    if len(linhas_saida) != 24:
        raise ValueError(f"Esperadas 24 linhas geradas, obtido {len(linhas_saida)}")

    # 4. Gravação do CSV de saída
    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS, lineterminator="\n")
        writer.writeheader()
        for row in linhas_saida:
            writer.writerow(row)

    sha_csv = calcular_sha256(saida_csv)

    # 5. Proveniência (.prov.json)
    entradas = {
        "vies_criterio_b_resumo": {
            "caminho": caminho_relativo_ao_repo(caminho_resumo),
            "sha256": sha_resumo,
            "commit": commit,
        },
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark_2024),
            "sha256": sha_b2024,
            "commit": commit,
        },
        "network_kriging_benchmark_2025": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark_2025),
            "sha256": sha_b2025,
            "commit": commit,
        },
    }

    constantes = {
        "limiar_me_relativo": limiar_relativo,
        "regra": REGRA,
        "adotado": ADOTADO,
        "tolerancia_ambiguidade": TOLERANCIA_AMBIGUIDADE,
        "origem_constantes": "decisão do Diego, 2026-10-28, adotada a posteriori (R1-04, parecer 08)",
        "formulas": {
            "limiar_me_abs": "limiar_relativo * media_vmda_medido",
            "abs_me": "abs(me)",
            "razao_me_limiar": "abs_me / limiar_me_abs",
            "margem": "limiar_me_abs - abs_me",
            "criterio_b": "atende se abs_me <= limiar_me_abs senao nao_atende",
            "ic_contido_no_limiar": "sim se -limiar_me_abs <= ic_inf_me e ic_sup_me <= limiar_me_abs senao nao",
        },
        "anos_base": ["2024", "2025"],
        "esquemas": ["bloco_corredor", "loocv"],
        "retransformacoes": ["media_lognormal", "mediana"],
        "modelos": ["rede_exp", "euclid_c2", "media_global"],
        "medias_recontadas": {
            f"{a}_{e}": formatar_decimal(m, 2)
            for (a, r, e), (n, m) in medias.items()
        },
    }

    prov = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_prov, sha_csv),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": {},
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas_saida),
    }

    saida_prov.write_text(
        json.dumps(prov, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "caminho_csv": saida_csv,
        "caminho_prov": saida_prov,
        "sha256": sha_csv,
        "linhas": len(linhas_saida),
    }


def main() -> None:
    """Ponto de entrada de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Aplicação de limiar de 5% do VMDa médio para o critério b) (R1-04)."
    )
    parser.add_argument(
        "--resumo",
        type=pathlib.Path,
        default=None,
        help="Caminho do CSV de resumo de viés",
    )
    parser.add_argument(
        "--saida",
        type=pathlib.Path,
        default=None,
        help="Caminho de saída para o CSV do limiar",
    )
    args = parser.parse_args()

    saida_prov = args.saida.with_suffix(".prov.json") if args.saida is not None else None
    res = executar(
        caminho_resumo=args.resumo,
        saida_csv=args.saida,
        saida_prov=saida_prov,
    )
    print(
        f"[OK] Gerado {res['caminho_csv']} ({res['linhas']} linhas, sha256={res['sha256'][:8]}...)"
    )


if __name__ == "__main__":
    main()
