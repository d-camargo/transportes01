#!/usr/bin/env python3
"""Análise de sensibilidade do limiar do critério b) (|ME| <= 5% do VMDa médio).

Linhagem cl_dnit, recorte principal_ge240, 2024 (n=100) e 2025_nt (n=94),
LOOCV e Bloco Corredor (trabalho revista-transportes-anpet).

O limiar de 5% NÃO muda; nenhum CSV existente é alterado; não há bootstrap novo.
Não lê limiar_vies_criterio_b.csv (que contém linhas de pré-teste 2025 n=32/16).

Recalcula todo ME a partir de kriging_benchmark_justo.csv, reconcilia contra
todas as fontes publicadas (gates R1–R6, erro duro sys.exit(3) em divergência),
copia os ICs 95% já publicados e gera:
- bases/pnct-vmda/resultados/cl_dnit/sensibilidade_limiar_criterio_b.csv (+ .prov.json)
- bases/pnct-vmda/resultados/cl_dnit/sensibilidade_limiar_criterio_b_faixas.csv (+ .prov.json)

Decisões 1 a 6 de PLAN.md. Topo estritamente stdlib-only.
"""

from __future__ import annotations

import csv
from decimal import Decimal, ROUND_DOWN, localcontext
from fractions import Fraction
import json
import math
import pathlib
import sys
from typing import Any, Sequence

# Raiz do repositório antes dos imports de bin.*
ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuso obrigatório de constantes e funções consolidadas (Decisão 1)
from bin.baseline_media_global import (
    _timestamp_reaproveitado,
    calcular_sha256,
    caminho_relativo_ao_repo,
    conferir_sha256_prov,
    metricas_pontuais,
    obter_git_commit,
    predizer_baseline,
)
from bin.bootstrap_cluster_corredor import formatar_decimal
from bin.euclid_exp_substituicao import (
    CSV_BENCHMARK,
    CSV_METRICAS,
    DIR_RESULTADOS,
    RECORTE,
    TIPO,
    selecionar_postos,
)
from bin.limiar_vies_criterio_b import checar_ambiguidade_limiar

SCRIPT: str = "bin/sensibilidade_limiar_criterio_b.py"

# Entradas fixas em cl_dnit (Decisão 6)
CSV_VIES_EUCLID_EXP: pathlib.Path = DIR_RESULTADOS / "vies_criterio_b_resumo_euclid_exp.csv"
CSV_VIES_RESUMO: pathlib.Path = DIR_RESULTADOS / "vies_criterio_b_resumo.csv"
CSV_BASELINE_2024: pathlib.Path = DIR_RESULTADOS / "baseline_media_global.csv"
CSV_AVALIACAO_2025: pathlib.Path = DIR_RESULTADOS / "avaliacao_2025_principal_baseline.csv"
CSV_ME_TABELA2: pathlib.Path = DIR_RESULTADOS / "me_tabela2_euclid_exp.csv"

# Saídas (Decisões 4, 5 e 6)
SAIDA_SENSIBILIDADE_CSV: pathlib.Path = DIR_RESULTADOS / "sensibilidade_limiar_criterio_b.csv"
SAIDA_SENSIBILIDADE_PROV: pathlib.Path = DIR_RESULTADOS / "sensibilidade_limiar_criterio_b.prov.json"
SAIDA_FAIXAS_CSV: pathlib.Path = DIR_RESULTADOS / "sensibilidade_limiar_criterio_b_faixas.csv"
SAIDA_FAIXAS_PROV: pathlib.Path = DIR_RESULTADOS / "sensibilidade_limiar_criterio_b_faixas.prov.json"

# Constantes de método (Decisões 2, 4, 5 e 6)
ANOS_BASE: tuple[str, ...] = ("2024", "2025_nt")
N_ESPERADOS: dict[str, int] = {"2024": 100, "2025_nt": 94}
ESQUEMAS: tuple[str, ...] = ("loocv", "bloco_corredor")
MODELOS: tuple[str, ...] = ("oficial", "media_global", "rede_exp", "euclid_exp")
RETRANSFORMACOES: tuple[str, ...] = ("media_lognormal", "mediana")
LIMIAR_REFERENCIA_PCT: Fraction = Fraction(5, 1)
LIMIARES_PCT: tuple[tuple[Fraction, str], ...] = (
    (Fraction(1, 1), "b_1"),
    (Fraction(2, 1), "b_2"),
    (Fraction(5, 2), "b_2_5"),
    (Fraction(3, 1), "b_3"),
    (Fraction(5, 1), "b_5"),
    (Fraction(10, 1), "b_10"),
    (Fraction(15, 1), "b_15"),
    (Fraction(20, 1), "b_20"),
    (Fraction(25, 1), "b_25"),
)
ADOTADO: str = "a_posteriori"
RESSALVA: str = (
    "limiar adotado a posteriori; a sensibilidade descreve a estabilidade da "
    "classificação, não valida o limiar"
)

COLUNAS_SENSIBILIDADE: list[str] = [
    "ano_base",
    "recorte",
    "esquema",
    "modelo",
    "retransformacao",
    "n",
    "media_vmda_medido",
    "me",
    "me_relativo_pct",
    "limiar_min_ponto_pct",
    "limiar_referencia_pct",
    "multiplo_limiar_referencia",
    "ic_inf_me_posto",
    "ic_sup_me_posto",
    "limiar_min_ic_posto_pct",
    "ic_inf_me_corredor",
    "ic_sup_me_corredor",
    "limiar_min_ic_corredor_pct",
    "b_1",
    "b_2",
    "b_2_5",
    "b_3",
    "b_5",
    "b_10",
    "b_15",
    "b_20",
    "b_25",
    "lastro_me",
    "lastro_ic_posto",
    "lastro_ic_corredor",
    "adotado",
    "nota",
]

COLUNAS_FAIXAS: list[str] = [
    "ano_base",
    "retransformacao",
    "n_linhas",
    "limiar_referencia_pct",
    "limiar_inf_pct",
    "limiar_sup_pct",
    "inclusao_inf",
    "inclusao_sup",
    "define_inf",
    "define_sup",
    "limiar_inf_1casa_pct",
    "limiar_sup_1casa_pct",
    "nota",
]


def _falha_gate(gate: str, contexto: str, esperado: Any, obtido: Any) -> None:
    """Imprime diagnóstico esperado x obtido em stderr e termina com exit 3."""
    print(
        f"ERRO DURO [{gate}] em {contexto}:\n"
        f"  esperado: {esperado}\n"
        f"  obtido:   {obtido}",
        file=sys.stderr,
    )
    sys.exit(3)


def ler_csv_com_linha(caminho: pathlib.Path) -> list[tuple[int, dict[str, str]]]:
    """Lê CSV devolvendo lista de (num_linha_1_indexada, dict) (cabeçalho=1)."""
    with open(caminho, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [(idx, dict(row)) for idx, row in enumerate(reader, start=2)]


def formatar_fracao_arredondada(valor: Fraction, casas: int) -> str:
    """Converte Fraction exata para string com N casas usando formatar_decimal."""
    with localcontext() as ctx:
        ctx.prec = 50
        dec = Decimal(valor.numerator) / Decimal(valor.denominator)
    return formatar_decimal(dec, casas)


def formatar_fracao_truncada(valor: Fraction, casas: int) -> str:
    """Escreve Fraction exata com N casas por truncamento (sem arredondar)."""
    with localcontext() as ctx:
        ctx.prec = 50
        dec = Decimal(valor.numerator) / Decimal(valor.denominator)
    padrao = "0." + "0" * casas if casas > 0 else "0"
    return str(dec.quantize(Decimal(padrao), rounding=ROUND_DOWN))


def calcular_media_exata(postos: Sequence[dict[str, str]], rotulo: str) -> tuple[Fraction, str]:
    """Calcula a média exata de vmda_medido como Fraction e exige decimal finito <= 4 casas."""
    n = len(postos)
    if n == 0:
        raise ValueError(f"Conjunto de postos vazio para {rotulo}")
    soma = sum((Fraction(str(p["vmda_medido"]).strip()) for p in postos), Fraction(0, 1))
    media = soma / Fraction(n, 1)

    escalada = media * 10000
    if escalada.denominator != 1:
        _falha_gate(
            "DECISAO_2_MEDIA_EXATA",
            rotulo,
            "decimal finito com <= 4 casas",
            f"{media.numerator}/{media.denominator} (~{float(media):.8f})",
        )

    dec = Decimal(escalada.numerator) / Decimal(10000)
    return media, f"{dec:.4f}"


def classificar_limiares(
    me_frac: Fraction,
    media_frac: Fraction,
    rotulo_base: str,
    limiares_pct: Sequence[tuple[Fraction, str]] = LIMIARES_PCT,
) -> dict[str, str]:
    """Classifica |ME| <= L% * media em Fraction com guarda de ambiguidade em cada limiar."""
    abs_me = abs(me_frac)
    abs_me_float = float(abs_me)
    resultado: dict[str, str] = {}
    for limiar_pct, col_b in limiares_pct:
        limiar_abs = (limiar_pct / Fraction(100, 1)) * media_frac
        checar_ambiguidade_limiar(
            abs_me_float,
            float(limiar_abs),
            permitir_exato=True,
            rotulo=f"{rotulo_base}/{col_b}",
        )
        resultado[col_b] = "atende" if abs_me <= limiar_abs else "nao_atende"
    return resultado


def calcular_faixa_estabilidade(
    ano_base: str,
    itens: Sequence[dict[str, Any]],
    limiar_referencia_pct: Fraction = LIMIAR_REFERENCIA_PCT,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Calcula o maior intervalo [a, b) que contém limiar_referencia_pct com classificação idêntica."""
    if not itens:
        raise ValueError(f"Sem linhas para calcular faixa em {ano_base}")

    atendem: list[tuple[Fraction, str]] = []
    nao_atendem: list[tuple[Fraction, str]] = []
    for it in itens:
        r_pct: Fraction = it["r_pct"]
        ident: str = f"{it['esquema']}/{it['modelo']}"
        if r_pct <= limiar_referencia_pct:
            atendem.append((r_pct, ident))
        else:
            nao_atendem.append((r_pct, ident))

    if not atendem:
        raise ValueError(f"Faixa indefinida para {ano_base}: nenhuma linha atende a {limiar_referencia_pct}%")
    if not nao_atendem:
        raise ValueError(f"Faixa indefinida para {ano_base}: nenhuma linha reprova a {limiar_referencia_pct}%")

    a_pct, define_inf = max(atendem, key=lambda x: x[0])
    b_pct, define_sup = min(nao_atendem, key=lambda x: x[0])

    if not (a_pct <= limiar_referencia_pct < b_pct):
        raise ValueError(
            f"Intervalo [{a_pct}, {b_pct}) não contém {limiar_referencia_pct} em {ano_base}"
        )

    # Versão a 1 casa arredondada para dentro (aritmética exata em Fraction)
    # inf: menor múltiplo de 0.1 >= a_pct
    k_inf = math.ceil(a_pct * 10)
    inf_1casa = Fraction(k_inf, 10)
    # sup: maior múltiplo de 0.1 estritamente < b_pct
    k_sup = math.ceil(b_pct * 10) - 1
    sup_1casa = Fraction(k_sup, 10)

    if not (a_pct <= inf_1casa <= limiar_referencia_pct <= sup_1casa < b_pct):
        raise ValueError(
            f"Intervalo arredondado para dentro [{inf_1casa}, {sup_1casa}] inválido "
            f"para [{a_pct}, {b_pct}) e referência {limiar_referencia_pct} em {ano_base}"
        )

    linha = {
        "ano_base": ano_base,
        "retransformacao": "media_lognormal",
        "n_linhas": str(len(itens)),
        "limiar_referencia_pct": str(limiar_referencia_pct),
        "limiar_inf_pct": formatar_fracao_truncada(a_pct, 12),
        "limiar_sup_pct": formatar_fracao_truncada(b_pct, 12),
        "inclusao_inf": "fechado",
        "inclusao_sup": "aberto",
        "define_inf": define_inf,
        "define_sup": define_sup,
        "limiar_inf_1casa_pct": formatar_fracao_arredondada(inf_1casa, 1),
        "limiar_sup_1casa_pct": formatar_fracao_arredondada(sup_1casa, 1),
        "nota": "inclui_oficial_nao_se_aplica",
    }
    extremos_exatos = {
        "limiar_inf_pct": {
            "numerador": a_pct.numerator,
            "denominador": a_pct.denominator,
            "define": define_inf,
        },
        "limiar_sup_pct": {
            "numerador": b_pct.numerator,
            "denominador": b_pct.denominator,
            "define": define_sup,
        },
    }
    return linha, extremos_exatos


def _buscar_unico(
    linhas_com_num: Sequence[tuple[int, dict[str, str]]],
    filtro: dict[str, str],
    nome_arquivo: str,
) -> tuple[int, dict[str, str]]:
    """Encontra exatamente uma linha que satisfaz o filtro; erro duro se 0 ou >1."""
    casadas = [
        (num, row)
        for num, row in linhas_com_num
        if all(row.get(k, "").strip() == v for k, v in filtro.items())
    ]
    if len(casadas) != 1:
        _falha_gate(
            "BUSCA_FONTE",
            f"{nome_arquivo} filtro={filtro}",
            "exatamente 1 linha",
            f"{len(casadas)} linhas",
        )
    return casadas[0]


def executar(
    *,
    caminho_benchmark: pathlib.Path = CSV_BENCHMARK,
    caminho_metricas: pathlib.Path = CSV_METRICAS,
    caminho_vies_euclid_exp: pathlib.Path = CSV_VIES_EUCLID_EXP,
    caminho_vies_resumo: pathlib.Path = CSV_VIES_RESUMO,
    caminho_baseline_2024: pathlib.Path = CSV_BASELINE_2024,
    caminho_avaliacao_2025: pathlib.Path = CSV_AVALIACAO_2025,
    caminho_me_tabela2: pathlib.Path = CSV_ME_TABELA2,
    saida_sensibilidade_csv: pathlib.Path = SAIDA_SENSIBILIDADE_CSV,
    saida_sensibilidade_prov: pathlib.Path = SAIDA_SENSIBILIDADE_PROV,
    saida_faixas_csv: pathlib.Path = SAIDA_FAIXAS_CSV,
    saida_faixas_prov: pathlib.Path = SAIDA_FAIXAS_PROV,
) -> dict[str, Any]:
    """Executa recálculo, gates R1–R6 e grava os 4 arquivos de saída."""
    # 1. Conferir SHA-256 de todas as 7 entradas contra seus .prov.json vizinhos
    entradas_cfg: list[tuple[str, pathlib.Path]] = [
        ("kriging_benchmark_justo", caminho_benchmark),
        ("kriging_benchmark_justo_metricas", caminho_metricas),
        ("vies_criterio_b_resumo_euclid_exp", caminho_vies_euclid_exp),
        ("vies_criterio_b_resumo", caminho_vies_resumo),
        ("baseline_media_global", caminho_baseline_2024),
        ("avaliacao_2025_principal_baseline", caminho_avaliacao_2025),
        ("me_tabela2_euclid_exp", caminho_me_tabela2),
    ]
    entradas_prov: dict[str, dict[str, str]] = {}
    for nome_ent, caminho_ent in entradas_cfg:
        if not caminho_ent.exists():
            _falha_gate("ENTRADA_AUSENTE", nome_ent, "arquivo existente", str(caminho_ent))
        sha_ent = conferir_sha256_prov(caminho_ent)
        entradas_prov[nome_ent] = {
            "caminho": caminho_relativo_ao_repo(caminho_ent),
            "sha256": sha_ent,
        }

    # 2. Ler todas as tabelas de entrada com número de linha (1-indexado)
    with open(caminho_benchmark, encoding="utf-8", newline="") as f:
        linhas_bench = list(csv.DictReader(f))
    linhas_metricas = ler_csv_com_linha(caminho_metricas)
    linhas_vies_ee = ler_csv_com_linha(caminho_vies_euclid_exp)
    linhas_vies_orig = ler_csv_com_linha(caminho_vies_resumo)
    linhas_base_2024 = ler_csv_com_linha(caminho_baseline_2024)
    linhas_aval_2025 = ler_csv_com_linha(caminho_avaliacao_2025)
    linhas_tab2 = ler_csv_com_linha(caminho_me_tabela2)

    rel_metricas = caminho_relativo_ao_repo(caminho_metricas)
    rel_vies_ee = caminho_relativo_ao_repo(caminho_vies_euclid_exp)
    rel_vies_orig = caminho_relativo_ao_repo(caminho_vies_resumo)
    rel_base_2024 = caminho_relativo_ao_repo(caminho_baseline_2024)
    rel_aval_2025 = caminho_relativo_ao_repo(caminho_avaliacao_2025)

    # 3. Selecionar postos e recalcular médias exatas + MEs (Decisão 2)
    medias_por_ano: dict[str, tuple[Fraction, str]] = {}
    calculados: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for ano in ANOS_BASE:
        for esq in ESQUEMAS:
            postos = selecionar_postos(linhas_bench, ano, esq, n_esperado_metricas=N_ESPERADOS[ano])
            media_frac, media_str = calcular_media_exata(postos, f"{ano}/{esq}")
            if ano in medias_por_ano:
                if medias_por_ano[ano][0] != media_frac:
                    _falha_gate(
                        "DECISAO_2_MEDIA_ESQUEMAS",
                        f"{ano}/{esq}",
                        medias_por_ano[ano][1],
                        media_str,
                    )
            else:
                medias_por_ano[ano] = (media_frac, media_str)

            medidos = [float(p["vmda_medido"]) for p in postos]
            preds_base = predizer_baseline(postos, esq)

            # oficial (só loocv, retransformacao=nao_se_aplica)
            if esq == "loocv":
                preds_of = [float(p["vmda_oficial"]) for p in postos]
                me_of = metricas_pontuais(preds_of, medidos)["me"]
                calculados[(ano, esq, "oficial", "nao_se_aplica")] = {
                    "n": len(postos),
                    "media_frac": media_frac,
                    "media_str": media_str,
                    "me_float": me_of,
                    "me_str": formatar_decimal(me_of, 2),
                }

            # media_global, rede_exp, euclid_exp nas duas retransformações
            for mod in ("media_global", "rede_exp", "euclid_exp"):
                for ret in RETRANSFORMACOES:
                    if mod == "media_global":
                        preds = [preds_base[str(p["id_posto"])][ret] for p in postos]
                    else:
                        col = f"vmda_{mod}" if ret == "media_lognormal" else f"vmda_{mod}_mediana"
                        preds = [float(p[col]) for p in postos]
                    me_val = metricas_pontuais(preds, medidos)["me"]
                    calculados[(ano, esq, mod, ret)] = {
                        "n": len(postos),
                        "media_frac": media_frac,
                        "media_str": media_str,
                        "me_float": me_val,
                        "me_str": formatar_decimal(me_val, 2),
                    }

    # 4. Gates de reconciliação R1–R6 (Decisão 3)
    gates: dict[str, dict[str, Any]] = {}

    # --- R1: kriging_benchmark_justo_metricas.csv ---
    r1_itens: list[dict[str, Any]] = []
    lastros_metricas: dict[tuple[str, str, str, str], str] = {}
    for ano in ANOS_BASE:
        for esq in ESQUEMAS:
            chaves_r1: list[tuple[str, str]] = [
                ("rede_exp", "media_lognormal"),
                ("euclid_exp", "media_lognormal"),
            ]
            if esq == "loocv":
                chaves_r1.insert(0, ("oficial", "nao_se_aplica"))
            for mod, ret in chaves_r1:
                num_l, row_m = _buscar_unico(
                    linhas_metricas,
                    {
                        "ano_base": ano,
                        "recorte": RECORTE,
                        "esquema": esq,
                        "tipo": TIPO,
                        "bloco_oficial": "todos",
                        "modelo": mod,
                        "comparador": "",
                    },
                    "kriging_benchmark_justo_metricas.csv",
                )
                esperado = row_m["me"].strip()
                obtido = calculados[(ano, esq, mod, ret)]["me_str"]
                if obtido != esperado:
                    _falha_gate("R1", f"{ano}/{esq}/{mod}/{ret} ({rel_metricas}:{num_l})", esperado, obtido)
                lastros_metricas[(ano, esq, mod, ret)] = f"{rel_metricas}:{num_l}"
                r1_itens.append({
                    "chave": f"{ano}/{esq}/{mod}/{ret}",
                    "fonte": f"{rel_metricas}:{num_l}",
                    "esperado": esperado,
                    "obtido": obtido,
                    "aprovado": True,
                })
    gates["R1"] = {"aprovado": True, "n_itens": len(r1_itens), "itens": r1_itens}

    # --- R2: vies_criterio_b_resumo_euclid_exp.csv ---
    r2_itens: list[dict[str, Any]] = []
    ics_vies_ee: dict[tuple[str, str, str, str, str], tuple[str, str, str]] = {}
    lastros_vies_ee_me: dict[tuple[str, str, str, str], str] = {}
    for ano in ANOS_BASE:
        for esq in ESQUEMAS:
            for mod in ("rede_exp", "euclid_exp"):
                for ret in RETRANSFORMACOES:
                    calc = calculados[(ano, esq, mod, ret)]
                    me_frac = Fraction(calc["me_str"])
                    me_rel_recalc_str = formatar_fracao_arredondada(me_frac / calc["media_frac"], 4)
                    for unid in ("corredor", "posto"):
                        num_l, row_v = _buscar_unico(
                            linhas_vies_ee,
                            {
                                "ano_base": ano,
                                "recorte": RECORTE,
                                "esquema": esq,
                                "retransformacao": ret,
                                "modelo": mod,
                                "unidade_reamostragem": unid,
                            },
                            "vies_criterio_b_resumo_euclid_exp.csv",
                        )
                        me_pub = row_v["me"].strip()
                        if calc["me_str"] != me_pub:
                            _falha_gate(
                                "R2_ME",
                                f"{ano}/{esq}/{mod}/{ret}/{unid} ({rel_vies_ee}:{num_l})",
                                me_pub,
                                calc["me_str"],
                            )
                        me_rel_pub = row_v["me_relativo"].strip()
                        diff_u4 = abs(Decimal(me_rel_recalc_str) - Decimal(me_rel_pub)) * Decimal(10000)
                        if diff_u4 > Decimal(1):
                            _falha_gate(
                                "R2_ME_RELATIVO",
                                f"{ano}/{esq}/{mod}/{ret}/{unid} ({rel_vies_ee}:{num_l})",
                                f"{me_rel_pub} (±0.0001)",
                                me_rel_recalc_str,
                            )
                        ics_vies_ee[(ano, esq, mod, ret, unid)] = (
                            row_v["ic_inf_me"].strip(),
                            row_v["ic_sup_me"].strip(),
                            f"{rel_vies_ee}:{num_l}",
                        )
                        if unid == "corredor":
                            lastros_vies_ee_me[(ano, esq, mod, ret)] = f"{rel_vies_ee}:{num_l}"
                        r2_itens.append({
                            "chave": f"{ano}/{esq}/{mod}/{ret}/{unid}",
                            "fonte": f"{rel_vies_ee}:{num_l}",
                            "me_esperado": me_pub,
                            "me_obtido": calc["me_str"],
                            "me_relativo_esperado": me_rel_pub,
                            "me_relativo_obtido": me_rel_recalc_str,
                            "aprovado": True,
                        })
    gates["R2"] = {"aprovado": True, "n_itens": len(r2_itens), "itens": r2_itens}

    # --- R3: me_tabela2_euclid_exp.csv ---
    r3_itens: list[dict[str, Any]] = []
    rel_tab2 = caminho_relativo_ao_repo(caminho_me_tabela2)
    for num_l, row_t in linhas_tab2:
        chave = (
            row_t["ano_base"].strip(),
            row_t["esquema"].strip(),
            row_t["modelo"].strip(),
            row_t["retransformacao"].strip(),
        )
        if chave not in calculados:
            continue
        esperado = row_t["me_publicado"].strip()
        obtido = calculados[chave]["me_str"]
        if obtido != esperado:
            _falha_gate("R3", f"{'/'.join(chave)} ({rel_tab2}:{num_l})", esperado, obtido)
        r3_itens.append({
            "chave": "/".join(chave),
            "fonte": f"{rel_tab2}:{num_l}",
            "esperado": esperado,
            "obtido": obtido,
            "aprovado": True,
        })
    gates["R3"] = {"aprovado": True, "n_itens": len(r3_itens), "itens": r3_itens}

    # --- R4: media_global 2024 em baseline_media_global.csv e vies_criterio_b_resumo.csv ---
    r4_itens: list[dict[str, Any]] = []
    lastros_base_2024: dict[tuple[str, str], str] = {}
    ics_corredor_mg_2024: dict[tuple[str, str], tuple[str, str, str]] = {}
    for esq in ESQUEMAS:
        for ret in RETRANSFORMACOES:
            obtido = calculados[("2024", esq, "media_global", ret)]["me_str"]

            num_b, row_b = _buscar_unico(
                linhas_base_2024,
                {
                    "ano_base": "2024",
                    "recorte": RECORTE,
                    "esquema": esq,
                    "retransformacao": ret,
                    "modelo": "media_global",
                    "comparador": "",
                    "metrica": "me",
                },
                "baseline_media_global.csv",
            )
            esp_b = row_b["valor"].strip()
            if obtido != esp_b:
                _falha_gate("R4_BASELINE", f"2024/{esq}/media_global/{ret} ({rel_base_2024}:{num_b})", esp_b, obtido)
            lastros_base_2024[(esq, ret)] = f"{rel_base_2024}:{num_b}"
            r4_itens.append({
                "chave": f"2024/{esq}/media_global/{ret}",
                "fonte": f"{rel_base_2024}:{num_b}",
                "esperado": esp_b,
                "obtido": obtido,
                "aprovado": True,
            })

            num_v, row_v = _buscar_unico(
                linhas_vies_orig,
                {
                    "ano_base": "2024",
                    "recorte": RECORTE,
                    "esquema": esq,
                    "retransformacao": ret,
                    "modelo": "media_global",
                },
                "vies_criterio_b_resumo.csv",
            )
            esp_v = row_v["me"].strip()
            if obtido != esp_v:
                _falha_gate("R4_VIES", f"2024/{esq}/media_global/{ret} ({rel_vies_orig}:{num_v})", esp_v, obtido)
            ics_corredor_mg_2024[(esq, ret)] = (
                row_v["ic_inf_me"].strip(),
                row_v["ic_sup_me"].strip(),
                f"{rel_vies_orig}:{num_v}",
            )
            r4_itens.append({
                "chave": f"2024/{esq}/media_global/{ret}",
                "fonte": f"{rel_vies_orig}:{num_v}",
                "esperado": esp_v,
                "obtido": obtido,
                "aprovado": True,
            })
    gates["R4"] = {"aprovado": True, "n_itens": len(r4_itens), "itens": r4_itens}

    # --- R5: media_global e rede_exp 2025_nt em avaliacao_2025_principal_baseline.csv ---
    r5_itens: list[dict[str, Any]] = []
    lastros_aval_2025: dict[tuple[str, str, str], str] = {}
    for esq in ESQUEMAS:
        for mod in ("media_global", "rede_exp"):
            for ret in RETRANSFORMACOES:
                num_a, row_a = _buscar_unico(
                    linhas_aval_2025,
                    {
                        "ano_base": "2025_nt",
                        "recorte": RECORTE,
                        "esquema": esq,
                        "retransformacao": ret,
                        "modelo": mod,
                    },
                    "avaliacao_2025_principal_baseline.csv",
                )
                esperado = row_a["me"].strip()
                obtido = calculados[("2025_nt", esq, mod, ret)]["me_str"]
                if obtido != esperado:
                    _falha_gate("R5", f"2025_nt/{esq}/{mod}/{ret} ({rel_aval_2025}:{num_a})", esperado, obtido)
                lastros_aval_2025[(esq, mod, ret)] = f"{rel_aval_2025}:{num_a}"
                r5_itens.append({
                    "chave": f"2025_nt/{esq}/{mod}/{ret}",
                    "fonte": f"{rel_aval_2025}:{num_a}",
                    "esperado": esperado,
                    "obtido": obtido,
                    "aprovado": True,
                })
    gates["R5"] = {"aprovado": True, "n_itens": len(r5_itens), "itens": r5_itens}

    # --- R6: media_vmda_medido publicada difere da exata por <= 0,005 (em Fraction, nunca float) ---
    r6_itens: list[dict[str, Any]] = []
    tol_media = Fraction(5, 1000)
    fontes_media: list[tuple[str, str, list[tuple[int, dict[str, str]]]]] = [
        ("vies_criterio_b_resumo_euclid_exp", rel_vies_ee, linhas_vies_ee),
        ("vies_criterio_b_resumo", rel_vies_orig, linhas_vies_orig),
        ("avaliacao_2025_principal_baseline", rel_aval_2025, linhas_aval_2025),
    ]
    publicadas_por_ano: dict[str, dict[str, set[str]]] = {"2024": {}, "2025_nt": {}}
    for nome_fonte, rel_fonte, rows_fonte in fontes_media:
        for num_l, row_f in rows_fonte:
            ano_r = row_f.get("ano_base", "").strip()
            rec_r = row_f.get("recorte", "").strip()
            if ano_r not in medias_por_ano or rec_r != RECORTE:
                continue
            pub_str = row_f.get("media_vmda_medido", "").strip()
            if not pub_str:
                continue
            media_exata_frac, media_exata_str = medias_por_ano[ano_r]
            diff = abs(Fraction(pub_str) - media_exata_frac)
            if diff > tol_media:
                _falha_gate(
                    "R6",
                    f"{ano_r} ({rel_fonte}:{num_l})",
                    f"|pub - {media_exata_str}| <= 0.005",
                    f"pub={pub_str}, diff={float(diff):.6f}",
                )
            publicadas_por_ano[ano_r].setdefault(rel_fonte, set()).add(pub_str)

    for ano in ANOS_BASE:
        media_exata_frac, media_exata_str = medias_por_ano[ano]
        for rel_fonte, valores in sorted(publicadas_por_ano[ano].items()):
            for pub_str in sorted(valores):
                diff = abs(Fraction(pub_str) - media_exata_frac)
                r6_itens.append({
                    "ano_base": ano,
                    "fonte": rel_fonte,
                    "esperado_exata": media_exata_str,
                    "obtido_publicada": pub_str,
                    "diferenca_exata": str(Decimal(diff.numerator) / Decimal(diff.denominator)),
                    "aprovado": True,
                })
    gates["R6"] = {"aprovado": True, "n_itens": len(r6_itens), "itens": r6_itens}

    # 5. Montar as 26 linhas da Saída 1 (Decisão 4)
    linhas_sensibilidade: list[dict[str, str]] = []
    itens_faixa_por_ano: dict[str, list[dict[str, Any]]] = {"2024": [], "2025_nt": []}

    for ano in ANOS_BASE:
        for esq in ESQUEMAS:
            for mod in MODELOS:
                if mod == "oficial":
                    if esq != "loocv":
                        continue
                    rets_mod: Sequence[str] = ("nao_se_aplica",)
                else:
                    rets_mod = RETRANSFORMACOES

                for ret in rets_mod:
                    calc = calculados[(ano, esq, mod, ret)]
                    media_frac: Fraction = calc["media_frac"]
                    media_str: str = calc["media_str"]
                    me_str: str = calc["me_str"]
                    me_frac = Fraction(me_str)

                    me_rel_pct_frac = Fraction(100, 1) * me_frac / media_frac
                    limiar_min_ponto_frac = abs(me_rel_pct_frac)
                    multiplo_frac = abs(me_frac) / ((LIMIAR_REFERENCIA_PCT / Fraction(100, 1)) * media_frac)

                    # Lastro do ME (fonte primária daquele ME)
                    if mod == "oficial":
                        lastro_me = lastros_metricas[(ano, esq, mod, ret)]
                    elif mod in ("rede_exp", "euclid_exp") and ret == "media_lognormal":
                        lastro_me = lastros_metricas[(ano, esq, mod, ret)]
                    elif mod in ("rede_exp", "euclid_exp") and ret == "mediana":
                        lastro_me = lastros_vies_ee_me[(ano, esq, mod, ret)]
                    elif mod == "media_global" and ano == "2024":
                        lastro_me = lastros_base_2024[(esq, ret)]
                    elif mod == "media_global" and ano == "2025_nt":
                        lastro_me = lastros_aval_2025[(esq, mod, ret)]
                    else:
                        raise AssertionError(f"Combinação inesperada: {ano}/{esq}/{mod}/{ret}")

                    # ICs já publicados (só copiar; ausente fica vazio + nota)
                    notas: list[str] = []
                    ic_inf_posto = ic_sup_posto = lim_ic_posto = lastro_ic_posto = ""
                    ic_inf_corr = ic_sup_corr = lim_ic_corr = lastro_ic_corr = ""

                    if mod in ("rede_exp", "euclid_exp"):
                        ic_inf_posto, ic_sup_posto, lastro_ic_posto = ics_vies_ee[(ano, esq, mod, ret, "posto")]
                        max_abs_p = max(abs(Fraction(ic_inf_posto)), abs(Fraction(ic_sup_posto)))
                        lim_ic_posto = formatar_fracao_arredondada(Fraction(100, 1) * max_abs_p / media_frac, 4)

                        ic_inf_corr, ic_sup_corr, lastro_ic_corr = ics_vies_ee[(ano, esq, mod, ret, "corredor")]
                        max_abs_c = max(abs(Fraction(ic_inf_corr)), abs(Fraction(ic_sup_corr)))
                        lim_ic_corr = formatar_fracao_arredondada(Fraction(100, 1) * max_abs_c / media_frac, 4)
                    elif mod == "media_global" and ano == "2024":
                        notas.append("ic_posto_nao_publicado")
                        ic_inf_corr, ic_sup_corr, lastro_ic_corr = ics_corredor_mg_2024[(esq, ret)]
                        max_abs_c = max(abs(Fraction(ic_inf_corr)), abs(Fraction(ic_sup_corr)))
                        lim_ic_corr = formatar_fracao_arredondada(Fraction(100, 1) * max_abs_c / media_frac, 4)
                    else:
                        notas.append("ic_posto_nao_publicado")
                        notas.append("ic_corredor_nao_publicado")

                    if ano == "2025_nt" and (ic_inf_posto or ic_inf_corr):
                        notas.append("ic_2025_semente_20261021")
                    if mod == "oficial":
                        notas.append("oficial_sem_validacao_cruzada")

                    classes_b = classificar_limiares(
                        me_frac,
                        media_frac,
                        rotulo_base=f"{ano}/{esq}/{mod}/{ret}",
                    )

                    linha = {
                        "ano_base": ano,
                        "recorte": RECORTE,
                        "esquema": esq,
                        "modelo": mod,
                        "retransformacao": ret,
                        "n": str(calc["n"]),
                        "media_vmda_medido": media_str,
                        "me": me_str,
                        "me_relativo_pct": formatar_fracao_arredondada(me_rel_pct_frac, 4),
                        "limiar_min_ponto_pct": formatar_fracao_arredondada(limiar_min_ponto_frac, 4),
                        "limiar_referencia_pct": str(LIMIAR_REFERENCIA_PCT),
                        "multiplo_limiar_referencia": formatar_fracao_arredondada(multiplo_frac, 4),
                        "ic_inf_me_posto": ic_inf_posto,
                        "ic_sup_me_posto": ic_sup_posto,
                        "limiar_min_ic_posto_pct": lim_ic_posto,
                        "ic_inf_me_corredor": ic_inf_corr,
                        "ic_sup_me_corredor": ic_sup_corr,
                        "limiar_min_ic_corredor_pct": lim_ic_corr,
                        **classes_b,
                        "lastro_me": lastro_me,
                        "lastro_ic_posto": lastro_ic_posto,
                        "lastro_ic_corredor": lastro_ic_corr,
                        "adotado": ADOTADO,
                        "nota": ";".join(notas),
                    }
                    linhas_sensibilidade.append(linha)

                    if ret in ("media_lognormal", "nao_se_aplica"):
                        itens_faixa_por_ano[ano].append({
                            "esquema": esq,
                            "modelo": mod,
                            "retransformacao": ret,
                            "r_pct": limiar_min_ponto_frac,
                        })

    if len(linhas_sensibilidade) != 26:
        raise ValueError(f"Esperadas 26 linhas na Saída 1, obtido {len(linhas_sensibilidade)}")

    # 6. Montar as 2 linhas da Saída 2 (Decisão 5)
    linhas_faixas: list[dict[str, str]] = []
    extremos_exatos_prov: dict[str, dict[str, Any]] = {}
    for ano in ANOS_BASE:
        linha_f, ext_f = calcular_faixa_estabilidade(ano, itens_faixa_por_ano[ano])
        linhas_faixas.append(linha_f)
        extremos_exatos_prov[ano] = ext_f

    if len(linhas_faixas) != 2:
        raise ValueError(f"Esperadas 2 linhas na Saída 2, obtido {len(linhas_faixas)}")

    # 7. Gravar CSVs atomicamente
    for caminho_csv, colunas, linhas in (
        (saida_sensibilidade_csv, COLUNAS_SENSIBILIDADE, linhas_sensibilidade),
        (saida_faixas_csv, COLUNAS_FAIXAS, linhas_faixas),
    ):
        caminho_csv.parent.mkdir(parents=True, exist_ok=True)
        tmp_csv = caminho_csv.with_suffix(".tmp.csv")
        with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=colunas, lineterminator="\n")
            writer.writeheader()
            writer.writerows(linhas)
        tmp_csv.replace(caminho_csv)

    sha_sens = calcular_sha256(saida_sensibilidade_csv)
    sha_faixas = calcular_sha256(saida_faixas_csv)
    commit = obter_git_commit(ROOT)

    # Metadados de média amostral para o prov (Decisão 3 R6 e Decisão 6)
    media_vmda_prov: dict[str, Any] = {}
    for ano in ANOS_BASE:
        m_frac, m_str = medias_por_ano[ano]
        media_vmda_prov[ano] = {
            "exata": m_str.rstrip("0").rstrip(".") if "." in m_str else m_str,
            "exata_4casas": m_str,
            "numerador": m_frac.numerator,
            "denominador": m_frac.denominator,
            "publicadas": {
                rel_f: sorted(vals) for rel_f, vals in sorted(publicadas_por_ano[ano].items())
            },
        }

    constantes_base = {
        "recorte": RECORTE,
        "tipo": TIPO,
        "limiares_pct": [float(lim) if lim.denominator != 1 else int(lim) for lim, _ in LIMIARES_PCT],
        "limiar_referencia_pct": int(LIMIAR_REFERENCIA_PCT),
        "n_esperados": dict(N_ESPERADOS),
        "adotado": ADOTADO,
    }

    prov_sens = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_sensibilidade_prov, sha_sens),
        "commit": commit,
        "entradas": entradas_prov,
        "constantes": constantes_base,
        "media_vmda_medido": media_vmda_prov,
        "gates": gates,
        "csv_sha256": sha_sens,
        "sha256": sha_sens,
        "linhas": len(linhas_sensibilidade),
        "ressalva": RESSALVA,
    }

    prov_faixas = {
        "script": SCRIPT,
        "gerado_em": _timestamp_reaproveitado(saida_faixas_prov, sha_faixas),
        "commit": commit,
        "entradas": entradas_prov,
        "constantes": {
            **constantes_base,
            "retransformacoes_incluidas_faixa": ["media_lognormal", "nao_se_aplica"],
        },
        "media_vmda_medido": media_vmda_prov,
        "extremos_exatos": extremos_exatos_prov,
        "gates": gates,
        "csv_sha256": sha_faixas,
        "sha256": sha_faixas,
        "linhas": len(linhas_faixas),
        "ressalva": RESSALVA,
    }

    for caminho_prov, dados_prov in (
        (saida_sensibilidade_prov, prov_sens),
        (saida_faixas_prov, prov_faixas),
    ):
        tmp_prov = caminho_prov.with_suffix(".tmp.json")
        tmp_prov.write_text(
            json.dumps(dados_prov, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_prov.replace(caminho_prov)

    return {
        "sensibilidade_csv": saida_sensibilidade_csv,
        "sensibilidade_prov": saida_sensibilidade_prov,
        "sensibilidade_sha256": sha_sens,
        "sensibilidade_linhas": len(linhas_sensibilidade),
        "faixas_csv": saida_faixas_csv,
        "faixas_prov": saida_faixas_prov,
        "faixas_sha256": sha_faixas,
        "faixas_linhas": len(linhas_faixas),
    }


def main() -> int:
    """Ponto de entrada CLI: grava os 4 arquivos de saída."""
    res = executar()
    print(
        f"[OK] Gerado {caminho_relativo_ao_repo(res['sensibilidade_csv'])} "
        f"({res['sensibilidade_linhas']} linhas, sha256={res['sensibilidade_sha256'][:12]}...)"
    )
    print(
        f"[OK] Gerado {caminho_relativo_ao_repo(res['faixas_csv'])} "
        f"({res['faixas_linhas']} linhas, sha256={res['faixas_sha256'][:12]}...)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
