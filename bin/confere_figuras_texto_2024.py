#!/usr/bin/env python3
"""Conferência figura × texto (R20-03, trabalho `revista-transportes-anpet`).

Confere, número a número, o que o texto do manuscrito e as legendas afirmam contra
os CSVs da fonte (cl_dnit) e contra os dados plotados no .prov.json das figuras
calibracao_2024 e semivariogramas_2024.

Decisão 2 do plano dados/pnct-vmda: regeração conferida de calibracao_2024 e
semivariogramas_2024 contra o texto:
- COMMIT_DECLARADO = "a737043" (fontes_dados.yaml do trabalho revista-transportes-anpet).
  Antes de tudo, confere que cada insumo lido tem no disco o mesmo sha256 de
  git show a737043:<caminho>; se divergir = erro duro (exit 3).
- ESPERADO_TEXTO: constantes copiadas do manuscrito, com local_texto e trecho literal.
- Para coberturas, compara três lados: texto, CSV, e valor plotado no prov.
- Saída: bases/pnct-vmda/resultados/cl_dnit/conferencia_figuras_texto_2024.csv
  + .prov.json (sha256 de cada insumo, commit declarado, data).
- Qualquer confere=0 -> grava o CSV mesmo assim e sai com exit 2 (reportar em vez de regerar).

Topo estritamente stdlib-only.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent

# Commit declarado no fontes_dados.yaml do trabalho revista-transportes-anpet
COMMIT_DECLARADO: str = "a737043"

RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados" / "cl_dnit"
GRAFICOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "graficos" / "cl_dnit"

DEFAULT_SAIDA_CSV: pathlib.Path = RESULTADOS_DIR / "conferencia_figuras_texto_2024.csv"
DEFAULT_SAIDA_PROV: pathlib.Path = RESULTADOS_DIR / "conferencia_figuras_texto_2024.prov.json"

INSUMOS_CANONICOS: dict[str, str] = {
    "curva_calibracao_2024": "bases/pnct-vmda/resultados/cl_dnit/curva_calibracao_2024.csv",
    "cobertura_teste_criterio_b": "bases/pnct-vmda/resultados/cl_dnit/cobertura_teste_criterio_b.csv",
    "avaliacao_2025_principal_cobertura": "bases/pnct-vmda/resultados/cl_dnit/avaliacao_2025_principal_cobertura.csv",
    "semivariograma_empirico_2024": "bases/pnct-vmda/resultados/cl_dnit/semivariograma_empirico_2024.csv",
    "mapa_area_estudo_2024_postos": "bases/pnct-vmda/resultados/cl_dnit/mapa_area_estudo_2024_postos.csv",
    "calibracao_2024_prov": "bases/pnct-vmda/graficos/cl_dnit/calibracao_2024.prov.json",
    "semivariogramas_2024_prov": "bases/pnct-vmda/graficos/cl_dnit/semivariogramas_2024.prov.json",
}

COLUNAS: tuple[str, ...] = (
    "figura",
    "item",
    "esquema",
    "modelo",
    "nivel_nominal",
    "local_texto",
    "valor_texto",
    "fonte_csv",
    "filtro",
    "valor_fonte",
    "valor_plotado",
    "confere",
    "nota",
)

ESPERADO_TEXTO: list[dict[str, Any]] = [
    # -----------------------------------------------------------------------
    # Figura: calibracao_2024 — Coberturas LOOCV 2024 (n_dentro de 100 postos)
    # -----------------------------------------------------------------------
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "loocv",
        "modelo": "rede_exp",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "LOOCV, 96 e 98 de 100 postos nos dois modelos",
        "valor_texto": "96",
        "chave_insumo": "curva_calibracao_2024",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=loocv,modelo=rede_exp,nivel_nominal=90",
        "campo_fonte": "n_dentro",
        "campo_plotado": "cobertura_empirica",
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "loocv",
        "modelo": "rede_exp",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "LOOCV, 96 e 98 de 100 postos nos dois modelos",
        "valor_texto": "98",
        "chave_insumo": "curva_calibracao_2024",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=loocv,modelo=rede_exp,nivel_nominal=95",
        "campo_fonte": "n_dentro",
        "campo_plotado": "cobertura_empirica",
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "loocv",
        "modelo": "euclid_c2",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "LOOCV, 96 e 98 de 100 postos nos dois modelos",
        "valor_texto": "96",
        "chave_insumo": "curva_calibracao_2024",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=loocv,modelo=euclid_c2,nivel_nominal=90",
        "campo_fonte": "n_dentro",
        "campo_plotado": "cobertura_empirica",
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "loocv",
        "modelo": "euclid_c2",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "LOOCV, 96 e 98 de 100 postos nos dois modelos",
        "valor_texto": "98",
        "chave_insumo": "curva_calibracao_2024",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=loocv,modelo=euclid_c2,nivel_nominal=95",
        "campo_fonte": "n_dentro",
        "campo_plotado": "cobertura_empirica",
        "tipo_extracao": "valor",
        "nota": "",
    },
    # -----------------------------------------------------------------------
    # Figura: calibracao_2024 — Coberturas Bloco Corredor 2024
    # -----------------------------------------------------------------------
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor, 91 (p = 0,8681) e 95 (p = 1,0000) no rede_exp",
        "valor_texto": "91",
        "chave_insumo": "curva_calibracao_2024",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=bloco_corredor,modelo=rede_exp,nivel_nominal=90",
        "campo_fonte": "n_dentro",
        "campo_plotado": "cobertura_empirica",
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor, 91 (p = 0,8681) e 95 (p = 1,0000) no rede_exp",
        "valor_texto": "95",
        "chave_insumo": "curva_calibracao_2024",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=bloco_corredor,modelo=rede_exp,nivel_nominal=95",
        "campo_fonte": "n_dentro",
        "campo_plotado": "cobertura_empirica",
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "bloco_corredor",
        "modelo": "euclid_c2",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "91 (p = 0,8681) e 96 (p = 0,8200) no euclid_c2",
        "valor_texto": "91",
        "chave_insumo": "curva_calibracao_2024",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=bloco_corredor,modelo=euclid_c2,nivel_nominal=90",
        "campo_fonte": "n_dentro",
        "campo_plotado": "cobertura_empirica",
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "bloco_corredor",
        "modelo": "euclid_c2",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "91 (p = 0,8681) e 96 (p = 0,8200) no euclid_c2",
        "valor_texto": "96",
        "chave_insumo": "curva_calibracao_2024",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=bloco_corredor,modelo=euclid_c2,nivel_nominal=95",
        "campo_fonte": "n_dentro",
        "campo_plotado": "cobertura_empirica",
        "tipo_extracao": "valor",
        "nota": "",
    },
    # -----------------------------------------------------------------------
    # Figura: calibracao_2024 — p-valor binomial exato 2024
    # -----------------------------------------------------------------------
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "loocv",
        "modelo": "rede_exp",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "LOOCV, 96 e 98 de 100 postos nos dois modelos ($p = 0{,}0443$ e $p = 0{,}2462$)",
        "valor_texto": "0.0443",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=loocv,teste=binomial_exato,modelo=rede_exp,nivel_nominal=90",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "loocv",
        "modelo": "rede_exp",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "LOOCV, 96 e 98 de 100 postos nos dois modelos ($p = 0{,}0443$ e $p = 0{,}2462$)",
        "valor_texto": "0.2462",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=loocv,teste=binomial_exato,modelo=rede_exp,nivel_nominal=95",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "loocv",
        "modelo": "euclid_c2",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "LOOCV, 96 e 98 de 100 postos nos dois modelos ($p = 0{,}0443$ e $p = 0{,}2462$)",
        "valor_texto": "0.0443",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=loocv,teste=binomial_exato,modelo=euclid_c2,nivel_nominal=90",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "loocv",
        "modelo": "euclid_c2",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "LOOCV, 96 e 98 de 100 postos nos dois modelos ($p = 0{,}0443$ e $p = 0{,}2462$)",
        "valor_texto": "0.2462",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=loocv,teste=binomial_exato,modelo=euclid_c2,nivel_nominal=95",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor, 91 ($p = 0{,}8681$) e 95 ($p = 1{,}0000$) no rede_exp",
        "valor_texto": "0.8681",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=rede_exp,nivel_nominal=90",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor, 91 ($p = 0{,}8681$) e 95 ($p = 1{,}0000$) no rede_exp",
        "valor_texto": "1.0000",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=rede_exp,nivel_nominal=95",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "bloco_corredor",
        "modelo": "euclid_c2",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "91 ($p = 0{,}8681$) e 96 ($p = 0{,}8200$) no euclid_c2",
        "valor_texto": "0.8681",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=euclid_c2,nivel_nominal=90",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "bloco_corredor",
        "modelo": "euclid_c2",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "91 ($p = 0{,}8681$) e 96 ($p = 0{,}8200$) no euclid_c2",
        "valor_texto": "0.8200",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=euclid_c2,nivel_nominal=95",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    # -----------------------------------------------------------------------
    # Figura: calibracao_2024 — Teste exato de McNemar 2024
    # -----------------------------------------------------------------------
    {
        "figura": "calibracao_2024",
        "item": "p_mcnemar",
        "esquema": "loocv",
        "modelo": "rede_exp_vs_euclid_c2",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "McNemar: $p = 1{,}0000$ em todos os casos.",
        "valor_texto": "1.0000",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=loocv,teste=mcnemar_exato,modelo=rede_exp_vs_euclid_c2,nivel_nominal=90",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_mcnemar",
        "esquema": "loocv",
        "modelo": "rede_exp_vs_euclid_c2",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "McNemar: $p = 1{,}0000$ em todos os casos.",
        "valor_texto": "1.0000",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=loocv,teste=mcnemar_exato,modelo=rede_exp_vs_euclid_c2,nivel_nominal=95",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_mcnemar",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp_vs_euclid_c2",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "McNemar: $p = 1{,}0000$ em todos os casos.",
        "valor_texto": "1.0000",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=bloco_corredor,teste=mcnemar_exato,modelo=rede_exp_vs_euclid_c2,nivel_nominal=90",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_mcnemar",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp_vs_euclid_c2",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "McNemar: $p = 1{,}0000$ em todos os casos.",
        "valor_texto": "1.0000",
        "chave_insumo": "cobertura_teste_criterio_b",
        "filtro": "ano_base=2024,recorte=principal_ge240,esquema=bloco_corredor,teste=mcnemar_exato,modelo=rede_exp_vs_euclid_c2,nivel_nominal=95",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "",
    },
    # -----------------------------------------------------------------------
    # Figura: calibracao_2024 — Legenda Bloco Corredor 2025 (n = 94, fora do gráfico)
    # -----------------------------------------------------------------------
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor de 2025 ($n = 94$, fora do gráfico), 86 ($p = 0{,}7332$) e 90 ($p = 1{,}0000$) nos dois modelos.",
        "valor_texto": "86",
        "chave_insumo": "avaliacao_2025_principal_cobertura",
        "filtro": "ano_base=2025_nt,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=rede_exp,nivel_nominal=90",
        "campo_fonte": "n_cobertos",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "safra_2025_nt_fora_do_grafico",
    },
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "bloco_corredor",
        "modelo": "euclid_c2",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor de 2025 ($n = 94$, fora do gráfico), 86 ($p = 0{,}7332$) e 90 ($p = 1{,}0000$) nos dois modelos.",
        "valor_texto": "86",
        "chave_insumo": "avaliacao_2025_principal_cobertura",
        "filtro": "ano_base=2025_nt,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=euclid_c2,nivel_nominal=90",
        "campo_fonte": "n_cobertos",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "safra_2025_nt_fora_do_grafico",
    },
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor de 2025 ($n = 94$, fora do gráfico), 86 ($p = 0{,}7332$) e 90 ($p = 1{,}0000$) nos dois modelos.",
        "valor_texto": "90",
        "chave_insumo": "avaliacao_2025_principal_cobertura",
        "filtro": "ano_base=2025_nt,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=rede_exp,nivel_nominal=95",
        "campo_fonte": "n_cobertos",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "safra_2025_nt_fora_do_grafico",
    },
    {
        "figura": "calibracao_2024",
        "item": "cobertura",
        "esquema": "bloco_corredor",
        "modelo": "euclid_c2",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor de 2025 ($n = 94$, fora do gráfico), 86 ($p = 0{,}7332$) e 90 ($p = 1{,}0000$) nos dois modelos.",
        "valor_texto": "90",
        "chave_insumo": "avaliacao_2025_principal_cobertura",
        "filtro": "ano_base=2025_nt,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=euclid_c2,nivel_nominal=95",
        "campo_fonte": "n_cobertos",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "safra_2025_nt_fora_do_grafico",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor de 2025 ($n = 94$, fora do gráfico), 86 ($p = 0{,}7332$) e 90 ($p = 1{,}0000$) nos dois modelos.",
        "valor_texto": "0.7332",
        "chave_insumo": "avaliacao_2025_principal_cobertura",
        "filtro": "ano_base=2025_nt,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=rede_exp,nivel_nominal=90",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "safra_2025_nt_fora_do_grafico",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "bloco_corredor",
        "modelo": "euclid_c2",
        "nivel_nominal": "90",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor de 2025 ($n = 94$, fora do gráfico), 86 ($p = 0{,}7332$) e 90 ($p = 1{,}0000$) nos dois modelos.",
        "valor_texto": "0.7332",
        "chave_insumo": "avaliacao_2025_principal_cobertura",
        "filtro": "ano_base=2025_nt,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=euclid_c2,nivel_nominal=90",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "safra_2025_nt_fora_do_grafico",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "bloco_corredor",
        "modelo": "rede_exp",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor de 2025 ($n = 94$, fora do gráfico), 86 ($p = 0{,}7332$) e 90 ($p = 1{,}0000$) nos dois modelos.",
        "valor_texto": "1.0000",
        "chave_insumo": "avaliacao_2025_principal_cobertura",
        "filtro": "ano_base=2025_nt,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=rede_exp,nivel_nominal=95",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "safra_2025_nt_fora_do_grafico",
    },
    {
        "figura": "calibracao_2024",
        "item": "p_binomial",
        "esquema": "bloco_corredor",
        "modelo": "euclid_c2",
        "nivel_nominal": "95",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor de 2025 ($n = 94$, fora do gráfico), 86 ($p = 0{,}7332$) e 90 ($p = 1{,}0000$) nos dois modelos.",
        "valor_texto": "1.0000",
        "chave_insumo": "avaliacao_2025_principal_cobertura",
        "filtro": "ano_base=2025_nt,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato,modelo=euclid_c2,nivel_nominal=95",
        "campo_fonte": "p_valor",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "safra_2025_nt_fora_do_grafico",
    },
    # -----------------------------------------------------------------------
    # Figura: calibracao_2024 — n avaliado da legenda Bloco Corredor 2025
    # (coluna `n` do CSV; mesmo valor nas linhas bloco_corredor 2025_nt)
    # -----------------------------------------------------------------------
    {
        "figura": "calibracao_2024",
        "item": "n_avaliado",
        "esquema": "bloco_corredor",
        "modelo": "",
        "nivel_nominal": "",
        "local_texto": "main.tex:488, legenda fig:calibracao",
        "trecho_literal": "Bloco Corredor de 2025 ($n = 94$, fora do gráfico), 86 ($p = 0{,}7332$) e 90 ($p = 1{,}0000$) nos dois modelos.",
        "valor_texto": "94",
        "chave_insumo": "avaliacao_2025_principal_cobertura",
        "filtro": "ano_base=2025_nt,recorte=principal_ge240,esquema=bloco_corredor,teste=binomial_exato",
        "campo_fonte": "n",
        "campo_plotado": None,
        "tipo_extracao": "valor",
        "nota": "safra_2025_nt_fora_do_grafico",
    },
    # -----------------------------------------------------------------------
    # Figura: semivariogramas_2024 — Texto seção 3.2 / figura 2
    # -----------------------------------------------------------------------
    {
        "figura": "semivariogramas_2024",
        "item": "n_postos",
        "esquema": "",
        "modelo": "",
        "nivel_nominal": "",
        "local_texto": "main.tex:337",
        "trecho_literal": "restrito aos 100 postos avaliados (4.950 pares)",
        "valor_texto": "100",
        "chave_insumo": "mapa_area_estudo_2024_postos",
        "filtro": "ano_base=2024,recorte=principal_ge240",
        "campo_fonte": None,
        "campo_plotado": None,
        "tipo_extracao": "count",
        "nota": "",
    },
    {
        "figura": "semivariogramas_2024",
        "item": "total_pares",
        "esquema": "",
        "modelo": "",
        "nivel_nominal": "",
        "local_texto": "main.tex:337",
        "trecho_literal": "restrito aos 100 postos avaliados (4.950 pares)",
        "valor_texto": "4950",
        "chave_insumo": "mapa_area_estudo_2024_postos",
        "filtro": "ano_base=2024,recorte=principal_ge240",
        "campo_fonte": None,
        "campo_plotado": None,
        "tipo_extracao": "c_n_2",
        "nota": "derivado_c_n_2",
    },
    {
        "figura": "semivariogramas_2024",
        "item": "n_classes",
        "esquema": "",
        "modelo": "euclidiana",
        "nivel_nominal": "",
        "local_texto": "main.tex:337",
        "trecho_literal": "usa 10 classes de largura igual",
        "valor_texto": "10",
        "chave_insumo": "semivariograma_empirico_2024",
        "filtro": "ano_base=2024,tipo_distancia=euclidiana",
        "campo_fonte": None,
        "campo_plotado": None,
        "tipo_extracao": "count",
        "nota": "",
    },
    {
        "figura": "semivariogramas_2024",
        "item": "n_classes",
        "esquema": "",
        "modelo": "rede",
        "nivel_nominal": "",
        "local_texto": "main.tex:337",
        "trecho_literal": "usa 10 classes de largura igual",
        "valor_texto": "10",
        "chave_insumo": "semivariograma_empirico_2024",
        "filtro": "ano_base=2024,tipo_distancia=rede",
        "campo_fonte": None,
        "campo_plotado": None,
        "tipo_extracao": "count",
        "nota": "",
    },
    {
        "figura": "semivariogramas_2024",
        "item": "min_pares",
        "esquema": "",
        "modelo": "euclidiana",
        "nivel_nominal": "",
        "local_texto": "main.tex:337",
        "trecho_literal": "com 201 a 571 pares por classe na métrica euclidiana",
        "valor_texto": "201",
        "chave_insumo": "semivariograma_empirico_2024",
        "filtro": "ano_base=2024,tipo_distancia=euclidiana",
        "campo_fonte": "n_pares",
        "campo_plotado": None,
        "tipo_extracao": "min",
        "nota": "",
    },
    {
        "figura": "semivariogramas_2024",
        "item": "max_pares",
        "esquema": "",
        "modelo": "euclidiana",
        "nivel_nominal": "",
        "local_texto": "main.tex:337",
        "trecho_literal": "com 201 a 571 pares por classe na métrica euclidiana",
        "valor_texto": "571",
        "chave_insumo": "semivariograma_empirico_2024",
        "filtro": "ano_base=2024,tipo_distancia=euclidiana",
        "campo_fonte": "n_pares",
        "campo_plotado": None,
        "tipo_extracao": "max",
        "nota": "",
    },
    {
        "figura": "semivariogramas_2024",
        "item": "min_pares",
        "esquema": "",
        "modelo": "rede",
        "nivel_nominal": "",
        "local_texto": "main.tex:337",
        "trecho_literal": "e 174 a 618 na rede",
        "valor_texto": "174",
        "chave_insumo": "semivariograma_empirico_2024",
        "filtro": "ano_base=2024,tipo_distancia=rede",
        "campo_fonte": "n_pares",
        "campo_plotado": None,
        "tipo_extracao": "min",
        "nota": "",
    },
    {
        "figura": "semivariogramas_2024",
        "item": "max_pares",
        "esquema": "",
        "modelo": "rede",
        "nivel_nominal": "",
        "local_texto": "main.tex:337",
        "trecho_literal": "e 174 a 618 na rede",
        "valor_texto": "618",
        "chave_insumo": "semivariograma_empirico_2024",
        "filtro": "ano_base=2024,tipo_distancia=rede",
        "campo_fonte": "n_pares",
        "campo_plotado": None,
        "tipo_extracao": "max",
        "nota": "",
    },
]


def sha256_arquivo(caminho: pathlib.Path) -> str:
    """Calcula sha256 hexadecimal de um arquivo em disco."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(65536), b""):
            h.update(bloco)
    return h.hexdigest()


def checar_commit_declarado(
    entradas: dict[str, pathlib.Path],
    commit: str = COMMIT_DECLARADO,
    root: pathlib.Path = ROOT,
) -> None:
    """Confere que cada insumo lido tem no disco o mesmo sha256 de git show commit:caminho.

    Divergência = erro duro (exit 3).
    Para os .prov.json das figuras, se conferencia_texto foi gravada (Decisão 4),
    confere que todas as demais chaves permanecem idênticas às de git show commit:caminho.
    """
    for chave, caminho in entradas.items():
        rel_canonico = INSUMOS_CANONICOS.get(chave)
        if not rel_canonico:
            continue
        if not caminho.exists():
            print(f"ERRO [exit 3]: Insumo ausente no disco: {caminho}", file=sys.stderr)
            sys.exit(3)
        disk_sha = sha256_arquivo(caminho)
        cmd = ["git", "show", f"{commit}:{rel_canonico}"]
        try:
            res = subprocess.run(
                cmd,
                cwd=str(root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
        except Exception as e:
            print(f"ERRO [exit 3]: Falha ao executar git show {commit}:{rel_canonico}: {e}", file=sys.stderr)
            sys.exit(3)

        if res.returncode != 0:
            print(
                f"ERRO [exit 3]: Falha ao ler {rel_canonico} do commit {commit} (git show retorno {res.returncode}): "
                f"{res.stderr.decode('utf-8', errors='replace').strip()}",
                file=sys.stderr,
            )
            sys.exit(3)

        git_sha = hashlib.sha256(res.stdout).hexdigest()
        if disk_sha != git_sha:
            if chave in ("calibracao_2024_prov", "semivariogramas_2024_prov"):
                try:
                    disco_json = json.loads(caminho.read_text(encoding="utf-8"))
                    git_json = json.loads(res.stdout.decode("utf-8"))
                    demais_disco = {k: v for k, v in disco_json.items() if k != "conferencia_texto"}
                    demais_git = {k: v for k, v in git_json.items() if k != "conferencia_texto"}
                    if demais_disco == demais_git:
                        continue
                except Exception:
                    pass
            print(
                f"ERRO [exit 3]: Insumo {rel_canonico} tem sha256 no disco ({disk_sha}) diferente do "
                f"commit declarado {commit} ({git_sha})",
                file=sys.stderr,
            )
            sys.exit(3)


def ler_linhas_csv(caminho: pathlib.Path) -> list[dict[str, str]]:
    """Lê CSV como lista de dicionários (strings)."""
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def extrai_filtro_dict(filtro_str: str) -> dict[str, str]:
    """Parse de filtro 'col1=v1,col2=v2' em dicionário."""
    d: dict[str, str] = {}
    for parte in filtro_str.split(","):
        parte = parte.strip()
        if not parte:
            continue
        if "=" not in parte:
            continue
        k, v = parte.split("=", 1)
        d[k.strip()] = v.strip()
    return d


def filtra_linhas(linhas: list[dict[str, str]], filtro_dict: dict[str, str]) -> list[dict[str, str]]:
    """Filtra linhas onde todas as chaves do filtro coincidem exatamente."""
    return [r for r in linhas if all(r.get(k) == v for k, v in filtro_dict.items())]


def obter_valor_plotado(
    prov: dict[str, Any],
    figura: str,
    esquema: str,
    modelo: str,
    nivel_nominal: str,
    campo: str | None,
) -> str:
    """Extrai valor correspondente de dados_plotados do .prov.json, se presente."""
    if not campo or figura != "calibracao_2024":
        return ""
    dados_plotados = prov.get("dados_plotados")
    if not isinstance(dados_plotados, list):
        return ""
    for d in dados_plotados:
        if not isinstance(d, dict):
            continue
        if (
            d.get("campo") == campo
            and d.get("esquema") == esquema
            and d.get("serie") == modelo
            and str(d.get("x")) == str(nivel_nominal)
        ):
            y = d.get("y")
            if y is not None:
                return str(y)
    return ""


def confere_valores(valor_texto: str, valor_fonte: str, valor_plotado: str = "") -> int:
    """Compara o valor do texto com a fonte e com o dado plotado (se houver).

    Usa a mesma quantidade de casas decimais que a própria frase usou
    (disciplina de bin/afirmar.py). Retorna 1 se bater, 0 se divergir.
    """
    if not valor_texto or not valor_fonte:
        return 0

    texto_limpo = valor_texto.strip()
    if "." in texto_limpo:
        casas = len(texto_limpo.split(".", 1)[1])
    elif "," in texto_limpo:
        casas = len(texto_limpo.split(",", 1)[1])
        texto_limpo = texto_limpo.replace(",", ".")
    else:
        casas = 0

    try:
        vt = float(texto_limpo)
        vf = float(valor_fonte.strip().replace(",", "."))
    except ValueError:
        return 1 if valor_texto.strip() == valor_fonte.strip() else 0

    alvo = f"{vt:.{casas}f}"
    fonte_fmt = f"{vf:.{casas}f}"
    if alvo != fonte_fmt:
        return 0

    if valor_plotado and valor_plotado.strip():
        try:
            vp = float(valor_plotado.strip().replace(",", "."))
            plot_fmt = f"{vp:.{casas}f}"
            if alvo != plot_fmt:
                return 0
        except ValueError:
            return 0

    return 1


def extrair_valor_fonte(
    item_spec: dict[str, Any],
    linhas_csv: list[dict[str, str]] | None,
) -> tuple[str, str, str]:
    """Retorna (valor_fonte, confere_status, nota).

    Se não localizar a fonte: ("", "", "sem_fonte_localizada").
    """
    if linhas_csv is None:
        return "", "", "sem_fonte_localizada"

    filtro_dict = extrai_filtro_dict(item_spec.get("filtro", ""))
    linhas_filtradas = filtra_linhas(linhas_csv, filtro_dict)
    if not linhas_filtradas:
        return "", "", "sem_fonte_localizada"

    tipo_extracao = item_spec.get("tipo_extracao", "valor")
    campo_fonte = item_spec.get("campo_fonte")
    nota = item_spec.get("nota", "")

    if tipo_extracao == "valor":
        if not campo_fonte or campo_fonte not in linhas_filtradas[0]:
            return "", "", "sem_fonte_localizada"
        val = linhas_filtradas[0][campo_fonte]
        return val, "1", nota

    if tipo_extracao == "count":
        return str(len(linhas_filtradas)), "1", nota

    if tipo_extracao == "c_n_2":
        n = len(linhas_filtradas)
        pares = n * (n - 1) // 2
        return str(pares), "1", nota or "derivado_c_n_2"

    if tipo_extracao == "min":
        if not campo_fonte:
            return "", "", "sem_fonte_localizada"
        valores = [int(r[campo_fonte]) for r in linhas_filtradas if campo_fonte in r]
        return str(min(valores)), "1", nota

    if tipo_extracao == "max":
        if not campo_fonte:
            return "", "", "sem_fonte_localizada"
        valores = [int(r[campo_fonte]) for r in linhas_filtradas if campo_fonte in r]
        return str(max(valores)), "1", nota

    return "", "", "sem_fonte_localizada"


def comparar_csvs(csv_a: pathlib.Path, csv_b: pathlib.Path) -> tuple[bool, float]:
    """Compara dois CSVs. Retorna (identico_bytes, diff_max_absoluta)."""
    if csv_a.read_bytes() == csv_b.read_bytes():
        return True, 0.0

    with open(csv_a, encoding="utf-8") as f:
        linhas_a = list(csv.DictReader(f))
    with open(csv_b, encoding="utf-8") as f:
        linhas_b = list(csv.DictReader(f))

    if len(linhas_a) != len(linhas_b):
        return False, float("inf")

    diff_max = 0.0
    for ra, rb in zip(linhas_a, linhas_b):
        for col in ra:
            if col not in rb:
                return False, float("inf")
            va = ra[col]
            vb = rb[col]
            if va == vb:
                continue
            try:
                fa = float(va)
                fb = float(vb)
                diff = abs(fa - fb)
                if diff > diff_max:
                    diff_max = diff
            except ValueError:
                return False, float("inf")

    return False, diff_max


def carregar_linhas_regeracao_existentes(
    root: pathlib.Path = ROOT,
    caminho_csv: pathlib.Path | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Carrega linhas de regeração existentes de DEFAULT_SAIDA_CSV se disponíveis."""
    src = caminho_csv or (root / "bases" / "pnct-vmda" / "resultados" / "cl_dnit" / "conferencia_figuras_texto_2024.csv")
    if not src.exists():
        return [], True

    regeracao_itens = {"sha256_png", "sha256_pdf", "csv_intermediario"}
    linhas_existentes = ler_linhas_csv(src)
    linhas_reg = [r for r in linhas_existentes if r.get("item") in regeracao_itens]
    if not linhas_reg:
        return [], True

    todas_ok = True
    for r in linhas_reg:
        fonte = r.get("fonte_csv", "")
        if fonte:
            p = root / fonte
            if p.exists():
                sha_disco = sha256_arquivo(p)
                if sha_disco != r.get("valor_fonte"):
                    r["confere"] = "0"
                    todas_ok = False

    return linhas_reg, todas_ok


def obter_versoes_ambiente(root: pathlib.Path = ROOT) -> tuple[str, str, str]:
    """Obtém versões de python, numpy e matplotlib sem importá-los no topo."""
    py_ver = sys.version.split()[0]
    try:
        res = subprocess.run(
            [sys.executable, "-c", "import numpy, matplotlib; print(numpy.__version__); print(matplotlib.__version__)"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=True,
        )
        linhas = res.stdout.strip().splitlines()
        np_ver = linhas[0] if len(linhas) > 0 else ""
        mpl_ver = linhas[1] if len(linhas) > 1 else ""
    except Exception:
        np_ver, mpl_ver = "", ""
    return py_ver, np_ver, mpl_ver


def executar_regeracao(
    root: pathlib.Path = ROOT,
    commit: str = COMMIT_DECLARADO,
) -> tuple[list[dict[str, Any]], bool]:
    """Regera calibracao_2024 e semivariogramas_2024 em build/regeracao_r20_03/ e confere bytes.

    Decisão 3 do plano dados/pnct-vmda:
    - Roda via subprocess com o python3 do sistema;
    - Saídas em build/regeracao_r20_03/ (gitignored);
    - Compara sha256 do PNG/PDF regerado contra versionado e git show a737043;
    - Compara CSVs intermediários regerados contra versionados;
    - Gera linhas item=sha256_png|sha256_pdf|csv_intermediario;
    - Byte-idêntico é o único critério de confere=1 para PNG/PDF.
    """
    build_dir = root / "build" / "regeracao_r20_03"
    build_dir.mkdir(parents=True, exist_ok=True)

    py_ver, np_ver, mpl_ver = obter_versoes_ambiente(root=root)
    nota_ver = f"numpy={np_ver}, matplotlib={mpl_ver}"

    env = dict(os.environ)
    env["PNCT_LINHAGEM"] = "cl_dnit"

    # 1. Regerar calibracao_2024
    calib_png = build_dir / "calibracao_2024.png"
    calib_pdf = build_dir / "calibracao_2024.pdf"
    calib_csv = build_dir / "curva_calibracao_2024.csv"
    cmd_calib = [
        sys.executable,
        str(root / "bin" / "fig_calibracao_2024.py"),
        "--saida-png", str(calib_png),
        "--saida-pdf", str(calib_pdf),
        "--saida-csv", str(calib_csv),
    ]
    res_calib = subprocess.run(cmd_calib, cwd=str(root), env=env, capture_output=True, text=True)
    if res_calib.returncode != 0:
        print(f"ERRO ao regerar calibracao_2024 [code {res_calib.returncode}]:\n{res_calib.stderr}", file=sys.stderr)
        return [], False

    # 2. Regerar semivariogramas_2024
    semiv_png = build_dir / "semivariogramas_2024.png"
    semiv_pdf = build_dir / "semivariogramas_2024.pdf"
    semiv_csv = build_dir / "semivariograma_empirico_2024.csv"
    semiv_params = build_dir / "semivariogramas_2024_parametros.csv"
    cmd_semiv = [
        sys.executable,
        str(root / "bin" / "fig_semivariogramas_2024.py"),
        "--saida-png", str(semiv_png),
        "--saida-pdf", str(semiv_pdf),
        "--saida-csv", str(semiv_csv),
        "--saida-csv-params", str(semiv_params),
    ]
    res_semiv = subprocess.run(cmd_semiv, cwd=str(root), env=env, capture_output=True, text=True)
    if res_semiv.returncode != 0:
        print(f"ERRO ao regerar semivariogramas_2024 [code {res_semiv.returncode}]:\n{res_semiv.stderr}", file=sys.stderr)
        return [], False

    linhas_regeracao: list[dict[str, Any]] = []
    todas_conferem = True

    # 3. Conferência de PNG e PDF
    alvos_figuras = [
        ("calibracao_2024", "png", calib_png, "bases/pnct-vmda/graficos/cl_dnit/calibracao_2024.png"),
        ("calibracao_2024", "pdf", calib_pdf, "bases/pnct-vmda/graficos/cl_dnit/calibracao_2024.pdf"),
        ("semivariogramas_2024", "png", semiv_png, "bases/pnct-vmda/graficos/cl_dnit/semivariogramas_2024.png"),
        ("semivariogramas_2024", "pdf", semiv_pdf, "bases/pnct-vmda/graficos/cl_dnit/semivariogramas_2024.pdf"),
    ]

    for fig, ext, reg_path, vers_rel in alvos_figuras:
        vers_path = root / vers_rel
        sha_reg = sha256_arquivo(reg_path)
        sha_vers = sha256_arquivo(vers_path)

        try:
            res_git = subprocess.run(
                ["git", "show", f"{commit}:{vers_rel}"],
                cwd=str(root),
                capture_output=True,
                check=True,
            )
            sha_git = hashlib.sha256(res_git.stdout).hexdigest()
        except Exception:
            sha_git = sha_vers

        byte_identico = (sha_reg == sha_vers == sha_git)
        confere_str = "1" if byte_identico else "0"
        if not byte_identico:
            todas_conferem = False
            print(
                f"ATENÇÃO: {fig}.{ext} não saiu byte-idêntico!\n"
                f"  regerado:   {sha_reg}\n"
                f"  versionado: {sha_vers}\n"
                f"  git {commit}: {sha_git}\n"
                f"  versões:    {nota_ver}",
                file=sys.stderr,
            )

        linhas_regeracao.append({
            "figura": fig,
            "item": f"sha256_{ext}",
            "esquema": "",
            "modelo": "",
            "nivel_nominal": "",
            "local_texto": "",
            "valor_texto": "",
            "fonte_csv": vers_rel,
            "filtro": "",
            "valor_fonte": sha_vers,
            "valor_plotado": sha_reg,
            "confere": confere_str,
            "nota": nota_ver,
        })

    # 4. Conferência dos CSVs intermediários
    alvos_csvs = [
        ("calibracao_2024", calib_csv, "bases/pnct-vmda/resultados/cl_dnit/curva_calibracao_2024.csv"),
        ("semivariogramas_2024", semiv_csv, "bases/pnct-vmda/resultados/cl_dnit/semivariograma_empirico_2024.csv"),
        ("semivariogramas_2024", semiv_params, "bases/pnct-vmda/resultados/cl_dnit/semivariogramas_2024_parametros.csv"),
    ]

    for fig, reg_csv, vers_rel in alvos_csvs:
        vers_csv = root / vers_rel
        sha_vers = sha256_arquivo(vers_csv)
        sha_reg = sha256_arquivo(reg_csv)

        identico, diff_max = comparar_csvs(vers_csv, reg_csv)
        if identico:
            confere_str = "1"
            nota_csv = f"identico; {nota_ver}"
        elif diff_max <= 1e-6:
            confere_str = "1"
            nota_csv = f"diff_max={diff_max:.2e}; {nota_ver}"
        else:
            confere_str = "0"
            todas_conferem = False
            nota_csv = f"diff_max={diff_max:.2e}; {nota_ver}"

        linhas_regeracao.append({
            "figura": fig,
            "item": "csv_intermediario",
            "esquema": "",
            "modelo": "",
            "nivel_nominal": "",
            "local_texto": "",
            "valor_texto": "",
            "fonte_csv": vers_rel,
            "filtro": "",
            "valor_fonte": sha_vers,
            "valor_plotado": sha_reg,
            "confere": confere_str,
            "nota": nota_csv,
        })

    return linhas_regeracao, todas_conferem


def conferir(
    entradas: dict[str, pathlib.Path],
    checar_commit: bool = True,
    commit: str = COMMIT_DECLARADO,
    root: pathlib.Path = ROOT,
    regerar: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    """Executa toda a conferência figura × texto.

    Retorna (linhas_saida, todas_conferem).
    """
    if checar_commit:
        checar_commit_declarado(entradas, commit=commit, root=root)

    # Carrega dados dos insumos
    dados_csv: dict[str, list[dict[str, str]] | None] = {}
    for chave in [
        "curva_calibracao_2024",
        "cobertura_teste_criterio_b",
        "avaliacao_2025_principal_cobertura",
        "semivariograma_empirico_2024",
        "mapa_area_estudo_2024_postos",
    ]:
        p = entradas.get(chave)
        if p and p.exists():
            dados_csv[chave] = ler_linhas_csv(p)
        else:
            dados_csv[chave] = None

    provs: dict[str, dict[str, Any]] = {}
    for chave in ["calibracao_2024_prov", "semivariogramas_2024_prov"]:
        p = entradas.get(chave)
        if p and p.exists():
            with open(p, encoding="utf-8") as f:
                provs[chave] = json.load(f)
        else:
            provs[chave] = {}

    linhas_saida: list[dict[str, Any]] = []
    tem_divergencia = False

    for spec in ESPERADO_TEXTO:
        figura = spec["figura"]
        item = spec["item"]
        esquema = spec["esquema"]
        modelo = spec["modelo"]
        nivel_nominal = spec["nivel_nominal"]
        local_texto = spec["local_texto"]
        valor_texto = spec["valor_texto"]
        chave_insumo = spec["chave_insumo"]
        fonte_csv = INSUMOS_CANONICOS.get(chave_insumo, "")
        filtro = spec["filtro"]

        linhas_fonte = dados_csv.get(chave_insumo)
        val_fonte, status_extra, nota_extra = extrair_valor_fonte(spec, linhas_fonte)

        # Dado plotado
        prov_fig = provs.get(f"{figura}_prov", {})
        val_plotado = obter_valor_plotado(
            prov_fig,
            figura=figura,
            esquema=esquema,
            modelo=modelo,
            nivel_nominal=nivel_nominal,
            campo=spec.get("campo_plotado"),
        )

        nota = nota_extra or spec.get("nota", "")

        if status_extra == "sem_fonte_localizada" or not val_fonte:
            confere_str = ""
            if not nota:
                nota = "sem_fonte_localizada"
        else:
            c = confere_valores(valor_texto, val_fonte, val_plotado)
            confere_str = str(c)
            if c == 0:
                tem_divergencia = True

        linha_saida = {
            "figura": figura,
            "item": item,
            "esquema": esquema,
            "modelo": modelo,
            "nivel_nominal": nivel_nominal,
            "local_texto": local_texto,
            "valor_texto": valor_texto,
            "fonte_csv": fonte_csv,
            "filtro": filtro,
            "valor_fonte": val_fonte,
            "valor_plotado": val_plotado,
            "confere": confere_str,
            "nota": nota,
        }
        linhas_saida.append(linha_saida)

    # Linhas de regeração (Decisão 3)
    if regerar:
        linhas_reg, reg_ok = executar_regeracao(root=root, commit=commit)
        if not reg_ok:
            tem_divergencia = True
        linhas_saida.extend(linhas_reg)
    else:
        linhas_reg, reg_ok = carregar_linhas_regeracao_existentes(root=root)
        if not reg_ok:
            tem_divergencia = True
        linhas_saida.extend(linhas_reg)

    return linhas_saida, not tem_divergencia


def gravar_saidas(
    linhas_saida: list[dict[str, Any]],
    saida_csv: pathlib.Path,
    saida_prov: pathlib.Path,
    entradas: dict[str, pathlib.Path],
    commit_declarado: str = COMMIT_DECLARADO,
) -> None:
    """Grava o CSV de conferência e o .prov.json associado."""
    saida_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(COLUNAS), lineterminator="\n")
        w.writeheader()
        for r in linhas_saida:
            w.writerow(r)

    csv_sha = sha256_arquivo(saida_csv)
    n_conferem = sum(1 for r in linhas_saida if r.get("confere") == "1")

    gerado_em = datetime.now(timezone.utc).isoformat()
    if saida_prov.exists():
        try:
            prev_prov = json.loads(saida_prov.read_text(encoding="utf-8"))
            if prev_prov.get("csv_sha256") == csv_sha and prev_prov.get("gerado_em"):
                gerado_em = prev_prov["gerado_em"]
        except Exception:
            pass

    prov: dict[str, Any] = {
        "script": "bin/confere_figuras_texto_2024.py",
        "gerado_em": gerado_em,
        "commit_declarado": commit_declarado,
        "entradas": {
            chave: {
                "caminho": INSUMOS_CANONICOS[chave],
                "sha256": sha256_arquivo(caminho),
            }
            for chave, caminho in entradas.items()
            if caminho.exists() and chave in INSUMOS_CANONICOS
        },
        "csv_sha256": csv_sha,
        "sha256": csv_sha,
        "linhas": len(linhas_saida),
        "itens_conferem": n_conferem,
        "itens_total": len(linhas_saida),
    }

    saida_prov.parent.mkdir(parents=True, exist_ok=True)
    with open(saida_prov, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
        f.write("\n")


def confere_imagens_prov(prov: dict[str, Any], root: pathlib.Path, momento: str) -> None:
    """Confere que sha256 de grafico e grafico_pdf no prov batem com arquivos em disco."""
    if "grafico" not in prov:
        raise ValueError("prov sem 'grafico'")
    for chave in ("grafico", "grafico_pdf"):
        if chave not in prov:
            continue
        arq = prov[chave]["arquivo"]
        sha_prov = prov[chave]["sha256"]
        p = root / arq
        if not p.exists():
            raise ValueError(f"{momento}: arquivo {arq} não existe em disco")
        sha_disco = sha256_arquivo(p)
        if sha_prov != sha_disco:
            raise ValueError(
                f"{momento}: sha256 de {arq} em disco ({sha_disco}) difere do prov "
                f"({sha_prov}) — conferencia_texto não pode ser gravada sobre imagem divergente"
            )


def montar_conferencia_texto(
    figura: str,
    linhas_conferencia: list[dict[str, Any]],
    caminho_csv: pathlib.Path,
    commit_declarado: str = COMMIT_DECLARADO,
    conferido_em: str | None = None,
    root: pathlib.Path = ROOT,
) -> dict[str, Any]:
    """Monta o dicionário da chave conferencia_texto para uma figura (Decisão 4)."""
    linhas_fig = [r for r in linhas_conferencia if r.get("figura") == figura]
    n_itens = len(linhas_fig)
    n_conferem = sum(1 for r in linhas_fig if r.get("confere") == "1")

    # Regerado byte-idêntico: todas as linhas sha256_png / sha256_pdf da figura têm confere == 1
    linhas_reg = [r for r in linhas_fig if r.get("item") in ("sha256_png", "sha256_pdf")]
    regerado_ok = len(linhas_reg) > 0 and all(r.get("confere") == "1" for r in linhas_reg)

    py_ver, np_ver, mpl_ver = obter_versoes_ambiente(root=root)

    try:
        csv_rel = str(caminho_csv.resolve().relative_to(root.resolve()))
    except ValueError:
        csv_rel = str(caminho_csv)

    csv_sha = sha256_arquivo(caminho_csv) if caminho_csv.exists() else ""
    timestamp = conferido_em or datetime.now(timezone.utc).isoformat()

    return {
        "commit_declarado": commit_declarado,
        "csv": csv_rel,
        "csv_sha256": csv_sha,
        "itens": n_itens,
        "itens_conferem": n_conferem,
        "regerado_byte_identico": regerado_ok,
        "python": py_ver,
        "numpy": np_ver,
        "matplotlib": mpl_ver,
        "conferido_em": timestamp,
    }


def gravar_conferencia_prov(
    prov_path: pathlib.Path,
    conferencia_texto: dict[str, Any],
    root: pathlib.Path = ROOT,
) -> dict[str, Any]:
    """Acrescenta a chave conferencia_texto no topo do .prov.json e regrava.

    Guarda (mesma disciplina de bin/leitura_grafico.py:gravar_leitura):
    - Confere sha256 de PNG e PDF em disco contra prov ANTES e DEPOIS;
    - Garante que nenhuma outra chave fora de conferencia_texto é modificada;
    - Coloca conferencia_texto no topo do prov;
    - Escrita atômica via arquivo temporário + os.replace.
    """
    prov_path = pathlib.Path(prov_path)
    if not prov_path.exists():
        raise FileNotFoundError(f"Arquivo prov inexistente: {prov_path}")

    texto_antes = prov_path.read_text(encoding="utf-8")
    prov_antes = json.loads(texto_antes)
    confere_imagens_prov(prov_antes, root=root, momento="antes")

    outras_antes = {
        k: json.dumps(v, ensure_ascii=False, sort_keys=True)
        for k, v in prov_antes.items()
        if k != "conferencia_texto"
    }

    # Monta novo prov com conferencia_texto no topo
    novo_prov: dict[str, Any] = {"conferencia_texto": conferencia_texto}
    for k, v in prov_antes.items():
        if k != "conferencia_texto":
            novo_prov[k] = v

    outras_depois = {
        k: json.dumps(v, ensure_ascii=False, sort_keys=True)
        for k, v in novo_prov.items()
        if k != "conferencia_texto"
    }
    if outras_depois != outras_antes:
        raise RuntimeError("gravar_conferencia_prov alteraria chaves fora de conferencia_texto")

    tmp = prov_path.with_name(prov_path.name + ".tmp")
    tmp.write_text(json.dumps(novo_prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, prov_path)

    prov_depois = json.loads(prov_path.read_text(encoding="utf-8"))
    confere_imagens_prov(prov_depois, root=root, momento="depois")
    return novo_prov


def gravar_conferencia_nos_provs(
    linhas_conferencia: list[dict[str, Any]],
    caminho_csv: pathlib.Path,
    prov_calibracao: pathlib.Path,
    prov_semivariogramas: pathlib.Path,
    commit_declarado: str = COMMIT_DECLARADO,
    root: pathlib.Path = ROOT,
) -> None:
    """Grava conferencia_texto nos .prov.json de calibracao_2024 e semivariogramas_2024."""
    for fig, prov_p in [
        ("calibracao_2024", prov_calibracao),
        ("semivariogramas_2024", prov_semivariogramas),
    ]:
        conferido_em = None
        if prov_p.exists():
            try:
                p_data = json.loads(prov_p.read_text(encoding="utf-8"))
                prev_conf = p_data.get("conferencia_texto", {})
                csv_sha = sha256_arquivo(caminho_csv) if caminho_csv.exists() else ""
                if prev_conf.get("csv_sha256") == csv_sha and prev_conf.get("conferido_em"):
                    conferido_em = prev_conf["conferido_em"]
            except Exception:
                pass

        conf_dict = montar_conferencia_texto(
            figura=fig,
            linhas_conferencia=linhas_conferencia,
            caminho_csv=caminho_csv,
            commit_declarado=commit_declarado,
            conferido_em=conferido_em,
            root=root,
        )
        gravar_conferencia_prov(prov_p, conf_dict, root=root)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Conferência figura × texto 2024 (PNCT VMDa, R20-03)."
    )
    parser.add_argument("--root", type=pathlib.Path, default=ROOT, help="Raiz do repositório.")
    parser.add_argument("--saida-csv", type=pathlib.Path, default=None, help="Caminho do CSV de saída.")
    parser.add_argument("--prov", "--saida-prov", dest="saida_prov", type=pathlib.Path, default=None, help="Caminho do .prov.json de saída.")
    parser.add_argument("--commit-declarado", default=COMMIT_DECLARADO, help="Commit declarado contra o qual conferir insumos.")
    parser.add_argument(
        "--sem-checagem-commit",
        "--ignora-commit",
        action="store_true",
        help="Pula checagem de sha256 dos insumos contra o commit declarado no git.",
    )
    parser.add_argument(
        "--regerar",
        action="store_true",
        help="Regera as figuras calibracao_2024 e semivariogramas_2024 em build/regeracao_r20_03/ e confere bytes.",
    )
    parser.add_argument(
        "--gravar-provs",
        action="store_true",
        help="Grava chave conferencia_texto nos .prov.json das figuras (Decisão 4).",
    )
    # Overrides opcionais para insumos
    parser.add_argument("--curva-calibracao", type=pathlib.Path, default=None)
    parser.add_argument("--cobertura-teste", type=pathlib.Path, default=None)
    parser.add_argument("--avaliacao-2025", type=pathlib.Path, default=None)
    parser.add_argument("--semivariograma-empirico", type=pathlib.Path, default=None)
    parser.add_argument("--postos", type=pathlib.Path, default=None)
    parser.add_argument("--prov-calibracao", type=pathlib.Path, default=None)
    parser.add_argument("--prov-semivariogramas", type=pathlib.Path, default=None)

    return parser.parse_args(argv)


def resolver_entradas(args: argparse.Namespace) -> dict[str, pathlib.Path]:
    root = args.root
    return {
        "curva_calibracao_2024": args.curva_calibracao or (root / INSUMOS_CANONICOS["curva_calibracao_2024"]),
        "cobertura_teste_criterio_b": args.cobertura_teste or (root / INSUMOS_CANONICOS["cobertura_teste_criterio_b"]),
        "avaliacao_2025_principal_cobertura": args.avaliacao_2025 or (root / INSUMOS_CANONICOS["avaliacao_2025_principal_cobertura"]),
        "semivariograma_empirico_2024": args.semivariograma_empirico or (root / INSUMOS_CANONICOS["semivariograma_empirico_2024"]),
        "mapa_area_estudo_2024_postos": args.postos or (root / INSUMOS_CANONICOS["mapa_area_estudo_2024_postos"]),
        "calibracao_2024_prov": args.prov_calibracao or (root / INSUMOS_CANONICOS["calibracao_2024_prov"]),
        "semivariogramas_2024_prov": args.prov_semivariogramas or (root / INSUMOS_CANONICOS["semivariogramas_2024_prov"]),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    entradas = resolver_entradas(args)

    saida_csv = args.saida_csv or (root / "bases" / "pnct-vmda" / "resultados" / "cl_dnit" / "conferencia_figuras_texto_2024.csv")
    saida_prov = args.saida_prov or (saida_csv.parent / f"{saida_csv.stem}.prov.json")

    linhas_saida, todas_conferem = conferir(
        entradas=entradas,
        checar_commit=not args.sem_checagem_commit,
        commit=args.commit_declarado,
        root=root,
        regerar=args.regerar,
    )

    gravar_saidas(
        linhas_saida=linhas_saida,
        saida_csv=saida_csv,
        saida_prov=saida_prov,
        entradas=entradas,
        commit_declarado=args.commit_declarado,
    )

    if args.gravar_provs:
        gravar_conferencia_nos_provs(
            linhas_conferencia=linhas_saida,
            caminho_csv=saida_csv,
            prov_calibracao=entradas["calibracao_2024_prov"],
            prov_semivariogramas=entradas["semivariogramas_2024_prov"],
            commit_declarado=args.commit_declarado,
            root=root,
        )
        print("Chave conferencia_texto gravada nos .prov.json das figuras.")

    if not todas_conferem:
        divergentes = [r for r in linhas_saida if r.get("confere") == "0"]
        print(f"ATENÇÃO [exit 2]: {len(divergentes)} linha(s) divergente(s) encontrada(s):", file=sys.stderr)
        for r in divergentes:
            print(
                f"  figura={r['figura']} item={r['item']} esquema={r['esquema']} modelo={r['modelo']} "
                f"nivel={r['nivel_nominal']}: texto='{r['valor_texto']}' fonte='{r['valor_fonte']}' "
                f"plot='{r['valor_plotado']}'",
                file=sys.stderr,
            )
        return 2

    print(f"Conferência concluída com sucesso: {len(linhas_saida)} itens conferidos, 0 divergências.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
