"""Figura: calibração de incerteza do PNCT 2024 (LOOCV e Bloco Corredor).

Diagrama de cobertura empírica vs. nominal para o modelo em rede (rede_exp) e um
comparador euclidiano, nos esquemas LOOCV e Bloco Corredor, ano-base 2024, recorte
principal_ge240. Dois painéis lado a lado, com diagonal y = x e faixa binomial de 95%.
n vem do funil da linhagem ativa (60 no legado, 100 no cl_dnit).

O comparador é escolhido em --comparador: `euclid_c2` (padrão; seleção automática de
variograma; gera bytes idênticos aos commitados, sha256 fixados em
tests/test_leitura_grafico.py) ou `euclid_exp` (família exponencial fixada), que grava
arquivos próprios com sufixo `_euclid_exp`.

Reconciliação: com `euclid_c2`, a cobertura LOOCV também é conferida contra
calibracao_incerteza_loocv_2024.csv (n_dentro_90/95). Esse arquivo NÃO tem `euclid_exp`;
para esse comparador o gate é cobertura_95, media_z e var_z contra
kriging_benchmark_justo_metricas.csv nos dois esquemas (registrado no prov de resultados).

Saídas (diretório conforme a linhagem ativa em PNCT_LINHAGEM):
- bases/pnct-vmda/resultados[/cl_dnit]/curva_calibracao_2024[_euclid_exp].csv (+ .prov.json)
- bases/pnct-vmda/graficos[/cl_dnit]/calibracao_2024[_euclid_exp].png/.pdf/.prov.json

Topo stdlib-only. matplotlib é importado de forma lazy dentro de desenhar().
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
import pathlib
import statistics
import sys
import tempfile
import textwrap
from typing import Any

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bin.leitura_grafico import (  # noqa: E402  (stdlib-only)
    fmt_br as lg_fmt_br,
    gravar_leitura,
    item,
    ler_csv,
)
from bin.mapa_area_estudo_2025 import (  # noqa: E402  (stdlib-only)
    calcular_sha256,
    caminho_relativo_ao_repo,
    obter_git_commit,
)
from bin.pnct_caminhos import (
    graficos_dir as pnct_graficos_dir,
    n_postos_funil,
    resultados_dir as pnct_resultados_dir,
)

RESULTADOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "resultados"
GRAFICOS_DIR: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "graficos"
MANIFEST_PNCT: pathlib.Path = ROOT / "bases" / "pnct-vmda" / "manifest.json"

CSV_BENCHMARK: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo.csv"
CSV_METRICAS: pathlib.Path = RESULTADOS_DIR / "kriging_benchmark_justo_metricas.csv"
CSV_CALIB_LOOCV: pathlib.Path = RESULTADOS_DIR / "calibracao_incerteza_loocv_2024.csv"

SAIDA_CSV: pathlib.Path = RESULTADOS_DIR / "curva_calibracao_2024.csv"
SAIDA_PNG: pathlib.Path = GRAFICOS_DIR / "calibracao_2024.png"
SAIDA_PDF: pathlib.Path = GRAFICOS_DIR / "calibracao_2024.pdf"

SCRIPT: str = "bin/fig_calibracao_2024.py"

ANO_BASE: str = "2024"
RECORTE: str = "principal_ge240"
TIPO: str = "continua"
ESQUEMAS: tuple[str, ...] = ("loocv", "bloco_corredor")
MODELOS: tuple[str, ...] = ("rede_exp", "euclid_c2")
MODELO_REFERENCIA: str = "rede_exp"
COMPARADOR_PADRAO: str = "euclid_c2"
COMPARADORES_VALIDOS: tuple[str, ...] = ("euclid_c2", "euclid_exp")
IDIOMA_PADRAO: str = "pt"
IDIOMAS_VALIDOS: tuple[str, ...] = ("pt", "en")
NIVEIS: tuple[int, ...] = (50, 60, 70, 80, 90, 95, 99)
N_POSTOS_ESPERADO: int = 60
TOL_AMBIGUIDADE: float = 5e-5
LIMIARES_CONVENCAO: dict[int, float] = {90: 1.645, 95: 1.960}
ALPHA_FAIXA: float = 0.05
VALOR_MIN_PLOT: float = 30.0

COLUNAS_CSV: tuple[str, ...] = (
    "ano_base",
    "esquema",
    "recorte",
    "tipo",
    "modelo",
    "n",
    "nivel_nominal",
    "quantil",
    "n_dentro",
    "cobertura_empirica",
    "n_faixa_inf",
    "n_faixa_sup",
    "faixa_inf",
    "faixa_sup",
    "dentro_faixa",
)

LARGURA_CM: float = 16.0
ALTURA_CM: float = 8.0
FONTE_PT: float = 8.0

DEFAULT_FONTE_URL: str = (
    "https://servicos.dnit.gov.br/dadospnct-api/api/v1/downloads/file?path="
    "Volume%20M%C3%A9dio%20Di%C3%A1rio%20Anual%20%28VMDa%29/2024/VMDa%202024.xlsx"
)
DEFAULT_FONTE_DATA_ACESSO: str = "2026-09-07"

ROTULOS: dict[str, dict[str, str]] = {
    "pt": {
        "painel_loocv": "(a) LOOCV",
        "painel_bloco_corredor": "(b) Bloco Corredor",
        "xlabel": "Cobertura nominal do intervalo de predição (%)",
        "ylabel": "Cobertura empírica (%)",
        "leg_rede": "Kriging em rede (rede_exp)",
        "leg_euclid": "Kriging euclidiano ({comp})",
        "leg_diag": "Calibração perfeita (y = x)",
        "leg_faixa": "Faixa binomial de 95% para n = {n}",
        "nota": (
            "Intervalo de predição na escala de ln(VMDa), |z| ≤ Φ⁻¹(0,5 + p/2). "
            "Faixa: dispersão esperada de um modelo calibrado com {n} postos (pontual, não simultânea). "
            "Eixos de 30% a 100%. Fonte: DNIT (PNCT/VMDa 2024)."
        ),
        "alt_sugerido": (
            "Diagrama de cobertura empírica versus nominal para intervalos de predição do VMDa 2024 "
            "(n = {n}), comparando kriging em rede ({mod0}) e euclidiano ({mod1}) "
            "sob LOOCV e Bloco Corredor, com diagonal y = x e faixa binomial de 95%."
        ),
    },
    "en": {
        "painel_loocv": "(a) LOOCV",
        "painel_bloco_corredor": "(b) Corridor Block",
        "xlabel": "Nominal coverage of the prediction interval (%)",
        "ylabel": "Empirical coverage (%)",
        "leg_rede": "Network Kriging (rede_exp)",
        "leg_euclid": "Euclidean kriging ({comp})",
        "leg_diag": "Perfect calibration (y = x)",
        "leg_faixa": "95% binomial band for n = {n}",
        "nota": (
            "Prediction interval on the ln(AADT) scale, |z| ≤ Φ⁻¹(0.5 + p/2). "
            "Band: expected dispersion of a calibrated model with {n} stations (pointwise, not simultaneous). "
            "Axes from 30% to 100%. Source: DNIT (PNCT/AADT 2024)."
        ),
        "alt_sugerido": (
            "Empirical versus nominal coverage diagram for 2024 AADT prediction intervals "
            "(n = {n}), comparing Network Kriging ({mod0}) and Euclidean kriging ({mod1}) "
            "under LOOCV and Corridor Block, with y = x diagonal and 95% binomial band."
        ),
    },
}


# ---------------------------------------------------------------------------
# Formatação e funções matemáticas puras
# ---------------------------------------------------------------------------

def fmt_br(valor: float | int, casas: int = 1) -> str:
    """Formata número em pt-BR: vírgula decimal e ponto de milhar (sinal menos tipográfico)."""
    s = f"{valor:,.{casas}f}"
    s = s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    return s.replace("-", "−")


def fmt_num(valor: float | int, casas: int = 1, idioma: str = IDIOMA_PADRAO) -> str:
    """Formata número conforme o idioma (pt-BR ou en-US, com sinal menos tipográfico)."""
    if idioma == "pt":
        return fmt_br(valor, casas)
    if idioma == "en":
        return f"{valor:,.{casas}f}".replace("-", "−")
    raise ValueError(f"idioma inválido: {idioma}; esperado um de {IDIOMAS_VALIDOS}")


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


def quantil_normal(p: float | int) -> float:
    """Quantil exato da normal padrão para nível nominal p (em %)."""
    return statistics.NormalDist().inv_cdf(0.5 + float(p) / 200.0)


def checar_ambiguidade_z(z: Sequence[float], niveis: Sequence[int] = NIVEIS) -> None:
    """Verifica se algum |z| está próximo demais do quantil exato ou na faixa de arredondamento.

    Dispara ValueError se:
    - abs(az - q_exato) < 5e-5 para qualquer nível nominal;
    - ou, nos níveis 90 e 95, az estiver estritamente entre o quantil exato e o arredondado (1.645/1.960);
    - ou a menos de 5e-5 do limiar de convenção.
    """
    for p in niveis:
        q_exato = quantil_normal(p)
        lim_conv = LIMIARES_CONVENCAO.get(p)
        for zi in z:
            az = abs(zi)
            if abs(az - q_exato) < TOL_AMBIGUIDADE:
                raise ValueError(
                    f"ambiguidade de z: |z|={az} está a menos de {TOL_AMBIGUIDADE} do quantil exato de {p}% ({q_exato})"
                )
            if lim_conv is not None:
                if min(lim_conv, q_exato) < az < max(lim_conv, q_exato):
                    raise ValueError(
                        f"ambiguidade de z: |z|={az} entre o quantil exato ({q_exato}) e o arredondado ({lim_conv}) em {p}%"
                    )
                if abs(az - lim_conv) < TOL_AMBIGUIDADE:
                    raise ValueError(
                        f"ambiguidade de z: |z|={az} está a menos de {TOL_AMBIGUIDADE} do limiar de convenção ({lim_conv}) em {p}%"
                    )


def faixa_binomial(n: int, p: float | int, alpha: float = ALPHA_FAIXA) -> tuple[int, int]:
    """Calcula a faixa central de aceitação binomial de (1 - alpha) para n e p (%).

    k_inf é o menor k com P(X <= k) >= alpha / 2.
    k_sup é o menor k com P(X <= k) >= 1 - alpha / 2.
    """
    p_val = float(p) / 100.0
    lim_inf = alpha / 2.0
    lim_sup = 1.0 - alpha / 2.0
    k_inf: int | None = None
    k_sup: int | None = None
    for k in range(n + 1):
        cdf = sum(
            math.comb(n, j) * (p_val ** j) * ((1.0 - p_val) ** (n - j))
            for j in range(k + 1)
        )
        if k_inf is None and cdf >= lim_inf - 1e-12:
            k_inf = k
        if k_sup is None and cdf >= lim_sup - 1e-12:
            k_sup = k
            break
    if k_inf is None or k_sup is None:
        raise ValueError(f"Não foi possível determinar a faixa binomial para n={n}, p={p}")
    return k_inf, k_sup


# ---------------------------------------------------------------------------
# Seleção e reconciliação (Decisões 2 e 5)
# ---------------------------------------------------------------------------

def conferir_sha_entradas(
    caminhos_csv: Sequence[pathlib.Path] = (CSV_BENCHMARK, CSV_METRICAS, CSV_CALIB_LOOCV),
) -> dict[pathlib.Path, str]:
    """Confere o SHA-256 dos CSVs de entrada contra os .prov.json vizinhos (Decisão 2)."""
    shas: dict[pathlib.Path, str] = {}
    for csv_path in caminhos_csv:
        prov_path = csv_path.with_suffix(".prov.json")
        if not csv_path.exists():
            raise ValueError(f"Arquivo CSV de entrada ausente: {csv_path}")
        if not prov_path.exists():
            raise ValueError(f"Arquivo prov.json de entrada ausente: {prov_path}")
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        esperado = prov.get("csv_sha256")
        if not esperado:
            raise ValueError(f"{prov_path.name} não declara csv_sha256")
        calculado = calcular_sha256(csv_path)
        if calculado != esperado:
            raise ValueError(
                f"SHA-256 divergente em {csv_path.name}: calculado {calculado} != esperado {esperado}"
            )
        shas[csv_path] = calculado
    return shas


def selecionar(
    linhas: Sequence[dict[str, Any]],
    esquema: str | None = None,
    n_esperado: int | None = None,
    comparador: str = COMPARADOR_PADRAO,
    modelos: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Filtra linhas do benchmark e aplica guardas duras de integridade (Decisão 2).

    Filtro:
    - ano_base == 2024
    - recorte == principal_ge240
    - tipo == continua
    - esquema in {loocv, bloco_corredor}

    Guardas duras:
    - exatamente n_esperado linhas e n_esperado id_posto distintos por esquema;
    - se ambos os esquemas estiverem presentes, o mesmo conjunto de id_posto;
    - z_rede_exp e z_<comparador> finitos em toda linha;
    - motivo_rede_exp e motivo_<comparador> vazios.
    """
    if modelos is None:
        modelos = (MODELO_REFERENCIA, comparador)
    if n_esperado is None:
        n_esperado = n_postos_funil(ANO_BASE, "ramo_principal_ge240")
    if esquema is not None and esquema not in ESQUEMAS:
        raise ValueError(f"esquema inválido: {esquema}; esperado um de {ESQUEMAS}")

    sel = [
        r for r in linhas
        if str(r.get("ano_base", "")).strip() == ANO_BASE
        and str(r.get("recorte", "")).strip() == RECORTE
        and str(r.get("tipo", "")).strip() == TIPO
        and str(r.get("esquema", "")).strip() in ESQUEMAS
    ]
    if not sel:
        raise ValueError(
            f"nenhuma linha encontrada para o filtro ano_base={ANO_BASE}, "
            f"recorte={RECORTE}, tipo={TIPO}, esquemas={ESQUEMAS}"
        )

    for r in sel:
        posto = str(r.get("id_posto", "")).strip()
        for mod in modelos:
            motivo = str(r.get(f"motivo_{mod}", "") or "").strip()
            if motivo:
                raise ValueError(f"posto {posto} com motivo_{mod} preenchido: '{motivo}'")
            z_raw = r.get(f"z_{mod}")
            if z_raw is None or str(z_raw).strip() == "":
                raise ValueError(f"posto {posto} com z_{mod} vazio ou ausente")
            try:
                z_val = float(z_raw)
            except (ValueError, TypeError):
                raise ValueError(f"posto {posto} com z_{mod} não numérico: '{z_raw}'")
            if not math.isfinite(z_val):
                raise ValueError(f"posto {posto} com z_{mod} não finito: {z_val}")

    postos_por_esquema: dict[str, list[str]] = {}
    for r in sel:
        esq = str(r.get("esquema", "")).strip()
        posto = str(r.get("id_posto", "")).strip()
        if not posto:
            raise ValueError(f"linha com id_posto vazio no esquema {esq}")
        postos_por_esquema.setdefault(esq, []).append(posto)

    for esq, postos in postos_por_esquema.items():
        if len(postos) != n_esperado:
            raise ValueError(
                f"esquema {esq} tem {len(postos)} linhas (esperado exatamente {n_esperado})"
            )
        if len(set(postos)) != n_esperado:
            raise ValueError(f"esquema {esq} possui id_posto duplicados")

    if "loocv" in postos_por_esquema and "bloco_corredor" in postos_por_esquema:
        if set(postos_por_esquema["loocv"]) != set(postos_por_esquema["bloco_corredor"]):
            raise ValueError("conjuntos de id_posto diferentes entre esquemas loocv e bloco_corredor")

    if esquema is not None:
        if esquema not in postos_por_esquema:
            raise ValueError(f"esquema {esquema} não encontrado nas linhas")
        return [r for r in sel if str(r.get("esquema", "")).strip() == esquema]

    for esq in ESQUEMAS:
        if esq not in postos_por_esquema:
            raise ValueError(f"esquema {esq} ausente nas linhas")

    return sel


def montar_linhas_csv(
    linhas_bench: Sequence[dict[str, Any]],
    n_esperado: int | None = None,
    comparador: str = COMPARADOR_PADRAO,
    modelos: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], list[float]]]:
    """Calcula e formata as 28 linhas de curva_calibracao_2024.csv.

    Ordem: (esquema loocv->bloco_corredor, modelo rede_exp->comparador, nivel_nominal).
    """
    if modelos is None:
        modelos = (MODELO_REFERENCIA, comparador)
    sel = selecionar(linhas_bench, n_esperado=n_esperado, comparador=comparador, modelos=modelos)
    zs_map: dict[tuple[str, str], list[float]] = {}
    for esq in ESQUEMAS:
        sub = [r for r in sel if str(r.get("esquema", "")).strip() == esq]
        for mod in modelos:
            zs = [float(r[f"z_{mod}"]) for r in sub]
            checar_ambiguidade_z(zs)
            zs_map[(esq, mod)] = zs

    linhas_csv: list[dict[str, Any]] = []
    for esq in ESQUEMAS:
        for mod in modelos:
            zs = zs_map[(esq, mod)]
            n = len(zs)
            for p in NIVEIS:
                q = quantil_normal(p)
                n_dentro = sum(1 for z in zs if abs(z) <= q)
                k_inf, k_sup = faixa_binomial(n, p)
                dentro = 1 if k_inf <= n_dentro <= k_sup else 0

                linhas_csv.append({
                    "ano_base": ANO_BASE,
                    "esquema": esq,
                    "recorte": RECORTE,
                    "tipo": TIPO,
                    "modelo": mod,
                    "n": n,
                    "nivel_nominal": p,
                    "quantil": formatar_decimal(q, 4),
                    "n_dentro": n_dentro,
                    "cobertura_empirica": formatar_decimal(100.0 * n_dentro / n, 1),
                    "n_faixa_inf": k_inf,
                    "n_faixa_sup": k_sup,
                    "faixa_inf": formatar_decimal(100.0 * k_inf / n, 1),
                    "faixa_sup": formatar_decimal(100.0 * k_sup / n, 1),
                    "dentro_faixa": dentro,
                })

    return linhas_csv, zs_map


def reconciliar(
    linhas_csv_saida: Sequence[dict[str, Any]],
    linhas_metricas: Sequence[dict[str, Any]],
    linhas_calib_loocv: Sequence[dict[str, Any]],
    zs_selecionadas: dict[tuple[str, str], list[float]],
    modelos: Sequence[str] | None = None,
    comparador: str = COMPARADOR_PADRAO,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Reconciliação (gate duro, Decisão 5):
    - LOOCV: n_dentro em 90 e 95 igual a n_dentro_90/n_dentro_95 de calibracao_incerteza_loocv_2024.csv —
      vale só para modelos presentes nesse arquivo (rede_exp e euclid_c2); ele não tem euclid_exp, e para
      o euclid_exp o gate é o item abaixo (documentado no prov de resultados);
    - Os dois esquemas: round(100·n_dentro/n, 1) em 95 igual a cobertura_95 de kriging_benchmark_justo_metricas.csv;
    - media_z e var_z (ddof=1) recomputados das z selecionadas iguais a media_z/var_z de _metricas.csv (4 casas).
    """
    if modelos is None:
        modelos = (MODELO_REFERENCIA, comparador)
    reconciliacao: dict[str, dict[str, dict[str, Any]]] = {}

    mapa_saida: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in linhas_csv_saida:
        k = (str(r["esquema"]), str(r["modelo"]), int(r["nivel_nominal"]))
        mapa_saida[k] = r

    for esq in ESQUEMAS:
        reconciliacao[esq] = {}
        for mod in modelos:
            zs = zs_selecionadas[(esq, mod)]
            media_z = statistics.mean(zs)
            var_z = statistics.variance(zs)
            media_z_fmt = formatar_decimal(media_z, 4)
            var_z_fmt = formatar_decimal(var_z, 4)

            m_encontradas = [
                m for m in linhas_metricas
                if str(m.get("ano_base", "")).strip() == ANO_BASE
                and str(m.get("recorte", "")).strip() == RECORTE
                and str(m.get("esquema", "")).strip() == esq
                and str(m.get("tipo", "")).strip() == TIPO
                and str(m.get("bloco_oficial", "")).strip() == "todos"
                and str(m.get("comparador", "")).strip() == ""
                and str(m.get("modelo", "")).strip() == mod
            ]
            if not m_encontradas:
                raise ValueError(
                    f"linha de métricas não encontrada para esquema={esq}, modelo={mod}"
                )
            if len(m_encontradas) > 1:
                raise ValueError(
                    f"múltiplas linhas de métricas para esquema={esq}, modelo={mod}"
                )
            m = m_encontradas[0]

            m_media_fmt = formatar_decimal(m["media_z"], 4)
            m_var_fmt = formatar_decimal(m["var_z"], 4)
            if media_z_fmt != m_media_fmt:
                raise ValueError(
                    f"Reconciliação falhou em media_z ({esq}, {mod}): {media_z_fmt} != {m_media_fmt}"
                )
            if var_z_fmt != m_var_fmt:
                raise ValueError(
                    f"Reconciliação falhou em var_z ({esq}, {mod}): {var_z_fmt} != {m_var_fmt}"
                )

            r95 = mapa_saida[(esq, mod, 95)]
            cob95_calc = formatar_decimal(r95["cobertura_empirica"], 1)
            cob95_pub = formatar_decimal(m["cobertura_95"], 1)
            if cob95_calc != cob95_pub:
                raise ValueError(
                    f"Reconciliação falhou em cobertura_95 ({esq}, {mod}): {cob95_calc} != {cob95_pub}"
                )

            reg_mod: dict[str, Any] = {
                "media_z": media_z_fmt,
                "var_z": var_z_fmt,
                "cobertura_95": cob95_calc,
            }

            if esq == "loocv":
                c_encontradas = [
                    c for c in linhas_calib_loocv
                    if str(c.get("modelo", "")).strip() == mod
                ]
                if mod in ("rede_exp", "euclid_c2") and not c_encontradas:
                    raise ValueError(f"modelo {mod} não encontrado em calibracao_incerteza_loocv_2024.csv")
                if c_encontradas:
                    c = c_encontradas[0]

                    r90 = mapa_saida[(esq, mod, 90)]
                    n_d90_calc = int(r90["n_dentro"])
                    n_d90_pub = int(c["n_dentro_90"])
                    if n_d90_calc != n_d90_pub:
                        raise ValueError(
                            f"Reconciliação falhou em n_dentro_90 LOOCV {mod}: {n_d90_calc} != {n_d90_pub}"
                        )

                    n_d95_calc = int(r95["n_dentro"])
                    n_d95_pub = int(c["n_dentro_95"])
                    if n_d95_calc != n_d95_pub:
                        raise ValueError(
                            f"Reconciliação falhou em n_dentro_95 LOOCV {mod}: {n_d95_calc} != {n_d95_pub}"
                        )

                    reg_mod["n_dentro_90"] = n_d90_calc
                    reg_mod["n_dentro_95"] = n_d95_calc

            reconciliacao[esq][mod] = reg_mod

    return reconciliacao


def montar_dados_plotados(linhas_csv: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Monta a lista de pontos plotados para o prov.json (Decisão 8)."""
    dados: list[dict[str, Any]] = []
    for r in linhas_csv:
        for campo in ("cobertura_empirica", "faixa_inf", "faixa_sup"):
            dados.append({
                "serie": str(r["modelo"]),
                "esquema": str(r["esquema"]),
                "x": str(r["nivel_nominal"]),
                "y": float(r[campo]),
                "campo": campo,
            })
    return dados


# ---------------------------------------------------------------------------
# Figura (Decisão 7)
# ---------------------------------------------------------------------------

def desenhar(
    linhas_csv: Sequence[dict[str, Any]],
    saida_png: pathlib.Path,
    saida_pdf: pathlib.Path,
    comparador: str = COMPARADOR_PADRAO,
    modelos: Sequence[str] | None = None,
    idioma: str = IDIOMA_PADRAO,
) -> None:
    """Gera o diagrama de cobertura nos formatos PNG (300 dpi) e PDF vetorial (Decisão 7)."""
    if idioma not in IDIOMAS_VALIDOS:
        raise ValueError(f"idioma inválido: {idioma}; esperado um de {IDIOMAS_VALIDOS}")
    rot = ROTULOS[idioma]

    for r in linhas_csv:
        for campo in ("cobertura_empirica", "faixa_inf", "faixa_sup"):
            v = float(r[campo])
            if v < VALOR_MIN_PLOT:
                raise ValueError(
                    f"Guarda da Decisão 7: valor plotado {campo}={v} menor que {VALOR_MIN_PLOT}% "
                    f"no esquema {r.get('esquema')}, modelo {r.get('modelo')}, nível {r.get('nivel_nominal')}"
                )

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": FONTE_PT,
        "axes.labelsize": FONTE_PT,
        "xtick.labelsize": FONTE_PT,
        "ytick.labelsize": FONTE_PT,
        "legend.fontsize": FONTE_PT,
    })

    cinza = "#222222"
    cinza_diag = "#888888"
    cinza_faixa = "#cccccc"
    cinza_grade = "#e2e2e2"

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(LARGURA_CM / 2.54, ALTURA_CM / 2.54), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.94, bottom=0.355, wspace=0.10)

    paineis = (
        ("loocv", ax_a, rot["painel_loocv"]),
        ("bloco_corredor", ax_b, rot["painel_bloco_corredor"]),
    )

    modelos_presentes: list[str] = []
    for r in linhas_csv:
        m = str(r["modelo"])
        if m not in modelos_presentes:
            modelos_presentes.append(m)
    if modelos is None:
        modelos = tuple(modelos_presentes) if modelos_presentes else (MODELO_REFERENCIA, comparador)

    comp = comparador
    for m in modelos:
        if m != MODELO_REFERENCIA:
            comp = m
            break

    estilos_modelos = {
        "rede_exp": {
            "marker": "o",
            "markersize": 4.8,
            "mfc": cinza,
            "mec": cinza,
            "mew": 1.0,
        },
        "euclid_c2": {
            "marker": "^",
            "markersize": 5.2,
            "mfc": "white",
            "mec": cinza,
            "mew": 1.1,
        },
        "euclid_exp": {
            "marker": "^",
            "markersize": 5.2,
            "mfc": "white",
            "mec": cinza,
            "mew": 1.1,
        },
    }

    for esq, ax, rotulo_painel in paineis:
        linhas_esq = [r for r in linhas_csv if str(r["esquema"]) == esq]
        n_val = linhas_esq[0]["n"] if linhas_esq else N_POSTOS_ESPERADO

        ax.plot([30.0, 100.0], [30.0, 100.0], color=cinza_diag, linestyle="--", linewidth=0.9, zorder=2)

        ax.text(
            0.04, 0.94, f"{rotulo_painel}\nn = {n_val}",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=FONTE_PT, color=cinza,
        )

        faixas_plotadas: set[int] = set()
        for r in linhas_esq:
            p = int(r["nivel_nominal"])
            if p not in faixas_plotadas:
                finf = float(r["faixa_inf"])
                fsup = float(r["faixa_sup"])
                ax.plot([p, p], [finf, fsup], color=cinza_faixa, linewidth=3.5, solid_capstyle="butt", zorder=1)
                faixas_plotadas.add(p)

        for mod in (m for m in (MODELO_REFERENCIA, comp) if m in estilos_modelos):
            est = estilos_modelos[mod]
            linhas_mod = [r for r in linhas_esq if str(r["modelo"]) == mod]
            xs = [int(r["nivel_nominal"]) for r in linhas_mod]
            ys = [float(r["cobertura_empirica"]) for r in linhas_mod]
            ax.plot(
                xs, ys, linestyle="none",
                marker=est["marker"], markersize=est["markersize"],
                markerfacecolor=est["mfc"], markeredgecolor=est["mec"],
                markeredgewidth=est["mew"], zorder=4,
            )

        ax.set_xlim(30.0, 102.0)  # folga: marcador em 99% não corta na borda
        ax.set_ylim(30.0, 102.0)
        ax.set_xticks(range(30, 101, 10))
        ax.set_yticks(range(30, 101, 10))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt_num(v, 0, idioma)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt_num(v, 0, idioma)))
        ax.yaxis.grid(True, color=cinza_grade, linewidth=0.5)
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        ax.tick_params(axis="both", length=3, width=0.6, colors=cinza, labelrotation=0)
        for spine in ax.spines.values():
            spine.set_color(cinza)
            spine.set_linewidth(0.6)
        ax.set_xlabel(rot["xlabel"], color=cinza)

    ax_a.set_ylabel(rot["ylabel"], color=cinza)
    ax_b.tick_params(axis="y", length=0)

    n_legenda = linhas_csv[0]["n"] if linhas_csv else N_POSTOS_ESPERADO
    est_comp = estilos_modelos.get(comp, estilos_modelos["euclid_c2"])
    legenda = [
        Line2D([0], [0], marker="o", color=cinza, markerfacecolor=cinza, markeredgecolor=cinza,
               markersize=4.8, linestyle="none", label=rot["leg_rede"]),
        Line2D([0], [0], marker=est_comp["marker"], color=cinza, markerfacecolor=est_comp["mfc"],
               markeredgecolor=est_comp["mec"], markersize=est_comp["markersize"],
               markeredgewidth=est_comp["mew"], linestyle="none", label=rot["leg_euclid"].format(comp=comp)),
        Line2D([0], [0], color=cinza_diag, linestyle="--", linewidth=0.9, label=rot["leg_diag"]),
        Line2D([0], [0], color=cinza_faixa, linewidth=3.5, solid_capstyle="butt",
               label=rot["leg_faixa"].format(n=n_legenda)),
    ]
    fig.legend(
        handles=legenda, loc="lower center", ncol=2, frameon=False,
        bbox_to_anchor=(0.54, 0.095), fontsize=7.2, handletextpad=0.4, columnspacing=1.0,
    )

    nota = rot["nota"].format(n=n_legenda)
    nota = "\n".join(textwrap.wrap(nota, width=118))
    fig.text(0.54, 0.02, nota, ha="center", va="bottom", fontsize=5.8, color="#444444")

    saida_png.parent.mkdir(parents=True, exist_ok=True)
    saida_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(saida_png, dpi=300, metadata={"Software": None})
    fig.savefig(saida_pdf, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)


# ---------------------------------------------------------------------------
# Proveniência e execução principal (Decisões 6 e 8)
# ---------------------------------------------------------------------------

def _timestamp_reaproveitado(prov_path: pathlib.Path, sha: str) -> str:
    """Preserva gerado_em se o arquivo correspondente não tiver mudado de sha."""
    if prov_path.exists():
        try:
            prev = json.loads(prov_path.read_text(encoding="utf-8"))
            if (prev.get("sha256") == sha or prev.get("csv_sha256") == sha
                    or prev.get("grafico", {}).get("sha256") == sha) and prev.get("gerado_em"):
                return str(prev["gerado_em"])
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def prov_resultado(
    caminho_csv: pathlib.Path,
    sha256_csv: str,
    n_linhas: int,
    entradas: dict[str, Any],
    constantes: dict[str, Any],
    reconciliacao: dict[str, Any],
    commit: str,
    gerado_em: str,
    script: str = SCRIPT,
) -> dict[str, Any]:
    return {
        "script": script,
        "gerado_em": gerado_em,
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "reconciliacao": reconciliacao,
        "csv_sha256": sha256_csv,
        "sha256": sha256_csv,
        "linhas": n_linhas,
    }


def prov_grafico(
    arquivo_origem: dict[str, str],
    grafico: dict[str, str],
    grafico_pdf: dict[str, str],
    linhas_csv: Sequence[dict[str, Any]],
    entradas: dict[str, Any],
    fonte_url: str,
    fonte_data_acesso: str,
    gerado_em: str,
    n_postos: int = N_POSTOS_ESPERADO,
    script: str = SCRIPT,
    modelos: Sequence[str] | None = None,
    comparador: str = COMPARADOR_PADRAO,
    idioma: str = IDIOMA_PADRAO,
    versao_pt: str | None = None,
    versao_pt_sha256: dict[str, str] | None = None,
    recorte: str | None = None,
) -> dict[str, Any]:
    if idioma not in IDIOMAS_VALIDOS:
        raise ValueError(f"idioma inválido: {idioma}; esperado um de {IDIOMAS_VALIDOS}")
    if modelos is None:
        modelos = (MODELO_REFERENCIA, comparador)
    recorte_val = recorte if recorte is not None else (
        f"PNCT VMDa {ANO_BASE}, recorte {RECORTE}, tipo={TIPO}, n={n_postos}; "
        f"esquemas {', '.join(ESQUEMAS)}; modelos {', '.join(modelos)}; "
        f"níveis {', '.join(str(p) for p in NIVEIS)}%"
    )
    prov: dict[str, Any] = {
        "fonte_url": fonte_url,
        "fonte_data_acesso": fonte_data_acesso,
        "arquivo_origem": {
            "caminho": caminho_relativo_ao_repo(arquivo_origem["caminho"]),
            "sha256": arquivo_origem["sha256"],
        },
        "recorte": recorte_val,
        "dados_plotados": montar_dados_plotados(linhas_csv),
        "grafico": {
            "arquivo": caminho_relativo_ao_repo(grafico["arquivo"]),
            "sha256": grafico["sha256"],
        },
        "grafico_pdf": {
            "arquivo": caminho_relativo_ao_repo(grafico_pdf["arquivo"]),
            "sha256": grafico_pdf["sha256"],
        },
        "alt_sugerido": ROTULOS[idioma]["alt_sugerido"].format(
            n=n_postos, mod0=modelos[0], mod1=modelos[1]
        ),
        "entradas": entradas,
        "gerado_em": gerado_em,
        "script": script,
    }
    if idioma != IDIOMA_PADRAO:
        prov["idioma"] = idioma
    if versao_pt is not None:
        prov["versao_pt"] = versao_pt
    if versao_pt_sha256 is not None:
        prov["versao_pt_sha256"] = dict(versao_pt_sha256)
    return prov


def leitura_calibracao(
    caminho_csv: pathlib.Path | str | None = None,
    root: pathlib.Path = ROOT,
    comparador: str | None = None,
    modelos: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Monta os itens da chave `leitura` para a figura de calibração (Decisões 4, 11).

    Gera:
    1. Uma frase por esquema × modelo com as 7 coberturas empíricas nos níveis nominais
       (50%, 60%, 70%, 80%, 90%, 95%, 99%).
    2. Uma frase de níveis fora da faixa binomial de 95% citando exatamente as linhas com
       dentro_faixa = 0.
    """
    if caminho_csv is None:
        sufixo = "" if (comparador is None or comparador == COMPARADOR_PADRAO) else f"_{comparador}"
        caminho_csv = pnct_resultados_dir() / f"curva_calibracao_2024{sufixo}.csv"
    p_csv = pathlib.Path(caminho_csv)
    if not p_csv.is_absolute():
        p_csv = root / p_csv

    csv_rel = caminho_relativo_ao_repo(p_csv)
    linhas = ler_csv(p_csv)
    itens: list[dict[str, Any]] = []

    if modelos is None:
        modelos_no_csv = []
        for r in linhas:
            m = str(r["modelo"])
            if m not in modelos_no_csv:
                modelos_no_csv.append(m)
        modelos = tuple(modelos_no_csv) if modelos_no_csv else (MODELO_REFERENCIA, comparador or COMPARADOR_PADRAO)

    # 1. Uma frase por esquema × modelo com as 7 coberturas empíricas
    for esq in ESQUEMAS:
        for mod in modelos:
            linhas_par = [r for r in linhas if r["esquema"] == esq and r["modelo"] == mod]
            if not linhas_par:
                continue
            numeros = [float(r["cobertura_empirica"]) for r in linhas_par]
            celulas = [
                {
                    "coluna": "cobertura_empirica",
                    "filtro": {
                        "esquema": esq,
                        "modelo": mod,
                        "nivel_nominal": str(r["nivel_nominal"]),
                    },
                }
                for r in linhas_par
            ]
            partes = [
                f"{r['nivel_nominal']}% ({lg_fmt_br(float(r['cobertura_empirica']), 1)}%)"
                for r in linhas_par
            ]
            frase = (
                f"No esquema {esq} e modelo {mod}, as coberturas empíricas nos sete níveis nominais foram: "
                + ", ".join(partes[:-1])
                + f" e {partes[-1]}."
            )
            itens.append(
                item(
                    tipo="desempenho",
                    frase=frase,
                    numeros=numeros,
                    csv=csv_rel,
                    celulas=celulas,
                    root=root,
                )
            )

    # 2. Frase de níveis fora da faixa (dentro_faixa = 0)
    linhas_fora = [r for r in linhas if str(r.get("dentro_faixa", "")).strip() == "0"]
    if linhas_fora:
        partes_fora = [
            f"{r['modelo']} no esquema {r['esquema']} em {r['nivel_nominal']}% ({lg_fmt_br(float(r['cobertura_empirica']), 1)}%)"
            for r in linhas_fora
        ]
        frase_fora = (
            "Os níveis nominais com cobertura empírica fora da faixa binomial de 95% foram: "
            + "; ".join(partes_fora)
            + "."
        )
        numeros_fora = [float(r["cobertura_empirica"]) for r in linhas_fora]
        celulas_fora = [
            {
                "coluna": "cobertura_empirica",
                "filtro": {
                    "esquema": r["esquema"],
                    "modelo": r["modelo"],
                    "nivel_nominal": str(r["nivel_nominal"]),
                    "dentro_faixa": "0",
                },
            }
            for r in linhas_fora
        ]
        itens.append(
            item(
                tipo="cautela",
                frase=frase_fora,
                numeros=numeros_fora,
                csv=csv_rel,
                celulas=celulas_fora,
                parametros=[95],
                root=root,
            )
        )

    return itens


def _escrever_csv_curva(caminho: pathlib.Path, linhas_csv: Sequence[dict[str, Any]]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUNAS_CSV), lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas_csv)


def executar(
    caminho_benchmark: pathlib.Path | None = None,
    caminho_metricas: pathlib.Path | None = None,
    caminho_calib_loocv: pathlib.Path | None = None,
    saida_csv: pathlib.Path | None = None,
    saida_png: pathlib.Path | None = None,
    saida_pdf: pathlib.Path | None = None,
    n_esperado: int | None = None,
    comparador: str = COMPARADOR_PADRAO,
    idioma: str = IDIOMA_PADRAO,
    caminho_prov_pt: pathlib.Path | None = None,
) -> dict[str, Any]:
    if comparador not in COMPARADORES_VALIDOS:
        raise ValueError(f"comparador inválido: {comparador}; esperado um de {COMPARADORES_VALIDOS}")
    if idioma not in IDIOMAS_VALIDOS:
        raise ValueError(f"idioma inválido: {idioma}; esperado um de {IDIOMAS_VALIDOS}")
    modelos = (MODELO_REFERENCIA, comparador)
    sufixo = "" if comparador == COMPARADOR_PADRAO else f"_{comparador}"
    sufixo_idioma = "" if idioma == IDIOMA_PADRAO else f"_{idioma}"

    res_dir = pnct_resultados_dir()
    graf_dir = pnct_graficos_dir()
    if caminho_benchmark is None:
        caminho_benchmark = res_dir / "kriging_benchmark_justo.csv"
    if caminho_metricas is None:
        caminho_metricas = res_dir / "kriging_benchmark_justo_metricas.csv"
    if caminho_calib_loocv is None:
        caminho_calib_loocv = res_dir / "calibracao_incerteza_loocv_2024.csv"
    if saida_csv is None:
        saida_csv = res_dir / f"curva_calibracao_2024{sufixo}.csv"
    if saida_png is None:
        saida_png = graf_dir / f"calibracao_2024{sufixo}{sufixo_idioma}.png"
    if saida_pdf is None:
        saida_pdf = graf_dir / f"calibracao_2024{sufixo}{sufixo_idioma}.pdf"
    if n_esperado is None:
        n_esperado = n_postos_funil(ANO_BASE, "ramo_principal_ge240")

    shas = conferir_sha_entradas((caminho_benchmark, caminho_metricas, caminho_calib_loocv))

    with open(caminho_benchmark, encoding="utf-8") as f:
        linhas_bench = list(csv.DictReader(f))
    with open(caminho_metricas, encoding="utf-8") as f:
        linhas_metricas = list(csv.DictReader(f))
    with open(caminho_calib_loocv, encoding="utf-8") as f:
        linhas_calib_loocv = list(csv.DictReader(f))

    linhas_csv, zs_map = montar_linhas_csv(linhas_bench, n_esperado=n_esperado, comparador=comparador, modelos=modelos)
    reconciliacao = reconciliar(linhas_csv, linhas_metricas, linhas_calib_loocv, zs_map, modelos=modelos, comparador=comparador)

    if idioma == "en":
        # Decisão 9: modo en não grava em resultados/; escreve em diretório temporário e compara byte a byte.
        if not saida_csv.exists():
            raise ValueError(f"Modo en: CSV versionado ausente em {saida_csv}")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_csv = pathlib.Path(tmpdir) / saida_csv.name
            _escrever_csv_curva(tmp_csv, linhas_csv)
            if tmp_csv.read_bytes() != saida_csv.read_bytes():
                raise ValueError(
                    f"Modo en: CSV recalculado difere byte a byte do versionado {saida_csv}"
                )
        sha_csv = calcular_sha256(saida_csv)

        prov_pt_path = caminho_prov_pt or (graf_dir / f"calibracao_2024{sufixo}.prov.json")
        if not prov_pt_path.exists():
            raise ValueError(f"Modo en: prov da versão PT ausente em {prov_pt_path}")
        prov_pt = json.loads(prov_pt_path.read_text(encoding="utf-8"))

        pt_png_path = ROOT / prov_pt["grafico"]["arquivo"]
        pt_pdf_path = ROOT / prov_pt["grafico_pdf"]["arquivo"]
        if not pt_png_path.exists() or not pt_pdf_path.exists():
            raise ValueError(
                f"Modo en: arquivos PT ausentes ({pt_png_path}, {pt_pdf_path})"
            )
        sha_png_pt = calcular_sha256(pt_png_path)
        sha_pdf_pt = calcular_sha256(pt_pdf_path)
        if sha_png_pt != prov_pt["grafico"]["sha256"]:
            raise ValueError(
                f"Modo en: sha256 do PNG PT em disco ({sha_png_pt}) != prov PT ({prov_pt['grafico']['sha256']})"
            )
        if sha_pdf_pt != prov_pt["grafico_pdf"]["sha256"]:
            raise ValueError(
                f"Modo en: sha256 do PDF PT em disco ({sha_pdf_pt}) != prov PT ({prov_pt['grafico_pdf']['sha256']})"
            )

        arq_origem_esperado = {
            "caminho": caminho_relativo_ao_repo(saida_csv),
            "sha256": sha_csv,
        }
        if prov_pt.get("arquivo_origem") != arq_origem_esperado:
            raise ValueError(
                f"Modo en: arquivo_origem diverge do prov PT ({arq_origem_esperado} != {prov_pt.get('arquivo_origem')})"
            )
        dados_plotados_en = montar_dados_plotados(linhas_csv)
        if dados_plotados_en != prov_pt.get("dados_plotados"):
            raise ValueError("Modo en: dados_plotados diverge do prov PT")

        desenhar(linhas_csv, saida_png, saida_pdf, comparador=comparador, modelos=modelos, idioma=idioma)
        sha_png = calcular_sha256(saida_png)
        sha_pdf = calcular_sha256(saida_pdf)

        prov_png_path = saida_png.with_suffix(".prov.json")
        prov_png = prov_grafico(
            arquivo_origem=prov_pt["arquivo_origem"],
            grafico={"arquivo": str(saida_png), "sha256": sha_png},
            grafico_pdf={"arquivo": str(saida_pdf), "sha256": sha_pdf},
            linhas_csv=linhas_csv,
            entradas=prov_pt["entradas"],
            fonte_url=prov_pt["fonte_url"],
            fonte_data_acesso=prov_pt["fonte_data_acesso"],
            gerado_em=_timestamp_reaproveitado(prov_png_path, sha_png),
            n_postos=n_esperado,
            script=SCRIPT,
            modelos=modelos,
            comparador=comparador,
            idioma=idioma,
            versao_pt=caminho_relativo_ao_repo(prov_pt_path),
            versao_pt_sha256={"png": sha_png_pt, "pdf": sha_pdf_pt},
            recorte=prov_pt["recorte"],
        )
        prov_png_path.write_text(json.dumps(prov_png, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        leitura = leitura_calibracao(caminho_csv=saida_csv, root=ROOT, comparador=comparador, modelos=modelos)
        gravar_leitura(prov_path=prov_png_path, leitura=leitura, script=SCRIPT, root=ROOT)

        return {
            "linhas_csv": linhas_csv,
            "reconciliacao": reconciliacao,
            "sha_csv": sha_csv,
            "sha_png": sha_png,
            "sha_pdf": sha_pdf,
        }

    _escrever_csv_curva(saida_csv, linhas_csv)
    sha_csv = calcular_sha256(saida_csv)

    desenhar(linhas_csv, saida_png, saida_pdf, comparador=comparador, modelos=modelos, idioma=idioma)
    sha_png = calcular_sha256(saida_png)
    sha_pdf = calcular_sha256(saida_pdf)

    commit = obter_git_commit()
    entradas = {
        "kriging_benchmark_justo": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark),
            "sha256": shas[caminho_benchmark],
            "commit": commit,
        },
        "kriging_benchmark_justo_prov": {
            "caminho": caminho_relativo_ao_repo(caminho_benchmark.with_suffix(".prov.json")),
            "sha256": calcular_sha256(caminho_benchmark.with_suffix(".prov.json")),
        },
        "kriging_benchmark_justo_metricas": {
            "caminho": caminho_relativo_ao_repo(caminho_metricas),
            "sha256": shas[caminho_metricas],
            "commit": commit,
        },
        "kriging_benchmark_justo_metricas_prov": {
            "caminho": caminho_relativo_ao_repo(caminho_metricas.with_suffix(".prov.json")),
            "sha256": calcular_sha256(caminho_metricas.with_suffix(".prov.json")),
        },
        "calibracao_incerteza_loocv_2024": {
            "caminho": caminho_relativo_ao_repo(caminho_calib_loocv),
            "sha256": shas[caminho_calib_loocv],
            "commit": commit,
        },
        "calibracao_incerteza_loocv_2024_prov": {
            "caminho": caminho_relativo_ao_repo(caminho_calib_loocv.with_suffix(".prov.json")),
            "sha256": calcular_sha256(caminho_calib_loocv.with_suffix(".prov.json")),
        },
    }

    fonte_url, fonte_data = DEFAULT_FONTE_URL, DEFAULT_FONTE_DATA_ACESSO
    try:
        man = json.loads(MANIFEST_PNCT.read_text(encoding="utf-8"))
        ent = next(a for a in man["arquivos"] if a.get("arquivo_local") == "raw/pnct-vmda/VMDa_2024.xlsx")
        fonte_url, fonte_data = ent["url"], ent["data_acesso"]
    except Exception:
        pass

    constantes = {
        "ano_base": ANO_BASE,
        "recorte": RECORTE,
        "tipo": TIPO,
        "n": n_esperado,
        "esquemas": list(ESQUEMAS),
        "modelos": list(modelos),
        "niveis": list(NIVEIS),
        "faixa_nivel": 95,
        "tolerancia_ambiguidade": TOL_AMBIGUIDADE,
    }

    prov_csv_path = saida_csv.with_suffix(".prov.json")
    prov_csv = prov_resultado(
        caminho_csv=saida_csv,
        sha256_csv=sha_csv,
        n_linhas=len(linhas_csv),
        entradas=entradas,
        constantes=constantes,
        reconciliacao=reconciliacao,
        commit=commit,
        gerado_em=_timestamp_reaproveitado(prov_csv_path, sha_csv),
        script=SCRIPT,
    )
    prov_csv_path.write_text(json.dumps(prov_csv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    prov_png_path = saida_png.with_suffix(".prov.json")
    prov_png = prov_grafico(
        arquivo_origem={"caminho": str(saida_csv), "sha256": sha_csv},
        grafico={"arquivo": str(saida_png), "sha256": sha_png},
        grafico_pdf={"arquivo": str(saida_pdf), "sha256": sha_pdf},
        linhas_csv=linhas_csv,
        entradas=entradas,
        fonte_url=fonte_url,
        fonte_data_acesso=fonte_data,
        gerado_em=_timestamp_reaproveitado(prov_png_path, sha_png),
        n_postos=n_esperado,
        script=SCRIPT,
        modelos=modelos,
        comparador=comparador,
    )
    prov_png_path.write_text(json.dumps(prov_png, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Grava chave leitura no prov do gráfico (Decisões 4, 11)
    leitura = leitura_calibracao(caminho_csv=saida_csv, root=ROOT, comparador=comparador, modelos=modelos)
    gravar_leitura(prov_path=prov_png_path, leitura=leitura, script=SCRIPT, root=ROOT)

    return {
        "linhas_csv": linhas_csv,
        "reconciliacao": reconciliacao,
        "sha_csv": sha_csv,
        "sha_png": sha_png,
        "sha_pdf": sha_pdf,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Figura da calibração de incerteza do PNCT 2024 (LOOCV e Bloco Corredor)."
    )
    parser.add_argument("--benchmark", type=pathlib.Path, default=None)
    parser.add_argument("--metricas", type=pathlib.Path, default=None)
    parser.add_argument("--calib-loocv", type=pathlib.Path, default=None)
    parser.add_argument("--saida-csv", type=pathlib.Path, default=None)
    parser.add_argument("--saida-png", type=pathlib.Path, default=None)
    parser.add_argument("--saida-pdf", type=pathlib.Path, default=None)
    parser.add_argument("--n-postos", type=int, default=None)
    parser.add_argument(
        "--comparador",
        choices=COMPARADORES_VALIDOS,
        default=COMPARADOR_PADRAO,
        help="Modelo comparador euclidiano (padrão: euclid_c2; alternativa: euclid_exp).",
    )
    parser.add_argument(
        "--idioma",
        choices=IDIOMAS_VALIDOS,
        default=IDIOMA_PADRAO,
        help="Idioma dos rótulos da figura (padrão: pt; alternativa: en).",
    )
    parser.add_argument("--prov", type=pathlib.Path, default=None, help="Caminho do prov a atualizar.")
    parser.add_argument(
        "--so-leitura",
        action="store_true",
        help="Apenas grava a chave leitura no prov existente sem redesenhar.",
    )
    args = parser.parse_args(argv)

    sufixo = "" if args.comparador == COMPARADOR_PADRAO else f"_{args.comparador}"
    sufixo_idioma = "" if args.idioma == IDIOMA_PADRAO else f"_{args.idioma}"
    nome_prov = f"calibracao_2024{sufixo}{sufixo_idioma}.prov.json"
    nome_csv = f"curva_calibracao_2024{sufixo}.csv"
    nome_png = f"calibracao_2024{sufixo}{sufixo_idioma}.png"
    nome_pdf = f"calibracao_2024{sufixo}{sufixo_idioma}.pdf"

    if args.so_leitura:
        if args.prov:
            p_prov = args.prov
        elif args.saida_png:
            p_prov = args.saida_png.with_suffix(".prov.json")
        elif (pnct_graficos_dir() / nome_prov).exists() and os.environ.get("PNCT_LINHAGEM"):
            p_prov = pnct_graficos_dir() / nome_prov
        elif (ROOT / "bases/pnct-vmda/graficos/cl_dnit" / nome_prov).exists():
            p_prov = ROOT / "bases/pnct-vmda/graficos/cl_dnit" / nome_prov
        else:
            p_prov = pnct_graficos_dir() / nome_prov

        if args.saida_csv:
            p_csv = args.saida_csv
        elif p_prov.exists():
            try:
                dados_prov = json.loads(p_prov.read_text(encoding="utf-8"))
                p_csv = ROOT / dados_prov["arquivo_origem"]["caminho"]
            except Exception:
                p_csv = pnct_resultados_dir() / nome_csv
        else:
            p_csv = pnct_resultados_dir() / nome_csv

        leitura = leitura_calibracao(caminho_csv=p_csv, root=ROOT, comparador=args.comparador)
        gravar_leitura(prov_path=p_prov, leitura=leitura, script=SCRIPT, root=ROOT)
        print(f"OK: leitura gravada em {caminho_relativo_ao_repo(p_prov)}")
        return 0

    res = executar(
        caminho_benchmark=args.benchmark,
        caminho_metricas=args.metricas,
        caminho_calib_loocv=args.calib_loocv,
        saida_csv=args.saida_csv,
        saida_png=args.saida_png,
        saida_pdf=args.saida_pdf,
        n_esperado=args.n_postos,
        comparador=args.comparador,
        idioma=args.idioma,
    )
    saida_csv_dest = args.saida_csv or (pnct_resultados_dir() / nome_csv)
    saida_png_dest = args.saida_png or (pnct_graficos_dir() / nome_png)
    saida_pdf_dest = args.saida_pdf or (pnct_graficos_dir() / nome_pdf)
    if args.idioma == "en":
        print(f"OK: {len(res['linhas_csv'])} linhas conferidas contra {caminho_relativo_ao_repo(saida_csv_dest)}")
    else:
        print(f"OK: {len(res['linhas_csv'])} linhas gravadas em {caminho_relativo_ao_repo(saida_csv_dest)}")
    print(f"OK: gráfico gravado em {caminho_relativo_ao_repo(saida_png_dest)} e {caminho_relativo_ao_repo(saida_pdf_dest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
