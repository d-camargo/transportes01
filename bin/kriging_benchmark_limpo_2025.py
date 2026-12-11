"""Benchmark limpo de Kriging Ordinário lognormal × modelo oficial do DNIT (PNCT 2025).

Núcleo de métodos e métricas para interpolação espacial de tráfego rodoviário
em escala lognormal contra a verdade de campo dos postos contínuos do PNCT em 2025.

Topo stdlib-only. Dependências científicas (numpy, scipy) são importadas
de forma lazy no escopo das funções correspondentes.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import pathlib
import subprocess
from collections import Counter
from collections.abc import Sequence
from typing import Any, NamedTuple

from bin.kriging_benchmark_2025 import (
    ModeloVariograma,
    ajustar_variograma,
    faixa_geh,
    geh,
    krigar,
    metricas,
    variograma_empirico,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados"
DEFAULT_CAMADA_C1_CSV = DEFAULT_RESULTADOS_DIR / "resultados_kriging_benchmark_2025.csv"
DEFAULT_POSTOS_CASAMENTO_CSV = DEFAULT_RESULTADOS_DIR / "pnct_postos_casamento.csv"
DEFAULT_POSTOS_COMPARACAO_CSV = DEFAULT_RESULTADOS_DIR / "pnct_postos_vmda_comparacao.csv"
DEFAULT_SAIDA_CSV = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_limpo_2025.csv"
DEFAULT_SAIDA_METRICAS_CSV = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_limpo_2025_metricas.csv"
DEFAULT_SAIDA_VARIOGRAMAS_CSV = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_limpo_2025_variogramas.csv"
DEFAULT_SAIDA_COBERTURA_CSV = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_limpo_2025_cobertura.csv"

# Constantes do benchmark limpo (Decisões 4, 6)
N_CLASSES: int = 10
MIN_PARES: int = 30
R_BOOT: int = 2000
SEMENTE: int = 20261019
N_MIN: int = 10
CRS_TRABALHO: str = "EPSG:5880"


# ---------------------------------------------------------------------------
# Estruturas de dados (Decisões 2, 4, 5, 6)
# ---------------------------------------------------------------------------

class PontoRecorte(dict):
    """Ponto do recorte primário com suporte a acesso por chave e por atributo."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'PontoRecorte' não tem o atributo '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class Dobra(NamedTuple):
    """Representação de uma dobra de validação cruzada."""

    nome: str
    treino: list[Any]
    teste: list[Any]


class ResultadoAjuste(tuple):
    """Resultado do ajuste de variograma em uma dobra.
    
    Comporta-se como uma 2-tupla (modelo, motivo) para permitir desempacotamento direto:
        modelo, motivo = ajustar_dobra(xy, y)
    enquanto preserva metadados como atributos (.n_classes_usadas, .n_treino).
    """

    modelo: ModeloVariograma | None
    motivo: str | None
    n_classes_usadas: int
    n_treino: int

    def __new__(
        cls,
        modelo: ModeloVariograma | None,
        motivo: str | None,
        n_classes_usadas: int = 0,
        n_treino: int = 0,
    ) -> ResultadoAjuste:
        obj = super().__new__(cls, (modelo, motivo))
        obj.modelo = modelo
        obj.motivo = motivo
        obj.n_classes_usadas = n_classes_usadas
        obj.n_treino = n_treino
        return obj

    def __repr__(self) -> str:
        return (
            f"ResultadoAjuste(modelo={self.modelo}, motivo={self.motivo!r}, "
            f"n_classes_usadas={self.n_classes_usadas}, n_treino={self.n_treino})"
        )


class ResultadoMetricas(list):
    """Lista de linhas de métricas com suporte a consulta indexada por nome de métrica."""

    def __init__(
        self,
        linhas: Sequence[dict[str, Any]],
        resumo: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(linhas)
        self.linhas = list(linhas)
        self.resumo = resumo or {}

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, str):
            for r in self.linhas:
                if r.get("metrica") == item:
                    return r
            if item in self.resumo:
                return self.resumo[item]
            raise KeyError(f"Métrica ou chave não encontrada: '{item}'")
        return super().__getitem__(item)


def _obter_campo(pt: Any, campo: str) -> Any:
    """Extrai campo de dict ou atributo de objeto."""
    if isinstance(pt, dict):
        return pt[campo]
    return getattr(pt, campo)


# ---------------------------------------------------------------------------
# Seleção do recorte primário com guardas duras (Decisão 2)
# ---------------------------------------------------------------------------

def selecionar_recorte(
    linhas_comparacao: Sequence[dict[str, Any]],
    linhas_casamento: Sequence[dict[str, Any]],
    linhas_c1: Sequence[dict[str, Any]],
) -> list[PontoRecorte]:
    """Seleciona o recorte primário de postos contínuos de 2025 nos corredores.

    Aplica as regras da Decisão 2:
    - Linha tipo='continua', ano='2025', sem 'motivo'
    - id_pnct pertencente ao recorte dos 10 corredores federais do C1
    - Coordenada do ponto = lon/lat da ficha do posto (do casamento)
    - Corredor = br do link no C1

    Guardas duras (disparam ValueError):
    (a) dois postos no mesmo id_pnct -> erro com contagem
    (b) vmda_publicado da comparação != vmda_oficial do C1 para o mesmo id_pnct -> erro
    (c) valor medido <= 0 -> erro (log indefinido)
    """
    c1_map: dict[str, dict[str, Any]] = {}
    for r in linhas_c1:
        id_pnct = str(r.get("id_pnct", "")).strip()
        if id_pnct:
            c1_map[id_pnct] = r

    cas_map: dict[str, dict[str, Any]] = {}
    for r in linhas_casamento:
        id_posto = str(r.get("id_posto", "")).strip()
        ano_camada = str(r.get("ano_camada", "")).strip()
        if not id_posto:
            continue
        if ano_camada == "2025" or id_posto not in cas_map:
            cas_map[id_posto] = r

    recorte: list[PontoRecorte] = []
    postos_por_link: dict[str, list[str]] = {}

    for comp in linhas_comparacao:
        tipo = str(comp.get("tipo", "")).strip().lower()
        if tipo != "continua":
            continue

        ano = str(comp.get("ano", "")).strip()
        if ano != "2025":
            continue

        motivo = str(comp.get("motivo", "")).strip()
        if motivo:
            continue

        id_pnct = str(comp.get("id_pnct", "")).strip()
        if id_pnct not in c1_map:
            continue

        c1_row = c1_map[id_pnct]
        id_posto = str(comp.get("id_posto", "")).strip()

        # Guarda (c): valor medido <= 0
        val_med_raw = comp.get("valor_medido")
        if val_med_raw is None or str(val_med_raw).strip() == "":
            raise ValueError(f"Guarda (c) violada: valor_medido nulo no posto {id_posto} / id_pnct {id_pnct}")
        v_med = float(val_med_raw)
        if v_med <= 0.0:
            raise ValueError(
                f"Guarda (c) violada: valor_medido <= 0 ({v_med}) no posto {id_posto} / id_pnct {id_pnct}"
            )

        # Guarda (b): vmda_publicado != vmda_oficial
        val_pub_raw = comp.get("vmda_publicado")
        val_ofc_raw = c1_row.get("vmda_oficial")
        if val_pub_raw is None or val_ofc_raw is None:
            raise ValueError(
                f"Guarda (b) violada: valores de vmda nulos para id_pnct {id_pnct}"
            )
        v_pub = float(val_pub_raw)
        v_ofc = float(val_ofc_raw)
        if abs(v_pub - v_ofc) > 1e-4:
            raise ValueError(
                f"Guarda (b) violada: vmda_publicado ({v_pub}) != vmda_oficial ({v_ofc}) no id_pnct {id_pnct}"
            )

        if id_posto not in cas_map:
            raise ValueError(f"Posto {id_posto} não encontrado no cadastro de casamento")
        cas_row = cas_map[id_posto]

        dias_raw = comp.get("dias_considerados")
        dias_val: int | None = None
        if dias_raw is not None and str(dias_raw).strip():
            dias_val = int(dias_raw)

        postos_por_link.setdefault(id_pnct, []).append(id_posto)

        ponto = PontoRecorte({
            "id_posto": id_posto,
            "id_pnct": id_pnct,
            "br": int(c1_row.get("br", cas_row.get("br", 0))),
            "uf": str(c1_row.get("uf", cas_row.get("uf", ""))),
            "lon": float(cas_row["lon"]),
            "lat": float(cas_row["lat"]),
            "dias_considerados": dias_val,
            "vmda_medido": v_med,
            "vmda_oficial": v_ofc,
            "classificacao": str(c1_row.get("classificacao", "")),
            "geh_oficial": str(c1_row.get("geh_oficial", "")),
        })
        recorte.append(ponto)

    # Guarda (a): dois postos no mesmo id_pnct
    duplicados = {k: v for k, v in postos_por_link.items() if len(v) > 1}
    if duplicados:
        raise ValueError(
            f"Guarda (a) violada: {len(duplicados)} links com mais de um posto contínuo: {duplicados}"
        )

    return recorte


# ---------------------------------------------------------------------------
# Esquemas de validação cruzada (Decisão 5)
# ---------------------------------------------------------------------------

def dobras(pontos: Sequence[Any], esquema: str) -> list[Dobra]:
    """Gera dobras de validação cruzada para 'loocv' ou 'bloco_corredor'.

    - 'loocv': N dobras, uma por ponto (leave-one-out).
    - 'bloco_corredor': uma dobra por BR existente nos pontos; remove todos os
      pontos daquela BR no conjunto de treino e os utiliza como teste.
    """
    esq = esquema.lower().strip()
    resultado: list[Dobra] = []

    if esq == "loocv":
        for i, p in enumerate(pontos):
            nome_dobra = str(_obter_campo(p, "id_posto"))
            treino = [pt for j, pt in enumerate(pontos) if j != i]
            teste = [p]
            resultado.append(Dobra(nome=nome_dobra, treino=treino, teste=teste))
        return resultado

    elif esq == "bloco_corredor":
        brs_presentes: set[Any] = set()
        for pt in pontos:
            br_val = _obter_campo(pt, "br")
            brs_presentes.add(br_val)

        # Ordenar BRs de forma determinística
        brs_ordenadas = sorted(brs_presentes, key=lambda x: (int(x) if str(x).isdigit() else str(x)))

        for br_bloco in brs_ordenadas:
            nome_dobra = str(br_bloco)
            treino = [pt for pt in pontos if _obter_campo(pt, "br") != br_bloco]
            teste = [pt for pt in pontos if _obter_campo(pt, "br") == br_bloco]
            resultado.append(Dobra(nome=nome_dobra, treino=treino, teste=teste))
        return resultado

    else:
        raise ValueError(
            f"Esquema de dobras desconhecido: '{esquema}'. Use 'loocv' ou 'bloco_corredor'."
        )


# ---------------------------------------------------------------------------
# Ajuste de variograma por dobra com filtro de pares (Decisão 4)
# ---------------------------------------------------------------------------

def ajustar_dobra(
    xy: Any,
    y: Any,
    n_classes: int = N_CLASSES,
    min_pares: int = MIN_PARES,
) -> ResultadoAjuste:
    """Ajusta o variograma para os dados de uma dobra (Decisão 4).

    Filtra classes de distância com contagem de pares inferior a min_pares (MIN_PARES = 30).
    Se restarem menos de 3 classes válidas ou o otimizador não convergir,
    retorna ResultadoAjuste(modelo=None, motivo='ajuste_falhou').
    """
    import numpy as np

    xy_arr = np.asarray(xy, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    n_treino = len(y_arr)

    if n_treino < 3:
        return ResultadoAjuste(
            modelo=None,
            motivo="ajuste_falhou",
            n_classes_usadas=0,
            n_treino=n_treino,
        )

    try:
        ve = variograma_empirico(xy_arr, y_arr, n_classes=n_classes)
        mask = ve.n_pares >= min_pares
        h_fil = ve.h[mask]
        gamma_fil = ve.gamma[mask]
        n_pares_fil = ve.n_pares[mask]
        n_classes_usadas = int(np.sum(mask))

        if n_classes_usadas < 3:
            return ResultadoAjuste(
                modelo=None,
                motivo="ajuste_falhou",
                n_classes_usadas=n_classes_usadas,
                n_treino=n_treino,
            )

        modelo = ajustar_variograma(h_fil, gamma_fil, n_pares_fil)
        setattr(modelo, "n_classes_usadas", n_classes_usadas)
        setattr(modelo, "n_treino", n_treino)

        return ResultadoAjuste(
            modelo=modelo,
            motivo=None,
            n_classes_usadas=n_classes_usadas,
            n_treino=n_treino,
        )
    except Exception:
        return ResultadoAjuste(
            modelo=None,
            motivo="ajuste_falhou",
            n_classes_usadas=0,
            n_treino=n_treino,
        )


# ---------------------------------------------------------------------------
# Kriging lognormal e correção de viés (Decisão 4)
# ---------------------------------------------------------------------------

def corrigir_lognormal(y_est: Any, var_krig: Any, mu: Any) -> Any:
    """Calcula a estimativa na escala natural com correção de viés (Cressie 1993, eq. 3.2.40).

    vmda_krig = exp(y* + σ²/2 − μ)
    """
    import numpy as np

    if isinstance(y_est, (int, float)):
        return math.exp(float(y_est) + float(var_krig) / 2.0 - float(mu))
    y_arr = np.asarray(y_est, dtype=float)
    var_arr = np.asarray(var_krig, dtype=float)
    mu_arr = np.asarray(mu, dtype=float)
    return np.exp(y_arr + var_arr / 2.0 - mu_arr)


def krigar_lognormal(
    xy_obs: Any,
    y_obs: Any,
    xy_alvo: Any,
    modelo: ModeloVariograma | Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Executa Kriging Ordinário em escala logarítmica e retorna predições com correção.

    Retorna:
    (y_est, var_krig, mu, vmda_krig, vmda_krig_mediana)
    onde:
    - y_est: estimativa em escala log (y*)
    - var_krig: variância de kriging em escala log (σ²)
    - mu: multiplicador de Lagrange (μ)
    - vmda_krig: exp(y* + σ²/2 − μ) (primário, corrigido)
    - vmda_krig_mediana: exp(y*) (diagnóstico, sem correção)
    """
    import numpy as np

    y_est, var_krig, mu = krigar(
        xy_obs, y_obs, xy_alvo, modelo, retornar_lagrange=True
    )
    vmda_krig = corrigir_lognormal(y_est, var_krig, mu)

    if isinstance(y_est, (int, float)):
        vmda_krig_mediana = math.exp(float(y_est))
    else:
        vmda_krig_mediana = np.exp(np.asarray(y_est, dtype=float))

    return y_est, var_krig, mu, vmda_krig, vmda_krig_mediana


# ---------------------------------------------------------------------------
# Calibração dos resíduos padronizados (Decisão 7)
# ---------------------------------------------------------------------------

def calibracao(z: Any, n_min: int = N_MIN) -> dict[str, Any]:
    """Calcula métricas de calibração para os resíduos padronizados z = (y − y*) / σ.

    Métricas calculadas:
    - media_z (ideal: 0.0)
    - var_z (ideal: 1.0, variância amostral ddof=1)
    - cobertura_90 (% de |z| <= 1.645)
    - cobertura_95 (% de |z| <= 1.960)

    Se n < n_min (N_MIN = 10), retorna valores None com motivo='n_insuficiente'.
    """
    import numpy as np

    z_arr = np.asarray(z, dtype=float).ravel()
    z_valid = z_arr[~np.isnan(z_arr)]
    n = len(z_valid)

    if n < n_min:
        return {
            "media_z": None,
            "var_z": None,
            "cobertura_90": None,
            "cobertura_95": None,
            "pct_cobertura_90": None,
            "pct_cobertura_95": None,
            "n": n,
            "motivo": "n_insuficiente",
        }

    media_z = float(np.mean(z_valid))
    var_z = float(np.var(z_valid, ddof=1)) if n > 1 else 0.0
    abs_z = np.abs(z_valid)
    cob_90 = float(np.mean(abs_z <= 1.645) * 100.0)
    cob_95 = float(np.mean(abs_z <= 1.960) * 100.0)

    return {
        "media_z": media_z,
        "var_z": var_z,
        "cobertura_90": cob_90,
        "cobertura_95": cob_95,
        "pct_cobertura_90": cob_90,
        "pct_cobertura_95": cob_95,
        "n": n,
        "motivo": "",
    }


# ---------------------------------------------------------------------------
# Métricas pareadas com bootstrap pareado (Decisão 6)
# ---------------------------------------------------------------------------

def metricas_pareadas(
    medido_ou_pontos: Any,
    krig: Any = None,
    oficial: Any = None,
    *,
    z: Any = None,
    esquema: str = "",
    recorte: str = "todos",
    r_boot: int = R_BOOT,
    semente: int = SEMENTE,
    n_min: int = N_MIN,
    motivo_padrao: str = "",
) -> ResultadoMetricas:
    """Calcula métricas pareadas entre Kriging e Oficial contra o valor medido.

    Compara os dois modelos exatamente sobre os mesmos pontos observados.
    Avalia RMSE, MAE, viés (me) e % GEH < 5 com a função do C1.
    Computa n_kriging_melhor (|erro_krig| < |erro_ofc|) e intervalos de confiança
    de 95% para ΔRMSE e ΔMAE por bootstrap pareado de pontos (R_BOOT = 2000).

    Se n < n_min (N_MIN = 10), emite linhas com valor vazio e motivo='n_insuficiente'.
    Formato longo: (esquema, recorte, modelo, metrica, valor, ic_inf, ic_sup, n, motivo).
    """
    import numpy as np

    # Suporte a passagem de sequência de pontos/dicionários
    if krig is None and oficial is None and isinstance(medido_ou_pontos, Sequence) and len(medido_ou_pontos) > 0:
        first = medido_ou_pontos[0]
        if isinstance(first, dict) or hasattr(first, "vmda_medido"):
            med_list = [_obter_campo(p, "vmda_medido") for p in medido_ou_pontos]
            krig_list = [_obter_campo(p, "vmda_krig") for p in medido_ou_pontos]
            ofc_list = [_obter_campo(p, "vmda_oficial") for p in medido_ou_pontos]
            if z is None and (isinstance(first, dict) and "z" in first or hasattr(first, "z")):
                z_list = [_obter_campo(p, "z") for p in medido_ou_pontos]
            else:
                z_list = z
        else:
            raise ValueError("Não foi possível inferir as colunas a partir dos pontos fornecidos")
    else:
        med_list = list(medido_ou_pontos)
        krig_list = list(krig)
        ofc_list = list(oficial)
        z_list = z

    # Filtrar pontos com dados válidos (não-None)
    pares_completos = []
    z_validos = [] if z_list is not None else None
    for idx, (m, k, o) in enumerate(zip(med_list, krig_list, ofc_list)):
        if m is not None and k is not None and o is not None:
            pares_completos.append((float(m), float(k), float(o)))
            if z_list is not None and idx < len(z_list) and z_list[idx] is not None:
                z_validos.append(float(z_list[idx]))

    n = len(pares_completos)
    linhas: list[dict[str, Any]] = []
    resumo: dict[str, Any] = {}

    def adicionar_linha(
        mod: str,
        met: str,
        val: float | int | None,
        inf: float | None = None,
        sup: float | None = None,
        mot: str = "",
    ) -> None:
        val_str = f"{val:.4f}" if isinstance(val, (int, float)) and not isinstance(val, bool) else (str(val) if val is not None else "")
        inf_str = f"{inf:.4f}" if isinstance(inf, (int, float)) else ""
        sup_str = f"{sup:.4f}" if isinstance(sup, (int, float)) else ""
        mot_final = mot if mot else motivo_padrao
        r_item = {
            "esquema": esquema,
            "recorte": recorte,
            "modelo": mod,
            "metrica": met,
            "valor": val_str,
            "ic_inf": inf_str,
            "ic_sup": sup_str,
            "n": n,
            "motivo": mot_final,
        }
        linhas.append(r_item)

    if n < n_min:
        motivo_insuf = "n_insuficiente"
        for mod in ("kriging", "oficial"):
            for met in ("rmse", "mae", "me", "pct_geh_menor_5"):
                adicionar_linha(mod, met, None, mot=motivo_insuf)
        for met in ("delta_rmse", "delta_mae", "n_kriging_melhor"):
            adicionar_linha("pareado", met, None, mot=motivo_insuf)
        if z_validos is not None:
            for met in ("media_z", "var_z", "cobertura_90", "cobertura_95"):
                adicionar_linha("kriging", met, None, mot=motivo_insuf)
        return ResultadoMetricas(linhas, {"motivo": motivo_insuf, "n": n})

    # Arrays numpy dos pontos pareados
    med_arr = np.array([p[0] for p in pares_completos], dtype=float)
    krig_arr = np.array([p[1] for p in pares_completos], dtype=float)
    ofc_arr = np.array([p[2] for p in pares_completos], dtype=float)

    # Métricas individuais via C1
    m_krig = metricas(list(zip(krig_arr, med_arr)))
    m_ofc = metricas(list(zip(ofc_arr, med_arr)))

    # Comparação pareada
    diff_krig = np.abs(krig_arr - med_arr)
    diff_ofc = np.abs(ofc_arr - med_arr)
    n_kriging_melhor = int(np.sum(diff_krig < diff_ofc))

    delta_rmse = float(m_krig["rmse"] - m_ofc["rmse"])
    delta_mae = float(m_krig["mae"] - m_ofc["mae"])

    # Bootstrap pareado de pontos (Decisão 6)
    rng = np.random.default_rng(semente)
    indices_boot = rng.integers(0, n, size=(r_boot, n))

    med_b = med_arr[indices_boot]
    krig_b = krig_arr[indices_boot]
    ofc_b = ofc_arr[indices_boot]

    err_krig_b = krig_b - med_b
    err_ofc_b = ofc_b - med_b

    rmse_krig_b = np.sqrt(np.mean(err_krig_b**2, axis=1))
    rmse_ofc_b = np.sqrt(np.mean(err_ofc_b**2, axis=1))
    delta_rmse_b = rmse_krig_b - rmse_ofc_b

    mae_krig_b = np.mean(np.abs(err_krig_b), axis=1)
    mae_ofc_b = np.mean(np.abs(err_ofc_b), axis=1)
    delta_mae_b = mae_krig_b - mae_ofc_b

    ic_delta_rmse = (
        float(np.percentile(delta_rmse_b, 2.5)),
        float(np.percentile(delta_rmse_b, 97.5)),
    )
    ic_delta_mae = (
        float(np.percentile(delta_mae_b, 2.5)),
        float(np.percentile(delta_mae_b, 97.5)),
    )

    # Linhas Kriging
    adicionar_linha("kriging", "rmse", m_krig["rmse"])
    adicionar_linha("kriging", "mae", m_krig["mae"])
    adicionar_linha("kriging", "me", m_krig["me"])
    adicionar_linha("kriging", "pct_geh_menor_5", m_krig["pct_geh_menor_5"])

    # Linhas Oficial
    adicionar_linha("oficial", "rmse", m_ofc["rmse"])
    adicionar_linha("oficial", "mae", m_ofc["mae"])
    adicionar_linha("oficial", "me", m_ofc["me"])
    adicionar_linha("oficial", "pct_geh_menor_5", m_ofc["pct_geh_menor_5"])

    # Linhas Pareado
    adicionar_linha("pareado", "delta_rmse", delta_rmse, ic_delta_rmse[0], ic_delta_rmse[1])
    adicionar_linha("pareado", "delta_mae", delta_mae, ic_delta_mae[0], ic_delta_mae[1])
    adicionar_linha("pareado", "n_kriging_melhor", n_kriging_melhor)

    # Calibração se fornecida (Decisão 7)
    if z_validos is not None:
        cal = calibracao(z_validos, n_min=n_min)
        adicionar_linha("kriging", "media_z", cal["media_z"], mot=cal["motivo"])
        adicionar_linha("kriging", "var_z", cal["var_z"], mot=cal["motivo"])
        adicionar_linha("kriging", "cobertura_90", cal["cobertura_90"], mot=cal["motivo"])
        adicionar_linha("kriging", "cobertura_95", cal["cobertura_95"], mot=cal["motivo"])

    resumo.update({
        "rmse_krig": m_krig["rmse"],
        "mae_krig": m_krig["mae"],
        "me_krig": m_krig["me"],
        "pct_geh_krig": m_krig["pct_geh_menor_5"],
        "rmse_ofc": m_ofc["rmse"],
        "mae_ofc": m_ofc["mae"],
        "me_ofc": m_ofc["me"],
        "pct_geh_ofc": m_ofc["pct_geh_menor_5"],
        "delta_rmse": delta_rmse,
        "delta_mae": delta_mae,
        "n_kriging_melhor": n_kriging_melhor,
        "ic_delta_rmse": ic_delta_rmse,
        "ic_delta_mae": ic_delta_mae,
        "n": n,
    })

    return ResultadoMetricas(linhas, resumo)


# ---------------------------------------------------------------------------
# Funções de suporte, proveniência e seleção de cobertura (Decisões 1, 3, 9)
# ---------------------------------------------------------------------------

def calcular_sha256(caminho: pathlib.Path | str) -> str:
    """Calcula o hash SHA-256 de um arquivo em disco."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def obter_git_commit(cwd: pathlib.Path = ROOT) -> str:
    """Obtém o hash SHA-1 do commit atual do Git."""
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


def obter_versoes() -> dict[str, str]:
    """Obtém versões instaladas das dependências científicas/espaciais."""
    versoes: dict[str, str] = {}
    try:
        import numpy as np
        versoes["numpy"] = getattr(np, "__version__", "")
    except ImportError:
        pass
    try:
        import scipy
        versoes["scipy"] = getattr(scipy, "__version__", "")
    except ImportError:
        pass
    try:
        import pyproj
        versoes["pyproj"] = getattr(pyproj, "__version__", "")
    except ImportError:
        pass
    return versoes


def selecionar_cobertura(
    linhas_comparacao: Sequence[dict[str, Any]],
    linhas_casamento: Sequence[dict[str, Any]],
    linhas_c1: Sequence[dict[str, Any]],
) -> list[PontoRecorte]:
    """Seleciona postos de cobertura com contagem em 2025 casados aos corredores (Decisão 3)."""
    c1_map: dict[str, dict[str, Any]] = {
        str(r.get("id_pnct", "")).strip(): r
        for r in linhas_c1
        if str(r.get("id_pnct", "")).strip()
    }
    cas_map: dict[str, dict[str, Any]] = {}
    for r in linhas_casamento:
        id_p = str(r.get("id_posto", "")).strip()
        ano_c = str(r.get("ano_camada", "")).strip()
        if not id_p:
            continue
        if ano_c == "2025" or id_p not in cas_map:
            cas_map[id_p] = r

    cobertura: list[PontoRecorte] = []
    for comp in linhas_comparacao:
        if str(comp.get("tipo", "")).strip().lower() != "cobertura":
            continue
        if str(comp.get("ano", "")).strip() != "2025":
            continue
        if str(comp.get("motivo", "")).strip():
            continue
        id_pnct = str(comp.get("id_pnct", "")).strip()
        if id_pnct not in c1_map:
            continue

        c1_row = c1_map[id_pnct]
        id_posto = str(comp.get("id_posto", "")).strip()
        if id_posto not in cas_map:
            continue
        cas_row = cas_map[id_posto]

        val_med_raw = comp.get("valor_medido")
        if val_med_raw is None or str(val_med_raw).strip() == "":
            continue
        v_med = float(val_med_raw)
        if v_med <= 0.0:
            continue

        val_ofc_raw = c1_row.get("vmda_oficial")
        v_ofc = float(val_ofc_raw) if val_ofc_raw is not None else 0.0

        ponto = PontoRecorte({
            "id_posto": id_posto,
            "id_pnct": id_pnct,
            "br": int(c1_row.get("br", cas_row.get("br", 0))),
            "uf": str(c1_row.get("uf", cas_row.get("uf", ""))),
            "lon": float(cas_row["lon"]),
            "lat": float(cas_row["lat"]),
            "dias_considerados": None,
            "vmda_medido": v_med,
            "vmda_oficial": v_ofc,
            "classificacao": str(c1_row.get("classificacao", "")),
            "geh_oficial": str(c1_row.get("geh_oficial", "")),
        })
        cobertura.append(ponto)

    cobertura.sort(key=lambda p: str(p.id_posto))
    return cobertura


def gerar_tabela_cobertura(
    linhas_c1: Sequence[dict[str, Any]],
    pontos_primarios: Sequence[PontoRecorte],
    pontos_cobertura: Sequence[PontoRecorte],
    linhas_comparacao: Sequence[dict[str, Any]],
    linhas_casamento: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Gera linhas da tabela de cobertura amostral por BR e total (Decisão 9)."""
    brs_corredores = sorted({int(r.get("br", 0)) for r in linhas_c1})
    c1_ids = {str(r.get("id_pnct", "")).strip() for r in linhas_c1}

    def _motivo_fora(r: dict[str, Any]) -> str:
        motivo = str(r.get("motivo", "")).strip()
        if motivo:
            return motivo
        if str(r.get("id_pnct", "")).strip() not in c1_ids:
            return "link_fora_do_recorte"
        return "outro_criterio_do_recorte"

    cas_2025 = {
        str(r.get("id_posto", "")).strip(): r
        for r in linhas_casamento
        if str(r.get("ano_camada", "")).strip() == "2025"
    }
    postos_prim_ids = {p.id_posto for p in pontos_primarios}

    linhas_saida: list[dict[str, Any]] = []
    todos_motivos_fora: list[str] = []
    totais = {
        "n_links_recorte": 0,
        "n_links_geh_c1": 0,
        "n_continuos_2025": 0,
        "n_continuos_2025_dias_ge_300": 0,
        "n_ciclos_cobertura_2025": 0,
        "n_continuos_2025_fora_recorte": 0,
    }

    for br in brs_corredores:
        n_links = sum(1 for r in linhas_c1 if int(r.get("br", 0)) == br)
        n_geh = sum(
            1 for r in linhas_c1
            if int(r.get("br", 0)) == br and str(r.get("classificacao", "")).strip() == "Referencial"
        )
        n_cont = sum(1 for p in pontos_primarios if p.br == br)
        n_cont_300 = sum(
            1 for p in pontos_primarios
            if p.br == br and p.dias_considerados is not None and p.dias_considerados >= 300
        )
        n_cob = sum(1 for p in pontos_cobertura if p.br == br)

        fora = []
        for r in linhas_comparacao:
            if str(r.get("ano", "")).strip() != "2025":
                continue
            if str(r.get("tipo", "")).strip().lower() != "continua":
                continue
            id_p = str(r.get("id_posto", "")).strip()
            ficha = cas_2025.get(id_p, {})
            b_f_raw = ficha.get("br")
            if b_f_raw and str(b_f_raw).strip().isdigit() and int(b_f_raw) == br:
                if id_p not in postos_prim_ids:
                    fora.append(r)
        motivos_fora = [_motivo_fora(r) for r in fora]
        todos_motivos_fora.extend(motivos_fora)
        n_fora = len(fora)
        motivo_dom = ""
        if motivos_fora:
            motivo_dom = sorted(
                Counter(motivos_fora).items(), key=lambda t: (-t[1], t[0])
            )[0][0]

        row = {
            "br": str(br),
            "n_links_recorte": n_links,
            "n_links_geh_c1": n_geh,
            "n_continuos_2025": n_cont,
            "n_continuos_2025_dias_ge_300": n_cont_300,
            "n_ciclos_cobertura_2025": n_cob,
            "n_continuos_2025_fora_recorte": n_fora,
            "motivo_dominante": motivo_dom,
        }
        linhas_saida.append(row)
        for k in totais:
            totais[k] += row[k]

    motivo_dom_total = ""
    if todos_motivos_fora:
        motivo_dom_total = sorted(
            Counter(todos_motivos_fora).items(), key=lambda t: (-t[1], t[0])
        )[0][0]

    total_row = {
        "br": "total",
        **totais,
        "motivo_dominante": motivo_dom_total,
    }
    linhas_saida.append(total_row)
    return linhas_saida


def gravar_prov_json(
    caminho_csv: pathlib.Path,
    caminho_prov: pathlib.Path,
    entradas_paths: dict[str, pathlib.Path],
    n_linhas: int,
    commit: str,
    constantes: dict[str, Any],
    versoes: dict[str, str],
    script: str = "bin/kriging_benchmark_limpo_2025.py",
) -> str:
    """Gera e grava o arquivo de proveniência .prov.json."""
    csv_hash = calcular_sha256(caminho_csv)
    entradas_dict: dict[str, dict[str, Any]] = {}
    for nome, path in entradas_paths.items():
        entradas_dict[nome] = {
            "caminho": str(path.resolve()),
            "sha256": calcular_sha256(path),
            "commit": commit,
        }
    conteudo = {
        "script": script,
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas_dict,
        "constantes": constantes,
        "versoes": versoes,
        "csv_sha256": csv_hash,
        "sha256": csv_hash,
        "linhas": n_linhas,
    }
    caminho_prov.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho_prov, "w", encoding="utf-8") as f:
        json.dump(conteudo, f, indent=2)
        f.write("\n")
    return csv_hash


# ---------------------------------------------------------------------------
# Pipeline completo do benchmark limpo (Decisões 1-9)
# ---------------------------------------------------------------------------

def executar_pipeline(
    caminho_c1: pathlib.Path = DEFAULT_CAMADA_C1_CSV,
    caminho_casamento: pathlib.Path = DEFAULT_POSTOS_CASAMENTO_CSV,
    caminho_comparacao: pathlib.Path = DEFAULT_POSTOS_COMPARACAO_CSV,
    saida_csv: pathlib.Path = DEFAULT_SAIDA_CSV,
    saida_metricas: pathlib.Path = DEFAULT_SAIDA_METRICAS_CSV,
    saida_variogramas: pathlib.Path = DEFAULT_SAIDA_VARIOGRAMAS_CSV,
    saida_cobertura: pathlib.Path = DEFAULT_SAIDA_COBERTURA_CSV,
    semente: int = SEMENTE,
    r_boot: int = R_BOOT,
) -> dict[str, Any]:
    """Executa o pipeline completo do benchmark limpo (Decisões 1-9)."""
    import numpy as np
    import pyproj

    # 1. Leitura dos CSVs de entrada
    with open(caminho_c1, encoding="utf-8") as f:
        linhas_c1 = list(csv.DictReader(f))
    with open(caminho_casamento, encoding="utf-8") as f:
        linhas_casamento = list(csv.DictReader(f))
    with open(caminho_comparacao, encoding="utf-8") as f:
        linhas_comparacao = list(csv.DictReader(f))

    # 2. Seleção do recorte primário
    pontos_primarios = selecionar_recorte(linhas_comparacao, linhas_casamento, linhas_c1)
    transformer = pyproj.Transformer.from_crs("EPSG:4326", CRS_TRABALHO, always_xy=True)
    for p in pontos_primarios:
        x, y = transformer.transform(p.lon, p.lat)
        p.x = float(x)
        p.y = float(y)
        p.y_log = math.log(p.vmda_medido)

    # 3. Seleção de postos de cobertura
    pontos_cobertura = selecionar_cobertura(linhas_comparacao, linhas_casamento, linhas_c1)
    for p in pontos_cobertura:
        x, y = transformer.transform(p.lon, p.lat)
        p.x = float(x)
        p.y = float(y)
        p.y_log = math.log(p.vmda_medido)

    linhas_benchmark: list[dict[str, Any]] = []
    linhas_variogramas: list[dict[str, Any]] = []

    # 4. Esquema LOOCV
    dobras_loo = dobras(pontos_primarios, "loocv")
    res_loo_pontos: list[dict[str, Any]] = []

    for d in dobras_loo:
        xy_tr = np.array([[pt.x, pt.y] for pt in d.treino], dtype=float)
        y_tr = np.array([pt.y_log for pt in d.treino], dtype=float)
        res_aj = ajustar_dobra(xy_tr, y_tr, n_classes=N_CLASSES, min_pares=MIN_PARES)

        mod = res_aj.modelo
        linhas_variogramas.append({
            "esquema": "loocv",
            "dobra": d.nome,
            "modelo": mod.tipo if mod else "",
            "pepita": f"{mod.pepita:.4f}" if mod else "",
            "patamar": f"{mod.patamar:.4f}" if mod else "",
            "alcance": f"{mod.alcance:.4f}" if mod else "",
            "sse": f"{mod.sse:.6f}" if mod else "",
            "n_treino": res_aj.n_treino,
            "n_classes_usadas": res_aj.n_classes_usadas,
            "motivo": res_aj.motivo or "",
        })

        target = d.teste[0]
        g_ofc = geh(target.vmda_oficial, target.vmda_medido)
        fg_ofc = faixa_geh(g_ofc) or ""

        if mod is not None:
            y_est, var_krig, mu, vk, vkm = krigar_lognormal(
                xy_tr, y_tr, [target.x, target.y], mod
            )
            y_est_f = float(y_est)
            var_krig_f = float(var_krig)
            mu_f = float(mu)
            vk_f = float(vk)
            vkm_f = float(vkm)
            sigma = math.sqrt(var_krig_f) if var_krig_f > 0.0 else 0.0
            z_val = (target.y_log - y_est_f) / sigma if sigma > 0.0 else None
            gk = geh(vk_f, target.vmda_medido)
            fgk = faixa_geh(gk) or ""

            linhas_benchmark.append({
                "esquema": "loocv",
                "dobra": d.nome,
                "id_posto": target.id_posto,
                "id_pnct": target.id_pnct,
                "br": target.br,
                "uf": target.uf,
                "dias_considerados": str(target.dias_considerados) if target.dias_considerados is not None else "",
                "vmda_medido": f"{target.vmda_medido:.2f}",
                "vmda_oficial": f"{target.vmda_oficial:.2f}",
                "y_krig": f"{y_est_f:.4f}",
                "var_krig_log": f"{var_krig_f:.4f}",
                "mu": f"{mu_f:.4f}",
                "vmda_krig": f"{vk_f:.4f}",
                "vmda_krig_mediana": f"{vkm_f:.4f}",
                "z": f"{z_val:.4f}" if z_val is not None else "",
                "geh_krig": f"{gk:.4f}" if gk is not None else "",
                "faixa_geh_krig": fgk,
                "geh_oficial_medido": f"{g_ofc:.4f}" if g_ofc is not None else "",
                "faixa_geh_oficial_medido": fg_ofc,
                "motivo": "",
            })
            res_loo_pontos.append({
                "vmda_medido": target.vmda_medido,
                "vmda_krig": vk_f,
                "vmda_oficial": target.vmda_oficial,
                "dias_considerados": target.dias_considerados,
                "z": z_val,
            })
        else:
            linhas_benchmark.append({
                "esquema": "loocv",
                "dobra": d.nome,
                "id_posto": target.id_posto,
                "id_pnct": target.id_pnct,
                "br": target.br,
                "uf": target.uf,
                "dias_considerados": str(target.dias_considerados) if target.dias_considerados is not None else "",
                "vmda_medido": f"{target.vmda_medido:.2f}",
                "vmda_oficial": f"{target.vmda_oficial:.2f}",
                "y_krig": "",
                "var_krig_log": "",
                "mu": "",
                "vmda_krig": "",
                "vmda_krig_mediana": "",
                "z": "",
                "geh_krig": "",
                "faixa_geh_krig": "",
                "geh_oficial_medido": f"{g_ofc:.4f}" if g_ofc is not None else "",
                "faixa_geh_oficial_medido": fg_ofc,
                "motivo": "ajuste_falhou",
            })
            res_loo_pontos.append({
                "vmda_medido": target.vmda_medido,
                "vmda_krig": None,
                "vmda_oficial": target.vmda_oficial,
                "dias_considerados": target.dias_considerados,
                "z": None,
            })

    # 5. Esquema Bloco Corredor
    dobras_bloco = dobras(pontos_primarios, "bloco_corredor")
    res_bloco_pontos: list[dict[str, Any]] = []

    for d in dobras_bloco:
        xy_tr = np.array([[pt.x, pt.y] for pt in d.treino], dtype=float)
        y_tr = np.array([pt.y_log for pt in d.treino], dtype=float)
        res_aj = ajustar_dobra(xy_tr, y_tr, n_classes=N_CLASSES, min_pares=MIN_PARES)

        mod = res_aj.modelo
        linhas_variogramas.append({
            "esquema": "bloco_corredor",
            "dobra": d.nome,
            "modelo": mod.tipo if mod else "",
            "pepita": f"{mod.pepita:.4f}" if mod else "",
            "patamar": f"{mod.patamar:.4f}" if mod else "",
            "alcance": f"{mod.alcance:.4f}" if mod else "",
            "sse": f"{mod.sse:.6f}" if mod else "",
            "n_treino": res_aj.n_treino,
            "n_classes_usadas": res_aj.n_classes_usadas,
            "motivo": res_aj.motivo or "",
        })

        for target in d.teste:
            g_ofc = geh(target.vmda_oficial, target.vmda_medido)
            fg_ofc = faixa_geh(g_ofc) or ""

            if mod is not None:
                y_est, var_krig, mu, vk, vkm = krigar_lognormal(
                    xy_tr, y_tr, [target.x, target.y], mod
                )
                y_est_f = float(y_est)
                var_krig_f = float(var_krig)
                mu_f = float(mu)
                vk_f = float(vk)
                vkm_f = float(vkm)
                sigma = math.sqrt(var_krig_f) if var_krig_f > 0.0 else 0.0
                z_val = (target.y_log - y_est_f) / sigma if sigma > 0.0 else None
                gk = geh(vk_f, target.vmda_medido)
                fgk = faixa_geh(gk) or ""

                linhas_benchmark.append({
                    "esquema": "bloco_corredor",
                    "dobra": d.nome,
                    "id_posto": target.id_posto,
                    "id_pnct": target.id_pnct,
                    "br": target.br,
                    "uf": target.uf,
                    "dias_considerados": str(target.dias_considerados) if target.dias_considerados is not None else "",
                    "vmda_medido": f"{target.vmda_medido:.2f}",
                    "vmda_oficial": f"{target.vmda_oficial:.2f}",
                    "y_krig": f"{y_est_f:.4f}",
                    "var_krig_log": f"{var_krig_f:.4f}",
                    "mu": f"{mu_f:.4f}",
                    "vmda_krig": f"{vk_f:.4f}",
                    "vmda_krig_mediana": f"{vkm_f:.4f}",
                    "z": f"{z_val:.4f}" if z_val is not None else "",
                    "geh_krig": f"{gk:.4f}" if gk is not None else "",
                    "faixa_geh_krig": fgk,
                    "geh_oficial_medido": f"{g_ofc:.4f}" if g_ofc is not None else "",
                    "faixa_geh_oficial_medido": fg_ofc,
                    "motivo": "",
                })
                res_bloco_pontos.append({
                    "vmda_medido": target.vmda_medido,
                    "vmda_krig": vk_f,
                    "vmda_oficial": target.vmda_oficial,
                    "dias_considerados": target.dias_considerados,
                    "z": z_val,
                })
            else:
                linhas_benchmark.append({
                    "esquema": "bloco_corredor",
                    "dobra": d.nome,
                    "id_posto": target.id_posto,
                    "id_pnct": target.id_pnct,
                    "br": target.br,
                    "uf": target.uf,
                    "dias_considerados": str(target.dias_considerados) if target.dias_considerados is not None else "",
                    "vmda_medido": f"{target.vmda_medido:.2f}",
                    "vmda_oficial": f"{target.vmda_oficial:.2f}",
                    "y_krig": "",
                    "var_krig_log": "",
                    "mu": "",
                    "vmda_krig": "",
                    "vmda_krig_mediana": "",
                    "z": "",
                    "geh_krig": "",
                    "faixa_geh_krig": "",
                    "geh_oficial_medido": f"{g_ofc:.4f}" if g_ofc is not None else "",
                    "faixa_geh_oficial_medido": fg_ofc,
                    "motivo": "ajuste_falhou",
                })
                res_bloco_pontos.append({
                    "vmda_medido": target.vmda_medido,
                    "vmda_krig": None,
                    "vmda_oficial": target.vmda_oficial,
                    "dias_considerados": target.dias_considerados,
                    "z": None,
                })

    # 6. Bloco secundário: Cobertura Ciclo
    xy_all = np.array([[pt.x, pt.y] for pt in pontos_primarios], dtype=float)
    y_all = np.array([pt.y_log for pt in pontos_primarios], dtype=float)
    res_global = ajustar_dobra(xy_all, y_all, n_classes=N_CLASSES, min_pares=MIN_PARES)

    mod_glob = res_global.modelo
    linhas_variogramas.append({
        "esquema": "cobertura_ciclo",
        "dobra": "global",
        "modelo": mod_glob.tipo if mod_glob else "",
        "pepita": f"{mod_glob.pepita:.4f}" if mod_glob else "",
        "patamar": f"{mod_glob.patamar:.4f}" if mod_glob else "",
        "alcance": f"{mod_glob.alcance:.4f}" if mod_glob else "",
        "sse": f"{mod_glob.sse:.6f}" if mod_glob else "",
        "n_treino": res_global.n_treino,
        "n_classes_usadas": res_global.n_classes_usadas,
        "motivo": res_global.motivo or "",
    })

    res_cob_pontos: list[dict[str, Any]] = []
    for target in pontos_cobertura:
        g_ofc = geh(target.vmda_oficial, target.vmda_medido)
        fg_ofc = faixa_geh(g_ofc) or ""

        if mod_glob is not None:
            y_est, var_krig, mu, vk, vkm = krigar_lognormal(
                xy_all, y_all, [target.x, target.y], mod_glob
            )
            y_est_f = float(y_est)
            var_krig_f = float(var_krig)
            mu_f = float(mu)
            vk_f = float(vk)
            vkm_f = float(vkm)
            sigma = math.sqrt(var_krig_f) if var_krig_f > 0.0 else 0.0
            z_val = (target.y_log - y_est_f) / sigma if sigma > 0.0 else None
            gk = geh(vk_f, target.vmda_medido)
            fgk = faixa_geh(gk) or ""

            linhas_benchmark.append({
                "esquema": "cobertura_ciclo",
                "dobra": "global",
                "id_posto": target.id_posto,
                "id_pnct": target.id_pnct,
                "br": target.br,
                "uf": target.uf,
                "dias_considerados": "",
                "vmda_medido": f"{target.vmda_medido:.2f}",
                "vmda_oficial": f"{target.vmda_oficial:.2f}",
                "y_krig": f"{y_est_f:.4f}",
                "var_krig_log": f"{var_krig_f:.4f}",
                "mu": f"{mu_f:.4f}",
                "vmda_krig": f"{vk_f:.4f}",
                "vmda_krig_mediana": f"{vkm_f:.4f}",
                "z": f"{z_val:.4f}" if z_val is not None else "",
                "geh_krig": f"{gk:.4f}" if gk is not None else "",
                "faixa_geh_krig": fgk,
                "geh_oficial_medido": f"{g_ofc:.4f}" if g_ofc is not None else "",
                "faixa_geh_oficial_medido": fg_ofc,
                "motivo": "vmd_ciclo_nao_anualizado",
            })
            res_cob_pontos.append({
                "vmda_medido": target.vmda_medido,
                "vmda_krig": vk_f,
                "vmda_oficial": target.vmda_oficial,
                "dias_considerados": None,
                "z": z_val,
            })
        else:
            linhas_benchmark.append({
                "esquema": "cobertura_ciclo",
                "dobra": "global",
                "id_posto": target.id_posto,
                "id_pnct": target.id_pnct,
                "br": target.br,
                "uf": target.uf,
                "dias_considerados": "",
                "vmda_medido": f"{target.vmda_medido:.2f}",
                "vmda_oficial": f"{target.vmda_oficial:.2f}",
                "y_krig": "",
                "var_krig_log": "",
                "mu": "",
                "vmda_krig": "",
                "vmda_krig_mediana": "",
                "z": "",
                "geh_krig": "",
                "faixa_geh_krig": "",
                "geh_oficial_medido": f"{g_ofc:.4f}" if g_ofc is not None else "",
                "faixa_geh_oficial_medido": fg_ofc,
                "motivo": "ajuste_falhou",
            })
            res_cob_pontos.append({
                "vmda_medido": target.vmda_medido,
                "vmda_krig": None,
                "vmda_oficial": target.vmda_oficial,
                "dias_considerados": None,
                "z": None,
            })

    # 7. Cálculo de métricas pareadas (Decisão 6)
    todas_metricas: list[dict[str, Any]] = []

    # LOOCV - todos
    m_loo_todos = metricas_pareadas(
        res_loo_pontos, esquema="loocv", recorte="todos", semente=semente, r_boot=r_boot
    )
    todas_metricas.extend(m_loo_todos)

    # LOOCV - dias >= 300
    pts_loo_300 = [p for p in res_loo_pontos if p["dias_considerados"] and p["dias_considerados"] >= 300]
    m_loo_300 = metricas_pareadas(
        pts_loo_300, esquema="loocv", recorte="dias_ge_300", semente=semente, r_boot=r_boot
    )
    todas_metricas.extend(m_loo_300)

    # Bloco Corredor - todos
    m_bloco_todos = metricas_pareadas(
        res_bloco_pontos, esquema="bloco_corredor", recorte="todos", semente=semente, r_boot=r_boot
    )
    todas_metricas.extend(m_bloco_todos)

    # Bloco Corredor - dias >= 300
    pts_bloco_300 = [p for p in res_bloco_pontos if p["dias_considerados"] and p["dias_considerados"] >= 300]
    m_bloco_300 = metricas_pareadas(
        pts_bloco_300, esquema="bloco_corredor", recorte="dias_ge_300", semente=semente, r_boot=r_boot
    )
    todas_metricas.extend(m_bloco_300)

    # Cobertura Ciclo - todos
    m_cob_todos = metricas_pareadas(
        res_cob_pontos,
        esquema="cobertura_ciclo",
        recorte="todos",
        semente=semente,
        r_boot=r_boot,
        motivo_padrao="vmd_ciclo_nao_anualizado",
    )
    todas_metricas.extend(m_cob_todos)

    # 8. Tabela de cobertura amostral (Decisão 9)
    linhas_cobertura = gerar_tabela_cobertura(
        linhas_c1=linhas_c1,
        pontos_primarios=pontos_primarios,
        pontos_cobertura=pontos_cobertura,
        linhas_comparacao=linhas_comparacao,
        linhas_casamento=linhas_casamento,
    )

    # 9. Gravação dos 4 CSVs
    saida_csv.parent.mkdir(parents=True, exist_ok=True)

    cols_bench = [
        "esquema", "dobra", "id_posto", "id_pnct", "br", "uf", "dias_considerados",
        "vmda_medido", "vmda_oficial", "y_krig", "var_krig_log", "mu", "vmda_krig",
        "vmda_krig_mediana", "z", "geh_krig", "faixa_geh_krig", "geh_oficial_medido",
        "faixa_geh_oficial_medido", "motivo",
    ]
    with open(saida_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols_bench, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_benchmark)

    cols_var = [
        "esquema", "dobra", "modelo", "pepita", "patamar", "alcance", "sse",
        "n_treino", "n_classes_usadas", "motivo",
    ]
    with open(saida_variogramas, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols_var, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_variogramas)

    cols_met = [
        "esquema", "recorte", "modelo", "metrica", "valor", "ic_inf", "ic_sup", "n", "motivo",
    ]
    with open(saida_metricas, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols_met, lineterminator="\n")
        w.writeheader()
        w.writerows(todas_metricas)

    cols_cob = [
        "br", "n_links_recorte", "n_links_geh_c1", "n_continuos_2025",
        "n_continuos_2025_dias_ge_300", "n_ciclos_cobertura_2025",
        "n_continuos_2025_fora_recorte", "motivo_dominante",
    ]
    with open(saida_cobertura, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols_cob, lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_cobertura)

    # 10. Gravação dos 4 .prov.json
    commit_atual = obter_git_commit(ROOT)
    versoes = obter_versoes()
    entradas_map = {
        "c1": caminho_c1,
        "postos_casamento": caminho_casamento,
        "postos_comparacao": caminho_comparacao,
    }
    constantes_map = {
        "n_classes": N_CLASSES,
        "min_pares": MIN_PARES,
        "r_boot": r_boot,
        "semente": semente,
        "n_min": N_MIN,
        "crs_trabalho": CRS_TRABALHO,
    }

    prov_csv = saida_csv.with_name(saida_csv.stem + ".prov.json")
    prov_var = saida_variogramas.with_name(saida_variogramas.stem + ".prov.json")
    prov_met = saida_metricas.with_name(saida_metricas.stem + ".prov.json")
    prov_cob = saida_cobertura.with_name(saida_cobertura.stem + ".prov.json")

    sha_bench = gravar_prov_json(saida_csv, prov_csv, entradas_map, len(linhas_benchmark), commit_atual, constantes_map, versoes)
    sha_var = gravar_prov_json(saida_variogramas, prov_var, entradas_map, len(linhas_variogramas), commit_atual, constantes_map, versoes)
    sha_met = gravar_prov_json(saida_metricas, prov_met, entradas_map, len(todas_metricas), commit_atual, constantes_map, versoes)
    sha_cob = gravar_prov_json(saida_cobertura, prov_cob, entradas_map, len(linhas_cobertura), commit_atual, constantes_map, versoes)

    return {
        "n_primarios": len(pontos_primarios),
        "n_cobertura": len(pontos_cobertura),
        "linhas_benchmark": len(linhas_benchmark),
        "linhas_metricas": len(todas_metricas),
        "linhas_variogramas": len(linhas_variogramas),
        "linhas_cobertura": len(linhas_cobertura),
        "sha_benchmark": sha_bench,
        "sha_metricas": sha_met,
        "sha_variogramas": sha_var,
        "sha_cobertura": sha_cob,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark limpo de Kriging Ordinário lognormal × modelo oficial (PNCT 2025)"
    )
    parser.add_argument("--c1", type=pathlib.Path, default=DEFAULT_CAMADA_C1_CSV)
    parser.add_argument("--casamento", type=pathlib.Path, default=DEFAULT_POSTOS_CASAMENTO_CSV)
    parser.add_argument("--comparacao", type=pathlib.Path, default=DEFAULT_POSTOS_COMPARACAO_CSV)
    parser.add_argument("--saida-csv", type=pathlib.Path, default=DEFAULT_SAIDA_CSV)
    parser.add_argument("--saida-metricas", type=pathlib.Path, default=DEFAULT_SAIDA_METRICAS_CSV)
    parser.add_argument("--saida-variogramas", type=pathlib.Path, default=DEFAULT_SAIDA_VARIOGRAMAS_CSV)
    parser.add_argument("--saida-cobertura", type=pathlib.Path, default=DEFAULT_SAIDA_COBERTURA_CSV)
    parser.add_argument("--semente", type=int, default=SEMENTE)
    parser.add_argument("--r-boot", type=int, default=R_BOOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 70)
    print("Benchmark limpo Kriging lognormal × Oficial DNIT (PNCT 2025)")
    print("=" * 70)
    res = executar_pipeline(
        caminho_c1=args.c1,
        caminho_casamento=args.casamento,
        caminho_comparacao=args.comparacao,
        saida_csv=args.saida_csv,
        saida_metricas=args.saida_metricas,
        saida_variogramas=args.saida_variogramas,
        saida_cobertura=args.saida_cobertura,
        semente=args.semente,
        r_boot=args.r_boot,
    )
    print(f"Recorte primário:    {res['n_primarios']} postos contínuos")
    print(f"Postos de cobertura: {res['n_cobertura']} ciclos")
    print(f"Benchmark CSV:       {args.saida_csv} ({res['linhas_benchmark']} linhas, sha256: {res['sha_benchmark']})")
    print(f"Métricas CSV:        {args.saida_metricas} ({res['linhas_metricas']} linhas, sha256: {res['sha_metricas']})")
    print(f"Variogramas CSV:     {args.saida_variogramas} ({res['linhas_variogramas']} linhas, sha256: {res['sha_variogramas']})")
    print(f"Cobertura CSV:       {args.saida_cobertura} ({res['linhas_cobertura']} linhas, sha256: {res['sha_cobertura']})")
    print("=" * 70)


if __name__ == "__main__":
    main()

