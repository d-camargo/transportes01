"""Benchmark de Network Kriging × Kriging Euclidiano × Modelo Oficial (PNCT 2025).

Núcleo puro de interpolação geoestatística em malha viária (menor caminho)
com covariância exponencial e validação cruzada para estimativa de VMDa.

Topo stdlib-only. Dependências científicas (numpy, scipy) são importadas
de forma lazy no escopo das funções correspondentes.
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
from collections.abc import Sequence
from typing import Any

from bin.kriging_benchmark_2025 import (
    ModeloVariograma,
    VariogramaEmpirico,
    ajustar_variograma,
    faixa_geh,
    geh,
    metricas,
    variograma_empirico,
)
from bin.kriging_benchmark_limpo_2025 import (
    Dobra,
    PontoRecorte,
    ResultadoAjuste,
    ResultadoMetricas,
    ajustar_dobra,
    calcular_sha256,
    calibracao,
    corrigir_lognormal,
    dobras,
    gravar_prov_json,
    krigar_lognormal,
    obter_git_commit,
    obter_versoes,
    selecionar_recorte,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados"
DEFAULT_PRETESTE_PARES_CSV = DEFAULT_RESULTADOS_DIR / "network_kriging_preteste.csv"
DEFAULT_SNV_POSTOS_CSV = DEFAULT_RESULTADOS_DIR / "snv_corredores_postos.csv"
DEFAULT_POSTOS_CASAMENTO_CSV = DEFAULT_RESULTADOS_DIR / "pnct_postos_casamento.csv"
DEFAULT_POSTOS_COMPARACAO_CSV = DEFAULT_RESULTADOS_DIR / "pnct_postos_vmda_comparacao.csv"
DEFAULT_CAMADA_C1_CSV = DEFAULT_RESULTADOS_DIR / "resultados_kriging_benchmark_2025.csv"
DEFAULT_C2_CSV = DEFAULT_RESULTADOS_DIR / "kriging_benchmark_limpo_2025.csv"

DEFAULT_SAIDA_CSV = DEFAULT_RESULTADOS_DIR / "network_kriging_benchmark_2025.csv"
DEFAULT_SAIDA_METRICAS_CSV = DEFAULT_RESULTADOS_DIR / "network_kriging_benchmark_2025_metricas.csv"
DEFAULT_SAIDA_COBERTURA_CSV = DEFAULT_RESULTADOS_DIR / "network_kriging_benchmark_2025_cobertura.csv"
DEFAULT_SAIDA_VARIOGRAMAS_CSV = DEFAULT_RESULTADOS_DIR / "network_kriging_benchmark_2025_variogramas.csv"

# Constantes do benchmark em rede (Decisões 2, 3, 4, 7)
N_CLASSES: int = 10
MIN_PARES: int = 30
R_BOOT: int = 2000
SEMENTE: int = 20261019
N_MIN: int = 10
TOL_PD: float = 1e-9
TOL_REPRODUCAO_C2: float = 1e-6
CRS_TRABALHO: str = "EPSG:5880"


# ---------------------------------------------------------------------------
# Estruturas de retorno especializadas (Decisões 3, 7)
# ---------------------------------------------------------------------------

class ResultadoPD(tuple):
    """Resultado da checagem de positividade definida de covariância (Decisão 3).
    
    Comporta-se como 2-tupla (pd_ok, min_autovalor) para desempacotamento direto:
        pd_ok, min_eig = checar_pd(D, modelo)
    com propriedades nomeadas e avaliação booleana direta (if checar_pd(...):).
    """

    def __new__(cls, pd_ok: bool, min_autovalor: float) -> ResultadoPD:
        return super().__new__(cls, (bool(pd_ok), float(min_autovalor)))

    @property
    def pd_ok(self) -> bool:
        return self[0]

    @property
    def min_autovalor(self) -> float:
        return self[1]

    def __bool__(self) -> bool:
        return self[0]

    def __repr__(self) -> str:
        return f"ResultadoPD(pd_ok={self.pd_ok}, min_autovalor={self.min_autovalor:.6e})"


class ResultadoBootstrap(dict):
    """Resultado do bootstrap pareado de métricas (Decisão 7).
    
    Suporta acesso por chave dict (res["delta_geh_medio"]) e por atributo
    (res.delta_geh_medio).
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'ResultadoBootstrap' não tem o atributo '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


# ---------------------------------------------------------------------------
# Núcleo puro sobre matriz de distância (Decisões 2, 3, 7)
# ---------------------------------------------------------------------------

def variograma_empirico_d(
    D: Any,
    y: Any,
    n_classes: int = N_CLASSES,
) -> VariogramaEmpirico:
    """Calcula o semivariograma empírico isotrópico a partir de matriz de distância.

    Aplica a mesma regra de classes do C2 (Matheron clássico, classes de largura igual
    até metade da distância máxima observada).

    Aceita:
    - D: matriz quadrada (n, n) de distâncias ou vetor condensado de distâncias (n*(n-1)//2,).
    - y: vetor de valores observados (n,).
    """
    import numpy as np

    D_arr = np.asarray(D, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    n = len(y_arr)

    if n < 2:
        raise ValueError("São necessários pelo menos 2 pontos para variograma")

    if D_arr.ndim == 2:
        if D_arr.shape[0] != n or D_arr.shape[1] != n:
            raise ValueError(f"D deve ser matriz quadrada ({n}, {n}), obtido {D_arr.shape}")
        i_idx, j_idx = np.triu_indices(n, k=1)
        dists = D_arr[i_idx, j_idx]
    elif D_arr.ndim == 1:
        esperado = n * (n - 1) // 2
        if len(D_arr) != esperado:
            raise ValueError(f"D condensada deve ter tamanho {esperado}, obtido {len(D_arr)}")
        dists = D_arr
        i_idx, j_idx = np.triu_indices(n, k=1)
    else:
        raise ValueError(f"D deve ter 1 ou 2 dimensões, obtido {D_arr.ndim}")

    sq_diff = (y_arr[i_idx] - y_arr[j_idx]) ** 2

    d_max = float(np.max(dists))
    if d_max <= 0.0:
        raise ValueError("Todos os pontos são coincidentes (distância máxima é zero)")

    h_max = d_max / 2.0
    bin_edges = np.linspace(0.0, h_max, n_classes + 1)

    h_list: list[float] = []
    gamma_list: list[float] = []
    n_list: list[int] = []

    for k in range(n_classes):
        edge_low = bin_edges[k]
        edge_high = bin_edges[k + 1]
        if k == n_classes - 1:
            mask = (dists >= edge_low) & (dists <= edge_high)
        else:
            mask = (dists >= edge_low) & (dists < edge_high)

        count = int(np.sum(mask))
        if count > 0:
            h_mean = float(np.mean(dists[mask]))
            gamma_val = float(np.sum(sq_diff[mask]) / (2.0 * count))
            h_list.append(h_mean)
            gamma_list.append(gamma_val)
            n_list.append(count)

    return VariogramaEmpirico(
        h=np.array(h_list, dtype=float),
        gamma=np.array(gamma_list, dtype=float),
        n_pares=np.array(n_list, dtype=int),
    )


def ajustar_dobra_d(
    D: Any,
    y: Any,
    n_classes: int = N_CLASSES,
    min_pares: int = MIN_PARES,
) -> ResultadoAjuste:
    """Ajusta modelo exponencial de semivariograma sobre matriz de distância (Decisões 2, 3).

    Filtra classes de distância com contagem de pares inferior a min_pares (MIN_PARES = 30).
    Ajusta apenas a família exponencial (Decisão 3).
    Se restarem menos de 3 classes válidas ou o otimizador não convergir,
    retorna ResultadoAjuste(modelo=None, motivo='ajuste_falhou').
    """
    import numpy as np

    D_arr = np.asarray(D, dtype=float)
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
        ve = variograma_empirico_d(D_arr, y_arr, n_classes=n_classes)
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

        modelo = ajustar_variograma(h_fil, gamma_fil, n_pares_fil, modelos=("exponencial",))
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


def krigar_lognormal_d(
    D_obs: Any,
    y_obs: Any,
    d_alvo: Any,
    modelo: ModeloVariograma | Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Executa Kriging Ordinário a partir de matrizes de distância com correção lognormal.

    Sistema (n+1) x (n+1) com multiplicador de Lagrange:
    [ Γ   1 ] [ λ ] = [ γ_0 ]
    [ 1^T 0 ] [ μ ]   [  1  ]

    Argumentos:
    - D_obs: matriz (n, n) de distâncias entre os pontos de treino.
    - y_obs: valores observados em escala log nos pontos de treino (n,).
    - d_alvo: vetor (n,) de distâncias do alvo aos pontos de treino (ou matriz (n, m)).
    - modelo: ModeloVariograma ajustado com método .gamma(h).

    Retorna:
    (y_est, var_krig, mu, vmda_krig, vmda_krig_mediana)
    """
    import numpy as np

    D_o = np.asarray(D_obs, dtype=float)
    y_o = np.asarray(y_obs, dtype=float).ravel()
    d_t = np.asarray(d_alvo, dtype=float)

    n = len(y_o)
    if D_o.shape != (n, n):
        raise ValueError(f"D_obs deve ter formato ({n}, {n}), obtido {D_o.shape}")

    is_1d_target = d_t.ndim == 1
    if is_1d_target:
        if len(d_t) != n:
            raise ValueError(f"d_alvo 1D deve ter tamanho {n}, obtido {len(d_t)}")
        d_t_mat = d_t[:, None]
        m = 1
    else:
        if d_t.shape[0] != n:
            if d_t.shape[1] == n:
                d_t_mat = d_t.T
            else:
                raise ValueError(f"d_alvo deve ter dimensão de treino {n}, obtido {d_t.shape}")
        else:
            d_t_mat = d_t
        m = d_t_mat.shape[1]

    gamma_func = getattr(modelo, "gamma", modelo)

    A = np.zeros((n + 1, n + 1), dtype=float)
    A[:n, :n] = gamma_func(D_o)
    np.fill_diagonal(A[:n, :n], 0.0)
    A[:n, n] = 1.0
    A[n, :n] = 1.0
    A[n, n] = 0.0

    B = np.zeros((n + 1, m), dtype=float)
    B[:n, :] = gamma_func(d_t_mat)
    B[n, :] = 1.0

    W = np.linalg.solve(A, B)
    lambdas = W[:n, :]
    mu = W[n, :]

    z_est = np.dot(y_o, lambdas)
    var_krig = np.sum(lambdas * B[:n, :], axis=0) + mu
    var_krig = np.maximum(0.0, var_krig)

    vmda_krig = np.exp(z_est + var_krig / 2.0 - mu)
    vmda_krig_mediana = np.exp(z_est)

    if is_1d_target:
        return (
            float(z_est[0]),
            float(var_krig[0]),
            float(mu[0]),
            float(vmda_krig[0]),
            float(vmda_krig_mediana[0]),
        )

    return (z_est, var_krig, mu, vmda_krig, vmda_krig_mediana)


def checar_pd(
    D_ou_C: Any,
    modelo: ModeloVariograma | Any = None,
    tol_pd: float = TOL_PD,
) -> ResultadoPD:
    """Verifica positividade definida da matriz de covariância (Decisão 3).

    Se modelo for informado:
        monta C = patamar - γ(D) com efeito pepita na diagonal (C_ii = patamar).
    Se modelo for None:
        assume que D_ou_C já é a matriz de covariância C.

    Calcula min_autovalor = eigvalsh(C).min().
    Critério da Decisão 3:
        falha se min_autovalor < -TOL_PD * traço(C).
    """
    import numpy as np
    from scipy.linalg import eigvalsh

    arr = np.asarray(D_ou_C, dtype=float)
    if modelo is not None:
        patamar = float(getattr(modelo, "patamar", 0.0))
        gamma_func = getattr(modelo, "gamma", modelo)
        C = patamar - gamma_func(arr)
        np.fill_diagonal(C, patamar)
    else:
        C = arr

    # Simetrização para estabilidade numérica
    C_sym = 0.5 * (C + C.T)
    autovalores = eigvalsh(C_sym)
    min_autovalor = float(np.min(autovalores))
    tr = float(np.trace(C_sym))

    limiar = -float(tol_pd) * abs(tr) if tr != 0.0 else -float(tol_pd)
    pd_ok = bool(min_autovalor >= limiar)

    return ResultadoPD(pd_ok, min_autovalor)


def delta_pareado_bootstrap(
    medido_ou_rede: Any,
    pred_rede_ou_comp: Any = None,
    pred_comp: Any = None,
    *,
    r_boot: int = R_BOOT,
    semente: int = SEMENTE,
    n_min: int = N_MIN,
) -> ResultadoBootstrap:
    """Calcula diferenças pareadas e intervalos de confiança por bootstrap (Decisão 7).

    Convenção de sinal da Decisão 6:
        delta_geh = geh_rede - geh_comparador
    de modo que um valor negativo favorece a rede.

    Aceita:
    - (medido, pred_rede, pred_comp): calcula delta_geh_medio, delta_rmse, delta_mae,
      seus ICs 95% e n_rede_melhor_geh.
    - (geh_rede, geh_comp): calcula delta_geh_medio, seu IC 95% e n_rede_melhor_geh.
    - (delta_geh,): calcula delta_geh_medio e seu IC 95%.
    """
    import numpy as np

    # Caso 1: 3 argumentos (medido, pred_rede, pred_comp)
    if pred_rede_ou_comp is not None and pred_comp is not None:
        med_raw = np.asarray(medido_ou_rede, dtype=float)
        rede_raw = np.asarray(pred_rede_ou_comp, dtype=float)
        comp_raw = np.asarray(pred_comp, dtype=float)

        mask = (~np.isnan(med_raw)) & (~np.isnan(rede_raw)) & (~np.isnan(comp_raw))
        med = med_raw[mask]
        rede = rede_raw[mask]
        comp = comp_raw[mask]
        n = len(med)

        if n < n_min:
            return ResultadoBootstrap(
                delta_geh_medio=None,
                delta_geh=None,
                ic_delta_geh=(None, None),
                ic_inf_geh=None,
                ic_sup_geh=None,
                delta_rmse=None,
                ic_delta_rmse=(None, None),
                delta_mae=None,
                ic_delta_mae=(None, None),
                n_rede_melhor_geh=None,
                n=n,
                motivo="n_insuficiente",
            )

        diff_r = rede - med
        soma_r = rede + med
        geh_r = np.where(soma_r > 0, np.sqrt(2.0 * (diff_r**2) / soma_r), np.nan)

        diff_c = comp - med
        soma_c = comp + med
        geh_c = np.where(soma_c > 0, np.sqrt(2.0 * (diff_c**2) / soma_c), np.nan)

        delta_geh = geh_r - geh_c
        delta_geh_medio = float(np.mean(delta_geh))
        n_rede_melhor_geh = int(np.sum(geh_r < geh_c))

        err_r = rede - med
        err_c = comp - med
        rmse_r = float(np.sqrt(np.mean(err_r**2)))
        rmse_c = float(np.sqrt(np.mean(err_c**2)))
        delta_rmse = rmse_r - rmse_c

        mae_r = float(np.mean(np.abs(err_r)))
        mae_c = float(np.mean(np.abs(err_c)))
        delta_mae = mae_r - mae_c

        rng = np.random.default_rng(semente)
        idx = rng.integers(0, n, size=(r_boot, n))

        delta_geh_b = np.mean(delta_geh[idx], axis=1)

        err_r_b = err_r[idx]
        err_c_b = err_c[idx]
        rmse_r_b = np.sqrt(np.mean(err_r_b**2, axis=1))
        rmse_c_b = np.sqrt(np.mean(err_c_b**2, axis=1))
        delta_rmse_b = rmse_r_b - rmse_c_b

        mae_r_b = np.mean(np.abs(err_r_b), axis=1)
        mae_c_b = np.mean(np.abs(err_c_b), axis=1)
        delta_mae_b = mae_r_b - mae_c_b

        ic_geh = (
            float(np.percentile(delta_geh_b, 2.5)),
            float(np.percentile(delta_geh_b, 97.5)),
        )
        ic_rmse = (
            float(np.percentile(delta_rmse_b, 2.5)),
            float(np.percentile(delta_rmse_b, 97.5)),
        )
        ic_mae = (
            float(np.percentile(delta_mae_b, 2.5)),
            float(np.percentile(delta_mae_b, 97.5)),
        )

        return ResultadoBootstrap(
            delta_geh_medio=delta_geh_medio,
            delta_geh=delta_geh_medio,
            ic_delta_geh=ic_geh,
            ic_inf_geh=ic_geh[0],
            ic_sup_geh=ic_geh[1],
            delta_rmse=delta_rmse,
            ic_delta_rmse=ic_rmse,
            delta_mae=delta_mae,
            ic_delta_mae=ic_mae,
            n_rede_melhor_geh=n_rede_melhor_geh,
            n=n,
            motivo="",
        )

    # Caso 2: 2 argumentos (geh_rede, geh_comp)
    elif pred_rede_ou_comp is not None and pred_comp is None:
        geh_r_raw = np.asarray(medido_ou_rede, dtype=float)
        geh_c_raw = np.asarray(pred_rede_ou_comp, dtype=float)
        mask = (~np.isnan(geh_r_raw)) & (~np.isnan(geh_c_raw))
        geh_r = geh_r_raw[mask]
        geh_c = geh_c_raw[mask]
        n = len(geh_r)

        if n < n_min:
            return ResultadoBootstrap(
                delta_geh_medio=None,
                delta_geh=None,
                ic_delta_geh=(None, None),
                ic_inf_geh=None,
                ic_sup_geh=None,
                delta_rmse=None,
                ic_delta_rmse=(None, None),
                delta_mae=None,
                ic_delta_mae=(None, None),
                n_rede_melhor_geh=None,
                n=n,
                motivo="n_insuficiente",
            )

        delta_geh = geh_r - geh_c
        delta_geh_medio = float(np.mean(delta_geh))
        n_rede_melhor_geh = int(np.sum(geh_r < geh_c))

        rng = np.random.default_rng(semente)
        idx = rng.integers(0, n, size=(r_boot, n))
        delta_geh_b = np.mean(delta_geh[idx], axis=1)

        ic_geh = (
            float(np.percentile(delta_geh_b, 2.5)),
            float(np.percentile(delta_geh_b, 97.5)),
        )

        return ResultadoBootstrap(
            delta_geh_medio=delta_geh_medio,
            delta_geh=delta_geh_medio,
            ic_delta_geh=ic_geh,
            ic_inf_geh=ic_geh[0],
            ic_sup_geh=ic_geh[1],
            delta_rmse=None,
            ic_delta_rmse=(None, None),
            delta_mae=None,
            ic_delta_mae=(None, None),
            n_rede_melhor_geh=n_rede_melhor_geh,
            n=n,
            motivo="",
        )

    # Caso 3: 1 argumento (delta_geh já subtraído)
    else:
        d_raw = np.asarray(medido_ou_rede, dtype=float)
        delta_geh = d_raw[~np.isnan(d_raw)]
        n = len(delta_geh)

        if n < n_min:
            return ResultadoBootstrap(
                delta_geh_medio=None,
                delta_geh=None,
                ic_delta_geh=(None, None),
                ic_inf_geh=None,
                ic_sup_geh=None,
                delta_rmse=None,
                ic_delta_rmse=(None, None),
                delta_mae=None,
                ic_delta_mae=(None, None),
                n_rede_melhor_geh=None,
                n=n,
                motivo="n_insuficiente",
            )

        delta_geh_medio = float(np.mean(delta_geh))
        rng = np.random.default_rng(semente)
        idx = rng.integers(0, n, size=(r_boot, n))
        delta_geh_b = np.mean(delta_geh[idx], axis=1)

        ic_geh = (
            float(np.percentile(delta_geh_b, 2.5)),
            float(np.percentile(delta_geh_b, 97.5)),
        )

        return ResultadoBootstrap(
            delta_geh_medio=delta_geh_medio,
            delta_geh=delta_geh_medio,
            ic_delta_geh=ic_geh,
            ic_inf_geh=ic_geh[0],
            ic_sup_geh=ic_geh[1],
            delta_rmse=None,
            ic_delta_rmse=(None, None),
            delta_mae=None,
            ic_delta_mae=(None, None),
            n_rede_melhor_geh=None,
            n=n,
            motivo="",
        )


# ---------------------------------------------------------------------------
# Colunas dos artefatos versionados (Decisões 6, 7, 8, 10)
# ---------------------------------------------------------------------------

COLUNAS_BENCHMARK: list[str] = [
    "esquema",
    "recorte",
    "dobra",
    "id_posto",
    "id_pnct",
    "br",
    "uf",
    "snv_distante",
    "n_candidatos_snv",
    "nao_simulavel",
    "classifica_link",
    "superposto",
    "vmda_medido",
    "vmda_oficial",
    # rede_exp
    "y_rede_exp",
    "var_rede_exp",
    "mu_rede_exp",
    "vmda_rede_exp",
    "vmda_rede_exp_mediana",
    "z_rede_exp",
    "geh_rede_exp",
    "faixa_rede_exp",
    "motivo_rede_exp",
    # euclid_c2
    "y_euclid_c2",
    "var_euclid_c2",
    "mu_euclid_c2",
    "vmda_euclid_c2",
    "vmda_euclid_c2_mediana",
    "z_euclid_c2",
    "geh_euclid_c2",
    "faixa_euclid_c2",
    "motivo_euclid_c2",
    # euclid_exp
    "y_euclid_exp",
    "var_euclid_exp",
    "mu_euclid_exp",
    "vmda_euclid_exp",
    "vmda_euclid_exp_mediana",
    "z_euclid_exp",
    "geh_euclid_exp",
    "faixa_euclid_exp",
    "motivo_euclid_exp",
    # oficial e deltas
    "geh_oficial",
    "faixa_oficial",
    "delta_geh_rede_vs_euclid_c2",
    "delta_geh_rede_vs_euclid_exp",
    "delta_geh_rede_vs_oficial",
]

COLUNAS_METRICAS: list[str] = [
    "esquema",
    "recorte",
    "modelo",
    "metrica",
    "valor",
    "ic_inf",
    "ic_sup",
    "n",
    "motivo",
]

COLUNAS_COBERTURA: list[str] = [
    "esquema",
    "recorte",
    "modelo",
    "n",
    "media_z",
    "var_z",
    "cobertura_90",
    "cobertura_95",
    "nominal_90",
    "nominal_95",
    "motivo",
]

COLUNAS_VARIOGRAMAS: list[str] = [
    "esquema",
    "recorte",
    "dobra",
    "modelo",
    "familia",
    "pepita",
    "patamar",
    "alcance",
    "sse",
    "n_treino",
    "n_classes_usadas",
    "min_autovalor",
    "pd_ok",
    "motivo",
]


# ---------------------------------------------------------------------------
# Funções de carregamento, marcas e proveniência (Decisões 1, 5, 8, 10, 11)
# ---------------------------------------------------------------------------

def carregar_rede_e_guardas(
    caminho_preteste: pathlib.Path,
    pontos_recorte: Sequence[PontoRecorte],
) -> tuple[Any, Any, dict[str, int]]:
    """Carrega matrizes de distâncias pela rede e euclidiana com guardas duras (Decisão 1).

    Lê network_kriging_preteste.csv sem recalcular o grafo:
    - Exatamente 528 pares.
    - Todos os pares conectados (conectado == 1) e em c01 (componente_a == componente_b == c01).
    - Conjunto de postos nos pares coincide exatamente com os 33 postos do recorte.
    - Matrizes 33x33 simétricas com diagonal zero.
    """
    import numpy as np

    pontos_esperados = {p.id_posto for p in pontos_recorte}
    if len(pontos_esperados) != 33:
        raise ValueError(f"Esperados 33 postos no recorte, obtido {len(pontos_esperados)}")

    postos_ordenados = sorted(pontos_esperados)
    id_to_idx = {p: i for i, p in enumerate(postos_ordenados)}

    n = len(postos_ordenados)
    D_rede = np.zeros((n, n), dtype=float)
    D_euclid = np.zeros((n, n), dtype=float)

    pares_lidos = 0
    postos_encontrados: set[str] = set()

    with open(caminho_preteste, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            pares_lidos += 1
            id_a = str(r.get("id_posto_a", "")).strip()
            id_b = str(r.get("id_posto_b", "")).strip()
            conectado = str(r.get("conectado", "")).strip()
            comp_a = str(r.get("componente_a", "")).strip()
            comp_b = str(r.get("componente_b", "")).strip()

            if conectado != "1":
                raise ValueError(f"Guarda Decisão 1 violada: par ({id_a}, {id_b}) não conectado")
            if comp_a != "c01" or comp_b != "c01":
                raise ValueError(
                    f"Guarda Decisão 1 violada: par ({id_a}, {id_b}) fora de c01 ({comp_a}, {comp_b})"
                )
            if id_a not in id_to_idx or id_b not in id_to_idx:
                raise ValueError(
                    f"Guarda Decisão 1 violada: par ({id_a}, {id_b}) não pertence ao conjunto do C2"
                )

            postos_encontrados.add(id_a)
            postos_encontrados.add(id_b)

            d_rede = float(r["d_rede_m"])
            d_euclid = float(r["d_euclid_posto_m"])

            i, j = id_to_idx[id_a], id_to_idx[id_b]
            D_rede[i, j] = D_rede[j, i] = d_rede
            D_euclid[i, j] = D_euclid[j, i] = d_euclid

    if pares_lidos != 528:
        raise ValueError(f"Guarda Decisão 1 violada: esperados 528 pares, lidos {pares_lidos}")
    if postos_encontrados != pontos_esperados:
        raise ValueError(
            f"Guarda Decisão 1 violada: postos nos pares divergem do recorte: {postos_encontrados ^ pontos_esperados}"
        )
    if not np.allclose(D_rede, D_rede.T, atol=1e-6):
        raise ValueError("Guarda Decisão 1 violada: D_rede não é simétrica")
    if not np.allclose(np.diag(D_rede), 0.0, atol=1e-6):
        raise ValueError("Guarda Decisão 1 violada: diagonal de D_rede não é zero")
    if not np.allclose(D_euclid, D_euclid.T, atol=1e-6):
        raise ValueError("Guarda Decisão 1 violada: D_euclid não é simétrica")
    if not np.allclose(np.diag(D_euclid), 0.0, atol=1e-6):
        raise ValueError("Guarda Decisão 1 violada: diagonal de D_euclid não é zero")

    return D_rede, D_euclid, id_to_idx


def carregar_marcas(
    caminho_snv_postos: pathlib.Path,
    caminho_casamento: pathlib.Path,
) -> dict[str, dict[str, Any]]:
    """Carrega as marcas da crítica para os postos do recorte (Decisões 5 e 6)."""
    marcas: dict[str, dict[str, Any]] = {}

    with open(caminho_snv_postos, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            id_p = str(r["id_posto"]).strip()
            marcas[id_p] = {
                "n_candidatos_snv": int(r["n_candidatos_snv"]),
                "classifica_link": str(r["classifica_link"]).strip(),
                "superposto": int(r["superposto"]),
                "snv_distante": 0,
                "nao_simulavel": 1 if str(r["classifica_link"]).strip() == "Não Simulável" else 0,
            }

    with open(caminho_casamento, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if str(r.get("ano_camada", "")).strip() != "2025":
                continue
            id_p = str(r.get("id_posto", "")).strip()
            if id_p in marcas:
                snv_dist = int(r.get("snv_distante", 0))
                marcas[id_p]["snv_distante"] = snv_dist
                classif = str(r.get("classifica_link", marcas[id_p]["classifica_link"])).strip()
                marcas[id_p]["nao_simulavel"] = 1 if classif == "Não Simulável" else 0

    return marcas


def computar_leitura(
    ic_loo: tuple[float | None, float | None],
    ic_bloco: tuple[float | None, float | None],
) -> str:
    """Aplica a regra mecânica de veredito / leitura da Decisão 9.

    - 'ganho_rede': quando ic_sup < 0 tanto em loocv quanto em bloco_corredor.
    - 'pior_rede': quando ic_inf > 0 nos dois esquemas.
    - 'sem_diferenca_demonstrada': em qualquer outro caso.
    """
    inf_l, sup_l = ic_loo
    inf_b, sup_b = ic_bloco
    if inf_l is None or sup_l is None or inf_b is None or sup_b is None:
        return "sem_diferenca_demonstrada"
    if sup_l < 0.0 and sup_b < 0.0:
        return "ganho_rede"
    if inf_l > 0.0 and inf_b > 0.0:
        return "pior_rede"
    return "sem_diferenca_demonstrada"


def escrever_csv(
    caminho: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[dict[str, Any]],
) -> None:
    """Escreve linhas em arquivo CSV formatado em UTF-8 com quebras Unix."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(colunas), lineterminator="\n")
        writer.writeheader()
        for r in linhas:
            writer.writerow({c: r.get(c, "") for c in colunas})


# ---------------------------------------------------------------------------
# Pipeline completo do benchmark em rede (Decisões 1, 4 a 11)
# ---------------------------------------------------------------------------

def executar_pipeline(
    caminho_preteste: pathlib.Path = DEFAULT_PRETESTE_PARES_CSV,
    caminho_snv_postos: pathlib.Path = DEFAULT_SNV_POSTOS_CSV,
    caminho_casamento: pathlib.Path = DEFAULT_POSTOS_CASAMENTO_CSV,
    caminho_comparacao: pathlib.Path = DEFAULT_POSTOS_COMPARACAO_CSV,
    caminho_c1: pathlib.Path = DEFAULT_CAMADA_C1_CSV,
    caminho_c2: pathlib.Path = DEFAULT_C2_CSV,
    saida_csv: pathlib.Path = DEFAULT_SAIDA_CSV,
    saida_metricas: pathlib.Path = DEFAULT_SAIDA_METRICAS_CSV,
    saida_cobertura: pathlib.Path = DEFAULT_SAIDA_COBERTURA_CSV,
    saida_variogramas: pathlib.Path = DEFAULT_SAIDA_VARIOGRAMAS_CSV,
    semente: int = SEMENTE,
    r_boot: int = R_BOOT,
) -> dict[str, Any]:
    """Executa o pipeline completo do benchmark em rede viária."""
    import numpy as np
    import pyproj

    # 1. Lê o recorte com selecionar_recorte
    with open(caminho_comparacao, encoding="utf-8") as f:
        linhas_comp = list(csv.DictReader(f))
    with open(caminho_casamento, encoding="utf-8") as f:
        linhas_cas = list(csv.DictReader(f))
    with open(caminho_c1, encoding="utf-8") as f:
        linhas_c1 = list(csv.DictReader(f))

    pontos_primarios = selecionar_recorte(linhas_comp, linhas_cas, linhas_c1)
    if len(pontos_primarios) != 33:
        raise ValueError(f"Esperados 33 postos contínuos no recorte C2, obtido {len(pontos_primarios)}")

    # Projeção EPSG:5880
    transformer = pyproj.Transformer.from_crs("EPSG:4326", CRS_TRABALHO, always_xy=True)
    for p in pontos_primarios:
        x, y = transformer.transform(p.lon, p.lat)
        p.x = float(x)
        p.y = float(y)
        p.y_log = math.log(p.vmda_medido)

    # 2. Lê a matriz de rede com as guardas da Decisão 1
    D_rede, D_euclid, id_to_idx = carregar_rede_e_guardas(caminho_preteste, pontos_primarios)

    # 3. Lê as marcas
    marcas = carregar_marcas(caminho_snv_postos, caminho_casamento)

    # Contagem de critérios de exclusão (Decisão 5)
    n_excl_dist = 0
    n_excl_multi = 0
    n_excl_nao_sim = 0
    pontos_sem_ambiguos: list[PontoRecorte] = []

    for p in pontos_primarios:
        m = marcas[p.id_posto]
        e_dist = bool(m["snv_distante"] == 1)
        e_multi = bool(m["n_candidatos_snv"] > 1)
        e_nao_sim = bool(m["classifica_link"] == "Não Simulável")

        if e_dist:
            n_excl_dist += 1
        if e_multi:
            n_excl_multi += 1
        if e_nao_sim:
            n_excl_nao_sim += 1

        if not (e_dist or e_multi or e_nao_sim):
            pontos_sem_ambiguos.append(p)

    n_excl_total = len(pontos_primarios) - len(pontos_sem_ambiguos)
    if len(pontos_sem_ambiguos) != 25 or n_excl_total != 8:
        raise ValueError(
            f"Guarda Decisão 5 violada: esperados 25 postos sem ambíguos (8 excluídos), "
            f"obtido {len(pontos_sem_ambiguos)} ({n_excl_total} excluídos)"
        )

    # 4. Roda loocv e bloco_corredor × todos e sem_ambiguos para os três modelos de kriging
    linhas_benchmark: list[dict[str, Any]] = []
    linhas_variogramas: list[dict[str, Any]] = []

    recortes_map = [
        ("todos", pontos_primarios),
        ("sem_ambiguos", pontos_sem_ambiguos),
    ]
    esquemas = ["loocv", "bloco_corredor"]

    for nome_recorte, pts in recortes_map:
        for esq in esquemas:
            dobras_esq = dobras(pts, esq)
            for d in dobras_esq:
                # Dados de treino
                xy_tr = np.array([[pt.x, pt.y] for pt in d.treino], dtype=float)
                y_tr = np.array([pt.y_log for pt in d.treino], dtype=float)
                tr_idx = [id_to_idx[pt.id_posto] for pt in d.treino]

                # (a) euclid_c2 (mesma lógica do C2)
                res_c2 = ajustar_dobra(xy_tr, y_tr, n_classes=N_CLASSES, min_pares=MIN_PARES)
                mod_c2 = res_c2.modelo
                linhas_variogramas.append({
                    "esquema": esq,
                    "recorte": nome_recorte,
                    "dobra": d.nome,
                    "modelo": "euclid_c2",
                    "familia": mod_c2.tipo if mod_c2 else "",
                    "pepita": f"{mod_c2.pepita:.4f}" if mod_c2 else "",
                    "patamar": f"{mod_c2.patamar:.4f}" if mod_c2 else "",
                    "alcance": f"{mod_c2.alcance:.4f}" if mod_c2 else "",
                    "sse": f"{mod_c2.sse:.6f}" if mod_c2 else "",
                    "n_treino": res_c2.n_treino,
                    "n_classes_usadas": res_c2.n_classes_usadas,
                    "min_autovalor": "",
                    "pd_ok": "",
                    "motivo": res_c2.motivo or "",
                })

                # (b) euclid_exp (exponencial sobre D_euclid)
                D_eu_tr = D_euclid[np.ix_(tr_idx, tr_idx)]
                res_ee = ajustar_dobra_d(D_eu_tr, y_tr, n_classes=N_CLASSES, min_pares=MIN_PARES)
                mod_ee = res_ee.modelo
                if mod_ee is not None:
                    pd_ee = checar_pd(D_euclid, mod_ee, tol_pd=TOL_PD)
                    min_eig_ee = f"{pd_ee.min_autovalor:.6e}"
                    pd_ok_ee = "1" if pd_ee.pd_ok else "0"
                    motivo_ee = "" if pd_ee.pd_ok else "covariancia_nao_pd"
                else:
                    pd_ee = None
                    min_eig_ee = ""
                    pd_ok_ee = ""
                    motivo_ee = res_ee.motivo or "ajuste_falhou"

                linhas_variogramas.append({
                    "esquema": esq,
                    "recorte": nome_recorte,
                    "dobra": d.nome,
                    "modelo": "euclid_exp",
                    "familia": mod_ee.tipo if mod_ee else "",
                    "pepita": f"{mod_ee.pepita:.4f}" if mod_ee else "",
                    "patamar": f"{mod_ee.patamar:.4f}" if mod_ee else "",
                    "alcance": f"{mod_ee.alcance:.4f}" if mod_ee else "",
                    "sse": f"{mod_ee.sse:.6f}" if mod_ee else "",
                    "n_treino": res_ee.n_treino,
                    "n_classes_usadas": res_ee.n_classes_usadas,
                    "min_autovalor": min_eig_ee,
                    "pd_ok": pd_ok_ee,
                    "motivo": motivo_ee,
                })

                # (c) rede_exp (exponencial sobre D_rede)
                D_re_tr = D_rede[np.ix_(tr_idx, tr_idx)]
                res_re = ajustar_dobra_d(D_re_tr, y_tr, n_classes=N_CLASSES, min_pares=MIN_PARES)
                mod_re = res_re.modelo
                if mod_re is not None:
                    pd_re = checar_pd(D_rede, mod_re, tol_pd=TOL_PD)
                    min_eig_re = f"{pd_re.min_autovalor:.6e}"
                    pd_ok_re = "1" if pd_re.pd_ok else "0"
                    motivo_re = "" if pd_re.pd_ok else "covariancia_nao_pd"
                else:
                    pd_re = None
                    min_eig_re = ""
                    pd_ok_re = ""
                    motivo_re = res_re.motivo or "ajuste_falhou"

                linhas_variogramas.append({
                    "esquema": esq,
                    "recorte": nome_recorte,
                    "dobra": d.nome,
                    "modelo": "rede_exp",
                    "familia": mod_re.tipo if mod_re else "",
                    "pepita": f"{mod_re.pepita:.4f}" if mod_re else "",
                    "patamar": f"{mod_re.patamar:.4f}" if mod_re else "",
                    "alcance": f"{mod_re.alcance:.4f}" if mod_re else "",
                    "sse": f"{mod_re.sse:.6f}" if mod_re else "",
                    "n_treino": res_re.n_treino,
                    "n_classes_usadas": res_re.n_classes_usadas,
                    "min_autovalor": min_eig_re,
                    "pd_ok": pd_ok_re,
                    "motivo": motivo_re,
                })

                # Predição em cada ponto de teste
                for target in d.teste:
                    t_idx = id_to_idx[target.id_posto]
                    m_info = marcas[target.id_posto]

                    g_ofc = geh(target.vmda_oficial, target.vmda_medido)
                    fg_ofc = faixa_geh(g_ofc) or ""

                    # Predição euclid_c2
                    if mod_c2 is not None:
                        y_c2, var_c2, mu_c2, vk_c2, vkm_c2 = krigar_lognormal(
                            xy_tr, y_tr, [target.x, target.y], mod_c2
                        )
                        y_c2_f = float(y_c2)
                        var_c2_f = float(var_c2)
                        mu_c2_f = float(mu_c2)
                        vk_c2_f = float(vk_c2)
                        vkm_c2_f = float(vkm_c2)
                        sigma_c2 = math.sqrt(var_c2_f) if var_c2_f > 0.0 else 0.0
                        z_c2_f = (target.y_log - y_c2_f) / sigma_c2 if sigma_c2 > 0.0 else None
                        gk_c2_f = geh(vk_c2_f, target.vmda_medido)
                        fg_c2 = faixa_geh(gk_c2_f) or ""
                        motivo_c2_pt = ""
                    else:
                        y_c2_f = var_c2_f = mu_c2_f = vk_c2_f = vkm_c2_f = z_c2_f = gk_c2_f = None
                        fg_c2 = ""
                        motivo_c2_pt = res_c2.motivo or "ajuste_falhou"

                    # Predição euclid_exp
                    if mod_ee is not None and pd_ee is not None and pd_ee.pd_ok:
                        d_alvo_ee = D_euclid[tr_idx, t_idx]
                        y_ee, var_ee, mu_ee, vk_ee, vkm_ee = krigar_lognormal_d(
                            D_eu_tr, y_tr, d_alvo_ee, mod_ee
                        )
                        y_ee_f = float(y_ee)
                        var_ee_f = float(var_ee)
                        mu_ee_f = float(mu_ee)
                        vk_ee_f = float(vk_ee)
                        vkm_ee_f = float(vkm_ee)
                        sigma_ee = math.sqrt(var_ee_f) if var_ee_f > 0.0 else 0.0
                        z_ee_f = (target.y_log - y_ee_f) / sigma_ee if sigma_ee > 0.0 else None
                        gk_ee_f = geh(vk_ee_f, target.vmda_medido)
                        fg_ee = faixa_geh(gk_ee_f) or ""
                        motivo_ee_pt = ""
                    else:
                        y_ee_f = var_ee_f = mu_ee_f = vk_ee_f = vkm_ee_f = z_ee_f = gk_ee_f = None
                        fg_ee = ""
                        motivo_ee_pt = motivo_ee

                    # Predição rede_exp
                    if mod_re is not None and pd_re is not None and pd_re.pd_ok:
                        d_alvo_re = D_rede[tr_idx, t_idx]
                        y_re, var_re, mu_re, vk_re, vkm_re = krigar_lognormal_d(
                            D_re_tr, y_tr, d_alvo_re, mod_re
                        )
                        y_re_f = float(y_re)
                        var_re_f = float(var_re)
                        mu_re_f = float(mu_re)
                        vk_re_f = float(vk_re)
                        vkm_re_f = float(vkm_re)
                        sigma_re = math.sqrt(var_re_f) if var_re_f > 0.0 else 0.0
                        z_re_f = (target.y_log - y_re_f) / sigma_re if sigma_re > 0.0 else None
                        gk_re_f = geh(vk_re_f, target.vmda_medido)
                        fg_re = faixa_geh(gk_re_f) or ""
                        motivo_re_pt = ""
                    else:
                        y_re_f = var_re_f = mu_re_f = vk_re_f = vkm_re_f = z_re_f = gk_re_f = None
                        fg_re = ""
                        motivo_re_pt = motivo_re

                    # Deltas
                    delta_c2 = f"{gk_re_f - gk_c2_f:.4f}" if (gk_re_f is not None and gk_c2_f is not None) else ""
                    delta_ee = f"{gk_re_f - gk_ee_f:.4f}" if (gk_re_f is not None and gk_ee_f is not None) else ""
                    delta_ofc = f"{gk_re_f - g_ofc:.4f}" if (gk_re_f is not None and g_ofc is not None) else ""

                    linhas_benchmark.append({
                        "esquema": esq,
                        "recorte": nome_recorte,
                        "dobra": d.nome,
                        "id_posto": target.id_posto,
                        "id_pnct": target.id_pnct,
                        "br": target.br,
                        "uf": target.uf,
                        "snv_distante": m_info["snv_distante"],
                        "n_candidatos_snv": m_info["n_candidatos_snv"],
                        "nao_simulavel": m_info["nao_simulavel"],
                        "classifica_link": m_info["classifica_link"],
                        "superposto": m_info["superposto"],
                        "vmda_medido": f"{target.vmda_medido:.2f}",
                        "vmda_oficial": f"{target.vmda_oficial:.2f}",
                        # rede_exp
                        "y_rede_exp": f"{y_re_f:.4f}" if y_re_f is not None else "",
                        "var_rede_exp": f"{var_re_f:.4f}" if var_re_f is not None else "",
                        "mu_rede_exp": f"{mu_re_f:.4f}" if mu_re_f is not None else "",
                        "vmda_rede_exp": f"{vk_re_f:.4f}" if vk_re_f is not None else "",
                        "vmda_rede_exp_mediana": f"{vkm_re_f:.4f}" if vkm_re_f is not None else "",
                        "z_rede_exp": f"{z_re_f:.4f}" if z_re_f is not None else "",
                        "geh_rede_exp": f"{gk_re_f:.4f}" if gk_re_f is not None else "",
                        "faixa_rede_exp": fg_re,
                        "motivo_rede_exp": motivo_re_pt,
                        # euclid_c2
                        "y_euclid_c2": f"{y_c2_f:.4f}" if y_c2_f is not None else "",
                        "var_euclid_c2": f"{var_c2_f:.4f}" if var_c2_f is not None else "",
                        "mu_euclid_c2": f"{mu_c2_f:.4f}" if mu_c2_f is not None else "",
                        "vmda_euclid_c2": f"{vk_c2_f:.4f}" if vk_c2_f is not None else "",
                        "vmda_euclid_c2_mediana": f"{vkm_c2_f:.4f}" if vkm_c2_f is not None else "",
                        "z_euclid_c2": f"{z_c2_f:.4f}" if z_c2_f is not None else "",
                        "geh_euclid_c2": f"{gk_c2_f:.4f}" if gk_c2_f is not None else "",
                        "faixa_euclid_c2": fg_c2,
                        "motivo_euclid_c2": motivo_c2_pt,
                        # euclid_exp
                        "y_euclid_exp": f"{y_ee_f:.4f}" if y_ee_f is not None else "",
                        "var_euclid_exp": f"{var_ee_f:.4f}" if var_ee_f is not None else "",
                        "mu_euclid_exp": f"{mu_ee_f:.4f}" if mu_ee_f is not None else "",
                        "vmda_euclid_exp": f"{vk_ee_f:.4f}" if vk_ee_f is not None else "",
                        "vmda_euclid_exp_mediana": f"{vkm_ee_f:.4f}" if vkm_ee_f is not None else "",
                        "z_euclid_exp": f"{z_ee_f:.4f}" if z_ee_f is not None else "",
                        "geh_euclid_exp": f"{gk_ee_f:.4f}" if gk_ee_f is not None else "",
                        "faixa_euclid_exp": fg_ee,
                        "motivo_euclid_exp": motivo_ee_pt,
                        # oficial e deltas
                        "geh_oficial": f"{g_ofc:.4f}" if g_ofc is not None else "",
                        "faixa_oficial": fg_ofc,
                        "delta_geh_rede_vs_euclid_c2": delta_c2,
                        "delta_geh_rede_vs_euclid_exp": delta_ee,
                        "delta_geh_rede_vs_oficial": delta_ofc,
                    })

    # Ordenação das linhas de benchmark: esquema, recorte, dobra, id_posto
    esq_ordem = {"loocv": 0, "bloco_corredor": 1}
    rec_ordem = {"todos": 0, "sem_ambiguos": 1}
    linhas_benchmark.sort(
        key=lambda r: (esq_ordem.get(r["esquema"], 9), rec_ordem.get(r["recorte"], 9), str(r["dobra"]), str(r["id_posto"]))
    )

    # Ordenação das linhas de variogramas
    mod_ordem = {"rede_exp": 0, "euclid_c2": 1, "euclid_exp": 2}
    linhas_variogramas.sort(
        key=lambda r: (esq_ordem.get(r["esquema"], 9), rec_ordem.get(r["recorte"], 9), str(r["dobra"]), mod_ordem.get(r["modelo"], 9))
    )

    # Guarda de reprodução do C2 (Decisão 4)
    with open(caminho_c2, encoding="utf-8") as f:
        linhas_c2 = list(csv.DictReader(f))
    c2_map = {(r["esquema"], r["dobra"], r["id_posto"]): r for r in linhas_c2}

    for r in linhas_benchmark:
        if r["recorte"] != "todos":
            continue
        key = (r["esquema"], r["dobra"], r["id_posto"])
        c2_ref = c2_map.get(key)
        if c2_ref is None:
            raise ValueError(f"Guarda C2 violada: chave {key} ausente no CSV do C2")
        c2_y = c2_ref.get("y_krig", "").strip()
        c2_var = c2_ref.get("var_krig_log", "").strip()
        if c2_y:
            if not r["y_euclid_c2"]:
                raise ValueError(f"Guarda C2 violada: predição vazia para {key}, esperado {c2_y}")
            diff_y = abs(float(r["y_euclid_c2"]) - float(c2_y))
            diff_var = abs(float(r["var_euclid_c2"]) - float(c2_var))
            if diff_y > TOL_REPRODUCAO_C2:
                raise ValueError(
                    f"Guarda C2 violada: y_euclid_c2 ({r['y_euclid_c2']}) difere de C2 ({c2_y}) por {diff_y}"
                )
            if diff_var > TOL_REPRODUCAO_C2:
                raise ValueError(
                    f"Guarda C2 violada: var_euclid_c2 ({r['var_euclid_c2']}) difere de C2 ({c2_var}) por {diff_var}"
                )
        else:
            if r["y_euclid_c2"]:
                raise ValueError(
                    f"Guarda C2 violada: esperado y vazio para {key}, obtido {r['y_euclid_c2']}"
                )

    # 5. Calibração e Cobertura da Incerteza (Decisão 8)
    linhas_cobertura: list[dict[str, Any]] = []
    modelos_kriging = ("rede_exp", "euclid_c2", "euclid_exp")

    for nome_recorte, _ in recortes_map:
        for esq in esquemas:
            subset_bench = [
                r for r in linhas_benchmark if r["esquema"] == esq and r["recorte"] == nome_recorte
            ]
            for mod in modelos_kriging:
                z_vals = [
                    float(r[f"z_{mod}"])
                    for r in subset_bench
                    if r.get(f"z_{mod}", "").strip() != ""
                ]
                cal = calibracao(z_vals, n_min=N_MIN)
                if cal["motivo"]:
                    media_z_str = var_z_str = cob90_str = cob95_str = ""
                    mot_cob = cal["motivo"]
                else:
                    media_z_str = f"{cal['media_z']:.4f}"
                    var_z_str = f"{cal['var_z']:.4f}"
                    cob90_str = f"{cal['cobertura_90']:.4f}"
                    cob95_str = f"{cal['cobertura_95']:.4f}"
                    mot_cob = ""

                linhas_cobertura.append({
                    "esquema": esq,
                    "recorte": nome_recorte,
                    "modelo": mod,
                    "n": cal["n"],
                    "media_z": media_z_str,
                    "var_z": var_z_str,
                    "cobertura_90": cob90_str,
                    "cobertura_95": cob95_str,
                    "nominal_90": "90.00",
                    "nominal_95": "95.00",
                    "motivo": mot_cob,
                })

    linhas_cobertura.sort(
        key=lambda r: (esq_ordem.get(r["esquema"], 9), rec_ordem.get(r["recorte"], 9), mod_ordem.get(r["modelo"], 9))
    )

    # 6. Cálculo das Métricas (Decisão 7)
    linhas_metricas: list[dict[str, Any]] = []
    ic_delta_geh_map: dict[tuple[str, str], tuple[float | None, float | None]] = {}

    for nome_recorte, pts_rec in recortes_map:
        for esq in esquemas:
            grupo_bench = [
                r for r in linhas_benchmark if r["esquema"] == esq and r["recorte"] == nome_recorte
            ]
            validos = [
                r for r in grupo_bench
                if r["vmda_rede_exp"] != "" and r["vmda_euclid_c2"] != "" and r["vmda_euclid_exp"] != ""
            ]
            n_validos = len(validos)
            n_sem_pred = len(grupo_bench) - n_validos

            n_nao_pd = sum(
                1 for v in linhas_variogramas
                if v["esquema"] == esq and v["recorte"] == nome_recorte and v["modelo"] == "rede_exp" and v["pd_ok"] == "0"
            )

            if n_validos < N_MIN:
                for mod in ("rede_exp", "euclid_c2", "euclid_exp", "oficial"):
                    for met in ("rmse", "mae", "me", "pct_geh_menor_5"):
                        linhas_metricas.append({
                            "esquema": esq,
                            "recorte": nome_recorte,
                            "modelo": mod,
                            "metrica": met,
                            "valor": "",
                            "ic_inf": "",
                            "ic_sup": "",
                            "n": n_validos,
                            "motivo": "n_insuficiente",
                        })
                for comp in ("euclid_c2", "euclid_exp", "oficial"):
                    for met in ("delta_geh_medio", "delta_rmse", "delta_mae", "n_rede_melhor_geh"):
                        linhas_metricas.append({
                            "esquema": esq,
                            "recorte": nome_recorte,
                            "modelo": f"rede_exp_vs_{comp}",
                            "metrica": met,
                            "valor": "",
                            "ic_inf": "",
                            "ic_sup": "",
                            "n": n_validos,
                            "motivo": "n_insuficiente",
                        })
                ic_delta_geh_map[(esq, nome_recorte)] = (None, None)
            else:
                med_arr = np.array([float(r["vmda_medido"]) for r in validos], dtype=float)
                pred_re = np.array([float(r["vmda_rede_exp"]) for r in validos], dtype=float)
                pred_c2 = np.array([float(r["vmda_euclid_c2"]) for r in validos], dtype=float)
                pred_ee = np.array([float(r["vmda_euclid_exp"]) for r in validos], dtype=float)
                pred_ofc = np.array([float(r["vmda_oficial"]) for r in validos], dtype=float)

                mods_dict = {
                    "rede_exp": pred_re,
                    "euclid_c2": pred_c2,
                    "euclid_exp": pred_ee,
                    "oficial": pred_ofc,
                }
                for mod_k in ("rede_exp", "euclid_c2", "euclid_exp", "oficial"):
                    pred_arr = mods_dict[mod_k]
                    m = metricas(list(zip(pred_arr, med_arr)))
                    linhas_metricas.append({
                        "esquema": esq,
                        "recorte": nome_recorte,
                        "modelo": mod_k,
                        "metrica": "rmse",
                        "valor": f"{m['rmse']:.4f}",
                        "ic_inf": "",
                        "ic_sup": "",
                        "n": n_validos,
                        "motivo": "",
                    })
                    linhas_metricas.append({
                        "esquema": esq,
                        "recorte": nome_recorte,
                        "modelo": mod_k,
                        "metrica": "mae",
                        "valor": f"{m['mae']:.4f}",
                        "ic_inf": "",
                        "ic_sup": "",
                        "n": n_validos,
                        "motivo": "",
                    })
                    linhas_metricas.append({
                        "esquema": esq,
                        "recorte": nome_recorte,
                        "modelo": mod_k,
                        "metrica": "me",
                        "valor": f"{m['me']:.4f}",
                        "ic_inf": "",
                        "ic_sup": "",
                        "n": n_validos,
                        "motivo": "",
                    })
                    linhas_metricas.append({
                        "esquema": esq,
                        "recorte": nome_recorte,
                        "modelo": mod_k,
                        "metrica": "pct_geh_menor_5",
                        "valor": f"{m['pct_geh_menor_5']:.4f}",
                        "ic_inf": "",
                        "ic_sup": "",
                        "n": n_validos,
                        "motivo": "",
                    })

                for comp_k in ("euclid_c2", "euclid_exp", "oficial"):
                    comp_pred = mods_dict[comp_k]
                    boot = delta_pareado_bootstrap(
                        med_arr, pred_re, comp_pred, r_boot=r_boot, semente=semente, n_min=N_MIN
                    )
                    linhas_metricas.append({
                        "esquema": esq,
                        "recorte": nome_recorte,
                        "modelo": f"rede_exp_vs_{comp_k}",
                        "metrica": "delta_geh_medio",
                        "valor": f"{boot.delta_geh_medio:.4f}",
                        "ic_inf": f"{boot.ic_inf_geh:.4f}",
                        "ic_sup": f"{boot.ic_sup_geh:.4f}",
                        "n": n_validos,
                        "motivo": "",
                    })
                    linhas_metricas.append({
                        "esquema": esq,
                        "recorte": nome_recorte,
                        "modelo": f"rede_exp_vs_{comp_k}",
                        "metrica": "delta_rmse",
                        "valor": f"{boot.delta_rmse:.4f}",
                        "ic_inf": f"{boot.ic_delta_rmse[0]:.4f}",
                        "ic_sup": f"{boot.ic_delta_rmse[1]:.4f}",
                        "n": n_validos,
                        "motivo": "",
                    })
                    linhas_metricas.append({
                        "esquema": esq,
                        "recorte": nome_recorte,
                        "modelo": f"rede_exp_vs_{comp_k}",
                        "metrica": "delta_mae",
                        "valor": f"{boot.delta_mae:.4f}",
                        "ic_inf": f"{boot.ic_delta_mae[0]:.4f}",
                        "ic_sup": f"{boot.ic_delta_mae[1]:.4f}",
                        "n": n_validos,
                        "motivo": "",
                    })
                    linhas_metricas.append({
                        "esquema": esq,
                        "recorte": nome_recorte,
                        "modelo": f"rede_exp_vs_{comp_k}",
                        "metrica": "n_rede_melhor_geh",
                        "valor": f"{float(boot.n_rede_melhor_geh):.4f}",
                        "ic_inf": "",
                        "ic_sup": "",
                        "n": n_validos,
                        "motivo": "",
                    })
                    if comp_k == "euclid_c2":
                        ic_delta_geh_map[(esq, nome_recorte)] = (boot.ic_inf_geh, boot.ic_sup_geh)

            linhas_metricas.append({
                "esquema": esq,
                "recorte": nome_recorte,
                "modelo": "rede_exp",
                "metrica": "n_sem_predicao",
                "valor": str(n_sem_pred),
                "ic_inf": "",
                "ic_sup": "",
                "n": n_validos,
                "motivo": "",
            })
            linhas_metricas.append({
                "esquema": esq,
                "recorte": nome_recorte,
                "modelo": "rede_exp",
                "metrica": "n_dobras_nao_pd",
                "valor": str(n_nao_pd),
                "ic_inf": "",
                "ic_sup": "",
                "n": n_validos,
                "motivo": "",
            })

            if nome_recorte == "sem_ambiguos":
                linhas_metricas.append({
                    "esquema": esq,
                    "recorte": nome_recorte,
                    "modelo": "amostra",
                    "metrica": "n_excluidos_snv_distante",
                    "valor": str(n_excl_dist),
                    "ic_inf": "",
                    "ic_sup": "",
                    "n": len(grupo_bench),
                    "motivo": "",
                })
                linhas_metricas.append({
                    "esquema": esq,
                    "recorte": nome_recorte,
                    "modelo": "amostra",
                    "metrica": "n_excluidos_multicandidato",
                    "valor": str(n_excl_multi),
                    "ic_inf": "",
                    "ic_sup": "",
                    "n": len(grupo_bench),
                    "motivo": "",
                })
                linhas_metricas.append({
                    "esquema": esq,
                    "recorte": nome_recorte,
                    "modelo": "amostra",
                    "metrica": "n_excluidos_nao_simulavel",
                    "valor": str(n_excl_nao_sim),
                    "ic_inf": "",
                    "ic_sup": "",
                    "n": len(grupo_bench),
                    "motivo": "",
                })
                linhas_metricas.append({
                    "esquema": esq,
                    "recorte": nome_recorte,
                    "modelo": "amostra",
                    "metrica": "n_excluidos_total",
                    "valor": str(n_excl_total),
                    "ic_inf": "",
                    "ic_sup": "",
                    "n": len(grupo_bench),
                    "motivo": "",
                })

    # Regra mecânica de leitura / veredito (Decisão 9)
    ic_loo_todos = ic_delta_geh_map.get(("loocv", "todos"), (None, None))
    ic_bloco_todos = ic_delta_geh_map.get(("bloco_corredor", "todos"), (None, None))
    veredito_todos = computar_leitura(ic_loo_todos, ic_bloco_todos)

    ic_loo_sem = ic_delta_geh_map.get(("loocv", "sem_ambiguos"), (None, None))
    ic_bloco_sem = ic_delta_geh_map.get(("bloco_corredor", "sem_ambiguos"), (None, None))
    veredito_sem = computar_leitura(ic_loo_sem, ic_bloco_sem)

    linhas_metricas.append({
        "esquema": "todos",
        "recorte": "todos",
        "modelo": "veredito",
        "metrica": "leitura",
        "valor": "",
        "ic_inf": "",
        "ic_sup": "",
        "n": "",
        "motivo": veredito_todos,
    })
    linhas_metricas.append({
        "esquema": "todos",
        "recorte": "todos",
        "modelo": "veredito",
        "metrica": "leitura_sem_ambiguos",
        "valor": "",
        "ic_inf": "",
        "ic_sup": "",
        "n": "",
        "motivo": veredito_sem,
    })

    # 7. Gravação dos quatro CSVs e dos quatro .prov.json
    escrever_csv(saida_csv, COLUNAS_BENCHMARK, linhas_benchmark)
    escrever_csv(saida_metricas, COLUNAS_METRICAS, linhas_metricas)
    escrever_csv(saida_cobertura, COLUNAS_COBERTURA, linhas_cobertura)
    escrever_csv(saida_variogramas, COLUNAS_VARIOGRAMAS, linhas_variogramas)

    commit_atual = obter_git_commit(ROOT)
    versoes = obter_versoes()
    entradas_map = {
        "network_kriging_preteste": caminho_preteste,
        "snv_corredores_postos": caminho_snv_postos,
        "pnct_postos_casamento": caminho_casamento,
        "pnct_postos_vmda_comparacao": caminho_comparacao,
        "c1": caminho_c1,
        "c2": caminho_c2,
    }
    constantes_map = {
        "n_classes": N_CLASSES,
        "min_pares": MIN_PARES,
        "r_boot": r_boot,
        "semente": semente,
        "n_min": N_MIN,
        "tol_pd": TOL_PD,
        "tol_reproducao_c2": TOL_REPRODUCAO_C2,
        "crs_trabalho": CRS_TRABALHO,
    }

    prov_bench = saida_csv.with_name(saida_csv.stem + ".prov.json")
    prov_met = saida_metricas.with_name(saida_metricas.stem + ".prov.json")
    prov_cob = saida_cobertura.with_name(saida_cobertura.stem + ".prov.json")
    prov_var = saida_variogramas.with_name(saida_variogramas.stem + ".prov.json")

    sha_bench = gravar_prov_json(saida_csv, prov_bench, entradas_map, len(linhas_benchmark), commit_atual, constantes_map, versoes, script="bin/network_kriging_benchmark_2025.py")
    sha_met = gravar_prov_json(saida_metricas, prov_met, entradas_map, len(linhas_metricas), commit_atual, constantes_map, versoes, script="bin/network_kriging_benchmark_2025.py")
    sha_cob = gravar_prov_json(saida_cobertura, prov_cob, entradas_map, len(linhas_cobertura), commit_atual, constantes_map, versoes, script="bin/network_kriging_benchmark_2025.py")
    sha_var = gravar_prov_json(saida_variogramas, prov_var, entradas_map, len(linhas_variogramas), commit_atual, constantes_map, versoes, script="bin/network_kriging_benchmark_2025.py")

    return {
        "n_primarios": len(pontos_primarios),
        "n_sem_ambiguos": len(pontos_sem_ambiguos),
        "linhas_benchmark": len(linhas_benchmark),
        "linhas_metricas": len(linhas_metricas),
        "linhas_variogramas": len(linhas_variogramas),
        "linhas_cobertura": len(linhas_cobertura),
        "sha_benchmark": sha_bench,
        "sha_metricas": sha_met,
        "sha_variogramas": sha_var,
        "sha_cobertura": sha_cob,
        "veredito": veredito_todos,
        "veredito_sem_ambiguos": veredito_sem,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark de Network Kriging × Kriging Euclidiano × Modelo Oficial (PNCT 2025)"
    )
    parser.add_argument("--preteste-pares-csv", type=pathlib.Path, default=DEFAULT_PRETESTE_PARES_CSV)
    parser.add_argument("--snv-postos-csv", type=pathlib.Path, default=DEFAULT_SNV_POSTOS_CSV)
    parser.add_argument("--casamento-csv", type=pathlib.Path, default=DEFAULT_POSTOS_CASAMENTO_CSV)
    parser.add_argument("--comparacao-csv", type=pathlib.Path, default=DEFAULT_POSTOS_COMPARACAO_CSV)
    parser.add_argument("--c1-csv", type=pathlib.Path, default=DEFAULT_CAMADA_C1_CSV)
    parser.add_argument("--c2-csv", type=pathlib.Path, default=DEFAULT_C2_CSV)
    parser.add_argument("--saida-csv", type=pathlib.Path, default=DEFAULT_SAIDA_CSV)
    parser.add_argument("--saida-metricas-csv", type=pathlib.Path, default=DEFAULT_SAIDA_METRICAS_CSV)
    parser.add_argument("--saida-cobertura-csv", type=pathlib.Path, default=DEFAULT_SAIDA_COBERTURA_CSV)
    parser.add_argument("--saida-variogramas-csv", type=pathlib.Path, default=DEFAULT_SAIDA_VARIOGRAMAS_CSV)
    parser.add_argument("--semente", type=int, default=SEMENTE)
    parser.add_argument("--r-boot", type=int, default=R_BOOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 70)
    print("Benchmark Network Kriging × Kriging Euclidiano × Modelo Oficial (PNCT 2025)")
    print("=" * 70)
    res = executar_pipeline(
        caminho_preteste=args.preteste_pares_csv,
        caminho_snv_postos=args.snv_postos_csv,
        caminho_casamento=args.casamento_csv,
        caminho_comparacao=args.comparacao_csv,
        caminho_c1=args.c1_csv,
        caminho_c2=args.c2_csv,
        saida_csv=args.saida_csv,
        saida_metricas=args.saida_metricas_csv,
        saida_cobertura=args.saida_cobertura_csv,
        saida_variogramas=args.saida_variogramas_csv,
        semente=args.semente,
        r_boot=args.r_boot,
    )
    print(f"Recorte primário (todos):        {res['n_primarios']} postos")
    print(f"Recorte sensibilidade:           {res['n_sem_ambiguos']} postos")
    print(f"Benchmark CSV:                   {args.saida_csv} ({res['linhas_benchmark']} linhas, sha256: {res['sha_benchmark']})")
    print(f"Métricas CSV:                    {args.saida_metricas_csv} ({res['linhas_metricas']} linhas, sha256: {res['sha_metricas']})")
    print(f"Variogramas CSV:                 {args.saida_variogramas_csv} ({res['linhas_variogramas']} linhas, sha256: {res['sha_variogramas']})")
    print(f"Cobertura CSV:                   {args.saida_cobertura_csv} ({res['linhas_cobertura']} linhas, sha256: {res['sha_cobertura']})")
    print(f"Veredito (Decisão 9):            {res['veredito']}")
    print(f"Veredito sem_ambiguos:           {res['veredito_sem_ambiguos']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
