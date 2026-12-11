"""Benchmark de Kriging Ordinário × VMDa oficial do DNIT (PNCT 2025).

Núcleo de métodos e métricas para interpolação espacial de tráfego rodoviário
e validação cruzada (LOOCV).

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
from collections.abc import Sequence
from typing import Any, NamedTuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "bases" / "pnct-vmda" / "manifest.json"
DEFAULT_RAW_DIR = ROOT / "raw" / "pnct-vmda"
DEFAULT_RESULTADOS_DIR = ROOT / "bases" / "pnct-vmda" / "resultados"
DEFAULT_CAMADA_CSV = DEFAULT_RESULTADOS_DIR / "resultados_kriging_benchmark_2025.csv"
DEFAULT_CAMADA_PROV = DEFAULT_RESULTADOS_DIR / "resultados_kriging_benchmark_2025.prov.json"
DEFAULT_METRICAS_CSV = DEFAULT_RESULTADOS_DIR / "resultados_kriging_benchmark_2025_metricas.csv"
DEFAULT_METRICAS_PROV = DEFAULT_RESULTADOS_DIR / "resultados_kriging_benchmark_2025_metricas.prov.json"

SEMENTE = 20261017
FRACOES_SUBAMOSTRA = (0.8, 0.6, 0.4)
R_REPLICAS = 200

# ---------------------------------------------------------------------------
# Funções puras stdlib: GEH, faixas e métricas (Decisão 11)
# ---------------------------------------------------------------------------

def geh(m: float | None, c: float | None) -> float | None:
    """Calcula a estatística GEH (Eq. 2 da Nota Técnica 001/2026 do PNCT).

    GEH = sqrt(2 * (M - C)^2 / (M + C))
    onde M = fluxo modelado/estimado e C = fluxo referencial (contado).

    Se M + C <= 0, ou se algum valor for None, o resultado é indefinido (None)
    e conta como "não < 5" (Decisão 6).
    """
    if m is None or c is None:
        return None
    soma = m + c
    if soma <= 0.0:
        return None
    diff = m - c
    return math.sqrt(2.0 * (diff * diff) / soma)


def faixa_geh(g: float | None) -> str | None:
    """Classifica o valor de GEH nas bandas da Tabela 6.1 da Nota Técnica:

    - 'A': GEH < 5
    - 'B': 5 <= GEH < 10
    - 'C': 10 <= GEH < 12
    - 'D': GEH >= 12

    Se g for None ou indefinido, retorna None.
    """
    if g is None:
        return None
    if g < 5.0:
        return "A"
    elif g < 10.0:
        return "B"
    elif g < 12.0:
        return "C"
    else:
        return "D"


def metricas(pares: Sequence[tuple[float | None, float | None]]) -> dict[str, Any]:
    """Calcula métricas de aderência para pares (m, c) = (estimado, observado).

    Retorna dicionário com:
    - rmse: raiz do erro quadrático médio
    - mae: erro médio absoluto
    - me: erro médio (viés, sum(m - c) / n)
    - pct_geh_menor_5: percentual (0 a 100) de pares com GEH < 5 (faixa A)
    - faixas: contagem nas faixas {'A': n_a, 'B': n_b, 'C': n_c, 'D': n_d}
    - n: número total de pares avaliados

    Aliases em maiúsculas (RMSE, MAE, ME, %GEH<5) são incluídos para conveniência.
    """
    if not pares:
        raise ValueError("pares não pode ser vazio")

    n = len(pares)
    soma_diff = 0.0
    soma_abs = 0.0
    soma_sq = 0.0

    faixas_count = {"A": 0, "B": 0, "C": 0, "D": 0}
    geh_menor_5 = 0

    for m, c in pares:
        if m is None or c is None:
            raise ValueError("Valores nulos em pares não são suportados para RMSE/MAE")
        diff = m - c
        soma_diff += diff
        soma_abs += abs(diff)
        soma_sq += diff * diff

        g = geh(m, c)
        if g is not None:
            if g < 5.0:
                geh_menor_5 += 1
            f = faixa_geh(g)
            if f in faixas_count:
                faixas_count[f] += 1
        # Se g for None (M + C <= 0), conta como "não < 5" (Decisão 6)

    me = soma_diff / n
    mae = soma_abs / n
    rmse = math.sqrt(soma_sq / n)
    pct_geh_5 = (geh_menor_5 / n) * 100.0

    return {
        "rmse": rmse,
        "mae": mae,
        "me": me,
        "pct_geh_menor_5": pct_geh_5,
        "pct_geh_5": pct_geh_5,
        "%GEH<5": pct_geh_5,
        "RMSE": rmse,
        "MAE": mae,
        "ME": me,
        "faixas": faixas_count,
        "n": n,
    }


# ---------------------------------------------------------------------------
# Estruturas e modelos de variograma
# ---------------------------------------------------------------------------

class ModeloVariograma:
    """Representação de um modelo de semivariograma ajustado."""

    def __init__(
        self,
        tipo: str,
        pepita: float,
        patamar: float,
        alcance: float,
        sse: float,
    ) -> None:
        self.tipo = tipo.lower()
        self.pepita = float(pepita)
        self.patamar = float(patamar)
        self.alcance = float(alcance)
        self.sse = float(sse)
        self.contribuicao = max(0.0, self.patamar - self.pepita)

    def gamma(self, h: Any) -> Any:
        """Avalia a semivariância teórica γ(h)."""
        import numpy as np

        h_arr = np.asarray(h, dtype=float)
        c0 = self.pepita
        c = self.contribuicao
        a = self.alcance

        res = np.zeros_like(h_arr, dtype=float)
        mask_nonzero = h_arr > 0

        if not np.any(mask_nonzero):
            return res if isinstance(h, np.ndarray) else float(res)

        h_nz = h_arr[mask_nonzero]

        if self.tipo in ("esferico", "spherical"):
            # Modelo Esférico:
            # γ(h) = c0 + c * (1.5 * (h/a) - 0.5 * (h/a)**3) para h <= a
            # γ(h) = c0 + c para h > a
            vals = np.empty_like(h_nz)
            mask_le_a = h_nz <= a
            h_ratio = h_nz[mask_le_a] / a
            vals[mask_le_a] = c0 + c * (1.5 * h_ratio - 0.5 * (h_ratio**3))
            vals[~mask_le_a] = c0 + c
            res[mask_nonzero] = vals
        elif self.tipo in ("exponencial", "exponential"):
            # Modelo Exponencial com alcance prático a (onde γ(a) ≈ c0 + 0.95*c):
            # γ(h) = c0 + c * (1 - exp(-3 * h / a))
            res[mask_nonzero] = c0 + c * (1.0 - np.exp(-3.0 * h_nz / a))
        else:
            raise ValueError(f"Modelo desconhecido: {self.tipo}")

        if not isinstance(h, np.ndarray) and np.ndim(h) == 0:
            return float(res)
        return res

    def __call__(self, h: Any) -> Any:
        return self.gamma(h)

    def __getitem__(self, item: str) -> Any:
        item_lower = item.lower()
        if item_lower in ("tipo", "modelo"):
            return self.tipo
        elif item_lower in ("pepita", "nugget"):
            return self.pepita
        elif item_lower in ("patamar", "sill"):
            return self.patamar
        elif item_lower in ("alcance", "range"):
            return self.alcance
        elif item_lower == "sse":
            return self.sse
        elif item_lower == "contribuicao":
            return self.contribuicao
        raise KeyError(item)

    def __iter__(self):
        # Permite desempacotar: tipo, pepita, patamar, alcance, sse = modelo
        return iter((self.tipo, self.pepita, self.patamar, self.alcance, self.sse))

    def __repr__(self) -> str:
        return (
            f"ModeloVariograma(tipo={self.tipo!r}, pepita={self.pepita:.4f}, "
            f"patamar={self.patamar:.4f}, alcance={self.alcance:.4f}, sse={self.sse:.6e})"
        )


class VariogramaEmpirico(NamedTuple):
    h: Any
    gamma: Any
    n_pares: Any


# ---------------------------------------------------------------------------
# Funções de Geoestatística (import lazy de numpy e scipy)
# ---------------------------------------------------------------------------

def variograma_empirico(
    xy: Any,
    z: Any,
    n_classes: int = 15,
) -> VariogramaEmpirico:
    """Calcula o semivariograma empírico isotrópico (Matheron).

    Divide as distâncias entre pares em n_classes iguais até metade da distância
    máxima observada (Decisão 6).

    Retorna VariogramaEmpirico(h, gamma, n_pares), onde:
    - h: distância média dos pares em cada classe
    - gamma: semivariância média de cada classe
    - n_pares: contagem de pares em cada classe
    """
    import numpy as np
    from scipy.spatial.distance import pdist

    xy_arr = np.asarray(xy, dtype=float)
    z_arr = np.asarray(z, dtype=float).ravel()

    n = len(z_arr)
    if n < 2:
        raise ValueError("São necessários pelo menos 2 pontos para variograma")
    if xy_arr.ndim != 2 or xy_arr.shape[0] != n or xy_arr.shape[1] != 2:
        raise ValueError(f"xy deve ter formato ({n}, 2), obtido {xy_arr.shape}")

    dists = pdist(xy_arr)
    i_idx, j_idx = np.triu_indices(n, k=1)
    sq_diff = (z_arr[i_idx] - z_arr[j_idx]) ** 2

    d_max = float(np.max(dists))
    if d_max <= 0.0:
        raise ValueError("Todos os pontos são coincidentes (distância máxima é zero)")

    h_max = d_max / 2.0
    bin_edges = np.linspace(0.0, h_max, n_classes + 1)

    h_list = []
    gamma_list = []
    n_list = []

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
            # Estimador clássico de Matheron: 1 / (2 * N) * sum((z_i - z_j)^2)
            gamma_val = float(np.sum(sq_diff[mask]) / (2.0 * count))
            h_list.append(h_mean)
            gamma_list.append(gamma_val)
            n_list.append(count)

    return VariogramaEmpirico(
        h=np.array(h_list, dtype=float),
        gamma=np.array(gamma_list, dtype=float),
        n_pares=np.array(n_list, dtype=int),
    )


def ajustar_variograma(
    h_ou_xy: Any,
    gamma_ou_z: Any = None,
    n_pares: Any = None,
    n_classes: int = 15,
    modelos: Sequence[str] = ("esferico", "exponencial"),
) -> ModeloVariograma:
    """Ajusta modelos de semivariograma por Mínimos Quadrados Ponderados (WLS de Cressie).

    Pesos de Cressie: w_k = N_k / (γ̂_k)^2.
    Minimiza SSE = sum(w_k * (γ_modelo(h_k) - γ̂_k)^2) via scipy.optimize.least_squares.
    Parâmetros restritos a >= 0 (pepita >= 0, contribuição >= 0, alcance > 0).

    Testa os modelos especificados (padrão: esférico e exponencial) e devolve
    o modelo vencedor com menor SSE ponderado (Decisão 6).
    """
    import numpy as np
    from scipy.optimize import least_squares

    if n_pares is not None:
        h = np.asarray(h_ou_xy, dtype=float)
        gamma = np.asarray(gamma_ou_z, dtype=float)
        npairs = np.asarray(n_pares, dtype=float)
    else:
        ve = variograma_empirico(h_ou_xy, gamma_ou_z, n_classes=n_classes)
        h = ve.h
        gamma = ve.gamma
        npairs = ve.n_pares.astype(float)

    if len(h) < 3:
        raise ValueError("Número insuficiente de classes para ajuste de variograma (mínimo 3)")

    # Pesos de Cressie: w_h = N_h / (gamma_hat)^2
    eps = 1e-12
    gamma_safe = np.maximum(gamma, eps)
    weights = npairs / (gamma_safe**2)
    sqrt_weights = np.sqrt(weights)

    c0_init = float(np.min(gamma)) * 0.1
    sill_init = float(np.max(gamma))
    c_init = max(1e-6, sill_init - c0_init)
    a_init = float(np.median(h))

    p0 = np.array([c0_init, c_init, a_init], dtype=float)
    bounds = ([0.0, 0.0, 1e-6], [np.inf, np.inf, np.inf])

    melhor_modelo: ModeloVariograma | None = None
    menor_sse = float("inf")

    candidatos = [m.lower() for m in modelos]

    for tipo in candidatos:
        def criar_residuo(tipo_modelo: str):
            def residuo(p):
                c0, c, a = p
                if tipo_modelo in ("esferico", "spherical"):
                    vals = np.empty_like(h)
                    mask_le = h <= a
                    h_ratio = h[mask_le] / a
                    vals[mask_le] = c0 + c * (1.5 * h_ratio - 0.5 * (h_ratio**3))
                    vals[~mask_le] = c0 + c
                elif tipo_modelo in ("exponencial", "exponential"):
                    vals = c0 + c * (1.0 - np.exp(-3.0 * h / a))
                else:
                    raise ValueError(f"Modelo desconhecido: {tipo_modelo}")
                return sqrt_weights * (vals - gamma)

            return residuo

        res = least_squares(criar_residuo(tipo), p0, bounds=bounds, method="trf")
        c0_fit, c_fit, a_fit = res.x
        patamar_fit = c0_fit + c_fit
        sse = float(np.sum(res.fun**2))

        if sse < menor_sse:
            menor_sse = sse
            melhor_modelo = ModeloVariograma(
                tipo=tipo,
                pepita=c0_fit,
                patamar=patamar_fit,
                alcance=a_fit,
                sse=sse,
            )

    if melhor_modelo is None:
        raise RuntimeError("Nenhum modelo de variograma pôde ser ajustado")

    return melhor_modelo


def pesos_kriging(
    xy_obs: Any,
    xy_alvo: Any,
    modelo: ModeloVariograma | Any,
) -> Any:
    """Calcula a matriz de pesos de Kriging Ordinário para os pontos-alvo."""
    import numpy as np
    from scipy.spatial.distance import cdist, pdist, squareform

    xy_o = np.asarray(xy_obs, dtype=float)
    xy_t = np.asarray(xy_alvo, dtype=float)
    is_1d_target = xy_t.ndim == 1
    if is_1d_target:
        xy_t = xy_t[None, :]

    n = len(xy_o)
    m = len(xy_t)

    dists_oo = squareform(pdist(xy_o))
    gamma_func = modelo.gamma if hasattr(modelo, "gamma") else modelo

    A = np.zeros((n + 1, n + 1), dtype=float)
    A[:n, :n] = gamma_func(dists_oo)
    np.fill_diagonal(A[:n, :n], 0.0)
    A[:n, n] = 1.0
    A[n, :n] = 1.0
    A[n, n] = 0.0

    dists_ot = cdist(xy_o, xy_t)
    B = np.zeros((n + 1, m), dtype=float)
    B[:n, :] = gamma_func(dists_ot)
    B[n, :] = 1.0

    W = np.linalg.solve(A, B)
    lambdas = W[:n, :]

    if is_1d_target:
        return lambdas[:, 0]
    return lambdas


def krigar(
    xy_obs: Any,
    z_obs: Any,
    xy_alvo: Any,
    modelo: ModeloVariograma | Any,
    retornar_pesos: bool = False,
    *,
    retornar_lagrange: bool = False,
) -> Any:
    """Realiza Kriging Ordinário (OK) nos pontos-alvo.

    Sistema (n+1) x (n+1) com multiplicador de Lagrange:
    [ Γ   1 ] [ λ ] = [ γ_0 ]
    [ 1^T 0 ] [ μ ]   [  1  ]

    Estimativa: z*(x_0) = sum(λ_i * z_i)
    Variância de kriging: σ^2(x_0) = sum(λ_i * γ(x_i, x_0)) + μ (Decisão 7).

    Retorna:
    - Se retornar_pesos=False, retornar_lagrange=False: (estimativa, variancia)
    - Se retornar_pesos=True, retornar_lagrange=False: (estimativa, variancia, pesos)
    - Se retornar_pesos=False, retornar_lagrange=True: (estimativa, variancia, mu)
    - Se retornar_pesos=True, retornar_lagrange=True: (estimativa, variancia, pesos, mu)
    """
    import numpy as np
    from scipy.spatial.distance import cdist, pdist, squareform

    xy_o = np.asarray(xy_obs, dtype=float)
    z_o = np.asarray(z_obs, dtype=float).ravel()
    xy_t = np.asarray(xy_alvo, dtype=float)

    is_1d_target = xy_t.ndim == 1
    if is_1d_target:
        xy_t = xy_t[None, :]

    n = len(xy_o)
    m = len(xy_t)
    if len(z_o) != n:
        raise ValueError(f"Tamanho incompatível entre xy_obs ({n}) e z_obs ({len(z_o)})")

    dists_oo = squareform(pdist(xy_o))
    gamma_func = modelo.gamma if hasattr(modelo, "gamma") else modelo

    A = np.zeros((n + 1, n + 1), dtype=float)
    A[:n, :n] = gamma_func(dists_oo)
    np.fill_diagonal(A[:n, :n], 0.0)
    A[:n, n] = 1.0
    A[n, :n] = 1.0
    A[n, n] = 0.0

    dists_ot = cdist(xy_o, xy_t)
    B = np.zeros((n + 1, m), dtype=float)
    B[:n, :] = gamma_func(dists_ot)
    B[n, :] = 1.0

    W = np.linalg.solve(A, B)
    lambdas = W[:n, :]  # shape (n, m)
    mu = W[n, :]        # shape (m,)

    z_est = np.dot(z_o, lambdas)  # shape (m,)
    var_krig = np.sum(lambdas * B[:n, :], axis=0) + mu  # shape (m,)
    var_krig = np.maximum(0.0, var_krig)

    if is_1d_target:
        est_ret = float(z_est[0])
        var_ret = float(var_krig[0])
        mu_ret = float(mu[0])
        res: tuple[Any, ...] = (est_ret, var_ret)
        if retornar_pesos:
            res = res + (lambdas[:, 0],)
        if retornar_lagrange:
            res = res + (mu_ret,)
        return res

    res_arr: tuple[Any, ...] = (z_est, var_krig)
    if retornar_pesos:
        res_arr = res_arr + (lambdas,)
    if retornar_lagrange:
        res_arr = res_arr + (mu,)
    return res_arr


def loocv(
    xy: Any,
    z: Any,
    modelo: ModeloVariograma | Any,
) -> dict[str, Any]:
    """Executa validação cruzada leave-one-out (LOOCV) mantendo o variograma fixo.

    Para cada observação i, realiza Kriging Ordinário com as outras N - 1 observações
    e compara o valor predito com o observado (Decisão 8).

    Retorna dicionário com:
    - 'pred': array 1D com estimativas LOOCV
    - 'var': array 1D com variâncias LOOCV
    - 'geh': lista de valores GEH calculados
    - 'faixas': lista de faixas A/B/C/D correspondentes
    - 'metricas': dicionário retornado por metricas(pares)
    - 'rmse', 'mae', 'me', 'pct_geh_menor_5': atalhos para as métricas
    """
    import numpy as np

    xy_arr = np.asarray(xy, dtype=float)
    z_arr = np.asarray(z, dtype=float).ravel()
    n = len(z_arr)

    preds = np.empty(n, dtype=float)
    vars_krig = np.empty(n, dtype=float)

    for i in range(n):
        xy_train = np.delete(xy_arr, i, axis=0)
        z_train = np.delete(z_arr, i)
        xy_val = xy_arr[i]

        est, var = krigar(xy_train, z_train, xy_val, modelo)
        preds[i] = est
        vars_krig[i] = var

    pares = [(float(preds[i]), float(z_arr[i])) for i in range(n)]
    res_metricas = metricas(pares)

    geh_vals = [geh(preds[i], z_arr[i]) for i in range(n)]
    faixas_vals = [faixa_geh(g) for g in geh_vals]

    return {
        "pred": preds,
        "var": vars_krig,
        "geh": geh_vals,
        "faixas": faixas_vals,
        "metricas": res_metricas,
        "rmse": res_metricas["rmse"],
        "mae": res_metricas["mae"],
        "me": res_metricas["me"],
        "pct_geh_menor_5": res_metricas["pct_geh_menor_5"],
        "%GEH<5": res_metricas["%GEH<5"],
        "distribuicao_faixas": res_metricas["faixas"],
    }


# ---------------------------------------------------------------------------
# Pipeline completo de Benchmark e Proveniência (Decisões 1–5, 9, 10)
# ---------------------------------------------------------------------------

def calcular_sha256(caminho: pathlib.Path) -> str:
    """Calcula o hash sha256 de um arquivo em disco."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def conferir_brutos_manifest(manifest_path: pathlib.Path, raw_dir: pathlib.Path) -> dict[str, dict[str, str]]:
    """Confere a existência e o hash sha256 dos três arquivos brutos de 2025

    (xlsx da planilha anual, zip da camada da modelagem e pdf da nota técnica)
    contra os valores registrados no manifest. Se algum arquivo estiver ausente
    ou o hash divergir, levanta SystemExit (Decisão 1).
    """
    if not manifest_path.exists():
        raise SystemExit(f"ERRO: manifest não encontrado em {manifest_path}")

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    arquivos = manifest.get("arquivos", [])
    brutos_esperados = {
        "xlsx": "VMDa_2025.xlsx",
        "zip": "vmda_modelagem_2025.zip",
        "pdf": "nota_tecnica_vmda_2025.pdf",
    }

    resultado: dict[str, dict[str, str]] = {}
    for chave, nome_arquivo in brutos_esperados.items():
        entrada = next(
            (a for a in arquivos if pathlib.PurePath(a.get("arquivo_local", "")).name == nome_arquivo),
            None,
        )
        if not entrada:
            raise SystemExit(f"ERRO: entrada {nome_arquivo} não encontrada no manifest")

        sha_esperado = entrada.get("sha256")
        caminho_local = raw_dir / nome_arquivo
        if not caminho_local.exists():
            raise SystemExit(f"ERRO: arquivo bruto não encontrado em {caminho_local}")

        sha_calculado = calcular_sha256(caminho_local)
        if sha_calculado != sha_esperado:
            raise SystemExit(
                f"ERRO DURO: sha256 divergente para {nome_arquivo}: "
                f"esperado {sha_esperado}, calculado {sha_calculado}"
            )
        resultado[chave] = {
            "caminho": str(caminho_local.resolve()),
            "sha256": sha_calculado,
        }

    return resultado


def executar_pipeline(
    raw_dir: pathlib.Path = DEFAULT_RAW_DIR,
    manifest_path: pathlib.Path = DEFAULT_MANIFEST,
    saida_camada: pathlib.Path = DEFAULT_CAMADA_CSV,
    saida_camada_prov: pathlib.Path = DEFAULT_CAMADA_PROV,
    saida_metricas: pathlib.Path = DEFAULT_METRICAS_CSV,
    saida_metricas_prov: pathlib.Path = DEFAULT_METRICAS_PROV,
    semente: int = SEMENTE,
    r_replicas: int = R_REPLICAS,
    fracoes: tuple[float, ...] = FRACOES_SUBAMOSTRA,
) -> dict[str, Any]:
    """Executa o pipeline completo de benchmark (Decisões 1–5, 9, 10)."""
    # 1. Conferência dos três brutos contra o manifest (Decisão 1)
    info_brutos = conferir_brutos_manifest(manifest_path, raw_dir)

    # Imports lazy científicos e do leitor do VMDa
    import numpy as np
    import scipy
    import pyogrio
    import geopandas as gpd
    import extrai_pnct_vmda as ext

    # 2. Leitura do recorte via ler_ano (Decisão 2)
    xlsx_path = raw_dir / "VMDa_2025.xlsx"
    planilha = ext.ler_ano(
        2025,
        xlsx_path,
        ufs_alvo=None,
        brs_alvo=ext.BRS_CORREDORES,
    )

    # 3. Leitura do shapefile diretamente do zip via pyogrio (Decisão 2)
    zip_path = raw_dir / "vmda_modelagem_2025.zip"
    shp_uri = f"/vsizip/{zip_path.resolve()}/VMDa - Modelagem 2025/VMDa - Modelagem 2025.shp"
    shp = pyogrio.read_dataframe(shp_uri)

    # 4. Junção por id_pnct e Guardas da Decisão 3
    n_links = len(planilha)
    if n_links != 2471:
        raise SystemExit(f"ERRO DURO: contagem do recorte na planilha = {n_links}, esperado 2.471")

    shp_by_id = {int(row["id_pnct"]): row for _, row in shp.iterrows()}

    cl_planilha = [r for r in planilha if r["classificacao"] == "Referencial"]
    n_cl = len(cl_planilha)
    if n_cl != 277:
        raise SystemExit(f"ERRO DURO: contagem de CL no recorte = {n_cl}, esperado 277")

    for r in planilha:
        id_pnct = r["id_pnct"]
        if id_pnct not in shp_by_id:
            raise SystemExit(f"ERRO DURO: id_pnct {id_pnct} da planilha não encontrado no shapefile")

        s = shp_by_id[id_pnct]
        is_ref_p = (r["classificacao"] == "Referencial")
        is_ref_s = (s["classifica"] == "Referencial")
        if is_ref_p != is_ref_s:
            raise SystemExit(
                f"ERRO DURO: divergência de classificação em id_pnct {id_pnct}: "
                f"planilha={r['classificacao']}, shp={s['classifica']}"
            )

        if is_ref_p:
            v_p = float(r["vmda_total"])
            v_s = float(s["vmda_total"])
            if abs(v_p - v_s) >= 1.0:
                raise SystemExit(
                    f"ERRO DURO: divergência de vmda_total em CL {id_pnct}: "
                    f"planilha={v_p}, shp={v_s} (diff >= 1.0)"
                )

        geh_preenchido = bool(r["geh"] and str(r["geh"]).strip())
        if geh_preenchido != is_ref_p:
            raise SystemExit(
                f"ERRO DURO: GEH preenchido ({r['geh']}) incompatível com classificação "
                f"({r['classificacao']}) em id_pnct {id_pnct}"
            )

    # 5. Pontos médios em EPSG:5880 (Decisão 5)
    geometrias = [shp_by_id[r["id_pnct"]].geometry for r in planilha]
    gs_4326 = gpd.GeoSeries(geometrias, crs="EPSG:4326")
    gs_5880 = gs_4326.to_crs(epsg=5880)
    mid_5880 = gs_5880.interpolate(0.5, normalized=True)
    mid_4326 = mid_5880.to_crs(epsg=4326)

    xy_all = np.column_stack([mid_5880.x, mid_5880.y])
    lons = [round(float(pt.x), 6) for pt in mid_4326]
    lats = [round(float(pt.y), 6) for pt in mid_4326]

    # 6. Variograma + OK em todos os links (Decisões 6 e 7)
    cl_indices = [i for i, r in enumerate(planilha) if r["classificacao"] == "Referencial"]
    cl_id_to_cl_idx = {planilha[i]["id_pnct"]: idx for idx, i in enumerate(cl_indices)}
    xy_cl = xy_all[cl_indices]
    z_cl = np.array([float(planilha[i]["vmda_total"]) for i in cl_indices], dtype=float)
    geh_oficial_cl = [str(planilha[i]["geh"]).strip() for i in cl_indices]

    modelo_var = ajustar_variograma(xy_cl, z_cl, n_classes=15)
    pred_all, var_all = krigar(xy_cl, z_cl, xy_all, modelo_var)
    n_negativos = int(np.sum(pred_all < 0))

    # 7. LOOCV nos 277 CL (Decisão 8)
    res_loo = loocv(xy_cl, z_cl, modelo_var)
    m_loo = res_loo["metricas"]
    pct_a_oficial_loocv = (sum(1 for g in geh_oficial_cl if g == "A") / n_cl) * 100.0

    # 8. Subamostragem 0,8 / 0,6 / 0,4 × 200 réplicas (semente 20261017) (Decisão 9)
    rng = np.random.default_rng(semente)
    sub_resultados: dict[float, dict[str, Any]] = {}

    for f in fracoes:
        k = round(f * n_cl)
        reps_rmse: list[float] = []
        reps_mae: list[float] = []
        reps_me: list[float] = []
        reps_geh: list[float] = []
        reps_oficial_a: list[float] = []

        for _ in range(r_replicas):
            idx_train = rng.choice(n_cl, size=k, replace=False)
            idx_test = np.setdiff1d(np.arange(n_cl), idx_train)

            mod_rep = ajustar_variograma(xy_cl[idx_train], z_cl[idx_train], n_classes=15)
            pred_rep, _ = krigar(xy_cl[idx_train], z_cl[idx_train], xy_cl[idx_test], mod_rep)

            pares_rep = list(zip(pred_rep, z_cl[idx_test]))
            m_rep = metricas(pares_rep)

            reps_rmse.append(m_rep["rmse"])
            reps_mae.append(m_rep["mae"])
            reps_me.append(m_rep["me"])
            reps_geh.append(m_rep["pct_geh_menor_5"])

            pct_a_rep = (sum(1 for idx in idx_test if geh_oficial_cl[idx] == "A") / len(idx_test)) * 100.0
            reps_oficial_a.append(pct_a_rep)

        sub_resultados[f] = {
            "k": k,
            "rmse": reps_rmse,
            "mae": reps_mae,
            "me": reps_me,
            "pct_geh_menor_5": reps_geh,
            "oficial_a": reps_oficial_a,
        }

    # 9. Concordância nos não-contados (Decisão 4)
    nao_cl_com_vmda = [
        i for i, r in enumerate(planilha)
        if r["classificacao"] != "Referencial" and r["vmda_total"] is not None
    ]
    pares_conc = [
        (float(pred_all[i]), float(planilha[i]["vmda_total"]))
        for i in nao_cl_com_vmda
    ]
    m_conc = metricas(pares_conc)

    # 10. Gravação determinística de resultados_kriging_benchmark_2025.csv (Decisão 10)
    links_ordenados = sorted(range(n_links), key=lambda i: planilha[i]["id_pnct"])

    linhas_camada: list[dict[str, Any]] = []
    for i in links_ordenados:
        r = planilha[i]
        id_pnct = r["id_pnct"]
        is_cl = (r["classificacao"] == "Referencial")

        vmda_oficial_str = f"{float(r['vmda_total']):.2f}" if r["vmda_total"] is not None else ""
        vmda_krig_str = f"{pred_all[i]:.4f}"
        var_krig_str = f"{var_all[i]:.4f}"

        if is_cl:
            cl_idx = cl_id_to_cl_idx[id_pnct]
            geh_oficial_str = str(r["geh"]).strip()
            vmda_loo_str = f"{res_loo['pred'][cl_idx]:.4f}"
            g_loo = res_loo["geh"][cl_idx]
            geh_loo_str = f"{g_loo:.4f}" if g_loo is not None else ""
            faixa_loo_str = str(res_loo["faixas"][cl_idx]) if res_loo["faixas"][cl_idx] else ""
        else:
            geh_oficial_str = ""
            vmda_loo_str = ""
            geh_loo_str = ""
            faixa_loo_str = ""

        linhas_camada.append({
            "id_pnct": id_pnct,
            "br": r["br"],
            "uf": r["uf"],
            "classificacao": r["classificacao"],
            "geh_oficial": geh_oficial_str,
            "lon": f"{lons[i]:.6f}",
            "lat": f"{lats[i]:.6f}",
            "vmda_oficial": vmda_oficial_str,
            "vmda_krig": vmda_krig_str,
            "var_krig": var_krig_str,
            "vmda_loo": vmda_loo_str,
            "geh_loo": geh_loo_str,
            "faixa_geh_loo": faixa_loo_str,
        })

    saida_camada.parent.mkdir(parents=True, exist_ok=True)
    cab_camada = [
        "id_pnct", "br", "uf", "classificacao", "geh_oficial",
        "lon", "lat", "vmda_oficial", "vmda_krig", "var_krig",
        "vmda_loo", "geh_loo", "faixa_geh_loo",
    ]
    with open(saida_camada, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cab_camada, lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas_camada)

    sha_camada = calcular_sha256(saida_camada)

    # 11. Gravação determinística de resultados_kriging_benchmark_2025_metricas.csv (Decisão 10)
    linhas_metricas: list[dict[str, Any]] = []

    # LOOCV Contados (kriging)
    linhas_metricas.append({
        "comparacao": "loocv_contados",
        "modelo": "kriging_ordinario",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "rmse",
        "valor": f"{m_loo['rmse']:.4f}",
        "n": n_cl,
        "motivo": "",
    })
    linhas_metricas.append({
        "comparacao": "loocv_contados",
        "modelo": "kriging_ordinario",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "mae",
        "valor": f"{m_loo['mae']:.4f}",
        "n": n_cl,
        "motivo": "",
    })
    linhas_metricas.append({
        "comparacao": "loocv_contados",
        "modelo": "kriging_ordinario",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "me",
        "valor": f"{m_loo['me']:.4f}",
        "n": n_cl,
        "motivo": "",
    })
    linhas_metricas.append({
        "comparacao": "loocv_contados",
        "modelo": "kriging_ordinario",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "pct_geh_menor_5",
        "valor": f"{m_loo['pct_geh_menor_5']:.4f}",
        "n": n_cl,
        "motivo": "",
    })

    # LOOCV Contados (oficial)
    linhas_metricas.append({
        "comparacao": "loocv_contados",
        "modelo": "oficial_dnit",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "rmse",
        "valor": "",
        "n": n_cl,
        "motivo": "contagem_bruta_nao_publicada",
    })
    linhas_metricas.append({
        "comparacao": "loocv_contados",
        "modelo": "oficial_dnit",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "mae",
        "valor": "",
        "n": n_cl,
        "motivo": "contagem_bruta_nao_publicada",
    })
    linhas_metricas.append({
        "comparacao": "loocv_contados",
        "modelo": "oficial_dnit",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "pct_geh_menor_5",
        "valor": f"{pct_a_oficial_loocv:.4f}",
        "n": n_cl,
        "motivo": "",
    })

    # Subamostragem (kriging e oficial)
    for f in fracoes:
        sub = sub_resultados[f]
        f_str = f"{f:.1f}"

        # Kriging RMSE
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "media", "metrica": "rmse", "valor": f"{np.mean(sub['rmse']):.4f}",
            "n": r_replicas, "motivo": "",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "p2_5", "metrica": "rmse", "valor": f"{np.percentile(sub['rmse'], 2.5):.4f}",
            "n": r_replicas, "motivo": "",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "p97_5", "metrica": "rmse", "valor": f"{np.percentile(sub['rmse'], 97.5):.4f}",
            "n": r_replicas, "motivo": "",
        })

        # Kriging MAE
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "media", "metrica": "mae", "valor": f"{np.mean(sub['mae']):.4f}",
            "n": r_replicas, "motivo": "",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "p2_5", "metrica": "mae", "valor": f"{np.percentile(sub['mae'], 2.5):.4f}",
            "n": r_replicas, "motivo": "",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "p97_5", "metrica": "mae", "valor": f"{np.percentile(sub['mae'], 97.5):.4f}",
            "n": r_replicas, "motivo": "",
        })

        # Kriging ME
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "media", "metrica": "me", "valor": f"{np.mean(sub['me']):.4f}",
            "n": r_replicas, "motivo": "",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "p2_5", "metrica": "me", "valor": f"{np.percentile(sub['me'], 2.5):.4f}",
            "n": r_replicas, "motivo": "",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "p97_5", "metrica": "me", "valor": f"{np.percentile(sub['me'], 97.5):.4f}",
            "n": r_replicas, "motivo": "",
        })

        # Kriging %GEH<5
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "media", "metrica": "pct_geh_menor_5", "valor": f"{np.mean(sub['pct_geh_menor_5']):.4f}",
            "n": r_replicas, "motivo": "",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "p2_5", "metrica": "pct_geh_menor_5", "valor": f"{np.percentile(sub['pct_geh_menor_5'], 2.5):.4f}",
            "n": r_replicas, "motivo": "",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "kriging_ordinario", "fracao": f_str,
            "estatistica": "p97_5", "metrica": "pct_geh_menor_5", "valor": f"{np.percentile(sub['pct_geh_menor_5'], 97.5):.4f}",
            "n": r_replicas, "motivo": "",
        })

        # Oficial RMSE / MAE
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "oficial_dnit", "fracao": f_str,
            "estatistica": "media", "metrica": "rmse", "valor": "",
            "n": r_replicas, "motivo": "contagem_bruta_nao_publicada",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "oficial_dnit", "fracao": f_str,
            "estatistica": "media", "metrica": "mae", "valor": "",
            "n": r_replicas, "motivo": "contagem_bruta_nao_publicada",
        })

        # Oficial %GEH<5 (%A)
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "oficial_dnit", "fracao": f_str,
            "estatistica": "media", "metrica": "pct_geh_menor_5", "valor": f"{np.mean(sub['oficial_a']):.4f}",
            "n": r_replicas, "motivo": "",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "oficial_dnit", "fracao": f_str,
            "estatistica": "p2_5", "metrica": "pct_geh_menor_5", "valor": f"{np.percentile(sub['oficial_a'], 2.5):.4f}",
            "n": r_replicas, "motivo": "",
        })
        linhas_metricas.append({
            "comparacao": "subamostra", "modelo": "oficial_dnit", "fracao": f_str,
            "estatistica": "p97_5", "metrica": "pct_geh_menor_5", "valor": f"{np.percentile(sub['oficial_a'], 97.5):.4f}",
            "n": r_replicas, "motivo": "",
        })

    # Concordância nos não-contados
    linhas_metricas.append({
        "comparacao": "concordancia_nao_contados",
        "modelo": "kriging_ordinario",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "rmse",
        "valor": f"{m_conc['rmse']:.4f}",
        "n": len(nao_cl_com_vmda),
        "motivo": "",
    })
    linhas_metricas.append({
        "comparacao": "concordancia_nao_contados",
        "modelo": "kriging_ordinario",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "mae",
        "valor": f"{m_conc['mae']:.4f}",
        "n": len(nao_cl_com_vmda),
        "motivo": "",
    })
    linhas_metricas.append({
        "comparacao": "concordancia_nao_contados",
        "modelo": "kriging_ordinario",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "me",
        "valor": f"{m_conc['me']:.4f}",
        "n": len(nao_cl_com_vmda),
        "motivo": "",
    })
    linhas_metricas.append({
        "comparacao": "concordancia_nao_contados",
        "modelo": "kriging_ordinario",
        "fracao": "",
        "estatistica": "valor",
        "metrica": "pct_geh_menor_5",
        "valor": f"{m_conc['pct_geh_menor_5']:.4f}",
        "n": len(nao_cl_com_vmda),
        "motivo": "",
    })

    saida_metricas.parent.mkdir(parents=True, exist_ok=True)
    cab_metricas = [
        "comparacao", "modelo", "fracao", "estatistica",
        "metrica", "valor", "n", "motivo",
    ]
    with open(saida_metricas, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cab_metricas, lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas_metricas)

    sha_metricas = calcular_sha256(saida_metricas)

    # 12. Gravação determinística de .prov.json (Decisão 10)
    gdal_ver = ".".join(map(str, pyogrio.__gdal_version__)) if hasattr(pyogrio, "__gdal_version__") else "desconhecido"
    versoes = {
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
        "pyogrio": str(pyogrio.__version__),
        "gdal": gdal_ver,
    }

    variograma_meta = {
        "modelo": modelo_var.tipo,
        "pepita": round(modelo_var.pepita, 4),
        "patamar": round(modelo_var.patamar, 4),
        "alcance": round(modelo_var.alcance, 4),
        "sse": round(modelo_var.sse, 6),
    }

    gerado_em_camada = datetime.now(timezone.utc).isoformat()
    if saida_camada_prov.exists():
        try:
            with open(saida_camada_prov, encoding="utf-8") as f_prev:
                prov_prev = json.load(f_prev)
            if prov_prev.get("csv_sha256") == sha_camada and "gerado_em" in prov_prev:
                gerado_em_camada = prov_prev["gerado_em"]
        except Exception:
            pass

    prov_camada = {
        "script": "bin/kriging_benchmark_2025.py",
        "gerado_em": gerado_em_camada,
        "entradas": info_brutos,
        "csv_sha256": sha_camada,
        "sha256": sha_camada,
        "variograma": variograma_meta,
        "semente": semente,
        "links_total": n_links,
        "links_cl": n_cl,
        "predicoes_negativas": n_negativos,
        "versoes": versoes,
    }
    with open(saida_camada_prov, "w", encoding="utf-8") as f:
        json.dump(prov_camada, f, indent=2, ensure_ascii=False)
        f.write("\n")

    gerado_em_metricas = datetime.now(timezone.utc).isoformat()
    if saida_metricas_prov.exists():
        try:
            with open(saida_metricas_prov, encoding="utf-8") as f_prev:
                prov_prev = json.load(f_prev)
            if prov_prev.get("csv_sha256") == sha_metricas and "gerado_em" in prov_prev:
                gerado_em_metricas = prov_prev["gerado_em"]
        except Exception:
            pass

    prov_metricas = {
        "script": "bin/kriging_benchmark_2025.py",
        "gerado_em": gerado_em_metricas,
        "entradas": info_brutos,
        "csv_sha256": sha_metricas,
        "sha256": sha_metricas,
        "variograma": variograma_meta,
        "semente": semente,
        "R": r_replicas,
        "fracoes": list(fracoes),
        "versoes": versoes,
    }
    with open(saida_metricas_prov, "w", encoding="utf-8") as f:
        json.dump(prov_metricas, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return {
        "modelo_variograma": modelo_var,
        "loocv_metricas": m_loo,
        "pct_a_oficial": pct_a_oficial_loocv,
        "concordancia_metricas": m_conc,
        "sub_resultados": sub_resultados,
        "sha_camada": sha_camada,
        "sha_metricas": sha_metricas,
        "predicoes_negativas": n_negativos,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark de Kriging Ordinário × VMDa oficial do DNIT (PNCT 2025)"
    )
    parser.add_argument("--raw-dir", type=pathlib.Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--saida-camada", type=pathlib.Path, default=DEFAULT_CAMADA_CSV)
    parser.add_argument("--saida-camada-prov", type=pathlib.Path, default=DEFAULT_CAMADA_PROV)
    parser.add_argument("--saida-metricas", type=pathlib.Path, default=DEFAULT_METRICAS_CSV)
    parser.add_argument("--saida-metricas-prov", type=pathlib.Path, default=DEFAULT_METRICAS_PROV)
    parser.add_argument("--semente", type=int, default=SEMENTE)
    parser.add_argument("--r-replicas", type=int, default=R_REPLICAS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 70)
    print("Benchmark Kriging Ordinário × VMDa oficial (PNCT 2025 - Corredores)")
    print("=" * 70)

    res = executar_pipeline(
        raw_dir=args.raw_dir,
        manifest_path=args.manifest,
        saida_camada=args.saida_camada,
        saida_camada_prov=args.saida_camada_prov,
        saida_metricas=args.saida_metricas,
        saida_metricas_prov=args.saida_metricas_prov,
        semente=args.semente,
        r_replicas=args.r_replicas,
    )

    mod = res["modelo_variograma"]
    m_loo = res["loocv_metricas"]
    pct_a = res["pct_a_oficial"]
    m_conc = res["concordancia_metricas"]

    print("\n--- VARIOGRAMA AJUSTADO (277 CL) ---")
    print(f"Modelo: {mod.tipo.upper()} | Pepita (C0): {mod.pepita:.2f} | Patamar (C0+C): {mod.patamar:.2f}")
    print(f"Alcance prático (a): {mod.alcance / 1000.0:.2f} km | SSE ponderado: {mod.sse:.4e}")

    print("\n--- VALIDAÇÃO CRUZADA (LOOCV nos 277 CL) ---")
    print(f"Kriging Ordinário: RMSE = {m_loo['rmse']:.2f} | MAE = {m_loo['mae']:.2f} | ME = {m_loo['me']:.2f} | %GEH<5 = {m_loo['%GEH<5']:.2f}%")
    print(f"Oficial DNIT:      RMSE = [não calculável] | MAE = [não calculável] | %GEH<5 (Nota A) = {pct_a:.2f}%")
    print(f"Distribuição faixas Kriging LOOCV: {m_loo['faixas']}")

    print("\n--- CONCORDÂNCIA NOS NÃO-CONTADOS (2.018 links com volume modelado) ---")
    print(f"Kriging × Oficial: RMSE = {m_conc['rmse']:.2f} | MAE = {m_conc['mae']:.2f} | %GEH<5 = {m_conc['%GEH<5']:.2f}%")

    print("\n--- ARTEFATOS GRAVADOS ---")
    print(f"Camada:   {args.saida_camada} (sha256: {res['sha_camada']})")
    print(f"Métricas: {args.saida_metricas} (sha256: {res['sha_metricas']})")
    print(f"Predições negativas: {res['predicoes_negativas']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
