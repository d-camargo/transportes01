#!/usr/bin/env python3
"""Parâmetros e resultado do envelope de permutação do pré-teste de estrutura espacial (R1-16).

Consolida, sem reexecutar, o teste de permutação (envelope nulo) já gravado por
``bin/network_kriging_preteste.py``:

- parâmetros efetivos (``n_perm``, ``semente``) lidos do ``.prov.json`` do
  variograma e conferidos contra os literais do fonte do pré-teste (lido com
  ``ast``, sem executar);
- quantis do envelope, método de quantil e regra de rejeição extraídos do
  corpo de ``envelope_permutacao`` no mesmo fonte;
- contagem de classes abaixo do envelope nas 3 primeiras classes, recomputada
  do variograma e reconciliada com o resumo do pré-teste.

Gera:
- bases/pnct-vmda/resultados/preteste_permutacao_resumo.csv (+ .prov.json)

Roda exclusivamente com a biblioteca padrão (stdlib-only). Qualquer divergência
entre fonte, ``.prov.json`` e CSVs é erro duro — nunca ajuste.
"""

from __future__ import annotations

import ast
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Any, Sequence

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTADOS = ROOT / "bases" / "pnct-vmda" / "resultados"
FONTE_PRETESTE = ROOT / "bin" / "network_kriging_preteste.py"
CSV_VARIOGRAMA = RESULTADOS / "network_kriging_preteste_variograma.csv"
CSV_RESUMO = RESULTADOS / "network_kriging_preteste_resumo.csv"
CSV_SAIDA = RESULTADOS / "preteste_permutacao_resumo.csv"

# Constantes de módulo do pré-teste que têm que existir como literal (Decisão 1).
CONSTANTES_FONTE: tuple[str, ...] = ("N_PERM", "SEMENTE", "N_CLASSES", "MIN_PARES")

# Conjunto de pares de cada métrica: espelha `pares_dict` em
# bin/network_kriging_preteste.py L1460-1464 (o plano cita L1458-1462; o bloco
# começa em `classes_dict`, L1455). `n_pares` não distingue os casos porque
# hoje todos os 528 pares estão conectados — por isso o dicionário é fixado
# aqui e conferido contra as métricas do CSV (Decisão 4).
CONJUNTO_PARES: dict[str, str] = {
    "rede": "conectados",
    "euclidiana": "conectados",
    "euclidiana_todos": "todos",
}

# Gerador usado em envelope_permutacao: `rng = np.random.default_rng(semente)`
# (bin/network_kriging_preteste.py L862).
GERADOR: str = "numpy.random.default_rng"

# Como a permutação é aplicada em envelope_permutacao (L852-940): a cada
# iteração, UMA permutação de y entre os postos, aplicada simultaneamente às
# três métricas, com classes de distância (e pares de cada classe) fixas.
APLICACAO_PERMUTACAO: str = "y_entre_postos_mesma_perm_todas_metricas_classes_fixas"

# Método de quantil quando nenhuma chamada np.percentile passa `method=`.
METODO_QUANTIL_PADRAO: str = "linear"

# Regra de rejeição esperada (Compare `gamma_val < p025`, L932).
REGRA_REJEICAO: str = "gamma<env_p025"

# Número de classes avaliadas: `cls_*[:3]` em L1490-1496.
N_CLASSES_AVALIADAS: int = 3

COLUNAS: list[str] = [
    "metrica",
    "conjunto_pares",
    "n_pares",
    "n_perm",
    "semente",
    "gerador",
    "versao_numpy",
    "aplicacao_permutacao",
    "n_quantis_env",
    "quantil_inferior",
    "quantil_superior",
    "metodo_quantil",
    "cobertura_envelope",
    "regra_rejeicao",
    "nivel_significancia",
    "n_classes_avaliadas",
    "n_classes_abaixo_3prim",
    "classes_abaixo_3prim",
    "limiar_estrutura",
    "tem_estrutura",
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


def prov_vizinho(caminho_csv: pathlib.Path) -> pathlib.Path:
    """Caminho do .prov.json vizinho a um CSV."""
    return caminho_csv.with_suffix(".prov.json")


# ---------------------------------------------------------------------------
# Funções puras (Decisões 1 a 5)
# ---------------------------------------------------------------------------

def _literal_numerico(no: ast.AST) -> int | float | None:
    """Valor de um nó Constant numérico (sem bool), ou None."""
    if isinstance(no, ast.Constant) and isinstance(no.value, (int, float)) \
            and not isinstance(no.value, bool):
        return no.value
    return None


def _e_np_percentile(no: ast.AST) -> bool:
    """True se o nó é uma chamada `np.percentile(...)`."""
    return (
        isinstance(no, ast.Call)
        and isinstance(no.func, ast.Attribute)
        and no.func.attr == "percentile"
        and isinstance(no.func.value, ast.Name)
        and no.func.value.id == "np"
    )


def extrair_parametros_fonte(texto: str) -> dict[str, Any]:
    """Extrai do fonte do pré-teste (via ast, sem executar) os parâmetros do envelope.

    Retorna dict com: as constantes de módulo de CONSTANTES_FONTE, `percentis`
    (segundos argumentos literais das chamadas np.percentile dentro de
    envelope_permutacao, na ordem do fonte, sem duplicatas), `metodo_quantil`,
    `regra_rejeicao` e `limiar_estrutura`. Ausência de qualquer item é ValueError.
    """
    arvore = ast.parse(texto)

    # 1. Constantes de módulo (atribuição anotada com literal).
    params: dict[str, Any] = {}
    for no in arvore.body:
        if isinstance(no, ast.AnnAssign) and isinstance(no.target, ast.Name) \
                and no.target.id in CONSTANTES_FONTE and no.value is not None:
            valor = _literal_numerico(no.value)
            if valor is None:
                raise ValueError(
                    f"constante {no.target.id} não é atribuída a um literal numérico no fonte"
                )
            params[no.target.id] = valor
    ausentes = [c for c in CONSTANTES_FONTE if c not in params]
    if ausentes:
        raise ValueError(f"constante(s) de módulo ausente(s) no fonte: {ausentes}")

    # 2. Corpo de envelope_permutacao.
    funcoes = [
        no for no in arvore.body
        if isinstance(no, ast.FunctionDef) and no.name == "envelope_permutacao"
    ]
    if len(funcoes) != 1:
        raise ValueError(
            f"esperada exatamente 1 função envelope_permutacao no fonte, achadas {len(funcoes)}"
        )
    env = funcoes[0]

    percentis: list[float] = []
    metodos: set[str] = set()
    for no in ast.walk(env):
        if not _e_np_percentile(no):
            continue
        if len(no.args) < 2:
            raise ValueError("chamada np.percentile sem segundo argumento posicional")
        valor = _literal_numerico(no.args[1])
        if valor is None:
            raise ValueError("segundo argumento de np.percentile não é literal numérico")
        if valor not in percentis:
            percentis.append(valor)
        for kw in no.keywords:
            if kw.arg == "method":
                if not (isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)):
                    raise ValueError("method= de np.percentile não é literal de texto")
                metodos.add(kw.value.value)
    if not percentis:
        raise ValueError("nenhuma chamada np.percentile em envelope_permutacao")
    if len(metodos) > 1:
        raise ValueError(f"chamadas np.percentile com métodos diferentes: {sorted(metodos)}")
    params["percentis"] = percentis
    params["metodo_quantil"] = metodos.pop() if metodos else METODO_QUANTIL_PADRAO

    # 3. Regra de rejeição: Compare `gamma_val < p025`.
    achou_regra = any(
        isinstance(no, ast.Compare)
        and isinstance(no.left, ast.Name) and no.left.id == "gamma_val"
        and len(no.ops) == 1 and isinstance(no.ops[0], ast.Lt)
        and isinstance(no.comparators[0], ast.Name) and no.comparators[0].id == "p025"
        for no in ast.walk(env)
    )
    if not achou_regra:
        raise ValueError(
            "regra de rejeição mudou (Compare `gamma_val < p025` não encontrado em "
            "envelope_permutacao), rever o plano"
        )
    params["regra_rejeicao"] = REGRA_REJEICAO

    # 4. Limiar de estrutura: `r2_*_count >= <literal>` (L1491-1497).
    limiares: set[int | float] = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Compare) and isinstance(no.left, ast.Name) \
                and no.left.id.startswith("r2_") and no.left.id.endswith("_count") \
                and len(no.ops) == 1 and isinstance(no.ops[0], ast.GtE):
            valor = _literal_numerico(no.comparators[0])
            if valor is None:
                raise ValueError(f"limiar de {no.left.id} não é literal numérico")
            limiares.add(valor)
    if len(limiares) != 1:
        raise ValueError(
            f"esperado um único limiar `r2_*_count >= n` no fonte, achados {sorted(limiares)}"
        )
    params["limiar_estrutura"] = limiares.pop()

    return params


def contar_abaixo(
    linhas_variograma: Sequence[dict[str, Any]],
    n: int = N_CLASSES_AVALIADAS,
) -> dict[str, tuple[int, list[int]]]:
    """Conta, por métrica, as classes 1..n com `abaixo_envelope == 1` (Decisão 3).

    Ordena por `classe` (int), exige que as n primeiras sejam exatamente 1..n e
    que a flag gravada bata com `gamma < env_p025` recomputado das colunas.
    Métricas na ordem em que aparecem no variograma.
    """
    por_metrica: dict[str, list[dict[str, Any]]] = {}
    for linha in linhas_variograma:
        por_metrica.setdefault(str(linha["metrica"]), []).append(linha)

    resultado: dict[str, tuple[int, list[int]]] = {}
    for metrica, linhas in por_metrica.items():
        ordenadas = sorted(linhas, key=lambda r: int(r["classe"]))
        primeiras = ordenadas[:n]
        classes = [int(r["classe"]) for r in primeiras]
        if classes != list(range(1, n + 1)):
            raise ValueError(
                f"métrica {metrica}: classes iniciais {classes} != {list(range(1, n + 1))}"
            )
        abaixo: list[int] = []
        for r in primeiras:
            flag = int(r["abaixo_envelope"])
            if flag not in (0, 1):
                raise ValueError(f"métrica {metrica} classe {r['classe']}: flag inválida {flag}")
            gamma, p025 = str(r["gamma"]).strip(), str(r["env_p025"]).strip()
            recomputada = 1 if (gamma and p025 and float(gamma) < float(p025)) else 0
            if recomputada != flag:
                raise ValueError(
                    f"métrica {metrica} classe {r['classe']}: abaixo_envelope={flag} gravado, "
                    f"mas gamma<env_p025 recomputado dá {recomputada}"
                )
            if flag == 1:
                abaixo.append(int(r["classe"]))
        resultado[metrica] = (len(abaixo), abaixo)
    return resultado


def _fracao(percentil: int | float) -> Decimal:
    """Percentil (0-100) -> fração com no máximo 6 casas."""
    return (Decimal(repr(percentil)) / Decimal(100)).quantize(
        Decimal("0.000001"), rounding=ROUND_HALF_UP
    )


def _fmt_decimal(d: Decimal) -> str:
    """Decimal sem zeros à direita e sem notação científica."""
    texto = format(d.normalize(), "f")
    return texto


def consolidar(
    params_fonte: dict[str, Any],
    prov_var: dict[str, Any],
    prov_res: dict[str, Any],
    variograma: Sequence[dict[str, Any]],
    resumo: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aplica as guardas (Decisões 2 e 3) e monta uma linha por métrica (Decisão 4).

    Não confere sha256 de arquivo (isso é I/O, fica em main()).
    """
    # Guarda (a): constantes dos dois prov idênticas.
    const_var = prov_var.get("constantes")
    const_res = prov_res.get("constantes")
    if not isinstance(const_var, dict) or const_var != const_res:
        raise ValueError("constantes do prov do variograma != constantes do prov do resumo")

    # Guarda (b): prov == literais do fonte.
    pares_conferir = {
        "n_perm": "N_PERM",
        "semente": "SEMENTE",
        "n_classes": "N_CLASSES",
        "min_pares": "MIN_PARES",
    }
    for chave_prov, nome_fonte in pares_conferir.items():
        if chave_prov not in const_var:
            raise ValueError(f"prov do variograma sem constantes.{chave_prov}")
        if const_var[chave_prov] != params_fonte[nome_fonte]:
            raise ValueError(
                f"constantes.{chave_prov}={const_var[chave_prov]} no prov, mas "
                f"{nome_fonte}={params_fonte[nome_fonte]} no fonte"
            )

    versao_numpy = (prov_var.get("versoes") or {}).get("numpy")
    if not versao_numpy or versao_numpy != (prov_res.get("versoes") or {}).get("numpy"):
        raise ValueError("versoes.numpy ausente ou divergente entre os dois prov")

    # Quantis do envelope.
    percentis = params_fonte["percentis"]
    if len(percentis) != 2:
        raise ValueError(f"envelope exige 2 quantis (inferior e superior), extraídos {percentis}")
    q_inf, q_sup = _fracao(min(percentis)), _fracao(max(percentis))
    cobertura = q_sup - q_inf

    # Contagem e reconciliação com o resumo (Decisão 3).
    contagem = contar_abaixo(variograma, N_CLASSES_AVALIADAS)
    resumo_metricas = {
        str(r["metrica"]): r for r in resumo if str(r["metrica"]) != "veredito"
    }
    if set(contagem) != set(resumo_metricas):
        raise ValueError(
            f"métricas do variograma {sorted(contagem)} != métricas do resumo "
            f"{sorted(resumo_metricas)}"
        )
    if set(contagem) != set(CONJUNTO_PARES):
        raise ValueError(
            f"métricas do variograma {sorted(contagem)} != chaves de CONJUNTO_PARES "
            f"{sorted(CONJUNTO_PARES)}"
        )

    limiar = params_fonte["limiar_estrutura"]
    linhas: list[dict[str, Any]] = []
    for metrica, (n_abaixo, classes) in contagem.items():
        r = resumo_metricas[metrica]
        n_resumo = int(r["n_classes_abaixo_envelope_3prim"])
        if n_abaixo != n_resumo:
            raise ValueError(
                f"métrica {metrica}: contagem recomputada {n_abaixo} != "
                f"n_classes_abaixo_envelope_3prim={n_resumo} do resumo"
            )
        tem_estrutura = int(r["tem_estrutura"])
        if tem_estrutura != int(n_abaixo >= limiar):
            raise ValueError(
                f"métrica {metrica}: tem_estrutura={tem_estrutura} no resumo, mas "
                f"{n_abaixo} >= {limiar} dá {int(n_abaixo >= limiar)}"
            )
        linhas.append({
            "metrica": metrica,
            "conjunto_pares": CONJUNTO_PARES[metrica],
            "n_pares": int(r["n_pares"]),
            "n_perm": const_var["n_perm"],
            "semente": const_var["semente"],
            "gerador": GERADOR,
            "versao_numpy": versao_numpy,
            "aplicacao_permutacao": APLICACAO_PERMUTACAO,
            "n_quantis_env": len(percentis),
            "quantil_inferior": _fmt_decimal(q_inf),
            "quantil_superior": _fmt_decimal(q_sup),
            "metodo_quantil": params_fonte["metodo_quantil"],
            "cobertura_envelope": _fmt_decimal(cobertura),
            "regra_rejeicao": params_fonte["regra_rejeicao"],
            # Regra só olha a cauda inferior: unilateral por classe, nível = quantil inferior.
            "nivel_significancia": _fmt_decimal(q_inf),
            "n_classes_avaliadas": N_CLASSES_AVALIADAS,
            "n_classes_abaixo_3prim": n_abaixo,
            "classes_abaixo_3prim": ";".join(str(c) for c in classes),
            "limiar_estrutura": limiar,
            "tem_estrutura": tem_estrutura,
        })
    return linhas


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _ler_json(caminho: pathlib.Path) -> dict[str, Any]:
    with open(caminho, "r", encoding="utf-8") as f:
        return json.load(f)


def _ler_csv(caminho: pathlib.Path) -> list[dict[str, str]]:
    with open(caminho, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    commit = obter_git_commit(ROOT)
    prov_saida = prov_vizinho(CSV_SAIDA)

    for caminho in (FONTE_PRETESTE, CSV_VARIOGRAMA, CSV_RESUMO,
                    prov_vizinho(CSV_VARIOGRAMA), prov_vizinho(CSV_RESUMO)):
        if not caminho.exists():
            print(f"ERRO: arquivo de entrada não encontrado: {caminho}", file=sys.stderr)
            return 1

    prov_var = _ler_json(prov_vizinho(CSV_VARIOGRAMA))
    prov_res = _ler_json(prov_vizinho(CSV_RESUMO))

    # Guarda (c): csv_sha256 de cada prov == sha256 do CSV em disco.
    shas: dict[pathlib.Path, str] = {}
    for caminho_csv, prov in ((CSV_VARIOGRAMA, prov_var), (CSV_RESUMO, prov_res)):
        esperado = prov.get("csv_sha256")
        calculado = calcular_sha256(caminho_csv)
        if calculado != esperado:
            print(
                f"ERRO DURO: SHA-256 divergente em {caminho_csv.name}!\n"
                f"  Esperado (.prov.json): {esperado}\n"
                f"  Calculado no arquivo:  {calculado}",
                file=sys.stderr,
            )
            return 1
        shas[caminho_csv] = calculado

    try:
        params_fonte = extrair_parametros_fonte(FONTE_PRETESTE.read_text(encoding="utf-8"))
        linhas = consolidar(
            params_fonte, prov_var, prov_res,
            _ler_csv(CSV_VARIOGRAMA), _ler_csv(CSV_RESUMO),
        )
    except ValueError as e:
        print(f"ERRO DURO: {e}", file=sys.stderr)
        return 1

    sha_saida = gravar_csv(CSV_SAIDA, COLUNAS, linhas)

    entradas = {
        "network_kriging_preteste_variograma": {
            "caminho": str(CSV_VARIOGRAMA.resolve()),
            "sha256": shas[CSV_VARIOGRAMA],
            "commit": prov_var.get("commit", ""),
        },
        "network_kriging_preteste_variograma_prov": {
            "caminho": str(prov_vizinho(CSV_VARIOGRAMA).resolve()),
            "sha256": calcular_sha256(prov_vizinho(CSV_VARIOGRAMA)),
        },
        "network_kriging_preteste_resumo": {
            "caminho": str(CSV_RESUMO.resolve()),
            "sha256": shas[CSV_RESUMO],
            "commit": prov_res.get("commit", ""),
        },
        "network_kriging_preteste_resumo_prov": {
            "caminho": str(prov_vizinho(CSV_RESUMO).resolve()),
            "sha256": calcular_sha256(prov_vizinho(CSV_RESUMO)),
        },
        "network_kriging_preteste_fonte": {
            "caminho": str(FONTE_PRETESTE.resolve()),
            "sha256": calcular_sha256(FONTE_PRETESTE),
        },
    }
    constantes = {
        "parametros_fonte": params_fonte,
        "n_classes_avaliadas": N_CLASSES_AVALIADAS,
        "conjunto_pares": CONJUNTO_PARES,
    }
    prov = {
        "script": "bin/preteste_permutacao_resumo.py",
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "ressalva_commit_execucao": {
            "commit_prov_origem": prov_var.get("commit", ""),
            "nota": (
                "o commit gravado nos .prov.json do pré-teste é anterior ao commit que "
                "versionou bin/network_kriging_preteste.py; a prova de que os parâmetros "
                "efetivos são os do script versionado é a igualdade prov.constantes == "
                "literais do fonte, exigida por este script"
            ),
        },
        "csv_sha256": sha_saida,
        "sha256": sha_saida,
        "linhas": len(linhas),
    }
    with open(prov_saida, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"OK: {len(linhas)} linhas em {CSV_SAIDA.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
