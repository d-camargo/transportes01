#!/usr/bin/env python3
"""Chave `leitura` no `.prov.json` de um gráfico — único caminho de escrita.

Contrato (todas as bases; guarda em `tests/test_leitura_grafico.py`): no topo
do prov, `leitura` é uma lista não vazia de itens

    {"tipo": "estrutura|divergencia|desempenho|cautela",
     "frase": "frase em PT-BR que afirma um achado com número",
     "numeros": [1.234, 56.7],
     "origem": {"csv": "bases/<slug>/.../x.csv", "sha256": "...",
                "celulas": [{"coluna": "...", "filtro": {"col": "valor", ...}}, ...]},
     "parametros": [0.67, 1.5, 5, 2024]}          # opcional

mais `leitura_script` (caminho em `bin/`) e `leitura_gerada_em`.
`numeros[i]` <-> `celulas[i]`: o filtro casa exatamente 1 linha do CSV e o
valor da coluna nessa linha, lido como float do texto do CSV, é `numeros[i]`
(igualdade exata). `parametros` são constantes de método citadas na frase
(limiares, ano, n mínimo), vindas de constante do script — nunca dado.

A frase é montada por template no script da figura a partir das células:
nenhum modelo escreve frase nem número. Rodovia vai sempre no formato
`BR-NNN` (a guarda remove esse código antes de extrair os números da frase).

Stdlib-only, de propósito: os scripts de figura chamam este módulo no modo
`--so-leitura`, que não importa matplotlib nem desenha.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent

TIPOS = ("estrutura", "divergencia", "desempenho", "cautela")
CHAVES_LEITURA = ("leitura", "leitura_script", "leitura_gerada_em")


def sha256_arquivo(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_br(valor: float, casas: int) -> str:
    """Número em notação PT-BR: milhar com `.`, decimal com `,`.
    `fmt_br(27122.4, 0)` -> `"27.122"`; `fmt_br(0.6712, 2)` -> `"0,67"`."""
    texto = f"{valor:,.{casas}f}"
    if texto.startswith("-") and set(texto[1:]) <= set("0.,"):
        texto = texto[1:]  # sem "-0,00"
    return texto.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def ler_csv(path: pathlib.Path) -> list:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def linhas_do_filtro(linhas: list, filtro: dict) -> list:
    """Linhas cujo texto bate EXATAMENTE com cada `col: valor` do filtro (AND)."""
    return [ln for ln in linhas if all(ln.get(k) == v for k, v in filtro.items())]


def valor_da_celula(linhas: list, celula: dict) -> float:
    """Float do texto da `coluna` na ÚNICA linha que casa o `filtro`.
    Erro duro se o filtro casar 0 ou 2+ linhas, ou se a célula não for número."""
    filtro, coluna = celula["filtro"], celula["coluna"]
    casadas = linhas_do_filtro(linhas, filtro)
    if len(casadas) != 1:
        raise ValueError(f"filtro {filtro} casa {len(casadas)} linhas (esperado 1)")
    if coluna not in casadas[0]:
        raise ValueError(f"coluna '{coluna}' não existe no CSV")
    try:
        return float(casadas[0][coluna])
    except (TypeError, ValueError):
        raise ValueError(
            f"célula {coluna} @ {filtro} não é número: {casadas[0][coluna]!r}"
        ) from None


def item(tipo: str, frase: str, numeros: list, csv: str, celulas: list,
         parametros: list | None = None, root: pathlib.Path = ROOT) -> dict:
    """Monta um item de `leitura`, conferindo na hora (G3) que cada
    `numeros[i]` é o valor da célula `celulas[i]` do CSV, e preenchendo o
    sha256 do CSV. `csv` é o caminho relativo à raiz do repo."""
    if tipo not in TIPOS:
        raise ValueError(f"tipo inválido: {tipo!r} (esperado um de {TIPOS})")
    if not numeros or len(numeros) != len(celulas):
        raise ValueError(
            f"numeros ({len(numeros)}) e celulas ({len(celulas)}) precisam ter o "
            "mesmo tamanho, não nulo"
        )
    path = root / csv
    linhas = ler_csv(path)
    for i, (num, cel) in enumerate(zip(numeros, celulas)):
        valor = valor_da_celula(linhas, cel)
        if valor != float(num):
            raise ValueError(
                f"numeros[{i}] = {num!r}, mas a célula {cel['coluna']} @ "
                f"{cel['filtro']} vale {valor!r} em {csv}"
            )
    saida = {
        "tipo": tipo,
        "frase": frase,
        "numeros": list(numeros),
        "origem": {
            "csv": csv,
            "sha256": sha256_arquivo(path),
            "celulas": [
                {"coluna": c["coluna"], "filtro": dict(c["filtro"])} for c in celulas
            ],
        },
    }
    if parametros:
        saida["parametros"] = list(parametros)
    return saida


def _sha_imagens(prov: dict, root: pathlib.Path) -> dict:
    """{arquivo: (sha_no_prov, sha_em_disco)} de `grafico` e `grafico_pdf`."""
    saida = {}
    for chave in ("grafico", "grafico_pdf"):
        if chave not in prov:
            continue
        arq = prov[chave]["arquivo"]
        saida[arq] = (prov[chave]["sha256"], sha256_arquivo(root / arq))
    return saida


def _confere_imagens(prov: dict, root: pathlib.Path, momento: str) -> None:
    imagens = _sha_imagens(prov, root)
    if "grafico" not in prov:
        raise ValueError("prov sem 'grafico'")
    for arq, (no_prov, em_disco) in imagens.items():
        if no_prov != em_disco:
            raise ValueError(
                f"{momento}: sha256 de {arq} em disco ({em_disco}) difere do prov "
                f"({no_prov}) — a leitura não pode ser gravada sobre imagem divergente"
            )


def gravar_leitura(prov_path, leitura: list, script: str,
                   root: pathlib.Path = ROOT) -> dict:
    """Acrescenta `leitura`, `leitura_script` e `leitura_gerada_em` ao prov
    existente e regrava. Confere que o sha256 de PNG/PDF em disco é o do
    prov ANTES e DEPOIS; todas as outras chaves ficam com o valor idêntico.
    Retorna o prov gravado."""
    prov_path = pathlib.Path(prov_path)
    if not leitura:
        raise ValueError("leitura vazia")
    for it in leitura:
        if it.get("tipo") not in TIPOS:
            raise ValueError(f"item com tipo inválido: {it.get('tipo')!r}")
    if not script.startswith("bin/") or not (root / script).is_file():
        raise ValueError(f"leitura_script precisa ser um arquivo em bin/: {script!r}")

    texto = prov_path.read_text(encoding="utf-8")
    prov = json.loads(texto)
    _confere_imagens(prov, root, "antes")
    outras = {k: json.dumps(v, ensure_ascii=False, sort_keys=True)
              for k, v in prov.items() if k not in CHAVES_LEITURA}

    prov["leitura"] = leitura
    prov["leitura_script"] = script
    prov["leitura_gerada_em"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

    depois = {k: json.dumps(v, ensure_ascii=False, sort_keys=True)
              for k, v in prov.items() if k not in CHAVES_LEITURA}
    if depois != outras:
        raise RuntimeError("gravar_leitura alteraria chaves fora de leitura*")

    tmp = prov_path.with_name(prov_path.name + ".tmp")
    tmp.write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, prov_path)

    _confere_imagens(json.loads(prov_path.read_text(encoding="utf-8")), root, "depois")
    return prov
