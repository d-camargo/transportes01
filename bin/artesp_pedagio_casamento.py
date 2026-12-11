#!/usr/bin/env python3
"""Localização das praças de pedágio da ARTESP (KMZ do conjunto `malha-rodoviaria`) e casamento
com o nome das praças do volume diário 2024 (conjunto `volume-de-trafego`).

Só biblioteca padrão. Regras (todas determinísticas, nenhuma lista à mão fora das tabelas
declaradas abaixo, cada uma com a fonte do fato):

1. **Praça do volume** = (lote, nome-base). O nome-base é o campo `PRACA` do CSV de volume,
   normalizado (maiúsculas, sem acento) e SEM a palavra de sentido final (NORTE, SUL, LESTE,
   OESTE): "ITUPEVA NORTE" e "ITUPEVA SUL" viram a praça "ITUPEVA". EXTERNA/INTERNA/EXTERNO/
   INTERNO e letras (A, B) NÃO são sentido: o Rodoanel e Limeira A/B são praças distintas.
2. **Ponto do KMZ** = Placemark com geometria Point numa pasta "Sistema de Arrecadação" cuja
   descrição fala em praça/pórtico/pedágio. Rodovia, km e sentido saem da descrição por
   regex (descritivos; só a rodovia entra numa regra, a do est_coinc, em `pnct_pracas_contexto`).
3. **Casamento por nome**: o ponto vai para a praça do volume cujos tokens de nome estão todos
   no trecho inicial da descrição (antes da rodovia/km); vence a praça com mais tokens. Empate
   entre praças distintas = 'ambiguo' (sem casamento). Praças com código (P01 - NOME, L27/L28/L30)
   exigem também o mesmo código quando o ponto traz código. Pórtico "ponto a ponto" (free flow
   entre cidades) só casa com praça cujo nome tem PÓRTICO: não vira a praça de mesmo nome da cidade.
4. **Um ponto por praça**: os pontos casados com a mesma praça (um por sentido) viram o centroide
   (média de lat/lon); `dispersao_m` registra a maior distância ao centroide.
5. Só procura o ponto nos KMZ elegíveis do lote: `lXX.kmz` para o lote `LXX`, mais as exceções
   de `KMZ_EXTRA_POR_LOTE` (tabela abaixo, com a fonte do fato).
"""
from __future__ import annotations

import html
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

# --- Tabelas de fatos (explícitas) ------------------------------------------------------------

# Lotes do volume cujas praças estão em KMZ de OUTRO lote. A evidência é de nomes: o volume
# 2024 as lista sob o lote da esquerda e o KMZ do recurso da direita traz a praça de mesmo nome
# (no mesmo trecho). Nenhuma outra fonte oficial foi consultada.
KMZ_EXTRA_POR_LOTE: dict[str, tuple[str, ...]] = {
    # volume: "L03-TEBE|COLINA/MONTE ALTO/PIRANGI"; KMZ "Noroeste Paulista" (l31.kmz) traz
    # "PRAÇA DE PEDÁGIO_COLINA SP_326 KM_407+479", "_MONTE ALTO SP_323" e "_PIRANGI SP_351".
    "L03": ("l31",),
    # volume: "L12-VIAOESTE|OSASCO/BARUERI/ITAPEVI/ARAÇOIABA/ITÚ/SOROCABA/ALUMINIO/SÃO ROQUE";
    # KMZ "Rota Sorocabana" (l33.kmz) traz Araçoiaba, Alumínio, São Roque, Sorocaba e Itu; KMZ
    # "Raposo Castello" (l34.kmz) traz Itapevi, Barueri e Osasco.
    "L12": ("l33", "l34"),
}

# Grafias que o nome-base do volume e o do KMZ não resolvem por normalização. Chave: (lote,
# nome-base normalizado do volume); valor: o nome como o KMZ do lote escreve.
ALIAS_NOME: dict[tuple[str, str], str] = {
    # volume escreve "CAIERAS"; KMZ l01: "Praça de Pedagio de Caieiras SP348 km 36+200".
    ("L01", "CAIERAS"): "CAIEIRAS",
    # volume: "MORRO I NORTE"/"MORRO II SUL"; KMZ l20: "Morro Alto I SP 127 km 128+900" e
    # "Morro Alto II SP 127 Km 133+900".
    ("L20", "MORRO I"): "MORRO ALTO I",
    ("L20", "MORRO II"): "MORRO ALTO II",
    # volume: "RAPOSO TAVARES EXTERNA/INTERNA"; KMZ l24: "Praça 12 Raposo Externa km 24+000" e
    # "Praça 11 Raposo Interna km 24+700".
    ("L24", "RAPOSO TAVARES EXTERNA"): "RAPOSO EXTERNA",
    ("L24", "RAPOSO TAVARES INTERNA"): "RAPOSO INTERNA",
}

# Abreviações e grafias alternativas, por token inteiro (aplicadas aos dois lados).
ALIAS_TOKEN: dict[str, str] = {
    "ENG": "ENGENHEIRO",
    "STA": "SANTA",
    "STO": "SANTO",
    "PRES": "PRESIDENTE",
    "R": "RIO",  # "STA. CRUZ R. PARDO" (volume L16) = "Santa Cruz do Rio Pardo" (KMZ l16)
    "CASTELO": "CASTELLO",  # "Castelo Branco" (KMZ l24) x "CASTELLO BRANCO" (volume L24)
    "BITENCOURT": "BITTENCOURT",  # "Regis Bitencourt" (KMZ l24) x "REGIS BITTENCOURT" (volume L24)
}

STOPWORDS: frozenset[str] = frozenset({"DE", "DO", "DA", "DAS", "DOS", "E"})
SENTIDOS_FINAIS: tuple[str, ...] = ("NORTE", "SUL", "LESTE", "OESTE")
NUMERAIS_ROMANOS: frozenset[str] = frozenset({"I", "II", "III", "IV", "V"})

COLUNAS_KMZ_PRACAS: tuple[str, ...] = (
    "arquivo_kmz", "pasta", "descricao", "nome_kml", "nome_extraido", "rodovia", "km", "sentido",
    "lat", "lon", "lote_praca", "praca", "regra", "motivo",
)
COLUNAS_CASAMENTO_ARTESP: tuple[str, ...] = (
    "lote", "praca", "status", "motivo", "nomes_volume", "arquivos_kmz", "n_pontos_kmz",
    "rodovia", "rodovias", "kms", "lat", "lon", "dispersao_m", "coord_origem",
)


class KmzErro(ValueError):
    """KMZ ilegível ou sem KML."""


# --- Normalização -----------------------------------------------------------------------------

def sem_acento(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(texto)) if unicodedata.category(c) != "Mn")


def tokens(texto: str) -> list[str]:
    """Tokens de nome: maiúsculas, sem acento, só [A-Z0-9], abreviações expandidas, sem
    stopwords (de/do/da/das/dos/e), sem repetição, na ordem de aparição."""
    t = re.sub(r"[^A-Z0-9]+", " ", sem_acento(texto).upper()).split()
    saida: list[str] = []
    for tok in t:
        tok = ALIAS_TOKEN.get(tok, tok)
        if tok in STOPWORDS or tok in saida:
            continue
        saida.append(tok)
    return saida


def nome_base_volume(praca: str) -> str:
    """Nome-base da praça do volume: maiúsculas, sem acento, espaços colapsados, sem a palavra
    de sentido final (NORTE/SUL/LESTE/OESTE) e sem hífen pendente."""
    s = re.sub(r"\s+", " ", sem_acento(praca).upper()).strip()
    m = re.match(r"^(.*?)[\s\-]*\b(" + "|".join(SENTIDOS_FINAIS) + r")$", s)
    if m and m.group(1).strip(" -"):
        s = m.group(1).strip(" -")
    return s


def chave_praca_volume(lote: str, praca: str) -> dict[str, Any]:
    """Descreve a praça do volume: nome-base, tokens de busca e código (P01 - NOME), se houver."""
    base = nome_base_volume(praca)
    codigo = None
    nome_busca = ALIAS_NOME.get((lote, base), base)
    m = re.match(r"^P0*(\d+)\s*-\s*(.+)$", nome_busca)
    if m:
        codigo = int(m.group(1))
        nome_busca = m.group(2)
    tk = tokens(nome_busca)
    if codigo is not None and tk and tk[-1] in NUMERAIS_ROMANOS:
        tk = tk[:-1]  # "SÃO PEDRO II" (volume) x "São Pedro Nome_P8" (KMZ): o código decide
    return {"lote": lote, "praca": base, "tokens": tk, "codigo": codigo}


# --- Leitura do KMZ ---------------------------------------------------------------------------

def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _parse_xml(dados: bytes) -> ET.Element:
    try:
        return ET.fromstring(dados)
    except ET.ParseError:
        txt = dados.decode("utf-8", "replace")
        txt = re.sub(r"<(/?)\w+:(\w+)", r"<\1\2", txt)
        txt = re.sub(r"(\s)\w+:(\w+)=", r"\1\2=", txt)
        txt = re.sub(r'\sxmlns(:\w+)?="[^"]*"', "", txt)
        txt = re.sub(r"^<\?xml[^>]*\?>", "", txt.lstrip())
        try:
            return ET.fromstring(txt)
        except ET.ParseError as e:
            raise KmzErro(f"KML ilegível: {e}") from e


def _texto(el: ET.Element | None) -> str:
    if el is None:
        return ""
    bruto = "".join(el.itertext())
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", bruto))).strip()


def _filho(el: ET.Element, nome: str) -> ET.Element | None:
    for ch in el:
        if _local(ch.tag) == nome:
            return ch
    return None


def _ponto(pm: ET.Element) -> tuple[float, float] | None:
    for el in pm.iter():
        if _local(el.tag) == "Point":
            c = next((x for x in el.iter() if _local(x.tag) == "coordinates"), None)
            if c is None or not c.text:
                return None
            partes = c.text.strip().split(",")
            try:
                return float(partes[1]), float(partes[0])  # lat, lon
            except (IndexError, ValueError):
                return None
    return None


RE_RODOVIA = re.compile(r"\bSP[\s_\-]?0*(\d{2,3})\b", re.I)
RE_RODOVIA_TYPO = re.compile(r"\bP0*(\d{3})\b")  # "P330" (typo na descrição de Valinhos, l01)
RE_KM = re.compile(r"\bkm[\s_]*(\d+)(?:\s*([+,.])\s*(\d+))?", re.I)
RE_SENTIDO = re.compile(r"\bSentido[\s_\[:]*([A-Za-zÀ-ÿ/]+)", re.I)
RE_ALVO_DESCR = re.compile(r"PRA[ÇC]A|PED[ÁA]GIO|P[ÓO]RTICO", re.I)


def codigo_rodovia(descricao: str) -> str:
    m = RE_RODOVIA.search(descricao)
    if m:
        return f"SP-{int(m.group(1)):03d}"
    m = RE_RODOVIA_TYPO.search(descricao)
    return f"SP-{int(m.group(1)):03d}" if m else ""


def km_decimal(descricao: str) -> str:
    """Km da descrição em km decimais ('26+495' = 26.495; '82,000' = 82.0); '' se ausente.
    Depois de '+' são metros (/1000); depois de ',' ou '.' é fração decimal."""
    m = RE_KM.search(descricao)
    if not m:
        return ""
    valor = float(m.group(1))
    if m.group(2) == "+":
        valor += int(m.group(3)) / 1000.0
    elif m.group(2):
        valor += int(m.group(3)) / (10 ** len(m.group(3)))
    return f"{valor:.3f}"


def trecho_nome(descricao: str) -> str:
    """Trecho inicial da descrição, antes da rodovia ou do 'km' (onde mora o nome da praça)."""
    cortes = [len(descricao)]
    for rx in (RE_RODOVIA, RE_KM):
        m = rx.search(descricao)
        if m:
            cortes.append(m.start())
    m = RE_RODOVIA_TYPO.search(descricao)
    if m and not RE_RODOVIA.search(descricao):
        cortes.append(m.start())
    return descricao[: min(cortes)]


def _percorrer(el: ET.Element, pasta: list[str], saida: list[tuple[list[str], ET.Element]]) -> None:
    for ch in el:
        t = _local(ch.tag)
        if t in ("Folder", "Document"):
            nm = _filho(ch, "name")
            _percorrer(ch, pasta + [_texto(nm)], saida)
        elif t == "Placemark":
            saida.append((pasta, ch))


def ler_kmz_pracas(caminho: str | Any) -> list[dict[str, Any]]:
    """Lê um KMZ e devolve os pontos de praça/pórtico de pedágio (pasta 'Sistema de Arrecadação').

    Um dict por Placemark com Point: arquivo_kmz, pasta, descricao, nome_kml, rodovia, km,
    sentido, lat, lon. Erro claro se o KMZ não abre ou não tem KML.
    """
    import pathlib

    p = pathlib.Path(caminho)
    try:
        z = zipfile.ZipFile(p)
    except (zipfile.BadZipFile, OSError) as e:
        raise KmzErro(f"{p.name}: KMZ ilegível ({e})") from e
    kmls = [n for n in z.namelist() if n.lower().endswith(".kml")]
    if not kmls:
        raise KmzErro(f"{p.name}: sem .kml dentro do KMZ")
    raiz = _parse_xml(z.read(kmls[0]))
    placemarks: list[tuple[list[str], ET.Element]] = []
    _percorrer(raiz, [], placemarks)
    saida: list[dict[str, Any]] = []
    for pasta, pm in placemarks:
        if not any(re.search(r"arrecada", x, re.I) for x in pasta):
            continue
        pt = _ponto(pm)
        if pt is None:
            continue
        descr = _texto(_filho(pm, "description"))
        nome = _texto(_filho(pm, "name"))
        if not RE_ALVO_DESCR.search(descr) and not RE_ALVO_DESCR.search(nome):
            continue
        texto = descr or nome
        sm = RE_SENTIDO.search(texto)
        saida.append({
            "arquivo_kmz": p.name,
            "pasta": "/".join(x for x in pasta if x),
            "descricao": texto,
            "nome_kml": nome,
            "rodovia": codigo_rodovia(texto),
            "km": km_decimal(texto),
            "sentido": sm.group(1) if sm else "",
            "lat": pt[0],
            "lon": pt[1],
        })
    return saida


# --- Casamento --------------------------------------------------------------------------------

def _codigo_do_ponto(tk: Sequence[str]) -> int | None:
    for t in tk:
        m = re.match(r"^PC?0*(\d+)$", t)
        if m:
            return int(m.group(1))
    return None


def arquivos_elegiveis(lote: str) -> tuple[str, ...]:
    """KMZ (sem extensão) onde procurar as praças do lote 'LXX': lxx + KMZ_EXTRA_POR_LOTE."""
    return (lote.lower(),) + KMZ_EXTRA_POR_LOTE.get(lote, ())


def lote_curto(lote_volume: str) -> str:
    """'L01-AUTOBAN' -> 'L01'."""
    return lote_volume.split("-", 1)[0].strip().upper()


def casar_pontos(
    pracas_volume: Sequence[Mapping[str, Any]],
    pontos: Sequence[Mapping[str, Any]],
) -> tuple[dict[tuple[str, str], list[int]], list[dict[str, Any]]]:
    """Atribui cada ponto do KMZ a no máximo uma praça do volume.

    `pracas_volume`: dicts de `chave_praca_volume` (lote curto 'L01', praca, tokens, codigo).
    Devolve ({(lote, praca): [índices de pontos]}, anotações por ponto com 'praca', 'lote_praca',
    'regra', 'motivo', 'nome_extraido'). O ponto só concorre com praças de lotes cujos KMZ
    elegíveis incluem o arquivo dele.
    """
    atrib: dict[tuple[str, str], list[int]] = {}
    notas: list[dict[str, Any]] = []
    for i, pt in enumerate(pontos):
        arquivo = str(pt["arquivo_kmz"]).lower().removesuffix(".kmz")
        tk_ponto = tokens(trecho_nome(str(pt["descricao"])))
        cod_ponto = _codigo_do_ponto(tk_ponto)
        nota = {"praca": "", "lote_praca": "", "regra": "", "motivo": "", "nome_extraido": " ".join(tk_ponto)}
        melhores: list[Mapping[str, Any]] = []
        melhor_n = 0
        for pv in pracas_volume:
            if arquivo not in arquivos_elegiveis(pv["lote"]):
                continue
            tk = pv["tokens"]
            if not tk or not set(tk) <= set(tk_ponto):
                continue
            if "PONTO" in tk_ponto and "PORTICO" not in tk:
                continue  # "PÓRTICO PONTO A PONTO [X]" não é a praça X (só casa com praça de nome PÓRTICO)
            if pv["codigo"] is not None and cod_ponto is not None and pv["codigo"] != cod_ponto:
                continue
            n = len(tk) + (1 if pv["codigo"] is not None and cod_ponto == pv["codigo"] else 0)
            if n > melhor_n:
                melhores, melhor_n = [pv], n
            elif n == melhor_n:
                melhores.append(pv)
        if not melhores:
            nota["motivo"] = "sem_praca_no_volume"
        elif len(melhores) > 1:
            nota["motivo"] = "ambiguo"
        else:
            pv = melhores[0]
            nota.update(praca=pv["praca"], lote_praca=pv["lote"])
            nota["regra"] = (
                "codigo" if pv["codigo"] is not None and pv["codigo"] == cod_ponto
                else "alias" if (pv["lote"], pv["praca"]) in ALIAS_NOME else "nome"
            )
            atrib.setdefault((pv["lote"], pv["praca"]), []).append(i)
        notas.append(nota)
    return atrib, notas


def distancia_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * 6_371_000.0 * math.asin(math.sqrt(a))


def ponto_da_praca(pontos: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Um ponto por praça: centroide (média de lat/lon) dos pontos de cada sentido.

    `dispersao_m` = maior distância de um ponto ao centroide. Rodovia = a mais frequente
    (empate: a primeira em ordem alfabética); `rodovias` e `kms` listam todas/todos.
    """
    lat = sum(float(p["lat"]) for p in pontos) / len(pontos)
    lon = sum(float(p["lon"]) for p in pontos) / len(pontos)
    disp = max(distancia_m(lat, lon, float(p["lat"]), float(p["lon"])) for p in pontos)
    rods = Counter(str(p["rodovia"]) for p in pontos if p["rodovia"])
    rodovia = sorted(rods.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if rods else ""
    kms = sorted({str(p["km"]) for p in pontos if p["km"]}, key=float)
    return {
        "lat": lat,
        "lon": lon,
        "dispersao_m": disp,
        "rodovia": rodovia,
        "rodovias": ";".join(sorted(rods)),
        "kms": ";".join(kms),
        "n_pontos_kmz": len(pontos),
        "arquivos_kmz": ";".join(sorted({str(p["arquivo_kmz"]) for p in pontos})),
    }


def montar_casamento(
    pracas_volume: Iterable[Mapping[str, Any]],
    pontos: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Casamento completo. `pracas_volume`: {lote (LXX), praca (nome-base), nomes_volume (str)}.

    Devolve (linhas por praça do volume — `COLUNAS_CASAMENTO_ARTESP` —, linhas por ponto do KMZ —
    `COLUNAS_KMZ_PRACAS`).
    """
    pv_lista = []
    for p in pracas_volume:
        d = chave_praca_volume(str(p["lote"]), str(p["praca"]))
        d["nomes_volume"] = str(p.get("nomes_volume", ""))
        pv_lista.append(d)
    atrib, notas = casar_pontos(pv_lista, pontos)

    linhas_kmz: list[dict[str, str]] = []
    for pt, nota in zip(pontos, notas):
        linhas_kmz.append({
            "arquivo_kmz": str(pt["arquivo_kmz"]), "pasta": str(pt["pasta"]), "descricao": str(pt["descricao"]),
            "nome_kml": str(pt["nome_kml"]), "nome_extraido": nota["nome_extraido"],
            "rodovia": str(pt["rodovia"]), "km": str(pt["km"]), "sentido": str(pt["sentido"]),
            "lat": f"{float(pt['lat']):.6f}", "lon": f"{float(pt['lon']):.6f}",
            "lote_praca": nota["lote_praca"], "praca": nota["praca"], "regra": nota["regra"],
            "motivo": nota["motivo"] or ("casado" if nota["praca"] else ""),
        })

    linhas: list[dict[str, str]] = []
    for pv in pv_lista:
        idx = atrib.get((pv["lote"], pv["praca"]), [])
        base = {"lote": pv["lote"], "praca": pv["praca"], "nomes_volume": pv["nomes_volume"]}
        if not idx:
            linhas.append({**{c: "" for c in COLUNAS_CASAMENTO_ARTESP}, **base,
                           "status": "sem_kmz", "motivo": "sem_ponto_no_kmz_do_lote"})
            continue
        r = ponto_da_praca([pontos[i] for i in idx])
        linhas.append({
            **base, "status": "casada", "motivo": "", "arquivos_kmz": r["arquivos_kmz"],
            "n_pontos_kmz": str(r["n_pontos_kmz"]), "rodovia": r["rodovia"], "rodovias": r["rodovias"],
            "kms": r["kms"], "lat": f"{r['lat']:.6f}", "lon": f"{r['lon']:.6f}",
            "dispersao_m": f"{r['dispersao_m']:.1f}", "coord_origem": "kmz_artesp",
        })
    return linhas, linhas_kmz
