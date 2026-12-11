#!/usr/bin/env python3
"""Baixa as contagens brutas de TODOS os postos do PNCT (DNIT) para `raw/pnct-contagens/`.

API pública, sem autenticação, endpoints verificados em 2026-10-18:
`https://servicos.dnit.gov.br/dadospnct-api/api/v1`

  - listas de pontos (GeoJSON; `features[].properties` = {id, uf, br, km}):
    `/coletaContinua?historico=false|true` e `/coletaCobertura?historico=false|true`
    (atual e histórico não se sobrepõem);
  - detalhe: `/coletaContinua/{id}` e `/coletaCobertura/{id}` (JSON);
  - VMDa anual dos postos contínuos: `/coletaContinua/vmda?idPosto={id}`;
  - zip com as contagens brutas (cabeçalho `Accept: application/zip`):
    contínua `/coletaContinua/postocontagem/{id}/vh/csv`,
    cobertura `/coletaCobertura/ponto/{id}/vth/csv`.

⚠️ Os zips são gerados na hora (timestamp dos membros = momento do download), então
o sha256 do zip muda a cada download. O que identifica o dado é o sha256 de cada
MEMBRO (CSV) dentro do zip — é isso que vai no manifest. Hash de membro divergente
num `--refazer` vira AVISO, não erro: o DNIT pode republicar a série (o detalhe tem
o campo "republicado").

Layout (tudo sob `raw/pnct-contagens/`, gitignored):
  postos/{continua|cobertura}_{atual|historico}.geojson   listas cruas, toda execução
  detalhes/{continua|cobertura}/{id}.json                 detalhe (contínua leva a
                                                          lista VMDa na chave "vmda")
  zips/{continua|cobertura}/{id}.zip
  manifest.json                                           gravado atomicamente a CADA
                                                          posto — kill/crash retoma

Idempotente e retomável: pula o posto cujo zip existe, passa no `testzip()` e consta
em `manifest["postos"]`. Sequencial e educado: pausa entre requisições, timeout de
300 s, 3 tentativas com backoff (5, 15, 45 s) em erro de rede/5xx.

Uso:
    ~/.venvs/geo/bin/python bin/baixa_pnct_contagens.py [--tipo ...] [--situacao ...]
        [--limite N] [--refazer] [--pausa S] [--raw-dir DIR]
Exit 1 se algum posto falhou NESTA execução, senão 0.
"""
import argparse
import hashlib
import io
import json
import pathlib
import sys
import time
import zipfile
from datetime import datetime, timezone

import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw" / "pnct-contagens"

API = "https://servicos.dnit.gov.br/dadospnct-api/api/v1"
TIMEOUT = 300
BACKOFF = (5, 15, 45)  # segundos antes das tentativas 2, 3 e (esgotado) falha

#: tipo -> (caminho da lista/detalhe, caminho do zip com {id})
TIPOS = {
    "continua": ("coletaContinua", "coletaContinua/postocontagem/{id}/vh/csv"),
    "cobertura": ("coletaCobertura", "coletaCobertura/ponto/{id}/vth/csv"),
}
SITUACOES = ("atual", "historico")


class FalhaDownload(Exception):
    """Falha de um posto (rede esgotada, HTTP ruim, zip inválido)."""


def agora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def sha256_of(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ler_manifest(manifest_path: pathlib.Path) -> dict:
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            m = json.load(f)
    else:
        m = {}
    m["api"] = API
    for chave in ("listas", "postos", "falhas"):
        m.setdefault(chave, {})
    return m


def _gravar_manifest(manifest_path: pathlib.Path, manifest: dict) -> None:
    """Escrita atômica (tmp + replace): kill no meio nunca deixa JSON truncado."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(manifest_path)


def _get(session: requests.Session, url: str, **kw) -> requests.Response:
    """Única porta de rede do script — os testes trocam esta função."""
    return session.get(url, timeout=TIMEOUT, **kw)


def _get_com_retry(session, url: str, pausa: float, **kw):
    """GET com 3 tentativas e backoff (5, 15, 45 s) em erro de rede ou 5xx.

    4xx não é repetido (não vai mudar). Devolve a resposta 2xx ou levanta
    `FalhaDownload`.
    """
    ultimo = "sem tentativa"
    for i in range(len(BACKOFF)):
        try:
            r = _get(session, url, **kw)
            if r.status_code >= 500:
                ultimo = f"HTTP {r.status_code}"
            elif r.status_code >= 400:
                raise FalhaDownload(f"HTTP {r.status_code} em {url}")
            else:
                return r
        except FalhaDownload:
            raise
        except requests.RequestException as e:
            ultimo = f"{type(e).__name__}: {e}"
        if i < len(BACKOFF) - 1:
            time.sleep(BACKOFF[i])
    raise FalhaDownload(f"{ultimo} em {url} (após {len(BACKOFF)} tentativas)")


def _json_atomico(destino: pathlib.Path, obj) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(destino.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(destino)


def baixar_lista(session, tipo: str, situacao: str, raw: pathlib.Path,
                 manifest: dict, pausa: float) -> list:
    """Baixa a lista de pontos (GeoJSON cru, salvo toda execução) e devolve as
    propriedades de cada feição: [{id, uf, br, km}, ...]."""
    base = TIPOS[tipo][0]
    url = f"{API}/{base}?historico={'true' if situacao == 'historico' else 'false'}"
    r = _get_com_retry(session, url, pausa)
    time.sleep(pausa)
    try:
        geo = r.json()
        feicoes = geo["features"]
    except (ValueError, KeyError, TypeError) as e:
        raise FalhaDownload(f"lista {tipo}_{situacao} não é FeatureCollection: {e}")
    destino = raw / "postos" / f"{tipo}_{situacao}.geojson"
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(destino.name + ".tmp")
    tmp.write_bytes(r.content)
    tmp.replace(destino)
    manifest["listas"][f"{tipo}_{situacao}"] = {
        "url": url,
        "baixado_em": agora(),
        "n_pontos": len(feicoes),
        "sha256": sha256_of(destino),
    }
    return [f["properties"] for f in feicoes]


def _zip_ok(caminho: pathlib.Path) -> bool:
    try:
        with zipfile.ZipFile(caminho) as z:
            return z.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


def baixar_posto(session, tipo: str, situacao: str, props: dict, raw: pathlib.Path,
                 manifest: dict, pausa: float, refazer: bool):
    """Baixa zip + detalhe de um posto. Devolve (status, info): status 'cache' ou 'ok'.

    Levanta `FalhaDownload` em qualquer falha; o chamador registra em `falhas`.
    """
    pid = props["id"]
    chave = f"{tipo}/{pid}"
    zip_path = raw / "zips" / tipo / f"{pid}.zip"
    if (not refazer and zip_path.exists() and chave in manifest["postos"]
            and _zip_ok(zip_path)):
        return "cache", manifest["postos"][chave]

    base, caminho_zip = TIPOS[tipo]
    url_zip = f"{API}/{caminho_zip.format(id=pid)}"
    r = _get_com_retry(session, url_zip, pausa, headers={"Accept": "application/zip"})
    time.sleep(pausa)
    corpo = r.content
    try:
        with zipfile.ZipFile(io.BytesIO(corpo)) as z:
            if z.testzip() is not None:
                raise FalhaDownload("zip corrompido (testzip)")
            nomes = [n for n in z.namelist() if not n.endswith("/")]
            if not nomes:
                raise FalhaDownload("zip sem membros")
            membros = {n: sha256_bytes(z.read(n)) for n in nomes}
    except zipfile.BadZipFile as e:
        raise FalhaDownload(f"resposta não é zip válido: {e}")

    # Detalhe (e VMDa para contínua) — antes de gravar o zip, para que "zip no
    # manifest" signifique que o posto inteiro está completo.
    r = _get_com_retry(session, f"{API}/{base}/{pid}", pausa)
    time.sleep(pausa)
    try:
        detalhe = r.json()
    except ValueError as e:
        raise FalhaDownload(f"detalhe não é JSON: {e}")
    if tipo == "continua":
        r = _get_com_retry(session, f"{API}/{base}/vmda", pausa, params={"idPosto": pid})
        time.sleep(pausa)
        try:
            vmda = r.json()
        except ValueError as e:
            raise FalhaDownload(f"vmda não é JSON: {e}")
        if isinstance(detalhe, dict):
            detalhe["vmda"] = vmda
        else:
            detalhe = {"detalhe": detalhe, "vmda": vmda}

    antigos = manifest["postos"].get(chave, {}).get("membros", {})
    for nome, h in membros.items():
        if nome in antigos and antigos[nome] != h:
            print(f"  AVISO {chave}: membro {nome} mudou de hash "
                  f"(antigo {antigos[nome]} -> novo {h}); DNIT pode ter republicado",
                  file=sys.stderr)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    part = zip_path.with_name(zip_path.name + ".part")
    part.write_bytes(corpo)
    part.replace(zip_path)
    _json_atomico(raw / "detalhes" / tipo / f"{pid}.json", detalhe)

    info = {
        "tipo": tipo,
        "situacao": situacao,
        "uf": props.get("uf"),
        "br": props.get("br"),
        "km": props.get("km"),
        "url_zip": url_zip,
        "baixado_em": agora(),
        "bytes": len(corpo),
        "membros": membros,
    }
    return "ok", info


def rodar(args, session=None) -> int:
    raw = pathlib.Path(args.raw_dir)
    manifest_path = raw / "manifest.json"
    manifest = _ler_manifest(manifest_path)
    session = session or requests.Session()
    tipos = list(TIPOS) if args.tipo == "todos" else [args.tipo]
    situacoes = list(SITUACOES) if args.situacao == "todos" else [args.situacao]

    # 1. listas (cada uma baixada uma vez por execução)
    alvos = []  # (tipo, situacao, props)
    falhas_run = 0
    for tipo in tipos:
        for sit in situacoes:
            try:
                pontos = baixar_lista(session, tipo, sit, raw, manifest, args.pausa)
            except FalhaDownload as e:
                print(f"FALHA lista {tipo}_{sit}: {e}")
                falhas_run += 1
                continue
            _gravar_manifest(manifest_path, manifest)
            if args.limite is not None:
                pontos = pontos[: args.limite]
            alvos.extend((tipo, sit, p) for p in pontos)

    # 2. postos
    n = len(alvos)
    contagem = {"ok": 0, "cache": 0, "falha": 0}
    for k, (tipo, sit, props) in enumerate(alvos, 1):
        chave = f"{tipo}/{props['id']}"
        rotulo = f"[{k}/{n}] {chave} {props.get('uf')} BR-{props.get('br')} km {props.get('km')}"
        try:
            status, info = baixar_posto(session, tipo, sit, props, raw, manifest,
                                        args.pausa, args.refazer)
        except FalhaDownload as e:
            manifest["falhas"][chave] = {"erro": str(e), "quando": agora()}
            contagem["falha"] += 1
            print(f"{rotulo}: FALHA {e}")
        else:
            manifest["postos"][chave] = info
            manifest["falhas"].pop(chave, None)
            contagem[status] += 1
            if status == "ok":
                print(f"{rotulo}: OK {info['bytes'] / 1e6:.1f}MB {len(info['membros'])} arquivos")
            else:
                print(f"{rotulo}: cache")
        _gravar_manifest(manifest_path, manifest)

    falhas_run += contagem["falha"]
    print(f"Resumo: {contagem['ok']} baixados, {contagem['cache']} em cache, "
          f"{falhas_run} falhas (de {n} postos)")
    return 1 if falhas_run else 0


def main(argv=None, session=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tipo", choices=[*TIPOS, "todos"], default="todos")
    ap.add_argument("--situacao", choices=[*SITUACOES, "todos"], default="todos")
    ap.add_argument("--limite", type=int, default=None,
                    help="só os N primeiros pontos de cada lista (smoke test)")
    ap.add_argument("--refazer", action="store_true", help="rebaixa mesmo com cache válido")
    ap.add_argument("--pausa", type=float, default=1.0, help="segundos entre requisições")
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    return rodar(ap.parse_args(argv), session)


if __name__ == "__main__":
    sys.exit(main())
