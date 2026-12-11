#!/usr/bin/env python3
"""Apuração dos microdados e reconciliação da base antt-volume-pedagio (Passo 2 do plano).

Gera 8 saídas em bases/antt-volume-pedagio/resultados/ (com .prov.json vizinho):
  1. inventario_recursos.csv
  2. inventario_ano.csv
  3. inventario_praca_ano.csv
  4. inventario_categorias.csv
  5. reconciliacao_irmao_ano.csv
  6. reconciliacao_irmao_2024_praca.csv
  7. reconciliacao_conferencia_orientador.csv
  8. multiplicador_zero.csv

Roda exclusivamente com a biblioteca padrão (stdlib-only).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Iterable, Iterator, Sequence

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw" / "antt-volume-pedagio"
MANIFEST_PATH = ROOT / "bases" / "antt-volume-pedagio" / "manifest.json"
RESULTADOS_DIR = ROOT / "bases" / "antt-volume-pedagio" / "resultados"
SCRIPT_RELATIVO = "bin/antt_pedagio_apuracao.py"

# Cabeçalhos conhecidos nos arquivos de microdados (Decisão 4)
CABECALHOS_CONHECIDOS = {
    # Volume equivalente 2010-2023
    (
        "concessionaria", "mes_ano", "sentido", "praca", "tipo_de_cobranca",
        "categoria", "tipo_de_veiculo", "volume_total",
        "multiplicador_de_tarifa", "volume_veiculo_equivalente",
    ),
    # Volume equivalente 2024-2026
    (
        "concessionaria", "mes_ano", "sentido", "praca", "tipo_de_cobranca",
        "categoria_eixo", "tipo_de_veiculo", "volume_total",
        "multiplicador_de_tarifa", "volume_veiculo_equivalente",
    ),
    # Volume irmão 2010-2023
    (
        "concessionaria", "mes_ano", "sentido", "praca", "tipo_cobranca",
        "categoria", "tipo_de_veiculo", "volume_total",
    ),
    # Volume irmão 2024-2026
    (
        "concessionaria", "mes_ano", "sentido", "praca", "tipo_cobranca",
        "categoria_eixo", "tipo_de_veiculo", "volume_total",
    ),
}

PADRAO_SENTIDO = {"Crescente", "Decrescente"}
PADRAO_TIPO = {"Comercial", "Moto", "Passeio", "Veículo Pequeno"}


# ---------------------------------------------------------------------------
# Tipos auxiliares e funções de parsing puro (Decisão 4)
# ---------------------------------------------------------------------------

class ResultadoData(tuple):
    """Representa o resultado do parsing de mes_ano, compatível com tupla (ano, mes)."""
    ano: int
    mes: int
    dia: int | None
    dia_ne_01: bool
    ambigua: bool

    def __new__(
        cls,
        ano: int,
        mes: int,
        dia: int | None = None,
        dia_ne_01: bool = False,
        ambigua: bool = False,
    ) -> ResultadoData:
        obj = super().__new__(cls, (ano, mes))
        obj.ano = ano
        obj.mes = mes
        obj.dia = dia
        obj.dia_ne_01 = dia_ne_01
        obj.ambigua = ambigua
        return obj


def parse_mes(texto: str) -> ResultadoData:
    """Extrai (ano, mes) de mes_ano nos formatos dd/mm/aaaa ou mm/aaaa.

    Detecta datas com dia != 01 e datas ambíguas (dia <= 12 e dia != 01).
    """
    s = texto.strip()
    partes = s.split("/")
    if len(partes) == 3:
        dia = int(partes[0])
        mes = int(partes[1])
        ano = int(partes[2])
        dia_ne_01 = (dia != 1)
        ambigua = (dia_ne_01 and dia <= 12)
        return ResultadoData(ano=ano, mes=mes, dia=dia, dia_ne_01=dia_ne_01, ambigua=ambigua)
    elif len(partes) == 2:
        mes = int(partes[0])
        ano = int(partes[1])
        return ResultadoData(ano=ano, mes=mes, dia=None, dia_ne_01=False, ambigua=False)
    else:
        raise ValueError(f"Formato de mes_ano não reconhecido: {texto!r}")


def parse_decimal(texto: str | int | float | Decimal) -> Decimal:
    """Converte representação numérica em Decimal tratando vírgula decimal e ponto de milhar."""
    if isinstance(texto, Decimal):
        return texto
    if isinstance(texto, int):
        return Decimal(texto)
    if isinstance(texto, float):
        return Decimal(str(texto))
    s = str(texto).strip().replace(" ", "").replace("\xa0", "")
    if not s:
        return Decimal("0")
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    elif "." in s:
        partes = s.split(".")
        # Se todas as partes após a primeira têm exatamente 3 dígitos, são separadores de milhar
        if all(len(p) == 3 for p in partes[1:]):
            s = "".join(partes)
        else:
            # Caso contrário, mantém o ponto como decimal
            pass
    return Decimal(s)


def formatar_decimal(valor: Decimal | float | int | str, casas: int = 2) -> str:
    """Arredonda Decimal com ROUND_HALF_UP e devolve string com número fixo de casas decimais."""
    if isinstance(valor, Decimal):
        d = valor
    elif isinstance(valor, float):
        d = Decimal(str(valor))
    else:
        d = Decimal(str(valor))
    padrao = "0." + "0" * casas if casas > 0 else "0"
    return str(d.quantize(Decimal(padrao), rounding=ROUND_HALF_UP))


def calcular_sha256(caminho: pathlib.Path) -> str:
    """Calcula hash SHA-256 de um arquivo em disco."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def obter_git_commit(diretorio: pathlib.Path = ROOT) -> str:
    """Obtém o hash do commit HEAD atual ou string vazia se indisponível."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=diretorio,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return ""


def prov_vizinho(caminho_csv: pathlib.Path) -> pathlib.Path:
    """Devolve o caminho do .prov.json vizinho a um CSV."""
    return caminho_csv.with_suffix(".prov.json")


def _timestamp_reaproveitado(prov_path: pathlib.Path, sha: str) -> str:
    """Preserva gerado_em se o arquivo correspondente não tiver mudado de hash."""
    if prov_path.exists():
        try:
            prev = json.loads(prov_path.read_text(encoding="utf-8"))
            if (
                prev.get("sha256") == sha or prev.get("csv_sha256") == sha
            ) and prev.get("gerado_em"):
                return str(prev["gerado_em"])
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def gravar_atomico(caminho_final: pathlib.Path, conteudo: str) -> None:
    """Grava conteúdo em arquivo de forma atômica no mesmo diretório (tmp + os.replace)."""
    caminho_final.parent.mkdir(parents=True, exist_ok=True)
    caminho_tmp = caminho_final.with_name(f"{caminho_final.name}.tmp")
    caminho_tmp.write_text(conteudo, encoding="utf-8")
    os.replace(caminho_tmp, caminho_final)


def salvar_csv_e_prov(
    caminho_csv: pathlib.Path,
    colunas: Sequence[str],
    linhas: Sequence[dict[str, Any]],
    entradas: dict[str, dict[str, Any]],
    constantes: dict[str, Any],
    commit: str,
    script: str = SCRIPT_RELATIVO,
) -> None:
    """Grava CSV e .prov.json vizinho de forma atômica."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(colunas), lineterminator="\n")
    writer.writeheader()
    for r in linhas:
        writer.writerow({k: r.get(k, "") for k in colunas})
    conteudo_csv = buf.getvalue()

    sha_csv = hashlib.sha256(conteudo_csv.encode("utf-8")).hexdigest()
    caminho_prov = prov_vizinho(caminho_csv)
    gerado_em = _timestamp_reaproveitado(caminho_prov, sha_csv)

    prov_dict = {
        "script": script,
        "gerado_em": gerado_em,
        "commit": commit,
        "entradas": entradas,
        "constantes": constantes,
        "versoes": {"python": sys.version.split()[0]},
        "csv_sha256": sha_csv,
        "sha256": sha_csv,
        "linhas": len(linhas),
    }

    gravar_atomico(caminho_csv, conteudo_csv)
    gravar_atomico(caminho_prov, json.dumps(prov_dict, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Leitor de volume (Decisão 4)
# ---------------------------------------------------------------------------

def ler_volume(
    caminho_ou_arquivo: pathlib.Path | str | Iterable[str],
    conjunto: str,
    ano: int,
) -> Iterator[dict[str, Any]]:
    """Lê microdados de volume com validação de cabeçalho, parsing numérico e mapeamentos.

    Verifica:
    - Cabeçalho deve pertencer a CABECALHOS_CONHECIDOS (senão ValueError);
    - Mapeia tipo_cobranca / tipo_de_cobranca -> cobranca;
    - Mapeia categoria / categoria_eixo -> categoria;
    - Extrai ano e mes via parse_mes;
    - Detecta divergência de ano, dia != 01, data ambígua e caixa não padrão;
    - Converte números via Decimal (sem float).
    """
    if isinstance(caminho_ou_arquivo, (pathlib.Path, str)):
        f = open(caminho_ou_arquivo, "r", encoding="latin-1")
        deve_fechar = True
    else:
        f = caminho_ou_arquivo
        deve_fechar = False

    try:
        reader = csv.reader(f, delimiter=";")
        try:
            cabecalho_bruto = next(reader)
        except StopIteration:
            return

        cabecalho = tuple(c.strip() for c in cabecalho_bruto)
        if cabecalho not in CABECALHOS_CONHECIDOS:
            raise ValueError(
                f"Cabeçalho desconhecido em {caminho_ou_arquivo}: {cabecalho}"
            )

        tem_mult = "multiplicador_de_tarifa" in cabecalho
        tem_veq = "volume_veiculo_equivalente" in cabecalho
        usa_cobranca_de = "tipo_de_cobranca" in cabecalho
        usa_cat_eixo = "categoria_eixo" in cabecalho

        # Mapeamento de índices para acesso rápido
        idx_conc = cabecalho.index("concessionaria")
        idx_mes = cabecalho.index("mes_ano")
        idx_sent = cabecalho.index("sentido")
        idx_praca = cabecalho.index("praca")
        idx_cobr = cabecalho.index("tipo_de_cobranca" if usa_cobranca_de else "tipo_cobranca")
        idx_cat = cabecalho.index("categoria_eixo" if usa_cat_eixo else "categoria")
        idx_tipo = cabecalho.index("tipo_de_veiculo")
        idx_vol = cabecalho.index("volume_total")
        idx_mult = cabecalho.index("multiplicador_de_tarifa") if tem_mult else None
        idx_veq = cabecalho.index("volume_veiculo_equivalente") if tem_veq else None

        for row in reader:
            if not row or not any(row):
                continue

            conc = row[idx_conc].strip()
            praca = row[idx_praca].strip()
            sentido_raw = row[idx_sent]
            sentido = sentido_raw.strip()
            cobranca = row[idx_cobr].strip()
            categoria = row[idx_cat].strip()
            tipo_raw = row[idx_tipo]
            tipo_de_veiculo = tipo_raw.strip()
            mes_ano_raw = row[idx_mes]

            info_mes = parse_mes(mes_ano_raw)
            ano_divergente = (info_mes.ano != ano)

            caixa_nao_padrao = (
                sentido not in PADRAO_SENTIDO or tipo_de_veiculo not in PADRAO_TIPO
            )

            vol_total = parse_decimal(row[idx_vol])
            mult = parse_decimal(row[idx_mult]) if idx_mult is not None else None
            vol_veq = parse_decimal(row[idx_veq]) if idx_veq is not None else None

            yield {
                "concessionaria": conc,
                "praca": praca,
                "ano_arquivo": ano,
                "ano_linha": info_mes.ano,
                "mes": info_mes.mes,
                "dia": info_mes.dia,
                "dia_ne_01": info_mes.dia_ne_01,
                "data_ambigua": info_mes.ambigua,
                "ano_divergente": ano_divergente,
                "sentido": sentido,
                "sentido_norm": sentido.casefold(),
                "cobranca": cobranca,
                "categoria": categoria,
                "tipo_de_veiculo": tipo_de_veiculo,
                "tipo_norm": tipo_de_veiculo.casefold(),
                "caixa_nao_padrao": caixa_nao_padrao,
                "volume_total": vol_total,
                "multiplicador": mult,
                "volume_veq": vol_veq,
                "linha_exata": tuple(row),
                "mes_ano_raw": mes_ano_raw,
            }
    finally:
        if deve_fechar:
            f.close()


# ---------------------------------------------------------------------------
# Cálculo do VMDa de 2024 (Decisão 5)
# ---------------------------------------------------------------------------

DIAS_MES_2024 = {
    1: 31,
    2: 29,  # 2024 é ano bissexto
    3: 31,
    4: 30,
    5: 31,
    6: 30,
    7: 31,
    8: 31,
    9: 30,
    10: 31,
    11: 30,
    12: 31,
}
TOTAL_DIAS_2024 = 366


def calcular_meses_atipicos(
    meses_vol: dict[int, Decimal],
    dias_mes: dict[int, int] = DIAS_MES_2024,
) -> list[int]:
    """Identifica meses atípicos (taxa diária < 50% ou > 150% da mediana).

    Conforme Decisão 5: meses cujo volume/dia fica abaixo de 50% ou acima
    de 150% da mediana dos meses daquela praça e sentido.
    """
    if len(meses_vol) < 2:
        return []
    taxas: dict[int, Decimal] = {}
    for m, vol in meses_vol.items():
        dias = dias_mes.get(m, 30)
        taxas[m] = vol / Decimal(str(dias))

    taxas_ordenadas = sorted(taxas.values())
    n = len(taxas_ordenadas)
    if n % 2 == 1:
        med = taxas_ordenadas[n // 2]
    else:
        med = (taxas_ordenadas[n // 2 - 1] + taxas_ordenadas[n // 2]) / Decimal("2")

    lim_inf = med * Decimal("0.5")
    lim_sup = med * Decimal("1.5")
    return sorted([m for m, t in taxas.items() if t < lim_inf or t > lim_sup])


def apurar_vmda_2024(
    registros_eq: Iterable[dict[str, Any]],
    registros_ir: Iterable[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Calcula vmda_2024_praca_sentido e vmda_2024_praca (Decisão 5).

    Regras da Decisão 5:
    - Baseia-se exclusivamente em volume_total do conjunto equivalente;
    - volume_veiculo_equivalente (Veq) NUNCA entra no VMDa;
    - Divisores: vmda_366 = volume/366 e vmda_dias = volume/dias_calendario_meses_presentes;
    - ano_completo=1 exige 12 meses em todos os sentidos da praça;
    - meses_atipicos: meses com taxa diária < 50% ou > 150% da mediana;
    - Moto incluída em volume_total; volume_sem_moto em coluna própria;
    - Multiplicador zero mantido no volume; volume_mult_zero em coluna própria;
    - Praças de sentido único: classe_preliminar='sentido_unico', NUNCA dobradas.

    Retorna tupla (linhas_praca_sentido, linhas_praca).
    """
    vol_irmao: dict[tuple[str, str, str], Decimal] = defaultdict(Decimal)
    if registros_ir is not None:
        for r in registros_ir:
            c = str(r.get("concessionaria", "")).strip()
            p = str(r.get("praca", "")).strip()
            s = str(r.get("sentido", "")).strip()
            v = parse_decimal(r.get("volume_total", 0))
            vol_irmao[(c, p, s)] += v

    sentido_agreg: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "vol_tot": Decimal("0"),
            "vol_sem_moto": Decimal("0"),
            "vol_zero": Decimal("0"),
            "meses_vol": defaultdict(Decimal),
        }
    )
    pracas_sentidos: dict[tuple[str, str], set[str]] = defaultdict(set)
    pracas_meses: dict[tuple[str, str], dict[str, set[int]]] = defaultdict(
        lambda: defaultdict(set)
    )

    for r in registros_eq:
        conc = str(r.get("concessionaria", "")).strip()
        praca = str(r.get("praca", "")).strip()
        sentido = str(r.get("sentido", "")).strip()

        m_val = r.get("mes")
        if m_val is None:
            mes_ano_raw = r.get("mes_ano_raw") or r.get("mes_ano") or ""
            m_val = parse_mes(mes_ano_raw).mes
        mes = int(m_val)

        v = parse_decimal(r.get("volume_total", 0))
        mult_val = r.get("multiplicador")
        mult = parse_decimal(mult_val) if mult_val is not None else None
        tipo_str = str(r.get("tipo_norm") or r.get("tipo_de_veiculo", "")).strip().casefold()

        k = (conc, praca, sentido)
        ag = sentido_agreg[k]
        ag["vol_tot"] += v
        ag["meses_vol"][mes] += v
        if tipo_str != "moto":
            ag["vol_sem_moto"] += v
        if mult == Decimal("0"):
            ag["vol_zero"] += v

        ident_praca = (conc, praca)
        pracas_sentidos[ident_praca].add(sentido)
        pracas_meses[ident_praca][sentido].add(mes)

    # ano_completo exige 12 meses em todos os sentidos da praça (Decisão 5)
    ano_completo_praca: dict[tuple[str, str], int] = {}
    for ident_praca, s_set in pracas_sentidos.items():
        ano_completo_praca[ident_praca] = (
            1 if all(len(pracas_meses[ident_praca][s]) == 12 for s in s_set) else 0
        )

    # 1. vmda_2024_praca_sentido
    linhas_praca_sentido: list[dict[str, Any]] = []
    sentidos_atipicos: dict[tuple[str, str, str], set[int]] = {}

    for (conc, praca, sentido), ag in sorted(sentido_agreg.items()):
        ident_praca = (conc, praca)
        meses_presentes = pracas_meses[ident_praca][sentido]
        n_meses = len(meses_presentes)
        mascara = "".join("1" if m in meses_presentes else "0" for m in range(1, 13))
        dias_cal = sum(DIAS_MES_2024[m] for m in meses_presentes)
        ano_comp = ano_completo_praca[ident_praca]

        v_tot = ag["vol_tot"]
        v_ir = vol_irmao.get((conc, praca, sentido), Decimal("0"))
        v_sem_moto = ag["vol_sem_moto"]
        v_zero = ag["vol_zero"]

        vmda_366 = v_tot / Decimal("366")
        vmda_dias = v_tot / Decimal(str(dias_cal)) if dias_cal > 0 else Decimal("0")
        vmda_sem_moto_366 = v_sem_moto / Decimal("366")
        vmda_sem_moto_dias = v_sem_moto / Decimal(str(dias_cal)) if dias_cal > 0 else Decimal("0")

        atipicos = calcular_meses_atipicos(ag["meses_vol"])
        sentidos_atipicos[(conc, praca, sentido)] = set(atipicos)
        atipicos_str = ";".join(str(m) for m in atipicos)

        linhas_praca_sentido.append({
            "concessionaria": conc,
            "praca": praca,
            "sentido": sentido,
            "ano_completo": ano_comp,
            "meses_presentes": mascara,
            "n_meses": n_meses,
            "dias_calendario": dias_cal,
            "volume_total": formatar_decimal(v_tot, 2),
            "volume_irmao": formatar_decimal(v_ir, 2),
            "volume_sem_moto": formatar_decimal(v_sem_moto, 2),
            "volume_mult_zero": formatar_decimal(v_zero, 2),
            "vmda_366": formatar_decimal(vmda_366, 2),
            "vmda_dias": formatar_decimal(vmda_dias, 2),
            "vmda_sem_moto_366": formatar_decimal(vmda_sem_moto_366, 2),
            "vmda_sem_moto_dias": formatar_decimal(vmda_sem_moto_dias, 2),
            "meses_atipicos": atipicos_str,
            "n_meses_atipicos": len(atipicos),
        })

    # 2. vmda_2024_praca
    linhas_praca: list[dict[str, Any]] = []

    for (conc, praca), s_set in sorted(pracas_sentidos.items()):
        ident_praca = (conc, praca)
        n_s = len(s_set)
        classe_preliminar = "bidirecional_na_praca" if n_s == 2 else "sentido_unico"
        sentidos_str = ";".join(sorted(s_set))
        ano_comp = ano_completo_praca[ident_praca]

        meses_uniao = set.union(*(pracas_meses[ident_praca][s] for s in s_set))
        mascara = "".join("1" if m in meses_uniao else "0" for m in range(1, 13))
        n_meses = len(meses_uniao)
        dias_cal = sum(DIAS_MES_2024[m] for m in meses_uniao)

        # Para sentido único, soma sobre s_set contém exatamente 1 sentido (sem dobrar)
        v_tot = sum(sentido_agreg[(conc, praca, s)]["vol_tot"] for s in s_set)
        v_ir = sum(vol_irmao.get((conc, praca, s), Decimal("0")) for s in s_set)
        v_sem_moto = sum(sentido_agreg[(conc, praca, s)]["vol_sem_moto"] for s in s_set)
        v_zero = sum(sentido_agreg[(conc, praca, s)]["vol_zero"] for s in s_set)

        v_cresc = sentido_agreg[(conc, praca, "Crescente")]["vol_tot"] if "Crescente" in s_set else None
        v_decre = sentido_agreg[(conc, praca, "Decrescente")]["vol_tot"] if "Decrescente" in s_set else None

        if classe_preliminar == "bidirecional_na_praca" and v_decre is not None and v_decre > Decimal("0"):
            razao_sentidos = formatar_decimal((v_cresc or Decimal("0")) / v_decre, 4)
        else:
            razao_sentidos = ""

        vmda_366 = v_tot / Decimal("366")
        vmda_dias = v_tot / Decimal(str(dias_cal)) if dias_cal > 0 else Decimal("0")
        vmda_sem_moto_366 = v_sem_moto / Decimal("366")
        vmda_sem_moto_dias = v_sem_moto / Decimal(str(dias_cal)) if dias_cal > 0 else Decimal("0")

        atipicos_praca = set.union(*(sentidos_atipicos[(conc, praca, s)] for s in s_set))
        atipicos_str = ";".join(str(m) for m in sorted(atipicos_praca))

        linhas_praca.append({
            "concessionaria": conc,
            "praca": praca,
            "classe_preliminar": classe_preliminar,
            "sentidos": sentidos_str,
            "ano_completo": ano_comp,
            "meses_presentes": mascara,
            "n_meses": n_meses,
            "dias_calendario": dias_cal,
            "volume_total": formatar_decimal(v_tot, 2),
            "volume_irmao": formatar_decimal(v_ir, 2),
            "volume_sem_moto": formatar_decimal(v_sem_moto, 2),
            "volume_mult_zero": formatar_decimal(v_zero, 2),
            "volume_crescente": formatar_decimal(v_cresc, 2) if v_cresc is not None else "",
            "volume_decrescente": formatar_decimal(v_decre, 2) if v_decre is not None else "",
            "razao_sentidos": razao_sentidos,
            "vmda_366": formatar_decimal(vmda_366, 2),
            "vmda_dias": formatar_decimal(vmda_dias, 2),
            "vmda_sem_moto_366": formatar_decimal(vmda_sem_moto_366, 2),
            "vmda_sem_moto_dias": formatar_decimal(vmda_sem_moto_dias, 2),
            "meses_atipicos": atipicos_str,
            "n_meses_atipicos": len(atipicos_praca),
        })

    return linhas_praca_sentido, linhas_praca


# ---------------------------------------------------------------------------
# Apuração dos entregáveis (Decisões 4, 5, 9 e 11)
# ---------------------------------------------------------------------------

def apurar_inventario_recursos(
    raw_dir: pathlib.Path = RAW_DIR,
    manifest_path: pathlib.Path = MANIFEST_PATH,
) -> list[dict[str, Any]]:
    """Gera linhas para inventario_recursos.csv a partir do catálogo e manifest."""
    catalogo_cache = raw_dir / "catalogo_ckan.json"
    if catalogo_cache.exists():
        catalogos = json.loads(catalogo_cache.read_text(encoding="utf-8"))
    else:
        # Fallback para manifest
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        linhas_manifest: list[dict[str, Any]] = []
        for a in manifest.get("arquivos", []):
            linhas_manifest.append({
                "conjunto": a.get("conjunto", ""),
                "recurso_id": a.get("recurso_id", ""),
                "nome_recurso": a.get("tabela_origem", ""),
                "formato": a.get("formato", ""),
                "tamanho_bytes": a.get("tamanho_bytes") or "",
                "url": a.get("url", ""),
                "last_modified": a.get("last_modified") or "",
                "baixado": 1,
                "motivo_nao_baixado": "",
            })
        return linhas_manifest

    from bin.baixa_antt_pedagio import classificar_recurso, selecionar_recursos

    selecionados = selecionar_recursos(catalogos)
    selecionados_ids = {r["id"] for _, r in selecionados}

    linhas_recursos: list[dict[str, Any]] = []
    for ds_slug, pkg in catalogos.items():
        resources = pkg.get("resources", []) if isinstance(pkg, dict) else pkg
        for r in resources:
            r_id = r.get("id", "")
            nome = r.get("name", "")
            fmt = (r.get("format") or "").strip().upper()
            size = r.get("size")
            url = r.get("url", "")
            last_mod = r.get("last_modified") or ""

            if r_id in selecionados_ids:
                baixado = 1
                motivo = ""
            else:
                baixado = 0
                aceito, mot = classificar_recurso(ds_slug, r)
                if aceito and ds_slug == "praca-de-pedagio" and fmt == "PDF":
                    motivo = "versao_anterior_substituida"
                else:
                    motivo = mot

            linhas_recursos.append({
                "conjunto": ds_slug,
                "recurso_id": r_id,
                "nome_recurso": nome,
                "formato": fmt,
                "tamanho_bytes": size if size is not None else "",
                "url": url,
                "last_modified": last_mod,
                "baixado": baixado,
                "motivo_nao_baixado": motivo,
            })

    # Ordenação canônica determinística
    linhas_recursos.sort(
        key=lambda x: (x["conjunto"], -int(x["baixado"]), x["nome_recurso"], x["recurso_id"])
    )
    return linhas_recursos


def apurar_todos_os_volumes(raw_dir: pathlib.Path = RAW_DIR) -> dict[str, list[dict[str, Any]]]:
    """Processa por streaming os 34 arquivos de microdados e monta as tabelas restantes."""
    conjuntos = [
        ("volume-trafego-equivalente-praca-pedagio", True),
        ("volume-trafego-praca-pedagio", False),
    ]

    linhas_inventario_ano: list[dict[str, Any]] = []
    linhas_inventario_praca_ano: list[dict[str, Any]] = []
    linhas_inventario_categorias: list[dict[str, Any]] = []
    linhas_multiplicador_zero: list[dict[str, Any]] = []

    # Estruturas para reconciliação ano a ano
    # ano -> {conjunto: {chave_comum: volume_total}}
    reconciliacao_chaves: dict[int, dict[str, dict[tuple, Decimal]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(Decimal))
    )
    # ano -> {conjunto: {praca: volume_total}}
    reconciliacao_pracas: dict[int, dict[str, dict[tuple, Decimal]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(Decimal))
    )
    # ano -> {conjunto: volume_total}
    reconciliacao_totais: dict[int, dict[str, Decimal]] = defaultdict(
        lambda: defaultdict(Decimal)
    )

    # Detalhes específicos de 2024 para reconciliação com Orientador
    vol_eq_2024_total = Decimal("0")
    vol_ir_2024_total = Decimal("0")
    vol_eq_2024_veq = Decimal("0")
    razoes_veq_vol_2024: list[float] = []
    fernao_dias_141_encontrado = 0

    for conjunto_slug, eh_equivalente in conjuntos:
        prefixo = "volume-trafego-equivalente-praca-pedagio" if eh_equivalente else "volume-trafego-praca-pedagio"

        for ano in range(2010, 2027):
            if ano <= 2023:
                nome_arquivo = f"{prefixo}-{ano}.csv"
            else:
                nome_arquivo = f"{prefixo}-{ano}_mensal_consolidado.csv"

            caminho_csv = raw_dir / nome_arquivo
            if not caminho_csv.exists():
                continue

            # Agregadores por arquivo
            total_linhas = 0
            pracas_ano: set[tuple[str, str]] = set()
            concessionarias_ano: set[str] = set()
            meses_ano: set[int] = set()
            soma_volume = Decimal("0")
            soma_veq = Decimal("0") if eh_equivalente else None

            linhas_dia_ne_01 = 0
            linhas_data_ambigua = 0
            linhas_caixa_nao_padrao = 0
            linhas_negativas = 0
            linhas_nulas = 0

            # Detecção de duplicatas exatas vs chave aberta
            linhas_exatas_vistas: set[tuple] = set()
            linhas_exatas_repetidas = 0
            chaves_contagem: Counter = Counter()
            chaves_volume: dict[tuple, Decimal] = defaultdict(Decimal)

            # Mapeamento praca -> concessionarias para medir pracas_multi_concessionaria
            praca_para_concs: dict[str, set[str]] = defaultdict(set)

            # Agregadores para inventario_praca_ano
            # (conc, praca) -> {meses: set(), datas: set(), sentidos: set(), vol: Decimal, veq: Decimal}
            praca_agregados: dict[tuple[str, str], dict[str, Any]] = defaultdict(
                lambda: {
                    "meses": set(),
                    "datas": set(),
                    "sentidos": set(),
                    "vol": Decimal("0"),
                    "veq": Decimal("0") if eh_equivalente else None,
                }
            )

            # Agregadores para inventario_categorias
            # (tipo, cat) -> {linhas: int, vol: Decimal, veq: Decimal}
            categoria_agregados: dict[tuple[str, str], dict[str, Any]] = defaultdict(
                lambda: {
                    "linhas": 0,
                    "vol": Decimal("0"),
                    "veq": Decimal("0") if eh_equivalente else None,
                }
            )

            # Agregadores para multiplicador_zero (apenas no conjunto equivalente)
            # chave: (concessionaria, tipo, cobranca) -> {vol_tot, vol_zero, lin_tot, lin_zero, lin_veq_dif}
            mult_zero_agregados: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
                lambda: {
                    "vol_tot": Decimal("0"),
                    "vol_zero": Decimal("0"),
                    "lin_tot": 0,
                    "lin_zero": 0,
                    "lin_veq_dif": 0,
                }
            )

            num_colunas = 10 if eh_equivalente else 8

            for lin in ler_volume(caminho_csv, conjunto_slug, ano):
                total_linhas += 1
                conc = lin["concessionaria"]
                praca = lin["praca"]
                ident_praca = (conc, praca)
                pracas_ano.add(ident_praca)
                concessionarias_ano.add(conc)
                praca_para_concs[praca].add(conc)

                m = lin["mes"]
                meses_ano.add(m)
                v = lin["volume_total"]
                soma_volume += v

                if v < Decimal("0"):
                    linhas_negativas += 1
                if not conc or not praca or not lin["sentido"]:
                    linhas_nulas += 1

                if lin["dia_ne_01"]:
                    linhas_dia_ne_01 += 1
                if lin["data_ambigua"]:
                    linhas_data_ambigua += 1
                if lin["caixa_nao_padrao"]:
                    linhas_caixa_nao_padrao += 1

                # Linhas exatas repetidas
                tup_exata = lin["linha_exata"]
                if tup_exata in linhas_exatas_vistas:
                    linhas_exatas_repetidas += 1
                else:
                    linhas_exatas_vistas.add(tup_exata)

                # Chave conceitual da observação sem multiplicador
                # (conc, mes, sentido_norm, praca, cobranca_norm, categoria, tipo_norm)
                chave_conceitual = (
                    conc,
                    m,
                    lin["sentido_norm"],
                    praca,
                    lin["cobranca"].casefold(),
                    lin["categoria"],
                    lin["tipo_norm"],
                )
                chaves_contagem[chave_conceitual] += 1
                chaves_volume[chave_conceitual] += v

                # Chave para reconciliação ano a ano: (conc, praca, mes, sentido_norm)
                chave_reconc = (conc, praca, m, lin["sentido_norm"])
                reconciliacao_chaves[ano][conjunto_slug][chave_reconc] += v
                reconciliacao_pracas[ano][conjunto_slug][ident_praca] += v

                # Atualiza praca_agregados
                pa = praca_agregados[ident_praca]
                pa["meses"].add(m)
                pa["datas"].add(lin["mes_ano_raw"])
                pa["sentidos"].add(lin["sentido"])
                pa["vol"] += v

                # Atualiza categoria_agregados
                cat_key = (lin["tipo_de_veiculo"], lin["categoria"])
                ca = categoria_agregados[cat_key]
                ca["linhas"] += 1
                ca["vol"] += v

                if eh_equivalente:
                    veq = lin["volume_veq"] or Decimal("0")
                    soma_veq += veq
                    pa["veq"] += veq
                    ca["veq"] += veq

                    mult = lin["multiplicador"] if lin["multiplicador"] is not None else Decimal("1")
                    # Verifica |v * m - veq| > 1
                    dif_veq = abs(v * mult - veq) > Decimal("1")

                    # Agrega para TODAS as concessionárias
                    mz_todas = mult_zero_agregados[("TODAS", lin["tipo_de_veiculo"], lin["cobranca"])]
                    mz_todas["vol_tot"] += v
                    mz_todas["lin_tot"] += 1
                    if dif_veq:
                        mz_todas["lin_veq_dif"] += 1
                    if mult == Decimal("0"):
                        mz_todas["vol_zero"] += v
                        mz_todas["lin_zero"] += 1

                    # Se 2024, agrega também por concessionária individual
                    if ano == 2024:
                        mz_conc = mult_zero_agregados[(conc, lin["tipo_de_veiculo"], lin["cobranca"])]
                        mz_conc["vol_tot"] += v
                        mz_conc["lin_tot"] += 1
                        if dif_veq:
                            mz_conc["lin_veq_dif"] += 1
                        if mult == Decimal("0"):
                            mz_conc["vol_zero"] += v
                            mz_conc["lin_zero"] += 1

                        # Conferência da linha de Fernão Dias:
                        # categoria 3, 141 veículos, multiplicador zero, 1 Norte (Mairiporã), 01/2024
                        if (
                            "FERNÃO DIAS" in conc.upper()
                            and "1 Norte (Mairiporã)" in praca
                            and lin["mes_ano_raw"] == "01/2024"
                            and mult == Decimal("0")
                            and lin["categoria"] == "3"
                            and v == Decimal("141")
                            and lin["sentido"] == "Decrescente"
                            and lin["cobranca"] == "Manual"
                        ):
                            fernao_dias_141_encontrado = 1

            reconciliacao_totais[ano][conjunto_slug] = soma_volume

            if ano == 2024:
                if eh_equivalente:
                    vol_eq_2024_total = soma_volume
                    vol_eq_2024_veq = soma_veq or Decimal("0")
                    for id_p, pa in praca_agregados.items():
                        if pa["vol"] > Decimal("0"):
                            razoes_veq_vol_2024.append(float(pa["veq"] / pa["vol"]))
                else:
                    vol_ir_2024_total = soma_volume

            # Cálculos de chaves repetidas e volume em chaves repetidas
            chaves_repetidas = sum(1 for c, n in chaves_contagem.items() if n > 1)
            vol_em_chaves_repetidas = sum(
                chaves_volume[c] for c, n in chaves_contagem.items() if n > 1
            )
            pracas_multi_concessionaria = sum(
                1 for p, concs in praca_para_concs.items() if len(concs) > 1
            )
            parcial = 1 if len(meses_ano) < 12 else 0

            linhas_inventario_ano.append({
                "conjunto": conjunto_slug,
                "ano": ano,
                "arquivo": nome_arquivo,
                "colunas": num_colunas,
                "linhas": total_linhas,
                "pracas": len(pracas_ano),
                "concessionarias": len(concessionarias_ano),
                "meses": len(meses_ano),
                "volume": formatar_decimal(soma_volume, 2),
                "soma": formatar_decimal(soma_volume, 2),
                "volume_veq": formatar_decimal(soma_veq, 2) if soma_veq is not None else "",
                "comparavel_entre_anos": 0,
                "parcial": parcial,
                "linhas_dia_ne_01": linhas_dia_ne_01,
                "linhas_data_ambigua": linhas_data_ambigua,
                "linhas_caixa_nao_padrao": linhas_caixa_nao_padrao,
                "pracas_multi_concessionaria": pracas_multi_concessionaria,
                "chaves_repetidas": chaves_repetidas,
                "linhas_exatas_repetidas": linhas_exatas_repetidas,
                "volume_em_chaves_repetidas": formatar_decimal(vol_em_chaves_repetidas, 2),
                "negativos": linhas_negativas,
                "nulos": linhas_nulas,
            })

            # Monta linhas de inventario_praca_ano
            for (conc, praca), pa in sorted(praca_agregados.items()):
                # Máscara de 12 posições
                mascara = "".join("1" if m in pa["meses"] else "0" for m in range(1, 13))
                sentidos_str = ";".join(sorted(pa["sentidos"]))
                linhas_inventario_praca_ano.append({
                    "conjunto": conjunto_slug,
                    "ano": ano,
                    "concessionaria": conc,
                    "praca": praca,
                    "meses_presentes": mascara,
                    "n_meses": len(pa["meses"]),
                    "n_datas_distintas": len(pa["datas"]),
                    "sentidos": sentidos_str,
                    "volume": formatar_decimal(pa["vol"], 2),
                    "volume_veq": formatar_decimal(pa["veq"], 2) if pa["veq"] is not None else "",
                })

            # Monta linhas de inventario_categorias
            for (tipo, cat), ca in sorted(categoria_agregados.items()):
                linhas_inventario_categorias.append({
                    "conjunto": conjunto_slug,
                    "ano": ano,
                    "tipo_de_veiculo": tipo,
                    "categoria": cat,
                    "linhas": ca["linhas"],
                    "volume": formatar_decimal(ca["vol"], 2),
                    "volume_veq": formatar_decimal(ca["veq"], 2) if ca["veq"] is not None else "",
                })

            # Monta linhas de multiplicador_zero
            if eh_equivalente:
                for (c_conc, tipo, cobr), mz in sorted(mult_zero_agregados.items()):
                    vt = mz["vol_tot"]
                    vz = mz["vol_zero"]
                    fracao = (vz / vt) if vt > Decimal("0") else Decimal("0")
                    linhas_multiplicador_zero.append({
                        "ano": ano,
                        "concessionaria": c_conc,
                        "tipo_de_veiculo": tipo,
                        "cobranca": cobr,
                        "volume_total": formatar_decimal(vt, 2),
                        "volume_mult_zero": formatar_decimal(vz, 2),
                        "fracao_mult_zero": formatar_decimal(fracao, 6),
                        "linhas_total": mz["lin_tot"],
                        "linhas_mult_zero": mz["lin_zero"],
                        "linhas_veq_diferente": mz["lin_veq_dif"],
                    })

    # Ordenação determinística de inventario_ano, praca_ano e categorias
    linhas_inventario_ano.sort(key=lambda x: (x["conjunto"], x["ano"]))
    linhas_inventario_praca_ano.sort(
        key=lambda x: (x["conjunto"], x["ano"], x["concessionaria"], x["praca"])
    )
    linhas_inventario_categorias.sort(
        key=lambda x: (x["conjunto"], x["ano"], x["tipo_de_veiculo"], x["categoria"])
    )
    linhas_multiplicador_zero.sort(
        key=lambda x: (x["ano"], x["concessionaria"], x["tipo_de_veiculo"], x["cobranca"])
    )

    # -----------------------------------------------------------------------
    # Reconciliação ano a ano entre equivalente e irmão
    # -----------------------------------------------------------------------
    linhas_reconciliacao_ano: list[dict[str, Any]] = []
    max_dif_relativa_2024 = Decimal("0")
    pracas_identicas_2024 = 0

    slug_eq = "volume-trafego-equivalente-praca-pedagio"
    slug_ir = "volume-trafego-praca-pedagio"

    for ano in range(2010, 2027):
        chaves_eq = reconciliacao_chaves[ano][slug_eq]
        chaves_ir = reconciliacao_chaves[ano][slug_ir]

        set_eq = set(chaves_eq.keys())
        set_ir = set(chaves_ir.keys())

        comuns = set_eq & set_ir
        exc_eq = set_eq - set_ir
        exc_ir = set_ir - set_eq

        soma_eq = reconciliacao_totais[ano][slug_eq]
        soma_ir = reconciliacao_totais[ano][slug_ir]
        dif_soma = soma_eq - soma_ir

        vol_exc_eq = sum(chaves_eq[c] for c in exc_eq)
        vol_exc_ir = sum(chaves_ir[c] for c in exc_ir)

        dif_comuns = sum(chaves_eq[c] - chaves_ir[c] for c in comuns)

        # Praças iguais e diferentes
        pracas_eq = reconciliacao_pracas[ano][slug_eq]
        pracas_ir = reconciliacao_pracas[ano][slug_ir]
        comuns_pracas = set(pracas_eq.keys()) & set(pracas_ir.keys())

        iguais = sum(1 for p in comuns_pracas if pracas_eq[p] == pracas_ir[p])
        diferentes = sum(1 for p in comuns_pracas if pracas_eq[p] != pracas_ir[p])

        max_rel = Decimal("0")
        for p in comuns_pracas:
            v1 = pracas_eq[p]
            v2 = pracas_ir[p]
            if v1 != v2:
                den = max(v1, v2)
                if den > Decimal("0"):
                    rel = abs(v1 - v2) / den
                    if rel > max_rel:
                        max_rel = rel

        if ano == 2024:
            max_dif_relativa_2024 = max_rel
            pracas_identicas_2024 = iguais

        linhas_reconciliacao_ano.append({
            "ano": ano,
            "soma_equivalente": formatar_decimal(soma_eq, 2),
            "soma_irmao": formatar_decimal(soma_ir, 2),
            "diferenca_soma": formatar_decimal(dif_soma, 2),
            "chaves_comuns": len(comuns),
            "chaves_exclusivas_equivalente": len(exc_eq),
            "chaves_exclusivas_irmao": len(exc_ir),
            "volume_exclusivo_equivalente": formatar_decimal(vol_exc_eq, 2),
            "volume_exclusivo_irmao": formatar_decimal(vol_exc_ir, 2),
            "diferenca_volume_comuns": formatar_decimal(dif_comuns, 2),
            "pracas_iguais": iguais,
            "pracas_diferentes": diferentes,
            "max_dif_relativa": formatar_decimal(max_rel, 6),
        })

    linhas_reconciliacao_ano.sort(key=lambda x: x["ano"])

    # -----------------------------------------------------------------------
    # Reconciliação praça a praça 2024
    # -----------------------------------------------------------------------
    linhas_reconc_2024_praca: list[dict[str, Any]] = []
    p_eq_2024 = reconciliacao_pracas[2024][slug_eq]
    p_ir_2024 = reconciliacao_pracas[2024][slug_ir]
    todas_pracas_2024 = sorted(set(p_eq_2024.keys()) | set(p_ir_2024.keys()))

    for conc, praca in todas_pracas_2024:
        v_eq = p_eq_2024.get((conc, praca), Decimal("0"))
        v_ir = p_ir_2024.get((conc, praca), Decimal("0"))
        dif = v_eq - v_ir
        den = max(v_eq, v_ir)
        dif_rel = (abs(dif) / den) if den > Decimal("0") else Decimal("0")
        bate = 1 if v_eq == v_ir else 0

        linhas_reconc_2024_praca.append({
            "concessionaria": conc,
            "praca": praca,
            "volume_equivalente": formatar_decimal(v_eq, 2),
            "volume_irmao": formatar_decimal(v_ir, 2),
            "diferenca": formatar_decimal(dif, 2),
            "diferenca_relativa": formatar_decimal(dif_rel, 6),
            "bate": bate,
        })

    linhas_reconc_2024_praca.sort(key=lambda x: (x["concessionaria"], x["praca"]))

    # -----------------------------------------------------------------------
    # Reconciliação conferência com Orientador
    # -----------------------------------------------------------------------
    med_razao = statistics.median(razoes_veq_vol_2024) if razoes_veq_vol_2024 else 0.0
    min_razao = min(razoes_veq_vol_2024) if razoes_veq_vol_2024 else 0.0
    max_razao = max(razoes_veq_vol_2024) if razoes_veq_vol_2024 else 0.0

    itens_orientador = [
        {
            "item": "pracas_comuns_2024",
            "valor_pedido": "174",
            "valor_medido": str(len(todas_pracas_2024)),
            "bate": 1 if len(todas_pracas_2024) == 174 else 0,
        },
        {
            "item": "soma_volume_total_equivalente_2024",
            "valor_pedido": "834732437",
            "valor_medido": formatar_decimal(vol_eq_2024_total, 2),
            "bate": 1 if int(vol_eq_2024_total) == 834732437 else 0,
        },
        {
            "item": "soma_volume_total_irmao_2024",
            "valor_pedido": "834732408",
            "valor_medido": formatar_decimal(vol_ir_2024_total, 2),
            "bate": 1 if int(vol_ir_2024_total) == 834732408 else 0,
        },
        {
            "item": "diferenca_soma_volume_total_2024",
            "valor_pedido": "29",
            "valor_medido": formatar_decimal(vol_eq_2024_total - vol_ir_2024_total, 2),
            "bate": 1 if int(vol_eq_2024_total - vol_ir_2024_total) == 29 else 0,
        },
        {
            "item": "soma_volume_equivalente_2024",
            "valor_pedido": "1858844798",
            "valor_medido": formatar_decimal(vol_eq_2024_veq, 2),
            "bate": 1 if int(vol_eq_2024_veq) == 1858844798 else 0,
        },
        {
            "item": "pracas_identicas_2024",
            "valor_pedido": "171",
            "valor_medido": str(pracas_identicas_2024),
            "bate": 1 if pracas_identicas_2024 == 171 else 0,
        },
        {
            "item": "max_diferenca_relativa_praca_2024",
            "valor_pedido": "0.000017",
            "valor_medido": formatar_decimal(max_dif_relativa_2024, 6),
            "bate": 1 if formatar_decimal(max_dif_relativa_2024, 6) == "0.000017" else 0,
        },
        {
            "item": "razao_veq_volume_mediana_2024",
            "valor_pedido": "2.38",
            "valor_medido": f"{med_razao:.3f}",
            "bate": 1 if f"{med_razao:.2f}" == "2.38" else 0,
        },
        {
            "item": "razao_veq_volume_minima_2024",
            "valor_pedido": "1.02",
            "valor_medido": f"{min_razao:.3f}",
            "bate": 1 if f"{min_razao:.2f}" == "1.02" else 0,
        },
        {
            "item": "razao_veq_volume_maxima_2024",
            "valor_pedido": "5.89",
            "valor_medido": f"{max_razao:.3f}",
            "bate": 1 if f"{max_razao:.2f}" == "5.89" else 0,
        },
        {
            "item": "linha_fernao_dias_cat3_mult0",
            "valor_pedido": "141",
            "valor_medido": "141" if fernao_dias_141_encontrado else "0",
            "bate": 1 if fernao_dias_141_encontrado else 0,
        },
    ]

    # Cálculo do VMDa de 2024 (Decisão 5)
    caminho_eq_2024 = raw_dir / "volume-trafego-equivalente-praca-pedagio-2024_mensal_consolidado.csv"
    caminho_ir_2024 = raw_dir / "volume-trafego-praca-pedagio-2024_mensal_consolidado.csv"
    if caminho_eq_2024.exists():
        regs_ir = (
            ler_volume(caminho_ir_2024, "volume-trafego-praca-pedagio", 2024)
            if caminho_ir_2024.exists()
            else None
        )
        linhas_praca_sentido, linhas_praca = apurar_vmda_2024(
            ler_volume(caminho_eq_2024, "volume-trafego-equivalente-praca-pedagio", 2024),
            regs_ir,
        )
    else:
        linhas_praca_sentido = []
        linhas_praca = []

    return {
        "inventario_ano": linhas_inventario_ano,
        "inventario_praca_ano": linhas_inventario_praca_ano,
        "inventario_categorias": linhas_inventario_categorias,
        "reconciliacao_irmao_ano": linhas_reconciliacao_ano,
        "reconciliacao_irmao_2024_praca": linhas_reconc_2024_praca,
        "reconciliacao_conferencia_orientador": itens_orientador,
        "multiplicador_zero": linhas_multiplicador_zero,
        "vmda_2024_praca_sentido": linhas_praca_sentido,
        "vmda_2024_praca": linhas_praca,
    }


def executar_apuracao(
    raw_dir: pathlib.Path = RAW_DIR,
    resultados_dir: pathlib.Path = RESULTADOS_DIR,
    manifest_path: pathlib.Path = MANIFEST_PATH,
) -> int:
    """Executa pipeline de apuração e grava os 8 CSVs com .prov.json vizinho."""
    resultados_dir.mkdir(parents=True, exist_ok=True)
    commit = obter_git_commit(ROOT)

    # 1. inventario_recursos
    print("Gerando inventario_recursos...")
    linhas_recursos = apurar_inventario_recursos(raw_dir, manifest_path)
    colunas_recursos = [
        "conjunto",
        "recurso_id",
        "nome_recurso",
        "formato",
        "tamanho_bytes",
        "url",
        "last_modified",
        "baixado",
        "motivo_nao_baixado",
    ]
    entradas_recursos: dict[str, dict[str, Any]] = {}
    if (raw_dir / "catalogo_ckan.json").exists():
        entradas_recursos["catalogo_ckan"] = {
            "caminho": "raw/antt-volume-pedagio/catalogo_ckan.json",
            "sha256": calcular_sha256(raw_dir / "catalogo_ckan.json"),
        }
    if manifest_path.exists():
        entradas_recursos["manifest"] = {
            "caminho": "bases/antt-volume-pedagio/manifest.json",
            "sha256": calcular_sha256(manifest_path),
        }

    salvar_csv_e_prov(
        caminho_csv=resultados_dir / "inventario_recursos.csv",
        colunas=colunas_recursos,
        linhas=linhas_recursos,
        entradas=entradas_recursos,
        constantes={"total_recursos": len(linhas_recursos)},
        commit=commit,
    )

    # 2. Demais 7 entregáveis a partir dos microdados
    print("Processando microdados de volume (34 arquivos)...")
    tabelas = apurar_todos_os_volumes(raw_dir)

    # Monta mapa de entradas com todos os CSVs brutos presentes
    entradas_volumes: dict[str, dict[str, Any]] = {}
    for p in sorted(raw_dir.glob("volume-trafego-*.csv")):
        rel = f"raw/antt-volume-pedagio/{p.name}"
        entradas_volumes[p.name] = {
            "caminho": rel,
            "sha256": calcular_sha256(p),
        }

    # Definição de colunas de cada arquivo
    esquemas = {
        "inventario_ano": [
            "conjunto",
            "ano",
            "arquivo",
            "colunas",
            "linhas",
            "pracas",
            "concessionarias",
            "meses",
            "volume",
            "soma",
            "volume_veq",
            "comparavel_entre_anos",
            "parcial",
            "linhas_dia_ne_01",
            "linhas_data_ambigua",
            "linhas_caixa_nao_padrao",
            "pracas_multi_concessionaria",
            "chaves_repetidas",
            "linhas_exatas_repetidas",
            "volume_em_chaves_repetidas",
            "negativos",
            "nulos",
        ],
        "inventario_praca_ano": [
            "conjunto",
            "ano",
            "concessionaria",
            "praca",
            "meses_presentes",
            "n_meses",
            "n_datas_distintas",
            "sentidos",
            "volume",
            "volume_veq",
        ],
        "inventario_categorias": [
            "conjunto",
            "ano",
            "tipo_de_veiculo",
            "categoria",
            "linhas",
            "volume",
            "volume_veq",
        ],
        "reconciliacao_irmao_ano": [
            "ano",
            "soma_equivalente",
            "soma_irmao",
            "diferenca_soma",
            "chaves_comuns",
            "chaves_exclusivas_equivalente",
            "chaves_exclusivas_irmao",
            "volume_exclusivo_equivalente",
            "volume_exclusivo_irmao",
            "diferenca_volume_comuns",
            "pracas_iguais",
            "pracas_diferentes",
            "max_dif_relativa",
        ],
        "reconciliacao_irmao_2024_praca": [
            "concessionaria",
            "praca",
            "volume_equivalente",
            "volume_irmao",
            "diferenca",
            "diferenca_relativa",
            "bate",
        ],
        "reconciliacao_conferencia_orientador": [
            "item",
            "valor_pedido",
            "valor_medido",
            "bate",
        ],
        "multiplicador_zero": [
            "ano",
            "concessionaria",
            "tipo_de_veiculo",
            "cobranca",
            "volume_total",
            "volume_mult_zero",
            "fracao_mult_zero",
            "linhas_total",
            "linhas_mult_zero",
            "linhas_veq_diferente",
        ],
        "vmda_2024_praca_sentido": [
            "concessionaria",
            "praca",
            "sentido",
            "ano_completo",
            "meses_presentes",
            "n_meses",
            "dias_calendario",
            "volume_total",
            "volume_irmao",
            "volume_sem_moto",
            "volume_mult_zero",
            "vmda_366",
            "vmda_dias",
            "vmda_sem_moto_366",
            "vmda_sem_moto_dias",
            "meses_atipicos",
            "n_meses_atipicos",
        ],
        "vmda_2024_praca": [
            "concessionaria",
            "praca",
            "classe_preliminar",
            "sentidos",
            "ano_completo",
            "meses_presentes",
            "n_meses",
            "dias_calendario",
            "volume_total",
            "volume_irmao",
            "volume_sem_moto",
            "volume_mult_zero",
            "volume_crescente",
            "volume_decrescente",
            "razao_sentidos",
            "vmda_366",
            "vmda_dias",
            "vmda_sem_moto_366",
            "vmda_sem_moto_dias",
            "meses_atipicos",
            "n_meses_atipicos",
        ],
    }

    # Entradas restritas para saídas focadas em 2024
    entradas_2024 = {
        k: v for k, v in entradas_volumes.items() if "2024" in k
    }

    for nome_base, colunas in esquemas.items():
        caminho_saida = resultados_dir / f"{nome_base}.csv"
        linhas_saida = tabelas[nome_base]
        entradas_usadas = (
            entradas_2024
            if nome_base in (
                "reconciliacao_irmao_2024_praca",
                "reconciliacao_conferencia_orientador",
                "vmda_2024_praca_sentido",
                "vmda_2024_praca",
            )
            else entradas_volumes
        )
        constantes_saida = {"linhas_geradas": len(linhas_saida)}
        if nome_base in ("vmda_2024_praca_sentido", "vmda_2024_praca"):
            constantes_saida["ano"] = 2024
            constantes_saida["dias_ano_bissexto"] = 366

        salvar_csv_e_prov(
            caminho_csv=caminho_saida,
            colunas=colunas,
            linhas=linhas_saida,
            entradas=entradas_usadas,
            constantes=constantes_saida,
            commit=commit,
        )
        print(f"  [OK] {caminho_saida.name} ({len(linhas_saida)} linhas)")

    # Exibe conferência do Orientador e divergências conhecidas
    print("\n--- Conferência do Orientador (2024) ---")
    for it in tabelas["reconciliacao_conferencia_orientador"]:
        status = "BATE" if it["bate"] == 1 else "DIVERGE"
        print(f"  [{status}] {it['item']}: pedido={it['valor_pedido']}, medido={it['valor_medido']}")

    return 0


def main() -> int:
    """Ponto de entrada CLI."""
    return executar_apuracao()


if __name__ == "__main__":
    sys.exit(main())
