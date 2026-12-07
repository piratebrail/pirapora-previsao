"""Acesso às fontes públicas: previsões do Open-Meteo e geração/restrições do ONS.

- Open-Meteo (CC BY 4.0, "Weather data by Open-Meteo.com"):
  Forecast API para a emissão do dia (uma rodada, horário fixo) e Previous Runs API para
  reconstituir previsões passadas feitas 24 h antes de cada hora (as mesmas do trabalho).
- ONS, dados abertos (CC BY): geração horária por usina (`geracao_usina_2_ho`) e restrições de
  operação por constrained-off de usinas fotovoltaicas (`restricao_coff_fotovoltaica_tm`).
  Desde 2019 não há horário de verão, então o horário do ONS já é UTC-3.
"""
import io
import json
import time
import urllib.parse
import urllib.request

import pandas as pd

from .nucleo import PLANTA

ID_ONS = "CJU_MGCPIR"
MODELO_NWP = "ecmwf_ifs025"
URL_FORECAST = "https://api.open-meteo.com/v1/forecast"
URL_PREVIOUS = "https://previous-runs-api.open-meteo.com/v1/forecast"
ONS_GER = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/geracao_usina_2_ho/GERACAO_USINA-2_{a}_{m:02d}.parquet"
ONS_COFF = ("https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/restricao_coff_fotovoltaica_tm/"
            "RESTRICAO_COFF_FOTOVOLTAICA_{a}_{m:02d}.parquet")
AGENTE = {"User-Agent": "pirapora-previsao/1.0 (projeto academico, github.com/piratebrail/pirapora-previsao)"}


def _get(url, tentativas=3):
    for k in range(tentativas):
        try:
            req = urllib.request.Request(url, headers=AGENTE)
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if k == tentativas - 1:
                raise
            time.sleep(5 * (k + 1))


def previsao_atual(inicio, fim):
    """Rodada mais recente do ECMWF IFS 0,25° (hora em UTC)."""
    q = {**PLANTA, "hourly": "shortwave_radiation,temperature_2m", "models": MODELO_NWP,
         "timezone": "GMT", "start_date": str(inicio), "end_date": str(fim)}
    return json.loads(_get(URL_FORECAST + "?" + urllib.parse.urlencode(q)))


def previsao_arquivada(inicio, fim):
    """Valores previstos 24 h antes de cada hora (Previous Runs API), como no trabalho."""
    q = {**PLANTA, "hourly": "shortwave_radiation_previous_day1,temperature_2m_previous_day1",
         "models": MODELO_NWP, "timezone": "GMT", "start_date": str(inicio), "end_date": str(fim)}
    return json.loads(_get(URL_PREVIOUS + "?" + urllib.parse.urlencode(q)))


def _parquet(url):
    try:
        return pd.read_parquet(io.BytesIO(_get(url)))
    except Exception:
        return None


def ons_mes(ano, mes):
    """Geração horária (MW) e restrição por hora do Conj. Pirapora 2 num mês. Índice em hora local."""
    g = _parquet(ONS_GER.format(a=ano, m=mes))
    if g is None:
        return None
    g = g[g["id_ons"] == ID_ONS]
    ger = pd.Series(pd.to_numeric(g["val_geracao"], errors="coerce").to_numpy(),
                    index=pd.to_datetime(g["din_instante"]), name="gerada_mw").sort_index()
    ger = ger[~ger.index.duplicated()]
    out = ger.to_frame()
    c = _parquet(ONS_COFF.format(a=ano, m=mes))
    out["restrita"] = False
    out["referencia_ons_mw"] = float("nan")
    if c is not None:
        c = c[c["id_ons"] == ID_ONS].copy()
        if len(c):
            c["t"] = pd.to_datetime(c["din_instante"])
            c["min"] = pd.to_numeric(c["num_minutos_restricao"], errors="coerce").fillna(0)
            c["ref"] = pd.to_numeric(c["val_geracaoreferencia"], errors="coerce")
            h = c.set_index("t").resample("h").agg(minutos=("min", "sum"), ref=("ref", "mean"))
            out["restrita"] = h.minutos.reindex(out.index).fillna(0) > 0
            out["referencia_ons_mw"] = h.ref.reindex(out.index)
        out.attrs["restricao_ate"] = str(c["t"].max()) if len(c) else None
    return out
