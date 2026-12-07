"""Modelo clima -> potência do Conj. Pirapora 2 (ONS CJU_MGCPIR), modo previsão e clima típico.

Reproduz, sem dependência do repositório do trabalho, o mesmo cálculo do `prever.py` do Lab7
(ENGC55/UFBA) para os modos que não usam dados do INMET:
- previsão: clima previsto pelo ECMWF IFS 0,25° (Open-Meteo) -> Gradient Boosting congelado,
  modelo físico com seguidor e faixa p10-p90 pelos resíduos da validação de 2024;
- clima típico: quantis da geração do treino 2018-2023 para a época do ano e a hora.

Nada aqui treina ou ajusta. Os arquivos em `modelo/` são os da configuração congelada em
14/11/2026 (commit 485b589 do repositório do trabalho) e o SHA-256 do modelo é conferido.

Convenções (as mesmas do trabalho): hora local UTC-3 fixo; a hora h representa o intervalo
[h, h+1); radiação do Open-Meteo é a média da hora anterior ao instante (UTC); temperatura é a
média entre o início e o fim do intervalo.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import geometria_fv as gf

RAIZ = Path(__file__).resolve().parents[1]
MODELO = RAIZ / "modelo"
LAT, LON = -17.258064, -44.835556          # estação A545, coordenadas usadas no treino
PLANTA = {"latitude": -17.413, "longitude": -44.902}   # ponto da previsão (Open-Meteo)
UTC_OFFSET = pd.Timedelta(hours=3)
GAMMA, NOCT = -0.0041, 45.0
VARIAVEIS = ["ghi_wm2", "ghi_ant", "ghi_post", "temp_c", "cos_zenital", "ghi_ceu_claro_wm2",
             "indice_claridade", "hora_sen", "hora_cos", "doy_sen", "doy_cos"]
CLASSES_CEU = [(-np.inf, .35, "nublado"), (.35, .65, "parcial"), (.65, np.inf, "claro")]
QUANTIS = (.1, .9)
MIN_N = 30


def solar_cosine(utc, latitude=LAT, longitude=LON):
    """Cosseno zenital pela aproximação da NOAA."""
    utc = pd.DatetimeIndex(utc)
    hour = utc.hour + utc.minute / 60
    year_days = np.where(utc.is_leap_year, 366, 365)
    g = 2 * np.pi / year_days * (utc.dayofyear - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g)
                       - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    decl = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g)
            + .000907 * np.sin(2 * g) - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
    ang = np.deg2rad((hour * 60 + eqtime + 4 * longitude) / 4 - 180)
    lat = np.deg2rad(latitude)
    return np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ang)


def geometria(indice_local, passos=12):
    """Média na hora do cosseno zenital e da irradiância de céu claro (Haurwitz)."""
    cos_z, ghi_cs = np.zeros(len(indice_local)), np.zeros(len(indice_local))
    for k in range(passos):
        t = indice_local + UTC_OFFSET + pd.Timedelta(minutes=60 * (k + .5) / passos)
        c = np.asarray(solar_cosine(t))
        cos_z += np.clip(c, 0, None) / passos
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            ghi_cs += np.where(c > 0.01, 1098 * c * np.exp(-0.057 / c), 0.0) / passos
    return pd.DataFrame({"cos_zenital": cos_z, "ghi_ceu_claro_wm2": ghi_cs}, index=indice_local)


def alinhar(hourly, sufixo=""):
    """Bloco `hourly` do Open-Meteo (tempo em UTC) -> ghi e temp na convenção da base (hora local)."""
    df = pd.DataFrame(hourly)
    t = pd.to_datetime(df.pop("time"))
    ghi = pd.Series(df[f"shortwave_radiation{sufixo}"].to_numpy(dtype=float), index=t - pd.Timedelta(hours=4))
    temp = pd.Series(df[f"temperature_2m{sufixo}"].to_numpy(dtype=float), index=t - pd.Timedelta(hours=3))
    return ghi, (temp + temp.shift(-1)) / 2


def entradas(indice_local, ghi, temp):
    """As 11 variáveis do Gradient Boosting com o clima previsto."""
    g = geometria(indice_local)
    ghi = ghi.reindex(indice_local).clip(lower=0)
    x = pd.DataFrame(index=indice_local)
    x["ghi_wm2"] = ghi
    x["ghi_ant"], x["ghi_post"] = ghi.shift(1), ghi.shift(-1)
    x["temp_c"] = temp.reindex(indice_local)
    x["cos_zenital"] = g.cos_zenital
    x["ghi_ceu_claro_wm2"] = g.ghi_ceu_claro_wm2
    x["indice_claridade"] = np.where(g.ghi_ceu_claro_wm2 > 50, ghi / g.ghi_ceu_claro_wm2, 0.0)
    h, doy = indice_local.hour + .5, indice_local.dayofyear
    x["hora_sen"], x["hora_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    x["doy_sen"], x["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return x[VARIAVEIS]


def classe_ceu(kt):
    return pd.cut(pd.Series(kt), [c[0] for c in CLASSES_CEU] + [np.inf],
                  labels=[c[2] for c in CLASSES_CEU], right=False).astype(str)


def _quantis(r, chaves):
    df = pd.DataFrame({"r": r.to_numpy(), **{f"k{i}": k.to_numpy() for i, k in enumerate(chaves)}})
    cols = [f"k{i}" for i in range(len(chaves))]
    g = df.groupby(cols, observed=True).r if cols else df.r
    tab = g.quantile(list(QUANTIS)).unstack() if cols else g.quantile(list(QUANTIS))
    return tab, (g.size() if cols else len(df))


def aplicar_quantis(r_tr, ceu_tr, hora_tr, ceu, hora):
    """(q10, q90) do resíduo por (céu, hora), com recuo para a hora e para o total (como no trabalho)."""
    t2, n2 = _quantis(r_tr, [ceu_tr, hora_tr])
    t1, n1 = _quantis(r_tr, [hora_tr])
    t0, _ = _quantis(r_tr, [])
    q = np.empty((len(ceu), 2))
    for i, (c, h) in enumerate(zip(ceu, hora)):
        if (c, h) in n2.index and n2[(c, h)] >= MIN_N:
            q[i] = t2.loc[(c, h)].to_numpy()
        elif h in n1.index and n1[h] >= MIN_N:
            q[i] = t1.loc[h].to_numpy()
        else:
            q[i] = t0.to_numpy()
    return q


def fisico(params, poa, temp):
    k, pmax = params
    tc = temp + (NOCT - 20) / 800 * poa
    return np.minimum(pmax, np.clip(k * poa * (1 + GAMMA * (tc - 25)), 0, None))


class Modelo:
    def __init__(self):
        import joblib
        self.meta = json.loads((MODELO / "metadados.json").read_text(encoding="utf-8"))
        arq = MODELO / "gradient_boosting.joblib"
        if hashlib.sha256(arq.read_bytes()).hexdigest() != self.meta["sha256_joblib"]:
            raise RuntimeError("gradient_boosting.joblib não confere com o SHA-256 da configuração congelada")
        self.gb = joblib.load(arq)
        fs = self.meta["fisico_seguidor"]
        self.params, self.geo, self.albedo = (fs["k_mw_por_wm2"], fs["pmax_mw"]), fs["geometria"], fs["albedo"]
        self.res_h = pd.read_csv(MODELO / "residuos_previsao_horarios.csv", index_col=0)
        self.res_d = pd.read_csv(MODELO / "residuos_previsao_diarios.csv", index_col=0)
        self.ct_h = pd.read_csv(MODELO / "clima_tipico_horario.csv", index_col=["doy", "hora"])
        self.ct_d = pd.read_csv(MODELO / "clima_tipico_diario.csv", index_col="doy")

    def prever_dia(self, dia, ghi, temp):
        """Previsão das 24 horas de `dia` (date) com ghi e temp já alinhados (hora local)."""
        idx = pd.date_range(pd.Timestamp(dia) - pd.Timedelta(hours=1), periods=26, freq="h")
        x = entradas(idx, ghi, temp).iloc[1:25]       # vizinhas da 0h e da 23h vêm da janela
        idx = x.index
        diurno = (x.cos_zenital > 0).to_numpy()
        ok = x.notna().all(axis=1).to_numpy() & diurno
        pot = np.where(diurno, np.nan, 0.0)
        if ok.any():
            pot[ok] = np.clip(self.gb.predict(x[ok]), 0, None)
        fat = gf.fatores_horarios(idx, LAT, LON, **self.geo)
        poa = gf.irradiancia_plano(x.ghi_wm2.fillna(0).to_numpy(), fat, idx.dayofyear, self.albedo)
        fis = np.where(diurno, fisico(self.params, poa, x.temp_c.fillna(25).to_numpy()), 0.0)
        ceu = classe_ceu(x.indice_claridade.to_numpy()).to_numpy()
        q = np.zeros((24, 2))
        if ok.any():
            q[ok] = aplicar_quantis(self.res_h.r, self.res_h.ceu, self.res_h.hora, ceu[ok], idx.hour[ok])
        p10 = np.where(ok, np.clip(pot + q[:, 0], 0, None), np.where(diurno, np.nan, 0.0))
        p90 = np.where(ok, np.clip(pot + q[:, 1], 0, None), np.where(diurno, np.nan, 0.0))
        horas = [{"hora": int(h), "potencia_mw": _r(a), "p10_mw": _r(b), "p90_mw": _r(c), "fisico_mw": _r(f),
                  "ghi_prevista_wm2": _r(g), "temp_prevista_c": _r(t), "ceu": str(s) if d else None}
                 for h, a, b, c, f, g, t, s, d in zip(idx.hour, pot, p10, p90, fis, x.ghi_wm2, x.temp_c, ceu, diurno)]
        completo = bool(ok[diurno].all())
        diario = {"completo": completo}
        if completo:
            e = float(np.nansum(pot))
            ceu_d = classe_ceu([x.indice_claridade[diurno].mean()]).to_numpy()
            qd = aplicar_quantis(self.res_d.r, self.res_d.ceu, pd.Series(0, index=self.res_d.index), ceu_d, [0])[0]
            diario.update(energia_mwh=_r(e), p10_mwh=_r(max(e + qd[0], 0)), p90_mwh=_r(e + qd[1]),
                          fisico_mwh=_r(float(np.nansum(fis))), ceu_do_dia=str(ceu_d[0]))
        return {"horas": horas, "diario": diario}

    def clima_tipico(self, dia):
        doy = pd.Timestamp(dia).dayofyear
        t = self.ct_h.reindex([(doy, h) for h in range(24)]).fillna(0)
        d = self.ct_d.loc[doy]
        return {"horas": [{"hora": h, "p10_mw": _r(a), "p50_mw": _r(b), "p90_mw": _r(c)}
                          for h, a, b, c in zip(range(24), t.p10, t.p50, t.p90)],
                "diario": {"p10_mwh": _r(d.p10), "p50_mwh": _r(d.p50), "p90_mwh": _r(d.p90)}}


def _r(v, n=1):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else round(v, n)
