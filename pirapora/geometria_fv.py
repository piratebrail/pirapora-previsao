"""Geometria fotovoltaica do parcial 3: posição do sol, decomposição e irradiância no plano.

Física usada (fontes no guia do parcial 3):
- Posição do sol: equações aproximadas da NOAA (mesmas do cosseno zenital do parcial 1), em forma
  de vetor unitário (leste, norte, cima). O azimute sai do vetor: 0° = norte, 90° = leste.
- Decomposição da irradiância global horizontal (GHI) em direta normal (DNI) e difusa (DHI):
  correlação de Erbs, Klein e Duffie (1982) entre a fração difusa e o índice de claridade
  kt = GHI / irradiância extraterrestre horizontal.
- Transposição para o plano dos módulos com céu isotrópico (Liu e Jordan):
  POA = DNI·cos(AOI) + DHI·(1 + cos β)/2 + GHI·albedo·(1 − cos β)/2, β = inclinação do módulo,
  AOI = ângulo entre o sol e a normal do módulo.
- Seguidor de eixo único horizontal N–S: gira o módulo para leste de manhã e para oeste à tarde,
  ângulo ideal R = atan2(componente leste do sol, componente vertical), limitado a ±60°.
  Backtracking (Lorenzo et al., 2011): perto do nascer e do pôr do sol, recua o ângulo para uma
  fileira não sombrear a outra; depende da razão de cobertura do solo (GCR = largura do módulo /
  distância entre eixos).
Valores horários: a geometria é calculada em subpassos dentro da hora e promediada, como em
`parcial2_base.geometria`; a DNI é tratada como constante dentro da hora.
"""
import numpy as np
import pandas as pd

I0 = 1367.0           # constante solar (W/m²)
COSZ_MIN = 0.065      # abaixo disso (sol a < ~3,7° de altura) a irradiância é tratada como difusa


def vetor_solar(utc, lat, lon):
    """Vetor unitário do sol (leste, norte, cima) — NOAA. Longitude positiva para leste."""
    utc = pd.DatetimeIndex(utc)
    hora = utc.hour + utc.minute / 60
    dias_ano = np.where(utc.is_leap_year, 366, 365)
    g = 2 * np.pi / dias_ano * (utc.dayofyear - 1 + (hora - 12) / 24)
    eqt = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g)
                    - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g)
           + .000907 * np.sin(2 * g) - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
    ha = np.deg2rad((hora * 60 + eqt + 4 * lon) / 4 - 180)     # ângulo horário: < 0 de manhã
    phi = np.deg2rad(lat)
    leste = -np.cos(dec) * np.sin(ha)
    norte = np.cos(phi) * np.sin(dec) - np.sin(phi) * np.cos(dec) * np.cos(ha)
    cima = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(ha)
    return np.asarray(leste), np.asarray(norte), np.asarray(cima)


def azimute_zenite(utc, lat, lon):
    """Azimute (0° = norte, 90° = leste) e ângulo zenital do sol, em graus."""
    e, n, u = vetor_solar(utc, lat, lon)
    return np.degrees(np.arctan2(e, n)) % 360, np.degrees(np.arccos(np.clip(u, -1, 1)))


def angulo_seguidor(leste, cima, limite=60.0, gcr=None):
    """Rotação do seguidor N–S em graus (positivo = módulo voltado para leste)."""
    r = np.degrees(np.arctan2(leste, cima))
    if gcr is not None:
        # backtracking: se cos(R) < GCR, a sombra da fileira vizinha alcança o módulo
        c = np.cos(np.deg2rad(r)) / gcr
        recuo = np.where(np.abs(c) < 1, np.sign(r) * np.degrees(np.arccos(np.clip(np.abs(c), 0, 1))), 0.0)
        r = r - recuo
    r = np.clip(r, -limite, limite)
    return np.where(cima > 0, r, 0.0)       # noite: posição horizontal


def cos_aoi(leste, norte, cima, montagem, rotacao=None, inclinacao=None):
    """Cosseno do ângulo de incidência e cosseno da inclinação do módulo (β)."""
    if montagem == "horizontal":
        return cima, np.ones_like(cima)
    if montagem == "fixo_norte":            # inclinação β voltada para o norte (hemisfério sul)
        b = np.deg2rad(inclinacao)
        return norte * np.sin(b) + cima * np.cos(b), np.full_like(cima, np.cos(b))
    r = np.deg2rad(rotacao)                 # seguidor: normal = (sen R, 0, cos R)
    return leste * np.sin(r) + cima * np.cos(r), np.cos(r)


def fatores_horarios(indice_local, lat, lon, montagem, utc_offset=pd.Timedelta(hours=3),
                     passos=12, limite=60.0, gcr=None, inclinacao=None):
    """Médias horárias dos fatores geométricos (hora local [h, h+1), UTC-3)."""
    n = len(indice_local)
    soma = {k: np.zeros(n) for k in ("cosz", "cos_aoi", "f_dif", "f_alb")}
    for k in range(passos):
        t = indice_local + utc_offset + pd.Timedelta(minutes=60 * (k + .5) / passos)
        e, no, u = vetor_solar(t, lat, lon)
        rot = angulo_seguidor(e, u, limite, gcr) if montagem == "seguidor" else None
        ca, cb = cos_aoi(e, no, u, montagem, rot, inclinacao)
        dia = u > 0
        soma["cosz"] += np.where(dia, u, 0) / passos
        soma["cos_aoi"] += np.where(dia, np.clip(ca, 0, None), 0) / passos
        soma["f_dif"] += (1 + cb) / 2 / passos
        soma["f_alb"] += (1 - cb) / 2 / passos
    return pd.DataFrame(soma, index=indice_local)


def erbs(ghi, cosz, doy):
    """Fração difusa de Erbs: devolve (DHI, DNI) em W/m² a partir da GHI horária."""
    ghi = np.asarray(ghi, float)
    cosz = np.asarray(cosz, float)
    extra = I0 * (1 + .033 * np.cos(2 * np.pi * np.asarray(doy) / 365)) * cosz
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.clip(np.where(cosz > COSZ_MIN, ghi / extra, 0.0), 0, 1)
    kd = np.where(kt <= .22, 1 - .09 * kt,
                  np.where(kt <= .80, .9511 - .1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4, .165))
    kd = np.where(cosz > COSZ_MIN, kd, 1.0)            # sol muito baixo: tudo difuso
    dhi = kd * ghi
    with np.errstate(divide="ignore", invalid="ignore"):
        dni = np.where(cosz > COSZ_MIN, (ghi - dhi) / cosz, 0.0)
    return dhi, dni


def irradiancia_plano(ghi, fatores, doy, albedo=0.2):
    """Irradiância média no plano dos módulos (W/m²) na hora."""
    dhi, dni = erbs(ghi, fatores.cosz.to_numpy(), doy)
    poa = dni * fatores.cos_aoi.to_numpy() + dhi * fatores.f_dif.to_numpy() \
        + np.asarray(ghi, float) * albedo * fatores.f_alb.to_numpy()
    return np.clip(poa, 0, None)
