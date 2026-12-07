"""Rotina diária do site: emite a previsão, confere os dias passados e atualiza os índices.

Uso (a partir da raiz do repositório):
  python scripts/gerar.py                 # rotina diária (emissão de hoje + verificação)
  python scripts/gerar.py --arquivo 30    # também reconstitui os últimos 30 dias pelo arquivo
                                          # Previous Runs (previsões feitas 24 h antes de cada hora)

Grava em docs/dados/:
  previsoes/AAAA-MM-DD.json  emissão do dia: D+1 e D+2 (modelo congelado), com horário de emissão
  arquivo/AAAA-MM-DD.json    dia reconstituído do arquivo do Open-Meteo (não é emissão ao vivo)
  verificado/AAAA-MM-DD.json geração do ONS e horas com corte, quando publicadas
  clima_tipico.json          faixa p10-p90 da época do ano para os próximos 60 dias
  indice.json                listas de dias e placar acumulado

Uma emissão já gravada nunca é reescrita: o histórico do Git é a prova de que a previsão existia
antes da geração.
"""
import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pirapora import fontes, nucleo  # noqa: E402

DADOS = Path(__file__).resolve().parents[1] / "docs/dados"
BRT = timezone(timedelta(hours=-3))


def gravar(caminho, obj):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def emitir(m, hoje, agora):
    destino = DADOS / "previsoes" / f"{hoje}.json"
    if destino.exists():
        print(f"emissão de {hoje} já existe, mantida")
        return
    om = fontes.previsao_atual(hoje, hoje + timedelta(days=3))
    ghi, temp = nucleo.alinhar(om["hourly"])
    dias = {}
    for h in (1, 2):
        d = hoje + timedelta(days=h)
        dias[f"D+{h}"] = {"data": str(d), **m.prever_dia(d, ghi, temp)}
    gravar(destino, {"emissao": str(hoje), "emitida_em": agora.isoformat(timespec="minutes"),
                     "tipo": "emissao_diaria", "fonte_clima": "Open-Meteo Forecast API, ECMWF IFS 0,25° "
                     "(rodada disponível no momento da emissão)", "grade": [om.get("latitude"), om.get("longitude")],
                     "modelo_sha256": m.meta["sha256_joblib"], "dias": dias})
    print(f"emissão {hoje}: D+1 {dias['D+1']['diario'].get('energia_mwh')} MWh")


def reconstituir(m, hoje, n):
    ini, fim = hoje - timedelta(days=n), hoje
    om = fontes.previsao_arquivada(ini - timedelta(days=1), fim + timedelta(days=1))
    ghi, temp = nucleo.alinhar(om["hourly"], "_previous_day1")
    for k in range(n + 1):
        d = ini + timedelta(days=k)
        destino = DADOS / "arquivo" / f"{d}.json"
        if destino.exists():
            continue
        r = m.prever_dia(d, ghi, temp)
        if not any(x["potencia_mw"] for x in r["horas"] if x["potencia_mw"] is not None):
            continue
        gravar(destino, {"data": str(d), "tipo": "arquivo", "fonte_clima": "Open-Meteo Previous Runs API, "
                         "ECMWF IFS 0,25°, valor previsto 24 h antes de cada hora", **r})
    print(f"arquivo: {ini} a {fim}")


def verificar(hoje, dias_atras=45):
    meses = sorted({(d.year, d.month) for d in (hoje - timedelta(days=k) for k in range(dias_atras + 1))})
    tabelas = [t for t in (fontes.ons_mes(a, mm) for a, mm in meses) if t is not None]
    if not tabelas:
        print("ONS indisponível")
        return
    ons = pd.concat(tabelas).sort_index()
    cobertura = max((pd.Timestamp(t.attrs["restricao_ate"]) for t in tabelas if t.attrs.get("restricao_ate")),
                    default=None)
    n = 0
    for k in range(1, dias_atras + 1):
        d = hoje - timedelta(days=k)
        x = ons.loc[str(d)] if str(d) in ons.index.strftime("%Y-%m-%d") else None
        if x is None or len(x) < 24 or cobertura is None or cobertura < pd.Timestamp(d) + pd.Timedelta(hours=23):
            continue
        destino = DADOS / "verificado" / f"{d}.json"
        horas = [{"hora": int(t.hour), "gerada_mw": nucleo._r(r.gerada_mw), "restrita": bool(r.restrita),
                  "referencia_ons_mw": nucleo._r(r.referencia_ons_mw)} for t, r in x.iterrows()]
        gravar(destino, {"data": str(d), "fonte": "ONS, dados abertos (CC BY)", "horas": horas})
        n += 1
    print(f"verificados: {n} dias")


def ler(p):
    return json.loads(p.read_text(encoding="utf-8"))


def placar():
    """Erro horário nas horas diurnas sem corte, por tipo de previsão, contra a persistência de 24 h."""
    ver = {p.stem: ler(p) for p in sorted((DADOS / "verificado").glob("*.json"))}
    linhas = []
    fontes_prev = {"emissao_diaria": {}, "arquivo": {}}
    for p in sorted((DADOS / "previsoes").glob("*.json")):
        e = ler(p)
        fontes_prev["emissao_diaria"][e["dias"]["D+1"]["data"]] = e["dias"]["D+1"]
    for p in sorted((DADOS / "arquivo").glob("*.json")):
        fontes_prev["arquivo"][p.stem] = ler(p)
    for tipo, prev in fontes_prev.items():
        for d, r in prev.items():
            if d not in ver:
                continue
            ontem = ver.get(str(date.fromisoformat(d) - timedelta(days=1)))
            for hp, hv in zip(r["horas"], ver[d]["horas"]):
                if hp["potencia_mw"] is None or hv["gerada_mw"] is None or hv["restrita"] or hp["ceu"] is None:
                    continue
                pers = ontem["horas"][hv["hora"]]["gerada_mw"] if ontem else None
                linhas.append({"tipo": tipo, "data": d, "prev": hp["potencia_mw"], "obs": hv["gerada_mw"],
                               "pers": pers, "dentro": hp["p10_mw"] <= hv["gerada_mw"] <= hp["p90_mw"]})
    out = {}
    if linhas:
        df = pd.DataFrame(linhas)
        for tipo, g in df.groupby("tipo"):
            gp = g.dropna(subset=["pers"])
            out[tipo] = {"dias": int(g.data.nunique()), "horas": int(len(g)),
                         "mae_mw": nucleo._r(np.mean(np.abs(g.prev - g.obs))),
                         "mae_persistencia_mw": nucleo._r(np.mean(np.abs(gp.pers - gp.obs))) if len(gp) else None,
                         "mae_modelo_mesmas_horas_mw": nucleo._r(np.mean(np.abs(gp.prev - gp.obs))) if len(gp) else None,
                         "cobertura_faixa_pct": nucleo._r(100 * g.dentro.mean())}
    return out


def indice(agora):
    lista = lambda pasta: sorted(p.stem for p in (DADOS / pasta).glob("*.json"))  # noqa: E731
    gravar(DADOS / "indice.json", {"atualizado_em": agora.isoformat(timespec="minutes"),
                                   "emissoes": lista("previsoes"), "arquivo": lista("arquivo"),
                                   "verificado": lista("verificado"), "placar": placar()})


def clima(m, hoje):
    gravar(DADOS / "clima_tipico.json", {str(hoje + timedelta(days=k)): m.clima_tipico(hoje + timedelta(days=k))
                                         for k in range(3, 63)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arquivo", type=int, default=0, help="reconstituir os últimos N dias pelo arquivo")
    ap.add_argument("--sem-emissao", action="store_true")
    a = ap.parse_args(argv)
    agora = datetime.now(BRT)
    hoje = agora.date()
    m = nucleo.Modelo()
    passos = [("emissão", lambda: None if a.sem_emissao else emitir(m, hoje, agora)),
              ("arquivo", lambda: reconstituir(m, hoje, a.arquivo) if a.arquivo else None),
              ("verificação", lambda: verificar(hoje)), ("clima típico", lambda: clima(m, hoje))]
    falhas = []
    for nome, f in passos:
        try:
            f()
        except Exception as e:  # uma fonte fora do ar não derruba as demais
            falhas.append(f"{nome}: {e}")
            print(f"FALHA em {nome}: {e}", file=sys.stderr)
    indice(agora)
    return 1 if any(f.startswith("emissão") for f in falhas) else 0


if __name__ == "__main__":
    sys.exit(main())
