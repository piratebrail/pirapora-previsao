"""Exporta, uma vez, os resultados do trabalho (Lab7) para docs/dados/resultados.json.

Roda só na máquina que tem o repositório do trabalho (privado). Não leva nada medido pelo INMET:
as colunas do modo estimativa ficam de fora; métricas agregadas entram como números.
Uso: python scripts/exportar_resultados.py C:/Users/.../Lab7
"""
import json
import sys
from pathlib import Path

import pandas as pd

lab7 = Path(sys.argv[1]) / "resultados/final"
saida = Path(__file__).resolve().parents[1] / "docs/dados/resultados.json"


def tabela(p):
    return json.loads(pd.read_csv(p).to_json(orient="records", force_ascii=False))


out = {}
for ano in (2025, 2026):
    t = lab7 / f"teste_{ano}"
    p = pd.read_csv(t / f"previsoes_{ano}.csv", index_col=0, parse_dates=True)
    cols = ["observado", "previsao_d1", "persistencia_d1", "clima_tipico_p50"]
    d = p[cols].resample("D").sum(min_count=1).dropna(subset=["observado", "previsao_d1"]).round(1)
    out[str(ano)] = {
        "metricas_horarias": tabela(t / "metricas_horarias.csv"),
        "metricas_diarias": tabela(t / "metricas_diarias.csv"),
        "erro_diario_por_mes": tabela(t / "erro_diario_por_mes.csv"),
        "cobertura_faixas": tabela(t / "cobertura_faixas.csv"),
        "corte_por_mes_gwh": tabela(t / "corte_por_mes_gwh.csv"),
        "energia_diaria": {"data": d.index.strftime("%Y-%m-%d").tolist(),
                           **{c: d[c].tolist() for c in cols}},
    }
out["corte_ons_por_periodo"] = tabela(lab7 / "corte_ons/corte_por_periodo.csv")
saida.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(saida, saida.stat().st_size // 1024, "KB")
