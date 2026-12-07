"""Confere que o núcleo reproduz as previsões D+1 de 2024 do trabalho (diferença só de arredondamento)."""
import json
import sys
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from pirapora import nucleo  # noqa: E402

DADOS = RAIZ / "tests/dados"


class Reproducao(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = nucleo.Modelo()
        om = json.loads((DADOS / "open_meteo_2024_amostra.json").read_text(encoding="utf-8"))
        cls.ghi, cls.temp = nucleo.alinhar(om["hourly"], "_previous_day1")
        cls.ref = pd.read_csv(DADOS / "lab7_previsao_d1_2024_amostra.csv", index_col=0, parse_dates=True)

    def test_gb_e_fisico(self):
        for dia in ("2024-03-20", "2024-07-24", "2024-11-14"):
            r = self.m.prever_dia(date.fromisoformat(dia), self.ghi, self.temp)
            ref = self.ref.loc[dia]
            for h in r["horas"]:
                linha = ref[ref.index.hour == h["hora"]]
                if linha.empty or h["potencia_mw"] is None:
                    continue
                self.assertAlmostEqual(h["potencia_mw"], linha.previsao_d1.iloc[0], delta=0.06, msg=f"{dia} {h}")
                self.assertAlmostEqual(h["fisico_mw"], linha.fisico_seguidor_previsao_d1.iloc[0], delta=0.06)
                self.assertLessEqual(h["p10_mw"], h["p90_mw"])

    def test_clima_tipico(self):
        c = self.m.clima_tipico(date(2024, 7, 24))
        self.assertEqual(len(c["horas"]), 24)
        self.assertLessEqual(c["diario"]["p10_mwh"], c["diario"]["p90_mwh"])


if __name__ == "__main__":
    unittest.main()
