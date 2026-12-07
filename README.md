# Previsão de geração solar — Conj. Pirapora 2

Site: **https://piratebrail.github.io/pirapora-previsao/**

Demonstração pública do modelo do trabalho de Laboratório Integrado VII (ENGC55/UFBA), feito por
Danilo Figueiredo, Henrique Azoubel e Mateus Bastos. O modelo converte clima em potência horária da
usina fotovoltaica Conj. Pirapora 2 (ONS `CJU_MGCPIR`) e foi congelado em 14/11/2026. Aqui nada é
retreinado: `modelo/gradient_boosting.joblib` é conferido por SHA-256 a cada execução.

## O que roda todo dia

`.github/workflows/diario.yml` executa `scripts/gerar.py` e faz commit de `docs/dados/`:

1. **Emissão**: busca a previsão ECMWF IFS 0,25° no Open-Meteo e grava D+1 e D+2 em
   `docs/dados/previsoes/AAAA-MM-DD.json`. Uma emissão nunca é reescrita, então o histórico do Git
   prova que a previsão existia antes da geração.
2. **Arquivo**: reconstitui os últimos dias com a Previous Runs API (previsão feita 24 h antes).
3. **Verificação**: baixa a geração horária e as restrições (corte) publicadas pelo ONS.
4. **Clima típico** para os próximos dois meses e **placar** acumulado contra a persistência.

> **Importante: a geração diária depende do agendamento do GitHub Actions.** O cron está em
> `diario.yml` (06:15 de Brasília). O GitHub desativa agendamentos de repositórios sem atividade
> há 60 dias. Se o site parar de atualizar, reative em *Actions → previsao-diaria → Enable workflow*
> e rode *Run workflow*. Para mudar o horário, edite a linha `cron`.

## Rodar localmente

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests -v        # reproduz as previsões de 2024 do trabalho
python scripts/gerar.py --arquivo 30
python -m http.server -d docs 8000             # abrir http://localhost:8000
```

`scripts/exportar_resultados.py` gerou `docs/dados/resultados.json` uma vez, a partir do repositório
do trabalho (privado), sem dados do INMET.

## Fontes e licenças

- Código: MIT (ver `LICENSE`).
- Geração e restrições: ONS, dados abertos, CC BY.
- Previsões meteorológicas: [Weather data by Open-Meteo.com](https://open-meteo.com/), CC BY 4.0, modelo ECMWF IFS.
- O treino usou medições do INMET (estação A545, Pirapora), que não são redistribuídas aqui.
