const J = p => fetch("dados/" + p + "?v=" + Date.now()).then(r => r.ok ? r.json() : null);
const H = [...Array(24).keys()].map(h => h + "h");
const fmt = (v, n = 0) => v == null ? "—" : v.toLocaleString("pt-BR", { maximumFractionDigits: n, minimumFractionDigits: n });
const br = d => d.split("-").reverse().join("/");
const graf = {};
function desenhar(id, cfg) { if (graf[id]) graf[id].destroy(); graf[id] = new Chart(document.getElementById(id), cfg); }
const faixa = (p10, p90, cor) => [
  { label: "p90", data: p90, borderWidth: 0, pointRadius: 0, fill: "+1", backgroundColor: cor },
  { label: "p10", data: p10, borderWidth: 0, pointRadius: 0, fill: false }];
const semLegFaixa = { labels: { filter: i => !["p10", "p90"].includes(i.text) } };

function mostrarEmissao(e) {
  const d = e.dias["D+1"], d2 = e.dias["D+2"], hs = d.horas;
  document.getElementById("cartoes").innerHTML = [
    [fmt(d.diario.energia_mwh), `MWh previstos para ${br(d.data)}`],
    [`${fmt(d.diario.p10_mwh)} – ${fmt(d.diario.p90_mwh)}`, "faixa p10–p90 (MWh)"],
    [fmt(Math.max(...hs.map(h => h.potencia_mw || 0)), 1), "MW no pico previsto"],
    [fmt(d2.diario.energia_mwh), `MWh para ${br(d2.data)} (D+2)`],
  ].map(([a, b]) => `<div class="cartao"><b>${a}</b><span>${b}</span></div>`).join("");
  desenhar("g_amanha", { type: "line", data: { labels: H, datasets: [
    { label: "Gradient Boosting (MW)", data: hs.map(h => h.potencia_mw), borderColor: "#d9822b", borderWidth: 2.5, pointRadius: 0 },
    { label: "Físico com seguidor (MW)", data: hs.map(h => h.fisico_mw), borderColor: "#4a6fa5", borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0 },
    ...faixa(hs.map(h => h.p10_mw), hs.map(h => h.p90_mw), "rgba(217,130,43,.18)")] },
    options: { plugins: { legend: semLegFaixa }, scales: { y: { beginAtZero: true, title: { display: true, text: "MW" } } } } });
}

function mostrarDia(prev, ver, tipo) {
  const v = ver ? ver.horas : [];
  desenhar("g_verif", { data: { labels: H, datasets: [
    { type: "bar", label: "Geração ONS (MW)", data: v.map(h => h.gerada_mw),
      backgroundColor: v.map(h => h.restrita ? "rgba(200,60,60,.65)" : "rgba(120,125,135,.45)") },
    { type: "line", label: `Previsto D+1 — ${tipo} (MW)`, data: prev.horas.map(h => h.potencia_mw), borderColor: "#d9822b", borderWidth: 2.5, pointRadius: 0 },
    ...faixa(prev.horas.map(h => h.p10_mw), prev.horas.map(h => h.p90_mw), "rgba(217,130,43,.15)").map(x => ({ type: "line", ...x }))] },
    options: { plugins: { legend: semLegFaixa }, scales: { y: { beginAtZero: true } } } });
}

function placar(p) {
  const nomes = { emissao_diaria: "Emissões ao vivo", arquivo: "Arquivo (reconstituído)" };
  const linhas = Object.entries(p).map(([k, s]) =>
    `<tr><td>${nomes[k] || k}</td><td>${s.dias}</td><td>${s.horas}</td><td>${fmt(s.mae_modelo_mesmas_horas_mw ?? s.mae_mw, 1)}</td><td>${fmt(s.mae_persistencia_mw, 1)}</td><td>${fmt(s.cobertura_faixa_pct, 0)}%</td></tr>`);
  document.getElementById("placar").innerHTML = linhas.length ? `<h3>Placar acumulado (horas diurnas sem corte)</h3>
    <table><tr><th></th><th>dias</th><th>horas</th><th>MAE modelo (MW)</th><th>MAE persistência (MW)</th><th>na faixa p10–p90</th></tr>${linhas.join("")}</table>` : "";
}

function resultados(r) {
  const alvo = [["Persistência", "D+1"], ["Clima típico (p50)", "—"], ["Modelo físico (seguidor)", "D+1"], ["Gradient Boosting", "D+1"]];
  const pega = (ano, m, h) => (r[ano].metricas_horarias.find(x => x.modelo === m && x.horizonte === h && !String(x.modo).startsWith("estimativa")) || {});
  const rows = alvo.map(([m, h]) => `<tr><td>${m}${h === "D+1" ? " (véspera)" : ""}</td><td>${fmt(pega("2025", m, h).mae_mw_2024, 1)}</td><td>${fmt(pega("2025", m, h).mae_mw, 1)}</td><td>${fmt(pega("2026", m, h).mae_mw, 1)}</td></tr>`);
  document.getElementById("tab_metricas").innerHTML = `<table><tr><th>Modelo</th><th>validação 2024</th><th>teste 2025</th><th>teste 2026</th></tr>${rows.join("")}</table>`;
  const e = r["2025"].energia_diaria;
  desenhar("g_teste", { type: "line", data: { labels: e.data.map(br), datasets: [
    { label: "Medida (MWh)", data: e.observado, borderColor: "#555", borderWidth: 1, pointRadius: 0 },
    { label: "Prevista na véspera (MWh)", data: e.previsao_d1, borderColor: "#d9822b", borderWidth: 1, pointRadius: 0 }] },
    options: { scales: { x: { ticks: { maxTicksLimit: 12 } } } } });
}

(async () => {
  const idx = await J("indice.json");
  if (!idx) return;
  document.getElementById("atualizado").textContent = "Última atualização: " + new Date(idx.atualizado_em).toLocaleString("pt-BR");
  const sel = document.getElementById("sel_emissao");
  sel.innerHTML = idx.emissoes.slice().reverse().map(d => `<option>${d}</option>`).join("");
  sel.onchange = async () => mostrarEmissao(await J(`previsoes/${sel.value}.json`));
  if (idx.emissoes.length) sel.onchange();

  // dias verificados: prefere a emissão ao vivo; senão, o arquivo
  const ao_vivo = {};
  await Promise.all(idx.emissoes.map(async d => { const e = await J(`previsoes/${d}.json`); ao_vivo[e.dias["D+1"].data] = e.dias["D+1"]; }));
  const dias = idx.verificado.filter(d => ao_vivo[d] || idx.arquivo.includes(d)).reverse();
  const sd = document.getElementById("sel_dia");
  sd.innerHTML = dias.map(d => `<option value="${d}">${br(d)} ${ao_vivo[d] ? "(ao vivo)" : "(arquivo)"}</option>`).join("");
  sd.onchange = async () => {
    const d = sd.value, ver = await J(`verificado/${d}.json`);
    mostrarDia(ao_vivo[d] || await J(`arquivo/${d}.json`), ver, ao_vivo[d] ? "ao vivo" : "arquivo");
  };
  if (dias.length) sd.onchange();
  placar(idx.placar || {});

  const c = await J("clima_tipico.json");
  if (c) {
    const ds = Object.keys(c);
    desenhar("g_clima", { type: "line", data: { labels: ds.map(br), datasets: [
      { label: "Mediana (MWh/dia)", data: ds.map(d => c[d].diario.p50_mwh), borderColor: "#4a6fa5", pointRadius: 0 },
      ...faixa(ds.map(d => c[d].diario.p10_mwh), ds.map(d => c[d].diario.p90_mwh), "rgba(74,111,165,.18)")] },
      options: { plugins: { legend: semLegFaixa }, scales: { y: { beginAtZero: true } } } });
  }
  const r = await J("resultados.json");
  if (r) resultados(r);
})();
