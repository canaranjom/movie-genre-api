import { cargar, probTfidf, probMiniLM, unir } from './modelo.js';

const aviso = document.getElementById('aviso');
const estado = document.getElementById('estado');
let promesa;
const modelo = () => (promesa ??= cargar().catch(e => { promesa = undefined; throw e; }));
const form = document.getElementById('form-pelicula');
const btn = document.getElementById('btn-submit');
const btnLabel = btn.querySelector('.btn-label');
const btnSpinner = btn.querySelector('.btn-spinner');
const resultados = document.getElementById('resultados');
const top3div = document.getElementById('top3');
const rankDiv = document.getElementById('ranking');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const data = {
    title: document.getElementById('title').value,
    plot:  document.getElementById('plot').value,
    year:  parseInt(document.getElementById('year').value, 10)
  };

  btn.disabled = true;
  btnLabel.textContent = 'Prediciendo';
  btnSpinner.hidden = false;

  try {
    const m = await modelo();
    const tf = probTfidf(m, data.title, data.plot, data.year);
    let p = tf;
    aviso.hidden = true;
    try {
      p = unir(m, await probMiniLM(m, data.plot), tf);
    } catch (err) {
      console.warn(err);
      aviso.textContent = 'No se pudo descargar MiniLM: este resultado usa solo TF-IDF.';
      aviso.hidden = false;
    }
    const ranking = m.meta.generos.map((genero, g) => ({ genero, probabilidad: p[g] }))
      .sort((x, y) => y.probabilidad - x.probabilidad);
    const j = { ranking, top3: ranking.slice(0, 3).map(x => x.genero) };
    estado.hidden = true;
    pintarResultado(j);
  } catch (err) {
    estado.textContent = 'Error: ' + err.message;
    estado.hidden = false;
  } finally {
    btn.disabled = false;
    btnLabel.textContent = 'Predecir géneros';
    btnSpinner.hidden = true;
  }
});

function pintarResultado(j) {
  resultados.hidden = false;
  top3div.innerHTML = '';
  j.top3.forEach(g => {
    const span = document.createElement('span');
    span.className = 'top3-item';
    span.textContent = g;
    top3div.appendChild(span);
  });

  rankDiv.innerHTML = '';
  const maxP = j.ranking[0].probabilidad || 1;
  j.ranking.forEach((item, i) => {
    const row = document.createElement('div');
    row.className = 'ranking-row' + (item.probabilidad < 0.15 ? ' muted' : '');
    const pct = (item.probabilidad * 100).toFixed(1);
    const w = Math.max(2, (item.probabilidad / maxP) * 100);
    row.innerHTML = `
      <div class="nombre">${item.genero}</div>
      <div class="bar-container"><div class="bar" style="width:0%"></div></div>
      <div class="pct">${pct}%</div>`;
    rankDiv.appendChild(row);
    // Animar la barra después de insertar
    requestAnimationFrame(() => {
      row.querySelector('.bar').style.width = w + '%';
    });
  });

  resultados.scrollIntoView({ behavior: 'smooth', block: 'start' });
}
