// Mismo modelo de app.py (TF-IDF + MiniLM + regresion logistica), en el navegador.
const LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2';
const sigmoide = x => 1 / (1 + Math.exp(-x));
export const limpiar = t => (t || '').toLowerCase().replace(/[^a-z\s]/g, ' ').replace(/\s+/g, ' ').trim();

export function preparar({ vocab, idf, pesos, meta }) {
  const mapa = l => new Map(l.map((t, i) => [t, i]));
  return { palabras: mapa(vocab.palabras), letras: mapa(vocab.letras), base: vocab.palabras.length, idf, pesos, meta };
}

export async function cargar(ruta = 'modelo/') {
  const pedir = async (f, tipo) => {
    const r = await fetch(ruta + f);
    if (!r.ok) throw new Error('No se pudo cargar el modelo');
    return r[tipo]();
  };
  const [vocab, idf, pesos, meta] = await Promise.all([
    pedir('vocabulario.json', 'json'), pedir('idf.bin', 'arrayBuffer'),
    pedir('pesos.bin', 'arrayBuffer'), pedir('modelo.json', 'json')]);
  return preparar({ vocab, idf: new Float32Array(idf), pesos: new Int16Array(pesos), meta });
}

function vector(terminos, mapa, desde, idf) {
  const n = new Map();
  for (const t of terminos) { const i = mapa.get(t); if (i !== undefined) n.set(i, (n.get(i) || 0) + 1); }
  let norma = 0; const v = [];
  for (const [i, c] of n) { const x = (1 + Math.log(c)) * idf[desde + i]; v.push([desde + i, x]); norma += x * x; }
  norma = Math.sqrt(norma) || 1;
  return v.map(([i, x]) => [i, x / norma]);
}

export function terminosPalabra(txt) {
  const t = txt.toLowerCase().match(/[a-z0-9_]{2,}/g) || [];
  return t.concat(t.slice(1).map((x, i) => t[i] + ' ' + x));
}

export function terminosLetras(txt) {
  const r = [];
  for (const p of txt.toLowerCase().split(/\s+/).filter(Boolean)) {
    const w = ` ${p} `;
    for (let n = 3; n <= 5; n++) {
      r.push(w.slice(0, n));
      let i = 0;
      while (i + n < w.length) { i++; r.push(w.slice(i, i + n)); }
      if (i === 0) break;             // palabra corta: scikit-learn la cuenta una sola vez
    }
  }
  return r;
}

export function probTfidf(m, titulo, sinopsis, anio) {
  const decada = Number.isFinite(anio) ? `${Math.floor(anio / 10) * 10}s` : '';
  const txt = (limpiar(titulo) + ' ').repeat(3) + limpiar(sinopsis) + ' ' + decada;
  const v = vector(terminosPalabra(txt), m.palabras, 0, m.idf)
    .concat(vector(terminosLetras(txt), m.letras, m.base, m.idf));
  const G = m.meta.generos.length;
  return m.meta.generos.map((_, g) => {
    let s = 0; for (const [i, x] of v) s += x * m.pesos[i * G + g];
    return sigmoide(s * m.meta.escala[g] + m.meta.sesgo[g]);
  });
}

let encoder;
export function cargarEncoder() {
  encoder ??= (async () => {
    const { AutoTokenizer, AutoModel } = await import(LIB);
    const id = 'Xenova/all-MiniLM-L6-v2';
    const [tok, red] = await Promise.all([AutoTokenizer.from_pretrained(id), AutoModel.from_pretrained(id, { dtype: 'q8' })]);
    return { tok, red };
  })().catch(e => { encoder = undefined; throw e; });
  return encoder;
}

export async function probMiniLM(m, sinopsis) {
  const { tok, red } = await cargarEncoder();
  const ent = await tok(sinopsis, { truncation: true, max_length: 256 });   // mismo limite que en Python
  const { last_hidden_state: h } = await red(ent);
  const [, T, D] = h.dims, e = new Float64Array(D);
  for (let t = 0; t < T; t++) for (let d = 0; d < D; d++) e[d] += h.data[t * D + d];
  const norma = Math.hypot(...e) || 1;
  return m.meta.st_pesos.map((w, g) => sigmoide(w.reduce((s, x, d) => s + x * e[d] / norma, m.meta.st_sesgo[g])));
}

export const unir = (m, st, tf) => tf.map((p, g) => m.meta.w * st[g] + (1 - m.meta.w) * p);
