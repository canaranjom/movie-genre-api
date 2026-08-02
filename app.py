"""
app.py — API Flask con frontend HTML para prediccion de genero de peliculas.

Carga los artefactos generados por train_export.py y expone:
  GET  /         -> pagina web bonita con formulario
  POST /predict  -> JSON in, JSON out (lista de 24 generos con probabilidad)
  GET  /health   -> chequeo de vida
"""
import os, re, json, time
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template
from scipy.sparse import hstack
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer

ART = os.path.join(os.path.dirname(__file__), 'artifacts')

print('Cargando artefactos...')
_t0 = time.time()
vect_word    = joblib.load(f'{ART}/vect_word.joblib')
vect_char    = joblib.load(f'{ART}/vect_char.joblib')
logreg_tf    = joblib.load(f'{ART}/logreg_tfidf.joblib')
logreg_st    = joblib.load(f'{ART}/logreg_minilm.joblib')
GENEROS      = joblib.load(f'{ART}/genres.joblib')
config       = json.load(open(f'{ART}/config.json'))
W_ST         = config['w_minilm']

print(f'Cargando SentenceTransformer {config["modelo_st"]}...')
encoder = SentenceTransformer(config['modelo_st'])
print(f'Listo en {time.time() - _t0:.1f}s. AUC reportado en holdout:', config['auc_holdout'])

app = Flask(__name__)

def clean(t):
    if not isinstance(t, str): return ''
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z\s]', ' ', t.lower())).strip()

def predecir(title, plot, year):
    """Devuelve lista de tuplas (genero, probabilidad) ordenada desc."""
    # Texto enriquecido (mismo formato del entrenamiento)
    try:
        decada = f'{int(year)//10*10}s'
    except (TypeError, ValueError):
        decada = ''
    txt = (clean(title) + ' ')*3 + clean(plot) + ' ' + decada
    # Rama TF-IDF
    X = hstack([vect_word.transform([txt]), vect_char.transform([txt])]).tocsr()
    X.sort_indices()
    p_tf = logreg_tf.predict_proba(X)[0]
    # Rama MiniLM
    e = encoder.encode([plot or ''], show_progress_bar=False)
    e = normalize(e, norm='l2', axis=1)
    p_st = logreg_st.predict_proba(e)[0]
    # Ensamble
    p = W_ST * p_st + (1 - W_ST) * p_tf
    return sorted(zip(GENEROS, p.tolist()), key=lambda x: -x[1])

@app.route('/')
def home():
    return render_template('index.html', generos=GENEROS, auc=config['auc_holdout'])

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json or {}
    title = data.get('title', '')
    plot  = data.get('plot', '')
    year  = data.get('year', 2000)
    if not plot.strip():
        return jsonify({'error': 'El campo "plot" es obligatorio'}), 400
    ranking = predecir(title, plot, year)
    return jsonify({
        'ranking': [{'genero': g, 'probabilidad': round(p, 4)} for g, p in ranking],
        'top3': [g for g, _ in ranking[:3]]
    })

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'modelo': config['modelo_st'],
                    'auc_holdout': config['auc_holdout']})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
