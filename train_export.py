"""
train_export.py — Entrena el modelo ligero y exporta los artefactos para la API.

Genera embeddings de MiniLM (384-dim, ligero) + TF-IDF word+char sobre texto
enriquecido (titulo*3 + plot + decada), y entrena dos LogReg que se promedian
con un peso aprendido sobre holdout.

Salida: carpeta artifacts/ con todos los .joblib que la API carga al arrancar.
"""
import os, ast, re, json
import numpy as np, pandas as pd
import joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sentence_transformers import SentenceTransformer

SEED = 42
MODELO_ST = 'sentence-transformers/all-MiniLM-L6-v2'  # ligero: 80 MB, 384-dim
OUT = 'artifacts'
os.makedirs(OUT, exist_ok=True)

print('=== Cargando datos ===')
data = pd.read_csv('https://github.com/albahnsen/MIAD_ML_and_NLP/raw/main/datasets/dataTraining.zip',
                   encoding='UTF-8', index_col=0)
data['genres'] = data['genres'].map(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

mlb = MultiLabelBinarizer()
y = mlb.fit_transform(data['genres'])
print(f'Filas: {len(data)} | Generos: {len(mlb.classes_)}')

# Texto enriquecido (mismo del E8/E11): titulo*3 + plot + decada
def clean(t):
    if not isinstance(t, str): return ''
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z\s]', ' ', t.lower())).strip()

def build_text(df):
    ti = df['title'].fillna('').apply(clean)
    pl = df['plot'].fillna('').apply(clean)
    de = (df['year']//10*10).astype(str) + 's'
    return (ti + ' ')*3 + pl + ' ' + de

txt = build_text(data).values

print('\n=== TF-IDF word+char ===')
vw = TfidfVectorizer(max_features=60000, ngram_range=(1,2), sublinear_tf=True, min_df=2, max_df=0.95)
vc = TfidfVectorizer(analyzer='char_wb', max_features=40000, ngram_range=(3,5), sublinear_tf=True, min_df=2)
Xw = vw.fit_transform(txt); Xc = vc.fit_transform(txt)
X_tfidf = hstack([Xw, Xc]).tocsr(); X_tfidf.sort_indices()
print(f'TF-IDF shape: {X_tfidf.shape}')

print('\n=== Embeddings MiniLM (ligero, ~2 min CPU) ===')
enc = SentenceTransformer(MODELO_ST)
E = enc.encode(data['plot'].tolist(), batch_size=64, show_progress_bar=True).astype('float32')
E = normalize(E, norm='l2', axis=1)
print(f'Embeddings shape: {E.shape}')

print('\n=== Split + entrenamiento ===')
idx_tr, idx_te = train_test_split(np.arange(len(data)), test_size=0.2, random_state=SEED)

# Rama TF-IDF
Xtr_tf = X_tfidf[idx_tr]; Xtr_tf.sort_indices()
Xte_tf = X_tfidf[idx_te]; Xte_tf.sort_indices()
clf_tf = OneVsRestClassifier(LogisticRegression(C=10, max_iter=2000, solver='liblinear'))
clf_tf.fit(Xtr_tf, y[idx_tr])
p_tf = clf_tf.predict_proba(Xte_tf)
auc_tf = roc_auc_score(y[idx_te], p_tf, average='macro')
print(f'TF-IDF        AUC = {auc_tf:.4f}')

# Rama MiniLM
clf_st = OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=2000))
clf_st.fit(E[idx_tr], y[idx_tr])
p_st = clf_st.predict_proba(E[idx_te])
auc_st = roc_auc_score(y[idx_te], p_st, average='macro')
print(f'MiniLM        AUC = {auc_st:.4f}')

# Busqueda de peso optimo en el holdout
ws = np.round(np.arange(0, 1.01, 0.05), 2)
aucs = [roc_auc_score(y[idx_te], w*p_st + (1-w)*p_tf, average='macro') for w in ws]
best_w = float(ws[int(np.argmax(aucs))])
print(f'Ensamble      AUC = {max(aucs):.4f}  (w_MiniLM = {best_w})')

print('\n=== Reentrenamiento sobre TODO el train + export ===')
clf_tf_final = OneVsRestClassifier(LogisticRegression(C=10, max_iter=2000, solver='liblinear'))
clf_tf_final.fit(X_tfidf, y)
clf_st_final = OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=2000))
clf_st_final.fit(E, y)

joblib.dump(vw, f'{OUT}/vect_word.joblib')
joblib.dump(vc, f'{OUT}/vect_char.joblib')
joblib.dump(clf_tf_final, f'{OUT}/logreg_tfidf.joblib')
joblib.dump(clf_st_final, f'{OUT}/logreg_minilm.joblib')
joblib.dump(list(mlb.classes_), f'{OUT}/genres.joblib')
with open(f'{OUT}/config.json', 'w') as f:
    json.dump({'w_minilm': best_w, 'modelo_st': MODELO_ST,
               'auc_holdout': float(max(aucs))}, f, indent=2)

print(f'\nArtifacts guardados en {OUT}/')
print('Tamanos:')
for fn in os.listdir(OUT):
    sz = os.path.getsize(f'{OUT}/{fn}') / 1024
    print(f'  {fn}: {sz:.0f} KB')
