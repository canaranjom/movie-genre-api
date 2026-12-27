"""Convierte los artefactos de scikit-learn en archivos estaticos para el navegador."""
import json, os, sys
import numpy as np, joblib
from scipy.sparse import hstack
sys.path.insert(0, '.')
A='artifacts'; O='cloudflare/public/modelo'; os.makedirs(O, exist_ok=True)
vw=joblib.load(f'{A}/vect_word.joblib'); vc=joblib.load(f'{A}/vect_char.joblib')
tf=joblib.load(f'{A}/logreg_tfidf.joblib'); st=joblib.load(f'{A}/logreg_minilm.joblib')
gen=[str(g) for g in joblib.load(f'{A}/genres.joblib')]; cfg=json.load(open(f'{A}/config.json'))
def lista(v): return [t for t,_ in sorted(v.vocabulary_.items(), key=lambda x:x[1])]
W=np.vstack([e.coef_[0] for e in tf.estimators_]); b=[float(e.intercept_[0]) for e in tf.estimators_]
esc=np.abs(W).max(1)/32767
np.round(W/esc[:,None]).astype('<i2').T.tofile(f'{O}/pesos.bin')      # fila = termino
np.concatenate([vw.idf_, vc.idf_]).astype('<f4').tofile(f'{O}/idf.bin')
json.dump({'palabras':lista(vw),'letras':lista(vc)}, open(f'{O}/vocabulario.json','w'), separators=(',',':'))
json.dump({'generos':gen,'w':cfg['w_minilm'],'auc':cfg['auc_holdout'],'escala':esc.tolist(),'sesgo':b,
  'st_pesos':[[round(float(x),6) for x in e.coef_[0]] for e in st.estimators_],
  'st_sesgo':[float(e.intercept_[0]) for e in st.estimators_]}, open(f'{O}/modelo.json','w'), separators=(',',':'))
print(vw.get_params()); print(W.shape)
for f in os.listdir(O): print(f, os.path.getsize(f'{O}/{f}')//1024,'KB')
