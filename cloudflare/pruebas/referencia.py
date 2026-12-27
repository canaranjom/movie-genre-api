import json, sys
sys.path.insert(0,'.')
import app, pandas as pd
d=pd.read_csv('https://github.com/albahnsen/MIAD_ML_and_NLP/raw/main/datasets/dataTraining.zip',encoding='UTF-8',index_col=0).sample(30,random_state=7)
R=[{'title':str(r.title),'plot':str(r.plot),'year':int(r.year),'p':{str(g):p for g,p in app.predecir(r.title,r.plot,r.year)}} for r in d.itertuples()]
json.dump(R,open('cloudflare/pruebas/referencia.json','w'))
print(len(R),'max palabras',max(len(r['plot'].split()) for r in R))
