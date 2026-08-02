---
title: Predictor de Género de Películas
emoji: 🎬
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# 🎬 Predictor de Género de Películas

API Flask con frontend propio que predice los géneros de una película a partir de su
título, año y sinopsis. Multietiqueta sobre **24 géneros**.

> La demo está alojada en un Space gratuito: si lleva días sin visitas puede tardar
> ~1 minuto en despertar.

## Modelo

Ensamble de dos ramas, con el peso aprendido sobre un holdout del 20%:

| Rama | Representación | Clasificador |
|---|---|---|
| Léxica | TF-IDF word (1-2) + char_wb (3-5) sobre `título×3 + sinopsis + década` | `OneVsRest(LogisticRegression(C=10, liblinear))` |
| Semántica | Embeddings `all-MiniLM-L6-v2` (384-dim, normalizados L2) | `OneVsRest(LogisticRegression(C=1.0))` |

Predicción final: `p = 0.3 · p_MiniLM + 0.7 · p_TF-IDF`

**AUC macro en holdout: 0.9184**

El entrenamiento completo está en `train_export.py`, que genera los artefactos de
`artifacts/`. Los datos vienen del dataset de películas del curso MIAD ML & NLP.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/` | Interfaz web con formulario |
| `POST` | `/predict` | JSON in / JSON out |
| `GET` | `/health` | Chequeo de vida |

### Ejemplo

```bash
curl -X POST https://<usuario>-movie-genre-api.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{
        "title": "The Texas Chainsaw Massacre",
        "year": 1974,
        "plot": "A group of friends traveling through Texas encounter a deranged family of cannibals."
      }'
```

```json
{
  "top3": ["Horror", "Thriller", "Mystery"],
  "ranking": [
    {"genero": "Horror", "probabilidad": 0.9123},
    {"genero": "Thriller", "probabilidad": 0.6042},
    "..."
  ]
}
```

`plot` es obligatorio; si viene vacío la API responde `400`.

## Correr en local

Con Docker (igual que en producción):

```bash
docker build -t movie-genre-api .
docker run -p 7860:7860 movie-genre-api
# http://localhost:7860
```

Sin Docker:

```bash
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py
# http://localhost:5000
```

`torch` se instala aparte a propósito: desde PyPI el paquete arrastra las dependencias
CUDA de NVIDIA y la imagen se va a ~2.5 GB sin ningún beneficio en CPU.

## Reentrenar

```bash
python train_export.py
```

Descarga el dataset, reentrena las dos ramas, busca el peso óptimo del ensamble y
reescribe `artifacts/`. Toma unos minutos en CPU.

## Stack

Flask · scikit-learn · sentence-transformers · gunicorn · Docker · Hugging Face Spaces
