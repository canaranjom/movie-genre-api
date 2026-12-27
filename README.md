# 🎬 Predictor de Género de Películas

API Flask con frontend propio que predice los géneros de una película a partir de su
título, año y sinopsis. Multietiqueta sobre **24 géneros**.

🔗 **Demo:** https://generos-de-peliculas.canaranjom.workers.dev
📦 **Repo:** https://github.com/canaranjom/movie-genre-api

> La demo corre en el navegador, con archivos estáticos en Cloudflare: ver [`cloudflare/`](cloudflare/).
> La primera predicción descarga unos 30 MB. La API en Flask de este repositorio se puede correr en local
> o desplegar en Cloud Run.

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
curl -X POST http://localhost:8080/predict \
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
docker run -p 8080:8080 movie-genre-api
# http://localhost:8080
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

## Desplegar la API en Cloud Run (opcional)

```bash
gcloud run deploy movie-genre-api \
  --source . \
  --region us-central1 \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 2 \
  --concurrency 8 \
  --timeout 300 \
  --allow-unauthenticated
```

Requiere un proyecto con facturación activa. `--min-instances 0` es lo que mantiene el costo dentro del free tier: sin tráfico no hay
instancias corriendo. El precio es un arranque en frío de ~15 s. `--max-instances 2` es un
tope de seguridad para que un pico de tráfico no genere factura.

## Stack

Flask · scikit-learn · sentence-transformers · gunicorn · Docker · Google Cloud Run · Cloudflare
