# Versión para Cloudflare (sin servidor)

El mismo modelo de `app.py`, corriendo en el navegador con archivos estáticos.
Demo: https://generos-de-peliculas.canaranjom.workers.dev

- `exportar.py`: convierte `artifacts/` en los archivos de `public/modelo/`.
- `public/`: la página. MiniLM (cuantizado) se descarga de Hugging Face y la librería, de jsDelivr.
- `pruebas/`: `referencia.py` genera predicciones con `app.py` y `comparar.py` las compara con la versión web.
  En 30 películas del conjunto de entrenamiento: mismo género principal en 30 y mismos tres primeros en 29.

Desde la raíz del repositorio: `python cloudflare/exportar.py`. Para publicar: `cd cloudflare && npx wrangler deploy`.
