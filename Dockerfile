# Python 3.11: torch 2.1.0 no publica wheels cp312
FROM python:3.11-slim

# Hugging Face Spaces ejecuta el contenedor con UID 1000
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR $HOME/app

# torch CPU desde el indice de PyTorch, para no arrastrar las deps CUDA
RUN pip install --no-cache-dir torch==2.1.0 \
      --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Congelar MiniLM dentro de la imagen: el arranque en frio no depende de la red
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY --chown=user . .

EXPOSE 8080

# Forma shell (no exec) a proposito: hay que expandir $PORT, que Cloud Run
# inyecta en tiempo de ejecucion. `exec` deja gunicorn como PID 1 para que
# reciba las senales de apagado del contenedor.
# 1 worker: app.py carga modelo y artefactos a nivel de modulo (~500 MB RAM),
# cada worker extra los duplicaria. Los threads cubren la concurrencia de la demo.
CMD exec gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 4 \
    --timeout 120 --preload app:app
