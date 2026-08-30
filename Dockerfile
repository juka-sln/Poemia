FROM python:3.10-slim

WORKDIR /app

# Limite le nombre d'arenes glibc et de threads BLAS/OpenMP. Chaque thread
# reserve son propre pool memoire : sur un conteneur a 512 Mi, ces trois
# variables font economiser plusieurs dizaines de Mo de RSS.
ENV MALLOC_ARENA_MAX=1 \
    MALLOC_TRIM_THRESHOLD_=0 \
    MALLOC_MMAP_THRESHOLD_=131072 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Forme shell obligatoire : Render assigne le port via $PORT et ignore EXPOSE.
# En forme exec la variable ne serait pas substituee et aucun port ne s'ouvrirait.
CMD uvicorn app:app --host 0.0.0.0 --port $PORT
