FROM python:3.10-slim

# Hugging Face Spaces execute le conteneur avec l'UID 1000. Creer cet
# utilisateur avant tout COPY evite les problemes de permissions.
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    MALLOC_ARENA_MAX=2 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR $HOME/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# Forme shell obligatoire pour que la variable soit interpolee au demarrage.
# HF Spaces sert le port declare par app_port (7860) ; Render injectait $PORT.
# Le defaut couvre les deux cas.
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}
