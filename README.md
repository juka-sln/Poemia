---
title: Poemia
emoji: 🌊
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Poemia

API FastAPI servant le modele [`LeVraiRon/POMY`](https://huggingface.co/LeVraiRon/POMY)
(GPT-2 fine-tune sur de la poesie), deployee sur Hugging Face Spaces.

**En ligne :** https://huggingface.co/spaces/juka-sln/Poemia

## Endpoints

| Methode | Route       | Role                                  |
|---------|-------------|---------------------------------------|
| `GET`   | `/`         | Interface web de test                 |
| `GET`   | `/health`   | Health check (`{"status": "ok"}`)     |
| `POST`  | `/generate` | Generation de texte                   |

```bash
curl -X POST https://juka-sln-poemia.hf.space/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "La mer au petit matin", "max_new_tokens": 70}'
```

## Contraintes de deploiement

- `requirements.txt` installe **torch CPU** via `--extra-index-url`. Sans cela
  pip tire la build CUDA et ses dizaines de paquets `nvidia-*`, ce qui fait
  exploser la taille de l'image pour rien : l'inference est en CPU.
- Le `CMD` du Dockerfile est en **forme shell** pour que `${PORT:-7860}` soit
  interpole au demarrage. HF Spaces sert le port declare par `app_port` dans
  l'en-tete YAML de ce README ; le defaut a 7860 les fait coincider.
- Le conteneur tourne sous l'**UID 1000** sur HF Spaces : l'utilisateur `user`
  est cree avant tout `COPY`, et `HF_HOME` pointe dans son repertoire pour que
  le cache du modele soit accessible en ecriture.
- Le modele est charge en **`bfloat16`** (237 Mi au lieu de 474 Mi en float32).
  `float16` occupe autant mais le support CPU de `Half` est incomplet dans
  PyTorch : la generation leve `addmm_impl_cpu_ not implemented for 'Half'`.
  `accelerate` est requis par `low_cpu_mem_usage=True`, et ce dernier doit
  passer par `model_kwargs` sous peine d'etre transmis a `generate()`.

## Empreinte memoire

Decomposition mesuree en CI (RSS apres chaque etape) :

| Etape | RSS cumule | Cout |
|---|---:|---:|
| Interpreteur Python seul | 7 Mi | +7 Mi |
| `import torch` | 213 Mi | +206 Mi |
| `import transformers` | 320 Mi | +107 Mi |
| Poids du modele (bfloat16) | 612 Mi | +292 Mi |
| Generation de 70 tokens | 634 Mi | +22 Mi |
| Generation de 300 tokens | 645 Mi | +11 Mi |

Le modele compte 124,2M parametres, soit 237 Mi de poids en bfloat16.

Ces chiffres expliquent l'abandon du tier gratuit Render (512 Mi) : les deux
postes principaux -- le runtime `torch` + `transformers` d'un cote, les poids
de l'autre -- pesent chacun environ la moitie du budget. Meme avec un modele
de taille nulle il ne restait que 192 Mi, alors que le modele en reclame 292.
Aucune optimisation ne comble un tel ecart ; les reglages d'allocateur
essayes n'avaient rendu que 11 Mi.

Le tier CPU Basic de HF Spaces offre 16 Go, soit une marge d'un facteur 25.

## CI/CD

Le workflow `.github/workflows/ci-cd.yml` se declenche sur `push` et
`pull_request` vers `main` :

1. **`tests`** — installe les dependances, verifie qu'**aucun paquet `nvidia-*`**
   n'est present, lance `pytest`, puis publie la decomposition de l'empreinte
   memoire dans le resume du run. Les tests importent `app`, ce qui charge
   reellement le modele et valide le couple `bfloat16` / `low_cpu_mem_usage`.
2. **`image`** — build l'image Docker, la demarre avec un port dynamique et
   appelle `/health` puis `/generate`. Valide la forme shell du `CMD` et le
   fonctionnement bout en bout avant tout deploiement.
3. **`deploy`** — sur `main` uniquement, apres succes des deux precedents :
   pousse le depot vers le Space Hugging Face, puis attend que le Space
   repasse a l'etat `RUNNING`.

### Configuration requise

Un seul secret cote GitHub : **Settings → Secrets and variables → Actions**,
secret `HF_TOKEN` contenant un token Hugging Face avec le droit **write**.

La cible du deploiement est lue dans la variable `HF_SPACE` (meme page, onglet
*Variables*) et vaut `juka-sln/Poemia` par defaut.

Sans le secret, la CI reste verte et le job `deploy` emet un avertissement.

### Variable d'environnement optionnelle

`HF_TOKEN` — le modele `LeVraiRon/POMY` etant public, le Space n'a **pas
besoin** de token pour le telecharger. Le token n'est necessaire qu'a la CI,
pour pousser vers le Space. A definir dans les secrets GitHub, jamais dans
le depot.

## Developpement local

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -v tests/
PORT=8000 uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}
```
