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
(GPT-2 fine-tune sur de la poesie), deployee avec Docker sur un VPS.

**En ligne :** https://ia-gen.httpscaribesuite.com

![Architecture de Poemia](docs/architecture.png)

| Etape | Pipeline du cours | Poemia |
|---|---|---|
| Versions | DVC | Hugging Face Hub (modele) |
| Entrainement | scikit-learn | PyTorch + Transformers |
| Suivi | MLflow | Trainer et fiche du modele |
| Modele | `Model.pkl` | `model.safetensors` |
| API | FastAPI | FastAPI |
| CI/CD | GitHub | GitHub Actions + pytest |
| Build | Docker | Docker |
| Deploiement | AWS | VPS, nginx, Cloudflare |
| Supervision | Evidently AI | Healthcheck et journaux Docker, sans mesure de derive |

## Endpoints

| Methode | Route       | Role                                  |
|---------|-------------|---------------------------------------|
| `GET`   | `/`         | Interface web de test                 |
| `GET`   | `/health`   | Health check (`{"status": "ok"}`)     |
| `POST`  | `/generate` | Generation de texte                   |

```bash
curl -X POST https://ia-gen.httpscaribesuite.com/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "La mer au petit matin", "max_new_tokens": 70}'
```

`prompt` accepte 1 a 500 caracteres et `max_new_tokens` de 1 a 300 ; hors de
ces bornes l'API repond `422`. Une seule generation s'execute a la fois : au-dela
de 45 s d'attente l'API repond `503`. nginx limite chaque visiteur a 20
generations par minute (`429`).

## Deploiement sur le VPS

```bash
cd /opt/poemia
docker compose up -d --build
curl http://127.0.0.1:8097/health
```

- Le modele n'est ni dans l'image, ni dans le depot, ni sur le disque du
  serveur : il est telecharge depuis Hugging Face a chaque demarrage dans un
  `tmpfs`. Un redemarrage exige donc que Hugging Face soit joignable.
- `docker-compose.yml` plafonne le conteneur a 2 coeurs et 1,5 Go de memoire.
- `MODEL_DTYPE=float32` : le processeur du serveur emule `bfloat16`. Un poeme de
  70 tokens y prend 3,9 s en `float32` contre 11,5 s en `bfloat16`.
- Le vhost nginx est dans `deploy/nginx-ia-gen.conf`.

Le Space `teamya/Poemia` est en pause : les Spaces Docker exigent desormais une
offre payante.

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
- Le modele est charge par defaut en **`bfloat16`** (237 Mi au lieu de 474 Mi en float32).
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
`pull_request` vers `main`, et sur `pull_request` vers `develop` :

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
*Variables*) et vaut `teamya/Poemia` par defaut.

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
