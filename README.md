# Poemia

API FastAPI servant le modele [`LeVraiRon/POMY`](https://huggingface.co/LeVraiRon/POMY)
(GPT-2 fine-tune sur de la poesie), deployee sur Render.

**En ligne :** https://poemia.onrender.com

## Endpoints

| Methode | Route       | Role                                  |
|---------|-------------|---------------------------------------|
| `GET`   | `/`         | Interface web de test                 |
| `GET`   | `/health`   | Health check (`{"status": "ok"}`)     |
| `POST`  | `/generate` | Generation de texte                   |

```bash
curl -X POST https://poemia.onrender.com/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "La mer au petit matin", "max_new_tokens": 70}'
```

## Contraintes de deploiement

Render (tier gratuit) impose **512 Mi de RAM** et assigne le port via la
variable `$PORT`. Trois choix en decoulent, a ne pas defaire :

- `requirements.txt` installe **torch CPU** via `--extra-index-url`. Sans cela
  pip tire la build CUDA et ses dizaines de paquets `nvidia-*`, ce qui fait
  exploser l'image et la memoire.
- Le `CMD` du Dockerfile est en **forme shell** pour que `$PORT` soit interpole
  au demarrage. En forme exec (`CMD ["uvicorn", ...]`) la variable n'est pas
  substituee, aucun port n'est ouvert et Render echoue sur
  `No open ports detected`.
- Le modele est charge en **`bfloat16`** (~250 Mo au lieu de ~500 Mo en float32).
  `float16` tient la meme place mais le support CPU de `Half` est incomplet dans
  PyTorch : la generation leve `addmm_impl_cpu_ not implemented for 'Half'`.
  `accelerate` est requis par `low_cpu_mem_usage=True`.

## Empreinte memoire mesuree

Mesure faite en CI sur un conteneur sans contrainte, apres un appel a
`/generate` :

| Mesure | Valeur |
|---|---|
| Pic cgroup `memory.peak` | 1055 Mi |
| **Memoire anonyme** (`memory.stat`) | **544 Mi** |
| Budget Render tier gratuit | 512 Mi |

Le pic cgroup inclut le page cache -- les fichiers du modele lus depuis le
disque -- qui est reclaimable et ne represente donc pas un besoin reel. La
metrique qui compte est la **memoire anonyme : 544 Mi**, soit seulement
32 Mi au-dessus du budget.

L'ecart est faible, d'ou les optimisations en place : `bfloat16`,
`low_cpu_mem_usage`, `MALLOC_ARENA_MAX=2`, mono-thread BLAS/OpenMP,
`uvicorn` sans les extras `[standard]`, `torch.inference_mode()` a
l'inference, et un `malloc_trim(0)` apres chargement pour rendre a l'OS les
blocs temporaires que glibc conserve dans ses arenes.

Si malgre cela le job `image` reste rouge, les pistes sont :

- **Hugging Face Spaces** : tier gratuit nettement plus genereux en RAM, le
  modele y est deja heberge et ce code Docker y tourne tel quel.
- **ONNX Runtime + quantification int8** : poids ~125 Mo et runtime bien plus
  leger que PyTorch. Demande de reecrire le chargement et d'exporter le modele.
- **Plan Render payant** : verifier la RAM du plan vise, un plan a 512 Mi ne
  changerait rien.

## CI/CD

Le workflow `.github/workflows/ci-cd.yml` se declenche sur `push` et
`pull_request` vers `main` :

1. **`tests`** — installe les dependances, verifie qu'**aucun paquet `nvidia-*`**
   n'est present, puis lance `pytest`. Les tests importent `app`, ce qui charge
   reellement le modele et valide le couple `bfloat16` / `low_cpu_mem_usage`.
2. **`image`** — build l'image Docker et la demarre **avec `--memory=512m` et un
   `$PORT` dynamique**, c'est-a-dire dans les conditions exactes de Render, puis
   appelle `/health` et `/generate`. Un OOM ou un port non ouvert fait echouer
   la CI avant le deploiement.
3. **`deploy`** — sur `main` uniquement, apres succes des deux precedents :
   declenche Render puis attend un `200` sur `/health`.

### Configuration requise

Pour que la CI controle reellement le deploiement :

1. Render → service → **Settings → Build & Deploy → Auto-Deploy : Off**
   (sinon Render deploie a chaque push sans attendre les tests).
2. Render → **Settings → Deploy Hook**, copier l'URL.
3. GitHub → **Settings → Secrets and variables → Actions → New repository secret**
   nomme `RENDER_DEPLOY_HOOK_URL`, coller l'URL.

Sans ce secret la CI reste verte, le job `deploy` emet un avertissement et le
deploiement continue d'etre pilote par l'auto-deploy Render.

### Variable d'environnement optionnelle

`HF_TOKEN` — le modele est public, le token n'est donc **pas requis**. Il ne
sert qu'a relever la limite de debit anonyme du Hub. A definir dans
Render → Environment, jamais dans le depot.

## Developpement local

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -v tests/
PORT=8000 uvicorn app:app --host 0.0.0.0 --port $PORT
```
