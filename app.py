from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from transformers import pipeline
import ctypes
import gc
import os
import threading
import torch

# Le tier CPU Basic de HF Spaces offre 2 vCPU. La RAM n'etant plus la
# ressource critique, on utilise les deux coeurs pour reduire la latence.
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

app = FastAPI()

# Permet a une page hebergee ailleurs (interface de test) d'appeler /generate.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# bfloat16 divise par deux la taille des poids, mais il est emule, donc environ
# trois fois plus lent, sur un processeur sans instructions dediees.
MODEL_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
MODEL_DTYPE = MODEL_DTYPES[os.environ.get("MODEL_DTYPE", "bfloat16")]

generator = pipeline(
    "text-generation",
    model="LeVraiRon/POMY",
    torch_dtype=MODEL_DTYPE,
    # low_cpu_mem_usage doit passer par model_kwargs : en kwarg top-level,
    # pipeline() le transmet aussi a generate() a chaque inference, qui leve
    # "The following `model_kwargs` are not used by the model".
    model_kwargs={"low_cpu_mem_usage": True},
)
generator.model.eval()

# Le chargement alloue et libere beaucoup de blocs temporaires que glibc garde
# dans ses arenes au lieu de les rendre a l'OS. Sur un conteneur plafonne, ces
# quelques dizaines de Mo font la difference entre demarrer et se faire tuer.
def _rendre_memoire():
    """Rend a l'OS les blocs que glibc garde en reserve dans ses arenes."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


_rendre_memoire()

MAX_PROMPT_CHARS = 500
MAX_NEW_TOKENS = 300
QUEUE_TIMEOUT_SECONDS = 45

# Une generation occupe deja tous les threads alloues : les executer en
# parallele ralentirait tout le monde et multiplierait la memoire utilisee.
_generation_slot = threading.Semaphore(1)

class PromptRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    max_new_tokens: int = Field(default=70, ge=1, le=MAX_NEW_TOKENS)

@app.post("/generate")
def generate(req: PromptRequest):
    if not _generation_slot.acquire(timeout=QUEUE_TIMEOUT_SECONDS):
        raise HTTPException(status_code=503, detail="Service occupe, reessayez dans un instant.")
    try:
        # inference_mode evite toute comptabilite autograd et les buffers associes.
        with torch.inference_mode():
            result = generator(
                req.prompt,
                max_new_tokens=req.max_new_tokens,
                do_sample=True,
                temperature=0.75,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.4,
                no_repeat_ngram_size=3,
                num_return_sequences=1,
            )
    finally:
        _generation_slot.release()
    return {"generated_text": result[0]["generated_text"]}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML

INDEX_HTML = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Poemia</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; min-height: 100vh; padding: 2rem 1.25rem;
    font: 16px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
    background: #faf7f2; color: #241f1a;
    display: flex; justify-content: center;
  }
  main { width: 100%; max-width: 40rem; }
  h1 { font-size: 1.9rem; margin: 0 0 .25rem; letter-spacing: -.02em; }
  p.sub { margin: 0 0 1.75rem; color: #7a6f63; font-size: .9rem; }
  label { display: block; font-size: .8rem; text-transform: uppercase;
          letter-spacing: .06em; color: #7a6f63; margin-bottom: .4rem; }
  textarea, input {
    width: 100%; padding: .7rem .85rem; border: 1px solid #ddd2c4; border-radius: 8px;
    background: #fff; color: inherit; font: inherit; resize: vertical;
  }
  textarea:focus, input:focus { outline: 2px solid #b08968; outline-offset: -1px; border-color: #b08968; }
  .row { display: flex; gap: .75rem; align-items: flex-end; margin: 1rem 0 1.25rem; }
  .row > div { flex: 0 0 9rem; }
  button {
    flex: 1; padding: .75rem 1.25rem; border: 0; border-radius: 8px; cursor: pointer;
    background: #241f1a; color: #faf7f2; font: inherit; font-weight: 600;
  }
  button:disabled { opacity: .5; cursor: progress; }
  #out {
    margin-top: 1.5rem; padding: 1.25rem; border-radius: 10px; min-height: 5rem;
    background: #fff; border: 1px solid #e8dfd2; white-space: pre-wrap;
    font-family: ui-serif, Georgia, serif; font-size: 1.05rem; line-height: 1.8;
  }
  #out.empty, #out.err { font-family: inherit; font-size: .9rem; color: #7a6f63; }
  #out.err { color: #a33; background: #fdf4f4; border-color: #f0d8d8; }
  @media (prefers-color-scheme: dark) {
    body { background: #17140f; color: #ece5da; }
    textarea, input, #out { background: #211d17; border-color: #3a332a; }
    button { background: #ece5da; color: #17140f; }
    #out.err { background: #2a1a1a; border-color: #503636; color: #e79c9c; }
  }
</style>
</head>
<body>
<main>
  <h1>Poemia</h1>
  <p class="sub">GPT-2 fine-tune &middot; modele LeVraiRon/POMY</p>

  <label for="prompt">Debut du poeme</label>
  <textarea id="prompt" rows="3" maxlength="500">La mer au petit matin</textarea>

  <div class="row">
    <div>
      <label for="tokens">Longueur</label>
      <input id="tokens" type="number" value="70" min="10" max="300">
    </div>
    <button id="go">Generer</button>
  </div>

  <div id="out" class="empty">Le poeme genere apparaitra ici.</div>
</main>
<script>
  const go = document.getElementById('go');
  const out = document.getElementById('out');

  const MESSAGES = {
    422: 'Le début du poème doit faire 500 caractères au maximum, et la longueur être comprise entre 1 et 300.',
    429: 'Trop de demandes à la suite. Réessayez dans une minute.',
    503: 'Poemia est très sollicité. Réessayez dans un instant.'
  };
  const MESSAGE_PAR_DEFAUT = "Le poème n'a pas pu être généré. Réessayez dans quelques minutes.";
  const MESSAGE_RESEAU = 'Connexion impossible. Vérifiez votre réseau, puis réessayez.';

  function afficherErreur(message) {
    out.className = 'err';
    out.textContent = message;
  }

  async function generate() {
    const prompt = document.getElementById('prompt').value.trim();
    if (!prompt) return;
    go.disabled = true;
    out.className = 'empty';
    out.textContent = 'Generation en cours… (le premier appel peut etre lent)';
    try {
      const r = await fetch('/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: prompt,
          max_new_tokens: parseInt(document.getElementById('tokens').value, 10) || 70
        })
      });
      if (!r.ok) {
        afficherErreur(MESSAGES[r.status] || MESSAGE_PAR_DEFAUT);
        return;
      }
      const data = await r.json();
      out.className = '';
      out.textContent = data.generated_text;
    } catch (e) {
      console.error(e);
      afficherErreur(e instanceof TypeError ? MESSAGE_RESEAU : MESSAGE_PAR_DEFAUT);
    } finally {
      go.disabled = false;
    }
  }

  go.addEventListener('click', generate);
  document.getElementById('prompt').addEventListener('keydown', e => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') generate();
  });
</script>
</body>
</html>
"""
