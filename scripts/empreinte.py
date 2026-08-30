"""Decompose la memoire consommee, etape par etape.

Repond a la question : dans les ~540 Mi mesures, qu'est-ce qui pese quoi ?
Lance en CI, le resultat va dans le resume du run.
"""
import os


def rss():
    """RSS courant du process, en Mi."""
    with open("/proc/self/status") as f:
        for ligne in f:
            if ligne.startswith("VmRSS:"):
                return int(ligne.split()[1]) // 1024
    return -1


etapes = [("Interpreteur Python seul", rss())]

import torch
etapes.append(("+ import torch", rss()))

from transformers import pipeline
etapes.append(("+ import transformers", rss()))

torch.set_num_threads(1)
generateur = pipeline(
    "text-generation",
    model="LeVraiRon/POMY",
    torch_dtype=torch.bfloat16,
    model_kwargs={"low_cpu_mem_usage": True},
)
generateur.model.eval()
etapes.append(("+ poids du modele (bfloat16)", rss()))

PARAMS = dict(
    do_sample=True, temperature=0.75, top_p=0.9, top_k=50,
    repetition_penalty=1.4, no_repeat_ngram_size=3, num_return_sequences=1,
)

for n in (70, 300):
    with torch.inference_mode():
        generateur("La mer au petit matin", max_new_tokens=n, **PARAMS)
    etapes.append((f"+ une generation de {n} tokens", rss()))

nb_params = sum(p.numel() for p in generateur.model.parameters())

lignes = [
    "### D'ou vient la memoire",
    "",
    f"Modele : {nb_params/1e6:.1f}M parametres, "
    f"soit {nb_params*2/1024**2:.0f} Mi de poids en bfloat16.",
    "",
    "| Etape | RSS | Cout de l'etape |",
    "|---|---:|---:|",
]
precedent = 0
for nom, valeur in etapes:
    lignes.append(f"| {nom} | {valeur} Mi | +{valeur - precedent} Mi |")
    precedent = valeur
lignes += ["", f"**Budget Render tier gratuit : 512 Mi.**"]

rapport = "\n".join(lignes)
print(rapport)
if os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
        f.write(rapport + "\n")
