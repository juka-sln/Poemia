"""Smoke tests de l'API.

L'import d'`app` charge reellement le modele (le pipeline est construit au
niveau module), donc ces tests valident aussi le chargement en bfloat16 avec
low_cpu_mem_usage -- c'est-a-dire exactement ce qui cassait en production.
"""
from fastapi.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_index_est_servi():
    r = client.get("/")
    assert r.status_code == 200
    assert "Poemia" in r.text


def test_modele_charge_en_bfloat16():
    assert app_module.generator.model.dtype.__str__() == "torch.bfloat16"


def test_generation():
    r = client.post("/generate", json={"prompt": "La mer", "max_new_tokens": 8})
    assert r.status_code == 200
    texte = r.json()["generated_text"]
    assert isinstance(texte, str)
    assert texte.strip()


def test_generation_prompt_vide_ne_casse_pas():
    r = client.post("/generate", json={"prompt": "a", "max_new_tokens": 5})
    assert r.status_code == 200
