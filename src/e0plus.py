import json
from pathlib import Path

import pandas as pd

from src import e0, graphe_causal
from src.features import prepare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "e0plus"
MODELS = ROOT / "models" / "e0plus"
SCENARIOS = ["E0plus", "E0plus_cpt"]


def preparer(df):
    return graphe_causal.ajouter(prepare(df))


def main(df=None, d=None, grille=None, scenarios=None, dossier=None, dossier_modeles=None):
    out = Path(dossier) if dossier else OUT
    mod = Path(dossier_modeles) if dossier_modeles else MODELS
    out.mkdir(parents=True, exist_ok=True)
    mod.mkdir(parents=True, exist_ok=True)
    d = d if d is not None else preparer(df)
    ancien = (e0.OUT, e0.MODELS)
    e0.OUT, e0.MODELS = out, mod
    tabs, jours, choix = [], [], {}
    try:
        for sc in scenarios or SCENARIOS:
            r = e0.evaluer(d, sc, "population_principale", grille=grille)
            choix[sc] = r["params"]
            tabs.append(r["metriques"])
            jours.append(r["par_jour"])
    finally:
        e0.OUT, e0.MODELS = ancien
    tab = pd.concat(tabs)
    first = ["modele", "scenario", "population", "partition"]
    tab = tab[first + [c for c in tab.columns if c not in first]]
    tab.to_csv(out / "resultats_e0plus.csv", index=False)
    pd.concat(jours).to_csv(out / "ap_par_jour_test_e0plus.csv", index=False)
    (out / "config_choisie_e0plus.json").write_text(json.dumps(choix, indent=2, default=float))
    return tab, choix
