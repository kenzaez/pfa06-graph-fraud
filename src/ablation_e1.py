import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import e0
from .features import matrice, population

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "e1"
SEEDS = [42, 43, 44]

GROUPES = {
    "dest_compteurs": ["g_dest_entrant_n", "g_dest_contreparties_dist", "g_dest_a_historique"],
    "dest_sommes": ["g_dest_entrant_somme", "g_dest_sortant_somme"],
    "dest_fenetre24": ["g_dest_entrant_n24", "g_dest_sortant_n24"],
    "dest_sortant": ["g_dest_sortant_n"],
    "dest_ecart": ["g_dest_ecart_dernier"],
    "orig": ["g_orig_sortant_n", "g_orig_sortant_somme", "g_orig_entrant_n", "g_orig_entrant_somme",
             "g_orig_sortant_n24", "g_orig_entrant_n24", "g_orig_contreparties_dist", "g_orig_ecart_dernier",
             "g_orig_a_historique"],
    "paire": ["g_paire_n"],
}
GROUPES["dest"] = [c for k, v in GROUPES.items() if k.startswith("dest") for c in v]
GROUPES["tout"] = GROUPES["dest"] + GROUPES["orig"] + GROUPES["paire"]

EXPERIENCES = [
    ("B sans graphe", []),
    ("B + un seul indicateur : beneficiaire a un historique", ["g_dest_a_historique"]),
    ("B + compteurs du beneficiaire", GROUPES["dest_compteurs"]),
    ("B + sommes du beneficiaire", GROUPES["dest_sommes"]),
    ("B + fenetre 24 steps du beneficiaire", GROUPES["dest_fenetre24"]),
    ("B + ecart depuis derniere activite du beneficiaire", GROUPES["dest_ecart"]),
    ("B + toutes les variables du beneficiaire", GROUPES["dest"]),
    ("B + variables de l'emetteur", GROUPES["orig"]),
    ("B + paire", GROUPES["paire"]),
    ("B + toutes (E1)", GROUPES["tout"]),
    ("E1 sans compteurs du beneficiaire", [c for c in GROUPES["tout"] if c not in GROUPES["dest_compteurs"]]),
    ("E1 sans variables du beneficiaire", GROUPES["orig"] + GROUPES["paire"]),
]


def lancer(d, params=None, dossier=None):
    out = Path(dossier) if dossier else OUT
    out.mkdir(parents=True, exist_ok=True)
    if params is None:
        params = json.loads((OUT / "config_choisie_e1.json").read_text())
    sub = population(d, "population_principale")
    X = matrice(sub, "E1")
    y = sub.isFraud
    tr, va, te = [(sub.partition == p).values for p in ["train", "val", "test"]]
    lignes = []
    for nom, cols in EXPERIENCES:
        base = [c for c in X.columns if not c.startswith("g_")]
        Xs = X[base + cols]
        aps = []
        for seed in SEEDS:
            Xt, yt = e0.sous_echantillonner(Xs[tr], y[tr], params["taux_cible"], seed)
            m, _ = e0.entrainer_xgb(Xt, yt, Xs[va], y[va], params["max_depth"], params["learning_rate"], 1.0)
            aps.append((average_precision_score(y[va], m.predict_proba(Xs[va])[:, 1]),
                        average_precision_score(y[te], m.predict_proba(Xs[te])[:, 1])))
        a = np.array(aps)
        lignes.append({"experience": nom, "variables_graphe": len(cols),
                       "ap_val_moyenne": a[:, 0].mean(), "ap_val_ecart": a[:, 0].std(),
                       "ap_test_moyenne": a[:, 1].mean(), "ap_test_ecart": a[:, 1].std()})
    t = pd.DataFrame(lignes)
    t.to_csv(out / "ablation_e1.csv", index=False)
    return t
