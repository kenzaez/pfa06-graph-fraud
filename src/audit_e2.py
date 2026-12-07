from pathlib import Path

import pandas as pd

from . import e2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "e2_audit"
GRILLE_FIXE = {"lr": [0.003], "hidden": [64]}
VARIANTES = [
    ("base_graine42", {}),
    ("base_graine43", {"seed": 43}),
    ("base_graine44", {"seed": 44}),
    ("voisins_K4", {"K": 4}),
    ("voisins_K16", {"K": 16}),
    ("sans_stats_contreparties", {"voisin_stats": False}),
]


def lancer(d, dossier=None, variantes=None, grille=None, params=None):
    out = Path(dossier) if dossier else OUT
    out.mkdir(parents=True, exist_ok=True)
    lignes = []
    for nom, delta in variantes or VARIANTES:
        tab, cfg = e2.evaluer(d, params={**(params or {}), **delta}, grille=grille or GRILLE_FIXE, dossier=out / nom)
        g = tab.set_index("partition")
        lignes.append({"variante": nom, "K": cfg["K"], "voisin_stats": cfg["voisin_stats"], "graine": cfg["seed"],
                       "lr": cfg["lr"], "hidden": cfg["hidden"], "epoques": cfg["epoques"],
                       "temps_fit_s": cfg["temps_fit_s"], "ap_val": g.loc["val", "ap"],
                       "ap_test": g.loc["test", "ap"], "ap_test_sans_jour31": g.loc["test_sans_jour31", "ap"],
                       "P@250": g.loc["test", "P@250"], "R@250": g.loc["test", "R@250"],
                       "taille_modele_ko": g.loc["test", "taille_modele_ko"]})
    t = pd.DataFrame(lignes)
    t.to_csv(out / "audit_e2.csv", index=False)
    return t
