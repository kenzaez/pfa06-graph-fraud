import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import e2

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs" / "e2_budget.json").read_text())
OUT = ROOT / "reports" / "e2_budgets"


def executer(d, variantes=None, graines=None, dossier=None, grille=None):
    out = Path(dossier) if dossier else OUT
    lignes = []
    for nom in variantes or CFG["variantes"]:
        for g in graines or CFG["graines"]:
            sous = out / f"{nom}_seed{g}"
            params = {**CFG["variantes"][nom], "seed": g}
            tab, cfg = e2.evaluer(d, "population_principale", params, grille or CFG["grille"], dossier=sous)
            ap = {r.partition: float(r.ap) for r in tab.itertuples()}
            lignes.append({"variante": nom, "graine": g, "ap_val": ap["val"], "ap_test": ap["test"],
                           "ap_test_sans_j31": ap["test_sans_jour31"], "lr": cfg["lr"], "hidden": cfg["hidden"],
                           "epoques": cfg["epoques"], "temps_fit_s": cfg["temps_fit_s"]})
    r = pd.DataFrame(lignes)
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "budgets_e2_runs.csv", index=False)
    return r


def resume(r):
    g = r.groupby("variante").agg(n=("graine", "count"), val_moy=("ap_val", "mean"), val_ecart=("ap_val", "std"),
                                  test_moy=("ap_test", "mean"), test_ecart=("ap_test", "std"),
                                  test_min=("ap_test", "min"), test_max=("ap_test", "max")).reset_index()
    return g


def choix_valide(r):
    m = r.groupby("variante").ap_val.mean()
    return str(m.idxmax())


def predictions_variante(variante, graine, dossier=None):
    out = Path(dossier) if dossier else OUT
    return pd.read_csv(out / f"{variante}_seed{graine}" / "predictions_E2_population_principale.csv.gz")
