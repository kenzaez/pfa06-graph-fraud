from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import e0

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "comparaison"
POP = "population_principale"


def charger(dossiers=None):
    r = dossiers or {"E0_B": ROOT / "reports" / "e0", "E1": ROOT / "reports" / "e1", "E2": ROOT / "reports" / "e2"}
    a = pd.read_csv(r["E0_B"] / f"predictions_B_{POP}.csv.gz")
    b = pd.read_csv(r["E1"] / f"predictions_E1_{POP}.csv.gz")
    c = pd.read_csv(r["E2"] / f"predictions_E2_{POP}.csv.gz")
    for x in (b, c):
        assert len(x) == len(a) and (a.idx.values == x.idx.values).all() and (a.y.values == x.y.values).all()
    t = a[["idx", "step", "day", "partition", "y"]].copy()
    t["E0_B"] = a.score_XGBoost.values
    t["E1"] = b.score_XGBoost.values
    t["E2"] = c.score_GraphSAGE.values
    return t


MODELES = ["E0_B", "E1", "E2"]


def ap_global(t):
    lignes = []
    for part, m in [("val", t.partition == "val"), ("test", t.partition == "test"),
                    ("test_sans_jour31", (t.partition == "test") & (t.day < 31))]:
        row = {"partition": part, "transactions": int(m.sum()), "fraudes": int(t.y[m].sum())}
        for k in MODELES:
            row[f"ap_{k}"] = average_precision_score(t.y[m], t[k][m])
        lignes.append(row)
    return pd.DataFrame(lignes)


def par_jour(t):
    lignes = []
    te = t[t.partition == "test"]
    for j, g in te.groupby("day"):
        row = {"day": int(j), "transactions": len(g), "fraudes": int(g.y.sum())}
        ok = 0 < g.y.sum() < len(g)
        for k in MODELES:
            row[f"ap_{k}"] = average_precision_score(g.y, g[k]) if ok else np.nan
        lignes.append(row)
    return pd.DataFrame(lignes)


def budgets(t):
    te = t[t.partition == "test"]
    lignes = []
    for k in MODELES:
        d = pd.DataFrame({"day": te.day.values, "y": te.y.values, "score": te[k].values}, index=te.idx.values)
        for K in e0.KS:
            r = e0.topk_par_jour(d, K)
            lignes.append({"modele": k, "K": K, "precision": r.fraudes_detectees.sum() / r.alertes.sum(),
                           "rappel": r.fraudes_detectees.sum() / max(r.fraudes_jour.sum(), 1),
                           "jours_budget_depasse": int(r.budget_depasse.sum())})
    return pd.DataFrame(lignes)


def correlation(t):
    te = t[t.partition == "test"]
    return te[MODELES].corr(method="spearman")


def main(dossiers=None):
    OUT.mkdir(parents=True, exist_ok=True)
    t = charger(dossiers)
    res = {"global": ap_global(t), "par_jour": par_jour(t), "budgets": budgets(t), "rangs": correlation(t)}
    res["global"].to_csv(OUT / "ap_E0B_E1_E2.csv", index=False)
    res["par_jour"].to_csv(OUT / "ap_par_jour_E0B_E1_E2.csv", index=False)
    res["budgets"].to_csv(OUT / "budgets_E0B_E1_E2.csv", index=False)
    res["rangs"].to_csv(OUT / "correlation_rangs_test.csv")
    return res
