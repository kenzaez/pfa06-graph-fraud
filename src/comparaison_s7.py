from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import e0

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "s7"
POP = "population_principale"

SOURCES = {
    "E0_B": ("e0", f"predictions_B_{POP}.csv.gz", "score_XGBoost"),
    "E0plus": ("e0plus", f"predictions_E0plus_{POP}.csv.gz", "score_XGBoost"),
    "E0plus_cpt": ("e0plus", f"predictions_E0plus_cpt_{POP}.csv.gz", "score_XGBoost"),
    "E1": ("e1", f"predictions_E1_{POP}.csv.gz", "score_XGBoost"),
    "E2": ("e2", f"predictions_E2_{POP}.csv.gz", "score_GraphSAGE"),
}


def charger(modeles, racine=None, sources=None):
    racine = Path(racine) if racine else ROOT / "reports"
    sources = sources or SOURCES
    base = None
    for m in modeles:
        dossier, fichier, col = sources[m]
        p = pd.read_csv(racine / dossier / fichier)
        if base is None:
            base = p[["idx", "step", "day", "partition", "y"]].copy()
        assert len(p) == len(base) and (p.idx.values == base.idx.values).all() and (p.y.values == base.y.values).all(), m
        base[m] = p[col].values
    return base


def ap_global(t, modeles):
    lignes = []
    for part, m in [("val", t.partition == "val"), ("test", t.partition == "test"),
                    ("test_sans_jour31", (t.partition == "test") & (t.day < 31))]:
        row = {"partition": part, "transactions": int(m.sum()), "fraudes": int(t.y[m].sum())}
        for k in modeles:
            row[f"ap_{k}"] = average_precision_score(t.y[m], t[k][m])
        lignes.append(row)
    return pd.DataFrame(lignes)


def par_jour(t, modeles):
    lignes = []
    for j, g in t[t.partition == "test"].groupby("day"):
        row = {"day": int(j), "transactions": len(g), "fraudes": int(g.y.sum())}
        ok = 0 < g.y.sum() < len(g)
        for k in modeles:
            row[f"ap_{k}"] = average_precision_score(g.y, g[k]) if ok else np.nan
        lignes.append(row)
    return pd.DataFrame(lignes)


def budgets(t, modeles):
    te = t[t.partition == "test"]
    lignes = []
    for k in modeles:
        d = pd.DataFrame({"day": te.day.values, "y": te.y.values, "score": te[k].values}, index=te.idx.values)
        for K in e0.KS:
            r = e0.topk_par_jour(d, K)
            lignes.append({"modele": k, "K": K, "precision": r.fraudes_detectees.sum() / r.alertes.sum(),
                           "rappel": r.fraudes_detectees.sum() / max(r.fraudes_jour.sum(), 1),
                           "jours_budget_depasse": int(r.budget_depasse.sum())})
    return pd.DataFrame(lignes)


def ecarts_par_jour(pj, a, b):
    g = pj[pj[f"ap_{a}"].notna()].copy()
    g["ecart"] = g[f"ap_{b}"] - g[f"ap_{a}"]
    g["jours_utiles"] = len(g[g.day < 31])
    return g[["day", f"ap_{a}", f"ap_{b}", "ecart"]]


def retrait_un_jour(t, a, b):
    te = t[t.partition == "test"]
    lignes = [{"jour_retire": "aucun", "ecart_ap": average_precision_score(te.y, te[b]) - average_precision_score(te.y, te[a])}]
    for j in sorted(te.day.unique()):
        g = te[te.day != j]
        lignes.append({"jour_retire": int(j), "ecart_ap": average_precision_score(g.y, g[b]) - average_precision_score(g.y, g[a])})
    return pd.DataFrame(lignes)


def rangs(t, modeles):
    return t[t.partition == "test"][modeles].corr(method="spearman")


def main(modeles, racine=None, dossier=None):
    out = Path(dossier) if dossier else OUT
    out.mkdir(parents=True, exist_ok=True)
    t = charger(modeles, racine)
    pj = par_jour(t, modeles)
    res = {"table": t, "global": ap_global(t, modeles), "par_jour": pj, "budgets": budgets(t, modeles),
           "rangs": rangs(t, modeles)}
    if "E0plus" in modeles and "E1" in modeles:
        res["ecart_E1_E0plus_par_jour"] = ecarts_par_jour(pj, "E0plus", "E1")
        res["retrait_E1_E0plus"] = retrait_un_jour(t, "E0plus", "E1")
    if "E0plus" in modeles and "E0_B" in modeles:
        res["retrait_E0plus_E0B"] = retrait_un_jour(t, "E0_B", "E0plus")
    res["global"].to_csv(out / "ap_apparie.csv", index=False)
    pj.to_csv(out / "ap_par_jour_apparie.csv", index=False)
    res["budgets"].to_csv(out / "budgets_apparie.csv", index=False)
    res["rangs"].to_csv(out / "correlation_rangs_apparie.csv")
    for k in ("ecart_E1_E0plus_par_jour", "retrait_E1_E0plus", "retrait_E0plus_E0B"):
        if k in res:
            res[k].to_csv(out / f"{k}.csv", index=False)
    return res
