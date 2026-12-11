import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .features import population

TYPES = ["TRANSFER", "CASH_OUT"]


def cellules(d, bins_montant=None):
    c = d.type.astype(str) + "|" + np.where(d.g_dest_a_historique.to_numpy() > 0, "connu", "nouveau")
    if bins_montant is not None:
        m = np.digitize(d.amount.to_numpy(), bins_montant)
        c = c + "|m" + pd.Series(m, index=d.index).astype(str)
    return c


def taux_lisses(c, y, force=20.0):
    global_ = y.mean()
    g = pd.DataFrame({"c": c, "y": y}).groupby("c").y.agg(["sum", "count"])
    return (g["sum"] + force * global_) / (g["count"] + force)


def ajuster(d, n_montant=1, force=20.0):
    sub = population(d, "population_principale")
    tr = sub[sub.partition == "train"]
    va = sub[sub.partition == "val"]
    bins = None
    if n_montant > 1:
        bins = np.quantile(tr.amount, np.linspace(0, 1, n_montant + 1)[1:-1])
    tr_t = taux_lisses(cellules(tr, bins), tr.isFraud.to_numpy(), force)
    va_t = taux_lisses(cellules(va, bins), va.isFraud.to_numpy(), force)
    cles = list(tr_t.index)
    ordre_val = sorted(cles, key=lambda k: -va_t.get(k, -1.0))
    valeurs = sorted(tr_t.to_numpy(), reverse=True)
    score = {k: v for k, v in zip(ordre_val, valeurs)}
    return {"bins": bins, "taux_train": tr_t, "taux_val": va_t, "ordre_val": ordre_val, "score": score, "force": force}


def scorer(modele, d):
    sub = population(d, "population_principale")
    c = cellules(sub, modele["bins"])
    plancher = min(modele["score"].values()) * 0.5
    s = c.map(modele["score"]).fillna(plancher).to_numpy(float)
    return pd.DataFrame({"idx": sub.index.to_numpy(), "step": sub.step.to_numpy(), "day": sub.day.to_numpy(),
                         "partition": sub.partition.to_numpy(), "y": sub.isFraud.to_numpy().astype(int), "score": s})


def ap_par_partition(p):
    out = {}
    for nom, m in [("val", p.partition == "val"), ("test", p.partition == "test"),
                   ("test_sans_jour31", (p.partition == "test") & (p.day < 31))]:
        out[nom] = float(average_precision_score(p.y[m], p.score[m]))
    return out


def formule_ap(effectifs, fraudes, scores=None):
    n = np.asarray(effectifs, float)
    m = np.asarray(fraudes, float)
    cle = np.asarray(scores, float) if scores is not None else np.divide(m, n, out=np.zeros_like(m), where=n > 0)
    o = np.argsort(-cle, kind="stable")
    n, m = n[o], m[o]
    cn, cm = np.cumsum(n), np.cumsum(m)
    return float((m / m.sum() * (cm / cn)).sum())


def main(d, n_montant=1, dossier=None):
    from pathlib import Path
    mod = ajuster(d, n_montant)
    p = scorer(mod, d)
    ap = ap_par_partition(p)
    res = pd.DataFrame([{"modele": f"cellules_{len(mod['score'])}", **ap}])
    if dossier:
        out = Path(dossier)
        out.mkdir(parents=True, exist_ok=True)
        res.to_csv(out / f"ap_cellules_{len(mod['score'])}.csv", index=False)
        p[p.partition.isin(["val", "test"])].to_csv(out / f"predictions_cellules_{len(mod['score'])}.csv.gz", index=False)
        pd.DataFrame({"cellule": mod["taux_train"].index, "taux_train_lisse": mod["taux_train"].values,
                      "taux_val_lisse": [mod["taux_val"].get(k, np.nan) for k in mod["taux_train"].index],
                      "score": [mod["score"][k] for k in mod["taux_train"].index]}).to_csv(
            out / f"taux_cellules_{len(mod['score'])}.csv", index=False)
    return res, p, mod
