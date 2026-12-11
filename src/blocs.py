import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

MARGE = 0.01


def ecarts(pj, a, b):
    g = pj[[f"ap_{a}", f"ap_{b}", "day"]].dropna()
    return g.day.to_numpy(), (g[f"ap_{b}"] - g[f"ap_{a}"]).to_numpy()


def bootstrap_blocs(e, n=10000, graine=0, niveau=0.95):
    rng = np.random.default_rng(graine)
    k = len(e)
    moy = np.array([e[rng.integers(0, k, k)].mean() for _ in range(n)])
    a = (1 - niveau) / 2
    return float(np.quantile(moy, a)), float(np.quantile(moy, 1 - a))


def permutation_signes(e):
    k = len(e)
    obs = abs(e.mean())
    cas = [abs((np.array(s) * e).mean()) for s in itertools.product([-1, 1], repeat=k)]
    return float(np.mean([c >= obs - 1e-15 for c in cas]))


def decision(bas, haut, marge=MARGE):
    if bas > marge:
        return "B meilleur que A d'au moins la marge"
    if haut < -marge:
        return "A meilleur que B d'au moins la marge"
    if bas > 0:
        return "B meilleur mais gain sous la marge"
    if haut < 0:
        return "A meilleur mais gain sous la marge"
    if -marge < bas and haut < marge:
        return "differences sous la marge (pas une preuve d'equivalence)"
    return "indecis"


def comparer(pj, a, b, marge=MARGE, n=10000, graine=0):
    jours, e = ecarts(pj, a, b)
    bas, haut = bootstrap_blocs(e, n, graine)
    return {"A": a, "B": b, "blocs": int(len(e)), "ecart_moyen": float(e.mean()),
            "ic95_bas": bas, "ic95_haut": haut, "jours_B_gagne": int((e > 0).sum()),
            "p_permutation_signes": permutation_signes(e), "marge": marge,
            "decision": decision(bas, haut, marge),
            "alerte": "moins de 10 blocs : intervalle tres fragile" if len(e) < 10 else ""}


def tableau(pj, paires, marge=MARGE):
    return pd.DataFrame([comparer(pj, a, b, marge) for a, b in paires])


def ap_par_jour(t, modeles, partition):
    lignes = []
    for j, g in t[t.partition == partition].groupby("day"):
        row = {"day": int(j), "transactions": len(g), "fraudes": int(g.y.sum())}
        ok = 0 < g.y.sum() < len(g)
        for k in modeles:
            row[f"ap_{k}"] = average_precision_score(g.y, g[k]) if ok else np.nan
        lignes.append(row)
    return pd.DataFrame(lignes)
