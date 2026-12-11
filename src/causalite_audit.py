import numpy as np
import pandas as pd

from . import e2, graphe_causal


def perturber(df, cible, rng, retirer=0.2, ajouter=0.2):
    t = int(df.loc[cible, "step"])
    futur = df.index[(df.step >= t) & (df.index != cible)]
    out = df.copy()
    out.loc[futur, "amount"] = out.loc[futur, "amount"] * rng.uniform(0.2, 5.0, len(futur))
    out.loc[futur, "isFraud"] = 1 - out.loc[futur, "isFraud"]
    permut = rng.permutation(out.loc[futur, "nameDest"].to_numpy())
    out.loc[futur, "nameDest"] = permut
    sup = futur[rng.random(len(futur)) < retirer]
    out = out.drop(index=sup)
    k = int(len(futur) * ajouter)
    if k:
        copie = out.loc[rng.choice(out.index[out.step >= t], k)].copy()
        copie["step"] = rng.integers(t, int(df.step.max()) + 1, k)
        copie["nameOrig"] = rng.choice(df.nameOrig.unique(), k)
        copie["nameDest"] = rng.choice(df.nameDest.unique(), k)
        copie.index = np.arange(df.index.max() + 1, df.index.max() + 1 + k)
        out = pd.concat([out, copie])
    return out.sort_values("step", kind="stable")


def entrees_e1(df, cible):
    return graphe_causal.caracteristiques(df).loc[[cible]].reset_index(drop=True)


def entrees_e2(df, cible, K=8):
    d = graphe_causal.ajouter(df.sort_values("step", kind="stable")).reset_index(drop=True)
    pos = int(np.where(df.sort_values("step", kind="stable").index.to_numpy() == cible)[0][0])
    g = e2.construire(d, K)
    nb = e2.voisins(g["ev"], np.array([pos]), K)
    paquet = {}
    for nom in ("o", "d"):
        idx = nb[nom][0]
        ok = idx >= 0
        p = np.where(ok, idx, 0)
        paquet[f"feats_{nom}"] = np.where(ok[:, None], g["F"][p], 0.0)
        paquet[f"dt_{nom}"] = np.where(ok, g["step"][0] * 0 + (d.step.iloc[pos] - g["ev"]["stp"][p]), -1)
        paquet[f"masque_{nom}"] = ok
    paquet["attributs"] = g["XE"][pos]
    return paquet


def comparer_e1(a, b, tol=1e-9):
    return bool(np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=tol, atol=tol, equal_nan=True))


def comparer_e2(a, b, tol=1e-6):
    return all(np.allclose(np.asarray(a[k], float), np.asarray(b[k], float), rtol=tol, atol=tol) for k in a)


def audit(df, cibles, graine=0, e2_actif=True, K=8):
    rng = np.random.default_rng(graine)
    lignes = []
    for c in cibles:
        mod = perturber(df, c, rng)
        r = {"cible": int(c), "step": int(df.loc[c, "step"]),
             "e1_invariant": comparer_e1(entrees_e1(df, c), entrees_e1(mod, c)),
             "indicateur_invariant": bool(
                 graphe_causal.indicateur_historique(df).loc[c] == graphe_causal.indicateur_historique(mod).loc[c])}
        if e2_actif:
            r["e2_invariant"] = comparer_e2(entrees_e2(df, c, K), entrees_e2(mod, c, K))
        lignes.append(r)
    return pd.DataFrame(lignes)


def etiquettes_sans_effet(df, cibles):
    inv = df.copy()
    inv["isFraud"] = 1 - inv["isFraud"]
    a = graphe_causal.caracteristiques(df)
    b = graphe_causal.caracteristiques(inv)
    return bool(np.allclose(a.loc[cibles].to_numpy(float), b.loc[cibles].to_numpy(float), equal_nan=True))


def main(df, n_cibles=40, graine=0, dossier=None):
    from pathlib import Path
    rng = np.random.default_rng(graine)
    cibles = rng.choice(df.index.to_numpy(), size=min(n_cibles, len(df)), replace=False)
    tab = audit(df, cibles, graine)
    tab["etiquettes_sans_effet"] = etiquettes_sans_effet(df, cibles)
    if dossier:
        p = Path(dossier)
        p.mkdir(parents=True, exist_ok=True)
        tab.to_csv(p / "audit_causalite.csv", index=False)
    return tab
