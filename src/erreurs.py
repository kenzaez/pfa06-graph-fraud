from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import e0

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "s7"


def joindre(d, t):
    te = t[t.partition == "test"].copy()
    cols = ["type", "amount", "g_dest_a_historique", "g_orig_a_historique"]
    a = d.loc[te.idx.to_numpy(), cols].reset_index(drop=True)
    te = te.reset_index(drop=True)
    for c in cols:
        te[c] = a[c].to_numpy()
    q = np.quantile(d.loc[d.partition == "train", "amount"], [0.25, 0.5, 0.75])
    te["montant_classe"] = np.searchsorted(q, te.amount.to_numpy(), side="right")
    te["dest_historique"] = np.where(te.g_dest_a_historique > 0, "dest connu", "dest nouveau")
    te["orig_historique"] = np.where(te.g_orig_a_historique > 0, "orig connu", "orig nouveau")
    te["type_dest"] = te.type.astype(str) + " / " + te.dest_historique
    return te


def dans_topk(te, modele, K):
    marque = np.zeros(len(te), dtype=bool)
    pos = pd.Series(np.arange(len(te)), index=te.idx.to_numpy())
    for jour, g in te.groupby("day"):
        o = e0.ordre_alertes(pd.DataFrame({"score": g[modele].to_numpy()}, index=g.idx.to_numpy()))
        marque[pos.loc[o.index[:min(K, len(g))]].to_numpy()] = True
    return marque


def sous_groupes(te, modeles, K=250, groupes=None):
    groupes = groupes or ["type", "dest_historique", "orig_historique", "type_dest", "montant_classe", "day"]
    lignes = []
    tk = {m: dans_topk(te, m, K) for m in modeles}
    for gcol in groupes:
        for val, g in te.groupby(gcol):
            for m in modeles:
                y = g.y.to_numpy()
                marq = tk[m][g.index.to_numpy()]
                ap = average_precision_score(y, g[m]) if 0 < y.sum() < len(y) else np.nan
                lignes.append({"groupe": gcol, "valeur": str(val), "modele": m, "transactions": len(g),
                               "fraudes": int(y.sum()), "taux_pct": y.mean() * 100, "ap": ap,
                               "score_moyen": g[m].mean(), "alertes_topk": int(marq.sum()),
                               "fraudes_topk": int((marq & (y == 1)).sum()),
                               "rappel_topk": (marq & (y == 1)).sum() / y.sum() if y.sum() else np.nan,
                               "precision_topk": (marq & (y == 1)).sum() / marq.sum() if marq.sum() else np.nan})
    return pd.DataFrame(lignes)


def rang_dans_jour(te, modele):
    return te.groupby("day")[modele].rank(ascending=False, method="first").to_numpy()


def exemples(te, modeles, reference, n=10):
    r = te.copy()
    for m in modeles:
        r[f"rang_{m}"] = rang_dans_jour(te, m)
    cols = ["idx", "day", "type", "dest_historique", "orig_historique", "montant_classe"] + [f"rang_{m}" for m in modeles]
    rates = r[r.y == 1].sort_values(f"rang_{reference}", ascending=False).head(n)[cols].assign(sorte="fraude la moins bien classee")
    faux = r[r.y == 0].sort_values(f"rang_{reference}").head(n)[cols].assign(sorte="faux positif le mieux classe")
    return pd.concat([rates, faux], ignore_index=True)


def desaccord(te, a, b, K=250):
    ta, tb = dans_topk(te, a, K), dans_topk(te, b, K)
    y = te.y.to_numpy() == 1
    lignes = []
    for lab, m in [(f"fraudes dans top K de {a} seulement", ta & ~tb & y),
                   (f"fraudes dans top K de {b} seulement", tb & ~ta & y),
                   ("fraudes dans les deux", ta & tb & y), ("fraudes dans aucun", ~ta & ~tb & y)]:
        g = te[m]
        lignes.append({"cas": lab, "fraudes": int(m.sum()),
                       "dont_dest_nouveau": int((g.dest_historique == "dest nouveau").sum()),
                       "dont_transfer": int((g.type == "TRANSFER").sum())})
    return pd.DataFrame(lignes)


def main(d, t, modeles, reference="E1", K=250, dossier=None):
    out = Path(dossier) if dossier else OUT
    out.mkdir(parents=True, exist_ok=True)
    te = joindre(d, t)
    sg = sous_groupes(te, modeles, K)
    ex = exemples(te, modeles, reference)
    dz = desaccord(te, "E0_B", reference, K) if "E0_B" in modeles else desaccord(te, modeles[0], reference, K)
    sg.to_csv(out / "erreurs_sous_groupes.csv", index=False)
    ex.to_csv(out / "erreurs_exemples_anonymises.csv", index=False)
    dz.to_csv(out / "erreurs_desaccord.csv", index=False)
    return sg, ex, dz
