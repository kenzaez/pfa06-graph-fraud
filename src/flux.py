from pathlib import Path

import numpy as np
import pandas as pd

from . import e0

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "s7"


def seuil_gele(t, modele, K):
    v = t[t.partition == "val"]
    return e0.seuil_budget(v[modele].to_numpy(), v.day, K)


def ordre_arrivee(g):
    return g.sort_values(["step", "idx"], kind="stable")


def simuler_jour(g, modele, seuil, capacite):
    g = ordre_arrivee(g)
    s = g[modele].to_numpy()
    y = g.y.to_numpy().astype(int)
    alerte = s >= seuil
    rang = np.cumsum(alerte)
    traitee = alerte & (rang <= capacite)
    perdue = alerte & ~traitee
    n_alertes = int(alerte.sum())
    epuise = n_alertes >= capacite and capacite > 0
    heure = np.nan
    if epuise:
        pos = int(np.flatnonzero(rang == capacite)[0])
        heure = int((g.step.to_numpy()[pos] - 1) % 24)
    return {"transactions": len(g), "fraudes": int(y.sum()), "alertes_seuil": n_alertes,
            "alertes_traitees": int(traitee.sum()), "alertes_non_traitees": int(perdue.sum()),
            "fraudes_captees": int((traitee & (y == 1)).sum()),
            "fraudes_perdues_capacite": int((perdue & (y == 1)).sum()),
            "fraudes_sous_seuil": int((~alerte & (y == 1)).sum()),
            "capacite_epuisee": bool(epuise), "heure_epuisement": heure}


def simuler(t, modele, K, capacite=None):
    capacite = K if capacite is None else capacite
    seuil = seuil_gele(t, modele, K)
    te = t[t.partition == "test"]
    off = e0.topk_par_jour(pd.DataFrame({"day": te.day.values, "y": te.y.values, "score": te[modele].values},
                                        index=te.idx.values), K).set_index("day")
    lignes = []
    for jour, g in te.groupby("day"):
        r = simuler_jour(g, modele, seuil, capacite)
        r.update({"modele": modele, "K": K, "capacite": capacite, "seuil": seuil, "day": int(jour),
                  "fraudes_topk_offline": int(off.loc[jour, "fraudes_detectees"]),
                  "alertes_topk_offline": int(off.loc[jour, "alertes"])})
        lignes.append(r)
    return pd.DataFrame(lignes)


def resume(jours):
    lignes = []
    for (m, K), g in jours.groupby(["modele", "K"], sort=False):
        for lab, gg in [("test", g), ("test_sans_jour31", g[g.day < 31])]:
            fr = gg.fraudes.sum()
            lignes.append({
                "modele": m, "K": K, "partition": lab, "jours": len(gg),
                "alertes_seuil_libre": int(gg.alertes_seuil.sum()),
                "alertes_par_jour_seuil_libre": gg.alertes_seuil.mean(),
                "alertes_traitees": int(gg.alertes_traitees.sum()),
                "jours_capacite_epuisee": int(gg.capacite_epuisee.sum()),
                "heure_epuisement_mediane": gg.heure_epuisement.median(),
                "precision_flux": gg.fraudes_captees.sum() / max(gg.alertes_traitees.sum(), 1),
                "rappel_flux": gg.fraudes_captees.sum() / max(fr, 1),
                "precision_seuil_libre": (gg.fraudes_captees.sum() + gg.fraudes_perdues_capacite.sum()) / max(gg.alertes_seuil.sum(), 1),
                "rappel_seuil_libre": (gg.fraudes_captees.sum() + gg.fraudes_perdues_capacite.sum()) / max(fr, 1),
                "precision_topk_offline": gg.fraudes_topk_offline.sum() / max(gg.alertes_topk_offline.sum(), 1),
                "rappel_topk_offline": gg.fraudes_topk_offline.sum() / max(fr, 1),
                "fraudes_perdues_capacite": int(gg.fraudes_perdues_capacite.sum()),
                "fraudes_sous_seuil": int(gg.fraudes_sous_seuil.sum()),
            })
    return pd.DataFrame(lignes)


def main(t, modeles, dossier=None, Ks=None):
    out = Path(dossier) if dossier else OUT
    out.mkdir(parents=True, exist_ok=True)
    jours = pd.concat([simuler(t, m, K) for m in modeles for K in (Ks or e0.KS)], ignore_index=True)
    res = resume(jours)
    jours.to_csv(out / "flux_par_jour.csv", index=False)
    res.to_csv(out / "flux_resume.csv", index=False)
    return jours, res
