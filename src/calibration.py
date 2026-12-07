from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "s7"


def correction_prior(p, taux_echantillon, prevalence):
    a = taux_echantillon / (1 - taux_echantillon)
    b = prevalence / (1 - prevalence)
    o = p / np.clip(1 - p, 1e-12, None) * (b / a)
    return o / (1 + o)


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    q = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    cut = np.clip(np.searchsorted(q, p, side="right") - 1, 0, max(len(q) - 2, 0))
    tot = 0.0
    for b in np.unique(cut):
        m = cut == b
        tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def calibrateur_iso(y_val, p_val):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_val, y_val)
    return iso


def versions(t, modele, taux_echantillon, prevalence_train):
    v = t[t.partition == "val"]
    te = t[t.partition == "test"]
    iso = calibrateur_iso(v.y.to_numpy(), v[modele].to_numpy())
    out = {"brut": (v[modele].to_numpy(), te[modele].to_numpy())}
    out["prior"] = (correction_prior(v[modele].to_numpy(), taux_echantillon, prevalence_train),
                    correction_prior(te[modele].to_numpy(), taux_echantillon, prevalence_train))
    out["prior_val"] = (correction_prior(v[modele].to_numpy(), taux_echantillon, float(v.y.mean())),
                        correction_prior(te[modele].to_numpy(), taux_echantillon, float(v.y.mean())))
    out["isotone_val"] = (iso.predict(v[modele].to_numpy()), iso.predict(te[modele].to_numpy()))
    return out


def resume(t, modeles, taux_echantillon, prevalence_train):
    v = t[t.partition == "val"]
    te = t[t.partition == "test"]
    base = float(v.y.mean())
    lignes = []
    for m in modeles:
        for ver, (pv, pt) in versions(t, m, taux_echantillon[m], prevalence_train).items():
            for part, y, p in [("val", v.y.to_numpy(), pv), ("test", te.y.to_numpy(), pt)]:
                lignes.append({"modele": m, "version": ver, "partition": part, "score_moyen": float(p.mean()),
                               "taux_observe": float(y.mean()), "brier": brier_score_loss(y, p),
                               "brier_prevalence_val_constante": brier_score_loss(y, np.full(len(y), base)),
                               "ece": ece(y, p), "ap": average_precision_score(y, p)})
    return pd.DataFrame(lignes)


def par_jour(t, modeles, taux_echantillon, prevalence_train):
    te = t[t.partition == "test"]
    lignes = []
    for m in modeles:
        for ver, (_, pt) in versions(t, m, taux_echantillon[m], prevalence_train).items():
            d = pd.DataFrame({"day": te.day.to_numpy(), "y": te.y.to_numpy(), "p": pt})
            for j, g in d.groupby("day"):
                lignes.append({"modele": m, "version": ver, "day": int(j), "transactions": len(g),
                               "taux_observe": g.y.mean(), "score_moyen": g.p.mean(),
                               "brier": brier_score_loss(g.y, g.p)})
    return pd.DataFrame(lignes)


def fiabilite(t, modeles, taux_echantillon, prevalence_train, bins=10):
    te = t[t.partition == "test"]
    lignes = []
    for m in modeles:
        for ver, (_, pt) in versions(t, m, taux_echantillon[m], prevalence_train).items():
            y = te.y.to_numpy()
            q = np.unique(np.quantile(pt, np.linspace(0, 1, bins + 1)))
            cut = np.clip(np.searchsorted(q, pt, side="right") - 1, 0, max(len(q) - 2, 0))
            for b in np.unique(cut):
                k = cut == b
                lignes.append({"modele": m, "version": ver, "classe": int(b), "effectif": int(k.sum()),
                               "score_moyen": float(pt[k].mean()), "taux_observe": float(y[k].mean())})
    return pd.DataFrame(lignes)


def main(t, modeles, taux_echantillon, prevalence_train, dossier=None):
    out = Path(dossier) if dossier else OUT
    out.mkdir(parents=True, exist_ok=True)
    r = resume(t, modeles, taux_echantillon, prevalence_train)
    j = par_jour(t, modeles, taux_echantillon, prevalence_train)
    f = fiabilite(t, modeles, taux_echantillon, prevalence_train)
    r.to_csv(out / "calibration_resume.csv", index=False)
    j.to_csv(out / "calibration_par_jour.csv", index=False)
    f.to_csv(out / "calibration_fiabilite_test.csv", index=False)
    return r, j, f
