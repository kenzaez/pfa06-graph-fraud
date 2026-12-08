import json
from pathlib import Path

import pandas as pd

from . import calibration, comparaison_s7, erreurs, flux

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "s7"


def prevalence_train():
    t = pd.read_csv(ROOT / "reports" / "tables" / "prevalence_par_partition.csv")
    r = t[(t.population == "transfer_cashout") & (t.partition == "train")].iloc[0]
    return float(r.fraudes) / float(r.transactions)


def taux_effectif(cfg):
    if cfg.get("taux_cible") is not None:
        return float(cfg["taux_cible"])
    o = float(cfg.get("scale_pos_weight") or 1.0) * prevalence_train() / (1 - prevalence_train())
    return o / (1 + o)


def taux_echantillon(modeles, racine=None):
    racine = Path(racine) if racine else ROOT / "reports"
    cfg = {}
    for m in modeles:
        if m == "E0_B":
            c = json.loads((racine / "e0" / "config_choisie.json").read_text())["B"]
        elif m == "E1":
            c = json.loads((racine / "e1" / "config_choisie_e1.json").read_text())
        elif m == "E2":
            c = json.loads((racine / "e2" / "config_choisie_e2.json").read_text())
        else:
            c = json.loads((racine / "e0plus" / "config_choisie_e0plus.json").read_text())[m]
        cfg[m] = taux_effectif(c)
    return cfg


def executer(modeles, racine=None, dossier=None, d=None):
    out = Path(dossier) if dossier else OUT
    out.mkdir(parents=True, exist_ok=True)
    res = comparaison_s7.main(modeles, racine=racine, dossier=out)
    t = res["table"]
    res["flux_jours"], res["flux_resume"] = flux.main(t, modeles, dossier=out)
    res["cal_resume"], res["cal_jours"], res["cal_fiabilite"] = calibration.main(
        t, modeles, taux_echantillon(modeles, racine), prevalence_train(), dossier=out)
    if d is not None:
        res["err_sous_groupes"], res["err_exemples"], res["err_desaccord"] = erreurs.main(
            d, t, modeles, reference="E1", dossier=out)
    return res
