import json
import os
import platform
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from . import e0, e2, graphe_causal
from .features import matrice, population, prepare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "s7"


def machine():
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError):
        ram = float("nan")
    info = {"plateforme": platform.platform(), "python": platform.python_version(),
            "coeurs_cpu": os.cpu_count(), "ram_go": round(ram, 1)}
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.is_available()
    except ImportError:
        info["torch"] = None
    return info


def _construire(df, nom, K=8):
    if nom == "E0_B":
        return matrice(population(prepare(df), "population_principale"), "B")
    if nom == "E0plus":
        d = prepare(df)
        d["g_dest_a_historique"] = graphe_causal.indicateur_historique(df)
        return matrice(population(d, "population_principale"), "E0plus")
    d = graphe_causal.ajouter(prepare(df))
    if nom == "E1":
        return matrice(population(d, "population_principale"), "E1")
    g = e2.construire(d, K)
    ids = population(d, "population_principale").index.to_numpy()
    return e2.voisins(g["ev"], ids, K)


def mesurer_construction(df, noms=("E0_B", "E0plus", "E1", "E2"), repetitions=1):
    lignes = []
    n = len(df)
    for nom in noms:
        temps = []
        for _ in range(repetitions):
            t0 = time.perf_counter()
            _construire(df, nom)
            temps.append(time.perf_counter() - t0)
        tracemalloc.start()
        _construire(df, nom)
        pic = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        lignes.append({"modele": nom, "transactions_flux": n, "construction_s": float(np.median(temps)),
                       "construction_ms_par_1000tx": float(np.median(temps)) / n * 1e6,
                       "pic_memoire_python_mo": pic})
    return pd.DataFrame(lignes)


def lire_resultats(racine=None):
    racine = Path(racine) if racine else ROOT / "reports"
    spec = {"E0_B": ("e0", "resultats_e0.csv", lambda t: (t.scenario == "B") & (t.population == "population_principale") & (t.modele == "XGBoost")),
            "E0plus": ("e0plus", "resultats_e0plus.csv", lambda t: (t.scenario == "E0plus") & (t.modele == "XGBoost")),
            "E0plus_cpt": ("e0plus", "resultats_e0plus.csv", lambda t: (t.scenario == "E0plus_cpt") & (t.modele == "XGBoost")),
            "E1": ("e1", "resultats_e1.csv", lambda t: (t.population == "population_principale") & (t.modele == "XGBoost")),
            "E2": ("e2", "resultats_e2.csv", lambda t: t.modele == "GraphSAGE")}
    lignes = []
    for nom, (dossier, fichier, f) in spec.items():
        p = racine / dossier / fichier
        if not p.exists():
            continue
        t = pd.read_csv(p)
        r = t[f(t) & (t.partition == "test")].iloc[0]
        lignes.append({"modele": nom, "entrainement_s": r.temps_fit_s, "inference_ms_par_1000tx": r.latence_ms_1000tx,
                       "taille_modele_ko": r.taille_modele_ko})
    return pd.DataFrame(lignes, columns=["modele", "entrainement_s", "inference_ms_par_1000tx", "taille_modele_ko"])


def tableau(df, noms=("E0_B", "E0plus", "E1", "E2"), racine=None, repetitions=1):
    c = mesurer_construction(df, noms, repetitions)
    r = lire_resultats(racine)
    t = c.merge(r, on="modele", how="left")
    t["chaine_complete_ms_par_1000tx"] = t.construction_ms_par_1000tx + t.inference_ms_par_1000tx
    return t


def main(df, dossier=None, racine=None, repetitions=3):
    out = Path(dossier) if dossier else OUT
    out.mkdir(parents=True, exist_ok=True)
    t = tableau(df, racine=racine, repetitions=repetitions)
    t.to_csv(out / "couts_complets.csv", index=False)
    (out / "machine.json").write_text(json.dumps(machine(), indent=2))
    return t
