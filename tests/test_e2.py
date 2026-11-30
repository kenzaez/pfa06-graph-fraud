import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import e2, graphe_causal
from src.features import population, prepare

torch = pytest.importorskip("torch")


def jeu(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    step = np.sort(rng.integers(1, 744, n))
    types = rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN"], n, p=[0.3, 0.3, 0.3, 0.1])
    dest = rng.integers(0, 300, n)
    y = np.zeros(n, dtype=int)
    gros = rng.random(n) < 0.15
    dest = np.where(gros, rng.integers(0, 8, n), dest)
    y[(dest < 8) & np.isin(types, ["TRANSFER", "CASH_OUT"]) & (rng.random(n) < 0.7)] = 1
    return pd.DataFrame({
        "step": step, "type": types,
        "nameOrig": [f"C{x}" for x in rng.integers(0, 2000, n)],
        "nameDest": [f"M{x}" for x in dest],
        "amount": np.exp(rng.normal(8, 1.5, n)), "isFraud": y,
    })


def prets(df):
    return graphe_causal.ajouter(prepare(df))


def ensembles(g, ids, K=8):
    nb = e2.voisins(g["ev"], ids, K)
    ev = g["ev"]
    sortie = []
    for i in range(len(ids)):
        sortie.append({(int(ev["edge"][p]), int(ev["role"][p])) for p in nb["o"][i] if p >= 0} |
                      {(int(ev["edge"][p]) + 10**9, int(ev["role"][p])) for p in nb["d"][i] if p >= 0})
    return sortie


def test_voisins_strictement_avant():
    d = prets(jeu())
    g = e2.construire(d, 8)
    ids = np.arange(len(d))
    nb = e2.voisins(g["ev"], ids, 8)
    step = d.step.to_numpy()
    for nom in ("o", "d"):
        pos = nb[nom]
        ok = pos >= 0
        steps_vois = np.where(ok, g["ev"]["stp"][np.where(ok, pos, 0)], -1)
        assert (steps_vois[ok] < np.repeat(step[:, None], pos.shape[1], 1)[ok]).all()
        compte = g["ev"]["acct"][np.where(ok, pos, 0)]
        cible = (d_codes(d)[0] if nom == "o" else d_codes(d)[1])[:, None]
        assert (compte[ok] == np.repeat(cible, pos.shape[1], 1)[ok]).all()


def d_codes(d):
    codes, _ = pd.factorize(pd.concat([d.nameOrig, d.nameDest], ignore_index=True))
    n = len(d)
    return codes[:n], codes[n:]


def test_evenement_futur_sans_effet():
    df = jeu()
    d = prets(df)
    complet = ensembles(e2.construire(d, 8), np.arange(len(d)))
    for T in [100, 445, 594]:
        coupe = d[d.step <= T].reset_index(drop=True)
        petit = ensembles(e2.construire(coupe, 8), np.arange(len(coupe)))
        assert petit == complet[:len(coupe)]


def test_etiquettes_inutilisees():
    df = jeu()
    d1 = prets(df)
    d2 = prets(df.assign(isFraud=1 - df.isFraud))
    g1, g2 = e2.construire(d1, 8), e2.construire(d2, 8)
    assert np.array_equal(g1["F"], g2["F"]) and np.array_equal(g1["XE"], g2["XE"])
    assert ensembles(g1, np.arange(500)) == ensembles(g2, np.arange(500))


def test_permutation_des_lignes():
    df = jeu()
    d = prets(df)
    rng = np.random.default_rng(1)
    perm = rng.permutation(len(df))
    dp = prets(df.iloc[perm].reset_index(drop=True))
    K = 8
    g, gp = e2.construire(d, K), e2.construire(dp, K)
    cibles = perm[:400]
    nb = e2.voisins(g["ev"], cibles, K)
    nbp = e2.voisins(gp["ev"], np.arange(400), K)
    complets = 0
    for nom in ("o", "d"):
        for i in range(400):
            a = [(int(g["ev"]["edge"][p]), int(g["ev"]["role"][p]), int(g["ev"]["stp"][p])) for p in nb[nom][i] if p >= 0]
            b = [(int(perm[gp["ev"]["edge"][p]]), int(gp["ev"]["role"][p]), int(gp["ev"]["stp"][p])) for p in nbp[nom][i] if p >= 0]
            assert sorted(x[2] for x in a) == sorted(x[2] for x in b)
            if len(a) < K:
                assert sorted(a) == sorted(b)
                complets += 1
    assert complets > 100


def test_apprend_un_signal_simple_et_est_deterministe(tmp_path):
    df = jeu(9000)
    d = prets(df)
    params = {"max_epochs": 6, "patience": 3, "batch": 256}
    grille = {"lr": [0.003], "hidden": [16]}
    t1, c1 = e2.evaluer(d, params=params, grille=grille, dossier=tmp_path / "a")
    t2, c2 = e2.evaluer(d, params=params, grille=grille, dossier=tmp_path / "b")
    a1 = t1[t1.partition == "val"].ap.iloc[0]
    a2 = t2[t2.partition == "val"].ap.iloc[0]
    assert a1 == pytest.approx(a2, abs=1e-6)
    assert (tmp_path / "a" / "predictions_E2_population_principale.csv.gz").exists()
    taux = t1[t1.partition == "val"].ap_hasard.iloc[0]
    assert a1 > taux


def test_ablation_e1_tourne_sur_petit_jeu(tmp_path):
    from src import ablation_e1
    df = jeu(8000)
    d = prets(df)
    params = {"taux_cible": 0.1, "max_depth": 3, "learning_rate": 0.1}
    old = ablation_e1.SEEDS
    ablation_e1.SEEDS = [42]
    try:
        t = ablation_e1.lancer(d, params=params, dossier=tmp_path)
    finally:
        ablation_e1.SEEDS = old
    assert len(t) == len(ablation_e1.EXPERIENCES)
    assert t.ap_val_moyenne.between(0, 1).all()


def test_comparaison_trois_modeles(tmp_path):
    from src import comparaison_e0_e1_e2 as c
    rng = np.random.default_rng(0)
    n = 3000
    base = pd.DataFrame({"idx": np.arange(n), "step": np.sort(rng.integers(1, 744, n))})
    base["day"] = (base.step - 1) // 24 + 1
    base["partition"] = np.select([base.step <= 445, base.step <= 594], ["train", "val"], "test")
    base["y"] = (rng.random(n) < 0.1).astype(int)
    base = base[base.partition != "train"].reset_index(drop=True)
    dos = {}
    for nom, col in (("E0_B", "score_XGBoost"), ("E1", "score_XGBoost"), ("E2", "score_GraphSAGE")):
        p = tmp_path / nom
        p.mkdir()
        x = base.copy()
        x[col] = rng.random(len(x)) * 0.5 + x.y * 0.3
        pre = {"E0_B": "predictions_B", "E1": "predictions_E1", "E2": "predictions_E2"}[nom]
        x.to_csv(p / f"{pre}_population_principale.csv.gz", index=False)
        dos[nom] = p
    old = c.OUT
    c.OUT = tmp_path / "out"
    try:
        res = c.main(dos)
    finally:
        c.OUT = old
    assert {"ap_E0_B", "ap_E1", "ap_E2"} <= set(res["global"].columns)
    assert len(res["budgets"]) == 3 * len(c.e0.KS)
