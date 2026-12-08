import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import calibration, comparaison_s7, couts, e0plus, erreurs, flux, graphe_causal
from src.features import matrice, population, prepare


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


def table_scores(n=900, seed=1):
    rng = np.random.default_rng(seed)
    step = np.sort(rng.integers(446, 744, n))
    y = (rng.random(n) < 0.1).astype(int)
    s = np.clip(0.2 * rng.random(n) + 0.5 * y * rng.random(n), 0, 1)
    t = pd.DataFrame({"idx": np.arange(n) + 1000, "step": step, "day": (step - 1) // 24 + 1, "y": y, "M": s})
    t["partition"] = np.where(t.step <= 594, "val", "test")
    return t


def test_indicateur_historique_identique_au_graphe_complet():
    df = jeu()
    d = graphe_causal.ajouter(prepare(df))
    a = graphe_causal.indicateur_historique(df)
    assert (a.to_numpy() == d.g_dest_a_historique.to_numpy()).all()


def test_matrice_e0plus_garde_les_bonnes_colonnes():
    d = graphe_causal.ajouter(prepare(jeu()))
    sub = population(d, "population_principale")
    g = lambda sc: [c for c in matrice(sub, sc).columns if c.startswith("g_")]
    assert g("E0plus") == ["g_dest_a_historique"]
    assert sorted(g("E0plus_cpt")) == sorted(["g_dest_entrant_n", "g_dest_contreparties_dist", "g_dest_a_historique"])
    assert len(g("E1")) == 19
    assert g("B") == []


def test_e0plus_ne_lit_pas_les_etiquettes():
    df = jeu()
    a = matrice(population(graphe_causal.ajouter(prepare(df)), "population_principale"), "E0plus")
    b = matrice(population(graphe_causal.ajouter(prepare(df.assign(isFraud=1 - df.isFraud))), "population_principale"), "E0plus")
    assert a.equals(b)


def test_e0plus_ajout_d_un_evenement_futur_sans_effet():
    df = jeu()
    complet = graphe_causal.indicateur_historique(df)
    for T in [100, 445, 594]:
        coupe = df[df.step <= T]
        assert (graphe_causal.indicateur_historique(coupe).to_numpy() == complet.loc[coupe.index].to_numpy()).all()


def test_flux_exemple_a_la_main():
    g = pd.DataFrame({"idx": [10, 11, 12, 13, 14], "step": [1, 2, 5, 7, 9], "y": [0, 1, 0, 1, 1],
                      "M": [0.9, 0.8, 0.7, 0.6, 0.5]})
    r = flux.simuler_jour(g, "M", 0.55, 2)
    assert r["alertes_seuil"] == 4 and r["alertes_traitees"] == 2 and r["alertes_non_traitees"] == 2
    assert r["fraudes_captees"] == 1 and r["fraudes_perdues_capacite"] == 1 and r["fraudes_sous_seuil"] == 1
    assert r["capacite_epuisee"] and r["heure_epuisement"] == 1
    libre = flux.simuler_jour(g, "M", 0.55, 100)
    assert libre["alertes_traitees"] == libre["alertes_seuil"] == 4 and not libre["capacite_epuisee"]


def test_flux_ordre_des_lignes_sans_effet_et_capacite_respectee():
    t = table_scores()
    te = t[t.partition == "test"]
    a = flux.simuler(t, "M", 10)
    b = flux.simuler(pd.concat([t[t.partition == "val"], te.sample(frac=1, random_state=3)]), "M", 10)
    pd.testing.assert_frame_equal(a, b)
    assert (a.alertes_traitees <= 10).all()
    assert (a.alertes_traitees + a.alertes_non_traitees == a.alertes_seuil).all()
    assert (a.fraudes_captees + a.fraudes_perdues_capacite + a.fraudes_sous_seuil == a.fraudes).all()


def test_seuil_gele_ne_depend_que_de_la_validation():
    t = table_scores()
    t2 = t.copy()
    t2.loc[t2.partition == "test", "M"] = np.random.default_rng(0).random((t2.partition == "test").sum())
    assert flux.seuil_gele(t, "M", 20) == flux.seuil_gele(t2, "M", 20)


def test_resume_flux_coherent(tmp_path):
    t = table_scores()
    jours, res = flux.main(t, ["M"], dossier=tmp_path, Ks=[10])
    r = res[res.partition == "test"].iloc[0]
    assert r.alertes_traitees == jours.alertes_traitees.sum()
    assert 0 <= r.rappel_flux <= r.rappel_seuil_libre <= 1


def test_correction_prior_identite_et_monotonie():
    p = np.linspace(0.01, 0.99, 50)
    assert np.allclose(calibration.correction_prior(p, 0.1, 0.1), p)
    q = calibration.correction_prior(p, 0.1, 0.02)
    assert (np.diff(q) > 0).all() and (q < p).all()


def test_ece_nul_si_parfaitement_calibre_et_positif_sinon():
    y = np.array([0] * 90 + [1] * 10)
    assert calibration.ece(y, np.full(100, 0.1)) == pytest.approx(0.0)
    assert calibration.ece(y, np.full(100, 0.5)) == pytest.approx(0.4)


def test_calibration_isotone_n_utilise_pas_les_etiquettes_du_test():
    t = table_scores()
    t2 = t.copy()
    m = t2.partition == "test"
    t2.loc[m, "y"] = 1 - t2.loc[m, "y"]
    a = calibration.versions(t, "M", 0.1, 0.05)["isotone_val"][1]
    b = calibration.versions(t2, "M", 0.1, 0.05)["isotone_val"][1]
    assert np.array_equal(a, b)


def test_calibration_resume_colonnes(tmp_path):
    t = table_scores()
    r, j, f = calibration.main(t, ["M"], {"M": 0.1}, 0.05, dossier=tmp_path)
    assert set(r.version) == {"brut", "prior", "prior_val", "isotone_val"}
    assert (tmp_path / "calibration_fiabilite_test.csv").exists()
    assert r.brier.between(0, 1).all()


def donnees_erreurs():
    df = jeu(8000)
    d = graphe_causal.ajouter(prepare(df))
    sub = population(d, "population_principale")
    rng = np.random.default_rng(0)
    t = pd.DataFrame({"idx": sub.index.to_numpy(), "step": sub.step.to_numpy(), "day": sub.day.to_numpy(),
                      "partition": sub.partition.to_numpy(), "y": sub.isFraud.to_numpy()})
    t["A"] = rng.random(len(t)) * 0.5 + 0.5 * t.y
    t["B"] = rng.random(len(t))
    return d, t


def test_erreurs_les_sous_groupes_se_recomposent():
    d, t = donnees_erreurs()
    te = erreurs.joindre(d, t)
    sg = erreurs.sous_groupes(te, ["A", "B"], K=20)
    n = (te.partition == "test").sum()
    for gcol in sg.groupe.unique():
        for m in ["A", "B"]:
            s = sg[(sg.groupe == gcol) & (sg.modele == m)]
            assert s.transactions.sum() == n
            assert s.fraudes.sum() == te.y.sum()
    tk = erreurs.dans_topk(te, "A", 20)
    assert tk.sum() == sum(min(20, len(g)) for _, g in te.groupby("day"))


def test_erreurs_exemples_sans_identifiants_de_comptes(tmp_path):
    d, t = donnees_erreurs()
    sg, ex, dz = erreurs.main(d, t, ["A", "B"], reference="A", K=20, dossier=tmp_path)
    assert not any(c.startswith("name") for c in ex.columns)
    assert dz.fraudes.sum() == t[t.partition == "test"].y.sum()


def test_comparaison_exige_les_memes_lignes(tmp_path):
    t = table_scores()
    for dossier in ("e0", "e1"):
        (tmp_path / dossier).mkdir()
    base = t[["idx", "step", "day", "partition", "y"]].copy()
    a = base.assign(score_XGBoost=t.M.to_numpy())
    b = base.assign(score_XGBoost=1 - t.M.to_numpy())
    a.to_csv(tmp_path / "e0" / "predictions_B_population_principale.csv.gz", index=False)
    b.to_csv(tmp_path / "e1" / "predictions_E1_population_principale.csv.gz", index=False)
    r = comparaison_s7.main(["E0_B", "E1"], racine=tmp_path, dossier=tmp_path / "s7")
    assert r["global"].ap_E0_B.iloc[1] + r["global"].ap_E1.iloc[1] > 0
    b2 = b.copy()
    b2.loc[0, "idx"] = -5
    b2.to_csv(tmp_path / "e1" / "predictions_E1_population_principale.csv.gz", index=False)
    with pytest.raises(AssertionError):
        comparaison_s7.charger(["E0_B", "E1"], racine=tmp_path)


def test_e0plus_tourne_et_ecrit_les_fichiers(tmp_path):
    df = jeu(9000)
    grille = {"max_depth": [3], "learning_rate": [0.1],
              "desequilibre": [{"nom": "sous_ech_10pct", "taux_cible": 0.1, "scale_pos_weight": 1}]}
    tab, choix = e0plus.main(df, grille=grille, dossier=tmp_path / "r", dossier_modeles=tmp_path / "m")
    assert set(tab.scenario) == {"E0plus", "E0plus_cpt"}
    assert (tmp_path / "r" / "predictions_E0plus_population_principale.csv.gz").exists()
    assert (tmp_path / "r" / "predictions_E0plus_cpt_population_principale.csv.gz").exists()
    v = tab[(tab.partition == "val") & (tab.modele == "XGBoost")]
    assert (v.ap > v.ap_hasard).all()


def test_couts_tourne_sur_petit_jeu():
    t = couts.tableau(jeu(5000), noms=("E0_B", "E0plus", "E1"), racine=Path("/inexistant"))
    assert set(t.modele) == {"E0_B", "E0plus", "E1"}
    assert (t.construction_s > 0).all()
    assert t.set_index("modele").construction_s["E0plus"] < t.set_index("modele").construction_s["E1"]


def test_audit_e2_petit_jeu(tmp_path):
    pytest.importorskip("torch")
    from src import audit_e2
    d = graphe_causal.ajouter(prepare(jeu(7000)))
    t = audit_e2.lancer(d, dossier=tmp_path, variantes=[("a", {}), ("b", {"K": 4})],
                        grille={"lr": [0.003], "hidden": [16]}, params={"max_epochs": 3, "patience": 2, "batch": 256})
    assert list(t.variante) == ["a", "b"] and t.ap_val.between(0, 1).all()


def test_manifeste_liste_les_sorties_et_les_empreintes(tmp_path):
    from src import manifeste_s7
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a.json").write_text("{}")
    (tmp_path / "reports" / "s7").mkdir(parents=True)
    (tmp_path / "reports" / "s7" / "x.csv").write_text("a,b\n1,2\n")
    m = manifeste_s7.main(racine=tmp_path)
    assert "reports/s7/x.csv" in m["sorties_sha256"]
    assert len(m["sorties_sha256"]["reports/s7/x.csv"]) == 64
    assert (tmp_path / "reports" / "manifest_s7.json").exists()


def test_taux_effectif_sans_sous_echantillonnage():
    from src import s7
    pi = s7.prevalence_train()
    assert s7.taux_effectif({"taux_cible": 0.1, "scale_pos_weight": 1}) == 0.1
    assert s7.taux_effectif({"taux_cible": None, "scale_pos_weight": 1}) == pytest.approx(pi)
    assert s7.taux_effectif({"taux_cible": None, "scale_pos_weight": 7.0}) > pi
    p = np.array([0.2, 0.5])
    assert np.allclose(calibration.correction_prior(p, s7.taux_effectif({"taux_cible": None, "scale_pos_weight": 1}), pi), p)


def test_taux_echantillon_lit_une_config_sans_taux_cible(tmp_path):
    from src import s7
    (tmp_path / "e0plus").mkdir()
    (tmp_path / "e0plus" / "config_choisie_e0plus.json").write_text(
        json.dumps({"E0plus": {"taux_cible": None, "scale_pos_weight": 5.0}, "E0plus_cpt": {"taux_cible": 0.05}}))
    r = s7.taux_echantillon(["E0plus", "E0plus_cpt"], racine=tmp_path)
    assert 0 < r["E0plus"] < 1 and r["E0plus_cpt"] == 0.05
