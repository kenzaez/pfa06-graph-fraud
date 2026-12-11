import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import e0, e2
from .features import population

STATS = e2.STATS
DEFAUT = {"taux_cible": 0.1, "batch": 512, "max_epochs": 40, "patience": 5, "dropout": 0.1,
          "weight_decay": 1e-5, "seed": 42}
GRILLE = {"lr": [0.001, 0.003], "hidden": [32, 64]}


def matrice(d, avec_historique):
    X = [e2.attributs_arete(d)]
    if avec_historique:
        for role in ("orig", "dest"):
            X.append(np.log1p(np.maximum(np.stack([d[f"g_{role}_{c}"].to_numpy() for c in STATS], axis=1), 0)).astype(np.float32))
    return np.concatenate(X, axis=1).astype(np.float32)


def entrainer(X, y, parts, params, hp, torch):
    nn = torch.nn
    torch.manual_seed(params["seed"])
    rng = np.random.default_rng(params["seed"])
    m = nn.Sequential(nn.Linear(X.shape[1], hp["hidden"]), nn.ReLU(), nn.Dropout(params["dropout"]),
                      nn.Linear(hp["hidden"], hp["hidden"]), nn.ReLU(), nn.Linear(hp["hidden"], 1))
    mu, sd = X[parts == "train"].mean(0), X[parts == "train"].std(0) + 1e-6
    Z = torch.from_numpy((X - mu) / sd)
    opt = torch.optim.AdamW(m.parameters(), lr=hp["lr"], weight_decay=params["weight_decay"])
    perte = nn.BCEWithLogitsLoss()
    tr, va = np.where(parts == "train")[0], np.where(parts == "val")[0]
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    n_neg = int(len(pos) * (1 - params["taux_cible"]) / params["taux_cible"])
    meilleur, etat, sans = -1.0, None, 0
    t0 = time.time()
    for ep in range(params["max_epochs"]):
        m.train()
        sel = np.concatenate([pos, rng.choice(neg, size=min(n_neg, len(neg)), replace=False)])
        rng.shuffle(sel)
        for i in range(0, len(sel), params["batch"]):
            s = sel[i:i + params["batch"]]
            opt.zero_grad()
            perte(m(Z[s]).squeeze(-1), torch.from_numpy(y[s].astype(np.float32))).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            sv = torch.sigmoid(m(Z[va]).squeeze(-1)).numpy()
        ap = float(average_precision_score(y[va], sv))
        if ap > meilleur:
            meilleur, sans = ap, 0
            etat = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            sans += 1
            if sans >= params["patience"]:
                break
    m.load_state_dict(etat)
    m.eval()
    with torch.no_grad():
        tout = torch.sigmoid(m(Z).squeeze(-1)).numpy()
    return tout, {"ap_val": meilleur, "temps_fit_s": time.time() - t0}


def evaluer(d, avec_historique, params=None, grille=None, nom=None, dossier=None):
    import torch
    params = {**DEFAUT, **(params or {})}
    grille = grille or GRILLE
    sub = population(d, "population_principale")
    X = matrice(sub, avec_historique)
    y = sub.isFraud.to_numpy().astype(int)
    parts = sub.partition.to_numpy()
    nom = nom or ("MLP_hist" if avec_historique else "MLP_xe")
    meilleur = None
    for lr in grille["lr"]:
        for h in grille["hidden"]:
            s, info = entrainer(X, y, parts, params, {"lr": lr, "hidden": h}, torch)
            if meilleur is None or info["ap_val"] > meilleur[1]["ap_val"]:
                meilleur = (s, {"lr": lr, "hidden": h, **info})
    s, choix = meilleur
    p = pd.DataFrame({"idx": sub.index.to_numpy(), "step": sub.step.to_numpy(), "day": sub.day.to_numpy(),
                      "partition": parts, "y": y, "score": s})
    p = p[p.partition.isin(["val", "test"])]
    res = {}
    for k, m in [("val", p.partition == "val"), ("test", p.partition == "test"),
                 ("test_sans_jour31", (p.partition == "test") & (p.day < 31))]:
        res[k] = float(average_precision_score(p.y[m], p.score[m]))
    if dossier:
        out = Path(dossier)
        out.mkdir(parents=True, exist_ok=True)
        p.to_csv(out / f"predictions_{nom}.csv.gz", index=False, float_format="%.10g")
        (out / f"config_{nom}.json").write_text(json.dumps({**params, **choix, "grille": grille}, indent=2, default=float))
    return res, {**params, **choix}, p
