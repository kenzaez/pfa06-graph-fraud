# S5 : ablation de E1 et GraphSAGE causal (E2)

Etat au 30/11/2026. Le code, les tests et le notebook sont prets. Les resultats viendront du notebook 06. Aucun resultat de E2 ni d'ablation n'est avance ici.

## 1. Pourquoi une ablation de E1

E1 gagne 0,205 d'AP sur E0 B au test (0,5486 contre 0,3437), et gagne aussi sur la validation et sur les six jours utiles. La regression logistique gagne autant, ce qui laisse penser a un signal simple. Mais on ne sait pas quelle variable le porte, et on ne sait pas si c'est une particularite de PaySim (comptes beneficiaires choisis par le simulateur) ou un effet qui se retrouverait ailleurs. Avant de conclure, on mesure l'apport de chaque groupe de variables (`src/ablation_e1.py`).

Groupes : un seul indicateur (le beneficiaire a un historique), compteurs du beneficiaire, sommes, fenetre de 24 steps, ecart depuis la derniere activite, toutes les variables du beneficiaire, variables de l'emetteur, paire, toutes (E1), E1 sans compteurs du beneficiaire, E1 sans variables du beneficiaire. Reglages de E1 fixes, trois graines de sous echantillonnage, moyenne et ecart type. L'ablation ne choisit pas un nouveau modele.

## 2. E2, GraphSAGE causal (`src/e2.py`)

* Graphe : toutes les operations (cinq types), orientees. Pour une transaction au step t, les voisins de l'emetteur et du beneficiaire sont leurs 8 dernieres operations passees, steps strictement avant t. Pas de voisin du meme step, pas l'arete cible, aucune etiquette.
* Message d'une operation voisine : montant (log), type, direction, temps ecoule, et les statistiques passees de la contrepartie au moment de cette operation (huit variables de `graphe_causal`). La contrepartie apporte donc un second niveau de contexte.
* Un vecteur par compte : moyenne des messages et nombre de voisins, puis une couche. Tete de classification : vecteur de l'emetteur, vecteur du beneficiaire, type et montant de la transaction, deux couches.
* Entrainement : entropie croisee, a chaque epoque tous les positifs de l'entrainement et des negatifs retires au hasard jusqu'a 10 % de fraudes. Arret precoce sur l'AP de validation, graine 42.
* Grille : taux d'apprentissage 0,001 et 0,003, dimension cachee 32 et 64. Choix sur l'AP de validation non arrondie, premier de la grille en cas d'egalite exacte. Le test est evalue une fois avec la configuration retenue.
* Meme population, memes lignes, meme seuil gele (250 alertes par jour sur la validation) et memes metriques que E0 et E1. Sorties dans `reports/e2/`, comparaison dans `reports/comparaison/` (`src/comparaison_e0_e1_e2.py`).

## 3. Tests (`tests/test_e2.py`)

1. Les voisins sont strictement avant le step de la transaction et appartiennent au bon compte.
2. Retirer les evenements futurs ne change aucun voisin (coupures aux steps 100, 445, 594).
3. Inverser les etiquettes ne change ni les voisins ni les entrees du modele.
4. Permuter les lignes ne change pas les voisins (quand le compte a moins de K operations passees, ensembles identiques ; sinon steps identiques).
5. Petit entrainement : meme resultat deux fois, AP de validation au dessus du hasard.
6. L'ablation tourne, la comparaison a trois modeles tourne.

Limite connue : quand un compte a plus de K operations dans le passe, le choix entre plusieurs operations du meme step a la frontiere depend de l'ordre des lignes. C'est un choix arbitraire sur des operations simultanees, sans effet sur la causalite.

## 4. Limites a garder en tete

* PaySim : 99,84 % des emetteurs sont nouveaux, aucune paire ne se repete. Presque tout le contexte vient du beneficiaire.
* E2 est un premier modele, pas un modele regle finement. Les variations du nombre de voisins (E3) et des profondeurs viendront apres.
* Un gain de E2 sur E1 ne sera pas interprete avant d'avoir regarde l'ablation de E1 et le recouvrement des rangs des trois modeles.

## 5. Fichiers

`src/e2.py`, `src/ablation_e1.py`, `src/comparaison_e0_e1_e2.py`, `tests/test_e2.py`, `notebooks/06_s5_ablation_e1_et_e2.ipynb`.

## 6. Resultats (notebook 06, 01/12/2026)

AP sur le test, TRANSFER et CASH_OUT, memes transactions : E0 B 0,3437, E1 0,5486, E2 0,3668. Validation : 0,2928, 0,4713, 0,2593. Sans jour 31 : 0,3283, 0,5262, 0,3336.

Ablation de E1 : le seul indicateur « le beneficiaire a un historique » donne 0,5374 contre 0,5489 pour E1 (0,3379 sans variables de graphe). Emetteur, paire et fenetre de 24 steps : aucun gain. Sur le test, 11,7 % des transactions vers un beneficiaire sans historique sont des fraudes, contre 1,4 % avec historique.

Lecture : le gain de E1 vient d'un indicateur simple, probablement lie a la facon dont PaySim choisit les beneficiaires des fraudes. E2 n'est pas demontre meilleur que E0 B (mieux sur le test, moins bien sur la validation, mitige selon les jours) et reste nettement en dessous de E1. E2 est un premier modele peu regle. A faire : reference XGBoost avec le seul indicateur, E2 sans statistiques de contrepartie, variation du nombre de voisins.
