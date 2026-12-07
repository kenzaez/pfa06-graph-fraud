# S7 : E0+, flux d'alertes, calibration, erreurs, couts

Etat au 07/12/2026. Cette note repond a l'expertise v6 (recommandations R2 a R6, R8 a R10, R12, R13). Le protocole est dans `docs/protocole_s7.md`. Le flux d'alertes et la calibration de E0 B, E1 et E2 sont calcules sur les predictions deja versionnees (validation et test, 94 512 et 51 286 transactions) et sont presentes ici. E0+, l'analyse d'erreurs, l'audit de E2 et les couts viennent du notebook 07 : le code et les tests sont prets, aucun resultat n'en est avance dans cette note.

## 1. Ce que l'expertise demande de plus

L'expertise retient le gain de E1 comme resultat du PFA, mais note que l'indicateur « le beneficiaire a deja un historique » en reproduit presque tout. Elle demande de fixer une reference minimale renforcee (E0+), de tout comparer sur les memes transactions, de distinguer classement de fin de journee, seuil gele et flux a capacite limitee, de controler la calibration sans toucher au test, de comparer les couts complets et de decrire les erreurs par sous groupe.

## 2. E0+ (`src/e0plus.py`)

* E0plus : type, montant et le seul indicateur `g_dest_a_historique`.
* E0plus_cpt : type, montant et trois variables du beneficiaire (operations recues, contreparties distinctes, indicateur).
* Meme grille, memes lignes, meme graine que E0 B et E1, choix sur la validation seulement.
* `graphe_causal.indicateur_historique` calcule l'indicateur en une passe (premier step de chaque compte) et est teste identique a la colonne du graphe complet, avec un evenement futur sans effet.

## 3. Flux d'alertes (`src/flux.py`, `reports/s7/flux_*.csv`)

Test, 7 jours dont le jour 31, K = 250 alertes par jour. Seuil gele sur la validation.

| Modele | Top K de fin de journee : precision, rappel | Seuil gele sans limite : alertes par jour, precision, rappel | Flux avec capacite : precision, rappel |
|---|---|---|---|
| E0 B | 0,426 ; 0,450 | 178 ; 0,389 ; 0,293 | 0,413 ; 0,271 |
| E1 | 0,574 ; 0,607 | 211 ; 0,537 ; 0,479 | 0,572 ; 0,452 |
| E2 | 0,495 ; 0,524 | 207 ; 0,404 ; 0,354 | 0,437 ; 0,331 |

* A K = 250, un seul jour sur sept epuise la capacite, le jour 29 (23 313 transactions, environ quatre fois un jour normal), a l'heure 14 ou 15 (heures numerotees de 0 a 23). Les fraudes perdues par capacite sont peu nombreuses (36 pour E0 B, 45 pour E1, 37 pour E2).
* La perte de rappel entre le top K de fin de journee et le flux vient surtout du seuil gele : 1169 fraudes restent sous le seuil pour E0 B, 861 pour E1, 1069 pour E2. Le seuil, fixe sur une periode ou 1,6 % des transactions etaient frauduleuses, declenche en moyenne 178 a 211 alertes par jour au lieu de 250, alors que le test en contient 3,2 %.
* Le classement des modeles par rappel est le meme dans les trois politiques (E1, puis E2, puis E0 B). La precision de E0 B est meilleure que celle de E2 a K = 100 en top K de fin de journee (0,657 contre 0,537) mais pas a K = 250.
* Sans le jour 31 (6 jours) : E1 a precision 0,523 et rappel 0,444 en flux, 0,503 et 0,546 en top K ; E0 B 0,367 et 0,267 en flux ; E2 0,389 et 0,325.
* Le jour 31 (272 transactions toutes frauduleuses) fait monter les precisions des politiques a seuil, et il est donc garde dans le resultat principal et retire en diagnostic.

Lecture : la capacite journaliere pese peu ici, sauf un jour de forte affluence. Ce qui separe un classement retrospectif d'une politique en ligne, c'est le choix du seuil, qui ne suit pas les changements de prevalence d'un jour a l'autre. Aucune politique adaptative n'est testee (seuil glissant, quota par heure).

## 4. Calibration (`src/calibration.py`, `reports/s7/calibration_*.csv`)

Test, taux de fraude observe 0,0323. Rien n'est ajuste sur le test.

| Modele | Score moyen brut | Brier brut | Brier isotone (validation) | ECE brut | ECE isotone |
|---|---|---|---|---|---|
| E0 B | 0,0146 | 0,0256 | 0,0248 | 0,0176 | 0,0117 |
| E1 | 0,0924 | 0,0268 | 0,0203 | 0,0602 | 0,0092 |
| E2 | 0,0499 | 0,0251 | 0,0234 | 0,0177 | 0,0111 |

Reference : prevoir partout la prevalence de la validation donne un Brier de 0,0315 sur le test.

* E0 B sous estime (0,0146 pour 0,0323, valeur deja connue), E1 et E2 sur estiment. Leur echantillon d'entrainement contient 10 % de fraudes (1 % pour E0 B), ce qui gonfle les scores.
* La correction vers la prevalence de l'entrainement (0,19 %) aggrave l'erreur sur le test (ECE 0,026 a 0,031), parce que la prevalence a ete multipliee par plus de seize. Vers la prevalence de la validation (1,6 %), elle fait aussi bien que l'isotone pour E0 B et E1 (ECE 0,0115 et 0,0090), moins bien pour E2 (0,0210).
* Aucune version ne suit le taux quotidien : il varie de 0,7 % (jour 25) a 7,5 % (jour 27). E1 brut sur estime tous les jours de 25 a 30, d'un facteur 1,5 (jour 27) a 10,6 (jour 25), et sous estime le jour 31. Le score moyen de E0 B reste entre 1,1 % et 2,1 % du jour 25 au jour 30.
* L'isotone modifie legerement l'AP (E1 0,5486 contre 0,5310) en creant des egalites : les classements se lisent sur les scores bruts.

Lecture : les scores servent a classer, pas a lire une probabilite, tant que la prevalence derive. Si une probabilite devait etre affichee, il faudrait ajuster sur une periode recente et suivre la derive, ce que ces experiences ne montrent pas.

## 5. A produire par le notebook 07

* E0 B, E0+, E0+ avec compteurs, E1 et E2 sur les memes transactions : AP globale, par jour, budgets, ecart par retrait d'un jour, correlation de rangs.
* Flux et calibration des cinq modeles.
* Erreurs : type, beneficiaire nouveau ou connu, emetteur nouveau ou connu, classes de montant, jour, desaccord E0 B et E1, exemples anonymises.
* Audit de E2 : graines, nombre de voisins, statistiques de contrepartie.
* Couts : construction, memoire, entrainement, inference.
* Journal des tests et manifeste avec empreintes.

## 6. Limites

* PaySim reste un simulateur, et l'ablation de S5 a montre qu'un indicateur simple porte presque tout le gain de E1 : aucune conclusion sur d'autres donnees.
* Le test a servi cinq fois : tout ce qui y est calcule est exploratoire.
* Six jours utiles : pas d'intervalle de confiance, les ecarts par jour se lisent comme des repetitions, pas comme un echantillon.
* Les politiques d'alerte supposent que les transactions d'une journee arrivent dans l'ordre des identifiants a l'interieur d'un step, ce qui est une hypothese du simulateur.
* Les temps d'entrainement viennent d'executions faites sur des machines differentes (Colab, Kaggle) et ne se comparent qu'a titre indicatif.

## 7. Fichiers

`src/e0plus.py`, `src/flux.py`, `src/calibration.py`, `src/erreurs.py`, `src/audit_e2.py`, `src/couts.py`, `src/comparaison_s7.py`, `src/manifeste_s7.py`, `src/s7.py`, `tests/test_s7.py`, `notebooks/07_s7_e0plus_flux_calibration_erreurs_couts.ipynb`, `docs/protocole_s7.md`.
