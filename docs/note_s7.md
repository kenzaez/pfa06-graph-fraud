# S7 : E0+, comparaison appariee, flux d'alertes, calibration, erreurs, audit de E2, couts

Etat au 08/12/2026. Cette note repond a l'expertise v6 (recommandations R2 a R6, R8 a R10, R12, R13). Le protocole est dans `docs/protocole_s7.md`, ecrit avant l'execution de E0+, des erreurs, de l'audit et des couts. Tout est execute (notebook 07 sur Kaggle, 4 coeurs CPU, 31 Go de memoire, sans GPU), sur le test deja consulte plusieurs fois : les resultats sont exploratoires.

## 1. Resultat principal

Un XGBoost qui ne connait que le type, le montant et l'indicateur « le beneficiaire apparait dans une operation passee » (E0+) fait aussi bien que E1 (19 variables du graphe) : AP test 0,5520 contre 0,5486. Sur la validation, l'ecart est de +0,0013 pour E1, sur le test de -0,0033, sur les six jours utiles les signes sont mixtes. Selon la regle fixee a l'avance (meme signe partout), on ne peut pas dire que E1 fait mieux que E0+. E2 (GraphSAGE causal) est nettement en dessous de E0+ et reste indiscernable de E0 B.

## 2. Comparaison appariee (memes 51 286 transactions de test)

| Modele | AP validation | AP test | AP test sans jour 31 |
|---|---|---|---|
| E0 B | 0,2928 | 0,3437 | 0,3283 |
| E0+ (indicateur seul) | 0,4700 | 0,5520 | 0,5299 |
| E0+ avec compteurs du beneficiaire | 0,4695 | 0,5553 | 0,5343 |
| E1 (19 variables) | 0,4713 | 0,5486 | 0,5262 |
| E2 | 0,2593 | 0,3668 | 0,3336 |

AP par jour (six jours utiles, jours 25 a 30) :

| Jour | E0 B | E0+ | E1 | E2 |
|---|---|---|---|---|
| 25 | 0,2147 | 0,3366 | 0,3358 | 0,1037 |
| 26 | 0,3761 | 0,6310 | 0,6376 | 0,4711 |
| 27 | 0,4728 | 0,6943 | 0,6789 | 0,5842 |
| 28 | 0,3346 | 0,5639 | 0,5634 | 0,4153 |
| 29 | 0,3117 | 0,4423 | 0,4338 | 0,1986 |
| 30 | 0,4567 | 0,6068 | 0,6084 | 0,4246 |

* E0+ contre E0 B : +0,12 a +0,26 d'AP chaque jour, +0,18 sur la validation, +0,21 sur le test, +0,20 sans le jour 31, entre +0,20 et +0,23 en retirant un jour. Ecart etabli.
* E1 contre E0+ : -0,0008, +0,0065, -0,0154, -0,0005, -0,0086, +0,0015 selon les jours. En retirant un jour a la fois, l'ecart reste entre -0,0049 et -0,0013. Ecart non etabli, et de toute facon tres petit.
* E2 contre E0+ : en dessous chaque jour (de 0,11 a 0,24) et sur la validation. E2 contre E0 B : au dessus les jours 26 a 28, en dessous les jours 25, 29, 30 et sur la validation : non etabli.
* Top K de fin de journee (precision, rappel) : K = 250, E0 B 0,426 et 0,450, E0+ 0,578 et 0,611, E0+ avec compteurs 0,577 et 0,610, E1 0,574 et 0,607, E2 0,495 et 0,524. K = 100, precision : 0,657, 0,763, 0,741, 0,744, 0,537.
* Correlation de rangs : E0 B est proche de zero ou negative avec tous les autres (de 0,02 a -0,19). E0+ et E1 : 0,62. E0+ avec compteurs et E2 : 0,92. E0+ et E2 : 0,79.

## 3. Flux d'alertes

Test, 7 jours dont le jour 31, K = 250, seuil gele sur la validation.

| Modele | Top K de fin de journee : precision, rappel | Seuil gele sans limite : alertes par jour, precision, rappel | Flux avec capacite : precision, rappel |
|---|---|---|---|
| E0 B | 0,426 ; 0,450 | 178 ; 0,389 ; 0,293 | 0,413 ; 0,271 |
| E0+ | 0,578 ; 0,611 | 202 ; 0,563 ; 0,481 | 0,594 ; 0,453 |
| E0+ avec compteurs | 0,577 ; 0,610 | 203 ; 0,561 ; 0,483 | 0,595 ; 0,455 |
| E1 | 0,574 ; 0,607 | 211 ; 0,537 ; 0,479 | 0,572 ; 0,452 |
| E2 | 0,495 ; 0,524 | 207 ; 0,404 ; 0,354 | 0,437 ; 0,331 |

* A K = 250, un seul jour sur sept epuise la capacite, le jour 29 (23 313 transactions, environ quatre fois un jour normal), a l'heure 14 ou 15. Les fraudes perdues par capacite sont peu nombreuses (de 36 a 47). A K = 100 la capacite est epuisee 1 a 3 jours selon le modele (3 pour E0+).
* La perte de rappel entre le classement de fin de journee et le flux vient surtout du seuil gele : de 855 a 1169 fraudes restent sous le seuil. Le seuil, fixe sur une periode ou 1,6 % des transactions etaient frauduleuses, declenche en moyenne 178 a 211 alertes par jour au lieu de 250, alors que le test en contient 3,2 %.
* En flux, E0+ et E1 sont a egalite (rappel 0,453 contre 0,452, precision 0,594 contre 0,572), puis E2, puis E0 B.
* Sans le jour 31 (6 jours), K = 250, flux : E0+ precision 0,547 et rappel 0,446 ; E1 0,523 et 0,444 ; E2 0,389 et 0,325 ; E0 B 0,367 et 0,267. Le jour 31 (272 transactions toutes frauduleuses) fait monter les precisions des politiques a seuil : il est garde dans le resultat principal et retire en diagnostic.

Aucune politique adaptative n'est testee (seuil glissant, quota par heure).

## 4. Calibration

Test, taux de fraude observe 0,0323. Rien n'est ajuste sur le test. Reference : prevoir partout la prevalence de la validation donne un Brier de 0,0315.

| Modele | Score moyen brut | Brier brut | ECE brut | Brier isotone (validation) | ECE isotone |
|---|---|---|---|---|---|
| E0 B | 0,0146 | 0,0256 | 0,0176 | 0,0248 | 0,0117 |
| E0+ | 0,2388 | 0,0822 | 0,2065 | 0,0200 | 0,0093 |
| E0+ avec compteurs | 0,0661 | 0,0241 | 0,0338 | 0,0202 | 0,0098 |
| E1 | 0,0924 | 0,0268 | 0,0602 | 0,0203 | 0,0092 |
| E2 | 0,0499 | 0,0251 | 0,0177 | 0,0234 | 0,0111 |

* E0 B sous estime, les autres sur estiment. E0+ brut sur estime enormement parce que son entrainement garde toutes les lignes avec un poids de 523 sur les fraudes. Leurs scores bruts ne se lisent pas comme des probabilites.
* La correction vers la prevalence de l'entrainement (0,19 %) aggrave l'erreur sur le test (ECE de 0,026 a 0,031), parce que la prevalence a ete multipliee par plus de seize. Vers la prevalence de la validation (1,6 %), elle donne des ECE de 0,009 a 0,012 pour E0+, E1 et E0 B, 0,021 pour E2.
* L'isotone ajustee sur la validation donne les meilleurs Brier (0,0200 pour E0+, 0,0203 pour E1), sans que cela change le classement entre eux.
* Aucune version ne suit le taux quotidien : il varie de 0,7 % (jour 25) a 7,5 % (jour 27), alors que le score moyen de chaque version reste dans une fourchette etroite.
* L'isotone modifie l'AP en creant des egalites (E0+ 0,5520 contre 0,5318) : les classements se lisent sur les scores bruts.

## 5. Ou sont les erreurs (top 250 par jour, test)

| Sous groupe | Transactions | Fraudes | Taux |
|---|---|---|---|
| TRANSFER | 12 029 | 827 | 6,9 % |
| CASH_OUT | 39 257 | 827 | 2,1 % |
| TRANSFER, beneficiaire nouveau | 2 214 | 826 | 37,3 % |
| TRANSFER, beneficiaire connu | 9 815 | 1 | 0,01 % |
| CASH_OUT, beneficiaire nouveau | 6 760 | 225 | 3,3 % |
| CASH_OUT, beneficiaire connu | 32 497 | 602 | 1,9 % |

* Dans les TRANSFER, E0 B a une AP de 0,149 contre 0,506 pour E0+, 0,493 pour E1 et 0,487 pour E2. C'est la que se joue tout l'ecart : un transfert vers un beneficiaire nouveau est frauduleux dans plus d'un cas sur trois, et E0 B ne peut pas le savoir.
* Dans les CASH_OUT, les modeles sont proches : AP de 0,465 (E0 B), 0,471 (E0+), 0,476 (E0+ avec compteurs), 0,468 (E1). Pour les CASH_OUT vers un beneficiaire deja connu : 0,442, 0,443, 0,453, 0,448. Les variables du graphe n'apportent presque rien la ou l'indicateur ne tranche pas.
* E2 concentre ses alertes sur les TRANSFER : rappel de 0,855 contre 0,764 pour E1 dans les TRANSFER, mais 0,192 contre 0,450 dans les CASH_OUT (169 alertes seulement).
* Desaccord entre E0 B et E1 dans le top 250 : 292 fraudes sont trouvees par E1 seul (279 sont des transferts vers un beneficiaire nouveau), 33 par E0 B seul, 712 par les deux, 617 par aucun (195 transferts, 310 vers un beneficiaire nouveau).
* Les dix fraudes les moins bien classees par E1 sont toutes du jour 29, neuf sont des CASH_OUT vers un beneficiaire deja connu : des fraudes qui ressemblent a une operation ordinaire. Les faux positifs les mieux classes sont surtout des TRANSFER vers un beneficiaire nouveau (jour 25).
* Fraudes et faux positifs ci dessus sont decrits par identifiant de ligne, jour, type et classes, sans nom de compte (`erreurs_exemples_anonymises.csv`).

## 6. Audit de E2

Six variantes avec les reglages de S5 (taux 0,003, dimension 64), sans recherche.

| Variante | AP validation | AP test | Epoques | Temps (s) |
|---|---|---|---|---|
| graine 42 (S5) | 0,2593 | 0,3668 | 21 | 41 |
| graine 43 | 0,2119 | 0,3228 | 9 | 19 |
| graine 44 | 0,2463 | 0,3457 | 17 | 34 |
| 4 voisins | 0,2638 | 0,3619 | 21 | 24 |
| 16 voisins | 0,2593 | 0,3630 | 18 | 73 |
| sans statistiques de contrepartie | 0,2454 | 0,3457 | 13 | 21 |

* Les trois graines donnent une AP de validation entre 0,212 et 0,259 (ecart de 0,047) et de test entre 0,323 et 0,367 (0,044). L'ecart de E2 avec E0 B sur la validation (0,2593 contre 0,2928, soit 0,034) est plus petit que cette dispersion : selon la regle fixee a l'avance, il n'est pas distinguable du bruit. Sur le test, E0 B (0,3437) est dans la fourchette des trois graines.
* Aucune variante ne sort de cette fourchette : 4 voisins, 16 voisins et sans statistiques donnent entre 0,245 et 0,264 sur la validation.
* L'ecart de E2 avec E0+ (0,18 a 0,21 d'AP) vaut quatre a cinq fois la dispersion entre graines : E2 est bien en dessous.
* Cet audit ne cherche pas pourquoi : la tete de classification, la profondeur, l'echantillonnage et la duree d'entrainement ne sont pas testes.

## 7. Couts de la chaine complete

Construction sur tout le flux de 6 362 620 transactions, une seule mesure ; memoire : pic des allocations Python.

| Modele | Construction (s) | Par 1000 transactions (ms) | Pic memoire (Go) | Entrainement (s) | Inference (ms par 1000) | Taille (Ko) | Chaine complete (ms par 1000) |
|---|---|---|---|---|---|---|---|
| E0 B | 2,6 | 0,41 | 1,2 | 3,5 | 1,98 | 579 | 2,4 |
| E0+ | 15,7 | 2,46 | 1,8 | 13,3 | 2,54 | 551 | 5,0 |
| E1 | 110,0 | 17,29 | 5,9 | 3,7 | 3,27 | 377 | 20,6 |
| E2 | 147,2 | 23,14 | 7,7 | 40,9 | 6,50 | 75 | 29,6 |

E1 coute environ sept fois plus de construction et trois fois plus de memoire que E0+, pour une AP identique. L'entrainement de E0+ (13,3 s) est plus long que celui de E1 parce que son reglage choisi garde toutes les 2,6 millions de lignes avec un poids de 523 sur les fraudes, alors que E1 sous echantillonne. Les temps d'entrainement de E0 B, E1 et E2 viennent d'executions faites sur d'autres machines (Colab, Kaggle) : ils ne se comparent qu'a titre indicatif. Ceux de construction viennent de ce notebook.

## 8. Ce que ca change pour la conclusion du PFA

* Le gain de E1 sur E0 B (+0,21 d'AP) est reel dans PaySim, mais il est reproduit par un indicateur unique : on ne peut pas attribuer ce gain a la structure du graphe au sens des voisins, des fenetres ou des compteurs.
* Dans PaySim, le beneficiaire d'un transfert frauduleux est presque toujours un compte jamais vu. Cela peut tenir a la facon dont le simulateur genere les fraudes, ce que ces experiences ne testent pas : aucune conclusion sur des donnees reelles.
* E2 n'est pas montre meilleur que E0 B, et E0+ le depasse de 0,18 a 0,21 d'AP : sur ces donnees, un modele graphe appris ne fait pas mieux que l'indicateur simple, avec un cout de construction bien plus eleve.
* La confirmation exige une periode ou un jeu de donnees nouveau (R11), non fait ici.

## 9. Limites

* PaySim reste un simulateur. Le test a servi six fois : tout est exploratoire. Six jours utiles : pas d'intervalle de confiance.
* L'ordre des transactions a l'interieur d'un step est celui des identifiants (hypothese du simulateur).
* La meme machine n'a pas servi pour tous les temps d'entrainement.
* Le manifeste ne contient pas l'empreinte du fichier de donnees (champ vide) : elle est verifiee au chargement du notebook (SHA-256 commencant par 16910f90).
* L'audit de E2 est court : il ecarte quelques explications simples mais n'en etablit aucune.

## 10. Fichiers

Sorties : `reports/e0plus/`, `reports/e2_audit/`, `reports/s7/` (comparaison, flux, calibration, erreurs, couts, journal des tests), `reports/manifest_s7.json`, `models/e0plus/`. Code : `src/e0plus.py`, `src/flux.py`, `src/calibration.py`, `src/erreurs.py`, `src/audit_e2.py`, `src/couts.py`, `src/comparaison_s7.py`, `src/manifeste_s7.py`, `src/s7.py`. Notebook : `notebooks/07_s7_e0plus_flux_calibration_erreurs_couts.ipynb`.
