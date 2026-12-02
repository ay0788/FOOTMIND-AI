# Optimisation xG sur les matchs d’entraînement

La recherche de régularisation n’a pas amélioré le Gradient Boosting historique. Sur les mêmes cinq plis externes, la RMSE moyenne passe de **0,087551** à **0,087926**, soit une hausse de **0,43 %**. La MAE augmente de 0,052723 à 0,052918 et le R² moyen baisse de 0,666212 à 0,663029. Le seuil de gain fixé avant les essais était de 1 % en RMSE moyenne, avec une MAE au plus égale et un intervalle apparié entièrement favorable.

## Résidus hors pli

- Les 214 tirs à 10 m ou moins, répartis sur 154 matchs, représentent 48,8 % de l’erreur quadratique totale. Le biais moyen est de −0,0037 et son signe varie selon le pli. La proximité révèle une dispersion élevée des erreurs. Le contexte défensif et la position du gardien sont des explications possibles, sans identification causale dans ces données.
- La tranche d’xG prédit entre 0,15 et 0,35 contient 199 tirs sur 147 matchs et représente 45,0 % de l’erreur quadratique. Son biais moyen est de −0,0101, avec une sous-estimation dans quatre plis sur cinq. Cette tranche est définie par les prédictions du modèle. Elle ne suffit pas à démontrer qu’une transformation de la cible améliorerait la RMSE.
- Les têtes et les centres ont chacun un biais marginal positif dans quatre plis sur cinq. Leur intersection compte 106 tirs sur 80 matchs et présente un biais moyen de +0,0042, positif dans deux plis sur cinq. Ce croisement exploratoire ne montre pas une surestimation stable des têtes après centre. Les biais spatiaux changent également de signe entre plis. Les essais se sont donc limités à la régularisation.

## Stabilité et recommandation

La procédure candidate améliore un pli, égale la référence sur un pli et dégrade trois plis. La configuration 3, qui modifie seulement `min_samples_split` de 2 à 20, arrive en tête de trois sélections internes. La référence gagne une sélection et la configuration 21 gagne la dernière. La première place en validation interne désigne un réglage pour le pli courant. Elle ne donne pas un score externe indépendant pour le réglage pris isolément.

Sur les prédictions regroupées, l’intervalle à 95 % de RMSE candidate moins référence est de [−0,000220 ; +0,001047]. Il provient de 4 000 rééchantillonnages appariés de matchs. Les prédictions hors pli sont figées dans ce calcul. L’intervalle ne couvre pas l’incertitude liée à un nouvel ajustement ou à une nouvelle saison.

L’écart moyen entre RMSE externe et RMSE d’ajustement est de 0,015219 pour la référence et de 0,017077 pour la procédure candidate. Le pli 3 montre la divergence la plus nette pour le candidat, avec 0,064137 à l’ajustement et 0,092967 sur les matchs écartés. Ce profil est compatible avec du surapprentissage. Les plis groupés excluent le partage de matchs, et les variables utilisées à l’inférence suivent la préparation actuelle. La provenance temporelle de toutes les valeurs de `last_action` demeure une limite de l’audit.

La configuration 0 reste recommandée. Les 320 tirs de test n’ont reçu aucune prédiction pendant cette expérimentation et le modèle de production reste inchangé.

# Phase 2 — Splines et tirs proches

Les 36 configurations supplémentaires ont été évaluées sur les 1 180 tirs d’entraînement. Elles utilisent cinq plis externes et quatre plis internes groupés par match, comme dans la phase 1. Les deux contrôles Gradient Boosting ont été réajustés dans chaque pli avec leurs configurations déjà choisies et leurs RMSE ont été reproduites. Les mêmes plis ayant guidé la formulation des hypothèses, les chiffres ci-dessous sont exploratoires. La règle de décision conserve le seuil de 1 % de gain global, une MAE au plus égale et un intervalle bootstrap global entièrement favorable.

| Procédure | RMSE globale | MAE globale | R² global | RMSE <10 m | MAE <10 m | R² <10 m |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting original | 0,087551 | 0,052723 | 0,666212 | 0,139361 | 0,112284 | 0,543039 |
| Gradient Boosting régularisé, phase 1 | 0,087926 | 0,052918 | 0,663029 | 0,141102 | 0,113468 | 0,532784 |
| Splines Ridge à lien identité | 0,089146 | 0,059079 | 0,654120 | 0,144192 | 0,122111 | 0,526218 |
| GAM fractionnaire à lien logit | 0,086859 | 0,049867 | 0,671725 | 0,139146 | 0,106464 | 0,544057 |
| Ridge sur cible logit | 0,087929 | 0,046472 | 0,663255 | 0,145837 | 0,107899 | 0,508213 |
| Splines Ridge avec interaction géométrique | 0,089165 | 0,059096 | 0,653991 | 0,144178 | 0,122079 | 0,526221 |
| Splines Ridge avec pondération <10 m | 0,089212 | 0,059335 | 0,653369 | 0,142961 | 0,120193 | 0,532835 |

Les métriques du tableau sont les moyennes des scores par pli. Sur les 214 tirs proches de 154 matchs, la RMSE du GB original agrégée sur les tirs vaut 0,144090. Elle diffère de la moyenne par pli puisque les tailles et distributions de ces segments varient entre plis.

Le GAM fractionnaire réduit la RMSE moyenne globale de 0,79 % et la MAE de 5,42 %. Il améliore la RMSE globale dans quatre plis sur cinq et celle des tirs proches dans trois plis sur cinq. Sa RMSE agrégée baisse de 0,000752. L’intervalle bootstrap global par match à 95 % est [−0,003453 ; +0,001880] et l’intervalle proche est [−0,008445 ; +0,007454]. La MSE diminue sur 165 des 293 matchs au total et sur 88 des 154 matchs qui comportent des tirs proches. La RMSE moyenne passe de 0,090632 à 0,089736 entre 10 et 18 m, et de 0,033124 à 0,030821 au-delà de 18 m. Les intervalles sont descriptifs, non ajustés pour les comparaisons multiples et conditionnés aux prédictions hors pli. Les sélections internes du GAM ont toutes choisi la borne supérieure `C=10`, avec trois nœuds dans quatre plis et cinq nœuds dans le dernier. La comparaison porte sur cette grille limitée.

Les splines sont quadratiques et utilisent 3 ou 5 nœuds, réajustés sur chaque sous-ensemble d’entraînement. Le GAM à réponse fractionnaire utilise l’entropie croisée pénalisée sur les xG d’origine et renvoie des valeurs bornées. Ridge-logit ramène les valeurs aux bornes de [0,0001 ; 0,9999] avant transformation puis revient à l’échelle xG avant toute mesure. Les sept zéros sont ainsi traités et la cible d’entraînement ne contient aucun 1. Le Ridge-logit améliore la MAE mais aggrave la RMSE globale de 0,43 % et la RMSE proche de 4,65 %. Les prédictions brutes à lien identité dépassent les bornes pour 89 à 91 tirs selon la variante, contre quatre pour la référence et zéro pour les deux méthodes à retour logistique.

L’interaction à un terme et la pondération modérée n’améliorent pas la RMSE des tirs proches face à la V1. Un modèle ajusté séparément par zone aurait approximativement 130 tirs proches par apprentissage interne. Nous avons privilégié des modèles ajustés sur tous les tirs. Ces résultats sont compatibles avec une limite des variables disponibles pour expliquer la dispersion à courte distance. Ils n’établissent pas que cette erreur est irréductible.

**Décision.** Conserver la V1. Garder le GAM fractionnaire comme candidat exploratoire pour une éventuelle validation ultérieure. Le jeu de test n’a pas été évalué et aucun modèle n’a été sérialisé.

# Phase 3 — Validation historique du candidat figé

**Recommandation finale : KEEP BASELINE.** Le GAM améliore la MAE sur le test historique, mais sa RMSE augmente de 1,17 %, son R² baisse et l’incertitude ne permet pas d’établir un gain sur le critère principal. La V1 reste le modèle de production.

## Choix et vérification du candidat

La sélection groupée à cinq plis sur les seuls 1 180 tirs de 293 matchs a retenu trois nœuds par terme et `C=10` parmi les six configurations GAM déjà définies. La RMSE, la MAE et le R² de cette sélection sont 0,086537, 0,049597 et 0,673632. Ces valeurs servent au choix de configuration. L’estimation comparable de la procédure de sélection provient de la CV imbriquée de phase 2. La valeur `C=10` était la borne supérieure de la grille. Aucun nouveau réglage n’a été essayé.

Le GAM estime la moyenne de l’xG Understat par la sigmoïde de la somme de deux termes B-spline quadratiques (distance et angle), d’un terme minute/90 et des effets codés en indicatrices de situation, type de tir et dernière action. Les nœuds par quantiles sont appris à chaque ajustement, avec extrapolation constante. Les valeurs absentes sont imputées à `Unknown`, après le recodage des dernières actions ambiguës par la préparation existante. Dans le pipeline, une catégorie inconnue donne un bloc d’indicatrices nul.

La perte fractionnaire est la moyenne de `logaddexp(0, eta) - y * eta`, plus `||beta||² / (2 C n)`. L’interception n’est pas pénalisée. Deux étiquettes de poids `1-y` et `y` sur chaque ligne donnent exactement cette perte. Les poids totalisent le nombre de tirs et les cibles 0 et 1 sont admises. L-BFGS-B a convergé en 41 itérations sur 1 000. L’objectif pénalisé final vaut 0,301898 et la norme infinie du gradient recalculée vaut 0,00007473 sous la tolérance 0,0001. Le lien logistique maintient les prédictions dans [0,1].

## CV et test historique

| Évaluation | V1 RMSE | V1 MAE | V1 R² | GAM RMSE | GAM MAE | GAM R² |
|---|---:|---:|---:|---:|---:|---:|
| CV externe de phase 2 | 0,087551 | 0,052723 | 0,666212 | 0,086859 | 0,049867 | 0,671725 |
| Test brut | 0,089103 | 0,053099 | 0,720848 | 0,090149 | 0,051325 | 0,714255 |
| Test borné | 0,089103 | 0,053097 | 0,720849 | 0,090149 | 0,051325 | 0,714255 |

Les 320 tirs de 74 matchs sont ceux du test historique, qui avait déjà servi à évaluer la V1. Les réglages du GAM étaient figés avant la comparaison. Ce test ne constitue pas une validation entièrement indépendante du processus de développement.

L’écart brut de RMSE GAM moins V1 est +0,001046, avec un IC à 95 % de [−0,005137 ; +0,006897] sur 4 000 rééchantillonnages appariés de matchs. Le bornage donne +0,001046, IC [−0,005137 ; +0,006898]. Il corrige une prédiction de la V1. Les prédictions du GAM sont toutes dans [0,1] avant bornage. Les intervalles sont conditionnés aux modèles ajustés.

| Segment de test | Tirs | RMSE brute V1 | RMSE brute GAM |
|---|---:|---:|---:|
| <10 m | 71 | 0,149666 | 0,154173 |
| 10–18 m | 129 | 0,083341 | 0,081505 |
| >18 m | 120 | 0,021250 | 0,021607 |
| OpenPlay | 248 | 0,089884 | 0,092516 |
| FromCorner | 51 | 0,093884 | 0,089811 |
| SetPiece | 14 | 0,076133 | 0,067769 |
| DirectFreekick | 4 | 0,016922 | 0,007032 |
| Penalty | 3 | 0,041423 | 0,026174 |

Sur les 71 tirs proches de 46 matchs, la MAE passe de 0,118900 à 0,119394 et le R² de 0,589476 à 0,564384. Les effectifs des catégories rares limitent les interprétations. Le R² de la catégorie Penalty est indéfini, car sa cible est constante. Les tables complètes figurent dans le notebook et `reports/performance_optimization/experimental_models/gam_metrics.json`.

## Coût et intégration

| Mesure | V1 | GAM |
|---|---:|---:|
| Ajustement unique, prétraitement inclus | 175,2 ms | 36,6 ms |
| Prédiction d’un tir, médiane | 5,52 ms | 6,17 ms |
| Prédiction du lot de 320 tirs, médiane | 6,70 ms | 6,40 ms |
| Taille du fichier joblib | 89 037 octets | 6 076 octets |

Le temps V1 provient d’un réajustement de sa configuration historique, dont les prédictions d’entraînement ont été comparées à l’artefact de production. Les temps d’inférence sont des mesures locales de `model.predict()` après échauffement, médianes de 41 appels. Le modèle rechargé a reproduit exactement les prédictions GAM sur les 1 180 tirs d’entraînement. Le vocabulaire des catégories correspond à celui de la V1. Le `predict_xg()` original a été exercé avec un chargeur substitué en mémoire sur trois scénarios, dont une action omise et une action ambiguë. Le notebook présente les contributions centrées de distance et d’angle et le support des observations.
