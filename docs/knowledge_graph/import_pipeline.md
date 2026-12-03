# Import et réimport

1. Lecture du CSV, empreinte SHA-256 et validation complète avant connexion.
2. Création idempotente des six contraintes, hors transaction de données.
3. Construction de tous les nœuds et relations en mémoire pour 1 500 tirs.
4. Une transaction atomique, divisée en UNWIND de 250 objets : tous les nœuds
   d'abord, toutes les relations ensuite ; clés et valeurs paramétrées.
5. MERGE des entités et des relations. Les noms de labels/relations viennent
   uniquement du schéma interne, jamais d'un utilisateur.
6. Commit ou rollback de toutes les données ; journalisation et résumé JSON.
7. Validation indépendante par tests et génération de preuves.

Réexécuter la commande sur le même CSV conserve les effectifs et relations.
Un CSV différent crée un namespace différent : aucune suppression implicite.
Pour une reconstruction logique, utiliser une nouvelle version du CSV ou,
après évolution sémantique de l'adaptateur, incrémenter footmind:v1 dans le code.
Les anciens namespaces restent disponibles ; leur archivage/suppression doit
être une opération d'administration explicitement décidée. Aucun script de
purge automatique n'est fourni. Exécuter un seul importeur à la fois : la
déduplication des relations par MERGE est validée pour réimport séquentiel.
