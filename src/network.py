"""Orchestration de l'entraînement, de la validation et de l'inférence PyTorch.

Responsabilités :
    - Boucle d'entraînement avec loss adaptée au déséquilibre (BCEWithLogitsLoss + pos_weight).
    - Suivi de la métrique officielle (HTER / note perf.sh) à chaque époque.
    - Sauvegarde du meilleur checkpoint sur HTER validation + logs + courbes.
    - Inférence sur db_test.raw et export vérifié de predictions.txt.
"""
