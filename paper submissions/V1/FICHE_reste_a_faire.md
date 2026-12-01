# Fiche — ce qui reste pour terminer le rapport

**Soumission : vendredi 04/12/2026 à 23:59** (OpenReview, un PDF par équipe, template PPoPP2026, 10 pages hors références et annexes).

Les brouillons sont dans [`parts/`](parts/), le plan dans [`0_Plan_V1.docx`](0_Plan_V1.docx), le détail en anglais dans [`7_Remaining_work.docx`](7_Remaining_work.docx). Cocher au fur et à mesure.

## 1. Mesures (bloquant)

- [ ] **MoE batché dans le dépôt** : code, vérification d'équivalence avec l'original (écart max), temps par étape, latence de bout en bout, énergie, AUC50. → remplit 3.4 et les tableaux 2–4.
- [ ] **Expérience de scalabilité** (exigée par le cours) : batch des objets d'une image (`docs/NEXT_OPTIMIZATIONS.md`, Task 1). Objets/s, latence par image et J/objet pour un batch de 1, 2, 4, 8, 16. → Fig. 3.
- [ ] **Ablation cumulative finale**, sur une seule machine et une seule session, en ordre alterné, 6 runs par configuration, avec la nouvelle mesure d'énergie (traces sauvegardées) : base → + prétraitement GPU → + RADIO TensorRT → + MoE batché → + batch par image. → Tableau 2b, Fig. 2.
- [ ] **Choisir la plateforme de F2G-Pose** (T4 Colab/Kaggle ou laptop RTX) et l'écrire dans le tableau 1.
- [ ] *Optionnel si le temps le permet* : pipeline CPU/GPU pour F2G-Pose (Task 2) ; chaîne détecteur + F2G-Pose mesurée sur un seul GPU (remplace l'estimation de 4.5) ; mesure des fréquences GPU pour expliquer l'accélération de fusion/DGCNN.

## 2. Figures

- [ ] Fig. 1 — vue d'ensemble du système (chaîne drone ; couleurs CPU / PyTorch GPU / TensorRT).
- [ ] Fig. 2 — temps par étape en barres empilées (données prêtes pour base vs optimisé ; ajouter le MoE).
- [ ] Fig. 3 — courbe de scalabilité (après la mesure).
- [ ] Fig. 5 — énergie YOLO11n : panneau B seul, sans le bandeau « preliminary ».
- [ ] Fig. 6 — budget drone : images/s en fonction du nombre d'objets par image, avec la ligne d'exigence.
- [ ] Toutes les figures en PDF/vectoriel, lisibles en double colonne.

## 3. Rédaction

- [ ] Remplir tous les **[TBD]** des parties ; résumé de moins de 250 mots.
- [ ] Travaux liés : 3 à 5 références **vérifiées** sur la perception embarquée sur drone ; vérifier Clipper, Nexus, Clockwork, INFaaS, REEF dans leurs articles ; bibliographie complète (auteurs, conférence, année).
- [ ] Vérifier les chiffres publiés de F2G-Pose (28 FPS pose seule sur RTX 4090, AUC50 28.19) : une source et une valeur pour chacun.
- [ ] Deux sources citables pour le budget drone (10 m/s → 1 m par 100 ms ; 5–15 W).
- [ ] YOLO11n : expliquer l'écart d'inférence Ultralytics 0.85 ms vs trtexec 1.57 ms, ou ne pas affirmer la part du NMS (39 %).
- [ ] Paragraphe limites, et « énergie GPU seulement » partout où une énergie est donnée.

## 4. Soumission

- [ ] Overleaf avec le template PPoPP2026, mode anonyme, numéros de ligne visibles, 10 pages max.
- [ ] Anonymat : aucun nom, aucun lien vers le dépôt ou un GitHub perso, aucun chemin ou nom d'utilisateur dans les figures ou le texte.
- [ ] OpenReview : comptes de tous les membres activés ; un représentant soumet (titre, mots-clés, TL;DR, résumé, PDF).
- [ ] Relecture finale : chiffres cohérents avec les tableaux, toutes les figures référencées, unités et chiffres significatifs homogènes.

## 5. Après la soumission

| Date | Étape |
|---|---|
| 05–07/12 | Chaque membre relit et note un article |
| 08–10/12 | Rebuttal |
| 11–12/12 | Discussion avec les relecteurs |
| 13/12 | Décision |
| 15/12 | Poster (PDF) |
| 18/12 | Version finale (noms + section *Workload Distribution*), publication du code avec scripts et matériel utilisé, journée de conférence |
