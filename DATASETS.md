# Datasets pour l'évaluation des performances

Choisis pour coller à la proposition (*Energy-Aware Parallel Inference for Real-Time Edge Perception*).
Le workflow d'évaluation mesure trois choses : **précision**, **latence/débit**, **énergie**.

## 1. Datasets retenus

| Rôle | Dataset | Taille | Ce qu'on mesure | Source |
|---|---|---|---|---|
| Test rapide / CI du workflow | **COCO8** (8 images) et **COCO128** (128 images) | 1 Mo / 7 Mo | Vérifier que le pipeline tourne de bout en bout, sans viser de chiffres | `coco8.yaml`, `coco128.yaml` (Ultralytics) |
| **Précision de référence** | **COCO val2017** (5 000 images, 80 classes) | ~1 Go images + annotations | mAP@0.5 et mAP@0.5:0.95 avec `pycocotools`, avant/après FP16/INT8 | images.cocodataset.org (`val2017.zip`, `annotations_trainval2017.zip`) |
| Calibration INT8 | **500 images de COCO train2017** | sous-ensemble | Entrée de la calibration TensorRT | Ne pas les prendre dans val2017 (sinon le mAP est biaisé) |
| Charge "drone" (images) | **VisDrone2019-DET** val (548 images) | ~2 Go pour train+val+test-dev | Latence/énergie sur petits objets denses ; mAP sur classes communes (voir 3) | `VisDrone.yaml` (Ultralytics, conversion YOLO automatique) |
| Charge "drone" (vidéo) | **VisDrone2019-VID** val (7 séquences, ~2 800 images) | ~1,5 Go | Pipeline temps réel, multi-flux (1/2/4), contrôleur adaptatif (mouvement de caméra, scènes statiques et chargées) | github.com/VisDrone/VisDrone-Dataset (pas fourni par Ultralytics) |
| Charge "sol" (vidéo, hors drone) | **MOT17** (14 séquences de rue, 1080p/640p, 14–30 fps, caméras fixes et mobiles) | ~5,9 Go (≈ 2 Go après dédoublonnage) | Latence/énergie sur vidéo au sol ; contrôleur adaptatif (caméra fixe = scène statique, caméra portée = mouvement) ; précision sur la classe `person` (boîtes annotées à la main, train) | motchallenge.net/data/MOT17.zip (licence CC BY-NC-SA 3.0) |
| Pose 6D (F2G-Pose) | **ROPE** (sous-ensemble) | à voir selon le dépôt F2G-Pose | IoU50 AUC (référence publiée : 27,8), erreur de rotation | Lien dans le dépôt / la page F2G-Pose |

## 2. Recommandation : par où commencer

1. **COCO8**, pour construire et déboguer le harness (CUDA events + NVML + RAPL) en quelques secondes.
2. **COCO val2017**, la référence de précision : c'est sur ce jeu que se juge l'objectif « garder 90–95 % du mAP ».
3. **VisDrone2019-VID**, la charge réaliste pour les mesures de latence et d'énergie et pour le contrôleur.
4. **MOT17**, la même mesure sur vidéo au sol, pour montrer que les gains ne dépendent pas du cas drone.
5. ROPE seulement quand l'étude F2G-Pose démarre (semaine 3).

### Faut-il créer notre propre dataset ?

**Pas pour la précision.** Annoter à la main des milliers de boîtes demande des jours de travail, et le résultat serait moins fiable et moins comparable à la littérature que COCO, VisDrone ou MOT17.

**Oui pour une petite chose, et ça prend peu de temps :** enregistrer 2 ou 3 vidéos de 1 à 2 minutes avec la webcam du portable de test ou un téléphone, **sans annotation**, par exemple une scène fixe, une scène où l'on marche et une scène chargée. Cela sert à :
- tester le pipeline sur une **vraie caméra en direct** (étage de capture inclus), ce que les datasets en images ne testent pas ;
- vérifier le comportement du contrôleur (saut d'images quand la scène est statique) dans des conditions qu'on contrôle.

Arborescence locale : `data/coco/`, `data/visdrone_vid/`, `data/mot17/`, `data/own_videos/` (à créer).

## 3. Points d'attention

- **Classes VisDrone ≠ COCO.** Les modèles sont pré-entraînés sur COCO. Pour calculer un mAP sur VisDrone sans réentraîner, il faut une table de correspondance : pedestrian/people→person, car, van→car, bus, truck, bicycle, motor→motorcycle. Les classes tricycle et awning-tricycle n'ont pas d'équivalent. Sinon, n'utiliser VisDrone que pour la latence et l'énergie, comme prévu dans la proposition.
- **Même sous-ensemble pour tous les modèles.** YOLO26n, YOLO11n, SSD-Lite et EfficientDet-Lite0 doivent être évalués sur exactement les mêmes images et à la même résolution d'entrée, avec les mêmes seuils de confiance et de NMS.
- **Warm-up.** Ignorer les 50 à 100 premières frames de chaque run, comme indiqué dans la proposition.

## 4. Verdict sur AgiBotWorld2026

**Pas adapté comme dataset d'évaluation principal.**

- **La copie locale ne contient aucune vraie donnée.** git-lfs n'est pas installé : les 57 903 `.mp4` et 736 498 `.jpg` sont des pointeurs LFS d'environ 130 octets. Les 5,5 Go viennent du nombre de fichiers (≈ 800 000) et de `.git` (431 Mo), pas d'images.
- **Ses boîtes ne sont pas une vérité terrain.** Il y a des `bbox` dans `PhysicalReasoning/.../meta/info.json`, mais elles sont générées par un VLM (qwen3.7-plus). Il y a une seule cible par keyframe, en texte libre (« mini-bar cabinet door »), avec un statut de revue `pending`. Ce ne sont pas les 80 classes COCO, donc impossible de calculer un mAP fiable.
- **Licence CC BY-NC-SA 4.0** : utilisable pour un projet académique.
- **Ce qui pourrait servir** :
  - les vidéos de la caméra de tête (`top_head`, 640×400) comme flux réaliste pour des mesures de latence et d'énergie (scène intérieure, caméra mobile) ;
  - le flux `head_depth` et les `camera_parameters` pour faire *tourner* F2G-Pose en RGB-D. Il n'y a pas de pose 6D de référence, donc ça ne sert pas à mesurer la précision.
- **Recommandation** : supprimer le clone complet. Si besoin, récupérer seulement 1 ou 2 tâches avec `git lfs` + `sparse-checkout` (voir le README d'AgiBotWorld).

## 5. Autres datasets à regarder

| Dataset | Pourquoi | Priorité |
|---|---|---|
| **UAVDT** | Vidéos de drone (véhicules), complément ou remplacement de VisDrone-VID | Moyenne |
| **DOTA v1.5** / **xView** | Aérien haute résolution, petits objets (configs Ultralytics fournies) ; plutôt pour des boîtes orientées (OBB) | Basse |
| **COCO-O** / **COCO-C** (corruptions) | Robustesse du mAP après INT8 (flou, bruit), lien avec le flou de mouvement des drones | Moyenne |
| **Objects365 val** | Plus de classes et d'objets par image : test de charge pour NMS et post-traitement | Basse |
| **REAL275 / CAMERA25 (NOCS)** | Benchmark standard de pose 6D par catégorie, si ROPE est difficile à obtenir pour F2G-Pose | Haute (pour la partie pose) |
| **Wild6D** | Pose 6D par catégorie en RGB-D « in the wild », alternative à ROPE | Moyenne |

## 6. Modèles YOLO dans ce dossier

- `models/weights/yolo26n.pt` (2,57 M params) et `models/weights/yolo11n.pt` (2,62 M params) : poids officiels pré-entraînés sur COCO, testés sur `data/samples/bus.jpg` (MPS sur le Mac : OK).
- `models/ultralytics/` : clone du dépôt officiel (v8.4.216), utile pour lire le code. La librairie utilisée à l'exécution est celle installée par `pip` (même version).
- **YOLO26 est sans NMS** (`end2end: True` dans `yolo26.yaml`), contrairement à YOLO11. Cela change le pipeline parallèle : l'étage NMS (GPU EfficientNMS vs CPU) disparaît pour YOLO26. Comparer les deux modèles est donc intéressant en soi : on mesure le coût du NMS dans la latence et l'énergie.
