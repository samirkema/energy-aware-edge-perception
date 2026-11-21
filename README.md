# Energy-Aware Parallel Inference for Real-Time Edge Perception

Projet de Parallel Programming (NTU CSIE). Il s'agit d'optimiser des détecteurs légers (YOLO26n, YOLO11n...) avec TensorRT FP16/INT8, un pipeline CUDA multi-flux et un contrôleur adaptatif, puis de mesurer le compromis **précision / latence / énergie**.
La proposition complète est dans `Research_Project_Proposal.docx`.

## Contenu

| Dossier | Contenu |
|---|---|
| `evaluation/` | Workflow d'évaluation : mAP, latence, FPS, énergie, statistiques, graphiques. Voir [evaluation/README.md](evaluation/README.md) |
| `models/weights/` | Poids officiels YOLO26n et YOLO11n pré-entraînés sur COCO |
| `scripts/download_data.sh` | Télécharge COCO val2017, VisDrone2019-VID val et MOT17 dans `data/` |
| `DATASETS.md` | Choix des datasets et rôle de chacun |
| `results/` | Résultats (CSV, `report.md`, figures) |

## Démarrage rapide

```bash
pip3 install -r evaluation/requirements.txt
bash scripts/download_data.sh            # ≈ 5 Go
python3 evaluation/run.py info           # matériel, compteurs d'énergie, datasets
python3 evaluation/run.py accuracy --weights models/weights/yolo26n.pt --dataset coco
python3 evaluation/run.py perf     --weights models/weights/yolo26n.pt --dataset visdrone
python3 evaluation/run.py stream   --weights models/weights/yolo26n.pt --dataset visdrone --pipeline threaded --fps 30 0
python3 evaluation/run.py report   --baseline yolo26n-pytorch-fp32-640
```

## Premiers résultats : précision sur COCO val2017 (5 000 images)

| Modèle | mAP@0.5:0.95 | mAP@0.5 |
|---|---|---|
| YOLO26n (avec NMS) | 0,402 | 0,558 |
| YOLO26n (sans NMS, `--nms-free`) | 0,401 | 0,556 |
| YOLO11n | 0,387 | 0,541 |

## Premières mesures de vitesse (MacBook Air M2, sur batterie, VisDrone, 6 runs) — indicatives

| Modèle | Image par image (`perf`) | Flux saturé, séquentiel | Flux saturé, pipeline 3 threads |
|---|---|---|---|
| YOLO26n | 15,7 ms, 64 FPS | 65 FPS, p95 22 ms | 85 FPS (×1,29), p95 61 ms |
| YOLO11n | 16,1 ms, 62 FPS | 75 FPS, p95 19 ms | 74 FPS (×0,99), p95 76 ms |

Le pipeline ne fait gagner du débit qu'au prix de la latence (les images attendent dans les files), et seulement quand le GPU n'est pas déjà le goulot. À 30 fps, les deux modes tiennent la cadence sans perte. Détails dans `results/report.md`.

Les chiffres définitifs (latence, énergie) sont à mesurer sur le portable NVIDIA : le Mac ne dispose ni de CUDA, ni de TensorRT, ni de compteur d'énergie.
