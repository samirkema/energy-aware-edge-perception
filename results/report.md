# Rapport d'évaluation

## Précision

| Configuration | Dataset | Images | mAP@0.5:0.95 | mAP@0.5 | mAP petits objets |
|---|---|---|---|---|---|
| yolo26n-pytorch-fp32-640 | coco | 5000 | 0.402 | 0.558 | 0.196 |
| yolo11n-pytorch-fp32-640 | coco | 5000 | 0.387 | 0.541 | 0.195 |
| yolo26n-pytorch-fp32-640-e2e | coco | 5000 | 0.401 | 0.556 | 0.197 |


_Wilcoxon : nécessite au moins 6 runs appariés. Énergie « — » : aucun compteur disponible (ex. macOS)._