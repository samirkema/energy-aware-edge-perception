# Workflow d'évaluation

Ce workflow mesure les **6 critères de la proposition** (section 6) pour n'importe quelle configuration (modèle × backend × précision × résolution) :
latence, débit (FPS), speed-up, énergie par image, réduction d'énergie, précision (mAP).

```
evaluation/
  run.py              CLI : info | accuracy | perf | stream | report
  bench/datasets.py   COCO val2017, VisDrone2019-VID, MOT17 (+ conversion des annotations au format COCO)
  bench/detectors.py  interface Detector + implémentation Ultralytics (YOLO26, YOLO11...)
  bench/timing.py     chrono par image : CUDA events (GPU NVIDIA), sinon horloge + synchronisation
  bench/energy.py     énergie GPU (NVML) et CPU (RAPL, Linux)
  bench/accuracy.py   mAP avec pycocotools
  bench/perf.py       runs répétés latence / FPS / énergie, une image à la fois
  bench/streaming.py  interface StreamingDetector (submit / get) pour les pipelines qui chevauchent les images
  bench/pipelines.py  pipeline de référence à 3 étages en threads (pré / GPU / post)
  bench/stream.py     benchmark « caméra » : latence de bout en bout, débit, images perdues
  bench/report.py     statistiques, tests appariés, graphiques, report.md
results/              (créé automatiquement) CSV, JSON de prédictions, figures, report.md
```

## Installation

```bash
pip3 install -r evaluation/requirements.txt
```

Sur le portable NVIDIA (Ubuntu), pour que RAPL (énergie CPU) soit lisible sans root :

```bash
sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj
```

Vérifier ce qui est détecté (GPU, compteurs d'énergie, datasets) :

```bash
python3 evaluation/run.py info
```

## 1. Précision : `accuracy`

```bash
python3 evaluation/run.py accuracy --weights models/weights/yolo26n.pt --dataset coco
```

- `--dataset coco` : mAP sur les 5 000 images de val2017, sur les 80 classes. **C'est la référence.**
- `--dataset visdrone` : classes VisDrone ramenées vers COCO (person, bicycle, car, motorcycle, bus, truck). Les tricycles et les zones « ignored » ne comptent ni comme bonnes ni comme fausses détections.
- `--dataset mot17` : classe `person` uniquement, sur les 7 séquences `train` (les seules annotées).
- `--limit N` : sous-ensemble rapide pour tester (N images, ou N frames par séquence).
- Le seuil de confiance est de **0,001** par défaut, comme le veut le protocole mAP. Ne pas le changer pour une mesure de précision.

Les résultats sont ajoutés à `results/accuracy_summary.csv`, et les prédictions brutes sont dans `results/accuracy/<tag>__<dataset>.json`.

## 2. Latence, débit, énergie : `perf`

```bash
python3 evaluation/run.py perf --weights models/weights/yolo26n.pt --dataset visdrone --runs 10 --frames 1000 --warmup 100
```

Pour chaque run :
1. on traite `--warmup` images (100 par défaut), qui sont **ignorées** ;
2. on chronomètre `--frames` images une par une, pendant que les compteurs d'énergie couvrent exactement cette fenêtre ;
3. on écrit une ligne dans `results/perf_summary.csv` et le détail image par image dans `results/perf/<tag>/<dataset>/run_XX.csv`.

Points importants :
- **Les images sont chargées en RAM avant la mesure** (`--preload`, 300 images par défaut, réutilisées en boucle). On mesure donc le modèle (pré-traitement + inférence + post-traitement), pas la lecture disque. L'étage de capture fait partie du pipeline parallèle et se mesure à part.
- `--seq` choisit la séquence, ou en lance plusieurs d'affilée. Exemple MOT17 : `--seq MOT17-04-FRCNN MOT17-05-FRCNN MOT17-13-FRCNN` (caméra fixe, caméra portée, caméra dans un bus).
- `--power-mode` est une simple étiquette enregistrée dans les résultats (`AC`, `battery`, `cap-60W`...). Le réglage lui-même se fait avant le lancement, par exemple `sudo nvidia-smi -pl 60`.
- `--cooldown 30` ajoute une pause entre deux runs, pour limiter l'effet de la chauffe.
- Colonnes principales : `latency_mean_ms`, `latency_p95_ms`, `cuda_event_mean_ms`, `pre/infer/post_mean_ms`, `fps`, `energy_gpu_J_per_frame`, `energy_cpu_J_per_frame`, `energy_total_J_per_frame`, `gpu_power_avg_W` et la température GPU au début et à la fin.

## 3. Pipelines et flux vidéo : `stream`

`perf` traite les images une par une : un pipeline qui chevauche plusieurs images (multi-flux CUDA, étages en threads) ne peut pas y montrer son gain. `stream` simule une caméra :

```bash
python3 evaluation/run.py stream --weights models/weights/yolo26n.pt --dataset visdrone \
    --pipeline threaded --fps 30 60 0 --runs 10 --frames 1000
```

- `--fps 30` : l'image *k* arrive à t0 + k/30. Comme une vraie caméra ne garde que sa dernière image, une image est **perdue** si une plus récente est déjà arrivée quand le pipeline peut la prendre, ou si `--max-inflight` images (4 par défaut) sont déjà dans le pipeline.
- `--fps 0` : saturation, les images sont envoyées dès que le pipeline les accepte. Donne le débit maximal et la latence sous pleine charge.
- **Latence de bout en bout** = sortie des détections − arrivée de l'image, attente comprise. On mesure aussi le **débit** réellement traité, le **taux d'images perdues** et l'énergie par image traitée.
- `--pipeline` :
  - `sequential` : n'importe quel détecteur (`--detector` compris), sans chevauchement. C'est la référence ;
  - `threaded` : pipeline de référence à 3 étages, chacun dans son thread, reliés par des files bornées (`--depth`). Pré-traitement CPU | upload + réseau + NMS sur GPU (flux CUDA dédié) | copie des résultats. Mêmes détections que `sequential`, seul l'ordonnancement change ;
  - `module:Classe` : le pipeline de l'équipe (voir plus bas).
- Résultats : `results/stream_summary.csv` (une ligne par run) et `results/stream/<tag>/<pipeline>-<arrivée>/<dataset>/run_XX.csv` (image par image : latence, perdue ou non, mode, temps par étage).

Le rapport compare chaque pipeline au mode `sequential` pour le même modèle et la même arrivée (gain de débit, rapport de latence, test t apparié) et trace le compromis **débit vs latence p95**.

## 4. Rapport : `report`

```bash
python3 evaluation/run.py report --baseline yolo26n-pytorch-fp32-640
```

Le rapport `results/report.md` contient :
- la précision par configuration ;
- latence, p95, FPS et énergie (**moyenne ± écart-type** sur les runs) ;
- pour chaque configuration : **speed-up**, **réduction d'énergie** et **test t apparié + Wilcoxon** (Wilcoxon à partir de 6 runs) par rapport à la baseline ;
- les figures dans `results/figures/` : barres avec IC 95 %, boxplot de latence, speed-up, **Pareto mAP vs énergie** (ou vs latence si l'énergie n'est pas mesurable).

## Brancher un pipeline qui chevauche les images (multi-flux, contrôleur adaptatif)

```python
# my_pipeline.py
from bench.detectors import Detections

class StreamYolo:
    def __init__(self, weights, imgsz=640, device="cuda:0", conf=0.25, **kw):
        self.name, self.device = "yolo26n-trt-3streams", device
    def submit(self, frame_id, img_bgr):        # rend la main vite ; peut bloquer si le pipeline est plein
        ...
    def get(self, timeout):                     # prochaine image terminée (ordre quelconque) ou None
        return frame_id, Detections(xyxy=..., conf=..., cls=..., meta={"mode": "int8-480"})
    def close(self): ...
    def info(self):
        return {"model": self.name, "backend": "tensorrt", "pipeline": "trt-3streams"}
```

```bash
PYTHONPATH=. python3 evaluation/run.py stream --pipeline my_pipeline:StreamYolo --weights yolo26n.engine --precision int8 --fps 30 0
```

Un **contrôleur adaptatif** indique dans `meta["mode"]` la configuration choisie pour chaque image : elle est journalisée image par image, et la part de chaque mode apparaît dans la colonne `modes` du résumé. `bench/pipelines.py` sert de modèle de départ.

## Nommer les configurations (`--tag`)

Par défaut, le tag est `<modèle>-<backend>-<précision>-<imgsz>`, par exemple `yolo26n-tensorrt-int8-640`. **Le même tag doit être utilisé pour `accuracy` et `perf`**, sinon le graphique de Pareto ne peut pas relier les deux mesures.

Le backend se déduit de l'extension des poids : `.pt` (PyTorch), `.onnx` (ONNX Runtime), `.engine` (TensorRT), `.mlpackage` (CoreML). La précision se donne avec `--half` ou `--precision int8`, car un moteur TensorRT ne dit pas lui-même s'il est en INT8.

### YOLO26 : avec ou sans NMS (`--nms-free`)

Par défaut, Ultralytics fait tourner YOLO26 avec sa tête « one-to-many » **suivie d'un NMS**, exactement comme YOLO11. Le mode **sans NMS** (tête « one-to-one ») ne s'active qu'avec `--nms-free`, et le tag reçoit alors le suffixe `-e2e`. Pour mesurer le coût du NMS, évaluer les deux variantes. Sur COCO val2017, les deux donnent le même mAP : 0,402 avec NMS, 0,401 sans.

## Brancher le pipeline de l'équipe optimisation

N'importe quel pipeline peut être évalué tel quel s'il expose cette interface :

```python
# my_pipeline.py
from bench.detectors import Detections

class FastYolo:
    def __init__(self, weights, imgsz=640, device="cuda:0", conf=0.25, **kw):
        self.name, self.device, self.conf = "yolo26n-fused", device, conf
        ...
    def predict(self, img_bgr):                     # np.ndarray HxWx3 BGR
        ...
        return Detections(xyxy=..., conf=..., cls=...)   # cls = index COCO 80 (0 = person)
    def info(self):
        return {"model": self.name, "backend": "tensorrt+cuda-preproc"}
```

```bash
PYTHONPATH=. python3 evaluation/run.py perf --detector my_pipeline:FastYolo --weights yolo26n.engine --precision int8 --dataset visdrone
```

## Plan d'expériences type

```bash
# Baselines FP32 (PyTorch), à faire sur le portable NVIDIA
for m in yolo26n yolo11n; do
  python3 evaluation/run.py accuracy --weights models/weights/$m.pt --dataset coco
  python3 evaluation/run.py perf     --weights models/weights/$m.pt --dataset visdrone --runs 10
  python3 evaluation/run.py perf     --weights models/weights/$m.pt --dataset mot17 --seq MOT17-04-FRCNN MOT17-13-FRCNN --runs 10
  python3 evaluation/run.py stream   --weights models/weights/$m.pt --dataset visdrone --pipeline sequential --fps 30 0 --runs 10
  python3 evaluation/run.py stream   --weights models/weights/$m.pt --dataset visdrone --pipeline threaded   --fps 30 0 --runs 10
done
# Puis chaque version optimisée (.engine FP16/INT8...) avec les mêmes commandes, et :
python3 evaluation/run.py report --baseline yolo26n-pytorch-fp32-640
```

## Limites connues

- **Mac (Apple Silicon)** : aucun compteur d'énergie, donc l'énergie apparaît en NaN. Il n'y a pas non plus de CUDA events : la latence est mesurée à l'horloge avec `torch.mps.synchronize()`. Le Mac sert à développer et tester le workflow. **Les chiffres du rapport final doivent venir du portable NVIDIA.**
- L'énergie NVML est celle de **toute la carte** pendant la fenêtre de mesure, y compris la consommation au repos. Pour comparer des configurations, on garde les mêmes conditions : même mode d'alimentation, GPU refroidi, pas d'autre programme lourd en parallèle.
- Les mAP VisDrone et MOT17 servent à **comparer les configurations entre elles**. Ils ne sont pas comparables aux classements officiels de ces benchmarks, à cause de la correspondance de classes.
- Le pipeline `threaded` n'a été testé que sur le Mac (MPS). Son code CUDA (mémoire épinglée, flux dédié, événement de fin) est à valider sur le portable NVIDIA.
- Pour la calibration INT8, utiliser des images de **COCO train2017** et jamais val2017, sinon le mAP est biaisé.
