# Pothole or Puddle?

Upload a road photo and choose **Scan photo**. The app can highlight several candidate regions: visible cracking, possible repairs or potholes, and possible standing water. If it finds water, it does not apply a defect label to the hidden surface below it. Draw a rectangle to focus the scan or use **Classify selected patch** for the two models’ suggestions on that patch.

## What v3 adds

The earlier prototype classified one selected crop. V3 uses a separate water mask and scans overlapping patches around it. On a wet road this can report cracking next to suspected standing water instead of forcing both observations into a single label.

| Check | Result |
| --- | --- |
| Material classification on date-held-out crops | 60.4% top-1 accuracy (255 crops) |
| Water flagged in the UK development photo replay | 5 of 7 water-covered examples |
| Water falsely flagged in the same replay | 0 of 5 dry pothole/repair examples |

The photo replay is a small development check, not independent field validation. The demo is local and for non-commercial research or evaluation.

## Run on Windows

The [v3.0.0 release ZIP](https://github.com/RaiUsama0/pothole-or-puddle/releases/tag/v3.0.0) contains the full app, trained weights, public sample photos and tests. Download and extract it, then open PowerShell in the folder containing `app.py`. If you already have an older version running, stop it with Ctrl+C first.

If you cloned the repo instead, run `python bootstrap.py` once from the checkout. It downloads and verifies the release ZIP and installs the model weights, samples, template and tests. The extracted release does not need this step.

With Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:5000**. All weights are included, and scans run on your computer. No photo is sent to an external service. A local scan may take a few seconds. Photos must be JPEG, PNG or WebP, under 12 MB and 24 megapixels.

## Surfaces and scope

The material model estimates **asphalt, concrete, gravel, or dirt/mud** and can leave the material uncertain. The selector lets you override it or mark the surface other/mixed. The paved-road defect models are not validated for concrete to the same extent as asphalt; wear on gravel, dirt, cobbles, and mixed surfaces is not labelled as a paved-road crack or pothole when that material is selected or inferred. On those surfaces the app can still flag a possibly obscured region. Snow and ice are not automatically recognised; mark such regions as visibly obscured. No box is a depth, severity, or safety estimate.

## How the models work

- SegFormer provides independent evidence of visible water, bounded to regions with road-like surroundings. Strong water regions mask the defect search. SegFormer does not establish what lies below the water.
- The v2 MobileNetV3 and random forest screen overlapping regions of the remaining visible road. A crack next to a water region can be reported separately. Boxes are candidates, not exact crack maps. Weak or ambiguous cases can abstain.
- A separate random forest on frozen MobileNet image features classifies visible surface material. Lightweight confidence and tile-consistency checks let it abstain.

The surface classifier trained on 383 public [RSCD crops](https://huggingface.co/datasets/rezzzq/RSCD-1million) and scored **60.4% top-1 accuracy on 255 crops from different capture dates**. This is not photo-level accuracy. See `artifacts/surface_metrics.json` for per-class results and `data/surface_manifest.json` for selected crops.

On a small development photo replay the water stage flagged **5/7** water-covered UK examples and **0/5** dry repair/pothole examples. It missed some wet areas and also missed visible dry defects. Those photos informed the design checks, so they are not an independent field benchmark. See `artifacts/photo_replay.csv`. The original mixed-condition user photo was also tested locally but is not in this package.

## Data and licensing

Defect models carry over from v2 and use [RDD2022](https://github.com/sekilab/RoadDamageDetector), [RoadSurvey training annotations](https://huggingface.co/datasets/Kuerser/road-distress-seg-1280), and RSCD. Sample credits are in `data/examples/replay.json`. No training images are included. `train_surface.py` rebuilds the material experiment; it requires curl and network access.

The [NVIDIA SegFormer B0 ADE20K weights](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512), revision `489d5cd81a0b59fab9b7ea758d3548ebe99677da`, are included in float16 storage and loaded as float32 for inference. They are for non-commercial research/evaluation under the complete terms in `licenses/SegFormer-LICENSE.txt`. SegFormer authors: Enze Xie, Wenhai Wang, Zhiding Yu, Anima Anandkumar, Jose M. Alvarez and Ping Luo.

`python -m pytest -q` verifies the public cases and software behavior.
