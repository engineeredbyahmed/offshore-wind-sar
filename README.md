| Radar signatures | Wind and power |
|:---:|:---:|
| [![Seagreen and Moray West radar signatures](https://raw.githubusercontent.com/engineeredbyahmed/engineeredbyahmed/main/Offshore-Wind-Radar.png)](https://raw.githubusercontent.com/engineeredbyahmed/engineeredbyahmed/main/Offshore-Wind-Radar.png) | [![Wind speed and net power generation](https://raw.githubusercontent.com/engineeredbyahmed/engineeredbyahmed/main/Offshore-Wind-Power.png)](https://raw.githubusercontent.com/engineeredbyahmed/engineeredbyahmed/main/Offshore-Wind-Power.png) |

# Offshore wind turbine status from Sentinel-1 radar

Can a satellite snapshot tell us which offshore turbines are spinning? I trained a classifier on Seagreen in Scotland and tested whether it could recognize the same radar signatures at a second wind farm, Moray West.

**Ahmed Al Dulaim · MSc Data Science · University of Exeter**

## Results

| Experiment | Test observations | Accuracy | ON precision | ON recall | OFF recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seagreen, baseline | 452 | 92.70% | 96.83% | 87.14% | 97.52% |
| Seagreen, CLAHE contrast enhancement | 452 | 88.27% | 97.58% | 76.67% | 98.35% |
| Moray West, external evaluation | 240 | 95.83% | 96.06% | 98.98% | 81.40% |

**Contrast enhancement came at a cost.** It raised ON precision by 0.75 percentage points, but the model missed 49 of 210 ON examples, up from 27 with the baseline.

**Accuracy alone hides a shift between sites.** At Moray West, 197 of 240 observations were labeled ON. The model correctly identified 195 of those, but missed 8 of the 43 OFF examples. That matters if the goal is to identify stationary turbines.

These scores measure agreement with visual interpretations of radar signatures. Per-turbine telemetry would be needed to independently verify operating state. A stationary signature alone cannot establish a mechanical fault.

## Method

I inspected 1,368 observations of 114 Seagreen turbines across 12 Sentinel-1 acquisitions in 2025. Elongated micro-Doppler signatures suggested rotation, while compact returns suggested a stationary rotor. I excluded uncertain labels from binary classification.

I split entire acquisition dates into training, validation and test sets (6/2/4) to keep patches from one scene together. The same turbines can appear on different dates. The Moray West experiment tested transfer to a different site across four acquisitions.

## Run the classification experiment

[study.py](study.py) condenses the classification workflow from my research notebook. The scores above come from the original runs. This release includes code and aggregate results only. Supply your own labeled patches and checkpoints.

1. Install dependencies with `python -m pip install numpy opencv-python ultralytics`.
2. Put grayscale PNGs in `patches/ON/` and `patches/OFF/`, named `YYYY-MM-DD_turbineID.png`. Adjust `DATES` for other acquisitions. The helper `extract_patch` converts preprocessed linear VH backscatter into 101 × 101 patches using a fixed −60 to +20 dB range.
3. Run the following commands with a new output directory for each preparation step. Training downloads pretrained YOLO26n-cls weights on first use. The original runs used Apple Silicon. Replace `mps` with `cpu` or a CUDA device index as needed.

```bash
python study.py prepare baseline --source patches
python study.py train baseline --device mps
python study.py prepare enhanced --source patches --clahe
python study.py train enhanced --device mps
```

For another site, place patches in `external/test/ON/` and `external/test/OFF/`. Use the checkpoint path printed after training and match its preprocessing.

```bash
python study.py evaluate external --weights path/to/best.pt
```
