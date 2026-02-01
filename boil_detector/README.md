# Boil Detector

Scripts for dataset collection, model training/export, and inference.

## Scripts
- `data_scraper.py` — downloads example images into `dataset/`
- `train_and_convert.py` — trains and exports `boil_model.keras` and `boil_model.tflite`
- `detect.py` — camera inference, auto-selects Keras or TFLite runtime

## Dataset layout
```
dataset/
  boiling/
  not_boiling/
```

## Usage
From the repo root:

```bash
python boil_detector/data_scraper.py
python boil_detector/train_and_convert.py
python boil_detector/detect.py
```
