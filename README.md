# Pot Watcher

Computer-vision tooling to detect when a pot is boiling (or about to boil over). This repo contains data collection scripts, model training and conversion, and a simple runtime that works on a PC or a Raspberry Pi.

## Features
- Dataset scraper for “boiling” vs “not boiling” images
- MobileNetV2-based classifier for lightweight inference
- Export to both Keras and TFLite formats
- Auto-detect runtime (PC vs Pi) in the inference script

## Project layout
- `boil_detector/data_scraper.py` — download example images into a dataset
- `boil_detector/train_and_convert.py` — train/export the model (Keras + TFLite)
- `boil_detector/detect.py` — run camera inference on PC or Pi

## Requirements
- Python 3.8–3.12
- A webcam (for `detect.py`)
- Optional: Raspberry Pi + camera for edge inference

## Quick start (PC)
1. Create and activate a virtual environment.
2. Install dependencies:

   ```bash
   pip install -e .
   ```

3. (Optional) Download a starter dataset:

   ```bash
   python boil_detector/data_scraper.py
   ```

4. Train and export the model:

   ```bash
   python boil_detector/train_and_convert.py
   ```

5. Run detection:

   ```bash
   python boil_detector/detect.py
   ```

## Raspberry Pi (Pi Zero or similar)
Install the Pi-only dependency and run the detector:

```bash
pip install -e .[pi]
python boil_detector/detect.py
```

The script automatically selects the TFLite runtime on ARM devices.

## Models and outputs
Training creates:
- `boil_model.keras` for desktop inference
- `boil_model.tflite` for Pi inference

## Notes
- The training script currently contains a placeholder for `model.fit()`; integrate your dataset pipeline before training.
- For real-world performance, collect data in your actual kitchen lighting conditions.

## Contributing
See CONTRIBUTING.md for guidelines.

## License
MIT — see LICENSE.
