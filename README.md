# Crack Identification — Systems & Product Starter

This is the starter application for the Systems & Product workstream.

## What it currently does

- Opens a Gradio web application.
- Accepts a steel-surface image.
- Runs a custom YOLO model if `models/best.pt` exists.
- Displays the YOLO bounding-box overlay.
- Reports inference time and number of detections.
- Provides a clearly labelled placeholder for U-Net segmentation until the team's exact model architecture and preprocessing are handed over.
- Includes a CPU benchmark script.

**Important:** this starter does not pretend that a general-purpose pretrained detector can detect cracks. It only loads the team's custom crack detector. Until that file exists, the app reports that model weights are missing.

## 1. Folder structure

```text
crack-identification/
├── app/
│   ├── __init__.py
│   ├── app.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── detector.py
│   ├── segmenter.py
│   ├── severity.py
│   └── pipeline.py
├── models/
│   └── README.md
├── benchmarks/
│   └── benchmark.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 2. Put the project files in place

Extract this ZIP. Open the extracted `crack-identification` folder in VS Code.

In the VS Code terminal, make sure you are in the project root and your virtual environment is active. Install dependencies:

```bash
pip install -r requirements.txt
```

## 3. Add the trained YOLO model

When Mwewa gives you the trained detector, place the model file here:

```text
models/best.pt
```

If the file has another name, change `YOLO_MODEL_PATH` in `app/config.py`.

The app uses CPU by default so it can be tested on an ordinary laptop.

## 4. Run the app

From the project root:

```bash
python -m app.app
```

Open the local Gradio URL printed in the terminal, normally `http://127.0.0.1:7860`.

## 5. U-Net integration

The U-Net adapter is deliberately not guessing the model architecture, input size, normalization, or checkpoint format. Those details must match Mwewa's training code exactly.

For integration, obtain:
1. The U-Net model definition / Python class.
2. The checkpoint file.
3. Input image size.
4. Channel order (RGB or BGR).
5. Normalization (for example, 0–1 scaling or mean/std normalization).
6. Output format (logits, probabilities, or binary mask).
7. Threshold used to convert output to a binary mask.

Once those are known, implement `load_model()` and `predict_mask()` in `app/segmenter.py`. Do not assume a mask is available just because a checkpoint exists.

## 6. Severity

`app/severity.py` measures mask length and average width in **pixels**. It does not claim millimetres. Physical measurements require a calibration object or known scale in the image. The current severity labels are simple configurable pixel-based bands, not engineering safety classifications.

## 7. Benchmark

After adding the YOLO weights, run:

```bash
python -m benchmarks.benchmark --images path/to/test/images --runs 30
```

The script records average and median inference time, approximate peak process memory, and the number of images processed in `benchmarks/results.csv`.

Run the same benchmark on the laptop CPU and Raspberry Pi if available. Record device and configuration alongside results.

## 8. Important project rules

- Keep the local test set held out. Do not train on it.
- Record model version, confidence threshold, image size, device, and test image source for each benchmark.
- Report failures and false alarms honestly.
- Do not describe pixel measurements as millimetres without calibration.
- Do not claim the app meets the under-one-second target until you measure it.

## 9. Team handoff checklist

For YOLO, request:
- weights file
- class names and class IDs
- confidence threshold
- image size
- preprocessing used during training

For U-Net, request:
- weights file and model definition
- input size and normalization
- output interpretation and mask threshold
- any resizing / padding rules
- example image + expected mask output

The project plan assigns this workstream the inference pipeline, demo app, hardware tests, business case, pitch deck and pilot proposal. This repository is the software starting point; the remaining product and writing deliverables still need to be completed.
