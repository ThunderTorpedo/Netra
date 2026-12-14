# NETRA-AI Model Weights

When `AUTO_DOWNLOAD_WEIGHTS=true` (the default), missing weights are downloaded automatically from GitHub Releases (`v1.0.0`) on first startup into `model/weights/`. You can also place trained PyTorch model files here manually.

## Expected Weight Files

| File | Tier | Architecture | Input Size | Loader |
|---|---|---|---|---|
| `hospital_cnn.pt` | Tier 1 (Hospital) | `ConvNeXt-Base` (auto-detected) or legacy `Tier1HospitalCNN` | `256×256` (or `224×224`) | `app/models/tier1_cnn.py` |
| `classifier.pt` | Tier 2 (Edge) | `EfficientNet-B0` (`5` classes) | `224×224` | `app/services/classifier.py` |
| `detector.pt` | Lesion Detector | Optional object detector (`MICROANEURYSM`, `HAEMORRHAGE`, `EXUDATE`) | `224×224` | `app/services/lesion_detector.py` |

## Preprocessing Contract

* Color conversion: BGR (OpenCV) to RGB
* Optional optical restoration: CIE $L^*a^*b^*$ L-channel CLAHE + Gaussian unsharp masking (`ENABLE_OPTICAL_RESTORATION=true`)
* Normalization: ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`

## Stub Mode Behavior

If `hospital_cnn.pt`, `classifier.pt`, or `detector.pt` is absent, the corresponding service logs a warning and returns deterministic image-seeded mock outputs so API contracts and integration tests continue to run.
