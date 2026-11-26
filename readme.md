<div align="center">

# Motion-Aware CCTV

### Detect movement. Classify intensity. Archive by activity.

A local computer vision pipeline combining OpenCV, EfficientNet-B0, and adaptive H.264 archiving.

**Python · PyTorch · OpenCV · FFmpeg**

[Get started](#get-started) · [How it works](#how-it-works) · [Results](#results) · [Project map](#project-map)

<img src="docs/assets/cover.png" alt="AI-generated editorial illustration of a CCTV camera and a motion-detection box in a corridor" width="100%">

<sub>AI-generated cover illustration. Experimental results appear below.</sub>

</div>

## Why this project

Continuous CCTV recording stores long stretches of inactivity. This project uses foreground detection and a temporal neural classifier to turn movement into a storage decision: event clips during motion, snapshots during quiet intervals, and compression settings selected by peak predicted intensity.

It classifies **visual motion intensity**, rather than actions, identities, or security threats.

## At a glance

| Classification accuracy | Weighted F1 | Storage reduction |
| :---: | :---: | :---: |
| **88.55%** | **0.8856** | **85% author-reported** |
| One held-out recording | Epoch-9 checkpoint | Baseline details not yet published |

Classification figures come from the project report. The storage figure was separately reported by the author; it is not a replicated benchmark. See [evaluation notes and limitations](docs/results.md).

## How it works

```mermaid
flowchart LR
    A[Video or webcam] --> B[MOG2 foreground regions]
    B --> C[Two RGB differences + current RGB crop]
    C --> D[9-channel EfficientNet-B0]
    D --> E[IoU association + EMA smoothing]
    E --> F[Archive manager]
    F --> G[Motion: H.264 event clips]
    F --> H[Static: JPEG snapshot]
    G --> I[JSON timeline]
    H --> I
```

- **Classical detection:** MOG2 proposes moving regions and removes pixels identified as shadows.
- **Temporal classification:** two RGB difference maps and the current RGB crop form a 224 × 224 × 9 tensor.
- **Stable predictions:** IoU-based region association and exponential moving averages reduce label flicker.
- **Event archiving:** chunks are passed to FFmpeg in background threads, while a JSON index records archive entries.

| Archive state | Encoding policy |
| --- | --- |
| High peak intensity | H.264 CRF 18 |
| Medium peak intensity | H.264 CRF 28 |
| Low peak intensity | H.264 CRF 38 |
| Static interval | JPEG snapshot, quality 50 |

Lower CRF generally means higher visual quality and larger files. Motion chunks have a configured maximum duration of ten seconds. Background encoding still competes for CPU and disk resources.

## Results

### Learning over ten epochs

![Training and validation loss, accuracy, and weighted F1 over ten epochs](docs/assets/training-history.png)

Epoch 9 was selected by validation weighted F1. Validation performance levels off while training accuracy continues to improve. The chart is recreated from recorded epoch metrics by `curve_gen.py`.

### Held-out recording

<div align="center">
<img src="docs/assets/confusion-matrix.png" alt="Normalized confusion matrix for low, medium, and high motion intensity" width="640">
</div>

| True intensity | Recall |
| --- | ---: |
| Low | 90% |
| Medium | 89% |
| High | 70% |

Training and testing used two source recordings, with validation drawn from the training recording. Labels are generated from MSE thresholds, rather than independent human annotations. These results do not establish generalization across cameras or scenes.

### Reported storage comparison

![Author-reported storage comparison: conventional archive 100 percent, smart archive 15 percent](docs/assets/storage-comparison.png)

The 85% saving is author-reported. Source duration, absolute archive sizes, and baseline encoding settings are not yet documented here. [Evaluation notes](docs/results.md) explain what is needed to reproduce the comparison.

## Get started

Use Python 3.10 or newer in a virtual environment. The GUI scripts require a desktop session; FFmpeg is also required for archiving. The original experiment used an Apple M4 MacBook Air with 16 GB RAM. Device selection supports MPS, CUDA, and CPU, subject to your PyTorch installation.

From the repository folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

Install FFmpeg and confirm that it is on your PATH:

```bash
# macOS with Homebrew
brew install ffmpeg

# Ubuntu / Debian
sudo apt-get install ffmpeg

ffmpeg -version
```

On Windows, use the [official FFmpeg download options](https://ffmpeg.org/download.html). For a CUDA-specific PyTorch build, follow the [PyTorch installation selector](https://pytorch.org/get-started/locally/).

### Run with a trained checkpoint

A trained `motion_efficientnet.pth` state dictionary is required. It is excluded from source control; place your checkpoint in `output/` or pass its path explicitly. There is no hosted checkpoint download configured in this repository yet.

```bash
# Webcam with event archiving; press q to stop.
python live_inference.py --source 0

# Video file with event archiving.
python live_inference.py --source path/to/video.mp4 --output live_archive

# Preview predictions without writing an archive.
python live_video_inference.py --source path/to/video.mp4

# Use a checkpoint in another location.
python live_inference.py --source 0 --weights path/to/motion_efficientnet.pth
```

The archive manager writes motion clips and static snapshots under `live_archive/events/`, with a `live_archive/timeline.json` index. Prerecorded-video timestamps currently use processing wall-clock time, rather than the source timeline.

### Train your own model

Provide separate training and test recordings. The default configuration expects `unsafewalk.mov` and `testunsafe.mov` in the repository root; change `TRAIN_VIDEO`, `TRAIN_CSV`, `TEST_VIDEO`, and `TEST_CSV` in `motion_trainer.py` when using other filenames.

```bash
python classify_csv.py --source unsafewalk.mov
python classify_csv.py --source testunsafe.mov
python motion_trainer.py
python plot_gen.py
```

The generator writes CSV labels in `logs/`. Training builds frame and crop caches, downloads ImageNet backbone weights on its first run if needed, saves a checkpoint in `output/`, and prints test metrics. `plot_gen.py` regenerates the test confusion matrix. `curve_gen.py` redraws historical curves from its recorded values; it does not read a new training run automatically.

Original footage, generated logs, caches, and weights are excluded from the repository. Review the documented boundary-weight mismatch before starting a new training experiment.

## Project map

| File | Responsibility |
| --- | --- |
| `classify_csv.py` | Foreground regions, offline box merging, and heuristic labels |
| `motion_trainer.py` | Frame/crop caching, training, and evaluation |
| `live_inference.py` | Live predictions with smart archiving |
| `live_video_inference.py` | Prediction preview without archiving |
| `smart_storage.py` | Event buffers, FFmpeg workers, and JSON timeline |
| `plot_gen.py` | Confusion matrix from checkpoint evaluation |
| `curve_gen.py` | Historical training-curve visualization |
| `docs/assets/` | Cover and result figures displayed in this README |
| `docs/results.md` | Metric provenance, limitations, and next experiments |

## Next steps

- Align boundary weights with the label generator, then retrain and reevaluate.
- Reconcile contour thresholds, box merging, and temporal spacing across pipelines.
- Evaluate against direct MSE thresholds and independent annotations across more recordings.
- Publish paired storage measurements, quality comparisons, and sustained processing speed.
- Bound encoding-worker concurrency and validate archive timing and shutdown behavior.

## Author and acknowledgments

**Hritankar Das** — B.Tech Computer Science & Engineering internship project.

Developed under the guidance of **Dr. Diptendu Bhattacharya**, with mentorship from **Subhradip Das**, NIT Agartala.

Technical foundations include Zivkovic's adaptive Gaussian mixture background subtraction (2004), Tan and Le's EfficientNet (2019), and Lin et al.'s focal loss (2017).
