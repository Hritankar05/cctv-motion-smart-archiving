# Results and evaluation notes

## Motion-intensity classification

The project report records the following results for the epoch-9 checkpoint on
the held-out `testunsafe` recording:

| Measure | Reported value |
| --- | ---: |
| Accuracy | 88.55% |
| Weighted F1 | 0.8856 |
| Low-intensity recall | 90% |
| Medium-intensity recall | 89% |
| High-intensity recall | 70% |

Training used `unsafewalk`; validation used the final 15% of its samples.
The experiment used two source recordings in total. The report describes an
Apple M4 MacBook Air with 16 GB RAM and PyTorch MPS acceleration.

Labels were generated using per-region grayscale frame-difference MSE:
none below 8, low from 8 to below 25, medium from 25 to below 60, and high
from 60 upward. The neural network predicts only low, medium, and high;
the foreground detector handles the absence of motion. These are heuristic
intensity labels, not independently annotated actions or security threats.

The published training-history graphic is recreated by `curve_gen.py` from
manually recorded epoch metrics. `plot_gen.py` evaluates a supplied checkpoint
and regenerates the confusion matrix. Neither publishing the figures nor
running a syntax check constitutes a new model evaluation.

## Storage reduction

The author reports an **85% reduction** relative to a conventional recording
baseline. The comparison graphic normalizes baseline storage to 100% and
smart-archive storage to 15%.

Absolute archive sizes, recording duration, baseline codec/quality settings,
and a reproducible paired comparison are not recorded in this repository.
Treat this as an author-reported result, separate from the report's classifier
evaluation. It is not a guarantee for other cameras or footage.

To document a paired comparison, record:

| Item | What to record |
| --- | --- |
| Input | Exact same clip or stream interval for both archives |
| Duration | Source start/end times and total duration |
| Encoding | Baseline codec, resolution, FPS, bitrate or CRF, and audio policy |
| Baseline bytes | Total size of the conventional archive |
| Smart-archive bytes | Total final clips, snapshots, and timeline metadata |
| Temporary storage | Peak buffer size, reported separately from final archive size |
| Quality | Retained detail and any missed events or gaps |
| Runtime | Hardware, throughput, and dropped frames |

```text
savings_percent = 100 * (baseline_bytes - smart_archive_bytes) / baseline_bytes
```

## Known limitations retained in the source

- Boundary weights in `motion_trainer.py` use MSE values 50 and 100; the
  label generator's corresponding boundaries are 25 and 60. Correcting these
  requires retraining and reevaluating; existing results remain historical.
- Minimum contour areas differ: 300 pixels squared offline and 3,000 during
  inference. Offline generation merges boxes; live inference does not.
- Training uses timestamp offsets of 80 and 40 ms; inference uses consecutive
  frames. Temporal spacing differs at capture rates other than 25 FPS.
- High-intensity recall is 70% in the reported test. Underestimation can change
  the compression setting selected for an archived chunk.
- The storage manager dispatches encoding threads but has no bounded worker
  queue, disk quota, or synchronization around timeline writes. Chunking bounds
  individual buffers, not total resource use under sustained encoding backlog.
- Event timestamps use wall-clock time; processing prerecorded footage is not
  a source-time-preserving archive. Archival timing and shutdown behavior need
  further validation before operational use.

## Next experiments

Compare the learned classifier with direct MSE thresholds and independent human
annotations. Evaluate on more scenes and recording sessions, publish per-class
sample counts, and measure storage, visual quality, event coverage, and sustained
throughput together.
