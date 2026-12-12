# Aircraft detection and tracking for airport tower cameras

Finds and follows every aircraft in high-resolution footage from a fixed airport camera, then draws a labeled box on each one. It is built for panoramas up to 7680 × 2160, where a distant plane may be only 20–40 pixels wide.

## Run it

Tested with Python 3.11 on an Apple M4. The first run downloads the pretrained D-FINE weights.

```bash
python -m pip install -r requirements.txt
python main.py video.mp4 --output output.mp4
```

| Option | Effect |
|---|---|
| `--model dfine\|gdino\|yolo` | Choose the detector (default: `dfine`) |
| `--seconds 10` | Process only the first 10 seconds |
| `--reuse` | Redo tracking and drawing with the saved detections |
| `--full-size` | Write at source resolution instead of half size |

## How it works

1. **Detect.** Shrinking a whole panorama to one model input erases distant aircraft. Each sampled frame (about four per second) is cut into overlapping 1280 × 1280 tiles, and the detector runs on each tile.
2. **Merge.** A plane on a tile border can be boxed twice, or cut into pieces. The merger checks how much of the smaller box is covered and whether it touches an inner tile edge, then joins the pieces or drops the duplicate.
3. **Track.** Strong detections start tracks, and weaker ones can only continue them. Hungarian assignment matches all planes and boxes together, so crossing planes do not steal each other's boxes. Gaps are interpolated and boxes are smoothed.

Tracking uses future frames, so the pipeline runs offline. A three-minute 7680 × 2160 video takes about 30 minutes on an M4.

## Results

I compared three pretrained detectors on 60 hand-labeled frames containing 626 aircraft appearances.

| Detector | AP at IoU 0.5 | AP at IoU 0.3 | Seconds per frame (M4) |
|---|---:|---:|---:|
| **D-FINE** | **0.929** | **0.975** | **2.5** |
| Grounding DINO | 0.769 | 0.804 | 15.5 |
| YOLO11 | 0.739 | 0.865 | 4.5 |

- **Merging:** handling boxes cut by tile borders raised D-FINE's precision from 0.848 to 0.924 at IoU 0.5 and a confidence of 0.56. The table above predates that change; with it, D-FINE's AP is 0.945.
- **After tracking:** the full pipeline found 603 of 626 appearances at IoU 0.5 and 625 at IoU 0.3, with 77 and 55 unmatched boxes.

**Limits.** All labels come from one clip, which I also used to choose settings, so these are development scores. Boxes can stretch when a large plane crosses a tile border, and pavement markings are occasionally boxed. The next step is scoring a second labeled video with the settings frozen.

## Evaluation

The source footage is not included. The labels and saved detections are, so the detector scores can be reproduced. `dfine_merged.json` holds D-FINE's boxes after the merging change:

```bash
python evaluation/score.py evaluation/predictions/dfine.json evaluation/predictions/gdino.json evaluation/predictions/yolo.json evaluation/predictions/dfine_merged.json
python -m unittest discover -s evaluation/tests
```

To label your own video, run `python evaluation/label_tool.py video.mp4`, then `python evaluation/predict.py dfine`. The tool saves to `labels.json`; rename it to `labels_final.json` to score against it.

## AI use

Claude wrote much of the code. I labeled the data, directed the experiments, investigated the failures and made the design decisions.
