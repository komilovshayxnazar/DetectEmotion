# DetectEmotion

Cleaned facial-expression images for training an emotion classifier.

## Layout

```
Dataset/
├── angry/      angry_0001.jpg … angry_0159.jpg
├── disgust/    disgust_0001.jpg … disgust_0429.jpg
├── fear/       fear_0001.jpg … fear_1188.jpg
├── happy/      happy_0001.jpg … happy_8792.jpg
├── neutral/    neutral_0001.jpg … neutral_6045.jpg
├── sad/        sad_0001.jpg … sad_3641.jpg
├── surprise/   surprise_0001.jpg … surprise_3001.jpg
└── metadata.csv
```

One folder per label and nothing nested inside it, so the folder name is the label.
Files are numbered `<label>_NNNN.jpg`.

| Label    | Images | Sources                                   |
|----------|-------:|-------------------------------------------|
| angry    |    159 | roboflow                                  |
| disgust  |    429 | fer2013 (manually cleaned training images)|
| fear     |  1,188 | fer2013 (849), emotion_detector (339)     |
| happy    |  8,792 | fer2013 (train + test, auto-cleaned)      |
| neutral  |  6,045 | fer2013 (train + test, auto-cleaned)      |
| sad      |  3,641 | fer2013                                   |
| surprise |  3,001 | fer2013                                   |

**Happy** and **Neutral** come from the Kaggle dataset
[msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013) (both `train/` and `test/`).
They were cleaned automatically, not image by image:

- exact duplicates removed (189 happy, 141 neutral);
- images found in both happy and neutral removed (1 each);
- neutral images that already exist in another label removed (3);
- non-face images removed after a visual check: blank frames and
  "photo removed" placeholders (7 happy, 8 neutral).

## metadata.csv

| Column          | Meaning                                                  |
|-----------------|----------------------------------------------------------|
| `file`          | path under `Dataset/`, e.g. `fear/fear_0001.jpg`         |
| `label`         | emotion label (same as the folder name)                  |
| `source`        | `fer2013`, `roboflow` or `emotion_detector`              |
| `original_path` | the file's path before the folders were reorganized; for happy/neutral, `kaggle:msambare/fer2013/<split>/<label>/<file>` |

## Image format

- `fer2013` images are 48×48 grayscale.
- `roboflow` and `emotion_detector` images are larger and in color.

The training notebook converts every image to grayscale and resizes it to one size,
so the model learns the expression rather than which source an image came from.

## Downloading

Images are stored with [Git LFS](https://git-lfs.com). Install it before cloning,
or you will get small text pointer files instead of images:

```bash
git lfs install
git clone https://github.com/komilovshayxnazar/DetectEmotion.git
```

In an existing clone without the images, run `git lfs pull`.

## Adding images

Put new images in `Dataset/<label>/`, continue the numbering, and add a row to
`metadata.csv`. `.gitattributes` already sends every `.jpg`, `.jpeg` and `.png`
under `Dataset/` through Git LFS.

## Tools

`tools/review_disgust.py` builds contact sheets of `Dataset/disgust` in
`review_outputs/` for manual review. It does not modify the images.
Run it from the repo root.
