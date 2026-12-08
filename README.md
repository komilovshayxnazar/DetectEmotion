# DetectEmotion

Cleaned facial-expression images for training an emotion classifier.

## Layout

```
Dataset/
├── angry/      angry_0001.jpg … angry_1241.jpg
├── disgust/    disgust_0001.jpg … disgust_0564.jpg
├── fear/       fear_0001.jpg … fear_1539.jpg
├── happy/      happy_0001.jpg … happy_8681.jpg
├── neutral/    neutral_0001.jpg … neutral_5855.jpg
├── sad/        sad_0001.jpg … sad_3641.jpg
├── surprise/   surprise_0001.jpg … surprise_3001.jpg
└── metadata.csv
```

One folder per label and nothing nested inside it, so the folder name is the label.
Files are numbered `<label>_NNNN.jpg`.

| Label    | Images | Sources                                   |
|----------|-------:|-------------------------------------------|
| angry    |  1,241 | roboflow (159), fer2013 + FER+ check (1,082) |
| disgust  |    564 | fer2013 (429, manually cleaned), ExpW (129), fer2013 + FER+ check (6) |
| fear     |  1,539 | fer2013 (849), emotion_detector (339), fer2013 + FER+ check (59), ExpW (292) |
| happy    |  8,681 | fer2013 (train + test, auto-cleaned)      |
| neutral  |  5,855 | fer2013 (train + test, auto-cleaned)      |
| sad      |  3,641 | fer2013                                   |
| surprise |  3,001 | fer2013                                   |

**Angry** `angry_0160` … `angry_1241` come from the original FER2013 `fer2013.csv`
(Kaggle `deadskull7/fer2013`), filtered with the
[FER+](https://github.com/microsoft/FERPlus) labels (MIT license), where 10 annotators
re-labelled every FER2013 image. An image was kept only when:

- its original FER2013 label is angry, **and**
- at least 7 of the 10 FER+ annotators chose "anger", and none marked it "not a face";
- it is not already in the repo under any label (checked by pixel similarity);
- it passed a visual check of all 1,308 candidates. 44 were dropped: drawings,
  cartoons and anime, heavy face paint or CGI creatures, very dark frames, and one
  face that did not look angry;
- it is not a copy of another kept image. FER2013 holds the same photo several times,
  sometimes slightly shifted or re-cropped; 181 such copies were dropped, plus one
  image identical to `fear/fear_0356.jpg`.

**Disgust** `disgust_0430` … `disgust_0558` come from
[ExpW](https://mmlab.ie.cuhk.edu.hk/projects/socialrelation/index.html)
(Expression in-the-Wild, Zhang et al.), whose `disgust` label is very noisy: most of
its "disgust" faces look angry, frowning or neutral. A face was kept only when:

- ExpW labels it disgust, the face box is at least 64 px on its short side and the
  detector confidence is at least 20 (2,815 of 3,995 faces);
- it is not a copy of another candidate or of any image already in the repo
  (pixel difference and normalized correlation, uncertain pairs checked by eye);
  100 dropped, including copies of `angry_0312`, `angry_0648` and `fear_0814`;
- it shows a clear disgust expression on visual review of all 2,715 remaining
  faces: wrinkled nose, raised upper lip, tongue out in a "yuck" face, or a hand
  pinching or covering the nose. Only 129 passed.

Faces were cropped as a square around the ExpW box with a 10% margin, converted to
grayscale and resized to 48×48, the same format as FER2013. ExpW states no license;
its authors ask that research using it cite:
Zhang, Luo, Loy, Tang, *From Facial Expression Recognition to Interpersonal Relation
Prediction*, IJCV 2018.

**Fear** `fear_1189` … `fear_1247` and **disgust** `disgust_0559` … `disgust_0564` come
from the same FER2013 `fer2013.csv` and FER+ labels as the angry images above. An image
was a candidate when at least 7 of 10 FER+ annotators chose "fear" (at least 6 for
"disgust", which is rarer), none marked it "not a face", and it is not already in the
repo under any label (pixel difference and normalized correlation). That left 79 fear
and 17 disgust candidates; all were checked by eye:

- fear: 20 dropped. 14 were copies of a repo image or of another candidate (re-cropped
  or shifted), 4 were drawings or cartoons, 1 showed only half a face, 1 was too dark;
- disgust: only faces with a clear disgust expression (wrinkled nose, raised upper lip)
  were kept. 4 copies and 7 faces that only frown or pout were dropped.

52 of the 59 fear images are labelled fear in FER2013 itself, 7 are labelled sad or
angry there; the 6 disgust images are labelled disgust (3) or angry (3) in FER2013.
`metadata.csv` gives the FER2013 row, its original label and the FER+ vote count.

**Fear** `fear_1248` … `fear_1539` come from ExpW, cropped the same way as the ExpW
disgust faces above. ExpW's `fear` label is noisy too: many of its "fear" faces are
screaming in anger, crying or merely surprised. A face was kept only when:

- ExpW labels it fear, the face box is at least 64 px on its short side and the
  detector confidence is at least 20 (835 of 1,088 faces);
- it shows a clear fear expression on visual review of all 835 faces: wide-open eyes
  with raised brows together with a stretched or open mouth, often with hands at the
  mouth, cheeks or head. Angry or crying screams, plain surprise (an open "O" mouth
  without tension), drawings, CGI creatures, profiles and very dark or blurred faces
  were dropped. 297 passed;
- it is not a copy of another kept face or of any image already in the repo (pixel
  difference and normalized correlation, uncertain pairs checked by eye): 5 dropped,
  including a copy of `fear_0638` / `fear_1012`.

**Happy** and **Neutral** come from the Kaggle dataset
[msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013) (both `train/` and `test/`).
They were not reviewed image by image, so some labels may still be wrong. Cleaning:

- exact duplicates removed (189 happy, 141 neutral);
- images found in both happy and neutral removed (1 each);
- neutral images that already exist in another label removed (3);
- non-face images removed after a visual check: blank frames and
  "photo removed" placeholders (7 happy, 8 neutral);
- copies of the same photo removed, including slightly shifted, re-cropped or
  re-lit versions, found by pixel difference and normalized correlation, with
  every uncertain pair checked by eye: 273 copies inside happy/neutral, plus 13 happy
  images that are already in `surprise` and 15 neutral images already in `sad`
  (those labels were cleaned by hand, so their copy is kept).

## metadata.csv

| Column          | Meaning                                                  |
|-----------------|----------------------------------------------------------|
| `file`          | path under `Dataset/`, e.g. `fear/fear_0001.jpg`         |
| `label`         | emotion label (same as the folder name)                  |
| `source`        | `fer2013`, `roboflow`, `emotion_detector` or `expw`              |
| `original_path` | the file's path before the folders were reorganized; for happy/neutral, `kaggle:msambare/fer2013/<split>/<label>/<file>`; for FER+-checked angry, the `fer2013.csv` row and the FER+ anger votes; for ExpW, the source image, face id and face box |

## Image format

- `fer2013` and `expw` images are 48×48 grayscale.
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
