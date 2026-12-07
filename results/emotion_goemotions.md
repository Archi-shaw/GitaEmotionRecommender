# Emotion classification: GoEmotions test split (mapped to app categories)

Source: `google-research-datasets/go_emotions` `simplified/test-00000-of-00001.parquet` (5427 Reddit comments). Gold GoEmotions labels are mapped with `src/emotion/taxonomy.py`; the 4864 examples whose labels map to exactly one app category are kept. Prediction = argmax over app categories.

Caveats: the selected model was fine-tuned on the GoEmotions *train* split, so this is an in-domain held-out test. The comparison model's training data reportedly includes GoEmotions as one of six sources, and it has no labels for anxiety, confusion or gratitude, so it cannot score on those classes. Reddit comments differ from first-person emotional check-ins.

## Summary

| Classifier | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| roberta-base-go_emotions (selected) | 0.754 | 0.672 | 0.688 | 0.678 |
| emotion-english-distilroberta-base (comparison) | 0.564 | 0.310 | 0.381 | 0.324 |
| keyword fallback (rule-based) | 0.519 | 0.597 | 0.338 | 0.333 |

## Per-class results

### roberta-base-go_emotions (selected)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| anxiety | 0.500 | 0.583 | 0.538 | 12 |
| fear | 0.681 | 0.723 | 0.701 | 65 |
| sadness | 0.652 | 0.663 | 0.657 | 285 |
| anger | 0.651 | 0.549 | 0.596 | 672 |
| confusion | 0.387 | 0.495 | 0.434 | 97 |
| joy | 0.776 | 0.807 | 0.791 | 1183 |
| gratitude | 0.947 | 0.888 | 0.917 | 260 |
| neutral | 0.783 | 0.795 | 0.789 | 2290 |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | anxiety | fear | sadness | anger | confusion | joy | gratitude | neutral |
|---|---|---|---|---|---|---|---|---|
| anxiety | 7 | 0 | 1 | 1 | 1 | 1 | 0 | 1 |
| fear | 2 | 47 | 5 | 5 | 0 | 2 | 0 | 4 |
| sadness | 0 | 3 | 189 | 19 | 6 | 17 | 0 | 51 |
| anger | 0 | 8 | 28 | 369 | 9 | 34 | 1 | 223 |
| confusion | 0 | 0 | 2 | 3 | 48 | 5 | 0 | 39 |
| joy | 2 | 3 | 13 | 14 | 6 | 955 | 6 | 184 |
| gratitude | 0 | 0 | 0 | 0 | 0 | 26 | 231 | 3 |
| neutral | 3 | 8 | 52 | 156 | 54 | 191 | 6 | 1820 |

### emotion-english-distilroberta-base (comparison)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| anxiety | 0.000 | 0.000 | 0.000 | 12 |
| fear | 0.306 | 0.800 | 0.443 | 65 |
| sadness | 0.464 | 0.481 | 0.472 | 285 |
| anger | 0.403 | 0.631 | 0.492 | 672 |
| confusion | 0.000 | 0.000 | 0.000 | 97 |
| joy | 0.685 | 0.418 | 0.519 | 1183 |
| gratitude | 0.000 | 0.000 | 0.000 | 260 |
| neutral | 0.624 | 0.715 | 0.666 | 2290 |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | anxiety | fear | sadness | anger | confusion | joy | gratitude | neutral |
|---|---|---|---|---|---|---|---|---|
| anxiety | 0 | 7 | 1 | 2 | 0 | 0 | 0 | 2 |
| fear | 0 | 52 | 0 | 8 | 0 | 2 | 0 | 3 |
| sadness | 0 | 12 | 137 | 66 | 0 | 3 | 0 | 67 |
| anger | 0 | 14 | 31 | 424 | 0 | 7 | 0 | 196 |
| confusion | 0 | 2 | 4 | 12 | 0 | 2 | 0 | 77 |
| joy | 0 | 18 | 38 | 110 | 0 | 495 | 0 | 522 |
| gratitude | 0 | 4 | 8 | 9 | 0 | 118 | 0 | 121 |
| neutral | 0 | 61 | 76 | 420 | 0 | 96 | 0 | 1637 |

### keyword fallback (rule-based)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| anxiety | 0.184 | 0.583 | 0.280 | 12 |
| fear | 0.724 | 0.323 | 0.447 | 65 |
| sadness | 0.419 | 0.154 | 0.226 | 285 |
| anger | 0.537 | 0.054 | 0.097 | 672 |
| confusion | 0.583 | 0.144 | 0.231 | 97 |
| joy | 0.868 | 0.089 | 0.161 | 1183 |
| gratitude | 0.954 | 0.396 | 0.560 | 260 |
| neutral | 0.508 | 0.959 | 0.664 | 2290 |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | anxiety | fear | sadness | anger | confusion | joy | gratitude | neutral |
|---|---|---|---|---|---|---|---|---|
| anxiety | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| fear | 3 | 21 | 2 | 1 | 0 | 0 | 0 | 38 |
| sadness | 3 | 2 | 44 | 1 | 0 | 3 | 0 | 226 |
| anger | 3 | 0 | 8 | 36 | 2 | 1 | 2 | 611 |
| confusion | 0 | 0 | 3 | 0 | 14 | 0 | 0 | 79 |
| joy | 8 | 2 | 18 | 9 | 3 | 105 | 1 | 1028 |
| gratitude | 2 | 0 | 2 | 2 | 0 | 10 | 103 | 141 |
| neutral | 12 | 4 | 28 | 18 | 5 | 2 | 2 | 2196 |
