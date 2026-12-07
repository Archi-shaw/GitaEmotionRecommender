# Emotion classification: app-style check-ins

56 short check-ins written for this project (data/eval/emotion_checkins.csv), one label each. This is a small, author-written sanity set, not a benchmark. Items tagged `manual_only` (stress, loneliness) are excluded from model metrics because no model here has those labels; they are listed separately.

## Confusion matrix (selected model; rows = gold, columns = predicted)
## Summary

| Classifier | Accuracy | Macro-F1 | Top-2 hit | acc[context] | acc[mixed] | acc[negation] | acc[plain] | acc[short] |
|---|---|---|---|---|---|---|---|---|
| roberta-base-go_emotions (selected) | 0.827 | 0.821 | 0.846 | 0.636 | 0.500 | 0.500 | 1.000 | 0.875 |
| emotion-english-distilroberta-base (comparison) | 0.538 | 0.405 | 0.654 | 0.545 | 0.250 | 0.000 | 0.640 | 0.625 |
| keyword fallback (rule-based) | 0.846 | 0.874 | 0.885 | 0.545 | 1.000 | 1.000 | 0.880 | 1.000 |


| gold \ pred | anxiety | fear | sadness | anger | confusion | joy | gratitude | neutral |
|---|---|---|---|---|---|---|---|---|
| anxiety | 2 | 0 | 0 | 0 | 1 | 2 | 1 | 2 |
| fear | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| sadness | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 0 |
| anger | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| confusion | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 1 |
| joy | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 |
| gratitude | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| neutral | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 8 |

## Manual-only categories (model output shown for reference)

| id | text | gold | selected-model prediction (top-3) |
|---|---|---|---|
| e51 | I feel overwhelmed by all my responsibilities. | stress | sadness:0.42; anxiety:0.06; neutral:0.04 |
| e52 | There is too much pressure at work and I am burning out. | stress | sadness:0.43; neutral:0.13; anger:0.05 |
| e53 | I feel lonely even when people are around me. | loneliness | sadness:0.83; neutral:0.04; anger:0.02 |
| e54 | I have no one to talk to. | loneliness | sadness:0.68; neutral:0.07; anger:0.04 |

## Errors of the selected model

| id | tags | text | gold | pred | top-3 |
|---|---|---|---|---|---|
| e02 | context | My heart races every time I think about the interview tomorrow. | anxiety | joy | joy:0.49; neutral:0.16; fear:0.07 |
| e04 | context | What if everything goes wrong and I can't fix it? | anxiety | confusion | confusion:0.48; neutral:0.40; sadness:0.16 |
| e05 | short | nervous | anxiety | neutral | neutral:0.95; joy:0.01; anger:0.01 |
| e06 | context | I keep overthinking every small thing I said today. | anxiety | neutral | neutral:0.52; anger:0.04; sadness:0.03 |
| e28 | context | I'm torn between two paths and both seem right. | confusion | neutral | neutral:0.76; joy:0.02; confusion:0.02 |
| e45 | negation | I am not afraid of what comes next. | neutral | fear | fear:0.49; joy:0.14; neutral:0.13 |
| e46 | negation | I don't feel anxious about the exam anymore. | neutral | anxiety | anxiety:0.27; joy:0.22; neutral:0.15 |
| e48 | mixed | I'm excited about the move but nervous about starting over. | anxiety | joy | joy:0.68; anxiety:0.13; fear:0.06 |
| e49 | mixed | I'm grateful for the help but still worried about money. | anxiety | gratitude | gratitude:0.91; joy:0.14; neutral:0.04 |
