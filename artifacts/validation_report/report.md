# DermaGuard — validation (out-of-fold)

Generated 2026-10-31T03:54:49+00:00 · 1942 images · team: SMARTSCAPE

## Headline metrics (final A6 labels)

| Metric | Value |
|---|---|
| accuracy | 0.8584 |
| macro f1 | 0.7448 |
| balanced accuracy | 0.7294 |
| weighted f1 | 0.8527 |
| macro auc ovr | 0.9432 |
| cohen kappa | 0.7182 |
| melanoma recall | 0.5561 |
| correct AUTO_TRIAGE | 1212 |
| incorrect AUTO_TRIAGE | 66 |
| REFER | 570 |
| RE_IMAGE | 94 |

Image model alone (A2): accuracy 0.8496, macro-F1 0.7510 → after fusion (A6): accuracy 0.8584, macro-F1 0.7448.

## Confusion matrix (rows = true, columns = predicted)

| | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| **akiec** | 36 | 6 | 15 | 1 | 3 | 2 | 0 |
| **bcc** | 3 | 83 | 5 | 1 | 3 | 6 | 0 |
| **bkl** | 8 | 7 | 142 | 0 | 15 | 40 | 0 |
| **df** | 1 | 3 | 0 | 13 | 0 | 6 | 0 |
| **mel** | 3 | 5 | 15 | 0 | 119 | 68 | 4 |
| **nv** | 2 | 6 | 22 | 1 | 21 | 1248 | 2 |
| **vasc** | 0 | 0 | 0 | 0 | 1 | 0 | 26 |

## Class-wise errors

| Class | Support | Correct | Errors | Error rate | Most confused with |
|---|---|---|---|---|---|
| akiec | 63 | 36 | 27 | 42.9% | bkl (15), bcc (6), mel (3) |
| bcc | 101 | 83 | 18 | 17.8% | nv (6), bkl (5), mel (3) |
| bkl | 212 | 142 | 70 | 33.0% | nv (40), mel (15), akiec (8) |
| df | 23 | 13 | 10 | 43.5% | nv (6), bcc (3), akiec (1) |
| mel | 214 | 119 | 95 | 44.4% | nv (68), bkl (15), bcc (5) |
| nv | 1302 | 1248 | 54 | 4.2% | bkl (22), mel (21), bcc (6) |
| vasc | 27 | 26 | 1 | 3.7% | mel (1) |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| akiec | 0.679 | 0.571 | 0.621 |
| bcc | 0.754 | 0.822 | 0.787 |
| bkl | 0.714 | 0.670 | 0.691 |
| df | 0.812 | 0.565 | 0.667 |
| mel | 0.735 | 0.556 | 0.633 |
| nv | 0.911 | 0.959 | 0.934 |
| vasc | 0.812 | 0.963 | 0.881 |

## Triage decisions

AUTO_TRIAGE 1278 · REFER 570 · RE_IMAGE 94

Malignant/pre-malignant lesions auto-triaged: 38 (referred or re-imaged: 90.0%). Accuracy by decision: {'AUTO_TRIAGE': 0.9484, 'REFER': 0.6789, 'RE_IMAGE': 0.7234}.

## How the agents shaped the decisions

Decision rules fired: Rule 4: reliable evidence, no safety triggers: 1278, Rule 2: safety veto: 521, Rule 1: image failed quality control: 138, Rule 3: uncertain prediction on a marginal image: 5

Safety triggers (A5): HIGH_RISK_PROBABILITY: 410, UNCERTAIN_DIAGNOSIS: 161, MODEL_DISAGREEMENT: 154, CONTEXT_CONFLICT: 121, QUALITY_FAIL: 138, LESION_CONFLICT: 57

A2 vs A6 label changes after fusion: 154 · A3 suspicious lesions: 771 · A4 context risk: {'LOW': 979, 'HIGH': 570, 'MODERATE': 381, 'UNKNOWN': 12}

## Image quality (A1)

PASS 1257 · WARN 547 · FAIL 138; failing checks: {'obstruction': 121, 'glare': 21, 'illumination': 3}

## Fusion model (A6) cross-validation

{'cnn_only': {'accuracy': 0.8496, 'macro_f1': 0.751, 'objective': 0.8003}, 'fusion_oof': {'accuracy': 0.8584, 'macro_f1': 0.7448, 'objective': 0.8016}, 'folds': 5}
