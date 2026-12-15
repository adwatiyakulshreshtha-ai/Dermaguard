# Agentic DermaGuard — Six-Agent Skin Lesion Screening & Triage

**Team SMARTSCAPE** · Jaypee Agentic AI International Summit 2026 · Track 2 (Healthcare)

DermaGuard analyses a dermoscopic image (plus age, sex and lesion site when available) with **six specialised agents**. Each agent produces evidence; the Safety Agent checks that evidence for conflicts; the Coordinator turns all of it into **one predicted lesion class and one triage decision**: `AUTO_TRIAGE`, `REFER` or `RE_IMAGE`, with a rationale you can trace step by step.

```
 image ──► A1 Image Quality ───────────┐   blur · light · contrast · glare · hair
       ──► A3 Lesion Analysis ─────────┤   asymmetry · border · colours → suspicion
       ──► A2 Diagnosis (CNN ensemble)─┼─► fusion ─► A5 Safety ─► A6 Coordinator ─► label + decision
 meta  ──► A4 Reasoning / Context ─────┘   age · sex · site → risk, missing-field flags
```

| # | Agent | What it does | Output |
|---|---|---|---|
| A1 | **Image Quality** (`agents/quality.py`) | Classical CV checks; thresholds calibrated on the training set | PASS/WARN/FAIL, score, reasons |
| A2 | **Diagnosis** (`agents/diagnosis.py`) | EfficientNet-B3 + ConvNeXt-Tiny ensemble, 8-view TTA, temperature calibration, Grad-CAM | class, probabilities, member votes |
| A3 | **Lesion Analysis** (`agents/lesion.py`) | Segments the lesion; measures **A**symmetry, **B**order (compactness, solidity), **C**olour (6 dermoscopic colours, Lab spread), **D**iameter | feature evidence, suspicion score, reliability flags |
| A4 | **Reasoning / Context** (`agents/context.py`) | Smoothed naive-Bayes model of lesion type vs age band, sex and site, learned from training metadata; missing fields are excluded, never imputed | context posterior, LOW/MODERATE/HIGH risk, evidence, missing-field flags |
| A5 | **Safety** (`agents/safety.py`) | Reviews every agent for conflicts or unsafe automation | SAFETY FLAG / CLEAR, triggers with justification, veto |
| A6 | **Coordinator** (`agents/coordinator.py`) | Fuses evidence with a cross-validated stacker, then applies the documented policy | final label, decision, traceable rationale |

## How the agents shape the decision

**Final label (A6 fusion).** A multinomial logistic regression combines the CNN log-probabilities (A2), the context posterior (A4), the ABC features and suspicion score (A3), and the quality score (A1). It is chosen by grouped 5-fold cross-validation on the labelled validation set, optimising ½·accuracy + ½·macro-F1 (the panel's two metrics). **It is only switched on if it beats the CNN alone**; otherwise A6 uses the CNN ensemble directly.

**Safety review (A5).** Each trigger has a severity:

| Trigger | Condition | Severity |
|---|---|---|
| QUALITY_FAIL | A1 failed the image | re-image (refer if malignancy ≥ 60 %) |
| HIGH_RISK_PROBABILITY | P(mel+bcc+akiec) ≥ 30 % | refer |
| UNCERTAIN_DIAGNOSIS | confidence < 60 % or entropy > 0.60 | refer (re-image if quality is WARN) |
| MODEL_DISAGREEMENT | ensemble members disagree, or A2 ≠ A6 | refer |
| LESION_CONFLICT | benign call but A3 suspicion ≥ 0.70 | refer |
| CONTEXT_CONFLICT | benign call, A4 HIGH risk, malignancy ≥ 15 % | refer |
| LESION_UNRELIABLE / MISSING_CONTEXT | recorded for transparency | info |

**Decision policy (A6), first match wins.** (1) A QUALITY_FAIL trigger leads to RE_IMAGE, or to REFER if the lesion is very suspicious. (2) Any refer trigger leads to REFER. (3) Any re-image trigger leads to RE_IMAGE. (4) Otherwise the decision is AUTO_TRIAGE. **Every image always gets both a prediction and a decision.**

Example panel, as in the brief:

```
A1 PASS          A2 nv • 0.73        A3+A4 SUSPICIOUS          A5 SAFETY FLAG        A6 REFER
Image is usable  Model predicts      ABC 0.71 · context high   lesion conflict       Final: nv • 0.70
                 nevus
```

## Quick start (Google Colab, T4 GPU)

```python
!unzip -qo /content/dermaguard_v2.zip -d /content && cd /content/dermaguard && pip install -q -e .
%cd /content/dermaguard
!OUT=/content/dg_out DATA=/content/data/Health bash scripts/run_level2.sh
```

`run_level2.sh` does four things:
1. Calibrates A1's thresholds.
2. Trains the two A2 models (about 35 minutes each; models that are already trained are reused).
3. Fits A3, A4 and the A6 fusion model.
4. Writes an **out-of-fold** validation report to `$OUT/artifacts/validation_report/`.

### Hidden test (200 images, 10:00 AM)

```bash
TEST_IMAGES=/content/data/test/images TEST_CSV=/content/data/test/metadata.csv \
OUT=/content/dg_out bash scripts/run_hidden_test.sh
```

This writes `hidden_test/submission.csv` with exactly the required columns (`image_id, prediction, decision`), one row per image, plus full agent traces (`cases.csv`, `cases.jsonl`) and `demo.html`. It also checks the file: no duplicates, valid codes, and every expected ID present. Labels are never read from the hidden set.

Upload the file with:

```bash
dermaguard submit --csv $OUT/hidden_test/submission.csv --url <API_URL> [--token ...] [--file-field file] [--field team=SMARTSCAPE]
```

### Live demo commands

```bash
# One or more images, with optional patient context → A1–A6 panel, rationale and Grad-CAM
dermaguard predict --checkpoint $OUT/m1_effb3/diagnosis_agent.pt --checkpoint $OUT/m2_convnext/diagnosis_agent.pt \
  --artifacts $OUT/artifacts --age 63 --sex male --site back --gradcam cams IMG.jpg

# Whole labelled folder → metrics report + demo.html
dermaguard evaluate --checkpoint ... --artifacts $OUT/artifacts --images DIR --csv META.csv --out runs/eval
```

## Reports (what the panel asks for)

`report.md` and `summary.json` contain:
- **Accuracy and Macro-F1** (plus balanced accuracy, weighted F1, AUC and κ), shown for both the CNN alone and after fusion.
- **Correct and incorrect AUTO_TRIAGE** counts, **the number of REFERs** and **the number of RE_IMAGEs**.
- The **confusion matrix** (as a table and `confusion_matrix.png`) and **class-wise errors**, including what each class is most often confused with.
- **How the agents shaped the decisions:** which rules fired, counts of each safety trigger, how often A6 changed A2's label, A3 suspicious counts and the A4 risk mix.

`demo.html` shows A1–A6 cards for sample AUTO_TRIAGE, REFER and RE_IMAGE cases.

## Design choices that matter for accuracy

- An **ensemble of two different architectures** (CNN and ConvNeXt) gives errors that are less correlated.
- **8-view test-time augmentation** works because dermoscopy has no "up" direction.
- **Class-weighted loss with label smoothing** handles the imbalance (nv is about 67 % of the data). Checkpoints are selected on balanced accuracy.
- The internal holdout is **grouped by `lesion_id`**, so the same lesion never appears in both train and holdout.
- **Temperature scaling** means confidence thresholds in A5 behave as intended.
- **Metadata fusion**: age and site are strong priors for bcc, akiec and mel on HAM10000.

## Project layout

```
src/dermaguard/
  agents/  quality.py · diagnosis.py · lesion.py · context.py · safety.py · coordinator.py
  pipeline.py   batch extraction, artifacts, per-case decisions, single-image DermaGuard
  fusion.py     cross-validated stacker
  evaluate.py   metrics, report.md, submission.csv, demo.html
  train.py · modeling.py · data.py · config.py · submit.py · cli.py
configs/default.yaml   every threshold, documented
scripts/run_level2.sh · run_hidden_test.sh · make_synthetic_data.py
tests/                 19 tests: agents, decision policy, context, fusion
```

*Research prototype for a hackathon. Not a medical device.*
