# DermaGuard 🩺

**An agentic AI system for skin-lesion triage.** It checks whether a skin photo is usable, measures the lesion and its border, classifies the lesion into one of 7 types, and estimates how likely it is to be malignant. Then it decides whether to **auto-triage**, **refer to a dermatologist**, or **ask for a new image**.

🌐 **Web app: [dermaguard.vercel.app](https://dermaguard.vercel.app/)** · Frontend code: [`web/`](web/)

🏆 **Winner: Jaypee Agentic AI 2026** (30–31 October 2026, JIIT Sector 128, Noida). Built by **Team SMARTSCAPE**.

> ⚠️ **Disclaimer:** DermaGuard is a research and hackathon prototype. It is **not a medical device** and must not be used to diagnose anyone. Always consult a qualified dermatologist.

---

## ✨ What it does

- **Image quality check:** finds blur, glare, poor lighting, low contrast and hair or markings covering the lesion. Rejects photos that are not usable.
- **Lesion analysis:** segments the lesion and measures its **size/diameter**, **border irregularity** (compactness, solidity), **asymmetry** and **colour variation**, following ABCD-style features.
- **Diagnosis:** an EfficientNet-B3 model sorts the lesion into 7 classes:

  | Code | Lesion type | Risk group |
  |---|---|---|
  | `mel` | Melanoma | Malignant |
  | `bcc` | Basal cell carcinoma | Malignant |
  | `akiec` | Actinic keratosis / intraepithelial carcinoma | Pre-malignant |
  | `nv` | Melanocytic nevus (mole) | Benign |
  | `bkl` | Benign keratosis-like lesion | Benign |
  | `df` | Dermatofibroma | Benign |
  | `vasc` | Vascular lesion | Benign |

- **Patient context:** uses age, sex and body site to adjust risk.
- **Safety layer:** refers the case to a doctor when the risk is high, the models disagree or the prediction is uncertain.
- **Explanations:** every decision includes a plain-language reason.

## 🤖 Agent architecture

| Agent | Role |
|---|---|
| **A1 · Image Quality** | Decides if the photo is usable (PASS / WARN / FAIL) |
| **A2 · Diagnosis** | 7-class CNN (EfficientNet-B3, 300×300, test-time augmentation) |
| **A3 · Lesion Analysis** | Shape and colour features → benign vs suspicious |
| **A4 · Context** | Age, sex and body-site risk model |
| **A5 · Safety** | Flags high risk, uncertainty, model disagreement and context conflict |
| **A6 · Fusion & Decision** | Combines A2–A4 (logistic fusion) and applies the decision rules |

**Decision rules**
1. Image failed quality control → `RE_IMAGE`
2. A safety trigger fired (e.g. malignancy probability ≥ 30%) → `REFER`
3. Uncertain prediction on a marginal image → `REFER`
4. Reliable evidence and no safety triggers → `AUTO_TRIAGE`

## 📊 Results

Out-of-fold validation on **1,942 dermoscopy images**:

| Metric | Value |
|---|---|
| Overall accuracy | **85.8%** |
| Accuracy on auto-triaged cases | **94.8%** |
| Macro AUC (one-vs-rest) | **0.943** |
| Weighted F1 | 0.853 |
| Malignant / pre-malignant cases referred or re-imaged (not auto-cleared) | **90%** |

The full report is in [`artifacts/validation_report/report.md`](artifacts/validation_report/report.md), with the confusion matrix and an interactive demo page.

## 🚀 Try it

The **[web app](https://dermaguard.vercel.app/)** (Next.js, built by Aarti Devgun) is the user-facing frontend. Its connection to the model API is still in progress, so to run the full six-agent pipeline today, use Colab as shown below.

### Run the web app locally

```bash
cd web
npm install
npm run dev      # open http://localhost:3000
```
Requires Node.js 20.9+. See [`web/README.md`](web/README.md).

### Run the model yourself (Google Colab, no GPU or training needed)

1. Open [Google Colab](https://colab.research.google.com) and create a new notebook.
2. Drag both zips into the **Files** panel on the left:
   - `dermaguard_v2.zip`: the DermaGuard code package
   - `DermaGuard_SMARTSCAPE_models.zip`: the trained models and artifacts (this repo)
   - *(optional)* a `metadata.csv` with `image_id`, `age`, `sex` and `localization`, so patient details fill in automatically
3. Paste the whole of [`colab_setup.py`](colab_setup.py) into one cell and press **Shift + Enter**.

The script installs DermaGuard and launches a **Gradio web app** with a public link. You can upload one or more skin photos, optionally add age, sex and lesion site, and click **Analyse**. Each result shows the lesion type, the triage decision, the reasons behind it and a Grad-CAM heatmap of where the model looked.

**Command line (single image):**
```bash
dermaguard predict --config configs/default.yaml \
  --config /content/dg_out/quality_calibrated.yaml --config /content/dg_out/speed.yaml \
  --checkpoint /content/dg_out/m1_effb3/diagnosis_agent.pt --artifacts /content/dg_out/artifacts \
  --age 45 --sex male --site back  path/to/lesion.jpg
```

**Batch / test set:**
```bash
dermaguard predict-test --config configs/default.yaml \
  --config /content/dg_out/quality_calibrated.yaml --config /content/dg_out/speed.yaml \
  --checkpoint /content/dg_out/m1_effb3/diagnosis_agent.pt --artifacts /content/dg_out/artifacts \
  --images TEST_IMAGES_DIR --csv TEST_METADATA.csv --out /content/dg_out/hidden_test --team SMARTSCAPE
```

## 📁 Repository structure

```
├── web/                            # Next.js frontend (deployed on Vercel)
│   ├── src/                        # pages, components, processing UI
│   └── docs/                       # project context, workflow, dataset audit, model notes
├── m1_effb3/
│   └── diagnosis_agent.pt          # A2 – trained EfficientNet-B3 weights
├── artifacts/
│   ├── lesion_model.json           # A3 – lesion feature model
│   ├── context_model.json          # A4 – age/sex/site risk tables
│   ├── fusion_model.joblib         # A6 – fusion classifier
│   ├── config_used.yaml            # full config used for the run
│   └── validation_report/          # report, confusion matrix, demo, per-case outputs
├── colab_setup.py                  # one-cell Colab setup + Gradio demo app
├── quality_calibrated.yaml         # A1 – calibrated quality thresholds
├── speed.yaml                      # fast mode (fewer TTA views)
└── per_agent_scores.csv            # performance of each agent
```

## 🛠️ Tech stack

**Model:** Python · PyTorch · timm (EfficientNet-B3) · OpenCV · scikit-learn · Gradio · Grad-CAM  
**Web:** Next.js · React · TypeScript · Vercel

## 👥 Team SMARTSCAPE

<!-- Add names and GitHub profiles -->
- Adwatiya Kulshreshtha ([@adwatiyakulshreshtha-ai](https://github.com/adwatiyakulshreshtha-ai))
- Anagh Mishra
- Aarti Devgun ([@AartiDevgun](https://github.com/AartiDevgun)): web frontend
- Aryan Upadhyay
- Arnav Aggarwal

## 📜 License

Add a license here (for example, MIT).
