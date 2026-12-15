# DermaGuard 🩺

**An agentic AI system for skin-lesion triage.** It checks whether a skin photo is usable, measures the lesion and its border, classifies the lesion into one of 7 types, and estimates how likely it is to be malignant. Then it decides whether to **auto-triage**, **refer to a dermatologist**, or **ask for a new image**.

🌐 **Web app: [dermaguard.vercel.app](https://dermaguard.vercel.app/)** · Frontend code: [`web/`](web/)

🏆 **Winner: Jaypee Agentic AI International Summit 2026, Track 2 (Healthcare)** (30–31 October 2026, JIIT Sector 128, Noida). Built by **Team SMARTSCAPE**.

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

### Run the model yourself

This repo contains the code **and** the trained weights, so no training or dataset download is needed. A CPU is fine.

```bash
git clone https://github.com/adwatiyakulshreshtha-ai/Dermaguard.git
cd Dermaguard
pip install -e .
```

**Analyse one image** (age, sex and site are optional):
```bash
dermaguard predict --config configs/default.yaml \
  --config quality_calibrated.yaml --config speed.yaml \
  --checkpoint m1_effb3/diagnosis_agent.pt --artifacts artifacts \
  --gradcam out/ --age 45 --sex male --site back  path/to/lesion.jpg
```

**Batch / test set:**
```bash
dermaguard predict-test --config configs/default.yaml \
  --config quality_calibrated.yaml --config speed.yaml \
  --checkpoint m1_effb3/diagnosis_agent.pt --artifacts artifacts \
  --images TEST_IMAGES_DIR --csv TEST_METADATA.csv --out out/hidden_test --team SMARTSCAPE
```

**Run the tests:** `pip install -e .[dev] && pytest`

**Google Colab:** [`colab_setup.py`](colab_setup.py) installs DermaGuard in a single cell and opens a **Gradio** upload page with a public link. It shows the lesion type, the triage decision, the reasoning and a Grad-CAM heatmap. Instructions are at the top of the file.

For a detailed explanation of each agent, the safety triggers and the decision policy, see **[`docs/PIPELINE.md`](docs/PIPELINE.md)**.

## 📁 Repository structure

```
├── src/dermaguard/                 # Python package
│   ├── agents/                     # quality, diagnosis, lesion, context, safety, coordinator
│   ├── pipeline.py · fusion.py     # agent orchestration and evidence fusion
│   ├── train.py · evaluate.py      # training and validation report
│   ├── cli.py                      # `dermaguard` command
│   └── panel.py                    # HTML result card for the Gradio demo
├── configs/                        # default.yaml, fast_cpu.yaml
├── scripts/                        # level-1 / level-2 / hidden-test run scripts
├── tests/                          # agent unit tests
├── m1_effb3/diagnosis_agent.pt     # A2 – trained EfficientNet-B3 weights
├── artifacts/                      # A3 lesion model, A4 context model, A6 fusion model, validation report
├── quality_calibrated.yaml         # A1 – calibrated quality thresholds
├── speed.yaml                      # fast mode (fewer TTA views)
├── per_agent_scores.csv            # performance of each agent
├── colab_setup.py                  # one-cell Colab setup + Gradio demo
├── docs/PIPELINE.md                # full technical write-up of the agents
└── web/                            # Next.js frontend (deployed on Vercel)
```

## 🛠️ Tech stack

**Model:** Python · PyTorch · timm (EfficientNet-B3) · OpenCV · scikit-learn · Gradio · Grad-CAM  
**Web:** Next.js · React · TypeScript · Vercel

## 👥 Team SMARTSCAPE

<!-- Add names and GitHub profiles -->
- Adwatiya Kulshreshtha ([@adwatiyakulshreshtha-ai](https://github.com/adwatiyakulshreshtha-ai))
- Anagh Mishra
- Aarti Devgun ([@AartiDevgun](https://github.com/AartiDevgun)): web frontend
- Aryan Upadhyay ([@Aryanu1829](https://github.com/Aryanu1829))
- Arnav Agrawal

## 📜 License

Add a license here (for example, MIT).
