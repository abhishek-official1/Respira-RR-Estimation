# Respira

[![MIT License](https://img.shields.io/badge/license-MIT-2563eb.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg)
[![Checks](https://github.com/abhishek-official1/Respira-RR-Estimation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/abhishek-official1/Respira-RR-Estimation/actions/workflows/ci.yml)

> **Reading the breath between heartbeats.** Respira studies whether heart and pulse recordings can reveal how fast someone is breathing.

## 🫁 The breathing question

**RR means respiratory rate:** the number of breaths taken in one minute. An electrocardiogram (**ECG**) records the heart's electrical activity, while a photoplethysmogram (**PPG**) records changes in blood volume using light. Breathing can leave small patterns in both signals. That makes them useful research inputs when a separate breathing signal is unavailable, though the patterns can be obscured by movement or poor sensor contact. For the physiology behind this approach, see this [review of breathing-rate estimation from ECG and PPG](https://pmc.ncbi.nlm.nih.gov/articles/PMC7612521/).

**Explore:** [Run the dashboard](#run-the-dashboard) · [Read the study notebook](#research-notebook) · [Understand the limits](#what-the-number-means)

### 🗂️ Which recordings inform the study?

The research notebook registers **BIDMC, Fantasia, CEBS, MIT-BIH Polysomnographic Database, WESAD, PPG-DaLiA, CapnoBase, and MIMIC-IV Waveform** recordings. They bring together different ECG, PPG, and breathing-reference signals. This variety lets the study examine whether an estimator trained on some subjects and recording settings still works on others. **CapnoBase is reserved as the final external benchmark** in the default protocol; it is excluded from model fitting and tuning. See the [notebook's dataset registry and protocol](research_notebook.ipynb) for source links and exact roles. For a concrete example, [BIDMC](https://physionet.org/content/bidmc/1.0.0/) contains ECG, PPG, an impedance breathing signal, and annotated breaths.

The recordings themselves are **not in this repository**. You can inspect the notebook and run the upload dashboard without downloading the study datasets, but you need the original data and local exports to reproduce the full study.

### 📊 What comes out?

- A **breaths-per-minute estimate** from available ECG and/or PPG signals.
- The individual candidate estimates and their weights, so a reader can see where the displayed number came from.
- Research comparisons across subjects and datasets, including a separate external check on CapnoBase when the study data are available.

These are research outputs. An estimate shown by the dashboard has not been validated for clinical decisions; see [What the number means](#what-the-number-means).

## ⚙️ How the estimate is made

Respira is a research workspace for estimating RR from ECG and PPG and showing what went into each estimate. The research pipeline builds several breathing-rate candidates, then combines them with a quality-aware physiology mixture of experts. The public CSV dashboard uses a smaller upload path, explained below.

```mermaid
flowchart LR
    ECG[ECG] --> F[Respiratory features]
    PPG[PPG] --> F
    F --> E[14 RR candidates]
    E --> G[Physiology mixture of experts]
    G --> R[RR estimate + source breakdown]
```

## 🧭 What is here

| Part | Purpose |
| --- | --- |
| [`streamlit_rr_dashboard/`](streamlit_rr_dashboard/) | CPU based Streamlit app for CSV uploads and local replay of saved research windows. |
| [`research_notebook.ipynb`](research_notebook.ipynb) | Source only copy of the research notebook; execution outputs and local notebook metadata have been removed. |
| [`cpu_quick_experiments/`](cpu_quick_experiments/) | Small postprocessing comparisons that run against saved per-window result tables, if you have those tables locally. |
| [`requirements.txt`](requirements.txt) | Dependencies for the dashboard and CPU experiments. |

The physiology mixture of experts is the main research model. The public dashboard's **CSV upload** path uses a smaller masked MoE and approximate feature extraction; it is not the full notebook pipeline. Saved-recording replay and the original single neural checkpoint require local study exports that are deliberately absent from this repository.

<a id="run-the-dashboard"></a>
## 🚀 Run the dashboard

Use Python 3.12 or later from the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_rr_dashboard/app.py
```

Open the local address Streamlit prints. Upload an ECG CSV, a PPG CSV, or both. Each needs `time_s` plus its signal column:

```csv
time_s,ecg
0.000,0.13
0.008,0.16
```

The app needs at least 32 seconds of nearly uniform samples at 20–1000 Hz. Uploads are limited to 20 MB per file and five minutes per recording. See the [dashboard guide](streamlit_rr_dashboard/README.md) for the PPG format, controls, and interpretation notes.

<a id="research-notebook"></a>
## 🔬 Research notebook

[`research_notebook.ipynb`](research_notebook.ipynb) contains the study code without executed cell outputs. It expects datasets and processed files under `Data/rr_uncertainty_exports/`. Those files are excluded because they contain study recordings, subject level outputs, and bulky derived data. The notebook is a record of the research workflow, not a quick demo; running it requires separately obtained datasets and considerably more compute than the dashboard.

The CPU comparisons in [`cpu_quick_experiments/README.md`](cpu_quick_experiments/README.md) use two saved per-window tables. They preserve subject separation and treat CapnoBase as a retrospective external audit. Their scripts can be read and tested without those tables, but reproducing the results requires the local exports.

<a id="what-the-number-means"></a>
## 📏 What the number means

The dashboard shows an RR estimate in breaths per minute, the available ECG/PPG candidate estimates, and how the masked MoE weighted them. Candidate spread describes disagreement; **it is not a calibrated confidence interval**. Upload inference has not been validated for clinical decisions. Do not use it to diagnose, monitor, or treat a patient.

The packaged neural checkpoint is a small research artifact for local saved-feature replay. Its original fitted preprocessor was not exported; the reconstructed one does not exactly reproduce the reported training split. That option is experimental and is never used for CSV uploads. Further parity checks and a fresh external cohort are needed before stronger accuracy claims.

## ✅ Check the code

```bash
python -m unittest discover -s streamlit_rr_dashboard -p 'test_*.py'
python -m unittest discover -s cpu_quick_experiments -p 'test_*.py'
```

No API keys are needed. If you deploy the dashboard publicly, use test or de-identified recordings until you have reviewed how the host handles uploaded files.

## 🤝 Contributing and license

The [contribution guide](CONTRIBUTING.md) covers the small, data-free checks used for changes. Project code and documentation are under the [MIT License](LICENSE). The license does not grant rights to third-party ECG or PPG datasets.
