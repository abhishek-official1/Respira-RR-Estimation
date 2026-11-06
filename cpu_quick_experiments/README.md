# Fast CPU experiments on saved RR results

These experiments address the selective RR, uncertainty, and temporal-memory outcomes in `research_outcomes.txt`. They read only the two saved per-window output tables. They do not rerun the notebook, extract waveforms, use a GPU, or train the RR model.

## Run

From the project folder:

```powershell
python -m unittest discover -s cpu_quick_experiments -p 'test_*.py'
python cpu_quick_experiments/experiments.py --budget-seconds 120
```

The script forces BLAS/OpenMP thread counts to one, checks a wall-clock budget (maximum allowed value: 1,800 seconds), and writes only to `cpu_quick_experiments/results`. Its measured analysis time was 0.214 seconds on the current saved outputs. Python startup took roughly another second.

## Methods

1. **Causal RR smoothing.** Compare original estimates with exponential smoothing at fixed weights 0.5 and 0.75. Smoothing uses the current and earlier estimates from the same record, and resets after a gap longer than a window. Select the weight with the lowest subject-mean MAE on the 45 internal subjects; audit that fixed choice on the 42 CapnoBase subjects.
2. **Severe-error risk for abstention.** Fit a small logistic model to predict absolute error at least 5 breaths/min from saved uncertainty, quality, disagreement, and OOD features. Generate internal scores with five-fold subject-separated cross-fitting. Compare against the saved uncertainty alone at 100%, 90%, 80%, and 70% retained coverage. Fit on all internal subjects for the external audit. Thresholds targeting 80% internal coverage are fixed before external evaluation; actual external coverage is reported.

The internal prediction table was previously an internal test set. Reusing its labels for smoothing selection and risk-model fitting changes its role to development data for these experiments. The external set was used only for the final audit in this run; further tuning against its results would forfeit its independent-test role.

## Observed results

- The internally selected smoother was EMA weight **0.5**. External pooled MAE changed from **3.6654** to **3.6140** breaths/min, with coverage remaining **100%**. Mean subject MAE improved by **0.0514** breaths/min; a paired subject bootstrap 95% interval was **-0.0008 to 0.1120**. The interval includes zero, so this is a small, uncertain improvement.
- The learned risk score improved external severe-error AUROC from **0.7670** (uncertainty alone) to **0.7936**, but its internal cross-fitted AUROC was lower: **0.7595** versus **0.7753**. At thresholds learned from internal data, external coverage was **88.91%** with MAE **3.2070** for the risk score, and **89.29%** with MAE **3.2236** for uncertainty alone. Subject-mean MAE was **3.6250** versus **3.6038**, respectively. The risk score is therefore exploratory and should not replace the uncertainty baseline based on this evidence.
- A local run writes exact-coverage curves to `results/selective_results.csv` and the smoothing comparisons and run metadata to the same directory. Those result files are excluded from this public repository because they derive from the separate study exports.

These postprocessing results do not change the notebook's existing outputs or establish a new model-level improvement. A future confirmatory test should use new subjects or another external dataset before changing the main scientific claim.
