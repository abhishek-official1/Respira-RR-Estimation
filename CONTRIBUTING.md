# Contributing to Respira

Respira compares respiratory-rate estimates from ECG and PPG. Keep changes small enough to check without the private study exports.

Run these checks before a pull request:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s streamlit_rr_dashboard -p 'test_*.py'
python -m unittest discover -s cpu_quick_experiments -p 'test_*.py'
```

Use synthetic signals or small public examples in tests. Do not commit recordings, per-window predictions, subject identifiers, checkpoints, or local results. For numerical assertions, explain where the expected value comes from: a hand calculation, a published definition, or a named saved run. Describe any change to signal filtering, units, window lengths, or model selection in the pull request.

Open an issue for a bug report with the smallest shareable reproduction. For a security issue, follow [SECURITY.md](SECURITY.md).
