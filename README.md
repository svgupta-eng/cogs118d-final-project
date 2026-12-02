[README.md](https://github.com/user-attachments/files/35719252/README.md)
# COGS 118D Final Project: replicating and extending Palminteri et al. (2017)

## Empirical fits and perseveration extension

Data: `P2017a.mat` (partial feedback) and `P2017b.mat` (complete feedback) from the open repo `hrl-team/decay_1`; put them in `data/` (git-ignored).

```bash
python -m analysis.fit_empirical data results            # fit all models, both experiments, + posterior predictive check
python analysis/summarize_empirical.py results            # BIC comparison, parameter tests, PPC summary
python -m analysis.check_empirical_recovery data results  # simulate from fitted params, refit, check BIC selection
```

- `fit_empirical.py` fits One, Information, Valence, Confirmation, Full, and Confirmation + Perseveration (π) per participant by MLE (15 starts), using the model definitions and bounds in `src/recovery.py`; its fast likelihood is asserted equal to `src.recovery.compute_nll` at start-up.
- `summarize_empirical.py` writes `results/empirical_fit_stats.txt`.
- `check_empirical_recovery.py` checks that BIC can tell Confirmation from Confirmation + π at the fitted parameter values.
