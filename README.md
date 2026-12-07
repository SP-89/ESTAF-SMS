# ESTAF-SMS

Reference implementation of **ESTAF-SMS: An EEG Spatiotemporal Attention
Framework for Post-Stroke Functional Score Estimation** (IEEE TNSRE).

ESTAF-SMS estimates FMA-UE (0–66), total motor FMA (0–100) and ADL
(0–100) scores from eyes-closed resting-state EEG spectral sequences,
combining a 1-D CNN, an LSTM, and dual-stream aggregation (temporal
attention + global statistics pooling).

## Data availability

The clinical EEG recordings and clinical scores analyzed in the paper
were collected from stroke patients at Beijing Rehabilitation Hospital,
Capital Medical University, under an ethics protocol (approval no.
2025bkky-051) that **does not permit public release of participant-level
data**. Therefore this repository contains:

- the complete method implementation (preprocessing, feature selection,
  augmentation, model, participant-wise nested cross-validation, and all
  evaluation statistics), and
- a **synthetic-data generator and end-to-end demo** so the full
  pipeline can be executed and inspected without any clinical data.

Requests for data access for non-commercial research purposes may be
directed to the corresponding authors, subject to institutional and
ethics approval.

## Repository layout

```
estaf_sms/
  preprocessing.py   # filtering, window selection, log-PSD, normalization,
                     # input-restriction variants
  features.py        # F-statistic feature selection (training-only),
                     # time warp / noise / shift augmentation (training-only)
  model.py           # CNN -> LSTM -> dual-stream aggregation -> regression;
                     # ablation variants and matched CNN-LSTM control
  training.py        # 5x3 participant-wise nested CV, 24-config inner grid,
                     # early stopping, outer refit, scale clipping
  metrics.py         # MAE, Pearson r, CCC, ICC(A,1), OLS fits, Bland-Altman,
                     # BCa bootstrap CIs, Wilcoxon signed-rank, Holm correction
demo_synthetic.py    # runnable end-to-end demo on synthetic data
```

## Installation

Python >= 3.10.

```bash
pip install -r requirements.txt
```

## Quick start (synthetic demo)

```bash
python demo_synthetic.py --participants 30 --seconds 210 --grid small
```

This generates a synthetic cohort with a planted score–central-alpha
relationship, runs the full nested-CV pipeline and prints pooled MAE,
Pearson r, CCC, ICC(A,1), calibration fits, Bland–Altman statistics and
the signed-rank test. Use `--grid full` for the 24-configuration grid
described in the paper (slower).

The demo illustrates pipeline behavior only; it does not reproduce the
clinical cohort or the results reported in the manuscript.

## Using your own data

`estaf_sms.training.Dataset` expects, per outcome:

- `tensors`: one log-PSD tensor per participant, shape
  `(100 windows, 29 channels, 90 frequency bins)`, produced by
  `estaf_sms.preprocessing.compute_log_psd` from artifact-cleaned EEG
  (ICA artifact removal is performed upstream, e.g., in EEGLAB);
- `labels`: one observed clinical score per participant;
- `scale_range`: the clinical scale bounds used for prediction clipping.

```python
from estaf_sms.training import Dataset, nested_cv
from estaf_sms import metrics

ds = Dataset(tensors=my_tensors, labels=my_labels, scale_range=(0, 66))
out = nested_cv(ds)                      # 24-config grid, 5 outer x 3 inner
print(metrics.mae(my_labels, out["oof"]))
```

Only participants with observed labels for the target should be
included; each participant's windows are kept within a single fold.

## Method configuration (as in the manuscript)

| Component | Setting |
|---|---|
| EEG channels | 29 (10–20 system), 1 kHz sampling |
| Filtering | 0.5–45 Hz band-pass |
| Windows | 2 s, 1-s step; quarter-excess trimming; 100 evenly spaced |
| PSD | single Hann segment, 2000-pt FFT, 90 bins (0.5-Hz spacing), log |
| Feature selection | univariate F statistics, 30 or 300 features, training-only |
| CNN | 16 channels, kernel 5, BN + ReLU, max-pool 2 |
| LSTM | single layer, 16 hidden units |
| Aggregation | attention (0.7) + GAP/GMP statistics via MLP (0.3) |
| Optimizer | AdamW, wd 1e-3, batch 32, grad clip 1.0, MSE on standardized targets |
| Inner grid | features {30,300} x norm {global, participant} x epochs {16,48} x lr {1e-3,5e-3,1e-2} |
| Selection | mean inner-validation MAE (score units); early stop patience 10 |
| Evaluation | 5 outer folds; predictions de-standardized and clipped to scale |

## Citation

If you use this code, please cite the manuscript (citation details will
be updated upon publication).

## License

MIT (code only; no clinical data are included).