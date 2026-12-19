# ShiftLab Advanced | What worst-group accuracy misses

[Live dashboard](https://viveeeeek13.github.io/ShiftLab-Advanced/) · [Research paper (PDF)](https://viveeeeek13.github.io/ShiftLab-Advanced/ShiftLab.pdf) · [Run-level results](runs.csv)

An independent, educational benchmark of four neural training objectives on two UCI datasets. Open **index.html** offline for the interactive chart or **ShiftLab.pdf** for the four-page research report. The original synthetic experiment remains separate.

## Main finding

On Adult, pooled training achieved 85.08% overall accuracy but detected only 48.05% of positive cases in the female group. Across both datasets, paired bootstrap intervals for the change in worst-group accuracy included zero for Group DRO and IRMv1. The dashboard explores how group proportions affect measured accuracy using saved predictions.

## Reproduce

Tested on Apple silicon with Python 3.12, single-threaded CPU training and fixed seeds. From the extracted project directory run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python analyze.py
python bootstrap.py
python -m unittest -v test_shift
python paper.py
```

The two unmodified UCI archives are included. No API keys or additional data downloads are required. The reference run reproduced runs.csv byte for byte on the same machine. Different hardware or package builds can affect numerical results. Models are fit in memory. Rerun training to regenerate predictions. No trained weights are distributed.

## Reading the files

- datasets.py verifies checksums, splits observations and fits encoders on training rows only. Wine split seeds are 42 and 43. Adult uses the official test set and seed 43 for validation. Numeric Adult inputs are age, education number, log1p capital gains and losses, and hours per week. Categorical inputs are work class, marital status, occupation and native country.
- splits.json contains feature counts and split counts in training, validation, test order. Each vector lists A negative, A positive, B negative, B positive. A/B mean red/white or female/male.
- train.py uses ten seeds (0–9) and paired batch sampling. runs.csv stores one selected model per row. Accuracy, recall and specificity are percentages. maxloss and val_loss are cross-entropy in nats. g0 and g1 are group accuracies. cell is the minimum of the four group-specific positive and negative recalls.
- predictions.npz holds binary test predictions ordered by seed, objective (pooled ERM, equal ERM, Group DRO, IRMv1), then test position. Load test labels with datasets.load(name)[2]. No model is intended for decisions about individuals.
- summary.csv reports seed means, Student t half-widths and paired changes. bootstrap.csv holds paired worst-group differences as percentile limits in percentage points. Test records are resampled within groups, preserving group counts. All objectives share seed and row selections. The training split is fixed.
- analyze.py embeds the CSV in dashboard.html to produce index.html. The slider reweights measured group accuracies. It does not retrain or assume new within-group behavior. The narrative text and report captions describe the bundled run. Revisit those if changing the experiment.
- test_shift.py checks the adversary, the IRMv1 penalty and its gradient against an analytic expression, pooled weighting and the reported metrics against held-out predictions.

## Attribution

Both datasets are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Labels, preprocessing, derived predictions and splits are described above and in the paper.

- Becker, B. and Kohavi, R. (1996). [Adult](https://doi.org/10.24432/C5XW20), UCI Machine Learning Repository.
- Cortez, P., Cerdeira, A., Almeida, F., Matos, T. and Reis, J. (2009). [Wine Quality](https://doi.org/10.24432/C56S3T), UCI Machine Learning Repository.
- Sagawa et al. [Distributionally Robust Neural Networks for Group Shifts](https://arxiv.org/abs/1911.08731).
- Arjovsky et al. [Invariant Risk Minimization](https://arxiv.org/abs/1907.02893).

The IRMv1 implementation differentiates each group's minibatch mean loss with respect to a scalar logit multiplier. Group DRO uses exponentiated loss updates. These are adaptations to this protocol. The report is a project study without peer review or claims of algorithmic novelty.

## Publishing

GitHub Pages serves the docs directory. After regenerating the dashboard and paper, copy index.html and ShiftLab.pdf to docs and commit the changes.
