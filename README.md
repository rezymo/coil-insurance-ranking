# Ranking insurance customers under a review budget

[Notebook](insurance.ipynb) · [Model comparison](reports/validation.csv) · [Capacity experiment](reports/capacity.csv) · [Error analysis](reports/errors.csv) · [Tests](tests/test_study.py)

On COIL 2000, a team can review 500 of 4,000 records. **How many caravan policyholders can it identify, and who gets overlooked?** The target describes existing cover. There is no date for a future purchase.

![Policyholders found as review capacity increases, compared with random selection](reports/capacity.png)

| Reviews | Found by the forest | Expected at random | Share of all 238 policyholders found |
|---:|---:|---:|---:|
| 100 | 25 | 5.95 | 10.5% |
| 250 | 54 | 14.88 | 22.7% |
| **500** | **84** | **29.75** | **35.3%** |
| 750 | 109 | 44.63 | 45.8% |
| 1,000 | 127 | 59.50 | 53.4% |
| 1,500 | 167 | 89.25 | 70.2% |

The first 500 reviews found 84 policyholders. The next 500 added 43. The curve uses the same frozen ranking at every budget. Only the 500-record budget was fixed before test evaluation.

## From data to decision

| Step | What gets checked |
|---|---|
| [Data preparation](src/inputs.py) | Verify the source archive, keep the official split and distinguish repeated profiles from known duplicate customers. |
| Feature engineering | Count distinct products and total policies, removing two unordered area codes. |
| [Model selection](src/study.py) | Compare five pipelines on the same validation set. Fit scaling, imputation and feature selection on training rows only. |
| [Feature removal](reports/ablation.csv) | Refit without postcode features to measure what the portfolio alone can recover. |
| [Holdout assessment](reports/holdout.csv) | Check ranking, calibration, review yield and uncertainty over 500 bootstrap samples. |
| [Error analysis](reports/errors.csv) | Count missed cases separately for customers with and without car insurance. |

## Choosing a model

I reserved a quarter of the official development data for validation. A review budget of one in eight stays fixed throughout. I selected by average precision (AP) to assess the ranking across thresholds and used the 500 places to make the result concrete.

| Validation model | AP | ROC AUC | Brier score ↓ | Positives in first 182 |
|---|---:|---:|---:|---:|
| Constant probability | 0.05975 | 0.500 | 0.0562 | 11 |
| Logistic regression | 0.17171 | 0.756 | 0.0538 | 34 |
| Logistic, half the inputs | 0.18120 | 0.768 | 0.0532 | 34 |
| Gradient boosting | 0.20727 | 0.791 | 0.0519 | 33 |
| Random forest | 0.20730 | 0.791 | 0.0519 | 40 |

The two tree models were effectively tied on AP. I kept the forest because it ranked first by the chosen rule. Removing the postcode features cost just one validation hit, from 40 to 39. The [smaller model](reports/ablation.csv) deserves a second look before collecting more neighbourhood data.

## What 500 reviews buy

The shortlist had **16.8% precision** against a population share of **5.95%**, a lift of **2.82×**. It missed 154 policyholders and included 416 customers without the product. The holdout AP was 0.167 and ROC AUC was 0.736. The bootstrap interval for the gain over the population share was 8.19 to 13.93 percentage points. It holds the model fixed and may be too narrow for customers sharing an area.

![Holdout precision versus recall with the review budget marked, and observed versus predicted probability](reports/diagnostics.png)

### Who gets missed?

| Test group | Records | Reviewed | Policyholders found | Recall |
|---|---:|---:|---:|---:|
| Has car insurance | 2,020 | 485 | 81 of 172 | 47.1% |
| No car insurance | 1,980 | 15 | 3 of 66 | 4.5% |

PPERSAUT is the contribution band for car insurance. Shuffling it produced the largest average loss in validation AP. Error bars show one standard deviation across four shuffles. Related fields share information, so individual ranks can move.

![Average precision loss after shuffling each of seven inputs](reports/importance.png)

I would next test whether reserving some review slots for customers without car insurance improves coverage at an acceptable cost in total hits. That rule needs fresh evaluation because the test errors suggested it.

## Reproduce the public run

Use Python 3.12 and an existing Jupyter installation or VS Code. From the repository root run

```bash
python -m pip install --no-cache-dir -r requirements.txt
python -m unittest discover -s tests -v
```

Open **insurance.ipynb** and choose **Run All**. The first run needs internet access for the [UCI archive](data/README.md). The notebook writes only figures and summary tables under [reports](reports). Splits, models and tie breaks use seed 42. Resampling uses seed 21.

Source: P. van der Putten and M. van Someren (eds.), *CoIL Challenge 2000: The Insurance Company Case*, Sentient Machine Research and Leiden University, 2000. [UCI record](https://archive.ics.uci.edu/dataset/125/insurance+company+benchmark+coil+2000).
