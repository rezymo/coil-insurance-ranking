# Insurance purchase prediction

**With 500 reviews, how many policyholders can we find?**

On the COIL 2000 test set, a random forest found **84 of 238** caravan policyholders in its first 500 records. A random list of the same size would contain about **30**. The catch is who gets left out. Among 66 policyholders without car insurance, the list reached just three.

[Executed notebook](insurance.ipynb) · [Data and attribution](data/README.md) · [Validation scores](reports/validation.csv) · [Holdout errors](reports/errors.csv)

## What is being predicted?

The public experiment ranks 4,000 customers by whether they already hold caravan insurance. There is no timestamp for a future purchase. A separate study uses confidential quote sessions with a purchase label and a chronological split. The code for both is in [src](src). Only the public experiment and its results appear here.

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

## What about pricing?

The confidential analysis compares conversion and benefit per input across groups, both pooled and with equal day weights. The aggregates do not establish how prices were assigned. A ranking model cannot tell us what the same customer would have done at a different price. No optimal price is claimed.

## Reproduce the public run

Use Python 3.12 and an existing Jupyter installation or VS Code. From the repository root run

```bash
python -m pip install --no-cache-dir -r requirements.txt
python -m unittest discover -s tests -v
```

Open **insurance.ipynb** and choose **Run All**. The first run needs internet access for the [UCI archive](data/README.md). The notebook writes only figures and summary tables under [reports](reports). Splits, models and tie breaks use seed 42. Resampling uses seed 21.

Source: P. van der Putten and M. van Someren (eds.), *CoIL Challenge 2000: The Insurance Company Case*, Sentient Machine Research and Leiden University, 2000. [UCI record](https://archive.ics.uci.edu/dataset/125/insurance+company+benchmark+coil+2000).
