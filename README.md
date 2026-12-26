# Forecasting Walmart sales with LightGBM

This project compares two ways to forecast daily sales for each item in each store. The [M5 dataset](https://www.kaggle.com/c/m5-forecasting-accuracy) covers 3,049 products in 10 stores across California, Texas, and Wisconsin.

## Results

LightGBM scored **1.03** on the weighted error measure, about **22% lower** than the weekly baseline. Lower scores indicate smaller errors.

| Model | Weighted error (mean ± standard deviation) | Mean absolute error |
| --- | ---: | ---: |
| Weekly baseline | 1.32 ± 0.02 | 1.22 |
| LightGBM | 1.03 ± 0.02 | 1.07 |

**The two models use different information.** The [weekly baseline](src/models/naive.py) reads actual sales from seven days before each forecast day. For day 8, it reads actual sales from day 1 of the forecast period. Those sales were unavailable at the original cutoff.

The reported gap therefore cannot establish the gain for two forecasts made at the same cutoff. A fixed-cutoff baseline could repeat the last observed week four times.

## How the backtest works

The [backtest](src/run_backtest.py) uses three 28-day periods.

| Last training day | Forecast days |
| ---: | ---: |
| 1857 | 1858–1885 |
| 1885 | 1886–1913 |
| 1913 | 1914–1941 |

[LightGBM](src/models/lgbm.py) predicts all 28 days in one batch. The model uses the following inputs.

- Sales from 28, 35, 42, 49, and 56 days earlier
- Rolling means over 7, 14, and 28 days, plus standard deviations over 7 and 28 days
- Weekday, month, weekend, and state benefit dates (SNAP)
- Price and the change in price over seven days

The model shifts sales by 28 days before it calculates rolling statistics. It assumes that future prices and calendar dates are known.

The model uses a Tweedie objective with variance power 1.1, 200 trees, 255 leaves, and a learning rate of 0.03.

## How to read the score

The [evaluation code](src/evaluation.py) calculates a version of weighted root mean squared scaled error (WRMSSE).

1. For each item and store, calculate the root mean square of daily changes in training sales.
2. Divide the forecast root mean squared error by that value.
3. Weight each result by its share of revenue in the last 28 training days.
4. Add the weighted results.

This project uses the full training history at the item and store level. The official M5 score uses 12 levels and starts scaling after the first nonzero sale. Compare these scores only within this project.

## Where errors were largest

| Sales pattern | Weekly baseline | LightGBM |
| --- | ---: | ---: |
| High volume | 1.18 | 0.94 |
| Medium volume | 1.39 | 1.04 |
| Low volume | 1.80 | 1.34 |
| Few days without sales | 1.10 | 0.87 |
| Moderate share of days without sales | 1.45 | 1.11 |
| Many days without sales | 1.95 | 1.48 |

Both models had larger errors for items that sold infrequently. The first three rows group items by volume. The last three group them by how often they sold.

## Run the backtest

Use Python 3.10 or later. Accept the [competition rules](https://www.kaggle.com/c/m5-forecasting-accuracy) and configure the Kaggle CLI for your account.

Run these commands from the project folder in a virtual environment.

```bash
python -m pip install -e .
kaggle competitions download -c m5-forecasting-accuracy
unzip m5-forecasting-accuracy.zip -d data/raw/
python src/data.py --data-path data/raw --output-path data/processed/m5_melted_merged.parquet
```

Run both models. Then check the LightGBM errors by group.

```bash
python src/run_backtest.py --model naive --cutoffs 1857 1885 1913
python src/run_backtest.py --model lgbm --cutoffs 1857 1885 1913
python src/run_sliced_eval.py --model lgbm --cutoff-day 1913
```

Each run writes a CSV file to `results/metrics/` and a JSON summary to `results/summary/`.

## Limits and next steps

The models give point forecasts. They do not give prediction intervals or reconcile forecasts across stores and departments. The backtest measures sales errors. It does not measure changes in inventory costs or stockouts.

Useful next checks include a fixed-cutoff weekly baseline, a 28-day moving average, and error by revenue share.

[Model card](model_card_lgbm.md) · [M5 guide](https://mofc.unic.ac.cy/m5-competition/) · [Winning solution](https://www.kaggle.com/c/m5-forecasting-accuracy/discussion/163684)

Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd edition, 2021.

## License

MIT
