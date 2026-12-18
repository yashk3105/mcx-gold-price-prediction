# MCX gold price forecasting

**Can a neural network predict tomorrow's gold price better than assuming it won't change?** In this experiment, no.

I trained six models, from linear regression to LSTMs, on nine years of daily Indian (MCX) gold prices and compared each one with a simple baseline that repeats today's price.

## Result: predicting the next day

| Model | Test error (lower is better) |
|---|---|
| **Baseline: same price as today** | **0.25** |
| Linear | 0.35 |
| Multi-step dense | 0.41 |
| Convolutional (CNN) | 0.43 |
| Dense | 0.78 |
| Residual LSTM | 2.90 |
| LSTM | 8.60 |

*Mean absolute error on normalized prices, from the test set.*

![Validation and test error for each model. The LSTM has by far the highest test error.](images/test-error.png)

The baseline also won when predicting 30 days ahead (0.87, against 1.48 for the best neural network).

## Why the complex models lost

- **The price moved out of range.** The models trained on the first 70% of the history, when prices were fairly flat. The test period covers the steep rise of 2020, which they had never seen.
- **The LSTM suffered most.** Its error was about 0.9 on validation data and 8.6 on test data.
- **Today's price is a strong predictor.** Daily changes are small, so "no change" is hard to beat.

![Daily price, open, high, low, volume and percentage change from 2012 to 2020. Price rises sharply from 2019.](images/price-history.png)

**What I'd do differently now:** predict daily returns instead of price levels, retrain on a rolling window, and test across several time periods instead of one.

## What's here

| File | Purpose |
|---|---|
| `Web_Scraper.ipynb` | Collects the daily prices from Investing.com |
| `Model_Comparison.ipynb` | Cleans the data, trains the models and compares them |

The notebooks ran on Google Colab in early 2021 with the TensorFlow version of that time. The dataset isn't included.

**Built with:** Python, TensorFlow/Keras, pandas, NumPy, Matplotlib, seaborn

## Credit

The modelling approach and much of the notebook follow TensorFlow's [time series forecasting tutorial](https://www.tensorflow.org/tutorials/structured_data/time_series). I applied it to gold prices and added the data collection and cleaning.
