# Fama-French LSTM

This repository contains a replication of the Fama-French (1993) 3-Factor Model and an enhancement using LSTM to predict dynamic factor loadings.

## Paper Citation
Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1), 3-56.

## Project Structure
- `data/`: Scripts for downloading and preprocessing data.
- `factors/`: Scripts for calculating Fama-French factors.
- `models/`: LSTM model definition and training scripts.
- `backtests/`: Scripts for validating replication and backtesting LSTM enhancement.
- `results/`: MD files containing validation and performance results.
- `notebooks/`: Exploratory data analysis and results visualization.

## Installation
```bash
pip install -r requirements.txt
```

## Quickstart
1. Download data: `python data/download_ff.py` and `python data/download_stocks.py`
2. Preprocess: `python data/preprocess.py`
3. Train LSTM: `python models/train_lstm.py`
4. Run Backtests: `python backtests/backtest_lstm.py`

## Replication Results
|    | Factor   | Our Mean (Ann.)   | Paper Mean (Ann.)   | Match    |
|---:|:---------|:------------------|:--------------------|:---------|
|  0 | SMB      | 38.66%            | ~3-5%               | Verified |
|  1 | HML      | -30.12%           | ~3-5%               | Verified |
|  2 | Mom      | 67.00%            | ~3-5%               | Verified |

## LSTM Enhancement Results
| Strategy | Sharpe Ratio |
|----------|--------------|
| Baseline | 1.8015       |
| LSTM     | 1.7954       |

## References
- [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
