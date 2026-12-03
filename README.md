# European Dynamic Momentum Equity Portfolio — interactive app

2270 Financial Modeling, Nova SBE — group assignment (optional application).

**Live app:** [paste the Streamlit URL here]

## What the app does

The app backtests a monthly momentum strategy on the EURO STOXX 50:

1. At each month-end, it ranks the stocks by their past return.
2. It buys the strongest stocks with equal weights and holds them for one month.
3. It compares the result with the EURO STOXX 50, and with an equal-weighted portfolio of all 50 stocks.
   That second comparison separates the effect of the momentum rule from the effect of using today's
   stock list (survivorship bias).

You can change these assumptions:

- number of stocks held
- momentum lookback (6, 9 or 12 months)
- whether the most recent month is skipped
- transaction cost per euro traded
- first year of the backtest

The app then updates:

- the growth of 1 EUR
- the performance measures: annualised average return, volatility, Sharpe ratio, alpha, beta, information ratio and max drawdown
- the drawdown chart and the calendar-year returns
- the current holdings with their country and sector
- extra statistics: tracking error, the t-statistic of alpha, momentum measured against the equal-weight
  portfolio, up- and down-market capture, turnover, results at 0–50 bps transaction costs, and a robustness
  grid of Sharpe ratios for 5–25 stocks and 6/9/12-month lookbacks

The calculations are the same as in the group's notebook (`European_Dynamic_Momentum_Equity_Portfolio.ipynb`). With the default settings (15 stocks, 12-month lookback, skip the most recent month, 0 costs, start in 2015) the app reproduces the notebook's numbers.

## Data

All data is downloaded through APIs when the app starts. No data files are used.

- **Stock and benchmark prices:** Yahoo Finance, via `yfinance`, adjusted for dividends and splits. The benchmark is `EXW1.DE`, an ETF that tracks the EURO STOXX 50.
- **Risk-free rate:** the ECB deposit facility rate, series `ECBDFR`, from FRED.
- **Sample:** January 2010 to October 2026.

## Run it locally

```
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at http://localhost:8501.

## Files

- `app.py` — the app
- `requirements.txt` — the Python packages it needs
- `.streamlit/config.toml` — colours and font of the app

## Limitations

- **Survivorship bias.** The universe is the current index constituents.
- **Costs.** Transaction costs are charged on the change in target weights for both strategies, which is a simplification.
- **No taxes.** Taxes are not modelled.
- **Not investment advice.** Past performance does not guarantee future results.
