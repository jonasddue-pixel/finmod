import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import streamlit as st

# ---- fixed inputs: identical to the notebook -----------------------------
start_date = '2010-01-01'
end_date = '2026-11-01'      # yfinance excludes the end date -> October 2026 is the last month
benchmark = 'EXW1.DE'
rf_series = 'ECBDFR'

tickers = ['ADS.DE', 'ALV.DE', 'BAS.DE', 'BAYN.DE', 'BMW.DE', 'DBK.DE', 'DB1.DE', 'DHL.DE',   # Germany
           'DTE.DE', 'IFX.DE', 'MBG.DE', 'MUV2.DE', 'RHM.DE', 'SAP.DE', 'SIE.DE', 'ENR.DE',
           'AI.PA', 'AIR.PA', 'CS.PA', 'BNP.PA', 'BN.PA', 'ENGI.PA', 'EL.PA', 'RMS.PA',         # France
           'OR.PA', 'MC.PA', 'SAF.PA', 'SGO.PA', 'SAN.PA', 'SU.PA', 'TTE.PA', 'DG.PA',
           'ADYEN.AS', 'AD.AS', 'ASML.AS', 'INGA.AS', 'PRX.AS',                                 # Netherlands
           'BBVA.MC', 'SAN.MC', 'IBE.MC', 'ITX.MC',                                             # Spain
           'ENEL.MI', 'ENI.MI', 'RACE.MI', 'ISP.MI', 'UCG.MI',                                  # Italy
           'ABI.BR', 'ARGX.BR',                                                                 # Belgium
           'NOKIA.HE', 'NDA-FI.HE']                                                             # Finland


@st.cache_data(show_spinner="Downloading prices and the risk-free rate...")
def load_data():
    # download once; Streamlit keeps the result in memory, so changing a setting does not re-download
    data = yf.download(tickers + [benchmark], start=start_date, end=end_date,
                       auto_adjust=True, progress=False)
    prices = data['Close'].resample('ME').last()
    prices.index = prices.index.tz_localize(None)

    url = f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={rf_series}'
    rf_data = pd.read_csv(url, index_col=0, parse_dates=True, na_values='.')
    rf_monthly = rf_data[rf_series].resample('ME').mean() / 100 / 12
    return prices, rf_monthly


def run_backtest(prices, rf_monthly, top_n, lookback, skip, cost, start_year):
    stocks = [t for t in tickers if t in prices.columns and prices[t].notna().any()]
    stock_prices = prices[stocks]
    bench_prices = prices[benchmark]

    # returns and momentum signal (notebook Section 3)
    stock_returns = stock_prices / stock_prices.shift(1) - 1
    bench_returns = bench_prices / bench_prices.shift(1) - 1
    momentum = stock_prices.shift(skip) / stock_prices.shift(skip + lookback) - 1
    eligible = momentum.notna() & stock_prices.notna()
    formation_dates = momentum.loc[f'{start_year - 1}-12-31':].index

    # weights (notebook Section 4)
    weights = pd.DataFrame(0.0, index=formation_dates, columns=stocks)
    for date in formation_dates:
        scores = momentum.loc[date][eligible.loc[date]].sort_values(ascending=False)
        weights.loc[date, scores.index[:top_n]] = 1 / top_n

    # backtest (notebook Section 5)
    holding_dates = formation_dates[1:]
    held_weights = weights.shift(1).loc[holding_dates]
    held_returns = stock_returns.loc[holding_dates]
    portfolio_returns = (held_weights * held_returns).sum(axis=1)
    missing = ((held_weights > 0) & held_returns.isna()).sum().sum()

    # transaction costs: cost x change in target weights, paid when the portfolio is formed
    # (the first portfolio is bought from cash, so its change is 1)
    traded = weights.diff().abs().sum(axis=1)
    traded.iloc[0] = 1.0
    portfolio_returns = portfolio_returns - cost * traded.shift(1).loc[holding_dates]

    rf = rf_monthly.reindex(holding_dates)
    returns = pd.DataFrame({'Portfolio': portfolio_returns,
                            'EURO STOXX 50': bench_returns.loc[holding_dates]})

    # cumulative performance (notebook Section 6)
    wealth = (1 + returns).cumprod()
    wealth.loc[formation_dates[0]] = 1.0
    wealth = wealth.sort_index()

    # performance measures (notebook Section 7)
    excess = returns.sub(rf, axis=0)
    active = returns['Portfolio'] - returns['EURO STOXX 50']
    drawdown = (wealth.cummax() - wealth) / wealth.cummax()
    beta = excess['Portfolio'].cov(excess['EURO STOXX 50']) / excess['EURO STOXX 50'].var()
    alpha = excess['Portfolio'].mean() - beta * excess['EURO STOXX 50'].mean()

    table = pd.DataFrame({
        'Final value of 1 EUR': wealth.iloc[-1],
        'Annualised avg. return': 12 * returns.mean(),
        'Volatility': np.sqrt(12) * returns.std(),
        'Sharpe ratio': np.sqrt(12) * excess.mean() / excess.std(),
        'Max drawdown': drawdown.max(),
    }).T
    table.loc['Alpha (annualised)'] = [12 * alpha, np.nan]
    table.loc['Beta'] = [beta, 1.0]
    table.loc['Information ratio'] = [np.sqrt(12) * active.mean() / active.std(), np.nan]

    # current portfolio (notebook Section 8)
    last_date = weights.index[-1]
    holdings = weights.loc[last_date][weights.loc[last_date] > 0].index
    current = pd.DataFrame({'Momentum': momentum.loc[last_date, holdings],
                            'Weight': weights.loc[last_date, holdings]}).sort_values('Momentum', ascending=False)

    turnover = traded.iloc[1:].mean() / 2     # average share of the portfolio replaced per month
    return returns, wealth, drawdown, table, current, last_date, turnover, missing


# ---- page ----------------------------------------------------------------
st.set_page_config(page_title='European Dynamic Momentum Equity Portfolio', layout='wide')
st.title('European Dynamic Momentum Equity Portfolio')
st.write('Each month-end, buy the EURO STOXX 50 stocks with the strongest past returns, equally weighted, '
         'and hold them for one month. Change the assumptions on the left to see how the result compares '
         'with the EURO STOXX 50.')

st.sidebar.header('Assumptions')
top_n = st.sidebar.slider('Number of stocks held', 5, 25, 15)
lookback = st.sidebar.selectbox('Momentum lookback (months)', [6, 9, 12], index=2)
skip_last = st.sidebar.checkbox('Skip the most recent month', value=True)
cost_bps = st.sidebar.slider('Transaction cost (basis points per euro traded)', 0, 50, 0, step=5)
start_year = st.sidebar.slider('First year of the backtest', 2012, 2022, 2015)
st.sidebar.caption('Defaults (15 stocks, 12 months, skip, 0 bps, 2015) reproduce the notebook.')

prices, rf_monthly = load_data()
returns, wealth, drawdown, table, current, last_date, turnover, missing = run_backtest(
    prices, rf_monthly, top_n, lookback, 1 if skip_last else 0, cost_bps / 10000, start_year)

if missing > 0:
    st.warning(f'{missing} held positions have a missing monthly return in the data.')

st.subheader(f'Growth of 1 EUR, {returns.index[0]:%b %Y} - {returns.index[-1]:%b %Y}')
fig, ax = plt.subplots(figsize=(10, 4.5))
wealth.plot(ax=ax, color=['#257de0', '#f47230'], linewidth=2)
ax.set_ylabel('Value of 1 EUR')
ax.grid(True, alpha=0.3)
st.pyplot(fig)

col1, col2 = st.columns(2)
with col1:
    st.subheader('Performance measures')
    st.dataframe(table.round(3))
    st.caption(f'Monthly data. Sharpe, alpha and IR use excess returns over the ECB deposit facility rate. '
               f'Beta is not annualised. Average monthly turnover: {turnover:.0%} of the portfolio.')
with col2:
    st.subheader('Drawdown from previous peak')
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    (-drawdown).plot(ax=ax2, color=['#257de0', '#f47230'], linewidth=2)
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)

st.subheader(f'Current portfolio (formed {last_date:%d %b %Y})')
st.dataframe(current.round(3))

st.caption('Universe: current EURO STOXX 50 constituents (survivorship bias). Benchmark: EXW1.DE, a '
           'dividend-adjusted EURO STOXX 50 ETF. Data: Yahoo Finance and FRED. Past performance does not '
           'guarantee future results.')
