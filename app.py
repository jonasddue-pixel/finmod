import numpy as np
import pandas as pd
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

names = {'ADS.DE': 'Adidas', 'ALV.DE': 'Allianz', 'BAS.DE': 'BASF', 'BAYN.DE': 'Bayer', 'BMW.DE': 'BMW',
         'DBK.DE': 'Deutsche Bank', 'DB1.DE': 'Deutsche Boerse', 'DHL.DE': 'DHL Group',
         'DTE.DE': 'Deutsche Telekom', 'IFX.DE': 'Infineon', 'MBG.DE': 'Mercedes-Benz', 'MUV2.DE': 'Munich Re',
         'RHM.DE': 'Rheinmetall', 'SAP.DE': 'SAP', 'SIE.DE': 'Siemens', 'ENR.DE': 'Siemens Energy',
         'AI.PA': 'Air Liquide', 'AIR.PA': 'Airbus', 'CS.PA': 'AXA', 'BNP.PA': 'BNP Paribas', 'BN.PA': 'Danone',
         'ENGI.PA': 'Engie', 'EL.PA': 'EssilorLuxottica', 'RMS.PA': 'Hermes', 'OR.PA': "L'Oreal", 'MC.PA': 'LVMH',
         'SAF.PA': 'Safran', 'SGO.PA': 'Saint-Gobain', 'SAN.PA': 'Sanofi', 'SU.PA': 'Schneider Electric',
         'TTE.PA': 'TotalEnergies', 'DG.PA': 'Vinci', 'ADYEN.AS': 'Adyen', 'AD.AS': 'Ahold Delhaize',
         'ASML.AS': 'ASML', 'INGA.AS': 'ING Group', 'PRX.AS': 'Prosus', 'BBVA.MC': 'BBVA',
         'SAN.MC': 'Banco Santander', 'IBE.MC': 'Iberdrola', 'ITX.MC': 'Inditex', 'ENEL.MI': 'Enel',
         'ENI.MI': 'Eni', 'RACE.MI': 'Ferrari', 'ISP.MI': 'Intesa Sanpaolo', 'UCG.MI': 'UniCredit',
         'ABI.BR': 'AB InBev', 'ARGX.BR': 'argenx', 'NOKIA.HE': 'Nokia', 'NDA-FI.HE': 'Nordea'}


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

    # comparison: equal weights on every stock with a price (same list, no momentum selection)
    weights_ew = stock_prices.loc[formation_dates].notna().astype(float)
    weights_ew = weights_ew.div(weights_ew.sum(axis=1), axis=0)
    ew_returns = (weights_ew.shift(1).loc[holding_dates] * held_returns).sum(axis=1)
    traded_ew = weights_ew.diff().abs().sum(axis=1)
    traded_ew.iloc[0] = 1.0
    ew_returns = ew_returns - cost * traded_ew.shift(1).loc[holding_dates]

    rf = rf_monthly.reindex(holding_dates)
    returns = pd.DataFrame({'Portfolio': portfolio_returns,
                            'Equal-weight 50': ew_returns,
                            'EURO STOXX 50': bench_returns.loc[holding_dates]})

    # cumulative performance (notebook Section 6)
    wealth = (1 + returns).cumprod()
    wealth.loc[formation_dates[0]] = 1.0
    wealth = wealth.sort_index()

    # performance measures (notebook Section 7)
    excess = returns.sub(rf, axis=0)
    drawdown = (wealth.cummax() - wealth) / wealth.cummax()

    table = pd.DataFrame({
        'Final value of 1 EUR': wealth.iloc[-1],
        'Annualised avg. return': 12 * returns.mean(),
        'Volatility': np.sqrt(12) * returns.std(),
        'Sharpe ratio': np.sqrt(12) * excess.mean() / excess.std(),
        'Max drawdown': drawdown.max(),
    }).T
    for name in ['Portfolio', 'Equal-weight 50']:
        beta = excess[name].cov(excess['EURO STOXX 50']) / excess['EURO STOXX 50'].var()
        alpha = excess[name].mean() - beta * excess['EURO STOXX 50'].mean()
        active = returns[name] - returns['EURO STOXX 50']
        table.loc['Alpha (annualised)', name] = 12 * alpha
        table.loc['Beta', name] = beta
        table.loc['Information ratio', name] = np.sqrt(12) * active.mean() / active.std()
    table.loc['Beta', 'EURO STOXX 50'] = 1.0

    # current portfolio (notebook Section 8)
    last_date = weights.index[-1]
    holdings = weights.loc[last_date][weights.loc[last_date] > 0].index
    current = pd.DataFrame({'Momentum': momentum.loc[last_date, holdings],
                            'Weight': weights.loc[last_date, holdings]}).sort_values('Momentum', ascending=False)

    turnover = traded.iloc[1:].mean() / 2     # average share of the portfolio replaced per month
    return returns, wealth, drawdown, table, current, last_date, turnover, missing



# ---- page ----------------------------------------------------------------
st.set_page_config(page_title='European Dynamic Momentum Portfolio', page_icon='📈', layout='wide')

st.title('European Dynamic Momentum Equity Portfolio')
st.markdown('A rules-based strategy that holds the **strongest EURO STOXX 50 stocks** of the past year, '
            'equally weighted and rebalanced every month. Adjust the assumptions in the sidebar to see how '
            'the strategy would have performed against the EURO STOXX 50.')

with st.sidebar:
    st.header('Assumptions')
    top_n = st.slider('Number of stocks held', 5, 25, 15,
                      help='The portfolio buys this many top-ranked stocks, each with weight 1/N.')
    lookback = st.selectbox('Momentum lookback (months)', [6, 9, 12], index=2,
                            help='How many past monthly returns the ranking is based on.')
    skip_last = st.checkbox('Skip the most recent month', value=True,
                            help='Standard in momentum research: the latest month tends to reverse.')
    cost_bps = st.slider('Transaction cost (bps per euro traded)', 0, 50, 0, step=5,
                         help='1 bp = 0.01%. Charged on the change in target weights each month.')
    start_year = st.slider('First year of the backtest', 2012, 2022, 2015)
    st.divider()
    st.caption('The defaults (15 stocks, 12 months, skip, 0 bps, 2015) reproduce the group notebook.')

prices, rf_monthly = load_data()
returns, wealth, drawdown, table, current, last_date, turnover, missing = run_backtest(
    prices, rf_monthly, top_n, lookback, 1 if skip_last else 0, cost_bps / 10000, start_year)

if missing > 0:
    st.warning(f'{missing} held positions have a missing monthly return in the data.')

ptf, bench = 'Portfolio', 'EURO STOXX 50'
colors = ['#257de0', '#00b894', '#f47230']    # portfolio, equal-weight 50, benchmark

# ---- headline numbers ------------------------------------------------------
st.caption(f'Backtest {returns.index[0]:%b %Y} – {returns.index[-1]:%b %Y} · monthly data · '
           f'differences shown against the EURO STOXX 50')
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric('Value of 1 EUR', f"€{table.loc['Final value of 1 EUR', ptf]:.2f}",
          f"{table.loc['Final value of 1 EUR', ptf] - table.loc['Final value of 1 EUR', bench]:+.2f}")
k2.metric('Annualised return', f"{table.loc['Annualised avg. return', ptf]:.1%}",
          f"{table.loc['Annualised avg. return', ptf] - table.loc['Annualised avg. return', bench]:+.1%}")
k3.metric('Sharpe ratio', f"{table.loc['Sharpe ratio', ptf]:.2f}",
          f"{table.loc['Sharpe ratio', ptf] - table.loc['Sharpe ratio', bench]:+.2f}")
k4.metric('Max drawdown', f"{table.loc['Max drawdown', ptf]:.1%}",
          f"{table.loc['Max drawdown', ptf] - table.loc['Max drawdown', bench]:+.1%}", delta_color='inverse')
k5.metric('Alpha (annualised)', f"{table.loc['Alpha (annualised)', ptf]:.1%}",
          help=f"Return not explained by market exposure. Beta = {table.loc['Beta', ptf]:.2f}.")

tab1, tab2, tab3, tab4 = st.tabs(['Performance', 'Risk', 'Current portfolio', 'Method'])

with tab1:
    st.subheader('Growth of 1 EUR')
    st.line_chart(wealth, color=colors, y_label='Value of 1 EUR')
    st.subheader('Performance measures')
    display = pd.DataFrame(index=table.index, columns=table.columns, dtype=object)
    for row in table.index:
        for col in table.columns:
            value = table.loc[row, col]
            if pd.isna(value):
                display.loc[row, col] = '–'
            elif row in ['Annualised avg. return', 'Volatility', 'Max drawdown', 'Alpha (annualised)']:
                display.loc[row, col] = f'{value:.2%}'
            else:
                display.loc[row, col] = f'{value:.2f}'
    st.dataframe(display, width='stretch')
    st.caption(f'Sharpe ratio, alpha and information ratio use excess returns over the ECB deposit facility '
               f'rate. Beta is not annualised. Average monthly turnover: {turnover:.0%} of the portfolio.')

with tab2:
    st.subheader('Drawdown from previous peak')
    st.line_chart(-drawdown * 100, color=colors, y_label='Drawdown (%)')
    st.subheader('Calendar-year returns (%)')
    annual = (1 + returns).groupby(returns.index.year).prod() - 1
    annual.index = annual.index.astype(str)
    st.bar_chart(annual * 100, color=colors, stack=False, y_label='Return (%)')

with tab3:
    st.subheader(f'Holdings formed {last_date:%d %b %Y}')
    holdings = pd.DataFrame({'Company': [names.get(t, t) for t in current.index],
                             f'{lookback}-month momentum': [f'{m:.1%}' for m in current['Momentum']],
                             'Weight': [f'{w:.2%}' for w in current['Weight']]}, index=current.index)
    holdings.index.name = 'Ticker'
    st.dataframe(holdings, width='stretch', height=35 * (len(holdings) + 1) + 3)

with tab4:
    st.markdown(f'''
**Rule.** At each month-end, rank the EURO STOXX 50 stocks by their return over the lookback period
(optionally skipping the most recent month). Buy the top N with equal weights and hold them for one month.
The portfolio is formed at month-end *t* and earns the return of month *t+1*, so there is no look-ahead bias.

**Data.** Prices adjusted for dividends and splits come from Yahoo Finance (`yfinance`). The benchmark is
`EXW1.DE`, an ETF that tracks the EURO STOXX 50 and includes dividends. The risk-free rate is the ECB deposit
facility rate (FRED `ECBDFR`), averaged over each month and divided by 12.

**Equal-weight 50.** A comparison portfolio that holds every stock in the same list with equal weights,
rebalanced monthly.
- **Equal-weight 50 vs. EURO STOXX 50** shows how much a backtest on today's stocks gains from the stock list
  alone (survivorship bias, plus equal instead of market-cap weighting).
- **Momentum vs. Equal-weight 50** shows what the momentum selection adds on top of that.

**Limitations.**
- **Survivorship bias.** The universe is today's index constituents. The Equal-weight 50 comparison shows the
  size of this effect but does not remove it.
- **Costs.** They are charged on the change in target weights, for both strategies. This is a simplification
  that ignores the trading needed to rebalance weights that drift with prices.
- **No taxes.** Taxes are not modelled.
- **Not investment advice.** Past performance does not guarantee future results.
''')
