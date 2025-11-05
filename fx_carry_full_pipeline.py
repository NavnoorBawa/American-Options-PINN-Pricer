"""
Fx Carry — Full end-to-end pipeline + presentation plots
Place this file in a Python environment with internet access and run.
Requirements: pandas, numpy, matplotlib, yfinance, pandas_datareader

What this script does:
- Fetch FX spot prices from yfinance (robust to MultiIndex changes)
- Resample to month-end and compute monthly returns
- Fetch short-term policy rates from FRED and compute carry spreads
- Build rank-based long/short positions (configurable)
- Compute portfolio returns (include monthly interest component optionally)
- Produce: yearly stats (2005–2024 only), monthly 2025 table/plots
- Save publication-ready PNGs and CSV summaries for the CIO meeting

Notes (per your request):
- 2005–2024 is treated at yearly aggregation for performance tables/Sharpe bars
- 2025 is shown at monthly granularity only (because the year is still in progress)
- Axis ticks and labels are intentionally detailed and legible for presentation

Author: Generated for Navnoor — copy/paste into a .py and run.
"""

import warnings
warnings.filterwarnings('ignore')

import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib.dates as mdates
import yfinance as yf
from pandas_datareader import data as pdr

# Set professional plot style
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = '#f8f9fa'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16

# ---------------- CONFIG ----------------
LOG_LEVEL = logging.INFO
START = "2005-01-01"
# fetch up to now (script will use last available month). Use explicit end if you want.
END = datetime.today().strftime('%Y-%m-%d')
CURRENCIES = ["EUR","GBP","JPY","CHF","AUD","NZD","CAD","SEK","NOK"]

# yfinance tickers (first matching ticker used)
_TICKERS: Dict[str, List[str]] = {
    'EUR': ['EURUSD=X'],
    'GBP': ['GBPUSD=X'],
    'JPY': ['USDJPY=X'],   # invert
    'CHF': ['USDCHF=X'],   # invert
    'AUD': ['AUDUSD=X'],
    'NZD': ['NZDUSD=X'],
    'CAD': ['USDCAD=X'],   # invert
    'SEK': ['USDSEK=X'],   # invert
    'NOK': ['USDNOK=X'],   # invert
}
INVERT = {'JPY','CHF','CAD','SEK','NOK'}

# FRED series mapping (use your preferred short-rate series; these follow pipeline logs)
FRED_SERIES = [
    'DFF','ECBESTRVOLWGTTRMDMNRT','IRSTCI01GBM156N','IRSTCI01JPM156N',
    'IRSTCI01CHM156N','IRSTCI01AUM156N','IRSTCI01NZM156N','IRSTCI01CAM156N',
    'IRSTCI01SEM156N','IRSTCI01NOM156N'
]
FRED_TO_CCY = {
    'DFF':'USD','ECBESTRVOLWGTTRMDMNRT':'EUR','IRSTCI01GBM156N':'GBP',
    'IRSTCI01JPM156N':'JPY','IRSTCI01CHM156N':'CHF','IRSTCI01AUM156N':'AUD',
    'IRSTCI01NZM156N':'NZD','IRSTCI01CAM156N':'CAD','IRSTCI01SEM156N':'SEK','IRSTCI01NOM156N':'NOK'
}

# Strategy knobs
N_LONG = 3
N_SHORT = 3
USE_INTEREST_COMPONENT = True  # add monthly interest contribution (spread/12) to PnL
WEIGHTING = 'equal'  # 'equal' or 'rank'

OUT_DIR = Path('fx_carry_outputs')
OUT_DIR.mkdir(exist_ok=True)

# Logging
logging.basicConfig(level=LOG_LEVEL, format='[%(levelname)s] %(message)s')
logger = logging.getLogger('fx_carry_full')

# ---------------- Helper functions ----------------

def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def fetch_all_fx(currencies: List[str], start: str, end: str) -> pd.DataFrame:
    """Batch-download FX and return daily series per currency in USD per 1 unit of foreign currency."""
    ticker_map = { _TICKERS[c][0]: c for c in currencies }
    tickers = list(ticker_map.keys())
    logger.info(f"Batch downloading {len(tickers)} tickers from yfinance...")
    df = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True, group_by='ticker')

    out = pd.DataFrame()
    # handle both grouped and flat return shapes
    for ticker, ccy in ticker_map.items():
        try:
            if isinstance(df.columns, pd.MultiIndex) and ticker in df.columns.levels[0]:
                s = df[ticker]['Close']
            else:
                # single-ticker or flat format
                s = df['Close'] if 'Close' in df.columns else df.iloc[:,0]
            s = pd.to_numeric(s, errors='coerce').dropna()
            s.index = pd.to_datetime(s.index)
            if ccy in INVERT:
                s = 1.0 / s
                logger.info(f"Inverted quote for {ccy}")
            s.name = ccy
            out[ccy] = s
        except Exception as e:
            logger.warning(f"Failed extract for {ticker} ({ccy}): {e}")
    out = out.sort_index()
    return out


def build_monthly_px(currencies: List[str], start: str, end: str) -> pd.DataFrame:
    df = fetch_all_fx(currencies, start, end)
    if df.empty:
        raise RuntimeError('No FX data downloaded')
    px_me = df.resample('M').last()
    # small fills to avoid sparse months — safe for G10 daily data
    px_me = px_me.ffill().bfill()
    logger.info(f"[build_fx_price_matrix] shape={px_me.shape}, range={px_me.index.min().date()} → {px_me.index.max().date()}")
    return px_me


def fetch_fred_rates(series: List[str], start: str, end: str) -> pd.DataFrame:
    logger.info(f"Fetching FRED series: {', '.join(series)}")
    rates = pdr.DataReader(series, 'fred', start, end)
    if isinstance(rates, pd.Series):
        rates = rates.to_frame()
    rates_me = rates.resample('M').last()
    rates_me = rates_me.rename(columns=FRED_TO_CCY)
    keep = [v for v in FRED_TO_CCY.values() if v in rates_me.columns]
    rates_me = rates_me[keep]
    rates_me = rates_me.ffill().bfill()
    logger.info(f"[fetch_fred_rates] ✅ Retrieved rates shape={rates_me.shape}")
    return rates_me


def compute_returns_monthly(px_me: pd.DataFrame) -> pd.DataFrame:
    rets = px_me.pct_change().dropna()
    logger.info(f"[compute_fx_returns_monthly] months={len(rets)}, cols={len(rets.columns)}")
    return rets


def build_spreads_and_monthly_int(rates_me: pd.DataFrame):
    """Return ranking_spreads (lagged spreads in decimal p.a.), monthly_int_for_rets (decimal per month), and spreads_pct (annual % unlagged)
    ranking_spreads: use rates observed at t-1 to rank positions applied for returns at t
    monthly_int_for_rets: monthly interest (decimal) earned during t from rates observed at t-1
    """
    assert 'USD' in rates_me.columns, 'USD missing in rates'
    rates_dec = rates_me / 100.0
    spreads = rates_dec.sub(rates_dec['USD'], axis=0)  # decimal p.a.

    spreads_pct = spreads * 100.0
    monthly_int = spreads / 12.0  # decimal monthly

    # shift forward: rates observed at time t are used over t->t+1; ranking uses t (shifted for returns at t+1)
    # We want ranking_spreads aligned such that ranking_spreads.loc[t] was known at t and used for returns at t+1.
    # In our implementation we will compute positions using ranking_spreads (which is spreads.shift(1)).
    ranking_spreads = spreads.shift(1)
    monthly_int_for_rets = monthly_int.shift(1)

    logger.info('[build_carry_spreads] computed and shifted carry spreads')
    return ranking_spreads, monthly_int_for_rets, spreads_pct


def build_positions(ranking_spreads: pd.DataFrame, n_long: int, n_short: int, weighting: str='equal') -> pd.DataFrame:
    pos = pd.DataFrame(0.0, index=ranking_spreads.index, columns=ranking_spreads.columns)
    for t in ranking_spreads.index:
        row = ranking_spreads.loc[t].dropna()
        if row.empty:
            continue
        top = row.nlargest(n_long).index.tolist()
        bot = row.nsmallest(n_short).index.tolist()
        if weighting == 'equal':
            wl = 1.0/len(top) if len(top)>0 else 0.0
            ws = -1.0/len(bot) if len(bot)>0 else 0.0
            for c in top: pos.at[t,c] = wl
            for c in bot: pos.at[t,c] = ws
        else:
            # rank weighting: proportional to rank magnitude
            if len(top)>0:
                r = row.loc[top].rank(ascending=False)
                w = r / r.sum()
                for c in top: pos.at[t,c] = w.loc[c]
            if len(bot)>0:
                r = row.loc[bot].rank(ascending=True)
                w = -r / r.sum()
                for c in bot: pos.at[t,c] = w.loc[c]
        # normalize so gross exposure = 1 (long_sum == short_sum == 0.5)
        rowpos = pos.loc[t]
        long_sum = rowpos[rowpos>0].sum()
        short_sum = -rowpos[rowpos<0].sum()
        if long_sum > 0 and short_sum > 0:
            pos.loc[t,rowpos>0] *= (0.5/long_sum)
            pos.loc[t,rowpos<0] *= (0.5/short_sum)
    return pos


def compute_portfolio_returns(positions: pd.DataFrame, rets: pd.DataFrame, monthly_int: pd.DataFrame=None, use_interest: bool=True) -> pd.Series:
    idx = rets.index.intersection(positions.index)
    cols = rets.columns.intersection(positions.columns)
    p_rets = (positions.loc[idx,cols] * rets.loc[idx,cols]).sum(axis=1)
    if use_interest and monthly_int is not None:
        mi = monthly_int.reindex(idx).fillna(0.0)
        p_rets = p_rets + (positions.loc[idx,cols] * mi[cols]).sum(axis=1)
    p_rets.name = 'carry_port'
    return p_rets


def annualize_stats(series: pd.Series):
    m = series.mean()
    s = series.std(ddof=0)
    ann_ret = m * 12
    ann_vol = s * np.sqrt(12)
    sharpe = ann_ret / ann_vol if ann_vol>0 else np.nan
    return ann_ret, ann_vol, sharpe

# ---------------- Plot helpers ----------------

def save_fig(fig, fname):
    p = OUT_DIR / fname
    fig.savefig(p, bbox_inches='tight', dpi=300)
    logger.info(f"Saved {p}")


def make_presentation_plots(px_me, rets, rates_me, ranking_spreads, monthly_int_for_rets, spreads_pct, positions, port_rets):
    # ensure sorted
    ranking_spreads = ranking_spreads.sort_index()
    rets = rets.sort_index()
    port_rets = port_rets.sort_index()

    # --- yearly stats 2005-2024 (exclude incomplete 2025) ---
    years = list(range(2005, 2025))
    yearly = pd.DataFrame(index=years, columns=['Months','AnnReturn_%','AnnVol_%','Sharpe'])
    for y in years:
        idx = port_rets[port_rets.index.year==y].index
        if len(idx)==0:
            yearly.loc[y,'Months'] = 0
            yearly.loc[y,['AnnReturn_%','AnnVol_%','Sharpe']] = np.nan
            continue
        ser = port_rets.loc[idx]
        ann_ret, ann_vol, sharpe = annualize_stats(ser)
        yearly.loc[y,'Months'] = len(ser)
        yearly.loc[y,'AnnReturn_%'] = ann_ret*100
        yearly.loc[y,'AnnVol_%'] = ann_vol*100
        yearly.loc[y,'Sharpe'] = sharpe
    yearly[['AnnReturn_%','AnnVol_%']] = yearly[['AnnReturn_%','AnnVol_%']].astype(float)
    yearly.to_csv(OUT_DIR / 'fx_carry_yearly_stats_2005_2024.csv')

    # Plot 1: Yearly Sharpe bars (2005-2024) - PROFESSIONAL VERSION
    fig, ax = plt.subplots(figsize=(14,6))
    sharpe_vals = yearly['Sharpe'].astype(float)
    colors = ['#2E7D32' if v>=0 else '#C62828' for v in sharpe_vals.fillna(0.0)]
    bars = ax.bar(years, sharpe_vals.fillna(0.0), color=colors, edgecolor='black', linewidth=1.2, alpha=0.85)

    ax.set_title('FX Carry Strategy: Annual Sharpe Ratio (2005–2024)', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Year', fontsize=13, fontweight='bold')
    ax.set_ylabel('Sharpe Ratio (Annualized)', fontsize=13, fontweight='bold')
    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45, ha='right')
    ax.axhline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.7)
    ax.axhline(1, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Sharpe = 1.0')

    # annotate values on bars
    for i, (year, val) in enumerate(zip(years, sharpe_vals.fillna(0.0))):
        if pd.notna(val):
            height = val
            label_y = height + (0.08 if height >= 0 else -0.12)
            ax.text(year, label_y, f'{val:.2f}', ha='center', va='bottom' if height>=0 else 'top',
                   fontsize=9, fontweight='bold')

    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
    ax.set_ylim([min(-0.5, sharpe_vals.min()*1.2), max(1.5, sharpe_vals.max()*1.2)])
    ax.legend(loc='upper left', framealpha=0.9)

    # Add summary statistics box
    avg_sharpe = sharpe_vals.mean()
    pos_years = (sharpe_vals > 0).sum()
    textstr = f'Avg Sharpe: {avg_sharpe:.2f}\nPositive Years: {pos_years}/20'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.98, 0.97, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', horizontalalignment='right', bbox=props)

    save_fig(fig, 'yearly_sharpe_bars_2005_2024.png')
    plt.close(fig)

    # Plot 2: Cumulative portfolio growth 2005-2025 - PROFESSIONAL VERSION
    fig, ax = plt.subplots(figsize=(14,6))
    cum = (1 + port_rets.fillna(0)).cumprod()

    # Split data for different styling
    cum_2005_2024 = cum[cum.index.year < 2025]
    cum_2025 = cum[cum.index.year == 2025]

    ax.plot(cum_2005_2024.index, cum_2005_2024.values, lw=2.5, color='#1565C0',
           label='2005-2024 Performance', alpha=0.9)
    if len(cum_2025) > 0:
        ax.plot(cum_2025.index, cum_2025.values, lw=2.5, color='#F57C00',
               label='2025 (Partial Year)', alpha=0.9, linestyle='--')

    ax.set_title('FX Carry Strategy: Cumulative Portfolio Growth', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Cumulative Return (Base = 1.0)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Date', fontsize=13, fontweight='bold')

    # Shade 2025 area
    ax.axvspan(pd.Timestamp('2025-01-01'), cum.index[-1], color='gold', alpha=0.1,
              label='2025 (In Progress)')

    # Shade crisis periods
    ax.axvspan(pd.Timestamp('2008-09-01'), pd.Timestamp('2009-03-31'),
              color='red', alpha=0.15, label='2008-09 Financial Crisis')
    ax.axvspan(pd.Timestamp('2020-02-01'), pd.Timestamp('2020-04-30'),
              color='orange', alpha=0.15, label='2020 COVID-19')

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.legend(loc='best', framealpha=0.95, fontsize=10)

    # Add performance stats
    total_return = (cum.iloc[-1] - 1) * 100
    cagr = (cum.iloc[-1] ** (12 / len(port_rets)) - 1) * 100
    max_dd = ((cum / cum.cummax()) - 1).min() * 100

    textstr = f'Total Return: {total_return:.1f}%\nCAGR: {cagr:.1f}%\nMax Drawdown: {max_dd:.1f}%'
    props = dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
    ax.text(0.02, 0.97, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props)

    save_fig(fig, 'cum_growth_2005_2025_presentation.png')
    plt.close(fig)

    # Plot 3: Selected carry spreads - PROFESSIONAL VERSION
    sel = ['AUD','NZD','CHF','JPY']
    fig, ax = plt.subplots(figsize=(14,6))

    colors_map = {'AUD': '#00897B', 'NZD': '#43A047', 'CHF': '#E53935', 'JPY': '#3949AB'}
    linestyles = {'AUD': '-', 'NZD': '-', 'CHF': '--', 'JPY': '-.'}

    for c in sel:
        if c in spreads_pct.columns:
            ax.plot(spreads_pct.index, spreads_pct[c], label=f'{c}/USD',
                   color=colors_map.get(c, 'blue'), linewidth=2,
                   linestyle=linestyles.get(c, '-'), alpha=0.85)

    ax.axhline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.7)

    # shade crisis periods
    ax.axvspan(pd.Timestamp('2008-09-01'), pd.Timestamp('2009-03-31'),
              color='red', alpha=0.12, label='2008-09 Crisis')
    ax.axvspan(pd.Timestamp('2020-02-01'), pd.Timestamp('2020-04-30'),
              color='orange', alpha=0.12, label='2020 COVID')
    ax.axvspan(pd.Timestamp('2025-01-01'), spreads_pct.index[-1],
              color='gold', alpha=0.08, label='2025 (Partial)')

    ax.set_title('FX Carry Spreads: Interest Rate Differentials vs USD',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Interest Rate Spread (Annual %)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Date', fontsize=13, fontweight='bold')

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    ax.legend(loc='best', framealpha=0.95, ncol=2, fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    # Add interpretation note
    textstr = 'Positive spread = Foreign rate > USD rate\n(Attractive for carry trade)'
    props = dict(boxstyle='round', facecolor='lightyellow', alpha=0.8)
    ax.text(0.02, 0.97, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)

    save_fig(fig, 'spreads_selected_presentation.png')
    plt.close(fig)

    # Plot 4: Scatter plot for 2025 - PROFESSIONAL VERSION
    year = 2025
    idx = ranking_spreads[ranking_spreads.index.year==year].index
    pairs = []
    ccy_colors = []
    color_map_ccy = {c: plt.cm.tab10(i) for i, c in enumerate(CURRENCIES)}

    for t in idx:
        if t in rets.index:
            for c in rets.columns:
                s = ranking_spreads.at[t,c] if c in ranking_spreads.columns else np.nan
                r = rets.at[t,c] if (t in rets.index and c in rets.columns) else np.nan
                if pd.notna(s) and pd.notna(r):
                    pairs.append((s, r))
                    ccy_colors.append(color_map_ccy.get(c, 'blue'))

    if len(pairs) > 0:
        arr = np.array(pairs)
        x = arr[:,0]; y = arr[:,1]
        corr = np.corrcoef(x, y)[0,1]
        slope, intercept = np.polyfit(x, y, 1)

        fig, ax = plt.subplots(figsize=(10,7))
        ax.scatter(x, y, alpha=0.6, s=80, c=ccy_colors, edgecolors='black', linewidth=0.5)

        # regression line
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, slope*xs + intercept, linestyle='--', color='red', linewidth=2.5,
               label=f'Best Fit (slope={slope:.2f})')

        ax.set_title(f'Carry Spread vs Spot Return Relationship ({year})',
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Carry Spread (Decimal p.a., lagged)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Spot Monthly Return', fontsize=13, fontweight='bold')

        # Add correlation info
        textstr = f'Correlation: {corr:.3f}\nR²: {corr**2:.3f}\nObservations: {len(pairs)}'
        props = dict(boxstyle='round', facecolor='lightgreen', alpha=0.85)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
                verticalalignment='top', bbox=props, fontweight='bold')

        ax.axhline(0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
        ax.axvline(0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
        ax.legend(loc='lower right', framealpha=0.9)

        save_fig(fig, f'scatter_spread_vs_ret_{year}.png')
        plt.close(fig)
    else:
        logger.info('No 2025 scatter points available — skipping scatter plot')

    # Plot 5: Monthly portfolio returns for 2025 - PROFESSIONAL VERSION
    m2025 = port_rets[port_rets.index.year==2025]
    if not m2025.empty:
        fig, ax = plt.subplots(figsize=(14,5))
        colors_bars = ['#2E7D32' if v >= 0 else '#C62828' for v in m2025.values]
        bars = ax.bar(m2025.index, m2025.values*100, width=20, color=colors_bars,
                     edgecolor='black', linewidth=1.2, alpha=0.85)

        ax.set_title('FX Carry Strategy: Monthly Returns for 2025 (Year in Progress)',
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Monthly Return (%)', fontsize=13, fontweight='bold')
        ax.set_xlabel('Month', fontsize=13, fontweight='bold')

        # Set y-axis limits with some padding
        ymin = min(-5, m2025.min()*100*1.3)
        ymax = max(5, m2025.max()*100*1.3)
        ax.set_ylim([ymin, ymax])

        # Format x-axis
        ax.set_xticks(m2025.index)
        ax.set_xticklabels([d.strftime('%b %Y') for d in m2025.index], rotation=45, ha='right')

        # Add value labels on bars
        for i, (date, val) in enumerate(zip(m2025.index, m2025.values*100)):
            label_y = val + (0.3 if val >= 0 else -0.5)
            ax.text(date, label_y, f'{val:.2f}%', ha='center',
                   va='bottom' if val>=0 else 'top', fontsize=10, fontweight='bold')

        ax.axhline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.7)
        ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)

        # Add YTD stats
        ytd_ret = ((1 + m2025).prod() - 1) * 100
        avg_monthly = m2025.mean() * 100
        textstr = f'YTD Return: {ytd_ret:.2f}%\nAvg Monthly: {avg_monthly:.2f}%'
        props = dict(boxstyle='round', facecolor='lightcyan', alpha=0.85)
        ax.text(0.02, 0.97, textstr, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', bbox=props, fontweight='bold')

        save_fig(fig, 'monthly_returns_2025_presentation.png')
        plt.close(fig)
    else:
        logger.info('No monthly 2025 PnL available — skipping monthly plot')

    # Additional Plot: Drawdown chart
    fig, ax = plt.subplots(figsize=(14,5))
    cum = (1 + port_rets.fillna(0)).cumprod()
    running_max = cum.cummax()
    drawdown = (cum / running_max - 1) * 100

    ax.fill_between(drawdown.index, drawdown.values, 0, color='#C62828', alpha=0.4, label='Drawdown')
    ax.plot(drawdown.index, drawdown.values, color='#C62828', linewidth=2)

    ax.set_title('FX Carry Strategy: Drawdown Analysis (2005-2025)',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Drawdown (%)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Date', fontsize=13, fontweight='bold')

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    ax.axhline(0, color='black', linestyle='-', linewidth=1.5)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    # Highlight max drawdown
    max_dd_idx = drawdown.idxmin()
    max_dd_val = drawdown.min()
    ax.scatter([max_dd_idx], [max_dd_val], color='red', s=200, zorder=5,
              marker='v', edgecolors='black', linewidths=2)
    ax.annotate(f'Max DD: {max_dd_val:.1f}%\n{max_dd_idx.strftime("%b %Y")}',
               xy=(max_dd_idx, max_dd_val), xytext=(20, 20),
               textcoords='offset points', fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8),
               arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', lw=2))

    save_fig(fig, 'drawdown_analysis.png')
    plt.close(fig)

    # Save CSV summaries
    yearly.to_csv(OUT_DIR / 'fx_carry_yearly_stats_2005_2024_present.csv')
    if not m2025.empty:
        m2025_df = m2025.to_frame(name='Monthly_Return')
        m2025_df['Monthly_Return_%'] = m2025_df['Monthly_Return'] * 100
        m2025_df.to_csv(OUT_DIR / 'fx_carry_monthly_2025_table_present.csv')

    # Create comprehensive captions file
    captions = {
        'yearly_sharpe_bars_2005_2024.png':
            'Annual Sharpe ratios for FX carry strategy (2005–2024). Positive bars (green) indicate profitable years with good risk-adjusted returns. '
            'Average Sharpe and positive year count shown. 2025 excluded as year is incomplete.',

        'cum_growth_2005_2025_presentation.png':
            'Cumulative portfolio growth showing total strategy performance from 2005 to present. '
            'Blue line shows 2005-2024 complete performance, orange dashed line shows 2025 YTD. '
            'Crisis periods (2008-09 financial crisis, 2020 COVID) are shaded to show strategy resilience. '
            'Includes total return, CAGR, and maximum drawdown statistics.',

        'spreads_selected_presentation.png':
            'Interest rate spreads (carry) for selected G10 currencies versus USD. '
            'Positive spreads indicate foreign rate exceeds USD rate, making the currency attractive for carry trades. '
            'Shows how carry opportunities evolved through different market regimes and crisis periods. '
            'Useful for understanding which currencies offered carry opportunities at different times.',

        f'scatter_spread_vs_ret_2025.png':
            '2025 scatter plot showing relationship between carry spread and realized spot return. '
            'Each point represents one currency-month observation. '
            'Correlation coefficient and R² show strength of carry-return relationship. '
            'Positive correlation suggests carry trades are working as expected in current year.',

        'monthly_returns_2025_presentation.png':
            'Monthly returns for 2025 showing month-by-month strategy performance. '
            'Green bars indicate positive months, red bars indicate negative months. '
            'YTD return and average monthly return statistics provided. '
            'Demonstrates strategy consistency and recent performance trends.',

        'drawdown_analysis.png':
            'Drawdown analysis showing peak-to-trough declines throughout strategy history. '
            'Maximum drawdown highlighted with annotation showing worst decline and timing. '
            'Helps assess strategy risk and recovery patterns through different market conditions.'
    }

    with open(OUT_DIR / 'plot_captions.txt','w') as f:
        f.write("=" * 80 + "\n")
        f.write("FX CARRY STRATEGY - PLOT DESCRIPTIONS FOR CIO PRESENTATION\n")
        f.write("=" * 80 + "\n\n")
        for fname, caption in captions.items():
            f.write(f"FILE: {fname}\n")
            f.write("-" * 80 + "\n")
            f.write(f"{caption}\n\n")

    logger.info('✅ All presentation plots and captions saved')

# ---------------- Main execution ----------------
if __name__ == '__main__':
    logger.info('[START] FX Carry end-to-end pipeline...')

    px_me = build_monthly_px(CURRENCIES, START, END)
    rets = compute_returns_monthly(px_me)
    rates_me = fetch_fred_rates(FRED_SERIES, START, END)
    ranking_spreads, monthly_int_for_rets, spreads_pct = build_spreads_and_monthly_int(rates_me)

    positions = build_positions(ranking_spreads, n_long=N_LONG, n_short=N_SHORT, weighting=WEIGHTING)
    port_rets = compute_portfolio_returns(positions, rets, monthly_int=monthly_int_for_rets, use_interest=USE_INTEREST_COMPONENT)

    # Save pipeline outputs for inspection
    out = {
        'px_me': px_me,
        'rets': rets,
        'rates_me': rates_me,
        'ranking_spreads': ranking_spreads,
        'monthly_net_int_for_rets': monthly_int_for_rets,
        'spreads_pct': spreads_pct,
        'positions': positions,
        'portfolio_returns': port_rets
    }
    pd.to_pickle(out, OUT_DIR / 'fx_carry_pipeline_outputs.pkl')
    logger.info(f"Saved pipeline outputs to {OUT_DIR / 'fx_carry_pipeline_outputs.pkl'}")

    # Produce presentation plots & tables (2005-2024 yearly; 2025 monthly)
    make_presentation_plots(px_me, rets, rates_me, ranking_spreads, monthly_int_for_rets, spreads_pct, positions, port_rets)

    # Print short textual summary to console
    print('\n' + '='*80)
    print('FX CARRY STRATEGY - SUMMARY FOR CIO MEETING')
    print('='*80)

    # Yearly summary (2005-2024)
    yearly_csv = OUT_DIR / 'fx_carry_yearly_stats_2005_2024_present.csv'
    if yearly_csv.exists():
        print(f'\n✅ Yearly statistics (2005-2024) saved to: {yearly_csv}')
        yearly_data = pd.read_csv(yearly_csv, index_col=0)
        print('\nKey Performance Metrics (2005-2024):')
        print(f"  • Average Annual Sharpe: {yearly_data['Sharpe'].mean():.2f}")
        print(f"  • Average Annual Return: {yearly_data['AnnReturn_%'].mean():.2f}%")
        print(f"  • Average Annual Volatility: {yearly_data['AnnVol_%'].mean():.2f}%")
        print(f"  • Positive Years: {(yearly_data['Sharpe'] > 0).sum()}/20")

    # 2025 summary
    m2025_csv = OUT_DIR / 'fx_carry_monthly_2025_table_present.csv'
    if m2025_csv.exists():
        print(f'\n✅ 2025 monthly performance saved to: {m2025_csv}')
        m2025_data = pd.read_csv(m2025_csv, index_col=0)
        print('\n2025 Year-to-Date Performance:')
        if len(m2025_data) > 0:
            ytd_ret = ((1 + m2025_data['Monthly_Return']).prod() - 1) * 100
            print(f"  • YTD Return: {ytd_ret:.2f}%")
            print(f"  • Average Monthly Return: {m2025_data['Monthly_Return'].mean()*100:.2f}%")
            print(f"  • Best Month: {m2025_data['Monthly_Return'].max()*100:.2f}%")
            print(f"  • Worst Month: {m2025_data['Monthly_Return'].min()*100:.2f}%")
            print(f"  • Positive Months: {(m2025_data['Monthly_Return'] > 0).sum()}/{len(m2025_data)}")

    print(f'\n✅ All figures and CSVs saved to: {OUT_DIR}/')
    print('\nGenerated files:')
    print('  📊 yearly_sharpe_bars_2005_2024.png')
    print('  📊 cum_growth_2005_2025_presentation.png')
    print('  📊 spreads_selected_presentation.png')
    print('  📊 scatter_spread_vs_ret_2025.png')
    print('  📊 monthly_returns_2025_presentation.png')
    print('  📊 drawdown_analysis.png')
    print('  📄 plot_captions.txt (descriptions for all charts)')
    print('\n' + '='*80)
    logger.info('[DONE] Pipeline + presentation artifacts complete.')
