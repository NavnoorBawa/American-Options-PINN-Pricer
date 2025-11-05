"""
FX Carry Strategy with Realistic Prime Hedge Fund Trading Costs

This script implements a comprehensive FX carry trading strategy with realistic
institutional trading costs including:
- Bid-ask spread costs (varies by currency pair liquidity)
- Prime brokerage financing spreads (above policy rates)
- Turnover/rebalancing transaction costs
- Gross vs net performance comparison

Requirements: pandas, numpy, matplotlib, yfinance, pandas_datareader

Author: Enhanced version with realistic trading costs for Navnoor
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
END = datetime.today().strftime('%Y-%m-%d')
CURRENCIES = ["EUR","GBP","JPY","CHF","AUD","NZD","CAD","SEK","NOK"]

# yfinance tickers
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

# FRED series mapping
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

# Strategy parameters
N_LONG = 3
N_SHORT = 3
USE_INTEREST_COMPONENT = True
WEIGHTING = 'equal'  # 'equal' or 'rank'

# ============================================================================
# TRADING COST PARAMETERS (Prime Hedge Fund - Realistic)
# ============================================================================

# Bid-ask spreads (in basis points, one-way)
# These represent the cost to cross the spread when trading
BID_ASK_SPREADS = {
    # Major liquid pairs
    'EUR': 2.0,   # EURUSD very liquid
    'GBP': 2.5,   # GBPUSD liquid
    'JPY': 2.5,   # USDJPY liquid

    # Medium liquid pairs
    'AUD': 4.0,   # AUDUSD moderate
    'NZD': 5.0,   # NZDUSD moderate
    'CAD': 3.5,   # USDCAD moderate

    # Less liquid pairs
    'CHF': 6.0,   # USDCHF less liquid
    'SEK': 8.0,   # USDSEK less liquid
    'NOK': 8.0,   # USDNOK less liquid
}

# Prime brokerage financing spread (in basis points, annual)
# This is the spread OVER the policy rate that the prime broker charges
# For long positions: you pay USD rate + spread and receive foreign rate
# For short positions: you receive USD rate - spread and pay foreign rate
FINANCING_SPREAD_BPS = 20.0  # 20 bps typical for prime hedge funds

# Administrative/custody fees (annual, in bps of gross exposure)
ADMIN_FEE_BPS = 5.0  # 5 bps per year on gross notional

# ============================================================================

OUT_DIR = Path('fx_carry_outputs')
OUT_DIR.mkdir(exist_ok=True)

# Logging
logging.basicConfig(level=LOG_LEVEL, format='[%(levelname)s] %(message)s')
logger = logging.getLogger('fx_carry_with_costs')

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
    for ticker, ccy in ticker_map.items():
        try:
            if isinstance(df.columns, pd.MultiIndex) and ticker in df.columns.levels[0]:
                s = df[ticker]['Close']
            else:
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


def build_spreads_and_monthly_int(rates_me: pd.DataFrame, financing_spread_bps: float = 0.0):
    """
    Return ranking_spreads, monthly_int_for_rets, and spreads_pct.

    financing_spread_bps: The spread (in bps) charged by prime broker over policy rates.
                          This reduces the effective carry received.
    """
    assert 'USD' in rates_me.columns, 'USD missing in rates'
    rates_dec = rates_me / 100.0

    # Gross carry spreads (before financing costs)
    spreads_gross = rates_dec.sub(rates_dec['USD'], axis=0)

    # Net carry spreads after financing costs
    # For long positions: we pay financing_spread on our funding
    # For short positions: we also lose financing_spread
    # Simplified: reduce all spreads by the financing spread
    financing_spread_dec = financing_spread_bps / 10000.0  # convert bps to decimal
    spreads_net = spreads_gross - financing_spread_dec

    spreads_pct = spreads_net * 100.0
    monthly_int = spreads_net / 12.0  # decimal monthly

    # Shift for alignment: spreads observed at t-1 used for positions at t
    ranking_spreads = spreads_net.shift(1)
    monthly_int_for_rets = monthly_int.shift(1)

    logger.info(f'[build_carry_spreads] Applied financing spread of {financing_spread_bps} bps')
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
            if len(top)>0:
                r = row.loc[top].rank(ascending=False)
                w = r / r.sum()
                for c in top: pos.at[t,c] = w.loc[c]
            if len(bot)>0:
                r = row.loc[bot].rank(ascending=True)
                w = -r / r.sum()
                for c in bot: pos.at[t,c] = w.loc[c]
        # normalize so gross exposure = 1 (long_sum = short_sum = 0.5)
        rowpos = pos.loc[t]
        long_sum = rowpos[rowpos>0].sum()
        short_sum = -rowpos[rowpos<0].sum()
        if long_sum > 0 and short_sum > 0:
            pos.loc[t,rowpos>0] *= (0.5/long_sum)
            pos.loc[t,rowpos<0] *= (0.5/short_sum)
    return pos


def calculate_turnover(positions: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate absolute change in positions (turnover).
    This represents the notional amount traded each period.
    """
    turnover = positions.diff().abs()
    turnover.iloc[0] = positions.iloc[0].abs()  # first period = initial position entry
    return turnover


def calculate_transaction_costs(turnover: pd.DataFrame, bid_ask_spreads: Dict[str, float]) -> pd.Series:
    """
    Calculate transaction costs based on turnover and bid-ask spreads.

    turnover: absolute change in positions (notional)
    bid_ask_spreads: dict mapping currency to one-way spread in bps

    Returns: series of total transaction costs per period (as decimal)
    """
    costs = pd.DataFrame(0.0, index=turnover.index, columns=turnover.columns)

    for ccy in turnover.columns:
        if ccy in bid_ask_spreads:
            spread_dec = bid_ask_spreads[ccy] / 10000.0  # convert bps to decimal
            # Cost = turnover * spread (one-way crossing cost)
            costs[ccy] = turnover[ccy] * spread_dec

    total_costs = costs.sum(axis=1)
    return total_costs


def calculate_admin_fees(positions: pd.DataFrame, admin_fee_bps: float) -> pd.Series:
    """
    Calculate administrative/custody fees based on gross notional exposure.

    positions: portfolio positions
    admin_fee_bps: annual fee in bps of gross notional

    Returns: series of monthly admin fees (as decimal)
    """
    gross_exposure = positions.abs().sum(axis=1)
    annual_fee_rate = admin_fee_bps / 10000.0  # convert bps to decimal
    monthly_fee_rate = annual_fee_rate / 12.0
    monthly_fees = gross_exposure * monthly_fee_rate
    return monthly_fees


def compute_portfolio_returns(positions: pd.DataFrame, rets: pd.DataFrame,
                              monthly_int: pd.DataFrame=None, use_interest: bool=True,
                              bid_ask_spreads: Dict[str, float]=None,
                              admin_fee_bps: float=0.0) -> Dict[str, pd.Series]:
    """
    Compute portfolio returns with and without trading costs.

    Returns dict with:
    - 'gross': gross returns (before all costs)
    - 'net': net returns (after all costs)
    - 'transaction_costs': transaction costs each period
    - 'admin_fees': admin fees each period
    - 'total_costs': total costs each period
    """
    idx = rets.index.intersection(positions.index)
    cols = rets.columns.intersection(positions.columns)

    # Calculate gross returns from spot price changes
    gross_spot_rets = (positions.loc[idx,cols] * rets.loc[idx,cols]).sum(axis=1)

    # Add interest component if applicable
    gross_rets = gross_spot_rets.copy()
    if use_interest and monthly_int is not None:
        mi = monthly_int.reindex(idx).fillna(0.0)
        interest_component = (positions.loc[idx,cols] * mi[cols]).sum(axis=1)
        gross_rets = gross_rets + interest_component

    gross_rets.name = 'gross_returns'

    # Calculate costs
    turnover = calculate_turnover(positions.loc[idx, cols])

    transaction_costs = pd.Series(0.0, index=idx)
    if bid_ask_spreads is not None:
        transaction_costs = calculate_transaction_costs(turnover, bid_ask_spreads)

    admin_fees = calculate_admin_fees(positions.loc[idx, cols], admin_fee_bps)

    total_costs = transaction_costs + admin_fees

    # Net returns after costs
    net_rets = gross_rets - total_costs
    net_rets.name = 'net_returns'

    logger.info(f'[compute_portfolio_returns] Average monthly transaction costs: {transaction_costs.mean()*10000:.2f} bps')
    logger.info(f'[compute_portfolio_returns] Average monthly admin fees: {admin_fees.mean()*10000:.2f} bps')
    logger.info(f'[compute_portfolio_returns] Average monthly total costs: {total_costs.mean()*10000:.2f} bps')

    return {
        'gross': gross_rets,
        'net': net_rets,
        'transaction_costs': transaction_costs,
        'admin_fees': admin_fees,
        'total_costs': total_costs
    }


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


def make_presentation_plots(px_me, rets, rates_me, ranking_spreads, monthly_int_for_rets,
                           spreads_pct, positions, returns_dict):
    """
    Create presentation plots comparing gross vs net returns.

    returns_dict contains: 'gross', 'net', 'transaction_costs', 'admin_fees', 'total_costs'
    """
    gross_rets = returns_dict['gross'].sort_index()
    net_rets = returns_dict['net'].sort_index()
    total_costs = returns_dict['total_costs'].sort_index()

    # --- Yearly stats 2005-2024 (both gross and net) ---
    years = list(range(2005, 2025))
    yearly = pd.DataFrame(index=years, columns=[
        'Months',
        'Gross_Return_%', 'Gross_Vol_%', 'Gross_Sharpe',
        'Net_Return_%', 'Net_Vol_%', 'Net_Sharpe',
        'Avg_Cost_bps'
    ])

    for y in years:
        idx_y = gross_rets[gross_rets.index.year==y].index
        if len(idx_y)==0:
            yearly.loc[y,'Months'] = 0
            yearly.loc[y, yearly.columns[1:]] = np.nan
            continue

        gross_y = gross_rets.loc[idx_y]
        net_y = net_rets.loc[idx_y]
        costs_y = total_costs.loc[idx_y]

        g_ret, g_vol, g_sharpe = annualize_stats(gross_y)
        n_ret, n_vol, n_sharpe = annualize_stats(net_y)

        yearly.loc[y,'Months'] = len(gross_y)
        yearly.loc[y,'Gross_Return_%'] = g_ret*100
        yearly.loc[y,'Gross_Vol_%'] = g_vol*100
        yearly.loc[y,'Gross_Sharpe'] = g_sharpe
        yearly.loc[y,'Net_Return_%'] = n_ret*100
        yearly.loc[y,'Net_Vol_%'] = n_vol*100
        yearly.loc[y,'Net_Sharpe'] = n_sharpe
        yearly.loc[y,'Avg_Cost_bps'] = costs_y.mean()*10000

    yearly[['Gross_Return_%','Gross_Vol_%','Net_Return_%','Net_Vol_%','Avg_Cost_bps']] = \
        yearly[['Gross_Return_%','Gross_Vol_%','Net_Return_%','Net_Vol_%','Avg_Cost_bps']].astype(float)
    yearly.to_csv(OUT_DIR / 'fx_carry_yearly_stats_with_costs_2005_2024.csv')

    # Plot 1: Yearly Sharpe comparison (Gross vs Net)
    fig, ax = plt.subplots(figsize=(14,6))
    gross_sharpe = yearly['Gross_Sharpe'].astype(float)
    net_sharpe = yearly['Net_Sharpe'].astype(float)

    x = np.arange(len(years))
    width = 0.35

    bars1 = ax.bar(x - width/2, gross_sharpe.fillna(0.0), width, label='Gross (No Costs)',
                  color='#4CAF50', edgecolor='black', linewidth=1, alpha=0.85)
    bars2 = ax.bar(x + width/2, net_sharpe.fillna(0.0), width, label='Net (With Costs)',
                  color='#FFC107', edgecolor='black', linewidth=1, alpha=0.85)

    ax.set_title('FX Carry Strategy: Annual Sharpe Ratio - Gross vs Net (2005–2024)',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Year', fontsize=13, fontweight='bold')
    ax.set_ylabel('Sharpe Ratio (Annualized)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(years, rotation=45, ha='right')
    ax.axhline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.7)
    ax.axhline(1, color='gray', linestyle='--', linewidth=1, alpha=0.5)

    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
    ax.legend(loc='upper left', framealpha=0.9, fontsize=11)

    # Add summary
    avg_gross = gross_sharpe.mean()
    avg_net = net_sharpe.mean()
    cost_impact = avg_gross - avg_net
    textstr = f'Avg Gross Sharpe: {avg_gross:.2f}\nAvg Net Sharpe: {avg_net:.2f}\nCost Impact: -{cost_impact:.2f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.98, 0.97, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', horizontalalignment='right', bbox=props)

    save_fig(fig, 'yearly_sharpe_gross_vs_net_2005_2024.png')
    plt.close(fig)

    # Plot 2: Cumulative growth comparison (Gross vs Net)
    fig, ax = plt.subplots(figsize=(14,6))
    cum_gross = (1 + gross_rets.fillna(0)).cumprod()
    cum_net = (1 + net_rets.fillna(0)).cumprod()

    ax.plot(cum_gross.index, cum_gross.values, lw=2.5, color='#4CAF50',
           label='Gross Returns (No Costs)', alpha=0.9)
    ax.plot(cum_net.index, cum_net.values, lw=2.5, color='#FF5722',
           label='Net Returns (With Costs)', alpha=0.9, linestyle='--')

    ax.set_title('FX Carry Strategy: Cumulative Growth - Impact of Trading Costs',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Cumulative Return (Base = 1.0)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Date', fontsize=13, fontweight='bold')

    # Shade 2025
    ax.axvspan(pd.Timestamp('2025-01-01'), cum_gross.index[-1], color='gold', alpha=0.1)

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.legend(loc='upper left', framealpha=0.95, fontsize=11)

    # Add performance comparison
    total_gross = (cum_gross.iloc[-1] - 1) * 100
    total_net = (cum_net.iloc[-1] - 1) * 100
    cost_drag = total_gross - total_net

    textstr = f'Total Gross Return: {total_gross:.1f}%\nTotal Net Return: {total_net:.1f}%\nCost Drag: {cost_drag:.1f}%'
    props = dict(boxstyle='round', facecolor='lightcoral', alpha=0.8)
    ax.text(0.02, 0.97, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props, fontweight='bold')

    save_fig(fig, 'cum_growth_gross_vs_net_2005_2025.png')
    plt.close(fig)

    # Plot 3: Cost breakdown over time
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # Upper panel: Monthly costs in bps
    transaction_costs_bps = returns_dict['transaction_costs'] * 10000
    admin_fees_bps = returns_dict['admin_fees'] * 10000

    ax1.plot(transaction_costs_bps.index, transaction_costs_bps.values,
            label='Transaction Costs (Bid-Ask)', color='#E91E63', linewidth=1.5, alpha=0.7)
    ax1.plot(admin_fees_bps.index, admin_fees_bps.values,
            label='Admin Fees', color='#9C27B0', linewidth=1.5, alpha=0.7)
    ax1.plot(total_costs.index, total_costs.values*10000,
            label='Total Costs', color='#000000', linewidth=2, alpha=0.9)

    ax1.set_title('Trading Costs Breakdown Over Time', fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('Monthly Cost (bps)', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right', framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    # Add average cost line
    avg_cost = total_costs.mean() * 10000
    ax1.axhline(avg_cost, color='red', linestyle='--', linewidth=2, alpha=0.6,
               label=f'Average: {avg_cost:.2f} bps/month')

    # Lower panel: Cumulative cost impact
    cum_costs = (total_costs.cumsum()) * 100  # as percentage
    ax2.fill_between(cum_costs.index, 0, cum_costs.values, color='#FF5722', alpha=0.3)
    ax2.plot(cum_costs.index, cum_costs.values, color='#FF5722', linewidth=2)

    ax2.set_title('Cumulative Cost Impact', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Cumulative Costs (%)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    # Format x-axis
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # Add total cumulative cost
    total_cum_cost = cum_costs.iloc[-1]
    textstr = f'Total Cumulative Cost: {total_cum_cost:.2f}%\n({total_cum_cost/len(gross_rets)*12:.2f}% per year avg)'
    props = dict(boxstyle='round', facecolor='lightyellow', alpha=0.9)
    ax2.text(0.02, 0.97, textstr, transform=ax2.transAxes, fontsize=11,
            verticalalignment='top', bbox=props, fontweight='bold')

    plt.tight_layout()
    save_fig(fig, 'cost_breakdown_analysis.png')
    plt.close(fig)

    # Plot 4: Monthly returns 2025 (Gross vs Net)
    m2025_gross = gross_rets[gross_rets.index.year==2025]
    m2025_net = net_rets[net_rets.index.year==2025]

    if not m2025_gross.empty:
        fig, ax = plt.subplots(figsize=(14,6))

        x = np.arange(len(m2025_gross))
        width = 0.35

        bars1 = ax.bar(x - width/2, m2025_gross.values*100, width, label='Gross',
                      color='#4CAF50', edgecolor='black', linewidth=1, alpha=0.85)
        bars2 = ax.bar(x + width/2, m2025_net.values*100, width, label='Net',
                      color='#FF9800', edgecolor='black', linewidth=1, alpha=0.85)

        ax.set_title('FX Carry Strategy: 2025 Monthly Returns - Gross vs Net',
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Monthly Return (%)', fontsize=13, fontweight='bold')
        ax.set_xlabel('Month', fontsize=13, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels([d.strftime('%b') for d in m2025_gross.index], rotation=45, ha='right')

        ax.axhline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.7)
        ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
        ax.legend(loc='upper left', framealpha=0.9, fontsize=11)

        # Add YTD stats
        ytd_gross = ((1 + m2025_gross).prod() - 1) * 100
        ytd_net = ((1 + m2025_net).prod() - 1) * 100
        textstr = f'YTD Gross: {ytd_gross:.2f}%\nYTD Net: {ytd_net:.2f}%\nCost Impact: {ytd_gross-ytd_net:.2f}%'
        props = dict(boxstyle='round', facecolor='lightblue', alpha=0.85)
        ax.text(0.98, 0.97, textstr, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', horizontalalignment='right', bbox=props, fontweight='bold')

        save_fig(fig, 'monthly_returns_2025_gross_vs_net.png')
        plt.close(fig)

    # Save detailed cost statistics
    cost_stats = pd.DataFrame({
        'Transaction_Costs_bps': returns_dict['transaction_costs'] * 10000,
        'Admin_Fees_bps': returns_dict['admin_fees'] * 10000,
        'Total_Costs_bps': returns_dict['total_costs'] * 10000,
        'Gross_Return_%': gross_rets * 100,
        'Net_Return_%': net_rets * 100,
        'Cost_as_pct_of_gross': (returns_dict['total_costs'] / gross_rets.abs() * 100).replace([np.inf, -np.inf], np.nan)
    })
    cost_stats.to_csv(OUT_DIR / 'detailed_cost_analysis.csv')

    # Create comprehensive captions
    captions = {
        'yearly_sharpe_gross_vs_net_2005_2024.png':
            'Comparison of annual Sharpe ratios before and after trading costs (2005-2024). '
            'Green bars show gross Sharpe (theoretical, no costs), yellow bars show net Sharpe (realistic, with costs). '
            f'Average cost impact reduces Sharpe by {(avg_gross-avg_net):.2f} points. '
            'Demonstrates the material impact of bid-ask spreads, financing costs, and admin fees on risk-adjusted returns.',

        'cum_growth_gross_vs_net_2005_2025.png':
            'Cumulative portfolio growth comparing gross returns (green solid line) versus net returns (red dashed line). '
            'The gap between lines represents the cumulative drag from trading costs over 20 years. '
            f'Total cost drag: {cost_drag:.1f}%, equivalent to {cost_drag/20:.1f}% per year on average. '
            'Shows that while FX carry is profitable, realistic execution costs materially reduce returns.',

        'cost_breakdown_analysis.png':
            'Two-panel analysis of trading costs. Upper panel shows monthly cost breakdown: transaction costs from bid-ask spreads '
            f'(pink) and administrative fees (purple). Average monthly cost: {avg_cost:.2f} bps. '
            'Lower panel shows cumulative cost impact over strategy lifetime. '
            f'Total cumulative costs: {total_cum_cost:.2f}%, demonstrating importance of cost control in FX carry strategies.',

        'monthly_returns_2025_gross_vs_net.png':
            '2025 monthly returns comparing gross (green) versus net (orange) performance. '
            'Each pair of bars shows how trading costs reduce returns in every period. '
            'Provides transparency on realistic month-by-month performance investors should expect after all costs.'
    }

    with open(OUT_DIR / 'plot_captions_with_costs.txt','w') as f:
        f.write("=" * 80 + "\n")
        f.write("FX CARRY STRATEGY WITH REALISTIC TRADING COSTS\n")
        f.write("PLOT DESCRIPTIONS FOR CIO PRESENTATION\n")
        f.write("=" * 80 + "\n\n")
        f.write("COST ASSUMPTIONS (Prime Hedge Fund):\n")
        f.write(f"  • Bid-ask spreads: 2-10 bps (varies by currency liquidity)\n")
        f.write(f"  • Financing spread: {FINANCING_SPREAD_BPS} bps over policy rates\n")
        f.write(f"  • Admin/custody fees: {ADMIN_FEE_BPS} bps per annum\n\n")
        f.write("=" * 80 + "\n\n")
        for fname, caption in captions.items():
            f.write(f"FILE: {fname}\n")
            f.write("-" * 80 + "\n")
            f.write(f"{caption}\n\n")

    logger.info('✅ All presentation plots with cost analysis saved')

# ---------------- Main execution ----------------
if __name__ == '__main__':
    logger.info('[START] FX Carry strategy with realistic trading costs...')
    logger.info(f'Cost assumptions: Bid-ask spreads {list(BID_ASK_SPREADS.values())} bps, '
               f'Financing spread {FINANCING_SPREAD_BPS} bps, Admin fees {ADMIN_FEE_BPS} bps')

    px_me = build_monthly_px(CURRENCIES, START, END)
    rets = compute_returns_monthly(px_me)
    rates_me = fetch_fred_rates(FRED_SERIES, START, END)

    # Build spreads with financing costs included
    ranking_spreads, monthly_int_for_rets, spreads_pct = build_spreads_and_monthly_int(
        rates_me, financing_spread_bps=FINANCING_SPREAD_BPS
    )

    positions = build_positions(ranking_spreads, n_long=N_LONG, n_short=N_SHORT, weighting=WEIGHTING)

    # Compute returns with all costs
    returns_dict = compute_portfolio_returns(
        positions, rets,
        monthly_int=monthly_int_for_rets,
        use_interest=USE_INTEREST_COMPONENT,
        bid_ask_spreads=BID_ASK_SPREADS,
        admin_fee_bps=ADMIN_FEE_BPS
    )

    # Save pipeline outputs
    out = {
        'px_me': px_me,
        'rets': rets,
        'rates_me': rates_me,
        'ranking_spreads': ranking_spreads,
        'monthly_net_int_for_rets': monthly_int_for_rets,
        'spreads_pct': spreads_pct,
        'positions': positions,
        'gross_returns': returns_dict['gross'],
        'net_returns': returns_dict['net'],
        'transaction_costs': returns_dict['transaction_costs'],
        'admin_fees': returns_dict['admin_fees'],
        'total_costs': returns_dict['total_costs']
    }
    pd.to_pickle(out, OUT_DIR / 'fx_carry_with_costs_pipeline_outputs.pkl')
    logger.info(f"Saved pipeline outputs to {OUT_DIR / 'fx_carry_with_costs_pipeline_outputs.pkl'}")

    # Produce presentation plots
    make_presentation_plots(px_me, rets, rates_me, ranking_spreads, monthly_int_for_rets,
                           spreads_pct, positions, returns_dict)

    # Print summary
    print('\n' + '='*80)
    print('FX CARRY STRATEGY WITH REALISTIC TRADING COSTS - SUMMARY')
    print('='*80)

    gross_rets = returns_dict['gross']
    net_rets = returns_dict['net']

    # Overall statistics
    g_ret, g_vol, g_sharpe = annualize_stats(gross_rets)
    n_ret, n_vol, n_sharpe = annualize_stats(net_rets)

    print('\n📊 OVERALL PERFORMANCE (Full Period):')
    print(f'  Gross Annual Return: {g_ret*100:.2f}%')
    print(f'  Net Annual Return: {n_ret*100:.2f}%')
    print(f'  Cost Impact: {(g_ret-n_ret)*100:.2f}% per year')
    print(f'\n  Gross Sharpe Ratio: {g_sharpe:.2f}')
    print(f'  Net Sharpe Ratio: {n_sharpe:.2f}')
    print(f'  Sharpe Reduction: {g_sharpe-n_sharpe:.2f}')

    print(f'\n💰 COST BREAKDOWN (Monthly Averages):')
    print(f'  Transaction Costs: {returns_dict["transaction_costs"].mean()*10000:.2f} bps/month')
    print(f'  Admin Fees: {returns_dict["admin_fees"].mean()*10000:.2f} bps/month')
    print(f'  Total Costs: {returns_dict["total_costs"].mean()*10000:.2f} bps/month')
    print(f'  Annualized: {returns_dict["total_costs"].mean()*12*100:.2f}% per year')

    # Cumulative impact
    cum_gross = (1 + gross_rets).prod()
    cum_net = (1 + net_rets).prod()
    print(f'\n📈 CUMULATIVE RETURNS:')
    print(f'  Gross: {(cum_gross-1)*100:.2f}%')
    print(f'  Net: {(cum_net-1)*100:.2f}%')
    print(f'  Total Cost Drag: {((cum_gross-cum_net)/cum_gross)*100:.2f}%')

    # 2025 YTD if available
    m2025_gross = gross_rets[gross_rets.index.year==2025]
    m2025_net = net_rets[net_rets.index.year==2025]
    if len(m2025_gross) > 0:
        ytd_gross = ((1 + m2025_gross).prod() - 1) * 100
        ytd_net = ((1 + m2025_net).prod() - 1) * 100
        print(f'\n📅 2025 YEAR-TO-DATE:')
        print(f'  Gross Return: {ytd_gross:.2f}%')
        print(f'  Net Return: {ytd_net:.2f}%')
        print(f'  Cost Impact: {ytd_gross-ytd_net:.2f}%')

    print(f'\n✅ All outputs saved to: {OUT_DIR}/')
    print('\nKey files:')
    print('  📊 yearly_sharpe_gross_vs_net_2005_2024.png - Sharpe comparison')
    print('  📊 cum_growth_gross_vs_net_2005_2025.png - Cumulative growth comparison')
    print('  📊 cost_breakdown_analysis.png - Detailed cost analysis')
    print('  📊 monthly_returns_2025_gross_vs_net.png - 2025 monthly performance')
    print('  📄 fx_carry_yearly_stats_with_costs_2005_2024.csv - Annual statistics')
    print('  📄 detailed_cost_analysis.csv - Complete cost breakdown')
    print('  📄 plot_captions_with_costs.txt - Chart descriptions')

    print('\n' + '='*80)
    logger.info('[DONE] Pipeline with realistic trading costs complete.')
