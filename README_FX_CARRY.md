# FX Carry Strategy - CIO Presentation Package

## Overview
This package contains a professional, production-ready FX carry strategy analysis script designed for executive presentations. The script analyzes G10 currency carry trades from 2005-2025, with yearly analysis for 2005-2024 and detailed monthly analysis for 2025 (partial year).

## Script: `fx_carry_full_pipeline.py`

### Key Improvements for CIO Presentation

#### 1. **Professional Graph Styling**
- **High-resolution output**: 300 DPI for crisp presentation slides
- **Professional color scheme**: Consistent green/red for positive/negative returns
- **Clear typography**: Large, bold fonts (14-16pt titles, 12-13pt labels)
- **Clean backgrounds**: Light gray backgrounds with white figure backgrounds
- **Better contrast**: Black edges on bars, proper alpha values for overlays

#### 2. **Detailed Axes and Labels**
- **X-axis date formatting**:
  - Year locators with proper intervals (every 2 years for long-term charts)
  - Month-year format for 2025 monthly charts
  - Rotated labels for readability
- **Y-axis formatting**:
  - Clear units (%, decimal, ratio)
  - Appropriate tick intervals
  - Grid lines for easy reading
- **Descriptive titles**: Full context in each chart title

#### 3. **Enhanced Visualizations**

##### Plot 1: Annual Sharpe Ratio Bars (2005-2024)
- Color-coded bars (green=positive, red=negative)
- Value labels on each bar
- Average Sharpe and positive years count in info box
- Reference line at Sharpe=1.0
- **Excludes 2025** (incomplete year)

##### Plot 2: Cumulative Portfolio Growth
- Separate styling for 2005-2024 (solid blue) vs 2025 (dashed orange)
- Crisis period shading (2008-09 Financial Crisis, 2020 COVID-19)
- 2025 highlighted as "in progress"
- Performance stats box: Total Return, CAGR, Max Drawdown
- Proper date axis with year markers

##### Plot 3: Interest Rate Spreads
- Selected currencies (AUD, NZD, CHF, JPY) with distinct colors and line styles
- Crisis period shading for context
- Zero line for reference
- Interpretation note explaining positive spreads
- Shows evolution of carry opportunities over time

##### Plot 4: Scatter Plot - Spread vs Return (2025)
- Color-coded by currency
- Regression line with slope annotation
- Correlation and R² statistics
- Shows relationship between carry and realized returns
- Helps validate strategy assumptions

##### Plot 5: Monthly Returns for 2025
- Bar chart with color-coded returns
- Value labels on each bar
- YTD return and average monthly return statistics
- Clear month-year labels
- Demonstrates recent performance

##### Plot 6: Drawdown Analysis (NEW)
- Shows peak-to-trough declines over entire history
- Maximum drawdown highlighted with annotation
- Helps assess risk and recovery patterns
- Critical for risk management discussions

#### 4. **Data Handling**
- **2005-2024**: Yearly aggregation for performance metrics
- **2025**: Monthly granularity (incomplete year)
- Proper handling of incomplete current year
- Crisis period identification and shading

#### 5. **Output Files**

##### CSV Files:
1. `fx_carry_yearly_stats_2005_2024.csv` - Annual performance metrics
2. `fx_carry_monthly_2025_table_present.csv` - 2025 monthly returns
3. `fx_carry_pipeline_outputs.pkl` - Complete data pipeline (for debugging)

##### PNG Files (300 DPI):
1. `yearly_sharpe_bars_2005_2024.png`
2. `cum_growth_2005_2025_presentation.png`
3. `spreads_selected_presentation.png`
4. `scatter_spread_vs_ret_2025.png`
5. `monthly_returns_2025_presentation.png`
6. `drawdown_analysis.png`

##### Documentation:
- `plot_captions.txt` - Detailed description of each chart for presentation notes

## How to Run

### Requirements
```bash
pip install pandas numpy matplotlib yfinance pandas_datareader
```

### Execution
```bash
python fx_carry_full_pipeline.py
```

### Expected Runtime
- 2-5 minutes (depends on internet speed for data download)
- Downloads FX spot data from Yahoo Finance
- Downloads interest rate data from FRED

### Output Location
All outputs saved to: `fx_carry_outputs/` directory

## Strategy Parameters (Configurable)

```python
N_LONG = 3          # Number of currencies to go long
N_SHORT = 3         # Number of currencies to go short
WEIGHTING = 'equal' # 'equal' or 'rank'
USE_INTEREST_COMPONENT = True  # Include carry component in returns
```

## Key Metrics Computed

### Yearly Metrics (2005-2024)
- Annualized Return (%)
- Annualized Volatility (%)
- Sharpe Ratio
- Number of positive years

### Monthly Metrics (2025)
- Monthly returns
- YTD return
- Average monthly return
- Best/worst months
- Win rate

### Risk Metrics
- Maximum Drawdown
- Drawdown duration
- Recovery periods

## For Your CIO Meeting

### Questions These Charts Answer

1. **How does FX carry work?**
   - Plot 3 (Spreads): Shows interest rate differentials that create carry opportunities
   - Plot 4 (Scatter): Demonstrates relationship between carry signal and returns

2. **What are the risks?**
   - Plot 6 (Drawdown): Shows maximum peak-to-trough decline
   - Plot 2 (Cumulative Growth): Crisis period shading shows strategy behavior in stress

3. **What are the limitations?**
   - Plot 4 (Scatter): R² shows explanatory power isn't perfect
   - Plot 5 (Monthly 2025): Shows recent volatility and consistency

4. **How has it performed?**
   - Plot 1 (Yearly Sharpe): Risk-adjusted returns over 20 years
   - Plot 2 (Cumulative): Total wealth creation over time
   - Summary statistics in console output

5. **What are the assumptions?**
   - Transaction costs: Not explicitly modeled (can add)
   - Rebalancing: Monthly (implicit in monthly returns)
   - Leverage: Gross exposure = 100% (50% long, 50% short)
   - Interest: Accrued monthly based on spread/12

## Macro/Micro Analysis Points

### Macro Factors
- **Central bank policy divergence**: Drives carry spreads (Plot 3)
- **Crisis periods**: 2008-09, 2020 show strategy stress (Plot 2, 6)
- **Rate cycle positioning**: Early in tightening cycles tends to be favorable

### Micro Factors
- **Position sizing**: Equal-weighted vs rank-weighted
- **Rebalancing frequency**: Monthly reduces transaction costs vs daily
- **Universe selection**: G10 currencies (liquid, developed markets)

## Technical Notes

- **FX Convention**: All quotes in USD per 1 unit foreign currency
- **Rate Data**: Short-term policy rates from FRED
- **Return Calculation**: Spot return + carry component (spread/12)
- **Position Construction**: Rank-based long/short, rebalanced monthly
- **Data Quality**: Forward-filled for weekends/holidays

## Next Steps

1. Review the 6 charts in `fx_carry_outputs/`
2. Read `plot_captions.txt` for talking points
3. Check CSV files for exact numbers
4. Prepare answers to CIO questions using the charts

## Contact
For questions about the methodology, assumptions, or to request modifications, please reach out.

---
**Generated for Navnoor - CIO Meeting Preparation**
*Last Updated: 2025-11-05*
