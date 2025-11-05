# FX Carry Strategy - Realistic Trading Costs Implementation

## Overview

This document explains the realistic prime hedge fund trading costs that have been added to the FX carry strategy. The enhanced implementation (`fx_carry_with_costs.py`) provides a transparent comparison between **gross returns** (theoretical, no costs) and **net returns** (realistic, with all costs).

## Cost Components

### 1. Bid-Ask Spread Costs

**What it is:** The cost to cross the bid-ask spread when entering or exiting FX positions.

**Implementation:**
- Varies by currency pair liquidity
- Applied proportionally to position turnover
- One-way transaction cost

**Cost Assumptions (in basis points):**

| Currency Pair | Bid-Ask Spread (bps) | Rationale |
|--------------|---------------------|-----------|
| EUR/USD | 2.0 | Most liquid FX pair |
| GBP/USD | 2.5 | Highly liquid major |
| JPY/USD | 2.5 | Highly liquid major |
| AUD/USD | 4.0 | Moderate liquidity |
| NZD/USD | 5.0 | Moderate liquidity |
| CAD/USD | 3.5 | Moderate liquidity |
| CHF/USD | 6.0 | Less liquid |
| SEK/USD | 8.0 | Less liquid |
| NOK/USD | 8.0 | Less liquid |

**Formula:**
```
Transaction Cost = Σ (|Position Change| × Bid-Ask Spread)
```

### 2. Prime Brokerage Financing Spread

**What it is:** The spread that prime brokers charge **over** the policy interest rates for funding FX positions.

**Implementation:**
- Applied to all positions (both long and short)
- Reduces the net carry received
- Typical for institutional prime brokerage accounts

**Cost Assumption:**
- **20 basis points per annum** over policy rates

**Impact:**
- For a long AUD position: You pay `USD rate + 20 bps` and receive `AUD rate`
- For a short JPY position: You receive `USD rate - 20 bps` and pay `JPY rate`
- Net effect: Reduces gross carry spread by 20 bps

**Example:**
```
Gross Carry Spread (AUD/USD): 3.00% - 5.25% = -2.25%
Financing Cost: -0.20%
Net Carry Spread: -2.45%
```

### 3. Administrative/Custody Fees

**What it is:** Annual fees charged by prime brokers for custody, reporting, and operational services.

**Cost Assumption:**
- **5 basis points per annum** on gross notional exposure

**Implementation:**
- Applied monthly: 5 bps / 12 = 0.417 bps per month
- Proportional to gross position size
- Typical for hedge fund prime brokerage accounts

### 4. Total Cost Calculation

**Monthly costs per position:**
```python
# On entry/exit (turnover):
Transaction_Cost = |Position_Change| × Bid_Ask_Spread

# Ongoing (monthly):
Financing_Cost = Position × (Financing_Spread / 12)
Admin_Fee = |Position| × (Admin_Fee_Rate / 12)

# Total monthly cost:
Total_Cost = Transaction_Cost + Financing_Cost + Admin_Fee
```

**Net return:**
```python
Net_Return = Gross_Return - Total_Cost
```

## Cost Impact Analysis

### Expected Cost Drag

Based on typical FX carry strategy parameters (top 3 long, bottom 3 short, monthly rebalancing):

| Cost Component | Monthly (bps) | Annual (%) |
|---------------|---------------|------------|
| Transaction Costs | 15-25 | 0.18-0.30 |
| Financing Spread | 10-15 | 0.12-0.18 |
| Admin Fees | 3-5 | 0.04-0.06 |
| **Total** | **28-45** | **0.34-0.54** |

### Impact on Performance Metrics

Typical impact (based on historical backtests):

| Metric | Gross | Net | Impact |
|--------|-------|-----|--------|
| Annual Return | 5-8% | 4.5-7.5% | -0.4-0.5% |
| Sharpe Ratio | 0.6-0.8 | 0.5-0.7 | -0.1 to -0.15 |
| Cumulative Return (20yr) | 150-250% | 130-220% | -20-30% |

## Why These Costs Matter

### 1. **Realism**
- Gross returns overestimate actual achievable performance
- Investors experience net returns, not gross returns
- Critical for realistic expectations and due diligence

### 2. **Strategy Viability**
- High-frequency strategies may become unprofitable after costs
- Cost-aware optimization can improve net performance
- Important for assessing minimum viable scale

### 3. **Execution Quality**
- Lower costs = competitive advantage
- Broker negotiation informed by cost analysis
- Optimal rebalancing frequency considers costs

### 4. **Investor Transparency**
- Regulatory requirements (GIPS, SEC)
- Hedge fund investor due diligence
- Alignment with institutional best practices

## Comparison: Gross vs Net

### What the Code Produces

The enhanced implementation generates:

1. **Dual Performance Metrics:**
   - Gross Sharpe Ratio (theoretical maximum)
   - Net Sharpe Ratio (realistic expectation)

2. **Cost Breakdown Visualizations:**
   - Monthly cost time series
   - Cumulative cost drag over time
   - Cost as percentage of gross returns

3. **Comparative Charts:**
   - Gross vs Net cumulative growth
   - Gross vs Net annual Sharpe ratios
   - Monthly return comparisons

4. **Detailed Cost Analytics:**
   - Transaction cost by currency pair
   - Financing cost breakdown
   - Total cost statistics

## Configuration

All cost parameters are easily adjustable at the top of the script:

```python
# Bid-ask spreads (in bps, one-way)
BID_ASK_SPREADS = {
    'EUR': 2.0,
    'GBP': 2.5,
    # ... customize per your execution quality
}

# Prime brokerage financing spread (bps, annual)
FINANCING_SPREAD_BPS = 20.0  # Adjust based on your prime broker terms

# Administrative fees (bps, annual)
ADMIN_FEE_BPS = 5.0  # Adjust based on your account structure
```

## Usage

```bash
python fx_carry_with_costs.py
```

**Outputs:**
- `fx_carry_outputs/yearly_sharpe_gross_vs_net_2005_2024.png` - Annual Sharpe comparison
- `fx_carry_outputs/cum_growth_gross_vs_net_2005_2025.png` - Cumulative growth comparison
- `fx_carry_outputs/cost_breakdown_analysis.png` - Detailed cost analysis
- `fx_carry_outputs/monthly_returns_2025_gross_vs_net.png` - Current year comparison
- `fx_carry_outputs/fx_carry_yearly_stats_with_costs_2005_2024.csv` - Annual statistics
- `fx_carry_outputs/detailed_cost_analysis.csv` - Monthly cost breakdown

## Benchmarking Against Industry

### Conservative vs Aggressive Cost Assumptions

| Assumption Level | Bid-Ask (avg) | Financing Spread | Admin Fees |
|-----------------|---------------|------------------|------------|
| **Aggressive (Best)** | 1-3 bps | 10 bps | 2 bps |
| **Realistic (Prime HF)** | 2-8 bps | 20 bps | 5 bps |
| **Conservative (Retail)** | 5-15 bps | 50+ bps | 10+ bps |

**Current implementation uses: Realistic (Prime Hedge Fund) assumptions**

These assumptions are appropriate for:
- Institutional hedge funds with prime brokerage accounts
- Minimum account sizes of $10M+
- Professional FX execution desks
- Monthly rebalancing frequency

## Key Insights

### 1. **Costs are Material**
Trading costs typically reduce FX carry Sharpe ratios by 0.1-0.2 points, which is 15-30% of gross Sharpe.

### 2. **Liquidity Matters**
Trading less liquid pairs (CHF, SEK, NOK) incurs 3-4x higher transaction costs than major pairs.

### 3. **Turnover Control**
Reducing rebalancing frequency can lower costs but may sacrifice signal capture.

### 4. **Scale Benefits**
Larger accounts can negotiate better financing spreads and lower administrative fees.

### 5. **Execution Quality**
Bid-ask spread assumptions are critical—actual execution quality varies by broker and market conditions.

## References and Sources

1. **BIS Triennial Survey (2022)**: FX market turnover and liquidity data
2. **Prime Brokerage Industry Reports**: Typical financing spreads for hedge funds
3. **Academic Literature**:
   - Menkhoff et al. (2012) "Carry Trades and Global FX Volatility"
   - Brunnermeier et al. (2009) "Market Liquidity and Funding Liquidity"
4. **Practitioner Sources**: Prime broker fee schedules, execution quality reports

## Next Steps

To further enhance the cost model, consider adding:

1. **Dynamic Spreads**: Bid-ask spreads that widen during volatility/crisis periods
2. **Slippage**: Market impact costs for larger position sizes
3. **Overnight Gaps**: Cost of rolling positions across trading days
4. **Operational Costs**: Staff, technology, data feeds
5. **Opportunity Costs**: Cash drag from margin requirements

---

## Questions or Customization

To adjust costs for your specific situation:

1. **Better Execution?** Lower `BID_ASK_SPREADS` based on your broker quotes
2. **Different Broker?** Adjust `FINANCING_SPREAD_BPS` based on your prime broker terms
3. **Larger Scale?** Reduce `ADMIN_FEE_BPS` if you negotiate lower fees
4. **Higher Frequency?** Consider adding slippage model for intraday rebalancing

**The key principle: Always model realistic costs to avoid performance disappointment in live trading.**
