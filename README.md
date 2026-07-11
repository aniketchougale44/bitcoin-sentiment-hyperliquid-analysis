# Bitcoin Market Sentiment vs. Hyperliquid Trader Performance

Data Science Assignment — Primetrade.ai

## Objective

Explore the relationship between Bitcoin market sentiment (Fear & Greed Index) and trader performance on Hyperliquid, uncover hidden patterns, and deliver insights that can drive smarter trading strategies.

## Datasets

1. **Bitcoin Market Sentiment Dataset** — daily Fear & Greed Index value (0–100) and classification (Extreme Fear → Extreme Greed).
2. **Historical Trader Data (Hyperliquid)** — 211,224 trades across 32 accounts and 246 coins (May 2023 – May 2025). Columns include account, coin, execution price, size, side, closed PnL, fee, timestamp, etc.

> Data files are not committed to this repo (large / provided by the assignment). Place them in a `data/` folder before running:
> - `data/historical_data (1).csv` — from the assignment link
> - `data/fear_greed_index.csv` — download with:
>   ```
>   curl -o data/fear_greed_index.csv https://raw.githubusercontent.com/V41BH4VR4JPUT/Trader-Performance-and-Sentiment-Analysis/main/fear_greed_index.csv
>   ```

## Method

- Merged trades to daily sentiment by calendar date (IST) — 100% match rate.
- Computed metrics at both the individual-trade level and account-day level (to avoid large accounts skewing aggregate averages).
- Ran a Kruskal-Wallis test to check whether PnL distributions differ significantly across the five sentiment regimes.
- Built a 6-panel dashboard (avg PnL/trade, win rate, volume, trade size, buy ratio, PnL distribution) and a daily PnL-vs-sentiment time series.

## Key Findings

| Sentiment | Trades | Total PnL ($) | Avg PnL/Trade ($) | Win Rate (%) | Avg Trade Size ($) | Buy % |
|---|---|---|---|---|---|---|
| Extreme Fear | 21,400 | 739,110 | 34.54 | 76.22 | 5,350 | 51.10 |
| Fear | 61,837 | 3,357,155 | 54.29 | 87.29 | 7,816 | 48.95 |
| Neutral | 37,686 | 1,292,921 | 34.31 | 82.39 | 4,783 | 50.33 |
| Greed | 50,303 | 2,150,129 | 42.74 | 76.89 | 5,737 | 48.86 |
| Extreme Greed | 39,992 | 2,715,171 | 67.89 | 89.17 | 3,112 | 44.86 |

- **Sentiment significantly affects PnL** (Kruskal-Wallis H = 1227, p < 0.0001).
- **Extreme Greed is the most profitable regime per trade** ($67.89 avg, 89.2% win rate) — more than double Neutral and Extreme Fear.
- **Fear drives the most volume and total PnL** — traders are most active, and collectively most profitable in aggregate, when the market is fearful.
- **Win rate is non-linear with sentiment** — lowest in Extreme Fear (76.2%) and Greed (76.9%), highest in Extreme Greed (89.2%) and Fear (87.3%).
- **Risk appetite (avg trade size) is highest in Fear** ($7,816) and lowest in Extreme Greed ($3,112) — traders size up in fear, trade smaller during euphoria.
- **Buy-side skew drops below 50% only in Extreme Greed** (44.86%) — traders reduce net long exposure exactly when the crowd is most euphoric.
- Correlation between daily FG value and daily total PnL is weak (-0.08) — sentiment matters as a **categorical regime**, not a linear predictor.

Full write-up with recommendations: `Sentiment_Trader_Performance_Report.docx`.

## How to Run

```bash
pip install -r requirements.txt
python analysis.py
```

Outputs (CSVs + charts) are written to `outputs/`.

## Files

- `analysis.py` — full analysis pipeline
- `requirements.txt` — dependencies
- `Sentiment_Trader_Performance_Report.docx` — written report with findings & recommendations
- `outputs/` — generated on run: `summary_by_sentiment.csv`, `top_coins_by_sentiment.csv`, `merged_trades_sentiment.csv`, `account_daily_aggregates.csv`, `sentiment_dashboard.png`, `pnl_vs_sentiment_timeseries.png`
