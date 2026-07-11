"""
Bitcoin Market Sentiment vs Hyperliquid Trader Performance
Primetrade.ai Data Science Assignment
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

OUT = '/home/claude/proj/outputs'
import os
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
trades = pd.read_csv('data/historical_data (1).csv')
fg = pd.read_csv('data/fear_greed_index (1).csv')
...
OUT = 'outputs'

trades['datetime'] = pd.to_datetime(trades['Timestamp IST'], format='%d-%m-%Y %H:%M')
trades['date'] = trades['datetime'].dt.normalize()

fg['date'] = pd.to_datetime(fg['date'])
fg = fg.rename(columns={'classification': 'sentiment', 'value': 'fg_value'})
fg = fg[['date', 'fg_value', 'sentiment']]

# ---------------------------------------------------------------
# 2. MERGE
# ---------------------------------------------------------------
df = trades.merge(fg, on='date', how='left')
print(f"Trades: {len(trades):,} | Matched to sentiment: {df['sentiment'].notna().sum():,} "
      f"({df['sentiment'].notna().mean()*100:.1f}%)")

df = df.dropna(subset=['sentiment']).copy()

sent_order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
df['sentiment'] = pd.Categorical(df['sentiment'], categories=sent_order, ordered=True)

# Trade-level engineered features
df['is_profitable'] = df['Closed PnL'] > 0
df['is_closed_trade'] = df['Closed PnL'] != 0
df['trade_value_usd'] = df['Size USD']

# ---------------------------------------------------------------
# 3. ACCOUNT-DAY LEVEL AGGREGATION (avoid double counting whales)
# ---------------------------------------------------------------
daily = df.groupby(['Account', 'date', 'sentiment'], observed=True).agg(
    total_pnl=('Closed PnL', 'sum'),
    n_trades=('Closed PnL', 'count'),
    total_volume_usd=('Size USD', 'sum'),
    avg_trade_size=('Size USD', 'mean'),
    total_fee=('Fee', 'sum'),
    buy_ratio=('Side', lambda x: (x == 'BUY').mean()),
).reset_index()

closed = df[df['is_closed_trade']]
win_rate_tbl = closed.groupby('sentiment', observed=True)['is_profitable'].mean()

# ---------------------------------------------------------------
# 4. SUMMARY STATS BY SENTIMENT
# ---------------------------------------------------------------
summary = df.groupby('sentiment', observed=True).agg(
    n_trades=('Closed PnL', 'count'),
    total_pnl=('Closed PnL', 'sum'),
    avg_pnl_per_trade=('Closed PnL', 'mean'),
    median_pnl=('Closed PnL', 'median'),
    total_volume=('Size USD', 'sum'),
    avg_trade_size=('Size USD', 'mean'),
    total_fees=('Fee', 'sum'),
    buy_pct=('Side', lambda x: (x == 'BUY').mean() * 100),
).round(2)
summary['win_rate_%'] = (win_rate_tbl * 100).round(2)
summary.to_csv(f'{OUT}/summary_by_sentiment.csv')
print("\n=== Summary by Sentiment ===")
print(summary)

# ---------------------------------------------------------------
# 5. STATISTICAL TEST: does PnL differ across sentiment regimes?
# ---------------------------------------------------------------
from scipy import stats
groups = [df[df['sentiment'] == s]['Closed PnL'].dropna() for s in sent_order]
groups = [g for g in groups if len(g) > 0]
h_stat, p_val = stats.kruskal(*groups)
print(f"\nKruskal-Wallis test (PnL across sentiment): H={h_stat:.2f}, p={p_val:.4f}")

# ---------------------------------------------------------------
# 6. LEVERAGE / RISK PROXY: avg trade size as % relative to overall avg
# ---------------------------------------------------------------
overall_avg_size = df['Size USD'].mean()
summary['relative_trade_size'] = (summary['avg_trade_size'] / overall_avg_size).round(2)

# ---------------------------------------------------------------
# 7. TOP COINS TRADED PER SENTIMENT
# ---------------------------------------------------------------
top_coins = (df.groupby(['sentiment', 'Coin'], observed=True)['Size USD']
             .sum().reset_index()
             .sort_values(['sentiment', 'Size USD'], ascending=[True, False])
             .groupby('sentiment', observed=True).head(3))
top_coins.to_csv(f'{OUT}/top_coins_by_sentiment.csv', index=False)

# ---------------------------------------------------------------
# 8. VISUALIZATIONS
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(20, 11))

# 8.1 Avg PnL per trade by sentiment
ax = axes[0, 0]
summary['avg_pnl_per_trade'].plot(kind='bar', ax=ax, color=sns.color_palette('RdYlGn', 5))
ax.set_title('Avg Closed PnL per Trade by Sentiment')
ax.set_ylabel('USD'); ax.axhline(0, color='black', lw=0.8)
ax.tick_params(axis='x', rotation=30)

# 8.2 Win rate by sentiment
ax = axes[0, 1]
summary['win_rate_%'].plot(kind='bar', ax=ax, color=sns.color_palette('RdYlGn', 5))
ax.set_title('Win Rate (%) by Sentiment')
ax.set_ylabel('% profitable closed trades')
ax.tick_params(axis='x', rotation=30)

# 8.3 Total trading volume by sentiment
ax = axes[0, 2]
(summary['total_volume']/1e6).plot(kind='bar', ax=ax, color=sns.color_palette('Blues', 5))
ax.set_title('Total Trading Volume by Sentiment')
ax.set_ylabel('Volume (USD, millions)')
ax.tick_params(axis='x', rotation=30)

# 8.4 Avg trade size by sentiment (risk appetite proxy)
ax = axes[1, 0]
summary['avg_trade_size'].plot(kind='bar', ax=ax, color=sns.color_palette('Oranges', 5))
ax.set_title('Avg Trade Size by Sentiment (Risk Appetite)')
ax.set_ylabel('USD')
ax.tick_params(axis='x', rotation=30)

# 8.5 Buy vs Sell mix
ax = axes[1, 1]
summary['buy_pct'].plot(kind='bar', ax=ax, color=sns.color_palette('Purples', 5))
ax.axhline(50, color='black', lw=0.8, ls='--')
ax.set_title('% BUY-side Trades by Sentiment')
ax.set_ylabel('% Buy trades')
ax.tick_params(axis='x', rotation=30)

# 8.6 PnL distribution boxplot (clipped for readability)
ax = axes[1, 2]
plot_df = df[(df['Closed PnL'].abs() < df['Closed PnL'].abs().quantile(0.95)) & (df['Closed PnL'] != 0)]
sns.boxplot(data=plot_df, x='sentiment', y='Closed PnL', ax=ax, order=sent_order, palette='RdYlGn')
ax.axhline(0, color='black', lw=0.8)
ax.set_title('Closed PnL Distribution by Sentiment (95th pct clipped)')
ax.tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.savefig(f'{OUT}/sentiment_dashboard.png', dpi=140, bbox_inches='tight')
plt.close()

# ---------------------------------------------------------------
# 9. Time series: daily sentiment value vs daily total PnL
# ---------------------------------------------------------------
daily_pnl = df.groupby('date').agg(total_pnl=('Closed PnL', 'sum'),
                                     fg_value=('fg_value', 'first')).reset_index()
fig, ax1 = plt.subplots(figsize=(16, 6))
ax1.plot(daily_pnl['date'], daily_pnl['total_pnl'].rolling(7).mean(), color='tab:blue', label='7d Avg Daily PnL')
ax1.set_ylabel('7-day Avg Daily Total PnL (USD)', color='tab:blue')
ax1.axhline(0, color='gray', lw=0.6)
ax2 = ax1.twinx()
ax2.plot(daily_pnl['date'], daily_pnl['fg_value'].rolling(7).mean(), color='tab:red', alpha=0.6, label='7d Avg Fear/Greed')
ax2.set_ylabel('7-day Avg Fear & Greed Value', color='tab:red')
ax1.set_title('Daily Trader PnL vs Bitcoin Fear & Greed Index (7-day rolling avg)')
fig.tight_layout()
plt.savefig(f'{OUT}/pnl_vs_sentiment_timeseries.png', dpi=140, bbox_inches='tight')
plt.close()

# ---------------------------------------------------------------
# 10. Correlation between fg_value and next-day account performance
# ---------------------------------------------------------------
corr_val = daily_pnl[['total_pnl', 'fg_value']].corr().iloc[0, 1]
print(f"\nCorrelation (daily total PnL vs FG value): {corr_val:.4f}")

# ---------------------------------------------------------------
# 11. Save merged dataset
# ---------------------------------------------------------------
df.to_csv(f'{OUT}/merged_trades_sentiment.csv', index=False)
daily.to_csv(f'{OUT}/account_daily_aggregates.csv', index=False)

print("\nAll outputs saved to", OUT)
