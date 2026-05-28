"""
股票自动交易系统 - 云服务器版
部署平台：RENDER (免费)
通知方式：Telegram Bot（可选）
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import os
import sys
import requests
import json

# ==================== 配置区 ====================

# 股票设置（改这里就行）
SYMBOL = "AAPL"              # 股票代码，A股如 "000001.SZ"
MARKET = "us"                 # us=美股, cn=A股
LOOKBACK_DAYS = 365
SHORT_MA = 10
LONG_MA = 30
RSI_PERIOD = 14
INITIAL_CAPITAL = 100000

# Telegram 通知（可选，不填就不发通知）
TELEGRAM_BOT_TOKEN = ""      # BotFather 拿到的 token
TELEGRAM_CHAT_ID = ""        # 你的 chat_id

# ==================== 日志 ====================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("CloudTrader")

# ==================== 数据获取 ====================

def fetch_data():
    """获取股票数据"""
    end = datetime.now()
    start = end - timedelta(days=LOOKBACK_DAYS)
    logger.info(f"正在获取 {SYMBOL} 数据...")

    try:
        import yfinance as yf
        df = yf.download(SYMBOL, start=start.strftime('%Y-%m-%d'),
                         end=end.strftime('%Y-%m-%d'), progress=False)
        if df.empty:
            raise ValueError("获取数据为空")
        df.columns = [c.lower() for c in df.columns]
        df.rename(columns={'open': 'Open', 'high': 'High',
                           'low': 'Low', 'close': 'Close',
                           'volume': 'Volume'}, inplace=True)
        logger.info(f"获取到 {len(df)} 条数据")
        return df
    except Exception as e:
        logger.error(f"数据获取失败: {e}")
        raise

# ==================== 策略计算 ====================

def calculate_signals(df):
    """双均线 + RSI 策略"""
    data = df.copy()

    # 均线
    data['MA_short'] = data['Close'].rolling(SHORT_MA).mean()
    data['MA_long'] = data['Close'].rolling(LONG_MA).mean()

    # RSI
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(RSI_PERIOD).mean()
    avg_loss = loss.rolling(RSI_PERIOD).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    data['RSI'] = 100 - (100 / (1 + rs))

    # 交叉信号
    data['Cross_Above'] = (data['MA_short'] > data['MA_long']) & \
                          (data['MA_short'].shift(1) <= data['MA_long'].shift(1))
    data['Cross_Below'] = (data['MA_short'] < data['MA_long']) & \
                          (data['MA_short'].shift(1) >= data['MA_long'].shift(1))

    # 生成信号
    data['Signal'] = 0
    position = 0
    for i in range(len(data)):
        if position == 0:
            if data['Cross_Above'].iloc[i] and data['RSI'].iloc[i] < 70:
                data.loc[data.index[i], 'Signal'] = 1
                position = 1
        else:
            if data['Cross_Below'].iloc[i] and data['RSI'].iloc[i] > 30:
                data.loc[data.index[i], 'Signal'] = -1
                position = 0

    data['Position'] = position
    return data.dropna()

# ==================== 回测执行 ====================

def run_backtest(data):
    """执行回测"""
    cash = INITIAL_CAPITAL
    trades = []
    position_shares = 0
    entry_price = 0
    equity_curve = []

    for idx, row in data.iterrows():
        if row['Signal'] == 1 and position_shares == 0:
            entry_price = float(row['Close'])
            max_buy = int(cash * 0.3 / entry_price)
            position_shares = (max_buy // 100) * 100
            if position_shares > 0:
                cash -= position_shares * entry_price
                trades.append({
                    'date': idx.strftime('%Y-%m-%d'),
                    'action': '买入',
                    'price': round(entry_price, 2),
                    'shares': position_shares
                })

        elif row['Signal'] == -1 and position_shares > 0:
            exit_price = float(row['Close'])
            cash += position_shares * exit_price
            pnl = (exit_price - entry_price) * position_shares
            pnl_pct = (exit_price / entry_price - 1) * 100
            trades.append({
                'date': idx.strftime('%Y-%m-%d'),
                'action': '卖出',
                'price': round(exit_price, 2),
                'shares': position_shares,
                'pnl': round(pnl, 2),
                'pnl_pct': round(pnl_pct, 2)
            })
            position_shares = 0

        # 权益曲线
        equity = cash + (position_shares * float(row['Close']) if position_shares > 0 else 0)
        equity_curve.append(equity)

    # 最终清仓
    if position_shares > 0:
        last_price = float(data['Close'].iloc[-1])
        cash += position_shares * last_price
        pnl = (last_price - entry_price) * position_shares
        pnl_pct = (last_price / entry_price - 1) * 100
        trades.append({
            'date': data.index[-1].strftime('%Y-%m-%d'),
            'action': '卖出(清仓)',
            'price': round(last_price, 2),
            'shares': position_shares,
            'pnl': round(pnl, 2),
            'pnl_pct': round(pnl_pct, 2)
        })
        equity_curve[-1] = cash

    return trades, equity_curve, cash

# ==================== 通知模块 ====================

def send_telegram(message):
    """发送 Telegram 通知"""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
        requests.post(url, json=payload, timeout=10)
    except Exception as e:
        logger.error(f"Telegram 发送失败: {e}")

# ==================== 主流程 ====================

def main():
    logger.info("=" * 40)
    logger.info(f"🚀 云交易系统启动 | {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    logger.info(f"股票: {SYMBOL} | 策略: MA{SHORT_MA}/{LONG_MA} + RSI{RSI_PERIOD}")
    logger.info("=" * 40)

    # 获取数据
    df = fetch_data()
    data = calculate_signals(df)

    # 回测
    trades, equity, final_equity = run_backtest(data)

    # 绩效
    total_return = (final_equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    win_trades = [t for t in trades if t['action'].startswith('卖出') and t.get('pnl', 0) > 0]
    win_rate = len(win_trades) / max(len([t for t in trades if t['action'].startswith('卖出')]), 1) * 100

    # 最近信号
    last_signal = data[data['Signal'] != 0].tail(1)
    latest_signal_text = "无"
    if not last_signal.empty:
        sig = last_signal.iloc
        latest_signal_text = f"{'🟢 买入' if sig['Signal'] == 1 else '🔴 卖出'} @ ${sig['Close']:.2f}"

    # 当前状态
    current_price = float(data['Close'].iloc[-1])
    current_rsi = float(data['RSI'].iloc[-1])
    current_ma_s = float(data['MA_short'].iloc[-1])
    current_ma_l = float(data['MA_long'].iloc[-1])

    # 组装报告
    report = f"""
<b>📊 {SYMBOL} 每日交易报告</b>
━━━━━━━━━━━━━━━━
📅 日期: {datetime.now().strftime('%Y-%m-%d')}
💰 当前价格: <b>${current_price:.2f}</b>

📈 技术指标:
  · MA{SHORT_MA}: ${current_ma_s:.2f}
  · MA{LONG_MA}: ${current_ma_l:.2f}
  · RSI({RSI_PERIOD}): {current_rsi:.1f}

🎯 最近信号: {latest_signal_text}

📊 回测绩效:
  · 总收益率: <b>{total_return:+.2f}%</b>
  · 交易次数: {len([t for t in trades if t['action'].startswith('卖出')])}
  · 胜率: {win_rate:.1f}%
  · 最终权益: ${final_equity:,.2f}
━━━━━━━━━━━━━━━━
"""

    # 输出
    print(report)

    # 交易记录
    if trades:
        print("\n📝 交易明细:")
        for t in trades:
            if 'pnl' in t:
                emoji = "🟢" if t['pnl'] > 0 else "🔴"
                print(f"  {t['date']} {t['action']} @ ${t['price']} | "
                      f"{t['shares']}股 | {emoji} ${t['pnl']:+.2f} ({t['pnl_pct']:+.2f}%)")
            else:
                print(f"  {t['date']} {t['action']} @ ${t['price']} | {t['shares']}股")

    # Telegram 推送
    send_telegram(report)

    logger.info("✅ 运行完成")

if __name__ == "__main__":
    main()
