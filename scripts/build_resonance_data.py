import json
import os
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
import yfinance as yf

# 追蹤清單（已放入你截圖中的重點標的，可隨時自行增減）
TICKERS = {
    "0517.HK": "中遠海運國際",
    "0177.HK": "江蘇寧滬高速",
    "0267.HK": "中信股份",
    "0144.HK": "招商局港口",
    "2162.HK": "康諾亞",
    "2899.HK": "紫金礦業",
    "1024.HK": "快手-W",
    "1398.HK": "工商銀行",
    "0939.HK": "建設銀行",
    "0700.HK": "騰訊控股",
    "9988.HK": "阿里巴巴-W",
    "0857.HK": "中國石油股份",
    "0941.HK": "中國移動",
    "0285.HK": "比亞迪電子",
    "6160.HK": "百濟神州",
}

def analyze_ticker(code: str, name: str):
    df = yf.download(code, period="1y", interval="1d", progress=False, auto_adjust=False)
    if df is None or df.empty or len(df) < 200:
        return None

    # 處理 yfinance 可能回傳 MultiIndex 的情況
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].dropna()
    vol = df["Volume"].dropna()
    if len(close) < 200:
        return None

    price = float(close.iloc[-1])
    prev = float(close.iloc[-2])
    chg = (price - prev) / prev * 100.0

    ma50 = float(close.rolling(50).mean().iloc[-1])
    ma200 = float(close.rolling(200).mean().iloc[-1])
    ma200_prev = float(close.rolling(200).mean().iloc[-20])

    bias50 = (price - ma50) / ma50 * 100.0
    bias200 = (price - ma200) / ma200 * 100.0

    vol_ma20 = float(vol.rolling(20).mean().iloc[-1])
    vol_ratio = float(vol.iloc[-1] / vol_ma20) if vol_ma20 > 0 else 1.0

    # 簡化版 Weinstein 階段判定
    slope200 = (ma200 - ma200_prev) / ma200_prev * 100.0
    if price > ma200 and price > ma50 and slope200 >= 0:
        stage = "Stage 2A 突破" if bias50 <= 10 else "Stage 2B 延伸"
    elif price > ma200 and price <= ma50:
        stage = "Stage 1/3 整固"
    else:
        stage = "Stage 4 下跌"

    # 操作建議判定
    if stage == "Stage 2A 突破" and bias50 <= 5.0 and vol_ratio >= 1.5:
        action, note = "試倉", "低乖離+放量突破"
    elif stage.startswith("Stage 2") and bias50 > 8.0:
        action, note = "等回踩", "50D乖離>8%，不追高"
    elif stage.startswith("Stage 2"):
        action, note = "核對週線", "偏強但量能待放大"
    elif stage == "Stage 1/3 整固":
        action, note = "底倉", "均線上方整固"
    else:
        action, note = "觀望", "處於200D下方，迴避"

    # 計算共振分數（0–100）
    score = 15
    if stage == "Stage 2A 突破":
        score += 35
    elif stage == "Stage 2B 延伸":
        score += 25
    elif stage == "Stage 1/3 整固":
        score += 10
    else:
        score -= 10

    if 0 <= bias50 <= 5:
        score += 25
    elif 5 < bias50 <= 8:
        score += 15
    elif bias50 > 8:
        score += 5

    if vol_ratio >= 2.0:
        score += 25
    elif vol_ratio >= 1.5:
        score += 18
    elif vol_ratio >= 1.1:
        score += 8

    score = max(0, min(100, int(round(score))))

    return {
        "code": code,
        "name": name,
        "price": round(price, 2),
        "chg": round(chg, 2),
        "stage": stage,
        "bias50": round(bias50, 2),
        "bias200": round(bias200, 2),
        "vol_ratio": round(vol_ratio, 2),
        "flow5": None,
        "flow20": None,
        "score": score,
        "action": action,
        "note": note,
    }

def main():
    stocks = []
    for code, name in TICKERS.items():
        try:
            row = analyze_ticker(code, name)
            if row:
                stocks.append(row)
        except Exception as e:
            print(f"Skip {code}: {e}")

    total = len(stocks) or 1
    s2_count = sum(1 for s in stocks if s["stage"].startswith("Stage 2"))
    s4_count = sum(1 for s in stocks if s["stage"] == "Stage 4 下跌")
    sata6_count = sum(1 for s in stocks if s["score"] >= 60)

    s2_pct = round(s2_count / total * 100, 1)
    s4_pct = round(s4_count / total * 100, 1)
    sata6_pct = round(sata6_count / total * 100, 1)

    if s4_pct >= 50:
        regime_label = "負面 (Stage 4 偏弱)"
    elif s2_pct >= 50:
        regime_label = "正面 (Stage 2 偏強)"
    else:
        regime_label = "中性 (震盪分化)"

    hkt = timezone(timedelta(hours=8))
    payload = {
        "updated_at": datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT"),
        "regime": {
            "label": regime_label,
            "s4_pct": s4_pct,
            "s2_pct": s2_pct,
            "sata6_pct": sata6_pct,
        },
        "stocks": sorted(stocks, key=lambda x: x["score"], reverse=True),
    }

    os.makedirs("data", exist_ok=True)
    with open("data/latest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved data/latest.json with {len(stocks)} stocks.")

if __name__ == "__main__":
    main()
