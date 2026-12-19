import json
import os
import re
import time
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
import requests
import yfinance as yf

MAX_STOCKS = 500
BATCH_SIZE = 50

FALLBACK_TICKERS = {
    "0177.HK": "江蘇寧滬高速",
    "0144.HK": "招商局港口",
    "2162.HK": "康諾亞",
    "0517.HK": "中遠海運國際",
    "0267.HK": "中信股份",
    "6160.HK": "百濟神州",
    "1398.HK": "工商銀行",
    "0939.HK": "建設銀行",
    "2899.HK": "紫金礦業",
    "1024.HK": "快手-W",
    "9988.HK": "阿里巴巴-W",
    "0857.HK": "中國石油股份",
    "0700.HK": "騰訊控股",
    "0941.HK": "中國移動",
    "0285.HK": "比亞迪電子",
}


def normalize_hk_ticker(raw_code: str) -> str | None:
    """將 09880.HK / 9880 / 00700 統一轉成 Yahoo Finance 可抓嘅格式"""
    digits = re.sub(r"\D", "", str(raw_code or ""))
    if not digits:
        return None
    if len(digits) >= 5 and digits.startswith("0"):
        trimmed = digits.lstrip("0")
        digits = trimmed.zfill(4) if len(trimmed) <= 4 else trimmed
    else:
        digits = digits.zfill(4)
    return f"{digits}.HK"


def get_ggt_tickers(limit: int = MAX_STOCKS) -> dict:
    """優先讀本機 data/ggt_tickers.json；再試 akshare；最後退回 FALLBACK_TICKERS"""
    local_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ggt_tickers.json")
    if os.path.exists(local_path):
        try:
            with open(local_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data:
                tickers = {}
                for k, v in data.items():
                    norm = normalize_hk_ticker(k)
                    if not norm:
                        continue
                    tickers[norm] = str(v).strip()
                    if len(tickers) >= limit:
                        break
                if tickers:
                    print(f"Loaded {len(tickers)} GGT stocks from data/ggt_tickers.json.")
                    return tickers
        except Exception as e:
            print(f"Local ggt_tickers.json failed: {e}")

    try:
        import akshare as ak
        df = ak.stock_hk_ggt_components_em()
        if df is not None and not df.empty:
            code_col = "代码" if "代码" in df.columns else df.columns[0]
            name_col = "名称" if "名称" in df.columns else df.columns[1]
            tickers = {}
            for _, r in df.iterrows():
                norm = normalize_hk_ticker(r[code_col])
                if not norm:
                    continue
                tickers[norm] = str(r[name_col]).strip()
                if len(tickers) >= limit:
                    break
            if tickers:
                print(f"Loaded {len(tickers)} GGT stocks from akshare.")
                return tickers
    except Exception as e:
        print(f"akshare failed, using fallback tickers: {e}")

    return {normalize_hk_ticker(k): v for k, v in FALLBACK_TICKERS.items() if normalize_hk_ticker(k)}


def load_radar_flows() -> dict:
    """讀取可選嘅本機 data/radar_flows.json"""
    flow_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "radar_flows.json")
    if not os.path.exists(flow_path):
        return {}
    try:
        with open(flow_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        flows = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                norm = normalize_hk_ticker(k)
                if not norm or not isinstance(v, dict):
                    continue
                flows[norm] = {
                    "flow5": v.get("flow5"),
                    "flow20": v.get("flow20"),
                }
        return flows
    except Exception as e:
        print(f"Load radar_flows.json failed: {e}")
        return {}


def _extract_flow_pair(row: dict):
    """相容 hk-ccass-dashboard2 內常見嘅 5日／20日資金流欄位名稱"""
    f5_keys = ("flow5", "flow_5d", "net_flow_5d", "sb_flow_5d", "southbound_5d", "flow_5", "main_flow_5d")
    f20_keys = ("flow20", "flow_20d", "net_flow_20d", "sb_flow_20d", "southbound_20d", "flow_20", "main_flow_20d")
    f5 = next((row[k] for k in f5_keys if row.get(k) is not None), None)
    f20 = next((row[k] for k in f20_keys if row.get(k) is not None), None)
    return f5, f20


def fetch_ccass_dashboard2_flows() -> dict:
    """由 gtong814/hk-ccass-dashboard2/data/latest.json 一次過抓資金流"""
    url = "https://raw.githubusercontent.com/gtong814/hk-ccass-dashboard2/main/data/latest.json"
    flows = {}
    try:
        r = requests.get(url, timeout=20)
        if not r.ok:
            print(f"ccass-dashboard2 HTTP {r.status_code}")
            return flows
        data = r.json()
        rows = data.get("stocks") or data.get("rows") or data.get("data") or []
        if isinstance(data, list):
            rows = data
        for row in rows:
            if not isinstance(row, dict):
                continue
            raw_code = row.get("code") or row.get("ticker") or row.get("symbol")
            norm = normalize_hk_ticker(raw_code)
            if not norm:
                continue
            f5, f20 = _extract_flow_pair(row)
            if f5 is not None or f20 is not None:
                flows[norm] = {"flow5": f5, "flow20": f20}
        print(f"Loaded {len(flows)} flow rows from hk-ccass-dashboard2.")
    except Exception as e:
        print(f"ccass-dashboard2 fetch failed: {e}")
    return flows


def calc_metrics_from_df(code: str, name: str, df: pd.DataFrame):
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    if "Close" not in df.columns or "Volume" not in df.columns:
        return None

    df = df.dropna(subset=["Close", "Volume"])
    if len(df) < 200:
        return None

    close = df["Close"]
    vol = df["Volume"]

    price = float(close.iloc[-1])
    prev = float(close.iloc[-2])
    if prev <= 0 or price <= 0:
        return None
    chg = (price - prev) / prev * 100.0

    ma50 = float(close.rolling(50).mean().iloc[-1])
    ma200 = float(close.rolling(200).mean().iloc[-1])
    ma200_prev = float(close.rolling(200).mean().iloc[-20])

    bias50 = (price - ma50) / ma50 * 100.0
    bias200 = (price - ma200) / ma200 * 100.0
    slope200 = (ma200 - ma200_prev) / ma200_prev * 100.0

    vol_ma20 = float(vol.rolling(20).mean().iloc[-1])
    vol_ratio = float(vol.iloc[-1] / vol_ma20) if vol_ma20 > 0 else 1.0

    if price > ma200 and price > ma50 and slope200 >= 0:
        stage = "Stage 2A 突破" if bias50 <= 10 else "Stage 2B 延伸"
    elif price > ma200:
        stage = "Stage 1/3 整固"
    else:
        stage = "Stage 4 下跌"

    if stage == "Stage 2A 突破" and 0 <= bias50 <= 5.0 and vol_ratio >= 1.5:
        action, note = "試倉", "低乖離+放量突破"
    elif stage.startswith("Stage 2") and bias50 > 8.0:
        action, note = "等回踩", "50D乖離>8%，不追高"
    elif stage.startswith("Stage 2"):
        action, note = "核對週線", "偏強但量能待放大"
    elif stage == "Stage 1/3 整固":
        if slope200 < 0:
            action, note = "觀望", "站上200D但斜率向下"
        else:
            action, note = "底倉", "均線上方整固"
    else:
        action, note = "觀望", "處於200D下方，迴避"

    score = 15
    if stage == "Stage 2A 突破":
        score += 35
    elif stage == "Stage 2B 延伸":
        score += 25
    elif stage == "Stage 1/3 整固":
        score += 12 if slope200 >= 0 else 6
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
    tickers = get_ggt_tickers(MAX_STOCKS)
    codes = list(tickers.keys())
    stocks = []

    for i in range(0, len(codes), BATCH_SIZE):
        batch = codes[i:i + BATCH_SIZE]
        print(f"Downloading batch {i // BATCH_SIZE + 1}/{(len(codes) - 1) // BATCH_SIZE + 1} ({len(batch)} tickers)...")
        try:
            raw = yf.download(
                batch,
                period="1y",
                interval="1d",
                group_by="ticker",
                progress=False,
                auto_adjust=False,
                threads=True,
            )
            for code in batch:
                try:
                    if len(batch) == 1:
                        sub_df = raw
                    elif isinstance(raw.columns, pd.MultiIndex) and code in raw.columns.get_level_values(0):
                        sub_df = raw[code]
                    else:
                        continue
                    row = calc_metrics_from_df(code, tickers[code], sub_df)
                    if row:
                        stocks.append(row)
                except Exception as e:
                    print(f"Parse skip {code}: {e}")
        except Exception as e:
            print(f"Batch error: {e}")
        time.sleep(0.5)

    radar_flows = fetch_ccass_dashboard2_flows()
    radar_flows.update(load_radar_flows())

    for s in stocks:
        f = radar_flows.get(s["code"])
        if f:
            s["flow5"] = f.get("flow5")
            s["flow20"] = f.get("flow20")
            bonus = 0
            if isinstance(s["flow5"], (int, float)) and s["flow5"] > 0:
                bonus += 6
            if isinstance(s["flow20"], (int, float)) and s["flow20"] > 0:
                bonus += 4
            s["score"] = max(0, min(100, int(round(s["score"] + bonus))))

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
