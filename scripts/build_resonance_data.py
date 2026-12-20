import json
import math
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

HKT = timezone(timedelta(hours=8))

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FLOWS_PATH = DATA_DIR / "radar_flows.json"
OUT_PATH = DATA_DIR / "latest.json"

DEFAULT_CODES = [
    "0177.HK", "1113.HK", "2269.HK", "1919.HK", "0144.HK", "2162.HK", "0517.HK",
    "2382.HK", "0267.HK", "6160.HK", "1177.HK", "0697.HK", "0700.HK", "9988.HK",
    "3690.HK", "1810.HK", "0941.HK", "0883.HK", "2800.HK", "3033.HK",
]


def norm_hk_code(raw: str) -> str:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    if not digits:
        return ""
    return f"{digits.zfill(4)}.HK"


def load_universe() -> list[str]:
    for fname in ("universe.csv", "ggt_universe.csv", "watchlist.csv"):
        p = DATA_DIR / fname
        if p.exists():
            try:
                df = pd.read_csv(p)
                for col in ("code", "ticker", "symbol", "hk_code"):
                    if col in df.columns:
                        codes = [norm_hk_code(x) for x in df[col].dropna().tolist()]
                        codes = [c for c in codes if c]
                        if codes:
                            return list(dict.fromkeys(codes))
            except Exception:
                pass
    return DEFAULT_CODES


def load_flows() -> dict[str, tuple[float | None, float | None]]:
    if not FLOWS_PATH.exists():
        return {}
    try:
        raw = json.loads(FLOWS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}

    mapping: dict[str, tuple[float | None, float | None]] = {}
    items = raw.items() if isinstance(raw, dict) else []
    for k, v in items:
        code = norm_hk_code(k)
        if not code or not isinstance(v, dict):
            continue
        f5 = v.get("flow5", v.get("flow_5d", v.get("d5")))
        f20 = v.get("flow20", v.get("flow_20d", v.get("d20")))
        f5_val = float(f5) if f5 is not None and math.isfinite(float(f5)) else None
        f20_val = float(f20) if f20 is not None and math.isfinite(float(f20)) else None
        mapping[code] = (f5_val, f20_val)
    return mapping


def load_names() -> dict[str, str]:
    p = DATA_DIR / "stock_names.json"
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        out = {}
        for k, v in raw.items():
            code = norm_hk_code(k)
            if code:
                out[code] = str(v)
        return out
    except Exception:
        return {}


def download_history_batched(codes: list[str], batch_size: int = 25) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    bench_codes = list(dict.fromkeys(codes + ["2800.HK"]))

    for i in range(0, len(bench_codes), batch_size):
        batch = bench_codes[i : i + batch_size]
        df = None
        for attempt in range(3):
            try:
                df = yf.download(
                    tickers=" ".join(batch),
                    period="1y",
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    threads=False,
                    progress=False,
                    timeout=30,
                )
                if df is not None and not df.empty:
                    break
            except Exception:
                time.sleep(1.5 * (attempt + 1))

        if df is None or df.empty:
            continue

        if len(batch) == 1:
            c = batch[0]
            sub = df.dropna(how="all")
            if not sub.empty:
                result[c] = sub
        else:
            for c in batch:
                try:
                    if c in df.columns.get_level_values(0):
                        sub = df[c].dropna(how="all")
                        if not sub.empty:
                            result[c] = sub
                except Exception:
                    continue
        time.sleep(0.6)
    return result


def calc_stage(close: float, sma50: float | None, sma150: float | None, sma200: float | None, sma150_prev: float | None) -> str:
    if sma150 is None or sma200 is None:
        return "Stage 1/3 整固"
    slope_up = sma150_prev is not None and sma150 >= sma150_prev * 0.998
    slope_dn = sma150_prev is not None and sma150 < sma150_prev * 0.995
    if close > sma150 and sma50 is not None and close > sma50 and slope_up:
        if sma200 is not None and close > sma200 * 1.12:
            return "Stage 2B 延伸"
        return "Stage 2A 突破"
    if close < sma150 and slope_dn:
        return "Stage 4 下跌"
    return "Stage 1/3 整固"


def calc_sata(close: float, sma50: float | None, sma150: float | None, sma150_prev: float | None, ret20: float, bench_ret20: float, vol_ratio: float) -> int:
    score = 0
    if sma150 is not None and close > sma150:
        score += 1
    if sma150 is not None and sma150_prev is not None and sma150 >= sma150_prev:
        score += 1
    if sma50 is not None and close > sma50:
        score += 1
    if sma50 is not None and sma150 is not None and sma50 > sma150:
        score += 1
    if ret20 > bench_ret20:
        score += 1
    if vol_ratio >= 1.2:
        score += 1
    return score


def calc_resonance_score(stage: str, bias50: float | None, bias200: float | None, vol_ratio: float, sata: int, flow5: float | None) -> int:
    score = 40
    if "2A" in stage:
        score += 25
    elif "2B" in stage:
        score += 12
    elif "1/3" in stage:
        score += 10
    else:
        score -= 15

    if bias50 is not None:
        if 0 <= bias50 <= 6:
            score += 15
        elif bias50 > 8:
            score -= 12

    if bias200 is not None and bias200 > 25:
        score -= 10

    if vol_ratio >= 1.5:
        score += 12
    elif vol_ratio >= 1.0:
        score += 5

    score += sata * 2
    if flow5 is not None and flow5 > 0:
        score += 5

    return max(0, min(100, int(round(score))))


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    codes = load_universe()
    flows = load_flows()
    names = load_names()

    hist_map = download_history_batched(codes)
    bench_df = hist_map.get("2800.HK")
    bench_ret20 = 0.0
    if bench_df is not None and len(bench_df) >= 22:
        c_now = float(bench_df["Close"].iloc[-1])
        c_prev = float(bench_df["Close"].iloc[-21])
        if c_prev > 0:
            bench_ret20 = (c_now - c_prev) / c_prev * 100.0

    rows = []
    failed = []

    for code in codes:
        df = hist_map.get(code)
        if df is None or len(df) < 30:
            failed.append(code)
            continue

        close_s = df["Close"].dropna()
        vol_s = df["Volume"].fillna(0)
        if len(close_s) < 30:
            failed.append(code)
            continue

        close = float(close_s.iloc[-1])
        prev_close = float(close_s.iloc[-2]) if len(close_s) >= 2 else close
        chg_pct = ((close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

        sma50 = float(close_s.rolling(50).mean().iloc[-1]) if len(close_s) >= 50 else None
        sma150_series = close_s.rolling(150).mean()
        sma150 = float(sma150_series.iloc[-1]) if len(close_s) >= 150 and pd.notna(sma150_series.iloc[-1]) else None
        sma150_prev = float(sma150_series.iloc[-11]) if len(close_s) >= 160 and pd.notna(sma150_series.iloc[-11]) else sma150
        sma200 = float(close_s.rolling(200).mean().iloc[-1]) if len(close_s) >= 200 else None

        vol_ma20 = float(vol_s.rolling(20).mean().iloc[-1]) if len(vol_s) >= 20 else 0.0
        vol_ratio = round(float(vol_s.iloc[-1]) / vol_ma20, 2) if vol_ma20 > 0 else 0.0

        ret20 = ((close - float(close_s.iloc[-21])) / float(close_s.iloc[-21]) * 100.0) if len(close_s) >= 21 and float(close_s.iloc[-21]) > 0 else 0.0
        bias50 = round((close - sma50) / sma50 * 100.0, 2) if sma50 and sma50 > 0 else None
        bias200 = round((close - sma200) / sma200 * 100.0, 2) if sma200 and sma200 > 0 else None

        stage = calc_stage(close, sma50, sma150, sma200, sma150_prev)
        sata = calc_sata(close, sma50, sma150, sma150_prev, ret20, bench_ret20, vol_ratio)

        f5, f20 = flows.get(code, (None, None))
        score = calc_resonance_score(stage, bias50, bias200, vol_ratio, sata, f5)

        rows.append({
            "code": code,
            "name": names.get(code, code),
            "close": round(close, 2),
            "chg_pct": round(chg_pct, 2),
            "stage": stage,
            "bias50": bias50,
            "bias200": bias200,
            "vol_ratio": vol_ratio,
            "flow5": f5,
            "flow20": f20,
            "sata": sata,
            "score": score,
        })

    rows.sort(key=lambda r: (r["score"], r["vol_ratio"]), reverse=True)
    total = len(rows)
    s4_pct = round(sum(1 for r in rows if "4" in r["stage"]) / total * 100.0, 1) if total else 0.0
    s2_pct = round(sum(1 for r in rows if "2" in r["stage"]) / total * 100.0, 1) if total else 0.0
    sata_ge6_pct = round(sum(1 for r in rows if r["sata"] >= 6) / total * 100.0, 1) if total else 0.0

    if s4_pct >= 60:
        env_label = "逆風偏弱（控倉）"
    elif s4_pct <= 35 and s2_pct >= 35:
        env_label = "順風擴散"
    else:
        env_label = "中性震盪"

    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT")
    payload = {
        "updated_at": now_hkt,
        "meta": {
            "updated_at": now_hkt,
            "env_label": env_label,
            "stage4_pct": s4_pct,
            "stage2_pct": s2_pct,
            "sata_ge6_pct": sata_ge6_pct,
            "failed_count": len(failed),
        },
        "stocks": rows,
    }

    tmp_path = OUT_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, OUT_PATH)
    print(f"Flow KPI: total={total}, failed={len(failed)}, s4={s4_pct}%, s2={s2_pct}%, sata>=6={sata_ge6_pct}%")


if __name__ == "__main__":
    main()
