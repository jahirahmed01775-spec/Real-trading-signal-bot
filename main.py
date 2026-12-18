import os
import sqlite3
import secrets
import hashlib
from datetime import datetime, timezone

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="1X EXPERT AI API",
    description="Forex, Crypto and Quotex Signal Analysis API",
    version="1.0.0"
)

DB = "signals.db"
ADMIN_SECRET = os.getenv("ADMIN_SECRET", "")


def init_db():
    with sqlite3.connect(DB) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS api_keys (
                key_hash TEXT PRIMARY KEY,
                created_at TEXT,
                active INTEGER DEFAULT 1
            )
        """)


init_db()


def hash_key(key):
    return hashlib.sha256(key.encode()).hexdigest()


class Candle(BaseModel):
    close: float = Field(gt=0)


class SignalRequest(BaseModel):
    market: str
    symbol: str
    timeframe: str = "5m"
    candles: list[Candle]


def ema(values, period):
    if len(values) < period:
        return None

    result = sum(values[:period]) / period
    multiplier = 2 / (period + 1)

    for price in values[period:]:
        result = (price - result) * multiplier + result

    return result


def calculate_rsi(values, period=14):
    if len(values) <= period:
        return None

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    gains = [max(x, 0) for x in changes]
    losses = [max(-x, 0) for x in changes]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

    if avg_loss == 0:
        return 100.0

    rs = avg_gain / avg_loss
    return round(100 - (100 / (1 + rs)), 2)


def calculate_signal(prices):
    if len(prices) < 35:
        raise HTTPException(
            status_code=400,
            detail="At least 35 candle closing prices are required"
        )

    fast_ema = ema(prices, 12)
    slow_ema = ema(prices, 26)
    rsi = calculate_rsi(prices)

    score = 0

    if fast_ema > slow_ema:
        score += 1
    else:
        score -= 1

    if prices[-1] > fast_ema:
        score += 1
    else:
        score -= 1

    if rsi < 30:
        score += 1
    elif rsi > 70:
        score -= 1

    if score >= 2:
        action = "BUY"
    elif score <= -2:
        action = "SELL"
    else:
        action = "WAIT"

    return {
        "signal": action,
        "rsi": rsi,
        "ema_12": round(fast_ema, 6),
        "ema_26": round(slow_ema, 6),
        "score": score
    }


def verify_api_key(api_key):
    if not api_key:
        raise HTTPException(401, "API key required")

    key_hash = hash_key(api_key)

    with sqlite3.connect(DB) as con:
        row = con.execute(
            "SELECT active FROM api_keys WHERE key_hash = ?",
            (key_hash,)
        ).fetchone()

    if not row or row[0] != 1:
        raise HTTPException(403, "Invalid or inactive API key")


@app.get("/")
def home():
    return {
        "name": "1X EXPERT AI",
        "status": "online",
        "version": "1.0.0",
        "services": [
            "Forex Analysis",
            "Crypto Analysis",
            "Quotex Chart Analysis",
            "API Key Management"
        ]
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/admin/create-key")
def create_api_key(secret: str = Header(None)):
    if not ADMIN_SECRET or secret != ADMIN_SECRET:
        raise HTTPException(403, "Invalid admin secret")

    key = "1XAI_" + secrets.token_urlsafe(32)

    with sqlite3.connect(DB) as con:
        con.execute(
            "INSERT INTO api_keys (key_hash, created_at) VALUES (?, ?)",
            (
                hash_key(key),
                datetime.now(timezone.utc).isoformat()
            )
        )

    return {
        "success": True,
        "api_key": key,
        "message": "Save this key securely. It will not be shown again."
    }


@app.post("/v1/signal")
def get_signal(
    request: SignalRequest,
    x_api_key: str = Header(None)
):
    verify_api_key(x_api_key)

    market = request.market.lower()

    if market not in ["forex", "crypto", "quotex"]:
        raise HTTPException(
            400,
            "Market must be forex, crypto or quotex"
        )

    prices = [c.close for c in request.candles]

    analysis = calculate_signal(prices)

    current_price = prices[-1]

    # Illustrative risk levels, not guaranteed trading levels.
    stop_loss = current_price * (
        0.99 if analysis["signal"] == "BUY"
        else 1.01
    )

    take_profit = current_price * (
        1.02 if analysis["signal"] == "BUY"
        else 0.98
    )

    if analysis["signal"] == "WAIT":
        stop_loss = None
        take_profit = None

    return {
        "platform": "1X EXPERT AI",
        "market": market,
        "symbol": request.symbol,
        "timeframe": request.timeframe,
        "price": current_price,
        "signal": analysis["signal"],
        "indicators": {
            "RSI": analysis["rsi"],
            "EMA12": analysis["ema_12"],
            "EMA26": analysis["ema_26"]
        },
        "entry_price": current_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "analysis_score": analysis["score"],
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "warning": "Signals are analytical estimates, not guaranteed profits."
      }
