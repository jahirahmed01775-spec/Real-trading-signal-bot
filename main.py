import os
import sqlite3
import secrets
import hashlib
from datetime import datetime, timezone

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="REAL TRADING SIGNAL BOT API",
    description="Forex, Crypto and Quotex Signal Analysis API",
    version="1.1.0"
)

DB = os.getenv("DATABASE_PATH", "signals.db")
ADMIN_SECRET = os.getenv("ADMIN_SECRET", "")

SUPPORTED_MARKETS = {"forex", "crypto", "quotex"}
SUPPORTED_TIMEFRAMES = {"1m", "5m", "15m", "30m", "1h", "4h"}


# DATABASE

def get_db():
    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with get_db() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS api_keys (
                key_hash TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1
            )
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS signal_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key_hash TEXT NOT NULL,
                market TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                signal TEXT NOT NULL,
                price REAL NOT NULL,
                score INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_signal_history_created
            ON signal_history(created_at)
        """)


init_db()


# SECURITY

def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def require_admin(secret: str | None):
    if not ADMIN_SECRET:
        raise HTTPException(
            status_code=503,
            detail="Admin access is not configured"
        )

    if not secret or not secrets.compare_digest(secret, ADMIN_SECRET):
        raise HTTPException(
            status_code=403,
            detail="Invalid admin secret"
        )


def verify_api_key(api_key: str | None) -> str:
    if not api_key:
        raise HTTPException(401, "API key required")

    key_hash = hash_key(api_key)

    with get_db() as con:
        row = con.execute(
            "SELECT active FROM api_keys WHERE key_hash = ?",
            (key_hash,)
        ).fetchone()

    if not row or row["active"] != 1:
        raise HTTPException(403, "Invalid or inactive API key")

    return key_hash


# REQUEST MODELS

class Candle(BaseModel):
    open: float | None = Field(default=None, gt=0)
    high: float | None = Field(default=None, gt=0)
    low: float | None = Field(default=None, gt=0)
    close: float = Field(gt=0)
    volume: float | None = Field(default=None, ge=0)


class SignalRequest(BaseModel):
    market: str
    symbol: str = Field(min_length=1, max_length=30)
    timeframe: str = "5m"
    candles: list[Candle]


class RevokeKeyRequest(BaseModel):
    api_key: str = Field(min_length=10)


# TECHNICAL INDICATORS

def ema_series(values: list[float], period: int):
    if len(values) < period:
        return []

    multiplier = 2 / (period + 1)
    current = sum(values[:period]) / period

    result = [None] * (period - 1)
    result.append(current)

    for price in values[period:]:
        current = (price - current) * multiplier + current
        result.append(current)

    return result


def calculate_rsi(values: list[float], period: int = 14):
    if len(values) <= period:
        return None

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    gains = [max(change, 0) for change in changes]
    losses = [max(-change, 0) for change in changes]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    for i in range(period, len(gains)):
        avg_gain = (
            avg_gain * (period - 1) + gains[i]
        ) / period

        avg_loss = (
            avg_loss * (period - 1) + losses[i]
        ) / period

    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0

    rs = avg_gain / avg_loss
    return round(100 - (100 / (1 + rs)), 2)


def calculate_macd(values: list[float]):
    fast = ema_series(values, 12)
    slow = ema_series(values, 26)

    if not fast or not slow:
        return None

    macd_values = []

    for fast_value, slow_value in zip(fast, slow):
        if fast_value is not None and slow_value is not None:
            macd_values.append(fast_value - slow_value)

    signal_values = ema_series(macd_values, 9)

    if not signal_values or signal_values[-1] is None:
        return None

    return {
        "macd": round(macd_values[-1], 8),
        "signal": round(signal_values[-1], 8),
        "histogram": round(
            macd_values[-1] - signal_values[-1], 8
        )
    }


def calculate_atr(candles: list[Candle], period: int = 14):
    if len(candles) < period + 1:
        return None

    if any(
        candle.high is None or candle.low is None
        for candle in candles
    ):
        return None

    true_ranges = []

    for index in range(1, len(candles)):
        current = candles[index]
        previous = candles[index - 1]

        true_range = max(
            current.high - current.low,
            abs(current.high - previous.close),
            abs(current.low - previous.close)
        )

        true_ranges.append(true_range)

    if len(true_ranges) < period:
        return None

    atr = sum(true_ranges[:period]) / period

    for value in true_ranges[period:]:
        atr = (atr * (period - 1) + value) / period

    return round(atr, 8)


# SIGNAL ENGINE

def calculate_signal(candles: list[Candle]):
    prices = [candle.close for candle in candles]

    if len(prices) < 35:
        raise HTTPException(
            status_code=400,
            detail="At least 35 candles are required"
        )

    ema12 = ema_series(prices, 12)[-1]
    ema26 = ema_series(prices, 26)[-1]

    rsi = calculate_rsi(prices)
    macd = calculate_macd(prices)

    if rsi is None or macd is None:
        raise HTTPException(
            status_code=400,
            detail="Not enough candle data"
        )

    current_price = prices[-1]
    score = 0

    if ema12 > ema26:
        score += 1
    else:
        score -= 1

    if current_price > ema12:
        score += 1
    elif current_price < ema12:
        score -= 1

    if macd["histogram"] > 0:
        score += 1
    elif macd["histogram"] < 0:
        score -= 1

    if rsi >= 55:
        score += 1
    elif rsi <= 45:
        score -= 1

    if score >= 3:
        action = "BUY"
    elif score <= -3:
        action = "SELL"
    else:
        action = "WAIT"

    atr = calculate_atr(candles)

    stop_loss = None
    take_profit = None

    if atr is not None and action == "BUY":
        stop_loss = round(current_price - atr * 1.5, 8)
        take_profit = round(current_price + atr * 3, 8)

    elif atr is not None and action == "SELL":
        stop_loss = round(current_price + atr * 1.5, 8)
        take_profit = round(current_price - atr * 3, 8)

    return {
        "signal": action,
        "score": score,
        "rsi": rsi,
        "ema12": round(ema12, 8),
        "ema26": round(ema26, 8),
        "macd": macd,
        "atr": atr,
        "entry_price": current_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit
    }


# MAIN ROUTES

@app.get("/")
def home():
    return {
        "name": "1X EXPERT AI",
        "version": "1.1.0",
        "status": "online",
        "message": "Signal Analysis API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "database": "connected"
    }


# ADMIN API KEY MANAGEMENT

@app.post("/admin/create-key")
def create_api_key(
    secret: str | None = Header(
        default=None,
        alias="X-Admin-Secret"
    )
):
    require_admin(secret)

    key = "1XAI_" + secrets.token_urlsafe(32)
    key_hash = hash_key(key)

    with get_db() as con:
        con.execute(
            """
            INSERT INTO api_keys
            (key_hash, created_at, active)
            VALUES (?, ?, 1)
            """,
            (
                key_hash,
                datetime.now(timezone.utc).isoformat()
            )
        )

    return {
        "success": True,
        "api_key": key,
        "message": "Save this key securely. It will not be shown again."
    }


@app.post("/admin/revoke-key")
def revoke_api_key(
    request: RevokeKeyRequest,
    secret: str | None = Header(
        default=None,
        alias="X-Admin-Secret"
    )
):
    require_admin(secret)

    key_hash = hash_key(request.api_key)

    with get_db() as con:
        cursor = con.execute(
            """
            UPDATE api_keys
            SET active = 0
            WHERE key_hash = ? AND active = 1
            """,
            (key_hash,)
        )

    if cursor.rowcount == 0:
        raise HTTPException(
            status_code=404,
            detail="Active API key not found"
        )

    return {
        "success": True,
        "message": "API key revoked"
    }


# SIGNAL API

@app.post("/v1/signal")
def get_signal(
    request: SignalRequest,
    x_api_key: str | None = Header(
        default=None,
        alias="X-API-Key"
    )
):
    key_hash = verify_api_key(x_api_key)

    market = request.market.lower().strip()
    symbol = request.symbol.upper().strip()
    timeframe = request.timeframe.lower().strip()

    if market not in SUPPORTED_MARKETS:
        raise HTTPException(
            status_code=400,
            detail="Market must be forex, crypto or quotex"
        )

    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported timeframe"
        )

    if len(request.candles) < 35:
        raise HTTPException(
            status_code=400,
            detail="At least 35 candles are required"
        )

    if len(request.candles) > 500:
        raise HTTPException(
            status_code=400,
            detail="Maximum 500 candles are allowed"
        )

    for candle in request.candles:
        if candle.high is not None and candle.low is not None:
            if candle.high < candle.low:
                raise HTTPException(
                    status_code=400,
                    detail="Candle high cannot be lower than low"
                )

        if candle.open is not None and candle.high is not None:
            if candle.high < candle.open:
                raise HTTPException(
                    status_code=400,
                    detail="Candle high cannot be lower than open"
                )

        if candle.open is not None and candle.low is not None:
            if candle.low > candle.open:
                raise HTTPException(
                    status_code=400,
                    detail="Candle low cannot be higher than open"
                )

    analysis = calculate_signal(request.candles)
    created_at = datetime.now(timezone.utc).isoformat()

    with get_db() as con:
        cursor = con.execute(
            """
            INSERT INTO signal_history
            (
                key_hash, market, symbol, timeframe,
                signal, price, score, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key_hash,
                market,
                symbol,
                timeframe,
                analysis["signal"],
                analysis["entry_price"],
                analysis["score"],
                created_at
            )
        )

        signal_id = cursor.lastrowid

    return {
        "success": True,
        "signal_id": signal_id,
        "platform": "1X EXPERT AI",
        "market": market,
        "symbol": symbol,
        "timeframe": timeframe,
        "signal": analysis["signal"],
        "entry_price": analysis["entry_price"],
        "stop_loss": analysis["stop_loss"],
        "take_profit": analysis["take_profit"],
        "analysis_score": analysis["score"],
        "indicators": {
            "RSI": analysis["rsi"],
            "EMA12": analysis["ema12"],
            "EMA26": analysis["ema26"],
            "MACD": analysis["macd"],
            "ATR": analysis["atr"]
        },
        "generated_at": created_at,
        "warning": (
            "Analytical estimates only. "
            "No profit or accuracy is guaranteed."
        )
    }


# SIGNAL HISTORY

@app.get("/v1/history")
def get_history(
    limit: int = 20,
    x_api_key: str | None = Header(
        default=None,
        alias="X-API-Key"
    )
):
    key_hash = verify_api_key(x_api_key)

    if limit < 1 or limit > 100:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 100"
        )

    with get_db() as con:
        rows = con.execute(
            """
            SELECT id, market, symbol, timeframe,
                   signal, price, score, created_at
            FROM signal_history
            WHERE key_hash = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (key_hash, limit)
        ).fetchall()

    return {
        "success": True,
        "count": len(rows),
        "history": [dict(row) for row in rows]
    }
