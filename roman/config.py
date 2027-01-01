import os
def _num(name, default):
    """Empty or bad values (GitHub passes '' when a variable isn't set) fall back to the default."""
    try: return float(os.environ.get(name) or default)
    except ValueError: return float(default)
START_CASH = _num("ROMAN_START_CASH", 100000)  # set 100 for the $100 version
# US stock hours: '23x5' = Nasdaq/NYSE Arca overnight trading (live since Dec 6, 2026), 'regular' = 9:30am-4pm only
STOCK_HOURS = (os.environ.get("ROMAN_STOCK_HOURS") or "23x5").strip()
# phone alerts: 'quiet' = only if Roman dies (he never asks permission; chat answers when YOU ask), 'all' = also every buy and sell
NOTIFY = (os.environ.get("ROMAN_NOTIFY") or "quiet").strip()
POSITION_PCT = 0.10      # each trade uses at most 10% of equity
STOP_LOSS = 0.08         # old fixed fallback: only used if a trade has no planned levels (e.g. a trade saved by an old version)
TAKE_PROFIT = 0.16
MAX_HOLD_DAYS = 20
MAX_POSITIONS = 12       # more open trades at once, while theme and exposure caps still apply
FEE = 0.001              # 0.1% pretend trading cost
COOLDOWN_DAYS = 3        # after a stop loss, leave that stock alone this many days (no revenge buying)
BACKTEST_FLIPS = 2       # past-trade coin-flip trials that must ALL win
LIVE_FLIP = True         # coin flip before every real (paper) trade
MIN_PAST_TRADES = 30
MIN_DOLLAR_VOLUME = 5_000_000
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")  # free phone alerts via ntfy.app
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")  # optional, free tier
MIN_LEARN_SAMPLES = 30     # until Roman has seen this many finished trades he explores
MIN_LEARNED_SCORE = 0.45   # after that, reasons that mostly lose get vetoed
WHALE_Z = 3.0              # a day with dollar volume this many std-devs above normal = a whale
# --- the AI brain: free tiers run out, so Roman spreads calls over several providers and keys
DAILY_CAPS = {"gemini": 150, "groq": 100, "openrouter": 40, "mistral": 60, "xai": 50}  # calls/day he allows himself per provider
MAX_VERDICTS_PER_RUN = 3
MAX_VERDICTS_PER_DAY = 40
AI_VETO_CONFIDENCE = 0.7
LOW_LIFE = 0.5     # below 50% of starting money, Roman halves his trade size

# --- AI job routes: pin a provider and model for each production job, in fallback order
AI_PROVIDER_MODELS = {"gemini": "gemini-3.5-flash-lite", "groq": "openai/gpt-oss-120b",
                      "openrouter": "openrouter/free", "mistral": "mistral-small-latest", "xai": "grok-4-fast"}
AI_CHAT_ROUTE = [
    ("gemini", "gemini-3.8-flash"),
    ("groq", "openai/gpt-oss-120b"),
    ("mistral", "mistral-small-latest"),
    ("openrouter", "openrouter/free"),
    ("xai", "grok-4-fast"),
]
AI_JSON_ROUTE = [
    ("gemini", "gemini-3.5-flash-lite"),
    ("gemini", "gemini-3.8-flash"),
    ("groq", "openai/gpt-oss-120b"),
    ("mistral", "mistral-small-latest"),
    ("openrouter", "openrouter/free"),
    ("xai", "grok-4-fast"),
]
AI_JOB_ROUTES = {
    "chat": AI_CHAT_ROUTE,
    "verdict": AI_JSON_ROUTE,
    "lessons": AI_JSON_ROUTE,
    "ideas": AI_JSON_ROUTE,
    "discover_people": AI_JSON_ROUTE,
    "research_topics": AI_JSON_ROUTE,
    "proposals": AI_JSON_ROUTE,
}
AI_DEFAULT_ROUTE = AI_CHAT_ROUTE
AI_BAD_JSON_LIMIT = 2          # consecutive bad JSON replies from one provider/model before that pair rests
AI_BAD_JSON_REST_MINUTES = 30  # how long a provider/model pair rests after repeated bad JSON

# --- financial stability rules (the "weighted coin" and risk limits)
TAKE_PROB_MIN = 0.60      # a trade that passed every check is taken with at least this chance (heads)...
TAKE_PROB_MAX = 0.95      # ...and up to this chance when Roman's own track record says these reasons win
MAX_EXPOSURE = 0.75       # never more than 75% of the account invested at once
MAX_THEME_EXPOSURE = 0.25 # shared risk: at most 25% of the account in one sector or theme (linked trades count together)
MAX_THEME_RISK = 0.04     # shared risk: at most 4% of the account at risk (entry to stop) in one sector or theme
DAILY_LOSS_LIMIT = 0.03   # lose 3% in a New York day -> no new buys until tomorrow
DD_BRAKE = 0.90           # 10% below his peak -> half-size trades
TARGET_VOL = 0.30         # wild stocks (volatility above 30%/yr) get smaller bets
EXPLORE_HOUR_ET = 12      # no buy yet today by noon New York time -> take the best safe small trade
EXPLORE_SIZE = 0.5        # that trade is half size
TRADES_KEPT = 300         # recent trades kept in full; lifetime totals are kept forever

# --- price safety: no buy or sell on old quotes; repeated price failures pause a symbol or source
MAX_PRICE_AGE_MINUTES = 30  # a quote older than this cannot be used to buy or sell
DATA_FAIL_LIMIT = 3         # consecutive failures before a pause
DATA_PAUSE_MINUTES = 60     # how long a failing symbol or data source rests
DATA_BREAKER_FAILURES = 6      # price fetches in a row that all fail before new trades pause
DATA_BREAKER_PAUSE_MINUTES = 60  # new trades pause at least this long, and never before failing sources resume
DATA_BREAKER_HISTORY_KEPT = 5     # recent circuit breaker outages shown on the dashboard
ALERT_LOG_KEPT = 25               # recent alert delivery records kept for the dashboard
MISSING_SYMBOL_RECHECK_HOURS = 24  # re-check a ticker that returned "not found" after this many hours
PRICE_HISTORY_KEEP = 140       # daily price bars saved per ticker (enough for 120-130 day live checks)

# --- stop loss and take profit, planned for EVERY trade (see exits.py)
# The stop sits a number of "typical daily moves" (the stock's own average daily swing over the last 14 days) below the entry,
# so a calm stock gets a tight stop and a wild coin gets room to breathe. The target is the risk times rr (rr 2 = aim to win twice what you risk).
# sl_min / sl_max keep the stop sensible. be_r: once the trade is up that many times its risk, the stop moves up to break-even
# (None = never; crypto whips around too much for that, so it keeps its original stop).
EXIT_PROFILES = {
    "stock":  {"sl_dm": 3.5, "rr": 2.0, "sl_min": 0.03,  "sl_max": 0.12, "be_r": 1.0, "trail_dm": 2.0},
    "crypto": {"sl_dm": 4.0, "rr": 1.8, "sl_min": 0.06,  "sl_max": 0.18, "be_r": None, "trail_dm": 2.5},
    "future": {"sl_dm": 3.0, "rr": 2.0, "sl_min": 0.015, "sl_max": 0.08, "be_r": 1.0, "trail_dm": 2.0},
}
DM_DAYS = 14               # how many days make up the "typical daily move"
EXPLORE_SL_SCALE = 0.85    # daily no-coin-flip trades have less research behind them: tighter stop...
EXPLORE_RR = 1.5           # ...and a nearer target (take the money sooner)
CONVICTION_SCORE = 0.60    # a trade whose reasons have won this often for Roman (or with a whale buying) gets...
CONVICTION_RR_BONUS = 0.5  # ...a target this much further away (let the good ones run)
TRAIL_BEFORE_TARGET_R = 0.5  # trailing stop starts this many R before the target, so a reversal still keeps profit
