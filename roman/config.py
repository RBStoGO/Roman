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
STOP_LOSS = 0.08
TAKE_PROFIT = 0.16
MAX_HOLD_DAYS = 20
MAX_POSITIONS = 8
FEE = 0.001              # 0.1% pretend trading cost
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
DAILY_CAPS = {"gemini": 150, "groq": 400, "openrouter": 40, "mistral": 60, "xai": 50}  # calls/day he allows himself per provider
MAX_VERDICTS_PER_RUN = 3
MAX_VERDICTS_PER_DAY = 40
AI_VETO_CONFIDENCE = 0.7
LOW_LIFE = 0.5     # below 50% of starting money, Roman halves his trade size
