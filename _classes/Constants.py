import pandas as pd
START_DATE_DEFAULT = pd.Timestamp('1980-01-01')
BASE_FIELD_LIST = ['Open','Close','High','Low','Volume']
REQUIRED_LOOKBACK = (365 * 5) + 30 #Calendar days, for when dates are trimmed this amount will be privetly held for calcuations
CASH_TICKER = '$CASH'
TRADING_MONTH = 21
TRADING_YEAR = 252
CALENDAR_YEAR = 365
ADAPTIVE_CONVEX_STATE_TABLE = 'MarketStates'
RATE_LIMITING_MAX_TURNOVER_PCT: float = 0.20
TRIM_PROFITS_UNIT_PCT = 0.1
BLOCK_REFRESHING_FOR_BACKTESTING = False
PRICE_CHUNK_YEARS = None	#12/13/26: backtest workers keep the picker's prices in chunks of this many years (PricingData.ConfigureChunks; 0 = whole range). #None = by the machine's memory: PRICE_CHUNK_RANGE years from PRICE_CHUNK_MEMORY_GB (PricingData.AutoChunkYears). Results don't depend on it
PRICE_CHUNK_RANGE = (2, 5)
PRICE_CHUNK_MEMORY_GB = (8, 24)
MARKET_STATE_TOPN_TICKER_COUNT = 250
