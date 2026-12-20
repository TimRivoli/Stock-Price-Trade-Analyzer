#12/8/26 (Selection 6.36 _CA, production 6.37): what the risk-off money holds.
#Backtests trade two synthetic total-return series in PricesDaily that go back to 1980; the live picks hold the ETFs that track them:
#  .UST7TR   7-year constant-maturity Treasury: a par bond bought at yesterday's FRED DGS7 yield, repriced at today's yield one
#            day shorter, plus a day's coupon (Swinkels 2019); 100 on 1980-01-02.            Live: IEF (iShares 7-10 Year Treasury)
#  .TBILLTR  3-month T-bill: yesterday's FRED DTB3 rate / 252 a trading day; 100 on 1980-01-02.   Live: BIL (SPDR 1-3 Month T-Bill)
#Trading days = .INX days in PricesDaily. Open = High = Low = Close = CloseRaw = the level, Volume 1e9, Constructed = 1. Yields are
#carried forward over FRED gaps and to the last .INX day; the whole series is rewritten each time, so a day FRED fills in late
#is corrected on the next run. Index-style names (leading '.') keep them out of the stock universe (sp_GetTickerList).
#The ETFs are registered in Tickers (names for the reports), kept out of the stock universe through LiquidityExclusions, and their
#prices are brought up to date. Daily refresh: PriceDatabaseUpdate.RefreshPricesWorkingSet -> UpdateRiskOffAssets.
#Overlay test and backtests: experiments/riskoff_bonds, docs/Research log Dec 7-8 2026.md section 5.
import datetime, io, json, urllib.parse, urllib.request
import numpy as np, pandas as pd
from sqlalchemy import text
from _classes.DataIO import PTADatabase, DataDownload
from _classes.Prices import PricingData
from _classes.Utility import GetLatestBDay, FormatDate, ReadConfig

BOND_SERIES, TBILL_SERIES = '.UST7TR', '.TBILLTR'	#Selection.RISK_OFF_BOND_TICKER / RISK_OFF_TBILL_TICKER
LIVE_CASH_ETFS = {BOND_SERIES: 'IEF', TBILL_SERIES: 'BIL'}	#synthetic series -> the ETF the live picks hold
BOND_MATURITY = 7
FRED_URL = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id={}'	#keyless CSV: refuses urllib (403) since 12/2026
FRED_API_URL = 'https://api.stlouisfed.org/fred/series/observations'	#12/19/26: official API, key in config.ini [fred] api_key
SERIES_START = '1980-01-02'
EXCLUSION_REASON = 'risk-off cash ETF (6.37), not a stock'

def FredSeries(seriesId: str, csvText: str = None) -> pd.Series:
	"""A FRED daily rate series in decimals (percent / 100), by date, gaps dropped. csvText: an already downloaded CSV."""
	if csvText is None:
		key = (ReadConfig('fred', 'api_key') or '').strip()
		if key:	#12/19/26: the API (the key is never printed: errors are re-raised without the URL)
			q = urllib.parse.urlencode({'series_id': seriesId, 'api_key': key, 'file_type': 'json', 'observation_start': SERIES_START})
			try: obs = json.loads(urllib.request.urlopen(f"{FRED_API_URL}?{q}", timeout=120).read().decode())['observations']
			except urllib.error.HTTPError as ex: raise RuntimeError(f"FRED API {seriesId}: HTTP {ex.code} {ex.reason}") from None
			except Exception as ex: raise RuntimeError(f"FRED API {seriesId}: {type(ex).__name__}") from None
			s = pd.Series(pd.to_numeric([o['value'] for o in obs], errors='coerce') / 100, index=pd.to_datetime([o['date'] for o in obs]))
			return s.sort_index().dropna()
		csvText = urllib.request.urlopen(FRED_URL.format(seriesId), timeout=60).read().decode()
	t = pd.read_csv(io.StringIO(csvText)); t.columns = ['Date', 'r']
	return pd.Series(pd.to_numeric(t.r, errors='coerce').values / 100, index=pd.to_datetime(t.Date)).sort_index().dropna()

def RiskOffSeriesReturns(days: pd.DatetimeIndex, y7: pd.Series, tb: pd.Series) -> dict:
	"""Daily returns of the two series on days from FRED DGS7 (y7) and DTB3 (tb) yields, carried forward."""
	def on_days(s): return s.reindex(days.union(s.index)).ffill().reindex(days)
	y7, tb = on_days(y7), on_days(tb)
	y0, y1 = y7.shift(1).to_numpy(), y7.to_numpy(); n = 2 * (BOND_MATURITY - 1 / 252)
	with np.errstate(invalid='ignore', divide='ignore'):
		price = np.where(np.abs(y1) > 1e-9, y0 / y1 * (1 - (1 + y1 / 2) ** -n) + (1 + y1 / 2) ** -n, 1.0)
	return {BOND_SERIES: pd.Series(price - 1 + y0 / 252, index=days).fillna(0), TBILL_SERIES: (tb.shift(1) / 252).fillna(0)}

def BuildRiskOffSeries(verbose: bool = True, y7: pd.Series = None, tb: pd.Series = None) -> str:
	"""Rewrites .UST7TR and .TBILLTR in PricesDaily from FRED (downloaded unless y7 / tb are given). Raises when FRED or the
	database fails; the existing rows stay (one transaction)."""
	if y7 is None: y7 = FredSeries('DGS7')
	if tb is None: tb = FredSeries('DTB3')
	db = PTADatabase(verbose=False)
	inx = db.DataFrameFromSQL("SELECT DISTINCT [Date] FROM PricesDaily WHERE Ticker = '.INX' AND [Date] >= :s ORDER BY [Date]", {'s': SERIES_START})
	if inx is None or len(inx) < 250: raise RuntimeError('BuildRiskOffSeries: no .INX days in PricesDaily')
	days = pd.DatetimeIndex(pd.to_datetime(inx.Date))
	R = RiskOffSeriesReturns(days, y7, tb)
	now = datetime.datetime.now().replace(second=0, microsecond=0)
	msg = []
	with db.engine.begin() as c:
		for tk, r in R.items():
			lvl = 100 * (1 + r).cumprod()
			c.execute(text("DELETE FROM PricesDaily WHERE Ticker = :t"), {'t': tk})
			rows = [{'t': tk, 'd': d.to_pydatetime(), 'p': round(float(v), 6), 'ts': now} for d, v in lvl.items()]
			c.execute(text("INSERT INTO PricesDaily (Ticker, [Date], [Open], [High], [Low], [Close], Volume, Constructed, TimeStamp, CloseRaw, VolumeRaw, Repaired) VALUES (:t, :d, :p, :p, :p, :p, 1000000000, 1, :ts, :p, 1000000000, 0)"), rows)
			msg.append(f"{tk} {len(rows)} days to {FormatDate(days[-1])}")
	fred_end = min(y7.index.max(), tb.index.max())
	out = '; '.join(msg) + f"; FRED to {FormatDate(fred_end)}"
	if verbose: print(f" BuildRiskOffSeries: {out}")
	return out

def EnsureLiveCashETFs(verbose: bool = True) -> str:
	"""IEF and BIL: a Tickers row (DownLoadTickerInfo), a LiquidityExclusions row (no stock-universe membership: GLD gets in by
	dollar volume, and these would too), and prices to the latest business day (full history the first time)."""
	db = PTADatabase(verbose=False)
	out = []
	for etf in LIVE_CASH_ETFS.values():
		db.ExecSQL("IF NOT EXISTS (SELECT 1 FROM LiquidityExclusions WHERE Ticker = :t) INSERT INTO LiquidityExclusions (Ticker, Reason, Added, KeptTicker) VALUES (:t, :r, GETDATE(), NULL)", {'t': etf, 'r': EXCLUSION_REASON})
		known = db.DataFrameFromSQL("SELECT CompanyName FROM Tickers WHERE Ticker = :t", {'t': etf})
		if known is None or known.empty or known.CompanyName.isna().all(): DataDownload().DownLoadTickerInfo(etf, verbose=verbose)
		n = db.DataFrameFromSQL("SELECT COUNT(*) n FROM PricesDaily WHERE Ticker = :t", {'t': etf})
		p = PricingData(etf)
		if n is None or int(n.n.iloc[0]) == 0: p.ReLoadHistory(verbose=verbose)	#first time: full history
		else: p.LoadHistory(requestedEndDate=GetLatestBDay(), verbose=verbose)	#downloads when behind
		z = db.DataFrameFromSQL("SELECT MAX([Date]) z FROM PricesDaily WHERE Ticker = :t", {'t': etf}).z.iloc[0]
		stale = z is None or pd.Timestamp(z) < pd.Timestamp(GetLatestBDay()) - pd.offsets.BDay(3)
		out.append(f"{etf} to {str(z)[:10] if z is not None else 'none'}" + (" (behind: download failed?)" if stale else ""))
	r = ', '.join(out)
	if verbose: print(f" EnsureLiveCashETFs: {r}")
	return r

def ExtendRiskOffFromETFs(verbose: bool = True) -> str:
	"""12/19/26 fallback when FRED fails (it began refusing urllib downloads with 403): extends .UST7TR / .TBILLTR past their last stored
	day to the last .INX day with the live ETF's daily Close returns (IEF ~ 7-year Treasuries, BIL ~ T-bills); days the ETF lacks carry
	the level flat. Stopgap only: the next successful BuildRiskOffSeries rewrites both series from FRED."""
	db = PTADatabase(verbose=False)
	now = datetime.datetime.now().replace(second=0, microsecond=0)
	msg = []
	for tk, etf in LIVE_CASH_ETFS.items():
		last = db.DataFrameFromSQL("SELECT TOP 1 [Date], [Close] FROM PricesDaily WHERE Ticker = :t ORDER BY [Date] DESC", {'t': tk})
		if last is None or last.empty: msg.append(f"{tk} missing (needs FRED)"); continue
		d0, lvl = pd.Timestamp(last.Date.iloc[0]), float(last.Close.iloc[0])
		days = db.DataFrameFromSQL("SELECT DISTINCT [Date] FROM PricesDaily WHERE Ticker = '.INX' AND [Date] > :d ORDER BY [Date]", {'d': d0})
		if days is None or days.empty: msg.append(f"{tk} current to {FormatDate(d0)}"); continue
		days = pd.DatetimeIndex(pd.to_datetime(days.Date))
		px = db.DataFrameFromSQL("SELECT [Date], [Close] FROM PricesDaily WHERE Ticker = :t AND [Date] >= :d ORDER BY [Date]", {'t': etf, 'd': d0 - pd.Timedelta(days=10)})
		px = pd.Series(px.Close.astype(float).values, index=pd.to_datetime(px.Date)) if px is not None and len(px) else pd.Series(dtype=float)
		r = px.reindex(px.index.union(days)).ffill().pct_change().reindex(days).fillna(0)
		lv = lvl * (1 + r).cumprod()
		rows = [{'t': tk, 'd': d.to_pydatetime(), 'p': round(float(v), 6), 'ts': now} for d, v in lv.items()]
		with db.engine.begin() as c:
			c.execute(text("INSERT INTO PricesDaily (Ticker, [Date], [Open], [High], [Low], [Close], Volume, Constructed, TimeStamp, CloseRaw, VolumeRaw, Repaired) VALUES (:t, :d, :p, :p, :p, :p, 1000000000, 1, :ts, :p, 1000000000, 0)"), rows)
		msg.append(f"{tk} +{len(rows)} days from {etf} to {FormatDate(days[-1])}")
	out = 'FRED unavailable, extended: ' + '; '.join(msg)
	if verbose: print(f" ExtendRiskOffFromETFs: {out}")
	return out

def UpdateRiskOffAssets() -> str:
	"""Daily refresh step: the ETFs, then the synthetic series (from FRED; extended from the ETFs when FRED fails)."""
	etfs = EnsureLiveCashETFs()
	try: return etfs + '; ' + BuildRiskOffSeries()
	except Exception as ex:
		print(f" BuildRiskOffSeries failed ({type(ex).__name__}: {ex}); extending from the ETFs")
		return etfs + '; ' + ExtendRiskOffFromETFs()
