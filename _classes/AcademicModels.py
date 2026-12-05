#Academic reference portfolios (12/1/26): the current holdings of published, long-only strategies, for comparison with the
#Adaptive and Blended picks (rpt_AcademicPicks, rpt_AcademicOverlap). Reference only: nothing here trades or changes the models.
#Background and historical returns: docs/Equity Strategy Research.md.
#
#Universe: the month's 400 most liquid stocks over $5 (sp_GetTickerList point-in-time liquidity list with no momentum ranking and
#no risk pre-filter). The models' top-250 momentum universe is a subset, so every method picks from the same pool. The academic
#versions hold all NYSE/AMEX/NASDAQ stocks, value-weighted; these are equal-weighted within the liquid 400.
#Each method ranks only the stocks that have its data (strict testing); Pctl 100 = most attractive by that method.
#
#  MOM12_1     top 10% by 12-1 momentum: return from 12 months (252 trading days) to 1 month (21) ago. Jegadeesh and Titman (1993)
#  MOM_TREND   MOM12_1 while .INX closed the prior month above its 10-month average of month-end closes, otherwise all cash
#              ($CASH row). Faber (2007); the research doc's "Trend: momentum top 10% or T-bills"
#  HIGH52      top 10% by price / 52-week high. George and Hwang (2004)
#  LOWVOL      lowest 20% by 1-year volatility of daily returns. Ang, Hodrick, Xing and Zhang (2006); Baker, Bradley and Wurgler (2011)
#  VALUE_BP    top 30% by book / price: EDGAR equity / (shares outstanding x unadjusted price); negative equity excluded. Fama and French (1992)
#  PROFIT_GPA  top 30% by gross profit / assets, non-financials (EDGAR). Novy-Marx (2013)
import math
import numpy as np, pandas as pd
import _classes.Constants as CONSTANTS
from _classes.DataIO import PTADatabase

UNIVERSE_SIZE = 400
PRICE_MAX_STALE_DAYS = 15		#trading days a stock's last price may be behind .INX: the daily refresh only updates the working set, so the rest
								#of the universe is as fresh as the last full PriceDatabaseUpdate (or RefreshAcademicPrices). Older: not ranked
FUNDAMENTALS_MAX_AGE_DAYS = 548	#VALUE_BP / PROFIT_GPA: the latest filing's period must end within 18 months of the scoring day
METHODS = {	#method: (share of the ranked stocks held, description)
	'MOM12_1': (0.10, '12-1 momentum, top 10%'),
	'MOM_TREND': (0.10, '12-1 momentum top 10% while .INX is above its 10-month average, else cash'),
	'HIGH52': (0.10, 'price / 52-week high, top 10%'),
	'LOWVOL': (0.20, 'lowest 1-year volatility, 20%'),
	'VALUE_BP': (0.30, 'book / price, top 30%'),
	'PROFIT_GPA': (0.30, 'gross profit / assets, top 30% (non-financials)'),
}
_CREATE_TABLE = """IF OBJECT_ID('dbo.AcademicScores') IS NULL CREATE TABLE dbo.AcademicScores(
	[Date] date NOT NULL, Method varchar(20) NOT NULL, Ticker varchar(20) NOT NULL, Score float NULL, Pctl float NULL,
	Selected bit NOT NULL, Weight float NOT NULL, RankedCount int NOT NULL, LoadedAt datetime2(0) NOT NULL,
	MethodRank int NULL, Top5Any bit NULL,
	CONSTRAINT PK_AcademicScores PRIMARY KEY ([Date], Method, Ticker))"""
#12/1/26: MethodRank = rank within the method by Score (1 = most attractive, ties by ticker; NULL for MOM_TREND, which holds the
#MOM12_1 stocks or $CASH, and unscored rows); Top5Any = the stock is in some method's top 5 (same on all its rows that day).
#Stored so rpt_AcademicPicksTop5 doesn't rank in the view (that took ~105 s).
_ADD_RANK_COLUMNS = """IF COL_LENGTH('dbo.AcademicScores', 'MethodRank') IS NULL ALTER TABLE dbo.AcademicScores ADD MethodRank int NULL, Top5Any bit NULL"""
_FILL_RANKS = """;WITH r AS (SELECT [Date], Method, Ticker, ROW_NUMBER() OVER (PARTITION BY [Date], Method ORDER BY Score DESC, Ticker) AS rk
		FROM dbo.AcademicScores WHERE Method <> 'MOM_TREND' AND Ticker <> '$CASH' AND Score IS NOT NULL AND (@d IS NULL OR [Date] = @d))
	UPDATE a SET MethodRank = r.rk FROM dbo.AcademicScores a JOIN r ON r.[Date] = a.[Date] AND r.Method = a.Method AND r.Ticker = a.Ticker;
	UPDATE a SET Top5Any = CASE WHEN EXISTS (SELECT 1 FROM dbo.AcademicScores b WHERE b.[Date] = a.[Date] AND b.Ticker = a.Ticker AND b.MethodRank <= 5) THEN 1 ELSE 0 END
	FROM dbo.AcademicScores a WHERE (@d IS NULL OR a.[Date] = @d)"""

def AcademicUniverse(year: int, month: int) -> list:
	"""The month's UNIVERSE_SIZE most liquid stocks over $5 (point-in-time, no momentum ranking: TopN = the liquidity cut, risk
	thresholds no stock reaches), companies only: a ticker with neither an EDGAR filer mapping nor a company name is dropped
	(ETFs such as LQD, stray duplicates such as 'shop')."""
	db = PTADatabase()
	if not db.Open(): return []
	try:
		df = db.DataFrameFromSQL(f"EXEC sp_GetTickerList {int(year)}, {int(month)}, {UNIVERSE_SIZE}, 0, 1, 0, 0, 0, {UNIVERSE_SIZE}, 100000, 99, 9999, @PointInTime = 1")
		if df is None or not len(df): return []
		known = set(db.DataFrameFromSQL(f"SELECT DISTINCT Ticker FROM EdgarTickerMap WHERE DATEFROMPARTS({int(year)}, {int(month)}, 1) BETWEEN FromDate AND ToDate").Ticker)
		known |= set(db.DataFrameFromSQL("SELECT Ticker FROM Tickers WHERE CompanyName IS NOT NULL AND CompanyName <> ''").Ticker)
	finally:
		db.Close()
	return [t for t in df['Ticker'] if t in known]

def _select(scores: pd.Series, fraction: float, method: str) -> pd.DataFrame:
	"""Rows for one method: every stock with a score, its percentile (100 = best) and the top fraction selected, equal weight."""
	s = scores.dropna()
	if s.empty: return pd.DataFrame()
	n = max(1, math.ceil(fraction * len(s)))
	top = s.sort_values(ascending=False).index[:n]
	df = pd.DataFrame({'Ticker': s.index, 'Score': s.values})
	df['Pctl'] = (s.rank(pct=True) * 100).values
	df['Selected'] = df.Ticker.isin(top)
	df['Weight'] = np.where(df.Selected, 1.0 / n, 0.0)
	df['Method'], df['RankedCount'] = method, len(s)
	return df

def ComputeAcademicScores(asOf=None, verbose: bool = False) -> pd.DataFrame:
	"""Scores, percentiles and holdings of each method in METHODS on the last .INX trading day at or before asOf (default: latest)."""
	db = PTADatabase()
	if not db.Open(): return pd.DataFrame()
	try:
		asOf = pd.Timestamp(asOf) if asOf is not None else pd.Timestamp.today().normalize()
		day = db.DataFrameFromSQL("SELECT MAX([Date]) d FROM PricesDaily WHERE Ticker = '.INX' AND [Date] <= :d", {"d": asOf}).d[0]
		day = pd.Timestamp(day)
		tickers = AcademicUniverse(day.year, day.month) or AcademicUniverse((day - pd.DateOffset(months=1)).year, (day - pd.DateOffset(months=1)).month)
		if not tickers: return pd.DataFrame()
		start = day - pd.Timedelta(days=400)
		in_list = ",".join("'" + t.replace("'", "''") + "'" for t in tickers)
		px = db.DataFrameFromSQL(f"SELECT Ticker, [Date], [Close], CloseRaw FROM PricesDaily WHERE [Date] BETWEEN :s AND :d AND Ticker IN ({in_list})", {"s": start, "d": day})
		inx = db.DataFrameFromSQL("SELECT [Date], [Close] FROM PricesDaily WHERE Ticker = '.INX' AND [Date] BETWEEN :s AND :d ORDER BY [Date]", {"s": day - pd.Timedelta(days=430), "d": day})
		ym = db.DataFrameFromSQL("SELECT MAX([Year] * 100 + [Month]) m FROM EdgarFundamentalsMonthly WHERE [Year] * 100 + [Month] <= :m", {"m": day.year * 100 + day.month}).m[0]
		#12/1/26: each ticker's latest row from that month or the one before: the incremental EDGAR update extends only the
		#trading universe's ticker ranges into a new month, so a new month has rows for ~300 tickers (the prior month ~960)
		pym = (int(ym) // 100 - 1) * 100 + 12 if ym and int(ym) % 100 == 1 else (int(ym) - 1 if ym else 0)
		fund = db.DataFrameFromSQL(f"""SELECT Ticker, PeriodEnd, Equity, SharesOutstanding, GrossProfitToAssets, IsFinancial FROM (
			SELECT *, ROW_NUMBER() OVER (PARTITION BY Ticker ORDER BY [Year] DESC, [Month] DESC) AS rn FROM EdgarFundamentalsMonthly
			WHERE [Year] * 100 + [Month] IN ({int(ym)}, {pym})) x WHERE rn = 1""") if ym else pd.DataFrame()
		pe_rows = db.DataFrameFromSQL(f"SELECT Ticker, [Date], [Close], CloseRaw FROM PricesDaily WHERE [Date] BETWEEN :s AND :e AND Ticker IN ({in_list})", {"s": day - pd.Timedelta(days=FUNDAMENTALS_MAX_AGE_DAYS + 10), "e": day}) if len(fund) else pd.DataFrame(columns=['Ticker', 'Date', 'Close', 'CloseRaw'])
	finally:
		db.Close()
	pe_rows['Date'] = pd.to_datetime(pe_rows['Date'])
	pe_px = pe_rows.pivot_table(index='Date', columns='Ticker', values='CloseRaw').sort_index()
	pe_adj = pe_rows.pivot_table(index='Date', columns='Ticker', values='Close').sort_index()
	cal = pd.DatetimeIndex(pd.to_datetime(inx['Date']))
	cal = cal[cal >= day - pd.Timedelta(days=400)]
	close = px.pivot_table(index='Date', columns='Ticker', values='Close').reindex(cal)
	raw = px.pivot_table(index='Date', columns='Ticker', values='CloseRaw').reindex(cal)
	close.index = pd.to_datetime(close.index)
	daily = close.copy()	#unfilled, for volatility
	close = close.ffill(limit=PRICE_MAX_STALE_DAYS)	#stale stocks scored from their last price (the methods rebalance monthly)
	raw = raw.ffill(limit=PRICE_MAX_STALE_DAYS)
	last = close.iloc[-1]
	rows = []
	#price methods need a full year (253 trading days) and a price on the scoring day
	if len(close) >= 253:
		full = daily.iloc[-253:].notna().sum() >= 240 - PRICE_MAX_STALE_DAYS
		mom = (close.iloc[-22] / close.iloc[-253] - 1).where(full & last.notna())
		rows.append(_select(mom, METHODS['MOM12_1'][0], 'MOM12_1'))
		hi = (last / close.iloc[-252:].max()).where(full & last.notna())
		rows.append(_select(hi, METHODS['HIGH52'][0], 'HIGH52'))
		vol = np.log(daily.iloc[-253:]).diff().std() * math.sqrt(252)
		rows.append(_select(-vol.where(full & last.notna()), METHODS['LOWVOL'][0], 'LOWVOL'))
		#Faber: prior month-end close vs the average of the last 10 month-end closes (months before the scoring day's month)
		s = pd.Series(inx['Close'].values, index=pd.to_datetime(inx['Date']))
		me = s[s.index < pd.Timestamp(day.year, day.month, 1)].resample('ME').last().dropna()
		invested = len(me) >= 10 and me.iloc[-1] > me.iloc[-10:].mean()
		t = rows[0].copy()
		t['Method'] = 'MOM_TREND'
		if not invested:
			t['Selected'], t['Weight'] = False, 0.0
			t = pd.concat([t, pd.DataFrame([{'Ticker': CONSTANTS.CASH_TICKER, 'Score': None, 'Pctl': None, 'Selected': True, 'Weight': 1.0, 'Method': 'MOM_TREND', 'RankedCount': t.RankedCount.iloc[0]}])], ignore_index=True)
		rows.append(t)
		if verbose: print(f" AcademicScores {day.date()}: .INX prior month end {me.iloc[-1]:.0f} vs 10-month average {me.iloc[-10:].mean():.0f} -> MOM_TREND {'invested' if invested else 'cash'}")
	if len(fund):
		f = fund[fund.Ticker.isin(tickers) & (pd.to_datetime(fund.PeriodEnd) >= day - pd.Timedelta(days=FUNDAMENTALS_MAX_AGE_DAYS))].set_index('Ticker')	#no stale filings (20-F filers can carry a 2010 period)
		#book / price at the period end (equity / (shares x unadjusted price then)), moved by the adjusted price change since: a split
		#or spin-off after the filing (CTVA 10/2026: $78 -> $12) would otherwise leave the old book against the new price
		pe = pd.to_datetime(f.PeriodEnd)
		raw_pe = pd.Series({t: pe_px.loc[:d, t].dropna().iloc[-1] if t in pe_px and len(pe_px.loc[:d, t].dropna()) else np.nan for t, d in pe.items()}) if len(f) else pd.Series(dtype=float)
		adj_pe = pd.Series({t: pe_adj.loc[:d, t].dropna().iloc[-1] if t in pe_adj and len(pe_adj.loc[:d, t].dropna()) else np.nan for t, d in pe.items()}) if len(f) else pd.Series(dtype=float)
		adj_now = close.iloc[-1].reindex(f.index)
		bp = (f.Equity / (f.SharesOutstanding * raw_pe) * adj_pe / adj_now).where((f.Equity > 0) & (f.SharesOutstanding > 0) & (raw_pe > 0) & (adj_now > 0))
		rows.append(_select(bp, METHODS['VALUE_BP'][0], 'VALUE_BP'))
		gp = f.GrossProfitToAssets.where(f.IsFinancial == 0)
		rows.append(_select(gp, METHODS['PROFIT_GPA'][0], 'PROFIT_GPA'))
	result = pd.concat([r for r in rows if len(r)], ignore_index=True) if rows else pd.DataFrame()
	if len(result):
		result['Date'] = day.normalize()
		if verbose:
			for m, g in result.groupby('Method'):
				print(f"  {m:<11} ranked {g.RankedCount.iloc[0]:>3}, holds {int(g.Selected.sum()):>3}: {', '.join(g[g.Selected].sort_values('Pctl', ascending=False).Ticker.head(12))}")
	return result

def RefreshAcademicPrices(verbose: bool = True) -> int:
	"""Downloads the latest prices for the universe stocks whose PricesDaily rows stop before .INX's last day (the daily refresh
	only updates the working set). PricingData.LoadHistory does the download. Returns the number of stocks refreshed."""
	from _classes.Prices import PricingData
	db = PTADatabase()
	if not db.Open(): return 0
	try:
		day = pd.Timestamp(db.DataFrameFromSQL("SELECT MAX([Date]) d FROM PricesDaily WHERE Ticker = '.INX'").d[0])
		tickers = AcademicUniverse(day.year, day.month) or AcademicUniverse((day - pd.DateOffset(months=1)).year, (day - pd.DateOffset(months=1)).month)
		if not tickers: return 0
		in_list = ",".join("'" + t.replace("'", "''") + "'" for t in tickers)
		last = db.DataFrameFromSQL(f"SELECT Ticker, MAX([Date]) d FROM PricesDaily WHERE Ticker IN ({in_list}) GROUP BY Ticker")
	finally:
		db.Close()
	have = dict(zip(last.Ticker, pd.to_datetime(last.d)))
	stale = [t for t in tickers if have.get(t, pd.Timestamp.min) < day]
	if verbose: print(f" RefreshAcademicPrices: {len(stale)} of {len(tickers)} universe stocks behind {day.date()}")
	for t in stale:
		try: PricingData(t).LoadHistory(day - pd.Timedelta(days=30), day)
		except Exception as e: print(f" RefreshAcademicPrices: {t}: {e}")
	return len(stale)

def UpdateAcademicScores(asOf=None, refreshPrices: bool = False, verbose: bool = True) -> int:
	"""Writes ComputeAcademicScores to dbo.AcademicScores (replacing that day's rows; earlier days are kept as history), after
	bringing the universe's prices up to date if refreshPrices (a full download, ~120 stocks: off in the daily refresh). Returns the rows written."""
	if refreshPrices and asOf is None: RefreshAcademicPrices(verbose=verbose)
	df = ComputeAcademicScores(asOf, verbose=verbose)
	if df is None or df.empty:
		if verbose: print(" UpdateAcademicScores: nothing computed")
		return 0
	df = df[['Date', 'Method', 'Ticker', 'Score', 'Pctl', 'Selected', 'Weight', 'RankedCount']].copy()
	df['Selected'] = df.Selected.astype(int)
	df['LoadedAt'] = pd.Timestamp.now().floor('s')
	df = df.replace({np.nan: None})
	db = PTADatabase()
	if not db.Open(): return 0
	try:
		db.ExecSQL(_CREATE_TABLE)
		db.ExecSQL(_ADD_RANK_COLUMNS)
		db.ExecSQL("DELETE FROM dbo.AcademicScores WHERE [Date] = :d", {"d": df.Date.iloc[0]})
		db.DataFrameToSQL(df, tableName='AcademicScores', indexAsColumn=False, clearExistingData=False)
		db.ExecSQL("DECLARE @d date = :d; " + _FILL_RANKS, {"d": df.Date.iloc[0]})
	finally:
		db.Close()
	return len(df)
