import sys, time, datetime, os, shutil, pandas as pd
import _classes.Constants as CONSTANTS
from multiprocessing.dummy import Pool as ThreadPool
from datetime import datetime, timedelta
from _classes.DataIO import PTADatabase, DataDownload
from _classes.Prices import PricingData
from _classes.Trading import TradingModel, TradeModelParams, ExtensiveTesting, UpdateTradeModelComparisonsFromDailyValue
from _classes.Selection import StockPicker, StoredPicksPlan, UpdateLivePicks
from _classes.TickerLists import TickerLists
from _classes.AcademicModels import UpdateAcademicScores
from _classes.RiskOffAssets import UpdateRiskOffAssets
from _classes.Utility import *

FORCE_INCLUDE_TICKERS = ['GOOGL','TER','JNJ','TECK','TWST','LRCX','CF','FANG','GLW','DLTR','NEM','PWR','THC','DDOG','SII','WPM','AAPL','RCL','HWM','VTR','TEAM','VRT','NVDA','SNOW','CORT','DYN','TPR','MSFT','AVGO','PLTR','CRK','CEG','STX','MRK','PR','WDC','VIAV','MRNA','TXG','SNDK','MU','RNG','DELL','LITE','SN','CAKE','AMD','CBRL','FRO','UMC','HPE','HYMC','OKTA','OSCR','ANF','VLO','MPC','APA','PSX','DINO','ATI','OGN','EAT','PBF','MRVL','VICR','FROG','HAE','OVV','DK','NTAP','AMAT','SU','INTC','HST','FTI','LLY','XOM','CVX','TRV','FSLY','GEV','WMT','WMG','DUK','MCD','NEE','PEP','COST','GKOS','ANT','IEF','BIL']	#12/9/26: + ANT (new listing) and the risk-off cash ETFs IEF / BIL

_LOG_TABLE_SQL = """IF OBJECT_ID('dbo.DataUpdateLog') IS NULL CREATE TABLE dbo.DataUpdateLog(
	LogID int IDENTITY(1,1) CONSTRAINT PK_DataUpdateLog PRIMARY KEY, Task varchar(40) NOT NULL, StartedAt datetime2(0) NOT NULL,
	FinishedAt datetime2(0) NULL, Status varchar(10) NOT NULL, Detail nvarchar(400) NULL, Machine varchar(40) NULL)"""
EDGAR_FULL_RELEASES = ((1, 15), (4, 15), (7, 15), (10, 15))	#about when each quarter's Financial Statement Data Set is out: the full reload is due after
EDGAR_INCREMENTAL_WARN_DAYS = 3	#warn when the incremental EDGAR update hasn't succeeded for this many days

def RunLogged(task: str, fn, *args, **kwargs):
	import socket, traceback
	started, status, detail, result = pd.Timestamp.now().floor('s'), 'ok', None, None
	try:
		result = fn(*args, **kwargs)
		if result is not None and not isinstance(result, pd.DataFrame): detail = str(result)[:400]
	except Exception as e:
		status, detail = 'failed', f"{type(e).__name__}: {e}"[:400]
		print(f" {task} failed: {detail}")
		traceback.print_exc()
	db = PTADatabase(verbose=False)
	if db.Open():
		try:
			db.ExecSQL(_LOG_TABLE_SQL)
			db.ExecSQL("INSERT INTO dbo.DataUpdateLog (Task, StartedAt, FinishedAt, Status, Detail, Machine) VALUES (:t, :s, :f, :st, :d, :m)",
				{"t": task, "s": started, "f": pd.Timestamp.now().floor('s'), "st": status, "d": detail, "m": socket.gethostname()[:40]})
		finally:
			db.Close()
	return result

def LastSuccess(task: str):
	#Last successful run of task in dbo.DataUpdateLog (FinishedAt), or None.
	db = PTADatabase(verbose=False)
	if not db.Open(): return None
	try:
		db.ExecSQL(_LOG_TABLE_SQL)
		v = db.DataFrameFromSQL("SELECT MAX(FinishedAt) d FROM dbo.DataUpdateLog WHERE Task = :t AND Status = 'ok'", {"t": task}).d[0]
	finally:
		db.Close()
	return pd.Timestamp(v) if v is not None and not pd.isna(v) else None

def EdgarStatusCheck():
	today = pd.Timestamp.today().normalize()
	last_full = LastSuccess('EdgarFull')
	if last_full is None:
		db = PTADatabase(verbose=False)
		if db.Open():
			try: last_full = pd.Timestamp(db.DataFrameFromSQL("SELECT MAX(LoadedAt) d FROM EdgarTickerMap WHERE Method <> 'current ticker' OR Note IS NULL OR Note <> 'update()'").d[0])
			except Exception: last_full = None
			finally: db.Close()
	releases = [pd.Timestamp(y, m, d) for y in (today.year - 1, today.year) for m, d in EDGAR_FULL_RELEASES]
	latest_release = max(r for r in releases if r <= today)
	if last_full is None or last_full < latest_release:
		print(f" EDGAR: full reload due (last {FormatDate(last_full) if last_full is not None else 'never'}; quarterly data set out ~{FormatDate(latest_release)}): python PriceDatabaseUpdate.py 3")
	last_inc = LastSuccess('EdgarIncremental')
	if last_inc is not None and (today - last_inc.normalize()).days >= EDGAR_INCREMENTAL_WARN_DAYS:
		print(f" EDGAR: the incremental update last succeeded {FormatDate(last_inc)}: see rpt_DataUpdateStatus")

def PopulateDatabaseTickers():
	csvFile = 'database/tickerlist.csv'
	if os.path.isfile(csvFile):
		db = PTADatabase()
		if db.Open():
			count = db.ScalarListFromSQL("SELECT COUNT(*) AS Cnt FROM Tickers")[0]
			if count < 25:
				db.ExecSQL("DELETE FROM Tickers")
				df = pd.read_csv(csvFile)
				db.DataFrameToSQL(df, "Tickers")
		db.Close()
	dd = DataDownload()
	for ticker in TickerLists.SP500_2022():
		TickerFullRefresh(ticker)
		dd.DownLoadTickerInfo(ticker)
		dd.DownloadTickerFinancials(ticker)
	for ticker in TickerLists.BigList2021():
		TickerFullRefresh(ticker)
		dd.DownLoadTickerInfo(ticker)
		dd.DownloadTickerFinancials(ticker)

def DownloadAllTickerInfo():
	# For all Tickers, updates missing About and financial info
	db = PTADatabase()
	dd = DataDownload()
	if db.Open():
		df = db.DataFrameFromSQL("SELECT Ticker, Exchange FROM Tickers WHERE Delisted <> 1 AND (CompanyName IS NULL OR FinancialsLastUpdated IS NULL or Industry is null)")
		for _, row in df.iterrows():
			dd.DownLoadTickerInfo(row.Ticker)
			dd.DownloadTickerFinancials(row.Ticker)
		db.Close()
		
def DownloadAllFinancials():
	db = PTADatabase()
	dd = DataDownload()
	if db.Open():
		df = db.DataFrameFromSQL("SELECT Ticker, Exchange FROM Tickers WHERE Delisted <> 1 AND (FinancialsLastUpdated IS NULL or DateDiff(d, FinancialsLastUpdated, GetDate()) > 90)")
		for _, row in df.iterrows():
			dd.DownLoadTickerInfo(row.Ticker)
			dd.DownloadTickerFinancials(row.Ticker)
		db.Close()
		
def DownloadDaily(tickerList: list):
	# Download daily prices for each ticker using yesterday's date
	print(' DownloadDaily: Downloading daily prices for ' + str(len(tickerList)) + ' tickers')
	yesterday = GetLatestBDay()
	tickersUpdated = []
	for ticker in tickerList:
		p = PricingData(ticker)
		if p.LoadHistory(requestedEndDate=yesterday):
			tickersUpdated.append(ticker)
	print(" DownloadDaily: Requested: " + str(len(tickerList)) + " Completed: " + str(len(tickersUpdated)))

def TickerDataRefresh(Daily: bool = True):
	# Update price history for missing data in the past 30 days
	tickerList = []
	db = PTADatabase()
	if db.Open():
		sql = "SELECT Ticker, Exchange FROM rpt_TickerRefreshMonthly"
		if Daily: sql = "SELECT Ticker, Exchange FROM rpt_TickerRefreshDaily"
		df = db.DataFrameFromSQL(sql)
		tickerList = df["Ticker"].tolist()
		db.Close()
		DownloadDaily(tickerList)

def UpdateAllActivePrices():
	latest = ToTimestamp(GetLatestBDay())
	tickers = []
	db = PTADatabase()
	if db.Open():
		df = db.DataFrameFromSQL("""SELECT t.Ticker FROM Tickers t
			LEFT JOIN (SELECT Ticker, MAX([Date]) AS LastDate FROM PricesDaily GROUP BY Ticker) p ON p.Ticker = t.Ticker
			WHERE ISNULL(t.Delisted, 0) = 0 AND (p.LastDate IS NULL OR p.LastDate < :d)
			ORDER BY t.Ticker""", {"d": latest})
		tickers = df['Ticker'].tolist()
		db.Close()
	print(f" UpdateAllActivePrices: {len(tickers)} active tickers behind {FormatDate(latest)}")
	if not tickers: return f"0 behind {FormatDate(latest)}"
	left = pd.DataFrame(columns=['Ticker'])
	DownloadDaily(tickers)
	db = PTADatabase()
	if db.Open():
		in_list = ",".join("'" + t.replace("'", "''") + "'" for t in tickers)
		left = db.DataFrameFromSQL(f"SELECT Ticker FROM (SELECT Ticker, MAX([Date]) AS LastDate FROM PricesDaily WHERE Ticker IN ({in_list}) GROUP BY Ticker) x WHERE LastDate < :d", {"d": latest})
		db.Close()
		print(f" UpdateAllActivePrices: still behind {len(left)} (no data from the source, or not trading): {', '.join(left.Ticker.head(30))}{' ...' if len(left) > 30 else ''}")
	return f"{len(tickers)} behind {FormatDate(latest)}, {len(left)} still behind after the download"

MONTH_START_CANDIDATES = 600	#sp_GetTickerList's point-in-time list ranks the top 400 by prior-month dollar volume: margin for the price checks

def EnsureMonthUniverseRows():
	d = ToTimestamp(GetLatestBDay())
	pm = d - pd.DateOffset(months=1)
	tickers = []
	db = PTADatabase(verbose=False)
	if db.Open():
		df = db.DataFrameFromSQL(f"""SELECT c.Ticker FROM (
				SELECT TOP {MONTH_START_CANDIDATES} h.Ticker FROM TickerHistoricalQualityFactors h
				INNER JOIN Tickers t ON t.Ticker = h.Ticker AND ISNULL(t.Delisted, 0) = 0
				WHERE h.[Year] = :py AND h.[Month] = :pm AND h.PriceMonthEnd > 0 AND h.Ticker NOT LIKE '.%'
				ORDER BY h.AverageDailyDollarVolume DESC) c
			WHERE NOT EXISTS (SELECT 1 FROM TickerHistoricalQualityFactors x WHERE x.Ticker = c.Ticker AND x.[Year] = :y AND x.[Month] = :m)""",
			{"py": pm.year, "pm": pm.month, "y": d.year, "m": d.month})
		tickers = df['Ticker'].tolist() if df is not None else []
		db.Close()
	if not tickers: return 0
	print(f" EnsureMonthUniverseRows: {len(tickers)} of last month's top {MONTH_START_CANDIDATES} have no {d.year}-{d.month:02d} row; downloading their prices")
	DownloadDaily(tickers)
	return len(tickers)

def TickerFullRefresh(ticker:str):
	p = PricingData(ticker)
	current_date = GetLatestBDay() 
	recentDate = current_date - pd.offsets.BDay(5)
	if p.ReLoadHistory(verbose=True):
		if p.historyEndDate >= recentDate:
			print(' TickerFullRefresh: Prices updated for ' + ticker)

def TickersFullRefresh():
	print(" TickeFullRefresh refreshing price data from all in rpt_TickerRefreshFullNeeded...")
	tickerCount = 0
	failureCount = 0
	maxStockCount = 150  # 499
	maxFailures = 75
	db = PTADatabase()
	current_date = GetLatestBDay()
	recentDate = current_date - pd.offsets.BDay(5)
	startDate = current_date - pd.DateOffset(years=3)
	if db.Open():
		df = db.DataFrameFromSQL(f"SELECT TOP {maxStockCount} Ticker, Exchange FROM rpt_TickerRefreshFullNeeded")
		for _, row in df.iterrows():
			if failureCount >= maxFailures:
				print(' TickersFullRefresh: Too many errors... exiting.')
				break
			ticker = row.Ticker
			tickerCount += 1
			p = PricingData(ticker)
			if p.LoadHistory(requestedEndDate=current_date):
				if p.historyEndDate >= recentDate:
					print(' TickersFullRefresh: Prices updated for ' + ticker)
					p.LoadTickerFromCSVToSQL()
				else:
					print(' TickersFullRefresh: Failed to download prices for ' + ticker)
					failureCount += 1
			else:
				print(' TickersFullRefresh: Failed to load history or download prices for ' + ticker)
				failureCount += 1
		db.ExecSQL("EXEC sp_UpdateEverything")  # requires NOCOUNT ON
		db.Close()
	print(" TickersFullRefresh: TotalStocks: " + str(tickerCount) + " Failures: " + str(failureCount))
	return tickerCount >= maxStockCount or failureCount >= maxFailures

def Update_TradeModel_Trade_Analysis_Ticker(ticker: str):
	#print("Checking: ", ticker)
	p = PricingData(ticker)
	db = PTADatabase()
	if not p.LoadHistory(): return
	if not db.Open(): return
	p.CalculateStats()
	prices = p.historicalPrices.copy()
	prices = prices.sort_index()
	# --- Precompute rolling stats ---
	prices["Return"] = prices["Close"].pct_change()
	prices["Vol20"] = prices["Return"].rolling(20).std() * (252 ** 0.5)
	prices["Vol60"] = prices["Return"].rolling(60).std() * (252 ** 0.5)
	prices["MA200"] = prices["Close"].rolling(200).mean()
	prices["Distance200DMA"] = prices["Close"] / prices["MA200"] - 1
	entry_dates = db.ScalarListFromSQL(f"SELECT EntryDate FROM TradeModel_Trade_Analysis WHERE Entry_DamageScore IS NULL AND Ticker='{ticker}'")
	for ed in entry_dates:
		ed = ToTimestamp(ed)
		sn = p.GetPriceSnapshot(forDate=ed)
		#assert(sn is not None)
		if sn is None: 	continue
		#assert(ed in prices.index)
		if ed not in prices.index: continue
		row = prices.loc[ed]
		sql = "UPDATE TradeModel_Trade_Analysis SET Entry_PC_1Year=:PC_1Year, Entry_PC_6Month=:PC_6Month, Entry_PC_1Month=:PC_1Month, Entry_PC_1Month3WeekEMA=:PC_1Month3WeekEMA, Entry_20DayVol=:Vol20,Entry_60DayVol=:Vol60, Entry_Distance_200DMA=:Dist200 WHERE Ticker=:Ticker AND EntryDate=:EntryDate "
		params = {
			"PC_1Year": sn.PC_1Year,
			"PC_6Month": sn.PC_6Month,
			"PC_1Month": sn.PC_1Month,
			"PC_1Month3WeekEMA": sn.PC_1Month3WeekEMA,
			"Vol20": float(row["Vol20"]) if not pd.isna(row["Vol20"]) else None,
			"Vol60": float(row["Vol60"]) if not pd.isna(row["Vol60"]) else None,
			"Dist200": float(row["Distance200DMA"]) if not pd.isna(row["Distance200DMA"]) else None,
			"Ticker": ticker,
			"EntryDate": ed
		}
		db.ExecSQL(sql, params)
		sql = "UPDATE TradeModel_Trade_Analysis SET Entry_DamageScore=:DamageScore, Entry_PC_10Day5DayEMA=:PC_10Day5DayEMA, Entry_PC_9Month=:PC_9Month, Entry_JumpRatio=:JumpRatio, Entry_PathologyScore=:PathologyScore, Entry_LossStd_1Year=:LossStd_1Year, Entry_LossSkew_1Year=:LossSkew_1Year,Entry_MaxLoss_1Year=:MaxLoss_1Year,Entry_LogDrawdown=:LogDrawdown WHERE Ticker=:Ticker AND EntryDate=:EntryDate "
		params = {
			"DamageScore": sn.DamageScore,
			"PC_10Day5DayEMA": sn.PC_10Day5DayEMA,
			"PC_9Month": sn.PC_9Month,
			"JumpRatio": sn.JumpRatio,
			"PathologyScore": sn.PathologyScore,
			"LossStd_1Year": sn.LossStd_1Year,
			"LossSkew_1Year": sn.LossSkew_1Year,
			"MaxLoss_1Year": sn.MaxLoss_1Year,
			"LogDrawdown": sn.LogDrawdown,
			"Ticker": ticker,
			"EntryDate": ed
		}
		db.ExecSQL(sql, params)

	exit_dates = db.ScalarListFromSQL(f"SELECT ExitDate FROM TradeModel_Trade_Analysis WHERE Exit_PC_10Day5DayEMA IS NULL AND Ticker='{ticker}'")
	for xd in exit_dates:
		xd = ToTimestamp(xd)
		sn = p.GetPriceSnapshot(forDate=xd)
		if sn is None: continue
		sql = "UPDATE TradeModel_Trade_Analysis SET Exit_PC_10Day5DayEMA=:PC_10Day5DayEMA, Exit_PC_1Month=:PC_1Month, Exit_PC_1Month3WeekEMA=:PC_1Month3WeekEMA WHERE Ticker=:Ticker AND ExitDate=:ExitDate "
		params = {
			"PC_10Day5DayEMA": sn.PC_10Day5DayEMA,
			"PC_1Month": sn.PC_1Month,
			"PC_1Month3WeekEMA": sn.PC_1Month3WeekEMA,
			"Ticker": ticker,
			"ExitDate": xd
		}
		db.ExecSQL(sql, params)
	trades = db.DataFrameFromSQL(f"SELECT EntryDate, ExitDate, EntryPrice FROM TradeModel_Trade_Analysis WHERE Ticker='{ticker}' AND MaxFavorableExcursion IS NULL ")
	for _, trade in trades.iterrows():
		entry_date = ToTimestamp(trade["EntryDate"])
		exit_date =  ToTimestamp(trade["ExitDate"])
		entry_price = trade["EntryPrice"]
		if entry_date not in prices.index or exit_date not in prices.index:
			continue
		trade_slice = prices.loc[entry_date:exit_date].copy()
		if trade_slice.empty:
			continue
		trade_slice["ReturnFromEntry"] = trade_slice["Close"] / entry_price - 1
		# MFE = max favorable move
		mfe = trade_slice["ReturnFromEntry"].max()
		# MAE = max adverse move
		mae = trade_slice["ReturnFromEntry"].min()
		# Max drawdown during trade
		trade_slice["RollingPeak"] = trade_slice["Close"].cummax()
		trade_slice["Drawdown"] = trade_slice["Close"] / trade_slice["RollingPeak"] - 1
		max_dd = trade_slice["Drawdown"].min()
		sql = "UPDATE TradeModel_Trade_Analysis SET MaxFavorableExcursion=:MFE, MaxAdverseExcursion=:MAE, MaxDrawdownDuringTrade=:MaxDD WHERE Ticker=:Ticker AND EntryDate=:EntryDate"
		params = {
			"MFE": float(mfe),
			"MAE": float(mae),
			"MaxDD": float(max_dd),
			"Ticker": ticker,
			"EntryDate": entry_date
		}
		db.ExecSQL(sql, params)
	print(f"Completed Ticker: {ticker}")
	db.Close()

def Update_TradeModel_Trade_Analysis():
	multi_thread = True
	db = PTADatabase()
	if db.Open():
		tickers = db.ScalarListFromSQL("SELECT TOP 1000 Ticker FROM TradeModel_Trade_Analysis WHERE Entry_DamageScore IS NULL Or Exit_PC_10Day5DayEMA is null GROUP BY Ticker ORDER BY COUNT(*) DESC")
		db.Close() # Close main connection so threads can use the pool freely
		if multi_thread: 
			pool = ThreadPool(6) 
			pool.map(Update_TradeModel_Trade_Analysis_Ticker, tickers)       
			pool.close()
			pool.join()
		else:
			for ticker in tickers: 
				Update_TradeModel_Trade_Analysis_Ticker(ticker)

def UpdateHQFDamageFactors(full:bool=False, verbose:bool=True, tickers:list=None):
	saved = CONSTANTS.BLOCK_REFRESHING_FOR_BACKTESTING
	CONSTANTS.BLOCK_REFRESHING_FOR_BACKTESTING = True	#history is read as stored, never refreshed/saved from Yahoo
	db = PTADatabase(verbose=False)
	if not db.Open(): return
	where = "1=1" if full else ("DamageAsOf IS NULL OR ([Year] = YEAR(GETDATE()) AND [Month] = MONTH(GETDATE()) "
		"AND DamageAsOf < DATEADD(day, -5, DATEFROMPARTS(YEAR(GETDATE()), MONTH(GETDATE()), 1)))")
	need = db.DataFrameFromSQL(f"SELECT Ticker, [Year], [Month] FROM TickerHistoricalQualityFactors WHERE ({where})")
	if tickers is not None and need is not None: need = need[need['Ticker'].isin(tickers)]	#tickers: limit to these (testing / single-ticker repair)
	db.Close()
	if need is None or need.empty:
		CONSTANTS.BLOCK_REFRESHING_FOR_BACKTESTING = saved
		if verbose: print(" UpdateHQFDamageFactors: nothing to update")
		return
	byTicker = {t: g for t, g in need.groupby('Ticker')}
	tickers = sorted(byTicker)
	if verbose: print(f" UpdateHQFDamageFactors: {len(need)} rows for {len(tickers)} tickers")
	start = time.time()
	written = 0
	for i in range(0, len(tickers), 150):
		chunk = tickers[i:i+150]
		pre = PricingData.BatchLoadHistory(chunk, None, None, db)
		out = []
		for ticker in chunk:
			g = byTicker[ticker]
			monthStart = pd.to_datetime(dict(year=g['Year'], month=g['Month'], day=1)).values
			h = None
			if ticker in pre:
				p = PricingData(ticker, useDatabase=True, database=db)
				if p.LoadHistory(preloadedDf=pre[ticker]) and p.CalculateStats(fullStats=False): h = p.historicalPrices
			if h is None or h.empty:
				pos = np.zeros(len(g), dtype=int)
			else:
				pos = np.searchsorted(h.index.values, monthStart, side='left')	#rows before pos are strictly before the month
			for k, (y, m) in enumerate(zip(g['Year'], g['Month'])):
				if pos[k] == 0:
					out.append((ticker, int(y), int(m), None, None, None, None, pd.Timestamp(monthStart[k]).date()))
				else:
					r = h.iloc[pos[k] - 1]
					vals = [None if pd.isna(r[c]) else float(r[c]) for c in ('LogDrawdown', 'JumpRatio', 'PathologyScore', 'DamageScore')]
					out.append((ticker, int(y), int(m), *vals, h.index[pos[k] - 1].date()))
		df = pd.DataFrame(out, columns=['Ticker', 'Year', 'Month', 'LogDrawdown5Year', 'JumpRatio', 'PathologyScore', 'DamageScore', 'DamageAsOf'])
		if db.Open():
			db.DataFrameToSQL(df, 'HQF_DamageStaging', clearExistingData=True)
			db.ExecSQL("UPDATE h SET LogDrawdown5Year = s.LogDrawdown5Year, JumpRatio = s.JumpRatio, PathologyScore = s.PathologyScore, "
				"DamageScore = s.DamageScore, DamageAsOf = s.DamageAsOf FROM dbo.TickerHistoricalQualityFactors h "
				"JOIN dbo.HQF_DamageStaging s ON s.Ticker = h.Ticker AND s.[Year] = h.[Year] AND s.[Month] = h.[Month]")
			db.ExecSQL("DELETE FROM dbo.HQF_DamageStaging")
			db.Close()
			written += len(df)
		if verbose: print(f"  {min(i+150, len(tickers))}/{len(tickers)} tickers, {written} rows, {time.time()-start:.0f}s", flush=True)
	CONSTANTS.BLOCK_REFRESHING_FOR_BACKTESTING = saved

def _load_edgar():
	import importlib.util
	spec = importlib.util.spec_from_file_location('load_edgar', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataloader', 'load_edgar.py'))
	m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
	return m

def UpdateEdgarFundamentals(full: bool = False):
	le = _load_edgar()
	if full:
		for step in (le.download, le.match, le.facts_step, le.monthly): step()
		return 'full reload'
	return f"{le.update()} companies with new filings loaded"

def _add_forced_rows(watchlist: pd.DataFrame, picker, tickers, asOf) -> pd.DataFrame:
	if watchlist is None or watchlist.empty: return watchlist
	asOf = ToTimestamp(asOf)
	for p in picker.priceData:
		if p.ticker not in tickers or p.ticker in watchlist.index: continue
		h = p.historicalPrices.loc[:asOf]
		if h.empty: continue
		last = h.iloc[-1]
		row = {c: last.get(c, None) for c in watchlist.columns}
		if 'Distance_200DMA' in row: row['Distance_200DMA'] = last.get('Distance200DMA', None)
		if 'latestEntry' in row: row['latestEntry'] = p.historyEndDate
		watchlist.loc[p.ticker] = pd.Series(row)
		print(f" RefreshPricesWorkingSet: {p.ticker} added without a momentum rank ({len(h)} price rows)")
	return watchlist

def _add_cash_row(watchlist: pd.DataFrame, asOf) -> pd.DataFrame:
	if watchlist is None or watchlist.empty: return watchlist
	cash = CONSTANTS.CASH_TICKER
	row = {}
	for c in watchlist.columns:
		if c.startswith('Average'): row[c] = 1.0
		elif c == 'latestEntry': row[c] = pd.Timestamp(asOf)
		elif c == 'Comments': row[c] = 'Cash'
		elif c in ('TargetHoldings', 'Gain_Monthly'): row[c] = None
		elif pd.api.types.is_numeric_dtype(watchlist[c]): row[c] = 0
		else: row[c] = None
	watchlist = watchlist.drop(index=cash, errors='ignore')
	watchlist.loc[cash] = pd.Series(row)
	return watchlist

def RefreshPricesWorkingSet():
	db = PTADatabase()
	if db.Open():
		db.ExecSQL("sp_UpdateEverything")
		db.Close()
	if RunLogged('MonthUniverseRows', EnsureMonthUniverseRows):	#12/1/26: a month's first run - the candidates' prices, then their rows
		db = PTADatabase()
		if db.Open():
			db.ExecSQL("sp_UpdateEverything")
			db.Close()
	current_date = GetLatestBDay()
	start_date = ToTimestamp(current_date - timedelta(days=30))
	plan = StoredPicksPlan()	#re-done months, adaptive replay start; deletes the production states (4.8) being rebuilt
	picker = StockPicker(startDate=min(start_date, plan['warmStart']) if plan else start_date)
	current_date = picker._endDate
	if plan: picker.UpdateStoredPicks(plan)	#one pass, both models, on this picker's prices (downloads stale ones)
	tickers = TickerLists.GetTickerListSQL(year=current_date.year, month=current_date.month, TopN=CONSTANTS.MARKET_STATE_TOPN_TICKER_COUNT, SP500Only=False, filterByFundamentals=True, annualReturnMin=0)
	picker.AlignToList(tickers)	#already this month's universe after UpdateStoredPicks (no-op), unless it stopped early
	for ticker in FORCE_INCLUDE_TICKERS:	#working set only: added after the stored picks
		picker.AddTicker(ticker)
	RunLogged('RiskOffAssets', UpdateRiskOffAssets)	#12/8/26 (6.37): IEF / BIL prices + the synthetic .UST7TR / .TBILLTR from FRED (needs step 2's .INX days), before the live picks use them
	live_picks = []
	db = PTADatabase()
	if db.Open():
		UpdateLivePicks(db)	#live PicksBlended / PicksAdaptive from the latest stored picks; 12/2/26: + blended risk-off cash (Production('blended')); 12/8/26: risk-off cash a
		live_picks = db.ScalarListFromSQL(f"SELECT Ticker FROM PicksAdaptive UNION SELECT Ticker FROM PicksBlended") or []
		db.Close()
	for ticker in live_picks:
		if ticker != CONSTANTS.CASH_TICKER and ticker not in picker._tickerList: picker.AddTicker(ticker)
	RunLogged('Financials', DownloadAllFinancials)	#12/1/26: each step logged in dbo.DataUpdateLog (rpt_DataUpdateStatus)
	RunLogged('HQFDamage', UpdateHQFDamageFactors)
	RunLogged('EdgarIncremental', UpdateEdgarFundamentals)
	RunLogged('AcademicScores', UpdateAcademicScores)	#academic reference portfolios (rpt_AcademicPicks), no downloads (stocks outside the working set as of the last full update)
	watchlist = picker.GetHighestPriceMomentum(currentDate=current_date, stocksToReturn=len(picker._tickerList), filterOption=0, returnRawResults=True)
	watchlist = _add_forced_rows(watchlist, picker, set(FORCE_INCLUDE_TICKERS) | set(live_picks), current_date)	#12/9/26: forced / live-pick tickers the ranking can't return (new listings)
	watchlist = _add_cash_row(watchlist, current_date)	#11/21/26: the picks hold cash ($CASH); give it a working set row
	print(" RefreshPricesWorkingSet results")
	print(watchlist)
	db = PTADatabase()
	if db.Open():
		if 'latestEntry' in watchlist.columns:
			watchlist['latestEntry'] = pd.to_datetime(watchlist['latestEntry'])
		float_cols = watchlist.select_dtypes(include=[np.float64, np.float32]).columns
		watchlist[float_cols] = watchlist[float_cols].round(4)
		watchlist = watchlist.replace({np.nan: None})
		cols = set(db.ScalarListFromSQL("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME = 'PricesWorkingSet'") or [])
		if cols:
			watchlist.index.name = watchlist.index.name or 'Ticker'
			extra = [c for c in watchlist.columns if c not in cols]
			if extra: print(f" PricesWorkingSet: not stored (no such column): {', '.join(extra)}")
			watchlist = watchlist.drop(columns=extra)
		if len(watchlist) > 0: 	db.DataFrameToSQL(watchlist, tableName='PricesWorkingSet', indexAsColumn=True, clearExistingData=True)
		db.Close()
		print(" PricesWorkingSet is updated with " + str(len(watchlist)) + ' stocks')
	EdgarStatusCheck()
	return f"{len(watchlist)} working set rows"	
if __name__ == '__main__':
	switch = 0
	if len(sys.argv[1:]) > 0: switch = sys.argv[1:][0]
	if switch == '1':
		print(f"Running option {switch}: UpdateAllActivePrices (every ticker not marked delisted, to the latest business day)")
		RunLogged('ActivePrices', UpdateAllActivePrices)
	elif switch == '2':
		print(f"Running option {switch}: UpdateHQFDamageFactors(full=True)")
		RunLogged('HQFDamageFull', UpdateHQFDamageFactors, full=True)
	elif switch == '3':
		print(f"Running option {switch}: UpdateEdgarFundamentals(full=True)")
		RunLogged('EdgarFull', UpdateEdgarFundamentals, full=True)
	elif switch == '4':
		print(f"Running option {switch}: DownloadAllTickerInfo")
		DownloadAllTickerInfo()
	elif switch == '5':
		print(f"Running option {switch}:")
	elif switch == '6':
		print(f"Running option {switch}:")
	else:
		print('Running default option to update daily prices and create working set')
		PopulateDatabaseTickers()
		RunLogged('WorkingSet', RefreshPricesWorkingSet)	#5.7: universe prices, stored picks + states, financials, damage factors, PricesWorkingSet
		RunLogged('TickerDataRefresh', TickerDataRefresh, Daily=False)	#then stale tickers outside the universe (rpt_TickerRefreshMonthly)
