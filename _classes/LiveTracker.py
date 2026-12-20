"""12/20/26 live vs backtest tracker.

Snapshot (SnapshotLive, called at the end of Selection.UpdateLivePicks, so every refresh that writes live picks records them):
  dbo.LiveSnapshots   AsOf (the data date the picks were built from), Model, Ticker, TargetHoldings, Allocation, SnapshotAt.
                      Model 'blended' / 'adaptive' = the live PicksBlended / PicksAdaptive (final: window, top 15, sleeve, cluster cap,
                      volatility target, risk-off money in IEF / BIL); 'blended_raw' / 'adaptive_raw' = that day's PicksBlendedDaily /
                      PicksAdaptiveDaily rows (the raw daily picks, before the window), used to measure restatement.
  dbo.LiveFlagHistory copy of LiveTradeFlags (pullback / sleeve / cluster-cap flags) per AsOf.
  The live tables are overwritten every refresh and PicksBlendedDaily is rebuilt, so these are the only record of what the system
  actually said on a day. A rerun on the same data date replaces that date's rows; earlier dates are never touched.

Report (LiveTrackerReport.py at the root):
  1. Paper portfolio: follows the snapshots like production trades - on a re-pick day (every `every` trading days from the first
     snapshot, production 5) the latest snapshot built on or before that day's close is bought at the next trading day's open; weights
     drift with prices in between; costs costBps x turnover. Pullback-flag trades are NOT simulated (the backtest has them).
  2. Backtest: the newest production run (TradeModelComparisons, reEvaluationInterval 5) covering the paper period; its
     TradeModel_DailyValue TotalValue and holdings (Stock00-10 'TICKER:weight' = share of the asset value, largest 11 positions only, so the overlap is a
     lower bound when the backtest holds more; .UST7TR / .TBILLTR = IEF / BIL live).
  3. Comparison: cumulative return of each, daily tracking difference, correlation, holdings overlap (sum of min weights) per day.
  4. Restatement: the raw daily picks as published (snapshot) vs PicksBlendedDaily / PicksAdaptiveDaily for the same date now.
  Rows to dbo.LiveTrackerDaily (replaced per model each run)."""
import numpy as np, pandas as pd
import _classes.Constants as CONSTANTS
from _classes.DataIO import PTADatabase

SNAP_TABLE, FLAG_TABLE, OUT_TABLE = 'LiveSnapshots', 'LiveFlagHistory', 'LiveTrackerDaily'
_LIVE = {'blended': ('PicksBlended', 'PicksBlendedDaily'), 'adaptive': ('PicksAdaptive', 'PicksAdaptiveDaily')}
BACKTEST_MODEL = {	#production model names as the queue builds them (cost-on); LIKE patterns
	'blended': 'PM_Blended_(1.3.9.9)_FF_HW28_PIT_DV50P40Q90_CC35_DT100_RO0S10_CAB7_VT40_PB30Z99_RF_TC10',
	'adaptive': 'AdaptiveConvex_v4.6_BF_FF_HWAdaptive_PIT_FS2_DV50P40Q90_MS48_CC35_RO0S10_CAB7_VT40_RF_TC10'}
QUEUE_FLAGS = {	#queue_backtest.py flags that build BACKTEST_MODEL (keep in step with TradeModelParams.Production)
	'adaptive': '--risk-off 0 --risk-off-smooth 10 --risk-off-cash bond7 --diversify 0.5 --div-pool 0.4 --div-dispersion 0.9 --cluster-cap 0.35 --vol-target 0.4 --fees --trade-cost 10'}
QUEUE_FLAGS['blended'] = QUEUE_FLAGS['adaptive'] + ' --dvol-tilt 1.0 --pull 0.3 --pull-z 99'
BACKTEST_ASSET_MAP = {'.UST7TR': 'IEF', '.TBILLTR': 'BIL'}	#backtests hold the synthetic series, the live picks the ETFs

def SnapshotLive(db) -> int:
	"""Append today's live picks, raw daily picks and trade flags to the history tables. db must be open. Returns rows written."""
	n, now = 0, pd.Timestamp.now().floor('s')
	from _classes.Selection import SELECTION_VERSION
	for model, (live, daily) in _LIVE.items():
		d = db.DataFrameFromSQL(f"SELECT Ticker, TargetHoldings, Allocation, LastDate FROM {live}")
		if d is None or d.empty or d.LastDate.isna().all(): continue
		asof = pd.Timestamp(pd.to_datetime(d.LastDate).max()).normalize()
		d = d[(d.Allocation.fillna(0) > 0) | (d.TargetHoldings.fillna(0) > 0)]
		raw = db.DataFrameFromSQL(f"SELECT Ticker, TargetHoldings FROM {daily} WHERE [Date] = :d", {"d": asof.date()})
		rows = [pd.DataFrame({'Model': model, 'Ticker': d.Ticker, 'TargetHoldings': d.TargetHoldings.astype(float), 'Allocation': d.Allocation.astype(float)})]
		if raw is not None and len(raw): rows.append(pd.DataFrame({'Model': model + '_raw', 'Ticker': raw.Ticker, 'TargetHoldings': raw.TargetHoldings.astype(float), 'Allocation': np.nan}))
		out = pd.concat(rows, ignore_index=True); out['AsOf'], out['SnapshotAt'], out['SelectionVersion'] = asof, now, SELECTION_VERSION
		db.ExecSQL(f"DELETE FROM {SNAP_TABLE} WHERE AsOf = '{asof.date()}' AND Model IN ('{model}', '{model}_raw')")
		db.DataFrameToSQL(out[['AsOf', 'Model', 'Ticker', 'TargetHoldings', 'Allocation', 'SnapshotAt', 'SelectionVersion']], tableName=SNAP_TABLE, indexAsColumn=False, clearExistingData=False)
		n += len(out)
		if model == 'blended':
			f = db.DataFrameFromSQL("SELECT AsOf, Model, Ticker, Action, Detail, LimitPrice, ActBy FROM LiveTradeFlags")
			db.ExecSQL(f"DELETE FROM {FLAG_TABLE} WHERE AsOf = '{asof.date()}'")
			if f is not None and len(f):
				f['AsOf'] = asof; f['SnapshotAt'] = now
				db.DataFrameToSQL(f, tableName=FLAG_TABLE, indexAsColumn=False, clearExistingData=False); n += len(f)
	print(f" LiveTracker: snapshot {n} rows")
	return n

def _prices(tickers, start, end) -> dict:
	"""Open / Close per ticker from the repaired price loader (no refresh)."""
	from _classes.Prices import PricingData
	saved = CONSTANTS.BLOCK_REFRESHING_FOR_BACKTESTING; CONSTANTS.BLOCK_REFRESHING_FOR_BACKTESTING = True
	out = {}
	try:
		for t in tickers:
			if t == CONSTANTS.CASH_TICKER: continue
			p = PricingData(t)
			if p.LoadHistory(start - pd.Timedelta(days=10), end) and p.historicalPrices is not None and len(p.historicalPrices):
				out[t] = p.historicalPrices[['Open', 'Close']].astype(float)
	finally:
		CONSTANTS.BLOCK_REFRESHING_FOR_BACKTESTING = saved
	return out

def PaperPortfolio(snaps: pd.DataFrame, every: int = 5, costBps: float = 10.0, calendar: pd.DatetimeIndex = None, prices: dict = None, buyNextDay: bool = True, repickDays=None):
	"""snaps: AsOf, Ticker, Allocation (one model). Returns (daily DataFrame Value/Exposure/Turnover, daily weights dict date -> Series).
	buyNextDay (production, Trading: re-pick buys fill the day after the funding sells): sells at the first open, buys at the next open
	with the cash then available (scaled down if short); False = one rebalance at the first open."""
	snaps = snaps[snaps.Allocation.fillna(0) > 0]
	asofs = sorted(snaps.AsOf.unique())
	if not asofs: return pd.DataFrame(), {}
	end = calendar[-1]
	if prices is None: prices = _prices(sorted(snaps.Ticker.unique()), pd.Timestamp(asofs[0]), end)
	cal = calendar[calendar >= pd.Timestamp(asofs[0])]
	repick = set(repickDays) if repickDays is not None else (set(cal[::every]) if every > 0 else set(cal))
	lastc = {}	#last known close per ticker: a missing price (holiday, delisting) carries it
	def px(t, d, col):
		if t == CONSTANTS.CASH_TICKER: return 1.0
		s = prices.get(t)
		v = float(s.at[d, col]) if s is not None and d in s.index else np.nan
		return v if np.isfinite(v) and v > 0 else lastc.get(t, np.nan)
	shares, cash, value, rows, W, pending, buys = {}, 1.0, 1.0, [], {}, None, None
	for d in cal:
		tr = 0.0
		if buys is not None:	#day 2 of a re-pick: buy up to the targets with the cash the sells raised
			po = {t: px(t, d, 'Open') for t in set(shares) | set(buys.index)}
			v_open = cash + sum(n * po[t] for t, n in shares.items() if np.isfinite(po[t]))
			need = {t: w * v_open - shares.get(t, 0) * po[t] for t, w in buys.items() if t != CONSTANTS.CASH_TICKER and np.isfinite(po[t])}
			need = {t: x for t, x in need.items() if x > 0}; want = sum(need.values())
			scale = min(1.0, cash / (want * (1 + costBps / 1e4))) if want > 0 else 0.0
			for t, x in need.items():
				shares[t] = shares.get(t, 0) + x * scale / po[t]; cash -= x * scale * (1 + costBps / 1e4); tr += x * scale / v_open
			buys = None
		if pending is not None and buyNextDay:	#day 1: sell down to the targets (whole positions that left, the excess of the rest)
			po = {t: px(t, d, 'Open') for t in shares}
			v_open = cash + sum(n * po[t] for t, n in shares.items() if np.isfinite(po[t]))
			tgt = pending / pending.sum()
			for t in list(shares):
				if not np.isfinite(po[t]): continue
				x = shares[t] * po[t] - tgt.get(t, 0) * v_open
				if x > 0:
					shares[t] -= x / po[t]; cash += x * (1 - costBps / 1e4); tr += x / v_open
					if shares[t] * po[t] < 1e-9: del shares[t]
			buys, pending = tgt, None
		if pending is not None:	#fill at today's open: value the book at the open, rebalance into the pending target
			po = {t: px(t, d, 'Open') for t in shares}
			v_open = cash + sum(n * po[t] for t, n in shares.items() if np.isfinite(po[t]))
			old = {t: n * po[t] / v_open for t, n in shares.items() if np.isfinite(po[t])}
			tgt = pending / pending.sum()
			tr += sum(abs(tgt.get(t, 0) - old.get(t, 0)) for t in set(tgt.index) | set(old))
			v_open *= 1 - tr * costBps / 1e4
			shares, cash = {}, 0.0
			for t, w in tgt.items():
				p = px(t, d, 'Open')
				if t == CONSTANTS.CASH_TICKER or not np.isfinite(p): cash += w * v_open	#no price: held as cash
				else: shares[t] = w * v_open / p
			pending = None
		for t in shares:
			c = px(t, d, 'Close')
			if np.isfinite(c): lastc[t] = c
		value = cash + sum(n * lastc.get(t, 0.0) for t, n in shares.items())
		w = pd.Series({t: n * lastc.get(t, 0.0) / value for t, n in shares.items()}, dtype=float) if value > 0 else pd.Series(dtype=float)
		if cash > 1e-12 and value > 0: w[CONSTANTS.CASH_TICKER] = cash / value
		W[d] = w
		stock = w.drop([x for x in w.index if x in ('IEF', 'BIL', CONSTANTS.CASH_TICKER)], errors='ignore').sum()
		rows.append(dict(Date=d, Value=value, Exposure=float(stock), Turnover=tr))
		if d in repick:	#the snapshot built from this day's close (or the last before it) trades at the next open
			s = snaps[snaps.AsOf <= d]
			if len(s): pending = s[s.AsOf == s.AsOf.max()].groupby('Ticker').Allocation.sum()
	return pd.DataFrame(rows).set_index('Date'), W

def _backtest(db, model: str, start, end, batch: str = None):
	if batch is None:
		r = db.DataFrameFromSQL(f"""SELECT TOP 1 BatchName b, CONVERT(varchar, startDate, 23) s, CONVERT(varchar, endDate, 23) e FROM TradeModelComparisons
			WHERE modelName = :m AND reEvaluationInterval = 5 AND startDate <= :s AND endDate >= :e ORDER BY record_timestamp DESC""",
			{"m": BACKTEST_MODEL[model], "s": pd.Timestamp(start).date(), "e": pd.Timestamp(end).date()})
		if r is None or r.empty: return None, None
		batch = r.b.iloc[0]
	d = db.DataFrameFromSQL("SELECT * FROM TradeModel_DailyValue WHERE BatchName = :b AND [Date] BETWEEN :s AND :e ORDER BY [Date]",
		{"b": batch, "s": pd.Timestamp(start).date(), "e": pd.Timestamp(end).date()})
	d['Date'] = pd.to_datetime(d.Date); d = d.set_index('Date')
	W = {}
	for dt, r in d.iterrows():
		w = {}
		for c in [c for c in d.columns if c.startswith('Stock')]:
			v = r[c]
			if isinstance(v, str) and ':' in v:
				t, x = v.rsplit(':', 1); t = BACKTEST_ASSET_MAP.get(t, t)
				try: w[t] = w.get(t, 0) + float(x)
				except ValueError: pass
		tv = float(r.TotalValue) if r.TotalValue else 0.0	#Trading._update_daily_value: Stock weights are shares of the ASSET value, largest 11 only
		w = {t: x * float(r.AssetValue) / tv for t, x in w.items()} if tv > 0 else w
		if tv > 0 and r.CashValue is not None and float(r.CashValue) > 0: w[CONSTANTS.CASH_TICKER] = float(r.CashValue) / tv
		W[dt] = pd.Series(w, dtype=float)
	alld = db.DataFrameFromSQL("SELECT [Date] FROM TradeModel_DailyValue WHERE BatchName = :b ORDER BY [Date]", {"b": batch})
	return batch, (d.TotalValue.astype(float), W, pd.DatetimeIndex(pd.to_datetime(alld.Date)))

def Report(db, model: str = 'blended', every: int = 5, costBps: float = 10.0, batch: str = None, write: bool = True, verbose: bool = True) -> pd.DataFrame:
	snaps = db.DataFrameFromSQL(f"SELECT AsOf, Ticker, TargetHoldings, Allocation FROM {SNAP_TABLE} WHERE Model = :m ORDER BY AsOf", {"m": model})
	if snaps is None or snaps.empty:
		print(f" LiveTracker {model}: no snapshots yet (they start with the next refresh)"); return pd.DataFrame()
	snaps['AsOf'] = pd.to_datetime(snaps.AsOf)
	inx = db.DataFrameFromSQL("SELECT [Date] FROM PricesDaily WHERE Ticker = '.INX' AND [Date] >= :s ORDER BY [Date]", {"s": snaps.AsOf.min().date()})
	cal = pd.DatetimeIndex(pd.to_datetime(inx.Date)).unique()
	cal = cal[cal >= snaps.AsOf.min()]
	n_snap = snaps.AsOf.nunique()
	print(f"\n=== Live tracker: {model} - {n_snap} snapshot days {snaps.AsOf.min().date()} .. {snaps.AsOf.max().date()}, {costBps:g} bps, next-day buys")
	if len(cal) < 2:
		print("  not enough trading days after the first snapshot yet"); return pd.DataFrame()
	b, bt = _backtest(db, model, cal[0], cal[-1], batch)
	sched = None
	if bt is not None and every == 5:	#the backtest's own re-pick days (decision after the close of every 5th of its trading days, from its
		bdays = bt[2]	#start); a different schedule adds weekday luck (12/20 check: up to +/-20% over 2 years), not live-vs-backtest error
		sched = [d for k, d in enumerate(bdays) if (k + 1) % 5 == 0 and d >= cal[0]]
	paper, PW = PaperPortfolio(snaps, every, costBps, cal, repickDays=sched)
	print(f"  paper re-picks: " + ("on the backtest's re-pick days" if sched is not None else f"every {every} trading days from the first snapshot"))
	out = paper.copy(); out['Model'] = model
	pr = paper.Value.pct_change().dropna()
	print(f"  paper: {paper.Value.iloc[-1] / paper.Value.iloc[0] - 1:+.2%} over {len(paper) - 1} trading days, stock exposure now {paper.Exposure.iloc[-1]:.0%}, turnover {paper.Turnover.sum():.0%}")
	if bt is None:
		print(f"  no production backtest covers {paper.index[0].date()} .. {paper.index[-1].date()}: run LiveTrackerReport.py --queue (2-year run from a year before the first snapshot)")
	else:
		BW = bt[1]; ix = paper.index[(paper.index >= bt[0].index.min()) & (paper.index <= bt[0].index.max())]	#days both cover
		v = bt[0].reindex(ix).ffill(); pv = paper.Value.reindex(ix)
		br = v.pct_change().dropna(); pr = pv.pct_change().dropna(); i = pr.index.intersection(br.index); diff = pr[i] - br[i]
		ov = pd.Series({d: float(np.minimum(PW[d].reindex(BW[d].index.union(PW[d].index)).fillna(0), BW[d].reindex(BW[d].index.union(PW[d].index)).fillna(0)).sum()) for d in ix if d in BW and d in PW})
		out['BacktestValue'] = (v / v.iloc[0]).reindex(out.index) * float(pv.iloc[0]); out['Overlap'] = ov
		print(f"  backtest {b} over the same {len(ix) - 1} days ({ix[0].date()} .. {ix[-1].date()}): {v.iloc[-1] / v.iloc[0] - 1:+.2%};  paper {pv.iloc[-1] / pv.iloc[0] - 1:+.2%};  difference {pv.iloc[-1] / pv.iloc[0] - v.iloc[-1] / v.iloc[0]:+.2%}")
		if ix[-1] < paper.index[-1]: print(f"  the backtest ends {ix[-1].date()}: queue a newer production run to cover {paper.index[-1].date()}")
		print(f"  daily return difference: mean {diff.mean() * 1e4:+.1f} bps, sd {diff.std() * 1e4:.1f} bps, correlation {np.corrcoef(pr[i], br[i])[0, 1]:.3f}" if len(i) > 2 else "  (too few days for daily statistics)")
		if len(ov): print(f"  holdings overlap: mean {ov.mean():.0%}, latest {ov.iloc[-1]:.0%}, days below 70%: {(ov < 0.7).sum()}")
	_restatement(db, model)
	if write and len(out):
		out = out.reset_index().rename(columns={'Value': 'PaperValue'})
		for c in ('BacktestValue', 'Overlap'):
			if c not in out: out[c] = np.nan
		db.ExecSQL(f"DELETE FROM {OUT_TABLE} WHERE Model = '{model}'")
		db.DataFrameToSQL(out[['Model', 'Date', 'PaperValue', 'BacktestValue', 'Exposure', 'Turnover', 'Overlap']], tableName=OUT_TABLE, indexAsColumn=False, clearExistingData=False)
	return out

def _restatement(db, model: str):
	daily = _LIVE[model][1]
	s = db.DataFrameFromSQL(f"SELECT AsOf, Ticker, TargetHoldings FROM {SNAP_TABLE} WHERE Model = :m", {"m": model + '_raw'})
	if s is None or s.empty: return
	now = db.DataFrameFromSQL(f"SELECT [Date] AsOf, Ticker, TargetHoldings FROM {daily} WHERE [Date] >= :s", {"s": pd.to_datetime(s.AsOf).min().date()})
	s['AsOf'] = pd.to_datetime(s.AsOf); now['AsOf'] = pd.to_datetime(now.AsOf)
	ov = {}
	for d, g in s.groupby('AsOf'):
		a = g.set_index('Ticker').TargetHoldings.astype(float); b = now[now.AsOf == d].set_index('Ticker').TargetHoldings.astype(float)
		if a.sum() <= 0 or b.sum() <= 0: continue
		a, b = a / a.sum(), b / b.sum(); k = a.index.union(b.index)
		ov[d] = float(np.minimum(a.reindex(k).fillna(0), b.reindex(k).fillna(0)).sum())
	ov = pd.Series(ov)
	if len(ov): print(f"  restatement: daily picks as published vs {daily} now: mean overlap {ov.mean():.0%} over {len(ov)} days, changed days (< 99%): {(ov < 0.99).sum()}" + (f", worst {ov.min():.0%} on {ov.idxmin().date()}" if (ov < 0.99).any() else ""))
