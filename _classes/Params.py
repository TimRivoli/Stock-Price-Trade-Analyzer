#Run settings and result records (11/21/26: moved from Trading.py so Selection and the trading engine share them without
#importing each other). TradeModelParams: a backtest's settings, defaults = the standard test settings, Production() the
#live ones, model-name rules (AddModelNameModifiers). TradeModelPerformanceMetrics: the TradeModelComparisons metrics.
#Trading.py re-exports all three, so "from _classes.Trading import TradeModelParams" still works.
import re
import numpy as np, pandas as pd
from typing import Optional
from dataclasses import dataclass, field
from datetime import datetime

class SQLFriendlyMixin:
	def to_sql_dict(self):
		"""Converts dataclass to a flat dict with SQL-compatible types."""
		fields = getattr(self, 'export_fields', [k for k in self.__dict__ if not k.startswith('_')])       
		final_data = {}
		for field_name in fields:
			val = getattr(self, field_name, None)           
			if isinstance(val, (dict, list)):
				continue
			if isinstance(val, (pd.Timestamp, datetime)):
				final_data[field_name] = val.to_pydatetime() if hasattr(val, 'to_pydatetime') else val
			elif isinstance(val, (np.float64, np.float32)):
				final_data[field_name] = float(val)
			elif isinstance(val, (np.int64, np.int32)):
				final_data[field_name] = int(val)
			elif isinstance(val, bool):
				final_data[field_name] = 1 if val else 0
			else:
				final_data[field_name] = val                
		return final_data
		
@dataclass
class TradeModelParams(SQLFriendlyMixin):
	_startDate: pd.Timestamp = field(init=False, repr=False)
	modelName: str = ''
	#11/19/26: the defaults are the standard test settings (1995 + 27 years, FF, point-in-time lists, 9 stocks, re-pick every
	#5 days, 28-day pick window, no point-value allocation; AdaptiveConvex FS2 on 4.8 states). Callers set only what differs.
	#Production() gives the stored-picks / live settings; the Run*/Rebuild* methods below hold the per-model rules.
	init_startDate: str = '1/1/1995'
	durationInYears: int = 27
	portfolioSize: int = 100000
	reEvaluationInterval: int = 5
	
	# Filters & Constraints
	stockCount: int = 9
	filterOption: int = 5
	filterByFundamentals: bool = True
	minPercentGain: float = 0.05
	SP500Only: bool = False
	marketCapMin: int = 0
	marketCapMax: int = 0
	riskFilter: bool = True		#sp_GetTickerList risk pre-filter (with filterByFundamentals). Model name gets _NoRF when off
	pointInTimeUniverse: bool = True	#Selection 6.0: sp_GetTickerList @PointInTime - month M's list from month M-1 figures only (month-end momentum, prior month's volume/price), no look-ahead. Model name _PIT. 6.2: the default and the canonical universe
	damageFilter: bool = False	#sp_GetTickerList @DamageFilter: drop stocks failing base_filter's damage scores at the prior month end (with filterByFundamentals). Model name gets _DMG
	adaptiveFilterSet: int = 2		#Selection 5.4, AdaptiveConvex only: execution filter lists (0 = one fixed list, no state switching, 6.61; 1 = 4.6, 2 = FS2: F10 when a mania breaks, F6/9v in convex expansion/contraction). Model name _FS2
	riskOffExposure: float = 1.0	#Selection 5.6, blended/adaptive: share invested while .INX is below its 200-day average (2% band); 1.0 = off. Model name _RO<pct>
	riskOffSignal: str = 'index'	#Selection 5.9, with riskOffExposure: 'index' = .INX 200-day switch; 'leaders' = momentum-leader index (LeaderIndexDaily) below its 100-day average. Model name _RO<pct>L
	riskOffSmooth: int = 0			#Selection 6.12, with riskOffExposure: n > 0 = smoothed switch - invested share 1 - (1 - riskOffExposure) x share of the last n trading days risk-off (rounded to 5%), set at each re-pick, no re-pick on a flip. 0 = the instant switch. Model name _RO<pct>S<n>
	riskOffDipShare: float = 0.0	#Selection 6.35, blended/adaptive: risk-off dip sleeve - at each re-pick while the picks hold more than half in cash (the risk switch), put min(this, cash share) of the portfolio into up to riskOffDipNames top-momentum universe stocks the rubber band pulls up hardest (Selection.RubberBandPull above riskOffDipPull), equal weight, held to the next re-pick. 0 = off. Model name _RD<pct>
	riskOffDipPull: float = 1.0		#6.35, with riskOffDipShare: minimum pull in standard deviations (RubberBandPull). Model name _RD..T<x> when not 1
	riskOffDipNames: int = 10		#6.35, with riskOffDipShare: most names in the sleeve (strongest pull first; fewer than 3 qualifying = no sleeve). Model name _RD..N<n> when not 10
	riskOffDipStop: float = 0.10	#6.35, with riskOffDipShare: once the sleeve has lost this much since the risk-off episode began (compounded close to close between re-picks), no sleeve until the picks are back under half cash. 0 = no stop. Model name _RD..X<pct> when not 10
	riskOffCashAsset: str = ''		#Selection 6.36, blended/adaptive with the risk switch: what the risk-off cash holds - 'tbill' (synthetic .TBILLTR, 3-month T-bill) or 'bond7' (.UST7TR, 7-year Treasury, while above its riskOffBondTrend-day average; T-bills otherwise). '' = cash at 0%. Model name _CATB / _CAB7
	idleCashAsset: str = ''		#Selection 6.48: what cash outside risk-off holds (cluster-cap excess, volatility-target cut) - 'tbill' (.TBILLTR) or 'bond7' (.UST7TR while above its riskOffBondTrend-day average, T-bills otherwise). '' = cash at 0%. Model name _IC<TB|B7>
	riskOffBondTrend: int = 200		#6.36, with riskOffCashAsset 'bond7': trend check length in trading days (0 = always bonds). Model name _CAB7T<n> when not 200
	residualShare: float = 0.0		#Selection 6.37, blended/adaptive: share of the stock portfolio given to the residualCount stocks of the universe with the highest residual momentum (Blitz, Huij and Martens 2011: monthly returns regressed on the S&P 500's over the 36 months to the last month end, 24 minimum; residuals of the 11 months before that month summed and divided by their standard deviation), equal weight, recomputed monthly. A name already picked gets the weight added. The other picks are scaled down to make room; risk-off cash applies on top. 0 = off. Study 12/8/26: experiments/momentum_signals. Model name _RM<pct>
	adaptiveFilterMap: str = ''		#Selection 6.58, adaptive: swap or drop execution filters, '6>9' = filter 6's votes go to 9, '6>' = filter 6 dropped (several: '6>9,4>3'). Model name _FM6-9 / _FM6-0
	residualVote: bool = False		#Selection 6.38, adaptive: filter 15 (residual momentum, the 6.37 score, behind filter 3's checks, 3 stocks) is added to the execution filters of every market state, one more vote. Blended uses it through blendFilters ('15:3'). Model name _RV
	residualCount: int = 5			#6.37, with residualShare: names in the residual-momentum sleeve. Model name _RM<pct>K<n> when not 5
	volTarget: float = 0.0			#Selection 6.8, blended/adaptive: annualized volatility target - on each re-pick the stocks are scaled to min(1, volTarget / realized volatility of the fully invested portfolio over volLookback trading days), rounded to 10%, rest in cash; on top of riskOffExposure. 0 = off. Model name _VT<pct>
	volLookback: int = 21			#Selection 6.8, with volTarget: trading days of daily returns the realized volatility is measured over. Model name _VT<pct>L<n> when not 21
	volTargetOff: str = ''			#Selection 6.11, with volTarget: comma list of market state labels (Selection.VOL_TARGET_OFF_LABELS: blowoff / geometry) in which volTarget is not applied, read each day from the stored MarketStates (marketStateVersion) of the prior day; a change re-picks. '' = always applied. Model name _VT<pct>X(<labels>)
	profitScreen: float = 0.0		#Selection 6.9, blended/adaptive: each month drop this share of the universe's non-financial stocks with the lowest gross profit / assets (EDGAR, figures filed before the month; Novy-Marx 2013). Financials and stocks without figures stay. 0 = off. Model name _GP<pct>
	universeSkip: int = 0		#Selection 6.59, backtests: skip this many liquidity ranks (sp_GetTickerList @LiquiditySkip), e.g. 400 = list drawn from ranks 401-800: a hold-out universe of different stocks for checking a change isn't fitted to the top names. Market states stay on the top list; such runs never write stored picks or states. Model name _LS<n>
	universeSize: int = 0		#Selection 6.40, backtests: stocks in each month's list (sp_GetTickerList TopN); 0 = CONSTANTS.MARKET_STATE_TOPN_TICKER_COUNT (250, production). Only the backtest's pick universe: stored market states, stored/live picks stay on 250. Model name _U<n>
	strictData: str = ''	#Selection 6.10, blended/adaptive: strict testing. Comma list of data the universe must have, with or without the filter that uses it (Selection.STRICT_DATA_CODES; 'gp' = gross profit / assets). '' = production: each filter's own missing-data rule. Model name _SD(<codes>)
	clusterCap: float = 0.0			#Selection 6.31: > 0 = no group of picks with average 63-day return correlation >= clusterCorr may hold more than this share; excess to cash. Model name _CC<pct>[R<corr*10>]
	clusterCorr: float = 0.6
	clusterExcess: str = ''			#Selection 6.39, with clusterCap: where a capped group's excess goes - '' = cash (6.31), 'others' = the picks outside the capped groups by weight, 'sleeve' = the diversifier sleeve's names first (then others); no group passes the cap, what none can take stays cash. Model name _CC<pct>O / S
	dvolTilt: float = 0.0		#Selection 6.60, PM_Blended only: filter 9's vote weight x (1 + dvolTilt * z), z in [-1, 1] = downside-volatility percentile pressure (Selection.StoredDvolPressure). Model name _DT<pct>
	skipMonth: bool = False		#Selection 6.59: filters ranked on PC_1Year / PC_9Month rank on the return up to a month ago instead (12-1, 9-1 momentum; masks unchanged). Model name _SK1
	momentumSort: str = ''			#Selection 6.30: '' = filters rank as defined; 'PC_9Month' / 'PC_6Month' replace PC_1Year as the ranking column (filters 0-3). Model name _SM9 / _SM6
	regulatoryFees: bool = False	#Selection 6.30: sells pay the SEC Section 31 fee and FINRA TAF (the user's broker's actual costs; commissions are $0). Model name _RF
	invVolWeight: float = 0.0	#Selection 6.43: > 0 = leader pick weights times (63-day volatility)^-x before the weight cap (1 = inverse volatility, 0.5 = square root). Model name _IV<x*100>
	staggerEvents: bool = False	#Selection 6.59, with staggerTranches: events that re-pick a normal run's whole portfolio (risk switch flip, volatility-target state change, post-bear window) re-pick every slice, as independent tranches would. Model name _ST<n>E
	staggerTranches: int = 0	#Selection 6.49, blended/adaptive: > 1 = the portfolio as this many slices, each re-picked every that many trading days on its own day (reEvaluationInterval then unused). Model name _ST<n>
	repickWeekday: int = -1		#Selection 6.50, blended/adaptive: 0-4 = the scheduled re-pick on that weekday (Mon=0) each week, the next trading day when it is a holiday, instead of every reEvaluationInterval trading days (which drifts a weekday at each holiday); event re-picks unchanged. -1 = off. Model name _WD<Mon..Fri>
	tradeBand: float = 0.0		#Selection 6.43: realignments skip changes smaller than this share of the portfolio to positions held and still targeted; entries and exits always trade. Model name _NB<pct>
	adaptiveWindows: str = ''	#Selection 6.45, adaptive: vote windows in trading days by leadership state, 'stable,transitional,rotating' (e.g. '34,18,10'; each 1-41); '' = the velocity window (26 +/- 8, ~always 26). A breaking mania keeps its 14-day window. Model name _AW34-18-10. Production '34,18,10' 6.46-6.50, dropped 6.51 (not confirmed on 5 start dates)
	#Selection 6.46: adaptiveDailyVotes (6.44 _AV: every trading day's votes in the adaptive window, as the stored/live picks) and priorDayPicks
	#(6.42 _PD: backtest picks for day d use prices up to the prior trading day) are fixed code - always on, no name suffix. Old queued
	#jobs that carry them load without them (ExtensiveTesting._deserialize).
	betaTest: int = 0		#Selection 6.53, backtests on the laptop DB only: > 0 = apply dbo.BetaTests row n's filter-constant overrides (e.g. base_filter thresholds); what each tests lives in that table, not in new fields. Model name _BT<nnn>
	rankBuffer: int = 0		#Selection 6.52, blended/adaptive backtests: > 0 = rank hysteresis in the rolling pick window: a name in the last cut stays while it ranks within the window's name count + rankBuffer; new names fill the rest. Stored/live picks don't use it. Model name _RB<n>
	voteHalfLife: float = 0.0	#Selection 6.47, blended/adaptive backtests: > 0 = the rolling pick window's votes decay by age, weight 0.5^(age / x) in vote days (newest 0), rescaled to average 1; 0 = all votes in the window count equally. Model name _VH<x>
	sameDayParts: str = ''	#Selection 6.46, backtests, diagnostic: letters of the parts that still read day d's own bar (Selection.SAME_DAY_PARTS: M momentum rows, S adaptive state, D sleeve windows, C cluster windows, V inverse-vol windows, R dip sleeve) - measures what the old same-day look-ahead was worth. Model name _LA<letters>
	tradeDelay: int = 0		#Selection 6.41: 1 = orders fill from the next trading day's open instead of the placing day's (picks use the placing day's close: same-day fills are a look-ahead; live trades are placed after the close). Model name _TD<n>
	tradeCostPct: float = 0.0		#Selection 6.30: cost of every fill as a fraction of its value, charged as slippage (buy above, sell below the price). Model name _TC<bps>
	meltupSpread: bool = False		#Selection 6.29, AdaptiveConvex only: QUIET_MELTUP days get the MANIA_RUNNING stock floor and weight cap (filters unchanged). Model name _MU
	maniaGapPct: float = 0.0		#Selection 6.28, AdaptiveConvex only: a NONE-labelled day with dispersion percentile >= this and downside vol above the quiet melt-up line (the gap between the mania and melt-up rules: all of 2025-26) gets the MANIA_RUNNING stock floor and weight cap; 0 = off. Model name _MG<pct>
	postManiaDays: int = 0			#Selection 5.9, AdaptiveConvex only: trading days after the last mania day treated as POST_MANIA (stock floor); 0 = the state's own (126). Model name _PMD<n>
	adaptiveStockCount: int = 0		#Selection 5.6, AdaptiveConvex only: fixed stock count instead of the conviction count; 0 = off. Model name _S<n>
	blendMaxPicks: int = 0			#Selection 6.20, PM_Blended (computed picks) only: names kept from the rolling pick window, highest votes first; 0 = 15 (the original). Model name _N<n>
	postBearIndexDays: int = 0		#Selection 6.21, blended/adaptive: after a bear market (the .INX 200-day switch risk-off for postBearMinRiskOff+ trading days) hold .INX in place of the picks for this many trading days after the switch turns back on. 0 = off. Model name _IX<n>
	postBearMinRiskOff: int = 100	#6.21: consecutive risk-off trading days that make a bear market (1980-2026: the bears ran 120-366 days, the 2020 and 2025 dips 60 and 45). Model name _IX<n>M<m> when not 100
	postBearIndexFrom: str = 'reentry'	#6.21: 'reentry' = the index from the day the switch turns back on; 'bear' = already from the day the risk-off run reaches postBearMinRiskOff (the invested share holds the index through the bottom). Model name _IX<n>B
	weightCap: float = 0.0			#Selection 6.20, blended (computed picks)/adaptive: each stock's weight capped at weightCap x equal weight (1 / number of stocks), the excess spread over the others by their votes; 1 = equal weight. 0 = vote weights. Model name _WC<x>
	diversifierShare: float = 0.0	#Selection 6.24 (6.23: correlation threshold), blended (computed picks)/adaptive: share of the stock portfolio given to a diversifier sleeve. Each trading day the alternative picks are the diversifierDaily stocks with the highest PC_1Year (> 0) among the diversifierPoolPct of the universe least correlated (daily returns over diversifierLookback days) with the current picks' weighted basket; the sleeve is the diversifierCount names with the most alternative-pick votes over a diversifierWindow-day window, weighted by votes. The leaders are scaled down to make room; risk-off cash applies on top. 0 = off. Model name _DV<pct>
	diversifierCount: int = 5		#6.24, with diversifierShare: names kept from the alternative-pick window. Model name _DV<pct>K<n> when not 5
	diversifierDaily: int = 5		#6.24, with diversifierShare: alternative picks per day (highest PC_1Year in the low-correlation pool). Model name D<n> when not 5
	diversifierPoolPct: float = 0.10	#6.24, with diversifierShare: share of the universe (least correlated with the picks) the alternative picks come from. Model name P<pct> when not 10
	diversifierWindow: int = 28		#6.24, with diversifierShare: trading days of alternative picks whose votes are summed (like the Blended pick window). Model name W<n> when not 28
	diversifierLookback: int = 63	#6.23, with diversifierShare: trading days of daily returns the correlations are measured over. Model name L<n> when not 63
	diversifierStateShares: str = ''	#6.24, with diversifierShare: sleeve share by market state, e.g. 'MANIA_BREAKING:0.5,POST_MANIA:0.4' - blowoff/geometry (6.25: also leadership STABLE/TRANSITIONAL/ROTATING) labels of the prior day's stored MarketStates (marketStateVersion); several matching = the largest; others use diversifierShare. Model name X(<LABEL><pct>.<...>)
	diversifierPoolLow: float = 0.0	#6.27, with diversifierShare: lower edge of the correlation band - the alternatives come from the stocks ranked between diversifierPoolLow and diversifierPoolPct of the universe by correlation with the picks (least correlated first), skipping the hedges at the bottom. Model name P<low>-<pct> when > 0
	diversifierMomentum: str = 'PC_1Year'	#6.27, with diversifierShare: the column the alternatives are ranked by (DIVERSIFIER_MOMENTUM). Model name M<months> when not PC_1Year
	diversifierDispersionPct: float = 0.0	#6.26, with diversifierShare: the sleeve applies only when the prior day's stored MarketStates dispersion (marketStateVersion) is at or above this percentile of all stored days up to then (expanding, min 250 days); 0 = always. Narrow, stretched leadership is when the sleeve helped (experiments/diversifier/long_state_overlay.py). Model name Q<pct>
	diversifierDispersionYears: int = 0	#Selection 6.67, with diversifierDispersionPct: the gate percentile over the last N years of stored days (N x 252, min 250) instead of all days since 1981; 0 = expanding (production). Model name Y<n>
	diversifierDispersionExit: float = 0.0	#Selection 6.67, with diversifierDispersionPct: hysteresis - once on, the gate stays on while dispersion is at or above this percentile (< diversifierDispersionPct); 0 = none. Model name E<pct>
	marketStateVersion: float = 4.8	#Selection 5.6, AdaptiveConvex only: MarketStates version read (4.7 = two-phase build, _MS47; 6.1: 4.8 = on the point-in-time lists, _MS48, the default from 6.2). filterOption 97 jobs build its raw rows
	dmaWeight: bool = False			#Selection 5.5, blended/adaptive: the vote blend's 200DMA weighting really applied (it never was). Model name _DMA
	blendFilters: str = ''			#Selection 5.3, PM_Blended only: custom blend "10:3,9v:3,4:2,6:1" (Selection.ParseBlend); '' = DEFAULT_BLEND
	volAdjustedRank: bool = False	#Selection 5.1: momentum filters rank on PC_x / Volatility_1Year instead of raw PC_x. Model name gets _VA
	selectionVersion: str = ''		#set by the worker from Selection.SELECTION_VERSION when the run starts (not taken from the queued job); stored in TradeModelComparisons.SelectionVersion
	rebuildBlendedPicks: bool = False	#PM_Blended only: write each day's raw blended picks to PicksBlendedDaily while running (needs useStoredPicks off, pickHistoryWindow > 0, default blend, canonical universe). Overwrites the stored picks
	rebuildMarketStates: bool = False	#AdaptiveConvex only: regenerate the MarketStates rows for every date the run covers (only with the canonical universe: FF + risk filter, no SP500Only/market cap limits)

	# System & Execution
	pickHistoryWindow: int = 28	#28 days is optimal (3/16/26 testing); AdaptiveConvex uses -1 (its own window)
	shopBuyPercent: float = 0.0
	shopSellPercent: float = 0.0
	trimProfitsPercent: float = 0.0
	allocateByPointValue: bool = False
	rateLimitTransactions: bool = False
	rateLimitPct: float = 0.20		#Selection 6.13, with rateLimitTransactions: share of total value sold and bought per day (CONSTANTS.RATE_LIMITING_MAX_TURNOVER_PCT before 6.13). Model name _RL<pct> when not 20%
	swingFraction: float = 0.0		#Selection 6.15: trade around the core (TradingModel.SwingTrade) - share of a held stock sold after a spike and bought back lower. 0 = off. Model name _SW<pct>
	swingDays: int = 5				#6.15: trading days the buy-back limit waits before buying at market (_SW<pct>D<n> when not 5)
	swingSigma: float = 1.0			#6.15: buy-back limit = sale price x (1 - swingSigma x 20-day daily vol x sqrt swingDays) (_SW<pct>K<x> when not 1)
	swingTriggerZ: float = 1.5		#6.17: trim when the prior close is above this 40-day channel z (_SW..Z<x> when not 1.5)
	swingTriggerSpike: float = 1.5	#6.17: or the 5-day rise is above this x 20-day vol x sqrt 5 (_SW..J<x> when not 1.5)
	swingRiskOffOnly: bool = False	#6.17: trim only while the .INX 200-day switch is risk-off (_SW..R)
	pullFraction: float = 0.0		#Selection 6.17: buy the pullbacks (TradingModel.SwingTrade) - share of a held stock bought extra after a drop, funded from the other holdings, sold back higher. 0 = off. Model name _PB<pct>
	pullDays: int = 10				#6.17: trading days the extra lot's limit sell waits before selling at market (_PB..D<n> when not 10)
	pullSigma: float = 0.5			#6.17: limit sell = fill x (1 + pullSigma x 20-day vol x sqrt pullDays) (_PB..K<x> when not 0.5)
	pullTriggerZ: float = 2.0		#6.17: buy when the prior close is below -this 40-day channel z (_PB..Z<x> when not 2)
	pullTriggerDrop: float = 2.0	#6.17: or the 5-day fall is beyond this x 20-day vol x sqrt 5 (_PB..J<x> when not 2)
	pullSkipRiskOff: bool = True	#6.17: no pullback buys while the .INX switch is risk-off (_PB..A = buy in risk-off too)
	pullEntrySigma: float = 0.0		#6.19: 0 = buy at the open (market); > 0 = limit buy at the prior close x (1 - this x 20-day vol), live 2 days, else no trade; funded once it fills (_PB..E<x>)
	stopLossSigma: float = 0.0		#Selection 6.62: trailing stop - sell a held stock at the open when the prior close is more than stopLossSigma x its 20-day daily vol x sqrt 20 below its highest close since bought; 0 = off. Model name _SL<sigma x 10>
	stopLossPct: float = 0.0		#6.62: fixed trailing stop instead (e.g. 0.10 = 10% below the high since bought; Han, Zhou & Zhu 2016 used 10%); 0 = off. Model name _SLP<pct>
	extensionTilt: float = 0.0		#Selection 6.66 _XT: flip of the rejected relative overextension cut (BT028, -3.95): Blended daily vote weight x (1 + extensionTilt) for picks in the top extensionShare of the day's pool by Dist200 (price / 200-day average - 1). 0 = off. Model name _XT<pct>[M]
	extensionShare: float = 0.1		#6.66: the pool share counted as most extended
	extensionManiaOnly: bool = False	#6.66: only on days whose last stored MarketStates labels (before the day) include MANIA_RUNNING / MANIA_BREAKING (model name M)
	reversalTilt: float = 0.0		#Selection 6.65 _SR: short-term reversal weighting at each Blended re-pick - each stock's weight x (1 - reversalTilt x tanh(5-day move in sigma / 2)) (Params.SwingFeatures on the prior closes), stock total unchanged: recent losers up, spikes down (Jegadeesh 1990, Lehmann 1990). 0 = off. Model name _SR<pct>
	bounceExitSigma: float = 0.0	#Selection 6.63 _BX: a stock leaving the picks after a drop (5-day move below -bounceExitTrigger sigma) is sold with a limit at the prior close x (1 + bounceExitSigma x 20-day vol x sqrt bounceExitDays) instead of at the open; unfilled after bounceExitDays trading days it sells at market. 0 = off. Model name _BX<sigma x 10>
	bounceExitDays: int = 5			#6.63: trading days the bounce limit is live; model name D<n> when not 5
	bounceExitTrigger: float = 1.0	#6.63: 5-day drop (in sigma, Params.SwingFeatures) that marks a stock as sold after a drop; 0 = every full exit; model name J<x> when not 1
	stopLossCooldown: int = 28		#6.62: calendar days a stopped stock is kept out of the targets (its weight goes to the other picks); model name C<days> when not 28
	pullFundStretched: bool = False	#6.19: fund the pullback from the other holdings with the highest channel z first (most stretched), not pro rata (_PB..S)
	saveTradeHistory: bool = False	#11/21/26: TradeModel_Trades rows (one per trade, ~20k a run) only when asked; queue --save-trades. Was True and also gated the daily value and results
	useStoredPicks: bool = True	#PM_Blended only: read stored picks from PicksBlendedDaily (_DB, queue --db). Was useDatabase (renamed 11/18/26; column TradeModelComparisons.useStoredPicks)
	saveResults: bool = True	#11/21/26: TradeModel_DailyValue + the TradeModelComparisons row at CloseModel (was unused; default False)
	verbose: bool = False
	
	batchName: str = ''
	processing_minutes: int = 0	
	export_fields = [
		'modelName', 'startDate', 'endDate', 'durationInYears', 'stockCount', 'reEvaluationInterval', 'SP500Only', 'minPercentGain', 'startValue', 'endValue',
		'pickHistoryWindow', 'shopBuyPercent', 'shopSellPercent', 'trimProfitsPercent', 'allocateByPointValue', 'filterOption', 'useStoredPicks','filterByFundamentals', 'rateLimitTransactions','marketCapMin', 'marketCapMax', 'processing_minutes', 'batchName', 'selectionVersion'
	]		
	_NAME_BASE_FILTER_SET = 1		#model names mark settings that differ from the original runs (_FS2, _MS47), not from the defaults
	_NAME_BASE_STATE_VERSION = 4.6
	PIT_STATE_VERSION = 4.8			#Selection 6.1: MarketStates built on the point-in-time lists (Selection.MARKET_STATE_VERSION_PIT)

	def __post_init__(self):		
		self.startDate = pd.to_datetime(self.init_startDate)	 # Trigger the setters to convert types immediately on startup
	@property
	def startDate(self) -> pd.Timestamp:
		return self._startDate
	@startDate.setter
	def startDate(self, value):
		self._startDate = pd.to_datetime(value)	
		self.init_startDate = self._startDate
	@property
	def endDate(self) -> pd.Timestamp: return self.startDate + pd.DateOffset(years=self.durationInYears) 
	def AddModelNameModifiers(self):
		mn = self.modelName
		if mn == '':
			if self.filterOption == 99: mn = f"PM_Blended"
			elif self.filterOption == 98: mn = f"AdaptiveConvex"
			else: mn = f"PM_filter{self.filterOption}"
		if self.filterOption == 99 and self.useStoredPicks: mn += "_DB" 
		if self.filterByFundamentals and not "_FF" in mn: mn += "_FF"
		if not "_HW" in mn:
			if self.pickHistoryWindow > 0: mn += f"_HW{self.pickHistoryWindow}"
			if self.pickHistoryWindow < 0: mn += f"_HWAdaptive"
		if self.filterByFundamentals and not self.riskFilter and not "_NoRF" in mn: mn += "_NoRF"
		if self.filterByFundamentals and self.damageFilter and not "_DMG" in mn: mn += "_DMG"
		if self.pointInTimeUniverse and not "_PIT" in mn: mn += "_PIT"
		if self.universeSize and not "_U" in mn: mn += f"_U{int(self.universeSize)}"
		if self.universeSkip and not "_LS" in mn: mn += f"_LS{int(self.universeSkip)}"
		if self.volAdjustedRank and not "_VA" in mn: mn += "_VA"
		if self.filterOption == 98 and self.adaptiveFilterSet != self._NAME_BASE_FILTER_SET and not "_FS" in mn: mn += f"_FS{self.adaptiveFilterSet}"
		if self.dmaWeight and not "_DMA" in mn: mn += "_DMA"
		if self.filterOption == 98 and self.adaptiveStockCount > 0 and not "_S" + str(self.adaptiveStockCount) in mn: mn += f"_S{self.adaptiveStockCount}"
		if self.filterOption == 99 and self.blendMaxPicks > 0 and not re.search(r"_N\d", mn): mn += f"_N{self.blendMaxPicks}"
		if self.postBearIndexDays > 0 and not "_IX" in mn: mn += f"_IX{self.postBearIndexDays}" + (f"M{self.postBearMinRiskOff}" if self.postBearMinRiskOff != 100 else "") + ("B" if self.postBearIndexFrom == 'bear' else "")
		if self.weightCap > 0 and not "_WC" in mn: mn += f"_WC{self.weightCap:g}"
		if self.diversifierShare > 0 and not "_DV" in mn: mn += f"_DV{int(round(self.diversifierShare * 100))}" + (f"K{self.diversifierCount}" if self.diversifierCount != 5 else "") + (f"D{self.diversifierDaily}" if self.diversifierDaily != 5 else "") + (f"P{int(round(self.diversifierPoolLow * 100))}-{int(round(self.diversifierPoolPct * 100))}" if self.diversifierPoolLow > 0 else f"P{int(round(self.diversifierPoolPct * 100))}" if abs(self.diversifierPoolPct - 0.10) > 1e-9 else "") + (f"M{DIVERSIFIER_MOMENTUM[self.diversifierMomentum]}" if self.diversifierMomentum != "PC_1Year" else "") + (f"W{self.diversifierWindow}" if self.diversifierWindow != 28 else "") + (f"L{self.diversifierLookback}" if self.diversifierLookback != 63 else "") + (f"Q{int(round(self.diversifierDispersionPct * 100))}" if self.diversifierDispersionPct > 0 else "") + (f"Y{self.diversifierDispersionYears}" if self.diversifierDispersionPct > 0 and self.diversifierDispersionYears > 0 else "") + (f"E{int(round(self.diversifierDispersionExit * 100))}" if self.diversifierDispersionPct > 0 and self.diversifierDispersionExit > 0 else "") + (f"X({'.'.join(sorted(k + str(int(round(v * 100))) for k, v in DiversifierStateShares(self.diversifierStateShares).items()))})" if self.diversifierStateShares else "")
		if self.filterOption == 98 and self.marketStateVersion != self._NAME_BASE_STATE_VERSION and not "_MS" in mn: mn += "_MS" + str(self.marketStateVersion).replace(".", "")
		if self.filterOption == 98 and self.postManiaDays > 0 and not "_PMD" in mn: mn += f"_PMD{self.postManiaDays}"
		if self.filterOption == 98 and self.maniaGapPct > 0 and not "_MG" in mn: mn += f"_MG{int(round(self.maniaGapPct * 100))}"
		if self.filterOption == 98 and self.meltupSpread and not "_MU" in mn: mn += "_MU"
		if self.clusterCap > 0 and not "_CC" in mn: mn += f"_CC{int(round(self.clusterCap * 100))}" + (f"R{int(round(self.clusterCorr * 10))}" if abs(self.clusterCorr - 0.6) > 1e-9 else "") + {'': '', 'cash': '', 'others': 'O', 'sleeve': 'S'}.get(self.clusterExcess, self.clusterExcess)
		if self.skipMonth and not "_SK1" in mn: mn += "_SK1"
		if self.filterOption == 99 and self.dvolTilt > 0 and not "_DT" in mn: mn += f"_DT{int(round(self.dvolTilt * 100))}"
		if self.momentumSort and not "_SM" in mn: mn += "_SM" + {"PC_9Month": "9", "PC_6Month": "6", "PC_3Month": "3"}[self.momentumSort]
		if self.riskOffExposure < 1.0 and not "_RO" in mn: mn += f"_RO{int(round(self.riskOffExposure * 100))}" + ("L" if self.riskOffSignal == 'leaders' else "") + (f"S{self.riskOffSmooth}" if self.riskOffSmooth > 0 else "")
		if self.riskOffDipShare > 0 and not "_RD" in mn: mn += f"_RD{int(round(self.riskOffDipShare * 100))}" + (f"T{self.riskOffDipPull:g}" if abs(self.riskOffDipPull - 1.0) > 1e-9 else "") + (f"N{self.riskOffDipNames}" if self.riskOffDipNames != 10 else "") + (f"X{int(round(self.riskOffDipStop * 100))}" if abs(self.riskOffDipStop - 0.10) > 1e-9 else "")
		if self.filterOption == 98 and self.residualVote and not "_RV" in mn: mn += "_RV"
		if self.filterOption == 98 and self.adaptiveFilterMap and not "_FM" in mn: mn += "_FM" + "_".join(f"{a}-{b or 0}" for a, b in (x.split('>') for x in self.adaptiveFilterMap.split(',')))
		if self.residualShare > 0 and not "_RM" in mn: mn += f"_RM{int(round(self.residualShare * 100))}" + (f"K{self.residualCount}" if self.residualCount != 5 else "")
		if self.riskOffCashAsset and not "_CA" in mn: mn += "_CA" + {'tbill': 'TB', 'bond7': 'B7'}.get(self.riskOffCashAsset, self.riskOffCashAsset) + (f"T{self.riskOffBondTrend}" if self.riskOffCashAsset == 'bond7' and self.riskOffBondTrend != 200 else "")
		if self.idleCashAsset and not "_IC" in mn: mn += "_IC" + {'tbill': 'TB', 'bond7': 'B7'}.get(self.idleCashAsset, self.idleCashAsset)
		if self.profitScreen > 0 and not re.search(r"_GP\d", mn): mn += f"_GP{int(round(self.profitScreen * 100))}"
		if self.strictData and not "_SD(" in mn: mn += f"_SD({'.'.join(sorted(c.strip().lower() for c in self.strictData.split(',') if c.strip()))})"
		if self.volTarget > 0 and not "_VT" in mn: mn += f"_VT{int(round(self.volTarget * 100))}" + (f"L{self.volLookback}" if self.volLookback != 21 else "") + (f"X({'.'.join(sorted(c.strip().upper() for c in self.volTargetOff.split(',') if c.strip()))})" if self.volTargetOff else "")
		if self.SP500Only and not "_SP500" in mn: mn += "_SP500"
		if self.allocateByPointValue and not "_PVA" in mn: mn += "_PVA"
		if self.rateLimitTransactions and not "_RL" in mn:  mn += "_RL" + (f"{int(round(self.rateLimitPct * 100))}" if abs(self.rateLimitPct - 0.20) > 1e-9 else "")
		if self.swingFraction > 0 and not "_SW" in mn: mn += f"_SW{int(round(self.swingFraction * 100))}" + (f"D{self.swingDays}" if self.swingDays != 5 else "") + (f"K{self.swingSigma:g}" if abs(self.swingSigma - 1.0) > 1e-9 else "") + (f"Z{self.swingTriggerZ:g}" if abs(self.swingTriggerZ - 1.5) > 1e-9 else "") + (f"J{self.swingTriggerSpike:g}" if abs(self.swingTriggerSpike - 1.5) > 1e-9 else "") + ("R" if self.swingRiskOffOnly else "")
		if self.reversalTilt > 0 and not "_SR" in mn: mn += f"_SR{int(round(self.reversalTilt * 100))}"
		if self.extensionTilt > 0 and not "_XT" in mn: mn += f"_XT{int(round(self.extensionTilt * 100))}" + (f"S{int(round(self.extensionShare * 100))}" if abs(self.extensionShare - 0.1) > 1e-9 else "") + ("M" if self.extensionManiaOnly else "")
		if self.bounceExitSigma > 0 and not "_BX" in mn: mn += f"_BX{int(round(self.bounceExitSigma * 10))}" + (f"D{self.bounceExitDays}" if self.bounceExitDays != 5 else "") + (f"J{self.bounceExitTrigger:g}" if abs(self.bounceExitTrigger - 1.0) > 1e-9 else "")
		if (self.stopLossSigma > 0 or self.stopLossPct > 0) and not "_SL" in mn: mn += (f"_SL{int(round(self.stopLossSigma * 10))}" if self.stopLossSigma > 0 else f"_SLP{int(round(self.stopLossPct * 100))}") + (f"C{self.stopLossCooldown}" if self.stopLossCooldown != 28 else "")
		if self.pullFraction > 0 and not "_PB" in mn: mn += f"_PB{int(round(self.pullFraction * 100))}" + (f"D{self.pullDays}" if self.pullDays != 10 else "") + (f"K{self.pullSigma:g}" if abs(self.pullSigma - 0.5) > 1e-9 else "") + (f"Z{self.pullTriggerZ:g}" if abs(self.pullTriggerZ - 2.0) > 1e-9 else "") + (f"J{self.pullTriggerDrop:g}" if abs(self.pullTriggerDrop - 2.0) > 1e-9 else "") + ("" if self.pullSkipRiskOff else "A") + (f"E{self.pullEntrySigma:g}" if self.pullEntrySigma > 0 else "") + ("S" if self.pullFundStretched else "")
		if self.regulatoryFees and not "_RF" in mn: mn += "_RF"
		if self.invVolWeight > 0 and not "_IV" in mn: mn += f"_IV{int(round(self.invVolWeight * 100))}"
		if self.staggerTranches > 1 and not "_ST" in mn: mn += f"_ST{self.staggerTranches}" + ("E" if self.staggerEvents else "")
		if 0 <= self.repickWeekday <= 4 and not "_WD" in mn: mn += "_WD" + ("Mon","Tue","Wed","Thu","Fri")[self.repickWeekday]
		if self.tradeBand > 0 and not "_NB" in mn: mn += f"_NB{self.tradeBand * 100:g}"
		if self.adaptiveWindows and not "_AW" in mn: mn += "_AW" + self.adaptiveWindows.replace(',', '-')
		if self.voteHalfLife > 0 and not "_VH" in mn: mn += f"_VH{self.voteHalfLife:g}"
		if self.rankBuffer > 0 and not "_RB" in mn: mn += f"_RB{self.rankBuffer}"
		if self.betaTest > 0 and not "_BT" in mn: mn += f"_BT{self.betaTest:03d}"
		if self.sameDayParts and not "_LA" in mn: mn += "_LA" + ''.join(sorted(self.sameDayParts.upper()))
		if self.tradeDelay and not "_TD" in mn: mn += f"_TD{int(self.tradeDelay)}"
		if self.tradeCostPct > 0 and not "_TC" in mn: mn += f"_TC{int(round(self.tradeCostPct * 10000))}"
		if self.trimProfitsPercent > 0 and not "_TP" in mn:  mn += f"_TP{self.trimProfitsPercent}"
		if self.shopBuyPercent > 0 and not "_SB" in mn:  mn += f"_SB{self.shopBuyPercent}"
		if self.shopSellPercent > 0 and not "_SS" in mn:  mn += f"_SS{self.shopSellPercent}"
		self.modelName = mn

	@classmethod
	def Production(cls, model: str) -> 'TradeModelParams':
		"""The live settings: what PicksAdaptiveDaily / PicksBlendedDaily are built with (StockPicker.UpdateStoredPicks)
		and ModelPastFewYears runs. Both models: fully out of stocks while .INX is more than 2% below its 200-day average (riskOffExposure 0
		since 12/2/26), smoothed over 10 trading days (riskOffSmooth: cash share in 5% steps), the risk-off money in 7-year Treasuries or T-bills,
		volatility target 40%, diversifier sleeve and cluster cap. adaptive = FS2 on 4.8 states, conviction stock count; blended = DEFAULT_BLEND
		(6.57: 1.3.9.9), 28-day window, + downside-volatility tilt and pullback buys (6.64). Both on the point-in-time lists (6.2).
		12/2/26: both fully to cash while risk-off (riskOffExposure 0.0, smoothed 10 days; 6.21 tests: S10 beat S5 and S20 for both;
		adaptive RO0S10 vs RO50S10 1980-2024 24.0/-45% vs 24.3/-53%, 2000-25 17.1/-41% vs 16.0/-51%; blended RO0S10 vs none
		1980-2024 22.1/-50% vs 21.6/-76%, 2000-25 14.0/-51% vs 9.9/-76%). Blended's cash is applied to the live picks after the
		28-day window and top 15 (Selection.UpdateLivePicks); PicksBlendedDaily stays un-windowed and cash-free.
		A change here must also reach the live refresh: PriceDatabaseUpdate.RefreshPricesWorkingSet -> UpdateStoredPicks ->
		sp_UpdateBlendedPicks -> PicksBlended / PicksAdaptive (rpt_TickersWorkingSet). Check each new setting is applied there."""
		p = cls()
		if model == 'adaptive':
			p.filterOption, p.riskOffExposure, p.riskOffSmooth = 98, 0.0, 10	#12/2/26: 0.5 -> 0.0
		elif model == 'blended':
			p.filterOption, p.riskOffExposure, p.riskOffSmooth = 99, 0.0, 10	#12/2/26: was fully invested
		else:
			raise ValueError(f"TradeModelParams.Production: unknown model {model!r} (adaptive / blended)")
		#12/4/26 (Selection 6.33): diversifier sleeve gated on dispersion (_DV50P40Q90) + correlation-cluster cap (_CC35), both models.
		#1980-2024 AC 25.2/-43.7/0.96 vs 24.0/-45.2/0.88, PMB 24.5/-47.9/0.92 vs 22.1/-50.4/0.80; sleeve edge survives costs (_RF_TC10).
		#Adaptive: applied inside GetAdaptiveConvexPicks (PicksAdaptiveDaily). Blended: applied to the live picks after the 28-day
		#window and top 15 (UpdateLivePicks; sleeve votes in PicksAlternativeDaily); PicksBlendedDaily stays raw.
		p.diversifierShare, p.diversifierPoolPct, p.diversifierDispersionPct = 0.5, 0.4, 0.9
		p.clusterCap = 0.35
		#12/8/26 (Selection 6.37): risk-off cash in 7-year Treasuries while they are above their 200-day average, T-bills otherwise
		#(_CAB7, 6.36). 1980-2024 AC 27.3/-43.7/1.02 vs 25.2/-43.7/0.96, PMB 26.6/-47.9/0.97 vs 24.5/-47.9/0.92. Backtests hold the
		#synthetic .UST7TR / .TBILLTR (RiskOffAssets, rebuilt by the daily refresh); the live picks hold IEF / BIL (UpdateLivePicks).
		p.riskOffCashAsset = 'bond7'
		#12/9/26 (Selection 6.46): volatility target 40% both models (_VT40; 1980-2024 AC 27.3/-39.7 vs 27.3/-43.7, PMB 26.3/-41.3 vs
		#26.6/-47.9; 4 short windows +0.8/+0.7 CAGR, 2-4 pts lower drawdown). Live: Selection._live_vol_target (the current picks'
		#21-day volatility). Adaptive vote windows by leadership state 34/18/10 (_AW34-18-10, 4 windows +1.5 CAGR vs the ~26-day
		#window with daily votes, lower drawdown); prior-day picks and daily votes are fixed code from 6.46.
		p.volTarget = 0.4
		#12/11/26 (Selection 6.51): adaptive vote windows 34/18/10 DROPPED - on 5 start dates x 4 windows they added +0.4/yr (11 of 20
		#runs, t 0.7; all from 2015-23, -1.6 in 1990): the single-start +1.5 was start-date luck. Back to the ~26-day velocity window.
		#12/18/26 (Selection 6.64): Blended adds the downside-volatility tilt at full strength (_DT100, 6.60) and pullback buys (_PB30Z99,
		#6.17: 30% more of a held stock after a 5-day fall beyond 2 sigma, sold at +0.5 sigma x sqrt 10 or after 10 days; not while
		#risk-off). Method v3, 5 days, costs on: +1.50/yr t 3.95, eras +1.72/+1.38, CE2 +1.36; 20 bps costs +1.28; hold-out _LS400 +0.10.
		#The tilt is in PicksBlendedDaily (UpdateStoredPicks); the pullback trades are flagged live in LiveTradeFlags (_live_trade_flags).
		if model == 'blended': p.dvolTilt, p.pullFraction, p.pullTriggerZ = 1.0, 0.3, 99.0
		p.useStoredPicks = False
		return p

	def IsCanonicalUniverse(self) -> bool:
		"""The universe stored states and picks are built on (top 250 by sp_GetTickerList with filter by fundamentals and
		the risk filter, point-in-time lists, nothing narrower). Only runs on it may write PicksBlendedDaily or PicksAdaptiveDaily
		(MarketStates: IsStateUniverse)."""
		return self.filterByFundamentals and self.riskFilter and not self.damageFilter and self.pointInTimeUniverse and not self.SP500Only and self.marketCapMin == 0 and self.marketCapMax == 0 and not self.universeSkip	#6.2: _PIT adopted; 6.59: not the hold-out universe

	def IsStateUniverse(self) -> bool:
		"""6.1: the universe the states of marketStateVersion are built on: the canonical list, point-in-time for 4.8+.
		Only runs on it may save or rebuild those MarketStates rows."""
		pit = self.marketStateVersion >= self.PIT_STATE_VERSION
		return self.filterByFundamentals and self.riskFilter and not self.damageFilter and self.pointInTimeUniverse == pit and not self.SP500Only and self.marketCapMin == 0 and self.marketCapMax == 0 and not self.universeSkip

	def RebuildMarketStatesProblem(self) -> str:
		"""Why rebuildMarketStates can't be honoured ('' = it can)."""
		if not self.IsStateUniverse(): return "only a run with filter by fundamentals + risk filter on, no damage filter/SP500Only/market cap limits, and _PIT exactly when the state version is 4.8+ may rebuild the states"
		return ''

	def RebuildBlendedPicksProblem(self, customBlend: bool = False) -> str:
		"""Why rebuildBlendedPicks can't be honoured ('' = it can): PicksBlendedDaily holds the default blend on the
		canonical universe, computed every trading day (rolling window), and can't be rebuilt while being read."""
		if not self.IsCanonicalUniverse() or self.volAdjustedRank: return "needs filter by fundamentals + risk filter on, no damage filter/_VA/SP500Only/market cap limits"
		if self.useStoredPicks: return "can't rebuild the stored picks while reading them (useStoredPicks)"
		if abs(self.dvolTilt - TradeModelParams.Production('blended').dvolTilt) > 1e-9: return "the stored picks are the production blend with the production _DT tilt (6.64)"
		if self.pickHistoryWindow <= 0: return "needs pickHistoryWindow > 0 (daily picks)"
		if customBlend: return "needs the default blend"
		return ''

	def PrepareAdaptiveRun(self):
		"""Fixed AdaptiveConvex settings (filterOption 98, its own pick window, no point-value allocation) and its name."""
		self.filterOption, self.allocateByPointValue, self.pickHistoryWindow = 98, False, -1
		self.modelName = "AdaptiveConvex_v4.6_BF"
		self.AddModelNameModifiers()

	def PrepareBlendedRun(self, blendName: str):
		"""Fixed PM_Blended settings and its name; the blend is only named when picks are computed (stored picks carry
		whatever blend they were built with)."""
		self.filterOption, self.allocateByPointValue = 99, False
		self.modelName = "PM_Blended" + ("" if self.useStoredPicks else f"_({blendName})")
		self.AddModelNameModifiers()

	def PreparePriceMomentumRun(self):
		self.modelName = ''
		self.AddModelNameModifiers()

@dataclass
class TradeModelPerformanceMetrics(SQLFriendlyMixin):
	# --- Core ---
	batchName: str = ''
	startValue: int = 0
	endValue: int  = 0
	startDate:  pd.Timestamp = None 
	endDate:  pd.Timestamp = None 
	durationInYears: int = 0
	total_gain: float = 0.0
	cagr: float = 0.0
	annualized_vol: float = 0.0
	sharpe_ratio: float = 0.0	#mean daily return / its sd x sqrt(252), risk-free 0
	sharpe_tbill: float = None	#12/19/26: the standard Sharpe: daily returns minus the .TBILLTR (3-month T-bill) daily return; None when the series is missing
	calmar_ratio: float = 0.0

	# --- Drawdowns ---
	max_drawdown: float = 0.0
	max_drawdown_start: pd.Timestamp = None 
	max_drawdown_low: pd.Timestamp = None 
	max_drawdown_end: Optional[pd.Timestamp] = None 
	max_drawdown_duration: int = 0

	avg_drawdown: float = 0.0
	dd_95pct: float = 0.0
	dd_99pct: float = 0.0
	pct_time_in_drawdown: float = 0.0

	avg_drawdown_duration: float = 0.0
	median_drawdown_duration: float = 0.0

	avg_recovery_days: float = 0.0
	median_recovery_days: float = 0.0
	max_recovery_days: int = 0

	# --- Calendar effects ---
	worst_jan_drawdown_year: int = 0
	worst_jan_drawdown_value: float = 0.0
	years_negative: int = 0

	# --- Convexity / tail behavior ---
	return_concentration_10pct: float = 0.0
	return_concentration_20pct: float = 0.0
	best_1yr_return: float = 0.0
	best_3yr_cagr: float = 0.0

	# --- Adaptive diagnostics ---
	avg_convex_weight: float = 0.0
	std_convex_weight: float = 0.0
	pct_time_convex_dominant: float = 0.0
	export_fields = [
		'startDate', 'endDate', 'durationInYears', 'total_gain', 'cagr', 'annualized_vol', 'sharpe_ratio', 'sharpe_tbill', 'calmar_ratio',
		'max_drawdown', 'max_drawdown_start', 'max_drawdown_low', 'max_drawdown_end', 'max_drawdown_duration', 'avg_drawdown','dd_95pct','dd_99pct', 'pct_time_in_drawdown', 'avg_drawdown_duration', 'median_drawdown_duration',
		'avg_recovery_days','median_recovery_days', 'max_recovery_days', 'worst_jan_drawdown_year', 'worst_jan_drawdown_value', 'years_negative',
		'return_concentration_10pct','return_concentration_20pct','best_1yr_return', 'best_3yr_cagr', 'avg_convex_weight','std_convex_weight', 'pct_time_convex_dominant', 'batchName'
	]


#11/22/26: swing signal features for the trading engine (TradingModel.SwingTrade). 12/2/26: the stored-picks trade flags
#(SwingFlags, SwingFlag, SwingLimitPcts) were removed
SWING_WINDOW = 40	#channel regression window
#6.24 TradeModelParams.diversifierStateShares: blowoff and geometry labels of the stored MarketStates (as Selection.VOL_TARGET_OFF_LABELS)
DIVERSIFIER_STATE_LABELS = {'NONE', 'QUIET_MELTUP', 'MANIA_RUNNING', 'MANIA_BREAKING', 'POST_MANIA', 'LINEAR', 'MIXED', 'CONVEX'}
DIVERSIFIER_MOMENTUM = {'PC_1Year': 12, 'PC_9Month': 9, 'PC_6Month': 6, 'PC_3Month': 3}	#6.27 diversifierMomentum columns -> months in the model name
DIVERSIFIER_LEADERSHIP_LABELS = {'STABLE', 'TRANSITIONAL', 'ROTATING'}	#6.25: leadership_state labels (need Selection 6.25 workers)
DIVERSIFIER_STATE_LABELS |= DIVERSIFIER_LEADERSHIP_LABELS
def DiversifierStateShares(text: str) -> dict:
	"""6.24: 'MANIA_BREAKING:0.5,POST_MANIA:0.4' -> {label: share}. An unknown label or a share outside 0-1 raises, so a typo can't
	run as the plain sleeve."""
	out = {}
	for item in (text or '').split(','):
		if not item.strip(): continue
		label, _, share = item.partition(':')
		label = label.strip().upper()
		if label not in DIVERSIFIER_STATE_LABELS: raise ValueError(f"diversifierStateShares: unknown label {label}; known: {sorted(DIVERSIFIER_STATE_LABELS)}")
		v = float(share)
		if not 0 <= v <= 1: raise ValueError(f"diversifierStateShares: share {v} for {label} is not in 0-1")
		out[label] = v
	return out

def SwingFeatures(closes) -> Optional[tuple]:
	"""(20-day daily vol, 40-day channel z, 5-day move in sigma) from the closes BEFORE the signal day (at least
	SWING_WINDOW + 1, the last one the prior close), or None. z = (log close - 40-day log regression line) / residual sd."""
	c = np.asarray(closes, dtype=float)[-(SWING_WINDOW + 1):]
	if len(c) < SWING_WINDOW + 1 or not np.all(np.isfinite(c)) or np.any(c <= 0): return None
	lc = np.log(c)
	r = np.diff(lc)
	vol = float(np.std(r[-20:], ddof=1))
	if not vol > 0: return None
	y = lc[1:]
	x = np.arange(SWING_WINDOW, dtype=float)
	xm = x.mean()
	b = float(((y - y.mean()) * (x - xm)).sum() / ((x - xm) ** 2).sum())
	resid = y - (y.mean() + b * (x - xm))
	sd = float(resid.std(ddof=2))
	z = float(resid[-1] / sd) if sd > 0 else 0.0
	move5 = float((lc[-1] - lc[-6]) / (vol * np.sqrt(5)))
	return vol, z, move5
