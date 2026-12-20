import numpy as np, pandas as pd, time
from collections import OrderedDict
from types import SimpleNamespace
import _classes.Constants as CONSTANTS
from datetime import date, datetime, timedelta
from dataclasses import dataclass
from typing import Optional, Dict
from tqdm import tqdm
from _classes.Utility import *
from _classes.Prices import PriceSnapshot, PricingData
from _classes.Params import TradeModelParams, DiversifierStateShares, DIVERSIFIER_MOMENTUM
from _classes.DataIO import PTADatabase
from _classes.TickerLists import TickerLists

ADAPTIVE_WARMUP_DAYS = 60 		# small, deterministic warmup for the convex engine
CASH_RESULT = pd.DataFrame(columns=['TargetHoldings', 'Point_Value'])
CASH_RESULT.loc[CONSTANTS.CASH_TICKER] = {'TargetHoldings': 1.0, 'Point_Value': 0}
CASH_RESULT.index.name = 'Ticker'
MODE_CONVEX_FULL   = "CONVEX_FULL"
MODE_CONVEX_STABLE = "CONVEX_STABLE"
MODE_CONVEX_LATE   = "CONVEX_LATE"
MODE_BLENDED       = "BLENDED"
MODE_DEFENSIVE     = "DEFENSIVE"
MODE_TRANSITION = "TRANSITION"
SELECTION_VERSION = "6.67"		# see the version list in the change log; stored with every backtest result
#6.53: base_filter thresholds (None = rule off). A beta test (dbo.BetaTests, laptop DB only, Params.betaTest) overrides them by key
BASE_FILTER_DEFAULTS = {'bf_pc9m_min': 0.0, 'bf_logdd_min': -0.5, 'bf_maxloss_min': -0.6, 'bf_path_max': 2.0, 'bf_damage_max': 0.5, 'bf_ema_min': -0.05,
	#6.54 candidate rules, off by default (a missing value passes): MaxRet21 = largest 1-day gain in a month, MaxLossZ = worst month / monthly volatility,
	#VolTrend = 3-month / 1-year average volume, BreakdownDays10 = heavy-volume down days in 2 weeks, Dist200 = price / 200-day average - 1
	'bf_maxret21_max': None, 'bf_maxlossz_min': None, 'bf_voltrend_max': None, 'bf_breakdown_max': None, 'bf_dist200_max': None,
	'bf_dist200_states': None,	#6.55: [blowoff labels]: the Dist200 rule applies only on days whose stored market state (known at the open) has one of them
	'bf_damage_exempt_trend': False,	#True: DamageScore rule skipped for stocks above their 200-day average with a rising 6-month trend (recovering)
	'bf_rel': None}	#{column: share}: also exclude the worst share of the day's pool on that column (relative rule; pair with the absolute one set to None)
BF_REL_HIGHER_BETTER = {'PC_9Month', 'LogDrawdown', 'MaxLoss_1Year', 'PC_1Month3WeekEMA', 'MaxLossZ'}
BF_REL_LOWER_BETTER = {'PathologyScore', 'DamageScore', 'MaxRet21', 'VolTrend', 'Dist200'}
VOL_RANK_FLOOR = 0.10			# volAdjustedRank: volatility below this counts as this (stops near-flat series ranking first)
MARKET_STATE_VERSION_2PHASE = 4.7	# 5.6: two-phase build (BuildMarketStatesRaw + DeriveMarketStates); runs read it with marketStateVersion 4.7
MARKET_STATE_VERSION_PIT = TradeModelParams.PIT_STATE_VERSION	# 6.1: 4.8 = two-phase build on the point-in-time lists
MARKET_STATE_VERSION = 4.6		# 4.6: warmup from stored states, trading-day calendar, row-based history window, blow-off detection
CLUSTER_LOOKBACK = 63			# 6.31 _CC: trading days of daily returns for the pick correlations
CLUSTER_EXCESS = ('cash', 'others', 'sleeve')	# 6.39 TradeModelParams.clusterExcess
#6.35 _RD risk-off dip sleeve: the rubber-band stress of experiments/stress_index_study.py (12/7/26). Distance of the log price from
#its 20- and 100-day averages in volatility units (60-day daily log-return sd x sqrt(window)), non-linear (z|z|), x 0..2 by whether
#the average is chasing the price (0) or moving away from it (2) over 10 days, short term weighted 0.67. Scales from the 1990-2026
#S&P panel: pooled sd of the chase terms, sd of the stress among the top momentum fifth (0.184 on 1990-2007 alone).
DIP_SHORT, DIP_LONG, DIP_VOL, DIP_CHASE_LAG = 20, 100, 60, 10
DIP_W_SHORT, DIP_W_LONG = 0.67, 0.33
DIP_CHASE_SCALE = {DIP_SHORT: 0.385, DIP_LONG: 0.079}
DIP_PULL_SCALE = 0.189
DIP_MOMENTUM_PCT = 0.80			# the sleeve picks from the top 20% of the universe by PC_1Year
DIP_MIN_NAMES = 3				# fewer qualifying names = no sleeve

def RubberBandPull(close: pd.DataFrame) -> pd.Series:
	"""6.35: each column's rubber-band pull at the last row, in standard deviations (DIP_PULL_SCALE); + = the band pulls the price
	up (stretched below its averages), - = down. close: date x ticker closes ending on the signal day; needs DIP_LONG +
	DIP_CHASE_LAG rows (columns without them come back NaN)."""
	c = close.astype(float).where(close > 0)
	lc = np.log(c)
	sig = lc.diff().rolling(DIP_VOL, min_periods=40).std().iloc[-1]
	stress = 0.0
	for n, w in ((DIP_SHORT, DIP_W_SHORT), (DIP_LONG, DIP_W_LONG)):
		ma = c.rolling(n, min_periods=n).mean()
		unit = sig * np.sqrt(n)
		z = (lc.iloc[-1] - np.log(ma.iloc[-1])) / unit
		chase = np.sign(z) * np.log(ma.iloc[-1] / ma.iloc[-1 - DIP_CHASE_LAG]) / unit
		amp = 2 / (1 + np.exp(2 * chase / DIP_CHASE_SCALE[n]))
		stress = stress + w * z * z.abs() * amp
	return (-stress / DIP_PULL_SCALE).replace([np.inf, -np.inf], np.nan)
STATE_HISTORY_ROWS = 2520		# ~10 trading years; used for the warmup preload, history trim and all percentiles
STATE_HISTORY_MIN_ROWS = 250	# below this, disp_pct/dvol_z stay neutral (early 1980s)
UNIVERSE_SIZE_WARN = 200		# universe below this is a data flag (missing prices), not a regime signal
UNIVERSE_SIZE_MIN = 170			# 4.6-P: the state build stops (assert) if the universe is ever smaller than this
ROBUST_DISPERSION = False		# True = IQR of log 1y returns; changes every dispersion threshold, re-tune before enabling
BLOWOFF_MELTUP_PCT = 0.90		# QUIET_MELTUP: dispersion percentile >= this ...
BLOWOFF_MELTUP_DVOL_Z = -0.5	# ... and downside-vol z-score <= this
BLOWOFF_MANIA_PCT = 0.85		# VOLATILE_MANIA: dispersion percentile >= this ...
BLOWOFF_MANIA_DVOL_Z = 1.5		# ... and downside-vol z-score >= this
BLOWOFF_MANIA_MIN_STOCKS = 11	# MANIA_RUNNING (and plain mania when the split is off)
BLOWOFF_MELTUP_MIN_STOCKS = 13
BLOWOFF_MELTUP_FILTERS = [1,3,3,9,8,8]	# used only if USE_MELTUP_RESPONSE
# --- 4.6-G..L switches and settings (round numbers on purpose: few episodes, avoid fitting 2000)
USE_MANIA_SPLIT = True
USE_BLOWOFF_STOCK_FLOORS = True
USE_MANIA_WEIGHT_CAP = True
USE_BREAKING_SHORT_WINDOW = True
USE_BREAKING_FILTERS = True
USE_MELTUP_RESPONSE = False		# QUIET_MELTUP did not replicate in v4.6 (1980-2010): log only
MANIA_BREAK_OFF_HIGH = 0.80		# mania + dispersion < 80% of its 63-day high -> MANIA_BREAKING
DISP_HIGH_LOOKBACK_ROWS = 63
POST_MANIA_DAYS = 126			# trading days after the last mania day treated as POST_MANIA
MANIA_BREAKING_MIN_STOCKS = 13
POST_MANIA_MIN_STOCKS = 11
MANIA_RUNNING_MAX_WEIGHT = 0.15
MANIA_BREAKING_MAX_WEIGHT = 0.10
MANIA_BREAKING_WINDOW = 14		# vote window (days) while a mania is breaking; normal is 18-34
MANIA_BREAKING_FILTERS = [1,3,3,9,8]	# existing most-defensive blend (LINEAR/TRANSITIONAL)
NO_MANIA_DAYS = 99999
def ParseFilterMap(text: str) -> dict:
	"""6.58: '6>9,4>' -> {6: 9, 4: None} (adaptive execution filter swaps / drops, TradeModelParams.adaptiveFilterMap)."""
	out = {}
	for part in (text or '').replace(' ', '').split(','):
		if not part: continue
		if '>' not in part: raise ValueError(f"adaptiveFilterMap item {part!r}: expected 'from>to' or 'from>'")
		a, b = part.split('>', 1); out[int(a)] = int(b) if b else None
	return out

DEFAULT_BLEND = [(1,3),(3,3),(9,3),(9,3)]		#6.57 (12/14/26): 6:1 dropped (was [(1,3),(3,3),(9,3),(9,3),(6,1)] = 1.3.9.9.6). 20 dates +1.11/yr t 3.4 17/20,
		#out-of-sample 1980/1993/2003/2020 10/12 better (+1.22 t 5.3 over all 32), 45-yr 1980-2025 +1.05 on 4/4 start dates, same drawdown
ADAPTIVE_BLEND_VOTERS = [(1,3),(3,3),(9,3),(9,3),(6,1)]	#6.57: AdaptiveConvex keeps the old blend's voters (its votes were never re-tested without 6:1)
#5.7: settings the stored picks tables are built with (UpdateStoredPicks: RefreshPricesWorkingSet and the queued rebuild).
#Changing either one means regenerating that table's history (queue_backtest.py --stored-picks), or old and new rows differ.
ADAPTIVE_FIXED_FILTERS = (1, 3, 3, 9, 9, 8)	#6.61 _FS0: the set-1 default list (contracting, linear/mixed stable)
PRODUCTION_BLEND = DEFAULT_BLEND		#PicksBlendedDaily (also what --db backtests read)
ADAPTIVE_VOTE_KEEP_DAYS = 60		#6.45: calendar days of adaptive votes kept (windows up to 41 trading days; 6.46: always, backtests and stored picks)
SAME_DAY_PARTS = {'M': 'momentum rows', 'S': 'adaptive market state', 'D': 'diversifier sleeve windows', 'C': 'cluster cap windows', 'V': 'inverse-vol windows', 'R': 'risk-off dip sleeve'}	#6.46 TradeModelParams.sameDayParts (diagnostic)
STORED_PICKS_WARMUP_DAYS = 60		#calendar days replayed before the first written adaptive date (vote window <= 34 trading days * 1.4484)
STORED_PICKS_RECENT_DAYS = 14		#days this recent are only written when STORED_PICKS_MIN_COVERAGE of the universe has a price for them
STORED_PICKS_MIN_COVERAGE = 0.97	#(the refresh downloads the universe's prices first; 2026-11-17: 244 of 250 had one)
VA_FILTER_OFFSET = 100		#5.3: filter id + 100 = that filter ranked on return / volatility (like _VA, for one filter only)
BLEND_FILTER_IDS = {1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}	#6.59: + 18	#filters a custom blend may use ('v' = vol-adjusted, momentum-sorted filters only)
VA_CAPABLE_FILTERS = {1, 2, 3, 4, 6, 7, 8, 9}
NEW_LEADER_DAYS = 126		#6.56 filter 17: trading days after a bear market's re-entry (bear = 100+ risk-off days of the .INX 200-day switch) it votes
NEW_LEADER_MIN_BEAR = 100

def VersionKey(v) -> tuple:
	#'5.10' > '5.9': compare versions as integer tuples. Empty/None = (0,)
	try: return tuple(int(x) for x in str(v).strip().split('.')) if v not in (None, '') else (0,)
	except ValueError: return (0,)

def ParseBlend(text: str) -> list:
	#"10:3,9v:3,4:2,6:1" -> [(10,3),(109,3),(4,2),(6,1)]. 'v' after a filter id = vol-adjusted ranking for that filter
	result = []
	for part in str(text).replace(' ', '').split(','):
		if not part: continue
		fid, _, count = part.partition(':')
		va = fid.lower().endswith('v')
		fid = int(fid[:-1] if va else fid)
		if fid not in BLEND_FILTER_IDS: raise ValueError(f"blend: unknown filter {fid} (allowed {sorted(BLEND_FILTER_IDS)})")
		if va and fid not in VA_CAPABLE_FILTERS: raise ValueError(f"blend: filter {fid} doesn't rank on return, 'v' doesn't apply")
		n = int(count) if count else 3
		if n <= 0: raise ValueError("blend: stock count must be > 0")
		result.append((fid + VA_FILTER_OFFSET if va else fid, n))
	if not result: raise ValueError("blend: no filters given")
	return result

def BlendName(filterOptions: list) -> str:
	#[(10,3),(109,3),(4,2)] -> "10-3.9v-3.4-2"
	return ".".join(f"{f - VA_FILTER_OFFSET}v-{n}" if f >= VA_FILTER_OFFSET else f"{f}-{n}" for f, n in filterOptions)

#6.34: leader crowding (comomentum-style), stored with each market state; same definition as experiments/crowding/build_market_crowding.py
CROWDING_LOOKBACK, CROWDING_MOMENTUM_DAYS, CROWDING_MIN_RETURNS, CROWDING_PCT_MIN = 63, 252, 200, 250
CROWDING_COLUMNS = ["top25_corr", "top50_corr", "top25_resid_corr", "top50_resid_corr", "universe_corr", "top25_excess"]

def _avg_pair_corr(x: np.ndarray) -> float:
	"""Average off-diagonal pairwise correlation of the columns of x (rows = days; pairs need 40+ shared days)."""
	c = pd.DataFrame(x).corr(min_periods=40).to_numpy()
	v = c[np.triu_indices_from(c, 1)]; v = v[~np.isnan(v)]
	return float(v.mean()) if len(v) else np.nan

def _market_residuals(win: pd.DataFrame, m: np.ndarray) -> np.ndarray:
	"""Each column minus its OLS fit on the market return over the window."""
	out = np.full(win.shape, np.nan)
	for k, col in enumerate(win.columns):
		y = win[col].to_numpy(dtype=float); ok = ~np.isnan(y) & ~np.isnan(m)
		if ok.sum() < 40: continue
		b, a = np.polyfit(m[ok], y[ok], 1); out[ok, k] = y[ok] - (a + b * m[ok])
	return out

def CrowdingMeasures(close: pd.DataFrame, universe: list, forDate, indexClose: pd.Series) -> dict:
	"""6.34: how crowded the momentum leaders are on forDate (known after its close). close: date x ticker closes; indexClose:
	the .INX close, whose dates are the calendar. Leaders = the top 25 / 50 universe stocks by 12-month return (close forDate /
	close 252 trading days earlier, 200+ daily returns in that year). Average pairwise correlation of daily returns over the last
	63 trading days: raw, with each stock's .INX fit removed (resid), and for the whole universe. {} when there are fewer than
	50 eligible stocks."""
	cal = indexClose.index[indexClose.index <= ToTimestamp(forDate)]
	if len(cal) < CROWDING_MOMENTUM_DAYS + 1: return {}
	days = cal[-(CROWDING_MOMENTUM_DAYS + 1):]
	cols = [t for t in universe if t in close.columns]
	c = close.reindex(index=days, columns=cols).astype(float)
	r = (c / c.shift(1) - 1).iloc[1:].clip(-0.5, 1.0)
	m12 = c.iloc[-1] / c.iloc[0] - 1
	elig = m12[(r.notna().sum() >= CROWDING_MIN_RETURNS) & m12.notna()]
	if len(elig) < 50: return {}
	top = list(elig.sort_values(ascending=False).index)
	win = r.iloc[-CROWDING_LOOKBACK:]
	mret = (indexClose / indexClose.shift(1) - 1).reindex(win.index).to_numpy(dtype=float)
	res50 = _market_residuals(win[top[:50]], mret)
	out = {"top25_corr": _avg_pair_corr(win[top[:25]].to_numpy()), "top50_corr": _avg_pair_corr(win[top[:50]].to_numpy()),
		"top25_resid_corr": _avg_pair_corr(res50[:, :25]), "top50_resid_corr": _avg_pair_corr(res50), "universe_corr": _avg_pair_corr(win.to_numpy())}
	out["top25_excess"] = out["top25_corr"] - out["universe_corr"]
	return {k: (None if v is None or not np.isfinite(v) else float(v)) for k, v in out.items()}

@dataclass
class AdaptiveConvexMarketState:
	as_of_date: pd.Timestamp
	convex_duration: int = 0
	dispersion: float = 0.0
	momentum_autocorr: float = 0.0
	downside_volatility: float = 0.0
	stress_index: float = 0.0
	corr_6m_1m: float = 0.0
	corr_1y_1m: float = 0.0
	leadership_tilt: float = 0.0
	disp_p40: float = 0.0
	disp_p75: float = 0.0
	expansion_velocity: float = 0.0
	velocity_ewm: float = 0.0        # 5-day EWM of expansion_velocity — smoothed regime momentum
	expansion_state: Optional[str] = "NO_DATA"    # EXPANDING / STABLE / CONTRACTING
	state_version: Optional[float] = MARKET_STATE_VERSION
	state_confidence: float = 0.0
	universe_size: int = 0
	disp_pct: float = 0.5          # percentile of today's dispersion within the prior STATE_HISTORY_ROWS states (0-1)
	dvol_z: float = 0.0            # z-score of downside_volatility within the same history
	disp_off_high: float = 1.0     # dispersion / max dispersion over the last DISP_HIGH_LOOKBACK_ROWS states (incl. today)
	days_since_mania: int = NO_MANIA_DAYS  # trading days since the last prior mania state (0 = yesterday)
	top25_corr: Optional[float] = None			# 6.34 crowding (CrowdingMeasures); None = not measured
	top50_corr: Optional[float] = None
	top25_resid_corr: Optional[float] = None
	top50_resid_corr: Optional[float] = None
	universe_corr: Optional[float] = None
	top25_excess: Optional[float] = None
	top25_resid_pct: Optional[float] = None		# share of the prior STATE_HISTORY_ROWS states with a lower top25_resid_corr (DeriveStateFields)

	@property
	def is_mania(self) -> bool:
		return self.disp_pct >= BLOWOFF_MANIA_PCT and self.dvol_z >= BLOWOFF_MANIA_DVOL_Z

	@property
	def spread_state(self) -> str:
		"""6.28: the blowoff label the stock floor and weight cap use - blowoff_state, except a NONE day in the mania gap
		(disp_pct >= mania_gap_pct, dvol_z above the quiet melt-up line) counts as MANIA_RUNNING when mania_gap_pct is set,
		and (6.29) a QUIET_MELTUP day does when meltup_spread is set."""
		b = self.blowoff_state
		gp = getattr(self, "mania_gap_pct", 0.0) or 0.0
		if gp > 0 and b == "NONE" and self.disp_pct >= gp and self.dvol_z > BLOWOFF_MELTUP_DVOL_Z: return "MANIA_RUNNING"
		if b == "QUIET_MELTUP" and getattr(self, "meltup_spread", False): return "MANIA_RUNNING"	#6.29 _MU
		return b

	@property
	def blowoff_state(self) -> str:
		"""Late-stage blow-off classification (1980-2024 in-sample, 45-year model equity, 126-day forward):
		  QUIET_MELTUP   extreme dispersion + calm downside vol. Median fwd return 8% vs 26% baseline;
		                 P(fwd drawdown < -40%) 18% vs 4%. 11 episodes (2004, mid-2018, Feb 2020 ...).
		  VOLATILE_MANIA extreme dispersion + very high downside vol. Median fwd return 85%, but
		                 P(fwd drawdown < -30%) 57% vs 14%. 5 episodes (1998-2000, 2020-21 ...).
		                 Keep the aggressive filters, limit concentration.
		  v4.6 split (1980-2010, 63-day forward, delisted model): mania with dispersion near its
		  63-day high -> median +20%, P(dd<-20%) 39%; mania with dispersion >20% below the high
		  -> median +2%, P(dd<-20%) 68%. Labels: MANIA_RUNNING, MANIA_BREAKING, POST_MANIA
		  (up to POST_MANIA_DAYS after the last mania day). QUIET_MELTUP did not replicate in v4.6.
		  NONE           none of the above."""
		if self.is_mania:
			if not USE_MANIA_SPLIT: return "VOLATILE_MANIA"
			return "MANIA_BREAKING" if self.disp_off_high < MANIA_BREAK_OFF_HIGH else "MANIA_RUNNING"
		if USE_MANIA_SPLIT and self.days_since_mania < (getattr(self, "post_mania_days", 0) or POST_MANIA_DAYS):	#5.9: per-run override (not a stored field)
			return "POST_MANIA"
		if self.disp_pct >= BLOWOFF_MELTUP_PCT and self.dvol_z <= BLOWOFF_MELTUP_DVOL_Z:
			return "QUIET_MELTUP"
		return "NONE"

	@property
	def persistence_break_flag(self) -> bool:
		return (self.momentum_autocorr < -0.1 and self.dispersion < self.disp_p40)

	@property
	def geometry_state(self):
		if self.dispersion >= self.disp_p75:
			return "CONVEX"
		elif self.dispersion <= self.disp_p40:
			return "LINEAR"
		return "MIXED"

	@property
	def leadership_state(self):
		if self.leadership_tilt > 0.6:
			return "STABLE"
		elif self.leadership_tilt < 0.4:
			return "ROTATING"
		return "TRANSITIONAL"
	
	@property
	def leadership_break_flag(self):
		return (self.leadership_state == "ROTATING"	and self.momentum_autocorr < 0)

	@property
	def regime_tension_flag(self):
		return (self.geometry_state == "CONVEX"	and self.expansion_state == "CONTRACTING")	
	
	def set_expansion_state(self, prev_state):
		self.expansion_state = "STABLE"
		self.expansion_velocity = 0.0
		if prev_state is None:
			return
		d_autocorr = self.momentum_autocorr - prev_state.momentum_autocorr
		d_disp = self.dispersion - prev_state.dispersion
		disp_range = max(self.disp_p75 - self.disp_p40, 1e-6)
		d_disp_norm = d_disp / disp_range
		velocity = 0.6 * d_autocorr + 0.4 * d_disp_norm
		velocity = max(-1.0, min(1.0, velocity))
		self.expansion_velocity = velocity
		expanding = (d_autocorr > 0 and d_disp > 0)
		contracting = (d_autocorr < 0 and d_disp < 0)
		if expanding:
			self.expansion_state = "EXPANDING"
		elif contracting:
			self.expansion_state = "CONTRACTING"
	
	def GetModeLabel(self) -> str:
		# Label kept for SQL logging and diagnostics only — no longer drives decisions.
		# All execution decisions now use the continuous signal methods below.
		if self.state_confidence < 0.45:
			return MODE_TRANSITION
		if self.regime_tension_flag or self.leadership_break_flag:
			return MODE_TRANSITION
		g = self.geometry_state
		e = self.expansion_state
		l = self.leadership_state
		if self.persistence_break_flag:
			return MODE_DEFENSIVE
		if g == "CONVEX":
			if e == "EXPANDING" and l == "STABLE": return MODE_CONVEX_FULL
			if e == "CONTRACTING": return MODE_CONVEX_LATE
			return MODE_CONVEX_STABLE
		if g == "LINEAR": return MODE_DEFENSIVE
		return MODE_BLENDED

	# ── Continuous signal properties ───────────────────────────────────────────
	# All three execution methods below operate on the raw underlying floats,
	# not the discretised label strings.  This avoids the information loss where
	# a velocity of +0.001 and +0.08 both read as "EXPANDING" and received
	# identical treatment.
	#
	# Key signals from 1980-2023 analysis:
	#   disp_norm  Spearman 0.070 vs 21d return — strongest predictor.
	#              Best periods: median 1.46. Worst periods: median 0.14.
	#   velocity   Spearman 0.147 vs 1d return — regime momentum signal.
	#              Weak at 21 days (0.018). Drives window size only.
	#   stress_idx D10 (highest stress) returns 7.76% vs mid-decile 4-5%.
	#              Peak stress is a recovery signal — do NOT penalise it.
	#   autocorr   Essentially flat across deciles — no standalone predictive
	#              power. Retained only as velocity component.

	@property
	def disp_norm(self) -> float:
		"""Dispersion normalised to its own rolling percentile band.
		0 = at the p40 (LINEAR) boundary; 1 = at the p75 (CONVEX) boundary.
		Negative = unusually compressed; >1 = unusually wide (convex zone).
		Far richer than the three-bucket geometry label."""
		denom = max(self.disp_p75 - self.disp_p40, 1e-6)
		return (self.dispersion - self.disp_p40) / denom

	@property
	def conviction_score(self) -> float:
		"""Composite conviction score in [0, 1].
		High = concentrate positions; low = diversify.

		Components:
		  disp_norm      Primary driver (Spearman 0.070 at 21d). Best periods median 1.46.
		  stress_index   Recovery signal: D10 highest stress returned 7.76% vs 4-5% mid.
		                 Treated as mild positive (opportunity at stress peaks), not a penalty.
		  leadership_tilt Persistent leadership adds moderate conviction.
		  velocity_ewm   5-day EWM of expansion_velocity. Single-day velocity is noise
		                 (Spearman 0.018 at 21d) but sustained negative velocity signals
		                 genuine regime deterioration — reduce concentration proportionally.
		                 This is the fix for v4.2's max_rec regression (636 → 1117 days):
		                 disp_norm can stay elevated while held stocks collapse; the velocity
		                 EWM catches the regime momentum turning negative and pulls back."""
		disp_signal   = float(np.clip(self.disp_norm / 2.0, 0.0, 1.0))
		stress_signal = float(np.clip(self.stress_index * 0.4, 0.0, 0.25))
		lt_signal     = float(np.clip((self.leadership_tilt - 0.5) * 0.5, 0.0, 0.25))
		# velocity_ewm: scale to ±0.20 impact on conviction.
		# Positive sustained velocity → small boost (capped at +0.20).
		# Negative sustained velocity → penalty (floored at -0.20).
		# Asymmetric clip: penalise deterioration harder than rewarding acceleration,
		# since the cost of holding concentrated positions through a regime break is
		# higher than the cost of being slightly underweighted at the start of a run.
		vel_signal = float(np.clip(self.velocity_ewm * 3.0, -0.30, 0.20))
		raw = disp_signal + stress_signal + lt_signal + vel_signal
		return float(np.clip(raw, 0.0, 1.0))

	def GetMaxWeight(self):
		"""Single-name cap on target weight (4.6-I). None = no cap."""
		if not USE_MANIA_WEIGHT_CAP: return None
		b = self.spread_state	#6.28 (= blowoff_state unless mania_gap_pct)
		if b in ("MANIA_RUNNING", "VOLATILE_MANIA"): return MANIA_RUNNING_MAX_WEIGHT
		if b == "MANIA_BREAKING": return MANIA_BREAKING_MAX_WEIGHT
		return None

	def GetRollingWindowSize(self) -> int:
		"""Window driven by velocity_ewm (smoothed regime momentum).
		Using the 5-day EWM rather than raw single-day velocity reduces noise
		while preserving the directional signal.
		Positive velocity_ewm → shorten window (capture accelerating leaders faster).
		Negative velocity_ewm → lengthen window (hold persistent leaders in decel regime).
		Base 26 ± up to 8 days."""
		v  = float(np.clip(self.velocity_ewm, -1.0, 1.0))
		hw = 26 + int(round(-8.0 * v))
		if USE_BREAKING_SHORT_WINDOW and self.blowoff_state == "MANIA_BREAKING":
			return MANIA_BREAKING_WINDOW   # 4.6-J: let faded leaders' votes expire quickly
		return int(np.clip(hw, 18, 34))

	def GetStockCount(self) -> int:
		"""Position count driven continuously by conviction_score.
		Score 1.0 → 7 stocks (maximum concentration).
		Score 0.0 → 15 stocks (maximum diversification).
		Interpolates linearly. conviction_score incorporates velocity_ewm
		so sustained regime deterioration smoothly reduces concentration.

		Floor in EXPANDING regime: even if disp_norm is compressed (unusual —
		dispersion can lag the expansion label by a day or two), we don't want
		15-stock diversification during an expanding regime. Floor at 10."""
		score = self.conviction_score
		# Apply a conviction floor during expanding regimes so compressed dispersion
		# doesn't accidentally push stock count too high when the regime is clearly bullish
		if self.expansion_state == "EXPANDING":
			score = max(score, 0.40)   # floor → max 11 stocks in expanding regime
		count = 15 - int(round(score * 8.0))
		# Blow-off floors: conviction_score rises with dispersion, which concentrates into 7 stocks exactly
		# when forward crash risk is highest. Spread the risk instead of exiting.
		if USE_BLOWOFF_STOCK_FLOORS:   # 4.6-H
			b = self.spread_state	#6.28 (= blowoff_state unless mania_gap_pct)
			if b in ("MANIA_RUNNING", "VOLATILE_MANIA"): count = max(count, BLOWOFF_MANIA_MIN_STOCKS)
			elif b == "MANIA_BREAKING": count = max(count, MANIA_BREAKING_MIN_STOCKS)
			elif b == "POST_MANIA": count = max(count, POST_MANIA_MIN_STOCKS)
			elif b == "QUIET_MELTUP" and USE_MELTUP_RESPONSE: count = max(count, BLOWOFF_MELTUP_MIN_STOCKS)
		return int(np.clip(count, 7, 15))

	def GetExecutionFilters(self, filterSet: int = 1) -> list:
		"""Filter blend selected by regime label (v4.1 approach, restored in v4.4).
		filterSet 2 (5.4, model name _FS2) replaces four of the lists (see _execution_filters_set2); 1 = as below.

		Hybrid architecture rationale:
		  GetExecutionFilters  → label-based (decisive, preserves explosive compounding years)
		  GetStockCount        → continuous conviction_score with velocity_ewm (smooth concentration)
		  GetRollingWindowSize → continuous velocity_ewm (smooth window adaptation)

		Backtesting showed continuous filter selection (v4.2/v4.3) applied a mild
		daily discount that compounded against CAGR by ~2.7pp over 43 years.
		Label-based selection makes high-conviction choices that capture the full
		return in expanding regimes without that drag.

		Filter reference (HW26 standalone, 1980-2023):
		  F3  CAGR 67%  DD -55%  4 neg yrs  — core anchor, 1yr momentum
		  F9  CAGR 68%  DD -63%  5 neg yrs  — core anchor, 9mo momentum
		  F1  CAGR 64%  DD -57%  6 neg yrs  — broad discovery (loose mask)
		  F8  CAGR 54%  DD -62%  4 neg yrs  — quality gate (EMA > 3mo)
		  F4  CAGR 44%  DD -66%  6 neg yrs  — acceleration (short signal life)
		"""
		if filterSet == 0:	#6.61 _FS0 (market state review 12/16): one fixed list, no switching by state (stock count and window still follow the state)
			return list(ADAPTIVE_FIXED_FILTERS)
		if filterSet in (4, 5):	#6.32 _FS4/_FS5: set 2 with the path lists re-scored on the 6.21 standalone runs
			lst = self._execution_filters_set4(full=filterSet == 4)
			if lst is not None: return lst
			lst = self._execution_filters_set2()
			return lst if lst is not None else self.GetExecutionFilters(filterSet=1)
		if filterSet == 3:	#5.6: set 2, with filter 6 in place of filter 1 in the lists set 2 leaves as set 1
			lst = self._execution_filters_set2()
			if lst is None: lst = self.GetExecutionFilters(filterSet=1)
			return [6 if f == 1 else f for f in lst]
		if filterSet == 2:
			fs2 = self._execution_filters_set2()
			if fs2 is not None: return fs2
		# MANIA_RUNNING keeps the label-based blend (that is where the big years come from); only
		# concentration is limited (GetStockCount, GetMaxWeight). MANIA_BREAKING turns defensive.
		if USE_BREAKING_FILTERS and self.blowoff_state == "MANIA_BREAKING":
			return list(MANIA_BREAKING_FILTERS)   # 4.6-K
		if USE_MELTUP_RESPONSE and self.blowoff_state == "QUIET_MELTUP":
			return list(BLOWOFF_MELTUP_FILTERS)   # 4.6-L (off by default)
		g = self.geometry_state    # CONVEX / LINEAR / MIXED
		e = self.expansion_state   # EXPANDING / CONTRACTING / STABLE
		l = self.leadership_state  # STABLE / TRANSITIONAL / ROTATING

		# EXPANDING: maximum aggression — data shows 100%+ annualised in all geometries.
		# F4 included in CONVEX expanding; velocity_ewm window shortening suits its short signal life.
		if e == "EXPANDING":
			if g == "CONVEX" and l == "STABLE":
				return [3,3,9,9,1,4,4]   # peak conviction
			if g == "CONVEX":
				return [3,3,9,9,1,4]
			return [1,3,3,9,9,8]          # LINEAR/MIXED expanding: quality-anchored aggression

		# CONTRACTING: stay with blended default — data showed 75-84% ann. in contraction.
		# Continuous stock count (via conviction_score + velocity_ewm) handles concentration
		# reduction; filter blend stays aggressive so we don't give up the return.
		if e == "CONTRACTING":
			return [1,3,3,9,9,8]

		# STABLE CONVEX
		if g == "CONVEX":
			if l == "STABLE":
				return [3,3,9,9,8,1]
			if l == "ROTATING":
				return [3,3,9,9,8]        # drop F1 in churn
			return [3,3,9,9,8,1]          # TRANSITIONAL

		# STABLE LINEAR
		if g == "LINEAR":
			if l == "STABLE":
				return [1,3,3,9,9,8]
			if l == "ROTATING":
				return [3,3,9,9,8]
			return [1,3,3,9,8]            # TRANSITIONAL

		# STABLE MIXED
		if l == "STABLE":
			return [1,3,3,9,9,8]
		if l == "ROTATING":
			return [3,3,9,9,8]
		return [1,3,3,9,8]                # fallback

	def _execution_filters_set4(self, full: bool):
		"""6.32 sets 4 (full) and 5 (the two strongest changes only); None = use set 2 / set 1. See the 6.32 version note."""
		b, e, g, l = self.blowoff_state, self.expansion_state, self.geometry_state, self.leadership_state
		if b == "MANIA_BREAKING": return [10, 10, 11] if full else None
		if e == "EXPANDING" and g == "CONVEX":
			if l == "STABLE": return [9, 9, 9 + VA_FILTER_OFFSET, 6, 6, 10] if full else None
			return [10, 10, 10, 11]
		if e == "CONTRACTING": return [9, 9, 6, 6, 4, 10] if full else None
		if e == "STABLE" and g == "CONVEX" and l == "STABLE": return [9, 9, 8, 8, 10, 10]
		if full and e == "STABLE" and g == "LINEAR" and l == "STABLE": return [1, 9, 9, 4, 4, 8]
		return None

	def _execution_filters_set2(self):
		"""5.4 filter set 2, from single-filter runs 1995-2021 by execution path (state at the prior close), checked
		in both 1995-2008 and 2009-2021. Annualized returns 95-08 / 09-21:
		  MANIA_BREAKING     momentum filters -55% to -82% in both halves; F10 -20% / +7%
		                     (2000-03-30..05-23: momentum -25..-33%, F10 -2%; 2021-03: -21..-29%, F10 -1%)
		  EXPANDING CONVEX   F6 136% / 44%, F9v 43% / 16%; F1/F3/F9 (the current core) -12/-31/-26% in 09-21
		  EXP CONVEX STABLE  F9 96% / 47%, F6 122% / 31%; F4 (counted twice now) -9% in 09-21
		  CONTRACTING        F6 34% / 53% (top or near); F1 the weakest in both (4% / 39%)
		Other states are unchanged (STABLE CONVEX and ROTATING rankings flip between halves).
		Returns None to fall back to the set 1 list."""
		if self.blowoff_state == "MANIA_BREAKING":
			return [10, 10, 10]
		e = self.expansion_state
		if e == "EXPANDING" and self.geometry_state == "CONVEX":
			if self.leadership_state == "STABLE":
				return [9, 9, 9 + VA_FILTER_OFFSET, 6, 6, 3]
			return [6, 6, 9 + VA_FILTER_OFFSET, 9 + VA_FILTER_OFFSET, 4 + VA_FILTER_OFFSET, 10]
		if e == "CONTRACTING":
			return [3, 9, 9, 6, 6, 8]
		return None

	def GetRegimeSummary(self) -> str: 
		return (f"{self.geometry_state}_{self.expansion_state}_{self.leadership_state}_{self.blowoff_state}"	)

	def SaveToSQL(self):
		db = PTADatabase()
		if not db.Open(): 
			return		
		sql_delete = f"DELETE FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE asOfDate = :as_of_date AND state_version = :state_version"   # one row per date per version; universe_size is context only
		delete_params = {"as_of_date": self.as_of_date, "state_version": float(self.state_version)}
		db.ExecSQL(sql_delete, delete_params)
		sql_insert = f"INSERT INTO {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} (asOfDate, convex_duration, dispersion, momentum_autocorr, downside_volatility, stress_index, corr_6m_1m, corr_1y_1m, leadership_tilt, disp_p40, disp_p75, expansion_velocity, velocity_ewm, geometry_state, expansion_state, leadership_state, regime_tension_flag, leadership_break_flag, persistence_break_flag, state_confidence, universe_size, state_version, disp_pct, dvol_z, blowoff_state, disp_off_high, days_since_mania, top25_corr, top50_corr, top25_resid_corr, top50_resid_corr, universe_corr, top25_excess, top25_resid_pct ) VALUES (:as_of_date, :convex_duration, :dispersion, :momentum_autocorr, :downside_volatility, :stress_index, :corr_6m_1m, :corr_1y_1m, :leadership_tilt, :disp_p40, :disp_p75, :expansion_velocity, :velocity_ewm, :geometry_state, :expansion_state, :leadership_state, :regime_tension_flag, :leadership_break_flag, :persistence_break_flag, :state_confidence, :universe_size, :state_version, :disp_pct, :dvol_z, :blowoff_state, :disp_off_high, :days_since_mania, :top25_corr, :top50_corr, :top25_resid_corr, :top50_resid_corr, :universe_corr, :top25_excess, :top25_resid_pct)"
		insert_params = {
			"as_of_date": self.as_of_date,
			"convex_duration": int(self.convex_duration), 
			"dispersion": float(self.dispersion),
			"momentum_autocorr": float(self.momentum_autocorr),
			"downside_volatility": float(self.downside_volatility),
			"stress_index": float(self.stress_index),
			"corr_6m_1m": float(self.corr_6m_1m),
			"corr_1y_1m": float(self.corr_1y_1m),
			"leadership_tilt": float(self.leadership_tilt),
			"disp_p40": float(self.disp_p40),
			"disp_p75": float(self.disp_p75),
			"expansion_velocity": float(self.expansion_velocity),
			"velocity_ewm": float(self.velocity_ewm),
			"geometry_state": self.geometry_state,
			"expansion_state": self.expansion_state,
			"leadership_state": self.leadership_state,
			"regime_tension_flag": int(self.regime_tension_flag),
			"leadership_break_flag": int(self.leadership_break_flag),
			"persistence_break_flag": int(self.persistence_break_flag),
			"state_confidence": float(self.state_confidence),
			"universe_size": int(self.universe_size),
			"state_version": float(self.state_version),
			"disp_pct": float(self.disp_pct),
			"dvol_z": float(self.dvol_z),
			"blowoff_state": self.blowoff_state,
			"disp_off_high": float(self.disp_off_high),
			"days_since_mania": int(min(self.days_since_mania, NO_MANIA_DAYS)),
			**{k: (None if getattr(self, k) is None else float(getattr(self, k))) for k in CROWDING_COLUMNS + ["top25_resid_pct"]}
		}
		try:
			db.ExecSQL(sql_insert, insert_params)
		except Exception as e:
			print(f"Error saving MarketState for {self.as_of_date}: {e}")
		finally:
			db.Close()
		
	def ToDict(self) -> dict:
		return {
			"as_of_date": self.as_of_date,
			"convex_duration": int(self.convex_duration),
			"dispersion": float(self.dispersion),
			"momentum_autocorr": float(self.momentum_autocorr),
			"downside_volatility": float(self.downside_volatility),
			"stress_index": float(self.stress_index),		
			"corr_6m_1m": float(self.corr_6m_1m),
			"corr_1y_1m": float(self.corr_1y_1m),
			"leadership_tilt": float(self.leadership_tilt),		
			"disp_p40": float(self.disp_p40),
			"disp_p75": float(self.disp_p75),
			"expansion_velocity": float(self.expansion_velocity),  # stored for EWM in smoothed state
			"geometry_state": self.geometry_state,
			"expansion_state": self.expansion_state,
			"leadership_state": self.leadership_state,
			"mode_label": self.GetModeLabel(),		
			"regime_tension_flag": int(self.regime_tension_flag),
			"leadership_break_flag": int(self.leadership_break_flag),
			"persistence_break_flag": int(self.persistence_break_flag),			
			"state_confidence": float(self.state_confidence),
			"universe_size": int(self.universe_size),
			"state_version": float(self.state_version),
			"disp_pct": float(self.disp_pct),
			"dvol_z": float(self.dvol_z),
			"blowoff_state": self.blowoff_state,
			"disp_off_high": float(self.disp_off_high),
			"days_since_mania": int(min(self.days_since_mania, NO_MANIA_DAYS)),
			"velocity_ewm": float(self.velocity_ewm),
			**{k: getattr(self, k) for k in CROWDING_COLUMNS + ["top25_resid_pct"]}
		}

	def SaveVelocityEwmToSQL(self):
		"""4.6-M: velocity_ewm is only known after smoothing, after the row was inserted."""
		db = PTADatabase()
		if not db.Open(): return
		try:
			db.ExecSQL(f"UPDATE {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} SET velocity_ewm = :v WHERE asOfDate = :d AND state_version = :sv",
				{"v": float(self.velocity_ewm), "d": self.as_of_date, "sv": float(self.state_version)})
		except Exception as e:
			print(f"Error saving velocity_ewm for {self.as_of_date}: {e}")
		finally:
			db.Close()

	def ToDateFrame(self):
		df_new = pd.DataFrame([self.ToDict()])
		df_new["as_of_date"] = pd.to_datetime(df_new["as_of_date"])
		df_new = df_new.set_index("as_of_date")
		return df_new
		
class StockPicker():
	def __init__(self, startDate:pd.Timestamp =None, endDate:pd.Timestamp=None, pickHistoryWindow=60, verbose:bool = False): 
		self.pbar = None
		self.verbose = verbose
		self.priceData = []
		self._tickerList = []
		self._failedList = []
		self._droppedCache = OrderedDict()	#ticker -> PricingData for the most recently removed tickers, reused on re-add instead of reloading from SQL
		self._dropCacheSize = 50
		self._sharedDb = PTADatabase(verbose=False)	#one engine/pool shared by every PricingData this picker loads, instead of one per ticker
		if not self._sharedDb.database_configured:
			self._sharedDb = None
		if startDate:
			startDate = ToTimestamp(startDate) - pd.offsets.BusinessDay(ADAPTIVE_WARMUP_DAYS) #Add days for warmup history
		self._startDate = startDate
		if not endDate: endDate = pd.offsets.BDay().rollback(datetime.now())
		self._endDate = ToTimestamp(endDate)
		self.convex_duration = 0
		self.rebuildMarketStates = False	# True only for the explicit state build (Generate_Picks_For_SQL_DateRange adaptive + replaceExisting)
		self.saveGeneratedStates = True		# 5.7: False = a missing day's state is built in memory only (runs on a narrower universe: SP500Only, market cap, damage filter)
		self._new_state_dates = set()		# dates whose MarketStates row this picker generated (only these get velocity_ewm saved)
		self.replayPickWindow = False		# 5.7: an empty rolling pick window is first filled with the trading days of the window before the first pick day
		self.rebuildBlendedPicks = False	# True: GetPicksBlended (rolling window) writes each day's raw blended picks to PicksBlendedDaily
		self._blended_rebuild_buffer = []
		self.marketStateVersion = MARKET_STATE_VERSION	# 5.6: MarketStates rows this picker reads/writes (4.7 = two-phase build)
		self.adaptiveStockCount = 0			# 5.6: > 0 = fixed adaptive stock count (TradeModelParams.adaptiveStockCount, _S<n>)
		self.blendMaxPicks = 0				# 6.20: > 0 = names kept from the blended rolling window (TradeModelParams.blendMaxPicks, _N<n>); 0 = 15
		self.weightCap = 0.0				# 6.20: > 0 = each stock capped at weightCap / number of stocks (TradeModelParams.weightCap, _WC<x>)
		self.diversifierShare, self.diversifierCount, self.diversifierDaily, self.diversifierPoolPct, self.diversifierWindow, self.diversifierLookback = 0.0, 5, 5, 0.10, 28, 63	# 6.24 _DV: see SetDiversifier
		self.diversifierStateShares, self._div_states, self._alt_history, self._div_cache, self._div_cache_key = {}, None, None, None, None
		self.diversifierDispersionPct, self._div_disp = 0.0, None
		self.diversifierPoolLow, self.diversifierMomentum = 0.0, 'PC_1Year'
		self.residualShare, self.residualCount, self._res_cache, self._res_key, self._res_inx, self._res_monthly = 0.0, 5, None, None, None, None	# 6.37 _RM: see _apply_residual
		self.adaptiveFilterMap = {}			# 6.58: execution filter swaps/drops {from: to or None} (TradeModelParams.adaptiveFilterMap, _FM)
		self.residualVote = False			# 6.38: adaptive execution filters + filter 15 (TradeModelParams.residualVote, _RV)
		self.meltupSpread = False			# 6.29: QUIET_MELTUP gets the MANIA_RUNNING floor and cap (TradeModelParams.meltupSpread, _MU)
		self.clusterCap, self.clusterCorr = 0.0, 0.6	# 6.31: > 0 = cap on any correlated group of picks (TradeModelParams.clusterCap, _CC)
		self.invVolWeight = 0.0	# 6.43: > 0 = leader weights times (63-day volatility)^-invVolWeight (TradeModelParams.invVolWeight, _IV)
		self.adaptiveWindows = None	# 6.45 _AW: (stable, transitional, rotating) vote windows in trading days by leadership state; None = GetRollingWindowSize
		self.adaptiveDailyVotes = True	# 6.44 _AV, fixed code from 6.46: adaptive re-picks also add the skipped trading days' votes to the window, each day with its own state, as the stored/live picks do (they pick daily)
		self.priorDayData = False	# 6.42: backtests (AlphaTrader sets it, always from 6.46): picks for day d read prices up to the prior trading day - d's orders fill from d's open, so d's own bar is not known yet. Stored/live picks leave it off: they are built after d's close for d+1
		self.betaOverrides = {}	# 6.53: filter-constant overrides from dbo.BetaTests (LoadBetaTest); empty = production values
		self.rankBuffer = 0	# 6.52 _RB: > 0 = a name in the window's last picks stays while it ranks within max_picks + rankBuffer (rank hysteresis)
		self._prev_window_names = set()	# 6.52: the last window cut's names (cash excluded)
		self.voteHalfLife = 0.0	# 6.47 _VH: > 0 = rolling-window votes decay by age, weight 0.5^(age / half-life) in vote days (newest 0), rescaled to average 1; 0 = equal weights
		self.sameDayParts = frozenset()	# 6.46 diagnostic (TradeModelParams.sameDayParts, _LA): parts (SAME_DAY_PARTS) that still read day d's own bar in a backtest
		self.clusterExcess, self._sleeve_names = 'cash', []	# 6.39: where the cap's excess goes (TradeModelParams.clusterExcess); the last sleeve's names
		self.skipMonth = False				# 6.59 _SK1: PC_1Year / PC_9Month rankings skip the last month
		self.extensionTilt, self.extensionShare, self.extensionManiaOnly, self._xt_cut = 0.0, 0.1, False, None	# 6.66 _XT: pool Dist200 cutoff of the day being blended
		self.dvolTilt, self._dt_date, self._dt_pressure = 0.0, None, None	# 6.60 _DT: Blended filter 9 vote weight x (1 + dvolTilt * z), z = downside-vol pressure (StoredDvolPressure)
		self.momentumSort = ''				# 6.30: '' or PC_9Month/PC_6Month in place of PC_1Year in filter ranking (_SM)
		self.maniaGapPct = 0.0				# 6.28: > 0 = the mania gap gets the MANIA_RUNNING floor and cap (TradeModelParams.maniaGapPct, _MG<pct>)
		self.postManiaDays = 0				# 5.9: > 0 = POST_MANIA length in trading days (TradeModelParams.postManiaDays, _PMD<n>)
		self.dmaWeight = False				# 5.5: vote blend 200DMA weighting really applied (TradeModelParams.dmaWeight, _DMA)
		self.adaptiveFilterSet = 1			# 5.4: AdaptiveConvex execution filter lists (1 = 4.6 lists, 2 = FS2; TradeModelParams.adaptiveFilterSet)
		self.volAdjustedRank = False		# 5.1: momentum filters rank on PC_x / volatility (TradeModelParams.volAdjustedRank, model name _VA)
		self._adaptive_history_df = None
		self._pick_history = None
		self.pickHistoryWindowSize = pickHistoryWindow
		self._trading_calendar = None
		self._trading_calendar_count = -1

#-------------------------------------------- Housekeeping Load/Unload Tickers -----------------------------------------------
	def PrintWrapper(self, value:str):
		if self.pbar:
			tqdm.write(value)
		elif self.verbose:
			print(value)

	def AddTicker(self, ticker:str, preloadedDf:pd.DataFrame=None):
		if not ticker in self._tickerList:
			cached = self._droppedCache.pop(ticker, None)
			if cached is not None:
				self.priceData.append(cached)
				self._tickerList.append(ticker)
				return
			p = PricingData.Shared(ticker, self._startDate, self._endDate, fullStats=False, database=self._sharedDb, preloadedDf=preloadedDf, verbose=self.verbose)	#12/13/26: shared with the trading model (Prices.py)
			if p is not None:
				self.priceData.append(p)
				self._tickerList.append(ticker)
			else:
				self._failedList.append(ticker)

	def _batch_load_prices(self, tickers:list) -> dict:
		#One SQL round trip for every ticker AlignToList needs to add this pass, instead of one query per ticker.
		#Delegates to Prices.py/DataIO.py so Selection.py doesn't reach into raw SQL itself.
		if not tickers or self._sharedDb is None:
			return {}
		loadStartDate = self._startDate - timedelta(days=CONSTANTS.REQUIRED_LOOKBACK) if self._startDate is not None else None
		return PricingData.BatchLoadHistory(tickers, loadStartDate, self._endDate, self._sharedDb, verbose=self.verbose)

	def RemoveTicker(self, ticker:str, index:int=None):
		#Owns all removals: drops the ticker from priceData and from _tickerList so it can be re-added later.
		#index is an optional hint (position in priceData); if it doesn't match the ticker the list is rescanned.
		removed = None
		if index is not None and 0 <= index < len(self.priceData) and self.priceData[index].ticker == ticker:
			removed = self.priceData.pop(index)
		else:
			i=len(self.priceData)-1
			while i >= 0:
				if ticker == self.priceData[i].ticker:
					removed = self.priceData.pop(i)
				i -=1
		self.PrintWrapper(" Removing ticker " + ticker)
		while ticker in self._tickerList:
			self._tickerList.remove(ticker)
		if ticker in self._tickerList or any(p.ticker == ticker for p in self.priceData):
			print(" Error removing ticker " + ticker)
			print(len(self.priceData))
			print(self._tickerList)
			assert(False)
		if removed is not None:
			self._droppedCache[ticker] = removed	#cache before evicting, so a ticker that bounces in/out skips the SQL reload
			self._droppedCache.move_to_end(ticker)
			while len(self._droppedCache) > self._dropCacheSize:
				self._droppedCache.popitem(last=False)

	def AlignToList(self, newList:list, currentDate=None):
		#Add/Remove tickers until they match the given list
		PricingData.AdvanceTo(currentDate)	#12/13/26: chunked price copies (Prices.py) follow the run's date
		i=len(self.priceData)-1
		added_tickers = 0
		removed_tickers = 0
		while i >= 0:
			ticker = self.priceData[i].ticker
			if not ticker in newList:
				self.RemoveTicker(ticker, index=i)	#4.6-O: removal goes through RemoveTicker so _tickerList stays in sync
				removed_tickers +=1
			i -=1
		if len(self._tickerList) != len(self.priceData):	#the two lists must always describe the same tickers
			print(f" AlignToList: _tickerList ({len(self._tickerList)}) and priceData ({len(self.priceData)}) are out of sync")
			assert(False)
		pending = [t for t in newList if t not in self._tickerList and t not in self._failedList and t not in self._droppedCache]
		if pending:
			#Unconditional (not PrintWrapper): this is the one stretch with no pbar and no other feedback, so it needs
			#to be visible even when verbose=False, or a slow/stuck query looks indistinguishable from a hang.
			fetch_start = time.time()
			print(f" AlignToList: batch loading {len(pending)} new tickers ({', '.join(pending[:10])}{', ...' if len(pending) > 10 else ''})...")
		batch = self._batch_load_prices([t for t in pending if not PricingData.SharedAvailable(t, self._startDate, self._endDate)])	#12/13/26: skip those already loaded (shared)
		if pending:
			print(f" AlignToList: batch load finished in {time.time() - fetch_start:.1f}s ({len(batch)}/{len(pending)} tickers returned data)")
		dateLabel = f" for date ({FormatDate(currentDate)})" if currentDate is not None else ""
		self.pbar = tqdm(total=len(newList), desc=f" AlignToList adding tickers{dateLabel}")
		for t in newList:
			if t in self._failedList:
				self.PrintWrapper(f" Skipping {t} as it failed to load previously")
			elif not t in self._tickerList:
				self.AddTicker(t, preloadedDf=batch.get(t))
				added_tickers +=1
			self.pbar.update(1)
		self.PrintWrapper(f" AlignToList - Added: {added_tickers}	Removed {removed_tickers}")
		self.pbar.close()
		self.pbar = None
		
	def TickerExists(self, ticker:str):
		return ticker in self._tickerList
	
	def TickerCount(self):
		return len(self._tickerList)

	def NormalizePrices(self):
		for i in range(len(self.priceData)):
			self.priceData[i].NormalizePrices()		
			
#-------------------------------------------- Selection routine -----------------------------------------------
		
	def _rolling_history_append(self, currentDate, todays_picks, max_picks: int = 15, window_size: int = None, normalize: bool = True, keep_days: int = 0):
		"""keep_days (6.45, adaptive with adaptiveDailyVotes): votes are kept that many calendar days and only the current window's
		are summed, so a window that grows again (state change) gets its older votes back; 0 = drop what is outside the window."""
		if not window_size: window_size = self.pickHistoryWindowSize
		currentDate = pd.to_datetime(currentDate)
		cutoff=currentDate-pd.Timedelta(days=int(window_size*1.4484)) #to match SQL if desired
		keep = min(cutoff, currentDate - pd.Timedelta(days=int(keep_days))) if keep_days else cutoff
		#cutoff = currentDate - pd.offsets.BDay(window_size)
		if not hasattr(self, "_pick_history") or self._pick_history is None:
			self._pick_history = pd.DataFrame(columns=["as_of_date", "TargetHoldings", "Point_Value"])
		todays_picks = todays_picks[["TargetHoldings", "Point_Value"]].copy()
		todays_picks["as_of_date"] = currentDate
		self._pick_history = self._pick_history[self._pick_history["as_of_date"] != currentDate]
		self._pick_history = pd.concat([self._pick_history, todays_picks])	
		self._pick_history = self._pick_history[self._pick_history["as_of_date"] >= keep]
		self._pick_history = self._pick_history.sort_values(["as_of_date"])
		h = self._pick_history if keep >= cutoff else self._pick_history[self._pick_history["as_of_date"] >= cutoff].copy()
		if self.voteHalfLife > 0 and len(h):	#6.47 _VH: recent votes count more (rescaled so the window's total weight is unchanged)
			days = pd.Index(sorted(h["as_of_date"].unique(), reverse=True))
			w = pd.Series(0.5 ** (np.arange(len(days)) / self.voteHalfLife), index=days); w *= len(w) / w.sum()
			h = h.copy(); h["TargetHoldings"] = h["TargetHoldings"].astype(float) * h["as_of_date"].map(w).values
		h["PV_EMA"] = (h.groupby(h.index)["Point_Value"].transform(lambda x: x.ewm(span=3, adjust=False).mean()))
		result = h.groupby(h.index).agg(TargetHoldings=("TargetHoldings", "sum"),Point_Value=("PV_EMA", "last"))
		result = self._window_cut(result.sort_values("TargetHoldings", ascending=False), max_picks)	#6.52 _RB
		if normalize and not result.empty:
			result["TargetHoldings"] /= result["TargetHoldings"].sum()
		return result[["TargetHoldings", "Point_Value"]].copy()
	
	def LoadBetaTest(self, beta_id: int):
		"""6.53: load dbo.BetaTests row beta_id's overrides (JSON: filter-constant key -> value, null = rule off). Laptop DB only: fails where the table or row is missing."""
		import json
		db = self._sharedDb or PTADatabase(verbose=False)
		df = db.DataFrameFromSQL("SELECT OverridesJson FROM dbo.BetaTests WHERE BetaID = :b", {"b": int(beta_id)})
		if df is None or df.empty: raise RuntimeError(f"BetaTest {beta_id} not found in dbo.BetaTests on {db.server}")
		ov = json.loads(df.iloc[0, 0])
		unknown = set(ov) - set(BASE_FILTER_DEFAULTS)
		if unknown: raise RuntimeError(f"BetaTest {beta_id}: unknown keys {sorted(unknown)}")
		bad_rel = set(ov.get('bf_rel') or {}) - BF_REL_HIGHER_BETTER - BF_REL_LOWER_BETTER
		if bad_rel: raise RuntimeError(f"BetaTest {beta_id}: unknown bf_rel columns {sorted(bad_rel)}")
		self.betaOverrides = ov
		print(f" BetaTest{int(beta_id):03d} overrides: {ov}")

	def _dist200_state_on(self, states, forDate) -> bool:
		"""6.55: whether the Dist200 rule applies on forDate: always when states is empty, else only if the last stored MarketStates
		labels before forDate (StoredStateLabels, this picker's marketStateVersion) include one of states."""
		if not states: return True
		if getattr(self, '_bf_state_labels', None) is None: self._bf_state_labels = StoredStateLabels(self.marketStateVersion)
		return bool(self._bf_state_labels.Before(forDate) & {str(x).upper() for x in states})

	def _new_leader_gate(self, forDate) -> bool:
		"""6.56 filter 17: open for NEW_LEADER_DAYS trading days after a bear market (NEW_LEADER_MIN_BEAR+ consecutive risk-off days of the
		.INX 200-day switch) turns back on, or when the last stored MarketStates labels before forDate include POST_MANIA. Prior day's state."""
		if getattr(self, '_nl_after_bear', None) is None:
			s = IndexRiskSwitch(pd.Timestamp('1960-01-01'), pd.Timestamp.today()).state
			off = s.to_numpy(); active = np.zeros(len(off), dtype=bool); run = 0
			for i, o in enumerate(off):
				if o: run += 1
				else:
					if run >= NEW_LEADER_MIN_BEAR: active[i:i + NEW_LEADER_DAYS] = True
					run = 0
			self._nl_after_bear = (s.index.values.astype('datetime64[ns]'), active)
			self._nl_labels = StoredStateLabels(self.marketStateVersion)
		dates, active = self._nl_after_bear
		i = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(forDate), 'ns'), side='left')) - 1
		if i >= 0 and active[i]: return True
		return 'POST_MANIA' in self._nl_labels.Before(forDate)

	def _window_cut(self, ranked: pd.DataFrame, max_picks: int) -> pd.DataFrame:
		"""The window's top max_picks names by summed votes. 6.52 _RB (rankBuffer > 0): names in the previous cut stay while they
		rank within max_picks + rankBuffer; the remaining slots go to the best-ranked other names, so the count is unchanged.
		A cash row in the plain top max_picks is always kept (the buffer never displaces the cash vote). The previous cut is
		this picker's own last result (updated every vote day), not the portfolio's holdings."""
		if self.rankBuffer <= 0 or not self._prev_window_names:
			out = ranked.head(max_picks)
		else:
			cash = CONSTANTS.CASH_TICKER
			keep = [t for t in ranked.head(max_picks + self.rankBuffer).index if t in self._prev_window_names]
			if cash in ranked.head(max_picks).index: keep = [cash] + keep
			keep = keep[:max_picks]
			fill = [t for t in ranked.index if t not in keep][:max_picks - len(keep)]
			out = ranked[ranked.index.isin(keep + fill)]
		self._prev_window_names = set(out.index) - {CONSTANTS.CASH_TICKER}
		return out

	def _update_pick_history(self, currentDate, compute_daily_picks, max_picks=15, normalize=False):
		if not self.priceData: return CASH_RESULT.copy()	#6.0: empty universe (a _PIT list in January 1980 has no prior month): hold cash
		trading_index = self.priceData[0].historicalPrices.index
		currentDate = pd.to_datetime(currentDate)
		if not hasattr(self, "_pick_history") or self._pick_history is None or len(self._pick_history) == 0:
			if self.replayPickWindow:	#fill the window from the trading days before currentDate (same cutoff as _rolling_history_append)
				cutoff = currentDate - pd.Timedelta(days=int(self.pickHistoryWindowSize * 1.4484))
				for d in trading_index[(trading_index >= cutoff) & (trading_index < currentDate)]:
					self._rolling_history_append(currentDate=d, todays_picks=compute_daily_picks(d), max_picks=max_picks, normalize=normalize)
			todays_picks = compute_daily_picks(currentDate)
			return self._rolling_history_append(currentDate=currentDate, todays_picks=todays_picks, max_picks=max_picks, normalize=normalize)
		last_date = self._pick_history["as_of_date"].max()
		mask = (trading_index > last_date) & (trading_index <= currentDate)
		missing_days = trading_index[mask]
		result = None
		for d in missing_days:
			daily_picks = compute_daily_picks(d)
			result = self._rolling_history_append(currentDate=d, todays_picks=daily_picks, max_picks=max_picks, normalize=normalize)
		return result

	def _blend_from_multiverse(self, multiverse_candidates, filters):
		dfs = []
		for f in filters:
			if f not in multiverse_candidates: continue
			df = multiverse_candidates.get(f, pd.DataFrame())
			if df.empty: continue
			pick = df[["Point_Value"]].copy()
			pick["_vote_weight"] = 1.0
			if self.dvolTilt > 0 and self._dt_date is not None and f % VA_FILTER_OFFSET == 9:	#6.60 _DT: continuous pressure, no cutoff
				if self._dt_pressure is None: self._dt_pressure = StoredDvolPressure(self.marketStateVersion)
				pick["_vote_weight"] *= 1.0 + self.dvolTilt * self._dt_pressure.Before(self._dt_date)
			if self.extensionTilt > 0 and self._dt_date is not None and self._xt_cut is not None and "Dist200" in df.columns:	#6.66 _XT: most extended picks up
				if not self.extensionManiaOnly or self._dist200_state_on(['MANIA_RUNNING', 'MANIA_BREAKING'], self._dt_date):
					ext = pd.to_numeric(df["Dist200"].reindex(pick.index), errors='coerce') >= self._xt_cut
					pick.loc[ext.fillna(False).values, "_vote_weight"] *= 1.0 + self.extensionTilt

			# ── 1. PathologyScore penalty AND zero-flag boost ──────────────────────
			# Trade analysis finding: PathologyScore is a FLAG not a gradient.
			# D1 (score = exactly 0.0): 73.9% win rate.  D2-D10: 37-53%.
			# Two separate adjustments:
			#   a) Score > 1: soft penalty 0.5x (existing blow-off dampener)
			#   b) Score = 0: boost 1.25x — stocks at all-time highs, no spike history
			if "PathologyScore" in df.columns:
				ps = df["PathologyScore"].reindex(pick.index).fillna(0.5)
				pick["_vote_weight"] *= ps.map(lambda s: 0.5 if s > 1.0 else (1.25 if s == 0.0 else 1.0))

			# ── 2. DamageScore zero-flag boost ────────────────────────────────────
			# Trade analysis: DamageScore D1 (score = 0.0): 78.2% win rate vs 37-53% elsewhere.
			# Same binary pattern as PathologyScore — boost the zero case.
			if "DamageScore" in df.columns:
				dam = df["DamageScore"].reindex(pick.index).fillna(0.1)
				pick["_vote_weight"] *= dam.map(lambda d: 1.20 if d == 0.0 else 1.0)

			# ── 3. LossSkew quality gate ─────────────────────────────────────────
			# Trade analysis: strongest continuous predictor (t=8.01, p<0.001).
			# Win rate: 62.5% at LossSkew>0.5, 44.8% at -1.5/-1.0.
			# Not currently used anywhere in the engine.
			# Less negative / positive = losses were small+frequent (safer profile).
			# Very negative = concentrated large losses (fat left tail = dangerous).
			# Soft penalty only — never hard-exclude, discount approach consistent
			# with the vote architecture.
			if "LossSkew_1Year" in df.columns:
				skew = df["LossSkew_1Year"].reindex(pick.index).fillna(-0.5)
				# Penalty ramps from 1.0 at skew=-0.8 down to 0.6 at skew<=-1.5
				# Boost from 1.0 at skew=0 up to 1.20 at skew>=0.5
				skew_weight = skew.apply(lambda s:
					1.20 if s >= 0.5 else
					1.10 if s >= 0.0 else
					1.00 if s >= -0.8 else
					0.80 if s >= -1.2 else
					0.65
				)
				pick["_vote_weight"] *= skew_weight

			# ── 4. Distance from 200DMA sweet spot ───────────────────────────────
			# Trade analysis: win rate 54.8% and avg return 0.11 at 80-100% above.
			# Below 20% above 200DMA: win rate 41.6%, avg return slightly negative.
			# Apply a mild boost in the sweet spot (60-100% above) and mild
			# discount when too close to the 200DMA (below 20% extension).
			if "Distance_200DMA" in df.columns:
				dma = df["Distance_200DMA"].reindex(pick.index).fillna(0.4)
				dma_weight = dma.apply(lambda d:
					1.15 if 0.6 <= d <= 1.0 else   # sweet spot: 60-100% above
					1.05 if 0.4 <= d < 0.6  else   # reasonable zone
					0.85 if d < 0.2          else   # too close to 200DMA
					1.00                            # >100%: extended, neutral
				)
				pick["_vote_weight"] *= dma_weight

			# ── 5. Pullback vote boost ────────────────────────────────────────────
			# Stocks in a controlled pullback with intact medium trend earn a boost.
			# LossSkew gate applied inside: pullback stocks with dangerous loss
			# skew profiles (very fat left tail) are not boosted.
			# This prevents amplifying stocks that are dipping due to structural damage.
			if all(c in df.columns for c in ["LogDrawdown","PC_3Month","PC_9Month","PathologyScore","LossSkew_1Year"]):
				ld   = df["LogDrawdown"].reindex(pick.index).fillna(0)
				pc3  = df["PC_3Month"].reindex(pick.index).fillna(0)
				pc9  = df["PC_9Month"].reindex(pick.index).fillna(0)
				ps2  = df["PathologyScore"].reindex(pick.index).fillna(99)
				sk2  = df["LossSkew_1Year"].reindex(pick.index).fillna(-2.0)
				in_controlled_pullback = (
					(ld < -0.02)  & (ld > -0.15) &  # in pullback, not a breakdown
					(pc3 > 0)     &                   # 3-month trend still rising
					(pc9 > 0)     &                   # medium trend intact
					(ps2 < 1.5)   &                   # not damaged/spiky
					(sk2 > -1.2)                      # loss skew not dangerously fat-tailed
				)
				pick["_vote_weight"] *= in_controlled_pullback.map({True: 1.3, False: 1.0})
			elif all(c in df.columns for c in ["LogDrawdown","PC_3Month","PC_9Month","PathologyScore"]):
				ld  = df["LogDrawdown"].reindex(pick.index).fillna(0)
				pc3 = df["PC_3Month"].reindex(pick.index).fillna(0)
				pc9 = df["PC_9Month"].reindex(pick.index).fillna(0)
				ps2 = df["PathologyScore"].reindex(pick.index).fillna(99)
				in_controlled_pullback = (
					(ld < -0.02) & (ld > -0.15) &
					(pc3 > 0) & (pc9 > 0) & (ps2 < 1.5)
				)
				pick["_vote_weight"] *= in_controlled_pullback.map({True: 1.3, False: 1.0})

			dfs.append(pick)
		if not dfs: return CASH_RESULT.copy()
		result = pd.concat(dfs, sort=True)
		result = (result.groupby(level=0).agg(
			TargetHoldings=('_vote_weight', 'sum'),
			Point_Value=('Point_Value', 'mean')
		))
		result.sort_values('TargetHoldings', axis=0, ascending=False, inplace=True, kind='quicksort', na_position='last')
		result.index.name = 'Ticker'
		return result

	def GetHighestPriceMomentumMulti(self, currentDate: datetime, filterOptions: list):
		if not isinstance(filterOptions, list):
			raise ValueError("filterOptions must be a list of tuples like [(filter_id, stock_count)]")
		candidates = {}
		PricingData.AdvanceTo(currentDate)	#12/13/26: chunked price copies (Prices.py) follow the run's date
		currentDate = self._data_day(ToTimestamp(currentDate), 'M')	#6.42: the prior trading day's row in backtests
		if currentDate is None or not self.priceData:	#6.0: or an empty universe (hold cash)
			for filter_option, _ in filterOptions:
				candidates[filter_option] = CASH_RESULT.copy()
			return candidates
		max_allowed_date = (pd.Timestamp.now().normalize() - pd.offsets.BusinessDay(1)).to_pydatetime()
		if currentDate > max_allowed_date:
			currentDate = max_allowed_date
		rows = []
		for pd_obj in self.priceData:
			ticker = pd_obj.ticker
			df = pd_obj.historicalPrices
			if currentDate not in df.index:
				available = df.index[df.index <= pd.Timestamp(currentDate)]
				if available.empty or (pd.Timestamp(currentDate) - available[-1]).days > 7:
					self.PrintWrapper(f" GetHighestPriceMomentumMulti: {ticker} missing {currentDate}")
					continue
				row = df.loc[available[-1]]
			else:
				row = df.loc[currentDate]
			if min(row['Average'], row['Average_5Day'] ) <= 0:
				continue
			rows.append({'Ticker': ticker,'Average_5Day': row['Average_5Day'],'Average_2Day': row['Average_2Day'],'Average': row['Average'],'PC_2Year': row['PC_2Year'],'PC_1Year': row['PC_1Year'],'PC_9Month': row['PC_9Month'],'PC_6Month': row['PC_6Month'],'PC_3Month': row['PC_3Month'],'PC_2Month': row['PC_2Month'],'PC_1Month': row['PC_1Month'],'PC_3Day': row['PC_3Day'],'PC_1Day': row['PC_1Day'],'PC_1Month3WeekEMA': row['PC_1Month3WeekEMA'],'PC_10Day5DayEMA': row['PC_10Day5DayEMA'], 'LossStd_1Year': row['LossStd_1Year'],'LossSkew_1Year': row.get('LossSkew_1Year', 0.0), 'Point_Value': row['Point_Value'], 'LogDrawdown': row['LogDrawdown'], 'PathologyScore': row['PathologyScore'], 'MaxLoss_1Year': row['MaxLoss_1Year'], 'DamageScore': row['DamageScore'], 'Distance_200DMA': (row.get('Distance200DMA', np.nan) if self.dmaWeight else 0.0), 'Volatility_1Year': row.get('Volatility_1Year', np.nan), 'MaxRet21': row.get('MaxRet21', np.nan), 'MaxLossZ': row.get('MaxLossZ', np.nan), 'VolTrend': row.get('VolTrend', np.nan), 'BreakdownDays10': row.get('BreakdownDays10', np.nan), 'Dist200': row.get('Distance200DMA', np.nan), 'Comments': row.get('Comments', ''),'latestEntry': pd_obj.historyEndDate})
		if not rows: 
			for filter_option, stocks_to_return in filterOptions:
				candidates[filter_option] = CASH_RESULT.copy()
			return candidates
		base = pd.DataFrame(rows).set_index('Ticker')
		if self.extensionTilt > 0:	#6.66 _XT: the day's pool cutoff (before any filter), for _blend_from_multiverse
			d2 = pd.to_numeric(base['Dist200'], errors='coerce').dropna()
			self._xt_cut = float(d2.quantile(1 - self.extensionShare)) if len(d2) >= 20 else None
		base.index.name = 'Ticker'

		#More complex filters that I have tried have all decreased performance which is why these are simple
		#Greatest factors for improvement are high 6mo-1yr return and a very low selection of stocks, like 1-3
		#Best way to compensate for few stocks is to blend filters of different strengths
		bf = {**BASE_FILTER_DEFAULTS, **{k: v for k, v in self.betaOverrides.items() if k in BASE_FILTER_DEFAULTS}}	#6.53: thresholds, beta-test overrides applied
		def base_filter(df, keep_loose:bool=False):
			result = pd.Series(True, index=df.index)
			if bf['bf_pc9m_min'] is not None: result &= df['PC_9Month'] > bf['bf_pc9m_min']
			if bf['bf_logdd_min'] is not None: result &= df['LogDrawdown'] > bf['bf_logdd_min']
			if bf['bf_maxloss_min'] is not None: result &= df['MaxLoss_1Year'] > bf['bf_maxloss_min']
			if bf['bf_path_max'] is not None: result &= df['PathologyScore'] < bf['bf_path_max']
			if bf['bf_damage_max'] is not None:
				dmg_ok = df['DamageScore'] < bf['bf_damage_max']
				if bf['bf_damage_exempt_trend']: dmg_ok |= (df['Dist200'] > 0) & (df['PC_6Month'] > 0)
				result &= dmg_ok
			if not keep_loose and bf['bf_ema_min'] is not None: result &= df['PC_1Month3WeekEMA'] > bf['bf_ema_min']
			#6.54 candidate rules: a missing value passes
			if bf['bf_maxret21_max'] is not None: result &= ~(df['MaxRet21'] >= bf['bf_maxret21_max'])
			if bf['bf_maxlossz_min'] is not None: result &= ~(df['MaxLossZ'] <= bf['bf_maxlossz_min'])
			if bf['bf_voltrend_max'] is not None: result &= ~(df['VolTrend'] >= bf['bf_voltrend_max'])
			if bf['bf_breakdown_max'] is not None: result &= ~(df['BreakdownDays10'] > bf['bf_breakdown_max'])
			if bf['bf_dist200_max'] is not None and self._dist200_state_on(bf['bf_dist200_states'], currentDate): result &= ~(df['Dist200'] >= bf['bf_dist200_max'])
			for col, share in (bf['bf_rel'] or {}).items():	#relative: the worst share of today's pool fails (existing columns: missing fails, as their absolute rules do)
				if col == 'PC_1Month3WeekEMA' and keep_loose: continue
				miss_ok = col not in ('PC_9Month', 'LogDrawdown', 'MaxLoss_1Year', 'PC_1Month3WeekEMA', 'PathologyScore', 'DamageScore')
				if col in BF_REL_HIGHER_BETTER: bad = df[col] < df[col].quantile(share)
				else: bad = df[col] > df[col].quantile(1 - share)
				result &= ~bad if miss_ok else (~bad & df[col].notna())
			return result
		#def basic_quality(df): return ( (df['PC_9Month'] > 0) & (df['PC_1Month3WeekEMA'] > -.05) & (df['LogDrawdown'] > -.5) & (df['PathologyScore'] < 2) & (df['MaxLoss_1Year'] > -.6) & (df['DamageScore'] < 0.5) ) #The reason tight quality filters don't work: I don't buy when the filter is picked, I buy when it accumulates votes.  Letting short term loss accumuate votes is essentially shopping for a discount.
		#def loose_quality(df): return ( (df['PC_9Month'] > 0) & (df['LogDrawdown'] > -.5) & (df['PathologyScore'] < 2) & (df['MaxLoss_1Year'] > -.6) & (df['DamageScore'] < 0.5) ) 
		def f10_mask(df):	#filter 10/11 mask (pullback within an intact trend)
			return (
				(df['LogDrawdown'] < -0.02) &          # Actually in a pullback (not at highs)
				(df['LogDrawdown'] > -0.15) &           # Controlled — not a breakdown
				(df['PC_9Month'] > 0) &                 # Medium trend intact
				(df['PC_3Month'] > 0) &                 # 3-month trend still positive
				(df['PathologyScore'] < 1.5) &          # Tighter damage gate than base
				(df['DamageScore'] < 0.3) &             # No sustained multi-month damage
				(df['MaxLoss_1Year'] > -0.6)            # Max monthly loss gate from base
			)
		def vol_filled(df):	#Volatility_1Year with gaps (under 60 days of history) at the median, floored like _VA
			return df['Volatility_1Year'].fillna(df['Volatility_1Year'].median()).fillna(1.0).clip(lower=VOL_RANK_FLOOR)
		def prep12(df):	#12-1 momentum: the year's return without the last month (PC_1Month is annualized x12.5), per unit of volatility
			ex_month = (1 + df['PC_1Year']) / (1 + df['PC_1Month'] / 12.5) - 1
			return df.assign(Score12=ex_month / vol_filled(df), PC_12m1=ex_month)
		def prep15(df):	#6.38: residual momentum (_residual_scores, cached per month), as a vote
			return df.assign(Score15=self._residual_scores(currentDate).reindex(df.index))
		def new_leader_mask(df):	#6.56 F16/F17: young leaders - rising 3-month trend, faster than the 6-month, above the 200-day average; no 9-month or worst-month gate
			return (df['PC_3Month'] > 0) & (df['Dist200'] > 0) & (df['PC_3Month'] > df['PC_6Month']) & (df['PathologyScore'] < 2)
		def prep13(df):	#low-volatility trend: ranks return per unit of volatility among the calmer half of today's pool
			v = vol_filled(df)
			return df.assign(Score13=df['PC_1Year'] / v, _below_median_vol=v < v.median())
		filter_map = {
			0: dict(sort='PC_1Year', mask=lambda df: (df['Average_5Day'] > 0) ),
			#trend confirmation and stability
			2: dict(sort='PC_1Year', mask=lambda df: ( (df['PC_1Month3WeekEMA'] < df['PC_1Month']) & base_filter(df, False)) ), #44.44	-61.58 Modified filter 3 recent accel
			3: dict(sort='PC_1Year', mask=lambda df: (  base_filter(df, False)) ), #61.95	-55.64
			9: dict(sort='PC_9Month', mask=lambda df:( base_filter(df, False)) ), #60.85	-64.25 Medium-trend confirmation
			5: dict(sort='Point_Value', mask=lambda df: ( (df['Point_Value'] > 0) )), #31.09	-59.82 Used to get ~46%, formula broken
			#Discovery / early growth
			1: dict(sort='PC_1Year', mask=lambda df: (df['PC_1Month3WeekEMA'] > 0) ), #52.81	-69.44	
			4: dict(sort='PC_1Month3WeekEMA', mask=lambda df: ( (df['PC_1Month3WeekEMA'] > 0) & base_filter(df, True)) ), #43.90	-59.93 Discovery and high growth but volitile
			6: dict(sort='PC_6Month', mask=lambda df: ( base_filter(df, True)) ), #59.93	-75.91
			# F7: discount reversal — never worked well as standalone; replaced by F10 + vote boost in _blend_from_multiverse
			7: dict(sort='PC_9Month', mask=lambda df: ( (df["PC_10Day5DayEMA"] < -0.01) & (df["PC_10Day5DayEMA"] > -0.12) & (df["PC_1Month3WeekEMA"] > df["PC_3Month"]) & base_filter(df, False)) ),
			8: dict(sort='PC_9Month', mask=lambda df: ( (df['PC_1Month3WeekEMA'] > df['PC_3Month'] ) & base_filter(df, True)) ), #50.13	-55.80
			# F10: Shopping/discount filter — finds controlled pullbacks within intact medium-term trends.
			# Design principles:
			#   - Never standalone: only adds votes to stocks already nominated by other filters.
			#     Architecturally safe because the vote window is the true shopping mechanism.
			#   - Sort by LogDrawdown ascending = deepest controlled pullback first (most discounted).
			#   - Pullback band [-0.15, -0.02]: excludes at-highs stocks AND real breakdowns.
			#   - PC_3Month > 0: 3-month trend still rising even as price dips = higher-low setup.
			#   - PathologyScore < 1.5: tighter than base — spike + drawdown combos excluded.
			#   - DamageScore < 0.3: tighter than base — no sustained multi-month damage.
			#   - Keeps loose EMA gate: a pullback will naturally have weak short-term EMA,
			#     that's the point. We gate damage instead.
			10: dict(sort='LogDrawdown', mask=lambda df: f10_mask(df)),
			11: dict(sort='LogDrawdown', ascending=True, mask=lambda df: f10_mask(df)),	#5.3: filter 10 ranked deepest pullback first, as filter 10's comment describes
			#5.4 - F12: 12-1 momentum per unit of volatility (skips the last month: short-term reversal)
			12: dict(sort='Score12', prep=prep12, mask=lambda df: ( (df['PC_12m1'] > 0) & base_filter(df, False) )),
			#5.4 - F13: low-volatility trend, a defensive sleeve unlike the high-volatility momentum filters
			13: dict(sort='Score13', prep=prep13, mask=lambda df: (
				df['_below_median_vol'] & (df['PC_1Year'] > 0) & (df['PC_3Month'] > -0.1) & (df['LogDrawdown'] > -0.15) &
				(df['MaxLoss_1Year'] > -0.25) & (df['PathologyScore'] < 1.5) & (df['DamageScore'] < 0.3) )),
			#5.4 - F14: at the 5-year high (52-week-high effect) with a strong year, calmest first
			14: dict(sort='Volatility_1Year', ascending=True, mask=lambda df: (
				(df['LogDrawdown'] >= -0.02) & (df['PC_1Year'] > 0.2) & (df['MaxLoss_1Year'] > -0.6) &
				(df['PathologyScore'] < 1.5) & (df['DamageScore'] < 0.3) )),
			#6.38 - F15: residual momentum (Blitz, Huij and Martens 2011; StockPicker._residual_scores) behind filter 3's checks
			15: dict(sort='Score15', prep=prep15, mask=lambda df: ( (df['Score15'] > 0) & base_filter(df, False) )),
			#6.56 - F16: new leaders by 3-month return (the turn a 6-12 month momentum list sees late; Daniel and Moskowitz 2016)
			16: dict(sort='PC_3Month', mask=new_leader_mask),
			#6.56 - F17: F16 only after a reset - NEW_LEADER_DAYS after a bear market's re-entry, or a POST_MANIA stored state; no votes otherwise
			17: dict(sort='PC_3Month', mask=new_leader_mask, gate=lambda: self._new_leader_gate(currentDate)),
			#6.59 - F18: intermediate momentum, months 12 to 7 (Novy-Marx 2012): the return from a year ago to six months ago, behind filter 3's checks.
			#PC_6Month is annualized x2. A different horizon from filters 1/3/9 (whose drawdowns move together), for the blend
			18: dict(sort='PC_12m6', prep=lambda df: df.assign(PC_12m6=(1 + df['PC_1Year']) / (1 + df['PC_6Month'] / 2) - 1),
				mask=lambda df: ( (df['PC_12m6'] > 0) & base_filter(df, False) )),
		}
		for filter_option, stocks_to_return in filterOptions:
			spec = filter_map.get(filter_option)
			vol_adjusted = self.volAdjustedRank
			if spec is None and filter_option > VA_FILTER_OFFSET:	#5.3: per-filter vol-adjusted ranking (109 = filter 9, _VA style)
				spec = filter_map.get(filter_option - VA_FILTER_OFFSET)
				vol_adjusted = True
			if spec is None: continue
			if 'gate' in spec and not spec['gate'](): continue	#6.56: a gated filter casts no votes (not a cash vote) while its gate is shut
			df_work = base
			if 'prep' in spec and callable(spec['prep']): df_work = spec['prep'](df_work)
			df = df_work.loc[spec['mask'](df_work)]
			sort_col = self.momentumSort if (self.momentumSort and spec['sort'] == 'PC_1Year') else spec['sort']	#6.30 _SM
			if self.skipMonth and sort_col in ('PC_1Year', 'PC_9Month'):	#6.59 _SK1: rank on the return up to a month ago (12-1 / 9-1), skipping last month's short-term reversal; masks unchanged
				m1 = 1 + df['PC_1Month'] / 12.5	#PC_1Month is annualized x12.5, PC_9Month x4/3
				skipped = (1 + df['PC_1Year']) / m1 - 1 if sort_col == 'PC_1Year' else (1 + df['PC_9Month'] * 0.75) / m1 - 1
				sort_col = '_SkipMonth'; df = df.assign(_SkipMonth=skipped)
			df = df.loc[df[sort_col].notna()]	#6.5: no ranking value yet (history shorter than its lookback, no longer back-filled) - can't be ranked
			if df.empty:
				candidates[filter_option] = CASH_RESULT.copy()
				continue
			if vol_adjusted and sort_col.startswith('PC_'):
				#5.1 _VA: return per unit of volatility; a stock with no volatility yet (under 60 days) ranks on the median
				vol = df['Volatility_1Year'].fillna(df['Volatility_1Year'].median()).fillna(1.0).clip(lower=VOL_RANK_FLOOR)
				df = df.assign(_rank=df[sort_col] / vol).sort_values('_rank', ascending=False).drop(columns='_rank')
			else:
				df = df.sort_values(sort_col, ascending=spec.get('ascending', False))
			candidates[filter_option] = df.head(int(stocks_to_return))
		return candidates

	def GetHighestPriceMomentum(self, currentDate, stocksToReturn=10, filterOption=5, allocateByPointValue=False, useRollingWindow=False, returnRawResults=False):
		filterOptions=[(filterOption, stocksToReturn)]
		def compute_daily_picks(d):
			multiverse_candidates=self.GetHighestPriceMomentumMulti(currentDate=d, filterOptions=filterOptions)
			result=multiverse_candidates.get(filterOption, pd.DataFrame())
			if result is None or result.empty: return pd.DataFrame(columns=["TargetHoldings","Point_Value"]).rename_axis("Ticker")
			return result.groupby(level=0).agg(TargetHoldings=("Point_Value","size"), Point_Value=("Point_Value","mean"))
		if returnRawResults:
			multiverse_candidates=self.GetHighestPriceMomentumMulti(currentDate=currentDate, filterOptions=filterOptions)
			return  multiverse_candidates.get(filterOption, pd.DataFrame())
		if not useRollingWindow: 
			result=compute_daily_picks(currentDate)
		else: 
			result=self._update_pick_history(currentDate=currentDate, compute_daily_picks=compute_daily_picks, max_picks=stocksToReturn)
		if allocateByPointValue: 
			result["TargetHoldings"]*=np.log1p(result["Point_Value"])
			result["TargetHoldings"]/=result["TargetHoldings"].sum()
		return result
	
	def GetPicksBlended(self, currentDate, filterOptions=None, useRollingWindow=True, normalize=False):
		if not filterOptions: filterOptions=DEFAULT_BLEND
		filters=[item[0] for item in filterOptions]
		def compute_daily_picks(d):
			multiverse_candidates=self.GetHighestPriceMomentumMulti(currentDate=d, filterOptions=filterOptions)
			self._dt_date = d	#6.60 _DT (Blended only; AdaptiveConvex leaves it None)
			picks = self._blend_from_multiverse(multiverse_candidates, filters)
			self._dt_date = None
			if self.rebuildBlendedPicks: self._blended_rebuild_buffer.append((pd.Timestamp(d), picks.copy(), len(self._tickerList)))
			return picks
		if not useRollingWindow: return self._apply_cluster_cap(self._apply_diversifier(self._apply_residual(self._apply_weight_cap(self._apply_inv_vol(compute_daily_picks(currentDate), currentDate)), currentDate), currentDate), currentDate)
		result = self._update_pick_history(currentDate=currentDate, compute_daily_picks=compute_daily_picks, max_picks=self.blendMaxPicks if self.blendMaxPicks > 0 else 15, normalize=normalize)
		if self.rebuildBlendedPicks: self._flush_blended_rebuild()
		result = self._apply_cluster_cap(self._apply_diversifier(self._apply_residual(self._apply_weight_cap(self._apply_inv_vol(result, currentDate)), currentDate), currentDate), currentDate)	#6.20 _WC, 6.37 _RM, 6.23 _DV, 6.31 _CC
		if self.verbose:
			print(result)
			print("Pick history:", currentDate, self._pick_history["as_of_date"].min(), "→", self._pick_history["as_of_date"].max(), "trading_days:", self._pick_history["as_of_date"].nunique(), "rows:", len(self._pick_history))
		return result

	def _flush_blended_rebuild(self):
		"""rebuildBlendedPicks: write the daily (un-windowed) blended picks computed since the last flush to
		PicksBlendedDaily, the same rows GeneratePicksForSQL writes (delete the date, insert its picks)."""
		if not self._blended_rebuild_buffer: return
		rows = []
		for d, picks, total_stocks in self._blended_rebuild_buffer:
			if picks is None or len(picks) == 0: continue
			picks = picks[["TargetHoldings"]].copy()	#11/22/26: no Point_Value in the stored picks tables
			picks["Date"] = d
			picks["TotalStocks"] = total_stocks
			picks.index.name = "Ticker"
			rows.append(picks[["Date", "TargetHoldings", "TotalStocks"]])
		self._blended_rebuild_buffer = []
		if not rows: return
		df = pd.concat(rows)
		db = PTADatabase()
		if not db.Open(): return
		try:
			for d in df["Date"].unique():
				db.ExecSQL("DELETE FROM PicksBlendedDaily WHERE Date = :d", {"d": pd.Timestamp(d)})
			db.DataFrameToSQL(df, tableName="PicksBlendedDaily", indexAsColumn=True, clearExistingData=False)
		finally:
			db.Close()

	def GetPicksBlendedSQL(self, currentDate:date, sqlHistory:int=90, normalize:bool=False):
		result = None
		db = PTADatabase()
		if db.Open():
			SQL = f"select * from fn_GetBlendedPicks('{currentDate}', {sqlHistory})"
			result = db.DataFrameFromSQL(sql=SQL, indexName='Ticker')
			if normalize: result["TargetHoldings"] /= result["TargetHoldings"].sum()
			#SQL = f"select Ticker, TargetHoldings, Point_Value from PicksBlendedDaily WHERE Date='{currentDate}'"
			#result = db.DataFrameFromSQL(sql=SQL, indexName='Ticker')
			#result = self._rolling_history_append(currentDate=currentDate, todays_picks=result, max_picks=15, normalize=normalize)
		db.Close()
		return result				

	def GeneratePicksForSQL(self, startDate: pd.Timestamp = None, endDate: pd.Timestamp = None, replaceExisting:bool=False, adaptiveModel:bool=False, verbose:bool=False):
		db = PTADatabase()
		filterOptions = DEFAULT_BLEND
		if not db.Open(): return False
		startDate = ToTimestamp(startDate or self._startDate)
		startDate = max(startDate, self._startDate)
		endDate = ToTimestamp(endDate or self._endDate)
		endDate = min(endDate, self._endDate)
		current_date = startDate
		prev_month = -1
		tableName = 'PicksBlendedDaily'
		if adaptiveModel:
			tableName = 'PicksAdaptiveDaily'
		print(f" GeneratePicksForSQL from {startDate} to {endDate}")				
		full_price_index = self.priceData[0].historicalPrices.index.sort_values().unique()
		mask = (full_price_index >= startDate) & (full_price_index <= endDate)
		range_price_index = full_price_index[mask]
		existing_dates = pd.to_datetime(db.ScalarListFromSQL(f"SELECT Date FROM {tableName} WHERE [Date]>=:startDate AND [Date]<=:endDate ORDER BY Date", {"startDate": startDate, "endDate": endDate}, column="Date"))
		missing_dates = range_price_index[~range_price_index.isin(existing_dates)]
		target_dates = range_price_index if replaceExisting else missing_dates
		for current_date in target_dates:
			if adaptiveModel:
				result = self.GetAdaptiveConvexPicks(currentDate=current_date) 
			else:
				result = self.GetPicksBlended(currentDate=current_date, filterOptions=filterOptions, useRollingWindow=False, normalize=False) 
			if len(result) == 0:
				if verbose: print(" GeneratePicksForSQL: No data found.")
			else:
				result['Date'] = current_date 
				result['TotalStocks'] = len(self._tickerList) 
				result = result[['Date', 'TargetHoldings', 'TotalStocks']]	#11/22/26: no Point_Value
				result.index.name='Ticker'
				if verbose: print(result)
				db.ExecSQL(f"DELETE FROM {tableName} WHERE Date='" + str(current_date) + "'")
				db.DataFrameToSQL(result, tableName=tableName, indexAsColumn=True, clearExistingData=False)
			result=None
		UpdateLivePicks(db)	#12/2/26: + blended risk-off cash
		db.Close()
	
	def UpdateStoredPicks(self, plan: dict, dryRun: bool = False, verbose: bool = False):
		"""5.7: writes PicksBlendedDaily / PicksAdaptiveDaily with the production settings (PRODUCTION_BLEND,
		TradeModelParams.Production('adaptive')) for a StoredPicksPlan, in ONE pass over the days on this picker's prices: each month is aligned
		to that month's universe (top 250, filter by fundamentals, risk filter on) once and both models pick from it.
		Prices still missing recent days are downloaded as the tickers load (unless BLOCK_REFRESHING_FOR_BACKTESTING).
		The picker must start on or before plan['warmStart']; it ends aligned to the last month's universe, so extra
		tickers (FORCE_INCLUDE_TICKERS) are added afterwards. Adaptive: pick and state history start empty and replay from
		warmStart without writing (vote window: runs started on different days write identical picks); 4.7 states are read
		as stored, only days after the last stored state are generated (in order, DeriveStateFields); a cash row on index
		risk-off days. Recent days need STORED_PICKS_MIN_COVERAGE of the universe priced - the run stops at the first one
		that isn't. Each written month is deleted first (from the model's start). Returns {table: rows}."""
		starts, warmStart = plan['starts'], plan['warmStart']
		endDate = min(plan['endDate'], ToTimestamp(self._endDate)) if self._endDate is not None else plan['endDate']
		if self._startDate is not None and ToTimestamp(self._startDate) > warmStart:
			print(f" UpdateStoredPicks: the picker starts {FormatDate(self._startDate)}, after the replay start {FormatDate(warmStart)} - create it with startDate=plan['warmStart']")
			return None
		cfg = TradeModelParams.Production('adaptive')	#PicksAdaptiveDaily settings
		do_a, do_b = 'adaptive' in starts, 'blended' in starts
		saved = (self.adaptiveFilterSet, self.marketStateVersion, self.adaptiveStockCount, self.adaptiveWindows)
		saved_div = (self.diversifierShare, self.clusterCap, self._div_disp, self._alt_history)
		if do_a:
			self.adaptiveFilterSet, self.marketStateVersion, self.adaptiveStockCount = cfg.adaptiveFilterSet, cfg.marketStateVersion, cfg.adaptiveStockCount
			self.adaptiveWindows = AdaptiveWindows(cfg.adaptiveWindows)	#6.46: production vote windows by leadership state
			self.SetDiversifier(cfg); self._alt_history = None	#6.33: production sleeve + cluster cap (adaptive picks only)
			self._pick_history, self._adaptive_history_df, self._last_market_state, self.convex_duration = None, None, None, 0
		a_div = (self.diversifierShare, self.clusterCap)
		risk = IndexRiskSwitch(warmStart, endDate) if do_a and cfg.riskOffExposure < 1.0 else None
		cal = PricingData(CONSTANTS.CASH_TICKER)
		cal.LoadHistory(requestedStartDate=warmStart, requestedEndDate=endDate)
		dates = cal.historicalPrices.sort_index().index.unique()
		dates = dates[(dates >= warmStart) & (dates <= endDate)]
		if len(dates) and dates.max() < endDate - pd.offsets.BDay(1):
			print(f" UpdateStoredPicks: WARNING .INX prices end {FormatDate(dates.max())} - later days (partial data) are not written until .INX is updated")
		sd = plan.get('state_dates')
		a_ok = pd.Series(dates.isin(sd) | (dates > sd.max()) if (do_a and sd is not None and len(sd)) else True, index=dates)	#stored states define the history's trading days
		a_cash = pd.Series(dates < sd.min() if (do_a and sd is not None and len(sd)) else False, index=dates)	#6.6: before the first stored state (no 1-year returns yet): cash, as _get_market_state
		for m, st in starts.items():
			print(f" UpdateStoredPicks {_STORED_TABLES[m]}: writing {FormatDate(st)} to {FormatDate(endDate)}" + (f" (replay from {FormatDate(warmStart)})" if m == 'adaptive' and warmStart < st else "") + (" [dry run]" if dryRun else ""))
		today = ToTimestamp(GetLatestBDay())
		recent, first_write = today - pd.Timedelta(days=STORED_PICKS_RECENT_DAYS), min(starts.values())
		out, written, stopped = {m: [] for m in starts}, {m: 0 for m in starts}, False
		def add_row(rows, picks, d):
			if picks is None or len(picks) == 0: return
			r = picks[['TargetHoldings']].copy()	#11/22/26: no Point_Value in the stored picks tables
			r['Date'] = d
			r['TotalStocks'] = len(self._tickerList)
			r.index.name = 'Ticker'
			rows.append(r[['Date', 'TargetHoldings', 'TotalStocks']])	#12/2/26: trade flags dropped (no edge in the 11/22 swing tests)
		db = PTADatabase()
		for (y, mth), month_dates in dates.to_series().groupby([dates.year, dates.month]):
			tickers = TickerLists.GetTickerListSQL(year=int(y), month=int(mth), TopN=CONSTANTS.MARKET_STATE_TOPN_TICKER_COUNT, filterByFundamentals=True, pointInTime=cfg.pointInTimeUniverse)	#6.2: point-in-time lists
			if not tickers and (int(y), int(mth)) == (1980, 1) and cfg.pointInTimeUniverse:	#6.2: January 1980 has no prior month: no list, no picks
				continue
			if not tickers:
				print(f" UpdateStoredPicks: STOPPED - no universe for {int(y)}-{int(mth):02d} (run sp_UpdateEverything first)")
				break
			self.AlignToList(tickers, currentDate=month_dates.iloc[0])
			rows = {m: [] for m in starts}
			for d in month_dates:
				if d >= recent and d >= first_write:	#recent days: the universe's prices must be in, or the state and picks are wrong
					have = sum(1 for p in self.priceData if d in p.historicalPrices.index)
					if have < STORED_PICKS_MIN_COVERAGE * len(self.priceData):
						print(f" UpdateStoredPicks: STOPPED at {FormatDate(d)} - only {have} of {len(self.priceData)} universe stocks have a price for it (refresh their prices, then run again)")
						stopped = True
						break
				if do_a and a_ok[d]:
					picks = self.GetAdaptiveConvexPicks(currentDate=d)
					if risk is not None and picks is not None and len(picks):
						e = risk.SmoothedExposure(d, cfg.riskOffExposure, cfg.riskOffSmooth) if cfg.riskOffSmooth > 0 else (cfg.riskOffExposure if risk.IsRiskOff(d) else 1.0)	#6.14: smoothed, recomputed every day
						if e < 1.0: picks = ApplyRiskOffExposure(picks, e)
					if d >= starts['adaptive']: add_row(rows['adaptive'], picks, d)
				elif do_a and a_cash[d] and d >= starts['adaptive']:
					add_row(rows['adaptive'], CASH_RESULT, d)
				if do_b and d >= starts['blended']:
					self.diversifierShare, self.clusterCap = 0.0, 0.0	#6.33: PicksBlendedDaily stays raw; blended's sleeve/cap go on the live picks (UpdateLivePicks)
					self.dvolTilt = TradeModelParams.Production('blended').dvolTilt	#6.64: the production _DT tilt is part of the stored daily picks (compute_daily_picks)
					add_row(rows['blended'], self.GetPicksBlended(currentDate=d, filterOptions=PRODUCTION_BLEND, useRollingWindow=False, normalize=False), d)
					self.diversifierShare, self.clusterCap = a_div
			for m, rr in rows.items():
				if not rr and stopped: continue	#6.6: a month with no rows is still cleared (old rows must not survive a rebuild), unless the run stopped in it
				df = pd.concat(rr) if rr else None
				if df is not None: out[m].append(df)
				lo, hi = max(starts[m], month_dates.iloc[0].replace(day=1)), min(endDate, month_dates.iloc[0] + pd.offsets.MonthEnd(0))
				if not dryRun and lo <= hi and db.Open():
					db.ExecSQL(f"DELETE FROM {_STORED_TABLES[m]} WHERE [Date] >= :lo AND [Date] <= :hi", {"lo": lo, "hi": hi})
					if df is not None: db.DataFrameToSQL(df, tableName=_STORED_TABLES[m], indexAsColumn=True, clearExistingData=False)
					db.Close()
				if df is not None: written[m] += df['Date'].nunique()
			if verbose or mth == 12: print(f"  {int(y)}-{int(mth):02d}: " + ", ".join(f"{m} {n} days" for m, n in written.items()) + f", {len(self._tickerList)} tickers")
			if stopped: break
		self.adaptiveFilterSet, self.marketStateVersion, self.adaptiveStockCount, self.adaptiveWindows = saved
		self.diversifierShare, self.clusterCap, self._div_disp, self._alt_history = saved_div
		for m, n in written.items(): print(f" UpdateStoredPicks {_STORED_TABLES[m]}: {n} days" + (" (dry run, nothing written)" if dryRun else " written"))
		return {_STORED_TABLES[m]: (pd.concat(v) if v else None) for m, v in out.items()}

#-------------------------------------------- AdaptiveConvex Selection Engine  -----------------------------------------------

	def compute_cross_sectional_dispersion(self, base, min_valid=20):
		series = base["PC_1Year"].dropna()
		if len(series) < min_valid: return 0.0
		if ROBUST_DISPERSION:
			# Spread of log 1y returns via IQR: one outlier or bad split cannot dominate.
			logs = np.log1p(series.clip(lower=-0.95))
			return float((logs.quantile(0.75) - logs.quantile(0.25)) / 1.349)
		return float(series.std(ddof=1))

	def compute_downside_volatility(self, base, min_valid=20):
		series = base["LossStd_1Year"].dropna()
		if len(series) < min_valid: return 0.0
		return float(series.median())

	def compute_momentum_autocorr(self, base, min_valid=20):
		req = ["PC_1Month", "PC_3Month"]
		sub = base[req].dropna()
		if len(sub) < min_valid: return 0.0
		return float(sub["PC_1Month"].corr(sub["PC_3Month"], method="spearman"))

	def compute_leadership_tilt(self, df, min_valid=30):
		"""
		Returns:
			tilt (float)         : [0,1]  (1 = favor 6M, 0 = favor 12M)
			corr_6m_1m (float)   : Spearman corr(rank(PC_6Month), rank(PC_1Month3WeekEMA))
			corr_1y_1m (float)   : Spearman corr(rank(PC_1Year), rank(PC_1Month3WeekEMA))
		"""
		required = ["PC_1Year", "PC_6Month", "PC_1Month3WeekEMA"]
		for c in required:
			if c not in df.columns:
				return 0.5, 0.0, 0.0
		sub = df[required].dropna()
		if len(sub) < min_valid:
			return 0.5, 0.0, 0.0
		r1y = sub["PC_1Year"].rank(pct=True)
		r6m = sub["PC_6Month"].rank(pct=True)
		r1m = sub["PC_1Month3WeekEMA"].rank(pct=True)
		corr_6m_1m = float(r6m.corr(r1m, method="spearman"))
		corr_1y_1m = float(r1y.corr(r1m, method="spearman"))
		if np.isnan(corr_6m_1m): corr_6m_1m = 0.0
		if np.isnan(corr_1y_1m): corr_1y_1m = 0.0
		tilt_raw = corr_6m_1m - corr_1y_1m
		scale = 0.15
		tilt = 1.0 / (1.0 + np.exp(-tilt_raw / scale))
		return float(np.clip(tilt, 0.0, 1.0)), corr_6m_1m, corr_1y_1m

	def compute_stress_index(self, dispersion, autocorr, downside_vol):
		hist = getattr(self, "_adaptive_history_df", None)
		if not (hist is not None and not hist.empty and len(hist) >= 60):
			return 0.0

		# ---------------- VOLATILITY STRESS (High downside vol = stress) ----------------
		vol_mean = hist["downside_volatility"].mean()
		vol_std = hist["downside_volatility"].std()
		if vol_std <= 0 or pd.isna(vol_std):
			vol_stress = 0.0
		else:
			vol_z = (downside_vol - vol_mean) / vol_std
			vol_stress = float(np.clip(vol_z / 2.5, 0.0, 1.0))  # stress ramps if vol is > mean


		# ---------------- DISPERSION STRESS (Low dispersion = stress, high dispersion = opportunity) ----------------
		disp_mean = hist["dispersion"].mean()
		disp_std = hist["dispersion"].std()
		if disp_std <= 0 or pd.isna(disp_std):
			dispersion_stress = 0.0
		else:
			disp_z = (dispersion - disp_mean) / disp_std
			dispersion_stress = float(np.clip((-disp_z) / 2.0, 0.0, 1.0))  # only penalize low dispersion

		# ---------------- AUTOCORR STRESS (Negative autocorr = mean reversion stress) ----------------
		auto_mean = hist["momentum_autocorr"].mean()
		auto_std = hist["momentum_autocorr"].std()
		if auto_std <= 0 or pd.isna(auto_std):
			autocorr_stress = 0.0
		else:
			auto_z = (autocorr - auto_mean) / auto_std
			autocorr_stress = float(np.clip((-auto_z) / 2.0, 0.0, 1.0))  # only penalize weak/negative autocorr
		# Volatility is the "damage potential"
		# Dispersion is the "opportunity surface collapse"
		# Autocorr is the "trend break / mean reversion"
		stress = (
			0.45 * vol_stress +
			0.35 * dispersion_stress +
			0.20 * autocorr_stress
		)
		return float(np.clip(stress, 0.0, 1.0))

	def _rolling_regime_percentiles(self, lookback_days: int = STATE_HISTORY_ROWS):
		#Compute adaptive dispersion thresholds from history. Default = ~10 trading years.
		if self._adaptive_history_df is None or len(self._adaptive_history_df) < 50:
			return 0.25, 0.15  # safe warmup defaults
		hist = self._adaptive_history_df.tail(lookback_days)
		p75 = hist["dispersion"].quantile(0.75)
		p40 = hist["dispersion"].quantile(0.40)
		return float(p75), float(p40)

	def _append_adaptive_state(self, params: AdaptiveConvexMarketState):
		df_new = params.ToDateFrame()
		if self._adaptive_history_df is None or self._adaptive_history_df.empty:
			self._adaptive_history_df = df_new
		else:
			if not pd.api.types.is_datetime64_any_dtype(self._adaptive_history_df.index):
				self._adaptive_history_df.index = pd.to_datetime(self._adaptive_history_df.index)
			self._adaptive_history_df = pd.concat([self._adaptive_history_df, df_new])
		self._adaptive_history_df = (self._adaptive_history_df[~self._adaptive_history_df.index.duplicated(keep="last")].sort_index())
		# Trim by rows so the history window matches the percentile window (STATE_HISTORY_ROWS states).
		self._adaptive_history_df = self._adaptive_history_df.tail(STATE_HISTORY_ROWS)

	def _get_market_state_from_sql(self, forDate, candidate_universe_size):
		db = PTADatabase()
		if not db.Open(): return None
			
		sql = f"SELECT * FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE asOfDate = :asOfDate AND state_version = :state_version ORDER BY record_timestamp DESC"   # universe_size is context only, not a key
		params = {
			"asOfDate": pd.Timestamp(forDate), 
			"state_version": float(self.marketStateVersion)
		}	
		df = db.DataFrameFromSQL(sql, params)
		db.Close()
		if df is None or df.empty: return None
		return self._state_from_row(df.iloc[0])

	def _first_stored_state_date(self):
		"""6.5: earliest stored state of this run's version (cached), None if there are none."""
		if getattr(self, "_first_state_cache", None) is None:
			db = PTADatabase()
			first = None
			if db.Open():
				v = db.ScalarListFromSQL(f"SELECT MIN(asOfDate) AS d FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE state_version = :v", {"v": float(self.marketStateVersion)}, column="d")
				db.Close()
				if v and v[0] is not None: first = pd.Timestamp(v[0])
			self._first_state_cache = (first,)
		return self._first_state_cache[0]

	@staticmethod
	def _state_from_row(row) -> AdaptiveConvexMarketState:
		def f(name, default=0.0):
			v = row.get(name, default)
			return default if v is None or (isinstance(v, float) and np.isnan(v)) else v
		return AdaptiveConvexMarketState(
			as_of_date=pd.Timestamp(row["asOfDate"]),
			convex_duration=int(f("convex_duration", 0)),
			dispersion=float(f("dispersion")),
			momentum_autocorr=float(f("momentum_autocorr")),
			downside_volatility=float(f("downside_volatility")),
			stress_index=float(f("stress_index")),
			corr_6m_1m=float(f("corr_6m_1m")),
			corr_1y_1m=float(f("corr_1y_1m")),
			leadership_tilt=float(f("leadership_tilt")),
			disp_p40=float(f("disp_p40")),
			disp_p75=float(f("disp_p75")),
			expansion_velocity=float(f("expansion_velocity")),
			velocity_ewm=float(f("velocity_ewm")),
			expansion_state=str(f("expansion_state", "NO_DATA")),
			state_version=float(f("state_version", MARKET_STATE_VERSION)),
			state_confidence=float(f("state_confidence")),
			universe_size=int(f("universe_size", 0)),
			disp_pct=float(f("disp_pct", 0.5)),
			dvol_z=float(f("dvol_z")),
			disp_off_high=float(f("disp_off_high", 1.0)),
			days_since_mania=int(f("days_since_mania", NO_MANIA_DAYS)),
			**{k: (None if row.get(k) is None or pd.isna(row.get(k)) else float(row.get(k))) for k in CROWDING_COLUMNS + ["top25_resid_pct"]},
		)

	def _preload_state_history(self, beforeDate: pd.Timestamp):
		"""Warm up from stored states instead of a short in-memory build, so live runs use the same
		~10-year history as a continuous backtest. Not filtered on universe_size: a smaller universe
		(early 1980s) is a data flag, not a reason to break the warmup."""
		db = PTADatabase()
		if not db.Open(): return
		# One row per date (latest record) so duplicate rows for other universe sizes can't shorten the window.
		sql = (f"SELECT TOP {int(STATE_HISTORY_ROWS)} * FROM ("
			   f"SELECT *, ROW_NUMBER() OVER (PARTITION BY asOfDate ORDER BY record_timestamp DESC) AS rn "
			   f"FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE asOfDate < :beforeDate AND state_version = :state_version"
			   ") x WHERE rn = 1 ORDER BY asOfDate DESC")
		df = db.DataFrameFromSQL(sql, {"beforeDate": pd.Timestamp(beforeDate), "state_version": float(self.marketStateVersion)})
		db.Close()
		if df is None or df.empty: return
		sort_cols = ["asOfDate"] + (["record_timestamp"] if "record_timestamp" in df.columns else [])
		df = df.sort_values(sort_cols).drop_duplicates(subset="asOfDate", keep="last").tail(STATE_HISTORY_ROWS)  # one row per date
		states = [self._state_from_row(r) for _, r in df.iterrows()]
		hist = pd.DataFrame([st.ToDict() for st in states])
		hist["as_of_date"] = pd.to_datetime(hist["as_of_date"])
		self._adaptive_history_df = hist.set_index("as_of_date").sort_index()
		self._last_market_state = states[-1]                 # so expansion velocity continues correctly
		self.convex_duration = int(states[-1].convex_duration)  # resume, don't restart at 0
		self.PrintWrapper(f" Preloaded {len(states)} stored market states through {states[-1].as_of_date.date()}")

	def _state_calendar(self) -> pd.DatetimeIndex:
		"""5.7: trading days for 4.7+ states = the .INX calendar (CASH ticker), as BuildMarketStatesRaw uses. A stock with a
		price row on a holiday (bad data: ICGT, MCIC, MRIN.DL, PSG.DL on 2026-09-07) must not add a state row - it shifts
		every later percentile window by a row - and days after the index's last price (partial data) get no state."""
		if getattr(self, "_state_cal", None) is None or self._state_cal_end < self._endDate:
			p = PricingData(CONSTANTS.CASH_TICKER)
			p.LoadHistory(requestedStartDate=pd.Timestamp('1975-01-01'), requestedEndDate=self._endDate)
			self._state_cal = p.historicalPrices.sort_index().index.unique()
			self._state_cal_end = self._endDate
		return self._state_cal

	def _trading_dates(self) -> pd.DatetimeIndex:
		"""Union of loaded price dates. Replaces pd.bdate_range, which includes market holidays."""
		if self._trading_calendar is None or self._trading_calendar_count != len(self.priceData) or getattr(self, '_trading_calendar_epoch', 0) != PricingData.DataEpoch:	#12/13/26: or the chunked frames moved
			idx = pd.DatetimeIndex([])
			for p in self.priceData:
				idx = idx.union(p.historicalPrices.index)
			self._trading_calendar = idx.sort_values().unique()
			self._trading_calendar_count = len(self.priceData)
			self._trading_calendar_epoch = PricingData.DataEpoch
		return self._trading_calendar

	def _mania_context(self, dispersion):
		"""(disp_off_high, days_since_mania) from prior states. Mania in history is re-derived from the
		stored disp_pct/dvol_z, so it does not depend on how older rows were labeled."""
		hist = getattr(self, "_adaptive_history_df", None)
		if hist is None or hist.empty: return 1.0, NO_MANIA_DAYS
		recent = hist["dispersion"].tail(DISP_HIGH_LOOKBACK_ROWS - 1)
		peak = max(float(recent.max()) if len(recent) else dispersion, dispersion)
		off_high = float(dispersion / peak) if peak > 0 else 1.0
		days = NO_MANIA_DAYS
		if "disp_pct" in hist.columns and "dvol_z" in hist.columns:
			m = ((hist["disp_pct"] >= BLOWOFF_MANIA_PCT) & (hist["dvol_z"] >= BLOWOFF_MANIA_DVOL_Z)).to_numpy()
			idx = np.flatnonzero(m)
			if len(idx): days = int(len(m) - 1 - idx[-1])
		return off_high, days

	def _history_percentile_and_z(self, dispersion, downside_vol):
		"""Percentile of today's dispersion and z-score of downside vol vs prior stored states (excludes today)."""
		hist = getattr(self, "_adaptive_history_df", None)
		if hist is None or len(hist) < STATE_HISTORY_MIN_ROWS: return 0.5, 0.0
		h = hist.tail(STATE_HISTORY_ROWS)
		disp_pct = float((h["dispersion"] < dispersion).mean())
		mu, sd = h["downside_volatility"].mean(), h["downside_volatility"].std()
		dvol_z = 0.0 if (sd is None or pd.isna(sd) or sd <= 0) else float((downside_vol - mu) / sd)
		return disp_pct, dvol_z
	
	def _generate_market_state(self, forDate, universe_size):
		filterOptions = [(0,250)]
		multiverse_candidates = self.GetHighestPriceMomentumMulti(currentDate=forDate, filterOptions=filterOptions)
		candidate_universe = multiverse_candidates[0]
		if candidate_universe.empty or CONSTANTS.CASH_TICKER in candidate_universe.index or 'PC_1Year' not in candidate_universe.columns:
			market_state = None
		else:
			dispersion = self.compute_cross_sectional_dispersion(candidate_universe)
			autocorr = self.compute_momentum_autocorr(candidate_universe)
			downside_volatility = self.compute_downside_volatility(candidate_universe)
			stress = self.compute_stress_index(dispersion,autocorr,downside_volatility)
			leadership_tilt, corr_6m_1m, corr_1y_1m = self.compute_leadership_tilt(candidate_universe)
			disp_p75, disp_p40 = self._rolling_regime_percentiles()
			market_state = AdaptiveConvexMarketState(
				as_of_date=forDate,
				dispersion=dispersion,
				momentum_autocorr=autocorr,
				downside_volatility=downside_volatility,
				stress_index=stress,
				corr_6m_1m=corr_6m_1m,
				corr_1y_1m=corr_1y_1m,
				leadership_tilt=leadership_tilt,
				disp_p40=disp_p40,
				disp_p75=disp_p75,
				universe_size = universe_size or len(candidate_universe), #Note: this was the size requested, not necessarily the size found (0 = use the size found)
				state_version = self.marketStateVersion
				)
			self._set_crowding(market_state, forDate)	#6.34
		return market_state

	def _set_crowding(self, state, forDate):
		"""6.34: the leader-crowding measures (CrowdingMeasures) on this picker's universe; left None if they can't be measured."""
		try:
			d = ToTimestamp(forDate)
			key = tuple(sorted(self._tickerList))	#the picker trims its prices to ~80 rows before its start; the 12-month ranking needs a year
			cl = getattr(self, "_crowd_close", None)
			if getattr(self, "_crowd_key", None) != key or cl is None or cl.index.max() < d or cl.index.min() > d - pd.Timedelta(days=380):
				db = PTADatabase()
				if not db.Open(): return
				hi = max(d, ToTimestamp(self._endDate)) if self._endDate is not None else d
				fr = []
				for i in range(0, len(key), 300):
					inl = ",".join("'" + x.replace("'", "''") + "'" for x in key[i:i + 300])
					fr.append(db.DataFrameFromSQL(f"SELECT Ticker, [Date], [Close] FROM PricesDaily WHERE Ticker IN ({inl}) AND [Date] >= :a AND [Date] <= :b", {"a": d - pd.Timedelta(days=400), "b": hi}))
				db.Close()
				px = pd.concat(fr); px['Date'] = pd.to_datetime(px['Date'])
				self._crowd_close, self._crowd_key = px.pivot_table(index='Date', columns='Ticker', values='Close', aggfunc='last').astype(float), key
			close = self._crowd_close
			if getattr(self, "_crowd_inx", None) is None or self._crowd_inx.index.max() < ToTimestamp(forDate):
				p = PricingData('.INX')
				p.LoadHistory(requestedStartDate=ToTimestamp(forDate) - pd.Timedelta(days=CONSTANTS.REQUIRED_LOOKBACK), requestedEndDate=max(ToTimestamp(forDate), ToTimestamp(self._endDate) if self._endDate is not None else ToTimestamp(forDate)))
				self._crowd_inx = p.historicalPrices['Close'].astype(float).sort_index()
				self._crowd_inx = self._crowd_inx[~self._crowd_inx.index.duplicated(keep='last')]
			for k, v in CrowdingMeasures(close, list(self._tickerList), forDate, self._crowd_inx).items(): setattr(state, k, v)
		except Exception as e:
			print(f" Market state {pd.Timestamp(forDate).date()}: crowding not measured ({e})")

	def _compute_state_confidence_from_history(self, new_state, window=5):
		if self._adaptive_history_df is None or self._adaptive_history_df.empty:
			return 0.5  # neutral startup confidence
		hist = self._adaptive_history_df.tail(window - 1)
		modes = list(hist["mode_label"]) + [new_state.GetModeLabel()]
		dispersions = list(hist["dispersion"]) + [new_state.dispersion]
		autocorrs = list(hist["momentum_autocorr"]) + [new_state.momentum_autocorr]
		stresses = list(hist["stress_index"]) + [new_state.stress_index]
		latest_mode = modes[-1]
		label_score = modes.count(latest_mode) / len(modes)
		disp_std = np.std(dispersions)
		auto_std = np.std(autocorrs)
		stress_std = np.std(stresses)
		stability_score = 1.0 / (1.0 + 5.0 * (disp_std + auto_std + stress_std))
		persistence_score = min(new_state.convex_duration / 60.0, 1.0)
		confidence = (
			0.5 * label_score +
			0.3 * stability_score +
			0.2 * persistence_score
		)
		return float(np.clip(confidence, 0.0, 1.0))
	
	def _get_market_state(self, forDate, universe_size):
		prev_state = getattr(self, "_last_market_state", None)
		# Stored rows are read-only during backtests: they come from the explicit build
		# (PriceDatabaseUpdate.py 4 -> Generate_Picks_For_SQL_DateRange) and are used as stored, so every run sees
		# the same states whatever its start date or universe. Only a missing date (new recent days) is generated
		# and saved here. rebuildMarketStates ignores stored rows and regenerates every date.
		market_state = None if self.rebuildMarketStates else self._get_market_state_from_sql(forDate, universe_size)
		if market_state:
			if market_state.universe_size < UNIVERSE_SIZE_MIN:	#stored row was built from a shrunken universe: rebuild the market states
				print(f" Market state {pd.Timestamp(forDate).date()}: stored universe_size {market_state.universe_size} < {UNIVERSE_SIZE_MIN}. Rebuild the market states.")
				assert(False)
			self.convex_duration = int(market_state.convex_duration)
			self._last_market_state = market_state
			self._append_adaptive_state(market_state)
			return market_state
		#6.6: before the first stored state (too little history for 1-year returns: 1980 to 1981-02) - no state, hold cash.
		#Checked before the universe size: the history warm-up passes the current month's universe for earlier days
		#(a 6.6 rebuild saved January 1981 states from the February list). The explicit build is the only source of these days.
		first = None if self.rebuildMarketStates else self._first_stored_state_date()
		if first is not None and pd.Timestamp(forDate) < first:
			if not getattr(self, "_warned_state_warmup", False):
				print(f" Market state {pd.Timestamp(forDate).date()}: before the first stored {self.marketStateVersion} state ({first.date()}): holding cash")
				self._warned_state_warmup = True
			return None
		#4.6-P: a shrunken universe corrupts states; stop instead of building one. 5.9: checked only here, so a narrower
		#run (SP500Only: ~130 stocks in 1995) reads the stored canonical states instead of stopping before it gets to them.
		if universe_size < UNIVERSE_SIZE_MIN:
			print(f" Market state {pd.Timestamp(forDate).date()}: no stored state and universe_size {universe_size} < {UNIVERSE_SIZE_MIN}, can't build one. Loaded tickers: {len(self.priceData)}")
			assert(False)
		market_state = self._generate_market_state(forDate, universe_size)
		if not market_state: return None
		if self.marketStateVersion >= MARKET_STATE_VERSION_2PHASE:	#5.6: same rule as the phase 2 build (DeriveStateFields)
			DeriveStateFields(market_state, self._adaptive_history_df)
			self.convex_duration = market_state.convex_duration
			if self.saveGeneratedStates: market_state.SaveToSQL()
			self._new_state_dates.add(pd.Timestamp(market_state.as_of_date))
			self._last_market_state = market_state
			self._append_adaptive_state(market_state)
			return market_state
		market_state.set_expansion_state(prev_state)
		market_state.disp_pct, market_state.dvol_z = self._history_percentile_and_z(market_state.dispersion, market_state.downside_volatility)
		market_state.disp_off_high, market_state.days_since_mania = self._mania_context(market_state.dispersion)
		if market_state.universe_size < UNIVERSE_SIZE_MIN:	#stored row was built from a shrunken universe: delete and rebuild the states
			print(f" Market state {pd.Timestamp(forDate).date()}: stored universe_size {market_state.universe_size} < {UNIVERSE_SIZE_MIN}. Rebuild the market states.")
			assert(False)
		if market_state.universe_size < UNIVERSE_SIZE_WARN:
			self.PrintWrapper(f" Market state {pd.Timestamp(forDate).date()}: universe_size {market_state.universe_size} < {UNIVERSE_SIZE_WARN} (check for missing prices)")
		confidence = self._compute_state_confidence_from_history(market_state)
		if market_state.geometry_state == "CONVEX":
			self.convex_duration += 1
		else:
			self.convex_duration = 0			
		market_state.convex_duration = self.convex_duration
		market_state.state_confidence = confidence
		if self.saveGeneratedStates: market_state.SaveToSQL()
		self._new_state_dates.add(pd.Timestamp(market_state.as_of_date))
		self._last_market_state = market_state		
		self._append_adaptive_state(market_state)
		return market_state		

	def _hydrate_market_state_history(self, toDate: pd.Timestamp, universe_size):
		if self._adaptive_history_df is None or self._adaptive_history_df.empty:
			self._preload_state_history(toDate)
		lookback_start = toDate - pd.offsets.BDay(ADAPTIVE_WARMUP_DAYS)
		if self._adaptive_history_df is not None and not self._adaptive_history_df.empty:
			last_date = self._adaptive_history_df.index.max()
			start_date = max(last_date + pd.offsets.BDay(1), lookback_start)
		else:
			start_date = lookback_start
		cal = self._state_calendar() if self.marketStateVersion >= MARKET_STATE_VERSION_2PHASE else self._trading_dates()	#5.7
		if len(cal):
			prior = cal[cal <= toDate]
			if len(prior): toDate = prior[-1]          # holiday/weekend -> last trading day
		bdays = cal[(cal >= start_date) & (cal < toDate)]   # trading days only (no holidays), excluding toDate
		for d in bdays:
			if self._adaptive_history_df is not None and d in self._adaptive_history_df.index:
				continue
			state = self._get_market_state(d, universe_size)
			if state is None: continue
		# Process toDate exactly once: a second pass would compare the state with itself
		# (zero expansion velocity) and count convex_duration twice.
		last = getattr(self, "_last_market_state", None)
		if last is not None and pd.Timestamp(last.as_of_date) == pd.Timestamp(toDate):
			return last
		return self._get_market_state(toDate, universe_size)

	def _get_market_state_smoothed(self, forDate, universe_size):
		current_state = self._hydrate_market_state_history(forDate, universe_size)
		if current_state is None or self._adaptive_history_df is None or self._adaptive_history_df.empty:
			return current_state
		window_size = 5
		hist = self._adaptive_history_df.tail(window_size)
		if hist.empty:
			return current_state
		self._raw_dispersion = current_state.dispersion	#6.67: the gate is fed the raw value, like the stored days it is compared with
		smoothed = current_state
		smoothed.dispersion        = hist["dispersion"].mean()
		smoothed.momentum_autocorr = hist["momentum_autocorr"].mean()
		smoothed.leadership_tilt   = hist["leadership_tilt"].mean()
		smoothed.state_confidence  = hist["state_confidence"].mean()
		# Compute EWM of expansion_velocity over the history window.
		# A single day of negative velocity is noise (Spearman 0.018 at 21d).
		# Sustained negative velocity over 5 days is a genuine regime deterioration
		# signal that should reduce conviction and concentration.
		# span=5 gives ~50% weight to the most recent 2 days, decaying smoothly.
		if "expansion_velocity" in hist.columns:
			vel_series = hist["expansion_velocity"].dropna()
			if len(vel_series) >= 2:
				smoothed.velocity_ewm = float(
					vel_series.ewm(span=5, adjust=False).mean().iloc[-1]
				)
			elif len(vel_series) == 1:
				smoothed.velocity_ewm = float(vel_series.iloc[-1])
			# else: leave at dataclass default 0.0
		# 4.6-M: persist velocity_ewm (row was inserted before smoothing) and keep history in sync.
		if self._adaptive_history_df is not None and smoothed.as_of_date in self._adaptive_history_df.index:
			self._adaptive_history_df.loc[smoothed.as_of_date, "velocity_ewm"] = smoothed.velocity_ewm
		if self.marketStateVersion < MARKET_STATE_VERSION_2PHASE and pd.Timestamp(smoothed.as_of_date) in self._new_state_dates and getattr(self, "_last_saved_velocity_date", None) != smoothed.as_of_date:
			if self.saveGeneratedStates: smoothed.SaveVelocityEwmToSQL()
			self._last_saved_velocity_date = smoothed.as_of_date
		return smoothed
	
	def GetAdaptiveConvexPicks(self, currentDate):
		# Pre-fetch all filters any regime path may need.
		# F4 (acceleration): EXPANDING CONVEX only, fetched at 3 stocks.
		# F8 (accel vs trend quality): replaces F6 across all blends — better DD, similar CAGR.
		# F10 (shopping/discount): controlled pullback + intact trend; never generates cash
		#      because it only amplifies votes already cast by other filters via vote boost in
		#      _blend_from_multiverse. Including it in filterOptions here pre-fetches candidates
		#      so the vote boost logic has PathologyScore/LogDrawdown/PC_3Month available.
		if len(self._tickerList) == 0: return CASH_RESULT.copy()	#6.1: empty list (a _PIT list in January 1980 has no prior month): no state can be built
		if self.adaptiveDailyVotes and self.priceData:	#6.44 _AV: every trading day's votes, each computed with that day's own state and candidates
			tidx = self.priceData[0].historicalPrices.index
			if self._pick_history is not None and len(self._pick_history): start = tidx > pd.Timestamp(self._pick_history['as_of_date'].max())	#the days since the last vote
			elif self.replayPickWindow: start = tidx >= ToTimestamp(currentDate) - pd.Timedelta(days=STORED_PICKS_WARMUP_DAYS)	#first pick: the window's days before it, as the stored picks replay
			else: start = tidx > ToTimestamp(currentDate)
			for d in tidx[start & (tidx < ToTimestamp(currentDate))]: self._adaptive_votes(d)
		todays_picks = self._adaptive_votes(currentDate)
		if todays_picks is None: return CASH_RESULT.copy()
		return self._apply_cluster_cap(self._apply_diversifier(self._apply_residual(self._apply_weight_cap(self._apply_inv_vol(todays_picks, currentDate)), currentDate), currentDate), currentDate)	#6.20 _WC, 6.37 _RM, 6.23 _DV, 6.31 _CC

	def _adaptive_votes(self, currentDate):
		"""GetAdaptiveConvexPicks' daily part (6.44 split out): the day's market state, its filters' votes appended to the rolling
		pick history and the window's picks (state max weight applied); None when no state (cash). The stored picks call it every
		day; backtests re-pick every reEvaluationInterval days and, with adaptiveDailyVotes, call it for the skipped days too."""
		filterOptions = [(0,250),(4,3),(8,3),(10,5)] + ADAPTIVE_BLEND_VOTERS	#6.57: was + DEFAULT_BLEND (same list)
		if self.adaptiveFilterSet in (4, 5): filterOptions += [(11,5)]	#6.32: sets 4/5 use filter 11
		if self.adaptiveFilterSet >= 2: filterOptions += [(6,3),(9 + VA_FILTER_OFFSET,3),(4 + VA_FILTER_OFFSET,3)]	#set 2 votes with F6 at 3 stocks (ADAPTIVE_BLEND_VOTERS has it at 1), 9v and 4v
		if self.residualVote: filterOptions += [(15,3)]	#6.38 _RV
		multiverse_candidates = self.GetHighestPriceMomentumMulti(currentDate=currentDate, filterOptions=filterOptions)
		universe_size = len(multiverse_candidates[0])
		market_state = self._get_market_state_smoothed(self._data_day(currentDate, 'S'), universe_size)	#6.42: in backtests the state built from the prior day's close
		if not market_state:
			return None
		if self.postManiaDays > 0: market_state.post_mania_days = self.postManiaDays	#5.9 _PMD
		if self.maniaGapPct > 0: market_state.mania_gap_pct = self.maniaGapPct	#6.28 _MG
		if self.meltupSpread: market_state.meltup_spread = True	#6.29 _MU
		if self._div_disp is not None: self._div_disp.Add(self._data_day(currentDate, 'S'), getattr(self, '_raw_dispersion', market_state.dispersion))	#6.33: states built in this run join the gate (6.67: raw, was the 5-day mean)
		filters = market_state.GetExecutionFilters(filterSet=self.adaptiveFilterSet)
		if self.adaptiveFilterMap and filters:	#6.58 _FM: swap or drop filters in the state's list (an emptied list keeps the original)
			mapped = [self.adaptiveFilterMap.get(f, f) for f in filters]; mapped = [f for f in mapped if f is not None]
			if mapped: filters = mapped
		if self.residualVote and filters: filters = list(filters) + [15]	#6.38 _RV: residual momentum adds a vote in every state
		window_size = market_state.GetRollingWindowSize()
		if self.adaptiveWindows and not (USE_BREAKING_SHORT_WINDOW and market_state.blowoff_state == "MANIA_BREAKING"):	#6.45 _AW: by leadership state (a breaking mania keeps its short window)
			window_size = self.adaptiveWindows[{"STABLE": 0, "TRANSITIONAL": 1}.get(market_state.leadership_state, 2)]
		stock_count = self.adaptiveStockCount if self.adaptiveStockCount > 0 else market_state.GetStockCount()	#5.6 _S<n>
		todays_picks = self._blend_from_multiverse(multiverse_candidates, filters)
		todays_picks = self._rolling_history_append(
			currentDate=currentDate,
			todays_picks=todays_picks,
			window_size=window_size,
			max_picks=stock_count,
			keep_days=ADAPTIVE_VOTE_KEEP_DAYS if self.adaptiveDailyVotes else 0	#6.45 (6.46: adaptiveDailyVotes is always on)
		)
		max_w = market_state.GetMaxWeight()
		if max_w is not None:
			todays_picks = self._cap_weights(todays_picks, max_w)   # 4.6-I
		return todays_picks

	def _dip_matrix(self):
		"""6.35: Close and PC_1Year of every loaded ticker as date x ticker frames, plus the trading days (dates at least half the
		tickers have a close). Rebuilt when the ticker list changes (AlignToList, monthly)."""
		key = (tuple(sorted(self._tickerList)), PricingData.DataEpoch)	#12/13/26: DataEpoch: rebuilt when chunked frames move (Prices.py)
		if getattr(self, '_dip_cache_key', None) != key:
			def frame(col):
				parts = {p.ticker: p.historicalPrices[col][~p.historicalPrices.index.duplicated(keep='last')] for p in self.priceData if col in p.historicalPrices.columns}
				return pd.concat(parts, axis=1).sort_index().astype(float) if parts else pd.DataFrame()
			close, pc1 = frame('Close'), frame('PC_1Year')
			cal = close.index[close.notna().sum(axis=1) >= max(1, close.shape[1] // 2)] if not close.empty else pd.DatetimeIndex([])
			self._dip_cache, self._dip_cache_key = (close, pc1, cal), key
		return self._dip_cache

	def RiskOffDipPicks(self, currentDate, minPull: float = 1.0, maxNames: int = 10) -> pd.Series:
		"""6.35 _RD: the risk-off dip sleeve's names for currentDate - the top DIP_MOMENTUM_PCT of the universe by PC_1Year whose
		rubber-band pull (RubberBandPull) is above minPull, strongest first, at most maxNames. Returns ticker -> pull; empty when
		fewer than DIP_MIN_NAMES qualify."""
		empty = pd.Series(dtype=float)
		if not self.priceData: return empty
		close, pc1, cal = self._dip_matrix()
		d = self._data_day(ToTimestamp(currentDate), 'R')	#6.42
		days = cal[cal <= d]
		need = DIP_LONG + DIP_CHASE_LAG + 1
		if len(days) < need: return empty
		c = close.loc[days[-(need + 20):]]
		c = c.loc[:, c.iloc[-need:].notna().all() & (c.iloc[-1] > 0)]
		mom = pc1.loc[:d].ffill(limit=5).iloc[-1].reindex(c.columns).dropna()
		if mom.empty: return empty
		leaders = mom[mom.rank(pct=True) >= DIP_MOMENTUM_PCT].index
		pull = RubberBandPull(c[leaders]).dropna()
		pull = pull[pull > minPull].nlargest(maxNames)
		return pull if len(pull) >= DIP_MIN_NAMES else empty

	def BasketReturn(self, tickers, fromDate, toDate) -> float:
		"""6.35: equal-weight close-to-close return of tickers from fromDate to toDate (last closes on or before each); NaN if none priced."""
		close, _, _ = self._dip_matrix()
		names = [t for t in tickers if t in close.columns]
		if not names: return np.nan
		a = close.loc[:ToTimestamp(fromDate), names].ffill().iloc[-1]
		b = close.loc[:ToTimestamp(toDate), names].ffill().iloc[-1]
		r = (b / a - 1).replace([np.inf, -np.inf], np.nan).dropna()
		return float(r.mean()) if len(r) else np.nan

	def SetDiversifier(self, params):
		"""6.24 _DV: copies the diversifier sleeve settings from a TradeModelParams (diversifierShare 0 = off)."""
		self.diversifierShare = float(params.diversifierShare)
		self.diversifierCount, self.diversifierDaily = int(params.diversifierCount), int(params.diversifierDaily)
		self.diversifierPoolPct, self.diversifierWindow = float(params.diversifierPoolPct), int(params.diversifierWindow)
		self.diversifierLookback = int(params.diversifierLookback)
		self.diversifierStateShares = DiversifierStateShares(params.diversifierStateShares)	#raises on an unknown label
		self._div_states = StoredStateLabels(params.marketStateVersion) if self.diversifierShare > 0 and self.diversifierStateShares else None
		self.diversifierDispersionPct = float(getattr(params, 'diversifierDispersionPct', 0.0))
		self.diversifierDispersionYears = int(getattr(params, 'diversifierDispersionYears', 0) or 0)	#6.67 _Y
		self.diversifierDispersionExit = float(getattr(params, 'diversifierDispersionExit', 0.0) or 0.0)	#6.67 _E
		self.momentumSort = str(getattr(params, 'momentumSort', '') or '')	#6.30 _SM (both models)
		self.skipMonth = bool(getattr(params, 'skipMonth', False))	#6.59 _SK1
		self.dvolTilt = float(getattr(params, 'dvolTilt', 0.0)) if params.filterOption == 99 else 0.0	#6.60 _DT (Blended only)
		self.extensionTilt = float(getattr(params, 'extensionTilt', 0.0)) if params.filterOption == 99 else 0.0	#6.66 _XT (Blended only)
		self.extensionShare, self.extensionManiaOnly = float(getattr(params, 'extensionShare', 0.1)), bool(getattr(params, 'extensionManiaOnly', False))
		if self.extensionTilt > 0 and getattr(params, 'useStoredPicks', False): raise ValueError("_XT: changes the daily picks; compute them (useStoredPicks False)")
		if self.dvolTilt > 0 and getattr(params, 'useStoredPicks', False) and abs(self.dvolTilt - TradeModelParams.Production('blended').dvolTilt) > 1e-9: raise ValueError("_DT: the stored picks carry the production tilt only (6.64); compute picks for another strength (useStoredPicks False)")
		self.clusterCap, self.clusterCorr = float(getattr(params, 'clusterCap', 0.0)), float(getattr(params, 'clusterCorr', 0.6))	#6.31 _CC (both models)
		self.clusterExcess = str(getattr(params, 'clusterExcess', '') or 'cash')	#6.39
		self.invVolWeight = float(getattr(params, 'invVolWeight', 0.0) or 0.0)	#6.43 _IV
		if self.invVolWeight < 0: raise ValueError(f"invVolWeight {self.invVolWeight} must be >= 0")
		if self.clusterExcess not in CLUSTER_EXCESS: raise ValueError(f"clusterExcess {self.clusterExcess} is not one of {CLUSTER_EXCESS}")
		self.meltupSpread = bool(getattr(params, 'meltupSpread', False))	#6.29 _MU (adaptive; read here like maniaGapPct)
		self.maniaGapPct = float(getattr(params, 'maniaGapPct', 0.0))	#6.28 _MG: not a sleeve setting; read here because AlphaTrader calls SetDiversifier for both models
		self.diversifierPoolLow, self.diversifierMomentum = float(getattr(params, 'diversifierPoolLow', 0.0)), str(getattr(params, 'diversifierMomentum', 'PC_1Year'))
		if self.diversifierMomentum not in DIVERSIFIER_MOMENTUM: raise ValueError(f"diversifierMomentum {self.diversifierMomentum} is not one of {sorted(DIVERSIFIER_MOMENTUM)}")
		if not 0 <= self.diversifierPoolLow < self.diversifierPoolPct: raise ValueError(f"diversifierPoolLow {self.diversifierPoolLow} must be in [0, diversifierPoolPct {self.diversifierPoolPct})")
		self._div_disp = StoredDispersionGate(params.marketStateVersion, self.diversifierDispersionPct, self.diversifierDispersionYears, self.diversifierDispersionExit) if self.diversifierShare > 0 and self.diversifierDispersionPct > 0 else None
		self.residualShare, self.residualCount = float(getattr(params, 'residualShare', 0.0)), int(getattr(params, 'residualCount', 5))	#6.37 _RM (both models; read here like the sleeve)
		self.residualVote = bool(getattr(params, 'residualVote', False))	#6.38 _RV (adaptive)
		self.adaptiveFilterMap = ParseFilterMap(getattr(params, 'adaptiveFilterMap', ''))	#6.58 _FM (adaptive)
		if not 0 <= self.residualShare < 1 or self.residualCount < 1: raise ValueError(f"residualShare {self.residualShare} must be in [0, 1) and residualCount {self.residualCount} >= 1")

	def _diversifier_matrix(self):
		"""Close and PC_1Year of every loaded ticker as date x ticker frames, plus the trading days (dates at least half the
		tickers have a close). Rebuilt when the ticker list changes (AlignToList, monthly)."""
		key = (tuple(sorted(self._tickerList)), self.diversifierMomentum, PricingData.DataEpoch)	#12/13/26: DataEpoch: rebuilt when chunked frames move (Prices.py)
		if self._div_cache_key != key:
			def frame(col):
				return pd.concat({p.ticker: p.historicalPrices[col][~p.historicalPrices.index.duplicated(keep='last')] for p in self.priceData if col in p.historicalPrices.columns}, axis=1).sort_index().astype(float)
			close, pc1 = frame('Close'), frame(self.diversifierMomentum)	#6.27: the ranking column
			cal = close.index[close.notna().sum(axis=1) >= max(1, close.shape[1] // 2)]
			self._div_cache, self._div_cache_key = (close, pc1, cal), key
		return self._div_cache

	def _alternative_daily(self, t, leaders):
		"""6.24: day t's alternative picks - the diversifierDaily highest PC_1Year (> 0) stocks among the diversifierPoolPct of
		the universe whose daily returns over the last diversifierLookback trading days (to t) correlate least with the
		leaders' weighted basket. One vote each (TargetHoldings 1)."""
		empty = pd.DataFrame(columns=['TargetHoldings', 'Point_Value'])
		close, pc1, _ = self._diversifier_matrix()
		lb = max(20, self.diversifierLookback)
		pos = close.index.searchsorted(t, side='right')
		if pos < lb + 1: return empty
		c = close.iloc[pos - lb - 1:pos]
		r = c.pct_change().iloc[1:]
		ok = (r.notna().mean() >= 0.8) & c.iloc[-1].notna()
		r = r.loc[:, ok].fillna(0.0)
		lead = [x for x in leaders.index if x in r.columns]
		if not lead: return empty
		w = leaders[lead].astype(float)
		basket = r[lead].to_numpy() @ (w / w.sum()).to_numpy()
		cand = [x for x in r.columns if x not in leaders.index]
		if not cand: return empty
		R = r[cand].to_numpy()
		Rc, bc = R - R.mean(axis=0), basket - basket.mean()
		den = np.sqrt((Rc ** 2).sum(axis=0)) * np.sqrt((bc ** 2).sum())
		with np.errstate(invalid='ignore', divide='ignore'):
			corr = pd.Series(np.where(den > 0, (Rc * bc[:, None]).sum(axis=0) / den, np.nan), index=cand).dropna()
		n = max(1, int(round(len(self._tickerList) * self.diversifierPoolPct)))
		pool = corr.nsmallest(n).index
		if self.diversifierPoolLow > 0: pool = pool[int(round(len(self._tickerList) * self.diversifierPoolLow)):]	#6.27: skip the least correlated
		mom = pc1.iloc[:pos][pool].ffill(limit=5).iloc[-1].dropna()
		mom = mom[mom > 0].nlargest(self.diversifierDaily)
		return pd.DataFrame({'TargetHoldings': 1.0, 'Point_Value': 0.0}, index=mom.index)

	def _diversifier_share(self, d):
		"""6.24: the sleeve share for d - the largest diversifierStateShares value whose label is in the prior day's stored
		state, else diversifierShare."""
		if self._div_disp is not None and not self._div_disp.OnBefore(d): return 0.0	#6.26: dispersion below the gate
		if self._div_states is None: return self.diversifierShare
		labels = self._div_states.Before(d)
		hits = [v for k, v in self.diversifierStateShares.items() if k in labels]
		return max(hits) if hits else self.diversifierShare

	def _apply_diversifier(self, picks, currentDate):
		"""6.24 (TradeModelParams.diversifierShare, _DV<pct>): keep the leader picks and blend in a sleeve of stocks that move
		differently from them, for leadership changes. Every trading day since the last call (the window's days before the
		first call) gets its alternative picks (_alternative_daily, against the current leaders); the sleeve is the
		diversifierCount names with the most votes over the last diversifierWindow trading days, not already leaders,
		weighted by votes, at _diversifier_share of the stocks (scaled down when fewer names than diversifierCount). The
		leaders are scaled to the rest; the cash row is untouched (risk-off cash is applied later, on the whole). 0 = unchanged."""
		self._sleeve_names = []	#6.39: the names this call adds (the cluster cap's 'sleeve' excess goes to them)
		if self.diversifierShare <= 0 and not self.diversifierStateShares: return picks
		if picks is None or picks.empty or not self.priceData: return picks
		mask = picks.index != CONSTANTS.CASH_TICKER
		leaders = picks.loc[mask, "TargetHoldings"].astype(float)
		leaders = leaders[leaders > 0]
		stock_total = float(leaders.sum())
		if leaders.empty or stock_total <= 0: return picks
		d = ToTimestamp(currentDate); dd = self._data_day(d, 'D')	#6.42: price windows end on the data day; the state gate (_diversifier_share) is already the prior day's
		_, _, cal = self._diversifier_matrix()
		h = self._alt_history
		start = h['as_of_date'].max() if h is not None and len(h) else cal[max(0, cal.searchsorted(dd, side='right') - self.diversifierWindow)] - pd.Timedelta(days=1)
		for t in cal[(cal > start) & (cal <= dd)]:
			daily = self._alternative_daily(t, leaders).assign(as_of_date=t)
			h = daily if h is None or not len(h) else pd.concat([h[h['as_of_date'] != t], daily])
		if h is None or not len(h): return picks
		days = cal[cal <= dd][-self.diversifierWindow:]
		h = h[h['as_of_date'] >= days[0]]
		self._alt_history = h
		votes = h.groupby(level=0)['TargetHoldings'].sum()
		votes = votes[~votes.index.isin(picks.index)].sort_values(ascending=False).head(self.diversifierCount)
		share = self._diversifier_share(d) * min(1.0, len(votes) / max(1, self.diversifierCount))
		if votes.empty or share <= 0: return picks
		picks = picks.copy()
		picks.loc[mask, "TargetHoldings"] = picks.loc[mask, "TargetHoldings"].astype(float) * (1 - share)
		for t, v in (votes / votes.sum()).items():
			row = {c: 0.0 for c in picks.columns}
			row["TargetHoldings"] = stock_total * share * float(v)
			picks.loc[t] = row
		self._sleeve_names = list(votes.index)
		if self.verbose: print(f" Diversifier {FormatDate(d)}: {', '.join(votes.index)} ({share:.0%} of the stocks)")
		return picks

	def _residual_scores(self, currentDate) -> pd.Series:
		"""6.37: residual momentum of the loaded universe at the last month end before currentDate (Blitz, Huij and Martens 2011):
		each stock's monthly returns regressed on the S&P 500's (.INX) over the 36 months to that month end (24 minimum, the 11
		months before it all present); score = the residuals of those 11 months (t-11..t-1, skipping the last month) summed and
		divided by their standard deviation. No risk-free rate (the study's excess returns change little: the intercept takes it).
		Cached per month and universe."""
		t = ToTimestamp(currentDate).to_period('M') - 1
		key = (t, tuple(sorted(self._tickerList)))
		if self._res_key == key: return self._res_cache
		if self._res_inx is None:
			df = PTADatabase().DataFrameFromSQL("SELECT [Date], [Close] FROM PricesDaily WHERE Ticker = '.INX' ORDER BY [Date]")
			c = pd.Series(df['Close'].astype(float).values, index=pd.to_datetime(df['Date']))
			self._res_inx = c[~c.index.duplicated(keep='last')]
		def monthly(x): return x.groupby(x.index.to_period('M')).last()
		if self._res_monthly is None or getattr(self, '_res_epoch', 0) != PricingData.DataEpoch: self._res_monthly, self._res_epoch = {}, PricingData.DataEpoch	#12/13/26: rebuilt when chunked frames move
		for p in self.priceData:	#month-end closes from the pre-start lookback (PricingData._lookbackBuffer, 5 years) and the history
			if p.ticker not in self._res_monthly and 'Close' in p.historicalPrices.columns:
				b = getattr(p, '_lookbackBuffer', None)
				c = pd.concat([b['Close'] if b is not None and 'Close' in b.columns else pd.Series(dtype=float), p.historicalPrices['Close']]).astype(float)
				self._res_monthly[p.ticker] = monthly(c[~c.index.duplicated(keep='last')].sort_index().dropna())
		mc = pd.concat({x: self._res_monthly[x] for x in self._tickerList if x in self._res_monthly}, axis=1).sort_index()
		mc = mc[mc.index <= t]
		mi = monthly(self._res_inx[self._res_inx.index < (t + 1).to_timestamp()])
		scores = {}
		if len(mc) and mc.index[-1] == t:
			R = mc.pct_change(fill_method=None).iloc[-36:]
			m = mi.pct_change().reindex(R.index)
			for x in R.columns:
				if x == CONSTANTS.CASH_TICKER: continue
				y = R[x]; ok = y.notna() & m.notna()
				if ok.sum() < 24 or not ok.iloc[-12:-1].all(): continue
				X = np.column_stack([np.ones(int(ok.sum())), m[ok].to_numpy()])
				b = np.linalg.lstsq(X, y[ok].to_numpy(), rcond=None)[0]
				e = (y[ok].to_numpy() - X @ b)[-12:-1]
				sd = e.std(ddof=1)
				if sd > 0: scores[x] = e.sum() / sd
		self._res_cache, self._res_key = pd.Series(scores, dtype=float), key
		return self._res_cache

	def _apply_residual(self, picks, currentDate):
		"""6.37 (TradeModelParams.residualShare, _RM<pct>): residualShare of the stock weight goes, equally, to the residualCount
		stocks with the highest residual momentum (_residual_scores, > 0); a name already picked gets the weight added. The other
		picks are scaled to the rest; the cash row is untouched. The study (experiments/momentum_signals, 12/8/26) found the
		residual top names mostly different from the 1-year momentum leaders (21% overlap) and steadier in bear markets; a third
		to a half of the portfolio in them lifted Sharpe 0.72 -> 0.81-0.85. 0 = unchanged."""
		if self.residualShare <= 0 or picks is None or picks.empty or not self.priceData: return picks
		mask = picks.index != CONSTANTS.CASH_TICKER
		w = picks.loc[mask, "TargetHoldings"].astype(float)
		stock_total = float(w[w > 0].sum())
		if stock_total <= 0: return picks
		s = self._residual_scores(currentDate)
		top = s[s > 0].nlargest(self.residualCount)
		if top.empty: return picks
		share = self.residualShare * min(1.0, len(top) / self.residualCount)
		picks = picks.copy()
		picks.loc[mask, "TargetHoldings"] = w * (1 - share)
		for x in top.index:
			add = stock_total * share / len(top)
			if x in picks.index: picks.loc[x, "TargetHoldings"] = float(picks.loc[x, "TargetHoldings"]) + add
			else:
				row = {c: 0.0 for c in picks.columns}; row["TargetHoldings"] = add; picks.loc[x] = row
		if self.verbose: print(f" Residual sleeve {FormatDate(ToTimestamp(currentDate))}: {', '.join(top.index)} ({share:.0%} of the stocks)")
		return picks

	@staticmethod
	def _correlation_groups(c: np.ndarray, threshold: float) -> np.ndarray:
		"""6.31: average-linkage groups of a correlation matrix: groups merge while the average pairwise correlation between
		them is >= threshold. Returns a group label per row."""
		groups = [[i] for i in range(len(c))]
		while len(groups) > 1:
			best, pair = -2.0, None
			for a in range(len(groups)):
				for b in range(a + 1, len(groups)):
					m = float(c[np.ix_(groups[a], groups[b])].mean())
					if m > best: best, pair = m, (a, b)
			if best < threshold: break
			a, b = pair; groups[a] = groups[a] + groups[b]; del groups[b]
		lab = np.empty(len(c), dtype=int)
		for g, members in enumerate(groups): lab[members] = g
		return lab

	def _apply_cluster_cap(self, picks, currentDate):
		"""6.31 (TradeModelParams.clusterCap, _CC<pct>): no group of picks whose 63-day daily returns move together (average
		correlation >= clusterCorr) may hold more than clusterCap of the picks; each over-cap group is scaled down and the
		excess goes to the cash row. 0 = unchanged."""
		if self.clusterCap <= 0 or picks is None or picks.empty or not self.priceData: return picks
		cash = CONSTANTS.CASH_TICKER
		total = float(picks['TargetHoldings'].astype(float).sum())
		w = picks.loc[picks.index != cash, 'TargetHoldings'].astype(float)
		w = w[w > 0]
		close, _, cal = self._diversifier_matrix()
		names = [t for t in w.index if t in close.columns]
		if len(names) < 2 or total <= 0: return picks
		days = cal[cal <= self._data_day(ToTimestamp(currentDate), 'C')][-(CLUSTER_LOOKBACK + 1):]	#6.42
		r = close.loc[days, names].pct_change(fill_method=None).iloc[1:]
		c = np.array(r.corr(min_periods=20).fillna(0.0).clip(-1, 1).to_numpy(), dtype=float)
		np.fill_diagonal(c, 1.0)
		lab = self._correlation_groups(c, self.clusterCorr)
		ws = w[names]
		sums = ws.groupby(lab).sum()
		over = sums[sums > self.clusterCap * total + 1e-12]
		if over.empty: return picks
		picks = picks.copy(); excess = 0.0
		for g, s in over.items():
			members = [n for n, l in zip(names, lab) if l == g]
			scale = self.clusterCap * total / s
			picks.loc[members, 'TargetHoldings'] = picks.loc[members, 'TargetHoldings'].astype(float) * scale
			excess += s * (1 - scale)
		if self.clusterExcess != 'cash':	#6.39: the excess to other picks, not cash; what no group can take stays in cash
			excess = self._place_cluster_excess(picks, names, lab, set(over.index), excess, total)
		if cash in picks.index: picks.loc[cash, 'TargetHoldings'] = float(picks.loc[cash, 'TargetHoldings']) + excess
		else:
			row = {c_: 0.0 for c_ in picks.columns}; row['TargetHoldings'] = excess; picks.loc[cash] = row
		if self.verbose: print(f" Cluster cap {FormatDate(ToTimestamp(currentDate))}: {excess / total:.0%} to cash")
		return picks

	def _data_day(self, d, part: str = ''):
		"""6.42: the last day whose prices the picks for d may use - the prior trading day when priorDayData (backtests), else d.
		6.46: part (a SAME_DAY_PARTS key) in sameDayParts keeps d (the look-ahead diagnostic)."""
		if not self.priorDayData or d is None or part in self.sameDayParts: return d
		d = ToTimestamp(d)
		cal = self._diversifier_matrix()[2] if self.priceData else None
		prior = cal[cal < d] if cal is not None else []
		return prior[-1] if len(prior) else d - pd.offsets.BDay(1)

	def _place_cluster_excess(self, picks, names, lab, capped: set, excess: float, total: float) -> float:
		"""6.39 (TradeModelParams.clusterExcess): spreads the cluster cap's excess over the picks outside the capped groups in
		proportion to their weights ('others'), or over the diversifier sleeve's names first ('sleeve', when the sleeve is on;
		the rest as 'others'). A group that would pass the cap takes only up to it; the remainder goes round again. Changes picks
		in place; returns what is left for cash."""
		group = dict(zip(names, lab))
		def fill(recipients, excess):
			for _ in range(10):
				if excess <= 1e-12 or not recipients: break
				w = picks.loc[recipients, 'TargetHoldings'].astype(float)
				if w.sum() <= 0: break
				add = excess * w / w.sum(); placed = 0.0; full = set()
				for g in {group[n] for n in recipients}:
					mem = [n for n in recipients if group[n] == g]
					cur = float(picks.loc[[n for n in names if group[n] == g], 'TargetHoldings'].astype(float).sum())
					room = max(0.0, self.clusterCap * total - cur); want = float(add[mem].sum())
					take = min(room, want)
					if take > 0: picks.loc[mem, 'TargetHoldings'] = picks.loc[mem, 'TargetHoldings'].astype(float) + add[mem] * (take / want)
					placed += take
					if take < want - 1e-12: full.add(g)
				excess -= placed
				recipients = [n for n in recipients if group[n] not in full]
				if placed <= 1e-12: break
			return excess
		others = [n for n in names if group[n] not in capped and float(picks.loc[n, 'TargetHoldings']) > 0]
		if self.clusterExcess == 'sleeve':
			sl = [n for n in self._sleeve_names if n in group and group[n] not in capped]
			excess = fill(sl, excess)
		excess = fill(others, excess)
		return max(0.0, excess)

	def _apply_inv_vol(self, picks, currentDate):
		"""6.43 (TradeModelParams.invVolWeight, _IV<pct>): leader weights times (annualized volatility of daily returns over the
		last CLUSTER_LOOKBACK trading days to the data day)^-invVolWeight, rescaled to the same stock total; 1 = inverse
		volatility, 0.5 = its square root. Stocks without enough returns get the median volatility. The cash row is untouched.
		Before the weight cap, so the cap still holds. 0 = unchanged."""
		if self.invVolWeight <= 0 or picks is None or picks.empty or not self.priceData: return picks
		mask = (picks.index != CONSTANTS.CASH_TICKER) & (picks['TargetHoldings'].astype(float) > 0)
		names = list(picks.index[mask])
		if len(names) < 2: return picks
		close, _, cal = self._diversifier_matrix()
		days = cal[cal <= self._data_day(ToTimestamp(currentDate), 'V')][-(CLUSTER_LOOKBACK + 1):]
		c = close.reindex(index=days, columns=names)
		r = (c / c.shift(1) - 1).iloc[1:]
		vol = r.std().where(r.count() >= CLUSTER_LOOKBACK // 2)
		vol = vol.fillna(vol.median()).clip(lower=0.003)
		if vol.isna().all(): return picks
		w = picks.loc[names, 'TargetHoldings'].astype(float)
		nw = w * vol ** (-self.invVolWeight)
		picks = picks.copy()
		picks.loc[names, 'TargetHoldings'] = nw * (w.sum() / nw.sum())
		return picks

	def _apply_weight_cap(self, picks):
		"""6.20 (TradeModelParams.weightCap, _WC<x>): cap each stock at weightCap / number of stocks, the excess spread over
		the others by their votes (_cap_weights); weightCap <= 1 = equal weight. The cash row is untouched. 0 = unchanged."""
		if self.weightCap <= 0 or picks is None or picks.empty: return picks
		mask = picks.index != CONSTANTS.CASH_TICKER
		n = int(mask.sum())
		if n < 2: return picks
		if self.weightCap <= 1:
			picks = picks.copy()
			picks.loc[mask, "TargetHoldings"] = float(picks.loc[mask, "TargetHoldings"].astype(float).sum()) / n
			return picks
		return self._cap_weights(picks, self.weightCap / n)

	@staticmethod
	def _cap_weights(picks, max_w):
		"""Cap each TargetHoldings at max_w and spread the excess over uncapped names (cash row untouched).
		If there are too few names for the cap to sum to 1, falls back to equal weight."""
		if picks is None or picks.empty: return picks
		picks = picks.copy()
		mask = picks.index != CONSTANTS.CASH_TICKER
		w = picks.loc[mask, "TargetHoldings"].astype(float)
		total = w.sum()
		if len(w) == 0 or total <= 0: return picks
		cap = max(max_w, 1.0 / len(w)) * total
		for _ in range(20):
			over = w > cap + 1e-12
			if not over.any(): break
			excess = (w[over] - cap).sum()
			w[over] = cap
			under = ~over & (w < cap)
			if not under.any(): break
			w[under] += excess * w[under] / w[under].sum()
		picks.loc[mask, "TargetHoldings"] = w
		return picks

def Generate_Picks_For_SQL_DateRange(startYear:int=None, years: int=0, TopN=CONSTANTS.MARKET_STATE_TOPN_TICKER_COUNT, replaceExisting:bool=False, adaptiveModel:bool=False, verbose:bool=False):
	db = PTADatabase()
	if db.Open():
		today = ToTimestamp(GetLatestBDay())
		if startYear== None:
			startYear = today.year
			endDate = (today - pd.offsets.BDay(1)).date() 
		else:
			endDate = ToTimestamp('12/31/' + str(startYear+years))	
		startDate = ToTimestamp('1/1/' + str(startYear))		
		endDate = ToTimestamp(endDate)		
		if endDate > today: endDate = today
		if startDate > today: startDate = today
		current_date = startDate
		tickers = []
		tableName = 'PicksBlendedDaily'
		if adaptiveModel:
			tableName = 'PicksAdaptiveDaily'
		params = TradeModelParams()
		params.filterByFundamentals = True
		print(f" Generate_Picks_For_SQL_DateRange from {FormatDate(startDate)} to {FormatDate(endDate)}")				
		picker = StockPicker(startDate=startDate, endDate=endDate)
		picker.rebuildMarketStates = adaptiveModel and replaceExisting	# the one place MarketStates rows are regenerated (backtests only add missing dates)
		p = PricingData(CONSTANTS.CASH_TICKER)
		p.LoadHistory(requestedStartDate=startDate, requestedEndDate=endDate)
		full_price_index = p.historicalPrices.sort_index().index.unique()
		existing_dates = pd.to_datetime(db.ScalarListFromSQL(f"SELECT Date FROM {tableName} WHERE [Date]>=:startDate AND [Date]<=:endDate ORDER BY Date", {"startDate": startDate, "endDate": endDate}, column="Date"))
		missing_dates = full_price_index[~full_price_index.isin(existing_dates)]
		target_dates = full_price_index if replaceExisting else missing_dates
		monthly_starts = target_dates[target_dates.to_series().dt.month != target_dates.to_series().dt.month.shift()]
		for month_start in monthly_starts:
			month_end = month_start + pd.offsets.MonthEnd(0)
			if verbose: print(f" Generate_PicksBlended_DateRange: Getting tickers for month {FormatDate(month_start)}")				
			new_tickers = TickerLists.GetTickerListSQL(year=month_start.year, month=month_start.month, TopN=TopN, SP500Only=params.SP500Only, filterByFundamentals=params.filterByFundamentals, marketCapMin=params.marketCapMin, marketCapMax=params.marketCapMax) 
			if len(new_tickers) > 0:
				if verbose: print(f" Generate_Picks_For_SQL_DateRange: Re-query tickers found {len(new_tickers)} instead of previous {len(tickers)}")
				tickers = new_tickers
			picker.AlignToList(tickers)			
			TotalValidCandidates = len(picker._tickerList) 
			if verbose: print(f" Generate_Picks_For_SQL_DateRange: Running PicksBlended generation on {TotalValidCandidates} stocks {FormatDate(month_start)} to {FormatDate(month_end)}")		
			if TotalValidCandidates==0: assert(False)
			picker.GeneratePicksForSQL(startDate=month_start, endDate=month_end, replaceExisting=replaceExisting, adaptiveModel=adaptiveModel, verbose=verbose)
	db.Close()

#-------------------------------------------- 5.7: stored picks tables (PicksBlendedDaily, PicksAdaptiveDaily) -----------------------------------------------
#12/2/26: the 11/22/26 trade-flag columns (ChannelZ, Move5, Vol20, RiskOff, Signal, TrimBuyBackPct, PullSellPct) and
#BackfillSwingFlags were removed: the swing tests showed no edge. The columns are cleared (NULL) until they are dropped.
_STORED_TABLES = {'blended': 'PicksBlendedDaily', 'adaptive': 'PicksAdaptiveDaily'}

def StoredPicksPlan(models=('blended', 'adaptive'), startDate=None, endDate=None, redoDays: int = 3, regenerateStates: bool = False, dryRun: bool = False):
	"""What StockPicker.UpdateStoredPicks will write: {'starts': {model: first written day}, 'warmStart', 'endDate',
	'state_dates'}. Create the picker with startDate=plan['warmStart'] (its prices are trimmed to its own start).
	startDate None (refresh): per model, the first day of the month of its redoDays-th last stored day - a month's universe
	(TickerHistoricalQualityFactors) moves while the month is current, and late prices get picked up - and the adaptive
	4.7 states from there are deleted, to be rebuilt in order as the picks run. regenerateStates: delete them from
	startDate as well. A dry run deletes nothing and stops at the last stored state (it must not save new ones)."""
	cfg = TradeModelParams.Production('adaptive')	#PicksAdaptiveDaily settings
	db = PTADatabase()
	if not db.Open(): return None
	today = ToTimestamp(GetLatestBDay())
	endDate = min(ToTimestamp(endDate), today) if endDate is not None else today
	starts = {}
	for m in models:
		if startDate is not None:
			st = ToTimestamp(startDate)
		else:
			last = db.ScalarListFromSQL(f"SELECT TOP {max(int(redoDays), 1)} Date FROM {_STORED_TABLES[m]} GROUP BY Date ORDER BY Date DESC")
			if not last:
				print(f" UpdateStoredPicks: {_STORED_TABLES[m]} is empty; give a startDate (or queue the rebuild)")
				continue
			st = ToTimestamp(last[-1]).replace(day=1)
		if st > endDate:
			print(f" UpdateStoredPicks {_STORED_TABLES[m]}: nothing to do ({FormatDate(st)} > {FormatDate(endDate)})")
			continue
		starts[m] = st
	state_dates = None
	if 'adaptive' in starts:
		if (regenerateStates or startDate is None) and not dryRun:
			db.ExecSQL(f"DELETE FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE state_version = :v AND asOfDate >= :s", {"v": float(cfg.marketStateVersion), "s": starts['adaptive']})
			print(f" UpdateStoredPicks: market states {cfg.marketStateVersion} from {FormatDate(starts['adaptive'])} deleted; rebuilt in order as the picks run")
		state_dates = pd.to_datetime(db.ScalarListFromSQL(f"SELECT DISTINCT asOfDate FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE state_version = :v", {"v": float(cfg.marketStateVersion)}))
	db.Close()
	if not starts: return None
	if 'adaptive' in starts and dryRun and len(state_dates): endDate = min(endDate, state_dates.max())
	warmStart = min(starts.values())
	if 'adaptive' in starts:
		first_state = state_dates.min() if len(state_dates) else starts['adaptive']
		warmStart = min(warmStart, max(starts['adaptive'] - pd.Timedelta(days=STORED_PICKS_WARMUP_DAYS), first_state))
	return dict(starts=starts, warmStart=warmStart, endDate=endDate, state_dates=state_dates)

#-------------------------------------------- 5.6: two-phase MarketStates build (state version 4.7) -----------------------------------------------
_DERIVED_COLUMNS = ["stress_index", "disp_p40", "disp_p75", "expansion_velocity", "velocity_ewm", "geometry_state", "expansion_state", "leadership_state",
	"regime_tension_flag", "leadership_break_flag", "persistence_break_flag", "state_confidence", "disp_pct", "dvol_z", "blowoff_state",
	"disp_off_high", "days_since_mania", "convex_duration", "top25_resid_pct"]
_HIST_COLUMNS = ["dispersion", "momentum_autocorr", "downside_volatility", "stress_index", "disp_pct", "dvol_z", "expansion_velocity", "convex_duration", "top25_resid_corr", "mode_label"]

def DeriveStateFields(state: AdaptiveConvexMarketState, hist: pd.DataFrame):
	"""Fills a state's history-dependent fields from its raw measures and the PRIOR stored states (hist: rows before
	the state's date, oldest first, derived fields already filled; columns as AdaptiveConvexMarketState.ToDict, mode_label
	included). The one rule for 4.7 states: used by the phase 2 build and for a missing day during a 4.7 backtest.
	Same formulas as the 4.6 daily build (previous day = 5-day smoothed state), applied to every day (see the 5.6 note)."""
	h = hist.tail(STATE_HISTORY_ROWS) if hist is not None and len(hist) else None
	n = 0 if h is None else len(h)
	#5.7: stress_index reads the history too (z-scores vs prior states, 0 under 60 rows). Phase 1 had no history, so every
	#5.6-built 4.7 row stored 0; it feeds the conviction score (stock count) and state_confidence.
	state.stress_index = StockPicker.compute_stress_index(SimpleNamespace(_adaptive_history_df=h), state.dispersion, state.momentum_autocorr, state.downside_volatility) if n else 0.0
	if n < 50:
		state.disp_p75, state.disp_p40 = 0.25, 0.15	#same warmup defaults as _rolling_regime_percentiles
	else:
		disp = h["dispersion"].astype(float)
		state.disp_p75, state.disp_p40 = float(disp.quantile(0.75)), float(disp.quantile(0.40))
	state.expansion_state, state.expansion_velocity = "STABLE", 0.0
	prev = h.iloc[-1] if n else None
	if prev is not None:
		#Yesterday as the 4.6 daily build saw it: the 5-day smoothed state (mean of the 5 rows through yesterday)
		p5 = h.tail(5)
		d_autocorr = state.momentum_autocorr - float(p5["momentum_autocorr"].astype(float).mean())
		d_disp = state.dispersion - float(p5["dispersion"].astype(float).mean())
		d_disp_norm = d_disp / max(state.disp_p75 - state.disp_p40, 1e-6)
		state.expansion_velocity = max(-1.0, min(1.0, 0.6 * d_autocorr + 0.4 * d_disp_norm))
		if d_autocorr > 0 and d_disp > 0: state.expansion_state = "EXPANDING"
		elif d_autocorr < 0 and d_disp < 0: state.expansion_state = "CONTRACTING"
	if n < STATE_HISTORY_MIN_ROWS:
		state.disp_pct, state.dvol_z = 0.5, 0.0
	else:
		dv = h["downside_volatility"].astype(float)
		state.disp_pct = float((h["dispersion"].astype(float) < state.dispersion).mean())
		mu, sd = dv.mean(), dv.std()
		state.dvol_z = 0.0 if (sd is None or pd.isna(sd) or sd <= 0) else float((state.downside_volatility - mu) / sd)
	if n:
		recent = h["dispersion"].astype(float).tail(DISP_HIGH_LOOKBACK_ROWS - 1)
		peak = max(float(recent.max()), state.dispersion)
		state.disp_off_high = float(state.dispersion / peak) if peak > 0 else 1.0
		m = ((h["disp_pct"].astype(float) >= BLOWOFF_MANIA_PCT) & (h["dvol_z"].astype(float) >= BLOWOFF_MANIA_DVOL_Z)).to_numpy()
		idx = np.flatnonzero(m)
		state.days_since_mania = int(len(m) - 1 - idx[-1]) if len(idx) else NO_MANIA_DAYS
	else:
		state.disp_off_high, state.days_since_mania = 1.0, NO_MANIA_DAYS
	#state_confidence as 4.6 computes it: today's label at confidence 0 and convex_duration 0 (logging only)
	state.state_confidence, state.convex_duration = 0.0, 0
	if n:
		t = h.tail(4)
		modes = list(t["mode_label"]) + [state.GetModeLabel()]
		disp_std = np.std([float(x) for x in t["dispersion"]] + [state.dispersion])
		auto_std = np.std([float(x) for x in t["momentum_autocorr"]] + [state.momentum_autocorr])
		stress_std = np.std([float(x) for x in t["stress_index"]] + [state.stress_index])
		label_score = modes.count(modes[-1]) / len(modes)
		stability_score = 1.0 / (1.0 + 5.0 * (disp_std + auto_std + stress_std))
		state.state_confidence = float(np.clip(0.5 * label_score + 0.3 * stability_score, 0.0, 1.0))
	else:
		state.state_confidence = 0.5
	if state.geometry_state == "CONVEX":
		state.convex_duration = (int(prev["convex_duration"]) if prev is not None else 0) + 1
	vel = ([float(x) for x in h["expansion_velocity"].tail(4)] if n else []) + [state.expansion_velocity]
	state.velocity_ewm = float(pd.Series(vel).ewm(span=5, adjust=False).mean().iloc[-1])
	state.top25_resid_pct = None	#6.34: crowding percentile against the prior states (as MarketCrowding.top25_resid_pct)
	v = state.top25_resid_corr
	if v is not None and n and "top25_resid_corr" in h.columns:
		prior = pd.to_numeric(h["top25_resid_corr"], errors="coerce").dropna()
		if len(prior) >= CROWDING_PCT_MIN: state.top25_resid_pct = float((prior < v).mean())
	return state

def BuildMarketStatesRaw(startDate, endDate, stateVersion: float = MARKET_STATE_VERSION_2PHASE, verbose: bool = False):
	"""Phase 1: raw measures for every trading day in [startDate, endDate), canonical universe (top 250, filter by
	fundamentals, risk filter on; 6.1: point-in-time lists for 4.8+). Derived fields are placeholders until DeriveMarketStates
	runs. Chunks of dates are independent, so they can run on several workers at once (queue_backtest.py --states-raw)."""
	assert stateVersion >= MARKET_STATE_VERSION_2PHASE, "only two-phase state versions are built in pieces"
	startDate, endDate = ToTimestamp(startDate), ToTimestamp(endDate)
	today = ToTimestamp(GetLatestBDay())
	if endDate > today + pd.offsets.BDay(1): endDate = today + pd.offsets.BDay(1)
	db = PTADatabase()
	if not db.Open(): return 0
	db.ExecSQL(f"DELETE FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE state_version = :v AND asOfDate >= :s AND asOfDate < :e",
		{"v": float(stateVersion), "s": startDate, "e": endDate})
	db.Close()
	picker = StockPicker(startDate=startDate, endDate=endDate)
	picker.marketStateVersion = stateVersion
	cal = PricingData(CONSTANTS.CASH_TICKER)
	cal.LoadHistory(requestedStartDate=startDate, requestedEndDate=endDate)
	dates = cal.historicalPrices.sort_index().index.unique()
	dates = dates[(dates >= startDate) & (dates < endDate)]
	saved = skipped = 0
	print(f" BuildMarketStatesRaw {stateVersion}: {FormatDate(startDate)} to {FormatDate(endDate)} ({len(dates)} trading days)")
	for (y, mth), month_dates in dates.to_series().groupby([dates.year, dates.month]):
		tickers = TickerLists.GetTickerListSQL(year=int(y), month=int(mth), TopN=CONSTANTS.MARKET_STATE_TOPN_TICKER_COUNT, filterByFundamentals=True, pointInTime=stateVersion >= MARKET_STATE_VERSION_PIT)
		picker.AlignToList(tickers, currentDate=month_dates.iloc[0])
		for d in month_dates:
			st = picker._generate_market_state(d, 0)
			if st is None or st.universe_size < UNIVERSE_SIZE_MIN:
				print(f"  {pd.Timestamp(d).date()}: no state (universe {0 if st is None else st.universe_size}) - skipped")
				skipped += 1
				continue
			st.SaveToSQL()
			saved += 1
		print(f"  {int(y)}-{int(mth):02d}: {saved} saved, {skipped} skipped, {len(picker._tickerList)} tickers loaded")
	print(f" BuildMarketStatesRaw done: {saved} states saved, {skipped} skipped")
	return saved

def DeriveMarketStates(stateVersion: float = MARKET_STATE_VERSION_2PHASE, verbose: bool = True):
	"""Phase 2: one serial pass over every stored row of the version, oldest first, filling the derived fields with
	DeriveStateFields. No price loading. Run after every BuildMarketStatesRaw chunk has finished."""
	db = PTADatabase()
	if not db.Open(): return 0
	df = db.DataFrameFromSQL(f"SELECT * FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE state_version = :v ORDER BY asOfDate", {"v": float(stateVersion)})
	if df is None or df.empty:
		print(f" DeriveMarketStates: no rows for state version {stateVersion}")
		db.Close(); return 0
	df = df.sort_values(["asOfDate", "record_timestamp"]).drop_duplicates(subset="asOfDate", keep="last").reset_index(drop=True)
	gaps = pd.to_datetime(df["asOfDate"]).diff().dt.days
	big = df.loc[gaps > 7, "asOfDate"]
	if len(big): print(f" DeriveMarketStates: {len(big)} gaps over a week in the raw rows, first ones: {[str(x)[:10] for x in big.head(5)]}")
	hist = pd.DataFrame({c: pd.Series([np.nan] * len(df), dtype=float) for c in _HIST_COLUMNS})
	hist["mode_label"] = ""
	out = []
	for i, row in df.iterrows():
		st = StockPicker._state_from_row(row)
		DeriveStateFields(st, hist.iloc[max(0, i - STATE_HISTORY_ROWS):i])
		d = st.ToDict()
		for c in _HIST_COLUMNS: hist.at[i, c] = d[c]
		out.append({"asOfDate": row["asOfDate"], **{c: d[c] for c in _DERIVED_COLUMNS}})
		if verbose and i % 2000 == 0: print(f"  {str(row['asOfDate'])[:10]} {st.GetRegimeSummary()}")
	upd = pd.DataFrame(out)
	stage = "MarketStates_derive_stage"
	db.ExecSQL(f"IF OBJECT_ID('dbo.{stage}') IS NOT NULL DROP TABLE dbo.{stage}")
	db.DataFrameToSQL(upd, tableName=stage)
	set_clause = ", ".join(f"m.{c} = s.{c}" for c in _DERIVED_COLUMNS)
	db.ExecSQL(f"UPDATE m SET {set_clause} FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} m JOIN dbo.{stage} s ON m.asOfDate = s.asOfDate WHERE m.state_version = :v", {"v": float(stateVersion)})
	db.ExecSQL(f"DROP TABLE dbo.{stage}")
	db.Close()
	print(f" DeriveMarketStates {stateVersion}: {len(upd)} rows, {str(df['asOfDate'].iloc[0])[:10]} to {str(df['asOfDate'].iloc[-1])[:10]}")
	return len(upd)

#-------------------------------------------- 5.6: index 200-day risk-off switch -----------------------------------------------
class IndexRiskSwitch:
	"""Risk-off when the index closes more than band below its window-day average; back on when it closes more than band
	above. IsRiskOff(date) reads the PRIOR trading day's close, so the signal is known before the day's picks."""
	def __init__(self, startDate, endDate, ticker: str = '.INX', window: int = 200, band: float = 0.02):
		p = PricingData(ticker)
		p.LoadHistory(requestedStartDate=ToTimestamp(startDate) - pd.DateOffset(days=int(window * 1.6) + 30), requestedEndDate=ToTimestamp(endDate))
		close = p.historicalPrices['Close'].astype(float).sort_index()
		ma = close.rolling(window).mean()
		state, cur = [], False
		for c, m in zip(close.to_numpy(), ma.to_numpy()):
			if m == m:
				if not cur and c < m * (1 - band): cur = True
				elif cur and c > m * (1 + band): cur = False
			state.append(cur)
		self.state = pd.Series(state, index=close.index)
	def IsRiskOff(self, date) -> bool:
		prior = self.state[self.state.index < ToTimestamp(date)]
		return bool(prior.iloc[-1]) if len(prior) else False
	def SmoothedExposure(self, date, exposure: float, days: int) -> float:
		"""6.12 riskOffSmooth: share to keep invested = 1 - (1 - exposure) x the share of the last days trading days (before
		date) that were risk-off, rounded to RISK_OFF_SMOOTH_STEP. A one-day signal moves the picks by (1 - exposure) / days;
		a lasting one reaches exposure after days trading days, and leaves the same way."""
		prior = self.state[self.state.index < ToTimestamp(date)].iloc[-days:]
		if not len(prior): return 1.0
		e = 1.0 - (1.0 - exposure) * float(prior.mean())
		return float(min(1.0, round(e / RISK_OFF_SMOOTH_STEP) * RISK_OFF_SMOOTH_STEP))

class PostBearIndexWindow:
	"""6.21 (_IX<n>): the days .INX replaces the picks. A bear market = postBearMinRiskOff+ consecutive risk-off days of the
	.INX 200-day switch (IndexRiskSwitch, 2% band). 'reentry': active for postBearIndexDays trading days from the first risk-on
	day after it; 'bear': from the day the risk-off run reaches postBearMinRiskOff until then. Daniel and Moskowitz (2016): the
	first rally after a bear market belongs to beaten-down stocks a 12-month momentum list doesn't hold. Like IsRiskOff,
	IsActive(date) reads the prior trading day's state, so the switch is known before the day's picks."""
	def __init__(self, params):
		s = IndexRiskSwitch(ToTimestamp(params.startDate) - pd.DateOffset(years=3), params.endDate).state	#3 years: a bear's start before the run
		risk_off = s.to_numpy()
		active = np.zeros(len(risk_off), dtype=bool)
		run = 0
		for i, off in enumerate(risk_off):
			if off:
				run += 1
				if params.postBearIndexFrom == 'bear' and run >= params.postBearMinRiskOff: active[i] = True
			else:
				if run >= params.postBearMinRiskOff: active[i:i + params.postBearIndexDays] = True
				run = 0
		self.active = pd.Series(active, index=s.index)
		self._last = None
	def IsActive(self, date) -> bool:
		prior = self.active[self.active.index < ToTimestamp(date)]
		return bool(prior.iloc[-1]) if len(prior) else False
	def Changed(self, date) -> bool:
		"""True when IsActive differs from the last call's answer (the caller re-picks)."""
		a = self.IsActive(date)
		changed = self._last is not None and a != self._last
		self._last = a
		return changed
	@staticmethod
	def Picks():
		"""The index in place of the picks (same columns as CASH_RESULT)."""
		r = pd.DataFrame(columns=['TargetHoldings', 'Point_Value'])
		r.loc[POST_BEAR_INDEX_TICKER] = {'TargetHoldings': 1.0, 'Point_Value': 0}
		r.index.name = 'Ticker'
		return r

POST_BEAR_INDEX_TICKER = '.INX'	#6.21: S&P 500 price index (no SPY in PricesDaily; price only, as the models' S&P comparisons)
RISK_OFF_SMOOTH_STEP = 0.05	#6.12: smoothed exposure rounded to 5%, so the cash share changes in steps, not every day by 2.5%

#-------------------------------------------- 5.9: momentum-leader risk-off switch -----------------------------------------------
LEADER_INDEX_TABLE = "LeaderIndexDaily"
LEADER_COUNT = 25			#leaders per day (top PC_6Month of the month's canonical universe)
LEADER_LOOKBACK = 126		#trading days for PC_6Month
LEADER_SWITCH_WINDOW = 100	#moving average the leader index is compared with (leaders move ~2x the index: a shorter average than .INX's 200)
LEADER_RETURN_CLIP = (-0.5, 1.0)	#one day's return per stock, guards bad prices

def BuildLeaderIndex(startYear: int = 1980, endYear: int = None, verbose: bool = True) -> int:
	"""Fills LeaderIndexDaily (Date, LeaderReturn, LeaderCount) for .INX trading days not yet stored: each day the
	LEADER_COUNT stocks of that month's canonical universe (sp_GetTickerList top 250, FF + risk filter, 6.2: point-in-time) with the highest
	PC_6Month at the PRIOR day's close, equal-weighted, and their return from the prior close to today's. Computed once;
	existing dates are left alone. Returns the rows added."""
	endYear = endYear or ToTimestamp(GetLatestBDay()).year
	db = PTADatabase()
	if not db.Open(): return 0
	db.ExecSQL(f"IF OBJECT_ID('dbo.{LEADER_INDEX_TABLE}') IS NULL CREATE TABLE dbo.{LEADER_INDEX_TABLE} ([Date] date NOT NULL PRIMARY KEY, LeaderReturn float NOT NULL, LeaderCount int NOT NULL)")
	have = set(pd.to_datetime(db.ScalarListFromSQL(f"SELECT [Date] FROM dbo.{LEADER_INDEX_TABLE}", column="Date") or []))
	inx = db.DataFrameFromSQL("SELECT [Date] FROM PricesDaily WHERE Ticker IN ('.INX') ORDER BY [Date]")
	cal = pd.DatetimeIndex(pd.to_datetime(inx['Date'])).unique().sort_values()
	added = 0
	for y in range(startYear, endYear + 1):
		days = cal[(cal.year == y) & ~cal.isin(have)]
		if not len(days): continue
		universe = {}
		for m in sorted(set(days.month)):
			universe[m] = TickerLists.GetTickerListSQL(year=y, month=int(m), TopN=CONSTANTS.MARKET_STATE_TOPN_TICKER_COUNT, filterByFundamentals=True, pointInTime=True)	#6.2: point-in-time lists
		tickers = sorted({t for v in universe.values() for t in v})
		if not tickers: continue
		lo = days.min() - pd.Timedelta(days=int(LEADER_LOOKBACK * 1.6) + 20)
		frames = []
		for i in range(0, len(tickers), 300):	#literal IN lists (no ? parameters for Ticker on PricesDaily)
			lst = ",".join("'" + t.replace("'", "''") + "'" for t in tickers[i:i + 300])
			frames.append(db.DataFrameFromSQL(f"SELECT Ticker, [Date], [Close] FROM PricesDaily WHERE Ticker IN ({lst}) AND [Date] >= '{lo:%Y-%m-%d}' AND [Date] <= '{days.max():%Y-%m-%d}'"))
		px = pd.concat(frames)
		px['Date'] = pd.to_datetime(px['Date'])
		close = px.pivot_table(index='Date', columns='Ticker', values='Close', aggfunc='last').reindex(cal[(cal >= lo) & (cal <= days.max())]).ffill(limit=5)
		pc6 = close / close.shift(LEADER_LOOKBACK) - 1
		ret = (close / close.shift(1) - 1).clip(*LEADER_RETURN_CLIP)
		rows = []
		for d in days:
			pos = close.index.get_loc(d)
			if pos == 0: continue
			prev = close.index[pos - 1]
			cand = [t for t in universe.get(d.month, []) if t in pc6.columns]
			r = pc6.loc[prev, cand].dropna().nlargest(LEADER_COUNT)
			r_today = ret.loc[d, r.index].dropna()
			if len(r_today) < LEADER_COUNT // 2: continue
			rows.append({'Date': d, 'LeaderReturn': float(r_today.mean()), 'LeaderCount': int(len(r_today))})
		if rows:
			db.DataFrameToSQL(pd.DataFrame(rows), tableName=LEADER_INDEX_TABLE, clearExistingData=False)
			added += len(rows)
		if verbose: print(f"  BuildLeaderIndex {y}: {len(rows)} days, {len(tickers)} tickers")
	db.Close()
	if verbose: print(f" BuildLeaderIndex: {added} rows added")
	return added

class LeaderRiskSwitch(IndexRiskSwitch):
	"""IndexRiskSwitch on the momentum-leader index (LeaderIndexDaily, compounded) with a LEADER_SWITCH_WINDOW-day average.
	Same rule: off below (1 - band) x average, back on above (1 + band) x, read from the prior trading day."""
	def __init__(self, startDate, endDate, window: int = LEADER_SWITCH_WINDOW, band: float = 0.02):
		db = PTADatabase()
		df = None
		if db.Open():
			df = db.DataFrameFromSQL(f"SELECT [Date], LeaderReturn FROM dbo.{LEADER_INDEX_TABLE} WHERE [Date] <= :e ORDER BY [Date]", {"e": ToTimestamp(endDate)})
			db.Close()
		if df is None or df.empty: raise RuntimeError(f"LeaderRiskSwitch: {LEADER_INDEX_TABLE} is empty (run Selection.BuildLeaderIndex)")
		r = df.set_index(pd.to_datetime(df['Date']))['LeaderReturn'].astype(float)
		if r.index.min() > ToTimestamp(startDate) - pd.DateOffset(days=int(window * 1.6)):
			print(f" LeaderRiskSwitch: WARNING {LEADER_INDEX_TABLE} starts {FormatDate(r.index.min())}, too late for a {window}-day average at {FormatDate(startDate)}")
		level = (1 + r).cumprod()
		ma = level.rolling(window).mean()
		state, cur = [], False
		for c, m in zip(level.to_numpy(), ma.to_numpy()):
			if m == m:
				if not cur and c < m * (1 - band): cur = True
				elif cur and c > m * (1 + band): cur = False
			state.append(cur)
		self.state = pd.Series(state, index=level.index)

RISK_OFF_BOND_TICKER = '.UST7TR'	#6.36: synthetic 7-year Treasury total-return index (experiments/riskoff_bonds/build_bond_series.py, FRED DGS7)
RISK_OFF_TBILL_TICKER = '.TBILLTR'	#6.36: synthetic 3-month T-bill total-return index (same script, FRED DTB3)
RISK_OFF_CASH_ASSETS = ('tbill', 'bond7')

class RiskOffCashAsset:
	"""6.36 (_CA<TB|B7>): what the risk-off money holds. At each re-pick while the risk switch has the picks partly or fully out
	(risk_state), the whole cash row moves into 'tbill' = .TBILLTR, or 'bond7' = .UST7TR while its close is above its
	riskOffBondTrend-day average on the prior trading day (0 = always), .TBILLTR otherwise. Both are synthetic total-return series in
	PricesDaily, traded like any ticker. Overlay test 12/8/26 (experiments/riskoff_bonds/bond_test.py): 1980-2024 Adaptive 25.0 at 0%
	cash, 26.2 with T-bills, 27.7 with 7-year bonds and the 200-day check; both halves, both models.
	6.48 (_IC<TB|B7>, idleCashAsset): outside risk-off the cash row (cluster-cap excess, volatility-target cut) moves to its own
	asset by the same rules; '' leaves it as cash at 0%."""
	def __init__(self, params):
		self.asset, self.trend, self.verbose = params.riskOffCashAsset, params.riskOffBondTrend, params.verbose
		self.idle = getattr(params, 'idleCashAsset', '')
		self.ok, self._last = None, None
		for a, nm in ((self.asset, 'riskOffCashAsset'), (self.idle, 'idleCashAsset')):
			if a and a not in RISK_OFF_CASH_ASSETS: raise ValueError(f"{nm} '{a}' is not one of {RISK_OFF_CASH_ASSETS}")
		if self.asset or self.idle:
			for tk in (RISK_OFF_TBILL_TICKER, RISK_OFF_BOND_TICKER) if 'bond7' in (self.asset, self.idle) else (RISK_OFF_TBILL_TICKER,):
				n = PTADatabase().DataFrameFromSQL("SELECT COUNT(*) n, MAX([Date]) z FROM PricesDaily WHERE Ticker = :t", params={'t': tk})
				if n is None or int(n.n.iloc[0]) < 250: raise ValueError(f"riskOffCashAsset needs {tk} in PricesDaily: run the daily refresh (PriceDatabaseUpdate.py) or experiments/riskoff_bonds/build_bond_series.py")
		if 'bond7' in (self.asset, self.idle) and self.trend > 0:
			df = PTADatabase().DataFrameFromSQL("SELECT [Date], [Close] FROM PricesDaily WHERE Ticker = :t ORDER BY [Date]", params={'t': RISK_OFF_BOND_TICKER})
			c = pd.Series(df['Close'].astype(float).values, index=pd.to_datetime(df['Date']))
			self.ok = c > c.rolling(self.trend, min_periods=self.trend).mean()
	def Ticker(self, currentDate, asset=None) -> str:
		if (self.asset if asset is None else asset) != 'bond7': return RISK_OFF_TBILL_TICKER
		if self.trend <= 0: return RISK_OFF_BOND_TICKER
		prior = self.ok[self.ok.index < ToTimestamp(currentDate)]
		return RISK_OFF_BOND_TICKER if len(prior) and bool(prior.iloc[-1]) else RISK_OFF_TBILL_TICKER
	def Apply(self, candidates: pd.DataFrame, currentDate, riskOff: bool) -> pd.DataFrame:
		cash = CONSTANTS.CASH_TICKER
		asset = self.asset if riskOff else self.idle	#6.48: outside risk-off, the idle-cash asset
		if not asset or candidates is None or candidates.empty or cash not in candidates.index: return candidates
		w = float(candidates.loc[cash, 'TargetHoldings'])
		if w <= 0: return candidates
		tk = self.Ticker(currentDate, asset)
		candidates = candidates.copy()
		candidates.loc[cash, 'TargetHoldings'] = 0.0
		if tk in candidates.index: candidates.loc[tk, 'TargetHoldings'] = float(candidates.loc[tk, 'TargetHoldings']) + w
		else:
			row = {c: 0.0 for c in candidates.columns}; row['TargetHoldings'] = w; candidates.loc[tk] = row
		if self.verbose and tk != self._last: print(f" {'Risk-off' if riskOff else 'Idle'} cash {FormatDate(currentDate)}: {tk} ({w / float(candidates['TargetHoldings'].sum()):.0%})")
		self._last = tk
		return candidates

def ApplyRiskOffExposure(picks: pd.DataFrame, exposure: float) -> pd.DataFrame:
	"""Scales the non-cash TargetHoldings to exposure of the total and puts the rest in the cash row."""
	if picks is None or picks.empty: return picks
	picks = picks.copy()
	total = float(picks["TargetHoldings"].sum())
	if total <= 0: return picks
	cash = CONSTANTS.CASH_TICKER
	stock_mask = picks.index != cash
	cash_now = float(picks.loc[cash, "TargetHoldings"]) if cash in picks.index else 0.0
	picks.loc[stock_mask, "TargetHoldings"] = picks.loc[stock_mask, "TargetHoldings"] * exposure
	new_cash = cash_now + (total - cash_now) * (1 - exposure)
	if cash in picks.index:
		picks.loc[cash, "TargetHoldings"] = new_cash
	else:
		row = pd.DataFrame({c: [0.0] for c in picks.columns}, index=[cash])
		row["TargetHoldings"] = new_cash
		picks = pd.concat([picks, row])
		picks.index.name = 'Ticker'
	return picks

def UpdateLivePicks(db) -> float:
	"""The live PicksBlended / PicksAdaptive: _update_live_blended (the stored picks, then blended's sleeve, cluster cap and risk-off
	cash), then each model's risk-off cash into the ETF its Production() riskOffCashAsset names (_live_cash_asset). db must be open.
	Returns the blended invested share."""
	e = _update_live_blended(db)
	for model, table in (('adaptive', 'PicksAdaptive'), ('blended', 'PicksBlended')):
		try: _live_vol_target(db, model, table)
		except Exception as ex: print(f" UpdateLivePicks: {model} volatility target not applied: {type(ex).__name__}: {ex}")
		try: _live_cash_asset(db, model, table)
		except Exception as ex: print(f" UpdateLivePicks: {model} risk-off cash left as {CONSTANTS.CASH_TICKER}: {type(ex).__name__}: {ex}")	#e.g. no .UST7TR yet (RiskOffAssets failed)
	try: _live_trade_flags(db, 'blended', 'PicksBlended', e)
	except Exception as ex: print(f" UpdateLivePicks: blended trade flags not written: {type(ex).__name__}: {ex}")
	try:	#12/20/26: append-only record of what the live picks said (LiveTracker: LiveSnapshots / LiveFlagHistory)
		from _classes.LiveTracker import SnapshotLive
		SnapshotLive(db)
	except Exception as ex: print(f" UpdateLivePicks: live snapshot not written: {type(ex).__name__}: {ex}")
	return e

LIVE_FLAGS_TABLE = 'LiveTradeFlags'	#6.64: the trade actions beyond the picks that apply to each live pick today
_LIVE_OVERLAY_ROWS = []	#6.64: sleeve / cluster-cap flag rows from the last _live_blended_overlays (blended)
def _live_trade_flags(db, model: str, table: str, exposure: float, tickers: list = None):
	"""6.64: the production pullback trades (TradeModelParams.Production pullFraction > 0; TradingModel.SwingTrade / _place_pull) for the
	live picks, as of the stored picks' last close d, assuming each flagged buy was made. For every pick the last 30 trading days are replayed
	as the backtest does: a close whose 5-day fall is beyond pullTriggerDrop sigma (Params.SwingFeatures on the closes through it; the channel
	trigger pullTriggerZ too) starts a lot bought at the next open, with a limit sell at fill x (1 + pullSigma x vol x sqrt pullDays) that
	turns into a market sale after pullDays trading days; no new lot while one is open or while the risk switch has the picks partly out
	(pullSkipRiskOff). Rows written to LiveTradeFlags (rewritten for the model each refresh):
	  'Pullback buy'  - triggered at d's close: buy pullFraction more of the position at the next open (LimitPrice = the sell factor)
	  'Pullback lot'  - an open lot: LimitPrice = its limit sell, ActBy = the day it sells at market if the limit hasn't filled
	The backtests' 15%-of-portfolio cap on open lots is left to the trader."""
	cfg = TradeModelParams.Production(model)
	db.ExecSQL(f"""IF OBJECT_ID('dbo.{LIVE_FLAGS_TABLE}', 'U') IS NULL CREATE TABLE dbo.{LIVE_FLAGS_TABLE} (
		AsOf DATE NOT NULL, Model VARCHAR(20) NOT NULL, Ticker VARCHAR(20) NOT NULL, Action VARCHAR(30) NOT NULL, Detail VARCHAR(400) NULL,
		LimitPrice FLOAT NULL, ActBy DATE NULL, TimeStamp DATETIME NOT NULL DEFAULT GETDATE())""")
	db.ExecSQL(f"DELETE FROM dbo.{LIVE_FLAGS_TABLE} WHERE Model = :m", {'m': model})
	rows = list(_LIVE_OVERLAY_ROWS) if model == 'blended' else []	#sleeve / cluster cap
	if cfg.pullFraction <= 0: tickers = []
	from _classes.Params import SwingFeatures
	from _classes.RiskOffAssets import LIVE_CASH_ETFS
	d = db.ScalarListFromSQL(f"SELECT MAX([Date]) FROM {'PicksAdaptiveDaily' if model == 'adaptive' else 'PicksBlendedDaily'}")
	if not d or d[0] is None: return
	d = ToTimestamp(d[0])
	live = db.DataFrameFromSQL(f"SELECT Ticker FROM {table} WHERE Allocation > 0")
	skip = {CONSTANTS.CASH_TICKER} | set(LIVE_CASH_ETFS.values())
	if tickers is None: tickers = [t for t in (live.Ticker if live is not None else []) if t not in skip and not t.startswith('.')]	#tickers: a test list
	risk_off = exposure < 1.0 and cfg.pullSkipRiskOff
	for t in tickers:
		ph = PricingData(t)
		if not ph.LoadHistory(requestedStartDate=d - pd.Timedelta(days=140), requestedEndDate=d): continue
		hp = ph.historicalPrices.sort_index(); hp = hp[~hp.index.duplicated(keep='last')].loc[:d]
		c, o, h = (hp[x].astype(float).to_numpy() for x in ('Close', 'Open', 'High'))
		dates = hp.index; n = len(c); lot = None
		for i in range(max(41, n - 30), n):
			if lot is not None:	#an open lot: bought at the open of day lot['b']
				if i > lot['b'] and h[i] >= lot['limit']: lot = None; continue	#limit filled
				if i - lot['b'] >= cfg.pullDays: lot = None; continue	#sold at market
				if i == lot['b'] and h[i] >= lot['limit']: lot = None; continue
			if lot is None:
				sig = SwingFeatures(c[:i + 1])
				if sig is None: continue
				vol, z, move5 = sig
				if not (z < -cfg.pullTriggerZ or move5 < -cfg.pullTriggerDrop): continue
				factor = 1 + cfg.pullSigma * vol * np.sqrt(cfg.pullDays)
				if i == n - 1:	#triggered at today's close
					if not risk_off: rows.append({'Ticker': t, 'Action': 'Pullback buy', 'LimitPrice': round(factor, 4), 'ActBy': None,
						'Detail': f"5-day move {move5:.1f} sigma: buy {cfg.pullFraction:.0%} more at the next open; limit sell that lot at the fill x {factor:.3f} (+{factor - 1:.1%}); market sale after {cfg.pullDays} trading days if unfilled"})
				else:	#an earlier trigger: assume the lot was bought (risk state then not replayed)
					lot = {'b': i + 1, 'limit': o[i + 1] * factor, 'factor': factor}
		if lot is not None:
			act_by = pd.bdate_range(dates[lot['b']], periods=cfg.pullDays + 1)[-1]
			rows.append({'Ticker': t, 'Action': 'Pullback lot', 'LimitPrice': round(float(lot['limit']), 4), 'ActBy': act_by,
				'Detail': f"bought {FormatDate(dates[lot['b']])} at the open ({o[lot['b']]:.2f}); limit sell {lot['limit']:.2f} (x {lot['factor']:.3f}); sell at market on {FormatDate(act_by)} if unfilled"})
	if not rows:
		print(f" UpdateLivePicks: {model} trade flags: none as of {FormatDate(d)}" + (" (risk-off: no new pullback buys)" if risk_off else ""))
		return
	out = pd.DataFrame(rows); out.insert(0, 'Model', model); out.insert(0, 'AsOf', d)
	db.DataFrameToSQL(out[['AsOf', 'Model', 'Ticker', 'Action', 'Detail', 'LimitPrice', 'ActBy']].replace({np.nan: None}), tableName=LIVE_FLAGS_TABLE)
	print(f" UpdateLivePicks: {model} trade flags as of {FormatDate(d)}: " + ", ".join(f"{r['Ticker']} {r['Action']}" for r in rows))

def _live_vol_target(db, model: str, table: str):
	"""6.46: the production volatility target (TradeModelParams.Production volTarget, _VT40) on the live picks, after the risk
	switch's cash and before that cash becomes IEF / BIL, in the backtests' order (risk switch, _vol_target, RiskOffCashAsset).
	The backtests measure the realized volatility of the model's own fully invested portfolio; the live picks have no portfolio
	history, so it is the volatility of the current stock picks, held at their live weights, over the last volLookback trading
	days through the stored picks' last close (VolTargetExposure: same rounding, same minimum days). The stock weights are scaled
	to that exposure and the rest added to the cash row."""
	cfg = TradeModelParams.Production(model)
	if cfg.volTarget <= 0: return
	cash = CONSTANTS.CASH_TICKER
	d = db.ScalarListFromSQL(f"SELECT MAX([Date]) FROM {'PicksAdaptiveDaily' if model == 'adaptive' else 'PicksBlendedDaily'}")
	if not d or d[0] is None: return
	d = ToTimestamp(d[0])
	live = db.DataFrameFromSQL(f"SELECT Ticker, Allocation FROM {table}")
	if live is None or live.empty: return
	live['Allocation'] = live.Allocation.astype(float).fillna(0.0)
	w = live[(live.Ticker != cash) & (live.Allocation > 0)].set_index('Ticker').Allocation
	if w.empty: return
	closes = {}
	for t in w.index:
		p = PricingData(t)
		if p.LoadHistory(requestedStartDate=d - pd.Timedelta(days=int(cfg.volLookback * 3) + 20), requestedEndDate=d):
			c = p.historicalPrices['Close'].astype(float)
			closes[t] = c[~c.index.duplicated(keep='last')]
	if not closes: return
	r = pd.concat(closes, axis=1).sort_index().loc[:d].pct_change(fill_method=None).iloc[1:]
	ww = r.notna().mul(w.reindex(r.columns), axis=1)
	basket = (r.fillna(0.0) * ww).sum(axis=1) / ww.sum(axis=1).replace(0, np.nan)	#each day's names with a price, at their weights
	value = (1 + basket.dropna()).cumprod()
	e = VolTargetExposure(pd.DataFrame({'AssetValue': value, 'TotalValue': value}), cfg.volTarget, cfg.volLookback)
	if e >= 1.0: return
	stock_total = float(w.sum())
	for t, a in w.items(): db.ExecSQL(f"UPDATE {table} SET Allocation = :a, TargetHoldings = :h WHERE Ticker = :t", {'a': float(a) * e, 'h': float(a) * e * 20, 't': t})
	add = stock_total * (1 - e)
	if cash in set(live.Ticker): db.ExecSQL(f"UPDATE {table} SET Allocation = Allocation + :a, TargetHoldings = TargetHoldings + :h WHERE Ticker = :c", {'a': add, 'h': add * 20, 'c': cash})
	else: db.ExecSQL(f"INSERT INTO {table} (Ticker, TargetHoldings, Allocation, LastDate) VALUES (:c, :h, :a, :d)", {'c': cash, 'h': add * 20, 'a': add, 'd': d})
	print(f" UpdateLivePicks: {model} volatility target {cfg.volTarget:.0%}: stocks scaled to {e:.0%} as of {FormatDate(d)}")

def _live_cash_asset(db, model: str, table: str):
	"""6.37: as the backtests' RiskOffCashAsset.Apply (6.36 _CA): while the production risk switch has the picks partly or fully out
	(smoothed exposure below 1 on the stored picks' last day), the live cash row becomes the ETF that tracks the series the backtest
	holds - IEF for .UST7TR (7-year Treasury above its 200-day average on that day), BIL for .TBILLTR (RiskOffAssets.LIVE_CASH_ETFS).
	The picks are traded the next day, so the bond check uses the last day's close, as the backtest's prior-day check."""
	from _classes.RiskOffAssets import LIVE_CASH_ETFS
	cfg = TradeModelParams.Production(model)
	if not cfg.riskOffCashAsset or cfg.riskOffExposure >= 1.0: return
	cash = CONSTANTS.CASH_TICKER
	d = db.ScalarListFromSQL(f"SELECT MAX([Date]) FROM {'PicksAdaptiveDaily' if model == 'adaptive' else 'PicksBlendedDaily'}")
	if not d or d[0] is None: return
	d = ToTimestamp(d[0])
	risk = IndexRiskSwitch(d - pd.Timedelta(days=400), d)
	e = risk.SmoothedExposure(d, cfg.riskOffExposure, cfg.riskOffSmooth) if cfg.riskOffSmooth > 0 else (cfg.riskOffExposure if risk.IsRiskOff(d) else 1.0)
	if e >= 1.0: return
	live = db.DataFrameFromSQL(f"SELECT Ticker, TargetHoldings, Allocation FROM {table}")
	if live is None or live.empty or cash not in set(live.Ticker): return
	row = live[live.Ticker == cash].iloc[0]
	if float(row.Allocation or 0) <= 0: return
	etf = LIVE_CASH_ETFS[RiskOffCashAsset(cfg).Ticker(d + pd.Timedelta(days=1))]
	if etf in set(live.Ticker):	#already a pick (not expected): add the cash to it
		db.ExecSQL(f"UPDATE {table} SET TargetHoldings = TargetHoldings + :h, Allocation = Allocation + :a WHERE Ticker = :t", {'h': float(row.TargetHoldings), 'a': float(row.Allocation), 't': etf})
		db.ExecSQL(f"DELETE FROM {table} WHERE Ticker = :c", {'c': cash})
	else:
		db.ExecSQL(f"UPDATE {table} SET Ticker = :t WHERE Ticker = :c", {'t': etf, 'c': cash})
	print(f" UpdateLivePicks: {model} risk-off cash ({float(row.Allocation):.0%}) held as {etf} as of {FormatDate(d)}")

def _update_live_blended(db) -> float:
	"""12/2/26: the live PicksBlended / PicksAdaptive (rpt_TickersWorkingSet). sp_UpdateBlendedPicks builds them from the stored
	picks: blended = 28-day sum of PicksBlendedDaily, top 15; adaptive = the latest PicksAdaptiveDaily day, which already holds
	its risk-off cash row. Then blended's risk-off cash (TradeModelParams.Production('blended')) is applied here, after the
	window and top 15, as the blended backtests apply it; PicksBlendedDaily stays un-windowed and cash-free (--db runs read it).
	db must be open. Returns the blended invested share."""
	db.ExecSQL("sp_UpdateBlendedPicks")
	_LIVE_OVERLAY_ROWS.clear()	#6.64: refilled by _live_blended_overlays
	cfg = TradeModelParams.Production('blended')
	d = db.ScalarListFromSQL("SELECT MAX([Date]) FROM PicksBlendedDaily")
	if not d or d[0] is None: return 1.0
	d = ToTimestamp(d[0])
	cash = CONSTANTS.CASH_TICKER
	live = db.DataFrameFromSQL("SELECT Ticker, TargetHoldings, DateCount, FirstDate, LastDate FROM PicksBlended")
	if live is None or live.empty: return 1.0
	live = live.set_index('Ticker')
	picks = live[['TargetHoldings']].astype(float).assign(Point_Value=0.0)
	changed = False
	if cfg.diversifierShare > 0 or cfg.clusterCap > 0:	#6.33: sleeve + cluster cap after the window and top 15, as the blended backtests apply them
		picks, changed = _live_blended_overlays(db, picks, d, cfg), True
	risk = IndexRiskSwitch(d - pd.Timedelta(days=400), d)
	e = 1.0
	if cfg.riskOffExposure < 1.0: e = risk.SmoothedExposure(d, cfg.riskOffExposure, cfg.riskOffSmooth) if cfg.riskOffSmooth > 0 else (cfg.riskOffExposure if risk.IsRiskOff(d) else 1.0)
	if e < 1.0: picks, changed = ApplyRiskOffExposure(picks, e), True	#keeps the cluster cap's cash
	if not changed: return e
	total = float(picks['TargetHoldings'].sum())
	if total <= 0: return e
	out = pd.DataFrame({'Ticker': picks.index, 'Allocation': picks['TargetHoldings'].values / total})
	out['TargetHoldings'] = out['Allocation'] * 20	#as sp_UpdateBlendedPicks: TargetHoldings sum to 20
	for c in ('DateCount', 'FirstDate', 'LastDate'): out[c] = [live[c].get(t) if t in live.index else None for t in out.Ticker]
	out.loc[out.Ticker == cash, 'LastDate'] = d
	db.ExecSQL("DELETE FROM PicksBlended")
	db.DataFrameToSQL(out[['Ticker', 'TargetHoldings', 'Allocation', 'DateCount', 'FirstDate', 'LastDate']].replace({np.nan: None}), tableName='PicksBlended')
	cash_share = float(out.loc[out.Ticker == cash, 'Allocation'].sum())
	print(f" UpdateLivePicks: blended {1 - cash_share:.0%} invested ({cash_share:.0%} {cash}), risk-off {'on' if risk.IsRiskOff(d) else 'off'} ({e:.0%}) as of {FormatDate(d)}")
	return e

ALT_PICKS_TABLE = 'PicksAlternativeDaily'	#6.33: blended's daily sleeve candidates (one vote each), so each day is scored against that day's leaders
def _live_blended_overlays(db, picks: pd.DataFrame, d: pd.Timestamp, cfg) -> pd.DataFrame:
	"""6.33: the production sleeve and cluster cap on the live blended picks (28-day window, top 15). A picker on d's month universe
	(the stored picks' universe) supplies the prices; the sleeve's vote window comes from PicksAlternativeDaily and the new days
	are added to it."""
	db.ExecSQL(f"""IF OBJECT_ID('dbo.{ALT_PICKS_TABLE}', 'U') IS NULL CREATE TABLE dbo.{ALT_PICKS_TABLE} (
		[Date] DATE NOT NULL, Ticker VARCHAR(20) NOT NULL, TargetHoldings FLOAT NOT NULL, PRIMARY KEY ([Date], Ticker))""")
	tickers = TickerLists.GetTickerListSQL(year=d.year, month=d.month, TopN=CONSTANTS.MARKET_STATE_TOPN_TICKER_COUNT, filterByFundamentals=True, pointInTime=cfg.pointInTimeUniverse)
	if not tickers:
		print(f" UpdateLivePicks: no universe for {d.year}-{d.month:02d}; blended sleeve/cluster cap skipped")
		return picks
	pk = StockPicker(startDate=d - pd.Timedelta(days=90), endDate=d)
	pk.AlignToList(tickers, currentDate=d)
	pk.SetDiversifier(cfg)
	h = db.DataFrameFromSQL(f"SELECT [Date], Ticker, TargetHoldings FROM dbo.{ALT_PICKS_TABLE} WHERE [Date] >= :s AND [Date] <= :d", params={"s": d - pd.Timedelta(days=int(cfg.diversifierWindow * 1.6) + 10), "d": d})
	last = None
	if h is not None and len(h):
		h['as_of_date'] = pd.to_datetime(h['Date']); last = h['as_of_date'].max()
		pk._alt_history = h.set_index('Ticker')[['TargetHoldings', 'as_of_date']].assign(Point_Value=0.0)
	sl_out = pk._apply_diversifier(picks, d)
	out = pk._apply_cluster_cap(sl_out, d)
	try:	#6.64: LiveTradeFlags rows for the sleeve and the cluster cap (written by _live_trade_flags)
		w0 = sl_out['TargetHoldings'].astype(float) / float(sl_out['TargetHoldings'].sum()); w1 = out['TargetHoldings'].astype(float) / float(out['TargetHoldings'].sum())
		for t in [t for t in out.index if t not in picks.index and t != CONSTANTS.CASH_TICKER]:
			_LIVE_OVERLAY_ROWS.append({'Ticker': t, 'Action': 'Sleeve', 'LimitPrice': None, 'ActBy': None, 'Detail': f"diversifier sleeve name (dispersion gate on): {float(w1.get(t, 0)):.1%} of the stock picks"})
		for t in w0.index:
			if t == CONSTANTS.CASH_TICKER: continue
			cut = float(w0.get(t, 0)) - float(w1.get(t, 0))
			if cut > 0.005: _LIVE_OVERLAY_ROWS.append({'Ticker': t, 'Action': 'Cluster cap', 'LimitPrice': None, 'ActBy': None, 'Detail': f"in a correlated group over {cfg.clusterCap:.0%}: weight cut from {float(w0[t]):.1%} to {float(w1.get(t, 0)):.1%}"})
	except Exception as ex: print(f" UpdateLivePicks: sleeve/cluster-cap flags skipped: {type(ex).__name__}: {ex}")
	nh = pk._alt_history
	if nh is not None and len(nh):
		nh = nh[nh['as_of_date'] > last] if last is not None else nh
		if len(nh):
			rows = pd.DataFrame({'Date': nh['as_of_date'].dt.date.values, 'Ticker': nh.index.values, 'TargetHoldings': nh['TargetHoldings'].astype(float).values})
			for t in rows['Date'].unique(): db.ExecSQL(f"DELETE FROM dbo.{ALT_PICKS_TABLE} WHERE [Date] = :t", {"t": t})
			db.DataFrameToSQL(rows, ALT_PICKS_TABLE)
	sleeve = [t for t in out.index if t not in picks.index and t != CONSTANTS.CASH_TICKER]
	cap_cash = float(out.loc[CONSTANTS.CASH_TICKER, 'TargetHoldings']) / float(out['TargetHoldings'].sum()) if CONSTANTS.CASH_TICKER in out.index else 0.0
	print(f" UpdateLivePicks: blended sleeve {', '.join(sleeve) if sleeve else 'off (dispersion gate)'}; cluster cap {cap_cash:.0%} to cash")
	return out

STRICT_DATA_CODES = {	#6.10 TradeModelParams.strictData codes: the data a strict test requires of every stock in the universe
	'gp': 'non-financial with GrossProfitToAssets in EdgarFundamentalsMonthly (filed before the month; ProfitabilityScreen)',
}
def StrictDataCodes(strictData: str) -> set:
	"""6.10: the codes in TradeModelParams.strictData. An unknown code raises, so a worker on code that can't apply it
	stops instead of running a non-strict test under a strict name."""
	codes = {c.strip().lower() for c in (strictData or '').split(',') if c.strip()}
	unknown = codes - set(STRICT_DATA_CODES)
	if unknown: raise ValueError(f"strictData: unknown code(s) {sorted(unknown)}; known: {sorted(STRICT_DATA_CODES)}")
	return codes

_profit_cache = {}
def ProfitabilityScreen(tickers: list, year: int, month: int, fraction: float, dataOnly: bool = False) -> list:
	"""6.9: tickers minus the fraction of the screened ones (non-financials with GrossProfitToAssets in EdgarFundamentalsMonthly
	for year/month: figures filed before the 1st) with the lowest gross profit / assets. Financials and tickers without
	figures are kept, unless dataOnly (6.10): then only the screened ones are kept, so a dataOnly run with fraction 0 is the
	baseline for a dataOnly run with the screen. Order of tickers is kept."""
	if (fraction <= 0 and not dataOnly) or not tickers: return tickers
	key = (year, month)
	if key not in _profit_cache:
		db = PTADatabase()
		gp = {}
		if db.Open():
			df = db.DataFrameFromSQL(f"SELECT Ticker, GrossProfitToAssets FROM EdgarFundamentalsMonthly WHERE [Year] = {int(year)} AND [Month] = {int(month)} AND IsFinancial = 0 AND GrossProfitToAssets IS NOT NULL")
			db.Close()
			gp = dict(zip(df.Ticker, df.GrossProfitToAssets))
		_profit_cache[key] = gp
	gp = _profit_cache[key]
	scored = sorted((gp[t], t) for t in tickers if t in gp)
	drop = {t for _, t in scored[:int(round(len(scored) * max(fraction, 0)))]}
	return [t for t in tickers if t not in drop and (t in gp or not dataOnly)]

VOL_TARGET_STEP = 0.1		#6.8: exposure rounded to this step, so small volatility changes don't trade
VOL_TARGET_MIN_INVESTED = 0.2	#days invested less than this are skipped (their return says little about the stocks' volatility)

def VolTargetExposure(dailyValue: pd.DataFrame, target: float, lookback: int = 21) -> float:
	"""6.8: share of the picks to hold so the portfolio's realized volatility matches target (annualized).
	The volatility is that of the fully invested portfolio: each day's TotalValue return divided by the prior day's invested
	share (AssetValue / TotalValue), over the last lookback days at least VOL_TARGET_MIN_INVESTED invested, through the last
	stored close. Returns min(1, target / volatility) rounded to VOL_TARGET_STEP, or 1.0 when off or with fewer than
	max(5, lookback // 2) usable days (the start of a run)."""
	if target <= 0 or dailyValue is None or len(dailyValue) < 3: return 1.0
	d = dailyValue[['AssetValue', 'TotalValue']].astype(float).iloc[-(lookback * 3 + 2):]
	r = d['TotalValue'].pct_change()
	w = (d['AssetValue'] / d['TotalValue']).shift(1)
	u = (r / w)[w >= VOL_TARGET_MIN_INVESTED].dropna().iloc[-lookback:]
	if len(u) < max(5, lookback // 2): return 1.0
	vol = float(u.std()) * np.sqrt(252)
	if not vol > 0: return 1.0
	return float(min(1.0, round(target / vol / VOL_TARGET_STEP) * VOL_TARGET_STEP))

def AdaptiveWindows(adaptiveWindows: str):
	"""6.46: TradeModelParams.adaptiveWindows ('stable,transitional,rotating' trading days) as the picker's tuple; None when ''."""
	return tuple(int(x) for x in adaptiveWindows.split(',')) if adaptiveWindows else None

def SameDayParts(sameDayParts: str) -> frozenset:
	"""6.46: TradeModelParams.sameDayParts as a set of SAME_DAY_PARTS keys; an unknown letter raises."""
	parts = frozenset((sameDayParts or '').upper())
	if parts - set(SAME_DAY_PARTS): raise ValueError(f"sameDayParts: unknown part(s) {sorted(parts - set(SAME_DAY_PARTS))}; known: {SAME_DAY_PARTS}")
	return parts

#6.11 TradeModelParams.volTargetOff: market state labels in which the volatility target is not applied. Only blowoff and
#geometry labels: they are unique across the state columns (STABLE is both an expansion and a leadership label).
VOL_TARGET_OFF_LABELS = {'NONE', 'QUIET_MELTUP', 'MANIA_RUNNING', 'MANIA_BREAKING', 'POST_MANIA', 'LINEAR', 'MIXED', 'CONVEX'}
def VolTargetOffLabels(volTargetOff: str) -> set:
	"""6.11: the labels in TradeModelParams.volTargetOff. An unknown label raises, so a typo can't run as plain targeting."""
	labels = {c.strip().upper() for c in (volTargetOff or '').split(',') if c.strip()}
	unknown = labels - VOL_TARGET_OFF_LABELS
	if unknown: raise ValueError(f"volTargetOff: unknown label(s) {sorted(unknown)}; known: {sorted(VOL_TARGET_OFF_LABELS)}")
	return labels

class StoredStateLabels:
	"""6.11: blowoff and geometry labels of the stored MarketStates (one version, the canonical universe's), read once.
	6.25: plus the leadership_state label (STABLE/TRANSITIONAL/ROTATING) for diversifierStateShares; volTargetOff's labels
	don't include them, so its matches are unchanged.
	Before(date) = the labels of the last stored day before date (known at that day's open), empty before the first row.
	Blended and Adaptive runs read the same table, so the rule is the same for both."""
	def __init__(self, stateVersion: float):
		self.dates, self.labels = np.array([], dtype='datetime64[ns]'), []
		db = PTADatabase()
		if db.Open():
			df = db.DataFrameFromSQL(f"SELECT asOfDate, blowoff_state, geometry_state, leadership_state FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE state_version = :v ORDER BY asOfDate", params={"v": float(stateVersion)})
			db.Close()
			self.dates = pd.to_datetime(df.asOfDate).values.astype('datetime64[ns]')
			self.labels = [{str(b).upper(), str(g).upper(), str(l).upper()} - {'NONE_', 'NAN'} for b, g, l in zip(df.blowoff_state, df.geometry_state, df.leadership_state)]
		if not len(self.dates): print(f" StoredStateLabels: no MarketStates rows for version {stateVersion}: volTargetOff never applies")
	def Before(self, forDate) -> set:
		i = int(np.searchsorted(self.dates, np.datetime64(pd.Timestamp(forDate), 'ns'), side='left')) - 1
		return self.labels[i] if i >= 0 else set()

class StoredDvolPressure:
	"""6.60 (TradeModelParams.dvolTilt, _DT): continuous downside-volatility pressure for the last stored MarketStates day before a
	date: z = 2 * pct - 1 in [-1, 1], pct = that day's dvol_z percentile among all stored days up to it (expanding, at least 250 days;
	0 before that), so no later data is used. Filter study 12/16/26 (experiments/filter_tilt): in calm markets (low downside vol) the
	9-month filter lags the 12-month filters in both eras; rough markets favour it. Read once."""
	MIN_DAYS = 250
	def __init__(self, stateVersion: float):
		self.dates, self.z = np.array([], dtype='datetime64[ns]'), np.array([], dtype=float)
		db = PTADatabase()
		if db.Open():
			df = db.DataFrameFromSQL(f"SELECT asOfDate, dvol_z FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE state_version = :v AND dvol_z IS NOT NULL ORDER BY asOfDate", params={"v": float(stateVersion)})
			db.Close()
			v = df.dvol_z.astype(float).values
			pct = pd.Series(v).expanding(self.MIN_DAYS).rank(pct=True).values	#rank among days up to and including this one
			self.dates, self.z = pd.to_datetime(df.asOfDate).values.astype('datetime64[ns]'), np.nan_to_num(2 * pct - 1, nan=0.0)
		if not len(self.dates): print(f" StoredDvolPressure: no MarketStates dvol_z for version {stateVersion}: no tilt")
	def Before(self, forDate) -> float:
		i = int(np.searchsorted(self.dates, np.datetime64(pd.Timestamp(forDate), 'ns'), side='left')) - 1
		return float(self.z[i]) if i >= 0 else 0.0

class StoredDispersionGate:
	"""6.26 (TradeModelParams.diversifierDispersionPct): whether the stored MarketStates dispersion of the last stored day before
	a date is at or above the given percentile of all stored days up to and including that day (expanding, at least 250 days;
	off before that), so no later data is used. Read once."""
	MIN_DAYS = 250
	def __init__(self, stateVersion: float, pct: float, years: int = 0, exitPct: float = 0.0):
		self.window = int(years) * 252 if years and years > 0 else 0	#6.67: rolling window in stored days (0 = expanding)
		self.exitPct = float(exitPct) if exitPct and 0 < exitPct < pct else 0.0	#6.67: hysteresis exit percentile
		self.dates, self.on = np.array([], dtype='datetime64[ns]'), np.array([], dtype=bool)
		db = PTADatabase()
		if db.Open():
			df = db.DataFrameFromSQL(f"SELECT asOfDate, dispersion FROM {CONSTANTS.ADAPTIVE_CONVEX_STATE_TABLE} WHERE state_version = :v AND dispersion IS NOT NULL ORDER BY asOfDate", params={"v": float(stateVersion)})
			db.Close()
			s = pd.Series(df.dispersion.astype(float).values, index=pd.to_datetime(df.asOfDate))
			roll = s.rolling(self.window, min_periods=self.MIN_DAYS) if self.window else s.expanding(self.MIN_DAYS)
			cut = roll.quantile(pct)
			on = (s >= cut).fillna(False).values.astype(bool)
			if self.exitPct:	#6.67: stay on while at or above the exit percentile
				stay = (s >= roll.quantile(self.exitPct)).fillna(False).values.astype(bool)
				for i in range(1, len(on)): on[i] = on[i] or (on[i - 1] and stay[i])
			self.dates, self.on = s.index.values.astype('datetime64[ns]'), on
			self.values = s.values.astype(float)
		self.pct = pct
		if not hasattr(self, 'values'): self.values = np.array([], dtype=float)
		if not len(self.dates): print(f" StoredDispersionGate: no MarketStates dispersion for version {stateVersion}: the sleeve never applies")
	def Add(self, forDate, dispersion) -> None:
		"""6.33: a day whose state was built after the gate was read (the refresh rebuilds the current month's states as the picks
		run). Only days after the last known one are added; the flag uses the same expanding percentile."""
		if dispersion is None or not np.isfinite(float(dispersion)): return
		t = np.datetime64(pd.Timestamp(forDate), 'ns')
		if len(self.dates) and t <= self.dates[-1]: return
		self.values = np.append(self.values, float(dispersion))
		w = self.values[-self.window:] if self.window else self.values
		on = len(self.values) >= self.MIN_DAYS and float(dispersion) >= float(np.quantile(w, self.pct))
		if self.exitPct and not on and len(self.on) and self.on[-1] and len(self.values) >= self.MIN_DAYS: on = float(dispersion) >= float(np.quantile(w, self.exitPct))
		self.dates, self.on = np.append(self.dates, t), np.append(self.on, on)
	def OnBefore(self, forDate) -> bool:
		i = int(np.searchsorted(self.dates, np.datetime64(pd.Timestamp(forDate), 'ns'), side='left')) - 1
		return bool(self.on[i]) if i >= 0 else False
