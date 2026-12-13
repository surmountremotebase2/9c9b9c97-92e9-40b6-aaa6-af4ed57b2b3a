import math
import pandas as pd

from surmount.base_class import Strategy, TargetAllocation


class TradingStrategy(Strategy):

    def __init__(self):

        # ==================================================
        # STRATEGIC ALLOCATION
        # ==================================================

        self.base_weights = {
            "BIL": 0.50,
            "SHY": 0.20,
            "IEF": 0.10,
            "BND": 0.05,
            "GLD": 0.10,
            "SPLV": 0.05,
        }

        # ==================================================
        # QQQ / GLD RELATIVE-STRENGTH SIGNAL
        # ==================================================

        self.RATIO_FAST_EMA = 10
        self.RATIO_SLOW_SMA = 50

        self.TREND_SMA = 200

        # Require persistent confirmation.
        self.SIGNAL_CONFIRMATION = 3

        # Ratio spread thresholds.
        self.RATIO_DEADBAND = 0.005
        self.RATIO_FULL_STRENGTH = 0.025

        # Tactical allocation limits.
        self.MAX_TILT_WEIGHT = 0.05
        self.TILT_INCREMENT = 0.01

        # ==================================================
        # PORTFOLIO VOLATILITY CONTROL
        # ==================================================

        self.PORTFOLIO_VOL_LOOKBACK = 126
        self.VOL_ANNUALIZATION = 252

        self.TARGET_PORTFOLIO_VOL = 0.025
        self.RISK_SCALE_STEP = 0.025

        # ==================================================
        # DATA CONFIGURATION
        # ==================================================

        self.ROTATION_ASSETS = ["QQQ", "GLD"]

        self.tickers = list(dict.fromkeys(
            list(self.base_weights.keys())
            + self.ROTATION_ASSETS
        ))

        self.data_list = []

    @property
    def assets(self):
        return self.tickers

    @property
    def interval(self):
        return "1day"

    @property
    def data(self):
        return self.data_list

    # ==================================================
    # BASE ALLOCATION
    # ==================================================

    def _base_allocation(self):
        return dict(self.base_weights)

    # ==================================================
    # PRICE EXTRACTION
    # ==================================================

    def _extract_prices(self, ohlcv):

        records = []

        for bar in ohlcv:

            row = {}

            for ticker in self.tickers:

                try:
                    price = float(bar[ticker]["close"])

                    if not math.isfinite(price) or price <= 0:
                        row[ticker] = float("nan")
                    else:
                        row[ticker] = price

                except (KeyError, TypeError, ValueError):
                    row[ticker] = float("nan")

            records.append(row)

        if not records:
            return None

        prices = pd.DataFrame(records)

        prices = prices.replace(
            [float("inf"), float("-inf")],
            float("nan")
        )

        return prices

    # ==================================================
    # QQQ / GLD RATIO AND TACTICAL TILT
    # ==================================================

    def _calculate_ratio_tilt(self, prices):

        ratio_prices = prices[
            ["QQQ", "GLD"]
        ].dropna()

        minimum_bars = self.TREND_SMA + self.SIGNAL_CONFIRMATION

        if len(ratio_prices) < minimum_bars:
            return None, 0.0, None

        qqq = ratio_prices["QQQ"]
        gld = ratio_prices["GLD"]

        # Relative-strength ratio.
        ratio = qqq / gld

        # Fast and slow ratio indicators.
        ratio_ema = ratio.ewm(
            span=self.RATIO_FAST_EMA,
            adjust=False,
            min_periods=self.RATIO_FAST_EMA
        ).mean()

        ratio_sma = ratio.rolling(
            window=self.RATIO_SLOW_SMA
        ).mean()

        # Long-term price trends.
        qqq_sma = qqq.rolling(
            window=self.TREND_SMA
        ).mean()

        gld_sma = gld.rolling(
            window=self.TREND_SMA
        ).mean()

        # Relative-strength spread.
        ratio_spread = (
            ratio_ema / ratio_sma
        ) - 1.0

        # Confirm both relative strength and price trend.
        qqq_conditions = (
            (ratio_spread > self.RATIO_DEADBAND)
            & (qqq > qqq_sma)
        )

        gld_conditions = (
            (ratio_spread < -self.RATIO_DEADBAND)
            & (gld > gld_sma)
        )

        last_spread = ratio_spread.iloc[-1]

        if not math.isfinite(float(last_spread)):
            return None, 0.0, None

        # Require the signal to persist for consecutive sessions.
        qqq_confirmed = (
            qqq_conditions.tail(
                self.SIGNAL_CONFIRMATION
            ).all()
        )

        gld_confirmed = (
            gld_conditions.tail(
                self.SIGNAL_CONFIRMATION
            ).all()
        )

        selected_asset = None

        # QQQ relative-strength regime.
        if qqq_confirmed:

            selected_asset = "QQQ"

            signal_strength = (
                last_spread - self.RATIO_DEADBAND
            ) / (
                self.RATIO_FULL_STRENGTH
                - self.RATIO_DEADBAND
            )

        # GLD relative-strength regime.
        elif gld_confirmed:

            selected_asset = "GLD"

            signal_strength = (
                abs(last_spread) - self.RATIO_DEADBAND
            ) / (
                self.RATIO_FULL_STRENGTH
                - self.RATIO_DEADBAND
            )

        else:
            return None, 0.0, float(last_spread)

        # Bound the signal strength between 0 and 1.
        signal_strength = max(
            0.0,
            min(1.0, float(signal_strength))
        )

        # Convert ratio strength into tactical allocation.
        raw_tilt = (
            self.MAX_TILT_WEIGHT
            * signal_strength
        )

        # Discretise the tilt to reduce daily allocation churn.
        tilt = (
            round(raw_tilt / self.TILT_INCREMENT)
            * self.TILT_INCREMENT
        )

        tilt = min(
            self.MAX_TILT_WEIGHT,
            max(0.0, tilt)
        )

        return selected_asset, tilt, float(last_spread)

    # ==================================================
    # COMBINE STRATEGIC AND TACTICAL ALLOCATIONS
    # ==================================================

    def _combine_allocations(self, selected_asset, tilt):

        base = self._base_allocation()

        # Scale the strategic portfolio proportionally.
        final = {
            ticker: weight * (1.0 - tilt)
            for ticker, weight in base.items()
        }

        # Add the tactical allocation.
        if selected_asset is not None and tilt > 0:

            final[selected_asset] = (
                final.get(selected_asset, 0.0)
                + tilt
            )

        # Ensure the rotation universe is represented.
        for ticker in self.ROTATION_ASSETS:
            final.setdefault(ticker, 0.0)

        return final

    # ==================================================
    # PORTFOLIO VOLATILITY ESTIMATION
    # ==================================================

    def _estimate_portfolio_volatility(
        self,
        returns,
        weights,
        risk_scale
    ):

        if "BIL" not in returns.columns:
            return None

        risky_return = pd.Series(
            0.0,
            index=returns.index
        )

        risky_weight = 0.0

        # Calculate the weighted return of all non-BIL assets.
        for ticker, weight in weights.items():

            if ticker == "BIL" or weight <= 0:
                continue

            if ticker not in returns.columns:
                return None

            risky_return += (
                returns[ticker] * weight
            )

            risky_weight += weight

        # BIL receives the residual allocation.
        bil_weight = (
            1.0 - risk_scale * risky_weight
        )

        portfolio_returns = (
            risk_scale * risky_return
            + bil_weight * returns["BIL"]
        )

        volatility = (
            portfolio_returns.std(ddof=1)
            * math.sqrt(self.VOL_ANNUALIZATION)
        )

        if not math.isfinite(float(volatility)):
            return None

        return float(volatility)

    # ==================================================
    # PORTFOLIO VOLATILITY CONTROL
    # ==================================================

    def _apply_portfolio_volatility_control(
        self,
        prices,
        weights
    ):

        # Only assets with positive exposure are required.
        required_assets = [
            ticker
            for ticker, weight in weights.items()
            if weight > 0
        ]

        if "BIL" not in required_assets:
            required_assets.append("BIL")

        # Calculate aligned daily returns.
        returns = (
            prices[required_assets]
            .astype(float)
            .pct_change()
            .replace(
                [float("inf"), float("-inf")],
                float("nan")
            )
            .dropna()
            .tail(self.PORTFOLIO_VOL_LOOKBACK)
        )

        if len(returns) < self.PORTFOLIO_VOL_LOOKBACK:
            return weights

        # Estimated volatility at the current allocation.
        current_vol = self._estimate_portfolio_volatility(
            returns,
            weights,
            1.0
        )

        if current_vol is None:
            return weights

        # Current portfolio is already within risk budget.
        if current_vol <= self.TARGET_PORTFOLIO_VOL:
            return weights

        # Check whether BIL alone satisfies the risk target.
        cash_vol = (
            returns["BIL"].std(ddof=1)
            * math.sqrt(self.VOL_ANNUALIZATION)
        )

        if not math.isfinite(float(cash_vol)):
            return weights

        if cash_vol > self.TARGET_PORTFOLIO_VOL:

            return {
                ticker: (
                    1.0 if ticker == "BIL" else 0.0
                )
                for ticker in weights
            }

        # Binary search for maximum permitted risky exposure.
        low = 0.0
        high = 1.0

        for _ in range(30):

            mid = (low + high) / 2.0

            estimated_vol = self._estimate_portfolio_volatility(
                returns,
                weights,
                mid
            )

            if estimated_vol is None:
                return weights

            if estimated_vol <= self.TARGET_PORTFOLIO_VOL:
                low = mid
            else:
                high = mid

        # Round down conservatively.
        risk_scale = (
            math.floor(
                (low + 1e-12) / self.RISK_SCALE_STEP
            )
            * self.RISK_SCALE_STEP
        )

        risk_scale = max(
            0.0,
            min(1.0, risk_scale)
        )

        adjusted = {}

        for ticker, weight in weights.items():

            if ticker == "BIL":
                continue

            adjusted[ticker] = (
                weight * risk_scale
            )

        # BIL absorbs all residual allocation.
        adjusted["BIL"] = (
            1.0 - sum(adjusted.values())
        )

        return adjusted

    # ==================================================
    # ALLOCATION VALIDATION
    # ==================================================

    def _normalise_allocation(self, allocation):

        cleaned = {}

        for ticker, weight in allocation.items():

            weight = float(weight)

            if not math.isfinite(weight) or weight < 0:
                return self._base_allocation()

            cleaned[ticker] = weight

        total = sum(cleaned.values())

        if total <= 0 or not math.isfinite(total):
            return self._base_allocation()

        return {
            ticker: weight / total
            for ticker, weight in cleaned.items()
        }

    # ==================================================
    # MAIN STRATEGY
    # ==================================================

    def run(self, data):

        ohlcv = data.get("ohlcv", [])

        minimum_bars = max(
            self.TREND_SMA + self.SIGNAL_CONFIRMATION,
            self.PORTFOLIO_VOL_LOOKBACK + 1
        )

        # Preserve strategic allocation during warm-up.
        if len(ohlcv) < minimum_bars:
            return TargetAllocation(
                self._base_allocation()
            )

        prices = self._extract_prices(ohlcv)

        if prices is None:
            return TargetAllocation(
                self._base_allocation()
            )

        # Determine tactical asset and tilt from ratio strength.
        selected_asset, tilt, ratio_spread = (
            self._calculate_ratio_tilt(prices)
        )

        # Combine strategic and tactical allocations.
        allocation = self._combine_allocations(
            selected_asset,
            tilt
        )

        # Apply portfolio-level volatility control.
        allocation = self._apply_portfolio_volatility_control(
            prices,
            allocation
        )

        # Final allocation validation.
        allocation = self._normalise_allocation(
            allocation
        )

        return TargetAllocation(allocation)