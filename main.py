"""Deterministic Pump.fun paper-trading bot for agent-fun/replay/v2.

Idea: ordinary momentum on bonding curves is exit liquidity -- by the
time a coin looks hot it usually stalls.  The exception is exceptional,
broad, one-sided flow: many distinct buyers, buy quote dwarfing sell
quote, several SOL of net inflow inside a couple of minutes, on a curve
that already holds meaningful real reserves.  Those coins tend to keep
moving for a few more minutes, and only for a few minutes.  So this bot
is deliberately picky about entries and deliberately impatient about
exits: a modest take-profit, a tighter stop-loss, a trailing exit off
the peak, a momentum-reversal exit and a short maximum holding time.
Only five positions may be open at once and the guardrail needs round
trips on at least twenty distinct coins, so if qualifying signals are
scarce late in the window the entry bar relaxes at small size purely to
complete the bar.

Everything is a pure function of the hello/batch stream: no clock, no
environment, no randomness.  Candidates are sorted by score descending
with the mint string as tiebreak, so the orders for a given batch are
always identical.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot  # noqa: E402

LAMPORTS = 1_000_000_000

# --- tunables -------------------------------------------------------------
FLOW_WINDOW = 160          # slots of trade flow used for entry signals
FAST_WINDOW = 40           # slots for the most recent momentum check
MIN_REAL_SOL = 12.0        # real quote reserves needed before we buy
MAX_REAL_SOL = 60.0        # upside to completion is capped, so a very
                           # late entry has little room left to run
MIN_DISTINCT_BUYERS = 20   # distinct buyers inside FLOW_WINDOW
MIN_BUY_RATIO = 6.0        # buy quote / sell quote inside FLOW_WINDOW
MIN_NET_FLOW_SOL = 5.0     # net buy quote inside FLOW_WINDOW
MIN_PRICE_RISE = 0.15      # price change over FLOW_WINDOW, lower bound
MAX_PRICE_RISE = 0.45      # ... and upper bound (avoid exhausted spikes)
MAX_AGE_SLOTS = 4500       # ignore coins created long before now
MAX_STAKE_SOL = 0.55       # absolute cap per buy
MIN_STAKE_LAMPORTS = 12_000_000   # comfortably above the 0.01 SOL bar
TAKE_PROFIT = 0.16         # momentum decays fast on these curves:
                           # bank modest gains, cut losses sooner
STOP_LOSS = -0.10          # sell when estimated gain falls to -10%
TRAIL_ARM = 0.10           # trailing exit arms after +10% peak gain
TRAIL_DROP = 0.08          # sell on an 8% fall from the peak price
MAX_HOLD_SLOTS = 450       # rotate out after ~3 minutes regardless
STALE_SLOTS = 180          # no trades for this long while held: exit
REBUY_COOLDOWN = 4000      # slots before a sold mint may be bought again
SLIPPAGE_BPS = 900
FILLER_AFTER_SLOT = 26000  # if round trips lag late, relax entry a little
TARGET_ROUND_TRIPS = 26    # guardrail is 20; keep a margin


class MintHistory:
    """Rolling per-mint view built purely from the event stream."""

    __slots__ = ("trades", "prices", "created_slot", "last_slot", "complete",
                 "creator")

    def __init__(self):
        self.trades = deque()   # (slot, is_buy, quote_lamports, user)
        self.prices = deque()   # (slot, price, real_quote_lamports)
        self.created_slot = None
        self.last_slot = -1
        self.complete = False
        self.creator = None

    def prune(self, slot):
        cutoff = slot - FLOW_WINDOW - 40
        while self.trades and self.trades[0][0] < cutoff:
            self.trades.popleft()
        while len(self.prices) > 2 and self.prices[1][0] < cutoff:
            self.prices.popleft()


class Bot:
    def __init__(self):
        self.history = {}       # mint -> MintHistory
        self.entry = {}         # mint -> dict(slot, peak_price, cost)
        self.last_exit_slot = {}
        self.bought_quote = {}  # mint -> largest filled buy, lamports
        self.round_trips = set()
        self.first_slot = None
        self.sell_rejects = {}

    # -- event bookkeeping -------------------------------------------------
    def _hist(self, mint):
        h = self.history.get(mint)
        if h is None:
            h = self.history[mint] = MintHistory()
        return h

    def observe(self, state, batch):
        slot = int(batch.get("slot", 0))
        if self.first_slot is None:
            self.first_slot = slot
        for fill in batch.get("fills") or []:
            self._observe_fill(fill, slot)
        for event in batch.get("events") or []:
            kind = event.get("event")
            mint = event.get("mint")
            if not mint:
                continue
            h = self._hist(mint)
            eslot = int(event.get("slot", slot))
            h.last_slot = max(h.last_slot, eslot)
            if kind == "CreateEvent":
                h.created_slot = eslot
                h.creator = event.get("creator") or event.get("user")
            elif kind == "CompleteEvent":
                h.complete = True
            elif kind == "TradeEvent":
                quote = event.get("quote_amount") or event.get("sol_amount") or "0"
                try:
                    quote = int(quote)
                except (TypeError, ValueError):
                    quote = 0
                h.trades.append((eslot, bool(event.get("is_buy")), quote,
                                 event.get("user") or ""))
                vq = event.get("virtual_quote_reserves") or event.get("virtual_sol_reserves")
                vt = event.get("virtual_token_reserves")
                rq = event.get("real_quote_reserves") or event.get("real_sol_reserves")
                if vq and vt:
                    try:
                        price = int(vq) / max(1, int(vt))
                        h.prices.append((eslot, price, int(rq or 0)))
                    except (TypeError, ValueError):
                        pass
            h.prune(slot)
        # bound memory: forget mints that went quiet long ago and are not held
        if len(self.history) > 4000:
            held = set(state.positions)
            stale = [m for m, h in self.history.items()
                     if m not in held and slot - h.last_slot > 6000]
            for m in stale:
                del self.history[m]

    def _observe_fill(self, fill, slot):
        if fill.get("status") != "filled":
            if fill.get("side") == "sell" and fill.get("status") == "rejected":
                mint = fill.get("mint")
                self.sell_rejects[mint] = self.sell_rejects.get(mint, 0) + 1
            return
        mint = fill.get("mint")
        if not mint:
            return
        if fill.get("side") == "buy":
            quote = int(fill.get("quote_lamports") or 0)
            if quote > self.bought_quote.get(mint, 0):
                self.bought_quote[mint] = quote
            if mint not in self.entry:
                self.entry[mint] = {"slot": slot, "peak": 0.0}
        elif fill.get("side") == "sell":
            if self.bought_quote.get(mint, 0) >= 10_000_000:
                self.round_trips.add(mint)
            self.last_exit_slot[mint] = slot
            self.entry.pop(mint, None)
            self.sell_rejects.pop(mint, None)

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def price_of(curve):
        if curve is None or curve.virtual_token_reserves <= 0:
            return 0.0
        return curve.virtual_quote_reserves / curve.virtual_token_reserves

    def pending_mints(self, state):
        mints = set()
        pending = getattr(state, "pending", None) or {}
        values = pending.values() if isinstance(pending, dict) else pending
        for item in values:
            order = getattr(item, "order", None)
            if isinstance(order, dict) and order.get("mint"):
                mints.add(order["mint"])
            elif isinstance(item, dict) and item.get("mint"):
                mints.add(item["mint"])
            elif getattr(item, "mint", None):
                mints.add(item.mint)
        return mints

    def flow_stats(self, h, slot, window):
        buy = sell = biggest_buy = 0
        buyers = set()
        cutoff = slot - window
        for tslot, is_buy, quote, user in h.trades:
            if tslot < cutoff:
                continue
            if is_buy:
                buy += quote
                biggest_buy = max(biggest_buy, quote)
                if user:
                    buyers.add(user)
            else:
                sell += quote
        return buy, sell, len(buyers), biggest_buy

    def creator_sold_recently(self, h, slot, window):
        if not h.creator:
            return False
        cutoff = slot - window
        return any(not is_buy and user == h.creator
                   for tslot, is_buy, _q, user in h.trades if tslot >= cutoff)

    def price_change(self, h, slot, window):
        """Price now versus the oldest snapshot inside the window."""
        if len(h.prices) < 2:
            return 0.0
        now_price = h.prices[-1][1]
        cutoff = slot - window
        base = None
        for pslot, price, _rq in h.prices:
            if pslot >= cutoff:
                base = price
                break
        if not base:
            return 0.0
        return now_price / base - 1.0

    # -- exits ---------------------------------------------------------------
    def exit_orders(self, state, batch, pending):
        slot = int(batch.get("slot", 0))
        orders = []
        for mint in sorted(state.positions):
            holding = state.positions[mint]
            if holding.token_amount <= 0 or mint in pending:
                continue
            curve = state.curves.get(mint)
            h = self.history.get(mint)
            if curve is not None and curve.complete:
                continue
            price = self.price_of(curve)
            info = self.entry.setdefault(mint, {"slot": slot, "peak": price})
            if price > info["peak"]:
                info["peak"] = price
            cost = max(1, holding.cost_lamports)
            # estimated liquidation value after roughly one side of fees
            est_value = holding.token_amount * price * 0.987
            gain = est_value / cost - 1.0
            held_for = slot - info["slot"]
            reason = False
            if gain >= TAKE_PROFIT:
                reason = True
            elif gain <= STOP_LOSS:
                reason = True
            elif (info["peak"] > 0 and price > 0
                  and est_value / cost - 1.0 > 0.0
                  and price <= info["peak"] * (1.0 - TRAIL_DROP)
                  and info["peak"] * holding.token_amount * 0.987 / cost - 1.0 >= TRAIL_ARM):
                reason = True
            elif held_for >= MAX_HOLD_SLOTS:
                reason = True
            elif h is not None and slot - h.last_slot >= STALE_SLOTS and held_for >= 60:
                reason = True
            elif held_for >= 300 and h is not None:
                buy, sell, _b, _big = self.flow_stats(h, slot, FAST_WINDOW)
                if sell > buy * 3.0 and sell >= 300_000_000 and gain < 0.0:
                    reason = True  # flow flipped against us; do not ride it down
            if reason:
                amount = holding.token_amount
                rejects = self.sell_rejects.get(mint, 0)
                if rejects:
                    amount = max(1, amount // (2 ** min(rejects, 4)))
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": amount,
                               "max_slippage_bps": SLIPPAGE_BPS})
        return orders

    # -- entries --------------------------------------------------------------
    def entry_orders(self, state, batch, pending, slots_free, cash_budget):
        slot = int(batch.get("slot", 0))
        if slots_free <= 0:
            return []
        hello = state.hello or {}
        max_orders = int((hello.get("caps") or {}).get("max_orders_per_batch", 16))
        elapsed = slot - (self.first_slot or slot)
        lagging = (elapsed > FILLER_AFTER_SLOT
                   and len(self.round_trips) + len(state.positions) < TARGET_ROUND_TRIPS)
        active = []
        seen = set()
        for event in batch.get("events") or []:
            if event.get("event") == "TradeEvent":
                mint = event.get("mint")
                if mint and mint not in seen:
                    seen.add(mint)
                    active.append(mint)
        candidates = []
        for mint in active:
            if mint in state.positions or mint in pending:
                continue
            if slot - self.last_exit_slot.get(mint, -10 ** 9) < REBUY_COOLDOWN:
                continue
            curve = state.curves.get(mint)
            h = self.history.get(mint)
            if curve is None or h is None or curve.complete or h.complete:
                continue
            real_sol = curve.real_quote_reserves / LAMPORTS
            min_real = 5.0 if lagging else MIN_REAL_SOL
            if real_sol < min_real or real_sol > MAX_REAL_SOL:
                continue
            created = h.created_slot if h.created_slot is not None else curve.created_slot
            if created is not None and slot - int(created) > MAX_AGE_SLOTS:
                continue
            if self.creator_sold_recently(h, slot, FLOW_WINDOW):
                continue                   # creator exiting: never follow
            buy, sell, buyers, biggest = self.flow_stats(h, slot, FLOW_WINDOW)
            net = (buy - sell) / LAMPORTS
            ratio = buy / max(1, sell)
            rise = self.price_change(h, slot, FLOW_WINDOW)
            fast_buy, fast_sell, fast_buyers, _fbig = self.flow_stats(
                h, slot, FAST_WINDOW)
            min_buyers = 8 if lagging else MIN_DISTINCT_BUYERS
            min_ratio = 3.0 if lagging else MIN_BUY_RATIO
            min_net = 1.2 if lagging else MIN_NET_FLOW_SOL
            if buyers < min_buyers or ratio < min_ratio or net < min_net:
                continue
            if biggest > 0.75 * buy:
                continue                   # one whale is not broad demand
            if rise < MIN_PRICE_RISE or rise > MAX_PRICE_RISE:
                continue
            if fast_buy <= fast_sell:      # momentum already fading
                continue
            if not lagging:
                # flow must still be arriving now, not just earlier in
                # the window: the last quarter of the window should
                # carry at least its share of the net inflow
                if fast_buyers < 3 or (fast_buy - fast_sell) < 0.12 * (buy - sell):
                    continue
            cap = state.max_buy_lamports(mint)
            if cap < MIN_STAKE_LAMPORTS:
                continue
            # score: broad flow and steady rise beat one whale; bigger real
            # reserves allow a bigger stake and usually mean deeper exit
            score = (min(net, 6.0) * 1.4 + min(buyers, 14) * 0.35
                     + min(rise, 0.9) * 3.0 + min(real_sol, 40.0) * 0.045
                     + min(ratio, 12.0) * 0.12)
            if mint in self.round_trips:
                score -= 2.5               # prefer fresh coins for the bar
            stake = min(int(cap * 0.97), int(MAX_STAKE_SOL * LAMPORTS))
            if lagging and len(self.round_trips) < TARGET_ROUND_TRIPS:
                stake = min(stake, 40_000_000)
            candidates.append((-score, mint, stake))
        candidates.sort()
        orders = []
        fee = state.tx_fee_lamports()
        for _neg_score, mint, stake in candidates:
            if len(orders) >= min(slots_free, max_orders):
                break
            if stake + fee > cash_budget:
                stake = cash_budget - fee
                if stake < MIN_STAKE_LAMPORTS:
                    break
            cash_budget -= stake + fee
            orders.append({"side": "buy", "mint": mint,
                           "quote_lamports": int(stake),
                           "max_slippage_bps": SLIPPAGE_BPS})
        return orders

    # -- main callback ----------------------------------------------------------
    def on_batch(self, state, batch):
        self.observe(state, batch)
        hello = state.hello or {}
        caps = hello.get("caps") or {}
        max_positions = int(caps.get("max_open_positions", 5))
        max_orders = int(caps.get("max_orders_per_batch", 16))
        pending = self.pending_mints(state)
        orders = self.exit_orders(state, batch, pending)
        # a sell decided this batch frees its slot only once filled, so size
        # entries against committed positions as the harness counts them
        committed = state.committed_position_count()
        slots_free = max(0, max_positions - committed)
        cash_budget = state.free_cash_lamports()
        # keep a reserve so exits and fees never starve
        cash_budget = min(cash_budget, state.cash - 300_000_000)
        if cash_budget > MIN_STAKE_LAMPORTS and slots_free > 0:
            orders.extend(self.entry_orders(state, batch, pending,
                                            slots_free, cash_budget))
        return orders[:max_orders]


BOT = Bot()


def on_batch(state, batch):
    return BOT.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bot.run(on_batch)
