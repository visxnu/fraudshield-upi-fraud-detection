"""UPI transaction simulator: realistic everyday payments plus four fraud scenarios.

    python -m fraudshield.simulator                       # 5,000 users x 60 days -> data/
    python -m fraudshield.simulator --users 500 --days 30 --out data/small

Design goal: fraud must be LEARNABLE but NOT TRIVIAL.
  * Fraud leaves behavioural traces (new device, unusual hour, unusual amount, new payee,
    payee receiving from many strangers, bursts) ...
  * ... but legitimate users also do every one of those things sometimes (new phones,
    trips, rent day, big purchases, paying someone new), so no single column separates them.
  * Labels (is_fraud, fraud_type, incident_id) are for training/evaluation ONLY; the
    ground-truth file (mules, fake merchants) must never be used as features.
"""
import argparse
import json
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import APP_SHARE, APPS, CATEGORIES, CITIES, INCOME, RECHARGE_PLANS, UPI_LIMIT, SimConfig

FIRST = ["anjali", "rahul", "arjun", "meera", "akhil", "fathima", "nikhil", "sneha", "vishnu", "aisha", "rohan",
         "divya", "karthik", "lakshmi", "faisal", "priya", "sanjay", "neha", "joel", "ananya", "hari", "nimisha",
         "sreejith", "amal", "gopika", "ashwin", "reshma", "jithin", "aparna", "manu"]
LAST = ["menon", "nair", "pillai", "kumar", "thomas", "rahman", "varghese", "iyer", "shetty", "joseph",
        "krishnan", "das", "reddy", "george", "hegde", "kurian", "babu", "raj"]
HANDLES = ["okaxis", "okhdfcbank", "oksbi", "okicici", "ybl", "ibl", "axl", "paytm"]
MERCHANT_WORDS = {
    "grocery": ["freshmart", "dailyneeds", "supermarket", "stores", "hypermart"],
    "food": ["cafe", "biryanihouse", "bakery", "teastall", "restaurant"],
    "fuel": ["fuels", "petroleum", "fuelstation"],
    "shopping": ["fashions", "textiles", "footwear", "mobiles", "gifts"],
    "utilities": ["kseb", "waterauthority", "broadband"],
    "recharge": ["jio", "airtel", "vi", "bsnl"],
    "electronics": ["digitalstore", "electronics", "laptopworld"],
}
FAKE_WORDS = ["megasale", "flashdeals", "bigbazaar-offer", "luckyshop", "trendz-outlet", "gadgetloot"]
MERCHANT_MIX = {"grocery": 0.28, "food": 0.27, "fuel": 0.1, "shopping": 0.2, "utilities": 0.04, "recharge": 0.04,
                "electronics": 0.07}


def _hour_profile(peaks: list[tuple[float, float]], night: float = 0.03) -> np.ndarray:
    """Probability of each hour 0..23: Gaussian peaks plus a small night-time floor."""
    h = np.arange(24)
    w = sum(np.exp(-0.5 * ((h - mu) / sd) ** 2) for mu, sd in peaks) + night
    return w / w.sum()


HOURS = {
    "grocery": _hour_profile([(10.5, 2), (18.5, 2)]),
    "food": _hour_profile([(13, 1.2), (20.5, 1.8)], night=0.05),
    "fuel": _hour_profile([(9, 2), (18, 2.5)]),
    "shopping": _hour_profile([(13, 2.5), (20.5, 2)], night=0.04),
    "p2p": _hour_profile([(11, 3), (20, 2.5)], night=0.05),
    "day": _hour_profile([(13, 3.5)], night=0.0),
}


@dataclass
class User:
    idx: int
    user_id: str
    vpa: str
    city: str
    band: str
    mult: float
    rate: float
    app: str
    device: str
    cat_weights: np.ndarray
    favourites: dict = field(default_factory=dict)
    contacts: list = field(default_factory=list)
    contact_p: np.ndarray | None = None
    device_changes: list = field(default_factory=list)   # days the device ID changed (new phone / app reinstall)
    second_device: str | None = None                      # tablet or work phone, used now and then


class Simulator:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.rows: list[tuple] = []
        self.incidents: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def _ts(self, day: int, hour: int, minute: int | None = None, second: int | None = None):
        r = self.rng
        return self.cfg.start + timedelta(days=day, hours=int(hour),
                                          minutes=int(r.integers(60) if minute is None else minute),
                                          seconds=int(r.integers(60) if second is None else second))

    def _amount(self, median: float, sigma: float, round_to: int = 1, low: int = 1) -> int:
        a = self.rng.lognormal(np.log(median), sigma)
        return int(max(low, min(UPI_LIMIT, round(a / round_to) * round_to)))

    def _vpa(self, idx: int) -> str:
        r = self.rng
        return f"{r.choice(FIRST)}.{r.choice(LAST)}{idx}@{r.choice(HANDLES)}"

    def _add(self, ts, user: User, payee: str, kind: str, category: str, amount: int, device: str, city: str,
             app: str, fraud_type: str = "", incident: int = -1):
        self.rows.append((ts, user.user_id, user.vpa, str(payee), kind, str(category), int(amount), str(device),
                          str(city), str(app), int(bool(fraud_type)), fraud_type, incident))

    @staticmethod
    def _device_on(u: User, day: int) -> str:
        """The user's main device that day: each new phone / app reinstall gives a new ID (a, b, c...)."""
        n = sum(day >= d for d in u.device_changes)
        return f"D{u.idx:05d}{'abcd'[n]}"

    # ------------------------------------------------------------------ world
    def _make_merchants(self) -> pd.DataFrame:
        r, cfg = self.rng, self.cfg
        cats = r.choice(list(MERCHANT_MIX), size=cfg.n_merchants, p=list(MERCHANT_MIX.values()))
        rows = []
        for i, cat in enumerate(cats):
            city = r.choice(CITIES)
            name = f"{r.choice(MERCHANT_WORDS[cat])}.{city.lower()[:6]}{i}"
            onboarded = cfg.start - timedelta(days=int(r.integers(30, 1500)))
            rows.append((f"M{i:04d}", f"{name}@{r.choice(HANDLES)}", cat, city, onboarded))
        established = [row for row in rows if row[2] in ("shopping", "electronics")]
        # fake shops collecting from victims for a few days. Most are newly registered; some (v2) are
        # long-established merchant accounts that were taken over, so "merchant age" can't give them away.
        self.fake_windows = {}
        for j in range(cfg.n_fake_merchants):
            i = cfg.n_merchants + j
            start = int(r.integers(cfg.warmup_days, max(cfg.warmup_days + 1, cfg.days - 4)))
            length = int(r.integers(3, 8))
            if r.random() < cfg.p_hijacked_merchant:
                _, vpa, cat, _, _ = established[int(r.integers(len(established)))]
            else:
                cat = r.choice(["shopping", "electronics"], p=[0.7, 0.3])
                vpa = f"{r.choice(FAKE_WORDS)}{i}@{r.choice(HANDLES)}"
                onboarded = cfg.start + timedelta(days=max(0, start - int(r.integers(1, 10))))
                rows.append((f"M{i:04d}", vpa, cat, r.choice(CITIES), onboarded))
            self.fake_windows[vpa] = (start, min(cfg.days - 1, start + length), cat)
        # v2: legitimate shops that open during the period: a wave of first-time customers, like a fake shop
        self.launches: dict[str, list[tuple[str, str, int]]] = {}
        for j in range(cfg.n_new_merchants):
            i = cfg.n_merchants + cfg.n_fake_merchants + j
            cat, city, day = r.choice(["food", "shopping", "grocery"]), r.choice(CITIES), int(r.integers(0, cfg.days))
            vpa = f"{r.choice(MERCHANT_WORDS[cat])}.{city.lower()[:6]}{i}@{r.choice(HANDLES)}"
            rows.append((f"M{i:04d}", vpa, cat, city, cfg.start + timedelta(days=max(0, day - int(r.integers(0, 4))))))
            self.launches.setdefault(city, []).append((vpa, cat, day))
        df = pd.DataFrame(rows, columns=["merchant_id", "vpa", "category", "city", "onboarded"])
        self.by_cat_city = {(c, city): g["vpa"].tolist()
                            for (c, city), g in df.iloc[:cfg.n_merchants].groupby(["category", "city"])}
        self.by_cat = {c: g["vpa"].tolist() for c, g in df.iloc[:cfg.n_merchants].groupby("category")}
        return df

    def _merchants(self, cat: str, city: str) -> list[str]:
        return self.by_cat_city.get((cat, city)) or self.by_cat[cat]

    def _make_users(self) -> list[User]:
        r, cfg = self.rng, self.cfg
        bands = r.choice(list(INCOME), size=cfg.n_users, p=[v[0] for v in INCOME.values()])
        base = np.array([v[2] for v in CATEGORIES.values()])
        users = []
        for i, band in enumerate(bands):
            _, mult, rate = INCOME[band]
            u = User(idx=i, user_id=f"U{i:05d}", vpa=self._vpa(i), city=r.choice(CITIES), band=band,
                     mult=mult * r.uniform(0.75, 1.3), rate=rate * r.uniform(0.6, 1.4),
                     app=r.choice(APPS, p=APP_SHARE), device=f"D{i:05d}a",
                     cat_weights=r.dirichlet(base * 30))       # each person spends a bit differently
            for cat in ("grocery", "food", "fuel", "shopping", "utilities", "recharge"):
                pool = self._merchants(cat, u.city)
                k = 1 if cat in ("utilities", "recharge") else int(r.integers(2, 5))
                u.favourites[cat] = list(r.choice(pool, size=min(k, len(pool)), replace=False))
            users.append(u)
        for u in users:                                         # friends & family = other users
            k = int(r.integers(3, 11))
            u.contacts = [users[j].vpa for j in r.choice(cfg.n_users, size=k, replace=False) if j != u.idx]
            w = 1 / np.arange(1, len(u.contacts) + 1)          # a few people you pay often (Zipf-like)
            u.contact_p = w / w.sum()
        return users

    # ------------------------------------------------------------------ normal behaviour
    def _simulate_user(self, u: User):
        r, cfg = self.rng, self.cfg
        if r.random() < cfg.p_device_change:
            n_changes = 2 if r.random() < 0.2 else 1
            u.device_changes = sorted(int(d) for d in r.integers(3, cfg.days, size=n_changes))
        if r.random() < cfg.p_second_device:
            u.second_device = f"T{u.idx:05d}"
        trip = None
        if r.random() < cfg.p_trip:
            d0 = int(r.integers(0, cfg.days - 2))
            trip = (d0, d0 + int(r.integers(2, 6)), r.choice([c for c in CITIES if c != u.city]))
        rent = None
        if r.random() < cfg.p_rent:
            rent = (int(r.integers(1, 6)), self._amount(9000 * u.mult, 0.35, round_to=500, low=3000), self._vpa(90000 + u.idx))
        cats = list(CATEGORIES)

        for d in range(cfg.days):
            day = cfg.start + timedelta(days=d)
            device = self._device_on(u, d)
            away = trip is not None and trip[0] <= d <= trip[1]
            city = trip[2] if away else u.city
            festive = cfg.festival_start is not None and cfg.festival_start <= d < cfg.festival_start + cfg.festival_days

            # ---- everyday payments (festival week: more payments, more shopping, bigger baskets, new shops)
            n = r.poisson(u.rate * (1.25 if day.weekday() >= 5 else 1.0) * (1.6 if festive else 1.0))
            for _ in range(n):
                cat = "shopping" if festive and r.random() < 0.4 else cats[r.choice(len(cats), p=u.cat_weights)]
                median, sigma, _ = CATEGORIES[cat]
                if festive and cat == "shopping":
                    median *= 2.2
                hour = int(r.choice(24, p=HOURS[cat]))
                new = away or r.random() < cfg.p_new_payee * (4 if festive else 1)
                if cat == "p2p":
                    payee, kind = (self._vpa(int(r.integers(100000, 999999))) if new
                                   else u.contacts[r.choice(len(u.contacts), p=u.contact_p)]), "person"
                    amount = self._amount(median * u.mult, sigma, round_to=50 if r.random() < 0.6 else 1)
                else:
                    pool = self._merchants(cat, city) if new else u.favourites[cat]
                    payee, kind = r.choice(pool), "merchant"
                    amount = self._amount(median * u.mult, sigma)
                used = u.second_device if u.second_device and r.random() < 0.25 else device
                self._add(self._ts(d, hour), u, payee, kind, cat, amount, used, city, u.app)

            # ---- monthly payments: rent, electricity, mobile recharge
            dom = day.day
            if rent and dom == rent[0]:
                self._add(self._ts(d, r.choice(24, p=HOURS["day"])), u, rent[2], "person", "p2p", rent[1], device,
                          city, u.app)
            if dom == 10 + u.idx % 10:
                self._add(self._ts(d, r.choice(24, p=HOURS["day"])), u, u.favourites["utilities"][0], "merchant",
                          "utilities", self._amount(900 * u.mult, 0.45), device, city, u.app)
            if (d + u.idx) % 28 == 0:
                self._add(self._ts(d, r.choice(24, p=HOURS["day"])), u, u.favourites["recharge"][0], "merchant",
                          "recharge", int(r.choice(RECHARGE_PLANS)), device, city, u.app)
            # ---- rare big purchase at a shop they've never used (looks a lot like fraud!)
            if r.random() < cfg.p_big_purchase / 30 * (2 if u.band == "high" else 1):
                self._add(self._ts(d, r.choice(24, p=HOURS["shopping"])), u, r.choice(self._merchants("electronics", city)),
                          "merchant", "electronics", self._amount(32000 * u.mult, 0.5, round_to=100, low=8000),
                          device, city, u.app)
            # ---- v2 look-alikes of fraud patterns ----
            # big transfer to someone new: a contractor, a used bike, a deposit (looks like social engineering)
            if r.random() < cfg.p_big_new_transfer / 30:
                self._add(self._ts(d, r.choice(24, p=HOURS["day"])), u, self._vpa(int(r.integers(100000, 999999))),
                          "person", "p2p", self._amount(15000 * u.mult, 0.6, round_to=500, low=3000), device, city, u.app)
            # splitting a bill: a quick burst of payments to friends (looks like a velocity attack)
            if r.random() < cfg.p_bill_split:
                t = self._ts(d, r.choice(24, p=HOURS["food"]))
                for _ in range(int(r.integers(2, 5))):
                    self._add(t, u, u.contacts[r.choice(len(u.contacts), p=u.contact_p)], "person", "p2p",
                              self._amount(400 * u.mult, 0.5, round_to=10), device, city, u.app)
                    t += timedelta(seconds=int(r.integers(20, 240)))
            # a new shop opened nearby: many first-time customers in its first two weeks (looks like a fake shop)
            opening = [s for s in self.launches.get(city, []) if s[2] <= d < s[2] + 14]
            if opening and r.random() < cfg.p_visit_new_shop:
                vpa, cat, _ = opening[int(r.integers(len(opening)))]
                median, sigma, _ = CATEGORIES[cat]
                self._add(self._ts(d, r.choice(24, p=HOURS[cat])), u, vpa, "merchant", cat,
                          self._amount(median * u.mult, sigma), device, city, u.app)

    # ------------------------------------------------------------------ fraud scenarios
    def _drifted(self, day: int) -> bool:
        return self.cfg.drift_day is not None and day >= self.cfg.drift_day

    def _incident(self, scenario: str, u: User, mules: list[str], day: int) -> int:
        r, cfg = self.rng, self.cfg
        inc = len(self.incidents)
        mules = [m for m in mules if m != u.vpa]          # a rented mule never "robs" itself
        other_city = r.choice([c for c in CITIES if c != u.city])
        start_n = len(self.rows)
        drifted = self._drifted(day)                      # Phase 4: new tactics after the drift day

        p_small = cfg.drift_p_small_fraud if drifted else cfg.p_small_fraud
        p_remote = cfg.drift_p_remote_access if drifted else cfg.p_remote_access
        small = r.random() < p_small                 # v2: "low and slow" fraud that stays near normal amounts

        if scenario == "account_takeover":
            if r.random() < p_remote:
                # v2: victim installed a screen-sharing app: attacker drives the victim's OWN phone, daytime, at home
                device, app, city = self._device_on(u, day), u.app, u.city
                hour = int(r.integers(9, 22))
            else:
                # attacker on their own phone, often at night, usually in another city
                device, app = f"X{inc:05d}", (r.choice(APPS) if r.random() < 0.5 else u.app)
                hour = int(r.integers(0, 6)) if r.random() < 0.6 else int(r.integers(6, 24))
                city = other_city if r.random() < 0.8 else u.city
            t = self._ts(day, hour)
            ceiling = min(UPI_LIMIT, 30000 * u.mult * r.uniform(0.8, 2.5))
            for _ in range(int(r.integers(2, 7))):
                amount = (self._amount(1500 * u.mult, 0.5, round_to=50, low=200) if small
                          else max(2000, round(ceiling * r.uniform(0.25, 1.0) / 100) * 100))
                self._add(t, u, r.choice(mules), "person", "p2p", amount, device, city, app, scenario, inc)
                t += timedelta(minutes=int(r.integers(1, 9)), seconds=int(r.integers(60)))

        elif scenario == "social_engineering":
            # victim pays from their OWN phone in their own city: the hardest kind to catch
            t = self._ts(day, int(r.integers(9, 22)))
            mule = r.choice(mules)
            for _ in range(int(r.integers(1, 4))):
                amount = (self._amount(2000 * u.mult, 0.5, round_to=100, low=300) if small
                          else self._amount(9000 * u.mult, 0.7, round_to=100, low=1000))
                self._add(t, u, mule, "person", "p2p", amount, self._device_on(u, day), u.city, u.app, scenario, inc)
                t += timedelta(minutes=int(r.integers(3, 26)))

        elif scenario == "test_then_drain":
            device = f"X{inc:05d}" if r.random() < 0.7 else self._device_on(u, day)
            city = u.city if r.random() < 0.6 else other_city
            shop = r.choice(list(self.fake_windows))
            t = self._ts(day, int(r.integers(0, 24)))
            for _ in range(int(r.integers(3, 8))):               # "does this account work?"
                self._add(t, u, shop, "merchant", self.fake_windows[shop][2], int(r.integers(1, 11)), device, city,
                          u.app, scenario, inc)
                t += timedelta(seconds=int(r.integers(10, 90)))
            t += timedelta(minutes=int(r.integers(1, 6)))
            for _ in range(int(r.integers(1, 3))):               # ... then empty it
                amount = (self._amount(2500 * u.mult, 0.5, round_to=100, low=500) if small
                          else self._amount(20000 * u.mult, 0.6, round_to=100, low=5000))
                self._add(t, u, r.choice(mules), "person", "p2p", amount, device, city, u.app, scenario, inc)
                t += timedelta(minutes=int(r.integers(1, 5)))

        elif scenario == "fake_merchant":
            # the victim pays a fake shop that is "open" that day (or the one whose window is closest)
            shops = list(self.fake_windows)
            gap = [0 if w[0] <= day <= w[1] else min(abs(day - w[0]), abs(day - w[1])) for w in self.fake_windows.values()]
            nearest = [s for s, g in zip(shops, gap) if g == min(gap)]
            shop = nearest[int(r.integers(len(nearest)))]
            cat = self.fake_windows[shop][2]
            price = int(r.choice([999, 1499, 1999, 2499, 3999, 4999, 7999, 9999, 14999]))
            self._add(self._ts(day, int(r.choice(24, p=HOURS["shopping"]))), u, shop, "merchant",
                      cat, price, self._device_on(u, day), u.city, u.app, scenario, inc)

        n = len(self.rows) - start_n
        self.incidents.append({"incident_id": inc, "scenario": scenario, "victim": u.user_id, "transactions": n})
        return n

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, pd.DataFrame | dict]:
        cfg, r = self.cfg, self.rng
        merchants = self._make_merchants()
        users = self._make_users()
        for u in users:
            self._simulate_user(u)
        n_normal = len(self.rows)

        # mules: fresh accounts, plus (v2) real, years-old accounts that their owners rent out to fraudsters;
        # those keep receiving normal payments from friends, so "new payee account" can't flag them
        n_rented = int(round(cfg.n_mules * cfg.p_rented_mule))
        mules = ([self._vpa(500000 + i) for i in range(cfg.n_mules - n_rented)]
                 + [users[j].vpa for j in r.choice(len(users), size=n_rented, replace=False)])
        # Phase 4: after the drift day, fraudsters switch to fresh mule accounts (the old ones got flagged)
        new_mules = mules
        if cfg.drift_day is not None and cfg.drift_new_mules:
            new_mules = ([self._vpa(700000 + i) for i in range(cfg.n_mules - n_rented)]
                         + [users[j].vpa for j in r.choice(len(users), size=n_rented, replace=False)])
        target = round(cfg.fraud_rate * n_normal / (1 - cfg.fraud_rate))
        victims = r.permutation(len(users))
        fraud, k = 0, 0
        while fraud < target:
            day = int(r.integers(cfg.warmup_days, cfg.days))
            mix = cfg.drift_scenario_mix if self._drifted(day) else cfg.scenario_mix
            scenarios, weights = list(mix), np.array(list(mix.values()), dtype=float)
            fraud += self._incident(scenarios[r.choice(len(scenarios), p=weights / weights.sum())],
                                    users[victims[k % len(victims)]], new_mules if self._drifted(day) else mules, day)
            k += 1
        if new_mules is not mules:
            mules = mules + [m for m in new_mules if m not in mules]

        tx = pd.DataFrame(self.rows, columns=["ts", "payer_id", "payer_vpa", "payee_vpa", "payee_kind", "category",
                                              "amount", "device_id", "city", "app", "is_fraud", "fraud_type",
                                              "incident_id"])
        tx = tx.sort_values("ts", kind="stable").reset_index(drop=True)
        tx.insert(0, "txn_id", [f"T{i:08d}" for i in range(len(tx))])
        users_df = pd.DataFrame([(u.user_id, u.vpa, u.city, u.band, u.app, u.device) for u in users],
                                columns=["user_id", "vpa", "home_city", "income_band", "usual_app", "first_device"])
        truth = {"mules": mules, "fake_merchants": list(self.fake_windows), "incidents": self.incidents}
        return {"transactions": tx, "users": users_df, "merchants": merchants, "truth": truth}


def save(result: dict, out: Path, cfg: SimConfig) -> None:
    """Compressed CSV: portable (Excel, pandas, any language) and small (~1/8 of plain CSV)."""
    out.mkdir(parents=True, exist_ok=True)
    result["transactions"].to_csv(out / "transactions.csv.gz", index=False)
    result["users"].to_csv(out / "users.csv.gz", index=False)
    result["merchants"].to_csv(out / "merchants.csv.gz", index=False)
    # ground truth for evaluation/analysis only: NEVER use as model features
    (out / "truth.json").write_text(json.dumps({**result["truth"], "config": {
        k: (str(v) if not isinstance(v, (int, float, dict)) else v) for k, v in vars(cfg).items()}}, indent=1))


def load_transactions(folder: str | Path) -> pd.DataFrame:
    tx = pd.read_csv(Path(folder) / "transactions.csv.gz", parse_dates=["ts"],
                     dtype={"fraud_type": "string"}, keep_default_na=False)
    tx["fraud_type"] = tx["fraud_type"].astype(str)
    return tx


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a synthetic UPI transaction dataset.")
    ap.add_argument("--users", type=int, default=SimConfig.n_users)
    ap.add_argument("--days", type=int, default=SimConfig.days)
    ap.add_argument("--seed", type=int, default=SimConfig.seed)
    ap.add_argument("--fraud-rate", type=float, default=SimConfig.fraud_rate)
    ap.add_argument("--drift-day", type=int, default=None, help="Phase 4: day fraudsters change tactics")
    ap.add_argument("--festival-day", type=int, default=None, help="Phase 4: first day of a festive shopping week")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    cfg = SimConfig(n_users=a.users, days=a.days, seed=a.seed, fraud_rate=a.fraud_rate, drift_day=a.drift_day,
                    festival_start=a.festival_day)
    result = Simulator(cfg).run()
    save(result, Path(a.out), cfg)
    tx = result["transactions"]
    print(f"{len(tx):,} transactions, {tx.is_fraud.sum():,} fraud ({tx.is_fraud.mean():.2%}), "
          f"{len(result['truth']['incidents'])} incidents -> {a.out}/")


if __name__ == "__main__":
    main()
