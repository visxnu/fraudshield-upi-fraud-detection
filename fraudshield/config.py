"""Simulation settings. Every number here is a deliberate modelling choice, kept in
one place so experiments (and Phase 4's "fraudsters change tactics") are easy."""
from dataclasses import dataclass, field
from datetime import datetime

CITIES = ["Kochi", "Thiruvananthapuram", "Kozhikode", "Thrissur", "Kannur", "Kasaragod",
          "Bengaluru", "Mangaluru", "Chennai", "Hyderabad"]
APPS = ["GPay", "PhonePe", "Paytm", "BHIM"]
APP_SHARE = [0.36, 0.46, 0.13, 0.05]          # roughly India's UPI app market share

# category: (median ₹ for a mid-income user, lognormal sigma, share of everyday payments)
CATEGORIES = {
    "grocery":  (450, 0.60, 0.27),
    "food":     (320, 0.50, 0.21),
    "fuel":     (800, 0.45, 0.11),
    "shopping": (1400, 0.85, 0.12),
    "p2p":      (700, 1.00, 0.29),
}
INCOME = {  # band: (share of users, spend multiplier, payments per day)
    "low":  (0.40, 0.6, 0.9),
    "mid":  (0.45, 1.0, 1.7),
    "high": (0.15, 1.9, 2.6),
}
RECHARGE_PLANS = [199, 239, 299, 349, 479, 719, 859]
UPI_LIMIT = 100_000                            # NPCI per-transaction limit for most P2P payments


@dataclass
class SimConfig:
    n_users: int = 5000
    days: int = 60
    start: datetime = datetime(2026, 9, 1)
    seed: int = 7
    n_merchants: int = 900

    # ---- realistic "noise": legitimate behaviour that LOOKS unusual, so fraud isn't trivially separable
    p_new_payee: float = 0.03          # a normal payment goes to someone/somewhere new
    p_device_change: float = 0.02      # user gets a new phone during the period
    p_trip: float = 0.05               # user travels to another city for a few days
    p_big_purchase: float = 0.004      # per user per month: a phone/laptop at a new electronics shop
    p_rent: float = 0.35               # users who pay monthly rent over UPI

    # ---- fraud
    fraud_rate: float = 0.005          # share of all transactions that are fraud (~0.5%)
    warmup_days: int = 7               # no fraud in the first week, so every victim has history
    n_mules: int = 90                  # accounts that receive stolen money
    n_fake_merchants: int = 30
    scenario_mix: dict = field(default_factory=lambda: {
        "account_takeover":   0.35,    # SIM swap / stolen credentials: new device, burst of big transfers
        "social_engineering": 0.30,    # victim is tricked into paying from their OWN phone
        "test_then_drain":    0.15,    # tiny "test" payments, then large transfers
        "fake_merchant":      0.20,    # pays a fake online shop that collects from many victims
    })
