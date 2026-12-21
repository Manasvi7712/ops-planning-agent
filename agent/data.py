"""Create the synthetic planning database the agent works on."""

import datetime as dt
import sqlite3
from pathlib import Path

import numpy as np

DB_PATH = Path("data/ops.db")
TODAY = dt.date(2026, 12, 1)
HISTORY_DAYS = 365

SCHEMA = """
CREATE TABLE suppliers (supplier_id TEXT PRIMARY KEY, name TEXT COLLATE NOCASE, country TEXT COLLATE NOCASE,
    lead_time_mean_days REAL, lead_time_sd_days REAL, on_time_rate REAL);
CREATE TABLE skus (sku TEXT PRIMARY KEY, description TEXT COLLATE NOCASE, category TEXT COLLATE NOCASE,
    supplier_id TEXT REFERENCES suppliers, unit_cost REAL);
CREATE TABLE inventory (sku TEXT PRIMARY KEY REFERENCES skus, on_hand INTEGER);
CREATE TABLE demand (date TEXT, sku TEXT REFERENCES skus, units INTEGER);
CREATE TABLE purchase_orders (po_id TEXT PRIMARY KEY, sku TEXT REFERENCES skus,
    quantity INTEGER, order_date TEXT, due_date TEXT, status TEXT COLLATE NOCASE);
"""

SUPPLIERS = [
    ("SUP-1", "Northfield Castings", "United States", 9, 1.5, 0.97),
    ("SUP-2", "Pune Precision", "India", 27, 6.0, 0.84),
    ("SUP-3", "Rhein Hydraulik", "Germany", 21, 3.0, 0.93),
    ("SUP-4", "Baja Components", "Mexico", 12, 4.5, 0.88),
]
SKUS = [
    ("SKU-001", "Fuel pump", "Engine", "SUP-1", 84.0, 42, 1500),
    ("SKU-002", "Injector", "Engine", "SUP-2", 61.5, 65, 1300),
    ("SKU-003", "Turbocharger", "Engine", "SUP-2", 412.0, 18, 700),
    ("SKU-004", "Hydraulic valve", "Hydraulics", "SUP-3", 129.0, 25, 420),
    ("SKU-005", "Hydraulic cylinder", "Hydraulics", "SUP-3", 236.0, 14, 520),
    ("SKU-006", "Wiring harness", "Electrical", "SUP-4", 38.0, 80, 700),
    ("SKU-007", "Control module", "Electrical", "SUP-4", 298.0, 22, 640),
    ("SKU-008", "Oil filter", "Service", "SUP-1", 9.5, 150, 2600),
]


def build(path: Path = DB_PATH, seed: int = 11) -> Path:
    """Write a fresh database and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    rng = np.random.default_rng(seed)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO suppliers VALUES (?,?,?,?,?,?)", SUPPLIERS)

    first_day = TODAY - dt.timedelta(days=HISTORY_DAYS)
    po = 1000
    for sku, desc, category, supplier, cost, base, on_hand in SKUS:
        con.execute("INSERT INTO skus VALUES (?,?,?,?,?)", (sku, desc, category, supplier, cost))
        con.execute("INSERT INTO inventory VALUES (?,?)", (sku, on_hand))
        growth = rng.uniform(-0.1, 0.25)
        for i in range(HISTORY_DAYS):
            day = first_day + dt.timedelta(days=i)
            weekday = 0.45 if day.weekday() >= 5 else 1.2
            mean = base * weekday * (1 + growth * i / HISTORY_DAYS)
            units = max(0, round(rng.normal(mean, mean * 0.18)))
            con.execute("INSERT INTO demand VALUES (?,?,?)", (day.isoformat(), sku, units))
        lead = next(s[3] for s in SUPPLIERS if s[0] == supplier)
        for ordered_ago in (150, 90, 45, int(rng.integers(3, 9))):
            po += 1
            ordered = TODAY - dt.timedelta(days=ordered_ago)
            due = ordered + dt.timedelta(days=int(lead))
            late = due < TODAY and rng.random() < 0.15
            status = "open" if due >= TODAY else ("late" if late else "received")
            con.execute("INSERT INTO purchase_orders VALUES (?,?,?,?,?,?)",
                        (f"PO-{po}", sku, int(base * rng.integers(10, 25)),
                         ordered.isoformat(), due.isoformat(), status))
    con.commit()
    con.close()
    return path


if __name__ == "__main__":
    print(f"wrote {build()}")
