"""Build data/shop.db: a small, made-up outdoor-gear shop ("Larkspur Outfitters").

Everything here is synthetic and generated from a fixed seed, so the database
is byte-for-byte reproducible and the gold answers in eval/ stay valid.

Run:  python3 data/build_db.py
"""
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB_PATH = Path(__file__).parent / "shop.db"
SEED = 20261223

PRODUCTS = [
    # name, category, price
    ("Alpenglow 2-Person Tent", "Tents", 329), ("Alpenglow 4-Person Tent", "Tents", 479),
    ("Stormline Solo Tent", "Tents", 259), ("Basecamp 6 Family Tent", "Tents", 549),
    ("Featherlite UL1 Tent", "Tents", 399),
    ("Nightfall 20F Down Bag", "Sleeping Bags", 289), ("Nightfall 0F Down Bag", "Sleeping Bags", 389),
    ("Meadow 40F Synthetic Bag", "Sleeping Bags", 99), ("Drift 30F Synthetic Bag", "Sleeping Bags", 139),
    ("Cocoon Liner", "Sleeping Bags", 39),
    ("Ridgeline 65L Pack", "Backpacks", 279), ("Ridgeline 45L Pack", "Backpacks", 229),
    ("Daybreak 22L Daypack", "Backpacks", 89), ("Switchback 30L Pack", "Backpacks", 149),
    ("Summit 80L Expedition Pack", "Backpacks", 369),
    ("Granite Mid Hiking Boot", "Footwear", 189), ("Granite Low Hiking Shoe", "Footwear", 149),
    ("Creekside Sandal", "Footwear", 69), ("Tundra Insulated Boot", "Footwear", 219),
    ("Trailrunner X Shoe", "Footwear", 129),
    ("Summit Down Jacket", "Jackets", 249), ("Squall Rain Jacket", "Jackets", 159),
    ("Windbreak Shell", "Jackets", 99), ("Ember Fleece", "Jackets", 79), ("Glacier Parka", "Jackets", 349),
    ("Kestrel Canister Stove", "Cookware", 59), ("Kestrel Cook Set", "Cookware", 49),
    ("Titanium Mug", "Cookware", 24), ("Camp Kettle", "Cookware", 34), ("Spork Trio", "Cookware", 9),
    ("Beacon 400 Headlamp", "Lighting", 44), ("Beacon 200 Headlamp", "Lighting", 29),
    ("Lumen Camp Lantern", "Lighting", 39), ("Firefly String Lights", "Lighting", 24),
    ("Trekking Poles Pair", "Accessories", 79), ("Dry Bag 20L", "Accessories", 22),
    ("Water Filter Pro", "Accessories", 54), ("First Aid Kit", "Accessories", 29),
    ("Paracord 50ft", "Accessories", 12), ("Repair Tape", "Accessories", 8),
]

FIRST = ["Asha", "Ben", "Carla", "Dev", "Elena", "Farid", "Grace", "Hiro", "Imani", "Jonas", "Keiko", "Liam",
         "Maya", "Noor", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tara", "Uma", "Victor", "Wen", "Ximena",
         "Yusuf", "Zoe", "Anders", "Bianca", "Chidi", "Dalia"]
LAST = ["Abbott", "Banerjee", "Castillo", "Dubois", "Eriksen", "Fofanah", "Garcia", "Haddad", "Ito", "Jensen",
        "Kaur", "Lindqvist", "Mbeki", "Nakamura", "Okafor", "Petrov", "Quispe", "Rahman", "Silva", "Tanaka",
        "Usman", "Vargas", "Walker", "Xu", "Yilmaz", "Zamora"]
PLACES = [("Boulder", "Colorado"), ("Denver", "Colorado"), ("Fort Collins", "Colorado"),
          ("Salt Lake City", "Utah"), ("Moab", "Utah"), ("Seattle", "Washington"), ("Spokane", "Washington"),
          ("Portland", "Oregon"), ("Bend", "Oregon"), ("Boise", "Idaho"), ("Missoula", "Montana"),
          ("Bozeman", "Montana"), ("Flagstaff", "Arizona"), ("Santa Fe", "New Mexico"),
          ("Sacramento", "California"), ("San Diego", "California"), ("Jackson", "Wyoming")]
PLACE_WEIGHTS = [9, 12, 5, 8, 2, 9, 3, 8, 3, 4, 2, 3, 3, 2, 5, 5, 1]
RETURN_REASONS = ["wrong size", "defective", "changed mind", "arrived late", "not as described"]
# Chance that a delivered line is returned, and the usual reasons, vary by category.
RETURN_RATE = {"Footwear": 0.13, "Jackets": 0.10, "Tents": 0.06, "Sleeping Bags": 0.05, "Backpacks": 0.05,
               "Lighting": 0.05, "Cookware": 0.02, "Accessories": 0.02}
REASON_WEIGHTS = {"Footwear": [55, 8, 20, 7, 10], "Jackets": [45, 8, 25, 7, 15]}
DEFAULT_REASON_WEIGHTS = [5, 35, 25, 15, 20]

START, END = date(2025, 1, 1), date(2026, 11, 30)
MONTH_WEIGHT = {1: 0.6, 2: 0.6, 3: 0.8, 4: 1.0, 5: 1.3, 6: 1.6, 7: 1.7, 8: 1.5, 9: 1.1, 10: 0.9, 11: 1.2, 12: 1.4}

SCHEMA = """
CREATE TABLE customers (
    customer_id   INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL,
    city          TEXT NOT NULL,
    state         TEXT NOT NULL,          -- full US state name, e.g. 'Colorado'
    signup_date   TEXT NOT NULL,          -- 'YYYY-MM-DD'
    loyalty_tier  TEXT NOT NULL           -- 'Basic', 'Silver' or 'Gold'
);
CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    category      TEXT NOT NULL,          -- Tents, Sleeping Bags, Backpacks, Footwear, Jackets, Cookware, Lighting, Accessories
    price         REAL NOT NULL,          -- selling price in USD
    cost          REAL NOT NULL,          -- what the shop pays its supplier, USD
    stock         INTEGER NOT NULL        -- units in the warehouse now
);
CREATE TABLE orders (
    order_id        INTEGER PRIMARY KEY,
    customer_id     INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date      TEXT NOT NULL,        -- 'YYYY-MM-DD'
    status          TEXT NOT NULL,        -- 'delivered', 'shipped', 'processing' or 'cancelled'
    shipping_method TEXT NOT NULL,        -- 'standard', 'express' or 'pickup'
    total           REAL NOT NULL         -- order value in USD (sum of its order_items)
);
CREATE TABLE order_items (
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    REAL NOT NULL,
    PRIMARY KEY (order_id, product_id)
);
CREATE TABLE returns (
    return_id     INTEGER PRIMARY KEY,
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    return_date   TEXT NOT NULL,          -- 'YYYY-MM-DD'
    reason        TEXT NOT NULL,          -- 'wrong size', 'defective', 'changed mind', 'arrived late', 'not as described'
    refund_amount REAL NOT NULL           -- USD refunded for this returned line
);
"""


def build(db_path: Path = DB_PATH) -> dict:
    rng = random.Random(SEED)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)

    # products
    products = []
    for pid, (name, cat, price) in enumerate(PRODUCTS, start=1):
        cost = round(price * rng.uniform(0.42, 0.62), 2)
        stock = rng.choice([0, 3, 6, 8]) if rng.random() < 0.2 else rng.randint(12, 140)
        products.append((pid, name, cat, float(price), cost, stock))
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?,?)", products)

    # customers
    n_customers = 600   # must stay below len(FIRST) * len(LAST) = 780 unique names
    customers, used = [], set()
    for cid in range(1, n_customers + 1):
        while True:
            name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if name not in used:
                used.add(name)
                break
        city, state = rng.choices(PLACES, weights=PLACE_WEIGHTS)[0]
        signup = START - timedelta(days=rng.randint(0, 500)) if rng.random() < 0.45 else \
            START + timedelta(days=rng.randint(0, (END - START).days - 30))
        email = name.lower().replace(" ", ".") + "@example.com"
        customers.append([cid, name, email, city, state, signup.isoformat(), "Basic"])

    # orders: a few customers buy far more often than the rest
    appetite = [min(rng.paretovariate(1.6), 6.0) for _ in customers]   # capped, so no single customer dominates
    days = [START + timedelta(days=i) for i in range((END - START).days + 1)]
    day_w = [MONTH_WEIGHT[d.month] * (1.15 if d.year == 2026 else 1.0) for d in days]
    by_cat_weight = [3 if p[2] in ("Accessories", "Cookware", "Lighting") else 2 for p in products]
    orders, items, returns = [], [], []
    spend_2026 = {c[0]: 0.0 for c in customers}
    rid = 0
    for oid in range(1, 4001):
        while True:
            c = rng.choices(customers, weights=appetite)[0]
            d = rng.choices(days, weights=day_w)[0]
            if d.isoformat() >= c[5]:
                break
        age = (END - d).days
        if rng.random() < 0.05:
            status = "cancelled"
        elif age <= 2:
            status = "processing"
        elif age <= 6:
            status = "shipped"
        else:
            status = "delivered"
        method = rng.choices(["standard", "express", "pickup"], weights=[68, 22, 10])[0]
        chosen = set()
        for _ in range(rng.choices([1, 2, 3, 4], weights=[45, 30, 17, 8])[0]):
            chosen.add(rng.choices(products, weights=by_cat_weight)[0])
        total = 0.0
        for p in sorted(chosen):
            qty = rng.choices([1, 2, 3], weights=[78, 17, 5])[0]
            items.append((oid, p[0], qty, p[3]))
            total += qty * p[3]
            if status == "delivered" and rng.random() < RETURN_RATE[p[2]]:
                rid += 1
                reason = rng.choices(RETURN_REASONS, weights=REASON_WEIGHTS.get(p[2], DEFAULT_REASON_WEIGHTS))[0]
                rdate = min(d + timedelta(days=rng.randint(6, 34)), END)
                returns.append((rid, oid, p[0], rdate.isoformat(), reason, round(qty * p[3], 2)))
        orders.append((oid, c[0], d.isoformat(), status, method, round(total, 2)))
        if status != "cancelled" and d.year == 2026:
            spend_2026[c[0]] += total

    # loyalty tier follows the handbook rule: Silver from $500, Gold from $1,500 spent in the calendar year
    for c in customers:
        s = spend_2026[c[0]]
        c[6] = "Gold" if s >= 1500 else "Silver" if s >= 500 else "Basic"

    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?)", customers)
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)
    con.executemany("INSERT INTO returns VALUES (?,?,?,?,?,?)", returns)
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("customers", "products", "orders", "order_items", "returns")}
    con.close()
    return counts


if __name__ == "__main__":
    print(f"built {DB_PATH}")
    for table, n in build().items():
        print(f"  {table:12s} {n:6d} rows")
