"""Generate a synthetic e-commerce dataset and store it in a SQLite database.

Run:  python generate_data.py
Creates: data/retail.db  (tables: customers, products, orders, order_items)
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DB_PATH = Path(__file__).parent / "data" / "retail.db"
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-30")

CITIES = ["Hyderabad", "Bengaluru", "Chennai", "Mumbai", "Delhi", "Pune", "Guntur", "Vijayawada", "Kolkata", "Ahmedabad"]
CATEGORIES = {
    "Electronics": (1500, 45000),
    "Fashion": (400, 4000),
    "Home & Kitchen": (300, 9000),
    "Books": (150, 900),
    "Beauty": (200, 2500),
    "Sports": (350, 6000),
}
FIRST = ["Aarav", "Vivaan", "Aditya", "Sai", "Arjun", "Karthik", "Rohan", "Ananya", "Diya", "Isha",
         "Meera", "Priya", "Sneha", "Kavya", "Lakshmi", "Rahul", "Varun", "Neha", "Pooja", "Harsha"]
LAST = ["Reddy", "Sharma", "Rao", "Naidu", "Kumar", "Patel", "Iyer", "Gupta", "Singh", "Verma"]


def build_customers(rng, n=1200):
    signup = START - pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "name": [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(n)],
        "city": rng.choice(CITIES, n, p=[.17, .17, .11, .13, .12, .08, .06, .05, .06, .05]),
        "signup_date": signup.strftime("%Y-%m-%d"),
    })


def build_products(rng, per_category=12):
    rows, pid = [], 1
    adjectives = ["Classic", "Premium", "Smart", "Eco", "Pro", "Lite", "Ultra", "Essential"]
    for cat, (lo, hi) in CATEGORIES.items():
        for i in range(per_category):
            price = round(float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), -1)
            rows.append((pid, f"{rng.choice(adjectives)} {cat.split()[0]} {i + 1}", cat,
                         price, round(price * rng.uniform(0.55, 0.8), 2)))
            pid += 1
    return pd.DataFrame(rows, columns=["product_id", "product_name", "category", "price", "cost"])


def build_orders(rng, customers, products, n_orders=14000):
    days = pd.date_range(START, END)
    # Seasonality (festive Oct-Nov peak) + gentle growth over time
    month_weight = days.month.map({1: .9, 2: .85, 3: .95, 4: .9, 5: .95, 6: .9, 7: 1.0,
                                   8: 1.05, 9: 1.1, 10: 1.6, 11: 1.7, 12: 1.3}).to_numpy()
    trend = np.linspace(1.0, 1.5, len(days))
    weights = month_weight * trend
    weights = weights / weights.sum()

    order_dates = rng.choice(days, n_orders, p=weights)
    # A subset of customers are "loyal" and order more often
    cust_w = rng.gamma(shape=1.2, scale=1.0, size=len(customers))
    cust_w = cust_w / cust_w.sum()
    cust_ids = rng.choice(customers["customer_id"], n_orders, p=cust_w)

    orders = pd.DataFrame({
        "order_id": np.arange(1, n_orders + 1),
        "customer_id": cust_ids,
        "order_date": pd.to_datetime(order_dates).strftime("%Y-%m-%d"),
        "payment_method": rng.choice(["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Net Banking"],
                                     n_orders, p=[.45, .2, .15, .12, .08]),
    }).sort_values("order_date").reset_index(drop=True)
    orders["order_id"] = np.arange(1, n_orders + 1)

    items, item_id = [], 1
    cat_pop = products["category"].map({"Electronics": .15, "Fashion": .27, "Home & Kitchen": .2,
                                        "Books": .15, "Beauty": .13, "Sports": .10}).to_numpy()
    cat_counts = products["category"].value_counts()
    p = cat_pop / products["category"].map(cat_counts).to_numpy()
    p = p / p.sum()
    for oid in orders["order_id"]:
        for pid in rng.choice(products["product_id"], size=rng.choice([1, 2, 3, 4], p=[.55, .25, .14, .06]),
                              replace=False, p=p):
            items.append((item_id, oid, int(pid), int(rng.choice([1, 2, 3], p=[.8, .15, .05]))))
            item_id += 1
    order_items = pd.DataFrame(items, columns=["item_id", "order_id", "product_id", "quantity"])
    return orders, order_items


def main():
    rng = np.random.default_rng(SEED)
    customers = build_customers(rng)
    products = build_products(rng)
    orders, order_items = build_orders(rng, customers, products)

    DB_PATH.parent.mkdir(exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    with sqlite3.connect(DB_PATH) as con:
        customers.to_sql("customers", con, index=False)
        products.to_sql("products", con, index=False)
        orders.to_sql("orders", con, index=False)
        order_items.to_sql("order_items", con, index=False)
        con.execute("CREATE INDEX idx_orders_date ON orders(order_date)")
        con.execute("CREATE INDEX idx_items_order ON order_items(order_id)")
    print(f"Database created at {DB_PATH}")
    print(f"customers={len(customers)} products={len(products)} orders={len(orders)} items={len(order_items)}")


if __name__ == "__main__":
    main()
