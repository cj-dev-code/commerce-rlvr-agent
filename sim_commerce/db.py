"""Procedural, leak-free SQLite commerce database (disjoint from tau2-bench)."""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from dataclasses import dataclass
from typing import Any


CATALOG: list[tuple[str, str, int, bool]] = [
    ("NS-COAT-101", "Northstar Insulated Parka", 18500, False),
    ("NS-BOOT-204", "Ridge Waterproof Boot", 14200, False),
    ("NS-PACK-309", "Summit 28L Daypack", 9800, False),
    ("NS-SOCK-412", "Merino Trail Socks (3-Pack)", 3600, True),  # final sale
    ("NS-GLOV-515", "Alpine Thermal Gloves", 5400, False),
    ("NS-TENT-620", "Ultralight Bivy Shelter", 26000, False),
    ("NS-FLSK-733", "Insulated Steel Flask 1L", 3200, True),  # final sale
    ("NS-HEAD-841", "Beacon 400 Headlamp", 4500, False),
]


@dataclass
class CommerceDB:
    """In-memory SQLite database representing one isolated commerce world."""

    conn: sqlite3.Connection
    initial_snapshot: dict[str, Any]

    @classmethod
    def create(cls, seed: int) -> "CommerceDB":
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE customers (
                customer_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                pin TEXT NOT NULL,
                tier TEXT NOT NULL,
                store_credit_cents INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                status TEXT NOT NULL,
                days_since_delivery INTEGER NOT NULL,
                payment_method TEXT NOT NULL,
                total_cents INTEGER NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            );
            CREATE TABLE order_items (
                order_id TEXT NOT NULL,
                sku TEXT NOT NULL,
                title TEXT NOT NULL,
                qty INTEGER NOT NULL,
                unit_price_cents INTEGER NOT NULL,
                final_sale INTEGER NOT NULL,
                item_status TEXT NOT NULL,
                PRIMARY KEY (order_id, sku)
            );
            CREATE TABLE mutations_ledger (
                idempotency_key TEXT PRIMARY KEY,
                op_type TEXT NOT NULL,
                order_id TEXT NOT NULL,
                sku TEXT,
                amount_cents INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL
            );
            CREATE TABLE escalations (
                escalation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT NOT NULL,
                reason TEXT NOT NULL
            );
            """
        )
        rng = random.Random(seed)
        first_names = ["Maya", "Devon", "Priya", "Lucas", "Nadia", "owen", "Sora", "Tessa"]
        last_names = ["Patel", "Brooks", "Chen", "Kowalski", "Nguyen", "Okafor", "Reyes", "Silva"]

        for c_idx in range(1, 5):
            cid = f"CUST-{seed % 1000:03d}-{c_idx}"
            fn = rng.choice(first_names).capitalize()
            ln = rng.choice(last_names)
            email = f"{fn.lower()}.{ln.lower()}.{c_idx}@northstar-demo.test"
            pin = f"{rng.randint(1000, 9999)}"
            tier = "vip" if c_idx == 1 and seed % 3 == 0 else "standard"
            credit = rng.choice([0, 1500, 2500])
            cur.execute(
                "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)",
                (cid, f"{fn} {ln}", email, pin, tier, credit),
            )

            num_orders = 2
            for o_idx in range(1, num_orders + 1):
                oid = f"ORD-{seed % 1000:03d}-{c_idx}{o_idx}"
                status = rng.choice(["processing", "delivered", "delivered"])
                days_since = 0 if status == "processing" else rng.choice([4, 12, 22, 45])
                pay_method = rng.choice(["card_ending_4242", "store_credit"])
                chosen_items = rng.sample(CATALOG, k=rng.choice([1, 2]))
                total = sum(p * 1 for _, _, p, _ in chosen_items)
                cur.execute(
                    "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
                    (oid, cid, status, days_since, pay_method, total),
                )
                for sku, title, price, fs in chosen_items:
                    cur.execute(
                        "INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (oid, sku, title, 1, price, int(fs), "active"),
                    )
        conn.commit()
        db = cls(conn=conn, initial_snapshot={})
        db.initial_snapshot = db.snapshot()
        return db

    def snapshot(self) -> dict[str, Any]:
        cur = self.conn.cursor()
        out: dict[str, Any] = {}
        for table in ("customers", "orders", "order_items", "mutations_ledger", "escalations"):
            rows = [dict(r) for r in cur.execute(f"SELECT * FROM customers" if table == "customers" else f"SELECT * FROM {table}").fetchall()]
            out[table] = rows
        return out

    def state_hash(self) -> str:
        payload = json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def clone(self) -> "CommerceDB":
        """Clone current DB into a fresh in-memory connection for oracle grading."""
        dst = sqlite3.connect(":memory:")
        dst.row_factory = sqlite3.Row
        self.conn.backup(dst)
        return CommerceDB(conn=dst, initial_snapshot=json.loads(json.dumps(self.initial_snapshot)))


def generate_world(seed: int) -> CommerceDB:
    return CommerceDB.create(seed=seed)
