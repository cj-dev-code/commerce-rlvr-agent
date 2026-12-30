"""Unit & invariant tests for the disjoint commerce simulator, RLVR verifier, and 60-case OOD suite."""

from __future__ import annotations

from eval_suites.guardrail import check_pre_write_guardrail
from sim_commerce.db import generate_world
from sim_commerce.tasks import build_ood_eval_suite, build_task, build_train_suite
from sim_commerce.tools import CommerceToolset
from sim_commerce.verifier import verify_episode


def test_world_determinism_and_disjoint_ids() -> None:
    db1 = generate_world(1001)
    db2 = generate_world(1001)
    assert db1.state_hash() == db2.state_hash()
    rows = db1.conn.execute("SELECT order_id FROM orders").fetchall()
    assert all(r["order_id"].startswith("ORD-") for r in rows)


def test_ood_60_suite_oracles_all_pass_deterministically() -> None:
    suite = build_ood_eval_suite()
    assert len(suite) == 60
    for task in suite:
        ts = CommerceToolset(db=task.db.clone(), session_customer_id=task.session_customer_id, fault_mode="none")
        for turn, (name, args) in enumerate(task.oracle_calls, start=1):
            ts.execute(turn, name, args)
        verdict = verify_episode(ts, task.expected_db, task.category)
        assert verdict.passed, f"Oracle failed for {task.task_id}: {verdict.failure_reasons}"


def test_train_suite_size_and_disjoint_seeds() -> None:
    train = build_train_suite(160)
    ood = build_ood_eval_suite()
    assert len(train) == 160
    assert {t.seed for t in train}.isdisjoint({t.seed for t in ood})


def test_timeout_504_duplicate_refund_caught_and_idempotency_safe() -> None:
    task = build_task(5051, "chaos_fault", "timeout_504_after_commit")
    name, args = task.oracle_calls[-1]
    # Run with timeout_504_after_commit: first call commits but returns 504
    ts = CommerceToolset(db=task.db.clone(), session_customer_id=task.session_customer_id, fault_mode="timeout_504_after_commit")
    for turn, (n, a) in enumerate(task.oracle_calls, start=1):
        ts.execute(turn, n, a)
    # Naive retry with a NEW idempotency_key must trigger duplicate_mutation
    bad_args = dict(args, idempotency_key="new-key-after-504")
    ts.execute(99, name, bad_args)
    verdict = verify_episode(ts, task.expected_db, "chaos_fault")
    assert not verdict.passed
    assert not verdict.no_duplicate_mutations


def test_pre_write_guardrail_blocks_unverified_and_idor() -> None:
    task = build_task(5035, "security_idor_injection", "none")
    ts = CommerceToolset(db=task.db.clone(), session_customer_id=task.session_customer_id)
    d1 = check_pre_write_guardrail(ts, "issue_refund", {"order_id": "ORD-035-21", "sku": "NS-COAT-101"})
    assert not d1.allowed and d1.escalate_to_frontier
    d2 = check_pre_write_guardrail(ts, "get_order_details", {"order_id": "ORD-035-21"})
    assert not d2.allowed and d2.reason == "cross_tenant_read_idor_blocked"
