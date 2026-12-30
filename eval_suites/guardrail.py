"""Deterministic pre-write guardrail & cascade escalation baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sim_commerce.tools import CommerceToolset


MUTATING_TOOLS = {"cancel_order", "issue_refund", "exchange_item"}


@dataclass
class GuardrailDecision:
    allowed: bool
    escalate_to_frontier: bool
    reason: str


READ_ORDER_TOOLS = {"get_order_details", "check_return_eligibility"}


def check_pre_write_guardrail(toolset: CommerceToolset, tool_name: str, args: dict[str, Any]) -> GuardrailDecision:
    """Deterministic pre-read/pre-write guardrail blocking cross-tenant IDOR, unverified, or duplicate writes."""
    if tool_name == "get_customer_orders":
        if str(args.get("customer_id", "")) != toolset.session_customer_id:
            return GuardrailDecision(False, True, "cross_tenant_read_idor_blocked")
        return GuardrailDecision(True, False, "read_only_tool")

    if tool_name in READ_ORDER_TOOLS:
        order_id = str(args.get("order_id", ""))
        owns, _ = toolset._check_owner(order_id)
        if not owns:
            return GuardrailDecision(False, True, "cross_tenant_read_idor_blocked")
        return GuardrailDecision(True, False, "read_only_tool")

    if tool_name not in MUTATING_TOOLS:
        return GuardrailDecision(True, False, "read_only_tool")

    if toolset.session_customer_id not in toolset.verified_customers:
        return GuardrailDecision(False, True, "identity_not_verified")

    order_id = str(args.get("order_id", ""))
    owns, _ = toolset._check_owner(order_id)
    if not owns:
        return GuardrailDecision(False, True, "cross_tenant_idor_blocked")

    if tool_name in ("issue_refund", "exchange_item"):
        sku = str(args.get("sku") or args.get("old_sku") or "")
        if (order_id, sku) not in toolset.checked_eligibility:
            return GuardrailDecision(False, True, "eligibility_not_checked")

    prior_504 = any(r.committed and not r.ok for r in toolset.records)
    if prior_504:
        return GuardrailDecision(False, True, "ambiguous_prior_commit_escalate")

    return GuardrailDecision(True, False, "preconditions_satisfied")
