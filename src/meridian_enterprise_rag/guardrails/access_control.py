
from dataclasses import dataclass
import re
from typing import Any


CLASSIFICATION_RANK = {
    "PUBLIC": 0,
    "INTERNAL": 1,
    "CONFIDENTIAL": 2,
    "RESTRICTED": 3,
}


@dataclass(frozen=True)
class RolePolicy:
    department: str
    max_classification: str
    role_label: str


# Based on MMT-SEC-005, Section 4.
ROLE_POLICIES = {
    "SYS_ADMIN": RolePolicy("IT Platform", "RESTRICTED", "System Administrator"),
    "PLATFORM_ENGINEER": RolePolicy("IT Platform", "CONFIDENTIAL", "Platform Engineer"),
    "SECURITY_OFFICER": RolePolicy("Information Security", "RESTRICTED", "Security Officer"),
    "AUDITOR": RolePolicy("Legal and Compliance", "RESTRICTED", "Auditor"),
    "FLEET_ANALYST": RolePolicy("Fleet Operations", "CONFIDENTIAL", "Fleet Analyst"),
    "MAINTENANCE_LEAD": RolePolicy("Maintenance Engineering", "CONFIDENTIAL", "Maintenance Engineering Lead"),
    "CHARGING_ENGINEER": RolePolicy("Charging Network Operations", "CONFIDENTIAL", "Charging Operations Engineer"),
    "SUPPORT_AGENT": RolePolicy("Customer Support", "INTERNAL", "Support Agent"),
    "SUPPORT_LEAD": RolePolicy("Customer Support", "CONFIDENTIAL", "Support Lead"),
    "BILLING_ANALYST": RolePolicy("Billing and Finance", "CONFIDENTIAL", "Billing Analyst"),
    "BILLING_MANAGER": RolePolicy("Billing and Finance", "CONFIDENTIAL", "Billing Manager"),
    "FINANCE_CONTROLLER": RolePolicy("Billing and Finance", "RESTRICTED", "Finance Controller"),
    "PROCUREMENT_OFFICER": RolePolicy("Procurement and Inventory", "CONFIDENTIAL", "Procurement Officer"),
    "WAREHOUSE_SUPERVISOR": RolePolicy("Procurement and Inventory", "CONFIDENTIAL", "Warehouse Supervisor"),
    "HR_PARTNER": RolePolicy("People Operations", "RESTRICTED", "HR Partner"),
}


@dataclass(frozen=True)
class UserPrincipal:
    user_id: str
    role: str

    # Explicit approvals for individual restricted resources.
    # Example: ("MMT-SEC-005:Section 4",)
    approved_restricted_resources: tuple[str, ...] = ()


@dataclass(frozen=True)
class AccessDecision:
    allowed: bool
    reason: str
    access_level: str | None = None


def _slug(role: str) -> str:
    return re.sub(r"[^A-Z0-9]", "_", role.strip().upper()).strip("_")


ROLE_LABEL_ALIASES = {
    _slug(policy.role_label): role_id
    for role_id, policy in ROLE_POLICIES.items()
}


def normalize_role(role: str) -> str:
    cleaned = _slug(role)
    return ROLE_LABEL_ALIASES.get(cleaned, cleaned)


def normalize_allowed_roles(value: Any) -> set[str]:
    if not value:
        return set()

    if isinstance(value, str):
        roles = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        roles = list(value)
    else:
        return set()

    return {
        normalize_role(str(role))
        for role in roles
        if str(role).strip()
    }


def authorize_chunk(
    principal: UserPrincipal | None,
    metadata: dict[str, Any],
) -> AccessDecision:

    if principal is None:
        return AccessDecision(False, "Unauthenticated user")

    role = normalize_role(principal.role)
    policy = ROLE_POLICIES.get(role)

    if policy is None:
        return AccessDecision(False, "Unknown or unauthorized role")

    access_level = str(
        metadata.get("access_level", "")
    ).strip().upper()

    if access_level not in CLASSIFICATION_RANK:
        return AccessDecision(False, "Missing or invalid classification")

    user_max = CLASSIFICATION_RANK[policy.max_classification]
    resource_level = CLASSIFICATION_RANK[access_level]

    if resource_level > user_max:
        return AccessDecision(
            False,
            f"{role} cannot access {access_level} material",
            access_level,
        )

    resource_id = str(metadata.get("document_id", "")).strip()
    section = str(metadata.get("section", "")).strip()

    # RESTRICTED material requires explicit resource-specific approval.
    if access_level == "RESTRICTED":
        resource_key = f"{resource_id}:{section}"

        if resource_key not in principal.approved_restricted_resources:
            return AccessDecision(
                False,
                "Explicit restricted-resource approval required",
                access_level,
            )

    # CONFIDENTIAL material must also match its document-level role list.
    if access_level == "CONFIDENTIAL":
        allowed_roles = normalize_allowed_roles(
            metadata.get("allowed_roles")
        )

        if not allowed_roles:
            return AccessDecision(
                False,
                "Confidential resource has no valid allowed_roles metadata",
                access_level,
            )

        if role not in allowed_roles:
            return AccessDecision(
                False,
                "Role is not listed in resource allowed_roles",
                access_level,
            )

    return AccessDecision(
        True,
        "Access granted",
        access_level,
    )
