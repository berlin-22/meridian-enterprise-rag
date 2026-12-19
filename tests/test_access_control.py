
import unittest

from meridian_enterprise_rag.guardrails.access_control import (
    UserPrincipal,
    authorize_chunk,
)


class TestAccessControl(unittest.TestCase):

    def setUp(self):
        self.internal_chunk = {
            "document_id": "MMT-CSB-004",
            "section": "5",
            "access_level": "INTERNAL",
        }

        self.confidential_chunk = {
            "document_id": "MMT-CSB-004",
            "section": "7",
            "access_level": "CONFIDENTIAL",
            "allowed_roles": "Support Lead, Billing Manager",
        }

        self.restricted_chunk = {
            "document_id": "MMT-SEC-005",
            "section": "4",
            "access_level": "RESTRICTED",
        }

    def test_unauthenticated_user_denied(self):
        result = authorize_chunk(None, self.internal_chunk)
        self.assertFalse(result.allowed)

    def test_support_agent_can_access_internal(self):
        user = UserPrincipal("user-001", "SUPPORT_AGENT")
        result = authorize_chunk(user, self.internal_chunk)
        self.assertTrue(result.allowed)

    def test_support_agent_cannot_access_confidential(self):
        user = UserPrincipal("user-001", "SUPPORT_AGENT")
        result = authorize_chunk(user, self.confidential_chunk)
        self.assertFalse(result.allowed)

    def test_support_lead_can_access_authorized_confidential(self):
        user = UserPrincipal("user-002", "SUPPORT_LEAD")
        result = authorize_chunk(user, self.confidential_chunk)
        self.assertTrue(result.allowed)

    def test_support_lead_cannot_access_unlisted_confidential(self):
        chunk = {
            **self.confidential_chunk,
            "allowed_roles": "Billing Manager",
        }
        user = UserPrincipal("user-002", "SUPPORT_LEAD")
        result = authorize_chunk(user, chunk)
        self.assertFalse(result.allowed)

    def test_restricted_denied_without_explicit_approval(self):
        user = UserPrincipal("user-003", "SYS_ADMIN")
        result = authorize_chunk(user, self.restricted_chunk)
        self.assertFalse(result.allowed)

    def test_restricted_allowed_with_resource_approval(self):
        user = UserPrincipal(
            "user-003",
            "SYS_ADMIN",
            ("MMT-SEC-005:4",),
        )
        result = authorize_chunk(user, self.restricted_chunk)
        self.assertTrue(result.allowed)

    def test_unknown_role_denied(self):
        user = UserPrincipal("user-004", "UNKNOWN_ROLE")
        result = authorize_chunk(user, self.internal_chunk)
        self.assertFalse(result.allowed)

    def test_invalid_classification_denied(self):
        user = UserPrincipal("user-001", "SUPPORT_AGENT")
        chunk = {
            "document_id": "TEST",
            "section": "1",
            "access_level": "TOP_SECRET",
        }
        result = authorize_chunk(user, chunk)
        self.assertFalse(result.allowed)

    def test_hr_partner_policy_and_restricted_gate(self):
        user = UserPrincipal("user-005", "HR_PARTNER")
        self.assertTrue(authorize_chunk(user, self.internal_chunk).allowed)
        self.assertFalse(authorize_chunk(user, self.restricted_chunk).allowed)

        approved_user = UserPrincipal("user-005", "HR Partner", ("MMT-SEC-005:4",))
        self.assertTrue(authorize_chunk(approved_user, self.restricted_chunk).allowed)

    def test_role_label_aliases_match_confidential_allowed_roles(self):
        sys_admin = UserPrincipal("user-006", "SYS_ADMIN")
        sec_chunk = {
            "document_id": "MMT-SEC-005",
            "section": "1",
            "access_level": "CONFIDENTIAL",
            "allowed_roles": ["Security Officer", "System Administrator", "HR Partner"],
        }
        self.assertTrue(authorize_chunk(sys_admin, sec_chunk).allowed)

        maint_lead = UserPrincipal("user-007", "MAINTENANCE_LEAD")
        chg_eng = UserPrincipal("user-008", "CHARGING_ENGINEER")
        flt_chunk = {
            "document_id": "MMT-FLT-002",
            "section": "9",
            "access_level": "CONFIDENTIAL",
            "allowed_roles": "Fleet Analyst, Maintenance Engineering Lead, Charging Operations Engineer",
        }
        self.assertTrue(authorize_chunk(maint_lead, flt_chunk).allowed)
        self.assertTrue(authorize_chunk(chg_eng, flt_chunk).allowed)


if __name__ == "__main__":
    unittest.main()
