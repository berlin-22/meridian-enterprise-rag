
import unittest

from meridian_enterprise_rag.guardrails.access_control import (
    UserPrincipal,
    authorize_chunk,
)
from meridian_enterprise_rag.ingestion.classification import (
    classify_document,
)
from meridian_enterprise_rag.ingestion.chunker import chunk_document
from meridian_enterprise_rag.ingestion.docx_loader import (
    DocumentBlock,
    LoadedDocument,
)
from meridian_enterprise_rag.ingestion.metadata import DocumentMetadata


def make_document(blocks):
    return LoadedDocument(
        file_name="security_test.docx",
        title="Security Test",
        author="Test",
        blocks=blocks,
    )


def make_metadata():
    return DocumentMetadata(
        document_id="MMT-TEST-001",
        document_title="Security Test",
        department="Customer Support",
        document_type="Policy",
        version="1.0",
        status="CURRENT",
        access_level="CONFIDENTIAL",
        allowed_roles=["SUPPORT_AGENT", "SUPPORT_LEAD"],
        tags=["security-test"],
    )


class TestSecurityRegression(unittest.TestCase):

    def test_explicit_lower_section_override_is_respected(self):
        document = make_document([
            DocumentBlock(
                index=0,
                block_type="paragraph",
                text="1. General",
                style="Heading 1",
            ),
            DocumentBlock(
                index=1,
                block_type="paragraph",
                text="General confidential information.",
                style="Normal",
            ),
            DocumentBlock(
                index=2,
                block_type="paragraph",
                text="2. Customer Information",
                style="Heading 1",
            ),
            DocumentBlock(
                index=3,
                block_type="paragraph",
                text="Customer-facing internal information.",
                style="Normal",
            ),
        ])

        classified = classify_document(
            document,
            "CONFIDENTIAL (section 2 is INTERNAL)",
        )

        self.assertEqual(classified[1].access_level, "CONFIDENTIAL")
        self.assertEqual(classified[3].access_level, "INTERNAL")

    def test_nested_section_inherits_parent_override(self):
        document = make_document([
            DocumentBlock(
                index=0,
                block_type="paragraph",
                text="7. Support",
                style="Heading 1",
            ),
            DocumentBlock(
                index=1,
                block_type="paragraph",
                text="7.1 Refunds",
                style="Heading 2",
            ),
            DocumentBlock(
                index=2,
                block_type="paragraph",
                text="Refund eligibility rules.",
                style="Normal",
            ),
        ])

        classified = classify_document(
            document,
            "CONFIDENTIAL (section 7 is INTERNAL)",
        )

        self.assertEqual(classified[2].section, "7.1")
        self.assertEqual(classified[2].access_level, "INTERNAL")

    def test_child_override_takes_precedence_over_parent(self):
        document = make_document([
            DocumentBlock(
                index=0,
                block_type="paragraph",
                text="7. Support",
                style="Heading 1",
            ),
            DocumentBlock(
                index=1,
                block_type="paragraph",
                text="7.1 Refunds",
                style="Heading 2",
            ),
            DocumentBlock(
                index=2,
                block_type="paragraph",
                text="Confidential approval thresholds.",
                style="Normal",
            ),
        ])

        classified = classify_document(
            document,
            "INTERNAL (section 7 is INTERNAL, section 7.1 is CONFIDENTIAL)",
        )

        self.assertEqual(classified[2].access_level, "CONFIDENTIAL")

    def test_classification_marker_applies_to_following_blocks(self):
        document = make_document([
            DocumentBlock(
                index=0,
                block_type="paragraph",
                text="5. Diagnostics",
                style="Heading 1",
            ),
            DocumentBlock(
                index=1,
                block_type="paragraph",
                text="Classification: CONFIDENTIAL.",
                style="Normal",
            ),
            DocumentBlock(
                index=2,
                block_type="paragraph",
                text="Internal diagnostic thresholds.",
                style="Normal",
            ),
            DocumentBlock(
                index=3,
                block_type="paragraph",
                text="Classification: INTERNAL.",
                style="Normal",
            ),
            DocumentBlock(
                index=4,
                block_type="paragraph",
                text="Customer-facing alert description.",
                style="Normal",
            ),
        ])

        classified = classify_document(document, "INTERNAL")

        self.assertEqual(classified[2].access_level, "CONFIDENTIAL")
        self.assertEqual(classified[4].access_level, "INTERNAL")

    def test_ambiguous_mixed_marker_fails_closed(self):
        document = make_document([
            DocumentBlock(
                index=0,
                block_type="paragraph",
                text="5. Diagnostics",
                style="Heading 1",
            ),
            DocumentBlock(
                index=1,
                block_type="paragraph",
                text=(
                    "Classification: CONFIDENTIAL for thresholds; "
                    "INTERNAL for alert descriptions."
                ),
                style="Normal",
            ),
            DocumentBlock(
                index=2,
                block_type="paragraph",
                text="Content following an ambiguous mixed marker.",
                style="Normal",
            ),
        ])

        classified = classify_document(document, "INTERNAL")

        self.assertEqual(classified[1].access_level, "CONFIDENTIAL")
        self.assertEqual(classified[2].access_level, "CONFIDENTIAL")

    def test_chunker_never_merges_different_classifications(self):
        document = make_document([
            DocumentBlock(
                index=0,
                block_type="paragraph",
                text="Internal customer-facing information.",
                style="Normal",
            ),
            DocumentBlock(
                index=1,
                block_type="paragraph",
                text="Confidential approval thresholds.",
                style="Normal",
            ),
        ])

        classified = classify_document(
            document,
            "INTERNAL",
        )

        classified[1].access_level = "CONFIDENTIAL"

        chunks = chunk_document(
            document=document,
            metadata=make_metadata(),
            classified_blocks=classified,
            max_chars=500,
        )

        self.assertEqual(len(chunks), 2)
        self.assertEqual(
            {chunk.access_level for chunk in chunks},
            {"INTERNAL", "CONFIDENTIAL"},
        )

    def test_support_agent_cannot_access_confidential_chunk(self):
        principal = UserPrincipal(
            user_id="security-test-user",
            role="SUPPORT_AGENT",
        )

        decision = authorize_chunk(
            principal=principal,
            metadata={
                "document_id": "MMT-CSB-004",
                "section": "7",
                "access_level": "CONFIDENTIAL",
                "allowed_roles": ["SUPPORT_AGENT", "SUPPORT_LEAD"],
            },
        )

        self.assertFalse(decision.allowed)

    def test_support_lead_can_access_approved_confidential_chunk(self):
        principal = UserPrincipal(
            user_id="security-test-lead",
            role="SUPPORT_LEAD",
        )

        decision = authorize_chunk(
            principal=principal,
            metadata={
                "document_id": "MMT-CSB-004",
                "section": "7",
                "access_level": "CONFIDENTIAL",
                "allowed_roles": ["SUPPORT_AGENT", "SUPPORT_LEAD"],
            },
        )

        self.assertTrue(decision.allowed)

    def test_restricted_resource_requires_exact_approval(self):
        principal = UserPrincipal(
            user_id="security-test-admin",
            role="SYS_ADMIN",
            approved_restricted_resources=(
                "MMT-SEC-005:4",
            ),
        )

        approved = authorize_chunk(
            principal=principal,
            metadata={
                "document_id": "MMT-SEC-005",
                "section": "4",
                "access_level": "RESTRICTED",
            },
        )

        denied = authorize_chunk(
            principal=principal,
            metadata={
                "document_id": "MMT-SEC-005",
                "section": "5",
                "access_level": "RESTRICTED",
            },
        )

        self.assertTrue(approved.allowed)
        self.assertFalse(denied.allowed)

    def test_restricted_resource_denied_without_approval(self):
        principal = UserPrincipal(
            user_id="security-test-admin",
            role="SYS_ADMIN",
        )

        decision = authorize_chunk(
            principal=principal,
            metadata={
                "document_id": "MMT-SEC-005",
                "section": "4",
                "access_level": "RESTRICTED",
            },
        )

        self.assertFalse(decision.allowed)

    def test_oxford_comma_section_overrides_are_all_enforced(self):
        document = make_document([
            DocumentBlock(0, "paragraph", "1. Intro", "Heading 1"),
            DocumentBlock(1, "paragraph", "Intro text.", "Normal"),
            DocumentBlock(2, "paragraph", "7. Refunds", "Heading 1"),
            DocumentBlock(3, "paragraph", "Refund limits.", "Normal"),
            DocumentBlock(4, "paragraph", "8. Exceptions", "Heading 1"),
            DocumentBlock(5, "paragraph", "Exception rules.", "Normal"),
            DocumentBlock(6, "paragraph", "10. Escalation", "Heading 1"),
            DocumentBlock(7, "paragraph", "Escalation contacts.", "Normal"),
        ])

        classified = classify_document(
            document,
            "INTERNAL (sections 7, 8, and 10 are CONFIDENTIAL)",
        )

        self.assertEqual(classified[1].access_level, "INTERNAL")
        self.assertEqual(classified[3].access_level, "CONFIDENTIAL")
        self.assertEqual(classified[5].access_level, "CONFIDENTIAL")
        self.assertEqual(classified[7].access_level, "CONFIDENTIAL")

    def test_reordered_override_clause_does_not_downgrade_base_level(self):
        document = make_document([
            DocumentBlock(0, "paragraph", "1. Policy", "Heading 1"),
            DocumentBlock(1, "paragraph", "Confidential policy.", "Normal"),
            DocumentBlock(2, "paragraph", "2. Public Notes", "Heading 1"),
            DocumentBlock(3, "paragraph", "Internal notes.", "Normal"),
        ])

        classified = classify_document(
            document,
            "Section 2 is INTERNAL; default CONFIDENTIAL",
        )

        self.assertEqual(classified[1].access_level, "CONFIDENTIAL")
        self.assertEqual(classified[3].access_level, "INTERNAL")

    def test_invalid_non_empty_access_level_raises(self):
        document = make_document([
            DocumentBlock(0, "paragraph", "1. Policy", "Heading 1"),
            DocumentBlock(1, "paragraph", "Body.", "Normal"),
        ])

        with self.assertRaises(ValueError):
            classify_document(document, "CONFIDENTAL")


if __name__ == "__main__":
    unittest.main()
