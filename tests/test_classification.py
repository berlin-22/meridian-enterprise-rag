import unittest

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.ingestion.classification import classify_document
from meridian_enterprise_rag.ingestion.docx_loader import extract_docx
from meridian_enterprise_rag.ingestion.metadata import extract_metadata


EXPECTED = {
    "01_company_operations_handbook.docx": {
        "base": "INTERNAL",
    },
    "02_fleet_management_technical_manual.docx": {
        "base": "INTERNAL",
        "restricted_sections": ["9", "10"],
    },
    "03_inventory_procurement_policy.docx": {
        "base": "INTERNAL",
    },
    "04_customer_support_billing_sop.docx": {
        "base": "INTERNAL",
        "restricted_sections": ["7", "10"],
    },
    "05_information_security_access_policy.docx": {
        "base": "CONFIDENTIAL",
    },
    "06_policy_updates_change_log.docx": {
        "base": "INTERNAL",
    },
}


class TestClassification(unittest.TestCase):

    @unittest.skipUnless(
        any(settings.source_documents_dir.glob("*.docx")),
        "External corpus directory not available",
    )
    def test_all_six_corpus_documents_classification(self):
        for filename, rules in EXPECTED.items():
            document = extract_docx(settings.source_documents_dir / filename)
            metadata = extract_metadata(document)

            classified = classify_document(
                document,
                metadata.access_level,
            )

            self.assertEqual(len(classified), len(document.blocks))

            for section in rules.get("restricted_sections", []):
                matching = [
                    block for block in classified
                    if block.section == section
                    or (
                        block.section
                        and block.section.startswith(section + ".")
                    )
                ]

                self.assertTrue(matching, f"{filename}: section {section} not found")
                self.assertTrue(
                    all(block.access_level == "CONFIDENTIAL" for block in matching),
                    f"{filename}: section {section} classification failed",
                )

            self.assertTrue(
                all(
                    block.access_level
                    in {"PUBLIC", "INTERNAL", "CONFIDENTIAL", "RESTRICTED"}
                    for block in classified
                )
            )


if __name__ == "__main__":
    unittest.main()
