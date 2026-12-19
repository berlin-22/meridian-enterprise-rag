from datetime import date
from pathlib import Path
import tempfile
import unittest

from docx import Document

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.ingestion.docx_loader import (
    DocumentBlock,
    LoadedDocument,
    extract_docx,
)
from meridian_enterprise_rag.ingestion.metadata import extract_metadata


class TestMetadataExtraction(unittest.TestCase):

    @unittest.skipUnless(
        any(settings.source_documents_dir.glob("*.docx")),
        "External corpus directory not available",
    )
    def test_all_six_corpus_documents_have_required_metadata(self):
        docx_files = sorted(settings.source_documents_dir.glob("*.docx"))
        self.assertEqual(len(docx_files), 6)

        required_fields = (
            "document_id",
            "department",
            "version",
            "effective_date",
            "access_level",
        )

        for file_path in docx_files:
            document = extract_docx(file_path)
            metadata = extract_metadata(document)
            missing = [
                field for field in required_fields
                if getattr(metadata, field) is None
            ]
            self.assertFalse(
                missing,
                f"{file_path.name} missing metadata: {missing}",
            )

    def test_extracts_aliases_lists_and_dates(self):
        doc = LoadedDocument(
            file_name="meta.docx",
            title="Fallback Title",
            author=None,
            blocks=[
                DocumentBlock(
                    index=0,
                    block_type="table",
                    text=(
                        "doc_id | MMT-TEST-02\n"
                        "title | Custom Title\n"
                        "effective_from | 2026-05-01\n"
                        "created_date | N/A\n"
                        "roles | Support Agent, Support Lead\n"
                        "tags | alpha, beta\n"
                        "access_level | INTERNAL"
                    ),
                )
            ],
        )

        metadata = extract_metadata(doc)
        self.assertEqual(metadata.document_id, "MMT-TEST-02")
        self.assertEqual(metadata.document_title, "Custom Title")
        self.assertEqual(metadata.effective_date, date(2026, 5, 1))
        self.assertIsNone(metadata.created_date)
        self.assertEqual(metadata.allowed_roles, ["Support Agent", "Support Lead"])
        self.assertEqual(metadata.tags, ["alpha", "beta"])

    def test_extracts_metadata_from_synthetic_docx_file(self):
        rows = [
            ("document_id", "MMT-SYN-01"),
            ("document_title", "Synthetic Operations Policy"),
            ("department", "Operations"),
            ("document_type", "Policy"),
            ("version", "1.2"),
            ("status", "Approved"),
            ("created_date", "2026-01-10"),
            ("effective_date", "2026-02-01"),
            ("last_updated", "2026-03-15"),
            ("access_level", "INTERNAL (Section 2 is CONFIDENTIAL)"),
            ("allowed_roles", "SUPPORT_AGENT, OPERATIONS_MANAGER"),
            ("tags", "operations, safety"),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "synthetic_policy.docx"
            doc = Document()
            table = doc.add_table(rows=len(rows), cols=2)
            for idx, (key, value) in enumerate(rows):
                table.cell(idx, 0).text = key
                table.cell(idx, 1).text = value
            doc.add_heading("1. General", level=1)
            doc.add_paragraph("Standard operating guidance.")
            doc.save(file_path)

            loaded = extract_docx(file_path)
            metadata = extract_metadata(loaded)

        self.assertEqual(metadata.document_id, "MMT-SYN-01")
        self.assertEqual(metadata.document_title, "Synthetic Operations Policy")
        self.assertEqual(metadata.department, "Operations")
        self.assertEqual(metadata.version, "1.2")
        self.assertEqual(metadata.created_date, date(2026, 1, 10))
        self.assertEqual(metadata.effective_date, date(2026, 2, 1))
        self.assertEqual(metadata.last_updated, date(2026, 3, 15))
        self.assertEqual(metadata.access_level, "INTERNAL (Section 2 is CONFIDENTIAL)")
        self.assertEqual(metadata.allowed_roles, ["SUPPORT_AGENT", "OPERATIONS_MANAGER"])
        self.assertEqual(metadata.tags, ["operations", "safety"])


if __name__ == "__main__":
    unittest.main()
