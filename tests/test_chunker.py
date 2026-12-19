import unittest

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.ingestion.chunker import chunk_document
from meridian_enterprise_rag.ingestion.classification import (
    ClassifiedBlock,
    classify_document,
)
from meridian_enterprise_rag.ingestion.docx_loader import (
    DocumentBlock,
    LoadedDocument,
    extract_docx,
)
from meridian_enterprise_rag.ingestion.metadata import (
    DocumentMetadata,
    extract_metadata,
)


FILES = [
    "01_company_operations_handbook.docx",
    "02_fleet_management_technical_manual.docx",
    "03_inventory_procurement_policy.docx",
    "04_customer_support_billing_sop.docx",
    "05_information_security_access_policy.docx",
    "06_policy_updates_change_log.docx",
]


class TestChunker(unittest.TestCase):

    @unittest.skipUnless(
        any(settings.source_documents_dir.glob("*.docx")),
        "External corpus directory not available",
    )
    def test_all_six_corpus_documents_chunking(self):
        all_ids = set()

        for filename in FILES:
            document = extract_docx(settings.source_documents_dir / filename)
            metadata = extract_metadata(document)
            classified = classify_document(document, metadata.access_level)
            chunks = chunk_document(
                document,
                metadata,
                classified,
                max_chars=1800,
            )

            self.assertTrue(chunks, f"No chunks generated: {filename}")

            for chunk in chunks:
                self.assertTrue(chunk.text.strip())
                self.assertEqual(chunk.document_id, metadata.document_id)
                self.assertIn(
                    chunk.access_level,
                    {"PUBLIC", "INTERNAL", "CONFIDENTIAL", "RESTRICTED"},
                )
                self.assertTrue(chunk.source_block_indices)
                self.assertNotIn(chunk.chunk_id, all_ids)
                all_ids.add(chunk.chunk_id)

    def test_splits_oversized_paragraph_on_word_boundaries(self):
        long_text = " ".join(f"word{i}" for i in range(60))
        document = LoadedDocument(
            file_name="long.docx",
            title="Long Doc",
            author=None,
            blocks=[DocumentBlock(0, "paragraph", long_text, "Normal")],
        )
        metadata = DocumentMetadata(document_id="MMT-LONG-001")
        classified = classify_document(document, "INTERNAL")

        chunks = chunk_document(document, metadata, classified, max_chars=200)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 200)
        self.assertEqual(" ".join(chunk.text for chunk in chunks), long_text)

    def test_chunk_document_validation_guards(self):
        document = LoadedDocument(
            file_name="guard.docx",
            title="Guard",
            author=None,
            blocks=[DocumentBlock(0, "paragraph", "Body", "Normal")],
        )
        classified = [ClassifiedBlock(0, None, "paragraph", "Body", "INTERNAL")]

        with self.assertRaises(ValueError):
            chunk_document(
                document,
                DocumentMetadata(document_id="MMT-G-1"),
                classified,
                max_chars=199,
            )

        with self.assertRaises(ValueError):
            chunk_document(
                document,
                DocumentMetadata(document_id="MMT-G-1"),
                [],
                max_chars=200,
            )

        with self.assertRaises(ValueError):
            chunk_document(
                document,
                DocumentMetadata(document_id=None),
                classified,
                max_chars=200,
            )


if __name__ == "__main__":
    unittest.main()
