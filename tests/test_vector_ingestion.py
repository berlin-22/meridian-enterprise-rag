from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from docx import Document

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.ingestion import ingest_directory
from meridian_enterprise_rag.ingestion.chunker import chunk_document
from meridian_enterprise_rag.ingestion.classification import classify_document
from meridian_enterprise_rag.ingestion.docx_loader import extract_docx
from meridian_enterprise_rag.ingestion.embeddings import EmbeddingService
from meridian_enterprise_rag.ingestion.metadata import extract_metadata
from meridian_enterprise_rag.ingestion.pipeline import main
from meridian_enterprise_rag.retrieval.vector_store import VectorStore


FILES = [
    "01_company_operations_handbook.docx",
    "02_fleet_management_technical_manual.docx",
    "03_inventory_procurement_policy.docx",
    "04_customer_support_billing_sop.docx",
    "05_information_security_access_policy.docx",
    "06_policy_updates_change_log.docx",
]


def load_all_chunks(source_dir: Path):
    all_chunks = []

    for filename in FILES:
        document = extract_docx(source_dir / filename)
        metadata = extract_metadata(document)
        classified = classify_document(document, metadata.access_level)
        chunks = chunk_document(document, metadata, classified)
        all_chunks.extend(chunks)

    return all_chunks


class TestVectorIngestion(unittest.TestCase):

    @unittest.skipUnless(
        any(settings.source_documents_dir.glob("*.docx"))
        and bool(settings.embedding_api_key or settings.llm_api_key),
        "External corpus directory and embedding API key required",
    )
    def test_vector_ingestion_into_isolated_temp_store(self):
        chunks = load_all_chunks(settings.source_documents_dir)
        self.assertTrue(chunks)

        embedding_service = EmbeddingService()
        embeddings = embedding_service.embed_documents(
            [chunk.text for chunk in chunks]
        )

        self.assertEqual(len(embeddings), len(chunks))
        self.assertEqual(len(embeddings[0]), settings.embedding_dimensions)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            with patch.object(settings, "chroma_persist_dir", Path(tmp_dir)):
                vector_store = VectorStore()
                vector_store.replace_chunks(chunks, embeddings)

                self.assertEqual(vector_store.count(), len(chunks))
                sample = vector_store.get_sample(limit=1)
                self.assertTrue(sample["ids"])
                self.assertTrue(sample["documents"])
                self.assertTrue(sample["metadatas"])

    def test_ingest_directory_synthetic_end_to_end_and_live_store_untouched(self):
        live_dir = Path(settings.chroma_persist_dir)
        live_existed = live_dir.exists()
        live_db = live_dir / "chroma.sqlite3"
        live_count_before = VectorStore().count() if live_db.is_file() else None

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as src_tmp, tempfile.TemporaryDirectory(
            ignore_cleanup_errors=True
        ) as chroma_tmp:
            src_dir = Path(src_tmp)

            doc1 = Document()
            t1 = doc1.add_table(rows=5, cols=2)
            for idx, (k, v) in enumerate([
                ("document_id", "MMT-SYN-101"),
                ("document_title", "Synthetic Support Guide"),
                ("department", "Support"),
                ("effective_date", "2026-04-01"),
                ("access_level", "INTERNAL (Section 2 is CONFIDENTIAL)"),
            ]):
                t1.cell(idx, 0).text = k
                t1.cell(idx, 1).text = v
            doc1.add_heading("1. Public Support Workflow", level=1)
            doc1.add_paragraph("Monthly subscribers may request a refund within 10 calendar days.")
            doc1.add_heading("2. Escalation Contacts", level=1)
            doc1.add_paragraph("Internal escalation requires Finance Controller sign-off.")
            doc1.save(src_dir / "01_support.docx")

            doc2 = Document()
            t2 = doc2.add_table(rows=3, cols=2)
            for idx, (k, v) in enumerate([
                ("document_id", "MMT-SYN-102"),
                ("document_title", "Synthetic Fleet Notes"),
                ("access_level", "INTERNAL"),
            ]):
                t2.cell(idx, 0).text = k
                t2.cell(idx, 1).text = v
            doc2.add_heading("1. Diagnostics", level=1)
            doc2.add_paragraph("Alert code CHG-ERR-17 indicates connector ground fault.")
            doc2.save(src_dir / "02_fleet.docx")

            with ExitStack() as stack:
                stack.enter_context(patch.object(settings, "chroma_persist_dir", Path(chroma_tmp)))
                if hasattr(settings, "chroma_host"):
                    stack.enter_context(patch.object(settings, "chroma_host", None))
                stack.enter_context(
                    patch(
                        "meridian_enterprise_rag.ingestion.pipeline.EmbeddingService",
                        return_value=type(
                            "_FakeEmbedder",
                            (),
                            {
                                "embed_documents": staticmethod(
                                    lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
                                )
                            },
                        )(),
                    )
                )

                stored_count = ingest_directory(src_dir)
                self.assertGreaterEqual(stored_count, 3)

                temp_store = VectorStore()
                self.assertEqual(temp_store.count(), stored_count)
                stored = temp_store.collection.get(include=["metadatas"])
                doc_ids = {m["document_id"] for m in stored["metadatas"]}
                access_levels = {m["access_level"] for m in stored["metadatas"]}
                self.assertEqual(doc_ids, {"MMT-SYN-101", "MMT-SYN-102"})
                self.assertIn("INTERNAL", access_levels)
                self.assertIn("CONFIDENTIAL", access_levels)

        if live_existed:
            if live_count_before is not None:
                self.assertEqual(VectorStore().count(), live_count_before)
        else:
            self.assertFalse(live_dir.exists())

    def test_ingest_directory_guards_and_cli_main(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            with self.assertRaises(FileNotFoundError):
                ingest_directory(Path(empty_dir) / "does_not_exist")
            with self.assertRaises(FileNotFoundError):
                ingest_directory(Path(empty_dir))

        buf = io.StringIO()
        with patch(
            "meridian_enterprise_rag.ingestion.pipeline.ingest_directory",
            return_value=7,
        ) as mock_ingest:
            with redirect_stdout(buf):
                rc = main(["--source-dir", "custom/raw"])
        self.assertEqual(rc, 0)
        mock_ingest.assert_called_once_with(Path("custom/raw"))
        self.assertIn("7", buf.getvalue())

        with patch(
            "meridian_enterprise_rag.ingestion.pipeline.ingest_directory",
            return_value=5,
        ) as mock_default_ingest:
            with redirect_stdout(io.StringIO()):
                rc_default = main([])
        self.assertEqual(rc_default, 0)
        mock_default_ingest.assert_called_once_with(None)

    def test_replace_chunks_recreates_collection_on_dimension_change(self):
        from meridian_enterprise_rag.ingestion.chunker import DocumentChunk

        chunk_a = DocumentChunk(
            chunk_id="c1",
            document_id="MMT-DIM-1",
            document_title="Dim Test",
            section="1",
            chunk_index=0,
            text="alpha text",
            block_types=["paragraph"],
            source_block_indices=[0],
            access_level="INTERNAL",
            department="IT",
            document_type="Policy",
            version="1.0",
            status="Active",
            effective_date="2026-01-01",
            allowed_roles=["ALL"],
            tags=[],
        )
        chunk_b = DocumentChunk(
            chunk_id="c2",
            document_id="MMT-DIM-1",
            document_title="Dim Test",
            section="2",
            chunk_index=1,
            text="beta text",
            block_types=["paragraph"],
            source_block_indices=[1],
            access_level="INTERNAL",
            department="IT",
            document_type="Policy",
            version="1.0",
            status="Active",
            effective_date="2026-01-01",
            allowed_roles=["ALL"],
            tags=[],
        )
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            with patch.object(settings, "chroma_persist_dir", Path(tmp_dir)), patch.object(
                settings, "chroma_host", None
            ):
                store = VectorStore()
                store.replace_chunks([chunk_a], [[1.0, 0.0, 0.0]])
                self.assertEqual(store.count(), 1)
                store.replace_chunks([chunk_b], [[0.0, 1.0, 0.0, 0.0, 0.0]])
                self.assertEqual(store.count(), 1)
                sample = store.get_sample(limit=1)
                self.assertEqual(sample["ids"], ["c2"])


if __name__ == "__main__":
    unittest.main()
