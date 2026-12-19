from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from docx import Document

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.ingestion.docx_loader import extract_docx


class TestDocxLoader(unittest.TestCase):

    @unittest.skipUnless(
        any(settings.source_documents_dir.glob("*.docx")),
        "External corpus directory not available",
    )
    def test_extracts_all_six_corpus_documents(self):
        docx_files = sorted(settings.source_documents_dir.glob("*.docx"))
        self.assertEqual(len(docx_files), 6)

        for file_path in docx_files:
            document = extract_docx(file_path)
            self.assertTrue(
                document.blocks,
                f"No content extracted from {file_path.name}",
            )

    def test_extracts_paragraphs_tables_and_handles_missing_style(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "sample.docx"
            doc = Document()
            doc.add_heading("1. Overview", level=1)
            doc.add_paragraph("Body paragraph.")
            table = doc.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Key"
            table.cell(0, 1).text = "Value"
            table.cell(1, 0).text = "document_id"
            table.cell(1, 1).text = "MMT-TEST-01"
            doc.save(file_path)

            loaded = extract_docx(file_path)
            self.assertEqual(
                [b.block_type for b in loaded.blocks],
                ["paragraph", "paragraph", "table"],
            )
            self.assertIn("document_id | MMT-TEST-01", loaded.blocks[2].text)

            with patch("docx.text.paragraph.Paragraph.style", new=None):
                loaded_no_style = extract_docx(file_path)
            self.assertIsNone(loaded_no_style.blocks[0].style)

    def test_rejects_missing_or_non_docx_and_normalizes_multiline_cells(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            with self.assertRaises(FileNotFoundError):
                extract_docx(root / "missing.docx")

            txt_path = root / "notes.txt"
            txt_path.write_text("not a docx", encoding="utf-8")
            with self.assertRaises(ValueError):
                extract_docx(txt_path)

            docx_path = root / "properties.docx"
            doc = Document()
            doc.core_properties.title = "Synthetic Handbook"
            doc.core_properties.author = "QA Bot"
            doc.add_paragraph("   ")
            doc.add_paragraph("First real paragraph.")
            table = doc.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Key"
            table.cell(0, 1).text = "Line A\nLine B"
            doc.save(docx_path)

            loaded = extract_docx(docx_path)
            self.assertEqual(loaded.title, "Synthetic Handbook")
            self.assertEqual(loaded.author, "QA Bot")
            self.assertEqual(
                [b.text for b in loaded.blocks],
                ["First real paragraph.", "Key | Line A / Line B"],
            )


if __name__ == "__main__":
    unittest.main()
