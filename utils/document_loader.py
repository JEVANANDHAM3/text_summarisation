"""
Document loader utility.
Handles reading uploaded files in TXT, PDF, and DOCX formats.
"""

import io
from PyPDF2 import PdfReader
from docx import Document


class DocumentLoader:
    """Loads and extracts text from various document formats."""

    SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

    def load(self, uploaded_file) -> str:
        """
        Extract text from an uploaded Streamlit file object.

        Args:
            uploaded_file: A Streamlit UploadedFile object.

        Returns:
            Extracted text as a string.

        Raises:
            ValueError: If the file type is not supported.
        """
        file_name = uploaded_file.name.lower()

        if file_name.endswith(".txt"):
            return self._load_txt(uploaded_file)
        elif file_name.endswith(".pdf"):
            return self._load_pdf(uploaded_file)
        elif file_name.endswith(".docx"):
            return self._load_docx(uploaded_file)
        else:
            raise ValueError(
                f"Unsupported file type: {file_name}. "
                f"Supported types: {', '.join(self.SUPPORTED_EXTENSIONS)}"
            )

    @staticmethod
    def _load_txt(uploaded_file) -> str:
        """Read text from a .txt file."""
        raw_bytes = uploaded_file.read()
        # Try UTF-8 first, fall back to latin-1
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return raw_bytes.decode("latin-1")

    @staticmethod
    def _load_pdf(uploaded_file) -> str:
        """Extract text from a .pdf file using PyPDF2."""
        reader = PdfReader(io.BytesIO(uploaded_file.read()))
        pages_text = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)
        return "\n".join(pages_text)

    @staticmethod
    def _load_docx(uploaded_file) -> str:
        """Extract text from a .docx file using python-docx."""
        doc = Document(io.BytesIO(uploaded_file.read()))
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return "\n".join(paragraphs)
