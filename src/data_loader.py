from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader


def load_all_pdfs(data_dir: str) -> list[Any]:
    """Load PDFs as LangChain documents, retaining their source and page metadata."""
    data_path = Path(data_dir).resolve()
    documents = []
    pdf_files = sorted(data_path.glob("**/*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found under {data_path}.")

    for pdf_file in pdf_files:
        try:
            loaded = PyPDFLoader(str(pdf_file)).load()
            if not loaded:
                raise ValueError("the loader returned no pages")
            documents.extend(loaded)
        except Exception as error:
            raise RuntimeError(f"Failed to load PDF {pdf_file}: {error}") from error
    return documents
