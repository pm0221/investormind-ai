
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def read_markdown(markdown_file: str) -> str:
    """Read a Markdown document as UTF-8 text."""
    return Path(markdown_file).read_text(encoding="utf-8")


def chunk_markdown(
    markdown_file: str,
    embeddings=None,
) -> list[Document]:
    """
    Split Markdown into structured chunks without API calls.

    The embeddings argument is retained for compatibility with
    the existing ingestion pipeline.
    """

    markdown_content = read_markdown(markdown_file)

    if not markdown_content.strip():
        raise ValueError(
            f"Markdown file is empty: {markdown_file}"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2500,
        chunk_overlap=300,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    chunks = splitter.create_documents(
        texts=[markdown_content],
        metadatas=[{"source": str(markdown_file)}],
    )

    print(
        f"Created {len(chunks)} text chunks "
        f"without Gemini embedding calls."
    )

    return chunks


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]

    markdown_file = (
        repo_root / "data" / "markdown" / "2024_Apple.md"
    )

    chunks = chunk_markdown(str(markdown_file))

    print(f"Generated {len(chunks)} chunks")

    for index, chunk in enumerate(chunks[:3], start=1):
        print(
            f"\n--- Chunk {index} ---\n"
            f"{chunk.page_content[:1000]}"
        )
