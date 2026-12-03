
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

from ingestion.ingest_documents import ingest_document

router = APIRouter()


@router.post("/upload")
def upload_document(file: UploadFile = File(...)):
    """Upload and synchronously ingest a PDF annual report."""

    original_name = Path(file.filename or "report.pdf").name

    if not original_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    # Create a unique folder for every upload.
    # The original PDF filename is preserved inside that folder.
    upload_dir = Path("data/raw_pdfs/uploads") / uuid4().hex
    upload_dir.mkdir(parents=True, exist_ok=False)

    uploaded_path = upload_dir / original_name

    try:
        # Save the uploaded PDF without touching existing reports.
        with uploaded_path.open("wb") as output:
            while chunk := file.file.read(1024 * 1024):
                output.write(chunk)

        # Ingest using the original filename.
        result = ingest_document(str(uploaded_path))

        return {
            "message": "Document uploaded and ingested successfully.",
            "file_name": original_name,
            "stored_path": str(uploaded_path),
            "ingestion": result,
        }

    except Exception as exc:
        # Remove only this failed upload.
        # Existing financial reports remain untouched.
        if uploaded_path.exists():
            uploaded_path.unlink()

        if upload_dir.exists():
            try:
                upload_dir.rmdir()
            except OSError:
                pass

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc

    finally:
        file.file.close()
