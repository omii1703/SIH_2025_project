import os

# === Disable OpenTelemetry exporters to avoid localhost:4318 errors ===
os.environ["OTEL_METRICS_EXPORTER"] = "none"
os.environ["OTEL_TRACES_EXPORTER"] = "none"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # optional: suppress HF warnings

from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError
from sentence_transformers import SentenceTransformer
from db_pdf import get_db_connection, create_table

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def extract_text_from_pdf(file_path):
    """Extracts text from PDF, skips encrypted or invalid PDFs safely."""
    try:
        reader = PdfReader(file_path)

        # Handle encrypted PDFs
        if reader.is_encrypted:
            try:
                reader.decrypt("")  # try empty password
            except Exception:
                print(f"❌ Skipping encrypted PDF: {file_path}")
                return ""

        text = ""
        for page in reader.pages:
            try:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            except Exception as e:
                print(f"⚠️ Error reading a page in {file_path}: {e}")
        return text

    except PdfReadError as e:
        print(f"❌ Could not read {file_path}: {e}")
        return ""
    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return ""


def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks for embeddings."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks


def embed_and_store(chunks, pdf_name):
    """Embed each chunk and store in PostgreSQL with pdf_name."""
    conn = get_db_connection()
    cur = conn.cursor()
    for chunk in chunks:
        try:
            embedding = model.encode(chunk).tolist()
            cur.execute(
                "INSERT INTO sih.medicine_pdf (pdf_name, chunk_text, embedding) VALUES (%s, %s, %s)",
                (pdf_name, chunk, embedding)
            )
        except Exception as e:
            print(f"⚠️ Failed to store a chunk from {pdf_name}: {e}")
    conn.commit()
    cur.close()
    conn.close()


if __name__ == "__main__":
    create_table()

    pdf_folder = "pdfs"  # 👈 keep your 25 PDFs in this folder
    if not os.path.exists(pdf_folder):
        print(f"❌ Folder '{pdf_folder}' not found. Please create it and add your PDFs.")
        exit(1)

    pdf_files = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]

    if not pdf_files:
        print(f"❌ No PDF files found in '{pdf_folder}'.")
        exit(1)

    for pdf_file in pdf_files:
        file_path = os.path.join(pdf_folder, pdf_file)
        print(f"📄 Processing {pdf_file} ...")

        text = extract_text_from_pdf(file_path)
        if not text.strip():
            print(f"⚠️ No text extracted from {pdf_file}, skipping...")
            continue

        chunks = chunk_text(text)
        embed_and_store(chunks, pdf_file)
        print(f"✅ Stored {len(chunks)} chunks from {pdf_file}")

    print("\n🎉 All PDFs processed and stored in DB")
