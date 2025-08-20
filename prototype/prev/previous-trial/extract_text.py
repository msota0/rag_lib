import fitz  # PyMuPDF
import os
import json

def extract_text_from_pdf(pdf_path):
    text_chunks = []
    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc):
            text = page.get_text()
            # Split the text into smaller chunks by paragraph or line breaks
            chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
            for chunk in chunks:
                text_chunks.append(chunk)
    return text_chunks

def extract_and_save_text(libguide_paths, output_path="docs/combined_text.json"):
    combined_data = []
    for pdf_path in libguide_paths:
        print(f"Extracting text from: {pdf_path}")
        text_chunks = extract_text_from_pdf(pdf_path)

        for chunk in text_chunks:
            combined_data.append({
                "text": chunk,
                "source": os.path.basename(pdf_path)
            })

    # Save to JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(combined_data, f, ensure_ascii=False, indent=4)
    print(f"Combined text saved to: {output_path}")

if __name__ == "__main__":
    libguide_paths = [
        "docs/m_book.pdf",
        "docs/student_handbook.pdf",
        "docs/faculty_handbook.pdf"
    ]
    extract_and_save_text(libguide_paths)
