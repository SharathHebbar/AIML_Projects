import fitz  # PyMuPDF


def extract_text_from_pdf(uploaded_file, max_chars: int = 40000) -> str:
    """
    Extracts text from a Streamlit UploadedFile PDF object.
    Truncates at `max_chars` to stay comfortably within LLM context limits.
    """
    pdf_bytes = uploaded_file.read()
    text_chunks = []

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            text_chunks.append(page.get_text("text"))

    full_text = "\n".join(text_chunks).strip()
    if len(full_text) > max_chars:
        full_text = full_text[:max_chars] + "\n\n[...Truncated for context length...]"
    return full_text