"""Ingestion pipeline for SEBI, RBI, and DPDPA regulatory documents.
Extracts text from data/*.pdf across page boundaries, tracks chapter and
regulation/section headings, splits on clause/sentence boundaries without
truncating mid-clause, generates 384-dim embeddings, and indexes into Qdrant
collection 'sebi_rbi_docs'.
"""
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pymupdf as fitz
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

COLLECTION_NAME = "sebi_rbi_docs"
VECTOR_DIM = 384
DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

DOC_LABELS = {
    "sebi_lodr_2015.pdf": "SEBI LODR",
    "sebi_sast_regulations.pdf": "SEBI SAST",
    "sebi_icdr_2018.pdf": "SEBI ICDR",
    "dpdpa_2023.pdf": "DPDP Act 2023",
    "rbi_model_risk_guidance_draft_2026.pdf": "RBI Model Risk Guidance",
}

FOOTNOTE_START = re.compile(
    r"^\d{1,3}\s*(Inserted|Substituted|Omitted|Added|Deleted|Amended|Renumbered|Re-numbered|"
    r"Ins\.|Subs\.|Vide|Words?|The\s+(words?|figures?|expression|brackets?|symbol|following)|"
    r"Clause|Sub-?regulation|Regulation|Proviso|Explanation|Item|Rule|Section|Footnote)\b"
)
INLINE_MARK = re.compile(r"(?:(?<=\s)|^)\d{1,3}(?=\[)")
NOISE_LINE = re.compile(
    r"^(?:Page \d+ of \d+|\d{1,4}|THE GAZETTE OF INDIA.*|\[?PART II.*|SEC\.\s*\d+\]?)$",
    re.IGNORECASE,
)

CHAPTER_RE = re.compile(r"^(?:CHAPTER|SCHEDULE)\s*[-–—]?\s*[IVXLC0-9A-Z]+\b.*", re.IGNORECASE)
SUBHEADING_RE = re.compile(r"^[A-Z]\.\s+[A-Z][A-Za-z0-9\s()/,-]{3,80}$")
REG_NUM_ONLY_RE = re.compile(r"^(\d{1,3}[A-Z]?)\.\s*$")
REG_NUM_INLINE_RE = re.compile(r"^(\d{1,3}[A-Z]?)\.\s+(\(\d+\).*|[A-Z].*)")
EXPLICIT_REG_RE = re.compile(r"^(?:Regulation|Section)\s+\d+[A-Z]?\b.*", re.IGNORECASE)
CLAUSE_BREAK_RE = re.compile(
    r"\n(?=(?:\(\d+\)|\([a-z]{1,3}\)|Provided\s+that\b|Provided\s+further\b|Explanation\b|\d{1,3}[A-Z]?\.\s))"
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;:])\s+")


def get_qdrant_client() -> QdrantClient:
    """Return QdrantClient instance (Cloud if configured and not overridden by QDRANT_LOCAL_ONLY)."""
    local_only = os.getenv("QDRANT_LOCAL_ONLY", "").lower() in ("1", "true", "yes")
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not local_only and url and api_key:
        print(f"Connecting to Qdrant Cloud at {url}")
        return QdrantClient(url=url, api_key=api_key)
    print("Using local Qdrant persistence at ./qdrant_data")
    return QdrantClient(path="./qdrant_data")


def _doc_body_size(doc) -> float:
    """Estimate the modal body font size across all spans in a PDF document."""
    from collections import Counter

    sizes = Counter()
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    sizes[round(span["size"], 1)] += len(span["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 11.0


def _split_footnotes(page, body_size: float):
    """Strip small-font amendment footnotes and running header/page-number noise."""
    limit = body_size * 0.92
    lines = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            spans = [span for span in line["spans"] if span["text"].strip()]
            if spans:
                size = max(spans, key=lambda span: len(span["text"]))["size"]
                lines.append((spans, size))
    start = None
    for i, (spans, size) in enumerate(lines):
        text = "".join(span["text"] for span in spans).strip()
        if size < limit and FOOTNOTE_START.match(text):
            start = i
            break
    kept, dropped = [], []
    for i, (spans, size) in enumerate(lines):
        if start is not None and i >= start and size < limit:
            dropped.append("".join(span["text"] for span in spans).strip())
            continue
        body = [span for span in spans if not (re.fullmatch(r"\s*\d{1,3}\s*", span["text"]) and span["size"] < body_size - 2)]
        text = INLINE_MARK.sub("", "".join(span["text"] for span in body).strip())
        text = re.sub(r"\s+", " ", text).strip()
        if text and not NOISE_LINE.match(text):
            kept.append(text)
    return kept, dropped


def extract_text_from_pdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """Extract cleaned lines per page from a PDF file."""
    pages = []
    doc = fitz.open(str(pdf_path))
    body_size = _doc_body_size(doc)
    for page_idx, page in enumerate(doc):
        kept, dropped = _split_footnotes(page, body_size)
        text = "\n".join(kept)
        if text.strip():
            pages.append(
                {
                    "page_num": page_idx + 1,
                    "lines": kept,
                    "text": text.strip(),
                    "source": pdf_path.name,
                    "footnote_lines_dropped": len(dropped),
                }
            )
    doc.close()
    return pages


def _word_safe_tail(text: str, chunk_overlap: int) -> str:
    """Return the trailing `chunk_overlap` characters of text, trimmed back to a whole-word boundary."""
    if chunk_overlap <= 0:
        return ""
    if len(text) <= chunk_overlap:
        return text.strip()
    tail = text[-chunk_overlap:]
    space_idx = tail.find(" ")
    if space_idx != -1:
        tail = tail[space_idx + 1 :]
    return tail.strip()


def _looks_like_title_line(line: str) -> bool:
    """Heuristically detect short standalone heading lines preceding a regulation number."""
    if not line or len(line) > 95:
        return False
    if line[0].islower() or line.startswith("(") or line.startswith("["):
        return False
    if line.endswith((";", ":", ",", "-")):
        return False
    words = line.split()
    return 1 <= len(words) <= 14


def _split_oversized_unit(unit: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split a long clause along sentence boundaries first, falling back to word boundaries."""
    sentences = [sentence.strip() for sentence in SENTENCE_SPLIT_RE.split(unit) if sentence.strip()]
    out: List[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                out.append(current)
                overlap = _word_safe_tail(current, chunk_overlap)
                candidate_with_overlap = f"{overlap} {sentence}".strip() if overlap else sentence
                if len(candidate_with_overlap) <= chunk_size:
                    current = candidate_with_overlap
                    continue
                current = ""
            # Single sentence exceeds chunk_size -> word-safe split
            words = sentence.split()
            current_piece = _word_safe_tail(out[-1], chunk_overlap) if out else ""
            for word in words:
                next_piece = f"{current_piece} {word}".strip() if current_piece else word
                if len(next_piece) <= chunk_size:
                    current_piece = next_piece
                else:
                    if current_piece:
                        out.append(current_piece)
                        overlap = _word_safe_tail(current_piece, chunk_overlap)
                        current_piece = f"{overlap} {word}".strip() if overlap else word
                    else:
                        current_piece = word
            current = current_piece
    if current:
        out.append(current)
    return out


def split_text_into_chunks(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    heading_prefix: str = "",
) -> List[str]:
    """Split text into overlapping chunks using clause, paragraph, sentence, and word boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []

    prefix = f"{heading_prefix.strip()} " if heading_prefix.strip() else ""
    budget = max(120, chunk_size - len(prefix))

    if len(cleaned) <= budget:
        full = (prefix + cleaned).strip()
        return [full] if len(full) > 20 else []

    # Split on blank lines AND statutory clause markers (works on single-newline PDF extracts)
    raw_blocks = re.split(r"\n\n+", cleaned)
    units: List[str] = []
    for block in raw_blocks:
        for sub_block in CLAUSE_BREAK_RE.split(block):
            normalized_sub = re.sub(r"\s+", " ", sub_block).strip()
            if normalized_sub:
                units.append(normalized_sub)

    chunks: List[str] = []
    current = ""
    for unit in units:
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= budget:
            current = candidate
        else:
            if current:
                chunks.append((prefix + current).strip())
                overlap_text = _word_safe_tail(current, chunk_overlap)
                with_overlap = f"{overlap_text} {unit}".strip() if overlap_text else unit
                if len(with_overlap) <= budget:
                    current = with_overlap
                    continue
            pieces = _split_oversized_unit(
                (f"{_word_safe_tail(current, chunk_overlap)} {unit}".strip() if current else unit),
                budget,
                chunk_overlap,
            )
            for piece in pieces[:-1]:
                chunks.append((prefix + piece).strip())
            current = pieces[-1] if pieces else ""

    if current.strip():
        chunks.append((prefix + current.strip()).strip())

    return [chunk for chunk in chunks if len(chunk) > 20]


def chunk_document_pages(
    pages: List[Dict[str, Any]],
    source_name: str,
    chunk_size: int = 720,
    chunk_overlap: int = 110,
) -> List[Dict[str, Any]]:
    """Build cross-page clause- and heading-aware chunks for an entire statutory PDF."""
    doc_label = DOC_LABELS.get(source_name, Path(source_name).stem)
    unit_word = "Section" if "dpdpa" in source_name.lower() else ("Para" if "rbi" in source_name.lower() else "Regulation")

    stream: List[Tuple[str, int]] = []
    for page_info in pages:
        page_num = page_info["page_num"]
        lines = page_info.get("lines") or [line.strip() for line in page_info.get("text", "").splitlines() if line.strip()]
        for line in lines:
            if line:
                stream.append((line, page_num))

    sections: List[Dict[str, Any]] = []
    chapter = ""
    heading = ""
    current_lines: List[Tuple[str, int]] = []

    def flush_section():
        nonlocal current_lines
        if not current_lines:
            return
        start_page = current_lines[0][1]
        section_label = " | ".join(part for part in (doc_label, chapter, heading) if part)
        body = "\n".join(line for line, _ in current_lines)
        sections.append(
            {
                "heading_prefix": f"[{section_label}]",
                "section": heading or chapter or doc_label,
                "page": start_page,
                "lines": list(current_lines),
                "body": body,
            }
        )
        current_lines = []

    i = 0
    n = len(stream)
    while i < n:
        line, page_num = stream[i]

        if CHAPTER_RE.match(line):
            flush_section()
            chapter = line.rstrip(".")
            heading = ""
            i += 1
            continue

        if SUBHEADING_RE.match(line) and "rbi" in source_name.lower():
            flush_section()
            heading = line.rstrip(".")
            i += 1
            continue

        if EXPLICIT_REG_RE.match(line) and len(line) <= 100:
            flush_section()
            heading = line.rstrip(".")
            current_lines.append((line, page_num))
            i += 1
            continue

        # Title line followed by standalone "17." or "62D. (1)..."
        if i + 1 < n and _looks_like_title_line(line):
            next_line, next_page_num = stream[i + 1]
            only_num_match = REG_NUM_ONLY_RE.match(next_line)
            inline_num_match = REG_NUM_INLINE_RE.match(next_line)
            if only_num_match:
                flush_section()
                reg_no = only_num_match.group(1)
                heading = f"{unit_word} {reg_no}: {line.rstrip('.')}"
                current_lines.append((f"{heading}.", page_num))
                i += 2
                continue
            if inline_num_match:
                flush_section()
                reg_no, rest = inline_num_match.group(1), inline_num_match.group(2)
                heading = f"{unit_word} {reg_no}: {line.rstrip('.')}"
                current_lines.append((f"{heading}. {rest}", next_page_num))
                i += 2
                continue

        # Standalone "17." or inline "17. (1) ..." at top level
        only_num_match = REG_NUM_ONLY_RE.match(line)
        if only_num_match:
            flush_section()
            reg_no = only_num_match.group(1)
            heading = f"{unit_word} {reg_no}"
            current_lines.append((f"{unit_word} {reg_no}.", page_num))
            i += 1
            continue

        inline_num_match = REG_NUM_INLINE_RE.match(line)
        if inline_num_match and ("rbi" in source_name.lower() or inline_num_match.group(2).startswith("(")):
            flush_section()
            reg_no, rest = inline_num_match.group(1), inline_num_match.group(2)
            heading = f"{unit_word} {reg_no}"
            current_lines.append((f"{unit_word} {reg_no}. {rest}", page_num))
            i += 1
            continue

        current_lines.append((line, page_num))
        i += 1

    flush_section()

    doc_chunks: List[Dict[str, Any]] = []
    chunk_counter = 0
    stem = Path(source_name).stem
    for section in sections:
        # Map character offset in section["body"] back to accurate starting PDF page
        char_pages: List[int] = []
        for line_idx, (line_text, line_page) in enumerate(section["lines"]):
            char_pages.extend([line_page] * (len(line_text) + (1 if line_idx < len(section["lines"]) - 1 else 0)))

        pieces = split_text_into_chunks(
            section["body"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            heading_prefix=section["heading_prefix"],
        )
        search_pos = 0
        normalized_body = re.sub(r"\s+", " ", section["body"])
        for piece in pieces:
            raw_part = piece[len(section["heading_prefix"]) :].strip()
            probe = raw_part[:45]
            pos = normalized_body.find(probe, search_pos)
            if pos == -1:
                pos = normalized_body.find(probe)
            if pos != -1:
                search_pos = pos
                page_char_index = min(pos, len(char_pages) - 1) if char_pages else 0
                page_num = char_pages[page_char_index] if char_pages else section["page"]
            else:
                page_num = section["page"]

            doc_chunks.append(
                {
                    "text": piece,
                    "source": source_name,
                    "doc_type": "regulation",
                    "section": section["section"],
                    "page": page_num,
                    "chunk_id": f"{stem}_p{page_num}_c{chunk_counter}",
                }
            )
            chunk_counter += 1

    return doc_chunks


def _load_batch_encoder(model_name: str):
    """Return a callable `encode_batch(texts) -> List[np.ndarray]` using fastembed or SentenceTransformer."""
    try:
        from fastembed import TextEmbedding

        fastembed_model = TextEmbedding(model_name=model_name)

        def _enc_fe(texts: List[str]) -> List[np.ndarray]:
            out = []
            for embedding in fastembed_model.embed(texts):
                embedding_array = np.asarray(embedding, dtype="float32")
                vector_norm = np.linalg.norm(embedding_array)
                out.append(embedding_array / vector_norm if vector_norm else embedding_array)
            return out

        print(f"Loaded fastembed encoder: {model_name}")
        return _enc_fe
    except Exception as error:
        print(f"fastembed unavailable ({error}); falling back to SentenceTransformer ({model_name}) ...")

    from sentence_transformers import SentenceTransformer

    try:
        st_model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        st_model = SentenceTransformer(model_name)

    def _enc_st(texts: List[str]) -> List[np.ndarray]:
        embeddings = st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [np.asarray(embedding, dtype="float32") for embedding in embeddings]

    print(f"Loaded SentenceTransformer encoder: {model_name}")
    return _enc_st


def ingest_directory(data_dir: Path = Path("data")):
    """Process all PDFs in data_dir, embed chunks, and upload to Qdrant."""
    pdf_files = sorted(list(data_dir.glob("*.pdf")))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir.resolve()}")

    print(f"Found {len(pdf_files)} PDFs: {[pdf_file.name for pdf_file in pdf_files]}")

    all_chunks: List[Dict[str, Any]] = []
    for pdf_path in pdf_files:
        pages = extract_text_from_pdf(pdf_path)
        doc_chunks = chunk_document_pages(pages, pdf_path.name)
        print(f"{pdf_path.name}: {len(doc_chunks)} clause/heading chunks extracted")
        all_chunks.extend(doc_chunks)

    print(f"Total chunks across all documents: {len(all_chunks)}")

    encode_batch = _load_batch_encoder(DEFAULT_MODEL)

    client = get_qdrant_client()
    collections = [collection.name for collection in client.get_collections().collections]
    if COLLECTION_NAME in collections:
        print(f"Recreating collection '{COLLECTION_NAME}' ...")
        client.delete_collection(collection_name=COLLECTION_NAME)
    print(f"Creating collection '{COLLECTION_NAME}' ...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
    )

    print("Encoding chunks and uploading to Qdrant ...")
    batch_size = 64
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        texts = [item["text"] for item in batch]
        if (i // batch_size) % 10 == 0:
            print(f"  encoding {i}/{len(all_chunks)} ...")
        embeddings = encode_batch(texts)

        points = [
            PointStruct(
                id=i + offset,
                vector=embeddings[offset].tolist(),
                payload={
                    "text": item["text"],
                    "source": item["source"],
                    "doc_type": item["doc_type"],
                    "section": item.get("section", ""),
                    "page": item["page"],
                    "chunk_id": item["chunk_id"],
                },
            )
            for offset, item in enumerate(batch)
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points)

    info = client.get_collection(collection_name=COLLECTION_NAME)
    print(f"Ingested {len(all_chunks)} chunks into '{COLLECTION_NAME}'")
    print(f"Collection '{COLLECTION_NAME}' points count: {info.points_count}")
    return len(all_chunks)


if __name__ == "__main__":
    ingest_directory()
