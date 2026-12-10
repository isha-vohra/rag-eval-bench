"""Deterministic document chunking utilities."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """Represents a slice of a source document."""

    chunk_id: str
    doc_id: str
    index: int
    text: str
    char_start: int
    char_end: int


def chunk_text(
    doc_id: str,
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[Chunk]:
    """Split text into overlapping character windows, snapping to whitespace when possible.

    Raises:
        ValueError: If doc_id is empty, chunk_size <= 0, overlap < 0, or overlap >= chunk_size.
    """
    if not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[Chunk] = []
    start = 0
    index = 0
    n = len(cleaned)

    while start < n:
        raw_end = min(start + chunk_size, n)
        end = raw_end

        # Prefer breaking on whitespace so words aren't split mid-token,
        # unless no whitespace exists in the second half of the window.
        if raw_end < n:
            split_pos = cleaned.rfind(" ", start + chunk_size // 2, raw_end)
            if split_pos > start:
                end = split_pos

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::chunk-{index}",
                    doc_id=doc_id,
                    index=index,
                    text=segment,
                    char_start=start,
                    char_end=end,
                )
            )
            index += 1

        if end >= n:
            break

        next_start = max(end - overlap, start + 1)
        # Advance past leading spaces so chunks start cleanly on a token.
        while next_start < n and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks
