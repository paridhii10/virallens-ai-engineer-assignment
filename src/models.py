from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    page_start: int
    page_end: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "DocumentChunk":
        return cls(
            chunk_id=value["chunk_id"],
            source=value["source"],
            page_start=int(value["page_start"]),
            page_end=int(value["page_end"]),
            text=value["text"],
        )
