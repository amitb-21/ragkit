"""Writes the sample PDFs in tests/fixtures/docs, built by hand (no PDF library needed).

- expenses.pdf: two pages, paragraphs separated by vertical space.
- split-paragraph.pdf: three pages; a paragraph runs over the first page break (must merge),
  and an unfinished line before the second page break is followed by a capital (must not).

Run once with ``python tests/fixtures/make_sample_pdf.py``; the output is committed. Paragraphs
are separated by extra vertical space and some paragraphs wrap over two lines, which is how the
loader tells paragraph ends from soft line breaks.
"""

from __future__ import annotations

from pathlib import Path

LINE = 14  # points between lines of one paragraph
GAP = 30  # points between paragraphs

EXPENSES: list[list[list[str]]] = [
    [
        ["Expense Policy"],
        [
            "Employees may claim travel expenses when the trip was approved in advance by",
            "their manager.",
        ],
        ["Meals are reimbursed up to 40 euros per day."],
    ],
    [
        [
            "Receipts must be uploaded within 30 days of the trip, unless the employee was",
            "on leave, in which case the deadline moves to 30 days after returning.",
        ],
        ["Questions go to the finance team."],
    ],
]


SPLIT: list[list[list[str]]] = [
    [
        ["Travel Rules"],
        [
            "The reimbursement limit applies to all travel booked through the portal and covers",
            "flights, trains and",
        ],
    ],
    [
        ["local transport, as long as receipts are attached."],
        ["Hotel stays need approval."],
        ["See the annex for details"],
    ],
    [
        ["Annex A lists the approved hotels."],
        ["Questions go to finance."],
    ],
]


def _escape(text: str) -> str:
    backslash = chr(92)
    for char in (backslash, "(", ")"):
        text = text.replace(char, backslash + char)
    return text


def _content_stream(paragraphs: list[list[str]]) -> bytes:
    parts = ["BT", "/F1 11 Tf"]
    y = 740.0
    for paragraph in paragraphs:
        for line in paragraph:
            parts.append(f"1 0 0 1 72 {y:.1f} Tm ({_escape(line)}) Tj")
            y -= LINE
        y -= GAP - LINE
    parts.append("ET")
    return "\n".join(parts).encode("latin-1")


def build(pages: list[list[list[str]]]) -> bytes:
    objects: list[bytes] = []
    n_pages = len(pages)
    font_id = 3 + 2 * n_pages
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    for i, paragraphs in enumerate(pages):
        page_id = 3 + 2 * i
        content_id = page_id + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode()
        )
        stream = _content_stream(paragraphs)
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


if __name__ == "__main__":
    docs = Path(__file__).parent / "docs"
    for name, pages in (("expenses.pdf", EXPENSES), ("split-paragraph.pdf", SPLIT)):
        (docs / name).write_bytes(build(pages))
        print(f"wrote {docs / name}")
