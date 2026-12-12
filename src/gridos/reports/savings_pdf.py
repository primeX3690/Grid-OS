"""Render the savings report to a standalone PDF with the standard library."""
from __future__ import annotations

from io import BytesIO
from textwrap import wrap


def _pdf_text(value: object) -> str:
    text = str(value).replace("₹", "INR ").replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return " ".join(text.split())


def _money(value: float | None) -> str:
    return "Unavailable" if value is None else f"INR {value:,.2f}"


def report_pdf(result: dict) -> bytes:
    """Render a paginated executive report. Monetary values use the ISO code INR."""
    before, after = result["baseline"], result["optimized"]
    investment = result.get("investment")
    rows = list(zip(before["months"], after["months"]))
    pages = []
    for offset in range(0, max(1, len(rows)), 17):
        commands = ["0.07 0.16 0.23 rg 0 732 595 110 re f"]

        def text(x, y, content, size=10, bold=False, color="0.07 0.16 0.23"):
            font = "F2" if bold else "F1"
            commands.append(f"{color} rg BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({_pdf_text(content)}) Tj ET")

        text(38, 801, "GRID-OS", 12, True, "0.54 0.92 0.86")
        text(38, 767, "Before-vs-After Savings Report", 24, True, "1 1 1")
        text(38, 748, "Historical energy and demand simulation", 10, False, "0.84 0.91 0.94")
        text(38, 710, f"{result['start_ist'][:10]} to {result['end_ist_exclusive'][:10]} (IST, end exclusive)")
        for i, line in enumerate(wrap(result["tariff_reference"], 93)[:2]):
            text(38, 692 - 13 * i, line)
        for i, (label, value) in enumerate((
            ("Period savings", _money(result["savings_inr"])),
            ("Peak kVA shaved", f'{result["peak_kva_shaved"]:,.2f} kVA'),
            ("Savings per year", _money(result.get("annual_savings_inr"))),
        )):
            x = 38 + i * 172
            commands.append(f"0.92 0.96 0.97 rg {x} 614 159 45 re f")
            text(x + 9, 643, label, 9)
            text(x + 9, 625, value, 12, True)
        text(38, 592, result.get("annual_basis") or "Annual savings require a complete billing month.")
        roi = f'{investment["first_year_roi_pct"]:,.2f}%' if investment else "Unavailable"
        payback = investment.get("simple_payback_years") if investment else None
        text(38, 574, f"First-year ROI {roi}   |   Simple payback {payback if payback is not None else 'unavailable'}"
             + (" years" if payback is not None else ""))
        text(38, 556, f"MD penalties avoided {_money(result.get('md_penalties_avoided_inr'))} "
             f"   |   DSM penalties avoided {_money(result.get('dsm_penalties_avoided_inr'))}")
        text(38, 524, "MONTHLY COMPARISON", 11, True)
        columns = (38, 133, 237, 343, 451)
        headings = ("Billing month", "Baseline kVA", "Optimized kVA", "Baseline INR", "Optimized INR")
        for x, heading in zip(columns, headings):
            text(x, 504, heading, 9, True)
        for i, (base, opt) in enumerate(rows[offset:offset + 17]):
            y = 484 - i * 20
            if i % 2 == 0:
                commands.append(f"0.94 0.97 0.98 rg 36 {y - 6} 523 17 re f")
            values = (base["month"], f'{base["peak_kva"]:,.2f}', f'{opt["peak_kva"]:,.2f}',
                      f'{base["total_inr"]:,.2f}', f'{opt["total_inr"]:,.2f}')
            for x, value in zip(columns, values):
                text(x, y, value, 10)
        text(38, 114, "Modeled values depend on the meter coverage, tariff, and dispatch assumptions.", 9)
        text(38, 99, "Annual estimates from fewer than 12 months extrapolate the observed complete months.", 9)
        text(38, 84, "First-year ROI uses annual bill savings less annual OPEX, divided by CAPEX.", 9)
        if result.get("sample_profile"):
            text(38, 69, f"Synthetic demonstration data: {result['sample_profile'].replace('_', ' ')}.", 9, True)
        text(38, 50, f"Grid-OS | {result['sample_minutes']}-minute intervals | Page {len(pages) + 1}", 9)
        pages.append(("\n".join(commands) + "\n").encode("cp1252", errors="replace"))

    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"]
    children = []
    for stream in pages:
        page_id = len(objects) + 1
        children.append(f"{page_id} 0 R")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                       f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {page_id + 1} 0 R >>".encode())
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"endstream")
    objects[1] = f"<< /Type /Pages /Count {len(pages)} /Kids [{' '.join(children)}] >>".encode()
    output = BytesIO()
    output.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(output.tell())
        output.write(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    cross_reference = output.tell()
    output.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        output.write(f"{offset:010} 00000 n \n".encode())
    output.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{cross_reference}\n%%EOF\n".encode())
    return output.getvalue()
