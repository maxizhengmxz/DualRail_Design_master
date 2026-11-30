#!/usr/bin/env python3
"""Assemble the current hardware design and completed robustness report."""

import json
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "output/pdf/current-ec240-158-172-242-hardware-design-report.pdf"
ROBUSTNESS_ROOT = ROOT / "Gnd-coupler+Floating-T/output/ec240-158-172-242-tied-p010-robustness-500-20261124/campaign/report"
ROBUSTNESS = ROBUSTNESS_ROOT / "robustness-summary-20261124-082554.pdf"
SUMMARY = ROBUSTNESS_ROOT / "summary.json"
OUT = ROOT / "output/pdf/current-ec240-158-172-242-combined-design-and-robustness-report.pdf"
DIVIDER = ROOT / "tmp/pdfs/current-ec-robustness-divider.pdf"

BLUE = colors.HexColor("#173F5F")
TEAL = colors.HexColor("#167D8D")
PALE = colors.HexColor("#EAF2F5")
GRAY = colors.HexColor("#475467")


def divider(summary):
    DIVIDER.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title = ParagraphStyle("TitleX", parent=styles["Title"], fontName="Helvetica-Bold",
                           fontSize=24, leading=29, textColor=BLUE, spaceAfter=12)
    sub = ParagraphStyle("SubX", parent=styles["BodyText"], fontSize=10, leading=15,
                         textColor=GRAY, spaceAfter=12)
    note = ParagraphStyle("NoteX", parent=styles["BodyText"], fontSize=9, leading=13,
                          textColor=GRAY, backColor=PALE, borderPadding=7, spaceBefore=10)
    doc = SimpleDocTemplate(str(DIVIDER), pagesize=A4, leftMargin=22*mm, rightMargin=22*mm,
                            topMargin=32*mm, bottomMargin=24*mm)
    rows = [
        ["Robustness quantity", "Result"],
        ["Independent samples completed", f"{summary['processed']} / {summary['total']}"],
        ["Rail-A readout failures", str(summary["A_failed"])],
        ["Rail-B readout failures", str(summary["B_failed"])],
        ["Physical OFF point found", f"{summary['off_found']} / {summary['processed']}"],
        ["Phase-pi gate found", f"{summary['gate_found']} / {summary['processed']}"],
        ["Finite best-available gate diagnostic", f"{summary['gate_best_available']} / {summary['processed']}"],
        ["Readout-rejected samples retaining a gate", str(summary["readout_rejected_with_gate"])],
    ]
    table = Table(rows, colWidths=[91*mm, 61*mm], hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9), ("LEADING", (0, 0), (-1, -1), 12),
        ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#98A2B3")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    for row in range(2, len(rows), 2):
        commands.append(("BACKGROUND", (0, row), (-1, row), PALE))
    table.setStyle(TableStyle(commands))
    story = [
        Spacer(1, 22*mm),
        Paragraph("Part II", sub),
        Paragraph("Fabrication Robustness", title),
        Paragraph("Tied p = 0.1 hardware | 500 independent capacitor and resonator-frequency samples", sub),
        Spacer(1, 8*mm), table,
        Paragraph("The following thirteen pages preserve the complete generated robustness report: sampling policy, readout acceptance and rescue outcomes, CZ/OFF statistics, deviation-conditioned fidelity, residual couplings, correlation diagnostics and resonator-frequency dependence.", note),
    ]
    doc.build(story)


def main():
    summary = json.loads(SUMMARY.read_text())
    divider(summary)
    writer = PdfWriter()
    for source in (DESIGN, DIVIDER, ROBUSTNESS):
        reader = PdfReader(str(source))
        for page in reader.pages:
            writer.add_page(page)
    writer.add_metadata({
        "/Title": "Current EC Tuple, Hardware Design and Robustness",
        "/Subject": "EC=(240,158,172,242) design with tied-p comparison and 500-run p=0.1 robustness study",
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("wb") as handle:
        writer.write(handle)
    print(OUT)


if __name__ == "__main__":
    main()
