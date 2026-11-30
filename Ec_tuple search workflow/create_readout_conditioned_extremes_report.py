#!/usr/bin/env python3
"""Create the current report for the 5.9/6.1 GHz paired-extremes campaign."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "output/pdf"
PDF = OUT / "current_fixed_a_strict_4d_campaign_report.pdf"
CAMPAIGN = HERE / "readout_conditioned_extremes_5p90_6p10_2026-11-20"
FOUR_D = CAMPAIGN / "four_dimensional_neighborhoods"
CROSS = FOUR_D / "selected_tuple_240_158_172_242_cross_sections"
SELECTED = [240, 158, 172, 242]


def image(path: Path, width=174 * mm, max_height=220 * mm):
    with PILImage.open(path) as source:
        w, h = source.size
    height = width * h / w
    if height > max_height:
        height = max_height
        width = height * w / h
    return Image(str(path), width=width, height=height)


def table(rows, widths):
    body = [[Paragraph(str(v), STYLES["TableHead"] if i == 0 else STYLES["TableCell"]) for v in row]
            for i, row in enumerate(rows)]
    result = Table(body, colWidths=widths, repeatRows=1, hAlign="CENTER")
    result.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#81909a")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#173f5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef4f7")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return result


def selected_row(name: str):
    with (FOUR_D / name).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if json.loads(row["ec_tuple_mhz"]) == SELECTED:
                return row
    raise RuntimeError(f"selected tuple missing from {name}")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#687680"))
    canvas.drawString(17 * mm, 9 * mm, "Readout-conditioned paired-extremes EC campaign")
    canvas.drawRightString(A4[0] - 17 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER, fontSize=21, leading=25, textColor=colors.HexColor("#17324d"), spaceAfter=8))
styles.add(ParagraphStyle(name="Subtitle", parent=styles["BodyText"], alignment=TA_CENTER, fontSize=10.5, leading=14, textColor=colors.HexColor("#52636f"), spaceAfter=12))
styles.add(ParagraphStyle(name="Body2", parent=styles["BodyText"], fontSize=9.3, leading=13, spaceAfter=6))
styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontSize=10, leading=14, backColor=colors.HexColor("#e7f1f6"), borderColor=colors.HexColor("#6e9bb7"), borderWidth=.7, borderPadding=8, spaceAfter=8))
styles.add(ParagraphStyle(name="Warning", parent=styles["BodyText"], fontSize=9.2, leading=13, backColor=colors.HexColor("#fff2d5"), borderColor=colors.HexColor("#d29b3d"), borderWidth=.7, borderPadding=7, spaceAfter=8))
styles.add(ParagraphStyle(name="TableCell", parent=styles["BodyText"], fontSize=7.4, leading=9.1))
styles.add(ParagraphStyle(name="TableHead", parent=styles["TableCell"], textColor=colors.white, fontName="Helvetica-Bold"))
STYLES = styles


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((FOUR_D / "summary.json").read_text())
    cross = json.loads((CROSS / "summary.json").read_text())
    best = selected_row("best_case_4d_centers.csv")
    worst = selected_row("worst_case_4d_centers.csv")
    bc = cross["branches"]["best_case"]["center_from_fixed_a"]
    wc = cross["branches"]["worst_case"]["center_from_fixed_a"]
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=17*mm, rightMargin=17*mm,
                            topMargin=15*mm, bottomMargin=15*mm,
                            title="Readout-Conditioned Paired-Extremes EC Campaign")
    story = [
        Spacer(1, 18*mm),
        Paragraph("Readout-Conditioned Paired-Extremes EC Campaign", styles["ReportTitle"]),
        Paragraph("Split cavities at 5.9/6.1 GHz, best- and worst-anchor gate branches, and 4D neighborhood selection", styles["Subtitle"]),
        Spacer(1, 7*mm),
        Paragraph("Executive summary", styles["Heading1"]),
        Paragraph("This campaign conditions the rail-B gate grid on the independently generated rail-B idle-readout feasible set. Rail-A and rail-B cavity frequencies are asserted as 5.9 and 6.1 GHz throughout. Every retained rail-B point stores both the production minimum-aggregate-S1 branch with ranked fidelity fallback and a maximum-aggregate-S1 diagnostic branch without fallback.", styles["Body2"]),
        Paragraph("The newly selected tuple is <b>EC=(240,158,172,242) MHz</b>. It is a complete 233-point, 5 MHz 4D-neighborhood center in both branches, has low and locally smooth required coupling, and passes the pointwise gate, clearance, downward-tuning and idle-readout requirements. This campaign intentionally does not perform fixed-hardware reconciliation.", styles["Callout"]),
        table([
            ["Campaign item", "Current setting"], ["Cavity frequencies", "Rail A 5.9 GHz; rail B 6.1 GHz"],
            ["Rail-B gate domain", "Independent rail-B idle-readout validated_pass rows only"],
            ["Gate branches", "Minimum-S1 + fallback; maximum-S1 diagnostic"],
            ["Hard fidelity", "Raw >95%; post-selected >99.9% at every neighborhood point"],
            ["Trajectory", "Successful non-boundary calibration; downward B tuning; idle clearance >200 MHz"],
            ["Neighborhood", "233 lattice points in a 5 MHz 4D ball"], ["Selected tuple", "(240,158,172,242) MHz"],
        ], [58*mm, 105*mm]),
        Spacer(1, 7*mm), Paragraph("Interpretation boundary", styles["Heading2"]),
        Paragraph("This is a readout-conditioned computational study: no post-hoc readout/gate overlay is needed because only readout-feasible rail-B rows were evaluated. It is not a reconciled-hardware or resonator-inclusive full-network certification.", styles["Warning"]),
        PageBreak(),
        Paragraph("1. Current workflow and 4D acceptance", styles["Heading1"]),
        table([
            ["Stage", "Rule"],
            ["Idle readout", "Stored feasible readout witnesses for both rails; cavity provenance 5.9/6.1 GHz"],
            ["Rail-A anchors", "Five fractional samples from the connected readout-valid operating-frequency component"],
            ["Best branch", "Minimum aggregate S1 across anchors with ranked fidelity fallback"],
            ["Worst branch", "Maximum aggregate S1 among screened anchors; one fidelity attempt, no fallback"],
            ["CZ screen", "Aggregate S1 screens all logical inputs; phase-pi calibration and actual fidelity decide acceptance"],
            ["4D center", "All 233 points pass readout, calibration, fidelity, downward tuning and >200 MHz clearance"],
            ["Smoothness", "Relative neighborhood J_req spread <=15%; source and anchor sameness are diagnostics, not hard rules"],
            ["Excluded stage", "No fixed-hardware reconciliation"],
        ], [48*mm, 114*mm]),
        Spacer(1, 6*mm), image(FOUR_D/"paired_best_worst_4d_neighborhood_projections.png", 174*mm, 118*mm),
        PageBreak(),
        Paragraph("2. Selected-tuple neighborhood", styles["Heading1"]),
        Paragraph("The selected tuple survives the same hard-valid 4D construction in both branches. Anchor and CZ-source continuity were not required by the campaign selection rule; nevertheless, the saved neighborhood uses logical source 10 throughout both branches. The anchor changes within the neighborhood because each fabricated EC tuple may select its own validated operating point.", styles["Body2"]),
        table([
            ["Neighborhood metric", "Best branch", "Worst diagnostic"],
            ["Robustness radius", f"{float(best['four_dimensional_robustness_radius_mhz']):.1f} MHz", f"{float(worst['four_dimensional_robustness_radius_mhz']):.1f} MHz"],
            ["Minimum raw fidelity", f"{100*float(best['neighborhood_minimum_raw_fidelity']):.4f}%", f"{100*float(worst['neighborhood_minimum_raw_fidelity']):.4f}%"],
            ["Minimum post-selected fidelity", f"{100*float(best['neighborhood_minimum_postselected_fidelity']):.5f}%", f"{100*float(worst['neighborhood_minimum_postselected_fidelity']):.5f}%"],
            ["Minimum idle clearance", f"{float(best['neighborhood_minimum_clearance_mhz']):.1f} MHz", f"{float(worst['neighborhood_minimum_clearance_mhz']):.1f} MHz"],
            ["Median rail-B tuning", f"{float(best['neighborhood_median_tuning_mhz']):.1f} MHz", f"{float(worst['neighborhood_median_tuning_mhz']):.1f} MHz"],
            ["J_req min / median / max", f"{float(best['neighborhood_minimum_j_req_mhz']):.3f} / {float(best['neighborhood_median_j_req_mhz']):.3f} / {float(best['neighborhood_maximum_j_req_mhz']):.3f} MHz", f"{float(worst['neighborhood_minimum_j_req_mhz']):.3f} / {float(worst['neighborhood_median_j_req_mhz']):.3f} / {float(worst['neighborhood_maximum_j_req_mhz']):.3f} MHz"],
            ["Relative J_req spread", f"{100*float(best['neighborhood_relative_j_req_spread']):.2f}%", f"{100*float(worst['neighborhood_relative_j_req_spread']):.2f}%"],
            ["Logical sources", best['logical_sources_in_neighborhood'], worst['logical_sources_in_neighborhood']],
        ], [55*mm, 54*mm, 54*mm]),
        Spacer(1, 6*mm),
        Paragraph(f"Campaign scale: {summary['branches']['best_case']['complete_5mhz_center_count']:,} complete best-branch centers and {summary['branches']['worst_case']['complete_5mhz_center_count']:,} complete worst-diagnostic centers before final tuple choice.", styles["Callout"]),
        PageBreak(),
        Paragraph("3. Best-branch cross-sections", styles["Heading1"]),
        Paragraph("The upper row fixes rail A at (240,158) MHz and scans the rail-B readout-conditioned grid. The lower row fixes rail B at (172,242) MHz and scans rail A. Columns show selected CZ partner, J_req, raw fidelity and post-selected fidelity. The star marks the adopted tuple; the dashed circle shows the 5 MHz rail-plane cross-section.", styles["Body2"]),
        image(CROSS/"best_case_selected_tuple_cz_jreq_fidelity_cross_sections.png", 174*mm, 160*mm), Spacer(1, 4*mm),
        table([["Best-branch center", "Value"], ["Selected anchor", bc['anchor_id']], ["CZ partner", f"{bc['source']} -> B20-like |~0020>"], ["J_req/h", f"{bc['j_req_mhz']:.4f} MHz"], ["Raw fidelity", f"{bc['raw_percent']:.4f}%"], ["Post-selected fidelity", f"{bc['post_percent']:.5f}%"], ["Idle clearance / B tuning", f"{bc['clearance_mhz']:.1f} / {bc['tuning_mhz']:.1f} MHz"]], [72*mm, 90*mm]),
        PageBreak(),
        Paragraph("4. Worst-anchor diagnostic cross-sections", styles["Heading1"]),
        Paragraph("The same orthogonal cross-sections are shown for the maximum-S1 diagnostic. This branch is a stress test of anchor choice, not the production selection policy. The selected tuple remains hard-valid and stays in the same low-J local region.", styles["Body2"]),
        image(CROSS/"worst_case_selected_tuple_cz_jreq_fidelity_cross_sections.png", 174*mm, 160*mm), Spacer(1, 4*mm),
        table([["Worst-diagnostic center", "Value"], ["Selected anchor", wc['anchor_id']], ["CZ partner", f"{wc['source']} -> B20-like |~0020>"], ["J_req/h", f"{wc['j_req_mhz']:.4f} MHz"], ["Raw fidelity", f"{wc['raw_percent']:.4f}%"], ["Post-selected fidelity", f"{wc['post_percent']:.5f}%"], ["Idle clearance / B tuning", f"{wc['clearance_mhz']:.1f} / {wc['tuning_mhz']:.1f} MHz"]], [72*mm, 90*mm]),
        PageBreak(),
        Paragraph("5. Recommendation and retained artifacts", styles["Heading1"]),
        Paragraph("Use EC=(240,158,172,242) MHz as the current selected tuple for the 5.9/6.1 GHz readout-conditioned paired-extremes campaign. It combines a 10 MHz saved-data radius in both branches, approximately 3.4-3.5 MHz neighborhood-median J_req, one logical source across each neighborhood, and comfortable fidelity and idle-clearance margins.", styles["Callout"]),
        Paragraph("The production interpretation remains the minimum-S1 branch. The maximum-S1 branch quantifies anchor-choice sensitivity. Neither branch includes fixed-hardware reconciliation, and resonator-inclusive full-network validation remains external to this campaign.", styles["Warning"]),
        table([
            ["Artifact", "Repository-relative location"],
            ["Campaign root", "Ec_tuple search workflow/readout_conditioned_extremes_5p90_6p10_2026-11-20/"],
            ["4D summary", ".../four_dimensional_neighborhoods/summary.json"],
            ["Best/worst center tables", ".../four_dimensional_neighborhoods/*_case_4d_centers.csv"],
            ["Selected cross-sections", ".../selected_tuple_240_158_172_242_cross_sections/"],
            ["Campaign history", "Ec_tuple search workflow/SIMULATION_CAMPAIGN_EVOLUTION.md"],
            ["Implementation authority", "Ec_tuple search workflow/DEVELOPMENT_MEMORY.md"],
        ], [51*mm, 111*mm]),
    ]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(json.dumps({"pdf": str(PDF), "pages_expected": 6}, indent=2))


if __name__ == "__main__":
    main()
