#!/usr/bin/env python3
"""Build the combined EC-tuple, hardware, tied-p, and robustness report."""

from __future__ import annotations

import json
from pathlib import Path

import fitz
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf"
APPENDIX = OUT / "ec-tuple-hardware-appendix.pdf"
FINAL = OUT / "ec-tuple-and-hardware-design-report.pdf"

ECROOT = ROOT / "Ec_tuple search workflow/g10_corrected_cavity_A158_240_2026-11-17"
HROOT = ROOT / "Gnd-coupler+Floating-T/output"
ROBUST = HROOT / "robustness-original-combined-1000x5pct-20261120"
P01 = HROOT / "tied-p010-coupler-own50-158-240-158-226-20261123/result.json"
PMULTI = HROOT / "tied-p020-050-coupler-own50-158-240-158-226-20261123/result.json/result.json"
PCOMP = HROOT / "tied-p020-050-own50-off10p1-validation-20261123/diagnostic-comparison.json"
DIAGRAMS = ROOT / "tmp/pdfs/tied-p-hardware-circuit-diagrams.pdf"

BLUE = colors.HexColor("#173F5F")
TEAL = colors.HexColor("#167D8D")
PALE = colors.HexColor("#EAF2F5")
ORANGE = colors.HexColor("#D97706")
RED = colors.HexColor("#B42318")
GRAY = colors.HexColor("#475467")


def load(path):
    return json.loads(Path(path).read_text())


def table(rows, widths, header=True, font=7.4):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold" if header else "Helvetica"),
        ("BACKGROUND", (0, 0), (-1, 0), BLUE if header else colors.white),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white if header else colors.black),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("LEADING", (0, 0), (-1, -1), font + 2),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#98A2B3")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        for r in range(1, len(rows)):
            if r % 2 == 0:
                style.append(("BACKGROUND", (0, r), (-1, r), PALE))
    t.setStyle(TableStyle(style))
    return t


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D0D5DD"))
    canvas.line(0.65 * inch, 0.55 * inch, 7.85 * inch, 0.55 * inch)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(GRAY)
    canvas.drawString(0.65 * inch, 0.36 * inch, "Dual-rail EC tuple and hardware design")
    canvas.drawRightString(7.85 * inch, 0.36 * inch, f"Page {doc.page}")
    canvas.restoreState()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleX", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=25, leading=29, textColor=BLUE, alignment=TA_CENTER, spaceAfter=14))
    styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], fontSize=11, leading=15, textColor=GRAY, alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="H1X", parent=styles["Heading1"], fontSize=17, leading=21, textColor=BLUE, spaceBefore=4, spaceAfter=10))
    styles.add(ParagraphStyle(name="H2X", parent=styles["Heading2"], fontSize=11.5, leading=14, textColor=TEAL, spaceBefore=9, spaceAfter=5))
    styles.add(ParagraphStyle(name="BodyX", parent=styles["BodyText"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1D2939"), spaceAfter=7))
    styles.add(ParagraphStyle(name="Note", parent=styles["BodyText"], fontSize=8.5, leading=12, textColor=GRAY, backColor=PALE, borderPadding=7, spaceBefore=6, spaceAfter=8))
    styles.add(ParagraphStyle(name="Warn", parent=styles["BodyText"], fontSize=8.5, leading=12, textColor=RED, backColor=colors.HexColor("#FEF3F2"), borderPadding=7, spaceBefore=6, spaceAfter=8))

    p01 = load(P01)
    pm = load(PMULTI)
    comp = load(PCOMP)["candidates"]
    robust = load(ROBUST / "report/summary.json")
    recon = load(ECROOT / "fixed_hardware_reconciliation/summary.json")
    recs = {0.1: p01["records"][0]}
    recs.update({round(float(r["self_fraction"]), 1): r for r in pm["records"]})
    diagram_images = {}
    diagram_tmp = ROOT / "tmp/pdfs/combined-tied-p-diagrams"
    diagram_tmp.mkdir(parents=True, exist_ok=True)
    if DIAGRAMS.exists():
        dd = fitz.open(DIAGRAMS)
        for index, p in enumerate(sorted(recs)):
            # Crop to the circuit itself; its design table is rebuilt below with
            # full-precision values from the same machine-readable record.
            pix = dd[index].get_pixmap(matrix=fitz.Matrix(1.8, 1.8), clip=fitz.Rect(28, 65, 764, 405), alpha=False)
            target = diagram_tmp / f"p-{p:.1f}.png"
            pix.save(target)
            diagram_images[p] = target

    story = [Spacer(1, 0.75 * inch), Paragraph("EC Tuple Selection and<br/>Hardware Design", styles["TitleX"]),
             Paragraph("Grounded coupler + floating transmons | consolidated design record", styles["Sub"]),
             Spacer(1, 0.35 * inch),
             table([["Selected loaded EC tuple", "A1 = 158 MHz   A2 = 240 MHz   B1 = 158 MHz   B2 = 226 MHz"],
                    ["Readout intervals", "Rail A: 5.8-6.0 GHz   Rail B: 6.0-6.2 GHz"],
                    ["Tied-p redesigns", "p = 0.10, 0.20, 0.30, 0.40, 0.50"],
                    ["Robustness campaign", f"{robust['processed']} / {robust['total']} samples processed"]], [1.65*inch, 5.05*inch], header=False, font=9),
             Spacer(1, 0.25 * inch),
             Paragraph("Purpose", styles["H2X"]),
             Paragraph("This report joins the selected EC tuple, its readout/XM-CZ reconciliation, the nominal explicit hardware realization, tied-p electrostatic redesigns, completed seven-mode diagnostics, and the earlier 1,000-sample capacitor-variation campaign. It is a new combined report; no source artifact was modified.", styles["BodyX"]),
             Paragraph("Certification note", styles["H2X"]),
             Paragraph("The nominal design has a completed robustness campaign. The tied-p candidates are preserved as diagnostics, not certified final hardware: their OFF and gate fixed-control basis checks did not meet the configured convergence tolerances.", styles["Warn"]), PageBreak()]

    story += [Paragraph("1. EC tuple selection", styles["H1X"]),
              Paragraph("The selected tuple is ordered physically as A1, A2, B1, B2. The Rail-A anchor at 4.6 GHz was carried into the explicit hardware workflow. The isolated-pair targets are distinct from cavity-dressed readout splittings.", styles["BodyX"]),
              table([["Quantity", "Selected value", "Role"],
                     ["Loaded EC tuple", "158, 240, 158, 226 MHz", "Frozen rail charging energies"],
                     ["Rail-A bare f01", "4.606403, 4.600550 GHz", "Stationary idle/gate anchor"],
                     ["Rail-A isolated splitting", "145.805324 MHz", "Capacitor-fit target"],
                     ["Rail-A dressed splitting", "140.069218 MHz", "Readout diagnostic at 6.05 GHz"],
                     ["Rail-B isolated target", "80 MHz in EC search; 95.156292 MHz in final hardware source", "Workflow provenance differs"],
                     ["Gate intended coupling", "10 MHz", "Common intended-g screening basis"]], [2.15*inch, 2.05*inch, 2.5*inch], font=8),
              Paragraph("Reconciliation coverage", styles["H2X"]),
              table([["Overlay points", "Pass", "Fail", "Rail-A audit failures"],
                     [str(recon["overlay_points"]), str(recon["reconciled_pass"]), str(recon["reconciled_fail"]), str(recon["rail_a_audit_failures"])]], [1.55*inch]*4, font=8.5),
              Paragraph("The reconciliation scan contains both feasible and infeasible Rail-B points; it is not a claim that every scanned operating point works. The selected hardware path uses the reconciled target and then performs explicit five-/seven-mode validation.", styles["Note"])]
    plot = ECROOT / "gate_output/plots/readout_gate_overlay.pdf"
    if plot.exists():
        story += [Paragraph("Selected readout/gate overlay", styles["H2X"]), Paragraph("The original vector plot is retained in the source run; the combined report records its provenance rather than rasterizing it here.", styles["BodyX"])]
    story += [PageBreak(), Paragraph("2. Nominal explicit hardware", styles["H1X"]),
              Paragraph("The tied-p allocator uses the completed nominal seven-mode cell as its reference. The preserved targets include the four rail ECs, coupler EC, nine intended charging-matrix couplings, resonator frequencies, and intended resonator couplings.", styles["BodyX"]),
              table([["Hardware quantity", "Reference value"],
                     ["Loaded ECs (A1,A2,C,B1,B2)", "158, 240, 443.246030, 158, 226 MHz"],
                     ["Nominal p (A1,A2,B1,B2)", "0.13087, 0.88050, 0.10540, 0.11521"],
                     ["Nominal resonators", "rA = 5.884035 GHz; rB = 6.046874 GHz"],
                     ["Rail couplings J", "J_A1-A2 = -49.337789 MHz; J_B1-B2 = -27.190736 MHz"],
                     ["Active coupler links J", "J_A2-C = -195.889977 MHz; J_C-B1 = 208.253345 MHz"],
                     ["Direct bridge J", "J_A2-B1 = -15.228849 MHz"]], [2.4*inch, 4.3*inch], font=8.5),
              Paragraph("p is defined as Cs / (Cs + Cg_each/2), with equal pad-to-ground capacitances. The redesign changes the physical allocation while preserving the designated charging-matrix targets. Consequently, very large component-level movement can coexist with tiny target mismatch.", styles["Note"]),
              Paragraph("Tied-p allocation summary", styles["H2X"])]

    alloc_rows = [["p", "Coupler own", "A2 load", "B1 load", "Max component change", "RMS unintended g"]]
    for p in sorted(recs):
        r = recs[p]
        alloc_rows.append([f"{p:.1f}", f"{100*r['coupler_own_fraction']:.3f}%", f"{100*r['A2_full_branch_loading']:.3f}%", f"{100*r['B1_full_branch_loading']:.3f}%", f"{r['max_component_change_pct']:.1f}%", f"{r['rms_unintended_exchange_mhz']:.3f} MHz"])
    story += [table(alloc_rows, [0.45*inch, 0.95*inch, 0.82*inch, 0.82*inch, 1.35*inch, 1.35*inch], font=7.4), PageBreak(),
              Paragraph("3. Physical capacitance allocations", styles["H1X"]),
              Paragraph("All capacitances are in fF. The table emphasizes the rail pad self/ground allocation and principal intended links. Exact full cells remain in the machine-readable source records.", styles["BodyX"])]
    cap_rows = [["p", "Cs A1", "Cs A2", "Cs B1", "Cs B2", "Cg A1", "Cg A2", "Cg B1", "Cg B2"]]
    for p in sorted(recs):
        r = recs[p]; c=r["capacitors_ff"]; g=r["ground_each_ff"]
        cap_rows.append([f"{p:.1f}"]+[f"{c['self:'+x]:.2f}" for x in ("A1","A2","B1","B2")]+[f"{g[x]:.2f}" for x in ("A1","A2","B1","B2")])
    story += [table(cap_rows, [0.35*inch]+[0.72*inch]*8, font=6.8), Spacer(1, 0.18*inch)]
    link_rows = [["p", "A2-C", "C-B1", "A2-B1", "A1-A2", "B1-B2", "A1-rA", "A2-rA", "B1-rB", "B2-rB"]]
    for p in sorted(recs):
        c=recs[p]["capacitors_ff"]
        link_rows.append([f"{p:.1f}"]+[f"{c['link:'+str(i)]:.3f}" for i in range(9)])
    story += [table(link_rows, [0.32*inch]+[0.67*inch]*9, font=6.4),
              Paragraph("The 50% coupler-own minimum and OFF < 10.1 GHz are explicit relaxations from the original 55% and OFF < 10 GHz defaults. The intended EC/coupling constraints themselves were not relaxed in these allocations.", styles["Warn"])]

    validation_by_p = {0.1: {"off": 10.005550491835278, "fid": 0.9978776920, "survival": 0.9395818732, "leak": 0.2014023096, "ratio": 0.0760912231}}
    for x in comp:
        validation_by_p[round(x["p"], 1)] = {"off": x["post_idle_off_ghz"], "fid": x["postselected_cz_fidelity"], "survival": x["logical_survival"], "leak": x["worst_input_leakage"], "ratio": x["maximum_logical_ratio"]}
    for p in sorted(recs):
        r = recs[p]; c = r["capacitors_ff"]; g = r["ground_each_ff"]; v = validation_by_p[p]
        story += [PageBreak(), Paragraph(f"3.{int(round(p*10))} Tied p = {p:.1f} circuit and parameters", styles["H1X"])]
        if p in diagram_images:
            story += [Image(str(diagram_images[p]), width=6.75*inch, height=3.12*inch, kind="proportional"), Spacer(1, 0.08*inch)]
        detail_rows = [
            ["Group", "A1", "A2", "Coupler", "B1", "B2"],
            ["Cs (fF)", f"{c['self:A1']:.3f}", f"{c['self:A2']:.3f}", f"{c['self:C']:.3f}", f"{c['self:B1']:.3f}", f"{c['self:B2']:.3f}"],
            ["Cg/pad (fF)", f"{g['A1']:.3f}", f"{g['A2']:.3f}", "C2 ground", f"{g['B1']:.3f}", f"{g['B2']:.3f}"],
            ["Loaded EC (MHz)", f"{r['EC_A1_mhz']:.3f}", f"{r['EC_A2_mhz']:.3f}", f"{r['EC_C_mhz']:.3f}", f"{r['EC_B1_mhz']:.3f}", f"{r['EC_B2_mhz']:.3f}"],
        ]
        link_detail = [
            ["Physical link", "A1-A2", "A2-C", "C-B1", "A2-B1", "B1-B2"],
            ["Capacitance (fF)", f"{c['link:3']:.3f}", f"{c['link:0']:.3f}", f"{c['link:1']:.3f}", f"{c['link:2']:.3f}", f"{c['link:6']:.3f}"],
            ["Readout link", "A1-rA", "A2-rA", "B1-rB", "B2-rB", ""],
            ["Capacitance (fF)", f"{c['link:4']:.3f}", f"{c['link:5']:.3f}", f"{c['link:7']:.3f}", f"{c['link:8']:.3f}", ""],
        ]
        story += [table(detail_rows, [1.15*inch]+[1.1*inch]*5, font=7.2), Spacer(1,0.08*inch), table(link_detail, [1.15*inch]+[1.1*inch]*5, font=7.2),
                  Paragraph(f"Seven-mode diagnostic: OFF {v['off']:.6f} GHz; postselected CZ {v['fid']:.6f}; survival {v['survival']:.6f}; worst leakage {v['leak']:.6f}; max logical ratio {v['ratio']:.6f}. Basis certificate: fail.", styles["Warn"])]

    story += [PageBreak(), Paragraph("4. Seven-mode tied-p diagnostics", styles["H1X"])]
    rows=[["p", "OFF (GHz)", "Readout", "Postsel. CZ", "Survival", "Worst leak", "max |g/delta|", "Basis cert."]]
    # p=.1 is separate and fails gate target at approved bound
    rows.append(["0.1", "10.005550", "pass", "0.997878", "0.939582", "0.201402", "0.076091", "fail"])
    for c in comp:
        rows.append([f"{c['p']:.1f}", f"{c['post_idle_off_ghz']:.6f}", "pass", f"{c['postselected_cz_fidelity']:.6f}", f"{c['logical_survival']:.6f}", f"{c['worst_input_leakage']:.6f}", f"{c['maximum_logical_ratio']:.6f}", "fail"])
    story += [table(rows, [0.35*inch,0.78*inch,0.6*inch,0.82*inch,0.75*inch,0.75*inch,0.8*inch,0.65*inch], font=6.7),
              Paragraph("Interpretation", styles["H2X"]),
              Paragraph("At the approved ON lower boundary near 7.0001 GHz, p = 0.2-0.5 pass the requested postselected fidelity (>0.999), readout sweeps, and maximum unintended logical ratio (<0.2). p = 0.1 does not pass the approved-bound gate target, although below-7-GHz diagnostic points do. None of the five is certified because the fixed-control basis-convergence checks fail.", styles["BodyX"]),
              Paragraph("The OFF frequencies cluster at 10.004-10.006 GHz. This is inside the relaxed 10.1-GHz ceiling but outside the original strict <10-GHz default.", styles["Note"]), PageBreak(),
              Paragraph("5. Nominal 1,000-sample robustness campaign", styles["H1X"]),
              Paragraph("This campaign belongs to the original nominal hardware, not to the tied-p redesigns. Independent robustness campaigns would still be required before selecting a tied-p candidate for fabrication.", styles["Warn"]),
              table([["Metric", "Count", "Rate"],
                     ["Processed", str(robust['processed']), "100.0%"],
                     ["Rail-A readout failures", str(robust['A_failed']), f"{100*robust['A_failed']/robust['total']:.1f}%"],
                     ["Rail-B readout failures", str(robust['B_failed']), f"{100*robust['B_failed']/robust['total']:.1f}%"],
                     ["OFF root found", str(robust['off_found']), f"{100*robust['off_found']/robust['total']:.1f}%"],
                     ["Gate target found", str(robust['gate_found']), f"{100*robust['gate_found']/robust['total']:.1f}%"],
                     ["Best gate available", str(robust['gate_best_available']), f"{100*robust['gate_best_available']/robust['total']:.1f}%"],
                     ["Readout rejected after gate", str(robust['readout_rejected_with_gate']), f"{100*robust['readout_rejected_with_gate']/robust['total']:.1f}%"]], [2.7*inch,1.25*inch,1.25*inch], font=8.5),
              Paragraph("Campaign scope", styles["H2X"]),
              Paragraph("The campaign combines 1,000 capacitor-variation samples at the configured 5% scale. Summary counts establish broad solver/readout success, but they do not transfer automatically to a different tied-p physical allocation.", styles["BodyX"])]
    for img, cap in [(ROBUST/"report/fidelity-vs-max-deviation-pdf.png", "Gate fidelity versus maximum capacitor deviation"), (ROBUST/"report/logical-off-couplings-vs-max-deviation-pdf.png", "OFF logical couplings versus maximum capacitor deviation")]:
        if img.exists():
            story += [Spacer(1,0.08*inch), Image(str(img), width=6.5*inch, height=3.25*inch, kind="proportional"), Paragraph(cap, styles["Sub"]), PageBreak()]
    story += [Paragraph("6. Decision summary", styles["H1X"]),
              table([["Item", "Current conclusion"],
                     ["Selected EC tuple", "158 / 240 / 158 / 226 MHz remains the common rail target."],
                     ["Nominal hardware", "Has the completed 1,000-sample robustness campaign."],
                     ["p = 0.1", "Electrostatically matched; approved-bound gate misses fidelity; basis diagnostics unconverged."],
                     ["p = 0.2-0.5", "Readout and headline gate thresholds pass; basis diagnostics remain unconverged."],
                     ["Best headline survival", "p = 0.4 (0.974452), but max logical ratio is close to the 0.2 limit."],
                     ["Best headline spectator margin", "p = 0.2 or 0.3 (max ratio about 0.077); p = 0.3 has the highest postselected fidelity."],
                     ["Next required work", "Resolve seven-mode basis convergence, then run a fresh tied-p robustness campaign."]], [1.75*inch,4.95*inch], font=8.2),
              Paragraph("No tied-p design should be labeled final solely from the headline table. The recorded numerical-convergence failures are part of the result, not optional warnings.", styles["Warn"]),
              Paragraph("Source provenance", styles["H2X"]),
              Paragraph("EC tuple: g10_corrected_cavity_A158_240_2026-11-17. Nominal robustness: robustness-original-combined-1000x5pct-20261120. Tied-p allocation: tied-p010... and tied-p020-050.... Seven-mode validation: tied-p010-own50-off10p1-validation-20261123 and tied-p020-050-own50-off10p1-validation-20261123.", styles["BodyX"])]

    doc=SimpleDocTemplate(str(APPENDIX), pagesize=letter, rightMargin=0.65*inch, leftMargin=0.65*inch, topMargin=0.62*inch, bottomMargin=0.68*inch, title="EC Tuple Selection and Hardware Design")
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)

    # Preserve the full original robustness report after the concise combined narrative.
    writer=PdfWriter()
    for page in PdfReader(str(APPENDIX)).pages:
        writer.add_page(page)
    src=ROBUST/"report/robustness-summary-20261120-085610.pdf"
    if src.exists():
        for page in PdfReader(str(src)).pages:
            writer.add_page(page)
    writer.add_metadata({"/Title":"EC Tuple Selection and Hardware Design", "/Subject":"EC selection, explicit hardware, tied-p redesigns, and robustness"})
    with FINAL.open("wb") as f:
        writer.write(f)
    print(FINAL)


if __name__ == "__main__":
    main()
