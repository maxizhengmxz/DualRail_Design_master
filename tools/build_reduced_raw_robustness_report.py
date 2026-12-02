"""Report saved tied-p=0.1 robustness results under the current fidelity cuts."""
from pathlib import Path
from io import BytesIO
from pypdf import PdfReader, PdfWriter
from matplotlib import pyplot as plt
import json
from collections import Counter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Table, TableStyle, SimpleDocTemplate, Spacer, PageBreak

root = Path(__file__).resolve().parents[1]
campaign = root / "Gnd-coupler+Floating-T/output/tied-p010-raw-cz-maxbins50/campaign"
output = root / "output/pdf/tied-p010-reduced-mode-raw-cz-robustness.pdf"
bins = [Counter() for _ in range(20)]
readout_points = {"A": [], "B": []}
for path in (campaign / "samples").glob("*.json"):
    row = json.loads(path.read_text())
    a, b = (row["readout"][rail]["passed"] for rail in "AB")
    off = row["off"]["found"]
    gate = row["gate"]
    phase = gate["found"] and gate.get("phase_pi_met", False)
    point = gate.get("best", {})
    raw = phase and point["raw_cz_fidelity"] > .98
    post = phase and point["postselected_cz_fidelity"] > .999
    joint = a and b and off and raw and post
    bins[row["sampling"]["bin_index"]].update(dict(
        total=1, A=a, B=b, off=off, phase=phase, raw=raw, post=post,
        fidelity=raw and post, joint=joint, converged=joint and gate.get("converged", False),
        above_ceiling=off and row["off"]["fc_ghz"] >= 10.05,
    ))
    for rail in "AB":
        result = row["readout"][rail]
        point = result.get("point") or result.get("diagnostic_point")
        if point:
            readout_points[rail].append((
                row["resonator_frequencies_ghz"][rail], result["passed"],
                abs(point["chi_p_ghz"] + point["chi_m_ghz"]) * 500,
                point["ratio"] * 100, point["splitting_ghz"] * 1000,
                point["operating_frequency_ghz"],
            ))
assert all(count["total"] == 50 for count in bins)
totals = sum(bins, Counter())

styles = getSampleStyleSheet()
def paragraph(value, style="BodyText"):
    return Paragraph(value, styles[style])

def table(rows, widths, padding=6):
    result = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#173F5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EAF2F5")]),
        ("TOPPADDING", (0, 0), (-1, -1), padding),
        ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
    ]))
    return result

metrics = [
    ("Rail-A readout", "A"), ("Rail-B readout", "B"), ("Five-mode OFF root", "off"),
    ("Phase-pi gate recovered", "phase"), ("Phase pi and raw fidelity >98%", "raw"),
    ("Phase pi and postselected fidelity >99.9%", "post"),
    ("Phase pi and both fidelity cutoffs", "fidelity"),
    ("Joint readout, OFF, and gate pass", "joint"),
    ("Joint pass with gate basis convergence", "converged"),
]
story = [
    paragraph("Fabrication robustness", "Title"),
    paragraph("Tied p = 0.1 | Three-mode readout and five-mode CZ", "Heading2"),
    paragraph(f"<b>{totals['joint']} of 1,000 samples passed jointly ({totals['joint']/10:.1f}%).</b> "
              "Each joint pass requires both readouts, a physical OFF root, "
              "phase pi, raw CZ fidelity &gt;98%, and postselected CZ fidelity &gt;99.9%."),
    Spacer(1, 12),
    table([["Check", "Passed", "Rate"]] + [[name, str(totals[key]), f"{totals[key]/10:.1f}%"]
          for name, key in metrics], [335, 60, 80]),
    paragraph("Sampling and recovery", "Heading2"),
    paragraph("The campaign used 50 draws in each of 20 equal 0.25-percentage-point bins "
              "of maximum absolute capacitor deviation from 0 to 5%. Bare resonator frequencies "
              "were sampled independently over 5.8-6.0 GHz (A) and 6.0-6.2 GHz (B), at fixed 50 ohms. "
              "The five-mode static CZ recovery maximized raw fidelity subject to phase pi."),
    paragraph("The reduced circuits retain the same physical values on surviving branches, "
              "and recompute loaded charging energies and effective charge couplings."),
    paragraph(f"The saved OFF point was at or above 10.05 GHz in {totals['above_ceiling']} samples. "
              "The reduced-model OFF search permits rescue below 11 GHz."),
    paragraph("The fidelity cutoffs were applied retrospectively to the saved operating points. "
              "The equal-bin pass rate describes this stratified study."),
    PageBreak(),
    paragraph("Results by perturbation bin", "Heading1"),
    paragraph("Counts are out of 50. Gate pass includes phase pi and both fidelity cutoffs."),
    Spacer(1, 10),
    table([["Max error (%)", "A readout", "B readout", "OFF", "Gate", "Joint"]] + [
        [f"{index/4:.2f}-{(index+1)/4:.2f}", *[str(count[key]) for key in ("A","B","off","fidelity","joint")]]
        for index, count in enumerate(bins)], [115, 75, 75, 65, 65, 70], padding=5),
    paragraph("Source campaign", "Heading2"),
    paragraph("tied-p010-raw-cz-maxbins50, seed 20261128. Completed sample records and "
              "the original campaign report are retained in the workflow output directory."),
    paragraph("The appendix includes the original campaign figures and statistics. "
              "Its gate acceptance labels describe phase-pi recovery and the original validity checks. "
              "Use the first two pages for pass rates under both fidelity cutoffs."),
]

def footer(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#475467"))
    canvas.drawString(60, 30, "Tied p = 0.1 | Reduced-mode robustness")
    canvas.drawRightString(A4[0]-60, 30, str(doc.page))

output.parent.mkdir(parents=True, exist_ok=True)
summary = BytesIO()
SimpleDocTemplate(summary, pagesize=A4, leftMargin=55, rightMargin=55,
                  topMargin=45, bottomMargin=48).build(story, onFirstPage=footer, onLaterPages=footer)
summary.seek(0)
report = json.loads((campaign / "report/report-status.json").read_text())
assert report["summary"]["processed"] == totals["total"]
writer = PdfWriter()
writer.append(summary, outline_item="Results with both fidelity cutoffs")
appendix = PdfReader(report["pdf"])
assert "Resonator-frequency variation" in appendix.pages[-1].extract_text()
writer.append(appendix, pages=(0, len(appendix.pages) - 1),
              outline_item="Original campaign analysis and figures")

figure, axes = plt.subplots(4, 2, sharex="col", figsize=(8.27, 11.69))
figure.subplots_adjust(left=.13, right=.95, top=.88, bottom=.115, hspace=.27, wspace=.35)
figure.text(.09, .95, "Readout versus bare resonator frequency", fontsize=19,
            weight="bold", color="#173F5F")
figure.text(.09, .92, "Tied p = 0.1  |  1,000 stratified draws  |  50 ohms", fontsize=11)
labels = ("Absolute mean chi (MHz)", "Chi mismatch (%)",
          "Dressed logical splitting (MHz)", "Dressed idle frequency (GHz)")
for column, rail in enumerate("AB"):
    for index, label in enumerate(labels):
        axis = axes[index, column]
        for passed, color, marker, size in ((True, "#167D8D", ".", 8), (False, "#B54708", "x", 18)):
            points = [(row[0], row[index + 2]) for row in readout_points[rail] if row[1] == passed]
            if points:
                x, y = zip(*points)
                axis.scatter(x, y, s=size, c=color, marker=marker, alpha=.68, linewidths=.7,
                             label="Passed readout" if passed else "Rejected diagnostic")
        axis.set_ylabel(label, fontsize=9)
        axis.tick_params(labelsize=8)
        axis.grid(alpha=.18)
    axes[0, column].set_title(f"Rail {rail} (n={len(readout_points[rail])})")
    axes[-1, column].set_xlabel("Bare resonator frequency (GHz)", fontsize=9)
axes[0, 1].legend(fontsize=8, loc="best")
figure.text(.09, .06, "Chi is the absolute mean of the two signed shifts. Idle frequency is the mean\n"
            "dressed logical transition frequency. Points use each rail's saved recovery outcome.", fontsize=9)
readout_page = BytesIO()
figure.savefig(readout_page, format="pdf")
plt.close(figure)
readout_page.seek(0)
writer.append(readout_page, outline_item="Readout versus resonator frequency")
with output.open("wb") as stream:
    writer.write(stream)
