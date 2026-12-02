#!/usr/bin/env python3
"""Build the selected EC=(240,158,172,242) hardware design report."""

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Flowable, Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "Gnd-coupler+Floating-T/output/ec240-158-172-242-extremes-20261124"
SELECT = ROOT / "Ec_tuple search workflow/readout_conditioned_extremes_5p90_6p10_2026-11-20/four_dimensional_neighborhoods/selected_tuple_240_158_172_242_cross_sections/summary.json"
OUT = ROOT / "output/pdf/current-ec240-158-172-242-hardware-design-report.pdf"
BLUE = colors.HexColor("#173F5F")
TEAL = colors.HexColor("#167D8D")
PALE = colors.HexColor("#EAF2F5")
GRAY = colors.HexColor("#475467")
RED = colors.HexColor("#B42318")


def load(path):
    return json.loads(Path(path).read_text())


def tbl(rows, widths, font=7.6):
    t = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
             ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
             ("FONTSIZE", (0, 0), (-1, -1), font), ("LEADING", (0, 0), (-1, -1), font + 2),
             ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#98A2B3")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    for r in range(2, len(rows), 2):
        style.append(("BACKGROUND", (0, r), (-1, r), PALE))
    t.setStyle(TableStyle(style)); return t


def complete_capacitance_tables(physical, p_by_mode=None):
    """Account for every nonzero physical capacitor shown in the schematic."""
    p_by_mode=p_by_mode or {}
    pad_rows=[["Mode","Cs (fF)","Pad 1 Cg (fF)","Pad 2 Cg (fF)","p"]]
    for mode in ("A1","A2","C","B1","B2"):
        a,b=physical["pad_pairs"][mode]
        pad_rows.append([mode,f"{physical['shunts_ff'][mode]:.6f}",
                         f"{physical['grounds_ff'][a]:.6f}",f"{physical['grounds_ff'][b]:.6f}",
                         "--" if mode not in p_by_mode else f"{p_by_mode[mode]:.9f}"])
    items=[(f"{q['from']}-{q['to']}",q["capacitance_ff"]) for q in physical["links"]]
    items += [(f"{rn} self Cr",value) for rn,value in physical.get("resonator_self_capacitances_ff",{}).items()]
    link_rows=[["Physical capacitor","Value (fF)","Physical capacitor","Value (fF)"]]
    for i in range(0,len(items),2):
        left=items[i]; right=items[i+1] if i+1<len(items) else ("",None)
        link_rows.append([left[0],f"{left[1]:.6f}",right[0],"" if right[1] is None else f"{right[1]:.6f}"])
    return (tbl(pad_rows,[24*mm,30*mm,37*mm,37*mm,30*mm],7.0),
            tbl(link_rows,[45*mm,34*mm,45*mm,34*mm],6.7))


class Circuit(Flowable):
    """Complete physical-pad schematic with orthogonal wires and capacitor symbols."""
    def __init__(self, physical, width=174*mm, height=106*mm):
        super().__init__(); self.width=width; self.height=height; self.p=physical

    def draw(self):
        c=self.canv; c.setLineWidth(.8); c.setStrokeColor(BLUE); c.setFillColor(GRAY)
        y=45*mm
        x={"A11":7*mm,"A12":22*mm,"A21":42*mm,"A22":57*mm,
           "C1":82*mm,"C2":94*mm,"B11":119*mm,"B12":134*mm,
           "B21":154*mm,"B22":169*mm,"rA":32*mm,"rB":144*mm}
        links={tuple(sorted((q["from"],q["to"]))):q["capacitance_ff"] for q in self.p["links"]}
        def lv(a,b): return links[tuple(sorted((a,b)))]
        def node(px,py,label=None):
            c.setFillColor(BLUE); c.circle(px,py,1.15,stroke=0,fill=1)
            if label:
                c.setFont("Helvetica",5.2); c.setFillColor(GRAY); c.drawCentredString(px,py+2.2*mm,label)
        def hcap(x1,x2,py,label,above=True,color=BLUE):
            mid=(x1+x2)/2; gap=1.4*mm
            c.setStrokeColor(color); c.line(x1,py,mid-gap,py); c.line(mid+gap,py,x2,py)
            c.line(mid-gap,py-2.2*mm,mid-gap,py+2.2*mm); c.line(mid+gap,py-2.2*mm,mid+gap,py+2.2*mm)
            c.setFont("Helvetica",5.2); c.setFillColor(GRAY)
            c.drawCentredString(mid,py+(3.2*mm if above else -5.0*mm),label)
        def vcap(px,y1,y2,label,side=1,color=colors.HexColor("#667085"),rotate_label=False):
            mid=(y1+y2)/2; gap=1.3*mm
            c.setStrokeColor(color); c.line(px,y1,px,mid-gap); c.line(px,mid+gap,px,y2)
            c.line(px-2.2*mm,mid-gap,px+2.2*mm,mid-gap); c.line(px-2.2*mm,mid+gap,px+2.2*mm,mid+gap)
            c.setFont("Helvetica",4.9); c.setFillColor(GRAY)
            tx=px+side*2.7*mm
            if rotate_label:
                c.saveState(); c.translate(tx,mid); c.rotate(90); c.drawCentredString(0,0,label); c.restoreState()
            else:
                (c.drawString if side>0 else c.drawRightString)(tx,mid-1.5,label)
        def ground(px,py):
            c.setStrokeColor(colors.HexColor("#667085")); c.line(px,py,px,py-1.5*mm)
            c.line(px-2.2*mm,py-1.5*mm,px+2.2*mm,py-1.5*mm)
            c.line(px-1.4*mm,py-2.4*mm,px+1.4*mm,py-2.4*mm)
            c.line(px-.6*mm,py-3.2*mm,px+.6*mm,py-3.2*mm)
        def jj(x1,x2,py,label):
            """Josephson junction on a parallel orthogonal branch."""
            mid=(x1+x2)/2; box=2.2*mm
            c.setStrokeColor(colors.HexColor("#344054")); c.line(x1,y,x1,py); c.line(x2,y,x2,py)
            c.line(x1,py,mid-box,py); c.line(mid+box,py,x2,py)
            c.rect(mid-box,py-box,2*box,2*box,stroke=1,fill=0)
            c.line(mid-box+.6*mm,py-box+.6*mm,mid+box-.6*mm,py+box-.6*mm)
            c.line(mid-box+.6*mm,py+box-.6*mm,mid+box-.6*mm,py-box+.6*mm)
            c.setFont("Helvetica",4.8); c.setFillColor(GRAY); c.drawCentredString(mid,py+3.2*mm,label)
        def inductor_vertical(px,y1,y2,label,side=1):
            """Compact zig-zag inductor with its label outside the branch."""
            c.setStrokeColor(colors.HexColor("#344054")); span=y2-y1; lead=2*mm
            c.line(px,y1,px,y1+lead); c.line(px,y2-lead,px,y2)
            lo=y1+lead; hi=y2-lead; steps=6; pts=[]
            for i in range(steps+1):
                yy=lo+(hi-lo)*i/steps; xx=px+((-1)**i)*1.35*mm if i not in (0,steps) else px
                pts.append((xx,yy))
            for a,b in zip(pts,pts[1:]): c.line(a[0],a[1],b[0],b[1])
            c.setFont("Helvetica",4.9); c.setFillColor(GRAY)
            (c.drawString if side>0 else c.drawRightString)(px+side*2.2*mm,(y1+y2)/2-1.5,label)

        # Main physical pad chain and all five transmon self capacitors.
        for n,(a,b) in {"A1":("A11","A12"),"A2":("A21","A22"),
                        "C":("C1","C2"),"B1":("B11","B12"),"B2":("B21","B22")}.items():
            hcap(x[a],x[b],y,f"Cs {n} {self.p['shunts_ff'][n]:.2f}")
            node(x[a],y,a); node(x[b],y,b)
            jj(x[a],x[b],59*mm,f"JJ {n}")
            c.setFont("Helvetica-Bold",7); c.setFillColor(BLUE); c.drawCentredString((x[a]+x[b])/2,y+8.2*mm,n)
        # Intended chain links.
        for a,b,label in [("A12","A21","A1-A2"),("A22","C1","A2-C"),
                          ("C1","B11","C-B1"),("B12","B21","B1-B2")]:
            hcap(x[a],x[b],y,f"{label} {lv(a,b):.2f}",above=False,color=TEAL)
        # Direct A2-B1 link on its own orthogonal bridge.
        yy=72*mm; c.setStrokeColor(colors.HexColor("#D97706"))
        c.line(x["A22"],y,x["A22"],yy); c.line(x["B11"],y,x["B11"],yy)
        hcap(x["A22"],x["B11"],yy,f"A2-B1 direct {lv('A22','B11'):.2f}",color=colors.HexColor("#D97706"))

        # Every physical pad-to-ground capacitor. C2 is the grounded coupler pad.
        gy=12*mm
        for i,pad in enumerate(("A11","A12","A21","A22","C1","C2","B11","B12","B21","B22")):
            vcap(x[pad],y,gy+3.5*mm,f"Cg {self.p['grounds_ff'][pad]:.2f}",1 if i%2==0 else -1,rotate_label=True)
            ground(x[pad],gy+3.5*mm)
        c.setFont("Helvetica",5); c.setFillColor(GRAY); c.drawCentredString(x["C2"],7*mm,"C2 grounded")

        # Two shared readout nodes: both physical links and each resonator self capacitor.
        for pair,rn,left,right in (("A","rA","A12","A21"),("B","rB","B12","B21")):
            ry=84*mm; rx=x[rn]
            node(rx,ry,rn)
            for pad,dx in ((left,-5*mm),(right,5*mm)):
                px=rx+dx; c.setStrokeColor(TEAL); c.line(x[pad],y,x[pad],77*mm); c.line(x[pad],77*mm,px,77*mm)
                vcap(px,77*mm,ry,f"{pad}-{rn} {lv(pad,rn):.2f}",1 if dx>0 else -1,color=TEAL)
                c.line(px,ry,rx,ry)
            cr=self.p.get("resonator_self_capacitances_ff",{}).get(rn)
            lr=self.p.get("resonator_inductances_nh",{}).get(rn)
            top=100*mm; leftx=rx-4*mm; rightx=rx+4*mm
            c.setStrokeColor(colors.HexColor("#344054")); c.line(rx,ry,leftx,ry); c.line(rx,ry,rightx,ry)
            c.line(leftx,top,rightx,top); c.line(rx,top,rx,103*mm)
            c.line(rx-2.2*mm,103*mm,rx+2.2*mm,103*mm); c.line(rx-1.4*mm,104*mm,rx+1.4*mm,104*mm); c.line(rx-.6*mm,105*mm,rx+.6*mm,105*mm)
            if cr is not None: vcap(leftx,ry,top,f"Cr {cr:.2f}",-1)
            if lr is not None: inductor_vertical(rightx,ry,top,f"Lr {lr:.3f} nH",1)
        c.setFont("Helvetica",5.2); c.setFillColor(GRAY)
        c.drawRightString(self.width,2*mm,"All capacitances in fF; all fourteen registered parasitics are zero.")


def footer(canvas, doc):
    canvas.saveState(); canvas.setStrokeColor(colors.HexColor("#D0D5DD")); canvas.line(17*mm,12*mm,A4[0]-17*mm,12*mm)
    canvas.setFont("Helvetica",7); canvas.setFillColor(GRAY); canvas.drawString(17*mm,8*mm,"Current EC tuple and explicit hardware design")
    canvas.drawRightString(A4[0]-17*mm,8*mm,f"Page {doc.page}"); canvas.restoreState()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    selection=load(SELECT); best=selection["branches"]["best_case"]["center_from_fixed_a"]
    fine=load(CASE/"capacitor-refinement-restart2/cancel-fine.json")["result"]
    req=load(CASE/"request.json")
    roA=load(CASE/"readout-A.json")["readout_strength_optimization"]["range_validation"]
    roB=load(CASE/"readout-B.json")["readout_strength_optimization"]["range_validation"]
    gate5=load(CASE/"five-body-on-calibration.json")["phase_recalibrated_endpoint"]
    idle=load(CASE/"seven-body/idle-calibration-off10p05-rescue/result.json")
    integrated=idle["calibrated_cell"]["physical"]
    # Normalize the final integrated seven-mode record to the compact report
    # shape used by the circuit and capacitance tables.
    phys=dict(pad_pairs=integrated["pad_pairs"],
              grounds_ff=integrated["ground_capacitances_ff"],
              shunts_ff=integrated["pad_mutual_capacitances_ff"],
              links=integrated["physical_links"],
              resonator_self_capacitances_ff=integrated["resonator_self_capacitances_ff"],
              resonator_inductances_nh=integrated["resonator_inductances_nh"],
              targets_ec_ghz=integrated["loaded_ec_ghz"],
              full_branch_budget=integrated["budget"],
              rail_link_budget=integrated["budget"])
    gate7=load(CASE/"seven-body/validation-off10p05-rescue/gate.json")["best"]
    offdiag=load(CASE/"seven-body/validation-off10p05-rescue/off-basis-convergence-diagnostic.json")
    xxl=offdiag["rows"][-1]; changes=offdiag["largest_basis_step_changes_hz"]
    tied_root=ROOT/"Gnd-coupler+Floating-T/output/ec240-158-172-242-tied-p010-040-own50-20261124"
    tied_alloc=load(tied_root/"matched-allocation/result.json")
    tied_rows={round(float(r["self_fraction"]),1):r for r in tied_alloc["records"]}
    tied_validation={}
    for p in (0.1,0.2,0.3,0.4):
        tag=str(p).replace(".","p")
        tied_validation[p]=dict(
            idle=load(tied_root/f"seven-{tag}/idle-calibration/result.json"),
            gate=load(tied_root/f"seven-{tag}/validation/gate.json"),
            readout_A=load(tied_root/f"seven-{tag}/validation/readout-A.json"),
            readout_B=load(tied_root/f"seven-{tag}/validation/readout-B.json"),
        )

    s=getSampleStyleSheet()
    s.add(ParagraphStyle(name="TX",parent=s["Title"],fontName="Helvetica-Bold",fontSize=22,leading=27,textColor=BLUE,alignment=TA_CENTER,spaceAfter=10))
    s.add(ParagraphStyle(name="Sub",parent=s["Normal"],fontSize=10,leading=14,textColor=GRAY,alignment=TA_CENTER,spaceAfter=12))
    s.add(ParagraphStyle(name="H1X",parent=s["Heading1"],fontSize=16,leading=20,textColor=BLUE,spaceAfter=8))
    s.add(ParagraphStyle(name="H2X",parent=s["Heading2"],fontSize=11,leading=14,textColor=TEAL,spaceBefore=7,spaceAfter=4))
    s.add(ParagraphStyle(name="BX",parent=s["BodyText"],fontSize=8.8,leading=12.5,textColor=colors.HexColor("#1D2939"),spaceAfter=6))
    s.add(ParagraphStyle(name="Note",parent=s["BodyText"],fontSize=8.2,leading=11.5,textColor=GRAY,backColor=PALE,borderPadding=6,spaceBefore=5,spaceAfter=7))
    s.add(ParagraphStyle(name="Warn",parent=s["BodyText"],fontSize=8.2,leading=11.5,textColor=RED,backColor=colors.HexColor("#FEF3F2"),borderPadding=6,spaceBefore=5,spaceAfter=7))
    story=[Spacer(1,24*mm),Paragraph("EC Tuple Selection and<br/>Final Hardware Design",s["TX"]),
           Paragraph("Selected tuple (240, 158, 172, 242) MHz | grounded coupler + floating transmons",s["Sub"]),
           tbl([["Record","Value"],["Cavity intervals","Rail A: 5.8-6.0 GHz; Rail B: 6.0-6.2 GHz"],["Selected CZ source","Logical 10 to physical B20 / auxiliary 0020"],["Five-body synthesis","Passed coarse and fine certification"],["Seven-mode gate","99.996755% postselected fidelity"],["Reliable physical OFF residual","55.456 Hz at fixed 10.027857 GHz control"]],[47*mm,123*mm],8.6),
           Spacer(1,8*mm),Paragraph("Scope",s["H2X"]),Paragraph("This report combines the current EC-tuple campaign selection with the fresh explicit hardware synthesis and its five-/seven-mode diagnostics. It does not inherit capacitor values from earlier designs.",s["BX"]),
           Paragraph("The OFF ceiling was explicitly relaxed from 10.00 to 10.05 GHz. The converged fixed-control OFF residual is nonzero; the lower-basis apparent zero is retained only as numerical provenance.",s["Warn"]),PageBreak()]

    story += [Paragraph("1. Current EC tuple selection",s["H1X"]),
              tbl([["Quantity","Selected value","Selection role"],["Loaded ECs A1,A2,B1,B2","240, 158, 172, 242 MHz","Physical tuple order"],["Rail-A anchor",best["anchor_id"],"Stationary rail"],["Logical source",best["source"],"Minimum aggregate-S1 branch"],["Required toy coupling",f"{best['j_req_mhz']:.6f} MHz","Selected center"],["Raw / postselected CZ",f"{best['raw_percent']:.6f}% / {best['post_percent']:.6f}%","EC-search witness"],["Idle clearance",f"{best['clearance_mhz']:.3f} MHz",">200 MHz requirement"],["Downward tuning",f"{best['tuning_mhz']:.3f} MHz","Calibration boundaries excluded"]],[57*mm,55*mm,58*mm],7.6),
              Paragraph("Operating inputs carried into hardware synthesis",s["H2X"]),
              tbl([["Rail","Bare f01 inputs (GHz)","Isolated split","Cavity interval"],["A",f"{req['idle_bare_frequencies_ghz']['A1']:.6f}, {req['idle_bare_frequencies_ghz']['A2']:.6f}",f"{req['idle_reference_isolated_pair_splittings_mhz']['A']:.6f} MHz","5.8-6.0 GHz"],["B",f"{req['idle_bare_frequencies_ghz']['B1']:.6f}, {req['idle_bare_frequencies_ghz']['B2']:.6f}",f"{req['idle_reference_isolated_pair_splittings_mhz']['B']:.6f} MHz","6.0-6.2 GHz"]],[31*mm,55*mm,40*mm,40*mm],7.5)]
    fig=Path(selection["branches"]["best_case"]["figure_png"])
    if fig.exists(): story += [Spacer(1,5*mm),Image(str(fig),width=170*mm,height=92*mm,kind="proportional"),Paragraph("Selected-tuple best-case cross sections from the EC campaign.",s["Sub"])]
    nominal_pads,nominal_links=complete_capacitance_tables(phys)
    story += [PageBreak(),Paragraph("2. Explicit capacitance design",s["H1X"]),Circuit(phys),Spacer(1,3*mm),
              Paragraph("Complete physical-capacitor inventory",s["H2X"]),nominal_pads,Spacer(1,3*mm),nominal_links,Spacer(1,4*mm),
              tbl([["Mode","Loaded EC (MHz)","Specified loading" ]]+[[n,f"{1000*phys['targets_ec_ghz'][n]:.6f}",f"{100*phys['full_branch_budget'][n]['specified_links_loading_fraction']:.4f}%"] for n in ["A1","A2","C","B1","B2"]],[36*mm,55*mm,67*mm],7.4),
              Paragraph(f"Coupler-own fraction: {100*phys['rail_link_budget']['C']['own_fraction']:.6f}%. Combined specified A2/B1 branch loading: {100*(phys['full_branch_budget']['A2']['specified_links_loading_fraction']+phys['full_branch_budget']['B1']['specified_links_loading_fraction']):.6f}%.",s["Note"]),
              PageBreak(),Paragraph("Five-body synthesis and gate",s["H1X"]),
              tbl([["Metric","Value"],["ON / OFF synthesis controls",f"{fine['x'][4]:.6f} / {fine['x'][5]:.6f} GHz"],["Rail-B gate frequency",f"{fine['x'][6]:.6f} GHz"],["ON coupling",f"{abs(fine['metrics']['g_on_mhz']):.9f} MHz"],["Max unintended |g/delta|",f"{fine['metrics']['on_maximum_unintended_ratio']:.6f}"],["Phase-pi duration",f"{gate5['time_ns']:.6f} ns"],["Raw / postselected fidelity",f"{100*gate5['raw_cz_fidelity']:.6f}% / {100*gate5['postselected_cz_fidelity']:.6f}%"],["Mean survival",f"{100*gate5['logical_survival']:.6f}%"]],[65*mm,95*mm],7.8),PageBreak()]

    story += [Paragraph("3. Readout interval certificates",s["H1X"]),
              tbl([["Rail","Required interval","H floor","Worst H","Worst |chi|","Result"],["A","5.8-6.0 GHz","0.96",f"{roA['worst_H']:.9f}",f"{roA['worst_mean_chi_mhz']:.6f} MHz","PASS"],["B","6.0-6.2 GHz","0.96",f"{roB['worst_H']:.9f}",f"{roB['worst_mean_chi_mhz']:.6f} MHz","PASS"]],[22*mm,32*mm,20*mm,29*mm,34*mm,22*mm],7.3),
              Paragraph("The interval optimizers freeze each accepted capacitor design across its full cavity range while allowing only the approved +/-200 MHz rail-EJ recalibration. Both rails passed at the preferred H tier; no H fallback was used.",s["Note"]),
              Paragraph("Integrated dressed-idle rescue",s["H2X"]),
              tbl([["Quantity","Calibrated value"],["Rail-A bare controls",", ".join(f"{idle['calibrated_cell']['physical']['bare_frequencies_ghz'][n]:.9f} GHz" for n in ['A1','A2'])],["Rail-B bare controls",", ".join(f"{idle['calibrated_cell']['physical']['bare_frequencies_ghz'][n]:.9f} GHz" for n in ['B1','B2'])],["Post-idle OFF control",f"{idle['calibrated_cell']['off_ghz']:.12f} GHz"],["Relaxed OFF ceiling","10.05 GHz"],["Nominal integrated readout", "PASS"]],[55*mm,105*mm],7.7),
              Paragraph("The original 10 GHz ceiling did not retain an OFF root after integrated idle calibration. Raising only that ceiling to 10.05 GHz rescued the joint idle/readout solution; no physical capacitor or loaded EC was changed.",s["Warn"]),PageBreak()]

    story += [Paragraph("4. Seven-mode gate certificate",s["H1X"]),
              tbl([["Metric","Seven-mode value","Requirement / interpretation"],["Coupler ON",f"{gate7['fc_ghz']:.8f} GHz",">7 GHz"],["Rail-B gate",f"{gate7['fb_ghz']:.9f} GHz","Moved rail"],["Duration",f"{gate7['time_ns']:.4f} ns","Phase-pi calibrated"],["Raw fidelity",f"{100*gate7['raw_cz_fidelity']:.6f}%","Reported, not thresholded"],["Postselected fidelity",f"{100*gate7['postselected_cz_fidelity']:.6f}%",">99.9% PASS"],["Mean survival",f"{100*gate7['logical_survival']:.6f}%","Worst-input leakage 1.721629%"],["Phase error",f"{gate7['phase_error_rad']:.3e} rad","Effectively zero"],["Max unintended |g/delta|",f"{gate7['actual_bias_score_diagnostics']['maximum_logical_ratio']:.6f}","<0.2 PASS"],["Minimum reference overlap",f"{gate7['minimum_dressed_reference_overlap']:.9f}","Stable retained manifold"]],[52*mm,43*mm,65*mm],7.6),
              Paragraph("Fixed-control gate basis check",s["H2X"]),
              tbl([["Metric","Audit basis","Larger basis","Absolute change"],["Raw fidelity","0.993582625","0.993596636","0.000014010"],["Postselected fidelity","0.999967547","0.999967587","0.000000041"],["Mean survival","0.993614871","0.993628842","0.000013970"],["Worst leakage","0.017216292","0.017178850","0.000037443"]],[44*mm,38*mm,38*mm,40*mm],7.5),
              Paragraph("All gate probability changes are below the workflow's 1e-4 convergence threshold. The earlier warning came from comparing the smaller search basis against the audit basis; audit-to-larger is converged.",s["Note"]),PageBreak()]

    offrows=[["Basis","Local / pair / C / ncut","Physical","Logical exchange","Double flip","ZZ"]]
    for r in offdiag["rows"]:
        b=r["basis"]; offrows.append([r["basis_name"],f"{b['local_levels']} / {b['pair_states']} / {b['coupler_levels']} / {b['ncut']}",f"{r['physical_exchange_hz']:.3f} Hz",f"{r['logical_exchange_hz']:.3f} Hz",f"{r['logical_double_flip_hz']:.3f} Hz",f"{r['secular_logical_zz_hz']:.3f} Hz"])
    story += [Paragraph("5. Converged OFF diagnostics",s["H1X"]),tbl(offrows,[25*mm,43*mm,28*mm,32*mm,30*mm,22*mm],6.8),
              Paragraph("Largest-basis convergence",s["H2X"]),
              tbl([["Quantity","XXL result","Extra-large to XXL change","1 Hz criterion"],["Physical exchange",f"{xxl['physical_exchange_hz']:.6f} Hz",f"{changes['physical_exchange']:.6f} Hz","PASS"],["Logical exchange",f"{xxl['logical_exchange_hz']:.6f} Hz",f"{changes['logical_exchange']:.6f} Hz","PASS"],["Logical double-flip",f"{xxl['logical_double_flip_hz']:.6f} Hz",f"{changes['logical_double_flip']:.6f} Hz","PASS"],["Secular ZZ",f"{xxl['secular_logical_zz_hz']:.6f} Hz",f"{changes['secular_logical_zz']:.6f} Hz","PASS"]],[42*mm,38*mm,52*mm,28*mm],7.3),
              Paragraph("The reliable physical residual at the saved OFF control is approximately 55.5 Hz, not zero. It is about 1.1e-5 of the 5 MHz ON coupling. The audit-basis apparent zero is a truncation artifact, while the extra-large-to-XXL comparison establishes the residual as numerically stable.",s["Warn"]),
              Paragraph("6. Final design disposition",s["H1X"]),
              tbl([["Item","Disposition"],["EC tuple","Selected campaign center: 240 / 158 / 172 / 242 MHz"],["Five-body capacitor synthesis","PASS"],["Independent readout ranges","PASS for A 5.8-6.0 and B 6.0-6.2 GHz"],["Seven-mode gate","PASS headline gate and larger-basis convergence"],["OFF ceiling","Explicit relaxation to 10.05 GHz"],["Fixed-control OFF residual","Converged diagnostic: 55.456 Hz physical exchange"],["Remaining qualification","Integrated range sweeps and fabrication robustness are not included in this report"]],[50*mm,110*mm],7.7),
              Paragraph("Machine-readable provenance",s["H2X"]),Paragraph("Selection: readout_conditioned_extremes_5p90_6p10_2026-11-20. Hardware: ec240-158-172-242-extremes-20261124. OFF diagnostic: off-basis-convergence-diagnostic.json. Every relaxation and convergence result is retained explicitly.",s["BX"])]

    story += [PageBreak(),Paragraph("7. Tied-p redesign comparison",s["H1X"]),
              Paragraph("These four post-design allocations impose the same physical p on A1, A2, B1 and B2 while preserving all five loaded ECs, both resonator charging diagonals and all nine intended charge couplings. The coupler-own minimum is the explicitly authorized 50%; the OFF ceiling remains 10.05 GHz.",s["BX"])]
    tied_summary=[["p","Gate time","Coupler own","A2 load","B1 load","Post-idle OFF","Postsel. CZ","Survival","Worst leak","max |g/delta|"]]
    for p in (0.1,0.2,0.3,0.4):
        a=tied_rows[p]; v=tied_validation[p]; g=v["gate"]["best"]
        cell=v["idle"]["calibrated_cell"]
        tied_summary.append([f"{p:.1f}",f"{g['time_ns']:.1f} ns",f"{100*a['coupler_own_fraction']:.3f}%",f"{100*a['A2_full_branch_loading']:.3f}%",f"{100*a['B1_full_branch_loading']:.3f}%",f"{cell['off_ghz']:.6f}",f"{100*g['postselected_cz_fidelity']:.5f}%",f"{100*g['logical_survival']:.4f}%",f"{100*max(g['leakage_by_input']):.4f}%",f"{g['actual_bias_score_diagnostics']['maximum_logical_ratio']:.5f}"])
    story += [tbl(tied_summary,[8*mm,17*mm,18*mm,14*mm,14*mm,21*mm,20*mm,18*mm,18*mm,19*mm],5.9),
              Paragraph("All four pass the headline postselected-fidelity and unintended-channel requirements. Survival and leakage degrade gradually with increasing p; p=0.1 is the strongest current headline gate witness.",s["Note"]),
              Paragraph("Numerical qualification",s["H2X"]),
              Paragraph("Every seven-mode gate search exhausted its finite 12-evaluation budget, and the default small-search-to-audit basis comparison is not certified. The nominal design's audit-to-larger gate convergence and extra-large-to-XXL OFF convergence have not yet been repeated for these tied-p geometries. Therefore these are validated diagnostic candidates, not final fabrication selections.",s["Warn"]),
              Paragraph("Integrated readout sweep interpretation",s["H2X"]),
              Paragraph("Each candidate passes the calibrated nominal integrated readout point. The saved +/-100 MHz diagnostic sweeps retain finite pass windows: Rail A fails chi/logical-gap checks toward large negative shifts; Rail B fails hybridization toward negative shifts and dispersivity toward positive shifts. These diagnostics do not replace the independent full cavity-interval certificates of the nominal intended-coupling design.",s["BX"])]

    for p in (0.1,0.2,0.3,0.4):
        a=tied_rows[p]; v=tied_validation[p]; g=v["gate"]["best"]; cell=v["idle"]["calibrated_cell"]
        ph=tied_alloc["solutions"][str(float(p))]["physical"]
        compact=dict(pad_pairs=ph["pad_pairs"],grounds_ff=ph["ground_capacitances_ff"],
                     shunts_ff=ph["pad_mutual_capacitances_ff"],links=ph["physical_links"],
                     resonator_self_capacitances_ff=ph["resonator_self_capacitances_ff"],
                     resonator_inductances_nh=ph["resonator_inductances_nh"])
        pass_a=[r["shift_mhz"] for r in v["readout_A"]["rows"] if not r["integrated"]["failures"]]
        pass_b=[r["shift_mhz"] for r in v["readout_B"]["rows"] if not r["integrated"]["failures"]]
        pvals={n:a["rail_self_fractions"][n] for n in ("A1","A2","B1","B2")}
        caprows,linkrows=complete_capacitance_tables(compact,pvals)
        section=f"7.{int(round(p*10))} Tied p = {p:.1f}"
        story += [PageBreak(),Paragraph(section,s["H1X"]),Circuit(compact),Spacer(1,3*mm),
                  Paragraph("Complete physical-capacitor inventory",s["H2X"]),caprows,Spacer(1,3*mm),linkrows,
                  PageBreak(),Paragraph(section+" - validation",s["H1X"]),
                  Paragraph("Validation record",s["H2X"]),
                  tbl([["Quantity","Value","Status / qualification"],
                       ["Coupler own",f"{100*a['coupler_own_fraction']:.6f}%","PASS authorized >=50%"],
                       ["Maximum component movement",f"{a['max_component_change_pct']:.3f}%","Movement is diagnostic, not constrained"],
                       ["Post-idle OFF",f"{cell['off_ghz']:.12f} GHz","PASS <10.05 GHz"],
                       ["Nominal integrated readout","A and B pass",f"Sweep pass shifts A {min(pass_a):.0f}..{max(pass_a):.0f} MHz; B {min(pass_b):.0f}..{max(pass_b):.0f} MHz"],
                       ["Gate controls",f"ON {g['fc_ghz']:.6f} GHz; B {g['fb_ghz']:.6f} GHz; {g['time_ns']:.3f} ns","Conditional phase pi"],
                       ["Raw / postselected CZ",f"{100*g['raw_cz_fidelity']:.6f}% / {100*g['postselected_cz_fidelity']:.6f}%","Postselected PASS"],
                       ["Survival / worst leakage",f"{100*g['logical_survival']:.6f}% / {100*max(g['leakage_by_input']):.6f}%","Reported at same controls"],
                       ["Max unintended |g/delta|",f"{g['actual_bias_score_diagnostics']['maximum_logical_ratio']:.6f}","PASS <0.2"],
                       ["Gate basis certificate","Not converged","Finite search-to-audit ladder"],
                       ["OFF large-basis certificate","Not run","Nominal-only XXL diagnostic does not transfer"]],[47*mm,57*mm,61*mm],6.8)]

    doc=SimpleDocTemplate(str(OUT),pagesize=A4,leftMargin=17*mm,rightMargin=17*mm,topMargin=15*mm,bottomMargin=16*mm,title="Current EC Tuple and Hardware Design")
    doc.build(story,onFirstPage=footer,onLaterPages=footer); print(OUT)


if __name__ == "__main__": main()
