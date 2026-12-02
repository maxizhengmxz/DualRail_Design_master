#!/usr/bin/env python3
"""Create vector circuit diagrams for the saved tied-p hardware designs."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp/pdfs/tied-p-hardware-circuit-diagrams.pdf"
P01 = ROOT / "Gnd-coupler+Floating-T/output/tied-p010-coupler-own50-158-240-158-226-20261123/result.json"
PM = ROOT / "Gnd-coupler+Floating-T/output/tied-p020-050-coupler-own50-158-240-158-226-20261123/result.json/result.json"
VAL = ROOT / "Gnd-coupler+Floating-T/output/tied-p020-050-own50-off10p1-validation-20261123/diagnostic-comparison.json"

W, H = landscape(letter)
NAVY = colors.HexColor("#173F5F")
TEAL = colors.HexColor("#167D8D")
GRAY = colors.HexColor("#475467")
LIGHT = colors.HexColor("#EAF2F5")
WIRE = colors.HexColor("#344054")
RED = colors.HexColor("#B42318")


def load(p):
    return json.loads(Path(p).read_text())


def line(c, x1, y1, x2, y2, width=1.1, color=WIRE):
    c.setStrokeColor(color); c.setLineWidth(width); c.line(x1, y1, x2, y2)


def cap(c, x1, y1, x2, y2, label=None, label_dx=0, label_dy=0):
    """Capacitor on a horizontal or vertical segment."""
    c.setStrokeColor(WIRE); c.setLineWidth(1.05)
    if abs(y2-y1) < abs(x2-x1):
        y=(y1+y2)/2; mid=(x1+x2)/2; gap=4
        line(c,x1,y,mid-gap,y); line(c,mid+gap,y,x2,y)
        line(c,mid-gap,y-7,mid-gap,y+7); line(c,mid+gap,y-7,mid+gap,y+7)
        lx,ly=mid+label_dx,y+12+label_dy
    else:
        x=(x1+x2)/2; mid=(y1+y2)/2; gap=4
        line(c,x,y1,x,mid-gap); line(c,x,mid+gap,x,y2)
        line(c,x-7,mid-gap,x+7,mid-gap); line(c,x-7,mid+gap,x+7,mid+gap)
        lx,ly=x+10+label_dx,mid-3+label_dy
    if label:
        c.setFont("Helvetica",6.6); c.setFillColor(GRAY); c.drawCentredString(lx,ly,label)


def ground(c,x,y):
    line(c,x,y,x,y-8)
    line(c,x-8,y-8,x+8,y-8)
    line(c,x-5,y-12,x+5,y-12)
    line(c,x-2,y-16,x+2,y-16)


def jj(c,x,y):
    line(c,x,y+16,x,y+8); line(c,x,y-8,x,y-16)
    c.setStrokeColor(WIRE); c.rect(x-6,y-8,12,16,stroke=1,fill=0)
    line(c,x-6,y-8,x+6,y+8); line(c,x-6,y+8,x+6,y-8)


def resonator(c,x,y,name,freq):
    line(c,x,y,x,y+18)
    # parallel capacitor and inductor branches
    line(c,x,y+18,x-16,y+18); line(c,x,y+18,x+16,y+18)
    cap(c,x-16,y+18,x-16,y+55)
    line(c,x-16,y+55,x,y+55)
    # simple coil on right
    line(c,x+16,y+18,x+16,y+24)
    c.setStrokeColor(WIRE); c.setLineWidth(1)
    path=c.beginPath(); path.moveTo(x+16,y+24)
    for k in range(4):
        yy=y+28+k*6; path.curveTo(x+8,yy,x+24,yy+3,x+16,yy+6)
    c.drawPath(path)
    line(c,x+16,y+52,x+16,y+55); line(c,x+16,y+55,x,y+55)
    c.setFont("Helvetica-Bold",8); c.setFillColor(NAVY); c.drawCentredString(x,y+68,name)
    c.setFont("Helvetica-Oblique",6.8); c.setFillColor(GRAY); c.drawCentredString(x,y+59,f"fr = {freq:.6f} GHz")


def rail(c,x1,x2,y,name,cs,cg,ec):
    line(c,x1,y,x2,y)
    c.circle(x1,y,2,fill=1,stroke=0); c.circle(x2,y,2,fill=1,stroke=0)
    c.setFont("Helvetica-Bold",7); c.setFillColor(NAVY)
    c.drawCentredString((x1+x2)/2,y+67,name)
    c.setFont("Helvetica",6); c.setFillColor(GRAY)
    c.drawCentredString(x1,y+9,name+"1"); c.drawCentredString(x2,y+9,name+"2")
    cap(c,x1,y-2,x2,y-2,f"Cs={cs:.3f} fF",label_dy=-25)
    jj(c,(x1+x2)/2,y-31)
    cap(c,x1,y-2,x1,y-56,f"Cg={cg:.3f}",label_dx=-8)
    cap(c,x2,y-2,x2,y-56,f"Cg={cg:.3f}",label_dx=8)
    ground(c,x1,y-56); ground(c,x2,y-56)
    c.setFont("Helvetica",6.2); c.setFillColor(GRAY)
    c.drawCentredString((x1+x2)/2,y-76,f"EC/h = {ec:.3f} MHz")


def angled_link(c,x1,y1,x2,y2,height,label):
    c.setStrokeColor(TEAL); c.setLineWidth(1.2)
    mid=(x1+x2)/2
    # Three straight segments: angled rise, horizontal bridge, angled fall.
    shoulder=34
    line(c,x1,y1,x1+shoulder,y1+height,color=TEAL,width=1.2)
    line(c,x1+shoulder,y1+height,x2-shoulder,y2+height,color=TEAL,width=1.2)
    line(c,x2-shoulder,y2+height,x2,y2,color=TEAL,width=1.2)
    # capacitor mark centered at apex
    line(c,mid-4,y1+height-3,mid-4,y1+height+9,color=TEAL)
    line(c,mid+4,y1+height-3,mid+4,y1+height+9,color=TEAL)
    c.setFont("Helvetica",6.5); c.setFillColor(TEAL); c.drawCentredString(mid,y1+height+13,label)


def page(c,p,r,validation,page_no):
    c.setFillColor(NAVY); c.setFont("Helvetica-Bold",20)
    c.drawString(42,H-40,f"Tied p = {p:.1f} physical circuit")
    c.setFillColor(GRAY); c.setFont("Helvetica",8.5)
    c.drawString(42,H-55,"Grounded C2 coupler | floating rail transmons | two shared readout resonators | capacitances in fF")

    cs={k:r["capacitors_ff"]["self:"+k] for k in ("A1","A2","B1","B2")}
    cg=r["ground_each_ff"]; links=[r["capacitors_ff"][f"link:{i}"] for i in range(9)]
    y=345
    pos={"A1":(70,118),"A2":(215,263),"B1":(518,566),"B2":(663,711)}
    ecs={"A1":r["EC_A1_mhz"],"A2":r["EC_A2_mhz"],"B1":r["EC_B1_mhz"],"B2":r["EC_B2_mhz"]}
    for name in ("A1","A2","B1","B2"):
        rail(c,*pos[name],y,name,cs[name],cg[name],ecs[name])

    # Intra-rail links, main coupler links, and direct bridge.
    cap(c,118,y,215,y,f"A1-A2 {links[3]:.3f}",label_dy=2)
    cap(c,566,y,663,y,f"B1-B2 {links[6]:.3f}",label_dy=2)

    # Coupler C: C1 active, C2 grounded.
    c1x,c2x=392,440
    line(c,c1x,y,c2x,y)
    c.circle(c1x,y,2,fill=1,stroke=0); c.circle(c2x,y,2,fill=1,stroke=0)
    c.setFillColor(NAVY); c.setFont("Helvetica-Bold",8); c.drawCentredString(416,y+67,"Coupler C")
    c.setFont("Helvetica",6); c.setFillColor(GRAY); c.drawCentredString(c1x,y+9,"C1"); c.drawCentredString(c2x,y+9,"C2")
    cap(c,c1x,y-2,c2x,y-2,f"Cs={r['capacitors_ff']['self:C']:.3f} fF",label_dy=-25)
    jj(c,416,y-31); ground(c,c2x,y-2)
    c.setFont("Helvetica",6.2); c.drawCentredString(416,y-76,f"EC/h = {r['EC_C_mhz']:.3f} MHz; C2 grounded")
    cap(c,263,y,c1x,y,f"A2-C {links[0]:.3f}",label_dy=2)
    cap(c,c1x,y,518,y,f"C-B1 {links[1]:.3f}",label_dy=2)
    angled_link(c,263,y+4,518,y+4,42,f"A2-B1 {links[2]:.3f}")

    # Shared resonators and their two physical coupling capacitors.
    rax,rbx=166,615
    resonator(c,rax,y+55,"rA",r["f_rA_ghz"])
    resonator(c,rbx,y+55,"rB",r["f_rB_ghz"])
    # Route each pad vertically, then through a horizontal coupling capacitor
    # into the shared resonator node. This keeps the physical endpoints explicit.
    for px,rx,level,label in [
        (118,rax,y+34,f"A1-rA {links[4]:.3f}"),
        (215,rax,y+48,f"A2-rA {links[5]:.3f}"),
        (566,rbx,y+34,f"B1-rB {links[7]:.3f}"),
        (663,rbx,y+48,f"B2-rB {links[8]:.3f}"),
    ]:
        line(c,px,y,px,level)
        cap(c,px,level,rx,level,label,label_dy=-2)
        line(c,rx,level,rx,y+55)

    # Summary band.
    c.setFillColor(LIGHT); c.roundRect(42,52,W-84,118,6,fill=1,stroke=0)
    c.setFillColor(NAVY); c.setFont("Helvetica-Bold",9); c.drawString(54,151,"Electrical and validation summary")
    c.setFont("Helvetica",7.3); c.setFillColor(GRAY)
    c.drawString(54,136,f"Loaded ECs A1/A2/C/B1/B2: {r['EC_A1_mhz']:.3f} / {r['EC_A2_mhz']:.3f} / {r['EC_C_mhz']:.3f} / {r['EC_B1_mhz']:.3f} / {r['EC_B2_mhz']:.3f} MHz")
    c.drawString(54,123,f"Coupler-own fraction: {100*r['coupler_own_fraction']:.3f}%    A2 branch loading: {100*r['A2_full_branch_loading']:.3f}%    B1 branch loading: {100*r['B1_full_branch_loading']:.3f}%")
    c.drawString(54,110,f"All four rail pad fractions: p = Cs/(Cs+Cg/2) = {p:.1f}; equal ground capacitance is shown on each pad.")
    if validation:
        c.drawString(54,95,f"Seven-mode: post-idle OFF {validation['off']:.6f} GHz; readout both rails pass; postselected CZ {validation['fid']:.6f}; survival {validation['survival']:.6f}.")
        c.setFillColor(RED); c.drawString(54,80,validation["note"])
    c.setFillColor(GRAY); c.setFont("Helvetica",6.5)
    c.drawString(54,64,"No parasitic capacitors are drawn. Exact machine-readable cells remain in the saved allocation and seven-mode artifacts.")
    c.setFont("Helvetica",6.5); c.drawRightString(W-42,22,f"Page {page_no} | tied-p hardware circuit comparison")
    c.showPage()


def main():
    d01=load(P01); dm=load(PM); vc=load(VAL)["candidates"]
    records={0.1:d01["records"][0]}
    records.update({round(float(r["self_fraction"]),1):r for r in dm["records"]})
    validations={0.1:{"off":10.005550491835278,"fid":0.9978776920,"survival":0.9395818732,"note":"Diagnostic only: approved-bound gate fidelity fails >0.999 and OFF/gate basis certificates are unconverged."}}
    for x in vc:
        validations[round(x["p"],1)]={"off":x["post_idle_off_ghz"],"fid":x["postselected_cz_fidelity"],"survival":x["logical_survival"],"note":"Diagnostic only: headline readout/gate thresholds pass, but OFF and gate basis certificates are unconverged."}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    c=canvas.Canvas(str(OUT),pagesize=(W,H),pageCompression=1)
    c.setTitle("Tied-p Hardware Circuit Diagrams")
    for i,p in enumerate(sorted(records),1):
        page(c,p,records[p],validations.get(p),i)
    c.save(); print(OUT)


if __name__ == "__main__":
    main()
