"""Saved-data-only plots and A4 report for the exact-duration speed campaign."""

import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def collect(folder):
    config=json.loads((folder/'manifest.json').read_text())['config']
    rows=[]
    for family in config['families']:
        for duration in config['durations_ns']:
            path=folder/family['name']/f'{duration:03d}ns'/'result.json'
            result=json.loads(path.read_text()) if path.exists() else {}
            for policy in ('selected','balanced'):
                winner=result.get('best',{}).get(policy)
                row=dict(family=family['name'],duration_ns=duration,policy=policy,
                         status=result.get('status','Unattempted'),
                         selection_verified=result.get('selection_verified',False),
                         basis_converged=False)
                diagnostic=result.get('diagnostic_calibration',{}).get('policies',{}).get(policy,{})
                diagnostic=diagnostic.get('best') or diagnostic.get('diagnostic')
                trial_diagnostics = [
                    trial.get('calibration', {}).get('policies', {}).get(policy, {}).get('diagnostic')
                    for trial in result.get('trials', [])
                ]
                if diagnostic is None:
                    diagnostic = min(filter(None, trial_diagnostics),
                                     key=lambda gate: abs(gate['phase_error_rad']), default=None)
                if diagnostic:
                    row.update(diagnostic_raw_infidelity=1-diagnostic['raw_cz_fidelity'],
                        diagnostic_selected_infidelity=1-diagnostic['postselected_cz_fidelity'],
                        diagnostic_phase_error_rad=diagnostic['phase_error_rad'])
                reasons = dict.fromkeys(trial.get('reason', trial['status'])
                                        for trial in result.get('trials', []) if trial.get('status'))
                if not winner and reasons:
                    row['search_outcomes'] = ' | '.join(reasons)
                if result.get('closest_geometry'):
                    row['best_attempt_coupling_mhz']=abs(result['closest_geometry']['metrics']['g_on_mhz'])
                if winner:
                    audit=winner.get('audit',{})
                    gate=audit.get('phase_corrected',winner['gate'])
                    candidate=winner['candidate']
                    physical=candidate['physical']['full_branch_budget']
                    row.update(raw_infidelity=1-gate['raw_cz_fidelity'],
                        selected_infidelity=1-gate['postselected_cz_fidelity'],
                        survival=gate['logical_survival'],actual_duration_ns=gate['time_ns'],
                        coupler_ec_mhz=candidate['x'][3]*1000,on_ghz=gate['fc_ghz'],
                        off_ghz=candidate['x'][5],b_gate_ghz=gate['fb_ghz'],
                        a2_loading_pct=physical['A2']['specified_links_loading_fraction']*100,
                        b1_loading_pct=physical['B1']['specified_links_loading_fraction']*100,
                        coupler_external_pct=(1-candidate['metrics']['own_coupler_fraction'])*100,
                        coupler_self_pct=candidate['metrics']['own_coupler_fraction']*100,
                        ca_ff=candidate['x'][0],cb_ff=candidate['x'][1],direct_ff=candidate['x'][2],
                        transition=winner['target_transition'],basis_converged=audit.get('converged',False),
                        audit_status=audit.get('status','Pending'),phase_error_rad=gate['phase_error_rad'])
                rows.append(row)
    return config,rows


def generate(folder):
    folder=Path(folder)
    config,rows=collect(folder)
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with (folder/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader();writer.writerows(rows)
    (folder/'summary.json').write_text(json.dumps(dict(inputs=config,records=rows),indent=2))
    families=config['families']
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
    figures=[]
    durations=config['durations_ns']
    xlim=(min(durations)-1,max(durations)+1)
    fig,axes=plt.subplots(2,2,figsize=(9.2,6.4),sharex=True,sharey=True)
    metrics=(('raw_infidelity','Raw'),('selected_infidelity','Post-selected'))
    palette=('#315f9c','#af4934','#246344','#72508b')
    symbols=('o','s','D','^','v','p','h')
    errors=[r[key] for r in rows if r['selection_verified'] for key,_ in metrics if r.get(key,0)>0]
    lower=min([1e-5,*errors])*.8
    for i,(metric,label) in enumerate(metrics):
        for j,policy in enumerate(('selected','balanced')):
            ax=axes[i,j]
            for k,family in enumerate(families):
                subset=[r for r in rows if r['family']==family['name'] and r['policy']==policy and metric in r]
                verified=[r for r in subset if r['selection_verified']]
                color,marker=palette[k%len(palette)],symbols[k%len(symbols)]
                stable=[r for r in verified if r['basis_converged']]
                pending=[r for r in verified if not r['basis_converged']]
                ax.semilogy([r['duration_ns'] for r in stable],[r[metric] for r in stable],linestyle='none',
                            marker=marker,ms=4,color=color,label=family['name'])
                ax.semilogy([r['duration_ns'] for r in pending],[r[metric] for r in pending],linestyle='none',
                            marker=marker,ms=4,color=color,markerfacecolor='none')
            if metric=='raw_infidelity':
                ax.axhline(.05,color='#666666',ls='--',lw=.8)
            else:
                ax.axhline(.001,color='#666666',ls='--',lw=.8)
                ax.axhspan(lower,1e-4,color='#eeeeee',zorder=0)
            ax.set(title=f'{label} | {policy}',xlabel='Exact duration (ns)',ylabel='Infidelity 1−F',xlim=xlim)
            ax.tick_params(which='both',direction='in',top=True,right=True)
    axes[0,0].legend(fontsize=7)
    fig.tight_layout();path=folder/'infidelity-vs-duration.png';fig.savefig(path,dpi=180);plt.close(fig);figures.append(path)
    for family in families:
        fig,axes=plt.subplots(3,2,figsize=(9.2,8.2),sharex=True)
        panels=[('coupler_ec_mhz','Loaded coupler EC/h (MHz)'),('on_ghz','Coupler ON (GHz)'),
                ('off_ghz','Coupler OFF (GHz)'),('a2_loading_pct','A2 branch loading (%)'),
                ('b1_loading_pct','B1 branch loading (%)'),('coupler_external_pct','Coupler external contribution (%)')]
        for ax,(metric,label) in zip(axes.flat,panels):
            for policy,color in [('selected','#ce6227'),('balanced','#355da8')]:
                subset=sorted([r for r in rows if r['family']==family['name'] and r['policy']==policy],key=lambda r:r['duration_ns'])
                ax.plot([r['duration_ns'] for r in subset],[r.get(metric,np.nan) for r in subset],'o-',ms=2.5,color=color,label=policy)
            ax.set(ylabel=label,xlabel='Exact duration (ns)',xlim=xlim);ax.legend(fontsize=7)
        fig.suptitle(family['name']);fig.tight_layout()
        path=folder/f"parameters-{family['name']}.png";fig.savefig(path,dpi=180);plt.close(fig);figures.append(path)
    fig,axes=plt.subplots(len(families),1,figsize=(9.2,4.5),sharex=True,squeeze=False)
    transitions=sorted({r['transition'] for r in rows if 'transition' in r})
    mapping={name:i for i,name in enumerate(transitions)}
    for ax,family in zip(axes[:,0],families,strict=True):
        for policy,color in [('selected','#ce6227'),('balanced','#355da8')]:
            subset=sorted([r for r in rows if r['family']==family['name'] and r['policy']==policy and 'transition' in r],key=lambda r:r['duration_ns'])
            ax.scatter([r['duration_ns'] for r in subset],[mapping[r['transition']] for r in subset],s=15,label=policy,color=color)
        ax.set(yticks=list(mapping.values()),yticklabels=list(mapping),title=family['name'],xlabel='Exact duration (ns)')
        ax.legend(fontsize=8)
    fig.tight_layout();path=folder/'target-transitions.png';fig.savefig(path,dpi=180);plt.close(fig);figures.append(path)
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,PageBreak,Table,TableStyle
    styles=getSampleStyleSheet();story=[]
    def paragraph(text):
        story.extend([Paragraph(text,styles['BodyText']),Spacer(1,9)])
    story.append(Paragraph('Exact-duration coupler design sweep',styles['Title']))
    paragraph('Provisional five-transmon static-CZ study. Two policies share geometry candidates and spectra. Selected-first maximizes postselected fidelity. Balanced maximizes the equal-weight mean of raw and postselected fidelity. A is stationary and B moves. The selected auxiliary block is diagonalized before scoring, with all connections rotated consistently.')
    for family in families:
        splittings=family.get('idle_isolated_splittings_mhz',config['template_request'].get('idle_isolated_splittings_mhz'))
        name=escape(family['name'])
        paragraph(f"<b>{name}</b> uses loaded EC tuple {tuple(round(x*1000,3) for x in family['loaded_ec_ghz'])} MHz, idle A/B {family['idle_frequencies_ghz']} GHz and isolated idle splittings {splittings} MHz.")
    coupling_description = ('Nominal g=1/(2t) guides proposals. Gate ranking uses calibrated fidelity.'
                            if config.get('nominal_coupling_seed_only', False)
                            else 'Geometry synthesis targets g=1/(2t).')
    template=config['template_request']
    rail_loading=100*template['rail_loading_per_coupler_max']
    coupler_self=100*(1-template['coupler_loading_max'])
    paragraph(f'{len(durations)} requested exact durations span {min(durations)} to {max(durations)} ns. {coupling_description} Fixed-duration phase-pi calibration adjusts B and coupler EJ. Rail loaded ECs remain compensated. Coupler EC is 150–600 MHz, 6.5 GHz &lt; ON &lt; OFF &lt; 10 GHz, rail branch loading is limited to {rail_loading:g}% per branch, and the coupler self-capacitance contribution is at least {coupler_self:g}%.')
    calibrated=sum('raw_infidelity' in r for r in rows)
    paragraph(f'{calibrated} of {len(rows)} policy records contain a phase-calibrated result. Open markers flag a pending or failed basis audit. Unverified target selections and search misses are recorded in the CSV. The dashed lines indicate 5% raw and 0.1% post-selected infidelity. Gray shading marks post-selected infidelity below 1e-4, the probability audit tolerance.')
    story.append(Image(str(figures[0]),width=500,height=348))
    story.append(PageBreak())
    for path in figures[1:]:
        story.append(Paragraph(escape(path.stem.replace('-',' ')),styles['Heading1']))
        height=446 if path.name.startswith('parameters') else 245
        story.append(Image(str(path),width=500,height=height))
        paragraph('Loading denotes the complete rail branch, including the direct capacitor. Coupler external/self contributions sum to 100%. Target labels follow the retained selected branch. Basis checks keep duration and coupler fixed and apply only a local B-frequency phase correction.')
        story.append(PageBreak())
    story.append(Paragraph('Coverage and numerical status',styles['Heading1']))
    for family in families:
        paragraph(f"<b>{escape(family['name'])}</b>")
        table=[['Duration','Policy','Raw error','Selected error','Basis / selection']]
        for row in sorted([r for r in rows if r['family']==family['name']],key=lambda r:(-r['duration_ns'],r['policy'])):
            table.append([str(row['duration_ns']),row['policy'],f"{row['raw_infidelity']:.3g}" if 'raw_infidelity' in row else '—',
                          f"{row['selected_infidelity']:.3g}" if 'selected_infidelity' in row else '—',
                          ('OK' if row['basis_converged'] else 'uncertified')+' / '+('verified' if row['selection_verified'] else 'unresolved')])
        value=Table(table,repeatRows=1,colWidths=[45,65,80,80,180])
        value.setStyle(TableStyle([('FONTSIZE',(0,0),(-1,-1),7),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dce7f1')),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
        story.extend([value,PageBreak()])
    path=folder/'exact-duration-coupler-sweep.pdf'
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=40,rightMargin=40,topMargin=32,bottomMargin=32).build(story)
    import pymupdf
    qa=folder/'report-qa';qa.mkdir(exist_ok=True)
    with pymupdf.open(path) as document:
        for number,page in enumerate(document):
            page.get_pixmap(matrix=pymupdf.Matrix(.8,.8)).save(qa/f'page-{number+1}.png')
    return path


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Campaign folder containing manifest.json')
    args=parser.parse_args()
    print(generate(args.input))
