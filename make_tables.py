"""Generate every number and table of the v3 paper from results/*.json -> ./tables/ (or $FSHTI_GEN)"""
import json, glob, os, numpy as np
R = lambda f: json.load(open(os.path.join('results', f)))
_PAPER = 'paper'
OUT = os.environ.get('FSHTI_GEN') or (os.path.join(_PAPER, 'gen') if os.path.isdir(_PAPER) else 'tables')
os.makedirs(OUT, exist_ok=True)
mac = {}
def M(k, v): mac[k] = v
def pct(x, d=1): return f'{100 * x:.{d}f}'
# ---------------- E1
e1 = R('res_e1.json')
rows = [('Isolated MLP', 'Isolated MLP', 'no'), ('Isolated AE~\\cite{meidan2018}', 'Isolated AE [N-BaIoT]', 'no'),
        ('FedAvg-AE (D\\"IoT-style)~\\cite{diot}', 'FedAvg-AE [DIoT-style]', 'no'), ('FedAvg-MLP~\\cite{rey2022}', 'FedAvg-MLP [Rey et al.]', 'no'),
        ('FedProx-MLP~\\cite{fedprox}', 'FedProx-MLP', 'no'), ('FSHTI-FL (clip + trim)', 'FSHTI-FL (clip+trim)', 'no'),
        ('Isolated + signatures', 'Isolated MLP + signatures', 'no'), ('\\quad + benign check', 'Isolated MLP + signatures + check', 'no'),
        ('FSHTI full (FL + signatures)', 'FSHTI full (FL + signatures)', 'no'), ('\\quad + benign check', 'FSHTI full + check', 'no'),
        ('Centralised (upper bound)', 'Centralised (raw export)', 'yes')]
t = ['\\begin{tabular}{lcccc}', '\\toprule', 'Method & F1 & TPR$_u$ & FPR (\\%) & Raw out\\\\', '\\midrule']
for lab, k, raw in rows:
    v = e1[k]; f = lambda m: (np.mean([x[m] for x in v]), np.std([x[m] for x in v]))
    if k.startswith('Centralised'): t.append('\\midrule')
    t.append(f"{lab} & ${f('f1')[0]:.3f}{{\\pm}}{f('f1')[1]:.3f}$ & ${f('tpr_unseen')[0]:.3f}{{\\pm}}{f('tpr_unseen')[1]:.3f}$ & {100*f('fpr')[0]:.2f} & {raw}\\\\")
t += ['\\bottomrule', '\\end{tabular}']
open(os.path.join(OUT, 'tab_det.tex'), 'w').write('\n'.join(t) + '\n')
g = lambda k, m: float(np.mean([x[m] for x in e1[k]]))
M('isoTPRu', f"{g('Isolated MLP','tpr_unseen'):.3f}"); M('flTPRu', f"{g('FSHTI-FL (clip+trim)','tpr_unseen'):.3f}")
M('fedavgTPRu', f"{g('FedAvg-MLP [Rey et al.]','tpr_unseen'):.3f}"); M('fedaeTPRu', f"{g('FedAvg-AE [DIoT-style]','tpr_unseen'):.3f}")
M('isosigTPRu', f"{g('Isolated MLP + signatures','tpr_unseen'):.3f}"); M('fullTPRu', f"{g('FSHTI full (FL + signatures)','tpr_unseen'):.3f}")
M('fullFPR', pct(g('FSHTI full (FL + signatures)','fpr'), 2)); M('fullckFPR', pct(g('FSHTI full + check','fpr'), 2))
M('fullckTPRu', f"{g('FSHTI full + check','tpr_unseen'):.3f}"); M('isoFPR', pct(g('Isolated MLP','fpr'), 2))
M('isosigFPR', pct(g('Isolated MLP + signatures','fpr'), 2)); M('isosigckFPR', pct(g('Isolated MLP + signatures + check','fpr'), 2))
M('isosigckTPRu', f"{g('Isolated MLP + signatures + check','tpr_unseen'):.3f}")
M('sigPerHome', f"{np.mean([x['per_home'] for x in e1['_sig']]):.1f}")
# ---------------- E2
e2 = R('res_e2.json')
def e2v(n, k, j): return float(np.mean([x[k][j] for x in e2 if x['n'] == n]))
for n in [0, 1, 2, 4, 6]:
    for k, nm in [('local', 'Loc'), ('local+enf', 'Enf'), ('local+prov', 'Prov'), ('local+enf+check', 'EnfCk'), ('local+prov+check', 'ProvCk'), ('fl_pre', 'Flpre')]:
        M(f'eTwo{nm}TPR{"abcdefg"[n]}', f'{e2v(n, k, 0):.3f}'); M(f'eTwo{nm}FPR{"abcdefg"[n]}', pct(e2v(n, k, 1), 2))
    if n:
        for k in [1, 5]: M(f'eTwoFlk{ {1: "One", 5: "Five"}[k]}TPR{"abcdefg"[n]}', f"{e2v(n, f'fl_k{k}', 0):.3f}")
M('fpAlert', pct(np.mean([x['fp_alert_rate'] for x in e2]), 1))
M('ampl', f"{np.mean([x['local+enf'][1] / x['local'][1] for x in e2]):.1f}")
M('amplck', f"{np.mean([x['local+enf+check'][1] / x['local'][1] for x in e2]):.2f}")
t = ['\\begin{tabular}{lccccc}', '\\toprule', '$n$ reporting homes & 0 & 1 & 2 & 4 & 6\\\\', '\\midrule']
for lab, k in [('Local MLP', 'local'), ('+ provisional (m=1)', 'local+prov'), ('+ enforced (m=2)', 'local+enf'), ('+ enforced + check', 'local+enf+check'), ('Pre-campaign FL model', 'fl_pre')]:
    t.append(lab + ' & ' + ' & '.join(f'{e2v(n, k, 0):.2f} / {100*e2v(n, k, 1):.1f}' for n in [0, 1, 2, 4, 6]) + '\\\\')
t.append('FL, 5 rounds after report & -- & ' + ' & '.join(f"{e2v(n, 'fl_k5', 0):.2f} / {100*e2v(n, 'fl_k5', 1):.1f}" for n in [1, 2, 4, 6]) + '\\\\')
t += ['\\bottomrule', '\\end{tabular}']
open(os.path.join(OUT, 'tab_novel.tex'), 'w').write('\n'.join(t) + '\n')
# ---------------- E3
e3 = R('res_e3.json')
M('miaAUC', f"{np.mean([x['auc'] for x in e3['mia']]):.3f}"); M('miaMax', f"{max(x['auc'] for x in e3['mia']):.3f}")
P = {(x['defence'], x['sigma']): x['auc'] for x in e3['property']}
M('propNone', f"{P[('none', 0)]:.2f}"); M('propDp', f"{P[('dpsgd', 1.0)]:.2f}"); M('propDpTwo', f"{P[('dpsgd', 2.0)]:.2f}")
M('propHhA', f"{P[('hh_noise', 0.05)]:.2f}"); M('propHhB', f"{P[('hh_noise', 0.2)]:.2f}")
S = {x['s']: x for x in e3['signature']}
for s, nm in [(0.0, 'Zero'), (0.5, 'Half'), (1.0, 'One'), (2.0, 'Two'), (4.0, 'Four')]:
    M(f'sigDev{nm}', pct(S[s]['device_acc'], 0)); M(f'sigCls{nm}', pct(S[s]['devclass_acc'], 0))
M('sigMaj', pct(np.mean([x['majority'] for x in e3['signature']]), 0))
# ---------------- E4
e4 = R('res_e4.json')
RB = {(x['sigma'], x['s']): x['eps'] for x in e4['record_budget']}
t = ['\\begin{tabular}{lcccc}', '\\toprule', 'DP-SGD $\\sigma$ $\\backslash$ signature $s$ & -- & 0.5 & 2 & 8\\\\', '\\midrule']
for sg in [0.0, 1.0, 2.0]:
    t.append(('--' if sg == 0 else f'{sg:g}') + ' & ' + ' & '.join('--' if (sg == 0 and s == 0) else f'{RB[(sg, s)]:.1f}' for s in [0.0, 0.5, 2.0, 8.0]) + '\\\\')
t += ['\\bottomrule', '\\end{tabular}']
open(os.path.join(OUT, 'tab_eps.tex'), 'w').write('\n'.join(t) + '\n')
U = {x['sigma']: x for x in e4['record_utility']}
M('dpOneFPR', pct(U[1.0]['fpr'], 2)); M('dpOneTPRu', f"{U[1.0]['tpr_unseen']:.3f}"); M('dpTwoTPRu', f"{U[2.0]['tpr_unseen']:.3f}"); M('dpTwoFPR', pct(U[2.0]['fpr'], 2))
M('dpTwoEps', f"{U[2.0]['eps_30rounds']:.1f}")
HH = {(x['N'], x['eps']): x for x in e4['household']}
for (N, e), nm in [((24, 3.0), 'A'), ((24, 8.0), 'B'), ((1000, 3.0), 'C'), ((10000, 3.0), 'D'), ((100000, 3.0), 'E')]:
    M(f'hh{nm}FPR', pct(HH[(N, e)]['fpr'], 2)); M(f'hh{nm}TPRu', f"{HH[(N, e)]['tpr_unseen']:.3f}"); M(f'hh{nm}z', f"{HH[(N, e)]['z']:.2f}")
# ---------------- E5
if os.path.exists('results/res_e5.json'):
    e5 = R('res_e5.json'); inj = e5['inject']
    t = ['\\begin{tabular}{lccccc}', '\\toprule', 'Attacker identities $K$ & 1 & 2 & 4 & 8 & 16\\\\', '\\midrule']
    for lab, k in [('D1 enrolled, $m{=}2$', 'D1'), ('D2 + trust (no farming)', 'D2_farm0'), ('D2 + trust (3 epochs farmed)', 'D2_farm3')]:
        t.append(lab + ' & ' + ' & '.join(f"{100*np.mean([r[k + '_accepted'] for r in inj if r['K'] == K]):.0f} / {100*np.mean([r[k + '_fpr'] for r in inj if r['K'] == K]):.1f}" for K in [1, 2, 4, 8, 16]) + '\\\\')
    t.append('D3 = D2 farmed + check & ' + ' & '.join(f"-- / {100*np.mean([r['D3_farm3_fpr'] for r in inj if r['K'] == K]):.1f}" for K in [1, 2, 4, 8, 16]) + '\\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(OUT, 'tab_sybil.tex'), 'w').write('\n'.join(t) + '\n')
    M('injBase', pct(np.mean([r['fpr_none'] for r in inj]), 2))
    M('injDoneK', pct(np.mean([r['D1_fpr'] for r in inj if r['K'] == 2]), 0)); M('injDthreeMax', pct(max(np.mean([r['D3_farm3_fpr'] for r in inj if r['K'] == K]) for K in [1, 2, 4, 8, 16]), 1))
    M('injDoneKone', pct(np.mean([r['D1_accepted'] for r in inj if r['K'] == 1]), 0))
    F = e5['fl']
    t = ['\\begin{tabular}{llcccccc}', '\\toprule', 'Attack & Rule & \\multicolumn{6}{c}{colluders $K$ (of $24{+}K$ clients)}\\\\', ' & & 0 & 2 & 4 & 6 & 8 & 12\\\\', '\\midrule']
    for at in ['flip', 'alie']:
        for ru in ['mean', 'trimmed', 'median']:
            def cell(K):
                rr = [r for r in F if r['attack'] == at and r['rule'] == ru and r['K'] == K]
                tp = np.mean([r['tpr'] for r in rr]); fp = np.mean([r['fpr'] for r in rr])
                return '0.00$^*$' if fp > 0.5 else f'{tp:.2f}'
            t.append(f"{'label-flip' if at == 'flip' else 'ALIE'} & {ru} & " + ' & '.join(cell(K) for K in [0, 2, 4, 6, 8, 12]) + '\\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(OUT, 'tab_flpois.tex'), 'w').write('\n'.join(t) + '\n')
# ---------------- E6
fs = sorted(glob.glob('results/res_e6_*.json'))
if fs:
    e6 = sum([json.load(open(f)) for f in fs], [])
    t = ['\\begin{tabular}{lcccccc}', '\\toprule', 'Slot & Outages & Prot. & Median & p90 & Hit first & Up / down\\\\', ' & & (\\%) & delay (h) & (h) & (\\%) & (KB/day)\\\\', '\\midrule']
    for sl in [0.25, 1.0, 6.0, 24.0]:
        for po, co in [(0.0, False), (0.05, False), (0.2, False), (0.05, True)]:
            rr = [r for r in e6 if r['slot_h'] == sl and r['p_out'] == po and r['cloud_outage'] == co]
            if not rr: continue
            d = [r['delay_median_h'] for r in rr if r['delay_median_h'] is not None]; d9 = [r['delay_p90_h'] for r in rr if r['delay_p90_h'] is not None]
            lab = {0.25: '15 min', 1.0: '1 h', 6.0: '6 h', 24.0: '24 h'}[sl]
            ol = 'none' if po == 0 else (f'{int(po*100)}\\%/h' + (' + cloud 6 h' if co else ''))
            t.append(f"{lab} & {ol} & {100*np.mean([r['protected'] for r in rr]):.0f} & {np.mean(d):.2f} & {np.mean(d9):.2f} & {100*np.mean([r['infected_before_protected'] for r in rr]):.0f} & {np.mean([r['up_bytes_per_home_day'] for r in rr])/1e3:.1f} / {np.mean([r['down_bytes_per_home_day'] for r in rr])/1e3:.0f}\\\\")
    t += ['\\bottomrule', '\\end{tabular}']
    open(os.path.join(OUT, 'tab_proto.tex'), 'w').write('\n'.join(t) + '\n')
    M('protoRejected', str(int(np.sum([r['rejected_replay_tamper'] for r in e6])))); M('protoRuns', str(len(e6)))
# ---------------- E7 + MCU
e7 = R('res_e7.json')['rows']
for r, nm in zip(e7, ['A', 'B', 'C', 'D', 'E']):
    M(f'tim{nm}Occ', f"{r['hourly occupancy']:.2f}"); M(f'tim{nm}Away', f"{r['away day']:.2f}")
M('timPadDrop', pct(e7[4]['dropped_frac'], 2))
mh = R('mcu_host.json'); mf = R('mcu_footprint.json')
M('mcuAgree', f"{mh['agree']}/{mh['n']}"); M('hostInferUs', f"{mh['infer_us']:.1f}"); M('hostMatchUs', f"{mh['match_us']:.1f}")
for cpu, nm in [('cortex-m0plus', 'Mzero'), ('cortex-m4', 'Mfour'), ('cortex-m7', 'Mseven')]:
    M(f'code{nm}', str(mf[cpu]['code_bytes']))
M('modelBytes', str(mf['cortex-m7']['model_bytes'])); M('projBytes', str(mf['cortex-m7']['projection_bytes'])); M('sigStore', str(mf['cortex-m7']['signature_store_32_bytes']))
M('stackBytes', str(mf['stack_estimate_bytes']))
if os.path.exists(os.path.join('results', 'mcu_board.json')):
    b = R('mcu_board.json'); br = b['result']; hz = br['cpu_hz']
    M('boardMHz', str(hz // 1000000)); M('boardAgree', f"{br['agree']}/{br['n']}")
    M('boardInferCyc', f"{br['infer_cyc']:,}".replace(',', '{,}')); M('boardInferUs', f"{br['infer_cyc'] / hz * 1e6:.0f}")
    M('boardMatchCyc', f"{br['match_cyc']:,}".replace(',', '{,}')); M('boardMatchUs', f"{br['match_cyc'] / hz * 1e6:.0f}")
    M('boardVerifyMcyc', f"{br['verify_cyc'] / 1e6:.2f}"); M('boardVerifyMs', f"{br['verify_cyc'] / hz * 1e3:.1f}")
    M('boardStack', f"{br['stack_used']:,}".replace(',', '{,}'))
import abstraction as A, nn
M('sigBody', str(A.SIG_BODY)); M('sigWire', str(A.SIG_WIRE)); M('nParams', f'{nn.nparams():,}'.replace(',', '{,}'))
open(os.path.join(OUT, 'numbers.tex'), 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(mac.items())) + '\n')
print(len(mac), 'macros;', sorted(os.listdir(OUT)))
