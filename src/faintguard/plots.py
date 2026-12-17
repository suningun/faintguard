"""Real signal/feature figures and explanations of the retained shared forest."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.signal import butter, sosfilt
from .data import ROOT, DATA, OUTPUTS, read_csv, load_split
from .features import FEATURES, arrays_from_rows, current_window, history_features

OUT = OUTPUTS / 'figures'
NAVY, BLUE, GREEN, ORANGE = '#17385b', '#2677b5', '#24977d', '#dd8025'
LABELS = ['Current deviation (z)', '30s net change (z)', '30s sustained drop (z)',
          '30s relative drop', '60s change (z)', '120s change (z)',
          '60s relative drop', '120s relative drop']

def decorate(fig, axes, title, subtitle):
    fig.set_facecolor('#f3f6fa')
    fig.add_artist(Rectangle((0, .91), 1, .09, transform=fig.transFigure,
                             facecolor=NAVY, edgecolor='none', zorder=-1))
    fig.text(.03, .95, title, color='white', fontsize=16, weight='bold', va='center')
    fig.text(.03, .875, subtitle, color=NAVY, fontsize=10, va='center')
    for ax in np.ravel(axes):
        ax.set_facecolor('white')
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.grid(alpha=.14)

def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=180, facecolor=fig.get_facecolor())
    fig.savefig(OUT / f'{name}.svg', facecolor=fig.get_facecolor())
    plt.close(fig)

def module3_figure(rates, reference, vector, example, end):
    first, last = float(np.median(rates[:2])), float(np.median(rates[-2:]))
    center, spread = reference['anchor_bpm'], reference['scale_bpm']
    h60, h120 = reference['lag60_bpm'], reference['lag120_bpm']
    changes = np.diff(rates)
    downward, total = float(np.maximum(-changes, 0).sum()), float(np.abs(changes).sum())
    share = downward / (total + 1e-9)
    calculated = np.array([(last-center)/spread, (last-first)/spread,
        max(0., first-last)/spread*share, max(0., first-last)/max(first, 1.),
        (last-h60)/spread, (last-h120)/spread,
        max(0., h60-last)/max(h60, 1.), max(0., h120-last)/max(h120, 1.)])
    np.testing.assert_allclose(calculated, vector, rtol=1e-12, atol=1e-12)

    fig = plt.figure(figsize=(12, 11.8))
    timeline = fig.add_axes([.13, .665, .83, .155])
    inputs = fig.add_axes([.06, .535, .90, .065])
    table_ax = fig.add_axes([.04, .075, .92, .34])
    decorate(fig, [timeline, inputs, table_ax], 'Module 3: How the eight features are calculated', example)
    timeline.broken_barh([(-130, 10)], (2.08, .40), facecolors=BLUE)
    timeline.broken_barh([(-70, 10)], (1.08, .40), facecolors='#8764b4')
    timeline.broken_barh([(-30, 30)], (.08, .40), facecolors='#e5ebf1')
    timeline.broken_barh([(-30, 10)], (.08, .40), facecolors=BLUE)
    timeline.broken_barh([(-10, 10)], (.08, .40), facecolors=GREEN)
    timeline.text(-117, 2.27, f'H120 = {h120:.3f} BPM: median from 130-120s ago',
                  va='center', fontsize=10.5, color=NAVY)
    timeline.text(-57, 1.27, f'H60 = {h60:.3f} BPM\nmedian from 70-60s ago',
                  va='center', fontsize=10.5, color=NAVY)
    timeline.text(-130, .27, 'First 10s = F; latest 10s = L',
                  va='center', fontsize=10.5, color=NAVY)
    timeline.text(-25, .27, 'F', ha='center', va='center', color='white', weight='bold')
    timeline.text(-5, .27, 'L', ha='center', va='center', color='white', weight='bold')
    timeline.set(xlim=(-140, 2), ylim=(-.05, 2.7), yticks=[.28, 1.28, 2.28],
                 yticklabels=['Current 30s', '60s comparison', '120s comparison'],
                 xticks=[-130, -120, -70, -60, -30, -20, -10, 0],
                 xticklabels=['-130', '-120', '-70', '-60', '-30', '-20', '-10', 'Now'],
                 xlabel=f'Seconds before the current check (Now = {end:.0f}s in the recording)')
    timeline.tick_params(axis='y', length=0)
    timeline.spines[['left', 'right', 'top']].set_visible(False)
    timeline.set_title('The 60s / 120s comparisons are each 10s summaries, not 60s / 120s averages.',
                       fontsize=11, color=NAVY, pad=10, loc='left')
    inputs.axis('off')
    inputs.text(0, 1.12, 'Six 5s pulse-rate medians in the current 30s window (BPM)',
                fontsize=11, color=NAVY, transform=inputs.transAxes)
    for i, rate in enumerate(rates):
        color = '#e4eff9' if i < 2 else '#dff3ed' if i >= 4 else '#eef1f5'
        inputs.add_patch(Rectangle((i/6, .1), 1/6, .8, transform=inputs.transAxes,
                                   facecolor=color, edgecolor='white', lw=2))
        inputs.text((i+.5)/6, .69, f'{30-5*i}-{25-5*i}s ago', ha='center', va='center',
                    fontsize=10, color=NAVY, transform=inputs.transAxes)
        inputs.text((i+.5)/6, .31, f'{rate:.3f}', ha='center', va='center',
                    fontsize=12, weight='bold', color=NAVY, transform=inputs.transAxes)
    fig.text(.06, .515, f'F = median(first two bins) = {first:.3f} BPM;   '
             f'L = median(last two bins) = {last:.3f} BPM', color=NAVY, fontsize=11)
    fig.text(.06, .486, f'B = median(valid history) = {center:.3f} BPM;   '
             f'S = max(2, 1.4826 x MAD) = {spread:.3f} BPM', color=NAVY, fontsize=11)
    fig.text(.06, .465, 'History: same-movement measurements from 300-30s ago. '
             'MAD = median absolute distance from B.', color=NAVY, fontsize=10)
    fig.text(.06, .438, f'q = total downward change / total absolute change across the six bins '
             f'= {downward:.3f} / {total:.3f} = {share:.3f}', color=NAVY, fontsize=10.5)

    formulas = ['(L - B) / S', '(L - F) / S', 'max(F - L, 0) x q / S',
                'max(F - L, 0) / max(F, 1)', '(L - H60) / S', '(L - H120) / S',
                'max(H60 - L, 0) / max(H60, 1)', 'max(H120 - L, 0) / max(H120, 1)']
    substitutions = [f'({last:.3f} - {center:.3f}) / {spread:.3f}',
        f'({last:.3f} - {first:.3f}) / {spread:.3f}',
        f'({first:.3f} - {last:.3f}) x {share:.3f} / {spread:.3f}',
        f'({first:.3f} - {last:.3f}) / {first:.3f}',
        f'({last:.3f} - {h60:.3f}) / {spread:.3f}',
        f'({last:.3f} - {h120:.3f}) / {spread:.3f}',
        f'({h60:.3f} - {last:.3f}) / {h60:.3f}',
        f'({h120:.3f} - {last:.3f}) / {h120:.3f}']
    cells = [[label, rule, numbers, f'{value:.6f}']
             for label, rule, numbers, value in zip(LABELS, formulas, substitutions, vector)]
    table_ax.axis('off')
    table = table_ax.table(cellText=cells, colLabels=['Feature', 'Calculation rule', 'This window', 'Value'],
                          cellLoc='left', colWidths=[.23, .28, .36, .13], bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False); table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#d6dfe8')
        if r == 0:
            cell.set_facecolor(NAVY); cell.set_text_props(color='white', weight='bold')
        else:
            cell.set_facecolor('white' if r % 2 else '#eaf1f8')
    fig.text(.04, .025, 'z uses personal spread S; relative drops are fractions. '
             'Displayed inputs are rounded; values use full precision.', fontsize=10, color=NAVY)
    save(fig, 'module_3_features')


def generate_module_figures():
    from .pulse import multiscale_peaks, metrics
    OUT.mkdir(parents=True, exist_ok=True)
    example_data = json.loads((DATA / 'examples/feature_example.json').read_text())
    end, fs = example_data['window_end'], example_data['sample_rate_hz']
    with np.load(DATA / 'examples/ppg_window.npz') as d:
        time, raw = d['time_seconds'], d['ppg']
        sos = butter(2, [.5, 4.], btype='bandpass', fs=fs, output='sos')
        filtered = sosfilt(sos, raw, zi=d['initial_filter_state'])[0]
    arrays = arrays_from_rows(read_csv(DATA / 'examples/pulse_history.csv.gz'))
    rates = current_window(arrays, end)
    vector, reference = history_features(*arrays, end, rates, 'low')
    np.testing.assert_allclose(vector, [example_data['features'][name] for name in FEATURES], rtol=1e-12, atol=1e-12)
    detected = []
    for bin_end in [end-5, end]:
        lo, hi = np.searchsorted(time, [bin_end-10, bin_end])
        evidence = metrics(time[lo:hi], filtered[lo:hi], bin_end-5, bin_end, fs)
        expected_rate = rates[-2] if bin_end == end-5 else rates[-1]
        np.testing.assert_allclose(evidence['rate_bpm'], expected_rate, atol=1e-10)
        peaks = multiscale_peaks(filtered[lo:hi], fs)+lo
        detected.extend(peaks[(time[peaks] >= bin_end-5) & (time[peaks] < bin_end)])
    detected = np.array(sorted(set(detected)), int)
    selected = (time >= end-30) & (time < end)
    example = f"Real normal-training example: {example_data['participant']}; current check at {end:.0f}s"
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
    decorate(fig, axes, 'Module 1: From raw PPG to detected pulses', example)
    zoom = (time >= end - 10) & (time < end)
    x = time[zoom] - (end - 10)
    axes[0].plot(x, raw[zoom], color=BLUE, lw=1.2)
    axes[0].set(ylabel='Raw PPG (sensor units)', title='Original optical sensor measurements')
    axes[1].plot(x, filtered[zoom], color=GREEN, lw=1.2, label='Causally filtered PPG')
    axes[1].scatter(time[detected] - (end - 10), filtered[detected], color=ORANGE,
                    s=22, zorder=4, label='Detected pulse peaks')
    left, right = detected[2:4]
    interval = time[right] - time[left]
    low, high = float(filtered[zoom].min()), float(filtered[zoom].max())
    y = high + .15 * (high - low)
    axes[1].set_ylim(low - .05 * (high - low), y + .15 * (high - low))
    axes[1].annotate('', xy=(time[left] - (end - 10), y),
                     xytext=(time[right] - (end - 10), y),
                     arrowprops=dict(arrowstyle='<->', color=NAVY))
    axes[1].text((time[left] + time[right]) / 2 - (end - 10), y,
                 f'{interval:.2f}s', ha='center', va='bottom', fontsize=10)
    axes[1].set(ylabel='Filtered PPG (sensor units)', xlabel='Seconds within the displayed 10s segment',
                title='0.5-4 Hz filtering; peak intervals yield pulse-rate estimates', xlim=(0, 10))
    axes[1].legend(loc='lower right', fontsize=9)
    fig.text(.03, .025, f'One illustrated interval: 60 / {interval:.2f}s = {60/interval:.1f} BPM. '
             'Five-second bins summarize multiple intervals; quality passed for this example.', fontsize=9, color=NAVY)
    fig.subplots_adjust(left=.105, right=.98, top=.80, bottom=.12, hspace=.43)
    save(fig, 'module_1_ppg')

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.2), gridspec_kw={'height_ratios': [1.3, 1, .65]})
    decorate(fig, axes, 'Module 2: A 30s window becomes six pulse-rate summaries', example)
    for i in range(6):
        color = BLUE if i % 2 == 0 else GREEN
        axes[0].axvspan(i * 5, (i + 1) * 5, color=color, alpha=.08)
        axes[0].axvline(i * 5, color=NAVY, alpha=.2, lw=.7)
        axes[0].text(i * 5 + 2.5, .96, f'Bin {i+1}', transform=axes[0].get_xaxis_transform(),
                     ha='center', va='top', color=NAVY, fontsize=9)
    axes[0].plot(time[selected] - (end - 30), filtered[selected], color=BLUE, lw=.8)
    axes[0].set(xlim=(0, 30), ylabel='Filtered PPG', title='Thirty seconds of real, quality-passed PPG')
    axes[1].stairs(rates, np.arange(0, 31, 5), baseline=None, color=GREEN, lw=2)
    axes[1].scatter(np.arange(2.5, 30, 5), rates, color=GREEN, s=25)
    pad = max(1.5, np.ptp(rates) * .4)
    for i, rate in enumerate(rates):
        axes[1].text(i * 5 + 2.5, rate + pad * .2, f'{rate:.2f}', ha='center', fontsize=9)
    axes[1].set(xlim=(0, 30), ylim=(rates.min() - pad, rates.max() + pad), ylabel='Median pulse (BPM)',
                title='Each 5s bin contributes one median pulse rate', xlabel='Seconds from window start')
    axes[2].broken_barh([(0, 30)], (1.1, .55), facecolors=BLUE)
    axes[2].broken_barh([(5, 30)], (.2, .55), facecolors=GREEN)
    axes[2].set(xlim=(-5, 36), ylim=(0, 1.9), yticks=[1.375, .475],
                yticklabels=['Current check', 'Next check'], xlabel='Seconds from current window start')
    axes[2].annotate('5s shift', xy=(0, 1.8), xytext=(5, 1.8), ha='center', fontsize=9,
                     arrowprops=dict(arrowstyle='<->'))
    fig.text(.03, .02, 'Next check uses a new 30s window shifted by 5s. No future prediction interval is shown.',
             fontsize=9, color=NAVY)
    fig.subplots_adjust(left=.12, right=.98, top=.81, bottom=.11, hspace=.65)
    save(fig, 'module_2_windows')

    module3_figure(rates, reference, vector, example, end)

    return [OUT / f"module_{i}_{name}.png" for i,name in [(1,"ppg"),(2,"windows"),(3,"features")]]


def explain_model(model=None):
    """Selected-model feature distributions, score margins and one isolation path."""
    from .model import load_model, score
    model = model or load_model()
    OUT.mkdir(parents=True, exist_ok=True)
    train = load_split('train')
    chosen = [r for r in train['rows'] if r['history_ready'] and r['context'] == 'low']
    X = train['personal'][[r['advanced_index'] for r in chosen]]
    example = json.loads((DATA / 'examples/feature_example.json').read_text())
    vector = np.array([example['features'][name] for name in FEATURES])
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for i, ax in enumerate(axes.flat):
        ax.hist(X[:, i], bins=24, color=BLUE, alpha=.8)
        ax.axvline(vector[i], color=ORANGE, lw=2)
        ax.set(title=LABELS[i], ylabel='Training windows')
        ax.grid(alpha=.15)
    fig.suptitle('Shared personal-feature forest: normal training distributions\nOrange line: the illustrated wearer window', color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, .91))
    save(fig, 'model_feature_distributions')

    normal = score(model, load_split('test'))
    margins = [r['score']-r['threshold'] for r in normal if r['scorable']]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(margins, bins=50, color=BLUE)
    ax.axvline(0, color=ORANGE, lw=2, label='Each window\'s applicable alert threshold')
    ax.set(title='Normal test: score relative to the routed threshold', xlabel='Anomaly score minus threshold', ylabel='Scorable windows')
    ax.legend(); ax.grid(alpha=.15); fig.tight_layout()
    save(fig, 'model_normal_scores')

    forest = model['models']['low']; tree = forest.estimators_[0]
    columns = forest.estimators_features_[0]
    leaf = tree.apply(vector[columns].reshape(1, -1))[0]
    nodes = tree.decision_path(vector[columns].reshape(1, -1)).indices
    lines = []
    for node in nodes:
        if node == leaf:
            lines.append(f"Leaf: {tree.tree_.n_node_samples[node]} training windows")
            continue
        feature = columns[tree.tree_.feature[node]]
        threshold = tree.tree_.threshold[node]
        op = '<=' if vector[feature] <= threshold else '>'
        lines.append(f'{LABELS[feature]}: {vector[feature]:.3f} {op} {threshold:.3f}')
    fig, ax = plt.subplots(figsize=(11, 5)); ax.axis('off')
    ax.set_title('One window follows this path through tree 1', color=NAVY, fontsize=15)
    for i, line in enumerate(lines):
        ax.text(.04, .92-i*.10, line, transform=ax.transAxes, fontsize=11,
                bbox=dict(boxstyle='round,pad=.35', facecolor='#eaf1f8', edgecolor='#ccd9e6'))
    fig.text(.04, .025, 'The anomaly score aggregates isolation paths across all 128 trees; this is one path only.', color=NAVY, fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, 1)); save(fig, 'model_isolation_path')
    return [OUT / f'{name}.png' for name in ['model_feature_distributions', 'model_normal_scores', 'model_isolation_path']]


def plot_tilt_cases(evaluation):
    """Past-only pulse history at the fixed -5s probes."""
    rows = read_csv(DATA / 'tilt/bins.csv.gz')
    stream, exact, _ = evaluation['reserved']
    cases = [r for r in exact if r['lead_seconds'] == 5]
    fig, axes = plt.subplots(4, 3, figsize=(13, 11))
    for event, ax in zip(cases, axes.flat):
        cutoff = event['end_seconds']
        history = [r for r in rows if r['source_file'] == event['source_file']
                   and cutoff-180 <= float(r['end_seconds']) <= cutoff and r['valid'] == 'True']
        ax.plot([float(r['end_seconds'])-cutoff for r in history],
                [float(r['rate_bpm']) for r in history], color=BLUE, lw=1)
        ax.axhline(event['recent_anchor_bpm'], color=GREEN, ls='--', lw=1)
        ax.axvspan(-30, 0, color=GREEN, alpha=.1)
        ax.set(title=f"{event['sample_file'].split('/')[-1]}: {'flagged' if event['flagged'] else 'not flagged'}",
               xlabel='Seconds before the -5s check', ylabel='Pulse (BPM)')
        ax.grid(alpha=.15)
    fig.suptitle('HR-related reserved tilt cases: observations available at the -5s check\nShading: current 30s; dashed line: earlier personal median', color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, .94)); save(fig, 'hr_tilt_cases')
    return OUT / 'hr_tilt_cases.png'
