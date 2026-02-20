import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

tree = ET.parse('./Spectrum_18-02-2026.xml')
root = tree.getroot()

c0 = float(root.findall('.//Coefficient')[0].text)
c1 = float(root.findall('.//Coefficient')[1].text)
c2 = float(root.findall('.//Coefficient')[2].text)
mtime = int(root.find('.//MeasurementTime').text)

counts = np.array([int(dp.text) for dp in root.findall('.//DataPoint')])
channels = np.arange(len(counts))
energies = c0 + c1*channels + c2*channels**2

def ch(E):
    a, b, cc = c2, c1, c0-E
    return int((-b + np.sqrt(b**2 - 4*a*cc))/(2*a))

# Baseline sidebands and peak region
ch_lb_lo, ch_lb_hi = ch(50), ch(62)
ch_rb_lo, ch_rb_hi = ch(94), ch(110)
ch_pk_lo, ch_pk_hi = ch(62), ch(94)

left_e = np.mean(energies[ch_lb_lo:ch_lb_hi])
left_c = np.mean(counts[ch_lb_lo:ch_lb_hi])
right_e = np.mean(energies[ch_rb_lo:ch_rb_hi])
right_c = np.mean(counts[ch_rb_lo:ch_rb_hi])

slope = (right_c - left_c) / (right_e - left_e)
intercept = left_c - slope * left_e

peak_e = energies[ch_pk_lo:ch_pk_hi]
peak_c = counts[ch_pk_lo:ch_pk_hi]
baseline_vals = slope * peak_e + intercept
excess = peak_c - baseline_vals
net = np.sum(excess)
total = np.sum(peak_c)
sigma = net / np.sqrt(total)

# ---- PLOT ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor('#0d1117')
for ax in [ax1, ax2]:
    ax.set_facecolor('#0d1117')
    ax.tick_params(colors='#c9d1d9')
    ax.xaxis.label.set_color('#c9d1d9')
    ax.yaxis.label.set_color('#c9d1d9')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')

# Left panel: full spectrum
mask_600 = energies <= 600
ax1.semilogy(energies[mask_600], np.maximum(counts[mask_600], 0.5),
             color='#58a6ff', linewidth=0.9, alpha=0.9)
ax1.set_xlabel('Energy (keV)', fontsize=12)
ax1.set_ylabel('Counts (log scale)', fontsize=12)
ax1.set_title(f'Radiacode 110 — Wall Spectrum\n{mtime/3600:.1f} hour acquisition',
              color='#e6edf3', fontsize=12)
ax1.set_xlim(0, 600)
ax1.set_ylim(0.5, None)
ax1.grid(True, alpha=0.15, color='#30363d')
ax1.axvspan(62, 94, alpha=0.12, color='#ffa657')

annotations = [
    (81,  'Pb K-α/β\n(XRF)'),
    (186, 'Ac-228'),
    (239, 'Tl-208'),
    (352, 'Bi-214'),
    (511, '511 keV'),
    (583, 'Tl-208\n583'),
]
for ex, label in annotations:
    cidx = ch(ex)
    if cidx < len(counts):
        ax1.annotate(label, xy=(ex, counts[cidx]),
                    xytext=(ex+20, max(counts[cidx]*2.5, 10)),
                    color='#ff7b72', fontsize=7,
                    arrowprops=dict(arrowstyle='->', color='#ff7b72', lw=0.8),
                    ha='left',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='#161b22',
                             edgecolor='#ff7b72', alpha=0.8))

# Right panel: Pb K detail with baseline subtraction
inset_lo, inset_hi = ch(45), ch(115)
e_in = energies[inset_lo:inset_hi]
c_in = counts[inset_lo:inset_hi]
baseline_in = slope * e_in + intercept

ax2.plot(e_in, c_in, color='#58a6ff', linewidth=1.2, label='Measured')
ax2.plot(e_in, baseline_in, color='#ff7b72', linewidth=1.2,
         linestyle='--', label='Continuum baseline')
ax2.fill_between(peak_e, baseline_vals, peak_c,
                  where=(peak_c >= baseline_vals),
                  alpha=0.35, color='#ffa657',
                  label=f'XRF excess: {net:.0f} cts ({net/total*100:.0f}%)')
ax2.axvline(74.97, color='#3fb950', linestyle=':', linewidth=1, alpha=0.8)
ax2.axvline(84.94, color='#3fb950', linestyle=':', linewidth=1, alpha=0.8)
ymax = max(c_in) * 1.1
ax2.text(74.97, ymax*0.95, 'K-α\n75.0 keV', color='#3fb950', fontsize=8, ha='center', va='top')
ax2.text(84.94, ymax*0.95, 'K-β\n85.0 keV', color='#3fb950', fontsize=8, ha='center', va='top')
ax2.set_xlabel('Energy (keV)', fontsize=12)
ax2.set_ylabel('Counts', fontsize=12)
ax2.set_title(f'Pb K-α/β Region — {mtime/3600:.1f} hr scan\nNet XRF: {net:.0f} counts ({sigma:.0f}σ)',
              color='#e6edf3', fontsize=12)
ax2.set_xlim(45, 115)
ax2.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=9)
ax2.grid(True, alpha=0.15, color='#30363d')

plt.tight_layout(pad=1.5)
plt.savefig('pb_xrf_3hr.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
