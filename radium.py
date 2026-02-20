import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

tree = ET.parse('./Spectrum_19-02-2026.xml')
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

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
fig.patch.set_facecolor('#0d1117')
for ax in [ax1, ax2]:
    ax.set_facecolor('#0d1117')
    ax.tick_params(colors='#c9d1d9')
    ax.xaxis.label.set_color('#c9d1d9')
    ax.yaxis.label.set_color('#c9d1d9')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')

# Full spectrum 0-1900 keV
mask = (energies >= 0) & (energies <= 1900)
ax1.semilogy(energies[mask], np.maximum(counts[mask], 0.5),
             color='#58a6ff', linewidth=0.9, alpha=0.9)
ax1.set_xlabel('Energy (keV)', fontsize=12)
ax1.set_ylabel('Counts (log scale)', fontsize=12)
ax1.set_title(f'Ra-226 Sealed Vial (Watch Hands) — {mtime/60:.0f} min acquisition\n216 CPS mean rate',
              color='#e6edf3', fontsize=13)
ax1.set_xlim(0, 1900)
ax1.grid(True, alpha=0.15, color='#30363d')
ax1.axvspan(62, 94, alpha=0.1, color='#ffa657')

# (energy, peak_counts, label, text_x, text_y)
annotations = [
    (75,     2618, 'Pb K-α/β\n(chain XRF)', 120,  5000),
    (186.2,  618,  'Ra-226\n186 keV',        230,  2000),
    (241.9,  488,  'Pb-214\n242 keV',        290,  1500),
    (295.2,  581,  'Pb-214\n295 keV',        340,  2000),
    (351.9,  628,  'Bi-214\n352 keV',        410,  2000),
    (609.3,  213,  'Bi-214\n609 keV',        660,  600),
    (768.4,  56,   'Bi-214\n768 keV',        820,  200),
    (1120.3, 49,   'Bi-214\n1120 keV',       1170, 200),
    (1764.5, 13,   'Bi-214\n1764 keV',       1820, 60),
]

for ex, ey, label, tx, ty in annotations:
    ax1.annotate(label, xy=(ex, ey),
                xytext=(tx, ty),
                color='#ff7b72', fontsize=7.5,
                arrowprops=dict(arrowstyle='->', color='#ff7b72', lw=0.8),
                ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#161b22',
                         edgecolor='#ff7b72', alpha=0.85))

# Low energy zoom: 0-250 keV
mask2 = (energies >= 0) & (energies <= 250)
ax2.plot(energies[mask2], counts[mask2], color='#58a6ff', linewidth=1.0, alpha=0.9)
ax2.set_xlabel('Energy (keV)', fontsize=12)
ax2.set_ylabel('Counts (linear)', fontsize=12)
ax2.set_title('Low Energy Detail (0–250 keV) — Pb K X-rays from Ra-226 chain (intrinsic)',
              color='#e6edf3', fontsize=12)
ax2.set_xlim(0, 250)
ax2.grid(True, alpha=0.15, color='#30363d')
ax2.axvspan(62, 94, alpha=0.15, color='#ffa657', label='Pb K region')

ax2.axvline(74.97, color='#3fb950', linestyle=':', linewidth=1.2, alpha=0.8)
ax2.axvline(84.94, color='#3fb950', linestyle=':', linewidth=1.2, alpha=0.8)
ax2.text(74.97, 2400, 'K-α\n75 keV', color='#3fb950', fontsize=8, ha='center', va='top')
ax2.text(84.94, 2400, 'K-β\n85 keV', color='#3fb950', fontsize=8, ha='center', va='top')
ax2.axvline(186.2, color='#ff7b72', linestyle=':', linewidth=1, alpha=0.6)
ax2.text(186.2, 2400, 'Ra-226\n186 keV', color='#ff7b72', fontsize=8, ha='center', va='top')
ax2.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=9)

plt.tight_layout(pad=1.5)
plt.savefig('radium_spectrum.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
