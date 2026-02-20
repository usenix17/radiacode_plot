#!/usr/bin/env python3
"""
radiacode_plot.py — Generalized Radiacode XML spectrum plotter

Usage:
    python3 radiacode_plot.py spectrum.xml
    python3 radiacode_plot.py spectrum.xml --output my_plot.png
    python3 radiacode_plot.py spectrum.xml --xrf-lo 62 --xrf-hi 94
    python3 radiacode_plot.py spectrum.xml --no-xrf
    python3 radiacode_plot.py spectrum.xml --xmax 1900
"""

import argparse
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
# pylint: disable-next=wrong-import-position
import matplotlib.pyplot as plt


# ── Known gamma lines for annotation ─────────────────────────────────────────
# Format: (energy_keV, label, chain)
KNOWN_LINES = [
    # Ra-226 chain
    (186.2,  'Ra-226',  'ra226'),
    (241.9,  'Pb-214',  'ra226'),
    (295.2,  'Pb-214',  'ra226'),
    (351.9,  'Bi-214',  'ra226'),
    (609.3,  'Bi-214',  'ra226'),
    (768.4,  'Bi-214',  'ra226'),
    (1120.3, 'Bi-214',  'ra226'),
    (1764.5, 'Bi-214',  'ra226'),
    # Th-232 chain
    (238.6,  'Pb-212',  'th232'),
    (277.4,  'Tl-208',  'th232'),
    (300.1,  'Pb-212',  'th232'),
    (338.3,  'Ac-228',  'th232'),
    (583.2,  'Tl-208',  'th232'),
    (911.2,  'Ac-228',  'th232'),
    (968.9,  'Ac-228',  'th232'),
    (2614.5, 'Tl-208',  'th232'),
    # Common
    (511.0,  '511 keV\nannihilation', 'other'),
    (1460.8, 'K-40',    'other'),
    (59.5,   'Am-241',  'other'),
]

# Pb K X-ray lines
PB_K_ALPHA = 74.97
PB_K_BETA  = 84.94

CHAIN_COLORS = {
    'ra226': '#ff7b72',
    'th232': '#ffa657',
    'other': '#d2a8ff',
}

CHAIN_LABELS = {
    'ra226': 'Ra-226 chain',
    'th232': 'Th-232 chain',
    'other': 'Other',
}


def parse_xml(filepath):
    """Parse a Radiacode XML spectrum file.

    Extracts the quadratic energy calibration coefficients, measurement
    time, per-channel counts, and metadata from the XML tree.

    Args:
        filepath: Path to the Radiacode XML spectrum file.

    Returns:
        dict: Spectrum data with keys:
            - 'counts' (np.ndarray): Per-channel count array.
            - 'energies' (np.ndarray): Calibrated energy per channel (keV).
            - 'mtime' (int): Measurement time in seconds.
            - 'c0' (float): Calibration constant term.
            - 'c1' (float): Calibration linear term.
            - 'c2' (float): Calibration quadratic term.
            - 'name' (str): Spectrum name from file metadata.
            - 'serial' (str): Device serial number.
            - 'cps' (float): Mean counts per second.

    Raises:
        ET.ParseError: If the XML file is malformed.
        AttributeError: If required XML elements are missing.
    """
    tree = ET.parse(filepath)
    root = tree.getroot()

    coeffs = root.findall('.//Coefficient')
    c0 = float(coeffs[0].text)
    c1 = float(coeffs[1].text)
    c2 = float(coeffs[2].text)

    mtime = int(root.find('.//MeasurementTime').text)

    counts = np.array([int(dp.text) for dp in root.findall('.//DataPoint')])
    channels = np.arange(len(counts))
    energies = c0 + c1 * channels + c2 * channels**2

    name = root.findtext('.//SpectrumName') or filepath
    serial = root.findtext('.//SerialNumber') or ''

    return {
        'counts': counts,
        'energies': energies,
        'mtime': mtime,
        'c0': c0, 'c1': c1, 'c2': c2,
        'name': name,
        'serial': serial,
        'cps': np.sum(counts) / mtime,
    }


def energy_to_channel(energy, c0, c1, c2):
    """Convert energy (keV) to channel index via quadratic calibration.

    Solves ``c0 + c1 * ch + c2 * ch**2 = energy`` for *ch* using the
    quadratic formula, returning the positive root.

    Args:
        energy (float): Target energy in keV.
        c0 (float): Calibration constant term.
        c1 (float): Calibration linear coefficient.
        c2 (float): Calibration quadratic coefficient.

    Returns:
        int or None: Channel index closest to *energy*, or ``None`` if
        the discriminant is negative (energy outside calibration range).
    """
    a, b, cc = c2, c1, c0 - energy
    disc = b**2 - 4 * a * cc
    if disc < 0:
        return None
    ch = int((-b + np.sqrt(disc)) / (2 * a))
    return ch


def find_peaks_near(energies, counts, target_lines,  # pylint: disable=too-many-locals
                    window_kev=8, min_concordant=2):
    """Find annotatable peaks near known gamma lines.

    A chain is only confirmed if at least ``min_concordant`` of its lines
    are detected above noise.  This prevents single-line false positives
    where two chains share a similar energy (e.g. Pb-212 at 238.6 keV
    vs Pb-214 at 241.9 keV).

    Single-line nuclides (Am-241, K-40, 511 keV) are exempt from the
    concordance requirement since they have no chain context.

    Args:
        energies (np.ndarray): Calibrated energy array (keV), one per
            channel.
        counts (np.ndarray): Count array, same length as *energies*.
        target_lines (list[tuple[float, str, str]]): Known lines as
            ``(energy_keV, label, chain)`` triples.
        window_kev (float): Half-width of the search window around each
            target line in keV.
        min_concordant (int): Minimum number of detected lines required
            to confirm a multi-line decay chain.

    Returns:
        tuple[list[dict], Counter]: A two-element tuple of:
            - Confirmed peaks, each a dict with keys ``'energy'``,
              ``'label'``, ``'chain'``, ``'peak_e'``, ``'peak_c'``.
            - A ``Counter`` mapping chain names to the number of raw
              detected lines (before concordance filtering).
    """
    single_line_chains = {'other'}

    # First pass: find all lines with detectable counts
    detected = []
    for line_energy, label, chain in target_lines:
        mask = np.abs(energies - line_energy) < window_kev
        if not np.any(mask):
            continue
        local_counts = counts[mask]
        local_e = energies[mask]
        if max(local_counts) < 2:
            continue
        peak_idx = np.argmax(local_counts)
        detected.append({
            'energy': line_energy,
            'label': label,
            'chain': chain,
            'peak_e': local_e[peak_idx],
            'peak_c': local_counts[peak_idx],
        })

    # Count detected lines per chain
    chain_counts = Counter(p['chain'] for p in detected)

    # Second pass: filter by concordance threshold
    results = []
    for p in detected:
        if p['chain'] in single_line_chains:
            results.append(p)  # exempt — no chain context
        elif chain_counts[p['chain']] >= min_concordant:
            results.append(p)

    return results, chain_counts


def _compute_sideband_baseline(energies, counts, lo_kev, hi_kev,  # pylint: disable=too-many-locals
                               sideband_width):
    """Compute linear baseline from sidebands around the peak region.

    Fits a straight line through the mean counts in left and right
    sidebands flanking the peak window.

    Args:
        energies (np.ndarray): Calibrated energy array (keV).
        counts (np.ndarray): Count array, same length as *energies*.
        lo_kev (float): Lower bound of the peak region in keV.
        hi_kev (float): Upper bound of the peak region in keV.
        sideband_width (float): Width of each sideband in keV.

    Returns:
        tuple[float, float, np.ndarray] or None: ``(slope, intercept,
        peak_mask)`` where *peak_mask* is a boolean array selecting
        channels inside the peak region, or ``None`` if any sideband or
        the peak region contains no channels.
    """
    c0_side = lo_kev - sideband_width
    c1_side = lo_kev
    c2_side = hi_kev
    c3_side = hi_kev + sideband_width

    left_band = (energies >= c0_side) & (energies < c1_side)
    right_band = (energies > c2_side) & (energies <= c3_side)
    peak_mask = (energies >= lo_kev) & (energies <= hi_kev)

    if not (np.any(left_band) and np.any(right_band) and np.any(peak_mask)):
        return None

    left_e = np.mean(energies[left_band])
    left_c = np.mean(counts[left_band])
    right_e = np.mean(energies[right_band])
    right_c = np.mean(counts[right_band])

    slope = (right_c - left_c) / (right_e - left_e)
    intercept = left_c - slope * left_e

    return slope, intercept, peak_mask


def xrf_baseline_analysis(energies, counts, lo_kev=62,  # pylint: disable=too-many-locals
                          hi_kev=94, sideband_width=12):
    """Perform linear baseline subtraction for an XRF peak region.

    Delegates sideband fitting to ``_compute_sideband_baseline``, then
    computes net excess counts and statistical significance.

    Args:
        energies (np.ndarray): Calibrated energy array (keV).
        counts (np.ndarray): Count array, same length as *energies*.
        lo_kev (float): Lower bound of the XRF region in keV.
        hi_kev (float): Upper bound of the XRF region in keV.
        sideband_width (float): Width of each sideband in keV.

    Returns:
        dict or None: Analysis results with keys ``'peak_e'``,
        ``'peak_c'``, ``'baseline'``, ``'excess'``, ``'net'``,
        ``'total'``, ``'sigma'``, ``'slope'``, ``'intercept'``,
        ``'lo'``, ``'hi'``; or ``None`` when the sideband fit fails.
    """
    result = _compute_sideband_baseline(
        energies, counts, lo_kev, hi_kev, sideband_width
    )
    if result is None:
        return None

    slope, intercept, peak_mask = result
    peak_e = energies[peak_mask]
    peak_c = counts[peak_mask]
    baseline = slope * peak_e + intercept
    excess = peak_c - baseline

    net = np.sum(excess)
    total = np.sum(peak_c)
    sigma = net / np.sqrt(total) if total > 0 else 0

    return {
        'peak_e': peak_e,
        'peak_c': peak_c,
        'baseline': baseline,
        'excess': excess,
        'net': net,
        'total': total,
        'sigma': sigma,
        'slope': slope,
        'intercept': intercept,
        'lo': lo_kev,
        'hi': hi_kev,
    }


def apply_dark_style(ax):
    """Apply dark GitHub-style theme to a matplotlib axes.

    Args:
        ax (matplotlib.axes.Axes): The axes to style.
    """
    ax.set_facecolor('#0d1117')
    ax.tick_params(colors='#c9d1d9')
    ax.xaxis.label.set_color('#c9d1d9')
    ax.yaxis.label.set_color('#c9d1d9')
    ax.title.set_color('#e6edf3')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    ax.grid(True, alpha=0.15, color='#30363d')


def auto_annotate(ax, peaks, xmax, log_scale=True):
    """Automatically place annotations for detected peaks.

    Skips peaks beyond *xmax* and avoids overlapping labels by
    enforcing a minimum 30 keV spacing between annotations.

    Args:
        ax (matplotlib.axes.Axes): The axes to annotate.
        peaks (list[dict]): Detected peaks from ``find_peaks_near``.
        xmax (float): Upper energy limit of the plot in keV.
        log_scale (bool): When ``True``, offsets annotation text
            multiplicatively (suitable for log axes); otherwise uses
            a linear offset.
    """
    annotated = []
    for p in peaks:
        if p['energy'] > xmax:
            continue
        # Avoid crowding
        if any(abs(p['energy'] - a) < 30 for a in annotated):
            continue
        color = CHAIN_COLORS.get(p['chain'], '#ff7b72')
        ey = p['peak_c']
        ty = ey * 4 if log_scale else ey * 1.3
        tx = p['energy'] + 20
        if tx > xmax * 0.85:
            tx = p['energy'] - 80
        ax.annotate(
            f"{p['label']}\n{p['energy']:.0f} keV",
            xy=(p['energy'], ey),
            xytext=(tx, ty),
            color=color, fontsize=7.5,
            arrowprops={'arrowstyle': '->', 'color': color, 'lw': 0.8},
            ha='left', va='bottom',
            bbox={'boxstyle': 'round,pad=0.2', 'facecolor': '#161b22',
                  'edgecolor': color, 'alpha': 0.85}
        )
        annotated.append(p['energy'])


def _plot_xrf_detail(ax, energies, xrf, xrf_lo, xrf_hi):
    """Plot the XRF detail panel (bottom axes).

    Draws the measured spectrum, linear continuum baseline, shaded
    excess region, and Pb K-alpha/K-beta marker lines.

    Args:
        ax (matplotlib.axes.Axes): The axes for the detail panel.
        energies (np.ndarray): Calibrated energy array (keV).
        xrf (dict): XRF analysis results from
            ``xrf_baseline_analysis``.  Must also contain a
            ``'counts_detail'`` key with the full count array.
        xrf_lo (float): Lower bound of the XRF region in keV.
        xrf_hi (float): Upper bound of the XRF region in keV.
    """
    apply_dark_style(ax)

    # Show wider window around the XRF region
    pad = 20
    detail_mask = (energies >= xrf_lo - pad) & (energies <= xrf_hi + pad)
    ax.plot(energies[detail_mask], xrf['counts_detail'][detail_mask],
            color='#58a6ff', linewidth=1.2, label='Measured')

    # Extend baseline line across full detail window
    e_ext = energies[detail_mask]
    bl_ext = xrf['slope'] * e_ext + xrf['intercept']
    ax.plot(e_ext, bl_ext, color='#ff7b72', linewidth=1.2,
            linestyle='--', label='Continuum baseline')

    ax.fill_between(
        xrf['peak_e'], xrf['baseline'], xrf['peak_c'],
        where=(xrf['peak_c'] >= xrf['baseline']),
        alpha=0.35, color='#ffa657',
        label=f"XRF excess: {xrf['net']:.0f} cts "
              f"({xrf['net']/xrf['total']*100:.0f}%)"
    )

    for line_energy, label in [(PB_K_ALPHA, f'K-\u03b1\n{PB_K_ALPHA} keV'),
                               (PB_K_BETA,  f'K-\u03b2\n{PB_K_BETA} keV')]:
        ax.axvline(line_energy, color='#3fb950', linestyle=':',
                   linewidth=1.2, alpha=0.8)
        ax.text(line_energy, 0.02, label, color='#3fb950',
                fontsize=8, ha='center', va='bottom',
                transform=ax.get_xaxis_transform())

    ax.set_xlabel('Energy (keV)', fontsize=12)
    ax.set_ylabel('Counts (linear)', fontsize=12)
    ax.set_title(
        f'Pb K-\u03b1/\u03b2 Region Detail ({xrf_lo}\u2013{xrf_hi} keV)  |  '
        f"Net XRF excess: {xrf['net']:.0f} counts  "
        f"({xrf['sigma']:.1f}\u03c3 significance)",
        fontsize=12
    )
    ax.set_xlim(xrf_lo - pad, xrf_hi + pad)
    ax.set_ylim(bottom=0)
    ax.legend(facecolor='#161b22', edgecolor='#30363d',
              labelcolor='#c9d1d9', fontsize=9)


def _print_summary(data, counts, mtime, xrf,  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
                   xrf_lo, xrf_hi, peaks, chain_counts):
    """Print spectrum analysis summary to stdout.

    Outputs source info, live time, total counts, mean CPS, optional
    XRF statistics, and a concordance-verified list of detected lines
    grouped by decay chain.

    Args:
        data (dict): Parsed spectrum data from ``parse_xml``.
        counts (np.ndarray): Per-channel count array.
        mtime (int): Measurement time in seconds.
        xrf (dict or None): XRF analysis results, or ``None`` if XRF
            analysis was skipped.
        xrf_lo (float): Lower bound of the XRF region in keV.
        xrf_hi (float): Upper bound of the XRF region in keV.
        peaks (list[dict]): Concordance-filtered peaks from
            ``find_peaks_near``.
        chain_counts (Counter): Per-chain raw detection counts.
    """
    print("\n=== Summary ===")
    print(f"Source:      {data['name']}")
    print(f"Live time:   {mtime} s ({mtime/60:.1f} min)")
    print(f"Total cts:   {np.sum(counts):,}")
    print(f"Mean CPS:    {data['cps']:.1f}")
    if xrf:
        print(f"\nPb K region ({xrf_lo}\u2013{xrf_hi} keV):")
        print(f"  Total counts:  {xrf['total']:,}")
        print(f"  Baseline:      {np.sum(xrf['baseline']):.0f}")
        print(f"  Net excess:    {xrf['net']:.0f}")
        print(f"  Significance:  {xrf['sigma']:.1f}\u03c3")
    print("\nDetected lines (concordance-verified):")

    # Group by chain, preserving energy order within each chain
    grouped = defaultdict(list)
    chain_order = []
    for p in sorted(peaks, key=lambda x: x['energy']):
        if p['chain'] not in chain_order:
            chain_order.append(p['chain'])
        grouped[p['chain']].append(p)

    for chain in chain_order:
        label = CHAIN_LABELS.get(chain, chain)
        n = chain_counts[chain]
        note = f'  [{n} lines detected]' if chain != 'other' else ''
        print(f"\n  {label}{note}")
        for p in grouped[chain]:
            print(f"    {p['energy']:7.1f} keV  {p['label']:12s}"
                  f"  peak={p['peak_c']} cts")


def plot_spectrum(data, output_path, xmax=600,  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
                  xrf_lo=62, xrf_hi=94, do_xrf=True):
    """Generate and save the spectrum plot with optional XRF detail panel.

    Creates a dark-themed figure with a log-scale full spectrum (top)
    and, when XRF analysis is enabled, a linear-scale Pb K-region
    detail panel (bottom).  The plot is saved as a PNG.

    Args:
        data (dict): Parsed spectrum data from ``parse_xml``.
        output_path (str or Path): Destination path for the PNG file.
        xmax (float): Upper energy limit for the full spectrum panel
            in keV.
        xrf_lo (float): Lower bound of the XRF region in keV.
        xrf_hi (float): Upper bound of the XRF region in keV.
        do_xrf (bool): When ``True``, perform XRF baseline analysis
            and include the detail panel.
    """
    energies = data['energies']
    counts = data['counts']
    mtime = data['mtime']

    # Detect peaks (requires concordant multi-line evidence per chain)
    peaks, chain_counts = find_peaks_near(energies, counts, KNOWN_LINES)

    # XRF analysis
    xrf = None
    if do_xrf:
        xrf = xrf_baseline_analysis(energies, counts, xrf_lo, xrf_hi)

    # Layout: 2 rows if XRF, else 1 row
    if do_xrf and xrf is not None:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(14, 5))
        ax2 = None

    fig.patch.set_facecolor('#0d1117')

    # ── Top panel: full spectrum ──────────────────────────────────────────────
    apply_dark_style(ax1)
    mask = (energies >= 0) & (energies <= xmax)
    ax1.semilogy(energies[mask], np.maximum(counts[mask], 0.5),
                 color='#58a6ff', linewidth=0.9, alpha=0.9)
    ax1.set_xlabel('Energy (keV)', fontsize=12)
    ax1.set_ylabel('Counts (log scale)', fontsize=12)
    ax1.set_title(
        f'{data["name"]}  [{data["serial"]}]\n'
        f'{mtime/60:.1f} min  |  {data["cps"]:.1f} CPS mean',
        fontsize=12
    )
    ax1.set_xlim(0, xmax)
    ax1.set_ylim(0.5, None)

    if do_xrf and xrf is not None:
        ax1.axvspan(xrf_lo, xrf_hi, alpha=0.1, color='#ffa657',
                    label=f'Pb K region ({xrf_lo}\u2013{xrf_hi} keV)')

    auto_annotate(ax1, peaks, xmax, log_scale=True)

    # Pb K marker lines on main plot
    if do_xrf:
        ax1.axvline(PB_K_ALPHA, color='#3fb950', linestyle=':',
                    linewidth=0.8, alpha=0.5)
        ax1.axvline(PB_K_BETA, color='#3fb950', linestyle=':',
                    linewidth=0.8, alpha=0.5)

    ax1.legend(facecolor='#161b22', edgecolor='#30363d',
               labelcolor='#c9d1d9', fontsize=9)

    # ── Bottom panel: XRF detail ──────────────────────────────────────────────
    if ax2 is not None and xrf is not None:
        xrf['counts_detail'] = counts
        _plot_xrf_detail(ax2, energies, xrf, xrf_lo, xrf_hi)

    plt.tight_layout(pad=1.5)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"Saved: {output_path}")

    _print_summary(data, counts, mtime, xrf, xrf_lo, xrf_hi,
                   peaks, chain_counts)


def main():
    """Parse CLI arguments and run the spectrum plotter.

    Reads the XML path and plotting options from ``sys.argv``, then
    delegates to ``parse_xml`` and ``plot_spectrum``.
    """
    parser = argparse.ArgumentParser(
        description='Plot a Radiacode XML gamma spectrum.'
    )
    parser.add_argument('xml', help='Path to Radiacode XML spectrum file')
    parser.add_argument('--output', '-o', default=None,
                        help='Output PNG path (default: <xml_name>.png)')
    parser.add_argument('--xmax', type=float, default=600,
                        help='Maximum energy to plot in keV (default: 600)')
    parser.add_argument('--xrf-lo', type=float, default=62,
                        help='Lower bound of XRF region in keV (default: 62)')
    parser.add_argument('--xrf-hi', type=float, default=94,
                        help='Upper bound of XRF region in keV (default: 94)')
    parser.add_argument('--no-xrf', action='store_true',
                        help='Skip XRF baseline analysis and detail panel')
    args = parser.parse_args()

    xml_path = Path(args.xml)
    if not xml_path.exists():
        print(f"Error: file not found: {xml_path}")
        return

    output = args.output or xml_path.with_suffix('.png')

    data = parse_xml(xml_path)
    plot_spectrum(
        data,
        output_path=output,
        xmax=args.xmax,
        xrf_lo=args.xrf_lo,
        xrf_hi=args.xrf_hi,
        do_xrf=not args.no_xrf,
    )


if __name__ == '__main__':
    main()
