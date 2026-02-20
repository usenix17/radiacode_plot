# radiacode_plot.py

A command-line tool for visualizing and analyzing gamma spectra exported from the [Radiacode](https://radiacode.com/) family of scintillation detectors. Produces publication-quality plots and a terminal summary including Pb K X-ray fluorescence (XRF) analysis and concordance-verified nuclide identification.

---

## Features

- **Full spectrum plot** on a log scale with automatic peak annotation
- **Pb K-α/β XRF analysis** — linear baseline subtraction with net excess counts and statistical significance
- **Concordance-verified nuclide ID** — a decay chain is only reported if ≥2 of its lines are detected, reducing false positives from energy coincidences
- **Chain color-coding** — Ra-226 (red), Th-232 (orange), other (purple)
- **Terminal summary** — live time, CPS, XRF significance, and detected lines grouped by chain
- **Dark theme** output suitable for presentations and sharing

---

## Requirements

```bash
pip install numpy matplotlib
```

Python 3.8+ required. No other dependencies.

---

## Usage

```bash
# Basic — plots 0-600 keV, saves as <filename>.png
python3 radiacode_plot.py spectrum.xml

# Extend energy range to see high-energy Bi-214 lines
python3 radiacode_plot.py spectrum.xml --xmax 1900

# Custom output filename
python3 radiacode_plot.py spectrum.xml --output my_plot.png

# Adjust the XRF region bounds (default 62-94 keV for Pb K)
python3 radiacode_plot.py spectrum.xml --xrf-lo 55 --xrf-hi 100

# Skip XRF analysis entirely (e.g. for sources with no lead)
python3 radiacode_plot.py spectrum.xml --no-xrf
```

---

## Output

### Plot
Two-panel PNG:
- **Top**: full spectrum (log scale) with annotated gamma lines
- **Bottom**: Pb K-α/β region detail showing measured spectrum, linear continuum baseline, and shaded XRF excess

#### Wall scan (~3 hr, natural radioactivity + Pb XRF from lead paint)
![Wall spectrum](wall.png)

#### Radium-226 sealed vial (~10 min, high activity)
![Radium spectrum](radium.png)

#### Pocket carry (~5.5 hr, background + environmental Pb)
![Pocket spectrum](pocket.png)

### Terminal
```
=== Summary ===
Source:      Spectrum 18-02-2026
Live time:   10551 s (175.8 min)
Total cts:   145,260
Mean CPS:    13.8

Pb K region (62–94 keV):
  Total counts:  32,601
  Baseline:      26506
  Net excess:    6095
  Significance:  33.8σ

Detected lines (concordance-verified):

  Ra-226 chain  [8 lines detected]
      186.2 keV  Ra-226        peak=841 cts
      351.9 keV  Bi-214        peak=160 cts
      ...

  Th-232 chain  [7 lines detected]
      338.3 keV  Ac-228        peak=169 cts
      ...
```

---

## XRF Analysis Method

The Pb K-α (75.0 keV) and K-β (85.0 keV) lines are unresolved on CsI(Tl) detectors and appear as a broad hump sitting on top of the Compton continuum. A linear baseline is fitted using sidebands on either side of the 62–94 keV region, and the net counts above that baseline are integrated.

Statistical significance is calculated as:

```
σ = net_excess / √total_counts_in_region
```

This assumes Poisson counting statistics and a correct baseline model. The significance should be interpreted as a lower bound — systematic uncertainty in the baseline shape is not accounted for. A result above ~5σ is a strong indicator of a real XRF feature.

---

## Nuclide Concordance

Peak detection uses a ±8 keV window around known gamma line energies. Because many lines from the Ra-226 and Th-232 chains overlap in energy (e.g. Pb-214 at 241.9 keV vs Pb-212 at 238.6 keV), a chain is only reported if **at least 2 of its lines** are independently detected. Single-line nuclides (Am-241, K-40, 511 keV annihilation) are exempt from this requirement.

---

## Input Format

Radiacode XML spectrum files as exported by the Radiacode app. The script reads:
- Quadratic energy calibration coefficients (`c0 + c1·ch + c2·ch²`)
- Measurement live time
- Per-channel count data
- Device serial number and spectrum name

Energy calibration is read directly from the file, so spectra from any Radiacode device with any calibration will work without modification.

---

## Known Gamma Lines

| Energy (keV) | Nuclide | Chain |
|---|---|---|
| 59.5 | Am-241 | — |
| 186.2 | Ra-226 | Ra-226 |
| 241.9 | Pb-214 | Ra-226 |
| 295.2 | Pb-214 | Ra-226 |
| 351.9 | Bi-214 | Ra-226 |
| 609.3 | Bi-214 | Ra-226 |
| 768.4 | Bi-214 | Ra-226 |
| 1120.3 | Bi-214 | Ra-226 |
| 1764.5 | Bi-214 | Ra-226 |
| 238.6 | Pb-212 | Th-232 |
| 277.4 | Tl-208 | Th-232 |
| 300.1 | Pb-212 | Th-232 |
| 338.3 | Ac-228 | Th-232 |
| 583.2 | Tl-208 | Th-232 |
| 911.2 | Ac-228 | Th-232 |
| 968.9 | Ac-228 | Th-232 |
| 2614.5 | Tl-208 | Th-232 |
| 511.0 | Annihilation | — |
| 1460.8 | K-40 | — |

---

## Extending to Other Detectors

The only device-specific code is in `parse_xml()`. To support a different detector format, replace that function with one that returns the same dictionary structure:

```python
{
    'counts':   np.array,   # counts per channel
    'energies': np.array,   # energy (keV) per channel
    'mtime':    int,        # live time in seconds
    'name':     str,        # spectrum name
    'serial':   str,        # device serial number
    'cps':      float,      # mean count rate
}
```

The peak detection window (`window_keV=8`) is tuned for CsI(Tl) resolution (~7-8% FWHM at 662 keV). For higher-resolution detectors such as NaI(Tl) or HPGe, tighten this value accordingly.

---

## Background

This script was developed to investigate a prominent ~81 keV feature observed in long scans of an old house wall using a Radiacode-110. The feature was hypothesized to be Pb K X-ray fluorescence from lead-based paint being excited by natural radioactivity (U, Th, Ra) in the brick — essentially the wall acting as a distributed X-ray tube. The XRF analysis tools in this script were built to quantify that signal and distinguish it from the Compton continuum background.
