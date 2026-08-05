# Raman Trace Plotter

Small command-line tool for Raman along-tube trace scans.

Input folder should contain:

```text
trace_folder/
  parameters.json
  spectra/
    step_000000/
      rbm_spectrum.csv
      dg_spectrum.csv
    step_000001/
      rbm_spectrum.csv
      dg_spectrum.csv
```

The script reads `parameters.json` and uses the saved RBM, D, and G band settings as defaults.

## Basic Use

```bash
python raman_trace_plotter.py /path/to/trace_folder
```

By default, output goes to:

```text
/path/to/trace_folder/analysis_plots/
```

Output subfolders:

```text
RBM/          RBM peak, FWHM, intensity map
DG_ratio/     I_D/I_G, D center, D/G intensity map
fit_checks/   requested raw spectra + Lorentzian fits
data_tables/  fit results, summary, cosmic-ray log
```

## Example: R7 Ar Before Cutting

```bash
python raman_trace_plotter.py \
  /Users/ianwang/Downloads/260804_R7_x1698_trace_scan_Ar_532nm_1mW_before_cutting \
  --out /Users/ianwang/Downloads/R7_Ar_trace_plots \
  --label "R7 Ar before cutting"
```

## Override RBM Fit Window

The default RBM window comes from `parameters.json`.
For a tube with RBM near 192 cm^-1:

```bash
python raman_trace_plotter.py /path/to/trace_folder \
  --rbm-center 192 \
  --rbm-fit-range 177 207
```

## Random Fit Checks

Randomly inspect 12 RBM fits:

```bash
python raman_trace_plotter.py /path/to/trace_folder \
  --check-band RBM \
  --random-checks 12
```

Randomly inspect 4 RBM fits from each selected axis range:

```bash
python raman_trace_plotter.py /path/to/trace_folder \
  --check-band RBM \
  --check-ranges 0:25 95:120 250:300 \
  --random-checks 4
```

Inspect specific tube-axis positions:

```bash
python raman_trace_plotter.py /path/to/trace_folder \
  --check-band RBM \
  --check-axes 19 58 164 200
```

Inspect top FWHM RBM points:

```bash
python raman_trace_plotter.py /path/to/trace_folder \
  --check-band RBM \
  --top-fwhm 12
```

## D/G Fit Checks

```bash
python raman_trace_plotter.py /path/to/trace_folder \
  --check-band DG \
  --check-ranges 0:100 200:300 \
  --random-checks 4
```

If the D band is near the noise floor, the per-point `I_D/I_G` plot can look scattered.
Use the fit check figure and `data_tables/fit_results.csv` to judge whether D is actually resolved.

## Common D Band Override

For tubes where D is expected near 1327 cm^-1:

```bash
python raman_trace_plotter.py /path/to/trace_folder \
  --d-center 1327 \
  --d-fit-range 1300 1360 \
  --d-keep-range 1323 1332
```
