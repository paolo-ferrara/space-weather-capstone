# Data

## Source
NASA/GSFC OMNI2 hourly dataset — https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/
Field definitions (data dictionary): `omni2_FORMAT.txt` (from `omni2.text`).

## What is included here
- `omni2_2003_sample.dat` — one sample year (~2.9 MB), sufficient to run the notebook.
- `omni2_FORMAT.txt` — official 55-field format / data dictionary.

## Download the full study dataset (1996–2025)
The full set is ~90 MB (30 yearly files) and is not stored in the repository. Download it with:

```bash
python ../src/fetch_omni2.py            # -> ./omni2_raw/omni2_1996.dat ... omni2_2025.dat
```

License: NASA public-domain / open (SPDF). No registration or API key required.
