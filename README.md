# Sugar Mill Agricultural Plot Mapper — updated CPU/free version

## What changed
- Preserves the existing Streamlit map, place search, draw-polygon workflow, detection, IDs, SQLite audits, CSV and GeoJSON exports.
- Retains the CPU-only segmentation architecture to remain compatible with free Streamlit hosting.
- Keeps more source-image detail during processing (2400 px maximum working side).
- Makes edge/ridge detection more sensitive to shorter boundary structures.
- Relaxes geometric rejection so narrower and less-rectangular plots are less likely to be discarded.
- Uses safer per-task HTTP sessions for concurrent satellite tile downloads.
- Fixes the debug dictionary's references to variables that were not defined in its scope.
- Adds explicit warnings that image-derived boundaries are estimates, not cadastral/khasra truth.

## Important accuracy limitation
This free build does **not** include Delineate Anything v2 / PyTorch weights. Its model dependencies and inference footprint cannot be promised to work reliably within Streamlit Community Cloud's constrained free resources. This is an improved multi-cue classical computer-vision baseline, not a trained field-boundary model. It cannot guarantee every plot or detect boundaries invisible in imagery.

## Local setup (Windows)
1. Install 64-bit Python 3.11.
2. Extract this folder and open Command Prompt in it.
3. Run:

   ```bat
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Streamlit Community Cloud
1. Push `app.py`, `core.py`, and `requirements.txt` to GitHub.
2. Create/redeploy the app with `app.py` as entrypoint.
3. Select Python 3.11 in Advanced settings.
4. Inspect app logs if dependency installation or startup fails.

## Accuracy validation
Build a reference set of at least 30–50 audit polygons in different villages and seasons. Manually digitize true visible boundaries; include green, harvested, bare, wet, shadowed and mixed-crop fields. Measure precision, recall, boundary IoU, split/merge errors and area error. Tune on a training subset and report results on held-out polygons.

Do not use model confidence as a legal/ownership confidence score. Confirm legal plot identity with land records or field verification.

## Data persistence
SQLite is stored under `data/audits.db`. Streamlit Community Cloud local storage is ephemeral; download GeoJSON/CSV after each audit or move the database to persistent storage when available.

## Attribution
Satellite tiles are fetched from Esri World Imagery; follow Esri's applicable attribution and usage terms. Place search/reverse geocoding uses OpenStreetMap Nominatim; keep usage light and follow its usage policy.
