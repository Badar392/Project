# Sugar Mill Agricultural Plot Mapper — V2 (free CPU deployment)

## Files
- `app.py`: Streamlit interface, satellite map, drawing workflow, saved audits, tables and exports.
- `core.py`: imagery download, multi-cue image segmentation, contour geometry, topology checks, area calculations and SQLite storage.
- `requirements.txt`: pinned Python dependencies.

## V2 changes
1. Keeps more imagery detail (working side up to 2400 px, subject to memory).
2. Uses more SLIC superpixels and lower compactness to reduce merging of adjacent fields with similar crop colour.
3. Adds a multi-cue boundary candidate map using LSD/Hough, Canny edges and Lab colour gradients, with morphological gap bridging.
4. Replaces forced rectangle/convex-hull fitting with contour-preserving polygon approximation. Concave and irregular field outlines are retained.
5. Applies a raster topology pass: candidate plots are processed by priority and later candidates have already-occupied pixels removed. Any material overlap repair is explicitly flagged for review and confidence is capped.
6. Fixes the previous debug output's references to undefined variables.
7. Uses per-task HTTP sessions for safer concurrent tile downloads.
8. Preserves the existing Streamlit workflow, SQLite audits, IDs, map and GeoJSON/CSV exports.

## Important limitations
- This is still a CPU-only classical computer-vision detector, not a trained field-boundary neural network. Free Streamlit hosting cannot guarantee perfect plot delineation.
- The overlap pass prevents overlapping output masks, but it cannot know the true shared boundary. Repaired plots are marked `topology_review=true` and must be checked.
- A visible satellite image may not show a legal khasra boundary, particularly where adjoining plots have identical crops/soil or where the *bana* is narrower than the image resolution.
- The confidence value is a heuristic image-evidence score, not cadastral confidence or probability of ownership.
- Missed-area overlays are unverified review hints, not automatically confirmed plots.

## Local installation (Windows 10/11)
Use 64-bit Python 3.11. In Command Prompt, from this folder:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If `py -3.11` is not recognized, install Python 3.11 from python.org and enable the Python launcher.

## Free Streamlit Community Cloud deployment
1. Replace the three project files in your GitHub repository with these versions.
2. Commit and push.
3. In Streamlit Community Cloud, deploy/reboot using `app.py` as the main file.
4. Select Python 3.11 in advanced settings if available.
5. Check app logs if dependency installation fails.

Streamlit Community Cloud storage is ephemeral. Download GeoJSON/CSV after each audit; SQLite data may be lost after restarts or redeployments.

## Recommended validation before operational use
Build a manually reviewed set of 30–50 polygons from several villages and seasons, including green crop, bare/ploughed, harvested, wet, shadowed and similar-colour adjoining fields. Measure plot precision/recall, boundary IoU, area error, missed plots, false splits, false merges and overlap repairs. Keep a held-out test set that is not used for threshold tuning.

## Data and attribution
Satellite imagery is fetched from Esri World Imagery. Respect Esri's service terms and attribution. Place search/reverse geocoding uses OpenStreetMap Nominatim; use it responsibly and avoid high-volume requests.
