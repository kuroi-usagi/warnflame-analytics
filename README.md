# WarnFlame Analytics

**Data-driven risk weights for [WarnFlame](https://github.com/kuroi-usagi/warnflame).** WarnFlame scores wildfire risk from drone and satellite imagery using hand-set weights (fuel 35%, slope 30%, aspect 15%, elevation 10%, infrastructure 10%). This repo replaces those guesses with weights learned from 25 years of real California wildfires.

It builds a feature matrix from historical CAL FIRE fire perimeters joined with weather, terrain, roads and vegetation data, trains a Random Forest with **spatial cross-validation**, and exports normalised `risk_weights.json` that WarnFlame can load directly.

**Tech:** Python · scikit-learn · SHAP · GeoPandas · rasterio · xarray · DuckDB · pytest

## Pipeline

```
CAL FIRE perimeters (2000–2024) ──► download + validate   8,371 fires → 3,722 after quality checks
                │
                ├──► weather     gridMET: temperature, precipitation, wind, ERC, burning index (7/14/30-day windows)
                ├──► terrain     USGS 3DEP: elevation, slope, aspect
                ├──► roads       US Census TIGER: distance to nearest primary/secondary road
                └──► vegetation  Sentinel-2 (Planetary Computer): NDVI / NDMI summer composites
                                     │
                                     ▼
                         feature matrix + pseudo-absences
                                     │
                                     ▼
            Random Forest · spatial GroupKFold (K-means regions) · temporal holdout
                                     │
                                     ▼
              SHAP explanations ──► models/risk_weights.json ──► WarnFlame
```

Every stage is a standalone module in `src/` and caches its output, so the pipeline can resume after an interruption.

## Why spatial cross-validation

Wildfires cluster in space: neighbouring fires share terrain and weather. A random train/test split puts near-identical fires on both sides and inflates accuracy. WarnFlame Analytics groups fires into geographic regions (K-means on location) and holds out whole regions in each fold with `GroupKFold`, plus a temporal holdout on the most recent years, so scores reflect performance in places and years the model hasn't seen.

## Current results

<img src="reports/figures/risk_weights.png" alt="Learned risk weights exported to WarnFlame: elevation 40%, distance to roads 39%, fire weather 15%, aspect 4%, slope 2%, vegetation 0%" width="80%">

The latest exported weights (`models/risk_weights.json`) rank **elevation (40%)** and **distance to roads (39%)** highest, followed by **fire weather / ERC (15%)**, aspect (4%) and slope (2%). WarnFlame's original hand-set weights put fuel first (35%) and slope second (30%).

**Limitations:**
- This run used *synthetic* negatives (median-imputed pseudo-absences), which makes fire vs. non-fire too easy to separate. The near-perfect spatial-CV ROC-AUC it produces ([chart](reports/figures/spatial_cv_scores.png)) is a smoke test of the pipeline, not a real performance estimate. Sampling real pseudo-absence locations is the next step.
- Vegetation received ~0 weight, most likely because the Sentinel-2 composites had not been downloaded for this run, so vegetation features fell back to constant defaults.

## Quick start

```bash
git clone https://github.com/kuroi-usagi/warnflame-analytics.git
cd warnflame-analytics
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt                     # Sentinel-2 extras: requirements-sentinel2.txt
export PYTHONPATH="${PWD}:${PYTHONPATH}"
cp .env.example .env
```

Run the full pipeline:

```bash
./scripts/run_full_pipeline.sh
```

Or re-use cached features and only retrain:

```bash
SKIP_DOWNLOAD=1 SKIP_WEATHER=1 SKIP_TERRAIN=1 SKIP_VEGETATION=1 \
BUILD_SKIP_PSEUDO=1 TRAIN_SYNTHETIC=1 ./scripts/run_full_pipeline.sh
```

## Tests

61 unit tests cover every pipeline stage, with HTTP and raster I/O mocked:

```bash
pytest
```

## Repository layout

```
config/    Pipeline and logging configuration (YAML)
src/
  data/           Downloaders (CAL FIRE, TIGER roads, Sentinel-2) and validation
  features/       Weather, terrain, spatial, vegetation features and the feature matrix
  models/         Spatial CV, Random Forest training, weight export
  visualization/  Performance and SHAP plots
models/    Exported risk_weights.json (trained models are not committed)
reports/   Figures
docs/      Architecture spec, data sources, WarnFlame integration, development log
tests/     Unit tests
```

More detail: [architecture spec](docs/ARCHITECTURE_SPEC.md) · [data sources](docs/DATA_SOURCES.md) · [integrating with WarnFlame](docs/INTEGRATION.md) · [development log](docs/DEVELOPMENT_LOG.md)

## License

MIT
