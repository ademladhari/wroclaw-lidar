# Project decisions

## Step 1 · 2026-12-26

- Work in Codex on Windows with the user's approval to create and push to the public repository. Use GitHub's no-reply address for commits. Keep the original PDF local. PLAN.md transcribes the plan, with tables and the diagram reconstructed in Markdown and the checklist in progress.md.
- Use project-local Pixi 0.87.0 from the verified Windows release archive. The system had no Pixi on PATH. The same lockfile supports Linux and Windows CI. No GPU libraries are needed for the data phase. The detected RTX 5060 is a candidate for later training, subject to memory checks.
- Use a nine-point synthetic LAS 1.2 LAZ for offline checks. Its EPSG:2180 is a test value, not evidence for the real survey CRS. GUGiK is the planned source of the survey data.
- The first equality test failed because PDAL reads legacy class 12 as classification 0 with Overlap set to 1. Laspy preserves class 12. Check both fields and account for both representations in cleaning, counting each dropped point once.
- Use a relative src path for tasks launched from the project root. On Windows the initial activation variable left the dollar-prefixed project root literal, so the package import failed. A regression test verifies the imported path.
- Follow the explicit five-class mapping in step 5, including water. The short overview omitted water. Keep later modules unimplemented until their steps are reached.

## Step 2 · 2026-12-26

- Source is [GUGiK airborne LiDAR](https://www.geoportal.gov.pl/en/data/lidar-measurements-lidar/) through the [EVRF2007 WFS index](https://mapy.geoportal.gov.pl/wss/service/PZGIK/DanePomiaroweLidarEVRF2007/WFS/Skorowidze?SERVICE=WFS&REQUEST=GetCapabilities). The 2026 layer returned no records for the Wrocław query. The 2025 layer contained duplicate sheets from March and August. Sort on survey date (`akt_data`) within each year. The catalogue registration date (`dt_pzgik`) would give the wrong survey year.
- Choose four sheets around the historic centre and three around each of seven other locations. Nadodrze represents tenements, Kozanów housing estates, Biskupin tree-covered residential areas, Park Szczytnicki parkland, Fabryczna industry, and the Odra bridges and water. Include Sępolno as a possible independent holdout. These are sample names associated with the nearest sheets, not administrative boundaries. The split remains open until step 4.
- Query bounds use EPSG:4326 in WFS latitude-longitude order. The WFS geometry is indexed in EPSG:2180. The official file metadata lists PL-2000 zone 6. Keep downloaded coordinates unchanged and check file headers in step 3.
- Retrieve one file at a time with a delay. Require 4 GB of remaining disk space as a local safety margin. Download to a partial file, resume with a matching ETag and byte range, verify length, SHA-256 and the final point, then rename. Preserve an existing file on any failed integrity check. Keep the final reference list in `config/sheets.csv` so later runs can verify cached sheets without network access. Use `pixi run download --refresh` for a read-only check of survey dates and sizes.

## Step 3 · 2026-12-26

- All files use LAS 1.2 point format 3. The [ASPRS LAS 1.2 table, p. 8](https://www.asprs.org/a/society/committees/lidar/Downloads/ASPRS_LAS%201_2.pdf#page=8) and the [Odra image](../results/inspection/odra-classes.png) support class 9 as water. It occurs 5,588,009 times. No class 8 points occur. Correct the PDF's mapping for this survey. Keep unclassified 1 in other. The orange bridge in the Odra view illustrates the known class 6 ambiguity.
- The first scan stopped at Kozanów sheet 6.149.12.11.1. Its older WKT did not resolve cleanly with pyproj. Its GeoKeys explicitly carry 2177, consistent with the WKT authority, central meridian 18°, scale 0.999923 and false easting 6,500,000 m. Prefer the LAS 1.2 GeoKeys on all sheets. No reprojection. Headers lack a vertical CRS, so retain PL-EVRF2007-NH from WFS and identify that source. Keep creation dates separate from survey dates.
- Use all returns for density. The index category of 20 points/m² understates measured densities of 53.17–90.20 returns/m². Keep native resolution and use chunked reads for memory. All sheets have RGB. Retain the native channels, treating the 259 all-zero triples as unknown for colour features. No orthophoto needed. There are no explicit overlap markers, which does not establish that flight strips never overlap.
- Disk space changed during transfer. An offline test wrongly inherited the production free-space check. Isolate small HTTP fixtures from the 4 GB reserve and test the guard separately. All real downloads still have a space check.

## Step 4 · 2026-12-26

- Preserve original GUGiK LAZ files without duplicating them into 4,000 overlapping files. The project drive fell to about 2 GB free. Each deterministic NPZ records 160 tile origins and histograms, split IDs, chunk bounds, a packed per-return selection, centimetre terrain grid, coordinate metadata and hashes. The LAZ and index together represent the processed tiles. Moving either alone breaks the view. This costs extra decoding time for a single random read. Bulk readers should stream chunks once per sheet.
- Use 250 m blocks relative to (6436800, 5664000) in EPSG:2177, aligned with the western boundary of Sępolno. Reserve that full eighth area for the unseen test. Group adjacent blocks for the validation and test subsets in each other area, including two distinct river crossings. The remaining blocks train. No random split. Remove a 3 m strip on both sides of any split boundary, including corners across sheets. A 3 m context window can only fetch retained points belonging to the requested split. Count only core points. Do not tune against either test set.
- Terrain is the rounded mean of class 2 elevations in each occupied 1 m cell. Fill empty cells from the nearest occupied cell within the same sheet and split. This simple estimator can be less accurate under wide roofs and along sheet edges. PDAL subtracts the terrain height and removes explicit noise and overlap, then excludes gross vertical outliers below −5 m or above 150 m relative to terrain. The latter bound exceeds the observed vertical extent of these sheets. This conservative filter preserves thin roof details and bridge returns. Check every retained height against reconstruction at source precision. Use integer centimetres and source order for repeatability.
- The standalone PDAL array experiment failed with Z alone. Supply all three coordinates. Keep the terrain lookup, guards and per-tile indexing in NumPy to avoid materializing duplicate point clouds. The independent geometry baseline must estimate its own ground.

## Step 5 · 2026-12-26

- Use contiguous target indices 0 through 4 in model code. Preserve conventional LAS codes 1, 2, 5, 6, 9 in annotation files so the project categories remain distinguishable in CloudCompare. Code 5 combines all vegetation heights. Unrecognised codes map to other after cleaning. Class 6 remains building for training even where bridges are included. Analyse these errors separately.
- Use inverse square root of training frequency with mean weight one to moderate the influence of rare water labels. Validation, test and unseen frequencies are descriptive only.

## Step 6 · 2026-12-26

- Pick one example from every ordinary test area plus an industrial materials yard. Do not use the separately held-out district. Tile 08 shows stacked materials and nearby structures, but the survey does not establish an active construction project. Keep the distinction in the guide.
- Bridges are engineering structures, so the human reference assigns them to other for building footprint evaluation. Retain the source code 6 as building in training and document bridge errors. Repeat the roof and canopy case and the bridge scene to assess consistency.
- The [CloudCompare segmentation tool](https://cloudcompare.org/doc/wiki/index.php?title=Interactive_Segmentation_Tool) supports [assigning a class without removing points](https://www.cloudcompare.org/release/notes/20220330/index.html). Compare the full point records except class bits after normalizing scaled coordinates and matching reordered records. Preserve both annotation passes separately.

## Steps 7 and 8 · independent work pending the annotations

- Generate confusion matrices with the first human pass on rows. Use per-class IoU, agreement and Cohen’s kappa with missing values for undefined results. Disagreement plots preserve the original point alignment even when CloudCompare changes record order. Do not generate any reported statistics from placeholder labels.
- Feed only coordinates and return numbers into SMRF, nearest-ground height and local covariance features. Retain the common cleaned point selection, which earlier used official ground for coarse outlier removal. Validation buffers stop at the edge of a source sheet. Score the core once. The synthetic slope test exposed water false positives, so require a smaller verticality for water. The conservative rule still misses most water.
- The first multi-sheet PDAL process exited after 100 tiles without a Python exception. Isolate each sheet in a subprocess, save the confusion matrices, and check the pipeline fingerprint before reuse. The runtime sums sheet processing including I/O and threshold comparison, excluding process startup. No measured model speed should be inferred from this number.

## Step 9 · 2026-12-26

- Sample 2,048 returns uniformly per 50 m core with seeded priorities, preserving source proportions in expectation. This limits cache size and leaves scope for overlapping, denser samples at inference. A 4 points/m² ablation must thin the raw input before this sampling. Thinning an already sampled block would be misleading.
- Normalize elevation relative to each block's median, XY around the core centre, and intensity per acquisition using every retained training return. Preserve vertical orientation. Scale height with the augmented geometry. Use PyG Data objects and lazy per-worker ZIP readers.
- The existing system PyTorch failed loading caffe2_nvrtc.dll. The original Python installation remains untouched. A separate Pixi CPU model environment ran the loader test. The RTX 5060 is visible to Windows, but the project drive has too little space to add a CUDA stack. Use a private GPU notebook for full runs unless more space is available.

## Steps 10 and 11 · implementation

- The PyG examples use compiled neighbourhood extensions missing from the available environment. Adapt the architectures to fixed-size PyG batches with PyTorch distance operations. Use narrower layers for the planned small GPU. [Training notes](training.md) link the original examples and describe the changes. The model tests cover gradients and isolation across clouds.
- Keep CPU smoke outputs under data/. A one-batch check must never enter the model comparison. Select by validation mean IoU only, log full runs with MLflow in SQLite, and keep the optimizer budget and training archive fixed across the main comparison.
- Local free space recovered. Try a CUDA environment isolated in `.venv` and use batches of 16 for all full runs. Keep Pixi CPU environments unchanged. Save the SHA-256 of the checkpoint only after reload and require a completed run flag before comparison.
- Cap the training pool at four returns per square metre with seeded random priorities and sample 2,048 returns per tile independently afterward. This simulates reduced input density during training. It does not simulate a different sensor, and it keeps the original training intensity statistics and ground grid fixed. Check every validation sample against the original archive. Compare the five primary variants on validation mIoU and exclude the second full RandLA-Net run from selection. Break exact ties in configuration order.

## Independent building and reference work · 2026-12-26

- The isolated GPU install initially overlapped two installers, leaving two MarkupSafe distributions. Reinstalled 3.0.4 inside the local environment and checked dependencies. Use sequential installation in the instructions. MLflow runs use local SQLite.
- For inference, randomize twice over the same-split window with a 3 m halo within each sheet. Include every retained return once per pass in the window, padding only the final batch of points. Average posterior probabilities before selecting the class. Store only core outputs and never count padding or context as additional points in the score. Different passes expose a point to different spatial neighbours. The sheet boundary limits context.

- Reject the official class field as a substitute for model predictions. Use the prescribed 0.5 m grid, a 3 × 3 square for one closing and one opening, four-connected components, a topology-preserving 0.35 m simplification and the 10 m² cutoff. Calculate roof statistics from source points remaining inside retained raster components.
- The dated 183,697,600-byte PBF was read in memory to conserve storage. Reassemble areas with pyosmium, clip exactly to sheets in EPSG:2177, then merge pieces of the same OSM object within each district. The 8,157 records contain 8,103 way fragments and 54 relation fragments. One invalid feature could not be retained during regional processing. The study-area impact is unknown because the feature ID was not recorded. No LiDAR polygons have been substituted for missing OSM geometry.
- Match by descending IoU with deterministic ties and one use per feature. Union adjoining footprints for the second score. Geometry alone cannot establish that a building changed since the flight. Store overlap and candidate causes separately from any future manually verified temporal explanation.
- A second roof could be assigned to an alternative partner while the output still pointed at its largest overlap. Preserve both best_iou and pair_iou, use the actual partner for the matched OSM key, and count district fragments when pooling results. Keep non-matches in the best-overlap histogram.

## Offline preview

- Make a standalone quality-control atlas from the verified survey and OSM data while training is pending. Keep the display in EPSG:2177 with no external basemap requests. It uses the official highest-return image and a hillshade for context. Leave the production MapLibre, PMTiles, Potree and deployment checks open. Avoid giving an agreement score to official labels or colouring OSM with simulated model output.

## Final evaluation protocol · 2026-12-27

- Check the exported annotation hashes before aligning corrected records. Use the first pass for final scoring. The blind repeat is only for measuring consistency. Keep check results separate from the training runs. Freeze the winner before reading a test point.
- Score every retained return on the two held-out splits. Reuse predictions for the eight corrected cores with their edited targets. Use the previously scored corrected geometry baseline, whose context stops at the annotation boundary. Count the official self-comparison only as an alignment check. Compute mean IoU over classes present in either prediction or reference. Rank the selected model's worst 30 cores once each, preferring the human reference when available. A disagreement image is evidence for review and cannot by itself prove a temporal change.
- Run PDAL in separate per-sheet processes and CUDA in the local GPU environment. Cache intermediate tables and images under data/final to resume an interrupted evaluation. Reject changed inputs and prevent a second run after the aggregate is written.
- The first sheet in the manifest had no validation cores, so the first timing attempt stopped. Choose the first sheet with at least three validation cores in manifest order. Warm up each model once and time the same three complete windows. The speed estimate excludes disk operations. The fastest model did not have the highest validation mIoU. Keep the predeclared selection criterion and use PointNet++ for final mapping.

## Web packaging · 2026-12-27

- One upstream test filename exceeded the Windows limit. Build Tippecanoe 2.79.0 from its pinned Git revision inside Docker and mount only data/web for vector conversion with networking disabled. Use the existing GUGiK rasters for background context to avoid requesting third-party tiles. Mask missing sheets by footprint because white rectangular gaps obscured the study boundary.
- Check the real OSM-only archive with a local range server before the model-derived layers exist. Keep that mode explicit. The first browser test waited on body visibility even though its positioned children were already visible. Measure the first idle event using DOM attachment instead. Local smoke measurements must stay separate from a public load test.

## Reproducibility · 2026-12-27

- A fresh checkout under tmp caused duplicate collection during local pytest discovery. Constrain discovery to the project's tests directory. Separate the atlas-only check, which works directly from GitHub, from GPU validation replay, which needs the two local block archives and the saved checkpoints. Verify each confusion matrix to catch failures hidden by an unchanged aggregate score.
