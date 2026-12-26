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
