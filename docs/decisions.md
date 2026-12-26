# Project decisions

## Step 1 · 2026-12-26

- Work in Codex on Windows with the user's approval to create and push to the public repository. Use GitHub's no-reply address for commits. Keep the original PDF local. PLAN.md transcribes the plan, with tables and the diagram reconstructed in Markdown and the checklist in progress.md.
- Use project-local Pixi 0.87.0 from the verified Windows release archive. The system had no Pixi on PATH. The same lockfile supports Linux and Windows CI. No GPU libraries are needed for the data phase. The detected RTX 5060 is a candidate for later training, subject to memory checks.
- Use a nine-point synthetic LAS 1.2 LAZ for offline checks. Its EPSG:2180 is a test value, not evidence for the real survey CRS. GUGiK is the planned source of the survey data.
- The first equality test failed because PDAL reads legacy class 12 as classification 0 with Overlap set to 1. Laspy preserves class 12. Check both fields and account for both representations in cleaning, counting each dropped point once.
- Use a relative src path for tasks launched from the project root. On Windows the initial activation variable left the dollar-prefixed project root literal, so the package import failed. A regression test verifies the imported path.
- Follow the explicit five-class mapping in step 5, including water. The short overview omitted water. Keep later modules unimplemented until their steps are reached.
