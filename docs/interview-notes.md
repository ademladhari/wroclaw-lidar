# Interview notes · Wrocław LiDAR

Working notes before the human test pass. Use the actual label log when describing
personal annotation work. The currently available model scores measure agreement
with sampled official **validation** labels.

## Two-minute walkthrough

I wanted to know how well an airborne laser survey could recover buildings in
Wrocław. I chose areas with different challenges, including attached tenements,
leafy residential streets and bridges over the Odra. The source is GUGiK’s
August 2025 survey. The project covers ten square kilometres and starts with
about 683 million laser returns.

The first decision was how to test the model. A random split of individual
points could put opposite sides of one roof into training and testing. I used
larger spatial blocks, removed points close to split boundaries and set aside
Sępolno as a separate test district.

The labels also needed checking. The survey uses code 9 for water and has no
code 8 points. Its building category includes engineering structures. A model
can agree with an official bridge label and still produce a misleading building
footprint. That’s why the project separates official labels from a human
reference.

I ran a geometry baseline and trained two neural networks on the same sampled
blocks. PointNet++ reached 86.77 percent mean intersection over union on the
validation samples. RandLA-Net reached 84.37 percent, trained faster and
reproduced its checkpoint exactly in a second run. Those scores tell me how
well the models reproduce the survey’s labels. I still need the human test
results to assess the ambiguous cases.

The last part connects point labels to a practical mapping problem. A roof
seen from above can project past the walls in OpenStreetMap, and a row of
adjacent houses can look like one structure. The comparison therefore measures
both total area and individual buildings. I can show the original survey and
OpenStreetMap outlines in the local map today.

## Twenty questions

1. **Why Wrocław?** The eight [study areas](../config/area.yaml) put dense
   historic blocks, estates, tree cover, industry and water into one survey.
   Their names identify samples, not administrative boundaries.
2. **How did you verify the input?** The [manifest](../config/sheets.csv)
   pins each source, size and SHA-256. A second download command reused every file.
3. **Which coordinate systems did you use?** Horizontal coordinates remain in
   EPSG:2177. PL-EVRF2007-NH comes from the source index. Reprojection happens
   when importing OSM and preparing web layers.
4. **How did you handle the data volume?** The [processed views](../results/preparation.json)
   pair compressed originals with selection bitsets, terrain grids and tile
   indexes. That saves disk space at the cost of extra decoding for random reads.
5. **How did you prevent leakage?** The [split](../config/area.yaml) uses
   250 m blocks and a 3 m exclusion on each side of a split boundary. Context
   points must belong to the same split. Sępolno stays separate.
6. **What did inspection change?** The [survey inventory](../results/inspection/survey.json)
   contained water under code 9. I checked the class definition and the
   river image before changing the mapping.
7. **What counts as a building?** The official training target includes class
   6 engineering objects. In the [human guide](../labels/field-guide.pdf),
   roofs, walls and balconies belong to buildings, while bridge decks belong to other.
8. **How do you check an annotation?** Verify the original checksum, align
   records, and reject point loss, changed coordinates, modified attributes
   or unknown codes. A format check cannot judge the correctness of a label.
9. **How do you measure consistency?** Repeat two cores blind after one week,
   then compare per-class agreement and Cohen’s kappa. The [annotation log](../labels/notes.md)
   must document both passes before claiming a result.
10. **Why include a simple baseline?** It isolates what geometry alone can
    recover. SMRF estimates ground independently. Local covariance then helps
    separate flat surfaces from scattered vegetation.
11. **What failed in the baseline?** [Water IoU was 0.70%](../results/baseline-validation.json).
    Most water returns looked like ground to the rule set. Adjacent flat
    surfaces can be difficult to separate by shape alone.
12. **What does the network see?** Normalized XYZ, terrain-relative height,
    intensity, return number, return count and RGB. Training rotates around the
    vertical axis and never flips a scene upside down.
13. **How did you handle rare classes?** [Loss weights](../results/classes.json)
    use inverse square roots of training frequencies. The held-out labels
    contribute nothing to those weights.
14. **Why compare these architectures?** RandLA-Net reduces the point set by
    random sampling with local attention. PointNet++ chooses farthest points
    and pools neighbourhoods at several scales. The fixed samples and training
    budget make the trade-off measurable.
15. **Which model did better?** [PointNet++](../results/runs/pointnet2-none-20261226T231621749379Z/metrics.json)
    led [standard RandLA-Net](../results/runs/randlanet-none-20261226T225253169828Z/metrics.json)
    on validation by about 2.40 percentage points. It took about 34.5 minutes
    against 11.1 on the same GPU. [PointNet++ won](../results/models.md)
    across all primary variants. Removing terrain-relative height cost
    RandLA-Net 4.13 percentage points, more than removing intensity.
16. **How reproducible was training?** The [repeat](../results/runs/randlanet-none-20261226T230424500672Z/metrics.json)
    matched the first RandLA-Net validation history and checkpoint hash on this
    RTX 5060. That does not guarantee identical results on different hardware.
17. **Why not compare the baseline score directly?** The baseline processes
    all retained validation returns. The neural runs sample 2,048 returns
    per core. The final evaluation has to compare methods on identical points.
18. **How do you extract roofs?** The [footprint configuration](../config/footprints.yaml)
    keeps predicted buildings at least 2.5 m above ground, uses a 0.5 m grid,
    cleans small gaps and removes pieces below 10 m².
19. **Why can OSM disagree with a good result?** Roof overhangs change area,
    shared walls change object counts and the [reference extract](../results/osm.json)
    postdates the flight. Dates alone cannot prove a particular change.
20. **How would you scale to Poland?** Partition work by survey and sheet,
    keep overlap within compatible spatial partitions, test density and sensor
    changes on independent regions, and budget throughput using full-density
    measurements. The current training timings cannot predict national inference cost.
