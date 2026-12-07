# TMA Core Dearraying from Cell Coordinates

> Your Xenium or CosMx slide holds 60 patients. Until each cell knows which core it came from, it holds none.

## Demo Output

![Demo](figures/demo.png)

Produced by `demo.py` from a simulated 6 x 8 tissue microarray (TMA). The slide is rotated and slightly sheared. It has four missing cores, two cores split by a tissue tear, two oversized cores that touch, and scattered debris. Left: connectivity alone. Middle: the final result, each core named by grid position. Right: accuracy after each stage.

## Why This Exists

Imaging spatial platforms (Xenium, CosMx, MERSCOPE) can profile a whole TMA on one slide. But they export a table of cell centroids, not a map of which core each cell belongs to. Image-based dearraying tools need a good stain image. People often fall back to drawing polygons by hand, core by core.

The STiLE paper (Sinha et al., *Bioinformatics* 2026) showed you can do this from the coordinates alone. Its steps are connectivity, density clustering, and an optional grid refinement. This repo is a small, readable version of that idea that you can run in seconds.

## How It Works

1. **Buffer radius.** Take the median nearest-neighbour distance between cells. That is the typical spacing inside a core.
2. **Connectivity.** Link cells closer than 2 x that radius, then take connected components. Gaps between cores are much wider, so cores separate.
3. **Density filter.** Drop cells whose 8th neighbour is unusually far away, and drop components too small to be a core. This removes debris.
4. **Grid refinement.** Find the slide rotation that makes the x and y histograms sharpest. Take the strongest histogram peaks as row and column centres. Then snap each kept cell to its nearest grid centre. This rejoins torn cores, splits touching ones, and gives each core a name such as `C4`.

The demo writes `results/cell_assignments.csv` (x, y, core name) and `results/summary.csv` (the ablation).

## What Each Stage Fixes

| Stage | Failure it removes | In the demo |
|-------|--------------------|-------------|
| Connectivity | Cores are spatially separate | ~11.6 clusters per core, because every debris speck is a "core" |
| Density filter | Debris and sparse cells | 1.02 clusters per core. Torn cores still count twice; touching cores count once |
| Grid refinement | Torn, touching and missing cores | 1.00 clusters per core, ARI 0.99 |

DBSCAN and HDBSCAN on all cells are shown for comparison. Neither knows a TMA is a grid.

## A Deliberate Difference from STiLE

STiLE runs HDBSCAN (leaf selection) inside each component. On evenly packed simulated cells, HDBSCAN labelled 40 to 60% of real tissue cells as noise. So this repo uses a plain local-density rule for the same job. With real, unevenly packed tissue, HDBSCAN may be the better choice. For real slides, use STiLE itself (`pip install stile`).

## When NOT to Use This

- **Arrays that aren't grids.** Step 4 assumes rows and columns. Turn it off for free-form layouts. Steps 1 to 3 still separate well-spaced cores.
- **Strong warping.** One global rotation can't follow a slide that bends. Process sub-regions separately, as STiLE's interface allows.
- **Unknown layout.** You must give the number of rows and columns. Read them from the TMA map, which you need anyway to link cores to patients.

## The Uncomfortable Truth

Grid position is not patient identity. A rotated or flipped slide, or a missing corner core, shifts every name. Always check two or three asymmetric "anchor" cores against the TMA map before you merge with clinical data. One off-by-one error can silently give every patient someone else's tumour.

## Further Reading

- Sinha H. et al. "STiLE: automated tissue microarray dearraying for spatial transcriptomics." Bioinformatics (2026). doi:10.1093/bioinformatics/btag572
- McInnes L., Healy J. & Astels S. "hdbscan: Hierarchical density based clustering." Journal of Open Source Software (2017).
- Schapiro D. et al. "MCMICRO: a scalable, modular image-processing pipeline for multiplexed tissue imaging." Nature Methods (2022).
