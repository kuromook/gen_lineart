# Cross-Domain Paper Scout -- Candidates Log

Accumulating log of papers from outside image/illustration/art that might
have mathematically transferable ideas for this project's line-art
stroke-continuity/topology problem, the way clDice (originally a
vessel-segmentation metric) did. See `README.md` for how this file gets
populated and how to review it. Line-art-track candidates live in the
separate `candidates_lineart.md` (the archived diffusion track's in
`candidates_diffusion.md`).

From 2026-11-04 the track's question is narrower: finding the group of
gappy lines that bounds an author's region (gap-tolerant contour closure,
perceptual grouping, figure-ground, node/branch topology). See `prompt.md`.
Entries before that date were judged against stroke continuity.

Entries are grouped by the date/focus-area of the run that found them.

## 2026-08-17 -- remote sensing: road network extraction from satellite/aerial imagery

### Promoting Connectivity of Network-Like Structures by Enforcing Region Separation (2020)
- **Field**: aerial imagery, road and irrigation-canal delineation
- **Venue/link**: arXiv:2009.07011 (Oner, Koziński, Citraro, Dadap, Konings, Fua) -- https://arxiv.org/abs/2009.07011
- **Core idea**: Rather than scoring the predicted foreground, the loss scores the *background*: a ground-truth road separates the background into regions on either side of it, so a gap in the prediction lets two background regions that should be disconnected touch. The loss is computed on small crops and penalizes exactly those spurious background merges (and, symmetrically, spurious separations for false positives), making connectivity a differentiable property of the complement.
- **Transfer hypothesis**: This is a dual of clDice's trick and fits line art unusually well, because a broken stroke's practical damage in illustration *is* a background leak -- it merges two regions that should be closed cells (the same failure that breaks bucket-fill/flat colorization downstream). A one-pixel gap that a Dice/BCE loss barely notices produces a large region-merge penalty here, which is precisely the error asymmetry the stroke-continuity problem needs.
- **Confidence**: high

### Beyond the Pixel-Wise Loss for Topology-Aware Delineation (2018)
- **Field**: curvilinear structure delineation (aerial road imagery, neuronal microscopy)
- **Venue/link**: CVPR 2018, arXiv:1712.02190 -- https://arxiv.org/abs/1712.02190
- **Core idea**: Adds a loss term comparing prediction and ground truth in the feature space of a pretrained VGG19 (whose mid-level filters respond to connectivity/junction/elongation patterns) rather than per pixel, plus an iterative refinement pipeline that re-feeds the network its own previous delineation so later passes can close gaps left by earlier ones.
- **Transfer hypothesis**: The iterative-refinement half is the more credible transfer: a second pass conditioned on (rough sketch + first-pass line art) gives the model an explicit opportunity to bridge fragments, which a single feed-forward pass never gets. The perceptual-topology term is worth trying but is only an indirect proxy for topology -- unlike clDice it has no explicit skeleton/connectivity construction, so its gain may not survive on stroke data.
- **Confidence**: medium

### Improved Road Connectivity by Joint Learning of Orientation and Segmentation (2019)
- **Field**: road network extraction from satellite imagery
- **Venue/link**: CVPR 2019 (Batra, Singh, Pang, Basu, Jawahar, Paluri) -- https://openaccess.thecvf.com/content_CVPR_2019/papers/Batra_Improved_Road_Connectivity_by_Joint_Learning_of_Orientation_and_Segmentation_CVPR_2019_paper.pdf ; code https://github.com/anilbatra2185/road_connectivity
- **Core idea**: Adds an auxiliary per-pixel *orientation* head (the local tangent angle of the road, quantized into bins) trained jointly with the segmentation head in a stacked multi-branch module, so the shared features must encode "which way this structure is going." A second-stage refinement network is pretrained to repair *artificially corrupted* ground-truth masks (segments erased) and then fine-tuned to fix real predictions.
- **Transfer hypothesis**: Strokes have a much cleaner tangent field than roads do, and orientation supervision can be derived for free from the ground-truth line art -- forcing the features to be direction-aware should discourage the model from dropping a pixel mid-stroke where the tangent is unambiguous. The corrupt-then-repair pretraining is directly reusable as a cheap gap-closing stage: randomly erase segments from clean line art and train a network to restore them.
- **Confidence**: medium

### APLS (Average Path Length Similarity) graph-theoretic metric for road networks (2019)
- **Field**: road network extraction evaluation (SpaceNet challenge)
- **Venue/link**: described in Van Etten, "City-Scale Road Extraction from Satellite Imagery v2", WACV 2020, arXiv:1908.09715 §5.1 -- https://arxiv.org/abs/1908.09715 ; reference implementation https://github.com/CosmiQ/apls
- **Core idea**: Convert both ground truth and prediction to graphs, snap proposal nodes to ground-truth nodes within a buffer distance, then sum the relative differences in shortest-path length between node pairs across the two graphs, scoring any path that is missing in the proposal as 0. Edge weights are arbitrary, so the same machinery scores different notions of "cost along the structure."
- **Transfer hypothesis**: This is a *metric*, which is the gap the project explicitly has -- pixel-overlap scores are nearly blind to one-pixel breaks, whereas APLS is maximally sensitive to them (a single break sends every path through it to 0). Skeletonize both line arts, build graphs, and APLS becomes a direct "can you still travel along this stroke" continuity score. Caveats to test: node correspondence is fiddly on free-form strokes, and dense hatching produces large graphs, so sampling control nodes (as the paper does for city-scale) would be needed.
- **Confidence**: medium

### CAPE: Connectivity-Aware Path Enforcement Loss for Curvilinear Structure Delineation (2025)
- **Field**: curvilinear structure delineation (neuron tracing in EM, retinal vessels, light-microscopy brain volumes)
- **Venue/link**: arXiv:2504.00753 (Esmaeilzadeh, Garaaghaji, Hallaji Azad, Oner) -- https://arxiv.org/abs/2504.00753
- **Core idea**: Makes the shortest-path idea *differentiable and trainable* rather than just an eval metric: sample pairs of vertices known to be connected in the ground-truth graph, run Dijkstra on the predicted distance map (search restricted to a dilated corridor around the ground-truth path), and penalize the cost accumulated along that predicted path -- so any break forces the path to detour through high-cost pixels and produces gradient exactly at the break.
- **Transfer hypothesis**: It attacks the same failure this project has -- a loss that is flat with respect to a tiny gap -- by making the penalty a function of traversal cost rather than pixel count, and it localizes gradient to the breaking pixels instead of spreading it over the whole mask. Sampling endpoint pairs along ground-truth strokes is straightforward. Main risk is cost: Dijkstra per sampled pair per training step, and the paper is a 2025 preprint evaluated only on biomedical data, so the result is not yet independently confirmed.
- **Confidence**: medium

## 2026-09-14 -- materials science / NDT: crack detection in concrete, pavement, or composites

### TOPO-Loss for continuity-preserving crack detection using deep learning (2022)
- **Field**: masonry-building crack detection from earthquake-damage photographs (Construction and Building Materials)
- **Venue/link**: Construction and Building Materials, DOI:10.1016/j.conbuildmat.2022.128264 -- https://www.sciencedirect.com/science/article/pii/S0950061822019250 ; code https://github.com/eesd-epfl/topo_crack_detection
- **Core idea**: Adds a MALIS-style connectivity-oriented loss term (the repo exposes it as `malis_neg`/`malis_pos` weights) on top of MSE+Dice -- MALIS (originally from connectomics/EM neuron-affinity segmentation) finds the maximin edge along the path connecting two pixels in the predicted affinity graph and pushes gradient onto exactly that bottleneck edge when it disagrees with ground-truth connectivity, rather than spreading loss uniformly. The paper also introduces a new "Cracks Per Patch" (CPP) evaluation metric that counts fragment breaks per image patch, explicitly built to catch what Dice/IoU miss, and the method is designed to stay robust under imprecise/noisy human crack annotations.
- **Transfer hypothesis**: This is itself a domain-transfer precedent for the exact hypothesis this project is testing -- a connectomics topology loss (MALIS) carried over to crack images, with essentially the same "flat pixel loss is blind to a one-pixel gap" motivation as clDice. CPP is a cheap, interpretable metric (fragment count per patch) that's simpler to implement than skeleton-graph-based metrics and worth adding alongside clDice for stroke-continuity evaluation; the malis-style maximin-edge gradient targeting is an alternative bottleneck-localized loss mechanism to try if clDice's soft-skeleton gradient turns out too diffuse.
- **Confidence**: medium

### Topology-informed deep learning for pavement crack detection: Preserving consistent crack structure and connectivity (TopoM-CrackNet) (2025)
- **Field**: pavement crack segmentation for automated road maintenance
- **Venue/link**: Automation in Construction, vol. 174, article 106120 (Jing, Ding, Xu, Xu, Jinchao, Hong, Hainian) -- https://www.sciencedirect.com/science/article/abs/pii/S0926580525001608 ; https://trid.trb.org/View/2526982
- **Core idea**: Combines a persistent-homology topological loss (in the lineage of Hu et al.'s TopoLoss, NeurIPS 2019/CVPR) with a U-Net augmented by the Vmamba state-space backbone. Rather than comparing skeletons pixel-by-pixel like clDice, persistent homology computes a persistence diagram of topological features (connected components, loops/Betti numbers) for the predicted likelihood map, matches it against the ground-truth diagram, and back-propagates gradient through the specific critical pixels responsible for each topological discrepancy (a spurious break or a spurious loop). Reported as beating a directly-cited "Topoloss" baseline and achieving a lower Betti-number error alongside standard mIoU.
- **Transfer hypothesis**: This is a mechanistically distinct alternative to clDice -- it targets topological invariants (Betti numbers / component count) directly via persistent homology rather than via mask-skeleton overlap, so it could catch failure modes clDice's soft-skeleton comparison misses (e.g., a spurious small loop or an isolated stray fragment that doesn't much affect the skeleton-recall term). Main risk for this project is implementation cost and speed: persistent-homology losses require computing persistence diagrams and critical-point matching per training step, which is more complex and slower than clDice's soft-skeletonization, and gains here are reported only against crack/road-style baselines, not independently reproduced.
- **Confidence**: medium

## 2026-09-28 -- materials science: fiber tracking in fiber-reinforced composites

### Individual fibre separation in 3D fibrous materials imaged by X-ray tomography (2022)
- **Field**: individual-fibre segmentation in X-ray CT of fibrous materials / composites (Depriester, Rolland du Roscoat, Orgéas, Geindreau, Levrard, Brémond)
- **Venue/link**: Journal of Microscopy 286(3):220-239, DOI:10.1111/jmi.13096 -- https://onlinelibrary.wiley.com/doi/10.1111/jmi.13096 ; PubMed 35244940
- **Core idea**: Splits a binary mask of touching/crossing fibres into individual fibre instances using only the local orientation field of the fibrous phase: at each location it computes the *misorientation angle* between neighbouring local orientations, and wherever that angle exceeds a single threshold (the method's only parameter) it treats the location as a fibre-fibre contact and cuts there. So contacts are localized and fibres separated independently of their global orientation or cross-section shape, and it holds up on synthetic data with varied resolution and tortuosity.
- **Transfer hypothesis**: Mainly an *evaluation* tool. Skeleton-based continuity metrics (clDice, fragment counts like CPP, APLS graphs) all get confused at stroke crossings and T-junctions, where one continuous stroke becomes several skeleton branches. Separating strokes by orientation-continuity would give per-stroke instances, so you could compare the *stroke-length distribution* of the prediction against the ground truth, the same way composites work compares fibre-length distributions. Fragmentation shows up directly as that distribution shifting toward short strokes, and a crossing no longer counts as a break. Caveats: this is a heuristic post-process, not a trainable loss. It was built for 3D fibres, which are mostly smooth, so in 2D line art a sharp stroke corner would look like a contact and get split unless the threshold is tuned. And I could only check the abstract/snippets (full text paywalled).
- **Confidence**: low

## 2026-10-12 -- electronics inspection: PCB trace and wire-bond defect detection

Note on this run: the PCB/AOI and wire-bond literature itself turned out
to be thin on topology-specific losses or metrics -- almost everything
found was bounding-box defect detection (YOLO variants on open-circuit /
spur / mouse-bite / broken-wire classes) or boundary-focused
segmentation, with no connectivity-aware objective. The one in-field
paper that does address connectivity directly (SAMSEM, below) led to two
general-purpose topology losses that are mechanistically distinct from
clDice and not yet logged here, so they are recorded too, with their
actual fields named.

### SAMSEM -- A Generic and Scalable Approach for IC Metal Line Segmentation (2026)
- **Field**: integrated-circuit metal-line segmentation from SEM images (hardware assurance / IC reverse engineering)
- **Venue/link**: arXiv:2603.16548 (Gehrmann, Ricker, Damm, Cheng, Speith, Shi, Fischer, Paar; formatted for IACR TCHES 2026) -- https://arxiv.org/abs/2603.16548
- **Core idea**: Two separable contributions. (a) An evaluation metric, *electrically significant differences* (ESD %): every ground-truth metal line is checked individually and classified as an open, a short, a false positive or a false negative, and the error rate is the total of those divided by the number of metal lines -- i.e. an instance-level count of broken and wrongly-merged conductors, not a pixel score. (b) Training a fine-tuned SAM2 with BCE+Dice (α=0.6) plus a Betti-matching topological loss (λ=0.375) explicitly as a *differentiable surrogate for the non-differentiable ESD metric*, so optimization targets electrical connectivity rather than pixel accuracy.
- **Transfer hypothesis**: ESD is close to the metric this project is missing: per-stroke "did the prediction keep this one ground-truth stroke as one piece, and did it avoid welding it to a neighbour", aggregated as a rate over strokes. That is far more interpretable than a single clDice number, and asymmetric in the right direction -- one break on one stroke is one error regardless of how few pixels it costs. The paper also models the workflow worth copying: define the instance-level continuity metric you actually care about first, then pick a differentiable topology loss as its surrogate, rather than hoping a generic loss correlates with it. Main obstacle is that ESD presumes per-instance labels; line art needs a stroke-instance decomposition first, and crossings/T-junctions are exactly where that is ambiguous (see the fibre-separation entry above for the same problem).
- **Confidence**: medium

### Topologically Faithful Image Segmentation via Induced Matching of Persistence Barcodes (Betti matching) (2023)
- **Field**: topology-aware segmentation, benchmarked on vessels, roads and cell/neuron images (not electronics -- surfaced as the loss SAMSEM adopted)
- **Venue/link**: ICML 2023, PMLR 202 (Stucki, Paetzold, Shit, Menze, Bauer), arXiv:2211.15272 -- https://proceedings.mlr.press/v202/stucki23a.html ; code https://github.com/nstucki/Betti-matching (3D: https://github.com/nstucki/Betti-Matching-3D)
- **Core idea**: Uses induced matchings from persistent homology to pair topological features of the prediction with those of the ground truth *in a spatially correct way*, then defines the Betti matching error over unmatched/mismatched features. This fixes the central weakness of Betti-number error (and of count-based topology scores generally): having the right number of components and loops in the wrong places scores well, whereas induced matching requires the features to correspond spatially. The error is differentiable and usable directly as a training loss.
- **Transfer hypothesis**: Count-based topology penalties are easy to game on line art, because a dropped stroke and a spurious speck or closed-up hatching gap cancel each other in the component/loop counts -- and this project's prediction errors are numerous and spread out, exactly the regime where that cancellation happens. Spatial matching removes that escape hatch: a break on one stroke must be fixed where it is. It is also mechanistically complementary to clDice rather than redundant -- clDice scores skeleton-vs-mask overlap and can be largely satisfied while a stroke is split into two components, whereas this counts the split itself. Caveats: persistent-homology computation per training step is the expensive part of the pipeline, and dense hatching produces a lot of topological features, so patch-wise computation (as the paper does) would be mandatory.
- **Confidence**: medium

### Topograph: An Efficient Graph-Based Framework for Strictly Topology Preserving Image Segmentation (2025)
- **Field**: topology-preserving segmentation, medical/curvilinear benchmarks (not electronics -- surfaced as a baseline SAMSEM compared against)
- **Venue/link**: ICLR 2025 (Lux, Berger, Weers, Stucki, Rueckert, Bauer, Paetzold), arXiv:2411.03228 -- https://arxiv.org/abs/2411.03228
- **Core idea**: Replaces persistent-homology machinery with a *component graph* that encodes the connected-component structure of prediction and ground truth together; from it the method identifies topologically critical regions and aggregates the loss only over those local neighbourhoods. The underlying criterion is homotopy equivalence between the union and the intersection of each prediction/label component pair, which the authors prove gives a strict topological guarantee, and the loss computes up to five times faster than persistent-homology losses.
- **Transfer hypothesis**: The practical objection to persistent-homology losses for this project is cost -- line art is high-resolution and topologically busy, so a per-step persistence computation may be unaffordable. Topograph keeps the topological guarantee while localizing both the computation and the gradient to the critical regions, i.e. gradient lands on the specific pixels whose flipping would reconnect a broken stroke, which is precisely the signal clDice's soft-skeleton term delivers only diffusely. It is also a drop-in loss term, so it can be trialled against clDice on the existing continuity metrics without changing the architecture. Risk: component-graph size scales with the number of connected components, and fragmented early-training predictions on dense hatching are the worst case for that, so the claimed speedup may not hold on this data.
- **Confidence**: medium

## 2026-10-26 -- geophysics: fault line and fracture network characterization from seismic/imagery data

Note on this run: the deep-learning seismic-fault and fracture-trace
literature turned out to be thin on topology-specific objectives. The
fault-segmentation networks found use balanced/focal BCE or Dice, and
connectivity shows up only as a post-hoc vectorization step. A 2026
fracture-mapping benchmark (FraXet, Fatihi et al., EGUsphere
egusphere-2026-1097) mentions "task-specific" FracSim metrics, but I
could not find their definitions, so it is not logged. The two items
below are older non-deep-learning tools from structural geology and
seismic interpretation. Each has a concrete connectivity mechanism.

### The use of topology in fracture network characterization (I/Y/X node and branch topology) (2015)
- **Field**: structural geology, characterizing 2D fault and fracture trace networks
- **Venue/link**: Journal of Structural Geology 72:55-66 (Sanderson & Nixon), DOI:10.1016/j.jsg.2015.01.005 -- https://eprints.soton.ac.uk/375431 ; follow-up on connections per line/branch and percolation: JSG 115:167-177 (2018)
- **Core idea**: Reduce a trace network to a graph and classify every node as I (isolated tip), Y (one trace ending against another) or X (two traces crossing). Then classify every branch by its end nodes: I-I (an isolated segment), I-C (one dangling end) or C-C (connected at both ends). The node proportions go on a ternary plot. The average *connections per branch* is a connectivity score that needs no full reconstruction of the network, and the authors show it is almost independent of the network's other topological properties.
- **Transfer hypothesis**: A cheap, interpretable continuity metric for line art: skeletonize the prediction and the ground truth and compare their I/Y/X counts and I-I / I-C / C-C branch fractions. A stroke broken once adds exactly two I-nodes and turns one C-C branch into two I-C branches, or a short stroke into I-I fragments. So the excess I-node count over ground truth, and the shift toward I-I branches, measure fragmentation directly, and Y-nodes separate a stroke that properly ends against another from one that stops short of it. That last case matters in line art (T-junction closure), and neither CPP nor clDice reports it separately. Caveats: these are distribution statistics with no spatial correspondence, so a break in one place and a spurious bridge elsewhere can cancel (the weakness Betti matching addresses, logged above). Skeleton spurs from stroke-width wobble create fake I-nodes, so pruning short spurs before counting is required. Use as an evaluation and diagnostic tool, not a loss.
- **Confidence**: medium

### Automatic fault interpretation with optimal surface voting (2018)
- **Field**: seismic interpretation, enhancing fault-likelihood attributes in 3D seismic volumes
- **Venue/link**: Geophysics 83:O67-O82 (Wu & Fomel); full text paywalled, mechanism checked via follow-ups: EAGE 2020 refinement https://www.earthdoc.org/content/papers/10.3997/2214-4609.202011338 and EAGE 2026 2D optimal-path variant https://www.earthdoc.org/content/papers/10.3997/2214-4609.2026101336
- **Core idea**: Pick sparse seed points from a noisy, fragmented fault-likelihood map. Around each seed, open a window aligned with the local orientation (dip/strike) and use dynamic programming to find the single optimal surface (a path, in 2D) through that window that maximizes accumulated likelihood. Each optimal path casts votes along its length into a shared score map, and the summed votes become the new attribute. Structures that are continuous across many windows collect many votes, while isolated speckle collects few. A gap flanked by strong evidence on both sides gets votes because the cheapest path runs through it.
- **Transfer hypothesis**: An inference-time (or pseudo-label-cleaning) post-process on the model's soft line map before thresholding. The project's breaks are usually short gaps between two confident segments, which is exactly where DP path voting adds score, and the orientation-aligned window (from the predicted map's structure tensor) keeps votes running along the stroke direction rather than bridging neighbouring parallel hatch lines. It is the inference-time counterpart of the shortest-path idea in CAPE/APLS above. Caveats: it is a heuristic with window-size and seed-threshold parameters, it cannot tell a deliberate gap in the drawing from a failure (and may close intended gaps), and it does nothing to make the model itself produce continuous strokes. I could not read the original paper, only citing and follow-up abstracts.
- **Confidence**: low

## 2026-11-09 -- computational vision: figure-ground assignment and border ownership (which region a boundary belongs to)

Note on this run: the learned border-ownership methods found (e.g. Teo,
Fermüller & Aloimonos, "Fast 2D Border Ownership Assignment", CVPR 2015,
arXiv:1503.08909) rely on photometric and depth cues from natural images,
and those cues have no counterpart in flat line art, so they are not
logged. The Image Torque operator (Nishigaki, Fermüller & DeMenthon, CVPR
2012; arXiv:1601.04669) is a closure measure from edge fragments, but I
could not find its definition or say how it handles gaps, so it is left
out until someone reads the full text. The neural border-ownership models
(Craft et al., J Neurophysiol 2007) are circle-grouping circuits and not
an articulable gap mechanism. The three entries below come from the
contour-closure side of figure-ground, where the gap is an explicit
term in the objective.

### Salient Closed Boundary Extraction with Ratio Contour (2005)
- **Field**: perceptual grouping / salient closed-contour extraction from edge fragments
- **Venue/link**: IEEE TPAMI 27(4):546-561 (Wang, Kubota, Siskind & Wang), DOI:10.1109/TPAMI.2005.84 ; NIPS 2003 version: https://papers.nips.cc/paper/2482-salient-boundary-detection-using-ratio-contour
- **Core idea**: Build a graph whose "solid" edges are detected boundary fragments and whose "dashed" edges are hypothetical gap-fillers joining fragment endpoints. Find the closed cycle that minimizes a ratio cost (gap length plus curvature, divided by total boundary length) with a polynomial-time optimal-cycle algorithm. The ratio form removes the usual bias toward short boundaries. The NIPS/TPAMI papers compare it on synthetic and real images against Elder-Zucker shortest-path closure and Williams-Thornber spectral closure. Those are baselines, not human judgements.
- **Transfer hypothesis**: This is close to a direct formalization of the track's question. Vectorized strokes become the solid edges, and candidate gap bridges between stroke endpoints (and stroke-to-stroke T-contacts) become the dashed edges. The minimum-ratio cycle is then a candidate "bounding group of lines" for one region, and which fragments it uses says which lines belong to it. As a *method* it can be scored directly against the author's layer-mask regions: does the extracted cycle's interior match a mask (IoU), and do its solid edges match the strokes along that mask's border? A good first run is the plain fill-enclosed-areas baseline against ratio contour with gap edges enabled. Caveats: it returns one most-salient cycle, so covering a whole manuscript needs iteration (remove the found cycle, repeat) or seeding, which the paper does not cover. Its curvature and proximity priors are Gestalt defaults, not this author's habits. Dense hatching produces many endpoints, so the number of gap edges grows quickly.
- **Confidence**: medium

### Optimal Contour Closure by Superpixel Grouping (2010)
- **Field**: contour closure / figure-ground segmentation in natural images
- **Venue/link**: ECCV 2010, LNCS 6312:480-493 (Levinshtein, Sminchisescu & Dickinson), DOI:10.1007/978-3-642-15552-9_35 -- https://mlanthology.org/eccv/2010/levinshtein2010eccv-optimal ; extended in IJCV 100:99-119 (2012), "Optimal Image and Video Closure by Superpixel Grouping"
- **Core idea**: Instead of searching over cycles of contour fragments, select a *subset of superpixels*. The union's outer boundary is automatically closed. The cost is the ratio of a learned "boundary gap" (the part of the union's perimeter without edge support) to its area, and it is globally optimized with parametric maxflow. The abstract reports it beats two leading contour-closure methods. I have not checked which metric or dataset they used.
- **Transfer hypothesis**: This is the region-side counterpart of ratio contour. Closure is guaranteed by construction, and a gap is just perimeter that does not lie on an inked line, so gappy regions are handled without explicit bridge hypotheses. For line art, the superpixels would be over-segmented cells of the drawing (e.g. a watershed on the distance transform of the line image, which leaks through gaps on purpose). A selected union then *is* a region hypothesis that can be compared directly to an author mask, and the inked part of its perimeter is the bounding line group. As a *method* it fits the ground truth's form (regions) better than cycle search. Caveats: the gap cost is learned on natural-image edges and would need refitting (or replacing with plain "fraction of perimeter not on ink"). It finds one figure per optimization, like ratio contour. The area normalization may favour large regions over the author's small ones.
- **Confidence**: medium

### Figure/Ground Assignment in Natural Images (2006)
- **Field**: computational figure-ground / border-ownership labelling
- **Venue/link**: ECCV 2006, LNCS 3952:614-627 (Ren, Fowlkes & Malik), DOI:10.1007/11744047_47 -- https://home.ttic.edu/~xren/research/eccv2006 ; local-cue measurements against human labels: Fowlkes, Martin & Malik, "Local figure-ground cues are valid for natural images", J. Vision 2007, https://vision.ics.uci.edu/papers/FowlkesMM_JOV_2007
- **Core idea**: Assign each boundary segment a side (which region owns it). First a local logistic classifier on "shapemes" (clustered local shape descriptors capturing convexity and parallelism) is applied. Then a CRF with loopy BP makes the labels consistent at T-junctions, where the bar of the T is owned by the occluding region. It is evaluated against human figure/ground labels on BSDS. Accuracy is 64% for the local model and 78% with the CRF on human-marked boundaries (abstract figures, not re-checked). The JoV companion measures how far smaller size, convexity and lower position predict human labels.
- **Transfer hypothesis**: This addresses the "which lines belong to which region" half of the question, which closure methods leave open: a stroke between two of the author's regions belongs to one of them, and line-art T-junctions (a stroke ending against another) are exactly the cue the CRF exploits. Most likely use is as a *measurement/baseline*: label each stroke segment's owning side from the author's layer order (the upper layer's mask owns the border) and report how well (a) the local convexity/size cues alone and (b) T-junction consistency predict it. That shows whether this author's ownership is Gestalt-predictable before anything is trained. Caveats: shapemes were learned on photographic boundaries. It assumes occlusion layering, which matches the layer-mask ground truth but not every line in a drawing. It labels boundaries that are already given and does nothing about gaps, so it would sit after a closure step such as the two above.
- **Confidence**: low

## 2026-11-23 -- document analysis: room segmentation from floor-plan wall lines broken by door and window openings

Note on this run: a floor plan is the closest non-art analogue found so
far. The walls are the lines, the rooms are the regions, and door and
window openings are gaps the drawer leaves on purpose, so "the region is
not closed" is the normal case. Not logged: DeepFloorplan (Zeng et al.,
ICCV 2019, arXiv:1908.11025), a multi-task CNN with room-boundary-guided
attention that predicts boundary and room-type pixels but has no explicit
gap or grouping mechanism. Also not logged: Macé et al., "A System to
Detect Rooms in Architectural Floor Plan Images" (DAS 2010), which
recursively decomposes the plan into near-convex regions using door arcs
as hypotheses; I could not reach the full text, and its door cue (a drawn
arc) has no counterpart in line art. Floor-SP (arXiv:1908.06702) works from
RGB-D scans, not line images. Both entries below were checked against the
full PDF.

### Room Segmentation: Survey, Implementation, and Analysis (2016)
- **Field**: robot-map / floor-plan room segmentation
- **Venue/link**: ICRA 2016, pp. 1019-1026 (Bormann, Jordan, Li, Hampp & Hägele), https://ieeexplore.ieee.org/abstract/document/7487234 ; PDF: https://whiteoak.umd.edu/roswiki/attachments/ipa_room_segmentation/article.pdf ; code: ROS package `ipa_room_segmentation`
- **Core idea**: Compares four ways of splitting a wall image whose rooms are connected through door gaps. (1) Morphological: erode free space until a component pinches off, then grow labels back by wavefront propagation. (2) Distance transform: pick the threshold that gives the *most* separate maxima, then grow them back. (3) Voronoi: find critical points on the pruned medial axis where the clearance is a local minimum, draw "critical lines" to the two nearest wall pixels, then merge the cells with explicit rules (merge small cells, cells mostly bounded by wall, cells sharing a large part of their border). (4) AdaBoost on simulated laser features. Scoring is against a human-labelled room segmentation of 20 plans, with and without furniture clutter. Recall is the largest overlap of a ground-truth room with any segment divided by the room's area; precision is the same divided by the segment's area. Voronoi was the most accurate and the most stable under clutter (furnished maps: recall 86.6%, precision 94.5%). Morphological reached 98.1% recall on empty maps, at lower precision.
- **Transfer hypothesis**: Treat the line art as walls and the author's regions as rooms, and these four become cheap, training-free *baselines* that go beyond "fill what is enclosed". Each one closes a gap whenever the gap is narrow relative to the region on either side (bottleneck = door). The Voronoi critical line is an explicit gap-closing segment, and the strokes its two ends touch are the bounding lines on either side of it, so it also answers "which lines belong to which region". The paper's max-overlap recall/precision against human room labels can be used directly as the *measurement* against the layer-mask regions, and it separates under-segmentation from over-segmentation, which a single IoU hides. Caveats: the bottleneck idea assumes a gap is narrower than the region it closes. That is true for doors but may fail for an author's wide gaps or thin regions (hair strands, folds). The merge thresholds are in square metres and were tuned on office plans. Hatching and interior detail play the role of furniture, which hurt the morphological and distance-transform methods most.
- **Confidence**: medium

### Raster-to-Vector: Revisiting Floorplan Transformation (2017)
- **Field**: floor-plan vectorization / document analysis
- **Venue/link**: ICCV 2017 (Liu, Wu, Kohli & Furukawa), https://openaccess.thecvf.com/content_ICCV_2017/papers/Liu_Raster-To-Vector_Revisiting_Floorplan_ICCV_2017_paper.pdf ; project page https://art-programmer.github.io/floorplan-transformation/
- **Core idea**: A CNN predicts junction heatmaps: 13 wall types (I/L/T/X in each orientation), 4 opening-endpoint types and 4 icon-corner types, plus per-pixel room-type scores. Candidate wall/opening primitives join compatible, axis-aligned junction pairs. An integer program then selects primitives under several constraints: a junction's degree must equal the number of chosen incident walls, spatially close duplicates are mutually exclusive, an opening must lie on a chosen wall, and a *loop constraint* is enforced locally at every junction (the room label on a wall's side must carry around the corner). The loop constraint makes rooms closed polygons. Openings are separate primitives that sit *on* a wall, so a door gap in the ink still closes the room. Evaluated on 100 hand-annotated plans with junction/opening/room precision and recall (room match: IoU>0.7) against a heuristic pipeline baseline (Ahmed et al.). The ablation shows the loop constraint adds about 2 points of room precision (82.5 to 84.5) over the full IP without it.
- **Transfer hypothesis**: The useful part for this project is the *representation*, not the CNN. Ink strokes become wall primitives, and an author gap becomes an "opening" primitive that counts toward closing a region but has no ink. A region is then a set of side-labelled primitives under degree and loop constraints, so "which lines bound which region" is part of the solution rather than a step afterwards. As a *method*, a stroke-level version would let the solver choose junctions and gap-bridges jointly with region labels, and the per-side region label is a natural place to put the layer-order border ownership noted under Ren et al. above. Caveats: it relies heavily on the Manhattan assumption (axis-aligned candidates, 4 orientations; its listed failure cases are non-axis walls). Line art is curvilinear, so the candidate generation and junction typology would have to be rebuilt, which is most of the work. Room types are semantic labels, not the identity of one author's regions. Its measured gain from the loop constraint is small.
- **Confidence**: low

## 2026-12-07 -- GIS / cartography: polygonization of line networks with dangles and undershoots (snapping tolerances, topology cleaning)

Note on this run: the classic GIS cleaning tools (ArcGIS Clean / Extend,
GRASS v.clean snap/rmdangle, PostGIS ST_Polygonize) do exactly this job:
snap endpoints within a tolerance, extend an undershooting dangle along
its last segment until it hits a line within a set distance, then
polygonize. But they are documented as software, not as papers with an
evaluation, so they are not logged as entries. They are still worth noting
as a cheap, training-free *baseline* family ("extend dangles by up to d
px, then fill") to run before anything learned. Not logged: Fleischmann
& Vybornova, "A shape-based heuristic for the detection of urban block
artifacts in street networks" (JOSIS 2024, arXiv:2309.00438), which flags
spurious *extra* faces, the opposite of the gap problem. Also not logged:
Ubeda's "correcting scenarios" for vector GIS errors, because I could not
reach a definition of its rules.

### Automatic vectorization of historical maps: A benchmark (2024)
- **Field**: historical-map vectorization / closed-shape extraction from cartographic line drawings
- **Venue/link**: PLOS ONE 19(2):e0298217 (Chen, Chazalon, Carlinet, Ngoc, Mallet & Perret), https://pmc.ncbi.nlm.nih.gov/articles/PMC10868791/ ; earlier ICDAR 2021 version (LNCS 12824:510-525), https://hal.archives-ouvertes.fr/hal-03256073 ; code/data: https://github.com/soduco/Benchmark_historical_map_vectorization
- **Core idea**: A CNN predicts an edge-probability map, and a Meyer watershed then floods it into regions whose boundaries are closed by construction. Two filters merge basins: an area threshold and a "dynamic" threshold, where dynamic is the depth of a basin below the lowest point on its boundary (grid-searched from 50 to 500 px and from 1 to 10). The baseline is threshold-plus-connected-components. The result is scored with COCO panoptic quality (PQ = SQ x RQ) against roughly 8k human-annotated closed shapes on 19th-century Paris atlases, which are line drawings whose shapes have gaps from erased or faded ink. The paper says plainly that broken edges make the watershed *leak*, because it cannot recover lost boundary pixels. It also compared topology-aware losses on the edge network (BALoss, TopoLoss, MOSIN) and a learnable deep watershed. On the test set, by my reading of a summary of Table 7 that I did not check against the table, none beat plain BCE plus watershed (PQ 47.1, against 45.6, 36.9 and 36.0). The deep watershed scored 28.5.
- **Transfer hypothesis**: The setup is the closest outside-art match to this track's question: line drawing in, human-defined regions as ground truth, gaps in the lines. Its main value is as a *measurement and baseline*. (a) PQ against the author's layer-mask regions, with the per-size breakdown, is a ready region-level metric. It reports matched-region quality and detection rate separately, which "fill what's enclosed" IoU does not. (b) Watershed on a distance transform or blurred line map, with the dynamics threshold as the gap-tolerance knob, is a training-free baseline one step above flood fill. A gap leaks only when it is wide enough to erase the ridge between two basins. (c) The negative result that topology losses did not improve region-level PQ is a direct caution for the 2026-08 clDice result: stroke-continuity gains need not carry over to regions. Caveats: the regions are city blocks and parcels, convex-ish and mostly bounded on all sides. Gap tolerance comes almost entirely from the edge filter, and the shape stage has no explicit bridging mechanism. A watershed also does not say which strokes bound a region, though its boundary pixels can be matched back to strokes.
- **Confidence**: medium

### Validation and Automatic Repair of Planar Partitions Using a Constrained Triangulation (2012)
- **Field**: GIS topology cleaning / planar-partition repair
- **Venue/link**: PFG Photogrammetrie-Fernerkundung-Geoinformation 2012 (Arroyo Ohori, Ledoux & Meijers), DOI:10.1127/1432-8364/2012/0143 ; preprint https://3d.bk.tudelft.nl/ken/files/12_pfg.pdf ; code https://github.com/tudelft3d/pprepair ; extension to conflation: Ledoux & Arroyo Ohori, J Geogr Syst 2017, DOI:10.1007/s10109-016-0237-7
- **Core idea**: The input polygon boundaries go into a constrained triangulation, and each triangle is tagged with the polygons that contain it. Gap triangles get zero tags and overlaps get two or more. Repair then becomes local relabelling until every triangle has exactly one tag, using rules such as "take the label present on most sides" or "take the neighbour along the longest shared edge". The polygons are then rebuilt from the triangles. The authors argue this replaces the older snap-vertices-and-rebuild-the-graph approach, which they call numerically fragile and semi-automatic. Evaluation is on real national datasets for robustness and runtime, not against human judgements of the correct repair.
- **Transfer hypothesis**: Represent the line art as a constrained triangulation with strokes as constrained edges. Then every gap is spanned by ordinary triangle edges, and a region is a set of triangles. Each region's boundary splits into inked constrained edges (the bounding line group) and un-inked edges (its gaps), so both halves of the question get one *representation*. pprepair's local rules ("majority of sides", "longest boundary") are candidate gap-closing heuristics for propagating seed labels, for example from a few clicked points or from coarse region guesses. Caveats: pprepair assumes most of the plane is already labelled correctly and only small gaps and slivers are wrong. Here the labels are what is missing, so the rules would be a post-process, not a region finder. It has no check against human judgement. Line-art triangulations will be dominated by long thin triangles along strokes.
- **Confidence**: low

## 2026-12-21 -- structural geology: block delineation from fracture trace maps (node/branch topology, percolation)

Note on this run: most "block identification" work in rock mechanics is
3D (point clouds, meshes, polyhedral block cutting with infinite or
explicitly finite joints). It assumes the discontinuities are known
planes, not gappy traces, so none of it is logged. Not logged: Weismüller
et al., "Mapping the fracture network in the Lilstock pavement ... manual
versus automatic" (Solid Earth 11:1773-1802, 2020,
DOI:10.5194/se-11-1773-2020). It compares manual and automatic trace maps
using I/Y/X node and branch statistics, P20 and P21. Automatic mapping
was biased toward closely spaced Y nodes over X nodes, and eroded
junctions were read differently by different interpreters (several Ys, a
higher-degree node, or an X). That caution applies to the Sanderson &
Nixon entry above (node counts depend on how a junction gap is read), but
the paper has no gap-closing mechanism of its own. I could only read part
of the full text, and the numbers I saw came second-hand. Also not
logged: Andresen et al., "Topology of fracture networks" (Front. Phys.
2013, arXiv:1203.4510). It uses a dual graph (fractures as nodes,
crossings as links) and does nothing about gaps. I also left out the
planetary crack-mosaic statistics (arXiv:2406.07376), because they
describe closed mosaics rather than recover them.

### Large-scale natural fracture network patterns: Insights from automated mapping in the Lilstock (Bristol Channel) limestone outcrops (2021)
- **Field**: structural geology, automated fracture-trace mapping from UAV imagery
- **Venue/link**: Journal of Structural Geology 150:104405 (Prabhakaran, Urai, Bertotti, Weismüller & Smeulders), DOI:10.1016/j.jsg.2021.104405 -- https://www.sciencedirect.com/science/article/pii/S0191814121001292 ; code: https://github.com/rahulprabhakaran/Fracture-Graphs (Zenodo DOI:10.5281/zenodo.4592501)
- **Core idea**: Automatically extracted trace segments (from shearlet ridge detection, then skeleton, then vector) are turned into a graph, and graph routines repair typed "discontinuities". The candidate set is the Delaunay triangulation of the node positions. (a) When three degree-1 tips form a Delaunay triangle under an area threshold and an aspect-ratio threshold, a new node is added at the centroid and joined to all three tips. This rebuilds a junction that erosion broke into three dangling ends. (b) Each degree-1 tip is joined to its nearest Delaunay-adjacent "kinked" degree-2 node that is not on its own chain. This turns an undershooting tip into a Y-abutment. (c) Chains of degree-2 nodes are collapsed into single branches to undo artificial fragmentation. Later steps merge branches into whole fractures using a strike-angle threshold. I read the README and five of the MATLAB functions, not the paper's full text. The threshold values sit in the driver script, which I did not read. I found no per-repair accuracy check against a manual map. The companion Weismüller et al. 2020 paper compares raw automatic output with manual tracing before these repairs.
- **Transfer hypothesis**: The useful part is the gap model, a small typed set of failures read from node degree: a broken T (a tip near a stroke's interior), a broken three-way junction (three tips close together), and over-fragmentation. Delaunay adjacency is the candidate generator, so bridges are proposed only between mutually visible, nearby endpoints, with no all-pairs search and no fixed radius alone. On vectorized line art this is a cheap, training-free *method*/*baseline*: apply the typed repairs, then polygonize, and score the faces against the author's layer-mask regions. Compare it with plain fill and with the GIS dangle-extension baseline noted on 2026-12-07. It is also a candidate generator for the dashed gap-edges that ratio contour (logged 2026-11-09) needs. Caveats: it assumes gaps are short relative to the spacing between traces. Its "nearest Delaunay neighbour" rule (b) applies no distance cap in the function I read, so on line art it would close every deliberate open end (hair tips, open strokes). It does not decide which region a line bounds. It has no published check of repair accuracy.
- **Confidence**: low
