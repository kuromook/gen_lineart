# Line-Art Track -- Candidates Log

Accumulating log of papers that might help work out what line art conveys
and how human and generated line drawings differ: where people draw lines,
what lines convey to a viewer, stroke statistics and style, generated vs
human comparisons, evaluation that agrees with human judgement, and null
baselines and negative controls. See `README.md` for how this file gets
populated and how to review it, and `prompt_lineart.md` for the full
context handed to each run.

This track replaced the diffusion track on 2026-11-04. That track's
entries (2026-08-10 to 2026-11-02) stay in `candidates_diffusion.md`,
which is no longer appended to. Topology candidates from non-art fields
live in the separate `candidates.md`.

Entries are grouped by the date/focus-topic of the run that found them.

## 2026-11-16 -- abstraction in sketching: what people keep and what they drop when they simplify a drawing

### Style and Abstraction in Portrait Sketching (2013)
- **Topic**: per-artist stroke statistics across abstraction levels
- **Venue/link**: ACM TOG 32(4) / SIGGRAPH 2013 (Berger, Shamir, Mahler, Carter, Hodgins) -- https://www.ri.cmu.edu/publications/121987 ; PDF (Berger's MSc thesis on the same project): https://runi.ac.il/media/bh1ihat4/style-and-abstraction-2013.pdf
- **Core idea**: Seven artists each drew the same face photos under time limits of 270/90/30/15 s (672 sketches, ~8k strokes per artist). Strokes were labelled shading / complex contour / simple contour, and the authors measured, per artist and per level, stroke-length and curvature distributions, how many strokes of each type were used, and how far the shape deviated from the photo's facial features. The finding is that what gets dropped first, and how lines deviate from the photo, depend on the artist. A perceptual study then checks whether people can match sketches by artist and tell real sketches from synthesized ones.
- **Relevance here**: This is the closest published template for "stroke statistics of one individual", and it adds abstraction as a controlled variable. The same descriptors (stroke-length and curvature histograms, contour vs shading ratio, geometric deviation from the reference) could be computed on the author's manuscripts and on SD output, giving one axis each. The time-limit design also suggests a check: does SD output resemble the author's at some abstraction level, or at none?
- **Cost to try**: The descriptors are a measurement on existing drawings, but they need vectorised strokes (from manuscripts this means stroke extraction, which is non-trivial). Re-running the human style-matching test would be a small rating study.
- **Confidence**: medium-high. It is directly on topic, but there are only 7 artists and one subject (faces), and the stroke statistics are descriptive with no null model.

### SEVA: Leveraging sketches to evaluate alignment between human and machine visual abstraction (2023)
- **Topic**: human vs model sketch abstraction; recognizability under sparsity
- **Venue/link**: NeurIPS 2023 Datasets & Benchmarks (Mukherjee, Huey, Lu, ... Fan) -- arXiv:2312.03035, https://arxiv.org/abs/2312.03035
- **Core idea**: About 90k sketches of 128 concepts by 5,563 people, drawn under 4/8/16/32 s limits, so sparsity is manipulated experimentally. Human recognition responses, including the full distribution of guesses and not just accuracy, are collected per sketch. Vision models are scored on whether they reproduce human accuracy *and* human uncertainty. CLIPasso sketches are put through the same pipeline and come out human-like only in limited settings.
- **Relevance here**: For human-aligned evaluation and generated-vs-human comparison, it gives a protocol: compare drawings by the *distribution of human interpretations* they elicit, matched at a given sparsity. For nulls, the time-limit ladder is a ready-made way to match ink amount before comparing anything else, which matters here given SD's history of producing ~6x too much ink. Its human sketch-recognition data could also be used to calibrate any model-based "readability" score before trusting it on this project's drawings.
- **Cost to try**: Reusing the dataset/protocol to validate a readability metric is cheap (it is a measurement). Applying it to the author's drawings needs a human recognition study, which is small with a forced-choice design.
- **Confidence**: medium. The method transfers well, but the drawings are object-category doodles by non-artists, far from manuscript line art, so its specific findings may not carry over.

### Pragmatic inference and visual abstraction enable contextual flexibility during visual communication (2019/2020)
- **Topic**: why detail is kept or dropped -- communicative context
- **Venue/link**: Computational Brain & Behavior (Fan, Hawkins, Wu, Goodman) -- arXiv:1903.04448, https://arxiv.org/abs/1903.04448
- **Core idea**: In a sketching reference game (N=192), drawers sketched a target so that a partner could pick it from 4 objects. When the distractors came from other categories, drawers used fewer strokes, less ink and less time and were still recognized accurately; same-category distractors produced more detailed sketches. A model combining a visual-abstraction module (sketch-object correspondence in a CNN feature space) with a pragmatic-inference module fits the data, and lesioned variants without either module fit worse.
- **Relevance here**: This bears on what lines convey and where lines are drawn. On this account, detail is kept to tell the subject apart from plausible alternatives, not to copy the photo. That gives a testable axis: is the author's line detail concentrated where it disambiguates (identity cues, expression, overlapping parts), while SD spreads detail evenly? The lesioned-model comparison is also a good pattern for nulls.
- **Cost to try**: A light version is a measurement (where ink density concentrates relative to discriminative regions, compared author vs SD). A faithful version would need a human reference-game study.
- **Confidence**: low-medium. The mechanism is well evidenced, but the setting (simple objects, a contrastive game) is far from authored illustration, so the "discriminative detail" hypothesis would need to be operationalised from scratch here.

### Learning Deep Sketch Abstraction (2018)
- **Topic**: stroke-level saliency via recognizability-preserving removal
- **Venue/link**: CVPR 2018 (Muhammad, Yang, Song, Xiang, Hospedales) -- arXiv:1804.04804, https://arxiv.org/abs/1804.04804
- **Core idea**: Abstraction is cast as a trade-off between how many strokes are kept and how recognizable the sketch stays. An RL policy removes strokes one at a time, rewarded by the target class's rank under a stroke-order-aware RNN classifier. The order of removal gives a per-stroke saliency estimate.
- **Relevance here**: It could serve as an instrument for "which lines carry the identification". Run greedy or learned stroke ablation on author drawings and on SD drawings, then compare how fast recognizability decays (an ablation curve), with random-order removal as the null. A difference in curve shape would say whether the two put information-bearing strokes in different places.
- **Cost to try**: It needs vector strokes and a recognizer suited to this domain (the paper's is trained on QuickDraw/Sketchy), so in practice a new instrument. The random-removal baseline is cheap once that exists.
- **Confidence**: low. Its notion of saliency is defined by a classifier, not by people, and the paper does not check stroke saliency against human judgements of which strokes matter. Treat it as a method template, not evidence.

## 2026-11-30 -- where people draw lines: human line-drawing studies (Cole et al. 2008 "Where do people draw lines?" and successors)

### Where Do People Draw Lines? (2008)
- **Topic**: human line placement; inter-artist agreement
- **Venue/link**: ACM TOG 27(3) / SIGGRAPH 2008 (Cole, Golovinskiy, Limpaecher, Stoddart Barros, Finkelstein, Funkhouser, Rusinkiewicz) -- https://pixl.cs.princeton.edu/pubs/Cole_2008_WDP/index.php ; PDF https://www.cs.princeton.edu/~funk/sig08.pdf ; dataset https://gfx.cs.princeton.edu/proj/ld3d/lineset/
- **Core idea**: Art-trained participants drew rendered 3D models freehand and then registered their drawings to the rendering, so many people's lines for the same view could be overlaid. Lines agree strongly: about 75% fall within 1 mm of another artist's line, mostly along occluding contours. Most non-contour lines fall on strong image-intensity gradients and match existing algorithms (apparent ridges, suggestive contours). About 14% are not explained by any local geometric or image property the authors tested.
- **Relevance here**: This speaks to where lines are drawn and to nulls. The protocol separates lines that are explained locally (contours, gradients) from a residual that is not, and that split can be computed for the author's manuscripts and for SD output against the same reference image or preprocessor edges. Is the author's "unexplained" fraction larger, and does SD's sit near 0 because it just traces edges? The between-artist agreement figure is a calibrated human-human ceiling. A generated-vs-author distance is only meaningful relative to that kind of within-human spread, and to the spread between two drawings by the same author of the same subject, if any exist.
- **Cost to try**: The local-explanation split is a measurement on existing drawings, but it needs a registered reference (a photo, or the conditioning input) for each drawing. The released dataset could be used to sanity-check whatever distance metric the project uses (for example, does F1@2px reproduce the ~75% within-1mm agreement?) before applying it to the author's drawings.
- **Confidence**: medium-high. It is the canonical study for this question, with real human data and a residual reported rather than hidden. But the subjects are untextured 3D objects drawn from a faint rendering, not authored illustration, so the 75%/14% figures themselves will not transfer, only the method.

### How Well Do Line Drawings Depict Shape? (2009)
- **Topic**: what lines convey -- perceived 3D shape measured with gauge figures
- **Venue/link**: ACM TOG 28(3) / SIGGRAPH 2009 (Cole, Sanik, DeCarlo, Finkelstein, Funkhouser, Rusinkiewicz, Singh) -- https://pixl.cs.princeton.edu/pubs/Cole_2009_HWD/index.php ; PDF https://www.cs.princeton.edu/~funk/cole09.pdf ; data https://lineshape.cs.princeton.edu/
- **Core idea**: Viewers oriented gauge figures (small disc-and-stick probes) at points on shaded renderings, artists' drawings, and several computer line-drawing styles of the same 3D models, about 275k settings in all. Their perceived surface normals were compared to ground truth from the models. For many shapes, line drawings conveyed shape nearly as well as shading, and some algorithmic lines matched artists' drawings. Errors were localized and could be traced to particular line properties.
- **Relevance here**: This is a direct, quantitative way to ask what a line drawing conveys to a viewer, rather than how its pixels match. Even without 3D ground truth, the same gauge task run on an author drawing and an SD drawing of the same subject would show whether they produce the same perceived shape, and how consistent viewers are with each other, with the shaded source as the reference. Disagreement localized to particular regions would point to lines that carry or lack shape information.
- **Cost to try**: A human rating study. Gauge-figure tasks are slow per probe, so a small pilot (a few drawings, a few dozen probe points, about 10 viewers) is the realistic scale. No training is needed.
- **Confidence**: medium. The method is strong and human-grounded. But it measures only perceived 3D surface orientation, which may not be what the author's manuscripts mainly convey (character, expression, style), and without ground truth only agreement can be compared, not accuracy.

### Nonaccidental Properties Underlie Human Categorization of Complex Natural Scenes (2014)
- **Topic**: which contour properties carry meaning -- junctions and curvature vs orientation and length
- **Venue/link**: Psychological Science 25(4) (Walther & Shen) -- PMC full text https://pmc.ncbi.nlm.nih.gov/articles/PMC3984348 ; related fMRI predecessor: Walther et al. PNAS 2011 "Simple line drawings suffice for functional MRI decoding of natural scene categories", https://pmc.ncbi.nlm.nih.gov/articles/PMC3111263
- **Core idea**: Artist-traced line drawings of scenes were decomposed into contour orientation, length, curvature, and junction type and angle. Classifiers built on each property were compared with human 6-way categorization *errors*, not just accuracy. Only junctions and curvature predicted human error patterns. A causal test followed: shifting contours to break junctions while keeping other statistics roughly intact lowered human accuracy significantly.
- **Relevance here**: For what lines convey and stroke statistics, it suggests the per-axis comparison should include junction statistics (T/Y/X/L counts and angle distributions) and curvature distributions, not only orientation or density. Its perturbation design is also a ready-made negative control: a line drawing with junctions disrupted but ink, orientation and length histograms kept. If an axis can't tell such a drawing from the original, it is not measuring what viewers use. Matching error patterns (confusion structure) to humans, rather than accuracy, is a good human-alignment criterion for any learned metric here.
- **Cost to try**: Junction and curvature extraction from vectorized lines is a measurement on existing drawings, and the junction-shuffling control is cheap once vectors exist. Reproducing the human side would need a categorization study, which is optional.
- **Confidence**: medium. The evidence is solid, with a causal manipulation and human data. But the task is scene categorization from simple tracings, so it shows which properties matter for gist, not for authorship or style, and whether junctions separate the author from SD is an open empirical question.
