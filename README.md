# Cross-Pen Pig Posture Classification from Depth Images

A depth camera can record hundreds of views of a resting pig and still capture only a fraction of its surface in each frame. We tested whether filling gaps in the surface and reducing the weight of repeated observations improved posture classification across pens.

![A 3D watershed splits a shared cluster into two pigs. Their individual Jet images show sternal and lateral lying.](figures/figure-1-segmentation.svg)

*Figure 1a. Two pigs lying together in Pen 2 form one cluster. Their annotated box centers guide the separation. The points and crops come from the [Gilt Posture Dataset](https://huggingface.co/datasets/anilbhujel/Gilt_posture_dataset).*

## Materials and Methods

We used height maps and annotated pig locations from [Bhujel et al. (2025)](https://huggingface.co/datasets/anilbhujel/Gilt_posture_dataset). The four postures were lateral lying, sternal lying, sitting and standing. We fine-tuned YOLO11m-cls for 40 epochs on Pen 1 and tested on Pen 2, then reversed the roles.

Drawing on the point-cloud method of [Paudel et al.](https://www.sciencedirect.com/science/article/pii/S2772375525007762), we removed background and clustered nearby points. A marker-controlled 3D watershed separated pigs sharing a cluster. The share of 4,120 annotations with a unique matching region rose from **48.8% to 93.1%**. Box overlap measures coverage. Independent masks were unavailable to assess boundary accuracy.

### Three Jet inputs on 3,804 observations

![The same lateral-lying pig shown as a bounding-box crop, sparse measured points and a dense reconstructed surface.](figures/figure-1b-jet-inputs.svg)

*Figure 1b. Three 480 × 480 inputs for the lateral-lying pig in Figure 1a. All use the same box and a 0–2,000 mm Jet scale. The center image shows the measured points before interpolation.*

**Bounding-box Jet** retains the full rectangle. **Watershed Jet** masks it to the pig’s measured points. **Dense watershed Jet** fills small gaps between nearby points on the same pig before resizing and applying Jet. The methods also differ in [how they resize heights](reproducibility/README.md#reproducing-the-three-jet-inputs).

All three methods used the same observations, original labels, pen splits, initialization and batch order. We used seed 234, gave each crop equal weight and selected each checkpoint by the highest validation weighted F1 in the training pen.

### Weighting repeated views on 3,508 observations

After [visual review](reproducibility/README.md#how-the-cohort-was-built), we used dense watershed Jet for a separate study. We formed 283 groups by pairing each estimated track with a posture. One pig can appear on several tracks. In Pen 2, one group accounted for 458 of 599 lateral-lying observations.

![The largest group accounts for 76.7% of training weight with equal weights and 52.9% with inverse square-root weights.](figures/figure-2-weighting.svg)

*Figure 2. Group G205 supplied 333 of the 434 lateral-lying crops in the Pen 2 training split. Reducing its share of the training weight gave the other three groups more influence.*

**A** gave every crop equal weight. **B** weighted each crop in proportion to 1/√n, where *n* is its group’s training count. We preserved the total weight of each posture. For each of three seeds, A and B started from identical weights and saw the same batches. We compared epoch 40 with the validation-selected checkpoint.

## Results and Discussion

### Does surface reconstruction help?

**Dense watershed Jet scored highest in both directions.** Its mean weighted F1 improved by **9.82 percentage points** over sparse watershed Jet and **15.17 points** over bounding-box Jet. Most of the gain over boxes came from testing on Pen 1.

**Table 1.** Matched comparison on 3,804 observations. Arrows indicate training pen → test pen. Both means give the two test pens equal weight.

| Input | Weighted F1, 1 → 2 | Weighted F1, 2 → 1 | Mean weighted F1 | Mean macro F1 |
|---|---:|---:|---:|---:|
| Bounding-box Jet | 53.04% | 38.57% | 45.81% | 41.76% |
| Watershed Jet | 42.31% | 59.99% | 51.15% | 41.98% |
| **Dense watershed Jet** | **53.65%** | **68.30%** | **60.97%** | **50.60%** |

Across both pens, dense Jet made 382 more correct classifications than sparse Jet. Of that net gain, 329 came from pigs that had shared a cluster. Sitting remained difficult, with a mean F1 of 6.10% for dense Jet.

### Does downweighting repeated views help?

**The effect reversed with the test pen.** B scored higher on Pen 2 and A scored higher on Pen 1. This held for group-balanced macro F1 across all three seeds and both checkpoint rules.

![Twelve paired effects. B leads by 9.17 and 6.66 points on Pen 2. A leads by 5.07 and 8.01 points on Pen 1.](figures/figure-3-transfer.svg)

*Figure 3. Each symbol compares B with A for one seed. Group-balanced macro F1 gives groups equal weight within each posture, preserves posture totals and then averages the four F1 scores.*

**Table 2.** Opposite-pen F1 scores (%) on 3,508 reviewed observations, averaged equally across directions and seeds. The sample list, labels and seed count differ from Table 1.

| Checkpoint | Training weights | Weighted F1 | Macro F1 | Group-balanced macro F1 |
|---|---|---:|---:|---:|
| Epoch 40 | A · Equal | 48.63 | 44.77 | 39.29 |
| Epoch 40 | B · 1/√n | 53.44 | 48.50 | 41.34 |
| Validation-selected | A · Equal | 50.37 | 46.36 | 41.91 |
| Validation-selected | B · 1/√n | 50.69 | 46.24 | 41.23 |

Selecting by validation improved opposite-pen weighted F1 in **5 of 12 fits**. It narrowed B’s mean advantage from 4.80 to 0.33 percentage points. All differences use unrounded scores.

## Conclusion

Dense watershed Jet improved transfer in both directions in the single-seed comparison. The effect of downweighting repeated views depended on the test pen. This study covers two pens on one day. Some estimated groups spanned training and validation, and earlier model disagreements informed the label review. These findings need confirmation on independent recordings.

## Reproducibility

The [reproducibility guide](reproducibility/README.md) explains how to verify both tables with Python alone, rebuild the inputs and repeat the fits. We provide the [Jet comparison counts](reproducibility/results/jet_counts.csv) and [reviewed group counts](reproducibility/results/group_counts.csv).
