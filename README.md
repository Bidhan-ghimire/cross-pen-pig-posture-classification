# Weighting Repeated Views for Cross-Pen Pig Posture Classification

![A 3D watershed splits a shared cluster into two pigs. Their individual Jet images show sternal and lateral lying.](figures/figure-1-segmentation.svg)

*Figure 1. Two pigs lying together in Pen 2 form one cluster. We used their annotated box centers to separate the visible surfaces and create one input per pig. The labels shown are the reviewed postures. The points and crops come from the [Gilt Posture Dataset](https://huggingface.co/datasets/anilbhujel/Gilt_posture_dataset).*

A camera can record hundreds of views of a pig resting in the same position. In Pen 2, **458 of 599 lateral-lying observations** belonged to one estimated group. We asked whether reducing the training weight of repeated views would help a classifier recognize posture in another pen.

## Materials and Methods

We used height maps and annotated pig locations from [Bhujel et al. (2025)](https://huggingface.co/datasets/anilbhujel/Gilt_posture_dataset). We classified each annotated pig as lying on its side, lying on its chest, sitting or standing.

Drawing on the point-cloud method of [Paudel et al.](https://www.sciencedirect.com/science/article/pii/S2772375525007762), we removed background and clustered nearby points. A marker-controlled 3D watershed separated pigs that shared a cluster. The share of annotations with a unique matching region rose from **48.8% to 93.1%** across 4,120 candidates. We used box overlap to measure coverage. Independent mask annotations were unavailable to assess boundary accuracy.

After [screening and visual review](reproducibility/README.md#how-the-cohort-was-built), **3,508 observations** remained across 992 frames. We filled small gaps in each visible surface and applied the Jet color map to heights from 0 to 2,000 mm. We combined repeated views of the same posture on each local track into 283 estimated groups. One pig can appear on several tracks.

![The largest group accounts for 76.7% of training weight with equal weights and 52.9% with inverse square-root weights.](figures/figure-2-weighting.svg)

*Figure 2. The Pen 2 training split contained 434 lateral-lying crops. Group G205 supplied 333 of them. Reducing its share of the training weight from 76.7% to 52.9% gave the other three groups more influence.*

**Treatment A** gave every crop equal weight. **Treatment B** weighted each crop in proportion to 1/√n, where *n* is its group’s training count. We normalized the weights to preserve the total weight of each posture.

We fine-tuned YOLO11m-cls for 40 epochs on Pen 1 and tested on Pen 2, then reversed the roles. For each of three seeds, A and B started from identical weights and saw the same batches. We compared epoch 40 with the checkpoint that achieved the highest validation weighted F1 in the training pen.

## Results and Discussion

**The effect of weighting reversed with the test pen.** B scored higher when testing on Pen 2 and A scored higher when testing on Pen 1. This held for group-balanced macro F1 across all three seeds and both checkpoint rules.

![Twelve paired effects. B leads by 9.17 and 6.66 points on Pen 2. A leads by 5.07 and 8.01 points on Pen 1.](figures/figure-3-transfer.svg)

*Figure 3. Each symbol compares B with A for one seed on the same opposite-pen images. Group-balanced macro F1 gives each group the same total weight within its posture, preserves each posture’s support and then averages the four posture F1 scores.*

**Table 1.** Opposite-pen F1 scores (%) averaged equally across the two directions and three seeds. Weighted F1 uses the observed crop counts.

| Checkpoint | Training weights | Weighted F1 | Macro F1 | Group-balanced macro F1 |
|---|---|---:|---:|---:|
| Epoch 40 | A · Equal | 48.63 | 44.77 | 39.29 |
| Epoch 40 | B · 1/√n | 53.44 | 48.50 | 41.34 |
| Validation-selected | A · Equal | 50.37 | 46.36 | 41.91 |
| Validation-selected | B · 1/√n | 50.69 | 46.24 | 41.23 |

Selecting the best validation checkpoint improved opposite-pen weighted F1 in **5 of 12 fits**. It narrowed B’s average advantage on this metric from 4.80 to 0.33 percentage points, calculated before rounding.

## Conclusion

Downweighting repeated views helped in one direction and hurt in the other. The near tie in average weighted F1 after checkpoint selection hides that difference. This study covers two pens on one day. Some estimated groups spanned training and validation, and earlier model disagreements informed the label review. These exploratory findings need confirmation on independent recordings.

## Reproducibility

The [reproducibility guide](reproducibility/README.md) explains how to check Table 1 using Python alone, rebuild the crops and repeat the 12 fits. The [group counts](reproducibility/results/group_counts.csv) let readers reconstruct every reported F1 score.
