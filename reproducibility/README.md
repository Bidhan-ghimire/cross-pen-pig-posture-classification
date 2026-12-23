# Reproducing the cross-pen comparison

Run the commands from the repository root. You can check [both tables](../README.md#results-and-discussion) with Python 3.10 or later and no extra packages. Rebuilding the images and fitting the models are separate steps.

## 1. Verify the scores

```sh
python reproducibility/compare_jet.py
python reproducibility/check_results.py --detail
```

**Table 1 · Three Jet inputs.** The first script checks the [Jet prediction counts](results/jet_counts.csv) against the [observation list](splits/observations.csv). Each row counts the four predicted postures for one method, test pen, true posture and region type. `individual` indicates a pig isolated by clustering alone. `split` indicates a shared cluster separated by watershed. These categories describe the same observations for all three methods, including the box baseline. The script reconstructs the six confusion matrices and gives each test pen equal weight. We also count the correct predictions across both pens.

**Table 2 · Repeated views.** The second script checks [prediction counts](results/group_counts.csv) against the reviewed group sizes and labels. Each results row represents one test group, training treatment and seed. The four `best_` and four `final_` columns count predictions by class. The `test_pen` column names the pen being evaluated.

**Ordinary weighted F1** averages the four posture scores in proportion to the number of observations labeled with each posture.

**Group-balanced macro F1** first adjusts the confusion matrix. For a posture with *N* test observations in *G* groups, each observation in a group of size *n* contributes *N / (G × n)*. This gives each group the same share of its posture while preserving posture totals. We then average the four F1 scores equally. This evaluation rule applies to both training treatments.

For Table 2, compute scores separately on each test pen. Average the two directions within a seed, then average the three seed means. The reported standard deviation measures variation across seeds on these same pens. All differences use unrounded scores.

## 2. Obtain the inputs

The [Gilt Posture Dataset](https://huggingface.co/datasets/anilbhujel/Gilt_posture_dataset) is credited to Bhujel et al. (2025), *A Computer Vision dataset for Gilts' daily activity monitoring and tracking*. Follow the dataset card's research-only terms for the data and derived examples. We used the [pinned depth release](https://huggingface.co/datasets/anilbhujel/Gilt_posture_dataset/tree/9707ee242e23a48ba5acf36694241e208c3c853e/data/Depth). Its PNGs store height above the floor in millimeters.

```sh
python -m pip install huggingface_hub
hf download anilbhujel/Gilt_posture_dataset --repo-type dataset --revision 9707ee242e23a48ba5acf36694241e208c3c853e --include "data/Depth/**" --local-dir gilt
```

Save the official [Ultralytics YOLO11m-cls ImageNet weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-cls.pt) as `yolo11m-cls.pt` in the repository root. The training script verifies their SHA-256 digest before loading. Model software and weights remain subject to the [Ultralytics license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).

## 3. Prepare the shared masks and environments

We used two Python 3.10.22 environments on Windows. Activate a fresh environment for each block. The separate versions reproduce the point-cloud and image-processing stages. Use the same `work` directory for both. Training requires a CUDA GPU with bfloat16 support. We used a 16 GB RTX 5080.

**Segmentation environment**

```sh
python -m pip install numpy==1.26.4 scipy==1.15.3 opencv-python-headless==4.11.0.86 open3d==0.19.0
python reproducibility/prepare.py segment gilt/data/Depth work --workers 3
```

**Rendering and training environment**

```sh
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.2.6 scipy==1.15.3 opencv-python==4.13.0.90 ultralytics==8.4.9
```

### Reproducing the three Jet inputs

For Table 1, use all 3,804 rows with `decision` equal to `keep` or `review_excluded` and the original labels. The `compare` command reuses the masks and saves three RGB arrays under `work/jet`. Allow about 8 GB for those arrays. The CPU check verifies all three pixel hashes, labels, initial model and 80 epoch orders. Run the last command only to train the six models.

```sh
python reproducibility/prepare.py compare gilt/data/Depth work --workers 3
python reproducibility/compare_jet.py --check work
python reproducibility/compare_jet.py --fit work
```

| Train → test | Train | Validation | Gap | Test | Selected epochs (box / watershed / dense) |
|---|---:|---:|---:|---:|---:|
| 1 → 2 | 1,247 | 324 | 45 | 2,188 | 10 / 23 / 37 |
| 2 → 1 | 1,691 | 421 | 76 | 1,616 | 17 / 19 / 14 |

The methods share the same annotated rectangle, aspect ratio, 480 × 480 canvas and Jet scale. For the box and sparse inputs, we resize the box heights with linear interpolation when enlarging and area interpolation when shrinking. We apply the sparse support mask after resizing. The dense method first reconstructs the individual surface on the original camera grid and then uses area interpolation at every size. Both masks use nearest-neighbor resizing. The comparison measures the combined effect of surface reconstruction, masking and resampling.

We used the equal-weight loss and optimizer described below, seed 234 and batches of 32, ending with 31 or 27. We report the checkpoint with the highest training-pen validation weighted F1. The original comparison paired four saved baseline fits with two dense fits. The reproduction command trains all six and writes `work/jet/runs/jet_counts.csv`. Check it with `python reproducibility/compare_jet.py --counts work/jet/runs/jet_counts.csv`.

### Reproducing the reviewed study

For Table 2, the following commands use only the 3,508 retained observations and their reviewed labels. This branch works independently of the Table 1 commands after segmentation.

```sh
python reproducibility/prepare.py render gilt/data/Depth work --workers 3
python reproducibility/train.py work yolo11m-cls.pt --check
```

The CPU check verifies the reconstructed pixels, labels, training coefficients, three initialized classifiers and 240 epoch orders against the experiment. The image array has shape `(3508, 480, 480, 3)` in RGB order. Its raw bytes have SHA-256 digest `a780afcc4e90ab16a92deee9b12618e0f55135398923b685db7476be9a63b73b`. Differences in geometry libraries or platform can change the reconstruction. A failed check stops the run.

## 4. Fit the reviewed models

```sh
python reproducibility/train.py work yolo11m-cls.pt
python reproducibility/check_results.py work/runs/group_counts.csv --detail
```

The script creates a new `work/runs` directory for the 12 fits and saves `best.pt` and `final.pt` for each. A run directory identifies the seed, training pen and treatment. It evaluates the opposite pens only after fixing all 12 selections. GPU kernels can vary across hardware and software versions.

| Training pen | Train | Validation | Time gap | Opposite test pen | Test observations |
|---|---:|---:|---:|---|---:|
| 1 | 1,006 | 280 | 35 | 2 | 2,187 |
| 2 | 1,691 | 420 | 76 | 1 | 1,321 |

We formed time blocks within the training pen and left a gap around validation. The closest training and validation frames were 151 seconds apart in Pen 1 and 66 seconds apart in Pen 2. Some groups appeared in both training and validation. They accounted for 88 of 280 validation observations in Pen 1 and 327 of 420 in Pen 2. When a pen served as the test pen, we included all its retained observations, even those in the time gap.

- **Pairing.** Seeds 234, 235 and 236 each initialize the four-output layer. All layers are trainable. A and B see identical batches, once per epoch, with no image augmentation. Batch size is 32, ending with 14 or 27. Both treatments run for 40 epochs.
- **Loss.** A uses mean cross-entropy. For B, give each image an initial weight of 1/√n, where *n* is the number of training images in its group. Divide that weight by the mean initial weight for its posture in the training pen. Multiply the individual losses by these coefficients and divide their sum by the actual batch size. Validation always uses ordinary weighted F1.
- **Optimization.** Fused AdamW uses weight decay of 0.0005 for multidimensional parameters. Two warm-up epochs bring the learning rate to 0.001. Cosine decay ends at 0.00001. The first block runs in float32 and later blocks use bfloat16 autocast.
- **Selection.** Maximize full-precision validation weighted F1 on the training pen, breaking ties by lower validation cross-entropy and then earlier epoch. Continue to epoch 40 in every case.

## How the cohort was built

The [manifest](splits/observations.csv) fixes the review decisions, local group assignments and split for this study. Each ID ends with the zero-based line number in the frame's original label file. We combined the release folders, removed feeding and set aside three early development frames. That left 4,120 candidate observations.

| Original posture | Candidates | Cluster alone | With watershed | After marker check |
|---|---:|---:|---:|---:|
| Lateral lying | 1,279 | 374 | 1,165 | 1,165 |
| Sternal lying | 1,705 | 643 | 1,632 | 1,632 |
| Sitting | 259 | 221 | 231 | 231 |
| Standing | 877 | 774 | 807 | 804 |
| **Total** | **4,120** | **2,012** | **3,835** | **3,832** |

A match required one unshared region within 550 mm of the estimated target and at least 0.50 intersection over union between its projected rectangle and the annotated box. Three matches belonged to another marker. We also set aside 28 neighbors in partially resolved clusters. The manifest records these screening outcomes. The preparation code reconstructs the resulting 3,804 surfaces so that neighboring claims on pixels stay fixed through later review.

[Camera parameters](splits/geometry.json) use the [related MSU camera project](https://github.com/Anil-Bhujel/viewpoint-aware-pig-posture-recognition/tree/c2852784f0cd67737e1e0d13adab9e4c3d790a69/camera_angle_estimation) and local rail alignment. These are estimates for this recording. We remove background, form 15 mm voxels and cluster with a 20 mm neighborhood. Box-centered markers separate shared clusters on a graph of neighboring voxels. On the camera grid, interpolation is limited to triangles with edges at most 8 pixels and 40 mm. We preserve observed heights, remove conflicting assignments, resize inside the annotated box with the original aspect ratio and apply Jet over 0–2,000 mm with black padding.

We grouped repeated observations by estimated track and posture using time, overlap, position, height and appearance across nearby views. The released groups are fixed study annotations. An animal may appear in more than one group. Readers can reproduce the comparison without rerunning tracking or making new review judgments.

Earlier model disagreements prompted visual review in both pens. We excluded one uncertain observation (G232) and 295 boundary-truncated observations (G030), combined G254 and G257 under G257, and corrected one sternal label to lateral lying (`p1c1_20250108_085159_00`, now in G031). These decisions make the evaluation exploratory. A fresh recording would be needed for an independent test.
