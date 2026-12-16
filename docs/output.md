# Documentations for the output structure

Everything UTOPIA writes goes into one folder, the `workspace` named in `config.yaml`. In this documentation, we call it `UTOPIA_output`, as the demo datasets do. Here we describe every file in that folder. 

Contents:

1. [Overview of the output folder](#1-overview-of-the-output-folder)
2. [Terms and conventions](#2-terms-and-conventions)
3. [Files of the built-in model](#3-files-of-the-built-in-model)
4. [Files of an external model](#4-files-of-an-external-model)
5. [Reading the results in Python](#5-reading-the-results-in-python)

If you only want the final results, read [Section 3.6](#36-results) (the `results/` folder) and [Section 5](#5-reading-the-results-in-python). The other folders contain intermediate data that UTOPIA reuses when you run it again.

## 1. Overview of the output folder

### 1.1 Built-in model

```
UTOPIA_output/
├── config.yaml                                 # copy of the configuration file of the last run
├── preprocess.json                             # resolution and sample order used by the run
├── samples/<sample>/
│   ├── he.png                                  # rescaled H&E image
│   ├── tissue_mask.png                         # tissue mask
│   ├── geometry.npz                            # tissue mask, ROIs, and measured superpixels
│   ├── features_<extractor>.npy                # H&E features 
│   ├── features_<extractor>.json               # how the features were made
│   ├── clusters_<extractor>.npz                # histology cluster labels
│   └── clusters_<extractor>_k{n}_scale{s}.png  # figure for the histology clusters
├── models/clustering/
│   └── <extractor>_scale{s}_k{n}.pkl           # fitted PCA and KMeans
├── calibration/default_model/
│   ├── folds.npz                               # folds the calibration ROIs were cut into
│   └── <modality>/                             # one-fold-held-out predictions and measurements in the calibration ROIs
│       ├── pred.npy
│       ├── truth.npy                           # ground-truth for genes
│       ├── truth_labels.npy                    # ground-truth for cell types
│       ├── positions.npy
│       ├── sample_index.npy
│       ├── evaluable.npy
│       └── meta.json
├── predictions/default_model/
│   └── <modality>/                             # predictions for the test area, same files as above
├── results/default_model/
│   ├── run_meta.json                           # settings, targets and inputs of the results
│   └── <sample>/
│       ├── units_<modality>_scale{s}.npz       # position and histology cluster of every unit
│       └── <target>/
│           ├── prediction_scale{s}.npy         # predicted value
│           ├── calib_truth_scale{s}.npy        # measured value in the ROIs
│           └── <method>/                       # UTOPIA by default
│               ├── prediction_scale{s}.png             # figure for predictions
│               └── null_<null>/
│                   ├── result.npz                      # p-values and confidence
│                   └── confidence_k{n}_scale{s}.png    # figure for UTOPIA's confidence
└── visualization/default_model/<sample>/<target>.html  # interactive page from `utopia view`
```

`<modality>` can be `gene` or `cell_type`. A few more files appear if you set `benchmark: true` or use the methods `mc_dropout`, `ensemble` and `resampling` in `config.yaml`. They are described in sections [3.6](#36-results) and [3.8](#38-other_uq-optional).

### 1.2 External model

```
UTOPIA_output/
├── config.yaml
├── samples/<sample>/
│   ├── tissue_mask.png                     # tissue mask 
│   ├── tissue_mask.json                    # how the tissue mask was made
│   ├── features_uni_spot.npy               # H&E feature of every spot
│   ├── features_uni_spot.json              # how the features were made
│   ├── clusters_uni_spot.npz               # histology cluster label of every spot
│   └── clusters_uni_spot_k{n}.png          # figure for the histology clusters
├── models/clustering/uni_spot_scale1_k{n}.pkl
├── calibration/<model>/gene/               # the calibration slides
│   ├── pred.npy  truth.npy  positions.npy  sample_index.npy  radius.npy
│   ├── clusters_k{n}.npy
│   └── meta.json
├── predictions/<model>/gene/               # the test slides, same files as above
├── results/<model>/                        # same layout as the built-in model
└── visualization/<model>/<sample>/<target>.html
```

`<model>` is the `model` name in `config.yaml`.

### 1.3 Which command writes which folder

`utopia run` runs the stages below in order. `utopia run config.yaml --stage <stage>` runs only the stage `<stage>`.

| Stage | Mode | Writes |
|---|---|---|
| `preprocess` | built-in | `preprocess.json`, and `he.png`, `tissue_mask.png`, `geometry.npz` of every sample |
| `import` | external | `calibration/`, `predictions/`, and `tissue_mask.png`, `tissue_mask.json` of every sample |
| `features` | both | `features_*.npy` and `features_*.json` of every sample |
| `cluster` | both | `clusters_*.npz`, `clusters_*.png`, `models/clustering/`. With an external model, also `clusters_k{n}.npy` in `calibration/` and `predictions/` |
| `calibrate` | built-in | `calibration/` and `predictions/` |
| `sample` | built-in | `other_UQ/`, only with the methods `mc_dropout`, `ensemble` or `resampling` |
| `infer` | both | `results/` |

`utopia view` is a separate command to output interactive html webpages. It only reads `results/` and writes output in `visualization/`.

## 2. Terms and conventions

| Term | Meaning |
|---|---|
| superpixel | The smallest unit UTOPIA predicts at. Its size is defined by `superpixel_size` in `config.yaml`, 8 um by default. |
| lattice | The grid of superpixels of one sample, with `R` rows and `C` columns. Superpixel `(row, col)` is counted down and right from the top-left corner of the H&E image, starting at 0. |
| scale `{s}` | Scale `s` aggregates `s × s` superpixels into one unit. For example, with 8 um superpixels, scale 1 is 8 um, scale 2 is 16 um and scale 4 is 32 um. |
| spot | The unit of an external model, for example one Visium spot. |
| `<extractor>` | Name of the feature extractor. `uni_catch` for `features.method: fast`, `uni_slow` for `slow`, `uni_very_slow` for `very_slow`. `_harmony` is added when Harmony is on. For example `uni_catch_harmony` means that the feature extractor is CATCH with Harmony to remove the batch effects on H&E images. The cluster files use features in `clustering.source` instead when you set it. |
| `<target>` | Name of one target in `targets.yaml`. It can be either the gene, meta-gene, the cell type, or the meta cell type. |
| `<null>` | The `null_number` the target is tested against, for example `null_0.05`. |
| `<method>` | One of `inference.methods` in `config.yaml`. By default, it is `UTOPIA`. |

Additional notes:

- **Coordinates are `(row, col)`.** All positions in the output folder are in superpixels on the lattice, not in pixels of your H&E image. 
- **Row order is top to bottom, then left to right.** 
- **`.npy` files** hold one NumPy array. **`.npz` files** hold several named arrays. **`.json` files** are plain text.
- `calibration/` and `predictions/` folders hold large `(channels, units)` arrays, one row per gene or cell type and one column per unit. If you need to read it, open it with `numpy.load(path, mmap_mode="r")` and read only the rows you need.

## 3. Files of the built-in model

### 3.1 Top level

#### **config.yaml**
---
A copy of the configuration file `config.yaml` you passed to `utopia run`. It is copied again at the start of every run. Therefore it always shows the settings of the last run. The paths inside it (`targets`, `samples`) are still relative to the folder of your original `config.yaml`.

#### **preprocess.json**
---
A json file written in the `preprocess` stage. It contains the resolution of every H&E image and the order of the samples. Here're the keys in this file. 

| Key | Meaning |
|---|---|
| **pixel_size_raw** | Microns per pixel of each sample's H&E image. |
| **pixel_size** | Microns per pixel of the rescaled `he.png`, equal to `superpixel_size / 16`. |
| **superpixel** | Size of one superpixel in pixels of `he.png`. It is always 16. |
| **superpixel_size** | Size of one superpixel in microns. |
| **coordinate_type** | The coordinates your inputs were read in, `raw_pixel` or `superpixel`. |
| **samples** | Sample names in the order of `config.yaml`. The position of a name in this list is the sample's index in `sample_index.npy`. |

### 3.2 `samples/<sample>/`

Each `<sample>` folder contains the data for one sample.

#### **he.png**
---
The H&E image of the sample in png format, rescaled to `superpixel_size / 16` microns per pixel. White padding is added on the bottom and right edges until both sides are multiples of 224 pixels for convenience of feature extraction. 

#### **tissue\_mask.png**
---
The tissue mask from HistoSweep in png format and the color space is grey (0-255). Its size is `R × C` in superpixels, which is exactly the size of `he.png` divided by 16. A pixel is 255 where the superpixel is tissue and 0 where it is background. 

#### **geometry.npz**
---
The spatial layout of the sample on the lattice. Later stages read the tissue mask and the ROIs from this file. Here're the keys in this .npz file.

| Key | Shape and type | Meaning |
|---|---|---|
| **name** | text | Sample name. |
| **lattice_shape** | `(2,)` **int32** | `(R, C)`, the number of rows and columns of superpixels. |
| **tissue_mask** | `(R, C)` **bool** | `True` where the superpixel is tissue. |
| **roi_boxes** | `(n_rois, 4)` **int32** | Locations of the ROIs. One ROI per row as `(row_start, col_start, row_stop, col_stop)` in superpixels. The stop row and column are not part of the ROI. |
| **roi_roles** | `(n_rois,)` text | Indicates whether the ROIs are used for training the model or calibrating the models. The roles of each ROI joined by `;`. For example `train;calib` means that the ROI is used for both training and calibrating. |
| **measured_gene** | `(R, C)` **bool** | Indicates whether the superpixel has measured transcripts or not. `True` for the superpixels listed in `genes/positions.npy`. |
| **measured_cell_type** | `(R, C)` **bool** | Indicates whether the superpixel has annotations for cell types or not. `True` for the superpixels listed in `cell_types/positions.npy`.  |

#### **features\_\<extractor\>.npy**
---
The H&E features as an `(N, D)` float16 array. With `fast` and `slow` feature extraction methods, `N` is the number of tissue superpixels, in the order of `numpy.argwhere(tissue_mask)`. With `very_slow` feature extraction method, `N` is the number of superpixels, i.e. N = R × C. `D` is `2 × features.pca`, 200 by default. The first half is the global feature and the second half is the local feature. 

#### **features\_\<extractor\>.json**
---
A json file recording how the features was extracted. It contains the extractor name and method, the encoder, whether Harmony was applied, the PCA size, the array shape, and the row order. The remaining keys (`patch`, `stride`, `token`, `windows`, `n_windows`) describe the image windows that were passed through UNI.

#### **clusters\_\<extractor\>.npz**
---
The histology cluster labels of the sample. The key `k{n}_scale{s}` indicates the cluster number `{n}` and the scale `{s}`. Each array is a uint8 2d numpy array with one pixel per unit at that scale of shape `(ceil(R / s), ceil(C / s))`. A value from **0** to **n - 1** is the cluster label and 255 means that the unit has no tissue. 

#### **clusters\_\<extractor\>\_k{n}\_scale{s}.png**
---
A figure of the histology clustering above. Each cluster has its own color and units without tissue are white. Users can use it to visually check  whether the histology clustering follow the tissue structure.

### 3.3 `models/clustering/`

#### **\<extractor\>\_scale{s}\_k{n}.pkl**
---
The fitted clustering model saved in pickle file. It is a dictionary with two keys. The key `pca` is the scikit-learn PCA that reduces the features to `clustering.pca_dim` dimensions. The key `kmeans` is the scikit-learn KMeans. 

### 3.4 `calibration/`

The folder `calibration/default_model/` contains the output of the prediction model inside the ROIs with the `calib` role and the measurements of the same superpixels. UTOPIA compares the two to learn how large the prediction error is within each histology cluster. Except `folds.npz`, the files are in one subfolder per modality, `calibration/default_model/gene/` or `calibration/default_model/cell_type/`. 

#### **folds.npz**
---
The folds used to make one-fold-held-out predictions inside the calibration ROIs. This file is in **calibration/default_model/**. For the i-th ROI of a sample, there are two `(n_folds, 4)` int32 arrays: `<sample>_roi{i}_fold` and `<sample>_roi{i}_centre`. Each row is a box `(row_start, col_start, row_stop, col_stop)` in superpixels. For each fold, a model is trained without the superpixels of the `fold` box and then predicts the `centre` box. The center is the fold box without a margin of `calibration.safe_boundary` superpixels.

#### **pred.npy**
---
The held-out predictions is in this `(T, N)` float16 array, with one row per gene or cell type and one column per superpixel. Each value is the prediction by a model that did not see that superpixel during training (see `folds.npz`). For genes, the values are on the normalized scale where 1 is the gene's upper threshold in `meta.json` below. For cell types, the values are probabilities and each column sums to 1.

#### **truth.npy** (for genes)
---
The measured (ground-truth) counts in a `(T, N)` uint16 array, with the same rows and columns as `pred.npy`. The values are the raw counts of the `expression.npy` in the input. A tissue superpixel that `genes/positions.npy` does not list has zero count.

#### **truth\_labels.npy** (for cell types)
---
The annotated cell type of every superpixel as an `(N,)` int16 array. A value is the index of the cell type in `channels` of `meta.json`, and -1 means that the superpixel has no annotation.

#### **positions.npy**
---
An `(N, 2)` int32 array with the `(row, col)` of every superpixel on the lattice of its sample. Row `i` of this file is column `i` of `pred.npy`.

#### **sample\_index.npy**
---
An `(N,)` int16 array that tells which sample every superpixel belongs to. The value is the index of the sample in the `samples` list of `meta.json`.

#### **evaluable.npy**
---
This file tells UTOPIA which superpixel should be used in the calibration process. It is an `(N,)` bool array that is `True` where a measurement exists for the superpixel. 
It is `True` everywhere for gene predictions, because we assume that tissue superpixels having no measured transcripts have zero count. 
For cell types it is `True` only at the annotated superpixels, and therefore only those are used for calibration. The reason is that unlike genes, we could not assume what cell types those tissue superpixels without annotations are. 

#### **meta.json**
---
A json file contains the meta-data for samples.

| Key | Meaning |
|---|---|
| **channels** | The gene or cell type names, in the row order of `pred.npy` and `truth.npy`. |
| **samples** | Sample names, in the order used by `sample_index.npy`. |
| **thresholds** | **Genes only**: `{gene: [lower, upper]}`. `lower` is 0 and `upper` is the 99.99th percentile of the gene's counts in the training ROIs. Counts were normalized by being devided by `upper` to train the model. |

### 3.5 `predictions/`

The folder `predictions/default_model/` contains the output of the prediction model for the test area at scale 1. The test area is every tissue superpixel outside all ROIs. The test area of a sample without ROIs is the whole slide image. The files are in one subfolder per modality, `predictions/default_model/gene/` or `predictions/default_model/cell_type/`, in the same format as in `calibration/`. 

#### **pred.npy**
---
The predictions for the test area as a `(T, N)` float16 array, with one row per gene or cell type and one column per superpixel. The values are the predictions by the model trained on all ROIs with the `train` role. The rows are in the same order and on the same scale as in `calibration/`.

#### **truth.npy** (for genes, only with `benchmark: true`)
---
The measured counts of the test area as a `(T, N)` uint16 array, with the same rows and columns as `pred.npy`. It exists only when you set `benchmark: true` in `config.yaml`. In standard settings, this file does not exist because users won't have the ST measurements on the test area.

#### **truth\_labels.npy** (for cell types, only with `benchmark: true`)
---
The annotated cell type of every test superpixel as an `(N,)` int16 array. Again it exists only in the benchmark mode where you provide the ST measurements on the test area.

#### **positions.npy**
---
An `(N, 2)` int32 array with the `(row, col)` of every test superpixel on the lattice of its sample. 

#### **sample\_index.npy**
---
An `(N,)` int16 array that tells which sample every test superpixel belongs to. The value is the index of the sample in the `samples` list of `meta.json`.

#### **evaluable.npy** 
---
Indicates which test superpixels to be considered in the benchmark. It is an `(N,)` bool array. By default, it is True for all test superpixels in the gene modality and only at the annotated superpixels for cell types. It is only used with `benchmark: true`.

#### **meta.json**
---
A json file with the same three keys as `calibration/default_model/<modality>/meta.json`. The channels and the thresholds are the same as in the calibration folder.

### 3.6 `results/`

The output in the `infer` stage. There is one subfolder per sample that has a test area, and inside it one subfolder per target. The stage `infer` only reads folders `calibration/` and `predictions/`. Therefore after you change `targets.yaml` or the `inference` section in `config.yaml`, you can run `utopia run config.yaml --stage infer` alone, without running all the stages.

All figures are skipped with `inference.visualize: false` in `config.yaml`. The `.npy` and `.npz` files are always written.

#### **run\_meta.json**
---
A json file indicating the set-up of UTOPIA. 

| Key | Meaning |
|---|---|
| **model, mode** | The model name and the mode `builtin` or `external`. |
| **methods, bh_scope, min_calib_units** | The settings of the `inference` section in `config.yaml` that were used. |
| **scales, cluster_labels, samples** | The scales, the cluster labels (for example `k15`) and the sample names of the run. |
| **confidence_scale** | `p_min` and `p_max`, the adjusted p-values shown as confidence 1 and 0. |
| **targets** | For every target, its `modality`, its member `channels` and the `nulls` it was tested against. |
| **display_divisor, display_range** | Numbers used only to color the figures. `display_range` is filled for external models. |
| **stores** | Path, size and SHA-256 of the `pred.npy` files UTOPIA results were computed from. |
| **draw_stores** | The files in `other_UQ/` that were used, if any. |
| **off_tissue_truth** | Number of measured superpixels outside the tissue mask whose counts were added to the measured value of a unit above scale 1. |
| **batch_effect** | Internal settings of the UTOPIA test at each scale. |

#### **\<sample\>/units\_\<modality\>\_scale{s}.npz**
---
The description of the units of one sample at one scale. 

| Key | Shape and type | Meaning |
|---|---|---|
| **positions** | `(n_units, 2)` **int32** | location in `(row, col)` of every test unit on the lattice at scale `s`. |
| **calib_positions** | `(n_calib, 2)` **int32** | location in `(row, col)` of the units inside the calibration ROIs of this sample on the same lattice. |
| **canvas_shape** | `(2,)` **int32** | Rows and columns of the lattice at scale `s`. This is the size of the figures. |
| **clusters_k{n}** | `(n_units,)` **int16** | Histology cluster label of every test unit. |
| **evaluable** | `(n_units,)` **bool** | `True` when we consider the test unit in the benchmark. It only matters with `benchmark: true`. |
| **row_index** | `(n_units,)` **int64** | At scale 1, the column of the unit in `predictions/default_model/<modality>/pred.npy`. It is -1 above scale 1, where a unit sums several columns. |
| **radius, square** | **number**, **bool** | Size and shape a unit is drawn with. They are 0 and `False` for the built-in model, which draws each unit as one pixel. For external model, they indicate the geometry of a prediction spot. For example, a Visium spot is a circle with diameter 55 um. |

#### **\<sample\>/\<target\>/prediction\_scale{s}.npy**
---
The predicted value of the target for every test unit, as an `(n_units,)` float32 array. For a gene target, UTOPIA sums the predicted counts of the member genes over the tissue superpixels of the unit. It then divides the sum by the 99.99th percentile of the measured values of the calibration units at the same scale. A value of 1 is therefore a very high expression, and `null_number` in `targets.yaml` is on this same scale. For a cell type target, the value is the summed probability of the member cell types and is not rescaled, so it lies between 0 and `s × s`.

#### **\<sample\>/\<target\>/calib\_truth\_scale{s}.npy**
---
The measured value of the target for every unit inside the calibration ROIs of this sample, as an `(n_calib,)` float32 array. For a gene target, it is on the same scale as the prediction file. For a cell type target it counts the superpixels of the unit whose annotated cell type is a member of the target. The file is missing for a sample without calibration ROIs.

#### **\<sample\>/\<target\>/truth\_scale{s}.npy** (only with `benchmark: true`)
---
The measured value of the target for every test unit, as an `(n_units,)` float32 array. This file exists only when benchmark is on and users provide the ST measurements for the test unit.

#### **\<sample\>/\<target\>/\<method\>/prediction\_scale{s}.png**
---
A figure of the prediction in a png file. Each pixel of the figure is one unit in scale `{s}`. Test units are colored by their predicted value with the `turbo` color map, from dark blue (0) to red (1 or more). The units inside the calibration ROIs are colored by their measured value with the same color map. Units without tissue are white. The values of a cell type target are first divided by the target's `display_divisor` in `run_meta.json`, so that the colors cover the same range at every scale.

#### **\<sample\>/\<target\>/\<method\>/null\_\<null\>/result.npz**
---
The p-values and the confidence scores of one target, one method and one null value, for all scales and all cluster counts. Each array is `(n_units,)` **float32**. With the `UTOPIA` method the arrays are named `<name>_k{n}_scale{s}`, for example `confidence_k15_scale2`. With the other UQ methods they are named `<name>_scale{s}`.

| Array | Meaning |
|---|---|
| **pvals** | The p-value of every unit for the null hypothesis "the true value is at or below `null_number`". A small p-value means that the unit is confidently above the null value. |
| **pvals_adj** | The p-values after the Benjamini–Hochberg correction, within the groups named by `inference.bh_scope`. Selecting the units with `pvals_adj <= 0.1` controls the false discovery rate at 10 %. |
| **confidence** | The confidence score between 0 and 1 that the figures show. It is `pvals_adj` on a logarithmic scale: 1 at `inference.p_min` or below, 0 at `inference.p_max` or above. |
| **level** | **For conformal_marginal only**: the fraction of calibration units whose absolute prediction error is at most `prediction - null_number`. It is 0 when the prediction is not above the null value, and `pvals` is `1 - level`. |
| **std, lower, upper** | **For mc_dropout, ensemble and resampling only**: the standard deviation over the draws, and the two ends of the prediction interval at `sampling.coverage`. |
| **fdr, fdp, n_discoveries** | **Only with `benchmark: true`**: `fdr` is the list of 99 target levels from 0.01 to 0.99. `n_discoveries` is the number of units with `pvals_adj` at or below the set FDR level. `fdp` is the false discovery proportion at each level. |


#### **\<sample\>/\<target\>/\<method\>/null\_\<null\>/confidence\_k{n}\_scale{s}.png**
---
A figure of the UTOPIA confidence in an png file. Each pixel is one unit at scale `{s}`. Test units are colored by their confidence score with the `hot` color map. The units inside the calibration ROIs are colored by their measured value with the `turbo` color map. Units without tissue are grey. 

#### **\<sample\>/\<target\>/\<method\>/null\_\<null\>/fdp\_curve\_k{n}\_scale{s}.png** (only with `benchmark: true`)
---
A plot of the realised false discovery proportion (`fdp`) against the target false discovery rate (`fdr`), with the diagonal as a dashed red line. With more than one test sample, the same curve over all test samples together is written to `results/default_model/_pooled/<target>/<method>/null_<null>/`.

#### **\<sample\>/\<target\>/\<method\>/prediction\_scale{s}.npy** (for `mc_dropout`, `ensemble` and `resampling` only)
---
The prediction of the method itself, which is the mean over its `sampling.n_draws` draws, as an `(n_units,)` **float32** array. The prediction figure in the same folder is built upon this array.

### 3.7 `visualization/`

#### **default\_model/\<sample\>/\<target\>.html**
---
The interactive page is per one target and one sample. Users need to run `utopia view UTOPIA_output` in shell to generate the interactive webpage. The page is a single self-contained HTML file that contains visualization of prediction and confidence. Therefore it opens in a browser in any system without the need of installing UTOPIA. You can thus share the results with anyone. 

### 3.8 `other_UQ/` (optional)

This folder exists only when `inference.methods` includes mc_dropout, ensemble or resampling. 

#### **default\_model/\<modality\>/models/\<bundle\>.pt**
---
The trained prediction models the three methods draw from. Use 'torch.load' to read these .pt file. `full.pt` contains the single model that `mc_dropout` runs with dropout layer activated, `ensemble.pt` contains `sampling.n_draws` models trained with different seeds, and `resampling.pt` contains `sampling.n_draws` models trained on bootstrap resamples. Each file is a dictionary with the model weights (`state_dicts`), the `seeds`, the `channels` the models predict, and the model sizes (`input_dim`, `output_dim`, `dropout`).

#### **default\_model/\<modality\>/\<method\>/pred.npy**
---
The draws of one method as a `(targets, K, N)` float16 array. Here `K = sampling.n_draws` is the number of draws, and `N` is the number of test superpixels. 

#### **default\_model/\<modality\>/\<method\>/meta.json**
---
A json file with `channels`, the target names in the row order of `pred.npy`, and `draw_signature`, the settings and input files the draws were made from. UTOPIA compares this record on the next run and reuses the draws when nothing has changed.

## 4. Files of an external model

With `mode: external` UTOPIA does not train or predict, and the unit is one spot of the data users provided. This section lists the files that differ from section 3. The files `he.png`, `geometry.npz`, `preprocess.json` and `calibration/<model>/folds.npz` are not written.

**How we visualize the results** The spots of an external model do not lie on a lattice of superpixels. The geometry of spots are also not squares but circles. Therefore UTOPIA set the position of each spot as the center superpixel of the spot. Then UTOPIA draws the spot in superpixels that are `superpixel_size` microns wide, 4 um by default in external model mode. Therefore, a Visium spot of diameter 55 um can be approximated by a polygon made of superpixels. If users want to have a high resolution visulization, users can set `superpixel_size` to 2 or even smaller values.

### 4.1 `samples/<sample>/`

One folder per sample, with its tissue mask, the features of its spots and their histology clusters. 

#### **tissue\_mask.png**
---
The tissue mask from HistoSweep in a grey png file (0-255) in superpixels.

#### **tissue\_mask.json**
---
A json record of the H&E file and the `tissue_mask` settings the mask was made from (`made_from`), the size of the H&E image in pixels (`image_shape`), the size of the superpixel lattice (`grid_shape`) and the fraction of tissue cells (`tissue_fraction`). When you run `import` again with the same image and settings, UTOPIA reuses the mask.

#### **features\_uni\_spot.npy**
---
The UNI feature of every spot in an `(N, 1024)` float16 array. Each spot is cropped from the H&E image as the square around its `spot.radius` or `spot.width`, resized to 224 × 224 pixels and passed to UNI.

#### **features\_uni\_spot.json**
---
A json file of how the feature file was made: the encoder, the array shape (`n_units`, `dim`), the row order, the spot shape, the crop width in microns and in H&E pixels, the `pixel_size_raw` used and the path of the H&E image.

#### **clusters\_uni\_spot.npz**
---
The histology cluster of every spot. There is one `(N,)` int16 array per cluster count, named `k{n}`. The array `settings` holds `clustering.pca_dim` and `clustering.random_state`. UTOPIA reuses the labels on the next run when these two settings and the features have not changed.

#### **clusters\_uni\_spot\_k{n}.png**
---
A figure of the histology clustering using `{n}` clusters. Each spot is drawn as a circle or square of its real size and colored by its cluster. Tissue without a spot is grey and the background is white.

#### **models/clustering/uni\_spot\_scale1\_k{n}.pkl**
---
The fitted PCA and KMeans models of one cluster count, in the same format as the file in section 3.3. They were fitted on the H&E features of spots among all samples.

### 4.2 `calibration/<model>/gene/` and `predictions/<model>/gene/`

The `import` stage copies the sample folders into these two folders. `calibration/` aggregates the samples with `role: calibration` and `predictions/` aggregates the samples with `role: test`.

#### **pred.npy**
---
The predictions of the external model as a `(G, N)` float32 array, with one row per gene and one column per spot. The values are copied from the `prediction.npy` file in the input data.

#### **truth.npy**
---
The measured values in a `(G, N)` float32 array, copied from the `expression.npy` files in the input data. It is always  in `calibration/`. In `predictions/` it is only there when every test sample has an `expression.npy`.

#### **positions.npy**
---
An `(N, 2)` int32 array with the superpixel location `(row, col)` of every spot center.

#### **sample\_index.npy**
---
An `(N,)` int16 array indicating to which sample each spot belongs.

#### **radius.npy**
---
An `(N,)` float32 array indicating the radius of each spot, in superpixels. It is `spot.radius` (or half of `spot.width`) divided by `superpixel_size`.

#### **clusters\_\<label\>.npy**
---
An `(N,)` int16 array for the histology cluster label of every spot. `<label>` is `k{n}` when UTOPIA outputs the histology clusters, or the label of users' own `clusters_<label>.npy` files otherwise. For example, when users provide their own cluster files in `samples/<sample>/genes/clusters_leiden.npy` in the input data, then UTOPIA will then generate `clusters_leiden.npy` here.

#### **meta.json**
---
A json file with `channels` (the gene names in row order), `samples` (all sample names in the order of `config.yaml`), `canvas_shape` (rows and columns of the drawing lattice of each sample, in the same order), `spot_shape` (`circle` or `square`) and `grid_um` (the size of one superpixel in microns).

### 4.3 `results/<model>/`

The layout and the files are the same as in [Section 3.6](#36-results).

## 5. Reading the results in Python 

The example below loads the prediction and the confidence of the target `TLS` at scale 2 from the demo output and puts them back on the slide for visualization.

```python
import numpy as np

root = "UTOPIA_output/results/default_model/gastric"
target, scale, k = "TLS", 2, 15

units = np.load(f"{root}/units_gene_scale{scale}.npz")
prediction = np.load(f"{root}/{target}/prediction_scale{scale}.npy")
result = np.load(f"{root}/{target}/UTOPIA/null_0.05/result.npz")
confidence = result[f"confidence_k{k}_scale{scale}"]
pvals_adj = result[f"pvals_adj_k{k}_scale{scale}"]

# one image with one pixel per unit
rows, cols = units["positions"].T
image = np.full(tuple(units["canvas_shape"]), np.nan, dtype=np.float32)
image[rows, cols] = confidence

# units that are above the null value at a false discovery rate of 10 %
selected = units["positions"][pvals_adj <= 0.1]
```
