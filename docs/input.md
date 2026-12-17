# Documentations for the input structure

We describe the input structure for UTOPIA. We call the input folder `UTOPIA_input` here. In this documentation, we describe the layout, format of input data needed by UTOPIA.

Contents:

1. [Overview of the input folder](#1-overview-of-the-input-folder)
2. [Terms and conventions](#2-terms-and-conventions)
3. [Files of the built-in model](#3-files-for-the-built-in-model)
4. [Files of an external model](#4-files-of-an-external-model)
5. [`targets.yaml`](#5-targetsyaml)
6. [Common errors](#6-common-errors)

If you use the built-in model of UTOPIA, read sections 1 to 3 and section 5. If you use the predictions of another model, read sections 1, 2, 4 and 5. Before you run UTOPIA, always run `utopia check config.yaml` to check the set-up in case that you waste hours running on the wrong configuration. It verifies the files described here in a few seconds and tells you what is wrong ([Section 1.3](#13-checking-the-input)).

## 1. Overview of the input folder

### 1.1 Built-in model

With the built-in model, you need to provide the H&E image of each sample and the spatial transcriptomics (ST) measurements for one or more regions of interest (ROIs). UTOPIA trains the prediction model on the ROIs, predicts the rest of the tissue, and reports the confidence of the predictions. Here is the layout of input data.

```
UTOPIA_input/
├── config.yaml                  # configuration for UTOPIA
├── targets.yaml                 # which genes and cell types to infer confidence
└── samples/
    └── <sample>/                # one folder per sample
        ├── he.jpg               # H&E image (.png, .jpg, .tif, .svs, .btf, .ome.tif)
        ├── genes/               # for gene prediction
        │   ├── positions.npy    # (N, 2) location of the N measured pixels or superpixels
        │   ├── expression.npy   # (N, G) transcript counts of G genes
        │   └── gene_names.json  # the G gene names, in column order
        └── cell_types/          # for cell type prediction
            ├── positions.npy    # (M, 2) location of the M annotated pixels or superpixels
            ├── labels.npy       # (M,) cell type index of every annotated pixel or superpixel
            └── ct_names.json    # the K cell type names
```

### 1.2 External model

With an external model, UTOPIA does not train or predict. You provide the predictions of your model at every spot. The samples are split into calibration samples (having both predictions and measurements) and test samples (UTOPIA reports the confidence of the predictions on them).

```
UTOPIA_input/
├── config.yaml
├── targets.yaml
└── samples/
    ├── <calibration sample>/
    │   ├── he.jpg                    # H&E image (.png, .jpg, .tif, .svs, .btf, .ome.tif)
    │   └── genes/
    │       ├── positions.npy         # (N, 2) center of the N spots
    │       ├── prediction.npy        # (N, G) predictions of the external model
    │       ├── expression.npy        # (N, G) measured values
    │       ├── gene_names.json       # the G gene names, in column order
    │       └── clusters_<label>.npy  # (N,) optional, your own histology cluster labels
    └── <test sample>/
        ├── he.jpg
        └── genes/
            ├── positions.npy
            ├── prediction.npy
            ├── gene_names.json
            ├── expression.npy        # optional, only for benchmarking
            └── clusters_<label>.npy  # optional
```

### 1.3 Checking the input

```bash
cd UTOPIA_input
utopia check config.yaml
```

`utopia check` reads `config.yaml`, and then verifies that every file exists, that the arrays have the right shapes and types, that the gene names of all samples agree, and that every target in `targets.yaml` can be found in the data. It does not load the H&E images and does not need a GPU. Section [7](#7-common-errors) lists the most common errors the check process throws out.

## 2. Terms and conventions

| Term | Meaning |
|---|---|
| H&E pixel | One pixel of the H&E image file you provide. Its size in microns is `pixel_size_raw` in `config.yaml`. For example, a typical 40x magnified microsope image shall be 0.25 um per pixel in resolution. |
| superpixel | The smallest unit the built-in model predicts at. Its size is `superpixel_size` in `config.yaml`, 8 um by default. |
| lattice | The grid of superpixels of one sample. It starts at the top-left corner of the H&E image. Superpixel `(i, j)` covers the H&E pixels in rows `i × k` to `(i + 1) × k` and columns `j × k` to `(j + 1) × k`. |
| ROI | A rectangle of the H&E image in which ST was measured. ROIs are stated in `config.yaml`. |
| spot | The unit of an external model, for example one Visium spot. |

Additional notes:

- **Coordinates are `(row, col)`.** The row is counted down from the top of the H&E image and the column is counted right from its left edge, both starting at 0. 
- **Coordinates are H&E pixels by default.** With the default `coordinate_type: raw_pixel`, every position and every ROI is in pixels of the H&E image file you provide. 
- **The ST data must already be aligned to the H&E image.** UTOPIA does not register the two. For image-based ST technologies such as 10X Xenium, you need to register the ST measurements onto the H&E image first. This step can be done by Xenium Explorer provided by 10X Genomics.

## 3. Files for the built-in model

### 3.1 Top level

#### **config.yaml**
---
The configuration of the run. The parts that describe the input data are listed below. See seperate documentation in [config_yaml.md](config_yaml.md).

#### **targets.yaml**
---
The genes and cell types for which you want UTOPIA to infer confidence. See [Section 5](#5-targetsyaml).

### 3.2 `samples/<sample>/`

#### **H&E image**
---
One image per sample.

| Format | Read with |
|---|---|
| `.png`, `.jpg`, `.tif` and other common image formats | Pillow |
| `.svs` | `openslide`. The level of the highest resolution is read. |
| `.btf`, `.ome.tif` | `tifffile` |

`openslide` and `tifffile` are optional packages, listed at the end of `requirements.txt`. 

- The image must be an 8-bit RGB image. A fourth (alpha) channel is ignored.
- The whole image is loaded into memory. For example, an image of 48,384 × 19,712 pixels takes about 3 GB into the memory. 
- UTOPIA rescales the image to `superpixel_size / 16` microns per pixel. You do not need to rescale it yourself. You only need to give the correct `pixel_size_raw`.

### 3.3 `samples/<sample>/genes/`

The measured gene expression of the sample. This folder is needed when `predict` in `config.yaml` includes `gene`.

| File | Shape | Type | Content |
|---|---|---|---|
| `positions.npy` | `(N, 2)` | int32 | position in `(row, col)` of every measured pixel or superpixel where `N` is the total number of measured pixel or superpixel. If `coordinate_type: raw_pixel` in `config.yaml`, then the location should be in H&E pixels. |
| `expression.npy` | `(N, G)` | integer, uint16 recommended | Transcript counts for `G` genes |
| `gene_names.json` | list of names for `G` genes | text | Gene names in the column order of `expression.npy` |

#### **positions.npy**
---
An `(N, 2)` integer array. Each row is the position `(row, col)` of one H&E pixel or one superpixel. What a position means depends on `coordinate_type` in `config.yaml`.

**With `coordinate_type: raw_pixel` (default)**, a position is one pixel `(y, x)` of the raw H&E image. UTOPIA assigns it to the superpixel `(floor(y / k), floor(x / k))`, where `k = superpixel_size / pixel_size_raw` is the number of H&E pixels on one side of a superpixel. For example, `k = 16` for 8 um superpixels at 0.5 um per pixel.

- **Several rows can fall into the same superpixel.** UTOPIA sums their counts. For example, with `k = 16`, the pixels `(2, 3)` and `(3, 3)` both belong to superpixel `(0, 0)`, and the counts of the two rows are added. 
- **The same pixel cannot be listed twice.** 

**With `coordinate_type: superpixel`**, a position is the index `(i, j)` of a superpixel on the lattice. Each superpixel can be listed only once, so the counts must already be summed per superpixel.

For pixels or superpixels not appearing in `positions.npy`, UTOPIA assumes zero counts.

#### **expression.npy**
---
An `(N, G)` array with the transcript counts of `G` genes at the `N` positions of `positions.npy`. 

- Save it as **uint16**. 
- The file is read through a memory map. Therefore a large file does not need to fit into memory.

#### **gene_names.json**
---
A json list with the `G` gene names, in the column order of `expression.npy`, for example `["CD19", "CD3E", "MS4A1"]`. The names must be unique. The gene names are case-sensitive.

### 3.4 `samples/<sample>/cell_types/`

The cell type annotation of the sample. This folder is needed when `predict` in `config.yaml` includes `cell_type`.

| File | Shape | Type | Content |
|---|---|---|---|
| `positions.npy` | `(M, 2)` | integer, for example int32 | `(row, col)` of every annotated pixel or superpixel |
| `labels.npy` | `(M,)` | integer, for example int16 | Cell type index of every annotated pixel or superpixel |
| `ct_names.json` | list of `K` names | text | Cell type names |

#### **positions.npy**
---
An `(M, 2)` integer array in the same format and with the same rules as `genes/positions.npy`. `M` is the number of annotated pixel or superpixels.

With `coordinate_type: raw_pixel` in `config.yaml`, several HE pixels can fall into the same superpixel. UTOPIA then gives the superpixel **the most frequent label** among its member HE pixels.

Unlike genes, a superpixel that is not listed here is **unknown**. It is not used for training and not used for calibration. Therefore, list only the superpixels whose cell type you know.

#### **labels.npy**
---
An `(M,)` integer array. Each value is the index of the cell type in `ct_names.json`, from **0** to **K - 1**. UTOPIA works with one cell type per superpixel.


#### **ct_names.json**
---
A json list with the `K` cell type names, for example `["B cells", "T cells", "Epithelial cells"]`. 


### 3.5 More than one sample

You can list several samples in `config.yaml`, for example one sample with ROIs to train and calibrate on, and another sample without ROIs to be predicted as a whole.

- **Every sample needs the same folders and files** 
- **All samples must have the same `gene_names.json`**, with the same genes in the same order. 
- **A sample without any ST measurement** still needs the three files in `genes/`. Save empty arrays and copy `gene_names.json` from another sample:

  ```python
  import numpy as np
  np.save("genes/positions.npy", np.zeros((0, 2), dtype=np.int32))
  np.save("genes/expression.npy", np.zeros((0, G), dtype=np.uint16))   # G = number of genes
  ```

- Each sample can have its own `pixel_size_raw`.
- A run with more than one sample uses Harmony to remove the batch effects between the H&E images. It needs `features.method: fast` in `config.yaml` and the optional package `harmonypy`.

## 4. Files of an external model

With `mode: external` in `config.yaml`, you provide the predictions by another model. The unit is one spot of your data, and UTOPIA reports confidence at this resolution only.

### 4.1 Top level

#### **config.yaml**
---
The parts of the configuration that describe the input data are listed below. Check the detailed documentation in [config_yaml.md](config_yaml.md).

#### **targets.yaml**
---
See [Section 5](#5-targetsyaml). 

### 4.2 `samples/<sample>/`

#### **H&E image**
---
The same formats and rules as in [Section 3.2](#32-samplessample).

The image can be left out only when you provide your own cluster labels (`clusters_<label>.npy` below). In that case, leave out `he` in `config.yaml` as well.

### 4.3 `samples/<sample>/genes/`

| File | Shape | Type | Needed for | Content |
|---|---|---|---|---|
| `positions.npy` | `(N, 2)` | integer, for example int32 | all samples | `(row, col)` of the center of every spot |
| `prediction.npy` | `(N, G)` | float, for example float32 | all samples | Predictions of the external model |
| `expression.npy` | `(N, G)` | float, for example float32 | calibration samples | Measured values |
| `gene_names.json` | list of `G` names | text | all samples | Gene names in column order |
| `clusters_<label>.npy` | `(N,)` | integer | optional | Your own histology cluster labels |

#### **positions.npy**
---
An `(N, 2)` integer array with the **center** of every spot as `(row, col)` = `(y, x)` in pixels of the H&E image. 

For Visium data, these are the columns `pxl_row_in_fullres` and `pxl_col_in_fullres` of `spatial/tissue_positions.csv`.

#### **prediction.npy**
---
An `(N, G)` array with the prediction of your model for every spot and every gene.

#### **expression.npy**
---
An `(N, G)` array with the measured values of the same spots and genes, in the same unit as `prediction.npy`.

- A **calibration** sample must have this file.
- A **test** sample does not need it. 

#### **gene_names.json**
---
A json list with the `G` gene names, in the column order of `prediction.npy` and `expression.npy`. All samples must list the same genes in the same order.

#### **clusters\_\<label\>.npy** (optional)
---
An `(N,)` integer array with your own histology cluster label of every spot. `<label>` is a name you choose, for example `clusters_leiden.npy`. 

By default, you do not provide this file because UTOPIA makes the histology clusters itself from the H&E image with UNI and KMeans. If you provide it:

- Every sample, calibration and test, must have a file with the same `<label>`.
- A label must mean the same histology cluster in all samples.
- The figure of the clusters is drawn only when the labels are between 0 and 29.

## 5. `targets.yaml`

The targets are the genes and cell types UTOPIA reports confidence for. Each target is tested against a null value. 

```yaml
gene_groups:
  - null_number: 0.05           # the null value these targets are tested against
    groups:
      - genes: [MS4A1]          # a single gene
      - genes: [CD4]
      - name: TLS               # meta-gene needs a name
        genes: [CD19, CD79A, MS4A1, CD3E]
  - null_number: 0.10           # the same target can be tested against another null value
    groups:
      - genes: [MS4A1]

ct_groups:
  - null_number: 0
    groups:
      - cell_types: [B cells]   # a single cell type
      - name: TLS_ct            # a meta cell-type need a name
        cell_types: [B cells, T cells, Dendritic cells]
```


- The name of a target is used as a folder name in the output. Avoid characters such as `/`.
- A name can appear under several null values, but it must have the same members every time.
- A name that contains a colon or a bracket must be put in quotes, for example `"HLA-DR: high"`.
- The file must be a YAML file. A `.json` file is refused.

## 6. Common errors

`utopia check config.yaml` reports the problems below. 

| Message | Reason and solution |
|---|---|
| `missing .../genes/positions.npy` | A file is missing or has another name. |
| `positions must be integers (int32), got dtype float64` | Round the coordinates and save them as int32. |
| `positions must have shape (N, 2)` | The array has another shape, for example `(2, N)`. |
| `row(s) repeat a pixel that an earlier row already lists` | The same pixel is listed twice in `positions.npy`. |
| `positions fall outside the (R, C) lattice` or `outside its (H, W) H&E` | The coordinates do not fit the image. Usually `(x, y)` was saved instead of `(row, col)` = `(y, x)`, `pixel_size_raw` is wrong, or the coordinates belong to another version of the image. |
| `holds negative coordinates` | A position is above or left of the image. |
| `expression.npy has X rows but positions.npy has Y` | The two files do not describe the same measurements. |
| `expression has X columns but gene_names.json lists Y genes` | The gene names do not match the columns of `expression.npy`. |
| `must be (spots, genes) = (N, G)` | External model: `prediction.npy` or `expression.npy` does not match `positions.npy` and `gene_names.json`. |
| `holds NaN or inf` | External model: replace or remove these values in `prediction.npy`. |
| `gene_names.json differs from that of '<sample>'` | All samples must list the same genes in the same order. |
| `target '<name>' needs gene(s) [...]` | A gene in `targets.yaml` is not in `gene_names.json`, or not in `predict_genes`. |
| `ROI ... outside the (R, C) superpixel lattice` | An ROI reaches outside the H&E image. |
| `the samples supply different cluster files` | External model: give every sample the same `clusters_<label>.npy` files. |
