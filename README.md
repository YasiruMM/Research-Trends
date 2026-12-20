# Associative Memory: Implementations

CM4604 Research Trends, Group 26. This repository holds implementations from our report *Associative Memory: Research Lineages and Implementation Evidence*. Each one runs a selected mechanism from one paper. Most use MNIST, while P11 and P16 use a shared COCO image–caption subset.

| File | Paper | What the code does |
| --- | --- | --- |
| `P08_Dense_Associative_Memory_Recognition.py` | Krotov and Hopfield (2016), *Dense Associative Memory for Pattern Recognition* | Trains a dense associative memory classifier at powers 2, 3 and 8 and scores held-out digits. |
| `P09_Exponential_Dense_Memory.py` | Demircigil et al. (2017), *On a Model of Associative Memory with Huge Storage Capacity* | Uses an exponential energy so the closest stored image dominates, and updates one pixel at a time. |
| `P10_Dense_Memory_Robustness.py` | Krotov and Hopfield (2018), *Dense Associative Memory Is Robust to Adversarial Inputs* | Trains the P08 classifiers, alters test digits using one model, and scores every model on them. |
| `P11_CLIP_Training_Objective.py` | Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision* | Trains small image and text encoders using symmetric InfoNCE and measures image–caption retrieval. |
| `P12_Dense_Modern_Hopfield.py` | Ramsauer et al. (2021), *Hopfield Networks Is All You Need* | Repeats the update `ξ ← Xᵀ softmax(β X ξ)` 5 times. This is the same operation as transformer attention. |
| `P13_Pairwise_Circuit_Model_B.py` | Krotov and Hopfield (2021), *Large Associative Memory Problem in Neurobiology and Machine Learning* | Simulates Model B, a circuit of feature and memory neurons with pairwise connections, and compares it with the limit where the memory neurons respond instantly. |
| `P14_Hierarchical_Associative_Memory.py` | Krotov (2021), *Hierarchical Associative Memory* | Simulates a layered memory that assembles image patches, with and without feedback from the upper layer. |
| `P15_Universal_Hopfield.py` | Millidge et al. (2022), *Universal Hopfield Networks* | Splits recall into similarity, separation and projection, using Manhattan distance to compare images. |
| `P16_CLOOB.py` | Fürst et al. (2022), *CLOOB: Modern Hopfield Networks with InfoLOOB Outperform CLIP* | Trains matched encoders with batch-memory retrieval and InfoLOOB. |
| `P17_Sparse_Modern_Hopfield.py` | Hu et al. (2023), *On Sparse Modern Hopfield Model* | Repeats the update `ξ ← Xᵀ sparsemax(β X ξ)` 5 times. Sparsemax gives weak matches exactly zero weight, so only a few stored images contribute. |
| `P18_Energy_Transformer.py` | Hoover et al. (2023), *Energy Transformer* | Compares masked-patch reconstruction with zero, partial and full energy updates. |
| `P19_Clipped_Softmax.py` | Bondarenko et al. (2023), *Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing* | Compares clipped and ordinary softmax in a small digit transformer, including simulated quantisation. |
| `P20_U_Hop.py` | Wu et al. (2024), *Uniform Memory Retrieval with Larger Capacity for Modern Hopfield Models* | Fits a compact similarity projection and evaluates retrieval from the projected keys. |
| `P21_U_Hop_Plus.py` | Wu et al. (2024), *Provably Optimal Memory Capacity for Modern Hopfield Models* | Fits a spherical projection using a row logsumexp loss and evaluates retrieval. |
| `P22_Sparse_Structured_Hopfield.py` | Santos et al. (2024), *Sparse and Structured Hopfield Networks* | Recalls two stored images from one mixed cue, using memory weights that add up to 2. |
| `P23_OutEffHop.py` | *Outlier-Efficient Hopfield Layers for Large Transformer-Based Models* (2024) | Compares Softmax_1 with standard softmax in a small digit transformer. |
| `P24_Nonparametric_Modern_Hopfield.py` | *Nonparametric Modern Hopfield Models* (2025) | Uses ELU+1 features and precomputed key sums for linear-kernel retrieval. |
| `P25_Hopfield_Fenchel_Young.py` | Santos et al. (2025), *Hopfield-Fenchel-Young Networks* | Recalls many stored images in turn. Each recalled image uses up its allowance, so recall moves on to others. |

## Running

Python 3.9 or newer.

```bash
python -m pip install -r requirements.txt
python P12_Dense_Modern_Hopfield.py
```

Use the same command with any other `P` file to run that model.

Each run saves its scores and settings in `results/<paper>/<date-time>/`. The MNIST files are in `shared/data`, so no download is needed for MNIST. P11 and P16 download the public COCO photos on first use. Set `ASSOCIATIVE_MEMORY_COCO_CACHE` to an existing prepared image folder to reuse a local cache. The fixed caption manifest is included in `shared/data/vision_language`.

## Benchmark

* **Data:** most stored-pattern tests use binarised MNIST (pixel value of 128 or more is on), stored as ±1 vectors of length 784.
* **Image–caption retrieval (P11, P16):** 240 training and 80 held-out COCO images, each with five captions. Both objectives use matched small linear encoders and three training seeds. These are local mechanism experiments with fixed input features.
* **Energy completion (P18):** 480 training and 160 test images, with half the patches masked. **Clipped attention (P19):** 2,400 training, 256 calibration and 800 test digits.
* **Control:** each image has its own pixels shuffled. The number of on pixels stays the same but the digit shape is removed.
* **Stored-pattern test (P09, P12, P15, P17):** 24, 64 or 128 stored images, five banks at each load, with 0%, 10%, 20% or 30% of cue pixels flipped.
* **Tuning (P12, P17):** β is chosen separately for each model on development banks from the MNIST training split. Testing uses the test split.
* **Fixed settings (P09, P15):** P09 updates one pixel at a time for up to 8 sweeps. P15 uses one update with a fixed scale of 30,000.
* **Digit recognition (P08, P10):** 4,000 training digits, 1,000 test digits and 96 hidden memories, at powers 2, 3 and 8. The altered-digit results use the 721 test digits that all three models first classify correctly.
* **Circuit test (P13):** 8 stored images, 20% of cue pixels flipped, three banks. The hidden time constant takes the values 1, 0.2 and 0.05.
* **Hierarchy test (P14):** 8 stored images, 20% of cue pixels flipped, three banks. The patches and assembly rules are supplied, not learned.
* **Pair recall (P22):** up to 48 stored images, 30% of the mixed cue corrupted, 30 pairs per bank, three banks.
* **Free recall (P25):** up to 48 stored images, 20% of cue pixels flipped, three banks.

## Results

### Stored-pattern recall (P12, P17)

| Model | 128 memories, 30% flips | Exact recovery |
| --- | --- | --- |
| P12 Dense modern Hopfield | MNIST | 95.78% ± 2.85 |
| P12 Dense modern Hopfield | Shuffled control | 100% |
| P17 Sparse modern Hopfield | MNIST | 98.91% ± 0.70 |
| P17 Sparse modern Hopfield | Shuffled control | 100% |

### Circuit agreement (P13)

Relative error between the full circuit and its fast limit at simulation time 8. Lower is better.

| Hidden time constant | MNIST | Shuffled control |
| --- | --- | --- |
| 1 | 0.3256 | 0.0070 |
| 0.2 | 0.0245 | 0.0002 |
| 0.05 | 0.0035 | 0.00003 |

The circuit gets closer to the modern Hopfield update as its memory neurons respond faster.

### Hierarchical recall (P14)

Images recalled exactly, out of 24.

| Variant | MNIST | Shuffled control |
| --- | --- | --- |
| With upper feedback | 24/24 | 24/24 |
| Upper feedback removed | 0/24 | 10/24 |

### Digit recognition (P08, P10)

Accuracy on MNIST test digits.

| Test images | Power 2 | Power 3 | Power 8 |
| --- | --- | --- | --- |
| Clean (P08) | 76.1% | 88.9% | 89.2% |
| Altered using power 2 (P10) | 73.9% | 92.4% | 82.2% |
| Altered using power 8 (P10) | 90.4% | 92.4% | 28.6% |

The altered tests use only digits that all three models first classify correctly. Reruns can differ slightly between NumPy versions.

### Pair recall (P22)

Pairs recalled exactly, out of 90, with 48 stored images and 30% of the mixed cue corrupted.

| Updates | MNIST | Shuffled control |
| --- | --- | --- |
| 1 | 74/90 | 85/90 |
| 5 | 79/90 | 87/90 |

### Free recall (P25)

Average number of different images recalled, out of 48, starting from a cue with 20% of pixels flipped.

| Rule | MNIST | Shuffled control |
| --- | --- | --- |
| Constrained sparsemax | 47.33 | 46.67 |
| Ordinary sparsemax | 1.00 | 1.00 |

### Exponential recall (P09)

Images recalled exactly, using the same stored-pattern test as P12 and P17 with 30% of pixels flipped.

| Stored images | MNIST | Shuffled control |
| --- | --- | --- |
| 64 | 319/320 | 320/320 |
| 128 | 634/640 | 640/640 |

### Universal recall (P15)

Exact recovery in the same stored-pattern test, with 128 stored images and 30% of pixels flipped. It uses one update and a fixed scale of 30,000.

| Dataset | Exact recovery |
| --- | --- |
| MNIST | 98.75% (SD 0.70) |
| Shuffled control | 100% |

## Data attribution

MNIST is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges, derived from NIST data, and distributed under CC BY-SA 3.0. The shuffled control is generated locally.
