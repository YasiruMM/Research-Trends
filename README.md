# Associative Memory: Implementations

CM4604 Research Trends, Group 26. This repository holds implementations from our report *Associative Memory: Research Lineages and Implementation Evidence*. Each one runs a selected mechanism from one paper on the same small MNIST benchmark.

| File | Paper | What the code does |
| --- | --- | --- |
| `P08_Dense_Associative_Memory_Recognition.py` | Krotov and Hopfield (2016), *Dense Associative Memory for Pattern Recognition* | Trains a dense associative memory classifier at powers 2, 3 and 8 and scores held-out digits. |
| `P09_Exponential_Dense_Memory.py` | Demircigil et al. (2017), *On a Model of Associative Memory with Huge Storage Capacity* | Uses an exponential energy so the closest stored image dominates, and updates one pixel at a time. |
| `P10_Dense_Memory_Robustness.py` | Krotov and Hopfield (2018), *Dense Associative Memory Is Robust to Adversarial Inputs* | Trains the P08 classifiers, alters test digits using one model, and scores every model on them. |
| `P12_Dense_Modern_Hopfield.py` | Ramsauer et al. (2021), *Hopfield Networks Is All You Need* | Repeats the update `ξ ← Xᵀ softmax(β X ξ)` 5 times. This is the same operation as transformer attention. |
| `P13_Pairwise_Circuit_Model_B.py` | Krotov and Hopfield (2021), *Large Associative Memory Problem in Neurobiology and Machine Learning* | Simulates Model B, a circuit of feature and memory neurons with pairwise connections, and compares it with the limit where the memory neurons respond instantly. |
| `P14_Hierarchical_Associative_Memory.py` | Krotov (2021), *Hierarchical Associative Memory* | Simulates a layered memory that assembles image patches, with and without feedback from the upper layer. |
| `P15_Universal_Hopfield.py` | Millidge et al. (2022), *Universal Hopfield Networks* | Splits recall into similarity, separation and projection, using Manhattan distance to compare images. |
| `P17_Sparse_Modern_Hopfield.py` | Hu et al. (2023), *On Sparse Modern Hopfield Model* | Repeats the update `ξ ← Xᵀ sparsemax(β X ξ)` 5 times. Sparsemax gives weak matches exactly zero weight, so only a few stored images contribute. |
| `P22_Sparse_Structured_Hopfield.py` | Santos et al. (2024), *Sparse and Structured Hopfield Networks* | Recalls two stored images from one mixed cue, using memory weights that add up to 2. |
| `P25_Hopfield_Fenchel_Young.py` | Santos et al. (2025), *Hopfield-Fenchel-Young Networks* | Recalls many stored images in turn. Each recalled image uses up its allowance, so recall moves on to others. |

## Running

Python 3.9 or newer.

```bash
python -m pip install -r requirements.txt
python P12_Dense_Modern_Hopfield.py
```

Use the same command with any other `P` file to run that model.

Each run saves its scores as CSV files, with a `settings.json`, in `results/<paper>/<date-time>/`. The MNIST files are in `shared/data`, so no download is needed.

## Benchmark

* **Data:** binarised MNIST (pixel value of 128 or more is on), stored as ±1 vectors of length 784.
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
