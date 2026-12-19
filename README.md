# Associative Memory: Implementations

CM4604 Research Trends, Group 26. This repository holds implementations from our report *Associative Memory: Research Lineages and Implementation Evidence*. Each one runs a selected mechanism from one paper on the same small MNIST benchmark.

| File | Paper | What the code does |
| --- | --- | --- |
| `P12_Dense_Modern_Hopfield.py` | Ramsauer et al. (2021), *Hopfield Networks Is All You Need* | Repeats the update `ξ ← Xᵀ softmax(β X ξ)` 5 times. This is the same operation as transformer attention. |
| `P17_Sparse_Modern_Hopfield.py` | Hu et al. (2023), *On Sparse Modern Hopfield Model* | Repeats the update `ξ ← Xᵀ sparsemax(β X ξ)` 5 times. Sparsemax gives weak matches exactly zero weight, so only a few stored images contribute. |
| `P08_Dense_Associative_Memory_Recognition.py` | Krotov and Hopfield (2016), *Dense Associative Memory for Pattern Recognition* | Trains a dense associative memory classifier at powers 2, 3 and 8 and scores held-out digits. |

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
* **Stored-pattern test (P12, P17):** 24, 64 or 128 stored images, five banks at each load, with 0%, 10%, 20% or 30% of cue pixels flipped.
* **Tuning (P12, P17):** β is chosen separately for each model on development banks from the MNIST training split. Testing uses the test split.

## Results

### Stored-pattern recall (P12, P17)

| Model | 128 memories, 30% flips | Exact recovery |
| --- | --- | --- |
| P12 Dense modern Hopfield | MNIST | 95.78% ± 2.85 |
| P12 Dense modern Hopfield | Shuffled control | 100% |
| P17 Sparse modern Hopfield | MNIST | 98.91% ± 0.70 |
| P17 Sparse modern Hopfield | Shuffled control | 100% |

## Data attribution

MNIST is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges, derived from NIST data, and distributed under CC BY-SA 3.0. The shuffled control is generated locally.
