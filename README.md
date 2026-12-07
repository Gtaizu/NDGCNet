# NDGCNet

**A Unified Deep Framework for Cross-Type ncRNA-Drug Resistance Association Prediction**

NDGCNet jointly learns from microRNA (miRNA) and long non-coding RNA (lncRNA) associations with drug resistance. A single model uses precomputed ncRNA expression and sequence features together with drug structural features to capture shared resistance patterns while preserving differences between the two ncRNA types.

## Model overview

- **CNN-based multimodal feature extractor (CMFE)** encodes the three input modalities with separate multiscale 1D CNNs. Type-aware contrastive learning uses same-type ncRNA pairs and selects cross-type positive pairs based on their learned similarities to drugs.
- **Cross-attention fusion predictor (CAFP)** applies bidirectional cross-attention between RNA and drug tokens. It combines scores from the expression and sequence branches for each ncRNA-drug pair.
- **Graph-constrained space mapping (GCSM)** uses KL divergence to align learned ncRNA and drug similarities with Gaussian interaction profile (GIP) similarities computed from the training associations.

## Environment requirements

- Python 3.12 is recommended.
- Install PyTorch, PyTorch Geometric (PyG), NumPy, pandas, and scikit-learn. PyG is required to load the bundled `HeteroData` dataset.
- The default configuration uses one NVIDIA GPU on `cuda:0` and requires a CUDA-enabled PyTorch build and a compatible NVIDIA driver.

Open a terminal in the directory containing `main.py` and create a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

With the environment activated, install the PyTorch build for your operating system and compute platform. Select CUDA for the default GPU configuration or CPU for a CPU-only run. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

Install the remaining dependencies. [PyTorch Geometric installation guide](https://pytorch-geometric.readthedocs.io/en/stable/notes/installation.html)

```bash
python -m pip install torch_geometric numpy pandas scikit-learn
```

## Run training

Keep `ncRNADrug_data_end.pth` next to `main.py`. With the environment activated, run the following command from that directory.

```bash
python -u main.py
```

For a CPU-only run, set `device="cpu"` in [main.py](main.py) before launching. The other training settings are in the same file.

The default run uses five-fold cross-validation with 300 epochs per fold, a batch size of 512, and a learning rate of 0.0005. Each fold computes its Gaussian interaction profile (GIP) kernels from its own training positive edges.

## Outputs

Training and evaluation metrics are printed to the terminal. The following CSV files are written to the directory from which you launch training.

| File | Contents |
| --- | --- |
| `test_predictions_1.csv` through `test_predictions_5.csv` | Predictions on the independent lncRNA–drug test set from each fold's model |
| `test_predictions.csv` | Independent test predictions from the model with the highest validation AUC |
