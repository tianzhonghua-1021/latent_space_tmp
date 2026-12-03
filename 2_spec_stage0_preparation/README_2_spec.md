# 2_spec: FTIR benchmark preparation

Benchmark: Jafari, Salehi & Castro Dominguez (2026), *Journal of Membrane Science*, 760, 126184.

## Structure

- `2_spec_0_audit.py`: dataset compatibility and leakage audit.
- `requirements_2_spec.txt`: environment specification.
- `data/bath1709/`: official `Dataset.csv`, `graphs.csv`.
- `sources/bath1709/`: official `Gas_Permeability_ML_Pipeline.ipynb`.
- `sources/ftir_prior/data/`: 860 FTIR spectra from the linked earlier study.

## Environment

```bash
python -m venv .venv_2_spec
source .venv_2_spec/bin/activate
pip install -r requirements_2_spec.txt
python 2_spec_0_audit.py
```

For reproducibility, record `python --version` and `pip freeze` once the environment is installed.

## Reproduction caution

The original Notebook must be retained as the **paper-faithful** reference. It loads FTIR files from `/content/Data`, so adapt that path to `sources/ftir_prior/data` when running locally. The original Notebook fits PCA before cross-validation and uses a standard KFold. A subsequent `2_spec_1` experiment should report both faithful reproduction and corrected **polymer-grouped, fold-local PCA** evaluation before injecting Stage1 polymer embeddings.

The earlier FTIR source and the gas permeability study reuse a 860-spectrum/131-polymer basis; overlapping IDs alone do not establish identical sample identity. Audit the mapping before model training.
