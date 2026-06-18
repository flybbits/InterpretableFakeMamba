# Environment Setup

This project has been verified under the following environment:

* Python 3.10
* CUDA 11.8
* numpy 1.26.4
* torch 2.1.1
* torchvision 0.16.1
* torchaudio 2.1.1
* transformers 4.36.2
* mamba_ssm 1.1.3
* causal-conv1d 1.1.1

## 1. Create Conda Environment

```bash
conda create -n fakemamba python=3.10
conda activate fakemamba
```

## 2. Install PyTorch Dependencies

Install CUDA Toolkit:

```bash
conda install cudatoolkit==11.8
```

Install PyTorch:

```bash
pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 \
    --index-url https://download.pytorch.org/whl/cu118
```

Install required build tools:

```bash
pip install setuptools==68.2.2
conda install packaging
```

## 3. Install Project Dependencies

Install all remaining dependencies:

```bash
pip install -r requirements.txt
```

## 4. Verify Installation

Run the following commands to verify the environment:

```bash
python -c "import torch; print(torch.__version__)"
python -c "import transformers; print(transformers.__version__)"
python -c "import causal_conv1d"
python -c "import mamba_ssm"
python test.py
```

and no import errors.

## Notes

The `requirements.txt` file references local wheel packages located in:

```text
wheels/
├── triton-2.0.0-cp310-cp310-win_amd64.whl
├── causal_conv1d-1.1.1-cp310-cp310-win_amd64.whl
└── mamba_ssm-1.1.3-cp310-cp310-win_amd64.whl
```

Please ensure the `wheels/` directory is present before running:

```bash
pip install -r requirements.txt
```
