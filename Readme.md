# A set of working examples to explain various LLM architectures

## Environment (one shared env for all projects)
Create a conda env with PyTorch specific for your platform, then activate it.
uv adds the rest on top (see `pyproject.toml`).
```bash
source activate p311_torch
cd LLM_basics                     
uv venv --python "$CONDA_PREFIX/bin/python" --system-site-packages  # venv can also see conda's packages
uv sync
```

Activate `source .venv/bin/activate` if you use it in terminal

## Attention is All You Need
Implementation of famous 2017 articles, a Transformer Encoder-Decoder architechure for machine translation.

It is implemented in three flavours:
- pure manual implementation, including multi head atention
- use pytorch primitives, like nn.MultiheadAttention and nn.TransformerEncoderLayer
- use Hagging Face to load ready-to-use model (without weights)


How to Run:
```bash
cd AttentionAllYouNeed
uv run python train_manual.py
uv run python inference.py
```

To run a tensorboard:
```bash
tensorboard --logdir AttentionAllYouNeed/runs
```

References:
- https://www.youtube.com/watch?v=ISNdQcPhsts
- https://github.com/hkproj/pytorch-transformer
- Vaswani etal, 2017. Attention is all you need. Advances in Neural Information Processing Systems, 30, 5998–6008.
- https://nlp.seas.harvard.edu/2018/04/03/attention.html




## VLM: Video Language Model (PaliGemma)
References:
- visual transformer - https://arxiv.org/pdf/2010.11929
- visual encoder (SigLIP) - https://arxiv.org/abs/2502.14786
- video - https://www.youtube.com/watch?v=vAmKB7iPkWw
- github - https://github.com/hkproj/pytorch-paligemma


## GPT2
Implementation of GPT decoder for text generation.

Based on Andrej Karpathy video: https://www.youtube.com/watch?v=kCc8FmEb1nY

