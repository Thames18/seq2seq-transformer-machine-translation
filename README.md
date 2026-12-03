# Seq2Seq and Transformer Machine Translation

Neural machine translation on short image-caption sentences, comparing recurrent models and Transformers built in PyTorch: an LSTM from scratch, seq2seq with attention, a Transformer encoder, and a full encoder-decoder Transformer.

## Highlights

- **LSTM from scratch** using `nn.Parameter` and the gate equations (input, forget, cell, output).
- **Seq2seq** encoder-decoder with RNN and LSTM variants, plus cosine-similarity attention in the decoder.
- **Transformer encoder** with learned embeddings and positional encodings, multi-head self-attention, residual + LayerNorm, and a feed-forward layer.
- **Full Transformer** built on PyTorch's encoder-decoder module, with hyperparameter tuning.
- Hyperparameter study of learning rate and training length, judged by validation perplexity.

## Results

Validation perplexity (lower is better).

| Model | Val perplexity |
|---|---|
| RNN (default) | 110.5 |
| RNN + attention (default) | 30.8 |
| LSTM (default) | 28.4 |
| LSTM + attention (default) | 27.6 |
| LSTM (tuned) | 24.0 |
| Transformer encoder only (default) | 22.5 |
| Full Transformer (default) | 5.86 |
| Full Transformer (tuned) | 5.87 |

![Full Transformer perplexity curves](results/full_transformer_perplexity.png)

## Key findings

- **LSTM over RNN:** the gated cell state reduces vanishing gradients; the plain RNN stayed at perplexity 110 to 117 across settings.
- **Attention helped the RNN a lot (110.5 to 30.8) but the LSTM very little.** On short sentences the single context vector is not a major bottleneck for an LSTM.
- **Learning rate mattered most.** lr=1e-1 made the RNNs diverge, 1e-5 left every model underfit, and 1e-3 gave the first real learning.
- **Transformer tuning:** lr=1e-3 for 15 epochs reached validation perplexity 5.87. Training 40 epochs overfit (train 1.94, validation 8.08). Tuning matched the default rather than beating it, which suggests the default was already near a good setting.
- **Transformer vs LSTM:** the best full Transformer has roughly 4x lower validation perplexity than the best LSTM on this dataset. This is one dataset and setup, not a general claim.

## Limitations

The tuned LSTM overfits somewhat (train 13.9 vs validation 24.0). Next steps would be more dropout, weight decay, or early stopping. Results are single runs, so small gaps (for example, LSTM with and without attention) are within noise.

## Project structure

```
models/
  naive/          # LSTM from scratch
  seq2seq/        # Encoder, Decoder (attention), Seq2Seq
  Transformer.py  # encoder-only and full Transformer translators
Machine_Translation.ipynb
```

## Run it

```bash
pip install torch tqdm numpy jupyter
jupyter notebook Machine_Translation.ipynb
```
