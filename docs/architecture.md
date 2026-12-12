# Tokenizer and language-model architecture

This note follows the checked-in scripts under `tokenizer/`, `model/`, `training/`, and `inference/`. It describes implementation, not a recommended universal design.

## Nepali v0.1 tokenizer

`tokenizer/train_ne_tokenizer.py` reads `data/processed/wikipedia/ne/train.jsonl`, extracts each non-empty record's `title` and `text`, and writes a temporary training text file. It configures the Hugging Face `tokenizers` library with Unicode NFC normalization, a byte-level pre-tokenizer and decoder, and a BPE model. The requested vocabulary is 16,000 with minimum merge frequency 2 and four named special tokens. The processed corpus and tokenizer artifact are not present in a clean checkout unless supplied separately.

Conceptually, byte-level pre-tokenization maps text to a sequence of byte symbols. BPE training repeatedly merges a frequent adjacent pair. If the current sequence is (s_1,\ldots,s_n), an encoding applies the learned merge ranks to produce a shorter sequence of vocabulary items. This is a description of BPE, not an exact specification of every tie-breaking detail in the upstream library.

```mermaid
flowchart LR
  J[JSONL: title and text] --> N[NFC normalization]
  N --> B[Byte-level pre-tokenization]
  B --> T[BPE merge training]
  T --> V[Tokenizer JSON artifact]
  V --> E[Encode text to token IDs]
  E --> LM[Optional next-token model]
  LM --> D[Tokenizer decoder]
```

The tokenizer diagram shows the research path; the tokenizer itself does not train a language model. Byte-level coverage and lossless decoding on test samples do not establish linguistically efficient segmentation. v0.2 is trained on English TinyStories data and must not be described as Nepali-trained.

## Token IDs and embedding vectors

For a vocabulary of size (V), the tokenizer maps text to integer IDs (t_i\in\{0,\ldots,V-1\}). The model's embedding table (E\in\mathbb{R}^{V\times d}) maps each ID to a learned row vector (e_i=E[t_i]). Here (d=768) in `model/zero_model.py`. These vectors are learned parameters; their geometry is not a human-readable dictionary and should not be interpreted without a defined analysis method.

## Decoder-only Transformer in `model/zero_model.py`

The code defines a pre-layer-normalized, causal decoder with learned absolute position embeddings. For batch (B), sequence length (T), and width (d=768), the hidden state has shape (B\times T\times d). The training experiment sets (V=16{,}000), (T=256), 12 blocks, 12 heads, and feed-forward width (4d=3{,}072). Head width is (d_h=d/12=64).

For each head, projections produce (Q,K,V\in\mathbb{R}^{B\times H\times T\times d_h}). Causal scaled dot-product attention is

\[
\operatorname{Attn}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)V,
\]

where (M_{ij}=-\infty) when position (j) is in the future of position (i), and (0) otherwise. The implementation delegates this operation to PyTorch's `scaled_dot_product_attention(..., is_causal=True)`.

Each block applies residual attention and a two-layer GELU MLP:

\[
h'=h+\operatorname{MHA}(\operatorname{LN}(h)),\qquad
h_{next}=h'+W_2\,\operatorname{GELU}(W_1\operatorname{LN}(h')+b_1)+b_2.
\]

The final vocabulary logits are (z_t=Uh_t). The model ties (U) to the token embedding matrix. Training code constructs shifted input/target windows and uses categorical cross-entropy, equivalent to the average negative log-likelihood of the next target token:

\[
\mathcal{L}=-\frac{1}{N}\sum_{t=1}^{N}\log p_\theta(x_t\mid x_{<t}).
\]

This objective measures token prediction on the selected corpus. It does not directly measure factuality, instruction following, reasoning, or conversational quality.

<p align="center"><img src="transformer.svg" alt="Decoder-only Transformer implemented in the ZERO tokenizer repository" width="100%"/></p>

## Parameter accounting

The experiment report records 98,130,432 trainable parameters for its (V=16{,}000) configuration. A rough count for the checked-in architecture is

\[
P\approx Vd + C d + L(4d^2 + 2d f) + P_{bias,norm},
\]

where (C=1{,}024) is the learned-position table capacity, (L=12), (f=3{,}072), and the tied token/output table is counted once. The implementation's exact count should be obtained from `count_parameters(model)` for the precise configuration; the report's figure is not a count for every possible vocabulary size.

## Boundaries and reproducibility

- `CONTEXT_LENGTH=1024` is the position-table limit in the model file; the cited training experiment uses length 256.
- The repository contains several legacy and experimental scripts. Read the experiment configuration and source checkpoint path for the specific run rather than inferring one canonical pipeline.
- Training scripts expect locally prepared tokenized binary files and checkpoints that are not included in a fresh checkout.
- The API is described as local research software; it is not a hosted service.
- Dataset provenance and license review remain separate from tokenizer implementation. A generated artifact does not itself grant rights to redistribute training data.

## References

- Sennrich, Haddow, and Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/), for subword segmentation background. The paper does not establish an optimal Nepali vocabulary.
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), for Transformer attention background.
- [PyTorch scaled dot-product attention documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), for the API called by this implementation. Backend dispatch and supported options may depend on the installed PyTorch version.
