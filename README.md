<div align="center">

  <img src="https://raw.githubusercontent.com/ZEROAILAB/ZEROAILAB/main/zero-ai-lab.svg" alt="ZERO AI Lab" width="360"/>

  <h1>Zero Nepali Tokenizer</h1>
  <p><strong>Nepali-first tokenization research</strong></p>
  <p>
    <a href="https://github.com/ZEROAILAB"><img src="https://img.shields.io/badge/ZERO%20AI%20LAB-RESEARCH-0E7490?style=for-the-badge" alt="ZERO AI Lab"/></a>
    <img src="https://img.shields.io/badge/category-Language%20AI-334155?style=for-the-badge" alt="Language AI"/>
    <img src="https://img.shields.io/badge/status-experimental-64748B?style=for-the-badge" alt="experimental"/>
  </p>
  <p><a href="https://github.com/ZEROAILAB">Organization</a> · <a href="https://github.com/ZEROAILAB/zero-nepali-tokenizer">Repository</a></p>

</div>

---

Developed by ZEROAILAB (https://github.com/ZEROAILAB)

Experimental tokenizer research for Nepali and other underrepresented languages.

## Releases and Artifacts

| Release | Training Data | Vocabulary | Status |
|---|---|---:|---|
| ZERO Nepali Tokenizer v0.1 | Processed Nepali Wikipedia | 16,000 | Experimental Nepali-first tokenizer |
| ZERO Tokenizer v0.2 | TinyStories English | 12,710 | Experimental ByteLevel BPE tokenizer |

## v0.1: Nepali-first Tokenizer

ZERO v0.1 is an experimental Nepali-first Byte-Level BPE tokenizer.

**Configuration**

- Algorithm: Byte Pair Encoding (BPE)
- Pre-tokenizer: ByteLevel
- Decoder: ByteLevel
- Normalization: Unicode NFC
- Requested vocabulary size: 16,000
- Special tokens: `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`

**Training data**

Processed Nepali Wikipedia content.

Expected training file:

`data/processed/wikipedia/ne/train.jsonl`

The training script reads JSONL records with `title` and `text` fields.

**Training script**

`tokenizer/train_ne_tokenizer.py`

**Model artifact**

`tokenizer/zero_ne_tokenizer.json`

The processed training corpus is not included in this repository.

## v0.2: ZERO Tokenizer

ZERO v0.2 is an experimental ByteLevel BPE tokenizer trained using the TinyStories English dataset.

**Configuration**

- Algorithm: Byte Pair Encoding (BPE)
- Pre-tokenizer: ByteLevel
- Decoder: ByteLevel
- Normalization: Unicode NFC
- Initial alphabet: ByteLevel alphabet
- Requested vocabulary size: 16,000
- Achieved vocabulary size: 12,710
- Minimum token frequency: 2
- Special tokens: `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`

**Dataset**

- Hugging Face dataset: `roneneldan/TinyStories`
- Split: `train[:10000]`
- Download script: `data/download_dataset.py`
- Local dataset output: `data/raw/tinystories.txt`

**Training script**

`tokenizer/train_tokenizer_v02.py`

**Model artifact**

`tokenizer/zero_tokenizer_v02.json`

**Important limitation:** v0.2 was trained on English TinyStories data. It is not a Nepali-trained tokenizer. Unicode round-trip tests demonstrate text preservation for the tested samples, not Nepali vocabulary optimization or linguistic quality.

## Installation

Requirements:

- Python 3.9 or newer
- Git

Clone the repository:

```bash
git clone https://github.com/ZEROAILAB/zero-nepali-tokenizer.git
cd zero-nepali-tokenizer
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

### Load v0.1

```python
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(
    "tokenizer/zero_ne_tokenizer.json"
)

text = "नेपाल हाम्रो देश हो।"
encoded = tokenizer.encode(text)

print("Tokens:", encoded.tokens)
print("Token IDs:", encoded.ids)

decoded = tokenizer.decode(encoded.ids)
print("Decoded:", decoded)
```

### Load v0.2

```python
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(
    "tokenizer/zero_tokenizer_v02.json"
)

text = "Artificial intelligence and language technology."
encoded = tokenizer.encode(text)

print("Tokens:", encoded.tokens)
print("Token IDs:", encoded.ids)

decoded = tokenizer.decode(encoded.ids)
print("Decoded:", decoded)
```

## Reproduce v0.2 Training

Download the dataset:

```bash
python data/download_dataset.py
```

Train the tokenizer:

```bash
python tokenizer/train_tokenizer_v02.py
```

The dataset is saved locally at `data/raw/tinystories.txt`. The trained tokenizer is saved at `tokenizer/zero_tokenizer_v02.json`. The dataset is not committed to this repository.

## Testing

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

The current test suite contains six tests covering:

- v0.1 Nepali text round-trip
- v0.1 special token IDs
- v0.1 vocabulary size
- v0.2 text round-trip
- v0.2 special token IDs
- v0.2 vocabulary size

Latest locally reported result: **6 tests passed**. These tests verify basic tokenizer behavior, not downstream language-model performance.

## Local API

The local development API loads the v0.1 Nepali tokenizer.

Start the server:

```bash
python api/tokenize.py
```

Default address: `http://127.0.0.1:8766`

### Health check

```bash
curl http://127.0.0.1:8766/health
```

### Tokenization request

```bash
curl -X POST http://127.0.0.1:8766/api/tokenize \
  -H "Content-Type: application/json" \
  -d '{"text":"नेपाल हाम्रो देश हो।"}'
```

The API returns the input text, token pieces and IDs, token offsets, Unicode grapheme information, decoded text, round-trip comparison, vocabulary size, and special token IDs.

This API is intended for local research and development, not production deployment.

## Repository Structure

```text
zero-nepali-tokenizer/
├── api/
│   └── tokenize.py
├── data/
│   └── download_dataset.py
├── evaluation/
├── inference/
├── model/
├── tests/
│   ├── test_tokenizer.py
│   └── test_tokenizer_v02.py
├── tokenizer/
│   ├── train_ne_tokenizer.py
│   ├── train_tokenizer.py
│   ├── train_tokenizer_v02.py
│   ├── zero_ne_tokenizer.json
│   ├── zero_tokenizer.json
│   └── zero_tokenizer_v02.json
├── training/
├── generate.py
├── requirements.txt
└── README.md
```

## Dependencies

```text
tokenizers==0.22.2
regex==2026.1.15
datasets==5.2.0
```

## Research Status

ZERO Nepali Tokenizer is an ongoing language technology research project.

Current work focuses on:

- Nepali tokenization
- Unicode text handling
- Byte-Level BPE experiments
- Dataset preparation
- Tokenizer evaluation
- Language technology for underrepresented languages

Further evaluation is required for vocabulary coverage, segmentation quality, linguistic performance, and downstream language-model applications.

## Dataset Attribution

The v0.1 tokenizer was trained using processed Nepali Wikipedia content. Wikipedia content is subject to applicable Creative Commons licensing and attribution requirements. Licensing and redistribution obligations for the trained tokenizer artifact require separate review.

The v0.2 tokenizer was trained using the `roneneldan/TinyStories` dataset. Review the dataset's source page and license before redistributing dataset content or derived materials.

## ZEROAILAB

Building language technology for Nepali and other underrepresented languages.

https://github.com/ZEROAILAB


## Visual Research Atlas

Original tokenizer and corpus research diagrams. These describe proposed architecture, source governance, evaluation, and investor-demo design; they do not claim that the planned datasets have been downloaded or that training benchmarks have been passed.

<table>
<tr>
<td width="50%">
<a href="assets/diagrams/01-corpus-pipeline.svg"><img src="assets/diagrams/01-corpus-pipeline.svg" alt="ZERO corpus pipeline" width="100%"/></a>
<strong>01 · Corpus pipeline</strong>
</td>
<td width="50%">
<a href="assets/diagrams/02-knowledge-sector-map.svg"><img src="assets/diagrams/02-knowledge-sector-map.svg" alt="Knowledge sector map" width="100%"/></a>
<strong>02 · Knowledge sector map</strong>
</td>
</tr>
<tr>
<td>
<a href="assets/diagrams/03-language-bridge.svg"><img src="assets/diagrams/03-language-bridge.svg" alt="Multilingual language bridge" width="100%"/></a>
<strong>03 · Nepali, Romanized Nepali, English and Indic language bridge</strong>
</td>
<td>
<a href="assets/diagrams/04-two-training-tracks.svg"><img src="assets/diagrams/04-two-training-tracks.svg" alt="Two training tracks" width="100%"/></a>
<strong>04 · Pretraining and assistant-behavior tracks</strong>
</td>
</tr>
<tr>
<td>
<a href="assets/diagrams/05-quality-and-rights-gates.svg"><img src="assets/diagrams/05-quality-and-rights-gates.svg" alt="Data quality and rights gates" width="100%"/></a>
<strong>05 · Quality and rights gates</strong>
</td>
<td>
<a href="assets/diagrams/05-tokenizer-evaluation-matrix.svg"><img src="assets/diagrams/05-tokenizer-evaluation-matrix.svg" alt="Tokenizer evaluation matrix" width="100%"/></a>
<strong>06 · Tokenizer evaluation matrix</strong>
</td>
</tr>
<tr>
<td>
<a href="assets/diagrams/06-investor-tasting-benchmark.svg"><img src="assets/diagrams/06-investor-tasting-benchmark.svg" alt="Investor tasting benchmark" width="100%"/></a>
<strong>07 · Investor tasting benchmark</strong>
</td>
<td>
<a href="assets/diagrams/01-zero-corpus-architecture.svg"><img src="assets/diagrams/01-zero-corpus-architecture.svg" alt="ZERO corpus architecture" width="100%"/></a>
<strong>08 · Corpus architecture overview</strong>
</td>
</tr>
</table>

## Batch 01 Download Package

The first pinned acquisition batch is documented in [BATCH01_DOWNLOAD_GUIDE.md](BATCH01_DOWNLOAD_GUIDE.md). It includes a dry-run-first downloader at [scripts/download_expansion_batch01.py](scripts/download_expansion_batch01.py). The downloader writes only into `data/raw/expansion_2026_12/batch01/` and does not modify existing corpus files.

**Batch 01 is not downloaded or approved for training yet.** Run the local inventory first, review the guide and rights notes, then explicitly pass `--download` to start the transfer.

## Corpus Expansion Strategy

Read the [ZERO Corpus Expansion Plan](CORPUS_EXPANSION_PLAN_2026-12.md) for the 1B-model token target, new-source research, 35 GB additive intake plan, dataset rights gates, non-destructive acquisition workflow, tokenizer evaluation, and bilingual investor tasting prompts. This document is a plan; candidate sources are not automatically approved for training.

## ZERO Corpus Research Atlas

Original tokenizer and corpus research diagrams:

| Diagram | Focus |
|---|---|
| ![Corpus architecture](assets/diagrams/01-zero-corpus-architecture.svg) | [Corpus architecture](assets/diagrams/01-zero-corpus-architecture.svg) |
| ![Knowledge sector map](assets/diagrams/02-knowledge-sector-map.svg) | [Knowledge sector map](assets/diagrams/02-knowledge-sector-map.svg) |
| ![Two training tracks](assets/diagrams/03-two-training-tracks.svg) | [Pretraining vs assistant behavior](assets/diagrams/03-two-training-tracks.svg) |
| ![Rights and quality gates](assets/diagrams/04-rights-and-quality-gates.svg) | [Dataset rights and quality gates](assets/diagrams/04-rights-and-quality-gates.svg) |
| ![Tokenizer evaluation matrix](assets/diagrams/05-tokenizer-evaluation-matrix.svg) | [Tokenizer evaluation matrix](assets/diagrams/05-tokenizer-evaluation-matrix.svg) |
| ![Investor tasting benchmark](assets/diagrams/06-investor-tasting-benchmark.svg) | [Investor tasting benchmark](assets/diagrams/06-investor-tasting-benchmark.svg) |

## ZERO Nepali Corpus Initiative

The next phase is a source-audited Nepali text collection and tokenizer release. Dataset collection and future ZERO-1B model-training mixtures are maintained as separate projects. This repository records tokenizer-training sources and their provenance; it does not claim that every public web page is licensed for training.

### Dataset governance

- Registry: `data/registry/datasets.csv`
- Source evidence: `data/registry/sources.csv`
- Rights policy: `DATASET_RIGHTS_POLICY.md`
- Registry validator: `python data/registry/validate_registry.py`

All newly discovered sources begin as `REVIEW_REQUIRED`. Do not include them in a tokenizer-training manifest until the exact source version, license, intended training rights, privacy review, and provenance evidence have been checked. A dataset's availability on the internet or on a dataset platform is not blanket permission for commercial model training or redistribution.

### Export token IDs

After selecting a reviewed tokenizer artifact, export its vocabulary and IDs:

```bash
python tokenizer/export_vocab.py --version zero-ne-v0.1 --tokenizer tokenizer/zero_ne_tokenizer.json --output tokenizer/releases/zero_ne_v0.1_vocab.csv
```

The CSV contains the tokenizer version, tokenizer artifact SHA-256, token ID, and token string. Token IDs are meaningful only for the exact tokenizer artifact and version that generated them. Never combine token IDs from different tokenizer versions as if they were interchangeable.

### Corpus storage

Raw and processed corpus files are intentionally excluded from Git by default. Keep source dumps in controlled storage and publish manifests, checksums, scripts, and documentation. Only redistribute source text when its license or written permission explicitly allows it.
