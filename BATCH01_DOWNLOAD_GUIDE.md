# ZERO corpus expansion — Batch 01

**Status:** download-ready candidate batch; not yet downloaded or approved for model training. All transfers are isolated under data/raw/expansion_2026_12/batch01/. Existing corpus files are never changed.

## Selected batch

| Source | Pinned revision | Dataset-page size | Purpose |
|---|---|---:|---|
| [FineWeb2 Nepali npi_Deva](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/v2.1.1/data/npi_Deva/train) | v2.1.1 | 6.22 GB | Nepali base-model pretraining candidate; 4,888,163 documents and 25.13 GB UTF-8 text before compressed storage |
| [FineWeb-Edu sample 10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/v1.0.0/sample/10BT) | v1.0.0 | 28.5 GB | English educational pretraining candidate; Parquet sample |
| [Aya Collection Nepali split](https://huggingface.co/datasets/CohereLabs/aya_collection_language_split/tree/e87b2ce6fc2f371741583b871a7517940ade7983/nepali) | e87b2ce6fc2f371741583b871a7517940ade7983 | 1.49 GB | Nepali instruction/SFT candidate; train for tuning, validation/test held out |

**Nominal dataset artifact total: about 36.21 GB.** These are repository/Parquet storage sizes, not a guarantee of 36.21 GB of extracted plain text. FineWeb2 reports 25.13 GB UTF-8 text and 6.22 GB compressed disk size for the Nepali subset. This is a transfer target, not the final clean-text volume.

## 1B model data target

The Chinchilla compute-optimal study found that model size and token count should scale together under its compute assumptions. The common approximate rule is 20 training tokens per parameter, or around **20 billion tokens for a 1B model**. It is a planning reference, not a universal law. The number of tokens must be measured with ZERO's tokenizer. Raw GB is not a reliable token-count substitute.

The current plan uses 1B–5B measured tokens for an initial compute-limited experiment, with 10B–20B as a longer-term target if quality and compute allow.

## Rights and use gates

- FineWeb2 and FineWeb-Edu list ODC-By 1.0 and derive from Common Crawl. Review ODC attribution, Common Crawl terms and underlying page rights for the intended commercial model use.
- Aya Collection lists Apache-2.0 at dataset level. Still inspect provenance, privacy and intended-use requirements.
- Downloading files is not legal approval for commercial model training.
- Keep all files quarantined until source-level rights, quality and document-level duplicate checks pass.
- Use Aya train shards for SFT; hold validation and test out of training.

## Mac download procedure

Run from the cloned zero-nepali-tokenizer repository.

### 1. Inventory existing raw corpus

This reads source files and writes a separate JSONL report:

```bash
python3 data/manifests/inventory_existing.py \
  --root data/raw \
  --output data/manifests/existing_raw_inventory.jsonl
```

If your 14.77 GB corpus is outside data/raw, pass its actual directory to --root. Do not move it.

### 2. Install dependency

```bash
python3 -m pip install -U "huggingface_hub[hf_transfer]"
```

### 3. Preview

```bash
python3 scripts/download_expansion_batch01.py \
  --existing-inventory data/manifests/existing_raw_inventory.jsonl
```

### 4. Download to the isolated quarantine directory

After confirming the inventory points at the correct existing corpus:

```bash
python3 scripts/download_expansion_batch01.py \
  --existing-inventory data/manifests/existing_raw_inventory.jsonl \
  --download
```

The script requires 45 GiB free space by default. **80 GiB free is recommended** for downloads plus later extraction, cleaning and duplicate analysis.

## What the script does

- Uses pinned dataset revisions, not a moving main branch.
- Downloads only the listed Nepali FineWeb2 subset, FineWeb-Edu 10BT Parquet sample, and Aya Nepali split.
- Writes only below data/raw/expansion_2026_12/batch01/.
- Computes SHA-256 for downloaded files and writes data/manifests/expansion_batch01_downloads.jsonl.
- Flags exact whole-file SHA-256 matches against an existing inventory if one is supplied.
- Does not overwrite, delete, merge, clean, or train on any data.

**Limitation:** whole-file hashing cannot detect repeated articles stored inside different Parquet files or across text formats. Document-level exact and near-duplicate detection is still required before training.

## Batch 02

After Batch 01 is inventoried, curate specialist sources with explicit source and commercial-use review: Nepali public laws/policies/statistics, agriculture, economics, vetted health reference, mathematics, programming/code, engineering, history and rights-cleared literature. Do not fill category quotas with unlicensed scraped news or books.
