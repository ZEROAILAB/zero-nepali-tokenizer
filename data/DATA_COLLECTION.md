# ZERO Nepali Data Engine: first source collection

## First source: AI4Bharat IndicCorp v2, Nepali split

- Dataset: https://huggingface.co/datasets/ai4bharat/IndicCorpV2
- Pinned source revision: `2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f`
- File: `data/ne.txt` (Nepali split, `npi_Deva`)
- Published file size: 14,773,136,386 bytes (about 14.8 GB)
- Published SHA-256: `620c57b23214ab72a8c659579f6d78dde1fbd24ffef78bf98aa833e85b354452`
- Dataset card states datasets created for this work are released under CC0.
- Registry status: `REVIEW_REQUIRED` until the exact source version, underlying data provenance, and intended commercial training use have been independently reviewed.

## Download

Run from the repository root on a machine with at least 17 GB free (20 GB recommended):

```bash
python3 data/collect_indiccorp_ne.py
```

The script downloads the pinned source, checks exact byte count and SHA-256, then saves it to:

`data/raw/quarantine/indiccorp_v2/ne.txt`

It does not put raw data in Git. The file is quarantined and must not enter tokenizer or model training until the registry's rights review is approved.

## Important separation

This is a raw source collection for the Nepali tokenizer/data project. A future ZERO-1B training mixture must have its own versioned manifest and selection review. Do not treat this raw file as the approved ZERO-1B training dataset.

## Next steps after download

1. Inspect a small sample for language, script, corruption, and source contamination.
2. Create a deterministic cleaning and deduplication pipeline that preserves original row IDs.
3. Generate per-shard checksums and statistics.
4. Record rejected rows and reasons; never silently discard data.
5. Only create an approved training manifest after the rights review is complete.
