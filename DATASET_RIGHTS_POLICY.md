# ZERO Dataset Rights and Licensing Policy

**Applies to:** data collected for ZERO Nepali tokenizer experiments and future ZERO language models.

## No blanket dataset license

The repository's software license does not license third-party text, audio, images, or metadata. Every dataset must be reviewed independently. ZERO will not label the combined corpus as openly licensed unless ZERO has the rights to distribute every included component under the stated terms.

## Required review before use

For each source and version, record:

1. Exact source URL, publisher/rightsholder, snapshot or release identifier, and retrieval date.
2. License name, version, and a durable link to the license or written permission.
3. Whether the terms permit access, collection, preprocessing, tokenizer training, model training, commercial use, and redistribution. These are separate questions.
4. Attribution, share-alike, notice, non-commercial, no-derivatives, database-right, and other conditions.
5. Privacy, personal-data, sensitive-data, and takedown considerations.
6. SHA-256 checksums for downloaded source files and a reproducible processing log.

If any material right is unknown, mark the record REVIEW_REQUIRED and exclude it from approved training manifests. If terms prohibit the intended use, mark BLOCKED.

## Tokenizer-specific note

A tokenizer vocabulary is derived from the text used to train it. Do not assume that publishing token strings or vocabulary files is automatically permitted merely because the source text was publicly accessible. Review the source terms and any applicable attribution or share-alike obligations before publishing a vocabulary artifact.

## Corpus packaging

The Git repository stores code, documentation, manifests, and small test fixtures only. Raw and processed corpora stay in controlled storage by default. Publish only datasets for which redistribution rights are documented. Keep an auditable manifest linking each training shard to source IDs and checksums.

## Approval

A record may be marked APPROVED only after a human rights review records the evidence and intended uses. This policy is an engineering control, not legal advice. Obtain qualified legal review for commercial release and cross-border distribution.
