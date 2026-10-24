# Attribution

This project uses data from the LittleCurriculum dataset.

- Dataset: LittleCurriculum
- Authors: littlelearner (Hugging Face organization)
- Source: https://huggingface.co/datasets/littlelearner/LittleCurriculum
- Paper: "LittleLearner: Language Models Under Pedagogically Controlled Knowledge Exposure", arXiv:2608.13545
- License: Open Data Commons Attribution License (ODC-By) v1.0, https://opendatacommons.org/licenses/by/1-0/
- Dataset revision inspected: 21f8a78de8c93a42cab1c0704b3ec984eba024f2

The dataset card states that the text is filtered from FineWeb-Edu. The FineWeb-Edu terms were not checked.

## What this project changes

- Reads Parquet shards `shard_00000` to `shard_00016` from the dataset.
- Splits documents by a hash of the `id` column.
- Converts the text to token ids with a byte-level BPE tokenizer trained on one shard.

The files `data/tokens/train.bin` and `data/tokens/val.bin` are derived from the dataset.
They are not committed.
Anyone who publishes them must keep this attribution and the ODC-By 1.0 notice.

## Simple Wikipedia

Run F2 continues pretraining on Simple Wikipedia.

- Dataset: pszemraj/simple_wikipedia_LM
- Source: https://huggingface.co/datasets/pszemraj/simple_wikipedia_LM
- Revision used: c2047fde9423c7c22e0064e5b6773d9be344c327
- Dataset card license: Apache-2.0
- Upstream text: Simple English Wikipedia, https://simple.wikipedia.org
- Upstream terms: https://simple.wikipedia.org/wiki/Wikipedia:Copyrights, fetched
  2026-10-21. That page licenses the article text under the GFDL and asks for
  attribution when the text is reused. It does not name CC BY-SA. Wikimedia's
  current site terms were not checked in this session.

The config used is `data` (cleaned). The cleaner in `data/wiki_prep.py` drops
markup lines, unwraps `[[link|label]]`, removes `<ref>` tags and comments, and
drops articles under 50 words.

`data/raw/wiki/` and `data/tokens/wiki/` are ignored by git and stay local.
Anyone who publishes them must keep this attribution.

## English Wikipedia

The wikien run pretrains on English Wikipedia text.

- Dataset: simple-pretraining/wikipedia_chunked
- Source: https://huggingface.co/datasets/simple-pretraining/wikipedia_chunked
- Revision used: b409d5b1d662a2d68ba6191378a0f4be02424b8c
- License: CC BY-SA 4.0 (Wikipedia article text). The dataset card names no
  license of its own.
- Upstream text: English Wikipedia, https://en.wikipedia.org
- License text: https://creativecommons.org/licenses/by-sa/4.0/

The dataset has one row per paragraph chunk. `data/wikien_prep.py` rebuilds each
article from its chunks, cleans it with the `data/wiki_prep.py` cleaner, drops
articles under 50 words and exact duplicates, and splits train and validation
by a hash of the article `id`.

`data/raw/wikien/`, `data/tokens/wikien/`, and `tokenizer/wikien/` are derived
from the dataset. Anyone who publishes them must keep this attribution and the
CC BY-SA 4.0 terms.
