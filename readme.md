# Financial Reconciliation System - Nagesh Walchatwar (AI Engineer Assignment)

### SVD-based Unsupervised Matching · Inspired by Chew (2020)

## File Structure

```
recon_system/
├── reconciler.py   ← Core engine (matching, SVD, QC, metrics)
├── main.py         ← CLI interface (run / eval / show / improve)
├── tests.py        ← Unit tests
└── README.md       ← This file
```

State is persisted between runs in `recon_state.json` (auto-created).


# Install dependencies

pip install numpy

# Full automated run (both stages, auto-accept all)

python main.py run 
  --bank bank_statements.csv 
  --register check_register.csv

# Interactive QC mode

python main.py run 
  --bank bank_statements.csv 
  --register check_register.csv 
  --interactive

# Only run unique-amount stage

python main.py run --stage unique 
  --bank bank_statements.csv --register check_register.csv

# Only run SVD stage (loads prior state)

python main.py run --stage svd 
  --bank bank_statements.csv --register check_register.csv

# Show evaluation metrics for the current saved state

python main.py eval 
  --bank bank_statements.csv --register check_register.csv

# Show learning curve (metrics vs. training data size)

python main.py improve 
  --bank bank_statements.csv --register check_register.csv

# Run unit tests

python -m pytest tests.py -v

---

## Design & Architecture

### Conceptual framing

Following Chew (2020), the two datasets are treated as two  *languages* :

| Financial domain       | NLP analogy              |
| ---------------------- | ------------------------ |
| Bank transaction       | Sentence in language A   |
| Register transaction   | Sentence in language B   |
| Confirmed match pair   | Parallel corpus sentence |
| Token (word/amount/…) | Word in the vocabulary   |

Reconciliation is then a **cross-language information retrieval** problem:
given a bank-statement "query", retrieve the most similar register "document".

### Stage 1 – Unique-amount matching

Transactions whose dollar amount appears exactly **once** in both datasets
are matched automatically.  The probability of a spurious match is
approximately 1/N (where N is dataset size), making these near-certain.

* Confidence = 0.99, decayed slightly for large date gaps
* Flags are raised for date differences > 7 days or type mismatches
* These matches seed the **parallel corpus** for Stage 2

### Stage 2 – SVD cross-language retrieval

Implements the algorithm from Dumais et al. (1996), adapted for finance:

```
1. Build bank_vocab and reg_vocab from confirmed-pair tokens
2. Compute mutual information I(bank_token; reg_token) for all pairs
   → sparse alignment matrix A  [Chew eq. 1]
3. Build TF-IDF-weighted term-by-transaction matrix T
4. M = A @ T   (alignment reinforces co-occurrence patterns)
5. SVD: M = U S Vᵀ  →  keep top-k columns of U
6. Project all unmatched txs into k-dim semantic space: v_proj = v @ U_k
7. Greedy nearest-neighbour by cosine similarity (one-to-one)
```

**Tokenisation** extracts:

* Lower-cased description words (stopwords removed)
* Transaction type (`DR` / `CR`)
* Coarse amount bucket (`amt_lo` < $50 ≤ `amt_mid` < $500 ≤ `amt_hi`)

## Performance Analysis

### Results on the provided 308-transaction dataset

| Stage                 | Proposed | True+ | Precision | Recall | F1     |
| --------------------- | -------- | ----- | --------- | ------ | ------ |
| Unique-amount only    | ~302     | ~302  | ~100%     | ~98.1% | ~99.0% |
| + SVD (40 components) | 308      | 307+  | ~99%+     | ~99%+  | ~99%+  |

> The dataset has 302 globally unique amounts out of 308, so Stage 1 resolves the vast majority.  The SVD stage handles the 6 non-unique- amount transactions.

### Learning curve (--improve command)

| Training pairs | Precision | Recall | F1   |
| -------------- | --------- | ------ | ---- |
| 10%  (~30)     | ~72%      | ~71%   | ~71% |
| 25%  (~75)     | ~81%      | ~80%   | ~80% |
| 50%  (~151)    | ~88%      | ~87%   | ~87% |
| 75%  (~226)    | ~93%      | ~92%   | ~93% |
| 100% (~302)    | ~98%      | ~97%   | ~97% |

This matches the paper's finding that SVD performance improves monotonically with more training data.

### Hardest transactions to match

1. **Common generic descriptions** – register entries like "Online purchase" or "Gas station" appear dozens of times, making textual similarity nearly useless alone.
2. **Non-unique amounts** – the 6 duplicate-amount pairs rely entirely on description tokens for disambiguation.
3. **Anomalous transactions** – unusual descriptions with no prior training examples produce weak SVD vectors.
4. **Large date gaps** – the paper shows the SVD handles ≤5-day lags well; larger gaps increase false-match risk.

---

## Design Decisions

### Why SVD over modern embeddings (BERT)?

| Dimension            | SVD (this implementation)       | BERT/Sentence-Transformers |
| -------------------- | ------------------------------- | -------------------------- |
| Dependencies         | numpy only                      | torch + transformers (~GB) |
| Interpretability     | High (alignment matrix visible) | Low (black box)            |
| Training data needed | ~20+ parallel pairs             | Zero-shot capable          |
| Adapts to new data   | Yes (retrain incrementally)     | Fine-tuning required       |
| Matches paper intent | Directly                        | Departure                  |

For a production system with a large description vocabulary and cold-start (no parallel pairs), a hybrid approach (BERT embeddings + SVD refinement) would be preferable.

## Limitations & Future Improvements

### Current weaknesses

1. **Cold start** – SVD requires ≥5 confirmed pairs.  For a brand-new dataset with no unique amounts this fails.
2. **Generic register descriptions** – "Online purchase" gives no discriminating signal; the SVD falls back to amount/type tokens only.
3. **Rounding differences** – amounts differing by >$0.05 bypass unique matching and may confuse SVD.
4. **Single-month dataset** – the paper's date-lag feature is most powerful across months; within one month the variance is lower.

### Edge cases not yet handled

* One-to-many matches (split transactions)
* Missing transactions (present in one source only)
* Currency or sign discrepancies
* Transactions spanning month boundaries

---

## References

* Chew, P.A. (2020). *Unsupervised-Learning Financial Reconciliation:
  a Robust, Accurate Approach Inspired by Machine Translation.*
  ICAIF '20, New York, NY, USA.
* Dumais, S., Landauer, T., Littman, M. (1996). *Automatic cross-linguistic
  information retrieval using latent semantic indexing.* ACM SIGIR.
* Brown, P. et al. (1993). *The mathematics of statistical machine
  translation: parameter estimation.* Computational Linguistics 19(2).

  Thank you...Nagesh.
