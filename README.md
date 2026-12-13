# DL4NLP

Deep Learning for NLP labs and group project.

**Group members:** Wissem Houria Amar, Dominika Chojnacka, Antoni Dluzewski, Zakaria Soualah Mohammed

---

## Project: a small-scale reproduction of *Sequence to Sequence Learning with Neural Networks*

**Paper:** I. Sutskever, O. Vinyals, Q. V. Le, *Sequence to Sequence Learning with Neural Networks*, NeurIPS 2014 ([arXiv:1409.3215](https://arxiv.org/abs/1409.3215)).

**Proof of concept:** [project/poc.ipynb](project/poc.ipynb)

### What the paper claims

1. **Encoder-decoder with a fixed-size vector.** An encoder LSTM reads the whole source sentence and compresses it into one fixed-size vector `v` (its final hidden and cell states). A second LSTM, the decoder, generates the translation from `v` alone. There is no attention.
2. **Reversing the source sentence helps.** Feeding the source words in reverse order (`c b a` instead of `a b c`), without reversing the target, makes training much easier. On WMT'14 English→French, test perplexity fell from 5.8 to 4.7 and BLEU rose from 25.9 to 30.6.
3. **Beam search decodes well.** A simple left-to-right beam search works, and a beam of size 2 already gives most of the benefit.
4. **The sentence vectors are meaningful.** `v` is sensitive to word order ("John loves Mary" ≠ "Mary loves John") and fairly insensitive to active vs passive voice.

### Why reversal is supposed to help: the "minimal time lag"

Picture the input as one timeline: the source words, then `<EOS>`, then the target words.

- **Forward:** `a b c <EOS> α β γ`. Every source word is the same distance (T+1 steps) from its translation, so the gradient always has to travel the whole sentence.
- **Reversed:** `c b a <EOS> α β γ`. Now `a` sits right next to `α`. The *average* distance is unchanged, but the *shortest* one drops to 2.

Those few short dependencies let the encoder and decoder start "communicating" early in training, and the longer dependencies become learnable after that.

### What we did

The paper trained a 384M-parameter, 4-layer LSTM on 12M sentence pairs for about 10 days per model on 8 GPUs. We had a laptop CPU, so the full experiment was out of reach (we estimated 1–2 years). We kept the same data source and the same ideas, but scaled everything down:

| | Paper | Our proof of concept |
|---|---|---|
| Data | WMT'14 En→Fr, 12M pairs | WMT'14 En→Fr, 60k pairs of 3–15 tokens (Europarl part) |
| Vocabulary | 160k source / 80k target | 8k / 8k |
| Model | 4 layers × 1000 cells, 384M params | 2 layers × 256 cells, ~8.3M params |
| Optimiser | SGD, lr 0.7, 7.5 epochs | Adam, lr 1e-3, 4 epochs, dropout 0.2 |
| Kept from the paper | | U(−0.08, 0.08) init, gradient clipping at 5, length bucketing, `<eos>` as the decoder's start symbol, beam search |
| Not reproduced | | 5-model ensembles, SMT rescoring |
| Training time | ~10 days per model | ~25–35 min per model on CPU |

The notebook is organised in 11 sections:

1. **Compute budget:** why the full experiment is infeasible for us.
2. **Data:** loading WMT'14 by streaming from Hugging Face, filtering, tokenising, and exploring it.
3. **The minimal time lag:** a diagram of why reversal shortens dependencies.
4. **Toy experiment (our addition):** a synthetic "translation" task (each symbol maps through a secret dictionary) that isolates the effect of reversal with nothing else changing.
5. **The model:** the `Seq2Seq` class and a table mapping each choice to the paper.
6. **Training:** two identical models, one with forward and one with reversed source.
7. **Decoding and BLEU:** greedy decoding, beam search (B = 1, 2, 5, 12), and our own corpus BLEU.
8. **BLEU by sentence length** (the paper's Figure 3).
9. **Sentence vectors (the paper's Figure 2):** PCA of `v` for word-order and active/passive probe sentences, compared with a **bag-of-words baseline (our addition)**, which by construction cannot tell "the commission supports the parliament" from "the parliament supports the commission".
10. **Out-of-domain check** on short sentences from newstest2014, the paper's real test set.
11. **Compute comparison**, paper vs our run.

### What we found

| | Forward source | Reversed source |
|---|---|---|
| Test perplexity (ours) | 22.42 | 22.34 |
| Test perplexity (paper) | 5.8 | 4.7 |
| Greedy BLEU, 2,000 test sentences | 5.71 | 5.74 |
| Best beam BLEU, first 1,000 sentences | 6.25 (B = 2) | 6.36 (B = 5) |
| Paper BLEU, single LSTM, B = 12 | 26.17 | 30.59 |
| Greedy BLEU, out-of-domain newstest2014 | 1.39 | 0.95 |

What this tells us:

- **The architecture works at small scale.** An 8M-parameter encoder-decoder learns to produce reasonable French for short parliamentary sentences, using only the fixed vector `v`.
- **The reversal benefit is barely visible in our setting.** Reversed beats forward only by a hair on perplexity and BLEU. This fits the paper's own explanation: reversal helps most with *long* sentences, and ours stop at 15 tokens (mean ~10), so the time lag in the forward model is never very large. The toy experiment in section 4 is the cleaner test of the idea, because it removes every other source of variation (see its learning-curve and per-position accuracy plots).
- **Beam search helps a little, and small beams are enough.** Going from greedy to B = 2 or 5 adds about 0.5–0.8 BLEU; B = 12 does not add more.
- **Absolute numbers are not comparable with the paper.** Different vocabulary, test set, sentence lengths, and a model about 47× smaller. We compare *directions* of effects, not values.
- **Out of domain, the model fails.** On news text, 14% of source words are unknown (vs 2% in-domain), and BLEU drops to about 1. This shows why the paper needed 12M pairs and a much bigger model.
- **The probe sentences expose the model's limits.** The LSTM vectors do separate word order where bag-of-words cannot, but the model's actual translations of those probes are often wrong (it tends to output "la commission ... la commission"), which is expected from 60k training pairs.

### Repository layout

```
project/
├── 1409.3215v3.pdf              # the paper
├── poc.ipynb                    # the proof-of-concept notebook (with outputs)
└── poc_artifacts/
    ├── wmt14_short_subset.jsonl # our cached 64k-pair WMT'14 subset
    ├── ntst14.jsonl             # cached newstest2014 (3,003 sentences)
    ├── forward.pt               # trained forward-source model + training history
    └── reversed.pt              # trained reversed-source model + training history
```

### Running the notebook

Requirements: `torch`, `datasets`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`.

Run [project/poc.ipynb](project/poc.ipynb) from inside the `project/` folder so it finds `poc_artifacts/`. Because the data and trained checkpoints are cached there, a full run takes a few minutes and skips training. To retrain from scratch, set `RETRAIN = True` in the config cell (about an hour on a 4-core CPU; a CUDA GPU is used automatically if available). Setting the environment variable `POC_SMOKE_TEST=1` runs a tiny end-to-end version for checking that everything works.
