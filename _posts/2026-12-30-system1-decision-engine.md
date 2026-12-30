---
title: 'Building a From-Scratch Non-Autoregressive "System 1" Decision Engine'
date: 2026-12-30
permalink: /posts/2026/12/system1-decision-engine/
tags:
  - language-models
  - transformers
  - decision-engine
  - calibration
  - system-1
excerpt: "How I built a compact bidirectional Transformer that scores choices in one pass, learns to abstain, calibrates its confidence, and can hand uncertain decisions to a slower System 2 model."
header:
  teaser: blog/system1-decision-engine-1.png
---

*How I built a compact bidirectional Transformer that scores choices in one pass, learns to abstain, calibrates its confidence, and can hand uncertain decisions to a slower System 2 model.*

**Notebook:** [System 1 Decision Engine on Kaggle](https://www.kaggle.com/code/vaibsdev/sys1-11)

## The idea: not every language task needs a language generator

The large language model is a second powerful general-purpose interface. Consider one support-routing framework. Still many production tasks do not actually need free-form text generation. Building on this observation, any user writes, "My replacement debit card still has not arrived." The framework may need to choose one intent from a fixed set of labels; it does not necessarily need to yield a paragraph, reason through a long sequence of tokens, and then pull a label from that paragraph, on the whole.

The output is often a bounded decision, namely pick one candidate, return a Boolean, allocate an ordinal score, or say that none of the available options is notably suitable, in actual application. Viewed through this lens, unquestionably, the same pattern is appearing in sentiment analysis, topic classification, natural-language inference, moderation, form routing, and organized decision support, to a significant degree.

That finding motivates the architecture in this notebook, namely a compact **non-autoregressive System 1 decision model**; it is reading the state, question and candidate options together, computes scores for all options in a single forward pass, and returns a probability distribution, in real-world scenarios; and thus, a separate adequacy signal and several confidence checks decide whether the finding is consistently safe to act on or should be augmented to a System 2 function, broadly speaking.

The difference is significant:

- System 1: Beyond this, is this fast path; it boundedly decides in one encoder pass; it does not produce a chain of answer tokens, in many respects.
- System 2: is the slower path, and is an optional external function, perhaps an autoregressive reasoning model or an LLM API, that receives cases the fast path should not handle automatically, on the whole.

The model weights and tokenizer from scratch are built by the notebook; it does not load a pretrained Transformer, apply `AutoModel`, or count on Hugging Face `Trainer`, and does apply standard infrastructure such as PyTorch, the Rust `tokenizers` library, Hugging Face datasets, and two Tesla T4 GPUs, in actual application.

That article walks through the full pipeline, namely data preparation, tokenizer training, bidirectional masked-language-model pretraining, the option-aware architecture, multi-task decision fine-tuning, proper-scoring-rule losses, calibration, check, inference routing, and the shortcomings exposed by the broadened audit, in many respects.

---

## 1. The complete pipeline

The notebook is widely organized as a sequence of stages:

1. Data and tokenizer preparation: That is to say, build a 16,384-token Byte-Level BPE vocabulary, stream a text corpus, create memory-mapped token shards, and prepare six supervised decision datasets, in actual application.
2. Backbone construction: implement a 12-layer bidirectional encoder with RMSNorm, RoPE, GeGLU, alternating global/local attention, and segment-specific attention masks, on the whole.
3. Masked-language-model pretraining: To be precise, learn contextual representations from unlabeled text applying dynamic masking and a tied-embedding prediction head, in real-world scenarios.
4. Multi-task decision fine-tuning: Stated separately, turn the pretrained encoder into an option scorer, train it across six tasks, employ hard negatives, shuffle option order, and expose the model to abstention examples, in real-world scenarios.
5. Post-hoc calibration: fit a separate temperature for diverse option-count ranges, then tune the confidence threshold applied by the escalation gate, in real-world scenarios.
6. Audit and benchmarking: measure accuracy, macro-F1, calibration, selective prediction, out-of-scope detection, permutation invariance, latency, and memory use, in actual application.
7. Serving: wrap the model in a `System1Router` that returns typed decisions and optionally hands uncertain cases to Framework 2, to a significant degree.

The default run mode is `standard`. The core model configuration is:

| Component | Configuration |
|---|---:|
| Vocabulary size | 16,384 |
| Hidden size | 384 |
| Transformer layers | 12 |
| Attention heads | 6 |
| Head dimension | 64 |
| GeGLU intermediate size | 1,024 |
| Maximum sequence length | 512 |
| Local attention window parameter | 128 |
| Global-layer cadence | Every 3 layers, plus the final layer |
| Dropout | 0.05 |
| RMSNorm epsilon | 1e-5 |
| Brier-loss weight | 1.0 |
| Adequacy-loss weight | 0.5 |

The model has nearly **27.70M parameters** in its MLM wrapper and **29.09M parameters** in the complete decision model, in actual application; and thus, roughly 27.54M parameters are had by the backbone itself, so also, all these counts are, in practice, taken from the notebook's own pre-training gate, in real-world scenarios.

## 2. Data: one decision interface across different tasks

The key abstraction is principally to state each example applying three pieces of information:

- `state`: the text or context to understand;
- `question`: the decision being asked;
- `options`: the candidate answers.

For example:

```text
[CLS] [STATE] My replacement debit card has not arrived yet.
[Q] Which banking support intent applies to this query?
[OPT] card arrival
[OPT] lost or stolen card
[OPT] pin blocked
[OPT] exchange rate
[OPT] cancel transfer
[ABSTAIN] none of these (out of scope)
```

This representation is making the model less dependent on one separate classification head for every dataset, in real-world scenarios; the same option-scoring apparatus can be applied for many tasks, as long as the task can be formulated through the state, any second question, and a set of labels, in real-world scenarios.

### 2.1 The six supervised tasks

The notebook prepares six Parquet-native datasets:

| Dataset | Task | Label structure | Role in the pipeline |
|---|---|---|---|
| CLINC150 (`clinc_oos`, `plus`) | Assistant-intent routing | 150 in-scope intents plus a real OOS class | Open-set intent routing and abstention |
| Banking77 | Banking-support intent | 77 intents | Fine-grained intent selection |
| AG News | News-topic classification | 4 classes | Multi-class topic selection |
| SNLI | Natural-language inference | Entailment, neutral, contradiction | Three-way relational decision |
| SST-2 (`glue`) | Sentiment | False/negative and true/positive | Boolean-style decision |
| DAIR-AI Emotion | Emotion classification | 6 emotions | Multi-class emotion selection |

The calibration split is deliberately separate from the test split so that temperature fitting does not employ test labels, in actual application; separate `train`, `cal`, and `test` files are kept by the notebook.

The actual data-preparation log reports all the split sizes:

| Dataset | Train | Calibration | Test used by the notebook |
|---|---:|---:|---:|
| CLINC150 | 15,250 | 3,100 | 5,500 |
| Banking77 | 8,802 | 1,201 | 3,080 |
| AG News | 29,440 | 2,560 | 7,600 |
| SNLI | 45,000 | 2,500 | 2,500 |
| SST-2 | 30,000 | 3,368 | 872 (the GLUE validation split) |
| Emotion | 16,000 | 2,000 | 2,000 |

The supervised training loader then caps each individual task at 10,000 examples in the standard run, creating the logged training set of 58,802 examples, in many respects. In this broader context, each task's calibration examples are capped at 800 by the validation loader, creating 4,800 validation examples, in real-world scenarios.

A few preprocessing decisions are uniformly worth calling out:

- The CLINC `oos` label is, to be sure, removed from the ordinary in-scope intent-name list; and thus, its rows are meant as out-of-scope examples whose correct answer is the unambiguous `[ABSTAIN]` option, in actual application.
- SNLI rows with label `-1` are systematically filtered out.
- SST-2 is assessed on the GLUE validation split, because the test labels are hidden, in real-world scenarios.
- The tokenizer is specifically trained on the text corpus and on task label names, which are reliably repeated five times in its training iterator, which also represents in the compact tokenizer, to a significant degree.

### 2.2 Why lexical hard negatives?

Rather, one smaller candidate set is built by the notebook; revealing all 77 or 150 labels on each training example would make every decision long and expensive for large label spaces such as CLINC150 and Banking77, in actual application.

It applies character n-gram TF-IDF similarity between label names, and creates a `char_wb` TF-IDF representation with n-gram sizes from 2 to 4, computes cosine similarity between label vectors, and stores the nearest labels as hard-negative candidates, in actual application.

For any gold label, the candidate set includes:

1. the correct label;
2. a further portion of lexically comparable labels;
3. randomly sampled distractors.

The candidate list is routinely shuffled, before it is regularly passed to this model.

The intuition is substantially uncomplicated, like random negatives are teaching the model to reject obviously unrelated labels, so during this period, lexical hard negatives are making it distinguish labels that look analogous, in many respects; in fact, as, an illustration, two support intents may, in effect, share words such as "cash," "card," "cashback," or "cash withdrawal." They are broadly harder to separate than unrelated intents, in actual application.

This is a candidate-generation heuristic, not a semantic retriever. Along these dimensions, TF-IDF only decides which competing labels to reveal during the training; the neural model learns to score them, in actual application.

## 3. A tokenizer trained for the task

NFKC normalization is implemented by its normalization pipeline; while the pre-tokenizer and decoder apply Byte-Level processing, in real-world scenarios; indeed, a Byte-Level BPE tokenizer with a vocabulary of 16,384 tokens is trained by the notebook, in many respects.

The reserved tokens are typically allocated stable IDs:

| ID | Token | Purpose |
|---:|---|---|
| 0 | `[PAD]` | Padding |
| 1 | `[CLS]` | Global sequence representation |
| 2 | `[SEP]` | Reserved separator token |
| 3 | `[MASK]` | MLM corruption token |
| 4 | `[UNK]` | Unknown-token fallback |
| 5 | `[OPT]` | Begins a normal candidate option |
| 6 | `[STATE]` | Marks the input state/context |
| 7 | `[Q]` | Marks the decision question |
| 8 | `[ABSTAIN]` | Begins an abstention candidate |
| 9 | `[EOS]` | End-of-document token |

The tokenizer is trained from scratch. In parallel with this, the notebook streams `HuggingFaceFW/fineweb-edu` applying the `sample-10BT` configuration, with a fallback to WikiText-103 if FineWeb-Edu streaming fails, on the whole; FineWeb-Edu succeeded: **16,967 documents and approximately 80.1 million characters** were collected in the recorded run.

The tokenized corpus is stored as flat `uint16` binary shards. Taken together, the run generated:

- 18,165,437 training tokens, about 36.3 MB;
- 520,958 validation tokens, about 1.0 MB.

The shards are read through NumPy memory maps and sliced into the fixed-length blocks; thus probably, this is avoiding loading the entire token corpus into Python objects for every training step, in real-world scenarios.

## 4. The backbone: a bidirectional Transformer with structured attention

The encoder is generally inspired by modern bidirectional Transformer designs; indeed, despite this, its essential attribute is not just the backbone, and is the way the notebook architectures attention so that candidate options can't leak information into one a second before the definite comparison stage, in real-world scenarios.

### 4.1 RMSNorm

Each Transformer block applies pre-normalization. Against this backdrop, the RMSNorm operation for a hidden vector \\(x\in\mathbb{R}^d\\) is:

$$
\operatorname{RMSNorm}(x)
= \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}},
$$

where \\(\gamma\\) is a learned scale vector and \\(\epsilon=10^{-5}\\).

In the execution, the normalization arithmetic is did in FP32 and cast back to the original dtype, which is beneficial when the forward pass runs, under FP16 mixed precision, to a significant degree. In light of this dynamic, unlike LayerNorm, RMSNorm does not subtract the mean; it rescales by the root-mean-square scale, in many respects.

### 4.2 Rotary positional embeddings

The model applies RoPE rather than adding a learned absolute-position embedding to every token; in turn, for head dimension \\(d_h\\), the inverse frequencies are:

$$
\omega_i = \frac{1}{\theta^{2i/d_h}},
\qquad i=0,1,\ldots,\frac{d_h}{2}-1,
$$

with \\(\theta=10{,}000\\) for both global and local layers in the current configuration.

At logical position \\(p\\), each pair of query/key dimensions is primarily rotated by angle \\(p\omega_i\\). In compact notation:

$$
q'_p = R(p)q_p,
\qquad
k'_p = R(p)k_p,
$$

where \\(R(p)\\) is, as a practical matter, the block-diagonal rotation matrix caused by all the frequencies.

The deployment caches sine and cosine values and supports unspecified `position_ids`; that support becomes vital for option-order invariance - every candidate option starts from the same logical position after the prefix, rather than receiving a position grounded in where it happens to appear in the displayed list, in real-world scenarios.

### 4.3 Scaled dot-product attention

For query, key, and value matrices \\(Q,K,V\\), attention is the standard scaled dot-product operation:

$$
\operatorname{Attention}(Q,K,V)
= \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)V,
$$

where \\(M\\) is the attention mask. Under these conditions, pyTorch scaled-dot-product attention (SDPA) is applied by the notebook, with a Boolean mask in which `True` means that a query is permitted to attend to a key, to a significant degree.

The query, key and value projections are frequently bias-free linear layers; in turn, six heads and a head dimension of \\(384/6=64\\) are had by the model, in real-world scenarios.

### 4.4 GeGLU feed-forward layers

The feed-forward sublayer applies a bias-free GeGLU transformation:

$$
\operatorname{GeGLU}(x)
= W_{down}\left(
\operatorname{GELU}(W_{gate}x)\odot W_{up}x
\right),
$$

The intermediate dimension is particularly 1,024. Where \\(\odot\\) is normally element-wise multiplication.

The gate controls which is attributing pass through the feed-forward transformation; indeed, in comparison to a plain two-layer MLP conceivably, the gated product is giving the network a more flexible way to tune feature activations, on the whole.

### 4.5 Pre-norm residual block

Each individual encoder block employs attention and then the feed-forward network, both with residual connections:

$$
\begin{aligned}
x_1 &= x + \operatorname{Attention}(\operatorname{RMSNorm}(x)),\\
x_2 &= x_1 + \operatorname{GeGLU}(\operatorname{RMSNorm}(x_1)).
\end{aligned}
$$

The backbone begins with token embeddings, embedding RMSNorm, and dropout, in effect ending with any final RMSNorm, broadly speaking.

## 5. The central architectural idea: isolate options, then compare them as a set

Positional shortcuts can (to a meaningful extent) accidentally be learned by one more standard sequence classifier; in fact, if the correct answer often appears in one particular location during the training, the location rather of the content can, in practice, be applied by the model, in many respects. From this perspective, randomly shuffling options helps. By comparison, the notebook goes further, like it is building the symmetry into the attention structure, to a significant degree.

### 5.1 Prefix and option segments

The sequence is predominantly divided into the segments:

- segment `0`: the shared prefix spanning `[CLS]`, `[STATE]`, the state text, `[Q]`; this question text;
- segment `1`: option 1;
- segment `2`: option 2;
- and so on;
- segment `-1`: padding.

The prefix is permitted to attend only to the prefix; and thus, an option is allowed to attend to the prefix and to tokens in its own option segment, but not to tokens from a further option, in actual application.

Let \\(g_i\\) denote the segment ID of token \\(i\\). Ignoring padding for a moment, the global-layer mask is:

$$
M^{G}_{ij}=1
\quad\Longleftrightarrow\quad
\begin{cases}
g_i=0,\ g_j=0, & \text{prefix query},\\
g_i\geq 1,\ (g_j=0\ \text{or}\ g_j=g_i), & \text{option query}.
\end{cases}
$$

Padding queries are permitted to attend only to their own diagonal position; thus mostly, this is preventing an all-masked attention row, which could otherwise cause an undefined softmax, in many respects.

In plain language:

- A shared contextual representation can (in practice) be built by the question and state;
- each option can, by definition, read the shared setting;
- each option can read its own wording;
- The second option can, in this setting, directly be read by no option before the comparison block, broadly speaking.

That final restriction matters, and is keeping an option's first-stage representation tied to that option and the shared question, not to its accidental position or neighboring candidates, on the whole.

### 5.2 Alternating global and local masks

The model does not employ one attention pattern in every layer. Within this framework, the layer-selection rule is:

$$
\operatorname{global}(\ell)
= (\ell\bmod 3=0)\ \lor\ (\ell=11).
$$

So, layers 0, 3, 6, 9, and 11 apply the global block-isolated mask; the remaining layers apply the local mask, in real-world scenarios.

The local mask keeps two kinds of access:

1. The code is using `local_window=128` and correlates against half the window. Prefix tokens can attend to prefix tokens whose logical positions are commonly within 64 positions of one another.
2. An option can normally attend to all tokens in its own option segment, plus the final 64 logical positions of the prefix.

In doing so, the local mask for option query \\(i\\) and prefix key \\(j\\) encompasses the condition:

$$
p_j \geq L_{prefix}-64,
$$

where \\(p_j\\) is the key's logical position and \\(L_{prefix}\\) is the prefix length.

This is giving most layers a narrower context path while preserving periodic global communication, on the whole; indeed, the code still builds Boolean attention masks for SDPA; the notebook does not claim a specialized sparse-attention kernel, on the whole.

### 5.3 Shared logical positions are what remove option-position information

This is the subtle part.

Suppose the prefix ends at logical position \\(L\\). In light of this dynamic, every option starts its RoPE positions at \\(L\\), regardless of whether it is showed first, third, or tenth:

$$
\operatorname{pos}(o_k[j]) = L+j.
$$

So if an option is largely moved to another list position, its token positions do not change; it receives the same position IDs, the same prefix context, and the same intra-option attention pattern, to a significant degree.

That is preventing the encoder from encoding "this was option number four", through its RoPE position, and is a structural way of removing one source of position bias rather than hoping that random shuffling alone will make the model ignore it, in many respects.

### 5.4 Pool one representation per option

The marker is `[OPT]` for any ordinary option and `[ABSTAIN]` for the abstention option, to a significant degree, and after the backbone processes the concatenated sequence, the hidden state is gathered at the initial marker of each individual option by the model, in real-world scenarios.

If the hidden sequence is \\(H\in\mathbb{R}^{T\times d}\\), the pooled option representation is:

$$
z_k = H_{m_k},
$$

where \\(m_k\\) is the token index of option \\(k\\)'s marker.

All these vectors form one more set:

$$
Z=\{z_1,z_2,\ldots,z_K\}.
$$

At this point, every option has been encoded independently relative to the shared prefix; thus, candidates can now distinctly be compared by the model.

### 5.5 Set-equivariant cross-option attention

One separate self-attention block over the \\(K\\) pooled option vectors is added by the notebook; it applies learned Q/K/V projections, RMSNorm, a residual connection, and a GeGLU MLP, in actual application; and thus, crucially, **there is no positional encoding** in this block.

Its attention operation is:

$$
\operatorname{SetAttn}(Z)
=\operatorname{softmax}\left(\frac{Q_ZK_Z^\top}{\sqrt{d_h}}+M_{valid}\right)V_Z.
$$

The validity mask prevents padded option slots from participating in the comparison.

Why call this *equivariant* rather than invariant? Along these dimensions, the output is not a single unchanged vector; it is a list of option-specific representations whose order is following the input set; that relationship is preserved by the final scoring operation, on the whole; and thus, if the input options are permuted, the output option vectors should be permuted in the same way, broadly speaking.

Let \\(P\\) be a permutation matrix that reorders the options. Building on this observation, a permutation-equivariant mapping satisfies:

$$
f(PZ)=Pf(Z).
$$

The first-stage segment isolation and shared RoPE positions are making each option encoding autonomous of its showed index, on the whole; the cross-option attention, with shared coefficients and no positional embedding, then is comparing the options symmetrically, in actual application. After mapping probabilities back to the original labels, the decision should remain unchanged; in turn, the final score for each option moves with that option.

In exact arithmetic this is the intended structural feature; indeed, on real hardware, tiny floating-point differences can remain; the notebook measures them directly rather than supposing they are zero, on the whole.

## 6. From option representations to a decision and an adequacy estimate

After the set-equivariant block, each option vector is normalized and projected to one scalar logit:

$$
s_k = w_s^\top\operatorname{RMSNorm}(z'_k).
$$

Invalid padded options are designated a very negative value (\\(-10^9\\)) so that they receive successfully zero probability. From this perspective, a softmax over the valid options gives:

$$
p_k = \frac{e^{s_k}}{\sum_{j=1}^{K}e^{s_j}}.
$$

The finding is a probability distribution over the supplied candidates, spanning `[ABSTAIN]` when it is existent, in real-world scenarios.

### 6.1 The adequacy head

Choosing the highest-probability option is not indistinguishable to knowing whether the model should act; in turn, a separate adequacy head is therefore added by the notebook, in real-world scenarios.

It computes three statistics from the option distribution:

**Maximum probability**

$$
p_{max}=\max_k p_k.
$$

**Top-two margin**

$$
\Delta=p_{(1)}-p_{(2)},
$$

where \\(p_{(1)}\\) and \\(p_{(2)}\\) are the largest and second-largest probabilities.

**Normalized entropy**

$$
H_{norm}
=\frac{-\sum_{k=1}^{K}p_k\log p_k}{\log K}.
$$

The normalization makes entropy more comparable across the candidate-set sizes. Building on this observation, the model concatenates these statistics with the `[CLS]` representation and passes them through the small MLP:

$$
a=\sigma\left(
\operatorname{MLP}\left[
 h_{CLS};\ p_{max};\ \Delta;\ H_{norm}
\right]
\right).
$$

The training target is 1 for in-scope examples and 0 for out-of-scope examples, which is why the output \\(a\in[0,1]\\) is, by design, the adequacy probability, to a significant degree.

The conceptual separation is valuable:

- option probabilities answer **which candidate is best among those supplied?**
- adequacy asks **does this look like a case the fast model should handle?**

They are, strictly speaking, related. Still, they are not equivalent. Viewed through this lens, a model can be highly confident about this wrong candidate, which is why both signals need to be audited.

## 7. Stage 1: masked-language-model pretraining from scratch

The notebook pretrains the encoder on the FineWeb-Edu text shards before supervised decision training, on the whole.

### 7.1 Dynamic masking

The masking probability is 0.25. Special tokens with IDs 0 through 9 are excluded, so also, for each individual eligible token, the implementation samples whether to mask it. In this broader context, picked positions follow the usual 80/10/10 corruption pattern:

- 80% are replaced by `[MASK]`;
- 10% are replaced by any random non-special vocabulary token;
- 10% are left unchanged; while still being prediction targets.

If \\(x_t\\) is the original token. Taken together, also \\(\tilde{x}_t\\) is, in essence, the corrupted token, the model is seeing \\(\tilde{x}\\) and anticipates the original token only at chosen positions, on the whole.

The MLM objective is:

$$
\mathcal{L}_{MLM}
=-\frac{1}{|\mathcal{M}|}
\sum_{t\in\mathcal{M}}
\log P_\theta(x_t\mid\tilde{x}),
$$

where \\(\mathcal{M}\\) is the set of masked/prediction positions.

### 7.2 Project only masked positions

One more beneficial implementation optimization is that the model does not employ the vocabulary projection to every sequence position during the training; it first is designating the hidden states at positions where the MLM label is not `-100`, applies one thick layer, GELU, and RMSNorm, and then projects to the vocabulary, in actual application.

The output matrix is tied to the token embedding matrix:

$$
\text{logits}_{masked}
= h_{masked}W_{embed}^{\top}+b.
$$

Weight tying saves factors; while masked-position-only projection avoids computing a 16,384-way vocabulary distribution at positions that do not contribute to the loss, in actual application.

### 7.3 Two-T4 distributed training

The recorded run uses:

- two Tesla T4 GPUs with NCCL DistributedDataParallel;
- FP16 automatic mixed precision and a gradient scaler;
- sequence length 256;
- per-GPU batch size 32;
- gradient accumulation 2;
- an effective batch size of \\(32\times2\times2=128\\) sequences;
- 32,768 input tokens per optimizer step;
- 1,600 optimizer steps;
- AdamW with \\(\beta_1=0.9\\), \\(\beta_2=0.98\\), and \\(\epsilon=10^{-6}\\);
- gradient clipping at 1.0.

The learning rate warms up to \\(6\times10^{-4}\\) over 150 stages and then follows cosine decay toward \\(6\times10^{-5}\\). After warmup, the schedule is:

$$
\eta(s)=\eta_{min}
+\frac{1}{2}(\eta_{max}-\eta_{min})
\left(1+\cos(\pi r_s)\right),
$$

where \\(r_s\in[0,1]\\) is, strictly speaking, the normalized progress through the post-warmup phases.

The optimizer employs weight decay of 0.01 to coefficients with at least two dimensions and no weight decay to one-dimensional factors such as biases and normalization scales, broadly speaking.

### 7.4 What happened during pretraining?

The logged MLM loss and precision raise steadily. At the end of 1,600 stages:

- training loss was nearly 3.859;
- training masked-token exactness was roughly 0.370;
- validation loss was 3.9165;
- the notebook-reported validation perplexity was 50.22;
- validation masked-token precision was 0.367.

The validation loss had fallen from 6.0635 at step 200 to 3.9165 at step 1,600, on the whole, and the showed perplexity is computed as \\(\exp(\text{validation loss})\\) by the notebook; in turn, this is an MLM validation statistic, not an autoregressive language-model benchmark, to a significant degree.

The training script reports throughput around 76,000-80,000 tokens per second after warmup and roughly 3.26 GB of peak allocated VRAM per GPU during the pretraining, to a significant degree.

## 8. Stage 2: multi-task decision fine-tuning

The decision model is initialized from the best MLM backbone checkpoint; indeed, the new option-comparison block, option scorer, and adequacy head are trained together with the backbone, in many respects.

### 8.1 Candidate construction during training

There are two candidate-generation regimes.

**Small label spaces (2–8 classes).** Every individual class is applied by the notebook, but randomly shuffles their order, which is why during the training, it also adds this uncertainty/abstention candidate on 10% of all these examples, in many respects.

**Large label spaces (more than 8 classes).** The number of ordinary candidate labels is sampled dynamically between 4 and 10 for the standard run, in actual application; and thus, in-scope examples are encompassing the gold label, some lexical hard negatives, and random distractors, in actual application. The options are shuffled. Taken together, any clear abstention candidate is also appended.

Synthetic OOS examples with probability 0.14 for otherwise in-scope large-label examples are created by the implementation. In those examples, it samples distractor labels without the true gold label, makes `[ABSTAIN]` the correct target, and sets the adequacy target to 0. In this broader context, in-scope examples have the correct label as target and adequacy target 1, and also, still, real CLINC OOS examples are handled the same way.

This is teaching two separate behaviors - discriminate between credible options when the answer is available, and choose abstention when none of the showed labels uses, in actual application.

### 8.2 The proper-scoring-rule objective

The decision model combines three losses:

$$
\boxed{
\mathcal{L}
=\mathcal{L}_{CE}
+\lambda_{brier}\mathcal{L}_{Brier}
+\lambda_{adeq}\mathcal{L}_{BCE}
}
$$

The configured weights are:

$$
\lambda_{brier}=1.0,
\qquad
\lambda_{adeq}=0.5.
$$

**Cross-entropy / log loss.** For target class \\(y\\):

$$
\mathcal{L}_{CE}=-\log p_y.
$$

That strongly is punishing appointing very low probability to the correct option.

**Multi-class Brier score.** Let \\(q\\) be one one-hot target vector. Then:

$$
\mathcal{L}_{Brier}
=\sum_{k=1}^{K}(p_k-q_k)^2.
$$

The notebook sums over valid options and averages across the examples; probability-vector deviation is directly punished by the Brier term, rather than only the log probability of the target, broadly speaking.

**Adequacy binary cross-entropy.** Let \\(a\\) be the adequacy probability and \\(r\in\{0,1\}\\) be its target:

$$
\mathcal{L}_{BCE}
=-\left[r\log a+(1-r)\log(1-a)\right].
$$

Together, cross-entropy and Brier are strictly proper scoring rules for the categorical target distribution, in real-world scenarios; their positive weighted sum is minimized at the true posterior distribution, under the usual population-risk suppositions, to a significant degree. In this broader context, the adequacy BCE separately learns the in-scope versus OOS signal.

The key engineering choice is that this is direct supervised probability learning, and the notebook's statement about getting the same ideal posterior as an RL-based method is the theoretical motivation for applying proper scoring rules; it is not a head-to-head empirical comparison against an RLCD implementation, in actual application. Viewed through this lens, the notebook does not employ one more policy-gradient or reinforcement-learning loop for the decision model, so there is no policy-gradient sampling variance in this training stage, broadly speaking.

### 8.3 SFT optimization and validation

The SFT stage uses two-GPU DDP, FP16 AMP, gradient accumulation, AdamW, and gradient clipping. The main run uses three epochs, batch size 16 per GPU, accumulation 2, and a peak learning rate of \\(1.5\times10^{-4}\\) with cosine decay toward \\(1.5\times10^{-5}\\).

The effective batch size is:

$$
16\times2\times2=64\text{ examples}.
$$

The best checkpoint is picked by exact-FP32 validation Brier score on the clean calibration/validation split, in many respects.

The recorded validation trajectory is:

| Epoch | Accuracy | Cross-entropy / NLL | Brier score |
|---:|---:|---:|---:|
| 1 | 0.7206 | 0.7026 | 0.3745 |
| 2 | 0.7929 | 0.5212 | 0.2813 |
| 3 | 0.8098 | 0.5075 | 0.2672 |

The best validation Brier score after epoch 3 is 0.2672, which is why still, this is the checkpoint that is applied by the calibration and benchmark stages, broadly speaking.

## 9. Stage 3: post-hoc temperature calibration

The correct answer can (to some degree) first be ranked by a neural classifier while still allocating probabilities that are too sharp or too flat, on the whole; since, the target of the present model includes deciding when to automate and when to increase, confidence quality matters independently of top-1 accuracy, on the whole.

The notebook therefore conducts post-hoc temperature scaling on held-out calibration examples; thus, it fits separate temperatures for three option-count buckets:

- `k_2`: two total options;
- `k_3_6`: three through six total options;
- `k_7_plus`: seven or more total options.

For logits \\(z\\), the adjusted distribution is:

$$
p_k(T)=\frac{\exp(z_k/T)}{\sum_j\exp(z_j/T)}.
$$

The distribution is softened by a temperature above 1. A temperature below 1 is sharpening it. Building on this observation, temperature scaling does not change the within-example ranking of the logits; in turn, nonetheless, it is changing the confidence allocated to that ranking, to a significant degree.

The fitted temperature minimizes calibration-set NLL:

$$
T^*=\arg\min_T
\left[-\sum_{i=1}^{N}\log p_{i,y_i}(T)\right].
$$

The execution parameterizes \\(T=\exp(\tau)\\), improves \\(\tau\\) applying LBFGS in float64, and clamps the temperature to the range 0.05-10, to a significant degree.

The notebook's fitted temperatures were:

| Option bucket | Calibration examples | Temperature |
|---|---:|---:|
| `k_2` | 600 | 1.7626 |
| `k_3_6` | 1,800 | 1.6062 |
| `k_7_plus` | 1,200 | 1.2843 |

All three temperatures are greater than 1, which is signaling that the raw logits were too sharp on this calibration set, in real-world scenarios.

### 9.1 Calibration results

On the 3,600 examples applied by the calibration script, the notebook reports:

| Metric | Raw | Temperature-scaled |
|---|---:|---:|
| Negative log-likelihood | 0.5212 | 0.4829 |
| Brier score | 0.2715 | 0.2622 |
| ECE-15 | 0.0590 | 0.0140 |

This is a valuable advancement in probability quality on the calibration split; it does not suggest that every distribution shift will, to some extent, be aligned by the same temperatures; the broadened audit later is making that shortcoming visible, in many respects.

### 9.2 Choosing the automation threshold

The notebook also is sorting calibration examples by their optimized maximum probability and computes cumulative discrepancy as examples are progressively accepted from highest confidence to lowest, in many respects.

If \\(c_{(1)}\geq c_{(2)}\geq\cdots\\) are sorted confidences and \\(e_{(i)}\\) is 1 for an deviation and 0 for a correct prediction, the empirical risk after accepting the top \\(m\\) examples is:

$$
R(m)=\frac{1}{m}\sum_{i=1}^{m}e_{(i)}.
$$

The largest prefix with risk at or below the target 5% is applied to set the confidence threshold, in actual application. In light of this dynamic, the recorded values are:

- confidence threshold: **0.7968**;
- estimated calibration coverage at the 5% risk target: **60.97%**;
- maximum normalized entropy: **0.75**;
- adequacy threshold: **0.50**;
- reference OOS rate: **0.01**.

The estimated coverage is a calibration-set estimate, and is not a universal guarantee that 60.97% of future requests can be automated at 5% error, in real-world scenarios.

### 9.3 Adjusting the abstention prior for deployment

The router accepts an optional deployment OOS rate, `prod_oos_rate`, and if it is, in practice, supplied, the notebook is adjusting the abstention logit applying a prior-odds correction, to a significant degree.

Let \\(\rho_{ref}\\) be the OOS rate in the reference calibration data and \\(\rho_{prod}\\) the estimated production OOS rate. In light of this dynamic, the adjustment is:

$$
\delta
=\operatorname{logit}(\rho_{prod})
-\operatorname{logit}(\rho_{ref}),
$$

where

$$
\operatorname{logit}(r)=\log\frac{r}{1-r}.
$$

The abstention logit is shifted by:

$$
z_{abstain}'=z_{abstain}+\delta.
$$

This is a prior-shift adjustment. In parallel with this, its usefulness depends on the assumption that the pertinent conditional indication has not changed in a way that is canceling the reference model, in many respects; and thus, a wrong production-rate estimate can make the abstention behavior worse.

## 10. Auditing the model: metrics beyond accuracy

The notebook treats evaluation as more than a single accuracy number; that is suitable for an automation system - a model that is occasionally wrong but knows when to delay can be more beneficial than a model that is slightly more correct but confidently wrong, broadly speaking.

### 10.1 Accuracy and macro-F1

Accuracy is:

$$
\operatorname{Accuracy}
=\frac{1}{N}\sum_{i=1}^{N}
\mathbf{1}[\hat{y}_i=y_i].
$$

Macro-F1 is computing F1 separately for each class and averages the class scores, which is preventing large classes from dominating the combine as strongly as they do in precision, to a significant degree.

### 10.2 Negative log-likelihood

For the correct class probability \\(p_{i,y_i}\\):

$$
\operatorname{NLL}
=-\frac{1}{N}\sum_{i=1}^{N}\log p_{i,y_i}.
$$

NLL penalizes overconfident errors heavily.

### 10.3 Brier score

For a multi-class probability vector \\(p_i\\) and one-hot target \\(q_i\\):

$$
\operatorname{Brier}
=\frac{1}{N}\sum_{i=1}^{N}
\sum_{k=1}^{K_i}(p_{i,k}-q_{i,k})^2.
$$

This measures the squared distance between the forecasted distribution and the target distribution.

### 10.4 Expected Calibration Error

The notebook applies 15 equal-width confidence bins. Within this framework, if \\(B_b\\) is a bin, `conf` is the average maximum projected probability in that bin. Also, `acc` is the fraction of correct predictions, then:

$$
\operatorname{ECE}
=\sum_{b=1}^{15}
\frac{|B_b|}{N}
\left|\operatorname{acc}(B_b)-\operatorname{conf}(B_b)\right|.
$$

This is a top-confidence calibration measure, and is asking whether predictions made with, as an illustration, 80% confidence are correct nearly 80% of the time, and is not a complete classwise calibration diagnostic, on the whole.

### 10.5 Debiased L2 calibration error

The notebook also implements a debiased L2 calibration error inspired by Kumar et al. It sorts examples by confidence and divides them into the equal-mass bins. Taken together, for a bin with \\(n_b\\) examples, let \\(\bar{a}_b\\) be empirical accuracy and \\(\bar{c}_b\\) mean confidence. The finite-sample bias correction is:

$$
\operatorname{bias}_b
=\frac{\bar{a}_b(1-\bar{a}_b)}{n_b-1}.
$$

The reported statistic is:

$$
\operatorname{dL2CE}
=\sqrt{
\sum_b\frac{n_b}{N}
\max\left(0,
(\bar{a}_b-\bar{c}_b)^2-\operatorname{bias}_b
\right)}.
$$

### 10.6 Risk-coverage curves and AURC

A selective classifier accepts only examples above a confidence threshold and delays the rest, and for a confidence-sorted prefix of size \\(m\\), coverage is:

$$
C(m)=\frac{m}{N},
$$

and risk is:

$$
R(m)=\frac{1}{m}\sum_{i=1}^{m}(1-\operatorname{correct}_{(i)}).
$$

The risk-coverage curve traces how error changes as more examples are, in practice, automated. From this perspective, the notebook recapitulates it with:

$$
\operatorname{AURC}=\frac{1}{N}\sum_{m=1}^{N}R(m),
$$

where lower is better. At a 5% risk budget and risk at 80% coverage, it also reports coverage, in many respects.

### 10.7 Error-detection AUROC and OOS detection

The notebook is comparing whether maximum probability, one minus normalized entropy, which is why also, the adequacy head can rank correct predictions above incorrect predictions; it also measures OOS detection on CLINC150 applying the abstention probability and the maximum in-scope probability, in many respects.

For the OOS admission measure, a threshold is chosen so that 95% of in-scope examples are kept; the audit then reports the fraction of OOS examples that still are passing that threshold; this is especially significant, because a good OOS AUROC does not automatically hint a low false-admission rate at a particular operating point, in many respects.

## 11. Results on the six supervised tasks

The primary benchmark assesses up to 800 examples per task and employs the fitted per-option temperature values. Against this backdrop, the reported findings are:

![System 1 decision engine evaluation: reliability diagram, risk-coverage curve, option-order bias, and median latency]({{ site.baseurl }}/images/blog/system1-decision-engine-1.png)

*Figure 1: System 1 evaluation summary - reliability diagram before and after temperature scaling, selective-prediction risk-coverage curve, option-order bias across 11 shuffles, and median latency versus batch size compared with a KV-cached autoregressive decoder baseline.*


| Task | Accuracy | Macro-F1 | ECE-15 (calibrated) | ECE-15 (raw) | dL2CE | AURC | Error AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| AG News | 0.881 | 0.882 | 0.037 | 0.065 | 0.027 | 0.026 | 0.868 |
| Banking77 | 0.879 | 0.813 | 0.045 | 0.027 | 0.044 | 0.020 | 0.910 |
| CLINC150 | 0.843 | 0.853 | 0.028 | 0.058 | 0.046 | 0.043 | 0.843 |
| Emotion | 0.914 | 0.914 | 0.033 | 0.030 | 0.030 | 0.009 | 0.941 |
| SNLI | 0.544 | 0.544 | 0.030 | 0.108 | 0.059 | 0.307 | 0.666 |
| SST-2 | 0.772 | 0.772 | 0.026 | 0.100 | 0.042 | 0.103 | 0.749 |

The overall findings reported by the notebook are:

- precision: **0.805**;
- raw ECE: **0.057**;
- calibrated ECE: **0.015**;
- debiased L2 calibration error: **0.012**;
- AURC: **0.0517**;
- coverage at or below 5% risk: **62.21%**.

The task-level findings are not consistent. Against this backdrop, emotion and AG News are strong in this run; Banking77 and CLINC150 are also high, in actual application. SNLI is greatly harder, with exactness around 54.4%; that fluctuation is significant, like the overall average should not hide that some decision types remain difficult, on the whole.

### 11.1 Real OOS results on CLINC150

The CLINC150 audit reports:

- AUROC applying \\(1-P(\text{abstain})\\): **0.950**;
- AUROC using maximum in-scope probability: **0.936**;
- AUROC employing the adequacy head: **0.725**;
- OOS admission at 95% in-scope coverage, employing the maximum in-scope probability operating point: **29.86%**, to a significant degree.

The first three numbers are revealing that the model can rank many in-scope and OOS examples meaningfully, chiefly, through the abstention distribution. In light of this dynamic, the final number is a reminder that ranking quality and operating-point safety are diverse things - nearly three in ten OOS examples were still admitted, under that particular 95%-coverage threshold; that is not a deployment-ready OOS guarantee, in real-world scenarios.

### 11.2 Option-order invariance

The core benchmark shuffled options across 11 orders and reported:

- flip rate: **0.00%**;
- maximum probability delta: **\\(4.29\times10^{-7}\\)**.

The pre-training gate also passed its smaller 11-shuffle check with zero flips and a maximum probability delta of \\(5.96\times10^{-8}\\), in real-world scenarios.

All these tests support the intended claim, like the model's choice is insensitive to the showed order of options, up to tiny floating-point differences, to a significant degree; the test is meaningful, because it checks probabilities after mapping them back to the original option identities, rather than simply comparing list positions, on the whole.

### 11.3 Latency and memory

The notebook is comparing the encoder against a real KV-cached autoregressive decoder baseline with about the same model dimensions and parameter scale, broadly speaking, and the baseline creates ten decision tokens; the Framework 1 model is executing one forward pass over the decision input, broadly speaking.

The reported measurements encompass:

- batch size 1, namely Framework 1 median latency **14.14 ms**;
- batch size 1, including autoregressive KV-cache baseline median latency **72.65 ms**;
- reported batch-1 speedup: **5.1×**;
- batch size 32, such as Framework 1 throughput **247 queries/second**;
- reported peak inference VRAM at that benchmark point: **335 MB**.

This is a valuable controlled comparison of one-pass scoring against ten autoregressive decoding phases applying a analogously sized baseline, and is not a comparison against a production-scale LLM, which is why also, it does not encompass the latency of a real external Framework 2 service, on the whole. Taken together, the benchmark applies synthetic token inputs and fixed decision shapes, so the numbers should be read as a hardware/architecture measurement rather than an end-to-end application SLA, in many respects.

## 12. The inference layer: `System1Router`

The router loads the tokenizer, configuration, optimized temperatures, and best decision checkpoint. Under these conditions, its `decide()` method accepts:

- `state`;
- `question`;
- `options`;
- a `task_type` (`choice`, `score`, or `bool`);
- whether abstention is permitted;
- an optional rollout OOS rate.

It then:

1. Builds the ordered input and option segments.
2. Runs the model in evaluation mode.
3. Implements an optional abstention-prior correction.
4. Employs the temperature associated with the total option count.
5. Computes maximum probability and normalized entropy.
6. Reads this adequacy probability.
7. Decides whether to return the Framework 1 finding or increase.

The escalation rule is an OR over four conditions:

- the abstention option is picked;
- confidence is below 0.7968;
- normalized entropy is above 0.75;
- adequacy probability is below 0.50.

The router calls it with the original state, question, options, and escalation reasons, if a `system2_fn` was supplied, on the whole; and thus, if any condition fires, `escalate_to_system2` becomes true and the reason is recorded.

### 12.1 Typed outputs

The router formats three output contracts:

**Choice.** Return the chosen candidate and its probability.

**Boolean.** The example orders options as false followed by true, so `p_true` is the probability of the final option:

$$
P(\text{true})=p_{K}.
$$

**Ordinal score.** The notebook computes the anticipated option index:

$$
\mathbb{E}[S]=\sum_{k=0}^{K-1}k\,p_k.
$$

This supposes the options are ordered from the lowest level to the highest level and treats their indices as equally spaced scores; The router is implementing this path, in actual application; in fact, nonetheless, the six supervised datasets do not encompass a dedicated ordinal-score training/evaluation task. Against this backdrop, the score interface should therefore be understood as an available output format, not as a separately verified capability in this notebook, to a significant degree.

The demo System 2 callback is a placeholder that returns a message showing escalation, and is revealing the integration point and is not a real reasoning model, to a significant degree. Building on this observation, a production deployment would replace it with an actual autoregressive model, rules engine, human-review queue, or external LLM service, broadly speaking.

## 13. What the extended audit revealed

The notebook does not stop at the six tasks applied for supervised training; it adds a separate evaluation notebook cell that is probing transfer to other datasets and larger candidate spaces; this section is essential, because it is preventing the primary benchmark from being construed too broadly, in many respects.

Some are related to the training tasks; others are, in effect, new areas or new representations, on the whole; indeed, what the expanded audit covers is tasks such as MNLI matched/mismatched, WANLI, ANLI, QNLI, RTE, MRPC, BoolQ, TREC, DBPedia, IMDB, and TweetEval, broadly speaking.

### 13.1 Transfer performance was much weaker

The broadened audit reports a macro average over 13 core tasks of roughly:

- precision: **0.401**;
- macro-F1: **0.318**;
- ECE: nearly **0.351**;
- debiased L2 calibration error: **0.382**;
- AURC: roughly **0.606**.

The pooled audit over 9,169 examples reports accuracy of roughly **0.398** and coverage at 5% risk of only **0.02%**, in many respects.

Some individual examples are especially concerning: the audit prints wrong MNLI predictions with confidence around 0.99 and adequacy close to 1.00. Stated separately, the model can be confidently wrong on tasks outside the primary training setup. That is exactly the kind of behaviour a confidence-aware router must detect. Also, the expanded findings are revealing that the current adequacy signal does not tackle it reliably.

### 13.2 The audit found prompt/verbalizer mismatches

Those strings with the prompts applied in the original `prepare_data.py` stage are being compared by a later parity check and finds major differences for several tasks, on the whole; task-specific question strings are applied by the broadened evaluation.

As an illustration, the training prompt for SNLI is:

> Does the premise entail, stay neutral toward, or contradict the conjecture?

The expanded NLI audit rather applies:

> What is the logical relationship between the premise and proposition?

The reported word-Jaccard similarity is only 0.19. Within this framework, the check also reports low similarity for QNLI, MRPC, question-type category, and irony; in turn, also, opinion is closer, with a similarity of 0.75, to a significant degree.

This matters because the model is clearly regulated on the question text, so changing the verbalizer changes part of the input distribution, in many respects; in fact, some extension tasks are also not among the six supervised tasks, so they should be construed as transfer tests rather than ordinary held-out test sets, in actual application. Building on this observation, the poor broadened performance can't be credited to one cause from this notebook alone, which is why nonetheless, prompt mismatch is a concrete confound that the notebook itself is spotting.

### 13.3 The extended audit did not load the fitted temperatures

The expanded audit prints that no temperatures were read and gauges those tasks with \\(T=1.00\\), in many respects; accordingly, its ECE values should not be juxtaposed directly with the optimized primary benchmark, to a significant degree. In parallel with this, also still, the fitted bucket values are spanned by the original calibration file, yet the later audit harness does not successfully apply them in that run.

As, one illustration, the pooled ECE is reported to fall from about 0.353 to 0.033 after this task-specific adaptation, on the whole; indeed, a successive leak-free temperature-refit assay uses 20% of each individual broadened task as any development set and 80% as check; it often is pushing the fitted temperature to the optimizer's upper cap of 10, on the whole.

The refinement is proof that severe overconfidence can be softened on those distributions when some in-domain calibration data is available; it does not boost top-1 accuracy, because scalar temperature scaling preserves this ranking of logits, within each example, broadly speaking; nor does it establish that one temperature learned on any second small development sample will remain trustworthy in production, in actual application.

### 13.4 High-cardinality decisions remain difficult

On DBPedia-14, the extended audit reports:

- 10-option random candidate accuracy - 0.091;
- 10-option hard-negative candidate accuracy, such as 0.072;
- full 14-option accuracy: 0.061.

The Massive English intent benchmark is skipped on account of one data-loading `KeyError: 37`. From this perspective, all the findings are proposing that the current training setup does not yet generalize robustly to one more larger label space simply because the inference architecture can accept more options.

### 13.5 Binary-label checks found possible orientation issues

A label-inversion sanity check for binary tasks is spanned by the audit; it raises warnings for MRPC and IMDB: reversing the binary class interpretation more highly precises, and the reported AUROC for the positive label is weak; this is a valuable diagnostic rather than proof of a particular bug; the label mapping and verbalizer conventions are needing to be verified before construing those findings, broadly speaking.

### 13.6 Permutation invariance survived the extended audit

Despite poor transfer accuracy, the structural order property is remaining strong. On 100 examples with 11 option orders, the later audit reports zero prediction flips for both WANLI and TREC:

| Task | Options | Maximum probability difference | Maximum logit difference | Flip rate |
|---|---:|---:|---:|---:|
| WANLI | 3 | \\(3.92\times10^{-7}\\) | \\(1.91\times10^{-6}\\) | 0.00% |
| TREC coarse | 6 | \\(5.80\times10^{-7}\\) | \\(3.58\times10^{-6}\\) | 0.00% |

This is a good example of why architectural attributes and task performance should be assessed separately, in actual application; indeed, the permutation-invariance target can be met by the model while still failing to understand a new task or area, on the whole.

### 13.7 The escalation gate also needs more work under shift

A separate Framework 2 escalation sweep is, to a large extent, being executed by the expanded audit; indeed, confidence-only and adequacy-only scores do not create a beneficial low-risk automation region on the pooled broadened tasks, to a significant degree. Within this framework, the development-set search does not find a threshold pair that is reaching either 5% or 10% residual risk for this combined AND gate, on the whole.

That finding is more operationally significant than the attractive in-domain coverage number; indeed, a confidence threshold tuned on the original six-task mixture can't be supposed to protect a diverse task distribution, in many respects. Viewed through this lens, check and likely calibration on the rollout distribution are, in effect, needed by the gate; also, it may, by design, need richer error indicators than the current three probability statistics plus `[CLS]` embedding, broadly speaking.

## 14. What this notebook demonstrates—and what it does not

There are several clear engineering contributions in the execution:

1. A compact decision-first model can be trained without pretrained weights.: A tokenizer and a bidirectional encoder from scratch are trained by the notebook, then transfers the encoder into a task-conditioned option scorer, in many respects.
2. Option-order symmetry can be built into the architecture.: Shared logical RoPE positions, block-isolated attention, and a set-equivariant comparison layer yield near-zero measured flip rates, under the combinations, in many respects.
3. Decision confidence can be trained and calibrated explicitly.: Cross-entropy, Brier loss, an adequacy head, temperature scaling, and risk-coverage metrics are giving the framework a probability-oriented interface rather than only a top-1 label, on the whole.
4. Abstention is treated as a candidate decision.: Real CLINC OOS examples and synthetic OOS cases are seen by the model, rather than counting only on a post-hoc confidence threshold, to a significant degree.
5. A fast-path/slow-path interface can be cleanly separated.: `System1Router` returns ordered outputs and exposes a plug-in point for a deeper model.

There are also essential shortcomings:

- The strong accuracy results employ to the six supervised task setup and the notebook's particular candidate construction, in actual application. Within this framework, they do not reveal broad zero-shot generalization.
- Prompt/verbalizer mismatches are had by the broadened audit and applies raw \\(T=1\\) probabilities, because its temperature parser did not load the fitted values, in real-world scenarios.
- Near-chance or poor performance are being revealed by some expanded tasks, with highly confident mistakes, on the whole.
- The OOS AUROC is, in essence, promising. Nonetheless, the reported OOS admission rate at 95% in-scope coverage is still high.
- Under the broadened distribution shift, the adequacy gate does not reliably separate correct from incorrect examples, to a significant degree.
- The ordinal `score` interface is implemented; it is not trained and appraised as a dedicated task in the six-dataset SFT suite, broadly speaking.
- Such an architecture 2 function is only mocked in the notebook; no real second-stage model is benchmarked end to end, to a significant degree.
- The speed comparison is against a analogously sized local autoregressive decoder creating ten tokens, not against a larger production LLM, to a significant degree.

## 15. The most useful next experiments

The diagnostics are implying a centered next repetition rather than simply increasing model size, broadly speaking.

**First, make prompts identical across train, calibration, and evaluation.** The model consumes the question text as part of its input, so verbalizer parity should be enforced automatically, in actual application. In this broader context, a single task registry could own the question string, label order, label wording, and target mapping for every task.

**Second, repair the extended audit's calibration path.** The later benchmark should load `temperatures_by_bucket` from the same calibration artifact and log the exact temperature adopted to each individual task, on the whole; raw and aligned findings should be reported side by side.

**Third, investigate confident errors.** The top-error audit is already beneficial. Within this framework, the next step is to group these mistakes by task, prompt, label mapping, sequence truncation, and candidate sampling method, to a significant degree; indeed, the model should not be considered safe only, because its maximum probability is high, in actual application.

**Fourth, validate the adequacy head as a separate prediction problem.** Measure its AUROC, precision-recall behavior, and risk-coverage advancement on each task and on distribution-shifted tasks, to a significant degree; if it can't distinguish correct from incorrect predictions, the router should not treat it as any safety signal, in many respects.

**Fifth, test larger candidate spaces with controlled candidate construction.** The DBPedia results are proposing that performance degrades sharply as the candidate set is growing, to a significant degree. Under these conditions, compare random candidates, lexical hard negatives, semantic hard negatives, and full-label scoring with the same evaluation examples and carefully controlled label order, in real-world scenarios.

**Sixth, make deployment thresholds distribution-aware.** OOS OOS prevalence should be estimated by one deployment process, verify the conditional-shift assumption, and set confidence/entropy/adequacy thresholds against a further deployment-like calibration set; the thresholds should be monitored after launch, in many respects. Within this framework, prior adjustment is already supported by the notebook.

**Finally, integrate a real System 2.** The most valuable system-level experiment is not only "how fast is System 1?" but "what is the end-to-end latency, cost, and residual error when System 1 handles easy cases and a real second-stage reasoner handles the rest?" That experiment should report automation coverage, escalation rate, residual deviation, total latency, and total cost together, broadly speaking.

## Conclusion

A compact decision engine is built around a uncomplicated idea by this notebook - when the output space is a known set of options, score the options directly alternatively of devising an answer token by token, to a significant degree.

The deployment goes beyond a standard encoder classifier; it architectures the input into a shared prefix and isolated candidate segments, opts the same logical position basis, and adds a position-free set-equivariant block for unambiguous candidate comparison; it trains the model with cross-entropy, Brier score, and an adequacy objective; aligns confidence by option count; assesses selective prediction and OOS behavior; and exposes a System 2 handoff, on the whole.

The primary six-task run is encouraging, namely 80.5% overall precision, aligned ECE of 0.015, zero gathered option-order flips, and a 5.1× batch-1 speed advantage over the notebook's ten-token KV-cached decoder baseline, in many respects, but the expanded audit is equally essential, including performance drops sharply on extra tasks, some deviations are highly confident, and the current escalation gate does not reliably preserve a low residual risk, under the distribution shift, to a significant degree.

That is the real takeaway. A major end-to-end prototype of that strategy is supplied by this notebook, and, just as markedly, comprises the diagnostics that are revealing where the next round of work needs to go, to a significant degree; a fast decision model is not just a smaller language model with a classification head, and is a framework whose architecture, probability estimates, abstention behavior, evaluation protocol, and escalation policy must all work together, on the whole.
