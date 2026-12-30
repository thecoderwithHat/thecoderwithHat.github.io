---
title: "Building a 30M Parameter Language Model from Scratch on Two NVIDIA T4 GPUs"
date: 2026-12-30
permalink: /posts/2026/12/minilm-30m-mha/
tags:
  - language-models
  - pytorch
  - distributed-training
  - dpo
  - from-scratch
excerpt: "Building MiniLM-30M-MHA, a 29.89M-parameter decoder-only Transformer trained from scratch on two NVIDIA T4 GPUs using PyTorch DDP, with pre-training, SFT, DPO, KV-cache inference, and INT8 quantization."
header:
  teaser: blog/mini-lm-attention-weights.png
---

### From a blank Transformer to a pre-trained, instruction-tuned, and preference-aligned language model using PyTorch DistributedDataParallel

**Notebook:** [MiniLM-30M-MHA on Kaggle](https://www.kaggle.com/code/vaibsdev/mha-30m)

Training a language model from scratch is often associated with massive GPU clusters, enormous datasets, and expensive compute infrastructure. However, building a small language model is an excellent way to understand how modern LLMs work internally, from tokenization and attention mechanisms to pre-training, supervised fine-tuning, and preference optimization.

In this project, I built **MiniLM-30M-MHA**, a 29.89-million-parameter, decoder-only Transformer language model trained entirely from scratch on English storytelling data.

The interesting part is not just the model itself. The entire pipeline was designed to run across **two NVIDIA Tesla T4 GPUs using PyTorch DistributedDataParallel (DDP)**.

Instead of stopping at next-token prediction, I implemented a complete LLM training pipeline consisting of:

1. Training a custom Byte-Level BPE tokenizer.
2. Preparing and packing an English storytelling dataset.
3. Implementing a decoder-only Transformer with Multi-Head Attention.
4. Pre-training using distributed next-token prediction.
5. Instruction tuning through Supervised Fine-Tuning (SFT).
6. Preference optimization using Direct Preference Optimization (DPO).
7. Evaluating the different training stages.
8. Building an inference engine with KV caching.
9. Exporting the model and experimenting with INT8 quantization.

The objective was to understand how these components fit together and demonstrate that a reasonably capable, domain-specific language model can be trained with relatively modest hardware.

---

## 1. Why Build a 30M Parameter Language Model?

The first decision was choosing the scale of the model.

Large language models are impressive, but reproducing their training pipelines requires considerable computational resources. For an experimental project, I wanted something small enough to train on accessible hardware while retaining the essential components of modern decoder-only architectures.

I settled on approximately 30 million parameters.

There were two important considerations.

**First, the model needed a reasonable architecture.**

I did not want to create a simplistic Transformer that only demonstrated basic attention. Instead, I wanted to incorporate several techniques commonly found in modern LLM architectures:

- Multi-Head Attention (MHA)
- Rotary Positional Embeddings (RoPE)
- RMSNorm
- Query-Key Normalization (QK-Norm)
- SwiGLU feed-forward networks
- Weight-tied token embeddings
- KV caching for autoregressive inference

**Second, the dataset needed to match the model's capacity.**

A 30M parameter model has limited capacity. Training it on unrestricted web-scale text could make it difficult to learn coherent patterns across too many unrelated domains.

For this reason, I selected the TinyStories dataset.

The project focuses on English storytelling rather than attempting to build a general-purpose assistant.

## 2. Hardware and Distributed Training Strategy

The training environment consisted of two NVIDIA Tesla T4 GPUs, each with approximately 14.56 GiB of reported GPU memory.

Rather than using `nn.DataParallel`, I implemented the training pipeline using PyTorch DistributedDataParallel.

### Why DistributedDataParallel?

With DDP:

- Each GPU runs its own training process.
- Each process maintains a replica of the model.
- Each GPU processes a different portion of the batch.
- Gradients are synchronized across processes.
- Both GPUs contribute to the same optimization process.

The notebook launches training using:

`torchrun --standalone --nproc_per_node=2`

This starts two training processes, with each process assigned to a different GPU.

### Gradient accumulation

The full pre-training configuration used:

| Configuration | Value |
|---|---:|
| GPUs | 2 |
| Micro-batch per GPU | 32 |
| Gradient accumulation | 2 |
| Sequence length | 512 |
| Global tokens per optimizer step | 65,536 |
| Training steps | 9,200 |

The global token batch is:

$$
32 \times 2 \times 2 \times 512
= 65,536
$$

Gradient accumulation allows the model to process multiple micro-batches before updating its parameters.

I also used DDP's `no_sync()` context during intermediate accumulation steps. This avoids unnecessary gradient synchronization until the final micro-batch of an optimizer step.

### Mixed precision

The T4 GPUs use NVIDIA's Turing architecture, so the training pipeline automatically selects FP16 instead of BF16.

The implementation combines:

- `torch.amp.autocast`
- FP16 mixed-precision execution
- `GradScaler`
- Gradient clipping

This reduces memory requirements and improves computational efficiency while helping maintain numerical stability.

## 3. Dataset Selection and Preprocessing

For pre-training, I used **TinyStories — `roneneldan/TinyStories`**.

https://huggingface.co/datasets/roneneldan/TinyStories

TinyStories contains short English stories designed to study the language-generation capabilities of relatively small language models.

It provides an opportunity to learn grammatical structures, sentence formation, dialogue generation, relationships between entities, and simple narrative progression.

### Dataset exploration

After loading and cleaning the dataset, the notebook's actual execution reported:

| Metric | Value |
|---|---:|
| Training stories | 1,653,103 |
| Validation stories | 9,916 |
| Average words per story (sample) | 169.1 |
| Median words per story | 151 |
| 95th percentile | 324 words |
| Average characters per story | 866.3 |

### Text cleaning

Before tokenization, I implemented a cleaning function to normalize the text.

The preprocessing handles:

- Curly quotation marks
- Different types of dashes
- Unicode ellipses
- Non-breaking spaces
- Zero-width spaces
- Unnecessary whitespace
- Excessive consecutive newlines

The implementation also removes characters outside printable ASCII, except for newline characters.

### Memory-mapped data packing

After cleaning, I tokenized the stories and converted them into a continuous sequence of token IDs.

Instead of loading the complete tokenized corpus independently into every distributed process, I stored the result in binary files:

- `train.bin`
- `val.bin`

The files use NumPy memory mapping (`numpy.memmap`) with the `uint16` data type.

The vocabulary contains only 8,192 tokens, meaning every token ID comfortably fits inside a 16-bit unsigned integer.

The resulting data files contained:

| Dataset | Tokens | Storage |
|---|---:|---:|
| Training | 358,968,717 | 684.68 MB |
| Validation | 1,987,780 | 3.79 MB |

Each story is separated using a special `<|endoftext|>` token.

The training workers can read the same memory-mapped files without independently loading the entire dataset into RAM.

Each worker samples its own random contiguous sequence windows, with the target sequence shifted by one position.

This creates the standard causal language-modeling objective:

$$
X = [t_1,t_2,\ldots,t_n]
$$

$$
Y = [t_2,t_3,\ldots,t_{n+1}]
$$

The model learns to predict the next token from all preceding tokens.

An important distinction is that the full training run processes approximately 603M token positions, while the packed training corpus contains approximately 359M tokens. This is achieved through randomized sampling of sequence windows rather than by processing each corpus token exactly once.

## 4. Building a Custom Tokenizer from Scratch

Tokenization is one of the most important decisions when building a small language model.

A tokenizer with a large vocabulary can consume a surprisingly large portion of the model's parameter budget.

For example, using a GPT-2-style vocabulary of approximately 50,257 tokens with an embedding dimension of 512 would require:

$$
50,257 \times 512 = 25.7M
$$

embedding parameters.

That is approximately 86% of the entire 30M parameter budget.

This would leave relatively little capacity for the Transformer layers.

### The solution: Byte-Level BPE

I trained a custom Byte-Level Byte Pair Encoding tokenizer using Hugging Face's `tokenizers` library.

| Parameter | Value |
|---|---:|
| Tokenizer algorithm | Byte-Level BPE |
| Vocabulary size | 8,192 |
| Training corpus | 150,000 stories |
| Unknown-token requirement | Zero UNKs |
| Normalization | NFC |

Byte-Level BPE starts from a byte-level alphabet and learns frequently occurring combinations.

It does not require a separate unknown-token mechanism for arbitrary text bytes.

### Special tokens

I reserved eight special tokens:

- `<|pad|>`
- `<|bos|>`
- `<|eos|>`
- `<|endoftext|>`
- `<|system|>`
- `<|user|>`
- `<|assistant|>`
- `<|end|>`

These tokens serve different purposes. For example, `<|endoftext|>` separates pre-training documents, while the conversational tokens establish a structured format during instruction tuning.

The tokenizer was trained from scratch and passed a round-trip encoding test.

Its measured compression was approximately 4.21 characters per token, with an average of 190.7 tokens per story.

The smaller vocabulary reduced the embedding parameter requirement to:

$$
8192 \times 512 = 4.19M
$$

This represents approximately 14% of the model's unique parameters.

It was an important trade-off: allocate more capacity to learning attention and contextual representations rather than dedicating most of the model to token embeddings.

## 5. Model Architecture: MiniLM-30M-MHA

The core of the project is a decoder-only Transformer containing approximately 29.89 million unique parameters.

The architecture was implemented directly in PyTorch rather than loading an existing pretrained model.

### Model configuration

| Component | Configuration |
|---|---:|
| Total unique parameters | 29,894,144 |
| Transformer layers | 8 |
| Hidden dimension | 512 |
| Attention heads | 8 |
| Key-value heads | 8 |
| Head dimension | 64 |
| SwiGLU intermediate dimension | 1,408 |
| Vocabulary | 8,192 |
| Maximum sequence length | 512 |
| Dropout | 0.05 |
| Normalization | RMSNorm |
| Positional encoding | RoPE |
| Embeddings | Weight tied |

### 5.1 Multi-Head Attention

I implemented true Multi-Head Attention rather than Grouped-Query Attention.

With eight query heads and eight key-value heads:

$$
n_q = n_{kv} = 8
$$

Each attention head has a dimension of:

$$
d_h = \frac{512}{8}=64
$$

The attention mechanism uses four separate linear projections: Query, Key, Value, and Output.

The attention operation follows the standard scaled dot-product formulation:

$$
Attention(Q,K,V)
=
softmax\left(
\frac{QK^T}{\sqrt{d_h}}
\right)V
$$

A causal mask prevents the model from attending to future tokens.

![Multi-head causal attention weights in the final Transformer layer (Layer 7, Heads 0-7)]({{ site.baseurl }}/images/blog/mini-lm-attention-weights.png)

*Figure 1: Multi-head causal attention weights in the final Transformer layer (Layer 7, Heads 0-7), showing the causal attention patterns learned by each head.*


### 5.2 RMSNorm

I used Root Mean Square Normalization instead of conventional LayerNorm.

$$
RMSNorm(x)
=
\frac{x}{
\sqrt{\frac{1}{d}\sum_i x_i^2+\epsilon}
}
\odot \gamma
$$

The implementation accumulates the normalization computation in FP32 before converting the result back to the original data type.

### 5.3 Query-Key Normalization

Another architectural component is QK-Norm.

Before applying RoPE, the implementation normalizes the query and key vectors independently for each attention head.

This helps control their magnitudes before calculating attention scores.

### 5.4 Rotary Positional Embeddings

The model uses RoPE to incorporate positional information into query and key representations.

Unlike adding a fixed positional embedding directly to token embeddings, RoPE applies position-dependent rotations to the query and key vectors.

The implementation precomputes the sine and cosine components and applies the appropriate positional offsets during autoregressive generation.

### 5.5 SwiGLU Feed-Forward Network

Each Transformer layer contains a SwiGLU feed-forward block.

It consists of Gate, Up, and Down projections.

$$
SwiGLU(x)
=
W_{down}
\left[
SiLU(W_{gate}x)
\odot W_{up}x
\right]
$$

The intermediate dimension is 1,408.

### 5.6 Parameter distribution

| Component | Parameters |
|---|---:|
| Token embeddings | 4,194,304 |
| Multi-Head Attention | 8,389,632 |
| SwiGLU networks | 17,301,504 |
| RMSNorm parameters | 8,704 |
| **Total** | **29,894,144** |

The input embedding and output language-model head share their weights. This avoids maintaining two independent vocabulary projection matrices and reduces the total number of unique parameters.

## 6. Stage One: Pre-Training

Once the tokenizer, dataset, and architecture were ready, the next step was pre-training.

The objective was straightforward:

**Given a sequence of tokens, predict the next token.**

The model is trained using causal next-token cross-entropy loss.

$$
L_{LM}
=
-\sum_{t=1}^{T}
\log P(x_t \mid x_{<t})
$$

Training was performed using the AdamW optimizer.

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Initial learning rate | 6e-4 |
| Minimum learning rate | 6e-5 |
| Warmup steps | 400 |
| Training steps | 9,200 |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Global tokens per step | 65,536 |

The learning rate follows a warmup followed by cosine decay.

### Distributed training execution

Both GPUs process independent batches, while DDP synchronizes gradients during optimization.

The implementation also includes periodic validation, gradient-norm logging, learning-rate tracking, checkpoint saving, best-checkpoint selection, and combined throughput measurement.

### Pre-training results

The complete 9,200-step training run executed successfully.

| Metric | Result |
|---|---:|
| Total training steps | 9,200 |
| Processed token positions | 602.93M |
| Global batch | 65,536 tokens |
| Peak combined throughput | 68,134 tokens/s |
| Mean recorded throughput | 59,371 tokens/s |
| Training duration | 170.39 minutes |
| Best validation loss | 1.381 |
| Best validation perplexity | 3.98 |

Perplexity is calculated as:

$$
PPL = e^{L_{val}}
$$

At the beginning of training, validation loss was approximately 9.077. By the end, it had fallen to 1.389, with the best recorded checkpoint reaching 1.381.

This demonstrated that the model was learning the statistical structure of the storytelling corpus.

## 7. Stage Two: Supervised Fine-Tuning (SFT)

Pre-training teaches the model to predict text. Instruction tuning teaches it to respond to structured requests.

For this stage, I used **TinyStoriesInstruct — `roneneldan/TinyStoriesInstruct`**.

https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct

The dataset contains structured storytelling instructions with fields such as Words, Features, Summary, and Story.

I implemented a parser to extract these fields and transform them into instruction-response pairs.

### Chat formatting

Each example is converted into a structured conversational sequence:

`<|system|>`

You are a helpful English storyteller.

`<|user|>`

Write a short English story using these words: puppy, garden, rainbow.

`<|assistant|>`

Once upon a time, there was a little puppy...

`<|end|>`

This teaches the model to associate user instructions with assistant responses.

### Assistant-only loss masking

One important implementation detail is assistant-only loss masking.

We do not want the model to waste its fine-tuning objective on reproducing system and user prompts.

Instead, the labels for prompt tokens are set to `-100`, which PyTorch's cross-entropy loss ignores.

Only the assistant response and its ending token contribute to the SFT objective.

$$
L_{SFT}
=
-\sum_{t \in Assistant}
\log P(x_t \mid x_{<t})
$$

### SFT configuration

| Parameter | Value |
|---|---:|
| Training examples | 80,000 |
| Validation examples | 1,000 |
| Epochs | 2 |
| Optimizer steps | 2,500 |
| Learning rate | 5e-5 |
| Minimum learning rate | 5e-6 |
| Maximum sequence length | 384 |
| Effective batch size | 64 examples |

The pretrained checkpoint was loaded and fine-tuned across both GPUs using DDP and a distributed data sampler.

### SFT results

The validation loss on assistant tokens improved from:

$$
1.597 \rightarrow 1.088
$$

The complete training stage took approximately 17.26 minutes.

The model was no longer simply learning how stories are written. It was learning how to generate stories in response to a specified instruction.

## 8. Stage Three: Direct Preference Optimization (DPO)

The final post-training stage was Direct Preference Optimization.

SFT teaches the model what a desirable response looks like through supervised examples. DPO introduces a preference-based objective that encourages the model to assign higher relative probability to a preferred response than to a less desirable alternative.

### Where do preference pairs come from?

In this project, I did not use human-labelled preference data.

Instead, I implemented a synthetic, rubric-based preference-generation pipeline.

This distinction is important: the project demonstrates a DPO implementation, but it does not establish alignment with human preferences.

For each instruction, the original dataset response is used as the preferred response.

The current SFT model also generates candidate stories through on-policy rollouts.

A handcrafted rubric evaluates the stories using four criteria:

| Criterion | Weight |
|---|---:|
| Required-word inclusion | 45% |
| Distinct-2 diversity | 30% |
| Clean ending | 15% |
| Length adequacy | 10% |

When the original response scores sufficiently higher than the generated candidate, the generated candidate is used as the rejected response.

Otherwise, the pipeline creates a synthetic negative example through transformations such as repeating sentences, truncating the story, shuffling sentences, or using another story as an alternative.

This produces preference triples:

$$
(x,y_{chosen},y_{rejected})
$$

### Parallel on-policy rollouts

Instead of having one process generate all candidates, the input examples are divided between GPU processes.

Each GPU works on its assigned shard, and the resulting preference data is merged after synchronization.

The full run generated 6,000 training preference pairs and used 300 validation pairs.

### DPO objective

DPO compares the trainable policy model against a frozen reference model, which is a copy of the SFT checkpoint.

For a chosen response:

$$
r_{chosen}
=
\beta
\left[
\log \pi_\theta(y_c|x)
-
\log \pi_{ref}(y_c|x)
\right]
$$

Similarly, for a rejected response:

$$
r_{rejected}
=
\beta
\left[
\log \pi_\theta(y_r|x)
-
\log \pi_{ref}(y_r|x)
\right]
$$

The reward margin is:

$$
m = r_{chosen}-r_{rejected}
$$

The DPO objective is:

$$
L_{DPO}
=
-\log \sigma(m)
$$

I also included an NLL anchoring term on the chosen response:

$$
L_{total}
=
L_{DPO}
+
\alpha L_{NLL}(y_{chosen})
$$

The anchor coefficient is:

$$
\alpha = 0.1
$$

This additional term helps retain the supervised learning behavior of the model during preference optimization.

### A custom DDP optimization

A naive implementation might perform separate forward passes for chosen and rejected responses before calculating the combined preference loss.

This can cause issues with DDP's gradient reducer when multiple forwards are performed before the corresponding backward pass.

I addressed this by concatenating both inputs into a single batch:

$$
X_{combined}
=
Concat(X_{chosen},X_{rejected})
$$

The model executes one forward pass, and the resulting logits are split into their chosen and rejected sections.

This produces the required sequence log-probabilities while keeping the policy forward pass DDP-compatible.

It also makes better use of the available GPU batch capacity.

### DPO results

| Metric | Result |
|---|---:|
| Training preference pairs | 6,000 |
| Validation preference pairs | 300 |
| Optimizer steps | 187 |
| Final validation DPO loss | 0.503 |
| Final reward margin | +0.601 |
| Preference accuracy | 76.6% |
| Training duration | 2.07 minutes |

The preference accuracy measures how often the learned policy assigns a positive reward margin to the chosen response over the rejected response in this synthetic validation setup.

It should not be interpreted as human preference accuracy.

![DPO training dynamics under DDP: training and validation DPO loss, reward margin, and preference accuracy]({{ site.baseurl }}/images/blog/mini-lm-dpo-training-curves.png)

*Figure 2: DPO training dynamics under DDP. Left: training and validation DPO loss; middle: reward margin between chosen and rejected responses; right: preference accuracy.*


## 9. What Makes This Implementation Technically Interesting?

The most interesting part of this project is not simply that a 30M parameter Transformer was trained.

It is the integration of several components that are often explored independently into one working pipeline.

### 9.1 Full distributed training on constrained hardware

The project executes pre-training, SFT, and DPO across two T4 GPUs.

This required more than distributing batches. The implementation handles:

- Distributed process initialization.
- Rank-aware dataset sampling.
- Gradient synchronization.
- Gradient accumulation and `no_sync()`.
- Mixed-precision training.
- Distributed checkpoint handling.
- Synchronization between training stages.

The result is a complete multi-GPU training workflow without requiring a large GPU cluster.

### 9.2 Implementing preference optimization rather than treating it as a black box

The DPO stage was implemented as part of the training pipeline.

It includes:

- A frozen reference model.
- Chosen and rejected response construction.
- Sequence-level log-probability calculation.
- Preference reward margins.
- The DPO loss.
- An NLL anchoring objective.
- Distributed preference-data generation.

An especially interesting detail was handling the two-response forward pass in a DDP-compatible way by combining chosen and rejected examples into one batch.

This allowed the preference objective to be trained without treating DPO as an external post-processing step.

### 9.3 End-to-end model lifecycle

The project does not stop when the training loop finishes.

It covers the complete lifecycle:

$$
\text{Tokenizer}
\rightarrow
\text{Pre-training}
\rightarrow
\text{SFT}
\rightarrow
\text{DPO}
\rightarrow
\text{Evaluation}
\rightarrow
\text{Inference}
\rightarrow
\text{Export}
$$

Each stage consumes the previous stage's checkpoint and produces an artifact for the next stage.

This makes the work useful as an end-to-end learning and engineering exercise in language-model development.

### 9.4 Being explicit about the limitations

The DPO preferences were produced by a handcrafted rubric rather than human annotations.

Similarly, the evaluation was conducted on a small storytelling-focused prompt set.

The project therefore demonstrates the implementation and execution of a preference-optimization pipeline, not a new alignment algorithm or evidence of broad human-preference alignment.

I consider this distinction important because successful training execution and genuine improvements in general language-model quality are not the same thing.

## 10. Evaluating Base, SFT, and DPO Models

I compared three versions:

1. Base: pretrained language model.
2. SFT: instruction-tuned model.
3. DPO: preference-optimized model.

The evaluation included language-model validation loss, perplexity, SFT validation loss, required-word inclusion, Distinct-2 diversity, clean-ending rate, and generation throughput.

### Quantitative results

| Metric | Base | SFT | DPO |
|---|---:|---:|---:|
| LM Validation Loss | 1.452 | 1.674 | 1.636 |
| LM Perplexity | 4.27 | 5.33 | 5.13 |
| SFT Validation Loss | 1.597 | 1.088 | 1.118 |
| Word Inclusion | 28.6% | 64.3% | 78.6% |
| Distinct-2 | 91.4% | 93.9% | 92.6% |
| Clean Ending | 80% | 0% | 0% |
| Generation Throughput | 87.2 tok/s | 87.2 tok/s | 89.5 tok/s |

### What do these results tell us?

**Instruction following improved significantly.**

Required-word inclusion increased from 28.6% for the pretrained model to 64.3% after SFT. After DPO, it reached 78.6%.

**SFT improved the instruction-specific validation objective.**

Assistant-token validation loss decreased from 1.597 to 1.088.

**DPO improved preference alignment according to the implemented rubric.**

Word inclusion increased by another 14.3 percentage points compared with SFT.

**Raw language-model perplexity increased after post-training.**

The pretrained checkpoint achieved the lowest sampled raw language-model validation perplexity.

SFT and DPO optimize different objectives from the original pre-training objective. A model that becomes better at following a particular instruction format does not necessarily improve its next-token loss on the original unstructured validation corpus.

**Generation termination requires further improvement.**

The strict clean-ending metric dropped to 0% for both post-trained checkpoints.

Although instruction adherence improved, the model did not reliably satisfy this punctuation-based ending criterion under the evaluation setup.

This is an unresolved weakness.

Another limitation is that the qualitative and prompt-based evaluations use only five storytelling prompts. These results are useful for comparing training stages, but they are not a substitute for a larger standardized benchmark.

## 11. Building an Inference Engine with KV Cache

After completing training, I implemented an autoregressive inference engine.

Generating text token by token can be expensive because, without caching, the model repeatedly processes the entire context.

To address this, I implemented a Key-Value cache.

During autoregressive generation:

- The initial prompt is processed normally.
- The key and value tensors from each Transformer layer are cached.
- Subsequent generation steps process only the newly generated token.
- Cached representations are reused instead of recalculating them.

The generation implementation also supports temperature sampling, Top-K sampling, Top-P sampling, repetition penalty, special-token stopping, and streaming generation.

### KV Cache benchmark

I compared generation with the cache enabled and disabled using the final DPO checkpoint.

| Configuration | Tokens | Time | Throughput |
|---|---:|---:|---:|
| KV Cache ON | 120 | 1.241 s | 96.7 tok/s |
| KV Cache OFF | 120 | 1.364 s | 88.0 tok/s |

The measured speedup was approximately:

$$
1.10\times
$$

This is a single recorded comparison rather than a repeated statistical benchmark.

## 12. Serialization and INT8 Quantization

The final step was making the trained model portable.

I exported the model using the Safetensors format.

The export directory contains:

- `model.safetensors`
- `config.json`
- `tokenizer.json`
- `special_tokens.json`
- `eval_report.json`
- `README.md`

I also handled the tied embedding weights correctly.

Since the LM head shares the token embedding matrix, the duplicate `lm_head.weight` entry is omitted when saving the model.

During loading, the tied weight is restored before performing a strict state-dictionary check.

The exported model was successfully reloaded using `strict=True`.

### Dynamic INT8 quantization

I also experimented with PyTorch dynamic INT8 quantization on the CPU.

| Model | Size |
|---|---:|
| FP32 | 114.07 MB |
| Dynamic INT8 | 44.61 MB |

This represents approximately:

$$
\frac{114.07}{44.61}=2.56\times
$$

smaller serialized model state.

This was a size benchmark only. Quantized-model accuracy and inference latency were not evaluated, so additional testing would be necessary before using the quantized version in deployment.

## 13. What I Learned from Building This Pipeline

The most valuable part of this project was understanding how the individual components of an LLM training pipeline interact.

**Tokenizer design directly affects model capacity.**

For smaller language models, vocabulary size has a significant influence on how many parameters remain available for contextual representations.

**Distributed training is an engineering challenge, not just a configuration change.**

Correct process initialization, gradient synchronization, rank-specific data loading, checkpoint management, mixed precision, and synchronization barriers all matter.

**Pre-training and post-training serve different purposes.**

Pre-training teaches the model general patterns within its training distribution. SFT introduces instruction-following behavior. DPO then optimizes the model to prefer responses that satisfy a specified preference signal.

**Preference data quality matters.**

A DPO pipeline is only as useful as the preference pairs it learns from. Synthetic preference generation is convenient for experimentation, but a handcrafted rubric cannot fully capture the complexity of human preferences.

**Evaluation needs to go beyond training loss.**

Instruction adherence increased, but raw language-model perplexity worsened, and the strict clean-ending metric exposed an unresolved generation issue.

This reinforced the importance of evaluating models using several complementary metrics.

## 14. Current Limitations and Future Improvements

Although the complete pipeline ran successfully, there are several areas worth exploring.

**Broader training data:** The model is trained exclusively on simple English storytelling data. It should not be considered a general-purpose language model and is not suitable for factual question answering, mathematics, coding, or safety-critical applications.

**Stronger preference supervision:** Replacing or supplementing synthetic preference pairs with human-labelled comparisons could provide a more meaningful alignment signal.

**Better generation termination:** Investigating why the post-trained checkpoints scored 0% on the clean-ending metric should be a priority.

**More comprehensive evaluation:** Increasing the evaluation prompt set and adding external language-generation benchmarks would provide stronger evidence of improvements.

**Quantization evaluation:** INT8 quantization reduced model size substantially, but its effect on generation quality and speed still needs to be measured.

**Architectural experimentation:** Comparing MHA with Grouped-Query Attention or other attention variants under the same parameter and compute budget would be an interesting extension.

---

## Conclusion

Building MiniLM-30M-MHA was an exercise in implementing the complete lifecycle of a small language model rather than simply training a Transformer on a text dataset.

Starting from a blank initialization, I built a custom tokenizer, implemented a 29.89M-parameter decoder-only Transformer, trained it on TinyStories using two NVIDIA T4 GPUs, and then introduced instruction tuning and preference optimization.

The final pipeline achieved:

- 29.89M unique model parameters.
- 602.93M processed pre-training token positions.
- 9,200 distributed pre-training steps.
- Approximately 59K average combined training tokens per second.
- 80,000 SFT training examples.
- 6,000 synthetic preference-training pairs.
- 78.6% required-word inclusion on the evaluation prompts after DPO.
- Successful Safetensors export and reload.

For me, the strongest part of this project was bringing distributed training and custom preference optimization together in a complete, executable language-model pipeline on relatively constrained hardware.

The project was not about proposing a new Transformer architecture or a new alignment algorithm. It was about understanding and implementing the engineering behind the complete LLM lifecycle, including the challenges that appear when these components are combined.

**The goal was never to build another general-purpose LLM. It was to understand, implement, and execute the entire process of building one from scratch.** with latex equation and also add these images at appropiate places
