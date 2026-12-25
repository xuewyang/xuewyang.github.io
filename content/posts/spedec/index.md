---
title: "Speculative decoding, from a small drafter to DSpark"
date: 2026-12-21
draft: false
tags: ["LLM", "inference", "speculative decoding", "MoE"]
summary: "Why a decoding step waits on memory, why checking six guessed tokens costs about the same as producing one, the accept rule that keeps the output exact, and the drafters in order: a small model, DeepSeek-V3's MTP, EAGLE, DFlash, DSpark (with the shapes from DeepSeek-V4.1-Flash) and Parallel Reconsideration. Ends with what fine-tuning and RL do to a drafter."
ShowToc: true
TocOpen: false
---

An 8B model in BF16 is 16 GB of weights. To decode one token on an H200, every one of those bytes has to be read out of HBM, at 4.8 TB/s: 3.4 ms. The arithmetic for that token is 2 × 8B = 16 GFLOP, which the H200 does in 0.016 ms. The GPU spends 99.5% of each decoding step waiting for memory.

Speculative decoding spends that idle compute. A cheap drafter guesses the next few tokens, and the big model checks all of the guesses in one forward pass, the same 3.4 ms it would have spent on a single token. When the guesses are good, one pass yields four or five tokens instead of one, and the output is exactly what the big model would have produced on its own.

This post starts with why the check is nearly free, then the accept rule that keeps the output exact, and then walks through the drafters in roughly the order they appeared: a separate small model, DeepSeek-V3's MTP, EAGLE, DFlash, DSpark (with the shapes from the DeepSeek-V4.1-Flash checkpoint) and Parallel Reconsideration. It ends with what any of this means when the model is being fine-tuned or trained with RL.

## Why decoding waits on memory

The quantity that decides it is how many FLOPs you do per byte you read. At batch 1 every 2-byte weight is used for one multiply-add (2 FLOPs) and then dropped: 1 FLOP per byte. An H200 can do 989 TFLOP/s of dense BF16 math against 4.8 TB/s of bandwidth, so it only runs out of compute at 989 / 4.8 ≈ 206 FLOPs per byte. Below that, time is set by bytes read, not by math.

Now score more than one token in the same pass. Each weight, once it is in registers, is used for every token in the batch, so the bytes stay the same and only the math grows. For Llama-3.1-8B with a 4K context (KV cache = 32 layers × 8 KV heads × 128 dims × 2 for K and V × 2 bytes ≈ 128 KB per token, 0.5 GB in all):

| Tokens scored in one pass | Bytes read from HBM | FLOPs | Time at 4.8 TB/s | Time at 989 TFLOP/s |
|---|---|---|---|---|
| 1 | 16.5 GB | 16 G | **3.4 ms** | 0.016 ms |
| 6 | 16.5 GB (same) | 96 G | **3.4 ms** | 0.1 ms |
| 200 | 16.5 GB (same) | 3.2 T | 3.4 ms | 3.2 ms ← the two meet |

So scoring 6 tokens costs about what scoring 1 does.

### "But decoding is sequential"

It is, for generation: token t+1 can't be computed until token t exists, which is the whole problem. Verification is different, because the drafted tokens already exist. Feed the last committed token and the drafts d₁…d₅ to the target in one pass with a causal mask, exactly like prefill or teacher-forced training. Row i of the output is the target's distribution for the next token given the prefix up to dᵢ, identical to what it would have computed if it had decoded one token at a time and happened to choose those tokens. The sequential dependency doesn't disappear; it moves into the accept rule below: row i is only usable if d₁…dᵢ were all accepted, which is why checking stops at the first rejection.

### Where the free lunch ends

Two cases break the "1 token costs the same as 6" picture, and both matter for serving large MoE models:

- **Big batches.** With 64 requests in flight, each weight read is already shared 64 ways. Add 6 drafts each and one verify pass covers 384 tokens, past the ~206 crossover, so verification now costs real compute. This is why every paper's speedup shrinks with batch size, and why DSpark's scheduler sends fewer drafts under load.
- **MoE.** One token reads only its top-k experts. Six tokens can route to up to 6 × top-k different experts, so the bytes read grow with the number of drafts. For DeepSeek-V4.1-Flash (384 experts, top-6), 6 tokens can touch 36 experts instead of 6.

## The accept rule, and why the output is exact

Each round has three steps:

1. The drafter proposes k tokens d₁…d_k, with its own probabilities q.
2. The target runs one forward over them and gets its probabilities p at k+1 positions.
3. Going left to right, draft dᵢ is kept with probability min(1, p(dᵢ)/q(dᵢ)). At the first rejection, a replacement is sampled from the leftover distribution norm(max(0, p − q)) and the round ends. If all k are kept, the target's last row gives one more token for free.

So a round always produces between 1 and k+1 tokens, and even a round where every draft is rejected produces one token from the target, the same as plain decoding. The replacement and the bonus token both come from the target's own probabilities, which the verify pass has already computed; neither costs another forward.

If p ≥ q the token is always kept. If p < q it is kept with probability p/q. Here is the whole rule on a 3-token vocabulary:

| Token | Target p | Drafter q | Keep probability min(1, p/q) | P(proposed and kept) = min(p, q) | Leftover max(0, p − q) |
|---|---|---|---|---|---|
| A | 0.6 | 0.3 | 1 | 0.3 | 0.3 |
| B | 0.3 | 0.6 | 0.5 | 0.3 | 0 |
| C | 0.1 | 0.1 | 1 | 0.1 | 0 |

The draft is rejected with probability 1 − (0.3 + 0.3 + 0.1) = 0.3, and the leftover distribution is all on A, so a rejection always resamples A. The final probabilities are A = 0.3 + 0.3 = **0.6**, B = **0.3**, C = **0.1**: exactly p. In general,

```text
P(x) = min(p, q) + P(reject) · max(0, p − q) / Σ max(0, p − q)
     = min(p, q) + max(0, p − q)          because Σ max(0, p − q) = 1 − Σ min(p, q)
     = p(x)
```

With sampling, the target doesn't want one particular token; it wants a token drawn from p, and that is exactly what comes out. The drafter only changes how many target passes it takes to get there.

**Greedy decoding** (temperature 0) is the special case where p puts all its mass on the target's top-1 token. The rule becomes: keep dᵢ while it equals the argmax of the target's row i; at the first mismatch, output the target's argmax and stop. The text is identical to plain greedy decoding of the target, apart from near-ties that batched kernels can flip.

### How many tokens a round buys

If each draft survives with probability α independently, a round of k drafts yields on average

```text
τ = 1 + α + α² + … + α^k = (1 − α^(k+1)) / (1 − α)
```

tokens. With α = 0.8 and k = 4, τ = 3.36. The cost per round is one target pass plus the drafting, so the speedup is roughly τ / (1 + t_draft / t_target). There are two ways to win: raise α with a better drafter, or make drafting cheaper. Every method below is a different trade between the two.

## The loop, in code

The outer loop is the same whatever the drafter:

```python
def generate(target, drafter, prompt, k, temperature):
    logits, hidden, kv = target.forward(prompt)              # prefill
    out = list(prompt)
    while not done(out):
        drafts, q = drafter.draft(out, hidden, k)            # k guesses + drafter probs [k, V]

        # ONE target pass over last token + drafts -> k+1 rows of logits
        p_logits, hidden_new, kv = target.forward([out[-1]] + drafts, kv_cache=kv)
        p = softmax(p_logits / temperature)                  # [k+1, V]

        n_acc = 0
        for i, d in enumerate(drafts):
            if random() < min(1, p[i][d] / q[i][d]):
                out.append(d); n_acc += 1
            else:
                left = clamp(p[i] - q[i], min=0)
                out.append(sample(left / left.sum()))        # replacement, from the target's numbers
                break
        else:
            out.append(sample(p[k]))                         # all accepted: free bonus token

        kv.truncate(len(out) - 1)                            # drop KV of rejected drafts
        hidden = hidden_new[: n_acc + 1]                     # target features for the next draft
    return out
```

### Reading the loop right

Three things about this loop are easy to get wrong, and each one changes the speed arithmetic.

**The loop runs once per round, not once per request.** A round produces 1 to k+1 tokens, so the loop runs about (output length ÷ τ) times. Concurrent requests share the batch: each round has *one* batched drafter call and *one* batched verify pass for all of them. With 64 requests in flight you don't get 64 drafter calls and 64 verify passes per round; you get one of each, 64 rows wide. Concurrency makes each call wider, not more frequent.

**The target runs every round.** It isn't run once and then left alone: every round has a target forward, the verify. That pass is not an extra cost on top of decoding. It *replaces* the ordinary decode step, and returns τ tokens instead of 1.

**The weights never stay on the chip.** They live in HBM, and on-chip memory is tiny (about 50 MB of L2 on an H200, against 16 GB of weights for an 8B model and hundreds of GB for the big MoEs). Every forward pass streams all the weights from HBM again; that streaming *is* the 3.4 ms. The verify pass isn't cheap because the weights are "already loaded". It costs the same as a decode step because the one read of the weights is used for all k+1 positions at once.

So the tradeoff is

```text
plain:   N tokens = N × t_target
spec:    N tokens = (N / τ) × (t_verify + t_draft)
win  ⇔  τ > (t_verify + t_draft) / t_target
```

At batch 1 (8B model, 100 tokens, k = 4, α = 0.8 so τ = 3.36, a drafter step of 0.3 ms): plain decoding takes 100 × 3.4 = 340 ms. Speculative decoding takes 100 / 3.36 ≈ 30 rounds × (3.4 + 4 × 0.3) = 4.6 ms ≈ 137 ms, a 2.5× speedup.

### One verify pass ≈ one decode step, with three caveats

The rule of thumb holds while decoding is memory-bound. Three things break it:

1. **It's about equal, not equal.** k+1 positions mean a little more attention, LM-head and sampling work, and draft trees add a custom attention mask. At small batch a verify pass costs a few percent to around 20% more than a plain step.
2. **Large batches.** The pass stays "free" only while batch × (k+1) stays under the ~206-token crossover. Past it, time grows with tokens: roughly t_verify ≈ t_decode × max(1, batch × (k+1) / 206) on an H200 for a dense model. Batch 1 with k = 4 is 5 tokens, the same cost. Batch 64 is 320 tokens, about 1.6×.
3. **MoE.** Extra tokens route to extra experts. One token on DeepSeek-V4.1-Flash reads 6 of 384 experts; five can read up to 30, so even at batch 1 the verify reads more bytes than a decode step. At large batch most experts are read anyway and the compute effect of caveat 2 takes over.

Concurrency doesn't add rounds, but it makes each round dearer: verify and drafting get wider while τ stays the same, so the right-hand side of the inequality grows and the speedup shrinks, from 2.5× toward 1.5× in the example and below 1× at very large batch. For large MoE models, and for RL rollouts with wide batches, measure the ratio rather than assume it: serving engines log verify time and accept length per step.

## A separate small model

The original form (Leviathan et al. and Chen et al., 2023) drafts with a small model from the same family, say a 1B model for a 70B target, run autoregressively for k steps. It needs no training beyond sharing the tokenizer. Its weakness is that it sees only token ids, never what the target is "thinking", so acceptance is middling, and it has its own KV cache to keep in sync.

## DeepSeek-V3: multi-token prediction

DeepSeek-V3 attached D sequential MTP modules to the main model (D = 1 in the release). Module k predicts token i+k+1 from the previous depth's hidden state and the embedding of the next known token:

```text
hᵢᵏ    = Mₖ · [ RMSNorm(hᵢᵏ⁻¹) ; RMSNorm(Emb(t_{i+k})) ]     # 2d → d
hᵏ     = TransformerBlockₖ(hᵏ)
logits = SharedHead(hᵏ)                                     # embedding and head shared with the trunk
```

It was trained **jointly with pretraining**: loss = L_main + (λ/D)·Σ L_MTPᵏ, with λ = 0.3 early and 0.1 later. The extra loss gives the trunk a denser training signal, and at inference the module doubles as a one-token drafter. DeepSeek reported the second token accepted 85–90% of the time, for about 1.8× tokens per second. The limit is that it is trained for depth 1: running it deeper to draft more tokens gives fast-decaying acceptance.

### NEXTN: the same module under its serving name

NEXTN is not a different method. It is MTP under the name that configs and serving engines use:

| Where | Name |
|---|---|
| DeepSeek-V3 paper | MTP module |
| Hugging Face `config.json` | `num_nextn_predict_layers` |
| SGLang | `--speculative-algorithm NEXTN`; draft classes like `DeepseekV3ForCausalLMNextN`, `Glm4MoeForCausalLMNextN` |
| vLLM | `deepseek_mtp` / `mtp` |
| Megatron | `mtp_num_layers` |

In a checkpoint the module is stored as one extra layer past the last real one. GLM-5.3 has 78 layers (0–77) and `num_nextn_predict_layers: 1`, so the module is layer 78:

```text
model.layers.78.enorm          RMSNorm on the embedding of the next known token
model.layers.78.hnorm          RMSNorm on the trunk's last hidden state
model.layers.78.eh_proj        2d → d projection (the paper's M_k)
model.layers.78.self_attn.*    a full decoder layer: attention ...
model.layers.78.mlp.*          ... and a full MoE
model.layers.78.shared_head.norm
```

These map one-to-one onto the formula above. There is no separate embedding or LM head: the module shares the trunk's.

SGLang runs NEXTN through its EAGLE code path, with this layer loaded as the draft model, so EAGLE's settings apply (`speculative_num_steps`, `eagle_topk`, `num_draft_tokens`). That is code reuse, not shared ancestry. **Depth is separate from the layer count:** one trained module can be run recursively to draft 2 or 3 tokens per round. It was trained only for depth 1, so acceptance falls quickly at the deeper steps; the best depth is usually small and worth measuring for each model and batch size.

Two practical points. The NEXTN layer ships with the checkpoint but LoRA doesn't target it, so after fine-tuning it still predicts the base model's next token and acceptance drifts. And `num_nextn_predict_layers` doesn't always mean V3-style MTP: on DeepSeek-V4.1-Flash it counts DSpark stages (below).

## EAGLE 1, 2 and 3

EAGLE's insight is that the target's top hidden features are easier to extrapolate than tokens. A separate small model sees only token ids, "The capital of France is", and has to work out on its own what comes next; a 1B model understands far less than the 70B target, so its guesses often differ. EAGLE starts instead from the target's top hidden feature f_t, the vector at the last layer just before the LM head turns it into logits. The big model has already done the hard work: f_t encodes the context, the topic, the syntax and what the model is about to say. The drafter only has to answer "given where the big model's internal state is now, where will it be one step later?", then push its guess through the target's own frozen LM head.

That is easier for three reasons. Features change smoothly from one position to the next, so predicting a small step of a continuous vector is a gentler problem than picking one of 150K discrete tokens. The feature already carries the target's preferences, so its LM head turns the guess into a distribution q close to the target's p, which is exactly what verification checks. And because the 70B model did the understanding, one small layer is enough. (Guessing a novel's next sentence from the words so far is hard; guessing it from the author's plan for the chapter is much easier.)

The next feature isn't fully determined by the current one: after "The cat sat on the", f_{t+1} looks different if "mat" was sampled than if "sofa" was. So EAGLE also feeds in the embedding of the sampled token, which tells the drafter which branch to follow. That is the fc(f, e(t)) below:

```python
class EagleDrafter:   # fc: concat 2d -> d; M: one decoder layer; embed and lm_head shared with the target
    def draft(self, tokens, target_hidden, k):
        f, t = target_hidden[-1], tokens[-1]
        drafts, qs = [], []
        for _ in range(k):                                   # k SEQUENTIAL passes of M
            f = self.M(self.fc(cat(f, self.embed(t))), kv_cache=self.kv)
            q = softmax(self.lm_head(f))
            t = sample(q)
            drafts.append(t); qs.append(q)
        return drafts, qs
```

- **EAGLE-1** trains the layer to predict the target's next feature, using the feature plus the embedding of the token one step ahead. Conceptually close to MTP, but bolted on after training with the target frozen.
- **EAGLE-2** grows a dynamic draft *tree*: it expands the branches it is most confident in, and the target verifies the whole tree in one pass with a tree-shaped attention mask, keeping the longest accepted path.
- **EAGLE-3** drops the feature-regression loss and trains on tokens only, fuses low, middle and high target layers instead of just the top one, and adds **training-time test**: during training the drafter is fed its own earlier outputs, so it learns to recover from its own drift. It also fuses low, middle and high layers because the top layer is specialised for the single next token and says less about tokens further ahead. While drafting, only the first feature comes from the target; after that the drafter feeds on its own predictions and errors build up, which is the drift training-time test is there to fix. It is the baseline most papers compare against.

The weakness is in the loop: k drafted tokens cost k sequential passes of the drafter.

## DFlash and DFlash2: a whole block in one pass

DFlash (Chen et al., 2026) removes the loop. The input is the last committed token followed by B − 1 mask tokens, and a 5-layer drafter fills in all B positions in **one forward pass**, like a single step of a block-diffusion model. Drafting cost is nearly flat in block size, whether B is 8 or 16. The target's hidden states are projected into the **keys and values of every drafter layer**, not just fed at the input, so the drafter stays tied to the target's context at every depth.

On Qwen3-4B, GSM8K, EAGLE-3 and DFlash accept the same 4.2 tokens per round, but DFlash runs 3.3× faster than plain decoding against EAGLE-3's 2.1×. The whole win is cheaper drafting.

The cost is that positions inside a block are predicted independently: nothing tells position 3 which token position 2 sampled. Acceptance decays along the block (0.87 → 0.78 on code, in the DSpark paper's measurements). **DFlash2** patches this: it keeps the top candidates at each position, mixes neighbouring positions with a small grouped convolution (kernel size 2), and a selector re-ranks to a top-16 shortlist and traces one coherent path. Reported: 3.43× on Qwen3.8-27B at concurrency 1, against 2.59× for that model's own MTP.

## DSpark: a parallel block with a Markov fix

DSpark (DeepSeek, June 2026) keeps DFlash's one-pass block, fixes the dependency between positions with a tiny sequential head, and adds a scheduler that decides how many drafts are worth verifying. The DeepSeek-V4.1-Flash checkpoint ships it; the shapes below are from its `config.json` and the reference `inference/model.py`:

| Part | DeepSeek-V4.1-Flash |
|---|---|
| Draft block | `dspark_block_size` 5: the anchor token plus 4 copies of a noise token (`dspark_noise_token_id` 128799) |
| Target features | `dspark_target_layer_ids` [37, 38, 39], the last 3 of 40 layers, concatenated (3 × 5,120) and projected to 5,120 |
| Drafter body | 3 stages stored under `mtp.*`, each a full V4 block: MoE with 128 experts, top-3 (the trunk has 384, top-6), sliding attention over 128 tokens |
| Attention | target features become K/V in a 128-token window; the 5 draft positions attend to that window and to each other in both directions |
| Markov head | embedding V → 256 and head 256 → V; adds a logit bias to position i based on the token just sampled at position i − 1 |
| Confidence head | linear + sigmoid over (hidden state, Markov embedding); predicts each position's chance of being accepted |

```python
class DSparkDrafter:
    def draft(self, tokens, target_hidden_by_layer, B=5):
        ctx = self.main_proj(cat(target_hidden_by_layer[37], [38], [39]))
        self.window_kv.append(self.wkv(ctx))                  # 128-token sliding window of target K/V

        x = self.embed([tokens[-1]] + [NOISE] * (B - 1))      # anchor + 4 noise tokens
        for blk in self.blocks:                               # ONE pass over all B positions
            x = blk(x, attend_to=self.window_kv, within_block="bidirectional")
        U = self.lm_head(self.norm(x))                        # [B, V] base logits

        prev, drafts, qs, embs = tokens[-1], [], [], []
        for i in range(B):                                    # cheap loop: a rank-256 lookup only
            bias, e = self.markov(prev)
            q = softmax(U[i] + bias)
            prev = sample(q)
            drafts.append(prev); qs.append(q); embs.append(e)
        conf = sigmoid(self.conf_head(cat(x, stack(embs))))   # P(accept) per position
        k = scheduler.pick_len(cumprod(conf), batch_load)     # how many drafts to send
        return drafts[:k], qs[:k]
```

EAGLE loops over its whole decoder layer; DSpark runs its heavy blocks once and loops only over a vocabulary-sized lookup. Each position is still a proper softmax, so the accept rule applies unchanged.

The three extra parts work in sequence in every round: the Markov head fixes the tokens inside the block, the confidence head predicts which of them will survive, and the scheduler uses that prediction to decide how many to send to the target.

```text
target hidden states (layers 37, 38, 39)
        │
3 MoE blocks, ONE pass over [anchor, noise×4]  →  U: [5, V] base logits
        │
Markov head, 5 tiny sequential steps          →  5 draft tokens + q for each
        │
confidence head                                →  c₁…c₅, P(accept) per position
        │
scheduler, across the whole batch              →  send only the first k drafts
        │
target verify → accept/reject as usual
```

### The Markov head: a low-rank bigram table

The backbone fills all 5 positions before any token has been sampled, so position 2 can't know what position 1 turned into. Suppose the context is "…flew from" and position 1 is split between "New" (0.5) and "Los" (0.5). Position 2's logits U₂ split between "York" and "Angeles", and you can sample "New Angeles", which the target rejects.

The Markov head adds a correction that depends on the token actually sampled one position earlier. A full table of "bias on the next token given the previous token" would be V × V = 129,280² ≈ 16.7 billion entries. DSpark factors it at rank 256:

```text
bias[prev, :] = E[prev] · H        E: V × 256  (a real table lookup)
                                   H: 256 × V  (a small matrix product)     ≈ 66M parameters
```

So position i's logits have two parts:

```text
logits_i = U_i                       + bias(token_{i−1})
           backbone, one pass:         Markov head:
           context + target features,  the token actually sampled
           but not what was sampled    just before
```

U_i carries the deep information; the bias carries the one thing U_i couldn't know. If position 1 sampled "New", the bias for prev = "New" pushes "York" up and "Angeles" down. The rank limit means it learns the main patterns ("New" → "York", "(" → ")", "def" → a function name) rather than every pair.

It looks back exactly one token. Position 3 sees token 2 through the bias but token 1 only through what the backbone already guessed, so a pattern like "Los Angeles Lakers" isn't fully captured. DeepSeek tried an RNN head that carries more history; it gained only a little, mostly on long blocks. And it never touches the backbone: the bias is added to the logits after the 3 MoE blocks have run, which is why the 5-step loop is cheap. The 256-dimensional row E[prev] has a second use as an input to the confidence head.

### The confidence head: which drafts will survive

```python
c_i = sigmoid( Linear( concat(x_i, e_i) ) )   # x_i: backbone hidden (5,120), e_i: Markov embedding (256)
```

c_i estimates the chance draft i is accepted, given that drafts 1…i−1 were. It is trained with binary cross-entropy against the analytic acceptance rate Σ min(p, q) = 1 − TV(p, q)/2, which is exact during training because the target's p is known, rather than a noisy 0/1 outcome. The raw head is overconfident; one temperature per position brings its calibration error to about 1%.

From the c's come the chance each prefix survives, S_k = c₁·c₂·…·c_k, and the expected tokens if k drafts are verified, τ(k) = 1 + S₁ + … + S_k. Two requests in the same batch:

| | c₁…c₅ | S₁…S₅ | τ(5) | τ(3) | τ(1) |
|---|---|---|---|---|---|
| A (easy code) | .95 .90 .85 .50 .30 | .95 .86 .73 .36 .11 | 4.00 | 3.53 | 1.95 |
| B (open chat) | .60 .40 .30 .20 .10 | .60 .24 .07 .01 .00 | 1.93 | 1.91 | 1.60 |

For B, drafts 3–5 add 0.07 + 0.01 + 0.00 expected tokens, yet each takes a slot in the verify pass.

### The scheduler: how many drafts each request sends

Under light load extra verify slots are nearly free, so send everything: 12 verify tokens for an expected 5.93 accepted. Under heavy load every slot costs target compute, and B's fourth draft wastes a slot another request could use. The scheduler maximizes throughput for the whole system:

```text
maximize   Σ_requests τ_r(k_r)  ×  steps_per_sec( Σ_r (k_r + 1) )
           expected tokens         profiled engine speed at that verify width
```

It sorts every (request, position) candidate by S, adds them one at a time while throughput still improves, and stops at the first that doesn't help. Under heavy load A might get k = 3 or 4 and B k = 1; in DeepSeek's production it is about 4–6 per request under moderate load and fewer at saturation.

The cut uses only drafter-side information, never the target's verdict, so it doesn't change the output: a shorter prefix just means fewer drafts are checked, and every draft that is checked still goes through the exact accept rule. In production the scheduler uses confidences from two rounds earlier, so the CPU can plan the next batch while the GPU is still running.

DeepSeek's reference `inference/model.py` implements the Markov loop and the confidence head (`forward_head` returns tokens, logits and confidence). The scheduler isn't there; it lives in the serving engine (vLLM's `dspark` method, DeepSeek's DeepSpec). A cut tuned for low-load serving may be too generous for wide RL rollout batches, so check the profiled throughput curve against the batch sizes you actually run.

**Training** is a separate stage after pretraining, with the trunk frozen, unlike V3's MTP: 0.1 × cross-entropy + 0.9 × total-variation distance to the target (a direct proxy for acceptance) + 1.0 × binary cross-entropy on the confidence head, with position i weighted by exp(−(i−1)/γ). Reported: 26–31% more tokens per round than EAGLE-3 and 16–18% more than DFlash on Qwen3 4B–14B, and 60–85% faster per-user generation than MTP-1 in DeepSeek's production serving of V4-Flash.

One trap for anyone fine-tuning V4.1-Flash: its config says `num_nextn_predict_layers: 3`, but those three layers are DSpark stages, not V3-style MTP modules. A trainer that maps them as standard MTP will look for tensors that don't exist (`enorm`, `hnorm`, `e_proj` and others), leave them at their initialisation without a warning, and then let the MTP loss bend the trunk to compensate. Turn MTP off when fine-tuning it.

## Parallel Reconsideration: a second guess where the drafter is unsure

Parallel Reconsideration (Le et al., Google, 2026) starts from a measurement on an EAGLE-3.1 drafter for Llama-3.1-8B. The drafter is rarely confidently wrong: when its top-1 probability is ≥ 0.9, 95.6% of its guesses are accepted, falling to 7.3% in its least confident bucket. And 17% of its rejected guesses are at positions where the target was decisive (≥ 0.9 on one token), so a right answer existed and one pass of one small layer just didn't find it.

The fix is to spend more drafter compute only where the drafter hesitates, without adding sequential steps:

- **Reconsideration step.** Stay at position p and run the drafter layer again, steered by a learned self-query Q instead of a token embedding: f¹ₚ = M(fc(f⁰ₚ, Q(f⁰ₚ))), then sample a second guess from head(f¹ₚ). A token embedding tells M "move to the next position"; Q tells it "look at this one again".
- **Gate.** A small halting gate decides, per position and depth, whether another pass is worth it: λᵣ = σ(gate(fʳₚ)), and q(r) = λᵣ · Π_{s<r} (1 − λₛ) is the chance of stopping at depth r. Confidence alone can't tell a fixable position from a truly ambiguous one, so this is learned.
- **Free, because parallel.** The next draft step and the reconsideration both read only f⁰ₚ, so they are batched into the same forward of M. The drafter is memory-bound, so the extra rows cost 1.5–2.2% more time per round.
- **On the tree.** Each round it reconsiders the nodes most likely to be where the draft breaks, ranked by log P(reach v) + log(1 − max π_one(·|v)), and adds the reconsidered tokens as extra children rather than replacements. The target still verifies the same number of nodes per round.

Training needs care, because both guesses are read out at serving time:

```text
L = Σₚ [ CE(head(f⁰ₚ))                   one-pass head, always fully weighted
       + Σ_{r≥1} sg[q(r)] · CEʳₚ          each deeper head, weighted by how often the gate stops there
       + Σ_{r≥0} q(r) · sg[CEʳₚ]          the gate learns to stop where the loss is lowest
       − β · H(��ₚ[q]) ]                   entropy bonus so no depth is abandoned
```

Train only the second guess and the first one degrades, shortening every draft. Train both equally and they collapse to the same answer (f¹ ≈ f⁰). Across Llama-3.1-8B, Qwen3-8B and Gemma-3-12B on one H200 with SGLang, it gains 5.3–10.2% tokens per round and 3.5–9.2% speedup over EAGLE-3.1 at the same verification budget. Giving EAGLE a second layer instead raises acceptance 2% and *loses* 7% of speedup, because the extra layer runs at every position.

The caveats: it compares only against EAGLE-3.1, not DFlash or DSpark, and every target is a dense 8–12B model. For block drafters there is no next sequential step to hide the extra pass behind, so the trick would have to fold the extra rows into the single block pass. That is untested. The transferable idea is the training recipe for an uncertainty-gated second head, which could plausibly sit on top of DSpark's confidence head.

## Family tree: is it all MTP? Is it all EAGLE?

Neither. "MTP" has two meanings. Narrowly it is DeepSeek-V3's module, and NEXTN is exactly that. Broadly it means any multi-token prediction, including the pretraining objective with parallel future-token heads (Gloeckle et al., 2024) and Medusa heads, but papers don't use the word that way for DFlash or DSpark. EAGLE, likewise, is one member of a family rather than its root. The real superset is speculative decoding, and these are kinds of drafter inside it:

```text
speculative decoding  (draft → verify → accept/reject; always lossless)
├── separate small model           token ids only
└── drafters that read the target's hidden states  ("feature-level")
    ├── one token per drafter pass
    │   ├── MTP = NEXTN             built in, trained during pretraining
    │   ├── EAGLE 1/2/3             added later, target frozen
    │   └── Parallel Reconsideration (gated second guesses on top of EAGLE)
    └── a whole block per drafter pass
        ├── DFlash / DFlash2        added later, target frozen
        └── DSpark                  ships in the V4/V4.1 checkpoint, trained after pretraining, trunk frozen
```

They came from different directions. MTP grew out of multi-token prediction as a *training objective*; drafting was a side use. EAGLE is an add-on drafter that extrapolates features. DFlash comes from block diffusion. DSpark builds on DFlash. What they share with EAGLE, and what they don't:

| | Shares with EAGLE | Differs |
|---|---|---|
| MTP / NEXTN | last hidden state + next-token embedding, nearly EAGLE-1's input | trained jointly with pretraining; ships in the checkpoint; mainly a training objective |
| DFlash | conditions on features from several layers, like EAGLE-3 | a whole block per pass; features enter every layer's K/V |
| DSpark | feature conditioning; research checkpoints named after training-time test (`ttt7`) | parallel block + Markov head + confidence-driven verify length |
| Parallel Reconsideration | built on EAGLE-3.1 | adds gated second guesses |

Only Parallel Reconsideration is really "EAGLE plus something". They look alike because SGLang reuses its EAGLE worker for NEXTN, because EAGLE-3 is everyone's baseline, and because NEXTN's input fc([norm(h); norm(emb(t))]) and EAGLE-1's fc(f, e(t)) converged on the same idea within months. DSpark adds to the confusion by storing its stages under `mtp.*` and counting them in `num_nextn_predict_layers`, though DeepSeek describes it as *replacing* MTP-1. MTP also differs in kind: its extra loss improves the trunk itself, so it can matter even if you never decode speculatively; EAGLE, DFlash and DSpark leave the model unchanged.

To place a new method, three questions do better than its family name: one token per drafter pass or a block? Trained with the model or added afterwards on a frozen target? Shipped in the checkpoint or not?

## Side by side

| | Drafts with | Sees the target through | Tokens per drafter pass | Training | Main weakness |
|---|---|---|---|---|---|
| Small model | a 1B LM | token ids only | 1 | separate | low acceptance |
| DeepSeek-V3 MTP | 1 transformer block | previous hidden state, at the input | 1 | joint with pretraining | depth 1 only |
| EAGLE-3 | 1 layer + tree | fused low/mid/high features, at the input | 1 (tree) | target frozen, training-time test | k sequential passes |
| DFlash | 5 layers | features as K/V in every layer | B (8–16) | target frozen | positions independent |
| DFlash2 | DFlash + conv + selector | same | B | target frozen | — |
| DSpark | 3 MoE blocks + Markov head | last 3 layers as K/V, 128-token window | 5, adaptive verify | target frozen, TV loss | — |
| Parallel Reconsideration | EAGLE + gated second guesses | as EAGLE | 1 (tree), ~2% wider | target frozen | tested on dense 8–12B only |

## When the target is being trained

A drafter is fitted to one target. Fine-tune the target and its distribution moves; the drafter doesn't. The output stays exactly correct, because the accept rule guarantees it whatever the drafter does, but acceptance drops and so does the speedup. A LoRA that moves the model a lot can lose much of the drafter's value. The fix is cheap: retrain or distil the drafter on the fine-tuned model's outputs with the target frozen.

RL makes this continuous, since the policy changes every step. The serving engine (SGLang, vLLM) runs the drafter but doesn't train it, so keeping a drafter aligned during RL is a choice among three options, cheapest first:

1. **Leave the drafter frozen and watch acceptance.** A LoRA policy moves little, so a stock drafter may stay good enough. Log tokens per round each step and act only if it drops.
2. **Refresh the drafter on the rollouts.** Rollouts are free training data: tokens, and the target's hidden states if you keep them. A few hundred drafter-only steps every N RL steps keeps it aligned.
3. **Train it jointly with the policy,** as an MTP or DSpark loss inside the trainer, so it always matches the current weights. This is the most complex option and walks straight into the V4.1 MTP-vs-DSpark trap above.

Rollouts stay on-policy whichever you pick, because the accept rule samples exactly from the current policy. Two RL details cut the gain: rollouts sample at temperature 1, where acceptance is well below greedy benchmarks (Llama-3.1-8B on MT-Bench drops from 4.6 to 2.7 tokens per round in the Parallel Reconsideration paper), and rollout batches are large, so verification isn't free. Speculative decoding pays most in the tail of a rollout batch, when only a few long generations are still running at small batch size.

## Cheat sheet

- Decoding at small batch is memory-bound: an H200 needs ~206 FLOPs per byte to be compute-bound, and batch-1 decoding does 1. Scoring 6 tokens reads the same bytes as scoring 1.
- Verification is one pass over the known drafts with a causal mask, like prefill; the sequential dependency lives in "stop at the first rejection".
- Accept with min(1, p/q); on rejection resample from norm(max(0, p − q)); if all pass, take a bonus token. The output is distributed exactly as the target's.
- Tokens per round τ = (1 − α^(k+1)) / (1 − α); speedup ≈ τ / (1 + t_draft / t_target).
- Sequential drafters (MTP, EAGLE) pay k drafter passes; block drafters (DFlash, DSpark) pay about one.
- The loop runs once per round (≈ output length ÷ τ), not once per request; concurrency makes each call wider, not more frequent.
- One verify pass ≈ one decode step at small batch on a dense model, because the weights are re-read from HBM every pass either way. Large batches and MoE make it dearer.
- NEXTN = MTP under its config/serving name; SGLang runs it through the EAGLE worker. MTP, EAGLE, DFlash and DSpark are siblings under speculative decoding, not one inside another.
- DSpark's Markov head is a rank-256 bigram correction on the logits; the confidence head predicts survival; the scheduler turns survival into a per-request verify length.
- On V4.1-Flash, the 3 `mtp.*` layers are DSpark stages, not V3 MTP. Turn MTP off when fine-tuning.
- Big batches and MoE both make verification cost grow; the gains shrink accordingly.
- Fine-tuning or RL never makes the output wrong, only slower. Watch tokens per round.

## References

- Leviathan, Kalman, Matias, *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.
- DeepSeek-AI, *DeepSeek-V3 Technical Report*, 2024 (multi-token prediction).
- Li, Wei, Zhang, Zhang, *EAGLE*, ICML 2024; *EAGLE-2*, EMNLP 2024; *EAGLE-3*, NeurIPS 2025.
- Chen, Liang, Liu, *DFlash: Block Diffusion for Flash Speculative Decoding*, ICML 2026, [arXiv 2602.06036](https://arxiv.org/abs/2602.06036).
- Cheng et al., *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*, [arXiv 2607.05147](https://arxiv.org/abs/2607.05147), 2026.
- DeepSeek-AI, *DeepSeek-V4.1-Flash*, [arXiv 2609.19969](https://arxiv.org/abs/2609.19969), 2026.
- Le et al., *Give the Drafter a Second Chance to Guess: Parallel Reconsideration for Speculative Decoding*, [arXiv 2611.05724](https://arxiv.org/abs/2611.05724), 2026.
- LMSYS, [*The next generation of speculative decoding: DFlash and Spec V2*](https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/), 2026.
