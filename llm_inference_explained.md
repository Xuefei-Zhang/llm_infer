# Understanding LLM inference for C++ engineers

This guide follows the executable example in [README.md](README.md). The 20-token vocabulary and random weights make the computation small enough to inspect. The six prompt formats in [use_cases.py](use_cases.py) demonstrate how inputs are assembled. The model has never been trained to answer them.

## Architecture overview

```mermaid
flowchart TD
    A[Prompt] --> B[Token IDs]
    B --> C[Embedding lookup plus position]
    C --> D[Stack of Transformer blocks]
    D --> E[Linear projection to vocabulary logits]
    E --> F[Last position only]
    F --> G[Temperature and softmax]
    G --> H[Top-k and top-p filters]
    H --> I[Sample and append one token ID]
    I --> J{EOS or limit reached?}
    J -->|No| C
    J -->|Yes| K[Decode the complete sequence]
```

A forward pass ends at the logits. The generation loop calls it once per new token. If the prompt consumes the whole context or the requested token count is zero, the loop is skipped.

## Tokenization and embeddings

`Tokenizer.encode("Hello, world!")` yields `[4, 16, 5, 18]`. Words are lowercased. Special strings such as `</s>` stay intact, and punctuation is separated from adjacent words. Each unknown word becomes one `<unk>`. Normalized whitespace and unknown spellings cannot be recovered by decoding.

A C++ implementation could store the vocabulary in an `std::unordered_map<std::string, int>` and the reverse mapping in a vector indexed by ID. In the numerical path, use a flat row-major buffer for the embedding table. With width `D`, element `j` of token `id` starts at offset `id * D + j`. Check the bounds first. NumPy would otherwise interpret a negative ID as indexing from the end of the table.

For each position `t`, the model adds a fixed encoding to the selected row. Coordinates `2i` and `2i+1` use the sine and cosine of `t / 10000^(2i/D)`. An odd width leaves the final sine unpaired. The width must divide evenly among the attention heads.

## The forward pass

Let `B` be batch size, `T` sequence length, `D` embedding width, `H` number of heads, `d = D / H` and `V` vocabulary size. The example uses `B=1, T=4, D=9, H=3, V=20`.

| Operation | Tensor shape | Example |
|---|---|---|
| Integer IDs | `[B,T]` | `[1,4]` |
| Token embeddings plus positions | `[B,T,D]` | `[1,4,9]` |
| Each projected Q, K and V after splitting heads | `[B,H,T,d]` | `[1,3,4,3]` |
| Attention scores and probabilities | `[B,H,T,T]` | `[1,3,4,4]` |
| Merged and projected attention result | `[B,T,D]` | `[1,4,9]` |
| ReLU hidden layer | `[B,T,4D]` | `[1,4,36]` |
| Output of each block | `[B,T,D]` | `[1,4,9]` |
| Final logits | `[B,T,V]` | `[1,4,20]` |

In `SimpleLLM.forward`, the input must be a nonempty integer matrix with IDs in `[0, V)` and `T <= max_seq_len`. Each batch row is processed independently. The model builds a causal mask. It does not infer padding from token ID 0.

### Scaled dot-product attention

For each batch row and each head, compute

```text
Q = X Wq       K = X Wk       V = X Wv
scores = Q Kᵀ / sqrt(d) + mask
weights = softmax(scores, axis=last)
output = weights V
```

Here `V` in the equations is the value matrix. Only the last two axes of K are transposed. In C++, this is a batch of matrix products, one per head. NumPy's transpose can change strides without copying, so a subsequent reshape may need to materialize a contiguous buffer.

For a three-token input, each row can see its own position and every earlier one.

```text
          key 0   key 1   key 2
query 0       0    -inf    -inf
query 1       0       0    -inf
query 2       0       0       0
```

Adding `-inf` makes the corresponding softmax weight zero. With all unmasked scores equal and scalar values `[1, 3, 8]`, the three outputs are the prefix means `[1, 2, 4]`. An entirely masked row has no probability distribution and raises `ValueError`. Custom masks passed to `AttentionLayer` must be additive numeric arrays that broadcast to the score shape. A boolean array would add zeros and ones, so the layer rejects it.

### Residual paths and normalization

```mermaid
flowchart LR
    A[Input] --> B[Multi-head attention]
    A --> C[Add]
    B --> C
    C --> D[Layer norm]
    D --> E[Linear, ReLU, linear]
    D --> F[Add]
    E --> F
    F --> G[Layer norm]
```

Each normalization computes the mean and variance across the last axis, adds `1e-6` to the variance before taking its square root and multiplies by the learned-form scale initialized to ones. The feed-forward network changes the width from `D` to `4D` and back. Neither operation mixes time steps.

## Sampling and generation

1. Take `logits[0, -1]`. A finite positive temperature scales the logits. Stable softmax subtracts the row maximum before exponentiation. Individual `-inf` entries are allowed. NaN, positive infinity and all-masked rows are rejected.
2. A positive `top_k` retains at most that many candidates. A tie goes to the lower ID first. Setting `top_k=1` is greedy. Zero or a value at least as large as the vocabulary leaves all candidates available.
3. After renormalizing, `0 < top_p < 1` keeps the shortest descending prefix that reaches the target mass, including the crossing token. The endpoints 0 and 1 disable this filter. Renormalize again and sample in the original token ID order.
4. Append the ID. A sampled `</s>` remains visible and ends generation. Otherwise repeat until the requested count or context capacity is reached.

For example, start with probabilities `[0.50, 0.30, 0.20]`. At `top_k=2` they become `[0.625, 0.375, 0]`. With `top_p=0.60` just the first token survives. At `top_p=0.70` the second is needed too. The tests inspect the probability vector passed to the random draw, so they can detect an incorrect filter without relying on lucky samples.

An empty prompt is bootstrapped with a hidden `<s>` and consumes one position. A nonempty prompt gets no automatic prefix. A prompt longer than the configured capacity raises `ValueError`. The returned string includes the decoded prompt and continuation.

## Cost and limitations

With fixed width and batch size, attention builds a quadratic `T × T` array per head. Its value and score products cost `O(B T² D)` per layer, and the dense projections and feed-forward layers cost `O(B T D²)`. The output projection costs `O(B T D V)`. Weights and the precomputed position table also occupy memory between calls.

This teaching loop recomputes every prefix on the CPU. It has no key/value cache, model loading, training, quantization or GPU execution. To study numerical behavior, run `python3 -m unittest discover -s tests -v` from the project directory. The independent-prefix test checks that changing future tokens cannot change past logits.
