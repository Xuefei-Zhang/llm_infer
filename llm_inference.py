"""
LLM Inference Implementation
============================

This module implements a simplified version of Large Language Model inference
to help C++ engineers understand the core concepts involved in LLM inference.

C++ Engineer Notes:
- Think of classes as structs with methods (like C++ classes)
- NumPy arrays are similar to std::vector<std::vector<T>> but more efficient
- Memory layout matters: row-major vs column-major storage
- Python's reference counting vs C++ manual memory management
"""

import math
from numbers import Real
import re
import time
from typing import List, Optional, Tuple

import numpy as np


def _check_count(name: str, value: int, minimum: int = 1) -> None:
    if (not isinstance(value, (int, np.integer)) or isinstance(value, bool)
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _head_dim(embed_dim: int, num_heads: int) -> int:
    _check_count("embed_dim", embed_dim)
    _check_count("num_heads", num_heads)
    if embed_dim % num_heads:
        raise ValueError("embed_dim must be divisible by num_heads")
    return embed_dim // num_heads


def _softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Normalize each row. A masked (-inf) entry gets zero probability."""
    maximum = np.max(x, axis=-1, keepdims=True)
    if not np.isfinite(maximum).all():
        raise ValueError("Each row needs a finite maximum (no NaN, +inf or fully masked rows)")
    # With a tiny temperature shift first to keep the maximum at zero.
    # With a large one scale first to avoid overflow subtracting opposite extremes.
    with np.errstate(over="ignore", under="ignore"):
        if temperature > 1:
            shifted = x / temperature - maximum / temperature
        else:
            shifted = (x - maximum) / temperature
        log_total = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
        return np.exp(shifted - log_total)


class Tokenizer:
    """
    A simple tokenizer that maps text to tokens and vice versa.
    Similar to tokenizers used in HuggingFace Transformers.

    C++ Equivalent:
    struct Tokenizer {
        std::unordered_map<std::string, int> vocab;
        std::unordered_map<int, std::string> inv_vocab;
        // Methods would be similar to Python
    };
    """

    def __init__(self):
        # Vocabulary mapping tokens to IDs
        # C++ equivalent: std::unordered_map<std::string, int> vocab
        self.vocab = {
            "<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3,
            "hello": 4, "world": 5, "how": 6, "are": 7,
            "you": 8, "today": 9, "good": 10, "morning": 11,
            "afternoon": 12, "evening": 13, "night": 14,
            ".": 15, ",": 16, "?": 17, "!": 18, " ": 19
        }

        # Reverse vocabulary mapping IDs to tokens
        # C++ equivalent: std::unordered_map<int, std::string> inv_vocab
        self.inv_vocab = {v: k for k, v in self.vocab.items()}

    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs.
        Note: This is a simplified tokenizer. Real tokenizers use more sophisticated algorithms
        like Byte-Pair Encoding (BPE) or SentencePiece.

        C++ equivalent: std::vector<int> encode(const std::string& text)
        """
        # Match special tokens first, then whole words and individual punctuation.
        tokens = re.findall(r"</?s>|<pad>|<unk>|\w+|[^\w\s]", text.lower())
        return [self.vocab.get(token, self.vocab["<unk>"]) for token in tokens]

    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs back to text.

        C++ equivalent: std::string decode(const std::vector<int>& token_ids)
        """
        pieces = []
        for token_id in token_ids:
            token = self.inv_vocab.get(token_id, "<unk>")
            if pieces and pieces[-1] != " " and token not in (".", ",", "?", "!", " "):
                pieces.append(" ")
            pieces.append(token)
        return "".join(pieces)


class AttentionLayer:
    """
    Implements multi-head attention mechanism.
    This is the core of Transformer architecture, similar to what's used in GPT, BERT, etc.

    C++ Engineer Perspective:
    - Weight matrices are like 2D vectors: std::vector<std::vector<float>>
    - Matrix multiplication is handled by BLAS libraries (Intel MKL, OpenBLAS)
    - Memory layout (row-major vs column-major) affects performance
    - Consider Eigen library for C++ tensor operations
    """

    def __init__(self, embed_dim: int, num_heads: int):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = _head_dim(embed_dim, num_heads)

        # Weight matrices for Query, Key, Value, and Output projections
        # C++ equivalent: std::vector<std::vector<float>> W_q(embed_dim, std::vector<float>(embed_dim))
        self.W_q = np.random.randn(embed_dim, embed_dim) * 0.02
        self.W_k = np.random.randn(embed_dim, embed_dim) * 0.02
        self.W_v = np.random.randn(embed_dim, embed_dim) * 0.02
        self.W_o = np.random.randn(embed_dim, embed_dim) * 0.02

    def scaled_dot_product_attention(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: Optional[np.ndarray] = None):
        """
        Compute scaled dot-product attention.
        Q: Query matrix (batch_size, num_heads, seq_len, head_dim)
        K: Key matrix (batch_size, num_heads, seq_len, head_dim)
        V: Value matrix (batch_size, num_heads, seq_len, head_dim)
        mask: additive scores broadcastable to (batch, heads, seq_len, seq_len).
              Use 0 for visible keys and -inf for hidden keys.

        C++ equivalent: Would use Eigen::MatrixXd or raw float pointers with BLAS
        """
        if (Q.ndim != 4 or Q.shape != K.shape or Q.shape != V.shape
                or Q.shape[1] != self.num_heads or Q.shape[3] != self.head_dim
                or 0 in Q.shape):
            raise ValueError("Q, K and V must share shape (batch, num_heads, seq_len, head_dim)")

        # Calculate attention scores
        # C++ equivalent: Eigen::MatrixXd scores = Q * K.transpose() / sqrt(d_k);
        d_k = Q.shape[-1]
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / math.sqrt(d_k)

        # Apply mask if provided (for causal attention in autoregressive models)
        # In C++, this would be element-wise addition with bounds checking
        if mask is not None:
            mask = np.asarray(mask)
            if mask.dtype.kind not in "iuf":
                raise ValueError("mask must be a numeric additive mask")
            # The mask can expand to match the scores, never the other way around.
            scores = scores + np.broadcast_to(mask, scores.shape)

        # Apply softmax to get attention weights
        attention_weights = self.softmax(scores)

        # Multiply weights with values
        # C++ equivalent: Eigen::MatrixXd output = attention_weights * V;
        output = np.matmul(attention_weights, V)

        return output, attention_weights

    def softmax(self, x: np.ndarray) -> np.ndarray:
        """Stable softmax implementation.

        C++ equivalent: Would implement with manual loop and proper floating-point handling
        """
        return _softmax(x)

    def forward(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forward pass of the attention layer.
        x: Input tensor (batch_size, seq_len, embed_dim)

        C++ equivalent: Would take Eigen::TensorMap or similar and return pair of tensors
        """
        if x.ndim != 3 or x.shape[2] != self.embed_dim or 0 in x.shape:
            raise ValueError("x must have shape (batch, seq_len, embed_dim)")
        batch_size, seq_len, embed_dim = x.shape

        # Linear projections (matrix multiplications)
        # C++ equivalent: BLAS sgemm/dgemm calls for matrix multiplication
        Q = np.dot(x, self.W_q)  # (batch_size, seq_len, embed_dim)
        K = np.dot(x, self.W_k)  # (batch_size, seq_len, embed_dim)
        V = np.dot(x, self.W_v)  # (batch_size, seq_len, embed_dim)

        # Reshape for multi-head attention
        # C++ equivalent: Reshaping would require careful memory layout management
        Q = Q.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        K = K.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        V = V.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Apply attention
        attn_output, attn_weights = self.scaled_dot_product_attention(Q, K, V, mask)

        # Reshape back to original dimensions
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, embed_dim)

        # Final linear projection
        output = np.dot(attn_output, self.W_o)

        return output, attn_weights


class FeedForwardNetwork:
    """
    Position-wise feed-forward network.
    Applied to each position separately and identically.

    C++ Engineer Perspective:
    - This is essentially two dense matrix multiplications with activation
    - Would use BLAS for matmul and vectorized operations for activation
    - Memory layout optimization is critical here
    """

    def __init__(self, embed_dim: int, ff_dim: int):
        _check_count("embed_dim", embed_dim)
        _check_count("ff_dim", ff_dim)
        # Weight matrices and bias vectors
        # C++ equivalent: Would allocate contiguous memory blocks
        self.W1 = np.random.randn(embed_dim, ff_dim) * 0.02
        self.b1 = np.zeros(ff_dim)
        self.W2 = np.random.randn(ff_dim, embed_dim) * 0.02
        self.b2 = np.zeros(embed_dim)

    def relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation function.

        C++ equivalent: std::max(0.0f, x) applied element-wise
        """
        return np.maximum(0, x)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass of the feed-forward network.
        x: Input tensor (batch_size, seq_len, embed_dim)

        C++ equivalent: Would use template parameters for dimensions to optimize at compile time
        """
        # Linear transform 1 + bias + activation
        # C++ equivalent: blas_gemm + vectorized add + vectorized ReLU
        hidden = self.relu(np.dot(x, self.W1) + self.b1)

        # Linear transform 2 + bias
        output = np.dot(hidden, self.W2) + self.b2
        return output


class TransformerBlock:
    """
    Single transformer block consisting of attention and feed-forward layers.
    Multiple blocks stacked form the full transformer model.

    C++ Engineer Perspective:
    - This represents a computational graph with skip connections
    - Memory management: inputs and outputs may share memory (in-place operations)
    - Cache efficiency: operations should maximize reuse of loaded data
    """

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int):
        self.attention = AttentionLayer(embed_dim, num_heads)
        self.ffn = FeedForwardNetwork(embed_dim, ff_dim)

        # Layer normalization parameters (gamma weights)
        # C++ equivalent: Would be float arrays allocated in contiguous memory
        self.layer_norm1 = np.ones(embed_dim)
        self.layer_norm2 = np.ones(embed_dim)

    def layer_norm(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """
        Simplified layer normalization.
        Includes a scale and a small epsilon for numerical stability, with zero bias.

        C++ equivalent: Would implement with vectorized operations and proper SIMD instructions
        """
        # Calculate mean and variance along the last axis
        # C++ equivalent: Manual loops with optimized accumulation
        mean = np.mean(x, axis=-1, keepdims=True)
        variance = np.var(x, axis=-1, keepdims=True)
        normalized = (x - mean) / np.sqrt(variance + 1e-6)
        return normalized * weights

    def forward(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Forward pass of the transformer block.
        x: Input tensor (batch_size, seq_len, embed_dim)

        C++ equivalent: Would return by value or use output parameter for efficiency
        """
        # First sub-layer: Multi-head attention with residual connection
        attn_output, _ = self.attention.forward(x, mask)
        x = x + attn_output  # Residual connection (element-wise addition)
        x = self.layer_norm(x, self.layer_norm1)  # Layer normalization

        # Second sub-layer: Feed-forward network with residual connection
        ffn_output = self.ffn.forward(x)
        x = x + ffn_output  # Residual connection (element-wise addition)
        x = self.layer_norm(x, self.layer_norm2)  # Layer normalization

        return x


class SimpleLLM:
    """
    A simplified LLM implementation showing the core components.
    This mimics the architecture of models like GPT but in a simplified form.

    C++ Engineer Perspective:
    - Constructor performs significant memory allocation
    - Consider memory pools for temporary tensors
    - Initialization strategies affect convergence and stability
    """

    def __init__(self, vocab_size: int, embed_dim: int, num_heads: int, num_layers: int, max_seq_len: int):
        _check_count("vocab_size", vocab_size)
        _head_dim(embed_dim, num_heads)
        _check_count("num_layers", num_layers)
        _check_count("max_seq_len", max_seq_len)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        # Embedding layers - these are large lookup tables
        # C++ equivalent: Would use std::vector with reserved capacity
        self.token_embedding = np.random.randn(vocab_size, embed_dim) * 0.02
        self.positional_encoding = self._create_positional_encoding(max_seq_len, embed_dim)

        # Transformer blocks - this creates the deep network
        # C++ equivalent: Would use smart pointers or RAII for automatic cleanup
        self.transformer_blocks = [
            TransformerBlock(embed_dim, num_heads, embed_dim * 4)
            for _ in range(num_layers)
        ]

        # Output layer - maps embeddings back to vocabulary space
        # C++ equivalent: Another large weight matrix
        self.output_layer = np.random.randn(embed_dim, vocab_size) * 0.02

    def _create_positional_encoding(self, max_seq_len: int, embed_dim: int) -> np.ndarray:
        """
        Create positional encodings to give the model information about token positions.
        This is crucial since attention mechanisms are permutation-invariant.

        C++ equivalent: Would use std::vector with precomputed values or compute on-demand
        """
        # Initialize positional encoding matrix
        # C++ equivalent: std::vector<std::vector<float>>(max_seq_len, std::vector<float>(embed_dim))
        pos_enc = np.zeros((max_seq_len, embed_dim))
        position = np.arange(0, max_seq_len, dtype=np.float32).reshape(-1, 1)

        # Calculate frequency terms
        # C++ equivalent: Loop with sin/cos computation
        div_term = np.exp(
            np.arange(0, embed_dim, 2, dtype=np.float32) *
            -(math.log(10000.0) / embed_dim)
        )

        # For odd widths, the last sine has no cosine partner.
        angles = position * div_term
        pos_enc[:, 0::2] = np.sin(angles)
        pos_enc[:, 1::2] = np.cos(angles[:, :embed_dim // 2])

        return pos_enc

    def create_causal_mask(self, seq_len: int) -> np.ndarray:
        """
        Create a causal mask for autoregressive generation.
        Each token can attend to itself and previous tokens.

        C++ equivalent: Would create a 2D array with upper triangle set to -inf
        """
        _check_count("seq_len", seq_len)
        return np.triu(np.full((seq_len, seq_len), -np.inf), k=1)

    def forward(self, input_ids: np.ndarray) -> np.ndarray:
        """
        Forward pass of the model.
        input_ids: Token IDs (batch_size, seq_len)

        C++ equivalent: Would accept Eigen::MatrixXi and return Eigen::MatrixXd
        """
        input_ids = np.asarray(input_ids)
        if input_ids.ndim != 2 or 0 in input_ids.shape or input_ids.dtype.kind not in "iu":
            raise ValueError("input_ids must be a nonempty integer array of shape (batch, seq_len)")
        seq_len = input_ids.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(f"seq_len exceeds max_seq_len ({self.max_seq_len})")
        # Negative indices would silently select embeddings from the end of the table.
        if np.any(input_ids < 0) or np.any(input_ids >= self.vocab_size):
            raise ValueError(f"input_ids must be in [0, {self.vocab_size})")

        # Token embedding lookup - this is essentially indexing into a table
        # C++ equivalent: Loop with pointer arithmetic or optimized gather operation
        x = self.token_embedding[input_ids]  # (batch_size, seq_len, embed_dim)

        # Add positional encoding to give position information
        # C++ equivalent: Element-wise addition with broadcasting
        pos_encoding = self.positional_encoding[:seq_len, :]
        x = x + pos_encoding

        # Apply causal mask for autoregressive generation
        causal_mask = self.create_causal_mask(seq_len)

        # Pass through transformer blocks sequentially
        # C++ equivalent: Sequential function calls, possibly with memory reuse
        for block in self.transformer_blocks:
            x = block.forward(x, causal_mask)

        # Generate logits by projecting embeddings to vocabulary space
        # C++ equivalent: Matrix multiplication using BLAS
        logits = np.dot(x, self.output_layer)  # (batch_size, seq_len, vocab_size)

        return logits


def _check_sampling(temperature: float, top_k: int, top_p: float) -> None:
    if (not isinstance(temperature, Real) or isinstance(temperature, bool)
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("temperature must be finite and positive")
    _check_count("top_k", top_k, minimum=0)
    if not isinstance(top_p, Real) or isinstance(top_p, bool) or not 0 <= top_p <= 1:
        raise ValueError("top_p must be in [0, 1]")


def _nucleus_size(ranked: np.ndarray, cutoff: float) -> int:
    """Return the length of the shortest prefix reaching cutoff in ranked order."""
    # Rescale so equal weights count as ones. fsum retains tiny tail weights
    # that a sequential cumulative sum would repeatedly round away.
    weights = (ranked / ranked[0]).tolist()
    total = math.fsum(weights)
    low, high = 1, len(weights)
    while low < high:
        mid = (low + high) // 2
        if math.fsum(weights[:mid]) / total < cutoff:
            low = mid + 1
        else:
            high = mid
    return low


def sample_next_token(logits: np.ndarray, temperature: float = 1.0,
                      top_k: int = 0, top_p: float = 0.0) -> int:
    """Sample one token ID from a vector of logits, without modifying it.

    Temperature scales the logits. Top-k limits the candidates, then top-p
    retains the shortest ranked prefix reaching the requested probability.
    Zero disables either filter. Ties favor lower token IDs.
    """
    _check_sampling(temperature, top_k, top_p)
    logits = np.asarray(logits)
    if logits.ndim != 1 or not logits.size or logits.dtype.kind not in "iuf":
        raise ValueError("logits must be a nonempty vector of real numbers")
    logits = logits.astype(np.float64, copy=False)
    probs = _softmax(logits, temperature)

    if 0 < top_k < logits.size or 0 < top_p < 1:
        # A stable ranking gives exactly k candidates even at a tie.
        order = np.argsort(-logits, kind="stable")
        if 0 < top_k < logits.size:
            probs[order[top_k:]] = 0
            probs /= probs.sum()
        if 0 < top_p < 1:
            keep = _nucleus_size(probs[order], top_p)
            probs[order[keep:]] = 0
            probs /= probs.sum()

    # Like std::discrete_distribution, draw an index in vocabulary order.
    return int(np.random.choice(len(probs), p=probs))


def generate_text(model: SimpleLLM, tokenizer: Tokenizer, prompt: str, max_new_tokens: int = 50,
                  temperature: float = 1.0, top_k: int = 0, top_p: float = 0.0) -> str:
    """Decode the prompt and continuation, stopping at EOS or the context limit.

    An empty prompt uses a hidden start token. The full prefix is recomputed
    at every step, so the result never requires discarding earlier context.
    """
    _check_count("max_new_tokens", max_new_tokens, minimum=0)
    _check_sampling(temperature, top_k, top_p)
    tokens = tokenizer.encode(prompt)
    if len(tokens) > model.max_seq_len:
        raise ValueError(f"prompt exceeds max_seq_len ({model.max_seq_len})")

    hidden_prefix = 0
    if not tokens:
        tokens.append(tokenizer.vocab["<s>"])
        hidden_prefix = 1

    budget = min(max_new_tokens, model.max_seq_len - len(tokens))
    print(f"Input: {prompt}")
    print(f"Generating up to {budget} new tokens...")
    start_time = time.perf_counter()

    for step in range(1, budget + 1):
        # Only the final row predicts the next token. The other rows predict
        # tokens we already have in the prefix.
        logits = model.forward(np.array([tokens], dtype=np.int64))
        next_token = sample_next_token(logits[0, -1], temperature, top_k, top_p)
        tokens.append(next_token)
        if next_token == tokenizer.vocab["</s>"]:
            print(f"End-of-sequence token generated at step {step}")
            break

        if step == 1 or step % 10 == 0 or step == budget:
            print(f"Generated {step}/{budget}: {tokenizer.decode(tokens[hidden_prefix:])}")

    elapsed = time.perf_counter() - start_time
    print(f"\nGeneration completed in {elapsed:.2f} seconds")
    return tokenizer.decode(tokens[hidden_prefix:])


def main():
    """
    Main function demonstrating LLM inference.
    This creates a simple model and shows how to generate text.

    C++ equivalent: int main() with similar initialization and execution flow
    """
    np.random.seed(42)
    print("=== LLM Inference Implementation (untrained random weights, seed 42) ===\n")

    # Initialize tokenizer
    tokenizer = Tokenizer()
    print("Tokenizer initialized with vocabulary size:", len(tokenizer.vocab))

    # Initialize model with specific hyperparameters
    vocab_size = len(tokenizer.vocab)
    model = SimpleLLM(
        vocab_size=vocab_size,
        embed_dim=128,      # Embedding dimension
        num_heads=4,        # Number of attention heads
        num_layers=2,       # Number of transformer blocks
        max_seq_len=128     # Maximum sequence length
    )
    print("Model initialized with:")
    print(f"  - Embedding dimension: {model.embed_dim}")
    print(f"  - Number of attention heads: {model.num_heads}")
    print(f"  - Number of transformer layers: {model.num_layers}")
    print(f"  - Max sequence length: {model.max_seq_len}")

    # Example 1: Basic text generation
    print("\n" + "="*50)
    print("EXAMPLE 1: Basic Text Generation")
    print("="*50)

    prompt1 = "hello world"
    generated_text1 = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt1,
        max_new_tokens=20,
        temperature=0.8,
        top_p=0.9
    )
    print(f"\nFinal output: {generated_text1}\n")

    # Example 2: Chat-style generation
    print("="*50)
    print("EXAMPLE 2: Chat-style Generation")
    print("="*50)

    prompt2 = "hello how are you"
    generated_text2 = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt2,
        max_new_tokens=30,
        temperature=0.9,
        top_k=5
    )
    print(f"\nFinal output: {generated_text2}\n")

    print("=== LLM Inference Completed ===")


if __name__ == "__main__":
    main()

"""
C++ to Python Transition Notes for LLM Inference:

1. Memory Management:
   - Python: Automatic garbage collection
   - C++: Manual memory management with RAII, smart pointers

2. Performance:
   - Python: Interpreted, use NumPy for optimized operations
   - C++: Compiled, direct hardware control

3. Data Structures:
   - Python: Dynamic typing with lists, dicts
   - C++: Static typing with vectors, maps

4. Matrix Operations:
   - Python: NumPy provides optimized BLAS operations
   - C++: Eigen, BLAS libraries for efficient linear algebra

5. Threading:
   - Python: GIL limits true parallelism
   - C++: Full control over threading and parallelism
"""
