# LLM Inference Implementation for C++ Engineers

Follow a prompt through a small decoder-only Transformer in Python and NumPy.
The code comments connect tensor operations to C++ arrays and matrix operations.
The model has **random, untrained weights and a 20-token vocabulary**. Its output
illustrates the inference steps. It cannot answer questions, translate or summarize.
No model download, network service or GPU is required to run the examples.

[中文项目 Wiki](WIKI.md) · [Illustrated guide for C++ engineers](llm_inference_explained.md)

## Project Structure

```
llm_infer/
├── llm_inference.py           # Tokenization, forward pass, sampling and generation
├── use_cases.py               # Six prompt formats
├── llm_inference_explained.md # English guide with Mermaid diagrams
├── tests/                     # Numerical and boundary tests
├── requirements.txt           # NumPy dependency
├── WIKI.md                    # Chinese guide
└── README.md
```

## What You'll Learn

### Core Concepts
1. **Transformer Architecture**: Attention mechanisms, feed-forward networks, and residual connections
2. **Tokenization**: Converting text to numerical representations
3. **Inference Process**: Autoregressive generation and sampling strategies
4. **Memory Management**: Understanding tensor operations and memory layout
5. **Performance Considerations**: Optimization strategies for inference

### C++ Parallels
- How Python/NumPy operations map to C++ equivalents
- Memory management differences between Python and C++
- Performance considerations and optimization strategies
- Data structures and algorithms used in LLMs

## Files Explained

### `llm_inference.py`
A complete implementation of a simplified LLM with:
- Tokenizer implementation
- Multi-head attention mechanism
- Transformer blocks
- Autoregressive text generation
- C++-oriented comments explaining each component

### `llm_inference_explained.md`
Comprehensive documentation with:
- Architecture overview
- Mermaid diagrams showing data flow
- Detailed explanations of each component
- Performance considerations
- Comparison to C++ concepts

### `use_cases.py`
Practical examples demonstrating:
- Text generation
- Chat completion
- Instruction following
- Creative writing
- Question answering
- Text summarization

## Getting Started

Run these commands from the project directory in a Python 3 environment.

```bash
python3 -m pip install -r requirements.txt
python3 llm_inference.py
python3 use_cases.py
python3 -m unittest discover -s tests -v
```

Both scripts set the NumPy seed to 42 before initializing the weights. With a
fixed environment the sampled sequences repeat, while the reported timings vary.
The test suite uses Python's standard library and NumPy.

### Inspect one step

```python
import numpy as np
from llm_inference import SimpleLLM, Tokenizer, generate_text, sample_next_token

np.random.seed(42)
t = Tokenizer()
m = SimpleLLM(len(t.vocab), embed_dim=9, num_heads=3, num_layers=1, max_seq_len=8)
ids = np.array([t.encode("Hello, world!")])
print(ids.tolist(), m.forward(ids).shape)  # [[4, 16, 5, 18]] (1, 4, 20)
print(sample_next_token(np.log([0.25, 0.15, 0.60]), top_p=0.5))  # 2
print(generate_text(m, t, "Hello, world!", max_new_tokens=10, top_k=1))
```

The four input tokens leave room for up to four more. Generation returns the
decoded prompt and continuation, stopping at a sampled `</s>` or the context
limit. An overlong prompt raises `ValueError`. An empty prompt uses a hidden
`<s>` that counts toward the limit. Use `top_k=1` for greedy decoding with a
positive temperature. Zero disables either top-k or top-p filtering.

## Key Takeaways for C++ Engineers

1. **Memory Layout**: Understanding how tensors are stored and accessed
2. **Matrix Operations**: How NumPy operations map to BLAS calls in C++
3. **Performance**: The importance of vectorization and optimized libraries
4. **Architecture**: How deep learning models can be implemented systematically
5. **Inference vs Training**: Differences in computational patterns and memory usage

## Understanding the Code

The implementation includes extensive comments that draw parallels to C++ concepts:
- Class definitions similar to C++ structs/classes
- Matrix operations using NumPy (equivalent to Eigen or BLAS in C++)
- Memory management considerations
- Performance optimization strategies

This project serves as a bridge between traditional systems programming and modern AI/ML concepts, helping C++ engineers understand and potentially implement LLM inference systems in their preferred language.
