"""Six prompt formats for the same untrained NumPy inference pipeline."""

from typing import List

import numpy as np

from llm_inference import SimpleLLM, Tokenizer, generate_text


def _run_example(number: int, title: str, prompts: List[str], max_new_tokens: int,
                 temperature: float, top_k: int = 0, top_p: float = 0.0) -> None:
    """Keep one set of random weights for all prompts within an example."""
    print("=" * 60)
    print(f"EXAMPLE {number}: {title}")
    print("=" * 60)
    tokenizer = Tokenizer()
    model = SimpleLLM(
        vocab_size=len(tokenizer.vocab),
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        max_seq_len=256,
    )
    for prompt in prompts:
        generated = generate_text(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p,
        )
        print(f"Decoded prompt + continuation: {generated}\n")


def text_generation_example():
    """Compare prompts with known words and words outside the vocabulary."""
    prompts = ["hello world", "the weather today", "how are you", "good morning"]
    _run_example(1, "TEXT GENERATION", prompts, max_new_tokens=15, temperature=0.8, top_p=0.9)


def chat_completion_example():
    """Combine dialogue history and a response prefix into one input."""
    conversation_history = [
        "human: hello",
        "ai: hi there!",
        "human: how are you?",
        "ai: i am doing well, thank you!",
        "human: what is your name?",
    ]
    prompt = "\n".join(conversation_history) + "\nai:"
    _run_example(2, "CHAT COMPLETION", [prompt], max_new_tokens=20, temperature=0.7, top_k=5)


def instruction_following_example():
    """Show the structure of instruction prompts using the same generator."""
    instructions = [
        "translate to french: hello world",
        "summarize: the sun is bright today and birds are singing",
        "answer question: what is the capital of france?",
        "complete sentence: the best way to learn is",
    ]
    _run_example(3, "INSTRUCTION FOLLOWING", instructions, max_new_tokens=25, temperature=0.6)


def creative_writing_example():
    """Use a wider candidate set for story prompts."""
    prompts = [
        "once upon a time",
        "in a galaxy far far away",
        "the mysterious object was",
    ]
    _run_example(4, "CREATIVE WRITING", prompts, max_new_tokens=30, temperature=0.9, top_k=10)


def question_answering_example():
    """Add an answer prefix to each question."""
    questions = [
        "what is the meaning of life?",
        "how does a computer work?",
        "tell me about artificial intelligence",
    ]
    prompts = [f"question: {question}\nanswer:" for question in questions]
    _run_example(5, "QUESTION ANSWERING", prompts, max_new_tokens=30, temperature=0.7)


def summarization_example():
    """Append a summary prefix to a longer passage."""
    texts = [
        "the weather today is sunny and bright with temperatures reaching 75 degrees. "
        "many people are enjoying outdoor activities like hiking and picnics.",
        "artificial intelligence is transforming many industries by automating tasks "
        "and providing insights from data. it has applications in healthcare, finance, "
        "and transportation.",
    ]
    prompts = [f"text: {text}\nsummary:" for text in texts]
    _run_example(6, "SUMMARIZATION", prompts, max_new_tokens=15, temperature=0.5)


def main():
    np.random.seed(42)
    print("Prompt demonstrations with untrained random weights (seed 42).")
    print("Unknown words become <unk>. Outputs do not solve the tasks.\n")
    text_generation_example()
    chat_completion_example()
    instruction_following_example()
    creative_writing_example()
    question_answering_example()
    summarization_example()
    print("=" * 60)
    print("ALL EXAMPLES COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
