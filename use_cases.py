"""
Common LLM Inference Use Cases
==============================

This module demonstrates various common use cases for LLM inference,
with practical examples and implementation patterns.
"""

from llm_inference import SimpleLLM, Tokenizer, generate_text
import numpy as np


def text_generation_example():
    """
    Example 1: Basic text generation from a prompt.
    This is the most fundamental use case for LLMs.
    """
    print("="*60)
    print("EXAMPLE 1: TEXT GENERATION")
    print("="*60)

    # Initialize tokenizer and model
    tokenizer = Tokenizer()
    vocab_size = len(tokenizer.vocab)
    model = SimpleLLM(
        vocab_size=vocab_size,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        max_seq_len=256  # Increased to handle longer sequences
    )
    
    # Different prompts to demonstrate various generation patterns
    prompts = [
        "hello world",
        "the weather today",
        "how are you",
        "good morning"
    ]
    
    for i, prompt in enumerate(prompts, 1):
        print(f"\n--- Prompt {i}: '{prompt}' ---")
        generated = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=15,
            temperature=0.8
        )
        print(f"Generated: {generated}\n")


def chat_completion_example():
    """
    Example 2: Chat-style completion with conversation history.
    Simulates a dialogue between human and AI.
    """
    print("="*60)
    print("EXAMPLE 2: CHAT COMPLETION")
    print("="*60)

    # Initialize tokenizer and model
    tokenizer = Tokenizer()
    vocab_size = len(tokenizer.vocab)
    model = SimpleLLM(
        vocab_size=vocab_size,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        max_seq_len=256  # Increased to handle longer sequences
    )
    
    # Simulate a conversation
    conversation_history = [
        "human: hello",
        "ai: hi there!",
        "human: how are you?",
        "ai: i am doing well, thank you!",
        "human: what is your name?"
    ]
    
    # Build the context
    context = "\n".join(conversation_history)
    print(f"Context:\n{context}\n")
    
    # Generate AI response
    ai_response_prefix = context + "\nai:"
    generated = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=ai_response_prefix,
        max_new_tokens=20,
        temperature=0.7,
        top_k=5
    )
    print(f"AI Response: {generated}")


def instruction_following_example():
    """
    Example 3: Instruction following.
    Demonstrates how LLMs can follow specific instructions.
    """
    print("="*60)
    print("EXAMPLE 3: INSTRUCTION FOLLOWING")
    print("="*60)

    # Initialize tokenizer and model
    tokenizer = Tokenizer()
    vocab_size = len(tokenizer.vocab)
    model = SimpleLLM(
        vocab_size=vocab_size,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        max_seq_len=256  # Increased to handle longer sequences
    )
    
    # Different instruction types
    instructions = [
        "translate to french: hello world",
        "summarize: the sun is bright today and birds are singing",
        "answer question: what is the capital of france?",
        "complete sentence: the best way to learn is"
    ]
    
    for i, instruction in enumerate(instructions, 1):
        print(f"\n--- Instruction {i}: '{instruction}' ---")
        generated = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=instruction,
            max_new_tokens=25,
            temperature=0.6
        )
        print(f"Response: {generated}\n")


def creative_writing_example():
    """
    Example 4: Creative writing.
    Shows how LLMs can be used for creative tasks.
    """
    print("="*60)
    print("EXAMPLE 4: CREATIVE WRITING")
    print("="*60)

    # Initialize tokenizer and model
    tokenizer = Tokenizer()
    vocab_size = len(tokenizer.vocab)
    model = SimpleLLM(
        vocab_size=vocab_size,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        max_seq_len=256  # Increased to handle longer sequences
    )
    
    # Creative prompts
    prompts = [
        "once upon a time",
        "in a galaxy far far away",
        "the mysterious object was"
    ]
    
    for i, prompt in enumerate(prompts, 1):
        print(f"\n--- Creative Prompt {i}: '{prompt}' ---")
        generated = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=30,
            temperature=0.9,  # Higher temperature for more creativity
            top_k=10
        )
        print(f"Creative text: {generated}\n")


def question_answering_example():
    """
    Example 5: Question answering.
    Demonstrates how LLMs can answer questions based on context.
    """
    print("="*60)
    print("EXAMPLE 5: QUESTION ANSWERING")
    print("="*60)

    # Initialize tokenizer and model
    tokenizer = Tokenizer()
    vocab_size = len(tokenizer.vocab)
    model = SimpleLLM(
        vocab_size=vocab_size,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        max_seq_len=256  # Increased to handle longer input texts
    )
    
    # Questions to answer
    questions = [
        "what is the meaning of life?",
        "how does a computer work?",
        "tell me about artificial intelligence"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n--- Question {i}: '{question}' ---")
        prompt = f"question: {question}\nanswer:"
        generated = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=30,
            temperature=0.7
        )
        print(f"Answer: {generated}\n")


def summarization_example():
    """
    Example 6: Text summarization.
    Shows how LLMs can condense longer texts.
    """
    print("="*60)
    print("EXAMPLE 6: SUMMARIZATION")
    print("="*60)

    # Initialize tokenizer and model
    tokenizer = Tokenizer()
    vocab_size = len(tokenizer.vocab)
    model = SimpleLLM(
        vocab_size=vocab_size,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        max_seq_len=256  # Increased to handle longer input texts
    )
    
    # Long texts to summarize
    texts_to_summarize = [
        "the weather today is sunny and bright with temperatures reaching 75 degrees. many people are enjoying outdoor activities like hiking and picnics.",
        "artificial intelligence is transforming many industries by automating tasks and providing insights from data. it has applications in healthcare, finance, and transportation."
    ]
    
    for i, text in enumerate(texts_to_summarize, 1):
        print(f"\n--- Text {i} to summarize: '{text}' ---")
        prompt = f"text: {text}\nsummary:"
        generated = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=15,
            temperature=0.5  # Lower temperature for more focused summaries
        )
        print(f"Summary: {generated}\n")


def main():
    """
    Run all the example use cases.
    """
    print("Running Common LLM Inference Use Cases...\n")
    
    text_generation_example()
    chat_completion_example()
    instruction_following_example()
    creative_writing_example()
    question_answering_example()
    summarization_example()
    
    print("\n" + "="*60)
    print("ALL EXAMPLES COMPLETED")
    print("="*60)


if __name__ == "__main__":
    main()