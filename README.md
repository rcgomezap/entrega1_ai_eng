AI Engineering: Multi-Provider LLM Streaming Client
===================================================

This project provides a robust, strongly-typed asynchronous Python client for generating streaming responses from multiple Large Language Model (LLM) providers, including OpenAI, OpenRouter, and Anthropic (Claude).

Features
--------

*   **Async Streaming:** Uses asyncio to stream tokens directly to standard output as they are generated.
    
*   **Provider Agnostic:** Easily switch between OpenAI, Anthropic, or OpenRouter by simply changing an environment variable.
    
*   **Strict Typing:** Built with Pydantic and Mypy compliance, mapping all responses to a unified ModelResponse schema.
    
*   **Multi-turn Ready:** Fully supports passing conversation history via a list of ChatMessage objects.
    
*   **Configurable Generation:** Control parameters like max\_tokens and temperature directly from your environment.
    
*   **Modern Tooling:** Managed entirely via [uv](https://github.com/astral-sh/uv) for lightning-fast dependency management and environment synchronization.
    

Prerequisites
-------------

Ensure you have [uv](https://github.com/astral-sh/uv) installed on your system.

Setup & Configuration
---------------------

1.  Bashuv sync
    
2.  Copy the environment template:Bashcp .env.example .envOpen .env and fill in your API keys. Set the CLIENT\_PROVIDER variable to either OPEN\_AI or ANTHROPIC.Note: To use OpenRouter, set the provider to OPEN\_AI and change the OPENAI\_BASE\_URL to \[https://openrouter.ai/api/v1\](https://openrouter.ai/api/v1).
    

Usage
-----

Interact with the models directly from the command line using uv run. Pass your question as an argument to the script:

`uv run main.py "Explain quantum computing in a simple sentence."`

Example Output
--------------
`   🤖 Configured Provider: OPEN_AI  👤 Question: 'Explain quantum computing in a simple sentence.'  💬 Response: Quantum computing is a rapidly-emerging technology that harnesses the laws of quantum mechanics to solve problems too complex for classical computers.`

Architecture
------------

*   clients.py: Contains the abstract base class BaseLLMClient, the concrete implementations (OpenAIClient, AnthropicClient), and the LLMClientFactory to dynamically load the right client based on environment variables.
    
*   schemas.py: Contains the unified ModelResponse and ChatMessage Pydantic models.
    
*   main.py: The CLI entry point that orchestrates the terminal output and execution loop.