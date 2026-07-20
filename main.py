import sys
import asyncio
import os

# Try to load dotenv if available to read the .env file automatically
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from clients.clients import LLMClientFactory
from schemas import ChatMessage

async def main() -> None:
    """
    Main entry point for the CLI application.
    Reads the prompt from sys.argv and streams the response to stdout.
    """
    # 1. Parse command line arguments
    if len(sys.argv) < 2:
        print("Usage: python main.py <your_question_here>")
        print("Example: python main.py \"Explain quantum computing in one sentence.\"")
        sys.exit(1)
        
    # Join all arguments after the script name to form the full prompt
    question = " ".join(sys.argv[1:])
    
    # 2. Initialize the client using the Factory
    try:
        client = LLMClientFactory.get_client()
    except ValueError as e:
        print(f"Configuration Error: {e}")
        sys.exit(1)

    # 3. Prepare the conversation history (just a single user message here)
    messages = [
        ChatMessage(role="user", content=question)
    ]
    
    print(f"🤖 Configured Provider: {os.environ.get('CLIENT_PROVIDER', 'OPEN_AI')}")
    print(f"👤 Question: '{question}'\n")
    print("💬 Response: ", end="", flush=True)
    
    # 4. Stream the generation
    try:
        # We explicitly iterate over the async generator
        async for chunk in client.generate(messages):
            # Only print if there is actual text content (ignores metadata-only chunks)
            if chunk.content:
                print(chunk.content, end="", flush=True)
                
            # If we receive a stop reason, we could optionally log it or break
            if chunk.finish_reason:
                pass
                
        # Print a final newline when the stream completes
        print() 
        
    except Exception as e:
        print(f"\n❌ An error occurred during streaming: {e}")

if __name__ == "__main__":
    # Run the main asyncio event loop
    asyncio.run(main())