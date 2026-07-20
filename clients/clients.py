import os
from abc import ABC, abstractmethod
from typing import AsyncGenerator, List, Optional, Literal, cast, Any

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from anthropic import AsyncAnthropic
from pydantic import BaseModel, Field

from schemas import ModelResponse, ChatMessage


class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, messages: List[ChatMessage]) -> AsyncGenerator[ModelResponse, None]:
        pass


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI, OpenRouter, or any OpenAI-compatible API"""
    
    def __init__(
        self, 
        model: str = "gpt-4o", 
        api_key: Optional[str] = None, 
        base_url: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ):
        self.model = model
        self.max_tokens = max_tokens or int(os.environ.get("OPENAI_MAX_TOKENS", "4096"))
        self.temperature = temperature if temperature is not None else float(os.environ.get("OPENAI_TEMPERATURE", "0.7"))
        
        self.client = AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL")
        )

    async def generate(self, messages: List[ChatMessage]) -> AsyncGenerator[ModelResponse, None]:
        formatted_messages: List[ChatCompletionMessageParam] = [
            cast(ChatCompletionMessageParam, {"role": msg.role, "content": msg.content})
            for msg in messages
        ]

        # Use cast(Any, ...) on the stream variable to assure mypy 
        # that stream=True returns an async iterable stream instead of a static model.
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=formatted_messages,
            stream=True,
            max_tokens=self.max_tokens,
            temperature=self.temperature
        )
        
        stream_iter = cast(Any, stream)
        async for chunk in stream_iter:
            if not chunk.choices:
                continue
                
            choice = chunk.choices[0]
            
            # Safely map finish_reason to strict Literal to appease Mypy and Pydantic
            mapped_reason: Optional[Literal["stop", "length"]] = None
            if choice.finish_reason == "stop":
                mapped_reason = "stop"
            elif choice.finish_reason == "length":
                mapped_reason = "length"

            yield ModelResponse(
                id=chunk.id,
                content=choice.delta.content,
                finish_reason=mapped_reason
            )


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic models (Claude 3)"""
    
    def __init__(
        self, 
        model: str = "claude-3-5-sonnet-20240620", 
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ):
        self.model = model
        self.max_tokens = max_tokens or int(os.environ.get("ANTHROPIC_MAX_TOKENS", "4096"))
        self.temperature = temperature if temperature is not None else float(os.environ.get("ANTHROPIC_TEMPERATURE", "0.7"))
        
        self.client = AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            base_url=base_url or os.environ.get("ANTHROPIC_BASE_URL")
        )

    async def generate(self, messages: List[ChatMessage]) -> AsyncGenerator[ModelResponse, None]:
        system_prompt = ""
        anthropic_messages: List[Any] = []
        
        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            else:
                anthropic_messages.append({"role": msg.role, "content": msg.content})

        message_id = "unknown"
        
        # Explicit call branches instead of **kwargs to satisfy Mypy's strict signature checks
        if system_prompt:
            stream_ctx = self.client.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=anthropic_messages,
                system=system_prompt
            )
        else:
            stream_ctx = self.client.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=anthropic_messages
            )
            
        async with stream_ctx as stream:
            async for event in stream:
                
                if event.type == "message_start":
                    message_id = event.message.id
                    
                # Ensure the delta is specifically a text_delta before accessing .text
                elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                    yield ModelResponse(
                        id=message_id,
                        content=event.delta.text,
                        finish_reason=None
                    )
                    
                elif event.type == "message_delta":
                    raw_reason = event.delta.stop_reason
                    
                    # Force strict typing to match ModelResponse schema
                    mapped_reason: Optional[Literal["stop", "length"]] = None
                    if raw_reason == "end_turn":
                        mapped_reason = "stop"
                    elif raw_reason == "max_tokens":
                        mapped_reason = "length"
                        
                    yield ModelResponse(
                        id=message_id,
                        content=None,
                        finish_reason=mapped_reason
                    )


class LLMClientFactory:
    """Factory class to instantiate the correct LLM client based on environment variables."""
    
    @staticmethod
    def get_client() -> BaseLLMClient:
        """
        Reads CLIENT_PROVIDER from the environment and returns the configured client.
        """
        provider = os.environ.get("CLIENT_PROVIDER", "OPEN_AI").strip().upper()
        
        if provider == "OPEN_AI":
            return OpenAIClient(
                model=os.environ.get("OPENAI_MODEL", "gpt-4o"),
                api_key=os.environ.get("OPENAI_API_KEY"),
                base_url=os.environ.get("OPENAI_BASE_URL"),
                max_tokens=int(os.environ.get("OPENAI_MAX_TOKENS", "4096")),
                temperature=float(os.environ.get("OPENAI_TEMPERATURE", "0.7"))
            )
        elif provider == "ANTHROPIC":
            return AnthropicClient(
                model=os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20240620"),
                api_key=os.environ.get("ANTHROPIC_API_KEY"),
                base_url=os.environ.get("ANTHROPIC_BASE_URL"),
                max_tokens=int(os.environ.get("ANTHROPIC_MAX_TOKENS", "4096")),
                temperature=float(os.environ.get("ANTHROPIC_TEMPERATURE", "0.7"))
            )
        else:
            raise ValueError(f"Unsupported CLIENT_PROVIDER: {provider}. Use 'OPEN_AI' or 'ANTHROPIC'.")