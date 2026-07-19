import os
from abc import ABC, abstractmethod
from typing import AsyncGenerator, List

from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from pydantic import BaseModel, Field

from schemas import ModelResponse, ChatMessage


class BaseLLMClient(ABC):
    @abstractmethod
    async def generate(self, messages: List[ChatMessage]) -> AsyncGenerator[ModelResponse, None]:
        pass


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI, OpenRouter, or any OpenAI-compatible API"""
    
    def __init__(self, model: str = "gpt-4o", api_key: str = None, base_url: str = None):
        self.model = model
        
        self.client = AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL")
        )

    async def generate(self, messages: List[ChatMessage]) -> AsyncGenerator[ModelResponse, None]:
        # OpenAI natively accepts system, user, and assistant roles in the messages list
        formatted_messages = [{"role": msg.role, "content": msg.content} for msg in messages]

        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=formatted_messages,
            stream=True
        )
        
        async for chunk in stream:
            if not chunk.choices:
                continue
                
            choice = chunk.choices[0]
            yield ModelResponse(
                id=chunk.id,
                content=choice.delta.content,
                finish_reason=choice.finish_reason
            )


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic models (Claude 3)"""
    
    def __init__(self, model: str = "claude-3-5-sonnet-20240620", api_key: str = None):
        self.model = model
        self.client = AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )

    async def generate(self, messages: List[ChatMessage]) -> AsyncGenerator[ModelResponse, None]:
        # Anthropic separates the "system" prompt from the user/assistant messages
        system_prompt = ""
        anthropic_messages = []
        
        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            else:
                anthropic_messages.append({"role": msg.role, "content": msg.content})

        kwargs = {
            "model": self.model,
            "max_tokens": 4096,
            "messages": anthropic_messages
        }
        
        if system_prompt:
            kwargs["system"] = system_prompt

        message_id = "unknown"
        
        async with self.client.messages.stream(**kwargs) as stream:
            async for event in stream:
                
                if event.type == "message_start":
                    message_id = event.message.id
                    
                elif event.type == "content_block_delta":
                    yield ModelResponse(
                        id=message_id,
                        content=event.delta.text,
                        finish_reason=None
                    )
                    
                elif event.type == "message_delta":
                    raw_reason = event.delta.stop_reason
                    
                    mapped_reason = None
                    if raw_reason == "end_turn":
                        mapped_reason = "stop"
                    elif raw_reason == "max_tokens":
                        mapped_reason = "length"
                        
                    yield ModelResponse(
                        id=message_id,
                        content=None,
                        finish_reason=mapped_reason
                    )