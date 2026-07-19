from abc import ABC, abstractmethod
from typing import AsyncGenerator

class  BaseLLMClient(ABC):
    @abstractmethod
    async def generate(self, prompt: str) -> AsyncGenerator:
        pass