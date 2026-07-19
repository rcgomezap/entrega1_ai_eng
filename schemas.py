from pydantic import BaseModel, Field
from typing import Optional, Literal


class ChatMessage(BaseModel):
    role: str = Field(description="role of the interactor, can be assistant, user or system")
    content: str = Field(description="content of the message")

class ModelResponse(BaseModel):
    id: str = Field(..., description="Unique identifier for the stream run")
    content: Optional[str] = Field(None, description="The partial text chunk")
    finish_reason: Optional[Literal["stop", "length"]] = Field(None, description="Set on the last chunk")