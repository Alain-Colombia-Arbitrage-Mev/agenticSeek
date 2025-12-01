
from typing import Tuple, Callable, Union
from pydantic import BaseModel
from sources.utility import pretty_print
import msgpack
import json


class SerializerMixin:
    """Mixin class providing both JSON and msgpack serialization."""

    def to_msgpack(self) -> bytes:
        """Serialize to msgpack bytes."""
        return msgpack.packb(self.to_dict(), use_bin_type=True)

    @classmethod
    def from_msgpack(cls, data: bytes):
        """Deserialize from msgpack bytes."""
        unpacked = msgpack.unpackb(data, raw=False)
        return cls(**unpacked)

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, data: str):
        """Deserialize from JSON string."""
        parsed = json.loads(data)
        return cls(**parsed)

    def to_dict(self) -> dict:
        """Convert to dictionary. Override in subclasses."""
        raise NotImplementedError

    def serialize(self, format: str = "msgpack") -> Union[bytes, str]:
        """Serialize to specified format."""
        if format == "msgpack":
            return self.to_msgpack()
        return self.to_json()

    @classmethod
    def deserialize(cls, data: Union[bytes, str], format: str = "msgpack"):
        """Deserialize from specified format."""
        if format == "msgpack":
            return cls.from_msgpack(data)
        return cls.from_json(data)

class QueryRequest(BaseModel, SerializerMixin):
    query: str
    tts_enabled: bool = True
    optimized_query: str = ""  # Prompt optimizado por PromptEngineerAgent

    def __str__(self):
        return f"Query: {self.query}, Optimized: {self.optimized_query}, TTS: {self.tts_enabled}"

    def to_dict(self):
        return {
            "query": self.query,
            "tts_enabled": self.tts_enabled,
            "optimized_query": self.optimized_query,
        }

    def jsonify(self):
        return self.to_dict()


class QueryResponse(BaseModel, SerializerMixin):
    done: str
    answer: str
    reasoning: str
    agent_name: str
    success: str
    blocks: dict
    status: str
    uid: str
    original_query: str = ""
    optimized_query: str = ""

    def __str__(self):
        return f"Done: {self.done}, Answer: {self.answer}, Agent Name: {self.agent_name}, Success: {self.success}, Blocks: {self.blocks}, Status: {self.status}, UID: {self.uid}"

    def to_dict(self):
        return {
            "done": self.done,
            "answer": self.answer,
            "reasoning": self.reasoning,
            "agent_name": self.agent_name,
            "success": self.success,
            "blocks": self.blocks,
            "status": self.status,
            "uid": self.uid,
            "original_query": self.original_query,
            "optimized_query": self.optimized_query,
        }

    def jsonify(self):
        return self.to_dict()

class executorResult(SerializerMixin):
    """
    A class to store the result of a tool execution.
    """
    def __init__(self, block: str, feedback: str, success: bool, tool_type: str):
        """
        Initialize an agent with execution results.

        Args:
            block: The content or code block processed by the agent.
            feedback: Feedback or response information from the execution.
            success: Boolean indicating whether the agent's execution was successful.
            tool_type: The type of tool used by the agent for execution.
        """
        self.block = block
        self.feedback = feedback
        self.success = success
        self.tool_type = tool_type

    def __str__(self):
        return f"Tool: {self.tool_type}\nBlock: {self.block}\nFeedback: {self.feedback}\nSuccess: {self.success}"

    def to_dict(self):
        return {
            "block": self.block,
            "feedback": self.feedback,
            "success": self.success,
            "tool_type": self.tool_type
        }

    def jsonify(self):
        return self.to_dict()

    def show(self):
        pretty_print('▂'*64, color="status")
        pretty_print(self.feedback, color="success" if self.success else "failure")
        pretty_print('▂'*64, color="status")


# Utility functions for msgpack serialization
def pack_response(data: dict) -> bytes:
    """Pack a dictionary to msgpack bytes."""
    return msgpack.packb(data, use_bin_type=True)


def unpack_request(data: bytes) -> dict:
    """Unpack msgpack bytes to dictionary."""
    return msgpack.unpackb(data, raw=False)