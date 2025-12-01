import asyncio
from typing import Tuple

from sources.utility import pretty_print, animate_thinking
from sources.agents.agent import Agent
from sources.memory import Memory


class PromptEngineerAgent(Agent):
    """
    The Prompt Engineer Agent optimizes user prompts before they are processed by other agents.
    It improves context, reduces ambiguity, and helps prevent hallucinations.
    This agent runs first in the pipeline to enhance the quality of responses.
    """

    def __init__(self, name: str, prompt_path: str, provider, verbose: bool = False):
        super().__init__(name, prompt_path, provider, verbose, None)
        self.tools = {}  # No external tools needed
        self.role = "prompt_optimization"
        self.type = "prompt_engineer_agent"
        self.memory = Memory(
            self.load_prompt(prompt_path),
            recover_last_session=False,
            memory_compression=False,
            model_provider=provider.get_model_name()
        )
        self.optimized_prompt = None

    async def process(self, prompt: str, speech_module) -> Tuple[str, str]:
        """
        Process and optimize the user's prompt.
        Returns the optimized prompt and reasoning.
        """
        self.memory.push('user', f"PROMPT ORIGINAL DEL USUARIO:\n{prompt}")
        animate_thinking("Optimizando prompt...", color="status")

        answer, reasoning = await self.llm_request()

        # Extract the optimized prompt from the response
        self.optimized_prompt = self._extract_optimized_prompt(answer)
        self.last_answer = answer
        self.last_reasoning = reasoning
        self.status_message = "Prompt optimizado"

        return answer, reasoning

    def _extract_optimized_prompt(self, response: str) -> str:
        """
        Extract the optimized prompt from the agent's response.
        Looks for content between <optimized_prompt> tags or returns cleaned response.
        """
        import re

        # Try to find optimized prompt in tags
        pattern = r'<optimized_prompt>(.*?)</optimized_prompt>'
        match = re.search(pattern, response, re.DOTALL)

        if match:
            return match.group(1).strip()

        # If no tags found, try to find after "PROMPT OPTIMIZADO:" marker
        if "PROMPT OPTIMIZADO:" in response:
            parts = response.split("PROMPT OPTIMIZADO:", 1)
            if len(parts) > 1:
                return parts[1].strip()

        # Fallback: return the entire response cleaned
        return response.strip()

    def get_optimized_prompt(self) -> str:
        """
        Returns the last optimized prompt.
        """
        return self.optimized_prompt if self.optimized_prompt else ""

    def reset(self):
        """
        Reset the agent state for a new optimization.
        """
        self.optimized_prompt = None
        self.last_answer = ""
        self.last_reasoning = ""
        self.memory.reset()


if __name__ == "__main__":
    pass
