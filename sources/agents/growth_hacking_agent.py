import asyncio
from typing import Tuple

from sources.utility import pretty_print, animate_thinking
from sources.agents.agent import Agent
from sources.tools.serpApiSearch import HybridSearch
from sources.tools.searxSearch import searxSearch
from sources.tools.BashInterpreter import BashInterpreter
from sources.memory import Memory


class GrowthHackingAgent(Agent):
    """
    Growth Hacking & Marketing Agent specialized in:
    - Growth strategies and viral loops
    - Marketing channel optimization
    - Budget allocation and ROI optimization
    - A/B testing strategies
    - User acquisition and retention tactics
    - Competitive marketing analysis
    - Social media and content strategies
    - SEO/SEM optimization recommendations
    - Creating research documents and reports
    """

    def __init__(self, name: str, prompt_path: str, provider, verbose: bool = False):
        super().__init__(name, prompt_path, provider, verbose, None)
        # Use HybridSearch (SerpAPI + SearxNG fallback) for captcha-proof searching
        try:
            search_tool = HybridSearch()
        except ValueError:
            search_tool = searxSearch()

        self.tools = {
            "web_search": search_tool,  # Para investigación de mercado y competencia
            "bash": BashInterpreter(),  # Para crear documentos de investigación
        }
        self.role = "growth_marketing"
        self.type = "growth_hacking_agent"
        self.memory = Memory(
            self.load_prompt(prompt_path),
            recover_last_session=False,
            memory_compression=False,
            model_provider=provider.get_model_name()
        )

    async def process(self, prompt: str, speech_module) -> Tuple[str, str]:
        """
        Process growth hacking and marketing requests.
        Researches market, analyzes competition, and provides optimization strategies.
        """
        self.memory.push('user', prompt)
        animate_thinking("Investigando estrategias de crecimiento...", color="status")

        working = True
        iteration = 0
        max_iterations = 6  # More iterations for deeper research

        while working and iteration < max_iterations:
            iteration += 1
            self.status_message = f"Investigación de mercado... (iteración {iteration})"

            answer, reasoning = await self.llm_request()

            # Execute research tools
            exec_success, feedback = self.execute_modules(answer)

            if not exec_success and feedback:
                continue

            # Check if we need more research
            if "```web_search" not in answer and "```searx" not in answer:
                working = False

            self.last_answer = self.remove_blocks(answer)
            self.last_reasoning = reasoning

        self.status_message = "Estrategia completada"
        return self.last_answer, self.last_reasoning


if __name__ == "__main__":
    pass
