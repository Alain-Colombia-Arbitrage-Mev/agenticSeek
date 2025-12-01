import asyncio
from typing import Tuple

from sources.utility import pretty_print, animate_thinking
from sources.agents.agent import Agent
from sources.tools.serpApiSearch import HybridSearch
from sources.tools.searxSearch import searxSearch
from sources.tools.BashInterpreter import BashInterpreter
from sources.memory import Memory


class BusinessAnalystAgent(Agent):
    """
    Business Analyst Agent specialized in:
    - Evaluating business idea viability
    - Market analysis and competitive landscape
    - Financial projections and ROI calculations
    - Business model optimization
    - Risk assessment and mitigation strategies
    - Recommendations for improvement
    - Creating research documents (markdown, reports)
    """

    def __init__(self, name: str, prompt_path: str, provider, verbose: bool = False):
        super().__init__(name, prompt_path, provider, verbose, None)
        # Use HybridSearch (SerpAPI + SearxNG fallback) for captcha-proof searching
        try:
            search_tool = HybridSearch()
        except ValueError:
            search_tool = searxSearch()

        self.tools = {
            "web_search": search_tool,  # Para investigación de mercado
            "bash": BashInterpreter(),  # Para crear documentos de investigación
        }
        self.role = "business_analysis"
        self.type = "business_analyst_agent"
        self.memory = Memory(
            self.load_prompt(prompt_path),
            recover_last_session=False,
            memory_compression=False,
            model_provider=provider.get_model_name()
        )

    async def process(self, prompt: str, speech_module) -> Tuple[str, str]:
        """
        Process business analysis requests.
        Analyzes viability, provides recommendations, and calculates key metrics.
        """
        self.memory.push('user', prompt)
        animate_thinking("Analizando modelo de negocio...", color="status")

        working = True
        iteration = 0
        max_iterations = 5

        while working and iteration < max_iterations:
            iteration += 1
            self.status_message = f"Análisis en progreso... (iteración {iteration})"

            answer, reasoning = await self.llm_request()

            # Execute any research tools if needed
            exec_success, feedback = self.execute_modules(answer)

            if not exec_success and feedback:
                # If tool execution failed, continue with feedback
                continue

            # Check if we need more research
            if "```web_search" not in answer and "```searx" not in answer:
                working = False

            self.last_answer = self.remove_blocks(answer)
            self.last_reasoning = reasoning

        self.status_message = "Análisis completado"
        return self.last_answer, self.last_reasoning


if __name__ == "__main__":
    pass
