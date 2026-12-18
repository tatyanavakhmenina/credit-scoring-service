"""Диалог с агентом в консоли

docker compose --profile agent run --rm agent
docker compose --profile agent run --rm agent "что с очередью?"   # один вопрос
"""

import asyncio
import logging
import sys
from pathlib import Path

from credit_scoring.agent.agent import Agent
from credit_scoring.agent.llm import ChatClient
from credit_scoring.agent.tools import Tools
from credit_scoring.config import settings
from credit_scoring.database import create_pool
from credit_scoring.logging_config import configure_logging
from credit_scoring.telemetry import setup_telemetry, shutdown_telemetry

logger = logging.getLogger(__name__)


async def main(question: str | None) -> None:
    # Ответы в stdout, JSON-логи в stderr: Docker собирает оба потока, а в консоли
    # они не перемешиваются
    configure_logging(settings.log_level, stream=sys.stderr)
    setup_telemetry(settings)
    try:
        pool = await create_pool(settings.database_url, max_size=2)
    except OSError:
        logger.warning("agent started without database")
        pool = None
    tools = Tools.create(settings, Path(settings.agent_docs_dir), pool)
    agent = Agent(ChatClient(settings), tools, settings.agent_max_steps)
    logger.info(
        "agent started",
        extra={"model": settings.llm_model, "docs_chunks": len(tools.docs.chunks)},
    )
    try:
        if question:
            print(await agent.ask(question))
            return
        print(f"Агент конвейера, модель {settings.llm_model}. Пустая строка - выход")
        while line := (await asyncio.to_thread(input, "> ")).strip():
            print(await agent.ask(line), "\n")
    finally:
        if pool:
            await pool.close()
        shutdown_telemetry()


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or None))
