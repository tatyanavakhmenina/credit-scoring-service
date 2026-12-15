import json
from pathlib import Path

import httpx
import pytest

from credit_scoring.agent.agent import Agent
from credit_scoring.agent.llm import ChatClient
from credit_scoring.agent.rag import DocsIndex, split_markdown, tokens
from credit_scoring.agent.tools import Tools
from credit_scoring.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_tokens_cut_word_endings():
    # arrange, act
    forms = {tokens(w)[0] for w in ("очередь", "очереди", "очередью")}

    # assert
    assert forms == {"очеред"}


def test_split_markdown_keeps_heading_path():
    # arrange
    text = "# Runbook\n\n## DLQ\n\nтекст про dlq\n\n## SLO\n\nтекст про slo"

    # act
    chunks = split_markdown("runbook.md", text)

    # assert
    assert [c.heading for c in chunks] == ["Runbook / DLQ", "Runbook / SLO"]


def test_runbook_search_finds_dlq_section():
    # arrange
    index = DocsIndex.from_files(ROOT, ["README.md", "docs/runbook.md"])

    # act
    hits = index.search("что делать если сообщения попали в DLQ")

    # assert
    assert "DLQ" in hits[0][1].heading


class FakeLLM:
    """Отдаёт заранее заданные ответы и запоминает, что видела модель"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    async def complete(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        self.tools = [t["function"]["name"] for t in tools]
        return self.replies.pop(0)


def tool_call(name, args, call_id="c1"):
    return {
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


def rabbit_transport(log):
    """RabbitMQ Management API: рабочая очередь на 200, в DLQ 2 сообщения"""

    def handler(request: httpx.Request) -> httpx.Response:
        # url.path раскодирует %2F в «/», а RabbitMQ нужен закодированный vhost
        path = request.url.raw_path.decode()
        log.append((request.method, path))
        if path.endswith("/scoring.tasks"):
            return httpx.Response(
                200,
                json={
                    "name": "scoring.tasks",
                    "messages": 150,
                    "consumers": 1,
                    "arguments": {"x-max-length": 200},
                },
            )
        if path.endswith("/scoring.tasks.dlq"):
            return httpx.Response(
                200, json={"name": "scoring.tasks.dlq", "messages": 2}
            )
        if path.endswith("/contents"):
            return httpx.Response(204)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def make_tools(transport):
    settings = Settings(rabbit_mgmt_url="http://rabbit:15672")
    return Tools(
        settings=settings,
        http=httpx.AsyncClient(transport=transport),
        docs=DocsIndex([]),
    )


async def test_agent_answers_after_tool_call():
    # arrange
    log = []
    llm = FakeLLM([tool_call("queue_status", {}), {"content": "в очереди 150 из 200"}])
    agent = Agent(llm, make_tools(rabbit_transport(log)))

    # act
    answer = await agent.ask("что с очередью?")

    # assert
    assert answer == "в очереди 150 из 200"
    tool_result = llm.seen[1][-1]
    assert tool_result["role"] == "tool"
    assert '"messages": 150' in tool_result["content"]


async def test_action_needs_user_yes_even_if_model_confirms():
    # arrange: модель сразу просит удалить с confirm=true
    log = []
    llm = FakeLLM(
        [tool_call("purge_dlq", {"confirm": True}), {"content": "удалить 2?"}]
    )
    agent = Agent(llm, make_tools(rabbit_transport(log)))

    # act
    await agent.ask("почисти dlq")

    # assert: удаления не было, только план
    assert ("DELETE", "/api/queues/%2F/scoring.tasks.dlq/contents") not in log
    assert agent.pending == ("purge_dlq", {}, "удалить все сообщения DLQ, сейчас их 2")


async def test_action_runs_after_yes():
    # arrange
    log = []
    llm = FakeLLM(
        [
            tool_call("purge_dlq", {}),
            {"content": "удалю 2 сообщения, выполнять?"},
            {"content": "удалено 2"},
        ]
    )
    agent = Agent(llm, make_tools(rabbit_transport(log)))
    await agent.ask("почисти dlq")

    # act
    answer = await agent.ask("да")

    # assert
    assert ("DELETE", "/api/queues/%2F/scoring.tasks.dlq/contents") in log
    assert answer == "удалено 2"
    assert agent.pending is None


async def test_other_reply_cancels_pending_action():
    # arrange
    log = []
    llm = FakeLLM(
        [
            tool_call("purge_dlq", {}),
            {"content": "выполнять?"},
            {"content": "ок, не удаляю"},
        ]
    )
    agent = Agent(llm, make_tools(rabbit_transport(log)))
    await agent.ask("почисти dlq")

    # act
    await agent.ask("нет, сначала покажи логи")

    # assert
    assert agent.pending is None
    assert not any(method == "DELETE" for method, _ in log)


async def test_tool_error_goes_to_model_as_text():
    # arrange
    def down(request):
        raise httpx.ConnectError("connection refused")

    tools = make_tools(httpx.MockTransport(down))

    # act
    result = await tools.call("queue_status", {})

    # assert
    assert "ConnectError" in result


async def test_unknown_tool_is_reported():
    # arrange
    tools = make_tools(httpx.MockTransport(lambda r: httpx.Response(404)))

    # act
    result = await tools.call("rm_rf", {})

    # assert
    assert "нет инструмента" in result


@pytest.mark.parametrize("bad", ["not json", "{"])
async def test_broken_arguments_from_model_do_not_crash(bad):
    # arrange
    log = []
    llm = FakeLLM(
        [
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "queue_status", "arguments": bad},
                    }
                ],
            },
            {"content": "готово"},
        ]
    )
    agent = Agent(llm, make_tools(rabbit_transport(log)))

    # act
    answer = await agent.ask("очередь?")

    # assert
    assert answer == "готово"


async def test_llm_network_error_becomes_answer():
    # arrange
    def timeout(request):
        raise httpx.ReadTimeout("timed out")

    settings = Settings()
    llm = ChatClient(
        settings, httpx.AsyncClient(transport=httpx.MockTransport(timeout))
    )
    agent = Agent(llm, make_tools(httpx.MockTransport(lambda r: httpx.Response(404))))

    # act
    answer = await agent.ask("что с очередью?")

    # assert
    assert answer.startswith("LLM недоступна: ReadTimeout")


async def test_docs_fragments_go_with_question():
    # arrange
    tools = make_tools(httpx.MockTransport(lambda r: httpx.Response(404)))
    tools.docs = DocsIndex.from_files(ROOT, ["docs/runbook.md"])
    llm = FakeLLM([{"content": "по runbook"}])
    agent = Agent(llm, tools)

    # act
    await agent.ask("что делать, если в DLQ появились сообщения")

    # assert
    sent = llm.seen[0][-1]["content"]
    assert "Фрагменты документации" in sent
    assert "Сообщения в DLQ" in sent


async def test_no_docs_for_unrelated_question():
    # arrange
    tools = make_tools(httpx.MockTransport(lambda r: httpx.Response(404)))
    tools.docs = DocsIndex.from_files(ROOT, ["docs/runbook.md"])
    llm = FakeLLM([{"content": "не знаю"}])
    agent = Agent(llm, tools)

    # act
    await agent.ask("какая погода в Питере")

    # assert
    assert llm.seen[0][-1]["content"] == "какая погода в Питере"


async def test_plan_is_printed_by_code_not_model():
    # arrange: модель пересказывает план неверно
    llm = FakeLLM([tool_call("purge_dlq", {}), {"content": "просто проверю очередь"}])
    agent = Agent(llm, make_tools(rabbit_transport([])))

    # act
    answer = await agent.ask("почисти dlq")

    # assert
    assert (
        "purge_dlq ждёт подтверждения: удалить все сообщения DLQ, сейчас их 2" in answer
    )


@pytest.mark.parametrize("reply", ["да, но не удаляй", "давай", "ok", "да нет"])
async def test_only_plain_yes_confirms(reply):
    # arrange
    log = []
    llm = FakeLLM(
        [tool_call("purge_dlq", {}), {"content": "выполнять?"}, {"content": "ок"}]
    )
    agent = Agent(llm, make_tools(rabbit_transport(log)))
    await agent.ask("почисти dlq")

    # act
    await agent.ask(reply)

    # assert
    assert not any(method == "DELETE" for method, _ in log)


@pytest.mark.parametrize("reply", ["да", "Да!", " подтверждаю ", "yes."])
async def test_plain_yes_confirms(reply):
    # arrange
    log = []
    llm = FakeLLM(
        [tool_call("purge_dlq", {}), {"content": "выполнять?"}, {"content": "ок"}]
    )
    agent = Agent(llm, make_tools(rabbit_transport(log)))
    await agent.ask("почисти dlq")

    # act
    await agent.ask(reply)

    # assert
    assert ("DELETE", "/api/queues/%2F/scoring.tasks.dlq/contents") in log


async def test_question_does_not_offer_actions():
    # arrange
    llm = FakeLLM([{"content": "в DLQ 2"}])
    agent = Agent(llm, make_tools(rabbit_transport([])))

    # act
    await agent.ask("что с DLQ?")

    # assert
    assert "purge_dlq" not in llm.tools
    assert "queue_status" in llm.tools


async def test_unrequested_action_call_is_refused():
    # arrange: модель сама вызывает действие на вопросе о состоянии
    log = []
    llm = FakeLLM([tool_call("purge_dlq", {}), {"content": "ок"}])
    agent = Agent(llm, make_tools(rabbit_transport(log)))

    # act
    await agent.ask("что с DLQ?")

    # assert
    assert log == []
    assert agent.pending is None
    assert "не просил" in llm.seen[1][-1]["content"]


async def test_yes_without_plan_is_answered_by_code():
    # arrange
    llm = FakeLLM([])
    agent = Agent(llm, make_tools(rabbit_transport([])))

    # act
    answer = await agent.ask("да")

    # assert
    assert answer == "Нет действия, которое ждёт подтверждения"
    assert llm.seen == []


async def test_extra_argument_dropped_and_plan_kept():
    # arrange: второй вызов с лишним count не должен стереть план первого
    log = []
    llm = FakeLLM(
        [
            tool_call("purge_dlq", {}),
            tool_call("purge_dlq", {"count": 5}, call_id="c2"),
            {"content": "выполнять?"},
        ]
    )
    agent = Agent(llm, make_tools(rabbit_transport(log)))

    # act
    answer = await agent.ask("очисти dlq")

    # assert
    name, _, plan = agent.pending
    assert (name, plan) == ("purge_dlq", "удалить все сообщения DLQ, сейчас их 2")
    assert "ждёт подтверждения" in answer


async def test_code_shows_plan_when_model_writes_call_as_text():
    # arrange: модель вместо вызова инструмента пишет его текстом
    log = []
    llm = FakeLLM(
        [{"content": '{"name": "purge_dlq", "arguments": {}}'}, {"content": "ок"}]
    )
    agent = Agent(llm, make_tools(rabbit_transport(log)))

    # act
    answer = await agent.ask("очисти DLQ")
    await agent.ask("да")

    # assert
    assert (
        "purge_dlq ждёт подтверждения: удалить все сообщения DLQ, сейчас их 2" in answer
    )
    assert ("DELETE", "/api/queues/%2F/scoring.tasks.dlq/contents") in log
