import os
import pytest
import pytest_asyncio

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import ChatTurn, Message
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.services.extractor import ExtractorService


DATABASE_URL = os.environ["DATABASE_URL"]
OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]


@pytest_asyncio.fixture
async def extractor():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    l2 = L2ShortTermBuffer(pg, o)
    l4 = L4SemanticStore(pg, o)
    await pg.execute("DELETE FROM l2_buffer WHERE tenant_id='test_t'")
    await pg.execute("DELETE FROM memories WHERE tenant_id='test_t'")
    yield ExtractorService(o, l2, l4)
    await pg.execute("DELETE FROM l2_buffer WHERE tenant_id='test_t'")
    await pg.execute("DELETE FROM memories WHERE tenant_id='test_t'")
    await pg.close()
    await o.close()


@pytest.mark.asyncio
async def test_extract_factual_message_creates_l2(extractor):
    turn = ChatTurn(
        user_id="test_u", chat_id="c1",
        user_message="I work at Alles as CTO",
        assistant_response=None,
        recent_messages=[],
        references_date=None,
    )
    ids = await extractor.extract(turn, "test_t")
    assert len(ids) >= 1


@pytest.mark.asyncio
async def test_extract_greeting_skipped(extractor):
    turn = ChatTurn(
        user_id="test_u", chat_id="c1",
        user_message="hi",
        assistant_response="Hello!",
        recent_messages=[],
        references_date=None,
    )
    ids = await extractor.extract(turn, "test_t")
    assert ids == []


@pytest.mark.asyncio
async def test_extract_blocks_sensitive(extractor):
    turn = ChatTurn(
        user_id="test_u", chat_id="c1",
        user_message="my password is qwerty12345",
        assistant_response=None,
        recent_messages=[],
        references_date=None,
    )
    ids = await extractor.extract(turn, "test_t")
    assert ids == []


@pytest.mark.asyncio
async def test_extract_multi_fact(extractor):
    turn = ChatTurn(
        user_id="test_u", chat_id="c1",
        user_message="I work at Alles as CTO and I prefer TypeScript over Python",
        assistant_response=None,
        recent_messages=[],
        references_date=None,
    )
    ids = await extractor.extract(turn, "test_t")
    assert len(ids) >= 2
