from app.cache import MemoryTTLCache, SemanticCache, exact_key, semantic_partition, semantic_text

from .conftest import FakeEmbedder

HAIKU, OPUS = "claude-haiku-5-5", "claude-opus-5-5"


def req(text, **kw):
    return {"messages": [{"role": "user", "content": text}], "max_tokens": 256, **kw}


def test_exact_key_includes_model_and_tenant_but_ignores_noise():
    a = exact_key("t1", HAIKU, req("hi"))
    assert a == exact_key("t1", HAIKU, {**req("hi"), "metadata": {"user_id": "u"}, "stream": True})
    assert a != exact_key("t1", OPUS, req("hi"))  # model is part of the key
    assert a != exact_key("t2", HAIKU, req("hi"))  # no cross-tenant hits
    assert a != exact_key("t1", HAIKU, req("hi", max_tokens=100))
    assert a != exact_key("t1", HAIKU, req("hi", system="be terse"))


async def test_memory_cache_ttl_and_lru(clock):
    c = MemoryTTLCache(max_entries=2, ttl_s=10, clock=clock)
    await c.set("a", {"v": 1})
    await c.set("b", {"v": 2})
    assert await c.get("a") == {"v": 1}  # touch a -> b is now LRU
    await c.set("c", {"v": 3})
    assert await c.get("b") is None and await c.get("a") is not None
    clock.advance(11)
    assert await c.get("a") is None and len(c) == 1  # expired entry dropped on read


def test_semantic_text_only_for_single_turn_text_without_tools():
    assert semantic_text(req("hello there")) == "hello there"
    assert semantic_text(req("hi", tools=[{"name": "x"}])) is None
    multi = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}
    assert semantic_text(multi) is None
    img = {"messages": [{"role": "user", "content": [{"type": "image", "source": {}}, {"type": "text", "text": "x"}]}]}
    assert semantic_text(img) is None


async def test_semantic_cache_hits_paraphrase_and_misses_unrelated(clock):
    sc = SemanticCache(FakeEmbedder(), threshold=0.8, clock=clock)
    part = semantic_partition("t", HAIKU, req(""))
    await sc.add(part, "what is the capital of australia", {"answer": "Canberra"})
    hit = await sc.lookup(part, "what is the capital city of australia")
    assert hit is not None and hit[0] == {"answer": "Canberra"} and hit[1] >= 0.8
    assert await sc.lookup(part, "how do I bake sourdough bread") is None
    # Different model / tenant partition never sees the entry.
    assert await sc.lookup(semantic_partition("t", OPUS, req("")), "what is the capital of australia") is None
    assert await sc.lookup(semantic_partition("other", HAIKU, req("")), "what is the capital of australia") is None


async def test_semantic_cache_expires(clock):
    sc = SemanticCache(FakeEmbedder(), threshold=0.8, ttl_s=5, clock=clock)
    await sc.add("p", "hello world", {"a": 1})
    clock.advance(6)
    assert await sc.lookup("p", "hello world") is None


async def test_semantic_cache_inert_until_embedder_ready():
    class NotReady(FakeEmbedder):
        ready = False

    sc = SemanticCache(NotReady())
    await sc.add("p", "hello", {"a": 1})
    assert len(sc) == 0 and await sc.lookup("p", "hello") is None
