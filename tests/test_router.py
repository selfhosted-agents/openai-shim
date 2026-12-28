"""Routing a model id to a provider."""

from __future__ import annotations

import pytest

from openai_shim.router import Router
from openai_shim.wire import ApiError


class Stub:
    streams_tokens = True

    def __init__(self, name, models=("a", "b")):
        self.name = name
        self._models = models

    def models(self):
        return self._models


@pytest.fixture
def router():
    return Router({"claude": Stub("claude"), "codex": Stub("codex", ("gpt",))}, "claude")


def test_a_prefix_picks_the_provider_and_is_stripped(router):
    provider, local = router.resolve("codex/gpt-5")
    assert (provider.name, local) == ("codex", "gpt-5")


def test_a_bare_id_goes_to_the_default_provider(router):
    provider, local = router.resolve("sonnet")
    assert (provider.name, local) == ("claude", "sonnet")


def test_the_split_is_on_the_first_slash_only(router):
    provider, local = router.resolve("codex/vendor/model")
    assert (provider.name, local) == ("codex", "vendor/model")


def test_an_unknown_provider_is_a_404_that_lists_the_known_ones(router):
    with pytest.raises(ApiError) as exc:
        router.resolve("gemini/pro")
    assert (exc.value.status, exc.value.code, exc.value.param) == (404, "model_not_found", "model")
    assert "claude, codex" in exc.value.message


def test_a_model_that_could_be_read_as_a_flag_or_is_malformed_is_a_400(router):
    for model in ("-oops", "claude/-oops", "claude/", "/x", "a b", "x" * 200, ""):
        with pytest.raises(ApiError) as exc:
            router.resolve(model)
        assert (exc.value.status, exc.value.code) == (400, "invalid_value"), model


def test_a_full_model_id_is_accepted_after_the_prefix(router):
    assert router.resolve("claude/claude-sonnet-4-5")[1] == "claude-sonnet-4-5"


def test_models_are_listed_with_their_prefix(router):
    assert router.models() == [
        ("claude/a", "claude"), ("claude/b", "claude"), ("codex/gpt", "codex")]


def test_the_default_must_be_a_served_provider():
    with pytest.raises(ValueError):
        Router({"claude": Stub("claude")}, "codex")
