"""A lost ComfyUI connection must abort the batch, not mark every remaining shot 'failed' (a later run skips 'failed' shots)."""
import httpx
import pytest

from orchestrator.pipeline import ComfyDown, raise_if_down


def test_connect_errors_become_comfy_down():
    for e in (httpx.ConnectError("All connection attempts failed"), httpx.ReadError("x"), ConnectionResetError("x")):
        with pytest.raises(ComfyDown):
            raise_if_down(e)


def test_other_errors_pass_through():
    raise_if_down(ValueError("bad workflow"))
    raise_if_down(httpx.HTTPStatusError("500", request=None, response=None))
