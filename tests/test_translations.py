"""Test the translations cover every flow, subentry type and exception."""

import json
from pathlib import Path
import re

from custom_components.litellm_plus.config_flow import LiteLLMConfigFlow

COMPONENT = Path(__file__).parents[1] / "custom_components" / "litellm_plus"
TRANSLATIONS = json.loads((COMPONENT / "translations" / "en.json").read_text())


def test_subentry_types_translated() -> None:
    """Test every subentry type has a name, flow labels and form text."""
    subentry_types = LiteLLMConfigFlow.async_get_supported_subentry_types(None)  # type: ignore[arg-type]
    translated = TRANSLATIONS["config_subentries"]
    assert set(subentry_types) == set(translated)
    for subentry_type in subentry_types:
        strings = translated[subentry_type]
        assert strings["entry_type"]
        assert set(strings["initiate_flow"]) == {"user", "reconfigure"}
        assert strings["step"]["init"]["data"]["model"]
        assert {"cannot_connect", "entry_not_loaded", "invalid_auth", "unknown"} <= set(
            strings["abort"]
        )


def test_exception_keys_translated() -> None:
    """Test every translation_key raised in the code has a message."""
    keys = {
        match
        for path in COMPONENT.glob("*.py")
        for match in re.findall(r'translation_key="([a-z_]+)"', path.read_text())
    }
    assert keys
    assert keys <= set(TRANSLATIONS["exceptions"])


def test_no_unresolved_references() -> None:
    """Test no core `[%key:...%]` references are left, custom components can't use them."""
    assert "[%key:" not in json.dumps(TRANSLATIONS)
