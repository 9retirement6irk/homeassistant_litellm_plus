"""Test the generate-data AI task, attachments and web search added by LiteLLM Plus."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
import probatio
import pytest

from custom_components.litellm_plus.const import CONF_WEB_SEARCH, DOMAIN
from homeassistant.components import ai_task, conversation, media_source
from homeassistant.config_entries import SOURCE_USER, ConfigSubentryData
from homeassistant.const import CONF_API_KEY, CONF_MODEL, CONF_URL
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import selector
from pytest_homeassistant.common import MockConfigEntry

from . import setup_integration
from .conftest import TEST_URL

ENTITY_ID = "ai_task.gpt_4o"


def _completion(content: str) -> ChatCompletion:
    """Return a chat completion with the given assistant content."""
    return ChatCompletion(
        id="chatcmpl-1",
        choices=[
            Choice(
                finish_reason="stop",
                index=0,
                message=ChatCompletionMessage(content=content, role="assistant"),
            )
        ],
        created=1700000000,
        model="gpt-4o",
        object="chat.completion",
        usage=CompletionUsage(completion_tokens=1, prompt_tokens=1, total_tokens=2),
    )


def _last_user_message(messages: list[dict]) -> dict:
    """Return the last user message sent to the proxy.

    The entity appends the assistant reply to the same list after the call.
    """
    return [message for message in messages if message["role"] == "user"][-1]


@pytest.fixture
def web_search() -> bool:
    """Return whether web search is enabled on the AI task."""
    return False


@pytest.fixture
async def data_entry(
    hass: HomeAssistant, mock_openai_client: AsyncMock, web_search: bool
) -> MockConfigEntry:
    """Set up a LiteLLM Plus entry with a generate-data AI task subentry."""
    entry = MockConfigEntry(
        title="localhost:4000",
        domain=DOMAIN,
        data={CONF_URL: TEST_URL, CONF_API_KEY: "bla"},
        subentries_data=[
            ConfigSubentryData(
                data={CONF_MODEL: "gpt-4o", CONF_WEB_SEARCH: web_search},
                subentry_id="GENDATA",
                subentry_type="ai_task_data",
                title="gpt-4o",
                unique_id=None,
            )
        ],
    )
    await setup_integration(hass, entry)
    return entry


@pytest.mark.usefixtures("data_entry")
async def test_entity_features(hass: HomeAssistant) -> None:
    """Test the entity supports generating data with attachments."""
    state = hass.states.get(ENTITY_ID)
    assert state is not None
    features = ai_task.AITaskEntityFeature(state.attributes["supported_features"])
    assert ai_task.AITaskEntityFeature.GENERATE_DATA in features
    assert ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS in features
    assert ai_task.AITaskEntityFeature.EVALUATE not in features


@pytest.mark.usefixtures("data_entry")
async def test_generate_text(
    hass: HomeAssistant, mock_openai_client: AsyncMock
) -> None:
    """Test generating plain text."""
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion("The garage is closed.")
    )
    result = await ai_task.async_generate_data(
        hass,
        task_name="Garage",
        entity_id=ENTITY_ID,
        instructions="Is the garage closed?",
    )
    assert result.data == "The garage is closed."
    kwargs = mock_openai_client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "gpt-4o"
    assert "response_format" not in kwargs
    assert "tools" not in kwargs
    assert _last_user_message(kwargs["messages"]) == {
        "role": "user",
        "content": "Is the garage closed?",
    }


@pytest.mark.usefixtures("data_entry")
async def test_generate_structured(
    hass: HomeAssistant, mock_openai_client: AsyncMock
) -> None:
    """Test structured output is requested and parsed."""
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion('{"name": "Front door", "open": false}')
    )
    result = await ai_task.async_generate_data(
        hass,
        task_name="Door status",
        entity_id=ENTITY_ID,
        instructions="Describe the door",
        structure=probatio.Schema(
            {
                probatio.Required("name"): selector.TextSelector(),
                probatio.Optional("open"): selector.BooleanSelector(),
            }
        ),
    )
    assert result.data == {"name": "Front door", "open": False}

    response_format = mock_openai_client.chat.completions.create.call_args.kwargs[
        "response_format"
    ]
    assert response_format["type"] == "json_schema"
    json_schema = response_format["json_schema"]
    assert json_schema["name"] == "door_status"
    assert json_schema["strict"] is True
    schema = json_schema["schema"]
    assert schema["type"] == "object"
    assert set(schema["required"]) == {"name", "open"}
    assert schema["properties"]["open"]["type"] == ["boolean", "null"]


@pytest.mark.usefixtures("data_entry")
async def test_generate_structured_invalid_json(
    hass: HomeAssistant, mock_openai_client: AsyncMock
) -> None:
    """Test a non-JSON answer to a structured task raises a clear error."""
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion("Sure! Here is your JSON")
    )
    with pytest.raises(HomeAssistantError, match="not valid JSON"):
        await ai_task.async_generate_data(
            hass,
            task_name="Door status",
            entity_id=ENTITY_ID,
            instructions="Describe the door",
            structure=probatio.Schema(
                {probatio.Required("name"): selector.TextSelector()}
            ),
        )


@pytest.mark.usefixtures("data_entry")
async def test_generate_with_attachments(
    hass: HomeAssistant, mock_openai_client: AsyncMock, tmp_path: Path
) -> None:
    """Test images are sent as image parts and PDFs as file parts."""
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion("Two files")
    )
    image_path = tmp_path / "snapshot.jpg"
    image_path.write_bytes(b"image")
    pdf_path = tmp_path / "manual.pdf"
    pdf_path.write_bytes(b"pdf")

    resolved = {
        "media-source://media_source/local/snapshot.jpg": media_source.PlayMedia(
            url="/media/snapshot.jpg", mime_type="image/jpg", path=image_path
        ),
        "media-source://media_source/local/manual.pdf": media_source.PlayMedia(
            url="/media/manual.pdf", mime_type="application/pdf", path=pdf_path
        ),
    }
    with patch(
        "homeassistant.components.media_source.async_resolve_media",
        side_effect=lambda hass, media_content_id, target: resolved[media_content_id],
    ):
        await ai_task.async_generate_data(
            hass,
            task_name="Files",
            entity_id=ENTITY_ID,
            instructions="What are these?",
            attachments=[
                {
                    "media_content_id": media_content_id,
                    "media_content_type": item.mime_type,
                }
                for media_content_id, item in resolved.items()
            ],
        )

    user_message = _last_user_message(
        mock_openai_client.chat.completions.create.call_args.kwargs["messages"]
    )
    assert user_message == {
        "role": "user",
        "content": [
            {"type": "text", "text": "What are these?"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,aW1hZ2U="},
            },
            {
                "type": "file",
                "file": {
                    "file_data": "data:application/pdf;base64,cGRm",
                    "filename": "manual.pdf",
                },
            },
        ],
    }


@pytest.mark.usefixtures("data_entry")
async def test_generate_unsupported_attachment(
    hass: HomeAssistant, mock_openai_client: AsyncMock, tmp_path: Path
) -> None:
    """Test an unsupported attachment is rejected before the proxy is called."""
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    with (
        patch(
            "homeassistant.components.media_source.async_resolve_media",
            return_value=media_source.PlayMedia(
                url="/media/audio.wav", mime_type="audio/wav", path=audio_path
            ),
        ),
        pytest.raises(HomeAssistantError, match="not an image file or PDF"),
    ):
        await ai_task.async_generate_data(
            hass,
            task_name="Audio",
            entity_id=ENTITY_ID,
            instructions="Transcribe",
            attachments=[
                {
                    "media_content_id": "media-source://media_source/local/audio.wav",
                    "media_content_type": "audio/wav",
                }
            ],
        )
    mock_openai_client.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("web_search", [True])
@pytest.mark.usefixtures("data_entry")
async def test_generate_web_search(
    hass: HomeAssistant, mock_openai_client: AsyncMock
) -> None:
    """Test the web search tool is sent when enabled."""
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=_completion("Sunny")
    )
    await ai_task.async_generate_data(
        hass,
        task_name="Weather",
        entity_id=ENTITY_ID,
        instructions="What's the weather?",
    )
    assert mock_openai_client.chat.completions.create.call_args.kwargs["tools"] == [
        {"type": "web_search"}
    ]


@pytest.mark.parametrize(
    "conversation_subentry_data", [{CONF_MODEL: "gpt-4o", CONF_WEB_SEARCH: True}]
)
async def test_conversation_web_search(
    hass: HomeAssistant,
    mock_openai_client: AsyncMock,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test the conversation agent sends the web search tool when enabled."""
    await setup_integration(hass, mock_config_entry)
    await conversation.async_converse(
        hass, "Any news?", None, None, agent_id="conversation.gpt_3_5_turbo"
    )
    assert mock_openai_client.chat.completions.create.call_args.kwargs["tools"] == [
        {"type": "web_search"}
    ]


@pytest.mark.usefixtures("mock_openai_client", "mock_models")
async def test_create_generate_data_subentry(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """Test creating and reconfiguring a generate-data AI task."""
    await setup_integration(hass, mock_config_entry)

    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "ai_task_data"),
        context={"source": SOURCE_USER},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_MODEL: "gpt-4", CONF_WEB_SEARCH: True}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "gpt-4"
    assert result["data"] == {CONF_MODEL: "gpt-4", CONF_WEB_SEARCH: True}

    await hass.async_block_till_done()
    subentry = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == "ai_task_data"
    )
    result = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    assert result["type"] is FlowResultType.FORM
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_MODEL: "gpt-3.5-turbo", CONF_WEB_SEARCH: False}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert mock_config_entry.subentries[subentry.subentry_id].data == {
        CONF_MODEL: "gpt-3.5-turbo",
        CONF_WEB_SEARCH: False,
    }
