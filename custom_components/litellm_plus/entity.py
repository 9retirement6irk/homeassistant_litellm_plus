"""Base entity for LiteLLM Plus."""

import base64
from collections.abc import AsyncGenerator, Callable
import json
from mimetypes import guess_file_type
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import openai
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionContentPartParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_message_function_tool_call_param import Function
from openai.types.shared_params import FunctionDefinition, ResponseFormatJSONSchema
from openai.types.shared_params.response_format_json_schema import JSONSchema
import probatio
from probatio import to_openapi

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr, llm
from homeassistant.helpers.json import json_dumps
from homeassistant.helpers.update_coordinator import CoordinatorEntity
from homeassistant.util import slugify

from .const import CONF_WEB_SEARCH, DOMAIN, LOGGER
from .coordinator import LiteLLMConfigEntry, LiteLLMDataUpdateCoordinator
from .schema import adjust_schema

MAX_TOOL_ITERATIONS = 10


def _format_structured_output(
    name: str, schema: probatio.Schema, llm_api: llm.APIInstance | None
) -> JSONSchema:
    """Format the schema for the structured output response format."""
    result: JSONSchema = {
        "name": slugify(name)[:64] or "response",
        "strict": True,
    }
    result_schema = to_openapi(
        schema,
        custom_serializer=(
            llm_api.custom_serializer if llm_api else llm.selector_serializer
        ),
        openapi_version="3.1.0",
    )
    adjust_schema(result_schema)
    result["schema"] = result_schema
    return result


def _format_tool(
    tool: llm.Tool,
    custom_serializer: Callable[[Any], Any] | None,
) -> ChatCompletionFunctionToolParam:
    """Format tool specification."""
    unsupported_keys = {"oneOf", "anyOf", "allOf", "enum", "not"}
    schema = to_openapi(
        tool.parameters, custom_serializer=custom_serializer, openapi_version="3.1.0"
    )
    schema = {k: v for k, v in schema.items() if k not in unsupported_keys}

    tool_spec = FunctionDefinition(
        name=tool.name,
        parameters=schema,
    )
    if tool.description:
        tool_spec["description"] = tool.description
    return ChatCompletionFunctionToolParam(type="function", function=tool_spec)


def _convert_content_to_chat_message(
    content: conversation.Content,
) -> ChatCompletionMessageParam | None:
    """Convert any native chat message for this agent to the native format."""
    LOGGER.debug("_convert_content_to_chat_message=%s", content)
    if isinstance(content, conversation.ToolResultContent):
        return ChatCompletionToolMessageParam(
            role="tool",
            tool_call_id=content.tool_call_id,
            content=json_dumps(
                {"data": content.result.data, "error": content.result.error}
            ),
        )

    role: Literal["user", "assistant", "system"] = content.role
    if role == "system" and content.content:
        return ChatCompletionSystemMessageParam(role="system", content=content.content)

    if role == "user" and (content.content or content.attachments):
        return ChatCompletionUserMessageParam(role="user", content=content.content)

    if role == "assistant":
        param = ChatCompletionAssistantMessageParam(
            role="assistant",
            content=content.content,
        )
        if isinstance(content, conversation.AssistantContent) and content.tool_calls:
            param["tool_calls"] = [
                ChatCompletionMessageFunctionToolCallParam(
                    type="function",
                    id=tool_call.id,
                    function=Function(
                        arguments=json_dumps(tool_call.tool_args),
                        name=tool_call.tool_name,
                    ),
                )
                for tool_call in content.tool_calls
            ]
        return param
    LOGGER.warning("Could not convert message to Completions API: %s", content)
    return None


def _decode_tool_arguments(arguments: str) -> Any:
    """Decode tool call arguments."""
    try:
        return json.loads(arguments)
    except json.JSONDecodeError as err:
        raise HomeAssistantError(f"Unexpected tool argument response: {err}") from err


async def async_prepare_files_for_prompt(
    hass: HomeAssistant, files: list[tuple[Path, str | None]]
) -> list[ChatCompletionContentPartParam]:
    """Read attachments as Chat Completions content parts.

    Images are sent as `image_url` parts and PDFs as `file` parts, which LiteLLM
    translates to each backend's native document format.
    Caller needs to ensure that the files are allowed.
    """

    def read_files() -> list[ChatCompletionContentPartParam]:
        content: list[ChatCompletionContentPartParam] = []
        for file_path, mime_type in files:
            if not file_path.exists():
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="file_not_found",
                    translation_placeholders={"file_path": str(file_path)},
                )
            if mime_type is None:
                mime_type = guess_file_type(file_path)[0]
            mime_type = (mime_type or "").partition(";")[0].strip().lower()
            if mime_type == "image/jpg":
                mime_type = "image/jpeg"
            if not mime_type.startswith("image/") and mime_type != "application/pdf":
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="unsupported_file_type",
                    translation_placeholders={"file_path": str(file_path)},
                )
            data_url = (
                f"data:{mime_type};base64,"
                f"{base64.b64encode(file_path.read_bytes()).decode('ascii')}"
            )
            if mime_type == "application/pdf":
                content.append(
                    {
                        "type": "file",
                        "file": {"file_data": data_url, "filename": file_path.name},
                    }
                )
            else:
                content.append({"type": "image_url", "image_url": {"url": data_url}})
        return content

    return await hass.async_add_executor_job(read_files)


async def _transform_response(
    message: ChatCompletionMessage,
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Transform the LiteLLM message to a ChatLog format."""
    data: conversation.AssistantContentDeltaDict = {
        "role": message.role,
        "content": message.content,
    }
    if message.tool_calls:
        data["tool_calls"] = [
            llm.ToolInput(
                id=tool_call.id,
                tool_name=tool_call.function.name,
                tool_args=_decode_tool_arguments(tool_call.function.arguments),
            )
            for tool_call in message.tool_calls
            if tool_call.type == "function"
        ]
    yield data


class LiteLLMEntity(CoordinatorEntity[LiteLLMDataUpdateCoordinator]):
    """Base entity for LiteLLM."""

    _attr_has_entity_name = True

    def __init__(self, entry: LiteLLMConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity."""
        super().__init__(entry.runtime_data)
        self.entry = entry
        self.subentry = subentry
        self.model = subentry.data[CONF_MODEL]
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        structure_name: str | None = None,
        structure: probatio.Schema | None = None,
    ) -> None:
        """Generate an answer for the chat log."""
        model_args = {
            "model": self.model,
            "user": chat_log.conversation_id,
        }

        tools: list[ChatCompletionFunctionToolParam | dict[str, Any]] | None = None
        if chat_log.llm_api:
            tools = [
                _format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]

        if self.subentry.data.get(CONF_WEB_SEARCH):
            tools = tools or []
            # LiteLLM runs this tool server-side through `websearch_interception`.
            # It has no `function` key, so it is not a `ChatCompletionFunctionToolParam`.
            tools.append({"type": "web_search"})

        if tools:
            model_args["tools"] = tools

        model_args["messages"] = [
            m
            for content in chat_log.content
            if (m := _convert_content_to_chat_message(content))
        ]

        last_content = chat_log.content[-1]
        if last_content.role == "user" and last_content.attachments:
            last_message = model_args["messages"][-1]
            if TYPE_CHECKING:
                assert last_message["role"] == "user"
            files = await async_prepare_files_for_prompt(
                self.hass,
                [(a.path, a.mime_type) for a in last_content.attachments],
            )
            text = last_message.get("content") or ""
            last_message["content"] = [
                *([{"type": "text", "text": text}] if text else []),
                *files,
            ]

        if structure:
            if TYPE_CHECKING:
                assert structure_name is not None
            model_args["response_format"] = ResponseFormatJSONSchema(
                type="json_schema",
                json_schema=_format_structured_output(
                    structure_name, structure, chat_log.llm_api
                ),
            )

        coordinator = self.entry.runtime_data
        client = coordinator.client

        for _iteration in range(MAX_TOOL_ITERATIONS):
            try:
                result = await client.chat.completions.create(**model_args)
            except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
                # Re-check so the proxy is marked unavailable for the auth failure.
                await coordinator.async_request_refresh()
                # pylint: disable-next=home-assistant-log-and-raise
                LOGGER.error("Error talking to API: %s", err)
                raise HomeAssistantError("Error talking to API") from err
            except openai.APIConnectionError as err:
                coordinator.mark_connection_error()
                # pylint: disable-next=home-assistant-log-and-raise
                LOGGER.error("Error talking to API: %s", err)
                raise HomeAssistantError("Error talking to API") from err
            except openai.OpenAIError as err:
                # Reachable but the request failed; keep the entity available.
                coordinator.async_set_updated_data(None)
                # pylint: disable-next=home-assistant-log-and-raise
                LOGGER.error("Error talking to API: %s", err)
                raise HomeAssistantError("Error talking to API") from err

            if not result.choices:
                # pylint: disable-next=home-assistant-log-and-raise
                LOGGER.error("API returned empty choices")
                raise HomeAssistantError("API returned empty response")

            result_message = result.choices[0].message

            model_args["messages"].extend(
                [
                    msg
                    async for content in chat_log.async_add_delta_content_stream(
                        self.entity_id, _transform_response(result_message)
                    )
                    if (msg := _convert_content_to_chat_message(content))
                ]
            )
            if not chat_log.unresponded_tool_results:
                coordinator.async_set_updated_data(None)
                break
        else:
            LOGGER.warning(
                "Stopped after %s tool iterations with unresolved tool calls",
                MAX_TOOL_ITERATIONS,
            )
