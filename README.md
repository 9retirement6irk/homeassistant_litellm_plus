# LiteLLM Plus for Home Assistant

A custom integration for self-hosted [LiteLLM](https://docs.litellm.ai/) proxies (and other
OpenAI-compatible endpoints) that combines everything from Home Assistant's built-in **LiteLLM**
integration with the **AI Task data generation** from the
[litellm-hacs](https://github.com/luisillo26/litellm-hacs) custom component.

It uses its own domain, `litellm_plus`, so it runs alongside the built-in `litellm` integration
without conflicts.

## Features

| Feature | Built-in `litellm` | litellm-hacs | **LiteLLM Plus** |
|---|:---:|:---:|:---:|
| Conversation agent (with Assist tools) | ✅ | ✅ | ✅ |
| AI Task: generate data (`ai_task.generate_data`, structured JSON output) | ❌ | ✅ | ✅ |
| AI Task: evaluate (`ai_task.evaluate` via LiteLLM `/decisions`) | ✅ | ❌ | ✅ |
| Speech-to-text (`/audio/transcriptions`) | ✅ | ❌ | ✅ |
| Text-to-speech (`/audio/speech`) | ✅ | ❌ | ✅ |
| Web search tool (LiteLLM `websearch_interception`) | ✅ | ❌ | ✅ |
| Image and PDF attachments | ❌ | ✅ | ✅ |

Also included: model discovery from `/v1/models` filtered by LiteLLM model mode, an optional API
key for unauthenticated proxies, re-authentication, and availability tracking that rechecks the
proxy every minute while it's down.

PDF attachments are sent as `file` content parts, which LiteLLM converts to each backend's native
document format (for example Anthropic `document` blocks). Images are sent as `image_url` parts.

## Requirements

- Home Assistant **2026.12** or newer
- A LiteLLM proxy (or another OpenAI-compatible endpoint)

## Installation

### HACS

1. In Home Assistant, open **HACS → ⋮ → Custom repositories**.
2. Add `https://github.com/9retirement6irk/homeassistant_litellm_plus` with the category
   **Integration**.
3. Install **LiteLLM Plus** and restart Home Assistant.
4. Go to **Settings → Devices & services → Add integration → LiteLLM Plus**.

### Manual

Copy `custom_components/litellm_plus` into your Home Assistant `config/custom_components/`
folder and restart.

## Setup

1. **Add the integration.** Enter the proxy base URL (for example `https://litellm.example.com`)
   and, optionally, an API key or virtual key. The URL is normalized to end with `/v1`.
2. **Add the services you want** from the integration's page. Each is a subentry with its own
   model:

   | Subentry | Shows models with LiteLLM mode | Used by |
   |---|---|---|
   | Conversation agent | `chat`, `responses` | Assist / voice assistants |
   | AI task | `chat`, `responses` | `ai_task.generate_data` |
   | AI task evaluation | `decisions`, `evaluation` | `ai_task.evaluate` |
   | Speech-to-text | `audio_transcription` | Assist pipelines |
   | Text-to-speech | `audio_speech` | Assist pipelines, `tts.speak` |

   Models without a mode in LiteLLM are always listed. Set `model_info.mode` in your LiteLLM
   config to keep each list tidy.

3. For voice, pick the LiteLLM Plus conversation agent, speech-to-text and text-to-speech
   entities in **Settings → Voice assistants**.

### Structured output

`ai_task.generate_data` with a `structure` sends a strict JSON schema in `response_format`.
Choose a model that supports JSON-schema structured outputs. If the model answers with
something other than JSON, the action fails with an error that says so.

```yaml
action: ai_task.generate_data
data:
  task_name: Driveway check
  entity_id: ai_task.gpt_4o
  instructions: Is there a car in the driveway?
  attachments:
    - media_content_id: media-source://camera/camera.driveway
      media_content_type: image/jpeg
  structure:
    car_present:
      selector:
        boolean:
    description:
      selector:
        text:
response_variable: result
```

### Web search

Turn on **Web search** on a conversation agent or AI task to send LiteLLM's `web_search` tool.
LiteLLM runs the search server-side, so the proxy needs a search tool configured and the
`websearch_interception` callback enabled.

## Prompt caching

Home Assistant sends the same large system prompt, exposed entities and tool definitions with
every conversation request, so prompt caching can cut costs a lot. This integration doesn't add
provider-specific cache markers. Configure caching in LiteLLM instead, for example for Claude
models:

```yaml
model_list:
  - model_name: claude-haiku
    litellm_params:
      model: anthropic/claude-haiku-5-5
      api_key: os.environ/ANTHROPIC_API_KEY
      cache_control_injection_points:
        - location: message
          role: system
```

OpenAI and Gemini models cache automatically.

## Development

```shell
uv venv -p 3.14
uv pip install -r requirements_test.txt
.venv/bin/pytest
```

The test suite includes Home Assistant core's LiteLLM tests, adapted to this domain, plus tests
for data generation, attachments, web search and translations. Keep the `homeassistant` and
`pytest-homeassistant` versions in `requirements_test.txt` on the same release.

## Credits and license

Apache-2.0. Based on the LiteLLM integration in
[Home Assistant Core](https://github.com/home-assistant/core) (by @luismalves) and
[litellm-hacs](https://github.com/luisillo26/litellm-hacs), with the structured-output schema
helper from Home Assistant's OpenRouter integration.
