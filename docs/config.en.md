# Configuration File Documentation

## 1. Server Configuration (llm_provider.toml)

### 1.1 [server] Section
Configure network ports for the ZeroMQ server.

| Parameter            | Type                  | Default Value     | Description                                                                                                          |
|----------------------|-----------------------|-------------------|----------------------------------------------------------------------------------------------------------------------|
| `zmq_router_rpc`     | String                | None (Required)   | Bind address for the ZeroMQ ROUTER socket, used to handle client requests. Format: `tcp://*:port` or `tcp://IP:port` |
| `zmq_pub_event`      | String                | None (Optional)   | Bind address for the ZeroMQ PUB socket, used to publish audit logs. Format same as above                             |
| `zmq_pub_event_type` | None/"bind"/"connect" | "bind" (Optional) | Bind method for the ZeroMQ PUB socket. Bind to a new port, or connect to an existing port                            |
| `zmq_auth_token`     | String                | None (Required)   | Any string for authentication                                                                                        |
| `zmq_manage_token`   | String                | None (Optional)   | Management authentication token for client management operations                                                     |


### 1.2 [default] Section
Default configuration inherited by all model configurations.

| Parameter         | Type    | Default Value   | Description                                                                 |
|-------------------|---------|-----------------|-----------------------------------------------------------------------------|
| `timeout`         | Float   | 10              | Network activity timeout duration (seconds), used by models with stream=true  |
| `timeout_batch`   | Float   | 300             | Network activity timeout duration (seconds), used by models with stream=false |
| `max_retries`     | Integer | 0               | Maximum number of retries when request fails                                |
| `parallel`        | Integer | 10              | Default model parallel processing capacity (number of concurrent requests)  |
| `retry_duration`  | Float   | 0.5             | Initial retry interval (seconds)                                             |
| `retry_factor`    | Float   | 1.5             | Retry interval multiplier for exponential backoff algorithm                 |
| `api_type`        | String  | "openai"        | Default API type, available options: "openai", "anthropic", "responses"     |
| `headers`         | Dict    | `{}`            | Default HTTP request headers, universal authentication info can be configured here |
| `body_options`    | Dict    | `{}`            | Default request options such as max_tokens, temperature, etc.               |
| `max_input_tokens` | Integer | None (No limit) | Maximum input token count supported by the model                            |
| `bytes_per_token`  | Float   | 4.0             | Estimated UTF-8 bytes per token, used for token count estimation            |
| `rank_adjust_ratio`| Float   | 0.25            | Weight adjustment parameter for tag candidate-priority scoring    |
| `loop_detect_length` | Integer | 0 | Expected loop length (in characters) that can be detected by streaming loop detection; <=0 disables it; recommended 400 |



### 1.3 [api."Model Name"] Section
Specific configuration for each model, model names can be customized.

| Parameter         | Type    | Default Value                               | Description                                                                           |
|-------------------|---------|---------------------------------------------|---------------------------------------------------------------------------------------|
| `url`             | String  | None (Required)                             | API endpoint URL                                                                      |
| `type`            | String  | Inherited from `[default].api_type`         | API type, available options: "openai", "anthropic", "responses"                       |
| `model`           | String  | None (Required)                             | Model identifier on the provider's side                                               |
| `parallel`        | Integer | Inherited from `[default].parallel`         | Parallel processing capacity for this model                                           |
| `headers`         | Dict    | Inherited from `[default].headers`          | Model-specific HTTP request headers                                                   |
| `timeout`         | Float   | Inherited from `[default].timeout`          | Model-specific timeout duration for stream=true requests                            |
| `timeout_batch`   | Float   | Inherited from `[default].timeout_batch`    | Model-specific timeout duration for stream=false requests                           |
| `body_options`    | Dict    | Inherited from `[default].body_options`     | Default request options for this model, overrides all options in `[default]`. |
| `max_input_tokens` | Integer | Inherited from `[default].max_input_tokens` | Maximum input token count for this model            |
| `bytes_per_token`  | Float   | Inherited from `[default].bytes_per_token`  | Estimated UTF-8 bytes per token for this model      |
| `loop_detect_length` | Integer | Inherited from `[default].loop_detect_length` | Expected loop length (in characters) that can be detected by streaming loop detection on this model |
| `enable`           | Boolean | true                                        | Set to false to suspend scheduling of this model    |


Additional notes:
* For "openai" format, `headers` should include `Authorization`
* For "anthropic" format, `headers` should include `"X-Api-Key"` and `"anthropic-version" = "2023-06-01"`; `body_options` should include `max_tokens`
* For "responses" format, `headers` should include `Authorization`; `body_options` can be configured according to the provider documentation, e.g. `store`, `reasoning`

When referencing an uploaded file via `file_id`, some providers require additional request headers (e.g. Anthropic's file-related beta header). Model-level `headers` are merged with `[default].headers`, with model-level keys taking precedence, so such headers can be passed through here:

```toml
[api."claude-sonnet"]
url = "https://api.anthropic.com/v1/messages"
type = "anthropic"
model = "claude-sonnet-4"
headers = { "X-Api-Key" = "sk-xxx", "anthropic-version" = "2023-06-01", "anthropic-beta" = "files-api-2025-04-14" }
body_options.max_tokens = 4096
```


### 1.4 [model_tag] / [model_provider] Section
Model routing uses two configuration groups: `model_provider` groups multiple providers of the same effective model into one logical model, mainly for load balancing and availability; `model_tag` selects concrete models by cost and effect.

Business code can use tags without caring about underlying specific models, which supports flexible switching and routing. Model routing supports passing multiple tags at the same time, the system will automatically match all available models that satisfy all tags, and select the optimal model combined with input token limit and model priority. For example, passing `"code,multimodal"` will automatically select multimodal models that support code use cases, passing `"cheap,fast"` will automatically select low cost and low latency models, to adapt to all kinds of cross scenarios.

`[model_provider]` declares `logical_name = ["[api] config name", ...]`. The logical name can be used in `[model_tag]` or called directly; it shares the priority of its position, and its providers are selected by queue length and stable random ordering using `context_id` (or `client_id` when not provided). A logical name must not collide with an `[api]` config name or a tag. `[api]` models not declared here remain independently usable.

`"Tag Name" = List of strings (supports one level of nesting)`. The key is the tag name and the value is a model list; list order defines candidate priority and models in a nested list share the priority of that position. A model can be an `[api]` config/model name or a `[model_provider]` logical name. Business code can use a single tag or multiple tags separated by commas. A tag combination keeps models that satisfy all tags and selects the highest-scoring one using a combined score from tag weights, together with input token limits and model availability.

**Example:**
```toml
[model_provider]
deepseek = ["deepseek-provider1", "deepseek-provider2"]
"glm-5.3-flash" = ["glm-5.3-flash-provider1", "glm-5.3-flash-provider2"]

[model_tag]
image = [["deepseek", "glm-5.3-flash"], 'doubao-seed-2.0-pro']
fast = ['deepseek','qwen-flash']
cheap = ["doubao-seed-2.0-mini", "qwen-flash", "deepseek"]
```

**Weight Calculation:**
Model weights within a tag list are calculated by position, with earlier entries receiving higher weights. All models in a nested list share the weight of that position; tag combinations are ordered by combined score. The `rank_adjust_ratio` parameter controls the decay rate of ranking weights and defaults to 0.25.

**Global :N Syntax:**
When calling `resolve_model` or passing the module `model_name`, a single string is accepted, with multiple tags separated by commas. A trailing `:N` suffix starts from the Nth candidate and moves preceding candidates to the end. Both `:N` and `model_rank` rotate at the logical model layer and their rotations accumulate (`model_rank` incremented by 1 is equivalent to appending `:2`); after logical models are expanded into a provider list, `provider_rank` rotates that provider list. When both are non-zero, the model layer is rotated first, then the provider layer; both default to 0, meaning no rotation. When user code catches a retriable error, it can increment `model_rank` to switch to the next model, or increment `provider_rank` to switch among providers of the same model, and then retry. A non-integer suffix or an unmatched item raises `LLMNoAvailableModelError`.


### 1.5 [http] Section
Configuration for the HTTP server (`python3 -m aitoolman http`), see docs/http_server.en.md for details.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `host` | String | `"127.0.0.1"` | HTTP bind address |
| `port` | Integer | `8000` | HTTP bind port |
| `zmq_endpoint` | String | None (Optional) | Endpoint of an existing ZMQ server; when configured, remote mode is used; defaults to direct mode (the HTTP server serves directly via the configured provider details) |
| `zmq_auth_token` | String | None (Optional) | ZMQ authentication token for remote mode, required in remote mode |
| `client_tokens` | String list | None (must be non-empty) | Client Bearer token list; startup is rejected when empty |

CLI parameters `--host`/`--port`/`--zmq-endpoint`/`--auth`/`--client-token` can override this section item by item (CLI > [http] section > built-in defaults); `--client-token` is append-only.

### 1.6 Configuration Example

```toml
[server]
zmq_router_rpc = "tcp://*:5555"
zmq_pub_event = "tcp://*:5556"
zmq_auth_token = "YOUR_SECRET_TOKEN"  # Interface authentication token
zmq_manage_token = "YOUR_MANAGE_TOKEN"  # Management auth token (optional)

[default]
timeout = 10
timeout_batch = 300
max_retries = 3
parallel = 1
retry_duration = 0.5
retry_factor = 1.5
api_type = "openai"
loop_detect_length = 400

[model_tag]
"cheap" = ["doubao-seed-2.0-mini", "qwen-flash", "deepseek-v4-flash"]
"fast" = ["deepseek-v4-flash", "qwen-flash", "doubao-seed-2.0-lite"]
"creative" = ["deepseek-v4-pro", "kimi-k2.5"]
"precise" = ["Doubao-Seed-2.0-pro", "glm-5.1"]
"code" = ["glm-5.1", "qwen3.7-max", "deepseek-v4-pro", "kimi-k2.5"]
"multimodal" = ["Doubao-Seed-2.0-pro", "doubao-seed-2.0-mini", "qwen-vl"]

[api."deepseek-v4-pro"]
url = "https://api.deepseek.com/chat/completions"
type = "openai"
model = "deepseek-v4-pro"
parallel = 10
headers = {Authorization = "Bearer sk-xxx"}
body_options.thinking.type = "enabled"
body_options.reasoning_effort = "max"

[api."Doubao-Seed-2.0-pro"]
url = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
type = "openai"
model = "ep-aaa"
headers = {Authorization = "Bearer xxx"}

[api."batch-Doubao-Seed-2.0-lite"]
url = "https://ark.cn-beijing.volces.com/api/v3/batch/chat/completions"
type = "openai"
model = "ep-bbb"
parallel = 100000
headers = {Authorization = "Bearer xxx"}

[http]
host = "127.0.0.1"
port = 8000
client_tokens = ["sk-xxx"]
# zmq_endpoint = "tcp://127.0.0.1:5555"  # remote mode: connect to an existing ZMQ server
# zmq_auth_token = "YOUR_SECRET_TOKEN"   # remote mode auth token
```

## 2. Application Module Configuration (app_prompt.toml)

### 2.1 [module_default] Section
Default module configuration inherited by all modules.

| Parameter           | Type    | Default Value       | Description                                                                 |
|---------------------|---------|---------------------|-----------------------------------------------------------------------------|
| `model`             | String  | None (Recommended)  | Default model name or alias to use                                          |
| `stream`            | Boolean | false               | Whether to use streaming output                                             |
| `post_processor`    | String  | None                | Post-processor name, must be registered in the application                  |
| `options`           | Dict    | `{}`                | Default request options such as temperature, max_tokens, etc.               |

### 2.2 [module."Module Name"] Section
Specific configuration for each module, module names can be customized.

| Parameter           | Type    | Default Value                                       | Description                                                                            |
|---------------------|---------|-----------------------------------------------------|----------------------------------------------------------------------------------------|
| `description`       | String  | `''`                                                | Description text for this module                                                       |
| `model`             | String  | Inherited from `[module_default].model`             | Model name or alias used by this module                                                |
| `stream`            | Boolean | Inherited from `[module_default].stream`            | Whether this module uses streaming output                                              |
| `post_processor`    | String  | Inherited from `[module_default].post_processor`    | Post-processor for this module                                                         |
| `options`           | Dict    | Inherited from `[module_default].options`           | Request options for this module                                                        |
| `template`          | Dict    | `{}`                                                | Template configuration, must include a `user` template, optionally a `system` template |
| `tools`             | Dict    | `{}`                                                | Tool call configuration, see format details below                                      |

### 2.3 [template] Section
Global templates, can be rendered using `LLMApplication.render_template`.
```toml
[template]
"Template1" = "Template content {{text}}"
"Template2" = "Template content {{text2}}"
```

At runtime, `PromptTemplates.update_config` merges configuration by section: `[template]` and `[module]` are each merged one level deep, same-name templates are overwritten, and same-name module configurations are replaced as a whole.

### 2.4 [model_alias] Section
Application-layer model alias configuration, which is used for flexible configuration of specific models.

| Parameter | Type                    | Default Value | Description                                     |
|-----------|-------------------------|---------------|-------------------------------------------------|
| (Alias)   | String                  | None          | Maps to the actual model name or tag name       |

### 2.5 Template Syntax
Templates use Jinja2 syntax, supporting variable substitution and basic control structures.

**Available Variables:**
- Global variables defined in `app.vars`
- Keyword arguments passed when calling the module

Global and module templates (`module/{module_name}/{template_name}`) are managed and rendered by `PromptTemplates`; `LLMApplication.render_template` is its proxy, which first merges `app.vars` with the keyword arguments passed at call time (call arguments take precedence on name conflicts) and then renders.

**Example:**
```jinja2
Article Title: {{title}}
Article Content: <article>{{content}}</article>
```

### 2.6 Tool Call Configuration Format
Tool configuration uses nested TOML structure:

```toml
[module."Module Name"]
tools."Tool Name".type = "function"  # Fixed value
tools."Tool Name".description = "Tool description"

tools."Tool Name".param."Parameter Name".type = "string"  # Parameter types: string, integer, boolean, etc.
tools."Tool Name".param."Parameter Name".description = "Parameter description"
tools."Tool Name".param."Parameter Name".required = true   # Whether the parameter is required
```

### 2.7 Configuration Example
```toml
[module_default]
model = "Fast-Model"  # Using model alias
stream = false

[module.raw]
template.user = """{{content}}"""

[module.summerize]
model = "precise"  # Using model tag
template.user = """Article Title: {{title}}
Article Content: <article>{{content}}</article>
Based on the article content:
1. List arguments and key points according to the article structure
2. List cases in the article and the issues they illustrate
3. Summarize this article"""

[module.creative_writing]
model = "creative"  # Using model tag
template.user = """Please write an article about {{topic}} in {{style}} style, with approximately {{word_count}} words"""
options = {temperature = 0.8, max_tokens = 2000}

[module.code_generator]
model = "code"  # Using model tag
template.user = """Please write a code example for {{functionality}} using {{language}} language, with detailed comments"""

[module.task_adder]
model = "fast,cheap"  # Use a tag combination to filter candidates by cost and speed
stream = true
template.user = "As a schedule assistant, you can help users add to-do items. Analyze the user's instruction: if there are specific to-do items, call the tool; if not, ask the user to provide detailed information about the task. User says: {{user_input}}"

tools."add_task".type = "function"
tools."add_task".description = "Add schedule item"

tools."add_task".param."datetime".type = "string"
tools."add_task".param."datetime".description = "Date and time, e.g., 2025-12-31 12:34:56"
tools."add_task".param."datetime".required = false

tools."add_task".param."content".type = "string"
tools."add_task".param."content".description = "To-do item content"
tools."add_task".param."content".required = true
```

## 3. Usage Examples

### 3.1 Loading Configuration
```python
import aitoolman

# Load server configuration
server_config = aitoolman.load_config('llm_provider.toml')

# Load application configuration
app_config = aitoolman.load_config('app_prompt.toml')

# Create client
client = aitoolman.LLMLocalClient(server_config)

# Create application
app = aitoolman.LLMApplication(client, app_config)
```

### 3.2 Calling Modules
```python
# Call the summerize module
result = await app['summerize'](
    title="Development of Artificial Intelligence",
    content="Artificial intelligence has made breakthrough progress in recent years..."
)

# Call the task_adder module (supports tool calls)
result = await app['task_adder'](
    user_input="Meeting at 3 PM tomorrow"
)
```

### 3.3 Dynamically Adding Configuration
```python
# Dynamically add module configuration
app.add_module(ModuleConfig(...))

# Dynamically add post-processor
app.add_processor('custom_parser', lambda x: x.split('\n'))
```

## 4. Notes

1. **Model Name Consistency**: The `model` field in `app_prompt.toml` can be an `[api]` config name, a `[model_provider]` logical model name, a `[model_tag]` name, a comma-separated tag combination, or an alias defined in the `[model_alias]` section.

2. **Template Variables**: Variables used in templates must be provided during invocation, otherwise rendering will fail.

3. **Streaming Output**: When `stream=true`, output will be sent in fragments via the channel's `write` method.

4. **Tool Calls**: Tool configuration must include complete parameter definitions, otherwise parsing may fail.

5. **Model Routing**: `model_tag` selects concrete models by cost and effect; list order defines candidate priority and nested lists define equal priority. A tag combination selects the highest-scoring candidate using a combined score from tag weights.
