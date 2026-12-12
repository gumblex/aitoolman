# Changelog

## 0.11.1
### 新增
- 独立的 `PromptTemplates` 用于渲染模板文件（不含 LLM 调用）

## 0.11.0
### 新增
- `resolve_model` 新增 `provider_rank` 参数，`LLMModuleRequest` 新增 `provider_rank` 字段
- `MediaContent` 新增 `file_id` 字段，支持引用已上传的文件；`media_type` 取值扩展为 `image` / `video` / `audio` / `file`，`load_from_path` 按 MIME 一级前缀自动映射
- OpenAI Chat Completions、OpenAI Responses 与 Anthropic 协议支持 audio/file 多模态输入
- OpenAI Responses 协议支持视频输入，修正原先按图片发送的行为
- CLI `-M` 支持音频与文档文件

### 修改
- 移除 `rank_by_model`，其参数位置改为 `provider_rank`：`model_rank` 固定作用于逻辑模型层（与 `:N` 累加），`provider_rank` 作用于展开后的提供商列表

## 0.10.0
### 新增
- 新增 api type = "responses" (OpenAI Responses) 支持
- 新增 `[model_provider]` 配置，一个逻辑模型名可对应多个提供商
- 模型路由支持全局 `:N` 旋转语法（如 `"image,cheap:3"`），按模型层旋转
- `LLMModuleRequest` 新增 `rank_by_model`，用于选择 `model_rank` 按模型层或按提供商列表旋转
- provider 请求附加 `User-Agent: aitoolman/<version>`
- CLI 新增 `version` 子命令
- `LLMProviderResponse` / `LLMModuleResult` 新增 `provider_response_id`，记录提供商返回的响应 ID

### 修改
- `LLMProviderResponse` / `LLMModuleResult` 的 `response_message` 改为按输出顺序排列的 `Message` 列表
- 提高 openai/anthropic 协议兼容性
- `resolve_model` 返回提供商及其模型层评分列表；模型名与标签统一为英文逗号分隔的字符串
- 移除 `llm_provider.toml` 的 `[model_alias]` 兼容性；应用层 `[model_alias]` 保持不变
- 移除 `/N` 旋转与按标签 `tag:rank` 旋转语法
- ZMQ 服务端 `resolve_model` 响应格式变更，客户端与服务端需同步升级

## 0.9.1
### 修改
- 修改文档，反映当前项目概况
- 改进流式死循环检测算法，准确性更高。`loop_detect_length` 实际语义为“预期能检测到的循环长度（单位为字符）”

## 0.9.0
### 新增
- 流式响应内置死循环检测（模型配置 `loop_detect_length = 400`）
- 模型路由支持传入单个字符串
- 新增 OpenAI 兼容 HTTP 服务端 

### 修改
- 移除空认证令牌支持：ZMQ 服务端与客户端**必须指定 zmq_auth_token**；旧版本客户端升级需同步配置令牌

## 0.8.3
### 修改
- post_processor 返回文本为空时，退回使用推理段文本

## 0.8.2
### 修改
- 流式响应 timeout 按实际内容计时，避免部分API协议层保活

## 0.8.1
### 修改
- LLMApplication 可指定请求的 context_id
- LLMProviderManager/LLMZmqServer.cleanup 改为 close
- LLMProviderManager 自动执行 initialize，且可重复执行
- model_tag 重复时，只使用第一个权重

## 0.8.0
### 修改
- 增加 LLMProviderResponse.response_meta
- orjson 改为 msgspec；提高解析性能

## 0.7.0
### 修改
- 提高 ZeroMQ RPC 性能，修改 ZeroMQ 协议
- 提高 SSE 协议兼容性

## 0.6.2
### 新增
- `resolve_model` 支持 `tag:rank` 语法，允许动态调整标签内模型排序优先级，通过 `tag_name:rank` 格式指定标签内第 N 优先级的模型组

## 0.6.1
### 新增
- `LLMModuleRequestState` 新增 `has_response()` 和 `wait_response()` 方法，支持手动等待请求完成，便于实现并发、中断、自定义后处理等场景。

### 修改
- `LLMApplication.call` 现在分解为 `send_request` + `wait_response` + `post_process` 三个步骤，可手动调用以进行更细粒度的控制。
- 修复模型路由权重计算中的浮点精度问题

## 0.6.0
### 修改
- 提高 ZeroMQ RPC 性能，修改 ZeroMQ 协议
- 提高 SSE 解析性能

## 0.5.6
### 修改
- 提高 resolve_model 性能（估算 token 数）
- 修复 ZeroMQ 报错问题

## 0.5.5
### 新增
- 模型配置中，新增 `timeout_batch` 为批量请求（stream=False）的网络活动超时

### 修改
- resolve_model 路由算法：权重排序后，相同权重的多个模型，按等待队列长度、按 `context_id` 稳定随机排序，保证模型可用性、服务端缓存可用 
- 模型配置中，`timeout` 改为流式请求（stream=True）的网络活动超时

## 0.5.4
### 新增
- 模型配置文件中 `[model_tag]` 支持相同权重的多个模型随机选择，可用于轮流使用多个提供商的相同（类似）模型。

## 0.5.3
### 新增
- 新增 LLMClient.cancel_all

## 0.5.2
### 修改
- workflow.release_worker 支持在最外层使用（无动作）
- 修复模型默认配置项读取
- render_direct_request 去除空白
- 修改 manage 命令行工具

## 0.5.1
### 新增
- LLMModuleRequest 增加 model_rank 参数，选择第几个候选模型

### 修改
- resolve_model 均返回所有候选模型列表 `List[str]`

## 0.5.0

### 新增
- 新增模型路由能力：
  - 应用层（LLMApplication）：对LLMModuleRequest支持自动解析模型
  - 传输层（LLMClient）：新增`list_models`/`resolve_model`相关接口
  - 配置：支持`[model_tag]`标签配置，兼容原有`[model_alias]`，可按标签优先级、输入Token数自动选择最优模型
- 新增配置热更新与运维管理能力：传输层（LLMClient）支持运行时修改模型配置、标签、启停状态，ZMQ接口新增`zmq_manage_token`管理权限token认证

### 修改
- postprocess.parse_xml 移动到独立的库 [fix-llm-xml](https://pypi.org/project/fix-llm-xml/)；函数改为直接导入
- `LLMModuleRequest` 及提示词配置文件支持传入模型名/标签/别名列表，LLMApplication.call/render_direct_request 接口自动解析真实模型名称
- 修改ZeroMQ认证协议，改连接时认证为每次调用认证

## 0.4.4

### 修改
- postprocess.parse_xml 支持 xmltodict 其他参数

## 0.4.3

### 新增
- LLMWorkflow 支持 `async with self.workflow.release_worker()` 暂时释放资源，避免低并行度时被嵌套任务卡住

### 修改
- 将 LLMClient mock 测试移入主代码包
- 修复 provider 中 FinishReason 为空的问题
- 将 get_id 实现改为 Ksuid

## 0.4.2

### 修改
- 完善LLMMonitor日志 

## 0.4.1

### 新增
- ChannelDemux 通道拆分

### 修改
- 修复 PUB 接口 response_message 格式

## 0.4.0

### 修改
- 重构 LLMWorkflow，取消自结果倒推依赖的 DAG 调度模式，实现自开始节点串行执行的逻辑：已知开始的 Task，具体执行路径动态决定（或预先通过创建所有的 Task 直接连接在一起实现固定路径），直到结束。
- 修复 anthropic 格式调用问题

## 0.3.2

### 修改
- 重构 LLMWorkflow.start/run
- 代码编辑器支持图片，支持递归文件夹，增加长文件、异常文件过滤

## 0.3.1

### 修改
- 修复 LLMZmqClient 的结束符

## 0.3.0

### 新增
- 原测试中的代码编辑功能集成到命令行工具子命令 code-edit
- XML 解析支持（不规范的）嵌套 CDATA 块

### 修改
- Channel 类重构，从多通道改为单通道，用 topic='reasoning'/'response' 标识推理、回复内容
- LLMApplication 不再管理通道，如需LLM实时输出需传入 ChannelWriter 实例
- 统一命令行工具中的参数名称

## 0.2.1

### 新增
- TextFragmentChannel.write_whole_message
- LLMModuleRequest.post_processor
- `app_prompt.toml` 支持应用层的模型别名

### 修改
- 配置文件：api.name.body_options 覆盖 default.body_options 所有选项
- 示例客户端（python -maitoolman client）参数修改
- Message.media_content 改为传入 `Optional[List[MediaContent]]`
- LLMDirectRequest/LLMModuleRequest.post_processor 支持直接传入（同步/异步）函数
- 修复 ChannelCollector 乱序问题
- 提高 API 兼容性
- 文档中 LLM 提供商配置文件默认名称改为 `llm_provider.toml`

## 0.2.0

### 新增
- 安全：新增 ZeroMQ 接口认证功能，支持通过配置 `zmq_auth_token` 实现客户端认证
- 新增工作流模块（workflow）
  - Task：任务基类
  - LLMTask：包装调用LLM的任务及前后处理逻辑，支持工具调用（Agent）、工具调用作为意图识别
  - LLMWorkflow：任务调度器，支持DAG（有向无环图）拓扑调度、并行任务执行。两种运行模式：
    1. 通过 run，在 Task 中设置 next_task，串行执行工作流
    2. 用 add_task 生成嵌套任务，用 wait_tasks 等待任务完成
- LLMDirectRequest：应用层 LLM 实际请求对象
- LLMApplication
  - has_template：模板是否存在
  - add_module：从 ModuleConfig 配置动态添加模块
  - render_direct_request：根据 LLMModuleRequest 渲染真实的 LLMDirectRequest 请求
  - call：直接传入 LLMDirectRequest/LLMModuleRequest 发送 LLM 请求
- 模块调用支持直接指定模型名
- 模块配置新增 `description` 字段，支持添加模块描述文本

### 修改
- 请求、响应模型调整：
  - 网络层：LLMProviderRequest（原 LLMRequest），LLMProviderResponse（原 LLMResponse）
  - 应用层：LLMDirectRequest，LLMModuleRequest，LLMModuleResult
- 模块调用方式从属性访问（`app.module_name`）改为下标访问（`app['module_name']`）
- 后处理器支持异步函数
- ZeroMQ 协议优化：新增错误消息类型，优化认证流程与超时处理
- model 中对象根据实际用途，改为 typing.NamedTuple
- LLMModuleResult.call 改为 LLMModuleResult.run_tool_calls，改为返回所有上下文
- LLMFormatStrategy 负责序列化/反序列化 Message 对象

### 删除
- 原 LLMModule 实现合并至 LLMApplication，不再有单独一层 LLMModule
- 移除未实现的 `save_context` 配置
- 移除 `LLMApplication.init_all_modules` 方法，初始化时载入所有 ModuleConfig
- 暂时移除未完整实现的 Websocket 支持

## 0.1.x

原始设计
