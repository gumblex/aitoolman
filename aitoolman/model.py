import enum
import json
import typing
import base64
import asyncio
import inspect
import mimetypes
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Union, Callable

from .channel import ChannelWriter, NullChannel
from .util import get_id


class LLMError(RuntimeError):
    pass


class LLMRetriableError(LLMError):
    """LLM Request errors that should be retried"""
    pass


class LLMProviderConfigError(LLMError):
    """Provider config errors"""
    pass


class LLMNoAvailableModelError(LLMProviderConfigError):
    """Error when no available model is found"""
    pass


class LLMPermissionDeniedError(LLMProviderConfigError):
    """Error when permission denied"""
    pass


class LLMLengthLimitError(LLMRetriableError):
    """Error when response reaches length limit"""
    pass


class LLMContentFilterError(LLMRetriableError):
    """Error when content is filtered"""
    pass


class LLMApiRequestError(LLMRetriableError):
    """Error with the request"""
    pass


class LLMResponseFormatError(LLMRetriableError):
    """Error with response format"""
    pass


class LLMApplicationError(LLMError):
    """Application code error"""
    pass


class LLMCancelledError(LLMError):
    """Error when request is cancelled"""
    pass


class LLMUnknownError(LLMError):
    """Error for unknown finish reasons"""
    pass


class MediaContent(typing.NamedTuple):
    """多媒体内容"""
    # image/video/audio/file
    media_type: str
    # 按以下优先顺序
    # 1. raw_value
    raw_value: Optional[Dict] = None
    # 2. data+mime_type
    data: Optional[bytes] = None
    mime_type: Optional[str] = None
    # 3. file_id
    file_id: Optional[str] = None
    # 4. filename
    filename: Optional[str] = None
    # 5. url
    url: Optional[str] = None
    options: Optional[Dict] = None

    def __repr__(self):
        result = 'MediaContent(%r' % self.media_type
        if self.raw_value:
            result += ', raw_value=...)'
        elif self.mime_type:
            result += ', mime_type=%r)' % self.mime_type
        elif self.file_id:
            result += ', file_id=%r)' % self.file_id
        elif self.filename:
            result += ', filename=%r)' % self.filename
        elif self.url:
            result += ', url=%r)' % self.url
        else:
            result += ')'
        return result

    def to_dict(self) -> Dict[str, Any]:
        """将MediaContent对象序列化为字典"""
        result = {
            "raw_value": self.raw_value,
            "media_type": self.media_type,
            "mime_type": self.mime_type,
            "file_id": self.file_id,
            "filename": self.filename,
            "url": self.url,
            "options": self.options
        }
        if self.data is not None:
            result["data"] = base64.b64encode(self.data).decode('utf-8')
        return {k: v for k, v in result.items() if v is not None}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MediaContent":
        """从字典反序列化为MediaContent对象"""
        bytes_data = None
        if "data" in data and isinstance(data["data"], str):
            bytes_data = base64.b64decode(data["data"])

        # 创建MediaContent对象
        return cls(
            raw_value=data.get("raw_value"),
            media_type=data["media_type"],
            data=bytes_data,
            mime_type=data.get("mime_type"),
            file_id=data.get("file_id"),
            filename=data.get("filename"),
            url=data.get("url"),
            options=data.get("options")
        )

    @classmethod
    def load_from_path(cls, path: str) -> "MediaContent":
        with open(path, 'rb') as file:
            file_data = file.read()
        mime_type, _ = mimetypes.guess_type(path)
        media_type = 'file'
        if mime_type:
            prefix = mime_type.split('/', 1)[0]
            if prefix in ('image', 'video', 'audio'):
                media_type = prefix
        return cls(
            media_type=media_type,
            data=file_data,
            mime_type=mime_type
        )


class MessageRole(enum.Enum):
    system = 'system'
    user = 'user'
    assistant = 'assistant'
    tool = 'tool'


class Message(typing.NamedTuple):
    """给LLM发送的消息"""
    role: Optional[str] = None
    content: Optional[str] = None
    media_content: Optional[List[MediaContent]] = None
    reasoning_content: Optional[str] = None
    tool_call_id: Optional[str] = None
    # 跟提供商有关的原始值，忽略所有上述字段
    raw_value: Optional[Dict] = None

    @classmethod
    def from_content(
            cls,
            content: Union[str, Dict],
            role: Optional[str] = MessageRole.user.value,
            media_content: Optional[List[MediaContent]] = None
    ):
        if isinstance(content, dict):
            return cls(raw_value=content)
        else:
            return cls(
                role=role, content=content,
                media_content=media_content
            )

    def to_dict(self) -> Dict[str, Any]:
        """将Message对象序列化为字典"""
        d = {
            "role": self.role,
            "content": self.content,
            "media_content": [m.to_dict() for m in self.media_content] if self.media_content else None,
            "reasoning_content": self.reasoning_content,
            "tool_call_id": self.tool_call_id,
            "raw_value": self.raw_value
        }
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """从字典反序列化为Message对象"""
        return cls(
            role=data.get("role"),
            content=data.get("content"),
            media_content=(
                [MediaContent.from_dict(m) for m in data["media_content"]]
                if data.get("media_content") else None
            ),
            reasoning_content=data.get("reasoning_content"),
            tool_call_id=data.get("tool_call_id"),
            raw_value=data.get("raw_value"),
        )


class ModelInfo(typing.NamedTuple):
    """模型元数据"""
    name: str                  # 真实模型名（api配置段的键名）
    url: str
    model: str
    parallel: int              # 模型并行度配置
    timeout: float             # 超时时间
    timeout_batch: float        # 批量请求超时时间
    api_type: str              # API格式：openai/anthropic
    body_options: Dict[str, Any] # 模型请求默认参数
    max_input_tokens: int      # 支持的最大输入Token数
    bytes_per_token: float     # 单Token对应的UTF-8字节数估算值
    tags: Dict[str, float]     # 关联的所有标签及对应权重


class ToolCall(typing.NamedTuple):
    """LLM回复的工具调用请求"""
    name: str
    arguments_text: str
    arguments: Optional[Dict[str, Any]] = None
    id: Optional[str] = None
    type: str = 'function'

    @classmethod
    def new(cls, _tool_name: str, /, **kwargs):
        return cls(
            name=_tool_name,
            arguments_text=json.dumps(kwargs, ensure_ascii=False),
            arguments=kwargs,
            id=get_id(),
            type='function'
        )

    def __str__(self):
        return '%s(%s)' % (
            self.name,
            ', '.join('%s=%r' % (k, v) for k, v in self.arguments.items()) if self.arguments else self.arguments_text
        )


@dataclass
class LLMProviderResponse:
    """LLM网络层返回类，用于包装模型提供商的应答"""
    client_id: str
    context_id: Optional[str]
    request_id: str
    model_name: str
    stream: bool

    # 响应时间
    start_time: Optional[float] = None
    queue_time: Optional[float] = None
    queue_length: Optional[int] = None
    # 第一条响应时间
    time_to_first_token: Optional[float] = None
    # http 发送-完整响应时间
    total_response_time: Optional[float] = None

    # 响应内容
    provider_response_id: Optional[str] = None
    response_text: str = ""
    response_reasoning: str = ""
    response_tool_calls: List[ToolCall] = field(default_factory=list)
    response_meta: Dict[str, Any] = field(default_factory=dict)

    # 完成信息
    finish_reason: Optional[str] = None
    error_text: Optional[str] = None
    prompt_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None

    # 完整请求/响应数据
    response_message: List[Message] = field(default_factory=list)

    def raise_for_status(self):
        FinishReason.raise_for_status(self.finish_reason, self.error_text)


@dataclass
class LLMProviderRequest:
    """LLM网络层请求类，用于包装向模型提供商发送的请求"""
    client_id: str
    context_id: Optional[str]
    request_id: str
    model_name: str
    messages: List[Message]
    tools: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    options: Dict[str, Any] = field(default_factory=dict)
    stream: bool = False
    output_channel: ChannelWriter = field(default_factory=NullChannel)
    is_cancelled: bool = False
    response: asyncio.Future[LLMProviderResponse] = field(default_factory=asyncio.Future)


class FinishReason(enum.Enum):
    # 提供商原因
    # 模型输出自然结束
    stop = "stop"
    # 长度限制
    length = "length"
    # 内容审核
    content_filter = "content_filter"
    # 调用了工具
    tool_calls = "tool_calls"

    # 本地原因
    # 请求错误
    error_request = "error: request"
    # 返回格式错误
    error_format = "error: format"
    # 应用程序代码错误
    error_app = "error: application"
    # 取消
    cancelled = "cancelled"

    # 未知：不应该出现
    unknown = "unknown"

    @staticmethod
    def raise_for_status(finish_reason: Optional[str], error_text: Optional[str] = None):
        """Raise appropriate error if the response indicates failure"""
        if not finish_reason:
            return

        # Get the enum value for comparison
        try:
            finish_reason_enum = FinishReason(finish_reason)
        except ValueError:
            raise LLMUnknownError(f"Unrecognized finish reason: {finish_reason}")

        if finish_reason_enum == FinishReason.stop:
            return
        elif finish_reason_enum == FinishReason.tool_calls:
            return
        elif finish_reason_enum == FinishReason.length:
            raise LLMLengthLimitError(error_text or "Response reached length limit")
        elif finish_reason_enum == FinishReason.content_filter:
            raise LLMContentFilterError(error_text or "Content filtered")
        elif finish_reason_enum == FinishReason.error_request:
            raise LLMApiRequestError(error_text or "Request error")
        elif finish_reason_enum == FinishReason.error_format:
            raise LLMResponseFormatError(error_text or "Format error")
        elif finish_reason_enum == FinishReason.error_app:
            raise LLMApplicationError(error_text or "Application error")
        elif finish_reason_enum == FinishReason.cancelled:
            raise LLMCancelledError(error_text or "Request cancelled")
        elif finish_reason_enum == FinishReason.unknown:
            raise LLMUnknownError(error_text or "Unknown error")
        else:
            raise LLMUnknownError(f"Unrecognized finish reason: {finish_reason}")


class LLMDirectRequest(typing.NamedTuple):
    """应用层实际请求参数"""
    # 实际模型名称
    model_name: str
    messages: List[Message]
    tools: Optional[Dict[str, Dict[str, Any]]] = None
    options: Optional[Dict[str, Any]] = None
    stream: bool = False
    output_channel: Optional[ChannelWriter] = None
    post_processor: Union[str, Callable[[str], Any], None] = None


class LLMModuleRequest(typing.NamedTuple):
    """应用层模板请求参数（模块配置）"""
    module_name: str
    template_params: Dict[str, Any]
    # 模型名称或模型标签（可含全局 :N 旋转后缀）
    model_name: Optional[str] = None
    model_rank: int = 0
    provider_rank: int = 0
    context_messages: List[Message] = []
    media_content: Optional[List[MediaContent]] = None

    # 覆盖原始配置
    tools: Optional[Dict[str, Dict[str, Any]]] = None
    options: Optional[Dict[str, Any]] = None
    stream: Optional[bool] = None
    output_channel: Optional[ChannelWriter] = None
    post_processor: Union[str, Callable[[str], Any], None] = None


@dataclass
class LLMModuleResult:
    """应用层（模板）请求结果"""
    model_name: str
    module_name: Optional[str]
    # 实际请求参数
    request: LLMDirectRequest
    post_processor: Optional[str] = None
    # 原始响应
    provider_response_id: Optional[str] = None
    response_text: str = ""
    response_reasoning: str = ""
    # 处理后的结果
    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    # 状态信息
    status: FinishReason = FinishReason.stop
    error_text: Optional[str] = None
    # 原始模板参数
    request_params: Dict[str, Any] = field(default_factory=dict)
    # 原始响应（用于拼接上下文）
    response_message: List[Message] = field(default_factory=list)
    # 后处理结果
    data: Any = None

    @classmethod
    def from_response(cls, request: LLMDirectRequest, response: LLMProviderResponse) -> "LLMModuleResult":
        """从 LLMProviderResponse 转换为 LLMModuleResult"""
        return cls(
            model_name=response.model_name,
            module_name=None,
            request=request,
            post_processor=(str(request.post_processor) if request.post_processor is not None else None),
            # 原始响应字段直接映射
            provider_response_id=response.provider_response_id,
            response_text=response.response_text,
            response_reasoning=response.response_reasoning,
            # 初始处理后的文本暂等同于原始响应（后续可按需重写）
            text=response.response_text,
            # 将工具调用列表转换为 工具名→ToolCall 的字典
            tool_calls=response.response_tool_calls,
            # 转换 finish_reason 为 FinishReason 枚举（None 时使用默认值 stop）
            status=(
                FinishReason(response.finish_reason)
                if response.finish_reason is not None else FinishReason.stop
            ),
            # 错误信息直接映射
            error_text=response.error_text,
            # 原始响应消息直接映射
            response_message=response.response_message
        )

    def raise_for_status(self):
        FinishReason.raise_for_status(self.status.value, self.error_text)

    async def run_tool_calls(self, fn_map: Dict[str, Callable]) -> Optional[LLMDirectRequest]:
        """Execute tool calls using the provided function map, and return next request.

        Args:
            self: LLMModuleResult object
            fn_map: Dictionary mapping tool names to callable functions

        Returns:
            LLMDirectRequest for next request.

        Raises:
            LLMError: raise_for_status()
            LLMResponseFormatError: tool not found
        """
        self.raise_for_status()
        if not self.tool_calls:
            return None

        context = list(self.request.messages)
        if self.response_message:
            context.extend(self.response_message)

        for tool_call in self.tool_calls:
            tool_name = tool_call.name
            if tool_name not in fn_map:
                raise LLMResponseFormatError(f"Tool '{tool_name}' not found in function map.")

            func = fn_map[tool_name]
            # Call function with arguments if present
            if tool_call.arguments:
                result = func(**tool_call.arguments)
            else:
                result = func()
            if inspect.isawaitable(result):
                result = await result
            context.append(Message(
                role=MessageRole.tool.value,
                content=str(result),
                tool_call_id=tool_call.id,
            ))

        original_req = self.request
        return LLMDirectRequest(
            model_name=original_req.model_name,
            messages=context,
            tools=original_req.tools,
            options=original_req.options,
            stream=original_req.stream,
            output_channel=original_req.output_channel,
            post_processor=original_req.post_processor,
        )


class LLMModuleRequestState(typing.NamedTuple):
    """应用层请求响应（中间结果）"""
    module_request: Optional[LLMModuleRequest]
    direct_request: LLMDirectRequest
    provider_request: LLMProviderRequest

    def has_response(self) -> bool:
        return self.provider_request.response.done()

    async def wait_response(self) -> LLMProviderResponse:
        return await self.provider_request.response


__all__ = [
    "LLMError",
    "LLMRetriableError",
    "LLMProviderConfigError",
    "LLMNoAvailableModelError",
    "LLMPermissionDeniedError",
    "LLMLengthLimitError",
    "LLMContentFilterError",
    "LLMApiRequestError",
    "LLMResponseFormatError",
    "LLMApplicationError",
    "LLMCancelledError",
    "LLMUnknownError",
    "MediaContent",
    "MessageRole",
    "Message",
    "ModelInfo",
    "ToolCall",
    "LLMProviderResponse",
    "LLMProviderRequest",
    "FinishReason",
    "LLMDirectRequest",
    "LLMModuleRequest",
    "LLMModuleResult",
    "LLMModuleRequestState",
]
