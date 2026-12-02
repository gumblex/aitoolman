import os
import time
import asyncio
import logging
import sqlite3
import datetime
import textwrap
from typing import Optional, List, Dict, Any, Tuple

import msgspec
import zmq
import zmq.asyncio

from . import util
from . import model as _model
from . import zmqprotocol
from .model import LLMProviderRequest, LLMProviderResponse, LLMApiRequestError, LLMApplicationError, ToolCall, Message, ModelInfo
from .channel import ChannelWriter, ChannelEvent
from .client import LLMClient

logger = logging.getLogger(__name__)

class LLMZmqClient(LLMClient):
    zmq_timeout = 10.0

    def __init__(self, router_endpoint: str, auth_token: str, ctx: Optional[zmq.asyncio.Context] = None):
        super().__init__()
        self.router_endpoint = router_endpoint
        if not auth_token:
            raise ValueError("auth_token is required: please specify a non-empty ZeroMQ auth token")
        self.auth_token: bytes = auth_token.encode('utf-8')
        if ctx is not None:
            self.ctx = ctx
            self._owns_ctx = False
        else:
            self.ctx = zmq.asyncio.Context()
            self._owns_ctx = True
        self.socket = self.ctx.socket(zmq.DEALER)
        self.socket.setsockopt_string(zmq.IDENTITY, self.client_id)
        self.active_requests: Dict[str, LLMProviderRequest] = {}  # request_id -> LLMProviderRequest
        self.listener_task: Optional[asyncio.Task] = None
        self.connected = False
        self._rpc_futures: Dict[str, asyncio.Future] = {}

    async def connect(self):
        """连接服务器并启动监听"""
        if self.connected:
            return
        self.socket.connect(self.router_endpoint)
        self.listener_task = asyncio.create_task(self.listen_responses())
        self.connected = True
        logger.info(f"Connected to {self.router_endpoint}")

    async def initialize(self):
        await self.connect()

    async def close(self):
        """关闭客户端"""
        if not self.connected:
            return
        # 取消所有活跃请求
        for request_id in list(self.active_requests.keys()):
            await self.cancel(request_id)
        # 清理RPC futures
        for future in self._rpc_futures.values():
            if not future.done():
                future.cancel()
        self._rpc_futures.clear()
        # 停止监听
        if self.listener_task:
            self.listener_task.cancel()
            try:
                await self.listener_task
            except asyncio.CancelledError:
                pass
        # 清理资源
        self.socket.close()
        if self._owns_ctx:
            self.ctx.term()
        self.connected = False
        logger.debug("Client closed")

    async def _send_message(self, msg_type: str, payload: Any) -> None:
        """封装发送ZMQ多帧消息
        Args:
            msg_type: 消息类型
            payload: zmqprotocol 载荷 Struct
        """
        await self.socket.send_multipart([
            b'',
            self.auth_token,
            msg_type.encode('utf-8'),
            util.encode_message(payload)
        ])

    async def listen_responses(self):
        """监听服务器响应"""
        channel_write_decoder = msgspec.json.Decoder(List[zmqprotocol.ZmqChannelMessageBuffer])
        while self.connected:
            try:
                message = await self.socket.recv_multipart()
                if len(message) != 3:
                    logger.error(f"Invalid response format, please upgrade: {len(message)} parts")
                    continue

                msg_type = message[1].decode('utf-8')

                if msg_type == 'channel_write':
                    buffers = channel_write_decoder.decode(message[2])
                    for buffer in buffers:
                        request = self.active_requests.get(buffer.request_id)
                        if not request:
                            logger.warning(f"channel_write for unknown request {buffer.request_id}")
                            continue
                        if request.output_channel is None:
                            # 阻塞调用可不提供输出通道：跳过通道事件转发
                            continue
                        for text in buffer.text:
                            await request.output_channel.write(ChannelEvent(topic=buffer.topic, data=text))
                    continue

                try:
                    json_data = zmqprotocol.decode_server_payload(msg_type, message[2])
                except (ValueError, msgspec.DecodeError):
                    logger.warning(f"Invalid response, please upgrade. Type: {msg_type}", exc_info=True)
                    continue

                if isinstance(json_data, zmqprotocol.RpcResponsePayload):
                    self.handle_rpc_response(json_data.request_id, json_data)
                    continue
                elif isinstance(json_data, zmqprotocol.ErrorResponsePayload):
                    logger.error(f"Server error: {json_data.error}")
                    continue

                request_id = json_data.request_id
                request = self.active_requests.get(request_id)
                if not request:
                    logger.warning(f"Response for unknown request {request_id}")
                    continue

                if isinstance(json_data, zmqprotocol.ResponsePayload):
                    await self.handle_response(request, json_data)
                elif isinstance(json_data, zmqprotocol.CancelAckPayload):
                    await self.handle_cancel_ack(request)
                else:
                    logger.warning(f"Unknown response type: {msg_type}")
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in listener task")

    async def handle_response(self, request: LLMProviderRequest, payload: zmqprotocol.ResponsePayload):
        """处理完整响应"""
        response_data = payload.response
        # 构造LLMResponse
        if (request.output_channel is not None
                and not response_data['response_text']
                and not response_data['response_reasoning']):
            await request.output_channel.write(ChannelEvent('reasoning', None))
            await request.output_channel.write(ChannelEvent('response', None))
        response_message = response_data.get('response_message') or []
        if isinstance(response_message, dict):
            response_message = [Message.from_dict(response_message)]
        else:
            response_message = list(map(Message.from_dict, response_message))
        response = LLMProviderResponse(
            client_id=response_data['client_id'],
            context_id=response_data['context_id'],
            request_id=response_data['request_id'],
            model_name=response_data['model_name'],
            stream=response_data['stream'],
            start_time=response_data['start_time'],
            queue_time=response_data['queue_time'],
            queue_length=response_data['queue_length'],
            time_to_first_token=response_data['time_to_first_token'],
            total_response_time=response_data['total_response_time'],
            response_text=response_data['response_text'],
            response_reasoning=response_data['response_reasoning'],
            response_tool_calls=[ToolCall(**tc) for tc in (response_data['response_tool_calls'] or [])],
            response_meta=response_data.get('response_meta') or {},
            finish_reason=response_data['finish_reason'],
            error_text=response_data['error_text'],
            prompt_tokens=response_data['prompt_tokens'],
            cached_tokens=response_data.get('cached_tokens'),
            completion_tokens=response_data['completion_tokens'],
            provider_response_id=response_data.get('provider_response_id'),
            response_message=response_message
        )
        try:
            request.response.set_result(response)
        except asyncio.InvalidStateError:
            logger.warning("[%s] request cancelled, drop response", request.request_id)
        del self.active_requests[request.request_id]

    async def handle_cancel_ack(self, request: LLMProviderRequest):
        """处理取消确认"""
        request.is_cancelled = True
        del self.active_requests[request.request_id]
        logger.info("[%s] Request cancelled", request.request_id)

    async def request(
            self,
            model_name: str,
            messages: List[Message],
            tools: Optional[Dict[str, Dict[str, Any]]] = None,
            options: Optional[Dict[str, Any]] = None,
            stream: bool = False,
            context_id: Optional[str] = None,
            output_channel: Optional[ChannelWriter] = None
    ) -> LLMProviderRequest:
        """发送LLM请求（实现LLMClient抽象方法）"""
        if not self.connected:
            raise RuntimeError("Client not connected")

        # 构造LLMRequest
        request = self.make_request(
            model_name, messages, tools, options, stream,
            context_id, output_channel
        )
        self.active_requests[request.request_id] = request

        # 发送请求消息
        await self._send_message(
            'request',
            zmqprotocol.RequestPayload(
                client_id=request.client_id,
                context_id=request.context_id,
                request_id=request.request_id,
                model_name=request.model_name,
                messages=[m.to_dict() for m in request.messages],
                tools=request.tools,
                options=request.options,
                stream=request.stream
            )
        )
        return request

    async def cancel(self, request_id: str):
        """取消指定请求（实现LLMClient抽象方法）"""
        if not self.connected:
            raise RuntimeError("Client not connected")

        request = self.active_requests.get(request_id)
        if not request:
            logger.warning("[%s] Request not found", request_id)
            return

        # 发送取消消息
        await self._send_message(
            'cancel',
            zmqprotocol.CancelPayload(
                client_id=self.client_id,
                request_id=request_id
            )
        )
        await request.output_channel.write_complete()

    async def cancel_all(self, context_id: Optional[str] = None):
        """取消当前客户端的所有请求"""
        if not self.connected:
            raise RuntimeError("Client not connected")

        await self._send_message(
            'cancel_all',
            zmqprotocol.CancelAllPayload(
                client_id=self.client_id,
                context_id=context_id
            )
        )
        for req in self.active_requests.values():
            try:
                await req.output_channel.write_complete()
            except asyncio.TimeoutError:
                continue


    async def audit_event(self, context_id: str, event_type: str, **kwargs):
        if not self.connected:
            raise RuntimeError("Client not connected")

        await self._send_message(
            'audit_event',
            zmqprotocol.AuditEventPayload(
                client_id=self.client_id,
                context_id=context_id,
                event_type=event_type,
                data=kwargs,
                timestamp=time.time()
            )
        )

    async def _send_rpc(self, method: str, kwargs: Dict[str, Any]) -> Any:
        """发送RPC请求并等待响应"""
        if not self.connected:
            raise RuntimeError("Client not connected")

        request_id = util.get_id()
        future = asyncio.Future()
        self._rpc_futures[request_id] = future

        await self._send_message(
            'rpc',
            zmqprotocol.RpcPayload(
                request_id=request_id,
                method=method,
                kwargs=kwargs
            )
        )

        try:
            return await asyncio.wait_for(future, timeout=self.zmq_timeout)
        except asyncio.TimeoutError:
            self._rpc_futures.pop(request_id, None)
            raise TimeoutError("RPC request timeout")

    def handle_rpc_response(self, request_id: str, payload: zmqprotocol.RpcResponsePayload):
        """处理RPC响应"""
        future = self._rpc_futures.pop(request_id, None)
        if future and not future.done():
            try:
                if payload.error_type is not None:
                    error_type = payload.error_type
                    error_msg = payload.error_text
                    if hasattr(_model, error_type):
                        future.set_exception(getattr(_model, error_type)(error_msg))
                    else:
                        future.set_exception(RuntimeError(error_msg))
                else:
                    future.set_result(payload.result)
            except asyncio.InvalidStateError:
                logger.warning("[%s] request cancelled, drop response", request_id)

    async def list_models(self, tag: Optional[str] = None) -> List[ModelInfo]:
        """异步列出匹配的可用模型"""
        result = await self._send_rpc('list_models', {'tag': tag})
        return [ModelInfo(**info) for info in result]

    async def list_tags(self) -> Dict[str, List[ModelInfo]]:
        """异步列出 [model_tag] 配置的所有标签及其模型信息"""
        result = await self._send_rpc('list_tags', {})
        return {tag: [ModelInfo(**info) for info in models]
                for tag, models in result.items()}

    async def resolve_model(
            self,
            tags: str,
            messages: Optional[List[Message]] = None,
            context_id: Optional[str] = None,
            model_rank: int = 0,
            provider_rank: int = 0
    ) -> List[Tuple[str, float]]:
        """异步解析模型"""
        kwargs = {
            'tags': tags,
            'context_id': context_id or self.client_id,
            'model_rank': model_rank,
            'provider_rank': provider_rank
        }
        if messages is not None:
            kwargs['messages'] = [m.to_dict() for m in messages]
        try:
            result = await self._send_rpc('resolve_model', kwargs)
        except TimeoutError:
            raise LLMApiRequestError("resolve_model RPC request timeout")
        candidates = []
        for item in result:
            if isinstance(item, str):
                # compatible with < 0.10.0
                candidates.append((item, 0.0))
            else:
                candidates.append((item[0], item[1]))
        return candidates

    async def update_config(self, new_config: Dict[str, Any]):
        await self._send_rpc('update_config', {'new_config': new_config})

    async def update_api_config(self, model_name: str, model_config: Dict[str, Any]):
        await self._send_rpc('update_api_config', {'model_name': model_name, 'model_config': model_config})

    async def change_api_status(self, model_name: str, enabled: bool):
        await self._send_rpc('change_api_status', {'model_name': model_name, 'enabled': enabled})

    async def update_model_tag(self, tag: str, models: List[str]):
        await self._send_rpc('update_model_tag', {'tag': tag, 'models': models})

    async def update_model_provider(self, provider_name: str, providers: List[str]):
        await self._send_rpc('update_model_provider', {'provider_name': provider_name, 'providers': providers})


class LLMMonitor:
    """LLM请求监控器，用于监控aitoolman的请求和审计事件"""

    def __init__(self, pub_endpoint: str, pub_type: str = 'bind', verbose: bool = False):
        """
        初始化监控器

        Args:
            pub_endpoint: ZeroMQ PUB端点地址
            verbose: 是否打印详细内容
        """
        self.pub_endpoint = pub_endpoint
        self.pub_type = pub_type
        self.verbose = verbose
        self.ctx = zmq.Context()
        self.socket = self.ctx.socket(zmq.SUB)
        self.running = False

    def on_llm_request(self, data: Dict[str, Any]):
        """处理LLM请求审计消息"""
        client_id = data.get('client_id', '')
        context_id = data.get('context_id', '')
        short_request_id = data['request_id'][-4:]
        context_line = []

        if self.verbose:
            separator = '=' * 20
            # 2. 工具名称列表（如有）
            request_tools = data.get('request_tools', {})
            if request_tools:
                logger.info("%s  [Tools] %s", short_request_id, ', '.join(request_tools.keys()))

            # 3. 前序消息（除最后一条）
            request_messages = data.get('request_messages', [])
            if len(request_messages) > 1:
                ctx = [
                    '%s(%s)' % (msg.get('role'), len(msg.get('content', '')))
                    for msg in request_messages[:-1]
                ]
                logger.info("%s  [Context] %s", short_request_id, ', '.join(ctx))

            # 4. 最后一条请求消息
            if request_messages:
                last_msg = request_messages[-1]
                role = last_msg.get('role', 'unknown')
                counts = {'image': 0, 'video': 0, 'audio': 0, 'file': 0}
                for msg in request_messages:
                    for media in msg.get('media_content') or []:
                        media_type = media.get('media_type')
                        if media_type in counts:
                            counts[media_type] += 1
                context_line.append('%d message' % len(request_messages))
                for media_type in ('image', 'video', 'audio', 'file'):
                    if counts[media_type]:
                        context_line.append('%d %s' % (counts[media_type], media_type))
                logger.info("%s  [Request] role=%s %s\n%s",
                            short_request_id, role, separator, last_msg.get('content', ''))
                logger.info("%s  [/Request] %s", short_request_id, separator)

            # 5. 最后一条响应
            response_text = data.get('response_text', '')
            response_reasoning = data.get('response_reasoning', '')
            error_text = data.get('error_text', '')
            response_tool_calls = data.get('response_tool_calls', [])

            if error_text:
                logger.info("%s  [Error] %s", short_request_id, error_text)
            if response_tool_calls:
                tc_repr = ['%s(%s)' % (
                    tc.name,
                    ', '.join(
                        '%s=%r' % (k, v) for k, v in tc['arguments'].items()
                        ) if tc['arguments'] else tc.get('arguments_text')
                ) for tc in response_tool_calls]
                logger.info("%s  [Tool Calls] %s", short_request_id, ', '.join(tc_repr))
            if response_reasoning:
                logger.info("%s  [Reasoning] %s\n%s", short_request_id, separator, response_reasoning)
                logger.info("%s  [/Reasoning] %s", short_request_id, separator)
            if response_text:
                logger.info("%s  [Response] %s\n%s", short_request_id, separator, response_text)
                logger.info("%s  [/Response] %s", short_request_id, separator)

        model_name = data.get('model_name', '')
        stream = data.get('stream', False)
        start_time = data.get('start_time')
        queue_time = data.get('queue_time') or 0
        time_to_first_token = data.get('time_to_first_token') or 0
        total_response_time = data.get('total_response_time') or 0
        finish_reason = data.get('finish_reason', 'unknown')
        prompt_tokens = data.get('prompt_tokens') or 0
        cached_tokens = data.get('cached_tokens')
        completion_tokens = data.get('completion_tokens') or 0

        # 一行总结
        summary = [f"{short_request_id} [LLM] Client: {client_id}/{context_id}", "Model: " + model_name]
        if stream:
            summary.append("Stream")
        if context_line:
            summary.append("Context: " + ', '.join(context_line))
        if start_time:
            summary.append("Start: " + datetime.datetime.fromtimestamp(start_time).strftime('%H:%M:%S'))
        summary.append("Times: Queue=%.1fs, TTFT=%.1fs, Total=%ds" % (queue_time, time_to_first_token, total_response_time))
        if cached_tokens:
            summary.append("Tokens: %d(%d)/%d" % (prompt_tokens, cached_tokens, completion_tokens))
        else:
            summary.append("Tokens: %d/%d" % (prompt_tokens, completion_tokens))
        summary.append("Finish: " + finish_reason)
        logger.info(', '.join(summary))

    def on_audit_event(self, data: Dict[str, Any]):
        """处理审计事件消息"""
        logger.info(
            "[AUDIT] Client: %s/%s, Event: %s, %s",
            data['client_id'], data['context_id'],
            data['event_type'], data['kwargs']
        )

    def start(self):
        """开始监听审计消息"""
        if self.pub_type == 'bind':
            self.socket.connect(self.pub_endpoint)
        else:
            self.socket.bind(self.pub_endpoint)
            logger.info("[Monitor] Started listening on %s", self.pub_endpoint)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, "llm_request")
        self.socket.setsockopt_string(zmq.SUBSCRIBE, "audit_event")
        self.running = True
        if self.verbose:
            logger.info("[Monitor] Verbose mode")
        while self.running:
            try:
                message = self.socket.recv_multipart()
                if len(message) >= 2:
                    topic = message[0]
                    if topic == b"llm_request":
                        data = util.decode_json(message[1])
                        self.on_llm_request(data)
                    elif topic == b"audit_event":
                        data = util.decode_json(message[1])
                        self.on_audit_event(data)
            except zmq.ZMQError as e:
                if self.running:
                    logger.info(f"Monitor ZMQ error: {e}")
            except Exception as e:
                logger.info(f"Monitor error: {e}")
            except KeyboardInterrupt:
                break

    def stop(self):
        """停止监听"""
        self.running = False
        self.socket.close()
        self.ctx.term()


class DBLLMMonitor(LLMMonitor):
    SQL_CREATE_TABLE_schema_version = textwrap.dedent('''
        CREATE TABLE IF NOT EXISTS schema_version (
        id INTEGER PRIMARY KEY,
        major INTEGER NOT NULL DEFAULT 1,
        minor INTEGER NOT NULL DEFAULT 0
        )
    ''')
    SQL_CREATE_TABLE_llm_requests = textwrap.dedent('''
        CREATE TABLE IF NOT EXISTS llm_requests (
            id INTEGER PRIMARY KEY,
            client_id TEXT,
            context_id TEXT,
            request_id TEXT UNIQUE,
            model_name TEXT,
            stream INTEGER,
            start_time REAL,
            queue_time REAL,
            queue_length INTEGER,
            time_to_first_token REAL,
            total_response_time REAL,
            provider_response_id TEXT,
            response_text TEXT,
            response_reasoning TEXT,
            response_tool_calls TEXT,
            response_meta TEXT,
            finish_reason TEXT,
            error_text TEXT,
            prompt_tokens INTEGER,
            cached_tokens INTEGER,
            completion_tokens INTEGER,
            request_messages TEXT,
            request_tools TEXT,
            request_options TEXT,
            response_message TEXT,
            created_at INTEGER
        )
    ''')
    SQL_CREATE_TABLE_audit_events = textwrap.dedent('''
        CREATE TABLE IF NOT EXISTS audit_events (
            id INTEGER PRIMARY KEY,
            client_id TEXT,
            context_id TEXT,
            event_type TEXT,
            data TEXT,
            timestamp REAL
        )
    ''')
    DB_VERSION = (1, 2)

    def __init__(self, pub_endpoint: str, pub_type: str = 'bind', verbose: bool = False, db_path: str = "llm_audit.db"):
        super().__init__(pub_endpoint, pub_type, verbose)
        self.db_path = db_path
        if os.path.isfile(db_path):
            self._migrate_database()
        else:
            self._init_database()

    def _init_database(self):
        """初始化数据库表"""
        conn = sqlite3.connect(self.db_path, isolation_level=None)
        cursor = conn.cursor()
        cursor.execute("PRAGMA cache_size=-262144")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("BEGIN")
        cursor.execute(self.SQL_CREATE_TABLE_schema_version)
        cursor.execute(
            "INSERT OR REPLACE INTO schema_version (id, major, minor) VALUES (1, ?, ?)",
            self.DB_VERSION
        )
        cursor.execute(self.SQL_CREATE_TABLE_llm_requests)
        cursor.execute(self.SQL_CREATE_TABLE_audit_events)
        cursor.execute("COMMIT")
        conn.close()

    def _migrate_database(self):
        conn = sqlite3.connect(self.db_path, isolation_level=None)
        cursor = conn.cursor()
        cursor.execute("BEGIN")
        cursor.execute(self.SQL_CREATE_TABLE_schema_version)
        cursor.execute("INSERT OR IGNORE INTO schema_version (id, major, minor) VALUES (1, 2, 0)")
        cursor.execute("COMMIT")
        cursor.execute("SELECT major, minor FROM schema_version WHERE id=1")
        version_row = cursor.fetchone()
        migrated = False
        if version_row == (1, 0):
            logger.warning("Migrating db from 1.0 to 1.1")
            cursor.execute("BEGIN")
            cursor.execute("ALTER TABLE llm_requests RENAME TO llm_requests_1_0")
            cursor.execute(self.SQL_CREATE_TABLE_llm_requests)
            cursor.execute("""
                INSERT INTO llm_requests
                SELECT
                    id, client_id, context_id, request_id, model_name, stream,
                    start_time, queue_time, queue_length, time_to_first_token,
                    total_response_time, NULL provider_response_id,
                    response_text, response_reasoning,
                    response_tool_calls, NULL response_meta, finish_reason, error_text,
                    prompt_tokens, completion_tokens, request_messages,
                    request_tools, request_options, response_message,
                    created_at
                FROM llm_requests_1_0
            """)
            cursor.execute("DROP TABLE llm_requests_1_0")
            version_row = (1, 1)
            cursor.execute("UPDATE schema_version SET major=?, minor=? WHERE id=1", version_row)
            cursor.execute("COMMIT")
            migrated = True
        if version_row == (1, 1):
            logger.warning("Migrating db from 1.1 to 1.2")
            cursor.execute("BEGIN")
            cursor.execute("ALTER TABLE llm_requests RENAME TO llm_requests_1_1")
            cursor.execute(self.SQL_CREATE_TABLE_llm_requests)
            cursor.execute("""
                INSERT INTO llm_requests
                SELECT
                    id, client_id, context_id, request_id, model_name, stream,
                    start_time, queue_time, queue_length, time_to_first_token,
                    total_response_time,
                    json_extract(response_meta, '$.id') provider_response_id,
                    response_text, response_reasoning,
                    response_tool_calls, response_meta, finish_reason, error_text,
                    prompt_tokens,
                    CAST(json_extract(response_meta, '$.usage.prompt_tokens_details.cached_tokens') AS INTEGER) cached_tokens,
                    completion_tokens, request_messages,
                    request_tools, request_options,
                    CASE WHEN response_message IS NULL THEN NULL
                         ELSE json_array(json(response_message)) END response_message,
                    created_at
                FROM llm_requests_1_1
            """)
            cursor.execute("DROP TABLE llm_requests_1_1")
            version_row = (1, 2)
            cursor.execute("UPDATE schema_version SET major=?, minor=? WHERE id=1", version_row)
            cursor.execute("COMMIT")
            migrated = True
        if migrated:
            cursor.execute("VACUUM")
            logger.info("Migration done.")
        conn.close()

    def on_llm_request(self, data: Dict[str, Any]):
        """将审计消息存入数据库并打印"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        keys = (
            'client_id', 'context_id', 'request_id', 'model_name', 'stream',
            'start_time', 'queue_time', 'queue_length', 'time_to_first_token',
            'total_response_time', 'provider_response_id',
            'response_text', 'response_reasoning',
            'response_tool_calls', 'response_meta', 'finish_reason', 'error_text',
            'prompt_tokens', 'cached_tokens', 'completion_tokens', 'request_messages',
            'request_tools', 'request_options', 'response_message',
        )
        db_data = {k: data.get(k) for k in keys}
        db_data['created_at'] = int(time.time())
        keys, qs, values = util.make_insert_auto(db_data)
        cursor.execute('INSERT OR REPLACE INTO llm_requests ({}) VALUES ({})'.format(keys, qs), values)
        conn.commit()
        conn.close()

        super().on_llm_request(data)

    def on_audit_event(self, data: Dict[str, Any]):
        """将审计事件存入数据库并打印"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        keys = ('client_id', 'context_id', 'event_type', 'data', 'timestamp')
        db_data = {k: data.get(k) for k in keys}
        keys, qs, values = util.make_insert_auto(db_data)
        cursor.execute('INSERT INTO audit_events ({}) VALUES ({})'.format(keys, qs), values)
        conn.commit()
        conn.close()

        super().on_audit_event(data)
