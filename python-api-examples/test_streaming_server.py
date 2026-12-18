import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
from streaming_server import StreamingServer


def test_paraformer_endpoint():
    server = StreamingServer.__new__(StreamingServer)
    server.sample_rate = 16000
    server.current_active_connections = 1
    server.max_active_connections = 1
    server.compute_and_decode = AsyncMock()
    server.recognizer = recognizer = Mock()
    recognizer.config.model_config.paraformer.encoder = "encoder.onnx"
    recognizer.is_ready.side_effect = [True, True, False, False, False]
    recognizer.is_endpoint.return_value = True
    recognizer.get_result.side_effect = ["hel", "hello", ""]
    socket = SimpleNamespace(
        remote_address=("localhost", 12345),
        recv=AsyncMock(
            side_effect=[np.zeros(1600, dtype=np.float32).tobytes(), "Done"]
        ),
        send=AsyncMock(),
    )

    asyncio.run(server.handle_connection_impl(socket))

    messages = [json.loads(call.args[0]) for call in socket.send.await_args_list]
    assert messages == [{"text": "hello", "segment": 0}, {"text": "", "segment": 1}]
    recognizer.reset.assert_called_once_with(recognizer.create_stream.return_value)
