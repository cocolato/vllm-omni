"""WebSocket handler for streaming text input TTS.

Accepts text incrementally via WebSocket. By default the handler buffers text
until input.done for backward compatibility. When flush_on_sentence=true, it
starts TTS for completed sentence segments before input.done, preserving output
order while continuing to receive later text chunks.

Protocol:
    Client -> Server:
        {"type": "session.config", ...}   # Session config (sent once first)
        {"type": "input.text", "text": "..."} # Text chunks
        {"type": "input.flush"}           # Optional explicit flush
        {"type": "input.done"}            # End of input

    Server -> Client (default, word_timestamps=false):
        {"type": "audio.start", "sentence_index": 0, "sentence_text": "...", "format": "wav"}
        <binary frame: audio bytes>
        ...
        {"type": "audio.done", "sentence_index": 0}
        {"type": "session.done", "total_sentences": N}
        {"type": "error", "message": "..."}

    Server -> Client (when word_timestamps=true):
        {"type": "audio.start", "sentence_index": 0, "sentence_text": "...", "format": "pcm"}
        {"type": "audio.chunk", "sentence_index": 0, "chunk_id": 0, "audio_b64": "<base64 PCM>", "timestamps": null}
        ...
        {"type": "audio.chunk", "audio_b64": "", "timestamps": [{"word", "start_ms", "end_ms"}, ...]}
        {"type": "audio.done", "sentence_index": 0}
        # Audio is JSON base64 PCM (not binary). A trailing empty-audio chunk carries the
        # full sentence-relative alignment. timestamps: list = aligned, [] = silence, null = failed.
"""

import asyncio
import base64
import json
import re
import time
from contextlib import aclosing

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.protocol.audio import (
    OpenAICreateSpeechRequest,
    StreamingSpeechSessionConfig,
)
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
from vllm_omni.utils.forced_aligner import ForcedAlignerLoadError
from vllm_omni.utils.forced_aligner import align as forced_align

logger = init_logger(__name__)

_DEFAULT_IDLE_TIMEOUT = 30.0  # seconds
_DEFAULT_CONFIG_TIMEOUT = 10.0  # seconds
_PCM_SAMPLE_RATE = 24000
_BYTES_PER_SAMPLE = 2  # 16-bit mono PCM
_MAX_CONFIG_MESSAGE_SIZE = 4 * 1024 * 1024  # allow large ref_audio payloads
_MAX_INPUT_TEXT_MESSAGE_SIZE = 128 * 1024
_SENTENCE_BOUNDARY_RE = re.compile(r"[。！？!?；;\n]+|(?<!\d)[.](?!\d)")


class OmniStreamingSpeechHandler:
    """Handles WebSocket sessions for streaming text-input TTS.

    Each WebSocket connection is an independent session. Text arrives
    incrementally. By default it is buffered until input.done, then generated
    once using the existing OmniOpenAIServingSpeech pipeline. If
    ``flush_on_sentence`` is enabled in session.config, completed sentence
    segments are queued for generation immediately while the receive loop keeps
    accepting later text chunks.

    Args:
        speech_service: The existing TTS serving instance (reused for
            validation and audio generation).
        idle_timeout: Max seconds to wait for a message before closing.
        config_timeout: Max seconds to wait for the initial session.config.
    """

    def __init__(
        self,
        speech_service: OmniOpenAIServingSpeech,
        idle_timeout: float = _DEFAULT_IDLE_TIMEOUT,
        config_timeout: float = _DEFAULT_CONFIG_TIMEOUT,
    ) -> None:
        self._speech_service = speech_service
        self._idle_timeout = idle_timeout
        self._config_timeout = config_timeout

    async def handle_session(self, websocket: WebSocket) -> None:
        """Main session loop for a single WebSocket connection."""
        await websocket.accept()

        try:
            # 1. Wait for session.config
            config = await self._receive_config(websocket)
            if config is None:
                return  # Error already sent, connection closing

            # Validate model if specified
            if config.model and hasattr(self._speech_service, "_check_model"):
                error = await self._speech_service._check_model(
                    OpenAICreateSpeechRequest(input="ping", model=config.model)
                )
                if error is not None:
                    await self._send_error(websocket, str(error))
                    return

            if config.token_streaming:
                while True:
                    reusable = await self._handle_token_streaming_session(websocket, config)
                    if not reusable:
                        return
                    config = await self._receive_config(websocket)
                    if config is None:
                        return

                    if config.model and hasattr(self._speech_service, "_check_model"):
                        error = await self._speech_service._check_model(
                            OpenAICreateSpeechRequest(input="ping", model=config.model)
                        )
                        if error is not None:
                            await self._send_error(websocket, str(error))
                            return

                    if not config.token_streaming:
                        await self._send_error(
                            websocket,
                            "Cannot switch from token_streaming to sentence streaming on a reused WebSocket",
                        )
                        return

            text_buffer = ""
            sentence_index = 0
            total_sentences = 0
            send_lock = asyncio.Lock()
            generation_queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()

            async def queue_segment(segment_text: str) -> None:
                nonlocal sentence_index, total_sentences
                segment_text = segment_text.strip()
                if not segment_text:
                    return
                await generation_queue.put((sentence_index, segment_text))
                sentence_index += 1
                total_sentences += 1

            async def audio_worker() -> None:
                while True:
                    item = await generation_queue.get()
                    try:
                        if item is None:
                            return
                        current_index, segment_text = item
                        await self._generate_and_send(
                            websocket,
                            config,
                            segment_text,
                            current_index,
                            send_lock=send_lock,
                        )
                    finally:
                        generation_queue.task_done()

            worker_task = asyncio.create_task(audio_worker())

            # 2. Receive text chunks until input.done
            while True:
                try:
                    raw = await asyncio.wait_for(
                        websocket.receive_text(),
                        timeout=self._idle_timeout,
                    )
                except asyncio.TimeoutError:
                    await self._send_error(websocket, "Idle timeout: no message received")
                    return

                if len(raw) > _MAX_INPUT_TEXT_MESSAGE_SIZE:
                    await self._send_error(websocket, "input.text message too large", send_lock=send_lock)
                    continue

                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await self._send_error(websocket, "Invalid JSON message", send_lock=send_lock)
                    continue

                if not isinstance(msg, dict):
                    await self._send_error(websocket, "WebSocket messages must be JSON objects", send_lock=send_lock)
                    continue

                msg_type = msg.get("type")

                if msg_type == "input.text":
                    text = msg.get("text", "")
                    if not isinstance(text, str):
                        await self._send_error(websocket, "input.text requires a string value", send_lock=send_lock)
                        continue
                    text_buffer += text
                    if config.flush_on_sentence:
                        segments, text_buffer = self._pop_completed_segments(
                            text_buffer,
                            min_chars=config.min_flush_chars,
                        )
                        for segment in segments:
                            await queue_segment(segment)

                elif msg_type == "input.flush":
                    if "text" in msg:
                        text = msg.get("text")
                        if not isinstance(text, str):
                            await self._send_error(
                                websocket,
                                "input.flush text requires a string value",
                                send_lock=send_lock,
                            )
                            continue
                        text_buffer += text
                    await queue_segment(text_buffer)
                    text_buffer = ""

                elif msg_type == "input.done":
                    await queue_segment(text_buffer)
                    text_buffer = ""
                    await generation_queue.put(None)
                    await worker_task

                    await self._send_json(
                        websocket,
                        {
                            "type": "session.done",
                            "total_sentences": total_sentences,
                        },
                        send_lock=send_lock,
                    )
                    return

                else:
                    await self._send_error(
                        websocket,
                        f"Unknown message type: {msg_type}",
                        send_lock=send_lock,
                    )

        except WebSocketDisconnect:
            logger.info("Streaming speech: client disconnected")
        except Exception as e:
            logger.exception("Streaming speech session error: %s", e)
            try:
                await self._send_error(websocket, f"Internal error: {e}")
            except Exception:
                logger.debug("Failed to send error to streaming speech client", exc_info=True)
        finally:
            if "worker_task" in locals() and not worker_task.done():
                worker_task.cancel()
                try:
                    await worker_task
                except asyncio.CancelledError:
                    pass

    async def _receive_config(self, websocket: WebSocket) -> StreamingSpeechSessionConfig | None:
        """Wait for and validate the session.config message."""
        try:
            raw = await asyncio.wait_for(
                websocket.receive_text(),
                timeout=self._config_timeout,
            )
        except asyncio.TimeoutError:
            await self._send_error(websocket, "Timeout waiting for session.config")
            return None

        if len(raw) > _MAX_CONFIG_MESSAGE_SIZE:
            await self._send_error(websocket, "session.config message too large")
            return None

        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            await self._send_error(websocket, "Invalid JSON in session.config")
            return None

        if not isinstance(msg, dict):
            await self._send_error(websocket, "session.config must be a JSON object")
            return None

        if msg.get("type") != "session.config":
            await self._send_error(
                websocket,
                f"Expected session.config, got: {msg.get('type')}",
            )
            return None

        try:
            config = StreamingSpeechSessionConfig(**{k: v for k, v in msg.items() if k != "type"})
        except ValidationError as e:
            await self._send_error(websocket, f"Invalid session config: {e}")
            return None

        return config

    async def _handle_token_streaming_session(
        self,
        websocket: WebSocket,
        config: StreamingSpeechSessionConfig,
    ) -> bool:
        """Run one token-streaming-compatible request on a reusable WebSocket.

        This keeps the WebSocket open after ``session.done`` so callers can send
        another ``session.config`` on the same connection. Text chunks are
        accepted incrementally at the protocol layer; this handler joins them
        into one speech request for local compatibility.

        Returns:
            True when the session ended normally and the connection may be
            reused. False when the current session should terminate the
            WebSocket handler, such as after an idle timeout.
        """
        text_parts: list[str] = []
        text_chunk_count = 0
        send_lock = asyncio.Lock()

        while True:
            try:
                raw = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=self._idle_timeout,
                )
            except asyncio.TimeoutError:
                await self._send_error(websocket, "Idle timeout: no message received", send_lock=send_lock)
                return False

            if len(raw) > _MAX_INPUT_TEXT_MESSAGE_SIZE:
                await self._send_error(websocket, "input.text message too large", send_lock=send_lock)
                continue

            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await self._send_error(websocket, "Invalid JSON message", send_lock=send_lock)
                continue

            if not isinstance(msg, dict):
                await self._send_error(websocket, "WebSocket messages must be JSON objects", send_lock=send_lock)
                continue

            msg_type = msg.get("type")
            if msg_type == "input.text":
                text = msg.get("text", "")
                if not isinstance(text, str):
                    await self._send_error(websocket, "input.text requires a string value", send_lock=send_lock)
                    continue
                text_parts.append(text)
                text_chunk_count += 1
            elif msg_type == "input.done":
                full_text = "".join(text_parts).strip()
                total_sentences = 0
                if full_text:
                    await self._generate_and_send(
                        websocket,
                        config,
                        full_text,
                        0,
                        send_lock=send_lock,
                    )
                    total_sentences = 1

                await self._send_json(
                    websocket,
                    {
                        "type": "session.done",
                        "total_sentences": total_sentences,
                        "total_text_chunks": text_chunk_count,
                        "token_streaming": True,
                    },
                    send_lock=send_lock,
                )
                return True
            else:
                await self._send_error(
                    websocket,
                    f"Unknown message type: {msg_type}",
                    send_lock=send_lock,
                )

    async def _generate_and_send(
        self,
        websocket: WebSocket,
        config: StreamingSpeechSessionConfig,
        sentence_text: str,
        sentence_index: int,
        *,
        send_lock: asyncio.Lock | None = None,
    ) -> None:
        """Generate audio for a single sentence and send it over WebSocket."""
        worker_start = time.perf_counter()
        response_format = config.response_format or "wav"

        # Reject unmet word-timestamps preconditions early with a clear reason.
        if config.word_timestamps:
            if self._speech_service.forced_aligner_config is None:
                await self._send_error(
                    websocket,
                    "word_timestamps=true but the server was launched without "
                    "--forced-aligner; either restart the server with that flag "
                    "or set word_timestamps=false in session.config.",
                    send_lock=send_lock,
                )
                return
            if not (config.stream_audio and response_format == "pcm"):
                await self._send_error(
                    websocket,
                    "word_timestamps=true requires stream_audio=true and "
                    "response_format='pcm' (the aligner consumes raw PCM).",
                    send_lock=send_lock,
                )
                return

        request = OpenAICreateSpeechRequest(
            input=sentence_text,
            model=config.model,
            voice=config.voice,
            task_type=config.task_type,
            language=config.language,
            instructions=config.instructions,
            response_format=response_format,
            speed=config.speed,
            max_new_tokens=config.max_new_tokens,
            seed=config.seed,
            initial_codec_chunk_frames=config.initial_codec_chunk_frames,
            non_streaming_mode=config.non_streaming_mode,
            ref_audio=config.ref_audio,
            ref_text=config.ref_text,
            x_vector_only_mode=config.x_vector_only_mode,
            speaker_embedding=config.speaker_embedding,
            extra_params=config.extra_params,
            stream=config.stream_audio,
            word_timestamps=config.word_timestamps,
        )

        start_payload = {
            "type": "audio.start",
            "sentence_index": sentence_index,
            "sentence_text": sentence_text,
            "format": response_format,
        }
        if config.stream_audio and response_format == "pcm":
            # Nominal stream rate; each audio.chunk carries the authoritative
            # per-chunk sample_rate.
            start_payload["sample_rate"] = _PCM_SAMPLE_RATE
        if config.word_timestamps:
            start_payload["word_timestamps"] = True
        await self._send_json(websocket, start_payload, send_lock=send_lock)
        audio_start_sent = time.perf_counter()
        logger.info(
            "[MOSS_WS_TIMING] audio_start_sent_ms=%.2f since_worker_start_ms=%.2f",
            (audio_start_sent - worker_start) * 1000,
            (audio_start_sent - worker_start) * 1000,
        )

        total_bytes = 0
        generation_failed = False
        request_id = None
        first_pcm_logged = False
        try:
            if config.stream_audio:
                prepare_start = time.perf_counter()
                request_id, generator, _ = await self._speech_service._prepare_speech_generation(request)
                prepare_done = time.perf_counter()
                logger.info(
                    "[MOSS_WS_TIMING] request_id=%s prepare_ms=%.2f since_worker_start_ms=%.2f "
                    "max_new_tokens=%s initial_codec_chunk_frames=%s",
                    request_id,
                    (prepare_done - prepare_start) * 1000,
                    (prepare_done - worker_start) * 1000,
                    request.max_new_tokens,
                    request.initial_codec_chunk_frames,
                )
                if config.word_timestamps:
                    total_bytes = await self._stream_audio_with_alignments(
                        websocket=websocket,
                        request_id=request_id,
                        generator=generator,
                        sentence_text=sentence_text,
                        sentence_index=sentence_index,
                        language=config.language,
                        send_lock=send_lock,
                    )
                else:
                    async with aclosing(self._speech_service._generate_pcm_chunks(generator, request_id)) as stream:
                        async for chunk in stream:
                            total_bytes += len(chunk)
                            if not first_pcm_logged:
                                first_pcm_at = time.perf_counter()
                                logger.info(
                                    "[MOSS_WS_TIMING] request_id=%s first_pcm_ms=%.2f "
                                    "after_audio_start_ms=%.2f first_chunk_bytes=%d",
                                    request_id,
                                    (first_pcm_at - worker_start) * 1000,
                                    (first_pcm_at - audio_start_sent) * 1000,
                                    len(chunk),
                                )
                                first_pcm_logged = True
                            await self._send_bytes(websocket, chunk, send_lock=send_lock)
            else:
                audio_bytes, _ = await self._speech_service._generate_audio_bytes(request)
                total_bytes = len(audio_bytes)
                await self._send_bytes(websocket, audio_bytes, send_lock=send_lock)
        except WebSocketDisconnect:
            if request_id is not None:
                try:
                    await self._speech_service.engine_client.abort(request_id)
                except Exception:
                    logger.debug("Failed to abort streaming speech request %s", request_id, exc_info=True)
            raise
        except asyncio.CancelledError:
            if request_id is not None:
                try:
                    await self._speech_service.engine_client.abort(request_id)
                except Exception:
                    logger.debug("Failed to abort cancelled streaming speech request %s", request_id, exc_info=True)
            raise
        except Exception as e:
            generation_failed = True
            logger.error("Generation failed for sentence %d: %s", sentence_index, e)
            await self._send_error(
                websocket,
                f"Generation failed for sentence {sentence_index}: {e}",
                send_lock=send_lock,
            )
        finally:
            try:
                await self._send_json(
                    websocket,
                    {
                        "type": "audio.done",
                        "sentence_index": sentence_index,
                        "total_bytes": total_bytes,
                        "error": generation_failed,
                    },
                    send_lock=send_lock,
                )
            except Exception:
                logger.debug("Failed to send audio.done for sentence %d", sentence_index, exc_info=True)

    async def _stream_audio_with_alignments(
        self,
        *,
        websocket: WebSocket,
        request_id: str,
        generator,
        sentence_text: str,
        sentence_index: int,
        language: str | None = None,
        send_lock: asyncio.Lock | None = None,
    ) -> int:
        """Stream PCM as JSON ``audio.chunk`` frames, aligned per sentence.

        Forward each PCM chunk live (``timestamps: null``) while buffering the
        sentence audio, then run the forced aligner once over the whole
        sentence and emit a final empty-audio ``audio.chunk`` with the word
        timestamps. On aligner failure timestamps is ``null``; for silence it
        is ``[]`` (audio always flows regardless).
        """
        aligner_config = self._speech_service.forced_aligner_config
        assert aligner_config is not None  # gated by the precondition check

        sentence_audio = bytearray()
        total_bytes = 0
        sample_rate = _PCM_SAMPLE_RATE
        chunk_id = 0

        async def send_chunk(
            chunk: bytes,
            chunk_sample_rate: int,
            timestamps_payload: list[dict] | None,
            chunk_start_ms: int,
            chunk_end_ms: int,
        ) -> None:
            nonlocal chunk_id
            await self._send_json(
                websocket,
                {
                    "type": "audio.chunk",
                    "sentence_index": sentence_index,
                    "chunk_id": chunk_id,
                    "chunk_start_ms": chunk_start_ms,
                    "chunk_end_ms": chunk_end_ms,
                    "sample_rate": chunk_sample_rate,
                    "audio_b64": base64.b64encode(chunk).decode("ascii"),
                    "timestamps": timestamps_payload,
                },
                send_lock=send_lock,
            )
            chunk_id += 1

        async with aclosing(
            self._speech_service._generate_pcm_chunks(
                generator,
                request_id,
                include_sample_rate=True,
            )
        ) as stream:
            async for chunk, chunk_sample_rate in stream:
                sample_rate = chunk_sample_rate
                chunk_start_ms = int(round((len(sentence_audio) / _BYTES_PER_SAMPLE / sample_rate) * 1000.0))
                sentence_audio.extend(chunk)
                chunk_end_ms = int(round((len(sentence_audio) / _BYTES_PER_SAMPLE / sample_rate) * 1000.0))
                total_bytes += len(chunk)
                # Audio first, timestamps after the whole sentence is aligned.
                await send_chunk(chunk, chunk_sample_rate, None, chunk_start_ms, chunk_end_ms)

        # Single alignment pass over the full sentence, then emit timestamps.
        # A load/config failure is permanent, so surface the reason once; audio
        # has already streamed, so the trailing frame still carries null.
        try:
            timestamps_payload = await self._align_sentence(
                audio=bytes(sentence_audio),
                text=sentence_text,
                sample_rate=sample_rate,
                config=aligner_config,
                language=language,
            )
        except ForcedAlignerLoadError as exc:
            await self._send_error(websocket, f"forced aligner unavailable: {exc}", send_lock=send_lock)
            timestamps_payload = None
        sentence_end_ms = int(round((len(sentence_audio) / _BYTES_PER_SAMPLE / sample_rate) * 1000.0))
        await send_chunk(b"", sample_rate, timestamps_payload, 0, sentence_end_ms)

        return total_bytes

    @staticmethod
    async def _align_sentence(
        *,
        audio: bytes,
        text: str,
        sample_rate: int,
        config,
        language: str | None = None,
    ) -> list[dict] | None:
        """Convert a sentence alignment into JSON word-timestamp dicts.

        Returns ``None`` on aligner failure, ``[]`` when it ran but produced no
        tokens. Monotonic, non-overlapping bounds are guaranteed by the decoder.
        ``language`` is forwarded to word segmentation.
        """
        aligned = await forced_align(
            audio=audio,
            text=text,
            sample_rate=sample_rate,
            config=config,
            language=language,
        )
        if aligned is None:
            return None
        return [{"word": ts.word, "start_ms": ts.start_ms, "end_ms": ts.end_ms} for ts in aligned]

    @staticmethod
    def _pop_completed_segments(text: str, *, min_chars: int) -> tuple[list[str], str]:
        """Return flushable completed sentence text and the unclosed suffix."""
        segments: list[str] = []
        segment_start = 0
        for match in _SENTENCE_BOUNDARY_RE.finditer(text):
            boundary_end = match.end()
            segment_text = text[segment_start:boundary_end].strip()
            if not segment_text:
                segment_start = boundary_end
                continue
            if len(segment_text) < min_chars:
                continue
            segments.append(segment_text)
            segment_start = boundary_end

        if not segments:
            return [], text

        return segments, text[segment_start:]

    @staticmethod
    async def _send_json(websocket: WebSocket, payload: dict, *, send_lock: asyncio.Lock | None = None) -> None:
        if send_lock is None:
            await websocket.send_json(payload)
            return
        async with send_lock:
            await websocket.send_json(payload)

    @staticmethod
    async def _send_bytes(websocket: WebSocket, payload: bytes, *, send_lock: asyncio.Lock | None = None) -> None:
        if send_lock is None:
            await websocket.send_bytes(payload)
            return
        async with send_lock:
            await websocket.send_bytes(payload)

    @staticmethod
    async def _send_error(websocket: WebSocket, message: str, *, send_lock: asyncio.Lock | None = None) -> None:
        """Send an error message to the client."""
        try:
            await OmniStreamingSpeechHandler._send_json(
                websocket,
                {
                    "type": "error",
                    "message": message,
                },
                send_lock=send_lock,
            )
        except Exception:
            pass  # Connection may already be closed; safe to ignore
