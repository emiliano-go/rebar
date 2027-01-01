# Proven in proofs/RebarWriter.lean
"""Local Audio Organ: clean CPU STT/TTS interface projecting audio transcripts into
TurnGraph (`evidence` nodes) and synthesizing voice replies.

Raises loudly via `core_py.loud.raise RuntimeError()` if no local backend is installed.
Supports injectable backend for testing and enforces RebarWriter.lean live-node invariants.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Protocol, runtime_checkable

from core_py import loud
from organ.graph.errors import GraphError
from organ.graph.turn_graph import TurnGraph


def _invoke_with_optional_language(fn: Callable[..., Any], arg: Any, language: str) -> Any:
    """Call `fn(arg, language=language)` if it accepts `language`, else `fn(arg)`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(arg)
    params = sig.parameters
    if "language" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return fn(arg, language=language)
    return fn(arg)


@runtime_checkable
class AudioBackend(Protocol):
    """Protocol for local CPU STT/TTS backends."""

    def transcribe(self, audio: bytes | str) -> str:
        """Convert audio bytes or file path into a text transcript."""
        ...

    def synthesize(self, text: str) -> bytes:
        """Synthesize text into audio bytes."""
        ...


def _load_default_backend() -> AudioBackend:
    """Attempt to load a local CPU STT/TTS backend; scream loudly if unavailable."""
    raise RuntimeError("no local CPU STT/TTS backend installed")


class AudioOrgan:
    """CPU STT/TTS organ wired into TurnGraph."""

    def __init__(
        self,
        backend: AudioBackend | None = None,
        *,
        stt_fn: Callable[..., str] | None = None,
        tts_fn: Callable[..., bytes] | None = None,
    ) -> None:
        self._backend = backend
        self._stt_fn = stt_fn
        self._tts_fn = tts_fn

    def _require_backend(self) -> AudioBackend:
        if self._backend is None:
            self._backend = _load_default_backend()
        return self._backend

    def transcribe_to_graph(
        self,
        graph: TurnGraph,
        audio: bytes | str,
        *,
        for_: str = "",
        move: str = "audio_stt",
        source: str = "[AUDIO]",
        language: str = "auto",
    ) -> tuple[str, str]:
        """Transcribe audio via local backend or `stt_fn` and project into TurnGraph as an `evidence` node.

        Returns `(node_id, transcript)`.
        """
        if self._stt_fn is not None:
            transcript = _invoke_with_optional_language(self._stt_fn, audio, language)
        else:
            backend = self._require_backend()
            transcript = backend.transcribe(audio)
        node_id = graph.add(
            "evidence",
            {
                "modality": "audio_stt",
                "transcript": transcript,
                "language": language,
                "provenance": [source],
            },
            move=move,
            for_=for_,
        )
        return node_id, transcript

    def synthesize_reply(
        self,
        graph: TurnGraph,
        text: str,
        *,
        from_node: str | None = None,
        for_: str = "",
        move: str = "audio_tts",
        language: str = "auto",
    ) -> bytes:
        """Synthesize a voice reply.

        If `from_node` is provided, verifies it is a live (non-reverted) node in `graph`
        per RebarWriter.lean before synthesizing.
        """
        if from_node is not None:
            live = graph.nodes(live_only=True)
            if from_node not in live:
                raise GraphError("unknown_or_reverted_node", from_node)
        if self._tts_fn is not None:
            audio_bytes = _invoke_with_optional_language(self._tts_fn, text, language)
        else:
            backend = self._require_backend()
            audio_bytes = backend.synthesize(text)
        graph.add(
            "reply",
            {
                "modality": "audio_tts",
                "text": text,
                "language": language,
                "byte_len": len(audio_bytes),
                "from_node": from_node,
            },
            move=move,
            for_=for_,
            parents=(from_node,) if from_node else (),
        )
        return audio_bytes
