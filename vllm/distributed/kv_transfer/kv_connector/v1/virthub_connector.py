# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Virthub KV connector adapter for vLLM 0.34 (Model Runner V2).

The connector implementation ships in the optional ``virthub`` Python package
(``virthub.vllm``), which supports several vLLM generations: ``...V1`` for the
removed Model Runner V1 and ``...V2`` for Model Runner V2, the only GPU runner
since vLLM 0.34. The package selects V1 by default for backward compatibility,
so this adapter pins V2 and adapts the constructor to the API vLLM 0.34's
``KVConnectorFactory`` uses:

    cls(vllm_config, role, kv_cache_config)

The package expects its own config mapping instead, and it deliberately skips
``KVConnectorBase_V1.__init__``; the attributes vLLM reads (``role``,
``_kv_transfer_config``, ``_kv_cache_config``) are therefore populated here.

The adapter also owns ``set_block_transfer_info_provider``, the hook PSP-KV's
``PSPKVState`` uses to report a block's byte size and sidecar to the storage
layer (see ``vllm/v1/attention/psp_kv_virthub.py``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import socket as _socket
import struct
import threading
from collections.abc import Callable
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index

logger = init_logger(__name__)

# Content-hash registry shared across connector instances in one process:
# prefix hash -> {layer_idx: [remote block metas in block order]}. The save
# side fills it; the scheduler-side load matching reads it.
_SAVED_BLOCKS: dict[str, dict[int, list[dict[str, Any]]]] = {}
_SAVED_LOCK = threading.Lock()

# Daemon-side registry (cross-process): the daemon owns the block payloads,
# so saved KV outlives the saving engine and any process can pull it.
_REGISTRY_PATH = "/tmp/virthub_registry.sock"


def _registry_request(key: str, op: int, payload: bytes = b"") -> bytes | None:
    """One request/response round trip with the daemon registry."""
    try:
        sock = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        sock.settimeout(10)
        sock.connect(_REGISTRY_PATH)
        sock.sendall(bytes([op]) + key.encode()[:32].ljust(32, b"\x00") + payload)
        status = sock.recv(1)
        if status != b"\x00":
            sock.close()
            return None
        out = sock.recv(4096 * 1024)
        sock.close()
        return out
    except OSError:
        return None


def _registry_put(key: str, layer: int, block_count: int, data: bytes) -> bool:
    """Push one layer's concatenated block bytes to the daemon store."""
    hdr = struct.pack("<III", layer, block_count, len(data))
    return _registry_request(key, 1, hdr + data) is not None


def _registry_peek(key: str) -> tuple[int, int]:
    """(layer count, block count) for the key (0, 0 = unknown)."""
    out = _registry_request(key, 5)
    if out is None or len(out) < 8:
        return 0, 0
    return struct.unpack_from("<II", out, 0)


def _registry_get(key: str) -> dict[int, bytes]:
    """Pull the key's per-layer payloads from the daemon store."""
    out = _registry_request(key, 2)
    result: dict[int, bytes] = {}
    if out is None or len(out) < 4:
        return result
    (n_layers,) = struct.unpack_from("<I", out, 0)
    off = 4
    for _ in range(n_layers):
        if off + 8 > len(out):
            break
        layer, length = struct.unpack_from("<II", out, off)
        off += 8
        result[layer] = out[off : off + length]
        off += length
    return result


def _prompt_hash(prompt_token_ids: list[int], block_size: int) -> str:
    """Hash the prompt's full-block prefix (the part the save covers)."""
    n = (len(prompt_token_ids) // block_size) * block_size
    tokens = prompt_token_ids[:n] if n else prompt_token_ids
    return hashlib.sha256(repr(tokens).encode()).hexdigest()

try:  # pragma: no cover - exercised only when the optional package is present
    from virthub.vllm import VirthubKVConnectorV2 as _VirthubConnectorImpl
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'virthub' package is required for the 'virthub' KV connector. "
        "Install it with './install.sh --virthub' (or "
        "'pip install -e tools/virthub/bindings/python')."
    ) from exc


def _to_mapping(config: Any) -> dict[str, Any]:
    """Best-effort conversion of a config object into the package's mapping."""
    if config is None:
        return {}
    if isinstance(config, dict):
        return dict(config)
    extra = getattr(config, "kv_connector_extra_config", None)
    if isinstance(extra, dict):
        return dict(extra)
    if dataclasses.is_dataclass(config):
        return dataclasses.asdict(config)
    return {}


@dataclasses.dataclass
class VirthubConnectorMetadata(KVConnectorMetadata):
    """Save/load plan: finished requests -> (block ids, prefix hash), and
    load requests -> (local block ids, prefix hash)."""

    finished_requests: dict[str, tuple[list[int], str]] = dataclasses.field(
        default_factory=dict
    )
    loads: dict[str, tuple[list[int], int, str]] = dataclasses.field(
        default_factory=dict
    )


class VirthubConnector(_VirthubConnectorImpl, KVConnectorBase_V1, SupportsHMA):
    """Virthub connector bound to vLLM 0.34's connector contract."""

    def __init__(
        self,
        vllm_config: Any = None,
        role: Any = None,
        kv_cache_config: Any = None,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        connector_config = config
        if connector_config is None:
            connector_config = _to_mapping(
                getattr(vllm_config, "kv_transfer_config", None)
            )
        # The package's __init__ takes the connector config and skips the vLLM
        # base constructor, so vLLM's own bookkeeping is set here.
        _VirthubConnectorImpl.__init__(self, connector_config or {})
        self._vllm_config = vllm_config
        self._kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        self._kv_cache_config = kv_cache_config
        self._kv_cache_manager = None
        self._role = role
        self._connector_metadata = None
        self._block_transfer_info_provider: Callable[[int], Any] | None = None
        # Producer bookkeeping: requests whose blocks the scheduler asked us
        # to save, and requests whose registrations the worker completed.
        self._pending_finish: dict[str, tuple[list[int], str]] = {}
        self._registered_requests: set[str] = set()
        self._saved_bytes = 0
        # Load plan: request_id -> (local block ids, prefix hash).
        self._load_plan: dict[str, tuple[list[int], str]] = {}
        logger.info(
            "Initialized the Virthub KV connector (role=%s, Model Runner V2)",
            role,
        )

    # -- HMA save trigger (scheduler side) -------------------------------------
    @classmethod
    def supports_hma_config(cls, kv_transfer_config: Any) -> bool:
        """The virthub store takes per-block variable-stride regions."""
        return True

    def request_finished_all_groups(
        self, request: Any, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        """Record the finished request's blocks for the save plan."""
        block_size = int(self._vllm_config.cache_config.block_size)
        prefix_hash = _prompt_hash(list(request.prompt_token_ids or []), block_size)
        self._pending_finish[request.request_id] = (list(block_ids[0]), prefix_hash)
        return True, None

    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        """Package the save/load plan for the worker and reset the pending state."""
        meta = VirthubConnectorMetadata(
            finished_requests=dict(self._pending_finish),
            loads=dict(self._load_plan),
        )
        self._pending_finish.clear()
        self._load_plan.clear()
        return meta

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """External cache hits: prompt prefixes whose blocks we saved."""
        block_size = int(self._vllm_config.cache_config.block_size)
        prefix_hash = _prompt_hash(list(request.prompt_token_ids or []), block_size)
        # Cross-process store first, then the in-process registry.
        _, daemon_blocks = _registry_peek(prefix_hash)
        saved = None
        if daemon_blocks > 0:
            saved = {"_": list(range(daemon_blocks))}
        else:
            with _SAVED_LOCK:
                saved = _SAVED_BLOCKS.get(prefix_hash)
        if not saved:
            return 0, False
        num_saved_blocks = daemon_blocks if daemon_blocks > 0 else min(
            len(layers) for layers in saved.values()
        )
        prompt_len = len(request.prompt_token_ids or [])
        # Match whole blocks only, and always leave at least one token for
        # the local prefill (a fully-external prompt would schedule nothing).
        matched = min(
            num_saved_blocks, max(0, prompt_len - 1) // block_size
        ) * block_size
        if matched <= num_computed_tokens:
            return 0, False
        logger.info(
            "Virthub cache hit for %s: %d matched tokens",
            request.request_id, matched,
        )
        return matched - num_computed_tokens, False

    def update_state_after_alloc(
        self, request: Any, blocks: Any, num_external_tokens: int
    ) -> None:
        """Record the load plan after the scheduler allocated local blocks."""
        if num_external_tokens <= 0:
            return
        block_size = int(self._vllm_config.cache_config.block_size)
        prefix_hash = _prompt_hash(list(request.prompt_token_ids or []), block_size)
        _, daemon_blocks = _registry_peek(prefix_hash)
        if daemon_blocks == 0:
            with _SAVED_LOCK:
                if prefix_hash not in _SAVED_BLOCKS:
                    return
        local_ids = [int(b.block_id) for b in blocks.blocks[0]]
        num_load = num_external_tokens // block_size
        self._load_plan[request.request_id] = (local_ids, num_load, prefix_hash)

    # -- PSP-KV integration ----------------------------------------------------
    def set_block_transfer_info_provider(
        self, provider: Callable[[int], Any] | None
    ) -> None:
        """Register the callback that reports a block's size and sidecar."""
        self._block_transfer_info_provider = provider

    def block_transfer_info(self, block_id: int) -> Any | None:
        """Return the provider's block info, or None when nothing is registered."""
        if self._block_transfer_info_provider is None:
            return None
        return self._block_transfer_info_provider(block_id)

    # -- Worker-side save execution --------------------------------------------
    # The attention layer calls save_kv_layer per layer with the layer's byte
    # cache tensor; every layer registers its finished blocks with the Rust
    # client (keyed (layer_idx << 32) | block_id) using the PSP-KV provider's
    # sidecar (data_page_base_ptr + size_bytes), and the remote metas are
    # recorded in the content-hash registry for later load matching.
    def save_kv_layer(self, *args: Any, **kwargs: Any) -> None:
        layer_name = args[0] if args else kwargs.get("layer_name")
        kv_layer = args[1] if len(args) > 1 else kwargs.get("kv_layer")
        if layer_name is None or kv_layer is None:
            return
        layer_idx = extract_layer_index(str(layer_name))
        meta = self._connector_metadata
        if not isinstance(meta, VirthubConnectorMetadata):
            return
        if not meta.finished_requests:
            return
        provider = self._block_transfer_info_provider
        buf_base = int(kv_layer.data_ptr())
        layer_metas: dict[str, list[dict[str, Any]]] = {}
        saved_bytes = 0
        for req_id, (block_ids, prefix_hash) in meta.finished_requests.items():
            metas: list[dict[str, Any]] = []
            base_ptrs: list[int] = []
            total = 0
            for block_id in block_ids:
                size = 0
                base_ptr = 0
                if provider is not None:
                    info = provider(block_id)
                    if info is not None:
                        size = int(getattr(info, "size_bytes", 0) or 0)
                        metadata = getattr(info, "metadata", b"")
                        if len(metadata) >= 8:
                            base_ptr = struct.unpack_from("<Q", metadata, 0)[0]
                registered = self._client.register_kv_block(
                    block_id=(layer_idx << 32) | block_id,
                    vaddr=buf_base + base_ptr,
                    size_bytes=size,
                    gpu_device_id=0,
                )
                metas.append({
                    "block_id": block_id,
                    "vaddr": registered.vaddr,
                    "rkey": registered.rkey,
                    "size": size,
                    "peer": "127.0.0.1:19002",
                })
                base_ptrs.append(base_ptr)
                total += size
                saved_bytes += size
            layer_metas[prefix_hash] = metas
            if layer_idx == 0:
                self._registered_requests.add(req_id)
            # Cross-process store: push this layer's concatenated block bytes
            # to the daemon registry so other engines can pull them.
            if base_ptrs:
                try:
                    import torch  # noqa: PLC0415

                    first = base_ptrs[0]
                    payload = (
                        kv_layer[first : first + total].cpu().numpy().tobytes()
                    )
                    _registry_put(prefix_hash, layer_idx, len(base_ptrs), payload)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("registry push failed: %s", exc)
        with _SAVED_LOCK:
            for prefix_hash, metas in layer_metas.items():
                _SAVED_BLOCKS.setdefault(prefix_hash, {})[layer_idx] = metas
        self._saved_bytes += saved_bytes
        if layer_idx == 0:
            logger.info(
                "Registered %d finished requests' blocks with the virthub store "
                "(%d bytes this step, %d total)",
                len(meta.finished_requests), saved_bytes, self._saved_bytes,
            )

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Report whose saves completed so the scheduler can free blocks."""
        done = self._registered_requests & finished_req_ids
        self._registered_requests -= done
        return (done or None), None

    def get_finished_count(self) -> int:
        return len(self._registered_requests)

    # -- Model Runner V2 contract --------------------------------------------
    # The package implements these against older vLLM generations: blocks were
    # passed explicitly, and the save/load hooks were async. vLLM 0.34 calls them
    # with a forward context plus keyword arguments, synchronously. The save
    # path is implemented above (save_kv_layer); loads stay a no-op until the
    # store serves remote cache hits (get_num_new_matched_tokens reports none).
    def start_load_kv(self, *args: Any, **kwargs: Any) -> None:
        """Load KV for this step; no-op unless called with explicit blocks."""
        if args and isinstance(args[0], (list, tuple)):
            _VirthubConnectorImpl.start_load_kv(self, args[0], *args[1:], **kwargs)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Pull this layer's matched prefix blocks into the local cache."""
        meta = self._connector_metadata
        if not isinstance(meta, VirthubConnectorMetadata) or not meta.loads:
            return
        layer_idx = extract_layer_index(str(layer_name))
        from vllm.model_executor.layers.attention.attention import (
            get_attention_context,
        )

        _, _, kv_layer, _ = get_attention_context(str(layer_name))
        if kv_layer is None:
            return
        provider = self._block_transfer_info_provider
        buf_base = int(kv_layer.data_ptr())
        for req_id, (local_ids, num_load, prefix_hash) in meta.loads.items():
            daemon_payload: bytes | None = None
            with _SAVED_LOCK:
                layer_metas = _SAVED_BLOCKS.get(prefix_hash, {}).get(layer_idx)
            if not layer_metas:
                # Cross-process store: pull this layer's payload from the
                # daemon registry and write it into the local cache range.
                payloads = _registry_get(prefix_hash)
                daemon_payload = payloads.get(layer_idx)
                if daemon_payload is None:
                    continue
                first_base = 0
                if provider is not None and local_ids:
                    info = provider(local_ids[0])
                    if info is not None and len(getattr(info, "metadata", b"")) >= 8:
                        first_base = struct.unpack_from("<Q", info.metadata, 0)[0]
                try:
                    import torch  # noqa: PLC0415

                    kv_layer[first_base : first_base + len(daemon_payload)].copy_(
                        torch.frombuffer(daemon_payload, dtype=torch.uint8)
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("registry load failed: %s", exc)
                    continue
                logger.info(
                    "Loaded %d bytes from the daemon store into layer %d for %s",
                    len(daemon_payload), layer_idx, req_id,
                )
                continue
            for local_bid, remote in zip(
                local_ids[:num_load], layer_metas[:num_load]
            ):
                base_ptr = 0
                if provider is not None:
                    info = provider(local_bid)
                    if info is not None and len(getattr(info, "metadata", b"")) >= 8:
                        base_ptr = struct.unpack_from(
                            "<Q", info.metadata, 0
                        )[0]
                self._client.swap_in_remote_block(
                    peer_addr=remote["peer"],
                    remote_vaddr=remote["vaddr"],
                    remote_rkey=remote["rkey"],
                    local_vaddr=buf_base + base_ptr,
                    size_bytes=remote["size"],
                )
            logger.info(
                "Loaded %d blocks into layer %d for %s",
                min(len(local_ids), num_load), layer_idx, req_id,
            )
        # The loads stay bound: every attention layer consumes its own row;
        # the base clears the metadata after the step.

    def wait_for_save(self, *args: Any, **kwargs: Any) -> None:
        """Registrations are synchronous; nothing to wait for."""
