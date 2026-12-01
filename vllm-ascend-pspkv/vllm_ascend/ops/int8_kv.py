"""Python fallbacks for INT8 KV quantize/dequantize.

The benchmark path currently uses the vendor FIA antiquant kernel
(``AscendC8AttentionBackendImpl``).  These helpers are the reference used to
validate the Ascend C kernels under ``csrc/attention/int8_kv`` and to build a
future fused decode kernel.
"""

from vllm_ascend.attention.attention_int8_kv import (
    dequantize_kv_int8,
    quantize_kv_int8,
)

__all__ = ["quantize_kv_int8", "dequantize_kv_int8"]
