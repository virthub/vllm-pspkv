# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Disjoint module ranges; parent attention/decoder modules are not timed."""


def component_name(name):
    leaf = name.rsplit(".", 1)[-1]
    if leaf in {"q_proj", "k_proj", "v_proj"}:
        return "qkv_projection"
    if leaf == "o_proj":
        return "output_projection"
    if leaf == "mlp":
        return "mlp"
    if leaf in {"input_layernorm", "post_attention_layernorm", "q_norm", "k_norm"}:
        return "normalization"
    if name in {"model.norm", "lm_head", "model.embed_tokens"}:
        return {
            "model.norm": "normalization",
            "lm_head": "lm_head",
            "model.embed_tokens": "embedding",
        }[name]
    return None


def attach(model, runtime):
    handles = []
    pending = {}

    def before(module, _):
        ctx = runtime.measure(pending[module][0])
        pending[module][1] = ctx
        ctx.__enter__()

    def after(module, _, output):
        pending[module][1].__exit__(None, None, None)

    if runtime.args.profile and runtime.args.profile_level != "communication":
        for name, module in model.named_modules():
            category = component_name(name)
            if category is not None:
                pending[module] = [category, None]
                handles.append(module.register_forward_pre_hook(before))
                handles.append(module.register_forward_hook(after))
    return handles
