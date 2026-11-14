"""Fail-closed adapter for an already extracted LightGlue matcher state dict.

Call load_checked(self.matcher, cleaned) INSTEAD OF the partial-update workaround.
Do not pass an entire multi-model training checkpoint: extract matcher state first.
"""
import re


def prepare_state(model, cleaned):
    expected = model.state_dict()
    converted = {}
    for key, value in cleaned.items():
        new_key = re.sub(r'^(self_attn|cross_attn)\.(\d+)\.',
                         lambda m: f'transformers.{m[2]}.{m[1]}.', key)
        if new_key in converted:
            raise ValueError(f'Duplicate checkpoint destination: {new_key}')
        converted[new_key] = value
    unexpected = sorted(set(converted) - set(expected))
    missing = sorted(set(expected) - set(converted))
    bad_shapes = [k for k in converted.keys() & expected.keys()
                  if converted[k].shape != expected[k].shape]
    # Upstream computes this buffer from the layer count; it is not learned.
    allowed = {'confidence_thresholds'} - set(dict(model.named_parameters()))
    if unexpected or set(missing) - allowed or bad_shapes:
        raise RuntimeError(f'Incompatible checkpoint. Missing={missing}; '
                           f'unexpected={unexpected}; shape mismatch={bad_shapes}')
    for key in missing:
        converted[key] = expected[key]
    return converted, len(cleaned), missing


def load_checked(model, cleaned):
    converted, loaded, retained = prepare_state(model, cleaned)
    model.load_state_dict(converted, strict=True)
    print(f'Loaded {loaded} checkpoint state entries; retained only buffers: {retained}')
    return model
