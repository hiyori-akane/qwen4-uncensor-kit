"""PLE テーブルだけを CPU に常駐させる（import すると有効になる）。

transformers の自動配置は、PLE（約41GB）が読み込み時点で GPU に入ると GPU に置き、後ろの層があふれる。
明示の device_map（config.toml）で CPU に読み込み、accelerate のオフロード用フックは付けない。
PLE の forward は、埋め込みのある device に id を送って結果を戻すので、フックは不要。
"""
import transformers.integrations.accelerate as T

PLE = "ple.ple_embedding.ngram_embedding.weight"
_original = T.dispatch_model


def _dispatch(model, **kwargs):
    device_map = kwargs.get("device_map") or {}
    cpu = [name for name, device in device_map.items() if device == "cpu"]
    if cpu and all(name.endswith(PLE) for name in cpu):
        model.hf_device_map = {"": 0}
        return model
    return _original(model, **kwargs)


T.dispatch_model = _dispatch
