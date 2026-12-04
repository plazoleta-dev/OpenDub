"""CosyVoice worker: runs inside CosyVoice's own venv (Python 3.11), not OpenDub's.

It must stay self-contained (standard library, torch, soundfile and CosyVoice's
repo only), since OpenDub is not installed in that venv. It runs with
the CosyVoice repo as its working directory. Protocol, one JSON object per line:

    worker → {"ready": true, "device": "...", "load_s": 9.0, "sample_rate": 24000}
    client → {"id": 1, "text": "...", "ref": "/abs/ref.wav", "out": "/abs/out.wav",
              "duration_factor": 1.0, "seed": 0}
    worker → {"id": 1, "ok": true, "seconds": 1.4} or {"id": 1, "ok": false, "error": "..."}

Cross-lingual cloning (the reference audio, no transcript); duration_factor is
passed as CosyVoice's speed (1/factor). Clips are written as 16-bit PCM: CosyVoice
saves float WAVs, which the pipeline's wave reader doesn't take.

stdout carries only the protocol: CosyVoice logs to stdout too, so file
descriptor 1 is pointed at stderr and the protocol gets a private copy of it.
The worker exits when stdin closes.
"""

import json
import os
import sys
import time
import traceback

PREFIX = "You are a helpful assistant.<|endofprompt|>"  # CosyVoice 3's system prompt


def transformers5_compat() -> None:
    """Bridge transformers 5 to the CosyVoice commit OpenDub pins, written for 4.x.

    - from_pretrained loads in the checkpoint's dtype since 5.0 (dtype="auto"), not float32:
      CosyVoice-BlankEN's config says bfloat16, and CosyVoice feeds that Qwen2 float32
      embeddings ("mat1 and mat2 must have the same dtype"). float32 again, as with 4.x.
    - inference_bistream reads the KV cache's length as cache[0][0].size(2), the legacy
      tuple layout; give DynamicCache that indexing back if this release dropped it.
    Must run before CosyVoice builds its model.
    """
    import torch
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        return
    from transformers import Qwen2ForCausalLM
    from transformers.cache_utils import DynamicCache

    load = Qwen2ForCausalLM.from_pretrained.__func__  # type: ignore[attr-defined]

    def from_pretrained(cls, *args, **kwargs):
        if "dtype" not in kwargs and "torch_dtype" not in kwargs:
            kwargs["dtype"] = torch.float32
        return load(cls, *args, **kwargs)

    Qwen2ForCausalLM.from_pretrained = classmethod(from_pretrained)  # type: ignore[assignment,method-assign]
    if not hasattr(DynamicCache, "__getitem__"):
        def layer(self, i):
            return self.layers[i].keys, self.layers[i].values

        DynamicCache.__getitem__ = layer  # type: ignore[attr-defined]


def pkg_resources_stand_in() -> None:
    """pyworld 0.3.4 (imported by cosyvoice.dataset.processor, which the model's yaml loads) reads its
    own version with pkg_resources.get_distribution, and pkg_resources is gone since setuptools 81;
    the venv needs 84.1 or later for its advisories. A stand-in with that one call, only if missing."""
    try:
        import pkg_resources  # noqa: F401
        return
    except ImportError:
        pass
    import importlib.metadata
    import types

    class Distribution:
        def __init__(self, name: str):
            self.project_name = name
            self.version = importlib.metadata.version(name)

    module = types.ModuleType("pkg_resources")
    module.get_distribution = Distribution  # type: ignore[attr-defined]
    sys.modules["pkg_resources"] = module


def soundfile_load() -> None:
    """CosyVoice reads the reference with torchaudio.load(path, backend='soundfile'), but since
    torchaudio 2.9 load ignores the backend and needs TorchCodec (and FFmpeg's libraries), which
    this venv doesn't have. Read it with soundfile, as torchaudio did before 2.9."""
    import torchaudio

    try:
        import torchcodec  # noqa: F401
        return
    except ImportError:
        pass
    import soundfile as sf
    import torch

    def load(uri, *args, **kwargs):
        data, sample_rate = sf.read(uri, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sample_rate  # (channels, frames), like torchaudio

    torchaudio.load = load


def main() -> None:
    protocol = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    model_dir = sys.argv[1]
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "third_party", "Matcha-TTS")]
    t0 = time.monotonic()
    import soundfile as sf
    import torch

    transformers5_compat()
    pkg_resources_stand_in()
    soundfile_load()
    from cosyvoice.cli.cosyvoice import AutoModel

    model = AutoModel(model_dir=model_dir)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    protocol.write(json.dumps({"ready": True, "device": device, "sample_rate": model.sample_rate,
                               "load_s": round(time.monotonic() - t0, 1)}) + "\n")

    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        try:
            t = time.monotonic()
            torch.manual_seed(req.get("seed", 0))
            speed = 1.0 / req.get("duration_factor", 1.0)
            chunks = model.inference_cross_lingual(PREFIX + req["text"], req["ref"], stream=False, speed=speed,
                                                   text_frontend=False)
            audio = torch.cat([c["tts_speech"] for c in chunks], dim=1).squeeze(0).cpu().numpy()
            tmp = req["out"] + ".part.wav"
            sf.write(tmp, audio, model.sample_rate, subtype="PCM_16")
            os.replace(tmp, req["out"])
            reply = {"id": req["id"], "ok": True, "seconds": round(time.monotonic() - t, 2)}
        except Exception as e:  # report and keep serving: one bad sentence must not kill the worker
            traceback.print_exc()
            reply = {"id": req["id"], "ok": False, "error": f"{type(e).__name__}: {e}"}
        protocol.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    main()
