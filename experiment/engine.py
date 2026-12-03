"""vLLM generation engine wrapper."""

import hashlib
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import vllm
from huggingface_hub import snapshot_download
from transformers import AutoConfig
from vllm import LLM, SamplingParams

try:
    from vllm.sampling_params import StructuredOutputsParams as _Constraint
    _KEY = "structured_outputs"
except ImportError:
    from vllm.sampling_params import GuidedDecodingParams as _Constraint
    _KEY = "guided_decoding"

DATE = "15 Oct 2026"
MAX_MODEL_LEN = 32768


def stage(src: str, threads: int = 8) -> tuple[str, int]:
    """Copy model snapshot to /dev/shm to avoid slow GPFS mmap loads."""
    dst = os.path.join("/dev/shm", os.environ.get("USER", "u"), os.path.basename(src))
    t0 = time.time()
    if not os.path.exists(dst):
        tmp = dst + ".partial"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        names = [
            name for name in os.listdir(src)
            if os.path.isfile(os.path.join(src, name))
        ]
        with ThreadPoolExecutor(threads) as ex:
            def _copy(name):
                shutil.copyfile(os.path.join(src, name), os.path.join(tmp, name))
            list(ex.map(_copy, names))
        os.rename(tmp, dst)
    return dst, round(time.time() - t0)


class Engine:
    def __init__(self, hf: str, tp: int, schema: dict | None):
        local, stage_seconds = stage(snapshot_download(hf))
        print(f"stage {hf} {stage_seconds}s", flush=True)
        t0 = time.time()
        backend = {}
        if os.environ.get("VLLM_BATCH_INVARIANT"):
            backend["attention_backend"] = "FLASH_ATTN"

        self.llm = LLM(
            model=local,
            tensor_parallel_size=tp,
            dtype="bfloat16",
            max_model_len=MAX_MODEL_LEN,
            enable_prefix_caching=True,
            seed=0,
            **backend,
        )
        self.tok = self.llm.get_tokenizer()
        self.max_model_len = MAX_MODEL_LEN
        self.constraint = _Constraint(json=schema) if schema else None

        model_cfg = getattr(self.llm.llm_engine, "model_config", None)
        self.info = {
            "vllm": vllm.__version__,
            "container": os.environ.get("CONTAINER"),
            "model": hf,
            "revision": getattr(AutoConfig.from_pretrained(hf), "_commit_hash", None),
            "tp": tp,
            "dtype": "bfloat16",
            "max_model_len": MAX_MODEL_LEN,
            "prefix_caching": True,
            "structured_output": _KEY if schema else None,
            "logprobs": "chosen token only",
            "logprobs_mode": getattr(model_cfg, "logprobs_mode", None),
            "batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT"),
            "date_string": DATE,
            "stage_seconds": stage_seconds,
            "load_seconds": round(time.time() - t0),
        }

    def prompt_ids(self, messages: list[dict]) -> tuple[list[int], str]:
        text = self.tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            date_string=DATE,
        )
        ids = self.tok.encode(text, add_special_tokens=False)
        digest = hashlib.sha256(text.encode()).hexdigest()
        return ids, digest

    def generate(
        self,
        prompts: list[list[int]],
        params: list[dict],
        constrained: bool = True,
    ) -> list[dict]:
        sampling_params = []
        constraint = self.constraint if constrained else None
        for p in params:
            kwargs = dict(p)
            kwargs["logprobs"] = 0
            kwargs[_KEY] = constraint
            sampling_params.append(SamplingParams(**kwargs))

        inputs = [{"prompt_token_ids": ids} for ids in prompts]
        outs = self.llm.generate(inputs, sampling_params, use_tqdm=False)

        results = []
        for out in outs:
            choice = out.outputs[0]
            lps = None
            if choice.logprobs:
                lps = [next(iter(d.values())).logprob for d in choice.logprobs]
            metrics = getattr(out, "metrics", None)
            results.append({
                "text": choice.text,
                "finish_reason": choice.finish_reason,
                "completion_tokens": len(choice.token_ids),
                "cached_tokens": getattr(out, "num_cached_tokens", None),
                "logprobs": lps,
                "metrics": vars(metrics) if metrics else None,
            })
        return results
