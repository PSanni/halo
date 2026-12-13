"""Run the search-agent environmental GRPO on Modal, in ONE container with 2 GPUs:

  GPU 0: Halo trainer (full fine-tune, FSDP2 on one rank)
  GPU 1: vLLM 0.32.0 rollout server (NCCL weight sync from the trainer) + the retrieval service

Halo documents environmental GRPO on Modal only as "bring your own rollout server", and the trainer and
the server come from two images. This app puts vLLM in a separate venv inside the Halo training image,
with the same Halo vLLM patches and NCCL pin that Dockerfile.vllm applies, so both run on one host.

    modal run search_agent/modal_app.py::upload           # corpus + dataset -> Volume (once)
    modal run search_agent/modal_app.py::smoke            # 2 tiny steps
    modal run --detach search_agent/modal_app.py::train   # the run (resumes from the newest checkpoint)
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import threading
import time

import modal

HALO_TAG = "1.3.1"
VLLM_VERSION = "0.32.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
GPU = os.environ.get("SEARCH_GPU", "H100:2")
HERE = pathlib.Path(__file__).resolve().parent          # search_agent/
ROOT = HERE.parent                                       # Halo checkout root (docker/, uv.lock)
PROJ = "/root/proj"
PYPATH = f"{PROJ}:{PROJ}/search_agent/vendor"            # search_agent + the vendored agent/, reward/
VOL = "/mnt/halo"
CONFIG = "grpo_search_qwen3_4b_full.yaml"
# Modal reserves 0.125 CPU by default; at that the search service handled ~35 searches/s, at 16 CPUs
# ~130-180/s (bench_service.py on step-6 episodes). The trainer container also runs vLLM's engine loop
# and the Ray rollout actors, so it gets more.
CPUS = 32

PATCHES = ("vllm_layerwise_reload_patch.py", "vllm_weight_transfer_reinit_patch.py",
           "vllm_reasoning_forced_end_patch.py", "vllm_thinking_budget_completion_patch.py",
           "vllm_image_identity_patch.py", "vllm_topp_split_guard_patch.py", "sitecustomize.py")

_base = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_TAG}")
    .entrypoint([])
    .add_local_dir(ROOT / "docker", "/opt/halo_docker", copy=True)
    .add_local_file(ROOT / "uv.lock", "/opt/halo_docker/uv.lock", copy=True)
    .run_commands(
        # vLLM + the retrieval service's deps in their own venv (own torch), away from the trainer's
        "pip install -q uv",
        "uv venv /opt/vllm --python 3.12",
        f"uv pip install --python /opt/vllm/bin/python vllm=={VLLM_VERSION} sentence-transformers faiss-cpu",
        # Halo's server-side patches, as Dockerfile.vllm applies them
        "cp /opt/halo_docker/engine_source_patch.py /opt/halo_docker/vllm/patches/patch_vllm_source.py /opt/",
        "cd /opt && /opt/vllm/bin/python patch_vllm_source.py",
        "mkdir -p /opt/vllm_patches && cd /opt/halo_docker/vllm/patches && cp " + " ".join(PATCHES) + " /opt/vllm_patches/",
        "mkdir -p /opt/nccl_compat/halo/weight_sync/transport && touch /opt/nccl_compat/halo/__init__.py "
        "/opt/nccl_compat/halo/weight_sync/__init__.py /opt/nccl_compat/halo/weight_sync/transport/__init__.py "
        "&& echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' "
        "> /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py",
        # one NCCL runtime on both ends of the weight sync
        "V=$(python3 /opt/halo_docker/nccl_pin.py /opt/halo_docker/uv.lock) && "
        "uv pip install --python /opt/vllm/bin/python --no-deps nvidia-nccl-cu13==$V && "
        "mkdir -p /opt/halo-nccl && ln -sf $(/opt/vllm/bin/python -c \"from importlib.metadata import distribution; "
        "print(distribution('nvidia-nccl-cu13').locate_file('nvidia/nccl/lib/libnccl.so.2'))\") /opt/halo-nccl/libnccl.so.2",
    )
    .env({
        "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": f"{VOL}/hf",
        "TMPDIR": "/tmp", "WANDB_PROJECT": "halo-search-agent",  # local disk: Ray puts its session dir and sockets here
    })
)
image = _base.add_local_dir(HERE, f"{PROJ}/search_agent", ignore=["__pycache__", "*.pyc"])

app = modal.App("halo-search-agent", image=image)
volume = modal.Volume.from_name("halo-search-runs", create_if_missing=True, version=2)
secrets = [modal.Secret.from_name("wandb")]  # WANDB_API_KEY

NCCL_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_DEBUG": "WARN"}


def _venv_env(**extra: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH")}
    env["LD_LIBRARY_PATH"] = "/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
    env["PATH"] = "/opt/vllm/bin:" + env.get("PATH", "")
    env.update(NCCL_ENV)
    env.update(extra)
    return env


def _wait(url: str, name: str, proc: subprocess.Popen, timeout: int = 1800) -> None:
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited with {proc.returncode}")
        try:
            urllib.request.urlopen(url, timeout=5)
            print(f"[{name}] up after {time.time() - t0:.0f}s", flush=True)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f"{name} not up after {timeout}s")


def _committer(stop: threading.Event) -> None:
    while not stop.wait(600):
        try:
            volume.commit()
        except Exception as e:  # keep training
            print(f"[commit] {e}", flush=True)


def _run(trainer_args: list[str], serve_model: str = MODEL, config: str = CONFIG) -> int:
    for d in ("hf", "tmp", "checkpoints", "logs"):
        pathlib.Path(VOL, d).mkdir(parents=True, exist_ok=True)

    svc = subprocess.Popen(
        ["/opt/vllm/bin/python", "-m", "search_agent.service", "--data-root", f"{VOL}/data",
         "--corpus", os.environ.get("SEARCH_CORPUS", "musique_full"), "--port", "8765"],
        cwd=PROJ, env=_venv_env(CUDA_VISIBLE_DEVICES="1", PYTHONPATH=PYPATH))
    vllm = subprocess.Popen(
        ["/opt/vllm/bin/vllm", "serve", serve_model, "--tokenizer", MODEL, "--port", "8000", "--gpu-memory-utilization", "0.85",
         "--max-model-len", "16384", "--dtype", "auto", "--weight-transfer-config", '{"backend": "nccl"}',
         "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching"],
        env=_venv_env(CUDA_VISIBLE_DEVICES="1", PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat",
                      VLLM_SERVER_DEV_MODE="1", VLLM_USE_V2_MODEL_RUNNER="1",
                      VLLM_NCCL_SO_PATH="/opt/halo-nccl/libnccl.so.2", VLLM_ENFORCE_STRICT_TOOL_CALLING="0"))
    try:
        _wait("http://127.0.0.1:8765/health", "search service", svc)
        _wait("http://127.0.0.1:8000/health", "vllm", vllm)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=f"{PYPATH}:/workspace", DIST_NCCL_TIMEOUT_MINUTES="75", **NCCL_ENV)
        cmd = ["torchrun", "--nproc_per_node=1", f"{PROJ}/search_agent/train_search.py",
               f"{PROJ}/search_agent/{config}", *trainer_args]
        print("[trainer]", " ".join(cmd), flush=True)
        stop = threading.Event()
        threading.Thread(target=_committer, args=(stop,), daemon=True).start()
        rc = subprocess.call(cmd, cwd="/workspace", env=env)
        stop.set()
        return rc
    finally:
        for p in (vllm, svc):
            p.terminate()
        volume.commit()


@app.function(gpu=GPU, volumes={VOL: volume}, secrets=secrets, timeout=2 * 3600, cpu=CPUS)
def smoke_remote() -> int:
    # 2 rounds of 2 questions x 8 rollouts, one update each
    return _run(["--max_steps=2", "--steps_per_generation=16", "--gradient_accumulation_steps=16",
                 f"--output_dir={VOL}/checkpoints/smoke", "--save_steps=1000"])


@app.function(volumes={VOL: volume}, timeout=900, cpu=2)
def check_remote(trainer_args: list[str], config: str = CONFIG) -> tuple[int, str]:
    """Parse the training config with Halo's own parser and validation, on CPU, before any GPU is paid for."""
    env = dict(os.environ, PYTHONPATH=f"{PYPATH}:/workspace", DIST_NCCL_TIMEOUT_MINUTES="75")
    p = subprocess.run(["python", f"{PROJ}/search_agent/check_config.py",
                        f"{PROJ}/search_agent/{config}", *trainer_args],
                       cwd="/workspace", env=env, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr[-3000:]


@app.function(gpu=GPU, volumes={VOL: volume}, secrets=secrets, timeout=24 * 3600, cpu=CPUS)
def train_remote() -> int:
    out = pathlib.Path(VOL, "checkpoints", "halo-ft-4b-lr4e6-001")
    resume = ["--resume_from_checkpoint=true"] if out.exists() and any(out.glob("checkpoint-*")) else []
    return _run(resume)


# Run 2 (user, 2026-12-09): continue from halo-ft-4b-lr4e6-001/checkpoint-10 (769 set 0.466, before the out-of-turns
# habit of checkpoint-20) with a lower LR; fresh optimizer, same yaml otherwise.
NAME2 = "halo-ft-4b-lr1e6-from10-001"
INIT2 = f"{VOL}/checkpoints/halo-ft-4b-lr4e6-001/checkpoint-10"
ARGS2 = [f"--model_name_or_path={INIT2}", "--learning_rate=1.0e-06", "--max_steps=50",
         f"--output_dir={VOL}/checkpoints/{NAME2}", f"--run_name={NAME2}"]


@app.function(gpu=GPU, volumes={VOL: volume}, secrets=secrets, timeout=24 * 3600, cpu=CPUS)
def train2_remote() -> int:
    out = pathlib.Path(VOL, "checkpoints", NAME2)
    resume = ["--resume_from_checkpoint=true"] if out.exists() and any(out.glob("checkpoint-*")) else []
    os.environ.update(WANDB_RUN_ID="918ec9e1", WANDB_RESUME="allow")  # append to run 2's W&B run (Halo stamps a new id per launch)
    return _run(ARGS2 + resume, serve_model=INIT2)


@app.local_entrypoint()
def check2() -> None:
    rc, out = check_remote.remote(ARGS2)
    print(out)
    sys.exit(rc)


# Run 2 continued from global step 40 on a new question mix (user, 2026-12-10): it levelled off at global steps 30-40
# (769 set 0.596, 0.591), losing most on 3-4-hop questions. 25% 2-hop, 45% 3-hop, 30% 4-hop unseen questions
# (make_hop_mix.py); a true resume of checkpoint-30: same output dir, optimizer state, step counter and W&B run.
# The dataloader skips the trained steps' row count, so the new data starts at its row 960 (it is shuffled).
INIT3 = f"{VOL}/checkpoints/{NAME2}/checkpoint-30"
CONFIG3 = "grpo_search_qwen3_4b_hop34.yaml"


@app.function(gpu=GPU, volumes={VOL: volume}, secrets=secrets, timeout=24 * 3600, cpu=CPUS)
def train3_remote() -> int:
    if not pathlib.Path(INIT3, "optimizer.pt").exists():
        raise FileNotFoundError(f"nothing to resume at {INIT3}")
    os.environ.update(WANDB_RUN_ID="918ec9e1", WANDB_RESUME="allow")
    return _run(["--resume_from_checkpoint=true"], serve_model=INIT3, config=CONFIG3)


@app.local_entrypoint()
def check3() -> None:
    rc, out = check_remote.remote([], CONFIG3)
    print(out)
    sys.exit(rc)


# Global step 50 (run 2 checkpoint-40, the end of stage 3): the submitted model.
INIT4 = f"{VOL}/checkpoints/{NAME2}/checkpoint-40"


@app.local_entrypoint()
def upload(data_root: str = "data", dataset_dir: str = "", corpus: str = "musique_full") -> None:
    files = ("texts.jsonl", "docs.jsonl", "embeddings.faiss", "docid_to_row.json", "id_salt.json",
             "questions_validation.jsonl")
    with volume.batch_upload(force=True) as b:
        for f in files:
            src = pathlib.Path(data_root, corpus, f)
            if src.exists():
                b.put_file(str(src), f"/data/{corpus}/{f}")
        if dataset_dir:
            b.put_directory(dataset_dir, "/data/search_train")
    print("uploaded")


@app.local_entrypoint()
def smoke() -> None:
    sys.exit(smoke_remote.remote())


@app.local_entrypoint()
def check() -> None:
    rc, out = check_remote.remote([])
    print(out)
    sys.exit(rc)


@app.local_entrypoint()
def train() -> None:
    rc, out = check_remote.remote([])
    print(out)
    if rc != 0 or "CONFIG OK" not in out:
        sys.exit("config check failed: no GPU launched")
    sys.exit(train_remote.remote())


# ---- Submission eval: the public Halo images, unmodified (competition rerun conditions) ----
HALO_IMAGE = modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_TAG}").entrypoint([])
VLLM_IMAGE = modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-{VLLM_VERSION}-{HALO_TAG}").entrypoint([])


@app.function(image=HALO_IMAGE, cpu=2, timeout=900)
def public_image_check() -> str:
    import subprocess as sp
    return sp.run(["python", "-c", "import faiss, numpy, sentence_transformers, huggingface_hub, halo, sys; "
                   "print(sys.version.split()[0], 'faiss', faiss.__version__, 'st', sentence_transformers.__version__, "
                   "'hub', huggingface_hub.__version__)"], capture_output=True, text=True).stdout


@app.function(image=VLLM_IMAGE, cpu=2, timeout=900)
def public_vllm_check() -> str:
    import subprocess as sp
    p = sp.run("which vllm python python3; python3 -c 'import vllm; print(vllm.__version__)'", shell=True,
               capture_output=True, text=True)
    return p.stdout + p.stderr[-500:]


@app.local_entrypoint()
def public_check() -> None:
    print(public_image_check.remote())
    print(public_vllm_check.remote())


# The eval data as published (eval_search.py --data): corpus files the service loads + the 769 eval questions
EVAL_DATA = f"{VOL}/data/search_eval"
SUB = modal.Dict.from_name("halo-sub-eval", create_if_missing=True)
CHECKOUT = HALO_IMAGE.add_local_dir(ROOT, "/workspace", ignore=[".git", "**/__pycache__", "**/*.pyc", "wandb",
                                                                  "search_agent/v2eval/eval_outputs/*/**",
                                                                  "search_agent/v2eval/eval_outputs/*.json*"])


@app.function(image=VLLM_IMAGE, gpu="H100", volumes={VOL: volume}, timeout=6 * 3600, cpu=8)
def sub_vllm(model: str, run: str, key: str) -> None:
    """The model served as docker-compose.vllm.yml serves it (same image, same flags), plus the eval's name and
    context, behind a key; reachable through a tunnel until the run is marked done."""
    import subprocess as sp
    cmd = ["vllm", "serve", model, "--port", "8000", "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.85",
           "--dtype", "auto", "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
           "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
           "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
           "--served-model-name", "search", "--max-model-len", "16384", "--api-key", key]
    proc = sp.Popen(cmd, env={**os.environ, "VLLM_SERVER_DEV_MODE": "1", "HF_HOME": f"{VOL}/hf"})
    try:
        _wait("http://127.0.0.1:8000/health", "vllm", proc)
        with modal.forward(8000) as tunnel:
            SUB[run] = tunnel.url
            while SUB.get(run + ":done") is None and proc.poll() is None:
                time.sleep(5)
    finally:
        proc.terminate()


@app.function(image=CHECKOUT, volumes={VOL: volume}, timeout=4 * 3600, cpu=16, memory=32768)
def sub_eval(url: str, key: str, seed: int, out: str, limit: int = 0, questions: str = "eval/musique_769.jsonl") -> str:
    import subprocess as sp
    p = sp.run(["python", "search_agent/eval_search.py", "--base_url", url + "/v1", "--model", "search",
                "--seed", str(seed), "--out", f"/tmp/{out}", "--data", EVAL_DATA, "--limit", str(limit),
                "--questions", questions],
               cwd="/workspace", env={**os.environ, "VLLM_API_KEY": key, "HF_HOME": f"{VOL}/hf"},
               capture_output=True, text=True)
    dst = pathlib.Path(VOL, "evals", "submission", out)
    dst.mkdir(parents=True, exist_ok=True)
    sp.run(f"cp -r /tmp/{out}/*.json /tmp/{out}/*.jsonl /tmp/{out}/*.log {dst}/ 2>/dev/null", shell=True)
    (dst / "eval_stdout.log").write_text(p.stdout[-200000:] + "\n--- stderr ---\n" + p.stderr[-200000:])
    volume.commit()
    return f"rc={p.returncode}\n{p.stdout[-1500:]}\n{p.stderr[-2500:]}"


@app.local_entrypoint()
def subeval(model: str, tag: str, seeds: str = "0,1,2", limit: int = 0, questions: str = "eval/musique_769.jsonl") -> None:
    """One served model, one eval per seed against it: modal run search_agent/modal_app.py::subeval --model ..."""
    import secrets
    run, key = f"{tag}-{int(time.time())}", secrets.token_hex(16)
    server = sub_vllm.spawn({"step50": INIT4, "base": MODEL}.get(model, model), run, key)
    try:
        for _ in range(1800):
            if SUB.get(run):
                break
            time.sleep(2)
        else:
            raise SystemExit("vLLM did not come up")
        print("vllm up", flush=True)
        for seed in map(int, seeds.split(",")):
            print(f"seed {seed}:", sub_eval.remote(SUB[run], key, seed, f"{tag}-s{seed}", limit, questions), flush=True)
    finally:
        SUB[run + ":done"] = True
        server.get()


# Hugging Face upload for the submission (user, 2026-12-13): PRIVATE repos under the user's personal account.
# The token is a Modal secret the user creates: modal secret create huggingface-psanni HF_TOKEN=<token>
HF_MODEL = "PSanni/Qwen3-4B-Instruct-2507-search-agent-halo"
HF_DATA = "PSanni/halo-search-agent-musique"
HF_OWNER = "PSanni"
HF_SPACE = "PSanni/halo-search-agent"
CARDS = HALO_IMAGE.add_local_dir(HERE / "hf", "/cards")


@app.function(image=CARDS, volumes={VOL: volume}, secrets=[modal.Secret.from_name("huggingface-psanni")],
              timeout=3 * 3600, cpu=4, memory=16384)
def hf_upload_remote(what: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()["name"]
    if who != HF_OWNER:
        raise SystemExit(f"token belongs to {who!r}, not {HF_OWNER!r}: nothing uploaded")
    done = []
    if what == "space":  # the writeup, a public static Space (the participant's word, 2026-12-13)
        api.create_repo(HF_SPACE, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        for f in ("README.md", "index.html"):
            api.upload_file(path_or_fileobj=f"/cards/space/{f}", path_in_repo=f, repo_id=HF_SPACE, repo_type="space")
        done.append(f"space https://huggingface.co/spaces/{HF_SPACE}")
    if what == "public":  # the participant's word, 2026-12-13
        api.update_repo_settings(HF_MODEL, private=False, repo_type="model")
        api.update_repo_settings(HF_DATA, private=False, repo_type="dataset")
        done.append("both repos public")
    if what == "cards":  # README only, both repos
        api.upload_file(path_or_fileobj="/cards/model_card.md", path_in_repo="README.md", repo_id=HF_MODEL)
        api.upload_file(path_or_fileobj="/cards/dataset_card.md", path_in_repo="README.md", repo_id=HF_DATA,
                        repo_type="dataset")
        done.append("cards updated")
    if what in ("model", "all"):
        api.create_repo(HF_MODEL, repo_type="model", private=True, exist_ok=True)
        files = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "chat_template.jinja"]
        for f in files:
            api.upload_file(path_or_fileobj=f"{INIT4}/{f}", path_in_repo=f, repo_id=HF_MODEL)
        api.upload_file(path_or_fileobj="/cards/model_card.md", path_in_repo="README.md", repo_id=HF_MODEL)
        done.append(f"model {HF_MODEL}: {files + ['README.md']}")
    if what in ("data", "all"):
        api.create_repo(HF_DATA, repo_type="dataset", private=True, exist_ok=True)
        files = {f"{EVAL_DATA}/musique_full/{f}": f"musique_full/{f}"
                 for f in ("texts.jsonl", "embeddings.faiss", "docid_to_row.json", "id_salt.json")}
        files[f"{EVAL_DATA}/eval/musique_769.jsonl"] = "eval/musique_769.jsonl"
        files[f"{VOL}/data/search_train/train.jsonl"] = "train/stage1_2.jsonl"
        files[f"{VOL}/data/search_train_h34/train.jsonl"] = "train/stage3_hop34.jsonl"
        files["/cards/dataset_card.md"] = "README.md"
        for src, dst in files.items():
            api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=HF_DATA, repo_type="dataset")
        done.append(f"dataset {HF_DATA}: {sorted(files.values())}")
    return "\n".join(done)


@app.local_entrypoint()
def hf_upload(what: str = "all") -> None:
    """modal run search_agent/modal_app.py::hf_upload --what all|model|data|cards|public|space  (creates PRIVATE repos)"""
    print(hf_upload_remote.remote(what))
