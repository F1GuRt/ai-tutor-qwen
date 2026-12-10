"""Kaggle (GPU T4 x2): воспроизводит model.gguf из кода репозитория.

Задачи train.csv учатся на эталонах организаторов, новые темы — на задачах и ответах учителя
из data/teacher/teacher_B.jsonl (лежат в репозитории). По умолчанию сразу дообучает: ~40 мин.
С REGENERATE_TEACHER = True сначала заново генерирует новые темы учителем Qwen3.5-35B-A3B (скачивание 21 ГБ и генерация).
"""

import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile

import requests

SRC = "/kaggle/working/src"
REPO_URL = ""
REGENERATE_TEACHER = False
TEACHER_ARGS = "--skip-a"  # задание A (ответы на train.csv) в обучении v3 не используется
LLAMA_TAG = "b13075"
TEACHER_REPO, TEACHER_FILE = "unsloth/Qwen3.5-35B-A3B-GGUF", "Qwen3.5-35B-A3B-Q4_K_M.gguf"


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def unpack_sources():
    if REPO_URL:
        sh(f"git clone -q --depth 1 {REPO_URL} {SRC}")
        return
    base = glob.glob("/kaggle/input/**/tutor-src*", recursive=True)
    base = base[0] if base else "/kaggle/input/tutor-src"
    shutil.copytree(base, SRC, dirs_exist_ok=True)
    for z in glob.glob(f"{SRC}/**/*.zip", recursive=True):
        with zipfile.ZipFile(z) as f:
            f.extractall(os.path.dirname(z))
        os.remove(z)
    sh(f"find {SRC} -maxdepth 2 | head -40")


def start_teacher():
    # рантайм CUDA (libcudart, libcublas) в сборке llama.cpp не входит, он лежит отдельным архивом
    for archive in (f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"):
        sh(f"mkdir -p /tmp/llama && cd /tmp/llama && curl -fsSL "
           f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{archive} | tar xz")
    server = subprocess.run("find /tmp/llama -name llama-server -type f | head -1", shell=True,
                            capture_output=True, text=True).stdout.strip()
    # путь к драйверу (libcuda.so.1) уже лежит в LD_LIBRARY_PATH, его нельзя затирать
    libs = ":".join(sorted({os.path.dirname(p) for p in glob.glob("/tmp/llama/**/*.so*", recursive=True)})
                    + [os.environ.get("LD_LIBRARY_PATH", "")])
    probe = subprocess.run([server, "--list-devices"], capture_output=True, text=True,
                           env=dict(os.environ, LD_LIBRARY_PATH=libs))
    devices = probe.stdout + probe.stderr
    print(devices, flush=True)
    if "CUDA" not in devices:
        raise RuntimeError("llama.cpp не видит GPU")
    from huggingface_hub import hf_hub_download
    model = hf_hub_download(TEACHER_REPO, TEACHER_FILE, local_dir="/tmp/teacher")
    env = dict(os.environ, LD_LIBRARY_PATH=libs)
    log = open("/kaggle/working/teacher_server.log", "w")
    proc = subprocess.Popen([server, "-m", model, "-ngl", "99", "--split-mode", "layer", "-np", "8",
                      "-c", "40960", "--host", "127.0.0.1", "--port", "8080", "-fa", "on"],
                     env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(900):
        try:
            if requests.get("http://127.0.0.1:8080/health", timeout=2).status_code == 200:
                print("учитель готов", flush=True)
                return proc
        except requests.RequestException:
            pass
        time.sleep(2)
    raise RuntimeError("llama-server не поднялся, см. teacher_server.log")


if __name__ == "__main__":
    unpack_sources()
    if REGENERATE_TEACHER:
        sh("pip install -q huggingface_hub")
        teacher = start_teacher()
        sh(f"rm -f {SRC}/data/teacher/*.jsonl")
        sh(f"cd {SRC} && {sys.executable} train/teacher.py --out {SRC}/data/teacher " + TEACHER_ARGS)
        teacher.terminate()
        teacher.wait()
        sh(f"cp {SRC}/data/teacher/*.jsonl /kaggle/working/")
    sh("pip install -q -U 'transformers>=5' peft accelerate flash-linear-attention 2>&1 | tail -1")
    sh(f"cd {SRC} && python train/build_sft.py")
    sh(f"cd {SRC} && torchrun --nproc_per_node 2 train/sft.py --data data/sft/sft_full.jsonl --out /kaggle/working")
    sh("ls -la /kaggle/working")
