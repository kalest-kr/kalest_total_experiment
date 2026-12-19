#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fc_v25_fused_pn_vs_bp.py (버전 25.0.0)

MNIST 단순 완전연결망 (784 → ReLU 128 → ReLU 64 → ReLU 32 → 출력 10 → softmax, 편향 없음) 에서
  V25_PN  표본별 양수·음수 교정 P, N 만 유지하면서, 간선마다 갱신 전 가중치를 한 번 읽어 배치 전체의 오차 전달 (P_prev, N_prev 누적) 과
          수정량 누적 (g = Σ_k (P − N)·H) 을 함께 처리하고, 그 간선의 가중치를 한 번만 갱신한다 (전체 G·Gp·Gn·가중치 사본·간선 텐서 없음).
  BP      표준 전역 역전파 (G_l = Dᵀ·H/b 를 모두 구한 뒤 W += η·G).
두 조건만 본 학습한다. v24 A안 (G = (P − N)ᵀ·H/b + 간선 블록 전달) 은 같은 상태 검산과 짧은 시간·메모리 비교에만 쓴다.

[필요] Python 3.9 이상 · NumPy (기본 실행). 간선 단위 JIT (EDGE_JIT) 에는 Numba 가 추가로 필요하다 — 없으면 NUMPY_ROW 로 자동 실행한다.
       어떤 패키지도 자동으로 설치하지 않는다.
[실행] PyCharm 에서 인자 없이 Run → 메뉴 1 (또는 Enter). 그 뒤에는 묻지 않고
       데이터 준비 → 학습 전 검산 → 워밍업 → 짧은 속도 비교 → 본 학습·검증 → 최종 test → 결과 저장·ZIP 까지 진행한다.
       epoch 수는 아래 EPOCHS 하나만 바꾼다 (기본 10). 결과: 이 .py 옆 runs_v25\\run_<날짜_시각>\\ 와 같은 이름의 ZIP.
[MNIST] 읽기만 한다 (내려받지 않는다). .py 옆 data\\mnist → C:\\Users\\ginok\\PyCharmMiscProject\\data\\mnist 의 mnist_uint8.npz,
       없으면 그 두 폴더 · .py 옆 mnist_cach\\MNIST\\raw · C:\\Users\\ginok\\PyCharmMiscProject\\mnist_cach\\MNIST\\raw 의 공식 IDX gzip 네 파일.
       모두 없을 때만 폴더를 한 번 묻는다. 임의 생성 자료로 대신 학습하지 않는다.
[V25_PN 실행 경로] 시작할 때 한 번 정하고 본 학습 중에는 바꾸지 않는다.
   EDGE_JIT   Numba 를 쓸 수 있으면: 간선 반복문 (j → i → 표본 k) 을 @njit(fastmath=False, parallel=False) 로 컴파일 (시간 측정 전에 컴파일).
   NUMPY_ROW  Numba 가 없거나 JIT 초기화가 안 되면: 출력 행 j 마다 그 행의 모든 입력 간선을 NumPy 로 함께 처리하는 행 단위 구현.
   수치 검산이 실패하면 경로를 바꾸지 않고 멈춘다.
[계산] CPU float64 · 단일 스레드 (BLAS·Numba) · 표본은 행, 뉴런은 열, W_l[j, i] = 이전 층 i → 현재 층 j
   순방향  H0 = X, H_l = max(H_(l−1)·W_lᵀ, 0) (l = 1, 2, 3), logits = H3·W4ᵀ, t = logits − max, u = exp(t), s = Σu, p = u/s,
           CE = mean(log s − t_y), D4 = onehot(y) − p, 출력에서만 P = max(D4, 0), N = max(−D4, 0)
   V25_PN  W4 → W3 → W2 → W1: 간선 (j, i) 마다 old = W[j, i], g = Σ_k (P[k,j] − N[k,j])·H_prev[k,i];
           l > 1 이고 H_prev[k,i] > 0 이면 old ≥ 0: P_prev += P·old, N_prev += N·old / old < 0: P_prev += N·(−old), N_prev += P·(−old);
           배치 누적이 끝난 뒤 W[j, i] = old + η·(g/b) 를 한 번. 층의 모든 간선을 끝낸 뒤에만 P, N ← P_prev, N_prev. W1 은 갱신만 (픽셀로 보내지 않음).
   BP      G_l = (Dᵀ·H_(l−1))/b; l > 1: D = (D·W_l)⊙(H_(l−1) > 0); 모든 G 를 구한 뒤 W_l += η_l·G_l
   초기값  W_l[j] = (2·비트 − 1)/√n_in (비트 = PCG64(SeedSequence([SEED, 19, l, j]))), W4 = default_rng([SEED, 9090, 32]) 정규 × 0.01/√32
   자료    공식 train 60,000 → 학습 50,000 · 검증 10,000 (클래스 비례, default_rng([SEED, 107])) · epoch e 순서 default_rng([SEED, 1010, e, 11])
[검산 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것]
  · Linux 컨테이너 (Python 3.13 · NumPy 2.5 · CPU 4) 에서만 실행했다. Numba 0.68.1 이 있는 환경 (EDGE_JIT) 과 없는 환경 (NUMPY_ROW) 을 각각 돌렸다.
    Windows · PyCharm 에서는 실행하지 못했다. Python 3.11 에서는 문법 컴파일과 'NumPy 없음' 안내만 확인했다 (3.9 · 3.10 은 이 환경에 없다).
  · 공식 MNIST 는 내려받지 않았다. 형식만 같은 합성 자료 (train 60,000 · test 10,000, 클래스별 수가 공식과 다름) 로 전체 흐름을 돌렸다.
    그래서 첫 배치 참고값 (인덱스 12157 … · CE 2.30258028901294 · 정답 2/16) 은 실제로 대조하지 못했다 (공식 자료가 아니면 '적용 안 됨' 으로 표시).
  · 학습 전 검산: EDGE_JIT 경로 78/78, NUMPY_ROW 경로 66/66 통과 — 검사 1~3 · 표본 순서 교환 · 부호 전환 · 순수 Python 간선 반복문 대조 ·
    작은 무작위 망에서 v24 A · BP 와 같은 상태 · 기울기 중앙 차분 · 검사 4 · 작업 메모리 구조와 tracemalloc 교차 확인.
  · 합성 자료 전체 실행: EDGE_JIT 2 · 10 epoch, NUMPY_ROW 2 epoch 가 끝까지 완료됐다. 두 경로의 2 epoch 최고 모델 가중치는 비트 단위로 같았고,
    같은 경로를 다시 실행해도 비트 단위로 같았다.
  · 일부러 고장 낸 변형 9 개 (표본마다 갱신 · 음수 가중치 분기 뒤바꿈 · P − N 하나로 전달 · 활성 마스크 누락 · 배치 평균 누락 · W 사본 ·
    NUMPY_ROW 마스크 누락 · 전체 G 저장 · 행렬곱 사용) 를 검산이 모두 실패로 잡았다.
  · 오류 경로: 검산 실패 (학습 없이 기록 저장) · ETA_HEAD = 1e300 (유한하지 않은 값에서 멈춤) · Ctrl+C · 데이터 없음 · 잘못된 메뉴 입력 ·
    /255 로 이미 나눈 자료 · NumPy 없음 안내를 확인했다.
  · 시간 · 메모리 수치는 이 컨테이너와 합성 자료의 결과라 사용자 컴퓨터의 결과를 대신하지 않는다.
"""
from __future__ import annotations

# ======================================================================
# 기본 설정 — 장기 실행은 EPOCHS 만 바꾼다
# ======================================================================
SEED = 20251011
EPOCHS = 10               # 장기 실행은 이 값만 변경
BATCH_SIZE = 16
EVAL_BATCH = 256
ETA_HIDDEN = 0.001
ETA_HEAD = 0.01
WARMUP_BATCHES = 20
BENCH_BATCHES = 64        # 세 구현을 짧게 비교할 배치 수
BENCH_ROUNDS = 3

import os

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS")
for _key in THREAD_ENV:                    # NumPy·Numba 를 불러오기 전에 단일 스레드로 고정한다
    os.environ[_key] = "1"

import ast
import contextlib
import csv
import datetime as _dt
import gzip
import hashlib
import inspect
import io
import json
import math
import platform
import statistics
import struct
import sys
import textwrap
import time
import traceback
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import numpy as np
except ImportError as _exc:                # main() 에서 현재 인터프리터에 맞는 설치 방법을 안내한다 (자동 설치하지 않는다)
    np = None  # type: ignore[assignment]
    _NUMPY_ERROR = str(_exc)
else:
    _NUMPY_ERROR = ""

VERSION = "25.0.0"
PROGRAM = "fc_v25_fused_pn_vs_bp"
DIMS = (784, 128, 64, 32, 10)                 # 픽셀 → 은닉 1·2·3 → 숫자 출력
MATS = ("W1", "W2", "W3", "W4")               # W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32]
CONDITIONS = ("V25_PN", "BP")                 # 본 학습 두 조건
CN, CB = CONDITIONS
CA24 = "V24_A"                                # 검산·짧은 비교 전용 (본 학습 안 함)
BENCH_METHODS = (CN, CA24, CB)                # 짧은 비교의 기본 순서 (라운드마다 한 칸씩 순환)
V24_BLOCK = 8                                 # v24 A안의 전달 블록 크기 (요청서 7 절)
N_TRAIN_ALL, N_TEST, N_DEV = 60000, 10000, 10000
ATOL, RTOL = 1e-12, 1e-10                     # 같은 상태 수식 비교 (float64 np.allclose)
REF_ATOL, REF_RTOL = 1e-12, 1e-6              # 반올림된 참고값 대조
G_TOTAL_BYTES = 8 * sum(DIMS[i] * DIMS[i + 1] for i in range(len(DIMS) - 1))   # v24·BP 의 G1~G4 합: 110,912 × 8 = 887,296 바이트
DEFAULT_SETTINGS = {"SEED": 20251011, "BATCH_SIZE": 16, "ETA_HIDDEN": 0.001, "ETA_HEAD": 0.01}

DEFAULT_MNIST_DIR = r"C:\Users\ginok\PyCharmMiscProject\data\mnist"
DEFAULT_IDX_DIR = r"C:\Users\ginok\PyCharmMiscProject\mnist_cach\MNIST\raw"
NPZ_NAME = "mnist_uint8.npz"
NPZ_KEYS = ("x_train", "y_train", "x_test", "y_test")
IDX_NAMES = {"x_train": "train-images-idx3-ubyte.gz", "y_train": "train-labels-idx1-ubyte.gz",
             "x_test": "t10k-images-idx3-ubyte.gz", "y_test": "t10k-labels-idx1-ubyte.gz"}
# 공식 MNIST 의 클래스별 수 — 참고값을 대조할 자료인지 정할 때만 쓴다
MNIST_TRAIN_COUNTS = (5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949)
MNIST_TEST_COUNTS = (980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009)
# 요청서의 첫 배치 참고값 (기존 순서와 같은 MNIST · 기본 설정). 결과로 대입하지 않고 대조만 한다 (합격 기준 아님).
FIRST_BATCH_REF: dict[str, Any] = {"first5_train_indices": [12157, 5407, 29337, 58992, 2150], "ce": 2.30258028901294, "correct": 2}
# 작업 메모리 분류 (요청서 9 절 (나))
CAT_RESIDENT = "공통 상주분 (가중치·발화 흔적)"
CAT_SIGNAL = "교정 신호 (현재 층 P·N 또는 D)"
CAT_RECV = "P·N 수신 버퍼"
CAT_G = "수정량 G"
CAT_EDGE3D = "간선별 3차원 임시 배열"
CAT_ROW = "행 단위 작업 버퍼"
CAT_TMP = "기타 임시 (마스크·식 중간값)"
MEM_CATS = (CAT_RESIDENT, CAT_SIGNAL, CAT_RECV, CAT_G, CAT_EDGE3D, CAT_ROW, CAT_TMP)


# ======================================================================
# 공통 도구
# ======================================================================
class V25Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류."""


class DataError(V25Error):
    """입력 자료를 찾지 못했거나 형식이 맞지 않는다."""


class CheckFailed(V25Error):
    """학습 전 수식 검산 실패 — 실패 항목을 저장하고 학습하지 않는다."""


class NonFinite(V25Error):
    """학습·평가 중 유한하지 않은 값 — 조건·epoch·배치·원인을 기록하고 멈춘다."""

    def __init__(self, condition: str, epoch: int, batch: Any, cause: str) -> None:
        super().__init__(f"{condition} · epoch {epoch} · 배치 {batch}: {cause}")
        self.record = {"condition": condition, "epoch": epoch, "batch": batch, "cause": cause}


class QuitRequested(Exception):
    """입력 단계에서 종료를 골랐다."""


def say(msg: str = "") -> None:
    print(msg, flush=True)


def local_stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def now_text() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_array(*arrays: Any) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}|{a.shape}|".encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def script_dir() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


def program_sha() -> str:
    try:
        return sha256_file(Path(__file__).resolve())
    except (OSError, NameError):
        return "unknown"


def jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    if np is not None:
        if isinstance(o, np.ndarray):
            return jsonable(o.tolist())
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            o = float(o)
    if isinstance(o, float) and not math.isfinite(o):     # JSON 에 없는 값은 지우지 않고 문자열로 남긴다
        return "NaN" if math.isnan(o) else ("Infinity" if o > 0 else "-Infinity")
    return o


def write_bytes(path: Path, data: bytes) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def write_json(path: Path, obj: Any) -> None:
    write_bytes(path, (json.dumps(jsonable(obj), ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def write_text(path: Path, text: str) -> None:
    write_bytes(path, text.encode("utf-8"))


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """UTF-8 BOM CSV (Excel 에서 열 때 깨지지 않게)."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(list(header))
    for r in rows:
        w.writerow(["" if v is None else v for v in jsonable(list(r))])
    write_bytes(path, buf.getvalue().encode("utf-8-sig"))


def save_weights_npz(path: Path, Ws: Sequence[np.ndarray]) -> None:
    buf = io.BytesIO()
    np.savez(buf, **{m: np.asarray(w, dtype=np.float64) for m, w in zip(MATS, Ws)})
    write_bytes(path, buf.getvalue())


def fmt_pct(x: Any) -> str:
    return "-" if x is None else f"{100.0 * float(x):.2f}%"


def fmt_g(x: Any, sig: int = 4) -> str:
    """None → '-' · 정확히 0 → '0' · 아주 작거나 큰 값은 과학적 표기 (0 이 아닌 값을 0 처럼 보이게 반올림하지 않는다)."""
    if x is None:
        return "-"
    x = float(x)
    if x == 0.0:
        return "0"
    if not math.isfinite(x):
        return str(x)
    if abs(x) < 1e-3 or abs(x) >= 1e6:
        return f"{x:.{sig - 1}e}"
    return f"{x:.{sig}g}"


def fmt_pp(x: Any) -> str:
    if x is None:
        return "-"
    x = float(x)
    return "0 %p (정확히 같음)" if x == 0.0 else f"{x:+.2f} %p"


def fmt_signed(x: Any, nd: int = 4) -> str:
    if x is None:
        return "-"
    x = float(x)
    if x == 0.0:
        return "0 (정확히)"
    return f"{x:+.3e}" if abs(x) < 10.0 ** (-nd) else f"{x:+.{nd}f}"


def fmt_s(sec: Any) -> str:
    if sec is None:
        return "-"
    sec = float(sec)
    if sec < 120:
        return f"{sec:.1f}초"
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}시간 {m}분 {s}초" if h else f"{m}분 {s}초"


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    """고정폭 표 (한글은 2 칸으로 센다)."""
    def w(s: str) -> int:
        return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)
    srows = [[str(c) for c in r] for r in rows]
    cols = list(zip(*([list(headers)] + srows))) if srows else [[h] for h in headers]
    width = [max(w(x) for x in c) for c in cols]
    out = []
    for i, r in enumerate([list(headers)] + srows):
        out.append("  " + " | ".join(x + " " * (width[k] - w(x)) for k, x in enumerate(r)))
        if i == 0:
            out.append("  " + "-+-".join("-" * x for x in width))
    return out


def env_record() -> dict[str, Any]:
    rec: dict[str, Any] = {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
                           "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
                           "cpu_count": os.cpu_count(), "numpy": np.__version__, "thread_env": {k: os.environ.get(k) for k in THREAD_ENV}}
    try:
        cfg = np.show_config(mode="dicts")                                  # NumPy 1.26 이후
        deps = (cfg or {}).get("Build Dependencies", {})
        rec["numpy_blas"] = deps.get("blas")
        rec["numpy_lapack"] = deps.get("lapack")
    except Exception:                                                       # noqa: BLE001 — 예전 NumPy: 출력 문자열을 남긴다
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with contextlib.suppress(Exception):
                np.show_config()
        rec["numpy_config_text"] = buf.getvalue()[:4000]
    return rec


def validate_settings() -> None:
    def is_int(v: Any) -> bool:
        return isinstance(v, int) and not isinstance(v, bool)
    errs = []
    if not (is_int(SEED) and SEED >= 0):
        errs.append(f"SEED = {SEED!r} (0 이상의 정수)")
    for name, v in (("EPOCHS", EPOCHS), ("BATCH_SIZE", BATCH_SIZE), ("EVAL_BATCH", EVAL_BATCH), ("BENCH_BATCHES", BENCH_BATCHES), ("BENCH_ROUNDS", BENCH_ROUNDS)):
        if not (is_int(v) and v >= 1):
            errs.append(f"{name} = {v!r} (1 이상의 정수)")
    if not (is_int(WARMUP_BATCHES) and WARMUP_BATCHES >= 0):
        errs.append(f"WARMUP_BATCHES = {WARMUP_BATCHES!r} (0 이상의 정수)")
    for name, v in (("ETA_HIDDEN", ETA_HIDDEN), ("ETA_HEAD", ETA_HEAD)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            errs.append(f"{name} = {v!r} (0 이상의 유한한 수)")
    if errs:
        raise V25Error("파일 맨 위 설정 값이 올바르지 않다: " + "; ".join(errs))


def changed_settings() -> list[str]:
    cur = {"SEED": SEED, "BATCH_SIZE": BATCH_SIZE, "ETA_HIDDEN": ETA_HIDDEN, "ETA_HEAD": ETA_HEAD}
    return [f"{k} = {cur[k]!r} (기본 {v!r})" for k, v in DEFAULT_SETTINGS.items() if cur[k] != v]


# ======================================================================
# MNIST 원본 읽기 (읽기 전용 · 내려받지 않는다)
# ======================================================================
def npz_candidates() -> list[Path]:
    return [script_dir() / "data" / "mnist" / NPZ_NAME, Path(DEFAULT_MNIST_DIR) / NPZ_NAME]


def idx_dir_candidates() -> list[Path]:
    return [script_dir() / "data" / "mnist", Path(DEFAULT_MNIST_DIR), script_dir() / "mnist_cach" / "MNIST" / "raw", Path(DEFAULT_IDX_DIR)]


def idx_files_in(folder: Path) -> tuple[dict[str, Path] | None, list[str]]:
    """공식 IDX gzip 네 파일을 찾는다 → (네 파일이 모두 있으면 경로, 없는 파일 이름 목록)."""
    found: dict[str, Path] = {}
    missing: list[str] = []
    for key, name in IDX_NAMES.items():
        p = Path(folder) / name
        if p.is_file():
            found[key] = p
        else:
            missing.append(name)
    return (found if not missing else None), missing


def read_idx(path: Path, kind: str, n_expect: int) -> np.ndarray:
    """IDX gzip 을 gzip·struct 로 읽고 magic number · 표본 수 · 28×28 · 본문 길이를 검증한다."""
    path = Path(path)
    try:
        with gzip.open(path, "rb") as f:
            raw = f.read()
    except (OSError, EOFError) as exc:
        raise DataError(f"{path}: gzip 으로 읽을 수 없다 ({exc}). 내려받다 끊긴 파일이거나 압축 파일이 아닐 수 있다.") from None
    if kind == "images":
        if len(raw) < 16:
            raise DataError(f"{path.name}: 머리 (16 바이트) 보다 짧다.")
        magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
        if magic != 2051:
            raise DataError(f"{path.name}: magic number {magic} — 영상 IDX 는 2051 이어야 한다 (레이블 파일과 이름이 바뀌었는지 확인한다).")
        if (rows, cols) != (28, 28):
            raise DataError(f"{path.name}: 영상 크기 {rows}×{cols} — 28×28 이어야 한다.")
        if n != n_expect:
            raise DataError(f"{path.name}: 영상 수 {n:,} — 공식 MNIST 는 {n_expect:,} 장이다.")
        body = raw[16:]
        if len(body) != n * rows * cols:
            raise DataError(f"{path.name}: 본문 {len(body):,} 바이트 — {n:,}×28×28 = {n * rows * cols:,} 바이트여야 한다 (파일이 잘렸을 수 있다).")
        return np.frombuffer(body, dtype=np.uint8).reshape(n, rows, cols)
    if len(raw) < 8:
        raise DataError(f"{path.name}: 머리 (8 바이트) 보다 짧다.")
    magic, n = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise DataError(f"{path.name}: magic number {magic} — 레이블 IDX 는 2049 이어야 한다 (영상 파일과 이름이 바뀌었는지 확인한다).")
    if n != n_expect:
        raise DataError(f"{path.name}: 레이블 수 {n:,} — 공식 MNIST 는 {n_expect:,} 개다.")
    body = raw[8:]
    if len(body) != n:
        raise DataError(f"{path.name}: 본문 {len(body):,} 바이트 — {n:,} 바이트여야 한다 (파일이 잘렸을 수 있다).")
    return np.frombuffer(body, dtype=np.uint8)


def validate_arrays(arrs: dict[str, np.ndarray], src: str) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """train 60,000 · test 10,000 장 · 영상당 784 픽셀 ([N,784] 또는 [N,28,28]) · 0~255 원본 정수 · 유한값 · 0~9 정수 레이블.
    통과하면 [N,784] uint8 (행 우선) 과 [N] int64 레이블을 돌려준다. 원본 배열은 바꾸지 않는다."""
    checks: list[dict[str, Any]] = []

    def chk(cid: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "group": "입력", "name": name, "status": "통과" if ok else "실패", "detail": detail})
        if not ok:
            raise DataError(f"{src}: {name} — {detail}")

    out: dict[str, np.ndarray] = {}
    for split, n in (("train", N_TRAIN_ALL), ("test", N_TEST)):
        x, y = np.asarray(arrs[f"x_{split}"]), np.asarray(arrs[f"y_{split}"])
        chk(f"data.{split}.x_shape", f"x_{split} 모양 (영상 수 · 784 픽셀)", (x.ndim == 2 and x.shape == (n, 784)) or (x.ndim == 3 and x.shape == (n, 28, 28)),
            f"{x.shape} (기대 ({n}, 784) 또는 ({n}, 28, 28))")
        numeric = x.dtype != np.bool_ and (np.issubdtype(x.dtype, np.integer) or np.issubdtype(x.dtype, np.floating))
        chk(f"data.{split}.x_dtype", f"x_{split} 자료형", bool(numeric), f"{x.dtype} (정수 또는 실수여야 한다)")
        x = x.reshape(n, 784)                                               # [N,28,28] 은 행 우선으로 편다 (새 배열이면 복사)
        if np.issubdtype(x.dtype, np.floating):
            chk(f"data.{split}.x_finite", f"x_{split} 유한값", bool(np.isfinite(x).all()), "NaN·Inf 가 없어야 한다")
        xmin, xmax = x.min(), x.max()
        chk(f"data.{split}.x_range", f"x_{split} 픽셀 범위 0~255", bool(xmin >= 0 and xmax <= 255), f"최소 {xmin} · 최대 {xmax}")
        if not np.issubdtype(x.dtype, np.integer):
            chk(f"data.{split}.x_integral", f"x_{split} 0~255 원본 정수", bool((x == np.floor(x)).all()),
                f"자료형 {x.dtype} · 최대 {xmax} — 정수가 아닌 값이 있다 (이미 /255 로 나눈 자료라면 원본 0~255 자료를 쓴다)")
        if np.issubdtype(x.dtype, np.floating) and xmax <= 1.0:
            chk(f"data.{split}.x_not_scaled", f"x_{split} 원본 (0~255) 여부", False,
                f"최대 {xmax} — 이미 0~1 로 나눈 자료로 보인다 (원본 0~255 자료를 쓴다)")
        chk(f"data.{split}.y_shape", f"y_{split} 모양", (y.ndim == 1 and y.shape[0] == n) or (y.ndim == 2 and y.shape == (n, 1)),
            f"{y.shape} (기대 ({n},))")
        y = y.reshape(n)
        numeric_y = y.dtype != np.bool_ and (np.issubdtype(y.dtype, np.integer) or np.issubdtype(y.dtype, np.floating))
        chk(f"data.{split}.y_dtype", f"y_{split} 자료형", bool(numeric_y), f"{y.dtype}")
        if np.issubdtype(y.dtype, np.floating):
            chk(f"data.{split}.y_integral", f"y_{split} 유한 정수", bool(np.isfinite(y).all() and (y == np.floor(y)).all()), f"자료형 {y.dtype}")
        chk(f"data.{split}.y_range", f"y_{split} 레이블 0~9", bool(y.min() >= 0 and y.max() <= 9), f"최소 {y.min()} · 최대 {y.max()}")
        out[f"x_{split}"] = np.ascontiguousarray(x.astype(np.uint8))
        out[f"y_{split}"] = y.astype(np.int64)
    return out, checks


def is_standard_mnist(d: dict[str, np.ndarray]) -> tuple[bool, str]:
    if tuple(int(v) for v in np.bincount(d["y_train"], minlength=10)) != MNIST_TRAIN_COUNTS:
        return False, "train 클래스별 수가 공식 MNIST 와 다르다"
    if tuple(int(v) for v in np.bincount(d["y_test"], minlength=10)) != MNIST_TEST_COUNTS:
        return False, "test 클래스별 수가 공식 MNIST 와 다르다"
    return True, "영상 수와 train·test 클래스별 수가 공식 MNIST 와 같다"


def to_float(x_u8: np.ndarray) -> np.ndarray:
    """uint8 [N,784] → float64 로 바꾼 뒤 255 로 한 번 나눈다."""
    x = x_u8.astype(np.float64)
    x /= 255.0
    return x


def load_mnist(npz_path: Path | None = None, idx_files: dict[str, Path] | None = None) -> dict[str, Any]:
    if npz_path is not None:
        npz_path = Path(npz_path)
        src = str(npz_path)
        try:
            obj = np.load(npz_path, allow_pickle=False)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            raise DataError(f"{npz_path}: npz 로 읽을 수 없다 ({exc}).") from None
        try:
            if not hasattr(obj, "files"):
                raise DataError(f"{npz_path}: npz 묶음이 아니다 (배열 하나짜리 .npy 형식으로 보인다).")
            missing = [k for k in NPZ_KEYS if k not in obj.files]
            if missing:
                raise DataError(f"{npz_path}: 키 {missing} 가 없다 (필요한 키: {', '.join(NPZ_KEYS)} · 들어 있는 키: {', '.join(obj.files)}).")
            try:
                arrs = {k: np.array(obj[k]) for k in NPZ_KEYS}
            except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
                raise DataError(f"{npz_path}: 배열을 읽을 수 없다 ({exc}). pickle 객체 배열은 읽지 않는다 (allow_pickle=False).") from None
        finally:
            if hasattr(obj, "close"):
                obj.close()
        source = {"kind": "npz", "path": str(npz_path.resolve()), "sha256": sha256_file(npz_path)}
    else:
        assert idx_files is not None
        src = str(Path(idx_files["x_train"]).parent)
        arrs = {"x_train": read_idx(idx_files["x_train"], "images", N_TRAIN_ALL), "y_train": read_idx(idx_files["y_train"], "labels", N_TRAIN_ALL),
                "x_test": read_idx(idx_files["x_test"], "images", N_TEST), "y_test": read_idx(idx_files["y_test"], "labels", N_TEST)}
        source = {"kind": "idx_gzip", "folder": str(Path(src).resolve()),
                  "files": {k: {"path": str(Path(p).resolve()), "sha256": sha256_file(p)} for k, p in idx_files.items()}}
    u8, checks = validate_arrays(arrs, src)
    std, why = is_standard_mnist(u8)
    identity = {k: sha256_array(u8[k]) for k in NPZ_KEYS}
    return {"x_train": to_float(u8["x_train"]), "y_train": u8["y_train"], "x_test": to_float(u8["x_test"]), "y_test": u8["y_test"],
            "source": source, "checks": checks, "standard": std, "standard_reason": why, "identity_sha256": identity}


def locate_and_load(interactive: bool = True) -> dict[str, Any]:
    """.py 옆 data\\mnist → 기본 폴더의 mnist_uint8.npz → 그 폴더들과 mnist_cach\\MNIST\\raw 의 IDX gzip → (모두 없을 때만) 폴더를 한 번 입력."""
    tried: list[str] = []
    for p in npz_candidates():
        if p.is_file():
            return load_mnist(npz_path=p)
        tried.append(f"{p} — 없음")
    for d in idx_dir_candidates():
        files, missing = idx_files_in(d)
        if files:
            return load_mnist(idx_files=files)
        tried.append(f"{d} — IDX gzip " + ("네 파일 모두 없음" if len(missing) == len(IDX_NAMES) else f"{len(missing)} 개 없음 ({', '.join(missing)})"))
    if not interactive:
        raise DataError("MNIST 파일을 찾지 못했다. 확인한 위치: " + " · ".join(tried))
    say("\n[데이터] MNIST 파일을 찾지 못했다. 확인한 위치:")
    for t in tried:
        say(f"    {t}")
    say(f"  필요한 파일: {NPZ_NAME} (키 {', '.join(NPZ_KEYS)}) 또는 공식 IDX gzip 네 파일 ({', '.join(IDX_NAMES.values())}).")
    try:
        s = input("  그 파일이 있는 폴더 경로를 한 번 입력한다 (Enter = 종료): ").strip().strip('"').strip("'")
    except EOFError:
        raise QuitRequested from None
    if not s:
        raise QuitRequested
    folder = Path(s).expanduser()
    if folder.is_file() and folder.suffix.lower() == ".npz":
        return load_mnist(npz_path=folder)
    if (folder / NPZ_NAME).is_file():
        return load_mnist(npz_path=folder / NPZ_NAME)
    files, missing = idx_files_in(folder)
    if files:
        return load_mnist(idx_files=files)
    if not folder.is_dir():
        raise DataError(f"{folder} — 폴더가 없다.")
    raise DataError(f"{folder} 에 {NPZ_NAME} 도, 공식 IDX gzip 네 파일도 없다 (없는 IDX 파일: {', '.join(missing)}).")


# ======================================================================
# 분할 · 순서 · 초기값 (v24 와 같은 규칙)
# ======================================================================
def make_split(y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.bincount(y_train, minlength=10)
    quotas = counts.astype(np.float64) * 10000 / 60000
    alloc = np.floor(quotas).astype(int)
    while alloc.sum() < 10000:
        alloc[np.argmax(quotas - alloc)] += 1
    rng = np.random.default_rng([SEED, 107])
    is_dev = np.zeros(60000, dtype=bool)
    for c in range(10):
        ids = rng.permutation(np.flatnonzero(y_train == c))
        is_dev[ids[:alloc[c]]] = True
    train_idx = np.flatnonzero(~is_dev)
    dev_idx = np.flatnonzero(is_dev)
    return train_idx, dev_idx, alloc


def epoch_order(train_idx: np.ndarray, e: int) -> np.ndarray:
    """epoch e (1 부터) 의 학습 순서 — 한 번 만들어 두 조건에 같은 순서·같은 배치 경계로 준다."""
    return train_idx[np.random.default_rng([SEED, 1010, e, 11]).permutation(len(train_idx))]


def init_weights() -> list[np.ndarray]:
    """은닉 W_l[j] = (2·비트 − 1)/√n_in (비트 = PCG64(SeedSequence([SEED, 19, l, j]))) — 초기값을 정할 때만 쓴다 (부호를 고정하지 않는다).
    W4 = default_rng([SEED, 9090, 32]).standard_normal((10, 32)) × 0.01/√32."""
    Ws: list[np.ndarray] = []
    for l in range(3):
        n_in, n_out = DIMS[l], DIMS[l + 1]
        W = np.empty((n_out, n_in), dtype=np.float64)
        for j in range(n_out):
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, 19, l, j])))
            bits = np.unpackbits(np.frombuffer(rng.bytes((n_in + 7) // 8), dtype=np.uint8), count=n_in)
            W[j] = (2 * bits.astype(np.float64) - 1) / np.sqrt(n_in)
        Ws.append(W)
    Ws.append(np.random.default_rng([SEED, 9090, 32]).standard_normal((10, 32)) * (0.01 / np.sqrt(32)))
    return Ws



# ======================================================================
# 핵심 계산 — 순방향·손실·평가는 공통, 역방향(+갱신)은 V25_PN · BP · (검산·짧은 비교용) V24_A
# ======================================================================
def forward(Ws: Sequence[np.ndarray], X: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """H0 = X · H_l = max(H_(l−1) @ W_l.T, 0) (l = 1, 2, 3) · logits = H3 @ W4.T. 학습용 발화 흔적은 현재 배치의 H0~H3 뿐이다 (H > 0 = 활성)."""
    Hs = [X]
    h = X
    for li in range(3):
        h = np.maximum(h @ Ws[li].T, 0.0)
        Hs.append(h)
    return Hs, h @ Ws[3].T


def loss_and_delta(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """t = logits − max · u = exp(t) · s = Σu · p = u/s · CE = mean(log s − t_y) · D4 = onehot(y) − p (모든 표본·출력)."""
    b = logits.shape[0]
    t = logits - logits.max(axis=1, keepdims=True)
    u = np.exp(t)
    s = u.sum(axis=1, keepdims=True)
    p = u / s
    rows = np.arange(b)
    ce = float(np.mean(np.log(s[:, 0]) - t[rows, y]))
    onehot = np.zeros_like(p)
    onehot[rows, y] = 1.0
    return ce, onehot - p


def eta_of(li: int) -> float:
    return ETA_HEAD if li == 3 else ETA_HIDDEN


class MemTracker:
    """역방향 주요 배열 집계 (별도 검산 호출 전용 — 본 학습에는 넘기지 않는다).
    실제 배열의 shape·dtype·nbytes 를 등록·해제하며 동시에 살아 있는 용량의 최대를 분류별로 구한다. 뷰 (base 가 있는 배열) 는 세지 않는다.
    해제는 Python 에서 실제로 풀리는 시점에 맞춘다: 같은 변수에 다시 묶이는 배열 (var) 은 새 배열이 만들어지는 동안 이전 배열이 살아 있고,
    묶은 뒤에 풀린다. 식 안에서 잠깐 생기는 임시 배열은 transient() 로 그 순간의 용량에만 더한다."""

    def __init__(self) -> None:
        self.live: dict[str, tuple[str, int]] = {}
        self.items: dict[str, dict[str, Any]] = {}
        self.peak = 0
        self.peak_breakdown: dict[str, int] = {c: 0 for c in MEM_CATS}
        self.cat_peak: dict[str, int] = {c: 0 for c in MEM_CATS}
        self.views_skipped = 0

    def _update(self, extra: Sequence[tuple[str, int]] = ()) -> None:
        cats = {c: 0 for c in MEM_CATS}
        for cat, nb in self.live.values():
            cats[cat] += nb
        for cat, nb in extra:
            cats[cat] += nb
        for c, v in cats.items():
            self.cat_peak[c] = max(self.cat_peak[c], v)
        total = sum(cats.values())
        if total > self.peak:
            self.peak, self.peak_breakdown = total, cats

    def add(self, key: str, cat: str, arr: np.ndarray, var: str | None = None) -> None:
        self.add_group([(key, cat, arr, var)])

    def add_group(self, entries: Sequence[tuple[str, str, np.ndarray, str | None]]) -> None:
        """새 배열들을 한꺼번에 등록한다. var 가 이미 살아 있으면 (같은 변수에 다시 묶기) 새 배열이 생기는 순간 둘 다 센 뒤 이전 것을 푼다."""
        new = []
        for key, cat, arr, var in entries:
            if arr.base is not None:                                        # 같은 배열의 뷰는 이중으로 세지 않는다
                self.views_skipped += 1
                continue
            nb = int(arr.nbytes)
            self.items[key] = {"category": cat, "shape": list(arr.shape), "dtype": str(arr.dtype), "nbytes": nb, "kind": "배열"}
            new.append((var or key, cat, nb))
        for i, (lk, cat, nb) in enumerate(new):
            self.live[f"{lk}#new{i}"] = (cat, nb)
        self._update()
        for i, (lk, cat, nb) in enumerate(new):
            del self.live[f"{lk}#new{i}"]
            self.live[lk] = (cat, nb)
        self._update()

    def transient(self, entries: Sequence[tuple[str, str, tuple[int, ...], Any]]) -> None:
        extra = []
        for key, cat, shape, dtype in entries:
            nb = int(np.prod(shape)) * np.dtype(dtype).itemsize
            self.items.setdefault(key, {"category": cat, "shape": list(shape), "dtype": str(np.dtype(dtype)), "nbytes": nb, "kind": "식 안의 임시"})
            extra.append((cat, nb))
        self._update(extra)

    def recat(self, key: str, new_key: str, cat: str, arr: np.ndarray) -> None:
        self.live.pop(key, None)
        self.add(new_key, cat, arr)

    def drop(self, *keys: str) -> None:
        for k in keys:
            self.live.pop(k, None)

    def report(self) -> dict[str, Any]:
        return {"peak_concurrent_bytes": self.peak, "peak_breakdown_bytes": self.peak_breakdown, "category_peak_bytes": self.cat_peak,
                "items": self.items, "views_not_counted": self.views_skipped}


# ---------------------------------------------------------------- 기준: 표준 BP
def bp_backward_update(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], D4: np.ndarray, cap: dict[str, Any] | None = None,
                       mem: MemTracker | None = None) -> None:
    """D = D4 에서 l = 4, 3, 2, 1: G_l = (Dᵀ·H_(l−1))/b, l > 1 이면 D = (D·W_l)⊙(H_(l−1) > 0). 모든 G 를 저장한 뒤 W_l += η_l·G_l."""
    D = D4
    Gs: list[np.ndarray] = [None, None, None, None]  # type: ignore[list-item]
    for li in (3, 2, 1, 0):
        k = li + 1
        if cap is not None:
            cap[f"D{k}"] = D
        H_prev = Hs[li]
        Gs[li] = (D.T @ H_prev) / H_prev.shape[0]
        if mem is not None:
            mem.add(f"G@W{k}", CAT_G, Gs[li])
            mem.transient([(f"DtH@W{k}", CAT_TMP, Gs[li].shape, np.float64)])      # 나누기 결과 G 가 생기는 순간 행렬곱 결과도 살아 있다
        if li > 0:
            D_new = (D @ Ws[li]) * (H_prev > 0.0)
            if mem is not None:
                mem.add(f"D@L{li}", CAT_SIGNAL, D_new)
                mem.transient([(f"DW@W{k}", CAT_TMP, D_new.shape, np.float64), (f"mask@W{k}", CAT_TMP, D_new.shape, np.bool_)])
            D = D_new
            if mem is not None:
                mem.drop(f"D@L{k}")                                         # D 를 다시 묶으면 이전 층의 D 가 풀린다 (D4 는 호출한 쪽이 갖고 있다)
    for li in range(4):
        if mem is not None:
            mem.transient([(f"etaG@W{li + 1}", CAT_TMP, Gs[li].shape, np.float64)])
        Ws[li] += eta_of(li) * Gs[li]


# ---------------------------------------------------------------- 검산·짧은 비교용: v24 A안
def v24a_backward_update(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], D4: np.ndarray, cap: dict[str, Any] | None = None,
                         mem: MemTracker | None = None) -> None:
    """v24 A안: G_l = ((P − N)ᵀ·H_(l−1))/b 를 층별로 저장하고, l > 1 이면 보내는 뉴런 j 를 8 개씩 끊어 cp = P·W, cn = −N·W 로 전달한다.
    모든 G 를 구한 뒤 함께 갱신한다 (검산·짧은 비교 전용 — 본 학습은 하지 않는다)."""
    P = np.maximum(D4, 0.0)
    N = np.maximum(-D4, 0.0)
    if mem is not None:
        mem.add("P@L4", CAT_SIGNAL, P)
        mem.add("N@L4", CAT_SIGNAL, N)
    Gs: list[np.ndarray] = [None, None, None, None]  # type: ignore[list-item]
    for li in (3, 2, 1, 0):
        k = li + 1
        if cap is not None:
            cap[f"P{k}"], cap[f"N{k}"] = P, N
        H_prev = Hs[li]
        b = H_prev.shape[0]
        Gs[li] = ((P - N).T @ H_prev) / b
        if mem is not None:
            mem.transient([(f"PmN@W{k}", CAT_TMP, P.shape, np.float64), (f"PmNtH@W{k}", CAT_TMP, Gs[li].shape, np.float64)])
            mem.add(f"G@W{k}", CAT_G, Gs[li])
            mem.transient([(f"PmNtH@W{k}", CAT_TMP, Gs[li].shape, np.float64)])    # 나누기 결과 G 가 생기는 순간 행렬곱 결과도 살아 있다
        if li > 0:
            W = Ws[li]
            J, I = W.shape
            pp, pn, npart, nn = [np.zeros((b, I), dtype=np.float64) for _ in range(4)]
            if mem is not None:                                             # 네 배열을 모두 만든 뒤 변수에 묶는다 (이전 층의 네 배열은 그때 풀린다)
                mem.add_group([(f"{nm}@L{li}", CAT_RECV, a, nm) for nm, a in (("pp", pp), ("pn", pn), ("npart", npart), ("nn", nn))])
            for start in range(0, J, V24_BLOCK):
                stop = start + V24_BLOCK
                w = W[None, start:stop, :]
                cp = P[:, start:stop, None] * w
                if mem is not None:
                    mem.add(f"cp@W{k}", CAT_EDGE3D, cp, var="cp")
                cn = -N[:, start:stop, None] * w
                if mem is not None:
                    mem.add(f"cn@W{k}", CAT_EDGE3D, cn, var="cn")
                    mem.transient([(f"neg_cp@W{k}", CAT_EDGE3D, cp.shape, np.float64), (f"max_neg_cp@W{k}", CAT_EDGE3D, cp.shape, np.float64)])
                pp += np.maximum(cp, 0.0).sum(axis=1)
                pn += np.maximum(cn, 0.0).sum(axis=1)
                npart += np.maximum(-cp, 0.0).sum(axis=1)
                nn += np.maximum(-cn, 0.0).sum(axis=1)
            P_new = (pp + pn) * (H_prev > 0.0)
            if mem is not None:
                mem.add(f"P@L{li}", CAT_SIGNAL, P_new)
                mem.transient([(f"sum_pp_pn@L{li}", CAT_TMP, (b, I), np.float64), (f"mask@L{li}", CAT_TMP, (b, I), np.bool_)])
            N_new = (npart + nn) * (H_prev > 0.0)
            if mem is not None:
                mem.add(f"N@L{li}", CAT_SIGNAL, N_new)
                mem.transient([(f"sum_npart_nn@L{li}", CAT_TMP, (b, I), np.float64), (f"mask@L{li}", CAT_TMP, (b, I), np.bool_)])
            P, N = P_new, N_new
            if mem is not None:
                mem.drop(f"P@L{k}", f"N@L{k}")                             # P·N 을 다시 묶으면 이전 층의 P·N 이 풀린다 (cp·cn·pp…nn 은 다시 묶일 때까지 살아 있다)
    for li in range(4):
        if mem is not None:
            mem.transient([(f"etaG@W{li + 1}", CAT_TMP, Gs[li].shape, np.float64)])
        Ws[li] += eta_of(li) * Gs[li]


# ---------------------------------------------------------------- 새 방식 V25_PN — NUMPY_ROW (Numba 가 없을 때)
def v25_row_layer(W: np.ndarray, H_prev: np.ndarray, P: np.ndarray, N: np.ndarray, eta: float, send: bool,
                  mem: MemTracker | None = None, tag: str = "") -> tuple[np.ndarray | None, np.ndarray | None]:
    """NUMPY_ROW 한 층 (행 단위 — 간선당 한 번의 순회가 아니다): 출력 행 j 마다 갱신 전 행 w = W[j] 로 두 채널의 전달을 끝낸 뒤,
    같은 행의 배치 수정량을 구해 그 행을 제자리에서 갱신한다. 작업 버퍼 S·T ([b, I]) 와 g_row ([I]) 는 행마다 재사용한다.
    send (l > 1) 일 때만 수신 배열을 만들고, 모든 행이 끝난 뒤 (H_prev > 0) 을 적용한다. W1 (send = False) 은 수신 버퍼 없이 갱신만."""
    b, I = H_prev.shape
    S = np.empty((b, I), dtype=np.float64)
    g_row = np.empty(I, dtype=np.float64)
    T = P_prev = N_prev = None
    if mem is not None:
        mem.add(f"S{tag}", CAT_ROW, S)
        mem.add(f"g_row{tag}", CAT_ROW, g_row)
    if send:
        T = np.empty((b, I), dtype=np.float64)
        P_prev = np.zeros((b, I), dtype=np.float64)
        N_prev = np.zeros((b, I), dtype=np.float64)
        if mem is not None:
            mem.add(f"T{tag}", CAT_ROW, T)
            mem.add(f"P_prev{tag}", CAT_RECV, P_prev)
            mem.add(f"N_prev{tag}", CAT_RECV, N_prev)
    for j in range(W.shape[0]):
        if send:
            w = W[j]                                                        # 갱신 전 행의 뷰
            for q in (P[:, j], -N[:, j]):
                np.multiply(q[:, None], w[None, :], out=S)
                np.maximum(S, 0.0, out=T)
                P_prev += T
                np.minimum(S, 0.0, out=T)
                N_prev -= T
        np.multiply((P[:, j] - N[:, j])[:, None], H_prev, out=S)
        np.add.reduce(S, axis=0, out=g_row)
        g_row /= b
        g_row *= eta
        W[j] += g_row
    if mem is not None:
        mem.transient([(f"q_neg_N{tag}", CAT_TMP, (b,), np.float64), (f"q_PmN{tag}", CAT_TMP, (b,), np.float64)])
    if not send:
        if mem is not None:
            mem.drop(f"S{tag}", f"g_row{tag}")
        return None, None
    mask = H_prev > 0.0
    if mem is not None:
        mem.transient([(f"mask{tag}", CAT_TMP, mask.shape, np.bool_)])
    np.multiply(P_prev, mask, out=P_prev)
    np.multiply(N_prev, mask, out=N_prev)
    if mem is not None:
        mem.drop(f"S{tag}", f"g_row{tag}", f"T{tag}")                       # 작업 버퍼는 이 함수가 끝날 때 풀린다
    return P_prev, N_prev


def v25_backward_update_row(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], D4: np.ndarray, cap: dict[str, Any] | None = None,
                            mem: MemTracker | None = None) -> None:
    """V25_PN (NUMPY_ROW): W4 → W3 → W2 → W1. 층마다 v25_row_layer — 전체 G·Gp·Gn·가중치 사본·간선 텐서를 만들지 않는다."""
    P = np.maximum(D4, 0.0)
    N = np.maximum(-D4, 0.0)
    if mem is not None:
        mem.add("P@L4", CAT_SIGNAL, P)
        mem.add("N@L4", CAT_SIGNAL, N)
    for li in (3, 2, 1, 0):
        k = li + 1
        if cap is not None:
            cap[f"P{k}"], cap[f"N{k}"] = P, N
        send = li > 0
        P_prev, N_prev = v25_row_layer(Ws[li], Hs[li], P, N, eta_of(li), send, mem, f"@W{k}")
        if send:
            if mem is not None:
                mem.recat(f"P_prev@W{k}", f"P@L{li}", CAT_SIGNAL, P_prev)
                mem.recat(f"N_prev@W{k}", f"N@L{li}", CAT_SIGNAL, N_prev)
                mem.drop(f"P@L{k}", f"N@L{k}")
            P, N = P_prev, N_prev                                          # 층의 모든 간선을 끝낸 뒤에만 교체


# ---------------------------------------------------------------- 새 방식 V25_PN — EDGE_JIT (Numba 가 있을 때)
def _build_edge_kernel(njit: Callable[..., Any]) -> Callable[..., Any]:
    """요청서 5 절의 간선 반복문을 @njit(fastmath=False, parallel=False) 로 컴파일할 함수를 만든다."""

    @njit(fastmath=False, parallel=False)
    def edge_layer(W, H_prev, P, N, P_prev, N_prev, eta, send):          # pragma: no cover — Numba 가 컴파일한다
        J, I = W.shape
        b = P.shape[0]
        for j in range(J):
            for i in range(I):
                old = W[j, i]                                               # 갱신 전 가중치를 한 번 읽는다
                g = 0.0
                for k in range(b):
                    pk = P[k, j]
                    nk = N[k, j]
                    h = H_prev[k, i]
                    g += (pk - nk) * h
                    if send and h > 0.0:
                        if old >= 0.0:
                            P_prev[k, i] += pk * old
                            N_prev[k, i] += nk * old
                        else:
                            P_prev[k, i] += nk * (-old)
                            N_prev[k, i] += pk * (-old)
                W[j, i] = old + eta * (g / b)                               # 배치 누적이 끝난 뒤 그 간선을 한 번만 갱신
    return edge_layer


_V25: dict[str, Any] = {"path": None, "kernel": None, "numba_version": None, "import_s": None, "compile_s": None, "reason": ""}
_EMPTY2 = np.zeros((0, 0), dtype=np.float64) if np is not None else None  # W1 용 빈 자리 (입력 크기의 수신 버퍼를 만들지 않는다)


def _jit_layer(W: np.ndarray, H_prev: np.ndarray, P: np.ndarray, N: np.ndarray, eta: float, send: bool,
               mem: MemTracker | None = None, tag: str = "") -> tuple[np.ndarray | None, np.ndarray | None]:
    """EDGE_JIT 한 층: send 이면 표본별 두 누적 공간 P_prev·N_prev 를 0 으로 만들어 커널에 넘긴다. W1 은 빈 자리만 넘긴다."""
    if not send:
        _V25["kernel"](W, H_prev, P, N, _EMPTY2, _EMPTY2, float(eta), False)
        return None, None
    b, I = H_prev.shape
    P_prev = np.zeros((b, I), dtype=np.float64)
    N_prev = np.zeros((b, I), dtype=np.float64)
    if mem is not None:
        mem.add(f"P_prev{tag}", CAT_RECV, P_prev)
        mem.add(f"N_prev{tag}", CAT_RECV, N_prev)
    _V25["kernel"](W, H_prev, P, N, P_prev, N_prev, float(eta), True)
    return P_prev, N_prev


def v25_backward_update_jit(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], D4: np.ndarray, cap: dict[str, Any] | None = None,
                            mem: MemTracker | None = None) -> None:
    """V25_PN (EDGE_JIT): W4 → W3 → W2 → W1. 층마다 간선 커널 — 전체 G·Gp·Gn·가중치 사본·간선 텐서를 만들지 않는다."""
    P = np.maximum(D4, 0.0)
    N = np.maximum(-D4, 0.0)
    if mem is not None:
        mem.add("P@L4", CAT_SIGNAL, P)
        mem.add("N@L4", CAT_SIGNAL, N)
    for li in (3, 2, 1, 0):
        k = li + 1
        if cap is not None:
            cap[f"P{k}"], cap[f"N{k}"] = P, N
        send = li > 0
        P_prev, N_prev = _jit_layer(Ws[li], Hs[li], P, N, eta_of(li), send, mem, f"@W{k}")
        if send:
            if mem is not None:
                mem.recat(f"P_prev@W{k}", f"P@L{li}", CAT_SIGNAL, P_prev)
                mem.recat(f"N_prev@W{k}", f"N@L{li}", CAT_SIGNAL, N_prev)
                mem.drop(f"P@L{k}", f"N@L{k}")
            P, N = P_prev, N_prev                                          # 층의 모든 간선을 끝낸 뒤에만 교체


def v25_backward_update(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], D4: np.ndarray, cap: dict[str, Any] | None = None,
                        mem: MemTracker | None = None) -> None:
    """V25_PN: 시작할 때 정한 경로 (EDGE_JIT 또는 NUMPY_ROW) 하나로만 계산한다."""
    if _V25["path"] == "EDGE_JIT":
        v25_backward_update_jit(Ws, Hs, D4, cap, mem)
    else:
        v25_backward_update_row(Ws, Hs, D4, cap, mem)


def v25_layer(path: str, W: np.ndarray, H_prev: np.ndarray, P: np.ndarray, N: np.ndarray, eta: float, send: bool) -> tuple[np.ndarray | None, np.ndarray | None]:
    """검산용: 본 학습과 같은 층 함수를 경로별로 부른다 (W 는 제자리 갱신)."""
    return _jit_layer(W, H_prev, P, N, eta, send) if path == "EDGE_JIT" else v25_row_layer(W, H_prev, P, N, eta, send)


def select_v25_path() -> dict[str, Any]:
    """Numba 를 쓸 수 있으면 EDGE_JIT (컴파일까지 여기서 끝낸다), 아니면 NUMPY_ROW. 자동 설치·네트워크 접근 없음. 본 학습 중에는 바꾸지 않는다."""
    t0 = time.perf_counter()
    try:
        import numba                                                        # noqa: F401 — 있을 때만 쓴다
        from numba import njit
    except Exception as exc:                                                # noqa: BLE001 — ImportError 와 NumPy 버전 불일치 등
        _V25.update(path="NUMPY_ROW", kernel=None, reason=f"Numba 를 불러올 수 없다 — {type(exc).__name__}: {str(exc)[:300]}")
        return dict(_V25)
    _V25["import_s"] = time.perf_counter() - t0
    _V25["numba_version"] = getattr(numba, "__version__", "?")
    try:
        t1 = time.perf_counter()
        kernel = _build_edge_kernel(njit)
        W = np.zeros((2, 3))
        P = np.zeros((2, 2))
        kernel(W, np.ones((2, 3)), P, P.copy(), np.zeros((2, 3)), np.zeros((2, 3)), 0.1, True)   # 본 학습과 같은 형 (float64 2 차원 C 배열 · float · bool)
        kernel(W, np.ones((2, 3)), P, P.copy(), _EMPTY2, _EMPTY2, 0.1, False)
        _V25.update(path="EDGE_JIT", kernel=kernel, compile_s=time.perf_counter() - t1,
                    reason=f"Numba {_V25['numba_version']} — 간선 반복문을 @njit(fastmath=False, parallel=False) 로 컴파일했다")
    except Exception as exc:                                                # noqa: BLE001 — JIT 초기화 실패만 NUMPY_ROW 로 (수치 검산 실패는 여기 오지 않는다)
        _V25.update(path="NUMPY_ROW", kernel=None, reason=f"Numba {_V25['numba_version']} 는 있으나 JIT 초기화 실패 — {type(exc).__name__}: {str(exc)[:300]}")
    return dict(_V25)


def backward_of(method: str) -> Callable[..., None]:
    return {CN: v25_backward_update, CA24: v24a_backward_update, CB: bp_backward_update}[method]


def train_step(Ws: list[np.ndarray], X: np.ndarray, y: np.ndarray, backward_update: Callable[..., None]) -> tuple[float, np.ndarray, int]:
    """학습 한 배치 = 순방향 → CE·D4 → 역방향 (교정 신호·전달·갱신). (갱신 전 CE, logits, 역방향 시작부터 갱신 완료까지 ns) 를 돌려준다."""
    Hs, logits = forward(Ws, X)
    ce, D4 = loss_and_delta(logits, y)
    t0 = time.perf_counter_ns()
    backward_update(Ws, Hs, D4)
    return ce, logits, time.perf_counter_ns() - t0


def evaluate(Ws: Sequence[np.ndarray], X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """평가 (갱신 없음): EVAL_BATCH 씩 순방향 → 평균 CE (안정적인 log-softmax) · 정확도 · 예측."""
    n = int(len(y))
    pred = np.empty(n, dtype=np.int64)
    ce_sum = 0.0
    for s in range(0, n, EVAL_BATCH):
        yb = y[s:s + EVAL_BATCH]
        _, logits = forward(Ws, X[s:s + EVAL_BATCH])
        t = logits - logits.max(axis=1, keepdims=True)
        ce_sum += float(np.sum(np.log(np.exp(t).sum(axis=1)) - t[np.arange(len(yb)), yb]))
        pred[s:s + len(yb)] = logits.argmax(axis=1)
    correct = pred == y
    k = int(np.count_nonzero(correct))
    return {"accuracy": k / n, "ce": ce_sum / n, "n_correct": k, "pred": pred, "correct": correct}


def model_difference(A: Sequence[np.ndarray], B: Sequence[np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    num = den = 0.0
    for li, m in enumerate(MATS):
        d = A[li] - B[li]
        out[m] = float(np.abs(d).max())
        num += float((d * d).sum())
        den += float((B[li] * B[li]).sum())
    out["rel_fro_all"] = math.sqrt(num / den) if den > 0 else None
    return out


def better(correct: int, ce: float, best: dict[str, Any] | None) -> bool:
    """검증 정답 수가 많은 쪽 → 같으면 검증 CE 가 낮은 쪽 → 다시 같으면 먼저 도달한 쪽 (바꾸지 않음)."""
    if best is None:
        return True
    if correct != best["dev_correct"]:
        return correct > best["dev_correct"]
    return ce < best["dev_ce"]


def process_peak_memory() -> dict[str, Any]:
    """프로세스 실측 최대 메모리 (데이터·전체 포함; 역방향 작업 메모리가 아니다). Windows: PeakWorkingSetSize · 그 밖: ru_maxrss."""
    try:
        if sys.platform.startswith("win"):
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            fn = getattr(k32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                fn = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            if not fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                raise OSError(ctypes.get_last_error())
            return {"method": "Windows GetProcessMemoryInfo.PeakWorkingSetSize", "peak_bytes": int(pmc.PeakWorkingSetSize)}
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"method": "resource.getrusage(RUSAGE_SELF).ru_maxrss", "peak_bytes": int(r) * (1 if sys.platform == "darwin" else 1024)}
    except Exception as exc:                                                # noqa: BLE001 — 재지 못하면 못 했다고 남긴다
        return {"method": None, "peak_bytes": None, "error": f"{type(exc).__name__}: {exc}"}


# ======================================================================
# 학습 전 검산 (시간 측정 제외 · 임시 가중치 복사본만 · 반복문 참조와 기준 수식은 검산에만)
# ======================================================================
def compare_arrays(a: Any, b: Any, atol: float = ATOL, rtol: float = RTOL) -> dict[str, Any]:
    """np.allclose(a, b, atol, rtol) (b 가 기준) 와 최대 절대 차이. 차이가 가장 큰 위치와 두 값을 남긴다."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return {"allclose": False, "max_abs_diff": None, "shapes": [list(a.shape), list(b.shape)]}
    if a.size == 0:
        return {"allclose": True, "max_abs_diff": 0.0, "bitwise_equal": True}
    diff = np.abs(a - b)
    finite = np.isfinite(diff)
    md = float(diff.max()) if finite.all() else math.inf
    out: dict[str, Any] = {"allclose": bool(np.allclose(a, b, atol=atol, rtol=rtol)), "max_abs_diff": md, "bitwise_equal": bool(np.array_equal(a, b))}
    if md > 0:
        k = int(np.flatnonzero(~finite)[0]) if not finite.all() else int(diff.argmax())
        loc = np.unravel_index(k, diff.shape)
        out.update(at=[int(v) for v in loc], value=float(a[loc]), reference=float(b[loc]))
    return out


def _loop_edge_reference(W: np.ndarray, H_prev: np.ndarray, P: np.ndarray, N: np.ndarray, eta: float, send: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """요청서 5 절 간선 반복문의 순수 Python 참조 (검산 전용 — 본 학습에는 쓰지 않는다). (갱신 후 W, P_prev, N_prev) 를 돌려준다."""
    W = np.array(W, dtype=np.float64, copy=True)
    b, I = H_prev.shape
    J = W.shape[0]
    Pp, Nq = np.zeros((b, I)), np.zeros((b, I))
    for j in range(J):
        for i in range(I):
            old = float(W[j, i])
            g = 0.0
            for k in range(b):
                pk, nk, h = float(P[k, j]), float(N[k, j]), float(H_prev[k, i])
                g += (pk - nk) * h
                if send and h > 0.0:
                    if old >= 0.0:
                        Pp[k, i] += pk * old
                        Nq[k, i] += nk * old
                    else:
                        Pp[k, i] += nk * (-old)
                        Nq[k, i] += pk * (-old)
            W[j, i] = old + eta * (g / b)
    return W, Pp, Nq


FORBIDDEN_CALLS = {"dot", "matmul", "einsum", "tensordot", "inner", "vdot", "outer", "kron"}


def _source_facts(fn: Callable[..., Any]) -> dict[str, Any]:
    """함수 소스의 문법 트리 (주석·문자열 제외) 에서 @ 위치 수와 호출한 이름을 센다."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError) as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    matmul_sites, calls = 0, []
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.MatMult):
            matmul_sites += 1
        elif isinstance(node, ast.Call):
            f = node.func
            calls.append(f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else ""))
    return {"available": True, "matmul_sites": matmul_sites, "calls": sorted(set(calls))}


def available_paths() -> list[str]:
    return ["EDGE_JIT", "NUMPY_ROW"] if _V25["path"] == "EDGE_JIT" else ["NUMPY_ROW"]


def synthetic_checks() -> list[dict[str, Any]]:
    """합성 사례 (요청서 8 절 검사 1~3 과 추가 항목). 실제로 쓰는 새 갱신 함수 (선택 경로) 는 실패하면 멈추고,
    쓰지 않는 다른 경로 (EDGE_JIT 선택 시 NUMPY_ROW) 의 결과는 경고로만 남긴다."""
    out: list[dict[str, Any]] = []
    selected = _V25["path"]

    def add(cid: str, group: str, name: str, ok: Any, detail: str, enforce: bool = True, **extra: Any) -> None:
        status = "통과" if ok is True else ("확인 못함" if ok is None else ("실패" if enforce else "경고"))
        out.append({"id": cid, "group": group, "name": name, "status": status, "detail": detail, **extra})

    def run(path: str, W: Any, H: Any, P: Any, N: Any, eta: float, send: bool) -> tuple[np.ndarray, Any, Any]:
        Wc = np.array(W, dtype=np.float64)
        pp, nn = v25_layer(path, Wc, np.ascontiguousarray(H, dtype=np.float64), np.ascontiguousarray(P, dtype=np.float64),
                           np.ascontiguousarray(N, dtype=np.float64), eta, send)
        return Wc, pp, nn

    for path in available_paths():
        enf = path == selected
        g = f"합성 사례 — {path}" + ("" if enf else " (본 학습에 쓰지 않는 경로 · 경고만)")
        W, H = [[0.5, -0.25]], [[2.0, 1.0], [1.0, 0.0]]
        P, N = [[0.8], [0.1]], [[0.2], [0.5]]
        Wn, Pp, Nq = run(path, W, H, P, N, 0.1, True)
        r = [compare_arrays(Wn, [[0.54, -0.22]]), compare_arrays(Pp, [[0.4, 0.05], [0.05, 0.0]]), compare_arrays(Nq, [[0.1, 0.2], [0.25, 0.0]])]
        add(f"{path}.c1", g, "검사 1: 배치 중도 갱신 없음 · 음수 가중치 방향 전환 → W = [[0.54, −0.22]], P_prev = [[0.4, 0.05], [0.05, 0]], N_prev = [[0.1, 0.2], [0.25, 0]]",
            all(x["allclose"] for x in r), f"W {Wn.tolist()} · P_prev {Pp.tolist()} · N_prev {Nq.tolist()}", enf,
            max_abs_diff=max(x["max_abs_diff"] for x in r))
        Ws_, Ps_, Ns_ = run(path, W, H[::-1], P[::-1], N[::-1], 0.1, True)
        ok = bool(np.allclose(Ws_, Wn, atol=ATOL, rtol=RTOL) and np.allclose(Ps_, Pp[::-1], atol=ATOL, rtol=RTOL) and np.allclose(Ns_, Nq[::-1], atol=ATOL, rtol=RTOL))
        add(f"{path}.c1_swap", g, "검사 1 의 두 표본 순서를 바꾸면 갱신 결과는 같고 수신 신호의 표본 순서만 바뀐다", ok,
            f"W {Ws_.tolist()} (원래와 비트 단위로 같음 {bool(np.array_equal(Ws_, Wn))}) · P_prev {Ps_.tolist()} · N_prev {Ns_.tolist()}", enf)
        Wn, Pp, Nq = run(path, [[-2.0, 3.0]], [[1.0, 1.0]], [[0.5]], [[0.5]], 0.1, True)
        ok = bool(np.array_equal(Wn, [[-2.0, 3.0]]) and np.allclose(Pp, [[1.0, 1.5]], atol=ATOL, rtol=RTOL) and np.allclose(Nq, [[1.0, 1.5]], atol=ATOL, rtol=RTOL))
        add(f"{path}.c2", g, "검사 2: P − N = 0 → W 그대로, P_prev = N_prev = [[1, 1.5]] (두 채널 보존)", ok,
            f"W {Wn.tolist()} · P_prev {Pp.tolist()} · N_prev {Nq.tolist()}", enf)
        Wn, Pp, Nq = run(path, [[0.0]], [[2.0]], [[0.5]], [[0.0]], 0.1, True)
        ok = bool(np.allclose(Wn, [[0.1]], atol=ATOL, rtol=RTOL) and np.array_equal(Pp, [[0.0]]) and np.array_equal(Nq, [[0.0]]))
        add(f"{path}.c3", g, "검사 3: 갱신 전 0 인 간선 → W = 0.1, 이 배치에서 전달한 P_prev·N_prev 는 0", ok,
            f"W {Wn.tolist()} · P_prev {Pp.tolist()} · N_prev {Nq.tolist()}", enf)
        Wn, Pp, Nq = run(path, [[0.001]], [[1.0]], [[0.0]], [[1.0]], 0.1, True)
        ok = bool(Wn[0, 0] < 0.0 and np.allclose(Wn, [[0.001 - 0.1]], atol=ATOL, rtol=RTOL) and np.allclose(Nq, [[0.001]], atol=ATOL, rtol=RTOL) and Pp[0, 0] == 0.0)
        add(f"{path}.sign", g, "추가: 가중치가 0 을 지나 부호가 바뀐다 (그 배치의 전달은 갱신 전 부호로)", ok, f"W {Wn.tolist()} · P_prev {Pp.tolist()} · N_prev {Nq.tolist()}", enf)
        rng = np.random.default_rng([SEED, 2501])                          # 검산 전용 난수 (학습 순서·초기값과 무관)
        b, J, I = 3, 6, 7
        W = np.where(rng.uniform(size=(J, I)) < 0.5, -1.0, 1.0) * rng.uniform(0.1, 1.0, (J, I))
        W[rng.uniform(size=(J, I)) < 0.15] = 0.0
        H = rng.uniform(0, 1, (b, I)) * (rng.uniform(size=(b, I)) < 0.7)
        P = rng.uniform(0, 1, (b, J)) * (rng.uniform(size=(b, J)) < 0.7)
        Nn = rng.uniform(0, 1, (b, J)) * (rng.uniform(size=(b, J)) < 0.7)
        P[1, 2] = Nn[1, 2] = 0.3
        for send in (True, False):
            Wr, Pr, Nr = _loop_edge_reference(W, H, P, Nn, 0.05, send)
            Wn, Pp, Nq = run(path, W, H, P, Nn, 0.05, send)
            rw = compare_arrays(Wn, Wr)
            ok = rw["allclose"] and (Pp is None and Nq is None if not send else compare_arrays(Pp, Pr)["allclose"] and compare_arrays(Nq, Nr)["allclose"])
            add(f"{path}.loop_{'send' if send else 'w1'}", g, ("추가: 양·음·0 간선 · 비활성 · P = N > 0 이 섞인 층 = 순수 Python 간선 반복문 (W·P_prev·N_prev)" if send else
                                                         "추가: W1 형 (send = False) 갱신 = 반복문 참조, 수신 버퍼를 만들지 않는다"), bool(ok),
                f"W 최대 차 {fmt_g(rw['max_abs_diff'])}" + (f" · P_prev 최대 차 {fmt_g(compare_arrays(Pp, Pr)['max_abs_diff'])} · N_prev 최대 차 {fmt_g(compare_arrays(Nq, Nr)['max_abs_diff'])}"
                                                            if send else f" · 돌려준 수신 버퍼 {Pp}, {Nq}"), enf)
        Wc = np.array(W)
        Pc, Nc = np.ascontiguousarray(P), np.ascontiguousarray(Nn)
        Pp, Nq = v25_layer(path, Wc, np.ascontiguousarray(H), Pc, Nc, 0.05, True)
        shared = any(np.shares_memory(x, y) for x in (Pp, Nq) for y in (Pc, Nc, Wc)) or np.shares_memory(Pp, Nq)
        add(f"{path}.no_alias", g, "추가: 두 누적 공간 P_prev·N_prev 는 입력 채널·가중치·서로와 메모리를 공유하지 않는다", not shared, f"공유 {shared}", enf)

    g = "소스 구조 (주석·문자열 제외)"
    funcs = [v25_backward_update, v25_backward_update_row, v25_row_layer, v25_backward_update_jit, _jit_layer, _build_edge_kernel]
    facts = {f.__name__: _source_facts(f) for f in funcs}
    if not all(v["available"] for v in facts.values()):
        add("src", g, "새 방식 역방향 소스 검사", None, f"소스를 읽지 못했다: {facts}")
    else:
        bad = {k: [c for c in v["calls"] if c in FORBIDDEN_CALLS or c in ("bp_backward_update", "v24a_backward_update")] for k, v in facts.items()}
        mm = {k: v["matmul_sites"] for k, v in facts.items()}
        add("src_v25", g, "새 방식 역방향 (두 경로) 에 @ · dot · einsum · matmul 과 BP·v24 함수가 없다", not any(mm.values()) and not any(bad.values()),
            f"@ 위치 {mm} · 금지 호출 {bad}")

    g = "작은 무작위 망 전체 (세 방식)"
    keys = {"P_v24": "새 방식의 층별 P = v24 A 의 P", "N_v24": "새 방식의 층별 N = v24 A 의 N", "PmN_D": "새 방식의 P − N = BP 의 D",
            "W_v24": "갱신 후 W: 새 방식 = v24 A", "W_bp": "갱신 후 W: 새 방식 = BP"}
    worst = {k: 0.0 for k in keys}
    ok = {k: True for k in keys}
    for s, B in ((1, 5), (2, 1), (3, 3)):
        rng = np.random.default_rng([SEED, 2503, s])
        dims = (9, 7, 6, 5, 4)
        Ws = []
        for l in range(4):
            W = rng.standard_normal((dims[l + 1], dims[l])) * 0.8
            W[rng.uniform(size=W.shape) < 0.15] = 0.0
            Ws.append(W)
        X = rng.uniform(0.0, 1.0, (B, dims[0])) * (rng.uniform(size=(B, dims[0])) < 0.8)
        y = rng.integers(0, dims[-1], B)
        Hs, logits = forward(Ws, X)
        _, D4 = loss_and_delta(logits, y)
        caps = {CN: {}, CA24: {}, CB: {}}
        Wc = {c: [w.copy() for w in Ws] for c in caps}
        for c in caps:
            backward_of(c)(Wc[c], Hs, D4, caps[c])
        for li in range(4):
            k = li + 1
            for key, a, bref in (("P_v24", caps[CN][f"P{k}"], caps[CA24][f"P{k}"]), ("N_v24", caps[CN][f"N{k}"], caps[CA24][f"N{k}"]),
                                 ("PmN_D", caps[CN][f"P{k}"] - caps[CN][f"N{k}"], caps[CB][f"D{k}"]),
                                 ("W_v24", Wc[CN][li], Wc[CA24][li]), ("W_bp", Wc[CN][li], Wc[CB][li])):
                r = compare_arrays(a, bref)
                ok[key] = ok[key] and r["allclose"]
                worst[key] = max(worst[key], math.inf if r["max_abs_diff"] is None else r["max_abs_diff"])
    for key, nm in keys.items():
        add(f"net_{key}", g, nm + f" ({selected} · 배치 5·1·3 · 0 간선 포함)", ok[key], f"최대 차 {fmt_g(worst[key])}", max_abs_diff=worst[key])

    g = "수정량 = 교차엔트로피 기울기"
    rng = np.random.default_rng([SEED, 2504])
    dims, B = (5, 4, 4, 3, 3), 4
    for _ in range(200):
        Ws = [rng.standard_normal((dims[l + 1], dims[l])) for l in range(4)]
        X = rng.uniform(0.1, 1.0, (B, dims[0]))
        y = rng.integers(0, dims[-1], B)
        h, zmin = X, math.inf
        for l in range(3):
            z = h @ Ws[l].T
            zmin = min(zmin, float(np.abs(z).min()))
            h = np.maximum(z, 0.0)
        if zmin > 1e-3 and np.count_nonzero(h) >= 3:
            break
    Hs, logits = forward(Ws, X)
    _, D4 = loss_and_delta(logits, y)
    eps = 1e-6
    num = [np.zeros_like(w) for w in Ws]
    for l in range(4):
        for idx in np.ndindex(*Ws[l].shape):
            Wa = [w.copy() for w in Ws]
            Wm = [w.copy() for w in Ws]
            Wa[l][idx] += eps
            Wm[l][idx] -= eps
            num[l][idx] = (loss_and_delta(forward(Wa, X)[1], y)[0] - loss_and_delta(forward(Wm, X)[1], y)[0]) / (2 * eps)
    for c in (CN, CB):
        Wc = [w.copy() for w in Ws]
        backward_of(c)(Wc, Hs, D4)
        worst_fd = max(float(np.abs((Wc[l] - Ws[l]) / eta_of(l) + num[l]).max()) for l in range(4))
        add(f"fd_{c}", g, f"{c}: (W_new − W_old)/η = −∂CE/∂W (중앙 차분 h = 1e-6, 네 행렬 전 원소)", worst_fd < 1e-6, f"최대 차 {fmt_g(worst_fd)} (허용 1e-6)", max_abs_diff=worst_fd)

    g = "상태 독립"
    base = [rng.standard_normal((dims[l + 1], dims[l])) for l in range(4)]
    A = [w.copy() for w in base]
    Bm = [w.copy() for w in base]
    shared = any(np.shares_memory(a, b) for a in A for b in Bm)
    hB = sha256_array(*Bm)
    train_step(A, rng.uniform(0.0, 1.0, (4, dims[0])), rng.integers(0, dims[-1], 4), v25_backward_update)
    add("independent", g, "깊은 복사한 두 모델: 한쪽을 학습해도 다른 쪽은 바뀌지 않는다", (not shared) and sha256_array(*Bm) == hB and sha256_array(*A) != hB,
        f"메모리 공유 {shared} · 다른 쪽 해시 그대로 {sha256_array(*Bm) == hB}")
    return out


def first_batch_check(init: Sequence[np.ndarray], X1: np.ndarray, y1: np.ndarray, idx: np.ndarray,
                      data: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[np.ndarray]]]:
    """검사 4: 같은 초기값의 세 복사본으로 새 방식 · v24 A · BP 를 한 단계씩 (학습과 같은 함수). 은닉층의 새 P·N 을 v24 A 와 각각,
    P − N 을 BP 의 D 와 비교하고, 모든 층의 갱신 후 W 와 실제 변화량 W_new − W_old 를 비교한다 (np.allclose atol 1e-12 · rtol 1e-10, 최대 절대 차)."""
    b = len(y1)
    caps: dict[str, dict[str, Any]] = {c: {} for c in BENCH_METHODS}
    Wt: dict[str, list[np.ndarray]] = {}
    ces = {}
    for c in BENCH_METHODS:
        Wc = [np.array(w, dtype=np.float64, copy=True) for w in init]
        Hs, logits = forward(Wc, X1)
        ce, D4 = loss_and_delta(logits, y1)
        backward_of(c)(Wc, Hs, D4, caps[c])
        Wt[c], ces[c] = Wc, (ce, int(np.count_nonzero(logits.argmax(axis=1) == y1)))
    checks: list[dict[str, Any]] = []
    layers: dict[str, Any] = {}

    def add(cid: str, layer: str, name: str, r: dict[str, Any]) -> None:
        checks.append({"id": cid, "group": "검사 4: 실제 첫 MNIST 배치", "layer": layer, "name": name, "status": "통과" if r["allclose"] else "실패",
                       "implementation": f"{CN} ({_V25['path']})",
                       "detail": f"최대 절대 차 {fmt_g(r['max_abs_diff'])} (np.allclose atol {ATOL:g} · rtol {RTOL:g})", **r})

    for li in (3, 2, 1, 0):
        k, m = li + 1, MATS[li]
        P, N = caps[CN][f"P{k}"], caps[CN][f"N{k}"]
        res = {"P_vs_v24": compare_arrays(P, caps[CA24][f"P{k}"]), "N_vs_v24": compare_arrays(N, caps[CA24][f"N{k}"]),
               "PmN_vs_BP_D": compare_arrays(P - N, caps[CB][f"D{k}"]),
               "W_after_vs_v24": compare_arrays(Wt[CN][li], Wt[CA24][li]), "W_after_vs_BP": compare_arrays(Wt[CN][li], Wt[CB][li]),
               "dW_vs_v24": compare_arrays(Wt[CN][li] - init[li], Wt[CA24][li] - init[li]), "dW_vs_BP": compare_arrays(Wt[CN][li] - init[li], Wt[CB][li] - init[li])}
        layers[m] = {**res, "both_positive_cells": int(np.count_nonzero((P > 0) & (N > 0))), "cells": int(P.size), "max_P_plus_N": float((P + N).max())}
        where = "출력" if li == 3 else f"H{li + 1}"
        for key, nm in (("P_vs_v24", f"{m} 쪽 ({where}) 새 P 대 v24 A 의 P"), ("N_vs_v24", f"{m} 쪽 ({where}) 새 N 대 v24 A 의 N"),
                        ("PmN_vs_BP_D", f"{m} 쪽 ({where}) 새 P − N 대 BP 의 D"), ("W_after_vs_v24", f"{m} 갱신 후 W: 새 방식 대 v24 A"),
                        ("W_after_vs_BP", f"{m} 갱신 후 W: 새 방식 대 BP"), ("dW_vs_v24", f"{m} 실제 변화량 W_new − W_old: 새 방식 대 v24 A"),
                        ("dW_vs_BP", f"{m} 실제 변화량 W_new − W_old: 새 방식 대 BP")):
            add(f"fb.{m}.{key}", m, nm, res[key])
    dW = {c: {m: float(np.linalg.norm(Wt[c][li] - init[li])) for li, m in enumerate(MATS)} for c in BENCH_METHODS}
    ce, correct = ces[CN]
    std = bool(data["standard"])
    changed = changed_settings()
    applicable = std and not changed
    reason = "표준 MNIST · 기본 설정" if applicable else ("; ".join(([] if std else [f"공식 MNIST 와 다른 자료 ({data['standard_reason']})"]) +
                                                                ([f"기본 설정이 아니다 ({', '.join(changed)})"] if changed else [])))
    R = FIRST_BATCH_REF
    rows = []
    for item, comp_v, ref_v, exact in (("첫 배치 인덱스 앞 5 개", [int(v) for v in idx[:5]], R["first5_train_indices"], True),
                                       ("갱신 전 CE", ce, R["ce"], False), ("갱신 전 정답 수", correct, R["correct"], True)):
        row: dict[str, Any] = {"item": item, "computed": comp_v, "reference": ref_v}
        if not applicable:
            row["result"] = "적용 안 됨"
        else:
            okr = comp_v == ref_v if exact else bool(np.isclose(float(comp_v), float(ref_v), rtol=REF_RTOL, atol=REF_ATOL))
            row.update(match=bool(okr), result="일치" if okr else "불일치 (경고)")
        rows.append(row)
    fb = {"batch_indices": [int(v) for v in idx], "labels": [int(v) for v in y1], "ce": ce, "correct": correct, "batch_n": b,
          "ce_by_method": {c: ces[c][0] for c in BENCH_METHODS}, "dW_fro": dW, "layers": layers,
          "reference": {"applicable": applicable, "reason": reason, "rows": rows, "matches": sum(1 for r in rows if r.get("match")),
                        "compared": sum(1 for r in rows if "match" in r), "tolerance": {"rtol": REF_RTOL, "atol": REF_ATOL, "integers_and_lists": "정확히 같음"},
                        "note": "참고값은 결과로 대입하지 않고 대조만 한다 (합격 기준 아님)"}}
    return fb, checks, {CN: Wt[CN], CB: Wt[CB]}


def memory_report(init: Sequence[np.ndarray], X1: np.ndarray, y1: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """작업 메모리 (요청서 9 절 (나)) — 별도 검산 호출: 첫 배치 한 단계의 역방향에서 주요 배열을 실제 shape·dtype·nbytes 와 살아 있는 구간으로 집계하고,
    같은 호출을 tracemalloc 으로도 따로 잰다 (NumPy 할당만 · JIT 내부 할당 제외). 모델 가중치·발화 흔적 (공통 상주분) 은 따로 적는다."""
    methods = []
    if _V25["path"] == "EDGE_JIT":
        methods.append(("V25_PN (EDGE_JIT)", v25_backward_update_jit))
    methods.append(("V25_PN (NUMPY_ROW)", v25_backward_update_row))
    methods += [("V24_A", v24a_backward_update), ("BP", bp_backward_update)]
    out: dict[str, Any] = {}
    for name, fn in methods:
        Wc = [np.array(w, dtype=np.float64, copy=True) for w in init]
        Hs, logits = forward(Wc, X1)
        _, D4 = loss_and_delta(logits, y1)
        mem = MemTracker()
        for li, w in enumerate(Wc):
            mem.add(f"W{li + 1}", CAT_RESIDENT, w)
        for li, h in enumerate(Hs):
            mem.add(f"H{li}", CAT_RESIDENT, h)
        mem.add("D4", CAT_SIGNAL, D4)
        resident = sum(int(a.nbytes) for a in list(Wc) + list(Hs))
        fn(Wc, Hs, D4, None, mem)
        rep = mem.report()
        Wc2 = [np.array(w, dtype=np.float64, copy=True) for w in init]
        Hs2, logits2 = forward(Wc2, X1)
        _, D42 = loss_and_delta(logits2, y1)
        tracemalloc.start()
        base_cur, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        fn(Wc2, Hs2, D42)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        items = rep["items"]
        g_items = [k for k, v in items.items() if v["category"] == CAT_G]
        e3_items = [k for k, v in items.items() if v["category"] == CAT_EDGE3D]
        w1_recv = [k for k, v in items.items() if v["category"] in (CAT_RECV, CAT_ROW, CAT_SIGNAL) and v["shape"] and v["shape"][-1] == DIMS[0]]
        out[name] = {**rep, "resident_bytes": resident, "backward_peak_bytes_excluding_resident": rep["peak_concurrent_bytes"] - rep["peak_breakdown_bytes"][CAT_RESIDENT],
                     "tracemalloc_peak_bytes": int(peak - base_cur), "G_items": g_items, "edge3d_items": e3_items, "input_size_buffers": w1_recv,
                     "G_total_bytes_if_present": sum(items[k]["nbytes"] for k in g_items)}
    checks: list[dict[str, Any]] = []
    for name in [n for n, _ in methods if n.startswith("V25_PN")]:
        r = out[name]
        enf = name == f"V25_PN ({_V25['path']})"
        st = (lambda ok: "통과" if ok else ("실패" if enf else "경고"))
        checks.append({"id": f"mem.{name}.no_G", "group": "작업 메모리 구조", "name": f"{name}: 수정량 G1~G4 ({G_TOTAL_BYTES:,} 바이트 = {G_TOTAL_BYTES / 1024:.1f} KiB) 가 없다",
                       "status": st(not r["G_items"]), "detail": f"G 배열 {r['G_items'] or '없음'}"})
        checks.append({"id": f"mem.{name}.no_3d", "group": "작업 메모리 구조", "name": f"{name}: 간선별 3 차원 임시 배열이 없다",
                       "status": st(not r["edge3d_items"]), "detail": f"3 차원 배열 {r['edge3d_items'] or '없음'}"})
        checks.append({"id": f"mem.{name}.no_input_buffer", "group": "작업 메모리 구조", "name": f"{name}: W1 에서 입력 크기 ({DIMS[0]}) 의 수신·작업 버퍼를 만들지 않는다 (행 버퍼 S 제외)",
                       "status": st(not [k for k in r["input_size_buffers"] if not k.startswith("S@") and not k.startswith("g_row@")]),
                       "detail": f"입력 크기 배열 {r['input_size_buffers'] or '없음'} (NUMPY_ROW 의 W1 수정량용 S·g_row 는 요청서 6 절의 행 버퍼)"})
        # 등록에 기대지 않는 교차 확인: tracemalloc 으로 따로 잰 새 할당 최대가 배열 집계보다 크게 많으면 집계에 없는 큰 배열이 있었다는 뜻이다.
        tm, tr = r["tracemalloc_peak_bytes"], r["backward_peak_bytes_excluding_resident"]
        d4b = int(r["items"].get("D4", {}).get("nbytes", 0))               # D4 는 호출 전에 만들어 tracemalloc 에 들어가지 않는다
        excess = tm - (tr - d4b)
        allow = 3 * int(np.getbufsize()) * 8 + 16384                       # ufunc 내부 버퍼 (피연산자 셋까지) + 배열 머리·작은 객체
        stx = "통과" if excess <= allow else ("실패" if excess >= 2 * allow and enf else "경고")
        checks.append({"id": f"mem.{name}.unregistered", "group": "작업 메모리 구조",
                       "name": f"{name}: 배열 집계에 없는 큰 할당이 없다 — tracemalloc 새 할당 최대 − 집계 최대가 NumPy 내부 버퍼 허용치 {allow:,} 바이트 이하 "
                               f"(그 두 배 {2 * allow:,} 바이트 이상이면 실패 · 사이는 경고; G1·W1 사본 한 행렬은 {DIMS[0] * DIMS[1] * 8:,} 바이트)",
                       "status": stx, "detail": f"tracemalloc {tm:,} · 집계 {tr:,} (호출 전에 만든 D4 {d4b:,} 바이트 제외 시 {tr - d4b:,}) · 차 {excess:+,} 바이트 "
                                                 "(집계에 없는 할당의 하한 — 배열 머리·NumPy 내부 버퍼 포함)"})
    return out, checks


# ======================================================================
# 실험 (데이터 준비 뒤: 경로 선택 → 검산 → 작업 메모리 → 워밍업 → 짧은 속도 비교 → 본 학습·검증 → test → 저장)
# ======================================================================
class Experiment:

    def __init__(self, data: dict[str, Any], t_program_ns: int) -> None:
        self.data = data
        self.t_program_ns = t_program_ns
        self.started = now_text()
        self.status = "진행 중"
        self.status_detail = ""
        self.stage = "준비"
        self.where: dict[str, Any] | None = None
        self.error: dict[str, Any] | None = None
        self.config: dict[str, Any] = {}
        self.env: dict[str, Any] = {}
        self.path_info: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []
        self.order_hashes: dict[int, str] = {}
        self.best: dict[str, dict[str, Any] | None] = {c: None for c in CONDITIONS}
        self.final: dict[str, Any] | None = None
        self.checks: dict[str, list[dict[str, Any]]] = {"input": list(data["checks"]), "split_init": [], "synthetic": [], "first_batch": [], "memory": [], "first_step": []}
        self.first_batch: dict[str, Any] | None = None
        self.first_expect: dict[str, list[np.ndarray]] | None = None
        self.memory: dict[str, Any] | None = None
        self.warmup: dict[str, Any] | None = None
        self.bench: dict[str, Any] | None = None
        self.times = {"path_select_s": 0.0, "checks_s": 0.0, "memory_s": 0.0, "warmup_s": 0.0, "bench_s": 0.0, "dev_eval_s": 0.0, "test_eval_s": 0.0, "save_s": 0.0}
        self.epochs_done = 0
        self.elapsed_s = 0.0
        self.saved_ok = False
        root = script_dir() / "runs_v25"
        root.mkdir(parents=True, exist_ok=True)
        base = f"run_{local_stamp()}"
        name, k = base, 2
        while (root / name).exists() or (root / f"{name}.zip").exists():
            name, k = f"{base}_{k}", k + 1
        (root / name).mkdir()
        self.dir = (root / name).resolve()
        self.zip_path = (root / f"{name}.zip").resolve()

    def _elapsed(self) -> float:
        return (time.perf_counter_ns() - self.t_program_ns) / 1e9

    # ---------------------------------------------------------------- 진입
    def run(self) -> int:
        say(f"\n[결과 폴더] {self.dir}")
        try:
            self._select_path()
            self._prepare()
            self._run_checks()
            self._memory()
            self._warmup()
            self._bench()
            self._epoch0()
            for e in range(1, EPOCHS + 1):
                self._epoch(e)
            self._final_test()
            self.status = "완료"
        except CheckFailed as exc:
            self.status = "미완료 — 학습 전 검산 실패 (본 학습 안 함)"
            self.status_detail = str(exc)
            say("\n[검산 실패] 경로를 바꾸지 않고 멈춘다. 실패한 구현·층·실제값을 저장한다.")
        except NonFinite as exc:
            self.status = "미완료 — 유한하지 않은 값"
            self.status_detail = str(exc)
            self.error = {"kind": "NonFinite", **exc.record}
            say("\n[멈춤] 유한하지 않은 값이 나왔다. 완료한 범위까지 저장한다 (test 는 하지 않는다).")
        except KeyboardInterrupt:
            self.status = "미완료 — 사용자 중단 (Ctrl+C)"
            w = self.where or {}
            self.status_detail = f"단계 '{self.stage}'" + (f" · 조건 {w.get('condition')} · epoch {w.get('epoch')} · 배치 {w.get('batch')}" if w else "")
            say(f"\n[중단] Ctrl+C — {self.status_detail}. 완료한 범위까지 저장한다 (test 는 하지 않는다).")
        except Exception as exc:                                            # noqa: BLE001 — 예상하지 못한 오류도 기록을 남긴다
            self.status = "미완료 — 오류"
            self.status_detail = f"{type(exc).__name__}: {exc} (단계 '{self.stage}')"
            self.error = {"kind": type(exc).__name__, "message": str(exc), "stage": self.stage, "where": self.where, "traceback": traceback.format_exc()}
            traceback.print_exc()
            say(f"\n[오류] {self.status_detail}")
        self._save_all()
        return 0 if self.status == "완료" else 1

    # ---------------------------------------------------------------- 경로 선택 · 준비
    def _select_path(self) -> None:
        self.stage = "V25_PN 실행 경로 선택"
        t0 = time.perf_counter()
        self.path_info = select_v25_path()
        self.path_info = {k: v for k, v in self.path_info.items() if k != "kernel"}
        self.times["path_select_s"] = time.perf_counter() - t0
        say(f"\n[V25_PN 실행 경로] {self.path_info['path']} — {self.path_info['reason']}"
            + (f" · JIT 컴파일 {self.path_info['compile_s']:.2f}초 (시간 측정 전에 끝냄)" if self.path_info.get("compile_s") is not None else ""))
        if self.path_info["path"] != "EDGE_JIT":
            say(f"  간선 단위 JIT 를 쓰려면 Numba 가 필요하다 (자동 설치하지 않는다): \"{sys.executable}\" -m pip install numba")

    def _prepare(self) -> None:
        self.stage = "분할·초기값"
        d = self.data
        self.train_idx, self.dev_idx, self.alloc = make_split(d["y_train"])
        overlap = int(np.intersect1d(self.train_idx, self.dev_idx).size)
        union_ok = bool(np.array_equal(np.union1d(self.train_idx, self.dev_idx), np.arange(N_TRAIN_ALL)))
        sc = self.checks["split_init"]
        sc.append({"id": "split.sizes", "group": "분할·초기값", "name": "학습 50,000 · 검증 10,000",
                   "status": "통과" if (len(self.train_idx), len(self.dev_idx)) == (50000, 10000) else "실패",
                   "detail": f"학습 {len(self.train_idx):,} · 검증 {len(self.dev_idx):,} · 검증 숫자별 {self.alloc.tolist()}"})
        sc.append({"id": "split.disjoint", "group": "분할·초기값", "name": "학습·검증이 겹치지 않고 합치면 train 60,000 전체",
                   "status": "통과" if overlap == 0 and union_ok else "실패", "detail": f"겹침 {overlap} · 합집합 = 0~59,999 {union_ok}"})
        self.X_all, self.y_all = d["x_train"], d["y_train"]
        self.X_dev, self.y_dev = self.X_all[self.dev_idx], self.y_all[self.dev_idx]
        self.init = init_weights()
        self.models = {c: [w.copy() for w in self.init] for c in CONDITIONS}       # 공통 초기값을 양쪽에 각각 깊은 복사
        init_sha = [sha256_array(w) for w in self.init]
        model_sha = {c: [sha256_array(w) for w in self.models[c]] for c in CONDITIONS}
        shares = {f"{a}~{b}.{m}": bool(np.shares_memory(x, y))
                  for (a, A), (b, Bm) in (((CN, self.models[CN]), (CB, self.models[CB])), ((CN, self.models[CN]), ("init", self.init)),
                                         ((CB, self.models[CB]), ("init", self.init)))
                  for m, x, y in zip(MATS, A, Bm)}
        sc.append({"id": "init.hash", "group": "분할·초기값", "name": "두 모델의 초기 행렬 해시 = 공통 초기값 (SHA-256)",
                   "status": "통과" if model_sha[CN] == init_sha and model_sha[CB] == init_sha else "실패",
                   "detail": " · ".join(f"{m} {h[:12]}" for m, h in zip(MATS, init_sha))})
        sc.append({"id": "init.no_shared_memory", "group": "분할·초기값", "name": "두 모델·공통 초기값 사이 np.shares_memory 가 모두 거짓",
                   "status": "통과" if not any(shares.values()) else "실패", "detail": f"검사 {len(shares)} 쌍 · 공유 {sum(shares.values())}"})
        sc.append({"id": "init.shapes", "group": "분할·초기값", "name": "W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32] (총 110,912)",
                   "status": "통과" if [list(w.shape) for w in self.init] == [[128, 784], [64, 128], [32, 64], [10, 32]] else "실패",
                   "detail": f"{[list(w.shape) for w in self.init]} · 합 {sum(w.size for w in self.init):,}"})
        self.env = env_record()
        self.env["numba"] = self.path_info.get("numba_version")
        self.config = {
            "format": "fc_v25/config/1", "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "created": self.started,
            "settings": {"SEED": SEED, "EPOCHS": EPOCHS, "BATCH_SIZE": BATCH_SIZE, "EVAL_BATCH": EVAL_BATCH, "ETA_HIDDEN": ETA_HIDDEN, "ETA_HEAD": ETA_HEAD,
                         "WARMUP_BATCHES": WARMUP_BATCHES, "BENCH_BATCHES": BENCH_BATCHES, "BENCH_ROUNDS": BENCH_ROUNDS, "V24_BLOCK": V24_BLOCK,
                         "dtype": "float64", "threads": 1, "changed_from_default": changed_settings()},
            "v25_path": self.path_info,
            "structure": {"dims": list(DIMS), "matrices": {m: list(w.shape) for m, w in zip(MATS, self.init)},
                          "weights": {**{m: int(w.size) for m, w in zip(MATS, self.init)}, "total": int(sum(w.size for w in self.init))},
                          "bias": "없음", "hidden": "ReLU (H > 0 = 활성, Z = 0 은 비활성)", "output": "softmax · 배치 평균 교차엔트로피"},
            "conditions": {CN: "간선마다 갱신 전 가중치를 한 번 읽어 배치 전체의 P·N 전달과 g = Σ(P − N)·H 를 함께 누적한 뒤 그 간선을 한 번 갱신 (EDGE_JIT 또는 NUMPY_ROW)",
                           CB: "G = Dᵀ·H/b 를 모두 구한 뒤 W += η·G; D_prev = (D·W)⊙(H > 0)",
                           CA24: "검산·짧은 비교 전용: G = (P − N)ᵀ·H/b 저장 + 보내는 뉴런 8 개 블록의 간선별 전달 (본 학습 안 함)",
                           "order": "본 학습: 홀수 epoch V25_PN 먼저, 짝수 epoch BP 먼저 · 짧은 비교: 라운드마다 V25_PN → V24_A → BP 순서를 한 칸씩 순환",
                           "timing": "time.perf_counter_ns: 배치 준비 뒤 순방향·손실·교정 신호·역방향·갱신 완료까지 (모델의 임시 배열 할당 포함). "
                                     "검산·워밍업·JIT 컴파일·메모리 진단·평가·출력·저장 제외."},
            "data": {"source": d["source"], "array_sha256": d["identity_sha256"], "standard_mnist": d["standard"], "standard_reason": d["standard_reason"],
                     "preprocess": "[N,28,28] 또는 [N,784] → 행 우선 [N,784] → float64 → /255 한 번 · 레이블 int64 · 증강 없음",
                     "split": {"rule": "quotas = counts·10000/60000 → 내림 → (quotas − alloc) 가 큰 숫자에 1 씩 → default_rng([SEED, 107]) 로 숫자 0~9 순서",
                               "dev_counts": self.alloc.tolist(), "n_train": int(len(self.train_idx)), "n_dev": int(len(self.dev_idx)), "overlap": overlap,
                               "train_idx_sha256": sha256_array(self.train_idx), "dev_idx_sha256": sha256_array(self.dev_idx)},
                     "order": "epoch e (1 부터): train_idx[default_rng([SEED, 1010, e, 11]).permutation(50000)]", "order_sha256": self.order_hashes},
            "init": {"rule": "은닉 W_l[j] = (2·비트 − 1)/√n_in, 비트 = PCG64(SeedSequence([SEED, 19, l, j])) 의 (n_in+7)//8 바이트; W4 = default_rng([SEED, 9090, 32]) 정규 × 0.01/√32",
                     "sha256": dict(zip(MATS, init_sha)), "models_sha256": {c: dict(zip(MATS, model_sha[c])) for c in CONDITIONS}, "shares_memory": shares},
            "environment": self.env,
            "output": {"run_dir": str(self.dir), "zip": str(self.zip_path)},
        }
        write_json(self.dir / "config.json", self.config)

    def _all_pre_checks(self) -> list[dict[str, Any]]:
        return self.checks["input"] + self.checks["split_init"] + self.checks["synthetic"] + self.checks["first_batch"] + self.checks["memory"]

    def _save_checks(self) -> None:
        pre = self._all_pre_checks()
        write_json(self.dir / "checks.json", {
            "format": "fc_v25/checks/1", "program": PROGRAM, "version": VERSION, "v25_path": self.path_info,
            "tolerance": {"same_state": {"atol": ATOL, "rtol": RTOL}, "reference": {"atol": REF_ATOL, "rtol": REF_RTOL}},
            "pre_training_summary": {"total": len(pre), "passed": sum(1 for c in pre if c["status"] == "통과"),
                                     "failed": [c["id"] for c in pre if c["status"] == "실패"],
                                     "warnings": [c["id"] for c in pre if c["status"] in ("경고", "확인 못함")]},
            "input": self.checks["input"], "split_init": self.checks["split_init"], "synthetic": self.checks["synthetic"],
            "first_batch": {"checks": self.checks["first_batch"], "record": self.first_batch,
                            "note": "같은 초기값의 세 복사본 (새 방식 · v24 A · BP) 으로 첫 실제 배치 한 단계씩 — 검산 뒤 본 학습은 원래 초기 상태에서 시작"},
            "memory_structure": self.checks["memory"], "first_step_in_training": self.checks["first_step"],
        })

    def _fail_if_any(self, group: list[dict[str, Any]], what: str) -> None:
        fails = [c for c in group if c["status"] == "실패"]
        if fails:
            lines = []
            for c in fails:
                extra = f" · 위치 {c['at']} 계산 {c.get('value')!r} 기준 {c.get('reference')!r}" if c.get("at") is not None else ""
                impl = c.get("implementation") or f"{CN} ({_V25['path']})"
                lines.append(f"    [{c['group']}] ({impl}) {c['name']} — {c['detail']}{extra}")
            raise CheckFailed(f"{what}: {len(fails)} 항목 실패 — 구현·층·실제값은 checks.json 에 저장했다:\n" + "\n".join(lines))

    # ---------------------------------------------------------------- 검산
    def _run_checks(self) -> None:
        self.stage = "학습 전 검산"
        t0 = time.perf_counter()
        say(f"\n[검산] 학습 전 검산 (임시 복사본 · 시간 측정 제외 · 새 갱신 함수 = {CN} {_V25['path']})")
        self.checks["synthetic"] = synthetic_checks()
        idx = epoch_order(self.train_idx, 1)[:BATCH_SIZE]
        fb, fb_checks, self.first_expect = first_batch_check(self.init, self.X_all[idx], self.y_all[idx], idx, self.data)
        self.first_batch = fb
        self.checks["first_batch"] = fb_checks
        self.times["checks_s"] = time.perf_counter() - t0
        self._save_checks()
        groups: dict[str, list[int]] = {}
        for c in self.checks["input"] + self.checks["split_init"] + self.checks["synthetic"] + self.checks["first_batch"]:
            g = groups.setdefault(c["group"], [0, 0])
            g[0] += c["status"] == "통과"
            g[1] += 1
        say("  " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()) + f" · 검산 시간 {fmt_s(self.times['checks_s'])}")
        for c in self.checks["synthetic"]:
            if c["status"] in ("경고", "확인 못함"):
                say(f"  {c['status']}: {c['name']} — {c['detail']}")
        lay = fb["layers"]
        say("  첫 배치 최대 절대 차 (새 방식 기준): " + " · ".join(
            f"{m} P·N 대 v24 {fmt_g(max(lay[m]['P_vs_v24']['max_abs_diff'], lay[m]['N_vs_v24']['max_abs_diff']))}, P−N 대 D {fmt_g(lay[m]['PmN_vs_BP_D']['max_abs_diff'])}, "
            f"W 대 BP {fmt_g(lay[m]['W_after_vs_BP']['max_abs_diff'])}" for m in reversed(MATS)))
        ref = fb["reference"]
        say(f"  첫 배치: 인덱스 앞 5 개 {fb['batch_indices'][:5]} · 갱신 전 CE {fb['ce']:.14f} · 정답 {fb['correct']}/{fb['batch_n']} — " +
            (f"참고값 대조 일치 {ref['matches']}/{ref['compared']}" + ("" if ref["matches"] == ref["compared"] else " (불일치는 경고)") if ref["applicable"]
             else f"참고값 적용 안 됨 ({ref['reason']})"))
        self._fail_if_any(self.checks["input"] + self.checks["split_init"] + self.checks["synthetic"] + self.checks["first_batch"], "학습 전 검산")

    def _memory(self) -> None:
        self.stage = "작업 메모리 계측"
        t0 = time.perf_counter()
        idx = epoch_order(self.train_idx, 1)[:BATCH_SIZE]
        rep, mchecks = memory_report(self.init, self.X_all[idx], self.y_all[idx])
        self.times["memory_s"] = time.perf_counter() - t0
        self.memory = {"methods": rep, "G1_G4_total_bytes": G_TOTAL_BYTES, "G1_G4_total_KiB": G_TOTAL_BYTES / 1024,
                       "process_peak_after_memory_check": process_peak_memory(),
                       "note": "주요 배열 용량은 실제 배열의 shape·dtype·nbytes 와 Python 에서 실제로 살아 있는 구간 (변수가 다시 묶이거나 함수가 끝날 때 해제) 으로 "
                               "집계한 값이다 (식 안의 짧은 임시도 크기대로 더함). tracemalloc 값은 같은 역방향을 따로 한 번 더 불러 그동안 새로 할당된 메모리의 최대치를 잰 것으로, "
                               "NumPy ufunc 내부 버퍼처럼 배열 집계에 없는 할당이 들어갈 수 있고 JIT 커널 안의 할당은 잡지 않는다 (커널 코드는 새 배열을 만들지 않는다). "
                               "프로세스 실측 최대 메모리는 데이터 전체를 포함한 값이라 역방향 작업 메모리와 다르다. 전체 메모리 절감률은 추정하지 않는다."}
        self.checks["memory"] = mchecks
        self._save_checks()
        say("\n[작업 메모리] 첫 배치 한 단계 역방향의 주요 배열 (공통 상주분 제외 최대 동시 용량) · tracemalloc NumPy 할당 최대")
        for name, r in rep.items():
            say(f"  {name:<20} 주요 배열 {r['backward_peak_bytes_excluding_resident']:,} 바이트 · tracemalloc {r['tracemalloc_peak_bytes']:,} 바이트 · "
                f"G {r['G_total_bytes_if_present']:,} 바이트 · 3 차원 임시 {r['category_peak_bytes'][CAT_EDGE3D]:,} · 행 버퍼 {r['category_peak_bytes'][CAT_ROW]:,}")
        self._fail_if_any(mchecks, "작업 메모리 구조 검사")

    # ---------------------------------------------------------------- 워밍업 · 짧은 비교
    def _bench_batches(self, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
        order1 = epoch_order(self.train_idx, 1)
        nb = min(n, -(-len(order1) // BATCH_SIZE))
        return [(self.X_all[order1[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]], self.y_all[order1[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]]) for i in range(nb)]

    def _warmup(self) -> None:
        self.stage = "워밍업"
        t0 = time.perf_counter()
        before = {c: sha256_array(*self.models[c]) for c in CONDITIONS}
        batches = self._bench_batches(WARMUP_BATCHES)
        for m in BENCH_METHODS:
            Wc = [w.copy() for w in self.init]
            for X, y in batches:
                train_step(Wc, X, y, backward_of(m))
        after = {c: sha256_array(*self.models[c]) for c in CONDITIONS}
        self.times["warmup_s"] = time.perf_counter() - t0
        self.warmup = {"batches_per_method": len(batches), "methods": list(BENCH_METHODS), "seconds": self.times["warmup_s"], "models_unchanged": before == after}
        if before != after:
            raise V25Error("워밍업 뒤 실제 모델의 해시가 바뀌었다 — 학습을 시작하지 않는다.")

    def _bench(self) -> None:
        """짧은 동일 조건 비교: 라운드마다 공통 초기값으로 복원해 첫 epoch 의 같은 배치를 같은 순서로 학습한다 (가중치는 폐기)."""
        self.stage = "짧은 속도 비교"
        t0 = time.perf_counter()
        batches = self._bench_batches(BENCH_BATCHES)
        nb = len(batches)
        rows, rounds = [], []
        clock = time.perf_counter_ns
        for r in range(BENCH_ROUNDS):
            seq = BENCH_METHODS[r % 3:] + BENCH_METHODS[:r % 3]
            finals: dict[str, list[np.ndarray]] = {}
            for pos, m in enumerate(seq):
                Wc = [w.copy() for w in self.init]
                bw = backward_of(m)
                full = back = 0
                for X, y in batches:
                    t1 = clock()
                    _, _, bns = train_step(Wc, X, y, bw)
                    full += clock() - t1
                    back += bns
                finals[m] = Wc
                rows.append({"round": r + 1, "position": pos + 1, "method": m, "implementation": f"{m} ({_V25['path']})" if m == CN else m, "batches": nb,
                             "full_ns": full, "backward_update_ns": back, "full_ms_per_batch": full / 1e6 / nb, "backward_update_ms_per_batch": back / 1e6 / nb})
            diffs = {f"{a}_vs_{b}": model_difference(finals[a], finals[b]) for a, b in ((CN, CB), (CA24, CB), (CN, CA24))}
            rounds.append({"round": r + 1, "order": list(seq), "weight_difference": diffs})
        med = {}
        for m in BENCH_METHODS:
            f = [x["full_ms_per_batch"] for x in rows if x["method"] == m]
            bb = [x["backward_update_ms_per_batch"] for x in rows if x["method"] == m]
            med[m] = {"full_ms_per_batch_median": statistics.median(f), "backward_update_ms_per_batch_median": statistics.median(bb), "rounds_full": f, "rounds_backward_update": bb}
        sv = {k: 100.0 * (1.0 - med[CN][k] / med[CA24][k]) for k in ("full_ms_per_batch_median", "backward_update_ms_per_batch_median")}
        self.times["bench_s"] = time.perf_counter() - t0
        self.bench = {"batches": nb, "rounds": BENCH_ROUNDS, "rows": rows, "round_checks": rounds, "median": med,
                      "v25_saving_vs_v24a_percent": sv, "v25_path": _V25["path"],
                      "note": "단기 측정 (첫 epoch 의 같은 배치 · 라운드 중앙값) — 전체 epoch 결과와 섞지 않는다. 이 단계의 가중치는 폐기했다."}
        say(f"\n[짧은 속도 비교] 첫 epoch 의 같은 {nb} 배치 × {BENCH_ROUNDS} 라운드 (순서 순환) · 라운드 중앙값 ms/배치 (단기 측정)")
        for line in table(["방식", "전체 단계", "역방향·갱신", "라운드별 전체"],
                          [[f"{m} ({_V25['path']})" if m == CN else m, f"{med[m]['full_ms_per_batch_median']:.4f}", f"{med[m]['backward_update_ms_per_batch_median']:.4f}",
                            " · ".join(f"{v:.3f}" for v in med[m]["rounds_full"])] for m in BENCH_METHODS]):
            say(line)
        say(f"  v24 A 대비 새 방식 시간 절감률: 전체 단계 {sv['full_ms_per_batch_median']:+.1f}% · 역방향·갱신 {sv['backward_update_ms_per_batch_median']:+.1f}% "
            "(음수 = 새 방식이 더 오래 걸림)")
        wd = rounds[-1]["weight_difference"]
        say("  라운드 끝 세 모델의 가중치 최대 차 (마지막 라운드): " + " · ".join(f"{k} {fmt_g(max(v[m] for m in MATS))}" for k, v in wd.items()))

    # ---------------------------------------------------------------- 본 학습
    def _epoch0(self) -> None:
        self.stage = "epoch 0 검증"
        t0 = time.perf_counter()
        row: dict[str, Any] = {"epoch": 0, "first": "", "order_sha256": ""}
        preds = {}
        for c in CONDITIONS:
            ev = evaluate(self.models[c], self.X_dev, self.y_dev)
            if not math.isfinite(ev["ce"]):
                raise NonFinite(c, 0, "검증", "초기 모델의 검증 CE 가 유한하지 않다")
            row[c] = {"dev_accuracy": ev["accuracy"], "dev_ce": ev["ce"], "dev_correct": ev["n_correct"], "new_best": False}
            preds[c] = ev["pred"]
        self.times["dev_eval_s"] += time.perf_counter() - t0
        row.update(dev_disagreements=int(np.count_nonzero(preds[CN] != preds[CB])), weight_diff=model_difference(self.models[CN], self.models[CB]),
                   time_ratio=None, elapsed_s=self._elapsed())
        self.history.append(row)
        say(f"\n[본 학습] {CN} ({_V25['path']}) 대 {CB} · epoch 1~{EPOCHS} · 배치 {BATCH_SIZE} · epoch 당 {-(-len(self.train_idx) // BATCH_SIZE):,} 배치 · "
            f"홀수 epoch {CN} 먼저, 짝수 epoch {CB} 먼저")
        say(f"[epoch 0] 학습 전 검증 정확도 {fmt_pct(row[CN]['dev_accuracy'])} · CE {row[CN]['dev_ce']:.4f} (두 조건 같은 초기 모델 · 예측 불일치 {row['dev_disagreements']})")
        self._save_progress()

    def _train_epoch(self, c: str, e: int, order: np.ndarray) -> dict[str, Any]:
        self.stage = f"epoch {e} {c} 학습"
        Ws = self.models[c]
        bw = backward_of(c)
        X_all, y_all = self.X_all, self.y_all
        clock = time.perf_counter_ns
        B = BATCH_SIZE
        n = int(len(order))
        train_ns = back_ns = 0
        ce_sum = 0.0
        correct = 0
        bi = -1
        try:
            for bi, s in enumerate(range(0, n, B)):
                idx = order[s:s + B]                                         # 배치 준비 (시간 제외)
                X = X_all[idx]
                y = y_all[idx]
                t0 = clock()
                ce, logits, bns = train_step(Ws, X, y, bw)                   # 순방향·손실·교정 신호·역방향·갱신 완료 (순수 학습 시간)
                train_ns += clock() - t0
                back_ns += bns
                if not math.isfinite(ce):
                    raise NonFinite(c, e, bi + 1, f"학습 배치의 평균 CE 가 유한하지 않다 ({ce})")
                ce_sum += ce * len(idx)
                correct += int(np.count_nonzero(logits.argmax(axis=1) == y))
                if e == 1 and bi == 0:
                    self._first_step_check(c)
        except NonFinite:
            raise
        except BaseException:
            self.where = {"condition": c, "epoch": e, "batch": bi + 1}
            raise
        for li, W in enumerate(Ws):
            if not np.isfinite(W).all():
                raise NonFinite(c, e, "epoch 끝", f"{MATS[li]} 에 유한하지 않은 값이 있다")
        sec = train_ns / 1e9
        return {"train_accuracy": correct / n, "train_ce": ce_sum / n, "train_ns": train_ns, "backward_update_ns": back_ns, "train_s": sec, "n": n,
                "batches": bi + 1, "ms_per_batch": train_ns / 1e6 / (bi + 1), "images_per_s": n / sec if sec > 0 else None}

    def _first_step_check(self, c: str) -> None:
        exp = (self.first_expect or {}).get(c)
        same = exp is not None and all(np.array_equal(a, b) for a, b in zip(self.models[c], exp))
        self.checks["first_step"].append({"id": f"fs.{c}", "group": "실제 학습 첫 갱신", "name": f"{c}: epoch 1 첫 배치의 실제 갱신 = 검사 4 의 갱신",
                                          "status": "통과" if same else "실패", "detail": "네 행렬 비트 단위로 같음" if same else "다르다"})

    def _epoch(self, e: int) -> None:
        order = epoch_order(self.train_idx, e)                              # 이 epoch 에 한 번만 만든다
        order_sha = sha256_array(order)
        self.order_hashes[e] = order_sha
        first = CN if e % 2 == 1 else CB
        seq = (first, CB if first == CN else CN)
        res: dict[str, dict[str, Any]] = {}
        for c in seq:
            res[c] = self._train_epoch(c, e, order)
        self.stage = f"epoch {e} 검증"
        t1 = time.perf_counter()
        preds = {}
        for c in CONDITIONS:
            ev = evaluate(self.models[c], self.X_dev, self.y_dev)
            if not math.isfinite(ev["ce"]):
                raise NonFinite(c, e, "검증", "검증 CE 가 유한하지 않다")
            res[c].update(dev_accuracy=ev["accuracy"], dev_ce=ev["ce"], dev_correct=ev["n_correct"])
            preds[c] = ev["pred"]
        self.times["dev_eval_s"] += time.perf_counter() - t1
        for c in CONDITIONS:
            nb = better(res[c]["dev_correct"], res[c]["dev_ce"], self.best[c])
            if nb:
                self.best[c] = {"epoch": e, "dev_accuracy": res[c]["dev_accuracy"], "dev_ce": res[c]["dev_ce"], "dev_correct": res[c]["dev_correct"],
                                "W": [w.copy() for w in self.models[c]]}           # 깊은 복사로 보관
            res[c]["new_best"] = nb
        row = {"epoch": e, "first": first, "order_sha256": order_sha, CN: res[CN], CB: res[CB],
               "time_ratio": res[CN]["train_ns"] / res[CB]["train_ns"] if res[CB]["train_ns"] > 0 else None,
               "dev_disagreements": int(np.count_nonzero(preds[CN] != preds[CB])), "weight_diff": model_difference(self.models[CN], self.models[CB]),
               "elapsed_s": self._elapsed()}
        self.history.append(row)
        self.epochs_done = e
        self._print_epoch(row)
        self._save_progress()

    def _print_epoch(self, row: dict[str, Any]) -> None:
        e = row["epoch"]
        L = [f"\n[epoch {e}/{EPOCHS}] {row['first']} 먼저 · 경과 {fmt_s(row['elapsed_s'])}"]
        for c in CONDITIONS:
            r = row[c]
            L.append(f"  {c:<6} train {fmt_pct(r['train_accuracy'])} · CE {r['train_ce']:.4f} → 검증 {fmt_pct(r['dev_accuracy'])} · CE {r['dev_ce']:.4f} · "
                     f"학습 {r['train_s']:.2f}초 ({r['ms_per_batch']:.3f} ms/배치 · {r['images_per_s']:,.0f} 이미지/초)" + (" · 최고 검증 갱신" if r["new_best"] else ""))
        wd = row["weight_diff"]
        L.append(f"  두 모델: 검증 예측 불일치 {row['dev_disagreements']} · 가중치 최대 차 " + " · ".join(f"{m} {fmt_g(wd[m])}" for m in MATS)
                 + (f" · 시간 비 T_new/T_BP {row['time_ratio']:.3f}" if row["time_ratio"] else ""))
        say("\n".join(L))

    def _save_progress(self) -> None:
        t0 = time.perf_counter()
        self._write_history_csv()
        self.times["save_s"] += time.perf_counter() - t0

    # ---------------------------------------------------------------- test
    def _final_test(self) -> None:
        self.stage = "최종 test"
        t0 = time.perf_counter()
        Xt, yt = self.data["x_test"], self.data["y_test"]
        res = {}
        for c in CONDITIONS:
            b = self.best[c]
            ev = evaluate(b["W"], Xt, yt)                                   # 양쪽 선택을 마친 뒤 각각 한 번
            if not math.isfinite(ev["ce"]):
                raise NonFinite(c, b["epoch"], "test", "test CE 가 유한하지 않다")
            res[c] = ev
        self.times["test_eval_s"] = time.perf_counter() - t0
        cn, cb = res[CN]["correct"], res[CB]["correct"]
        n = int(len(yt))
        both, n_only, b_only, both_wrong = (int(np.count_nonzero(cn & cb)), int(np.count_nonzero(cn & ~cb)),
                                            int(np.count_nonzero(~cn & cb)), int(np.count_nonzero(~cn & ~cb)))
        diff_pp = 100.0 * (res[CN]["accuracy"] - res[CB]["accuracy"])
        formula_pp = (n_only - b_only) * 100.0 / n
        self.final = {"test": res, "paired": {
            "n_test": n, "both_correct": both, "new_only_correct": n_only, "BP_only_correct": b_only, "both_wrong": both_wrong,
            "prediction_disagreements": int(np.count_nonzero(res[CN]["pred"] != res[CB]["pred"])),
            "sum_of_four": both + n_only + b_only + both_wrong, "sum_check": both + n_only + b_only + both_wrong == n,
            "accuracy_diff_pp_new_minus_BP": diff_pp, "formula_pp": formula_pp, "formula_check": abs(formula_pp - diff_pp) <= 1e-9}}

    # ---------------------------------------------------------------- 저장
    def _write_history_csv(self) -> None:
        header = ["epoch", "first_condition", "order_sha256"]
        for c in CONDITIONS:
            header += [f"{c}_train_accuracy", f"{c}_train_ce", f"{c}_dev_accuracy", f"{c}_dev_ce", f"{c}_epoch_train_seconds", f"{c}_backward_update_seconds",
                       f"{c}_ms_per_batch", f"{c}_images_per_second", f"{c}_new_best"]
        header += ["time_ratio_new_over_BP", "dev_accuracy_diff_pp_new_minus_BP", "dev_ce_diff_new_minus_BP", "dev_prediction_disagreements"]
        header += [f"maxabs_{m}_new_minus_BP" for m in MATS] + ["relfro_all_new_minus_BP", "elapsed_seconds"]
        rows = []
        for h in self.history:
            r: list[Any] = [h["epoch"], h["first"], h["order_sha256"]]
            for c in CONDITIONS:
                x = h[c]
                r += [x.get("train_accuracy"), x.get("train_ce"), x["dev_accuracy"], x["dev_ce"], x.get("train_s"),
                      (x["backward_update_ns"] / 1e9) if "backward_update_ns" in x else None, x.get("ms_per_batch"), x.get("images_per_s"), x["new_best"]]
            r += [h["time_ratio"], 100.0 * (h[CN]["dev_accuracy"] - h[CB]["dev_accuracy"]), h[CN]["dev_ce"] - h[CB]["dev_ce"], h["dev_disagreements"]]
            r += [h["weight_diff"][m] for m in MATS] + [h["weight_diff"]["rel_fro_all"], h["elapsed_s"]]
            rows.append(r)
        write_csv(self.dir / "history.csv", header, rows)

    def _write_benchmark_csv(self) -> None:
        if not self.bench:
            return
        rows = []
        diffs = {rc["round"]: rc["weight_difference"] for rc in self.bench["round_checks"]}
        for x in self.bench["rows"]:
            d = diffs.get(x["round"], {})
            key = f"{x['method']}_vs_{CB}" if x["method"] != CB else None
            rows.append([x["round"], x["position"], x["method"], x["implementation"], x["batches"], x["full_ms_per_batch"], x["backward_update_ms_per_batch"],
                         x["full_ns"], x["backward_update_ns"]] + [(d[key][m] if key and key in d else (0.0 if x["method"] == CB else None)) for m in MATS])
        write_csv(self.dir / "benchmark.csv", ["round", "position_in_round", "method", "implementation", "batches", "full_step_ms_per_batch",
                                               "backward_update_ms_per_batch", "full_step_ns_total", "backward_update_ns_total"]
                  + [f"round_end_maxabs_{m}_vs_BP" for m in MATS], rows)

    def _timing(self, c: str) -> dict[str, Any]:
        eps = [h[c] for h in self.history if h["epoch"] >= 1]
        ns = [x["train_ns"] for x in eps]
        tot_ns = int(sum(ns))
        batches = sum(x["batches"] for x in eps)
        n = sum(x["n"] for x in eps)
        sec = tot_ns / 1e9
        return {"epochs": len(eps), "epoch_seconds": [v / 1e9 for v in ns], "train_seconds_total": sec,
                "backward_update_seconds_total": sum(x["backward_update_ns"] for x in eps) / 1e9,
                "median_epoch_seconds": statistics.median(ns) / 1e9 if ns else None,
                "mean_ms_per_batch": tot_ns / 1e6 / batches if batches else None, "images_per_second": n / sec if sec > 0 else None, "batches": batches, "samples": n}

    def _comparison(self) -> dict[str, Any]:
        conds: dict[str, Any] = {}
        last = self.history[-1] if self.history and self.history[-1]["epoch"] >= 1 else None
        for c in CONDITIONS:
            b = self.best[c]
            conds[c] = {"implementation": f"{c} ({_V25['path']})" if c == CN else c, "selected_epoch": b["epoch"] if b else None,
                        "best_dev_accuracy": b["dev_accuracy"] if b else None, "best_dev_ce": b["dev_ce"] if b else None,
                        "last_epoch": last["epoch"] if last else None, "last_dev_accuracy": last[c]["dev_accuracy"] if last else None,
                        "last_dev_ce": last[c]["dev_ce"] if last else None, **self._timing(c)}
            if self.final:
                t = self.final["test"][c]
                conds[c].update(test_accuracy=t["accuracy"], test_ce=t["ce"], test_correct=t["n_correct"])
        tn, tb = conds[CN]["train_seconds_total"], conds[CB]["train_seconds_total"]
        ratios = [h["time_ratio"] for h in self.history if h["epoch"] >= 1 and h["time_ratio"]]
        diff: dict[str, Any] = {"time_ratio_new_over_BP": tn / tb if tb > 0 else None, "time_saving_percent": 100.0 * (1.0 - tn / tb) if tb > 0 else None,
                                "time_increase_seconds": tn - tb, "median_epoch_time_ratio": statistics.median(ratios) if ratios else None}
        if last:
            diff["last_dev_accuracy_pp"] = 100.0 * (last[CN]["dev_accuracy"] - last[CB]["dev_accuracy"])
            diff["last_epoch_weight_difference"] = last["weight_diff"]
            diff["last_epoch_dev_prediction_disagreements"] = last["dev_disagreements"]
        if self.final:
            diff["test_accuracy_pp_new_minus_BP"] = self.final["paired"]["accuracy_diff_pp_new_minus_BP"]
            diff["test_ce_new_minus_BP"] = conds[CN]["test_ce"] - conds[CB]["test_ce"]
        pre = self._all_pre_checks()
        mem_summary = None
        if self.memory:
            mem_summary = {k: {"backward_major_arrays_peak_bytes": v["backward_peak_bytes_excluding_resident"], "tracemalloc_peak_bytes": v["tracemalloc_peak_bytes"],
                               "G_bytes": v["G_total_bytes_if_present"], "edge3d_peak_bytes": v["category_peak_bytes"][CAT_EDGE3D],
                               "row_buffer_peak_bytes": v["category_peak_bytes"][CAT_ROW], "recv_peak_bytes": v["category_peak_bytes"][CAT_RECV]}
                           for k, v in self.memory["methods"].items()}
        return {
            "format": "fc_v25/comparison/1", "program": PROGRAM, "version": VERSION, "status": self.status, "status_detail": self.status_detail,
            "error": self.error, "interrupted_at": self.where, "epochs_planned": EPOCHS, "epochs_done": self.epochs_done, "v25_path": self.path_info,
            "conditions": conds, "difference": diff, "paired_test": self.final["paired"] if self.final else None,
            "short_benchmark": ({k: v for k, v in self.bench.items() if k != "rows"} if self.bench else None),
            "memory_summary": mem_summary,
            "checks_summary": {"pre_training_total": len(pre), "passed": sum(1 for c in pre if c["status"] == "통과"),
                               "failed": [c["id"] for c in pre if c["status"] == "실패"], "warnings": [c["id"] for c in pre if c["status"] in ("경고", "확인 못함")],
                               "first_step_bitwise": [c["status"] for c in self.checks["first_step"]]},
            "times_seconds": {**self.times, "program_elapsed": self.elapsed_s}, "process_peak_memory_end": process_peak_memory(),
            "units": {"train_seconds_total": "초 (순수 학습, time.perf_counter_ns)", "mean_ms_per_batch": "밀리초/배치", "images_per_second": "이미지/초",
                      "time_ratio_new_over_BP": "T_new / T_BP", "time_saving_percent": "100 × (1 − T_new/T_BP) (음수 = 새 방식이 더 오래 걸림)",
                      "memory": "바이트 (주요 배열 집계 · tracemalloc NumPy 할당 · 프로세스 최대는 서로 다른 값)"},
            "notes": ["이 컴퓨터 · 한 seed · 이 구현에서 확인한 결과다.", "행렬곱 횟수나 중간 배열 감소를 실제 속도 향상으로 간주하지 않는다.",
                      "test 는 양쪽 모델 선택을 마친 뒤 각각 한 번만 적용했다.", "두 모델은 동기화하지 않았다 — 연산 순서와 ReLU 경계 때문에 차이가 쌓일 수 있다."],
        }

    def _save_all(self) -> None:
        self.stage = "저장"
        t0 = time.perf_counter()
        comp: dict[str, Any] | None = None
        try:
            self.elapsed_s = self._elapsed()
            if self.config:
                self.config["finished"] = now_text()
                self.config["status"] = self.status
                write_json(self.dir / "config.json", self.config)
            else:
                write_json(self.dir / "config.json", {"format": "fc_v25/config/1", "program": PROGRAM, "version": VERSION, "status": self.status, "v25_path": self.path_info,
                                                      "data": {"source": self.data["source"]}, "output": {"run_dir": str(self.dir), "zip": str(self.zip_path)}})
            self._save_checks()
            if self.history:
                self._write_history_csv()
            self._write_benchmark_csv()
            if self.memory is not None:
                write_json(self.dir / "memory.json", {"format": "fc_v25/memory/1", "v25_path": self.path_info, **self.memory,
                                                      "process_peak_at_save": process_peak_memory()})
            if self.final:
                rn, rb = self.final["test"][CN], self.final["test"][CB]
                yt = self.data["y_test"]
                write_csv(self.dir / "test_predictions.csv", ["test_index", "label", "pred_V25_PN", "pred_BP", "correct_V25_PN", "correct_BP"],
                          [[i, int(yt[i]), int(rn["pred"][i]), int(rb["pred"][i]), int(rn["correct"][i]), int(rb["correct"][i])] for i in range(len(yt))])
            for c in CONDITIONS:
                if self.best[c] is not None:
                    save_weights_npz(self.dir / f"best_{c}.npz", self.best[c]["W"])
            self.times["save_s"] += time.perf_counter() - t0
            self.elapsed_s = self._elapsed()
            comp = self._comparison()
            write_json(self.dir / "comparison.json", comp)
            write_text(self.dir / "summary_ko.txt", build_summary(self, comp))
            with zipfile.ZipFile(self.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for p in sorted(self.dir.iterdir()):
                    if p.is_file():
                        z.write(p, arcname=f"{self.dir.name}/{p.name}")
            self.saved_ok = True
        except Exception as exc:                                            # noqa: BLE001
            traceback.print_exc()
            say(f"\n[저장 오류] {type(exc).__name__}: {exc} — 결과 폴더에 일부만 저장됐을 수 있다.")
        self._print_final(comp)

    def _print_final(self, comp: dict[str, Any] | None) -> None:
        say("\n" + "=" * 100)
        say(f"[결과] {self.status}")
        if comp:
            for line in completion_tables(self, comp):
                say(line)
        if not self.final and self.status_detail:
            say(f"  {self.status_detail}")
            say(f"  완료한 범위: epoch {self.epochs_done}/{EPOCHS} (끝나지 않은 실험의 test 는 하지 않았다)")
        say(f"\n  프로그램 전체 경과 {fmt_s(self.elapsed_s)}")
        say(f"  결과 폴더: {self.dir}")
        say(f"  결과 ZIP : {self.zip_path}" + ("" if self.saved_ok else " (만들지 못했다)"))


# ======================================================================
# 완료 표 · 요약 (summary_ko.txt)
# ======================================================================
def describe_source(src: dict[str, Any]) -> str:
    if src.get("kind") == "npz":
        return f"{src['path']} (npz)"
    return f"{src.get('folder')} (공식 IDX gzip 네 파일)"


def _mem_key(method: str) -> str:
    return f"V25_PN ({_V25['path']})" if method == CN else method


def completion_tables(ex: Experiment, comp: dict[str, Any]) -> list[str]:
    """완료 화면·요약 공통 표: 실행 정보 · 짧은 비교 · 본 학습 · 차이 · 정오 조합."""
    L: list[str] = []
    pre = ex._all_pre_checks()
    n_ok = sum(1 for c in pre if c["status"] == "통과")
    warn = sum(1 for c in pre if c["status"] in ("경고", "확인 못함"))
    fs = ex.checks["first_step"]
    pi = ex.path_info or {}
    L.append("")
    L.append("[실행 정보]")
    L += table(["항목", "값"], [
        ["새 방식 실행 경로", f"{pi.get('path')} — {pi.get('reason', '')}"],
        ["JIT 컴파일 시간", f"{pi['compile_s']:.2f}초 (시간 측정 제외)" if pi.get("compile_s") is not None else "해당 없음"],
        ["학습 전 검산", f"통과 {n_ok}/{len(pre)}" + (f" · 경고 {warn}" if warn else "") + (f" · 첫 실제 갱신 = 검사 4 {sum(1 for c in fs if c['status'] == '통과')}/{len(fs)}" if fs else "")],
        ["시드 · 배치 · 에포크", f"SEED {SEED} · BATCH_SIZE {BATCH_SIZE} · EPOCHS {EPOCHS} (완료 {ex.epochs_done})"],
        ["워밍업 · 짧은 비교", f"방식마다 {WARMUP_BATCHES} 배치 · {BENCH_BATCHES} 배치 × {BENCH_ROUNDS} 라운드 (순서 순환)"],
    ])
    if ex.bench:
        med = ex.bench["median"]
        mem = (ex.memory or {}).get("methods", {})
        rows = []
        for m in BENCH_METHODS:
            r = mem.get(_mem_key(m), {})
            rows.append([f"{m} ({_V25['path']})" if m == CN else m, f"{med[m]['full_ms_per_batch_median']:.4f}", f"{med[m]['backward_update_ms_per_batch_median']:.4f}",
                         f"{r.get('backward_peak_bytes_excluding_resident', 0):,}", f"{r.get('tracemalloc_peak_bytes', 0):,}",
                         f"{r.get('G_total_bytes_if_present', 0):,}", f"{r.get('category_peak_bytes', {}).get(CAT_EDGE3D, 0):,}",
                         f"{r.get('category_peak_bytes', {}).get(CAT_ROW, 0):,}"])
        L.append("")
        L.append(f"[짧은 비교 — 단기 측정] 첫 epoch 의 같은 {ex.bench['batches']} 배치 × {ex.bench['rounds']} 라운드 중앙값 (ms/배치) · 작업 배열 (바이트, 첫 배치 한 단계 역방향)")
        L += table(["방식", "전체 단계", "역방향·갱신", "주요 작업 배열 최대 (상주분 제외)", "tracemalloc NumPy 최대", "수정량 G", "간선 3 차원 임시", "행 버퍼"], rows)
        sv = ex.bench["v25_saving_vs_v24a_percent"]
        L.append(f"  v24 A 대비 새 방식 시간 절감률 (단기): 전체 단계 {sv['full_ms_per_batch_median']:+.1f}% · 역방향·갱신 {sv['backward_update_ms_per_batch_median']:+.1f}% "
                 "(음수 = 새 방식이 더 오래 걸림) · 전체 epoch 결과와 섞지 않는다")
    C = comp["conditions"]
    if any(C[c]["epochs"] for c in CONDITIONS):
        def f2(c: str, k: str, fmt: str) -> str:
            v = C[c].get(k)
            return "-" if v is None else format(v, fmt)
        L.append("")
        L.append("[본 학습] 조건마다 epoch 1 이후 검증 정확도 최고 모델 (동률이면 CE 낮은 쪽 → 먼저 도달) · test 는 선택 뒤 한 번씩")
        L += table(["항목", f"{CN} ({_V25['path']})", CB], [
            ["최고 검증 epoch", *(str(C[c]["selected_epoch"]) if C[c]["selected_epoch"] else "-" for c in CONDITIONS)],
            ["최고 검증 정확도", *(fmt_pct(C[c]["best_dev_accuracy"]) for c in CONDITIONS)],
            [f"마지막 검증 정확도 (epoch {C[CN]['last_epoch']})", *(fmt_pct(C[c]["last_dev_accuracy"]) for c in CONDITIONS)],
            ["test 정확도", *(fmt_pct(C[c].get("test_accuracy")) for c in CONDITIONS)],
            ["test CE", *(f2(c, "test_ce", ".4f") for c in CONDITIONS)],
            ["총 학습 초 (순수 학습)", *(f2(c, "train_seconds_total", ".2f") for c in CONDITIONS)],
            ["epoch 시간 중앙값 (초)", *(f2(c, "median_epoch_seconds", ".3f") for c in CONDITIONS)],
            ["평균 ms/배치", *(f2(c, "mean_ms_per_batch", ".4f") for c in CONDITIONS)],
            ["이미지/초", *(f2(c, "images_per_second", ",.0f") for c in CONDITIONS)],
        ])
    D = comp["difference"]
    drows = []
    if ex.final:
        drows.append(["test 정확도 차이 (V25_PN − BP)", fmt_pp(ex.final["paired"]["accuracy_diff_pp_new_minus_BP"])])
        drows.append(["test CE 차이 (V25_PN − BP)", fmt_signed(D.get("test_ce_new_minus_BP"), 6)])
    if D.get("time_ratio_new_over_BP") is not None:
        inc = D["time_increase_seconds"]
        drows.append(["시간 비 T_new/T_BP (총 순수 학습 초)", f"{D['time_ratio_new_over_BP']:.3f}"])
        drows.append(["epoch 별 시간 비의 중앙값", f"{D['median_epoch_time_ratio']:.3f}" if D.get("median_epoch_time_ratio") is not None else "-"])
        drows.append(["시간 절감률 100 × (1 − T_new/T_BP)", f"{D['time_saving_percent']:+.1f}%" + (" (음수 = 새 방식이 더 오래 걸림)" if D["time_saving_percent"] < 0 else "")])
        drows.append(["실제 시간 차 T_new − T_BP", f"{inc:+.2f}초 — " + ("새 방식이 더 걸렸다" if inc > 0 else ("새 방식이 덜 걸렸다" if inc < 0 else "같다"))])
    if drows:
        L.append("")
        L.append(f"[차이] 완료한 epoch {ex.epochs_done} 개 기준" + ("" if ex.final else " · test 는 하지 않았다"))
        L += table(["항목", "값"], drows)
    if ex.final:
        p = ex.final["paired"]
        L.append("")
        L.append(f"[test 정오 조합] 같은 test {p['n_test']:,} 장 · 각 조건의 선택 모델")
        L += table(["둘 다 정답", "새 방식만 정답", "BP만 정답", "둘 다 오답", "예측 불일치"],
                   [[f"{p['both_correct']:,}", f"{p['new_only_correct']:,}", f"{p['BP_only_correct']:,}", f"{p['both_wrong']:,}", f"{p['prediction_disagreements']:,}"]])
        L.append(f"  검산: 네 조합의 합 {p['sum_of_four']:,} = test 수 {p['n_test']:,} ({'맞음' if p['sum_check'] else '틀림'}) · "
                 f"100 × (새 방식만 − BP만)/{p['n_test']:,} = {p['formula_pp']:+.4f} %p = 정확도 차 {p['accuracy_diff_pp_new_minus_BP']:+.4f} %p ({'맞음' if p['formula_check'] else '틀림'})")
    L.append("  이 컴퓨터 · 한 seed · 이 구현에서 확인한 범위의 결과다. 행렬곱 횟수나 중간 배열 감소를 실제 속도 향상으로 간주하지 않는다.")
    return L


def interpretation(ex: Experiment, comp: dict[str, Any]) -> list[str]:
    L: list[str] = []
    fb = ex.first_batch
    if fb:
        lay = fb["layers"]
        keys = ("P_vs_v24", "N_vs_v24", "PmN_vs_BP_D", "W_after_vs_v24", "W_after_vs_BP", "dW_vs_v24", "dW_vs_BP")
        ok = all(lay[m][k]["allclose"] for m in MATS for k in keys)
        mx = {k: max(lay[m][k]["max_abs_diff"] for m in MATS) for k in keys}
        L.append(f"① 같은 상태 — 실제 첫 배치에서 새 방식 ({_V25['path']}) 의 은닉층 P·N 은 v24 A 와, P − N 은 BP 의 D 와, 갱신 후 W·실제 변화량은 두 기준과 "
                 + ("네 층 모두 허용 오차 (atol 1e-12 · rtol 1e-10) 안에서 같았다" if ok else "허용 오차를 넘은 항목이 있었다 (checks.json)")
                 + f" (최대 차 P·N 대 v24 {fmt_g(max(mx['P_vs_v24'], mx['N_vs_v24']))} · P−N 대 D {fmt_g(mx['PmN_vs_BP_D'])} · W 대 BP {fmt_g(mx['W_after_vs_BP'])}).")
    if ex.bench:
        sv = ex.bench["v25_saving_vs_v24a_percent"]
        med = ex.bench["median"]
        L.append(f"② 짧은 비교 (단기) — 역방향·갱신 ms/배치 중앙값은 새 방식 {med[CN]['backward_update_ms_per_batch_median']:.4f} · v24 A {med[CA24]['backward_update_ms_per_batch_median']:.4f} · "
                 f"BP {med[CB]['backward_update_ms_per_batch_median']:.4f} 이었다. v24 A 대비 새 방식의 절감률은 역방향·갱신 {sv['backward_update_ms_per_batch_median']:+.1f}%, "
                 f"전체 단계 {sv['full_ms_per_batch_median']:+.1f}% 다 (음수면 더 오래 걸림).")
    if ex.memory:
        mm = ex.memory["methods"]
        n = mm.get(_mem_key(CN), {})
        a, b = mm.get(CA24, {}), mm.get(CB, {})
        L.append(f"③ 작업 메모리 — 새 방식 ({_V25['path']}) 의 역방향에는 수정량 G (G1~G4 합 {G_TOTAL_BYTES:,} 바이트 = {G_TOTAL_BYTES / 1024:.1f} KiB) 와 간선별 3 차원 임시 배열이 "
                 f"{'없었다' if not n.get('G_items') and not n.get('edge3d_items') else '남아 있었다'}. 상주분을 뺀 주요 배열의 최대 동시 용량은 새 방식 "
                 f"{n.get('backward_peak_bytes_excluding_resident', 0):,} · v24 A {a.get('backward_peak_bytes_excluding_resident', 0):,} · BP {b.get('backward_peak_bytes_excluding_resident', 0):,} 바이트, "
                 f"tracemalloc 로 잡힌 NumPy 할당 최대는 {n.get('tracemalloc_peak_bytes', 0):,} · {a.get('tracemalloc_peak_bytes', 0):,} · {b.get('tracemalloc_peak_bytes', 0):,} 바이트다. "
                 "이 값들은 프로세스 실측 최대 메모리 (데이터 포함) 와 다르며, 잡지 못한 내부 할당이나 전체 메모리 절감률은 추정하지 않는다.")
    D = comp["difference"]
    if ex.final and D.get("time_ratio_new_over_BP") is not None:
        p = ex.final["paired"]
        hl = [h for h in ex.history if h["epoch"] >= 1][-1]
        L.append(f"④ 본 학습 — test 정확도 차 (V25_PN − BP) {fmt_pp(p['accuracy_diff_pp_new_minus_BP'])} · 예측 불일치 {p['prediction_disagreements']} 장 · 마지막 epoch 가중치 최대 차 "
                 f"{fmt_g(max(hl['weight_diff'][m] for m in MATS))}. 순수 학습 시간 비 T_new/T_BP {D['time_ratio_new_over_BP']:.3f} "
                 f"({'새 방식이 더 느렸다' if D['time_saving_percent'] < 0 else '새 방식이 더 빨랐다'}: {D['time_increase_seconds']:+.2f}초). "
                 "중간 배열이 줄어든 것과 실제 시간은 따로 보며, 이 컴퓨터 · 한 seed · 이 구현의 결과로만 말한다.")
    return L


def build_summary(ex: Experiment, comp: dict[str, Any]) -> str:
    d = ex.data
    L: list[str] = []
    L.append(f"{PROGRAM} {VERSION} — MNIST 단순 FCL (784 → 128 → 64 → 32 → 10): P·N 전달과 간선별 가중치 갱신 통합 (V25_PN) 대 표준 역전파 (BP)")
    L.append(f"상태: {ex.status}" + (f" — {ex.status_detail}" if ex.status_detail else "") + f" · 완료한 범위 epoch {ex.epochs_done}/{EPOCHS}"
             + ("" if ex.final else " · test 는 하지 않았다 (끝나지 않은 실험을 완료로 표시하지 않는다)"))
    L.append(f"결과 폴더 (절대 경로): {ex.dir}")
    L.append(f"결과 ZIP (절대 경로): {ex.zip_path}")
    split = (f" · 학습 {len(ex.train_idx):,} · 검증 {len(ex.dev_idx):,}" if hasattr(ex, "train_idx") else "")
    L.append(f"자료: {describe_source(d['source'])} · 공식 MNIST 여부: {'예' if d['standard'] else '아니오'} ({d['standard_reason']}){split} · test {len(d['y_test']):,}")
    L.append(f"설정: SEED {SEED} · EPOCHS {EPOCHS} · BATCH_SIZE {BATCH_SIZE} · EVAL_BATCH {EVAL_BATCH} · ETA_HIDDEN {ETA_HIDDEN:g} · ETA_HEAD {ETA_HEAD:g} · "
             f"WARMUP_BATCHES {WARMUP_BATCHES} · BENCH_BATCHES {BENCH_BATCHES} · BENCH_ROUNDS {BENCH_ROUNDS} · float64 · 단일 스레드"
             + (f" · 기본값과 다름: {', '.join(changed_settings())}" if changed_settings() else ""))
    env = ex.env or {}
    if env:
        L.append(f"환경: Python {env.get('python')} · NumPy {env.get('numpy')} · Numba {env.get('numba') or '없음'} · {env.get('platform')} · CPU {env.get('cpu_count')} · "
                 f"스레드 환경 {env.get('thread_env')} · 프로그램 SHA-256 {str(ex.config.get('program_sha256', ''))[:16]}")
    T = comp["times_seconds"]
    L.append(f"시간: 시작 {ex.started} · 프로그램 전체 경과 {fmt_s(T['program_elapsed'])} · 경로 선택 (JIT 컴파일 포함) {fmt_s(T['path_select_s'])} · 검산 {fmt_s(T['checks_s'])} · "
             f"메모리 계측 {fmt_s(T['memory_s'])} · 워밍업 {fmt_s(T['warmup_s'])} · 짧은 비교 {fmt_s(T['bench_s'])} · 검증 {fmt_s(T['dev_eval_s'])} · test {fmt_s(T['test_eval_s'])} · "
             f"저장 {fmt_s(T['save_s'])}")
    pm = comp.get("process_peak_memory_end") or {}
    L.append(f"프로세스 실측 최대 메모리 (데이터 포함 · 전체): {pm.get('peak_bytes'):,} 바이트 ({pm.get('method')})" if pm.get("peak_bytes") else
             f"프로세스 실측 최대 메모리: 재지 못했다 ({pm.get('error')})")
    if ex.error or ex.where:
        parts = []
        if ex.error:
            parts.append(", ".join(f"{k} = {v}" for k, v in ex.error.items() if k != "traceback"))
        if ex.where:
            parts.append(f"멈춘 위치: 조건 {ex.where.get('condition')} · epoch {ex.where.get('epoch')} · 배치 {ex.where.get('batch')}")
        L.append("[미완료 기록] " + " · ".join(parts) + (" (오류 추적은 comparison.json 의 error.traceback)" if ex.error and "traceback" in ex.error else ""))
    L += completion_tables(ex, comp)
    L.append("")
    L.append("[해석] (관측값을 풀어 쓴 것 — 미리 정한 결론이 아니다)")
    L += ["  " + x for x in interpretation(ex, comp)]
    L.append("")
    pre = ex._all_pre_checks()
    groups: dict[str, list[int]] = {}
    for c in pre:
        g = groups.setdefault(c["group"], [0, 0])
        g[0] += c["status"] == "통과"
        g[1] += 1
    L.append(f"[1. 학습 전 검산] 새 갱신 함수 = {CN} ({_V25['path']}) · 임시 가중치 복사본 · 시간 측정 제외 · 순수 Python 간선 반복문과 v24 A·BP 수식은 검산·짧은 비교에만")
    L.append(f"  통과 {sum(v[0] for v in groups.values())}/{len(pre)}: " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()))
    for c in pre:
        if c["status"] != "통과":
            L.append(f"  {c['status']}: [{c['group']}] {c['name']} — {c['detail']}"
                     + (f" · 위치 {c['at']} 계산 {c.get('value')!r} 기준 {c.get('reference')!r}" if c.get("at") is not None else ""))
    fb = ex.first_batch
    if fb:
        lay = fb["layers"]
        L.append(f"  검사 4 — 실제 첫 MNIST 배치 ({fb['batch_n']} 장 · 같은 초기값의 세 복사본) 층별 최대 절대 차 (np.allclose atol 1e-12 · rtol 1e-10)")
        L += table(["행렬", "P 대 v24", "N 대 v24", "P−N 대 BP D", "W 대 v24", "W 대 BP", "ΔW 대 v24", "ΔW 대 BP", "P·N 동시 양수 칸"],
                   [[m] + [fmt_g(lay[m][k]["max_abs_diff"]) for k in ("P_vs_v24", "N_vs_v24", "PmN_vs_BP_D", "W_after_vs_v24", "W_after_vs_BP", "dW_vs_v24", "dW_vs_BP")]
                    + [f"{lay[m]['both_positive_cells']}/{lay[m]['cells']}"] for m in reversed(MATS)])
        ref = fb["reference"]
        L.append("  첫 배치 참고값 (대조만 — 결과로 대입하지 않는다; 정수·목록은 정확히, CE 는 rtol 1e-6)" + ("" if ref["applicable"] else f" — 적용 안 됨: {ref['reason']}"))
        L += table(["항목", "실측값", "참고값", "결과"],
                   [[r["item"], (f"{r['computed']:.14f}" if isinstance(r["computed"], float) else str(r["computed"])),
                     (f"{r['reference']:.14f}" if isinstance(r["reference"], float) else str(r["reference"])), r["result"]] for r in ref["rows"]])
    for c in ex.checks["first_step"]:
        L.append(f"  실제 학습: {c['name']} — {c['status']} ({c['detail']})")
    if ex.warmup:
        L.append(f"  워밍업: {', '.join(ex.warmup['methods'])} 각각 복사본으로 {ex.warmup['batches_per_method']} 배치 ({fmt_s(ex.warmup['seconds'])}) · 실제 모델 해시 그대로 {ex.warmup['models_unchanged']}")
    L.append("")
    if ex.bench:
        L.append("[2. 짧은 비교 라운드] (benchmark.csv) — 라운드 끝 세 모델의 층별 가중치 최대 차")
        for rc in ex.bench["round_checks"]:
            L.append(f"  라운드 {rc['round']} 순서 {' → '.join(rc['order'])}: " + " · ".join(f"{k} " + "/".join(fmt_g(v[m]) for m in MATS) for k, v in rc["weight_difference"].items()))
        L.append("")
    if ex.memory:
        L.append("[3. 작업 메모리] (memory.json) — 분류별 최대 동시 용량 (바이트, 첫 배치 한 단계 역방향 · 같은 배열의 뷰는 세지 않음)")
        mm = ex.memory["methods"]
        L += table(["방식"] + [c.split(" (")[0] for c in MEM_CATS] + ["주요 배열 최대 (상주분 제외)", "tracemalloc"],
                   [[k] + [f"{v['category_peak_bytes'][c]:,}" for c in MEM_CATS] + [f"{v['backward_peak_bytes_excluding_resident']:,}", f"{v['tracemalloc_peak_bytes']:,}"]
                    for k, v in mm.items()])
        L.append(f"  v24·BP 의 G1~G4 합 = 110,912 × 8 = {G_TOTAL_BYTES:,} 바이트 = {G_TOTAL_BYTES / 1024:.1f} KiB. {ex.memory['note']}")
        L.append("")
    hist = ex.history
    if hist:
        L.append("[4. epoch 별] train 은 갱신 전 예측 (표본 가중 평균), 검증은 epoch 끝 10,000 장. 학습 초 = 순수 학습 (time.perf_counter_ns)")
        rows = []
        for h in hist:
            e = h["epoch"]
            a, b = h[CN], h[CB]
            rows.append([e, h["first"] or "-", fmt_pct(a.get("train_accuracy")), f"{a['train_ce']:.4f}" if e else "-", fmt_pct(a["dev_accuracy"]), f"{a['dev_ce']:.4f}",
                         fmt_pct(b.get("train_accuracy")), f"{b['train_ce']:.4f}" if e else "-", fmt_pct(b["dev_accuracy"]), f"{b['dev_ce']:.4f}",
                         f"{a['train_s']:.2f}" if e else "-", f"{b['train_s']:.2f}" if e else "-", f"{h['time_ratio']:.3f}" if h["time_ratio"] else "-",
                         h["dev_disagreements"], fmt_g(max(h["weight_diff"][m] for m in MATS))])
        L += table(["epoch", "먼저", "새 train", "새 train CE", "새 검증", "새 검증 CE", "BP train", "BP train CE", "BP 검증", "BP 검증 CE", "새 초", "BP 초", "시간 비",
                    "검증 예측 불일치", "가중치 최대 차"], rows)
        L.append("")
    L.append("[5. 파일] config.json · checks.json · benchmark.csv · memory.json · history.csv · comparison.json · test_predictions.csv · best_V25_PN.npz · best_BP.npz · "
             "summary_ko.txt — CSV 는 UTF-8 BOM, 나머지는 UTF-8. 원본 데이터와 배치별 신호는 넣지 않았다.")
    L.append("[주의] 이 컴퓨터 · 한 seed · 이 구현에서 확인한 범위다. v24 A안은 검산과 짧은 비교에만 썼다 (본 학습 안 함). 두 모델은 동기화하지 않았다.")
    return "\n".join(L) + "\n"


# ======================================================================
# 메뉴
# ======================================================================
def run_comparison() -> int:
    t_program = time.perf_counter_ns()
    try:
        validate_settings()
    except V25Error as exc:
        say(f"\n[설정 오류] {exc}")
        return 2
    say(f"\n[설정] SEED {SEED} · EPOCHS {EPOCHS} · BATCH_SIZE {BATCH_SIZE} · EVAL_BATCH {EVAL_BATCH} · ETA_HIDDEN {ETA_HIDDEN:g} · ETA_HEAD {ETA_HEAD:g} · "
        f"WARMUP {WARMUP_BATCHES} · BENCH {BENCH_BATCHES}×{BENCH_ROUNDS} · "
        f"float64 · 단일 스레드 · NumPy {np.__version__}")
    say("[데이터] MNIST 를 찾는다 (읽기만 한다, 내려받지 않는다)")
    try:
        data = locate_and_load(interactive=True)
    except QuitRequested:
        say("  종료한다 (결과 폴더를 만들지 않았다).")
        return 0
    except DataError as exc:
        say(f"\n[데이터 오류] {exc}\n  결과 폴더를 만들지 않았다.")
        return 1
    except KeyboardInterrupt:
        say("\n[중단] 데이터 준비 중 Ctrl+C — 결과 폴더를 만들지 않았다.")
        return 130
    say(f"  {describe_source(data['source'])} · train {len(data['y_train']):,} · test {len(data['y_test']):,} · 공식 MNIST 여부: "
        f"{'예' if data['standard'] else '아니오'} ({data['standard_reason']})")
    try:
        ex = Experiment(data, t_program)
    except OSError as exc:
        say(f"\n[저장 위치 오류] {script_dir() / 'runs_v25'} 에 결과 폴더를 만들 수 없다 ({exc}). .py 를 쓰기 가능한 폴더로 옮겨 다시 실행한다.")
        return 1
    try:
        return ex.run()
    except KeyboardInterrupt:
        say("\n[중단] 저장 중 Ctrl+C — 결과 폴더에 일부만 남았을 수 있다.")
        return 130


def interactive_menu() -> int:
    say(f"\n{PROGRAM} {VERSION} — MNIST 단순 FCL (784 → 128 → 64 → 32 → 10)")
    say("  1. P·N 전달과 가중치 갱신 통합 방식 대 표준 BP 비교 실행")
    say("  0. 종료")
    while True:
        try:
            c = input("선택 (Enter = 1): ").strip()
        except EOFError:
            return 0
        except KeyboardInterrupt:
            say("")
            return 130
        if c in ("", "1"):
            return run_comparison()
        if c == "0":
            return 0
        say("  1 또는 0 을 입력한다 (Enter = 1).")


def main() -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(errors="replace")                           # type: ignore[union-attr]
    if sys.version_info < (3, 9):
        say("Python 3.9 이상이 필요하다.")
        return 2
    if np is None:
        say(f"NumPy 가 없다 — 자동으로 설치하지 않는다.\n  {_NUMPY_ERROR}\n  현재 인터프리터 ({sys.executable}) 에 설치: \"{sys.executable}\" -m pip install numpy\n"
            f"  (간선 단위 JIT 까지 쓰려면: \"{sys.executable}\" -m pip install numpy numba)")
        return 2
    return interactive_menu()


if __name__ == "__main__":
    sys.exit(main())
