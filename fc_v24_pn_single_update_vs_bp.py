#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fc_v24_pn_single_update_vs_bp.py (버전 24.0.0)

MNIST 단순 완전연결망 (784 → ReLU 128 → ReLU 64 → ReLU 32 → 출력 10 → softmax, 편향 없음) 을 두 방식으로 각각 처음부터 학습해
정확도·교차엔트로피와 실제 학습 시간을 비교한다.
  A_PN  출력에서 한 번 나눈 양수·음수 교정 P, N 을 끝까지 따로 전파한다 (v23 A안과 같은 간선별 블록 전달).
        각 층의 가중치 수정량을 구할 때만 임시 P − N 으로 행렬곱을 한 번 한다: G_l = ((P − N)ᵀ·H_(l−1))/b.
  BP    표준 전역 역전파: 부호 있는 교정 D 하나를 가중치로 전달한다: G_l = (Dᵀ·H_(l−1))/b, D_prev = (D·W_l)⊙M_(l−1).
순방향 · 손실 · 갱신 (W_l += η_l·G_l) · 평가 · 학습 순서는 두 조건이 같은 함수다. 역방향 함수만 따로다.

[필요] Python 3.9 이상 · NumPy (자동으로 설치하지 않는다: pip install numpy)
[실행] PyCharm 에서 인자 없이 Run → 메뉴 1 (또는 Enter). 그 뒤에는 묻지 않고
       데이터 준비 → 수식 검산 → 두 조건 학습·검증 → 최종 test → 비교표·ZIP 저장까지 진행한다.
       epoch 수는 아래 EPOCHS 하나만 바꾼다 (기본 10; 100 에포크 실험은 100). 결과: 이 .py 옆 runs_v24\\run_<날짜_시각>\\ 와 같은 이름의 ZIP.
[MNIST] 읽기만 한다 (내려받지 않는다). .py 옆 data\\mnist → C:\\Users\\ginok\\PyCharmMiscProject\\data\\mnist 의 mnist_uint8.npz,
       없으면 그 두 폴더와 C:\\Users\\ginok\\PyCharmMiscProject\\mnist_cach\\MNIST\\raw 의 공식 IDX gzip 네 파일.
       모두 없을 때만 폴더를 한 번 묻는다. 임의 생성 자료로 대신 학습하지 않는다.
[계산] CPU float64 · BLAS 1 스레드 · 표본은 행, 뉴런은 열, W_l[j, i] = 직전 층 i → 현재 층 j
   순방향  H0 = X, Z_l = H_(l−1)·W_lᵀ, M_l = (Z_l > 0), H_l = max(Z_l, 0) (l = 1, 2, 3), logits = H3·W4ᵀ,
           t = logits − max, u = exp(t), s = Σu, p = u/s, CE = mean(log s − t_y), D4 = onehot(y) − p
   A_PN    P = max(D4, 0), N = max(−D4, 0) (출력에서 한 번). l = 4, 3, 2, 1: (가) G_l = ((P − N)ᵀ·H_(l−1))/b
           (나) l > 1: 보내는 뉴런 j 를 TRANSFER_BLOCK 씩 묶어 cp = P·W, cn = −N·W (간선별) →
           P_prev = (Σ max(cp,0) + Σ max(cn,0))⊙M, N_prev = (Σ max(−cp,0) + Σ max(−cn,0))⊙M (행렬곱 없음)
   BP      l = 4, 3, 2, 1: G_l = (Dᵀ·H_(l−1))/b; l > 1: D_prev = (D·W_l)⊙M_(l−1)
   갱신    모든 G_l 을 갱신 전 W 로 구한 뒤 W_l += η_l·G_l (η_hidden: W1~W3, η_head: W4)
   초기값  W_l[j] = (2·비트 − 1)/√n_in (비트 = PCG64(SeedSequence([SEED, 19, l, j]))), W4 = default_rng([SEED, 9090, 32]) 정규 × 0.01/√32
   자료    공식 train 60,000 → 학습 50,000 · 검증 10,000 (클래스 비례, default_rng([SEED, 107])) · epoch e 순서 default_rng([SEED, 1010, e, 11])
[검산 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것]
  한 것 (Linux 컨테이너 · CPU 4 코어 · Python 3.13 · NumPy 2.5 · BLAS 1 스레드):
   · 매 실행 학습 전 합성 검산 20 항목 통과: 사례 1 (P = N = [[0.5]] → 두 채널 모두 [[1, 1.5]]) · 사례 2 와 둘째 열 M = False · 간선별 반복문 대조 ·
     두 항등식 · 소스 구조 (전달에 @·dot·matmul·einsum·BP 함수 없음, A_PN 역방향의 @ 는 한 곳, BP 는 P·N 을 만들지 않음) ·
     실제 실행된 @ 수 (A_PN 8 · BP 11, @ 를 세는 배열로) · 작은 무작위 망 전체 5 · 중앙 차분 기울기 2 · 갱신식·상태 독립 3.
     일부러 틀린 함수 8 가지 (cp·cn 을 먼저 더함 · 전달 마스크 누락 · 전달에 행렬곱 · 차이를 다시 나눠 전파 · 두 행렬곱 · 원본 P −= N ·
     BP 마스크 누락 · 갱신 클리핑) 는 각각 1~7 항목에서 실패로 잡혔다.
   · 합성 숫자 자료 (공식 MNIST 형식 IDX gzip · npz, 60,000 / 10,000 장 — 공식 MNIST 아님) 로 인자 없이 메뉴 → 끝까지:
     기본 EPOCHS 10 (Enter) 약 87 초 · 학습 전 검산 55/55 (첫 실제 배치 18 포함) · epoch 1 첫 실제 갱신 = 검산 갱신 (비트 단위) ·
     결과 파일 8 개 · CSV BOM · 폴더 밖 같은 이름 ZIP · 같은 입력으로 두 번 실행한 선택 모델이 비트 단위로 같음.
     이 CPU 에서 A_PN 약 1.9~2.9 ms/배치 · BP 약 0.51~0.60 ms/배치 (시간 비 약 3.7~4.2). 합성 자료에서 두 모델의 검증·test 예측은 모두 같았다.
   · 오류 경로: 메뉴 잘못된 입력 · 데이터 없음 → Enter 종료 · 0~1 로 나눈 npz → 한국어 안내 · 검산 실패 (전달 마스크를 뺀 사본) → 층·항목·차이 저장 뒤
     학습 없이 종료 · 비유한 값 (ETA_HEAD = 1e300 사본) · Ctrl+C → 완료한 범위와 멈춘 위치 기록, test 없이 저장 · 참고값 불일치는 경고만
     (자료를 표준으로 가정한 시험).
  하지 못한 것: 공식 MNIST 로 실행 (이 환경에 없고 내려받지 않았다) — 요청서 첫 배치 참고값 대조는 사용자 PC 에서 처음 실행된다.
     분할·셔플·초기값·순방향은 v22·v23 과 같은 규칙이고, A_PN·BP 의 첫 갱신은 v22 의 PN·BP 첫 갱신과 수학적으로 같다 (참고값도 같은 수).
     Windows·PyCharm 화면은 직접 보지 못했다.
"""
from __future__ import annotations

# ======================================================================
# 기본 설정 — 100 에포크 실험은 EPOCHS 만 바꾼다
# ======================================================================
SEED = 20251011
EPOCHS = 10              # 두 조건 공통. 100에포크 실험 시 이 값만 100으로 변경
BATCH_SIZE = 16
EVAL_BATCH = 256
ETA_HIDDEN = 0.001       # W1~W3
ETA_HEAD = 0.01          # W4
TRANSFER_BLOCK = 8       # v23 A안과 같은 전파 블록 크기

import os

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
for _key in THREAD_ENV:                    # NumPy 를 불러오기 전에 BLAS 스레드를 1 로 고정한다 (두 조건이 같은 BLAS 설정)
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
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import numpy as np
except ImportError as _exc:                # main() 에서 설치 방법을 안내한다 (자동으로 설치하지 않는다)
    np = None  # type: ignore[assignment]
    _NUMPY_ERROR = str(_exc)
else:
    _NUMPY_ERROR = ""

VERSION = "24.0.0"
PROGRAM = "fc_v24_pn_single_update_vs_bp"
DIMS = (784, 128, 64, 32, 10)                 # 픽셀 → 은닉 1·2·3 → 숫자 출력
MATS = ("W1", "W2", "W3", "W4")               # W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32]
CONDITIONS = ("A_PN", "BP")
CA, CB = CONDITIONS
N_TRAIN_ALL, N_TEST, N_DEV = 60000, 10000, 10000
ATOL, RTOL = 1e-12, 1e-10                     # 같은 상태 수식 비교 (float64 np.allclose)
REF_ATOL, REF_RTOL = 1e-12, 1e-6              # 반올림된 참고값 대조
WARMUP_BATCHES = 20                           # 두 조건이 같은 횟수만큼 복사본으로 워밍업 (시간 집계 제외)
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
# 요청서의 첫 배치 참고값 (원본 순서가 같은 로컬 MNIST · 기본 설정). 합격 기준이 아니다 — 차이는 경고로 남긴다.
FIRST_BATCH_REF: dict[str, Any] = {
    "first5_train_indices": [12157, 5407, 29337, 58992, 2150],
    "correct": 2,
    "ce": 2.30258028901294,
    "dW_fro": {"W1": 9.643577373023e-06, "W2": 4.207185726642e-06, "W3": 2.997602994664e-06, "W4": 1.754189719068e-03},
}


# ======================================================================
# 공통 도구
# ======================================================================
class V24Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류."""


class DataError(V24Error):
    """입력 자료를 찾지 못했거나 형식이 맞지 않는다."""


class CheckFailed(V24Error):
    """학습 전 수식 검산 실패 — 실패 항목을 저장하고 학습하지 않는다."""


class NonFinite(V24Error):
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
    for name, v in (("EPOCHS", EPOCHS), ("BATCH_SIZE", BATCH_SIZE), ("EVAL_BATCH", EVAL_BATCH), ("TRANSFER_BLOCK", TRANSFER_BLOCK)):
        if not (is_int(v) and v >= 1):
            errs.append(f"{name} = {v!r} (1 이상의 정수)")
    for name, v in (("ETA_HIDDEN", ETA_HIDDEN), ("ETA_HEAD", ETA_HEAD)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            errs.append(f"{name} = {v!r} (0 이상의 유한한 수)")
    if errs:
        raise V24Error("파일 맨 위 설정 값이 올바르지 않다: " + "; ".join(errs))


def changed_settings() -> list[str]:
    cur = {"SEED": SEED, "BATCH_SIZE": BATCH_SIZE, "ETA_HIDDEN": ETA_HIDDEN, "ETA_HEAD": ETA_HEAD}
    return [f"{k} = {cur[k]!r} (기본 {v!r})" for k, v in DEFAULT_SETTINGS.items() if cur[k] != v]


# ======================================================================
# MNIST 원본 읽기 (읽기 전용 · 내려받지 않는다)
# ======================================================================
def npz_candidates() -> list[Path]:
    return [script_dir() / "data" / "mnist" / NPZ_NAME, Path(DEFAULT_MNIST_DIR) / NPZ_NAME]


def idx_dir_candidates() -> list[Path]:
    return [script_dir() / "data" / "mnist", Path(DEFAULT_MNIST_DIR), Path(DEFAULT_IDX_DIR)]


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
# 분할 · 순서 · 초기값 (v22·v23 과 같은 규칙)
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
# 핵심 계산 — 순방향·손실·갱신·평가는 공통, 역방향은 A_PN·BP 독립 함수
# ======================================================================
def forward(Ws: Sequence[np.ndarray], X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """H0 = X · Z_l = H_(l−1) @ W_l.T · M_l = (Z_l > 0) · H_l = max(Z_l, 0) (l = 1, 2, 3) · logits = H3 @ W4.T (출력에 ReLU 없음).
    돌려주는 값: Hs = [H0, H1, H2, H3], Ms = [M1, M2, M3], logits. 현재 배치 동안만 쓴다."""
    Hs = [X]
    Ms: list[np.ndarray] = []
    h = X
    for li in range(3):
        z = h @ Ws[li].T
        Ms.append(z > 0)
        h = np.maximum(z, 0.0)
        Hs.append(h)
    return Hs, Ms, h @ Ws[3].T


def loss_and_delta(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """t = logits − max · u = exp(t) · s = Σu · p = u/s · CE = mean(log s − t_y) · D4 = onehot(y) − p (손실을 줄이는 방향).
    맞힌 표본과 모든 출력 노드를 포함한다."""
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


def pn_transfer(P: np.ndarray, N: np.ndarray, W: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A_PN (나) 층간 전달 — 원래의 P 와 N 을 가중치에 따라 독립 전달한다 (v23 A안과 같은 블록 연산, 행렬곱 없음).
    P, N: [b, J] (보내는 뉴런 J) · W: [J, I] · M: [b, I] (직전 은닉층 마스크). 축 [표본, 보내는 j, 받는 i] 에서
    cp = P·W, cn = −N·W (간선별) → 양은 P 쪽, 음은 그 크기를 N 쪽으로 더한다. 음수 가중치는 방향을 뒤집고 0 가중치는 보내지 않는다.
    cp 와 cn 을 먼저 더하지 않는다. 실제 발화 크기는 곱하지 않고 활성 여부 M 만 곱한다. P = N > 0 이어도 두 채널을 그대로 보낸다."""
    b, J = P.shape
    I = W.shape[1]
    pp, pn, npart, nn = [np.zeros((b, I), dtype=np.float64) for _ in range(4)]
    for start in range(0, J, TRANSFER_BLOCK):
        stop = start + TRANSFER_BLOCK
        w = W[None, start:stop, :]
        cp = P[:, start:stop, None] * w
        cn = -N[:, start:stop, None] * w
        pp += np.maximum(cp, 0.0).sum(axis=1)
        pn += np.maximum(cn, 0.0).sum(axis=1)
        npart += np.maximum(-cp, 0.0).sum(axis=1)
        nn += np.maximum(-cn, 0.0).sum(axis=1)
    P_prev = (pp + pn) * M
    N_prev = (npart + nn) * M
    return P_prev, N_prev


def a_pn_backward(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], Ms: Sequence[np.ndarray], D4: np.ndarray,
                  cap: dict[str, Any] | None = None) -> list[np.ndarray]:
    """A_PN 역방향: 출력에서 한 번만 P = max(D4, 0), N = max(−D4, 0) 로 나눈다. l = 4, 3, 2, 1 마다
    (가) G_l = ((P − N)ᵀ·H_(l−1))/b — P − N 은 이 행렬곱 한 번을 위한 임시 배열이다 (P·N 원본을 바꾸지 않고, 전파에 쓰지 않는다).
    (나) l > 1 이면 원래의 P·N 을 갱신 전 W_l 로 독립 전달한다 (pn_transfer). 픽셀로는 보내지 않는다.
    cap 이 있으면 층별 P·N 을 담는다 (검산 전용 — 추가 계산 없음)."""
    P = np.maximum(D4, 0.0)
    N = np.maximum(-D4, 0.0)
    Gs: list[np.ndarray] = [None, None, None, None]  # type: ignore[list-item]
    for li in (3, 2, 1, 0):
        if cap is not None:
            cap[f"P{li + 1}"], cap[f"N{li + 1}"] = P, N
        Gs[li] = ((P - N).T @ Hs[li]) / Hs[li].shape[0]
        if li > 0:
            P, N = pn_transfer(P, N, Ws[li], Ms[li - 1])
    return Gs


def bp_backward(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], Ms: Sequence[np.ndarray], D4: np.ndarray,
                cap: dict[str, Any] | None = None) -> list[np.ndarray]:
    """BP 역방향 (표준 전역 역전파): D = D4 에서 l = 4, 3, 2, 1 마다 G_l = (Dᵀ·H_(l−1))/b, l > 1 이면 D = (D·W_l)⊙M_(l−1).
    D4 = onehot − p 이므로 softmax 미분·부호 반전을 다시 하지 않는다. P·N 을 만들지 않는다."""
    D = D4
    Gs: list[np.ndarray] = [None, None, None, None]  # type: ignore[list-item]
    for li in (3, 2, 1, 0):
        if cap is not None:
            cap[f"D{li + 1}"] = D
        Gs[li] = (D.T @ Hs[li]) / Hs[li].shape[0]
        if li > 0:
            D = (D @ Ws[li]) * Ms[li - 1]
    return Gs


BACKWARD: dict[str, Callable[..., list[np.ndarray]]] = {CA: a_pn_backward, CB: bp_backward}


def eta_of(li: int) -> float:
    return ETA_HEAD if li == 3 else ETA_HIDDEN


def update_matrix(W: np.ndarray, G: np.ndarray, eta: float) -> None:
    """W ← W + η·G (제자리). 부호 고정·클리핑·감쇠·0 고정·가지치기 없음 — 0 을 지나 부호가 바뀔 수 있다."""
    W += eta * G


def apply_update(Ws: Sequence[np.ndarray], Gs: Sequence[np.ndarray]) -> None:
    """모든 G_l 이 준비된 뒤 같은 규칙으로 W_l += η_l·G_l (두 조건 공통)."""
    for li in range(4):
        update_matrix(Ws[li], Gs[li], eta_of(li))


def train_step(Ws: list[np.ndarray], X: np.ndarray, y: np.ndarray, backward: Callable[..., list[np.ndarray]]) -> tuple[float, np.ndarray]:
    """학습 한 배치 = 순방향 → CE·D4 → 역방향 (조건별: 채널 분리·전파·수정량) → W1~W4 갱신. 이 구간만 순수 학습 시간으로 잰다."""
    Hs, Ms, logits = forward(Ws, X)
    ce, D4 = loss_and_delta(logits, y)
    Gs = backward(Ws, Hs, Ms, D4)
    apply_update(Ws, Gs)
    return ce, logits


def evaluate(Ws: Sequence[np.ndarray], X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """평가 (갱신 없음): EVAL_BATCH 씩 순방향 → 평균 CE (안정적인 log-softmax) · 정확도 · 예측."""
    n = int(len(y))
    pred = np.empty(n, dtype=np.int64)
    ce_sum = 0.0
    for s in range(0, n, EVAL_BATCH):
        yb = y[s:s + EVAL_BATCH]
        _, _, logits = forward(Ws, X[s:s + EVAL_BATCH])
        t = logits - logits.max(axis=1, keepdims=True)
        ce_sum += float(np.sum(np.log(np.exp(t).sum(axis=1)) - t[np.arange(len(yb)), yb]))
        pred[s:s + len(yb)] = logits.argmax(axis=1)
    correct = pred == y
    k = int(np.count_nonzero(correct))
    return {"accuracy": k / n, "ce": ce_sum / n, "n_correct": k, "pred": pred, "correct": correct}


def model_difference(A: Sequence[np.ndarray], B: Sequence[np.ndarray]) -> dict[str, Any]:
    """두 모델의 실제 가중치 차이: 층별 max|W_A − W_BP| 와 전체 상대 차 ‖W_A − W_BP‖_F/‖W_BP‖_F."""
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
    """검증 정답 수가 많은 쪽 → 같으면 검증 CE 가 낮은 쪽 → 다시 같으면 더 이른 쪽 (바꾸지 않음)."""
    if best is None:
        return True
    if correct != best["dev_correct"]:
        return correct > best["dev_correct"]
    return ce < best["dev_ce"]


def op_counts() -> dict[str, Any]:
    """모델 구조로 센 이론값: 한 미니배치의 명시적 행렬곱 (@) 호출 수와 표본 한 장당 주요 곱셈 수. 총 연산량·FLOPs 가 아니다."""
    L = len(DIMS) - 1
    edges = [DIMS[i] * DIMS[i + 1] for i in range(L)]
    E, Ep = sum(edges), sum(edges[1:])                  # 전체 간선 110,912 · 이전 층으로 전달하는 간선 (W2~W4) 10,560
    calls = {CA: {"forward": L, "synapse_update": L, "transfer": 0}, CB: {"forward": L, "synapse_update": L, "transfer": L - 1},
             "v23_A_two_matmul (학습하지 않음, 참고)": {"forward": L, "synapse_update": 2 * L, "transfer": 0}}
    for v in calls.values():
        v["total"] = v["forward"] + v["synapse_update"] + v["transfer"]
    mults = {CA: {"inside_matmul": 2 * E, "separate_edge": 2 * Ep}, CB: {"inside_matmul": 2 * E + Ep, "separate_edge": 0}}
    for v in mults.values():
        v["total"] = v["inside_matmul"] + v["separate_edge"]
    return {"matmul_calls_per_batch": calls, "multiplications_per_sample": mults,
            "separate_edge_detail": f"A_PN 의 별도 간선 곱셈 = 2 × ({' + '.join(f'{e:,}' for e in edges[1:])}) = {2 * Ep:,} (W2·W3·W4 의 간선마다 cp = P·W, cn = −N·W)",
            "units": "호출 수 = 한 미니배치에서 실행되는 @ 의 수 · 곱셈 수 = 표본 한 장당 곱셈 수 (배치 크기와 무관)",
            "note": "마스크·부호 처리·덧셈·평균·학습률·메모리 접근 등을 모두 포함한 총 연산량이나 FLOPs 가 아니다. "
                    "A_PN 은 v23 A안의 명시적 @ 12 회를 8 회로 줄이지만, v23 A안은 이번에 학습하지 않으므로 그 대비 실측 속도 향상률은 주장하지 않는다."}


# ======================================================================
# 학습 전 짧은 검산 (반복문 참조 · 두 행렬곱 수식 · 기준 역전파 식은 검산에만 쓴다)
# ======================================================================
def compare_arrays(a: Any, b: Any, atol: float = ATOL, rtol: float = RTOL) -> dict[str, Any]:
    """np.allclose(a, b, atol, rtol) (b 가 기준) 와 최대 절대 차이. 차이가 가장 큰 위치와 두 값을 남긴다."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return {"allclose": False, "max_abs_diff": None, "shapes": [list(a.shape), list(b.shape)]}
    if a.size == 0:
        return {"allclose": True, "max_abs_diff": 0.0}
    diff = np.abs(a - b)
    finite = np.isfinite(diff)
    md = float(diff.max()) if finite.all() else math.inf
    out: dict[str, Any] = {"allclose": bool(np.allclose(a, b, atol=atol, rtol=rtol)), "max_abs_diff": md,
                           "bitwise_equal": bool(np.array_equal(a, b))}
    if md > 0:
        k = int(np.flatnonzero(~finite)[0]) if not finite.all() else int(diff.argmax())
        loc = np.unravel_index(k, diff.shape)
        out.update(at=[int(v) for v in loc], value=float(a[loc]), reference=float(b[loc]))
    return out


def _loop_pn_transfer(P: np.ndarray, N: np.ndarray, W: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A_PN 전달의 간선별 반복문 참조 (검산 전용): 간선 (j → i) 마다 P[j]·W[j,i] 와 −N[j]·W[j,i] 를 부호대로 나눠 더한다."""
    b, J = P.shape
    I = W.shape[1]
    Pp, Nq = np.zeros((b, I)), np.zeros((b, I))
    for s in range(b):
        for i in range(I):
            if not M[s, i]:
                continue
            sp = sn = 0.0
            for j in range(J):
                w = float(W[j, i])
                for sig in (P[s, j] * w, -N[s, j] * w):
                    if sig > 0.0:
                        sp += sig
                    elif sig < 0.0:
                        sn += -sig
            Pp[s, i], Nq[s, i] = sp, sn
    return Pp, Nq


FORBIDDEN_CALLS = {"dot", "matmul", "einsum", "tensordot", "inner", "vdot", "outer", "kron"}


def _source_facts(fn: Callable[..., Any]) -> dict[str, Any]:
    """함수 소스의 문법 트리 (주석·문자열 제외) 에서 @ 위치 수 · 호출한 이름을 센다."""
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


class _MatmulCounter(np.ndarray if np is not None else object):  # type: ignore[misc]
    """검산 전용: 실행된 @ 를 세는 배열 (본 학습에서는 쓰지 않는다)."""
    calls = 0

    def __matmul__(self, other: Any) -> Any:
        _MatmulCounter.calls += 1
        return np.matmul(np.asarray(self), np.asarray(other)).view(_MatmulCounter)

    def __rmatmul__(self, other: Any) -> Any:
        _MatmulCounter.calls += 1
        return np.matmul(np.asarray(other), np.asarray(self)).view(_MatmulCounter)


def count_matmul_calls(backward: Callable[..., list[np.ndarray]]) -> int:
    """작은 망에서 실제 train_step 한 번 (순방향 → 역방향 → 갱신) 에 실행된 @ 수를 센다."""
    rng = np.random.default_rng([SEED, 2409])
    dims = (9, 7, 6, 5, 4)
    Ws = [rng.standard_normal((dims[l + 1], dims[l])).view(_MatmulCounter) for l in range(4)]
    X = rng.uniform(0.0, 1.0, (3, dims[0])).view(_MatmulCounter)
    y = rng.integers(0, dims[-1], 3)
    _MatmulCounter.calls = 0
    train_step(Ws, X, y, backward)
    return int(_MatmulCounter.calls)


def synthetic_checks() -> list[dict[str, Any]]:
    """합성 예제로 본 학습의 실제 함수 (pn_transfer · a_pn_backward · bp_backward · forward · loss_and_delta · apply_update · train_step) 를 검사한다."""
    out: list[dict[str, Any]] = []

    def add(cid: str, group: str, name: str, ok: Any, detail: str, enforce: bool = True, **extra: Any) -> None:
        status = "통과" if ok is True else ("확인 못함" if ok is None else ("실패" if enforce else "경고"))
        out.append({"id": cid, "group": group, "name": name, "status": status, "detail": detail, **extra})

    def both(cid: str, group: str, name: str, got: tuple[np.ndarray, np.ndarray], exp_p: Any, exp_n: Any, extra_ok: bool = True, note: str = "") -> None:
        rp, rn = compare_arrays(got[0], exp_p), compare_arrays(got[1], exp_n)
        add(cid, group, name, bool(rp["allclose"] and rn["allclose"] and extra_ok),
            f"P_prev {got[0].tolist()} · N_prev {got[1].tolist()} (최대 차 P {fmt_g(rp['max_abs_diff'])} · N {fmt_g(rn['max_abs_diff'])}){note}",
            max_abs_diff=max(rp["max_abs_diff"] or 0.0, rn["max_abs_diff"] or 0.0))

    def c1() -> None:
        g = "합성 예제 (실제 전달 함수)"
        P, N = np.array([[0.5]]), np.array([[0.5]])
        got = pn_transfer(P, N, np.array([[-2.0, 3.0]]), np.array([[True, True]]))
        alive = bool((got[0] > 0).all() and (got[1] > 0).all())
        both("case1", g, "사례 1: P = N = [[0.5]], W = [[−2, 3]] → P_prev = N_prev = [[1, 1.5]] (P − N = 0 이어도 두 채널이 살아 있다)",
             got, [[1.0, 1.5]], [[1.0, 1.5]], alive, f" · P − N = {(P - N).tolist()} · 두 채널 모두 양수 {alive}")
        P, N, W = np.array([[0.6, 0.0]]), np.array([[0.0, 0.6]]), np.array([[0.8, 0.3], [0.2, -0.4]])
        got = pn_transfer(P, N, W, np.array([[True, True]]))
        both("case2", g, "사례 2: P = [[0.6, 0]], N = [[0, 0.6]], W = [[0.8, 0.3], [0.2, −0.4]] → P_prev = [[0.48, 0.42]], N_prev = [[0.12, 0]]",
             got, [[0.48, 0.42]], [[0.12, 0.0]])
        off = pn_transfer(P, N, W, np.array([[True, False]]))
        ok = bool(off[0][0, 1] == 0.0 and off[1][0, 1] == 0.0 and off[0][0, 0] == got[0][0, 0] and off[1][0, 0] == got[1][0, 0])
        add("case2_mask", g, "사례 2 의 둘째 열 M 을 False 로 → 두 채널의 둘째 값이 모두 0 (첫째 값은 그대로)", ok,
            f"P_prev {off[0].tolist()} · N_prev {off[1].tolist()}")

    def c2() -> None:
        g = "전달 함수 반복문 대조 · 항등식"
        rng = np.random.default_rng([SEED, 2402])                          # 검산 전용 난수 (학습 순서·초기값과 무관)
        b, J, I = 3, 13, 7                                                  # J = 13: 블록의 나머지도 검사
        W = np.where(rng.uniform(size=(J, I)) < 0.5, -1.0, 1.0) * rng.uniform(0.1, 1.0, (J, I))
        W[rng.uniform(size=(J, I)) < 0.15] = 0.0
        P = rng.uniform(0, 1, (b, J)) * (rng.uniform(size=(b, J)) < 0.7)
        N = rng.uniform(0, 1, (b, J)) * (rng.uniform(size=(b, J)) < 0.7)
        P[1, 2] = N[1, 2] = 0.3                                             # P = N > 0 인 칸
        M = rng.uniform(size=(b, I)) < 0.7
        M[0, 0], M[2, 6] = False, True
        got, ref = pn_transfer(P, N, W, M), _loop_pn_transfer(P, N, W, M)
        rp, rn = compare_arrays(got[0], ref[0]), compare_arrays(got[1], ref[1])
        add("loop", g, "양·음·0 간선, 비활성 수신, P = N > 0 칸이 섞인 3 표본 = 간선별 반복문 (P·N 각각)", rp["allclose"] and rn["allclose"],
            f"최대 차 P {fmt_g(rp['max_abs_diff'])} · N {fmt_g(rn['max_abs_diff'])}", max_abs_diff=max(rp["max_abs_diff"], rn["max_abs_diff"]))
        r = compare_arrays(got[0] - got[1], ((P - N) @ W) * M)
        add("identity_transfer", g, "P_prev − N_prev = ((P − N) @ W) * M (학습 경로 밖 검산)", r["allclose"], f"최대 차 {fmt_g(r['max_abs_diff'])}", **r)
        H = rng.uniform(0, 1, (b, 5)) * (rng.uniform(size=(b, 5)) < 0.7)
        Pq, Nq = rng.uniform(0, 1, (b, 4)), rng.uniform(0, 1, (b, 4))
        r = compare_arrays(((Pq - Nq).T @ H) / b, (Pq.T @ H) / b - (Nq.T @ H) / b)
        add("identity_update", g, "((P − N).T @ H)/b = (P.T @ H)/b − (N.T @ H)/b (학습 경로 밖 검산)", r["allclose"], f"최대 차 {fmt_g(r['max_abs_diff'])}", **r)

    def c3() -> None:
        g = "소스 구조 (주석·문자열 제외)"
        ft, fa, fb = _source_facts(pn_transfer), _source_facts(a_pn_backward), _source_facts(bp_backward)
        if not (ft["available"] and fa["available"] and fb["available"]):
            add("src", g, "전달·역방향 함수 소스 검사", None, f"소스를 읽지 못했다: {ft} · {fa} · {fb}")
            return
        bad_t = [c for c in ft["calls"] if c in FORBIDDEN_CALLS or c.startswith("bp_") or c == "a_pn_backward"]
        add("src_transfer", g, "A_PN 층간 전달에 @ · dot · matmul · einsum · BP 함수가 없다", ft["matmul_sites"] == 0 and not bad_t,
            f"@ 위치 {ft['matmul_sites']} · 금지 호출 {bad_t or '없음'}")
        add("src_a_pn", g, "A_PN 역방향의 @ 는 시냅스 수정량 한 곳뿐이고 BP 함수를 부르지 않는다 (Gp·Gn 을 따로 계산하지 않음)",
            fa["matmul_sites"] == 1 and "bp_backward" not in fa["calls"] and "pn_transfer" in fa["calls"],
            f"@ 위치 {fa['matmul_sites']} · 호출 {fa['calls']}")
        add("src_bp", g, "BP 역방향은 P·N 을 만들지 않고 A_PN 함수를 부르지 않는다", "maximum" not in fb["calls"] and "pn_transfer" not in fb["calls"]
            and "a_pn_backward" not in fb["calls"], f"@ 위치 {fb['matmul_sites']} · 호출 {fb['calls']}")
        try:
            na, nb = count_matmul_calls(a_pn_backward), count_matmul_calls(bp_backward)
            cm = op_counts()["matmul_calls_per_batch"]
            add("matmul_count", g, f"한 배치에서 실행된 @ 수 = 구조로 센 값 (A_PN {cm[CA]['total']} · BP {cm[CB]['total']})",
                na == cm[CA]["total"] and nb == cm[CB]["total"], f"실측 A_PN {na} · BP {nb} (작은 망 train_step 한 번, @ 를 세는 배열로)", enforce=False)
        except Exception as exc:                                            # noqa: BLE001 — 세지 못해도 학습은 막지 않는다
            add("matmul_count", g, "한 배치에서 실행된 @ 수", None, f"세지 못했다: {type(exc).__name__}: {exc}")

    def tiny_net(seed: int, B: int) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        rng = np.random.default_rng([SEED, 2403, seed])
        dims = (9, 7, 6, 5, 4)
        Ws = []
        for l in range(4):
            W = rng.standard_normal((dims[l + 1], dims[l])) * 0.8
            W[rng.uniform(size=W.shape) < 0.15] = 0.0
            Ws.append(W)
        X = rng.uniform(0.0, 1.0, (B, dims[0])) * (rng.uniform(size=(B, dims[0])) < 0.8)
        return Ws, X, rng.integers(0, dims[-1], B)

    def c4() -> None:
        g = "작은 무작위 망 전체 (두 역방향)"
        keys = {"pn_loop": "A_PN 의 층별 P·N 각각 = 원래 채널의 간선별 반복문 전달 (원본 보존, 재분리 없음)",
                "PmN_D": "A_PN 의 P − N = BP 의 D", "G_AB": "A_PN 의 G = BP 의 G", "G_two": "A_PN 의 G = 두 행렬곱 수식 (Pᵀ·H − Nᵀ·H)/b",
                "W_after": "갱신 후 W (A_PN) = 갱신 후 W (BP)"}
        worst = {k: 0.0 for k in keys}
        ok = {k: True for k in keys}
        for s, B in ((1, 5), (2, 1), (3, 3)):
            Ws, X, y = tiny_net(s, B)
            Hs, Ms, logits = forward(Ws, X)
            _, D4 = loss_and_delta(logits, y)
            ca: dict[str, Any] = {}
            cb: dict[str, Any] = {}
            GA = a_pn_backward(Ws, Hs, Ms, D4, ca)
            GB = bp_backward(Ws, Hs, Ms, D4, cb)
            WA, WB = [w.copy() for w in Ws], [w.copy() for w in Ws]
            apply_update(WA, GA)
            apply_update(WB, GB)
            Pl, Nl = np.where(D4 > 0, D4, 0.0), np.where(D4 < 0, -D4, 0.0)
            for li in (3, 2, 1, 0):
                k = li + 1
                P, N = ca[f"P{k}"], ca[f"N{k}"]
                pairs = (("pn_loop", P, Pl), ("pn_loop", N, Nl), ("PmN_D", P - N, cb[f"D{k}"]), ("G_AB", GA[li], GB[li]),
                         ("G_two", GA[li], (P.T @ Hs[li]) / B - (N.T @ Hs[li]) / B), ("W_after", WA[li], WB[li]))
                for key, a, bref in pairs:
                    r = compare_arrays(a, bref)
                    ok[key] = ok[key] and r["allclose"]
                    worst[key] = max(worst[key], math.inf if r["max_abs_diff"] is None else r["max_abs_diff"])
                if li > 0:
                    Pl, Nl = _loop_pn_transfer(Pl, Nl, Ws[li], Ms[li - 1])
        for key, nm in keys.items():
            add(f"net_{key}", g, nm + " (배치 5·1·3, 0 간선 포함)", ok[key], f"최대 차 {fmt_g(worst[key])}", max_abs_diff=worst[key])

    def c5() -> None:
        g = "수정량 = 교차엔트로피 기울기"
        rng = np.random.default_rng([SEED, 2404])
        dims, B = (5, 4, 4, 3, 3), 4
        for _ in range(200):                                                # ReLU 가 꺾이는 점에서 1e-3 이상 떨어진 경우를 고른다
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
        Hs, Ms, logits = forward(Ws, X)
        _, D4 = loss_and_delta(logits, y)
        G = {CA: a_pn_backward(Ws, Hs, Ms, D4), CB: bp_backward(Ws, Hs, Ms, D4)}
        eps = 1e-6
        worst = {CA: 0.0, CB: 0.0}
        for l in range(4):
            for idx in np.ndindex(*Ws[l].shape):
                Wa = [w.copy() for w in Ws]
                Wm = [w.copy() for w in Ws]
                Wa[l][idx] += eps
                Wm[l][idx] -= eps
                num = (loss_and_delta(forward(Wa, X)[2], y)[0] - loss_and_delta(forward(Wm, X)[2], y)[0]) / (2 * eps)
                for c in CONDITIONS:
                    worst[c] = max(worst[c], abs(float(G[c][l][idx]) + num))
        for c in CONDITIONS:
            add(f"fd_{c}", g, f"{c} 의 G = −∂CE/∂W (중앙 차분 h = 1e-6, 네 행렬 전 원소)", worst[c] < 1e-7, f"최대 차 {fmt_g(worst[c])} (허용 1e-7)", max_abs_diff=worst[c])

    def c6() -> None:
        g = "갱신식 · 상태 독립"
        rng = np.random.default_rng([SEED, 2405])
        dims = (6, 5, 4, 3, 3)
        Ws = [rng.uniform(-20.0, 20.0, (dims[l + 1], dims[l])) for l in range(4)]
        for w in Ws:
            w[0, 0] = 0.0
        Gs = [rng.uniform(-5000.0, 5000.0, w.shape) for w in Ws]
        expect = [Ws[l] + (ETA_HEAD if l == 3 else ETA_HIDDEN) * Gs[l] for l in range(4)]
        got = [w.copy() for w in Ws]
        apply_update(got, Gs)
        worst = max(float(np.abs(a - b).max()) for a, b in zip(got, expect))
        add("update_rule", g, "W_l += η_l·G_l (W1~W3 η_hidden, W4 η_head; 큰 값에서도 자르지 않는다)", all(np.array_equal(a, b) for a, b in zip(got, expect)),
            f"|W| ≤ 20 · |G| ≤ 5000 에서 최대 차 {fmt_g(worst)}", max_abs_diff=worst)
        W = np.array([[1e-4, -1e-4, 0.0]])
        update_matrix(W, np.array([[-1.0, 1.0, 1.0]]), ETA_HIDDEN)
        add("sign_cross", g, "가중치는 0 을 지나 부호가 바뀌고, 0 인 가중치도 0 을 벗어난다", bool(W[0, 0] < 0.0 < W[0, 1] and W[0, 2] != 0.0),
            f"[1e-4, −1e-4, 0] + {ETA_HIDDEN:g}·[−1, 1, 1] → {W.tolist()}")
        base = [rng.standard_normal((dims[l + 1], dims[l])) for l in range(4)]
        A = [w.copy() for w in base]
        Bm = [w.copy() for w in base]
        shared = any(np.shares_memory(a, b) for a in A for b in Bm)
        hB = sha256_array(*Bm)
        X = rng.uniform(0.0, 1.0, (4, dims[0]))
        y = rng.integers(0, dims[-1], 4)
        train_step(A, X, y, a_pn_backward)
        add("independent", g, "깊은 복사한 두 모델: 한쪽을 학습해도 다른 쪽은 바뀌지 않는다", (not shared) and sha256_array(*Bm) == hB and sha256_array(*A) != hB,
            f"메모리 공유 {shared} · 다른 쪽 해시 그대로 {sha256_array(*Bm) == hB}")

    for cid, group, fn in (("c1", "합성 예제 (실제 전달 함수)", c1), ("c2", "전달 함수 반복문 대조 · 항등식", c2), ("c3", "소스 구조 (주석·문자열 제외)", c3),
                           ("c4", "작은 무작위 망 전체 (두 역방향)", c4), ("c5", "수정량 = 교차엔트로피 기울기", c5), ("c6", "갱신식 · 상태 독립", c6)):
        try:
            fn()
        except Exception as exc:                                            # noqa: BLE001 — 검산 코드의 예외도 실패로 기록한다
            add(f"{cid}.exception", group, "검산 실행 중 예외", False, f"{type(exc).__name__}: {exc}")
    return out


def ref_row(item: str, computed: Any, reference: Any, exact: bool, applicable: bool) -> dict[str, Any]:
    row: dict[str, Any] = {"item": item, "computed": computed, "reference": reference}
    if not applicable:
        row["result"] = "적용 안 됨"
        return row
    if exact:
        ok = computed == reference
    else:
        ok = bool(np.isclose(float(computed), float(reference), rtol=REF_RTOL, atol=REF_ATOL))
        row["rel_diff"] = abs(float(computed) - float(reference)) / abs(float(reference)) if reference else None
    row["match"] = bool(ok)
    row["result"] = "일치" if ok else "불일치 (경고)"
    return row


def first_batch_check(init: Sequence[np.ndarray], X1: np.ndarray, y1: np.ndarray, idx: np.ndarray,
                      data: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[np.ndarray]]]:
    """공통 초기값과 epoch 1 첫 실제 배치의 복사본으로 두 학습 경로를 한 번씩 검산한다 (층별 최대 절대 차 · np.allclose atol 1e-12 · rtol 1e-10):
    A_PN 의 P_l − N_l 대 BP 의 D_l · A_PN 의 G_l 대 BP 의 G_l · A_PN 의 G_l 대 같은 P_l·N_l·H_prev 의 두 행렬곱 수식 · 첫 실제 갱신 후 W_l."""
    b = len(y1)
    Ws = [np.array(w, dtype=np.float64, copy=True) for w in init]
    Hs, Ms, logits = forward(Ws, X1)
    ce, D4 = loss_and_delta(logits, y1)
    ca: dict[str, Any] = {}
    cb: dict[str, Any] = {}
    GA = a_pn_backward(Ws, Hs, Ms, D4, ca)
    GB = bp_backward(Ws, Hs, Ms, D4, cb)
    Wt: dict[str, list[np.ndarray]] = {}
    for c in CONDITIONS:                                                    # 학습에 쓰는 train_step 으로 첫 실제 갱신
        Wc = [w.copy() for w in init]
        train_step(Wc, X1, y1, BACKWARD[c])
        Wt[c] = Wc
    checks: list[dict[str, Any]] = []
    layers: dict[str, Any] = {}
    names = {"PmN_vs_D": "A_PN 의 P − N 대 BP 의 D", "G_vs_BP": "A_PN 의 G 대 BP 의 G",
             "G_vs_two_matmul": "A_PN 의 G 대 두 행렬곱 수식 (Pᵀ·H − Nᵀ·H)/b", "W_after": "첫 실제 갱신 후 W (A_PN 대 BP)"}
    for li in (3, 2, 1, 0):
        k, m = li + 1, MATS[li]
        P, N = ca[f"P{k}"], ca[f"N{k}"]
        two = (P.T @ Hs[li]) / b - (N.T @ Hs[li]) / b                       # 기존 A안의 두 행렬곱 — 이 검산에서만 실행
        res = {"PmN_vs_D": compare_arrays(P - N, cb[f"D{k}"]), "G_vs_BP": compare_arrays(GA[li], GB[li]),
               "G_vs_two_matmul": compare_arrays(GA[li], two), "W_after": compare_arrays(Wt[CA][li], Wt[CB][li])}
        both_pos = (P > 0) & (N > 0)
        layers[m] = {**res, "both_positive_cells": int(np.count_nonzero(both_pos)), "cells": int(P.size), "max_P_plus_N": float((P + N).max()),
                     "max_abs_PmN": float(np.abs(P - N).max())}
        for key, nm in names.items():
            r = res[key]
            checks.append({"id": f"fb.{m}.{key}", "group": "첫 실제 배치 (같은 상태)", "layer": m, "name": f"{m}: {nm}",
                           "status": "통과" if r["allclose"] else "실패",
                           "detail": f"최대 절대 차 {fmt_g(r['max_abs_diff'])} (np.allclose atol {ATOL:g} · rtol {RTOL:g})", **r})
    for c in CONDITIONS:                                                    # train_step 의 갱신 = 나눠 계산한 갱신 (같은 함수 경로)
        Wv = [w.copy() for w in init]
        apply_update(Wv, GA if c == CA else GB)
        same = all(np.array_equal(a, b2) for a, b2 in zip(Wt[c], Wv))
        checks.append({"id": f"fb.{c}.train_step", "group": "첫 실제 배치 (같은 상태)", "layer": "전체", "name": f"{c}: 학습용 train_step 의 갱신 = 역방향·갱신을 나눠 부른 결과",
                       "status": "통과" if same else "실패", "detail": "네 행렬 비트 단위로 같음" if same else "다르다"})
    dW = {c: {m: float(np.linalg.norm(Wt[c][li] - init[li])) for li, m in enumerate(MATS)} for c in CONDITIONS}
    correct = int(np.count_nonzero(logits.argmax(axis=1) == y1))
    std = bool(data["standard"])
    changed = changed_settings()
    applicable = std and not changed
    reason = "표준 MNIST · 기본 설정" if applicable else ("; ".join(([] if std else [f"공식 MNIST 와 다른 자료 ({data['standard_reason']})"]) +
                                                                ([f"기본 설정이 아니다 ({', '.join(changed)})"] if changed else [])))
    R = FIRST_BATCH_REF
    rows = [ref_row("첫 원본 인덱스 5 개", [int(v) for v in idx[:5]], R["first5_train_indices"], True, applicable),
            ref_row("갱신 전 정답 수", correct, R["correct"], True, applicable),
            ref_row("갱신 전 CE", ce, R["ce"], False, applicable)]
    for c in CONDITIONS:
        for m in MATS:
            rows.append(ref_row(f"{c} 첫 실제 변화량 ‖W_new − W_old‖_F {m}", dW[c][m], R["dW_fro"][m], False, applicable))
    fb = {"batch_indices": [int(v) for v in idx], "labels": [int(v) for v in y1], "ce": ce, "correct": correct, "batch_n": b, "dW_fro": dW, "layers": layers,
          "reference": {"applicable": applicable, "reason": reason, "rows": rows,
                        "tolerance": {"rtol": REF_RTOL, "atol": REF_ATOL, "integers_and_lists": "정확히 같음"},
                        "matches": sum(1 for r in rows if r.get("match")), "compared": sum(1 for r in rows if "match" in r),
                        "note": "참고값은 합격 기준이 아니다 — 차이는 경고로 남긴다. 반올림·ReLU 경계 때문에 독립 학습 중 차이가 생길 수 있고, 두 모델을 동기화하지 않는다."}}
    return fb, checks, Wt


# ======================================================================
# 실험 (데이터 준비 뒤: 검산 → 워밍업 → 학습·검증 → test → 저장)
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
        self.history: list[dict[str, Any]] = []
        self.order_hashes: dict[int, str] = {}
        self.best: dict[str, dict[str, Any] | None] = {c: None for c in CONDITIONS}
        self.final: dict[str, Any] | None = None
        self.checks: dict[str, list[dict[str, Any]]] = {"input": list(data["checks"]), "split_init": [], "synthetic": [], "first_batch": [], "first_step": []}
        self.first_batch: dict[str, Any] | None = None
        self.first_expect: dict[str, list[np.ndarray]] | None = None
        self.warmup: dict[str, Any] | None = None
        self.times = {"checks_s": 0.0, "warmup_s": 0.0, "dev_eval_s": 0.0, "test_eval_s": 0.0, "save_s": 0.0}
        self.epochs_done = 0
        self.elapsed_s = 0.0
        self.saved_ok = False
        root = script_dir() / "runs_v24"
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
            self._prepare()
            self._run_checks()
            self._warmup()
            self._epoch0()
            for e in range(1, EPOCHS + 1):
                self._epoch(e)
            self._final_test()
            self.status = "완료"
        except CheckFailed as exc:
            self.status = "미완료 — 학습 전 검산 실패 (학습하지 않음)"
            self.status_detail = str(exc)
            say("\n[검산 실패] 학습하지 않고 멈춘다. 실패한 층·항목·차이를 저장한다.")
        except NonFinite as exc:
            self.status = "미완료 — 유한하지 않은 값"
            self.status_detail = str(exc)
            self.error = {"kind": "NonFinite", **exc.record}
            say("\n[멈춤] 유한하지 않은 값이 나왔다. 완료한 범위까지 저장한다 (test 는 하지 않는다).")
        except KeyboardInterrupt:
            self.status = "미완료 — 사용자 중단 (Ctrl+C)"
            self.status_detail = f"단계 '{self.stage}'" + (f" · {self.where}" if self.where else "")
            say(f"\n[중단] Ctrl+C — {self.status_detail}. 완료한 범위까지 저장한다 (test 는 하지 않는다).")
        except Exception as exc:                                            # noqa: BLE001 — 예상하지 못한 오류도 기록을 남긴다
            self.status = "미완료 — 오류"
            self.status_detail = f"{type(exc).__name__}: {exc} (단계 '{self.stage}')"
            self.error = {"kind": type(exc).__name__, "message": str(exc), "stage": self.stage, "where": self.where, "traceback": traceback.format_exc()}
            traceback.print_exc()
            say(f"\n[오류] {self.status_detail}")
        self._save_all()
        return 0 if self.status == "완료" else 1

    # ---------------------------------------------------------------- 준비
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
                  for (a, A), (b, Bm) in (((CA, self.models[CA]), (CB, self.models[CB])), ((CA, self.models[CA]), ("init", self.init)),
                                         ((CB, self.models[CB]), ("init", self.init)))
                  for m, x, y in zip(MATS, A, Bm)}
        sc.append({"id": "init.hash", "group": "분할·초기값", "name": "두 모델의 초기 행렬 해시 = 공통 초기값 (SHA-256)",
                   "status": "통과" if model_sha[CA] == init_sha and model_sha[CB] == init_sha else "실패",
                   "detail": " · ".join(f"{m} {h[:12]}" for m, h in zip(MATS, init_sha))})
        sc.append({"id": "init.no_shared_memory", "group": "분할·초기값", "name": "두 모델·공통 초기값 사이 np.shares_memory 가 모두 거짓",
                   "status": "통과" if not any(shares.values()) else "실패", "detail": f"검사 {len(shares)} 쌍 · 공유 {sum(shares.values())}"})
        sc.append({"id": "init.shapes", "group": "분할·초기값", "name": "W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32] (총 110,912)",
                   "status": "통과" if [list(w.shape) for w in self.init] == [[128, 784], [64, 128], [32, 64], [10, 32]] else "실패",
                   "detail": f"{[list(w.shape) for w in self.init]} · 합 {sum(w.size for w in self.init):,}"})
        self.env = env_record()
        self.config = {
            "format": "fc_v24/config/1", "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "created": self.started,
            "settings": {"SEED": SEED, "EPOCHS": EPOCHS, "BATCH_SIZE": BATCH_SIZE, "EVAL_BATCH": EVAL_BATCH, "ETA_HIDDEN": ETA_HIDDEN, "ETA_HEAD": ETA_HEAD,
                         "TRANSFER_BLOCK": TRANSFER_BLOCK, "dtype": "float64", "blas_threads": 1, "warmup_batches_per_condition": WARMUP_BATCHES,
                         "changed_from_default": changed_settings()},
            "structure": {"dims": list(DIMS), "matrices": {m: list(w.shape) for m, w in zip(MATS, self.init)},
                          "weights": {**{m: int(w.size) for m, w in zip(MATS, self.init)}, "total": int(sum(w.size for w in self.init))},
                          "bias": "없음", "hidden": "ReLU (Z = 0 에서 마스크 0)", "output": "softmax · 배치 평균 교차엔트로피"},
            "conditions": {CA: "P = max(D4,0), N = max(−D4,0) (출력에서 한 번) → 층마다 G = ((P − N)ᵀ·H)/b (행렬곱 1 번) · 원래 P·N 을 간선별 블록 연산으로 전달 (행렬곱 없음)",
                           CB: "G = (Dᵀ·H)/b · D_prev = (D·W)⊙M",
                           "common": "순방향 · CE · D4 · 갱신 W += η·G · 평가는 공통 함수",
                           "order": "홀수 epoch A_PN 먼저, 짝수 epoch BP 먼저 (같은 순서 배열·같은 배치 경계)",
                           "timing": "time.perf_counter_ns: 배치를 준비한 뒤 순방향·CE·D4·채널 분리·모든 층의 전파와 수정량·W1~W4 갱신까지 (train_step). "
                                     "배치 인덱싱·검산·진단·검증·test·출력·저장 제외. 워밍업은 복사본으로 같은 횟수."},
            "data": {"source": d["source"], "array_sha256": d["identity_sha256"], "standard_mnist": d["standard"], "standard_reason": d["standard_reason"],
                     "preprocess": "[N,28,28] 또는 [N,784] → 행 우선 [N,784] → float64 → /255 한 번 · 레이블 int64 · 증강 없음",
                     "split": {"rule": "quotas = counts·10000/60000 → 내림 → (quotas − alloc) 가 큰 숫자에 1 씩 → default_rng([SEED, 107]) 로 숫자 0~9 순서",
                               "dev_counts": self.alloc.tolist(), "n_train": int(len(self.train_idx)), "n_dev": int(len(self.dev_idx)), "overlap": overlap,
                               "train_idx_sha256": sha256_array(self.train_idx), "dev_idx_sha256": sha256_array(self.dev_idx)},
                     "order": "epoch e (1 부터): train_idx[default_rng([SEED, 1010, e, 11]).permutation(50000)]", "order_sha256": self.order_hashes},
            "init": {"rule": "은닉 W_l[j] = (2·비트 − 1)/√n_in, 비트 = PCG64(SeedSequence([SEED, 19, l, j])) 의 (n_in+7)//8 바이트; W4 = default_rng([SEED, 9090, 32]) 정규 × 0.01/√32",
                     "sha256": dict(zip(MATS, init_sha)), "models_sha256": {c: dict(zip(MATS, model_sha[c])) for c in CONDITIONS}, "shares_memory": shares},
            "operation_counts": op_counts(),
            "environment": self.env,
            "output": {"run_dir": str(self.dir), "zip": str(self.zip_path)},
        }
        write_json(self.dir / "config.json", self.config)

    def _all_pre_checks(self) -> list[dict[str, Any]]:
        return self.checks["input"] + self.checks["split_init"] + self.checks["synthetic"] + self.checks["first_batch"]

    def _save_checks(self) -> None:
        pre = self._all_pre_checks()
        write_json(self.dir / "checks.json", {
            "format": "fc_v24/checks/1", "program": PROGRAM, "version": VERSION,
            "tolerance": {"same_state": {"atol": ATOL, "rtol": RTOL}, "reference": {"atol": REF_ATOL, "rtol": REF_RTOL}},
            "pre_training_summary": {"total": len(pre), "passed": sum(1 for c in pre if c["status"] == "통과"),
                                     "failed": [c["id"] for c in pre if c["status"] == "실패"],
                                     "warnings": [c["id"] for c in pre if c["status"] in ("경고", "확인 못함")]},
            "input": self.checks["input"], "split_init": self.checks["split_init"], "synthetic": self.checks["synthetic"],
            "first_batch": {"checks": self.checks["first_batch"], "record": self.first_batch,
                            "note": "공통 초기값과 epoch 1 첫 실제 배치의 복사본으로 학습 전에 한 번 — 두 행렬곱 수식은 여기서만 실행했다"},
            "first_step_in_training": self.checks["first_step"], "warmup": self.warmup,
        })

    # ---------------------------------------------------------------- 검산
    def _run_checks(self) -> None:
        self.stage = "학습 전 검산"
        t0 = time.perf_counter()
        say("\n[검산] 학습 전 짧은 검산 (복사본 · 두 모델의 초기 상태·데이터 순서·순수 학습 시간에 영향 없음)")
        self.checks["synthetic"] = synthetic_checks()
        idx = epoch_order(self.train_idx, 1)[:BATCH_SIZE]
        fb, fb_checks, self.first_expect = first_batch_check(self.init, self.X_all[idx], self.y_all[idx], idx, self.data)
        self.first_batch = fb
        self.checks["first_batch"] = fb_checks
        self.times["checks_s"] = time.perf_counter() - t0
        self._save_checks()
        groups: dict[str, list[int]] = {}
        for c in self._all_pre_checks():
            g = groups.setdefault(c["group"], [0, 0])
            g[0] += c["status"] == "통과"
            g[1] += 1
        say("  " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()) + f" ({fmt_s(self.times['checks_s'])})")
        for c in self._all_pre_checks():
            if c["status"] in ("경고", "확인 못함"):
                say(f"  {c['status']}: {c['name']} — {c['detail']}")
        lay = fb["layers"]
        say("  첫 배치 같은 상태 최대 절대 차: " + " · ".join(
            f"{m} P−N 대 D {fmt_g(lay[m]['PmN_vs_D']['max_abs_diff'])}, G {fmt_g(lay[m]['G_vs_BP']['max_abs_diff'])}, "
            f"두 행렬곱 {fmt_g(lay[m]['G_vs_two_matmul']['max_abs_diff'])}, W {fmt_g(lay[m]['W_after']['max_abs_diff'])}" for m in reversed(MATS)))
        say(f"  첫 배치: 갱신 전 CE {fb['ce']:.14f} · 정답 {fb['correct']}/{fb['batch_n']} · ‖W_new − W_old‖_F (A_PN) "
            + " · ".join(f"{m} {fb['dW_fro'][CA][m]:.12e}" for m in MATS))
        ref = fb["reference"]
        if ref["applicable"]:
            bad = [f"{r['item']} (계산 {r['computed']!r} · 참고 {r['reference']!r})" for r in ref["rows"] if r.get("match") is False]
            say(f"  요청서 참고값 대조: 일치 {ref['matches']}/{ref['compared']}" + (" — 경고: " + "; ".join(bad) if bad else ""))
        else:
            say(f"  요청서 참고값: 적용 안 됨 — {ref['reason']} (실측값만 기록)")
        fails = [c for c in self._all_pre_checks() if c["status"] == "실패"]
        if fails:
            lines = []
            for c in fails:
                extra = f" · 위치 {c['at']} 계산 {c.get('value')!r} 기준 {c.get('reference')!r}" if c.get("at") is not None else ""
                lines.append(f"    [{c['group']}] {c['name']} — {c['detail']}{extra}")
            raise CheckFailed(f"{len(fails)} 항목 실패 — 층·항목·차이는 checks.json 에 저장했다:\n" + "\n".join(lines))

    # ---------------------------------------------------------------- 워밍업
    def _warmup(self) -> None:
        """두 조건을 같은 준비 연산 (배치 꺼내기 → train_step) 으로 같은 횟수만큼 복사본에서 돌린다. 실제 모델은 바꾸지 않는다 (해시 확인)."""
        self.stage = "워밍업"
        t0 = time.perf_counter()
        order1 = epoch_order(self.train_idx, 1)
        before = {c: sha256_array(*self.models[c]) for c in CONDITIONS}
        nb = min(WARMUP_BATCHES, -(-len(order1) // BATCH_SIZE))
        for c in CONDITIONS:
            Wc = [w.copy() for w in self.init]
            for bi in range(nb):
                idx = order1[bi * BATCH_SIZE:(bi + 1) * BATCH_SIZE]
                train_step(Wc, self.X_all[idx], self.y_all[idx], BACKWARD[c])
        after = {c: sha256_array(*self.models[c]) for c in CONDITIONS}
        self.times["warmup_s"] = time.perf_counter() - t0
        self.warmup = {"batches_per_condition": nb, "seconds": self.times["warmup_s"], "models_unchanged": before == after,
                       "how": "공통 초기값의 복사본으로 epoch 1 순서의 앞 배치를 train_step — 끝난 뒤 복사본을 버린다 (시간 집계 제외)"}
        if before != after:
            raise V24Error("워밍업 뒤 실제 모델의 해시가 바뀌었다 — 학습을 시작하지 않는다.")

    # ---------------------------------------------------------------- 학습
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
        row.update(dev_disagreements=int(np.count_nonzero(preds[CA] != preds[CB])), weight_diff=model_difference(self.models[CA], self.models[CB]),
                   time_ratio=None, elapsed_s=self._elapsed())
        self.history.append(row)
        say(f"\n[학습] epoch 1~{EPOCHS} · 배치 {BATCH_SIZE} · epoch 당 {-(-len(self.train_idx) // BATCH_SIZE):,} 배치 · 홀수 epoch A_PN 먼저, 짝수 epoch BP 먼저 · "
            f"워밍업 조건마다 {self.warmup['batches_per_condition'] if self.warmup else 0} 배치 (시간 제외)")
        say(f"[epoch 0] 학습 전 검증 정확도 {fmt_pct(row[CA]['dev_accuracy'])} · CE {row[CA]['dev_ce']:.4f} (두 조건 같은 초기 모델 · 예측 불일치 {row['dev_disagreements']})")
        self._save_progress()

    def _train_epoch(self, c: str, e: int, order: np.ndarray) -> dict[str, Any]:
        self.stage = f"epoch {e} {c} 학습"
        Ws = self.models[c]
        backward = BACKWARD[c]
        X_all, y_all = self.X_all, self.y_all
        clock = time.perf_counter_ns
        B = BATCH_SIZE
        n = int(len(order))
        train_ns = 0
        ce_sum = 0.0
        correct = 0
        bi = -1
        try:
            for bi, s in enumerate(range(0, n, B)):
                idx = order[s:s + B]                                         # 배치 인덱싱 (시간 제외)
                X = X_all[idx]
                y = y_all[idx]
                t0 = clock()
                ce, logits = train_step(Ws, X, y, backward)                  # 순방향·CE·D4·역방향·W1~W4 갱신 (순수 학습 시간)
                train_ns += clock() - t0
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
        return {"train_accuracy": correct / n, "train_ce": ce_sum / n, "train_ns": train_ns, "train_s": sec, "n": n, "batches": bi + 1,
                "ms_per_batch": train_ns / 1e6 / (bi + 1), "images_per_s": n / sec if sec > 0 else None}

    def _first_step_check(self, c: str) -> None:
        exp = (self.first_expect or {}).get(c)
        same = exp is not None and all(np.array_equal(a, b) for a, b in zip(self.models[c], exp))
        self.checks["first_step"].append({"id": f"fs.{c}", "group": "실제 학습 첫 갱신", "name": f"{c}: epoch 1 첫 배치의 실제 갱신 = 학습 전 검산의 갱신",
                                          "status": "통과" if same else "실패", "detail": "네 행렬 비트 단위로 같음" if same else "다르다"})

    def _epoch(self, e: int) -> None:
        order = epoch_order(self.train_idx, e)                              # 이 epoch 에 한 번만 만든다
        order_sha = sha256_array(order)
        self.order_hashes[e] = order_sha
        first = CA if e % 2 == 1 else CB
        seq = (first, CB if first == CA else CA)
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
                                "W": [w.copy() for w in self.models[c]]}           # 최선 가중치는 깊은 복사로 보존
            res[c]["new_best"] = nb
        row = {"epoch": e, "first": first, "order_sha256": order_sha, CA: res[CA], CB: res[CB],
               "time_ratio": res[CA]["train_ns"] / res[CB]["train_ns"] if res[CB]["train_ns"] > 0 else None,
               "dev_disagreements": int(np.count_nonzero(preds[CA] != preds[CB])), "weight_diff": model_difference(self.models[CA], self.models[CB]),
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
            L.append(f"  {c:<4} train {fmt_pct(r['train_accuracy'])} · CE {r['train_ce']:.4f} → 검증 {fmt_pct(r['dev_accuracy'])} · CE {r['dev_ce']:.4f} · "
                     f"학습 {r['train_s']:.2f}초 ({r['ms_per_batch']:.3f} ms/배치 · {r['images_per_s']:,.0f} 이미지/초)" + (" · 최고 검증 갱신" if r["new_best"] else ""))
        wd = row["weight_diff"]
        L.append(f"  두 모델: 검증 예측 불일치 {row['dev_disagreements']} · max|W_A − W_BP| " + " · ".join(f"{m} {fmt_g(wd[m])}" for m in MATS)
                 + (f" · 시간 비 A_PN/BP {row['time_ratio']:.3f}" if row["time_ratio"] else ""))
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
            ev = evaluate(b["W"], Xt, yt)                                   # 학습·선택을 모두 마친 뒤 선택 모델마다 한 번
            if not math.isfinite(ev["ce"]):
                raise NonFinite(c, b["epoch"], "test", "test CE 가 유한하지 않다")
            res[c] = ev
        self.times["test_eval_s"] = time.perf_counter() - t0
        ca, cb = res[CA]["correct"], res[CB]["correct"]
        n = int(len(yt))
        both, a_only, b_only, both_wrong = (int(np.count_nonzero(ca & cb)), int(np.count_nonzero(ca & ~cb)),
                                            int(np.count_nonzero(~ca & cb)), int(np.count_nonzero(~ca & ~cb)))
        diff_pp = 100.0 * (res[CA]["accuracy"] - res[CB]["accuracy"])
        formula_pp = (a_only - b_only) * 100.0 / n
        self.final = {"test": res, "paired": {
            "n_test": n, "both_correct": both, "A_PN_only_correct": a_only, "BP_only_correct": b_only, "both_wrong": both_wrong,
            "prediction_disagreements": int(np.count_nonzero(res[CA]["pred"] != res[CB]["pred"])),
            "sum_of_four": both + a_only + b_only + both_wrong, "sum_check": both + a_only + b_only + both_wrong == n,
            "accuracy_diff_pp_A_minus_BP": diff_pp, "formula_pp": formula_pp, "formula_check": abs(formula_pp - diff_pp) <= 1e-9}}

    # ---------------------------------------------------------------- 저장
    def _write_history_csv(self) -> None:
        header = ["epoch", "first_condition", "order_sha256"]
        for c in CONDITIONS:
            header += [f"{c}_train_accuracy", f"{c}_train_ce", f"{c}_dev_accuracy", f"{c}_dev_ce", f"{c}_epoch_train_seconds", f"{c}_ms_per_batch",
                       f"{c}_images_per_second", f"{c}_new_best"]
        header += ["time_ratio_A_PN_over_BP", "dev_accuracy_diff_pp_A_PN_minus_BP", "dev_ce_diff_A_PN_minus_BP", "dev_prediction_disagreements"]
        header += [f"maxabs_{m}_A_PN_minus_BP" for m in MATS] + ["relfro_all_A_PN_minus_BP", "elapsed_seconds"]
        rows = []
        for h in self.history:
            r: list[Any] = [h["epoch"], h["first"], h["order_sha256"]]
            for c in CONDITIONS:
                x = h[c]
                r += [x.get("train_accuracy"), x.get("train_ce"), x["dev_accuracy"], x["dev_ce"], x.get("train_s"), x.get("ms_per_batch"),
                      x.get("images_per_s"), x["new_best"]]
            r += [h["time_ratio"], 100.0 * (h[CA]["dev_accuracy"] - h[CB]["dev_accuracy"]), h[CA]["dev_ce"] - h[CB]["dev_ce"], h["dev_disagreements"]]
            r += [h["weight_diff"][m] for m in MATS] + [h["weight_diff"]["rel_fro_all"], h["elapsed_s"]]
            rows.append(r)
        write_csv(self.dir / "history.csv", header, rows)

    def _timing(self, c: str) -> dict[str, Any]:
        eps = [h[c] for h in self.history if h["epoch"] >= 1]
        ns = [x["train_ns"] for x in eps]
        tot_ns = int(sum(ns))
        batches = sum(x["batches"] for x in eps)
        n = sum(x["n"] for x in eps)
        sec = tot_ns / 1e9
        return {"epochs": len(eps), "epoch_seconds": [v / 1e9 for v in ns], "train_seconds_total": sec,
                "median_epoch_seconds": statistics.median(ns) / 1e9 if ns else None,
                "mean_ms_per_batch": tot_ns / 1e6 / batches if batches else None, "images_per_second": n / sec if sec > 0 else None,
                "batches": batches, "samples": n}

    def _comparison(self) -> dict[str, Any]:
        conds: dict[str, Any] = {}
        last = self.history[-1] if self.history and self.history[-1]["epoch"] >= 1 else None
        oc = op_counts()
        for c in CONDITIONS:
            b = self.best[c]
            conds[c] = {"selected_epoch": b["epoch"] if b else None, "best_dev_accuracy": b["dev_accuracy"] if b else None,
                        "best_dev_ce": b["dev_ce"] if b else None, "last_epoch": last["epoch"] if last else None,
                        "last_dev_accuracy": last[c]["dev_accuracy"] if last else None, "last_dev_ce": last[c]["dev_ce"] if last else None,
                        "matmul_calls_per_batch": oc["matmul_calls_per_batch"][c]["total"], **self._timing(c)}
            if self.final:
                t = self.final["test"][c]
                conds[c].update(test_accuracy=t["accuracy"], test_ce=t["ce"], test_correct=t["n_correct"])
        ta, tb = conds[CA]["train_seconds_total"], conds[CB]["train_seconds_total"]
        ratios = [h["time_ratio"] for h in self.history if h["epoch"] >= 1 and h["time_ratio"]]
        diff: dict[str, Any] = {"time_ratio_A_PN_over_BP": ta / tb if tb > 0 else None,
                                "A_PN_time_saving_percent": 100.0 * (tb - ta) / tb if tb > 0 else None,
                                "median_epoch_time_ratio": statistics.median(ratios) if ratios else None,
                                "same_epochs_and_samples": conds[CA]["samples"] == conds[CB]["samples"] and conds[CA]["epochs"] == conds[CB]["epochs"]}
        if conds[CA]["best_dev_accuracy"] is not None and conds[CB]["best_dev_accuracy"] is not None:
            diff["best_dev_accuracy_pp"] = 100.0 * (conds[CA]["best_dev_accuracy"] - conds[CB]["best_dev_accuracy"])
        if last:
            diff["last_dev_accuracy_pp"] = 100.0 * (last[CA]["dev_accuracy"] - last[CB]["dev_accuracy"])
            diff["last_epoch_weight_difference"] = last["weight_diff"]
            diff["last_epoch_dev_prediction_disagreements"] = last["dev_disagreements"]
        if self.final:
            diff["test_accuracy_pp_A_PN_minus_BP"] = self.final["paired"]["accuracy_diff_pp_A_minus_BP"]
            diff["test_ce_A_PN_minus_BP"] = conds[CA]["test_ce"] - conds[CB]["test_ce"]
        pre = self._all_pre_checks()
        mc = next((c for c in self.checks["synthetic"] if c["id"] == "matmul_count"), None)
        return {
            "format": "fc_v24/comparison/1", "program": PROGRAM, "version": VERSION, "status": self.status, "status_detail": self.status_detail,
            "error": self.error, "interrupted_at": self.where, "epochs_planned": EPOCHS, "epochs_done": self.epochs_done,
            "conditions": conds, "difference": diff, "paired_test": self.final["paired"] if self.final else None,
            "checks_summary": {"pre_training_total": len(pre), "passed": sum(1 for c in pre if c["status"] == "통과"),
                               "failed": [c["id"] for c in pre if c["status"] == "실패"],
                               "first_step_bitwise": [c["status"] for c in self.checks["first_step"]],
                               "matmul_calls_measured": mc["detail"] if mc else None},
            "operation_counts": oc,
            "times_seconds": {**self.times, "program_elapsed": self.elapsed_s},
            "units": {"train_seconds_total": "초 (순수 학습, time.perf_counter_ns)", "median_epoch_seconds": "초", "mean_ms_per_batch": "밀리초/배치",
                      "images_per_second": "이미지/초", "time_ratio_A_PN_over_BP": "T_A_PN / T_BP", "A_PN_time_saving_percent": "100 × (T_BP − T_A_PN)/T_BP (음수 = A_PN 이 더 오래 걸림)"},
            "notes": ["한 seed · 이 컴퓨터의 NumPy 구현에서 얻은 결과다 — 일반적인 우열로 해석하지 않는다.",
                      "test 는 학습과 모델 선택을 마친 뒤 조건마다 한 번만 적용했다.",
                      "두 모델은 동기화하지 않았다 — 반올림과 ReLU 경계 때문에 독립 학습 중 차이가 생길 수 있다."],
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
                write_json(self.dir / "config.json", {"format": "fc_v24/config/1", "program": PROGRAM, "version": VERSION, "status": self.status,
                                                      "data": {"source": self.data["source"]}, "output": {"run_dir": str(self.dir), "zip": str(self.zip_path)}})
            self._save_checks()
            if self.history:
                self._write_history_csv()
            if self.final:
                ra, rb = self.final["test"][CA], self.final["test"][CB]
                yt = self.data["y_test"]
                write_csv(self.dir / "test_predictions.csv", ["test_index", "label", "pred_A_PN", "pred_BP", "correct_A_PN", "correct_BP"],
                          [[i, int(yt[i]), int(ra["pred"][i]), int(rb["pred"][i]), int(ra["correct"][i]), int(rb["correct"][i])] for i in range(len(yt))])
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
        if self.final and comp:
            say("")
            for line in final_table(comp):
                say(line)
            for line in below_table(self, comp):
                say(line)
        elif self.status_detail:
            say(f"  {self.status_detail}")
            say(f"  완료한 범위: epoch {self.epochs_done}/{EPOCHS} (미완료 실험의 test 는 하지 않았다)")
        say(f"\n  프로그램 전체 경과 {fmt_s(self.elapsed_s)}")
        say(f"  결과 폴더: {self.dir}")
        say(f"  결과 ZIP : {self.zip_path}" + ("" if self.saved_ok else " (만들지 못했다)"))


# ======================================================================
# 비교표 · 요약 (summary_ko.txt)
# ======================================================================
def describe_source(src: dict[str, Any]) -> str:
    if src.get("kind") == "npz":
        return f"{src['path']} (npz)"
    return f"{src.get('folder')} (공식 IDX gzip 네 파일)"


def final_table(comp: dict[str, Any]) -> list[str]:
    """완료 표 (두 조건을 나란히): 최고 검증 epoch·정확도 · 마지막 검증 정확도 · test 정확도·CE · 총 학습 초 · epoch 중앙값 · ms/배치 · 이미지/초 · 명시적 @ 횟수/배치."""
    C = comp["conditions"]

    def g(c: str, k: str, f: Callable[[Any], str]) -> str:
        v = C[c].get(k)
        return "-" if v is None else f(v)
    rows = [
        ["최고 검증 epoch · 정확도", *(f"{C[c]['selected_epoch']} · {fmt_pct(C[c]['best_dev_accuracy'])}" if C[c]["selected_epoch"] else "-" for c in CONDITIONS)],
        [f"마지막 검증 정확도 (epoch {C[CA]['last_epoch']})", *(fmt_pct(C[c]["last_dev_accuracy"]) for c in CONDITIONS)],
        ["test 정확도 · CE (선택 모델)", *(f"{fmt_pct(C[c].get('test_accuracy'))} · {C[c]['test_ce']:.4f}" if C[c].get("test_ce") is not None else "-" for c in CONDITIONS)],
        ["총 학습 초 (순수 학습)", *(g(c, "train_seconds_total", lambda v: f"{v:.2f}") for c in CONDITIONS)],
        ["epoch 시간 중앙값 (초)", *(g(c, "median_epoch_seconds", lambda v: f"{v:.3f}") for c in CONDITIONS)],
        ["ms/배치 (평균)", *(g(c, "mean_ms_per_batch", lambda v: f"{v:.4f}") for c in CONDITIONS)],
        ["이미지/초", *(g(c, "images_per_second", lambda v: f"{v:,.0f}") for c in CONDITIONS)],
        ["명시적 @ 횟수/배치", *(str(C[c]["matmul_calls_per_batch"]) for c in CONDITIONS)],
    ]
    return table(["항목", CA, CB], rows)


def below_table(ex: Experiment, comp: dict[str, Any]) -> list[str]:
    L: list[str] = []
    D = comp["difference"]
    if ex.final:
        p = ex.final["paired"]
        L.append(f"\n  test 정확도 차이 (A_PN − BP) = {fmt_pp(p['accuracy_diff_pp_A_minus_BP'])} · 예측 불일치 {p['prediction_disagreements']:,} 장 "
                 f"(둘 다 정답 {p['both_correct']:,} · A_PN만 정답 {p['A_PN_only_correct']:,} · BP만 정답 {p['BP_only_correct']:,} · 둘 다 오답 {p['both_wrong']:,})")
        L.append(f"  검산: 네 조합의 합 {p['sum_of_four']:,} = test 수 {p['n_test']:,} ({'맞음' if p['sum_check'] else '틀림'}) · "
                 f"100 × (A_PN만 − BP만)/{p['n_test']:,} = {p['formula_pp']:+.4f} %p = 정확도 차 {p['accuracy_diff_pp_A_minus_BP']:+.4f} %p ({'맞음' if p['formula_check'] else '틀림'})")
    r, sv, med = D.get("time_ratio_A_PN_over_BP"), D.get("A_PN_time_saving_percent"), D.get("median_epoch_time_ratio")
    if r is not None and sv is not None:
        sv_txt = f"{sv:+.1f}% (A_PN 이 BP 보다 {sv:.1f}% 짧게 걸렸다)" if sv >= 0 else f"{sv:+.1f}% (A_PN 이 BP 보다 {-sv:.1f}% 더 오래 걸렸다)"
        L.append(f"  시간 비 T_A_PN/T_BP = {r:.3f} (epoch 별 시간 비 중앙값 {med:.3f}) · A_PN 시간 절감률 = 100 × (T_BP − T_A_PN)/T_BP = {sv_txt}"
                 + ("" if D.get("same_epochs_and_samples") else " · (주의: 두 조건의 epoch·표본 수가 다르다)"))
    pre = ex._all_pre_checks()
    n_ok = sum(1 for c in pre if c["status"] == "통과")
    warn = [c["name"] for c in pre if c["status"] in ("경고", "확인 못함")]
    fs = ex.checks["first_step"]
    if ex.first_batch:
        lay = ex.first_batch["layers"]
        mx = {k: max(lay[m][k]["max_abs_diff"] for m in MATS) for k in ("PmN_vs_D", "G_vs_BP", "G_vs_two_matmul", "W_after")}
        L.append(f"  수식 검산: 학습 전 {n_ok}/{len(pre)} 통과" + (f" (경고 {len(warn)}: {'; '.join(warn)})" if warn else "") +
                 f" · 첫 배치 같은 상태 최대 차 P−N 대 D {fmt_g(mx['PmN_vs_D'])} · G 대 BP {fmt_g(mx['G_vs_BP'])} · G 대 두 행렬곱 {fmt_g(mx['G_vs_two_matmul'])} · "
                 f"갱신 후 W {fmt_g(mx['W_after'])} · 실제 첫 갱신 = 검산 갱신 {sum(1 for c in fs if c['status'] == '통과')}/{len(fs)}")
    L.append("  한 seed 와 이 컴퓨터의 NumPy 구현에서 얻은 결과다 — 다른 seed·다른 PC 에서의 일반적인 우열로 해석하지 않는다.")
    return L


def interpretation(ex: Experiment, comp: dict[str, Any]) -> list[str]:
    """수학적 동등성 · 실측 정확도 · 속도를 나눠 관측값으로 쓴다 (미리 정한 결론 없음)."""
    L: list[str] = []
    fb = ex.first_batch
    if fb:
        lay = fb["layers"]
        ok = all(lay[m][k]["allclose"] for m in MATS for k in ("PmN_vs_D", "G_vs_BP", "G_vs_two_matmul", "W_after"))
        L.append("① 수학적 동등성 — " + ("같은 가중치·같은 첫 배치에서 A_PN 의 층별 순교정량 P − N 과 BP 의 D, 두 방식의 수정량 G, A_PN 의 한 번 행렬곱 G 와 두 행렬곱 수식, "
                 "첫 실제 갱신 후 W 가 네 층 모두 허용 오차 (atol 1e-12 · rtol 1e-10) 안에서 같았다 (층별 최대 차는 [1] 표). 두 계산은 같은 식을 더하는 순서만 달리한 것이다."
                 if ok else "같은 상태 검산에서 허용 오차를 넘은 항목이 있었다 — [1] 표와 checks.json 을 본다.")
                 + " 은닉층에서는 P 와 N 이 같은 칸에서 함께 양수인 경우가 " + " · ".join(f"{m} 쪽 {lay[m]['both_positive_cells']}/{lay[m]['cells']}" for m in ("W3", "W2", "W1"))
                 + " 였고, A_PN 은 이 두 채널을 끝까지 따로 전파했다.")
    hist = [h for h in ex.history if h["epoch"] >= 1]
    if hist:
        hl = hist[-1]
        mx_dis = max(h["dev_disagreements"] for h in hist)
        wd = hl["weight_diff"]
        txt = (f"② 실측 정확도 — 독립 학습 epoch {hl['epoch']} 끝 두 모델의 max|W_A − W_BP| 는 " + " · ".join(f"{m} {fmt_g(wd[m])}" for m in MATS)
               + f" (전체 상대 차 {fmt_g(wd['rel_fro_all'])}), epoch 별 검증 예측 불일치는 최대 {mx_dis} 장이었다.")
        if ex.final:
            p = ex.final["paired"]
            txt += (f" 선택 모델의 test 정확도 차 (A_PN − BP) 는 {fmt_pp(p['accuracy_diff_pp_A_minus_BP'])}, 예측 불일치 {p['prediction_disagreements']} 장이다. "
                    "두 모델은 동기화하지 않았고, 차이는 반올림과 ReLU 경계 때문에 독립 학습 중 생길 수 있다.")
        L.append(txt)
    D = comp["difference"]
    if D.get("time_ratio_A_PN_over_BP") is not None:
        oc = comp["operation_counts"]
        cm, mu = oc["matmul_calls_per_batch"], oc["multiplications_per_sample"]
        sv = D["A_PN_time_saving_percent"]
        faster = "A_PN 이 더 빨랐다" if sv > 0 else ("BP 가 더 빨랐다" if sv < 0 else "두 조건의 시간이 같았다")
        L.append(f"③ 속도 — 이번 실행의 순수 학습 시간 합은 A_PN {comp['conditions'][CA]['train_seconds_total']:.2f} 초 · BP {comp['conditions'][CB]['train_seconds_total']:.2f} 초로 "
                 f"{faster} (시간 비 {D['time_ratio_A_PN_over_BP']:.3f}, epoch 별 중앙값 {D['median_epoch_time_ratio']:.3f}). "
                 f"구조로 센 명시적 @ 는 배치당 A_PN {cm[CA]['total']} 회 · BP {cm[CB]['total']} 회지만, A_PN 은 표본당 별도 간선 곱셈 {mu[CA]['separate_edge']:,} 회와 "
                 f"블록마다 부호 분리·합산을 따로 실행한다 (표본당 두 곱셈의 합 A_PN {mu[CA]['total']:,} · BP {mu[CB]['total']:,}). 측정 시간은 이 모두를 포함한 값이며, "
                 "v23 A안은 이번에 학습하지 않았으므로 그 대비 속도 향상률은 말하지 않는다.")
    return L


def build_summary(ex: Experiment, comp: dict[str, Any]) -> str:
    d = ex.data
    L: list[str] = []
    L.append(f"{PROGRAM} {VERSION} — MNIST 단순 FCL (784 → 128 → 64 → 32 → 10): P·N 분리 전파 (A_PN) 대 표준 역전파 (BP) 의 정확도·학습 시간")
    L.append(f"상태: {ex.status}" + (f" — {ex.status_detail}" if ex.status_detail else "") + f" · 완료한 범위 epoch {ex.epochs_done}/{EPOCHS}"
             + ("" if ex.final else " · test 는 하지 않았다 (미완료 실험의 test 결과를 만들지 않는다)"))
    L.append(f"결과 폴더 (절대 경로): {ex.dir}")
    L.append(f"결과 ZIP (절대 경로): {ex.zip_path}")
    split = (f" · 학습 {len(ex.train_idx):,} · 검증 {len(ex.dev_idx):,}" if hasattr(ex, "train_idx") else "")
    L.append(f"자료: {describe_source(d['source'])} · 공식 MNIST 여부: {'예' if d['standard'] else '아니오'} ({d['standard_reason']}){split} · test {len(d['y_test']):,}")
    L.append(f"설정: SEED {SEED} · EPOCHS {EPOCHS} · BATCH_SIZE {BATCH_SIZE} · EVAL_BATCH {EVAL_BATCH} · ETA_HIDDEN {ETA_HIDDEN:g} (W1~W3) · ETA_HEAD {ETA_HEAD:g} (W4) · "
             f"TRANSFER_BLOCK {TRANSFER_BLOCK} · float64 · BLAS 스레드 1 · 워밍업 조건마다 {WARMUP_BATCHES} 배치"
             + (f" · 기본값과 다름: {', '.join(changed_settings())}" if changed_settings() else ""))
    env = ex.env or {}
    if env:
        L.append(f"환경: Python {env.get('python')} · NumPy {env.get('numpy')} · {env.get('platform')} · CPU {env.get('cpu_count')} · 스레드 환경 {env.get('thread_env')} · "
                 f"프로그램 SHA-256 {str(ex.config.get('program_sha256', ''))[:16]}")
    T = comp["times_seconds"]
    L.append(f"시간: 시작 {ex.started} · 프로그램 전체 경과 {fmt_s(T['program_elapsed'])} · 검산 {fmt_s(T['checks_s'])} · 워밍업 {fmt_s(T['warmup_s'])} · "
             f"검증 {fmt_s(T['dev_eval_s'])} · test {fmt_s(T['test_eval_s'])} · 저장 {fmt_s(T['save_s'])}")
    if ex.error or ex.where:
        parts = []
        if ex.error:
            parts.append(", ".join(f"{k} = {v}" for k, v in ex.error.items() if k != "traceback"))
        if ex.where:
            parts.append(f"멈춘 위치: 조건 {ex.where.get('condition')} · epoch {ex.where.get('epoch')} · 배치 {ex.where.get('batch')}")
        L.append("[미완료 기록] " + " · ".join(parts) + (" (오류 추적은 comparison.json 의 error.traceback)" if ex.error and "traceback" in ex.error else ""))
    L.append("")
    if ex.final:
        L.append("[비교표] 조건마다 epoch 1 이후 검증 정확도 최고 (동률이면 검증 CE 낮은 쪽 → 더 이른 쪽) 모델을 골라 공식 test 10,000 장에 한 번씩")
        L += final_table(comp)
        L += below_table(ex, comp)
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
    L.append("[1. 학습 전 수식 검산] 복사본으로 한 번 (본 학습은 초기값부터). 기존 A안의 두 행렬곱 수식과 반복문 참조는 검산에서만 실행했다.")
    L.append(f"  통과 {sum(v[0] for v in groups.values())}/{len(pre)}: " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()))
    for c in pre:
        if c["status"] != "통과":
            L.append(f"  {c['status']}: [{c['group']}] {c['name']} — {c['detail']}"
                     + (f" · 위치 {c['at']} 계산 {c.get('value')!r} 기준 {c.get('reference')!r}" if c.get("at") is not None else ""))
    fb = ex.first_batch
    if fb:
        lay = fb["layers"]
        L.append(f"  첫 실제 배치 ({fb['batch_n']} 장 · 공통 초기값) 층별 최대 절대 차 (np.allclose atol 1e-12 · rtol 1e-10)")
        L += table(["행렬", "P−N 대 D", "G (A_PN 대 BP)", "G (한 번 대 두 행렬곱)", "갱신 후 W", "통과", "P·N 동시 양수 칸", "max(P+N)", "max|P−N|"],
                   [[m, fmt_g(lay[m]["PmN_vs_D"]["max_abs_diff"]), fmt_g(lay[m]["G_vs_BP"]["max_abs_diff"]), fmt_g(lay[m]["G_vs_two_matmul"]["max_abs_diff"]),
                     fmt_g(lay[m]["W_after"]["max_abs_diff"]),
                     "예" if all(lay[m][k]["allclose"] for k in ("PmN_vs_D", "G_vs_BP", "G_vs_two_matmul", "W_after")) else "아니오",
                     f"{lay[m]['both_positive_cells']}/{lay[m]['cells']}", fmt_g(lay[m]["max_P_plus_N"]), fmt_g(lay[m]["max_abs_PmN"])] for m in reversed(MATS)])
        ref = fb["reference"]
        L.append("  요청서 첫 배치 참고값 (합격 기준 아님 — 차이는 경고; 정수·목록은 정확히, 실수는 rtol 1e-6 · atol 1e-12)")
        if not ref["applicable"]:
            L.append(f"  참고값 적용 안 됨: {ref['reason']} — 실측값만 기록한다.")

        def show(v: Any) -> str:
            if isinstance(v, float):
                return f"{v:.14f}" if abs(v) >= 0.1 else f"{v:.12e}"
            return str(v)
        L += table(["항목", "실측값", "참고값", "결과"], [[r["item"], show(r["computed"]), show(r["reference"]), r["result"]] for r in ref["rows"]])
    for c in ex.checks["first_step"]:
        L.append(f"  실제 학습: {c['name']} — {c['status']} ({c['detail']})")
    if ex.warmup:
        L.append(f"  워밍업: 두 조건 모두 복사본으로 {ex.warmup['batches_per_condition']} 배치씩 ({fmt_s(ex.warmup['seconds'])}, 시간 집계 제외) · 실제 모델 해시 그대로 {ex.warmup['models_unchanged']}")
    L.append("")
    hist = ex.history
    if hist:
        L.append("[2. epoch 별] train 은 갱신 전 예측 (표본 가중 평균), 검증은 epoch 끝 10,000 장. 학습 초 = 순수 학습 (time.perf_counter_ns, train_step 만)")
        rows = []
        for h in hist:
            e = h["epoch"]
            a, b = h[CA], h[CB]
            rows.append([e, h["first"] or "-", fmt_pct(a.get("train_accuracy")), f"{a['train_ce']:.4f}" if e else "-", fmt_pct(a["dev_accuracy"]), f"{a['dev_ce']:.4f}",
                         fmt_pct(b.get("train_accuracy")), f"{b['train_ce']:.4f}" if e else "-", fmt_pct(b["dev_accuracy"]), f"{b['dev_ce']:.4f}",
                         f"{a['train_s']:.2f}" if e else "-", f"{b['train_s']:.2f}" if e else "-", f"{h['time_ratio']:.3f}" if h["time_ratio"] else "-",
                         h["dev_disagreements"], fmt_g(max(h["weight_diff"][m] for m in MATS))])
        L += table(["epoch", "먼저", "A_PN train", "A_PN train CE", "A_PN 검증", "A_PN 검증 CE", "BP train", "BP train CE", "BP 검증", "BP 검증 CE",
                    "A_PN 초", "BP 초", "시간 비", "검증 예측 불일치", "max|W_A − W_BP|"], rows)
        L.append("")
    oc = comp["operation_counts"]
    cm, mu = oc["matmul_calls_per_batch"], oc["multiplications_per_sample"]
    L.append("[3. 연산 수 — 모델 구조로 센 이론값] 한 미니배치의 명시적 @ 호출 수와 표본 한 장당 주요 곱셈 수 (총 연산량·FLOPs 아님)")
    L += table(["항목", CA, CB],
               [["순방향 @ 호출 수", cm[CA]["forward"], cm[CB]["forward"]], ["시냅스 수정량 @ 호출 수", cm[CA]["synapse_update"], cm[CB]["synapse_update"]],
                ["층간 오차 전달 @ 호출 수", cm[CA]["transfer"], cm[CB]["transfer"]], ["한 배치의 @ 호출 수 합계", cm[CA]["total"], cm[CB]["total"]],
                ["표본당 @ 안의 곱셈", f"{mu[CA]['inside_matmul']:,}", f"{mu[CB]['inside_matmul']:,}"],
                ["표본당 별도 간선 곱셈", f"{mu[CA]['separate_edge']:,}", f"{mu[CB]['separate_edge']:,}"],
                ["표본당 위 두 곱셈의 합계", f"{mu[CA]['total']:,}", f"{mu[CB]['total']:,}"]])
    L.append(f"  {oc['separate_edge_detail']}. {oc['note']}")
    mc = comp["checks_summary"].get("matmul_calls_measured")
    if mc:
        L.append(f"  실제 실행 확인 (검산): {mc}")
    L.append("")
    L.append("[4. 파일] config.json (설정·Python·NumPy·스레드 환경·데이터 경로·분할·초기값·순서 해시) · checks.json (합성 검산·첫 배치 층별 수치와 통과 여부) · "
             "history.csv (epoch 별 학습·검증 성능·시간·처리량·실행 순서·두 모델 간 차이) · comparison.json (최종 정확도·시간 비교·정오 조합·연산 수와 단위) · "
             "test_predictions.csv · best_A_PN.npz · best_BP.npz (W1~W4) · summary_ko.txt — CSV 는 UTF-8 BOM, 나머지는 UTF-8. 원본 MNIST 와 배치별 신호 배열은 넣지 않았다.")
    L.append("[주의] 한 seed · 이 컴퓨터의 NumPy 구현에서 얻은 결과다. test 는 학습·선택을 마친 뒤 조건마다 한 번만 평가했다. 두 모델은 서로의 가중치나 중간 신호를 쓰지 않았다.")
    return "\n".join(L) + "\n"


# ======================================================================
# 메뉴
# ======================================================================
def run_comparison() -> int:
    t_program = time.perf_counter_ns()
    try:
        validate_settings()
    except V24Error as exc:
        say(f"\n[설정 오류] {exc}")
        return 2
    say(f"\n[설정] SEED {SEED} · EPOCHS {EPOCHS} · BATCH_SIZE {BATCH_SIZE} · EVAL_BATCH {EVAL_BATCH} · ETA_HIDDEN {ETA_HIDDEN:g} · ETA_HEAD {ETA_HEAD:g} · "
        f"TRANSFER_BLOCK {TRANSFER_BLOCK} · float64 · BLAS 스레드 1 · NumPy {np.__version__}")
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
        say(f"\n[저장 위치 오류] {script_dir() / 'runs_v24'} 에 결과 폴더를 만들 수 없다 ({exc}). .py 를 쓰기 가능한 폴더로 옮겨 다시 실행한다.")
        return 1
    try:
        return ex.run()
    except KeyboardInterrupt:
        say("\n[중단] 저장 중 Ctrl+C — 결과 폴더에 일부만 남았을 수 있다.")
        return 130


def interactive_menu() -> int:
    say(f"\n{PROGRAM} {VERSION} — MNIST 단순 FCL (784 → 128 → 64 → 32 → 10)")
    say("  1. P·N 분리 전파와 표준 BP의 정확도·학습 시간 비교 실행")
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
        say(f"NumPy 가 없다 — 자동으로 설치하지 않는다.\n  {_NUMPY_ERROR}\n  설치: pip install numpy")
        return 2
    return interactive_menu()


if __name__ == "__main__":
    sys.exit(main())
