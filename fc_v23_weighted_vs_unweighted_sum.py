#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fc_v23_weighted_vs_unweighted_sum.py (버전 23.0.0)

같은 단순 완전연결망 (784 → ReLU 128 → ReLU 64 → ReLU 32 → 출력 10 → softmax, 편향 없음) 두 벌을 같은 초기값에서 따로 학습하고,
역방향 층간 전달 규칙 하나만 바꿨을 때 은닉층 교정 신호가 어떻게 달라지는지 비교한다.
  A_WEIGHTED  각 시냅스가 교정 신호에 자기 가중치를 곱하고, 받는 뉴런이 부호별로 더한다 (간선별 곱셈 → 간선별 부호 분리 → 합산).
  B_SUM       각 시냅스가 교정 신호를 그대로 보내고, 받는 뉴런이 부호별로 더한다 (현재 층 P·N 의 표본별 합을 이전 층 활성 뉴런에 그대로).
순방향 · 출력 오차 · 시냅스 수정 (Gp = Pᵀ·H/b, Gn = Nᵀ·H/b, G = Gp − Gn, W += η·G) · 학습 순서 · 평가는 두 조건이 같은 함수다.
두 조건 모두 W1~W4 를 같은 절차로 갱신한다 (동결·0 대입·채널 복사·작은 값 제거 없음). 은닉층이 실제로 변하는지는 측정 결과다.

[필요] Python 3.9 이상 · NumPy (자동으로 설치하지 않는다: pip install numpy)
[실행] PyCharm 에서 인자 없이 Run → 메뉴 1 (또는 Enter). 그 뒤에는 묻지 않고
       데이터 준비 → 짧은 검산 → A·B 학습·검증 → 최종 test → 결과 저장·ZIP 까지 진행한다.
       epoch 수는 아래 EPOCHS 하나만 바꾼다 (기본 10). 결과: 이 .py 옆 runs_v23\\run_<날짜_시각>\\ 와 같은 이름의 ZIP.
[MNIST] 읽기만 한다 (내려받지 않는다). .py 옆 data\\mnist → C:\\Users\\ginok\\PyCharmMiscProject\\data\\mnist 의 mnist_uint8.npz,
       없으면 그 두 폴더와 C:\\Users\\ginok\\PyCharmMiscProject\\mnist_cach\\MNIST\\raw 의 공식 IDX gzip 네 파일.
       모두 없을 때만 폴더를 한 번 묻는다. 임의 생성 자료로 대신 학습하지 않는다.
[계산] CPU float64 · BLAS 1 스레드 · 표본은 행, 뉴런은 열, W_l[j, i] = 이전 층 i → 현재 층 j
   순방향  H0 = X, Z_l = H_(l−1)·W_lᵀ, H_l = max(Z_l, 0), M_l = (Z_l > 0) (l = 1, 2, 3), logits = H3·W4ᵀ, p = softmax,
           D4 = onehot(y) − p, P4 = max(D4, 0), N4 = max(−D4, 0) (출력에서 한 번만 나눈다)
   수정    l = 4, 3, 2, 1: Gp = Pᵀ·H_(l−1)/b, Gn = Nᵀ·H_(l−1)/b, G_l = Gp − Gn; 모든 G 를 갱신 전 상태로 구한 뒤 W_l += η_l·G_l
   전달 A  cp = P·W, cn = −N·W (간선별, 축 [표본, 보내는 j, 받는 i]) → P_prev = (Σ_j max(cp,0) + Σ_j max(cn,0))⊙M,
           N_prev = (Σ_j max(−cp,0) + Σ_j max(−cn,0))⊙M — 행렬곱 없이, j 를 블록으로 나눠 누적
   전달 B  P_prev = (Σ_j P)⊙M, N_prev = (Σ_j N)⊙M (가중치의 크기·부호를 쓰지 않는다; 표본끼리 합치지 않는다)
   초기값  W_l[j] = (2·비트 − 1)/√n_in (비트 = PCG64(SeedSequence([SEED, 19, l, j]))), W4 = default_rng([SEED, 9090, 32]) 정규 × 0.01/√32
   자료    공식 train 60,000 → 학습 50,000 · dev 10,000 (클래스 비례, default_rng([SEED, 107])) · epoch e 순서 default_rng([SEED, 1010, e, 11])
[검산 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것]
  한 것 (Linux 컨테이너 · CPU 4 코어 · Python 3.13 · NumPy 2.5 · BLAS 1 스레드):
   · 매 실행 학습 전 합성 검산 19 항목 통과: 가. 요청서 예시 3 (A → [[0.48, 0.42]] / [[0.12, 0]], B → [[0.6, 0.6]] 두 채널,
     B 두 번째 예시 → [[0.8, 0]] / [[0.3, 0]]) · A 의 0·음수 간선과 비활성 수신 3 · 간선별 반복문 대조 2 와 전달 함수 소스 검사 2
     (@·dot·matmul·einsum 없음, B 는 P·N·M 만 받음) · 작은 무작위 망 전체 5 · 중앙 차분 기울기 1 · 갱신식·상태 독립 3.
     일부러 틀린 함수 9 가지 (A: cp·cn 을 더한 뒤 나눔 · 마스크 누락 · |W| 사용 · 행렬곱 사용 · 전달 뒤 P−N 재분리 /
     B: 표본끼리 합침 · 마스크 누락 / 요청을 b 로 두 번 나눔 / 갱신 클리핑) 는 각각 1~8 항목에서 잡혔다.
   · 합성 숫자 자료 (공식 MNIST 형식 IDX gzip · npz, 60,000 / 10,000 장 — 공식 MNIST 아님) 로 인자 없이 메뉴 → 끝까지:
     기본 EPOCHS 10 (Enter) 약 2 분 · 학습 전 검산 53/53 (나. 실제 첫 배치 17 포함) · epoch 1 첫 실제 갱신 = 검산 갱신 (비트 단위) ·
     결과 파일 9 개 · CSV BOM · 폴더 밖 같은 이름 ZIP · 같은 입력으로 두 번 실행한 선택 모델이 비트 단위로 같음.
     epoch 당 순수 학습 A 약 7.9~9.0 초 · B 약 3.2~3.5 초 (이 CPU 값). 합성 자료에서 B 의 W2·W3 변화는 정확히 0, W1 은 상대 2e-14 정도,
     H3 는 6e-14 정도였고 W4 만 학습됐다 (합성 자료라 정확도 수치 자체는 의미가 없다).
   · 오류 경로: 메뉴 잘못된 입력 · 데이터 없음 → 폴더 한 번 입력 (Enter = 종료 · IDX 폴더) · 0~1 로 나눈 npz → 한국어 안내 ·
     검산 실패 (A 마스크를 뺀 사본) → 항목과 오차 저장 뒤 학습 없이 종료 · 비유한 값 (ETA_HEAD = 1e300 사본) → 조건·epoch·배치·원인 기록 ·
     Ctrl+C → 멈춘 위치와 지금까지의 결과·ZIP 저장 · 참고값 불일치 경고 표시 (자료를 표준으로 가정한 시험).
  하지 못한 것: 공식 MNIST 로 실행 (이 환경에 없고 내려받지 않았다) — 요청서의 첫 16 장 참고값 대조는 사용자 PC 에서 처음 실행된다.
     분할·셔플·초기값·순방향은 v22 와 같은 규칙이고 A 의 첫 갱신은 v22 의 첫 갱신과 수학적으로 같다 (참고값도 같은 수). B 의 W1~W3 처럼
     0 근처인 값은 더하는 순서에 따라 다를 수 있다. Windows·PyCharm 화면은 직접 보지 못했다.
"""
from __future__ import annotations

# ======================================================================
# 기본 설정 — 장기 실행은 EPOCHS 만 바꾼다
# ======================================================================
SEED = 20251011
EPOCHS = 10               # 두 조건에 공통 적용. 장기 실행 시 이 상수만 변경
BATCH_SIZE = 16
EVAL_BATCH = 256
ETA_HIDDEN = 0.001        # W1~W3
ETA_HEAD = 0.01           # W4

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
import struct
import sys
import textwrap
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any, Sequence

try:
    import numpy as np
except ImportError as _exc:                # main() 에서 설치 방법을 안내한다 (자동으로 설치하지 않는다)
    np = None  # type: ignore[assignment]
    _NUMPY_ERROR = str(_exc)
else:
    _NUMPY_ERROR = ""

VERSION = "23.0.0"
PROGRAM = "fc_v23_weighted_vs_unweighted_sum"
DIMS = (784, 128, 64, 32, 10)                 # 픽셀 → 은닉 1·2·3 → 숫자 출력
MATS = ("W1", "W2", "W3", "W4")               # W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32]
CONDITIONS = ("A_WEIGHTED", "B_SUM")
CA, CB = CONDITIONS
WEIGHTED = {CA: True, CB: False}
SHORT = {CA: "A", CB: "B"}
DEST = {"W1": "H1", "W2": "H2", "W3": "H3", "W4": "출력"}   # 각 행렬의 받는 쪽 (교정 신호 P·N 이 머무는 층)
N_TRAIN_ALL, N_TEST, N_DEV = 60000, 10000, 10000
ATOL, RTOL = 1e-12, 1e-10                     # 실수 수식 비교 (float64 np.allclose 기본)
REF_ATOL, REF_RTOL = 1e-12, 1e-6              # 반올림된 참고값 대조
SMALL_REF = 1e-12                             # B 은닉층 참고값처럼 0 근처인 값: 둘 다 이 값 이하인지만 본다
TRANSFER_BLOCK = 8                            # A 전달에서 보내는 뉴런 j 를 이만큼씩 묶어 누적한다 (메모리·속도)
H3_PROBE = 256                                # dev 앞 256 장의 H3 를 초기와 비교한다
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
# 요청서의 첫 16 장 참고값 (같은 로컬 MNIST 원본 순서 · 기본 설정). 결과로 쓰지 않고 대조만 한다 (합격 기준 아님).
# B 의 W1~W3 처럼 0 근처인 값은 정확히 맞을 필요가 없다 (둘 다 SMALL_REF 이하인지 함께 적는다).
FIRST_BATCH_REF: dict[str, Any] = {
    "first5_train_indices": [12157, 5407, 29337, 58992, 2150],
    "labels": [5, 7, 1, 4, 8, 8, 5, 9, 7, 9, 1, 8, 0, 4, 6, 0],
    "ce": 2.30258028901294,
    "correct": 2,
    "dW_fro": {CA: {"W1": 9.643577373023e-06, "W2": 4.207185726642e-06, "W3": 2.997602994664e-06, "W4": 1.754189719068e-03},
               CB: {"W1": 1.565639593495e-15, "W2": 0.0, "W3": 0.0, "W4": 1.754189719068e-03}},
}
SMALL_REF_ITEMS = {(CB, "W1"), (CB, "W2"), (CB, "W3")}


# ======================================================================
# 공통 도구
# ======================================================================
class V23Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류."""


class DataError(V23Error):
    """입력 자료를 찾지 못했거나 형식이 맞지 않는다."""


class CheckFailed(V23Error):
    """학습 전 수식 검산 실패 — 실패 항목을 저장하고 학습하지 않는다."""


class NonFinite(V23Error):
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
    for name, v in (("EPOCHS", EPOCHS), ("BATCH_SIZE", BATCH_SIZE), ("EVAL_BATCH", EVAL_BATCH)):
        if not (is_int(v) and v >= 1):
            errs.append(f"{name} = {v!r} (1 이상의 정수)")
    for name, v in (("ETA_HIDDEN", ETA_HIDDEN), ("ETA_HEAD", ETA_HEAD)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            errs.append(f"{name} = {v!r} (0 이상의 유한한 수)")
    if errs:
        raise V23Error("파일 맨 위 설정 값이 올바르지 않다: " + "; ".join(errs))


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
# 분할 · 순서 · 초기값 (v22 와 같은 규칙)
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
# 핵심 계산 — 순방향·손실·시냅스 수정·갱신·평가는 공통, 다른 것은 층간 전달 함수뿐
# ======================================================================
def forward(Ws: Sequence[np.ndarray], X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """H0 = X · Z_l = H_(l−1) @ W_l.T · H_l = max(Z_l, 0) · M_l = (Z_l > 0) (l = 1, 2, 3) · logits = H3 @ W4.T (ReLU 없음).
    돌려주는 값: Hs = [H0, H1, H2, H3], Ms = [M1, M2, M3], logits. 현재 배치 동안만 쓴다."""
    Hs = [X]
    Ms: list[np.ndarray] = []
    h = X
    for li in range(3):
        z = h @ Ws[li].T
        Ms.append(z > 0.0)
        h = np.maximum(z, 0.0)
        Hs.append(h)
    return Hs, Ms, h @ Ws[3].T


def loss_and_delta(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """t = logits − max · exp_t = exp(t) · p = exp_t/Σexp_t · D4 = onehot(y) − p (손실을 줄이는 방향).
    CE = mean(log Σexp_t − t_y) (안정적인 log-softmax, 배치 평균). 맞힌 표본과 10 개 출력 모두 포함. (CE, D4, p) 를 돌려준다."""
    b = logits.shape[0]
    t = logits - logits.max(axis=1, keepdims=True)
    exp_t = np.exp(t)
    s = exp_t.sum(axis=1, keepdims=True)
    p = exp_t / s
    rows = np.arange(b)
    ce = float(np.mean(np.log(s[:, 0]) - t[rows, y]))
    onehot = np.zeros_like(p)
    onehot[rows, y] = 1.0
    return ce, onehot - p, p


def synapse_request(P: np.ndarray, N: np.ndarray, H_prev: np.ndarray, cap: dict[str, Any] | None = None, k: int = 0) -> np.ndarray:
    """시냅스 수정 요청 (두 조건 공통): Gp = (Pᵀ·H_prev)/b, Gn = (Nᵀ·H_prev)/b, G = Gp − Gn (b = 실제 표본 수).
    발화량의 크기는 여기 (시냅스 수정) 에서만 쓴다. G 는 이전 층으로 보내지 않는다."""
    b = H_prev.shape[0]
    Gp = (P.T @ H_prev) / b
    Gn = (N.T @ H_prev) / b
    if cap is not None:
        cap[f"Gp{k}"], cap[f"Gn{k}"] = Gp, Gn
    return Gp - Gn


def transfer_weighted(P: np.ndarray, N: np.ndarray, W: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A_WEIGHTED 층간 전달 — 간선별 곱셈과 부호별 덧셈 (축 [표본, 보내는 뉴런 j, 받는 뉴런 i]).
    cp = P·W, cn = −N·W (N 은 부호를 복원해 W 를 곱한다). 간선마다 도착한 신호가 양이면 P 쪽, 음이면 그 크기를 N 쪽으로 더한다:
    P_prev = (Σ_j max(cp, 0) + Σ_j max(cn, 0))⊙M,  N_prev = (Σ_j max(−cp, 0) + Σ_j max(−cn, 0))⊙M.
    음수 가중치는 방향을 바꾸고, 0 가중치 간선은 0 을 보낸다. cp 와 cn 을 서로 더한 뒤 나누지 않는다.
    메모리를 줄이려고 j 축을 TRANSFER_BLOCK 씩 블록으로 나눠 누적한다 (행렬곱 계열 함수를 쓰지 않는다)."""
    b, J = P.shape
    I = W.shape[1]
    p_from_cp = np.zeros((b, I))
    p_from_cn = np.zeros((b, I))
    n_from_cp = np.zeros((b, I))
    n_from_cn = np.zeros((b, I))
    for s in range(0, J, TRANSFER_BLOCK):
        Wb = W[None, s:s + TRANSFER_BLOCK, :]
        cp = P[:, s:s + TRANSFER_BLOCK, None] * Wb
        cn = -N[:, s:s + TRANSFER_BLOCK, None] * Wb
        p_from_cp += np.maximum(cp, 0.0).sum(axis=1)
        p_from_cn += np.maximum(cn, 0.0).sum(axis=1)
        n_from_cp += np.maximum(-cp, 0.0).sum(axis=1)
        n_from_cn += np.maximum(-cn, 0.0).sum(axis=1)
    return (p_from_cp + p_from_cn) * M, (n_from_cp + n_from_cn) * M


def transfer_sum(P: np.ndarray, N: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B_SUM 층간 전달 — 가중치의 크기와 부호를 쓰지 않는다 (W 를 받지 않는다).
    현재 층 신호의 합을 표본별·채널별로 한 번 구해 이전 층의 활성 뉴런 전체에 그대로 보낸다: P_prev = ΣP⊙M, N_prev = ΣN⊙M.
    표본끼리는 합치지 않는다."""
    return P.sum(axis=1, keepdims=True) * M, N.sum(axis=1, keepdims=True) * M


def backward(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], Ms: Sequence[np.ndarray], D4: np.ndarray, weighted: bool,
             cap: dict[str, Any] | None = None) -> list[np.ndarray]:
    """두 조건 공통 역방향: 출력에서 한 번만 P4 = max(D4, 0), N4 = max(−D4, 0) 로 나누고 l = 4, 3, 2, 1 순서로 시냅스 수정 요청을 구한다.
    l > 1 이면 현재 층의 두 배열로 이전 층의 두 배열을 모두 계산한 뒤 함께 바꾼다 (전달 함수만 조건별로 다르다). 픽셀로는 보내지 않는다.
    cap 이 있으면 (각 epoch 첫 배치 진단·검산) 층별 P·N·G·Gp·Gn 을 담는다 — 추가 계산은 하지 않는다."""
    P = np.maximum(D4, 0.0)
    N = np.maximum(-D4, 0.0)
    Gs: list[np.ndarray] = [None, None, None, None]  # type: ignore[list-item]
    for li in (3, 2, 1, 0):
        k = li + 1
        Gs[li] = synapse_request(P, N, Hs[li], cap, k)
        if cap is not None:
            cap[f"P{k}"], cap[f"N{k}"], cap[f"G{k}"] = P, N, Gs[li]
        if li > 0:
            if weighted:
                P, N = transfer_weighted(P, N, Ws[li], Ms[li - 1])
            else:
                P, N = transfer_sum(P, N, Ms[li - 1])
    return Gs


def eta_of(li: int) -> float:
    return ETA_HEAD if li == 3 else ETA_HIDDEN


def update_matrix(W: np.ndarray, G: np.ndarray, eta: float) -> None:
    """W ← W + η·G (제자리). 클리핑·부호 고정·0 고정·가지치기 없음 — 0 을 지나 부호가 바뀔 수 있다."""
    W += eta * G


def apply_update(Ws: Sequence[np.ndarray], Gs: Sequence[np.ndarray]) -> None:
    """모든 층의 G 를 갱신 전 상태에서 구한 뒤 한꺼번에 W_l += η_l·G_l (η_hidden: W1~W3, η_head: W4). 두 조건 공통."""
    for li in range(4):
        update_matrix(Ws[li], Gs[li], eta_of(li))


def train_step(Ws: list[np.ndarray], X: np.ndarray, y: np.ndarray, weighted: bool, cap: dict[str, Any] | None = None) -> tuple[float, np.ndarray]:
    """학습 한 배치 (두 조건 공통) = 순방향 → 손실 → 역방향 (전달만 조건별) → 갱신. 갱신 직전 예측의 CE 와 logits 를 돌려준다.
    이 구간만 순수 학습 시간으로 잰다."""
    Hs, Ms, logits = forward(Ws, X)
    ce, D4, _ = loss_and_delta(logits, y)
    Gs = backward(Ws, Hs, Ms, D4, weighted, cap)
    if cap is not None:
        cap["Ms"] = Ms
    apply_update(Ws, Gs)
    return ce, logits


def evaluate(Ws: Sequence[np.ndarray], X: np.ndarray, y: np.ndarray, probe: int = H3_PROBE) -> dict[str, Any]:
    """평가 (갱신 없음): EVAL_BATCH 씩 순방향 → 평균 CE · 정확도 · 예측. 앞 probe 장의 H3 를 그대로 돌려준다 (평가 중 얻은 값 재사용)."""
    n = int(len(y))
    pred = np.empty(n, dtype=np.int64)
    ce_sum = 0.0
    h3: list[np.ndarray] = []
    got = 0
    for s in range(0, n, EVAL_BATCH):
        yb = y[s:s + EVAL_BATCH]
        Hs, _, logits = forward(Ws, X[s:s + EVAL_BATCH])
        if got < probe:
            take = min(probe - got, len(yb))
            h3.append(Hs[3][:take].copy())
            got += take
        t = logits - logits.max(axis=1, keepdims=True)
        ce_sum += float(np.sum(np.log(np.exp(t).sum(axis=1)) - t[np.arange(len(yb)), yb]))
        pred[s:s + len(yb)] = logits.argmax(axis=1)
    correct = pred == y
    k = int(np.count_nonzero(correct))
    return {"accuracy": k / n, "ce": ce_sum / n, "n_correct": k, "pred": pred, "correct": correct,
            "h3_probe": np.concatenate(h3) if h3 else np.zeros((0, DIMS[3]))}


def neuron_spread(V: np.ndarray, M: np.ndarray | None) -> float | None:
    """표본마다 활성 뉴런 (M) 사이 V 의 표준편차 → 활성 뉴런이 2 개 이상인 표본의 평균. 뉴런마다 다른 교정량이 생겼는지 보는 진단값."""
    if M is None:
        M = np.ones(V.shape, dtype=bool)
    n = M.sum(axis=1)
    ok = n >= 2
    if not ok.any():
        return None
    nn = np.maximum(n, 1)
    mean = np.where(M, V, 0.0).sum(axis=1) / nn
    var = (np.where(M, V - mean[:, None], 0.0) ** 2).sum(axis=1) / nn
    return float(np.sqrt(var[ok]).mean())


def first_batch_stats(cap: dict[str, Any], Ws_old: Sequence[np.ndarray], Ws_new: Sequence[np.ndarray]) -> dict[str, dict[str, Any]]:
    """한 배치에서 실제 학습 중 얻은 배열로 만든 층별 진단 (추가 역방향 없음). l 층의 P·N 은 W_l 의 받는 쪽 뉴런에 도착한 신호다."""
    out: dict[str, dict[str, Any]] = {}
    for li, m in enumerate(MATS):
        k = li + 1
        P, N, G, Gp, Gn = cap[f"P{k}"], cap[f"N{k}"], cap[f"G{k}"], cap[f"Gp{k}"], cap[f"Gn{k}"]
        M = cap["Ms"][li] if li < 3 else None
        S, Dn = P + N, P - N
        gp, gn, g = float(np.linalg.norm(Gp)), float(np.linalg.norm(Gn)), float(np.linalg.norm(G))
        out[m] = {"max_P_plus_N": float(S.max()), "max_abs_P_minus_N": float(np.abs(Dn).max()),
                  "both_positive": int(np.count_nonzero((P > 0) & (N > 0))), "cells": int(P.size),
                  "max_abs_G": float(np.abs(G).max()), "request_norm": float(np.linalg.norm(eta_of(li) * G)),
                  "actual_change": float(np.linalg.norm(Ws_new[li] - Ws_old[li])),
                  "Gp_fro": gp, "Gn_fro": gn, "G_fro": g, "G_over_max_GpGn": g / max(gp, gn) if max(gp, gn) > 0 else None,
                  "neuron_std_PmN": neuron_spread(Dn, M), "neuron_std_P": neuron_spread(P, M)}
    return out


def change_from_init(Ws: Sequence[np.ndarray], init: Sequence[np.ndarray]) -> dict[str, dict[str, float]]:
    out = {}
    for li, m in enumerate(MATS):
        d = float(np.linalg.norm(Ws[li] - init[li]))
        r = float(np.linalg.norm(init[li]))
        out[m] = {"fro": d, "rel": d / r if r > 0 else math.inf, "max_abs": float(np.abs(Ws[li] - init[li]).max())}
    return out


def better(correct: int, ce: float, best: dict[str, Any] | None) -> bool:
    """dev 정답 수가 많은 쪽 → 같으면 dev CE 가 낮은 쪽 → 다시 같으면 더 이른 쪽 (바꾸지 않음)."""
    if best is None:
        return True
    if correct != best["dev_correct"]:
        return correct > best["dev_correct"]
    return ce < best["dev_ce"]


# ======================================================================
# 검산 (학습 전 한 번 — 반복문 참조 구현과 기준 역전파 식은 검산에만 쓴다)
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
                           "bitwise_equal": bool(np.array_equal(a, b)),
                           "max_abs_value": float(np.nanmax(np.abs(np.concatenate([a.ravel(), b.ravel()]))))}
    if md > 0:
        k = int(np.flatnonzero(~finite)[0]) if not finite.all() else int(diff.argmax())
        loc = np.unravel_index(k, diff.shape)
        out.update(at=[int(v) for v in loc], value=float(a[loc]), reference=float(b[loc]))
    return out


def _loop_weighted(P: np.ndarray, N: np.ndarray, W: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A 전달의 간선별 반복문 참조 (검산 전용): 간선 (j → i) 마다 P[j]·W[j,i] 와 −N[j]·W[j,i] 를 만들고 부호대로 나눠 더한다."""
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


def _loop_sum(P: np.ndarray, N: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B 전달의 반복문 참조 (검산 전용): 표본마다 현재 층 P·N 의 합을 활성 수신 뉴런에 그대로."""
    b, I = M.shape
    Pp, Nq = np.zeros((b, I)), np.zeros((b, I))
    for s in range(b):
        sp, sn = math.fsum(float(v) for v in P[s]), math.fsum(float(v) for v in N[s])
        for i in range(I):
            if M[s, i]:
                Pp[s, i], Nq[s, i] = sp, sn
    return Pp, Nq


FORBIDDEN_CALLS = {"dot", "matmul", "einsum", "tensordot", "inner", "vdot", "outer", "kron"}


def transfer_source_report() -> dict[str, Any]:
    """두 전달 함수의 소스 (주석·문자열 제외, 문법 트리) 에 @ · dot · matmul · einsum 등이 없는지와 매개변수를 본다."""
    out: dict[str, Any] = {}
    for role, fn in (("A", transfer_weighted), ("B", transfer_sum)):
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        except (OSError, TypeError, SyntaxError) as exc:
            out[role] = {"function": getattr(fn, "__name__", "?"), "available": False, "reason": f"{type(exc).__name__}: {exc}"}
            continue
        bad = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.MatMult):
                bad.append("@")
            elif isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
                if name in FORBIDDEN_CALLS:
                    bad.append(f"{name}()")
        out[role] = {"function": fn.__name__, "available": True, "forbidden_found": bad, "params": list(inspect.signature(fn).parameters)}
    return out


def synthetic_checks() -> list[dict[str, Any]]:
    """가. 합성 입력으로 본 학습에 쓰는 두 전달 함수와 공통 함수를 직접 검사한다."""
    out: list[dict[str, Any]] = []

    def add(cid: str, group: str, name: str, ok: Any, detail: str, **extra: Any) -> None:
        status = "통과" if ok is True else ("확인 못함" if ok is None else "실패")
        out.append({"id": cid, "group": group, "name": name, "status": status, "detail": detail, **extra})

    def both(cid: str, group: str, name: str, got: tuple[np.ndarray, np.ndarray], exp_p: Any, exp_n: Any) -> None:
        rp, rn = compare_arrays(got[0], exp_p), compare_arrays(got[1], exp_n)
        add(cid, group, name, rp["allclose"] and rn["allclose"],
            f"P_prev {got[0].tolist()} · N_prev {got[1].tolist()} (최대 차 P {fmt_g(rp['max_abs_diff'])} · N {fmt_g(rn['max_abs_diff'])})",
            max_abs_diff=max(rp["max_abs_diff"] or 0.0, rn["max_abs_diff"] or 0.0))

    def c1() -> None:
        g = "가. 요청서 예시"
        P, N, M = np.array([[0.6, 0.0]]), np.array([[0.0, 0.6]]), np.array([[True, True]])
        W = np.array([[0.8, 0.3], [0.2, -0.4]])
        both("ga.A", g, "A: P = [[0.6, 0]], N = [[0, 0.6]] → P_prev = [[0.48, 0.42]], N_prev = [[0.12, 0]]",
             transfer_weighted(P, N, W, M), [[0.48, 0.42]], [[0.12, 0.0]])
        both("ga.B", g, "B: 같은 입력 → P_prev = [[0.6, 0.6]], N_prev = [[0.6, 0.6]]", transfer_sum(P, N, M), [[0.6, 0.6]], [[0.6, 0.6]])
        both("ga.B2", g, "B: P = [[0.7, 0.1]], N = [[0.2, 0.1]], M = [[True, False]] → P_prev = [[0.8, 0]], N_prev = [[0.3, 0]] (두 채널 독립)",
             transfer_sum(np.array([[0.7, 0.1]]), np.array([[0.2, 0.1]]), np.array([[True, False]])), [[0.8, 0.0]], [[0.3, 0.0]])

    def c2() -> None:
        g = "가. A 의 0·음수 간선과 비활성 수신 뉴런"
        H = np.array([[2.0, 0.3, 1.7, 0.0, 4.0]])
        M = H > 0
        W = np.array([[0.8, -0.5, 0.5, -0.7, 0.0], [-0.4, 0.25, 0.25, -0.3, 0.0]])
        P, N = np.array([[0.5, 0.0]]), np.array([[0.0, 0.5]])
        got = transfer_weighted(P, N, W, M)
        both("ga.A_edges", g, "A: 양·음·0 간선 · 비활성 수신 → P_prev = [[0.6, 0, 0.25, 0, 0]], N_prev = [[0, 0.375, 0.125, 0, 0]]",
             got, [[0.6, 0.0, 0.25, 0.0, 0.0]], [[0.0, 0.375, 0.125, 0.0, 0.0]])
        ok = bool(got[0][0, 3] == 0.0 and got[1][0, 3] == 0.0 and got[0][0, 4] == 0.0 and got[1][0, 4] == 0.0)
        add("ga.A_zero", g, "A: 비활성 수신 뉴런 (열 3) 과 W = 0 인 간선만 받는 뉴런 (열 4) 은 0", ok,
            f"열 3: P {got[0][0, 3]} · N {got[1][0, 3]} / 열 4: P {got[0][0, 4]} · N {got[1][0, 4]}")
        r = compare_arrays(got[0] - got[1], ((P - N) @ W) * M)
        add("ga.A_identity", g, "A: P_prev − N_prev = ((P − N)·W)⊙M (항등식, 학습 경로 밖)", r["allclose"], f"최대 차 {fmt_g(r['max_abs_diff'])}", **r)

    def c3() -> None:
        g = "가. 간선별 반복문 대조"
        rng = np.random.default_rng([SEED, 2302])                          # 검산 전용 난수 (학습 순서·초기값과 무관)
        b, J, I = 3, 13, 7                                                  # J = 13: 블록 (TRANSFER_BLOCK) 의 나머지도 검사
        W = np.where(rng.uniform(size=(J, I)) < 0.5, -1.0, 1.0) * rng.uniform(0.1, 1.0, (J, I))
        W[rng.uniform(size=(J, I)) < 0.15] = 0.0
        P = rng.uniform(0, 1, (b, J)) * (rng.uniform(size=(b, J)) < 0.7)
        N = rng.uniform(0, 1, (b, J)) * (rng.uniform(size=(b, J)) < 0.7)
        P[1, 2] = N[1, 2] = 0.3                                             # P = N > 0 인 칸
        M = rng.uniform(size=(b, I)) < 0.7
        M[0, 0], M[2, 6] = False, True
        for cid, nm, got, ref in (("loop.A", "A: 양·음·0 간선, 비활성 수신, P = N > 0 칸이 섞인 3 표본", transfer_weighted(P, N, W, M), _loop_weighted(P, N, W, M)),
                                  ("loop.B", "B: 비활성 수신, P = N > 0 칸이 섞인 3 표본 (표본마다 따로)", transfer_sum(P, N, M), _loop_sum(P, N, M))):
            rp, rn = compare_arrays(got[0], ref[0]), compare_arrays(got[1], ref[1])
            add(cid, g, f"{nm} = 반복문 참조 (P·N 각각)", rp["allclose"] and rn["allclose"],
                f"최대 차 P {fmt_g(rp['max_abs_diff'])} · N {fmt_g(rn['max_abs_diff'])}", max_abs_diff=max(rp["max_abs_diff"], rn["max_abs_diff"]))
        rep = transfer_source_report()
        a, bb = rep.get("A", {}), rep.get("B", {})
        if not (a.get("available") and bb.get("available")):
            add("src.forbidden", g, "전달 함수 소스에 @·dot·matmul·einsum 이 없다", None, f"소스를 읽지 못했다: {rep}")
        else:
            add("src.forbidden", g, "전달 함수 소스에 @·dot·matmul·einsum 이 없다 (문법 트리 검사)", not a["forbidden_found"] and not bb["forbidden_found"],
                f"A {a['forbidden_found'] or '없음'} · B {bb['forbidden_found'] or '없음'}")
            add("src.B_params", g, "B 전달 함수는 P, N, M 만 받는다 (W 를 받지 않는다)", bb["params"] == ["P", "N", "M"], f"매개변수 {bb['params']} · A {a['params']}")

    def tiny_net(seed: int, B: int) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        rng = np.random.default_rng([SEED, 2303, seed])
        dims = (9, 7, 6, 5, 4)
        Ws = []
        for l in range(4):
            W = rng.standard_normal((dims[l + 1], dims[l])) * 0.8
            W[rng.uniform(size=W.shape) < 0.15] = 0.0
            Ws.append(W)
        X = rng.uniform(0.0, 1.0, (B, dims[0])) * (rng.uniform(size=(B, dims[0])) < 0.8)
        return Ws, X, rng.integers(0, dims[-1], B)

    def c4() -> None:
        g = "가. 작은 무작위 망 전체 (공통 역방향)"
        worst = {"A_loop": 0.0, "A_PmN_D": 0.0, "A_G_ref": 0.0, "B_sum": 0.0, "B_P3": 0.0}
        ok = {k: True for k in worst}
        for s, B in ((1, 5), (2, 1), (3, 3)):
            Ws, X, y = tiny_net(s, B)
            Hs, Ms, logits = forward(Ws, X)
            _, D4, p = loss_and_delta(logits, y)
            cA: dict[str, Any] = {}
            cB: dict[str, Any] = {}
            GA = backward(Ws, Hs, Ms, D4, True, cA)
            backward(Ws, Hs, Ms, D4, False, cB)
            Pl, Nl = np.where(D4 > 0, D4, 0.0), np.where(D4 < 0, -D4, 0.0)         # A 의 층별 P·N 각각 = 간선별 반복문 참조
            for li in (3, 2, 1, 0):
                k = li + 1
                for a, bref in ((cA[f"P{k}"], Pl), (cA[f"N{k}"], Nl)):
                    r = compare_arrays(a, bref)
                    ok["A_loop"] = ok["A_loop"] and r["allclose"]
                    worst["A_loop"] = max(worst["A_loop"], r["max_abs_diff"])
                if li > 0:
                    Pl, Nl = _loop_weighted(Pl, Nl, Ws[li], Ms[li - 1])
            D = D4
            for li in (3, 2, 1, 0):
                k = li + 1
                for key, a, bref in (("A_PmN_D", cA[f"P{k}"] - cA[f"N{k}"], D), ("A_G_ref", GA[li], (D.T @ Hs[li]) / B)):
                    r = compare_arrays(a, bref)
                    ok[key] = ok[key] and r["allclose"]
                    worst[key] = max(worst[key], r["max_abs_diff"])
                if li > 0:
                    D = (D @ Ws[li]) * Ms[li - 1]
            target = (1.0 - p[np.arange(B), y])[:, None] * Ms[2]
            for ch in ("P", "N"):
                r = compare_arrays(cB[f"{ch}3"], target)
                ok["B_P3"] = ok["B_P3"] and r["allclose"]
                worst["B_P3"] = max(worst["B_P3"], r["max_abs_diff"])
                for kf, kt, M in ((3, 2, Ms[1]), (2, 1, Ms[0])):
                    ref = _loop_sum(cB[f"P{kf}"], cB[f"N{kf}"], M)[0 if ch == "P" else 1]
                    r = compare_arrays(cB[f"{ch}{kt}"], ref)
                    ok["B_sum"] = ok["B_sum"] and r["allclose"]
                    worst["B_sum"] = max(worst["B_sum"], r["max_abs_diff"])
        names = {"A_loop": "A: 공통 역방향의 층별 P·N 각각 = 간선별 반복문 (합쳐 다시 나누지 않음)", "A_PmN_D": "A: 층별 P − N = 기준 역전파 D", "A_G_ref": "A: 층별 G = 기준 G_ref = Dᵀ·H/b",
                 "B_P3": "B: P3 = N3 = (1 − p_y)·M3", "B_sum": "B: H2·H1 의 P·N = 이전 층 합 × 마스크"}
        for key, nm in names.items():
            add(f"net.{key}", g, nm + " (배치 5·1·3, 0 간선 포함)", ok[key], f"최대 차 {fmt_g(worst[key])}", max_abs_diff=worst[key])

    def c5() -> None:
        g = "가. 시냅스 수정 = 교차엔트로피 기울기 (A)"
        rng = np.random.default_rng([SEED, 2304])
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
        _, D4, _ = loss_and_delta(logits, y)
        GA = backward(Ws, Hs, Ms, D4, True)
        eps, worst = 1e-6, 0.0
        for l in range(4):
            for idx in np.ndindex(*Ws[l].shape):
                Wa = [w.copy() for w in Ws]
                Wm = [w.copy() for w in Ws]
                Wa[l][idx] += eps
                Wm[l][idx] -= eps
                num = (loss_and_delta(forward(Wa, X)[2], y)[0] - loss_and_delta(forward(Wm, X)[2], y)[0]) / (2 * eps)
                worst = max(worst, abs(float(GA[l][idx]) + num))
        add("fd.A", g, "A 의 G = −∂CE/∂W (중앙 차분 h = 1e-6, 네 행렬 전 원소)", worst < 1e-7, f"최대 차 {fmt_g(worst)} (허용 1e-7)", max_abs_diff=worst)

    def c6() -> None:
        g = "가. 갱신식 · 상태 독립"
        rng = np.random.default_rng([SEED, 2305])
        dims = (6, 5, 4, 3, 3)
        Ws = [rng.uniform(-20.0, 20.0, (dims[l + 1], dims[l])) for l in range(4)]
        for w in Ws:
            w[0, 0] = 0.0
        Gs = [rng.uniform(-5000.0, 5000.0, w.shape) for w in Ws]
        expect = [Ws[l] + (ETA_HEAD if l == 3 else ETA_HIDDEN) * Gs[l] for l in range(4)]
        got = [w.copy() for w in Ws]
        apply_update(got, Gs)
        worst = max(float(np.abs(a - b).max()) for a, b in zip(got, expect))
        add("upd.rule", g, "W_l += η_l·G_l (W1~W3 η_hidden, W4 η_head; 큰 값·0 간선에서도 자르지 않는다)", all(np.array_equal(a, b) for a, b in zip(got, expect)),
            f"|W| ≤ 20 · |G| ≤ 5000 에서 최대 차 {fmt_g(worst)}", max_abs_diff=worst)
        W = np.array([[1e-4, -1e-4, 0.0]])
        update_matrix(W, np.array([[-1.0, 1.0, 1.0]]), ETA_HIDDEN)
        add("upd.sign", g, "가중치는 0 을 지나 부호가 바뀌고, 0 인 가중치도 0 을 벗어난다", bool(W[0, 0] < 0.0 < W[0, 1] and W[0, 2] != 0.0),
            f"[1e-4, −1e-4, 0] + {ETA_HIDDEN:g}·[−1, 1, 1] → {W.tolist()}")
        base = [rng.standard_normal((dims[l + 1], dims[l])) for l in range(4)]
        A = [w.copy() for w in base]
        Bm = [w.copy() for w in base]
        shared = any(np.shares_memory(a, b) for a in A for b in Bm)
        hB = sha256_array(*Bm)
        X = rng.uniform(0.0, 1.0, (4, dims[0]))
        y = rng.integers(0, dims[-1], 4)
        train_step(A, X, y, True)
        add("indep", g, "깊은 복사한 두 모델: 한쪽을 학습해도 다른 쪽은 바뀌지 않는다", (not shared) and sha256_array(*Bm) == hB and sha256_array(*A) != hB,
            f"메모리 공유 {shared} · 다른 쪽 해시 그대로 {sha256_array(*Bm) == hB}")

    for cid, group, fn in (("c1", "가. 요청서 예시", c1), ("c2", "가. A 의 0·음수 간선과 비활성 수신 뉴런", c2), ("c3", "가. 간선별 반복문 대조", c3),
                           ("c4", "가. 작은 무작위 망 전체 (공통 역방향)", c4), ("c5", "가. 시냅스 수정 = 교차엔트로피 기울기 (A)", c5),
                           ("c6", "가. 갱신식 · 상태 독립", c6)):
        try:
            fn()
        except Exception as exc:                                            # noqa: BLE001 — 검산 코드의 예외도 실패로 기록한다
            add(f"{cid}.exception", group, "검산 실행 중 예외", False, f"{type(exc).__name__}: {exc}")
    return out


def ref_row(item: str, computed: Any, reference: Any, kind: str, applicable: bool) -> dict[str, Any]:
    """kind: exact (정수·목록) · close (rtol 1e-6) · small (0 근처 값 — 정확한 일치 불필요, 둘 다 SMALL_REF 이하인지만)."""
    row: dict[str, Any] = {"item": item, "computed": computed, "reference": reference, "kind": kind}
    if not applicable:
        row["result"] = "적용 안 됨"
        return row
    if kind == "exact":
        ok = computed == reference
        row["result"] = "일치" if ok else "불일치 (경고)"
    elif kind == "close":
        ok = bool(np.isclose(float(computed), float(reference), rtol=REF_RTOL, atol=REF_ATOL))
        row["rel_diff"] = abs(float(computed) - float(reference)) / abs(float(reference)) if reference else None
        row["result"] = "일치" if ok else "불일치 (경고)"
    else:
        ok = abs(float(computed)) <= SMALL_REF and abs(float(reference)) <= SMALL_REF
        row["result"] = ("작은 값 — 둘 다 " + f"{SMALL_REF:g} 이하" + (" (같음)" if float(computed) == float(reference) else " (정확한 일치 불필요)")) if ok \
            else f"작은 값 — {SMALL_REF:g} 를 넘음 (경고)"
    row["match"] = bool(ok)
    return row


def first_batch_check(init: Sequence[np.ndarray], X1: np.ndarray, y1: np.ndarray, idx: np.ndarray,
                      data: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[np.ndarray]]]:
    """나. 공통 초기값과 실제 첫 미니배치의 복사본으로 딱 한 번:
    A — D4 에서 시작한 기준식 (D_prev = (D·W)⊙M, G_ref = Dᵀ·H/b) 과 모든 층의 P − N · G 대조.
    B — P3·N3 를 (1 − p_y)·M3 와, H2·H1 의 P·N 을 이전 층 합 × 마스크와 대조. 두 방식의 첫 갱신 W4 비교.
    검산용 임시 가중치는 버린다 (본 학습은 원래 초기값과 첫 배치부터)."""
    b = len(y1)
    rows = np.arange(b)
    Ws = [np.array(w, dtype=np.float64, copy=True) for w in init]
    Hs, Ms, logits = forward(Ws, X1)
    ce, D4, p = loss_and_delta(logits, y1)
    one_minus_py = 1.0 - p[rows, y1]
    cap = {CA: {"Ms": Ms}, CB: {"Ms": Ms}}
    G = {CA: backward(Ws, Hs, Ms, D4, True, cap[CA]), CB: backward(Ws, Hs, Ms, D4, False, cap[CB])}
    checks: list[dict[str, Any]] = []

    def add(cid: str, layer: str, name: str, r: dict[str, Any]) -> None:
        checks.append({"id": cid, "group": "나. 실제 첫 배치", "layer": layer, "name": name, "status": "통과" if r["allclose"] else "실패",
                       "detail": f"최대 절대 차 {fmt_g(r['max_abs_diff'])} (np.allclose atol {ATOL:g} · rtol {RTOL:g})", **r})

    D = D4
    for li in (3, 2, 1, 0):
        k, m = li + 1, MATS[li]
        add(f"fb.A.{m}.PmN_D", m, f"A {m} 쪽 ({DEST[m]}) P − N 대 기준 D", compare_arrays(cap[CA][f"P{k}"] - cap[CA][f"N{k}"], D))
        add(f"fb.A.{m}.G_ref", m, f"A {m} 의 G 대 기준 G_ref = Dᵀ·H/b", compare_arrays(G[CA][li], (D.T @ Hs[li]) / b))
        if li > 0:
            D = (D @ Ws[li]) * Ms[li - 1]
    target3 = one_minus_py[:, None] * Ms[2]
    add("fb.B.P3", "W3", "B 의 P3 대 (1 − p_y)·M3", compare_arrays(cap[CB]["P3"], target3))
    add("fb.B.N3", "W3", "B 의 N3 대 (1 − p_y)·M3", compare_arrays(cap[CB]["N3"], target3))
    for kf, kt, M in ((3, 2, Ms[1]), (2, 1, Ms[0])):
        ref = _loop_sum(cap[CB][f"P{kf}"], cap[CB][f"N{kf}"], M)
        add(f"fb.B.P{kt}", MATS[kt - 1], f"B 의 P{kt} 대 이전 층 P{kf} 합 × M{kt} (반복문 참조)", compare_arrays(cap[CB][f"P{kt}"], ref[0]))
        add(f"fb.B.N{kt}", MATS[kt - 1], f"B 의 N{kt} 대 이전 층 N{kf} 합 × M{kt} (반복문 참조)", compare_arrays(cap[CB][f"N{kt}"], ref[1]))
    Wv = {c: [w.copy() for w in Ws] for c in CONDITIONS}
    for c in CONDITIONS:
        apply_update(Wv[c], G[c])
    add("fb.W4_same", "W4", "두 방식의 첫 갱신 뒤 W4 가 같다", compare_arrays(Wv[CA][3], Wv[CB][3]))
    Wt: dict[str, list[np.ndarray]] = {}
    for c in CONDITIONS:                                                    # 학습에 쓰는 train_step 이 같은 결과를 내는지
        Wc = [w.copy() for w in init]
        ce_c, _ = train_step(Wc, X1, y1, WEIGHTED[c])
        Wt[c] = Wc
        same = all(np.array_equal(a, b2) for a, b2 in zip(Wc, Wv[c])) and ce_c == ce
        checks.append({"id": f"fb.{SHORT[c]}.train_step", "group": "나. 실제 첫 배치", "layer": "전체", "name": f"{c}: 학습용 train_step 의 갱신 = 나눠 계산한 갱신",
                       "status": "통과" if same else "실패", "detail": "네 행렬 비트 단위로 같음 · 갱신 전 CE 같음" if same else "다르다"})
    stats = {c: first_batch_stats(cap[c], init, Wt[c]) for c in CONDITIONS}
    dW = {c: {m: stats[c][m]["actual_change"] for m in MATS} for c in CONDITIONS}
    correct = int(np.count_nonzero(logits.argmax(axis=1) == y1))
    std = bool(data["standard"])
    changed = changed_settings()
    applicable = std and not changed
    reason = "표준 MNIST · 기본 설정" if applicable else ("; ".join(([] if std else [f"공식 MNIST 와 다른 자료 ({data['standard_reason']})"]) +
                                                                ([f"기본 설정이 아니다 ({', '.join(changed)})"] if changed else [])))
    R = FIRST_BATCH_REF
    refrows = [ref_row("첫 원본 인덱스 5 개", [int(v) for v in idx[:5]], R["first5_train_indices"], "exact", applicable),
               ref_row("첫 배치 정답 라벨", [int(v) for v in y1], R["labels"], "exact", applicable),
               ref_row("갱신 전 CE", ce, R["ce"], "close", applicable),
               ref_row("갱신 전 정답 수", correct, R["correct"], "exact", applicable)]
    for c in CONDITIONS:
        for m in MATS:
            refrows.append(ref_row(f"{SHORT[c]} ‖W_new − W_old‖_F {m}", dW[c][m], R["dW_fro"][c][m], "small" if (c, m) in SMALL_REF_ITEMS else "close", applicable))
    fb = {"batch_indices": [int(v) for v in idx], "labels": [int(v) for v in y1], "ce": ce, "correct": correct, "batch_n": b,
          "one_minus_py": [float(v) for v in one_minus_py], "dW_fro": dW, "layers": stats,
          "W4_first_update_bitwise_equal": bool(np.array_equal(Wv[CA][3], Wv[CB][3])),
          "B_hidden_G_max_abs": {m: stats[CB][m]["max_abs_G"] for m in MATS[:3]},
          "reference": {"applicable": applicable, "reason": reason, "rows": refrows,
                        "tolerance": {"close": {"rtol": REF_RTOL, "atol": REF_ATOL}, "exact": "정확히 같음", "small": f"둘 다 |값| ≤ {SMALL_REF:g}"},
                        "matches": sum(1 for r in refrows if r.get("match")), "compared": sum(1 for r in refrows if "match" in r),
                        "note": "참고값은 대조만 한다 — 결과를 대체하지 않으며, 차이는 경고와 실측값으로 남긴다"}}
    return fb, checks, Wt


# ======================================================================
# 실험 (데이터 준비 뒤: 검산 → 학습·검증 → test → 저장)
# ======================================================================
class Experiment:

    def __init__(self, data: dict[str, Any], t_program: float) -> None:
        self.data = data
        self.clock = time.perf_counter
        self.t_program = t_program
        self.started = now_text()
        self.status = "진행 중"
        self.status_detail = ""
        self.stage = "준비"
        self.where: dict[str, Any] | None = None
        self.error: dict[str, Any] | None = None
        self.config: dict[str, Any] = {}
        self.env: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []
        self.layer_rows: list[dict[str, Any]] = []
        self.order_hashes: dict[int, str] = {}
        self.h3_init: dict[str, np.ndarray] = {}
        self.best: dict[str, dict[str, Any] | None] = {c: None for c in CONDITIONS}
        self.final: dict[str, Any] | None = None
        self.checks: dict[str, list[dict[str, Any]]] = {"input": list(data["checks"]), "split_init": [], "synthetic": [], "first_batch": [], "first_step": []}
        self.first_batch: dict[str, Any] | None = None
        self.first_expect: dict[str, list[np.ndarray]] | None = None
        self.times = {"checks_s": 0.0, "diag_s": 0.0, "dev_eval_s": 0.0, "test_eval_s": 0.0, "save_s": 0.0}
        self.epochs_done = 0
        self.elapsed_s = 0.0
        self.saved_ok = False
        root = script_dir() / "runs_v23"
        root.mkdir(parents=True, exist_ok=True)
        base = f"run_{local_stamp()}"
        name, k = base, 2
        while (root / name).exists() or (root / f"{name}.zip").exists():
            name, k = f"{base}_{k}", k + 1
        (root / name).mkdir()
        self.dir = (root / name).resolve()
        self.zip_path = (root / f"{name}.zip").resolve()

    # ---------------------------------------------------------------- 진입
    def run(self) -> int:
        say(f"\n[결과 폴더] {self.dir}")
        try:
            self._prepare()
            self._run_checks()
            self._epoch0()
            for e in range(1, EPOCHS + 1):
                self._epoch(e)
            self._final_test()
            self.status = "완료"
        except CheckFailed as exc:
            self.status = "미완료 — 학습 전 검산 실패 (학습하지 않음)"
            self.status_detail = str(exc)
            say("\n[검산 실패] 학습하지 않고 멈춘다. 실패 항목과 오차를 저장한다.")
        except NonFinite as exc:
            self.status = "미완료 — 유한하지 않은 값"
            self.status_detail = str(exc)
            self.error = {"kind": "NonFinite", **exc.record}
            say("\n[멈춤] 유한하지 않은 값이 나왔다. 지금까지의 결과를 저장한다.")
        except KeyboardInterrupt:
            self.status = "미완료 — 사용자 중단 (Ctrl+C)"
            self.status_detail = f"단계 '{self.stage}'" + (f" · {self.where}" if self.where else "")
            say(f"\n[중단] Ctrl+C — {self.status_detail}. 지금까지의 결과를 저장한다.")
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
                  for (a, A), (b, Bm) in ((("A", self.models[CA]), ("B", self.models[CB])), (("A", self.models[CA]), ("init", self.init)),
                                         (("B", self.models[CB]), ("init", self.init)))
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
            "format": "fc_v23/config/1", "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "created": self.started,
            "settings": {"SEED": SEED, "EPOCHS": EPOCHS, "BATCH_SIZE": BATCH_SIZE, "EVAL_BATCH": EVAL_BATCH, "ETA_HIDDEN": ETA_HIDDEN, "ETA_HEAD": ETA_HEAD,
                         "dtype": "float64", "blas_threads": 1, "transfer_block_A": TRANSFER_BLOCK, "h3_probe_dev_samples": H3_PROBE,
                         "changed_from_default": changed_settings()},
            "structure": {"dims": list(DIMS), "matrices": {m: list(w.shape) for m, w in zip(MATS, self.init)},
                          "weights": {**{m: int(w.size) for m, w in zip(MATS, self.init)}, "total": int(sum(w.size for w in self.init))},
                          "bias": "없음", "hidden": "ReLU (Z > 0 일 때만 마스크 1)", "output": "softmax · 배치 평균 교차엔트로피"},
            "conditions": {CA: "간선별 cp = P·W, cn = −N·W → 양은 P 쪽, 음은 크기를 N 쪽으로 합산 (⊙ 이전 층 마스크) — 행렬곱 없이 j 블록 누적",
                           CB: "P_prev = ΣP ⊙ M, N_prev = ΣN ⊙ M (가중치의 크기·부호 미사용, 표본별)",
                           "common": "순방향 · D4 = onehot − p · P4/N4 분리 · Gp = Pᵀ·H/b, Gn = Nᵀ·H/b, G = Gp − Gn · 모든 G 를 구한 뒤 W += η·G · 평가",
                           "order": "홀수 epoch A_WEIGHTED 먼저, 짝수 epoch B_SUM 먼저",
                           "timing": "순수 학습 = train_step (순방향·손실·역방향·갱신) 만 time.perf_counter 로 잼; 데이터 준비·검산·진단 전용 연산·평가·출력·저장 제외"},
            "data": {"source": d["source"], "array_sha256": d["identity_sha256"], "standard_mnist": d["standard"], "standard_reason": d["standard_reason"],
                     "preprocess": "[N,28,28] 또는 [N,784] → 행 우선 [N,784] → float64 → /255 한 번 · 레이블 int64 · 증강 없음",
                     "split": {"rule": "quotas = counts·10000/60000 → 내림 → (quotas − alloc) 가 큰 숫자에 1 씩 → default_rng([SEED, 107]) 로 숫자 0~9 순서",
                               "dev_counts": self.alloc.tolist(), "n_train": int(len(self.train_idx)), "n_dev": int(len(self.dev_idx)), "overlap": overlap,
                               "train_idx_sha256": sha256_array(self.train_idx), "dev_idx_sha256": sha256_array(self.dev_idx)},
                     "order": "epoch e (1 부터): train_idx[default_rng([SEED, 1010, e, 11]).permutation(50000)] — A·B 가 같은 배열·같은 배치 경계",
                     "order_sha256": self.order_hashes},
            "init": {"rule": "은닉 W_l[j] = (2·비트 − 1)/√n_in, 비트 = PCG64(SeedSequence([SEED, 19, l, j])) 의 (n_in+7)//8 바이트; W4 = default_rng([SEED, 9090, 32]) 정규 × 0.01/√32",
                     "sha256": dict(zip(MATS, init_sha)), "models_sha256": {c: dict(zip(MATS, model_sha[c])) for c in CONDITIONS}, "shares_memory": shares},
            "environment": self.env,
            "output": {"run_dir": str(self.dir), "zip": str(self.zip_path)},
        }
        write_json(self.dir / "config.json", self.config)

    def _all_pre_checks(self) -> list[dict[str, Any]]:
        return self.checks["input"] + self.checks["split_init"] + self.checks["synthetic"] + self.checks["first_batch"]

    def _save_checks(self) -> None:
        pre = self._all_pre_checks()
        write_json(self.dir / "checks.json", {
            "format": "fc_v23/checks/1", "program": PROGRAM, "version": VERSION,
            "tolerance": {"formula": {"atol": ATOL, "rtol": RTOL}, "reference": {"atol": REF_ATOL, "rtol": REF_RTOL, "small": SMALL_REF}},
            "pre_training_summary": {"total": len(pre), "passed": sum(1 for c in pre if c["status"] == "통과"),
                                     "failed": [c["id"] for c in pre if c["status"] == "실패"],
                                     "not_checked": [c["id"] for c in pre if c["status"] == "확인 못함"]},
            "input": self.checks["input"], "split_init": self.checks["split_init"], "synthetic": self.checks["synthetic"],
            "first_batch": {"checks": self.checks["first_batch"], "record": self.first_batch,
                            "note": "공통 초기값과 실제 첫 미니배치의 복사본으로 학습 전에 한 번만 했다 (epoch 마다 반복하지 않는다)"},
            "first_step_in_training": self.checks["first_step"],
        })

    # ---------------------------------------------------------------- 검산
    def _run_checks(self) -> None:
        self.stage = "학습 전 검산"
        t0 = self.clock()
        say("\n[검산] 학습 전 짧은 검산 (복사본 · 두 모델의 초기 상태·데이터 순서·순수 학습 시간에 영향 없음)")
        self.checks["synthetic"] = synthetic_checks()
        idx = epoch_order(self.train_idx, 1)[:BATCH_SIZE]
        fb, fb_checks, self.first_expect = first_batch_check(self.init, self.X_all[idx], self.y_all[idx], idx, self.data)
        self.first_batch = fb
        self.checks["first_batch"] = fb_checks
        self.times["checks_s"] = self.clock() - t0
        self._save_checks()
        groups: dict[str, list[int]] = {}
        for c in self._all_pre_checks():
            g = groups.setdefault(c["group"], [0, 0])
            g[0] += c["status"] == "통과"
            g[1] += 1
        say("  " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()) + f" ({fmt_s(self.times['checks_s'])})")
        A, B = fb["layers"][CA], fb["layers"][CB]
        say(f"  첫 배치 (공통 초기값): 정답 {fb['labels']} · 갱신 전 CE {fb['ce']:.14f} · 정답 {fb['correct']}/{fb['batch_n']}")
        say("  ‖W_new − W_old‖_F  A: " + " · ".join(f"{m} {fb['dW_fro'][CA][m]:.12e}" for m in MATS))
        say("                     B: " + " · ".join(f"{m} {fb['dW_fro'][CB][m]:.12e}" for m in MATS))
        say("  은닉층 max|P−N| (A / B): " + " · ".join(f"{DEST[m]} {fmt_g(A[m]['max_abs_P_minus_N'])} / {fmt_g(B[m]['max_abs_P_minus_N'])}" for m in ("W3", "W2", "W1"))
            + f" · 첫 갱신 W4 같음 {fb['W4_first_update_bitwise_equal']}")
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
            raise CheckFailed(f"{len(fails)} 항목 실패 — 항목과 오차는 checks.json 에 저장했다:\n" + "\n".join(lines))

    # ---------------------------------------------------------------- 학습
    def _epoch0(self) -> None:
        self.stage = "epoch 0 검증"
        t0 = self.clock()
        row: dict[str, Any] = {"epoch": 0, "first": "", "order_sha256": ""}
        preds = {}
        for c in CONDITIONS:
            ev = evaluate(self.models[c], self.X_dev, self.y_dev)
            if not math.isfinite(ev["ce"]):
                raise NonFinite(c, 0, "검증", "초기 모델의 검증 CE 가 유한하지 않다")
            self.h3_init[c] = ev["h3_probe"]
            row[c] = {"dev_accuracy": ev["accuracy"], "dev_ce": ev["ce"], "dev_correct": ev["n_correct"], "h3_max_abs_change": 0.0,
                      "h3_rel_change": 0.0, "change": change_from_init(self.models[c], self.init), "new_best": False}
            preds[c] = ev["pred"]
        self.times["dev_eval_s"] += self.clock() - t0
        row["dev_disagreements"] = int(np.count_nonzero(preds[CA] != preds[CB]))
        row["elapsed_s"] = self.clock() - self.t_program
        self.history.append(row)
        for c in CONDITIONS:
            for m in MATS:
                ch = row[c]["change"][m]
                self.layer_rows.append({"epoch": 0, "condition": c, "layer": m, "fb": None, "end": ch})
        say(f"\n[학습] epoch 1~{EPOCHS} · 배치 {BATCH_SIZE} · epoch 당 {-(-len(self.train_idx) // BATCH_SIZE):,} 배치 · 홀수 epoch A 먼저, 짝수 epoch B 먼저")
        say(f"[epoch 0] 학습 전 검증 정확도 {fmt_pct(row[CA]['dev_accuracy'])} · CE {row[CA]['dev_ce']:.4f} (두 조건 같은 초기 모델 · 예측 불일치 {row['dev_disagreements']})")
        self._save_progress()

    def _train_epoch(self, c: str, e: int, order: np.ndarray) -> dict[str, Any]:
        self.stage = f"epoch {e} {c} 학습"
        Ws = self.models[c]
        weighted = WEIGHTED[c]
        X_all, y_all = self.X_all, self.y_all
        clock = self.clock
        B = BATCH_SIZE
        n = int(len(order))
        train_s = diag_s = ce_sum = 0.0
        correct = 0
        fb: dict[str, Any] | None = None
        bi = -1
        try:
            for bi, s in enumerate(range(0, n, B)):
                idx = order[s:s + B]                                         # 데이터 준비 (시간 제외)
                X = X_all[idx]
                y = y_all[idx]
                cap: dict[str, Any] | None = None
                if bi == 0:                                                  # 첫 배치 진단 준비 (시간 제외)
                    td = clock()
                    W_old = [w.copy() for w in Ws]
                    cap = {}
                    diag_s += clock() - td
                t0 = clock()
                ce, logits = train_step(Ws, X, y, weighted, cap)             # 순방향·손실·역방향·갱신 (순수 학습 시간)
                train_s += clock() - t0
                if not math.isfinite(ce):
                    raise NonFinite(c, e, bi + 1, f"학습 배치의 평균 CE 가 유한하지 않다 ({ce})")
                ce_sum += ce * len(idx)
                correct += int(np.count_nonzero(logits.argmax(axis=1) == y))
                if bi == 0:                                                  # 첫 배치 진단 (실제 학습 배열 재사용 · 시간 제외)
                    td = clock()
                    fb = first_batch_stats(cap, W_old, Ws)
                    if e == 1:
                        self._first_step_check(c)
                    diag_s += clock() - td
        except NonFinite:
            raise
        except BaseException:
            self.where = {"condition": c, "epoch": e, "batch": bi + 1}
            raise
        self.times["diag_s"] += diag_s
        for li, W in enumerate(Ws):
            if not np.isfinite(W).all():
                raise NonFinite(c, e, "epoch 끝", f"{MATS[li]} 에 유한하지 않은 값이 있다")
        return {"train_accuracy": correct / n, "train_ce": ce_sum / n, "train_s": train_s, "n": n, "batches": bi + 1,
                "samples_per_s": n / train_s if train_s > 0 else None, "fb": fb}

    def _first_step_check(self, c: str) -> None:
        exp = (self.first_expect or {}).get(c)
        same = exp is not None and all(np.array_equal(a, b) for a, b in zip(self.models[c], exp))
        self.checks["first_step"].append({"id": f"fs.{SHORT[c]}", "group": "실제 학습 첫 갱신", "name": f"{c}: epoch 1 첫 배치의 실제 갱신 = 학습 전 검산의 갱신",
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
        t1 = self.clock()
        preds = {}
        for c in CONDITIONS:
            ev = evaluate(self.models[c], self.X_dev, self.y_dev)
            if not math.isfinite(ev["ce"]):
                raise NonFinite(c, e, "검증", "검증 CE 가 유한하지 않다")
            d3 = ev["h3_probe"] - self.h3_init[c]
            r0 = float(np.linalg.norm(self.h3_init[c]))
            res[c].update(dev_accuracy=ev["accuracy"], dev_ce=ev["ce"], dev_correct=ev["n_correct"],
                          h3_max_abs_change=float(np.abs(d3).max()) if d3.size else 0.0,
                          h3_rel_change=float(np.linalg.norm(d3)) / r0 if r0 > 0 else None,
                          change=change_from_init(self.models[c], self.init))
            preds[c] = ev["pred"]
        self.times["dev_eval_s"] += self.clock() - t1
        for c in CONDITIONS:
            nb = better(res[c]["dev_correct"], res[c]["dev_ce"], self.best[c])
            if nb:
                self.best[c] = {"epoch": e, "dev_accuracy": res[c]["dev_accuracy"], "dev_ce": res[c]["dev_ce"], "dev_correct": res[c]["dev_correct"],
                                "W": [w.copy() for w in self.models[c]]}
            res[c]["new_best"] = nb
        row = {"epoch": e, "first": first, "order_sha256": order_sha, CA: res[CA], CB: res[CB],
               "dev_disagreements": int(np.count_nonzero(preds[CA] != preds[CB])), "elapsed_s": self.clock() - self.t_program}
        self.history.append(row)
        for c in CONDITIONS:
            for m in MATS:
                self.layer_rows.append({"epoch": e, "condition": c, "layer": m, "fb": res[c]["fb"][m] if res[c]["fb"] else None, "end": res[c]["change"][m]})
        self.epochs_done = e
        self._print_epoch(row)
        self._save_progress()

    def _print_epoch(self, row: dict[str, Any]) -> None:
        e = row["epoch"]
        L = [f"\n[epoch {e}/{EPOCHS}] {row['first']} 먼저 · 순서 해시 {row['order_sha256'][:12]} · 경과 {fmt_s(row['elapsed_s'])}"]
        for c in CONDITIONS:
            r = row[c]
            ch = r["change"]
            L.append(f"  {c:<10} train {fmt_pct(r['train_accuracy'])} · CE {r['train_ce']:.4f} → 검증 {fmt_pct(r['dev_accuracy'])} · CE {r['dev_ce']:.4f} · "
                     f"학습 {r['train_s']:.2f}초" + (" · 최고 검증 갱신" if r["new_best"] else ""))
            L.append(f"  {'':<10} 초기 대비 상대 변화 " + " · ".join(f"{m} {fmt_g(ch[m]['rel'])}" for m in MATS)
                     + f" · H3 (검증 앞 {H3_PROBE} 장) 최대 변화 {fmt_g(r['h3_max_abs_change'])}")
        fa, fbb = row[CA]["fb"], row[CB]["fb"]
        if fa and fbb:
            L.append("  첫 배치 max|P−N| A / B: " + " · ".join(f"{DEST[m]} {fmt_g(fa[m]['max_abs_P_minus_N'])} / {fmt_g(fbb[m]['max_abs_P_minus_N'])}" for m in ("W3", "W2", "W1"))
                     + " · B 은닉 실제 변화 " + " · ".join(f"{m} {fmt_g(fbb[m]['actual_change'])}" for m in ("W3", "W2", "W1"))
                     + f" · 검증 예측 불일치 A·B {row['dev_disagreements']}")
        say("\n".join(L))

    def _save_progress(self) -> None:
        t0 = self.clock()
        self._write_history_csv()
        self._write_layer_csv()
        self.times["save_s"] += self.clock() - t0

    # ---------------------------------------------------------------- test
    def _final_test(self) -> None:
        self.stage = "최종 test"
        t0 = self.clock()
        Xt, yt = self.data["x_test"], self.data["y_test"]
        res = {}
        for c in CONDITIONS:
            b = self.best[c]
            ev = evaluate(b["W"], Xt, yt)                                   # 선택한 모델마다 공식 test 에 딱 한 번
            if not math.isfinite(ev["ce"]):
                raise NonFinite(c, b["epoch"], "test", "test CE 가 유한하지 않다")
            res[c] = ev
        self.times["test_eval_s"] = self.clock() - t0
        ca, cb = res[CA]["correct"], res[CB]["correct"]
        n = int(len(yt))
        both, a_only, b_only, both_wrong = (int(np.count_nonzero(ca & cb)), int(np.count_nonzero(ca & ~cb)),
                                            int(np.count_nonzero(~ca & cb)), int(np.count_nonzero(~ca & ~cb)))
        diff_pp = 100.0 * (res[CA]["accuracy"] - res[CB]["accuracy"])
        formula_pp = (a_only - b_only) * 100.0 / n
        self.final = {"test": res, "paired": {
            "n_test": n, "both_correct": both, "A_only_correct": a_only, "B_only_correct": b_only, "both_wrong": both_wrong,
            "prediction_disagreements": int(np.count_nonzero(res[CA]["pred"] != res[CB]["pred"])),
            "sum_of_four": both + a_only + b_only + both_wrong, "sum_check": both + a_only + b_only + both_wrong == n,
            "accuracy_diff_pp_A_minus_B": diff_pp, "formula_pp": formula_pp, "formula_check": abs(formula_pp - diff_pp) <= 1e-9}}

    # ---------------------------------------------------------------- 저장
    def _write_history_csv(self) -> None:
        header = ["epoch", "condition", "first_condition", "order_sha256", "train_accuracy", "train_ce", "dev_accuracy", "dev_ce", "dev_correct",
                  "h3_first256_max_abs_change", "h3_first256_rel_fro_change", "train_seconds", "samples_per_second", "new_best",
                  "dev_prediction_disagreements_A_vs_B", "elapsed_seconds"]
        rows = []
        for h in self.history:
            for c in CONDITIONS:
                x = h[c]
                rows.append([h["epoch"], c, h["first"], h["order_sha256"], x.get("train_accuracy"), x.get("train_ce"), x["dev_accuracy"], x["dev_ce"],
                             x["dev_correct"], x["h3_max_abs_change"], x["h3_rel_change"], x.get("train_s"), x.get("samples_per_s"), x["new_best"],
                             h["dev_disagreements"], h["elapsed_s"]])
        write_csv(self.dir / "history.csv", header, rows)

    def _write_layer_csv(self) -> None:
        fbk = ["max_P_plus_N", "max_abs_P_minus_N", "both_positive", "cells", "max_abs_G", "request_norm", "actual_change",
               "Gp_fro", "Gn_fro", "G_fro", "G_over_max_GpGn", "neuron_std_PmN", "neuron_std_P"]
        header = ["epoch", "condition", "layer", "receiving_side"] + [f"fb_{k}" for k in fbk] + ["end_change_from_init_fro", "end_rel_change_from_init",
                                                                                                "end_max_abs_change_from_init"]
        rows = []
        for r in self.layer_rows:
            fb = r["fb"] or {}
            rows.append([r["epoch"], r["condition"], r["layer"], DEST[r["layer"]]] + [fb.get(k) for k in fbk]
                        + [r["end"]["fro"], r["end"]["rel"], r["end"]["max_abs"]])
        write_csv(self.dir / "layer_diagnostics.csv", header, rows)

    def _train_totals(self, c: str) -> dict[str, Any]:
        per = [h[c]["train_s"] for h in self.history if h["epoch"] >= 1]
        n = sum(h[c]["n"] for h in self.history if h["epoch"] >= 1)
        tot = float(sum(per))
        return {"train_seconds_total": tot, "train_seconds_per_epoch": per, "samples": n, "samples_per_second": n / tot if tot > 0 else None}

    def _comparison(self) -> dict[str, Any]:
        conds: dict[str, Any] = {}
        last = self.history[-1] if self.history and self.history[-1]["epoch"] >= 1 else None
        for c in CONDITIONS:
            b = self.best[c]
            conds[c] = {"selected_epoch": b["epoch"] if b else None, "best_dev_accuracy": b["dev_accuracy"] if b else None,
                        "best_dev_ce": b["dev_ce"] if b else None, "last_epoch": last["epoch"] if last else None,
                        "last_dev_accuracy": last[c]["dev_accuracy"] if last else None, "last_dev_ce": last[c]["dev_ce"] if last else None,
                        "change_from_init_last_epoch": last[c]["change"] if last else None,
                        "change_from_init_selected": change_from_init(b["W"], self.init) if b else None,
                        "h3_first256_max_abs_change_last_epoch": last[c]["h3_max_abs_change"] if last else None,
                        "h3_first256_rel_change_last_epoch": last[c]["h3_rel_change"] if last else None, **self._train_totals(c)}
            if self.final:
                t = self.final["test"][c]
                conds[c].update(test_accuracy=t["accuracy"], test_ce=t["ce"], test_correct=t["n_correct"])
        ta, tb = conds[CA]["train_seconds_total"], conds[CB]["train_seconds_total"]
        diff: dict[str, Any] = {"train_seconds_A_minus_B": ta - tb, "time_ratio_A_over_B": ta / tb if tb > 0 else None,
                                "B_time_saving_percent": 100.0 * (1.0 - tb / ta) if ta > 0 else None}
        if conds[CA]["best_dev_accuracy"] is not None and conds[CB]["best_dev_accuracy"] is not None:
            diff["best_dev_accuracy_pp"] = 100.0 * (conds[CA]["best_dev_accuracy"] - conds[CB]["best_dev_accuracy"])
        if last:
            diff["last_dev_accuracy_pp"] = 100.0 * (last[CA]["dev_accuracy"] - last[CB]["dev_accuracy"])
        if self.final:
            diff["test_accuracy_pp"] = self.final["paired"]["accuracy_diff_pp_A_minus_B"]
            diff["test_ce"] = conds[CA]["test_ce"] - conds[CB]["test_ce"]
        return {
            "format": "fc_v23/comparison/1", "program": PROGRAM, "version": VERSION, "status": self.status, "status_detail": self.status_detail,
            "error": self.error, "interrupted_at": self.where, "epochs_planned": EPOCHS, "epochs_done": self.epochs_done,
            "conditions": conds, "difference_A_minus_B": diff, "paired_test": self.final["paired"] if self.final else None,
            "times_seconds": {**self.times, "program_elapsed": self.elapsed_s},
            "notes": ["한 seed · 한 초기화 · 한 PC 의 결과다 — 일반적인 우열로 해석하지 않는다.",
                      "test 는 조건마다 검증으로 고른 모델에 한 번만 적용했다.",
                      "시간은 이 구현 (A 의 전달은 간선별 곱셈·부호 분리·합산을 행렬곱 없이 j 블록으로 계산) 에서 잰 실측값이다 — 이론 연산 수의 비가 아니다."],
        }

    def _save_all(self) -> None:
        self.stage = "저장"
        t0 = self.clock()
        comp: dict[str, Any] | None = None
        try:
            self.elapsed_s = self.clock() - self.t_program
            if self.config:
                self.config["finished"] = now_text()
                self.config["status"] = self.status
                write_json(self.dir / "config.json", self.config)
            else:
                write_json(self.dir / "config.json", {"format": "fc_v23/config/1", "program": PROGRAM, "version": VERSION, "status": self.status,
                                                      "data": {"source": self.data["source"]}, "output": {"run_dir": str(self.dir), "zip": str(self.zip_path)}})
            self._save_checks()
            if self.history:
                self._write_history_csv()
                self._write_layer_csv()
            if self.final:
                ra, rb = self.final["test"][CA], self.final["test"][CB]
                yt = self.data["y_test"]
                write_csv(self.dir / "test_predictions.csv", ["test_index", "label", "pred_A", "pred_B", "correct_A", "correct_B"],
                          [[i, int(yt[i]), int(ra["pred"][i]), int(rb["pred"][i]), int(ra["correct"][i]), int(rb["correct"][i])] for i in range(len(yt))])
            for c in CONDITIONS:
                if self.best[c] is not None:
                    save_weights_npz(self.dir / f"best_{SHORT[c]}.npz", self.best[c]["W"])
            self.times["save_s"] += self.clock() - t0
            self.elapsed_s = self.clock() - self.t_program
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
            for line in final_table(self, comp):
                say(line)
            p = self.final["paired"]
            say(f"\n  같은 test {p['n_test']:,} 장: 둘 다 정답 {p['both_correct']:,} · A만 정답 {p['A_only_correct']:,} · B만 정답 {p['B_only_correct']:,} · "
                f"둘 다 오답 {p['both_wrong']:,} · 예측 불일치 {p['prediction_disagreements']:,}")
            say(f"  검산: 네 조합의 합 {p['sum_of_four']:,} = test 수 {p['n_test']:,} ({'맞음' if p['sum_check'] else '틀림'}) · "
                f"(A만 − B만)×100/{p['n_test']:,} = {p['formula_pp']:+.4f} %p = 정확도 차 {p['accuracy_diff_pp_A_minus_B']:+.4f} %p ({'맞음' if p['formula_check'] else '틀림'})")
            say("  (한 seed · 한 초기화의 결과다 — 일반적인 우열로 해석하지 않는다)")
        elif self.status_detail:
            say(f"  {self.status_detail}")
        say(f"\n  프로그램 전체 경과 {fmt_s(self.elapsed_s)}")
        say(f"  결과 폴더: {self.dir}")
        say(f"  결과 ZIP : {self.zip_path}" + ("" if self.saved_ok else " (만들지 못했다)"))


def final_table(ex: Experiment, comp: dict[str, Any]) -> list[str]:
    """최종 표: 조건별 최고 검증 epoch·정확도 · 마지막 검증 정확도 · test 정확도·CE · 총 학습 시간·처리량 · A−B 차 · A/B 시간 비 · B 절감률."""
    C = comp["conditions"]
    D = comp["difference_A_minus_B"]
    pre = ex._all_pre_checks()
    n_ok = sum(1 for c in pre if c["status"] == "통과")
    rows = [
        ["학습 전 검산", f"통과 {n_ok}/{len(pre)}", f"통과 {n_ok}/{len(pre)}", "두 조건 공통"],
        ["최고 검증 epoch", C[CA]["selected_epoch"], C[CB]["selected_epoch"], "-"],
        ["최고 검증 정확도", fmt_pct(C[CA]["best_dev_accuracy"]), fmt_pct(C[CB]["best_dev_accuracy"]), fmt_pp(D.get("best_dev_accuracy_pp"))],
        [f"마지막 epoch ({C[CA]['last_epoch']}) 검증 정확도", fmt_pct(C[CA]["last_dev_accuracy"]), fmt_pct(C[CB]["last_dev_accuracy"]),
         fmt_pp(D.get("last_dev_accuracy_pp"))],
        ["test 정확도 (선택 모델)", fmt_pct(C[CA].get("test_accuracy")), fmt_pct(C[CB].get("test_accuracy")), fmt_pp(D.get("test_accuracy_pp"))],
        ["test CE (선택 모델)", f"{C[CA]['test_ce']:.4f}", f"{C[CB]['test_ce']:.4f}", fmt_signed(D.get("test_ce"))],
        ["총 순수 학습 시간", fmt_s(C[CA]["train_seconds_total"]), fmt_s(C[CB]["train_seconds_total"]),
         f"A/B 비 {D['time_ratio_A_over_B']:.3f} · B 절감률 {D['B_time_saving_percent']:.1f}%" if D.get("time_ratio_A_over_B") else "-"],
        ["처리량 (표본/초)", f"{C[CA]['samples_per_second']:,.0f}" if C[CA]["samples_per_second"] else "-",
         f"{C[CB]['samples_per_second']:,.0f}" if C[CB]["samples_per_second"] else "-", "-"],
    ]
    return table(["항목", CA, CB, "A − B · 비"], rows)


# ======================================================================
# 요약 (summary_ko.txt) — 요청서의 네 질문에 실측값으로 답한다
# ======================================================================
def describe_source(src: dict[str, Any]) -> str:
    if src.get("kind") == "npz":
        return f"{src['path']} (npz)"
    return f"{src.get('folder')} (공식 IDX gzip 네 파일)"


def _check(ex: Experiment, cid: str) -> dict[str, Any]:
    return next((c for c in ex._all_pre_checks() if c["id"] == cid), {})


def answers(ex: Experiment, comp: dict[str, Any]) -> list[str]:
    L: list[str] = []
    fb = ex.first_batch
    hid = ("W3", "W2", "W1")
    hist = [h for h in ex.history if h["epoch"] >= 1]
    last = hist[-1] if hist else None
    if fb:
        A, B = fb["layers"][CA], fb["layers"][CB]
        L.append("질문 1. A 에서 가중치에 따라 은닉 뉴런마다 다른 교정량이 생겼고, 첫 배치 기준식과 일치했는가?")
        L.append("  · 첫 배치 (공통 초기값) 에서 표본마다 활성 뉴런 사이 순교정량 P−N 의 표준편차 (표본 평균): A " +
                 " · ".join(f"{DEST[m]} {fmt_g(A[m]['neuron_std_PmN'])}" for m in hid) + " / B " +
                 " · ".join(f"{DEST[m]} {fmt_g(B[m]['neuron_std_PmN'])}" for m in hid) + ".")
        L.append("    같은 표본의 활성 뉴런 사이 P 자체의 표준편차: A " + " · ".join(f"{DEST[m]} {fmt_g(A[m]['neuron_std_P'])}" for m in hid) +
                 " / B " + " · ".join(f"{DEST[m]} {fmt_g(B[m]['neuron_std_P'])}" for m in hid) + " (B 는 한 표본의 활성 뉴런이 모두 같은 P·N 을 받는다).")
        rows = []
        for m in reversed(MATS):
            r1, r2 = _check(ex, f"fb.A.{m}.PmN_D"), _check(ex, f"fb.A.{m}.G_ref")
            rows.append(f"{m} P−N 대 D {fmt_g(r1.get('max_abs_diff'))} ({r1.get('status', '-')}), G 대 G_ref {fmt_g(r2.get('max_abs_diff'))} ({r2.get('status', '-')})")
        L.append("  · 기준식 (D_prev = (D·W)⊙M, G_ref = Dᵀ·H/b) 대조, 최대 절대 차 (허용 atol 1e-12 · rtol 1e-10): " + " · ".join(rows) + ".")
        if hist:
            rng_txt = []
            for m in hid:
                v = [r["fb"]["max_abs_P_minus_N"] for r in ex.layer_rows if r["condition"] == CA and r["layer"] == m and r["fb"]]
                if v:
                    rng_txt.append(f"{DEST[m]} {fmt_g(min(v))}~{fmt_g(max(v))}")
            L.append("  · 학습 중 매 epoch 첫 배치에서 A 의 은닉층 max|P−N|: " + " · ".join(rng_txt) + " (layer_diagnostics.csv, 첫 배치 통계).")
        L.append("")
        L.append("질문 2. B 에서 P 와 N 이 실제 도착했는가? 은닉층 갱신에서 얼마나 상쇄됐고, 초기 대비 W1~W3 과 H3 는 얼마나 변했는가?")
        p3, n3 = _check(ex, "fb.B.P3"), _check(ex, "fb.B.N3")
        L.append("  · 도착: 첫 배치 max(P+N) " + " · ".join(f"{DEST[m]} {fmt_g(B[m]['max_P_plus_N'])}" for m in hid) +
                 ", P 와 N 이 동시에 양수인 칸 " + " · ".join(f"{DEST[m]} {B[m]['both_positive']}/{B[m]['cells']}" for m in hid) +
                 f". P3·N3 대 (1 − p_y)·M3 최대 차 {fmt_g(p3.get('max_abs_diff'))} · {fmt_g(n3.get('max_abs_diff'))} ({p3.get('status', '-')}·{n3.get('status', '-')}).")
        L.append("  · 상쇄: 같은 칸의 max|P−N| " + " · ".join(f"{DEST[m]} {fmt_g(B[m]['max_abs_P_minus_N'])}" for m in hid) +
                 " (max(P+N) 대비 " + " · ".join(f"{fmt_g(B[m]['max_abs_P_minus_N'] / B[m]['max_P_plus_N']) if B[m]['max_P_plus_N'] > 0 else '-'}" for m in hid) + " 배); "
                 "시냅스 요청 ‖G‖/max(‖Gp‖, ‖Gn‖) " + " · ".join(f"{m} {fmt_g(B[m]['G_over_max_GpGn'])}" for m in hid) +
                 " (A: " + " · ".join(f"{m} {fmt_g(A[m]['G_over_max_GpGn'])}" for m in hid) + ").")
        L.append("  · 첫 갱신: B 의 max|G| " + " · ".join(f"{m} {fmt_g(B[m]['max_abs_G'])}" for m in hid) + ", 요청 ‖ηG‖_F " +
                 " · ".join(f"{m} {fmt_g(B[m]['request_norm'])}" for m in hid) + ", 실제 변화 ‖W_new − W_old‖_F " +
                 " · ".join(f"{m} {fmt_g(B[m]['actual_change'])}" for m in hid) + ".")
        if last:
            cb, ca = last[CB]["change"], last[CA]["change"]
            L.append(f"  · 학습 끝 (epoch {last['epoch']}) 초기 대비: B " + " · ".join(f"{m} ‖ΔW‖_F {fmt_g(cb[m]['fro'])} (상대 {fmt_g(cb[m]['rel'])})" for m in hid) +
                     f"; H3 (검증 앞 {H3_PROBE} 장) 최대 절대 변화 B {fmt_g(last[CB]['h3_max_abs_change'])} (상대 {fmt_g(last[CB]['h3_rel_change'])}). "
                     "비교용 A: " + " · ".join(f"{m} 상대 {fmt_g(ca[m]['rel'])}" for m in hid) + f", H3 최대 변화 {fmt_g(last[CA]['h3_max_abs_change'])}.")
        L.append("")
        if last:
            cb, ca = last[CB]["change"], last[CA]["change"]
            L.append("질문 3. B 의 W4 는 얼마나 변했는가? 은닉층의 변화와 최종 분류 성능을 나누면 어떻게 해석할 수 있는가?")
            L.append(f"  · W4 초기 대비 (epoch {last['epoch']} 끝): B ‖ΔW4‖_F {fmt_g(cb['W4']['fro'])} (상대 {fmt_g(cb['W4']['rel'])}) · "
                     f"A ‖ΔW4‖_F {fmt_g(ca['W4']['fro'])} (상대 {fmt_g(ca['W4']['rel'])}). 첫 갱신의 W4 는 두 방식이 같았다 "
                     f"(비트 단위 같음 {fb['W4_first_update_bitwise_equal']}).")
            hidden_rel = max(cb[m]["rel"] for m in hid)
            h3rel = last[CB]["h3_rel_change"] or 0.0
            acc = comp["conditions"][CB].get("test_accuracy")
            acc_txt = f"test 정확도 {fmt_pct(acc)}" if acc is not None else f"마지막 검증 정확도 {fmt_pct(last[CB]['dev_accuracy'])}"
            if hidden_rel <= 1e-9 and h3rel <= 1e-9:
                L.append(f"  · B 의 W1~W3 상대 변화는 최대 {fmt_g(hidden_rel)}, H3 상대 변화는 {fmt_g(h3rel)} 로 초기값에서 사실상 움직이지 않았다. "
                         f"따라서 B 의 {acc_txt} 는 초기 무작위 은닉층이 만든 H3 (32 개 특징) 위에서 출력 W4 만 학습된 결과로 해석할 수 있다. "
                         "정확도가 올랐다는 사실만으로 은닉층이 학습했다고 볼 수는 없다.")
            else:
                L.append(f"  · B 의 W1~W3 상대 변화는 최대 {fmt_g(hidden_rel)}, H3 상대 변화는 {fmt_g(h3rel)} 였다. 은닉층 변화가 0 은 아니므로 "
                         f"B 의 {acc_txt} 를 W4 만의 효과로 단정하지 않는다 — 위 실측값으로 크기를 판단한다.")
            L.append("  · B 는 역방향에서 간선마다 다른 계수 (가중치) 를 없앤 규칙이다. A 와의 차이를 행렬곱 표기 유무의 차이로 해석하지 않는다.")
            L.append("")
    C, D = comp["conditions"], comp["difference_A_minus_B"]
    if D.get("time_ratio_A_over_B"):
        L.append("질문 4. 단순 합산이 이 구현에서 실제 학습 시간을 얼마나 바꾸고 test 정확도에 몇 %p 차이를 냈는가?")
        L.append(f"  · 총 순수 학습 시간 A {fmt_s(C[CA]['train_seconds_total'])} · B {fmt_s(C[CB]['train_seconds_total'])} → A/B 비 {D['time_ratio_A_over_B']:.3f}, "
                 f"B 시간 절감률 {D['B_time_saving_percent']:.1f}% (처리량 A {C[CA]['samples_per_second']:,.0f} · B {C[CB]['samples_per_second']:,.0f} 표본/초). "
                 "이 구현의 A 전달은 간선별 곱셈·부호 분리·합산을 행렬곱 없이 계산하고, B 는 표본별 합 한 번이다 — 실측값이며 이론 연산 수의 비가 아니다.")
        if ex.final:
            p = ex.final["paired"]
            L.append(f"  · test 정확도 A {fmt_pct(C[CA]['test_accuracy'])} · B {fmt_pct(C[CB]['test_accuracy'])} → A − B = {fmt_pp(D['test_accuracy_pp'])} "
                     f"(A만 정답 {p['A_only_correct']:,} · B만 정답 {p['B_only_correct']:,} · 예측 불일치 {p['prediction_disagreements']:,}).")
        L.append("  · 한 seed · 한 초기화의 결과다. 다른 초기화·다른 망에서의 일반적인 우열은 이 실험으로 알 수 없다.")
    return L


def build_summary(ex: Experiment, comp: dict[str, Any]) -> str:
    d = ex.data
    L: list[str] = []
    L.append(f"{PROGRAM} {VERSION} — 단순 FCL (784 → 128 → 64 → 32 → 10) 역방향 층간 전달: 가중 전달 (A_WEIGHTED) 대 단순 합산 (B_SUM)")
    L.append(f"상태: {ex.status}" + (f" — {ex.status_detail}" if ex.status_detail else ""))
    L.append(f"결과 폴더 (절대 경로): {ex.dir}")
    L.append(f"결과 ZIP (절대 경로): {ex.zip_path}")
    split = (f" · 학습 {len(ex.train_idx):,} · 검증 {len(ex.dev_idx):,}" if hasattr(ex, "train_idx") else "")
    L.append(f"자료: {describe_source(d['source'])} · 공식 MNIST 여부: {'예' if d['standard'] else '아니오'} ({d['standard_reason']}){split} · test {len(d['y_test']):,}")
    L.append(f"설정: SEED {SEED} · EPOCHS {EPOCHS} · BATCH_SIZE {BATCH_SIZE} · EVAL_BATCH {EVAL_BATCH} · ETA_HIDDEN {ETA_HIDDEN:g} (W1~W3) · ETA_HEAD {ETA_HEAD:g} (W4) · "
             "float64 · BLAS 스레드 1 · 편향·모멘텀·감쇠·클리핑 없음" + (f" · 기본값과 다름: {', '.join(changed_settings())}" if changed_settings() else ""))
    env = ex.env or {}
    if env:
        L.append(f"환경: Python {env.get('python')} · NumPy {env.get('numpy')} · {env.get('platform')} · CPU {env.get('cpu_count')} · "
                 f"프로그램 SHA-256 {str(ex.config.get('program_sha256', ''))[:16]}")
    T = comp["times_seconds"]
    L.append(f"시간: 시작 {ex.started} · 프로그램 전체 경과 {fmt_s(T['program_elapsed'])} · 순수 학습 A {fmt_s(comp['conditions'][CA]['train_seconds_total'])} · "
             f"B {fmt_s(comp['conditions'][CB]['train_seconds_total'])} · 검산 {fmt_s(T['checks_s'])} · 첫 배치 진단 {fmt_s(T['diag_s'])} · "
             f"검증 {fmt_s(T['dev_eval_s'])} · test {fmt_s(T['test_eval_s'])} · 저장 {fmt_s(T['save_s'])}")
    if ex.error or ex.where:
        parts = []
        if ex.error:
            parts.append(", ".join(f"{k} = {v}" for k, v in ex.error.items() if k != "traceback"))
        if ex.where:
            parts.append(f"멈춘 위치: 조건 {ex.where.get('condition')} · epoch {ex.where.get('epoch')} · 배치 {ex.where.get('batch')}")
        L.append("[미완료 기록] " + " · ".join(parts) + (" (오류 추적은 comparison.json 의 error.traceback)" if ex.error and "traceback" in ex.error else ""))
    L.append("")

    L.append("[요약 — 요청서의 네 질문에 실측값으로]")
    L += answers(ex, comp)
    L.append("")

    pre = ex._all_pre_checks()
    groups: dict[str, list[int]] = {}
    for c in pre:
        g = groups.setdefault(c["group"], [0, 0])
        g[0] += c["status"] == "통과"
        g[1] += 1
    L.append("[1. 학습 전 검산] 복사본으로 한 번 (두 모델의 초기 상태 · 데이터 순서 · 순수 학습 시간에 영향 없음). 반복문 참조와 기준 역전파 식은 검산에만 쓴다.")
    L.append(f"  통과 {sum(v[0] for v in groups.values())}/{len(pre)}: " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()))
    for c in pre:
        if c["status"] != "통과":
            L.append(f"  {c['status']}: [{c['group']}] {c['name']} — {c['detail']}"
                     + (f" · 위치 {c['at']} 계산 {c.get('value')!r} 기준 {c.get('reference')!r}" if c.get("at") is not None else ""))
    fb = ex.first_batch
    if fb:
        L.append(f"  나. 실제 첫 배치 ({fb['batch_n']} 장 · 공통 초기값) 층별 신호 — 첫 배치 통계 (P·N 은 각 행렬의 받는 쪽에 도착한 신호)")
        for c in CONDITIONS:
            S = fb["layers"][c]
            L.append(f"  {c}")
            L += table(["행렬 (받는 쪽)", "max(P+N)", "max|P−N|", "P·N 동시 양수 칸", "max|G|", "‖Gp‖_F", "‖Gn‖_F", "‖G‖/max", "요청 ‖ηG‖_F", "실제 ‖ΔW‖_F", "뉴런 간 std(P−N)"],
                       [[f"{m} ({DEST[m]})", fmt_g(S[m]["max_P_plus_N"]), fmt_g(S[m]["max_abs_P_minus_N"]), f"{S[m]['both_positive']}/{S[m]['cells']}",
                         fmt_g(S[m]["max_abs_G"]), fmt_g(S[m]["Gp_fro"]), fmt_g(S[m]["Gn_fro"]), fmt_g(S[m]["G_over_max_GpGn"]), fmt_g(S[m]["request_norm"]),
                         fmt_g(S[m]["actual_change"]), fmt_g(S[m]["neuron_std_PmN"])] for m in reversed(MATS)])
        ref = fb["reference"]
        L.append("  요청서 첫 16 장 참고값 (대조만 — 결과를 대체하지 않는다; 정수·목록은 정확히, 실수는 rtol 1e-6, B 의 0 근처 값은 둘 다 1e-12 이하인지만)")
        if not ref["applicable"]:
            L.append(f"  참고값 적용 안 됨: {ref['reason']} — 실측값만 기록한다.")

        def show(v: Any) -> str:
            if isinstance(v, float):
                return "0" if v == 0.0 else (f"{v:.14f}" if abs(v) >= 0.1 else f"{v:.12e}")
            return str(v)
        L += table(["항목", "실측값", "참고값", "결과"], [[r["item"], show(r["computed"]), show(r["reference"]), r["result"]] for r in ref["rows"]])
    for c in ex.checks["first_step"]:
        L.append(f"  실제 학습: {c['name']} — {c['status']} ({c['detail']})")
    L.append("")

    hist = ex.history
    if hist:
        L.append("[2. epoch 별 성능·시간·H3 변화] train 은 갱신 직전 예측 (표본 가중 평균), 검증은 epoch 끝 상태 10,000 장. 학습초 = 순수 학습 (train_step) 만.")
        rows = []
        for h in hist:
            e = h["epoch"]
            a, b = h[CA], h[CB]
            rows.append([e, SHORT.get(h["first"], "-") if e else "-", fmt_pct(a.get("train_accuracy")), f"{a['train_ce']:.4f}" if e else "-",
                         fmt_pct(a["dev_accuracy"]), f"{a['dev_ce']:.4f}", fmt_pct(b.get("train_accuracy")), f"{b['train_ce']:.4f}" if e else "-",
                         fmt_pct(b["dev_accuracy"]), f"{b['dev_ce']:.4f}", f"{a['train_s']:.2f}" if e else "-", f"{b['train_s']:.2f}" if e else "-",
                         fmt_g(a["h3_max_abs_change"]), fmt_g(b["h3_max_abs_change"]), h["dev_disagreements"]])
        L += table(["epoch", "먼저", "A train", "A train CE", "A 검증", "A 검증 CE", "B train", "B train CE", "B 검증", "B 검증 CE", "A 학습초", "B 학습초",
                    "A H3 최대 변화", "B H3 최대 변화", "검증 예측 불일치"], rows)
        L.append(f"  (H3 최대 변화 = 검증 앞 {H3_PROBE} 장의 H3 와 epoch 0 H3 의 최대 절대 차)")
        L.append("")
        L.append("[3. 초기 대비 가중치 변화 ‖W_e − W_init‖_F (상대 변화)] epoch 끝 상태")
        rows = []
        for h in hist:
            if h["epoch"] == 0:
                continue
            rows.append([h["epoch"]] + [f"{fmt_g(h[c]['change'][m]['fro'])} ({fmt_g(h[c]['change'][m]['rel'])})" for c in CONDITIONS for m in MATS])
        L += table(["epoch"] + [f"{SHORT[c]} {m}" for c in CONDITIONS for m in MATS], rows)
        L.append("")
        L.append("[4. epoch 첫 배치 진단 (실제 학습 중 얻은 배열 · 첫 배치 통계, 전체 배치를 대표하지 않는다)] B 의 은닉층 — max|P−N| / 요청 ‖ηG‖_F / 실제 ‖ΔW‖_F")
        rows = []
        for h in hist:
            if h["epoch"] == 0 or not h[CB].get("fb"):
                continue
            f = h[CB]["fb"]
            rows.append([h["epoch"]] + [f"{fmt_g(f[m]['max_abs_P_minus_N'])} / {fmt_g(f[m]['request_norm'])} / {fmt_g(f[m]['actual_change'])}" for m in ("W3", "W2", "W1")]
                        + [fmt_g(f["W4"]["actual_change"])])
        L += table(["epoch", "B W3 (H3)", "B W2 (H2)", "B W1 (H1)", "B W4 실제 ‖ΔW‖_F"], rows)
        L.append("")
    if ex.final:
        L.append("[5. 최종 표] 조건마다 epoch 1 이후 검증 정확도 최고 (동률이면 검증 CE 낮은 쪽 → 더 이른 쪽) 모델을 골라 공식 test 10,000 장에 한 번씩")
        L += final_table(ex, comp)
        p = ex.final["paired"]
        L.append(f"  같은 test 표본: 둘 다 정답 {p['both_correct']:,} · A만 정답 {p['A_only_correct']:,} · B만 정답 {p['B_only_correct']:,} · 둘 다 오답 {p['both_wrong']:,} · "
                 f"예측 불일치 {p['prediction_disagreements']:,}")
        L.append(f"  검산: 네 조합의 합 {p['sum_of_four']:,} = test 수 {p['n_test']:,} ({'맞음' if p['sum_check'] else '틀림'}) · (A만 − B만)×100/{p['n_test']:,} = "
                 f"{p['formula_pp']:+.4f} %p · 정확도 차 {p['accuracy_diff_pp_A_minus_B']:+.4f} %p ({'일치' if p['formula_check'] else '불일치'})")
        L.append("")
    L.append("[6. 파일] config.json (설정·환경·데이터 경로·분할·초기값·셔플 순서 해시) · checks.json (합성 검산·실제 첫 배치 수식 검산) · "
             "history.csv (조건별 epoch 성능·H3 변화·시간·처리량) · layer_diagnostics.csv (epoch 첫 배치 층별 신호·변화량, epoch 별 초기 대비 변화) · "
             "comparison.json (최종 성능·시간 비교·정오 조합) · test_predictions.csv · best_A.npz · best_B.npz (W1~W4) · summary_ko.txt — "
             "CSV 는 UTF-8 BOM, 나머지는 UTF-8. 원본 MNIST 와 배치별 신호 배열은 저장하지 않았다.")
    L.append("[주의] 한 seed · 한 초기화 · 한 PC 의 결과다. test 는 선택 뒤 조건마다 한 번만 평가했다. 두 모델은 학습 중 서로의 가중치나 중간 신호를 복사하지 않았다.")
    return "\n".join(L) + "\n"


# ======================================================================
# 메뉴
# ======================================================================
def run_comparison() -> int:
    t_program = time.perf_counter()
    try:
        validate_settings()
    except V23Error as exc:
        say(f"\n[설정 오류] {exc}")
        return 2
    say(f"\n[설정] SEED {SEED} · EPOCHS {EPOCHS} · BATCH_SIZE {BATCH_SIZE} · EVAL_BATCH {EVAL_BATCH} · ETA_HIDDEN {ETA_HIDDEN:g} · ETA_HEAD {ETA_HEAD:g} · "
        f"float64 · BLAS 스레드 1 · NumPy {np.__version__}")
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
        say(f"\n[저장 위치 오류] {script_dir() / 'runs_v23'} 에 결과 폴더를 만들 수 없다 ({exc}). .py 를 쓰기 가능한 폴더로 옮겨 다시 실행한다.")
        return 1
    try:
        return ex.run()
    except KeyboardInterrupt:
        say("\n[중단] 저장 중 Ctrl+C — 결과 폴더에 일부만 남았을 수 있다.")
        return 130


def interactive_menu() -> int:
    say(f"\n{PROGRAM} {VERSION} — 단순 FCL (784 → 128 → 64 → 32 → 10)")
    say("  1. 단순 FCL에서 가중 전달(A)과 단순 합산(B) 비교 실행")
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
