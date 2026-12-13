#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fc_v22_pn_vs_global_bp.py (버전 22.0.0)

같은 MNIST 완전연결망 (784 → 128 → 64 → 32 → 10, 편향 없음, 은닉 ReLU, 출력 softmax) 을 두 방식으로 따로 학습해 비교한다.
  PN_WEIGHTED  출력 오차 D4 = onehot(y) − p 를 처음 한 번만 P = max(D4, 0), N = max(−D4, 0) 으로 나누고,
               두 배열을 합치지 않은 채 W1 까지 따로 전달한다 (양수 간선은 그대로, 음수 간선은 두 채널을 바꿔서).
  GLOBAL_BP    부호 있는 오차 D 하나로 정확한 전역 역전파를 한다.
두 방식 모두 W 자체를 학습한다. v21 의 초기 부호 고정 · r 배율 · 범위 제한 · 0 고정 · 클리핑 · 가지치기는 없다.
초기값 · 배치 순서 · 배치 경계 · 순방향 · 갱신식 (W ← W + η·G) · 평가는 두 조건이 같다. 다른 것은 역방향 함수뿐이다.

[필요] Python 3.9 이상 · NumPy (자동으로 설치하지 않는다: pip install numpy)
[실행] PyCharm 에서 이 파일을 인자 없이 Run → 메뉴 1 (또는 Enter). 그 뒤에는 묻지 않고
       데이터 준비 → 수식 검산 → 두 조건 학습·검증 → 최종 test → 비교 요약·결과 ZIP 저장까지 진행한다.
       epoch 수는 아래 EPOCHS 하나만 바꾼다 (기본 10; 장기 실행은 100 등).
       결과: 이 .py 옆 runs_v22\\run_<날짜_시각>\\ 폴더와 같은 이름의 ZIP (runs_v22\\run_<날짜_시각>.zip).
[MNIST] 읽기만 한다 (내려받지 않는다). .py 옆 data\\mnist → C:\\Users\\ginok\\PyCharmMiscProject\\data\\mnist 의 mnist_uint8.npz,
       없으면 그 두 폴더와 C:\\Users\\ginok\\PyCharmMiscProject\\mnist_cach\\MNIST\\raw 의 공식 IDX gzip 네 파일.
       모두 없을 때만 폴더를 한 번 묻는다. 가짜 자료로 대신 실행하지 않는다.
[계산] CPU float64 · BLAS 1 스레드 · 배치 행렬곱 (학습에는 표본별·간선별 반복문과 [배치, 출력, 입력] 텐서가 없다)
   순방향  H0 = X, Z_l = H_(l−1)·W_lᵀ, H_l = max(Z_l, 0), M_l = (Z_l > 0) (l = 1, 2, 3), logits = H3·W4ᵀ, p = softmax, D4 = onehot(y) − p
   PN      P4 = max(D4, 0), N4 = max(−D4, 0).  l = 4, 3, 2, 1: Gp = Pᵀ·H_(l−1)/B, Gn = Nᵀ·H_(l−1)/B, G_l = Gp − Gn
           l > 1: W⁺ = max(W_l, 0), W⁻ = max(−W_l, 0), P_prev = (P·W⁺ + N·W⁻)⊙M_(l−1), N_prev = (N·W⁺ + P·W⁻)⊙M_(l−1)
   BP      l = 4, 3, 2, 1: G_l = D_lᵀ·H_(l−1)/B.  l > 1: D_prev = (D_l·W_l)⊙M_(l−1)
   갱신    G1~G4 를 모두 구한 뒤 W_l ← W_l + η_l·G_l (η_hidden: W1~W3, η_head: W4). 오차를 합계·노름 등으로 나누지 않는다.
   초기값  W_l[j] = (2·비트 − 1)/√n_in (비트 = PCG64(SeedSequence([SEED, 19, l, j]))), W4 = default_rng([SEED, 9090, 32]) 정규 × 0.01/√32
   자료    공식 train 60,000 → 학습 50,000 · dev 10,000 (클래스 비례, default_rng([SEED, 107])) · epoch e 순서 default_rng([SEED, 1010, e, 11])
[검산 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것]
  한 것 (Linux 컨테이너 · CPU 4 코어 · Python 3.13 · NumPy 2.5 · BLAS 1 스레드):
   · 매 실행 학습 전 자동 검산의 합성 26 항목 통과: ① 한 표본 10 · ② 조기 상쇄 방지 6 (2 단계 간선별 반복문 대조 포함) · 작은 무작위 망 전체 5
     (PN·BP 역방향 = 반복문, P − N = D, G·갱신 후 W 같음) · 중앙 차분 기울기 2 (최대 차 3.0e-10) · 상태 독립·부호 변화·갱신식 3.
     일부러 틀린 함수 7 가지 (음수 간선 채널 교환 누락 · 은닉층 조기 상쇄 · 마스크 누락 · 배치 평균 두 번 · BP 마스크 누락 · 갱신 클리핑 · 부호 고정)
     를 넣으면 각각 1~13 항목이 실패하는 것도 확인했다.
   · 합성 숫자 자료 (공식 MNIST 형식 IDX gzip · npz, 60,000 / 10,000 장 — 공식 MNIST 아님) 로 인자 없이 메뉴 → 끝까지: 기본 EPOCHS 10 (Enter) 약 48 초,
     학습 전 검산 57/57 · epoch 1 첫 실제 갱신 = 검산 갱신 (비트 단위) · 동일 상태 검산 10/10 epoch 허용 오차 안 (최대 차 1.2e-15) ·
     결과 파일 8 개 · CSV BOM · 폴더 밖 같은 이름 ZIP · 같은 입력으로 두 번 실행한 선택 모델이 비트 단위로 같음 · 다른 작업 폴더 · 한글·공백 경로.
     epoch 당 순수 학습 PN 약 2.4~3.2 초 · BP 약 1.5~2.0 초 (이 CPU 값; 합성 자료라 정확도 수치는 의미가 없다).
   · 오류 경로: 데이터 없음 → 폴더 한 번 입력 (Enter = 종료 · 없는 폴더 · IDX 세 개만 있는 폴더 · 따옴표 붙은 경로) ·
     잘못된 자료 7 가지 (0~1 로 나눈 값 · 키 없음 · 영상 수 · 레이블 10 · 객체 배열 · 잘린 gzip · magic 번호) 는 한국어 안내 뒤 결과 폴더 없이 끝난다 ·
     검산 실패 (마스크를 뺀 사본) → 실패 층·항목·실제값을 저장하고 학습 없이 끝난다 · 비유한 값 (ETA_HEAD = 1e300 사본) → 조건·epoch·배치·원인 기록 ·
     Ctrl+C → 멈춘 위치 기록, 지금까지의 결과와 ZIP 저장 · BATCH_SIZE 48 (마지막 배치 32 장) · [N,784] npz.
  하지 못한 것: 공식 MNIST 로 실행 (이 환경에 없고 내려받지 않았다). 요청서 첫 배치 참고값 (인덱스·정답·CE·‖ΔW‖·W4 부호 변화) 대조는 사용자 PC 에서
     처음 실행된다. 분할·순서·초기값·순방향 규칙은 v21 과 같으므로 dev 숫자별 수·첫 5 개 인덱스·갱신 전 CE·정답 수는 v21 실행 (사용자 PC) 에서
     확인된 값과 같아야 한다. Windows·PyCharm 화면은 직접 보지 못했다.
"""
from __future__ import annotations

# ======================================================================
# 기본 설정 — 장기 실행은 EPOCHS 만 바꾼다
# ======================================================================
SEED = 20251011
EPOCHS = 10              # 장기 실행은 이 값만 100 등으로 변경
BATCH_SIZE = 16
EVAL_BATCH = 256
ETA_HIDDEN = 0.001       # W1, W2, W3
ETA_HEAD = 0.01          # W4

import os

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
for _key in THREAD_ENV:                    # NumPy 를 불러오기 전에 BLAS 스레드를 1 로 고정한다 (두 조건이 같은 BLAS 설정)
    os.environ[_key] = "1"

import contextlib
import csv
import datetime as _dt
import gzip
import hashlib
import io
import json
import math
import platform
import struct
import sys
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

VERSION = "22.0.0"
PROGRAM = "fc_v22_pn_vs_global_bp"
DIMS = (784, 128, 64, 32, 10)                 # 픽셀 → 은닉 1·2·3 → 숫자 출력
MATS = ("W1", "W2", "W3", "W4")               # W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32]
CONDITIONS = ("PN_WEIGHTED", "GLOBAL_BP")
PN, BP = CONDITIONS
N_TRAIN_ALL, N_TEST, N_DEV = 60000, 10000, 10000
ATOL, RTOL = 1e-12, 1e-10                     # 같은 상태 비교 (float64 np.allclose 기본)
REF_ATOL, REF_RTOL = 1e-12, 1e-6              # 반올림된 참고값 대조
WARMUP_BATCHES = 20                           # 조건마다 복사본으로 워밍업할 배치 수 (실제 모델은 바꾸지 않는다)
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
# 요청서의 첫 배치 참고값 (표준 MNIST · 기본 설정에서 독립적으로 계산한 값). 결과로 쓰지 않고 대조만 한다 (합격 기준 아님).
FIRST_BATCH_REF: dict[str, Any] = {
    "dev_counts": [987, 1124, 993, 1022, 974, 904, 986, 1044, 975, 991],
    "first5_train_indices": [12157, 5407, 29337, 58992, 2150],
    "labels": [5, 7, 1, 4, 8, 8, 5, 9, 7, 9, 1, 8, 0, 4, 6, 0],
    "ce": 2.30258028901294,
    "correct": 2,
    "dW_fro": {"W1": 9.643577373023e-06, "W2": 4.207185726642e-06, "W3": 2.997602994664e-06, "W4": 1.754189719068e-03},
    "W4_sign_changes": 6,
}


# ======================================================================
# 공통 도구
# ======================================================================
class V22Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류."""


class DataError(V22Error):
    """입력 자료를 찾지 못했거나 형식이 맞지 않는다."""


class CheckFailed(V22Error):
    """학습 전 수식 검산 실패 — 실패 항목을 저장하고 학습하지 않는다."""


class NonFinite(V22Error):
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
        raise V22Error("파일 맨 위 설정 값이 올바르지 않다: " + "; ".join(errs))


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
# 분할 · 순서 · 초기값 (v21 과 같은 규칙)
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
# 핵심 계산 — 순방향·손실·갱신은 두 조건이 같은 함수, 역방향만 다르다
# ======================================================================
def forward(Ws: Sequence[np.ndarray], X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """H0 = X · Z_l = H_(l−1) @ W_l.T · H_l = max(Z_l, 0) · M_l = (Z_l > 0) (l = 1, 2, 3; 0 에서는 미분 0) · logits = H3 @ W4.T (ReLU 없음).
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


def loss_and_delta(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """t = logits − max · p = exp(t)/Σexp(t) · D4 = onehot(y) − p (손실을 줄이는 방향) · CE = mean(log Σexp(t) − t_y) (안정적인 log-softmax).
    이미 맞힌 표본과 모든 출력 노드를 포함한다."""
    B = logits.shape[0]
    t = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(t)
    s = e.sum(axis=1, keepdims=True)
    p = e / s
    rows = np.arange(B)
    ce = float(np.mean(np.log(s[:, 0]) - t[rows, y]))
    onehot = np.zeros_like(p)
    onehot[rows, y] = 1.0
    return ce, onehot - p


def pn_request(P: np.ndarray, N: np.ndarray, H_prev: np.ndarray) -> np.ndarray:
    """간선별 수정 요청: Gp = (Pᵀ·H_prev)/B, Gn = (Nᵀ·H_prev)/B, G = Gp − Gn (B = 실제 표본 수).
    순방향 발화 크기는 여기 (그 시냅스의 Gp·Gn) 에서만 한 번 쓴다. R·T·F·증폭·재정규화 없음."""
    B = H_prev.shape[0]
    Gp = (P.T @ H_prev) / B
    Gn = (N.T @ H_prev) / B
    return Gp - Gn


def pn_propagate(P: np.ndarray, N: np.ndarray, W: np.ndarray, M_prev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """이전 은닉층으로 두 채널을 따로 전달 (갱신 전 W, 매 배치 현재 부호를 다시 읽는다).
    W⁺ = max(W, 0), W⁻ = max(−W, 0), P_prev = (P·W⁺ + N·W⁻)⊙M, N_prev = (N·W⁺ + P·W⁻)⊙M — 둘 다 계산한 뒤 함께 바꾼다.
    양수 간선은 방향 유지, 음수 간선은 두 채널을 교환, 0 간선은 보내지 않는다. H_prev 의 크기는 곱하지 않고 0/1 마스크만 쓴다.
    P = N > 0 이어도 두 신호를 그대로 보낸다 (P − N 으로 합치지 않는다)."""
    Wpos = np.maximum(W, 0.0)
    Wneg = np.maximum(-W, 0.0)
    P_prev = (P @ Wpos + N @ Wneg) * M_prev
    N_prev = (N @ Wpos + P @ Wneg) * M_prev
    return P_prev, N_prev


def pn_backward(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], Ms: Sequence[np.ndarray], D4: np.ndarray,
                cap: dict[str, Any] | None = None) -> list[np.ndarray]:
    """PN_WEIGHTED 역방향: 출력에서 한 번만 P4 = max(D4, 0), N4 = max(−D4, 0) 로 나누고 l = 4, 3, 2, 1 순서로 요청 G_l 과 전달을 계산한다.
    G_l 은 갱신용으로만 보관하고 전달에는 쓰지 않는다. 픽셀로는 보내지 않는다. cap 이 있으면 층별 P·N 을 담는다 (검산·진단용)."""
    P = np.maximum(D4, 0.0)
    N = np.maximum(-D4, 0.0)
    Gs: list[np.ndarray] = [None, None, None, None]  # type: ignore[list-item]
    for li in (3, 2, 1, 0):
        if cap is not None:
            cap[f"P{li + 1}"], cap[f"N{li + 1}"] = P, N
        Gs[li] = pn_request(P, N, Hs[li])
        if li > 0:
            P, N = pn_propagate(P, N, Ws[li], Ms[li - 1])
    return Gs


def bp_request(D: np.ndarray, H_prev: np.ndarray) -> np.ndarray:
    """G = (Dᵀ·H_prev)/B."""
    B = H_prev.shape[0]
    return (D.T @ H_prev) / B


def bp_propagate(D: np.ndarray, W: np.ndarray, M_prev: np.ndarray) -> np.ndarray:
    """D_prev = (D·W)⊙M_prev (갱신 전 W)."""
    return (D @ W) * M_prev


def bp_backward(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], Ms: Sequence[np.ndarray], D4: np.ndarray,
                cap: dict[str, Any] | None = None) -> list[np.ndarray]:
    """GLOBAL_BP 역방향: 부호 있는 D 하나로 l = 4, 3, 2, 1. D4 = onehot − p 이므로 softmax 미분·부호 반전을 다시 하지 않는다."""
    D = D4
    Gs: list[np.ndarray] = [None, None, None, None]  # type: ignore[list-item]
    for li in (3, 2, 1, 0):
        if cap is not None:
            cap[f"D{li + 1}"] = D
        Gs[li] = bp_request(D, Hs[li])
        if li > 0:
            D = bp_propagate(D, Ws[li], Ms[li - 1])
    return Gs


BACKWARD: dict[str, Callable[..., list[np.ndarray]]] = {PN: pn_backward, BP: bp_backward}


def eta_of(li: int) -> float:
    return ETA_HEAD if li == 3 else ETA_HIDDEN


def update_matrix(W: np.ndarray, G: np.ndarray, eta: float) -> None:
    """W ← W + η·G (제자리). 부호 고정·범위 제한·클리핑·0 고정 없음 — 0 인 간선도 G 가 0 이 아니면 0 을 벗어난다."""
    W += eta * G


def apply_update(Ws: Sequence[np.ndarray], Gs: Sequence[np.ndarray]) -> None:
    """G1~G4 를 모두 구한 뒤 같은 규칙으로 네 행렬을 갱신한다 (두 조건 공통)."""
    for li in range(4):
        update_matrix(Ws[li], Gs[li], eta_of(li))


def train_step(Ws: list[np.ndarray], X: np.ndarray, y: np.ndarray, backward: Callable[..., list[np.ndarray]]) -> tuple[float, np.ndarray]:
    """학습 한 배치 = 순방향 → 손실 → 역방향 (조건별) → 갱신. 갱신 전 예측의 CE 와 logits 를 돌려준다. 이 구간만 순수 학습 시간으로 잰다."""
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
    """두 모델의 실제 가중치 차이 (층별 최대 절대 차 · 프로베니우스 · 상대 차 · 정확히 같은 원소 비율)."""
    out: dict[str, Any] = {}
    num = den = 0.0
    for li, m in enumerate(MATS):
        d = A[li] - B[li]
        fro, ref = float(np.linalg.norm(d)), float(np.linalg.norm(B[li]))
        out[m] = {"max_abs": float(np.abs(d).max()), "fro": fro, "rel_fro": fro / ref if ref > 0 else None,
                  "exact_equal_frac": float(np.count_nonzero(d == 0.0) / d.size)}
        num += fro * fro
        den += ref * ref
    out["all"] = {"rel_fro": math.sqrt(num / den) if den > 0 else None, "max_abs": max(out[m]["max_abs"] for m in MATS)}
    return out


def better(correct: int, ce: float, best: dict[str, Any] | None) -> bool:
    """dev 정답 수가 많은 쪽 → 같으면 dev CE 가 작은 쪽 → 다시 같으면 먼저 도달한 쪽 (바꾸지 않음)."""
    if best is None:
        return True
    if correct != best["dev_correct"]:
        return correct > best["dev_correct"]
    return ce < best["dev_ce"]


def cost_model(B: int = BATCH_SIZE) -> dict[str, Any]:
    """배치 하나의 행렬곱 곱셈-덧셈 수와 오차 배열 크기 (이론값)."""
    edges = [DIMS[i] * DIMS[i + 1] for i in range(4)]
    E, Ep = sum(edges), sum(edges[1:])                 # 전체 간선 · 이전 층으로 전달하는 간선 (W2~W4)
    sig = sum(DIMS[1:])                                # 오차가 머무는 뉴런 수 (128 + 64 + 32 + 10)
    return {
        "batch": B, "edges": E, "propagating_edges_W2_to_W4": Ep,
        "multiply_adds_per_batch": {
            BP: {"forward": B * E, "requests": B * E, "propagate": B * Ep, "total": B * (2 * E + Ep)},
            PN: {"forward": B * E, "requests": 2 * B * E, "propagate": 4 * B * Ep, "total": B * (3 * E + 4 * Ep)}},
        "ratio_PN_over_BP": (3 * E + 4 * Ep) / (2 * E + Ep),
        "error_signal_bytes_per_batch": {BP: B * sig * 8, PN: 2 * B * sig * 8},
        "temporary_bytes_per_batch": {BP: {"G": E * 8}, PN: {"Gp + Gn + G": 3 * E * 8, "W+ + W-": 2 * Ep * 8}},
        "note": "이론값 — 행렬곱의 곱셈-덧셈 수와 배열 크기만 센다. 원소별 연산 · NumPy 호출 부담 · 캐시 효과는 넣지 않았다.",
    }


# ======================================================================
# 검산 도구 (반복문 참조 구현은 검산에만 쓴다)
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
                           "max_abs_value": float(np.nanmax(np.abs(np.concatenate([a.ravel(), b.ravel()]))))}
    if md > 0:
        k = int(np.flatnonzero(~finite)[0]) if not finite.all() else int(diff.argmax())
        loc = np.unravel_index(k, diff.shape)
        out.update(at=[int(v) for v in loc], value=float(a[loc]), reference=float(b[loc]))
    return out


def pn_stats(P: np.ndarray, N: np.ndarray, D: np.ndarray) -> dict[str, Any]:
    """P·N 진단 (배치 하나): 두 채널이 동시에 양수인 칸·뉴런 수, max(P+N), 상쇄 비율 Σ|P−N|/Σ(P+N)."""
    both = (P > 0) & (N > 0)
    S = P + N
    tot = float(S.sum())
    return {"cells": int(P.size), "neurons": int(P.shape[1]), "sum_P": float(P.sum()), "sum_N": float(N.sum()),
            "P_positive_cells": int(np.count_nonzero(P > 0)), "N_positive_cells": int(np.count_nonzero(N > 0)),
            "both_positive_cells": int(np.count_nonzero(both)), "both_positive_neurons": int(np.count_nonzero(both.any(axis=0))),
            "max_P_plus_N": float(S.max()) if S.size else 0.0, "max_abs_D": float(np.abs(D).max()) if D.size else 0.0,
            "sum_abs_PmN_over_sum_PplusN": float(np.abs(P - N).sum()) / tot if tot > 0 else None}


def same_state_check(Ws_snapshot: Sequence[np.ndarray], X: np.ndarray, y: np.ndarray) -> tuple[dict[str, Any], dict[str, list[np.ndarray]]]:
    """같은 가중치 스냅샷 (복사본) 과 같은 배치에 두 역방향 함수를 각각 적용한다 (학습 없음).
    층별 (P − N) 대 D, G, 가상 갱신 후 W 의 최대 절대 차이와 P·N 진단을 돌려준다. 차이 계산은 학습 경로 밖이다."""
    Ws = [np.array(w, dtype=np.float64, copy=True) for w in Ws_snapshot]
    Hs, Ms, logits = forward(Ws, X)
    ce, D4 = loss_and_delta(logits, y)
    cp: dict[str, Any] = {}
    cb: dict[str, Any] = {}
    Gp = pn_backward(Ws, Hs, Ms, D4, cp)
    Gb = bp_backward(Ws, Hs, Ms, D4, cb)
    Wv = {PN: [w.copy() for w in Ws], BP: [w.copy() for w in Ws]}
    apply_update(Wv[PN], Gp)
    apply_update(Wv[BP], Gb)
    layers: dict[str, Any] = {}
    for li, m in enumerate(MATS):
        P, N, D = cp[f"P{li + 1}"], cp[f"N{li + 1}"], cb[f"D{li + 1}"]
        layers[m] = {"PmN_vs_D": compare_arrays(P - N, D), "G": compare_arrays(Gp[li], Gb[li]),
                     "W_after": compare_arrays(Wv[PN][li], Wv[BP][li]), **pn_stats(P, N, D)}
        md, mx = layers[m]["PmN_vs_D"]["max_abs_diff"], layers[m]["max_P_plus_N"]
        layers[m]["PmN_vs_D_over_max_P_plus_N"] = (md / mx) if (md is not None and mx > 0) else None
    keys = ("PmN_vs_D", "G", "W_after")
    rels = [layers[m]["PmN_vs_D_over_max_P_plus_N"] for m in MATS if layers[m]["PmN_vs_D_over_max_P_plus_N"] is not None]
    rec = {"batch_n": int(len(y)), "ce": ce, "correct": int(np.count_nonzero(logits.argmax(axis=1) == y)), "layers": layers,
           "all_close": all(layers[m][k]["allclose"] for m in MATS for k in keys),
           "max_abs": {k: max(math.inf if layers[m][k]["max_abs_diff"] is None else layers[m][k]["max_abs_diff"] for m in MATS) for k in keys},
           "max_PmN_vs_D_over_max_P_plus_N": max(rels) if rels else None}
    return rec, Wv


def _loop_pn_propagate(P: np.ndarray, N: np.ndarray, W: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """간선별 반복문 참조 (검산 전용)."""
    B, n_out = P.shape
    n_in = W.shape[1]
    Pp, Nq = np.zeros((B, n_in)), np.zeros((B, n_in))
    for b in range(B):
        for j in range(n_in):
            if not M[b, j]:
                continue
            sp = sn = 0.0
            for k in range(n_out):
                w = float(W[k, j])
                if w > 0.0:
                    sp += P[b, k] * w
                    sn += N[b, k] * w
                elif w < 0.0:
                    sp += N[b, k] * (-w)
                    sn += P[b, k] * (-w)
            Pp[b, j], Nq[b, j] = sp, sn
    return Pp, Nq


def _loop_request(S: np.ndarray, H: np.ndarray) -> np.ndarray:
    """간선별 Σ_b S[b,k]·H[b,i] / B (검산 전용)."""
    B, n_out = S.shape
    n_in = H.shape[1]
    G = np.zeros((n_out, n_in))
    for k in range(n_out):
        for i in range(n_in):
            acc = 0.0
            for b in range(B):
                acc += S[b, k] * H[b, i]
            G[k, i] = acc / B
    return G


def _loop_bp_propagate(D: np.ndarray, W: np.ndarray, M: np.ndarray) -> np.ndarray:
    B, n_out = D.shape
    n_in = W.shape[1]
    out = np.zeros((B, n_in))
    for b in range(B):
        for j in range(n_in):
            if M[b, j]:
                acc = 0.0
                for k in range(n_out):
                    acc += D[b, k] * W[k, j]
                out[b, j] = acc
    return out


def _loop_backward(Ws: Sequence[np.ndarray], Hs: Sequence[np.ndarray], Ms: Sequence[np.ndarray], D4: np.ndarray, signed: bool) -> dict[str, np.ndarray]:
    """반복문 참조 역방향: signed = False → P·N 따로 (층별 P, N, G), True → D 하나 (층별 D, G)."""
    res: dict[str, np.ndarray] = {}
    if signed:
        D = D4.copy()
        for li in (3, 2, 1, 0):
            res[f"D{li + 1}"] = D
            res[f"G{li + 1}"] = _loop_request(D, Hs[li])
            if li > 0:
                D = _loop_bp_propagate(D, Ws[li], Ms[li - 1])
    else:
        P, N = np.where(D4 > 0, D4, 0.0), np.where(D4 < 0, -D4, 0.0)
        for li in (3, 2, 1, 0):
            res[f"P{li + 1}"], res[f"N{li + 1}"] = P, N
            res[f"G{li + 1}"] = _loop_request(P, Hs[li]) - _loop_request(N, Hs[li])
            if li > 0:
                P, N = _loop_pn_propagate(P, N, Ws[li], Ms[li - 1])
    return res


def synthetic_checks() -> list[dict[str, Any]]:
    """학습 전 소형 합성 검산 ① ② 와 추가 항목. 실제 학습과 같은 함수 (pn_propagate · pn_request · pn_backward · bp_backward ·
    update_matrix · apply_update · train_step · forward · loss_and_delta) 를 쓰고, 반복문 참조 구현은 여기서만 쓴다."""
    out: list[dict[str, Any]] = []

    def add(cid: str, group: str, name: str, ok: bool, detail: str, **extra: Any) -> None:
        out.append({"id": cid, "group": group, "name": name, "status": "통과" if ok else "실패", "detail": detail, **extra})

    def c1() -> None:
        g = "① 한 표본"
        H = np.array([[2.0, 0.3, 1.7, 0.0, 4.0]])
        M = H > 0
        W = np.array([[0.8, -0.5, 0.5, -0.7, 0.0], [-0.4, 0.25, 0.25, -0.3, 0.0]])
        P = np.array([[0.5, 0.0]])
        N = np.array([[0.0, 0.5]])
        Pp, Nq = pn_propagate(P, N, W, M)
        r = compare_arrays(Pp, [[0.6, 0.0, 0.25, 0.0, 0.0]])
        add("c1.P_prev", g, "P_prev = [[0.6, 0, 0.25, 0, 0]]", r["allclose"], f"계산값 {Pp.tolist()}", **r)
        r = compare_arrays(Nq, [[0.0, 0.375, 0.125, 0.0, 0.0]])
        add("c1.N_prev", g, "N_prev = [[0, 0.375, 0.125, 0, 0]]", r["allclose"], f"계산값 {Nq.tolist()}", **r)
        ok = bool(Pp[0, 3] == 0.0 and Nq[0, 3] == 0.0 and Pp[0, 4] == 0.0 and Nq[0, 4] == 0.0)
        add("c1.no_signal", g, "비활성 입력 (H = 0, W ≠ 0) 과 0 간선 (W = 0, H > 0) 으로는 신호가 가지 않는다", ok,
            f"열 3 (H = 0): P {Pp[0, 3]} · N {Nq[0, 3]} / 열 4 (W = 0): P {Pp[0, 4]} · N {Nq[0, 4]}")
        G = pn_request(P, N, H)
        r = compare_arrays(G[:, 4], [2.0, -2.0])
        add("c1.G_last", g, "G 의 마지막 열 = [2, −2]", r["allclose"], f"계산값 {G[:, 4].tolist()}", **r)
        r = compare_arrays(G, [[1.0, 0.15, 0.85, 0.0, 2.0], [-1.0, -0.15, -0.85, 0.0, -2.0]])
        add("c1.G_all", g, "G 전체 = Pᵀ·H − Nᵀ·H (B = 1)", r["allclose"], f"계산값 {G.tolist()}", **r)
        H2 = np.where(H > 0, 2.0 * H, H)
        Pp2, Nq2 = pn_propagate(P, N, W, H2 > 0)
        ok = bool(np.array_equal(M, H2 > 0) and np.array_equal(Pp, Pp2) and np.array_equal(Nq, Nq2))
        add("c1.double_prop", g, "양수 발화만 두 배 → 이전 층 전달값은 그대로 (발화 크기를 곱하지 않고 0/1 마스크만 쓴다)", ok,
            f"P_prev {Pp2.tolist()} · N_prev {Nq2.tolist()}")
        G2 = pn_request(P, N, H2)
        pos = H[0] > 0
        r = compare_arrays(G2[:, pos], 2.0 * G[:, pos])
        ok = bool(r["allclose"] and np.array_equal(G2[:, ~pos], G[:, ~pos]))
        add("c1.double_G", g, "같은 경우 해당 간선의 G 는 두 배 (H = 0 인 열은 0 그대로)", ok, f"두 배 입력의 G {G2.tolist()}", **r)
        Wn = W.copy()
        update_matrix(Wn, G, ETA_HIDDEN)
        exp = np.array([2.0, -2.0]) * ETA_HIDDEN
        ok = bool(np.all(Wn[:, 4] != 0.0) and np.allclose(Wn[:, 4], exp, atol=0.0, rtol=1e-12))
        add("c1.zero_weight_moves", g, "마지막 열의 0 가중치가 실제 갱신 (W + η·G) 에서 0 을 벗어난다", ok,
            f"갱신 전 {W[:, 4].tolist()} → 갱신 후 {Wn[:, 4].tolist()} (η_hidden = {ETA_HIDDEN:g})")
        Pp3, Nq3 = pn_propagate(P, N, Wn, M)
        add("c1.zero_weight_sends", g, "0 을 벗어난 그 간선은 다음 전달부터 신호를 보낸다", bool(Pp3[0, 4] > 0.0 or Nq3[0, 4] > 0.0),
            f"갱신 뒤 전달의 열 4: P {Pp3[0, 4]:.6g} · N {Nq3[0, 4]:.6g}")
        r = compare_arrays(Pp - Nq, bp_propagate(P - N, W, M))
        add("c1.identity", g, "P_prev − N_prev = ((P − N)·W)⊙M (항등식 — 학습 경로 밖 검산)", r["allclose"], f"최대 차 {fmt_g(r['max_abs_diff'])}", **r)

    def c2() -> None:
        g = "② 조기 상쇄 방지"
        W = np.array([[-0.5]])
        P = np.array([[0.8]])
        N = np.array([[0.8]])
        H = np.array([[1.0]])
        Pp, Nq = pn_propagate(P, N, W, H > 0)
        ok = bool(np.allclose(Pp, [[0.4]], atol=ATOL, rtol=RTOL) and np.allclose(Nq, [[0.4]], atol=ATOL, rtol=RTOL) and Pp[0, 0] - Nq[0, 0] == 0.0)
        add("c2.cancel", g, "활성 입력 하나 · W = [[−0.5]] · P = N = [[0.8]] → P_prev = N_prev = [[0.4]] (두 채널이 남는다), 순교정량 0", ok,
            f"P_prev {Pp.tolist()} · N_prev {Nq.tolist()} · P_prev − N_prev {(Pp - Nq).tolist()}")
        G = pn_request(P, N, H)
        add("c2.G_zero", g, "그 간선의 G = Gp − Gn = 0.8 − 0.8 = 0", bool(G[0, 0] == 0.0), f"G {G.tolist()}")
        rng = np.random.default_rng([SEED, 2202])                          # 검산 전용 난수 (학습 순서·초기값과 무관)
        B, n2, n1, n0 = 3, 4, 5, 6
        W2 = np.where(rng.uniform(size=(n2, n1)) < 0.5, -1.0, 1.0) * rng.uniform(0.2, 1.0, (n2, n1))
        W1 = np.where(rng.uniform(size=(n1, n0)) < 0.5, -1.0, 1.0) * rng.uniform(0.2, 1.0, (n1, n0))
        W2[0, 1] = W2[2, 3] = 0.0
        W1[1, 0] = W1[3, 4] = 0.0
        P2 = rng.uniform(0.0, 1.0, (B, n2)) * (rng.uniform(size=(B, n2)) < 0.7)
        N2 = rng.uniform(0.0, 1.0, (B, n2)) * (rng.uniform(size=(B, n2)) < 0.7)
        P2[1, 2] = N2[1, 2] = 0.3                                           # P = N > 0 인 칸
        M1 = rng.uniform(size=(B, n1)) < 0.7
        M0 = rng.uniform(size=(B, n0)) < 0.7
        M1[0, 0] = False
        M0[2, 5] = False
        P1, N1 = pn_propagate(P2, N2, W2, M1)
        P0, N0 = pn_propagate(P1, N1, W1, M0)
        Q1, R1 = _loop_pn_propagate(P2, N2, W2, M1)
        Q0, R0 = _loop_pn_propagate(Q1, R1, W1, M0)
        both = int(np.count_nonzero((P1 > 0) & (N1 > 0)) + np.count_nonzero((P0 > 0) & (N0 > 0)))
        for cid, nm, a, b in (("P1", "1 단계 P", P1, Q1), ("N1", "1 단계 N", N1, R1), ("P0", "2 단계 P", P0, Q0), ("N0", "2 단계 N", N0, R0)):
            r = compare_arrays(a, b)
            add(f"c2.loop.{cid}", g, f"양·음·0 간선과 비활성 마스크가 섞인 2 단계 전달 = 간선별 반복문 ({nm})", r["allclose"],
                f"최대 차 {fmt_g(r['max_abs_diff'])} · 두 단계에서 P > 0 이고 N > 0 인 칸 {both} 개", **r)

    def c3() -> None:
        g = "추가 — 작은 무작위 망 전체"
        names = {"pn_loop": "PN 역방향 (층별 P·N·G) = 간선별 반복문", "bp_loop": "BP 역방향 (층별 D·G) = 간선별 반복문",
                 "PmN_D": "층별 P − N = D", "G": "층별 G (PN) = G (BP)", "W": "갱신 후 W (PN) = 갱신 후 W (BP)"}
        worst = {k: 0.0 for k in names}
        ok_all = {k: True for k in names}
        both = 0
        for s, B in ((1, 5), (2, 1), (3, 3)):
            rng = np.random.default_rng([SEED, 2203, s])
            dims = (9, 7, 6, 5, 4)
            Ws = []
            for l in range(4):
                W = rng.standard_normal((dims[l + 1], dims[l])) * 0.8
                W[rng.uniform(size=W.shape) < 0.15] = 0.0
                Ws.append(W)
            X = rng.uniform(0.0, 1.0, (B, dims[0])) * (rng.uniform(size=(B, dims[0])) < 0.8)
            y = rng.integers(0, dims[-1], B)
            Hs, Ms, logits = forward(Ws, X)
            _, D4 = loss_and_delta(logits, y)
            cp: dict[str, Any] = {}
            cb: dict[str, Any] = {}
            Gp = pn_backward(Ws, Hs, Ms, D4, cp)
            Gb = bp_backward(Ws, Hs, Ms, D4, cb)
            lp = _loop_backward(Ws, Hs, Ms, D4, signed=False)
            lb = _loop_backward(Ws, Hs, Ms, D4, signed=True)
            Wp = [w.copy() for w in Ws]
            Wb = [w.copy() for w in Ws]
            apply_update(Wp, Gp)
            apply_update(Wb, Gb)
            for li in range(4):
                k = li + 1
                pairs = (("pn_loop", cp[f"P{k}"], lp[f"P{k}"]), ("pn_loop", cp[f"N{k}"], lp[f"N{k}"]), ("pn_loop", Gp[li], lp[f"G{k}"]),
                         ("bp_loop", cb[f"D{k}"], lb[f"D{k}"]), ("bp_loop", Gb[li], lb[f"G{k}"]),
                         ("PmN_D", cp[f"P{k}"] - cp[f"N{k}"], cb[f"D{k}"]), ("G", Gp[li], Gb[li]), ("W", Wp[li], Wb[li]))
                for key, a, b in pairs:
                    r = compare_arrays(a, b)
                    ok_all[key] = ok_all[key] and r["allclose"]
                    worst[key] = max(worst[key], math.inf if r["max_abs_diff"] is None else r["max_abs_diff"])
                both += int(np.count_nonzero((cp[f"P{k}"] > 0) & (cp[f"N{k}"] > 0)))
        for key, nm in names.items():
            add(f"c3.{key}", g, nm + " (배치 5·1·3 · 0 간선·비활성 포함)", ok_all[key],
                f"최대 차 {fmt_g(worst[key])} · P > 0 이고 N > 0 인 칸 {both} 개", max_abs_diff=worst[key])

    def c4() -> None:
        g = "추가 — 전역 역전파 = 교차엔트로피 기울기"
        rng = np.random.default_rng([SEED, 2204])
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
        Gb = bp_backward(Ws, Hs, Ms, D4)
        Gp = pn_backward(Ws, Hs, Ms, D4)
        eps = 1e-6
        worst_b = worst_p = 0.0
        for l in range(4):
            for idx in np.ndindex(*Ws[l].shape):
                Wa = [w.copy() for w in Ws]
                Wm = [w.copy() for w in Ws]
                Wa[l][idx] += eps
                Wm[l][idx] -= eps
                num = (loss_and_delta(forward(Wa, X)[2], y)[0] - loss_and_delta(forward(Wm, X)[2], y)[0]) / (2 * eps)
                worst_b = max(worst_b, abs(float(Gb[l][idx]) + num))
                worst_p = max(worst_p, abs(float(Gp[l][idx]) + num))
        tol = 1e-7
        add("c4.fd_bp", g, "G (BP) = −∂CE/∂W (중앙 차분 h = 1e-6, 네 행렬 전 원소)", worst_b < tol, f"최대 차 {fmt_g(worst_b)} (허용 {tol:g})", max_abs_diff=worst_b)
        add("c4.fd_pn", g, "G (PN) = −∂CE/∂W (같은 차분)", worst_p < tol, f"최대 차 {fmt_g(worst_p)} (허용 {tol:g})", max_abs_diff=worst_p)

    def c5() -> None:
        g = "추가 — 상태 독립 · 부호 변화"
        rng = np.random.default_rng([SEED, 2205])
        dims = (6, 5, 4, 3, 3)
        base = [rng.standard_normal((dims[l + 1], dims[l])) for l in range(4)]
        A = [w.copy() for w in base]
        Bm = [w.copy() for w in base]
        shared = any(np.shares_memory(a, b) for a in A for b in Bm)
        hB = sha256_array(*Bm)
        X = rng.uniform(0.0, 1.0, (4, dims[0]))
        y = rng.integers(0, dims[-1], 4)
        train_step(A, X, y, pn_backward)
        ok = (not shared) and sha256_array(*Bm) == hB and sha256_array(*A) != hB
        add("c5.independent", g, "깊은 복사한 두 모델: 한쪽을 학습해도 다른 쪽은 바뀌지 않는다", ok,
            f"메모리 공유 {shared} · 다른 쪽 해시 그대로 {sha256_array(*Bm) == hB} · 학습한 쪽은 바뀜 {sha256_array(*A) != hB}")
        W = np.array([[1e-4, -1e-4]])
        update_matrix(W, np.array([[-1.0, 1.0]]), ETA_HIDDEN)
        add("c5.sign_flip", g, "가중치는 0 을 지나 부호가 바뀔 수 있다 (범위 제한·클리핑 없음)", bool(W[0, 0] < 0.0 < W[0, 1]),
            f"[1e-4, −1e-4] + {ETA_HIDDEN:g}·[−1, 1] → {W.tolist()}")
        Ws = [rng.uniform(-20.0, 20.0, (dims[l + 1], dims[l])) for l in range(4)]
        for w in Ws:
            w[0, 0] = 0.0
        Gs = [rng.uniform(-5000.0, 5000.0, w.shape) for w in Ws]
        expect = [Ws[l] + (ETA_HEAD if l == 3 else ETA_HIDDEN) * Gs[l] for l in range(4)]
        got = [w.copy() for w in Ws]
        apply_update(got, Gs)
        worst = max(float(np.abs(a - b).max()) for a, b in zip(got, expect))
        ok = all(np.array_equal(a, b) for a, b in zip(got, expect))
        add("c5.update_rule", g, "apply_update = W + η_l·G_l (W1~W3 η_hidden, W4 η_head; 큰 값·0 간선에서도 자르지 않는다)", ok,
            f"|W| ≤ 20 · |G| ≤ 5000 에서 최대 차 {fmt_g(worst)} · 갱신 뒤 최대 |W| {max(float(np.abs(a).max()) for a in got):.4g}", max_abs_diff=worst)

    for cid, group, fn in (("c1", "① 한 표본", c1), ("c2", "② 조기 상쇄 방지", c2), ("c3", "추가 — 작은 무작위 망 전체", c3),
                           ("c4", "추가 — 전역 역전파 = 교차엔트로피 기울기", c4), ("c5", "추가 — 상태 독립 · 부호 변화", c5)):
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
    row["result"] = "일치" if ok else "불일치"
    return row


def first_batch_check(init: Sequence[np.ndarray], X1: np.ndarray, y1: np.ndarray, idx: np.ndarray, alloc: np.ndarray,
                      data: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[np.ndarray]]]:
    """③ 실제 MNIST 첫 배치 (epoch 1 의 첫 BATCH_SIZE 장, 공통 초기값의 복사본):
    같은 가중치·같은 배치에서 P_l − N_l 대 D_l, G_l, 갱신 후 W_l 을 네 층 모두 비교 (np.allclose atol 1e-12 · rtol 1e-10, 최대 절대 차 기록).
    학습용 train_step 도 복사본에 한 번씩 돌려 실제 변화량 ‖W_new − W_old‖_F 와 W4 부호 변화 수를 계산하고 참고값과 대조한다 (합격 기준 아님)."""
    rec, Wv = same_state_check(init, X1, y1)
    checks: list[dict[str, Any]] = []
    names = {"PmN_vs_D": "P − N 대 D", "G": "G (PN) 대 G (BP)", "W_after": "갱신 후 W (PN) 대 갱신 후 W (BP)"}
    for m in MATS:
        for key, nm in names.items():
            r = rec["layers"][m][key]
            checks.append({"id": f"fb.{m}.{key}", "group": "③ 실제 첫 배치", "layer": m, "name": f"{m} 쪽 {nm}",
                           "status": "통과" if r["allclose"] else "실패",
                           "detail": f"최대 절대 차 {fmt_g(r['max_abs_diff'])} (np.allclose atol {ATOL:g} · rtol {RTOL:g})", **r})
    Wt: dict[str, list[np.ndarray]] = {}
    for c in CONDITIONS:
        Wc = [w.copy() for w in init]
        ce_c, _ = train_step(Wc, X1, y1, BACKWARD[c])
        Wt[c] = Wc
        same = all(np.array_equal(a, b) for a, b in zip(Wc, Wv[c])) and ce_c == rec["ce"]
        checks.append({"id": f"fb.{c}.train_step", "group": "③ 실제 첫 배치", "layer": "전체", "name": f"{c}: 학습용 train_step 의 갱신 = 같은 함수로 나눠 계산한 갱신",
                       "status": "통과" if same else "실패", "detail": "네 행렬 비트 단위 비교 · 갱신 전 CE 같음" if same else "다르다"})
    dW = {c: {m: float(np.linalg.norm(Wt[c][li] - init[li])) for li, m in enumerate(MATS)} for c in CONDITIONS}
    flips = {c: int(np.count_nonzero(np.sign(Wt[c][3]) != np.sign(init[3]))) for c in CONDITIONS}
    std = bool(data["standard"])
    changed = changed_settings()
    applicable = std and not changed
    reason = "표준 MNIST · 기본 설정" if applicable else ("; ".join(([] if std else [f"공식 MNIST 와 다른 자료 ({data['standard_reason']})"]) +
                                                                ([f"기본 설정이 아니다 ({', '.join(changed)})"] if changed else [])))
    R = FIRST_BATCH_REF
    rows = [ref_row("dev 숫자별 수", [int(v) for v in alloc], R["dev_counts"], True, applicable),
            ref_row("첫 5 개 원본 train 인덱스", [int(v) for v in idx[:5]], R["first5_train_indices"], True, applicable),
            ref_row("첫 배치 정답", [int(v) for v in y1], R["labels"], True, applicable),
            ref_row("갱신 전 평균 CE", rec["ce"], R["ce"], False, applicable),
            ref_row("갱신 전 정답 수", rec["correct"], R["correct"], True, applicable)]
    for c in CONDITIONS:
        for m in MATS:
            rows.append(ref_row(f"{c} ‖W_new − W_old‖_F {m}", dW[c][m], R["dW_fro"][m], False, applicable))
        rows.append(ref_row(f"{c} 첫 갱신에서 W4 부호가 바뀐 원소 수", flips[c], R["W4_sign_changes"], True, applicable))
    fb = {"batch_indices": [int(v) for v in idx], "labels": [int(v) for v in y1], "ce": rec["ce"], "correct": rec["correct"],
          "dev_counts": [int(v) for v in alloc], "dW_fro": dW, "W4_sign_changes": flips, "same_state": rec,
          "reference": {"applicable": applicable, "reason": reason, "tolerance": {"rtol": REF_RTOL, "atol": REF_ATOL, "integers_and_lists": "정확히 같음"},
                        "rows": rows, "matches": sum(1 for r in rows if r.get("match")), "compared": sum(1 for r in rows if "match" in r),
                        "note": "참고값은 대조만 한다 — 합격 기준이 아니며 계산값을 대체하지 않는다"}}
    return fb, checks, Wt


# ======================================================================
# 실험 (데이터 준비 뒤: 검산 → 워밍업 → 학습·검증 → test → 저장)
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
        self.same_state: list[dict[str, Any]] = []
        self.best: dict[str, dict[str, Any] | None] = {c: None for c in CONDITIONS}
        self.final: dict[str, Any] | None = None
        self.checks: dict[str, list[dict[str, Any]]] = {"input": list(data["checks"]), "split_init": [], "synthetic": [], "first_batch": [], "first_step": []}
        self.first_batch: dict[str, Any] | None = None
        self.first_expect: dict[str, list[np.ndarray]] | None = None
        self.warmup: dict[str, Any] | None = None
        self.times = {"checks_s": 0.0, "warmup_s": 0.0, "same_state_s": 0.0, "dev_eval_s": 0.0, "test_eval_s": 0.0, "save_s": 0.0}
        self.epochs_done = 0
        self.elapsed_s = 0.0
        self.saved_ok = False
        root = script_dir() / "runs_v22"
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
            self._warmup()
            self._epoch0()
            for e in range(1, EPOCHS + 1):
                self._epoch(e)
            self._final_test()
            self.status = "완료"
        except CheckFailed as exc:
            self.status = "미완료 — 학습 전 검산 실패 (학습하지 않음)"
            self.status_detail = str(exc)
            say("\n[검산 실패] 학습하지 않고 멈춘다. 실패 항목·실제값을 저장한다.")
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
        sc.append({"id": "split.sizes", "group": "분할·초기값", "name": "학습 50,000 · dev 10,000", "status": "통과" if (len(self.train_idx), len(self.dev_idx)) == (50000, 10000) else "실패",
                   "detail": f"학습 {len(self.train_idx):,} · dev {len(self.dev_idx):,} · dev 숫자별 {self.alloc.tolist()}"})
        sc.append({"id": "split.disjoint", "group": "분할·초기값", "name": "학습·dev 가 겹치지 않고 합치면 train 60,000 전체", "status": "통과" if overlap == 0 and union_ok else "실패",
                   "detail": f"겹침 {overlap} · 합집합 = 0~59,999 {union_ok}"})
        self.X_all, self.y_all = d["x_train"], d["y_train"]
        self.X_dev, self.y_dev = self.X_all[self.dev_idx], self.y_all[self.dev_idx]
        self.init = init_weights()
        self.models = {c: [w.copy() for w in self.init] for c in CONDITIONS}       # 하나의 초기 상태를 두 모델에 깊은 복사
        init_sha = [sha256_array(w) for w in self.init]
        model_sha = {c: [sha256_array(w) for w in self.models[c]] for c in CONDITIONS}
        shares = {f"{a}~{b}.{m}": bool(np.shares_memory(x, y))
                  for (a, A), (b, Bm) in ((("PN", self.models[PN]), ("BP", self.models[BP])), (("PN", self.models[PN]), ("init", self.init)),
                                         (("BP", self.models[BP]), ("init", self.init)))
                  for m, x, y in zip(MATS, A, Bm)}
        sc.append({"id": "init.hash", "group": "분할·초기값", "name": "두 모델의 초기 행렬 = 공통 초기값 (SHA-256)",
                   "status": "통과" if model_sha[PN] == init_sha and model_sha[BP] == init_sha else "실패",
                   "detail": " · ".join(f"{m} {h[:12]}" for m, h in zip(MATS, init_sha))})
        sc.append({"id": "init.no_shared_memory", "group": "분할·초기값", "name": "두 모델·공통 초기값 사이에 메모리 공유 없음 (np.shares_memory)",
                   "status": "통과" if not any(shares.values()) else "실패", "detail": f"검사 {len(shares)} 쌍 · 공유 {sum(shares.values())}"})
        sc.append({"id": "init.shapes", "group": "분할·초기값", "name": "행렬 모양 W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32] (간선 110,912)",
                   "status": "통과" if [list(w.shape) for w in self.init] == [[128, 784], [64, 128], [32, 64], [10, 32]] else "실패",
                   "detail": f"{[list(w.shape) for w in self.init]} · 합 {sum(w.size for w in self.init):,}"})
        self.env = env_record()
        self.config = {
            "format": "fc_v22/config/1", "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "created": self.started,
            "settings": {"SEED": SEED, "EPOCHS": EPOCHS, "BATCH_SIZE": BATCH_SIZE, "EVAL_BATCH": EVAL_BATCH, "ETA_HIDDEN": ETA_HIDDEN, "ETA_HEAD": ETA_HEAD,
                         "dtype": "float64", "blas_threads": 1, "warmup_batches_per_condition": WARMUP_BATCHES,
                         "changed_from_default": changed_settings()},
            "structure": {"dims": list(DIMS), "matrices": {m: list(w.shape) for m, w in zip(MATS, self.init)},
                          "edges": {**{m: int(w.size) for m, w in zip(MATS, self.init)}, "total": int(sum(w.size for w in self.init))},
                          "bias": "없음", "hidden": "ReLU (0 에서 미분 0)", "output": "softmax · 교차엔트로피 평균"},
            "conditions": {PN: "P4 = max(D4,0), N4 = max(−D4,0) → 층마다 Gp = Pᵀ·H/B, Gn = Nᵀ·H/B, G = Gp − Gn; P_prev = (P·W⁺ + N·W⁻)⊙M, N_prev = (N·W⁺ + P·W⁻)⊙M",
                           BP: "G = Dᵀ·H/B; D_prev = (D·W)⊙M",
                           "update": "G1~G4 를 모두 구한 뒤 W ← W + η·G (η_hidden: W1~W3, η_head: W4) — 부호 고정·범위 제한·클리핑·0 고정 없음",
                           "order": "홀수 epoch PN_WEIGHTED 먼저, 짝수 epoch GLOBAL_BP 먼저",
                           "timing": "순수 학습 = train_step (순방향·손실·역방향·갱신) 만 time.perf_counter 로 잼; 배치 준비·검산·진단·평가·출력·저장 제외"},
            "data": {"source": d["source"], "array_sha256": d["identity_sha256"], "standard_mnist": d["standard"], "standard_reason": d["standard_reason"],
                     "preprocess": "[N,28,28] 또는 [N,784] → 행 우선 [N,784] → float64 → /255 한 번 · 레이블 int64 · 증강 없음",
                     "split": {"rule": "quotas = counts·10000/60000 → 내림 → (quotas − alloc) 가 큰 숫자에 1 씩 → default_rng([SEED, 107]) 로 숫자 0~9 순서",
                               "dev_counts": self.alloc.tolist(), "n_train": int(len(self.train_idx)), "n_dev": int(len(self.dev_idx)), "overlap": overlap,
                               "train_idx_sha256": sha256_array(self.train_idx), "dev_idx_sha256": sha256_array(self.dev_idx)},
                     "order": "epoch e (1 부터): train_idx[default_rng([SEED, 1010, e, 11]).permutation(50000)] — 두 조건이 같은 배열·같은 배치 경계 (해시는 history.csv)"},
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
            "format": "fc_v22/checks/1", "program": PROGRAM, "version": VERSION,
            "tolerance": {"same_state": {"atol": ATOL, "rtol": RTOL}, "reference": {"atol": REF_ATOL, "rtol": REF_RTOL}},
            "pre_training_summary": {"total": len(pre), "passed": sum(1 for c in pre if c["status"] == "통과"),
                                     "failed": [c["id"] for c in pre if c["status"] == "실패"]},
            "input": self.checks["input"], "split_init": self.checks["split_init"], "synthetic": self.checks["synthetic"],
            "first_batch": {"checks": self.checks["first_batch"], "record": self.first_batch},
            "first_step_in_training": self.checks["first_step"], "warmup": self.warmup,
            "same_state_per_epoch": {"note": "매 epoch 첫 배치 직전, PN_WEIGHTED 모델의 가중치 스냅샷과 그 epoch 의 첫 배치에 두 역방향 함수를 각각 적용 — "
                                             "배치 하나의 값이며 전체 배치를 대표하는 통계가 아니다",
                                     "epochs": self.same_state},
        })

    # ---------------------------------------------------------------- 검산
    def _run_checks(self) -> None:
        self.stage = "학습 전 검산"
        t0 = self.clock()
        say("\n[검산] 학습 전 수식 검산 (복사본 · 두 모델의 초기 상태·데이터 순서·순수 학습 시간에 영향 없음)")
        self.checks["synthetic"] = synthetic_checks()
        order1 = epoch_order(self.train_idx, 1)
        idx = order1[:BATCH_SIZE]
        fb, fb_checks, self.first_expect = first_batch_check(self.init, self.X_all[idx], self.y_all[idx], idx, self.alloc, self.data)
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
        ss = fb["same_state"]
        say("  실제 첫 배치 (같은 가중치·같은 배치) 최대 절대 차: " +
            " · ".join(f"{m} P−N 대 D {fmt_g(ss['layers'][m]['PmN_vs_D']['max_abs_diff'])}, G {fmt_g(ss['layers'][m]['G']['max_abs_diff'])}, "
                       f"W {fmt_g(ss['layers'][m]['W_after']['max_abs_diff'])}" for m in reversed(MATS)))
        say(f"  첫 배치: 정답 {fb['labels']} · 갱신 전 CE {fb['ce']:.14f} · 정답 {fb['correct']}/{len(fb['labels'])} · ‖ΔW‖_F "
            + " · ".join(f"{m} {fb['dW_fro'][PN][m]:.12e}" for m in MATS) + f" · W4 부호 변화 {fb['W4_sign_changes'][PN]}")
        ref = fb["reference"]
        if ref["applicable"]:
            bad = [r["item"] for r in ref["rows"] if r.get("match") is False]
            say(f"  요청서 참고값 대조 (합격 기준 아님): 일치 {ref['matches']}/{ref['compared']}" + (f" — 불일치: {', '.join(bad)}" if bad else ""))
        else:
            say(f"  요청서 참고값: 적용 안 됨 — {ref['reason']} (계산값만 기록)")
        fails = [c for c in self._all_pre_checks() if c["status"] == "실패"]
        if fails:
            lines = []
            for c in fails:
                extra = ""
                if c.get("at") is not None:
                    extra = f" · 위치 {c['at']} 계산 {c.get('value')!r} 기준 {c.get('reference')!r}"
                lines.append(f"    [{c['group']}] {c['name']} — {c['detail']}{extra}")
            raise CheckFailed(f"{len(fails)} 항목 실패 — 실패 항목과 실제값은 checks.json 에 저장했다:\n" + "\n".join(lines))

    # ---------------------------------------------------------------- 워밍업
    def _warmup(self) -> None:
        """두 조건을 같은 준비 연산 (배치 꺼내기 → train_step) 으로 복사본에서 몇 배치 돌린다. 실제 모델은 바꾸지 않는다 (해시로 확인)."""
        self.stage = "워밍업"
        t0 = self.clock()
        order1 = epoch_order(self.train_idx, 1)
        before = {c: sha256_array(*self.models[c]) for c in CONDITIONS}
        nb = min(WARMUP_BATCHES, -(-len(order1) // BATCH_SIZE))
        for c in CONDITIONS:
            Wc = [w.copy() for w in self.init]
            for bi in range(nb):
                idx = order1[bi * BATCH_SIZE:(bi + 1) * BATCH_SIZE]
                train_step(Wc, self.X_all[idx], self.y_all[idx], BACKWARD[c])
        after = {c: sha256_array(*self.models[c]) for c in CONDITIONS}
        self.times["warmup_s"] = self.clock() - t0
        self.warmup = {"batches_per_condition": nb, "seconds": self.times["warmup_s"], "models_unchanged": before == after,
                       "how": "공통 초기값의 복사본으로 epoch 1 순서의 앞 배치를 train_step — 끝난 뒤 복사본을 버린다 (실제 모델 상태 그대로)"}
        if before != after:
            raise V22Error("워밍업 뒤 실제 모델의 해시가 바뀌었다 — 학습을 시작하지 않는다.")

    # ---------------------------------------------------------------- 학습
    def _epoch0(self) -> None:
        self.stage = "epoch 0 dev 평가"
        t0 = self.clock()
        row: dict[str, Any] = {"epoch": 0, "first": "", "order_sha256": ""}
        preds = {}
        for c in CONDITIONS:
            ev = evaluate(self.models[c], self.X_dev, self.y_dev)
            if not math.isfinite(ev["ce"]):
                raise NonFinite(c, 0, "dev 평가", "초기 모델의 dev CE 가 유한하지 않다")
            row[c] = {"dev_accuracy": ev["accuracy"], "dev_ce": ev["ce"], "dev_correct": ev["n_correct"]}
            preds[c] = ev["pred"]
        self.times["dev_eval_s"] += self.clock() - t0
        row.update(dev_accuracy_diff_pp=100.0 * (row[PN]["dev_accuracy"] - row[BP]["dev_accuracy"]), dev_ce_diff=row[PN]["dev_ce"] - row[BP]["dev_ce"],
                   dev_disagreements=int(np.count_nonzero(preds[PN] != preds[BP])), weight_diff=model_difference(self.models[PN], self.models[BP]),
                   same_state=None, new_best={c: False for c in CONDITIONS}, time_ratio=None, elapsed_s=self.clock() - self.t_program)
        self.history.append(row)
        say(f"\n[학습] epoch 1~{EPOCHS} · 배치 {BATCH_SIZE} · epoch 당 {-(-len(self.train_idx) // BATCH_SIZE):,} 배치 · 홀수 epoch PN_WEIGHTED 먼저, 짝수 epoch GLOBAL_BP 먼저")
        say(f"[epoch 0] 학습 전 dev 정확도 {fmt_pct(row[PN]['dev_accuracy'])} · CE {row[PN]['dev_ce']:.4f} (두 조건 같은 초기 모델 · dev 예측 불일치 {row['dev_disagreements']})")
        self._save_progress()

    def _train_epoch(self, c: str, e: int, order: np.ndarray) -> dict[str, Any]:
        self.stage = f"epoch {e} {c} 학습"
        Ws = self.models[c]
        backward = BACKWARD[c]
        X_all, y_all = self.X_all, self.y_all
        clock = self.clock
        B = BATCH_SIZE
        n = int(len(order))
        train_s = 0.0
        ce_sum = 0.0
        correct = 0
        bi = -1
        try:
            for bi, s in enumerate(range(0, n, B)):
                idx = order[s:s + B]                                         # 배치 준비 (시간 제외)
                X = X_all[idx]
                y = y_all[idx]
                t0 = clock()
                ce, logits = train_step(Ws, X, y, backward)                  # 순방향·손실·역방향·갱신 (순수 학습 시간)
                train_s += clock() - t0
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
        return {"train_accuracy": correct / n, "train_ce": ce_sum / n, "train_s": train_s, "n": n, "batches": bi + 1,
                "samples_per_s": n / train_s if train_s > 0 else None}

    def _first_step_check(self, c: str) -> None:
        exp = (self.first_expect or {}).get(c)
        same = exp is not None and all(np.array_equal(a, b) for a, b in zip(self.models[c], exp))
        self.checks["first_step"].append({"id": f"fs.{c}", "group": "실제 학습 첫 갱신", "name": f"{c}: epoch 1 첫 배치의 실제 갱신 = 학습 전 검산의 갱신",
                                          "status": "통과" if same else "실패", "detail": "네 행렬 비트 단위로 같음" if same else "다르다"})

    def _epoch(self, e: int) -> None:
        order = epoch_order(self.train_idx, e)                              # 이 epoch 에 한 번만 만든다
        order_sha = sha256_array(order)
        self.stage = f"epoch {e} 동일 상태 검산"
        t0 = self.clock()
        idx = order[:BATCH_SIZE]
        ss, _ = same_state_check(self.models[PN], self.X_all[idx], self.y_all[idx])
        ss = {"epoch": e, "weights": "PN_WEIGHTED 의 epoch 시작 가중치 스냅샷 (복사본)", "batch_first5": [int(v) for v in idx[:5]],
              "note": "배치 하나의 값 — 전체 배치를 대표하는 통계가 아니다", **ss}
        self.same_state.append(ss)
        self.times["same_state_s"] += self.clock() - t0
        first = PN if e % 2 == 1 else BP
        seq = (first, BP if first == PN else PN)
        res: dict[str, dict[str, Any]] = {}
        for c in seq:
            res[c] = self._train_epoch(c, e, order)
        self.stage = f"epoch {e} dev 평가"
        t1 = self.clock()
        preds = {}
        for c in CONDITIONS:
            ev = evaluate(self.models[c], self.X_dev, self.y_dev)
            if not math.isfinite(ev["ce"]):
                raise NonFinite(c, e, "dev 평가", "dev CE 가 유한하지 않다")
            res[c].update(dev_accuracy=ev["accuracy"], dev_ce=ev["ce"], dev_correct=ev["n_correct"])
            preds[c] = ev["pred"]
        self.times["dev_eval_s"] += self.clock() - t1
        new_best = {}
        for c in CONDITIONS:
            nb = better(res[c]["dev_correct"], res[c]["dev_ce"], self.best[c])
            if nb:
                self.best[c] = {"epoch": e, "dev_accuracy": res[c]["dev_accuracy"], "dev_ce": res[c]["dev_ce"], "dev_correct": res[c]["dev_correct"],
                                "W": [w.copy() for w in self.models[c]]}
            new_best[c] = nb
        row: dict[str, Any] = {"epoch": e, "first": first, "order_sha256": order_sha, PN: res[PN], BP: res[BP],
                               "time_ratio": res[PN]["train_s"] / res[BP]["train_s"] if res[BP]["train_s"] > 0 else None,
                               "dev_accuracy_diff_pp": 100.0 * (res[PN]["dev_accuracy"] - res[BP]["dev_accuracy"]),
                               "dev_ce_diff": res[PN]["dev_ce"] - res[BP]["dev_ce"],
                               "dev_disagreements": int(np.count_nonzero(preds[PN] != preds[BP])),
                               "weight_diff": model_difference(self.models[PN], self.models[BP]),
                               "same_state": {**ss["max_abs"], "all_close": ss["all_close"]}, "new_best": new_best,
                               "elapsed_s": self.clock() - self.t_program}
        self.history.append(row)
        self.epochs_done = e
        self._print_epoch(row)
        self._save_progress()

    def _print_epoch(self, row: dict[str, Any]) -> None:
        e = row["epoch"]
        L = [f"\n[epoch {e}/{EPOCHS}] {row['first']} 먼저 · 순서 해시 {row['order_sha256'][:12]}"]
        for c in CONDITIONS:
            r = row[c]
            L.append(f"  {c:<12} train 정확도 {fmt_pct(r['train_accuracy'])} · CE {r['train_ce']:.4f} → dev 정확도 {fmt_pct(r['dev_accuracy'])} · "
                     f"CE {r['dev_ce']:.4f} · 순수 학습 {r['train_s']:.2f}초" + (" · 최고 dev 갱신" if row["new_best"][c] else ""))
        wd, ss = row["weight_diff"], row["same_state"]
        L.append(f"  모델 간: dev 예측 불일치 {row['dev_disagreements']} · 가중치 최대 차 " + " · ".join(f"{m} {fmt_g(wd[m]['max_abs'])}" for m in MATS)
                 + (f" · 시간 비 PN/BP {row['time_ratio']:.3f}" if row["time_ratio"] else ""))
        L.append(f"  동일 상태 검산 (epoch 첫 배치 하나): 최대 차 P−N 대 D {fmt_g(ss['PmN_vs_D'])} · G {fmt_g(ss['G'])} · W {fmt_g(ss['W_after'])} "
                 f"({'허용 오차 안' if ss['all_close'] else '허용 오차 넘음'}) · 경과 {fmt_s(row['elapsed_s'])}")
        say("\n".join(L))

    def _save_progress(self) -> None:
        t0 = self.clock()
        self._write_history_csv()
        self._save_checks()
        self.times["save_s"] += self.clock() - t0

    # ---------------------------------------------------------------- test
    def _final_test(self) -> None:
        self.stage = "최종 test"
        t0 = self.clock()
        Xt, yt = self.data["x_test"], self.data["y_test"]
        res = {}
        for c in CONDITIONS:
            b = self.best[c]
            ev = evaluate(b["W"], Xt, yt)                                   # 선택한 모델마다 공식 test 에 한 번
            if not math.isfinite(ev["ce"]):
                raise NonFinite(c, b["epoch"], "test 평가", "test CE 가 유한하지 않다")
            res[c] = ev
        self.times["test_eval_s"] = self.clock() - t0
        cp, cb = res[PN]["correct"], res[BP]["correct"]
        n = int(len(yt))
        both, pn_only, bp_only, both_wrong = (int(np.count_nonzero(cp & cb)), int(np.count_nonzero(cp & ~cb)),
                                              int(np.count_nonzero(~cp & cb)), int(np.count_nonzero(~cp & ~cb)))
        diff_pp = 100.0 * (res[PN]["accuracy"] - res[BP]["accuracy"])
        formula_pp = (pn_only - bp_only) * 100.0 / n
        self.final = {"test": res, "paired": {
            "n_test": n, "both_correct": both, "PN_only_correct": pn_only, "BP_only_correct": bp_only, "both_wrong": both_wrong,
            "prediction_disagreements": int(np.count_nonzero(res[PN]["pred"] != res[BP]["pred"])),
            "sum_of_four": both + pn_only + bp_only + both_wrong, "sum_check": both + pn_only + bp_only + both_wrong == n,
            "accuracy_diff_pp": diff_pp, "formula_pp": formula_pp, "formula_check": abs(formula_pp - diff_pp) <= 1e-9}}

    # ---------------------------------------------------------------- 저장
    def _write_history_csv(self) -> None:
        header = ["epoch", "first_condition", "order_sha256"]
        for c in CONDITIONS:
            s = "PN" if c == PN else "BP"
            header += [f"{s}_train_accuracy", f"{s}_train_ce", f"{s}_dev_accuracy", f"{s}_dev_ce", f"{s}_train_seconds", f"{s}_samples_per_second"]
        header += ["time_ratio_PN_over_BP", "dev_accuracy_diff_pp_PN_minus_BP", "dev_ce_diff_PN_minus_BP", "dev_prediction_disagreements"]
        header += [f"maxabs_{m}_PN_minus_BP" for m in MATS] + ["relfro_all_PN_minus_BP"]
        header += ["same_state_max_PmN_minus_D", "same_state_max_G_diff", "same_state_max_W_after_diff", "same_state_all_close"]
        header += ["PN_new_best", "BP_new_best", "elapsed_seconds"]
        rows = []
        for h in self.history:
            r: list[Any] = [h["epoch"], h["first"], h["order_sha256"]]
            for c in CONDITIONS:
                x = h[c]
                r += [x.get("train_accuracy"), x.get("train_ce"), x["dev_accuracy"], x["dev_ce"], x.get("train_s"), x.get("samples_per_s")]
            r += [h["time_ratio"], h["dev_accuracy_diff_pp"], h["dev_ce_diff"], h["dev_disagreements"]]
            r += [h["weight_diff"][m]["max_abs"] for m in MATS] + [h["weight_diff"]["all"]["rel_fro"]]
            ss = h["same_state"] or {}
            r += [ss.get("PmN_vs_D"), ss.get("G"), ss.get("W_after"), ss.get("all_close")]
            r += [h["new_best"][PN], h["new_best"][BP], h["elapsed_s"]]
            rows.append(r)
        write_csv(self.dir / "history.csv", header, rows)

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
            conds[c] = {"selected_epoch": b["epoch"] if b else None, "best_dev_accuracy": b["dev_accuracy"] if b else None, "best_dev_ce": b["dev_ce"] if b else None,
                        "last_epoch": last["epoch"] if last else None, "last_dev_accuracy": last[c]["dev_accuracy"] if last else None,
                        "last_dev_ce": last[c]["dev_ce"] if last else None, **self._train_totals(c)}
            if self.final:
                t = self.final["test"][c]
                conds[c].update(test_accuracy=t["accuracy"], test_ce=t["ce"], test_correct=t["n_correct"])
        tp, tb = conds[PN]["train_seconds_total"], conds[BP]["train_seconds_total"]
        diff: dict[str, Any] = {"train_seconds": tp - tb, "time_ratio_PN_over_BP": tp / tb if tb > 0 else None}
        if conds[PN]["best_dev_accuracy"] is not None and conds[BP]["best_dev_accuracy"] is not None:
            diff["best_dev_accuracy_pp"] = 100.0 * (conds[PN]["best_dev_accuracy"] - conds[BP]["best_dev_accuracy"])
        if last:
            diff["last_dev_accuracy_pp"] = 100.0 * (last[PN]["dev_accuracy"] - last[BP]["dev_accuracy"])
            diff["last_dev_ce"] = last[PN]["dev_ce"] - last[BP]["dev_ce"]
        if self.final:
            diff["test_accuracy_pp"] = self.final["paired"]["accuracy_diff_pp"]
            diff["test_ce"] = conds[PN]["test_ce"] - conds[BP]["test_ce"]
        ss = self.same_state
        keys = ("PmN_vs_D", "G", "W_after")
        return {
            "format": "fc_v22/comparison/1", "program": PROGRAM, "version": VERSION, "status": self.status, "status_detail": self.status_detail,
            "error": self.error, "interrupted_at": self.where, "epochs_planned": EPOCHS, "epochs_done": self.epochs_done,
            "conditions": conds, "difference_PN_minus_BP": diff,
            "paired_test": self.final["paired"] if self.final else None,
            "same_state_checks": {"epochs": len(ss), "all_close_epochs": sum(1 for s in ss if s["all_close"]),
                                  "max_abs_over_epochs": {k: max(s["max_abs"][k] for s in ss) for k in keys} if ss else None,
                                  "note": "epoch 마다 첫 배치 하나 — 전체 배치를 대표하지 않는다"},
            "independent_training_last_epoch": ({"epoch": last["epoch"], "weight_difference": last["weight_diff"], "dev_prediction_disagreements": last["dev_disagreements"]}
                                                if last else None),
            "cost_model": cost_model(),
            "times_seconds": {**self.times, "program_elapsed": self.elapsed_s},
            "notes": ["한 seed · 한 초기화의 결과다 — 일반적인 우열로 해석하지 않는다.",
                      "test 는 조건마다 dev 로 고른 모델에 한 번만 적용했다.",
                      "순수 학습 시간은 이 PC · 이 BLAS 설정에서 한 번 잰 값이다."],
        }

    def _save_all(self) -> None:
        self.stage = "저장"
        t0 = self.clock()
        try:
            self.elapsed_s = self.clock() - self.t_program
            if self.config:
                self.config["finished"] = now_text()
                self.config["status"] = self.status
                write_json(self.dir / "config.json", self.config)
            else:
                write_json(self.dir / "config.json", {"format": "fc_v22/config/1", "program": PROGRAM, "version": VERSION, "status": self.status,
                                                      "data": {"source": self.data["source"]}, "output": {"run_dir": str(self.dir), "zip": str(self.zip_path)}})
            self._save_checks()
            if self.history:
                self._write_history_csv()
            if self.final:
                tr, tb_ = self.final["test"][PN], self.final["test"][BP]
                yt = self.data["y_test"]
                write_csv(self.dir / "test_predictions.csv",
                          ["test_index", "label", "pred_PN_WEIGHTED", "pred_GLOBAL_BP", "correct_PN_WEIGHTED", "correct_GLOBAL_BP"],
                          [[i, int(yt[i]), int(tr["pred"][i]), int(tb_["pred"][i]), int(tr["correct"][i]), int(tb_["correct"][i])] for i in range(len(yt))])
            for c in CONDITIONS:
                if self.best[c] is not None:
                    save_weights_npz(self.dir / f"best_{c}.npz", self.best[c]["W"])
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
            comp = None
        self._print_final(comp)

    def _print_final(self, comp: dict[str, Any] | None) -> None:
        say("\n" + "=" * 100)
        say(f"[결과] {self.status}")
        if self.final and comp:
            say("")
            for line in final_table(self, comp):
                say(line)
            p = self.final["paired"]
            say(f"\n  같은 test 10,000 장: 둘 다 정답 {p['both_correct']:,} · PN만 정답 {p['PN_only_correct']:,} · BP만 정답 {p['BP_only_correct']:,} · "
                f"둘 다 오답 {p['both_wrong']:,} · 예측 불일치 {p['prediction_disagreements']:,}")
            say(f"  검산: 네 조합의 합 {p['sum_of_four']:,} = test 수 {p['n_test']:,} ({'맞음' if p['sum_check'] else '틀림'}) · "
                f"(PN만 − BP만)×100/{p['n_test']:,} = {p['formula_pp']:+.4f} %p = 정확도 차 {p['accuracy_diff_pp']:+.4f} %p ({'맞음' if p['formula_check'] else '틀림'})")
        elif self.status_detail:
            say(f"  {self.status_detail}")
        say(f"\n  프로그램 전체 경과 {fmt_s(self.elapsed_s)}")
        say(f"  결과 폴더: {self.dir}")
        say(f"  결과 ZIP : {self.zip_path}" + ("" if self.saved_ok else " (만들지 못했다)"))


def final_table(ex: Experiment, comp: dict[str, Any]) -> list[str]:
    """완료 표 (한 표): 검산 · 최고 dev epoch · 마지막 dev 정확도 · test 정확도·CE · 정확도 차 (PN − BP) · 순수 학습 시간 · 처리량 · 시간 비."""
    C = comp["conditions"]
    D = comp["difference_PN_minus_BP"]
    pre = ex._all_pre_checks()
    n_ok = sum(1 for c in pre if c["status"] == "통과")
    fs_ok = sum(1 for c in ex.checks["first_step"] if c["status"] == "통과")
    ss = comp["same_state_checks"]
    rows = [
        ["학습 전 검산", f"통과 {n_ok}/{len(pre)}", f"통과 {n_ok}/{len(pre)}", "두 조건 공통"],
        ["첫 실제 갱신 = 검산 갱신", "예" if any(c["id"] == f"fs.{PN}" and c["status"] == "통과" for c in ex.checks["first_step"]) else "아니오",
         "예" if any(c["id"] == f"fs.{BP}" and c["status"] == "통과" for c in ex.checks["first_step"]) else "아니오", f"{fs_ok}/{len(ex.checks['first_step'])}"],
        ["동일 상태 검산 (epoch 첫 배치)", f"허용 오차 안 {ss['all_close_epochs']}/{ss['epochs']}", "같은 비교", "PN 스냅샷 하나에 두 함수"],
        ["최고 dev epoch", C[PN]["selected_epoch"], C[BP]["selected_epoch"], "-"],
        ["최고 dev 정확도", fmt_pct(C[PN]["best_dev_accuracy"]), fmt_pct(C[BP]["best_dev_accuracy"]), fmt_pp(D.get("best_dev_accuracy_pp"))],
        [f"마지막 epoch ({C[PN]['last_epoch']}) dev 정확도", fmt_pct(C[PN]["last_dev_accuracy"]), fmt_pct(C[BP]["last_dev_accuracy"]), fmt_pp(D.get("last_dev_accuracy_pp"))],
        ["test 정확도 (선택 모델)", fmt_pct(C[PN].get("test_accuracy")), fmt_pct(C[BP].get("test_accuracy")), fmt_pp(D.get("test_accuracy_pp"))],
        ["test CE (선택 모델)", f"{C[PN]['test_ce']:.4f}", f"{C[BP]['test_ce']:.4f}", fmt_signed(D.get("test_ce"))],
        ["순수 학습 시간 (합)", fmt_s(C[PN]["train_seconds_total"]), fmt_s(C[BP]["train_seconds_total"]),
         f"비 PN/BP {D['time_ratio_PN_over_BP']:.3f}" if D.get("time_ratio_PN_over_BP") else "-"],
        ["처리량 (표본/초)", f"{C[PN]['samples_per_second']:,.0f}" if C[PN]["samples_per_second"] else "-",
         f"{C[BP]['samples_per_second']:,.0f}" if C[BP]["samples_per_second"] else "-", "-"],
    ]
    return table(["항목", PN, BP, "PN − BP · 비"], rows)


# ======================================================================
# 요약 (summary_ko.txt)
# ======================================================================
def describe_source(src: dict[str, Any]) -> str:
    if src.get("kind") == "npz":
        return f"{src['path']} (npz)"
    return f"{src.get('folder')} (공식 IDX gzip 네 파일)"


def interpretation(ex: Experiment, comp: dict[str, Any]) -> list[str]:
    """관측값을 그대로 풀어 쓴다 (미리 정한 결론 없음)."""
    L: list[str] = []
    ss = ex.same_state
    all_ok = bool(ss) and all(s["all_close"] for s in ss)
    if ss:
        mx = comp["same_state_checks"]["max_abs_over_epochs"]
        if all_ok:
            rel = [s["max_PmN_vs_D_over_max_P_plus_N"] for s in ss if s.get("max_PmN_vs_D_over_max_P_plus_N") is not None]
            L.append(f"· 같은 상태 (같은 가중치·같은 배치) 에서 두 역방향 함수의 층별 순교정량 P−N 과 D, G, 가상 갱신 후 W 는 검사한 {len(ss)} 개 epoch 모두 "
                     f"허용 오차 (atol {ATOL:g} · rtol {RTOL:g}) 안에서 같았다. 최대 절대 차는 P−N 대 D {fmt_g(mx['PmN_vs_D'])} · G {fmt_g(mx['G'])} · "
                     f"W {fmt_g(mx['W_after'])} 이다" + (f" (P−N 대 D 의 차는 같은 층 max(P+N) 의 최대 {fmt_g(max(rel))} 배; float64 기계 엡실론은 2.2e-16)." if rel else ".")
                     + " 두 계산은 더하는 순서만 다르다 (P·W⁺ + N·W⁻ 와 N·W⁺ + P·W⁻ 를 따로 구한 뒤 W 쪽에서 Gp − Gn 으로 뺀다 대 D·W 를 한 번에).")
        else:
            bad = [s["epoch"] for s in ss if not s["all_close"]]
            L.append(f"· 같은 상태 검산에서 허용 오차를 넘은 epoch 이 있었다: {bad} (최대 절대 차 P−N 대 D {fmt_g(mx['PmN_vs_D'])} · G {fmt_g(mx['G'])} · "
                     f"W {fmt_g(mx['W_after'])}). checks.json 의 same_state_per_epoch 에서 층과 위치를 본다.")
    fb = ex.first_batch
    if fb:
        lay = fb["same_state"]["layers"]
        L.append("· 첫 배치에서 Σ|P−N|/Σ(P+N) 은 " + " → ".join(f"{m} {fmt_g(lay[m]['sum_abs_PmN_over_sum_PplusN'])}" for m in reversed(MATS))
                 + ", P 와 N 이 같은 칸에서 동시에 양수인 수는 " + " · ".join(f"{m} 쪽 {lay[m]['both_positive_cells']}/{lay[m]['cells']}" for m in reversed(MATS))
                 + " 였다. 출력에서는 두 채널이 겹치지 않지만, 은닉층으로 갈수록 한 뉴런에 올리라는 요청과 내리라는 요청이 함께 쌓이고 순교정량은 그 차이로만 남는다. "
                   "PN_WEIGHTED 는 이 두 값을 따로 들고 내려가서 W 쪽에서만 Gp − Gn 으로 뺀다.")
    hist = [h for h in ex.history if h["epoch"] >= 1]
    if hist:
        h1, hl = hist[0], hist[-1]
        if hl["weight_diff"]["all"]["max_abs"] == 0.0:
            L.append(f"· 독립 학습 epoch {hl['epoch']} 끝까지 두 모델의 가중치가 비트 단위로 같았다.")
        else:
            L.append(f"· 독립 학습 중 두 모델의 실제 가중치 최대 차는 epoch {h1['epoch']} 끝 {fmt_g(h1['weight_diff']['all']['max_abs'])} → epoch {hl['epoch']} 끝 "
                     f"{fmt_g(hl['weight_diff']['all']['max_abs'])} (전체 상대 차 ‖W_PN − W_BP‖_F/‖W_BP‖_F {fmt_g(hl['weight_diff']['all']['rel_fro'])}), "
                     f"마지막 epoch dev 예측 불일치 {hl['dev_disagreements']} 건이었다."
                     + (" 같은 상태 검산은 허용 오차 안이었으므로, 이 차이는 연산 순서가 다른 두 계산의 반올림 차이가 학습 중 쌓인 것으로 볼 수 있다 "
                        "(두 모델을 동기화하지 않았다)." if all_ok else ""))
    if ex.final:
        p = ex.final["paired"]
        L.append(f"· 선택 모델의 test 정확도 차 (PN − BP) 는 {fmt_pp(p['accuracy_diff_pp'])} 이다 (PN만 정답 {p['PN_only_correct']} · BP만 정답 {p['BP_only_correct']} · "
                 f"예측 불일치 {p['prediction_disagreements']}). 한 seed · 한 초기화의 결과라 일반적인 우열로 해석하지 않는다.")
    C = comp["conditions"]
    r = comp["difference_PN_minus_BP"].get("time_ratio_PN_over_BP")
    if r:
        cm = comp["cost_model"]
        L.append(f"· 순수 학습 시간 합은 PN {fmt_s(C[PN]['train_seconds_total'])} · BP {fmt_s(C[BP]['train_seconds_total'])} (비 PN/BP {r:.3f}) 이다. "
                 "순방향·손실·갱신은 두 조건이 같은 함수이므로 계산 차이는 역방향 함수뿐이다: PN 은 층마다 요청 행렬곱 2 번 (Gp, Gn) · 전달 행렬곱 4 번 · W⁺/W⁻ 생성, "
                 f"BP 는 요청 1 번 · 전달 1 번. 행렬곱 곱셈-덧셈 수 이론 비는 {cm['ratio_PN_over_BP']:.3f}, 배치당 오차 배열은 PN {cm['error_signal_bytes_per_batch'][PN]:,} 바이트 · "
                 f"BP {cm['error_signal_bytes_per_batch'][BP]:,} 바이트다. 시간은 이 PC · 이 BLAS 설정에서 한 번 잰 값이다.")
    return L


def build_summary(ex: Experiment, comp: dict[str, Any]) -> str:
    d = ex.data
    L: list[str] = []
    L.append(f"{PROGRAM} {VERSION} — MNIST 완전연결망 (784 → 128 → 64 → 32 → 10): 양수·음수 오차 병렬 전달 (PN_WEIGHTED) 대 전역 역전파 (GLOBAL_BP)")
    L.append(f"상태: {ex.status}" + (f" — {ex.status_detail}" if ex.status_detail else ""))
    L.append(f"결과 폴더 (절대 경로): {ex.dir}")
    L.append(f"결과 ZIP (절대 경로): {ex.zip_path}")
    split = (f" · 학습 {len(ex.train_idx):,} · dev {len(ex.dev_idx):,}" if hasattr(ex, "train_idx") else "")
    L.append(f"자료: {describe_source(d['source'])} · 공식 MNIST 여부: {'예' if d['standard'] else '아니오'} ({d['standard_reason']}){split} · test {len(d['y_test']):,}")
    L.append(f"설정: SEED {SEED} · EPOCHS {EPOCHS} · BATCH_SIZE {BATCH_SIZE} · EVAL_BATCH {EVAL_BATCH} · ETA_HIDDEN {ETA_HIDDEN:g} (W1~W3) · ETA_HEAD {ETA_HEAD:g} (W4) · "
             f"float64 · BLAS 스레드 1 · 편향·모멘텀·감쇠 없음" + (f" · 기본값과 다름: {', '.join(changed_settings())}" if changed_settings() else ""))
    env = ex.env or {}
    if env:
        L.append(f"환경: Python {env.get('python')} · NumPy {env.get('numpy')} · {env.get('platform')} · CPU {env.get('cpu_count')} · 프로그램 SHA-256 "
                 f"{str(ex.config.get('program_sha256', ''))[:16]}")
    T = comp["times_seconds"]
    L.append(f"시간: 시작 {ex.started} · 프로그램 전체 경과 {fmt_s(T['program_elapsed'])} · 순수 학습 PN {fmt_s(comp['conditions'][PN]['train_seconds_total'])} · "
             f"BP {fmt_s(comp['conditions'][BP]['train_seconds_total'])} · 검산 {fmt_s(T['checks_s'])} · 워밍업 {fmt_s(T['warmup_s'])} · "
             f"동일 상태 검산 {fmt_s(T['same_state_s'])} · dev 평가 {fmt_s(T['dev_eval_s'])} · test 평가 {fmt_s(T['test_eval_s'])} · 저장 {fmt_s(T['save_s'])}")
    if ex.error or ex.where:
        parts = []
        if ex.error:
            parts.append(", ".join(f"{k} = {v}" for k, v in ex.error.items() if k != "traceback"))
        if ex.where:
            parts.append(f"멈춘 위치: 조건 {ex.where.get('condition')} · epoch {ex.where.get('epoch')} · 배치 {ex.where.get('batch')}")
        L.append("[미완료 기록] " + " · ".join(parts) + (" (오류 추적은 comparison.json 의 error.traceback)" if ex.error and "traceback" in ex.error else ""))
    L.append("")

    # 1. 검산
    pre = ex._all_pre_checks()
    groups: dict[str, list[int]] = {}
    for c in pre:
        g = groups.setdefault(c["group"], [0, 0])
        g[0] += c["status"] == "통과"
        g[1] += 1
    L.append("[1. 학습 전 검산] 복사본으로 하며 두 모델의 초기 상태 · 데이터 순서 · 순수 학습 시간에 영향을 주지 않는다. 학습과 같은 함수를 쓰고 반복문 참조 구현은 검산에만 쓴다.")
    L.append(f"  통과 {sum(v[0] for v in groups.values())}/{len(pre)}: " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()))
    for c in pre:
        if c["status"] != "통과":
            L.append(f"  실패: [{c['group']}] {c['name']} — {c['detail']}"
                     + (f" · 위치 {c['at']} 계산 {c.get('value')!r} 기준 {c.get('reference')!r}" if c.get("at") is not None else ""))
    fb = ex.first_batch
    if fb:
        lay = fb["same_state"]["layers"]
        L.append(f"  ③ 실제 첫 배치 (epoch 1 배치 1 · {len(fb['labels'])} 장 · 공통 초기값): 같은 가중치·같은 배치에 두 역방향 함수를 적용한 층별 비교")
        L += table(["행렬", "max|(P−N)−D|", "max|G_PN−G_BP|", "max|W_PN−W_BP| (갱신 후)", "ΣP", "ΣN", "P·N 동시 양수 칸 (뉴런)", "max(P+N)", "Σ|P−N|/Σ(P+N)"],
                   [[m, fmt_g(lay[m]["PmN_vs_D"]["max_abs_diff"]), fmt_g(lay[m]["G"]["max_abs_diff"]), fmt_g(lay[m]["W_after"]["max_abs_diff"]),
                     fmt_g(lay[m]["sum_P"]), fmt_g(lay[m]["sum_N"]), f"{lay[m]['both_positive_cells']}/{lay[m]['cells']} ({lay[m]['both_positive_neurons']}/{lay[m]['neurons']})",
                     fmt_g(lay[m]["max_P_plus_N"]), fmt_g(lay[m]["sum_abs_PmN_over_sum_PplusN"])] for m in reversed(MATS)])
        ref = fb["reference"]
        L.append("  첫 배치 수치 — 코드로 계산한 값과 요청서 참고값 (참고값은 대조만 하고 합격 기준으로 쓰지 않는다; 정수·목록은 정확히, 실수는 rtol 1e-6 · atol 1e-12)")
        if not ref["applicable"]:
            L.append(f"  참고값 적용 안 됨: {ref['reason']} — 계산값만 기록한다.")

        def show(v: Any) -> str:
            if isinstance(v, float):
                return f"{v:.14f}" if abs(v) >= 0.1 else f"{v:.12e}"
            return str(v)
        L += table(["항목", "계산값", "참고값", "결과"], [[r["item"], show(r["computed"]), show(r["reference"]), r["result"]] for r in ref["rows"]])
    for c in ex.checks["first_step"]:
        L.append(f"  실제 학습: {c['name']} — {c['status']} ({c['detail']})")
    if ex.warmup:
        L.append(f"  워밍업: 조건마다 {ex.warmup['batches_per_condition']} 배치를 공통 초기값의 복사본으로 train_step ({fmt_s(ex.warmup['seconds'])}) · "
                 f"실제 모델 해시 그대로 {ex.warmup['models_unchanged']}")
    L.append("")

    # 2. epoch 별 성능·시간
    hist = ex.history
    if hist:
        L.append("[2. epoch 별 성능·시간] train 은 갱신 전 예측 (표본 가중 평균), dev 는 epoch 끝 상태. 순수 학습 초 = train_step 만 (배치 준비·검산·평가·저장 제외)")
        rows = []
        for h in hist:
            e = h["epoch"]
            a, b = h[PN], h[BP]
            rows.append([e, h["first"] or "-", fmt_pct(a.get("train_accuracy")), f"{a['train_ce']:.4f}" if e else "-", fmt_pct(a["dev_accuracy"]), f"{a['dev_ce']:.4f}",
                         fmt_pct(b.get("train_accuracy")), f"{b['train_ce']:.4f}" if e else "-", fmt_pct(b["dev_accuracy"]), f"{b['dev_ce']:.4f}",
                         fmt_pp(h["dev_accuracy_diff_pp"]), f"{a['train_s']:.2f}" if e else "-", f"{b['train_s']:.2f}" if e else "-",
                         f"{h['time_ratio']:.3f}" if h["time_ratio"] else "-"])
        L += table(["epoch", "먼저", "PN train", "PN train CE", "PN dev", "PN dev CE", "BP train", "BP train CE", "BP dev", "BP dev CE", "dev 차 (PN−BP)",
                    "PN 학습초", "BP 학습초", "PN/BP"], rows)
        L.append("")
        L.append("[3. 모델 간 차이] 독립 학습 — 각자의 실제 가중치를 epoch 끝에 비교 (동기화하지 않는다). 동일 상태 검산 — 매 epoch 첫 배치 직전 PN 가중치 스냅샷 하나에 "
                 "두 역방향 함수를 적용 (배치 하나의 값, 전체 배치를 대표하지 않는다)")
        rows = []
        ss_by_e = {s["epoch"]: s for s in ex.same_state}
        for h in hist:
            e = h["epoch"]
            wd = h["weight_diff"]
            s = ss_by_e.get(e)
            if s:
                lay = s["layers"]
                ssx = (f"{fmt_g(s['max_abs']['PmN_vs_D'])} / {fmt_g(s['max_abs']['G'])} / {fmt_g(s['max_abs']['W_after'])}",
                       "예" if s["all_close"] else "아니오",
                       " · ".join(str(lay[m]["both_positive_cells"]) for m in ("W3", "W2", "W1")),
                       " · ".join(fmt_g(lay[m]["max_P_plus_N"]) for m in ("W3", "W2", "W1")),
                       " · ".join(fmt_g(lay[m]["sum_abs_PmN_over_sum_PplusN"]) for m in ("W3", "W2", "W1")))
            else:
                ssx = ("-", "-", "-", "-", "-")
            rows.append([e, h["dev_disagreements"]] + [fmt_g(wd[m]["max_abs"]) for m in MATS] + [fmt_g(wd["all"]["rel_fro"])] + list(ssx))
        L += table(["epoch", "dev 예측 불일치", "max|ΔW1|", "max|ΔW2|", "max|ΔW3|", "max|ΔW4|", "상대 차 (전체)", "동일 상태 max 차 P−N·D / G / W", "허용 오차 안",
                    "P·N 동시 양수 칸 W3·W2·W1", "max(P+N) W3·W2·W1", "Σ|P−N|/Σ(P+N) W3·W2·W1"], rows)
        L.append("  (max|ΔW_l| = max|W_l(PN) − W_l(BP)| · 상대 차 = ‖W_PN − W_BP‖_F/‖W_BP‖_F, 네 행렬 전체)")
        L.append("")

    # 4. 최종
    if ex.final:
        L.append("[4. 최종 표] 조건마다 epoch 1 이후 dev 정확도 최고 (동률이면 dev CE 작은 쪽 → 먼저 도달한 쪽) 모델을 골라 공식 test 10,000 장에 한 번씩")
        L += final_table(ex, comp)
        p = ex.final["paired"]
        L.append("")
        L.append(f"[5. 짝지은 test 비교] 둘 다 정답 {p['both_correct']:,} · PN만 정답 {p['PN_only_correct']:,} · BP만 정답 {p['BP_only_correct']:,} · 둘 다 오답 {p['both_wrong']:,} · "
                 f"예측 불일치 {p['prediction_disagreements']:,}")
        L.append(f"  검산: 네 조합의 합 {p['sum_of_four']:,} = test 수 {p['n_test']:,} ({'맞음' if p['sum_check'] else '틀림'}) · (PN만 − BP만)×100/{p['n_test']:,} = {p['formula_pp']:+.4f} %p · "
                 f"정확도 차 {p['accuracy_diff_pp']:+.4f} %p ({'일치' if p['formula_check'] else '불일치'})")
        L.append("")
    cm = comp["cost_model"]
    mm = cm["multiply_adds_per_batch"]
    L.append(f"[6. 계산·저장 비용 (이론값, 배치 {cm['batch']})] 행렬곱 곱셈-덧셈 수 — BP: 순방향 {mm[BP]['forward']:,} · 요청 {mm[BP]['requests']:,} · 전달 {mm[BP]['propagate']:,} · "
             f"합 {mm[BP]['total']:,} / PN: 순방향 {mm[PN]['forward']:,} · 요청 {mm[PN]['requests']:,} · 전달 {mm[PN]['propagate']:,} · 합 {mm[PN]['total']:,} "
             f"(비 {cm['ratio_PN_over_BP']:.3f})")
    L.append(f"  배치당 오차 배열: BP {cm['error_signal_bytes_per_batch'][BP]:,} 바이트 (D) · PN {cm['error_signal_bytes_per_batch'][PN]:,} 바이트 (P, N) · "
             f"PN 의 추가 임시 배열 W⁺·W⁻ {cm['temporary_bytes_per_batch'][PN]['W+ + W-']:,} 바이트 · Gp·Gn·G {cm['temporary_bytes_per_batch'][PN]['Gp + Gn + G']:,} 바이트 "
             f"(BP 의 G {cm['temporary_bytes_per_batch'][BP]['G']:,} 바이트). {cm['note']}")
    r = comp["difference_PN_minus_BP"].get("time_ratio_PN_over_BP")
    if r:
        L.append(f"  실측: 순수 학습 시간 비 PN/BP {r:.3f} · 처리량 PN {comp['conditions'][PN]['samples_per_second']:,.0f} · BP {comp['conditions'][BP]['samples_per_second']:,.0f} 표본/초")
    L.append("")
    L.append("[7. 해석] (관측값을 풀어 쓴 것 — 미리 정한 결론이 아니다)")
    L += interpretation(ex, comp)
    L.append("")
    L.append("[8. 파일] config.json (설정·버전·환경·데이터 경로·분할·해시) · checks.json (합성 검산·첫 배치·epoch 별 동일 상태 검산) · history.csv (epoch 별 성능·시간·모델 간 차이) · "
             "comparison.json (최종 수치·짝지은 비교) · test_predictions.csv (이미지 번호·정답·두 예측·정오) · best_PN_WEIGHTED.npz · best_GLOBAL_BP.npz (W1~W4) · "
             "summary_ko.txt — CSV 는 UTF-8 BOM, 나머지는 UTF-8. 원본 데이터는 넣지 않았다.")
    L.append("[주의] 한 seed · 한 초기화 · 한 PC 의 결과다. test 는 선택 뒤 조건마다 한 번만 평가했다. 두 모델은 학습 중 서로의 가중치나 계산 결과로 자기 상태를 덮어쓰지 않았다.")
    return "\n".join(L) + "\n"


# ======================================================================
# 메뉴
# ======================================================================
def run_comparison() -> int:
    t_program = time.perf_counter()
    try:
        validate_settings()
    except V22Error as exc:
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
        say(f"\n[저장 위치 오류] {script_dir() / 'runs_v22'} 에 결과 폴더를 만들 수 없다 ({exc}). .py 를 쓰기 가능한 폴더로 옮겨 다시 실행한다.")
        return 1
    try:
        return ex.run()
    except KeyboardInterrupt:
        say("\n[중단] 저장 중 Ctrl+C — 결과 폴더에 일부만 남았을 수 있다.")
        return 130


def interactive_menu() -> int:
    say(f"\n{PROGRAM} {VERSION} — MNIST 완전연결망 (784 → 128 → 64 → 32 → 10)")
    say("  1. 양수·음수 병렬 전달과 전역 역전파 비교 실행")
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
