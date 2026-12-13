#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fc_v21_mnist_dual_trace_A.py (버전 21.0.0)
MNIST 완전연결망 (784 → 128 → 64 → 32 → 10) 에서 양수·음수 교정 P·N 을 병렬로 전달하고 가중치에서만 중화하는 A안 (A_NEUTRAL, F = 1) 을,
같은 망·같은 P·N 전달에 v20 의 간선별 충돌 계수 F 를 곱하는 규칙 (V20_CONFLICT) 과 비교한다. 한 초기화 · 한 seed.

[필요 패키지] Python 3.10 이상 · NumPy (자동으로 설치하지 않는다: pip install numpy). PyTorch·autograd 는 쓰지 않는다.
[실행] PyCharm 에서 이 파일 Run → 메뉴 "1. MNIST 완전연결망 A안·v20 규칙 비교 실행" (Enter = 1). 그 뒤에는 묻지 않고
   입력 확인 → 소형 수식 검산 → 두 조건의 같은 초기화 → 학습·dev 검증 → 조건마다 best 선택 → 같은 공식 test 에 1 회씩 → 차이 요약·저장.
   epoch 예산 = 아래 EPOCHS 한 곳 (기본 10; 100 등으로 바꾼다). 결과 = 이 .py 옆 runs_v21/run_<날짜_시각>/ (분석용 소형 ZIP 포함).
   Ctrl+C → 두 조건 모두 마친 마지막 epoch 경계가 저장돼 있다. 다시 Run → 1 이면 같은 설정·데이터·초기화의 미완료 실행만 이어 갈지 묻는다.
   MNIST (읽기만 한다, 내려받지 않는다): .py 옆 data\\mnist 또는 C:\\Users\\ginok\\PyCharmMiscProject\\data\\mnist 의 mnist_uint8.npz →
   없으면 같은 폴더나 C:\\Users\\ginok\\PyCharmMiscProject\\mnist_cach\\MNIST\\raw 의 공식 IDX gzip 네 파일 → 둘 다 없을 때만 폴더를 한 번 묻는다.
[핵심 계산] CPU float64 · NumPy 배치 행렬곱 · 편향 0 · ReLU (q = 1, 임계 0, g = 1)
   순방향  Z = X·Wᵀ, A = max(Z, 0), mask = 1[Z > 0];  z = h·Hᵀ, p = softmax(z), δ = onehot(y) − p (모든 표본·10 출력)
   시작    P = max(δ, 0), N = max(−δ, 0) (출력 mask = 1);  은닉 Lp = mask·P, Ln = mask·N
   전달    S = |X|·|W|ᵀ, Ap = Lp/S, An = Ln/S (S > 0 만, epsilon 없음),  P_prev = |X| ⊙ (Ap·W⁺ + An·W⁻),  N_prev = |X| ⊙ (An·W⁺ + Ap·W⁻)
           (W⁺ = max(W, 0), W⁻ = max(−W, 0); H → W3 → W2 → W1, 갱신 전 W 로; 픽셀로는 보내지 않는다; 두 조건이 같은 함수를 쓴다)
   요청    은닉 Gp = Lpᵀ·X/B, Gn = Lnᵀ·X/B (T 를 다시 곱하지 않는다);  출력 Gp = mean_b(max(δ,0)·h·R), Gn = mean_b(max(−δ,0)·h·R), R = |H·h|/Σ_i|H·h|
   중화    U = Gp − Gn, V = Gp + Gn (V = 0 → 수정 없음).  A_NEUTRAL: J = U.  V20_CONFLICT: J = (0.5 + 0.5·clip(|U|/V, 0, 1))·U
   갱신    은닉 Δr = η_hidden·n_in·W0·J, r = clip(r + Δr, −0.95, 3), W = W0·(1 + r) (클리핑 전 ΔW = η_hidden·J)
           출력 Q = H + η_head·J, H > 0 → max(Q, 0), H < 0 → min(Q, 0), H = 0 → 0.  네 행렬의 수정량을 같은 배치의 갱신 전 상태로 구한 뒤 동시에 적용
   초기값  W0 = (2·비트 − 1)/√n_in (비트 = PCG64(SeedSequence([20251011, 19, l, j]))), H0 = default_rng([20251011, 9090, 32]) 정규 × 0.01/√32
   자료    공식 train 60,000 → 학습 50,000 · dev 10,000 (클래스 비례, default_rng([seed, 107])) · epoch e 순서 default_rng([seed, 1010, e, 11])
           픽셀 = uint8 → float64 → /255 한 번. batch 16 · 평가 묶음 256 · η_hidden 0.001 · η_head 0.01. 두 조건의 차이는 F 를 곱하는지뿐이다.
[검산 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것]
  한 것 (Linux 컨테이너 · CPU 4 코어 · Python 3.13 · NumPy 2.5 · BLAS 1 스레드):
   · 매 실행 자동 소형 수식 검산 (가·나·다) 37/37 통과: 간선별 P·N 반복문 = 병렬 행렬식 = v20 D·M 참조식 (여러 층, 최대 차 2.2e-16) ·
     D 하나만 전달한 순수정량 = A안 · 4절 분배 예시 · 음수 교환·두 음수 경로 복원 · 0 간선·0 입력·비활성 · P = N > 0 과 P = N = 0 ·
     총량 보존 · 0 경계 · 짧은 배치 · F 예시 (0.01 · 0.00504950495) · (0.5, 0.5) → 0 · 처리 순서 무관
   · --self-test (메뉴에 없음) 12/12: 구조·초기값 · 공식 클래스별 수로 dev 수 [987, 1124, …] 재현 · npz/IDX gzip 읽기·잘못된 magic 거부 ·
     합성 자료 전체 흐름 · 첫 배치 동일성·독립성 · 조건 번갈아 실행 · 짝지은 검산식 · Ctrl+C 뒤 이어 가기 = 연속 실행
   · 합성 전체 크기 IDX (60,000/10,000 · 공식 MNIST 아님) 로 인자 없이 메뉴 1 → EPOCHS 10 끝까지, 도중 Ctrl+C 뒤 이어 가기 = 연속 실행
     (모델 비트 일치) · epoch 당 순수 학습 A 약 4~5 초 · v20 약 5.5~6.5 초 (이 CPU; 합성 자료라 정확도 수치는 의미 없다)
  하지 못한 것: 공식 MNIST 로 실행 (이 환경에 없다) — 요청서의 첫 배치 기준값 대조는 사용자 PC 에서 처음 실행된다 · Windows·PyCharm 화면.
"""
from __future__ import annotations

import os

EPOCHS = 10                        # 학습 epoch 예산 — 이 한 곳에서 바꾼다 (예: 100)
BLAS_THREADS = 1                   # 두 조건이 같은 BLAS 스레드 수로 계산한다 (NumPy 를 불러오기 전에 정한다)
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = str(BLAS_THREADS)

import argparse
import contextlib
import csv
import datetime as _dt
import gzip
import hashlib
import io
import json
import math
import platform
import shutil
import signal
import struct
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

try:
    import numpy as np
except ImportError as _exc:                 # main() 에서 설치 방법을 안내한다
    np = None  # type: ignore[assignment]
    _NUMPY_ERROR = str(_exc)
else:
    _NUMPY_ERROR = ""

VERSION = "21.0.0"
PROGRAM = "fc_v21_mnist_dual_trace_A"

# ======================================================================
# 설정 (두 조건 공통)
# ======================================================================
SEED = 20251011
BATCH_SIZE = 16
EVAL_BATCH = 256
ETA_HIDDEN = 0.001
ETA_HEAD = 0.01
R_MIN, R_MAX = -0.95, 3.0
DIMS = (784, 128, 64, 32, 10)               # 입력 → 은닉 1·2·3 → 숫자 출력
SIGN_TAG = 19                              # 은닉층 초기 부호 흐름 태그 (v20 과 같은 규칙)
N_DEV = 10000                              # 공식 train 60,000 중 dev
CONDITIONS = ("A_NEUTRAL", "V20_CONFLICT")
USE_F = {"A_NEUTRAL": False, "V20_CONFLICT": True}
COND_KO = {"A_NEUTRAL": "A안 (F = 1)", "V20_CONFLICT": "v20 규칙 (F = 0.5 + 0.5·C)"}
MATS = ("W1", "W2", "W3", "W4")             # W4 = 출력 H
ATOL, RTOL = 1e-12, 1e-10                  # 소형 float64 검산 허용 오차
REF_ATOL, REF_RTOL = 1e-12, 1e-6           # 첫 배치 기준값 (반올림된 표) 대조 허용 오차
BOOT_REPS = 10000
BOOT_SEED = (SEED, 2100)

DEFAULT_MNIST_DIR = r"C:\Users\ginok\PyCharmMiscProject\data\mnist"
DEFAULT_IDX_DIR = r"C:\Users\ginok\PyCharmMiscProject\mnist_cach\MNIST\raw"
NPZ_NAME = "mnist_uint8.npz"
NPZ_KEYS = ("x_train", "y_train", "x_test", "y_test")
IDX_NAMES = {"x_train": "train-images-idx3-ubyte.gz", "y_train": "train-labels-idx1-ubyte.gz",
             "x_test": "t10k-images-idx3-ubyte.gz", "y_test": "t10k-labels-idx1-ubyte.gz"}
# 공식 MNIST 의 클래스별 수 — "표준 원본" 여부를 정할 때만 쓴다 (첫 배치 기준값은 표준 원본·기본 설정에서만 대조한다)
MNIST_TRAIN_COUNTS = (5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949)
MNIST_TEST_COUNTS = (980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009)
# 요청서에 적힌 첫 배치 검산 기준값 (표준 원본 MNIST · 기본 설정에서 직접 계산한 값). 결과로 쓰지 않고 대조에만 쓴다.
FIRST_BATCH_REF: dict[str, Any] = {
    "indices": [12157, 5407, 29337, 58992, 2150, 8659, 7246, 44177, 47717, 33147, 23295, 10981, 13547, 58551, 9719, 13033],
    "labels": [5, 7, 1, 4, 8, 8, 5, 9, 7, 9, 1, 8, 0, 4, 6, 0],
    "ce": 2.30258028901294, "correct": 2,
    "dW_fro": {"A_NEUTRAL": {"W1": 3.121418990e-5, "W2": 6.057407542e-5, "W3": 1.793406090e-4, "W4": 2.787034099e-4},
               "V20_CONFLICT": {"W1": 1.619933932e-5, "W2": 3.409537506e-5, "W3": 1.192717695e-4, "W4": 2.271291536e-4}},
    "dev_counts": [987, 1124, 993, 1022, 974, 904, 986, 1044, 975, 991],
}
# 참고 묶음 first_batch_reference.json 의 자세한 값 (프로그램은 그 파일 없이 실행된다) — 참고 대조만 하고 멈추지 않는다
FIRST_BATCH_REF_EXTRA: dict[str, dict[str, float]] = {
    "W4": {"U_abs_mean": 0.0006230684221893731, "V_mean": 0.0014462594465119718, "F_times_U_abs_mean": 0.0004978891158304904,
           "delta_difference_l2": 6.620188316028206e-05},
    "W3": {"U_abs_mean": 0.0013478239255428342, "V_mean": 0.007104414207857961, "F_times_U_abs_mean": 0.0008764153173488182,
           "delta_difference_l2": 6.109168180988572e-05, "sum_abs_D_over_sum_M": 0.5474302998890083},
    "W2": {"U_abs_mean": 0.00032504059493294825, "V_mean": 0.004609661604065452, "F_times_U_abs_mean": 0.0001825041723285831,
           "delta_difference_l2": 2.6616471029726217e-05, "sum_abs_D_over_sum_M": 0.1680791861098441},
    "W1": {"U_abs_mean": 3.655015446148407e-05, "V_mean": 0.0021391866239310327, "F_times_U_abs_mean": 1.8849080214583367e-05,
           "delta_difference_l2": 1.5024873876882776e-05, "sum_abs_D_over_sum_M": 0.03515292677097276},
}
RUN_FORMAT = "fc_v21/run/1"
STATE_FORMAT = "fc_v21/state/1"
MODEL_FORMAT = "fc_v21/model/1"
RESUME_FORMAT = "fc_v21/resume/1"
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS")


# ======================================================================
# 공통 도구
# ======================================================================
class V21Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류."""


class DataError(V21Error):
    pass


class CheckFailed(V21Error):
    pass


class Interrupted(Exception):
    pass


class QuitRequested(Exception):
    pass


def say(msg: str = "") -> None:
    print(msg, flush=True)


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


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
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def dumps(o: Any, indent: int | None = 2) -> str:
    return json.dumps(jsonable(o), ensure_ascii=False, indent=indent)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """같은 폴더의 임시 파일에 쓰고 fsync 한 뒤 os.replace (Windows 의 일시적 잠금은 몇 번 다시 시도한다)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.25)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def write_json(path: Path, obj: Any) -> None:
    atomic_write_bytes(path, (dumps(obj) + "\n").encode("utf-8"))


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow(["" if v is None else v for v in jsonable(list(r))])
    atomic_write_bytes(path, buf.getvalue().encode("utf-8"))


def fmt_pct(x: Any) -> str:
    return "-" if x is None else f"{100.0 * float(x):.2f}%"


def fmt_g(x: Any, sig: int = 4) -> str:
    """None → '-' · 정확히 0 → '0' · 아주 작거나 큰 값은 과학적 표기 (0 이 아닌 값을 0 처럼 보이게 반올림하지 않는다)."""
    if x is None:
        return "N/A"
    x = float(x)
    if x == 0.0:
        return "0"
    if not math.isfinite(x):
        return str(x)
    if abs(x) < 1e-3 or abs(x) >= 1e6:
        return f"{x:.{sig - 1}e}"
    return f"{x:.{sig}g}"


def fmt_diff(x: Any, unit: str = "") -> str:
    """차이: 정확히 0 이면 '0 (정확히)', 아니면 부호를 붙인 값 (작으면 과학적 표기)."""
    if x is None:
        return "N/A"
    x = float(x)
    if x == 0.0:
        return f"0{unit} (정확히)"
    s = f"{x:+.3e}" if abs(x) < 1e-3 or abs(x) >= 1e6 else f"{x:+.4g}"
    return s + unit


def fmt_s(sec: float) -> str:
    sec = float(sec)
    if sec < 120:
        return f"{sec:.1f}초"
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}시간 {m}분 {s}초" if h else f"{m}분 {s}초"


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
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


class StopFlag:
    """Ctrl+C 첫 번째: 진행 중 배치를 마친 경계에서 멈추도록 표시만 한다 (두 조건 모두 마친 마지막 epoch 경계는 이미 저장돼 있다).
    두 번째: 즉시 KeyboardInterrupt. 저장 도중 (critical) 에는 즉시 중단을 미뤘다가 끝에서 일으킨다."""

    def __init__(self) -> None:
        self.requested = False
        self._old: Any = None
        self._crit = 0
        self._pending = False
        self._installed = False

    def __enter__(self) -> "StopFlag":
        if threading.current_thread() is threading.main_thread():
            with contextlib.suppress(ValueError, OSError):
                self._old = signal.getsignal(signal.SIGINT)
                signal.signal(signal.SIGINT, self._handler)
                self._installed = True
        return self

    def _handler(self, signum: int, frame: Any) -> None:
        if self.requested:
            if self._crit:
                self._pending = True
                return
            raise KeyboardInterrupt
        self.requested = True
        say("\n[중단 요청] 진행 중 배치를 마치고 멈춘다 (두 조건 모두 마친 마지막 epoch 경계에서 다시 시작할 수 있다). 한 번 더 누르면 즉시 멈춘다.")

    @contextlib.contextmanager
    def critical(self) -> Iterator[None]:
        self._crit += 1
        try:
            yield
        finally:
            self._crit -= 1
            if not self._crit and self._pending:
                self._pending = False
                raise KeyboardInterrupt

    def __exit__(self, *exc: Any) -> None:
        if self._installed:
            signal.signal(signal.SIGINT, self._old)


def env_record() -> dict[str, Any]:
    rec: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
                           "processor": platform.processor(), "cpu_count": os.cpu_count(), "numpy": np.__version__,
                           "blas_threads_setting": BLAS_THREADS, "thread_env": {k: os.environ.get(k) for k in THREAD_ENV}}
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


# ======================================================================
# MNIST 원본 읽기 (읽기 전용 · 내려받지 않는다)
# ======================================================================
def npz_candidates() -> list[Path]:
    return [script_dir() / "data" / "mnist" / NPZ_NAME, Path(DEFAULT_MNIST_DIR) / NPZ_NAME]


def idx_dir_candidates() -> list[Path]:
    return [script_dir() / "data" / "mnist", Path(DEFAULT_MNIST_DIR), Path(DEFAULT_IDX_DIR)]


def idx_files_in(folder: Path) -> dict[str, Path] | None:
    """공식 IDX gzip 네 파일 (없으면 압축을 푼 같은 이름) 을 찾는다. 하나라도 없으면 None."""
    out: dict[str, Path] = {}
    for key, name in IDX_NAMES.items():
        gz, raw = Path(folder) / name, Path(folder) / name[:-3]
        if gz.is_file():
            out[key] = gz
        elif raw.is_file():
            out[key] = raw
        else:
            return None
    return out


def read_idx(path: Path, kind: str, n_expect: int | None) -> np.ndarray:
    """IDX 를 gzip·struct·np.frombuffer 로 읽고 magic number · 표본 수 · 28×28 · 본문 길이를 검증한다."""
    path = Path(path)
    try:
        raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    except (OSError, EOFError) as exc:
        raise DataError(f"{path.name}: 읽을 수 없다 ({exc})") from None
    if kind == "images":
        if len(raw) < 16:
            raise DataError(f"{path.name}: 머리 (16 바이트) 보다 짧다")
        magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
        if magic != 2051:
            raise DataError(f"{path.name}: magic number {magic} — 영상 IDX 는 2051 이다")
        if rows != 28 or cols != 28:
            raise DataError(f"{path.name}: 영상 크기 {rows}×{cols} — 28×28 이어야 한다")
        if n_expect is not None and n != n_expect:
            raise DataError(f"{path.name}: 표본 수 {n:,} — {n_expect:,} 이어야 한다")
        body = raw[16:]
        if len(body) != n * rows * cols:
            raise DataError(f"{path.name}: 본문 {len(body):,} 바이트 — {n:,}×28×28 = {n * rows * cols:,} 이어야 한다")
        return np.frombuffer(body, dtype=np.uint8).reshape(n, rows * cols)
    if len(raw) < 8:
        raise DataError(f"{path.name}: 머리 (8 바이트) 보다 짧다")
    magic, n = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise DataError(f"{path.name}: magic number {magic} — 레이블 IDX 는 2049 이다")
    if n_expect is not None and n != n_expect:
        raise DataError(f"{path.name}: 표본 수 {n:,} — {n_expect:,} 이어야 한다")
    body = raw[8:]
    if len(body) != n:
        raise DataError(f"{path.name}: 본문 {len(body):,} 바이트 — {n:,} 이어야 한다")
    return np.frombuffer(body, dtype=np.uint8).astype(np.int64)


def validate_arrays(arrs: dict[str, np.ndarray], n_train: int, n_test: int, src: str) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """모양 ([N,784] 또는 [N,28,28]) · 행 수 · 픽셀 범위 0~255 · 유한값 · 레이블 0~9 를 검증하고 [N,784] uint8 · int64 레이블로 돌려준다."""
    checks: list[dict[str, Any]] = []

    def chk(cid: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "group": "입력", "name": name, "status": "통과" if ok else "실패", "detail": detail})
        if not ok:
            raise DataError(f"{src}: {name} — {detail}")

    out: dict[str, np.ndarray] = {}
    for split, n in (("train", n_train), ("test", n_test)):
        x, y = np.asarray(arrs[f"x_{split}"]), np.asarray(arrs[f"y_{split}"])
        chk(f"data.{split}.x_shape", f"x_{split} 모양", (x.ndim == 2 and x.shape == (n, 784)) or (x.ndim == 3 and x.shape == (n, 28, 28)),
            f"{x.shape} (기대 ({n}, 784) 또는 ({n}, 28, 28))")
        x = x.reshape(n, 784)                                               # [N,28,28] 은 행 우선으로 편다
        if x.dtype != np.uint8:
            if np.issubdtype(x.dtype, np.floating):
                chk(f"data.{split}.x_finite", f"x_{split} 유한값", bool(np.isfinite(x).all()), "NaN/Inf 없음")
            chk(f"data.{split}.x_integral", f"x_{split} 정수 픽셀", bool((x == np.round(x)).all()), f"자료형 {x.dtype} — 0~255 정수여야 한다")
            chk(f"data.{split}.x_range", f"x_{split} 범위 0~255", bool(x.min() >= 0 and x.max() <= 255), f"최소 {x.min()} · 최대 {x.max()}")
            x = x.astype(np.uint8)
        chk(f"data.{split}.x_range_u8", f"x_{split} 픽셀 범위", True, f"uint8 · 최소 {int(x.min())} · 최대 {int(x.max())} (유한값)")
        chk(f"data.{split}.y_shape", f"y_{split} 모양", y.ndim == 1 and y.shape[0] == n, f"{y.shape} (기대 ({n},))")
        if not np.issubdtype(y.dtype, np.integer):
            chk(f"data.{split}.y_integral", f"y_{split} 정수", bool(np.isfinite(y).all() and (y == np.round(y)).all()), f"자료형 {y.dtype}")
        y = y.astype(np.int64)
        chk(f"data.{split}.y_range", f"y_{split} 레이블 0~9", bool(y.min() >= 0 and y.max() <= 9), f"최소 {int(y.min())} · 최대 {int(y.max())}")
        out[f"x_{split}"], out[f"y_{split}"] = np.ascontiguousarray(x), y
    return out, checks


def is_standard_mnist(d: dict[str, np.ndarray]) -> tuple[bool, str]:
    if d["x_train"].shape != (60000, 784) or d["x_test"].shape != (10000, 784):
        return False, "행 수가 공식 MNIST (60,000 / 10,000) 와 다르다"
    if tuple(int(v) for v in np.bincount(d["y_train"], minlength=10)) != MNIST_TRAIN_COUNTS:
        return False, "train 클래스별 수가 공식 MNIST 와 다르다"
    if tuple(int(v) for v in np.bincount(d["y_test"], minlength=10)) != MNIST_TEST_COUNTS:
        return False, "test 클래스별 수가 공식 MNIST 와 다르다"
    return True, "행 수와 train·test 클래스별 수가 공식 MNIST 와 같다"


def load_mnist(npz_path: Path | None = None, idx_files: dict[str, Path] | None = None, n_train: int = 60000, n_test: int = 10000) -> dict[str, Any]:
    if npz_path is not None:
        npz_path = Path(npz_path)
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                missing = [k for k in NPZ_KEYS if k not in z.files]
                if missing:
                    raise DataError(f"{npz_path}: 키 {missing} 가 없다 (필요: {list(NPZ_KEYS)})")
                arrs = {k: np.array(z[k]) for k in NPZ_KEYS}
        except (OSError, ValueError) as exc:
            raise DataError(f"{npz_path}: 읽을 수 없다 ({exc})") from None
        source = {"kind": "npz", "path": str(npz_path.resolve()), "sha256": sha256_file(npz_path)}
        src = str(npz_path)
    else:
        assert idx_files is not None
        arrs = {"x_train": read_idx(idx_files["x_train"], "images", n_train), "y_train": read_idx(idx_files["y_train"], "labels", n_train),
                "x_test": read_idx(idx_files["x_test"], "images", n_test), "y_test": read_idx(idx_files["y_test"], "labels", n_test)}
        source = {"kind": "idx", "files": {k: {"path": str(Path(p).resolve()), "sha256": sha256_file(p)} for k, p in idx_files.items()}}
        src = str(Path(idx_files["x_train"]).parent)
    data, checks = validate_arrays(arrs, n_train, n_test, src)
    std, why = is_standard_mnist(data)
    data.update(source=source, checks=checks, standard=std, standard_reason=why,
                identity={k: sha256_array(data[k]) for k in NPZ_KEYS})
    return data


def locate_and_load(interactive: bool, folder: Path | None = None) -> dict[str, Any]:
    """.py 옆 data\\mnist → 기본 폴더의 mnist_uint8.npz → 같은 폴더들·mnist_cach 의 IDX gzip → (둘 다 없을 때만) 폴더 한 번 입력."""
    if folder is not None:
        folder = Path(folder)
        if folder.is_file() and folder.suffix == ".npz":
            return load_mnist(npz_path=folder)
        if (folder / NPZ_NAME).is_file():
            return load_mnist(npz_path=folder / NPZ_NAME)
        f = idx_files_in(folder)
        if f:
            return load_mnist(idx_files=f)
        raise DataError(f"{folder} 에 {NPZ_NAME} 도, IDX 네 파일 ({', '.join(IDX_NAMES.values())}) 도 없다.")
    tried = []
    for p in npz_candidates():
        tried.append(str(p))
        if p.is_file():
            return load_mnist(npz_path=p)
    for d in idx_dir_candidates():
        tried.append(str(d / "train-images-idx3-ubyte.gz") + " 외 3 개")
        f = idx_files_in(d)
        if f:
            return load_mnist(idx_files=f)
    if not interactive:
        raise DataError("MNIST 파일을 찾지 못했다. 확인한 위치: " + " · ".join(tried))
    say("\n[입력] MNIST 파일을 찾지 못했다. 확인한 위치:")
    for t in tried:
        say(f"    {t}")
    say(f"  필요한 파일: {NPZ_NAME} (키 {', '.join(NPZ_KEYS)}) 또는 공식 IDX gzip 네 파일 ({', '.join(IDX_NAMES.values())}).")
    try:
        s = input("  그 파일이 있는 폴더 경로 (Enter = 종료): ").strip().strip('"')
    except EOFError:
        raise QuitRequested from None
    if not s:
        raise QuitRequested
    return locate_and_load(False, Path(s).expanduser())


# ======================================================================
# 분할 · 순서 · 초기값
# ======================================================================
def make_split(y_train: np.ndarray, n_dev: int = N_DEV, seed: int = SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """클래스 비례 dev: quotas = counts·n_dev/n_total, 내림 뒤 (quotas − alloc) 가 가장 큰 클래스에 1 씩. default_rng([seed, 107]) 하나를 0~9 순서로."""
    n_total = int(len(y_train))
    counts = np.bincount(y_train, minlength=10)
    quotas = counts.astype(np.float64) * n_dev / n_total
    alloc = np.floor(quotas).astype(int)
    while alloc.sum() < n_dev:
        alloc[np.argmax(quotas - alloc)] += 1
    rng = np.random.default_rng([seed, 107])
    dev_mask = np.zeros(n_total, dtype=bool)
    for c in range(10):
        dev_mask[rng.permutation(np.flatnonzero(y_train == c))[:alloc[c]]] = True
    return np.flatnonzero(~dev_mask), np.flatnonzero(dev_mask), alloc


def epoch_order(seed: int, epoch: int, n: int) -> np.ndarray:
    return np.random.default_rng([seed, 1010, epoch, 11]).permutation(n)


def sign_init(seed: int, l: int, n_out: int, n_in: int) -> np.ndarray:
    """W0[j] = (2·비트 − 1)/√n_in, 비트 = PCG64(SeedSequence([seed, 19, l, j])) 의 (n_in + 7)//8 바이트 (v20 과 같은 규칙)."""
    W0 = np.empty((n_out, n_in), dtype=np.float64)
    for j in range(n_out):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, SIGN_TAG, l, j])))
        bits = np.unpackbits(np.frombuffer(rng.bytes((n_in + 7) // 8), dtype=np.uint8), count=n_in)
        W0[j] = (2 * bits.astype(np.float64) - 1) / np.sqrt(n_in)
    return W0


def head_init(seed: int) -> np.ndarray:
    return np.random.default_rng([seed, 9090, 32]).standard_normal((10, 32)) * (0.01 / np.sqrt(32))


class FCModel:
    """은닉 W_l = W0_l·(1 + r_l) (r 학습, 부호 고정) 세 개 + 출력 H. 두 조건은 같은 초기 상태를 깊은 복사해 따로 갖는다."""

    def __init__(self, W0s: Sequence[np.ndarray], H0: np.ndarray, r: Sequence[np.ndarray] | None = None, H: np.ndarray | None = None):
        self.W0 = [np.array(w, dtype=np.float64, copy=True) for w in W0s]
        self.r = [np.zeros_like(w) for w in self.W0] if r is None else [np.array(a, dtype=np.float64, copy=True) for a in r]
        self.H0 = np.array(H0, dtype=np.float64, copy=True)
        self.H = self.H0.copy() if H is None else np.array(H, dtype=np.float64, copy=True)

    def W(self, l: int) -> np.ndarray:
        return self.W0[l] * (1.0 + self.r[l])

    def clone(self) -> "FCModel":
        return FCModel(self.W0, self.H0, self.r, self.H)

    def arrays(self) -> dict[str, np.ndarray]:
        return {"r1": self.r[0], "r2": self.r[1], "r3": self.r[2], "H": self.H}

    def state_sha(self) -> str:
        return sha256_array(*self.r, self.H)

    def set_arrays(self, a: dict[str, np.ndarray]) -> None:
        for l, k in enumerate(("r1", "r2", "r3")):
            v = np.array(a[k], dtype=np.float64, copy=True)
            if v.shape != self.W0[l].shape or not np.isfinite(v).all() or v.min() < R_MIN or v.max() > R_MAX:
                raise V21Error(f"저장된 {k} 의 모양·값이 올바르지 않다.")
            self.r[l] = v
        H = np.array(a["H"], dtype=np.float64, copy=True)
        if H.shape != self.H0.shape or not np.isfinite(H).all():
            raise V21Error("저장된 H 의 모양·값이 올바르지 않다.")
        self.H = H


# ======================================================================
# 핵심 계산 (두 조건 공통: 같은 순방향 · 같은 P·N 전달 · 같은 요청. 다른 것은 J 에 F 를 곱하는지뿐)
# ======================================================================
def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """분모가 양수인 곳만 나누고 그 외에는 0 (고정 epsilon 을 더하지 않는다)."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    out = np.zeros(np.broadcast_shapes(num.shape, den.shape), dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def propagate_pn(X: np.ndarray, W: np.ndarray, Lp: np.ndarray, Ln: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """양수 간선은 (Lp, Ln) 을 그대로, 음수 간선은 (Ln, Lp) 로 바꿔 활동 비율 T = |W·X|/S 만큼 앞 뉴런에 보낸다 (0 간선은 0).
    S = |X|·|W|ᵀ, Ap = Lp/S, An = Ln/S, P_prev = |X| ⊙ (Ap·W⁺ + An·W⁻), N_prev = |X| ⊙ (An·W⁺ + Ap·W⁻). 부호별로 따로 정규화하지 않는다."""
    aX = np.abs(X)
    S = aX @ np.abs(W).T
    Ap, An = safe_div(Lp, S), safe_div(Ln, S)
    Wpos, Wneg = np.maximum(W, 0.0), np.maximum(-W, 0.0)
    return aX * (Ap @ Wpos + An @ Wneg), aX * (An @ Wpos + Ap @ Wneg)


def hidden_requests(Lp: np.ndarray, Ln: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """은닉 W 의 간선별 양수 요청 Gp = Lpᵀ·X/B, 음수 요청 크기 Gn = Lnᵀ·X/B (B = 실제 배치 크기, T 를 곱하지 않는다)."""
    B = X.shape[0]
    return (Lp.T @ X) / B, (Ln.T @ X) / B


def head_requests(H: np.ndarray, h: np.ndarray, P: np.ndarray, N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """출력 W4 = H: R_bki = |H_ki·h_bi| / Σ_i |H_ki·h_bi| (분모 0 → 0, 갱신 전 H), Gp = mean_b(P·h·R), Gn = mean_b(N·h·R). [B, 10, 32] 작은 텐서."""
    B = h.shape[0]
    c = np.abs(H)[None, :, :] * np.abs(h)[:, None, :]
    R = safe_div(c, c.sum(axis=2, keepdims=True))
    hR = h[:, None, :] * R
    return (P[:, :, None] * hR).sum(axis=0) / B, (N[:, :, None] * hR).sum(axis=0) / B


def net_request(Gp: np.ndarray, Gn: np.ndarray, use_F: bool, inplace: bool = False) -> np.ndarray:
    """U = Gp − Gn. A_NEUTRAL: J = U. V20_CONFLICT: V = Gp + Gn > 0 에서 C = clip(|U|/V, 0, 1), F = 0.5 + 0.5·C, J = F·U.
    V = 0 이면 Gp = Gn = 0 이라 U = 0 → 두 조건 모두 J = 0 (수정 없음). 간선마다 배치 집계 뒤 한 번만.
    inplace = True 이면 Gp·Gn 버퍼를 다시 쓴다 (학습 배치에서 할당을 줄인다; 같은 연산 순서라 값은 비트 단위로 같다)."""
    if not inplace:
        Gp, Gn = Gp.copy(), Gn.copy()
    if not use_F:
        return np.subtract(Gp, Gn, out=Gp)
    U = Gp - Gn
    np.add(Gp, Gn, out=Gn)                                                  # V
    np.abs(U, out=Gp)                                                       # |U|
    np.divide(Gp, Gn, out=Gp, where=Gn > 0)                                 # C = |U|/V (V = 0 인 곳은 |U| = 0 그대로)
    np.clip(Gp, 0.0, 1.0, out=Gp)
    Gp *= 0.5
    Gp += 0.5                                                               # F = 0.5 + 0.5·C
    Gp *= U                                                                 # J = F·U
    return Gp


def head_update(H: np.ndarray, J: np.ndarray) -> np.ndarray:
    Q = H + ETA_HEAD * J
    return np.where(H > 0, np.maximum(Q, 0.0), np.where(H < 0, np.minimum(Q, 0.0), 0.0))


def hidden_update(r: np.ndarray, W0: np.ndarray, J: np.ndarray, n_in: int) -> np.ndarray:
    """r_new = clip(r + η_hidden·n_in·W0·J, −0.95, 3) — ((η·n_in)·W0)·J 순서로 계산한다 (새 배열을 돌려준다; r 은 그대로)."""
    t = np.multiply(W0, ETA_HIDDEN * n_in)
    t *= J
    t += r
    np.clip(t, R_MIN, R_MAX, out=t)
    return t


def onehot(y: np.ndarray, k: int = 10) -> np.ndarray:
    t = np.zeros((len(y), k), dtype=np.float64)
    t[np.arange(len(y)), y] = 1.0
    return t


def batch_step(model: FCModel, X: np.ndarray, y: np.ndarray, use_F: bool, cap: dict[str, Any] | None = None) -> tuple[int, float]:
    """한 배치: 순방향 (층 입력·mask 보관) → 출력 δ → P·N 시작 → 네 행렬의 요청과 순수정량 (갱신 전 상태) → 네 행렬 동시 갱신.
    반환: 갱신 전 예측의 정답 수 · CE 합. cap 이 있으면 진단·검산용 배열 참조를 담는다 (계산을 더하지 않는다)."""
    B = X.shape[0]
    Ws = [model.W(l) for l in range(3)]
    xs, masks = [], []
    h = X
    for l in range(3):
        Z = h @ Ws[l].T
        xs.append(h)
        masks.append(Z > 0)
        h = np.maximum(Z, 0.0)
    H = model.H
    z = h @ H.T
    zm = z.max(axis=1, keepdims=True)
    ez = np.exp(z - zm)
    se = ez.sum(axis=1, keepdims=True)
    p = ez / se
    logp = (z - zm) - np.log(se)
    delta = onehot(y) - p
    P, N = np.maximum(delta, 0.0), np.maximum(-delta, 0.0)
    Gp4, Gn4 = head_requests(H, h, P, N)
    J4 = net_request(Gp4, Gn4, use_F, inplace=cap is None)                  # 진단 배치에서는 Gp·Gn 을 보존한다
    Pl, Nl = propagate_pn(h, H, P, N)                                       # 출력 → 은닉 3 (mask = 1, W = H, X = h)
    Js: list[np.ndarray] = [np.empty(0)] * 3
    if cap is not None:
        cap.update(z=z, arrive={"W4": (P, N)}, G={"W4": (Gp4, Gn4)}, J={"W4": J4}, W_old={"W4": H, "W1": Ws[0], "W2": Ws[1], "W3": Ws[2]})
    for l in (2, 1, 0):
        if cap is not None:
            cap["arrive"][MATS[l]] = (Pl, Nl)
        Lp, Ln = Pl * masks[l], Nl * masks[l]
        Gp, Gn = hidden_requests(Lp, Ln, xs[l])
        Js[l] = net_request(Gp, Gn, use_F, inplace=cap is None)
        if cap is not None:
            cap["G"][MATS[l]] = (Gp, Gn)
            cap["J"][MATS[l]] = Js[l]
        if l > 0:
            Pl, Nl = propagate_pn(xs[l], Ws[l], Lp, Ln)
    new_r = [hidden_update(model.r[l], model.W0[l], Js[l], DIMS[l]) for l in range(3)]
    new_H = head_update(H, J4)
    model.r, model.H = new_r, new_H                                         # 네 행렬 동시 갱신
    correct = int((z.argmax(axis=1) == y).sum())
    return correct, float(-logp[np.arange(B), y].sum())


def evaluate(model: FCModel, x_u8: np.ndarray, y: np.ndarray, idx: np.ndarray, eval_batch: int = EVAL_BATCH) -> dict[str, Any]:
    """고정 상태 평가 (갱신 없음): 정확도 · 평균 CE (안정적인 log-softmax) · 예측 · 은닉층 활성 비율 · 클래스별 예측 수 · 혼동행렬."""
    n = int(len(idx))
    Ws = [model.W(l) for l in range(3)]
    preds = np.empty(n, dtype=np.int64)
    ce = 0.0
    act = [0, 0, 0]
    for a in range(0, n, eval_batch):
        ii = idx[a:a + eval_batch]
        h = x_u8[ii].astype(np.float64) / 255.0
        for l in range(3):
            Z = h @ Ws[l].T
            act[l] += int((Z > 0).sum())
            h = np.maximum(Z, 0.0)
        z = h @ model.H.T
        zm = z.max(axis=1, keepdims=True)
        logp = (z - zm) - np.log(np.exp(z - zm).sum(axis=1, keepdims=True))
        preds[a:a + len(ii)] = z.argmax(axis=1)
        ce += float(-logp[np.arange(len(ii)), y[ii]].sum())
    yy = y[idx]
    conf = np.zeros((10, 10), dtype=np.int64)
    np.add.at(conf, (yy, preds), 1)
    correct = preds == yy
    return {"n": n, "accuracy": float(correct.mean()) if n else None, "correct_count": int(correct.sum()), "ce": ce / max(1, n),
            "preds": preds, "correct": correct, "pred_counts": np.bincount(preds, minlength=10).tolist(),
            "act_frac": [act[l] / (n * DIMS[l + 1]) for l in range(3)], "confusion": conf}


def better(acc: float | None, ce: float, best: dict[str, Any] | None) -> bool:
    """dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 epoch (나중 것은 엄격히 좋아야 한다)."""
    if acc is None:
        return False
    if best is None:
        return True
    return acc > best["dev_accuracy"] or (acc == best["dev_accuracy"] and ce < best["dev_ce"])


# ======================================================================
# 진단 (각 epoch 첫 실제 배치 · epoch 끝) — 순수 학습 시간에 넣지 않는다
# ======================================================================
def batch_diag(cap: dict[str, Any], model_after: FCModel, use_F: bool) -> dict[str, Any]:
    """층별: 도착한 P·N 의 합, Σ|P − N|/Σ(P + N), 무신호 (V = 0)·완전 충돌 (V > 0, U = 0) 간선 수, 유효 간선의 평균 F (A 는 규칙상 1)·평균 C,
    Σ|J|/Σ|U|, 실제 가중치 변화 (Frobenius·최대·바뀐 수·정확히 0 인 수). 분모가 0 이면 None (N/A)."""
    W_new = {"W1": model_after.W(0), "W2": model_after.W(1), "W3": model_after.W(2), "W4": model_after.H}
    out: dict[str, Any] = {}
    for name in ("W4", "W3", "W2", "W1"):
        P, N = cap["arrive"][name]
        Gp, Gn = cap["G"][name]
        J = cap["J"][name]
        U, V = Gp - Gn, Gp + Gn
        pos = V > 0
        C = np.zeros_like(V)
        np.divide(np.abs(U), V, out=C, where=pos)
        np.clip(C, 0.0, 1.0, out=C)
        F = np.where(pos, 0.5 + 0.5 * C, 0.0) if use_F else pos.astype(np.float64)
        dW = W_new[name] - cap["W_old"][name]
        sP, sN, sD = float(P.sum()), float(N.sum()), float(np.abs(P - N).sum())
        sM = float((P + N).sum())
        sU, sJ = float(np.abs(U).sum()), float(np.abs(J).sum())
        npos = int(pos.sum())
        out[name] = {"sum_P": sP, "sum_N": sN, "D_over_M": sD / sM if sM > 0 else None, "edges": int(U.size),
                     "no_signal": int(U.size - npos), "full_conflict": int((pos & (U == 0)).sum()),
                     "F_mean_valid": float(F[pos].mean()) if npos else None, "C_mean_valid": float(C[pos].mean()) if npos else None,
                     "J_over_U": sJ / sU if sU > 0 else None, "U_abs_mean": float(np.abs(U).mean()), "V_mean": float(V.mean()),
                     "J_abs_mean": float(np.abs(J).mean()), "dW_fro": float(np.linalg.norm(dW)), "dW_max_abs": float(np.abs(dW).max()),
                     "dW_nonzero": int((dW != 0).sum()), "dW_exact_zero": int((dW == 0).sum())}
    return out


def end_stats(model: FCModel) -> dict[str, Any]:
    """epoch 끝: 초기 가중치와 달라진 비율 · 상대 변화 ‖W − W0‖/‖W0‖ · 배율 경계 도달 수 · 출력 H 의 0 개수."""
    out: dict[str, Any] = {}
    for l, name in enumerate(("W1", "W2", "W3")):
        W, W0 = model.W(l), model.W0[l]
        out[name] = {"changed_frac": float((W != W0).mean()), "rel_change": float(np.linalg.norm(W - W0) / np.linalg.norm(W0)),
                     "r_at_min": int((model.r[l] <= R_MIN).sum()), "r_at_max": int((model.r[l] >= R_MAX).sum())}
    out["W4"] = {"changed_frac": float((model.H != model.H0).mean()),
                 "rel_change": float(np.linalg.norm(model.H - model.H0) / np.linalg.norm(model.H0)), "zero": int((model.H == 0).sum())}
    return out


# ======================================================================
# 학습 전 소형 수식 검산 (가·나·다) — 합성 float64 배열. 참조 반복문·v20 참조식은 학습 함수와 따로 썼다.
# ======================================================================
def _close(a: Any, b: Any, atol: float = ATOL, rtol: float = RTOL) -> tuple[bool, float, float]:
    """np.allclose 와 같은 기준 |a − b| ≤ atol + rtol·|b| → (통과, 최대 |a − b|, 최대 |a − b|/허용)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False, float("inf"), float("inf")
    if a.size == 0:
        return True, 0.0, 0.0
    d = np.abs(a - b)
    allowed = atol + rtol * np.abs(b)
    ok = bool(np.isfinite(a).all() and np.isfinite(b).all() and (d <= allowed).all())
    return ok, float(d.max()), float((d / allowed).max())


def _ref_pn_loop(X: np.ndarray, W: np.ndarray, Lp: np.ndarray, Ln: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """간선별 반복문 참조: 각 표본·목적지 j 마다 S_j = Σ_i |W_ji·X_i|, T = |W·X|/S_j (S_j = 0 이면 그 행은 보내지 않음),
    양수 간선은 (Lp, Ln) → (P, N), 음수 간선은 (Ln, Lp) → (P, N), 0 간선은 0. 같은 부호끼리만 더한다."""
    B, n_in = X.shape
    n_out = W.shape[0]
    P, N = np.zeros((B, n_in)), np.zeros((B, n_in))
    for b in range(B):
        for j in range(n_out):
            S = 0.0
            for i in range(n_in):
                S += abs(W[j, i] * X[b, i])
            if S <= 0.0:
                continue
            for i in range(n_in):
                T = abs(W[j, i] * X[b, i]) / S
                if W[j, i] > 0.0:
                    P[b, i] += T * Lp[b, j]
                    N[b, i] += T * Ln[b, j]
                elif W[j, i] < 0.0:
                    P[b, i] += T * Ln[b, j]
                    N[b, i] += T * Lp[b, j]
    return P, N


def _ref_v20_dm(X: np.ndarray, W: np.ndarray, LD: np.ndarray, LM: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """v20 참조식 (독립): S = |X|·|W|ᵀ, D_prev = |X| ⊙ (safe_div(L_D, S)·W), M_prev = |X| ⊙ (safe_div(L_M, S)·|W|)."""
    aX = np.abs(X)
    S = aX @ np.abs(W).T
    AD, AM = np.zeros_like(LD), np.zeros_like(LM)
    np.divide(LD, S, out=AD, where=S > 0)
    np.divide(LM, S, out=AM, where=S > 0)
    return aX * (AD @ W), aX * (AM @ np.abs(W))


def formula_checks() -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []

    def add(cid: str, group: str, name: str, ok: bool, max_err: float | None = None, ratio: float | None = None, layer: str = "",
            tol: str = f"atol {ATOL:g} · rtol {RTOL:g}", detail: str = "") -> None:
        recs.append({"id": cid, "group": group, "name": name, "layer": layer, "status": "통과" if ok else "실패",
                     "max_err": max_err, "err_over_allowed": ratio, "tol": tol, "detail": detail})

    # ---- 가. 여러 층: 간선별 P·N 반복문 = 병렬 행렬식 (propagate_pn) = v20 D·M 참조식 (D·M 은 따로 이어서 전달)
    rng = np.random.default_rng([SEED, 21, 1])
    dims = (9, 7, 6, 5, 4)
    Ws = [rng.normal(0.0, 1.0, (dims[l + 1], dims[l])) for l in range(3)]
    Ws[0][0, :4] = 0.0                                                      # 0 간선
    Ws[1][3, 2] = 0.0
    Ws[2][1, :] = -np.abs(Ws[2][1, :])                                      # 음수 간선만 가진 행
    H = rng.normal(0.0, 1.0, (4, 5))
    H[2, 1] = 0.0
    B = 6
    X0 = rng.uniform(0.0, 1.0, (B, 9)) * (rng.uniform(0.0, 1.0, (B, 9)) < 0.75)
    X0[3] = 0.0                                                             # 전부 0 인 입력
    xs, masks = [], []
    h = X0
    for l in range(3):
        Z = h @ Ws[l].T
        xs.append(h)
        masks.append(Z > 0)
        h = np.maximum(Z, 0.0)
    y = np.array([0, 1, 2, 3, 1, 0])
    z = h @ H.T
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    delta = onehot(y, 4) - p
    P0, N0 = np.maximum(delta, 0.0), np.maximum(-delta, 0.0)
    inactive = int(sum((~m).sum() for m in masks))
    # 출력 → 은닉 3
    Pm, Nm = propagate_pn(h, H, P0, N0)
    Pl, Nl = _ref_pn_loop(h, H, P0, N0)
    Dv, Mv = _ref_v20_dm(h, H, P0 - N0, P0 + N0)
    worst = {"loop": 0.0, "v20": 0.0, "u": 0.0, "cons": 0.0}

    def cmp_layer(tag: str, Pm_: np.ndarray, Nm_: np.ndarray, Pl_: np.ndarray, Nl_: np.ndarray, Dv_: np.ndarray, Mv_: np.ndarray) -> None:
        for nm, a, b, kind in (("P (행렬식 vs 반복문)", Pm_, Pl_, "loop"), ("N (행렬식 vs 반복문)", Nm_, Nl_, "loop"),
                               ("D_prev = P_prev − N_prev (v20 참조)", Dv_, Pm_ - Nm_, "v20"), ("M_prev = P_prev + N_prev (v20 참조)", Mv_, Pm_ + Nm_, "v20")):
            ok, me, ra = _close(a, b)
            worst[kind] = max(worst[kind], me)
            add(f"ga.{tag}.{nm.split()[0]}", "가", nm, ok, me, ra, layer=tag)

    cmp_layer("출력→은닉3", Pm, Nm, Pl, Nl, Dv, Mv)
    # 출력층 순수정량: P·N 요청 차 = δ 로 바로 구한 mean_b(δ·h·R)
    Gp4, Gn4 = head_requests(H, h, P0, N0)
    cc = np.abs(H)[None] * np.abs(h)[:, None, :]
    Rr = np.zeros_like(cc)
    np.divide(cc, cc.sum(axis=2, keepdims=True), out=Rr, where=cc.sum(axis=2, keepdims=True) > 0)
    U4_d = (delta[:, :, None] * h[:, None, :] * Rr).sum(axis=0) / B
    ok, me, ra = _close(net_request(Gp4, Gn4, False), U4_d)
    worst["u"] = max(worst["u"], me)
    add("ga.W4.U_from_D", "가", "출력층: A안 순수정량 (Gp − Gn) = δ 하나로 구한 mean_b(δ·h·R)", ok, me, ra, layer="W4")
    for l in (2, 1, 0):
        tag = ("W1", "W2", "W3")[l]
        Lpm, Lnm = Pm * masks[l], Nm * masks[l]
        Lpl, Lnl = Pl * masks[l], Nl * masks[l]
        LD, LM = Dv * masks[l], Mv * masks[l]                                # v20 참조: D·M 에 각각 mask
        Gp, Gn = hidden_requests(Lpm, Lnm, xs[l])
        ok, me, ra = _close(net_request(Gp, Gn, False), (LD.T @ xs[l]) / B)
        worst["u"] = max(worst["u"], me)
        add(f"ga.{tag}.U_from_D", "가", "F 없이 단일 D 만 전달해 구한 순수정량 = A안 순수정량 (Gp − Gn)", ok, me, ra, layer=tag)
        if l > 0:
            S = np.abs(xs[l]) @ np.abs(Ws[l]).T
            Pm, Nm = propagate_pn(xs[l], Ws[l], Lpm, Lnm)
            Pl, Nl = _ref_pn_loop(xs[l], Ws[l], Lpl, Lnl)
            Dv, Mv = _ref_v20_dm(xs[l], Ws[l], LD, LM)
            cmp_layer(f"{tag}→은닉{l}", Pm, Nm, Pl, Nl, Dv, Mv)
            tot_prev = (Pm + Nm).sum(axis=1)
            tot_here = ((Lpm + Lnm) * (S > 0)).sum(axis=1)
            ok, me, ra = _close(tot_prev, tot_here)
            worst["cons"] = max(worst["cons"], me)
            add(f"na.{tag}.conservation", "나", "표본마다 Σ(P_prev + N_prev) = Σ_{j: S_j>0}(Lp_j + Ln_j)", ok, me, ra, layer=tag)
    add("ga.setup", "가", "검산 구성: 여러 층·양수·음수·0 간선·전부 0 인 입력·비활성 뉴런", inactive > 0 and bool((X0[3] == 0).all()),
        detail=f"층 3 개 + 출력 · 비활성 (표본·뉴런) {inactive}")

    # ---- 나. 분배 예시 · 간선 부호 · 두 음수 경로 · 0 입력 · 비활성 · P = N · 0 경계 · 마지막 배치 크기
    Xe = np.array([[0.5, 0.3, 0.2]])
    P1, N1 = propagate_pn(Xe, np.array([[1.0, 1.0, 1.0]]), np.array([[0.6]]), np.array([[0.8]]))
    ok = bool(np.allclose(P1, [[0.30, 0.18, 0.12]], rtol=RTOL, atol=ATOL) and np.allclose(N1, [[0.40, 0.24, 0.16]], rtol=RTOL, atol=ATOL))
    add("na.example", "나", "분배 예시: P = 0.6, N = 0.8, 비율 50·30·20 %, 양수 간선 → (0.30, 0.40), (0.18, 0.24), (0.12, 0.16)", ok,
        detail=f"P {P1.round(12).tolist()} · N {N1.round(12).tolist()}")
    P2, N2 = propagate_pn(Xe, np.array([[1.0, -1.0, 1.0]]), np.array([[0.6]]), np.array([[0.8]]))
    ok = bool(np.allclose(P2, [[0.30, 0.24, 0.12]], rtol=RTOL, atol=ATOL) and np.allclose(N2, [[0.40, 0.18, 0.16]], rtol=RTOL, atol=ATOL))
    add("na.example_neg", "나", "두 번째 간선만 음수 → 그 쌍만 (0.24, 0.18)", ok, detail=f"P {P2.round(12).tolist()} · N {N2.round(12).tolist()}")
    P3, N3 = propagate_pn(Xe, np.array([[1.0, 0.0, 1.0]]), np.array([[0.6]]), np.array([[0.8]]))
    add("na.zero_edge", "나", "0 인 간선의 전달량은 0 (나머지는 T 비율대로)", bool(P3[0, 1] == 0 and N3[0, 1] == 0 and np.isclose(P3.sum(), 0.6)
                                                                    and np.isclose(N3.sum(), 0.8)), detail=f"P {P3.round(12).tolist()}")
    one, neg = np.array([[1.0]]), np.array([[-1.0]])
    pa, na_ = propagate_pn(one, neg, np.array([[0.7]]), np.array([[0.2]]))
    pb, nb_ = propagate_pn(one, neg, pa, na_)
    add("na.two_negative", "나", "음수 경로 두 번: (0.7, 0.2) → (0.2, 0.7) → (0.7, 0.2)",
        bool(np.allclose([pa[0, 0], na_[0, 0]], [0.2, 0.7]) and np.allclose([pb[0, 0], nb_[0, 0]], [0.7, 0.2])),
        detail=f"{(float(pa[0, 0]), float(na_[0, 0]))} → {(float(pb[0, 0]), float(nb_[0, 0]))}")
    Pz, Nz = propagate_pn(np.zeros((1, 3)), np.array([[1.0, -1.0, 1.0]]), np.array([[0.6]]), np.array([[0.8]]))
    add("na.zero_input", "나", "전부 0 인 입력: S = 0 → 전달 0, NaN 없음", bool(not Pz.any() and not Nz.any() and np.isfinite(Pz).all()))
    Wi = np.array([[1.0, 2.0], [0.5, -1.0]])
    Xi = np.array([[0.4, 0.6]])
    mk = np.array([[True, False]])                                          # 두 번째 뉴런 비활성
    Lp_i, Ln_i = np.array([[0.3, 0.9]]) * mk, np.array([[0.1, 0.7]]) * mk
    Pi, Ni = propagate_pn(Xi, Wi, Lp_i, Ln_i)
    Gpi, Gni = hidden_requests(Lp_i, Ln_i, Xi)
    Pi_only, Ni_only = propagate_pn(Xi, Wi[:1], Lp_i[:, :1], Ln_i[:, :1])
    add("na.inactive", "나", "비활성 뉴런 (mask 0): 그 뉴런의 P·N 은 전달되지 않고 그 행의 요청은 0",
        bool(np.allclose(Pi, Pi_only) and np.allclose(Ni, Ni_only) and not Gpi[1].any() and not Gni[1].any()))
    Xq, Wq = np.array([[0.5, 0.5]]), np.array([[1.0, -2.0]])
    Pq, Nq = propagate_pn(Xq, Wq, np.array([[0.5]]), np.array([[0.5]]))
    Gpq, Gnq = hidden_requests(np.array([[0.5]]), np.array([[0.5]]), Xq)
    Uq, Vq = Gpq - Gnq, Gpq + Gnq
    P0q, N0q = propagate_pn(Xq, Wq, np.array([[0.0]]), np.array([[0.0]]))
    Gp0, Gn0 = hidden_requests(np.array([[0.0]]), np.array([[0.0]]), Xq)
    add("na.P_eq_N", "나", "P = N > 0: 두 신호 모두 앞층으로 살아서 가고 (P_prev = N_prev > 0), 그 간선의 순수정은 0 (V > 0, 완전 충돌) · "
        "P = N = 0: 전달 0, V = 0 (무신호)", bool((Pq > 0).all() and np.allclose(Pq, Nq) and not Uq.any() and (Vq > 0).all()
                                                and not P0q.any() and not N0q.any() and not (Gp0 + Gn0).any()),
        detail=f"P = N = 0.5 → P_prev {Pq.round(6).tolist()} · N_prev {Nq.round(6).tolist()} · U {Uq.tolist()} · V {Vq.tolist()}")
    Hb = np.array([[0.004, -0.004, 0.0, 0.5]])
    Jb = np.array([[-1.0, 1.0, 1.0, 0.1]])
    Hn = head_update(Hb, Jb)
    add("na.zero_boundary", "나", "출력 0 경계: 부호를 넘으려는 H 는 0 에서 멈추고 0 인 H 는 0 으로 남는다",
        bool(Hn[0, 0] == 0.0 and Hn[0, 1] == 0.0 and Hn[0, 2] == 0.0 and np.isclose(Hn[0, 3], 0.5 + ETA_HEAD * 0.1)), detail=f"{Hn.tolist()}")
    Xs3 = np.array([[1.0, 2.0], [3.0, 0.0], [0.5, 1.0]])
    Lps3 = np.array([[0.2], [0.4], [0.0]])
    Gps3, _ = hidden_requests(Lps3, np.zeros_like(Lps3), Xs3)
    add("na.short_batch", "나", "짧은 배치 (B = 3): 요청은 실제 배치 크기로 평균", bool(np.allclose(Gps3, (Lps3.T @ Xs3) / 3.0, rtol=0, atol=1e-15)),
        detail=f"Gp {Gps3.tolist()}")

    # ---- 다. F 규칙: 같은 순수정·다른 충돌 · (0.5, 0.5) · 처리 순서
    cases = {(0.01, 0.0): (0.01, 0.01), (0.51, 0.50): (0.01, 0.00504950495)}
    for (gp, gn), (ja, jv) in cases.items():
        Ja = float(net_request(np.array([gp]), np.array([gn]), False)[0])
        Jv = float(net_request(np.array([gp]), np.array([gn]), True)[0])
        exact_v = (gp - gn) * (0.5 + 0.5 * abs(gp - gn) / (gp + gn))
        ok = abs(Ja - ja) <= ATOL + RTOL * ja and abs(Jv - exact_v) <= ATOL + RTOL * abs(exact_v) and abs(Jv - jv) < 5e-12
        add(f"da.{gp}_{gn}", "다", f"(Gp, Gn) = ({gp}, {gn}): A안 J = {ja}, v20 규칙 J = {jv}", ok, detail=f"A {Ja:.12g} · v20 {Jv:.12g}")
        Ja_n = float(net_request(np.array([gn]), np.array([gp]), False)[0])
        Jv_n = float(net_request(np.array([gn]), np.array([gp]), True)[0])
        add(f"da.{gp}_{gn}.sym", "다", "반대 방향 (Gp ↔ Gn) 은 부호만 바뀐다", Ja_n == -Ja and Jv_n == -Jv)
    J5a = float(net_request(np.array([0.5]), np.array([0.5]), False)[0])
    J5v = float(net_request(np.array([0.5]), np.array([0.5]), True)[0])
    add("da.half_half", "다", "(0.5, 0.5): 두 조건 모두 로컬 수정량 0 (앞층 신호는 '나' 의 P = N 검사처럼 살아 있다)", J5a == 0.0 and J5v == 0.0)
    J00 = [float(net_request(np.array([0.0]), np.array([0.0]), u)[0]) for u in (False, True)]
    add("da.no_signal", "다", "(0, 0): 무신호 → 두 조건 모두 수정 없음", J00 == [0.0, 0.0])
    # 처리 순서: 양쪽 요청을 같은 시점에 구해 순수정량을 한 번 적용 → 순서를 바꿔도 같다 (차례로 적용·각각 자르기와 구별)
    W0o = np.array([[1.0]])
    r0 = np.array([[-0.94]])
    reqs = [(0.02, 0.0), (0.0, 0.03)]                                       # 올림 0.02, 내림 0.03 (η·n_in·W0 = 1 이 되도록 아래에서 나눈다)
    scale = 1.0 / (ETA_HIDDEN * 1 * 1.0)
    outs = []
    for order in (reqs, reqs[::-1]):
        gp = sum(a for a, _b in order) * 1.0
        gn = sum(b for _a, b in order) * 1.0
        outs.append([float(hidden_update(r0, W0o, net_request(np.array([[gp]]) * scale, np.array([[gn]]) * scale, u), 1)[0, 0])
                     for u in (False, True)])
    seq1 = min(max(min(max(r0[0, 0] + 0.02, R_MIN), R_MAX) - 0.03, R_MIN), R_MAX)  # 차례로 적용하며 각각 자르면 (올림 먼저)
    seq2 = min(max(min(max(r0[0, 0] - 0.03, R_MIN), R_MAX) + 0.02, R_MIN), R_MAX)  # (내림 먼저)
    add("da.order", "다", "양쪽 요청의 처리 순서를 바꿔도 결과가 같다 (순수정량을 한 번만 적용; 차례로 적용하며 자르면 순서에 따라 달라진다)",
        outs[0] == outs[1] and abs(seq1 - seq2) > 1e-6, detail=f"한 번 적용 {outs[0]} · 차례로 {seq1:.4f} / {seq2:.4f}")
    Hq = np.array([[0.005]])
    head_once = [float(head_update(Hq, net_request(np.array([[0.5]]), np.array([[0.8]]), u))[0, 0]) for u in (False, True)]
    seq_h1 = float(head_update(head_update(Hq, np.array([[0.5]])), np.array([[-0.8]]))[0, 0])
    seq_h2 = float(head_update(head_update(Hq, np.array([[-0.8]])), np.array([[0.5]]))[0, 0])
    add("da.order_head", "다", "출력층도 순수정량을 한 번만 적용 (0 경계를 차례로 적용하면 순서에 따라 달라진다)",
        abs(head_once[0] - (0.005 - ETA_HEAD * 0.3)) < 1e-15 and seq_h1 != seq_h2,
        detail=f"한 번 적용 A {head_once[0]:.6g} · v20 {head_once[1]:.6g} · 차례로 {seq_h1:.6g} / {seq_h2:.6g}")
    add("ga.summary", "가", "가 요약: 위 '가' 항목이 모두 통과", all(r["status"] == "통과" for r in recs if r["group"] == "가"),
        detail=f"최대 차 — 반복문 {worst['loop']:.2e} · v20 D·M {worst['v20']:.2e} · D 만 전달한 순수정량 {worst['u']:.2e} · 총량 보존 {worst['cons']:.2e}")
    return recs


def first_batch_checks(caps: dict[str, dict[str, Any]], diag: dict[str, dict[str, Any]], indep: dict[str, bool], idx16: np.ndarray,
                       y16: np.ndarray, ref_ok: tuple[bool, str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """라. 두 조건의 실제 첫 학습 배치: 갱신 직전 logits·P·N·U 가 같은지, F 적용 뒤 수정량 차이, 독립성, (표준·기본일 때) 기준값 대조."""
    recs: list[dict[str, Any]] = []
    A, V = caps["A_NEUTRAL"], caps["V20_CONFLICT"]

    def same(cid: str, name: str, a: np.ndarray, b: np.ndarray, layer: str = "") -> None:
        exact = bool(np.array_equal(a, b))
        ok, me, ra = _close(a, b)
        recs.append({"id": cid, "group": "라", "name": name, "layer": layer, "status": "통과" if ok else "실패", "max_err": me,
                     "err_over_allowed": ra, "tol": f"atol {ATOL:g} · rtol {RTOL:g}",
                     "detail": "정확히 같음 (차 0)" if exact else f"반올림 수준 차이 (최대 {me:.3e})"})

    same("ra.logits", "갱신 직전 logits", A["z"], V["z"])
    for m in MATS:
        same(f"ra.{m}.P", f"{m} 출력 뉴런에 도착한 P", A["arrive"][m][0], V["arrive"][m][0], m)
        same(f"ra.{m}.N", f"{m} 출력 뉴런에 도착한 N", A["arrive"][m][1], V["arrive"][m][1], m)
        same(f"ra.{m}.U", f"{m} 순수정 요청 U = Gp − Gn (F 적용 전)", A["G"][m][0] - A["G"][m][1], V["G"][m][0] - V["G"][m][1], m)
    for c, ok in indep.items():
        recs.append({"id": f"ra.indep.{c}", "group": "라", "name": f"{c} 갱신이 다른 조건의 모델을 바꾸지 않는다", "status": "통과" if ok else "실패",
                     "detail": "다른 모델의 상태 해시가 그대로" if ok else "다른 모델이 바뀌었다"})
    rec: dict[str, Any] = {"indices": idx16.tolist(), "labels": y16.tolist(), "ce": A["ce_sum"] / len(y16), "correct": A["correct"],
                           "ce_V20": V["ce_sum"] / len(y16), "correct_V20": V["correct"],
                           "dW_fro": {c: {m: diag[c][m]["dW_fro"] for m in MATS} for c in CONDITIONS}}
    rec["dW_difference_fro"] = {}
    for m in MATS:
        dA = A["W_after"][m] - A["W_old"][m]
        dV = V["W_after"][m] - V["W_old"][m]
        dd = dA - dV
        rec["dW_difference_fro"][m] = {"fro": float(np.linalg.norm(dd)), "max_abs": float(np.abs(dd).max()), "exact_zero": int((dd == 0).sum()),
                                       "nonzero": int((dd != 0).sum())}
    applicable, why = ref_ok
    if not applicable:
        recs.append({"id": "ra.reference", "group": "라", "name": "첫 배치 기준값 대조 (요청서 표)", "status": "실행 안 함", "detail": why})
        rec["reference"] = {"applied": False, "reason": why}
        return recs, rec
    ref = FIRST_BATCH_REF

    def ref_cmp(cid: str, name: str, val: float, refv: float, layer: str = "") -> None:
        ok, me, ra = _close(val, refv, REF_ATOL, REF_RTOL)
        recs.append({"id": cid, "group": "라", "name": name, "layer": layer, "status": "통과" if ok else "실패", "max_err": me,
                     "err_over_allowed": ra, "tol": f"atol {REF_ATOL:g} · rtol {REF_RTOL:g}", "detail": f"계산 {val:.12g} · 기준 {refv:.12g}"})

    recs.append({"id": "ra.ref.indices", "group": "라", "name": "첫 배치 공식 train 0 기준 인덱스 16 개 = 기준", "status": "통과" if idx16.tolist() == ref["indices"] else "실패",
                 "detail": f"계산 앞 5 개 {idx16[:5].tolist()} · 기준 {ref['indices'][:5]}"})
    recs.append({"id": "ra.ref.labels", "group": "라", "name": "첫 배치 레이블 = 기준", "status": "통과" if y16.tolist() == ref["labels"] else "실패",
                 "detail": f"계산 {y16.tolist()}"})
    ref_cmp("ra.ref.ce", "갱신 전 평균 CE", rec["ce"], ref["ce"])
    recs.append({"id": "ra.ref.correct", "group": "라", "name": "갱신 전 정답 수", "status": "통과" if rec["correct"] == ref["correct"] else "실패",
                 "detail": f"계산 {rec['correct']}/16 · 기준 {ref['correct']}/16"})
    for c in CONDITIONS:
        for m in MATS:
            ref_cmp(f"ra.ref.{c}.{m}", f"{c} 첫 배치 ‖W_new − W_old‖_F", rec["dW_fro"][c][m], ref["dW_fro"][c][m], m)
    extra = []
    for m, vals in FIRST_BATCH_REF_EXTRA.items():
        mine = {"U_abs_mean": diag["A_NEUTRAL"][m]["U_abs_mean"], "V_mean": diag["A_NEUTRAL"][m]["V_mean"],
                "F_times_U_abs_mean": diag["V20_CONFLICT"][m]["J_abs_mean"], "delta_difference_l2": rec["dW_difference_fro"][m]["fro"],
                "sum_abs_D_over_sum_M": diag["A_NEUTRAL"][m]["D_over_M"]}
        for k, refv in vals.items():
            v = mine[k]
            ok = v is not None and _close(v, refv, REF_ATOL, REF_RTOL)[0]
            extra.append({"matrix": m, "item": k, "computed": v, "reference": refv, "match": bool(ok)})
    rec["reference"] = {"applied": True, "reason": why, "extra_informational": extra}
    return recs, rec


# ======================================================================
# 실험 (두 조건 · 같은 배치 경계 · 독립 상태)
# ======================================================================
def settings_record(epochs: int, n_dev: int) -> dict[str, Any]:
    return {"seed": SEED, "epochs": int(epochs), "batch_size": BATCH_SIZE, "eval_batch": EVAL_BATCH, "eta_hidden": ETA_HIDDEN, "eta_head": ETA_HEAD,
            "r_range": [R_MIN, R_MAX], "dims": list(DIMS), "n_dev": int(n_dev), "sign_tag": SIGN_TAG, "head_init": "default_rng([seed, 9090, 32]) · 0.01/√32",
            "conditions": list(CONDITIONS), "blas_threads": BLAS_THREADS, "dtype": "float64", "bootstrap": {"rng": list(BOOT_SEED), "reps": BOOT_REPS}}


def is_default_settings(n_dev: int) -> bool:
    return (SEED, BATCH_SIZE, ETA_HIDDEN, ETA_HEAD, R_MIN, R_MAX, tuple(DIMS), SIGN_TAG, int(n_dev)) == \
        (20251011, 16, 0.001, 0.01, -0.95, 3.0, (784, 128, 64, 32, 10), 19, 10000)


def save_model(path: Path, model: FCModel, meta: dict[str, Any]) -> str:
    arr = dict(model.arrays())
    arr.update({"W1": model.W(0), "W2": model.W(1), "W3": model.W(2)})
    meta = dict(meta, format=MODEL_FORMAT, program=PROGRAM, version=VERSION, state_sha256=model.state_sha(), utc=utc_now())
    arr["__meta__"] = np.frombuffer(dumps(meta, indent=None).encode("utf-8"), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez(buf, **arr)
    atomic_write_bytes(path, buf.getvalue())
    return meta["state_sha256"]


def load_model(path: Path, W0s: Sequence[np.ndarray], H0: np.ndarray) -> tuple[FCModel, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(bytes(z["__meta__"]).decode("utf-8"))
        arrs = {k: np.array(z[k]) for k in ("r1", "r2", "r3", "H", "W1", "W2", "W3")}
    if meta.get("format") != MODEL_FORMAT:
        raise V21Error(f"{path.name}: 이 프로그램의 모델 파일이 아니다.")
    m = FCModel(W0s, H0)
    m.set_arrays(arrs)
    if m.state_sha() != meta.get("state_sha256") or not all(np.array_equal(m.W(l), arrs[f"W{l + 1}"]) for l in range(3)):
        raise V21Error(f"{path.name}: 해시 또는 W = W0·(1 + r) 가 기록과 다르다.")
    return m, meta


class Experiment:
    """입력 확인 → 소형 수식 검산 → 같은 초기화 → 학습·검증 (두 조건, epoch 마다 먼저 하는 조건을 번갈아) → 선택 → test → 비교·요약·ZIP."""

    def __init__(self, data: dict[str, Any], *, epochs: int, out_root: Path, interactive: bool = True, n_dev: int = N_DEV,
                 quiet: bool = False, inject: Callable[["Experiment", str, int, str, int], None] | None = None):
        self.data = data
        self.E = int(epochs)
        self.out_root = Path(out_root)
        self.interactive = interactive
        self.n_dev = int(n_dev)
        self.quiet = quiet
        self.inject = inject
        self.clock = time.perf_counter
        self.stop = StopFlag()

    def log(self, msg: str = "") -> None:
        if not self.quiet:
            say(msg)

    # ---------------------------------------------------------------- 실행 폴더 · 이어 가기
    def _find_incomplete(self, ident_sha: str) -> list[Path]:
        out = []
        if not self.out_root.is_dir():
            return out
        for c in sorted(self.out_root.glob("run_*")):
            try:
                cfg, st = read_json(c / "config.json"), read_json(c / "state.json")
            except (OSError, ValueError):
                continue
            if cfg.get("format") == RUN_FORMAT and cfg.get("identity_sha256") == ident_sha and st.get("phase") not in ("done", "검산 실패") \
                    and (c / "resume_state.npz").is_file():
                out.append(c)
        return out

    def _new_dir(self) -> Path:
        base = self.out_root / f"run_{local_stamp()}"
        p, k = base, 2
        while p.exists():
            p, k = Path(f"{base}_{k}"), k + 1
        p.mkdir(parents=True)
        return p

    # ---------------------------------------------------------------- 저장
    def _save_checks(self) -> None:
        write_json(self.dir / "checks.json", {"format": "fc_v21/checks/1", "sessions": self.check_sessions})

    def _save_boundary(self) -> float:
        """두 조건 모두 마친 epoch 경계를 한 파일 (resume_state.npz) 에 원자적으로 저장하고, 조건별 last·best 와 기록 파일을 쓴다."""
        with self.stop.critical():
            t0 = self.clock()
            arr: dict[str, np.ndarray] = {}
            for c in CONDITIONS:
                for k, a in self.models[c].arrays().items():
                    arr[f"{c}__last__{k}"] = a
                if self.best_arr[c] is not None:
                    for k, a in self.best_arr[c].items():
                        arr[f"{c}__best__{k}"] = a
            self.st["utc"] = utc_now()
            arr["__meta__"] = np.frombuffer(dumps({"format": RESUME_FORMAT, "state": self.st}, indent=None).encode("utf-8"), dtype=np.uint8)
            buf = io.BytesIO()
            np.savez(buf, **arr)
            atomic_write_bytes(self.dir / "resume_state.npz", buf.getvalue())
            e = int(self.st["epochs_done"])
            for c in CONDITIONS:
                save_model(self.dir / f"last_{c}.npz", self.models[c], {"condition": c, "epoch": e, "kind": "last"})
                if self.best_dirty.get(c) and self.best_arr[c] is not None:
                    bm = FCModel(self.W0s, self.H0)
                    bm.set_arrays(self.best_arr[c])
                    save_model(self.dir / f"best_{c}.npz", bm, {"condition": c, "epoch": self.st["best"][c]["epoch"], "kind": "best"})
                    self.best_dirty[c] = False
            dt = self.clock() - t0
            self.st["times"]["save_s"] = float(self.st["times"].get("save_s", 0.0)) + dt
            write_json(self.dir / "history.json", {"format": "fc_v21/history/1", "history": self.st["history"]})
            write_json(self.dir / "state.json", self._public_state())
        return dt

    def _public_state(self) -> dict[str, Any]:
        st = {k: v for k, v in self.st.items() if k != "history"}
        st["history_epochs"] = [h["epoch"] for h in self.st["history"]]
        return st

    # ---------------------------------------------------------------- 진입
    def run(self) -> dict[str, Any]:
        with StopFlag() as stop:
            self.stop = stop
            return self._run()

    def _run(self) -> dict[str, Any]:
        d = self.data
        self.log(f"\n[입력] {d['source'].get('path') or d['source']['kind']} · train {len(d['y_train']):,} · test {len(d['y_test']):,} · "
                 f"표준 MNIST 여부: {'예' if d['standard'] else '아니오'} ({d['standard_reason']})")
        t0 = self.clock()
        fchecks = formula_checks()
        self.train_idx, self.dev_idx, alloc = make_split(d["y_train"], self.n_dev, SEED)
        split_checks = [{"id": "split.sizes", "group": "입력", "name": "학습·dev 분할 크기", "status": "통과" if len(self.dev_idx) == self.n_dev
                         and len(self.train_idx) + len(self.dev_idx) == len(d["y_train"]) else "실패",
                         "detail": f"학습 {len(self.train_idx):,} · dev {len(self.dev_idx):,} · dev 클래스별 {alloc.tolist()}"}]
        ref_ok = (bool(d["standard"]) and is_default_settings(self.n_dev),
                  d["standard_reason"] if not d["standard"] else ("기본 설정" if is_default_settings(self.n_dev) else "기본 설정이 아니다"))
        if ref_ok[0]:
            split_checks.append({"id": "split.ref_dev_counts", "group": "입력", "name": "dev 클래스별 수 = 기준 (표준 원본)",
                                 "status": "통과" if alloc.tolist() == FIRST_BATCH_REF["dev_counts"] else "실패", "detail": f"{alloc.tolist()}"})
        self.W0s = [sign_init(SEED, l, DIMS[l + 1], DIMS[l]) for l in range(3)]
        self.H0 = head_init(SEED)
        init = {"W0_sha256": [sha256_array(w) for w in self.W0s], "H0_sha256": sha256_array(self.H0),
                "r0": "모두 0", "sign_stream": "PCG64(SeedSequence([seed, 19, l, j])) → (n_in+7)//8 바이트 → unpackbits → (2·비트 − 1)/√n_in"}
        ident = {"program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "settings": settings_record(self.E, self.n_dev),
                 "data": d["identity"], "split": {"dev_counts": alloc.tolist(), "train_idx_sha256": sha256_array(self.train_idx),
                                                  "dev_idx_sha256": sha256_array(self.dev_idx)}, "init": init}
        ident_sha = sha256_text(dumps(ident, indent=None))
        resume_dir = None
        found = self._find_incomplete(ident_sha)
        if found:
            cand = found[-1]
            self.log(f"\n  같은 설정·데이터·초기화의 미완료 실행이 있다: {cand}")
            yes = True
            if self.interactive:
                try:
                    yes = input("  이 실행을 이어 가는가? (Enter = 이어 가기, n = 새 실행): ").strip().lower() in ("", "y", "yes", "예", "ㅇ")
                except EOFError:
                    raise QuitRequested from None
            resume_dir = cand if yes else None
        self.dir = resume_dir or self._new_dir()
        self.check_sessions = read_json(self.dir / "checks.json")["sessions"] if (resume_dir and (self.dir / "checks.json").is_file()) else []
        session = {"utc": utc_now(), "kind": "이어 가기" if resume_dir else "새 실행", "checks": d["checks"] + split_checks + fchecks}
        self.check_sessions.append(session)
        self._save_checks()
        fails = [c for c in session["checks"] if c["status"] == "실패"]
        n_ok = sum(1 for c in session["checks"] if c["status"] == "통과")
        self.log(f"\n[검산] 입력·분할·소형 수식 검산 {n_ok}/{len(session['checks'])} 통과 ({fmt_s(self.clock() - t0)}) → {self.dir / 'checks.json'}")
        if fails:
            self._fail_checks(fails, resume_dir is None)
        self.env = env_record()
        if resume_dir is None:
            base = FCModel(self.W0s, self.H0)
            self.models = {c: base.clone() for c in CONDITIONS}                 # 하나의 초기 상태를 두 모델에 깊은 복사
            shared = any(np.shares_memory(a, b) for a, b in zip(self.models["A_NEUTRAL"].arrays().values(),
                                                                self.models["V20_CONFLICT"].arrays().values()))
            init.update(state_sha256={c: self.models[c].state_sha() for c in CONDITIONS}, shared_memory=bool(shared))
            if shared or len(set(init["state_sha256"].values())) != 1:
                raise CheckFailed("두 조건의 초기 상태가 같지 않거나 메모리를 공유한다.")
            self.cfg = {"format": RUN_FORMAT, "program": PROGRAM, "version": VERSION, "program_sha256": ident["program_sha256"], "created_utc": utc_now(),
                        "identity": ident, "identity_sha256": ident_sha, "settings": settings_record(self.E, self.n_dev),
                        "data": {"source": d["source"], "array_sha256": d["identity"], "standard": d["standard"], "standard_reason": d["standard_reason"],
                                 "preprocess": "uint8 → 행 우선 784 → float64 → /255 한 번 (증강 없음)",
                                 "split": {"rule": "counts·n_dev/n_total 내림 + 남은 몫 큰 클래스에 1 씩, default_rng([seed, 107]) 로 0~9 순서",
                                           "dev_counts": alloc.tolist(), "n_train": len(self.train_idx), "n_dev": len(self.dev_idx),
                                           "train_idx_sha256": ident["split"]["train_idx_sha256"], "dev_idx_sha256": ident["split"]["dev_idx_sha256"]},
                                 "order": "epoch e (1 부터) = default_rng([seed, 1010, e, 11]).permutation(n_train) → train_idx[order], 두 조건이 같은 배치 경계"},
                        "init": init, "structure": {"dims": list(DIMS), "matrices": {"W1": [128, 784], "W2": [64, 128], "W3": [32, 64], "W4": [10, 32]},
                                                    "connections": {"W1": 100352, "W2": 8192, "W3": 2048, "W4": 320, "total": 110912}},
                        "rules": {"forward": "Z = X·Wᵀ, A = max(Z, 0), mask = 1[Z > 0], 편향 0; z = h·Hᵀ, p = softmax, δ = onehot − p",
                                  "propagate": "S = |X|·|W|ᵀ, Ap = safe_div(Lp, S), An = safe_div(Ln, S), P_prev = |X|⊙(Ap·W⁺ + An·W⁻), N_prev = |X|⊙(An·W⁺ + Ap·W⁻)",
                                  "requests": "은닉 Gp = Lpᵀ·X/B, Gn = Lnᵀ·X/B; 출력 Gp = mean_b(max(δ,0)·h·R), Gn = mean_b(max(−δ,0)·h·R), R = |H·h|/Σ|H·h|",
                                  "A_NEUTRAL": "J = U = Gp − Gn (F = 1)", "V20_CONFLICT": "V > 0: C = clip(|U|/V, 0, 1), F = 0.5 + 0.5·C, J = F·U; V = 0: 0",
                                  "update": "은닉 Δr = η_hidden·n_in·W0·J, r = clip(r + Δr, −0.95, 3), W = W0·(1 + r); 출력 Q = H + η_head·J (0 경계)",
                                  "order": "순방향 → 양쪽 신호 전달·네 행렬 수정량 (갱신 전 상태) → 네 행렬 동시 갱신; P·N 은 배치마다 버린다",
                                  "timing": "epoch 마다 먼저 하는 조건을 번갈아 (홀수 epoch: A_NEUTRAL 먼저). 순수 학습 = batch_step 만 (입력 꺼내기·진단·평가·저장 제외)"},
                        "environment": self.env}
            write_json(self.dir / "config.json", self.cfg)
            self.st = {"format": STATE_FORMAT, "identity_sha256": ident_sha, "phase": "train", "epochs_done": -1, "history": [],
                       "best": {c: None for c in CONDITIONS}, "times": {"save_s": 0.0, **{c: {"train_s": 0.0, "data_s": 0.0, "diag_s": 0.0, "dev_s": 0.0}
                                                                                         for c in CONDITIONS}},
                       "order_sha256": {}, "first_batch": None, "sessions": []}
            self.best_arr: dict[str, dict[str, np.ndarray] | None] = {c: None for c in CONDITIONS}
            self.best_dirty: dict[str, bool] = {c: False for c in CONDITIONS}
        else:
            self.cfg = read_json(self.dir / "config.json")
            self._load_resume()
        self.st["sessions"].append({"start_utc": utc_now(), "environment": self.env})
        try:
            if self.st["phase"] == "train":
                self._train()
            if self.st["phase"] == "test":
                self._test()
            if self.st["phase"] == "summary":
                self._finish()
        except Interrupted as exc:
            self.log(f"\n[멈춤] {exc}\n  두 조건 모두 마친 마지막 epoch 경계: epoch {max(0, int(self.st['epochs_done']))} — 다시 Run → 1 이면 그 경계부터 이어 간다.\n"
                     f"  실행 폴더: {self.dir}")
            raise
        return self.st

    def _fail_checks(self, fails: list[dict[str, Any]], new_run: bool) -> None:
        lines = [f"    [{c.get('group')}] {c.get('layer') or ''} {c['name']} — 최대 오차 {fmt_g(c.get('max_err'))} · 허용 {c.get('tol', '-')} · {c.get('detail', '')}"
                 for c in fails]
        if new_run or not hasattr(self, "st"):
            write_json(self.dir / "state.json", {"format": STATE_FORMAT, "phase": "검산 실패", "utc": utc_now()})
        else:
            self.st["phase"] = "검산 실패"
            write_json(self.dir / "state.json", self._public_state())
        raise CheckFailed("검산 실패 — 학습하지 않고 멈춘다:\n" + "\n".join(lines) + f"\n  기록: {self.dir / 'checks.json'}")

    def _load_resume(self) -> None:
        with np.load(self.dir / "resume_state.npz", allow_pickle=False) as z:
            meta = json.loads(bytes(z["__meta__"]).decode("utf-8"))
            arrs = {k: np.array(z[k]) for k in z.files if k != "__meta__"}
        if meta.get("format") != RESUME_FORMAT:
            raise V21Error("resume_state.npz 가 이 프로그램의 형식이 아니다.")
        self.st = meta["state"]
        self.models, self.best_arr, self.best_dirty = {}, {}, {}
        for c in CONDITIONS:
            m = FCModel(self.W0s, self.H0)
            m.set_arrays({k: arrs[f"{c}__last__{k}"] for k in ("r1", "r2", "r3", "H")})
            last = (self.st.get("last_sha256") or {}).get(c)
            if last is not None and m.state_sha() != last:
                raise V21Error(f"resume_state.npz 의 {c} 상태 해시가 기록과 다르다.")
            self.models[c] = m
            self.best_arr[c] = {k: arrs[f"{c}__best__{k}"] for k in ("r1", "r2", "r3", "H")} if f"{c}__best__H" in arrs else None
            self.best_dirty[c] = False
        self.log(f"  저장된 경계를 읽었다: 두 조건 모두 epoch {max(0, int(self.st['epochs_done']))} 까지 완료 · 단계 {self.st['phase']}")

    # ---------------------------------------------------------------- 학습
    def _dev_eval(self, c: str) -> tuple[dict[str, Any], float]:
        t0 = self.clock()
        res = evaluate(self.models[c], self.data["x_train"], self.data["y_train"], self.dev_idx)
        return res, self.clock() - t0

    def _epoch0(self) -> None:
        row: dict[str, Any] = {"epoch": 0}
        for c in CONDITIONS:
            res, dt = self._dev_eval(c)
            self.st["times"][c]["dev_s"] += dt
            row[c] = {"dev_accuracy": res["accuracy"], "dev_ce": res["ce"], "dev_s": dt, "train_s_cum": 0.0, "dev_act_frac": res["act_frac"],
                      "dev_pred_counts": res["pred_counts"], "end": end_stats(self.models[c])}
        row["diff"] = {"dev_accuracy_pp": 100.0 * (row["A_NEUTRAL"]["dev_accuracy"] - row["V20_CONFLICT"]["dev_accuracy"]),
                       "dev_ce": row["A_NEUTRAL"]["dev_ce"] - row["V20_CONFLICT"]["dev_ce"]}
        self.st["history"].append(row)
        self.st["epochs_done"] = 0
        self.st["last_sha256"] = {c: self.models[c].state_sha() for c in CONDITIONS}
        row["save_s"] = self._save_boundary()
        self.log(f"  [epoch 0] (학습 전 기준) dev {fmt_pct(row['A_NEUTRAL']['dev_accuracy'])} · CE {row['A_NEUTRAL']['dev_ce']:.5f} (두 조건 같은 초기 모델)")

    def _batch(self, c: str, idx_all: np.ndarray, bi: int, acc: dict[str, float], capture: bool) -> dict[str, Any] | None:
        B = BATCH_SIZE
        t0 = self.clock()
        idx = idx_all[bi * B:(bi + 1) * B]
        X = self.data["x_train"][idx].astype(np.float64) / 255.0
        y = self.data["y_train"][idx]
        t1 = self.clock()
        cap: dict[str, Any] | None = {} if capture else None
        correct, ce_sum = batch_step(self.models[c], X, y, USE_F[c], cap)
        t2 = self.clock()
        acc["data_s"] += t1 - t0
        acc["train_s"] += t2 - t1
        acc["n"] += len(y)
        acc["correct"] += correct
        acc["ce_sum"] += ce_sum
        if cap is not None:
            t3 = self.clock()
            m = self.models[c]
            cap.update(idx=idx, y=y, correct=correct, ce_sum=ce_sum, W_after={"W1": m.W(0), "W2": m.W(1), "W3": m.W(2), "W4": m.H})
            cap["diag"] = batch_diag(cap, m, USE_F[c])
            acc["diag_s"] += self.clock() - t3
        if self.inject is not None:
            self.inject(self, "batch", int(self.st["epochs_done"]) + 1, c, bi)
        return cap

    def _train(self) -> None:
        if int(self.st["epochs_done"]) < 0:
            self._epoch0()
        n_tr = int(len(self.train_idx))
        B = BATCH_SIZE
        nb = int(math.ceil(n_tr / B))
        self.st["batches_per_epoch"], self.st["last_batch_size"] = nb, n_tr - (nb - 1) * B
        self.log(f"\n[학습] {self.E} epoch × {nb:,} 배치 (배치 {B}, 마지막 배치 {self.st['last_batch_size']}) · 두 조건 · float64 · BLAS 스레드 {BLAS_THREADS}"
                 + ("" if int(self.st["epochs_done"]) == 0 else f" — epoch {int(self.st['epochs_done'])} 경계부터 이어 간다"))
        t_prog = self.clock()
        while int(self.st["epochs_done"]) < self.E:
            e = int(self.st["epochs_done"]) + 1
            order = epoch_order(SEED, e, n_tr)
            idx_all = self.train_idx[order]
            osha = sha256_array(idx_all)
            if self.st["order_sha256"].get(str(e), osha) != osha:
                raise V21Error(f"epoch {e} 의 학습 순서가 저장 기록과 다르다.")
            seq = CONDITIONS if e % 2 == 1 else CONDITIONS[::-1]
            acc = {c: {"n": 0, "correct": 0, "ce_sum": 0.0, "train_s": 0.0, "data_s": 0.0, "diag_s": 0.0} for c in CONDITIONS}
            caps: dict[str, dict[str, Any]] = {}
            start = 0
            if e == 1:
                # 첫 배치는 두 조건을 연달아 처리하고 바로 대조한다 (검산 때문에 같은 배치를 두 번 갱신하지 않는다)
                indep = {}
                for c in seq:
                    other = CONDITIONS[1] if c == CONDITIONS[0] else CONDITIONS[0]
                    sha_other = self.models[other].state_sha()
                    caps[c] = self._batch(c, idx_all, 0, acc[c], True)        # type: ignore[assignment]
                    indep[c] = self.models[other].state_sha() == sha_other
                    if self.stop.requested:
                        raise Interrupted(f"epoch {e} 첫 배치에서 멈춤")
                diag = {c: caps[c]["diag"] for c in CONDITIONS}
                recs, fb = first_batch_checks(caps, diag, indep, caps["A_NEUTRAL"]["idx"], caps["A_NEUTRAL"]["y"],
                                              (self.data["standard"] and is_default_settings(self.n_dev),
                                               self.data["standard_reason"] if not self.data["standard"] else
                                               ("기본 설정" if is_default_settings(self.n_dev) else "기본 설정이 아니다")))
                self.check_sessions[-1]["checks"] += recs
                self._save_checks()
                self.st["first_batch"] = fb
                fails = [r for r in recs if r["status"] == "실패"]
                n_ok = sum(1 for r in recs if r["status"] == "통과")
                n_skip = sum(1 for r in recs if r["status"] == "실행 안 함")
                self.log(f"  [첫 배치 검산] {n_ok}/{len(recs)} 통과" + (f" · 실행 안 함 {n_skip} (기준값 대조: {fb['reference'].get('reason')})" if n_skip else
                                                                       " · 기준값 대조 적용")
                         + " · ‖ΔW‖_F A/v20: " + " · ".join(f"{m} {fb['dW_fro']['A_NEUTRAL'][m]:.3e}/{fb['dW_fro']['V20_CONFLICT'][m]:.3e}" for m in MATS))
                if fails:
                    self._fail_checks(fails, False)
                start = 1
            for c in seq:
                for bi in range(start, nb):
                    cap = self._batch(c, idx_all, bi, acc[c], bi == 0)
                    if cap is not None:
                        caps[c] = cap
                    if self.stop.requested:
                        raise Interrupted(f"epoch {e} · {c} 배치 {bi + 1}/{nb} 에서 멈춤 (이 epoch 의 진행분은 버린다)")
                    now = self.clock()
                    if now - t_prog >= 30.0:
                        a = acc[c]
                        self.log(f"    epoch {e}/{self.E} · {c} 배치 {bi + 1:,}/{nb:,} · train (갱신 전) {fmt_pct(a['correct'] / max(1, a['n']))} · "
                                 f"CE {a['ce_sum'] / max(1, a['n']):.4f} · 순수 학습 {fmt_s(a['train_s'])}")
                        t_prog = now
            row: dict[str, Any] = {"epoch": e, "first": seq[0], "order_sha256": osha}
            for c in seq:
                res, dt = self._dev_eval(c)
                a = acc[c]
                self.st["times"][c]["train_s"] += a["train_s"]
                self.st["times"][c]["data_s"] += a["data_s"]
                self.st["times"][c]["diag_s"] += a["diag_s"]
                self.st["times"][c]["dev_s"] += dt
                row[c] = {"train_n": a["n"], "train_accuracy": a["correct"] / a["n"], "train_ce": a["ce_sum"] / a["n"], "train_s": a["train_s"],
                          "train_s_cum": self.st["times"][c]["train_s"], "samples_per_s": a["n"] / a["train_s"] if a["train_s"] > 0 else None,
                          "data_s": a["data_s"], "diag_s": a["diag_s"], "dev_accuracy": res["accuracy"], "dev_ce": res["ce"], "dev_s": dt,
                          "dev_act_frac": res["act_frac"], "dev_pred_counts": res["pred_counts"],
                          "diag": {"batch": 1, "batch_n": int(len(caps[c]["y"])), "layers": caps[c]["diag"]}, "end": end_stats(self.models[c])}
                if better(res["accuracy"], res["ce"], self.st["best"][c]):
                    self.st["best"][c] = {"epoch": e, "dev_accuracy": res["accuracy"], "dev_ce": res["ce"], "state_sha256": self.models[c].state_sha()}
                    self.best_arr[c] = {k: v.copy() for k, v in self.models[c].arrays().items()}
                    self.best_dirty[c] = True
                    row[c]["new_best"] = True
            row["diff"] = {"dev_accuracy_pp": 100.0 * (row["A_NEUTRAL"]["dev_accuracy"] - row["V20_CONFLICT"]["dev_accuracy"]),
                           "dev_ce": row["A_NEUTRAL"]["dev_ce"] - row["V20_CONFLICT"]["dev_ce"],
                           "train_accuracy_pp": 100.0 * (row["A_NEUTRAL"]["train_accuracy"] - row["V20_CONFLICT"]["train_accuracy"]),
                           "train_ce": row["A_NEUTRAL"]["train_ce"] - row["V20_CONFLICT"]["train_ce"],
                           "train_s": row["A_NEUTRAL"]["train_s"] - row["V20_CONFLICT"]["train_s"]}
            self.st["history"].append(row)
            self.st["order_sha256"][str(e)] = osha
            self.st["epochs_done"] = e
            self.st["last_sha256"] = {c: self.models[c].state_sha() for c in CONDITIONS}
            row["save_s"] = self._save_boundary()
            ra, rv = row["A_NEUTRAL"], row["V20_CONFLICT"]
            self.log(f"  [epoch {e}/{self.E}] 먼저 {seq[0]} | A: train {fmt_pct(ra['train_accuracy'])} · CE {ra['train_ce']:.4f} · dev {fmt_pct(ra['dev_accuracy'])} · "
                     f"CE {ra['dev_ce']:.4f} · 학습 {fmt_s(ra['train_s'])} | v20: train {fmt_pct(rv['train_accuracy'])} · CE {rv['train_ce']:.4f} · "
                     f"dev {fmt_pct(rv['dev_accuracy'])} · CE {rv['dev_ce']:.4f} · 학습 {fmt_s(rv['train_s'])} | dev 차 (A − v20) "
                     f"{fmt_diff(row['diff']['dev_accuracy_pp'], ' %p')}")
        self._select()

    def _select(self) -> None:
        sel = {}
        for c in CONDITIONS:
            best = None
            for h in self.st["history"]:
                if int(h["epoch"]) >= 1 and better(h[c]["dev_accuracy"], h[c]["dev_ce"], best):
                    best = {"epoch": int(h["epoch"]), "dev_accuracy": h[c]["dev_accuracy"], "dev_ce": h[c]["dev_ce"]}
            tracked = self.st["best"][c]
            if best is None or tracked is None or best["epoch"] != tracked["epoch"]:
                raise V21Error(f"{c}: dev 기록으로 다시 고른 epoch ({best and best['epoch']}) 이 학습 중 기록 ({tracked and tracked['epoch']}) 과 다르다.")
            sel[c] = dict(tracked)
        self.st["selection"] = {"rule": "epoch 1 이후 dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 epoch (조건마다 따로)", **sel}
        self.st["phase"] = "test"
        with self.stop.critical():
            self._save_boundary()
        self.log("\n[선택] " + " · ".join(f"{c} best epoch {sel[c]['epoch']} (dev {fmt_pct(sel[c]['dev_accuracy'])} · CE {sel[c]['dev_ce']:.4f})"
                                         for c in CONDITIONS))

    # ---------------------------------------------------------------- test (두 조건 선택을 모두 마친 뒤 1 회씩)
    def _test(self) -> None:
        self.log("\n[test] 두 best 모델을 같은 공식 test 10,000 장에 1 회씩 평가한다 …")
        res: dict[str, Any] = {}
        n_test = len(self.data["y_test"])
        for c in CONDITIONS:
            m, meta = load_model(self.dir / f"best_{c}.npz", self.W0s, self.H0)
            if meta.get("state_sha256") != self.st["selection"][c]["state_sha256"] or int(meta.get("epoch", -1)) != self.st["selection"][c]["epoch"]:
                raise V21Error(f"best_{c}.npz 가 선택 기록과 맞지 않는다.")
            t0 = self.clock()
            res[c] = evaluate(m, self.data["x_test"], self.data["y_test"], np.arange(n_test))
            res[c]["time_s"] = self.clock() - t0
        y = self.data["y_test"]
        cA, cV = res["A_NEUTRAL"]["correct"], res["V20_CONFLICT"]["correct"]
        pair = {"both_correct": int((cA & cV).sum()), "A_only": int((cA & ~cV).sum()), "V20_only": int((~cA & cV).sum()),
                "both_wrong": int((~cA & ~cV).sum()), "prediction_disagreements": int((res["A_NEUTRAL"]["preds"] != res["V20_CONFLICT"]["preds"]).sum())}
        diff_pp = 100.0 * (res["A_NEUTRAL"]["accuracy"] - res["V20_CONFLICT"]["accuracy"])
        check_pp = 100.0 * (pair["A_only"] - pair["V20_only"]) / n_test
        boot = paired_bootstrap(cA, cV)
        rows = [[i, int(y[i]), int(res["A_NEUTRAL"]["preds"][i]), int(res["V20_CONFLICT"]["preds"][i]), int(cA[i]), int(cV[i])] for i in range(n_test)]
        write_csv(self.dir / "test_predictions.csv", ["test_index", "label", "pred_A_NEUTRAL", "pred_V20_CONFLICT", "correct_A_NEUTRAL", "correct_V20_CONFLICT"], rows)
        for c in CONDITIONS:
            conf = res[c]["confusion"]
            write_csv(self.dir / f"test_confusion_{c}.csv", ["true"] + [f"pred_{j}" for j in range(10)], [[k] + conf[k].tolist() for k in range(10)])
        hist = self.st["history"]
        final = {}
        for c in CONDITIONS:
            sel = self.st["selection"][c]
            last = hist[-1][c]
            T = self.st["times"][c]
            n_seen = sum(int(h[c].get("train_n", 0)) for h in hist if int(h["epoch"]) >= 1)
            final[c] = {"selected_epoch": sel["epoch"], "best_dev_accuracy": sel["dev_accuracy"], "best_dev_ce": sel["dev_ce"],
                        "final_epoch": int(hist[-1]["epoch"]), "final_dev_accuracy": last["dev_accuracy"], "final_dev_ce": last["dev_ce"],
                        "test_accuracy": res[c]["accuracy"], "test_ce": res[c]["ce"], "test_correct": res[c]["correct_count"],
                        "train_s_total": T["train_s"], "samples_per_s": n_seen / T["train_s"] if T["train_s"] > 0 else None,
                        "dev_s_total": T["dev_s"], "data_s_total": T["data_s"], "diag_s_total": T["diag_s"], "test_s": res[c]["time_s"],
                        "test_pred_counts": res[c]["pred_counts"]}
        tA, tV = final["A_NEUTRAL"]["train_s_total"], final["V20_CONFLICT"]["train_s_total"]
        comp = {"format": "fc_v21/comparison/1", "utc": utc_now(), "final": final,
                "difference_A_minus_V20": {"test_accuracy_pp": diff_pp, "test_ce": final["A_NEUTRAL"]["test_ce"] - final["V20_CONFLICT"]["test_ce"],
                                           "best_dev_accuracy_pp": 100.0 * (final["A_NEUTRAL"]["best_dev_accuracy"] - final["V20_CONFLICT"]["best_dev_accuracy"]),
                                           "final_dev_accuracy_pp": 100.0 * (final["A_NEUTRAL"]["final_dev_accuracy"] - final["V20_CONFLICT"]["final_dev_accuracy"]),
                                           "train_s": tA - tV, "train_s_ratio_A_over_V20": tA / tV if tV > 0 else None},
                "paired_test": dict(pair, accuracy_diff_pp=diff_pp, check_formula_pp=check_pp, check_ok=abs(diff_pp - check_pp) < 1e-9),
                "bootstrap": boot, "same_time": same_time_table(hist),
                "per_epoch": [{"epoch": h["epoch"], **{c: {"dev_accuracy": h[c]["dev_accuracy"], "dev_ce": h[c]["dev_ce"], "train_s_cum": h[c].get("train_s_cum")}
                                                       for c in CONDITIONS}, "diff": h["diff"]} for h in hist],
                "first_batch": self.st.get("first_batch"), "notes_ko": [
                    "학습 과정과 결과의 차이는 이 소형 완전연결망에서 충돌 계수 F 를 없앤 효과로 해석한다 (두 조건 모두 같은 P·N 전달).",
                    "부트스트랩 구간에 0 이 들어 있어도 두 규칙이 같다는 증명이 아니다. 한 초기화·한 seed 의 결과다."]}
        write_json(self.dir / "comparison.json", comp)
        self.st["test"] = {c: {"accuracy": res[c]["accuracy"], "ce": res[c]["ce"]} for c in CONDITIONS}
        self.st["phase"] = "summary"
        with self.stop.critical():
            write_json(self.dir / "state.json", self._public_state())
            self._save_boundary()
        self.log("  " + " · ".join(f"{c} test {fmt_pct(res[c]['accuracy'])} · CE {res[c]['ce']:.4f}" for c in CONDITIONS)
                 + f" · 차 (A − v20) {fmt_diff(diff_pp, ' %p')} · 95% 구간 [{boot['ci95_pp'][0]:+.2f}, {boot['ci95_pp'][1]:+.2f}] %p")

    def _finish(self) -> None:
        comp = read_json(self.dir / "comparison.json")
        write_summary(self, comp)
        self.st["phase"] = "done"
        self.st["finished_utc"] = utc_now()
        write_json(self.dir / "history.json", {"format": "fc_v21/history/1", "history": self.st["history"]})
        write_json(self.dir / "state.json", self._public_state())
        zp = make_zip(self.dir)
        with contextlib.suppress(OSError):
            (self.dir / "resume_state.npz").unlink()                          # 완료 — best·last 파일이 따로 있다
        self.log(f"\n완료 (두 조건 모두 학습·선택·test·요약 저장):\n  실행 폴더: {self.dir.resolve()}\n  요약: {(self.dir / 'summary_ko.txt').resolve()}\n"
                 f"  비교: {(self.dir / 'comparison.json').resolve()}\n  분석용 소형 ZIP (가중치·원본 제외): {zp.resolve()}")


def paired_bootstrap(correct_a: np.ndarray, correct_v: np.ndarray, reps: int = BOOT_REPS) -> dict[str, Any]:
    """이미지별 정오 차이 (+1, −1, 0) 의 관측 빈도에서 default_rng([seed, 2100]) 로 다항분포 (표본 크기 = test 수) 를 reps 회 뽑아
    매회 차이 (%p) = 100·(n₊ − n₋)/n 를 구하고 2.5·97.5 백분위수를 낸다 (저장된 정오값만 쓴다)."""
    d = correct_a.astype(np.int64) - correct_v.astype(np.int64)
    n = int(d.size)
    counts = np.array([(d == 1).sum(), (d == -1).sum(), (d == 0).sum()], dtype=np.int64)
    rng = np.random.default_rng(list(BOOT_SEED))
    draws = rng.multinomial(n, counts / n, size=reps)
    diffs = 100.0 * (draws[:, 0] - draws[:, 1]) / n
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"categories": ["+1 (A만 정답)", "−1 (v20만 정답)", "0 (같음)"], "counts": counts.tolist(), "n": n, "reps": reps,
            "rng": list(BOOT_SEED), "ci95_pp": [float(lo), float(hi)], "mean_pp": float(diffs.mean()),
            "observed_pp": 100.0 * float(counts[0] - counts[1]) / n, "percentile_method": "numpy.percentile (linear)"}


def same_time_table(hist: list[dict[str, Any]]) -> dict[str, Any]:
    """두 모델이 모두 완료한 공통 순수 학습 시간 범위 안의 시점마다, 그 시점까지 실제로 끝낸 마지막 epoch 와 그 dev 값 (보간하지 않는다)."""
    pts = {c: [(int(h["epoch"]), float(h[c].get("train_s_cum") or 0.0), h[c]["dev_accuracy"], h[c]["dev_ce"]) for h in hist] for c in CONDITIONS}
    T = min(pts[c][-1][1] for c in CONDITIONS)
    times = sorted({t for c in CONDITIONS for (_e, t, _a, _ce) in pts[c] if t <= T})
    rows = []
    for t in times:
        r: dict[str, Any] = {"t_s": t}
        for c in CONDITIONS:
            last = [p for p in pts[c] if p[1] <= t][-1]
            r[c] = {"epoch": last[0], "dev_accuracy": last[2], "dev_ce": last[3]}
        r["diff_pp"] = 100.0 * (r["A_NEUTRAL"]["dev_accuracy"] - r["V20_CONFLICT"]["dev_accuracy"])
        rows.append(r)
    return {"common_train_s": T, "rows": rows, "rule_ko": "공통 순수 학습 시간 범위의 시점마다 그때까지 완료한 마지막 epoch 값 (미래 값·보간 없음)"}


def make_zip(run_dir: Path) -> Path:
    zp = run_dir / f"analysis_{run_dir.name}.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".json", ".csv", ".txt") and p != zp:
                z.write(p, arcname=p.name)
    atomic_write_bytes(zp, buf.getvalue())
    return zp


# ======================================================================
# 요약 (summary_ko.txt)
# ======================================================================
def write_summary(ex: Experiment, comp: dict[str, Any]) -> Path:
    st, cfg = ex.st, ex.cfg
    hist = st["history"]
    fin, dif, pair, boot = comp["final"], comp["difference_A_minus_V20"], comp["paired_test"], comp["bootstrap"]
    fb = st.get("first_batch") or {}
    checks = [c for s in ex.check_sessions for c in s["checks"]]
    last_sess = ex.check_sessions[-1]["checks"]
    n_pass = sum(1 for c in last_sess if c["status"] == "통과")
    n_fail = sum(1 for c in last_sess if c["status"] == "실패")
    skipped = [c for c in last_sess if c["status"] == "실행 안 함"]
    ga = next((c for c in last_sess if c["id"] == "ga.summary"), {})
    A, V = "A_NEUTRAL", "V20_CONFLICT"
    L: list[str] = []
    L.append(f"{PROGRAM} {VERSION} — MNIST 완전연결망 (784 → 128 → 64 → 32 → 10) 양수·음수 교정 병렬 전달: A_NEUTRAL (F = 1) vs V20_CONFLICT (F = 0.5 + 0.5·C)")
    L.append(f"실행 폴더: {ex.dir.resolve()}")
    src = cfg["data"]["source"]
    L.append(f"자료: {src.get('path') or (src.get('files') or {}).get('x_train', {}).get('path')} ({src['kind']}) · 표준 MNIST: "
             f"{'예' if cfg['data']['standard'] else '아니오'} ({cfg['data']['standard_reason']}) · 학습 {cfg['data']['split']['n_train']:,} · "
             f"dev {cfg['data']['split']['n_dev']:,} · test {len(ex.data['y_test']):,}")
    S = cfg["settings"]
    envr = cfg.get("environment") or {}
    L.append(f"설정: seed {S['seed']} · epoch {S['epochs']} · batch {S['batch_size']} · η_hidden {S['eta_hidden']} · η_head {S['eta_head']} · float64 · "
             f"BLAS 스레드 {S['blas_threads']} · NumPy {envr.get('numpy')} · Python {envr.get('python')} · {envr.get('platform')}")
    L.append("")
    L.append("[요약 — 세 가지를 나눠 본다]")
    L.append(f"  ① 전달 방식의 수치 동등성: 소형 float64 검산에서 P·N 병렬 행렬식은 간선별 P·N 반복문과, 그리고 v20 의 D·M 따로 전달 참조식과 "
             f"(D_prev = P_prev − N_prev, M_prev = P_prev + N_prev) 허용 오차 (atol {ATOL:g} · rtol {RTOL:g}) 안에서 같았다 — {ga.get('detail', '')}. "
             "F 없이 D 하나만 전달해도 A안의 순수정량과 같았다. 즉 P·N 으로 나눠 보내는 것과 D·M 으로 보내는 것은 수학적으로 같은 전달이다.")
    dwA, dwV = (fb.get("dW_fro") or {}).get(A, {}), (fb.get("dW_fro") or {}).get(V, {})
    last_diag = hist[-1]
    ju = " · ".join(f"{m} {fmt_g(last_diag[V]['diag']['layers'][m]['J_over_U'])}" for m in MATS) if int(last_diag["epoch"]) >= 1 else "-"
    L.append("  ② 충돌 계수 제거에 따른 실제 수정량 차이: 같은 첫 배치 (같은 logits·P·N·U) 에서 ‖ΔW‖_F 는 "
             + " · ".join(f"{m} A {fmt_g(dwA.get(m))} / v20 {fmt_g(dwV.get(m))}" for m in MATS)
             + f". 마지막 epoch 진단 배치에서 v20 의 Σ|J|/Σ|U| 는 {ju} (A안은 규칙상 1).")
    L.append(f"  ③ 학습 후 정확도와 시간: test 정확도 A {fmt_pct(fin[A]['test_accuracy'])} · v20 {fmt_pct(fin[V]['test_accuracy'])} "
             f"(A − v20 = {fmt_diff(dif['test_accuracy_pp'], ' %p')}, 짝지은 부트스트랩 95% 구간 [{boot['ci95_pp'][0]:+.2f}, {boot['ci95_pp'][1]:+.2f}] %p) · "
             f"test CE A {fin[A]['test_ce']:.4f} · v20 {fin[V]['test_ce']:.4f} · 순수 학습 시간 A {fmt_s(fin[A]['train_s_total'])} · v20 "
             f"{fmt_s(fin[V]['train_s_total'])} (차 {dif['train_s']:+.1f}초, 비 A/v20 {fmt_g(dif['train_s_ratio_A_over_V20'])}).")
    L.append("  해석: 학습 과정·결과의 차이는 이 소형 완전연결망에서 F 를 없앤 효과로 본다. P·N 을 따로 저장했다는 사실이나 대형 피질 구조와의 차이로 돌리지 않는다. "
             "두 조건 모두 P·N 전달을 했으므로 D 만 전파할 때의 연산 속도는 이 실험에서 재지 않았다. 한 초기화·한 seed 의 결과라서 seed 간 변동이나 "
             "다른 신경망에서의 일반적인 우열은 알 수 없다. 구간에 0 이 들어 있어도 같음을 증명한 것이 아니다.")
    L.append("")
    L.append(f"[검산] 이번 실행: 통과 {n_pass} · 실패 {n_fail} · 실행 안 함 {len(skipped)}" + (f" ({'; '.join(c['name'] + ' — ' + c.get('detail', '') for c in skipped)})" if skipped else "")
             + f" · 전체 기록 {len(checks)} 항목 → checks.json")
    if fb:
        L.append(f"[첫 배치] epoch 1 배치 1 ({len(fb.get('labels', []))} 장, 앞 5 개 인덱스 {fb.get('indices', [])[:5]}) · 갱신 전 평균 CE {fb.get('ce', 0):.14f} · 정답 {fb.get('correct')}/16 · "
                 f"logits·P·N·U 두 조건 동일 (checks.json 'ra.*') · 기준값 대조 {'적용' if (fb.get('reference') or {}).get('applied') else '적용 안 함 — ' + str((fb.get('reference') or {}).get('reason'))}")
        rows = [[m, fmt_g(dwA.get(m)), fmt_g(dwV.get(m)), fmt_g(fb["dW_difference_fro"][m]["fro"]), f"{fb['dW_difference_fro'][m]['exact_zero']:,}",
                 f"{fb['dW_difference_fro'][m]['nonzero']:,}"] for m in MATS]
        L += table(["행렬", "‖ΔW‖_F A", "‖ΔW‖_F v20", "‖ΔW_A − ΔW_v20‖_F", "차가 정확히 0 인 원소", "차가 0 이 아닌 원소"], rows)
        ext = (fb.get("reference") or {}).get("extra_informational")
        if ext:
            L.append(f"  참고 대조 (멈추지 않음, rtol {REF_RTOL:g}): 일치 {sum(1 for x in ext if x['match'])}/{len(ext)}")
    L.append("")
    L.append("[epoch 별] train 은 갱신 전 예측 (표본 가중), dev 는 epoch 끝 상태. 순수 학습 초 = batch_step 만 (입력 꺼내기·진단·평가·저장 제외)")
    rows = []
    for h in hist:
        e = int(h["epoch"])
        a, v = h[A], h[V]
        rows.append([e, h.get("first", "-") if e else "-", fmt_pct(a.get("train_accuracy")) if e else "-", fmt_pct(a["dev_accuracy"]), f"{a['dev_ce']:.4f}",
                     fmt_pct(v.get("train_accuracy")) if e else "-", fmt_pct(v["dev_accuracy"]), f"{v['dev_ce']:.4f}", fmt_diff(h["diff"]["dev_accuracy_pp"], "%p"),
                     fmt_diff(h["diff"]["dev_ce"]), f"{a.get('train_s', 0):.1f}" if e else "-", f"{v.get('train_s', 0):.1f}" if e else "-"])
    L += table(["epoch", "먼저", "A train", "A dev", "A dev CE", "v20 train", "v20 dev", "v20 dev CE", "dev 차 (A−v20)", "CE 차", "A 학습초", "v20 학습초"], rows)
    L.append("")
    stt = comp["same_time"]
    L.append(f"[같은 순수 학습 시간] 두 모델이 모두 완료한 공통 범위 0 ~ {stt['common_train_s']:.1f}초 · 각 시점까지 실제로 끝낸 마지막 epoch (보간 없음)")
    L += table(["시점 (초)", "A epoch", "A dev", "v20 epoch", "v20 dev", "차 (A−v20)"],
               [[f"{r['t_s']:.1f}", r[A]["epoch"], fmt_pct(r[A]["dev_accuracy"]), r[V]["epoch"], fmt_pct(r[V]["dev_accuracy"]), fmt_diff(r["diff_pp"], "%p")]
                for r in stt["rows"]])
    L.append("")
    if int(last_diag["epoch"]) >= 1:
        e_last = int(last_diag["epoch"])
        L.append(f"[진단 — epoch {e_last} 의 첫 실제 배치 ({last_diag[A]['diag']['batch_n']} 장), 배치 하나의 값 · epoch 전체 통계 아님]")
        for c in CONDITIONS:
            lay = last_diag[c]["diag"]["layers"]
            L.append(f"  {c}")
            L += table(["행렬", "ΣP", "ΣN", "Σ|P−N|/Σ(P+N)", "간선", "무신호", "완전 충돌", "평균 F (유효)", "평균 C (유효)", "Σ|J|/Σ|U|", "‖ΔW‖_F", "ΔW 정확히 0"],
                       [[m, fmt_g(lay[m]["sum_P"]), fmt_g(lay[m]["sum_N"]), fmt_g(lay[m]["D_over_M"]), f"{lay[m]['edges']:,}", f"{lay[m]['no_signal']:,}",
                         f"{lay[m]['full_conflict']:,}", fmt_g(lay[m]["F_mean_valid"]), fmt_g(lay[m]["C_mean_valid"]), fmt_g(lay[m]["J_over_U"]),
                         fmt_g(lay[m]["dW_fro"]), f"{lay[m]['dW_exact_zero']:,}"] for m in MATS])
        L.append("  (A안의 평균 F 는 규칙상 1; 평균 C 는 두 조건 모두 진단용으로 같은 식 |U|/V 로 계산했다. 무신호 = V = 0, 완전 충돌 = V > 0 이고 U = 0)")
        L.append("")
        L.append(f"[epoch {e_last} 끝 상태] 초기와 달라진 가중치 비율 · 상대 변화 ‖W − W0‖/‖W0‖ · dev 은닉층 활성 비율 · 출력 H 의 0 개수 · dev 클래스별 예측 수")
        for c in CONDITIONS:
            en = last_diag[c]["end"]
            L.append(f"  {c}: " + " · ".join(f"{m} {fmt_pct(en[m]['changed_frac'])} / {fmt_g(en[m]['rel_change'])}" for m in MATS)
                     + f" · 활성 {', '.join(fmt_pct(x) for x in last_diag[c]['dev_act_frac'])} · H=0 {en['W4']['zero']} · 예측 수 {last_diag[c]['dev_pred_counts']}")
        L.append("")
    L.append("[최종 표] 조건마다 dev 로 고른 best 를 공식 test 에 1 회")
    L += table(["조건", "선택 epoch", "최고 dev", "최종 epoch dev", "test 정확도", "test CE", "순수 학습", "처리량 (표본/초)"],
               [[c, fin[c]["selected_epoch"], fmt_pct(fin[c]["best_dev_accuracy"]), fmt_pct(fin[c]["final_dev_accuracy"]), fmt_pct(fin[c]["test_accuracy"]),
                 f"{fin[c]['test_ce']:.4f}", fmt_s(fin[c]["train_s_total"]), fmt_g(fin[c]["samples_per_s"])] for c in CONDITIONS])
    L.append(f"  차 (A − v20): test 정확도 {fmt_diff(dif['test_accuracy_pp'], ' %p')} · test CE {fmt_diff(dif['test_ce'])} · 최고 dev {fmt_diff(dif['best_dev_accuracy_pp'], ' %p')} · "
             f"순수 학습 시간 {dif['train_s']:+.2f}초 (비 {fmt_g(dif['train_s_ratio_A_over_V20'])})")
    L.append(f"[짝지은 test 비교] 둘 다 정답 {pair['both_correct']:,} · A만 정답 {pair['A_only']:,} · v20만 정답 {pair['V20_only']:,} · 둘 다 오답 {pair['both_wrong']:,} · "
             f"예측 불일치 {pair['prediction_disagreements']:,} · 검산 100·(A만 − v20만)/{len(ex.data['y_test']):,} = {pair['check_formula_pp']:+.4f} %p "
             f"({'정확도 차와 일치' if pair['check_ok'] else '불일치'})")
    L.append(f"[부트스트랩] 정오 차이 (+1, −1, 0) = {boot['counts']} 의 빈도로 default_rng({boot['rng']}) 다항분포 (표본 {boot['n']:,}) {boot['reps']:,} 회 → "
             f"차이 2.5·97.5 백분위 [{boot['ci95_pp'][0]:+.3f}, {boot['ci95_pp'][1]:+.3f}] %p (관측 {boot['observed_pp']:+.3f} %p). 모델을 다시 학습·평가하지 않았다.")
    L.append("")
    L.append("[파일] config.json · checks.json · history.json · state.json · comparison.json · test_predictions.csv · test_confusion_<조건>.csv · "
             "best_<조건>.npz · last_<조건>.npz · summary_ko.txt · analysis_<실행>.zip (가중치·원본 제외)")
    L.append("[주의] test 는 공식 MNIST test 이며 모델 선택 뒤에 조건마다 한 번만 평가했다. 정확도 차이를 다른 초기화·다른 망으로 일반화하지 않는다.")
    p = ex.dir / "summary_ko.txt"
    write_text(p, "\n".join(L) + "\n")
    return p


# ======================================================================
# 메뉴 · 명령 줄 · 개발 검산
# ======================================================================
def run_menu_choice(folder: Path | None = None, out_root: Path | None = None) -> int:
    try:
        data = locate_and_load(True, folder)
    except DataError as exc:
        say(f"\n[입력 오류] {exc}")
        return 1
    ex = Experiment(data, epochs=EPOCHS, out_root=out_root or (script_dir() / "runs_v21"), interactive=True)
    try:
        ex.run()
    except Interrupted:
        return 130
    except KeyboardInterrupt:
        say("\n[즉시 멈춤] 두 조건 모두 마친 마지막 epoch 경계가 저장돼 있다. 다시 Run → 1 로 이어 간다.")
        return 130
    except V21Error as exc:
        say(f"\n[오류] {exc}")
        return 1
    except Exception as exc:                                               # noqa: BLE001 — 예상하지 못한 오류: 내용을 보이고 멈춘다
        traceback.print_exc()
        say(f"\n[오류] {type(exc).__name__}: {exc}\n  두 조건 모두 마친 마지막 epoch 경계는 저장돼 있다 (다시 Run → 1 로 이어 간다).")
        return 1
    return 0


def interactive_menu(folder: Path | None = None, out_root: Path | None = None) -> int:
    say("    1. MNIST 완전연결망 A안·v20 규칙 비교 실행")
    say("    0. 종료")
    try:
        while True:
            c = input("선택 [1]: ").strip() or "1"
            if c == "0":
                return 0
            if c == "1":
                return run_menu_choice(folder, out_root)
            say("  1 또는 0 을 고른다 (Enter = 1).")
    except (EOFError, QuitRequested):
        return 0
    except KeyboardInterrupt:
        say("\n[중단] Ctrl+C")
        return 130


def main(argv: Sequence[str] | None = None) -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(errors="replace")                           # type: ignore[union-attr]
    if sys.version_info < (3, 10):
        say("Python 3.10 이상이 필요하다.")
        return 2
    if np is None:
        say(f"NumPy 가 없다 — 자동으로 설치하지 않는다.\n  {_NUMPY_ERROR}\n  설치: pip install numpy")
        return 2
    ap = argparse.ArgumentParser(description="v21 MNIST 완전연결망 A안·v20 규칙 비교. 인자 없이 실행하면 한국어 메뉴 (1 = 실행, 0 = 종료).")
    ap.add_argument("--data", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    return interactive_menu(Path(args.data) if args.data else None, Path(args.out) if args.out else None)


def _synthetic_mnist(n_train: int, n_test: int, seed: int = 5) -> dict[str, np.ndarray]:
    """개발 검산용 합성 자료 (공식 MNIST 가 아니다): 클래스마다 다른 원형 패턴 + 잡음, uint8 [N, 28, 28]."""
    rng = np.random.default_rng(seed)
    protos = (rng.uniform(0, 1, (10, 28, 28)) < 0.18).astype(np.float64) * 220.0
    out = {}
    for split, n in (("train", n_train), ("test", n_test)):
        y = rng.integers(0, 10, n)
        x = protos[y] * (rng.uniform(0, 1, (n, 28, 28)) < 0.85) + rng.uniform(0, 35, (n, 28, 28))
        out[f"x_{split}"], out[f"y_{split}"] = np.clip(x, 0, 255).astype(np.uint8), y.astype(np.int64)
    return out


def _write_idx_gz(folder: Path, arrs: dict[str, np.ndarray]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for key, name in IDX_NAMES.items():
        a = arrs[key]
        hdr = struct.pack(">IIII", 2051, a.shape[0], 28, 28) if key.startswith("x") else struct.pack(">II", 2049, a.shape[0])
        with gzip.GzipFile(folder / name, "wb", mtime=0) as f:
            f.write(hdr + (a.reshape(a.shape[0], -1).astype(np.uint8) if key.startswith("x") else a.astype(np.uint8)).tobytes())


def self_test() -> int:
    """개발 검산 (메뉴에는 없다): 소형 수식 검산 · 자료 읽기 · 합성 자료의 전체 흐름 (두 조건) · 중단 뒤 이어 가기 = 연속 실행."""
    say(f"\n[자체 검사] {PROGRAM} {VERSION} — 합성 자료만 쓴다 (공식 MNIST 가 아니다)")
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: Any, detail: str = "") -> None:
        results.append((name, bool(ok), detail))
        say(f"  {'통과' if ok else '실패'}  {name}" + (f" — {detail}" if detail else ""))

    fc = formula_checks()
    bad = [c for c in fc if c["status"] != "통과"]
    check(f"소형 수식 검산 (가·나·다) {len(fc) - len(bad)}/{len(fc)}", not bad, "; ".join(f"{c['id']} {c.get('max_err')}" for c in bad)
          or next(c["detail"] for c in fc if c["id"] == "ga.summary"))
    # 구조·초기값
    W0s = [sign_init(SEED, l, DIMS[l + 1], DIMS[l]) for l in range(3)]
    H0 = head_init(SEED)
    sizes = [w.size for w in W0s] + [H0.size]
    check("행렬 모양·연결 수 = 100,352 · 8,192 · 2,048 · 320 (합 110,912)", sizes == [100352, 8192, 2048, 320] and sum(sizes) == 110912
          and [w.shape for w in W0s] == [(128, 784), (64, 128), (32, 64)] and H0.shape == (10, 32))
    check("W0 = ±1/√n_in (0 없음) · 행마다 독립 흐름 (행 부분 생성 = 전체의 같은 행)",
          all(np.allclose(np.abs(w), 1 / np.sqrt(w.shape[1]), rtol=0, atol=0) for w in W0s)
          and np.array_equal(sign_init(SEED, 1, 64, 128)[5:9], np.stack([sign_init(SEED, 1, 9, 128)[j] for j in range(5, 9)])))
    check("H0 = default_rng([seed, 9090, 32]) 정규 × 0.01/√32 (재현)", np.array_equal(H0, head_init(SEED))
          and abs(float(H0.std()) - 0.01 / math.sqrt(32)) < 0.5 * 0.01 / math.sqrt(32))
    # 분할: 공식 MNIST 의 클래스별 수에서 기준 dev 수가 나온다 (레이블 배열은 합성)
    y_fake = np.concatenate([np.full(n, c) for c, n in enumerate(MNIST_TRAIN_COUNTS)])
    np.random.default_rng(3).shuffle(y_fake)
    tr, dv, alloc = make_split(y_fake)
    check("dev 분할: 공식 MNIST 클래스별 수 → 기준 dev 수 [987, 1124, …] · 학습 50,000 · 정렬된 인덱스", alloc.tolist() == FIRST_BATCH_REF["dev_counts"]
          and len(tr) == 50000 and len(dv) == 10000 and bool((np.diff(tr) > 0).all()) and not np.intersect1d(tr, dv).size)
    # 자료 읽기 (npz · IDX gzip · [N,28,28] · 잘못된 magic)
    tmp = Path(tempfile.mkdtemp(prefix="v21_selftest_"))
    try:
        syn = _synthetic_mnist(600, 200)
        np.savez(tmp / NPZ_NAME, **syn)
        d1 = load_mnist(npz_path=tmp / NPZ_NAME, n_train=600, n_test=200)
        _write_idx_gz(tmp / "idx", syn)
        d2 = load_mnist(idx_files=idx_files_in(tmp / "idx"), n_train=600, n_test=200)
        check("자료 읽기: npz ([N,28,28] 허용) = IDX gzip (gzip·struct·frombuffer) · 픽셀 uint8 · 레이블 0~9",
              all(np.array_equal(d1[k], d2[k]) for k in NPZ_KEYS) and d1["x_train"].shape == (600, 784) and not d1["standard"])
        bad_dir = tmp / "bad"
        _write_idx_gz(bad_dir, syn)
        raw = gzip.open(bad_dir / IDX_NAMES["x_train"], "rb").read()
        with gzip.GzipFile(bad_dir / IDX_NAMES["x_train"], "wb", mtime=0) as f:
            f.write(struct.pack(">I", 2050) + raw[4:])
        try:
            load_mnist(idx_files=idx_files_in(bad_dir), n_train=600, n_test=200)
            caught = ""
        except DataError as exc:
            caught = str(exc)
        check("잘못된 IDX (magic number) 는 파일 이름과 이유를 보이고 멈춘다", "magic number 2050" in caught, caught[:120])
        # 전체 흐름 (합성 600/200, dev 100 → 학습 500 = 31 배치 + 마지막 4 장, 3 epoch)
        def run_once(out: Path, inject: Any = None) -> Experiment:
            ex = Experiment(dict(d1), epochs=3, out_root=out, interactive=False, n_dev=100, quiet=True, inject=inject)
            ex.run()
            return ex

        exA = run_once(tmp / "cont")
        run_dir = exA.dir
        comp = read_json(run_dir / "comparison.json")
        files = {p.name for p in run_dir.iterdir()}
        need = {"config.json", "checks.json", "history.json", "state.json", "comparison.json", "summary_ko.txt", "test_predictions.csv",
                "best_A_NEUTRAL.npz", "last_A_NEUTRAL.npz", "best_V20_CONFLICT.npz", "last_V20_CONFLICT.npz",
                "test_confusion_A_NEUTRAL.csv", "test_confusion_V20_CONFLICT.csv"}
        zp = next(run_dir.glob("analysis_*.zip"))
        zipped = set(zipfile.ZipFile(zp).namelist())
        check("전체 흐름: 두 조건 학습 → 조건별 선택 → test → 비교·요약·ZIP (가중치 제외) · 단계 done", need <= files and exA.st["phase"] == "done"
              and not any(n.endswith(".npz") for n in zipped) and "summary_ko.txt" in zipped and "resume_state.npz" not in files,
              f"best epoch A {comp['final']['A_NEUTRAL']['selected_epoch']} · v20 {comp['final']['V20_CONFLICT']['selected_epoch']}")
        fb = exA.st["first_batch"]
        sess = read_json(run_dir / "checks.json")["sessions"][-1]["checks"]
        ra = [c for c in sess if c["id"].startswith("ra.")]
        check("첫 배치: 두 조건의 갱신 직전 logits·P·N·U 동일 · 독립성 · 수정량 차이 기록 · (합성 자료라) 기준값 대조는 '실행 안 함'",
              all(c["status"] == "통과" for c in ra if c["id"] != "ra.reference") and any(c["id"] == "ra.reference" and c["status"] == "실행 안 함" for c in ra)
              and all(fb["dW_fro"]["A_NEUTRAL"][m] > 0 and fb["dW_fro"]["V20_CONFLICT"][m] > 0 for m in MATS)
              and any(fb["dW_difference_fro"][m]["fro"] > 0 for m in MATS),
              " · ".join(f"{m} {fb['dW_fro']['A_NEUTRAL'][m]:.2e}/{fb['dW_fro']['V20_CONFLICT'][m]:.2e}" for m in MATS))
        hist = exA.st["history"]
        firsts = [h.get("first") for h in hist[1:]]
        check("epoch 마다 먼저 하는 조건을 번갈아 · 같은 순서 해시 · 마지막 배치 4 장 · 순수 학습·평가·저장 시간 분리",
              firsts == ["A_NEUTRAL", "V20_CONFLICT", "A_NEUTRAL"] and exA.st["last_batch_size"] == 4
              and all(h[c]["train_s"] > 0 and h[c]["dev_s"] > 0 for h in hist[1:] for c in CONDITIONS) and len(exA.st["order_sha256"]) == 3)
        pt = comp["paired_test"]
        check("짝지은 test 수 · 검산식 100·(A만 − v20만)/n = 정확도 차 · 부트스트랩 재현", pt["check_ok"]
              and pt["both_correct"] + pt["A_only"] + pt["V20_only"] + pt["both_wrong"] == 200
              and paired_bootstrap(np.array([1, 0, 1, 1], bool), np.array([1, 1, 0, 0], bool)) == paired_bootstrap(np.array([1, 0, 1, 1], bool), np.array([1, 1, 0, 0], bool)),
              f"구간 {comp['bootstrap']['ci95_pp']}")
        # 중단 (epoch 2 의 두 번째 조건 도중) 뒤 이어 가기 = 연속 실행
        def inj(ex: Experiment, stage: str, e: int, c: str, bi: int) -> None:
            if e == 2 and c == "A_NEUTRAL" and bi == 10:
                ex.stop.requested = True
        try:
            run_once(tmp / "intr", inj)
            stopped = False
        except Interrupted:
            stopped = True
        st_i = read_json(next((tmp / "intr").glob("run_*")) / "state.json")
        exB = run_once(tmp / "intr")
        same_models = all(np.array_equal(np.load(exA.dir / f"{k}_{c}.npz")[a], np.load(exB.dir / f"{k}_{c}.npz")[a])
                          for k in ("best", "last") for c in CONDITIONS for a in ("r1", "r2", "r3", "H"))
        compB = read_json(exB.dir / "comparison.json")
        same_test = all(compB["final"][c]["test_accuracy"] == comp["final"][c]["test_accuracy"] and compB["final"][c]["test_ce"] == comp["final"][c]["test_ce"]
                        for c in CONDITIONS) and (exB.dir / "test_predictions.csv").read_text() == (run_dir / "test_predictions.csv").read_text()

        def strip(h: list[dict[str, Any]]) -> str:
            def clean(o: Any) -> Any:
                if isinstance(o, dict):
                    return {k: clean(v) for k, v in o.items() if not (k.endswith("_s") or k.endswith("_s_cum") or k in ("samples_per_s", "save_s"))}
                if isinstance(o, list):
                    return [clean(v) for v in o]
                return o
            return dumps(clean(h))
        check("Ctrl+C (epoch 2 도중) 뒤 이어 가기 = 연속 실행 (best·last 모델 비트 일치 · epoch 기록·진단 · test 예측)",
              stopped and st_i.get("epochs_done") == 1 and same_models and same_test and strip(exB.st["history"]) == strip(hist),
              f"멈춘 뒤 저장 경계 epoch {st_i.get('epochs_done')}")
    finally:
        gc_collect()
        with contextlib.suppress(OSError):
            shutil.rmtree(tmp)
    n_ok = sum(1 for _n, ok, _d in results if ok)
    say(f"\n  자체 검사 {n_ok}/{len(results)} 통과")
    return 0 if n_ok == len(results) else 1


def gc_collect() -> None:
    import gc                                                               # noqa: PLC0415
    gc.collect()


if __name__ == "__main__":
    sys.exit(main())
