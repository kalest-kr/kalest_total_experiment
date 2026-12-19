#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fc_v27_sign_only_vs_v26_bp.py (버전 27.0.0)

MNIST 단순 완전연결망 (784 → ReLU 128 → ReLU 64 → ReLU 32 → 출력 10 → softmax, 편향 없음) 에서
역방향 오차 전달 규칙만 바꾼 세 방식을 같은 조건으로 10 에포크씩 학습해 분류 정확도와 실제 학습 시간을 비교한다.
  A  V27_SIGN_ONLY  양수 가중치에는 P 만, 음수 가중치에는 N 만 통과   P_prev = (P·W⁺)⊙M,          N_prev = (N·W⁻)⊙M
  B  V26_PN_GEMM    기존 V26 PN_gemm — 음수 가중치에서 P·N 교환      P_prev = (P·W⁺ + N·W⁻)⊙M,  N_prev = (N·W⁺ + P·W⁻)⊙M
  C  BP_BLAS        기존 V26 BP_blas — 부호 있는 D 한 채널            D_prev = (D·W)⊙M
  W⁺ = max(W, 0), W⁻ = max(−W, 0) (음수 가중치의 양의 크기), M = (H_prev > 0). 전달은 l = 4, 3, 2 에만 (W1 은 갱신만, 픽셀로 보내지 않음).
  층마다 l = 4 → 1 순서로 ① 갱신 전 W_l 로 이전 층 신호를 먼저 완성하고 ② 그 뒤에 W_l += (η_l / b)·(U_lᵀ·H_(l−1)) 를
  SciPy BLAS dgemm 으로 Wᵀ 에 제자리 누적한다 (A·B: U = P − N, C: U = D). 전체 기울기 행렬은 따로 저장하지 않는다.

[필요] Python 3.9 이상 · NumPy · SciPy · Numba. 어떤 패키지도 자동으로 설치하지 않는다 (없으면 현재 인터프리터용 설치 명령을 안내하고 끝낸다).
[실행] PyCharm 에서 인자 없이 Run → 메뉴 1 (또는 Enter). 그 뒤에는 묻지 않고 데이터 확인 → 수식 검산 → 워밍업 → 속도 측정 →
       세 방식 본 학습 → 검증으로 모델 선택 → 최종 테스트 → 결과 저장·ZIP 까지 진행한다. 0 은 즉시 종료.
[MNIST] 읽기만 한다 (내려받지 않는다). 공식 IDX gzip 네 파일이 모두 있는 첫 폴더를 쓴다:
       .py 옆 mnist_cach\\MNIST\\raw → C:\\Users\\ginok\\PyCharmMiscProject\\mnist_cach\\MNIST\\raw → .py 가 있는 폴더.
       찾지 못하면 확인한 경로와 필요한 파일명을 안내하고 끝낸다. 임의 자료로 대신 학습하지 않는다.
[결과] .py 옆 runs_v27\\run_YYYYMMDD_HHMMSS_ffffff\\ (summary_ko.txt · results.json · history.csv · benchmark.csv · signals.csv ·
       test_predictions.csv · 실행한 .py 사본) 와 그 옆 같은 이름의 ZIP. 기존 결과를 덮어쓰지 않는다.
[검산 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것]
  한 것 (개발 환경: Linux · Python 3.13 · NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1 · 단일 스레드):
  · 문법 검사 (Python 3.9 문법 기준 포함) · 정의되지 않은 이름 검사 · Python 3.11·3.12·3.13 에서 패키지가 없을 때의 안내 (설치하지 않고 종료 코드 2).
  · 공식 MNIST 와 같은 형식 (IDX gzip · 학습 60,000 · 테스트 10,000) 의 합성 자료 (MNIST 가 아닌 인공 영상) 로 기본 설정 그대로 (10 에포크 · 속도 측정 300 배치 × 12 라운드)
    전체 흐름을 실행했다: 검산 66/66 통과 · B 와 C 의 매 에포크 검증 예측과 테스트 예측이 완전히 같음 · 결과 파일과 ZIP 생성.
    그 자료에서 A 는 에포크 1 뒤 검증 CE 약 325 로 커졌고 에포크 2 · 배치 63 에서 CE 가 NaN 이 되어 멈췄다 (B·C 는 끝까지 학습, 결과 보존).
    같은 규칙을 NumPy 만으로 따로 짠 독립 구현도 에포크 2 · 배치 61 에서 발산해, 프로그램 오류가 아니라 규칙 A 자체의 성질로 보인다.
    합성 자료의 숫자는 실제 MNIST 결과를 뜻하지 않는다.
  · 변이 시험 20 종 — 일부러 틀리게 고친 사본 (A 채널 뒤바꿈 · P−N 으로 상쇄한 뒤 재분해 · A 마스크 누락 · 갱신 뒤 전달 · /b 누락 · 복사본 갱신 ·
    B 교환 누락 · C 의 갱신 뒤 전달 · U = P · dgemm 누적 대신 덮어쓰기 · 기준 구현 자체 손상 · 순전파 ReLU 누락 · D4 부호 반전 · 전달 중 W 덮어쓰기 ·
    본 학습만 다른 전달 함수 · 워밍업이 초기 W 변경 · 세 모델 배열 공유 · C 마스크 누락 · 마스크 ≥ 0 · η 층 뒤바뀜) 을 모두 학습 전 검산
    (또는 컴파일 결과 확인·본 학습 첫 갱신 검산·무결성 검사) 이 잡아 학습하지 않고 멈췄다.
  · 오류 경로: MNIST 없음 (확인한 경로·파일명 안내 · 결과 폴더 안 만듦) · IDX 손상 4 종 (magic · 잘림 · 레이블 10 · 개수) · 메뉴 0 / 잘못된 입력 /
    입력 끝 / Enter · 본 학습 중 Ctrl+C (끝낸 범위와 부분 기록 저장 · ZIP 생성).
  하지 못한 것:
  · 실제 MNIST 로 실행하지 않았다 (이 환경에서 내려받지 않았다). 요청서의 첫 배치 참고값 (CE · A 의 P3·N3 합) 과의 일치는 실제 MNIST 에서만 확인된다.
  · Windows·PyCharm 에서 실행하지 않았다. 실제 정확도와 시간은 사용자 컴퓨터의 실행 결과로만 판단한다.
"""
from __future__ import annotations

# ======================================================================
# 실험 설정 (요청서 2 절)
# ======================================================================
DIMS = (784, 128, 64, 32, 10)
ETA = (0.001, 0.001, 0.001, 0.01)
SEED = 20251011
BATCH = 16
EVAL_BATCH = 256
EPOCHS = 10
WARMUP_BATCHES = 24
BENCH_BATCHES = 300
BENCH_ROUNDS = 12

import os

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS")
for _key in THREAD_ENV:                       # NumPy·SciPy·Numba 를 불러오기 전에 단일 스레드로 고정한다
    os.environ[_key] = "1"

import contextlib
import csv
import datetime as _dt
import gzip
import hashlib
import io
import json
import math
import operator
import platform
import shutil
import statistics
import struct
import sys
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

_IMPORT_ERRORS: dict[str, str] = {}           # main() 에서 현재 인터프리터에 맞는 설치 명령을 안내한다 (자동 설치하지 않는다)
try:
    import numpy as np
except Exception as _exc:                     # noqa: BLE001
    np = None  # type: ignore[assignment]
    _IMPORT_ERRORS["numpy"] = f"{type(_exc).__name__}: {_exc}"
try:
    import scipy
    from scipy.linalg.blas import dgemm
except Exception as _exc:                     # noqa: BLE001
    scipy = None  # type: ignore[assignment]
    dgemm = None  # type: ignore[assignment]
    _IMPORT_ERRORS["scipy"] = f"{type(_exc).__name__}: {_exc}"
try:
    import numba
    from numba import njit
except Exception as _exc:                     # noqa: BLE001
    numba = None  # type: ignore[assignment]
    njit = None  # type: ignore[assignment]
    _IMPORT_ERRORS["numba"] = f"{type(_exc).__name__}: {_exc}"

VERSION = "27.0.0"
PROGRAM = "fc_v27_sign_only_vs_v26_bp"
MATS = ("W1", "W2", "W3", "W4")               # W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32]
METHODS = ("A", "B", "C")
NAMES = {"A": "V27_SIGN_ONLY", "B": "V26_PN_GEMM", "C": "BP_BLAS"}
RULES = {"A": "P_prev = (P·W⁺)⊙M, N_prev = (N·W⁻)⊙M — 양수 가중치는 P 만, 음수 가중치는 N 만 통과 (교환·상쇄 없음)",
         "B": "P_prev = (P·W⁺ + N·W⁻)⊙M, N_prev = (N·W⁺ + P·W⁻)⊙M — 음수 가중치에서 P·N 교환 (부록 pn_four)",
         "C": "D_prev = (D·W)⊙M — 부호 있는 D 한 채널 (부록 bp_blas)"}
BENCH_ORDERS = ("ABC", "BCA", "CAB", "ACB", "CBA", "BAC")    # 12 라운드 = 여섯 순서 × 2 순환
EPOCH_ORDERS = ("ABC", "BCA", "CAB")                          # 본 학습 에포크별 실행 순서 순환
N_TRAIN_ALL, N_TEST, N_VAL = 60000, 10000, 10000
TOL = 1e-12                                   # 검산 허용 오차 (최대 절대 차)
REF_RTOL, REF_ATOL = 1e-9, 1e-12              # 첫 배치 참고값 대조 (환경별 미세 차이 허용 · 불일치는 경고)
DIAG_N = 256                                  # 진단용 고정 검증 표본 수 (검증 세트 앞 256 장)
DEFAULT_IDX_DIR = r"C:\Users\ginok\PyCharmMiscProject\mnist_cach\MNIST\raw"
IDX_NAMES = {"x_train": "train-images-idx3-ubyte.gz", "y_train": "train-labels-idx1-ubyte.gz",
             "x_test": "t10k-images-idx3-ubyte.gz", "y_test": "t10k-labels-idx1-ubyte.gz"}
# 공식 MNIST 의 클래스별 수 — 첫 배치 참고값을 대조할 자료인지 정할 때만 쓴다
MNIST_TRAIN_COUNTS = (5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949)
MNIST_TEST_COUNTS = (980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009)
# 요청서 5 절 ③ 의 첫 배치 참고값 — 실제 계산값과 함께 기록만 한다 (계산 결과로 대입하지 않는다 · 합격 기준 아님)
FIRST_BATCH_REF = (("ce", "갱신 전 평균 CE", 2.30258028901294),
                   ("A_P3_sum", "A 의 H3 마스크 적용 후 전체 P3 합", 0.157420614275014),
                   ("A_N3_sum", "A 의 H3 마스크 적용 후 전체 N3 합", 0.154099798545424))
# 한 배치당 논리적 밀집 행렬곱 횟수 (요청서 6 절) — 이 횟수로 실행 시간이나 실제 연산량을 추정하지 않는다
MATMUL_COUNTS = {"A": {"forward": 4, "update": 4, "transfer": 6, "total": 14},
                 "B": {"forward": 4, "update": 4, "transfer": 12, "total": 20},
                 "C": {"forward": 4, "update": 4, "transfer": 3, "total": 11}}


# ======================================================================
# 공통 도구
# ======================================================================
class V27Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류."""


class DataError(V27Error):
    """MNIST 파일을 찾지 못했거나 형식이 맞지 않는다."""


class CheckFailed(V27Error):
    """검산·무결성 실패 — 실패 항목을 저장하고 학습하지 않거나 (학습 중이면) 멈춘다. status 는 결과에 남길 상태 문구."""

    def __init__(self, msg: str, status: str = "미완료 — 학습 전 검산 실패 (본 학습 안 함)") -> None:
        super().__init__(msg)
        self.status = status


class NonFinite(V27Error):
    """학습·평가 중 유한하지 않은 값 — 방식·에포크·배치·원인을 기록한다."""

    def __init__(self, method: str, epoch: Any, batch: Any, cause: str) -> None:
        super().__init__(f"{method} {NAMES.get(method, '')} · 에포크 {epoch} · 배치 {batch}: {cause}")
        self.record = {"method": method, "name": NAMES.get(method), "epoch": epoch, "batch": batch, "cause": cause, "kind": "수치 발산"}


def say(msg: str = "") -> None:
    print(msg, flush=True)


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


def script_path() -> Path | None:
    try:
        return Path(__file__).resolve()
    except NameError:
        return None


def script_dir() -> Path:
    p = script_path()
    return p.parent if p is not None else Path.cwd()


def program_sha() -> str:
    p = script_path()
    try:
        return sha256_file(p) if p is not None else "unknown"
    except OSError:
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
    if isinstance(o, float) and not math.isfinite(o):     # JSON 에 없는 값은 지우지 않고 문자열로 남긴다 (결측은 None = null)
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
    """utf-8-sig CSV (Excel 에서 한글이 깨지지 않게). None 은 빈 칸 (결측)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(list(header))
    for r in rows:
        w.writerow(["" if v is None else v for v in jsonable(list(r))])
    write_bytes(path, buf.getvalue().encode("utf-8-sig"))


def fmt_pct(x: Any, nd: int = 2) -> str:
    return "-" if x is None else f"{100.0 * float(x):.{nd}f}%"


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


def fmt_f(x: Any, nd: int = 4) -> str:
    return "-" if x is None else f"{float(x):.{nd}f}"


def fmt_s(sec: Any) -> str:
    if sec is None:
        return "-"
    sec = float(sec)
    if sec < 120:
        return f"{sec:.1f}초"
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}시간 {m}분 {s}초" if h else f"{m}분 {s}초"


def fmt_saving(x: Any) -> str:
    """시간 절감률 — 음수면 시간이 증가했다고 표시한다."""
    if x is None:
        return "-"
    x = float(x)
    if x > 0:
        return f"{x:+.1f}% (감소)"
    if x < 0:
        return f"{x:+.1f}% (시간 증가)"
    return "0.0% (같음)"


def fmt_speed(x: Any) -> str:
    return "-" if x is None else f"{float(x):.3f}배"


def fmt_pp(x: Any) -> str:
    if x is None:
        return "-"
    x = float(x)
    return "0.00 %p" if x == 0.0 else f"{x:+.2f} %p"


def label(m: str) -> str:
    return f"{m} {NAMES[m]}"


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    """고정폭 표 (한글·전각 문자는 2 칸으로 센다)."""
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


def blas_info(mod: Any) -> Any:
    """NumPy·SciPy 의 빌드 BLAS 정보 (dict) — 없으면 출력 문자열 일부."""
    try:
        cfg = mod.show_config(mode="dicts")
        deps = (cfg or {}).get("Build Dependencies", {})
        return {"blas": deps.get("blas"), "lapack": deps.get("lapack")}
    except Exception:                                                       # noqa: BLE001
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with contextlib.suppress(Exception):
                mod.show_config()
        return {"text": buf.getvalue()[:3000]}


def env_record() -> dict[str, Any]:
    return {"python": sys.version.split()[0], "implementation": platform.python_implementation(), "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "numpy": np.__version__, "scipy": scipy.__version__, "numba": numba.__version__,
            "thread_env": {k: os.environ.get(k) for k in THREAD_ENV}, "numpy_build": blas_info(np), "scipy_build": blas_info(scipy),
            "note": "순전파·전달 행렬곱은 NumPy (@), 가중치 갱신과 B 의 교환 전달 누적은 SciPy BLAS dgemm. 세 방식이 같은 연산에는 같은 함수를 쓴다."}


# ======================================================================
# MNIST 원본 읽기 (읽기 전용 · 내려받지 않는다)
# ======================================================================
def idx_dir_candidates() -> list[Path]:
    here = script_dir()
    return [here / "mnist_cach" / "MNIST" / "raw", Path(DEFAULT_IDX_DIR), here]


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
    """IDX gzip 을 gzip·struct 로 읽고 magic number · 표본 수 · 28×28 · 본문 길이 · 레이블 범위를 검증한다 (원본 순서 그대로)."""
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
        if n != n_expect:
            raise DataError(f"{path.name}: 영상 수 {n:,} — 공식 MNIST 는 {n_expect:,} 장이다.")
        if (rows, cols) != (28, 28):
            raise DataError(f"{path.name}: 영상 크기 {rows}×{cols} — 28×28 이어야 한다.")
        body = raw[16:]
        if len(body) != n * rows * cols:
            raise DataError(f"{path.name}: 본문 {len(body):,} 바이트 — {n:,}×28×28 = {n * rows * cols:,} 바이트여야 한다 (파일이 잘렸을 수 있다).")
        return np.frombuffer(body, dtype=np.uint8).reshape(n, rows * cols)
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
    lab = np.frombuffer(body, dtype=np.uint8)
    if int(lab.max()) > 9:
        raise DataError(f"{path.name}: 레이블 최댓값 {int(lab.max())} — 0~9 이어야 한다.")
    return lab


def locate_mnist() -> tuple[dict[str, Path] | None, list[str]]:
    tried: list[str] = []
    for d in idx_dir_candidates():
        files, missing = idx_files_in(d)
        if files:
            return files, tried
        tried.append(f"{d} — " + ("네 파일 모두 없음" if len(missing) == len(IDX_NAMES) else f"{len(missing)} 개 없음 ({', '.join(missing)})"))
    return None, tried


def load_mnist(files: dict[str, Path]) -> dict[str, Any]:
    """X [60000,784] · T [10000,784] float64 (255 로 한 번만 나눔) · y, t int64 (원본 순서)."""
    u8 = {"x_train": read_idx(files["x_train"], "images", N_TRAIN_ALL), "y_train": read_idx(files["y_train"], "labels", N_TRAIN_ALL),
          "x_test": read_idx(files["x_test"], "images", N_TEST), "y_test": read_idx(files["y_test"], "labels", N_TEST)}
    checks = []

    def ok(cid: str, name: str, detail: str) -> None:
        checks.append({"id": cid, "group": "입력", "condition": "공통", "layer": "-", "name": name, "status": "통과", "detail": detail})

    ok("data.idx_header", "IDX 머리 (magic 2051·2049) · 표본 수 · 28×28 · 본문 길이",
       f"train {u8['x_train'].shape[0]:,} · test {u8['x_test'].shape[0]:,} · 영상당 {u8['x_train'].shape[1]} 픽셀")
    ok("data.label_range", "레이블 0~9", f"train {int(u8['y_train'].min())}~{int(u8['y_train'].max())} · test {int(u8['y_test'].min())}~{int(u8['y_test'].max())}")
    X = u8["x_train"].astype(np.float64)
    X /= 255.0
    T = u8["x_test"].astype(np.float64)
    T /= 255.0
    y = u8["y_train"].astype(np.int64)
    t = u8["y_test"].astype(np.int64)
    ok("data.float", "float64 [60000,784] · [10000,784] · 255 로 한 번 나눔 · 레이블 int64",
       f"X {X.shape} {X.dtype} 범위 {X.min():.1f}~{X.max():.1f} · T {T.shape} · y {y.dtype} · t {t.dtype}")
    train_counts = tuple(int(v) for v in np.bincount(y, minlength=10))
    test_counts = tuple(int(v) for v in np.bincount(t, minlength=10))
    std = train_counts == MNIST_TRAIN_COUNTS and test_counts == MNIST_TEST_COUNTS
    folder = Path(files["x_train"]).parent.resolve()
    return {"X": X, "y": y, "T": T, "t": t, "checks": checks, "standard": std,
            "standard_reason": "train·test 클래스별 수가 공식 MNIST 와 같다" if std else "클래스별 수가 공식 MNIST 와 다르다 (첫 배치 참고값 대조는 적용하지 않는다)",
            "train_counts": list(train_counts), "test_counts": list(test_counts),
            "source": {"folder": str(folder), "files": {k: {"path": str(Path(p).resolve()), "bytes": Path(p).stat().st_size, "sha256": sha256_file(p)}
                                                         for k, p in files.items()}}}


# ======================================================================
# 분할 · 순서 · 초기값 (V26 과 같은 규칙 — 요청서 2 절·부록)
# ======================================================================
def make_split(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = np.bincount(y, minlength=10).astype(float) * 10000 / 60000
    n = np.floor(q).astype(int)
    while n.sum() < 10000:
        n[np.argmax(q - n)] += 1
    rng = np.random.default_rng([SEED, 107])
    val = np.zeros(60000, dtype=bool)
    for k in range(10):
        val[rng.permutation(np.flatnonzero(y == k))[:n[k]]] = True
    train_idx = np.flatnonzero(~val)
    return train_idx, val, n


def order(train: np.ndarray, e: int) -> np.ndarray:
    return train[np.random.default_rng([SEED, 1010, e, 11]).permutation(len(train))]


def init() -> list[np.ndarray]:
    weights = []
    for l in range(3):
        a, b = DIMS[l:l + 2]
        W = np.empty((b, a))
        for j in range(b):
            r = np.random.default_rng([SEED, 19, l, j])
            bits = np.unpackbits(np.frombuffer(r.bytes((a + 7) // 8), dtype=np.uint8), count=a)
            W[j] = (2 * bits.astype(float) - 1) / np.sqrt(a)
        weights.append(W)
    weights.append(np.random.default_rng([SEED, 9090, 32]).standard_normal((10, 32)) * (.01 / np.sqrt(32)))
    return weights


def clone(weights: Sequence[np.ndarray]) -> list[np.ndarray]:
    return [w.copy() for w in weights]


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) if np.asarray(a).size else 0.0


def weights_finite(ws: Sequence[np.ndarray]) -> str | None:
    for m, w in zip(MATS, ws):
        if not np.isfinite(w).all():
            return m
    return None


# ======================================================================
# 핵심 계산 — 순전파·손실·제자리 갱신은 세 방식 공통, 역방향 전달 규칙만 다르다 (부록 함수)
# ======================================================================
def fwd(ws: Sequence[np.ndarray], x: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """H0 = X, H_l = max(H_(l−1) @ W_l.T, 0) (l = 1, 2, 3), logits = H3 @ W4.T."""
    h = [x]
    for w in ws[:3]:
        h.append(np.maximum(h[-1] @ w.T, 0.))
    return h, h[-1] @ ws[3].T


def loss(logits: np.ndarray, y: np.ndarray) -> tuple[Any, np.ndarray]:
    """안정된 softmax · 평균 교차엔트로피 · D4 = onehot(y) − prob (음의 기울기 방향이라 갱신 부호는 +)."""
    t = logits - logits.max(axis=1, keepdims=True)
    u = np.exp(t)
    s = u.sum(axis=1, keepdims=True)
    p = u / s
    ids = np.arange(len(y))
    ce = np.mean(np.log(s[:, 0]) - t[ids, y])
    one = np.zeros_like(p)
    one[ids, y] = 1.
    return ce, one - p


if njit is not None:
    @njit(fastmath=False, parallel=False)
    def relu_mask(d, h):                                                    # pragma: no cover — Numba 가 컴파일한다
        for k in range(h.shape[0]):
            for i in range(h.shape[1]):
                d[k, i] *= (h[k, i] > 0.)
else:
    def relu_mask(d, h):                                                    # type: ignore[misc]
        raise V27Error("Numba 가 없어 relu_mask 를 쓸 수 없다")


def accumulate(c: np.ndarray, a: np.ndarray, b: np.ndarray, scale: float = 1., trans_b: int = 0) -> None:
    # Inputs are F-contiguous views. C must share its storage with the target.
    out = dgemm(scale, a, b, beta=1., c=c, trans_b=trans_b, overwrite_c=1)
    if out is not c and not np.shares_memory(c, out):
        raise RuntimeError("BLAS did not accumulate in place")


def update(w: np.ndarray, h: np.ndarray, delta: np.ndarray, eta: float) -> None:
    # W.T += (eta / b) * H.T @ delta
    accumulate(w.T, h.T, delta.T, eta / len(delta), 1)


def pn_four(w: np.ndarray, h: np.ndarray, p: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B (V26 PN_gemm): P_prev = (P·W⁺ + N·W⁻)⊙M, N_prev = (N·W⁺ + P·W⁻)⊙M — W⁺·W⁻ 는 같은 임시 버퍼를 차례로 쓴다 (W 원본 보존)."""
    pos = np.maximum(w, 0.)
    pp = p @ pos
    nn = n @ pos
    np.negative(w, out=pos)
    np.maximum(pos, 0., out=pos)
    accumulate(pp.T, pos.T, n.T)
    accumulate(nn.T, pos.T, p.T)
    relu_mask(pp, h)
    relu_mask(nn, h)
    return pp, nn


def pn_two(w: np.ndarray, h: np.ndarray, p: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A (V27 부호별 전용 전달): P_prev = (P·W⁺)⊙M, N_prev = (N·W⁻)⊙M — 교환·상쇄 없이 두 채널을 따로 합산 (W 원본 보존)."""
    part = np.maximum(w, 0.)
    pp = p @ part
    np.negative(w, out=part)
    np.maximum(part, 0., out=part)
    nn = n @ part
    relu_mask(pp, h)
    relu_mask(nn, h)
    return pp, nn


def bp_transfer(w: np.ndarray, h: np.ndarray, d: np.ndarray) -> np.ndarray:
    """C 의 층간 전달 D_prev = (D·W)⊙M (부록 bp_blas 의 두 줄 — 검산이 같은 함수를 부르도록 분리)."""
    prev = d @ w
    relu_mask(prev, h)
    return prev


def bp_blas(ws: Sequence[np.ndarray], hs: Sequence[np.ndarray], d: np.ndarray, cap: dict[int, Any] | None = None) -> None:
    """C (V26 BP_blas): l = 4 → 1 — l > 1 이면 갱신 전 W 로 D_prev 를 먼저 만든 뒤 W_l += (η/b)·Dᵀ·H 를 제자리 누적."""
    for l in (3, 2, 1, 0):
        w, h = ws[l], hs[l]
        if l:
            prev = bp_transfer(w, h, d)
            if cap is not None:
                cap[l] = prev.copy()
        update(w, h, d, ETA[l])
        if l:
            d = prev


def pn_backward(ws: Sequence[np.ndarray], hs: Sequence[np.ndarray], d: np.ndarray, transfer: Callable[..., tuple[np.ndarray, np.ndarray]],
                cap: dict[int, Any] | None = None) -> None:
    """A·B 공통 외부 역방향: P4 = max(D4, 0), N4 = max(−D4, 0) → l = 4 → 1 마다
    ① l > 1 이면 갱신 전 W_l 로 P_prev·N_prev 를 먼저 완성 (transfer = pn_two 또는 pn_four)
    ② 수명이 끝난 P 버퍼에 U = P − N 을 만들고 (np.subtract(p, n, out=p)) W_l += (η/b)·Uᵀ·H_(l−1) 를 제자리 누적."""
    p = np.maximum(d, 0.)
    n = np.maximum(-d, 0.)
    for l in (3, 2, 1, 0):
        w, h = ws[l], hs[l]
        if l:
            pp, nn = transfer(w, h, p, n)
            if cap is not None:
                cap[l] = (pp.copy(), nn.copy())
        np.subtract(p, n, out=p)
        update(w, h, p, ETA[l])
        if l:
            p, n = pp, nn


def backward_A(ws: Sequence[np.ndarray], hs: Sequence[np.ndarray], d: np.ndarray) -> None:
    pn_backward(ws, hs, d, pn_two)


def backward_B(ws: Sequence[np.ndarray], hs: Sequence[np.ndarray], d: np.ndarray) -> None:
    pn_backward(ws, hs, d, pn_four)


def backward_C(ws: Sequence[np.ndarray], hs: Sequence[np.ndarray], d: np.ndarray) -> None:
    bp_blas(ws, hs, d)


BACKWARD: dict[str, Callable[..., None]] = {"A": backward_A, "B": backward_B, "C": backward_C}
TRANSFER: dict[str, Callable[..., tuple[np.ndarray, np.ndarray]]] = {"A": pn_two, "B": pn_four}


def train_step(ws: Sequence[np.ndarray], x: np.ndarray, y: np.ndarray, backward: Callable[..., None]) -> tuple[float, int, int]:
    """배치 입력을 준비한 뒤 t0 → 순전파·손실·D4 → t1 → (P4·N4 분리·부호 분해·마스크·임시 버퍼·P − N·실제 갱신 포함) W1 갱신 직후 t2.
    반환: (평균 CE, t1 − t0, t2 − t1) — 순수 학습 = (t1 − t0) + (t2 − t1) = t2 − t0."""
    clock = time.perf_counter_ns
    t0 = clock()
    hs, logits = fwd(ws, x)
    ce, d4 = loss(logits, y)
    t1 = clock()
    backward(ws, hs, d4)
    t2 = clock()
    return float(ce), t1 - t0, t2 - t1


def evaluate(ws: Sequence[np.ndarray], X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """갱신 없이 EVAL_BATCH 장씩 순전파: 정확도 · 평균 CE · 예측."""
    n = int(len(y))
    pred = np.empty(n, dtype=np.int64)
    ce_sum = 0.0
    for s in range(0, n, EVAL_BATCH):
        _, logits = fwd(ws, X[s:s + EVAL_BATCH])
        yy = y[s:s + EVAL_BATCH]
        t = logits - logits.max(axis=1, keepdims=True)
        lse = np.log(np.exp(t).sum(axis=1))
        ce_sum += float(np.sum(lse - t[np.arange(len(yy)), yy]))
        pred[s:s + EVAL_BATCH] = logits.argmax(axis=1)
    correct = pred == y
    return {"accuracy": float(correct.mean()), "ce": ce_sum / n, "n_correct": int(correct.sum()), "n": n, "pred": pred, "correct": correct}


def signal_stats(ws: Sequence[np.ndarray], x: np.ndarray, y: np.ndarray, transfer: Callable[..., tuple[np.ndarray, np.ndarray]]) -> dict[int, dict[str, Any]]:
    """진단 (갱신 없음): 같은 표본으로 순전파 → D4 → P4·N4 → l = 4, 3, 2 의 전달만 해서 H3·H2·H1 에 도착한 P·N 을 요약한다.
    P 평균 · N 평균 · |P − N| 평균 (층의 모든 표본×뉴런 칸) · 활성 비율 · 활성 칸 중 P = N = 0 인 비율 (활성 칸이 없으면 None = 결측)."""
    hs, logits = fwd(ws, x)
    _, d4 = loss(logits, y)
    p = np.maximum(d4, 0.)
    n = np.maximum(-d4, 0.)
    out: dict[int, dict[str, Any]] = {}
    for l in (3, 2, 1):
        pp, nn = transfer(ws[l], hs[l], p, n)
        act = hs[l] > 0.
        n_act = int(np.count_nonzero(act))
        zero = int(np.count_nonzero(act & (pp == 0.) & (nn == 0.)))
        out[l] = {"mean_P": float(pp.mean()), "mean_N": float(nn.mean()), "mean_abs_PmN": float(np.abs(pp - nn).mean()),
                  "active_fraction": n_act / act.size, "active_cells": n_act, "zero_PN_active_cells": zero,
                  "zero_PN_fraction_of_active": (zero / n_act) if n_act else None}
        p, n = pp, nn
    return out


# ======================================================================
# 학습 전 검산 (요청서 5 절) — 시간 측정 밖 · 임시 복사본으로만
# ======================================================================
def compare(cid: str, group: str, cond: str, layer: str, name: str, actual: Any, expected: Any, tol: float = TOL,
            small: bool = False, note: str = "") -> dict[str, Any]:
    """최대 절대 차 ≤ tol 이면 통과. small 이면 기대·실제 배열 전체를, 아니면 차이가 가장 큰 위치의 기대·실제 값과 합계를 남긴다."""
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    rec: dict[str, Any] = {"id": cid, "group": group, "condition": cond, "layer": layer, "name": name, "tol": tol}
    if note:
        rec["detail"] = note
    if a.shape != e.shape:
        rec.update(status="실패", max_abs_diff=None, expected_shape=list(e.shape), actual_shape=list(a.shape),
                   detail=f"모양이 다르다: 기대 {e.shape} · 실제 {a.shape}")
        return rec
    if a.size == 0:
        rec.update(status="통과", max_abs_diff=0.0)
        return rec
    d = np.abs(a - e)
    flat = int(np.argmax(np.where(np.isnan(d), np.inf, d)))               # NaN 은 가장 큰 차이로 본다
    pos = tuple(int(v) for v in np.unravel_index(flat, d.shape))
    md = float(d[pos]) if not math.isnan(float(d[pos])) else math.inf
    ok = bool(np.isfinite(a).all()) and md <= tol
    rec["max_abs_diff"] = md
    if small:
        rec["expected"] = e.tolist()
        rec["actual"] = a.tolist()
    else:
        rec.update(at=list(pos), expected_at=float(e[pos]), actual_at=float(a[pos]), expected_sum=float(e.sum()), actual_sum=float(a.sum()),
                   shape=list(a.shape))
    rec["status"] = "통과" if ok else "실패"
    return rec


def flag(cid: str, group: str, cond: str, layer: str, name: str, ok: bool, detail: str, warn: bool = False) -> dict[str, Any]:
    return {"id": cid, "group": group, "condition": cond, "layer": layer, "name": name,
            "status": "통과" if ok else ("경고" if warn else "실패"), "detail": detail}


def _no_sharing(outs: Sequence[np.ndarray], ins: Sequence[np.ndarray]) -> bool:
    if len(outs) == 2 and np.shares_memory(outs[0], outs[1]):
        return False
    return not any(np.shares_memory(o, i) for o in outs for i in ins)


def example_checks() -> list[dict[str, Any]]:
    """① 한 뉴런에서 여러 간선으로 전달 · ② 한 뉴런에 양쪽 신호가 동시에 도착 · 부호 전환 (모두 2 차원 float64, 학습과 같은 함수)."""
    out: list[dict[str, Any]] = []
    G1, G2, G3 = "예제 ① 한 뉴런 → 여러 간선", "예제 ② 양쪽 신호 동시 도착", "부호 전환 (매 배치 갱신 직전 부호)"
    # ① P=[[10]], N=[[7]], W=[[0.5,-0.5,0.3,-0.2,0]], H_prev=[[1,1,0,1,1]]
    P = np.array([[10.]], dtype=np.float64)
    N = np.array([[7.]], dtype=np.float64)
    W = np.array([[0.5, -0.5, 0.3, -0.2, 0.]], dtype=np.float64)
    H = np.array([[1., 1., 0., 1., 1.]], dtype=np.float64)
    exp1 = {"A": ([[5., 0., 0., 0., 0.]], [[0., 3.5, 0., 1.4, 0.]]),
            "B": ([[5., 3.5, 0., 1.4, 0.]], [[3.5, 5., 0., 2., 0.]])}
    for m in ("A", "B"):
        before = (W.copy(), P.copy(), N.copy(), H.copy())
        pp, nn = TRANSFER[m](W, H, P, N)
        out.append(compare(f"ex1.{m}.P_prev", G1, m, "이전 층", "P_prev", pp, exp1[m][0], small=True))
        out.append(compare(f"ex1.{m}.N_prev", G1, m, "이전 층", "N_prev", nn, exp1[m][1], small=True))
        kept = all(np.array_equal(x, y) for x, y in zip((W, P, N, H), before))
        out.append(flag(f"ex1.{m}.arrays", G1, m, "이전 층", "W·P·N·H 원본 보존 · P_prev·N_prev 는 별도 배열 (메모리 공유 없음)",
                        kept and _no_sharing((pp, nn), (W, P, N, H)), f"원본 보존 {kept} · 공유 없음 {_no_sharing((pp, nn), (W, P, N, H))}"))
    before = (W.copy(), H.copy())
    D = P - N
    dp = bp_transfer(W, H, D)
    out.append(compare("ex1.C.D_prev", G1, "C", "이전 층", "D_prev", dp, [[1.5, -1.5, 0., -0.6, 0.]], small=True))
    kept = np.array_equal(W, before[0]) and np.array_equal(H, before[1])
    out.append(flag("ex1.C.arrays", G1, "C", "이전 층", "W·H 원본 보존 · D_prev 는 별도 배열", kept and _no_sharing((dp,), (W, H, D)),
                    f"원본 보존 {kept} · 공유 없음 {_no_sharing((dp,), (W, H, D))}"))
    # ② P=[[2,0]], N=[[0,3]], W=[[0.5],[-0.25]], H_prev=[[1]]
    P = np.array([[2., 0.]], dtype=np.float64)
    N = np.array([[0., 3.]], dtype=np.float64)
    W = np.array([[0.5], [-0.25]], dtype=np.float64)
    H = np.array([[1.]], dtype=np.float64)
    pp, nn = pn_two(W, H, P, N)
    out.append(compare("ex2.A.P_prev", G2, "A", "이전 층", "P_prev", pp, [[1.]], small=True))
    out.append(compare("ex2.A.N_prev", G2, "A", "이전 층", "N_prev", nn, [[0.75]], small=True))
    early = bool(np.allclose(pp, [[0.25]], rtol=0, atol=TOL) and np.allclose(nn, [[0.]], rtol=0, atol=TOL))
    out.append(flag("ex2.A.no_early_cancel", G2, "A", "이전 층", "두 채널을 따로 합산 (조기 상쇄 결과 [[0.25]], [[0]] 이 아님)", not early,
                    f"실제 P_prev {pp.tolist()} · N_prev {nn.tolist()}"))
    pb, nb = pn_four(W, H, P, N)                                            # 추가 확인 (요청서 수식에서 직접 계산한 값)
    out.append(compare("ex2.B.P_prev", G2, "B", "이전 층", "P_prev (추가: 수식으로 계산한 기대값)", pb, [[1.75]], small=True))
    out.append(compare("ex2.B.N_prev", G2, "B", "이전 층", "N_prev (추가: 수식으로 계산한 기대값)", nb, [[0.]], small=True))
    out.append(compare("ex2.C.D_prev", G2, "C", "이전 층", "D_prev (추가: 수식으로 계산한 기대값)", bp_transfer(W, H, P - N), [[1.75]], small=True))
    # 부호 전환: w = +1e-4 → 배치 1 (P=0, N=1) 은 N 차단 → 갱신 w += 0.001·(0 − 1)·1 = −9e-4 → 배치 2 (P=1, N=1) 은 P 차단, N·|w| 통과
    w = np.array([[1e-4]], dtype=np.float64)
    h = np.array([[1.]], dtype=np.float64)
    p1, n1 = np.array([[0.]]), np.array([[1.]])
    pp1, nn1 = pn_two(w, h, p1, n1)
    out.append(compare("sign.A.before", G3, "A", "1 간선", "배치 1 (w > 0): P_prev, N_prev = 0, 0 (N 차단)", np.hstack([pp1, nn1]), [[0., 0.]], small=True))
    u = p1.copy()
    np.subtract(u, n1, out=u)
    update(w, h, u, 0.001)
    out.append(compare("sign.A.update", G3, "A", "1 간선", "갱신 뒤 w = 1e-4 − 1e-3 = −9e-4 (부호 전환 · 갱신에는 부호 마스크 없음)", w, [[-9e-4]], small=True))
    pp2, nn2 = pn_two(w, h, np.array([[1.]]), np.array([[1.]]))
    out.append(compare("sign.A.after", G3, "A", "1 간선", "배치 2 (w < 0): P_prev, N_prev = 0, 9e-4 (P 차단 · N 통과)", np.hstack([pp2, nn2]), [[0., 9e-4]], small=True))
    return out


def _ref_sign_transfer(W: list, Hp: list, P: list, N: list, b: int) -> tuple[list, list]:
    """간선별 기준 전달: if w > 0: P_prev += P·w (N 차단) / elif w < 0: N_prev += N·|w| (P 차단) / w = 0: 전달 없음. 받는 뉴런이 활성일 때만."""
    J, I = len(W), len(W[0])
    Pp = [[0.0] * I for _ in range(b)]
    Np = [[0.0] * I for _ in range(b)]
    for j in range(J):
        Wj = W[j]
        for i in range(I):
            w = Wj[i]
            if w > 0.0:
                for k in range(b):
                    if Hp[k][i] > 0.0:
                        Pp[k][i] += P[k][j] * w
            elif w < 0.0:
                aw = -w
                for k in range(b):
                    if Hp[k][i] > 0.0:
                        Np[k][i] += N[k][j] * aw
    return Pp, Np


def sign_only_reference(W0: Sequence[np.ndarray], hs: Sequence[np.ndarray], d4: np.ndarray) -> dict[str, Any]:
    """A 의 독립 기준 구현 (검산 전용 · 본 학습에 쓰지 않음): 순수 Python 간선별 반복문 — BLAS·Numba·행렬곱을 쓰지 않는다.
    층마다 원본 W 로 전달한 뒤, 같은 원본 W 에서 간선마다 g = Σ_k (P − N)[k, j]·H[k, i] 를 합해 W + (η/b)·g 로 갱신한다.
    순서 검사용으로 '갱신 뒤 W 로 전달했다면' 의 신호도 함께 만든다."""
    b = int(d4.shape[0])
    H = [h.tolist() for h in hs]
    D = d4.tolist()
    P = [[x if x > 0.0 else 0.0 for x in row] for row in D]
    N = [[-x if x < 0.0 else 0.0 for x in row] for row in D]
    sig: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    wrong: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    newW: list[np.ndarray | None] = [None] * 4
    for l in (3, 2, 1, 0):
        W = W0[l].tolist()
        J, I = len(W), len(W[0])
        Hp = H[l]
        scale = ETA[l] / b
        Ucol = [[P[k][j] - N[k][j] for k in range(b)] for j in range(J)]
        Hcol = [[Hp[k][i] for k in range(b)] for i in range(I)]
        Wn = []
        for j in range(J):
            uj, row = Ucol[j], W[j]
            new_row = []
            for i in range(I):
                hi = Hcol[i]
                g = 0.0
                for k in range(b):
                    g += uj[k] * hi[k]
                new_row.append(row[i] + scale * g)
            Wn.append(new_row)
        newW[l] = np.array(Wn, dtype=np.float64)
        if l:
            Pp, Np = _ref_sign_transfer(W, Hp, P, N, b)
            sig[l] = (np.array(Pp, dtype=np.float64), np.array(Np, dtype=np.float64))
            Pw, Nw = _ref_sign_transfer(Wn, Hp, P, N, b)
            wrong[l] = (np.array(Pw, dtype=np.float64), np.array(Nw, dtype=np.float64))
            P, N = Pp, Np
    return {"sig": sig, "wrong": wrong, "W": newW}


def forward_reference(W0: Sequence[np.ndarray], xb: np.ndarray, yb: np.ndarray) -> tuple[list[list], list, list, float]:
    """순전파·손실의 독립 기준 (검산 전용): 순수 Python — 행렬곱·BLAS 없이 표본·뉴런마다 내적을 math.fsum 으로 정확히 합한다.
    반환: ([H1, H2, H3], logits, D4 = onehot − prob, 평균 CE)."""
    Ws = [w.tolist() for w in W0]
    prev = xb.tolist()
    H = []
    for l in range(3):
        prev = [[max(math.fsum(map(operator.mul, row, wj)), 0.0) for wj in Ws[l]] for row in prev]
        H.append(prev)
    logits = [[math.fsum(map(operator.mul, row, wj)) for wj in Ws[3]] for row in prev]
    D, terms = [], []
    for row, t in zip(logits, yb.tolist()):
        mx = max(row)
        ex = [math.exp(v - mx) for v in row]
        s = math.fsum(ex)
        terms.append(math.log(s) - (row[t] - mx))
        D.append([(1.0 if c == t else 0.0) - e / s for c, e in enumerate(ex)])
    return H, logits, D, math.fsum(terms) / len(terms)


def first_batch_check(W0: Sequence[np.ndarray], xb: np.ndarray, yb: np.ndarray, idx: np.ndarray, standard: bool
                      ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[np.ndarray]]]:
    """③ 실제 MNIST 첫 배치: 같은 초기 W·입력으로 세 방식을 한 단계씩 (복사본). A 는 간선별 기준 구현, B·C 는 서로 대조."""
    out: list[dict[str, Any]] = []
    G = "첫 배치 ③"
    w0_hash = sha256_array(*W0)
    hs, logits = fwd(W0, xb)
    ce, d4 = loss(logits, yb)
    t0 = time.perf_counter()
    fH, fz, fD, fce = forward_reference(W0, xb, yb)                         # 세 방식 공통인 순전파·손실도 독립 구현으로 확인
    fwd_s = time.perf_counter() - t0
    for l in (1, 2, 3):
        out.append(compare(f"fb.fwd.H{l}", G, "공통", f"H{l}", f"순전파 H{l} = 순수 Python 기준 (fsum 내적)", hs[l], fH[l - 1]))
    out.append(compare("fb.fwd.logits", G, "공통", "출력", "출력 logits = 순수 Python 기준", logits, fz))
    out.append(compare("fb.fwd.D4", G, "공통", "출력", "D4 = onehot − softmax = 순수 Python 기준", d4, fD))
    out.append(compare("fb.fwd.ce", G, "공통", "출력", "첫 배치 평균 CE = 순수 Python 기준", float(ce), fce))
    in_hash = sha256_array(*hs, d4)
    mains: dict[str, list[np.ndarray]] = {}
    caps: dict[str, dict[int, Any]] = {}
    for m in METHODS:
        ws = clone(W0)
        ids = [id(w) for w in ws]
        cap: dict[int, Any] = {}
        if m == "C":
            bp_blas(ws, hs, d4, cap=cap)
        else:
            pn_backward(ws, hs, d4, TRANSFER[m], cap=cap)
        same_obj = [id(w) for w in ws] == ids
        changed = [not np.array_equal(w, w0) for w, w0 in zip(ws, W0)]
        out.append(flag(f"fb.{m}.inplace", G, m, "W1~W4", "갱신이 같은 W 배열에 제자리로 누적됨 (새 배열로 바꾸지 않음) · 네 행렬 모두 바뀜",
                        same_obj and all(changed), f"같은 객체 {same_obj} · 바뀐 행렬 {sum(changed)}/4"))
        mains[m], caps[m] = ws, cap
    out.append(flag("fb.inputs_kept", G, "공통", "-", "세 역방향 뒤에도 H0~H3·D4 가 그대로 (입력 배열을 바꾸지 않음)", sha256_array(*hs, d4) == in_hash, ""))
    out.append(flag("fb.W0_kept", G, "공통", "-", "검산이 원래 초기 W 를 바꾸지 않음 (복사본 사용)", sha256_array(*W0) == w0_hash, ""))
    t0 = time.perf_counter()
    ref = sign_only_reference(W0, hs, d4)
    ref_s = time.perf_counter() - t0
    for l in (3, 2, 1):
        out.append(compare(f"fb.A.P{l}", G, "A", f"H{l}", f"P{l} = 간선별 기준 구현", caps["A"][l][0], ref["sig"][l][0]))
        out.append(compare(f"fb.A.N{l}", G, "A", f"H{l}", f"N{l} = 간선별 기준 구현", caps["A"][l][1], ref["sig"][l][1]))
    for l in (3, 2, 1, 0):
        out.append(compare(f"fb.A.{MATS[l]}", G, "A", MATS[l], f"갱신된 {MATS[l]} = 간선별 기준 구현", mains["A"][l], ref["W"][l]))
    order_info = {}
    for l in (3, 2, 1):
        right = max(max_abs(caps["A"][l][0], ref["sig"][l][0]), max_abs(caps["A"][l][1], ref["sig"][l][1]))
        wrong = max(max_abs(caps["A"][l][0], ref["wrong"][l][0]), max_abs(caps["A"][l][1], ref["wrong"][l][1]))
        order_info[f"H{l}"] = {"vs_original_W": right, "vs_updated_W": wrong}
        ok = right <= TOL and wrong > TOL
        rec = flag(f"fb.A.order{l}", G, "A", f"W{l + 1}→H{l}", f"전달 순서: 갱신 전 원본 W{l + 1} 로 전파한 뒤 갱신", ok,
                   f"원본 W 기준 최대 차 {fmt_g(right)} · 갱신 후 W 로 전파했다면 최대 차 {fmt_g(wrong)} (허용 {TOL:g})",
                   warn=right <= TOL and wrong <= TOL)
        rec.update(max_abs_diff=right, wrong_order_diff=wrong, tol=TOL)
        out.append(rec)
    for l in (3, 2, 1):
        pmn = caps["B"][l][0] - caps["B"][l][1]
        out.append(compare(f"fb.BC.PmN{l}", G, "B·C", f"H{l}", f"B 의 P{l} − N{l} = C 의 D{l}", pmn, caps["C"][l]))
    for l in (3, 2, 1, 0):
        out.append(compare(f"fb.BC.{MATS[l]}", G, "B·C", MATS[l], f"갱신된 {MATS[l]}: B = C", mains["B"][l], mains["C"][l]))
    for m in ("A", "B"):
        rec = compare(f"fb.W4.{m}C", G, f"{m}·C", "W4", f"첫 배치 W4 갱신: {m} = C (세 방식 같음)", mains[m][3], mains["C"][3])
        rec["detail"] = "비트 단위로 같음" if np.array_equal(mains[m][3], mains["C"][3]) else "비트 단위로는 다름 (허용 오차 안이면 통과)"
        out.append(rec)
    sums = {"ce": float(ce), "A_P3_sum": float(caps["A"][3][0].sum()), "A_N3_sum": float(caps["A"][3][1].sum())}
    refs = []
    for key, name, refv in FIRST_BATCH_REF:
        v = sums[key]
        ad = abs(v - refv)
        rd = ad / abs(refv) if refv else None
        if not standard:
            st = "적용 안 됨"
        else:
            st = "일치" if ad <= REF_ATOL + REF_RTOL * abs(refv) else "불일치 (경고)"
        refs.append({"key": key, "name": name, "reference": refv, "computed": v, "abs_diff": ad, "rel_diff": rd, "status": st})
    signals = {}
    for m in ("A", "B"):
        for l in (3, 2, 1):
            signals[f"{m}.H{l}"] = {"P_sum": float(caps[m][l][0].sum()), "N_sum": float(caps[m][l][1].sum()),
                                    "PmN_abs_sum": float(np.abs(caps[m][l][0] - caps[m][l][1]).sum())}
    for l in (3, 2, 1):
        signals[f"C.H{l}"] = {"D_sum": float(caps["C"][l].sum()), "D_abs_sum": float(np.abs(caps["C"][l]).sum())}
    record = {"batch_indices_first5": [int(v) for v in idx[:5]], "batch_n": int(len(idx)), "ce": float(ce),
              "correct": int(np.count_nonzero(logits.argmax(axis=1) == yb)), "references": refs,
              "reference_applicable": standard, "order_check": order_info, "signal_sums": signals, "reference_impl_seconds": ref_s,
              "forward_reference_seconds": fwd_s,
              "note": "같은 초기 W 의 복사본 세 개로 첫 실제 배치를 한 단계씩 계산했다. 검산 뒤 본 학습은 원래 초기값에서 다시 시작한다."}
    expect = {m: [w.copy() for w in mains[m]] for m in METHODS}
    return record, out, expect


# ======================================================================
# 실험 (데이터 확인 뒤: 분할·초기값 → 컴파일 → 검산 → 워밍업 → 속도 측정 → 본 학습 → 모델 선택 → 최종 테스트 → 저장)
# ======================================================================
def better(n_correct: int, ce: float, best: dict[str, Any] | None) -> bool:
    """검증 정확도가 높은 쪽 → 같으면 검증 CE 가 낮은 쪽 → 그래도 같으면 이른 에포크 (기존 유지)."""
    if best is None:
        return True
    if n_correct != best["val_correct"]:
        return n_correct > best["val_correct"]
    return ce < best["val_ce"]


def quartiles(vals: Sequence[float]) -> dict[str, Any]:
    if not vals:
        return {"median": None, "q1": None, "q3": None, "iqr": None, "n": 0}
    q1, med, q3 = (float(v) for v in np.percentile(np.asarray(vals, dtype=np.float64), [25, 50, 75]))
    return {"median": med, "q1": q1, "q3": q3, "iqr": q3 - q1, "n": len(vals), "min": float(min(vals)), "max": float(max(vals))}


class Experiment:

    def __init__(self, data: dict[str, Any], t_program_ns: int) -> None:
        self.data = data
        self.t_program_ns = t_program_ns
        self.started = now_text()
        self.status = "진행 중"
        self.status_detail = ""
        self.stage = "준비"
        self.where: dict[str, Any] | None = None
        self.partial_row: dict[str, Any] | None = None                      # Ctrl+C 로 멈춘 에포크의 부분 기록
        self.error: dict[str, Any] | None = None
        self.checks: dict[str, list[dict[str, Any]]] = {"input": list(data["checks"]), "split_init": [], "examples": [], "first_batch": [],
                                                       "integrity": [], "first_step": []}
        self.first_batch: dict[str, Any] | None = None
        self.first_expect: dict[str, list[np.ndarray]] | None = None
        self.compile: dict[str, Any] | None = None
        self.warmup: dict[str, Any] | None = None
        self.bench: dict[str, Any] | None = None
        self.bench_raw: list[list[Any]] = []
        self.history: list[dict[str, Any]] = []
        self.signals: list[dict[str, Any]] = []
        self.best: dict[str, dict[str, Any] | None] = {m: None for m in METHODS}
        self.failures: dict[str, dict[str, Any] | None] = {m: None for m in METHODS}
        self.test: dict[str, Any] | None = None
        self.env: dict[str, Any] = {}
        self.times = {"compile_s": 0.0, "checks_s": 0.0, "warmup_s": 0.0, "bench_s": 0.0, "train_loop_wall_s": 0.0, "val_eval_s": 0.0,
                      "diag_s": 0.0, "test_eval_s": 0.0, "save_s": 0.0}
        self.epochs_done = 0
        self.elapsed_s = 0.0
        self.saved_ok = False
        root = script_dir() / "runs_v27"
        root.mkdir(parents=True, exist_ok=True)
        base = "run_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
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
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):   # 발산은 유한성 검사로 직접 잡는다 (경고 출력 대신)
                self._pipeline()
            bad = [m for m in METHODS if self.failures[m]]
            self.status = "완료" if not bad else "완료 (일부 방식 발산·실패)"
            if bad:
                self.status_detail = " · ".join(f"{label(m)}: {self.failures[m]['kind']} (에포크 {self.failures[m]['epoch']} · 배치 {self.failures[m]['batch']})"
                                                for m in bad)
        except CheckFailed as exc:
            self.status = exc.status
            self.status_detail = str(exc)
            say(f"\n[검산 실패] {exc}")
        except KeyboardInterrupt:
            self.status = "미완료 — 사용자 중단 (Ctrl+C)"
            w = self.where or {}
            self.status_detail = f"단계 '{self.stage}'" + (f" · 방식 {label(w['method'])} · 에포크 {w.get('epoch')} · 배치 {w.get('batch')}" if w.get("method") else "")
            say(f"\n[중단] Ctrl+C — {self.status_detail}. 완료한 범위까지 저장한다 (최종 테스트는 하지 않는다).")
        except Exception as exc:                                            # noqa: BLE001 — 예상하지 못한 오류도 기록을 남긴다
            self.status = "미완료 — 오류"
            self.status_detail = f"{type(exc).__name__}: {exc} (단계 '{self.stage}')"
            self.error = {"kind": type(exc).__name__, "message": str(exc), "stage": self.stage, "where": self.where, "traceback": traceback.format_exc()}
            traceback.print_exc()
            say(f"\n[오류] {self.status_detail}")
        self._save_all()
        return 0 if self.status.startswith("완료") else 1                 # 한 방식의 발산은 실험 결과 (끝까지 진행했으면 0) · 미완료면 1

    def _pipeline(self) -> None:
        self._prepare()
        self._compile()
        self._run_checks()
        self._warmup()
        self._bench()
        self._train()
        self._final_test()

    # ---------------------------------------------------------------- 준비
    def _prepare(self) -> None:
        self.stage = "분할·초기값"
        d = self.data
        self.X, self.y, self.T, self.t = d["X"], d["y"], d["T"], d["t"]
        self.train_idx, self.val_mask, self.val_alloc = make_split(self.y)
        self.V, self.v = self.X[self.val_mask], self.y[self.val_mask]
        val_idx = np.flatnonzero(self.val_mask)
        sc = self.checks["split_init"]
        G = "분할·초기값"
        sc.append(flag("split.sizes", G, "공통", "-", "학습 50,000 · 검증 10,000 (층화 분할)", (len(self.train_idx), len(val_idx)) == (50000, 10000),
                       f"학습 {len(self.train_idx):,} · 검증 {len(val_idx):,} · 검증 숫자별 {self.val_alloc.tolist()}"))
        disjoint = int(np.intersect1d(self.train_idx, val_idx).size) == 0
        union = bool(np.array_equal(np.union1d(self.train_idx, val_idx), np.arange(N_TRAIN_ALL)))
        sc.append(flag("split.disjoint", G, "공통", "-", "학습·검증이 겹치지 않고 합치면 공식 훈련 60,000 전체", disjoint and union, f"겹침 없음 {disjoint} · 합집합 {union}"))
        counts_ok = np.bincount(self.v, minlength=10).tolist() == self.val_alloc.tolist()
        sc.append(flag("split.counts", G, "공통", "-", "검증 숫자별 수 = 배정 수", counts_ok, f"{np.bincount(self.v, minlength=10).tolist()}"))
        nb = -(-len(self.train_idx) // BATCH)
        sc.append(flag("split.batches", G, "공통", "-", "에포크당 3,125 배치", nb == 3125, f"{nb:,} 배치 (배치 {BATCH})"))
        self.n_batches = nb
        self.W0 = init()
        self.W0_hash = sha256_array(*self.W0)
        shapes = [list(w.shape) for w in self.W0]
        sc.append(flag("init.shapes", G, "공통", "W1~W4", "W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32]",
                       shapes == [[128, 784], [64, 128], [32, 64], [10, 32]] and all(w.dtype == np.float64 and w.flags.c_contiguous for w in self.W0),
                       f"{shapes} · float64 · C 연속"))
        self.diag_x, self.diag_y = self.V[:DIAG_N], self.v[:DIAG_N]
        self.env = env_record()

    def _compile(self) -> None:
        self.stage = "Numba 컴파일"
        t0 = time.perf_counter()
        a = np.ones((2, 3), dtype=np.float64)
        h = np.array([[1., 0., 2.], [0., 1., 0.]], dtype=np.float64)
        relu_mask(a, h)
        sec = time.perf_counter() - t0
        self.times["compile_s"] = sec
        ok = a.tolist() == [[1., 0., 1.], [0., 1., 0.]]
        sigs = [str(s) for s in getattr(relu_mask, "signatures", [])]
        self.compile = {"relu_mask_seconds": sec, "result_ok": ok, "signatures": sigs}
        say(f"\n[컴파일] Numba relu_mask {sec:.2f}초 (시간 측정 전에 끝냄) · 결과 {'정상' if ok else '이상'}")
        if not ok:
            raise CheckFailed(f"relu_mask 컴파일 결과가 이상하다: {a.tolist()}", "미완료 — Numba 컴파일 확인 실패 (본 학습 안 함)")

    # ---------------------------------------------------------------- 검산
    def _all_checks(self) -> list[dict[str, Any]]:
        return [c for g in ("input", "split_init", "examples", "first_batch", "integrity", "first_step") for c in self.checks[g]]

    def _run_checks(self) -> None:
        self.stage = "학습 전 검산"
        t0 = time.perf_counter()
        say("\n[검산] 학습 전 수식 검산 (시간 측정 밖 · 복사본)")
        self.checks["examples"] = example_checks()
        o1 = order(self.train_idx, 1)
        idx = o1[:BATCH]
        fb, fbc, self.first_expect = first_batch_check(self.W0, self.X[idx], self.y[idx], idx, self.data["standard"])
        self.first_batch = fb
        self.checks["first_batch"] = fbc
        self.checks["integrity"].append(flag("int.W0_after_checks", "무결성", "공통", "-", "검산 뒤 초기 W 해시 그대로", sha256_array(*self.W0) == self.W0_hash, ""))
        self.times["checks_s"] = time.perf_counter() - t0
        groups: dict[str, list[int]] = {}
        for c in self.checks["input"] + self.checks["split_init"] + self.checks["examples"] + self.checks["first_batch"] + self.checks["integrity"]:
            g = groups.setdefault(c["group"], [0, 0])
            g[0] += c["status"] == "통과"
            g[1] += 1
        say("  " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()) + f" · 검산 시간 {fmt_s(self.times['checks_s'])}"
            f" (그중 간선별 기준 구현 {fb['reference_impl_seconds']:.2f}초 · 순전파 기준 {fb['forward_reference_seconds']:.2f}초)")
        say(f"  첫 배치: 인덱스 앞 5 개 {fb['batch_indices_first5']} · 정답 {fb['correct']}/{fb['batch_n']}")
        for r in fb["references"]:
            say(f"  참고값 {r['name']}: 요청서 {r['reference']:.15g} · 계산 {r['computed']:.15g} · 차 {fmt_g(r['abs_diff'])} → {r['status']}")
        if not fb["reference_applicable"]:
            say(f"    ({self.data['standard_reason']})")
        oc = fb["order_check"]
        say("  A 전달 순서 (원본 W 기준 차 / 갱신 후 W 로 전파했다면의 차): " + " · ".join(f"{k} {fmt_g(v['vs_original_W'])} / {fmt_g(v['vs_updated_W'])}" for k, v in oc.items()))
        bc = [c for c in fbc if c["id"].startswith("fb.BC.")]
        say(f"  B·C 최대 차: P−N 대 D {fmt_g(max(c['max_abs_diff'] for c in bc if 'PmN' in c['id']))} · 갱신된 W {fmt_g(max(c['max_abs_diff'] for c in bc if 'PmN' not in c['id']))}"
            f" · W4 세 방식 " + ("비트 단위로 같음" if all(c["detail"] == "비트 단위로 같음" for c in fbc if c["id"].startswith("fb.W4.")) else "허용 오차 안"))
        for c in self._all_checks():
            if c["status"] == "경고":
                say(f"  경고: [{c['group']}] ({c['condition']} · {c['layer']}) {c['name']} — {c.get('detail', '')}")
        self._fail_if_any(self._all_checks(), "학습 전 검산")

    def _fail_if_any(self, group: list[dict[str, Any]], what: str) -> None:
        fails = [c for c in group if c["status"] == "실패"]
        if not fails:
            return
        lines = []
        for c in fails:
            if "expected" in c:
                val = f"기대 {c['expected']} · 실제 {c['actual']}"
            elif "expected_at" in c:
                val = f"위치 {tuple(c['at'])} 기대 {c['expected_at']!r} · 실제 {c['actual_at']!r} (합계 기대 {c['expected_sum']:.15g} · 실제 {c['actual_sum']:.15g})"
            else:
                val = c.get("detail", "")
            md = c.get("max_abs_diff")
            lines.append(f"    [{c['group']}] 조건 {c['condition']} · 층 {c['layer']} · {c['name']} — {val}"
                         + (f" · 최대 절대 차 {fmt_g(md)} (허용 {c['tol']:g})" if md is not None and "tol" in c else ""))
        raise CheckFailed(f"{what}: {len(fails)} 항목 실패 — 학습하지 않는다 (results.json 에 모두 저장):\n" + "\n".join(lines))

    # ---------------------------------------------------------------- 워밍업 · 속도 측정
    def _epoch1_batches(self, nb: int) -> list[tuple[np.ndarray, np.ndarray]]:
        o1 = order(self.train_idx, 1)
        nb = min(nb, -(-len(o1) // BATCH))
        return [(self.X[o1[i * BATCH:(i + 1) * BATCH]], self.y[o1[i * BATCH:(i + 1) * BATCH]]) for i in range(nb)]

    def _warmup(self) -> None:
        self.stage = "워밍업"
        t0 = time.perf_counter()
        self.bench_batches = self._epoch1_batches(max(WARMUP_BATCHES, BENCH_BATCHES))
        nonfinite = {}
        for m in METHODS:
            ws = clone(self.W0)
            for bi, (xb, yb) in enumerate(self.bench_batches[:WARMUP_BATCHES]):
                ce, _, _ = train_step(ws, xb, yb, BACKWARD[m])
                if not math.isfinite(ce) and m not in nonfinite:
                    nonfinite[m] = bi + 1
        kept = sha256_array(*self.W0) == self.W0_hash
        self.checks["integrity"].append(flag("int.W0_after_warmup", "무결성", "공통", "-", "워밍업 뒤 초기 W 해시 그대로 (복제본 사용)", kept, ""))
        self.times["warmup_s"] = time.perf_counter() - t0
        self.warmup = {"batches_per_method": min(WARMUP_BATCHES, len(self.bench_batches)), "methods": list(METHODS), "seconds": self.times["warmup_s"],
                       "nonfinite_at": nonfinite}
        say(f"\n[워밍업] 세 방식 각 {self.warmup['batches_per_method']} 배치 (첫 에포크 앞부분 · 복제본) · {self.times['warmup_s']:.2f}초"
            + (f" · 유한하지 않은 CE: {nonfinite}" if nonfinite else ""))
        if not kept:
            raise CheckFailed("워밍업 뒤 초기 W 해시가 바뀌었다 — 학습을 시작하지 않는다.", "미완료 — 무결성 검사 실패 (본 학습 안 함)")

    def _bench(self) -> None:
        """매 라운드 각 방식은 초기 W 복제본에서 첫 에포크의 같은 BENCH_BATCHES 배치를 연속 갱신한다 (가중치는 폐기)."""
        self.stage = "속도 측정"
        t0 = time.perf_counter()
        batches = self.bench_batches[:BENCH_BATCHES]
        nb = len(batches)
        rounds = []
        say(f"\n[속도 측정] 첫 에포크의 같은 {nb} 배치 × {BENCH_ROUNDS} 라운드 (순서 {' · '.join(BENCH_ORDERS)} 순환) · 라운드 평균 ms/배치 (순수 학습 / 역방향·갱신)")
        for r in range(BENCH_ROUNDS):
            seq = BENCH_ORDERS[r % len(BENCH_ORDERS)]
            rr: dict[str, Any] = {"round": r + 1, "order": seq, "methods": {}}
            for pos, m in enumerate(seq):
                self.stage = f"속도 측정 라운드 {r + 1} {label(m)}"
                ws = clone(self.W0)
                bw = BACKWARD[m]
                f_ns: list[int] = []
                b_ns: list[int] = []
                bad = None
                for bi, (xb, yb) in enumerate(batches):
                    ce, f, bk = train_step(ws, xb, yb, bw)
                    f_ns.append(f)
                    b_ns.append(bk)
                    if bad is None and not math.isfinite(ce):
                        bad = bi + 1
                for bi in range(nb):
                    self.bench_raw.append([r + 1, seq, pos + 1, m, NAMES[m], bi + 1, f_ns[bi], b_ns[bi], f_ns[bi] + b_ns[bi]])
                fwd_ms = sum(f_ns) / 1e6 / nb
                back_ms = sum(b_ns) / 1e6 / nb
                rr["methods"][m] = {"position": pos + 1, "pure_ms_per_batch": fwd_ms + back_ms, "backward_ms_per_batch": back_ms, "forward_ms_per_batch": fwd_ms,
                                    "pure_ns_total": sum(f_ns) + sum(b_ns), "backward_ns_total": sum(b_ns), "forward_ns_total": sum(f_ns),
                                    "nonfinite_at_batch": bad, "final_weights_sha256": sha256_array(*ws)}
            rounds.append(rr)
            say(f"  라운드 {r + 1:>2}/{BENCH_ROUNDS} ({seq}): " + " · ".join(
                f"{m} {rr['methods'][m]['pure_ms_per_batch']:.4f} / {rr['methods'][m]['backward_ms_per_batch']:.4f}" for m in METHODS))
        summ = {}
        for m in METHODS:
            summ[m] = {k: quartiles([rr["methods"][m][f"{k}_ms_per_batch"] for rr in rounds]) for k in ("pure", "backward", "forward")}
            hashes = {rr["methods"][m]["final_weights_sha256"] for rr in rounds}
            summ[m]["deterministic_across_rounds"] = len(hashes) == 1
            summ[m]["nonfinite_rounds"] = [rr["round"] for rr in rounds if rr["methods"][m]["nonfinite_at_batch"]]
        kept = sha256_array(*self.W0) == self.W0_hash
        self.checks["integrity"].append(flag("int.W0_after_bench", "무결성", "공통", "-", "속도 측정 뒤 초기 W 해시 그대로 (복제본 사용)", kept, ""))
        self.checks["integrity"].append(flag("int.bench_deterministic", "무결성", "공통", "-", f"같은 방식의 라운드 끝 가중치가 {BENCH_ROUNDS} 라운드 모두 비트 단위로 같음 (단일 스레드 결정성)",
                                             all(summ[m]["deterministic_across_rounds"] for m in METHODS),
                                             " · ".join(f"{m} {summ[m]['deterministic_across_rounds']}" for m in METHODS), warn=True))
        self.times["bench_s"] = time.perf_counter() - t0
        self.bench = {"batches": nb, "rounds": rounds, "summary": summ, "orders": list(BENCH_ORDERS),
                      "note": f"단기 측정 — 첫 에포크의 같은 배치를 라운드마다 초기 W 복제본에서 학습 (가중치 폐기). {BENCH_ROUNDS} 개 라운드 평균의 중앙값과 사분위 범위."}
        say("  " + "중앙값 [Q1~Q3] ms/배치")
        for line in table(["방식", "순수 학습", "역방향·갱신", "순전파·출력 오차"],
                          [[label(m), f"{summ[m]['pure']['median']:.4f} [{summ[m]['pure']['q1']:.4f}~{summ[m]['pure']['q3']:.4f}]",
                            f"{summ[m]['backward']['median']:.4f} [{summ[m]['backward']['q1']:.4f}~{summ[m]['backward']['q3']:.4f}]",
                            f"{summ[m]['forward']['median']:.4f}"] for m in METHODS]):
            say(line)
        if not kept:
            raise CheckFailed("속도 측정 뒤 초기 W 해시가 바뀌었다 — 학습을 시작하지 않는다.", "미완료 — 무결성 검사 실패 (본 학습 안 함)")

    # ---------------------------------------------------------------- 본 학습
    def _train(self) -> None:
        self.stage = "본 학습 준비"
        self.models = {m: clone(self.W0) for m in METHODS}                  # 다시 초기화: 공통 초기 W 를 각 방식에 깊은 복사
        pairs = [(a, b) for i, a in enumerate(METHODS) for b in METHODS[i + 1:]]
        shared = sum(bool(np.shares_memory(x, z)) for a, b in pairs for x, z in zip(self.models[a], self.models[b]))
        shared += sum(bool(np.shares_memory(x, z)) for m in METHODS for x, z in zip(self.models[m], self.W0))
        same = all(sha256_array(*self.models[m]) == self.W0_hash for m in METHODS)
        self.checks["integrity"].append(flag("int.models_independent", "무결성", "공통", "W1~W4", "본 학습 세 모델 = 공통 초기 W 의 깊은 복사 (해시 같음 · 메모리 공유 없음)",
                                             same and shared == 0, f"해시 같음 {same} · 공유 {shared}"))
        if not (same and shared == 0):
            raise CheckFailed("본 학습 모델이 초기 W 와 다르거나 메모리를 공유한다 — 학습을 시작하지 않는다.", "미완료 — 무결성 검사 실패 (본 학습 안 함)")
        say(f"\n[본 학습] 세 방식 · 에포크 1~{EPOCHS} · 배치 {BATCH} · 에포크당 {self.n_batches:,} 배치 · 에포크별 실행 순서 {' → '.join(EPOCH_ORDERS)} 순환")
        self._diag(0)
        for e in range(1, EPOCHS + 1):
            o = order(self.train_idx, e)                                     # 이 에포크에 한 번만 만들어 세 방식이 같은 순서·배치 경계를 쓴다
            seq = EPOCH_ORDERS[(e - 1) % len(EPOCH_ORDERS)]
            res: dict[str, dict[str, Any]] = {}
            try:
                for pos, m in enumerate(seq):
                    res[m] = self._train_epoch(m, e, o, seq, pos + 1)
            except (KeyboardInterrupt, CheckFailed):
                for m in seq:                                                # 이 에포크를 끝낸 방식의 기록과 멈춘 방식의 부분 기록을 남긴다
                    if m in res:
                        self.history.append({k: v for k, v in res[m].items() if k != "pred"})
                if self.partial_row is not None:
                    self.history.append(self.partial_row)
                raise
            pc = res["C"].get("pred")
            for m in METHODS:
                r = res[m]
                if m == "C":
                    r["val_diff_vs_bp"] = 0 if r.get("pred") is not None else None
                else:
                    r["val_diff_vs_bp"] = int(np.count_nonzero(r["pred"] != pc)) if (r.get("pred") is not None and pc is not None) else None
            for m in METHODS:
                self.history.append({k: v for k, v in res[m].items() if k != "pred"})
            self._diag(e)
            self.epochs_done = e
            self._print_epoch(e, seq, res)
            self._save_progress()

    def _train_epoch(self, m: str, e: int, o: np.ndarray, seq: str, pos: int) -> dict[str, Any]:
        row: dict[str, Any] = {"epoch": e, "method": m, "name": NAMES[m], "order": seq, "position": pos, "status": "완료"}
        if self.failures[m]:
            row["status"] = "건너뜀 (앞선 발산·실패)"
            return row
        self.stage = f"본 학습 {label(m)} 에포크 {e}"
        ws = self.models[m]
        bw = BACKWARD[m]
        X, y = self.X, self.y
        n = int(len(o))
        fwd_ns = back_ns = 0
        ce_sum = 0.0
        nb = 0
        bi = -1
        t_wall = time.perf_counter()
        try:
            for bi, s in enumerate(range(0, n, BATCH)):
                idx = o[s:s + BATCH]                                         # 배치 추출 (시간 제외)
                xb = X[idx]
                yb = y[idx]
                ce, f, bk = train_step(ws, xb, yb, bw)                       # t0 → t1 → t2 (순수 학습 시간)
                fwd_ns += f
                back_ns += bk
                nb += 1
                if not math.isfinite(ce):
                    raise NonFinite(m, e, bi + 1, f"학습 배치의 갱신 전 평균 CE 가 유한하지 않다 ({ce})")
                ce_sum += ce * len(idx)
                if e == 1 and bi == 0:
                    self._first_step_check(m)
            bad = weights_finite(ws)
            if bad:
                raise NonFinite(m, e, "에포크 끝", f"{bad} 에 유한하지 않은 값이 있다")
        except NonFinite as exc:
            self.failures[m] = exc.record
            row.update(status="발산", failure=exc.record, batches=nb, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns)
            say(f"  [발산] {exc} — 이 방식은 여기서 멈추고 나머지 방식은 계속한다.")
            return row
        except (CheckFailed, KeyboardInterrupt) as exc:
            self.where = {"method": m, "epoch": e, "batch": bi + 1}
            if isinstance(exc, KeyboardInterrupt):
                row.update(status="중단 (Ctrl+C)", batches=nb, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns)
                self.partial_row = row
            raise
        except Exception as exc:                                            # noqa: BLE001 — 한 방식의 실행 실패는 기록하고 나머지를 계속한다
            rec = {"method": m, "name": NAMES[m], "epoch": e, "batch": bi + 1, "kind": "실행 실패", "cause": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc()}
            self.failures[m] = rec
            row.update(status="실행 실패", failure=rec, batches=nb, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns)
            traceback.print_exc()
            say(f"  [실행 실패] {label(m)} · 에포크 {e} · 배치 {bi + 1}: {rec['cause']} — 나머지 방식은 계속한다.")
            return row
        self.times["train_loop_wall_s"] += time.perf_counter() - t_wall
        t1 = time.perf_counter()
        ev = evaluate(ws, self.V, self.v)                                    # 검증 (시간 측정 밖)
        self.times["val_eval_s"] += time.perf_counter() - t1
        row.update(batches=nb, samples=n, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns, train_ce=ce_sum / n)
        if not math.isfinite(ev["ce"]):
            rec = NonFinite(m, e, "검증", f"검증 CE 가 유한하지 않다 ({ev['ce']})").record
            self.failures[m] = rec
            row.update(status="발산", failure=rec)
            say(f"  [발산] {label(m)} · 에포크 {e} · 검증: CE 가 유한하지 않다 — 이 방식은 여기서 멈춘다.")
            return row
        nbest = better(ev["n_correct"], ev["ce"], self.best[m])
        if nbest:
            self.best[m] = {"epoch": e, "val_accuracy": ev["accuracy"], "val_ce": ev["ce"], "val_correct": ev["n_correct"], "W": clone(ws)}   # 깊은 복사
        row.update(val_accuracy=ev["accuracy"], val_ce=ev["ce"], val_correct=ev["n_correct"], new_best=nbest, pred=ev["pred"])
        return row

    def _first_step_check(self, m: str) -> None:
        exp = (self.first_expect or {}).get(m)
        same = exp is not None and all(np.array_equal(a, b) for a, b in zip(self.models[m], exp))
        self.checks["first_step"].append(flag(f"fs.{m}", "본 학습 첫 갱신", m, "W1~W4", f"에포크 1 첫 배치의 실제 갱신 = 검산 ③ 의 갱신 (같은 함수)", same,
                                              "네 행렬 비트 단위로 같음" if same else "다르다"))
        if not same:
            raise CheckFailed(f"본 학습 첫 갱신 검산 실패 — {label(m)} 의 에포크 1 첫 배치 실제 갱신이 검산 ③ 에서 확인한 갱신과 다르다 "
                              "(학습 경로가 검산한 함수와 다름). 이 결과는 쓸 수 없으므로 학습을 멈춘다.", "미완료 — 본 학습 첫 갱신 검산 실패 (학습 중단)")

    def _diag(self, e: int) -> None:
        t0 = time.perf_counter()
        for m in ("A", "B"):
            if e > 0 and self.failures[m]:
                continue
            st = signal_stats(self.models[m], self.diag_x, self.diag_y, TRANSFER[m])
            for l in (3, 2, 1):
                self.signals.append({"epoch": e, "method": m, "name": NAMES[m], "layer": f"H{l}", "units": DIMS[l], **st[l]})
        self.times["diag_s"] += time.perf_counter() - t0

    def _print_epoch(self, e: int, seq: str, res: dict[str, dict[str, Any]]) -> None:
        L = [f"\n[에포크 {e}/{EPOCHS}] 순서 {seq} · 경과 {fmt_s(self._elapsed())}"]
        for m in METHODS:
            r = res[m]
            if r["status"] != "완료":
                L.append(f"  {label(m):<16} {r['status']}" + (f" — {r['failure']['cause']}" if r.get("failure") else ""))
                continue
            L.append(f"  {label(m):<16} 검증 {fmt_pct(r['val_accuracy'])} · CE {r['val_ce']:.4f} · 순수 학습 {r['pure_ns'] / 1e9:.2f}초 "
                     f"(역방향·갱신 {r['backward_ns'] / 1e9:.2f}초) · 학습 CE {r['train_ce']:.4f}"
                     + (f" · BP 와 다른 검증 예측 {r['val_diff_vs_bp']:,}" if m != "C" and r.get("val_diff_vs_bp") is not None else "")
                     + (" · 최고 검증 갱신" if r.get("new_best") else ""))
        sig = {(s["method"], s["layer"]): s for s in self.signals if s["epoch"] == e}
        if sig:
            L.append("  진단 (활성 칸 중 P=N=0): " + " · ".join(
                f"{m} " + "/".join(f"{lay} {fmt_pct(sig[(m, lay)]['zero_PN_fraction_of_active'], 1)}" for lay in ("H3", "H2", "H1") if (m, lay) in sig)
                for m in ("A", "B") if any((m, lay) in sig for lay in ("H3", "H2", "H1"))))
        say("\n".join(L))

    def _save_progress(self) -> None:
        t0 = time.perf_counter()
        with contextlib.suppress(Exception):
            self._write_history_csv()
        self.times["save_s"] += time.perf_counter() - t0

    # ---------------------------------------------------------------- 최종 테스트
    def _final_test(self) -> None:
        self.stage = "최종 테스트"
        t0 = time.perf_counter()
        res: dict[str, Any] = {}
        for m in METHODS:
            b = self.best[m]
            if b is None:
                res[m] = None
                continue
            ev = evaluate(b["W"], self.T, self.t)                            # 선택이 모두 끝난 뒤 각 방식 한 번 (선택에 쓰지 않음)
            ev["errors"] = ev["n"] - ev["n_correct"]
            ev["selected_epoch"] = b["epoch"]
            res[m] = ev
        pc = res["C"]["pred"] if res.get("C") else None
        for m in METHODS:
            if res[m] is None:
                continue
            if m == "C":
                res[m]["diff_vs_bp"] = 0
            else:
                res[m]["diff_vs_bp"] = int(np.count_nonzero(res[m]["pred"] != pc)) if pc is not None else None
        self.test = res
        self.times["test_eval_s"] = time.perf_counter() - t0
        say("\n[최종 테스트] 검증으로 고른 모델을 공식 테스트 10,000 장에 한 번씩")
        for m in METHODS:
            r = res[m]
            if r is None:
                say(f"  {label(m):<16} 선택된 모델 없음 (완료한 에포크가 없다)")
                continue
            say(f"  {label(m):<16} 에포크 {r['selected_epoch']} 모델 → 정확도 {fmt_pct(r['accuracy'])} · CE {r['ce']:.4f} · 오분류 {r['errors']:,}"
                + (f" · BP 와 다른 예측 {r['diff_vs_bp']:,}" if m != "C" and r["diff_vs_bp"] is not None else ""))

    # ---------------------------------------------------------------- 요약 계산
    def method_summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for m in METHODS:
            eps = [h for h in self.history if h["method"] == m and h.get("pure_ns") is not None]
            done = [h for h in eps if h["status"] == "완료"]
            complete = len(done) == EPOCHS and len(eps) == EPOCHS
            b = self.best[m]
            t = (self.test or {}).get(m) if self.test else None
            bs = (self.bench or {}).get("summary", {}).get(m)
            out[m] = {"name": NAMES[m], "rule": RULES[m], "epochs_completed": len(done), "time_complete": complete,
                      "selected_epoch": b["epoch"] if b else None, "val_accuracy": b["val_accuracy"] if b else None, "val_ce": b["val_ce"] if b else None,
                      "test_accuracy": t["accuracy"] if t else None, "test_ce": t["ce"] if t else None, "test_errors": t["errors"] if t else None,
                      "test_diff_vs_bp": t["diff_vs_bp"] if t else None,
                      "train_batches_done": sum(h.get("batches") or 0 for h in eps),
                      "train_pure_ms_per_batch": (sum(h["pure_ns"] for h in eps) / 1e6 / max(1, sum(h.get("batches") or 0 for h in eps))) if eps else None,
                      "train_backward_ms_per_batch": (sum(h["backward_ns"] for h in eps) / 1e6 / max(1, sum(h.get("batches") or 0 for h in eps))) if eps else None,
                      "train_pure_s_total": sum(h["pure_ns"] for h in eps) / 1e9 if eps else None,
                      "train_backward_s_total": sum(h["backward_ns"] for h in eps) / 1e9 if eps else None,
                      "train_forward_s_total": sum(h["forward_ns"] for h in eps) / 1e9 if eps else None,
                      "epoch_pure_s": [h["pure_ns"] / 1e9 for h in eps], "epoch_backward_s": [h["backward_ns"] / 1e9 for h in eps],
                      "bench_pure_median_ms": bs["pure"]["median"] if bs else None, "bench_backward_median_ms": bs["backward"]["median"] if bs else None,
                      "bench_forward_median_ms": bs["forward"]["median"] if bs else None,
                      "bench_pure_iqr_ms": [bs["pure"]["q1"], bs["pure"]["q3"]] if bs else None,
                      "bench_backward_iqr_ms": [bs["backward"]["q1"], bs["backward"]["q3"]] if bs else None,
                      "failure": self.failures[m], "matmul_per_batch": MATMUL_COUNTS[m]}
        return out

    @staticmethod
    def comparisons(ms: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """A 를 B·C 와 각각 비교: 정확도 차이 (%p) = 100·(A − 기준) · 시간 절감률 (%) = 100·(1 − A/기준) · 속도 배수 = 기준/A."""
        comp: dict[str, Any] = {}
        a = ms["A"]
        for base in ("B", "C"):
            b = ms[base]
            acc = 100.0 * (a["test_accuracy"] - b["test_accuracy"]) if a["test_accuracy"] is not None and b["test_accuracy"] is not None else None
            times = {}
            items = [("train_pure_s_total", f"본 학습 {EPOCHS} 에포크 순수 학습 합계", True),
                     ("train_backward_s_total", f"본 학습 {EPOCHS} 에포크 역방향·갱신 합계", True),
                     ("bench_pure_median_ms", "속도 측정 순수 학습 중앙값", False),
                     ("bench_backward_median_ms", "속도 측정 역방향·갱신 중앙값", False)]
            if not (a["time_complete"] and b["time_complete"]):          # 본 학습이 불완전하면 완료한 배치의 배치당 평균도 함께 비교한다
                items += [("train_pure_ms_per_batch", f"본 학습 배치당 순수 학습 (실행한 배치 평균 · A {a['train_batches_done']:,} · {base} {b['train_batches_done']:,} 배치)", False),
                          ("train_backward_ms_per_batch", "본 학습 배치당 역방향·갱신 (실행한 배치 평균)", False)]
            for key, lab, need_complete in items:
                ta, tb = a.get(key), b.get(key)
                ok = ta is not None and tb is not None and ta > 0 and tb > 0 and (not need_complete or (a["time_complete"] and b["time_complete"]))
                times[key] = {"label": lab, "A": ta, "base": tb, "saving_percent": 100.0 * (1.0 - ta / tb) if ok else None,
                              "speedup": tb / ta if ok else None,
                              "note": None if ok else ("측정 불완전 (발산·중단·실패) 또는 값 없음" if (ta is not None and tb is not None) else "값 없음")}
            comp[f"A_vs_{base}"] = {"base": base, "base_name": NAMES[base], "test_accuracy_diff_pp": acc, "times": times}
        return comp

    # ---------------------------------------------------------------- 저장
    def _write_history_csv(self) -> None:
        header = ["epoch", "method", "name", "epoch_order", "position_in_order", "status", "batches", "val_accuracy", "val_ce", "val_correct",
                  "val_pred_diff_vs_BP", "pure_train_seconds", "backward_update_seconds", "forward_loss_seconds", "train_ce_pre_update_mean", "new_best",
                  "failure"]
        rows = []
        for h in self.history:
            f = h.get("failure")
            rows.append([h["epoch"], h["method"], h["name"], h["order"], h["position"], h["status"], h.get("batches"), h.get("val_accuracy"), h.get("val_ce"),
                         h.get("val_correct"), h.get("val_diff_vs_bp"), (h["pure_ns"] / 1e9) if h.get("pure_ns") is not None else None,
                         (h["backward_ns"] / 1e9) if h.get("backward_ns") is not None else None,
                         (h["forward_ns"] / 1e9) if h.get("forward_ns") is not None else None, h.get("train_ce"), h.get("new_best"),
                         (f"{f['kind']} · 배치 {f['batch']} · {f['cause']}" if f else None)])
        write_csv(self.dir / "history.csv", header, rows)

    def _write_benchmark_csv(self) -> None:
        if not self.bench_raw:
            return
        write_csv(self.dir / "benchmark.csv", ["round", "round_order", "position_in_round", "method", "name", "batch", "forward_loss_ns", "backward_update_ns",
                                               "pure_train_ns"], self.bench_raw)

    def _write_signals_csv(self) -> None:
        if not self.signals:
            return
        write_csv(self.dir / "signals.csv", ["epoch", "method", "name", "layer", "units", "mean_P", "mean_N", "mean_abs_P_minus_N", "active_fraction",
                                             "active_cells", "zero_PN_active_cells", "zero_PN_fraction_of_active"],
                  [[s["epoch"], s["method"], s["name"], s["layer"], s["units"], s["mean_P"], s["mean_N"], s["mean_abs_PmN"], s["active_fraction"],
                    s["active_cells"], s["zero_PN_active_cells"], s["zero_PN_fraction_of_active"]] for s in self.signals])

    def _write_test_predictions(self) -> None:
        if not self.test:
            return
        preds = {m: (self.test[m]["pred"] if self.test.get(m) else None) for m in METHODS}
        rows = [[i, int(self.t[i])] + [(int(preds[m][i]) if preds[m] is not None else None) for m in METHODS] for i in range(len(self.t))]
        write_csv(self.dir / "test_predictions.csv", ["test_index", "label", "pred_A_V27_SIGN_ONLY", "pred_B_V26_PN_GEMM", "pred_C_BP_BLAS"], rows)

    def _copy_source(self) -> str | None:
        p = script_path()
        if p is None or not p.is_file():
            return None
        dst = self.dir / p.name
        shutil.copy2(p, dst)
        return dst.name

    def results(self, ms: dict[str, Any], comp: dict[str, Any], source_copy: str | None) -> dict[str, Any]:
        allc = self._all_checks()
        test_out = None
        if self.test:
            test_out = {m: ({k: v for k, v in r.items() if k not in ("pred", "correct")} if r else None) for m, r in self.test.items()}
        bc_diff = None
        if self.best.get("B") and self.best.get("C"):
            bc_diff = {"B_epoch": self.best["B"]["epoch"], "C_epoch": self.best["C"]["epoch"],
                       "max_abs_diff": {mt: max_abs(x, z) for mt, x, z in zip(MATS, self.best["B"]["W"], self.best["C"]["W"])}}
        return {
            "format": "fc_v27/results/1", "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "source_copy": source_copy,
            "status": self.status, "status_detail": self.status_detail, "error": self.error, "interrupted_at": self.where,
            "started": self.started, "finished": now_text(), "epochs_planned": EPOCHS, "epochs_done": self.epochs_done,
            "settings": {"DIMS": list(DIMS), "ETA": list(ETA), "SEED": SEED, "BATCH": BATCH, "EVAL_BATCH": EVAL_BATCH, "EPOCHS": EPOCHS,
                         "WARMUP_BATCHES": WARMUP_BATCHES, "BENCH_BATCHES": BENCH_BATCHES, "BENCH_ROUNDS": BENCH_ROUNDS, "dtype": "float64", "threads": 1,
                         "check_tolerance": TOL, "reference_tolerance": {"rtol": REF_RTOL, "atol": REF_ATOL}, "diag_samples": DIAG_N},
            "methods": {m: {"name": NAMES[m], "rule": RULES[m], "matmul_per_batch": MATMUL_COUNTS[m]} for m in METHODS},
            "common": {"forward": "H0 = X, H_l = max(H_(l−1)·W_lᵀ, 0), logits = H3·W4ᵀ, 안정된 softmax, 평균 CE, D4 = onehot − prob, P4 = max(D4, 0), N4 = max(−D4, 0)",
                       "update": "l = 4 → 1: ① l > 1 이면 갱신 전 W_l 로 전달 ② W_l += (η_l/b)·(U_lᵀ·H_(l−1)) — dgemm 으로 Wᵀ 에 제자리 누적 (A·B: U = P − N, C: U = D)",
                       "mask": "전달에는 ReLU 마스크 (H_prev > 0) 만 · 발화량 H 는 갱신에만 곱함", "none": "편향·모멘텀·Adam·정규화·증폭·클리핑·부호 고정·가중치 감쇠·동결 없음"},
            "environment": self.env,
            "data": {"source": self.data["source"], "standard_mnist": self.data["standard"], "standard_reason": self.data["standard_reason"],
                     "train_counts": self.data["train_counts"], "test_counts": self.data["test_counts"],
                     "preprocess": "IDX gzip → 원본 순서 → float64 [N,784] → 255 로 한 번 나눔 · 레이블 int64",
                     "split": {"rule": "q = bincount·10000/60000 → 내림 → (q − n) 가 큰 숫자에 1 씩 → default_rng([SEED, 107]) 로 숫자 0~9 순서 선택",
                               "val_counts": self.val_alloc.tolist() if hasattr(self, "val_alloc") else None,
                               "train_idx_sha256": sha256_array(self.train_idx) if hasattr(self, "train_idx") else None},
                     "order": "에포크 e: train_idx[default_rng([SEED, 1010, e, 11]).permutation(50000)] — 세 방식 같은 순서·배치 경계",
                     "diag_samples": f"검증 세트 앞 {DIAG_N} 장 (고정)"},
            "checks": {"summary": {"total": len(allc), "passed": sum(c["status"] == "통과" for c in allc),
                                   "failed": [c["id"] for c in allc if c["status"] == "실패"], "warnings": [c["id"] for c in allc if c["status"] == "경고"]},
                       **self.checks},
            "first_batch": self.first_batch, "compile": self.compile, "warmup": self.warmup,
            "benchmark": self.bench,
            "training": {"history": self.history, "per_method": ms},
            "selection": {m: ({k: v for k, v in b.items() if k != "W"} if b else None) for m, b in self.best.items()},
            "test": test_out, "comparison": comp, "failures": self.failures,
            "B_vs_C_selected_weights": bc_diff,
            "times_seconds": {**self.times, "program_elapsed": self.elapsed_s},
            "timing_definition": {"t0": "배치 입력 (X[idx], y[idx]) 을 준비한 뒤", "t1": "순전파·손실·D4 계산 후", "t2": "W1 까지 갱신한 직후",
                                  "forward": "t1 − t0", "backward_update": "t2 − t1 (P4·N4 분리·부호 분해·마스크·임시 버퍼·P − N·실제 갱신 포함)",
                                  "pure_train": "t2 − t0", "excluded": "데이터 로딩·셔플·배치 추출·컴파일·검산·워밍업·평가·진단·출력·저장"},
            "notes": ["한 seed · 한 번의 실행 · 이 컴퓨터에서 관찰한 결과다.", "밀집 행렬곱 횟수로 실행 시간이나 실제 연산량 감소율을 추정하지 않는다 (밀집 BLAS 는 0 인 원소도 계산한다).",
                      "테스트 점수는 모델 선택에 쓰지 않았다.", "B 의 P_prev − N_prev 는 C 의 D_prev 와 수학적으로 같고, A 는 이 등식이 일반적으로 성립하지 않는다."],
        }

    def _save_all(self) -> None:
        self.stage = "저장"
        t0 = time.perf_counter()
        res: dict[str, Any] | None = None
        try:
            self.elapsed_s = self._elapsed()
            if self.history:
                self._write_history_csv()
            self._write_benchmark_csv()
            self._write_signals_csv()
            self._write_test_predictions()
            src = self._copy_source()
            ms = self.method_summary()
            comp = self.comparisons(ms)
            self.times["save_s"] += time.perf_counter() - t0
            self.elapsed_s = self._elapsed()
            res = self.results(ms, comp, src)
            write_json(self.dir / "results.json", res)
            write_text(self.dir / "summary_ko.txt", build_summary(self, res))
            with zipfile.ZipFile(self.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for p in sorted(self.dir.iterdir()):
                    if p.is_file():
                        z.write(p, arcname=f"{self.dir.name}/{p.name}")
            self.saved_ok = True
        except Exception as exc:                                            # noqa: BLE001
            traceback.print_exc()
            say(f"\n[저장 오류] {type(exc).__name__}: {exc} — 결과 폴더에 일부만 저장됐을 수 있다.")
        self._print_final(res)

    def _print_final(self, res: dict[str, Any] | None) -> None:
        say("\n" + "=" * 110)
        say(f"[결과] {self.status}")
        if self.status_detail and not self.status.startswith("완료"):
            say(f"  {self.status_detail}")
        if res:
            for line in final_tables(self, res):
                say(line)
        say(f"\n  프로그램 전체 경과 {fmt_s(self.elapsed_s)}")
        say(f"  결과 폴더: {self.dir}")
        say(f"  결과 ZIP : {self.zip_path}" + ("" if self.saved_ok else " (만들지 못했다)"))


# ======================================================================
# 결과 표 · 한국어 요약
# ======================================================================
def final_tables(ex: Experiment, res: dict[str, Any]) -> list[str]:
    ms = res["training"]["per_method"]
    comp = res["comparison"]
    L: list[str] = []
    L.append("\n[최종 표] 단일 seed · 한 번의 실행 · 이 컴퓨터의 측정값")
    rows = []
    for m in METHODS:
        r = ms[m]
        part = "" if r["time_complete"] else " (불완전)"
        rows.append([label(m), r["selected_epoch"] if r["selected_epoch"] is not None else "-", fmt_pct(r["val_accuracy"]), fmt_pct(r["test_accuracy"]),
                     fmt_f(r["test_ce"]), (fmt_f(r["train_pure_s_total"], 2) + part) if r["train_pure_s_total"] is not None else "-",
                     (fmt_f(r["train_backward_s_total"], 2) + part) if r["train_backward_s_total"] is not None else "-",
                     fmt_f(r["bench_pure_median_ms"]), fmt_f(r["bench_backward_median_ms"])])
    L += table(["방식", "선택 에포크", "검증 정확도", "테스트 정확도", "테스트 CE", "순수 학습 합계(초)", "역방향·갱신 합계(초)",
                "속도 측정 순수 학습 중앙값(ms/배치)", "속도 측정 역방향 중앙값(ms/배치)"], rows)
    L.append(f"  (순수 학습 = 순전파·출력 오차 + 역방향 전달·가중치 갱신의 {EPOCHS} 에포크 합계 · 속도 측정 = 첫 에포크의 같은 {BENCH_BATCHES} 배치 × "
             f"{BENCH_ROUNDS} 라운드 평균의 중앙값 · (불완전) = 발산·중단·실패로 {EPOCHS} 에포크를 다 하지 못함)")
    if ex.test:
        trows = []
        for m in METHODS:
            t = ex.test.get(m)
            if t is None:
                trows.append([label(m), "-", "-", "-", "-"])
                continue
            trows.append([label(m), t["selected_epoch"], f"{t['n_correct']:,} / {t['n']:,}", f"{t['errors']:,}",
                          "기준" if m == "C" else (f"{t['diff_vs_bp']:,}" if t["diff_vs_bp"] is not None else "-")])
        L.append("")
        L += table(["방식", "선택 에포크", "테스트 정답 수", "오분류 수", "BP (C) 와 예측이 다른 수"], trows)
    for base in ("B", "C"):
        c = comp[f"A_vs_{base}"]
        L.append(f"\n[A 대 {label(base)}] 테스트 정확도 차이 {fmt_pp(c['test_accuracy_diff_pp'])} (A − {base})")
        for m in ("A", base):
            f = ms[m]["failure"]
            if f and ms[m]["selected_epoch"] is not None:
                L.append(f"  주의: {label(m)} 은 에포크 {f['epoch']} · 배치 {f['batch']} 에서 {f['kind']} — 정확도는 그 전에 완료한 에포크 중 검증으로 고른 에포크 "
                         f"{ms[m]['selected_epoch']} 모델의 값이다.")
        trows = []
        for key, t in c["times"].items():
            unit = "초" if key.endswith("_s_total") else "ms/배치"
            trows.append([t["label"], f"{fmt_f(t['A'], 4)} {unit}" if t["A"] is not None else "-", f"{fmt_f(t['base'], 4)} {unit}" if t["base"] is not None else "-",
                          fmt_saving(t["saving_percent"]), fmt_speed(t["speedup"]), t["note"] or ""])
        L += table(["시간 항목", "A", base, "시간 절감률 100·(1 − A/기준)", "속도 배수 기준/A", "비고"], trows)
    fails = [m for m in METHODS if ms[m]["failure"]]
    if fails:
        L.append("")
        for m in fails:
            f = ms[m]["failure"]
            L.append(f"  [{f['kind']}] {label(m)} · 에포크 {f['epoch']} · 배치 {f['batch']} · {f['cause']} — 이 방식의 이후 학습은 하지 않았고 나머지 결과는 보존했다.")
    return L


def _blas_name(info: Any) -> str:
    try:
        b = info["blas"]
        return f"{b.get('name')} {b.get('version')}".strip()
    except Exception:                                                       # noqa: BLE001
        return "확인 못함"


def _signal_lookup(signals: list[dict[str, Any]]) -> dict[tuple[int, str, str], dict[str, Any]]:
    return {(s["epoch"], s["method"], s["layer"]): s for s in signals}


def diag_section(ex: Experiment) -> list[str]:
    L = ["\n[진단 — 부호 선택 때문에 교정 신호가 끊기는지] 고정 검증 표본 256 장 · 갱신 없이 측정 · A·B 의 H3·H2·H1 에 도착한 P·N"]
    if not ex.signals:
        L.append("  측정 없음")
        return L
    sl = _signal_lookup(ex.signals)
    last_e = {m: max([s["epoch"] for s in ex.signals if s["method"] == m] or [0]) for m in ("A", "B")}
    show = sorted({0} | set(last_e.values()))                              # 초기 + 각 방식의 마지막 측정 에포크
    rows = []
    for e in show:
        for lay in ("H3", "H2", "H1"):
            for m in ("A", "B"):
                s = sl.get((e, m, lay))
                if not s:
                    continue
                rows.append([e, lay, m, fmt_g(s["mean_P"]), fmt_g(s["mean_N"]), fmt_g(s["mean_abs_PmN"]), fmt_pct(s["active_fraction"], 1),
                             fmt_pct(s["zero_PN_fraction_of_active"], 2) if s["zero_PN_fraction_of_active"] is not None else "결측 (활성 없음)"])
    L += table(["에포크", "층", "방식", "P 평균", "N 평균", "|P−N| 평균", "활성 비율", "활성 칸 중 P=N=0"], rows)
    L.append("  평균은 층의 모든 표본×뉴런 칸 기준 (비활성 칸은 마스크 때문에 0). 모든 에포크 값은 signals.csv 에 있다.")
    L.append("  [읽는 법] '활성 칸 중 P=N=0' 은 발화했는데 교정 신호를 전혀 받지 못한 칸의 비율이다. A 가 B 보다 뚜렷이 높으면 부호 선택으로 신호가 끊긴 칸이 많다는 뜻이다.")
    L.append("           |P−N| 은 갱신에 실제로 쓰이는 교정량의 크기다. 에포크 0 은 두 방식이 같은 초기 W 라 전달 규칙만의 차이이고, 그 뒤는 각자 다르게 학습된 W 의 결과다.")
    for lay in ("H3", "H2", "H1"):
        parts = []
        for e in show:
            a, b = sl.get((e, "A", lay)), sl.get((e, "B", lay))
            if not a or not b:
                continue
            za, zb = a["zero_PN_fraction_of_active"], b["zero_PN_fraction_of_active"]
            ratio = a["mean_abs_PmN"] / b["mean_abs_PmN"] if b["mean_abs_PmN"] > 0 else None
            parts.append(f"에포크 {e}: P=N=0 A {fmt_pct(za, 2) if za is not None else '결측'} · B {fmt_pct(zb, 2) if zb is not None else '결측'}"
                         f" · |P−N| 평균 A/B = {fmt_g(ratio) if ratio is not None else '-'}")
        if parts:
            L.append(f"  {lay}: " + " / ".join(parts))
    return L


def build_summary(ex: Experiment, res: dict[str, Any]) -> str:
    ms = res["training"]["per_method"]
    L: list[str] = []
    L.append(f"{PROGRAM} (버전 {VERSION}) — 결과 요약")
    L.append(f"실행 {res['started']} ~ {res['finished']} · 상태: {res['status']}" + (f" · {res['status_detail']}" if res["status_detail"] else ""))
    L.append(f"프로그램 SHA-256 {res['program_sha256']}" + (f" · 사본 {res['source_copy']}" if res.get("source_copy") else ""))
    L.append("")
    L.append("[실험 질문] 양수 가중치에는 P 만, 음수 가중치에는 N 만 역방향으로 전달하면 (A) V26 PN_gemm (B) · 표준 역전파 (C) 에 비해")
    L.append("            분류 정확도와 실제 학습 시간이 어떻게 달라지는가. 오차 전달 규칙만 바꾸고 갱신식과 학습 조건은 통일했다.")
    for m in METHODS:
        L.append(f"  {label(m):<16} {RULES[m]}")
    L.append("  공통: 층마다 ① 갱신 전 W 로 이전 층 신호를 먼저 완성 ② W_l += (η_l/b)·(U_lᵀ·H_(l−1)) 를 dgemm 으로 Wᵀ 에 제자리 누적 (A·B: U = P − N, C: U = D).")
    L.append("        전달에는 ReLU 마스크만, 발화량 H 는 갱신에만. 편향·모멘텀·Adam·정규화·증폭·클리핑·부호 고정·가중치 감쇠·동결 없음.")
    env = res["environment"]
    L.append(f"\n[환경] Python {env.get('python')} · NumPy {env.get('numpy')} · SciPy {env.get('scipy')} · Numba {env.get('numba')} · {env.get('platform')} · "
             f"논리 CPU {env.get('cpu_count')} · 단일 스레드 (환경 변수 {', '.join(THREAD_ENV)} = 1) · float64")
    L.append(f"       BLAS: NumPy 행렬곱 {_blas_name(env.get('numpy_build'))} · SciPy dgemm {_blas_name(env.get('scipy_build'))} "
             "(순전파·전달 행렬곱은 NumPy, 갱신과 B 의 교환 누적은 SciPy — 세 방식이 같은 연산에는 같은 함수를 쓴다)")
    d = res["data"]
    L.append(f"[데이터] {d['source']['folder']} · 공식 MNIST 여부: {'예' if d['standard_mnist'] else '아니오'} ({d['standard_reason']})")
    L.append(f"         학습 50,000 · 검증 10,000 (층화 분할, 검증 숫자별 {d['split']['val_counts']}) · 공식 테스트 10,000 은 최종 평가에만")
    st = res["settings"]
    L.append(f"[설정] DIMS {tuple(st['DIMS'])} · ETA {tuple(st['ETA'])} · SEED {st['SEED']} · BATCH {st['BATCH']} · EVAL_BATCH {st['EVAL_BATCH']} · "
             f"EPOCHS {st['EPOCHS']} · WARMUP {st['WARMUP_BATCHES']} · BENCH {st['BENCH_BATCHES']}×{st['BENCH_ROUNDS']}")
    L += final_tables(ex, res)
    # 에포크별
    L.append("\n[에포크별] 검증 정확도 · 검증 CE · 순수 학습(초) · 역방향·갱신(초) · BP 와 다른 검증 예측 수")
    by = {(h["epoch"], h["method"]): h for h in res["training"]["history"]}
    rows = []
    last_e = max([ex.epochs_done] + [h["epoch"] for h in res["training"]["history"]])   # 중단된 에포크의 부분 기록도 보인다
    for e in range(1, last_e + 1):
        r = [e, next((h.get("order", "") for (ee, _), h in by.items() if ee == e), "")]
        for m in METHODS:
            h = by.get((e, m), {})
            if h.get("status") == "완료":
                r.append(f"{fmt_pct(h['val_accuracy'])} · {h['val_ce']:.4f} · {h['pure_ns'] / 1e9:.2f} · {h['backward_ns'] / 1e9:.2f}"
                         + (f" · {h['val_diff_vs_bp']:,}" if m != "C" and h.get("val_diff_vs_bp") is not None else ""))
            else:
                r.append(h.get("status", "-"))
        rows.append(r)
    L += table(["에포크", "순서", label("A"), label("B"), label("C")], rows) if rows else ["  완료한 에포크 없음"]
    sel = res["selection"]
    L.append("  모델 선택 (검증 정확도 최고 → 같으면 검증 CE 낮은 쪽 → 같으면 이른 에포크): " + " · ".join(
        f"{m} 에포크 {sel[m]['epoch']}" if sel.get(m) else f"{m} 없음" for m in METHODS))
    # 속도 측정
    b = res.get("benchmark")
    if b:
        L.append(f"\n[속도 측정] 첫 에포크의 같은 {b['batches']} 배치 · 라운드마다 초기 W 복제본에서 연속 갱신 · 라운드 평균 ms/배치 (순수 학습 / 역방향·갱신)")
        rows = [[rr["round"], rr["order"]] + [f"{rr['methods'][m]['pure_ms_per_batch']:.4f} / {rr['methods'][m]['backward_ms_per_batch']:.4f}" for m in METHODS]
                for rr in b["rounds"]]
        L += table(["라운드", "순서", "A", "B", "C"], rows)
        srows = []
        for m in METHODS:
            s = b["summary"][m]
            srows.append([label(m), f"{s['pure']['median']:.4f}", f"{s['pure']['q1']:.4f}~{s['pure']['q3']:.4f} ({s['pure']['iqr']:.4f})",
                          f"{s['backward']['median']:.4f}", f"{s['backward']['q1']:.4f}~{s['backward']['q3']:.4f} ({s['backward']['iqr']:.4f})",
                          f"{s['forward']['median']:.4f}", "예" if s["deterministic_across_rounds"] else "아니오"])
        L += table(["방식", "순수 학습 중앙값", "Q1~Q3 (IQR)", "역방향·갱신 중앙값", "Q1~Q3 (IQR)", "순전파·출력 오차 중앙값", "라운드 끝 가중치 동일"], srows)
        L.append("  라운드별·배치별 원자료는 benchmark.csv (ns) 에 있다.")
    # 측정 구간
    td = res["timing_definition"]
    L.append("\n[측정 구간] time.perf_counter_ns()")
    L.append(f"  t0 = {td['t0']} · t1 = {td['t1']} · t2 = {td['t2']}")
    L.append(f"  순전파 및 출력 오차 계산 = {td['forward']} · 역방향 전달 및 가중치 갱신 = {td['backward_update']} · 순수 학습 = {td['pure_train']}")
    L.append(f"  제외: {td['excluded']}. 시간 합계는 실행한 모든 배치의 합이다 (발산·중단으로 멈춘 에포크는 멈춘 배치까지 포함 · 표에 (불완전) 표시).")
    tm = res["times_seconds"]
    L.append(f"  참고 (순수 학습 밖): 컴파일 {tm['compile_s']:.2f}초 · 검산 {tm['checks_s']:.2f}초 · 워밍업 {tm['warmup_s']:.2f}초 · 속도 측정 {tm['bench_s']:.2f}초 · "
             f"검증 평가 {tm['val_eval_s']:.2f}초 · 진단 {tm['diag_s']:.2f}초 · 테스트 {tm['test_eval_s']:.2f}초 · 프로그램 전체 {fmt_s(tm['program_elapsed'])}")
    # 검산
    cs = res["checks"]["summary"]
    L.append(f"\n[검산] 통과 {cs['passed']}/{cs['total']}" + (f" · 실패 {cs['failed']}" if cs["failed"] else "") + (f" · 경고 {cs['warnings']}" if cs["warnings"] else ""))
    groups: dict[str, list[int]] = {}
    for g in ("input", "split_init", "examples", "first_batch", "integrity", "first_step"):
        for c in res["checks"][g]:
            x = groups.setdefault(c["group"], [0, 0])
            x[0] += c["status"] == "통과"
            x[1] += 1
    L.append("  " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()))
    fb = res.get("first_batch")
    if fb:
        L.append(f"  첫 배치 (인덱스 앞 5 개 {fb['batch_indices_first5']} · 정답 {fb['correct']}/{fb['batch_n']}) 참고값 — 실제 계산값과 함께 기록 (대입하지 않음):")
        for r in fb["references"]:
            L.append(f"    {r['name']}: 요청서 {r['reference']:.15g} · 계산 {r['computed']:.15g} · 절대 차 {fmt_g(r['abs_diff'])} → {r['status']}")
        L.append("  A 전달 순서 (원본 W 기준 차 / 갱신 후 W 로 전파했다면의 차): " + " · ".join(
            f"{k} {fmt_g(v['vs_original_W'])} / {fmt_g(v['vs_updated_W'])}" for k, v in fb["order_check"].items()))
    for g in ("input", "split_init", "examples", "first_batch", "integrity", "first_step"):
        for c in res["checks"][g]:
            if c["status"] != "통과":
                L.append(f"  {c['status']}: [{c['group']}] 조건 {c['condition']} · 층 {c['layer']} · {c['name']} — {c.get('detail', '')}"
                         + (f" · 최대 절대 차 {fmt_g(c.get('max_abs_diff'))}" if c.get("max_abs_diff") is not None else ""))
    bcw = res.get("B_vs_C_selected_weights")
    if bcw:
        L.append(f"  참고: B·C 선택 모델 (에포크 {bcw['B_epoch']} · {bcw['C_epoch']}) 가중치 최대 차 " + " · ".join(f"{k} {fmt_g(v)}" for k, v in bcw["max_abs_diff"].items())
                 + " (두 방식은 수학적으로 같고 합산 순서만 다르다 · 선택 에포크가 다르면 직접 비교가 아니다)")
    L += diag_section(ex)
    L.append("\n[행렬곱 횟수 — 논리적 밀집 행렬곱, 한 배치당] 순전파 4 · 가중치 갱신 4 · 층간 역전달 A 6 / B 12 / C 3 → 합계 A 14 · B 20 · C 11.")
    L.append("  이 횟수만으로 실행 시간이나 실제 연산량 감소율을 추정하지 않는다. 밀집 BLAS 는 0 인 원소도 계산하고, 시간은 W1 갱신·순전파 같은 공통 비용과")
    L.append("  행렬 크기·메모리 접근·함수 호출 비용에 좌우된다. 위의 시간은 모두 실제 측정값이다.")
    L.append("\n[한계]")
    L.append(f"  · 한 seed · 한 번의 실행 · {EPOCHS} 에포크 · 이 컴퓨터 (CPU 단일 스레드 · float64) 에서 관찰한 결과다. 다른 seed·에포크 수·하드웨어로 일반화하지 않는다.")
    L.append("  · 시간은 같은 프로세스에서 순서를 돌려 가며 쟀지만 운영체제·캐시·전력 상태의 영향을 받는다. 작은 시간 차이는 측정 변동 범위 (속도 측정의 Q1~Q3) 와 함께 본다.")
    L.append("  · 정확도 차이는 단일 실행의 차이라 통계적 유의성을 판단하지 않았다.")
    L.append("  · B 와 C 는 수학적으로 같은 갱신이라 정확도가 거의 같아야 하며, 차이는 합산 순서·ReLU 경계에서 쌓인 부동소수점 차이다.")
    L.append("  · 진단은 검증 세트 앞 256 장 한 묶음의 측정이다.")
    return "\n".join(L) + "\n"


# ======================================================================
# 메뉴
# ======================================================================
def run_comparison() -> int:
    t_program = time.perf_counter_ns()
    say(f"\n[설정] DIMS {DIMS} · ETA {ETA} · SEED {SEED} · BATCH {BATCH} · EVAL_BATCH {EVAL_BATCH} · EPOCHS {EPOCHS} · "
        f"WARMUP {WARMUP_BATCHES} · BENCH {BENCH_BATCHES}×{BENCH_ROUNDS} · float64 · 단일 스레드")
    say(f"[환경] Python {sys.version.split()[0]} · NumPy {np.__version__} · SciPy {scipy.__version__} · Numba {numba.__version__}")
    say("[데이터] MNIST 공식 IDX gzip 네 파일을 찾는다 (읽기만 한다, 내려받지 않는다)")
    try:
        files, tried = locate_mnist()
        if files is None:
            say("\n[데이터 없음] 아래 폴더에서 MNIST 파일을 찾지 못했다:")
            for t in tried:
                say(f"    {t}")
            say("  필요한 파일 (네 개 모두 같은 폴더): " + ", ".join(IDX_NAMES.values()))
            say(f"  위 폴더 중 하나 (예: {script_dir() / 'mnist_cach' / 'MNIST' / 'raw'}) 에 넣고 다시 실행한다. 결과 폴더를 만들지 않았다.")
            return 1
        t0 = time.perf_counter()
        data = load_mnist(files)
        say(f"  {data['source']['folder']} · train {len(data['y']):,} · test {len(data['t']):,} · 읽기 {time.perf_counter() - t0:.1f}초 · "
            f"공식 MNIST 여부: {'예' if data['standard'] else '아니오'} ({data['standard_reason']})")
    except DataError as exc:
        say(f"\n[데이터 오류] {exc}\n  결과 폴더를 만들지 않았다.")
        return 1
    except KeyboardInterrupt:
        say("\n[중단] 데이터 준비 중 Ctrl+C — 결과 폴더를 만들지 않았다.")
        return 1
    try:
        ex = Experiment(data, t_program)
    except OSError as exc:
        say(f"\n[저장 위치 오류] {script_dir() / 'runs_v27'} 에 결과 폴더를 만들 수 없다 ({exc}). .py 를 쓰기 가능한 폴더로 옮겨 다시 실행한다.")
        return 1
    try:
        return ex.run()
    except KeyboardInterrupt:
        say("\n[중단] 저장 중 Ctrl+C — 결과 폴더에 일부만 남았을 수 있다.")
        return 1


def interactive_menu() -> int:
    say(f"\n{PROGRAM} {VERSION} — MNIST 단순 FCL (784 → 128 → 64 → 32 → 10) · 역방향 전달 규칙 비교")
    say("  1. MNIST 부호별 P·N 전용 전달 / 기존 V26 / 표준 BP 정확도·시간 비교 (Enter)")
    say("  0. 종료")
    while True:
        try:
            c = input("선택: ").strip()
        except EOFError:
            return 0
        except KeyboardInterrupt:
            say("")
            return 0
        if c in ("", "1"):
            return run_comparison()
        if c == "0":
            return 0
        say("  1 (또는 Enter) 이나 0 을 입력한다.")


def main() -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(errors="replace")                           # type: ignore[union-attr]
    if sys.version_info < (3, 9):
        say("Python 3.9 이상이 필요하다.")
        return 2
    if _IMPORT_ERRORS:
        missing = [k for k in ("numpy", "scipy", "numba") if k in _IMPORT_ERRORS]
        say("[패키지 없음] 이 프로그램에는 NumPy · SciPy · Numba 가 모두 필요하다. 자동으로 설치하지 않는다.")
        for k in missing:
            say(f"  {k}: {_IMPORT_ERRORS[k]}")
        say(f"  현재 인터프리터 ({sys.executable}) 에 설치하는 명령:")
        say(f"    \"{sys.executable}\" -m pip install {' '.join(missing)}")
        say("  PyCharm 에서는 File → Settings → Project → Python Interpreter 의 + 버튼으로 같은 패키지를 설치해도 된다.")
        if "numba" in missing and "numpy" not in missing:
            say("  Numba 가 설치돼 있는데도 이 안내가 나오면 위 오류 문장의 NumPy·Python 지원 버전을 확인한다 (Numba 는 지원하는 NumPy 범위가 정해져 있다).")
        return 2
    return interactive_menu()


if __name__ == "__main__":
    sys.exit(main())
