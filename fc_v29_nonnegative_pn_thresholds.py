#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fc_v29_nonnegative_pn_thresholds.py (버전 29.0.0)

MNIST 단순 완전연결망 (784 → 128 → 64 → 32 → 10 → softmax, 편향 없음) 에서 순전파 연결 강도 W 의 하한을 0 으로 두고
교정 신호를 강화 P 와 약화 N (둘 다 0 이상) 으로 나눠 보내는 학습을 발화 임계값 규칙 세 가지로 실행하고, 기존 V26 표준 역전파와 비교한다.
  A  NONNEG_ZERO   W1~W4 ≥ 0 · 은닉층 θ = 0
  B  NONNEG_FIXED  W1~W4 ≥ 0 · 뉴런별 양의 θ0 (학습 표본 CAL_N = 1,024 장에서 층별 THETA_QUANTILE = 30% 분위수) 를 끝까지 유지
  C  NONNEG_ADAPT  W1~W4 ≥ 0 · B 와 같은 θ0 에서 시작해 매 배치의 모든 W 갱신 뒤 θ ← max(0, θ + THETA_LR·θ0·(r − TARGET_RATE))
                   (기본 THETA_LR 0.01 · TARGET_RATE 0.70 · r = 그 배치 순전파의 뉴런별 발화 비율)
  D  BP_BLAS       기존 V26 표준 역전파 · 양수·음수 가중치 · 일반 ReLU (θ 없음)
  순전파 H_l = max(H_(l−1)·W_lᵀ − θ_l, 0), logits = H3·W4ᵀ, 안정된 softmax, D4 = onehot − prob (출력에는 임계값·ReLU·클리핑 없음).
  A·B·C: P4 = max(D4, 0), N4 = max(−D4, 0) 을 별개의 배열로 두고 l = 4 → 1 마다
    ① l > 1 이면 갱신 전 W_l 로 P_prev = (P_l·W_l)⊙H_(l−1), N_prev = (N_l·W_l)⊙H_(l−1) (간선 기여량 H_(l−1)[k,i]·W_l[j,i] 로 두 채널을 각각 전달)
    ② 그 뒤 U_l = P_l − N_l 로 W_l += (η_l/b)·U_lᵀ·H_(l−1) 를 SciPy BLAS dgemm 으로 제자리 누적하고 곧바로 W_l ← max(W_l, 0) 을 한 번 적용.
    0 이 된 간선도 배열에 남아 다시 양수가 될 수 있다 (영구 삭제·최소 양수 강제 없음). W1 은 갱신만 하고 픽셀로 보내지 않는다.
  D: D_prev = (D_l·W_l)⊙(H_(l−1) > 0), W_l += (η_l/b)·D_lᵀ·H_(l−1) (0 하한 없음).
  A·B·C 는 발화 임계값 규칙만 다르다. D 와 A~C 는 가중치 제약 · 초기화 · 전달 규칙이 함께 달라 D 와의 차이를 한 요인으로 돌리지 않는다.

[필요] Python 3.9 이상 · NumPy · SciPy · Numba. 어떤 패키지도 자동으로 설치하지 않는다 (없으면 현재 인터프리터용 설치 명령을 안내하고 끝낸다).
[실행] PyCharm 에서 인자 없이 Run → 메뉴 1 (또는 Enter). 그 뒤에는 묻지 않고 데이터 확인 → 초기화·임계값 산출 → 수식 검산 → 워밍업 →
       속도 측정 → 네 방식 본 학습·검증 → 최종 테스트 → 결과 저장·ZIP 까지 진행한다. 0 은 즉시 종료. 끝날 때 입력을 기다리지 않는다.
[MNIST] 읽기만 한다 (내려받지 않는다). 공식 IDX gzip 네 파일이 모두 있는 첫 폴더를 쓴다:
       .py 옆 mnist_cach\\MNIST\\raw → C:\\Users\\ginok\\PyCharmMiscProject\\mnist_cach\\MNIST\\raw → .py 가 있는 폴더.
       찾지 못하면 확인한 경로와 필요한 파일명을 안내하고 끝낸다. 임의 자료로 대신 학습하지 않는다.
[결과] .py 옆 runs_v29\\run_YYYYMMDD_HHMMSS_ffffff\\ (summary_ko.txt · results.json · history.csv · benchmark.csv · batches.csv · signals.csv ·
       connections.csv · test_predictions.csv · 비유한 값이 나왔을 때만 failure_trace.csv · 실행한 .py 사본) 와 그 옆 같은 이름의 ZIP.
       기존 결과를 덮어쓰지 않는다.
[진단] 모두 시간 측정 밖: 배치마다 갱신 전 CE · 최대 |logit| · 최대 점수 차 · H1~H3 최댓값 · 층별 발화 뉴런이 없는 표본 수 · 갱신된 W 의 유한성과
       최대 |W| · (A~C) 층별 양수→0 · 0→양수 전환 건수 · 하한 직전 값의 유한성 확인. 시작 전 · 첫 에포크 100 배치마다 · 매 에포크 끝에 검증 세트 앞 256 장으로
       발화 비율 · 한 번도 발화하지 않은 뉴런 · θ · W · P·N 상쇄율 · BP 대비 수정 방향 · 특징 구분력 (코사인) 을 재고, 매 에포크 끝 전체 검증 10,000 장으로
       예측 쏠림 · H3 가 모두 0 인 이미지 · 출력 점수가 모두 같은 이미지를 센다. NaN·Inf 가 나오면 그 방식만 멈추고 마지막 100 배치 구간을 다시 계산해
       처음 비유한 값이 나온 연산을 남긴다. 큰 유한값과 발화 정지는 경고로만 남기고 학습 규칙을 바꾸지 않는다.
[작성 시 확인] 합성 IDX 자료 (공식 MNIST 아님) · Linux · Python 3.13 · NumPy 2.5 · SciPy 1.18 · Numba 0.68 에서 한 것만 적는다.
  · 문법: Python 3.11 · 3.12 · 3.13 컴파일과 3.9 문법 기준 구문 분석 통과 · 정의되지 않은 이름 없음.
  · 부록 대조: 요청서 부록 코드 원문 (init_bp · init_positive · calibrate · forward · loss · pn_nonnegative · adapt · bp_blas) 과
    이 파일의 학습 경로를 네 방식 각 300 배치 돌려 W · θ · 배치 CE 가 비트 단위로 같음.
  · 프로그램 검산 141 개 (부록 예제 · 차원 · 간선별 합산 대조 · 하한과 복구 · θ 적응 값 · 제자리 갱신과 메모리 공유 · 방식 간 독립 ·
    W4 이동 보존 · 재현 계산 = 본 학습) 모두 통과. 일부러 망가뜨린 사본 34 개 (H 대신 마스크 · 하한 누락 · 표본별 하한 · 갱신 뒤 전달 ·
    P·N 뒤바꿈 · P − N 대신 P · 배치 평균 누락 · 사본에 갱신 · θ 공유 · 적응 부호·기준 · 분위수 방식 · 워밍업·측정이 원본 W 사용 ·
    방식 간 W 공유 · 에포크 순서 등) 은 모두 이 검산이 잡아 학습 전에 멈췄다.
  · 오류 경로: 패키지 없음 · MNIST 없음 · 손상 IDX 4 종 · 메뉴 0 · 잘못된 입력 · 입력 끝 · 속도 측정 / 본 학습 / 발산 뒤 Ctrl+C ·
    입력 +Inf · ReLU 에 가려지는 −Inf · D 만 NaN · 상한 확인 범위 초과 (정밀 확인 전환).
  · 기본 설정 (10 에포크 · 300 배치 × 12 라운드) 전체 실행 1 회를 합성 자료로 끝까지 (검산 141/141 · 저장 · ZIP).
  · 하지 않은 것: 공식 MNIST 실행 (요청서 첫 배치 참고값 대조는 공식 MNIST 에서만 적용) · Windows · PyCharm 실행 ·
    Python 3.9 · 3.10 실제 실행. 정확도·시간은 실행 전에 예측하지 않는다.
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
CAL_N = 1024
THETA_QUANTILE = 0.30
TARGET_RATE = 0.70
THETA_LR = 0.01
INIT_LOG_SIGMA = 2.5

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

VERSION = "29.0.0"
PROGRAM = "fc_v29_nonnegative_pn_thresholds"
MATS = ("W1", "W2", "W3", "W4")               # W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32] — W_l[j,i] 는 이전 층 i → 현재 층 j
METHODS = ("A", "B", "C", "D")
PN_METHODS = ("A", "B", "C")                  # 비음수 W · P·N 두 채널 학습
NAMES = {"A": "NONNEG_ZERO", "B": "NONNEG_FIXED", "C": "NONNEG_ADAPT", "D": "BP_BLAS"}
THETA_RULES = {"A": "θ = 0 (세 은닉층 모두)",
               "B": "θ = θ0 고정 (학습 중 바꾸지 않음)",
               "C": "θ0 에서 시작 · 매 학습 배치의 모든 W 갱신 뒤 θ ← max(0, θ + THETA_LR·θ0·(r − TARGET_RATE)), r = 그 배치 순전파의 뉴런별 발화 비율",
               "D": "임계값 없음 (일반 ReLU)"}
RULES = {m: ("W1~W4 ≥ 0 · P_prev = (P·W)⊙H_prev, N_prev = (N·W)⊙H_prev · W ← max(0, W + (η/b)·(P − N)ᵀ·H_prev) · " + THETA_RULES[m])
         for m in PN_METHODS}
RULES["D"] = "부호 있는 W · D_prev = (D·W)⊙(H_prev > 0) · W += (η/b)·Dᵀ·H_prev · 0 하한 없음 (V26 BP_blas)"
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")     # 속도 측정 12 라운드 = 네 순서 × 3 순환 · 본 학습 에포크별 실행 순서도 이 순서를 순환
N_TRAIN_ALL, N_TEST, N_VAL = 60000, 10000, 10000
TOL = 1e-12                                   # 검산 허용 오차 (최대 절대 차)
REF_RTOL, REF_ATOL = 1e-9, 1e-12              # 첫 배치 참고값 대조 (환경별 미세 차이 허용 · 불일치는 경고)
THETA_REF_TOL = 0.5e-8 + 1e-12                # 요청서의 θ0 평균 참고값은 소수 8 자리로 반올림된 값 — 반올림 폭의 절반까지 일치로 본다
DIAG_N = 256                                  # 진단용 고정 검증 표본 수 (검증 세트 앞 256 장)
DEFAULT_IDX_DIR = r"C:\Users\ginok\PyCharmMiscProject\mnist_cach\MNIST\raw"
IDX_NAMES = {"x_train": "train-images-idx3-ubyte.gz", "y_train": "train-labels-idx1-ubyte.gz",
             "x_test": "t10k-images-idx3-ubyte.gz", "y_test": "t10k-labels-idx1-ubyte.gz"}
# 공식 MNIST 의 클래스별 수 — 첫 배치 참고값을 대조할 자료인지 정할 때만 쓴다
MNIST_TRAIN_COUNTS = (5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949)
MNIST_TEST_COUNTS = (980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009)
# 요청서 5 절의 첫 배치 참고값 — 실제 계산값과 함께 기록만 한다 (계산 결과로 대입하지 않는다 · 합격 기준 아님)
FIRST_IDX_REF = (12157, 5407, 29337, 58992, 2150)
FIRST_BATCH_REF = (("A_ce", "A 갱신 전 평균 CE", 2.30324130955247),
                   ("A_P3", "A sum(P3)", 0.184658408464), ("A_N3", "A sum(N3)", 0.195178043043),
                   ("B_ce", "B·C 갱신 전 평균 CE", 2.30291586954893),
                   ("B_P3", "B·C sum(P3)", 0.0519083078764), ("B_N3", "B·C sum(N3)", 0.0572037080290),
                   ("D_ce", "D 갱신 전 평균 CE", 2.30258028901294))
THETA_MEAN_REF = (0.08199852, 0.02636514, 0.00662483)   # B·C 초기 θ0 평균 H1·H2·H3 (반올림한 참고값)
# 진단 (요청서 7 절) — 모두 시간 측정 밖 · 가중치·임계값·순서·학습률·모델 선택에 영향 없음
DIAG_EVERY = 100                              # 첫 에포크에서 고정 검증 표본 진단 간격 (배치)
SNAP_EVERY = 100                              # 발산 재현용 W·θ 사본을 남기는 구간 (배치)
LARGE_FINITE = 1e6                            # 큰 유한값 경고 기준 (최대 |logit| · H 최댓값 · W 최댓값) — 읽기 기준이며 학습을 멈추지 않는다
PRE_LIMIT = 1e300                             # 하한 직전 값 확인: 갱신량 상한이 이 값보다 작으면 하한 직전 W 는 유한함이 보장된다
CONCENTRATION_WARN = 0.5                      # 전체 검증 예측이 한 숫자에 이 비율 이상 몰리면 경고
# 한 배치당 논리적 밀집 행렬곱 횟수 (요청서 6 절) — 이 횟수로 실행 시간이나 실제 연산량을 추정하지 않는다
MATMUL_COUNTS = {m: {"forward": 4, "update": 4, "transfer": 6, "total": 14} for m in PN_METHODS}
MATMUL_COUNTS["D"] = {"forward": 4, "update": 4, "transfer": 3, "total": 11}


# ======================================================================
# 공통 도구
# ======================================================================
class V29Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류."""


class DataError(V29Error):
    """MNIST 파일을 찾지 못했거나 형식이 맞지 않는다."""


class CheckFailed(V29Error):
    """검산·무결성 실패 — 실패 항목을 저장하고 학습하지 않거나 (학습 중이면) 멈춘다. status 는 결과에 남길 상태 문구."""

    def __init__(self, msg: str, status: str = "미완료 — 학습 전 검산 실패 (본 학습 안 함)") -> None:
        super().__init__(msg)
        self.status = status


class NonFinite(V29Error):
    """학습·평가 중 유한하지 않은 값 — 방식·에포크·배치·감지 위치·원인을 기록한다."""

    def __init__(self, method: str, epoch: Any, batch: Any, cause: str, detected: str | None = None) -> None:
        super().__init__(f"{method} {NAMES.get(method, '')} · 에포크 {epoch} · 배치 {batch}: {cause}")
        self.record = {"method": method, "name": NAMES.get(method), "epoch": epoch, "batch": batch, "cause": cause, "kind": "수치 발산",
                       "detected_in": detected}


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
    if isinstance(o, float) and not math.isfinite(o):     # JSON 은 NaN·Inf 를 표현하지 못해 null 로 둔다 (CSV 에는 nan·inf 로 남는다)
        return None
    return o


def csv_cell(v: Any) -> Any:
    """CSV 칸: None → 빈 칸 (결측) · NaN·Inf → nan·inf·-inf (계산된 비유한 값) · 목록·사전 → JSON 문자열."""
    if v is None:
        return ""
    if np is not None:
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            v = float(v)
    if isinstance(v, float) and not math.isfinite(v):
        return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(jsonable(v), ensure_ascii=False)
    return v


def g10(x: Any) -> str:
    """배치 기록용 짧은 표기 (유효숫자 10 자리) — 비유한 값은 nan·inf 로."""
    if x is None:
        return ""
    x = float(x)
    if not math.isfinite(x):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    return f"{x:.10g}"


def write_bytes(path: Path, data: bytes) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def write_json(path: Path, obj: Any) -> None:
    write_bytes(path, (json.dumps(jsonable(obj), ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def write_text(path: Path, text: str) -> None:
    write_bytes(path, text.encode("utf-8"))


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """utf-8-sig CSV (Excel 에서 한글이 깨지지 않게). None 은 빈 칸 (결측) · NaN·Inf 는 nan·inf."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(list(header))
    for r in rows:
        w.writerow([csv_cell(v) for v in r])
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
            "note": "순전파·P·N 전달·BP 전달 행렬곱은 NumPy (@), 가중치 갱신은 네 방식 모두 SciPy BLAS dgemm 제자리 누적. 같은 연산에는 같은 함수를 쓴다."}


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
# 분할 · 순서 · D 초기값 (V26 과 같은 규칙 — 요청서 2 절·부록)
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


def init_bp() -> list[np.ndarray]:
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


def clone_th(theta: Sequence[np.ndarray] | None) -> list[np.ndarray] | None:
    """임계값 목록의 깊은 복사 (A·D 처럼 임계값이 없으면 None)."""
    return None if theta is None else [t.copy() for t in theta]


def state_hash(ws: Sequence[np.ndarray], th: Sequence[np.ndarray] | None = None) -> str:
    """W (와 θ) 의 내용 해시 — 평가·진단·검산 전후 무결성 비교용."""
    return sha256_array(*ws, *(th or []))


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) if np.asarray(a).size else 0.0


def shares_any(xs: Sequence[np.ndarray], zs: Sequence[np.ndarray]) -> int:
    """두 배열 목록 사이에서 메모리를 공유하는 쌍의 수."""
    return sum(bool(np.shares_memory(x, z)) for x in xs for z in zs)


# ======================================================================
# 핵심 계산 — 부록 함수 (초기화 · 임계값 · 순전파 · 손실 · P·N 전달 · 제자리 갱신 · BP · 적응)
# ======================================================================
def init_positive(w4: np.ndarray) -> list[np.ndarray]:
    """A·B·C 공통 초기값 (부록 init_positive). W1~W3: 층마다 default_rng([SEED, 29, l]) 의 로그정규 (0, INIT_LOG_SIGMA) 양수 난수 —
    행마다 다른 값 — 를 만들고 행 합만 1 로 맞춘다. W4: D 의 초기 W4 각 열 i 에 c_i = max(0, −min_j W4[j,i]) 를 열 전체에 더한다."""
    ws = []
    for l in range(3):
        a, b = DIMS[l:l + 2]
        rng = np.random.default_rng([SEED, 29, l])
        w = rng.lognormal(mean=0., sigma=INIT_LOG_SIGMA, size=(b, a))
        w /= w.sum(axis=1, keepdims=True)
        ws.append(w)
    ws.append(w4 - np.minimum(w4.min(axis=0, keepdims=True), 0.))
    return ws


def quantile_linear(z: np.ndarray, q: float) -> np.ndarray:
    """열별 분위수 (선형 보간 = method='linear')."""
    try:
        return np.quantile(z, q, axis=0, method="linear")
    except TypeError:                                                       # NumPy 1.22 미만 (method 인자 없음) — 같은 선형 보간
        return np.quantile(z, q, axis=0, interpolation="linear")


def calibrate(ws: Sequence[np.ndarray], x: np.ndarray) -> list[np.ndarray]:
    """부록 calibrate: 층마다 Z = H_prev·Wᵀ → θ0 = max(1e-8, 열별 THETA_QUANTILE 분위수) → H = max(Z − θ0, 0) 을 다음 층에 넘긴다 (W 는 읽기만)."""
    theta = []
    for w in ws[:3]:
        z = x @ w.T
        t = np.maximum(quantile_linear(z, THETA_QUANTILE), 1.e-8)
        theta.append(t)
        x = np.maximum(z - t, 0.)
    return theta


def forward(ws: Sequence[np.ndarray], x: np.ndarray, theta: Sequence[np.ndarray] | None = None) -> tuple[list[np.ndarray], np.ndarray]:
    """부록 forward: H0 = X, H_l = max(H_(l−1)·W_lᵀ − θ_l, 0) (θ 가 None 이면 빼지 않음), logits = H3·W4ᵀ (출력에는 임계값·ReLU 없음)."""
    h = [x]
    for l, w in enumerate(ws[:3]):
        z = h[-1] @ w.T
        if theta is not None:
            z -= theta[l]
        np.maximum(z, 0., out=z)
        h.append(z)
    return h, h[-1] @ ws[3].T


def loss(logits: np.ndarray, y: np.ndarray) -> tuple[Any, np.ndarray]:
    """안정된 softmax · 평균 교차엔트로피 · D4 = onehot(y) − prob."""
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

    @njit(fastmath=False, parallel=False)
    def scan_w(w):                                                          # pragma: no cover
        """W 한 번 훑기: (비유한 개수, 정확히 0 인 개수, 최댓값, 최솟값) — 비유한 원소는 최댓값·최솟값에서 뺀다."""
        n_bad = 0
        n_zero = 0
        wmax = -np.inf
        wmin = np.inf
        for j in range(w.shape[0]):
            for i in range(w.shape[1]):
                v = w[j, i]
                if not (v - v == 0.0):
                    n_bad += 1
                    continue
                if v == 0.0:
                    n_zero += 1
                if v > wmax:
                    wmax = v
                if v < wmin:
                    wmin = v
        return n_bad, n_zero, wmax, wmin

    @njit(fastmath=False, parallel=False)
    def scan_edges(w, prev):                                                # pragma: no cover
        """scan_w 와 같고, 직전 배치 뒤의 W > 0 마스크 prev 와 비교해 양수→0 · 0→양수 전환을 센 뒤 prev 를 지금 상태로 바꾼다."""
        n_bad = 0
        n_zero = 0
        p2z = 0
        z2p = 0
        wmax = -np.inf
        wmin = np.inf
        for j in range(w.shape[0]):
            for i in range(w.shape[1]):
                v = w[j, i]
                pos = v > 0.0
                if prev[j, i]:
                    if v == 0.0:
                        p2z += 1
                elif pos:
                    z2p += 1
                prev[j, i] = pos
                if not (v - v == 0.0):
                    n_bad += 1
                    continue
                if v == 0.0:
                    n_zero += 1
                if v > wmax:
                    wmax = v
                if v < wmin:
                    wmin = v
        return n_bad, n_zero, wmax, wmin, p2z, z2p
else:
    def relu_mask(d, h):                                                    # type: ignore[misc]
        raise V29Error("Numba 가 없어 relu_mask 를 쓸 수 없다")

    def scan_w(w):                                                          # type: ignore[misc]
        raise V29Error("Numba 가 없어 scan_w 를 쓸 수 없다")

    def scan_edges(w, prev):                                                # type: ignore[misc]
        raise V29Error("Numba 가 없어 scan_edges 를 쓸 수 없다")


def accumulate(c: np.ndarray, a: np.ndarray, b: np.ndarray, scale: float = 1., trans_b: int = 0) -> None:
    # Inputs are F-contiguous views. C must share its storage with the target.
    out = dgemm(scale, a, b, beta=1., c=c, trans_b=trans_b, overwrite_c=1)
    if out is not c and not np.shares_memory(c, out):
        raise RuntimeError("BLAS did not accumulate in place")


def update(w: np.ndarray, h: np.ndarray, delta: np.ndarray, eta: float) -> None:
    # W.T += (eta / b) * H.T @ delta
    accumulate(w.T, h.T, delta.T, eta / len(delta), 1)


def pn_transfer(w: np.ndarray, h: np.ndarray, p: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P_prev = (P·W)⊙H_prev, N_prev = (N·W)⊙H_prev — 간선 기여량 T[k,j,i] = H_prev[k,i]·W[j,i] (W ≥ 0, H ≥ 0) 를 두 채널에 각각 곱해 합한 것.
    3 차원 T 를 만들지 않고 행렬곱 두 번과 H_prev 원소별 곱 한 번 (제자리). W·H·P·N 원본은 바꾸지 않는다 (부록 pn_nonnegative 의 전달 부분)."""
    pp = p @ w
    nn = n @ w
    pp *= h
    nn *= h
    return pp, nn


def floor_nonneg(w: np.ndarray) -> None:
    """0 하한 W ← max(W, 0) (제자리 · 갱신 직후 배치당 한 번)."""
    np.maximum(w, 0., out=w)


def pn_nonnegative(ws: Sequence[np.ndarray], hs: Sequence[np.ndarray], d: np.ndarray, cap: dict[Any, Any] | None = None) -> list[np.ndarray]:
    """A·B·C 의 역방향 (부록 pn_nonnegative): P4 = max(D4, 0), N4 = max(−D4, 0) → l = 4 → 1 마다
    ① l > 1 이면 갱신 전 W_l 로 P_prev·N_prev 를 먼저 완성 ② 수명이 끝난 P 버퍼에 U = P − N 을 만들고 W_l += (η/b)·Uᵀ·H_(l−1) 를 dgemm 으로
    제자리 누적한 뒤 곧바로 0 하한. 반환: 실제 갱신에 쓴 U 배열 목록 [U4, U3, U2, U1] (시간 측정 밖의 유한성·상한 확인용 — 복사하지 않는다).
    cap 은 검산 전용 (P·N 사본과 하한 직전 W 사본) — 시간 측정과 본 학습에서는 None."""
    p, n = np.maximum(d, 0.), np.maximum(-d, 0.)
    us = []
    for l in (3, 2, 1, 0):
        w, h = ws[l], hs[l]
        if l:
            pp, nn = pn_transfer(w, h, p, n)
            if cap is not None:
                cap[l] = (pp.copy(), nn.copy())
        np.subtract(p, n, out=p)
        update(w, h, p, ETA[l])
        if cap is not None:
            cap[("pre", l)] = w.copy()
        floor_nonneg(w)
        us.append(p)
        if l:
            p, n = pp, nn
    return us


def bp_transfer(w: np.ndarray, h: np.ndarray, d: np.ndarray) -> np.ndarray:
    """D 의 층간 전달 D_prev = (D·W)⊙(H_prev > 0) (부록 bp_blas 의 두 줄 — 검산·진단이 같은 함수를 부르도록 분리)."""
    prev = d @ w
    relu_mask(prev, h)
    return prev


def bp_blas(ws: Sequence[np.ndarray], hs: Sequence[np.ndarray], d: np.ndarray, cap: dict[int, Any] | None = None) -> None:
    """D (V26 BP_blas): l = 4 → 1 — l > 1 이면 갱신 전 W 로 D_prev 를 먼저 만든 뒤 W_l += (η/b)·Dᵀ·H 를 제자리 누적 (0 하한 없음)."""
    for l in (3, 2, 1, 0):
        w, h = ws[l], hs[l]
        if l:
            prev = bp_transfer(w, h, d)
            if cap is not None:
                cap[l] = prev.copy()
        update(w, h, d, ETA[l])
        if l:
            d = prev


def adapt(theta: Sequence[np.ndarray], theta0: Sequence[np.ndarray], hs: Sequence[np.ndarray]) -> None:
    # C only, once after this training batch, using its original forward pass.
    for t, t0, h in zip(theta, theta0, hs[1:]):
        r = (h > 0.).mean(axis=0)
        t += THETA_LR * t0 * (r - TARGET_RATE)
        np.maximum(t, 0., out=t)


# ----------------------------------------------------------------------
# 모델 상태 · 한 학습 단계
# ----------------------------------------------------------------------
def make_model(m: str, W: Sequence[np.ndarray], th0: Sequence[np.ndarray]) -> dict[str, Any]:
    """방식별 모델 상태: W 깊은 복사 · θ (B·C 는 θ0 의 독립 복사본, A·D 는 None) · θ0 (C 만 — 적응식이 읽는 독립 복사본)."""
    return {"m": m, "W": clone(W), "th": clone_th(th0) if m in ("B", "C") else None, "th0": clone_th(th0) if m == "C" else None}


def back_pn(model: dict[str, Any], hs: Sequence[np.ndarray], d: np.ndarray) -> list[np.ndarray] | None:
    return pn_nonnegative(model["W"], hs, d)


def back_pn_adapt(model: dict[str, Any], hs: Sequence[np.ndarray], d: np.ndarray) -> list[np.ndarray] | None:
    us = pn_nonnegative(model["W"], hs, d)
    adapt(model["th"], model["th0"], hs)
    return us


def back_bp(model: dict[str, Any], hs: Sequence[np.ndarray], d: np.ndarray) -> list[np.ndarray] | None:
    bp_blas(model["W"], hs, d)
    return None


BACKWARD: dict[str, Callable[..., list[np.ndarray] | None]] = {"A": back_pn, "B": back_pn, "C": back_pn_adapt, "D": back_bp}


def train_step(model: dict[str, Any], x: np.ndarray, y: np.ndarray, backward: Callable[..., list[np.ndarray] | None]
               ) -> tuple[float, int, int, list[np.ndarray], np.ndarray, list[np.ndarray] | None]:
    """배치 입력을 준비한 뒤 t0 → 순전파 (θ 포함)·평균 CE·D4 → t1 → 역방향 전달·전체 W 갱신 (A~C: P·N 분리 · H 곱 · P − N · 0 하한,
    C: 임계값 적응까지) → t2. 반환: (평균 CE, t1 − t0, t2 − t1, H0~H3, logits, U 목록 또는 None) — 통계는 t2 뒤 (시간 측정 밖) 에서만."""
    ws, th = model["W"], model["th"]
    clock = time.perf_counter_ns
    t0 = clock()
    hs, logits = forward(ws, x, th)
    ce, d4 = loss(logits, y)
    t1 = clock()
    us = backward(model, hs, d4)
    t2 = clock()
    return float(ce), t1 - t0, t2 - t1, hs, logits, us


# ----------------------------------------------------------------------
# 시간 측정 밖의 배치 확인 — 유한성 · 가려질 수 있는 비유한 값의 상한 · 발화 · W 상태
# ----------------------------------------------------------------------
def init_wstate(model: dict[str, Any], edges: bool) -> None:
    """모델의 W 를 한 번 훑어 다음 배치의 상한 확인에 쓸 최댓값·최솟값 (와 edges 면 W > 0 마스크) 을 만든다."""
    model["wstat"] = []
    model["prev"] = [np.ascontiguousarray(w > 0.) for w in model["W"]] if edges else None
    for w in model["W"]:
        n_bad, n_zero, wmax, wmin = scan_w(w)
        model["wstat"].append((float(wmax), float(wmin), int(n_zero), int(n_bad)))


def forward_bound(h_prev: np.ndarray, wabs: float, thmax: float) -> float:
    """ReLU 직전 Z = H_prev·Wᵀ − θ 의 크기 상한: max_k Σ_i |H_prev[k,i]| · max|W| + max θ (절댓값을 써서 입력의 부호와 관계없이 성립 ·
    H_prev 에 NaN·±Inf 가 있으면 상한도 NaN·Inf 가 되어 '확인 범위 초과' 로 처리된다)."""
    return float(np.abs(h_prev).sum(axis=1).max()) * wabs + thmax


def update_bound(u: np.ndarray, h: np.ndarray, wmax: float, eta: float) -> float:
    """0 하한 직전 W + (η/b)·Uᵀ·H 의 크기 상한 (W ≥ 0): S = Σ_k max_j |U_kj|·max_i |H_ki| 일 때 max(S, max W + (η/b)·S).
    BLAS 가 α 를 곱하기 전의 합 (≤ S) 과 중간 합도 함께 덮는다."""
    s = float(np.abs(u).max(axis=1) @ np.abs(h).max(axis=1))
    return max(s, wmax + eta / len(u) * s)


def exact_prefloor(w_before: np.ndarray, h: np.ndarray, u: np.ndarray, eta: float, w_after: np.ndarray | None) -> dict[str, Any]:
    """정밀 확인 한 층: 갱신 전 W 사본에 같은 update 를 적용해 0 하한 직전 값을 만들고 (w_before 가 그 값으로 바뀐다)
    NaN · +Inf · −Inf 개수와, 거기에 0 하한을 적용한 결과가 실제 갱신 결과 w_after 와 비트 단위로 같은지를 돌려준다."""
    update(w_before, h, u, eta)
    w = w_before
    return {"n_nan": int(np.count_nonzero(np.isnan(w))), "n_posinf": int(np.count_nonzero(np.isposinf(w))),
            "n_neginf": int(np.count_nonzero(np.isneginf(w))),
            "matches": None if w_after is None else bool(np.array_equal(np.maximum(w, 0.), w_after))}


def hidden_bounds(model: dict[str, Any], hs: Sequence[np.ndarray], us: Sequence[np.ndarray] | None) -> tuple[float, str | None]:
    """ReLU 와 0 하한은 −Inf 를 0 으로 바꿔 가릴 수 있다. 실제 값을 다시 계산하지 않고 그 직전 값의 크기 상한을 잰다 (시간 측정 밖).
    · 순전파 Z_l = H_(l−1)·W_lᵀ − θ_l: |Z_kj| ≤ Σ_i |H_(l−1)[k,i]|·max|W_l| + max θ_l
    · 0 하한 직전 W_l + ΔW_l: |ΔW_ji| ≤ (η/b)·S_l, S_l = Σ_k max_j |U_kj|·max_i |H_(l−1)[k,i]| — BLAS 합산 순서와 관계없이 중간 합도 S_l 이하
    max|W| 는 이 배치의 갱신 전 W 를 직전에 훑은 값. 모든 상한이 PRE_LIMIT 이하면 가려진 비유한 값이 없음이 보장된다.
    반환: (가장 큰 상한, 처음 넘은 곳 또는 None)."""
    worst = 0.0
    where = None
    th = model["th"]
    for l in range(3):
        wmax, wmin = model["wstat"][l][0], model["wstat"][l][1]
        bnd = forward_bound(hs[l], max(abs(wmax), abs(wmin)), float(th[l].max()) if th is not None else 0.0)
        if not (bnd <= PRE_LIMIT):
            return (bnd if not math.isnan(bnd) else math.inf), f"Z{l + 1} (ReLU 직전)"
        worst = max(worst, bnd)
    if us is not None:
        for k, l in enumerate((3, 2, 1, 0)):
            bnd = update_bound(us[k], hs[l], model["wstat"][l][0], ETA[l])
            if not (bnd <= PRE_LIMIT):
                return (bnd if not math.isnan(bnd) else math.inf), f"{MATS[l]} 하한 직전"
            worst = max(worst, bnd)
    return worst, where


def observe(ce: float, hs: Sequence[np.ndarray], logits: np.ndarray, model: dict[str, Any], us: Sequence[np.ndarray] | None,
            edges: bool) -> tuple[dict[str, Any], tuple[str, str] | None]:
    """한 학습 배치 뒤 (t2 뒤 · 시간 측정 밖) 의 기록과 확인.
    기록: 최대 |logit| · 최대 점수 차 (표본별 최대 점수 − 최소 점수의 배치 최댓값) · H1~H3 최댓값 · 층별 발화 뉴런이 하나도 없는 표본 수 ·
    갱신된 W1~W4 의 최대 |W|·0 개수 · (edges) 층별 양수→0 · 0→양수 전환 · 가려질 수 있는 값의 상한 · (B·C) θ 평균.
    둘째 반환값: 계산 순서 (H1 → H2 → H3 → 출력 → CE → P3·N3 → U4 → W4 → P2·N2 → W3 → P1·N1 → W2 → W1 → θ) 대로
    처음 비유한 값이 보이는 곳 (없으면 None). 상한 확인은 갱신 전 W 의 값이 필요하므로 W 를 다시 훑기 전에 한다."""
    rec: dict[str, Any] = {}
    hm = [hs[l].max(axis=1) for l in (1, 2, 3)]
    rec["hmax"] = [float(v.max()) for v in hm]
    rec["nofire"] = [int(np.count_nonzero(v <= 0.)) for v in hm]
    rec["lmax"] = float(np.abs(logits).max())
    rec["gap"] = float((logits.max(axis=1) - logits.min(axis=1)).max())
    cause: tuple[str, str] | None = None
    for l in (1, 2, 3):
        if not math.isfinite(rec["hmax"][l - 1]):
            cause = (f"H{l}", f"순전파 H{l} 에 유한하지 않은 값 (최댓값 {rec['hmax'][l - 1]})")
            break
    if cause is None and not math.isfinite(rec["lmax"]):
        cause = ("출력", f"출력 logits 에 유한하지 않은 값 (최대 |logit| {rec['lmax']})")
    if cause is None and not math.isfinite(ce):
        cause = ("CE", f"갱신 전 평균 CE 가 유한하지 않다 ({ce})")
    u_fin = [bool(np.isfinite(u).all()) for u in us] if us is not None else None
    if cause is None and (u_fin is None or all(u_fin)):
        rec["bound"], rec["bound_where"] = hidden_bounds(model, hs, us)
    else:
        rec["bound"], rec["bound_where"] = math.inf, None                   # 이미 보이는 비유한 값이 있어 상한은 따지지 않는다
    stats = []                                                              # 갱신된 W 훑기 (다음 배치의 상한 확인에 쓸 최댓값·최솟값도 바뀐다)
    p2z = [0, 0, 0, 0]
    z2p = [0, 0, 0, 0]
    for l, w in enumerate(model["W"]):
        if edges:
            n_bad, n_zero, wmax, wmin, a, c = scan_edges(w, model["prev"][l])
            p2z[l], z2p[l] = int(a), int(c)
        else:
            n_bad, n_zero, wmax, wmin = scan_w(w)
        stats.append((float(wmax), float(wmin), int(n_zero), int(n_bad)))
    model["wstat"] = stats
    rec["wabs"] = [max(abs(s[0]), abs(s[1])) for s in stats]            # 층별 최대 |W| (D 는 부호 있는 W · A~C 는 최댓값과 같음)
    rec["zeros"] = [s[2] for s in stats]
    rec["p2z"], rec["z2p"] = p2z, z2p
    if cause is None:
        if u_fin is not None:
            seq = (("U", 1, 3), ("U", 0, 4), ("W", 3, 0), ("U", 2, 2), ("W", 2, 0), ("U", 3, 1), ("W", 1, 0), ("W", 0, 0))
        else:
            seq = (("W", 3, 0), ("W", 2, 0), ("W", 1, 0), ("W", 0, 0))
        for kind, k, lay in seq:
            if kind == "U" and not u_fin[k]:
                cause = (f"U{lay}", "P4·N4 의 U4 = D4 에 유한하지 않은 값" if lay == 4 else f"H{lay} 에 도착한 P{lay}·N{lay} (U{lay} = P − N) 에 유한하지 않은 값")
                break
            if kind == "W" and stats[k][3]:
                cause = (f"{MATS[k]} 갱신", f"갱신된 {MATS[k]} 에 유한하지 않은 값 {stats[k][3]} 개")
                break
    th = model["th"]
    if th is not None:
        rec["theta_mean"] = [float(t.mean()) for t in th]
        if cause is None and not all(math.isfinite(v) for v in rec["theta_mean"]):
            cause = ("θ", "임계값에 유한하지 않은 값")
    else:
        rec["theta_mean"] = None
    return rec, cause


def exact_hidden_check(wb: Sequence[np.ndarray], thb: Sequence[np.ndarray] | None, hs: Sequence[np.ndarray], us: Sequence[np.ndarray] | None,
                       ws_after: Sequence[np.ndarray]) -> tuple[tuple[str, str] | None, list[str]]:
    """정밀 확인 (상한이 한 번 넘은 뒤 그 방식에만 켠다 · 시간 측정 밖): 배치 전 W·θ 사본으로 이 배치의 실제 H·U 를 써서
    ReLU 직전 Z 와 0 하한 직전 W 를 다시 계산하고 (같은 함수 · 같은 배열 배치라 비트 단위로 같다) 유한성을 확인한다. wb 는 하한 직전 W 로 바뀐다.
    반환: (처음 비유한 값의 위치와 설명 또는 None, 실제 결과와 비트 단위로 다른 곳 목록)."""
    bad: tuple[str, str] | None = None
    mismatch: list[str] = []
    for l in range(3):
        z = hs[l] @ wb[l].T
        if thb is not None:
            z -= thb[l]
        if bad is None and not np.isfinite(z).all():
            bad = (f"Z{l + 1} (ReLU 직전)", f"ReLU 직전 Z{l + 1} 에 비유한 값 (NaN {int(np.isnan(z).sum())} · +Inf {int(np.isposinf(z).sum())} · "
                                         f"−Inf {int(np.isneginf(z).sum())}) — ReLU 가 −Inf 를 0 으로 바꿨을 것")
        if not np.array_equal(np.maximum(z, 0.), hs[l + 1]):
            mismatch.append(f"H{l + 1}")
    if us is not None:
        for k, l in enumerate((3, 2, 1, 0)):
            r = exact_prefloor(wb[l], hs[l], us[k], ETA[l], ws_after[l])
            if bad is None and (r["n_nan"] or r["n_posinf"] or r["n_neginf"]):
                bad = (f"{MATS[l]} 하한 직전", f"0 하한 직전 {MATS[l]} 에 비유한 값 (NaN {r['n_nan']} · +Inf {r['n_posinf']} · −Inf {r['n_neginf']})"
                                             " — 0 하한이 −Inf 를 0 으로 바꿨을 것")
            if not r["matches"]:
                mismatch.append(MATS[l])
    return bad, mismatch


# ----------------------------------------------------------------------
# 평가 · 진단 (갱신 없음 · 시간 측정 밖)
# ----------------------------------------------------------------------
def evaluate(ws: Sequence[np.ndarray], th: Sequence[np.ndarray] | None, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """EVAL_BATCH 장씩 순전파 (W·θ 읽기만): 정확도 · 평균 CE · 예측 · 가장 많이 예측한 숫자와 비율 · H3 가 모두 0 인 이미지 수 ·
    출력 점수 10 개가 모두 같은 이미지 수 · 층별 발화 칸 비율."""
    n = int(len(y))
    pred = np.empty(n, dtype=np.int64)
    ce_sum = 0.0
    h3zero = 0
    tied = 0
    fire = [0, 0, 0]
    for s in range(0, n, EVAL_BATCH):
        hs, logits = forward(ws, X[s:s + EVAL_BATCH], th)
        yy = y[s:s + EVAL_BATCH]
        t = logits - logits.max(axis=1, keepdims=True)
        lse = np.log(np.exp(t).sum(axis=1))
        ce_sum += float(np.sum(lse - t[np.arange(len(yy)), yy]))
        pred[s:s + EVAL_BATCH] = logits.argmax(axis=1)
        h3zero += int(np.count_nonzero(hs[3].max(axis=1) <= 0.))
        tied += int(np.count_nonzero((logits == logits[:, :1]).all(axis=1)))
        for l in (1, 2, 3):
            fire[l - 1] += int(np.count_nonzero(hs[l] > 0.))
    correct = pred == y
    cnt = np.bincount(pred, minlength=10)
    top = int(cnt.argmax())
    return {"accuracy": float(correct.mean()), "ce": ce_sum / n, "n_correct": int(correct.sum()), "n": n, "pred": pred, "correct": correct,
            "top_digit": top, "top_fraction": float(cnt[top]) / n, "pred_counts": [int(v) for v in cnt], "h3_zero_images": h3zero,
            "tied_images": tied, "firing_rate": [fire[l - 1] / (n * DIMS[l]) for l in (1, 2, 3)]}


def cos_ratio(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None, str | None]:
    """펼친 두 수정량의 코사인 유사도와 크기 비율 ‖a‖/‖b‖ (b = BP). 넘침을 피하려고 각자의 최대 |값| 으로 나눈 뒤 계산한다.
    분모가 0 이면 결측 (None). 셋째 값은 결측·비유한 사유."""
    a = np.ravel(a)
    b = np.ravel(b)
    sa = float(np.max(np.abs(a))) if a.size else 0.0
    sb = float(np.max(np.abs(b))) if b.size else 0.0
    if not (math.isfinite(sa) and math.isfinite(sb)):
        return None, None, "비유한"
    if sb == 0.0:
        return None, None, "BP 수정량 0 (분모 0)"
    if sa == 0.0:
        return None, 0.0, "이 방식의 수정량 0 (코사인 분모 0)"
    a1 = a / sa
    b1 = b / sb
    na = float(np.sqrt(a1 @ a1))
    nb = float(np.sqrt(b1 @ b1))
    cos = float(a1 @ b1) / (na * nb)
    ratio = (sa * na) / (sb * nb)
    if not (math.isfinite(cos) and math.isfinite(ratio)):
        return (cos if math.isfinite(cos) else None), (ratio if math.isfinite(ratio) else None), "비유한"
    return cos, ratio, None


def feature_separation(h: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """특징 구분력 (진단 전용 · 레이블은 진단에만 씀): 표본 쌍의 코사인 유사도 평균 (전체 · 같은 숫자 · 다른 숫자) 과
    분리 폭 = 같은 숫자 평균 − 다른 숫자 평균. 발화가 전혀 없는 표본 (영벡터) 은 코사인이 정의되지 않아 빼고 그 수를 남긴다."""
    h = np.asarray(h, dtype=np.float64)
    mx = h.max(axis=1)
    ok = mx > 0.
    n_zero = int(np.count_nonzero(~ok))
    out: dict[str, Any] = {"zero_vectors": n_zero, "mean_cos": None, "same_cos": None, "diff_cos": None, "gap": None}
    if not np.isfinite(h).all():
        out["note"] = "비유한"
        return out
    if int(ok.sum()) < 2:
        out["note"] = "영벡터가 아닌 표본이 2 개 미만"
        return out
    hk = h[ok] / mx[ok, None]                                               # 행마다 최대값으로 나눠 넘침 방지 (코사인은 그대로)
    hk /= np.sqrt((hk * hk).sum(axis=1))[:, None]
    g = hk @ hk.T
    yy = y[ok]
    same = yy[:, None] == yy[None, :]
    off = ~np.eye(len(yy), dtype=bool)
    out["mean_cos"] = float(g[off].mean())
    if np.any(same & off):
        out["same_cos"] = float(g[same & off].mean())
    if np.any(~same):
        out["diff_cos"] = float(g[~same].mean())
    if out["same_cos"] is not None and out["diff_cos"] is not None:
        out["gap"] = out["same_cos"] - out["diff_cos"]
    return out


def diag_point(ws: Sequence[np.ndarray], th: Sequence[np.ndarray] | None, x: np.ndarray, y: np.ndarray, m: str) -> dict[str, Any]:
    """고정 검증 표본 진단 (갱신 없음 · W·θ 는 읽기만 · 시간 측정 밖).
    공통: 정확도 · CE · 가장 많이 예측한 숫자와 비율 · 최대 |logit| · 최대 점수 차 · 층별 발화 비율 · 한 번도 발화하지 않은 뉴런 수 ·
    발화 뉴런이 없는 표본 수 · θ 최솟값·평균·최댓값 · W 최솟값·최댓값·0 비율 · 특징 구분력.
    A~C: 같은 표본의 D4 → P4·N4 를 학습과 같은 전달 함수로 H3·H2·H1 까지 보내 층별 mean(P) · mean(N) · mean(P+N) · mean|P−N| ·
    상쇄율 1 − Σ|P−N|/Σ(P+N) (분모 0 이면 결측) 을 재고, 같은 W·θ·입력의 정확한 BP (D_prev = (D·W)⊙(H > 0)) 와
    W_l 수정량 U_lᵀ·H_(l−1) 대 D_lᵀ·H_(l−1) 의 코사인·크기 비율을 잰다 (η/b 는 양쪽에 같아 생략)."""
    hs, logits = forward(ws, x, th)
    ce, d4 = loss(logits, y)
    pred = logits.argmax(axis=1)
    cnt = np.bincount(pred, minlength=10)
    top = int(cnt.argmax())
    point = {"accuracy": float(np.mean(pred == y)), "ce": float(ce), "top_digit": top, "top_fraction": float(cnt[top]) / len(y),
             "pred_counts": [int(v) for v in cnt], "max_abs_logit": float(np.max(np.abs(logits))),
             "max_score_gap": float((logits.max(axis=1) - logits.min(axis=1)).max()),
             "tied_samples": int(np.count_nonzero((logits == logits[:, :1]).all(axis=1)))}
    bad = [k for k in ("ce", "max_abs_logit") if not math.isfinite(point[k])]
    layers: dict[int, dict[str, Any]] = {}
    for l in (1, 2, 3):
        h = hs[l]
        act = h > 0.
        rec = {"layer": f"H{l}", "update": MATS[l - 1], "units": DIMS[l], "firing_rate": float(np.count_nonzero(act)) / act.size,
               "never_firing": int(np.count_nonzero(~act.any(axis=0))), "nofire_samples": int(np.count_nonzero(~act.any(axis=1))),
               "max_H": float(h.max()), "mean_H": float(h.mean())}
        if not math.isfinite(rec["max_H"]):
            bad.append(f"H{l}")
        if th is not None:
            rec.update(theta_min=float(th[l - 1].min()) + 0.0, theta_mean=float(th[l - 1].mean()), theta_max=float(th[l - 1].max()))
        elif m == "A":
            rec.update(theta_min=0.0, theta_mean=0.0, theta_max=0.0)
        else:
            rec.update(theta_min=None, theta_mean=None, theta_max=None)
        rec["sep"] = feature_separation(h, y)
        layers[l] = rec
    layers[4] = {"layer": "출력", "update": "W4", "units": DIMS[4]}
    for l in range(1, 5):
        w = ws[l - 1]
        layers[l].update(W_min=float(w.min()) + 0.0, W_max=float(w.max()), W_zero_fraction=float(np.count_nonzero(w == 0.)) / w.size,
                         W_mean=float(w.mean()))
    if m in PN_METHODS:
        p = np.maximum(d4, 0.)
        n = np.maximum(-d4, 0.)
        d = d4
        sigs = {4: (p, n, d)}
        for l in (3, 2, 1):
            w, h = ws[l], hs[l]
            pp, nn = pn_transfer(w, h, p, n)                                # 학습과 같은 전달 (W·H 원본 보존)
            dp = bp_transfer(w, h, d)                                       # 같은 W·θ·입력의 정확한 BP
            sigs[l] = (pp, nn, dp)
            p, n, d = pp, nn, dp
        for l in (4, 3, 2, 1):
            pp, nn, dp = sigs[l]
            tot = pp + nn
            net = np.abs(pp - nn)
            s_tot, s_net = float(tot.sum()), float(net.sum())
            fin = math.isfinite(s_tot) and math.isfinite(s_net)
            ly = layers[l]
            ly.update(mean_P=float(pp.mean()), mean_N=float(nn.mean()), mean_PpN=float(tot.mean()), mean_abs_PmN=float(net.mean()),
                      cancellation=(1.0 - s_net / s_tot) if (fin and s_tot > 0.0) else None, mean_abs_D_bp=float(np.abs(dp).mean()))
            if l < 4:
                cos, ratio, cnote = cos_ratio((pp - nn).T @ hs[l - 1], dp.T @ hs[l - 1])
                ly.update(update_cos_vs_bp=cos, update_norm_ratio_vs_bp=ratio, update_note=cnote)
                if not fin or cnote == "비유한":
                    bad.append(f"P·N H{l}")
    return {"point": point, "layers": layers, "nonfinite": bad}


# ----------------------------------------------------------------------
# 발산 재현 (시간 측정 밖 · 재현용 사본만)
# ----------------------------------------------------------------------
def _op_stats(op: str, layer: str, a: Any) -> dict[str, Any]:
    """재현 기록 한 줄: 모양 · 유한성 (NaN·+Inf·−Inf 개수) · 유한한 원소의 최대 |값| · 평균 |값| · 평균 · 합."""
    a = np.asarray(a, dtype=np.float64)
    fin = np.isfinite(a)
    n_fin = int(np.count_nonzero(fin))
    n_nan = int(np.count_nonzero(np.isnan(a)))
    n_ninf = int(np.count_nonzero(np.isneginf(a)))
    good = a if n_fin == a.size else a[fin]
    return {"op": op, "layer": layer, "shape": "×".join(str(v) for v in a.shape) or "스칼라", "finite": n_fin == a.size,
            "n_nan": n_nan, "n_inf": int(a.size - n_fin - n_nan), "n_neginf": n_ninf,
            "max_abs": float(np.max(np.abs(good))) if good.size else None, "mean_abs": float(np.mean(np.abs(good))) if good.size else None,
            "mean": float(np.mean(good)) if good.size else None, "sum": float(np.sum(good)) if good.size else None}


def traced_step(model: dict[str, Any], x: np.ndarray, y: np.ndarray, m: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """발산 재현용 한 배치 (시간 측정 밖): 본 학습 한 단계와 같은 함수 (행렬곱 · θ 빼기 · ReLU · loss · pn_transfer · update · floor_nonneg ·
    adapt · bp_transfer) 를 같은 순서로 부르며 연산마다 크기와 유한성 (ReLU 직전 Z 와 0 하한 직전 W 의 −Inf 포함) 을 기록한다.
    model 의 W·θ 는 제자리로 바뀐다 (재현용 사본에만 쓴다). 학습 전 검산에서 본 학습 한 단계와 비트 단위로 같은지 확인한다."""
    ops: list[dict[str, Any]] = []
    ws, th = model["W"], model["th"]
    h = [x]
    for l, w in enumerate(ws[:3], start=1):
        z = h[-1] @ w.T
        ops.append(_op_stats(f"Z{l} = H{l - 1}·W{l}ᵀ", f"H{l}", z))
        if th is not None:
            z -= th[l - 1]
            ops.append(_op_stats(f"Z{l} − θ{l} (ReLU 직전)", f"H{l}", z))
        np.maximum(z, 0., out=z)
        ops.append(_op_stats(f"H{l} = max(·, 0)", f"H{l}", z))
        h.append(z)
    logits = h[-1] @ ws[3].T
    ops.append(_op_stats("logits = H3·W4ᵀ", "출력", logits))
    ce, d4 = loss(logits, y)
    ops.append(_op_stats("CE (갱신 전 평균)", "출력", ce))
    ops.append(_op_stats("D4 = onehot − prob", "출력", d4))
    vals = {"ce": float(ce), "max_abs_logit": float(np.max(np.abs(logits))), "gap": float((logits.max(axis=1) - logits.min(axis=1)).max()),
            "max_H": [float(h[l].max()) for l in (1, 2, 3)]}
    if m == "D":
        d = d4
        for l in (3, 2, 1, 0):
            w, hh = ws[l], h[l]
            if l:
                prev = bp_transfer(w, hh, d)
                ops.append(_op_stats(f"D_prev = (D·W{l + 1})⊙(H{l} > 0)", f"H{l}", prev))
            update(w, hh, d, ETA[l])
            ops.append(_op_stats(f"W{l + 1} 갱신 (U = D)", MATS[l], w))
            if l:
                d = prev
    else:
        p = np.maximum(d4, 0.)
        n = np.maximum(-d4, 0.)
        ops.append(_op_stats("P4 = max(D4, 0)", "출력", p))
        ops.append(_op_stats("N4 = max(−D4, 0)", "출력", n))
        for l in (3, 2, 1, 0):
            w, hh = ws[l], h[l]
            if l:
                pp, nn = pn_transfer(w, hh, p, n)
                ops.append(_op_stats(f"P_prev (W{l + 1} → H{l})", f"H{l}", pp))
                ops.append(_op_stats(f"N_prev (W{l + 1} → H{l})", f"H{l}", nn))
            np.subtract(p, n, out=p)
            ops.append(_op_stats(f"U{l + 1} = P − N", "출력" if l == 3 else f"H{l + 1}", p))
            update(w, hh, p, ETA[l])
            ops.append(_op_stats(f"W{l + 1} 갱신 (0 하한 직전)", MATS[l], w))
            floor_nonneg(w)
            ops.append(_op_stats(f"W{l + 1} ← max(W{l + 1}, 0)", MATS[l], w))
            if l:
                p, n = pp, nn
        if m == "C":
            adapt(th, model["th0"], h)
            for l in (1, 2, 3):
                ops.append(_op_stats(f"θ{l} 적응", f"H{l}", th[l - 1]))
    return ops, vals


# ======================================================================
# 학습 전 검산 (요청서 5 절) — 시간 측정 밖 · 임시 복사본으로만
# ======================================================================
def compare(cid: str, group: str, cond: str, layer: str, name: str, actual: Any, expected: Any, tol: float = TOL,
            small: bool = False, note: str = "", rtol: float = 0.0) -> dict[str, Any]:
    """원소마다 |실제 − 기대| ≤ tol + rtol·|기대| 이고 실제 값이 모두 유한하면 통과. small 이면 기대·실제 배열 전체를,
    아니면 차이가 가장 큰 위치의 기대·실제 값과 합계를 남긴다."""
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    rec: dict[str, Any] = {"id": cid, "group": group, "condition": cond, "layer": layer, "name": name, "tol": tol}
    if rtol:
        rec["rtol"] = rtol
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
    within = bool(np.all(d <= tol + rtol * np.abs(e)))
    ok = bool(np.isfinite(a).all()) and within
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


def _edge_pn(P: np.ndarray, N: np.ndarray, W: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """요청서 4 절 정의 그대로 (검산 전용): T[k,j,i] = H_prev[k,i]·W[j,i] 를 3 차원 배열로 만든 뒤
    P_prev[k,i] = Σ_j P[k,j]·T[k,j,i], N_prev[k,i] = Σ_j N[k,j]·T[k,j,i] — BLAS 를 쓰지 않는 np.einsum (optimize=False)."""
    T = H[:, None, :] * W[None, :, :]
    return (np.einsum("kj,kji->ki", P, T, optimize=False), np.einsum("kj,kji->ki", N, T, optimize=False), T)


def _edge_update(W: np.ndarray, U: np.ndarray, H: np.ndarray, eta: float) -> np.ndarray:
    """간선별 갱신량을 모든 표본에 대해 먼저 합한 하한 직전 값 (검산 전용): W[j,i] + (η/b)·Σ_k U[k,j]·H[k,i] (einsum · BLAS 없음)."""
    return W + np.einsum("kj,ki->ji", U, H, optimize=False) * (eta / U.shape[0])


def example_checks() -> list[dict[str, Any]]:
    """요청서 5 절의 예제 (모두 float64 2 차원 · 학습과 같은 함수)."""
    out: list[dict[str, Any]] = []
    G1, G2 = "예제 ① 한 출력 → 여러 간선", "예제 ② 같은 크기의 P·N 이 같은 뉴런에 도착"
    G3, G4, G5 = "예제 ③ 0 하한 · 복구", "예제 ④ 가려질 수 있는 −Inf", "예제 ⑤ C 임계값 적응"
    # ① P=[[10]], N=[[7]], W=[[0.5,0.2,0,0.1]], H_prev=[[0.8,0.6,1,0]]
    P = np.array([[10.]], dtype=np.float64)
    N = np.array([[7.]], dtype=np.float64)
    W = np.array([[0.5, 0.2, 0., 0.1]], dtype=np.float64)
    H = np.array([[0.8, 0.6, 1., 0.]], dtype=np.float64)
    before = (W.copy(), P.copy(), N.copy(), H.copy())
    rp, rn, T = _edge_pn(P, N, W, H)
    out.append(compare("ex1.T", G1, "A·B·C", "간선", "간선 기여량 T = H_prev·W (간선별 직접 계산)", T[0], [[0.4, 0.12, 0., 0.]], small=True))
    pp, nn = pn_transfer(W, H, P, N)
    out.append(compare("ex1.P_prev", G1, "A·B·C", "이전 층", "P_prev (요청서 기대값)", pp, [[4., 1.2, 0., 0.]], small=True))
    out.append(compare("ex1.N_prev", G1, "A·B·C", "이전 층", "N_prev (요청서 기대값)", nn, [[2.8, 0.84, 0., 0.]], small=True))
    out.append(compare("ex1.edge", G1, "A·B·C", "이전 층", "빠른 구현 [P_prev | N_prev] = 3 차원 T 간선별 합산", np.hstack([pp, nn]), np.hstack([rp, rn]), small=True))
    silent = float(pp[0, 2]) == 0.0 and float(nn[0, 2]) == 0.0 and float(pp[0, 3]) == 0.0 and float(nn[0, 3]) == 0.0
    out.append(flag("ex1.silent_edges", G1, "A·B·C", "간선", "W = 0 인 간선 (셋째) 과 발화하지 않은 입력 (넷째) 은 아무것도 보내지 않음", silent,
                    f"셋째 P·N = {float(pp[0, 2])!r}·{float(nn[0, 2])!r} · 넷째 P·N = {float(pp[0, 3])!r}·{float(nn[0, 3])!r}"))
    kept = all(np.array_equal(x, z) for x, z in zip((W, P, N, H), before))
    ns = _no_sharing((pp, nn), (W, P, N, H))
    out.append(flag("ex1.arrays", G1, "A·B·C", "이전 층", "W·P·N·H_prev 원본 보존 · P_prev·N_prev 는 0 이상의 별도 배열 (메모리 공유 없음)",
                    kept and ns and bool((pp >= 0).all() and (nn >= 0).all()), f"원본 보존 {kept} · 공유 없음 {ns}"))
    # ② P=[[1,0]], N=[[0,1]], W=[[0.5],[0.5]], H_prev=[[2]]
    P = np.array([[1., 0.]], dtype=np.float64)
    N = np.array([[0., 1.]], dtype=np.float64)
    W = np.array([[0.5], [0.5]], dtype=np.float64)
    H = np.array([[2.]], dtype=np.float64)
    pp, nn = pn_transfer(W, H, P, N)
    out.append(compare("ex2.P_prev", G2, "A·B·C", "이전 층", "P_prev = [[1]] (요청서 기대값)", pp, [[1.]], small=True))
    out.append(compare("ex2.N_prev", G2, "A·B·C", "이전 층", "N_prev = [[1]] (요청서 기대값)", nn, [[1.]], small=True))
    u = ((P - N) @ W) * H
    both = float(pp[0, 0]) == 1.0 and float(nn[0, 0]) == 1.0
    out.append(flag("ex2.no_early_cancel", G2, "A·B·C", "이전 층", "두 채널을 따로 보낸다 (먼저 상쇄한 뒤 나누면 0 과 0 — 실패 조건)", both,
                    f"실제 P_prev {float(pp[0, 0])!r} · N_prev {float(nn[0, 0])!r} · 먼저 상쇄했다면 P {float(np.maximum(u, 0.)[0, 0])!r} · "
                    f"N {float(np.maximum(-u, 0.)[0, 0])!r}"))
    out.append(compare("ex2.net", G2, "A·B·C", "이전 층", "순교정량 P_prev − N_prev = ((P − N)·W)⊙H_prev = [[0]]", pp - nn, u, small=True))
    # ③ 0 하한과 복구 — 학습과 같은 update (dgemm 제자리) + floor_nonneg. 학습률·배치 계수는 기여분에 이미 반영 (η/b = 1).
    w = np.array([[0.1]], dtype=np.float64)
    h1 = np.array([[1.]], dtype=np.float64)
    update(w, h1, np.array([[-0.3]], dtype=np.float64), 1.0)
    pre1 = float(w[0, 0])
    floor_nonneg(w)
    out.append(compare("floor.step1", G3, "A·B·C", "W", "W = 0.1 에 ΔW = −0.3 → 0 (하한 직전 값 −0.2 는 기록)", w, [[0.]], small=True,
                       note=f"하한 직전 값 {pre1!r}"))
    out.append(flag("floor.prefloor_visible", G3, "A·B·C", "W", "하한 직전 값을 따로 확인할 수 있다 (−0.2 → 0 으로 바뀌기 전)", abs(pre1 + 0.2) <= TOL,
                    f"하한 직전 {pre1!r}"))
    update(w, h1, np.array([[0.2]], dtype=np.float64), 1.0)
    floor_nonneg(w)
    out.append(compare("floor.step2", G3, "A·B·C", "W", "다음 배치 ΔW = +0.2 → 0.2 (0 이 된 간선이 다시 양수 · 영구 삭제 없음)", w, [[0.2]], small=True))
    res = []
    for contrib in ((-0.3, 0.25), (0.25, -0.3)):
        w = np.array([[0.1]], dtype=np.float64)
        update(w, np.array([[1.], [1.]], dtype=np.float64), np.array([[contrib[0]], [contrib[1]]], dtype=np.float64), 2.0)   # η/b = 2/2 = 1
        floor_nonneg(w)
        res.append(float(w[0, 0]))
    out.append(compare("floor.batch_sum", G3, "A·B·C", "W", "한 배치의 두 기여분 −0.3 · +0.25 를 먼저 합한 뒤 하한 → 0.05", res[0], 0.05, small=True))
    seq = []
    for contrib in ((-0.3, 0.25), (0.25, -0.3)):
        v = 0.1
        for c in contrib:
            v = max(v + c, 0.0)
        seq.append(v)
    out.append(flag("floor.order_free", G3, "A·B·C", "W", "표본 순서를 바꿔도 결과가 같다 (비트 단위)", res[0] == res[1],
                    f"순서 (−0.3, +0.25) → {res[0]!r} · (+0.25, −0.3) → {res[1]!r} · 참고: 표본마다 하한을 적용했다면 {seq[0]!r} 와 {seq[1]!r} (순서에 따라 다름)"))
    # ④ 0 하한·ReLU 가 −Inf 를 가리는 경우와 이 프로그램의 확인 (상한 · 정밀 재계산)
    w = np.array([[0.5]], dtype=np.float64)
    wb = w.copy()
    hh = np.array([[1e200]], dtype=np.float64)
    uu = np.array([[-1e200]], dtype=np.float64)
    update(w, hh, uu, 1.0)
    pre = float(w[0, 0])
    floor_nonneg(w)
    bnd = update_bound(uu, hh, 0.5, 1.0)
    ex = exact_prefloor(wb, hh, uu, 1.0, w)
    out.append(flag("hide.floor", G4, "A·B·C", "W", "0 하한은 −Inf 를 0 으로 바꿔 가린다 → 하한 뒤 W 만으로는 보이지 않음 · 상한 확인이 '확인 범위 초과' 로 잡고 "
                    "정밀 재계산이 −Inf 를 찾음", pre == -math.inf and float(w[0, 0]) == 0.0 and not (bnd <= PRE_LIMIT) and ex["n_neginf"] == 1 and ex["matches"],
                    f"하한 직전 {pre!r} → 하한 뒤 {float(w[0, 0])!r} · 상한 {bnd!r} (기준 {PRE_LIMIT:g}) · 정밀 재계산 −Inf {ex['n_neginf']} 개 · "
                    f"재계산에 하한을 적용한 값 = 실제 {ex['matches']}"))
    hp = np.array([[1e200, 1e200]], dtype=np.float64)
    wz = np.array([[-1e200, -1e200]], dtype=np.float64)
    z = hp @ wz.T
    hz = np.maximum(z, 0.)
    fb = forward_bound(hp, 1e200, 0.0)
    out.append(flag("hide.relu", G4, "D (A~C 도 같은 확인)", "H", "ReLU 도 −Inf 를 0 으로 가린다 → 순전파 상한 확인이 '확인 범위 초과' 로 잡음",
                    float(z[0, 0]) == -math.inf and float(hz[0, 0]) == 0.0 and not (fb <= PRE_LIMIT),
                    f"Z {float(z[0, 0])!r} → H {float(hz[0, 0])!r} · 상한 {fb!r}"))
    ok_b = update_bound(np.array([[0.5, -0.25]]), np.array([[0.75, 0.1]]), 1.0, 0.01) <= PRE_LIMIT
    out.append(flag("hide.normal", G4, "A·B·C", "W", "보통 크기의 값은 상한 확인을 통과 (정밀 재계산 없이 유한함 보장)", ok_b, "U = [0.5, −0.25] · H = [0.75, 0.1]"))
    # ⑤ C 의 θ 적응 — r = 1 → 0.1003 · r = 0 → 0.0993 · 0 아래로는 내려가지 않음 · r = 0.70 이면 그대로
    th = [np.array([0.1, 0.1, 0.0001, 0.1], dtype=np.float64)]
    t0 = [np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float64)]
    t0_keep = t0[0].copy()
    h = np.zeros((10, 4), dtype=np.float64)
    h[:, 0] = 1.0
    h[:7, 3] = 0.5
    adapt(th, t0, [None, h])
    out.append(compare("adapt.values", G5, "C", "θ", "θ0 = θ = 0.1: r = 1 → 0.1003 · r = 0 → 0.0993 · θ = 0.0001, r = 0 → 0 (하한) · r = 0.70 → 0.1 그대로",
                       th[0], [0.1003, 0.0993, 0.0, 0.1], small=True))
    out.append(flag("adapt.theta0_kept", G5, "C", "θ0", "적응식이 θ0 를 바꾸지 않고 θ 와 메모리를 공유하지 않음",
                    np.array_equal(t0[0], t0_keep) and not np.shares_memory(th[0], t0[0]), ""))
    return out


def calibrate_reference(ws: Sequence[np.ndarray], x: np.ndarray) -> list[np.ndarray]:
    """θ0 의 독립 기준 (검산 전용): Z 는 einsum (BLAS 없음), 분위수는 열마다 정렬한 뒤 직접 선형 보간
    (위치 q·(n − 1) 의 아래·위 값을 비율로 섞음) · 1e-8 하한 · 다음 층에는 max(Z − θ0, 0)."""
    theta = []
    for w in ws[:3]:
        z = np.einsum("ki,ji->kj", x, w, optimize=False)
        zs = np.sort(z, axis=0)
        n = zs.shape[0]
        pos = THETA_QUANTILE * (n - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        t = np.maximum(zs[lo] + frac * (zs[hi] - zs[lo]), 1e-8)
        theta.append(t)
        x = np.maximum(z - t, 0.)
    return theta


def init_checks(WD: Sequence[np.ndarray], WP: Sequence[np.ndarray], th0: Sequence[np.ndarray], cal_x: np.ndarray, cal_idx: np.ndarray,
                train_idx: np.ndarray, hashes: dict[str, bool], standard: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """초기화 · 임계값 산출 검산 (요청서 3 절·5 절 첫 항목)."""
    out: list[dict[str, Any]] = []
    G = "초기화·임계값"
    want = [[128, 784], [64, 128], [32, 64], [10, 32]]
    for tag, ws in (("D", WD), ("A·B·C", WP)):
        shapes = [list(w.shape) for w in ws]
        out.append(flag(f"init.shapes.{tag}", G, tag, "W1~W4", "W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32] · float64 · C 연속",
                        shapes == want and all(w.dtype == np.float64 and w.flags.c_contiguous for w in ws), f"{shapes}"))
    pos = all(bool((w > 0.).all() and np.isfinite(w).all()) for w in WP[:3])
    out.append(flag("init.pos.hidden", G, "A·B·C", "W1~W3", "W1~W3 의 모든 원소가 양수이고 유한 (로그정규)", pos,
                    " · ".join(f"{MATS[l]} 최소 {fmt_g(float(WP[l].min()))} 최대 {fmt_g(float(WP[l].max()))}" for l in range(3))))
    rs = max(float(np.abs(w.sum(axis=1) - 1.0).max()) for w in WP[:3])
    rec = flag("init.rowsum", G, "A·B·C", "W1~W3", "시작할 때 각 행의 합 = 1", rs <= TOL, f"최대 |행 합 − 1| {fmt_g(rs)} (허용 {TOL:g})")
    rec.update(max_abs_diff=rs, tol=TOL)
    out.append(rec)
    uniq = [int(np.unique(w, axis=0).shape[0]) for w in WP[:3]]
    out.append(flag("init.rows_distinct", G, "A·B·C", "W1~W3", "행마다 서로 다른 양수 난수 (같은 행이 없음 — D 에 abs 를 쓴 것과 다름)",
                    uniq == [128, 64, 32], f"서로 다른 행 수 {uniq}"))
    same_seed = True
    for l in range(3):
        a, b = DIMS[l:l + 2]
        r = np.random.default_rng([SEED, 29, l]).lognormal(mean=0., sigma=INIT_LOG_SIGMA, size=(b, a))
        r /= r.sum(axis=1, keepdims=True)
        same_seed &= bool(np.array_equal(r, WP[l]))
    out.append(flag("init.seed", G, "A·B·C", "W1~W3", f"default_rng([SEED, 29, l]) 의 lognormal(0, {INIT_LOG_SIGMA:g}) 를 다시 만들면 비트 단위로 같음", same_seed, ""))
    c = np.maximum(0.0, -WD[3].min(axis=0))
    diff = WP[3] - WD[3]
    col_const = float(np.max(np.ptp(diff, axis=0)))
    c_err = float(np.max(np.abs(diff - c[None, :])))
    zero_at_min = all(float(WP[3][:, i].min()) == 0.0 for i in range(WP[3].shape[1]) if c[i] > 0.0)
    out.append(flag("init.W4_shift", G, "A·B·C", "W4", "W4 = D 의 초기 W4 + 열마다 같은 c_i = max(0, −min_j W4[j,i]) · W4 ≥ 0 · 옮긴 열의 최솟값은 정확히 0",
                    bool((WP[3] >= 0.).all()) and col_const <= TOL and c_err <= TOL and zero_at_min,
                    f"열 안 차이의 최대 폭 {fmt_g(col_const)} · |차이 − c| 최대 {fmt_g(c_err)} · 옮긴 열 {int(np.count_nonzero(c > 0))}/32 · "
                    f"c 최대 {fmt_g(float(c.max()))} · W4 최소 {fmt_g(float(WP[3].min()))}"))
    out.append(flag("init.WD_kept", G, "D", "W1~W4", "A·B·C 초기화가 D 의 초기 W 를 바꾸지 않음 (해시)", hashes.get("WD_kept", False), ""))
    out.append(flag("init.no_sharing", G, "공통", "W1~W4", "A·B·C 초기 W 와 D 초기 W 가 메모리를 공유하지 않음", shares_any(WP, WD) == 0, ""))
    # 임계값
    shp = [list(t.shape) for t in th0]
    fin = all(bool(np.isfinite(t).all()) for t in th0)
    lo = min(float(t.min()) for t in th0)
    out.append(flag("theta.shape", G, "B·C", "θ0", "θ0 세 개 [128] · [64] · [32] · 유한 · 모두 1e-8 이상 (양수)", shp == [[128], [64], [32]] and fin and lo >= 1e-8,
                    f"{shp} · 최솟값 {fmt_g(lo)}"))
    in_train = bool(np.isin(cal_idx, train_idx).all()) and len(cal_idx) == CAL_N
    out.append(flag("theta.samples", G, "B·C", "θ0", f"산출 표본 = 첫 에포크 학습 순서의 앞 {CAL_N} 장 (학습 표본만 · 레이블·검증·테스트 쓰지 않음)", in_train,
                    f"앞 5 개 인덱스 {[int(v) for v in cal_idx[:5]]}"))
    ref = calibrate_reference(WP, cal_x)
    for l in range(3):
        out.append(compare(f"theta.ref.H{l + 1}", G, "B·C", f"H{l + 1}", f"θ0 (H{l + 1}) = 정렬·직접 보간 기준 구현 ({THETA_QUANTILE:g} 분위수 · 층마다 앞 층의 max(Z − θ0, 0) 사용)",
                           th0[l], ref[l]))
    out.append(flag("theta.W_kept", G, "B·C", "W1~W4", "임계값 산출이 W 를 바꾸지 않음 (해시)", hashes.get("WP_kept_calib", False), ""))
    rates = []
    x = cal_x
    for l in range(3):
        z = x @ WP[l].T
        rates.append(float(np.mean(z > th0[l])))
        x = np.maximum(z - th0[l], 0.)
    info = {"theta0_mean": [float(t.mean()) for t in th0], "theta0_min": [float(t.min()) for t in th0], "theta0_max": [float(t.max()) for t in th0],
            "calibration_firing_rate": rates, "calibration_first5": [int(v) for v in cal_idx[:5]], "W4_shift_c_max": float(c.max()),
            "W4_shift_columns": int(np.count_nonzero(c > 0)), "W4_zero_entries": int(np.count_nonzero(WP[3] == 0.)),
            "hidden_W_min": [float(w.min()) for w in WP[:3]], "hidden_W_max": [float(w.max()) for w in WP[:3]]}
    refs = []
    for l in range(3):
        v = info["theta0_mean"][l]
        d = abs(v - THETA_MEAN_REF[l])
        st = ("일치" if d <= THETA_REF_TOL else "불일치 (경고)") if standard else "적용 안 됨"
        refs.append({"key": f"theta_mean_H{l + 1}", "name": f"B·C 초기 θ0 평균 H{l + 1}", "reference": THETA_MEAN_REF[l], "computed": v, "abs_diff": d, "status": st})
    info["theta_references"] = refs
    return out, info


def forward_reference(W0: Sequence[np.ndarray], th: Sequence[np.ndarray] | None, xb: np.ndarray, yb: np.ndarray) -> tuple[list[list], list, list, float]:
    """순전파·손실의 독립 기준 (검산 전용): 순수 Python — 행렬곱·BLAS 없이 표본·뉴런마다 내적을 math.fsum 으로 정확히 합한 뒤 θ 를 빼고 0 하한.
    반환: ([H1, H2, H3], logits, D4 = onehot − prob, 평균 CE)."""
    Ws = [w.tolist() for w in W0]
    ths = [t.tolist() for t in th] if th is not None else None
    prev = xb.tolist()
    H = []
    for l in range(3):
        if ths is None:
            prev = [[max(math.fsum(map(operator.mul, row, wj)), 0.0) for wj in Ws[l]] for row in prev]
        else:
            prev = [[max(math.fsum(map(operator.mul, row, wj)) - tj, 0.0) for wj, tj in zip(Ws[l], ths[l])] for row in prev]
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


def edge_reference_pn(W0: Sequence[np.ndarray], hs: Sequence[np.ndarray], d4: np.ndarray) -> dict[str, Any]:
    """A·B·C 의 간선별 기준 (검산 전용 · 본 학습에 쓰지 않음): 요청서 4 절 식 그대로 3 차원 T 로 P·N 을 따로 전달하고 (갱신 전 원본 W),
    모든 표본의 기여를 합한 하한 직전 값 → max(·, 0). 순서 검사용으로 '갱신 뒤 W 로 전달했다면' 의 신호도 만든다."""
    P = np.maximum(d4, 0.)
    N = np.maximum(-d4, 0.)
    sig: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    wrong: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    pre: list[np.ndarray | None] = [None] * 4
    post: list[np.ndarray | None] = [None] * 4
    for l in (3, 2, 1, 0):
        W, H = W0[l], hs[l]
        pre[l] = _edge_update(W, P - N, H, ETA[l])
        post[l] = np.maximum(pre[l], 0.)
        if l:
            Pp, Np_, _ = _edge_pn(P, N, W, H)
            sig[l] = (Pp, Np_)
            Pw, Nw, _ = _edge_pn(P, N, post[l], H)
            wrong[l] = (Pw, Nw)
            P, N = Pp, Np_
    return {"sig": sig, "wrong": wrong, "pre": pre, "post": post}


def edge_reference_bp(W0: Sequence[np.ndarray], hs: Sequence[np.ndarray], d4: np.ndarray) -> dict[str, Any]:
    """D 의 독립 기준 (검산 전용): D_prev = (D·W)⊙(H > 0) · W + (η/b)·Dᵀ·H 를 einsum (BLAS·Numba 없음) 으로."""
    D = d4
    sig: dict[int, np.ndarray] = {}
    post: list[np.ndarray | None] = [None] * 4
    for l in (3, 2, 1, 0):
        W, H = W0[l], hs[l]
        post[l] = _edge_update(W, D, H, ETA[l])
        if l:
            Dp = np.einsum("kj,ji->ki", D, W, optimize=False) * (H > 0.)
            sig[l] = Dp
            D = Dp
    return {"sig": sig, "post": post}


def first_batch_check(WD: Sequence[np.ndarray], WP: Sequence[np.ndarray], th0: Sequence[np.ndarray], xb: np.ndarray, yb: np.ndarray, idx: np.ndarray,
                      standard: bool) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """실제 첫 배치 (요청서 5 절): 같은 초기 W·θ 의 복사본으로 네 방식을 한 단계씩 계산해 독립 기준과 대조한다."""
    out: list[dict[str, Any]] = []
    G = "첫 배치"
    h_all = state_hash(list(WD) + list(WP), th0)
    th_in = {"A": None, "B": th0, "C": th0, "D": None}
    w_in = {"A": WP, "B": WP, "C": WP, "D": WD}
    fw: dict[str, Any] = {}
    for m in ("A", "B", "D"):
        hs, logits = forward(w_in[m], xb, th_in[m])
        ce, d4 = loss(logits, yb)
        fw[m] = (hs, logits, float(ce), d4)
    hsC, lgC = forward(WP, xb, th0)
    out.append(flag("fb.BC.forward", G, "B·C", "H1~H3·출력", "B 와 C 의 첫 배치 순전파가 비트 단위로 같음 (같은 θ0 · 같은 W)",
                    all(np.array_equal(a, b) for a, b in zip(hsC + [lgC], fw["B"][0] + [fw["B"][1]])), ""))
    t0 = time.perf_counter()
    for m, tag in (("A", "A"), ("B", "B·C"), ("D", "D")):
        fH, fz, fD, fce = forward_reference(w_in[m], th_in[m], xb, yb)
        hs, logits, ce, d4 = fw[m]
        for l in (1, 2, 3):
            out.append(compare(f"fb.fwd.{m}.H{l}", G, tag, f"H{l}", f"순전파 H{l} = 순수 Python 기준 (fsum 내적" + (" − θ0" if th_in[m] is not None else "") + ")",
                               hs[l], fH[l - 1]))
        out.append(compare(f"fb.fwd.{m}.logits", G, tag, "출력", "출력 logits = 순수 Python 기준", logits, fz))
        out.append(compare(f"fb.fwd.{m}.D4", G, tag, "출력", "D4 = onehot − softmax = 순수 Python 기준", d4, fD))
        out.append(compare(f"fb.fwd.{m}.ce", G, tag, "출력", "첫 배치 평균 CE = 순수 Python 기준", ce, fce))
    fwd_s = time.perf_counter() - t0
    # A: 입력·W ≥ 0 · θ·편향 없음 → 네 층을 유지해도 선형 사상과 같다
    hsA, lgA = fw["A"][0], fw["A"][1]
    nonneg = bool((xb >= 0.).all()) and all(bool((w >= 0.).all()) for w in WP)
    out.append(flag("fb.A.nonneg", G, "A", "입력·W", "A: 입력과 W1~W4 가 모두 0 이상 · 임계값 없음 (θ = 0) · 편향 배열 없음", nonneg and th_in["A"] is None,
                    f"입력 최소 {fmt_g(float(xb.min()))} · W 최소 {fmt_g(min(float(w.min()) for w in WP))}"))
    M = WP[3] @ WP[2] @ WP[1] @ WP[0]
    out.append(compare("fb.A.linear", G, "A", "출력", "A 의 logits ≈ X_batch·(W4·W3·W2·W1)ᵀ (ReLU 가 자를 음수가 없음)", lgA, xb @ M.T, rtol=REF_RTOL,
                       note=f"최대 |logit| {fmt_g(float(np.abs(lgA).max()))} · 허용 {TOL:g} + {REF_RTOL:g}·|기대|"))
    # W4 이동: 같은 고정 H3 이면 softmax 와 D4·W4 보존
    for tag, H3 in (("D", fw["D"][0][3]), ("A", hsA[3])):
        zb = H3 @ WD[3].T
        za = H3 @ WP[3].T
        pb = np.exp(zb - zb.max(axis=1, keepdims=True))
        pb /= pb.sum(axis=1, keepdims=True)
        pa = np.exp(za - za.max(axis=1, keepdims=True))
        pa /= pa.sum(axis=1, keepdims=True)
        out.append(compare(f"fb.shift.prob.{tag}", G, "A·B·C", "W4", f"{tag} 의 첫 배치 H3 를 고정했을 때 W4 이동 전후 softmax 확률이 같음", pa, pb))
        one = np.zeros_like(pb)
        one[np.arange(len(yb)), yb] = 1.0
        d4b = one - pb
        out.append(compare(f"fb.shift.d4w.{tag}", G, "A·B·C", "W4", f"같은 H3 에서 (onehot − prob)·W4 가 이동 전후 같음 (Σ_c D4 = 0)", d4b @ WP[3], d4b @ WD[3]))
        sh = za - zb
        rec = flag(f"fb.shift.common.{tag}", G, "A·B·C", "W4", "이동 뒤 점수 = 이동 전 점수 + 표본마다 열 클래스 공통의 같은 값 (H3·c)",
                   float(np.max(np.ptp(sh, axis=1))) <= TOL, f"표본 안 차이의 최대 폭 {fmt_g(float(np.max(np.ptp(sh, axis=1))))}")
        out.append(rec)
    # 역방향 (복사본)
    models = {m: make_model(m, w_in[m], th0) for m in METHODS}
    caps: dict[str, dict[Any, Any]] = {}
    uss: dict[str, list[np.ndarray]] = {}
    in_hash = state_hash([fw["A"][0][1], fw["A"][0][2], fw["A"][0][3], fw["A"][3], fw["B"][0][1], fw["B"][0][2], fw["B"][0][3], fw["B"][3],
                          fw["D"][0][1], fw["D"][0][2], fw["D"][0][3], fw["D"][3]])
    hs_of = {"A": fw["A"][0], "B": fw["B"][0], "C": hsC, "D": fw["D"][0]}
    d4_of = {"A": fw["A"][3], "B": fw["B"][3], "C": loss(lgC, yb)[1], "D": fw["D"][3]}
    for m in METHODS:
        md = models[m]
        ids = [id(w) for w in md["W"]]
        cap: dict[Any, Any] = {}
        if m == "D":
            bp_blas(md["W"], hs_of[m], d4_of[m], cap=cap)
        else:
            uss[m] = pn_nonnegative(md["W"], hs_of[m], d4_of[m], cap=cap)
            if m == "C":
                adapt(md["th"], md["th0"], hs_of[m])
        caps[m] = cap
        same_obj = [id(w) for w in md["W"]] == ids
        changed = [not np.array_equal(w, w0) for w, w0 in zip(md["W"], w_in[m])]
        out.append(flag(f"fb.{m}.inplace", G, m, "W1~W4", "갱신이 같은 W 배열에 제자리로 누적됨 (새 배열로 바꾸지 않음) · 네 행렬 모두 바뀜",
                        same_obj and all(changed), f"같은 객체 {same_obj} · 바뀐 행렬 {sum(changed)}/4"))
    out.append(flag("fb.inputs_kept", G, "공통", "-", "역방향 뒤에도 H1~H3·D4 가 그대로 (입력 배열을 바꾸지 않음)",
                    state_hash([fw["A"][0][1], fw["A"][0][2], fw["A"][0][3], fw["A"][3], fw["B"][0][1], fw["B"][0][2], fw["B"][0][3], fw["B"][3],
                                fw["D"][0][1], fw["D"][0][2], fw["D"][0][3], fw["D"][3]]) == in_hash, ""))
    t0 = time.perf_counter()
    refs = {m: edge_reference_pn(WP, hs_of[m], d4_of[m]) for m in ("A", "B")}
    refD = edge_reference_bp(WD, hs_of["D"], d4_of["D"])
    ref_s = time.perf_counter() - t0
    order_info: dict[str, Any] = {}
    for m, tag in (("A", "A"), ("B", "B·C")):
        cap, ref = caps[m], refs[m]
        for l in (3, 2, 1):
            out.append(compare(f"fb.{m}.P{l}", G, tag, f"H{l}", f"H{l} 에 도착한 P{l} = 3 차원 T 간선별 합산 (갱신 전 W{l + 1})", cap[l][0], ref["sig"][l][0]))
            out.append(compare(f"fb.{m}.N{l}", G, tag, f"H{l}", f"H{l} 에 도착한 N{l} = 3 차원 T 간선별 합산 (갱신 전 W{l + 1})", cap[l][1], ref["sig"][l][1]))
        for l in (3, 2, 1, 0):
            out.append(compare(f"fb.{m}.pre{l + 1}", G, tag, MATS[l], f"0 하한 직전 {MATS[l]} = W + (η/b)·Σ_k U·H (모든 표본 합산 뒤)", cap[("pre", l)], ref["pre"][l]))
            out.append(compare(f"fb.{m}.{MATS[l]}", G, tag, MATS[l], f"갱신된 {MATS[l]} = max(하한 직전 값, 0) (배치당 한 번)", models[m]["W"][l], ref["post"][l]))
        nonneg = all(bool((cap[l][0] >= 0.).all() and (cap[l][1] >= 0.).all()) for l in (3, 2, 1)) and all(bool((w >= 0.).all()) for w in models[m]["W"])
        out.append(flag(f"fb.{m}.nonneg", G, tag, "P·N·W", "모든 P·N 이 0 이상의 별도 배열 · 갱신 뒤 W1~W4 ≥ 0 (음수 가중치를 만들지 않음)", nonneg, ""))
        out.append(flag(f"fb.{m}.U4", G, tag, "출력", "P4 − N4 = D4 (출력 층 U 는 BP 의 D4 와 비트 단위로 같음)", bool(np.array_equal(uss[m][0], d4_of[m])), ""))
        oi = {}
        for l in (3, 2, 1):
            right = max(max_abs(cap[l][0], ref["sig"][l][0]), max_abs(cap[l][1], ref["sig"][l][1]))
            wrong = max(max_abs(cap[l][0], ref["wrong"][l][0]), max_abs(cap[l][1], ref["wrong"][l][1]))
            oi[f"H{l}"] = {"vs_original_W": right, "vs_updated_W": wrong}
            ok = right <= TOL and wrong > 0.0 and wrong > 1000.0 * right
            rec = flag(f"fb.{m}.order{l}", G, tag, f"W{l + 1}→H{l}", f"전달 순서: 갱신 전 원본 W{l + 1} 로 P·N 을 완성한 뒤 갱신", ok,
                       f"원본 W 기준 최대 차 {fmt_g(right)} · 갱신 후 W 로 전달했다면 최대 차 {fmt_g(wrong)} "
                       f"(통과: 앞의 값 ≤ {TOL:g} 이고 뒤의 값이 앞의 값의 1000 배 초과)", warn=right <= TOL)
            rec.update(max_abs_diff=right, wrong_order_diff=wrong, tol=TOL)
            out.append(rec)
        order_info[m] = oi
    same_sig = all(np.array_equal(caps["B"][l][0], caps["C"][l][0]) and np.array_equal(caps["B"][l][1], caps["C"][l][1]) for l in (3, 2, 1))
    same_w = all(np.array_equal(a, b) for a, b in zip(models["B"]["W"], models["C"]["W"]))
    out.append(flag("fb.BC.signals", G, "B·C", "P·N·W", "B 와 C 의 첫 배치 교정 신호 P·N 과 갱신된 W1~W4 가 비트 단위로 같음", same_sig and same_w,
                    f"신호 같음 {same_sig} · W 같음 {same_w}"))
    r = [(h > 0.).mean(axis=0) for h in hsC[1:]]
    exp_th = [np.maximum(t + THETA_LR * t * (rr - TARGET_RATE), 0.) for t, rr in zip(th0, r)]
    for l in range(3):
        out.append(compare(f"fb.C.theta{l + 1}", G, "C", f"θ{l + 1}", f"C 의 첫 배치 뒤 θ{l + 1} = max(0, θ0 + {THETA_LR:g}·θ0·(r − {TARGET_RATE:g})) (r = 이 배치의 발화 비율)",
                           models["C"]["th"][l], exp_th[l]))
    b_kept = all(np.array_equal(a, b) for a, b in zip(models["B"]["th"], th0))
    c_moved = any(not np.array_equal(a, b) for a, b in zip(models["C"]["th"], th0))
    out.append(flag("fb.BC.theta", G, "B·C", "θ", "B 의 θ 는 θ0 그대로 · C 의 θ 만 바뀜 (다음 배치부터 B·C 가 달라질 수 있음) · C 의 θ0 사본은 그대로",
                    b_kept and c_moved and all(np.array_equal(a, b) for a, b in zip(models["C"]["th0"], th0)),
                    f"B 그대로 {b_kept} · C 바뀜 {c_moved} · C 의 θ 평균 " + " / ".join(fmt_g(float(t.mean())) for t in models["C"]["th"])))
    for l in (3, 2, 1):
        out.append(compare(f"fb.D.D{l}", G, "D", f"H{l}", f"D 의 D_prev (H{l}) = einsum 기준 (D·W)⊙(H > 0)", caps["D"][l], refD["sig"][l]))
    for l in (3, 2, 1, 0):
        out.append(compare(f"fb.D.{MATS[l]}", G, "D", MATS[l], f"D 의 갱신된 {MATS[l]} = einsum 기준 W + (η/b)·Dᵀ·H", models["D"]["W"][l], refD["post"][l]))
    # 평가가 W·θ 를 바꾸지 않음
    hb = state_hash(models["C"]["W"], models["C"]["th"])
    evaluate(models["C"]["W"], models["C"]["th"], xb, yb)
    diag_point(models["C"]["W"], models["C"]["th"], xb, yb, "C")
    out.append(flag("fb.eval_kept", G, "C", "W·θ", "평가·진단 함수가 W 와 θ 를 바꾸지 않음 (전후 해시)", state_hash(models["C"]["W"], models["C"]["th"]) == hb, ""))
    # 발산 재현 함수 = 본 학습 한 단계 (비트 단위)
    for m in METHODS:
        ma = make_model(m, w_in[m], th0)
        mb = make_model(m, w_in[m], th0)
        ce, _, _, hs, logits, _ = train_step(ma, xb, yb, BACKWARD[m])
        ops, vals = traced_step(mb, xb, yb, m)
        same_w = all(np.array_equal(a, b) for a, b in zip(ma["W"], mb["W"])) and all(np.array_equal(a, b) for a, b in zip(ma["th"] or [], mb["th"] or []))
        gap = float((logits.max(axis=1) - logits.min(axis=1)).max())
        same_v = (vals["ce"] == ce and vals["max_abs_logit"] == float(np.abs(logits).max()) and vals["gap"] == gap
                  and vals["max_H"] == [float(hs[l].max()) for l in (1, 2, 3)])
        same_main = all(np.array_equal(a, b) for a, b in zip(ma["W"], models[m]["W"]))
        all_fin = all(o["finite"] for o in ops)
        out.append(flag(f"fb.trace.{m}", G, m, "W1~W4·θ", "발산 재현용 계산 (연산별 기록) = 본 학습 한 단계 = 위 검산의 갱신 (W·θ·CE·최대 |logit|·점수 차·H 최댓값 비트 단위로 같음)",
                        same_w and same_v and same_main and all_fin,
                        f"재현 = 학습 {same_w} · 기록값 같음 {same_v} · 학습 = 검산 {same_main} · 모든 연산 유한 {all_fin} · 기록 연산 {len(ops)} 개"))
    out.append(flag("fb.inputs_init_kept", G, "공통", "-", "검산이 원래 초기 W·θ0 를 바꾸지 않음 (복사본 사용)", state_hash(list(WD) + list(WP), th0) == h_all, ""))
    sums = {"A_ce": fw["A"][2], "B_ce": fw["B"][2], "D_ce": fw["D"][2]}
    for m in ("A", "B"):
        sums[f"{m}_P3"] = float(caps[m][3][0].sum())
        sums[f"{m}_N3"] = float(caps[m][3][1].sum())
    refs_out = []
    for key, name, refv in FIRST_BATCH_REF:
        v = sums[key]
        ad = abs(v - refv)
        st = ("일치" if ad <= REF_ATOL + REF_RTOL * abs(refv) else "불일치 (경고)") if standard else "적용 안 됨"
        refs_out.append({"key": key, "name": name, "reference": refv, "computed": v, "abs_diff": ad, "rel_diff": ad / abs(refv) if refv else None, "status": st})
    first5 = [int(v) for v in idx[:5]]
    idx_ref = {"reference": list(FIRST_IDX_REF), "computed": first5,
               "status": ("일치" if first5 == list(FIRST_IDX_REF) else "불일치 (경고)") if standard else "적용 안 됨"}
    signals: dict[str, Any] = {}
    for m in ("A", "B", "C"):
        for l in (3, 2, 1):
            pp, nn = caps[m][l]
            signals[f"{m}.H{l}"] = {"P_sum": float(pp.sum()), "N_sum": float(nn.sum()), "PmN_abs_sum": float(np.abs(pp - nn).sum()),
                                    "cancellation": (1.0 - float(np.abs(pp - nn).sum()) / float((pp + nn).sum())) if float((pp + nn).sum()) > 0 else None}
    for l in (3, 2, 1):
        signals[f"D.H{l}"] = {"D_sum": float(caps["D"][l].sum()), "D_abs_sum": float(np.abs(caps["D"][l]).sum())}
    record = {"batch_indices_first5": first5, "first_index_reference": idx_ref, "batch_n": int(len(idx)),
              "ce": {"A": fw["A"][2], "B": fw["B"][2], "C": fw["B"][2], "D": fw["D"][2]},
              "correct": {m: int(np.count_nonzero(fw[k][1].argmax(axis=1) == yb)) for m, k in (("A", "A"), ("B", "B"), ("C", "B"), ("D", "D"))},
              "references": refs_out, "reference_applicable": standard, "order_check": order_info, "signal_sums": signals,
              "theta_C_after_first_batch_mean": [float(t.mean()) for t in models["C"]["th"]],
              "first_batch_firing_rate": {m: [float((h > 0.).mean()) for h in hs_of[m][1:]] for m in ("A", "B", "D")},
              "reference_impl_seconds": ref_s, "forward_reference_seconds": fwd_s,
              "note": "같은 초기 W·θ 의 복사본으로 첫 실제 배치를 방식마다 한 단계씩 계산했다. 검산 뒤 본 학습은 원래 초기값에서 다시 시작한다."}
    expect = {m: {"W": clone(models[m]["W"]), "th": clone_th(models[m]["th"])} for m in METHODS}
    return record, out, expect


# ======================================================================
# 실험 (데이터 확인 뒤: 분할·초기값·임계값 → 컴파일 → 검산 → 워밍업 → 속도 측정 → 본 학습 → 모델 선택 → 최종 테스트 → 저장)
# ======================================================================
def better(n_correct: int, ce: float, best: dict[str, Any] | None) -> bool:
    """검증 정확도가 높은 쪽 → 같으면 검증 CE 가 낮은 쪽 → 그래도 같으면 이른 에포크 (기존 유지)."""
    if best is None:
        return True
    if n_correct != best["val_correct"]:
        return n_correct > best["val_correct"]
    return ce < best["val_ce"]


def quartiles(vals: Sequence[float]) -> dict[str, Any]:
    if not len(vals):
        return {"median": None, "q1": None, "q3": None, "iqr": None, "n": 0}
    q1, med, q3 = (float(v) for v in np.percentile(np.asarray(vals, dtype=np.float64), [25, 50, 75]))
    return {"median": med, "q1": q1, "q3": q3, "iqr": q3 - q1, "n": len(vals), "min": float(min(vals)), "max": float(max(vals))}


def longest_run(flags: np.ndarray) -> tuple[int, int]:
    """참 (True) 이 연속한 가장 긴 길이와 그 시작 위치 (0 기준 · 없으면 (0, −1))."""
    best, start, cur, cur_start = 0, -1, 0, 0
    for i, f in enumerate(flags.tolist()):
        if f:
            if cur == 0:
                cur_start = i
            cur += 1
            if cur > best:
                best, start = cur, cur_start
        else:
            cur = 0
    return best, start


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
        self.checks: dict[str, list[dict[str, Any]]] = {"input": list(data["checks"]), "split": [], "init": [], "examples": [], "first_batch": [],
                                                       "integrity": [], "first_step": []}
        self.init_info: dict[str, Any] = {}
        self.first_batch: dict[str, Any] | None = None
        self.first_expect: dict[str, dict[str, Any]] | None = None
        self.compile: dict[str, Any] | None = None
        self.warmup: dict[str, Any] | None = None
        self.bench: dict[str, Any] | None = None
        self.bench_raw: list[list[Any]] = []
        self.history: list[dict[str, Any]] = []
        self.diag: list[dict[str, Any]] = []                                # 고정 검증 표본 진단 (시작 전 · 첫 에포크 100 배치마다 · 에포크 끝)
        self.batch_logs: list[dict[str, Any]] = []                          # 배치별 기록 (시간 측정 밖 · 끝에 batches.csv 로 묶어 씀)
        self.conn_rows: list[dict[str, Any]] = []                           # 에포크·층별 연결 상태 (connections.csv)
        self.trace_rows: list[list[Any]] = []                               # 발산 재현 기록 (failure_trace.csv)
        self.events: dict[str, list[dict[str, Any]]] = {m: [] for m in METHODS}   # 상한 초과 확인 · 정밀 확인 등
        self.large: dict[str, dict[str, Any]] = {m: {"count": 0, "first": None} for m in METHODS}
        self.h3zero: dict[str, dict[str, Any]] = {m: {"count": 0, "longest": 0, "longest_at": None, "cur": 0, "first": None} for m in METHODS}
        self.careful: dict[str, bool] = {m: False for m in METHODS}
        self.careful_batches: dict[str, int] = {m: 0 for m in METHODS}
        self.cum_batches: dict[str, int] = {m: 0 for m in METHODS}
        self.diag_calls = 0
        self.integrity_ok: list[bool] = []
        self.best: dict[str, dict[str, Any] | None] = {m: None for m in METHODS}
        self.failures: dict[str, dict[str, Any] | None] = {m: None for m in METHODS}
        self.last_val: dict[str, dict[str, Any] | None] = {m: None for m in METHODS}
        self.test: dict[str, Any] | None = None
        self.env: dict[str, Any] = {}
        self.times = {"calibrate_s": 0.0, "compile_s": 0.0, "checks_s": 0.0, "warmup_s": 0.0, "bench_s": 0.0, "train_loop_wall_s": 0.0,
                      "val_eval_s": 0.0, "diag_s": 0.0, "replay_s": 0.0, "careful_s": 0.0, "test_eval_s": 0.0, "save_s": 0.0}
        self.epochs_done = 0
        self.elapsed_s = 0.0
        self.saved_ok = False
        root = script_dir() / "runs_v29"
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
            self.status_detail = f"단계 '{self.stage}'" + (f" · 방식 {label(w['method'])} · 에포크 {w.get('epoch')} · 진행 중이던 배치 {w.get('batch'):,} "
                                                           f"(이 에포크 완료 {w.get('completed_batches_in_epoch', 0):,} 배치)" if w.get("method") else "")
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

    # ---------------------------------------------------------------- 준비 (분할 · 초기값 · 임계값)
    def _prepare(self) -> None:
        self.stage = "분할·초기값·임계값"
        d = self.data
        self.X, self.y, self.T, self.t = d["X"], d["y"], d["T"], d["t"]
        self.train_idx, self.val_mask, self.val_alloc = make_split(self.y)
        self.V, self.v = self.X[self.val_mask], self.y[self.val_mask]
        val_idx = np.flatnonzero(self.val_mask)
        sc = self.checks["split"]
        G = "분할"
        sc.append(flag("split.sizes", G, "공통", "-", "학습 50,000 · 검증 10,000 (층화 분할)", (len(self.train_idx), len(val_idx)) == (50000, 10000),
                       f"학습 {len(self.train_idx):,} · 검증 {len(val_idx):,} · 검증 숫자별 {self.val_alloc.tolist()}"))
        disjoint = int(np.intersect1d(self.train_idx, val_idx).size) == 0
        union = bool(np.array_equal(np.union1d(self.train_idx, val_idx), np.arange(N_TRAIN_ALL)))
        sc.append(flag("split.disjoint", G, "공통", "-", "학습·검증이 겹치지 않고 합치면 공식 훈련 60,000 전체", disjoint and union, f"겹침 없음 {disjoint} · 합집합 {union}"))
        counts_ok = np.bincount(self.v, minlength=10).tolist() == self.val_alloc.tolist()
        sc.append(flag("split.counts", G, "공통", "-", "검증 숫자별 수 = 배정 수", counts_ok, f"{np.bincount(self.v, minlength=10).tolist()}"))
        nb = -(-len(self.train_idx) // BATCH)
        sc.append(flag("split.batches", G, "공통", "-", "에포크당 3,125 배치 (네 방식 같은 순서·배치 경계)", nb == 3125, f"{nb:,} 배치 (배치 {BATCH})"))
        self.n_batches = nb
        self.WD = init_bp()
        hd = sha256_array(*self.WD)
        self.WP = init_positive(self.WD[3])
        wd_kept = sha256_array(*self.WD) == hd
        self.cal_idx = order(self.train_idx, 1)[:CAL_N]
        cal_x = self.X[self.cal_idx]
        hp = sha256_array(*self.WP)
        t0 = time.perf_counter()
        self.th0 = calibrate(self.WP, cal_x)                                # 초기 임계값 산출 (W 는 읽기만)
        self.times["calibrate_s"] = time.perf_counter() - t0
        wp_kept = sha256_array(*self.WP) == hp
        self.init_hash = state_hash(list(self.WD) + list(self.WP), self.th0)
        self.th0_hash = sha256_array(*self.th0)
        self.cal_x = cal_x
        self.hash_flags = {"WD_kept": wd_kept, "WP_kept_calib": wp_kept}
        self.diag_x, self.diag_y = self.V[:DIAG_N], self.v[:DIAG_N]
        self.env = env_record()
        say(f"\n[초기화·임계값] D = V26 init_bp · A·B·C = init_positive (로그정규 σ {INIT_LOG_SIGMA:g} · 행 합 1 · W4 는 D 의 초기 W4 를 열마다 이동) · "
            f"θ0 = 첫 에포크 순서 앞 {CAL_N} 장의 {THETA_QUANTILE:g} 분위수 · 산출 {self.times['calibrate_s']:.3f}초")
        say("  θ0 평균 H1/H2/H3 " + " / ".join(f"{float(t.mean()):.8f}" for t in self.th0)
            + " · 최소 " + " / ".join(fmt_g(float(t.min())) for t in self.th0) + " · 최대 " + " / ".join(fmt_g(float(t.max())) for t in self.th0))

    def _compile(self) -> None:
        self.stage = "Numba 컴파일"
        t0 = time.perf_counter()
        a = np.ones((2, 3), dtype=np.float64)
        h = np.array([[1., 0., 2.], [0., 1., 0.]], dtype=np.float64)
        relu_mask(a, h)
        w = np.array([[0.5, 0., 2.], [0., -1., 3.]], dtype=np.float64)
        prev = np.ascontiguousarray(np.array([[True, True, False], [False, False, True]]))
        r1 = scan_w(w)
        r2 = scan_edges(w, prev)
        sec = time.perf_counter() - t0
        self.times["compile_s"] = sec
        ok = (a.tolist() == [[1., 0., 1.], [0., 1., 0.]] and tuple(r1) == (0, 2, 3.0, -1.0) and tuple(r2) == (0, 2, 3.0, -1.0, 1, 1)
              and prev.tolist() == [[True, False, True], [False, False, True]])
        self.compile = {"seconds": sec, "result_ok": ok, "relu_mask": a.tolist(), "scan_w": [float(v) for v in r1], "scan_edges": [float(v) for v in r2],
                        "signatures": {f.__name__: [str(s) for s in getattr(f, "signatures", [])] for f in (relu_mask, scan_w, scan_edges)}}
        say(f"\n[컴파일] Numba relu_mask · scan_w · scan_edges {sec:.2f}초 (시간 측정 전에 끝냄) · 결과 {'정상' if ok else '이상'}")
        if not ok:
            raise CheckFailed(f"Numba 함수 결과가 이상하다: relu_mask {a.tolist()} · scan_w {r1} · scan_edges {r2} · prev {prev.tolist()}",
                              "미완료 — Numba 컴파일 확인 실패 (본 학습 안 함)")

    # ---------------------------------------------------------------- 검산
    def _all_checks(self) -> list[dict[str, Any]]:
        return [c for g in ("input", "split", "init", "examples", "first_batch", "integrity", "first_step") for c in self.checks[g]]

    def _run_checks(self) -> None:
        self.stage = "학습 전 검산"
        t0 = time.perf_counter()
        say("\n[검산] 학습 전 수식 검산 (시간 측정 밖 · 복사본)")
        ic, self.init_info = init_checks(self.WD, self.WP, self.th0, self.cal_x, self.cal_idx, self.train_idx, self.hash_flags, self.data["standard"])
        self.checks["init"] = ic
        self.checks["examples"] = example_checks()
        idx = order(self.train_idx, 1)[:BATCH]
        fb, fbc, self.first_expect = first_batch_check(self.WD, self.WP, self.th0, self.X[idx], self.y[idx], idx, self.data["standard"])
        self.first_batch = fb
        self.checks["first_batch"] = fbc
        self.checks["integrity"].append(flag("int.init_after_checks", "무결성", "공통", "-", "검산 뒤 초기 W (D·A~C) 와 θ0 해시 그대로",
                                             state_hash(list(self.WD) + list(self.WP), self.th0) == self.init_hash, ""))
        self.times["checks_s"] = time.perf_counter() - t0
        groups: dict[str, list[int]] = {}
        for c in self._all_checks():
            g = groups.setdefault(c["group"], [0, 0])
            g[0] += c["status"] == "통과"
            g[1] += 1
        say("  " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()) + f" · 검산 시간 {fmt_s(self.times['checks_s'])}"
            f" (그중 간선별 기준 {fb['reference_impl_seconds']:.2f}초 · 순전파 기준 {fb['forward_reference_seconds']:.2f}초)")
        ir = fb["first_index_reference"]
        say(f"  첫 배치: 인덱스 앞 5 개 {fb['batch_indices_first5']} (요청서 {ir['reference']} → {ir['status']}) · 정답 "
            + " · ".join(f"{m} {fb['correct'][m]}/{fb['batch_n']}" for m in METHODS))
        for r in fb["references"]:
            say(f"  참고값 {r['name']}: 요청서 {r['reference']:.15g} · 계산 {r['computed']:.15g} · 차 {fmt_g(r['abs_diff'])} → {r['status']}")
        for r in self.init_info["theta_references"]:
            say(f"  참고값 {r['name']}: 요청서 {r['reference']:.8f} (반올림) · 계산 {r['computed']:.10f} · 차 {fmt_g(r['abs_diff'])} → {r['status']}")
        if not fb["reference_applicable"]:
            say(f"    ({self.data['standard_reason']})")
        mx = {k: max([(c.get("max_abs_diff") or 0.0) for c in fbc if c["id"].startswith(k)] or [0.0])
              for k in ("fb.A.P", "fb.A.N", "fb.A.pre", "fb.A.W", "fb.B.P", "fb.B.N", "fb.B.pre", "fb.B.W", "fb.D.")}
        say(f"  간선별 기준 대비 최대 차 — A: P {fmt_g(mx['fb.A.P'])} · N {fmt_g(mx['fb.A.N'])} · 하한 직전 W {fmt_g(mx['fb.A.pre'])} · 갱신된 W {fmt_g(mx['fb.A.W'])}"
            f" · B·C: P {fmt_g(mx['fb.B.P'])} · N {fmt_g(mx['fb.B.N'])} · 하한 직전 W {fmt_g(mx['fb.B.pre'])} · 갱신된 W {fmt_g(mx['fb.B.W'])} · D {fmt_g(mx['fb.D.'])}")
        lin = next((c for c in fbc if c["id"] == "fb.A.linear"), None)
        if lin:
            say(f"  A 의 logits 대 X·(W4W3W2W1)ᵀ 최대 차 {fmt_g(lin.get('max_abs_diff'))} → {lin['status']}")
        tr = [c for c in fbc if c["id"].startswith("fb.trace.")]
        say("  발산 재현용 계산 = 본 학습 한 단계 (비트 단위): " + " · ".join(f"{c['condition']} {'예' if c['status'] == '통과' else '아니오'}" for c in tr))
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
    def _new_model(self, m: str) -> dict[str, Any]:
        return make_model(m, self.WD if m == "D" else self.WP, self.th0)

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
            md = self._new_model(m)
            init_wstate(md, False)
            for bi, (xb, yb) in enumerate(self.bench_batches[:WARMUP_BATCHES]):
                ce, _, _, hs, logits, us = train_step(md, xb, yb, BACKWARD[m])
                rec, cause = observe(ce, hs, logits, md, us, False)
                if cause is not None or not (rec["bound"] <= PRE_LIMIT):
                    nonfinite[m] = {"batch": bi + 1, "where": cause[0] if cause else rec["bound_where"], "cause": cause[1] if cause else "상한 확인 범위 초과"}
                    break
        kept = state_hash(list(self.WD) + list(self.WP), self.th0) == self.init_hash
        self.checks["integrity"].append(flag("int.init_after_warmup", "무결성", "공통", "-", "워밍업 뒤 초기 W·θ0 해시 그대로 (복제본 사용)", kept, ""))
        self.times["warmup_s"] = time.perf_counter() - t0
        self.warmup = {"batches_per_method": min(WARMUP_BATCHES, len(self.bench_batches)), "methods": list(METHODS), "seconds": self.times["warmup_s"],
                       "nonfinite_at": nonfinite}
        say(f"\n[워밍업] 네 방식 각 {self.warmup['batches_per_method']} 배치 (첫 에포크 앞부분 · 복제본) · {self.times['warmup_s']:.2f}초"
            + (f" · 비유한 값: {nonfinite}" if nonfinite else ""))
        if not kept:
            raise CheckFailed("워밍업 뒤 초기 W·θ0 해시가 바뀌었다 — 학습을 시작하지 않는다.", "미완료 — 무결성 검사 실패 (본 학습 안 함)")

    def _bench(self) -> None:
        """매 라운드 각 방식은 초기 W·θ 를 새로 복제해 첫 에포크의 같은 BENCH_BATCHES 배치를 연속 갱신한다 (가중치는 폐기).
        배치마다 시간 측정 밖에서 유한성과 가려질 수 있는 값의 상한을 확인하고, 문제가 있으면 그 방식의 그 라운드를 멈추고 불완전으로 표시한다.
        연결 전환 집계는 하지 않는다."""
        self.stage = "속도 측정"
        t0 = time.perf_counter()
        batches = self.bench_batches[:BENCH_BATCHES]
        nb = len(batches)
        rounds = []
        say(f"\n[속도 측정] 첫 에포크의 같은 {nb} 배치 × {BENCH_ROUNDS} 라운드 (순서 {' · '.join(ORDERS)} 순환) · 라운드 평균 ms/배치 (순수 학습 / 역방향·갱신)")
        for r in range(BENCH_ROUNDS):
            seq = ORDERS[r % len(ORDERS)]
            rr: dict[str, Any] = {"round": r + 1, "order": seq, "methods": {}}
            for pos, m in enumerate(seq):
                self.stage = f"속도 측정 라운드 {r + 1} {label(m)}"
                md = self._new_model(m)
                init_wstate(md, False)
                bw = BACKWARD[m]
                f_ns: list[int] = []
                b_ns: list[int] = []
                bad = None
                for bi, (xb, yb) in enumerate(batches):
                    ce, f, bk, hs, logits, us = train_step(md, xb, yb, bw)
                    f_ns.append(f)
                    b_ns.append(bk)
                    rec, cause = observe(ce, hs, logits, md, us, False)      # 시간 측정 밖
                    if cause is not None:
                        bad = {"batch": bi + 1, "where": cause[0], "cause": cause[1]}
                        break
                    if not (rec["bound"] <= PRE_LIMIT):
                        bad = {"batch": bi + 1, "where": rec["bound_where"], "cause": f"가려질 수 있는 비유한 값의 상한 확인 범위 초과 ({fmt_g(rec['bound'])})"}
                        break
                done = len(f_ns)
                for bi in range(done):
                    self.bench_raw.append([r + 1, seq, pos + 1, m, NAMES[m], bi + 1, f_ns[bi], b_ns[bi], f_ns[bi] + b_ns[bi],
                                           "정상" if bad is None or bi + 1 < done else "비유한·확인 불가 (라운드 중단)"])
                fwd_ms = sum(f_ns) / 1e6 / done
                back_ms = sum(b_ns) / 1e6 / done
                rr["methods"][m] = {"position": pos + 1, "complete": bad is None, "batches_done": done,
                                    "pure_ms_per_batch": fwd_ms + back_ms, "backward_ms_per_batch": back_ms, "forward_ms_per_batch": fwd_ms,
                                    "pure_ns_total": sum(f_ns) + sum(b_ns), "backward_ns_total": sum(b_ns), "forward_ns_total": sum(f_ns),
                                    "nonfinite": bad, "final_state_sha256": state_hash(md["W"], md["th"]) if bad is None else None}
            rounds.append(rr)
            say(f"  라운드 {r + 1:>2}/{BENCH_ROUNDS} ({seq}): " + " · ".join(
                (f"{m} {rr['methods'][m]['pure_ms_per_batch']:.4f} / {rr['methods'][m]['backward_ms_per_batch']:.4f}" if rr["methods"][m]["complete"]
                 else f"{m} 불완전 (배치 {rr['methods'][m]['nonfinite']['batch']})") for m in METHODS))
        summ = {}
        for m in METHODS:
            ok_rounds = [rr for rr in rounds if rr["methods"][m]["complete"]]
            summ[m] = {k: quartiles([rr["methods"][m][f"{k}_ms_per_batch"] for rr in ok_rounds]) for k in ("pure", "backward", "forward")}
            summ[m]["normal_rounds"] = len(ok_rounds)
            summ[m]["incomplete_rounds"] = [rr["round"] for rr in rounds if not rr["methods"][m]["complete"]]
            summ[m]["all_rounds_reference"] = {k: quartiles([rr["methods"][m][f"{k}_ms_per_batch"] for rr in rounds]) for k in ("pure", "backward")}
            hashes = {rr["methods"][m]["final_state_sha256"] for rr in ok_rounds}
            summ[m]["deterministic_across_rounds"] = len(hashes) == 1 if ok_rounds else None
        kept = state_hash(list(self.WD) + list(self.WP), self.th0) == self.init_hash
        self.checks["integrity"].append(flag("int.init_after_bench", "무결성", "공통", "-", "속도 측정 뒤 초기 W·θ0 해시 그대로 (라운드마다 새 복제본)", kept, ""))
        det = [summ[m]["deterministic_across_rounds"] for m in METHODS]
        self.checks["integrity"].append(flag("int.bench_deterministic", "무결성", "공통", "-",
                                             "같은 방식의 정상 라운드 끝 W·θ 가 모두 비트 단위로 같음 (단일 스레드 결정성)",
                                             all(v is not False for v in det),
                                             " · ".join(f"{m} {summ[m]['deterministic_across_rounds']} (정상 {summ[m]['normal_rounds']}/{BENCH_ROUNDS})" for m in METHODS),
                                             warn=True))
        self.times["bench_s"] = time.perf_counter() - t0
        self.bench = {"batches": nb, "rounds": rounds, "summary": summ, "orders": list(ORDERS),
                      "note": "단기 측정 — 첫 에포크의 같은 배치를 라운드마다 초기 W·θ 복제본에서 학습 (가중치 폐기). 정상 라운드 평균의 중앙값과 사분위 범위. "
                              "불완전 라운드는 중앙값에서 뺀다. 연결 전환 집계는 하지 않는다."}
        say("  중앙값 [Q1~Q3] ms/배치 (정상 라운드만)")
        rows = []
        for m in METHODS:
            sm = summ[m]
            if sm["normal_rounds"]:
                rows.append([label(m), f"{sm['pure']['median']:.4f} [{sm['pure']['q1']:.4f}~{sm['pure']['q3']:.4f}]",
                             f"{sm['backward']['median']:.4f} [{sm['backward']['q1']:.4f}~{sm['backward']['q3']:.4f}]",
                             f"{sm['forward']['median']:.4f}", f"{sm['normal_rounds']}/{BENCH_ROUNDS}"])
            else:
                rows.append([label(m), "-", "-", "-", f"0/{BENCH_ROUNDS}"])
        for line in table(["방식", "순수 학습", "역방향·갱신", "순전파·출력 오차", "정상 라운드"], rows):
            say(line)
        if not kept:
            raise CheckFailed("속도 측정 뒤 초기 W·θ0 해시가 바뀌었다 — 학습을 시작하지 않는다.", "미완료 — 무결성 검사 실패 (본 학습 안 함)")

    # ---------------------------------------------------------------- 본 학습
    def _train(self) -> None:
        self.stage = "본 학습 준비"
        self.models = {m: self._new_model(m) for m in METHODS}              # 다시 초기화: 초기 W·θ0 를 방식마다 깊은 복사
        arrs = {m: list(self.models[m]["W"]) + list(self.models[m]["th"] or []) + list(self.models[m]["th0"] or []) for m in METHODS}
        shared = sum(shares_any(arrs[a], arrs[b]) for i, a in enumerate(METHODS) for b in METHODS[i + 1:])
        shared += sum(shares_any(arrs[m], list(self.WD) + list(self.WP) + list(self.th0)) for m in METHODS)
        c_self = shares_any(self.models["C"]["th"], self.models["C"]["th0"])
        same = all(state_hash(self.models[m]["W"]) == sha256_array(*(self.WD if m == "D" else self.WP)) for m in METHODS)
        same &= all(sha256_array(*self.models[m]["th"]) == self.th0_hash for m in ("B", "C")) and sha256_array(*self.models["C"]["th0"]) == self.th0_hash
        same &= self.models["A"]["th"] is None and self.models["D"]["th"] is None
        self.checks["integrity"].append(flag("int.models_independent", "무결성", "공통", "W·θ",
                                             "본 학습 네 모델 = 초기 W 의 깊은 복사 (D 는 init_bp · A~C 는 init_positive) · B·C 의 θ 와 C 의 θ0 는 θ0 의 독립 복사본 · "
                                             "A·D 는 θ 없음 · 메모리 공유 없음", same and shared == 0 and c_self == 0,
                                             f"해시 같음 {same} · 모델 사이·원본과 공유 {shared} · C 의 θ↔θ0 공유 {c_self}"))
        if not (same and shared == 0 and c_self == 0):
            raise CheckFailed("본 학습 모델이 초기값과 다르거나 메모리를 공유한다 — 학습을 시작하지 않는다.", "미완료 — 무결성 검사 실패 (본 학습 안 함)")
        for m in METHODS:
            init_wstate(self.models[m], True)
            self._conn_row(m, 0, "초기", [0, 0, 0, 0], [0, 0, 0, 0])
        say(f"\n[본 학습] 네 방식 · 에포크 1~{EPOCHS} · 배치 {BATCH} · 에포크당 {self.n_batches:,} 배치 · 에포크별 실행 순서 {' → '.join(ORDERS)} 순환")
        say(f"  진단 (시간 측정 밖 · 검증 세트 앞 {DIAG_N} 장 · 갱신 없음): 시작 전 · 첫 에포크 {DIAG_EVERY} 배치마다 · 매 에포크 끝. "
            f"매 에포크 끝 전체 검증 10,000 장으로 예측 쏠림 · H3 가 모두 0 인 이미지 · 점수가 모두 같은 이미지를 따로 센다.")
        for m in METHODS:
            say(self._diag_line(self._diag(m, 0, 0, 0, "시작 전")))
        for e in range(1, EPOCHS + 1):
            o = order(self.train_idx, e)                                     # 이 에포크에 한 번만 만들어 네 방식이 같은 순서·배치 경계를 쓴다
            seq = ORDERS[(e - 1) % len(ORDERS)]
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
            pd_ = res["D"].get("pred")
            for m in METHODS:
                r = res[m]
                if m == "D":
                    r["val_diff_vs_bp"] = 0 if r.get("pred") is not None else None
                else:
                    r["val_diff_vs_bp"] = int(np.count_nonzero(r["pred"] != pd_)) if (r.get("pred") is not None and pd_ is not None) else None
            for m in METHODS:
                self.history.append({k: v for k, v in res[m].items() if k != "pred"})
            self.epochs_done = e
            self._print_epoch(e, seq, res)
            self._save_progress()
        kept = sha256_array(*self.th0) == self.th0_hash and all(np.array_equal(a, b) for a, b in zip(self.models["B"]["th"], self.th0))
        self.checks["integrity"].append(flag("int.theta_fixed", "무결성", "B·θ0", "θ", "본 학습 뒤에도 원본 θ0 와 B 의 θ 가 그대로 (B 의 θ 는 학습 중 바뀌지 않음)", kept, ""))
        self.checks["integrity"].append(flag("int.diag_no_effect", "무결성", "공통", "W·θ",
                                             "진단·평가·재현이 학습 W·θ 와 선택 모델을 바꾸지 않음 (전후 해시 비교)", all(self.integrity_ok),
                                             f"확인 {len(self.integrity_ok)} 회 중 해시 같음 {sum(self.integrity_ok)} 회 (진단 {self.diag_calls} 회 포함)"))

    def _train_epoch(self, m: str, e: int, o: np.ndarray, seq: str, pos: int) -> dict[str, Any]:
        row: dict[str, Any] = {"epoch": e, "method": m, "name": NAMES[m], "order": seq, "position": pos, "status": "완료"}
        if self.failures[m]:
            row["status"] = "건너뜀 (앞선 발산·실패)"
            return row
        self.stage = f"본 학습 {label(m)} 에포크 {e}"
        md = self.models[m]
        ws = md["W"]
        bw = BACKWARD[m]
        X, y = self.X, self.y
        n = int(len(o))
        nbat = -(-n // BATCH)
        cum0 = self.cum_batches[m]
        log = {"method": m, "epoch": e, "cum0": cum0, "n": 0, "last": "정상", "ce": np.full(nbat, np.nan), "lmax": np.full(nbat, np.nan),
               "gap": np.full(nbat, np.nan), "hmax": np.full((nbat, 3), np.nan), "nofire": np.zeros((nbat, 3), dtype=np.int64),
               "bsize": np.zeros(nbat, dtype=np.int64), "wabs": np.full((nbat, 4), np.nan), "zeros": np.zeros((nbat, 4), dtype=np.int64),
               "p2z": np.zeros((nbat, 4), dtype=np.int64), "z2p": np.zeros((nbat, 4), dtype=np.int64), "theta": np.full((nbat, 3), np.nan),
               "bound": np.full(nbat, np.nan), "careful": np.zeros(nbat, dtype=bool),
               "f_ns": np.zeros(nbat, dtype=np.int64), "b_ns": np.zeros(nbat, dtype=np.int64)}
        self.batch_logs.append(log)
        fwd_ns = back_ns = 0
        ce_sum = 0.0
        nb = 0
        bi = -1
        snap: dict[str, Any] | None = None
        lg = self.large[m]
        hz = self.h3zero[m]
        t_wall = time.perf_counter()
        try:
            for bi, s in enumerate(range(0, n, BATCH)):
                if bi % SNAP_EVERY == 0:                                     # 100 배치 구간 시작 상태 (시간 측정 밖 · W·θ 사본 하나만 유지)
                    snap = {"W": clone(ws), "th": clone_th(md["th"]), "th0": clone_th(md["th0"]), "batch0": bi}
                idx = o[s:s + BATCH]                                         # 배치 추출 (시간 제외)
                xb = X[idx]
                yb = y[idx]
                careful = self.careful[m]
                if careful:                                                  # 정밀 확인 모드 (상한이 한 번 넘은 방식만 · 시간 측정 밖)
                    wb, thb = clone(ws), clone_th(md["th"])
                ce, f, bk, hs, logits, us = train_step(md, xb, yb, bw)        # t0 → t1 → t2 (순수 학습 시간)
                fwd_ns += f
                back_ns += bk
                nb += 1
                rec, cause = observe(ce, hs, logits, md, us, True)           # 여기부터 시간 측정 밖
                log["ce"][bi] = ce
                log["lmax"][bi] = rec["lmax"]
                log["gap"][bi] = rec["gap"]
                log["hmax"][bi] = rec["hmax"]
                log["nofire"][bi] = rec["nofire"]
                log["bsize"][bi] = len(idx)
                log["wabs"][bi] = rec["wabs"]
                log["zeros"][bi] = rec["zeros"]
                log["p2z"][bi] = rec["p2z"]
                log["z2p"][bi] = rec["z2p"]
                if rec["theta_mean"] is not None:
                    log["theta"][bi] = rec["theta_mean"]
                log["bound"][bi] = rec["bound"]
                log["careful"][bi] = careful
                log["f_ns"][bi] = f
                log["b_ns"][bi] = bk
                log["n"] = nb
                if cause is not None:
                    log["last"] = "비유한 (중단)"
                    raise NonFinite(m, e, bi + 1, cause[1], cause[0])
                if careful:
                    t1 = time.perf_counter()
                    bad, mism = exact_hidden_check(wb, thb, hs, us, ws)
                    self.careful_batches[m] += 1
                    self.times["careful_s"] += time.perf_counter() - t1
                    if mism:
                        self.events[m].append({"kind": "정밀 확인 불일치", "epoch": e, "batch": bi + 1, "where": mism,
                                               "note": "다시 계산한 ReLU·0 하한 결과가 실제 결과와 비트 단위로 다르다"})
                    if bad is not None:
                        log["last"] = "비유한 (정밀 확인 · 중단)"
                        raise NonFinite(m, e, bi + 1, bad[1], f"정밀 확인 · {bad[0]}")
                elif not (rec["bound"] <= PRE_LIMIT):
                    self._verify_hidden(m, snap, e, bi, o, log, rec)          # 가려진 비유한 값이 있으면 NonFinite 를 던진다
                ce_sum += ce * len(idx)
                big = None
                if rec["lmax"] >= LARGE_FINITE:
                    big = ("최대 |logit|", rec["lmax"])
                elif max(rec["hmax"]) >= LARGE_FINITE:
                    big = (f"H{int(np.argmax(rec['hmax'])) + 1} 최댓값", max(rec["hmax"]))
                elif max(rec["wabs"]) >= LARGE_FINITE:
                    big = (f"{MATS[int(np.argmax(rec['wabs']))]} 최대 |W|", max(rec["wabs"]))
                if big is not None:
                    lg["count"] += 1
                    if lg["first"] is None:
                        lg["first"] = {"epoch": e, "batch": bi + 1, "cum_batch": cum0 + bi + 1, "what": big[0], "value": big[1],
                                       "lmax": rec["lmax"], "hmax": rec["hmax"], "wabs": rec["wabs"], "ce": ce}
                if rec["nofire"][2] == len(idx):                             # 이 배치의 표본 모두 H3 가 0 (발화 정지)
                    hz["count"] += 1
                    hz["cur"] += 1
                    if hz["first"] is None:
                        hz["first"] = {"epoch": e, "batch": bi + 1, "cum_batch": cum0 + bi + 1}
                    if hz["cur"] > hz["longest"]:
                        hz["longest"] = hz["cur"]
                        hz["longest_at"] = {"end_epoch": e, "end_batch": bi + 1, "end_cum_batch": cum0 + bi + 1}
                else:
                    hz["cur"] = 0
                if e == 1 and bi == 0:
                    self._first_step_check(m)
                if e == 1 and (bi + 1) % DIAG_EVERY == 0:
                    dr = self._diag(m, e, bi + 1, cum0 + bi + 1, f"첫 에포크 {DIAG_EVERY} 배치마다")
                    if (bi + 1) % 500 == 0:
                        say(self._diag_line(dr))
        except NonFinite as exc:
            self.cum_batches[m] += nb
            self.times["train_loop_wall_s"] += time.perf_counter() - t_wall
            rec = exc.record
            prev = [h for h in self.history if h["method"] == m and h.get("pure_ns") is not None]
            rec.update(cum_batch=cum0 + nb, batches_executed=self.cum_batches[m],
                       time_until_stop_s={"pure": (sum(h["pure_ns"] for h in prev) + fwd_ns + back_ns) / 1e9,
                                          "backward": (sum(h["backward_ns"] for h in prev) + back_ns) / 1e9,
                                          "forward": (sum(h["forward_ns"] for h in prev) + fwd_ns) / 1e9},
                       last_stats={"ce": log["ce"][bi], "max_abs_logit": log["lmax"][bi], "max_score_gap": log["gap"][bi],
                                   "max_H": log["hmax"][bi].tolist(), "W_absmax_after": log["wabs"][bi].tolist(),
                                   "previous_batch": ({"ce": log["ce"][bi - 1], "max_abs_logit": log["lmax"][bi - 1], "max_H": log["hmax"][bi - 1].tolist(),
                                                       "W_absmax": log["wabs"][bi - 1].tolist()} if bi > 0 else None)})
            say(f"  [발산] {exc} — 이 방식만 여기서 멈추고 나머지 방식은 계속한다. 마지막 구간을 다시 계산해 원인 연산을 찾는다 (시간 측정 밖).")
            if "replay" not in rec:
                t1 = time.perf_counter()
                keep = state_hash(ws, md["th"]) + (state_hash(self.best[m]["W"], self.best[m]["th"]) if self.best[m] else "")
                try:
                    rec["replay"] = self._replay(m, snap, e, bi, o, log, record_rows=True)
                except Exception as rexc:                                   # noqa: BLE001 — 재현 실패는 기록만 하고 계속한다
                    rec["replay"] = {"error": f"{type(rexc).__name__}: {rexc}", "traceback": traceback.format_exc(), "first_nonfinite": None}
                kept = keep == state_hash(ws, md["th"]) + (state_hash(self.best[m]["W"], self.best[m]["th"]) if self.best[m] else "")
                rec["replay"]["model_and_selected_copy_unchanged"] = kept
                self.integrity_ok.append(kept)
                self.times["replay_s"] += time.perf_counter() - t1
            rp = rec["replay"]
            fn = rp.get("first_nonfinite")
            if fn:
                say(f"    재현: 배치 {rp['window_start_batch']}~{rp['failure_batch']} ({rp['batches_replayed']} 배치) · 처음 비유한 값 = 에포크 {fn['epoch']} 배치 {fn['batch']} 의 "
                    f"'{fn['op']}' ({fn['layer']} · NaN {fn['n_nan']} · Inf {fn['n_inf']} (그중 −Inf {fn['n_neginf']})) · 원래 실행과 "
                    + ("같음" if rp["matches_original"] else "다름 — " + rp["note"]))
            else:
                say(f"    재현: {rp.get('note') or rp.get('error')}")
            self.failures[m] = rec
            row.update(status="발산", failure=rec, batches=nb, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns)
            self._epoch_stats(row, log)
            self._conn_row(m, e, "발산 (멈춘 배치까지)", log["p2z"][:nb].sum(axis=0).tolist(), log["z2p"][:nb].sum(axis=0).tolist())
            return row
        except (CheckFailed, KeyboardInterrupt) as exc:
            self.cum_batches[m] += nb
            self.where = {"method": m, "epoch": e, "batch": bi + 1, "completed_batches_in_epoch": nb}   # batch = 멈출 때 진행 중이던 배치
            if isinstance(exc, KeyboardInterrupt):
                row.update(status="중단 (Ctrl+C)", batches=nb, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns)
                self._epoch_stats(row, log)
                self.partial_row = row
            raise
        except Exception as exc:                                            # noqa: BLE001 — 한 방식의 실행 실패는 기록하고 나머지를 계속한다
            self.cum_batches[m] += nb
            rec = {"method": m, "name": NAMES[m], "epoch": e, "batch": bi + 1, "kind": "실행 실패", "cause": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc()}
            self.failures[m] = rec
            row.update(status="실행 실패", failure=rec, batches=nb, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns)
            traceback.print_exc()
            say(f"  [실행 실패] {label(m)} · 에포크 {e} · 배치 {bi + 1}: {rec['cause']} — 나머지 방식은 계속한다.")
            return row
        self.cum_batches[m] += nb
        self.times["train_loop_wall_s"] += time.perf_counter() - t_wall
        row.update(batches=nb, samples=n, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns, train_ce=ce_sum / n)
        self._epoch_stats(row, log)
        self._conn_row(m, e, "에포크 끝", log["p2z"][:nb].sum(axis=0).tolist(), log["z2p"][:nb].sum(axis=0).tolist())
        t1 = time.perf_counter()
        hb = state_hash(ws, md["th"])
        ev = evaluate(ws, md["th"], self.V, self.v)                         # 검증 (시간 측정 밖 · W·θ 고정)
        ok = state_hash(ws, md["th"]) == hb
        self.integrity_ok.append(ok)
        self.times["val_eval_s"] += time.perf_counter() - t1
        if not ok:
            raise CheckFailed(f"{label(m)} 에포크 {e}: 검증 평가가 W·θ 를 바꿨다 — 결과를 쓸 수 없어 학습을 멈춘다.", "미완료 — 무결성 검사 실패 (평가가 W·θ 를 바꿈)")
        row.update(val_top_digit=ev["top_digit"], val_top_fraction=ev["top_fraction"], val_h3_zero_images=ev["h3_zero_images"],
                   val_tied_images=ev["tied_images"], val_firing_rate=ev["firing_rate"], val_pred_counts=ev["pred_counts"],
                   theta_mean_end=[float(t.mean()) for t in md["th"]] if md["th"] is not None else None,
                   zero_edges_end=[s[2] for s in md["wstat"]])
        if not math.isfinite(ev["ce"]):
            rec = NonFinite(m, e, "검증", f"검증 CE 가 유한하지 않다 ({ev['ce']}) — 학습 배치의 값과 갱신된 W 는 유한했다", "검증 평가").record
            rec["kind"] = "수치 발산 (검증 평가)"
            self.failures[m] = rec
            row.update(status="발산", failure=rec)
            say(f"  [발산] {label(m)} · 에포크 {e} · 검증: CE 가 유한하지 않다 — 이 방식은 여기서 멈춘다.")
            return row
        nbest = better(ev["n_correct"], ev["ce"], self.best[m])
        if nbest:                                                           # 같은 에포크의 W 와 θ 를 함께 깊은 복사
            self.best[m] = {"epoch": e, "val_accuracy": ev["accuracy"], "val_ce": ev["ce"], "val_correct": ev["n_correct"], "W": clone(ws),
                            "th": clone_th(md["th"])}
        self.last_val[m] = {"epoch": e, "val_accuracy": ev["accuracy"], "val_ce": ev["ce"], "val_correct": ev["n_correct"]}
        row.update(val_accuracy=ev["accuracy"], val_ce=ev["ce"], val_correct=ev["n_correct"], new_best=nbest, pred=ev["pred"])
        self._diag(m, e, nb, self.cum_batches[m], "에포크 끝")
        return row

    def _epoch_stats(self, row: dict[str, Any], log: dict[str, Any]) -> None:
        """에포크 (또는 멈춘 배치까지) 의 배치 기록 요약 — history.csv 용 (시간 측정 밖)."""
        n = log["n"]
        if n == 0:
            return
        h3all = log["nofire"][:n, 2] == log["bsize"][:n]
        run, _ = longest_run(h3all)
        big = (log["lmax"][:n] >= LARGE_FINITE) | (log["hmax"][:n].max(axis=1) >= LARGE_FINITE) | (log["wabs"][:n].max(axis=1) >= LARGE_FINITE)
        row.update(h3_zero_batches=int(h3all.sum()), h3_zero_longest_run=int(run), nofire_samples=[int(v) for v in log["nofire"][:n].sum(axis=0)],
                   large_finite_batches=int(big.sum()), max_abs_logit_max=float(np.nanmax(log["lmax"][:n])) if np.isfinite(log["lmax"][:n]).any() else None,
                   ce_max=float(np.nanmax(log["ce"][:n])) if np.isfinite(log["ce"][:n]).any() else None,
                   pos_to_zero=[int(v) for v in log["p2z"][:n].sum(axis=0)], zero_to_pos=[int(v) for v in log["z2p"][:n].sum(axis=0)],
                   careful_batches=int(log["careful"][:n].sum()))

    def _conn_row(self, m: str, e: int, kind: str, p2z: Sequence[int], z2p: Sequence[int]) -> None:
        md = self.models[m]
        prevs = [r for r in self.conn_rows if r["method"] == m]
        for l in range(4):
            w = md["W"][l]
            st = md["wstat"][l]
            cp = [r for r in prevs if r["layer"] == MATS[l]]
            self.conn_rows.append({"method": m, "name": NAMES[m], "epoch": e, "point": kind, "layer": MATS[l], "edges": int(w.size),
                                   "zero_edges": st[2], "zero_fraction": st[2] / w.size, "pos_to_zero": int(p2z[l]), "zero_to_pos": int(z2p[l]),
                                   "pos_to_zero_cum": int(p2z[l]) + (cp[-1]["pos_to_zero_cum"] if cp else 0),
                                   "zero_to_pos_cum": int(z2p[l]) + (cp[-1]["zero_to_pos_cum"] if cp else 0),
                                   "W_max": st[0], "W_min": st[1] + 0.0, "W_mean": float(w.mean()), "nonfinite": st[3]})

    def _first_step_check(self, m: str) -> None:
        exp = (self.first_expect or {}).get(m)
        md = self.models[m]
        same = exp is not None and all(np.array_equal(a, b) for a, b in zip(md["W"], exp["W"]))
        same &= exp is not None and ((md["th"] is None and exp["th"] is None) or
                                     (md["th"] is not None and exp["th"] is not None and all(np.array_equal(a, b) for a, b in zip(md["th"], exp["th"]))))
        self.checks["first_step"].append(flag(f"fs.{m}", "본 학습 첫 갱신", m, "W1~W4·θ", "에포크 1 첫 배치의 실제 갱신 (W·θ) = 검산의 갱신 (같은 함수)", same,
                                              "비트 단위로 같음" if same else "다르다"))
        if not same:
            raise CheckFailed(f"본 학습 첫 갱신 검산 실패 — {label(m)} 의 에포크 1 첫 배치 실제 갱신이 검산에서 확인한 갱신과 다르다 "
                              "(학습 경로가 검산한 함수와 다름). 이 결과는 쓸 수 없으므로 학습을 멈춘다.", "미완료 — 본 학습 첫 갱신 검산 실패 (학습 중단)")

    # ---------------------------------------------------------------- 진단 · 발산 재현 (모두 시간 측정 밖)
    def _diag(self, m: str, e: int, batch: int, cum: int, kind: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        md = self.models[m]
        before = state_hash(md["W"], md["th"])
        d = diag_point(md["W"], md["th"], self.diag_x, self.diag_y, m)
        same = state_hash(md["W"], md["th"]) == before
        self.diag_calls += 1
        self.integrity_ok.append(same)
        rec = {"method": m, "name": NAMES[m], "epoch": e, "batch": batch, "cum_batch": cum, "kind": kind, **d,
               "diag_only_overflow": bool(d["nonfinite"]), "weights_unchanged": same}
        self.diag.append(rec)
        self.times["diag_s"] += time.perf_counter() - t0
        if not same:
            raise CheckFailed(f"{label(m)} 에포크 {e} 배치 {batch}: 진단이 학습 W·θ 를 바꿨다 — 결과를 쓸 수 없어 학습을 멈춘다.",
                              "미완료 — 무결성 검사 실패 (진단이 W·θ 를 바꿈)")
        return rec

    @staticmethod
    def _diag_line(rec: dict[str, Any]) -> str:
        pt = rec["point"]
        ly = rec["layers"]
        where = "시작 전" if rec["epoch"] == 0 else f"에포크 {rec['epoch']} 배치 {rec['batch']:,}"
        s = (f"    · {rec['method']} {where}: {DIAG_N}장 정확도 {fmt_pct(pt['accuracy'], 1)} · CE {fmt_g(pt['ce'])} · 최다 예측 {pt['top_digit']} "
             f"({fmt_pct(pt['top_fraction'], 0)}) · 최대 |logit| {fmt_g(pt['max_abs_logit'])} · 발화 " + "/".join(fmt_pct(ly[l]['firing_rate'], 0) for l in (1, 2, 3))
             + " · 무발화 뉴런 " + "/".join(str(ly[l]["never_firing"]) for l in (1, 2, 3)))
        if ly[1].get("theta_mean") is not None and rec["method"] != "A":
            s += " · θ 평균 " + "/".join(fmt_g(ly[l]["theta_mean"], 3) for l in (1, 2, 3))
        if rec["method"] in PN_METHODS:
            s += " · W 0 비율 " + "/".join(fmt_pct(ly[l]["W_zero_fraction"], 1) for l in (1, 2, 3, 4))
            s += " · BP 코사인 " + "/".join(fmt_g(ly[l].get("update_cos_vs_bp"), 2) for l in (3, 2, 1))
        sep = ly[3]["sep"]
        s += f" · H3 분리 폭 {fmt_g(sep['gap'], 3)}"
        if rec["nonfinite"]:
            s += f" · 진단 수치 넘침 {rec['nonfinite']} (학습 가중치는 유한)"
        return s

    def _replay(self, m: str, snap: dict[str, Any] | None, e: int, last_bi: int, o: np.ndarray, log: dict[str, Any], record_rows: bool,
                compare_state: dict[str, Any] | None = None) -> dict[str, Any]:
        """마지막 100 배치 구간 시작의 W·θ 사본에서 last_bi 배치까지 연산별 기록과 함께 다시 계산한다 (재현용 사본만 갱신).
        처음 비유한 값 (ReLU 직전 Z · 0 하한 직전 W 포함) 이 나온 연산·층을 찾고, 배치마다 갱신 전 CE · 최대 |logit| · 점수 차 · H 최댓값을
        원래 기록과 비트 단위로 비교한다. compare_state 가 있으면 끝 상태 (W·θ) 를 그것과도 비교한다."""
        if snap is None:
            return {"note": "구간 시작 사본이 없다 (재현하지 않음)", "first_nonfinite": None, "matches_original": False}
        mdl = {"m": m, "W": clone(snap["W"]), "th": clone_th(snap["th"]), "th0": clone_th(snap["th0"])}
        b0 = int(snap["batch0"])
        cum0 = int(log["cum0"])
        first: dict[str, Any] | None = None
        diffs: list[dict[str, Any]] = []
        rows: list[list[Any]] = []
        found_at = None
        done = 0

        def same(a: float, b: float) -> bool:
            return (a == b) or (math.isnan(a) and math.isnan(b))

        for bi in range(b0, last_bi + 1):
            idx = o[bi * BATCH:(bi + 1) * BATCH]
            ops, vals = traced_step(mdl, self.X[idx], self.y[idx], m)
            done += 1
            orig = {"ce": float(log["ce"][bi]), "max_abs_logit": float(log["lmax"][bi]), "gap": float(log["gap"][bi]), "max_H": [float(v) for v in log["hmax"][bi]]}
            dd = {k: (vals[k], orig[k]) for k in ("ce", "max_abs_logit", "gap") if not same(vals[k], orig[k])}
            dd.update({f"H{l + 1}_max": (vals["max_H"][l], orig["max_H"][l]) for l in range(3) if not same(vals["max_H"][l], orig["max_H"][l])})
            if dd:
                diffs.append({"batch": bi + 1, "replay_vs_original": dd})
            for k, op in enumerate(ops):
                is_first = first is None and not op["finite"]
                if is_first:
                    first = {"epoch": e, "batch": bi + 1, "cum_batch": cum0 + bi + 1, "order_in_batch": k + 1, "op": op["op"], "layer": op["layer"],
                             "n_nan": op["n_nan"], "n_inf": op["n_inf"], "n_neginf": op["n_neginf"], "shape": op["shape"]}
                rows.append([m, NAMES[m], e, bi + 1, cum0 + bi + 1, k + 1, op["op"], op["layer"], op["shape"], op["finite"], op["n_nan"],
                             op["n_inf"], op["n_neginf"], op["max_abs"], op["mean_abs"], op["mean"], op["sum"], is_first])
            if first is not None:
                found_at = bi
                break
        if record_rows or first is not None:
            self.trace_rows.extend(rows)
        note = ""
        if found_at is None:
            note = f"재현한 {done} 배치에서 비유한 값이 나오지 않았다"
            if record_rows:
                note += f" — 원래 실행 (배치 {last_bi + 1} 에서 감지) 과 다르다"
        elif found_at != last_bi:
            note = f"재현에서는 배치 {found_at + 1} 에서 먼저 비유한 값이 나왔다 — 원래 감지 (배치 {last_bi + 1}) 와 다르다"
        if diffs:
            note = (note + " · " if note else "") + f"배치 기록값이 다른 배치 {len(diffs)} 개 (첫 배치 {diffs[0]['batch']})"
        out = {"window_start_batch": b0 + 1, "failure_batch": last_bi + 1, "batches_replayed": done, "first_nonfinite": first,
               "matches_original": found_at == last_bi and not diffs, "values_match": not diffs, "differences": diffs[:20], "note": note,
               "method": "구간 시작 W·θ 사본 → 같은 배치 순서로 traced_step (본 학습 한 단계와 비트 단위로 같음을 검산에서 확인) · 원래 모델은 건드리지 않음"}
        if compare_state is not None and first is None:
            out["end_state_matches_model"] = (all(np.array_equal(a, b) for a, b in zip(mdl["W"], compare_state["W"]))
                                              and all(np.array_equal(a, b) for a, b in zip(mdl["th"] or [], compare_state["th"] or [])))
        return out

    def _verify_hidden(self, m: str, snap: dict[str, Any] | None, e: int, bi: int, o: np.ndarray, log: dict[str, Any], rec: dict[str, Any]) -> None:
        """가려질 수 있는 값의 상한이 처음 넘은 배치: 구간 시작 사본에서 이 배치까지 다시 계산해 ReLU 직전 Z 와 0 하한 직전 W 를 직접 확인한다.
        비유한 값이 있었으면 NonFinite (그 방식만 멈춤), 없었으면 경고로 기록하고 이후 이 방식의 모든 배치에 정밀 확인을 켠다."""
        t1 = time.perf_counter()
        md = self.models[m]
        keep = state_hash(md["W"], md["th"])
        rp = self._replay(m, snap, e, bi, o, log, record_rows=False, compare_state=md)
        kept = keep == state_hash(md["W"], md["th"])
        self.integrity_ok.append(kept)
        rp["model_and_selected_copy_unchanged"] = kept
        self.times["replay_s"] += time.perf_counter() - t1
        fn = rp.get("first_nonfinite")
        if fn:
            log["last"] = "비유한 (상한 초과 → 재계산 · 중단)"
            exc = NonFinite(m, e, fn["batch"], f"'{fn['op']}' 에 비유한 값 (NaN {fn['n_nan']} · Inf {fn['n_inf']} · 그중 −Inf {fn['n_neginf']}) — "
                                               "하한·ReLU 뒤의 값으로는 보이지 않던 값", f"상한 초과 ({rec['bound_where']}) → 구간 재계산")
            exc.record["replay"] = rp
            raise exc
        same = bool(rp.get("values_match")) and bool(rp.get("end_state_matches_model"))
        self.events[m].append({"kind": "상한 초과 · 재계산 결과 유한" if same else "상한 초과 · 재계산이 원래 실행과 다름 (이 배치는 확인 불가)",
                               "epoch": e, "batch": bi + 1, "cum_batch": log["cum0"] + bi + 1,
                               "where": rec["bound_where"], "bound": rec["bound"], "replay_values_match": rp.get("values_match"),
                               "end_state_matches_model": rp.get("end_state_matches_model"), "replay_note": rp.get("note"),
                               "note": "이후 이 방식의 모든 배치에서 ReLU 직전 Z 와 0 하한 직전 W 를 직접 다시 계산해 확인한다 (정밀 확인 · 시간 측정 밖)"})
        self.careful[m] = True
        if same:
            say(f"  [확인] {label(m)} 에포크 {e} 배치 {bi + 1}: 가려질 수 있는 값의 상한 {fmt_g(rec['bound'])} 가 확인 범위 ({PRE_LIMIT:g}) 를 넘어 "
                f"구간을 다시 계산했다 — 원래 실행과 같고 비유한 값 없음 · 이후 정밀 확인을 켠다")
        else:
            say(f"  [경고] {label(m)} 에포크 {e} 배치 {bi + 1}: 가려질 수 있는 값의 상한 {fmt_g(rec['bound'])} 가 확인 범위 ({PRE_LIMIT:g}) 를 넘었으나 "
                f"구간 재계산이 원래 실행과 달라 이 배치는 확인하지 못했다 ({rp.get('note') or '끝 상태 다름'}) · 이후 정밀 확인을 켠다")

    def _print_epoch(self, e: int, seq: str, res: dict[str, dict[str, Any]]) -> None:
        L = [f"\n[에포크 {e}/{EPOCHS}] 순서 {seq} · 경과 {fmt_s(self._elapsed())}"]
        for m in METHODS:
            r = res[m]
            if r["status"] != "완료":
                L.append(f"  {label(m):<16} {r['status']}" + (f" — {r['failure']['cause']}" if r.get("failure") else ""))
                continue
            L.append(f"  {label(m):<16} 검증 {fmt_pct(r['val_accuracy'])} · CE {r['val_ce']:.4f} · 순수 학습 {r['pure_ns'] / 1e9:.2f}초 "
                     f"(역방향·갱신 {r['backward_ns'] / 1e9:.2f}초) · 학습 CE {r['train_ce']:.4f}"
                     + (f" · BP 와 다른 검증 예측 {r['val_diff_vs_bp']:,}" if m != "D" and r.get("val_diff_vs_bp") is not None else "")
                     + f" · 최다 예측 {r['val_top_digit']} ({fmt_pct(r['val_top_fraction'], 0)})"
                     + (f" · H3 전부 0: 배치 {r['h3_zero_batches']:,} · 검증 이미지 {r['val_h3_zero_images']:,}" if (r.get("h3_zero_batches") or r.get("val_h3_zero_images")) else "")
                     + (f" · 점수 동점 이미지 {r['val_tied_images']:,}" if r.get("val_tied_images") else "")
                     + (f" · 큰 유한값 배치 {r['large_finite_batches']:,}" if r.get("large_finite_batches") else "")
                     + (" · 최고 검증 갱신" if r.get("new_best") else ""))
        for d in self.diag:
            if d["epoch"] == e and d["kind"] == "에포크 끝":
                L.append(self._diag_line(d))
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
            hb = state_hash(b["W"], b["th"])
            ev = evaluate(b["W"], b["th"], self.T, self.t)                  # 선택이 모두 끝난 뒤 각 방식 한 번 (선택에 쓰지 않음)
            self.integrity_ok.append(state_hash(b["W"], b["th"]) == hb)
            ev["errors"] = ev["n"] - ev["n_correct"]
            ev["selected_epoch"] = b["epoch"]
            ev["interrupted"] = self.failures[m] is not None                 # 발산·실패 전 정상 에포크 중 최선 → 중도 중단 결과
            res[m] = ev
        pd_ = res["D"]["pred"] if res.get("D") else None
        for m in METHODS:
            if res[m] is None:
                continue
            res[m]["diff_vs_bp"] = 0 if m == "D" else (int(np.count_nonzero(res[m]["pred"] != pd_)) if pd_ is not None else None)
        self.test = res
        self.times["test_eval_s"] = time.perf_counter() - t0
        say("\n[최종 테스트] 검증으로 고른 모델 (같은 에포크의 W·θ) 을 공식 테스트 10,000 장에 한 번씩")
        for m in METHODS:
            r = res[m]
            if r is None:
                say(f"  {label(m):<16} 미측정 — 완료한 검증 에포크가 없다")
                continue
            say(f"  {label(m):<16} 에포크 {r['selected_epoch']} 모델 → 정확도 {fmt_pct(r['accuracy'])} · CE {r['ce']:.4f} · 오분류 {r['errors']:,}"
                + (f" · BP 와 다른 예측 {r['diff_vs_bp']:,}" if m != "D" and r["diff_vs_bp"] is not None else "")
                + (" · 중도 중단 결과 (발산 전 정상 에포크 중 검증 최선)" if r["interrupted"] else ""))

    # ---------------------------------------------------------------- 요약 계산
    def learning_state(self, m: str) -> list[str]:
        """실행 완료 여부와 따로 보는 학습 상태 경고 (관찰값만 · 학습 규칙을 바꾸지 않음)."""
        out: list[str] = []
        f = self.failures[m]
        if f:
            out.append(f"{f['kind']} (E{f['epoch']} 배치 {f['batch']})")
        lg = self.large[m]
        if lg["count"]:
            fi = lg["first"]
            out.append(f"큰 유한값 배치 {lg['count']:,} (처음 E{fi['epoch']} 배치 {fi['batch']:,}: {fi['what']} {fmt_g(fi['value'], 3)})")
        hz = self.h3zero[m]
        if hz["count"]:
            out.append(f"H3 전부 0 배치 {hz['count']:,} (최장 연속 {hz['longest']:,})")
        eps = [h for h in self.history if h["method"] == m and h.get("val_accuracy") is not None]
        if eps:
            z = max(eps, key=lambda h: h.get("val_h3_zero_images") or 0)
            if z.get("val_h3_zero_images"):
                out.append(f"검증 H3 0 이미지 최대 {z['val_h3_zero_images']:,} (E{z['epoch']})")
            c = max(eps, key=lambda h: h.get("val_top_fraction") or 0.0)
            if (c.get("val_top_fraction") or 0.0) >= CONCENTRATION_WARN:
                out.append(f"예측 쏠림 최대 {fmt_pct(c['val_top_fraction'], 1)} (E{c['epoch']} 숫자 {c['val_top_digit']})")
            t = max(eps, key=lambda h: h.get("val_tied_images") or 0)
            if t.get("val_tied_images"):
                out.append(f"점수 동점 이미지 최대 {t['val_tied_images']:,} (E{t['epoch']})")
        ev = [x for x in self.events[m] if x["kind"].startswith("상한 초과")]
        if ev:
            bad = sum("다름" in x["kind"] for x in ev)
            out.append(f"가려질 수 있는 값의 상한 초과 {len(ev)} 회 ("
                       + (f"재계산이 원래 실행과 달라 확인 못 한 배치 {bad} · " if bad else "재계산 결과 유한 · ") + f"이후 정밀 확인 {self.careful_batches[m]:,} 배치)")
        last = [d for d in self.diag if d["method"] == m and d["kind"] == "에포크 끝"]
        if last and any(last[-1]["layers"][l]["never_firing"] for l in (1, 2, 3)):
            d = last[-1]
            out.append(f"마지막 진단 (E{d['epoch']} · {DIAG_N}장) 한 번도 발화하지 않은 뉴런 " + " · ".join(f"H{l} {d['layers'][l]['never_firing']}/{DIMS[l]}" for l in (1, 2, 3)))
        if out:
            return out
        if not sum(g["n"] for g in self.batch_logs if g["method"] == m):
            return ["본 학습 배치 없음 (관찰값 없음)"]
        return ["경고 없음" if eps else "경고 없음 (검증 평가 전에 멈춤 · 배치 기록만 확인)"]

    def method_summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for m in METHODS:
            eps = [h for h in self.history if h["method"] == m and h.get("pure_ns") is not None]
            done = [h for h in eps if h["status"] == "완료"]
            complete = len(done) == EPOCHS and len(eps) == EPOCHS and not self.failures[m]
            b = self.best[m]
            lv = self.last_val[m]
            t = (self.test or {}).get(m) if self.test else None
            bs = (self.bench or {}).get("summary", {}).get(m)
            nbd = sum(h.get("batches") or 0 for h in eps)
            ok_b = bool(bs and bs["normal_rounds"])
            lgs = [g for g in self.batch_logs if g["method"] == m and g["n"] > 0]
            med_p = med_b = None
            if lgs:
                fn = np.concatenate([g["f_ns"][:g["n"]] for g in lgs])
                bn = np.concatenate([g["b_ns"][:g["n"]] for g in lgs])
                med_p, med_b = float(np.median(fn + bn)) / 1e6, float(np.median(bn)) / 1e6
            out[m] = {"name": NAMES[m], "rule": RULES[m], "theta_rule": THETA_RULES[m], "epochs_completed": len(done), "time_complete": complete,
                      "selected_epoch": b["epoch"] if b else None, "val_accuracy": b["val_accuracy"] if b else None, "val_ce": b["val_ce"] if b else None,
                      "last_val_epoch": lv["epoch"] if lv else None, "last_val_accuracy": lv["val_accuracy"] if lv else None,
                      "last_val_ce": lv["val_ce"] if lv else None,
                      "test_accuracy": t["accuracy"] if t else None, "test_ce": t["ce"] if t else None, "test_errors": t["errors"] if t else None,
                      "test_diff_vs_bp": t["diff_vs_bp"] if t else None, "test_interrupted": t["interrupted"] if t else None,
                      "test_missing": None if t else ("완료한 검증 에포크 없음" if self.test else "최종 테스트 전에 실행이 멈춤"),
                      "train_batches_done": nbd,
                      # 10 에포크 합계는 완주한 방식만 (요청서 6 절) — 멈춘 방식의 실행분은 *_executed 와 failure.time_until_stop_s 에
                      "train_pure_s_total": sum(h["pure_ns"] for h in eps) / 1e9 if complete else None,
                      "train_backward_s_total": sum(h["backward_ns"] for h in eps) / 1e9 if complete else None,
                      "train_forward_s_total": sum(h["forward_ns"] for h in eps) / 1e9 if complete else None,
                      "train_pure_s_executed": sum(h["pure_ns"] for h in eps) / 1e9 if eps else None,
                      "train_backward_s_executed": sum(h["backward_ns"] for h in eps) / 1e9 if eps else None,
                      "train_pure_ms_per_batch": (sum(h["pure_ns"] for h in eps) / 1e6 / nbd) if nbd else None,
                      "train_backward_ms_per_batch": (sum(h["backward_ns"] for h in eps) / 1e6 / nbd) if nbd else None,
                      "train_pure_median_ms": med_p, "train_backward_median_ms": med_b,
                      "epoch_pure_s": [h["pure_ns"] / 1e9 for h in eps], "epoch_backward_s": [h["backward_ns"] / 1e9 for h in eps],
                      "bench_normal_rounds": bs["normal_rounds"] if bs else None,
                      "bench_pure_median_ms": bs["pure"]["median"] if ok_b else None, "bench_backward_median_ms": bs["backward"]["median"] if ok_b else None,
                      "bench_forward_median_ms": bs["forward"]["median"] if ok_b else None,
                      "bench_pure_iqr_ms": [bs["pure"]["q1"], bs["pure"]["q3"]] if ok_b else None,
                      "bench_backward_iqr_ms": [bs["backward"]["q1"], bs["backward"]["q3"]] if ok_b else None,
                      "large_finite": self.large[m], "h3_zero": {k: v for k, v in self.h3zero[m].items() if k != "cur"},
                      "events": self.events[m], "careful_batches": self.careful_batches[m],
                      "learning_state": self.learning_state(m), "failure": self.failures[m], "matmul_per_batch": MATMUL_COUNTS[m]}
        return out

    @staticmethod
    def comparisons(ms: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """정확도 차이 (%p) = 100·(비교 대상 − 기준) · 시간 절감률 (%) = 100·(1 − 비교 대상 시간/기준 시간) · 속도 배수 = 기준/비교 대상."""
        pairs = (("B", "A", "양의 고정 임계값 (B − A)"), ("C", "B", "임계값 적응 (C − B)"),
                 ("A", "D", "A − D"), ("B", "D", "B − D"), ("C", "D", "C − D"))
        comp: dict[str, Any] = {}
        for x, base, lab in pairs:
            a, b = ms[x], ms[base]
            acc = 100.0 * (a["test_accuracy"] - b["test_accuracy"]) if a["test_accuracy"] is not None and b["test_accuracy"] is not None else None
            vacc = 100.0 * (a["val_accuracy"] - b["val_accuracy"]) if a["val_accuracy"] is not None and b["val_accuracy"] is not None else None
            acc_note = None
            if acc is None:
                groups: dict[str, list[str]] = {}
                for k in (x, base):
                    if ms[k]["test_missing"]:
                        groups.setdefault(ms[k]["test_missing"], []).append(k)
                acc_note = "테스트 미측정 (" + " · ".join(f"{'·'.join(ks)}: {r}" for r, ks in groups.items()) + ")"
            elif a["test_interrupted"] or b["test_interrupted"]:
                acc_note = "중도 중단 결과 포함 (" + " · ".join(f"{k} 에포크 {ms[k]['selected_epoch']} 모델" for k in (x, base) if ms[k]["test_interrupted"]) + ")"
            times = {}
            items = [("train_pure_s_total", f"본 학습 {EPOCHS} 에포크 순수 학습 합계 (완주한 방식만)", True, "초"),
                     ("train_backward_s_total", f"본 학습 {EPOCHS} 에포크 역방향·갱신 합계 (완주한 방식만)", True, "초"),
                     ("train_pure_median_ms", "본 학습 배치당 순수 학습 중앙값", False, "ms/배치"),
                     ("train_backward_median_ms", "본 학습 배치당 역방향·갱신 중앙값", False, "ms/배치"),
                     ("bench_pure_median_ms", "속도 측정 순수 학습 중앙값 (정상 라운드)", False, "ms/배치"),
                     ("bench_backward_median_ms", "속도 측정 역방향·갱신 중앙값 (정상 라운드)", False, "ms/배치")]
            for key, lb, need_complete, unit in items:
                ta, tb = a.get(key), b.get(key)
                ok = ta is not None and tb is not None and ta > 0 and tb > 0 and (not need_complete or (a["time_complete"] and b["time_complete"]))
                partial = key.startswith("train_") and key.endswith("_median_ms") and not (a["time_complete"] and b["time_complete"])
                if ok:
                    note = "참고: 완주하지 못한 방식은 실행한 배치만의 중앙값" if partial else None
                elif need_complete and not (a["time_complete"] and b["time_complete"]):
                    note = "완주하지 못한 방식이 있어 비교하지 않음"
                elif key.startswith("bench_"):
                    note = "값 없음 (속도 측정 정상 라운드 없음 또는 측정 전에 멈춤)"
                else:
                    note = "값 없음 (실행한 배치 없음)"
                times[key] = {"label": lb, "unit": unit, "x": ta, "base": tb, "saving_percent": 100.0 * (1.0 - ta / tb) if ok else None,
                              "speedup": tb / ta if ok else None, "note": note}
            comp[f"{x}_vs_{base}"] = {"x": x, "base": base, "label": lab, "x_name": NAMES[x], "base_name": NAMES[base],
                                      "test_accuracy_diff_pp": acc, "best_val_accuracy_diff_pp": vacc, "test_accuracy_note": acc_note, "times": times}
        return comp

    # ---------------------------------------------------------------- 저장
    def _write_history_csv(self) -> None:
        header = ["epoch", "method", "name", "epoch_order", "position_in_order", "status", "batches", "val_accuracy", "val_ce", "val_correct",
                  "val_pred_diff_vs_D", "pure_train_seconds", "backward_update_seconds", "forward_loss_seconds", "train_ce_pre_update_mean", "new_best",
                  "h3_zero_batches", "h3_zero_longest_run", "nofire_samples_H1", "nofire_samples_H2", "nofire_samples_H3", "large_finite_batches",
                  "max_abs_logit_max", "ce_pre_update_max", "val_top_digit", "val_top_fraction", "val_h3_zero_images", "val_tied_images",
                  "val_firing_rate_H1", "val_firing_rate_H2", "val_firing_rate_H3", "theta_mean_H1_end", "theta_mean_H2_end", "theta_mean_H3_end",
                  "zero_edges_W1_end", "zero_edges_W2_end", "zero_edges_W3_end", "zero_edges_W4_end", "pos_to_zero_epoch", "zero_to_pos_epoch",
                  "careful_batches", "failure"]                             # 발산·중단 에포크의 시간은 멈춘 배치까지 · val_* 는 전체 검증 10,000 장
        rows = []
        for h in self.history:
            f = h.get("failure")
            pn = h["method"] in PN_METHODS
            nf = h.get("nofire_samples") or [None] * 3
            fr = h.get("val_firing_rate") or [None] * 3
            tm = h.get("theta_mean_end") or ([0.0] * 3 if (h["method"] == "A" and h.get("val_accuracy") is not None) else [None] * 3)
            ze = h.get("zero_edges_end") if pn else None
            ze = ze or [None] * 4
            rows.append([h["epoch"], h["method"], h["name"], h["order"], h["position"], h["status"], h.get("batches"), h.get("val_accuracy"), h.get("val_ce"),
                         h.get("val_correct"), h.get("val_diff_vs_bp"), (h["pure_ns"] / 1e9) if h.get("pure_ns") is not None else None,
                         (h["backward_ns"] / 1e9) if h.get("backward_ns") is not None else None,
                         (h["forward_ns"] / 1e9) if h.get("forward_ns") is not None else None, h.get("train_ce"), h.get("new_best"),
                         h.get("h3_zero_batches"), h.get("h3_zero_longest_run"), nf[0], nf[1], nf[2], h.get("large_finite_batches"),
                         h.get("max_abs_logit_max"), h.get("ce_max"), h.get("val_top_digit"), h.get("val_top_fraction"), h.get("val_h3_zero_images"),
                         h.get("val_tied_images"), fr[0], fr[1], fr[2], tm[0], tm[1], tm[2], ze[0], ze[1], ze[2], ze[3],
                         sum(h["pos_to_zero"]) if (pn and h.get("pos_to_zero") is not None) else None,
                         sum(h["zero_to_pos"]) if (pn and h.get("zero_to_pos") is not None) else None, h.get("careful_batches"),
                         (f"{f['kind']} · 배치 {f['batch']} · {f['cause']}" if f else None)])
        write_csv(self.dir / "history.csv", header, rows)

    def _write_benchmark_csv(self) -> None:
        if not self.bench_raw:
            return
        write_csv(self.dir / "benchmark.csv", ["round", "round_order", "position_in_round", "method", "name", "batch", "forward_loss_ns", "backward_update_ns",
                                               "pure_train_ns", "status"], self.bench_raw)

    def _write_batches_csv(self) -> None:
        """배치별 기록 (시간 측정 밖에서 모음) — 방식 → 에포크 → 배치 순."""
        if not self.batch_logs:
            return
        rows: list[list[Any]] = []

        def g8(x: Any) -> str:
            x = float(x)
            if not math.isfinite(x):
                return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
            return f"{x:.8g}"

        for lg in sorted(self.batch_logs, key=lambda g: (METHODS.index(g["method"]), g["epoch"])):
            m, e, n, c0 = lg["method"], lg["epoch"], lg["n"], lg["cum0"]
            pn = m in PN_METHODS
            ce, lm, gp, hm = lg["ce"][:n].tolist(), lg["lmax"][:n].tolist(), lg["gap"][:n].tolist(), lg["hmax"][:n].tolist()
            nf, bs, wm = lg["nofire"][:n].tolist(), lg["bsize"][:n].tolist(), lg["wabs"][:n].tolist()
            zs, pz, zp = lg["zeros"][:n].sum(axis=1).tolist(), lg["p2z"][:n].sum(axis=1).tolist(), lg["z2p"][:n].sum(axis=1).tolist()
            th, bd, cf = lg["theta"][:n].tolist(), lg["bound"][:n].tolist(), lg["careful"][:n].tolist()
            fn, bn = lg["f_ns"][:n].tolist(), lg["b_ns"][:n].tolist()
            for i in range(n):
                st = lg["last"] if (i == n - 1 and lg["last"] != "정상") else "정상"
                tt = th[i] if m in ("B", "C") else ([0, 0, 0] if m == "A" else ["", "", ""])
                rows.append([m, e, i + 1, c0 + i + 1, g8(ce[i]), g8(lm[i]), g8(gp[i]), g8(hm[i][0]), g8(hm[i][1]), g8(hm[i][2]),
                             nf[i][0], nf[i][1], nf[i][2], int(nf[i][2] == bs[i]), g8(wm[i][0]), g8(wm[i][1]), g8(wm[i][2]), g8(wm[i][3]),
                             zs[i] if pn else "", pz[i] if pn else "", zp[i] if pn else "",
                             *(g8(v) if v != "" else "" for v in tt), g8(bd[i]), int(cf[i]), fn[i], bn[i], fn[i] + bn[i], st])
        write_csv(self.dir / "batches.csv", ["method", "epoch", "batch", "cum_batch", "ce_pre_update", "max_abs_logit", "max_score_gap", "H1_max", "H2_max", "H3_max",
                                             "nofire_samples_H1", "nofire_samples_H2", "nofire_samples_H3", "H3_all_zero_batch",
                                             "W1_abs_max", "W2_abs_max", "W3_abs_max", "W4_abs_max", "zero_edges_total", "pos_to_zero_total", "zero_to_pos_total",
                                             "theta_mean_H1", "theta_mean_H2", "theta_mean_H3", "hidden_value_bound", "careful_check",
                                             "forward_loss_ns", "backward_update_ns", "pure_train_ns", "status"], rows)

    def _write_signals_csv(self) -> None:
        if not self.diag:
            return
        rows = []
        for d in self.diag:
            pt = d["point"]
            for l in (1, 2, 3, 4):
                ly = d["layers"].get(l, {})
                sep = ly.get("sep") or {}
                rows.append([d["method"], d["name"], d["epoch"], d["batch"], d["cum_batch"], d["kind"], ly.get("layer"), ly.get("update"),
                             pt["accuracy"], pt["ce"], pt["top_digit"], pt["top_fraction"], pt["max_abs_logit"], pt["max_score_gap"], pt["tied_samples"],
                             ly.get("firing_rate"), ly.get("never_firing"), ly.get("nofire_samples"), ly.get("max_H"), ly.get("mean_H"),
                             ly.get("theta_min"), ly.get("theta_mean"), ly.get("theta_max"),
                             ly.get("W_min"), ly.get("W_max"), ly.get("W_zero_fraction"), ly.get("W_mean"),
                             ly.get("mean_P"), ly.get("mean_N"), ly.get("mean_PpN"), ly.get("mean_abs_PmN"), ly.get("cancellation"), ly.get("mean_abs_D_bp"),
                             ly.get("update_cos_vs_bp"), ly.get("update_norm_ratio_vs_bp"), ly.get("update_note"),
                             sep.get("mean_cos"), sep.get("same_cos"), sep.get("diff_cos"), sep.get("gap"), sep.get("zero_vectors"),
                             " ".join(d["nonfinite"]) or None, d["diag_only_overflow"]])
        write_csv(self.dir / "signals.csv",
                  ["method", "name", "epoch", "batch_in_epoch", "cum_batch", "point", "layer", "incoming_W",
                   "diag_accuracy_256", "diag_ce_256", "top_pred_digit", "top_pred_fraction", "max_abs_logit", "max_score_gap", "tied_samples",
                   "firing_rate", "never_firing_neurons", "nofire_samples", "max_H", "mean_H", "theta_min", "theta_mean", "theta_max",
                   "W_min", "W_max", "W_zero_fraction", "W_mean",
                   "mean_P", "mean_N", "mean_P_plus_N", "mean_abs_P_minus_N", "cancellation", "mean_abs_D_bp_same_W_theta",
                   "update_cos_vs_bp", "update_norm_ratio_vs_bp", "update_note",
                   "feature_mean_cos", "feature_same_digit_cos", "feature_diff_digit_cos", "feature_separation_gap", "feature_zero_vectors",
                   "diag_nonfinite", "diag_only_overflow"], rows)

    def _write_connections_csv(self) -> None:
        rows = [[r["method"], r["name"], r["epoch"], r["point"], r["layer"], r["edges"], r["zero_edges"], r["zero_fraction"], r["pos_to_zero"],
                 r["zero_to_pos"], r["pos_to_zero_cum"], r["zero_to_pos_cum"], r["W_max"], r["W_min"], r["W_mean"], r["nonfinite"]]
                for r in self.conn_rows if r["method"] in PN_METHODS]
        if rows:
            write_csv(self.dir / "connections.csv", ["method", "name", "epoch", "point", "layer", "edges", "zero_edges", "zero_fraction",
                                                     "pos_to_zero_events", "zero_to_pos_events", "pos_to_zero_cum", "zero_to_pos_cum",
                                                     "W_max", "W_min", "W_mean", "nonfinite"], rows)

    def _write_failure_trace(self) -> None:
        if not self.trace_rows:
            return
        write_csv(self.dir / "failure_trace.csv", ["method", "name", "epoch", "batch", "cum_batch", "op_order", "op", "layer", "shape", "finite", "n_nan", "n_inf",
                                                   "n_neginf", "max_abs_finite", "mean_abs_finite", "mean_finite", "sum_finite", "first_nonfinite"], self.trace_rows)

    def _write_test_predictions(self) -> None:
        if not hasattr(self, "t"):
            return
        test = self.test or {}
        preds = {m: (test[m]["pred"] if test.get(m) else None) for m in METHODS}
        rows = [[i, int(self.t[i])] + [(int(preds[m][i]) if preds[m] is not None else None) for m in METHODS] for i in range(len(self.t))]
        write_csv(self.dir / "test_predictions.csv", ["test_index", "label"] + [f"pred_{m}_{NAMES[m]}" for m in METHODS], rows)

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
        return {
            "format": "fc_v29/results/1", "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "source_copy": source_copy,
            "status": self.status, "status_detail": self.status_detail, "error": self.error, "interrupted_at": self.where,
            "started": self.started, "finished": now_text(), "epochs_planned": EPOCHS, "epochs_done": self.epochs_done,
            "settings": {"DIMS": list(DIMS), "ETA": list(ETA), "SEED": SEED, "BATCH": BATCH, "EVAL_BATCH": EVAL_BATCH, "EPOCHS": EPOCHS,
                         "WARMUP_BATCHES": WARMUP_BATCHES, "BENCH_BATCHES": BENCH_BATCHES, "BENCH_ROUNDS": BENCH_ROUNDS, "CAL_N": CAL_N,
                         "THETA_QUANTILE": THETA_QUANTILE, "TARGET_RATE": TARGET_RATE, "THETA_LR": THETA_LR, "INIT_LOG_SIGMA": INIT_LOG_SIGMA,
                         "dtype": "float64", "threads": 1, "orders": list(ORDERS),
                         "check_tolerance": TOL, "reference_tolerance": {"rtol": REF_RTOL, "atol": REF_ATOL, "theta_mean": THETA_REF_TOL},
                         "diag_samples": DIAG_N, "diag_every_epoch1": DIAG_EVERY, "snapshot_every": SNAP_EVERY, "large_finite_threshold": LARGE_FINITE,
                         "hidden_value_bound_limit": PRE_LIMIT, "concentration_warning": CONCENTRATION_WARN},
            "methods": {m: {"name": NAMES[m], "rule": RULES[m], "theta_rule": THETA_RULES[m], "matmul_per_batch": MATMUL_COUNTS[m]} for m in METHODS},
            "common": {"forward": "H0 = X, H_l = max(H_(l−1)·W_lᵀ − θ_l, 0) (A·D 는 θ 없음), logits = H3·W4ᵀ, 안정된 softmax, 평균 CE, D4 = onehot − prob",
                       "pn": "A·B·C: P4 = max(D4, 0), N4 = max(−D4, 0) · l = 4 → 1: ① l > 1 이면 갱신 전 W_l 로 P_prev = (P·W)⊙H_prev, N_prev = (N·W)⊙H_prev "
                             "② U = P − N, W_l += (η_l/b)·Uᵀ·H_(l−1) (dgemm 제자리) → W_l ← max(W_l, 0) (배치당 한 번)",
                       "bp": "D: D_prev = (D·W)⊙(H_prev > 0), W_l += (η_l/b)·Dᵀ·H_(l−1) (0 하한 없음)",
                       "adapt": "C 만: 그 배치의 모든 W 갱신 뒤 θ ← max(0, θ + THETA_LR·θ0·(r − TARGET_RATE)), r = 그 배치 순전파의 뉴런별 발화 비율",
                       "none": "편향·모멘텀·Adam·가중치 감쇠·추가 증폭·오차 클리핑·가중치 상한·재정규화·이상 시 재초기화·영구 삭제 마스크·최소 양수 강제 없음"},
            "environment": self.env,
            "data": {"source": self.data["source"], "standard_mnist": self.data["standard"], "standard_reason": self.data["standard_reason"],
                     "train_counts": self.data["train_counts"], "test_counts": self.data["test_counts"],
                     "preprocess": "IDX gzip → 원본 순서 → float64 [N,784] → 255 로 한 번 나눔 · 레이블 int64",
                     "split": {"rule": "q = bincount·10000/60000 → 내림 → (q − n) 가 큰 숫자에 1 씩 → default_rng([SEED, 107]) 로 숫자 0~9 순서 선택",
                               "val_counts": self.val_alloc.tolist() if hasattr(self, "val_alloc") else None,
                               "train_idx_sha256": sha256_array(self.train_idx) if hasattr(self, "train_idx") else None},
                     "order": "에포크 e: train_idx[default_rng([SEED, 1010, e, 11]).permutation(50000)] — 네 방식 같은 순서·배치 경계",
                     "diag_samples": f"검증 세트 앞 {DIAG_N} 장 (고정)"},
            "init": {**self.init_info, "calibrate_seconds": self.times["calibrate_s"],
                     "D": "init_bp (V26 과 같음: 은닉층 ±1/√입력 수 · W4 정규분포 × 0.01/√32)",
                     "ABC": f"init_positive (W1~W3 로그정규 (0, {INIT_LOG_SIGMA:g}) 행 합 1 · W4 = D 의 초기 W4 + 열마다 c_i)"} if self.init_info else None,
            "checks": {"summary": {"total": len(allc), "passed": sum(c["status"] == "통과" for c in allc),
                                   "failed": [c["id"] for c in allc if c["status"] == "실패"], "warnings": [c["id"] for c in allc if c["status"] == "경고"]},
                       **self.checks},
            "first_batch": self.first_batch, "compile": self.compile, "warmup": self.warmup,
            "benchmark": self.bench,
            "diagnostics": {"points": [{k: v for k, v in d.items()} for d in self.diag], "calls": self.diag_calls,
                            "weights_unchanged_all": all(d["weights_unchanged"] for d in self.diag) if self.diag else None,
                            "diag_only_overflow_points": [f"{d['method']} 에포크 {d['epoch']} 배치 {d['batch']}: {d['nonfinite']}" for d in self.diag if d["nonfinite"]],
                            "definition": {"samples": f"검증 세트 앞 {DIAG_N} 장 (고정 · 갱신 없음 · 모델 선택에 쓰지 않음)",
                                           "when": f"시작 전 · 첫 에포크 {DIAG_EVERY} 배치마다 · 매 에포크 끝 (발산·실패한 방식은 그 뒤 생략)",
                                           "firing": "발화 비율 = H > 0 인 칸의 비율 · 무발화 뉴런 = 256 장 모두에서 0 인 뉴런 수",
                                           "means": "P·N 평균은 층의 모든 표본×뉴런 칸 평균 (비활성 칸 포함)",
                                           "cancellation": "1 − Σ|P−N| / Σ(P+N) (분모 0 이면 null)",
                                           "bp_reference": "같은 방식의 현재 W·θ 와 같은 입력으로 계산한 정확한 BP: D_prev = (D·W)⊙(H > 0), 수정량 D_lᵀ·H_(l−1)",
                                           "update_cos": "W_l 수정량 (P_l − N_l)ᵀ·H_(l−1) 과 BP 수정량을 펼친 벡터의 코사인 · 크기 비율 ‖이 방식‖/‖BP‖ (분모 0 이면 null)",
                                           "feature_separation": "층 출력 H 의 표본 쌍 코사인 평균 (전체 · 같은 숫자 · 다른 숫자) · 분리 폭 = 같은 숫자 − 다른 숫자 "
                                                                 "(레이블은 진단에만 씀 · 영벡터 표본은 빼고 그 수를 기록)"}},
            "full_validation_epoch_stats": "history.csv 의 val_* 열 (전체 검증 10,000 장 · 256 장 진단과 섞지 않음)",
            "batch_log": {"rows": sum(g["n"] for g in self.batch_logs), "file": "batches.csv",
                          "fields": "갱신 전 CE · 최대 |logit| · 최대 점수 차 · H1~H3 최댓값 · 층별 무발화 표본 수 · H3 전부 0 배치 · W1~W4 최댓값 · (A~C) 0 인 간선 · "
                                    "양수→0 · 0→양수 전환 · θ 평균 · 가려질 수 있는 값의 상한 · 순전파·역방향 ns (모두 t2 뒤에 기록)"},
            "connections": {"file": "connections.csv", "rows": [r for r in self.conn_rows if r["method"] in PN_METHODS],
                            "definition": "에포크·층별 0 인 간선 수 (에포크 끝) · 그 에포크의 양수→0 · 0→양수 전환 사건 수 (같은 간선이 반복해서 셀 수 있음)"},
            "training": {"history": self.history, "per_method": ms},
            "selection": {m: ({k: v for k, v in b.items() if k not in ("W", "th")} if b else None) for m, b in self.best.items()},
            "test": test_out, "comparison": comp, "failures": self.failures, "events": self.events,
            "times_seconds": {**self.times, "program_elapsed": self.elapsed_s},
            "timing_definition": {"t0": "배치 입력 (X[idx], y[idx]) 을 준비한 뒤", "t1": "순전파 (θ 포함)·평균 CE·D4 계산 후",
                                  "t2": "역방향 전달과 전체 W 갱신 (A~C 는 0 하한, C 는 임계값 적응까지) 이 끝난 직후",
                                  "forward": "t1 − t0", "backward_update": "t2 − t1 (P·N 분리 · H 곱 · P − N · 실제 갱신 · 0 하한 · C 의 적응 포함)",
                                  "pure_train": "t2 − t0",
                                  "excluded": "데이터 로딩·셔플·배치 추출·컴파일·임계값 산출·검산·워밍업·배치별 기록과 유한성·상한 확인·연결 전환 집계·W 사본·평가·진단·"
                                              "발산 재현·정밀 확인·출력·저장"},
            "notes": ["한 seed · 한 번의 실행 · 이 컴퓨터에서 관찰한 결과다.", "밀집 행렬곱 횟수로 실행 시간이나 실제 연산량 감소율을 추정하지 않는다 (밀집 BLAS 는 0 인 원소도 계산한다).",
                      "테스트 점수는 모델 선택에 쓰지 않았다.", "A·B·C 는 발화 임계값 규칙만 다르다. D 와 A~C 는 가중치 제약·초기화·전달 규칙이 함께 달라 D 와의 차이를 한 요인으로 돌리지 않는다.",
                      "θ 산출의 30% 분위수와 C 의 목표 발화율 70% 는 첫 실험용 설정이며 생물학적 상수나 최적값이 아니다.",
                      "JSON 은 NaN·Inf 를 표현하지 못해 null 로 저장한다 (같은 값이 CSV 에는 nan·inf 로 남고, 원인은 failures 의 문구에 있다)."],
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
            self._write_batches_csv()
            self._write_signals_csv()
            self._write_connections_csv()
            self._write_failure_trace()
            self._write_test_predictions()
            src = self._copy_source()
            ms = self.method_summary()
            comp = self.comparisons(ms)
            self.times["save_s"] += time.perf_counter() - t0
            self.elapsed_s = self._elapsed()
            res = self.results(ms, comp, src)
            have = {p.name for p in self.dir.iterdir() if p.is_file()} | {"results.json", "summary_ko.txt"}
            want = ["summary_ko.txt", "results.json", "history.csv", "benchmark.csv", "batches.csv", "signals.csv", "connections.csv", "test_predictions.csv"]
            want += ["failure_trace.csv"] if self.trace_rows else []
            want += [src] if src else []
            res["files"] = {"written": [n for n in want if n in have] + sorted(have - set(want)),
                            "not_written": [n for n in want if n not in have],
                            "not_written_reason": "그 파일에 들어갈 기록이 생기기 전에 실행이 멈춤 (빈 파일은 만들지 않는다)" if any(n not in have for n in want) else None}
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
        say(f"\n  초기 임계값 산출 {self.times['calibrate_s']:.3f}초 · 프로그램 전체 경과 {fmt_s(self.elapsed_s)}")
        say(f"  결과 폴더: {self.dir}")
        say(f"  결과 ZIP : {self.zip_path}" + ("" if self.saved_ok else " (만들지 못했다)"))


# ======================================================================
# 결과 표 · 한국어 요약 (관찰값만 — 학습하지 않은 값을 만들어 넣지 않는다)
# ======================================================================
def completion_text(r: dict[str, Any]) -> str:
    f = r["failure"]
    if f:
        return f"{f['kind']} (E{f['epoch']} 배치 {f['batch']})"
    if r["time_complete"]:
        return "완주"
    return f"미완주 ({r['epochs_completed']}/{EPOCHS} 에포크)"


def _iqr_text(med: Any, iqr: Any) -> str:
    if med is None:
        return "-"
    return f"{med:.4f} [{iqr[0]:.4f}~{iqr[1]:.4f}]" if iqr else f"{med:.4f}"


def final_tables(ex: Experiment, res: dict[str, Any]) -> list[str]:
    ms = res["training"]["per_method"]
    comp = res["comparison"]
    L: list[str] = ["\n[최종 비교표 1 — 정확도] 단일 seed · 한 번의 실행 · 이 컴퓨터의 측정값 · 테스트는 검증으로 고른 모델 (같은 에포크의 W·θ) 을 한 번씩"]
    rows = []
    for m in METHODS:
        r = ms[m]
        tacc = fmt_pct(r["test_accuracy"]) if r["test_accuracy"] is not None else "미측정"
        if r["test_interrupted"]:
            tacc += " (중도 중단)"
        last = f"{fmt_pct(r['last_val_accuracy'])} (E{r['last_val_epoch']})" if r["last_val_accuracy"] is not None else "-"
        best = f"{fmt_pct(r['val_accuracy'])}" if r["val_accuracy"] is not None else "-"
        diff = "기준" if m == "D" else (f"{r['test_diff_vs_bp']:,}" if r["test_diff_vs_bp"] is not None else "-")
        rows.append([label(m), completion_text(r), f"{r['train_batches_done']:,}", r["selected_epoch"] if r["selected_epoch"] is not None else "-", best, last,
                     tacc, fmt_f(r["test_ce"]), f"{r['test_errors']:,}" if r["test_errors"] is not None else "-", diff])
    L += table(["방식", "완주 여부", "완료 배치", "선택 에포크", "최고 검증", "마지막 검증", "테스트 정확도", "테스트 CE", "오분류", "D 와 다른 예측"], rows)
    L.append(f"  (완주 = {EPOCHS} 에포크 × {-(-50000 // BATCH):,} 배치 = {EPOCHS * -(-50000 // BATCH):,} 배치 · 선택: 검증 정확도 최고 → 같으면 검증 CE 최저 → 같으면 이른 에포크)")
    miss: dict[str, list[str]] = {}
    for m in METHODS:
        if ms[m].get("test_missing"):
            miss.setdefault(ms[m]["test_missing"], []).append(m)
    if miss:
        L.append("  (테스트 미측정: " + " · ".join(f"{'·'.join(ks)} — {r}" for r, ks in miss.items()) + ")")
    L.append("\n[최종 비교표 2 — 시간] 순수 학습 = t2 − t0 · 역방향·갱신 = t2 − t1 (P·N 분리 · H 곱 · P − N · dgemm 갱신 · 0 하한 · C 의 적응 포함)")
    rows = []
    partial = False
    for m in METHODS:
        r = ms[m]
        star = "" if r["time_complete"] else "*"
        partial |= bool(star) and r["train_pure_median_ms"] is not None
        nr = r["bench_normal_rounds"]
        rows.append([label(m), fmt_f(r["train_pure_s_total"], 2), fmt_f(r["train_backward_s_total"], 2),
                     (fmt_f(r["train_pure_median_ms"]) + star) if r["train_pure_median_ms"] is not None else "-",
                     (fmt_f(r["train_backward_median_ms"]) + star) if r["train_backward_median_ms"] is not None else "-",
                     _iqr_text(r["bench_pure_median_ms"], r["bench_pure_iqr_ms"]), _iqr_text(r["bench_backward_median_ms"], r["bench_backward_iqr_ms"]),
                     f"{nr}/{BENCH_ROUNDS}" if nr is not None else "-"])
    L += table(["방식", "순수 합계(초)", "역방향 합계(초)", "배치당 순수(ms)", "배치당 역방향(ms)", "측정 순수(ms) [Q1~Q3]", "측정 역방향(ms) [Q1~Q3]", "정상 라운드"], rows)
    L.append(f"  (합계 = 본 학습 {EPOCHS} 에포크의 합 · 완주한 방식만 ('-' 는 멈춘 방식 · 멈출 때까지의 시간은 [발산·실패]) · 배치당 = 본 학습 모든 배치의 중앙값 · "
             f"측정 = 속도 측정: 첫 에포크의 같은 {BENCH_BATCHES} 배치 × {BENCH_ROUNDS} 라운드 (순서 {' · '.join(ORDERS)} 순환) 중 정상 라운드 평균의 중앙값"
             + (" · * = 완주하지 못한 방식의 실행한 배치만의 중앙값 (완주 시간과 직접 비교하지 않음)" if partial else "") + ")")
    L.append("\n[비교] 정확도 차이 = 100·(비교 대상 − 기준) %p · 시간 절감률 = 100·(1 − 비교 대상 시간/기준 시간) (음수 = 시간 증가)")
    rows = []
    notes: list[str] = []
    for c in comp.values():
        t = c["times"]

        def sv(key: str) -> str:
            x = t[key]
            if x["saving_percent"] is None:
                return "-"
            return fmt_saving(x["saving_percent"]) + ("*" if x.get("note") else "")

        rows.append([c["label"], fmt_pp(c["test_accuracy_diff_pp"]), fmt_pp(c["best_val_accuracy_diff_pp"]), sv("train_pure_s_total"), sv("train_backward_s_total"),
                     sv("train_pure_median_ms"), sv("bench_pure_median_ms"), sv("bench_backward_median_ms")])
        if c.get("test_accuracy_note"):
            notes.append(f"{c['label']}: {c['test_accuracy_note']}")
        for x in t.values():
            if x.get("note") and x["saving_percent"] is None and x["x"] is not None and x["base"] is not None:
                notes.append(f"{c['label']} · {x['label']}: {x['note']}")
    L += table(["비교 (대상 − 기준)", "테스트 정확도 차", "최고 검증 차", "순수 합계 절감률", "역방향 합계 절감률", "배치당 순수 절감률",
                "측정 순수 절감률", "측정 역방향 절감률"], rows)
    L.append("  (B − A = 양의 고정 임계값의 효과 · C − B = 임계값 적응의 효과 · A~C − D 는 가중치 제약·초기화·전달 규칙·임계값이 함께 다르므로 한 요인으로 돌리지 않는다"
             + (" · * = 참고값 (완주하지 못한 방식의 실행분)" if any("*" in str(v) for r in rows for v in r[3:]) else "") + ")")
    for n in dict.fromkeys(notes):
        L.append(f"  · {n}")
    L.append("\n[학습 상태] 실행 완료 여부와 따로 본 관찰값 (경고로만 남기고 학습 규칙은 바꾸지 않았다)")
    for m in METHODS:
        L.append(f"  {label(m):<16} " + " · ".join(ms[m]["learning_state"]))
    fails = [m for m in METHODS if ms[m]["failure"]]
    if fails:
        L.append("\n[발산·실패]")
        for m in fails:
            f = ms[m]["failure"]
            L.append(f"  {label(m)} · {f['kind']} · 에포크 {f['epoch']} · 배치 {f['batch']}" + (f" (누적 {f['cum_batch']:,} 번째 배치)" if f.get("cum_batch") else "")
                     + f" · 감지: {f.get('detected_in') or '-'} — {f['cause']}")
            tu = f.get("time_until_stop_s")
            if tu:
                L.append(f"    멈출 때까지: 순수 학습 {tu['pure']:.2f}초 (역방향·갱신 {tu['backward']:.2f}초) · 실행한 배치 {f.get('batches_executed', 0):,}")
            ls = f.get("last_stats")
            if ls:
                L.append(f"    멈춘 배치의 기록: CE {fmt_g(ls['ce'])} · 최대 |logit| {fmt_g(ls['max_abs_logit'])} · H 최댓값 " + "/".join(fmt_g(v, 3) for v in ls["max_H"])
                         + " · 갱신 뒤 |W| 최댓값 " + "/".join(fmt_g(v, 3) for v in ls["W_absmax_after"]))
                pb = ls.get("previous_batch")
                if pb:
                    L.append(f"    직전 배치: CE {fmt_g(pb['ce'])} · 최대 |logit| {fmt_g(pb['max_abs_logit'])} · H 최댓값 " + "/".join(fmt_g(v, 3) for v in pb["max_H"])
                             + " · |W| 최댓값 " + "/".join(fmt_g(v, 3) for v in pb["W_absmax"]))
            rp = f.get("replay") or {}
            fn = rp.get("first_nonfinite")
            if fn:
                L.append(f"    재현 (배치 {rp['window_start_batch']}~{rp['failure_batch']} · {rp['batches_replayed']} 배치): 처음 비유한 값 = 배치 {fn['batch']} 의 "
                         f"'{fn['op']}' ({fn['layer']} · {fn['shape']} · NaN {fn['n_nan']} · Inf {fn['n_inf']} (그중 −Inf {fn['n_neginf']})) · 원래 실행과 "
                         + ("같음 (배치 기록값 비트 단위 일치)" if rp.get("matches_original") else f"다름 — {rp.get('note')}"))
            elif rp:
                L.append(f"    재현: {rp.get('note') or rp.get('error')}")
            tail = "    이 방식의 이후 학습은 하지 않았다." + (" 나머지 방식의 실행과 저장은 마쳤다." if str(res.get("status", "")).startswith("완료") else "")
            if ms[m]["test_missing"] == "최종 테스트 전에 실행이 멈춤":
                tail += " 실행이 최종 테스트 전에 멈춰 테스트는 미측정이다."
            elif ms[m]["selected_epoch"] is not None:
                tail += f" 테스트는 발산 전 정상 에포크 중 검증 최선 (에포크 {ms[m]['selected_epoch']}) 모델의 중도 중단 결과다."
            else:
                tail += " 완료한 검증 에포크가 없어 테스트는 미측정이고 비교 차이도 비운다."
            L.append(tail)
    return L


def _blas_name(info: Any) -> str:
    try:
        b = info["blas"]
        return f"{b.get('name')} {b.get('version')}".strip()
    except Exception:                                                       # noqa: BLE001
        return "확인 못함"


def _when(d: dict[str, Any]) -> str:
    if d["epoch"] == 0:
        return "시작 전"
    return f"E{d['epoch']} 끝" if d["kind"] == "에포크 끝" else f"E{d['epoch']} 배치 {d['batch']:,}"


def _diag_of(ex: Experiment, m: str, kind: str | None = None) -> list[dict[str, Any]]:
    return [d for d in ex.diag if d["method"] == m and (kind is None or d["kind"] == kind)]


def _start_last(ex: Experiment, m: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    st = next((d for d in ex.diag if d["method"] == m and d["epoch"] == 0), None)
    ends = _diag_of(ex, m, "에포크 끝")
    return st, (ends[-1] if ends else None)


def _peak(ex: Experiment, m: str, get: Callable[[dict[str, Any]], np.ndarray]) -> tuple[float, int, int] | None:
    """본 학습 배치 기록 중 유한한 값의 최댓값과 위치 (에포크 · 배치)."""
    best: tuple[float, int, int] | None = None
    for g in sorted((g for g in ex.batch_logs if g["method"] == m and g["n"] > 0), key=lambda g: g["epoch"]):
        a = np.asarray(get(g)[: g["n"]], dtype=np.float64)
        fin = np.isfinite(a)
        if not fin.any():
            continue
        i = int(np.argmax(np.where(fin, a, -np.inf)))
        if best is None or float(a[i]) > best[0]:
            best = (float(a[i]), g["epoch"], i + 1)
    return best


def _peak_text(p: tuple[float, int, int] | None) -> str:
    return "-" if p is None else f"{fmt_g(p[0], 4)} (E{p[1]} 배치 {p[2]:,})"


def _layers3(d: dict[str, Any] | None, key: str, f: Callable[[Any], str]) -> str:
    if d is None:
        return "-"
    return "/".join(f(d["layers"][l].get(key)) for l in (1, 2, 3))


def _val_max(ex: Experiment, m: str, key: str) -> tuple[Any, Any]:
    eps = [h for h in ex.history if h["method"] == m and h.get(key) is not None]
    if not eps:
        return None, None
    h = max(eps, key=lambda h: h[key])
    return h[key], h["epoch"]


def threshold_section(ex: Experiment, res: dict[str, Any]) -> list[str]:
    """요청서 1 절의 첫째·둘째 질문 — 양의 고정 임계값 (B − A) 과 임계값 적응 (C − B) 에서 관찰한 값."""
    ms = res["training"]["per_method"]
    comp = res["comparison"]
    L = ["\n[임계값 효과] A·B·C 는 발화 임계값 규칙만 다르다 (같은 비음수 초기 W · 같은 P·N 전달·갱신 · 같은 배치 순서). 관찰값만 적고, 한 번의 실행이라 유의성은 판단하지 않는다."]
    if not ex.diag:
        L.append("  본 학습을 하지 않아 측정값이 없다.")
        return L
    ba, cb = comp["B_vs_A"], comp["C_vs_B"]
    L.append(f"  테스트 정확도: B − A {fmt_pp(ba['test_accuracy_diff_pp'])} · C − B {fmt_pp(cb['test_accuracy_diff_pp'])} "
             f"(최고 검증: B − A {fmt_pp(ba['best_val_accuracy_diff_pp'])} · C − B {fmt_pp(cb['best_val_accuracy_diff_pp'])})"
             + "".join(f" · {c['label']}: {c['test_accuracy_note']}" for c in (ba, cb) if c.get("test_accuracy_note")))
    sl = {m: _start_last(ex, m) for m in METHODS}

    def acc(m: str) -> str:
        r = ms[m]
        return (fmt_pct(r["test_accuracy"]) + (" (중도 중단)" if r["test_interrupted"] else "")) if r["test_accuracy"] is not None else "미측정"

    def startlast(m: str, key: str, f: Callable[[Any], str]) -> str:
        s, e = sl[m]
        return f"{_layers3(s, key, f)} → {_layers3(e, key, f)}" if e is not None else _layers3(s, key, f)

    def sep(m: str) -> str:
        s, e = sl[m]
        g = [fmt_g(d["layers"][3]["sep"]["gap"], 3) if d is not None else "-" for d in (s, e)]
        return f"{g[0]} → {g[1]}" if e is not None else g[0]

    def hz(m: str) -> str:
        h = ms[m]["h3_zero"]
        return f"{h['count']:,} (최장 연속 {h['longest']:,})"

    def vmax(m: str, key: str, pct: bool = False) -> str:
        v, e = _val_max(ex, m, key)
        if v is None:
            return "-"
        return (fmt_pct(v, 1) if pct else f"{v:,}") + f" (E{e})"

    def conc(m: str) -> str:
        v, e = _val_max(ex, m, "val_top_fraction")
        if v is None:
            return "-"
        h = next(h for h in ex.history if h["method"] == m and h["epoch"] == e)
        return f"{fmt_pct(v, 1)} (E{e} · 숫자 {h['val_top_digit']})"

    pct0 = lambda v: fmt_pct(v, 0)                                          # noqa: E731
    ints = lambda v: "-" if v is None else str(v)                           # noqa: E731
    rows = [["테스트 정확도"] + [acc(m) for m in METHODS],
            ["최고 검증 (에포크)"] + [(f"{fmt_pct(ms[m]['val_accuracy'])} (E{ms[m]['selected_epoch']})" if ms[m]["val_accuracy"] is not None else "-") for m in METHODS],
            [f"발화 비율 H1/H2/H3 ({DIAG_N}장 · 시작 → 마지막 에포크 끝)"] + [startlast(m, "firing_rate", pct0) for m in METHODS],
            ["한 번도 발화하지 않은 뉴런 H1/H2/H3 (같은 시점)"] + [startlast(m, "never_firing", ints) for m in METHODS],
            ["H3 특징 분리 폭 (같은 숫자 − 다른 숫자 코사인)"] + [sep(m) for m in METHODS],
            ["학습 중 최대 |logit| 최대"] + [_peak_text(_peak(ex, m, lambda g: g["lmax"])) for m in METHODS],
            ["학습 중 H3 최댓값 최대"] + [_peak_text(_peak(ex, m, lambda g: g["hmax"][:, 2])) for m in METHODS],
            [f"H3 가 {BATCH}장 모두 0 인 학습 배치"] + [hz(m) for m in METHODS],
            ["전체 검증 H3 가 모두 0 인 이미지 (최대)"] + [vmax(m, "val_h3_zero_images") for m in METHODS],
            ["전체 검증 예측 쏠림 (최대 비율)"] + [conc(m) for m in METHODS],
            ["전체 검증 출력 점수가 모두 같은 이미지 (최대)"] + [vmax(m, "val_tied_images") for m in METHODS],
            [f"큰 유한값 배치 (≥ {LARGE_FINITE:g})"] + [f"{ms[m]['large_finite']['count']:,}" for m in METHODS]]
    L += table(["항목", label("A"), label("B"), label("C"), label("D") + " (참고)"], rows)
    L.append("  (발화 비율·무발화 뉴런·분리 폭은 검증 세트 앞 256 장 진단 · '전체 검증' 은 매 에포크 끝 검증 10,000 장 · 학습 중 값은 본 학습 배치 기록 (batches.csv))")
    # 에포크별 발화와 C 의 임계값
    rows = []
    ends = {m: {d["epoch"]: d for d in _diag_of(ex, m, "에포크 끝")} for m in METHODS}
    starts = {m: sl[m][0] for m in METHODS}
    for e in [0] + sorted({d["epoch"] for d in ex.diag if d["kind"] == "에포크 끝"}):
        r = ["시작 전" if e == 0 else f"E{e}"]
        for m in PN_METHODS:
            d = starts[m] if e == 0 else ends[m].get(e)
            r.append(f"{_layers3(d, 'firing_rate', pct0)} · {_layers3(d, 'never_firing', ints)}" if d else "-")
        d = starts["C"] if e == 0 else ends["C"].get(e)
        r.append(_layers3(d, "theta_mean", lambda v: fmt_g(v, 3)) if d else "-")
        hs = [h for h in ex.history if h["epoch"] == e and h["method"] in PN_METHODS] if e else []
        r.append(" · ".join(f"{h['method']} {h['h3_zero_batches']:,}" for h in hs if h.get("h3_zero_batches") is not None) or "-")
        rows.append(r)
    L.append(f"\n  에포크별 발화 ({DIAG_N}장 진단): 발화 비율 H1/H2/H3 · 무발화 뉴런 H1/H2/H3 · C 의 θ 평균 · 그 에포크의 H3 전부 0 배치 수")
    L += table(["시점", label("A"), label("B"), label("C"), "C θ 평균 H1/H2/H3", "H3 전부 0 배치"], rows)
    if hasattr(ex, "models") and ex.models["C"]["th"] is not None:
        rows = []
        bC = ex.best["C"]
        for l in range(3):
            t, t0 = ex.models["C"]["th"][l], ex.th0[l]
            rows.append([f"H{l + 1}", fmt_g(float(t0.mean())), fmt_g(float(t.mean())), fmt_g(float(t.min())), fmt_g(float(t.max())),
                         int(np.count_nonzero(t == 0.)), int(np.count_nonzero(t > t0)), int(np.count_nonzero(t < t0)), f"{t.size}",
                         fmt_g(float(bC["th"][l].mean())) if bC else "-"])
        ce_ = ex.failures["C"]
        L.append("\n  C 의 θ — " + (f"발산·실패로 멈춘 시점 (E{ce_['epoch']} 배치 {ce_['batch']}) 의 값" if ce_ else "본 학습이 끝난 시점의 값")
                 + (f" · 마지막 열은 선택 모델 (E{bC['epoch']}) 의 θ 평균 (같은 에포크의 W 와 함께 복사한 θ)" if bC else ""))
        L += table(["층", "θ0 평균", "마지막 θ 평균", "최소", "최대", "θ = 0 인 뉴런", "θ0 보다 커진 뉴런", "θ0 보다 작아진 뉴런", "뉴런 수", "선택 모델 θ 평균"], rows)
        L.append(f"  (적응: 발화 비율이 목표 {TARGET_RATE:g} 보다 높으면 θ 를 올리고 낮으면 내린다 · 한 배치에 θ0 의 {THETA_LR:g}·|r − {TARGET_RATE:g}| 배만큼 · 0 아래로는 가지 않는다)")
    return L


def connection_section(ex: Experiment) -> list[str]:
    """요청서 7 절 — 0 인 간선과 양수→0 · 0→양수 전환 (사건 횟수 · 같은 간선이 반복해서 셀 수 있음)."""
    rows_all = [r for r in ex.conn_rows if r["method"] in PN_METHODS]
    L = ["\n[연결 복구] A·B·C 의 0 인 간선 · 양수→0 · 0→양수 전환 (매 학습 배치 직전·직후 비교 · 시간 측정 밖 · 사건 횟수라 같은 간선이 반복해서 셀 수 있음)"]
    if not rows_all:
        L.append("  측정 없음")
        return L
    rows = []
    for m in PN_METHODS:
        mr = [r for r in rows_all if r["method"] == m]
        if not mr:
            continue
        for l in MATS:
            lr = [r for r in mr if r["layer"] == l]
            first, last = lr[0], lr[-1]
            rows.append([label(m), l, f"{first['edges']:,}", f"{first['zero_edges']:,}", f"{last['zero_edges']:,} ({fmt_pct(last['zero_fraction'], 1)})",
                         f"{last['pos_to_zero_cum']:,}", f"{last['zero_to_pos_cum']:,}", fmt_g(last["W_max"], 4), f"E{last['epoch']} {last['point']}"])
    L += table(["방식", "층", "간선 수", "초기 0 간선", "마지막 0 간선 (비율)", "누적 양수→0", "누적 0→양수", "마지막 W 최댓값", "마지막 기록"], rows)
    eps = sorted({r["epoch"] for r in rows_all})
    rows = []
    for e in eps:
        r = ["초기" if e == 0 else f"E{e}"]
        for m in PN_METHODS:
            lr = {x["layer"]: x for x in rows_all if x["method"] == m and x["epoch"] == e}
            r.append("/".join(fmt_pct(lr[l]["zero_fraction"], 1) for l in MATS) + f" · {sum(lr[l]['zero_to_pos'] for l in MATS):,}" if len(lr) == 4 else "-")
        rows.append(r)
    L.append("\n  에포크별 0 간선 비율 W1/W2/W3/W4 · 그 에포크의 0→양수 전환 합계")
    L += table(["시점", label("A"), label("B"), label("C")], rows)
    for m in PN_METHODS:
        mr = [r for r in rows_all if r["method"] == m]
        if not mr:
            continue
        z2p = sum(mr[-1 - k]["zero_to_pos_cum"] for k in range(4)) if len(mr) >= 4 else 0
        p2z = sum(mr[-1 - k]["pos_to_zero_cum"] for k in range(4)) if len(mr) >= 4 else 0
        L.append(f"  {label(m)}: 누적 양수→0 {p2z:,} 건 · 0→양수 {z2p:,} 건 — "
                 + ("0 이 된 간선이 다시 양수가 된 사건이 있었다." if z2p else "0 이 된 간선이 다시 양수가 된 사건은 없었다.")
                 + (" (초기 W4 의 0 원소에서 시작한 전환도 포함)" if any(r["layer"] == "W4" and r["epoch"] == 0 and r["zero_edges"] for r in mr) else ""))
    L.append("  0→양수는 그 간선의 입력이 발화하고 목적지에 양의 순교정 (P − N > 0) 이 도착했을 때만 생긴다. 발화가 완전히 멎은 뉴런에 연결된 간선은")
    L.append("  갱신량이 0 이라 복구되지 않을 수 있으므로, 0→양수 사건이 있다고 해서 모든 0 간선이 복구된다는 뜻은 아니다.")
    return L


def stability_section(ex: Experiment, res: dict[str, Any]) -> list[str]:
    ms = res["training"]["per_method"]
    L = ["\n[안정성] 비유한 값 (NaN·Inf) · 큰 유한값 · 발화 정지를 구분한다 (비유한 값만 그 방식을 멈추고, 나머지는 경고로만 남긴다)"]
    for m in METHODS:
        r = ms[m]
        f = r["failure"]
        lg = r["large_finite"]
        hz = r["h3_zero"]
        parts = [f"비유한: {f['kind']} (E{f['epoch']} 배치 {f['batch']} · {f.get('detected_in') or '-'})" if f else "비유한: 없음"]
        if lg["count"]:
            fi = lg["first"]
            parts.append(f"큰 유한값 배치 {lg['count']:,} (처음 E{fi['epoch']} 배치 {fi['batch']:,}: {fi['what']} {fmt_g(fi['value'], 3)})")
        else:
            parts.append("큰 유한값: 없음")
        if hz["count"]:
            fi = hz["first"]
            la = hz["longest_at"]
            parts.append(f"H3 전부 0 배치 {hz['count']:,} (처음 E{fi['epoch']} 배치 {fi['batch']:,} · 최장 연속 {hz['longest']:,} — E{la['end_epoch']} 배치 {la['end_batch']:,} 에서 끝)")
        else:
            parts.append("H3 전부 0 배치: 없음")
        ev = [x for x in r["events"] if x["kind"].startswith("상한 초과")]
        if ev:
            bad = [x for x in ev if "다름" in x["kind"]]
            parts.append(f"가려질 수 있는 값의 상한 초과 {len(ev)} 회 (처음 E{ev[0]['epoch']} 배치 {ev[0]['batch']:,} · {ev[0]['where']}) → "
                         + (f"구간 재계산이 원래 실행과 달라 확인 못 한 배치 {len(bad)} (첫 E{bad[0]['epoch']} 배치 {bad[0]['batch']:,}: {bad[0].get('replay_note') or '끝 상태 다름'})"
                            if bad else "구간 재계산 결과 원래 실행과 같고 비유한 값 없음") + f" · 이후 정밀 확인 {r['careful_batches']:,} 배치")
        mm = [x for x in r["events"] if x["kind"] == "정밀 확인 불일치"]
        if mm:
            parts.append(f"정밀 확인 불일치 {len(mm)} 회 (첫 E{mm[0]['epoch']} 배치 {mm[0]['batch']}: {mm[0]['where']})")
        L.append(f"  {label(m):<16} " + " · ".join(parts))
    L.append(f"  하한·ReLU 가 −Inf 를 0 으로 바꿔 숨기지 않도록 매 배치 (시간 측정 밖) 갱신 전 W 의 최댓값으로 ReLU 직전 Z 와 0 하한 직전 W 의 크기 상한을 계산했다 "
             f"(상한 ≤ {PRE_LIMIT:g} 이면 비유한 값이 없음이 보장됨). 상한을 넘으면 마지막 100 배치 구간을 다시 계산해 실제 값을 확인한다.")
    return L


def diag_section(ex: Experiment) -> list[str]:
    L = [f"\n[진단 — 교정 신호 P·N · BP 대비 방향 · 특징 구분력] 검증 세트 앞 {DIAG_N} 장 · 갱신 없이 · 시간 측정 밖 · 모델 선택에 쓰지 않음 (모든 시점은 signals.csv)"]
    if not ex.diag:
        L.append("  측정 없음")
        return L
    L.append("  P·N = 같은 표본의 D4 → P4·N4 를 학습과 같은 전달 함수로 H3·H2·H1 까지 보낸 값 · 평균은 층의 모든 표본×뉴런 칸 · 상쇄율 = 1 − Σ|P−N| / Σ(P+N) (분모 0 이면 결측)")
    L.append("  BP 코사인·크기 비 = W_l 수정량 (P_l − N_l)ᵀ·H_(l−1) 과 같은 W·θ·입력의 정확한 BP 수정량 D_lᵀ·H_(l−1) 을 펼친 벡터의 코사인과 ‖이 방식‖/‖BP‖")
    for m in PN_METHODS:
        pts = [d for d in _diag_of(ex, m) if d["epoch"] == 0 or (d["epoch"] == 1 and d["kind"] != "에포크 끝" and d["batch"] in (DIAG_EVERY, 1000))
               or d["kind"] == "에포크 끝"]
        ends = [d for d in pts if d["kind"] == "에포크 끝"]
        keep = [d for d in pts if d["kind"] != "에포크 끝"] + ([ends[0]] if ends else []) + ([ends[len(ends) // 2]] if len(ends) > 2 else []) + ([ends[-1]] if len(ends) > 1 else [])
        rows = []
        for d in keep:
            for l in (3, 2, 1):
                ly = d["layers"][l]
                rows.append([_when(d), f"H{l}", fmt_g(ly.get("mean_P")), fmt_g(ly.get("mean_N")), fmt_g(ly.get("mean_PpN")), fmt_g(ly.get("mean_abs_PmN")),
                             fmt_f(ly["cancellation"], 3) if ly.get("cancellation") is not None else "결측",
                             fmt_f(ly["update_cos_vs_bp"], 3) if ly.get("update_cos_vs_bp") is not None else f"결측 ({ly.get('update_note') or '-'})",
                             fmt_g(ly.get("update_norm_ratio_vs_bp"), 3), fmt_pct(ly["firing_rate"], 0), ly["never_firing"], fmt_pct(ly["W_zero_fraction"], 1)])
        if rows:
            L.append(f"\n  {label(m)}")
            L += table(["시점", "층", "mean P", "mean N", "mean P+N", "mean |P−N|", "상쇄율", "BP 코사인", "크기 비", "발화 비율", "무발화 뉴런", f"들어오는 W 0 비율"], rows)
    rows = []
    for m in METHODS:
        s, e = _start_last(ex, m)
        for tag, d in (("시작 전", s), (_when(e) if e else "-", e)):
            if d is None:
                continue
            r = [label(m), tag]
            for l in (1, 2, 3):
                sp = d["layers"][l]["sep"]
                r.append(f"{fmt_g(sp['same_cos'], 3)} / {fmt_g(sp['diff_cos'], 3)} / {fmt_g(sp['gap'], 3)}" + (f" (영벡터 {sp['zero_vectors']})" if sp["zero_vectors"] else ""))
            rows.append(r)
    if rows:
        L.append("\n  특징 구분력: 같은 숫자 코사인 / 다른 숫자 코사인 / 분리 폭 (발화가 전혀 없는 표본은 코사인이 정의되지 않아 빼고 그 수를 괄호에 적음)")
        L += table(["방식", "시점", "H1", "H2", "H3"], rows)
    look = {(d["method"], d["epoch"], d["batch"], d["kind"]): d for d in ex.diag}
    keys = sorted({(d["epoch"], d["batch"], d["kind"]) for d in ex.diag if d["epoch"] == 0 or d["kind"] == "에포크 끝"
                   or (d["epoch"] == 1 and d["batch"] in (DIAG_EVERY, 500, 1000, 2000, 3000))}, key=lambda k: (k[0], k[2] == "에포크 끝", k[1]))
    rows = []
    for k in keys:
        r = [_when({"epoch": k[0], "batch": k[1], "kind": k[2]})]
        for m in METHODS:
            d = look.get((m,) + k)
            if not d:
                r.append("-")
                continue
            pt = d["point"]
            r.append(f"{fmt_pct(pt['accuracy'], 1)} · {pt['top_digit']} ({fmt_pct(pt['top_fraction'], 0)}) · {fmt_g(pt['max_abs_logit'], 3)}")
        rows.append(r)
    if rows:
        L.append(f"\n  {DIAG_N}장 정확도 · 가장 많이 예측한 숫자 (비율) · 최대 |logit|")
        L += table(["시점", label("A"), label("B"), label("C"), label("D")], rows)
    over = [d for d in ex.diag if d["nonfinite"]]
    L.append("  진단용 계산만 넘친 시점: " + (" · ".join(f"{d['method']} {_when(d)} {d['nonfinite']}" for d in over) if over else "없음")
             + " (학습 W 는 매 배치 유한성을 확인했으므로 이 경우는 학습 발산과 구별한다)")
    return L


def batch_log_section(ex: Experiment) -> list[str]:
    """배치별 기록 (batches.csv) 의 최댓값과 위치 — 진단 시점 사이의 급변도 보이도록 (관찰값만 · 판정하지 않음)."""
    lgs_all = [g for g in ex.batch_logs if g["n"] > 0]
    if not lgs_all:
        return []
    L = ["\n[배치 기록 요약 — batches.csv] 본 학습의 매 배치 값 중 최댓값과 위치 (갱신 전 CE · 최대 |logit| · 최대 점수 차 · H 최댓값 · |W| 최댓값 · 시간 측정 밖)"]
    rows = []
    for m in METHODS:
        lgs = [g for g in lgs_all if g["method"] == m]
        if not lgs:
            continue
        bad = 0
        for g in lgs:
            n = g["n"]
            v = np.column_stack([g["ce"][:n], g["lmax"][:n], g["hmax"][:n]])
            bad += int(np.count_nonzero(~np.isfinite(v).all(axis=1)))
        rows.append([label(m), f"{sum(g['n'] for g in lgs):,}", _peak_text(_peak(ex, m, lambda g: g["ce"])), _peak_text(_peak(ex, m, lambda g: g["lmax"])),
                     _peak_text(_peak(ex, m, lambda g: g["gap"])), _peak_text(_peak(ex, m, lambda g: g["hmax"][:, 0])),
                     _peak_text(_peak(ex, m, lambda g: g["hmax"][:, 2])), _peak_text(_peak(ex, m, lambda g: g["wabs"].max(axis=1))), f"{bad:,}"])
    L += table(["방식", "기록 배치", "갱신 전 CE 최대", "최대 |logit| 최대", "최대 점수 차 최대", "H1 최댓값 최대", "H3 최댓값 최대", "|W| 최댓값 최대", "비유한 기록 배치"], rows)
    L.append("  (최댓값은 유한한 기록만으로 계산 · 비유한 기록은 멈춘 배치 · 급증 뒤 발화가 줄었는지는 위 진단 표와 batches.csv 로 본다)")
    return L


def failure_section(ex: Experiment) -> list[str]:
    if not ex.trace_rows:
        return []
    L = ["\n[발산 재현 요약 — failure_trace.csv] 마지막 100 배치 구간 시작의 W·θ 사본에서 실패 배치까지 다시 계산 (시간 측정 밖 · 원래 모델과 선택 모델은 그대로)"]
    by: dict[tuple[str, int, int], list[list[Any]]] = {}
    for r in ex.trace_rows:
        by.setdefault((r[0], r[2], r[3]), []).append(r)

    def get(rows: list[list[Any]], prefix: str, idx: int = 13) -> str:
        for r in rows:
            if str(r[6]).startswith(prefix):
                if not r[9]:                                                # NaN·Inf 가 하나라도 있으면 (개수·유한 원소 최대는 CSV)
                    return "비유한"
                return fmt_g(r[idx], 3) if r[idx] is not None else "-"
        return "-"

    for m in METHODS:
        keys = sorted(k for k in by if k[0] == m)
        if not keys:
            continue
        rows = []
        for k in keys[-6:]:
            rr = by[k]
            bad = next((r for r in rr if r[17]), None)
            if m == "D":
                sig = " / ".join(get(rr, f"D_prev = (D·W{l + 1})") for l in (3, 2, 1))
                wl = "/".join(get(rr, f"W{l} 갱신") for l in (4, 3, 2, 1))
            else:
                sig = " / ".join(f"{get(rr, f'P_prev (W{l + 1}')}·{get(rr, f'N_prev (W{l + 1}')}" for l in (3, 2, 1))
                wl = "/".join(get(rr, f"W{l} 갱신 (0 하한 직전)") for l in (4, 3, 2, 1))
            rows.append([f"{k[1]}·{k[2]}", get(rr, "CE", 15), get(rr, "logits"), "/".join(get(rr, f"H{l} =") for l in (1, 2, 3)), sig, wl,
                         (f"{bad[6]} ({bad[7]} · −Inf {bad[12]})" if bad else "")])
        L.append(f"  {label(m)} — 마지막 {len(rows)} 배치 (전체 {len(keys)} 배치는 CSV)")
        L += table(["에포크·배치", "CE", "최대 |logit|", "H1/H2/H3 최댓값", ("최대 |D_prev| H3/H2/H1" if m == "D" else "최대 P·N H3/H2/H1"),
                    "갱신 직후 (하한 전) 최대 |W| W4/W3/W2/W1", "처음 비유한 연산"], rows)
    return L


def build_summary(ex: Experiment, res: dict[str, Any]) -> str:
    ms = res["training"]["per_method"]
    L: list[str] = []
    L.append(f"{PROGRAM} (버전 {VERSION}) — 결과 요약")
    L.append(f"실행 {res['started']} ~ {res['finished']} · 상태: {res['status']}" + (f" · {res['status_detail']}" if res["status_detail"] else ""))
    L.append(f"프로그램 SHA-256 {res['program_sha256']}" + (f" · 사본 {res['source_copy']}" if res.get("source_copy") else ""))
    fl = res.get("files") or {}
    if fl:
        L.append("저장 파일: " + " · ".join(fl["written"]) + (f"\n  만들지 않은 파일: {' · '.join(fl['not_written'])} — {fl['not_written_reason']}" if fl["not_written"] else ""))
    L.append("")
    L.append("[실험 질문] 순전파 연결 강도 W 의 하한을 0 으로 두고 교정 신호를 강화 P 와 약화 N (둘 다 0 이상) 으로 나눠, 표본별 실제 순전파 기여량")
    L.append("            H_i·W_ji 에 따라 두 채널을 각각 전달한다 (오답 출력은 약화 신호 N 만 보낸다 · 음수 가중치를 만들거나 두 신호를 교환하지 않는다).")
    L.append("  1) 편향 없는 비음수 완전연결망에 양의 발화 임계값을 추가하면 분류 성능과 특징 구분력이 개선되는가? (B − A)")
    L.append("  2) 임계값을 뉴런별로 조절하면 발화 집중, 신호 증폭과 층 전체의 발화 정지를 줄일 수 있는가? (C − B)")
    L.append("  3) 정확도, 안정성, 학습 시간에서 기존 BP 와 얼마나 차이가 나는가? (A~C − D)")
    for m in METHODS:
        L.append(f"  {label(m):<16} {RULES[m]}")
    L.append("  공통 순전파: H_l = max(H_(l−1)·W_lᵀ − θ_l, 0) (A·D 는 θ 없음) · logits = H3·W4ᵀ · 안정된 softmax · 평균 CE · D4 = onehot − prob (출력에 임계값·ReLU·클리핑 없음)")
    L.append("  A·B·C: P4 = max(D4, 0) · N4 = max(−D4, 0) → l = 4 → 1: ① l > 1 이면 갱신 전 W_l 로 P_prev = (P·W)⊙H_prev, N_prev = (N·W)⊙H_prev")
    L.append("         ② U = P − N 으로 W_l += (η_l/b)·Uᵀ·H_(l−1) (dgemm 제자리 · 표본 합산 뒤) → W_l ← max(W_l, 0) 한 번. W1 도 학습하되 픽셀로는 보내지 않는다.")
    L.append("  편향·모멘텀·Adam·가중치 감쇠·추가 증폭·오차 클리핑·가중치 상한·재정규화·이상 시 재초기화·영구 삭제 마스크·최소 양수 강제 없음.")
    L.append("  주의: D 와 A~C 는 가중치 제약 · 초기화 · 전달 규칙 · 임계값이 함께 달라 D 와의 차이를 한 요인으로 돌리지 않는다. A·B·C 끼리는 임계값 규칙만 다르다.")
    env = res["environment"]
    if env:
        L.append(f"\n[환경] Python {env.get('python')} · NumPy {env.get('numpy')} · SciPy {env.get('scipy')} · Numba {env.get('numba')} · {env.get('platform')} · "
                 f"논리 CPU {env.get('cpu_count')} · 단일 스레드 (환경 변수 {', '.join(THREAD_ENV)} = 1) · float64")
        L.append(f"       BLAS: NumPy 행렬곱 {_blas_name(env.get('numpy_build'))} · SciPy dgemm {_blas_name(env.get('scipy_build'))} "
                 "(순전파·전달 행렬곱은 NumPy, 네 방식의 가중치 갱신은 SciPy dgemm 제자리 누적)")
    d = res["data"]
    L.append(f"[데이터] {d['source']['folder']} · 공식 MNIST 여부: {'예' if d['standard_mnist'] else '아니오'} ({d['standard_reason']})")
    L.append(f"         학습 50,000 · 검증 10,000 (층화 분할, 검증 숫자별 {d['split']['val_counts']}) · 공식 테스트 10,000 은 최종 평가에만")
    st = res["settings"]
    L.append(f"[설정] DIMS {tuple(st['DIMS'])} · ETA {tuple(st['ETA'])} · SEED {st['SEED']} · BATCH {st['BATCH']} · EVAL_BATCH {st['EVAL_BATCH']} · "
             f"EPOCHS {st['EPOCHS']} · WARMUP {st['WARMUP_BATCHES']} · BENCH {st['BENCH_BATCHES']}×{st['BENCH_ROUNDS']}")
    L.append(f"       CAL_N {st['CAL_N']} · THETA_QUANTILE {st['THETA_QUANTILE']} · TARGET_RATE {st['TARGET_RATE']} · THETA_LR {st['THETA_LR']} · "
             f"INIT_LOG_SIGMA {st['INIT_LOG_SIGMA']} (분위수·목표 발화율은 첫 실험용 설정 · 생물학적 상수나 최적값이 아님)")
    ii = res.get("init")
    if ii:
        L.append(f"\n[초기화·임계값] D = init_bp (V26) · A·B·C = init_positive: W1~W3 로그정규 (0, {INIT_LOG_SIGMA:g}) 행 합 1 · W4 = D 의 초기 W4 + 열마다 c_i "
                 f"(옮긴 열 {ii['W4_shift_columns']}/32 · c 최대 {fmt_g(ii['W4_shift_c_max'])} · W4 의 0 원소 {ii['W4_zero_entries']})")
        L.append(f"  θ0 = 첫 에포크 학습 순서 앞 {CAL_N} 장 (앞 5 개 인덱스 {ii['calibration_first5']}) 의 층별 {THETA_QUANTILE:g} 분위수 (선형 보간 · 하한 1e-8) · "
                 f"산출 {ii['calibrate_seconds']:.3f}초 (순수 학습 시간에 넣지 않음)")
        L.append("  θ0 평균 H1/H2/H3 " + " / ".join(f"{v:.8f}" for v in ii["theta0_mean"]) + " · 최소 " + " / ".join(fmt_g(v) for v in ii["theta0_min"])
                 + " · 최대 " + " / ".join(fmt_g(v) for v in ii["theta0_max"]))
        L.append("  산출 표본에서 θ0 를 적용한 발화 비율 H1/H2/H3 " + " / ".join(fmt_pct(v, 1) for v in ii["calibration_firing_rate"])
                 + f" (산출에 쓴 같은 표본이라 정의상 약 {fmt_pct(1 - THETA_QUANTILE, 0)} · 선형 보간과 같은 값 때문에 조금 다를 수 있음)")
        for r in ii["theta_references"]:
            L.append(f"  참고값 {r['name']}: 요청서 {r['reference']:.8f} (반올림) · 계산 {r['computed']:.10f} · 차 {fmt_g(r['abs_diff'])} → {r['status']}")
    L += final_tables(ex, res)
    L += threshold_section(ex, res)
    L += connection_section(ex)
    L += stability_section(ex, res)
    # 에포크별
    L.append("\n[에포크별] 검증 정확도 · 검증 CE · 순수 학습(초) · 역방향·갱신(초) · D 와 다른 검증 예측 수 (전체 검증 10,000 장)")
    by = {(h["epoch"], h["method"]): h for h in res["training"]["history"]}
    rows = []
    last_e = max([ex.epochs_done] + [h["epoch"] for h in res["training"]["history"]])   # 중단된 에포크의 부분 기록도 보인다
    for e in range(1, last_e + 1):
        r = [e, next((h.get("order", "") for (ee, _), h in by.items() if ee == e), "")]
        for m in METHODS:
            h = by.get((e, m), {})
            if h.get("status") == "완료" and h.get("val_accuracy") is not None:
                r.append(f"{fmt_pct(h['val_accuracy'])} · {h['val_ce']:.4f} · {h['pure_ns'] / 1e9:.2f} · {h['backward_ns'] / 1e9:.2f}"
                         + (f" · {h['val_diff_vs_bp']:,}" if m != "D" and h.get("val_diff_vs_bp") is not None else ""))
            elif h.get("failure"):
                r.append(f"{h['status']} (배치 {h['failure']['batch']}" + (f" · 멈출 때까지 {h['pure_ns'] / 1e9:.2f}초)" if h.get("pure_ns") is not None else ")"))
            else:
                r.append(h.get("status", "-"))
        rows.append(r)
    L += table(["에포크", "순서", label("A"), label("B"), label("C"), label("D")], rows) if rows else ["  완료한 에포크 없음"]
    sel = res["selection"]
    L.append("  모델 선택 (검증 정확도 최고 → 같으면 검증 CE 낮은 쪽 → 같으면 이른 에포크 · 같은 에포크의 W 와 θ 를 함께 복사): " + " · ".join(
        f"{m} 에포크 {sel[m]['epoch']}" if sel.get(m) else f"{m} 없음" for m in METHODS))
    # 속도 측정
    b = res.get("benchmark")
    if b:
        L.append(f"\n[속도 측정] 첫 에포크의 같은 {b['batches']} 배치 · 라운드마다 초기 W·θ 복제본에서 연속 갱신 · 라운드 평균 ms/배치 (순수 학습 / 역방향·갱신)")
        rows = [[rr["round"], rr["order"]] + [(f"{rr['methods'][m]['pure_ms_per_batch']:.4f} / {rr['methods'][m]['backward_ms_per_batch']:.4f}"
                                               if rr["methods"][m]["complete"] else
                                               f"불완전 (배치 {rr['methods'][m]['nonfinite']['batch']} · 실행분 {rr['methods'][m]['pure_ms_per_batch']:.4f})")
                                              for m in METHODS] for rr in b["rounds"]]
        L += table(["라운드", "순서", "A", "B", "C", "D"], rows)
        srows = []
        for m in METHODS:
            s = b["summary"][m]
            if s["normal_rounds"]:
                srows.append([label(m), f"{s['normal_rounds']}/{BENCH_ROUNDS}", f"{s['pure']['median']:.4f}",
                              f"{s['pure']['q1']:.4f}~{s['pure']['q3']:.4f} ({s['pure']['iqr']:.4f})", f"{s['backward']['median']:.4f}",
                              f"{s['backward']['q1']:.4f}~{s['backward']['q3']:.4f} ({s['backward']['iqr']:.4f})",
                              f"{s['forward']['median']:.4f}", "예" if s["deterministic_across_rounds"] else "아니오"])
            else:
                srows.append([label(m), f"0/{BENCH_ROUNDS}", "-", "-", "-", "-", "-", "-"])
        L += table(["방식", "정상 라운드", "순수 학습 중앙값", "Q1~Q3 (IQR)", "역방향·갱신 중앙값", "Q1~Q3 (IQR)", "순전파·출력 오차 중앙값", "라운드 끝 W·θ 동일"], srows)
        L.append("  중앙값·사분위는 정상 (비유한 값 없이 끝난) 라운드만으로 계산했다. 라운드별·배치별 원자료는 benchmark.csv (ns · 상태 열) 에 있다.")
    # 측정 구간
    td = res["timing_definition"]
    L.append("\n[측정 구간] time.perf_counter_ns()")
    L.append(f"  t0 = {td['t0']} · t1 = {td['t1']} · t2 = {td['t2']}")
    L.append(f"  순전파 및 출력 오차 계산 = {td['forward']} · 역방향 전달 및 가중치 갱신 = {td['backward_update']} · 순수 학습 = {td['pure_train']}")
    L.append(f"  제외: {td['excluded']}.")
    tm = res["times_seconds"]
    L.append(f"  참고 (순수 학습 밖): 초기 임계값 산출 {tm['calibrate_s']:.3f}초 · 컴파일 {tm['compile_s']:.2f}초 · 검산 {tm['checks_s']:.2f}초 · 워밍업 {tm['warmup_s']:.2f}초 · "
             f"속도 측정 {tm['bench_s']:.2f}초 · 검증 평가 {tm['val_eval_s']:.2f}초 · 진단 {tm['diag_s']:.2f}초 · 발산 재현 {tm['replay_s']:.2f}초 · "
             f"정밀 확인 {tm['careful_s']:.2f}초 · 테스트 {tm['test_eval_s']:.2f}초 · 프로그램 전체 {fmt_s(tm['program_elapsed'])}")
    L.append(f"  학습 루프 벽시계 (순수 학습 + 배치 추출 + 배치별 기록·유한성·상한 확인·연결 전환 집계·W 사본) 합계 {tm['train_loop_wall_s']:.2f}초")
    # 검산
    cs = res["checks"]["summary"]
    L.append(f"\n[검산] 통과 {cs['passed']}/{cs['total']}" + (f" · 실패 {cs['failed']}" if cs["failed"] else "") + (f" · 경고 {cs['warnings']}" if cs["warnings"] else ""))
    groups: dict[str, list[int]] = {}
    for g in ("input", "split", "init", "examples", "first_batch", "integrity", "first_step"):
        for c in res["checks"][g]:
            x = groups.setdefault(c["group"], [0, 0])
            x[0] += c["status"] == "통과"
            x[1] += 1
    L.append("  " + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()))
    fb = res.get("first_batch")
    if fb:
        ir = fb["first_index_reference"]
        L.append(f"  첫 배치 (갱신 전 정답 수 " + " · ".join(f"{m} {fb['correct'][m]}" for m in METHODS) + f" / {fb['batch_n']}) 참고값 — 실제 계산값과 함께 기록 (대입하지 않음 · 절대 {REF_ATOL:g} + 상대 {REF_RTOL:g} 기준):")
        L.append(f"    첫 표본 인덱스 5 개: 요청서 {ir['reference']} · 계산 {ir['computed']} → {ir['status']}")
        for r in fb["references"]:
            L.append(f"    {r['name']}: 요청서 {r['reference']:.15g} · 계산 {r['computed']:.15g} · 절대 차 {fmt_g(r['abs_diff'])} → {r['status']}")
        if not fb["reference_applicable"]:
            L.append(f"    (공식 MNIST 가 아니라 참고값 대조는 적용하지 않음: {res['data']['standard_reason']})")
        fbc = res["checks"]["first_batch"]
        mx = {k: max([(c.get("max_abs_diff") or 0.0) for c in fbc if c["id"].startswith(k)] or [0.0])
              for k in ("fb.A.P", "fb.A.N", "fb.A.pre", "fb.A.W", "fb.B.P", "fb.B.N", "fb.B.pre", "fb.B.W", "fb.D.", "fb.fwd.")}
        L.append(f"  간선별 합산 기준 (3 차원 T = H_prev·W 를 직접 만들어 합산) 대비 최대 차 — A: P {fmt_g(mx['fb.A.P'])} · N {fmt_g(mx['fb.A.N'])} · "
                 f"하한 직전 W {fmt_g(mx['fb.A.pre'])} · 갱신된 W {fmt_g(mx['fb.A.W'])} / B·C: P {fmt_g(mx['fb.B.P'])} · N {fmt_g(mx['fb.B.N'])} · "
                 f"하한 직전 W {fmt_g(mx['fb.B.pre'])} · 갱신된 W {fmt_g(mx['fb.B.W'])} / D (einsum 기준) {fmt_g(mx['fb.D.'])} / 순전파 (fsum 기준) {fmt_g(mx['fb.fwd.'])}")
        L.append("  전달 순서 (원본 W 기준 차 / 갱신 후 W 로 전달했다면의 차): " + " · ".join(
            f"{m} {k} {fmt_g(v['vs_original_W'])} / {fmt_g(v['vs_updated_W'])}" for m, oi in fb["order_check"].items() for k, v in oi.items()))
        sg = fb.get("signal_sums") or {}
        if sg:
            L.append("  첫 배치 P·N 합 (H3): " + " · ".join(f"{m} P {fmt_g(sg[f'{m}.H3']['P_sum'], 12)} · N {fmt_g(sg[f'{m}.H3']['N_sum'], 12)}"
                                                       for m in PN_METHODS if f"{m}.H3" in sg))
    for g in ("input", "split", "init", "examples", "first_batch", "integrity", "first_step"):
        for c in res["checks"][g]:
            if c["status"] != "통과":
                L.append(f"  {c['status']}: [{c['group']}] 조건 {c['condition']} · 층 {c['layer']} · {c['name']} — {c.get('detail', '')}"
                         + (f" · 최대 절대 차 {fmt_g(c.get('max_abs_diff'))}" if c.get("max_abs_diff") is not None else ""))
    L += diag_section(ex)
    L += batch_log_section(ex)
    L += failure_section(ex)
    L.append("\n[행렬곱 횟수 — 논리적 밀집 행렬곱, 한 배치당] 순전파 4 · 가중치 갱신 4 · 층간 역전달 A·B·C 6 (P·N 각 3) / D 3 → 합계 A·B·C 14 · D 11.")
    L.append("  이 횟수만으로 실행 시간이나 실제 연산량 감소율을 추정하지 않는다. 밀집 BLAS 는 0 인 원소 (0 간선 · 발화하지 않은 뉴런) 도 계산하고, 시간은 행렬 크기·")
    L.append("  메모리 접근·원소별 연산 (H 곱 · 0 하한 · 적응) · 함수 호출 비용에 좌우된다. 위의 시간은 모두 실제 측정값이다.")
    L.append("\n[한계]")
    L.append(f"  · 한 seed · 한 번의 실행 · {EPOCHS} 에포크 · 이 컴퓨터 (CPU 단일 스레드 · float64) 에서 관찰한 결과다. 다른 seed·에포크 수·하드웨어로 일반화하지 않는다.")
    L.append("  · 정확도 차이는 단일 실행의 차이라 통계적 유의성을 판단하지 않았다. 학습률·분위수·목표 발화율은 튜닝하지 않은 첫 실험용 설정이다.")
    L.append(f"  · θ0 는 {fmt_pct(THETA_QUANTILE, 0)} 분위수 (THETA_QUANTILE {THETA_QUANTILE:g}) 로, C 의 목표 발화율은 {fmt_pct(TARGET_RATE, 0)} (TARGET_RATE {TARGET_RATE:g}) 로 정했다. 생물학적 상수나 최적값으로 해석하지 않는다.")
    L.append("  · D 와 A~C 는 가중치 부호 제약 · 초기화 · 전달 규칙 · 임계값이 함께 다르다. D 와의 정확도·시간 차이를 한 요인의 효과로 돌리지 않는다.")
    L.append("  · 시간은 같은 프로세스에서 순서를 돌려 가며 쟀지만 운영체제·캐시·전력 상태의 영향을 받는다. 작은 시간 차이는 속도 측정의 Q1~Q3 와 함께 본다.")
    L.append(f"  · 진단은 검증 세트 앞 {DIAG_N} 장 한 묶음의 측정이다. 큰 유한값 기준 ({LARGE_FINITE:g}) 과 예측 쏠림 경고 기준 ({CONCENTRATION_WARN:g}) 은 읽기 편의를 위한 경계다.")
    L.append("  · 연결 전환 수는 사건 횟수라 같은 간선이 반복해서 셀 수 있다. 배치별 W 이력은 저장하지 않았다.")
    L.append("  · 발산 재현은 마지막 100 배치 구간만 다시 계산한다. 그 이전의 원인 (예: 오래 누적된 가중치 성장) 은 batches.csv · signals.csv 의 추세로 본다.")
    return "\n".join(L) + "\n"

# ======================================================================
# 메뉴
# ======================================================================
def run_comparison() -> int:
    t_program = time.perf_counter_ns()
    say(f"\n[설정] DIMS {DIMS} · ETA {ETA} · SEED {SEED} · BATCH {BATCH} · EVAL_BATCH {EVAL_BATCH} · EPOCHS {EPOCHS} · "
        f"WARMUP {WARMUP_BATCHES} · BENCH {BENCH_BATCHES}×{BENCH_ROUNDS} · float64 · 단일 스레드")
    say(f"       CAL_N {CAL_N} · THETA_QUANTILE {THETA_QUANTILE} · TARGET_RATE {TARGET_RATE} · THETA_LR {THETA_LR} · INIT_LOG_SIGMA {INIT_LOG_SIGMA}")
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
        say(f"\n[저장 위치 오류] {script_dir() / 'runs_v29'} 에 결과 폴더를 만들 수 없다 ({exc}). .py 를 쓰기 가능한 폴더로 옮겨 다시 실행한다.")
        return 1
    try:
        return ex.run()
    except KeyboardInterrupt:
        say("\n[중단] 저장 중 Ctrl+C — 결과 폴더에 일부만 남았을 수 있다.")
        return 1


def interactive_menu() -> int:
    say(f"\n{PROGRAM} {VERSION} — MNIST 단순 FCL (784 → 128 → 64 → 32 → 10) · 비음수 W 의 P·N 학습과 발화 임계값 비교")
    say("  1. MNIST 비음수 P·N 학습과 발화 임계값 3조건 및 표준 BP 비교 (Enter)")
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
