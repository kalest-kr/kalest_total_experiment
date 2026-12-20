#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fc_v28_activity_pn_vs_v26_bp.py (버전 28.0.0)

MNIST 단순 완전연결망 (784 → ReLU 128 → ReLU 64 → ReLU 32 → 출력 10 → softmax, 편향 없음) 에서 역방향 오차 전달 규칙만 바꾼
세 방식을 같은 조건으로 10 에포크씩 학습해 분류 정확도 · 실제 학습 시간 · 교정 신호의 상태 (방향 · 상쇄 · 수치 안정성) 를 비교한다.
  A  V28_ACTIVITY_PN  부호와 관계없이 P·N 각각에 같은 |H_i·W_ji| 를 곱해 전달   P_prev = (P·|W|)⊙H_prev,     N_prev = (N·|W|)⊙H_prev
  B  V26_PN_GEMM      기존 V26 PN_gemm — 음수 가중치에서 P·N 교환              P_prev = (P·W⁺ + N·W⁻)⊙M,  N_prev = (N·W⁺ + P·W⁻)⊙M
  C  BP_BLAS          기존 V26 BP_blas — 부호 있는 D 한 채널                    D_prev = (D·W)⊙M
  W⁺ = max(W, 0), W⁻ = max(−W, 0), M = (H_prev > 0), H_prev = 순전파 때 저장한 직전 층 ReLU 출력 (≥ 0).
  A 는 간선 흔적 T[k,j,i] = |H_prev[k,i]·W[j,i]| (그 표본에서 실제로 전달된 순전파 기여량의 크기) 를 P 와 N 에 각각 곱해 합한다.
  나누지 않고 (총량 보존 없음) 부호에 따라 교환·차단하지 않으며, 은닉층에서 P − N 을 다시 양·음으로 나누지 않는다.
  전달은 l = 4, 3, 2 에만 (W1 은 갱신만, 픽셀로 보내지 않음). 층마다 l = 4 → 1 순서로 ① 갱신 전 W_l 로 이전 층 신호를 먼저 완성하고
  ② 그 뒤에 W_l += (η_l / b)·(U_lᵀ·H_(l−1)) 를 SciPy BLAS dgemm 으로 Wᵀ 에 제자리 누적한다 (A·B: U = P − N, C: U = D).
  A 와 B 의 차이에는 부호 처리 (교환 대신 |W|) 와 발화량 적용 (마스크 대신 H) 이 모두 들어 있어 한쪽만의 효과로 단정하지 않는다.

[필요] Python 3.9 이상 · NumPy · SciPy · Numba. 어떤 패키지도 자동으로 설치하지 않는다 (없으면 현재 인터프리터용 설치 명령을 안내하고 끝낸다).
[실행] PyCharm 에서 인자 없이 Run → 메뉴 1 (또는 Enter). 그 뒤에는 묻지 않고 데이터 확인 → 수식 검산 → 워밍업 → 속도 측정 →
       세 방식 본 학습 → 검증으로 모델 선택 → 최종 테스트 → 결과 저장·ZIP 까지 진행한다. 0 은 즉시 종료.
[MNIST] 읽기만 한다 (내려받지 않는다). 공식 IDX gzip 네 파일이 모두 있는 첫 폴더를 쓴다:
       .py 옆 mnist_cach\\MNIST\\raw → C:\\Users\\ginok\\PyCharmMiscProject\\mnist_cach\\MNIST\\raw → .py 가 있는 폴더.
       찾지 못하면 확인한 경로와 필요한 파일명을 안내하고 끝낸다. 임의 자료로 대신 학습하지 않는다.
[결과] .py 옆 runs_v28\\run_YYYYMMDD_HHMMSS_ffffff\\ (summary_ko.txt · results.json · history.csv · benchmark.csv · batches.csv ·
       signals.csv · 발산했을 때만 failure_trace.csv · test_predictions.csv · 실행한 .py 사본) 와 그 옆 같은 이름의 ZIP. 기존 결과를 덮어쓰지 않는다.
[진단] 시간 측정 밖에서만: 배치마다 갱신 전 CE · 최대 |logit| · H1~H3 최댓값 · 유한성 (CE·출력·활성·갱신된 W) 을 확인하고,
       시작 전 · 첫 에포크 100 배치마다 · 매 에포크 끝에 검증 세트 앞 256 장으로 갱신 없이 P·N 상태와 BP 대비 수정 방향을 잰다.
       비유한 값이 나오면 그 방식만 멈추고 마지막 100 배치 구간 시작의 W 사본에서 실패 배치까지 다시 계산해 처음 비유한 값이 나온 연산·층을 남긴다.
[검산 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것]
  한 것 (개발 환경: Linux · Python 3.13 · NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1 · 단일 스레드):
  · 문법 검사 (Python 3.9 문법 기준 포함) · 정의되지 않은 이름 검사 · Python 3.11·3.12·3.13 에서 패키지가 없을 때의 안내 (설치하지 않고 종료 코드 2).
  · 요청서 5 절 예제 ①·② 와 첫 배치 ③ 검산은 프로그램이 실행할 때마다 스스로 한다 (아래 합성 자료 실행에서 76/76 통과).
  · 공식 MNIST 와 같은 형식 (IDX gzip · 학습 60,000 · 테스트 10,000) 의 합성 자료 (MNIST 가 아닌 인공 영상) 로 기본 설정 그대로
    (10 에포크 · 속도 측정 300 배치 × 12 라운드) 전체 흐름을 실행했다: 검산 76/76 통과 · B 와 C 의 선택 모델 테스트 예측이 완전히 같음 ·
    결과 파일과 ZIP 생성. 그 자료에서 A 는 에포크 4 까지 검증 정확도 39.04% 로 오른 뒤 에포크 5 · 배치 3,040 에서 갱신 전 CE 22.47 ·
    H3 최댓값 100 으로 급증했고, 그 뒤 H1 활성 비율이 0.7% 로 줄어 검증 정확도 약 6.5% 에 머물렀다 (비유한 값은 없어 10 에포크를 마침).
    이 프로그램의 전달·갱신 함수를 쓰지 않고 NumPy 식으로 따로 짠 A 독립 구현도 같은 분할·순서·초기값에서 에포크 1~6 의 검증 정확도와
    급증 위치 (에포크 5 · 배치 3,040 · CE 22.47) 가 같았다. 합성 자료의 숫자는 실제 MNIST 결과를 뜻하지 않는다.
  · 발산 처리: η 를 95 배·100 배로 키운 사본에서 A 가 속도 측정 라운드와 본 학습에서 비유한 값을 내자 그 방식만 멈추고 (속도 측정은 '불완전'
    라운드로 표시하고 정상 라운드만으로 중앙값), 마지막 구간을 다시 계산해 처음 비유한 연산·층을 찾았으며 원래 실행과 비트 단위로 같았다.
    B 의 W2 에 일부러 NaN 을 넣은 사본에서는 재현이 원래 실행과 다르다고 밝히고, B 의 테스트를 에포크 1 모델의 '중도 중단 결과' 로 표시했다.
  · 변이 시험 24 종 — 일부러 틀리게 고친 사본 (A 에 H 대신 마스크 · H 를 두 번 곱함 · |W| 대신 W⁺ 또는 부호 있는 W · 전달 뒤 P − N 재분해 ·
    |W| 열 정규화 · 갱신 뒤 전달 · /b 누락 · 복사본 갱신 · B 교환 누락 · C 마스크 누락 · 재현 함수가 본 학습과 다름 · 워밍업·속도 측정이 초기 W 를 바꿈 ·
    세 모델 배열 공유 · η 층 뒤바뀜 · D4 부호 반전 · 순전파 ReLU 누락 · 전달 중 W 덮어쓰기 · 본 학습만 다른 전달 함수 · 기준 구현 자체 손상 ·
    마스크 ≥ 0 · U = P · 진단이 W 를 바꿈) 을 모두 프로그램 자체의 검산 (학습 전 검산 · 컴파일 결과 확인 · 본 학습 첫 갱신 검산 · 무결성 검사) 이
    잡아 그 자리에서 멈췄다.
  · 오류 경로: MNIST 없음 (확인한 경로·파일명 안내 · 결과 폴더 안 만듦) · IDX 손상 4 종 (magic · 잘림 · 레이블 10 · 개수) · 메뉴 0 / 잘못된 입력 /
    입력 끝 · 본 학습 중 Ctrl+C (발산 뒤 중단 포함 · 끝낸 범위와 부분 기록 저장 · ZIP 생성).
  하지 못한 것:
  · 실제 MNIST 로 실행하지 않았다 (이 환경에서 내려받지 않았다). 요청서의 첫 배치 참고값 (첫 인덱스 · CE · A 의 H3/H2/H1 합) 과의 일치는
    실제 MNIST 에서만 확인된다.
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

VERSION = "28.0.0"
PROGRAM = "fc_v28_activity_pn_vs_v26_bp"
MATS = ("W1", "W2", "W3", "W4")               # W1 [128,784] · W2 [64,128] · W3 [32,64] · W4 [10,32]
METHODS = ("A", "B", "C")
NAMES = {"A": "V28_ACTIVITY_PN", "B": "V26_PN_GEMM", "C": "BP_BLAS"}
RULES = {"A": "P_prev = (P·|W|)⊙H_prev, N_prev = (N·|W|)⊙H_prev — 부호와 관계없이 P·N 각각에 간선 흔적 |H_i·W_ji| 를 곱해 전달 (교환·차단·나눗셈 없음, 부록 pn_activity)",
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
FIRST_IDX_REF = (12157, 5407, 29337, 58992, 2150)
FIRST_BATCH_REF = (("ce", "갱신 전 평균 CE", 2.30258028901294),
                   ("A_P3", "A 의 H3 sum(P)", 0.0533834834831), ("A_N3", "A 의 H3 sum(N)", 0.0584015816893),
                   ("A_U3", "A 의 H3 sum(|P−N|)", 0.0385175714118),
                   ("A_P2", "A 의 H2 sum(P)", 0.0561850589550), ("A_N2", "A 의 H2 sum(N)", 0.0636149428771),
                   ("A_U2", "A 의 H2 sum(|P−N|)", 0.0156166552251),
                   ("A_P1", "A 의 H1 sum(P)", 0.1126696599371), ("A_N1", "A 의 H1 sum(N)", 0.1303536588809),
                   ("A_U1", "A 의 H1 sum(|P−N|)", 0.0313553006276))
# 진단 (요청서 7 절) — 모두 시간 측정 밖 · 가중치·순서·학습률·모델 선택에 영향 없음
DIAG_EVERY = 100                              # 첫 에포크에서 고정 검증 표본 진단 간격 (배치)
SNAP_EVERY = 100                              # 발산 재현용 W 사본을 남기는 구간 (배치) — 재현은 구간 시작에서 실패 배치까지 최대 이만큼
DIAG_EXPLODE, DIAG_SMALL = 10.0, 0.1          # 신호 상태 판정의 읽기 기준 (같은 W·같은 입력의 BP 교정량 대비 비율) — 합격 기준이 아니다
# 한 배치당 논리적 밀집 행렬곱 횟수 (요청서 6 절) — 이 횟수로 실행 시간이나 실제 연산량을 추정하지 않는다
MATMUL_COUNTS = {"A": {"forward": 4, "update": 4, "transfer": 6, "total": 14},
                 "B": {"forward": 4, "update": 4, "transfer": 12, "total": 20},
                 "C": {"forward": 4, "update": 4, "transfer": 3, "total": 11}}


# ======================================================================
# 공통 도구
# ======================================================================
class V28Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류."""


class DataError(V28Error):
    """MNIST 파일을 찾지 못했거나 형식이 맞지 않는다."""


class CheckFailed(V28Error):
    """검산·무결성 실패 — 실패 항목을 저장하고 학습하지 않거나 (학습 중이면) 멈춘다. status 는 결과에 남길 상태 문구."""

    def __init__(self, msg: str, status: str = "미완료 — 학습 전 검산 실패 (본 학습 안 함)") -> None:
        super().__init__(msg)
        self.status = status


class NonFinite(V28Error):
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
        raise V28Error("Numba 가 없어 relu_mask 를 쓸 수 없다")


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


def pn_activity(w: np.ndarray, h: np.ndarray, p: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A (V28 활동량 기반 P·N): P_prev = (P·|W|)⊙H_prev, N_prev = (N·|W|)⊙H_prev.
    간선 흔적 T[k,j,i] = |H_prev[k,i]·W[j,i]| 를 3 차원으로 만들지 않고 H_prev ≥ 0 (ReLU 출력) 을 이용해 계산한다.
    np.abs(w) 임시 배열 하나를 두 행렬곱이 함께 쓰고 결과에 H_prev 를 제자리로 한 번 곱한다 (W·H_prev 원본 보존 · 나눗셈 없음)."""
    # This model uses nonnegative ReLU activations h.
    mag = np.abs(w)
    pp = p @ mag
    nn = n @ mag
    pp *= h
    nn *= h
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
    ① l > 1 이면 갱신 전 W_l 로 P_prev·N_prev 를 먼저 완성 (transfer = A 는 pn_activity, B 는 pn_four)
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
    pn_backward(ws, hs, d, pn_activity)


def backward_B(ws: Sequence[np.ndarray], hs: Sequence[np.ndarray], d: np.ndarray) -> None:
    pn_backward(ws, hs, d, pn_four)


def backward_C(ws: Sequence[np.ndarray], hs: Sequence[np.ndarray], d: np.ndarray) -> None:
    bp_blas(ws, hs, d)


BACKWARD: dict[str, Callable[..., None]] = {"A": backward_A, "B": backward_B, "C": backward_C}
TRANSFER: dict[str, Callable[..., tuple[np.ndarray, np.ndarray]]] = {"A": pn_activity, "B": pn_four}


def train_step(ws: Sequence[np.ndarray], x: np.ndarray, y: np.ndarray, backward: Callable[..., None]
               ) -> tuple[float, int, int, list[np.ndarray], np.ndarray]:
    """배치 입력을 준비한 뒤 t0 → 순전파·손실·D4 → t1 → (P4·N4 분리·|W| 또는 부호 분해·H_prev 곱 또는 마스크·임시 버퍼·P − N·실제 갱신 포함)
    W1 갱신 직후 t2. 반환: (평균 CE, t1 − t0, t2 − t1, 이 배치 순전파의 H0~H3, logits) — 통계는 t2 뒤 (시간 측정 밖) 에서만 계산한다."""
    clock = time.perf_counter_ns
    t0 = clock()
    hs, logits = fwd(ws, x)
    ce, d4 = loss(logits, y)
    t1 = clock()
    backward(ws, hs, d4)
    t2 = clock()
    return float(ce), t1 - t0, t2 - t1, hs, logits


def observe(ce: float, hs: Sequence[np.ndarray], logits: np.ndarray, ws: Sequence[np.ndarray]
            ) -> tuple[float, list[float], tuple[str, str] | None]:
    """시간 측정 밖 (t2 뒤) 의 가벼운 기록: 최대 |logit| · H1~H3 최댓값. 그리고 계산 순서
    (H1 → H2 → H3 → 출력 → CE → 갱신된 W4 → W3 → W2 → W1) 대로 처음 비유한 값이 보이는 곳 (없으면 None)."""
    hmax = [float(hs[l].max()) for l in (1, 2, 3)]
    lmax = float(np.max(np.abs(logits)))
    for l in (1, 2, 3):
        if not math.isfinite(hmax[l - 1]):
            return lmax, hmax, (f"H{l}", f"순전파 H{l} 에 유한하지 않은 값 (최댓값 {hmax[l - 1]})")
    if not math.isfinite(lmax):
        return lmax, hmax, ("출력", f"출력 logits 에 유한하지 않은 값 (최대 |logit| {lmax})")
    if not math.isfinite(ce):
        return lmax, hmax, ("CE", f"갱신 전 평균 CE 가 유한하지 않다 ({ce})")
    for l in (3, 2, 1, 0):
        if not np.isfinite(ws[l]).all():
            return lmax, hmax, (f"{MATS[l]} 갱신", f"갱신된 {MATS[l]} 에 유한하지 않은 값")
    return lmax, hmax, None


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


def judge(n_act: int, r_tot: float | None, r_net: float | None, finite: bool) -> str:
    """신호 상태 읽기 (합격 기준 아님): 같은 W·같은 입력에서 정확한 BP 교정량 |D| 평균을 기준으로
    r_tot = mean(P+N)/mean|D_BP|, r_net = mean|P−N|/mean|D_BP|.
    폭발: r_net ≥ DIAG_EXPLODE · P·N 자체 작음: r_tot ≤ DIAG_SMALL · P·N 있으나 상쇄: r_tot > DIAG_SMALL 이고 r_net ≤ DIAG_SMALL · 그 밖은 정상 범위."""
    if not finite:
        return "비유한 (진단 수치 넘침)"
    if n_act == 0:
        return "활성 뉴런 없음"
    if r_tot is None or r_net is None:
        return "판정 불가 (BP 교정량 0)"
    if r_net >= DIAG_EXPLODE:
        return "폭발"
    if r_tot <= DIAG_SMALL:
        return "P·N 자체 작음"
    if r_net <= DIAG_SMALL:
        return "P·N 있으나 상쇄"
    return "정상 범위"


def diag_point(ws: Sequence[np.ndarray], x: np.ndarray, y: np.ndarray, m: str) -> dict[str, Any]:
    """고정 검증 표본 진단 (갱신 없음 · 가중치는 읽기만 한다 · 시간 측정 밖).
    공통: 정확도 · CE · 가장 많이 예측한 숫자와 비율 · 각 층 최대 |W| · 최대 H · 활성 비율 · 최대 |logit|.
    A·B: 같은 표본의 D4 → P4·N4 를 학습과 같은 전달 함수로 H3·H2·H1 까지 보내 층별 mean(P) · mean(N) · mean(P+N) · mean|P−N| ·
    활성 칸 중 P = N = 0 비율 · 상쇄율 1 − Σ|P−N|/Σ(P+N) 을 재고, 같은 W·같은 입력의 정확한 BP (D_prev = (D·W)⊙M) 와
    W_l 수정량 U_lᵀ·H_(l−1) 대 D_lᵀ·H_(l−1) 의 코사인·크기 비율을 잰다 (η/b 는 양쪽에 같아 생략). 분모가 0 이면 결측 (None)."""
    hs, logits = fwd(ws, x)
    ce, d4 = loss(logits, y)
    pred = logits.argmax(axis=1)
    cnt = np.bincount(pred, minlength=10)
    top = int(cnt.argmax())
    point = {"accuracy": float(np.mean(pred == y)), "ce": float(ce), "top_digit": top, "top_fraction": float(cnt[top]) / len(y),
             "pred_counts": [int(v) for v in cnt], "max_abs_logit": float(np.max(np.abs(logits))),
             "max_abs_W": [float(np.max(np.abs(w))) for w in ws], "max_H": [float(hs[l].max()) for l in (1, 2, 3)],
             "active_fraction": [float(np.count_nonzero(hs[l] > 0.)) / hs[l].size for l in (1, 2, 3)]}
    bad = [k for k in ("ce", "max_abs_logit") if not math.isfinite(point[k])]
    bad += [f"max_H{l}" for l, v in zip((1, 2, 3), point["max_H"]) if not math.isfinite(v)]
    layers: dict[int, dict[str, Any]] = {}
    if m in TRANSFER:
        transfer = TRANSFER[m]
        p = np.maximum(d4, 0.)
        n = np.maximum(-d4, 0.)
        d = d4
        for l in (3, 2, 1):
            w, h = ws[l], hs[l]
            pp, nn = transfer(w, h, p, n)                                   # 학습과 같은 전달 (가중치 원본 보존)
            dp = bp_transfer(w, h, d)                                       # 같은 W·같은 입력의 정확한 BP
            act = h > 0.
            n_act = int(np.count_nonzero(act))
            zero = int(np.count_nonzero(act & (pp == 0.) & (nn == 0.)))
            tot = pp + nn
            net = np.abs(pp - nn)
            s_tot, s_net = float(tot.sum()), float(net.sum())
            mean_tot, mean_net = float(tot.mean()), float(net.mean())
            mean_d = float(np.abs(dp).mean())
            fin = all(math.isfinite(v) for v in (s_tot, s_net, mean_d))
            canc = (1.0 - s_net / s_tot) if (fin and s_tot > 0.0) else None
            r_tot = (mean_tot / mean_d) if (fin and mean_d > 0.0) else None
            r_net = (mean_net / mean_d) if (fin and mean_d > 0.0) else None
            cos, ratio, cnote = cos_ratio((pp - nn).T @ hs[l - 1], dp.T @ hs[l - 1])
            if not fin or cnote == "비유한":
                bad.append(f"H{l}/W{l}")
            layers[l] = {"layer": f"H{l}", "update": MATS[l - 1], "units": DIMS[l], "active_cells": n_act, "active_fraction": n_act / act.size,
                         "mean_P": float(pp.mean()), "mean_N": float(nn.mean()), "mean_PpN": mean_tot, "mean_abs_PmN": mean_net,
                         "zero_PN_active_cells": zero, "zero_PN_fraction_of_active": (zero / n_act) if n_act else None,
                         "cancellation": canc, "mean_abs_D_bp": mean_d, "r_tot": r_tot, "r_net": r_net,
                         "update_cos_vs_bp": cos, "update_norm_ratio_vs_bp": ratio, "update_note": cnote,
                         "state": judge(n_act, r_tot, r_net, fin and cnote != "비유한")}
            p, n, d = pp, nn, dp
    return {"point": point, "layers": layers, "nonfinite": bad}


def _op_stats(op: str, layer: str, a: Any) -> dict[str, Any]:
    """재현 기록 한 줄: 모양 · 유한성 (NaN·Inf 개수) · 유한한 원소의 최대 |값| · 평균 |값| · 평균 · 합."""
    a = np.asarray(a, dtype=np.float64)
    fin = np.isfinite(a)
    n_fin = int(np.count_nonzero(fin))
    n_nan = int(np.count_nonzero(np.isnan(a)))
    good = a if n_fin == a.size else a[fin]
    rec = {"op": op, "layer": layer, "shape": "×".join(str(v) for v in a.shape) or "스칼라", "finite": n_fin == a.size,
           "n_nan": n_nan, "n_inf": int(a.size - n_fin - n_nan),
           "max_abs": float(np.max(np.abs(good))) if good.size else None, "mean_abs": float(np.mean(np.abs(good))) if good.size else None,
           "mean": float(np.mean(good)) if good.size else None, "sum": float(np.sum(good)) if good.size else None}
    return rec


def traced_step(ws: Sequence[np.ndarray], x: np.ndarray, y: np.ndarray, m: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """발산 재현용 한 배치 (시간 측정 밖): 본 학습 한 단계와 같은 함수 (fwd 의 행렬곱·ReLU · loss · 전달 함수 · update) 를 같은 순서로 부르며
    연산마다 크기와 유한성을 기록한다. ws 는 제자리로 갱신된다 (재현용 사본에만 쓴다). 학습 전 검산에서 본 학습 한 단계와 비트 단위로 같은지 확인한다."""
    ops: list[dict[str, Any]] = []
    h = [x]
    for l, w in enumerate(ws[:3], start=1):
        z = h[-1] @ w.T
        ops.append(_op_stats(f"Z{l} = H{l - 1}·W{l}ᵀ", f"H{l}", z))
        hl = np.maximum(z, 0.)
        ops.append(_op_stats(f"H{l} = max(Z{l}, 0)", f"H{l}", hl))
        h.append(hl)
    logits = h[-1] @ ws[3].T
    ops.append(_op_stats("logits = H3·W4ᵀ", "출력", logits))
    ce, d4 = loss(logits, y)
    ops.append(_op_stats("CE (갱신 전 평균)", "출력", ce))
    ops.append(_op_stats("D4 = onehot − prob", "출력", d4))
    vals = {"ce": float(ce), "max_abs_logit": float(np.max(np.abs(logits))), "max_H": [float(h[l].max()) for l in (1, 2, 3)]}
    if m == "C":
        d = d4
        for l in (3, 2, 1, 0):
            w, hh = ws[l], h[l]
            if l:
                prev = bp_transfer(w, hh, d)
                ops.append(_op_stats(f"D_prev = (D·W{l + 1})⊙M", f"H{l}", prev))
            update(w, hh, d, ETA[l])
            ops.append(_op_stats(f"W{l + 1} 갱신 (U = D)", MATS[l], w))
            if l:
                d = prev
    else:
        transfer = TRANSFER[m]
        p = np.maximum(d4, 0.)
        n = np.maximum(-d4, 0.)
        ops.append(_op_stats("P4 = max(D4, 0)", "출력", p))
        ops.append(_op_stats("N4 = max(−D4, 0)", "출력", n))
        for l in (3, 2, 1, 0):
            w, hh = ws[l], h[l]
            if l:
                pp, nn = transfer(w, hh, p, n)
                ops.append(_op_stats(f"P_prev (W{l + 1} → H{l})", f"H{l}", pp))
                ops.append(_op_stats(f"N_prev (W{l + 1} → H{l})", f"H{l}", nn))
            np.subtract(p, n, out=p)
            ops.append(_op_stats(f"U{l + 1} = P − N", "출력" if l == 3 else f"H{l + 1}", p))
            update(w, hh, p, ETA[l])
            ops.append(_op_stats(f"W{l + 1} 갱신", MATS[l], w))
            if l:
                p, n = pp, nn
    return ops, vals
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


def _ref_trace(W: list, Hk: list) -> list[list[float]]:
    """한 표본의 간선 흔적 T[j][i] = abs(H_prev[i]·W[j][i]) (검산 전용 · 순수 Python)."""
    return [[abs(Hk[i] * Wj[i]) for i in range(len(Wj))] for Wj in W]


def _ref_activity(W: list, Hp: list, P: list, N: list) -> tuple[list, list]:
    """A 의 간선별 기준 전달 (검산 전용 · 순수 Python — BLAS·Numba·행렬곱 없음):
    간선마다 T[k,j,i] = abs(H_prev[k,i]·W[j,i]) 를 직접 계산해 P_prev[k,i] += P[k,j]·T, N_prev[k,i] += N[k,j]·T 를 따로 누적한다."""
    b, J, I = len(Hp), len(W), len(W[0])
    Pp = [[0.0] * I for _ in range(b)]
    Np = [[0.0] * I for _ in range(b)]
    for k in range(b):
        Hk, Pk, Nk, Ppk, Npk = Hp[k], P[k], N[k], Pp[k], Np[k]
        for j in range(J):
            pj, nj, Wj = Pk[j], Nk[j], W[j]
            for i in range(I):
                t = abs(Hk[i] * Wj[i])
                Ppk[i] += pj * t
                Npk[i] += nj * t
    return Pp, Np


def example_checks() -> list[dict[str, Any]]:
    """요청서 5 절 ①·② (모두 2 차원 float64, 학습과 같은 전달 함수). A 의 기대값은 요청서 값, B·C 는 수식으로 직접 계산한 추가 확인."""
    out: list[dict[str, Any]] = []
    G1, G2 = "예제 ① 한 출력 → 여러 간선", "예제 ② 여러 출력 → 같은 뉴런 · 완전 상쇄"
    # ① P=[[10]], N=[[7]], W=[[0.5,-0.5,0.3,-0.2]], H_prev=[[0.8,0.6,0.2,0]]
    P = np.array([[10.]], dtype=np.float64)
    N = np.array([[7.]], dtype=np.float64)
    W = np.array([[0.5, -0.5, 0.3, -0.2]], dtype=np.float64)
    H = np.array([[0.8, 0.6, 0.2, 0.]], dtype=np.float64)
    out.append(compare("ex1.T", G1, "A", "간선", "간선 흔적 T 의 해당 행 = abs(H_prev·W) (간선별 직접 계산)",
                       _ref_trace(W.tolist(), H[0].tolist()), [[0.40, 0.30, 0.06, 0.]], small=True))
    before = (W.copy(), P.copy(), N.copy(), H.copy())
    pp, nn = pn_activity(W, H, P, N)
    out.append(compare("ex1.A.P_prev", G1, "A", "이전 층", "P_prev (요청서 기대값)", pp, [[4.0, 3.0, 0.6, 0.]], small=True))
    out.append(compare("ex1.A.N_prev", G1, "A", "이전 층", "N_prev (요청서 기대값)", nn, [[2.8, 2.1, 0.42, 0.]], small=True))
    rp, rn = _ref_activity(W.tolist(), H.tolist(), P.tolist(), N.tolist())
    out.append(compare("ex1.A.edge", G1, "A", "이전 층", "빠른 구현 [P_prev | N_prev] = 간선별 기준 구현", np.hstack([pp, nn]), np.hstack([rp, rn]), small=True))
    kept = all(np.array_equal(x, z) for x, z in zip((W, P, N, H), before))
    out.append(flag("ex1.A.arrays", G1, "A", "이전 층", "W·P·N·H_prev 원본 보존 · P_prev·N_prev 는 별도 배열 (메모리 공유 없음)",
                    kept and _no_sharing((pp, nn), (W, P, N, H)), f"원본 보존 {kept} · 공유 없음 {_no_sharing((pp, nn), (W, P, N, H))}"))
    pb, nb = pn_four(W, H, P, N)
    out.append(compare("ex1.B.P_prev", G1, "B", "이전 층", "P_prev (추가: 수식으로 계산한 기대값)", pb, [[5., 3.5, 3., 0.]], small=True))
    out.append(compare("ex1.B.N_prev", G1, "B", "이전 층", "N_prev (추가: 수식으로 계산한 기대값)", nb, [[3.5, 5., 2.1, 0.]], small=True))
    D = P - N
    dp = bp_transfer(W, H, D)
    out.append(compare("ex1.C.D_prev", G1, "C", "이전 층", "D_prev (추가: 수식으로 계산한 기대값)", dp, [[1.5, -1.5, 0.9, 0.]], small=True))
    kept = all(np.array_equal(x, z) for x, z in zip((W, P, N, H), before))
    out.append(flag("ex1.BC.arrays", G1, "B·C", "이전 층", "B·C 전달 뒤에도 W·P·N·H_prev 원본 보존 · 결과는 별도 배열",
                    kept and _no_sharing((pb, nb), (W, P, N, H)) and _no_sharing((dp,), (W, H, D)), f"원본 보존 {kept}"))
    # ② P=[[0.5,0]], N=[[0,0.5]], W=[[2,-3,5,0,2],[-4,1,-2,0,-2]], H_prev=[[0.5,2,0,1,1]]
    P = np.array([[0.5, 0.]], dtype=np.float64)
    N = np.array([[0., 0.5]], dtype=np.float64)
    W = np.array([[2., -3., 5., 0., 2.], [-4., 1., -2., 0., -2.]], dtype=np.float64)
    H = np.array([[0.5, 2., 0., 1., 1.]], dtype=np.float64)
    before = (W.copy(), P.copy(), N.copy(), H.copy())
    pp, nn = pn_activity(W, H, P, N)
    out.append(compare("ex2.A.P_prev", G2, "A", "이전 층", "P_prev (요청서 기대값)", pp, [[0.5, 3., 0., 0., 1.]], small=True))
    out.append(compare("ex2.A.N_prev", G2, "A", "이전 층", "N_prev (요청서 기대값)", nn, [[1., 1., 0., 0., 1.]], small=True))
    rp, rn = _ref_activity(W.tolist(), H.tolist(), P.tolist(), N.tolist())
    out.append(compare("ex2.A.edge", G2, "A", "이전 층", "빠른 구현 [P_prev | N_prev] = 간선별 기준 구현", np.hstack([pp, nn]), np.hstack([rp, rn]), small=True))
    last_ok = abs(float(pp[0, 4]) - 1.0) <= TOL and abs(float(nn[0, 4]) - 1.0) <= TOL
    out.append(flag("ex2.A.no_early_cancel", G2, "A", "마지막 열", "마지막 열 P_prev = N_prev = 1 (순교정량 0 이어도 두 채널을 지우지 않음)", last_ok,
                    f"실제 P_prev {float(pp[0, 4])!r} · N_prev {float(nn[0, 4])!r}"))
    out.append(compare("ex2.A.net", G2, "A", "이전 층", "순교정량 P_prev − N_prev = ((P − N)·|W|)⊙H_prev = [[−0.5, 2, 0, 0, 0]]",
                       pp - nn, [[-0.5, 2., 0., 0., 0.]], small=True))
    kept = all(np.array_equal(x, z) for x, z in zip((W, P, N, H), before))
    out.append(flag("ex2.A.arrays", G2, "A", "이전 층", "W·P·N·H_prev 원본 보존 · P_prev·N_prev 는 별도 배열 (메모리 공유 없음)",
                    kept and _no_sharing((pp, nn), (W, P, N, H)), f"원본 보존 {kept} · 공유 없음 {_no_sharing((pp, nn), (W, P, N, H))}"))
    flips = []
    for j in range(W.shape[0]):
        for i in range(W.shape[1]):
            w2 = W.copy()
            w2[j, i] = -w2[j, i]
            fp, fn = pn_activity(w2, H, P, N)
            flips.append(max(max_abs(fp, pp), max_abs(fn, nn)))
    fp, fn = pn_activity(-W, H, P, N)
    flips.append(max(max_abs(fp, pp), max_abs(fn, nn)))
    rec = flag("ex2.A.sign_flip", G2, "A", "W 부호", f"W 의 원소 {W.size} 개를 하나씩 (그리고 전체를) 부호 반전해도 P_prev·N_prev 가 그대로",
               max(flips) <= TOL, f"{len(flips)} 경우의 최대 차 {fmt_g(max(flips))} (허용 {TOL:g})")
    rec.update(max_abs_diff=max(flips), tol=TOL)
    out.append(rec)
    dp2, dn2 = pn_activity(W, 2.0 * H, P, N)
    out.append(compare("ex2.A.double_H", G2, "A", "H_prev", "H_prev 를 두 배로 하면 [P_prev | N_prev] 도 두 배", np.hstack([dp2, dn2]), 2.0 * np.hstack([pp, nn]), small=True))
    pb, nb = pn_four(W, H, P, N)
    out.append(compare("ex2.B.P_prev", G2, "B", "이전 층", "P_prev (추가: 수식으로 계산한 기대값)", pb, [[3., 0., 0., 0., 2.]], small=True))
    out.append(compare("ex2.B.N_prev", G2, "B", "이전 층", "N_prev (추가: 수식으로 계산한 기대값)", nb, [[0., 2., 0., 0., 0.]], small=True))
    out.append(compare("ex2.C.D_prev", G2, "C", "이전 층", "D_prev (추가: 수식으로 계산한 기대값)", bp_transfer(W, H, P - N), [[3., -2., 0., 0., 2.]], small=True))
    return out


def activity_reference(W0: Sequence[np.ndarray], hs: Sequence[np.ndarray], d4: np.ndarray) -> dict[str, Any]:
    """A 의 독립 기준 구현 (검산 전용 · 본 학습에 쓰지 않음): 순수 Python 간선별 반복문 — BLAS·Numba·행렬곱을 쓰지 않는다.
    층마다 원본 W 로 간선 흔적 abs(H_prev·W) 를 곱해 P·N 을 따로 전달한 뒤, 같은 원본 W 에서 간선마다 g = Σ_k (P − N)[k, j]·H[k, i] 를 합해
    W + (η/b)·g 로 갱신한다. 순서 검사용으로 '갱신 뒤 W 로 전달했다면' 의 신호도 함께 만든다."""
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
            Pp, Np = _ref_activity(W, Hp, P, N)
            sig[l] = (np.array(Pp, dtype=np.float64), np.array(Np, dtype=np.float64))
            Pw, Nw = _ref_activity(Wn, Hp, P, N)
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
    """③ 실제 MNIST 첫 배치: 같은 초기 W·입력으로 세 방식을 한 단계씩 (복사본). A 는 간선별 기준 구현, B·C 는 서로 대조.
    A 의 은닉층 갱신이 BP 와 같아야 한다는 검사는 넣지 않는다 (요청서 5 절 ③)."""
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
    ref = activity_reference(W0, hs, d4)
    ref_s = time.perf_counter() - t0
    for l in (3, 2, 1):
        out.append(compare(f"fb.A.P{l}", G, "A", f"H{l}", f"P{l} = 간선별 기준 구현 (abs(H_prev·W) 직접 계산)", caps["A"][l][0], ref["sig"][l][0]))
        out.append(compare(f"fb.A.N{l}", G, "A", f"H{l}", f"N{l} = 간선별 기준 구현 (abs(H_prev·W) 직접 계산)", caps["A"][l][1], ref["sig"][l][1]))
    for l in (3, 2, 1, 0):
        out.append(compare(f"fb.A.{MATS[l]}", G, "A", MATS[l], f"갱신된 {MATS[l]} = 간선별 기준 구현", mains["A"][l], ref["W"][l]))
    p_up, n_up = np.maximum(d4, 0.), np.maximum(-d4, 0.)
    for l in (3, 2, 1):                                                     # 순교정량 항등식 (실제 전달은 두 채널 — 위에서 채널별로 따로 확인)
        net = (p_up - n_up) @ np.abs(W0[l]) * hs[l]
        out.append(compare(f"fb.A.net{l}", G, "A", f"H{l}", f"순교정량 P{l} − N{l} = ((P − N)·|W{l + 1}|)⊙H{l}", caps["A"][l][0] - caps["A"][l][1], net))
        p_up, n_up = caps["A"][l]
    order_info = {}
    for l in (3, 2, 1):
        right = max(max_abs(caps["A"][l][0], ref["sig"][l][0]), max_abs(caps["A"][l][1], ref["sig"][l][1]))
        wrong = max(max_abs(caps["A"][l][0], ref["wrong"][l][0]), max_abs(caps["A"][l][1], ref["wrong"][l][1]))
        order_info[f"H{l}"] = {"vs_original_W": right, "vs_updated_W": wrong}
        ok = right <= TOL and wrong > 0.0 and wrong > 1000.0 * right
        rec = flag(f"fb.A.order{l}", G, "A", f"W{l + 1}→H{l}", f"전달 순서: 갱신 전 원본 W{l + 1} 로 전파한 뒤 갱신", ok,
                   f"원본 W 기준 최대 차 {fmt_g(right)} · 갱신 후 W 로 전파했다면 최대 차 {fmt_g(wrong)} "
                   f"(통과: 앞의 값 ≤ {TOL:g} 이고 뒤의 값이 앞의 값의 1000 배 초과)", warn=right <= TOL)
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
    lmax, hmax, cause = observe(float(ce), hs, logits, W0)
    for m in METHODS:                                                       # 발산 재현 함수가 본 학습 한 단계와 같은 계산인지 (비트 단위)
        wt = clone(W0)
        ops, vals = traced_step(wt, xb, yb, m)
        same_w = all(np.array_equal(a, b) for a, b in zip(wt, mains[m]))
        same_v = vals["ce"] == float(ce) and vals["max_abs_logit"] == lmax and vals["max_H"] == hmax
        all_fin = all(o["finite"] for o in ops) and cause is None
        out.append(flag(f"fb.trace.{m}", G, m, "W1~W4", "발산 재현용 계산 (연산별 기록) = 본 학습 한 단계 (갱신된 W·CE·최대 |logit|·H 최댓값 비트 단위로 같음)",
                        same_w and same_v and all_fin, f"W 같음 {same_w} · 기록값 같음 {same_v} · 모든 연산 유한 {all_fin} · 기록 연산 {len(ops)} 개"))
    sums = {"ce": float(ce)}
    for l in (3, 2, 1):
        pa, na = caps["A"][l]
        sums[f"A_P{l}"] = float(pa.sum())
        sums[f"A_N{l}"] = float(na.sum())
        sums[f"A_U{l}"] = float(np.abs(pa - na).sum())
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
    first5 = [int(v) for v in idx[:5]]
    idx_ref = {"reference": list(FIRST_IDX_REF), "computed": first5,
               "status": ("일치" if first5 == list(FIRST_IDX_REF) else "불일치 (경고)") if standard else "적용 안 됨"}
    signals = {}
    for m in ("A", "B"):
        for l in (3, 2, 1):
            signals[f"{m}.H{l}"] = {"P_sum": float(caps[m][l][0].sum()), "N_sum": float(caps[m][l][1].sum()),
                                    "PmN_abs_sum": float(np.abs(caps[m][l][0] - caps[m][l][1]).sum()),
                                    "PmN_sum": float((caps[m][l][0] - caps[m][l][1]).sum())}
    for l in (3, 2, 1):
        signals[f"C.H{l}"] = {"D_sum": float(caps["C"][l].sum()), "D_abs_sum": float(np.abs(caps["C"][l]).sum())}
    record = {"batch_indices_first5": first5, "first_index_reference": idx_ref, "batch_n": int(len(idx)), "ce": float(ce),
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
        self.diag: list[dict[str, Any]] = []                                # 고정 검증 표본 진단 (시작 전 · 첫 에포크 100 배치마다 · 에포크 끝)
        self.batch_logs: list[dict[str, Any]] = []                          # 배치별 가벼운 기록 (시간 측정 밖 · 끝에 batches.csv 로 묶어 씀)
        self.trace_rows: list[list[Any]] = []                               # 발산 재현 기록 (failure_trace.csv)
        self.cum_batches: dict[str, int] = {m: 0 for m in METHODS}
        self.diag_calls = 0
        self.replay_checks: list[bool] = []
        self.best: dict[str, dict[str, Any] | None] = {m: None for m in METHODS}
        self.failures: dict[str, dict[str, Any] | None] = {m: None for m in METHODS}
        self.test: dict[str, Any] | None = None
        self.env: dict[str, Any] = {}
        self.times = {"compile_s": 0.0, "checks_s": 0.0, "warmup_s": 0.0, "bench_s": 0.0, "train_loop_wall_s": 0.0, "val_eval_s": 0.0,
                      "diag_s": 0.0, "replay_s": 0.0, "test_eval_s": 0.0, "save_s": 0.0}
        self.epochs_done = 0
        self.elapsed_s = 0.0
        self.saved_ok = False
        root = script_dir() / "runs_v28"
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
        ir = fb["first_index_reference"]
        say(f"  첫 배치: 인덱스 앞 5 개 {fb['batch_indices_first5']} (요청서 {ir['reference']} → {ir['status']}) · 정답 {fb['correct']}/{fb['batch_n']}")
        for r in fb["references"]:
            say(f"  참고값 {r['name']}: 요청서 {r['reference']:.15g} · 계산 {r['computed']:.15g} · 차 {fmt_g(r['abs_diff'])} → {r['status']}")
        if not fb["reference_applicable"]:
            say(f"    ({self.data['standard_reason']})")
        mx = {k: max((c.get("max_abs_diff") or 0.0) for c in fbc if c["id"].startswith(k)) for k in ("fb.A.P", "fb.A.N", "fb.A.W", "fb.A.net")}
        say(f"  A 대 간선별 기준 구현 최대 차: P {fmt_g(mx['fb.A.P'])} · N {fmt_g(mx['fb.A.N'])} · 갱신된 W {fmt_g(mx['fb.A.W'])} · 순교정량 항등식 {fmt_g(mx['fb.A.net'])}")
        oc = fb["order_check"]
        say("  A 전달 순서 (원본 W 기준 차 / 갱신 후 W 로 전파했다면의 차): " + " · ".join(f"{k} {fmt_g(v['vs_original_W'])} / {fmt_g(v['vs_updated_W'])}" for k, v in oc.items()))
        bc = [c for c in fbc if c["id"].startswith("fb.BC.")]
        say(f"  B·C 최대 차: P−N 대 D {fmt_g(max(c['max_abs_diff'] for c in bc if 'PmN' in c['id']))} · 갱신된 W {fmt_g(max(c['max_abs_diff'] for c in bc if 'PmN' not in c['id']))}"
            f" · W4 세 방식 " + ("비트 단위로 같음" if all(c["detail"] == "비트 단위로 같음" for c in fbc if c["id"].startswith("fb.W4.")) else "허용 오차 안"))
        tr = [c for c in fbc if c["id"].startswith("fb.trace.")]
        say(f"  발산 재현용 계산 = 본 학습 한 단계 (비트 단위): " + " · ".join(f"{c['condition']} {'예' if c['status'] == '통과' else '아니오'}" for c in tr))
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
                ce, _, _, hs, logits = train_step(ws, xb, yb, BACKWARD[m])
                _, _, cause = observe(ce, hs, logits, ws)
                if cause is not None:
                    nonfinite[m] = {"batch": bi + 1, "where": cause[0], "cause": cause[1]}
                    break
        kept = sha256_array(*self.W0) == self.W0_hash
        self.checks["integrity"].append(flag("int.W0_after_warmup", "무결성", "공통", "-", "워밍업 뒤 초기 W 해시 그대로 (복제본 사용)", kept, ""))
        self.times["warmup_s"] = time.perf_counter() - t0
        self.warmup = {"batches_per_method": min(WARMUP_BATCHES, len(self.bench_batches)), "methods": list(METHODS), "seconds": self.times["warmup_s"],
                       "nonfinite_at": nonfinite}
        say(f"\n[워밍업] 세 방식 각 {self.warmup['batches_per_method']} 배치 (첫 에포크 앞부분 · 복제본) · {self.times['warmup_s']:.2f}초"
            + (f" · 비유한 값: {nonfinite}" if nonfinite else ""))
        if not kept:
            raise CheckFailed("워밍업 뒤 초기 W 해시가 바뀌었다 — 학습을 시작하지 않는다.", "미완료 — 무결성 검사 실패 (본 학습 안 함)")

    def _bench(self) -> None:
        """매 라운드 각 방식은 초기 W 복제본에서 첫 에포크의 같은 BENCH_BATCHES 배치를 연속 갱신한다 (가중치는 폐기).
        배치마다 시간 측정 밖에서 유한성을 확인하고, 비유한 값이 나오면 그 방식의 그 라운드를 멈추고 불완전으로 표시한다."""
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
                    ce, f, bk, hs, logits = train_step(ws, xb, yb, bw)
                    f_ns.append(f)
                    b_ns.append(bk)
                    _, _, cause = observe(ce, hs, logits, ws)                # 시간 측정 밖
                    if cause is not None:
                        bad = {"batch": bi + 1, "where": cause[0], "cause": cause[1]}
                        break
                done = len(f_ns)
                for bi in range(done):
                    self.bench_raw.append([r + 1, seq, pos + 1, m, NAMES[m], bi + 1, f_ns[bi], b_ns[bi], f_ns[bi] + b_ns[bi],
                                           "정상" if bad is None or bi + 1 < done else "비유한 (라운드 중단)"])
                fwd_ms = sum(f_ns) / 1e6 / done
                back_ms = sum(b_ns) / 1e6 / done
                rr["methods"][m] = {"position": pos + 1, "complete": bad is None, "batches_done": done,
                                    "pure_ms_per_batch": fwd_ms + back_ms, "backward_ms_per_batch": back_ms, "forward_ms_per_batch": fwd_ms,
                                    "pure_ns_total": sum(f_ns) + sum(b_ns), "backward_ns_total": sum(b_ns), "forward_ns_total": sum(f_ns),
                                    "nonfinite": bad, "final_weights_sha256": sha256_array(*ws) if bad is None else None}
            rounds.append(rr)
            say(f"  라운드 {r + 1:>2}/{BENCH_ROUNDS} ({seq}): " + " · ".join(
                (f"{m} {rr['methods'][m]['pure_ms_per_batch']:.4f} / {rr['methods'][m]['backward_ms_per_batch']:.4f}" if rr["methods"][m]["complete"]
                 else f"{m} 불완전 (배치 {rr['methods'][m]['nonfinite']['batch']} 에서 비유한 값)") for m in METHODS))
        summ = {}
        for m in METHODS:
            ok_rounds = [rr for rr in rounds if rr["methods"][m]["complete"]]
            summ[m] = {k: quartiles([rr["methods"][m][f"{k}_ms_per_batch"] for rr in ok_rounds]) for k in ("pure", "backward", "forward")}
            summ[m]["normal_rounds"] = len(ok_rounds)
            summ[m]["incomplete_rounds"] = [rr["round"] for rr in rounds if not rr["methods"][m]["complete"]]
            summ[m]["all_rounds_reference"] = {k: quartiles([rr["methods"][m][f"{k}_ms_per_batch"] for rr in rounds]) for k in ("pure", "backward")}
            hashes = {rr["methods"][m]["final_weights_sha256"] for rr in ok_rounds}
            summ[m]["deterministic_across_rounds"] = len(hashes) == 1 if ok_rounds else None
        kept = sha256_array(*self.W0) == self.W0_hash
        self.checks["integrity"].append(flag("int.W0_after_bench", "무결성", "공통", "-", "속도 측정 뒤 초기 W 해시 그대로 (복제본 사용)", kept, ""))
        det = [summ[m]["deterministic_across_rounds"] for m in METHODS]
        self.checks["integrity"].append(flag("int.bench_deterministic", "무결성", "공통", "-",
                                             f"같은 방식의 정상 라운드 끝 가중치가 모두 비트 단위로 같음 (단일 스레드 결정성)",
                                             all(v is not False for v in det),
                                             " · ".join(f"{m} {summ[m]['deterministic_across_rounds']} (정상 {summ[m]['normal_rounds']}/{BENCH_ROUNDS})" for m in METHODS),
                                             warn=True))
        self.times["bench_s"] = time.perf_counter() - t0
        self.bench = {"batches": nb, "rounds": rounds, "summary": summ, "orders": list(BENCH_ORDERS),
                      "note": f"단기 측정 — 첫 에포크의 같은 배치를 라운드마다 초기 W 복제본에서 학습 (가중치 폐기). 정상 (비유한 값 없이 끝난) 라운드 평균의 "
                              f"중앙값과 사분위 범위. 불완전 라운드는 중앙값에서 뺀다."}
        say("  " + "중앙값 [Q1~Q3] ms/배치 (정상 라운드만)")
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
        say(f"  진단 (시간 측정 밖 · 검증 세트 앞 {DIAG_N} 장 · 갱신 없음): 시작 전 · 첫 에포크 {DIAG_EVERY} 배치마다 · 매 에포크 끝. "
            f"판정 기준 = 같은 W·같은 입력의 BP 교정량 대비 (폭발 r_net ≥ {DIAG_EXPLODE:g} · P·N 자체 작음 r_tot ≤ {DIAG_SMALL:g} · P·N 있으나 상쇄 r_tot > {DIAG_SMALL:g} 이고 r_net ≤ {DIAG_SMALL:g})")
        for m in METHODS:
            say(self._diag_line(self._diag(m, 0, 0, 0, "시작 전")))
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
            self.epochs_done = e
            self._print_epoch(e, seq, res)
            self._save_progress()
        self.checks["integrity"].append(flag("int.diag_no_effect", "무결성", "공통", "W1~W4",
                                             "진단·재현이 학습 가중치와 선택 모델을 바꾸지 않음 (전후 해시 비교)", all(self.replay_checks),
                                             f"진단 {self.diag_calls} 회 모두 해시 같음 · 발산 재현 {len(self.replay_checks)} 회 중 해시 같음 "
                                             f"{sum(self.replay_checks)} 회"))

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
        nbat = -(-n // BATCH)
        cum0 = self.cum_batches[m]
        log = {"method": m, "epoch": e, "cum0": cum0, "n": 0, "last": "정상", "ce": np.full(nbat, np.nan), "lmax": np.full(nbat, np.nan),
               "hmax": np.full((nbat, 3), np.nan), "f_ns": np.zeros(nbat, dtype=np.int64), "b_ns": np.zeros(nbat, dtype=np.int64)}
        self.batch_logs.append(log)
        fwd_ns = back_ns = 0
        ce_sum = 0.0
        nb = 0
        bi = -1
        snap: dict[str, Any] | None = None
        t_wall = time.perf_counter()
        try:
            for bi, s in enumerate(range(0, n, BATCH)):
                if bi % SNAP_EVERY == 0:                                     # 100 배치 구간 시작 상태 (시간 측정 밖 · 사본 하나만 유지)
                    snap = {"W": clone(ws), "batch0": bi}
                idx = o[s:s + BATCH]                                         # 배치 추출 (시간 제외)
                xb = X[idx]
                yb = y[idx]
                ce, f, bk, hs, logits = train_step(ws, xb, yb, bw)           # t0 → t1 → t2 (순수 학습 시간)
                fwd_ns += f
                back_ns += bk
                nb += 1
                lmax, hmax, cause = observe(ce, hs, logits, ws)              # 여기부터 시간 측정 밖
                log["ce"][bi] = ce
                log["lmax"][bi] = lmax
                log["hmax"][bi] = hmax
                log["f_ns"][bi] = f
                log["b_ns"][bi] = bk
                log["n"] = nb
                if cause is not None:
                    log["last"] = "비유한 (중단)"
                    raise NonFinite(m, e, bi + 1, cause[1], cause[0])
                ce_sum += ce * len(idx)
                if e == 1 and bi == 0:
                    self._first_step_check(m)
                if e == 1 and (bi + 1) % DIAG_EVERY == 0:
                    rec = self._diag(m, e, bi + 1, cum0 + bi + 1, f"첫 에포크 {DIAG_EVERY} 배치마다")
                    if (bi + 1) % 500 == 0:
                        say(self._diag_line(rec))
        except NonFinite as exc:
            self.cum_batches[m] += nb
            self.times["train_loop_wall_s"] += time.perf_counter() - t_wall
            rec = exc.record
            prev = [h for h in self.history if h["method"] == m and h.get("pure_ns") is not None]
            rec.update(cum_batch=cum0 + nb, batches_executed=self.cum_batches[m],
                       time_until_stop_s={"pure": (sum(h["pure_ns"] for h in prev) + fwd_ns + back_ns) / 1e9,
                                          "backward": (sum(h["backward_ns"] for h in prev) + back_ns) / 1e9,
                                          "forward": (sum(h["forward_ns"] for h in prev) + fwd_ns) / 1e9})
            say(f"  [발산] {exc} — 이 방식만 여기서 멈추고 나머지 방식은 계속한다. 마지막 구간을 다시 계산해 원인 연산을 찾는다 (시간 측정 밖).")
            t1 = time.perf_counter()
            keep = sha256_array(*ws) + (sha256_array(*self.best[m]["W"]) if self.best[m] else "")
            try:
                rec["replay"] = self._replay(m, snap, e, bi, o, log)
            except Exception as rexc:                                       # noqa: BLE001 — 재현 실패는 기록만 하고 계속한다
                rec["replay"] = {"error": f"{type(rexc).__name__}: {rexc}", "traceback": traceback.format_exc(), "first_nonfinite": None}
            kept = keep == sha256_array(*ws) + (sha256_array(*self.best[m]["W"]) if self.best[m] else "")
            rec["replay"]["model_and_selected_copy_unchanged"] = kept
            self.replay_checks.append(kept)
            self.times["replay_s"] += time.perf_counter() - t1
            rp = rec["replay"]
            fn = rp.get("first_nonfinite")
            if fn:
                say(f"    재현: 배치 {rp['window_start_batch']}~{rp['failure_batch']} ({rp['batches_replayed']} 배치) · 처음 비유한 값 = 에포크 {fn['epoch']} 배치 {fn['batch']} 의 "
                    f"'{fn['op']}' ({fn['layer']} · NaN {fn['n_nan']} · Inf {fn['n_inf']}) · 원래 실행과 " + ("같음" if rp["matches_original"] else "다름 — " + rp["note"]))
            else:
                say(f"    재현: {rp.get('note') or rp.get('error')}")
            self.failures[m] = rec
            row.update(status="발산", failure=rec, batches=nb, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns)
            return row
        except (CheckFailed, KeyboardInterrupt) as exc:
            self.cum_batches[m] += nb
            self.where = {"method": m, "epoch": e, "batch": bi + 1}
            if isinstance(exc, KeyboardInterrupt):
                row.update(status="중단 (Ctrl+C)", batches=nb, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns)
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
        t1 = time.perf_counter()
        ev = evaluate(ws, self.V, self.v)                                    # 검증 (시간 측정 밖)
        self.times["val_eval_s"] += time.perf_counter() - t1
        row.update(batches=nb, samples=n, pure_ns=fwd_ns + back_ns, forward_ns=fwd_ns, backward_ns=back_ns, train_ce=ce_sum / n)
        if not math.isfinite(ev["ce"]):
            rec = NonFinite(m, e, "검증", f"검증 CE 가 유한하지 않다 ({ev['ce']}) — 학습 배치의 값과 갱신된 W 는 유한했다", "검증 평가").record
            rec["kind"] = "수치 발산 (검증 평가)"
            self.failures[m] = rec
            row.update(status="발산", failure=rec)
            say(f"  [발산] {label(m)} · 에포크 {e} · 검증: CE 가 유한하지 않다 — 이 방식은 여기서 멈춘다.")
            return row
        nbest = better(ev["n_correct"], ev["ce"], self.best[m])
        if nbest:
            self.best[m] = {"epoch": e, "val_accuracy": ev["accuracy"], "val_ce": ev["ce"], "val_correct": ev["n_correct"], "W": clone(ws)}   # 깊은 복사
        row.update(val_accuracy=ev["accuracy"], val_ce=ev["ce"], val_correct=ev["n_correct"], new_best=nbest, pred=ev["pred"])
        self._diag(m, e, nb, self.cum_batches[m], "에포크 끝")
        return row

    def _first_step_check(self, m: str) -> None:
        exp = (self.first_expect or {}).get(m)
        same = exp is not None and all(np.array_equal(a, b) for a, b in zip(self.models[m], exp))
        self.checks["first_step"].append(flag(f"fs.{m}", "본 학습 첫 갱신", m, "W1~W4", f"에포크 1 첫 배치의 실제 갱신 = 검산 ③ 의 갱신 (같은 함수)", same,
                                              "네 행렬 비트 단위로 같음" if same else "다르다"))
        if not same:
            raise CheckFailed(f"본 학습 첫 갱신 검산 실패 — {label(m)} 의 에포크 1 첫 배치 실제 갱신이 검산 ③ 에서 확인한 갱신과 다르다 "
                              "(학습 경로가 검산한 함수와 다름). 이 결과는 쓸 수 없으므로 학습을 멈춘다.", "미완료 — 본 학습 첫 갱신 검산 실패 (학습 중단)")

    # ---------------------------------------------------------------- 진단 · 발산 재현 (모두 시간 측정 밖)
    def _diag(self, m: str, e: int, batch: int, cum: int, kind: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        ws = self.models[m]
        before = sha256_array(*ws)
        d = diag_point(ws, self.diag_x, self.diag_y, m)
        same = sha256_array(*ws) == before
        self.diag_calls += 1
        rec = {"method": m, "name": NAMES[m], "epoch": e, "batch": batch, "cum_batch": cum, "kind": kind, **d,
               "diag_only_overflow": bool(d["nonfinite"]), "weights_unchanged": same}
        self.diag.append(rec)
        self.times["diag_s"] += time.perf_counter() - t0
        if not same:
            self.checks["integrity"].append(flag("int.diag_no_effect", "무결성", m, "W1~W4", "진단·재현이 학습 가중치를 바꾸지 않음", False,
                                                 f"에포크 {e} · 배치 {batch} 진단 전후 해시가 다르다"))
            raise CheckFailed(f"{label(m)} 에포크 {e} 배치 {batch}: 진단이 학습 가중치를 바꿨다 — 결과를 쓸 수 없어 학습을 멈춘다.",
                              "미완료 — 무결성 검사 실패 (진단이 가중치를 바꿈)")
        return rec

    @staticmethod
    def _diag_line(rec: dict[str, Any]) -> str:
        pt = rec["point"]
        where = "시작 전" if rec["epoch"] == 0 else f"에포크 {rec['epoch']} 배치 {rec['batch']:,}"
        s = (f"    · {rec['method']} {where}: {DIAG_N}장 정확도 {fmt_pct(pt['accuracy'], 1)} · CE {fmt_g(pt['ce'])} · 최다 예측 {pt['top_digit']} "
             f"({fmt_pct(pt['top_fraction'], 1)}) · 최대 |logit| {fmt_g(pt['max_abs_logit'])} · H 최대 " + "/".join(fmt_g(v) for v in pt["max_H"]))
        if rec["layers"]:
            s += " · 판정 " + " / ".join(f"H{l} {rec['layers'][l]['state']}" for l in (3, 2, 1))
            if rec["method"] == "A":
                s += " · BP 코사인 " + " / ".join(f"W{l} {fmt_g(rec['layers'][l]['update_cos_vs_bp'], 3)}" for l in (3, 2, 1))
        if rec["nonfinite"]:
            s += f" · 진단 수치 넘침 {rec['nonfinite']} (학습 가중치는 유한)"
        return s

    def _replay(self, m: str, snap: dict[str, Any] | None, e: int, fail_bi: int, o: np.ndarray, log: dict[str, Any]) -> dict[str, Any]:
        """마지막 100 배치 구간 시작의 W 사본에서 실패 배치까지 최대 SNAP_EVERY 배치를 연산별 기록과 함께 다시 계산한다 (재현용 사본만 갱신).
        처음 비유한 값이 나온 연산·층을 찾고, 배치마다 갱신 전 CE · 최대 |logit| · H 최댓값을 원래 기록과 비트 단위로 비교한다."""
        if snap is None:
            return {"note": "구간 시작 사본이 없다 (재현하지 않음)", "first_nonfinite": None, "matches_original": False}
        ws = clone(snap["W"])
        b0 = int(snap["batch0"])
        cum0 = int(log["cum0"])
        first: dict[str, Any] | None = None
        diffs: list[dict[str, Any]] = []
        found_at = None
        done = 0

        def same(a: float, b: float) -> bool:
            return (a == b) or (math.isnan(a) and math.isnan(b))

        for bi in range(b0, fail_bi + 1):
            idx = o[bi * BATCH:(bi + 1) * BATCH]
            ops, vals = traced_step(ws, self.X[idx], self.y[idx], m)
            done += 1
            orig = {"ce": float(log["ce"][bi]), "max_abs_logit": float(log["lmax"][bi]), "max_H": [float(v) for v in log["hmax"][bi]]}
            dd = {k: (vals[k], orig[k]) for k in ("ce", "max_abs_logit") if not same(vals[k], orig[k])}
            dd.update({f"H{l + 1}_max": (vals["max_H"][l], orig["max_H"][l]) for l in range(3) if not same(vals["max_H"][l], orig["max_H"][l])})
            if dd:
                diffs.append({"batch": bi + 1, "replay_vs_original": dd})
            for k, op in enumerate(ops):
                is_first = first is None and not op["finite"]
                if is_first:
                    first = {"epoch": e, "batch": bi + 1, "cum_batch": cum0 + bi + 1, "order_in_batch": k + 1, "op": op["op"], "layer": op["layer"],
                             "n_nan": op["n_nan"], "n_inf": op["n_inf"], "shape": op["shape"]}
                self.trace_rows.append([m, NAMES[m], e, bi + 1, cum0 + bi + 1, k + 1, op["op"], op["layer"], op["shape"], op["finite"], op["n_nan"],
                                        op["n_inf"], op["max_abs"], op["mean_abs"], op["mean"], op["sum"], is_first])
            if first is not None:
                found_at = bi
                break
        note = ""
        if found_at is None:
            note = f"재현한 {done} 배치에서 비유한 값이 나오지 않았다 — 원래 실행 (배치 {fail_bi + 1} 에서 감지) 과 다르다"
        elif found_at != fail_bi:
            note = f"재현에서는 배치 {found_at + 1} 에서 먼저 비유한 값이 나왔다 — 원래 실행 (배치 {fail_bi + 1}) 과 다르다"
        if diffs:
            note = (note + " · " if note else "") + f"배치 기록값이 다른 배치 {len(diffs)} 개 (첫 배치 {diffs[0]['batch']})"
        return {"window_start_batch": b0 + 1, "failure_batch": fail_bi + 1, "batches_replayed": done, "first_nonfinite": first,
                "matches_original": found_at == fail_bi and not diffs, "differences": diffs[:20], "note": note,
                "method": "구간 시작 W 사본 → 같은 배치 순서로 traced_step (본 학습 한 단계와 비트 단위로 같음을 검산 ③ 에서 확인) · 원래 모델은 건드리지 않음"}

    def _print_epoch(self, e: int, seq: str, res: dict[str, dict[str, Any]]) -> None:
        L = [f"\n[에포크 {e}/{EPOCHS}] 순서 {seq} · 경과 {fmt_s(self._elapsed())}"]
        for m in METHODS:
            r = res[m]
            if r["status"] != "완료":
                L.append(f"  {label(m):<18} {r['status']}" + (f" — {r['failure']['cause']}" if r.get("failure") else ""))
                continue
            L.append(f"  {label(m):<18} 검증 {fmt_pct(r['val_accuracy'])} · CE {r['val_ce']:.4f} · 순수 학습 {r['pure_ns'] / 1e9:.2f}초 "
                     f"(역방향·갱신 {r['backward_ns'] / 1e9:.2f}초) · 학습 CE {r['train_ce']:.4f}"
                     + (f" · BP 와 다른 검증 예측 {r['val_diff_vs_bp']:,}" if m != "C" and r.get("val_diff_vs_bp") is not None else "")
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
            ev = evaluate(b["W"], self.T, self.t)                            # 선택이 모두 끝난 뒤 각 방식 한 번 (선택에 쓰지 않음)
            ev["errors"] = ev["n"] - ev["n_correct"]
            ev["selected_epoch"] = b["epoch"]
            ev["interrupted"] = self.failures[m] is not None                 # 발산·실패 전 정상 에포크 중 최선 → 중도 중단 결과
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
                say(f"  {label(m):<18} 미측정 — 완료한 검증 에포크가 없다")
                continue
            say(f"  {label(m):<18} 에포크 {r['selected_epoch']} 모델 → 정확도 {fmt_pct(r['accuracy'])} · CE {r['ce']:.4f} · 오분류 {r['errors']:,}"
                + (f" · BP 와 다른 예측 {r['diff_vs_bp']:,}" if m != "C" and r["diff_vs_bp"] is not None else "")
                + (" · 중도 중단 결과 (발산 전 정상 에포크 중 검증 최선)" if r["interrupted"] else ""))

    # ---------------------------------------------------------------- 요약 계산
    def method_summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for m in METHODS:
            eps = [h for h in self.history if h["method"] == m and h.get("pure_ns") is not None]
            done = [h for h in eps if h["status"] == "완료"]
            complete = len(done) == EPOCHS and len(eps) == EPOCHS and not self.failures[m]
            b = self.best[m]
            t = (self.test or {}).get(m) if self.test else None
            bs = (self.bench or {}).get("summary", {}).get(m)
            nbd = sum(h.get("batches") or 0 for h in eps)
            ok_b = bool(bs and bs["normal_rounds"])
            out[m] = {"name": NAMES[m], "rule": RULES[m], "epochs_completed": len(done), "time_complete": complete,
                      "selected_epoch": b["epoch"] if b else None, "val_accuracy": b["val_accuracy"] if b else None, "val_ce": b["val_ce"] if b else None,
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
                      "epoch_pure_s": [h["pure_ns"] / 1e9 for h in eps], "epoch_backward_s": [h["backward_ns"] / 1e9 for h in eps],
                      "bench_normal_rounds": bs["normal_rounds"] if bs else None,
                      "bench_pure_median_ms": bs["pure"]["median"] if ok_b else None, "bench_backward_median_ms": bs["backward"]["median"] if ok_b else None,
                      "bench_forward_median_ms": bs["forward"]["median"] if ok_b else None,
                      "bench_pure_iqr_ms": [bs["pure"]["q1"], bs["pure"]["q3"]] if ok_b else None,
                      "bench_backward_iqr_ms": [bs["backward"]["q1"], bs["backward"]["q3"]] if ok_b else None,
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
            acc_note = None
            if acc is None:
                groups: dict[str, list[str]] = {}
                for k in ("A", base):
                    if ms[k]["test_missing"]:
                        groups.setdefault(ms[k]["test_missing"], []).append(k)
                acc_note = "테스트 미측정 (" + " · ".join(f"{'·'.join(ks)}: {r}" for r, ks in groups.items()) + ")"
            elif a["test_interrupted"] or b["test_interrupted"]:
                acc_note = "중도 중단 결과 포함 (" + " · ".join(f"{k} 에포크 {ms[k]['selected_epoch']} 모델" for k in ("A", base) if ms[k]["test_interrupted"]) + ")"
            times = {}
            items = [("train_pure_s_total", f"본 학습 {EPOCHS} 에포크 순수 학습 합계 (완주한 방식만)", True),
                     ("train_backward_s_total", f"본 학습 {EPOCHS} 에포크 역방향·갱신 합계 (완주한 방식만)", True),
                     ("bench_pure_median_ms", "속도 측정 순수 학습 중앙값 (정상 라운드)", False),
                     ("bench_backward_median_ms", "속도 측정 역방향·갱신 중앙값 (정상 라운드)", False)]
            if not (a["time_complete"] and b["time_complete"]):          # 완주하지 못한 방식이 있으면 실행한 배치의 배치당 평균을 참고로 함께 비교한다
                items += [("train_pure_ms_per_batch", f"참고: 본 학습 배치당 순수 학습 (실행한 배치 평균 · A {a['train_batches_done']:,} · {base} {b['train_batches_done']:,} 배치)", False),
                          ("train_backward_ms_per_batch", "참고: 본 학습 배치당 역방향·갱신 (실행한 배치 평균)", False)]
            for key, lab, need_complete in items:
                ta, tb = a.get(key), b.get(key)
                ok = ta is not None and tb is not None and ta > 0 and tb > 0 and (not need_complete or (a["time_complete"] and b["time_complete"]))
                times[key] = {"label": lab, "A": ta, "base": tb, "saving_percent": 100.0 * (1.0 - ta / tb) if ok else None,
                              "speedup": tb / ta if ok else None,
                              "note": None if ok else ("완주하지 못한 방식이 있어 비교하지 않음" if need_complete
                                                       else "값 없음 (속도 측정 정상 라운드 없음 또는 측정 전에 멈춤)" if key.startswith("bench_")
                                                       else "값 없음 (실행한 배치 없음)")}
            comp[f"A_vs_{base}"] = {"base": base, "base_name": NAMES[base], "test_accuracy_diff_pp": acc, "test_accuracy_note": acc_note, "times": times}
        return comp

    # ---------------------------------------------------------------- 저장
    def _write_history_csv(self) -> None:
        header = ["epoch", "method", "name", "epoch_order", "position_in_order", "status", "batches", "val_accuracy", "val_ce", "val_correct",
                  "val_pred_diff_vs_BP", "pure_train_seconds", "backward_update_seconds", "forward_loss_seconds", "train_ce_pre_update_mean", "new_best",
                  "failure"]                                                # 발산·중단 에포크의 시간은 멈춘 배치까지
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
                                               "pure_train_ns", "status"], self.bench_raw)

    def _write_batches_csv(self) -> None:
        """배치별 기록 (시간 측정 밖에서 모음) — 방식 → 에포크 → 배치 순."""
        if not self.batch_logs:
            return
        rows: list[list[Any]] = []
        for lg in sorted(self.batch_logs, key=lambda g: (METHODS.index(g["method"]), g["epoch"])):
            m, e, n, c0 = lg["method"], lg["epoch"], lg["n"], lg["cum0"]
            ce, lm, hm = lg["ce"][:n].tolist(), lg["lmax"][:n].tolist(), lg["hmax"][:n].tolist()
            fn, bn = lg["f_ns"][:n].tolist(), lg["b_ns"][:n].tolist()
            for i in range(n):
                st = lg["last"] if (i == n - 1 and lg["last"] != "정상") else "정상"
                rows.append([m, NAMES[m], e, i + 1, c0 + i + 1, g10(ce[i]), g10(lm[i]), g10(hm[i][0]), g10(hm[i][1]), g10(hm[i][2]),
                             fn[i], bn[i], fn[i] + bn[i], st])
        write_csv(self.dir / "batches.csv", ["method", "name", "epoch", "batch", "cum_batch", "ce_pre_update", "max_abs_logit", "H1_max", "H2_max", "H3_max",
                                             "forward_loss_ns", "backward_update_ns", "pure_train_ns", "status"], rows)

    def _write_signals_csv(self) -> None:
        if not self.diag:
            return
        rows = []
        for d in self.diag:
            pt = d["point"]
            for l in (3, 2, 1):
                ly = d["layers"].get(l, {})
                rows.append([d["method"], d["name"], d["epoch"], d["batch"], d["cum_batch"], d["kind"], f"H{l}", MATS[l - 1],
                             pt["accuracy"], pt["ce"], pt["top_digit"], pt["top_fraction"], pt["max_abs_logit"], pt["max_abs_W"][3],
                             pt["max_abs_W"][l - 1], pt["max_H"][l - 1], pt["active_fraction"][l - 1],
                             ly.get("mean_P"), ly.get("mean_N"), ly.get("mean_PpN"), ly.get("mean_abs_PmN"), ly.get("zero_PN_fraction_of_active"),
                             ly.get("cancellation"), ly.get("mean_abs_D_bp"), ly.get("r_tot"), ly.get("r_net"), ly.get("state"),
                             ly.get("update_cos_vs_bp"), ly.get("update_norm_ratio_vs_bp"), ly.get("update_note"),
                             " ".join(d["nonfinite"]) or None, d["diag_only_overflow"]])
        write_csv(self.dir / "signals.csv",
                  ["method", "name", "epoch", "batch_in_epoch", "cum_batch", "point", "layer", "update_matrix",
                   "diag_accuracy_256", "diag_ce_256", "top_pred_digit", "top_pred_fraction", "max_abs_logit", "max_abs_W4",
                   "max_abs_W_layer", "max_H_layer", "active_fraction",
                   "mean_P", "mean_N", "mean_P_plus_N", "mean_abs_P_minus_N", "zero_PN_fraction_of_active", "cancellation",
                   "mean_abs_D_bp_same_W", "r_tot_vs_bp", "r_net_vs_bp", "state", "update_cos_vs_bp", "update_norm_ratio_vs_bp", "update_note",
                   "diag_nonfinite", "diag_only_overflow"], rows)

    def _write_failure_trace(self) -> None:
        if not self.trace_rows:
            return
        write_csv(self.dir / "failure_trace.csv", ["method", "name", "epoch", "batch", "cum_batch", "op_order", "op", "layer", "shape", "finite", "n_nan", "n_inf",
                                                   "max_abs_finite", "mean_abs_finite", "mean_finite", "sum_finite", "first_nonfinite"], self.trace_rows)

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
        bc_diff = None
        if self.best.get("B") and self.best.get("C"):
            bc_diff = {"B_epoch": self.best["B"]["epoch"], "C_epoch": self.best["C"]["epoch"],
                       "max_abs_diff": {mt: max_abs(x, z) for mt, x, z in zip(MATS, self.best["B"]["W"], self.best["C"]["W"])}}
        return {
            "format": "fc_v28/results/1", "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "source_copy": source_copy,
            "status": self.status, "status_detail": self.status_detail, "error": self.error, "interrupted_at": self.where,
            "started": self.started, "finished": now_text(), "epochs_planned": EPOCHS, "epochs_done": self.epochs_done,
            "settings": {"DIMS": list(DIMS), "ETA": list(ETA), "SEED": SEED, "BATCH": BATCH, "EVAL_BATCH": EVAL_BATCH, "EPOCHS": EPOCHS,
                         "WARMUP_BATCHES": WARMUP_BATCHES, "BENCH_BATCHES": BENCH_BATCHES, "BENCH_ROUNDS": BENCH_ROUNDS, "dtype": "float64", "threads": 1,
                         "check_tolerance": TOL, "reference_tolerance": {"rtol": REF_RTOL, "atol": REF_ATOL}, "diag_samples": DIAG_N,
                         "diag_every_epoch1": DIAG_EVERY, "snapshot_every": SNAP_EVERY, "state_thresholds": {"explode_r_net": DIAG_EXPLODE, "small": DIAG_SMALL}},
            "methods": {m: {"name": NAMES[m], "rule": RULES[m], "matmul_per_batch": MATMUL_COUNTS[m]} for m in METHODS},
            "common": {"forward": "H0 = X, H_l = max(H_(l−1)·W_lᵀ, 0), logits = H3·W4ᵀ, 안정된 softmax, 평균 CE, D4 = onehot − prob, P4 = max(D4, 0), N4 = max(−D4, 0)",
                       "update": "l = 4 → 1: ① l > 1 이면 갱신 전 W_l 로 전달 ② W_l += (η_l/b)·(U_lᵀ·H_(l−1)) — dgemm 으로 Wᵀ 에 제자리 누적 (A·B: U = P − N, C: U = D)",
                       "transfer": "A 는 전달에 실제 발화량 H_prev 를 곱함 (간선 흔적 |H_prev·W|) · B·C 는 발화 여부 마스크 M = (H_prev > 0) 만 · "
                                   "갱신에는 세 방식 모두 입력 H_(l−1) 을 한 번 곱함 (전달 규칙을 갱신식에 다시 곱하지 않음)",
                       "none": "편향·모멘텀·Adam·정규화·증폭·클리핑·부호 고정·가중치 감쇠·동결·총량 보존 나눗셈·시간 누적 흔적 없음"},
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
            "diagnostics": {"points": [{k: v for k, v in d.items()} for d in self.diag], "calls": self.diag_calls,
                            "weights_unchanged_all": all(d["weights_unchanged"] for d in self.diag) if self.diag else None,
                            "diag_only_overflow_points": [f"{d['method']} 에포크 {d['epoch']} 배치 {d['batch']}: {d['nonfinite']}" for d in self.diag if d["nonfinite"]],
                            "definition": {"samples": f"검증 세트 앞 {DIAG_N} 장 (고정 · 갱신 없음 · 모델 선택에 쓰지 않음)",
                                           "when": f"시작 전 · 첫 에포크 {DIAG_EVERY} 배치마다 · 매 에포크 끝 (발산·실패한 방식은 그 뒤 생략)",
                                           "means": "층의 모든 표본×뉴런 칸 평균 (비활성 칸 포함)",
                                           "cancellation": "1 − Σ|P−N| / Σ(P+N) (분모 0 이면 null)",
                                           "bp_reference": "같은 방식의 현재 W 와 같은 입력으로 계산한 정확한 BP: D_prev = (D·W)⊙M, 수정량 D_lᵀ·H_(l−1) (C 의 W 와 섞지 않음 · 학습 W 를 바꾸지 않음)",
                                           "update_cos": "W_l 수정량 (A·B: (P_l − N_l)ᵀ·H_(l−1)) 과 BP 수정량을 펼친 벡터의 코사인 · 크기 비율 ‖이 방식‖/‖BP‖ (분모 0 이면 null)",
                                           "state": f"r_tot = mean(P+N)/mean|D_BP|, r_net = mean|P−N|/mean|D_BP| — 폭발 r_net ≥ {DIAG_EXPLODE:g} · "
                                                    f"P·N 자체 작음 r_tot ≤ {DIAG_SMALL:g} · P·N 있으나 상쇄 (요청서의 '둘 다 크지만 상쇄') r_tot > {DIAG_SMALL:g} 이고 r_net ≤ {DIAG_SMALL:g} · 그 밖은 정상 범위 "
                                                    "(읽기 기준이며 합격 기준이 아니다)"}},
            "batch_log": {"rows": sum(g["n"] for g in self.batch_logs), "file": "batches.csv",
                          "fields": "갱신 전 CE · 최대 |logit| · H1~H3 최댓값 · 순전파·역방향 ns (모두 t2 뒤에 기록)"},
            "training": {"history": self.history, "per_method": ms},
            "selection": {m: ({k: v for k, v in b.items() if k != "W"} if b else None) for m, b in self.best.items()},
            "test": test_out, "comparison": comp, "failures": self.failures,
            "B_vs_C_selected_weights": bc_diff,
            "times_seconds": {**self.times, "program_elapsed": self.elapsed_s},
            "timing_definition": {"t0": "배치 입력 (X[idx], y[idx]) 을 준비한 뒤", "t1": "순전파·손실·D4 계산 후", "t2": "W1 까지 갱신한 직후",
                                  "forward": "t1 − t0",
                                  "backward_update": "t2 − t1 (P4·N4 분리 · abs(W) 또는 부호 분해 · H_prev 곱 또는 마스크 · 임시 배열 · P − N · 실제 갱신 포함)",
                                  "pure_train": "t2 − t0",
                                  "excluded": "데이터 로딩·셔플·배치 추출·컴파일·검산·워밍업·배치별 기록과 유한성 검사·W 사본·평가·진단·발산 재현·출력·저장"},
            "notes": ["한 seed · 한 번의 실행 · 이 컴퓨터에서 관찰한 결과다.", "밀집 행렬곱 횟수로 실행 시간이나 실제 연산량 감소율을 추정하지 않는다 (밀집 BLAS 는 0 인 원소도 계산한다).",
                      "테스트 점수는 모델 선택에 쓰지 않았다.", "B 의 P_prev − N_prev 는 C 의 D_prev 와 수학적으로 같고, A 는 이 등식이 일반적으로 성립하지 않는다.",
                      "A 와 B 의 차이에는 부호 처리 (교환 대신 |W|) 와 발화량 적용 (마스크 대신 H_prev) 이 함께 들어 있어 둘 중 하나만의 효과로 단정하지 않는다.",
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
            self._write_failure_trace()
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
def completion_text(ms_m: dict[str, Any]) -> str:
    f = ms_m["failure"]
    if f:
        return f"{f['kind']} (에포크 {f['epoch']} · 배치 {f['batch']})"
    if ms_m["time_complete"]:
        return "완주"
    return f"미완주 ({ms_m['epochs_completed']}/{EPOCHS} 에포크)"


def final_tables(ex: Experiment, res: dict[str, Any]) -> list[str]:
    ms = res["training"]["per_method"]
    comp = res["comparison"]
    L: list[str] = []
    L.append("\n[최종 표] 단일 seed · 한 번의 실행 · 이 컴퓨터의 측정값")
    rows = []
    for m in METHODS:
        r = ms[m]
        tacc = fmt_pct(r["test_accuracy"]) if r["test_accuracy"] is not None else "미측정"
        if r["test_interrupted"]:
            tacc += " (중도 중단 결과)"
        nr = r["bench_normal_rounds"]
        rows.append([label(m), completion_text(r), r["selected_epoch"] if r["selected_epoch"] is not None else "-", fmt_pct(r["val_accuracy"]), tacc,
                     fmt_f(r["test_ce"]), fmt_f(r["train_pure_s_total"], 2), fmt_f(r["train_backward_s_total"], 2),
                     fmt_f(r["bench_pure_median_ms"]), fmt_f(r["bench_backward_median_ms"]), f"{nr}/{BENCH_ROUNDS}" if nr is not None else "-"])
    L += table(["방식", "완주 여부", "선택 에포크", "검증 정확도", "테스트 정확도", "테스트 CE", f"순수 학습 {EPOCHS}에포크 합계(초)", "역방향·갱신 합계(초)",
                "속도 측정 순수 학습 중앙값(ms/배치)", "속도 측정 역방향 중앙값(ms/배치)", "정상 라운드"], rows)
    L.append(f"  ({EPOCHS} 에포크 합계는 완주한 방식만 계산 (멈춘 방식은 '-' · 멈출 때까지의 시간은 아래 [발산·실패]) · 순수 학습 = 순전파·출력 오차 + 역방향 전달·가중치 갱신 · "
             f"속도 측정 = 첫 에포크의 같은 {BENCH_BATCHES} 배치 × {BENCH_ROUNDS} 라운드 중 정상 라운드 평균의 중앙값)")
    miss: dict[str, list[str]] = {}
    for m in METHODS:
        if ms[m].get("test_missing"):
            miss.setdefault(ms[m]["test_missing"], []).append(m)
    if miss:
        L.append("  (테스트 미측정: " + " · ".join(f"{'·'.join(ks)} — {r}" for r, ks in miss.items()) + ")")
    if ex.test:
        trows = []
        for m in METHODS:
            t = ex.test.get(m)
            if t is None:
                trows.append([label(m), "-", "미측정", "-", "-"])
                continue
            trows.append([label(m), f"{t['selected_epoch']}" + (" (중도 중단 결과)" if t["interrupted"] else ""), f"{t['n_correct']:,} / {t['n']:,}", f"{t['errors']:,}",
                          "기준" if m == "C" else (f"{t['diff_vs_bp']:,}" if t["diff_vs_bp"] is not None else "-")])
        L.append("")
        L += table(["방식", "선택 에포크", "테스트 정답 수", "오분류 수", "BP (C) 와 예측이 다른 수"], trows)
    for base in ("B", "C"):
        c = comp[f"A_vs_{base}"]
        L.append(f"\n[A 대 {label(base)}] 테스트 정확도 차이 {fmt_pp(c['test_accuracy_diff_pp'])} (A − {base})" + (f" · {c['test_accuracy_note']}" if c.get("test_accuracy_note") else ""))
        trows = []
        for key, t in c["times"].items():
            unit = "초" if key.endswith("_s_total") else "ms/배치"
            trows.append([t["label"], f"{fmt_f(t['A'], 4)} {unit}" if t["A"] is not None else "-", f"{fmt_f(t['base'], 4)} {unit}" if t["base"] is not None else "-",
                          fmt_saving(t["saving_percent"]), fmt_speed(t["speedup"]), t["note"] or ""])
        L += table(["시간 항목", "A", base, "시간 절감률 100·(1 − A/기준)", "속도 배수 기준/A", "비고"], trows)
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
            rp = f.get("replay") or {}
            fn = rp.get("first_nonfinite")
            if fn:
                L.append(f"    재현 (배치 {rp['window_start_batch']}~{rp['failure_batch']} · {rp['batches_replayed']} 배치): 처음 비유한 값 = 배치 {fn['batch']} 의 "
                         f"'{fn['op']}' ({fn['layer']} · {fn['shape']} · NaN {fn['n_nan']} · Inf {fn['n_inf']}) · 원래 실행과 "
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


def _pick_points(ex: Experiment, m: str) -> list[dict[str, Any]]:
    """요약에 보일 진단 시점: 시작 전 · 첫 에포크 100 배치 · 500 배치마다 · 매 에포크 끝 (모든 시점은 signals.csv)."""
    return [d for d in ex.diag if d["method"] == m and (d["epoch"] == 0 or d["kind"] == "에포크 끝"
                                                         or (d["epoch"] == 1 and (d["batch"] == DIAG_EVERY or d["batch"] % 500 == 0)))]


def _cnt(states: list[str]) -> str:
    out: dict[str, int] = {}
    for st in states:
        out[st] = out.get(st, 0) + 1
    return " · ".join(f"{k} {v}" for k, v in sorted(out.items(), key=lambda kv: -kv[1]))


def diag_section(ex: Experiment) -> list[str]:
    L = [f"\n[진단 — 교정 신호의 크기·상쇄·방향 · 예측 쏠림] 검증 세트 앞 {DIAG_N} 장 · 갱신 없이 · 시간 측정 밖 · 모델 선택에 쓰지 않음"]
    if not ex.diag:
        L.append("  측정 없음")
        return L
    L.append("  BP 기준 = 같은 방식의 현재 W 와 같은 입력으로 계산한 정확한 BP (C 의 W 와 섞지 않음 · 학습 W 를 바꾸지 않음).")
    L.append("  r_tot = mean(P+N) / mean|D_BP| · r_net = mean|P−N| / mean|D_BP| (평균은 층의 모든 표본×뉴런 칸) · 상쇄율 = 1 − Σ|P−N| / Σ(P+N) (분모 0 이면 결측)")
    L.append(f"  판정 (읽기 기준 · 합격 기준 아님): 폭발 = 비유한 또는 r_net ≥ {DIAG_EXPLODE:g} · P·N 자체 작음 = r_tot ≤ {DIAG_SMALL:g} · "
             f"P·N 있으나 상쇄 (요청서의 '둘 다 크지만 상쇄된 경우') = r_tot > {DIAG_SMALL:g} 이고 r_net ≤ {DIAG_SMALL:g} · 그 밖 = 정상 범위")
    L.append("  BP 코사인·크기 비 = W_l 수정량 (P_l − N_l)ᵀ·H_(l−1) 과 BP 수정량 D_lᵀ·H_(l−1) 을 펼친 벡터의 코사인과 ‖이 방식‖/‖BP‖ (η/b 는 양쪽에 같아 생략).")
    pts = _pick_points(ex, "A")
    for l in (3, 2, 1):
        rows = []
        for d in pts:
            ly = d["layers"].get(l)
            if not ly:
                continue
            rows.append([_when(d), fmt_g(ly["mean_P"]), fmt_g(ly["mean_N"]), fmt_g(ly["mean_PpN"]), fmt_g(ly["mean_abs_PmN"]),
                         fmt_f(ly["cancellation"], 3) if ly["cancellation"] is not None else "결측",
                         fmt_pct(ly["zero_PN_fraction_of_active"], 1) if ly["zero_PN_fraction_of_active"] is not None else "결측",
                         fmt_pct(ly["active_fraction"], 1), fmt_g(ly["r_tot"]), fmt_g(ly["r_net"]), ly["state"],
                         fmt_f(ly["update_cos_vs_bp"], 3) if ly["update_cos_vs_bp"] is not None else "결측", fmt_g(ly["update_norm_ratio_vs_bp"])])
        if rows:
            L.append(f"\n  {label('A')} · H{l} 에 도착한 P·N (W{l} 수정량)")
            L += table(["시점", "mean P", "mean N", "mean P+N", "mean |P−N|", "상쇄율", "활성 중 P=N=0", "활성 비율", "r_tot", "r_net", "판정",
                        "BP 코사인", "크기 비"], rows)
    bpts = [d for d in _pick_points(ex, "B") if d["epoch"] == 0 or d["kind"] == "에포크 끝"]
    if bpts:
        show = [bpts[0]] + ([bpts[1]] if len(bpts) > 2 else []) + ([bpts[-1]] if len(bpts) > 1 else [])
        rows = []
        for d in show:
            for l in (3, 2, 1):
                ly = d["layers"].get(l)
                if ly:
                    rows.append([_when(d), f"H{l}", fmt_g(ly["mean_PpN"]), fmt_g(ly["mean_abs_PmN"]),
                                 fmt_f(ly["cancellation"], 3) if ly["cancellation"] is not None else "결측", fmt_g(ly["r_tot"]), fmt_g(ly["r_net"]), ly["state"],
                                 fmt_f(ly["update_cos_vs_bp"], 6) if ly["update_cos_vs_bp"] is not None else "결측"])
        L.append(f"\n  참고 {label('B')} (P − N = BP 의 D 이므로 r_net ≈ 1 · 코사인 ≈ 1 이어야 한다 — 진단 계산 자체의 확인)")
        L += table(["시점", "층", "mean P+N", "mean |P−N|", "상쇄율", "r_tot", "r_net", "판정", "BP 코사인"], rows)
    # 예측 쏠림·크기
    keys = [(d["epoch"], d["batch"], d["kind"]) for d in pts] or [(d["epoch"], d["batch"], d["kind"]) for d in _pick_points(ex, "C")]
    look = {(d["method"], d["epoch"], d["batch"], d["kind"]): d for d in ex.diag}
    rows = []
    for k in keys:
        r = [_when({"epoch": k[0], "batch": k[1], "kind": k[2]})]
        for m in METHODS:
            d = look.get((m, k[0], k[1], k[2]))
            if not d:
                r.append("-")
                continue
            pt = d["point"]
            r.append(f"{fmt_pct(pt['accuracy'], 1)} · {pt['top_digit']} ({fmt_pct(pt['top_fraction'], 0)}) · {fmt_g(pt['max_abs_logit'], 3)} · "
                     + "/".join(fmt_g(v, 3) for v in pt["max_H"]))
        rows.append(r)
    if rows:
        L.append(f"\n  예측 쏠림·크기: {DIAG_N}장 정확도 · 가장 많이 예측한 숫자 (비율) · 최대 |logit| · H1/H2/H3 최댓값 (A 의 시점 기준 · B·C 가 같은 시점에 없으면 -)")
        L += table(["시점", label("A"), label("B"), label("C")], rows)
    # 자동 요약 (사실만)
    L.append("\n  [요약 — 관찰된 값만]")
    allA = [d for d in ex.diag if d["method"] == "A"]
    for l in (3, 2, 1):
        sts = [d["layers"][l]["state"] for d in allA if l in d["layers"]]
        cs = [d["layers"][l]["update_cos_vs_bp"] for d in allA if l in d["layers"] and d["layers"][l]["update_cos_vs_bp"] is not None]
        acts = [(d["layers"][l]["active_fraction"], d) for d in allA if l in d["layers"]]
        if sts:
            low = min(acts, key=lambda t: t[0])
            L.append(f"  A H{l}: 판정 {len(sts)} 회 — {_cnt(sts)}"
                     + (f" · W{l} BP 코사인 최소 {min(cs):.3f} / 중앙 {statistics.median(cs):.3f} / 최대 {max(cs):.3f}" if cs else " · BP 코사인 결측")
                     + f" · 활성 비율 최소 {fmt_pct(low[0], 1)} ({_when(low[1])})")
    allB = [d for d in ex.diag if d["method"] == "B"]
    bc = [d["layers"][l]["update_cos_vs_bp"] for d in allB for l in d["layers"] if d["layers"][l]["update_cos_vs_bp"] is not None]
    br = [abs(d["layers"][l]["r_net"] - 1.0) for d in allB for l in d["layers"] if d["layers"][l]["r_net"] is not None]
    if bc:
        L.append(f"  B (진단 계산 확인): BP 코사인 최소 {min(bc):.12f} · |r_net − 1| 최대 {fmt_g(max(br)) if br else '-'} ({len(bc)} 개 층·시점)")
    for m in METHODS:
        dm = [d for d in ex.diag if d["method"] == m]
        if dm:
            top = max(dm, key=lambda d: d["point"]["top_fraction"])
            L.append(f"  {m} 예측 쏠림 최대: {_when(top)} 숫자 {top['point']['top_digit']} 비율 {fmt_pct(top['point']['top_fraction'], 1)} "
                     f"({DIAG_N}장 정확도 {fmt_pct(top['point']['accuracy'], 1)})")
    over = [d for d in ex.diag if d["nonfinite"]]
    L.append("  진단용 수치만 넘친 시점: " + (" · ".join(f"{d['method']} {_when(d)} {d['nonfinite']}" for d in over) if over else "없음")
             + " (학습 가중치는 매 배치 유한성을 확인했으므로 이 경우는 학습 발산과 구별한다)")
    return L


def batch_log_section(ex: Experiment) -> list[str]:
    """배치별 기록 (batches.csv) 의 최댓값과 위치 — 진단 시점 사이의 급변도 보이도록 (관찰값만 · 판정하지 않음)."""
    lgs_all = [g for g in ex.batch_logs if g["n"] > 0]
    if not lgs_all:
        return []
    L = ["\n[배치 기록 요약 — batches.csv] 본 학습의 매 배치 값 중 최댓값과 위치 (갱신 전 CE · 최대 |logit| · H 최댓값 · 시간 측정 밖)"]
    rows = []
    for m in METHODS:
        lgs = sorted((g for g in lgs_all if g["method"] == m), key=lambda g: g["epoch"])
        if not lgs:
            continue

        def peak(get: Any) -> str:
            best: tuple[float, int, int] | None = None
            for g in lgs:
                a = np.asarray(get(g)[: g["n"]], dtype=np.float64)
                fin = np.isfinite(a)
                if not fin.any():
                    continue
                i = int(np.argmax(np.where(fin, a, -np.inf)))
                if best is None or float(a[i]) > best[0]:
                    best = (float(a[i]), g["epoch"], i + 1)
            return "-" if best is None else f"{fmt_g(best[0], 4)} (E{best[1]} 배치 {best[2]:,})"

        bad = 0
        for g in lgs:
            n = g["n"]
            v = np.column_stack([g["ce"][:n], g["lmax"][:n], g["hmax"][:n]])
            bad += int(np.count_nonzero(~np.isfinite(v).all(axis=1)))
        rows.append([label(m), f"{sum(g['n'] for g in lgs):,}", peak(lambda g: g["ce"]), peak(lambda g: g["lmax"]),
                     peak(lambda g: g["hmax"][:, 0]), peak(lambda g: g["hmax"][:, 1]), peak(lambda g: g["hmax"][:, 2]), f"{bad:,}"])
    L += table(["방식", "기록 배치", "갱신 전 CE 최대", "최대 |logit| 최대", "H1 최댓값 최대", "H2 최댓값 최대", "H3 최댓값 최대", "비유한 기록 배치"], rows)
    L.append("  (최댓값은 유한한 기록만으로 계산 · 비유한 기록은 멈춘 배치 · 갑작스러운 급증 뒤 활성 비율이 줄었는지는 위 진단 표와 batches.csv 로 본다)")
    return L


def failure_section(ex: Experiment) -> list[str]:
    if not ex.trace_rows:
        return []
    L = ["\n[발산 재현 요약 — failure_trace.csv] 마지막 100 배치 구간 시작의 W 사본에서 실패 배치까지 다시 계산 (시간 측정 밖 · 원래 모델과 선택 모델은 그대로)"]
    by: dict[tuple[str, int, int], list[list[Any]]] = {}
    for r in ex.trace_rows:
        by.setdefault((r[0], r[2], r[3]), []).append(r)

    def get(rows: list[list[Any]], prefix: str, idx: int = 12) -> str:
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
            bad = next((r for r in rr if r[16]), None)
            if m == "C":
                sig = " / ".join(get(rr, f"D_prev = (D·W{l + 1})") for l in (3, 2, 1))
            else:
                sig = " / ".join(f"{get(rr, f'P_prev (W{l + 1}')}·{get(rr, f'N_prev (W{l + 1}')}" for l in (3, 2, 1))
            rows.append([f"{k[1]}·{k[2]}", get(rr, "CE", 14), get(rr, "logits"), "/".join(get(rr, f"H{l} =") for l in (1, 2, 3)), sig,
                         "/".join(get(rr, f"W{l} 갱신") for l in (4, 3, 2, 1)), (f"{bad[6]} ({bad[7]})" if bad else "")])
        L.append(f"  {label(m)} — 마지막 {len(rows)} 배치 (전체 {len(keys)} 배치는 CSV)")
        L += table(["에포크·배치", "CE", "최대 |logit|", "H1/H2/H3 최댓값", ("최대 |D_prev| H3/H2/H1" if m == "C" else "최대 P·N H3/H2/H1"),
                    "갱신 뒤 최대 |W| W4/W3/W2/W1", "처음 비유한 연산"], rows)
    return L


def build_summary(ex: Experiment, res: dict[str, Any]) -> str:
    ms = res["training"]["per_method"]
    L: list[str] = []
    L.append(f"{PROGRAM} (버전 {VERSION}) — 결과 요약")
    L.append(f"실행 {res['started']} ~ {res['finished']} · 상태: {res['status']}" + (f" · {res['status_detail']}" if res["status_detail"] else ""))
    L.append(f"프로그램 SHA-256 {res['program_sha256']}" + (f" · 사본 {res['source_copy']}" if res.get("source_copy") else ""))
    L.append("")
    L.append("[실험 질문] 같은 시냅스로 양수 교정 신호 P 와 음수 교정 신호의 크기 N 을 모두 보내되, 그 표본에서 실제로 전달된 순전파 기여량")
    L.append("            |H_i·W_ji| 에 비례해 각각 전달하면 (A) V26 PN_gemm (B) · 표준 역전파 (C) 에 비해 정확도 · 학습 시간 · 교정 방향 · P·N 상쇄 ·")
    L.append("            수치 안정성이 어떻게 달라지는가. 오차 전달 규칙만 바꾸고 갱신식과 학습 조건은 통일했다. 신호 총량을 보존하도록 나누지 않는다.")
    for m in METHODS:
        L.append(f"  {label(m):<18} {RULES[m]}")
    L.append("  공통: 층마다 ① 갱신 전 W 로 이전 층 신호를 먼저 완성 ② W_l += (η_l/b)·(U_lᵀ·H_(l−1)) 를 dgemm 으로 Wᵀ 에 제자리 누적 (A·B: U = P − N, C: U = D).")
    L.append("        전달: A 는 실제 발화량 H_prev 를 곱함 · B·C 는 발화 여부 마스크 M 만. 갱신: 세 방식 모두 입력 H_(l−1) 을 한 번 곱함 (전달 규칙을 갱신식에 다시 곱하지 않음).")
    L.append("        편향·모멘텀·Adam·정규화·증폭·클리핑·부호 고정·가중치 감쇠·동결·총량 보존 나눗셈·시간 누적 흔적 없음.")
    L.append("  주의: A 와 B 의 차이에는 부호 처리 (음수 가중치에서 교환 대신 |W|) 와 발화량 적용 (마스크 대신 H_prev) 이 함께 들어 있다. 이 실험만으로는")
    L.append("        둘 중 어느 하나만의 효과라고 단정할 수 없다.")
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
            elif h.get("failure"):
                r.append(f"{h['status']} (배치 {h['failure']['batch']} · 멈출 때까지 {h['pure_ns'] / 1e9:.2f}초)" if h.get("pure_ns") is not None else h["status"])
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
        rows = [[rr["round"], rr["order"]] + [(f"{rr['methods'][m]['pure_ms_per_batch']:.4f} / {rr['methods'][m]['backward_ms_per_batch']:.4f}"
                                               if rr["methods"][m]["complete"] else
                                               f"불완전 (배치 {rr['methods'][m]['nonfinite']['batch']} 비유한 · 실행분 {rr['methods'][m]['pure_ms_per_batch']:.4f})")
                                              for m in METHODS] for rr in b["rounds"]]
        L += table(["라운드", "순서", "A", "B", "C"], rows)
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
        L += table(["방식", "정상 라운드", "순수 학습 중앙값", "Q1~Q3 (IQR)", "역방향·갱신 중앙값", "Q1~Q3 (IQR)", "순전파·출력 오차 중앙값", "라운드 끝 가중치 동일"], srows)
        L.append("  중앙값·사분위는 정상 (비유한 값 없이 끝난) 라운드만으로 계산했다. 라운드별·배치별 원자료는 benchmark.csv (ns · 상태 열) 에 있다.")
    # 측정 구간
    td = res["timing_definition"]
    L.append("\n[측정 구간] time.perf_counter_ns()")
    L.append(f"  t0 = {td['t0']} · t1 = {td['t1']} · t2 = {td['t2']}")
    L.append(f"  순전파 및 출력 오차 계산 = {td['forward']} · 역방향 전달 및 가중치 갱신 = {td['backward_update']} · 순수 학습 = {td['pure_train']}")
    L.append(f"  제외: {td['excluded']}.")
    L.append(f"  {EPOCHS} 에포크 합계는 완주한 방식만 계산한다. 멈춘 방식의 실행분 (멈춘 배치까지) 은 에포크별 표와 [발산·실패] 에 따로 있다.")
    tm = res["times_seconds"]
    L.append(f"  참고 (순수 학습 밖): 컴파일 {tm['compile_s']:.2f}초 · 검산 {tm['checks_s']:.2f}초 · 워밍업 {tm['warmup_s']:.2f}초 · 속도 측정 {tm['bench_s']:.2f}초 · "
             f"검증 평가 {tm['val_eval_s']:.2f}초 · 진단 {tm['diag_s']:.2f}초 · 발산 재현 {tm['replay_s']:.2f}초 · 테스트 {tm['test_eval_s']:.2f}초 · "
             f"프로그램 전체 {fmt_s(tm['program_elapsed'])}")
    L.append(f"  학습 루프 벽시계 (순수 학습 + 배치 추출 + 배치별 기록·유한성 검사·W 사본) 합계 {tm['train_loop_wall_s']:.2f}초")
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
        ir = fb["first_index_reference"]
        L.append(f"  첫 배치 (정답 {fb['correct']}/{fb['batch_n']}) 참고값 — 실제 계산값과 함께 기록 (대입하지 않음 · 절대 {REF_ATOL:g} + 상대 {REF_RTOL:g} 기준):")
        L.append(f"    첫 표본 인덱스 5 개: 요청서 {ir['reference']} · 계산 {ir['computed']} → {ir['status']}")
        for r in fb["references"]:
            L.append(f"    {r['name']}: 요청서 {r['reference']:.15g} · 계산 {r['computed']:.15g} · 절대 차 {fmt_g(r['abs_diff'])} → {r['status']}")
        if not fb["reference_applicable"]:
            L.append(f"    (공식 MNIST 가 아니라 참고값 대조는 적용하지 않음: {res['data']['standard_reason']})")
        fbc = res["checks"]["first_batch"]
        mx = {k: max([(c.get("max_abs_diff") or 0.0) for c in fbc if c["id"].startswith(k)] or [0.0]) for k in ("fb.A.P", "fb.A.N", "fb.A.W", "fb.A.net", "fb.BC.")}
        L.append(f"  A 대 간선별 기준 구현 (abs(H_prev·W) 를 간선마다 직접 계산) 최대 차: P {fmt_g(mx['fb.A.P'])} · N {fmt_g(mx['fb.A.N'])} · 갱신된 W1~W4 {fmt_g(mx['fb.A.W'])}"
                 f" · 순교정량 항등식 {fmt_g(mx['fb.A.net'])} · B·C 최대 차 {fmt_g(mx['fb.BC.'])}")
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
    L += batch_log_section(ex)
    L += failure_section(ex)
    L.append("\n[행렬곱 횟수 — 논리적 밀집 행렬곱, 한 배치당] 순전파 4 · 가중치 갱신 4 · 층간 역전달 A 6 / B 12 / C 3 → 합계 A 14 · B 20 · C 11.")
    L.append("  이 횟수만으로 실행 시간이나 실제 연산량 감소율을 추정하지 않는다. 밀집 BLAS 는 0 인 원소도 계산하고, 시간은 W1 갱신·순전파 같은 공통 비용과")
    L.append("  행렬 크기·메모리 접근·함수 호출 비용에 좌우된다. 위의 시간은 모두 실제 측정값이다.")
    L.append("\n[한계]")
    L.append(f"  · 한 seed · 한 번의 실행 · {EPOCHS} 에포크 · 이 컴퓨터 (CPU 단일 스레드 · float64) 에서 관찰한 결과다. 다른 seed·에포크 수·하드웨어로 일반화하지 않는다.")
    L.append("  · 시간은 같은 프로세스에서 순서를 돌려 가며 쟀지만 운영체제·캐시·전력 상태의 영향을 받는다. 작은 시간 차이는 측정 변동 범위 (속도 측정의 Q1~Q3) 와 함께 본다.")
    L.append("  · 정확도 차이는 단일 실행의 차이라 통계적 유의성을 판단하지 않았다.")
    L.append("  · B 와 C 는 수학적으로 같은 갱신이라 정확도가 거의 같아야 하며, 차이는 합산 순서·ReLU 경계에서 쌓인 부동소수점 차이다.")
    L.append(f"  · 진단은 검증 세트 앞 {DIAG_N} 장 한 묶음의 측정이다. 판정 기준 ({DIAG_EXPLODE:g} · {DIAG_SMALL:g}) 은 읽기 편의를 위한 경계이며 통계적 검정이 아니다.")
    L.append("  · A 와 B 의 차이는 부호 처리와 발화량 적용이 함께 바뀐 결과다. 어느 하나의 효과를 따로 보려면 둘 중 하나만 바꾼 비교가 따로 필요하다 (이 실행에는 없다).")
    L.append("  · 발산 재현은 마지막 100 배치 구간만 다시 계산한다. 그 이전의 원인 (예: 오래 누적된 가중치 성장) 은 batches.csv · signals.csv 의 추세로 본다.")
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
        say(f"\n[저장 위치 오류] {script_dir() / 'runs_v28'} 에 결과 폴더를 만들 수 없다 ({exc}). .py 를 쓰기 가능한 폴더로 옮겨 다시 실행한다.")
        return 1
    try:
        return ex.run()
    except KeyboardInterrupt:
        say("\n[중단] 저장 중 Ctrl+C — 결과 폴더에 일부만 남았을 수 있다.")
        return 1


def interactive_menu() -> int:
    say(f"\n{PROGRAM} {VERSION} — MNIST 단순 FCL (784 → 128 → 64 → 32 → 10) · 역방향 전달 규칙 비교")
    say("  1. MNIST 활동량 기반 P·N / 기존 V26 / 표준 BP 정확도·시간 비교 (Enter)")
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
