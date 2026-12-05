#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
고정된 C 의 IT 특징에서 출력층 SGD 와 활동 비율 TRACE 비교 — cortex_v15_frozen_it_head_trace_compare.py (버전 15.0.0)

[목적] v14 C (TRACE_V1_V2_V4_IT_BEST) 의 IT/L3 출력 146 개를 완전히 고정하고, 같은 raw 특징·같은 비영 초기 W·b = 0·같은 순열·배치·학습률·
  epoch·선택 기준에서 146 → 10 선형 head 의 W 갱신 규칙만 바꿔 비교한다. 피질 (V1/V2/V4/IT) 은 계산하지도 학습하지도 않는다.
  CE_SGD          : ΔW = η·(t − p)ᵀH / n                       Δb = η·mean(t − p)
  TRACE_RATIO     : ΔW[k,i] = η·mean_n[(t−p)[n,k]·H[n,i]·P[n,k,i]],  P = |W[k,i]·H[n,i]| / Σ_j |W[k,j]·H[n,j]| (표본·클래스마다, 분모 0 → 0)
                    Δb 는 CE_SGD 와 같다
  TRACE_RATIO_D146: 메뉴 2 에서만 추가하는 보조 조건 — TRACE_RATIO 의 ΔW 에 고정 배수 146 (bias 는 그대로). 규모 영향을 살피는 진단이며
                    정확한 norm matching 이나 검증된 최적 학습률이 아니다.
  같은 η 라도 실제 W 갱신 크기는 같지 않다 (P 가 146 개에 나뉜다). W:b 상대 학습 속도도 달라진다. 성능 차이를 배분 방향 하나의 효과로 단정하지 않는다.

[필수 패키지] Python 3.10 이상 · NumPy (자동 설치하지 않는다)            pip install numpy
  선택: Matplotlib (그림; 없으면 CSV·JSON·한국어 요약만)                   pip install matplotlib
  PyTorch·Pillow·MNIST·v14 소스·runs_v14.zip 은 필요 없다. 네트워크에 연결하지 않는다.

[입력] FIXED_C_IT_FEATURES_20261205.zip 을 풀어 나온 폴더 fixed_C_IT_features_20261205 (manifest.json · train/dev/test 특징·라벨·ID ·
  initial_head.npz · reference_C_head.npz · reference_C_probe_raw.npz · reference_results_after_selection.json). 폴더만 받는다 (ZIP 자동 해제 없음).
  기본 후보: C:\\Users\\ginok\\Documents\\Codex\\2026-10-28\\chatgpt-conversation-6aa2683a-e018-83e8-ba79\\outputs\\fixed_C_IT_features_20261205
  입력 폴더는 읽기만 한다. 결과는 이 .py 옆 runs_v15/ 의 새 run 폴더에 쓴다.

[PyCharm 에서 실행] 이 파일을 열고 Run → 메뉴 1 (Enter) → 특징 폴더 · 결과 폴더 · epoch · batch · η (Enter = 기본값) → 계획 표시 → Enter
  → 입력 검증 → CE_SGD · TRACE_RATIO 학습 (각 100 epoch) → 고정 재평가 · 공통 상태 진단 → selection_lock.json → test → summary_ko.txt 까지 한 번에.
  메뉴 2: 위 두 조건 + TRACE_RATIO_D146      메뉴 3: 빠른 동작 검사 (train 1,000 · dev 1,000 고정 부분집합, 2 epoch, test 미사용, SMOKE_ONLY)
  메뉴 4: 중단한 실행 이어하기    메뉴 5: 저장 결과 요약 보기    메뉴 6: 자체 검사 (--self-test 와 같다; 합성 자료)
  명령 줄 (보조): python cortex_v15_frozen_it_head_trace_compare.py --features <폴더> [--menu 1|2|3] [--out <폴더>] [--epochs N] [--batch N] [--eta X] [--yes]
                  --resume <run 폴더> · --summary <run 폴더> · --self-test

[중단과 재개] Ctrl+C 한 번: 진행 중 배치의 W·b 갱신을 마친 경계에서 모델·cursor·누적 지표·누적 시간을 함께 저장하고 멈춘다 (두 번: 즉시 멈춤).
  강제 종료여도 마지막 checkpoint (정기·epoch 끝) 부터 이어 간다 — 그 뒤의 작업 시간은 복원할 수 없다. 다시 Run → 메뉴 4 → run 폴더.
  소스·설정·입력 hash 가 다르면 이어 붙이지 않는다. 멈춰 있던 시간은 계산 시간에 넣지 않는다.

[주의] test (특징·라벨·참고 결과) 는 selection_lock.json 을 저장한 뒤에만 연다. 이 test 는 과거 실험과 자료 준비에서 이미 평가된 자료라 blind test 가 아니다.
  원래 C head (test 80.71%) 와 기존 C 판독기 (test 90.55%) 는 IMPORTED_REFERENCE 참고 결과이며 새 CE_SGD·TRACE_RATIO 의 결과가 아니다.

[개발 검증 기록 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것] (Linux 컨테이너 CPU · Python 3.13 · NumPy 2.5)
  한 것 — 실제 자료와 manifest 형식이 같은 합성 특징 폴더 (synthetic 표시) 로만:
   · 메뉴 6 자체 검사 17/17: CE_SGD gradient = float64 중앙 차분 · Σ_i P = 1 (S > 0)·P = 0 (S = 0)·정규화 축 · W = [1,1]·h = [1,3] 손계산 ·
     균등 P 에서 TRACE = SGD/D·D 배 = SGD·Δb 동일 · 음수 W/H 부호·W = 0·H = 0 · old snapshot·후보가 원본 불변 · 조각 합산 (상대 3e-16)·작은 마지막 배치 ·
     참고 결과 대조기 · 연속 = Ctrl+C 이어하기 = 정기 checkpoint 강제 종료 이어하기 (W·b 비트) · 모의 시계 (저장 시간 보존·pause 제외·중복 없음) ·
     잠금 전 test 거부·변조·잘못된 라벨·차원·설정 변경 거부 · 메뉴 3 (한글·공백·따옴표 경로)·Matplotlib 없이 완료 · import 부작용 없음
   · 실제 크기 합성 폴더 (50,000/10,000/10,000 × 146, 전달 패키지의 실제 initial_head.npz 사용): 메뉴 1 (이 CPU 에서 약 1분 40초) · 메뉴 2 (약 2분 45초) ·
     메뉴 3 · 실제 Ctrl+C → 메뉴 4 이어하기와 kill -9 → --resume 이 연속 실행과 같은 결과 · 참고 결과 불일치 시 경고·종료 코드 2 · 메뉴 5
  하지 못한 것: 실제 고정 C 특징 자료로 실행 (이 환경에 없음 — 별도 ZIP 미첨부) · 원래 C head 80.71%·판독기 90.55% 재현 확인 ·
   실제 reference_results_after_selection.json 의 구조 대조 (구조를 모름 — 지표 이름 규칙의 대조기는 합성 구조로만 검사했다) · Windows·PyCharm 화면
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

try:
    import numpy as np
except ImportError as _exc:                   # main() 에서 설치 방법을 안내한다 (import 만으로는 아무것도 하지 않는다)
    np = None  # type: ignore[assignment]
    _NUMPY_ERROR = str(_exc)
else:
    _NUMPY_ERROR = ""

VERSION = "15.0.0"
PROGRAM = "cortex_v15_frozen_it_head_trace_compare"

# ======================================================================
# 설정 (실행 화면의 epoch·batch·η 입력이 덮는다; 모든 비교 조건에 공통 적용)
# ======================================================================
SETTINGS: dict[str, Any] = {
    "epochs": 100, "batch_size": 16, "eta": 0.01,                       # 두 (세) 조건 공통. momentum·L2·clipping·표준화·조기 종료 없음
    "chunk": 0,                                                          # 0 = 배치 전체를 한 번에. >0 이면 표본 조각 합을 모아 실제 표본 수로 한 번 나눈다
    "smoke": {"train": 1000, "dev": 1000, "epochs": 2, "rng_tag": 3131},
    "anchor": {"per_class": 10, "batch_size": 16, "rng_tag": 4242},      # 공통 상태 진단 표본 (train 에서만, 학습 순열과 별도 RNG)
    "sampled": {"batches": 2, "rng_tag": 5151},                          # epoch 끝 상태에서 잰 '실제 규칙' 규모·P 집중도 (sampled 표시)
    "save": {"every_batches": 1000, "min_seconds": 30.0},               # 정기 checkpoint (epoch 끝에는 항상 저장)
    "tolerance": {"reference_ce_abs": 1e-6, "chunk_rel": 1e-12},        # 참고 결과 CE 허용 · 조각 합산 허용 (자체 검사)
}

FEATURE_DIM = 146
N_CLASSES = 10
SPLITS = ("train", "dev", "test")
CONDS_BASE = ("CE_SGD", "TRACE_RATIO")
COND_D146 = "TRACE_RATIO_D146"
ALL_CONDS = CONDS_BASE + (COND_D146,)
RULE_KO = {"CE_SGD": "정확한 CE gradient (ΔW = η·δᵀH/n)", "TRACE_RATIO": "활동 비율 P 를 곱한 교정 (ΔW = η·mean(δ·H·P))",
           COND_D146: "TRACE_RATIO × 146 (보조, 고정 배수; bias 제외)"}
MANIFEST_FORMAT = "cortex_v15/fixed_C_features/1"
EXPECTED_FEATURE_STATE, EXPECTED_FEATURE_LAYER = "TRACE_V1_V2_V4_IT_BEST", "IT/L3"
EXPECTED_SOURCE = {"run": "run_20261202_212654",
                   "source_sha256": "524b7971efeed549d6924d2fa67e235cda57504f61ceca76f53fe0635fabaa73",
                   "C_params_sha256": "dd85f3738e728f36610992c10e187750f9112386fd11a3d7c31df76a0e8f0e54"}
EXPECTED_N = {"train": 50000, "dev": 10000, "test": 10000}
EXPECTED_MANIFEST_SHA256 = "ec506d3ffebc0893ef275bc14e85ebdf8020f503011131d61dac459be41e7b09"   # 전달 패키지에 적힌 자료 manifest (참고 대조)
REFERENCE_TEST_ACC_PCT = {"C_head": 80.71, "C_probe_raw": 90.55}                                 # 전달 문서의 참고 점수 (소수 둘째 자리)
DEFAULT_FEATURES = r"C:\Users\ginok\Documents\Codex\2026-10-28\chatgpt-conversation-6aa2683a-e018-83e8-ba79\outputs\fixed_C_IT_features_20261205"
DATA_FILES = {s: {"features": f"{s}_features.npy", "labels": f"{s}_labels.npy", "ids": f"{s}_ids.npy"} for s in SPLITS}
HEAD_FILES = ("initial_head.npz", "reference_C_head.npz", "reference_C_probe_raw.npz")
REF_RESULTS_FILE = "reference_results_after_selection.json"
RUN_FORMAT, STATE_FORMAT = "cortex_v15/run_config/1", "cortex_v15/state/1"


# ======================================================================
# 공통 도구
# ======================================================================
class V15Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류 (원인과 할 일을 담는다)."""


class InputError(V15Error):
    pass


class IntegrityError(V15Error):
    pass


class NumericalError(V15Error):
    pass


class Interrupted(Exception):
    """Ctrl+C: 안전한 경계에서 저장한 뒤 멈춤."""


def say(msg: str = "") -> None:
    print(msg, flush=True)


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_array(*arrays: Any) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(f"{a.dtype.str}|{a.shape}|".encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def head_sha(W: np.ndarray, b: np.ndarray) -> str:
    return sha256_array(np.asarray(W, np.float64), np.asarray(b, np.float64))


def json_ready(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): json_ready(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_ready(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    if np is not None and isinstance(o, np.ndarray):
        return json_ready(o.tolist())
    if isinstance(o, bool) or (np is not None and isinstance(o, np.bool_)):
        return bool(o)
    if np is not None and isinstance(o, np.integer):
        return int(o)
    if isinstance(o, float) or (np is not None and isinstance(o, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def dumps(o: Any, indent: int | None = 2) -> str:
    return json.dumps(json_ready(o), ensure_ascii=False, indent=indent)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """임시 파일에 쓰고 fsync 한 뒤 os.replace (Windows 의 일시적 파일 잠금은 몇 번 다시 시도한다)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        for k in range(8):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if k == 7:
                    raise
                time.sleep(0.25 * (k + 1))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def write_json(path: Path, obj: Any) -> None:
    atomic_write_bytes(Path(path), dumps(obj).encode("utf-8"))


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_npz(path: Path, arrays: dict[str, Any], meta: dict[str, Any] | None = None) -> None:
    """배열 + (선택) 상태 JSON 을 한 파일에 원자적으로 저장 (배열과 상태가 서로 다른 시점의 것이 될 수 없다)."""
    buf = io.BytesIO()
    payload = {k: np.asarray(v) for k, v in arrays.items()}
    if meta is not None:
        payload["__meta__"] = np.frombuffer(dumps(meta, indent=None).encode("utf-8"), np.uint8)
    np.savez(buf, **payload)
    atomic_write_bytes(Path(path), buf.getvalue())


def load_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any] | None]:
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    except Exception as exc:                                    # noqa: BLE001 — 손상된 파일을 정상 상태로 읽지 않는다
        raise IntegrityError(f"{path} 를 읽을 수 없다 (손상되었거나 다른 형식): {type(exc).__name__}: {exc}") from exc
    meta = None
    if "__meta__" in arrays:
        meta = json.loads(bytes(arrays.pop("__meta__")).decode("utf-8"))
    return arrays, meta


def write_csv(path: Path, rows: Sequence[dict[str, Any]], cols: Sequence[str] | None = None) -> None:
    cols = list(cols) if cols else list(dict.fromkeys(k for r in rows for k in r))
    out = io.StringIO()
    out.write(",".join(cols) + "\n")
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            if v is None:
                cells.append("")
            elif isinstance(v, float):
                cells.append(f"{v:.10g}")
            else:
                s = str(v)
                cells.append('"' + s.replace('"', '""') + '"' if ("," in s or '"' in s or "\n" in s) else s)
        out.write(",".join(cells) + "\n")
    atomic_write_bytes(Path(path), out.getvalue().encode("utf-8"))


def clean_user_path(raw: Any) -> Path:
    """탐색기·PyCharm 에서 복사한 경로: 앞뒤 공백·따옴표·보이지 않는 방향 문자를 지우고 ~·환경변수를 푼다 (한글·공백 경로 그대로)."""
    s = str(raw).strip().strip("\u202a\u202b\u202c\u202d\u202e\ufeff").strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1].strip()
    if not s:
        raise V15Error("빈 경로다.")
    return Path(os.path.expandvars(os.path.expanduser(s)))


def ensure_dir(p: Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    probe = p / f".write_probe_{os.getpid()}_{time.time_ns()}"
    try:
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        raise V15Error(f"폴더에 쓸 수 없다: {p} ({exc})") from exc
    return p.resolve()


def program_sha() -> str:
    try:
        return sha256_file(Path(__file__))
    except OSError:
        return "unknown"


def fmt_pct(x: Any) -> str:
    return "-" if x is None else f"{100.0 * float(x):.2f}%"


def fmt_f(x: Any, nd: int = 4) -> str:
    if x is None:
        return "-"
    x = float(x)
    if x != 0.0 and (abs(x) < 10 ** (-nd) or abs(x) >= 1e6):
        return f"{x:.{max(1, nd - 1)}e}"
    return f"{x:.{nd}f}"


def fmt_s(sec: Any) -> str:
    if sec is None:
        return "-"
    sec = float(sec)
    if sec < 120:
        return f"{sec:.1f}초"
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}시간 {m}분 {s}초" if h else f"{m}분 {s}초"


class StopFlag:
    """Ctrl+C 첫 번째: 진행 중 배치를 마친 경계에서 저장하고 멈추도록 표시만 한다. 두 번째: 즉시 KeyboardInterrupt.
    critical() 안 (갱신 적용·저장 도중) 에서는 즉시 중단을 미뤘다가 끝에서 일으킨다 (반쯤 적용된 상태를 만들지 않는다)."""

    def __init__(self) -> None:
        self.requested = False
        self._old: Any = None
        self._in_critical = 0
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
            if self._in_critical:
                self._pending = True
                return
            raise KeyboardInterrupt
        self.requested = True
        say("\n[중단 요청] 진행 중 배치를 마친 경계에서 저장하고 멈춘다. 한 번 더 누르면 즉시 멈춘다 (마지막 저장 지점은 그대로).")

    @contextlib.contextmanager
    def critical(self) -> Iterator[None]:
        self._in_critical += 1
        try:
            yield
        finally:
            self._in_critical -= 1
            if not self._in_critical and self._pending:
                self._pending = False
                raise KeyboardInterrupt

    def __exit__(self, *exc: Any) -> None:
        if self._installed:
            signal.signal(signal.SIGINT, self._old)


_NULL_STOP = StopFlag()


class Meter:
    """계산 시간 계측기. 측정 구간은 tick() 사이의 경과이며, 저장할 때마다 누적에 더하고 기준점을 옮긴다 (중복 누적 없음).
    재개하면 새 기준점에서 시작하므로 멈춰 있던 시간 (pause) 은 들어가지 않는다. clock 은 자체 검사에서 모의 시계로 바꾼다."""

    def __init__(self, clock: Callable[[], float] | None = None):
        self.clock = clock or time.perf_counter
        self.mark = self.clock()

    def lap(self) -> float:
        now = self.clock()
        dt, self.mark = max(0.0, now - self.mark), now
        return dt

    def reset(self) -> None:
        self.mark = self.clock()


# ======================================================================
# 입력 어댑터: fixed_C_IT_features 폴더 (manifest 형식 cortex_v15/fixed_C_features/1) 만 받는다.
#   잠금 전: manifest · train/dev 본문 (크기·SHA256·NPY 머리·유한값·라벨 범위·행 수·ID) · test 는 존재·크기·NPY 머리·ID 메타데이터만.
#   잠금 뒤: test 특징·라벨 본문과 SHA256, 참고 head, reference_results_after_selection.json.
#   특징을 다시 정렬·표준화·정규화·잘라 맞추지 않는다. 읽기 전용 memmap 으로 열고 계산할 배치만 float64 로 바꾼다.
# ======================================================================
class Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.fails: list[str] = []

    def __call__(self, cid: str, ok: Any, detail: str, required: bool = True) -> bool:
        self.items.append({"id": cid, "ok": bool(ok), "required": required, "detail": detail})
        if not ok and required:
            self.fails.append(f"[{cid}] {detail}")
        return bool(ok)

    def stop_if_failed(self, what: str) -> None:
        if self.fails:
            raise InputError(f"{what} 실패 — 조용히 맞춰 읽지 않고 멈춘다:\n  " + "\n  ".join(self.fails))


def npy_header(path: Path) -> dict[str, Any]:
    """NPY 머리만 읽는다 (본문을 읽지 않는다): shape · dtype · fortran_order · 본문 시작 위치 · 예상 파일 크기."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise IntegrityError(f"{path.name}: 지원하지 않는 NPY 판 {version}")
        offset = f.tell()
    if dtype.hasobject:
        raise IntegrityError(f"{path.name}: object dtype NPY 는 읽지 않는다 (allow_pickle=False).")
    return {"shape": [int(s) for s in shape], "dtype": dtype.name, "fortran_order": bool(fortran), "offset": int(offset),
            "expected_bytes": int(offset + int(np.prod(shape, dtype=np.int64)) * dtype.itemsize)}


def head_arrays(arrays: dict[str, np.ndarray], label: str) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """head NPZ 의 W [10,146] 과 b [10]. 이름이 W·b 이면 그대로, 아니면 모양이 정확히 하나씩 맞는 배열만 받는다 (추정으로 다른 형식을 받지 않는다)."""
    if "W" in arrays and "b" in arrays:
        names = {"W": "W", "b": "b"}
    else:
        w_c = [k for k, v in arrays.items() if tuple(v.shape) == (N_CLASSES, FEATURE_DIM)]
        b_c = [k for k, v in arrays.items() if tuple(v.shape) == (N_CLASSES,)]
        if len(w_c) != 1 or len(b_c) != 1:
            raise InputError(f"{label}: W [10,146] 과 b [10] 를 찾을 수 없다 (배열 {sorted((k, tuple(v.shape)) for k, v in arrays.items())}).")
        names = {"W": w_c[0], "b": b_c[0]}
    W, b = arrays[names["W"]], arrays[names["b"]]
    if tuple(W.shape) != (N_CLASSES, FEATURE_DIM) or tuple(b.shape) != (N_CLASSES,):
        raise InputError(f"{label}: 모양 W {W.shape} · b {b.shape} (기대 [10,146] · [10])")
    return W, b, names


class FeatureInput:
    def __init__(self, folder: Any, *, allow_synthetic: bool = False):
        self.dir = clean_user_path(folder)
        if not self.dir.is_dir():
            raise InputError(f"특징 폴더가 없다: {self.dir}")
        mp = self.dir / "manifest.json"
        if not mp.is_file():
            raise InputError(f"{self.dir} 에 manifest.json 이 없다. FIXED_C_IT_FEATURES_20261205.zip 을 푼 fixed_C_IT_features_20261205 폴더를 지정한다.")
        self.dir = self.dir.resolve()
        self.allow_synthetic = bool(allow_synthetic)
        self.man_sha = sha256_file(mp)
        self.man = read_json(mp)
        self.files = self.man.get("files") or {}
        self._test: dict[str, Any] | None = None

    def path(self, name: str) -> Path:
        return self.dir / name

    # ---------------------------------------------------------------- 잠금 전 검증
    def _check_npy(self, ck: Checks, name: str, shape: Sequence[int], dtype: str, body: bool) -> dict[str, Any]:
        p, ent = self.path(name), self.files.get(name) or {}
        rec: dict[str, Any] = {"file": name}
        if not ck(f"{name}.exists", p.is_file(), f"{name} 있음"):
            return rec
        size = int(p.stat().st_size)
        rec["bytes"] = size
        ck(f"{name}.bytes", size == ent.get("bytes"), f"{name} 크기 {size:,} (manifest {ent.get('bytes')})")
        ck(f"{name}.manifest_schema", list(ent.get("shape") or []) == list(shape) and ent.get("dtype") == dtype,
           f"{name} manifest shape {ent.get('shape')} · dtype {ent.get('dtype')} (기대 {list(shape)} · {dtype})")
        try:
            hd = npy_header(p)
        except (ValueError, IntegrityError, OSError) as exc:
            ck(f"{name}.header", False, f"{name} NPY 머리를 읽을 수 없다: {exc}")
            return rec
        rec["header"] = hd
        ck(f"{name}.header", hd["shape"] == list(shape) and hd["dtype"] == dtype and not hd["fortran_order"] and hd["expected_bytes"] == size,
           f"{name} NPY 머리 shape {hd['shape']} · {hd['dtype']} · C 순서 · 본문 크기 일치")
        if body:
            sha = sha256_file(p)
            rec["sha256"] = sha
            ck(f"{name}.sha256", sha == ent.get("sha256"), f"{name} 본문 SHA256 {sha[:16]}… (manifest {str(ent.get('sha256'))[:16]}…)")
        return rec

    def validate(self, *, smoke: dict[str, Any] | None = None) -> dict[str, Any]:
        """잠금 전 검증. 반환 ctx: train/dev memmap·라벨·ID·행 선택, 초기 head, 검사 목록 (test 본문은 담지 않는다)."""
        ck = Checks()
        t0 = time.perf_counter()
        m = self.man
        ck("manifest.format", m.get("format") == MANIFEST_FORMAT, f"형식 {m.get('format')!r} (기대 {MANIFEST_FORMAT})")
        ck("manifest.synthetic", self.allow_synthetic or not m.get("synthetic"), "합성 자료 표시 없음 (합성 자료는 자체 검사에서만 받는다)")
        ck("manifest.feature_state", m.get("feature_state") == EXPECTED_FEATURE_STATE and m.get("feature_layer") == EXPECTED_FEATURE_LAYER,
           f"특징 상태 {m.get('feature_state')} · 층 {m.get('feature_layer')} (기대 {EXPECTED_FEATURE_STATE} · {EXPECTED_FEATURE_LAYER})")
        ck("manifest.dim_classes", m.get("feature_dim") == FEATURE_DIM and list(m.get("classes") or []) == list(range(N_CLASSES)),
           f"차원 {m.get('feature_dim')} · 클래스 {m.get('classes')}")
        ck("manifest.raw", m.get("features_standardized") is False and m.get("feature_dtype") == "float32",
           f"raw 특징 (features_standardized = {m.get('features_standardized')!r}) · {m.get('feature_dtype')}")
        n = m.get("n") or {}
        ck("manifest.n", all(isinstance(n.get(s), int) and n[s] > 0 for s in SPLITS) and (self.allow_synthetic or n == EXPECTED_N),
           f"행 수 {n} (기대 {EXPECTED_N})")
        ck("manifest.seed", isinstance(m.get("seed"), int), f"seed {m.get('seed')!r}")
        src = m.get("source") or {}
        ck("manifest.source", all(src.get(k) == v for k, v in EXPECTED_SOURCE.items()),
           "원본 snapshot: " + " · ".join(f"{k} {str(src.get(k))[:16]}" for k in EXPECTED_SOURCE))
        need = [f for s in SPLITS for f in DATA_FILES[s].values()] + list(HEAD_FILES) + [REF_RESULTS_FILE]
        miss = [f for f in need if f not in self.files or "sha256" not in (self.files.get(f) or {}) or "bytes" not in (self.files.get(f) or {})]
        ck("manifest.files", not miss, f"manifest 의 파일 기록 {len(need) - len(miss)}/{len(need)}" + (f" — 없음: {miss}" if miss else ""))
        ck("manifest.known_package", self.man_sha == EXPECTED_MANIFEST_SHA256,
           f"manifest SHA256 {self.man_sha[:16]}… = 전달 패키지 기록 {EXPECTED_MANIFEST_SHA256[:16]}… (참고)", required=False)
        ck.stop_if_failed("manifest 검증")
        seed = int(m["seed"])
        recs: dict[str, Any] = {}
        data: dict[str, dict[str, Any]] = {}
        for s in ("train", "dev"):
            ns = int(n[s])
            fs = DATA_FILES[s]
            recs[fs["features"]] = self._check_npy(ck, fs["features"], (ns, FEATURE_DIM), "float32", True)
            recs[fs["labels"]] = self._check_npy(ck, fs["labels"], (ns,), "int64", True)
            recs[fs["ids"]] = self._check_npy(ck, fs["ids"], (ns, 2), "int64", True)
        recs[DATA_FILES["test"]["ids"]] = self._check_npy(ck, DATA_FILES["test"]["ids"], (int(n["test"]), 2), "int64", True)
        for kind in ("features", "labels"):
            shp = (int(n["test"]), FEATURE_DIM) if kind == "features" else (int(n["test"]),)
            recs[DATA_FILES["test"][kind]] = self._check_npy(ck, DATA_FILES["test"][kind], shp, "float32" if kind == "features" else "int64", False)
        for name in HEAD_FILES:
            p, ent = self.path(name), self.files.get(name) or {}
            if ck(f"{name}.exists", p.is_file(), f"{name} 있음"):
                sha = sha256_file(p)
                recs[name] = {"file": name, "bytes": int(p.stat().st_size), "sha256": sha}
                ck(f"{name}.sha256", sha == ent.get("sha256") and p.stat().st_size == ent.get("bytes"), f"{name} 크기·SHA256 = manifest")
        rp = self.path(REF_RESULTS_FILE)
        if ck(f"{REF_RESULTS_FILE}.exists", rp.is_file(), f"{REF_RESULTS_FILE} 있음 (본문은 잠금 뒤에 읽는다)"):
            recs[REF_RESULTS_FILE] = {"file": REF_RESULTS_FILE, "bytes": int(rp.stat().st_size)}
            ck(f"{REF_RESULTS_FILE}.bytes", rp.stat().st_size == (self.files.get(REF_RESULTS_FILE) or {}).get("bytes"), f"{REF_RESULTS_FILE} 크기 = manifest")
        ck.stop_if_failed("입력 파일 검증")
        for s in ("train", "dev"):
            fs = DATA_FILES[s]
            X = np.load(self.path(fs["features"]), mmap_mode="r", allow_pickle=False)
            y = np.asarray(np.load(self.path(fs["labels"]), mmap_mode="r", allow_pickle=False), np.int64).copy()
            ids = np.asarray(np.load(self.path(fs["ids"]), mmap_mode="r", allow_pickle=False), np.int64).copy()
            fin, mn, mx = True, math.inf, -math.inf
            for a0 in range(0, X.shape[0], 8192):
                blk = np.asarray(X[a0:a0 + 8192], np.float64)
                fin = fin and bool(np.isfinite(blk).all())
                if blk.size:
                    mn, mx = min(mn, float(blk.min())), max(mx, float(blk.max()))
            ck(f"{s}.finite", fin, f"{s} 특징 유한 (범위 {mn:.4g} ~ {mx:.4g})")
            ck(f"{s}.labels", len(y) == X.shape[0] and int(y.min()) >= 0 and int(y.max()) < N_CLASSES, f"{s} 라벨 범위 0~9 · 행 수 {len(y):,}")
            ck(f"{s}.ids_rows", ids.shape == (X.shape[0], 2), f"{s} ID 행 수 {ids.shape[0]:,} = 특징 {X.shape[0]:,}")
            key = ids[:, 0] * np.int64(1 << 32) + ids[:, 1]
            ck(f"{s}.ids_unique", len(np.unique(key)) == len(key), f"{s} (source, index) 중복 없음")
            ck(f"{s}.ids_range", int(ids[:, 1].min()) >= 0 and int(ids[:, 1].max()) < 60000 and len(np.unique(ids[:, 0])) == 1,
               f"{s} 원본 번호 0~59,999 · source 하나 ({np.unique(ids[:, 0]).tolist()})")
            data[s] = {"X": X, "y": y, "ids": ids, "key": key, "min": mn, "max": mx}
        tid = np.asarray(np.load(self.path(DATA_FILES["test"]["ids"]), mmap_mode="r", allow_pickle=False), np.int64).copy()
        ck("split.train_dev_disjoint", np.intersect1d(data["train"]["key"], data["dev"]["key"]).size == 0, "train ∩ dev = ∅ ((source, index) 쌍)")
        ck("split.train_dev_same_source", np.array_equal(np.unique(data["train"]["ids"][:, 0]), np.unique(data["dev"]["ids"][:, 0])),
           "train·dev 는 같은 source (공식 train)")
        tkey = tid[:, 0] * np.int64(1 << 32) + tid[:, 1]
        ck("split.test_ids", len(np.unique(tkey)) == len(tkey) and len(np.unique(tid[:, 0])) == 1 and int(tid[:, 1].min()) >= 0
           and int(tid[:, 1].max()) < 10000 and not np.isin(np.unique(tid[:, 0]), np.unique(data["train"]["ids"][:, 0])).any(),
           "test ID: 중복 없음 · source 하나 (train 과 다름: 같은 숫자 index 를 같은 표본으로 보지 않는다) · 번호 0~9,999 (ID 메타데이터만)")
        ck.stop_if_failed("train/dev 본문 검증")
        arrs, _meta = load_npz(self.path("initial_head.npz"))
        W0, b0, names = head_arrays(arrs, "initial_head.npz")
        ck("initial.dtype", W0.dtype == np.float64 and b0.dtype == np.float64, f"초기 head dtype W {W0.dtype} · b {b0.dtype} (float64)")
        ck("initial.finite", bool(np.isfinite(W0).all() and np.isfinite(b0).all()), "초기 W·b 유한")
        ck("initial.W_nonzero", bool((W0 != 0).all()), f"초기 W 모두 비영 (0 인 칸 {int((W0 == 0).sum())})")
        ck("initial.b_zero", bool((b0 == 0).all()), "초기 b = 0")
        ck.stop_if_failed("초기 head 검증 (잘못된 초기값을 난수로 바꾸지 않는다)")
        rows = {s: np.arange(len(data[s]["y"]), dtype=np.int64) for s in ("train", "dev")}
        if smoke:
            for k, s in enumerate(("train", "dev")):
                y = data[s]["y"]
                rng = np.random.default_rng([seed, int(SETTINGS["smoke"]["rng_tag"]), k])
                want = min(int(smoke[s]), len(y))
                per = want // N_CLASSES
                pick = [np.sort(rng.permutation(np.flatnonzero(y == c))[:per]) for c in range(N_CLASSES)]
                sel = np.sort(np.concatenate(pick))
                if len(sel) < want:
                    rest = np.setdiff1d(np.arange(len(y)), sel)
                    sel = np.sort(np.concatenate([sel, rng.permutation(rest)[:want - len(sel)]]))
                rows[s] = sel.astype(np.int64)
        W0, b0 = np.array(W0, np.float64), np.array(b0, np.float64)
        input_id = sha256_text(dumps({"manifest_sha256": self.man_sha, "files": {k: v.get("sha256") for k, v in recs.items()},
                                      "rows": {s: sha256_array(r) for s, r in rows.items()} if smoke else None}, indent=None))
        say(f"  입력 검증 통과 ({time.perf_counter() - t0:.1f}초): 필수 {sum(1 for c in ck.items if c['required'])} 개 · 참고 "
            f"{sum(1 for c in ck.items if not c['required'])} 개 (manifest {'= 전달 패키지 기록' if self.man_sha == EXPECTED_MANIFEST_SHA256 else '≠ 전달 패키지 기록 (참고)'})")
        return {"seed": seed, "n": {s: int(n[s]) for s in SPLITS}, "data": data, "rows": rows, "W0": W0, "b0": b0, "initial_names": names,
                "initial_sha256": head_sha(W0, b0), "files": recs, "checks": ck.items, "manifest": m, "manifest_sha256": self.man_sha,
                "input_id": input_id, "smoke": smoke, "synthetic": bool(m.get("synthetic"))}

    # ---------------------------------------------------------------- 잠금 뒤
    def unlock_test(self) -> dict[str, Any]:
        """selection lock 뒤에만 부른다: test 특징·라벨 크기·NPY 머리·SHA256·유한값·라벨 범위·ID 행 수."""
        if self._test is not None:
            return self._test
        ck = Checks()
        n = int(self.man["n"]["test"])
        fs = DATA_FILES["test"]
        self._check_npy(ck, fs["features"], (n, FEATURE_DIM), "float32", True)
        self._check_npy(ck, fs["labels"], (n,), "int64", True)
        ck.stop_if_failed("test 파일 검증 (잠금 뒤)")
        X = np.load(self.path(fs["features"]), mmap_mode="r", allow_pickle=False)
        y = np.asarray(np.load(self.path(fs["labels"]), mmap_mode="r", allow_pickle=False), np.int64).copy()
        fin = all(bool(np.isfinite(np.asarray(X[a0:a0 + 8192], np.float64)).all()) for a0 in range(0, n, 8192))
        ck("test.finite", fin, "test 특징 유한")
        ck("test.labels", len(y) == n and int(y.min()) >= 0 and int(y.max()) < N_CLASSES, "test 라벨 범위 0~9 · 행 수")
        ck.stop_if_failed("test 본문 검증 (잠금 뒤)")
        self._test = {"X": X, "y": y, "checks": ck.items}
        return self._test

    def reference_head(self, name: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        p = self.path(name)
        sha = sha256_file(p)
        if sha != (self.files.get(name) or {}).get("sha256"):
            raise IntegrityError(f"{name} 의 SHA256 이 manifest 와 다르다.")
        arrs, _m = load_npz(p)
        W, b, names = head_arrays(arrs, name)
        if not (np.isfinite(W).all() and np.isfinite(b).all()):
            raise InputError(f"{name}: W·b 에 NaN/Inf")
        return np.asarray(W, np.float64), np.asarray(b, np.float64), {"sha256": sha, "arrays": names, "head_sha256": head_sha(W, b)}

    def reference_results(self) -> tuple[Any, str]:
        p = self.path(REF_RESULTS_FILE)
        sha = sha256_file(p)
        if sha != (self.files.get(REF_RESULTS_FILE) or {}).get("sha256"):
            raise IntegrityError(f"{REF_RESULTS_FILE} 의 SHA256 이 manifest 와 다르다.")
        return read_json(p), sha


# ======================================================================
# 146 → 10 선형 head (CPU float64, NumPy). 순방향은 모든 조건이 같다. 갱신은 명시적 식 (자동 미분 없음).
#   모든 p · δ · P · ΔW · Δb 는 같은 갱신 전 W·b 로 계산하고, W 와 b 를 함께 적용한다.
#   표본 조각 (chunk) 을 쓰면 조각마다 합만 모으고 실제 표본 수로 한 번 나눈다 (조각마다 갱신하지 않는다).
# ======================================================================
def head_forward(W: np.ndarray, b: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z = H Wᵀ + b, logp = (z − max) − log Σ exp(z − max), p = exp(logp) (요청서의 식 그대로)."""
    with np.errstate(invalid="ignore", over="ignore"):
        z = H @ W.T + b
    if not np.isfinite(z).all():
        raise NumericalError("출력층 logit 에 NaN/Inf 가 있다 (특징 또는 W·b 가 비유한).")
    zs = z - z.max(axis=1, keepdims=True)
    logp = zs - np.log(np.exp(zs).sum(axis=1, keepdims=True))
    return z, logp, np.exp(logp)


def onehot(y: np.ndarray) -> np.ndarray:
    return np.eye(N_CLASSES, dtype=np.float64)[np.asarray(y, np.int64)]


def ratio_P(W: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P[n,k,i] = |W[k,i]·H[n,i]| / Σ_j |W[k,j]·H[n,j]| — 표본·클래스마다 146 개 incoming 의 합으로 나눈다 (분모 0 → P 전체 0).
    배치·10 클래스·전체 간선 방향으로 정규화하지 않는다. bias 는 분모에 넣지 않는다. epsilon·floor·균등 대체를 쓰지 않는다."""
    score = np.abs(W[None, :, :] * H[:, None, :])
    S = score.sum(axis=2, keepdims=True)
    P = np.divide(score, S, out=np.zeros_like(score), where=S > 0)
    return P, S[:, :, 0]


def rule_scale(rule: str, D: int) -> float:
    return float(D) if rule == COND_D146 else 1.0


def rule_sums(rule: str, W: np.ndarray, b: np.ndarray, H: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """한 조각의 합: Σ_n (W 교정), Σ_n δ, CE 합, 맞힌 수 (모두 같은 W·b 로). 평균은 호출한 쪽이 실제 표본 수로 한 번 나눈다."""
    z, logp, p = head_forward(W, b, H)
    delta = onehot(y) - p
    if rule == "CE_SGD":
        sW = delta.T @ H
    elif rule in ("TRACE_RATIO", COND_D146):
        P, _S = ratio_P(W, H)
        sW = (delta[:, :, None] * H[:, None, :] * P).sum(axis=0)
    else:
        raise V15Error(f"알 수 없는 규칙 {rule}")
    return {"sW": sW, "sb": delta.sum(axis=0), "ce_sum": float(-logp[np.arange(len(y)), y].sum()),
            "correct": int((z.argmax(axis=1) == y).sum()), "n": int(len(y))}


def candidate(rule: str, W: np.ndarray, b: np.ndarray, H: np.ndarray, y: np.ndarray, eta: float, chunk: int = 0) -> dict[str, Any]:
    """갱신 후보 (적용하지 않음). ΔW = η·scale·(ΣW 교정 / n), Δb = η·(Σδ / n). CE_SGD 는 요청서의 η·(δᵀH)/n 순서 그대로."""
    n = len(y)
    if n == 0:
        raise V15Error("빈 배치")
    parts = [(0, n)] if not chunk or chunk >= n else [(a, min(n, a + int(chunk))) for a in range(0, n, int(chunk))]
    acc: dict[str, Any] | None = None
    for a0, a1 in parts:
        r = rule_sums(rule, W, b, H[a0:a1], y[a0:a1])
        if acc is None:
            acc = r
        else:
            acc["sW"] = acc["sW"] + r["sW"]
            acc["sb"] = acc["sb"] + r["sb"]
            acc["ce_sum"] += r["ce_sum"]
            acc["correct"] += r["correct"]
            acc["n"] += r["n"]
    eta = float(eta)
    if rule == "CE_SGD":
        dW = eta * acc["sW"] / n
    else:
        dW = eta * rule_scale(rule, W.shape[1]) * (acc["sW"] / n)
    db = eta * (acc["sb"] / n)
    if not (np.isfinite(dW).all() and np.isfinite(db).all()):
        raise NumericalError(f"{rule} 갱신 후보에 NaN/Inf 가 있다 (이 배치를 적용하지 않는다).")
    return {"dW": dW, "db": db, "ce_sum": acc["ce_sum"], "correct": acc["correct"], "n": n}


def evaluate(W: np.ndarray, b: np.ndarray, X: Any, y: np.ndarray, rows: np.ndarray | None = None, B: int = 4096) -> dict[str, Any]:
    """고정 head 평가 (float64). 정확도 · 평균 CE · 혼동행렬 · 클래스별 recall."""
    idx = np.arange(len(y)) if rows is None else rows
    n, correct, ce = len(idx), 0, 0.0
    conf = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    for a0 in range(0, n, B):
        r = idx[a0:a0 + B]
        H = np.asarray(X[r], np.float64)
        yy = y[r]
        z, logp, _p = head_forward(W, b, H)
        pred = z.argmax(axis=1)
        correct += int((pred == yy).sum())
        ce += float(-logp[np.arange(len(yy)), yy].sum())
        np.add.at(conf, (yy, pred), 1)
    rec = conf.diagonal() / np.maximum(conf.sum(axis=1), 1)
    return {"n": n, "correct": correct, "accuracy": correct / n if n else None, "ce": ce / n if n else None, "confusion": conf.tolist(),
            "recall_by_class": rec.tolist()}


def epoch_permutation_main(seed: int, epoch: int, n: int) -> np.ndarray:
    """학습 순서 (v12·v13·v14 와 같다): default_rng([seed, 1010, epoch(1부터), 11]).permutation(n). 모든 조건이 같은 순열을 쓴다."""
    return np.random.default_rng([int(seed), 1010, int(epoch), 11]).permutation(int(n))


def better(acc: float | None, ce: float, best: dict[str, Any] | None, acc_key: str = "dev_accuracy", ce_key: str = "dev_ce") -> bool:
    """dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 쪽 (나중 것은 엄격히 좋아야 한다)."""
    if best is None:
        return True
    if acc is None:
        return False
    return acc > best[acc_key] or (acc == best[acc_key] and ce < best[ce_key])


# ---------------------------------------------------------------------- P 집중도 · 후보 규모 진단 (학습 갱신에 쓰지 않는다)
def p_stats_sums(W: np.ndarray, H: np.ndarray) -> dict[str, Any]:
    """P 분모 0 · 클래스별 max(P) · entropy · 유효 입력 수 1/ΣP² (S > 0 만) 의 합과 특징별 배분 비중 합 (표본 수로 나중에 나눈다)."""
    P, S = ratio_P(W, H)
    pos = S > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(P > 0, P * np.log(P), 0.0).sum(axis=2)
        eff = np.where(pos, 1.0 / np.where(pos, (P * P).sum(axis=2), 1.0), 0.0)
    return {"n_pairs": int(S.size), "n_zero_S": int((~pos).sum()), "max_sum_by_class": np.where(pos, P.max(axis=2), 0.0).sum(axis=0),
            "pos_by_class": pos.sum(axis=0), "entropy_sum": float(ent[pos].sum()), "eff_sum": float(eff[pos].sum()), "n_pos": int(pos.sum()),
            "share_sum_by_feature": P.sum(axis=(0, 1)), "share_pairs": int(pos.sum())}


def merge_sums(a: dict[str, Any] | None, b_: dict[str, Any]) -> dict[str, Any]:
    if a is None:
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b_.items()}
    return {k: a[k] + b_[k] for k in a}


def p_stats_final(s: dict[str, Any], W: np.ndarray) -> dict[str, Any]:
    npos = max(1, s["n_pos"])
    return {"zero_denominator_frac": s["n_zero_S"] / max(1, s["n_pairs"]),
            "mean_max_P_by_class": (s["max_sum_by_class"] / np.maximum(s["pos_by_class"], 1)).tolist(),
            "mean_max_P": float(s["max_sum_by_class"].sum() / npos), "mean_entropy": s["entropy_sum"] / npos,
            "entropy_uniform": math.log(W.shape[1]), "mean_effective_inputs": s["eff_sum"] / npos, "n_inputs": int(W.shape[1]),
            "W_zero_frac": float((W == 0).mean()), "n_W_zero": int((W == 0).sum())}


def vec_stats(dW: np.ndarray, db: np.ndarray) -> dict[str, Any]:
    nW, nb = float(np.linalg.norm(dW)), float(np.linalg.norm(db))
    return {"dW_norm": nW, "dW_rms": float(np.sqrt(np.mean(dW * dW))), "dW_mean_abs": float(np.mean(np.abs(dW))), "dW_zero_frac": float(np.mean(dW == 0)),
            "db_norm": nb, "dW_over_db": (nW / nb) if nb > 0 else None}


def cosine(a: np.ndarray, b_: np.ndarray) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b_))
    return float((a.ravel() @ b_.ravel()) / (na * nb)) if na > 0 and nb > 0 else None


# ======================================================================
# 조건 학습 (CE_SGD · TRACE_RATIO · TRACE_RATIO_D146). 모든 조건: 같은 초기 head 의 독립 복사본, 같은 순열·배치·η·epoch, 조기 종료 없음.
#   last.npz = 마지막 일관 상태 (W·b + 상태 JSON: epoch·다음 batch cursor·누적 지표·누적 시간·best·순열 hash, 원자적 저장)
#   best.npz = dev 선택 상태 (dev 정확도 최대 → CE 최소 → 이른 epoch, epoch 0 포함)
#   시간: 정기 checkpoint·정상 중단·epoch 끝 저장 직전에 계측기의 구간을 누적에 더해 모델·cursor 와 함께 저장한다.
# ======================================================================
def head_stats(W: np.ndarray, b: np.ndarray, W0: np.ndarray, b0: np.ndarray) -> dict[str, Any]:
    return {"W_dist_from_init": float(np.linalg.norm(W - W0)), "b_dist_from_init": float(np.linalg.norm(b - b0)),
            "W_norm": float(np.linalg.norm(W)), "W_abs_max": float(np.abs(W).max()), "W_sign_flipped_frac": float(np.mean(np.sign(W) != np.sign(W0))),
            "W_zero_frac": float(np.mean(W == 0)), "b_norm": float(np.linalg.norm(b))}


class CondTrainer:
    FORMAT = "cortex_v15/cond_last/1"

    def __init__(self, run: Any, cond: str):
        if cond not in ALL_CONDS:
            raise V15Error(f"알 수 없는 조건 {cond}")
        self.run, self.cond = run, cond
        self.dir = run.dir / f"cond_{cond}"
        S = run.S
        self.B, self.E, self.eta, self.chunk = int(S["batch_size"]), int(S["epochs"]), float(S["eta"]), int(S.get("chunk") or 0)
        self.st: dict[str, Any] = {}
        self.W = self.b = None
        self.meter = Meter(run.clock)

    # ---------------------------------------------------------------- 상태
    def _init_state(self) -> None:
        W0, b0 = self.run.initial_head()
        self.W, self.b = W0.copy(), b0.copy()
        self.st = {"format": self.FORMAT, "cond": self.cond, "rule_ko": RULE_KO[self.cond], "epoch": -1, "next_batch": 0, "acc": {}, "upd": {},
                   "best": None, "history": [], "seq": 0, "initial_head_sha256": head_sha(W0, b0), "time": {}, "ep_train_s": 0.0,
                   "perm_sha256_by_epoch": {}, "samples_seen": 0, "batches_done": 0, "events": [], "sessions": 0}

    def _load(self) -> None:
        p = self.dir / "last.npz"
        if not p.is_file():
            self._init_state()
            return
        arrays, meta = load_npz(p)
        if not meta or meta.get("format") != self.FORMAT or meta.get("cond") != self.cond:
            raise IntegrityError(f"{p} 는 이 조건의 학습 상태가 아니다.")
        self.W, self.b = np.asarray(arrays["W"], np.float64).copy(), np.asarray(arrays["b"], np.float64).copy()
        if head_sha(self.W, self.b) != meta.get("head_sha256"):
            raise IntegrityError(f"{p} 의 W·b 해시가 상태 기록과 다르다 (손상된 저장).")
        if meta.get("initial_head_sha256") != self.run.state["results"]["init"]["initial_head_sha256"]:
            raise IntegrityError(f"{p} 는 다른 초기 head 에서 시작한 상태다.")
        self.st = meta

    def _account(self, bucket: str) -> float:
        dt = self.meter.lap()
        t = self.st.setdefault("time", {})
        t[bucket] = float(t.get(bucket, 0.0)) + dt
        if bucket == "train_s":
            self.st["ep_train_s"] = float(self.st.get("ep_train_s", 0.0)) + dt
        return dt

    def save(self, bucket: str, new_best: bool = False) -> None:
        """구간 시간을 먼저 누적에 더한 뒤 (모델·cursor 와 같은 파일에) 원자적으로 저장한다. best 는 새 best 일 때만 먼저 쓴다."""
        with self.run.stop.critical():
            self._account(bucket)
            st = self.st
            st["seq"] = int(st.get("seq", 0)) + 1
            st["utc"] = utc_now()
            st["head_sha256"] = head_sha(self.W, self.b)
            if new_best:
                save_npz(self.dir / "best.npz", {"W": self.W, "b": self.b}, {"format": "cortex_v15/cond_best/1", "cond": self.cond, "best": st["best"]})
                write_json(self.dir / "best_state.json", {"format": "cortex_v15/cond_best/1", "cond": self.cond, "best": st["best"],
                                                         "rule_ko": "dev 정확도 최대 → 동률이면 CE 최소 → 다시 동률이면 이른 epoch (epoch 0 포함)."})
            save_npz(self.dir / "last.npz", {"W": self.W, "b": self.b}, st)
            write_json(self.dir / "last_state.json", {k: v for k, v in st.items() if k != "history"} | {"n_history": len(st.get("history", []))})
            write_json(self.dir / "history.json", {"format": "cortex_v15/cond_history/1", "cond": self.cond, "seq": st["seq"],
                                                   "head_sha256": st["head_sha256"], "history": st.get("history", [])})
            self.run.touch_session()
        self._account("save_s")

    # ---------------------------------------------------------------- epoch 끝
    def _sampled(self) -> dict[str, Any]:
        """epoch 끝 상태에서 고정된 소수 train 배치로 이 조건의 실제 규칙 후보 규모와 P 집중도 (적용하지 않음, sampled 표시)."""
        run = self.run
        X, y_all = run.split_data("train")
        sums = None
        Wsum = np.zeros_like(self.W)
        bsum = np.zeros_like(self.b)
        n = 0
        for ix in run.sampled_batches():
            H, y = np.asarray(X[ix], np.float64), y_all[ix]
            c = candidate(self.cond, self.W, self.b, H, y, self.eta)
            Wsum += c["dW"] * len(y)
            bsum += c["db"] * len(y)
            n += len(y)
            sums = merge_sums(sums, p_stats_sums(self.W, H))
        out = {"kind": "sampled", "n_samples": n, "note_ko": "이 조건 자신의 학습 경로 상태에서 잰 값 (공통 상태 비교가 아니다)"}
        out.update(vec_stats(Wsum / n, bsum / n))
        out.update({k: v for k, v in p_stats_final(sums, self.W).items() if k != "mean_max_P_by_class"})
        return out

    def _epoch_end(self, e: int, dev: dict[str, Any], train_s: float, dev_s: float, sampled: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        st = self.st
        a, u = st.get("acc") or {}, st.get("upd") or {}
        new_best = better(dev["accuracy"], dev["ce"], st.get("best"))
        if new_best:
            st["best"] = {"epoch": e, "dev_accuracy": dev["accuracy"], "dev_ce": dev["ce"], "dev_correct": dev["correct"],
                          "head_sha256": head_sha(self.W, self.b), "utc": utc_now()}
        t = st.setdefault("time", {})
        nb = int(u.get("n", 0))
        row = {"cond": self.cond, "epoch": e, "train_ce_running": (a["ce_sum"] / a["n"]) if a.get("n") else None,
               "train_accuracy_running": (a["correct"] / a["n"]) if a.get("n") else None, "train_n": int(a.get("n", 0)),
               "dev_accuracy": dev["accuracy"], "dev_ce": dev["ce"], "new_best": bool(new_best), "best_epoch": st["best"]["epoch"],
               "best_dev_accuracy_so_far": st["best"]["dev_accuracy"], "perm_sha256": st.get("perm_sha256_by_epoch", {}).get(str(e)),
               "upd_dW_norm_mean": (u["dW_norm_sum"] / nb) if nb else None, "upd_db_norm_mean": (u["db_norm_sum"] / nb) if nb else None,
               "upd_dW_rms_mean": math.sqrt(u["dW_sq_sum"] / (nb * self.W.size)) if nb else None,
               "upd_dW_over_db_mean": (u["ratio_sum"] / u["ratio_n"]) if u.get("ratio_n") else None,
               "epoch_train_s": round(train_s, 4), "epoch_dev_s": round(dev_s, 4), "cum_train_s": round(float(t.get("train_s", 0.0)), 4),
               "cum_dev_s": round(float(t.get("dev_s", 0.0)), 4), "samples_per_s": (a["n"] / train_s) if a.get("n") and train_s > 0 else None,
               "samples_seen": int(st.get("samples_seen", 0)), "utc": utc_now(), "sampled": sampled}
        row.update(head_stats(self.W, self.b, *self.run.initial_head()))
        st["history"].append(row)
        st["epoch"], st["next_batch"], st["acc"], st["upd"] = e, 0, {}, {}
        return row, new_best

    def _dev_eval(self) -> dict[str, Any]:
        X, y = self.run.split_data("dev")
        return evaluate(self.W, self.b, X, y)

    def _progress(self, row: dict[str, Any]) -> None:
        say(f"  [{self.cond}] epoch {row['epoch']}/{self.E} · train CE {fmt_f(row['train_ce_running'])} · 정확도 {fmt_pct(row['train_accuracy_running'])} "
            f"(진행 평균) | dev {fmt_pct(row['dev_accuracy'])} · CE {row['dev_ce']:.4f} | best epoch {row['best_epoch']}{' (새 최선)' if row['new_best'] else ''} | "
            f"||ΔW|| {fmt_f(row['upd_dW_norm_mean'], 3)} · ||Δb|| {fmt_f(row['upd_db_norm_mean'], 3)} | 학습+dev 누적 "
            f"{fmt_s(row['cum_train_s'] + row['cum_dev_s'])} | checkpoint {self.dir / 'last.npz'}")

    # ---------------------------------------------------------------- 실행
    def execute(self) -> dict[str, Any]:
        run = self.run
        ensure_dir(self.dir)
        self._load()
        self.meter.reset()                                                      # 재개: 멈춰 있던 시간은 넣지 않는다
        st = self.st
        st["sessions"] = int(st.get("sessions", 0)) + 1
        X, y_all = run.split_data("train")
        n = len(y_all)
        nb = int(math.ceil(n / self.B))
        say(f"\n[train] {self.cond}: {RULE_KO[self.cond]} · {self.E} epoch × {nb:,} 배치 (배치 {self.B}, η {self.eta}) · train {n:,}"
            + ("" if int(st["epoch"]) < 0 else f" — epoch {int(st['epoch']) + 1} 배치 {int(st['next_batch']) + 1} 부터 이어 간다"))
        if int(st["epoch"]) < 0:
            self._account("idle_s")
            dev = self._dev_eval()
            dev_s = self._account("dev_s")
            sampled = self._sampled()
            self._account("diag_s")
            row, nbst = self._epoch_end(0, dev, 0.0, dev_s, sampled)
            self.save("diag_s", nbst)
            self._progress(row)
        S = run.S["save"]
        every, min_s = int(S["every_batches"]), float(S["min_seconds"])
        t_save = t_prog = time.perf_counter()                                 # 저장·진행 표시 시점 결정은 실제 시계 (계측은 Meter)
        while int(st["epoch"]) < self.E:
            e = int(st["epoch"]) + 1
            perm = epoch_permutation_main(run.seed, e, n)
            st.setdefault("perm_sha256_by_epoch", {})[str(e)] = sha256_array(perm)
            for bi in range(int(st["next_batch"]), nb):
                idx = perm[bi * self.B:(bi + 1) * self.B]
                H, y = np.asarray(X[idx], np.float64), y_all[idx]
                try:
                    c = candidate(self.cond, self.W, self.b, H, y, self.eta, self.chunk)
                    Wn, bn = self.W + c["dW"], self.b + c["db"]
                    if not (np.isfinite(Wn).all() and np.isfinite(bn).all()):
                        raise NumericalError("갱신 뒤 W·b 에 NaN/Inf 가 생긴다 (이 배치를 적용하지 않는다).")
                except NumericalError as exc:
                    st.setdefault("events", []).append({"utc": utc_now(), "numerical_error": str(exc), "epoch": e, "batch": bi + 1})
                    self.save("train_s")
                    raise NumericalError(f"{self.cond} epoch {e} 배치 {bi + 1}: {exc} — 직전 일관 상태와 위치를 저장하고 멈춘다.") from None
                nW, nbn = float(np.linalg.norm(c["dW"])), float(np.linalg.norm(c["db"]))
                with run.stop.critical():                                       # W·b 함께 적용 (반쯤 적용된 상태를 남기지 않는다)
                    self.W, self.b = Wn, bn
                    a = st.setdefault("acc", {})
                    a["n"] = int(a.get("n", 0)) + len(y)
                    a["ce_sum"] = float(a.get("ce_sum", 0.0)) + c["ce_sum"]
                    a["correct"] = int(a.get("correct", 0)) + c["correct"]
                    u = st.setdefault("upd", {})
                    u["n"] = int(u.get("n", 0)) + 1
                    u["dW_norm_sum"] = float(u.get("dW_norm_sum", 0.0)) + nW
                    u["db_norm_sum"] = float(u.get("db_norm_sum", 0.0)) + nbn
                    u["dW_sq_sum"] = float(u.get("dW_sq_sum", 0.0)) + nW * nW
                    if nbn > 0:
                        u["ratio_sum"] = float(u.get("ratio_sum", 0.0)) + nW / nbn
                        u["ratio_n"] = int(u.get("ratio_n", 0)) + 1
                    st["next_batch"] = bi + 1
                    st["samples_seen"] = int(st.get("samples_seen", 0)) + len(y)
                    st["batches_done"] = int(st.get("batches_done", 0)) + 1
                if run.stop.requested:
                    self.save("train_s")
                    raise Interrupted(f"{self.cond} epoch {e} 배치 {bi + 1}/{nb} 에서 멈춤 (W·b 갱신 뒤 저장됨)")
                if bi + 1 < nb and (bi + 1) % every == 0 and time.perf_counter() - t_save >= min_s:
                    self.save("train_s")
                    t_save = time.perf_counter()
                if bi + 1 < nb and time.perf_counter() - t_prog >= 20.0:
                    hist = st.get("history") or []
                    say(f"    [{self.cond}] epoch {e}/{self.E} 배치 {bi + 1:,}/{nb:,} · 최근 dev {fmt_pct(hist[-1]['dev_accuracy']) if hist else '-'} · "
                        f"학습 누적 {fmt_s(float(st.get('time', {}).get('train_s', 0.0)))} (마지막 저장 기준) · checkpoint {self.dir / 'last.npz'}")
                    t_prog = time.perf_counter()
            self._account("train_s")
            train_s = float(st.pop("ep_train_s", 0.0))
            dev = self._dev_eval()
            dev_s = self._account("dev_s")
            sampled = self._sampled()
            self._account("diag_s")
            row, nbst = self._epoch_end(e, dev, train_s, dev_s, sampled)
            self.save("diag_s", nbst)
            t_save = t_prog = time.perf_counter()
            self._progress(row)
            if run.stop.requested and e < self.E:
                raise Interrupted(f"{self.cond} epoch {e} 평가·저장 뒤 멈춤")
        self.save("idle_s")
        b = st["best"]
        return {"cond": self.cond, "completed_epochs": int(st["epoch"]), "best_epoch": b["epoch"], "best_dev_accuracy": b["dev_accuracy"],
                "best_dev_ce": b["dev_ce"], "best_head_sha256": b["head_sha256"], "last_head_sha256": st["head_sha256"],
                "initial_head_sha256": st["initial_head_sha256"], "perm_sha256_by_epoch": st.get("perm_sha256_by_epoch"),
                "samples_seen": st.get("samples_seen"), "batches_done": st.get("batches_done"), "time": st.get("time"), "sessions": st.get("sessions")}


# ======================================================================
# 실행 하나 (run_<시각>/) 와 작업 스케줄러. 작업 ID 순서대로 진행하고 완료한 작업을 state.json 에 기록한다 (이어하기의 기준).
# ======================================================================
def plan_jobs(conds: Sequence[str], smoke: bool) -> list[dict[str, Any]]:
    J = [{"id": "validate_input", "status": "pending"}, {"id": "init", "status": "pending"}]
    J += [{"id": f"train:{c}", "status": "pending"} for c in conds]
    J += [{"id": "eval:INITIAL", "status": "pending"}] + [{"id": f"eval:{c}", "status": "pending"} for c in conds]
    J += [{"id": "diag", "status": "pending"}, {"id": "select_lock", "status": "pending"}, {"id": "test", "status": "pending"},
          {"id": "summary", "status": "pending"}]
    return J


class RowView:
    """train/dev 의 선택 행 (빠른 검사 부분집합) 을 0..n−1 위치로 읽는 얇은 보기. 원본 memmap 은 그대로 (읽기 전용)."""

    def __init__(self, X: Any, rows: np.ndarray):
        self.X, self.rows = X, rows
        self.shape = (len(rows), int(X.shape[1]))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: Any) -> Any:
        return self.X[self.rows[idx]]


def flatten_json(o: Any, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], Any]]:
    """dict 는 키를 따라 펼치고, list 는 값 하나로 둔다 (혼동행렬 등)."""
    if isinstance(o, dict):
        out: list[tuple[tuple[str, ...], Any]] = []
        for k, v in o.items():
            out += flatten_json(v, path + (str(k).lower(),))
        return out
    return [(path, o)]


def _split_of(path: tuple[str, ...]) -> str | None:
    found = set()
    for tok in path:
        for s in SPLITS:
            if tok == s or tok.startswith(s + "_") or tok.endswith("_" + s) or f"_{s}_" in tok:
                found.add(s)
    return found.pop() if len(found) == 1 else None


def _head_of(path: tuple[str, ...]) -> str | None:
    if any("probe" in t for t in path):
        return "C_probe_raw"
    if any("head" in t for t in path):
        return "C_head"
    return None


_SPL = r"(?:train|dev|test)"
_METRIC_RE = {"accuracy": re.compile(rf"(?:{_SPL}_)?(?:accuracy|acc)(?:_{_SPL})?(?:_pct|_percent)?"),
              "ce": re.compile(rf"(?:{_SPL}_)?(?:ce|cross_entropy|mean_ce)(?:_{_SPL})?"),
              "correct": re.compile(rf"(?:{_SPL}_)?(?:correct|n_correct)(?:_{_SPL})?"),
              "confusion": re.compile(rf"(?:{_SPL}_)?(?:confusion|confusion_matrix)(?:_{_SPL})?")}


def _metric_of(tok: str) -> str | None:
    """지표 이름이 정확히 이 형태일 때만 대조한다 (accuracy_delta·loss·objective 같은 다른 값을 정확도로 오인하지 않는다)."""
    for name, rx in _METRIC_RE.items():
        if rx.fullmatch(tok):
            return name
    return None


def _repr_tol(v: float) -> float:
    """JSON 에 적힌 소수 자릿수만큼의 반올림 허용 (예: 80.71 → 0.005, 0.8071 → 0.00005). 지수 표기·긴 자릿수는 사실상 정확히 일치."""
    r = repr(float(v))
    if "e" in r or "E" in r or "." not in r:
        return 1e-12
    return 0.5 * 10.0 ** (-len(r.split(".")[1])) + 1e-12


def compare_reference(ref: Any, ours: dict[str, dict[str, dict[str, Any]]], ce_tol: float) -> dict[str, Any]:
    """참고 결과 JSON 의 구조를 추정하지 않고, 경로에 head(probe)·분할·지표 이름이 함께 있는 값만 대조한다.
    정확도·맞힌 수·혼동행렬은 정확히 같아야 하고 (백분율로 적힌 정확도는 소수 둘째 자리 반올림 허용), CE 는 |차| ≤ ce_tol."""
    rows: list[dict[str, Any]] = []
    for path, v in flatten_json(ref):
        if not path:
            continue
        head, split, metric = _head_of(path), _split_of(path), _metric_of(path[-1])
        if head is None or split is None or metric is None:
            continue
        mine = (ours.get(head) or {}).get(split)
        if mine is None:
            continue
        r = {"path": "/".join(path), "head": head, "split": split, "metric": metric}
        if metric == "confusion":
            ok = isinstance(v, list) and v == mine["confusion"]
            r.update(ref_value="(10×10)", ours="(10×10)", match=ok)
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        elif metric == "accuracy":
            tol = _repr_tol(v)
            if 0.0 <= v <= 1.0:
                ok = abs(v - mine["accuracy"]) <= tol
                r.update(ref_value=v, ours=mine["accuracy"], match=ok, note=f"비율 (적힌 자릿수 반올림 허용 {tol:.1e})")
            elif v <= 100.0:
                ok = abs(v - 100.0 * mine["accuracy"]) <= tol
                r.update(ref_value=v, ours=100.0 * mine["accuracy"], match=ok, note=f"백분율 (적힌 자릿수 반올림 허용 {tol:.1e})")
            else:
                continue
        elif metric == "ce":
            tol = max(ce_tol, _repr_tol(v))
            ok = abs(v - mine["ce"]) <= tol
            r.update(ref_value=v, ours=mine["ce"], match=ok, note=f"|차| ≤ {tol:.1e}")
        else:
            ok = int(v) == int(mine["correct"])
            r.update(ref_value=v, ours=mine["correct"], match=ok)
        rows.append(r)
    found_test = {h: any(r["head"] == h and r["split"] == "test" and r["metric"] == "accuracy" for r in rows) for h in ("C_head", "C_probe_raw")}
    leaves = [{"path": "/".join(pth), "value": v} for pth, v in flatten_json(ref) if isinstance(v, (int, float)) and not isinstance(v, bool)][:300]
    mism = [r for r in rows if not r["match"]]
    status = "mismatch" if mism else ("verified" if all(found_test.values()) else "unverified")
    return {"status": status, "rows": rows, "n_compared": len(rows), "n_mismatch": len(mism), "test_accuracy_found": found_test,
            "reference_numeric_leaves": leaves,
            "rule_ko": "맞힌 수·혼동행렬은 정확히 일치, 정확도는 정확히 일치 (파일에 적힌 소수 자릿수만큼의 반올림만 허용), CE 는 |차| ≤ 허용값 "
                       "(기본 1e-6, 적힌 자릿수가 더 짧으면 그 반올림 폭). "
                       "경로에 head/probe · train/dev/test · 지표 이름이 함께 있는 값만 대조했다 (구조를 추정해 맞추지 않는다)."}


class Run:
    def __init__(self, run_dir: Path, cfg: dict[str, Any], state: dict[str, Any]):
        self.dir, self.cfg, self.state = Path(run_dir), cfg, state
        self.S = cfg["settings"]
        self.seed = int(cfg["seed"])
        self.smoke = bool(cfg.get("smoke"))
        self.conds = list(cfg["conditions"])
        self.inp: FeatureInput | None = None
        self.ctx: dict[str, Any] = {}
        self.stop: StopFlag = _NULL_STOP
        self.clock: Callable[[], float] = time.perf_counter
        self._memo: dict[str, Any] = {}
        self._sess: dict[str, Any] | None = None
        self._t_sess = 0.0

    def attach(self, inp: FeatureInput, ctx: dict[str, Any]) -> None:
        self.inp, self.ctx = inp, ctx

    # ---------------------------------------------------------------- 자료
    def split_data(self, split: str) -> tuple[Any, np.ndarray]:
        if split == "test":
            if not self.test_unlocked():
                raise IntegrityError("test 특징·라벨은 selection_lock.json 을 저장한 뒤에만 읽는다.")
            t = self.inp.unlock_test()
            return t["X"], t["y"]
        k = f"split.{split}"
        if k not in self._memo:
            d, rows = self.ctx["data"][split], self.ctx["rows"][split]
            full = len(rows) == len(d["y"]) and np.array_equal(rows, np.arange(len(d["y"])))
            self._memo[k] = (d["X"] if full else RowView(d["X"], rows), np.asarray(d["y"][rows], np.int64))
        return self._memo[k]

    def test_unlocked(self) -> bool:
        if self.smoke:
            return False
        p = self.dir / "selection_lock.json"
        return p.is_file() and bool(self.state.get("lock_sha256")) and sha256_file(p) == self.state["lock_sha256"]

    def anchor_rows(self) -> np.ndarray:
        """train 에서만 고른 클래스 균형 anchor (클래스마다 10 개, 학습 순열과 다른 RNG). 순서 = 클래스 교대."""
        if "anchor" not in self._memo:
            _X, y = self.split_data("train")
            per_req = int(self.S["anchor"]["per_class"])
            counts = np.bincount(y, minlength=N_CLASSES)
            per = int(min(per_req, counts[counts > 0].min()))
            rng = np.random.default_rng([self.seed, int(self.S["anchor"]["rng_tag"]), 13])
            picks = [rng.permutation(np.flatnonzero(y == c))[:per] for c in range(N_CLASSES) if counts[c] > 0]
            self._memo["anchor"] = np.stack(picks, axis=1).reshape(-1).astype(np.int64)
        return self._memo["anchor"]

    def sampled_batches(self) -> list[np.ndarray]:
        if "sampled" not in self._memo:
            _X, y = self.split_data("train")
            B, k = int(self.S["batch_size"]), int(self.S["sampled"]["batches"])
            perm = np.random.default_rng([self.seed, int(self.S["sampled"]["rng_tag"]), 17]).permutation(len(y))[:k * B]
            self._memo["sampled"] = [np.sort(perm[i:i + B]).astype(np.int64) for i in range(0, len(perm), B)]
        return self._memo["sampled"]

    # ---------------------------------------------------------------- head 상태
    def initial_head(self) -> tuple[np.ndarray, np.ndarray]:
        if "initial" not in self._memo:
            arrs, meta = load_npz(self.dir / "initial_head.npz")
            W, b = np.asarray(arrs["W"], np.float64), np.asarray(arrs["b"], np.float64)
            rec = (self.state.get("results") or {}).get("init") or {}
            if head_sha(W, b) != (meta or {}).get("initial_head_sha256") or head_sha(W, b) != rec.get("initial_head_sha256"):
                raise IntegrityError("run 폴더의 initial_head.npz 해시가 기록과 다르다.")
            W.setflags(write=False)
            b.setflags(write=False)
            self._memo["initial"] = (W, b)
        return self._memo["initial"]

    def state_head(self, state: str) -> tuple[np.ndarray, np.ndarray]:
        if state == "INITIAL":
            return self.initial_head()
        cond, _, kind = state.rpartition("_")
        r = self.results("main").get(cond) or {}
        p = self.dir / f"cond_{cond}" / f"{kind.lower()}.npz"
        arrs, _m = load_npz(p)
        W, b = np.asarray(arrs["W"], np.float64), np.asarray(arrs["b"], np.float64)
        if head_sha(W, b) != r.get("best_head_sha256" if kind == "BEST" else "last_head_sha256"):
            raise IntegrityError(f"{state} ({p.name}) 의 W·b 해시가 학습 기록과 다르다.")
        return W, b

    # ---------------------------------------------------------------- 시간·저장
    def add_time(self, bucket: str, sec: float) -> None:
        t = self.state.setdefault("time", {})
        t[bucket] = float(t.get(bucket, 0.0)) + float(sec)

    def save_state(self) -> None:
        with self.stop.critical():
            self.state["seq"] = int(self.state.get("seq", 0)) + 1
            self.state["utc"] = utc_now()
            write_json(self.dir / "state.json", self.state)

    def touch_session(self) -> None:
        """조건 checkpoint 와 함께 이번 세션의 계산 시간도 저장한다 (강제 종료여도 마지막 checkpoint 까지의 세션 시간은 남는다)."""
        if self._sess is not None:
            self._sess["active_s"] = round(time.perf_counter() - self._t_sess, 3)
            self._sess["end_utc"] = utc_now()
            self.save_state()

    def results(self, key: str) -> dict[str, Any]:
        return self.state.setdefault("results", {}).setdefault(key, {})

    def history(self, cond: str) -> list[dict[str, Any]]:
        p = self.dir / f"cond_{cond}" / "history.json"
        return (read_json(p).get("history") or []) if p.is_file() else []

    # ---------------------------------------------------------------- 진입
    def execute(self) -> None:
        with StopFlag() as stop:
            self.stop = stop
            t_sess = self._t_sess = time.perf_counter()
            sess = self._sess = {"start_utc": utc_now(), "active_s": 0.0}
            self.state.setdefault("sessions", []).append(sess)
            self.save_state()
            jobs = self.state["jobs"]
            try:
                for i, job in enumerate(jobs):
                    if job["status"] != "pending":
                        continue
                    self.state["current_job"] = job["id"]
                    self.save_state()
                    t0 = time.perf_counter()
                    brief = self.run_job(job["id"])
                    with stop.critical():
                        job["status"] = "done"
                        job["utc_done"] = utc_now()
                        job["seconds_last_session"] = round(time.perf_counter() - t0, 3)
                        if brief:
                            job["brief"] = brief
                        sess["active_s"] = round(time.perf_counter() - t_sess, 3)
                        sess["end_utc"] = utc_now()
                        if all(j["status"] == "done" for j in jobs):
                            self.state["phase"], self.state["current_job"] = "done", None
                            self.state["finished_utc"], self.state["finished_unix"] = utc_now(), time.time()
                        self.save_state()
                    if self.state.get("phase") == "done":
                        with contextlib.suppress(Exception):
                            write_timing(self, _collect(self))                   # 최종 state (모든 작업 완료) 로 timing.json 을 다시 쓴다
                    if stop.requested and any(j["status"] == "pending" for j in jobs[i + 1:]):
                        raise Interrupted(f"작업 {job['id']} 를 마친 뒤 멈춤")
            finally:
                with contextlib.suppress(Exception):
                    sess["active_s"] = round(time.perf_counter() - t_sess, 3)
                    sess["end_utc"] = utc_now()
                    write_json(self.dir / "state.json", self.state)

    def run_job(self, jid: str) -> dict[str, Any] | None:
        kind, _, rest = jid.partition(":")
        t0 = time.perf_counter()
        try:
            if kind == "validate_input":
                return {"note": "실행을 만들 때 검증했다 (input_manifest.json)"}
            if kind == "init":
                return self.job_init()
            if kind == "train":
                res = CondTrainer(self, rest).execute()
                self.results("main")[rest] = res
                return {k: res[k] for k in ("best_epoch", "best_dev_accuracy", "completed_epochs")}
            if kind == "eval":
                return self.job_eval(rest)
            if kind == "diag":
                return self.job_diag()
            if kind == "select_lock":
                return self.job_select_lock()
            if kind == "test":
                return self.job_test()
            if kind == "summary":
                return write_summary(self)
            raise V15Error(f"알 수 없는 작업 {jid}")
        finally:
            if kind != "train":
                self.add_time(f"{kind}_s", time.perf_counter() - t0)

    # ---------------------------------------------------------------- 작업들
    def job_init(self) -> dict[str, Any]:
        W0, b0 = self.ctx["W0"], self.ctx["b0"]
        sha = head_sha(W0, b0)
        save_npz(self.dir / "initial_head.npz", {"W": W0, "b": b0},
                 {"format": "cortex_v15/initial_head/1", "initial_head_sha256": sha, "source_file": "initial_head.npz",
                  "source_file_sha256": self.ctx["files"]["initial_head.npz"]["sha256"], "source_arrays": self.ctx["initial_names"],
                  "note_ko": "v14 의 공통 초기 W (비영) · b = 0. C 의 학습 완료 head 도 L-BFGS head 도 아니다. 모든 조건이 이 값의 독립 복사본에서 출발한다."})
        self.results("init").update(initial_head_sha256=sha, W_abs_min=float(np.abs(W0).min()), W_abs_max=float(np.abs(W0).max()),
                                    W_nonzero=bool((W0 != 0).all()), b_zero=bool((b0 == 0).all()))
        self._memo.pop("initial", None)
        self.initial_head()
        say(f"  공통 초기 head: W [10,146] (|W| {np.abs(W0).min():.3g} ~ {np.abs(W0).max():.3g}, 모두 비영) · b = 0 · 해시 {sha[:16]}…")
        return {"initial_head_sha256": sha}

    def _same_eval(self, a: dict[str, Any], rec_acc: float, rec_ce: float) -> bool:
        return a["accuracy"] == rec_acc and abs(a["ce"] - rec_ce) <= 1e-12 * max(1.0, abs(rec_ce))

    def job_eval(self, which: str) -> dict[str, Any]:
        fx = self.results("fixed")
        Xtr, ytr = self.split_data("train")
        Xdv, ydv = self.split_data("dev")
        if which == "INITIAL":
            W, b = self.initial_head()
            r = {"train": evaluate(W, b, Xtr, ytr), "dev": evaluate(W, b, Xdv, ydv)}
            r["epoch0_dev_matches"] = {c: self._same_eval(r["dev"], h[0]["dev_accuracy"], h[0]["dev_ce"])
                                       for c in self.conds for h in [self.history(c)] if h}
            if not all(r["epoch0_dev_matches"].values()):
                raise IntegrityError(f"INITIAL dev 재평가가 조건의 epoch 0 dev 기록과 다르다: {r['epoch0_dev_matches']}")
            fx["INITIAL"] = r
            say(f"\n[eval] INITIAL: train {fmt_pct(r['train']['accuracy'])} · CE {r['train']['ce']:.4f} | dev {fmt_pct(r['dev']['accuracy'])} · CE {r['dev']['ce']:.4f}")
            return {"dev_accuracy": r["dev"]["accuracy"]}
        cond = which
        main = self.results("main")[cond]
        out = {}
        for kind in ("BEST", "LAST"):
            W, b = self.state_head(f"{cond}_{kind}")
            r = {"train": evaluate(W, b, Xtr, ytr), "dev": evaluate(W, b, Xdv, ydv)}
            hist = self.history(cond)
            if kind == "BEST":
                ok = self._same_eval(r["dev"], main["best_dev_accuracy"], main["best_dev_ce"])
                r["epoch"] = main["best_epoch"]
            else:
                ok = self._same_eval(r["dev"], hist[-1]["dev_accuracy"], hist[-1]["dev_ce"])
                r["epoch"] = hist[-1]["epoch"]
            if not ok:
                raise IntegrityError(f"{cond} {kind} 의 dev 재평가가 학습 기록과 다르다 (저장 상태 확인 필요).")
            r["head_sha256"] = head_sha(W, b)
            r.update(head_stats(W, b, *self.initial_head()))
            fx[f"{cond}_{kind}"] = r
            out[kind] = r
        say(f"[eval] {cond} best (epoch {out['BEST']['epoch']}): train {fmt_pct(out['BEST']['train']['accuracy'])} · dev {fmt_pct(out['BEST']['dev']['accuracy'])} · "
            f"CE {out['BEST']['dev']['ce']:.4f} | 마지막 (epoch {out['LAST']['epoch']}): train {fmt_pct(out['LAST']['train']['accuracy'])} · dev {fmt_pct(out['LAST']['dev']['accuracy'])}")
        return {"best_dev_accuracy": out["BEST"]["dev"]["accuracy"], "last_dev_accuracy": out["LAST"]["dev"]["accuracy"]}

    def job_diag(self) -> dict[str, Any]:
        say("\n[diag] 공통 상태 진단: 같은 train anchor 에서 두 규칙의 후보 (적용하지 않음) · 정확 CE gradient 대조 · P 집중도 · 특징별 배분")
        Xtr, ytr = self.split_data("train")
        rows = self.anchor_rows()
        rules = ["CE_SGD", "TRACE_RATIO"] + ([COND_D146] if COND_D146 in self.conds else [])
        eta, B = float(self.S["eta"]), int(self.S["anchor"]["batch_size"])
        states = ["INITIAL"] + [f"{c}_BEST" for c in self.conds]
        mu = np.zeros(FEATURE_DIM)
        sq = np.zeros(FEATURE_DIM)
        n_tr = len(ytr)
        for a0 in range(0, n_tr, 8192):
            blk = np.asarray(Xtr[np.arange(a0, min(n_tr, a0 + 8192))], np.float64)
            mu += blk.sum(axis=0)
        mu /= n_tr
        for a0 in range(0, n_tr, 8192):
            blk = np.asarray(Xtr[np.arange(a0, min(n_tr, a0 + 8192))], np.float64) - mu
            sq += (blk * blk).sum(axis=0)
        sd = np.sqrt(sq / n_tr)
        H_all = np.asarray(Xtr[rows], np.float64)
        y_all = ytr[rows]
        out: dict[str, Any] = {"format": "cortex_v15/diagnostics/1", "anchor": {"n": int(len(rows)), "rows_in_train_order": rows,
                               "ids": self.ctx["data"]["train"]["ids"][self.ctx["rows"]["train"][rows]], "rows_sha256": sha256_array(rows),
                               "rng": f"default_rng([{self.seed}, {self.S['anchor']['rng_tag']}, 13])", "batch_size": B},
                               "rules": rules, "states": {}, "feature_stats": {"train_mean": mu, "train_std": sd},
                               "note_ko": "공통 상태 비교: 같은 상태·같은 anchor 에서 두 규칙의 후보를 모두 계산했다 (적용하지 않음). 학습 중 sampled 값은 각 조건 자신의 "
                                          "경로에서 잰 것이라 이 표와 다른 지표다. dot < 0 은 미소 방향의 성질이며 실제 η 에서의 손실 감소를 보장하지 않는다."}
        shares: dict[str, np.ndarray] = {}
        for s in states:
            W, b = self.state_head(s)
            before = head_sha(W, b)
            z, logp, p = head_forward(W, b, H_all)
            t = onehot(y_all)
            N = len(y_all)
            G_W, G_b = ((p - t).T @ H_all) / N, (p - t).mean(axis=0)
            ce0 = float(-logp[np.arange(N), y_all].mean())
            res: dict[str, Any] = {"ce_anchor": ce0, "accuracy_anchor": float((z.argmax(axis=1) == y_all).mean()), "rules": {}}
            per_batch: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {r: [] for r in rules}
            for r in rules:
                sW, sb = np.zeros_like(W), np.zeros_like(b)
                for a0 in range(0, N, B):
                    c = candidate(r, W, b, H_all[a0:a0 + B], y_all[a0:a0 + B], eta)
                    nb = len(y_all[a0:a0 + B])
                    sW += c["dW"] * nb
                    sb += c["db"] * nb
                    per_batch[r].append((nb, c["dW"], c["db"]))
                dW, db = sW / N, sb / N
                full = candidate(r, W, b, H_all, y_all, eta)
                agg_err = max(float(np.abs(full["dW"] - dW).max()), float(np.abs(full["db"] - db).max()))
                Wc, bc = W.copy(), b.copy()
                ce_full = float(-head_forward(Wc + dW, bc + db, H_all)[1][np.arange(N), y_all].mean())
                ce_wonly = float(-head_forward(Wc + dW, bc, H_all)[1][np.arange(N), y_all].mean())
                rr = vec_stats(dW, db)
                rr.update(dot_GW_dW=float((G_W * dW).sum()), dot_G_all=float((G_W * dW).sum() + (G_b * db).sum()),
                          virtual_dCE_full=ce_full - ce0, virtual_dCE_W_only=ce_wonly - ce0, sample_weighted_vs_direct_max_abs=agg_err)
                res["rules"][r] = rr
                res["rules"][r]["_dW"] = dW
            if head_sha(W, b) != before:
                raise IntegrityError("진단이 원래 head 를 바꿨다 (진단은 복사본에서만 해야 한다).")
            dS, dT = res["rules"]["CE_SGD"].pop("_dW"), res["rules"]["TRACE_RATIO"].pop("_dW")
            if COND_D146 in res["rules"]:
                res["rules"][COND_D146].pop("_dW")
            bw = [(nb, cosine(dWt, dWs)) for (nb, dWt, _dbt), (_nbs, dWs, _dbs) in zip(per_batch["TRACE_RATIO"], per_batch["CE_SGD"])]
            bw = [(nb, cv) for nb, cv in bw if cv is not None]
            res["cos_W_trace_vs_sgd_full"] = cosine(dT, dS)
            res["cos_W_trace_vs_sgd_batch_weighted_mean"] = (sum(nb * cv for nb, cv in bw) / sum(nb for nb, _ in bw)) if bw else None
            res["norm_ratio_W_trace_over_sgd"] = (float(np.linalg.norm(dT)) / float(np.linalg.norm(dS))) if np.linalg.norm(dS) > 0 else None
            ps = None
            for a0 in range(0, N, B):
                ps = merge_sums(ps, p_stats_sums(W, H_all[a0:a0 + B]))
            res["P"] = p_stats_final(ps, W)
            shares[s] = ps["share_sum_by_feature"] / max(1, ps["share_pairs"])
            res["head_sha256"] = before
            out["states"][s] = res
            say(f"  {s}: anchor CE {ce0:.4f} · cos_W(TRACE, SGD) 전체 {fmt_f(res['cos_W_trace_vs_sgd_full'], 3)} · 배치 평균 "
                f"{fmt_f(res['cos_W_trace_vs_sgd_batch_weighted_mean'], 3)} · ||ΔW_TRACE||/||ΔW_SGD|| {fmt_f(res['norm_ratio_W_trace_over_sgd'], 4)} · "
                f"평균 max P {fmt_f(res['P']['mean_max_P'], 3)} · 유효 입력 {fmt_f(res['P']['mean_effective_inputs'], 1)}/{FEATURE_DIM}")
        ftab = [{"feature": i, "train_mean": float(mu[i]), "train_std": float(sd[i]), "uniform_share": 1.0 / FEATURE_DIM,
                 **{f"share_{s}": float(shares[s][i]) for s in states}} for i in range(FEATURE_DIM)]
        write_csv(self.dir / "feature_diagnostics.csv", ftab)
        out["feature_table_file"] = "feature_diagnostics.csv"
        out["feature_table_note_ko"] = ("share = anchor 표본·클래스 (분모 > 0) 에 대한 평균 P. 통계만 계산했으며 학습 입력은 표준화하지 않았다. "
                                        f"특징 std 와 share 의 순위 상관 (INITIAL): {fmt_f(_spearman(sd, shares['INITIAL']), 3)}")
        out["spearman_std_vs_share"] = {s: _spearman(sd, shares[s]) for s in states}
        write_json(self.dir / "diagnostics.json", out)
        self.results("diag").update(file="diagnostics.json", states=list(out["states"]))
        return {"states": len(states)}

    def job_select_lock(self) -> dict[str, Any]:
        lock: dict[str, Any] = {"format": "cortex_v15/selection_lock/1", "run": self.dir.name, "utc": utc_now(), "smoke_only": self.smoke,
                                "program_sha256": self.cfg["program_sha256"], "settings": self.S, "settings_sha256": sha256_text(dumps(self.S, indent=None)),
                                "conditions": self.conds, "initial_head_sha256": self.results("init")["initial_head_sha256"],
                                "feature_manifest_sha256": self.ctx["manifest_sha256"], "input_id": self.cfg["input"]["input_id"],
                                "train_dev_files_sha256": {k: v.get("sha256") for k, v in self.ctx["files"].items() if not k.startswith("test_")},
                                "selected": {},
                                "rule_ko": "선택은 dev 로만: dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 epoch (epoch 0 포함). 모든 조건 끝까지 학습 (조기 종료 없음). "
                                           "test 특징·라벨과 참고 결과 JSON 은 이 파일 저장 뒤에만 읽고, test 로 다시 고르지 않는다.",
                                "note_ko": "이 test 는 과거 실험과 자료 준비에서 이미 평가된 자료라 blind test 가 아니다."}
        for c in self.conds:
            r = self.results("main")[c]
            lock["selected"][c] = {"best_epoch": r["best_epoch"], "best_dev_accuracy": r["best_dev_accuracy"], "best_dev_ce": r["best_dev_ce"],
                                   "best_head_sha256": r["best_head_sha256"], "last_head_sha256": r["last_head_sha256"],
                                   "completed_epochs": r["completed_epochs"], "perm_sha256_all": sha256_text(dumps(r["perm_sha256_by_epoch"], indent=None)),
                                   "best_file_sha256": sha256_file(self.dir / f"cond_{c}" / "best.npz"),
                                   "last_file_sha256": sha256_file(self.dir / f"cond_{c}" / "last.npz")}
        p = self.dir / "selection_lock.json"
        with self.stop.critical():
            write_json(p, lock)
            self.state["lock_sha256"] = sha256_file(p)
            self.save_state()
        say(f"\n[select_lock] dev 선택 잠금: {', '.join(self.conds)} → {p}" + (" (SMOKE_ONLY: test 는 열지 않는다)" if self.smoke else " (test 는 이 뒤에만)"))
        return {"lock_sha256": self.state["lock_sha256"]}

    def job_test(self) -> dict[str, Any]:
        tst = self.state.setdefault("test", {})
        if self.smoke:
            tst["skipped_ko"] = "SMOKE_ONLY: 빠른 동작 검사는 test 와 참고 결과를 열지 않는다."
            say("\n[test] SMOKE_ONLY — test 를 열지 않는다.")
            return {"skipped": "SMOKE_ONLY"}
        if not self.test_unlocked():
            raise IntegrityError("selection_lock.json 이 없거나 바뀌었다 (test 를 읽지 않는다).")
        lock = read_json(self.dir / "selection_lock.json")
        tst["attempts"] = int(tst.get("attempts", 0)) + 1
        tst.setdefault("attempt_utc", []).append(utc_now())
        self.save_state()
        say("\n[test] 선택 잠금 확인 → test 특징·라벨 SHA256·NPY 머리·유한값·라벨 범위 확인 → 평가" + (" (같은 head 재평가)" if tst["attempts"] > 1 else ""))
        Xte, yte = self.split_data("test")
        out: dict[str, Any] = {"n": int(len(yte)), "lock_sha256": self.state["lock_sha256"], "heads": {}, "test_checks": self.inp.unlock_test()["checks"]}
        cdir = ensure_dir(self.dir / "confusion")
        for s in ["INITIAL"] + [f"{c}_{k}" for c in self.conds for k in ("BEST", "LAST")]:
            W, b = self.state_head(s)
            if s != "INITIAL":
                c, _, k = s.rpartition("_")
                if head_sha(W, b) != lock["selected"][c][f"{k.lower()}_head_sha256"]:
                    raise IntegrityError(f"{s} 의 해시가 선택 잠금과 다르다.")
            r = evaluate(W, b, Xte, yte)
            out["heads"][s] = r
            write_csv(cdir / f"test_{s}.csv", [{"true": k, **{f"pred_{j}": r["confusion"][k][j] for j in range(N_CLASSES)}} for k in range(N_CLASSES)],
                      ["true"] + [f"pred_{j}" for j in range(N_CLASSES)])
            say(f"  {s}: test {fmt_pct(r['accuracy'])} · CE {r['ce']:.4f}")
        ref: dict[str, Any] = {"label": "IMPORTED_REFERENCE", "note_ko": "원래 C head (피질과 함께 학습) 와 기존 C L-BFGS 판독기 (raw 좌표로 환산) 의 참고 평가. "
                                                                    "새 CE_SGD·TRACE_RATIO 의 결과가 아니다. 이번 입력에 표준화를 다시 적용하지 않았다."}
        ours: dict[str, dict[str, Any]] = {}
        Xtr, ytr = self.split_data("train")
        Xdv, ydv = self.split_data("dev")
        for key, fname in (("C_head", "reference_C_head.npz"), ("C_probe_raw", "reference_C_probe_raw.npz")):
            W, b, info = self.inp.reference_head(fname)
            ours[key] = {"train": evaluate(W, b, Xtr, ytr), "dev": evaluate(W, b, Xdv, ydv), "test": evaluate(W, b, Xte, yte)}
            ref[key] = {"file": fname, **info, **{sp: ours[key][sp] for sp in SPLITS}}
            say(f"  IMPORTED_REFERENCE {key}: test {fmt_pct(ours[key]['test']['accuracy'])} · CE {ours[key]['test']['ce']:.4f} · dev {fmt_pct(ours[key]['dev']['accuracy'])}")
        rj, rsha = self.inp.reference_results()
        cmpj = compare_reference(rj, ours, float(self.S["tolerance"]["reference_ce_abs"]))
        doc = {}
        if not self.ctx.get("synthetic"):
            for key, pct in REFERENCE_TEST_ACC_PCT.items():
                v = 100.0 * ours[key]["test"]["accuracy"]
                doc[key] = {"expected_pct": pct, "ours_pct": v, "match": abs(v - pct) <= 0.005 + 1e-9}
        status = "mismatch" if (cmpj["status"] == "mismatch" or any(not d["match"] for d in doc.values())) else cmpj["status"]
        ref["results_file_sha256"] = rsha
        ref["comparison"] = cmpj
        ref["document_scores"] = doc
        ref["status"] = status
        out["imported_reference"] = ref
        out["re_evaluation"] = tst["attempts"] > 1
        out["utc"] = utc_now()
        tst["result"] = out
        self.state["reference_check"] = status
        write_json(self.dir / "test_results.json", out)
        msg = {"verified": "참고 결과 확인 (일치)" + ("" if doc else " — 문서 점수 대조는 하지 않음 (합성 자료)"),
               "unverified": "참고 결과 파일에서 대조할 항목을 다 찾지 못함 — 일부 미확인",
               "mismatch": "참고 결과 불일치 — 입력·라벨·head 출처 문제 가능성. 이 실행 결과를 신뢰 가능한 완료로 처리하지 않는다"}[status]
        say(f"  참고 결과 대조: {msg} (대조 {cmpj['n_compared']} 항목 · 불일치 {cmpj['n_mismatch']}"
            + (" · 문서 점수 " + ", ".join(f"{k} {d['ours_pct']:.2f}% / {d['expected_pct']:.2f}%" for k, d in doc.items()) if doc else "") + ")")
        return {"n": out["n"], "reference_check": status}


def _spearman(a: np.ndarray, b_: np.ndarray) -> float | None:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b_)).astype(np.float64)
    return cosine(ra - ra.mean(), rb - rb.mean())


# ======================================================================
# 결과 정리: epoch_metrics.csv · comparison.csv · timing.json · summary_ko.txt · figures/ (Matplotlib 이 있을 때만)
#   실제로 계산한 값만 쓴다. 원래 C head·기존 판독기는 IMPORTED_REFERENCE 로 따로 표시한다.
# ======================================================================
EPOCH_COLS = ("cond", "epoch", "train_ce_running", "train_accuracy_running", "train_n", "dev_accuracy", "dev_ce", "new_best", "best_epoch",
              "best_dev_accuracy_so_far", "upd_dW_norm_mean", "upd_db_norm_mean", "upd_dW_rms_mean", "upd_dW_over_db_mean", "W_dist_from_init",
              "b_dist_from_init", "W_norm", "W_abs_max", "W_sign_flipped_frac", "W_zero_frac", "b_norm", "epoch_train_s", "epoch_dev_s", "cum_train_s",
              "cum_dev_s", "samples_per_s", "samples_seen", "perm_sha256", "utc")
SAMPLED_COLS = ("dW_norm", "db_norm", "dW_over_db", "mean_max_P", "mean_entropy", "mean_effective_inputs", "zero_denominator_frac", "W_zero_frac")


def write_epochs_csv(run: Any) -> list[dict[str, Any]]:
    rows = []
    for c in run.conds:
        for r in run.history(c):
            rr = {k: r.get(k) for k in EPOCH_COLS}
            for k in SAMPLED_COLS:
                rr[f"sampled_{k}"] = (r.get("sampled") or {}).get(k)
            rr["cum_train_dev_s"] = (r.get("cum_train_s") or 0.0) + (r.get("cum_dev_s") or 0.0)
            rows.append(rr)
    write_csv(run.dir / "epoch_metrics.csv", rows, list(EPOCH_COLS) + ["cum_train_dev_s"] + [f"sampled_{k}" for k in SAMPLED_COLS])
    return rows


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    cells = [[str(h) for h in headers]] + [["-" if c is None else str(c) for c in r] for r in rows]

    def w(s: str) -> int:
        return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)

    widths = [max(w(r[i]) for r in cells) for i in range(len(headers))]
    out = []
    for k, r in enumerate(cells):
        out.append("  " + " | ".join(c + " " * (widths[i] - w(c)) for i, c in enumerate(r)))
        if k == 0:
            out.append("  " + "-+-".join("-" * x for x in widths))
    return out


def _pp(a: Any, b: Any) -> str:
    return "-" if a is None or b is None else f"{100.0 * (float(a) - float(b)):+.2f}%p"


def equal_time_compare(hist: dict[str, list[dict[str, Any]]]) -> dict[str, Any] | None:
    """로그만으로: 가장 빨리 끝난 조건의 (학습 + dev) 누적 시간 T* 이하에서 마지막 완료 epoch 과 그때까지의 best dev. 보간하지 않는다."""
    tot = {c: (h[-1].get("cum_train_s") or 0.0) + (h[-1].get("cum_dev_s") or 0.0) for c, h in hist.items() if h}
    if len(tot) < 2:
        return None
    tstar = min(tot.values())
    out: dict[str, Any] = {"t_star_s": tstar, "t_star_cond": min(tot, key=tot.get), "total_train_dev_s": tot, "by_cond": {},
                           "note_ko": "기록된 계산 시간 (이 PC) 기준이며 epoch 사이를 보간하지 않는다. 멈춰 있던 시간·진단·저장 시간은 넣지 않았다."}
    for c, h in hist.items():
        ok = [r for r in h if (r.get("cum_train_s") or 0.0) + (r.get("cum_dev_s") or 0.0) <= tstar * (1 + 1e-9) + 1e-9]
        best = None
        for r in ok:
            if better(r["dev_accuracy"], r["dev_ce"], best):
                best = {"epoch": r["epoch"], "dev_accuracy": r["dev_accuracy"], "dev_ce": r["dev_ce"]}
        out["by_cond"][c] = {"epoch": ok[-1]["epoch"] if ok else None, "best_epoch_within": best["epoch"] if best else None,
                             "best_dev_accuracy_within": best["dev_accuracy"] if best else None}
    return out


def _collect(run: Any) -> dict[str, Any]:
    R = run.state.get("results") or {}
    test = (run.state.get("test") or {}).get("result") or {}
    fixed, main = R.get("fixed") or {}, R.get("main") or {}
    hist = {c: run.history(c) for c in run.conds}
    th = test.get("heads") or {}
    rows: list[dict[str, Any]] = []
    ini = fixed.get("INITIAL") or {}
    rows.append({"row": "INITIAL", "group": "COMMON_START", "cond": "-", "state": "INITIAL", "epoch": 0,
                 "train_accuracy": (ini.get("train") or {}).get("accuracy"), "train_ce": (ini.get("train") or {}).get("ce"),
                 "dev_accuracy": (ini.get("dev") or {}).get("accuracy"), "dev_ce": (ini.get("dev") or {}).get("ce"),
                 "test_accuracy": (th.get("INITIAL") or {}).get("accuracy"), "test_ce": (th.get("INITIAL") or {}).get("ce"), "smoke_only": run.smoke})
    for c in run.conds:
        h = hist.get(c) or []
        tm = (main.get(c) or {}).get("time") or {}
        upd = [r["upd_dW_norm_mean"] for r in h if r.get("upd_dW_norm_mean") is not None]
        updb = [r["upd_db_norm_mean"] for r in h if r.get("upd_db_norm_mean") is not None]
        for kind in ("BEST", "LAST"):
            fx = fixed.get(f"{c}_{kind}") or {}
            tt = th.get(f"{c}_{kind}") or {}
            rows.append({"row": f"{c}_{kind}", "group": "NEW_HEAD", "cond": c, "state": kind, "epoch": fx.get("epoch"),
                         "best_epoch": (main.get(c) or {}).get("best_epoch"), "train_accuracy": (fx.get("train") or {}).get("accuracy"),
                         "train_ce": (fx.get("train") or {}).get("ce"), "dev_accuracy": (fx.get("dev") or {}).get("accuracy"),
                         "dev_ce": (fx.get("dev") or {}).get("ce"), "test_accuracy": tt.get("accuracy"), "test_ce": tt.get("ce"),
                         "train_s": tm.get("train_s"), "dev_eval_s": tm.get("dev_s"), "train_dev_s": (tm.get("train_s") or 0.0) + (tm.get("dev_s") or 0.0),
                         "mean_applied_dW_norm": float(np.mean(upd)) if upd else None, "mean_applied_db_norm": float(np.mean(updb)) if updb else None,
                         "W_dist_from_init": fx.get("W_dist_from_init"), "b_dist_from_init": fx.get("b_dist_from_init"),
                         "W_sign_flipped_frac": fx.get("W_sign_flipped_frac"), "W_zero_frac": fx.get("W_zero_frac"), "smoke_only": run.smoke})
    ref = test.get("imported_reference") or {}
    for key in ("C_head", "C_probe_raw"):
        if key in ref:
            r = ref[key]
            rows.append({"row": f"IMPORTED_REFERENCE_{key}", "group": "IMPORTED_REFERENCE", "cond": key, "state": "reference",
                         "train_accuracy": r["train"]["accuracy"], "train_ce": r["train"]["ce"], "dev_accuracy": r["dev"]["accuracy"],
                         "dev_ce": r["dev"]["ce"], "test_accuracy": r["test"]["accuracy"], "test_ce": r["test"]["ce"]})
    diag = read_json(run.dir / "diagnostics.json") if (run.dir / "diagnostics.json").is_file() else {}
    return {"rows": rows, "hist": hist, "main": main, "fixed": fixed, "test": test, "ref": ref, "diag": diag, "equal_time": equal_time_compare(hist)}


def write_timing(run: Any, d: dict[str, Any]) -> dict[str, Any]:
    st = run.state
    T = dict(st.get("time") or {})
    created, finished = st.get("created_utc"), st.get("finished_utc")
    cal = None
    if st.get("created_unix"):
        cal = float(st.get("finished_unix") or time.time()) - float(st["created_unix"])
    out = {"format": "cortex_v15/timing/1", "run_buckets_s": T, "by_condition": {c: (d["main"].get(c) or {}).get("time") for c in run.conds},
           "sessions": st.get("sessions"), "active_s_sum": sum(float(s.get("active_s") or 0.0) for s in st.get("sessions") or []),
           "calendar_elapsed_s": cal, "created_utc": created, "finished_utc": finished, "equal_time": d["equal_time"],
           "jobs": [{k: j.get(k) for k in ("id", "status", "seconds_last_session", "utc_done")} for j in st.get("jobs") or []],
           "note_ko": "조건별 시간 (train_s·dev_s·diag_s·save_s·idle_s) 과 세션 시간 (sessions.active_s) 은 checkpoint 와 함께 저장된 계산 시간이다. 멈춰 있던 시간은 "
                      "넣지 않았다. 강제 종료 때는 마지막 checkpoint 뒤의 작업 시간을 복원할 수 없다 (그 구간은 다시 계산되며 그 시간은 이어 간 세션에 들어간다). "
                      "calendar_elapsed_s 는 만들기부터 끝까지의 달력 시간 (멈춘 시간 포함)."}
    write_json(run.dir / "timing.json", out)
    return out


SERIES = {"CE_SGD": "#257de0", "TRACE_RATIO": "#f47230", COND_D146: "#00b894"}         # 조건 고정 색 (검증한 범주 팔레트 1~3 번)
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _korean_font() -> str | None:
    try:
        from matplotlib import font_manager                                  # noqa: PLC0415
    except Exception:                                                        # noqa: BLE001
        return None
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "UnDotum"):
        if cand in names:
            return cand
    return None


def make_figures(run: Any, d: dict[str, Any]) -> list[str]:
    try:
        import matplotlib                                                    # noqa: PLC0415
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt                                      # noqa: PLC0415
        from matplotlib.ticker import MaxNLocator                            # noqa: PLC0415
        from matplotlib.transforms import offset_copy                        # noqa: PLC0415
    except Exception:                                                        # noqa: BLE001
        return []
    fdir = ensure_dir(run.dir / "figures")
    kf = _korean_font()
    T = (lambda ko, en: ko) if kf else (lambda ko, en: en)
    made: list[str] = []

    def style(ax: Any) -> None:
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.6, linestyle="-")
        ax.set_axisbelow(True)
        for nm, sp in ax.spines.items():
            sp.set_color(AXIS if nm == "bottom" else GRID)
            sp.set_linewidth(0.6)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.yaxis.label.set_color(INK2)
        ax.xaxis.label.set_color(INK2)

    def end_labels(ax: Any, items: list[tuple[float, float, str]]) -> None:
        items = [(x, y, t) for x, y, t in items if y is not None and math.isfinite(y)]
        if not items:
            return
        lo, hi = ax.get_ylim()
        gap = 0.055 * (hi - lo)
        items.sort(key=lambda it: it[1])
        pos: list[float] = []
        for _x, y, _t in items:
            pos.append(max(y, pos[-1] + gap) if pos else y)
        tr = offset_copy(ax.transData, fig=ax.figure, x=6, units="points")
        for (x, _y, t), py in zip(items, pos):
            ax.text(x, py, t, transform=tr, va="center", fontsize=8, color=INK, clip_on=False)

    def save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(fdir / name, facecolor=SURFACE)
        plt.close(fig)
        made.append(name)

    hist = {c: h for c, h in d["hist"].items() if h}
    if not hist:
        return made
    with plt.rc_context({"font.family": kf} if kf else {}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150, facecolor=SURFACE)
        for ax, key, lab in ((axes[0], "dev_accuracy", T("dev 정확도 (%)", "dev accuracy (%)")), (axes[1], "dev_ce", "dev CE")):
            style(ax)
            ends = []
            for c, h in hist.items():
                xs = [r["epoch"] for r in h]
                ys = [(100.0 if key == "dev_accuracy" else 1.0) * r[key] for r in h]
                ax.plot(xs, ys, color=SERIES[c], linewidth=1.0, label=c)
                be = (d["main"].get(c) or {}).get("best_epoch")
                yb = next(((100.0 if key == "dev_accuracy" else 1.0) * r[key] for r in h if r["epoch"] == be), None)
                if yb is not None:
                    ax.plot([be], [yb], marker="o", markersize=4.5, color=SERIES[c], markeredgecolor=SURFACE, markeredgewidth=1.0, linestyle="none")
                ends.append((xs[-1], ys[-1], c))
            x0, x1 = ax.get_xlim()
            ax.set_xlim(x0, x1 + 0.2 * (x1 - x0))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            end_labels(ax, ends)
            ax.set_xlabel("epoch")
            ax.set_ylabel(lab)
        axes[0].set_title(T("epoch 별 dev (점 = dev 선택 epoch)", "dev by epoch (dot = selected epoch)"), color=INK, fontsize=10, loc="left")
        axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
        save(fig, "dev_by_epoch.png")
        fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150, facecolor=SURFACE)
        style(ax)
        ends = []
        for c, h in hist.items():
            xs = [(r.get("cum_train_s") or 0.0) + (r.get("cum_dev_s") or 0.0) for r in h]
            ys = [100.0 * r["dev_accuracy"] for r in h]
            ax.plot(xs, ys, color=SERIES[c], linewidth=1.0, marker="o", markersize=2.5, markeredgecolor=SURFACE, markeredgewidth=0.5, label=c)
            ends.append((xs[-1], ys[-1], c))
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0, x1 + 0.25 * (x1 - x0))
        end_labels(ax, ends)
        ax.set_xlabel(T("기록된 학습 + dev 시간 (초, 이 PC)", "recorded train + dev time (s, this PC)"))
        ax.set_ylabel(T("dev 정확도 (%)", "dev accuracy (%)"))
        ax.set_title(T("기록 시간 대비 dev 정확도 (보간 없음)", "dev accuracy vs recorded time (no interpolation)"), color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        save(fig, "dev_accuracy_vs_time.png")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150, facecolor=SURFACE)
        for ax, what in zip(axes, ("upd", "P")):
            style(ax)
            for c, h in hist.items():
                hh = [r for r in h if r["epoch"] >= (1 if what == "upd" else 0)]
                xs = [r["epoch"] for r in hh]
                ys = [r.get("upd_dW_norm_mean") if what == "upd" else (r.get("sampled") or {}).get("mean_max_P") for r in hh]
                ys = [np.nan if v is None else v for v in ys]
                ax.plot(xs, ys, color=SERIES[c], linewidth=1.0, label=c)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel("epoch")
            if what == "upd":
                ax.set_yscale("log")
                ax.set_ylabel(T("배치당 실제 ||ΔW|| (epoch 평균, W 만)", "applied ||ΔW|| per batch (epoch mean, W only)"))
                ax.set_title(T("실제 W 갱신 규모", "applied W update size"), color=INK, fontsize=10, loc="left")
            else:
                ax.axhline(1.0 / FEATURE_DIM, color=INK2, linewidth=0.8)
                ax.set_ylabel(T("평균 max P (sampled, 선 = 1/146)", "mean max P (sampled, line = 1/146)"))
                ax.set_title(T("P 집중도 (각 조건 자신의 W)", "P concentration (each condition's own W)"), color=INK, fontsize=10, loc="left")
        axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
        save(fig, "update_norm_and_P.png")
    return made


def interpretations(run: Any, d: dict[str, Any]) -> list[str]:
    rows = {r["row"]: r for r in d["rows"]}
    has_test = any(r.get("test_accuracy") is not None for r in d["rows"] if r["group"] == "NEW_HEAD")
    L = ["[관측 결과] (이번 실행에서 계산한 값)"]
    for c in run.conds:
        b, l_ = rows.get(f"{c}_BEST") or {}, rows.get(f"{c}_LAST") or {}
        L.append(f"  · {c}: best epoch {b.get('best_epoch')} · dev {fmt_pct(b.get('dev_accuracy'))} (CE {fmt_f(b.get('dev_ce'))})"
                 + (f" · test {fmt_pct(b.get('test_accuracy'))} (CE {fmt_f(b.get('test_ce'))})" if has_test else "")
                 + f" · 마지막 epoch dev {fmt_pct(l_.get('dev_accuracy'))} · 배치당 실제 ||ΔW|| 평균 {fmt_f(b.get('mean_applied_dW_norm'), 3)} · "
                   f"||Δb|| {fmt_f(b.get('mean_applied_db_norm'), 3)} · ||W − W0|| (best) {fmt_f(b.get('W_dist_from_init'), 3)}")
    s, t = rows.get("CE_SGD_BEST") or {}, rows.get("TRACE_RATIO_BEST") or {}
    if s and t:
        L.append(f"  · TRACE_RATIO − CE_SGD (best): dev {_pp(t.get('dev_accuracy'), s.get('dev_accuracy'))}"
                 + (f" · test {_pp(t.get('test_accuracy'), s.get('test_accuracy'))}" if has_test else "")
                 + f" · 실제 ||ΔW|| 비 {fmt_f((t.get('mean_applied_dW_norm') or 0) / (s.get('mean_applied_dW_norm') or float('nan')), 4)}")
    dg = (d["diag"] or {}).get("states") or {}
    if "INITIAL" in dg:
        g = dg["INITIAL"]
        L.append(f"  · 공통 초기 상태 (anchor 100): cos_W(TRACE, SGD) {fmt_f(g.get('cos_W_trace_vs_sgd_full'), 3)} · ||ΔW_TRACE||/||ΔW_SGD|| "
                 f"{fmt_f(g.get('norm_ratio_W_trace_over_sgd'), 4)} · 평균 max P {fmt_f(g['P']['mean_max_P'], 3)} (균등 {1 / FEATURE_DIM:.4f}) · "
                 f"유효 입력 {fmt_f(g['P']['mean_effective_inputs'], 1)}/{FEATURE_DIM}")
    L += ["", "[가능한 설명] (관측과 맞을 수 있는 후보 — 이 실행만으로 원인을 확정하지 않는다)",
          "  · TRACE_RATIO 의 W 갱신은 P 가 146 개에 나뉘어 같은 η 에서 작아지고, bias 는 같은 속도로 바뀐다. 차이가 '배분 방향' 이 아니라 '갱신 규모 축소'·'W:b 상대 속도' "
          "에서 올 수 있다 (메뉴 2 의 고정 배수 146 보조 조건으로 일부만 점검한다 — 정확한 norm matching 이 아니다).",
          "  · P 는 |W·h| 가 큰 연결에 교정을 몰아준다. 큰 가중치·큰 입력 쪽 학습은 빨라지고 작은 연결의 학습은 느려질 수 있다 (특징별 배분 비중 표 참고).",
          "  · 정확한 CE gradient 와 방향이 다르면 (cos < 1) 같은 노출에서 CE 감소가 느릴 수 있다. dot < 0 이라도 실제 η 의 손실 감소는 보장되지 않는다."]
    L += ["", "[아직 검증되지 않은 가설] (한 seed · 한 초기 head 의 짝지은 비교)",
          "  · 차이가 seed·초기 head·순열을 바꿔도 유지되는가.",
          "  · 갱신 규모를 정확히 맞추면 (norm matching) 방향 효과만 남는가 — 이번 실험은 구현하지 않았다.",
          "  · 고정되지 않은 특징 (피질과 함께 학습) 에서도 같은 순서인가."]
    return L


def write_summary(run: Any) -> dict[str, Any]:
    write_epochs_csv(run)
    d = _collect(run)
    write_csv(run.dir / "comparison.csv", d["rows"])
    tim = write_timing(run, d)
    figs = make_figures(run, d)
    S = run.S
    has_test = bool(d["test"])
    L: list[str] = [f"고정된 C 의 IT 특징: 출력층 SGD 와 활동 비율 TRACE 비교 ({PROGRAM} {VERSION})", f"실행 폴더: {run.dir}", f"작성: {utc_now()}"]
    if run.smoke:
        L += ["", "*** SMOKE_ONLY — 빠른 동작 검사 (train·dev 고정 부분집합, test·참고 결과 미사용). 원래 전체 split 의 참고 점수와 섞지 않는다. ***"]
    if run.ctx.get("synthetic"):
        L += ["", "*** SYNTHETIC — 합성 자료로 만든 자체 검사 실행이다. 실험 결과가 아니다. ***"]
    L += ["", "[설정]",
          f"  조건: {', '.join(run.conds)} · {S['epochs']} epoch · 배치 {S['batch_size']} · η {S['eta']} · float64 · seed {run.seed} · 표준화·L2·momentum·clipping·조기 종료 없음",
          f"  train {len(run.split_data('train')[1]):,} · dev {len(run.split_data('dev')[1]):,}" + ("" if run.smoke else f" · test {run.ctx['n']['test']:,} (잠금 뒤)"),
          f"  특징 manifest SHA256 {run.ctx['manifest_sha256'][:16]}… ({'전달 패키지 기록과 같음' if run.ctx['manifest_sha256'] == EXPECTED_MANIFEST_SHA256 else '전달 패키지 기록과 다름'}) · "
          f"공통 초기 head {run.results('init').get('initial_head_sha256', '')[:16]}…",
          "  같은 η 라도 실제 W 갱신 크기는 같지 않다 (P 가 146 개에 나뉜다). bias 는 두 조건이 같은 규칙이라 W:b 상대 학습 속도도 달라진다."]
    perms = {c: (d["main"].get(c) or {}).get("perm_sha256_by_epoch") or {} for c in run.conds}
    common = sorted(set.intersection(*(set(p) for p in perms.values())), key=int) if perms else []
    L += ["", "[공정성 대조]",
          f"  같은 초기 head: {len({(d['main'].get(c) or {}).get('initial_head_sha256') for c in run.conds}) == 1} · epoch 순열 같음 ({len(common)} epoch): "
          f"{all(len({perms[c][e] for c in run.conds}) == 1 for e in common)} · 본 표본 수 {[(d['main'].get(c) or {}).get('samples_seen') for c in run.conds]}"]
    L += ["", "[주 결과 — 고정 재평가 (best = dev 선택, last = 마지막 epoch)]"]
    hdr = ["행", "epoch", "train", "dev", "dev CE"] + (["test", "test CE"] if has_test else []) + ["학습+dev 시간", "||ΔW|| 평균", "||Δb|| 평균"]
    tab = []
    for r in d["rows"]:
        if r["group"] == "IMPORTED_REFERENCE":
            continue
        row = [r["row"], r.get("epoch"), fmt_pct(r.get("train_accuracy")), fmt_pct(r.get("dev_accuracy")), fmt_f(r.get("dev_ce"))]
        if has_test:
            row += [fmt_pct(r.get("test_accuracy")), fmt_f(r.get("test_ce"))]
        row += [fmt_s(r.get("train_dev_s")) if r.get("train_dev_s") else "-", fmt_f(r.get("mean_applied_dW_norm"), 3), fmt_f(r.get("mean_applied_db_norm"), 3)]
        tab.append(row)
    L += _table(hdr, tab)
    L.append("  · epoch 중 train 지표는 서로 다른 상태에서 모은 진행 평균이라, 표의 train 은 고정 best/last 를 다시 평가한 값이다.")
    if d["ref"]:
        ref = d["ref"]
        L += ["", "[IMPORTED_REFERENCE — 참고 결과 (새 조건의 결과가 아니다)]"]
        for key, ko in (("C_head", "원래 C head (피질과 함께 학습)"), ("C_probe_raw", "기존 C L-BFGS 판독기 (raw 좌표 환산)")):
            if key in ref:
                L.append(f"  {ko}: train {fmt_pct(ref[key]['train']['accuracy'])} · dev {fmt_pct(ref[key]['dev']['accuracy'])} · test {fmt_pct(ref[key]['test']['accuracy'])} "
                         f"(CE {ref[key]['test']['ce']:.4f})")
        msg = {"verified": "참고 결과 파일" + ("·문서 점수와 일치" if ref.get("document_scores") else "과 일치 (문서 점수 대조 없음: 합성 자료)"),
               "unverified": "참고 결과 파일에서 대조할 항목을 다 찾지 못함 (일부 미확인)",
               "mismatch": "불일치 — 입력·라벨·head 출처 문제 가능성. 이 실행 결과를 신뢰 가능한 완료로 처리하지 않는다"}[ref["status"]]
        L.append(f"  대조: {msg} · 대조 {ref['comparison']['n_compared']} 항목 · 불일치 {ref['comparison']['n_mismatch']}"
                 + ("".join(f" · {k} 문서 {v['expected_pct']:.2f}% / 계산 {v['ours_pct']:.2f}%" for k, v in ref.get("document_scores", {}).items())))
        L.append(f"  기준: {ref['comparison']['rule_ko']}")
    eq = d["equal_time"]
    if eq:
        L += ["", "[같은 기록 시간 비교 — 완료 epoch 로그만, 보간 없음]", f"  T* = {fmt_s(eq['t_star_s'])} ({eq['t_star_cond']} 의 전체 학습+dev 시간)"]
        for c, v in eq["by_cond"].items():
            L.append(f"  {c}: T* 안 마지막 완료 epoch {v['epoch']} · 그때까지 best dev {fmt_pct(v['best_dev_accuracy_within'])} (epoch {v['best_epoch_within']})"
                     if v["epoch"] is not None else f"  {c}: T* 안에 끝난 epoch 없음")
    dg = (d["diag"] or {}).get("states") or {}
    if dg:
        L += ["", "[공통 상태 진단 — 같은 상태·같은 train anchor 100 에서 두 규칙 후보 (적용하지 않음)]"]
        hdr2 = ["상태", "cos_W 전체", "cos_W 배치평균", "||ΔW_T||/||ΔW_S||", "dot(G_W,ΔW) SGD", "dot(G_W,ΔW) TRACE", "가상 ΔCE SGD", "가상 ΔCE TRACE",
                "max P", "유효 입력"]
        tab2 = []
        for s, g in dg.items():
            rs, rt = g["rules"]["CE_SGD"], g["rules"]["TRACE_RATIO"]
            tab2.append([s, fmt_f(g["cos_W_trace_vs_sgd_full"], 3), fmt_f(g["cos_W_trace_vs_sgd_batch_weighted_mean"], 3), fmt_f(g["norm_ratio_W_trace_over_sgd"], 4),
                         fmt_f(rs["dot_GW_dW"], 3), fmt_f(rt["dot_GW_dW"], 3), fmt_f(rs["virtual_dCE_full"], 3), fmt_f(rt["virtual_dCE_full"], 3),
                         fmt_f(g["P"]["mean_max_P"], 3), fmt_f(g["P"]["mean_effective_inputs"], 1)])
        L += _table(hdr2, tab2)
        L.append("  · cos_W 전체 = anchor 전체 평균 교정 벡터의 cosine, 배치평균 = 16 개 배치별 cosine 의 표본 수 가중 평균 (서로 다른 지표). "
                 "특징 std 와 배분 비중의 순위 상관: " + " · ".join(f"{s} {fmt_f(v, 3)}" for s, v in ((d['diag'] or {}).get('spearman_std_vs_share') or {}).items()))
    L += [""] + interpretations(run, d)
    L += ["", "[시간]", "  조건별 (checkpoint 와 함께 저장된 계산 시간): " + " · ".join(
        f"{c} 학습 {fmt_s((t or {}).get('train_s'))} · dev {fmt_s((t or {}).get('dev_s'))} · 진단 {fmt_s((t or {}).get('diag_s'))}" for c, t in tim["by_condition"].items()),
          f"  세션 계산 시간 합 {fmt_s(tim['active_s_sum'])} · 달력 경과 {fmt_s(tim['calendar_elapsed_s'])} (멈춘 시간 포함)"]
    L += ["", "[주의]",
          "  · test 는 과거 실험과 자료 준비에서 이미 평가된 자료라 blind test 가 아니다. 이번 실행의 학습·선택에는 쓰지 않았다 (selection_lock.json 뒤에만 열었다).",
          "  · 원래 C head 와 기존 판독기는 참고 결과다. 새 CE_SGD 는 고정된 C 특징에서 공통 초기 head 를 새로 학습한 대조군이다.",
          "  · TRACE_RATIO_D146 (메뉴 2) 은 고정 배수 진단이며 정확한 norm matching·최적 학습률이 아니다. 방향과 크기 효과를 완전히 분리하지 못한다."]
    L += ["", "[파일]", "  comparison.csv · epoch_metrics.csv · diagnostics.json · feature_diagnostics.csv · test_results.json · timing.json · selection_lock.json · "
                        "initial_head.npz · cond_*/ (best.npz · last.npz · history.json · *_state.json) · confusion/"
          + (" · figures/ (" + ", ".join(figs) + ")" if figs else " · (Matplotlib 없음: 그림 생략, 숫자 결과는 모두 저장)")]
    atomic_write_bytes(run.dir / "summary_ko.txt", ("\n".join(L) + "\n").encode("utf-8"))
    return {"figures": figs, "rows": len(d["rows"])}


# ======================================================================
# 실행 만들기 · 이어하기 · 화면 · 명령 줄
# ======================================================================
MENU_CONDS = {"1": list(CONDS_BASE), "2": list(ALL_CONDS), "3": list(ALL_CONDS)}


def build_settings(epochs: int, batch: int, eta: float, smoke: bool) -> dict[str, Any]:
    s = json.loads(dumps(SETTINGS, indent=None))
    s["epochs"], s["batch_size"], s["eta"] = int(epochs), int(batch), float(eta)
    s["mode"] = "SMOKE_ONLY" if smoke else "REGULAR"
    return s


def default_out_root() -> Path:
    try:
        return Path(__file__).resolve().parent / "runs_v15"
    except NameError:
        return Path.cwd() / "runs_v15"


def unique_run_dir(out_root: Path, smoke: bool) -> Path:
    base = Path(out_root) / f"run_{local_stamp()}{'_SMOKE_ONLY' if smoke else ''}"
    p, k = base, 2
    while p.exists():
        p, k = Path(f"{base}_{k}"), k + 1
    return p


def plan_text(ctx: dict[str, Any], S: dict[str, Any], conds: Sequence[str], smoke: bool) -> list[str]:
    n = {s: len(ctx["rows"][s]) for s in ("train", "dev")}
    nb = int(math.ceil(n["train"] / int(S["batch_size"])))
    out = [f"  자료: train {n['train']:,} · dev {n['dev']:,}" + (" (SMOKE_ONLY 고정 부분집합, 클래스 균형) · test 미사용" if smoke else f" · test {ctx['n']['test']:,} (선택 잠금 뒤에만)")
           + f" · 특징 146 차원 raw (표준화 없음) · 범위 {ctx['data']['train']['min']:.4g} ~ {ctx['data']['train']['max']:.4g}"]
    for c in conds:
        out.append(f"  {c}: {RULE_KO[c]} · bias 는 공통 규칙 · {S['epochs']} epoch × {nb:,} 배치 (배치 {S['batch_size']}, η {S['eta']})")
    out.append("  같은 초기 head (W 비영 · b = 0) 의 독립 복사본 · 같은 순열 · 조기 종료 없음 · best = dev 정확도 → CE → 이른 epoch (epoch 0 포함)")
    out.append("  그다음: 고정 best/last 재평가 → 공통 상태 진단 (train anchor 100) → selection_lock.json → " +
               ("(test 미사용)" if smoke else "test · 참고 head (IMPORTED_REFERENCE) 평가 · 참고 결과 대조") + " → summary_ko.txt")
    out.append("  계산 규모는 작다 (1,470 파라미터, CPU float64). 조건 사이에 다시 묻지 않는다 (Ctrl+C = 안전한 경계에서 저장 후 멈춤).")
    return out


def create_run(features: Any, out_root: Path, conds: Sequence[str], epochs: int, batch: int, eta: float, *, smoke: bool = False,
               allow_synthetic: bool = False, confirm: Callable[[], bool] | None = None, clock: Callable[[], float] | None = None) -> Run | None:
    if epochs < 1 or batch < 1 or not (eta > 0 and math.isfinite(eta)):
        raise V15Error("epoch·batch 는 1 이상, η 는 양의 유한값이다.")
    t0 = time.perf_counter()
    out_root = ensure_dir(out_root)
    inp = FeatureInput(features, allow_synthetic=allow_synthetic)
    say(f"  특징 폴더: {inp.dir}")
    smoke_cfg = {"train": int(SETTINGS["smoke"]["train"]), "dev": int(SETTINGS["smoke"]["dev"])} if smoke else None
    ctx = inp.validate(smoke=smoke_cfg)
    S = build_settings(epochs, batch, eta, smoke)
    say("\n[실행 계획]")
    for ln in plan_text(ctx, S, conds, smoke):
        say(ln)
    if confirm is not None and not confirm():
        say("  시작하지 않았다.")
        return None
    run_dir = unique_run_dir(out_root, smoke)
    ensure_dir(run_dir)
    jobs = plan_jobs(conds, smoke)
    jobs[0]["status"] = "done"
    jobs[0]["utc_done"] = utc_now()
    req = [c for c in ctx["checks"] if c["required"]]
    cfg = {"format": RUN_FORMAT, "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "created_utc": utc_now(), "smoke": smoke,
           "result_label": "SMOKE_ONLY" if smoke else "REGULAR", "synthetic": ctx["synthetic"], "seed": ctx["seed"], "settings": S, "conditions": list(conds),
           "rules_ko": {c: RULE_KO[c] for c in conds},
           "input": {"features": str(inp.dir), "manifest_sha256": ctx["manifest_sha256"], "known_package_manifest": ctx["manifest_sha256"] == EXPECTED_MANIFEST_SHA256,
                     "input_id": ctx["input_id"], "source": ctx["manifest"].get("source"),
                     "checks_summary": {"required_total": len(req), "required_passed": sum(1 for c in req if c["ok"])}},
           "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": sys.platform},
           "notes_ko": {"equal_eta": "같은 η 는 같은 실제 W 갱신 크기를 뜻하지 않는다 (P 가 146 개에 나뉜다).",
                        "d146": "TRACE_RATIO_D146 은 고정 배수 진단이며 정확한 norm matching 이 아니다."},
           "jobs_planned": [j["id"] for j in jobs]}
    manifest = {"format": "cortex_v15/input_manifest/1", "utc": utc_now(), "features_dir": str(inp.dir), "manifest_sha256": ctx["manifest_sha256"],
                "manifest": ctx["manifest"], "files_checked": ctx["files"], "checks": ctx["checks"],
                "split": {s: {"n": int(len(ctx["rows"][s])), "rows_sha256": sha256_array(ctx["rows"][s]),
                              "class_counts": np.bincount(ctx["data"][s]["y"][ctx["rows"][s]], minlength=N_CLASSES).tolist()} for s in ("train", "dev")},
                "initial_head": {"sha256": ctx["initial_sha256"], "arrays": ctx["initial_names"]},
                "note_ko": "입력 폴더는 읽기만 했다. test 특징·라벨 본문과 참고 결과 JSON 은 선택 잠금 뒤에만 확인한다."}
    write_json(run_dir / "config.json", cfg)
    write_json(run_dir / "input_manifest.json", manifest)
    state = {"format": STATE_FORMAT, "program": PROGRAM, "version": VERSION, "run": run_dir.name, "created_utc": utc_now(), "created_unix": time.time(), "smoke": smoke,
             "phase": "running", "current_job": None, "jobs": jobs, "seq": 0, "time": {"input_s": time.perf_counter() - t0}, "results": {}, "test": {},
             "identity": {"program_sha256": cfg["program_sha256"], "settings_sha256": sha256_text(dumps(S, indent=None)), "input_id": ctx["input_id"],
                          "conditions": list(conds), "smoke": smoke}}
    run = Run(run_dir, cfg, state)
    run.attach(inp, ctx)
    if clock is not None:
        run.clock = clock
    run.save_state()
    say(f"  새 v15 실행 폴더: {run_dir}")
    return run


def open_run(run_dir: Path, features_override: Any = None, *, allow_synthetic: bool = False, clock: Callable[[], float] | None = None) -> Run:
    run_dir = Path(run_dir)
    if not (run_dir / "config.json").is_file() or not (run_dir / "state.json").is_file():
        raise V15Error(f"{run_dir} 는 v15 실행 폴더가 아니다 (config.json·state.json 없음).")
    cfg, state = read_json(run_dir / "config.json"), read_json(run_dir / "state.json")
    if cfg.get("format") != RUN_FORMAT or state.get("format") != STATE_FORMAT:
        raise V15Error(f"{run_dir} 는 이 프로그램 ({RUN_FORMAT}) 의 실행 폴더가 아니다.")
    probs = []
    if state["identity"]["program_sha256"] != program_sha():
        probs.append("소스 파일이 실행을 만든 때와 다르다 (SHA256)")
    if sha256_text(dumps(cfg["settings"], indent=None)) != state["identity"]["settings_sha256"] or list(cfg["conditions"]) != state["identity"]["conditions"] \
            or bool(cfg.get("smoke")) != bool(state["identity"].get("smoke")):
        probs.append("config.json 의 설정·조건이 저장 상태와 다르다")
    if probs:
        raise V15Error(f"{run_dir} 를 이어 갈 수 없다 — " + "; ".join(probs) + ". 같은 소스·설정으로 이어 가야 연속 실행과 같은 결과를 기대할 수 있다.")
    inp = FeatureInput(features_override or cfg["input"]["features"], allow_synthetic=allow_synthetic or bool(cfg.get("synthetic")))
    say(f"  입력 다시 확인: {inp.dir}")
    smoke_cfg = {"train": int(SETTINGS["smoke"]["train"]), "dev": int(SETTINGS["smoke"]["dev"])} if cfg.get("smoke") else None
    ctx = inp.validate(smoke=smoke_cfg)
    if ctx["input_id"] != cfg["input"]["input_id"]:
        raise V15Error("입력 특징 (manifest·파일 hash·행 선택) 이 실행을 만든 때와 다르다. 이어 붙이지 않는다.")
    run = Run(run_dir, cfg, state)
    run.attach(inp, ctx)
    if clock is not None:
        run.clock = clock
    return run


def progress_text(state: dict[str, Any]) -> str:
    jobs = state.get("jobs") or []
    done = sum(1 for j in jobs if j["status"] == "done")
    nxt = next((j["id"] for j in jobs if j["status"] == "pending"), None)
    return f"작업 {done}/{len(jobs)} 완료 · 다음: {nxt or '없음 (완료)'}" + (" · SMOKE_ONLY" if state.get("smoke") else "") + \
        (f" · 참고 결과 {state['reference_check']}" if state.get("reference_check") else "")


def find_runs(root: Path) -> list[Path]:
    if (root / "state.json").is_file():
        return [root]
    out = []
    with contextlib.suppress(OSError):
        for c in sorted(root.iterdir()):
            if c.is_dir() and c.name.startswith("run_") and (c / "state.json").is_file():
                out.append(c)
    return out


class QuitRequested(Exception):
    pass


_INPUT: Callable[[str], str] = input


def ask(label: str, default: str = "") -> str:
    try:
        s = _INPUT(f"{label}{f' [{default}]' if default else ''}: ").strip()
    except EOFError:
        raise QuitRequested from None
    return s or default


def ask_int(label: str, default: int, lo: int = 1) -> int:
    while True:
        s = ask(label, str(default))
        with contextlib.suppress(ValueError):
            v = int(s)
            if v >= lo:
                return v
        say(f"  {lo} 이상의 정수를 입력한다.")


def ask_float(label: str, default: float) -> float:
    while True:
        s = ask(label, repr(default))
        with contextlib.suppress(ValueError):
            v = float(s)
            if v > 0 and math.isfinite(v):
                return v
        say("  양의 실수를 입력한다.")


def ask_yes(label: str) -> bool:
    return ask(label + " (Enter = 예, n = 아니오)", "y").lower() in ("y", "yes", "예", "ㅇ")


def ask_path(label: str, default: str = "", must_exist: bool = False) -> Path:
    while True:
        s = ask(label, default)
        if not s:
            say("  경로를 입력한다 (0 = 종료).")
            continue
        if s.strip() == "0":
            raise QuitRequested
        try:
            p = clean_user_path(s)
        except V15Error as exc:
            say(f"  {exc}")
            continue
        if must_exist and not p.exists():
            say(f"  없는 경로다: {p}")
            continue
        return p


def _default_features() -> str:
    with contextlib.suppress(OSError):
        if Path(DEFAULT_FEATURES).is_dir():
            return DEFAULT_FEATURES
        here = Path(__file__).resolve().parent / "fixed_C_IT_features_20261205"
        if (here / "manifest.json").is_file():
            return str(here)
    return ""


def run_and_report(run: Run) -> int:
    try:
        run.execute()
    except Interrupted as exc:
        say(f"\n[멈춤] {exc}\n  이어 가려면: 다시 Run → 메뉴 4 → {run.dir}   (명령 줄: --resume \"{run.dir}\")")
        return 130
    except KeyboardInterrupt:
        say(f"\n[즉시 멈춤] 마지막 checkpoint 부터 이어 갈 수 있다 (메뉴 4 → {run.dir}).")
        return 130
    except V15Error as exc:
        with contextlib.suppress(Exception):
            run.state.setdefault("events", []).append({"utc": utc_now(), "error": str(exc)[:2000]})
            write_json(run.dir / "state.json", run.state)
        say(f"\n[오류] {exc}\n  실행 폴더: {run.dir}")
        return 1
    rc = run.state.get("reference_check")
    say(f"\n완료: {run.dir}\n  요약: {run.dir / 'summary_ko.txt'}\n  비교표: {run.dir / 'comparison.csv'}"
        + ("\n  [주의] 참고 결과가 일치하지 않는다 — 결과를 신뢰 가능한 완료로 처리하지 않는다 (summary_ko.txt 참고)." if rc == "mismatch" else "")
        + ("\n  [참고] 참고 결과 파일의 일부 항목을 대조하지 못했다 (summary_ko.txt 참고)." if rc == "unverified" else ""))
    return 2 if rc == "mismatch" else 0


def show_summary(p: Path) -> int:
    runs = find_runs(p)
    if not runs:
        say(f"  {p} 에 v15 실행 폴더가 없다.")
        return 1
    for r in runs:
        st = read_json(r / "state.json")
        say(f"\n=== {r.name} — {progress_text(st)}")
        if (r / "summary_ko.txt").is_file():
            say((r / "summary_ko.txt").read_text(encoding="utf-8"))
    return 0


def _menu_new(choice: str) -> int:
    smoke = choice == "3"
    f = ask_path("특징 폴더 (fixed_C_IT_features_20261205: manifest.json · *_features.npy …)", _default_features(), must_exist=True)
    o = ask_path("결과 루트 폴더", str(default_out_root()))
    if smoke:
        epochs, batch, eta = int(SETTINGS["smoke"]["epochs"]), int(SETTINGS["batch_size"]), float(SETTINGS["eta"])
        say(f"  빠른 검사: train {SETTINGS['smoke']['train']:,} · dev {SETTINGS['smoke']['dev']:,} · {epochs} epoch · 배치 {batch} · η {eta} · 세 조건 (test 미사용)")
    else:
        epochs = ask_int("공통 epoch", int(SETTINGS["epochs"]))
        batch = ask_int("공통 배치", int(SETTINGS["batch_size"]))
        eta = ask_float("공통 η", float(SETTINGS["eta"]))
    run = create_run(f, o, MENU_CONDS[choice], epochs, batch, eta, smoke=smoke, confirm=lambda: ask_yes("\n위 계획으로 시작하는가?"))
    return 0 if run is None else run_and_report(run)


def interactive() -> int:
    say(f"\n고정된 C 의 IT 특징: 출력층 SGD 와 활동 비율 TRACE 비교   ({PROGRAM} {VERSION})\n")
    say("  1. 기본 전체 비교: CE_SGD vs TRACE_RATIO")
    say("  2. 전체 비교 + 규모 보조 조건: 위 두 조건 + TRACE_RATIO_D146")
    say("  3. 빠른 동작 검사: 실제 특징 일부, 2 epoch, test 미사용")
    say("  4. 중단한 실행 이어하기")
    say("  5. 저장 결과 요약 보기")
    say("  6. 자체 검사 (--self-test와 동일)")
    say("  0. 종료\n")
    try:
        c = ask("선택", "1")
        if c == "0":
            return 0
        if c in ("1", "2", "3"):
            return _menu_new(c)
        if c == "4":
            p = ask_path("이어 갈 v15 실행 폴더 (또는 runs_v15 폴더)", str(default_out_root()), must_exist=True)
            runs = [r for r in find_runs(p) if read_json(r / "state.json").get("phase") != "done"]
            if not runs:
                say("  이어 갈 미완료 v15 실행이 없다.")
                return 1
            if len(runs) > 1:
                for i, r in enumerate(runs, 1):
                    say(f"    {i}. {r.name} — {progress_text(read_json(r / 'state.json'))}")
                runs = [runs[min(max(ask_int('  번호', len(runs)), 1), len(runs)) - 1]]
            r = runs[0]
            say(f"  {r.name}: {progress_text(read_json(r / 'state.json'))}")
            cfg = read_json(r / "config.json")
            ov = None
            if not Path(cfg["input"]["features"]).exists():
                ov = ask_path("기록된 특징 폴더가 없다. 같은 자료의 새 경로", "", must_exist=True)
            return run_and_report(open_run(r, ov))
        if c == "5":
            return show_summary(ask_path("v15 실행 폴더 (또는 runs_v15 폴더)", str(default_out_root()), must_exist=True))
        if c == "6":
            return self_test()
        say("  0~6 중에서 고른다.")
        return 1
    except QuitRequested:
        return 0
    except V15Error as exc:
        say(f"\n[중단] {exc}")
        return 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="고정된 C IT 특징의 출력층 CE_SGD / TRACE_RATIO 비교. 인자 없이 실행하면 한국어 메뉴.")
    ap.add_argument("--features", help="fixed_C_IT_features_20261205 폴더 (manifest.json 포함)")
    ap.add_argument("--out", default=None, help="결과 루트 (기본: 이 .py 옆 runs_v15)")
    ap.add_argument("--menu", choices=("1", "2", "3"), default="1", help="1 기본 두 조건 · 2 세 조건 · 3 빠른 동작 검사 (SMOKE_ONLY)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=SETTINGS["batch_size"])
    ap.add_argument("--eta", type=float, default=SETTINGS["eta"])
    ap.add_argument("--yes", action="store_true", help="실행 계획 확인 없이 시작")
    ap.add_argument("--resume", default=None, help="이어 갈 v15 실행 폴더")
    ap.add_argument("--summary", default=None, help="v15 실행 폴더의 요약 보기")
    ap.add_argument("--self-test", action="store_true", help="작은 합성 자체 검사 (임시 폴더)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    if np is None:
        say(f"NumPy 가 없다 — 자동으로 설치하지 않는다.\n  {_NUMPY_ERROR}\n  설치: pip install numpy")
        return 2
    if sys.version_info < (3, 10):
        say("Python 3.10 이상이 필요하다.")
        return 2
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(errors="replace")                              # 한글 외 기호를 못 쓰는 콘솔에서도 멈추지 않게
    args = build_parser().parse_args(argv)
    try:
        if args.self_test:
            return self_test()
        if args.summary:
            return show_summary(clean_user_path(args.summary))
        if args.resume:
            return run_and_report(open_run(clean_user_path(args.resume)))
        if args.features:
            smoke = args.menu == "3"
            epochs = args.epochs if args.epochs is not None else (int(SETTINGS["smoke"]["epochs"]) if smoke else int(SETTINGS["epochs"]))
            out = clean_user_path(args.out) if args.out else default_out_root()
            run = create_run(args.features, out, MENU_CONDS[args.menu], epochs, args.batch, args.eta, smoke=smoke,
                             confirm=None if args.yes else (lambda: ask_yes("\n위 계획으로 시작하는가?")))
            return 0 if run is None else run_and_report(run)
    except QuitRequested:
        return 0
    except V15Error as exc:
        say(f"\n[중단] {exc}")
        return 1
    except KeyboardInterrupt:
        say("\n[중단] Ctrl+C — 실행을 만들기 전이라 저장한 것이 없다 (입력 폴더는 그대로).")
        return 130
    try:
        return interactive()
    except KeyboardInterrupt:
        say("\n[중단] Ctrl+C")
        return 130


# ======================================================================
# 메뉴 6 / --self-test: 작은 합성 자체 검사 (임시 폴더, SYNTHETIC 표시). 실제 특징 자료의 실험이 아니다.
# ======================================================================
def make_synthetic_features(folder: Path, n: dict[str, int] | None = None, seed: int = 7) -> Path:
    """manifest 형식이 실제 자료와 같은 합성 폴더 (manifest 에 synthetic: true — 정규 실행은 받지 않는다)."""
    n = n or {"train": 300, "dev": 150, "test": 150}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    centers = np.abs(rng.normal(0.0, 1.0, (N_CLASSES, FEATURE_DIM)))
    files: dict[str, Any] = {}

    def put_npy(name: str, a: np.ndarray) -> None:
        np.save(folder / name, a)
        p = folder / name
        files[name] = {"bytes": int(p.stat().st_size), "sha256": sha256_file(p), "shape": list(a.shape), "dtype": a.dtype.name}

    base = {"train": 0, "dev": n["train"]}                                    # 공식 train 번호를 train·dev 가 겹치지 않게 나눈다
    for s in SPLITS:
        y = np.arange(n[s], dtype=np.int64) % N_CLASSES
        rng.shuffle(y)
        X = np.maximum(centers[y] + rng.normal(0.0, 0.8, (n[s], FEATURE_DIM)), 0.0).astype(np.float32)
        X[:, :3] = 0.0                                                          # 늘 0 인 특징 몇 개 (분모·배분 진단용)
        ids = np.stack([np.full(n[s], 1 if s == "test" else 0, np.int64), np.arange(n[s], dtype=np.int64) + base.get(s, 0)], axis=1)
        put_npy(f"{s}_features.npy", X)
        put_npy(f"{s}_labels.npy", y)
        put_npy(f"{s}_ids.npy", ids)
    W0 = rng.normal(0.0, 0.001, (N_CLASSES, FEATURE_DIM))
    W0[W0 == 0] = 1e-6
    heads = {"initial_head.npz": (W0, np.zeros(N_CLASSES)), "reference_C_head.npz": (rng.normal(0, 0.05, (N_CLASSES, FEATURE_DIM)), rng.normal(0, 0.1, N_CLASSES)),
             "reference_C_probe_raw.npz": (centers * 0.3 - 0.1, np.zeros(N_CLASSES))}
    for name, (W, b) in heads.items():
        np.savez(folder / name, W=np.asarray(W, np.float64), b=np.asarray(b, np.float64))
        files[name] = {"bytes": int((folder / name).stat().st_size), "sha256": sha256_file(folder / name)}
    ref: dict[str, Any] = {"note": "synthetic reference results"}
    for key, name in (("reference_C_head", "reference_C_head.npz"), ("reference_C_probe_raw", "reference_C_probe_raw.npz")):
        W, b = heads[name]
        ref[key] = {}
        for s in ("dev", "test"):
            X = np.load(folder / f"{s}_features.npy")
            y = np.load(folder / f"{s}_labels.npy")
            r = evaluate(np.asarray(W, np.float64), np.asarray(b, np.float64), X, y)
            ref[key][s] = {"accuracy": r["accuracy"], "ce": r["ce"], "confusion": r["confusion"]}
    (folder / REF_RESULTS_FILE).write_text(json.dumps(ref), encoding="utf-8")
    files[REF_RESULTS_FILE] = {"bytes": int((folder / REF_RESULTS_FILE).stat().st_size), "sha256": sha256_file(folder / REF_RESULTS_FILE)}
    man = {"format": MANIFEST_FORMAT, "synthetic": True, "feature_state": EXPECTED_FEATURE_STATE, "feature_layer": EXPECTED_FEATURE_LAYER,
           "feature_dim": FEATURE_DIM, "classes": list(range(N_CLASSES)), "feature_dtype": "float32", "features_standardized": False, "n": n,
           "seed": 20251011, "source": dict(EXPECTED_SOURCE), "files": files}
    (folder / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return folder


class _FakeClock:
    """호출할 때마다 1 초씩 가는 모의 시계 (pause 는 jump 로 흉내 낸다)."""

    def __init__(self) -> None:
        self.t = 0.0
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        self.t += 1.0
        return self.t

    def jump(self, sec: float) -> None:
        self.t += float(sec)


def self_test() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="cortex_v15_selftest_"))
    say(f"\n[self-test] 임시 폴더 {tmp} (합성 자료만 사용 — SYNTHETIC, 실제 특징 실험이 아니다)")
    results: list[dict[str, Any]] = []
    g = globals()

    def rec(name: str, ok: Any, detail: str = "") -> None:
        results.append({"check": name, "ok": bool(ok), "detail": detail})
        say(f"  [{'통과' if ok else '실패'}] {name}" + (f" — {detail}" if detail else ""))

    def guard(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:                                               # noqa: BLE001 — 검사 하나의 실패가 나머지를 막지 않게
            rec(name, False, f"{type(exc).__name__}: {exc}")

    def ce_mean(W: np.ndarray, b: np.ndarray, H: np.ndarray, y: np.ndarray) -> float:
        return float(-head_forward(W, b, H)[1][np.arange(len(y)), y].mean())

    # ---- 1. CE_SGD 의 명시적 gradient = float64 중앙 차분 (배치 평균 · bias 식)
    def t_grad() -> None:
        rng = np.random.default_rng(1)
        D, Bn = 5, 7
        W, b = rng.normal(0, 0.7, (N_CLASSES, D)), rng.normal(0, 0.3, N_CLASSES)
        H, y = rng.normal(0, 1.0, (Bn, D)), rng.integers(0, N_CLASSES, Bn)
        eta = 0.1
        c = candidate("CE_SGD", W, b, H, y, eta)
        gW, gb = -c["dW"] / eta, -c["db"] / eta
        eps = 1e-6
        nW = np.zeros_like(W)
        for k in range(N_CLASSES):
            for i in range(D):
                Wp, Wm = W.copy(), W.copy()
                Wp[k, i] += eps
                Wm[k, i] -= eps
                nW[k, i] = (ce_mean(Wp, b, H, y) - ce_mean(Wm, b, H, y)) / (2 * eps)
        nb = np.zeros_like(b)
        for k in range(N_CLASSES):
            bp, bm = b.copy(), b.copy()
            bp[k] += eps
            bm[k] -= eps
            nb[k] = (ce_mean(W, bp, H, y) - ce_mean(W, bm, H, y)) / (2 * eps)
        e = max(float(np.abs(gW - nW).max()), float(np.abs(gb - nb).max()))
        p = head_forward(W, b, H)[2]
        manual_db = eta * (onehot(y) - p).sum(axis=0) / Bn
        rec("CE_SGD 명시 gradient = 중앙 차분 (float64) · Δb = η·mean(t − p)", e < 1e-8 and np.allclose(c["db"], manual_db, rtol=0, atol=1e-15),
            f"최대 차 {e:.1e}")
    guard("CE_SGD gradient", t_grad)

    # ---- 2·3. P 정규화 축 · 분모 0 · W=[1,1]·h=[1,3] 손계산
    def t_ratio() -> None:
        rng = np.random.default_rng(2)
        D = 4
        W = rng.normal(0, 1, (N_CLASSES, D))
        W[3] = 0.0                                                              # 클래스 3: 분모 0
        H = np.abs(rng.normal(0, 1, (5, D)))
        H[2] = 0.0                                                              # 표본 2: 분모 0
        P, S = ratio_P(W, H)
        pos = S > 0
        sums = P.sum(axis=2)
        rec("S > 0 인 표본·클래스마다 Σ_i P = 1 · S = 0 이면 P = 0 · 클래스·배치 축으로 정규화하지 않음",
            np.allclose(sums[pos], 1.0, atol=1e-15) and float(np.abs(P[~pos]).max()) == 0.0 and not np.allclose(P.sum(axis=1), 1.0)
            and not np.allclose(P.sum(axis=0), 1.0), f"Σ_k P (예) {P.sum(axis=1)[0, :2].round(3).tolist()}")
        W2 = np.full((N_CLASSES, 2), 0.5)
        W2[0] = [1.0, 1.0]
        H2 = np.array([[1.0, 3.0]])
        y2 = np.array([0])
        P2, _S2 = ratio_P(W2, H2)
        eta = 0.2
        p = head_forward(W2, np.zeros(N_CLASSES), H2)[2]
        d0 = 1.0 - p[0, 0]
        c = candidate("TRACE_RATIO", W2, np.zeros(N_CLASSES), H2, y2, eta)
        hand = eta * d0 * np.array([1.0 * 0.25, 3.0 * 0.75])
        rec("W = [1,1] · h = [1,3] → P = [1/4, 3/4] · ΔW = η·δ·h·P 손계산", np.allclose(P2[0, 0], [0.25, 0.75], atol=1e-15)
            and np.allclose(c["dW"][0], hand, atol=1e-15), f"P {P2[0, 0].tolist()} · ΔW {c['dW'][0].round(6).tolist()} / 손계산 {hand.round(6).tolist()}")
    guard("P 정규화", t_ratio)

    # ---- 4. 균등 P = 1/D 이면 TRACE = SGD/D, D 배 보조 = SGD, Δb 는 모두 같음
    def t_uniform() -> None:
        rng = np.random.default_rng(3)
        D, Bn = 6, 5
        W = np.repeat(np.abs(rng.normal(0.5, 0.2, (N_CLASSES, 1))), D, axis=1)
        H = np.repeat(np.abs(rng.normal(1.0, 0.3, (Bn, 1))), D, axis=1)
        y = rng.integers(0, N_CLASSES, Bn)
        b = rng.normal(0, 0.1, N_CLASSES)
        cs, ct, cd = (candidate(r, W, b, H, y, 0.05) for r in ("CE_SGD", "TRACE_RATIO", COND_D146))
        rec("균등 P = 1/D: TRACE ΔW = SGD/D · D 배 보조 ΔW = SGD · Δb 셋 다 같음 (운영 D = 146)",
            np.allclose(ct["dW"], cs["dW"] / D, rtol=1e-12, atol=0) and np.allclose(cd["dW"], cs["dW"], rtol=1e-12, atol=0)
            and np.array_equal(cs["db"], ct["db"]) and np.array_equal(cs["db"], cd["db"]), f"D = {D}")
    guard("균등 P", t_uniform)

    # ---- 5. 부호 · W = 0 · H = 0
    def t_signs() -> None:
        b = np.zeros(N_CLASSES)
        W = np.full((N_CLASSES, 2), 0.3)
        W[1] = [-2.0, 1.0]
        H = np.array([[-1.0, 2.0]])
        y = np.array([1])
        p = head_forward(W, b, H)[2]
        d1 = 1.0 - p[0, 1]
        c = candidate("TRACE_RATIO", W, b, H, y, 1.0)
        rec("음수 W·음수 H: score 만 절댓값, 갱신은 δ·H 의 부호 (sign(W) 를 곱하지 않음)",
            np.allclose(c["dW"][1], [d1 * -1.0 * 0.5, d1 * 2.0 * 0.5], atol=1e-15) and c["dW"][1][0] < 0 < c["dW"][1][1], f"ΔW[1] {c['dW'][1].round(4).tolist()}")
        W0 = np.zeros((N_CLASSES, 3))
        H3 = np.array([[1.0, 2.0, 3.0], [0.5, 0.0, 1.0]])
        y3 = np.array([2, 5])
        ct, cs = candidate("TRACE_RATIO", W0, b, H3, y3, 0.1), candidate("CE_SGD", W0, b, H3, y3, 0.1)
        W1 = np.full((N_CLASSES, 3), 0.4)
        W1[:, 1] = 0.0
        c1 = candidate("TRACE_RATIO", W1, b, H3, y3, 0.1)
        Hz = np.zeros((2, 3))
        cz = candidate("TRACE_RATIO", W1, b, Hz, y3, 0.1)
        rec("W 전체 0 → TRACE ΔW = 0 (SGD 는 학습) · 개별 W = 0 연결은 ΔW = 0 · H = 0 → ΔW = 0 이지만 Δb ≠ 0",
            float(np.abs(ct["dW"]).max()) == 0.0 and float(np.abs(cs["dW"]).max()) > 0 and float(np.abs(c1["dW"][:, 1]).max()) == 0.0
            and float(np.abs(c1["dW"][:, 0]).max()) > 0 and float(np.abs(cz["dW"]).max()) == 0.0 and float(np.abs(cz["db"]).max()) > 0, "")
    guard("부호·0", t_signs)

    # ---- 6·7·8. 같은 old snapshot · 후보는 원본 불변 · 조각 합산 = 전체 · 마지막 작은 배치 · 복사본 평가
    def t_snapshot() -> None:
        rng = np.random.default_rng(4)
        D = 8
        W, b = rng.normal(0, 0.5, (N_CLASSES, D)), rng.normal(0, 0.2, N_CLASSES)
        H, y = np.abs(rng.normal(0, 1, (16, D))), rng.integers(0, N_CLASSES, 16)
        h0 = head_sha(W, b)
        worst = 0.0
        for r in ALL_CONDS:
            full = candidate(r, W, b, H, y, 0.01)
            for ch in (1, 3, 5, 15):
                part = candidate(r, W, b, H, y, 0.01, chunk=ch)
                sc = max(float(np.abs(full["dW"]).max()), float(np.abs(full["db"]).max()), 1e-300)
                worst = max(worst, float(np.abs(full["dW"] - part["dW"]).max()) / sc, float(np.abs(full["db"] - part["db"]).max()) / sc)
        rec("표본 조각 (1·3·5·15) 의 합을 실제 표본 수로 한 번 나눔 = 배치 전체 (상대 차 ≤ 1e-12)", worst <= float(SETTINGS["tolerance"]["chunk_rel"]),
            f"최대 상대 차 {worst:.1e}")
        H4, y4 = H[:4], y[:4]
        c4 = candidate("TRACE_RATIO", W, b, H4, y4, 0.01)
        P4, _ = ratio_P(W, H4)
        d4 = onehot(y4) - head_forward(W, b, H4)[2]
        man = 0.01 * np.mean(d4[:, :, None] * H4[:, None, :] * P4, axis=0)
        rec("마지막 작은 배치 (4 개) 평균 = 요청서 식 np.mean(δ·H·P)", np.allclose(c4["dW"], man, rtol=1e-13, atol=0), "")
        c = candidate("TRACE_RATIO", W, b, H, y, 0.01)
        Wc, bc = W.copy(), b.copy()
        ce_before, ce_after = ce_mean(W, b, H, y), ce_mean(Wc + c["dW"], bc + c["db"], H, y)
        P_old, _ = ratio_P(W, H)
        P_new, _ = ratio_P(W + c["dW"], H)
        rec("후보 계산·복사본 평가 뒤 원래 W·b 해시 불변 · P 는 갱신 전 W 로 계산 (갱신 뒤 P 와 다름)", head_sha(W, b) == h0 and not np.array_equal(P_old, P_new),
            f"복사본 CE {ce_before:.5f} → {ce_after:.5f} (줄어든다고 가정하지 않는다)")
    guard("old snapshot·조각", t_snapshot)

    # ---- 참고 결과 대조기: 일치 · 불일치 · 모르는 구조 · 백분율 표기 · 다른 이름의 값 무시
    def t_refcmp() -> None:
        mk = {"accuracy": 0.8071, "ce": 0.61234567, "correct": 8071, "confusion": [[1, 0], [0, 1]]}
        ours = {h: {sp: dict(mk) for sp in SPLITS} for h in ("C_head", "C_probe_raw")}
        good = {"reference_C_head": {"test": {"accuracy": 0.8071, "ce": 0.61234567, "confusion": [[1, 0], [0, 1]]}},
                "reference_C_probe_raw": {"test_accuracy": 80.71, "test_ce": 0.6123457, "accuracy_delta_vs_v14": 0.5}}
        bad = json.loads(json.dumps(good))
        bad["reference_C_head"]["test"]["accuracy"] = 0.8072
        odd = {"summary": {"original": {"top1": 0.8071}}}
        r1, r2, r3 = (compare_reference(x, ours, 1e-6) for x in (good, bad, odd))
        rec("참고 결과 대조기: 일치 → verified · 값 하나 다름 → mismatch · 모르는 구조 → unverified · 80.71 (백분율) 허용 · accuracy_delta 는 대조하지 않음",
            r1["status"] == "verified" and r2["status"] == "mismatch" and r3["status"] == "unverified" and r1["n_mismatch"] == 0
            and not any("delta" in r["path"] for r in r1["rows"]), f"대조 {r1['n_compared']} · {r2['n_mismatch']} 불일치 · {r3['n_compared']} 대조")
    guard("참고 결과 대조기", t_refcmp)

    # ---- 9·10·12. 합성 폴더로 실행: 연속 = 중단 뒤 이어하기 · 모의 시계 · 잠금 · 변조 거부 · 메뉴 경로 · Matplotlib 없음
    syn = make_synthetic_features(tmp / "syn_features")

    log_path = tmp / "selftest_runs.log"

    @contextlib.contextmanager
    def quiet() -> Iterator[None]:
        with open(log_path, "a", encoding="utf-8") as lf, contextlib.redirect_stdout(lf):
            yield

    class _SimKill(Exception):
        """강제 종료 흉내 (저장하지 않고 즉시 빠져나간다)."""

    def run_full(out: Path, clock: _FakeClock, stop_after: int | None = None, kill_after: int | None = None, periodic: int | None = None) -> Path:
        old_save = dict(g["SETTINGS"]["save"])
        if periodic:
            g["SETTINGS"]["save"].update(every_batches=int(periodic), min_seconds=0.0)
        try:
            run = create_run(syn, out, list(ALL_CONDS), 3, 16, 0.05, allow_synthetic=True, clock=clock)
        finally:
            g["SETTINGS"]["save"].clear()
            g["SETTINGS"]["save"].update(old_save)
        calls = {"n": 0}
        orig = g["candidate"]

        def hook(*a: Any, **k: Any) -> Any:
            calls["n"] += 1
            if stop_after is not None and calls["n"] == stop_after:
                run.stop.requested = True
            if kill_after is not None and calls["n"] == kill_after:
                raise _SimKill()
            return orig(*a, **k)
        g["candidate"] = hook
        try:
            run.execute()
        except (Interrupted, _SimKill):
            pass
        finally:
            g["candidate"] = orig
        return run.dir

    def same_runs(d1: Path, d2: Path) -> bool:
        same = True
        for c in ALL_CONDS:
            for f in ("last.npz", "best.npz"):
                a, _ = load_npz(d1 / f"cond_{c}" / f)
                b_, _ = load_npz(d2 / f"cond_{c}" / f)
                same = same and np.array_equal(a["W"], b_["W"]) and np.array_equal(a["b"], b_["b"])
            l1, l2 = read_json(d1 / f"cond_{c}" / "last_state.json"), read_json(d2 / f"cond_{c}" / "last_state.json")
            same = same and l1["perm_sha256_by_epoch"] == l2["perm_sha256_by_epoch"] and l1["samples_seen"] == l2["samples_seen"] \
                and l1["best"]["epoch"] == l2["best"]["epoch"] and l1["batches_done"] == l2["batches_done"]
        return same

    def t_resume() -> None:
        first_cond = ALL_CONDS[0]
        with quiet():
            ck1 = _FakeClock()
            d1 = run_full(tmp / "cont", ck1)
            ck2 = _FakeClock()
            d2 = run_full(tmp / "intr", ck2, stop_after=40)
            st_mid = read_json(d2 / "state.json")
            mid = read_json(d2 / f"cond_{first_cond}" / "last_state.json")
            t_saved = float((mid.get("time") or {}).get("train_s", 0.0))
            ck2.jump(10000.0)
            open_run(d2, allow_synthetic=True, clock=ck2).execute()
            ck3 = _FakeClock()
            d3 = run_full(tmp / "kill", ck3, kill_after=36, periodic=5)
            _a, km = load_npz(d3 / f"cond_{first_cond}" / "last.npz")
            ck3.jump(5000.0)
            open_run(d3, allow_synthetic=True, clock=ck3).execute()
        rec("연속 실행 = 배치 중간 Ctrl+C 이어하기 (세 조건 best·last W·b 비트 · 순열 · 본 표본 수 · best epoch · 배치 수)",
            same_runs(d1, d2) and st_mid.get("phase") != "done" and read_json(d2 / "state.json").get("phase") == "done", f"중단 때 {first_cond} train_s {t_saved:.0f}")
        rec("연속 실행 = 강제 종료 뒤 정기 checkpoint (5 배치마다) 에서 이어하기", same_runs(d1, d3) and km.get("epoch") == 1 and km.get("next_batch") == 10,
            f"이어 간 지점: epoch {km.get('epoch') + 1} 배치 {km.get('next_batch') + 1}")
        fin = read_json(d2 / f"cond_{first_cond}" / "last_state.json")["time"]
        tot = sum(float(v) for v in fin.values())
        rec("모의 시계: 중단 때 저장한 시간 보존 · 멈춘 10,000 초 제외 · 중복 누적 없음 (누적 ≤ 시계 호출 수)",
            t_saved > 0 and float(fin.get("train_s", 0.0)) >= t_saved and max(float(v) for v in fin.values()) < 10000.0 and tot <= ck2.calls,
            f"train_s {fin.get('train_s'):.0f} · 모든 구간 합 {tot:.0f} · 시계 호출 {ck2.calls}")
        tr = read_json(d1 / "test_results.json")
        rec("selection lock 뒤 test · 참고 head 평가 · 참고 결과 대조 (합성 자료는 문서 점수 대조 생략)",
            (d1 / "selection_lock.json").is_file() and tr["imported_reference"]["status"] == "verified" and tr["imported_reference"]["comparison"]["n_compared"] >= 8,
            f"{tr['imported_reference']['status']} · 대조 {tr['imported_reference']['comparison']['n_compared']} 항목")
    guard("이어하기·시간", t_resume)

    def t_refuse() -> None:
        with quiet():
            run = create_run(syn, tmp / "lock", list(CONDS_BASE), 1, 16, 0.05, allow_synthetic=True)
        refused = []
        try:
            run.split_data("test")
            refused.append(False)
        except IntegrityError:
            refused.append(True)
        bad = tmp / "bad_features"
        shutil.copytree(syn, bad)
        p = bad / "train_features.npy"
        raw = bytearray(p.read_bytes())
        raw[-3] ^= 0x01
        p.write_bytes(bytes(raw))
        for case, fn in (("train 본문 변조", lambda: FeatureInput(bad, allow_synthetic=True).validate()),
                         ("합성 자료를 정규 입력으로", lambda: FeatureInput(syn).validate())):
            try:
                fn()
                refused.append(False)
            except V15Error:
                refused.append(True)
        bad2 = tmp / "bad_labels"
        shutil.copytree(syn, bad2)
        y = np.load(bad2 / "train_labels.npy")
        y[0] = 10
        np.save(bad2 / "train_labels.npy", y)
        man = read_json(bad2 / "manifest.json")
        man["files"]["train_labels.npy"]["sha256"] = sha256_file(bad2 / "train_labels.npy")
        (bad2 / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
        bad3 = tmp / "bad_dim"
        shutil.copytree(syn, bad3)
        man3 = read_json(bad3 / "manifest.json")
        man3["feature_dim"] = 145
        (bad3 / "manifest.json").write_text(json.dumps(man3), encoding="utf-8")
        for fn in (lambda: FeatureInput(bad2, allow_synthetic=True).validate(), lambda: FeatureInput(bad3, allow_synthetic=True).validate()):
            try:
                fn()
                refused.append(False)
            except V15Error:
                refused.append(True)
        cfgp = run.dir / "config.json"
        cfg = read_json(cfgp)
        cfg["settings"]["eta"] = 0.5
        cfgp.write_text(json.dumps(cfg), encoding="utf-8")
        try:
            with quiet():
                open_run(run.dir, allow_synthetic=True)
            refused.append(False)
        except V15Error:
            refused.append(True)
        rec("잠금 전 test 거부 · 본문 변조 · 합성 자료의 정규 사용 · 잘못된 라벨 · 차원 불일치 · 설정 바뀐 이어하기 거부", all(refused), str(refused))
    guard("거부", t_refuse)

    def t_menu() -> None:
        global _INPUT
        answers = iter(["3", f'"{syn}"', f'"{tmp / "메뉴 결과"}"', ""])
        old_in, old_mpl = _INPUT, sys.modules.get("matplotlib", "__absent__")
        _INPUT = lambda prompt: next(answers)                                 # noqa: E731
        sys.modules["matplotlib"] = None                                      # type: ignore[assignment]  # Matplotlib 미설치 흉내
        try:
            g["SETTINGS"]["smoke"]["train"], g["SETTINGS"]["smoke"]["dev"] = 200, 100
            with contextlib.redirect_stdout(io.StringIO()):
                orig = FeatureInput.__init__

                def init_syn(self: Any, folder: Any, *, allow_synthetic: bool = False) -> None:
                    orig(self, folder, allow_synthetic=True)
                FeatureInput.__init__ = init_syn                               # type: ignore[method-assign]
                try:
                    rc = interactive()
                finally:
                    FeatureInput.__init__ = orig                               # type: ignore[method-assign]
        finally:
            _INPUT = old_in
            g["SETTINGS"]["smoke"]["train"], g["SETTINGS"]["smoke"]["dev"] = 1000, 1000
            if old_mpl == "__absent__":
                sys.modules.pop("matplotlib", None)
            else:
                sys.modules["matplotlib"] = old_mpl                           # type: ignore[assignment]
        runs = find_runs(tmp / "메뉴 결과")
        txt = (runs[0] / "summary_ko.txt").read_text(encoding="utf-8") if runs else ""
        rec("메뉴 3 (한글·공백·따옴표 경로) → 요약 저장 · SMOKE_ONLY · test 미사용 · Matplotlib 없이도 완료",
            rc == 0 and runs and "SMOKE_ONLY" in txt and "Matplotlib 없음" in txt and not (runs[0] / "test_results.json").exists()
            and read_json(runs[0] / "state.json").get("phase") == "done", f"rc {rc}")
    guard("메뉴", t_menu)

    def t_import() -> None:
        import importlib.util                                                   # noqa: PLC0415
        wd = Path(tempfile.mkdtemp(prefix="cortex_v15_import_"))
        old = Path.cwd()
        buf = io.StringIO()
        try:
            os.chdir(wd)
            spec = importlib.util.spec_from_file_location("_cortex_v15_import_check", str(Path(__file__).resolve()))
            mod = importlib.util.module_from_spec(spec)
            with contextlib.redirect_stdout(buf):
                spec.loader.exec_module(mod)                                    # type: ignore[union-attr]
        finally:
            os.chdir(old)
        made = list(wd.iterdir())
        rec("import 만으로 메뉴·파일 생성·학습을 하지 않는다", not made and buf.getvalue() == "" and hasattr(mod, "main"), f"파일 {len(made)} · 출력 {len(buf.getvalue())} 자")
        shutil.rmtree(wd, ignore_errors=True)
    guard("import", t_import)

    n_ok = sum(1 for r in results if r["ok"])
    write_json(tmp / "selftest_report.json", {"program": PROGRAM, "version": VERSION, "utc": utc_now(), "results": results,
                                              "note_ko": "합성 자료만 쓴 자체 검사 (SYNTHETIC). 실제 고정 C 특징의 실험·smoke 가 아니다."})
    say(f"\n[self-test] {n_ok}/{len(results)} 통과 (합성 자료) · 보고서 {tmp / 'selftest_report.json'} · 내부 실행 기록 {log_path}")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
