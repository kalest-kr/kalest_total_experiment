#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TRACE 학습 범위 비교 — cortex_v14_trace_scope_compare.py (버전 14.0.0)

[목적] 같은 raw TRACE 규칙을 학습 범위만 달리해 세 번 학습하고 비교한다 (한 seed 의 짝지은 비교).
  A  TRACE_V4_IT        : V4·IT 의 L4/L2/L3 로 들어오는 간선 gain 학습 (V1·V2 동결, 입력 = 고정 V2/L3 캐시)
  B  TRACE_V2_V4_IT     : V2·V4·IT 학습 (V1 동결, 입력 = 고정 V1/L3 캐시)
  C  TRACE_V1_V2_V4_IT  : V1·V2·V4·IT 학습 (Retina/LGN 전처리만 고정, 입력 = LGN 캐시)
  세 조건 모두 선형 head W·b (1,470 개) 를 같은 규칙으로 학습한다. 간선은 '수신 층' 기준으로 센다.
  q·threshold·연결 주소·기본 가중치 w0·부호·L6 이웃·계수는 고정이고 간선마다 양의 gain γ = 1 + res 만 학습한다.
  학습률·epoch·배치·순열·초기 상태가 같다는 것이 같은 갱신량·같은 계산량을 뜻하지는 않는다 (학습 파라미터 수가 다르다).

[필수 패키지] — 자동 설치하지 않는다
  Python 3.10 이상, NumPy, PyTorch (CPU 또는 CUDA), Pillow (MNIST 영상 → Retina/LGN 전처리)
      pip install numpy pillow
      PyTorch: https://pytorch.org 의 설치 안내에서 자기 환경 (CPU / CUDA 판) 명령을 고른다. 예) pip install torch
  선택: Matplotlib (그림). 없어도 CSV·JSON·한국어 요약은 만든다.   pip install matplotlib

[입력]
  1) baseline 폴더: 같은 v12 run 에서 나온 config.json · frozen_stem.npz · split_ids.npz · cache_manifest.json
     (전달 패키지의 baseline/ 폴더, 또는 원래 v12 run 폴더. 학습 완료된 best 가 아니라 공통 초기 상태다)
     예) C:\\Users\\<사용자>\\PyCharmMiscProject\\runs_v12\\run_20261123_043527
  2) 공식 MNIST gzip IDX 4 개가 있는 폴더 (train-images/labels, t10k-images/labels; 폴더 안 MNIST/raw/ 또는 raw/ 도 찾는다)
     예) C:\\Users\\<사용자>\\PyCharmMiscProject\\mnist_cach   — 없으면 화면에서 내려받기를 고를 수 있다 (자동으로 내려받지 않는다)
  원본 baseline·MNIST·기존 캐시는 읽기만 한다. 결과는 이 .py 옆 runs_v14/ (또는 지정 폴더) 의 새 run 폴더에 쓴다.

[PyCharm 에서 실행]
  이 파일을 열고 Run → 메뉴 1 (Enter) → baseline 폴더 · MNIST 폴더 · 결과 폴더 · 장치 · epoch · 배치 (Enter = 기본값)
  → 실행 계획·캐시·메모리 예상 표시 → 확인하면 입력 검증 → 공통 캐시 (LGN·V1/L3·V2/L3) → 공통 초기 상태 → 일치 검사
  → A·B·C 학습 (각 100 epoch) → 고정 재평가·IT 판독기 3 개·기본 진단 → 선택 잠금 → test → summary_ko.txt 까지 진행한다.
  메뉴 2: 빠른 동작 검사 (train 1,000 · dev 1,000 실제 MNIST 부분집합, 2 epoch, test 미사용, 결과에 SMOKE_ONLY 표시)
  메뉴 3: 중단한 실행 이어하기   메뉴 4: 저장 결과 요약 보기
  메뉴 5: 저장 상태 상세 진단 (V1/V2/IT 층별 판독, 같은 상태 TRACE 대 정확 미분 비교 — 기본 학습에 넣지 않는 사후 분석)
  메뉴 6: 자체 검사 (--self-test 와 같다; 합성 입력, 임시 폴더)
  명령 줄 (보조): python cortex_v14_trace_scope_compare.py --baseline <폴더> --mnist <폴더> [--out <폴더>] [--menu 1|2] [--device auto|cpu|cuda] [--yes]
                  --resume <run 폴더> · --summary <run 폴더> · --detail <run 폴더> · --self-test · --download-mnist

[중단과 재개]
  Ctrl+C 한 번: 진행 중 배치 (실효 배치 전체 갱신) 를 마친 안전한 경계에서 저장하고 멈춘다. 두 번: 즉시 멈춘다 (마지막 저장 지점은 그대로).
  강제 종료여도 마지막으로 저장된 완료 배치부터 이어 간다. 다시 Run → 메뉴 3 → run 폴더. 소스·입력·설정·장치·라이브러리 판이 다르면 이어 붙이지 않는다.

[계산량] 기본 TRACE 학습 3 회 (각 100 epoch × 3,125 배치) + IT 판독기 3 개 + 진단. C 는 V1/L2 간선 8,841,216 개 (패딩 포함 12,582,912 칸) 를
  매 배치 순방향·역방향으로 지나가므로 A·B 보다 훨씬 오래 걸린다. 실행 전 화면에 측정 기반이 아닌 '규모' 를 표시하고, C 의 처음 배치를 잰 뒤에만 남은 시간을 보인다.
  짧은 실행 시간을 보장하지 않는다.

[개발 검증 기록 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것] (Linux 컨테이너 CPU 4 코어 · Python 3.13 · PyTorch 2.10 CPU · NumPy 2.5)
  한 것 — 합성 MNIST 형식 영상과 이 환경에서 만든 작은 v12 run (train 96 · dev 48 · test 48) 으로:
   · 메뉴 6 자체 검사 36/36: 미분 관례 · min A=1·B=10 배분 P = 1/11·10/11 과 국소 λ = 1·0 · 동률 0.5 · 음수 간선 부호 · 분모 0 · s=0·q=0 차단 ·
     γ 경계 · NaN 거부 · 합 층 배분 보존 · 행·표본 조각 불변 (float32 상대 7e-8, float64 1e-16; 비트 일치는 아님) · 영역 마스크와 공통 첫 갱신 ·
     배치 평균 한 번·표본 수 가중 · 정확 미분 VJP·gradcheck · 판독기 · 경로·캐시 경계·잠금 · import 부작용 · 실제 구조 수량
     (A/B/C 31,142 / 59,366 / 8,929,254, V1/L2 칸 12,582,912)
   · v13 raw TRACE 와 A 범위 연속 6 배치 갱신 (head·gain·투영) 비트 일치. v12 Stem (PyTorch CPU) 과 고정 줄기·C 엔진 (gain = 1) 의 LGN·V1/L3·V2/L3 비트 일치
     (v12 NumPy 뒷단 캐시와는 최대 5.1e-7 차, 허용 1e-4 안)
   · 메뉴 1 (3 epoch · 배치 20 → epoch 마다 마지막 배치 16): 연속 실행 = Ctrl+C 이어하기 = 강제 종료 이어하기 (last·best 배열·epoch 기록·순열·본 표본 수·
     test·판독기·anchor 진단). 같은 첫 배치 A·B·C 대조 55 항목 비트 일치. 변조 (캐시 바이트·잠금·best gain·설정·소스·frozen_stem) 와 잠금 전 test 접근 거부
   · 메뉴 2·4·5 동작. C 학습 배치 (16) 시간 이 CPU 에서 약 3.4~3.9 초 (V1/L2 TRACE 2.9~3.3 초), A 약 0.015 초
  하지 못한 것: 실제 MNIST · 사용자 baseline 으로 실행 (V4 구조 해시가 이 OS 에서 기록과 달라 사용자 PC 에서만 통과), CUDA, Windows·PyCharm 화면,
   100 epoch 정규 실험, GPU 시간 측정, MNIST 내려받기

[주의]
  · 구조 확인: V4 곡선 연결의 기하 경계 비교 (정확히 0 근처) 는 운영체제·수학 라이브러리에 따라 달라질 수 있다. 다시 만든 구조 해시가 baseline 기록과
    다르면 조용히 맞추지 않고 멈춘다 → v12 를 실행한 PC 에서 실행한다.
  · 결정성: TF32·AMP 를 끄고 결정적 알고리즘을 요청한다 (warn_only). 결정적 구현이 없는 연산의 경고는 state.json 과 요약에 기록한다.
    같은 seed 라도 CPU/CUDA·PyTorch 판이 다르면 비트 단위로 같지 않을 수 있다.
  · test (공식 MNIST test) 는 모든 dev 선택을 selection_lock.json 에 잠근 뒤에만 연다. 이미 다른 실험에서 쓴 자료이므로 blind test 가 아니다.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as _dt
import functools
import gc
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import signal
import struct
import sys
import tempfile
import threading
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

try:
    import numpy as np
except ImportError as _exc:                       # main() 에서 설치 방법을 안내한다 (import 만으로는 아무것도 하지 않는다)
    np = None  # type: ignore[assignment]
    _NUMPY_ERROR = str(_exc)
else:
    _NUMPY_ERROR = ""
try:
    import torch
except ImportError as _exc:
    torch = None  # type: ignore[assignment]
    _TORCH_ERROR = str(_exc)
else:
    _TORCH_ERROR = ""
try:
    from PIL import Image
except ImportError as _exc:
    Image = None  # type: ignore[assignment]
    _PIL_ERROR = str(_exc)
else:
    _PIL_ERROR = ""

VERSION = "14.0.0"
PROGRAM = "cortex_v14_trace_scope_compare"
NUMERIC_IMPL = "v14-torch-engine-1"              # 수치 구현 판 (캐시 키에 들어간다)

# ======================================================================
# 설정 — 바꿀 값은 여기서만 (실행 화면 입력이 epochs·batch_size 를 덮는다; 세 조건에 일괄 적용)
# ======================================================================
SETTINGS: dict[str, Any] = {
    "epochs": 100, "batch_size": 16,             # 세 조건 공통 (같은 순열·같은 미니배치)
    "eta_head": 0.01, "eta_edge": 0.001,         # 같은 학습률·가산 갱신 (momentum·Adam·weight decay·clipping·AMP 없음)
    "gain_min": 0.05, "gain_max": 4.0,           # γ ∈ [0.05, 4] ↔ res ∈ [−0.95, 3] (적용 뒤 투영)
    "smoke": {"train": 1000, "dev": 1000, "epochs": 2, "rng_tag": 3131},   # 빠른 동작 검사 (클래스 균형, 같은 표본 ID, test 미사용)
    "probe": {"max_iter": 100, "max_evals": 300, "history_size": 10, "lr": 1.0, "line_search_evals": 25, "penalty": 1e-4,
              "sigma_floor": 1e-6, "microbatch": 512, "grad_tol": 1e-5, "tolerance_change": 1e-9},
    "anchor": {"per_class": 10, "batch_size": 16, "rng_tag": 4242},       # 고정 상태 진단 표본 (train 에서만)
    "sampled": {"batches": 2, "rng_tag": 5151},                          # epoch 마다 같은 소수 배치로 잰 층별 통계 (sampled 표시)
    "compute": {"memory_mb": 1024, "max_gather_elements": 1 << 25},     # v12·v13 와 같은 조각 크기 (작은 층은 같은 연산 순서)
    "save": {"every_batches": 200, "min_seconds": 60.0, "progress_every_batches": 500, "progress_min_seconds": 60.0},
    "tolerance": {"v12_cache_rel": 1e-4, "consistency_rel": 1e-5},     # 기존 v12 V2 캐시 대조 · 조건 간 첫 갱신 대조 (비트 불일치일 때의 허용)
    "detail": {"grad_samples": 16},                                       # 메뉴 5 정확 미분 비교 표본 수 (C 는 표본별 그래프)
}

V12_PROGRAM, V12_VERSION = "cortex_v12_frozen_v1v2_trace_v4it", "12.0.0"
V12_SOURCE_SHA256 = "8e250aff9734586bee8ee58e27fa2c3d5677c44cc5f75eed1112f0d99910bde4"
V13_SOURCE_SHA256 = "53d66265e6ebe729e9cdce71ae3d2ec803fdd50f201051aab9eb724514c3dba6"
V12_RUN_FORMAT, V12_STATE_FORMAT = "cortex_v12/run_config/1", "cortex_v12/last_state/1"
V12_STEM_FORMAT, V12_CACHE_FORMAT = "cortex_v12/frozen_stem/1", "cortex_v12/feature_cache/1"
BASELINE_FILES = ("config.json", "frozen_stem.npz", "split_ids.npz", "cache_manifest.json")
DEFAULT_BASELINE = r"C:\Users\ginok\PyCharmMiscProject\runs_v12\run_20261123_043527"
DEFAULT_MNIST = r"C:\Users\ginok\PyCharmMiscProject\mnist_cach"

AREAS = ("V1", "V2", "V4", "IT")
LAYERS = ("L4", "L2", "L3")
ALL_KEYS = tuple(f"{a}/{l}" for a in AREAS for l in LAYERS)
N_CLASSES = 10
SPLITS = ("train", "dev", "test")
FIXED_MODE = "v4_fixed_geometry"
CONDS = ("TRACE_V4_IT", "TRACE_V2_V4_IT", "TRACE_V1_V2_V4_IT")
COND_SHORT = {"TRACE_V4_IT": "A", "TRACE_V2_V4_IT": "B", "TRACE_V1_V2_V4_IT": "C"}
COND_DIR = {"TRACE_V4_IT": "cond_A_V4_IT", "TRACE_V2_V4_IT": "cond_B_V2_V4_IT", "TRACE_V1_V2_V4_IT": "cond_C_V1_V2_V4_IT"}
COND_LEARN = {"TRACE_V4_IT": ALL_KEYS[6:], "TRACE_V2_V4_IT": ALL_KEYS[3:], "TRACE_V1_V2_V4_IT": ALL_KEYS}
COND_INPUT = {"TRACE_V4_IT": "V2/L3", "TRACE_V2_V4_IT": "V1/L3", "TRACE_V1_V2_V4_IT": "LGN"}
COND_AREAS_KO = {"TRACE_V4_IT": "V4·IT", "TRACE_V2_V4_IT": "V2·V4·IT", "TRACE_V1_V2_V4_IT": "V1·V2·V4·IT"}
CACHE_KEYS = ("LGN", "V1/L3", "V2/L3")           # 공통 고정 경계 (LGN 은 전처리 출력, V1/L3·V2/L3 는 gain = 1 고정 줄기 출력)
STATES = ("INITIAL",) + tuple(f"{c}_BEST" for c in CONDS)
RUN_FORMAT = "cortex_v14/run_config/1"
STATE_FORMAT = "cortex_v14/state/1"


# ======================================================================
# 공통 도구 (해시는 v12 와 같은 방식 → v12 기록을 그대로 대조한다)
# ======================================================================
class V14Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류 (원인과 할 일을 담는다)."""


class InputError(V14Error):
    pass


class IntegrityError(V14Error):
    pass


class NumericalError(V14Error):
    pass


class Interrupted(Exception):
    """Ctrl+C: 안전한 경계에서 저장한 뒤 멈춤."""


class BudgetExhausted(Exception):
    """L-BFGS closure 평가 예산을 모두 썼다 (직전 수락 상태로 되돌린다)."""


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
    if torch is not None and isinstance(o, torch.Tensor):
        return json_ready(o.detach().cpu().numpy())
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
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o644)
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


def save_npz(path: Path, arrays: dict[str, Any], meta: dict[str, Any] | None = None, compress: bool = True) -> None:
    """배열 + (선택) 상태 JSON 을 한 파일에 원자적으로 저장한다 (배열과 상태가 서로 다른 시점의 것이 될 수 없다)."""
    buf = io.BytesIO()
    payload = {k: np.asarray(v) for k, v in arrays.items()}
    if meta is not None:
        payload["__meta__"] = np.frombuffer(dumps(meta, indent=None).encode("utf-8"), np.uint8)
    (np.savez_compressed if compress else np.savez)(buf, **payload)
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
    cols = list(cols) if cols else (list(rows[0]) if rows else [])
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
                cells.append('"' + s.replace('"', '""') + '"' if ("," in s or '"' in s) else s)
        out.write(",".join(cells) + "\n")
    atomic_write_bytes(Path(path), out.getvalue().encode("utf-8"))


def clean_user_path(raw: Any) -> Path:
    """탐색기·PyCharm 에서 복사한 경로: 앞뒤 공백·따옴표·보이지 않는 방향 문자를 지우고 ~·환경변수를 푼다 (한글·공백 경로 그대로)."""
    s = str(raw).strip().strip("‪‫‬‭‮﻿").strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1].strip()
    if not s:
        raise V14Error("빈 경로다.")
    return Path(os.path.expandvars(os.path.expanduser(s)))


def ensure_dir(p: Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    probe = p / f".write_probe_{os.getpid()}_{time.time_ns()}"
    try:
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        raise V14Error(f"폴더에 쓸 수 없다: {p} ({exc})") from exc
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


def fmt_s(sec: float) -> str:
    sec = float(sec)
    if sec < 120:
        return f"{sec:.1f}초"
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}시간 {m}분 {s}초" if h else f"{m}분 {s}초"


def fmt_bytes(n: float) -> str:
    n = float(n)
    return f"{n / 1e9:.3f} GB" if n >= 1e9 else f"{n / 1e6:.2f} MB"


class StopFlag:
    """Ctrl+C 첫 번째: 진행 중 배치·step 을 마친 경계에서 저장하고 멈추도록 표시만 한다. 두 번째: 즉시 KeyboardInterrupt.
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
        say("\n[중단 요청] 진행 중 배치·step 을 마친 경계에서 저장하고 멈춘다. 한 번 더 누르면 즉시 멈춘다 (마지막 저장 지점은 그대로).")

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


# ======================================================================
# PyTorch 계산 정책 (모든 조건이 같은 정책): float32 피질, float64 head·판독기, TF32·AMP 끔, 결정적 알고리즘 요청
# ======================================================================
_DET_WARNINGS: list[str] = []


def torch_setup(choice: str) -> "torch.device":
    c = (choice or "auto").strip().lower()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")       # cuBLAS 결정적 작업 공간 (CUDA 초기화 전에)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with contextlib.suppress(Exception):
        torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)          # 결정적 구현이 없는 연산은 경고 → 기록 (조용히 바꾸지 않는다)
    warnings.filterwarnings("always", message=".*deterministic.*")
    if not getattr(warnings.showwarning, "_v14", False):
        _orig = warnings.showwarning

        def _show(message: Any, category: Any, filename: Any, lineno: Any, file: Any = None, line: Any = None) -> None:
            txt = str(message)
            if "determinis" in txt and len(_DET_WARNINGS) < 50 and txt not in _DET_WARNINGS:
                _DET_WARNINGS.append(txt)
            _orig(message, category, filename, lineno, file, line)

        _show._v14 = True  # type: ignore[attr-defined]
        warnings.showwarning = _show
    if c in ("auto", "자동", ""):
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if c == "cpu":
        return torch.device("cpu")
    if c in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise V14Error("CUDA 장치를 쓸 수 없다 (torch.cuda.is_available() = False). 장치를 CPU 로 고르거나 CUDA 용 PyTorch 를 설치한다.")
        return torch.device("cuda")
    raise V14Error(f"장치는 자동 / CPU / CUDA 중 하나다 (입력: {choice!r}).")


def backend_id(device: "torch.device") -> dict[str, Any]:
    """이어하기 동일성·캐시 키에 쓰는 계산 구현 식별값."""
    d = {"device_type": device.type, "torch": torch.__version__, "numpy": np.__version__, "numeric_impl": NUMERIC_IMPL}
    if device.type == "cuda":
        d["cuda_device"] = torch.cuda.get_device_name(device)
        d["cuda_runtime"] = torch.version.cuda
    return d


def backend_describe(device: "torch.device") -> dict[str, Any]:
    d = backend_id(device)
    d.update(tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
             deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
             deterministic_warn_only=bool(torch.is_deterministic_algorithms_warn_only_enabled()),
             cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), threads=torch.get_num_threads(),
             grad_enabled_globally=bool(torch.is_grad_enabled()), amp=False, python=sys.version.split()[0])
    return d


def sync(device: "torch.device") -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def rng_record(seed: int) -> dict[str, Any]:
    return {"numpy_bit_generator": "PCG64 (default_rng, 목적별 seed 목록)", "torch_initial_seed": int(torch.initial_seed()),
            "train_order": f"default_rng([{seed}, 1010, epoch, 11]).permutation(n) (v12·v13 epoch_permutation_main 과 같음, 세 조건 공통)",
            "anchor_sample": f"default_rng([{seed}, {SETTINGS['anchor']['rng_tag']}, 13]) (train 에서만, 학습 순열과 별도)",
            "sampled_batches": f"default_rng([{seed}, {SETTINGS['sampled']['rng_tag']}, 17]) (epoch 별 층 통계용 고정 배치, 학습 순열과 별도)",
            "smoke_subset": f"default_rng([{seed}, {SETTINGS['smoke']['rng_tag']}, 분할번호]) (빠른 검사 부분집합)",
            "note_ko": "조건마다 RNG 를 새로 만든다 (앞 조건의 RNG 진행 상태를 이어받지 않는다). 학습 자체에는 난수가 없다 (순열만)."}


# ======================================================================
# 메모리 측정 (CUDA 최고 할당·예약, CPU 최고 RSS — 잴 수 없으면 unavailable)
# ======================================================================
def cpu_peak_rss_bytes() -> int | None:
    """이 프로세스의 지금까지 최고 RSS (바이트). Linux: getrusage, macOS: getrusage (바이트), Windows: psapi PeakWorkingSetSize."""
    try:
        if sys.platform.startswith("win"):
            import ctypes                                                   # noqa: PLC0415
            from ctypes import wintypes                                     # noqa: PLC0415

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return int(pmc.PeakWorkingSetSize)
            return None
        import resource                                                     # noqa: PLC0415
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(r) if sys.platform == "darwin" else int(r) * 1024
    except Exception:                                                       # noqa: BLE001
        return None


def cuda_mem_reset(device: Any) -> None:
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def mem_record(device: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"cpu_peak_rss_bytes": cpu_peak_rss_bytes()}
    if out["cpu_peak_rss_bytes"] is None:
        out["cpu_peak_rss_bytes"] = "unavailable"
    out["cpu_peak_rss_note_ko"] = "프로세스 전체의 지금까지 최고값 (조건별로 되돌릴 수 없다)"
    if device is not None and device.type == "cuda":
        out["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
        out["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
    else:
        out["cuda_peak_allocated_bytes"] = out["cuda_peak_reserved_bytes"] = "unavailable (CUDA 아님)"
    return out


# ======================================================================
# MNIST (공식 gzip IDX, MD5 확인) — v12 와 같은 파일 규칙. train 은 시작 때, test 는 selection lock 뒤에만 연다.
# ======================================================================
MNIST_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = (
    ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873", "train_images", (60000, 28, 28)),
    ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432", "train_labels", (60000,)),
    ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3", "test_images", (10000, 28, 28)),
    ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c", "test_labels", (10000,)),
)


class DataError(V14Error):
    pass


def _md5_file(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)                      # 공개 데이터 무결성 확인용 (보안 용도 아님)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mnist_candidates(root: Path, name: str) -> list[Path]:
    return [root / "MNIST" / "raw" / name, root / "raw" / name, root / name]


def mnist_missing(root: Path) -> list[str]:
    return [nm for nm, _md5, _k, _s in MNIST_FILES if not any(p.is_file() for p in mnist_candidates(root, nm))]


def mnist_download(root: Path, names: Sequence[str]) -> None:
    for name in names:
        md5 = next(m for n, m, _k, _s in MNIST_FILES if n == name)
        dest = mnist_candidates(root, name)[0]
        dest.parent.mkdir(parents=True, exist_ok=True)
        say(f"  MNIST 내려받는 중: {name}")
        fd, tmp = tempfile.mkstemp(prefix=name + ".", suffix=".part", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "wb") as out:
                req = urllib.request.Request(MNIST_MIRROR + name, headers={"User-Agent": f"{PROGRAM}/{VERSION}"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    total = 0
                    for block in iter(lambda: resp.read(1 << 20), b""):
                        total += len(block)
                        if total > 64 * 2 ** 20:
                            raise DataError("MNIST 압축 파일 크기 상한 (64 MiB) 을 넘었다.")
                        out.write(block)
            if not name.startswith("t10k") and _md5_file(Path(tmp)) != md5:            # test 체크섬은 selection lock 뒤 load_test() 에서
                raise DataError(f"내려받은 {name} 의 MD5 가 공식 값과 다르다.")
            os.replace(tmp, dest)
        except (OSError, ValueError) as exc:
            raise DataError(f"MNIST 내려받기 실패 ({name}): {exc}. 인터넷 연결을 확인하거나 공식 gz 4 개를 {root} 에 복사한다.") from exc
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)


def read_idx(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    header = 4 + 4 * len(shape)
    size = header + math.prod(shape)
    with gzip.open(path, "rb") as f:
        payload = f.read(size + 1)
    if len(payload) != size:
        raise DataError(f"MNIST IDX 길이 오류: {path.name} ({len(payload)} != {size})")
    magic = struct.unpack_from(">I", payload, 0)[0]
    dims = struct.unpack_from(">" + "I" * len(shape), payload, 4)
    if magic != 2048 + len(shape) or dims != shape:
        raise DataError(f"MNIST IDX 헤더 오류: {path.name} (magic {magic}, 모양 {dims}, 기대 {shape})")
    arr = np.frombuffer(payload, np.uint8, offset=header).reshape(shape)
    if len(shape) == 1 and (arr > 9).any():
        raise DataError(f"MNIST 라벨 범위 오류: {path.name}")
    return arr



class MnistData:
    """공식 MNIST. train 파일은 load_train() 에서 MD5·IDX 머리·모양·라벨 범위를 확인한다.
    test 파일은 test_metadata() 로 존재·크기만 보고, 본문 (MD5·영상·라벨) 은 selection lock 뒤 load_test() 에서만 읽는다."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.paths = {nm: next((p for p in mnist_candidates(self.root, nm) if p.is_file()), None) for nm, *_r in MNIST_FILES}
        self.images: dict[int, np.ndarray] = {}
        self.labels: dict[int, np.ndarray] = {}
        self.record: dict[str, Any] = {"root": str(self.root)}

    def missing(self, which: str = "all") -> list[str]:
        names = [nm for nm, *_r in MNIST_FILES if which == "all" or (which == "train") == nm.startswith("train")]
        return [nm for nm in names if self.paths.get(nm) is None]

    def load_train(self) -> dict[str, Any]:
        miss = self.missing("train")
        if miss:
            raise DataError(f"MNIST train 파일이 없다: {', '.join(miss)} (폴더 {self.root}). 공식 gz 를 이 폴더 (또는 MNIST/raw/, raw/) 에 둔다.")
        rec = {}
        for name, md5, key, shape in MNIST_FILES:
            if not name.startswith("train"):
                continue
            p = self.paths[name]
            got = _md5_file(p)
            if got != md5:
                raise DataError(f"MNIST 체크섬 불일치: {p} (MD5 {got}, 공식 {md5}). 공식 파일이 아니다.")
            arr = read_idx(p, shape)
            rec[name] = {"path": str(p), "md5": got, "shape": list(arr.shape), "bytes": int(p.stat().st_size)}
            if key == "train_images":
                self.images[0] = arr
            else:
                self.labels[0] = arr.astype(np.int64)
        if len(self.images[0]) != len(self.labels[0]):
            raise DataError("MNIST train 영상·라벨 개수가 다르다.")
        self.record["train"] = rec
        return rec

    def test_metadata(self) -> dict[str, Any]:
        """test 는 잠금 전에는 존재·크기·경로만 본다 (체크섬·IDX 본문·라벨을 읽지 않는다)."""
        out = {}
        for name, *_r in MNIST_FILES:
            if name.startswith("t10k"):
                p = self.paths.get(name)
                out[name] = {"path": str(p) if p else None, "exists": p is not None, "bytes": int(p.stat().st_size) if p else None}
        self.record["test_metadata_before_lock"] = out
        return out

    def load_test(self) -> dict[str, Any]:
        miss = self.missing("test")
        if miss:
            raise DataError(f"MNIST test 파일이 없다: {', '.join(miss)} (폴더 {self.root}).")
        rec = {}
        for name, md5, key, shape in MNIST_FILES:
            if not name.startswith("t10k"):
                continue
            p = self.paths[name]
            got = _md5_file(p)
            if got != md5:
                raise DataError(f"MNIST test 체크섬 불일치: {p} (MD5 {got}, 공식 {md5}).")
            arr = read_idx(p, shape)
            rec[name] = {"path": str(p), "md5": got, "shape": list(arr.shape), "bytes": int(p.stat().st_size)}
            if key == "test_images":
                self.images[1] = arr
            else:
                self.labels[1] = arr.astype(np.int64)
        self.record["test_after_lock"] = rec
        return rec

    def image(self, src: int, idx: int) -> Any:
        if int(src) not in self.images:
            raise IntegrityError("test 영상은 selection lock 뒤에만 읽는다." if int(src) == 1 else "MNIST train 을 먼저 읽어야 한다.")
        return Image.fromarray(self.images[int(src)][int(idx)]).convert("RGB")


# ======================================================================
# 망막/LGN 근사와 로그-극좌표 표본 (v12 RetinaLGN 과 같은 계산 — 소스에서 그대로 옮겼다)
# ======================================================================
def gauss1d(sigma: float, truncate: float, n_max: int) -> np.ndarray:
    if sigma <= 0:
        return np.ones(1, np.float64)
    r = int(min(math.ceil(truncate * sigma), max(n_max - 1, 0)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x * x / (2.0 * sigma * sigma))
    return k / k.sum()


def _conv1d_reflect(m: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    r = (len(k) - 1) // 2
    if r == 0:
        return m * k[0]
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(m, pad, mode="reflect")
    out = np.zeros_like(m)
    n = m.shape[axis]
    for i, kv in enumerate(k):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        out += kv * p[tuple(sl)]
    return out


def blur2d(m: np.ndarray, k: np.ndarray) -> np.ndarray:
    return _conv1d_reflect(_conv1d_reflect(m, k, 0), k, 1)


class RetinaLGN:
    def __init__(self, model: dict[str, Any]):
        rt, lp = model["retina"], model["logpolar"]
        self.S = S = int(model["image_size"])
        self.cx = self.cy = (S - 1) / 2.0
        self.colors = list(model["areas"]["V1"]["color_channels"])
        self.maps = [f"{c}_{pol}" for c in self.colors for pol in ("on", "off")]
        self.n_maps = len(self.maps)
        self.gain, self.trunc = float(rt["gain"]), float(rt["truncate_sigma"])
        self.kc = gauss1d(float(rt["sigma_center_px"]), self.trunc, S)
        self.ks = gauss1d(float(rt["sigma_surround_px"]), self.trunc, S)
        self.r0 = float(lp["r0_px"])
        self.rmax = S / 2.0 - float(lp["rmax_margin_px"])
        self.phi_offset = float(lp["phi_offset_bins"])
        g = logpolar_positions(int(lp["n_r"]), int(lp["n_phi"]), self.r0, self.rmax, self.cx, self.cy, self.phi_offset)
        self.grid = g
        self.n_pos = int(lp["n_r"]) * int(lp["n_phi"])
        self.n_out = self.n_pos * self.n_maps
        x, y = g["x"], g["y"]
        if (x < 0).any() or (x > S - 1).any() or (y < 0).any() or (y > S - 1).any():
            raise V14Error("로그-극좌표 표본이 영상 밖에 있다 (MODEL logpolar.rmax_margin_px 확인).")
        self.levels = sorted({0.0} | {float(v) for v in lp["blur_levels_px"]})
        req = float(lp["blur_beta"]) * np.maximum(g["spacing_r"], g["spacing_phi"])
        self.level_of_pos = np.argmin(np.abs(req[:, None] - np.asarray(self.levels)[None, :]), axis=1)
        self.level_kernels = [gauss1d(s, self.trunc, S) for s in self.levels]
        x0 = np.clip(np.floor(x).astype(np.int64), 0, S - 2)
        y0 = np.clip(np.floor(y).astype(np.int64), 0, S - 2)
        self._bil = (y0, x0, (y - y0).astype(np.float64), (x - x0).astype(np.float64))
        self.sample_area_px2 = (g["spacing_r"] * g["spacing_phi"]).astype(np.float64)
        self._lanczos = getattr(getattr(Image, "Resampling", Image), "LANCZOS") if Image is not None else None

    def resize_pad(self, im: Any) -> np.ndarray:
        S = self.S
        w, h = im.size
        s = S / float(max(w, h))
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        im2 = im.resize((nw, nh), self._lanczos) if (nw, nh) != (w, h) else im
        arr = np.asarray(im2, dtype=np.float32) / 255.0
        top, left = (S - nh) // 2, (S - nw) // 2
        return np.pad(arr, ((top, S - nh - top), (left, S - nw - left), (0, 0)), mode="edge")

    def lgn_maps(self, arr: np.ndarray) -> dict[str, np.ndarray]:
        R, G, B = (arr[..., i].astype(np.float64) for i in range(3))
        opp = {"lum": R + G, "rg": R - G, "by": B - 0.5 * (R + G)}
        out: dict[str, np.ndarray] = {}
        for c in self.colors:
            dg = self.gain * (blur2d(opp[c], self.kc) - blur2d(opp[c], self.ks))
            out[f"{c}_on"] = np.maximum(dg, 0.0)
            out[f"{c}_off"] = np.maximum(-dg, 0.0)
        return out

    def sample(self, maps: dict[str, np.ndarray]) -> np.ndarray:
        y0, x0, fy, fx = self._bil
        vec = np.zeros((self.n_pos, self.n_maps), np.float64)
        for li, k in enumerate(self.level_kernels):
            sel = np.nonzero(self.level_of_pos == li)[0]
            if sel.size == 0:
                continue
            for mi, name in enumerate(self.maps):
                m = maps[name] if len(k) == 1 else blur2d(maps[name], k)
                yy, xx, wy, wx = y0[sel], x0[sel], fy[sel], fx[sel]
                vec[sel, mi] = ((1 - wx) * (1 - wy) * m[yy, xx] + wx * (1 - wy) * m[yy, xx + 1]
                                + (1 - wx) * wy * m[yy + 1, xx] + wx * wy * m[yy + 1, xx + 1])
        return vec.reshape(-1).astype(np.float32)

    def vector(self, im: Any) -> np.ndarray:
        return self.sample(self.lgn_maps(np.asarray(self.resize_pad(im), np.float32)))

    def describe(self) -> dict[str, Any]:
        return {"image_size": self.S, "maps": self.maps, "n_positions": self.n_pos, "n_outputs": self.n_out, "rmax_px": self.rmax,
                "levels_px": self.levels}



# ======================================================================
# 고정 연결 구조 (v12 build_v1 · build_v2 · build_v4 · build_it 와 같은 계산 — 소스에서 그대로 옮겼다; 구조 해시로 확인한다)
#   뉴런 순서 = 위치 우선 (local = pos·n_ch + ch). 입력군 A·B (B 는 min2 뉴런만: u = min(ΣA, ΣB)). V1/L2 는 ON/OFF 부호 있는 Gabor 합.
# ======================================================================
# 모델 구조·전처리 (v11 CORTEX_FIXED 기본값). 바꾸면 v11 과 다른 모델이 되고, 공통 초기 snapshot 은 같은 값일 때만 받는다.
V12_MODEL_DEFAULT: dict[str, Any] = {
    "image_size": 128, "transparent_background": 1.0,
    "retina": {"sigma_center_px": 1.0, "sigma_surround_px": 3.0, "truncate_sigma": 3.0, "gain": 1.0},
    "logpolar": {"n_r": 32, "n_phi": 64, "r0_px": 2.0, "rmax_margin_px": 2.0, "phi_offset_bins": 0.5, "blur_beta": 0.5,
                 "blur_levels_px": [0.0, 1.0, 2.0, 4.0, 8.0]},
    "neuron": {"threshold": 0.0, "q_init": 1.0, "q_min": 0.0, "q_max": 4.0},
    "areas": {
        "V1": {"n_r": 16, "n_phi": 32, "orientations_deg": [15.0 * k for k in range(12)], "phases_rad": [0.0, -math.pi / 2.0],
               "polarities": [1, -1], "color_channels": ["lum"], "gabor_sigma_factor": 1.0, "gabor_sigma_min_px": 1.5,
               "gabor_wavelength_factor": 2.0, "rf_radius_sigma": 2.0},
        "V2": {"n_r": 8, "n_phi": 16, "offset_factor": 1.0, "endstop_inhibition": 1.0, "cross_diffs_deg": [90.0, 60.0]},
        "V4": {"n_r": 4, "n_phi": 8, "offset_factor": 1.0, "curvature_deg": [30.0], "l3_grid_radius": 1},
        "IT": {"region_r": 2, "region_phi": 4},
    },
    "l6": {"enabled": True, "layers": ["L2", "L3"], "epsilon": 1e-6, "kappa": 0.25, "g_min": 0.5, "g_max": 2.0,
           "neighbor_grid_radius": 1, "include_self": False},
    "v4_fixed": {"score_epsilon": 1e-9},
    "curve_path_points": 9,
}


def logpolar_positions(n_r: int, n_phi: int, r0: float, rmax: float, cx: float, cy: float, phi_offset: float) -> dict[str, Any]:
    L = math.log1p(rmax / r0)
    u = (np.arange(n_r) + 0.5) / n_r
    r = r0 * (np.exp(u * L) - 1.0)
    phi = 2.0 * math.pi * (np.arange(n_phi) + phi_offset) / n_phi
    R, PHI = np.meshgrid(r, phi, indexing="ij")
    x = cx + R * np.cos(PHI)
    y = cy - R * np.sin(PHI)
    return {"n_r": n_r, "n_phi": n_phi, "x": x.ravel(), "y": y.ravel(), "r": R.ravel(), "ring": np.repeat(np.arange(n_r), n_phi),
            "ang": np.tile(np.arange(n_phi), n_r), "spacing_r": ((R + r0) * L / n_r).ravel(), "spacing_phi": (2.0 * math.pi * R / n_phi).ravel(),
            "L": L}



class LayerSpec:
    def __init__(self, area: str, name: str, src_key: str, n_src: int, n_pos: int, n_ch: int, names: Sequence[str], roles: Sequence[str],
                 meta: dict[str, list[Any]], op_min: Any, csr: Sequence[np.ndarray], x: Any, y: Any,
                 pos: tuple[Any, Any, Any], grid_shape: tuple[int, int] | None, nb: tuple[np.ndarray, np.ndarray],
                 missing: np.ndarray | None = None, fixed_params: dict[str, Any] | None = None):
        a_ptr, a_src, a_w, b_ptr, b_src, b_w = csr
        self.area, self.name, self.src_key = area, name, src_key
        self.n_src, self.n_pos, self.n_ch = int(n_src), int(n_pos), int(n_ch)
        self.channel_names, self.channel_roles, self.channel_meta = list(names), list(roles), meta
        self.op_min = np.asarray(op_min, bool)
        self.a_ptr, self.a_src, self.a_w = a_ptr, a_src, np.asarray(a_w).astype(np.float32)
        self.b_ptr, self.b_src, self.b_w = b_ptr, b_src, np.asarray(b_w).astype(np.float32)
        self.x, self.y = np.asarray(x, np.float32), np.asarray(y, np.float32)
        self.pos_x, self.pos_y, self.pos_rf = (np.asarray(v, np.float32) for v in pos)
        self.grid_shape = grid_shape
        self.pos_nb, self.pos_nb_count = nb
        self.missing = missing                      # V4 L2 고정 기하: 합법 B 원천이 없는 구조상 비활성 검출기 (u = s = 0)
        self.fixed_params = fixed_params
        self.start = self.end = -1
        self._validate()

    @property
    def key(self) -> str:
        return f"{self.area}/{self.name}"

    @property
    def n(self) -> int:
        return self.n_pos * self.n_ch

    def _validate(self) -> None:
        n = self.n
        if len(self.op_min) != n or len(self.x) != n or len(self.channel_names) != self.n_ch:
            raise V14Error(f"{self.key}: 구조 배열 길이 오류")
        for g, ptr, src, w in (("A", self.a_ptr, self.a_src, self.a_w), ("B", self.b_ptr, self.b_src, self.b_w)):
            if len(ptr) != n + 1 or ptr[0] != 0 or (np.diff(ptr) < 0).any() or ptr[-1] != len(src) or len(src) != len(w):
                raise V14Error(f"{self.key}: 입력군 {g} CSR 형식 오류")
            if len(src) and (src.min() < 0 or src.max() >= self.n_src):
                raise V14Error(f"{self.key}: 입력군 {g} 주소가 원천 층 범위 밖")
            if not np.isfinite(w).all():
                raise V14Error(f"{self.key}: 입력군 {g} 가중치에 NaN/Inf")
        fa, fb = np.diff(self.a_ptr), np.diff(self.b_ptr)
        inact = self.missing if self.missing is not None else np.zeros(n, bool)
        if (fb[~self.op_min] > 0).any() or ((fa[self.op_min] == 0) | ((fb[self.op_min] == 0) & ~inact[self.op_min])).any():
            raise V14Error(f"{self.key}: min2 뉴런은 입력군 A·B 가 모두 있어야 하고 선형 뉴런에는 B 가 없어야 한다.")
        if self.name == "L3" and ((fa + fb) == 0).any():
            raise V14Error(f"{self.key}: 입력 없는 L3 출력이 있다.")

    def hash(self) -> str:
        names = sha256_text(dumps([self.key, self.src_key, self.n_src, self.n_pos, self.n_ch, self.channel_names, self.channel_roles,
                                   list(self.grid_shape) if self.grid_shape else None], indent=None))
        h = sha256_text(names + sha256_array(self.op_min, self.a_ptr, self.a_src, self.a_w, self.b_ptr, self.b_src, self.b_w,
                                             self.x, self.y, self.pos_nb, self.pos_nb_count))
        if self.fixed_params is not None:
            return sha256_text(h + sha256_array(self.missing) + sha256_text(dumps(self.fixed_params, indent=None)))
        return h


def area_hash(specs: Sequence[LayerSpec]) -> str:
    return sha256_text("|".join(sp.hash() for sp in specs))


class CSR:
    """행별 (원천 → 가중치). 같은 (행, 입력군, 원천) 이 다시 오면 더한다 (v11 merge_sum). 끝에 원천 번호 순으로 정렬."""

    def __init__(self, n_rows: int, n_src: int):
        self.n, self.n_src = int(n_rows), int(n_src)
        self.a: list[dict[int, float]] = [{} for _ in range(self.n)]
        self.b: list[dict[int, float]] = [{} for _ in range(self.n)]

    def add(self, row: int, src: int, w: float, group: str = "A") -> None:
        if not 0 <= src < self.n_src:
            raise V14Error(f"원천 주소 {src} 가 범위 [0,{self.n_src}) 밖이다.")
        d = (self.a if group == "A" else self.b)[row]
        d[src] = d[src] + float(w) if src in d else float(w)

    @staticmethod
    def _csr(rows: list[dict[int, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
        src = np.empty(int(ptr[-1]), np.int64)
        w = np.empty(int(ptr[-1]), np.float32)
        for i, r in enumerate(rows):
            if r:
                ks = sorted(r)
                src[ptr[i]:ptr[i + 1]] = ks
                w[ptr[i]:ptr[i + 1]] = [r[k] for k in ks]
        return ptr, src, w

    def finalize(self) -> tuple[np.ndarray, ...]:
        return (*self._csr(self.a), *self._csr(self.b))


def identity_csr(n: int) -> tuple[np.ndarray, ...]:
    return (np.arange(n + 1, dtype=np.int64), np.arange(n, dtype=np.int64), np.ones(n, np.float32),
            np.zeros(n + 1, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))


def grid_neighbors(n_r: int, n_phi: int, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """피질 격자 Chebyshev 거리 ≤ radius 인 위치 (자기 포함, 각도 wrap, 반경 경계에서 자름). 채움 = n_pos."""
    n = n_r * n_phi
    rows = []
    for k in range(n_r):
        for m in range(n_phi):
            s = set()
            for dk in range(-radius, radius + 1):
                if 0 <= k + dk < n_r:
                    for dm in range(-radius, radius + 1):
                        s.add((k + dk) * n_phi + (m + dm) % n_phi)
            rows.append(sorted(s))
    K = max(len(r) for r in rows)
    idx = np.full((n, K), n, np.int64)
    for i, r in enumerate(rows):
        idx[i, :len(r)] = r
    return idx, np.asarray([len(r) for r in rows], np.int64)


def single_position_neighbors() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((1, 1), np.int64), np.ones(1, np.int64)


def _per(arr: Any, n_ch: int) -> np.ndarray:
    return np.repeat(np.asarray(arr), n_ch)


def _block_children(nr_c: int, nphi_c: int, nr_p: int, nphi_p: int) -> list[list[int]]:
    fr, fa = nr_c // nr_p, nphi_c // nphi_p
    return [[k * nphi_c + m for k in range(K * fr, (K + 1) * fr) for m in range(M * fa, (M + 1) * fa)]
            for K in range(nr_p) for M in range(nphi_p)]


def _pool_positions(child: LayerSpec, children: list[list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    px = np.asarray([child.pos_x[c].mean() for c in children], np.float64)
    py = np.asarray([child.pos_y[c].mean() for c in children], np.float64)
    prf = np.asarray([float(np.max(np.hypot(child.pos_x[c] - px[i], child.pos_y[c] - py[i]) + child.pos_rf[c]))
                      for i, c in enumerate(children)], np.float64)
    return px, py, prf


def _local_spacing(px: np.ndarray, py: np.ndarray, pre: RetinaLGN, n_r: int, n_phi: int) -> np.ndarray:
    r = np.hypot(px - pre.cx, pre.cy - py)
    L = pre.grid["L"]
    return np.sqrt(((r + pre.r0) * L / n_r) * (2 * math.pi * r / n_phi))


def _displaced(px: np.ndarray, py: np.ndarray, P: int, theta_deg: float, D: float, sign: int) -> int | None:
    """원영상 좌표에서 θ 방향 (sign +1 앞, −1 뒤) 으로 D 떨어진 점에 가장 가까운 격자 위치 (자기 자신이면 None)."""
    t = math.radians(theta_deg)
    tx, ty = px[P] + sign * D * math.cos(t), py[P] - sign * D * math.sin(t)
    j = int(np.argmin((px - tx) ** 2 + (py - ty) ** 2))
    return None if j == P else j


def _ori_index(oris: list[float], theta: float) -> int | None:
    th = theta % 180.0
    for i, o in enumerate(oris):
        if abs(((o - th + 90.0) % 180.0) - 90.0) < 1e-6:
            return i
    return None


def wrap180(x: Any) -> Any:
    return (np.asarray(x, np.float64) + 180.0) % 360.0 - 180.0


def curve_directions(theta_a: float, sign: int, kappa: float) -> tuple[float, float, float]:
    return float(theta_a), float(theta_a + sign * kappa), float(theta_a + sign * kappa / 2.0)


def hermite_path(P: np.ndarray, Q: np.ndarray, phi_a: float, phi_b: float, M: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, int(M))[:, None]
    L = float(np.hypot(*(Q - P)))
    vA = L * np.asarray([math.cos(math.radians(phi_a)), math.sin(math.radians(phi_a))])
    vB = L * np.asarray([math.cos(math.radians(phi_b)), math.sin(math.radians(phi_b))])
    p = (2 * t ** 3 - 3 * t ** 2 + 1) * P + (t ** 3 - 2 * t ** 2 + t) * vA + (-2 * t ** 3 + 3 * t ** 2) * Q + (t ** 3 - t ** 2) * vB
    dp = (6 * t ** 2 - 6 * t) * P + (3 * t ** 2 - 4 * t + 1) * vA + (-6 * t ** 2 + 6 * t) * Q + (3 * t ** 2 - 2 * t) * vB
    return p, dp


# ---------------------------------------------------------------------- V1: LGN 중계 (L4) → 방향·위상 Gabor 단순 세포 (L2) → 위상×극성 결합 (L3)
def build_v1(m: dict[str, Any], pre: RetinaLGN) -> list[LayerSpec]:
    a = m["areas"]["V1"]
    rad6 = int(m["l6"]["neighbor_grid_radius"])
    lg = pre.grid
    n_maps, n4 = pre.n_maps, pre.n_out
    sp_lg = np.maximum(lg["spacing_r"], lg["spacing_phi"])
    L4 = LayerSpec("V1", "L4", "LGN", n4, pre.n_pos, n_maps, list(pre.maps), ["V1_L4_lgn_relay"] * n_maps, {}, np.zeros(n4, bool),
                   identity_csr(n4), _per(lg["x"], n_maps), _per(lg["y"], n_maps), (lg["x"], lg["y"], sp_lg), (lg["n_r"], lg["n_phi"]),
                   grid_neighbors(lg["n_r"], lg["n_phi"], rad6))
    g1 = logpolar_positions(int(a["n_r"]), int(a["n_phi"]), pre.r0, pre.rmax, pre.cx, pre.cy, pre.phi_offset)
    n_pos1 = int(a["n_r"]) * int(a["n_phi"])
    sigma = np.maximum(float(a["gabor_sigma_factor"]) * np.sqrt(g1["spacing_r"] * g1["spacing_phi"]), float(a["gabor_sigma_min_px"]))
    lam = float(a["gabor_wavelength_factor"]) * sigma
    rad = float(a["rf_radius_sigma"]) * sigma
    oris = [float(t) for t in a["orientations_deg"]]
    phases = [float(p) for p in a["phases_rad"]]
    pols = [int(p) for p in a["polarities"]]
    colors = list(pre.colors)
    n_o, n_f, n_s = len(oris), len(phases), len(pols)
    chans = [(c, o, f, s) for c in range(len(colors)) for o in range(n_o) for f in range(n_f) for s in range(n_s)]
    n_ch2 = len(chans)
    lx, ly, area_k = lg["x"], lg["y"], pre.sample_area_px2
    sels, total = [], 0
    for p in range(n_pos1):
        d2 = (lx - g1["x"][p]) ** 2 + (ly - g1["y"][p]) ** 2
        sel = np.nonzero(d2 <= rad[p] ** 2)[0]
        if sel.size == 0:
            sel = np.asarray([int(np.argmin(d2))])
        sels.append(sel)
        total += n_ch2 * 2 * sel.size
    a_ptr = np.zeros(n_pos1 * n_ch2 + 1, np.int64)
    a_src = np.empty(total, np.int64)
    a_w = np.empty(total, np.float32)
    cos_t, sin_t = np.cos(np.radians(oris))[:, None], np.sin(np.radians(oris))[:, None]
    on_idx = [pre.maps.index(f"{c}_on") for c in colors]
    off_idx = [pre.maps.index(f"{c}_off") for c in colors]
    pos = row = 0
    for p in range(n_pos1):
        sel = sels[p]
        ns = sel.size
        vx = (lx[sel] - g1["x"][p])[None, :]
        vy = (-(ly[sel] - g1["y"][p]))[None, :]
        along = vx * cos_t + vy * sin_t
        perp = -vx * sin_t + vy * cos_t
        env = area_k[sel][None, :] * np.exp(-(along ** 2 + perp ** 2) / (2.0 * sigma[p] ** 2))
        den = env.sum(1, keepdims=True)
        G = []
        for ph in phases:
            car = np.cos(2.0 * math.pi * perp / lam[p] + ph)
            cbar = (env * car).sum(1, keepdims=True) / np.where(den > 0, den, 1.0)
            gg = env * (car - cbar)
            nrm = np.abs(gg).sum(1, keepdims=True)
            G.append(np.where(nrm > 1e-12, gg / np.where(nrm > 1e-12, nrm, 1.0), 0.0))
        for (ci, oi, fi, si) in chans:
            gw = (pols[si] * G[fi][oi]).astype(np.float32)
            a_src[pos:pos + ns] = sel * n_maps + on_idx[ci]
            a_w[pos:pos + ns] = gw
            a_src[pos + ns:pos + 2 * ns] = sel * n_maps + off_idx[ci]
            a_w[pos + ns:pos + 2 * ns] = -gw
            pos += 2 * ns
            row += 1
            a_ptr[row] = pos
    n2 = n_pos1 * n_ch2
    nb1 = grid_neighbors(int(a["n_r"]), int(a["n_phi"]), rad6)
    grid1 = (int(a["n_r"]), int(a["n_phi"]))
    names2 = [f"{colors[c]}_o{oris[o]:g}_p{f}_{'+' if pols[s] > 0 else '-'}" for (c, o, f, s) in chans]
    L2 = LayerSpec("V1", "L2", "V1/L4", n4, n_pos1, n_ch2, names2, ["V1_simple_oriented_gabor"] * n_ch2, {}, np.zeros(n2, bool),
                   (a_ptr, a_src, a_w, np.zeros(n2 + 1, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)),
                   _per(g1["x"], n_ch2), _per(g1["y"], n_ch2), (g1["x"], g1["y"], sigma), grid1, nb1)
    n_ch3, kpar = len(colors) * n_o, n_f * n_s
    n3 = n_pos1 * n_ch3
    a3_src = np.empty(n3 * kpar, np.int64)
    r_ = 0
    for p in range(n_pos1):
        for c in range(len(colors)):
            for o in range(n_o):
                base = p * n_ch2 + ((c * n_o + o) * n_f) * n_s
                a3_src[r_ * kpar:(r_ + 1) * kpar] = base + np.arange(kpar)
                r_ += 1
    names3 = [f"{colors[c]}_o{oris[o]:g}" for c in range(len(colors)) for o in range(n_o)]
    L3 = LayerSpec("V1", "L3", "V1/L2", n2, n_pos1, n_ch3, names3, ["V1_phase_pooled_orientation"] * n_ch3, {}, np.zeros(n3, bool),
                   (np.arange(n3 + 1, dtype=np.int64) * kpar, a3_src, np.full(n3 * kpar, 1.0 / kpar, np.float32),
                    np.zeros(n3 + 1, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)),
                   _per(g1["x"], n_ch3), _per(g1["y"], n_ch3), (g1["x"], g1["y"], sigma), grid1, nb1)
    return [L4, L2, L3]


# ---------------------------------------------------------------------- V2: 방향 블록 평균 (L4) → 윤곽 연속·끝점·교차 min2 (L2) → 일대일 (L3)
def build_v2(m: dict[str, Any], pre: RetinaLGN, v1: LayerSpec) -> list[LayerSpec]:
    a = m["areas"]["V2"]
    rad6 = int(m["l6"]["neighbor_grid_radius"])
    oris = [float(t) for t in m["areas"]["V1"]["orientations_deg"]]
    colors = list(pre.colors)
    n_o = len(oris)
    nr1, nphi1 = v1.grid_shape
    nr2, nphi2 = int(a["n_r"]), int(a["n_phi"])
    children = _block_children(nr1, nphi1, nr2, nphi2)
    px, py, prf = _pool_positions(v1, children)
    n_pos = nr2 * nphi2
    nb = grid_neighbors(nr2, nphi2, rad6)
    b4 = CSR(n_pos * n_o, v1.n)
    for P, ch in enumerate(children):
        k = 1.0 / (len(ch) * len(colors))
        for o in range(n_o):
            for c1 in ch:
                for ci in range(len(colors)):
                    b4.add(P * n_o + o, c1 * v1.n_ch + ci * n_o + o, k)
    L4 = LayerSpec("V2", "L4", "V1/L3", v1.n, n_pos, n_o, [f"o{t:g}" for t in oris], ["V2_L4_pooled_orientation"] * n_o, {},
                   np.zeros(n_pos * n_o, bool), b4.finalize(), _per(px, n_o), _per(py, n_o), (px, py, prf), (nr2, nphi2), nb)
    D = np.maximum(float(a["offset_factor"]) * _local_spacing(px, py, pre, nr2, nphi2), 1.0)
    pairs: list[tuple[int, int]] = []
    for diff in a["cross_diffs_deg"]:
        for i in range(n_o):
            j = _ori_index(oris, oris[i] + float(diff))
            if j is not None and j != i and (min(i, j), max(i, j)) not in pairs:
                pairs.append((min(i, j), max(i, j)))
    chans: list[tuple[str, int, int]] = ([("contour", o, 0) for o in range(n_o)] + [("endstop", o, 1) for o in range(n_o)]
                                         + [("endstop", o, -1) for o in range(n_o)] + [("cross", i, j) for (i, j) in pairs])
    n_ch = len(chans)
    b2 = CSR(n_pos * n_ch, n_pos * n_o)
    op = np.zeros(n_pos * n_ch, bool)
    inh = float(a["endstop_inhibition"])
    for P in range(n_pos):
        for ci, (fam, i, j) in enumerate(chans):
            r = P * n_ch + ci
            if fam == "contour":
                f = _displaced(px, py, P, oris[i], D[P], +1)
                bk = _displaced(px, py, P, oris[i], D[P], -1)
                parts = [(P, 0.5)] + ([(f, 0.25)] if f is not None else []) + ([(bk, 0.25)] if bk is not None else [])
                tot = sum(w for _q, w in parts)
                for q_, w in parts:
                    b2.add(r, q_ * n_o + i, w / tot)
            elif fam == "endstop":
                q_ = _displaced(px, py, P, oris[i], D[P], j)
                b2.add(r, P * n_o + i, 1.0)
                if q_ is not None and inh > 0:
                    b2.add(r, q_ * n_o + i, -inh)
            else:
                b2.add(r, P * n_o + i, 1.0, "A")
                b2.add(r, P * n_o + j, 1.0, "B")
                op[r] = True
    names2 = [f"contour_o{oris[i]:g}" if f == "contour" else (f"endstop_o{oris[i]:g}_{'fwd' if j > 0 else 'bwd'}" if f == "endstop"
              else f"cross_o{oris[i]:g}_o{oris[j]:g}") for (f, i, j) in chans]
    roles2 = ["V2_contour_continuation" if f == "contour" else ("V2_end_stopped" if f == "endstop" else "V2_crossing_junction")
              for (f, _i, _j) in chans]
    meta = {"family": [f for (f, _i, _j) in chans], "orientation_deg": [oris[i] for (_f, i, _j) in chans],
            "direction": [(j if f == "endstop" else 0) for (f, _i, j) in chans]}
    L2 = LayerSpec("V2", "L2", "V2/L4", n_pos * n_o, n_pos, n_ch, names2, roles2, meta, op, b2.finalize(), _per(px, n_ch), _per(py, n_ch),
                   (px, py, prf + D), (nr2, nphi2), nb)
    L3 = LayerSpec("V2", "L3", "V2/L2", n_pos * n_ch, n_pos, n_ch, names2, [r_ + "_L3" for r_ in roles2], dict(meta),
                   np.zeros(n_pos * n_ch, bool), identity_csr(n_pos * n_ch), L2.x, L2.y, (px, py, prf + D), (nr2, nphi2), nb)
    return [L4, L2, L3]


# ---------------------------------------------------------------------- V4 고정 기하 (v11 v4_fixed_geometry): 블록 평균 (L4) → 곡선·직선 min2 / 접합 / 선 끝 (L2) → 격자 이웃 평균 (L3)
def curve_candidates(pre: RetinaLGN, l4: LayerSpec, l2_rf: np.ndarray, n_ch: int, chans: list[tuple[str, int, int]],
                     curve_info: list[tuple[int, int, int, int, float]], contour: dict[int, int], oris: list[float], M: int
                     ) -> dict[int, list[tuple[int, int]]]:
    """곡선 L2 행 (P, θA → θB, 부호 s, κ) 의 합법 B 원천 (θB contour 위치 Q): 같은 위치·수용장 밖 제외, 진행 방향·굽힘 쪽·Hermite 경로가
    시야 안·접선 0 아님·접힘 없음 (v11 curve_route_options 의 valid 조건). 원천 주소 오름차순."""
    px, py = l4.pos_x.astype(np.float64), l4.pos_y.astype(np.float64)
    vx, vy = px - pre.cx, pre.cy - py
    n_pos, n_in = l4.n_pos, l4.n_ch
    cinfo = {ch: (i, j, s, kap) for (ch, i, j, s, kap) in curve_info}
    out: dict[int, list[tuple[int, int]]] = {}
    for P in range(n_pos):
        Rj = float(l2_rf[P])
        Pv = np.asarray([vx[P], vy[P]])
        for ch in range(n_ch):
            if chans[ch][0] != "curve":
                continue
            i, j, s, kap = cinfo[ch]
            phi_a, phi_b, _phi_c = curve_directions(oris[i], s, kap)
            ta = np.asarray([math.cos(math.radians(phi_a)), math.sin(math.radians(phi_a))])
            items = []
            for Q in range(n_pos):
                if Q == P or float(math.hypot(px[Q] - px[P], py[Q] - py[P])) > Rj:
                    continue
                Qv = np.asarray([vx[Q], vy[Q]])
                chord = Qv - Pv
                L = float(np.hypot(*chord))
                if L <= 1e-12:
                    raise V14Error(f"V4 위치 {P} 와 {Q} 가 같은 좌표다.")
                p_, dp_ = hermite_path(Pv, Qv, phi_a, phi_b, M)
                psi = np.degrees(np.arctan2(dp_[:, 1], dp_[:, 0]))
                tot_abs = float(np.abs(wrap180(np.diff(psi))).sum())
                if (float(chord @ ta) <= 0.0 or s * float(ta[0] * chord[1] - ta[1] * chord[0]) <= 0.0
                        or (np.hypot(p_[:, 0], p_[:, 1]) > pre.rmax).any() or (np.hypot(dp_[:, 0], dp_[:, 1]) < 1e-9 * L).any()
                        or ((dp_ @ chord) <= 0.0).any() or tot_abs > 180.0):
                    continue
                items.append((Q * n_in + contour[j], Q))
            items.sort(key=lambda it: it[0])
            out[P * n_ch + ch] = items
    return out


def build_v4(m: dict[str, Any], pre: RetinaLGN, v2: LayerSpec) -> list[LayerSpec]:
    a = m["areas"]["V4"]
    rad6 = int(m["l6"]["neighbor_grid_radius"])
    oris = [float(t) for t in m["areas"]["V1"]["orientations_deg"]]
    n_o = len(oris)
    nr2, nphi2 = v2.grid_shape
    nr4, nphi4 = int(a["n_r"]), int(a["n_phi"])
    children = _block_children(nr2, nphi2, nr4, nphi4)
    px, py, prf = _pool_positions(v2, children)
    n_pos = nr4 * nphi4
    nb = grid_neighbors(nr4, nphi4, rad6)
    n_in = v2.n_ch
    b4 = CSR(n_pos * n_in, v2.n)
    for P, ch in enumerate(children):
        for cch in range(n_in):
            for c in ch:
                b4.add(P * n_in + cch, c * n_in + cch, 1.0 / len(ch))
    L4 = LayerSpec("V4", "L4", "V2/L3", v2.n, n_pos, n_in, list(v2.channel_names), ["V4_L4_pooled_" + r for r in v2.channel_roles],
                   dict(v2.channel_meta), np.zeros(n_pos * n_in, bool), b4.finalize(), _per(px, n_in), _per(py, n_in), (px, py, prf),
                   (nr4, nphi4), nb)
    fam, ori_in, dirs = v2.channel_meta["family"], v2.channel_meta["orientation_deg"], v2.channel_meta["direction"]
    contour = {i: next(k for k in range(n_in) if fam[k] == "contour" and abs(ori_in[k] - oris[i]) < 1e-6) for i in range(n_o)}
    endf = {i: next(k for k in range(n_in) if fam[k] == "endstop" and dirs[k] > 0 and abs(ori_in[k] - oris[i]) < 1e-6) for i in range(n_o)}
    endb = {i: next(k for k in range(n_in) if fam[k] == "endstop" and dirs[k] < 0 and abs(ori_in[k] - oris[i]) < 1e-6) for i in range(n_o)}
    crosses = [k for k in range(n_in) if fam[k] == "cross"]
    chans: list[tuple[str, int, int]] = []
    curve_info: list[tuple[int, int, int, int, float]] = []
    for kappa in a["curvature_deg"]:
        for sgn in (1, -1):
            for i in range(n_o):
                j = _ori_index(oris, oris[i] + sgn * float(kappa))
                if j is not None and j != i:
                    curve_info.append((len(chans), i, j, sgn, float(kappa)))
                    chans.append(("curve", i, j))
    chans += [("straight", i, i) for i in range(n_o)] + [("junction", k, k) for k in crosses] + [("lineend", i, i) for i in range(n_o)]
    n_ch = len(chans)
    D = np.maximum(float(a["offset_factor"]) * _local_spacing(px, py, pre, nr4, nphi4), 1.0)
    # 곡선 B = 합법 후보 중 ‖Q − Q_target‖² / max(D², ε) 최소 (동률 → 위치 ID → 원천 ID), Q_target = P + D·(cos φc, sin φc). 모델 구성 때 한 번.
    eps = float(m["v4_fixed"]["score_epsilon"])
    cand = curve_candidates(pre, L4, prf + D, n_ch, chans, curve_info, contour, oris, int(m["curve_path_points"]))
    cinfo = {ch: (i, j, s, kap) for (ch, i, j, s, kap) in curve_info}
    inactive = np.zeros(n_pos * n_ch, bool)
    b2 = CSR(n_pos * n_ch, n_pos * n_in)
    op = np.zeros(n_pos * n_ch, bool)
    for P in range(n_pos):
        for ci, (f, i, j) in enumerate(chans):
            r = P * n_ch + ci
            if f in ("curve", "straight"):
                b2.add(r, P * n_in + contour[i], 1.0, "A")
                op[r] = True
                if f == "curve":
                    _i, _j, s, kap = cinfo[ci]
                    phi_c = curve_directions(oris[i], s, kap)[2]
                    tx = float(px[P]) + float(D[P]) * math.cos(math.radians(phi_c))
                    ty = float(py[P]) - float(D[P]) * math.sin(math.radians(phi_c))
                    items = cand[r]
                    bsrc = -1
                    if items:
                        src_ = np.asarray([it[0] for it in items], np.int64)
                        q_ = np.asarray([it[1] for it in items], np.int64)
                        sc = ((px[q_] - tx) ** 2 + (py[q_] - ty) ** 2) / max(float(D[P]) ** 2, eps)
                        bsrc = int(src_[np.lexsort((src_, q_, sc))[0]])
                else:
                    q_f = _displaced(px, py, P, oris[i], D[P], +1)
                    q_b = _displaced(px, py, P, oris[i], D[P], -1) if q_f is None else None
                    qq = q_f if q_f is not None else (q_b if q_b is not None else -1)
                    bsrc = qq * n_in + contour[i] if qq >= 0 else -1
                if bsrc >= 0:
                    b2.add(r, int(bsrc), 1.0, "B")
                else:
                    inactive[r] = True                                   # 합법 B 원천 없음 → 구조상 비활성 (같은 위치로 대체하지 않는다)
            elif f == "junction":
                b2.add(r, P * n_in + i, 1.0)
            else:
                b2.add(r, P * n_in + endf[i], 0.5)
                b2.add(r, P * n_in + endb[i], 0.5)
    names2, roles2, fam2 = [], [], []
    for (f, i, j) in chans:
        if f == "curve":
            names2.append(f"curve_o{oris[i]:g}_to_o{oris[j]:g}")
            roles2.append("V4_curve_fragment")
        elif f == "straight":
            names2.append(f"straight_o{oris[i]:g}")
            roles2.append("V4_straight_continuation")
        elif f == "junction":
            names2.append("junction_" + v2.channel_names[i])
            roles2.append("V4_junction_relay")
        else:
            names2.append(f"lineend_o{oris[i]:g}")
            roles2.append("V4_line_end")
        fam2.append(f)
    fixed_params = {"mode": FIXED_MODE, "score_epsilon": eps, "curve_path_points": int(m["curve_path_points"])}
    L2 = LayerSpec("V4", "L2", "V4/L4", n_pos * n_in, n_pos, n_ch, names2, roles2, {"family": fam2}, op, b2.finalize(), _per(px, n_ch),
                   _per(py, n_ch), (px, py, prf + D), (nr4, nphi4), nb, missing=inactive, fixed_params=fixed_params)
    nb3, nb3c = grid_neighbors(nr4, nphi4, int(a["l3_grid_radius"]))
    b3 = CSR(n_pos * n_ch, n_pos * n_ch)
    for P in range(n_pos):
        qs = [int(q) for q in nb3[P, :nb3c[P]]]
        for cch in range(n_ch):
            for q_ in qs:
                b3.add(P * n_ch + cch, q_ * n_ch + cch, 1.0 / len(qs))
    L3 = LayerSpec("V4", "L3", "V4/L2", n_pos * n_ch, n_pos, n_ch, list(names2), [r_ + "_L3" for r_ in roles2], {"family": fam2},
                   np.zeros(n_pos * n_ch, bool), b3.finalize(), L2.x, L2.y, (px, py, prf + D), (nr4, nphi4), nb)
    return [L4, L2, L3]


# ---------------------------------------------------------------------- IT: 영역 풀링 (L4) → 전역·영역 특징군·특징군 쌍 min2 (L2) → 일대일 (L3)
def build_it(m: dict[str, Any], pre: RetinaLGN, v4: LayerSpec) -> list[LayerSpec]:
    a = m["areas"]["IT"]
    rad6 = int(m["l6"]["neighbor_grid_radius"])
    nr4, nphi4 = v4.grid_shape
    rr, rp = int(a["region_r"]), int(a["region_phi"])
    children = _block_children(nr4, nphi4, rr, rp)
    px, py, prf = _pool_positions(v4, children)
    n_reg, n_in = rr * rp, v4.n_ch
    b4 = CSR(n_reg * n_in, v4.n)
    for R, ch in enumerate(children):
        for cch in range(n_in):
            for c in ch:
                b4.add(R * n_in + cch, c * n_in + cch, 1.0 / len(ch))
    L4 = LayerSpec("IT", "L4", "V4/L3", v4.n, n_reg, n_in, list(v4.channel_names), ["IT_L4_region_pooled_" + r for r in v4.channel_roles],
                   dict(v4.channel_meta), np.zeros(n_reg * n_in, bool), b4.finalize(), _per(px, n_in), _per(py, n_in), (px, py, prf),
                   (rr, rp), grid_neighbors(rr, rp, rad6))
    fam = v4.channel_meta["family"]
    groups = {g: [k for k in range(n_in) if fam[k] == g] for g in ("curve", "straight", "junction", "lineend")}
    groups = {g: v for g, v in groups.items() if v}
    gnames = list(groups)
    gpairs = [(gnames[i], gnames[j]) for i in range(len(gnames)) for j in range(i + 1, len(gnames))]
    neurons: list[tuple[str, Any]] = ([("global", c) for c in range(n_in)] + [("rgroup", (R, g)) for R in range(n_reg) for g in gnames]
                                      + [("conj", (R, g1, g2)) for R in range(n_reg) for (g1, g2) in gpairs])
    n = len(neurons)
    b2 = CSR(n, n_reg * n_in)
    op = np.zeros(n, bool)
    xs, ys, names, roles, fams = [], [], [], [], []
    for j, (f, info) in enumerate(neurons):
        if f == "global":
            for R in range(n_reg):
                b2.add(j, R * n_in + info, 1.0 / n_reg)
            xs.append(pre.cx), ys.append(pre.cy)
            names.append("global_" + v4.channel_names[info])
            roles.append("IT_global_feature")
        elif f == "rgroup":
            R, g = info
            for k in groups[g]:
                b2.add(j, R * n_in + k, 1.0 / len(groups[g]))
            xs.append(px[R]), ys.append(py[R])
            names.append(f"region{R}_{g}")
            roles.append("IT_region_group")
        else:
            R, g1, g2 = info
            for k in groups[g1]:
                b2.add(j, R * n_in + k, 1.0 / len(groups[g1]), "A")
            for k in groups[g2]:
                b2.add(j, R * n_in + k, 1.0 / len(groups[g2]), "B")
            op[j] = True
            xs.append(px[R]), ys.append(py[R])
            names.append(f"region{R}_{g1}_and_{g2}")
            roles.append("IT_conjunction")
        fams.append(f)
    one = (np.asarray([pre.cx]), np.asarray([pre.cy]), np.asarray([pre.rmax]))
    L2 = LayerSpec("IT", "L2", "IT/L4", n_reg * n_in, 1, n, names, roles, {"family": fams}, op, b2.finalize(), np.asarray(xs), np.asarray(ys),
                   one, None, single_position_neighbors())
    L3 = LayerSpec("IT", "L3", "IT/L2", n, 1, n, list(names), [r_ + "_L3" for r_ in roles], {"family": fams}, np.zeros(n, bool),
                   identity_csr(n), L2.x, L2.y, one, None, single_position_neighbors())
    return [L4, L2, L3]


def build_structure(m: dict[str, Any], pre: RetinaLGN) -> tuple[dict[str, LayerSpec], dict[str, list[int]]]:
    """12 층 전체 구조 (v12 build_structure 와 같은 순서·번호). 반환: 층 사양, 층별 뉴런 번호 범위 [start, end)."""
    specs: dict[str, LayerSpec] = {}
    for sp in build_v1(m, pre):
        specs[sp.key] = sp
    for sp in build_v2(m, pre, specs["V1/L3"]):
        specs[sp.key] = sp
    for sp in build_v4(m, pre, specs["V2/L3"]):
        specs[sp.key] = sp
    for sp in build_it(m, pre, specs["V4/L3"]):
        specs[sp.key] = sp
    N = 0
    ranges: dict[str, list[int]] = {}
    for k in ALL_KEYS:
        sp = specs[k]
        sp.start, sp.end = N, N + sp.n
        ranges[k] = [sp.start, sp.end]
        N = sp.end
    return specs, ranges


def struct_hashes(specs: dict[str, LayerSpec]) -> dict[str, str]:
    return {a: area_hash([specs[f"{a}/{l}"] for l in LAYERS]) for a in AREAS}


def count_valid_edges(specs: dict[str, LayerSpec], keys: Sequence[str] = ALL_KEYS) -> dict[str, int]:
    """유효 간선 = 패딩 아님 · w0 ≠ 0 · 수신 뉴런이 구조상 유효 (V4/L2 의 비활성 곡선 뉴런으로 가는 78 개 제외). 실제 구조에서 센다."""
    out = {}
    for key in keys:
        sp = specs[key]
        inv = sp.missing if sp.missing is not None else np.zeros(sp.n, bool)
        k = 0
        for ptr, w in ((sp.a_ptr, sp.a_w), (sp.b_ptr, sp.b_w)):
            row = np.repeat(np.arange(sp.n, dtype=np.int64), np.diff(ptr))
            k += int(((w != 0) & ~inv[row]).sum())
        out[key] = k
    return out




# ======================================================================
# 비매끄러운 점의 미분 관례 (BP 그래프에서만 쓰는 autograd 함수). 순방향 값은 v12 PyTorch 경로와 같은 연산이다.
#   정확 BP = 매끄러운 구간의 정확한 연쇄법칙 + 아래에 명시한 경계 subgradient (float32 반올림의 이산 함수 미분이 아니다).
# ======================================================================
CONVENTIONS: dict[str, str] = {
    "relu": "뉴런 s = max(0, u − θ): ∂s/∂u = 1[u − θ > 0] (정확히 0 이면 0 — TRACE 의 1[s > 0] 와 같은 관례, v13 과 같다)",
    "min": "u = min(A, B): 작은 가지 1 · 큰 가지 0 · 정확한 동률이면 0.5 / 0.5",
    "l6_clip": "L6 g = clip(1 + κ(r − 1), 0.5, 2): 범위 밖 0 · 안 1 · 정확한 경계 (0.5 또는 2) 1",
    "l6_rect": "L6 이웃 합에서 자기 값을 뺀 값 a 의 음수 반올림 잔여 정류 max(0, a): a ≥ 0 이면 1, a < 0 이면 0",
    "l6_full": "정확 미분 진단은 L6 g 의 자기 항·이웃 항 미분을 모두 포함한다 (g 를 detach 하지 않는다). TRACE 는 g 를 고정 배율로 쓴다.",
    "gamma": "γ = float32(1 + res), w = w0·γ: ∂γ/∂res = 1, ∂w/∂res = w0 (float32 반올림 자체는 미분하지 않는다)",
    "inactive": "구조상 비활성 뉴런 (V4/L2 의 합법 B 원천 없음, u = s = 0 으로 고정) 과 ELL 채움 칸: 미분 0, gain 0 유지",
    "input": "각 조건의 입력 캐시 (A: V2/L3, B: V1/L3, C: LGN) 는 상수 (detach). 학습하지 않는 영역은 순방향에만 쓰인다.",
}

if torch is not None:
    class _Relu0(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any) -> Any:
            ctx.save_for_backward(x)
            return torch.clamp(x, min=0.0)

        @staticmethod
        def backward(ctx: Any, g: Any) -> Any:
            (x,) = ctx.saved_tensors
            return g * (x > 0).to(g.dtype)

    class _RectNb(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any) -> Any:
            ctx.save_for_backward(x)
            return torch.clamp(x, min=0.0)

        @staticmethod
        def backward(ctx: Any, g: Any) -> Any:
            (x,) = ctx.saved_tensors
            return g * (x >= 0).to(g.dtype)

    class _Min2(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, a: Any, b: Any) -> Any:
            ctx.save_for_backward(a, b)
            return torch.minimum(a, b)

        @staticmethod
        def backward(ctx: Any, g: Any) -> Any:
            a, b = ctx.saved_tensors
            eq = (a == b).to(g.dtype) * 0.5
            return g * ((a < b).to(g.dtype) + eq), g * ((b < a).to(g.dtype) + eq)

    class _ClipIn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, lo: float, hi: float) -> Any:
            ctx.save_for_backward(x)
            ctx.lo, ctx.hi = lo, hi
            return torch.clamp(x, min=lo, max=hi)

        @staticmethod
        def backward(ctx: Any, g: Any) -> Any:
            (x,) = ctx.saved_tensors
            return g * ((x >= ctx.lo) & (x <= ctx.hi)).to(g.dtype), None, None


def _nograd(fn: Callable[..., Any]) -> Callable[..., Any]:
    """torch.no_grad 를 호출 때만 건다 (PyTorch 가 없어도 import 는 된다; 전역 grad 설정은 바꾸지 않는다)."""
    @functools.wraps(fn)
    def wrapper(*a: Any, **k: Any) -> Any:
        with torch.no_grad():
            return fn(*a, **k)
    return wrapper


def f_relu0(x: Any) -> Any:
    return _Relu0.apply(x) if x.requires_grad else torch.clamp(x, min=0.0)


def f_rect(x: Any) -> Any:
    return _RectNb.apply(x) if x.requires_grad else torch.clamp(x, min=0.0)


def f_min2(a: Any, b: Any) -> Any:
    return _Min2.apply(a, b) if (a.requires_grad or b.requires_grad) else torch.minimum(a, b)


def f_clip_in(x: Any, lo: float, hi: float) -> Any:
    return _ClipIn.apply(x, float(lo), float(hi)) if x.requires_grad else torch.clamp(x, min=float(lo), max=float(hi))


class TT:
    """장치·자료형 묶음. v12 Backend 의 PyTorch 경로와 같은 연산 (gather·원소별 곱·마지막 축 합·cat·where·clamp) 만 쓴다."""

    def __init__(self, device: Any, dtype: Any, max_gather: int):
        self.dev, self.dt, self.max_gather = device, dtype, int(max_gather)
        self.np_dt = np.float32 if dtype == torch.float32 else np.float64

    def f(self, a: Any) -> Any:
        return torch.from_numpy(np.array(a, dtype=self.np_dt, copy=True, order="C")).to(self.dev)

    def i64(self, a: Any) -> Any:
        return torch.from_numpy(np.array(a, dtype=np.int64, copy=True, order="C")).to(self.dev)

    def bool_(self, a: Any) -> Any:
        return torch.from_numpy(np.array(a, dtype=bool, copy=True, order="C")).to(self.dev)

    def zeros(self, shape: Sequence[int]) -> Any:
        return torch.zeros(tuple(int(s) for s in shape), dtype=self.dt, device=self.dev)

    def pad_zero_col(self, x: Any) -> Any:
        return torch.cat([x, self.zeros((int(x.shape[0]), 1))], dim=1)

    def ell(self, xe: Any, idx: Any, w: Any) -> Any:
        """xe (B, n_src+1) (마지막 열 = 0 채움), idx·w (r, K) → (B, r) = Σ_k xe[:, idx[r,k]]·w[r,k] (v12 와 같은 행 조각)."""
        B, r, K = int(xe.shape[0]), int(idx.shape[0]), int(idx.shape[1])
        rows = max(1, self.max_gather // max(1, B * K))
        if rows >= r:
            return (xe[:, idx] * w).sum(-1)
        return torch.cat([(xe[:, idx[a:a + rows]] * w[a:a + rows]).sum(-1) for a in range(0, r, rows)], dim=1)

    def to_np(self, x: Any) -> np.ndarray:
        return x.detach().to("cpu").numpy()


class BucketELL:
    """CSR → 팬인 크기별 ELL 묶음 (v12 BucketELL 과 같은 묶음·열 순서). TRACE 의 전치 배분 (연결 칸 → 원천 뉴런) 에만 쓴다."""

    def __init__(self, tt: TT, ptr: np.ndarray, src: np.ndarray, w: np.ndarray, n_src: int):
        n = len(ptr) - 1
        self.n, self.n_src, self.edges = n, int(n_src), int(len(src))
        self.parts: list[tuple[Any, Any]] = []
        self.inv: Any = None
        if self.edges == 0:
            return
        fan = np.diff(ptr)
        K = np.ones(n, np.int64)
        nz = fan > 0
        K[nz] = np.left_shift(1, np.ceil(np.log2(fan[nz])).astype(np.int64))
        row_of_edge = np.repeat(np.arange(n, dtype=np.int64), fan)
        col = np.arange(len(src), dtype=np.int64) - ptr[row_of_edge]
        perm = []
        for k in np.unique(K):
            rows = np.nonzero(K == k)[0]
            local = np.full(n, -1, np.int64)
            local[rows] = np.arange(len(rows))
            idx = np.full((len(rows), int(k)), self.n_src, np.int64)
            ww = np.zeros((len(rows), int(k)), np.float32)
            em = K[row_of_edge] == k
            idx[local[row_of_edge[em]], col[em]] = src[em]
            ww[local[row_of_edge[em]], col[em]] = w[em]
            self.parts.append((tt.i64(idx), tt.f(ww)))
            perm.append(rows)
        perm_ = np.concatenate(perm)
        if not np.array_equal(perm_, np.arange(n)):
            self.inv = tt.i64(np.argsort(perm_))

    def apply(self, tt: TT, xe: Any) -> Any:
        if not self.parts:
            return tt.zeros((int(xe.shape[0]), self.n))
        outs = [tt.ell(xe, idx, w) for idx, w in self.parts]
        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
        return out if self.inv is None else out[:, self.inv]


class L6:
    """L6 상대 활동 조절 (v12 와 같다): r_j = CONF_j / (mean_{k∈N(j), k≠j} CONF_k + ε), g_j = clip(1 + κ(r_j − 1), g_min, g_max), 이웃 없음 → 1."""

    def __init__(self, tt: TT, sp: LayerSpec, l6cfg: dict[str, Any]):
        self.n_pos, self.n_ch = sp.n_pos, sp.n_ch
        self.include_self = bool(l6cfg["include_self"])
        self.eps, self.kappa = float(l6cfg["epsilon"]), float(l6cfg["kappa"])
        self.g_min, self.g_max = float(l6cfg["g_min"]), float(l6cfg["g_max"])
        cnt = np.repeat(sp.pos_nb_count * sp.n_ch, sp.n_ch) - (0 if self.include_self else 1)
        self.pos_nb = tt.i64(sp.pos_nb)
        self.has_nb = tt.bool_(cnt > 0)
        self.has_nb_np = cnt > 0
        self.nb_div = tt.f(np.maximum(cnt, 1))

    @staticmethod
    def applies(sp: LayerSpec, l6cfg: dict[str, Any]) -> bool:
        return bool(l6cfg["enabled"]) and sp.name in ("L2", "L3") and sp.name in l6cfg["layers"]

    def gain(self, tt: TT, conf: Any, probe: dict[str, Any] | None = None) -> Any:
        B = int(conf.shape[0])
        pos_sum = conf.reshape(B, self.n_pos, self.n_ch).sum(-1)
        nb_sum = tt.pad_zero_col(pos_sum)[:, self.pos_nb].sum(-1)
        nb_n = torch.repeat_interleave(nb_sum, self.n_ch, dim=1)
        arg = None
        if not self.include_self:
            arg = nb_n - conf
            nb_n = f_rect(arg)
        r = conf / (nb_n / self.nb_div + self.eps)
        x = 1.0 + self.kappa * (r - 1.0)
        g = torch.where(self.has_nb, f_clip_in(x, self.g_min, self.g_max), torch.ones_like(x))
        if probe is not None:
            probe["l6_x"], probe["l6_arg"] = x, arg
        return g



class Part:
    """간선 묶음 하나 (입력군 A/B 의 팬인 크기별 ELL): 주소·w0·잔차 res (γ = 1 + res). 유효 칸 = w0 ≠ 0 이고 수신 뉴런이 유효."""

    def __init__(self, layer: str, grp: str, i: int, rows: np.ndarray, idx: np.ndarray, w0: np.ndarray, tt: TT):
        self.layer, self.grp, self.i = layer, grp, i
        self.name = f"{layer.replace('/', '.')}.{grp}{i}"
        self.rows = rows
        self.r, self.K = int(idx.shape[0]), int(idx.shape[1])
        self.w0_np = w0
        self.rows_t, self.idx = tt.i64(rows), tt.i64(idx)
        self.w0 = tt.f(w0)
        self.res = tt.zeros((self.r, self.K))
        self.gam = self.res + 1.0
        self.weff = self.w0 * self.gam
        self.dg: Any = None
        self.off = 0
        self.valid_np = np.zeros((self.r, self.K), bool)       # GainLayer 가 채운다
        self.valid_t: Any = None

    def set_res(self, res: Any) -> None:
        self.res = res
        self.gam = res + 1.0
        self.weff = self.w0 * self.gam


class GainELL:
    """입력군 하나 (A 또는 B) 의 간선 묶음 (v12 BucketELL · v13 GainELL 과 같은 묶음·열 순서)."""

    def __init__(self, tt: TT, layer: str, grp: str, ptr: np.ndarray, src: np.ndarray, w: np.ndarray, n_src: int):
        n = len(ptr) - 1
        self.n, self.n_src, self.edges = n, int(n_src), int(len(src))
        self.parts: list[Part] = []
        self.inv: Any = None
        self.part_of_row = np.full(n, -1, np.int64)
        self.local_of_row = np.full(n, -1, np.int64)
        if self.edges == 0:
            return
        fan = np.diff(ptr)
        K = np.ones(n, np.int64)
        nz = fan > 0
        K[nz] = np.left_shift(1, np.ceil(np.log2(fan[nz])).astype(np.int64))
        row_of_edge = np.repeat(np.arange(n, dtype=np.int64), fan)
        col = np.arange(len(src), dtype=np.int64) - ptr[row_of_edge]
        perm = []
        for pi, k in enumerate(np.unique(K)):
            rows = np.nonzero(K == k)[0]
            self.part_of_row[rows] = pi
            self.local_of_row[rows] = np.arange(len(rows))
            idx = np.full((len(rows), int(k)), self.n_src, np.int64)
            ww = np.zeros((len(rows), int(k)), np.float32)
            em = K[row_of_edge] == k
            idx[self.local_of_row[row_of_edge[em]], col[em]] = src[em]
            ww[self.local_of_row[row_of_edge[em]], col[em]] = w[em]
            self.parts.append(Part(layer, grp, pi, rows, idx, ww, tt))
            perm.append(rows)
            del idx
        perm_ = np.concatenate(perm)
        if not np.array_equal(perm_, np.arange(n)):
            self.inv = tt.i64(np.argsort(perm_))

    def assemble(self, tt: TT, outs: Sequence[Any], B: int) -> Any:
        if not self.parts:
            return tt.zeros((int(B), self.n))
        out = outs[0] if len(outs) == 1 else torch.cat(list(outs), dim=1)
        return out if self.inv is None else out[:, self.inv]

    def apply(self, tt: TT, xe: Any, weffs: Sequence[Any] | None = None) -> Any:
        if not self.parts:
            return tt.zeros((int(xe.shape[0]), self.n))
        ws = [p.weff for p in self.parts] if weffs is None else weffs
        return self.assemble(tt, [tt.ell(xe, p.idx, w) for p, w in zip(self.parts, ws)], int(xe.shape[0]))


class GainLayer:
    def __init__(self, tt: TT, sp: LayerSpec, model: dict[str, Any], q: np.ndarray, thr: np.ndarray):
        self.sp = sp
        self.key, self.src_key, self.n, self.n_src = sp.key, sp.src_key, sp.n, sp.n_src
        self.A = GainELL(tt, sp.key, "A", sp.a_ptr, sp.a_src, sp.a_w, sp.n_src)
        self.B = GainELL(tt, sp.key, "B", sp.b_ptr, sp.b_src, sp.b_w, sp.n_src) if len(sp.b_src) else None
        self.op_min_np = np.asarray(sp.op_min, bool)
        self.op_min = tt.bool_(sp.op_min) if self.B is not None else None
        inv = np.zeros(self.n, bool) if sp.missing is None else np.asarray(sp.missing, bool).copy()
        self.invalid_np = inv
        self.invalid = tt.bool_(inv) if inv.any() else None
        self.valid_f = tt.f((~inv).astype(np.float32)) if inv.any() else None
        self.q_np, self.thr_np = np.asarray(q, np.float32).copy(), np.asarray(thr, np.float32).copy()
        self.q, self.thr = tt.f(q), tt.f(thr)
        self.l6 = L6(tt, sp, model["l6"]) if L6.applies(sp, model["l6"]) else None
        self.F = 0
        nvalid = 0
        for _nm, ELL in self.groups():
            for p in ELL.parts:
                p.off = self.F
                self.F += p.r * p.K
                p.valid_np = (p.w0_np != 0) & ~inv[p.rows][:, None]
                nvalid += int(p.valid_np.sum())
        self.n_valid_edges = nvalid
        self.n_edges = int(len(sp.a_src) + len(sp.b_src))
        self.T: BucketELL | None = None

    def groups(self) -> list[tuple[str, GainELL]]:
        return [("A", self.A)] + ([("B", self.B)] if self.B is not None else [])

    def parts(self) -> list[Part]:
        return [p for _nm, ELL in self.groups() for p in ELL.parts]

    def ensure_T(self, tt: TT) -> None:
        """전치 묶음 (원천 뉴런 ← 자기가 보낸 간선 칸, 가중치 sign(w0)) 을 필요할 때만 만든다 (v13 과 같은 정렬·묶음)."""
        if self.T is not None:
            return
        sp, inv = self.sp, self.invalid_np
        pos_l, src_l, sgn_l = [], [], []
        for ELL, ptr, src, w in ((self.A, sp.a_ptr, sp.a_src, sp.a_w), (self.B, sp.b_ptr, sp.b_src, sp.b_w)):
            if ELL is None or not ELL.parts:
                continue
            row = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(ptr))
            col = np.arange(len(src), dtype=np.int64) - ptr[row]
            pofs = np.asarray([p.off for p in ELL.parts], np.int64)
            pK = np.asarray([p.K for p in ELL.parts], np.int64)
            pr = ELL.part_of_row[row]
            flat = pofs[pr] + ELL.local_of_row[row] * pK[pr] + col
            ok = (w != 0) & ~inv[row]
            pos_l.append(flat[ok])
            src_l.append(np.asarray(src, np.int64)[ok])
            sgn_l.append(np.sign(w[ok]).astype(np.float32))
        pos = np.concatenate(pos_l) if pos_l else np.zeros(0, np.int64)
        s_ = np.concatenate(src_l) if src_l else np.zeros(0, np.int64)
        g_ = np.concatenate(sgn_l) if sgn_l else np.zeros(0, np.float32)
        order = np.lexsort((pos, s_))
        t_ptr = np.concatenate([[0], np.cumsum(np.bincount(s_, minlength=self.n_src))]).astype(np.int64)
        self.T = BucketELL(tt, t_ptr, pos[order], g_[order], self.F)


class TraceStats:
    """진단용 층별 집계 (학습 갱신에는 쓰지 않는다). 표본 수로 가중한 합만 모은다 (마지막 작은 배치를 같은 비중으로 평균하지 않는다)."""

    def __init__(self) -> None:
        self.d: dict[str, dict[str, float]] = {}

    def _acc(self, key: str, name: str, t: Any) -> None:
        o = self.d.setdefault(key, {})
        tt = t.detach().double()
        o[f"{name}_n"] = o.get(f"{name}_n", 0.0) + float(tt.numel())
        o[f"{name}_sq"] = o.get(f"{name}_sq", 0.0) + float((tt * tt).sum().item())
        o[f"{name}_abs"] = o.get(f"{name}_abs", 0.0) + float(tt.abs().sum().item())
        o[f"{name}_zero"] = o.get(f"{name}_zero", 0.0) + float((tt == 0).sum().item())

    def layer_in(self, key: str, d: Any, ell: Any) -> None:
        self._acc(key, "d", d)
        self._acc(key, "ell", ell)

    def cancel(self, key: str, sum_abs_c: float, sum_abs_dsrc: float) -> None:
        o = self.d.setdefault(key, {})
        o["cancel_abs_c"] = o.get("cancel_abs_c", 0.0) + float(sum_abs_c)
        o["cancel_abs_dsrc"] = o.get("cancel_abs_dsrc", 0.0) + float(sum_abs_dsrc)

    def result(self) -> dict[str, dict[str, Any]]:
        out = {}
        for k, o in self.d.items():
            r: dict[str, Any] = {}
            for nm in ("d", "ell"):
                n = o.get(f"{nm}_n", 0.0)
                if n:
                    r[f"{nm}_rms"] = math.sqrt(o[f"{nm}_sq"] / n)
                    r[f"{nm}_mean_abs"] = o[f"{nm}_abs"] / n
                    r[f"{nm}_zero_frac"] = o[f"{nm}_zero"] / n
            if "cancel_abs_c" in o:
                den = o["cancel_abs_c"]
                r["sign_cancel"] = None if den == 0 else min(1.0, max(0.0, 1.0 - o["cancel_abs_dsrc"] / den))
            out[k] = r
        return out


class Engine:
    """층 사슬 하나 (ALL_KEYS 의 연속 구간) + 학습 범위 마스크. 순방향 하나 · raw TRACE 하나 (마스크의 가장 낮은 층에서 멈춘다)."""

    def __init__(self, tt: TT, specs: dict[str, LayerSpec], model: dict[str, Any], q_full: np.ndarray, thr_full: np.ndarray, *,
                 keys: Sequence[str], learn: Sequence[str], gain_min: float, gain_max: float, memory_mb: int):
        self.tt = tt
        self.keys = tuple(keys)
        i0 = ALL_KEYS.index(self.keys[0])
        if self.keys != ALL_KEYS[i0:i0 + len(self.keys)]:
            raise V14Error(f"엔진 층은 연속 구간이어야 한다: {self.keys}")
        lset = set(learn)
        self.learn = tuple(k for k in self.keys if k in lset)
        if lset - set(self.keys) or (self.learn and self.learn != self.keys[len(self.keys) - len(self.learn):]):
            raise V14Error(f"학습 범위는 엔진 층의 위쪽 연속 구간이어야 한다: {learn}")
        self.layers = [GainLayer(tt, specs[k], model, q_full[specs[k].start:specs[k].end], thr_full[specs[k].start:specs[k].end])
                       for k in self.keys]
        self.by_key = {L.key: L for L in self.layers}
        self.lo = len(self.keys) - len(self.learn)                         # 가장 낮은 학습 층의 위치 (없으면 len)
        for li in range(self.lo + 1, len(self.layers)):
            self.layers[li].ensure_T(tt)
        self.parts: list[Part] = [p for L in self.layers for p in L.parts()]
        self.learn_parts: list[Part] = [p for L in self.layers if L.key in lset for p in L.parts()]
        self.in_key = specs[self.keys[0]].src_key
        self.in_dim = self.layers[0].n_src
        self.dim = self.layers[-1].n
        self.lo_res, self.hi_res = float(gain_min) - 1.0, float(gain_max) - 1.0
        self.elem_budget = max(1 << 16, int(int(memory_mb) * 2 ** 20 / 16))       # v12·v13 와 같은 표본·칸 조각 상한
        self.n_learnable = sum(L.n_valid_edges for L in self.layers if L.key in lset)
        self.chunk_log: dict[str, Any] = {}

    # ---------------------------------------------------------------- 순방향 (record: none / outs / trace / full)
    def forward(self, x0: Any, *, record: str = "none", leaves: Sequence[Any] | None = None, stop_l6: bool = False) -> dict[str, Any]:
        tt = self.tt
        lay: dict[str, dict[str, Any]] = {}
        prev = x0
        leaf_of = {id(p): k for k, p in enumerate(self.learn_parts)} if leaves is not None else {}

        def ws(ELL: GainELL) -> list[Any] | None:
            if leaves is None:
                return None
            return [p.w0 * (leaves[leaf_of[id(p)]] + 1.0) if id(p) in leaf_of else p.weff for p in ELL.parts]

        for L in self.layers:
            xe = tt.pad_zero_col(prev)
            sa = L.A.apply(tt, xe, ws(L.A))
            sb = L.B.apply(tt, xe, ws(L.B)) if L.B is not None else None
            if sb is not None:
                u = torch.where(L.op_min, f_min2(sa, sb), sa + sb)
                if L.invalid is not None:
                    u = torch.where(L.invalid, tt.zeros(u.shape), u)
            else:
                u = sa
            pre = u - L.thr
            s = f_relu0(pre)
            if L.invalid is not None:
                s = torch.where(L.invalid, tt.zeros(s.shape), s)
            conf = L.q * s
            probe: dict[str, Any] | None = {} if record == "full" else None
            g = None
            if L.l6 is not None:
                if stop_l6 and conf.requires_grad:
                    with torch.no_grad():
                        g = L.l6.gain(tt, conf.detach(), probe)
                else:
                    g = L.l6.gain(tt, conf, probe)
            out = conf if g is None else g * conf
            if record == "outs":
                lay[L.key] = {"out": out}
            elif record in ("trace", "full"):
                lay[L.key] = {"sa": sa, "sb": sb, "s": s, "g": g, "out": out}
                if record == "full":
                    lay[L.key].update(pre=pre, **(probe or {}))
            prev = out
        return {"x0": x0, "layers": lay, "h": prev}

    # ---------------------------------------------------------------- raw TRACE (v13 와 같은 식; 큰 층은 행·표본 조각)
    def _lambdas(self, L: GainLayer, r: dict[str, Any]) -> tuple[Any, Any]:
        if L.B is None:
            return None, None
        sa, sb = r["sa"], r["sb"]
        one, zero = torch.ones_like(sa), torch.zeros_like(sa)
        half = one * 0.5
        la = torch.where(sa < sb, one, torch.where(sb < sa, zero, half))
        lb = torch.where(sb < sa, one, torch.where(sa < sb, zero, half))
        return torch.where(L.op_min, la, one), torch.where(L.op_min, lb, one)

    def _kappa(self, L: GainLayer, r: dict[str, Any]) -> Any:
        act = (r["s"] > 0).to(self.tt.dt)
        k = L.q * act if r["g"] is None else L.q * r["g"] * act
        return k if L.valid_f is None else k * L.valid_f

    @_nograd
    def route_back(self, rec: dict[str, Any], d_top: Any, stats: TraceStats | None = None) -> None:
        """d_top: IT/L3 출력에 도착한 교정 (B, 146). 층마다 ℓ = κ·d 로 Σ_batch ℓ·λ·x 를 간선 칸마다 모으고 앞 층으로 d_src 를 보낸다.
        학습 범위의 가장 낮은 층에서는 갱신량만 모으고 끝낸다 (그 아래로 보낼 교정은 만들지 않는다)."""
        d = d_top
        for li in range(len(self.layers) - 1, self.lo - 1, -1):
            L = self.layers[li]
            r = rec["layers"][L.key]
            x = rec["x0"] if li == 0 else rec["layers"][self.layers[li - 1].key]["out"]
            ell = self._kappa(L, r) * d
            if stats is not None:
                stats.layer_in(L.key, d, ell)
            lamA, lamB = self._lambdas(L, r)
            d = self._route_layer(L, x, ell, lamA, lamB, need_src=(li > self.lo), stats=stats)

    def _route_layer(self, L: GainLayer, x: Any, ell: Any, lamA: Any, lamB: Any, need_src: bool, stats: TraceStats | None) -> Any:
        B = int(x.shape[0])
        if B * L.F <= self.elem_budget:
            return self._route_small(L, x, ell, lamA, lamB, need_src, stats)
        return self._route_big(L, x, ell, lamA, lamB, need_src, stats)

    def _route_small(self, L: GainLayer, x: Any, ell: Any, lamA: Any, lamB: Any, need_src: bool, stats: TraceStats | None) -> Any:
        """v13 _route_layer 와 같은 연산 (표본 조각 하나 = 배치 전체)."""
        tt = self.tt
        B = int(x.shape[0])
        xe = tt.pad_zero_col(x)
        Bc = max(1, min(B, int(self.elem_budget // max(1, L.F))))
        groups = [(L.A, lamA)] + ([(L.B, lamB)] if L.B is not None else [])
        chunks = []
        for b0 in range(0, B, Bc):
            b1 = min(B, b0 + Bc)
            nb = b1 - b0
            xc, ec = xe[b0:b1], ell[b0:b1]
            scores: list[Any] = []
            S = None
            for ELL, lam in groups:
                lc = lam[b0:b1] if lam is not None else None
                outs = []
                for p in ELL.parts:
                    xg = xc[:, p.idx]                                          # (nb, r, K) 원천 출력 x (채움 칸 = 0)
                    er = ec[:, p.rows_t]
                    if lc is not None:
                        er = er * lc[:, p.rows_t]
                    acc = (er[:, :, None] * xg).sum(0)                          # Σ_batch ℓ_dst·λ_e·x_src
                    p.dg = acc if p.dg is None else p.dg + acc
                    if need_src:
                        sc = abs(xg * p.weff)                                  # score_e = |w0·γ·x| (raw TRACE: λ 를 곱하지 않는다)
                        outs.append(sc.sum(-1))
                        scores.append(sc)
                if need_src:
                    Sg = ELL.assemble(tt, outs, nb)
                    S = Sg if S is None else S + Sg
            if not need_src:
                continue
            if L.valid_f is not None:
                S = S * L.valid_f
            pos = S > 0
            s_safe = torch.where(pos, S, torch.ones_like(S))                     # Σ score = 0 → 배분 0
            fac = torch.where(pos, ec, torch.zeros_like(S))
            cflat = tt.zeros((nb, L.F + 1))
            k = 0
            for ELL, _lam in groups:
                for p in ELL.parts:
                    fr = fac[:, p.rows_t][:, :, None]
                    c = (scores[k] / s_safe[:, p.rows_t][:, :, None]) * fr      # P_e = score_e / S_j 를 먼저, 그다음 ℓ_j
                    cflat[:, p.off:p.off + p.r * p.K] = c.reshape(nb, -1)
                    scores[k] = None
                    k += 1
            dsrc = L.T.apply(tt, cflat)                                         # d_src = Σ sign(w0)·P_e·ℓ (원천별 고정 주소 합)
            if stats is not None:
                stats.cancel(L.key, float(cflat.abs().double().sum().item()), float(dsrc.abs().double().sum().item()))
            chunks.append(dsrc)
        if not need_src:
            return None
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def _route_big(self, L: GainLayer, x: Any, ell: Any, lamA: Any, lamB: Any, need_src: bool, stats: TraceStats | None) -> Any:
        """큰 층 (V1/L2): ① 행 조각마다 배치 전체로 Σ_batch ℓ·λ·x 와 수신 뉴런별 score 합 → 분모 S 완성
        ② 표본 조각 × 행 조각으로 P = score/S 배분 → 전치 묶음으로 원천 합. 조각 크기와 무관하게 같은 식이다 (분모는 전체 incoming 합)."""
        tt = self.tt
        B = int(x.shape[0])
        xe = tt.pad_zero_col(x)
        groups = [(L.A, lamA)] + ([(L.B, lamB)] if L.B is not None else [])
        S = None
        log = self.chunk_log.setdefault(L.key, {"pass1_rows": {}, "pass2_samples": None, "pass2_rows": {}})
        for ELL, lam in groups:
            outs = []
            for p in ELL.parts:
                rpc = max(1, int(self.elem_budget // max(1, B * p.K)))
                log["pass1_rows"][p.name] = rpc
                dg = torch.empty((p.r, p.K), dtype=tt.dt, device=tt.dev)
                ssum = tt.zeros((B, p.r)) if need_src else None
                for r0 in range(0, p.r, rpc):
                    r1 = min(p.r, r0 + rpc)
                    xg = xe[:, p.idx[r0:r1]]
                    rows = p.rows_t[r0:r1]
                    er = ell[:, rows]
                    if lam is not None:
                        er = er * lam[:, rows]
                    dg[r0:r1] = (er[:, :, None] * xg).sum(0)
                    if need_src:
                        ssum[:, r0:r1] = abs(xg * p.weff[r0:r1]).sum(-1)
                    del xg, er
                p.dg = dg if p.dg is None else p.dg + dg
                outs.append(ssum)
            if need_src:
                Sg = ELL.assemble(tt, outs, B)
                S = Sg if S is None else S + Sg
        if not need_src:
            return None
        if L.valid_f is not None:
            S = S * L.valid_f
        pos = S > 0
        s_safe = torch.where(pos, S, torch.ones_like(S))
        fac = torch.where(pos, ell, torch.zeros_like(S))
        nbc = max(1, min(B, int(self.elem_budget // max(1, L.F + 1))))
        log["pass2_samples"] = nbc
        chunks = []
        for b0 in range(0, B, nbc):
            b1 = min(B, b0 + nbc)
            nb = b1 - b0
            xc = xe[b0:b1]
            ss, ff = s_safe[b0:b1], fac[b0:b1]
            cflat = tt.zeros((nb, L.F + 1))
            for ELL, _lam in groups:
                for p in ELL.parts:
                    rpc = max(1, int(self.elem_budget // max(1, nb * p.K)))
                    log["pass2_rows"][p.name] = rpc
                    for r0 in range(0, p.r, rpc):
                        r1 = min(p.r, r0 + rpc)
                        rows = p.rows_t[r0:r1]
                        sc = abs(xc[:, p.idx[r0:r1]] * p.weff[r0:r1])
                        c = (sc / ss[:, rows][:, :, None]) * ff[:, rows][:, :, None]
                        cflat[:, p.off + r0 * p.K:p.off + r1 * p.K] = c.reshape(nb, -1)
                        del sc, c
            dsrc = L.T.apply(tt, cflat)
            if stats is not None:
                stats.cancel(L.key, float(cflat.abs().double().sum().item()), float(dsrc.abs().double().sum().item()))
            chunks.append(dsrc)
            del cflat
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def clear_grads(self) -> None:
        for p in self.parts:
            p.dg = None

    @_nograd
    def trace_deltas(self, eta_edge: float, n_batch: int) -> list[Any]:
        """Δres = η_edge·w0·(Σ_batch ℓ·λ·x)/배치 수 (v12·v13 와 같은 곱 순서). 학습 범위 부품만. 모은 값은 비운다."""
        out = [None if p.dg is None else p.w0 * p.dg * (float(eta_edge) / float(n_batch)) for p in self.learn_parts]
        self.clear_grads()
        return out

    @_nograd
    def propose(self, deltas: Sequence[Any]) -> list[tuple[Part, Any]]:
        """res_new = clip(res + Δ, γ_min − 1, γ_max − 1). NaN/Inf 가 있으면 어디인지 밝히고 적용하지 않는다."""
        todo, raws = [], []
        for p, d in zip(self.learn_parts, deltas):
            if d is None:
                continue
            raw = p.res + d
            raws.append((p, raw))
            todo.append((p, torch.clamp(raw, min=self.lo_res, max=self.hi_res)))
        if raws and not bool(torch.stack([torch.isfinite(x).all() for _p, x in raws]).all().item()):
            bad = [p.name for p, x in raws if not bool(torch.isfinite(x).all().item())]
            raise NumericalError(f"gain 갱신 후보에 NaN/Inf 가 있다 (부품 {', '.join(bad[:6])}). 이 배치를 적용하지 않는다.")
        return todo

    @staticmethod
    def commit(todo: Sequence[tuple[Part, Any]]) -> None:
        for p, new in todo:
            p.set_res(new)

    # ---------------------------------------------------------------- 정확 미분 (진단 전용, VJP: NumPy float64 head 의 해석 미분 → autograd)
    def exact_grads(self, x0: Any, W: np.ndarray, b: np.ndarray, y: np.ndarray, *, per_sample: bool = False) -> dict[str, Any]:
        """∂CE/∂res (학습 범위 부품 순서, 배치 평균 CE). per_sample = 표본마다 그래프를 따로 만들어 더한다 (큰 V1 그래프의 메모리를 줄인다)."""
        n = len(y)
        sl = [slice(i, i + 1) for i in range(n)] if per_sample else [slice(0, n)]
        tot: list[Any] = [torch.zeros_like(p.res) for p in self.learn_parts]
        hs, ps, lps = [], [], []
        for s_ in sl:
            leaves = [p.res.detach().clone().requires_grad_(True) for p in self.learn_parts]
            with torch.enable_grad():
                h_t = self.forward(x0[s_], leaves=leaves)["h"]
                if not h_t.requires_grad:
                    raise NumericalError("정확 미분 그래프가 끊겼다 (h 에 grad_fn 이 없다).")
                h = h_t.detach().to("cpu").numpy().astype(np.float64)
                _z, p_, logp = head_forward(W, b, h)
                dL_dh = ((p_ - onehot(y[s_])) @ W) / n                         # 평균은 전체 표본 수로 한 번만
                go = torch.from_numpy(np.ascontiguousarray(dL_dh.astype(self.tt.np_dt))).to(self.tt.dev)
                gr = torch.autograd.grad(h_t, leaves, grad_outputs=go, allow_unused=False)
            for t, g in zip(tot, gr):
                t += g.detach()
            hs.append(h)
            ps.append(p_)
            lps.append(logp)
        return {"grads": tot, "h": np.concatenate(hs), "p": np.concatenate(ps), "logp": np.concatenate(lps)}

    # ---------------------------------------------------------------- 상태 (학습 범위 부품, v12·v13 와 같은 이름 g.<영역>.<층>.<A|B><번호>)
    def gain_arrays(self, prefix: str = "g") -> dict[str, np.ndarray]:
        return {f"{prefix}.{p.name}": self.tt.to_np(p.res).astype(np.float32).copy() for p in self.learn_parts}

    def load_gain_arrays(self, arrays: dict[str, np.ndarray], prefix: str = "g") -> None:
        new = []
        for p in self.learn_parts:
            k = f"{prefix}.{p.name}"
            if k not in arrays:
                raise IntegrityError(f"저장 상태에 gain 배열 {k} 가 없다 (다른 구조·범위의 상태다).")
            a = np.asarray(arrays[k], np.float32)
            if a.shape != (p.r, p.K) or not np.isfinite(a).all() or a.min() < self.lo_res - 1e-6 or a.max() > self.hi_res + 1e-6:
                raise IntegrityError(f"gain 배열 {k} 의 모양·값이 올바르지 않다.")
            if np.any(a[~p.valid_np] != 0):
                raise IntegrityError(f"gain 배열 {k} 의 채움·비활성 칸이 0 이 아니다.")
            new.append(a)
        extra = [k for k in arrays if k.startswith(prefix + ".") and k not in {f"{prefix}.{p.name}" for p in self.learn_parts}]
        if extra:
            raise IntegrityError(f"이 학습 범위에 없는 gain 배열이 저장 상태에 있다: {extra[:4]}")
        for p, a in zip(self.learn_parts, new):
            p.set_res(self.tt.f(a))
        for p in self.parts:
            if p not in self.learn_parts:
                p.set_res(self.tt.zeros((p.r, p.K)))

    def reset_gains(self) -> None:
        for p in self.parts:
            p.set_res(self.tt.zeros((p.r, p.K)))

    def gains_sha(self) -> str:
        h = hashlib.sha256()
        for p in self.learn_parts:
            h.update(np.ascontiguousarray(self.tt.to_np(p.res).astype(np.float32)).tobytes())
        return h.hexdigest()

    def frozen_sha(self) -> str:
        """고정되어야 하는 것: 모든 층의 q·threshold·w0·주소 + 학습 범위 밖 부품의 res (모두 0 이어야 한다)."""
        h = hashlib.sha256()
        lp = set(id(p) for p in self.learn_parts)
        for L in self.layers:
            h.update(L.key.encode())
            h.update(self.tt.to_np(L.q).tobytes())
            h.update(self.tt.to_np(L.thr).tobytes())
            for p in L.parts():
                h.update(self.tt.to_np(p.w0).tobytes())
                h.update(self.tt.to_np(p.idx).tobytes())
                if id(p) not in lp:
                    h.update(self.tt.to_np(p.res).tobytes())
        return h.hexdigest()

    def gain_values(self, layer: str) -> np.ndarray:
        """유효 간선의 γ = float32(1 + res) (float64 로)."""
        vals = [self.tt.to_np(p.gam).astype(np.float64)[p.valid_np] for p in self.by_key[layer].parts()]
        return np.concatenate(vals) if vals else np.zeros(0)

    @_nograd
    def gain_summary(self) -> dict[str, Any]:
        """학습 범위 층별 γ 요약 (장치에서 줄인 뒤 스칼라만 옮긴다)."""
        out: dict[str, Any] = {}
        for L in self.layers:
            if L.key not in self.learn:
                continue
            n = s = n_ch = n1 = n10 = nmin = nmax = 0
            gmin, gmax = math.inf, -math.inf
            for p in L.parts():
                if p.valid_t is None:
                    p.valid_t = self.tt.bool_(p.valid_np)
                g = p.gam[p.valid_t].double()
                if g.numel() == 0:
                    continue
                d = (g - 1.0).abs()
                st = torch.stack([g.sum(), (g != 1.0).sum(), (d >= 0.01).sum(), (d >= 0.10).sum(),
                                  (g <= self.lo_res + 1.0 + 1e-7).sum(), (g >= self.hi_res + 1.0 - 1e-7).sum(), g.min(), g.max()]).cpu().numpy()
                n += int(g.numel())
                s += float(st[0])
                n_ch += int(st[1])
                n1 += int(st[2])
                n10 += int(st[3])
                nmin += int(st[4])
                nmax += int(st[5])
                gmin, gmax = min(gmin, float(st[6])), max(gmax, float(st[7]))
            out[L.key] = {"n": n, "mean": s / n if n else None, "min": gmin if n else None, "max": gmax if n else None, "n_changed": n_ch,
                          "n_ge_1pct": n1, "n_ge_10pct": n10, "n_at_min": nmin, "n_at_max": nmax}
        return out

    def structure(self) -> list[dict[str, Any]]:
        return [{"layer": L.key, "learn": L.key in self.learn, "n": L.n, "n_src": L.n_src, "edges": L.n_edges, "valid_edges": L.n_valid_edges,
                 "ell_slots": L.F, "inactive_neurons": int(L.invalid_np.sum()),
                 "min_neurons": int((L.op_min_np & ~L.invalid_np).sum()) if L.B is not None else 0, "q_zero_neurons": int((L.q_np == 0).sum()),
                 "l6": L.l6 is not None, "transposed_backward": L.T is not None, "transposed_slots": (sum(int(i.numel()) for i, _w in L.T.parts) if L.T else 0)}
                for L in self.layers]

    def state_bytes(self) -> int:
        """장치에 올린 모델 상태의 대략 크기 (간선 칸마다 idx 8 + w0·res·γ·w·Δ 누적 4×5 바이트 + 전치 묶음)."""
        tot = 0
        for L in self.layers:
            tot += L.F * (8 + 4 * 5)
            if L.T is not None:
                tot += sum(int(i.numel()) * 12 for i, _w in L.T.parts)
        return tot


# ======================================================================
# 10 클래스 출력층 (float64, NumPy CPU — v12·v13 와 같다): z = W h + b, p = softmax(z), L = −log p_y, d_z = t − p
# ======================================================================
def onehot(y: np.ndarray, n: int | None = None) -> np.ndarray:
    n = len(y) if n is None else int(n)
    t = np.zeros((n, N_CLASSES), np.float64)
    t[np.arange(n), np.asarray(y, np.int64)] = 1.0
    return t


def head_forward(W: np.ndarray, b: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.errstate(invalid="ignore", over="ignore"):
        z = h @ W.T + b
    if not np.isfinite(z).all():
        raise NumericalError("출력층 logit 에 NaN/Inf 가 있다 (피질 특징 또는 W·b 가 비유한).")
    m = z.max(axis=1, keepdims=True)
    e = np.exp(z - m)
    se = e.sum(axis=1, keepdims=True)
    return z, e / se, (z - m) - np.log(se)


def head_route_trace(W: np.ndarray, h: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """출력층 → IT 교정 (v12): score = |W[k,i]·h_i|, P = score/Σ_i score (0 이면 0), d_h_i = Σ_k sign(W[k,i])·P_ki·d_z_k. 갱신 전 W."""
    v = W[None, :, :] * h[:, None, :]
    score = np.abs(v)
    S = score.sum(axis=2, keepdims=True)
    P = np.divide(score, S, out=np.zeros_like(score), where=S > 0)
    R = np.sign(W)[None, :, :] * P
    return (R * dz[:, :, None]).sum(axis=1)


class EvalAcc:
    """분할 평가 누적 (v12 와 같은 합산 순서: 배치 합을 float64 로 더한다)."""

    def __init__(self) -> None:
        self.n = self.correct = 0
        self.ce = 0.0
        self.conf = np.zeros((N_CLASSES, N_CLASSES), np.int64)

    def add(self, p: np.ndarray, logp: np.ndarray, y: np.ndarray) -> None:
        i = np.arange(len(y))
        pred = p.argmax(axis=1)
        self.n += len(y)
        self.correct += int((pred == y).sum())
        self.ce += float((-logp[i, y]).sum())
        np.add.at(self.conf, (y, pred), 1)

    def result(self) -> dict[str, Any]:
        n = max(1, self.n)
        return {"n": self.n, "accuracy": self.correct / n if self.n else None, "correct": self.correct, "ce": self.ce / n,
                "confusion": self.conf.tolist()}


def epoch_permutation_main(seed: int, epoch: int, n: int) -> np.ndarray:
    """주 학습 train 순서 (v12 와 같다): default_rng([seed, 1010, epoch(1부터), 11]). 세 조건이 같은 순열을 쓴다."""
    return np.random.default_rng([int(seed), 1010, int(epoch), 11]).permutation(int(n))


def better(acc: float | None, ce: float, best: dict[str, Any] | None, acc_key: str = "dev_accuracy", ce_key: str = "dev_ce") -> bool:
    """dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 쪽 (나중 것은 엄격히 좋아야 한다)."""
    if best is None:
        return True
    if acc is None:
        return False
    return acc > best[acc_key] or (acc == best[acc_key] and ce < best[ce_key])


# ======================================================================
# 입력 검증: baseline 4 파일 (또는 원래 v12 run 폴더) + 공식 MNIST. 맞지 않으면 차이를 보이고 멈춘다 (조용히 기본값으로 바꾸지 않는다).
#   test: 잠금 전에는 파일 존재·크기·ID 만 본다. 라벨 대조·순서 해시 (라벨 포함)·MNIST test 체크섬은 selection lock 뒤에.
# ======================================================================
def _relpath(src: int, idx: int) -> str:
    return f"mnist/{'train' if int(src) == 0 else 'test'}/{int(idx):05d}.png"


def _jn(o: Any) -> Any:
    return json.loads(dumps(o, indent=None))


class Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.fails: list[str] = []

    def __call__(self, cid: str, ok: Any, detail: str, required: bool = True) -> bool:
        self.items.append({"id": cid, "ok": bool(ok), "required": required, "detail": detail})
        if not ok and required:
            self.fails.append(f"[{cid}] {detail}")
        return bool(ok)

    def stop_if_failed(self, what: str = "입력 검증") -> None:
        if self.fails:
            raise InputError(f"{what} 실패 — 조용히 맞춰 읽지 않고 멈춘다:\n  " + "\n  ".join(self.fails))


def find_baseline(raw: Any) -> Path:
    p = clean_user_path(raw)
    if not p.is_dir():
        raise InputError(f"baseline 폴더가 없다: {p}")
    miss = [f for f in BASELINE_FILES if not (p / f).is_file()]
    if miss:
        raise InputError(f"baseline 폴더 {p} 에 {', '.join(miss)} 이 없다. 필요한 파일: {', '.join(BASELINE_FILES)} (v12 run 폴더 또는 전달 패키지의 baseline/).")
    return p.resolve()


def validate_inputs(bdir: Path, mn: MnistData, *, smoke: dict[str, Any] | None = None) -> dict[str, Any]:
    """baseline·MNIST train 검증. 반환 ctx: 모델·구조·동결 줄기·분할·검사 목록 (test 라벨은 담지 않는다)."""
    ck = Checks()
    t0 = time.perf_counter()
    files: dict[str, Any] = {}
    for f in BASELINE_FILES:
        p = bdir / f
        files[f] = {"bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
    cfg = read_json(bdir / "config.json")
    ck("config.format", cfg.get("format") == V12_RUN_FORMAT, f"형식 {cfg.get('format')!r} (기대 {V12_RUN_FORMAT})")
    ck("config.program", cfg.get("program") == V12_PROGRAM and cfg.get("version") == V12_VERSION, f"프로그램 {cfg.get('program')} {cfg.get('version')}")
    ck("config.source_sha256", cfg.get("program_sha256") == V12_SOURCE_SHA256, f"출처 소스 SHA256 {str(cfg.get('program_sha256'))[:16]}…")
    settings, model = cfg.get("settings") or {}, cfg.get("model") or {}
    seed = settings.get("seed")
    ck("config.seed", isinstance(seed, int), f"seed {seed!r}")
    ck("config.model_default", _jn(model) == _jn(V12_MODEL_DEFAULT), "모델 설정이 v12 기본 모델과 같다 (다르면 멈춘다: 확인된 기본 모델만 받는다)")
    ck.stop_if_failed("baseline 검증")
    seed = int(seed)
    say("  구조 재구성 (Retina/LGN 좌표 → V1 Gabor → V2 → V4 고정 기하 → IT) …")
    t1 = time.perf_counter()
    pre = RetinaLGN(model)
    specs, ranges = build_structure(model, pre)
    hashes = struct_hashes(specs)
    edges = count_valid_edges(specs)
    N = ranges["IT/L3"][1]
    say(f"    {fmt_s(time.perf_counter() - t1)} · 뉴런 {N:,} · 유효 간선 {sum(edges.values()):,}")
    stem_p = bdir / "frozen_stem.npz"
    st_arr, st_meta = load_npz(stem_p)
    st_meta = st_meta or {}
    ck("stem.format", st_meta.get("format") == V12_STEM_FORMAT and st_meta.get("version") == V12_VERSION, f"형식 {st_meta.get('format')!r}")
    ck("stem.seed", st_meta.get("seed") == seed, f"동결 줄기 seed {st_meta.get('seed')} / config {seed}")
    ck("stem.arrays", all(k in st_arr for k in ("q", "threshold", "W0", "b0")), f"배열 {sorted(st_arr)}")
    ck.stop_if_failed("baseline 검증")
    q, thr, W0, b0 = (st_arr[k] for k in ("q", "threshold", "W0", "b0"))
    ck("stem.N", st_meta.get("N") == N and q.shape == (N,) and thr.shape == (N,), f"N 기록 {st_meta.get('N')} · q {q.shape} · 재구성 {N}")
    ck("stem.dtype", q.dtype == np.float32 and thr.dtype == np.float32 and W0.dtype == np.float64 and b0.dtype == np.float64,
       f"q {q.dtype} · threshold {thr.dtype} · W0 {W0.dtype} · b0 {b0.dtype}")
    ck("stem.layer_ranges", _jn(st_meta.get("layer_ranges")) == _jn(ranges), "12 층 뉴런 번호 범위 (기록 = 재구성; 길이만 보고 매핑하지 않는다)")
    sh = st_meta.get("struct_hash") or {}
    for a in AREAS:
        ck(f"structure.hash.{a}", sh.get(a) == hashes[a], f"{a} 구조 해시 기록 {str(sh.get(a))[:16]}… / 재구성 {hashes[a][:16]}…"
           + (" — V4 곡선 연결의 기하 경계 비교 (정확히 0 근처) 는 운영체제·수학 라이브러리에 따라 달라질 수 있다 (NumPy 판을 바꿔도 같지 않을 수 있다). "
              "v12 를 실행한 PC 에서 실행한다 (구조를 조용히 맞추지 않는다)." if a == "V4" else ""))
    ck("stem.head_shape", W0.shape == (N_CLASSES, specs["IT/L3"].n) and b0.shape == (N_CLASSES,), f"W0 {W0.shape} · b0 {b0.shape}")
    ck("stem.finite", all(np.isfinite(a).all() for a in (q, thr, W0, b0)), "q·threshold·W0·b0 유한")
    ck.stop_if_failed("baseline 검증")
    v4it = [k for k in ALL_KEYS if k.split("/")[0] in ("V4", "IT")]
    ck("stem.v4it_q1_thr0", all(bool((q[ranges[k][0]:ranges[k][1]] == 1.0).all() and (thr[ranges[k][0]:ranges[k][1]] == 0.0).all()) for k in v4it),
       "V4·IT q = 1 · threshold = 0")
    v12k = [k for k in ALL_KEYS if k.split("/")[0] in ("V1", "V2")]
    q12 = np.concatenate([q[ranges[k][0]:ranges[k][1]] for k in v12k])
    ck("stem.v1v2_q_prepared", not bool((q12 == 1.0).all()) and float(q12.min()) >= 0.0,
       f"V1·V2 q 는 준비 학습 값 (모두 1 이 아님; 범위 {float(q12.min()):.4f}~{float(q12.max()):.4f}, q = 0 뉴런 {int((q12 == 0).sum()):,})")
    stem_rec = st_meta.get("stem") or {}
    ck("stem.v1v2_q_thr_sha", stem_rec.get("q_sha256") == sha256_array(*[q[ranges[k][0]:ranges[k][1]] for k in v12k])
       and stem_rec.get("thr_sha256") == sha256_array(*[thr[ranges[k][0]:ranges[k][1]] for k in v12k]), "동결 V1·V2 q·threshold 해시 (기록 = 배열)")
    ck("stem.record_struct", (stem_rec.get("struct_hash") or {}).get("V1") == hashes["V1"] and (stem_rec.get("struct_hash") or {}).get("V2") == hashes["V2"],
       "동결 줄기 기록의 V1·V2 구조 해시 = 재구성")
    ck.stop_if_failed("동결 줄기 (frozen_stem) 검증")
    # ---- split_ids.npz (test 라벨은 잠금 전에 쓰지 않는다)
    sp_arr, sp_meta = load_npz(bdir / "split_ids.npz")
    sp_meta = sp_meta or {}
    ck("split.seed", sp_meta.get("seed") == seed, f"분할 seed {sp_meta.get('seed')}")
    split: dict[str, dict[str, np.ndarray]] = {}
    ids_sha, keys_ = {}, {}
    for s in SPLITS:
        if not ck(f"split.{s}.arrays", all(f"{s}.{k}" in sp_arr for k in ("src", "idx", "y")), f"{s} src·idx·y"):
            continue
        a_src, a_idx = sp_arr[f"{s}.src"], sp_arr[f"{s}.idx"]
        ck(f"split.{s}.dtype", a_src.dtype == np.int8 and a_idx.dtype == np.int64 and len(a_src) == len(a_idx) == len(sp_arr[f"{s}.y"]),
           f"{s} dtype·길이")
        ck(f"split.{s}.source", bool((a_src == (1 if s == "test" else 0)).all()), f"{s} 출처 (train·dev = 공식 train, test = 공식 test)")
        lim = 60000 if s != "test" else 10000
        ck(f"split.{s}.idx_range", len(a_idx) > 0 and int(a_idx.min()) >= 0 and int(a_idx.max()) < lim, f"{s} 번호 범위 0~{lim - 1}")
        key = a_src.astype(np.int64) * 1_000_000 + a_idx
        ck(f"split.{s}.unique", len(np.unique(key)) == len(key), f"{s} 표본 ID 중복 없음 ({len(key):,})")
        keys_[s] = key
        ids_sha[s] = sha256_text("\n".join(sorted(_relpath(a, i) for a, i in zip(a_src.tolist(), a_idx.tolist()))))
        split[s] = {"src": a_src, "idx": a_idx}
        if s != "test":
            a_y = sp_arr[f"{s}.y"]
            split[s]["y"] = a_y
            ck(f"split.{s}.order_sha", (sp_meta.get("order_sha256") or {}).get(s) == sha256_array(a_src, a_idx, a_y), f"{s} 행 순서 해시 (기록 = 배열)")
    ck.stop_if_failed("분할 검증")
    for s1, s2 in (("train", "dev"), ("train", "test"), ("dev", "test")):
        inter = int(np.intersect1d(keys_[s1], keys_[s2]).size)
        ck(f"split.disjoint.{s1}_{s2}", inter == 0, f"{s1} ∩ {s2} = {inter}")
    ck("split.split_sha", sp_meta.get("split_sha256") == sha256_text(dumps({sp: ids_sha[sp] for sp in SPLITS}, indent=None)), "분할 해시 (ID 만)")
    test_y_from_split = np.asarray(sp_arr["test.y"]).copy()                      # 잠금 뒤 대조용으로만 보관 (평가·선택에 쓰지 않는다)
    # ---- cache_manifest.json (출처 기록; 본문은 없어도 된다)
    book = read_json(bdir / "cache_manifest.json")
    ck("manifest.format", book.get("format") == V12_CACHE_FORMAT, f"형식 {book.get('format')!r}")
    for s in SPLITS:
        ent = (book.get("files") or {}).get(f"cache_{s}") or {}
        key = ent.get("key") or {}
        if not ck(f"manifest.{s}.entry", bool(ent) and ent.get("key_sha256") == sha256_text(dumps(key, indent=None)), f"cache_{s} 기록·키 해시"):
            continue
        ck(f"manifest.{s}.fields", key.get("split") == s and key.get("n") == len(split[s]["idx"]) and key.get("dim") == specs["V2/L3"].n
           and key.get("dtype") == "float32" and "V2/L3" in str(key.get("boundary")), f"cache_{s} 키 (분할·행·차원·경계)")
        ck(f"manifest.{s}.ids", key.get("ids_sha256") == ids_sha[s], f"cache_{s} 표본 ID 해시 = split_ids")
        if s != "test":
            ck(f"manifest.{s}.order", key.get("order_sha256") == sha256_array(split[s]["src"], split[s]["idx"], split[s]["y"]), f"cache_{s} 행 순서")
        ck(f"manifest.{s}.stem", _jn(key.get("stem")) == _jn(stem_rec), f"cache_{s} 동결 V1·V2 기록 = frozen_stem")
        ck(f"manifest.{s}.l6", _jn(key.get("l6")) == _jn(model.get("l6")), f"cache_{s} L6 설정 = config")
        prep = key.get("preprocessing") or {}
        ck(f"manifest.{s}.preprocessing", _jn({k: prep.get(k) for k in ("image_size", "transparent_background", "retina", "logpolar")})
           == _jn({k: model.get(k) for k in ("image_size", "transparent_background", "retina", "logpolar")})
           and prep.get("color_channels") == model["areas"]["V1"]["color_channels"], f"cache_{s} 전처리 = config")
    ck.stop_if_failed("baseline 출처 검증")
    # ---- MNIST train (체크섬·IDX 머리·모양·라벨) 과 train/dev 라벨 대조
    say("  MNIST train 확인 (MD5·IDX·라벨) …")
    mrec = mn.load_train()
    for s in ("train", "dev"):
        ok = bool((mn.labels[0][split[s]["idx"]] == split[s]["y"]).all())
        ck(f"mnist.{s}.labels", ok, f"{s} 라벨 = 공식 MNIST train 라벨 ({len(split[s]['idx']):,} 개)")
    tmeta = mn.test_metadata()
    ck("mnist.test.present", all(v["exists"] for v in tmeta.values()), "MNIST test 파일 존재 (본문은 잠금 뒤에 확인)", required=False)
    ck.stop_if_failed("MNIST 검증")
    # ---- 빠른 검사 부분집합 (클래스 균형, 같은 표본 ID)
    rows = {s: np.arange(len(split[s]["idx"]), dtype=np.int64) for s in ("train", "dev")}
    if smoke:
        for k, s in enumerate(("train", "dev")):
            y = split[s]["y"]
            rng = np.random.default_rng([seed, int(SETTINGS["smoke"]["rng_tag"]), k])
            want = min(int(smoke[s]), len(y))
            per = want // N_CLASSES
            pick = [np.sort(rng.permutation(np.flatnonzero(y == c))[:per]) for c in range(N_CLASSES)]
            sel = np.sort(np.concatenate(pick))
            rest = np.setdiff1d(np.arange(len(y)), sel)
            if len(sel) < want:
                sel = np.sort(np.concatenate([sel, rng.permutation(rest)[:want - len(sel)]]))
            rows[s] = sel.astype(np.int64)
    edges_c = {c: int(sum(edges[k] for k in COND_LEARN[c])) for c in CONDS}
    say(f"  입력 검증 통과 ({fmt_s(time.perf_counter() - t0)}): 필수 {sum(1 for c in ck.items if c['required'])} 개 · 참고 "
        f"{sum(1 for c in ck.items if not c['required'])} 개 · 유효 gain A/B/C = {edges_c[CONDS[0]]:,} / {edges_c[CONDS[1]]:,} / {edges_c[CONDS[2]]:,}")
    v12c = {}
    for s in ("train", "dev"):
        p = bdir / f"cache_{s}.npy"
        ent = (book.get("files") or {}).get(f"cache_{s}") or {}
        if p.is_file():
            v12c[s] = {"path": str(p), "bytes": int(p.stat().st_size), "expect_bytes": ent.get("bytes"), "sha256": ent.get("sha256")}
    input_id = sha256_text(dumps({f: files[f]["sha256"] for f in BASELINE_FILES} | {"mnist_train": {k: v["md5"] for k, v in mrec.items()},
                                  "smoke_rows": {s: sha256_array(r) for s, r in rows.items()} if smoke else None}, indent=None))
    return {"cfg": cfg, "model": model, "seed": seed, "pre": pre, "specs": specs, "ranges": ranges, "hashes": hashes, "edges": edges,
            "edges_cond": edges_c, "N": N, "q": q, "thr": thr, "W0": W0, "b0": b0, "stem_meta": st_meta, "stem_rec": stem_rec, "split": split,
            "rows": rows, "test_y_split": test_y_from_split, "split_meta": sp_meta, "book": book, "files": files, "mnist": mrec,
            "mnist_test_meta": tmeta, "checks": ck.items, "input_id": input_id, "v12_caches": v12c, "smoke": smoke}


def baseline_test_checks(ctx: dict[str, Any], mn: MnistData) -> dict[str, Any]:
    """selection lock 뒤: MNIST test 체크섬·IDX·라벨, split test 라벨·순서 해시, cache_manifest test 키의 순서 해시."""
    ck = Checks()
    rec = mn.load_test()
    sp = ctx["split"]["test"]
    y = ctx["test_y_split"]
    ck("test.labels_range", int(y.min()) >= 0 and int(y.max()) < N_CLASSES, "split test 라벨 범위")
    ck("test.labels_match", bool((mn.labels[1][sp["idx"]] == y).all()), "split test 라벨 = 공식 MNIST test 라벨")
    osha = sha256_array(sp["src"], sp["idx"], y)
    ck("test.order_sha", (ctx["split_meta"].get("order_sha256") or {}).get("test") == osha, "split test 행 순서 해시 (라벨 포함)")
    key = (((ctx["book"].get("files") or {}).get("cache_test") or {}).get("key") or {})
    if key:
        ck("test.manifest_order", key.get("order_sha256") == osha, "cache_manifest test 키의 행 순서 해시")
    ck.stop_if_failed("test 검증 (잠금 뒤)")
    return {"mnist_test": rec, "checks": ck.items}


# ======================================================================
# 공통 고정 경계 캐시: LGN [4096] · 고정 V1/L3 [6144] · 고정 V2/L3 [6912] (gain = 1, q·threshold·L6 포함 최종 전송값)
#   한 번의 순방향으로 세 경계를 함께 쓴다 (학습과 같은 배치 크기 — B·C 학습의 순방향과 같은 모양의 연산).
#   A 는 V2/L3, B 는 V1/L3, C 는 LGN 만 학습 입력으로 쓴다. 학습으로 바뀌는 층의 초기 캐시는 읽지 않는다 (cache_allowed).
# ======================================================================
CACHE_TAG = {"LGN": "lgn", "V1/L3": "v1l3", "V2/L3": "v2l3"}


def cache_allowed(cache_key: str, cond: str) -> bool:
    """그 경계를 만드는 층 가운데 이 조건이 학습하는 층이 있으면 그 캐시는 '초기 상태' 일 뿐이라 학습 입력으로 쓸 수 없다."""
    if cache_key == "LGN":
        return True
    upto = ALL_KEYS[:ALL_KEYS.index(cache_key) + 1]
    return not (set(upto) & set(COND_LEARN[cond]))


class CommonCache:
    FORMAT = "cortex_v14/common_cache/1"

    def __init__(self, run: Any):
        self.run = run
        self.dir = run.dir / "cache"
        self.man_path = self.dir / "cache_manifest_v14.json"
        self._verified: set[str] = set()

    def file(self, key: str, split: str) -> Path:
        return self.dir / f"{CACHE_TAG[key]}_{split}.npy"

    def dims(self) -> dict[str, int]:
        sp = self.run.ctx["specs"]
        return {"LGN": int(sp["V1/L4"].n_src), "V1/L3": int(sp["V1/L3"].n), "V2/L3": int(sp["V2/L3"].n)}

    def key(self, split: str) -> dict[str, Any]:
        run, c = self.run, self.run.ctx
        rows = run.split_rows(split)
        sp = c["split"][split]
        ks12 = {a: [k for k in ALL_KEYS if k.startswith(a)] for a in ("V1", "V2")}
        q, thr, rg = c["q"], c["thr"], c["ranges"]
        return {"format": self.FORMAT, "split": split, "rows": int(len(rows)), "ids_order_sha256": sha256_array(sp["src"][rows], sp["idx"][rows]),
                "preprocessing": _jn({k: c["model"][k] for k in ("image_size", "transparent_background", "retina", "logpolar")}),
                "struct_hash": {a: c["hashes"][a] for a in ("V1", "V2")},
                "stem_q_thr_sha256": {a: sha256_array(*[q[rg[k][0]:rg[k][1]] for k in ks12[a]], *[thr[rg[k][0]:rg[k][1]] for k in ks12[a]])
                                      for a in ("V1", "V2")},
                "l6": _jn(c["model"]["l6"]), "boundaries": {k: ("Retina/LGN 출력" if k == "LGN" else f"{k} (gain = 1 고정 줄기, q·threshold·L6 포함)")
                                                         for k in CACHE_KEYS},
                "dims": self.dims(), "dtype": "float32", "batch": int(run.S["batch_size"]), "backend": run.backend, "numeric_impl": NUMERIC_IMPL,
                "program_sha256": run.cfg["program_sha256"]}

    def _man(self) -> dict[str, Any]:
        return read_json(self.man_path) if self.man_path.is_file() else {"format": self.FORMAT, "splits": {}}

    def bytes_needed(self, split: str) -> int:
        return int(len(self.run.split_rows(split))) * sum(self.dims().values()) * 4

    def build(self, split: str) -> dict[str, Any]:
        """세 경계 캐시를 함께 만든다 (조각마다 쓰고 완료 행 수를 기록 → 중단 뒤 이어서)."""
        run = self.run
        if split == "test" and not run.test_unlocked():
            raise IntegrityError("test 캐시는 selection lock 뒤에만 만든다.")
        man = self._man()
        key = self.key(split)
        ksha = sha256_text(dumps(key, indent=None))
        ent = (man["splits"] or {}).get(split)
        if ent and ent.get("key_sha256") == ksha and ent.get("complete"):
            return ent
        ensure_dir(self.dir)
        rows = run.split_rows(split)
        n = len(rows)
        dims = self.dims()
        if not ent or ent.get("key_sha256") != ksha:
            if ent:
                say(f"  {split} 공통 캐시 키가 달라 처음부터 다시 만든다.")
            need = self.bytes_needed(split)
            free = shutil.disk_usage(self.dir).free
            if need > free * 0.98:
                raise V14Error(f"디스크 여유 {fmt_bytes(free)} 가 {split} 공통 캐시 {fmt_bytes(need)} 보다 작다.")
            ent = {"key": key, "key_sha256": ksha, "rows": n, "rows_done": 0, "complete": False, "created_utc": utc_now(), "files": {}}
            man["splits"][split] = ent
            write_json(self.man_path, man)
        done = int(ent["rows_done"])
        mode = "r+" if done > 0 else "w+"
        mms = {k: np.lib.format.open_memmap(self.file(k, split), mode=mode, dtype=np.float32, shape=(n, dims[k])) for k in CACHE_KEYS}
        eng = run.stem_engine()
        pre: RetinaLGN = run.ctx["pre"]
        mn: MnistData = run.mnist
        src_code = 1 if split == "test" else 0
        sp = run.ctx["split"][split]
        B = int(run.S["batch_size"])
        say(f"  공통 캐시 {split}: {n:,} 행 × (LGN {dims['LGN']} + V1/L3 {dims['V1/L3']} + V2/L3 {dims['V2/L3']}) float32 "
            f"({fmt_bytes(self.bytes_needed(split))})" + (f" — {done:,} 행 다음부터" if done else ""))
        t0, t_last, done0 = time.perf_counter(), time.perf_counter(), done
        t_lgn = t_fw = 0.0
        try:
            for a0 in range(0, n, B):
                a1 = min(n, a0 + B)
                if a1 <= done:
                    continue
                if run.stop.requested:
                    raise Interrupted(f"{split} 공통 캐시 {done:,}/{n:,} 행에서 멈춤")
                ta = time.perf_counter()
                lgn = np.stack([pre.vector(mn.image(src_code, int(sp["idx"][r]))) for r in rows[a0:a1]]).astype(np.float32)
                tb = time.perf_counter()
                with torch.no_grad():
                    rec = eng.forward(eng.tt.f(lgn), record="outs")
                v1 = eng.tt.to_np(rec["layers"]["V1/L3"]["out"])
                v2 = eng.tt.to_np(rec["layers"]["V2/L3"]["out"])
                t_lgn += tb - ta
                t_fw += time.perf_counter() - tb
                if not (np.isfinite(lgn).all() and np.isfinite(v1).all() and np.isfinite(v2).all()):
                    raise NumericalError(f"{split} 공통 캐시 행 {a0}~{a1} 에 NaN/Inf")
                with run.stop.critical():
                    mms["LGN"][a0:a1], mms["V1/L3"][a0:a1], mms["V2/L3"][a0:a1] = lgn, v1, v2
                    done = a1
                now = time.perf_counter()
                if now - t_last >= 20.0 or a1 == n:
                    self._checkpoint(mms, man, ent, done)
                    rate = (now - t0) / max(1, done - done0)
                    say(f"    {split}: {done:,}/{n:,} 행 · 경과 {fmt_s(now - t0)} (LGN {fmt_s(t_lgn)} · V1·V2 순방향 {fmt_s(t_fw)}) · 남은 예상 {fmt_s(rate * (n - done))}")
                    t_last = now
        finally:
            self._checkpoint(mms, man, ent, done)
            del mms
            gc.collect()
            run.add_time("cache_s", time.perf_counter() - t0)
        with run.stop.critical():
            for k in CACHE_KEYS:
                p = self.file(k, split)
                ent["files"][k] = {"file": p.name, "sha256": sha256_file(p), "bytes": int(p.stat().st_size), "dim": dims[k]}
                self._verified.add(p.name)
            ent.update(complete=True, completed_utc=utc_now(), time_s={"lgn": round(t_lgn, 2), "forward": round(t_fw, 2)})
            write_json(self.man_path, man)
        return ent

    def _checkpoint(self, mms: dict[str, Any], man: dict[str, Any], ent: dict[str, Any], done: int) -> None:
        for m in mms.values():
            m.flush()
        with self.run.stop.critical():
            ent["rows_done"] = int(done)
            write_json(self.man_path, man)

    def open(self, cache_key: str, split: str, cond: str | None = None) -> np.ndarray:
        if cond is not None and not cache_allowed(cache_key, cond):
            raise IntegrityError(f"{cond} 는 {cache_key} 를 만드는 층을 학습하므로 그 초기 캐시를 학습 입력으로 읽지 않는다.")
        if split == "test" and not self.run.test_unlocked():
            raise IntegrityError("test 캐시는 selection lock 뒤에만 읽는다.")
        man = self._man()
        ent = (man.get("splits") or {}).get(split) or {}
        ksha = sha256_text(dumps(self.key(split), indent=None))
        p = self.file(cache_key, split)
        fe = (ent.get("files") or {}).get(cache_key) or {}
        if not ent.get("complete") or ent.get("key_sha256") != ksha or not p.is_file():
            raise IntegrityError(f"{split} 공통 캐시 ({cache_key}) 가 완성되지 않았거나 키 (출처·구조·전처리·장치) 가 다르다.")
        if p.stat().st_size != fe.get("bytes"):
            raise IntegrityError(f"{p.name}: 파일 크기가 기록과 다르다.")
        if p.name not in self._verified:
            if sha256_file(p) != fe.get("sha256"):
                raise IntegrityError(f"{p.name}: SHA256 이 기록과 다르다 (바뀐 캐시).")
            self._verified.add(p.name)
        mm = np.load(p, mmap_mode="r")
        if mm.shape != (int(ent["rows"]), int(fe["dim"])) or mm.dtype != np.float32:
            raise IntegrityError(f"{p.name}: 모양·형이 기록과 다르다.")
        return mm


def compare_v12_cache(run: Any) -> dict[str, Any]:
    """baseline 이 원래 v12 run 폴더라서 V2 캐시 본문이 있으면: 출처·본문 해시·행 순서를 확인한 뒤 v14 가 새로 만든 V2/L3 와 행마다 대조한다.
    v14 는 이 캐시를 학습 입력으로 재사용하지 않는다 (A·B·C 가 같은 연산으로 만든 입력을 쓰게 하기 위해) — 대조 결과만 기록한다."""
    c = run.ctx
    out: dict[str, Any] = {"available": bool(c["v12_caches"]), "reused_as_input": False,
                           "policy_ko": "v12 V2 캐시는 대조에만 쓴다 (세 조건의 공통 입력은 v14 가 같은 연산·배치로 새로 만든다)."}
    if not c["v12_caches"]:
        out["note_ko"] = "baseline 폴더에 v12 캐시 본문이 없다 → 대조하지 않음 (새로 만든 캐시만 쓴다)."
        return out
    tol = float(run.S["tolerance"]["v12_cache_rel"])
    cc = CommonCache(run)
    for s, info in c["v12_caches"].items():
        r: dict[str, Any] = {"path": info["path"]}
        p = Path(info["path"])
        if info["bytes"] != info["expect_bytes"]:
            r["status"] = "크기 불일치 → 대조하지 않음"
            out[s] = r
            continue
        t0 = time.perf_counter()
        sha = sha256_file(p)
        r["body_sha_ok"] = sha == info["sha256"]
        if not r["body_sha_ok"]:
            r["status"] = "본문 SHA256 불일치 → 대조하지 않음"
            out[s] = r
            continue
        old = np.load(p, mmap_mode="r")
        new = cc.open("V2/L3", s)
        rows = run.split_rows(s)
        if old.shape != (len(c["split"][s]["idx"]), new.shape[1]):
            r["status"] = f"모양 {old.shape} 불일치 → 대조하지 않음"
            out[s] = r
            continue
        mx = mxv = 0.0
        for a0 in range(0, len(rows), 2048):
            o = np.asarray(old[rows[a0:a0 + 2048]], np.float64)
            nw = np.asarray(new[a0:a0 + 2048], np.float64)
            mx = max(mx, float(np.abs(o - nw).max()))
            mxv = max(mxv, float(np.abs(o).max()))
        r.update(rows_compared=int(len(rows)), max_abs_diff=mx, max_abs_value=mxv, rel=mx / max(1.0, mxv), bitwise=mx == 0.0,
                 tolerance_rel=tol, time_s=round(time.perf_counter() - t0, 2))
        r["status"] = "비트 일치" if mx == 0.0 else ("허용오차 안 (장치·합산 순서 차이)" if mx <= tol * max(1.0, mxv) else "허용오차 밖")
        out[s] = r
        if r["status"] == "허용오차 밖":
            raise IntegrityError(f"v14 가 만든 V2/L3 ({s}) 가 baseline 의 v12 V2 캐시와 다르다 (최대 차 {mx:.3e}, 값 크기 {mxv:.3e}). "
                                 "전처리·동결 줄기·MNIST 가 같은지 확인한다 (다르면 이 비교가 baseline 의 준비된 V1·V2 를 대표하지 않는다).")
    return out


# ======================================================================
# 조건 학습 (A / B / C). 갱신 함수는 하나 (raw TRACE) — 조건 차이는 학습 범위 마스크와 그에 맞는 입력 경계뿐이다.
#   같은 공통 초기 snapshot · 같은 epoch 순열 · 같은 미니배치 · 같은 η · 가산 갱신. head 와 gain 갱신안은 같은 갱신 전 snapshot 으로 계산해 함께 적용.
#   last.npz = 학습용 마지막 상태 (W·b·gain + 상태 JSON, 원자적), best.npz = dev 선택 상태 (따로, 해시 확인 뒤 사용).
# ======================================================================
def chunk_rows(n: int, size: int) -> list[tuple[int, int]]:
    size = max(1, int(size))
    return [(a, min(int(n), a + size)) for a in range(0, int(n), size)]


def params_sha(W: np.ndarray, b: np.ndarray, gains_sha: str) -> str:
    """v12·v13 와 같은 식: sha256_text(sha256_array(W, b) + gains_sha)."""
    return sha256_text(sha256_array(np.asarray(W, np.float64), np.asarray(b, np.float64)) + gains_sha)


def eval_rows(eng: Engine, mm: np.ndarray, y: np.ndarray, W: np.ndarray, b: np.ndarray, B: int, stop: StopFlag | None = None, label: str = "",
              feat_out: np.ndarray | None = None) -> dict[str, Any]:
    """고정 상태 평가 (학습과 같은 배치 크기). feat_out 이 주어지면 IT/L3 출력 (h) 을 그 행에 쓴다 (판독기 특징)."""
    acc = EvalAcc()
    with torch.no_grad():
        for a0 in range(0, len(y), B):
            if stop is not None and stop.requested:
                raise Interrupted(f"{label} 평가 도중 멈춤 (이 평가는 버리고 이어 갈 때 다시 한다)")
            h32 = eng.tt.to_np(eng.forward(eng.tt.f(mm[a0:a0 + B]))["h"])
            if feat_out is not None:
                feat_out[a0:a0 + B] = h32
            _z, p, logp = head_forward(W, b, h32.astype(np.float64))
            acc.add(p, logp, y[a0:a0 + B])
    return acc.result()


class ConditionTrainer:
    FORMAT = "cortex_v14/cond_last/1"

    def __init__(self, run: Any, cond: str):
        if cond not in CONDS:
            raise V14Error(f"알 수 없는 조건 {cond}")
        self.run, self.cond = run, cond
        self.dir = run.dir / COND_DIR[cond]
        S = run.S
        self.B, self.E = int(S["batch_size"]), int(S["epochs"])
        self.eta_h, self.eta_e = float(S["eta_head"]), float(S["eta_edge"])
        self.eng: Engine = run.cond_engine(cond)
        self.st: dict[str, Any] = {}
        self.W = self.b = None
        self.valid_count = {L.key: L.n_valid_edges for L in self.eng.layers}

    # ---------------------------------------------------------------- 상태
    def _init_state(self) -> None:
        init = self.run.initial_params()
        self.eng.reset_gains()
        self.W, self.b = init["W"].copy(), init["b"].copy()
        sha = self.params_sha()
        self.st = {"format": self.FORMAT, "cond": self.cond, "epoch": -1, "next_batch": 0, "acc": {}, "upd": {}, "best": None, "history": [],
                   "seq": 0, "start_params_sha256": sha, "initial_snapshot_sha256": init["snapshot_sha256"],
                   "start_head_sha256": sha256_array(self.W, self.b), "start_gains_all_zero": True, "time": {}, "perm_sha256_by_epoch": {},
                   "samples_seen": 0, "frozen_sha_start": self.eng.frozen_sha(), "events": []}

    def _load(self) -> None:
        p = self.dir / "last.npz"
        if not p.is_file():
            self._init_state()
            return
        arrays, meta = load_npz(p)
        if not meta or meta.get("format") != self.FORMAT or meta.get("cond") != self.cond:
            raise IntegrityError(f"{p} 는 이 조건의 학습 상태가 아니다.")
        self.eng.load_gain_arrays(arrays, "g")
        self.W, self.b = np.asarray(arrays["W"], np.float64).copy(), np.asarray(arrays["b"], np.float64).copy()
        if self.params_sha() != meta.get("params_sha256"):
            raise IntegrityError(f"{p} 의 W·b·gain 해시가 상태 기록과 다르다 (손상된 저장).")
        if self.eng.frozen_sha() != meta.get("frozen_sha_start"):
            raise IntegrityError(f"{p}: 고정 파라미터 (q·threshold·w0·주소) 해시가 시작 때와 다르다.")
        self.st = meta

    def params_sha(self, W: np.ndarray | None = None, b: np.ndarray | None = None) -> str:
        return params_sha(self.W if W is None else W, self.b if b is None else b, self.eng.gains_sha())

    def save(self, best_arrays: dict[str, np.ndarray] | None = None) -> None:
        """best (새 best 일 때만, 먼저) → last 순서로 원자적 저장. best 는 last 에 넣지 않는다 (C 의 큰 gain 배열을 두 번 쓰지 않는다)."""
        run = self.run
        with run.stop.critical():
            t0 = time.perf_counter()
            st = self.st
            st["seq"] = int(st.get("seq", 0)) + 1
            st["utc"] = utc_now()
            st["params_sha256"] = self.params_sha()
            if best_arrays is not None:
                save_npz(self.dir / "best.npz", best_arrays, {"format": "cortex_v14/cond_best/1", "cond": self.cond, "best": st["best"]},
                         compress=False)
                write_json(self.dir / "best_state.json", {"format": "cortex_v14/cond_best/1", "cond": self.cond, "best": st["best"],
                                                         "note_ko": "dev 정확도 최대 → 동률이면 CE 최소 → 이른 epoch (epoch 0 포함)."})
            save_npz(self.dir / "last.npz", {"W": self.W, "b": self.b, **self.eng.gain_arrays("g")}, st, compress=False)
            write_json(self.dir / "last_state.json", {k: v for k, v in st.items() if k != "history"} | {"n_history": len(st.get("history", []))})
            write_json(self.dir / "history.json", {"format": "cortex_v14/cond_history/1", "cond": self.cond, "seq": st["seq"],
                                                   "params_sha256": st["params_sha256"], "history": st.get("history", [])})
            run.add_time(f"{COND_SHORT[self.cond]}_save_s", time.perf_counter() - t0)

    # ---------------------------------------------------------------- 한 배치 (갱신 전 snapshot 으로 head·gain 후보 → 함께 적용)
    def step(self, x0: Any, y: np.ndarray) -> tuple[list[tuple[Part, Any]], np.ndarray, np.ndarray, float, int, np.ndarray]:
        eng, W, b = self.eng, self.W, self.b
        n = len(y)
        with torch.no_grad():
            rec = eng.forward(x0, record="trace")
        h = eng.tt.to_np(rec["h"]).astype(np.float64)
        _z, p, logp = head_forward(W, b, h)
        dz = onehot(y, n) - p
        dW = self.eta_h * (dz.T @ h) / n
        db = self.eta_h * dz.mean(axis=0)
        d_h = head_route_trace(W, h, dz)                                       # 갱신 전 W 로 배분
        try:
            eng.route_back(rec, eng.tt.f(d_h))
        except BaseException:
            eng.clear_grads()
            raise
        deltas = eng.trace_deltas(self.eta_e, n)
        todo = eng.propose(deltas)
        Wn, bn = W + dW, b + db
        if not (np.isfinite(Wn).all() and np.isfinite(bn).all()):
            raise NumericalError("출력층 W·b 갱신 후보에 NaN/Inf 가 있다 (이 배치를 적용하지 않는다).")
        ce = -logp[np.arange(n), y]
        return todo, Wn, bn, float(ce.sum()), int((p.argmax(axis=1) == y).sum()), np.asarray([np.linalg.norm(dW), np.linalg.norm(db)])

    def _upd_record(self, todo: Sequence[tuple[Part, Any]], dwb: np.ndarray) -> None:
        """실제 적용된 갱신 (투영·float32 반올림 뒤 res_new − res) 의 층별 제곱합·비영 개수 (장치에서 줄여 스칼라만)."""
        with torch.no_grad():
            st = torch.stack([torch.stack([((new - p.res).double() ** 2).sum(), (new != p.res).sum().double()]) for p, new in todo]).cpu().numpy() \
                if todo else np.zeros((0, 2))
        u = self.st.setdefault("upd", {})
        u["n"] = int(u.get("n", 0)) + 1
        by = u.setdefault("by_layer", {})
        for (p, _new), (sq, nz) in zip(todo, st.tolist()):
            o = by.setdefault(p.layer, {"sq": 0.0, "nz": 0.0})
            o["sq"] += float(sq)
            o["nz"] += float(nz)
        u["W_l2_sum"] = float(u.get("W_l2_sum", 0.0)) + float(dwb[0])
        u["b_l2_sum"] = float(u.get("b_l2_sum", 0.0)) + float(dwb[1])

    # ---------------------------------------------------------------- epoch 끝
    def _epoch_end(self, e: int, dev: dict[str, Any], dev_s: float, train_s: float, sampled: dict[str, Any] | None) -> tuple[dict[str, Any], bool]:
        st = self.st
        a, u = st.get("acc") or {}, st.get("upd") or {}
        new_best = better(dev["accuracy"], dev["ce"], st.get("best"))
        gsum = self.eng.gain_summary()
        if new_best:
            st["best"] = {"epoch": e, "dev_accuracy": dev["accuracy"], "dev_ce": dev["ce"], "dev_confusion": dev["confusion"],
                          "params_sha256": self.params_sha(), "gains_sha256": self.eng.gains_sha(), "utc": utc_now()}
        n_ = max(1, int(a.get("n", 0)))
        nb = max(1, int(u.get("n", 0)))
        t = st.setdefault("time", {})
        t["train_s"] = float(t.get("train_s", 0.0)) + train_s
        t["dev_s"] = float(t.get("dev_s", 0.0)) + dev_s
        row: dict[str, Any] = {"cond": self.cond, "epoch": e, "train_ce_running": (float(a.get("ce_sum", 0.0)) / n_) if a.get("n") else None,
                               "train_accuracy_running": (int(a.get("correct", 0)) / n_) if a.get("n") else None, "train_n": int(a.get("n", 0)),
                               "dev_accuracy": dev["accuracy"], "dev_ce": dev["ce"], "new_best": bool(new_best), "best_epoch": st["best"]["epoch"],
                               "best_dev_accuracy_so_far": st["best"]["dev_accuracy"], "perm_sha256": st.get("perm_sha256_by_epoch", {}).get(str(e)),
                               "upd_W_l2_mean": (float(u.get("W_l2_sum", 0.0)) / nb) if u.get("n") else None,
                               "epoch_train_s": round(train_s, 3), "epoch_dev_s": round(dev_s, 3), "cum_train_s": round(t["train_s"], 3),
                               "cum_dev_s": round(t["dev_s"], 3), "samples_per_s": (int(a.get("n", 0)) / train_s) if train_s > 0 and a.get("n") else None,
                               "batch_s_mean": (train_s / nb) if u.get("n") else None, "utc": utc_now(), "gain_by_layer": gsum, "upd_by_layer": {},
                               "sampled": sampled}
        for k, o in (u.get("by_layer") or {}).items():
            nv = max(1, self.valid_count.get(k, 1))
            row["upd_by_layer"][k] = {"applied_rms": math.sqrt(o["sq"] / (nb * nv)), "applied_nonzero_frac": o["nz"] / (nb * nv)}
        for k in ("gain_changed", "n_ge_1pct", "n_ge_10pct", "n_at_min", "n_at_max"):
            row[k if k.startswith("gain") else f"gain_{k[2:]}"] = int(sum(v[k if k != "gain_changed" else "n_changed"] for v in gsum.values()))
        st["history"].append(row)
        st["epoch"], st["next_batch"], st["acc"], st["upd"] = e, 0, {}, {}
        return row, new_best

    def _sampled(self, batches: list[np.ndarray], mm: np.ndarray, y_all: np.ndarray) -> dict[str, Any]:
        """epoch 끝 상태에서 고정된 소수 train 배치로 층별 통계 (적용하지 않음). 결과에 sampled 표시. 시간은 학습·dev 시간과 따로 기록."""
        t0 = time.perf_counter()
        out = state_diagnostics(self.eng, self.W, self.b, [(mm[ix], y_all[ix]) for ix in batches], float(self.eta_e), kind="sampled")
        out["time_s"] = round(time.perf_counter() - t0, 3)
        self.run.add_time(f"{COND_SHORT[self.cond]}_sampled_diag_s", time.perf_counter() - t0)
        return out

    # ---------------------------------------------------------------- 실행
    def execute(self) -> dict[str, Any]:
        run, eng = self.run, self.eng
        ensure_dir(self.dir)
        self._load()
        st = self.st
        inp = COND_INPUT[self.cond]
        mm_tr, y_tr = run.input_rows(self.cond, "train")
        mm_dv, y_dv = run.input_rows(self.cond, "dev")
        n = len(y_tr)
        nb = int(math.ceil(n / self.B))
        smp = run.sampled_batches()
        cuda_mem_reset(eng.tt.dev)
        es = eng.structure()
        say(f"\n[train] {self.cond} ({COND_SHORT[self.cond]}: {COND_AREAS_KO[self.cond]} 학습, 입력 {inp} 캐시): {self.E} epoch × {nb:,} 배치 (배치 {self.B}) · "
            f"유효 gain {sum(x['valid_edges'] for x in es if x['learn']):,} · head 1,470 · 장치 {eng.tt.dev} · 모델 상태 약 {fmt_bytes(eng.state_bytes())}"
            + ("" if int(st["epoch"]) < 0 else f" — epoch {int(st['epoch']) + 1} 배치 {int(st['next_batch']) + 1} 부터 이어 간다"))
        if int(st["epoch"]) < 0:
            t0 = time.perf_counter()
            dev = eval_rows(eng, mm_dv, y_dv, self.W, self.b, self.B, run.stop, f"{self.cond} epoch 0 dev")
            sync(eng.tt.dev)
            dev_s = time.perf_counter() - t0
            sampled = self._sampled(smp, mm_tr, y_tr)
            row, nbst = self._epoch_end(0, dev, dev_s, 0.0, sampled)
            self.save(self._best_arrays() if nbst else None)
            write_epochs_csv(run)
            say(f"  [{COND_SHORT[self.cond]} epoch 0/{self.E}] (학습 전) dev {fmt_pct(row['dev_accuracy'])} · CE {row['dev_ce']:.4f}")
        S = run.S["save"]
        every, min_s, prog = int(S["every_batches"]), float(S["min_seconds"]), int(S["progress_every_batches"])
        prog_s = float(S.get("progress_min_seconds", 60.0))
        t_save = t_prog = time.perf_counter()
        t_cond0 = time.perf_counter()
        b_measured = 0
        while int(st["epoch"]) < self.E:
            e = int(st["epoch"]) + 1
            perm = epoch_permutation_main(run.seed, e, n)
            st.setdefault("perm_sha256_by_epoch", {})[str(e)] = sha256_array(perm)
            t_ep = time.perf_counter()
            b0 = int(st["next_batch"])
            for bi in range(b0, nb):
                idx = perm[bi * self.B:(bi + 1) * self.B]
                y = y_tr[idx]
                try:
                    todo, Wn, bn, ce_sum, correct, dwb = self.step(eng.tt.f(mm_tr[idx]), y)
                except NumericalError as exc:
                    st.setdefault("events", []).append({"utc": utc_now(), "numerical_error": str(exc), "epoch": e, "batch": bi + 1})
                    self.save()                                                 # 직전 일관된 상태 (이 배치는 적용하지 않았다) 와 오류 위치를 저장
                    raise NumericalError(f"{self.cond} epoch {e} 배치 {bi + 1}: {exc} — 직전 일관된 상태와 위치를 저장하고 멈춘다.") from None
                with run.stop.critical():                                      # W·b·gain 을 함께 적용 (반쯤 적용된 상태를 남기지 않는다)
                    self._upd_record(todo, dwb)
                    eng.commit(todo)
                    self.W, self.b = Wn, bn
                    a = st.setdefault("acc", {})
                    a["n"] = int(a.get("n", 0)) + len(y)
                    a["ce_sum"] = float(a.get("ce_sum", 0.0)) + ce_sum
                    a["correct"] = int(a.get("correct", 0)) + correct
                    st["next_batch"] = bi + 1
                    st["samples_seen"] = int(st.get("samples_seen", 0)) + len(y)
                b_measured += 1
                if b_measured == 20:
                    sync(eng.tt.dev)
                    per = (time.perf_counter() - t_cond0) / 20
                    left = (self.E - e) * nb + (nb - bi - 1)
                    say(f"    {COND_SHORT[self.cond]}: 처음 20 배치 평균 {per:.3f} 초/배치 → 이 조건의 남은 학습 약 {fmt_s(per * left)} (dev 평가·저장 제외, 측정 기반 추정)")
                if (bi + 1 < nb and (bi + 1) % every == 0 and time.perf_counter() - t_save >= min_s) or run.stop.requested:
                    sync(eng.tt.dev)
                    self.save()
                    t_save = time.perf_counter()
                if run.stop.requested:
                    st["ep_train_s"] = float(st.get("ep_train_s", 0.0)) + (time.perf_counter() - t_ep)
                    self.save()
                    raise Interrupted(f"{self.cond} epoch {e} 배치 {bi + 1}/{nb} 에서 멈춤 (실효 배치 전체 갱신 뒤 저장됨)")
                now = time.perf_counter()
                if bi + 1 < nb and ((prog and (bi + 1) % prog == 0) or now - t_prog >= prog_s):
                    a = st["acc"]
                    done_b = (e - 1) * nb + bi + 1
                    hist = st.get("history") or []
                    say(f"    [{COND_SHORT[self.cond]} {self.cond}] epoch {e}/{self.E} 배치 {bi + 1:,}/{nb:,} (전체 {100.0 * done_b / (self.E * nb):.1f}%) · "
                        f"train CE (진행 평균) {a['ce_sum'] / max(1, a['n']):.4f} · 정확도 {fmt_pct(a['correct'] / max(1, a['n']))} · "
                        f"누적 학습 {fmt_s(float(st.get('time', {}).get('train_s', 0.0)) + float(st.get('ep_train_s', 0.0)) + now - t_ep)} · "
                        f"최근 dev {fmt_pct(hist[-1]['dev_accuracy']) if hist else '-'} (epoch {hist[-1]['epoch'] if hist else '-'}) · 저장 {self.dir.name}")
                    t_prog = now
            sync(eng.tt.dev)
            train_s = float(st.pop("ep_train_s", 0.0)) + (time.perf_counter() - t_ep)
            t_dev = time.perf_counter()
            dev = eval_rows(eng, mm_dv, y_dv, self.W, self.b, self.B, run.stop, f"{self.cond} epoch {e} dev")
            sync(eng.tt.dev)
            dev_s = time.perf_counter() - t_dev
            sampled = self._sampled(smp, mm_tr, y_tr)
            row, nbst = self._epoch_end(e, dev, dev_s, train_s, sampled)
            self.save(self._best_arrays() if nbst else None)
            write_epochs_csv(run)
            mem = mem_record(eng.tt.dev)
            say(f"  [{COND_SHORT[self.cond]} epoch {e}/{self.E}] train CE {row['train_ce_running']:.4f} · 정확도 {fmt_pct(row['train_accuracy_running'])} (진행 평균) | "
                f"dev {fmt_pct(row['dev_accuracy'])} · CE {row['dev_ce']:.4f} | best epoch {row['best_epoch']}{' (새 최선)' if row['new_best'] else ''} | "
                f"학습 {fmt_s(train_s)} · dev {fmt_s(dev_s)} · {row['samples_per_s']:.1f} 표본/초"
                + (f" · CUDA 최고 {fmt_bytes(mem['cuda_peak_allocated_bytes'])}" if isinstance(mem.get("cuda_peak_allocated_bytes"), int) else "")
                + f" | 저장 {self.dir}")
            if run.stop.requested and e < self.E:
                raise Interrupted(f"{self.cond} epoch {e} 평가·저장 뒤 멈춤")
        fz = self.eng.frozen_sha()
        if fz != st["frozen_sha_start"]:
            raise IntegrityError(f"{self.cond}: 학습 뒤 고정 파라미터 (q·threshold·w0·주소) 해시가 바뀌었다.")
        st["frozen_sha_end"] = fz
        st["memory"] = mem_record(eng.tt.dev)
        self.save()
        b = st["best"]
        return {"cond": self.cond, "completed_epochs": int(st["epoch"]), "best_epoch": b["epoch"], "best_dev_accuracy": b["dev_accuracy"],
                "best_dev_ce": b["dev_ce"], "best_params_sha256": b["params_sha256"], "start_params_sha256": st["start_params_sha256"],
                "last_params_sha256": st.get("params_sha256"), "perm_sha256_by_epoch": st.get("perm_sha256_by_epoch"), "time": st.get("time"),
                "samples_seen": st.get("samples_seen"), "frozen_unchanged": True, "frozen_sha256": fz, "memory": st["memory"],
                "initial_snapshot_sha256": st.get("initial_snapshot_sha256"), "start_head_sha256": st.get("start_head_sha256"),
                "learnable_gains": int(sum(L.n_valid_edges for L in eng.layers)), "state_bytes": eng.state_bytes(),
                "chunk_log": eng.chunk_log}

    def _best_arrays(self) -> dict[str, np.ndarray]:
        return {"W": self.W.copy(), "b": self.b.copy(), **self.eng.gain_arrays("g")}


def consistency_check(run: Any) -> dict[str, Any]:
    """같은 공통 초기 상태 · 같은 첫 미니배치에서 A·B·C 의 갱신안을 계산하고 (적용하지 않음) 공통 층·head 가 같은지 본다.
    한 번에 한 조건 엔진만 올린다. 비트 일치가 아니면 최대 차를 기록하고, 허용오차 밖이면 멈춘다 (정규 실험을 진행하지 않는다)."""
    say("\n[check] 공통 초기 상태 · 같은 첫 미니배치에서 A·B·C 의 순방향·logit·CE·head·gain 첫 갱신 대조 (적용하지 않음)")
    S = run.S
    B = int(S["batch_size"])
    n = len(run.labels("train"))
    idx = epoch_permutation_main(run.seed, 1, n)[:B]
    y = run.labels("train")[idx]
    init = run.initial_params()
    res: dict[str, dict[str, Any]] = {}
    for cond in CONDS:
        eng = run.cond_engine(cond)
        eng.reset_gains()
        mm, _y = run.input_rows(cond, "train")
        x0 = eng.tt.f(mm[idx])
        with torch.no_grad():
            rec = eng.forward(x0, record="trace")
        outs = {k: eng.tt.to_np(rec["layers"][k]["out"]).copy() for k in eng.keys}
        h = outs["IT/L3"].astype(np.float64)
        _z, p, logp = head_forward(init["W"], init["b"], h)
        dz = onehot(y) - p
        dW = float(S["eta_head"]) * (dz.T @ h) / B
        db = float(S["eta_head"]) * dz.mean(axis=0)
        eng.route_back(rec, eng.tt.f(head_route_trace(init["W"], h, dz)))
        dl = eng.trace_deltas(float(S["eta_edge"]), B)
        cand = {p_.name: eng.tt.to_np(d).copy() for p_, d in zip(eng.learn_parts, dl)}
        keep = {k: v for k, v in cand.items() if not k.startswith("V1.")}     # V1 후보는 C 만 있다 (비교 대상 아님, 메모리 절약)
        res[cond] = {"outs": {k: v for k, v in outs.items() if k in ("V1/L3", "V2/L3") + ALL_KEYS[6:]}, "logp": logp, "dW": dW, "db": db,
                     "cand": keep, "x0": np.asarray(mm[idx], np.float32).copy(),
                     "v1_cand_nonzero": {k: int((v != 0).sum()) for k, v in cand.items() if k.startswith("V1.")}}
        run.release_engine(cond)
    tol = float(S["tolerance"]["consistency_rel"])
    rows: list[dict[str, Any]] = []

    def cmp(what: str, a: np.ndarray, b_: np.ndarray, pair: str) -> None:
        a64, b64 = np.asarray(a, np.float64), np.asarray(b_, np.float64)
        mx = float(np.abs(a64 - b64).max()) if a64.size else 0.0
        sc = max(1e-30, float(np.abs(a64).max()) if a64.size else 0.0)
        rows.append({"pair": pair, "item": what, "bitwise": bool(np.array_equal(a64, b64)), "max_abs_diff": mx, "rel": mx / sc,
                     "ok": mx <= tol * sc})

    A, Bc, C = CONDS
    for k in ALL_KEYS[6:]:
        for o in (Bc, C):
            cmp(f"out {k}", res[A]["outs"][k], res[o]["outs"][k], f"A vs {COND_SHORT[o]}")
    cmp("out V2/L3 (B 의 V2 순방향 vs C)", res[Bc]["outs"]["V2/L3"], res[C]["outs"]["V2/L3"], "B vs C")
    cmp("A 입력 V2/L3 캐시 vs B 직접 순방향 V2/L3", res[A]["x0"], res[Bc]["outs"]["V2/L3"], "캐시 vs 순방향")
    cmp("B 입력 V1/L3 캐시 vs C 직접 순방향 V1/L3", res[Bc]["x0"], res[C]["outs"]["V1/L3"], "캐시 vs 순방향")
    for o in (Bc, C):
        cmp("logp (CE)", res[A]["logp"], res[o]["logp"], f"A vs {COND_SHORT[o]}")
        cmp("head ΔW", res[A]["dW"], res[o]["dW"], f"A vs {COND_SHORT[o]}")
        cmp("head Δb", res[A]["db"], res[o]["db"], f"A vs {COND_SHORT[o]}")
        for nm, v in res[A]["cand"].items():
            cmp(f"Δres {nm}", v, res[o]["cand"][nm], f"A vs {COND_SHORT[o]}")
    for nm, v in res[Bc]["cand"].items():
        if nm.startswith("V2."):
            cmp(f"Δres {nm}", v, res[C]["cand"][nm], "B vs C")
    bad = [r for r in rows if not r["ok"]]
    out = {"batch_ids_sha256": sha256_array(idx), "rows": rows, "all_bitwise": all(r["bitwise"] for r in rows), "all_ok": not bad,
           "tolerance_rel": tol, "v1_candidates_nonzero_C": res[C]["v1_cand_nonzero"],
           "note_ko": "같은 초기 상태·같은 배치에서 공통 V4·IT 출력·logit·CE·head 갱신·V4/IT gain 후보 (A·B·C), V2 출력·V2 gain 후보 (B·C) 를 대조했다."}
    say(f"  대조 {len(rows)} 항목: 비트 일치 {sum(1 for r in rows if r['bitwise'])} · 허용오차 안 {sum(1 for r in rows if r['ok'])} · 밖 {len(bad)}")
    if bad:
        raise IntegrityError("공통 첫 갱신 대조 실패 — 정규 실험을 진행하지 않는다:\n  " + "\n  ".join(
            f"{r['pair']} {r['item']}: 최대 차 {r['max_abs_diff']:.3e} (상대 {r['rel']:.2e})" for r in bad[:8]))
    return out


# ======================================================================
# 선형 판독기 (d → 10 softmax + bias) — v13 의 float64 full-train L-BFGS 판독기를 옮긴 작은 공통 구현
#   objective = mean CE + (λ/2)·ΣW² (bias 제외). closure 하나 = 같은 train 전체를 같은 순서로 microbatch 512 누적 (CE 합 / N).
#   LBFGS(max_iter=1) 의 step 을 바깥 루프에서 부르고, 수락된 상태마다 dev 로 best 를 고른다 (초기 상태 포함, dev 는 closure 에 쓰지 않는다).
#   같은 파라미터 (해시) 의 평가는 다시 계산하지 않고 재사용한다 (예산은 실제 full-train 계산 횟수). line search 도중 예산 소진·중단이면
#   직전 수락 파라미터와 optimizer 상태로 되돌린다 (쓴 closure 횟수·시간은 되돌리지 않는다).
# ======================================================================
class StepAbort(Exception):
    """Ctrl+C 로 line search 를 멈춤 (직전 수락 상태로 되돌린다)."""


def column_stats(mm: np.ndarray, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """train 만으로 float64 평균·표준편차 (두 번 읽기: 평균 → 편차 제곱 평균). 상수열은 σ = 0 (정확히)."""
    n, d = mm.shape
    s = np.zeros(d, np.float64)
    for a0, a1 in chunk_rows(n, chunk):
        s += np.asarray(mm[a0:a1], np.float64).sum(axis=0)
    mu = s / n
    ss = np.zeros(d, np.float64)
    for a0, a1 in chunk_rows(n, chunk):
        dl = np.asarray(mm[a0:a1], np.float64) - mu
        ss += (dl * dl).sum(axis=0)
    return mu, np.sqrt(ss / n)


class LBFGSProbe:
    FORMAT = "cortex_v14/probe_last/1"

    def __init__(self, run: Any, *, pid: str, kind: str, state: str, layer: str, out_dir: Path, X_tr: np.ndarray, y_tr: np.ndarray,
                 X_dv: np.ndarray, y_dv: np.ndarray, standardize: bool, penalty: float, W0: np.ndarray | None, b0: np.ndarray | None,
                 feature_key: dict[str, Any], shared_states: Sequence[str] = ()):
        self.run, self.pid, self.kind, self.state, self.layer = run, pid, kind, state, layer
        self.out_dir = Path(out_dir)
        self.X_tr, self.X_dv = X_tr, X_dv
        self.N, self.d = int(X_tr.shape[0]), int(X_tr.shape[1])
        P = run.S["probe"]
        self.max_iter, self.max_evals = int(P["max_iter"]), int(P["max_evals"])
        self.mb, self.grad_tol, self.tol_change = int(P["microbatch"]), float(P["grad_tol"]), float(P["tolerance_change"])
        self.floor = float(P["sigma_floor"])
        self.standardize, self.penalty = bool(standardize), float(penalty)
        self.feature_key = feature_key
        self.fkey_sha = sha256_text(dumps(feature_key, indent=None))
        self.shared_states = list(shared_states)
        self.dev = run.device
        self.W_init = np.zeros((N_CLASSES, self.d), np.float64) if W0 is None else np.asarray(W0, np.float64).copy()
        self.b_init = np.zeros(N_CLASSES, np.float64) if b0 is None else np.asarray(b0, np.float64).copy()
        self.y_tr_np, self.y_dv_np = np.asarray(y_tr, np.int64), np.asarray(y_dv, np.int64)
        self.mu_t = self.sig_t = None
        self.norm_info: dict[str, Any] = {}
        self.cache: dict[str, dict[str, Any]] = {}
        self.computed = self.calls = 0
        self.it = 0
        self.history: list[dict[str, Any]] = []
        self.best: dict[str, Any] | None = None
        self.best_W = self.best_b = None
        self.cur_key = ""
        self.aborts = 0
        self.time_s = 0.0
        self.termination: dict[str, Any] | None = None

    # ---------------------------------------------------------------- 자료
    def _normalization(self) -> None:
        p = self.out_dir / "normalization.npz"
        if not self.standardize:
            self.norm_info = {"standardize": False, "note_ko": "정규화 없음 (raw 특징 그대로)"}
            return
        if p.is_file():
            arrs, meta = load_npz(p)
            if (meta or {}).get("feature_key_sha256") != self.fkey_sha:
                raise IntegrityError(f"{p} 의 특징 키가 지금 특징과 다르다.")
            mu, sigma = arrs["mu"], arrs["sigma"]
            self.norm_info = meta
        else:
            t0 = time.perf_counter()
            mu, sigma = column_stats(self.X_tr)
            self.norm_info = {"format": "cortex_v14/normalization/1", "standardize": True, "feature_key_sha256": self.fkey_sha,
                              "train_rows": self.N, "dim": self.d, "sigma_floor": self.floor, "n_constant": int((sigma == 0).sum()),
                              "n_small_sigma": int(((sigma > 0) & (sigma < self.floor)).sum()),
                              "n_all_zero": int(((sigma == 0) & (mu == 0)).sum()), "mu_sha256": sha256_array(mu), "sigma_sha256": sha256_array(sigma),
                              "rule_ko": "x' = (x − μ) / max(σ, 1e-6). μ·σ 는 이 상태·층의 train 특징만으로 float64 두 번 읽기 (dev/test 로 추정하지 않음).",
                              "time_s": round(time.perf_counter() - t0, 3)}
            save_npz(p, {"mu": mu, "sigma": sigma}, self.norm_info)
        self.mu_np, self.sigma_np = np.asarray(mu, np.float64), np.asarray(sigma, np.float64)
        self.mu_t = torch.from_numpy(np.ascontiguousarray(mu, np.float64)).to(self.dev)
        self.sig_t = torch.from_numpy(np.ascontiguousarray(np.maximum(sigma, self.floor), np.float64)).to(self.dev)

    def _x(self, X: np.ndarray, a0: int, a1: int) -> Any:
        x = torch.from_numpy(np.array(X[a0:a1], dtype=np.float32, order="C")).to(self.dev).to(torch.float64)    # 읽기 전용 memmap → 복사본
        return (x - self.mu_t) / self.sig_t if self.standardize else x

    def _phash(self) -> str:
        return sha256_array(self.W.detach().cpu().numpy(), self.b.detach().cpu().numpy())

    # ---------------------------------------------------------------- closure (train 전체)
    def _evaluate(self) -> dict[str, Any]:
        W, b = self.W, self.b
        W.grad = None
        b.grad = None
        ce_total, correct = 0.0, 0
        for a0, a1 in chunk_rows(self.N, self.mb):
            if self.run.stop.requested:
                raise StepAbort()
            x = self._x(self.X_tr, a0, a1)
            z = x @ W.T + b
            ce = -(torch.log_softmax(z, dim=1) * self.oh_tr[a0:a1]).sum()
            (ce / self.N).backward()                                           # microbatch 그래프는 여기서 바로 해제된다
            ce_total += float(ce.item())
            correct += int((z.detach().argmax(dim=1) == self.yt_tr[a0:a1]).sum().item())
        pen = 0.0
        if self.penalty > 0:
            pt = 0.5 * self.penalty * (W * W).sum()                            # penalty 는 closure 전체에 한 번 (bias 제외)
            pt.backward()
            pen = float(pt.item())
        return {"obj": ce_total / self.N + pen, "ce": ce_total / self.N, "correct": correct, "pen": pen,
                "gW": W.grad.detach().clone(), "gb": b.grad.detach().clone()}

    def _set_grad(self, ent: dict[str, Any]) -> None:
        self.W.grad = ent["gW"].clone()
        self.b.grad = ent["gb"].clone()

    def closure(self) -> Any:
        self.calls += 1
        key = self._phash()
        ent = self.cache.get(key)
        if ent is None:
            if self.computed >= self.max_evals:
                raise BudgetExhausted()
            if self.run.stop.requested:
                raise StepAbort()
            ent = self._evaluate()
            self.computed += 1
            self.cache[key] = ent
        self._set_grad(ent)
        return torch.tensor(ent["obj"], dtype=torch.float64)

    def _grad_norms(self, ent: dict[str, Any]) -> tuple[float, float]:
        g = torch.cat([ent["gW"].reshape(-1), ent["gb"].reshape(-1)])
        return float(g.abs().max().item()), float(torch.linalg.vector_norm(g).item())

    @_nograd
    def _dev_eval(self, W: Any, b: Any) -> dict[str, Any]:
        correct, ce_sum = 0, 0.0
        n = int(self.X_dv.shape[0])
        for a0, a1 in chunk_rows(n, self.mb):
            z = self._x(self.X_dv, a0, a1) @ W.T + b
            ce_sum += float(-(torch.log_softmax(z, dim=1) * self.oh_dv[a0:a1]).sum().item())
            correct += int((z.argmax(dim=1) == self.yt_dv[a0:a1]).sum().item())
        return {"accuracy": correct / n, "ce": ce_sum / n, "n": n}

    # ---------------------------------------------------------------- 수락 상태 기록
    def _record(self, step_t: Any) -> None:
        ent = self.cache[self.cur_key]
        g_inf, g_l2 = self._grad_norms(ent)
        dv = self._dev_eval(self.W, self.b)
        row = {"pid": self.pid, "kind": self.kind, "state": self.state, "layer": self.layer, "iteration": self.it,
               "closures_computed": self.computed, "closure_calls": self.calls, "objective": ent["obj"], "train_ce": ent["ce"],
               "train_accuracy": ent["correct"] / self.N, "penalty": ent["pen"], "grad_inf": g_inf, "grad_l2": g_l2,
               "step_t": None if step_t is None else float(step_t), "dev_accuracy": dv["accuracy"], "dev_ce": dv["ce"], "new_best": False}
        if better(dv["accuracy"], dv["ce"], self.best):
            row["new_best"] = True
            self.best = {k: row[k] for k in ("iteration", "objective", "train_ce", "train_accuracy", "grad_inf", "grad_l2", "dev_accuracy",
                                            "dev_ce", "closures_computed")}
            self.best_W, self.best_b = self.W.detach().clone(), self.b.detach().clone()
        self.history.append(row)

    # ---------------------------------------------------------------- 저장·복원
    def _meta(self) -> dict[str, Any]:
        cur = self.cache.get(self.cur_key) or {}
        return {"format": self.FORMAT, "pid": self.pid, "kind": self.kind, "state": self.state, "layer": self.layer,
                "feature_key_sha256": self.fkey_sha, "dim": self.d, "n_train": self.N, "it": self.it, "computed": self.computed,
                "calls": self.calls, "aborts": self.aborts, "history": self.history, "best": self.best, "cur_key": self.cur_key,
                "cur": {k: cur.get(k) for k in ("obj", "ce", "correct", "pen")}, "termination": self.termination,
                "time_s": self.time_s, "budget": {"max_iter": self.max_iter, "max_evals": self.max_evals}}

    def _save(self) -> None:
        with self.run.stop.critical():
            cur = self.cache[self.cur_key]
            obj = {"meta_json": dumps(self._meta(), indent=None), "W": self.W.detach().cpu(), "b": self.b.detach().cpu(),
                   "opt": self.opt.state_dict(), "cur_gW": cur["gW"].cpu(), "cur_gb": cur["gb"].cpu(),
                   "best_W": self.best_W.cpu(), "best_b": self.best_b.cpu()}
            buf = io.BytesIO()
            torch.save(obj, buf)
            atomic_write_bytes(self.out_dir / "last.pt", buf.getvalue())

    def _load(self) -> bool:
        p = self.out_dir / "last.pt"
        if not p.is_file():
            return False
        try:
            obj = torch.load(io.BytesIO(p.read_bytes()), map_location=self.dev, weights_only=True)
            meta = json.loads(obj["meta_json"])
        except Exception as exc:                                               # noqa: BLE001
            raise IntegrityError(f"{p} 를 읽을 수 없다 (손상): {type(exc).__name__}: {exc}") from exc
        if meta.get("format") != self.FORMAT or meta.get("pid") != self.pid or meta.get("feature_key_sha256") != self.fkey_sha:
            raise IntegrityError(f"{p} 는 이 판독기·특징의 상태가 아니다.")
        if meta.get("budget") != {"max_iter": self.max_iter, "max_evals": self.max_evals}:
            raise IntegrityError(f"{p} 의 예산 {meta.get('budget')} 이 이 실행의 설정과 다르다 (예산을 몰래 바꾸지 않는다).")
        with torch.no_grad():
            self.W.copy_(obj["W"].to(self.dev))
            self.b.copy_(obj["b"].to(self.dev))
        self.opt.load_state_dict(obj["opt"])
        self.it, self.computed, self.calls, self.aborts = int(meta["it"]), int(meta["computed"]), int(meta["calls"]), int(meta["aborts"])
        self.history, self.best, self.time_s, self.termination = meta["history"], meta["best"], float(meta["time_s"]), meta["termination"]
        self.cur_key = meta["cur_key"]
        if self._phash() != self.cur_key:
            raise IntegrityError(f"{p}: 저장된 파라미터 해시가 기록과 다르다.")
        c = meta["cur"]
        self.cache = {self.cur_key: {"obj": c["obj"], "ce": c["ce"], "correct": c["correct"], "pen": c["pen"],
                                     "gW": obj["cur_gW"].to(self.dev), "gb": obj["cur_gb"].to(self.dev)}}
        self.best_W, self.best_b = obj["best_W"].to(self.dev), obj["best_b"].to(self.dev)
        return True

    # ---------------------------------------------------------------- 실행
    def execute(self) -> dict[str, Any]:
        run = self.run
        ensure_dir(self.out_dir)
        P = run.S["probe"]
        self._normalization()
        self.oh_tr = torch.from_numpy(onehot(self.y_tr_np)).to(self.dev)
        self.oh_dv = torch.from_numpy(onehot(self.y_dv_np)).to(self.dev)
        self.yt_tr = torch.from_numpy(self.y_tr_np).to(self.dev)
        self.yt_dv = torch.from_numpy(self.y_dv_np).to(self.dev)
        self.W = torch.from_numpy(self.W_init.copy()).to(self.dev).requires_grad_(True)
        self.b = torch.from_numpy(self.b_init.copy()).to(self.dev).requires_grad_(True)
        self.opt = torch.optim.LBFGS([self.W, self.b], lr=float(P["lr"]), max_iter=1, max_eval=1 + int(P["line_search_evals"]),
                                     tolerance_grad=self.grad_tol, tolerance_change=self.tol_change, history_size=int(P["history_size"]),
                                     line_search_fn="strong_wolfe")
        resumed = self._load()
        label = f"{self.kind} {self.state} {self.layer}"
        if resumed:
            say(f"  {label}: 수락 iteration {self.it} · closure {self.computed}/{self.max_evals} 에서 이어 간다")
        t0 = time.perf_counter()
        try:
            if self.termination is None:
                if not resumed:
                    self.cur_key = self._phash()
                    try:
                        with torch.enable_grad():
                            self.closure()                                      # 초기 상태 (iteration 0) 의 objective·gradient
                    except StepAbort:
                        raise Interrupted(f"{label}: 초기 평가 도중 멈춤 (저장할 수락 상태가 아직 없다 — 이어 갈 때 처음부터)") from None
                    self._record(None)
                    self._save()
                self._loop(label)
        finally:
            self.time_s += time.perf_counter() - t0
            run.add_time("probe_s" if self.kind == "probe" else "raw_refit_s", time.perf_counter() - t0)
        return self._finish()

    def _loop(self, label: str) -> None:
        t_save = time.perf_counter()
        while True:
            ent = self.cache[self.cur_key]
            g_inf, _g_l2 = self._grad_norms(ent)
            if g_inf <= self.grad_tol:
                self.termination = {"status": "converged", "detail_ko": f"gradient 무한 노름 {g_inf:.3e} ≤ {self.grad_tol:g}"}
                break
            if self.it >= self.max_iter:
                self.termination = {"status": "budget_exhausted", "detail_ko": f"수락 iteration 상한 {self.max_iter} 에 도달 (gradient 무한 노름 {g_inf:.3e})"}
                break
            if self.computed >= self.max_evals:
                self.termination = {"status": "budget_exhausted", "detail_ko": f"closure 예산 {self.max_evals} 을 모두 씀"}
                break
            if self.run.stop.requested:
                self._save()
                raise Interrupted(f"{label}: 수락 iteration {self.it} 뒤 멈춤")
            saved_W, saved_b = self.W.detach().clone(), self.b.detach().clone()
            saved_opt = copy.deepcopy(self.opt.state_dict())
            prev_obj = ent["obj"]
            try:
                self.opt.step(self.closure)
            except (BudgetExhausted, StepAbort) as exc:
                with torch.no_grad():                                           # 미완료 trial 을 버리고 직전 수락 상태로
                    self.W.copy_(saved_W)
                    self.b.copy_(saved_b)
                self.opt.load_state_dict(saved_opt)
                self.cache = {self.cur_key: self.cache[self.cur_key]}
                if isinstance(exc, StepAbort):
                    self.aborts += 1
                    self._save()
                    raise Interrupted(f"{label}: line search 도중 멈춤 → 직전 수락 상태 (iteration {self.it}) 로 되돌려 저장") from None
                self.termination = {"status": "budget_exhausted", "detail_ko": f"line search 도중 closure 예산 {self.max_evals} 소진 → 직전 수락 상태로 복원"}
                break
            new_key = self._phash()
            if new_key == self.cur_key:
                self.termination = {"status": "stalled", "detail_ko": "line search 가 움직이지 못했다 (step 0 또는 하강 방향 아님)"}
                break
            if new_key not in self.cache:                                       # 보통은 line search 가 이미 계산한 점 (해시로 재사용)
                try:
                    with torch.enable_grad():
                        self.closure()
                except (BudgetExhausted, StepAbort) as exc:
                    with torch.no_grad():
                        self.W.copy_(saved_W)
                        self.b.copy_(saved_b)
                    self.opt.load_state_dict(saved_opt)
                    self.cache = {self.cur_key: self.cache[self.cur_key]}
                    if isinstance(exc, StepAbort):
                        self.aborts += 1
                        self._save()
                        raise Interrupted(f"{label}: 수락 점 확인 평가 도중 멈춤 → 직전 수락 상태로 되돌려 저장") from None
                    self.termination = {"status": "budget_exhausted", "detail_ko": "수락 점 확인 평가에 쓸 closure 예산이 없다 → 직전 수락 상태로 복원"}
                    break
            with torch.no_grad():
                dmax = max(float((self.W.detach() - saved_W).abs().max().item()), float((self.b.detach() - saved_b).abs().max().item()))
            self.cur_key = new_key
            self.cache = {new_key: self.cache[new_key]}
            self.it += 1
            st = self.opt.state[self.opt._params[0]]
            self._record(st.get("t"))
            obj = self.cache[new_key]["obj"]
            if abs(obj - prev_obj) < self.tol_change or dmax <= self.tol_change:     # PyTorch LBFGS 의 진행 부족 조건과 같은 기준
                g_now, _ = self._grad_norms(self.cache[new_key])
                if g_now <= self.grad_tol:
                    self.termination = {"status": "converged", "detail_ko": f"gradient 무한 노름 {g_now:.3e} ≤ {self.grad_tol:g}"}
                else:
                    self.termination = {"status": "stalled", "detail_ko": f"진행 부족: objective 변화 {abs(obj - prev_obj):.3e}, 최대 파라미터 변화 {dmax:.3e} "
                                                                          f"(기준 {self.tol_change:g}); gradient 무한 노름 {g_now:.3e} > {self.grad_tol:g}"}
                break
            if time.perf_counter() - t_save >= 30.0:
                self._save()
                t_save = time.perf_counter()
        self._save()

    def _finish(self) -> dict[str, Any]:
        fin = self.history[-1]
        best = self.best
        res = {"pid": self.pid, "kind": self.kind, "state": self.state, "layer": self.layer, "dim": self.d,
               "n_params": self.d * N_CLASSES + N_CLASSES, "n_train": self.N, "n_dev": int(self.X_dv.shape[0]),
               "standardize": self.standardize, "penalty": self.penalty, "normalization": {k: self.norm_info.get(k) for k in
                                                                                          ("n_constant", "n_small_sigma", "n_all_zero", "sigma_floor")},
               "termination": self.termination["status"], "termination_detail_ko": self.termination["detail_ko"],
               "accepted_iterations": self.it, "closures_computed": self.computed, "closure_calls": self.calls,
               "line_search_aborts_restored": self.aborts, "budget": {"max_iter": self.max_iter, "max_evals": self.max_evals},
               "final": {k: fin[k] for k in ("iteration", "objective", "train_ce", "train_accuracy", "grad_inf", "grad_l2", "dev_accuracy", "dev_ce")},
               "best": best, "best_is_final": best["iteration"] == fin["iteration"], "feature_key_sha256": self.fkey_sha,
               "shared_states": self.shared_states, "time_s": round(self.time_s, 3),
               "note_ko": "best = dev 정확도 최대 → CE 최소 → 이른 iteration (초기 상태 포함). 보고 CE 에는 penalty 를 넣지 않는다. "
                          "수렴 여부는 최종 상태 기준이며 best 의 gradient 노름은 best iteration 의 값이다."}
        Wb, bb = self.best_W.detach().cpu().numpy(), self.best_b.detach().cpu().numpy()
        res["best_head_sha256"] = sha256_array(Wb, bb)
        res["normalization_sha256"] = (sha256_text(sha256_array(self.mu_np) + sha256_array(self.sigma_np)) if self.standardize else None)
        save_npz(self.out_dir / "best.npz", {"W": Wb, "b": bb}, {"format": "cortex_v14/probe_best/1", "pid": self.pid, "best": best,
                                                                 "best_head_sha256": res["best_head_sha256"], "standardize": self.standardize,
                                                                 "feature_key_sha256": self.fkey_sha})
        write_json(self.out_dir / "result.json", res)
        write_json(self.out_dir / "history.json", self.history)
        return res


def probe_head_eval(X: Any, y: np.ndarray, W: np.ndarray, b: np.ndarray, mu: np.ndarray | None, sig: np.ndarray | None, acc: EvalAcc,
                    device: Any) -> None:
    """고정 판독기 평가 (float64 torch, 판독기 학습과 같은 변환). X: (n, d) float32 NumPy 또는 장치 텐서."""
    with torch.no_grad():
        x = (X if torch.is_tensor(X) else torch.from_numpy(np.array(X, dtype=np.float32, order="C"))).to(device).to(torch.float64)
        if mu is not None:
            x = (x - torch.from_numpy(mu).to(device)) / torch.from_numpy(sig).to(device)
        z = x @ torch.from_numpy(W).to(device).T + torch.from_numpy(b).to(device)
        logp = torch.log_softmax(z, dim=1).cpu().numpy()
    acc.add(np.exp(logp), logp, np.asarray(y, np.int64))


# ======================================================================
# 층별 진단 (학습 갱신에 쓰지 않는다). 표본 수로 가중해 합친다 (마지막 작은 배치를 같은 비중으로 평균하지 않는다).
#   'batch 가중 평균' (배치마다 잰 지표를 표본 수로 가중) 과 '누적 벡터' (모든 표본의 Σℓλx 로 만든 하나의 후보) 를 따로 표시한다.
# ======================================================================
def _vt(L: GainLayer, tt: TT) -> Any:
    if getattr(L, "_valid_neuron_t", None) is None:
        L._valid_neuron_t = tt.bool_(~L.invalid_np)
        L._has_nb_t = tt.bool_(L.l6.has_nb_np) if L.l6 is not None else None
        L._min_t = tt.bool_(L.op_min_np & ~L.invalid_np) if L.B is not None else None
    return L._valid_neuron_t


@_nograd
def activity_sums(eng: Engine, rec: dict[str, Any]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    tt = eng.tt
    for L in eng.layers:
        r = rec["layers"][L.key]
        v = _vt(L, tt)
        s, o = r["s"], r["out"]
        B = int(s.shape[0])
        vals = [float(v.sum().item()) * B, float((s[:, v] == 0).sum().item()), float((o.double() ** 2).sum().item()), float(o.numel())]
        d = {"valid_n": vals[0], "s_zero": vals[1], "out_sq": vals[2], "out_n": vals[3],
             "q_zero_neurons": float(((L.q == 0) & v).sum().item()), "neurons": float(v.sum().item())}
        if L.B is not None and L._min_t is not None and bool(L._min_t.any()):
            sa, sb, mn = r["sa"][:, L._min_t], r["sb"][:, L._min_t], L._min_t
            d.update(min_n=float(sa.numel()), min_tie=float((sa == sb).sum().item()), min_a=float((sa < sb).sum().item()),
                     min_b=float((sb < sa).sum().item()), min_neurons=float(mn.sum().item()))
        if L.l6 is not None and r.get("l6_x") is not None:
            gx = r["l6_x"][:, L._has_nb_t]
            d.update(l6_n=float(gx.numel()), l6_lo=float((gx < L.l6.g_min).sum().item()), l6_hi=float((gx > L.l6.g_max).sum().item()))
        out[L.key] = d
    return out


@_nograd
def candidate_sums(eng: Engine, deltas: Sequence[Any]) -> dict[str, dict[str, float]]:
    """raw 후보 Δres 와 투영·float32 적용 뒤 실제 Δres, 실제 Δw = w0·γ_new − w0·γ_old (갱신 전후 차) 의 층별 합 (유효 칸만)."""
    out: dict[str, dict[str, float]] = {}
    for p, d in zip(eng.learn_parts, deltas):
        if d is None:
            continue
        if p.valid_t is None:
            p.valid_t = eng.tt.bool_(p.valid_np)
        v = p.valid_t
        raw = p.res + d
        new = torch.clamp(raw, min=eng.lo_res, max=eng.hi_res)
        app = (new - p.res)[v]
        gnew = new + 1.0
        dg_ = (gnew - p.gam)[v]
        dw = (p.w0 * gnew - p.weff)[v].double()
        dv = d[v].double()
        rv = raw[v]
        nz = dv != 0
        st = torch.stack([dv.new_tensor(float(dv.numel())), (dv * dv).sum(), dv.abs().sum(), nz.sum().double(),
                          (app.double() ** 2).sum(), (app != 0).sum().double(), ((rv < eng.lo_res) | (rv > eng.hi_res)).sum().double(),
                          (nz & (app == 0)).sum().double(), (nz & (dg_ == 0)).sum().double(), (dw * dw).sum(), dw.abs().sum(),
                          (dg_.double().abs() / gnew[v].double()).sum()]).cpu().numpy()
        o = out.setdefault(p.layer, {})
        for k, val in zip(("n", "raw_sq", "raw_abs", "raw_nz", "app_sq", "app_nz", "clipped", "vanish_res", "vanish_gamma", "dw_sq", "dw_abs",
                           "rel_dgamma"), st.tolist()):
            o[k] = o.get(k, 0.0) + float(val)
    return out


def _cand_metrics(s: dict[str, float]) -> dict[str, Any]:
    n = max(1.0, s.get("n", 0.0))
    return {"raw_rms": math.sqrt(s["raw_sq"] / n), "raw_mean_abs": s["raw_abs"] / n, "raw_nonzero_frac": s["raw_nz"] / n,
            "applied_rms": math.sqrt(s["app_sq"] / n), "applied_nonzero_frac": s["app_nz"] / n, "clipped": s["clipped"],
            "vanish_in_res": s["vanish_res"], "vanish_in_gamma": s["vanish_gamma"], "dw_rms": math.sqrt(s["dw_sq"] / n), "dw_mean_abs": s["dw_abs"] / n,
            "rel_dgamma_mean": s["rel_dgamma"] / n}


def state_diagnostics(eng: Engine, W: np.ndarray, b: np.ndarray, batches: Sequence[tuple[np.ndarray, np.ndarray]], eta_e: float, kind: str
                      ) -> dict[str, Any]:
    """고정 상태에서 주어진 배치들로 층별 활동·교정·후보 통계 (적용하지 않는다). 파라미터를 바꾸지 않는다."""
    tt = eng.tt
    before = eng.gains_sha()
    act: dict[str, dict[str, float]] = {}
    ts = TraceStats()
    per_batch: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    acc_dg: list[Any] = [None] * len(eng.learn_parts)
    n_tot = 0
    for x_np, y_np in batches:
        n_b = len(y_np)
        with torch.no_grad():
            rec = eng.forward(tt.f(x_np), record="full")
        h = tt.to_np(rec["h"]).astype(np.float64)
        _z, p, _lp = head_forward(W, b, h)
        dz = onehot(y_np, n_b) - p
        eng.route_back(rec, tt.f(head_route_trace(W, h, dz)), stats=ts)
        for i, pp in enumerate(eng.learn_parts):
            if pp.dg is not None:
                acc_dg[i] = pp.dg.clone() if acc_dg[i] is None else acc_dg[i] + pp.dg
        deltas = eng.trace_deltas(eta_e, n_b)
        for k, s in candidate_sums(eng, deltas).items():
            per_batch.setdefault(k, []).append((n_b, _cand_metrics(s)))
        for k, s in activity_sums(eng, rec).items():
            o = act.setdefault(k, {})
            for kk, vv in s.items():
                o[kk] = vv if kk in ("q_zero_neurons", "neurons", "min_neurons") else o.get(kk, 0.0) + vv
        n_tot += n_b
        del rec
    with torch.no_grad():
        union = [None if g is None else pp.w0 * g * (float(eta_e) / float(n_tot)) for pp, g in zip(eng.learn_parts, acc_dg)]
    acc_c = {k: _cand_metrics(s) for k, s in candidate_sums(eng, union).items()}
    del union, acc_dg
    if eng.gains_sha() != before:
        raise IntegrityError("진단이 파라미터를 바꿨다 (진단은 적용하지 않아야 한다).")
    gs = eng.gain_summary()
    trs = ts.result()
    layers: dict[str, Any] = {}
    for L in eng.layers:
        k = L.key
        a = act.get(k, {})
        r: dict[str, Any] = {"learn": k in eng.learn, "neurons_valid": a.get("neurons"), "q_zero_frac": (a.get("q_zero_neurons", 0) / a["neurons"]) if a.get("neurons") else None,
                             "s_zero_frac": a["s_zero"] / a["valid_n"] if a.get("valid_n") else None,
                             "active_frac": 1.0 - a["s_zero"] / a["valid_n"] if a.get("valid_n") else None,
                             "out_rms": math.sqrt(a["out_sq"] / a["out_n"]) if a.get("out_n") else None,
                             "inactive_structural": int(L.invalid_np.sum())}
        if a.get("min_n"):
            r.update(min_neurons=a.get("min_neurons"), min_tie_frac=a["min_tie"] / a["min_n"], min_choose_A_frac=a["min_a"] / a["min_n"],
                     min_choose_B_frac=a["min_b"] / a["min_n"])
        if a.get("l6_n"):
            r.update(l6_at_min_frac=a["l6_lo"] / a["l6_n"], l6_at_max_frac=a["l6_hi"] / a["l6_n"])
        r.update({f"trace_{kk}": vv for kk, vv in trs.get(k, {}).items()})
        pb = per_batch.get(k)
        if pb:
            wsum = float(sum(nb for nb, _m in pb))
            for kk in pb[0][1]:
                r[f"cand_batchw_{kk}"] = sum(nb * m[kk] for nb, m in pb) / wsum
        if k in acc_c:
            r.update({f"cand_union_{kk}": vv for kk, vv in acc_c[k].items()})
        if k in gs:
            g = gs[k]
            r.update(gain_n=g["n"], gain_mean=g["mean"], gain_ge_1pct_frac=g["n_ge_1pct"] / max(1, g["n"]), gain_ge_10pct_frac=g["n_ge_10pct"] / max(1, g["n"]),
                     gain_at_bound_frac=(g["n_at_min"] + g["n_at_max"]) / max(1, g["n"]), gain_changed_frac=g["n_changed"] / max(1, g["n"]))
        layers[k] = r
    return {"kind": kind, "n_samples": n_tot, "n_batches": len(batches), "layers": layers,
            "note_ko": ("sampled: epoch 끝 상태에서 고정된 소수 train 배치로 잰 값" if kind == "sampled" else "anchor: train 의 클래스 균형 고정 표본 100 개") +
                       " · cand_batchw_* = 배치별 후보 지표를 표본 수로 가중 평균, cand_union_* = 모든 표본을 합친 하나의 후보 벡터 지표"}


def output_change(o0: np.ndarray, o1: np.ndarray) -> dict[str, Any]:
    o0, o1 = np.asarray(o0, np.float64), np.asarray(o1, np.float64)
    n0 = np.linalg.norm(o0, axis=1)
    n1 = np.linalg.norm(o1, axis=1)
    dif = np.linalg.norm(o1 - o0, axis=1)
    ok = n0 > 0
    rel = dif[ok] / n0[ok]
    both = ok & (n1 > 0)
    cos = (o0[both] * o1[both]).sum(1) / (n0[both] * n1[both])
    return {"n": int(len(o0)), "rel_change_mean": float(rel.mean()) if rel.size else None, "rel_change_median": float(np.median(rel)) if rel.size else None,
            "cos_mean": float(cos.mean()) if cos.size else None, "cos_min": float(cos.min()) if cos.size else None,
            "zero_norm_initial": int((~ok).sum())}


def v1l2_filter_stats(eng: Engine, pre: RetinaLGN) -> dict[str, Any]:
    """C 의 V1/L2: 초기 대비 수신 뉴런별 실효 가중치 cosine, ON/OFF 쌍의 |w_on + w_off| 상대 잔여, ON/OFF 별 가중치 합의 변화 (작은 집계).
    진단만 한다 (필터를 재정규화하지 않는다)."""
    L = eng.by_key.get("V1/L2")
    if L is None:
        return {"available": False}
    n_maps = pre.n_maps
    on_idx = [pre.maps.index(f"{c}_on") for c in pre.colors]
    cos_l, res_l, son_l, soff_l, d_on_l, d_off_l = [], [], [], [], [], []
    for p in L.parts():
        w0 = p.w0_np.astype(np.float64)
        g = 1.0 + eng.tt.to_np(p.res).astype(np.float64)
        w = w0 * g
        v = p.valid_np
        src = eng.tt.to_np(p.idx)
        is_on = np.isin(src % n_maps, on_idx) & v
        is_off = ~np.isin(src % n_maps, on_idx) & v
        num = (w * w0 * v).sum(1)
        den = np.sqrt((w * w * v).sum(1) * (w0 * w0 * v).sum(1))
        cos_l.append(np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan))
        k_on = is_on.sum(1)
        ok = (k_on == is_off.sum(1)) & (k_on > 0)
        if ok.any():
            pos = src // n_maps
            for r_ in np.flatnonzero(ok):
                on_c, off_c = np.flatnonzero(is_on[r_]), np.flatnonzero(is_off[r_])
                if not np.array_equal(pos[r_, on_c], pos[r_, off_c]):
                    continue
                wo, wf = w[r_, on_c], w[r_, off_c]
                res_l.append(np.abs(wo + wf) / np.maximum(np.abs(wo) + np.abs(wf), 1e-30))
        sabs = np.maximum((np.abs(w) * v).sum(1), 1e-30)
        son_l.append((w * is_on).sum(1) / sabs)
        soff_l.append((w * is_off).sum(1) / sabs)
        d_on_l.append(((w - w0) * is_on).sum(1) / sabs)
        d_off_l.append(((w - w0) * is_off).sum(1) / sabs)
    cos = np.concatenate(cos_l)
    res = np.concatenate(res_l) if res_l else np.zeros(0)
    son, soff = np.concatenate(son_l), np.concatenate(soff_l)
    don, doff = np.concatenate(d_on_l), np.concatenate(d_off_l)

    def q(a: np.ndarray) -> dict[str, Any]:
        a = a[np.isfinite(a)]
        return {"mean": float(a.mean()), "min": float(a.min()), "q01": float(np.quantile(a, 0.01)), "median": float(np.median(a)),
                "max": float(a.max())} if a.size else {}

    return {"available": True, "neurons": int(len(cos)), "weight_cosine_vs_initial": q(cos), "onoff_pair_residual_rel": q(res),
            "on_sum_rel": q(son), "off_sum_rel": q(soff), "on_sum_change_rel": q(don), "off_sum_change_rel": q(doff),
            "note_ko": "on/off_sum_rel = 수신 뉴런별 ON(OFF) 간선 가중치 합 / Σ|w| (초기 Gabor 는 평균 제거로 0 근처). 쌍 잔여 = |w_on + w_off| / (|w_on| + |w_off|) "
                       "(초기 0). 필터 재정규화는 하지 않았다 — 채널 이름은 초기 설계 의미일 뿐 학습 뒤 같은 선택성을 보장하지 않는다."}


def anchor_diagnostics(run: Any, state: str) -> dict[str, Any]:
    """INITIAL 과 각 조건 best 에서 같은 train anchor 100 개로 고정 상태 진단 (적용하지 않음)."""
    t0 = time.perf_counter()
    rows = run.anchor_rows()
    B = int(run.S["anchor"]["batch_size"])
    eta_e = float(run.S["eta_edge"])
    cond = CONDS[-1] if state == "INITIAL" else state_cond(state)          # INITIAL: 모든 층이 있는 C 엔진 (gain = 1) — 공통 층의 값은 범위와 무관하다
    eng, W, b = run.load_state(state, cond)
    mm, y_all = run.input_rows(cond, "train")
    batches = [(np.asarray(mm[rows[a0:a0 + B]], np.float32), y_all[rows[a0:a0 + B]]) for a0 in range(0, len(rows), B)]
    diag = state_diagnostics(eng, W, b, batches, eta_e, kind="anchor")
    with torch.no_grad():
        outs = {k: [] for k in ("V1/L3", "V2/L3", "V4/L3", "IT/L3") if k in eng.keys}
        for xb, _yb in batches:
            rec = eng.forward(eng.tt.f(xb), record="outs")
            for k in outs:
                outs[k].append(eng.tt.to_np(rec["layers"][k]["out"]))
    outs_np = {k: np.concatenate(v) for k, v in outs.items()}
    adir = ensure_dir(run.dir / "diagnostics")
    if state == "INITIAL":
        save_npz(adir / "anchor_outputs_INITIAL.npz", {k.replace("/", "_"): v for k, v in outs_np.items()},
                 {"rows_sha256": sha256_array(rows), "state": state})
        change = {k: {"frozen_or_same": True} for k in outs_np}
    else:
        base, _m = load_npz(adir / "anchor_outputs_INITIAL.npz")
        change = {}
        for k in ("V1/L3", "V2/L3", "V4/L3", "IT/L3"):
            if k in outs_np:
                change[k] = output_change(base[k.replace("/", "_")], outs_np[k])
            else:
                change[k] = {"frozen": True, "rel_change_mean": 0.0, "cos_mean": 1.0, "note_ko": "이 조건에서 학습하지 않는 영역 (INITIAL 과 같다)"}
    out = {"state": state, "cond_engine": cond, "mask": list(eng.learn), "anchor_rows_sha256": sha256_array(rows), "n_anchor": int(len(rows)),
           "diag": diag, "output_change_vs_initial": change, "time_s": round(time.perf_counter() - t0, 2)}
    if state.startswith(CONDS[-1]) or state == "INITIAL":
        out["v1l2_filter"] = v1l2_filter_stats(eng, run.ctx["pre"]) if state != "INITIAL" else {"available": True, "note_ko": "INITIAL (모든 gain = 1)"}
    write_json(adir / f"anchor_{state}.json", out)
    run.release_engine(cond)
    run.add_time("diagnostics_s", time.perf_counter() - t0)
    return out


# ======================================================================
# 실행 하나 (run_<시각>/) 와 작업 스케줄러. 작업 ID 순서대로 진행하고 완료한 작업을 state.json 에 기록한다 (이어하기의 기준).
#   한 번에 한 조건 엔진만 장치에 올린다. 공통 고정 캐시는 디스크 memmap 으로 읽는다.
# ======================================================================
def plan_jobs(smoke: bool) -> list[dict[str, Any]]:
    J: list[dict[str, Any]] = []

    def add(jid: str, phase: str) -> None:
        J.append({"id": jid, "phase": phase, "status": "pending"})

    add("validate_input", "validate_input")
    add("cache:train", "cache")
    add("cache:dev", "cache")
    add("compare_v12", "cache")
    add("init_snapshot", "init")
    add("consistency", "check")
    for c in CONDS:
        add(f"train:{c}", "train")
    add("eval:INITIAL", "fixed_eval")
    for c in CONDS:
        add(f"eval:{c}", "fixed_eval")
    for c in CONDS:
        add(f"probe:{c}_BEST", "probes")
    for s in STATES:
        add(f"diag:{s}", "diagnostics")
    add("select_lock", "select_lock")
    add("test", "test")
    add("summary", "done")
    return J


def state_cond(state: str) -> str:
    for c in CONDS:
        if state in (f"{c}_BEST", f"{c}_LAST"):
            return c
    raise V14Error(f"조건 상태가 아니다: {state}")


def snapshot_sha(W: np.ndarray, b: np.ndarray, q: np.ndarray, thr: np.ndarray, hashes: dict[str, str]) -> str:
    """공통 초기 snapshot 의 해시: head W0·b0 + 전체 q·threshold + 구조 해시 + '모든 간선 res = 0' (gain 배열은 구조상 0 이라 저장하지 않는다)."""
    return sha256_text("|".join([sha256_array(np.asarray(W, np.float64), np.asarray(b, np.float64)),
                                 sha256_array(np.asarray(q, np.float32), np.asarray(thr, np.float32)),
                                 dumps({a: hashes[a] for a in AREAS}, indent=None), "all_edges_res=0"]))


def struct_estimates(ctx: dict[str, Any], S: dict[str, Any]) -> dict[str, Any]:
    """학습 전 화면에 보이는 계산 규모 추정 (측정값이 아니다): 조건별 ELL 칸·전치 칸·모델 상태 바이트·가장 큰 임시 버퍼."""
    specs = ctx["specs"]
    per: dict[str, dict[str, int]] = {}
    for k in ALL_KEYS:
        sp = specs[k]
        inv = np.zeros(sp.n, bool) if sp.missing is None else np.asarray(sp.missing, bool)
        F, srcs = 0, []
        for ptr, src, w in ((sp.a_ptr, sp.a_src, sp.a_w), (sp.b_ptr, sp.b_src, sp.b_w)):
            if len(src) == 0:
                continue
            fan = np.diff(ptr)
            K = np.ones(len(fan), np.int64)
            nz = fan > 0
            K[nz] = np.left_shift(1, np.ceil(np.log2(fan[nz])).astype(np.int64))
            F += int(K.sum())
            row = np.repeat(np.arange(len(fan), dtype=np.int64), fan)
            srcs.append(np.asarray(src, np.int64)[(np.asarray(w) != 0) & ~inv[row]])
        so = np.bincount(np.concatenate(srcs), minlength=sp.n_src) if srcs else np.zeros(sp.n_src, np.int64)
        KT = np.ones(len(so), np.int64)
        nz = so > 0
        KT[nz] = np.left_shift(1, np.ceil(np.log2(so[nz])).astype(np.int64))
        per[k] = {"F": F, "T": int(KT.sum()), "n": int(sp.n)}
    B = int(S["batch_size"])
    elem = max(1 << 16, int(int(S["compute"]["memory_mb"]) * 2 ** 20 / 16))
    out: dict[str, Any] = {"per_layer": per, "elem_budget": elem}
    for c in CONDS:
        keys = COND_LEARN[c]
        lo = ALL_KEYS.index(keys[0])
        st = sum(per[k]["F"] * 28 for k in keys) + sum(per[k]["T"] * 12 for k in keys if ALL_KEYS.index(k) > lo)
        bigF = max(per[k]["F"] for k in keys)
        big_k = max(keys, key=lambda k: per[k]["F"])
        if B * bigF <= elem:
            tmp = B * bigF * 4
        else:
            nbc = max(1, min(B, elem // (bigF + 1)))
            tmp = max(elem * 4, nbc * (bigF + 1) * 4)
        out[c] = {"state_bytes": int(st), "largest_layer": big_k, "largest_slots": int(bigF), "largest_temp_bytes": int(tmp),
                  "forward_gather_bytes": int(min(B * bigF, int(S["compute"]["max_gather_elements"])) * 4)}
    return out


class Run:
    def __init__(self, run_dir: Path, cfg: dict[str, Any], state: dict[str, Any]):
        self.dir, self.cfg, self.state = Path(run_dir), cfg, state
        self.S = cfg["settings"]
        self.seed = int(cfg["seed"])
        self.smoke = bool(cfg.get("smoke"))
        self.device: Any = None
        self.backend: dict[str, Any] = {}
        self.ctx: dict[str, Any] = {}
        self.mnist: Any = None
        self.cc: CommonCache | None = None
        self._engines: dict[str, Engine] = {}
        self._params: dict[str, dict[str, Any]] = {}
        self._memo: dict[str, Any] = {}
        self._feat_ok: set[str] = set()
        self._test_y: np.ndarray | None = None
        self.stop: StopFlag = _NULL_STOP
        self._t_mark: float | None = None

    # ---------------------------------------------------------------- 연결
    def attach(self, ctx: dict[str, Any], mnist: Any, device: Any) -> None:
        self.ctx, self.mnist, self.device = ctx, mnist, device
        self.backend = backend_id(device)
        self.cc = CommonCache(self)

    def split_rows(self, split: str) -> np.ndarray:
        if split == "test":
            return np.arange(len(self.ctx["split"]["test"]["idx"]), dtype=np.int64)
        return self.ctx["rows"][split]

    def labels(self, split: str) -> np.ndarray:
        if split == "test":
            if self._test_y is None or not self.test_unlocked():
                raise IntegrityError("test 라벨은 selection lock 과 test 검증 뒤에만 쓴다.")
            return self._test_y
        k = f"labels.{split}"
        if k not in self._memo:
            self._memo[k] = np.asarray(self.ctx["split"][split]["y"][self.split_rows(split)], np.int64)
        return self._memo[k]

    def test_unlocked(self) -> bool:
        if self.smoke:
            return False
        p = self.dir / "selection_lock.json"
        return p.is_file() and bool(self.state.get("lock_sha256")) and sha256_file(p) == self.state["lock_sha256"]

    def input_rows(self, cond: str, split: str) -> tuple[np.ndarray, np.ndarray]:
        """조건의 학습 입력 경계 캐시 (A: V2/L3, B: V1/L3, C: LGN) 와 같은 행 순서의 라벨. 학습하는 층의 초기 캐시는 거부한다."""
        return self.cc.open(COND_INPUT[cond], split, cond), self.labels(split)

    # ---------------------------------------------------------------- 엔진 (한 번에 하나)
    def _make_engine(self, keys: Sequence[str], learn: Sequence[str]) -> Engine:
        c, S = self.ctx, self.S
        tt = TT(self.device, torch.float32, int(S["compute"]["max_gather_elements"]))
        return Engine(tt, c["specs"], c["model"], c["q"], c["thr"], keys=keys, learn=learn, gain_min=float(S["gain_min"]),
                      gain_max=float(S["gain_max"]), memory_mb=int(S["compute"]["memory_mb"]))

    def cond_engine(self, cond: str) -> Engine:
        if cond in self._engines:
            return self._engines[cond]
        self.release_engine()
        t0 = time.perf_counter()
        eng = self._make_engine(COND_LEARN[cond], COND_LEARN[cond])
        if eng.n_learnable != self.ctx["edges_cond"][cond]:
            raise IntegrityError(f"{cond} 엔진의 유효 gain 수 {eng.n_learnable:,} 가 구조 계산 {self.ctx['edges_cond'][cond]:,} 와 다르다.")
        if eng.in_key != COND_INPUT[cond] or eng.learn != tuple(COND_LEARN[cond]):
            raise IntegrityError(f"{cond} 엔진의 입력 경계 {eng.in_key} 또는 학습 범위가 설계와 다르다.")
        self._engines[cond] = eng
        dt = time.perf_counter() - t0
        self.add_time("engine_build_s", dt)
        say(f"  {COND_SHORT[cond]} 엔진 ({COND_AREAS_KO[cond]} 학습 · 입력 {COND_INPUT[cond]}) 준비 {fmt_s(dt)} · 모델 상태 약 {fmt_bytes(eng.state_bytes())}")
        return eng

    def stem_engine(self) -> Engine:
        """공통 캐시용 고정 줄기 (V1·V2, gain = 1, 학습 없음 — 전치 묶음을 만들지 않는다)."""
        if "STEM" in self._engines:
            return self._engines["STEM"]
        self.release_engine()
        t0 = time.perf_counter()
        eng = self._make_engine(ALL_KEYS[:6], ())
        self._engines["STEM"] = eng
        self.add_time("engine_build_s", time.perf_counter() - t0)
        return eng

    def release_engine(self, name: str | None = None) -> None:
        names = list(self._engines) if name is None else [n for n in (name,) if n in self._engines]
        for n in names:
            del self._engines[n]
        if names:
            gc.collect()
            if self.device is not None and self.device.type == "cuda":
                torch.cuda.empty_cache()

    # ---------------------------------------------------------------- 시간·저장
    def add_time(self, bucket: str, sec: float) -> None:
        t = self.state.setdefault("time", {})
        t[bucket] = float(t.get(bucket, 0.0)) + float(sec)

    def save_state(self) -> None:
        with self.stop.critical():
            now = time.perf_counter()
            if self._t_mark is not None:
                self.add_time("wall_s", now - self._t_mark)
            self._t_mark = now
            self.state["seq"] = int(self.state.get("seq", 0)) + 1
            self.state["utc"] = utc_now()
            write_json(self.dir / "state.json", self.state)

    def results(self, key: str) -> dict[str, Any]:
        return self.state.setdefault("results", {}).setdefault(key, {})

    # ---------------------------------------------------------------- 표본 (학습 순열과 별도의 RNG)
    def anchor_rows(self) -> np.ndarray:
        """train 에서만 고른 클래스 균형 anchor (클래스마다 per_class 개). 순서 = 클래스 교대 (16 개 배치가 거의 균형)."""
        if "anchor" not in self._memo:
            y = self.labels("train")
            per_req = int(self.S["anchor"]["per_class"])
            counts = np.bincount(y, minlength=N_CLASSES)
            per = int(min(per_req, counts[counts > 0].min()))                 # 정규 실험·빠른 검사는 클래스마다 10 개 (아주 작은 입력에서만 줄어든다)
            if per < per_req:
                say(f"  [참고] train 의 가장 작은 클래스가 {per} 개뿐이라 anchor 를 클래스마다 {per} 개로 줄인다 (요청 {per_req}).")
            rng = np.random.default_rng([self.seed, int(self.S["anchor"]["rng_tag"]), 13])
            picks = [rng.permutation(np.flatnonzero(y == c))[:per] for c in range(N_CLASSES) if counts[c] > 0]
            rows = np.stack(picks, axis=1).reshape(-1).astype(np.int64)
            self._memo["anchor"] = rows
            sp = self.ctx["split"]["train"]
            src_rows = self.split_rows("train")[rows]
            ad = ensure_dir(self.dir / "diagnostics")
            p = ad / "anchor_ids.json"
            rec = {"format": "cortex_v14/anchor_ids/1", "rows_in_train_order": rows, "mnist_src": sp["src"][src_rows], "mnist_idx": sp["idx"][src_rows],
                   "labels": y[rows], "sha256": sha256_array(rows), "per_class": per, "per_class_requested": per_req,
                   "rng": f"default_rng([{self.seed}, {self.S['anchor']['rng_tag']}, 13])",
                   "note_ko": "train 에서만 고른 클래스 균형 고정 표본 (학습 순열 RNG 와 별도). 같은 표본으로 INITIAL 과 각 best 를 진단한다."}
            if not p.is_file() or read_json(p).get("sha256") != rec["sha256"]:
                write_json(p, rec)
        return self._memo["anchor"]

    def sampled_batches(self) -> list[np.ndarray]:
        if "sampled" not in self._memo:
            n = len(self.labels("train"))
            B = int(self.S["batch_size"])
            k = int(self.S["sampled"]["batches"])
            rng = np.random.default_rng([self.seed, int(self.S["sampled"]["rng_tag"]), 17])
            perm = rng.permutation(n)[:k * B]
            self._memo["sampled"] = [np.sort(perm[i * B:(i + 1) * B]).astype(np.int64) for i in range(int(math.ceil(len(perm) / B)))]
        return self._memo["sampled"]

    # ---------------------------------------------------------------- 상태 파라미터 (INITIAL · <조건>_BEST · <조건>_LAST)
    def initial_params(self) -> dict[str, Any]:
        if "INITIAL" in self._params:
            return self._params["INITIAL"]
        p = self.dir / "initial_state.npz"
        if not p.is_file():
            raise IntegrityError(f"공통 초기 상태 파일이 없다: {p}")
        arrays, meta = load_npz(p)
        meta = meta or {}
        W, b = np.asarray(arrays["W"], np.float64), np.asarray(arrays["b"], np.float64)
        q, thr = arrays["q"], arrays["threshold"]
        snap = snapshot_sha(W, b, q, thr, meta.get("struct_hash") or {})
        rec = self.results("init").get("snapshot_sha256")
        if snap != meta.get("snapshot_sha256") or (rec is not None and snap != rec):
            raise IntegrityError("initial_state.npz 의 해시가 기록과 다르다 (손상되었거나 바뀐 초기 상태).")
        if not (np.array_equal(q, self.ctx["q"]) and np.array_equal(thr, self.ctx["thr"])):
            raise IntegrityError("initial_state.npz 의 q·threshold 가 baseline frozen_stem 과 다르다.")
        out = {"W": W, "b": b, "gains": None, "snapshot_sha256": snap, "file": p.name, "meta": meta}
        self._params["INITIAL"] = out
        return out

    def state_params(self, state: str) -> dict[str, Any]:
        if state == "INITIAL":
            return self.initial_params()
        if state in self._params:
            return self._params[state]
        cond = state_cond(state)
        kind = "best" if state.endswith("_BEST") else "last"
        p = self.dir / COND_DIR[cond] / f"{kind}.npz"
        if not p.is_file():
            raise IntegrityError(f"{state} 상태 파일이 없다: {p}")
        arrays, meta = load_npz(p)
        res = self.results("main").get(cond) or {}
        expect = res.get("best_params_sha256" if kind == "best" else "last_params_sha256")
        if expect is None:
            raise IntegrityError(f"{state} 의 기록된 해시가 없다 ({cond} 학습이 끝나지 않았다).")
        out = {"W": np.asarray(arrays["W"], np.float64), "b": np.asarray(arrays["b"], np.float64),
               "gains": {k: v for k, v in arrays.items() if k.startswith("g.")}, "params_sha256": expect, "file": str(p.relative_to(self.dir)),
               "meta": meta}
        self._params[state] = out
        return out

    def load_state(self, state: str, cond: str | None = None) -> tuple[Engine, np.ndarray, np.ndarray]:
        """상태를 조건 엔진에 올리고 해시를 확인한다. INITIAL 은 cond 엔진 (gain = 1). 반환 (엔진, W, b)."""
        if state == "INITIAL":
            if cond is None:
                raise V14Error("INITIAL 을 올릴 엔진 범위가 필요하다.")
            eng = self.cond_engine(cond)
            eng.reset_gains()
            prm = self.initial_params()
            return eng, prm["W"], prm["b"]
        c = state_cond(state)
        eng = self.cond_engine(c)
        prm = self.state_params(state)
        eng.load_gain_arrays(prm["gains"], "g")
        if params_sha(prm["W"], prm["b"], eng.gains_sha()) != prm["params_sha256"]:
            raise IntegrityError(f"{state} 를 엔진에 올린 뒤 W·b·gain 해시가 학습 기록과 다르다.")
        fz = (self.results("main").get(c) or {}).get("frozen_sha256")
        if fz is not None and eng.frozen_sha() != fz:
            raise IntegrityError(f"{state}: 고정 파라미터 (q·threshold·w0·주소·동결 gain) 해시가 학습 기록과 다르다.")
        return eng, prm["W"], prm["b"]

    def state_id_sha(self, state: str) -> str:
        return self.initial_params()["snapshot_sha256"] if state == "INITIAL" else self.state_params(state)["params_sha256"]

    # ---------------------------------------------------------------- 고정 특징 (IT/L3, 판독기용; 선택 snapshot 을 완전히 동결한 뒤 만든다)
    def feature_dir(self, state: str) -> Path:
        return self.dir / "features" / state

    def feature_key(self, state: str, split: str) -> dict[str, Any]:
        cond = CONDS[0] if state == "INITIAL" else state_cond(state)
        return {"format": "cortex_v14/features/1", "state": state, "state_sha256": self.state_id_sha(state), "layer": "IT/L3", "split": split,
                "rows_sha256": sha256_array(self.split_rows(split)), "engine_scope": cond, "input_boundary": COND_INPUT[cond],
                "backend": self.backend, "batch": int(self.S["batch_size"])}

    def open_features(self, state: str, split: str) -> np.ndarray:
        d = self.feature_dir(state)
        man = read_json(d / "features.json") if (d / "features.json").is_file() else {}
        ent = (man.get("files") or {}).get(split) or {}
        p = d / f"IT_L3_{split}.npy"
        key = self.feature_key(state, split)
        if not ent or ent.get("key_sha256") != sha256_text(dumps(key, indent=None)) or not p.is_file():
            raise IntegrityError(f"{state} {split} IT/L3 특징이 없거나 키 (상태 해시·행·장치) 가 다르다.")
        if p.name + state not in self._feat_ok:
            if sha256_file(p) != ent.get("sha256"):
                raise IntegrityError(f"{p}: SHA256 이 기록과 다르다.")
            self._feat_ok.add(p.name + state)
        mm = np.load(p, mmap_mode="r")
        if mm.shape != (len(self.split_rows(split)), int(self.ctx["specs"]["IT/L3"].n)) or mm.dtype != np.float32:
            raise IntegrityError(f"{p}: 모양·형이 기록과 다르다.")
        return mm

    # ---------------------------------------------------------------- 진입
    def execute(self) -> None:
        with StopFlag() as stop:
            self.stop = stop
            self._t_mark = time.perf_counter()
            self.state.setdefault("events", []).append({"utc": utc_now(), "start_job": next((j["id"] for j in self.state["jobs"]
                                                                                              if j["status"] == "pending"), None),
                                                        "backend": backend_describe(self.device), "warnings": list(_DET_WARNINGS)})
            self.save_state()
            jobs = self.state["jobs"]
            for i, job in enumerate(jobs):
                if job["status"] != "pending":
                    continue
                self.state["phase"], self.state["current_job"] = job["phase"], job["id"]
                self.save_state()
                t0 = time.perf_counter()
                brief = self.run_job(job["id"])
                with stop.critical():
                    job["status"] = "done"
                    job["utc_done"] = utc_now()
                    job["seconds_last_session"] = round(time.perf_counter() - t0, 2)
                    if brief:
                        job["brief"] = brief
                    if _DET_WARNINGS:
                        self.state["determinism_warnings"] = list(_DET_WARNINGS)
                    self.save_state()
                if stop.requested and any(j["status"] == "pending" for j in jobs[i + 1:]):
                    raise Interrupted(f"작업 {job['id']} 를 마친 뒤 멈춤")
            self.state["phase"] = "done"
            self.state["current_job"] = None
            self.state["determinism_warnings"] = list(_DET_WARNINGS)
            self.save_state()
            self.release_engine()

    def run_job(self, jid: str) -> dict[str, Any] | None:
        kind, _, rest = jid.partition(":")
        if kind == "validate_input":
            return {"note": "실행을 만들 때 검증했다 (input_manifest.json)"}
        if kind == "cache":
            return self.job_cache(rest)
        if kind == "compare_v12":
            out = compare_v12_cache(self)
            self.state.setdefault("results", {})["v12_cache_compare"] = out
            write_json(ensure_dir(self.dir / "checks") / "v12_cache_compare.json", out)
            return {k: (v.get("status") if isinstance(v, dict) else v) for k, v in out.items() if k in ("available", "train", "dev")}
        if kind == "init_snapshot":
            return self.job_init_snapshot()
        if kind == "consistency":
            t0 = time.perf_counter()
            out = consistency_check(self)
            self.add_time("consistency_s", time.perf_counter() - t0)
            write_json(ensure_dir(self.dir / "checks") / "consistency_first_update.json", out)
            self.state.setdefault("results", {})["consistency"] = {k: v for k, v in out.items() if k != "rows"} | {
                "n_rows": len(out["rows"]), "n_bitwise": sum(1 for r in out["rows"] if r["bitwise"]),
                "max_rel": max((r["rel"] for r in out["rows"]), default=0.0), "file": "checks/consistency_first_update.json"}
            return {"all_ok": out["all_ok"], "all_bitwise": out["all_bitwise"]}
        if kind == "train":
            res = ConditionTrainer(self, rest).execute()
            self.results("main")[rest] = res
            self._params.pop(f"{rest}_BEST", None)
            self._params.pop(f"{rest}_LAST", None)
            return {k: res[k] for k in ("best_epoch", "best_dev_accuracy", "completed_epochs")}
        if kind == "eval":
            return self.job_eval(rest)
        if kind == "probe":
            return self.job_probe(rest)
        if kind == "diag":
            out = anchor_diagnostics(self, rest)
            self.results("diagnostics")[rest] = {"file": f"diagnostics/anchor_{rest}.json", "time_s": out["time_s"], "n_anchor": out["n_anchor"]}
            return {"time_s": out["time_s"]}
        if kind == "select_lock":
            return self.job_select_lock()
        if kind == "test":
            return self.job_test()
        if kind == "summary":
            return write_summary(self)
        raise V14Error(f"알 수 없는 작업 {jid}")

    # ---------------------------------------------------------------- 작업들
    def job_cache(self, split: str) -> dict[str, Any]:
        ent = self.cc.build(split)
        self.release_engine("STEM")
        return {"rows": ent["rows"], "sha256": {k: v["sha256"][:16] for k, v in ent["files"].items()}}

    def job_init_snapshot(self) -> dict[str, Any]:
        c = self.ctx
        W0, b0 = np.asarray(c["W0"], np.float64), np.asarray(c["b0"], np.float64)
        q, thr = np.asarray(c["q"], np.float32), np.asarray(c["thr"], np.float32)
        snap = snapshot_sha(W0, b0, q, thr, c["hashes"])
        rg = c["ranges"]
        meta = {"format": "cortex_v14/initial_state/1", "snapshot_sha256": snap, "seed": self.seed,
                "source": "baseline frozen_stem.npz (v12): q·threshold·W0·b0. 모든 피질 간선 res = 0 (γ = 1) — gain 배열은 구조상 0 이라 저장하지 않는다.",
                "frozen_stem_sha256": c["files"]["frozen_stem.npz"]["sha256"], "struct_hash": c["hashes"], "layer_ranges": rg,
                "q_thr_sha256_by_layer": {k: sha256_array(q[rg[k][0]:rg[k][1]], thr[rg[k][0]:rg[k][1]]) for k in ALL_KEYS},
                "valid_edges_by_layer": c["edges"], "learnable_gains_by_condition": c["edges_cond"],
                "note_ko": "세 조건은 이 snapshot 의 독립 복사본에서 출발한다. v12·v13 의 학습된 best gain·W 를 초기값으로 쓰지 않는다. "
                           "q·threshold 는 세 조건 모두 주 학습 내내 고정이다."}
        save_npz(self.dir / "initial_state.npz", {"W": W0, "b": b0, "q": q, "threshold": thr}, meta)
        self.results("init").clear()
        self.results("init").update(snapshot_sha256=snap, file_sha256=sha256_file(self.dir / "initial_state.npz"), utc=utc_now())
        self._params.pop("INITIAL", None)
        self.initial_params()
        say(f"  공통 초기 snapshot 저장: W0 [10,{W0.shape[1]}] · b0 [10] · q·threshold {len(q):,} · 모든 gain = 1 (해시 {snap[:16]}…)")
        return {"snapshot_sha256": snap}

    def _eval_state(self, state: str, cond: str, features: bool) -> dict[str, Any]:
        eng, W, b = self.load_state(state, cond)
        B = int(self.S["batch_size"])
        out: dict[str, Any] = {"engine_scope": cond, "state_sha256": self.state_id_sha(state)}
        fd = ensure_dir(self.feature_dir(state)) if features else None
        files: dict[str, Any] = {}
        for split in ("train", "dev"):
            mm, y = self.input_rows(cond, split)
            t0 = time.perf_counter()
            feat = None
            if features:
                feat = np.lib.format.open_memmap(fd / f"IT_L3_{split}.npy", mode="w+", dtype=np.float32, shape=(len(y), int(eng.dim)))
            out[split] = eval_rows(eng, mm, y, W, b, B, self.stop, f"{state} 고정 {split}", feat_out=feat)
            sync(eng.tt.dev)
            out[split]["time_s"] = round(time.perf_counter() - t0, 3)
            self.add_time("fixed_eval_s", time.perf_counter() - t0)
            if feat is not None:
                feat.flush()
                del feat
                p = fd / f"IT_L3_{split}.npy"
                key = self.feature_key(state, split)
                files[split] = {"file": p.name, "sha256": sha256_file(p), "bytes": int(p.stat().st_size), "key": key,
                                "key_sha256": sha256_text(dumps(key, indent=None))}
        if features:
            write_json(fd / "features.json", {"format": "cortex_v14/features/1", "state": state, "layer": "IT/L3", "files": files,
                                              "note_ko": "선택한 snapshot 을 완전히 동결한 뒤 같은 배치 크기로 만든 IT/L3 출력 (판독기 입력). 학습 중 특징은 저장하지 않는다."})
        return out

    def history(self, cond: str) -> list[dict[str, Any]]:
        """조건의 epoch 기록 (history.json; last.npz 와 같은 저장 단계에서 쓴다). 해시가 last 기록과 같아야 한다."""
        p = self.dir / COND_DIR[cond] / "history.json"
        if not p.is_file():
            return []
        h = read_json(p)
        ls = self.dir / COND_DIR[cond] / "last_state.json"
        if ls.is_file() and read_json(ls).get("params_sha256") != h.get("params_sha256"):
            raise IntegrityError(f"{p} 가 last_state.json 과 다른 저장 시점의 것이다.")
        return h.get("history") or []

    @staticmethod
    def _same_eval(a: dict[str, Any], b_: dict[str, Any], tol: float) -> dict[str, Any]:
        """같은 상태·같은 배치의 재평가 대조. 비트 일치가 기대값이고, 아니면 정확도 2 표본·CE 상대 tol 이내만 허용 (밖이면 호출한 쪽이 멈춘다)."""
        dacc = abs(float(a["accuracy"]) - float(b_["accuracy"]))
        dce = abs(float(a["ce"]) - float(b_["ce"]))
        return {"bitwise": dacc == 0.0 and dce == 0.0, "acc_diff": dacc, "ce_diff": dce,
                "ok": dacc <= 2.0 / max(1, int(a["n"])) + 1e-12 and dce <= tol * max(1.0, abs(float(a["ce"])))}

    def job_eval(self, which: str) -> dict[str, Any]:
        tol = float(self.S["tolerance"]["consistency_rel"])
        fx = self.results("fixed")
        if which == "INITIAL":
            say("\n[eval] INITIAL (공통 초기 상태, gain = 1) 고정 train/dev 재평가 + IT/L3 특징 — A 엔진 (입력 V2/L3 캐시)")
            r = self._eval_state("INITIAL", CONDS[0], features=True)
            chk = {}
            for c in CONDS:
                h0 = next((row for row in self.history(c) if row["epoch"] == 0), None)
                if h0 is not None:
                    chk[c] = self._same_eval(r["dev"], {"accuracy": h0["dev_accuracy"], "ce": h0["dev_ce"], "n": r["dev"]["n"]}, tol)
            r["epoch0_dev_vs_conditions"] = chk
            bad = [c for c, v in chk.items() if not v["ok"]]
            fx["INITIAL"] = r
            say(f"  INITIAL: train {fmt_pct(r['train']['accuracy'])} · CE {r['train']['ce']:.4f} | dev {fmt_pct(r['dev']['accuracy'])} · CE {r['dev']['ce']:.4f}"
                f" | 각 조건 epoch 0 dev 와 대조: " + " · ".join(f"{COND_SHORT[c]} {'같음' if v['bitwise'] else ('허용오차 안' if v['ok'] else '다름')}"
                                                             for c, v in chk.items()))
            if bad:
                raise IntegrityError(f"INITIAL dev 재평가가 {', '.join(bad)} 의 epoch 0 dev 와 다르다 (같은 초기 상태여야 한다).")
            return {"dev_accuracy": r["dev"]["accuracy"]}
        cond = which
        say(f"\n[eval] {cond} best (dev 선택) 고정 train/dev 재평가 + IT/L3 특징 · epoch {self.S['epochs']} 마지막 상태 고정 train/dev")
        main = self.results("main")[cond]
        rb = self._eval_state(f"{cond}_BEST", cond, features=True)
        rb["vs_selection_record"] = self._same_eval(rb["dev"], {"accuracy": main["best_dev_accuracy"], "ce": main["best_dev_ce"], "n": rb["dev"]["n"]}, tol)
        if not rb["vs_selection_record"]["ok"]:
            raise IntegrityError(f"{cond} best 의 dev 재평가가 선택 때 기록과 다르다 ({rb['vs_selection_record']}).")
        fx[f"{cond}_BEST"] = rb
        rl = self._eval_state(f"{cond}_LAST", cond, features=False)
        last_row = (self.history(cond) or [{}])[-1]
        rl["epoch"] = last_row.get("epoch")
        rl["vs_last_epoch_record"] = self._same_eval(rl["dev"], {"accuracy": last_row.get("dev_accuracy"), "ce": last_row.get("dev_ce"),
                                                                  "n": rl["dev"]["n"]}, tol)
        if not rl["vs_last_epoch_record"]["ok"]:
            raise IntegrityError(f"{cond} 마지막 상태의 dev 재평가가 마지막 epoch 기록과 다르다 ({rl['vs_last_epoch_record']}).")
        fx[f"{cond}_LAST"] = rl
        say(f"  {COND_SHORT[cond]} best (epoch {main['best_epoch']}): train {fmt_pct(rb['train']['accuracy'])} · CE {rb['train']['ce']:.4f} | "
            f"dev {fmt_pct(rb['dev']['accuracy'])} · CE {rb['dev']['ce']:.4f}   마지막 (epoch {rl['epoch']}): train {fmt_pct(rl['train']['accuracy'])} · "
            f"dev {fmt_pct(rl['dev']['accuracy'])}")
        return {"best_dev_accuracy": rb["dev"]["accuracy"], "last_dev_accuracy": rl["dev"]["accuracy"]}

    def probe_dir(self, state: str, layer: str = "IT/L3") -> Path:
        return self.dir / "probes" / state / layer.replace("/", "_")

    def job_probe(self, state: str) -> dict[str, Any]:
        P = self.S["probe"]
        X_tr, X_dv = self.open_features(state, "train"), self.open_features(state, "dev")
        fm = read_json(self.feature_dir(state) / "features.json")
        fkey = {"state": state, "state_sha256": self.state_id_sha(state), "layer": "IT/L3",
                "features_sha256": {s: fm["files"][s]["sha256"] for s in ("train", "dev")}, "standardize": "train z-score"}
        say(f"\n[probe] {state} IT/L3: d = {X_tr.shape[1]} → 10 (파라미터 {X_tr.shape[1] * 10 + 10:,}) · train {X_tr.shape[0]:,} · dev {X_dv.shape[0]:,} · "
            f"L-BFGS 수락 iteration ≤ {P['max_iter']} · full-train closure ≤ {P['max_evals']}")
        pr = LBFGSProbe(self, pid=f"probe:{state}:IT/L3", kind="probe", state=state, layer="IT/L3", out_dir=self.probe_dir(state), X_tr=X_tr,
                        y_tr=self.labels("train"), X_dv=X_dv, y_dv=self.labels("dev"), standardize=True, penalty=float(P["penalty"]), W0=None, b0=None,
                        feature_key=fkey)
        res = pr.execute()
        self.results("probes")[state] = res
        say(f"  → {res['termination']} · 수락 {res['accepted_iterations']} · closure {res['closures_computed']} | best it {res['best']['iteration']} "
            f"dev {fmt_pct(res['best']['dev_accuracy'])} · CE {res['best']['dev_ce']:.4f} | train {fmt_pct(res['best']['train_accuracy'])}")
        return {"termination": res["termination"], "best_dev_accuracy": res["best"]["dev_accuracy"]}

    def job_select_lock(self) -> dict[str, Any]:
        S = self.S
        lock: dict[str, Any] = {"format": "cortex_v14/selection_lock/1", "run": self.dir.name, "utc": utc_now(), "smoke_only": self.smoke,
                                "input_id": self.cfg["input"]["input_id"], "program_sha256": self.cfg["program_sha256"],
                                "settings": S, "settings_sha256": sha256_text(dumps(S, indent=None)), "struct_hash": self.ctx["hashes"],
                                "learn_masks": {c: list(COND_LEARN[c]) for c in CONDS}, "learnable_gains": self.ctx["edges_cond"],
                                "initial_snapshot_sha256": self.initial_params()["snapshot_sha256"], "states": {}, "main": {}, "probes": {},
                                "rule_ko": "모든 선택은 dev 로만 했다. 주 학습: dev 정확도 최대 → CE 최소 → 이른 epoch (epoch 0 포함). IT 판독기: 수락 상태의 "
                                           "dev 정확도 → penalty 제외 dev CE → 이른 iteration (초기 상태 포함). test 는 이 파일을 저장한 뒤에만 읽고 test 로 다시 고르지 않는다.",
                                "note_ko": "공식 MNIST test 는 기존 실험에서 이미 쓴 자료라 blind test 가 아니다. 이번 실행에서는 학습·선택에 쓰지 않았다."}
        for c in CONDS:
            r = self.results("main")[c]
            lock["main"][c] = {k: r.get(k) for k in ("best_epoch", "best_dev_accuracy", "best_dev_ce", "best_params_sha256", "completed_epochs",
                                                    "last_params_sha256", "frozen_sha256")}
            lock["main"][c]["perm_sha256_all_epochs"] = sha256_text(dumps(r.get("perm_sha256_by_epoch"), indent=None))
        lock["states"]["INITIAL"] = {"snapshot_sha256": self.initial_params()["snapshot_sha256"], "file": "initial_state.npz",
                                     "file_sha256": sha256_file(self.dir / "initial_state.npz"), "role_ko": "공통 출발점 (참고 상태, 선택 대상 아님)"}
        for c in CONDS:
            prm = self.state_params(f"{c}_BEST")
            lock["states"][f"{c}_BEST"] = {"params_sha256": prm["params_sha256"], "file": prm["file"], "file_sha256": sha256_file(self.dir / prm["file"])}
        for s, r in self.results("probes").items():
            lock["probes"][s] = {k: r.get(k) for k in ("layer", "best_head_sha256", "normalization_sha256", "feature_key_sha256", "termination")}
            lock["probes"][s].update(best_iteration=r["best"]["iteration"], dev_accuracy=r["best"]["dev_accuracy"], dev_ce=r["best"]["dev_ce"])
        p = self.dir / "selection_lock.json"
        with self.stop.critical():
            write_json(p, lock)
            self.state["lock_sha256"] = sha256_file(p)
            self.save_state()
        say(f"\n[select_lock] dev 선택 잠금: 조건 {len(lock['main'])} · 상태 {len(lock['states'])} · IT 판독기 {len(lock['probes'])} → {p}"
            + (" (SMOKE_ONLY: test 는 열지 않는다)" if self.smoke else " (test 는 이 뒤에만)"))
        return {"lock_sha256": self.state["lock_sha256"]}

    def _load_probe_head(self, state: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, str]:
        d = self.probe_dir(state)
        arrs, _m = load_npz(d / "best.npz")
        W, b = np.asarray(arrs["W"], np.float64), np.asarray(arrs["b"], np.float64)
        na, _nm = load_npz(d / "normalization.npz")
        mu, sigma = np.asarray(na["mu"], np.float64), np.asarray(na["sigma"], np.float64)
        return W, b, mu, np.maximum(sigma, float(self.S["probe"]["sigma_floor"])), sha256_array(W, b), sha256_text(sha256_array(mu) + sha256_array(sigma))

    def job_test(self) -> dict[str, Any]:
        tst = self.state.setdefault("test", {})
        if self.smoke:
            tst["skipped_ko"] = "SMOKE_ONLY: 빠른 동작 검사는 test 를 열지 않는다."
            say("\n[test] SMOKE_ONLY — test 를 열지 않는다 (선택 잠금까지 확인).")
            return {"skipped": "SMOKE_ONLY"}
        lock_p = self.dir / "selection_lock.json"
        if not self.test_unlocked():
            raise IntegrityError("selection_lock.json 이 없거나 바뀌었다 (test 를 읽지 않는다).")
        lock = read_json(lock_p)
        tst["attempts"] = int(tst.get("attempts", 0)) + 1
        tst.setdefault("attempt_utc", []).append(utc_now())
        self.save_state()                                                       # test 를 읽기 전에 시도 횟수를 남긴다 (중단 뒤 재계산 = 같은 snapshot 재평가)
        say("\n[test] 선택 잠금 확인 → MNIST test 체크섬·IDX·라벨·분할 대조 → test 공통 캐시 → 상태마다 test forward 한 번"
            + (" (같은 snapshot 재평가)" if tst["attempts"] > 1 else ""))
        t0 = time.perf_counter()
        chk = baseline_test_checks(self.ctx, self.mnist)
        self._test_y = np.asarray(self.ctx["test_y_split"], np.int64)
        tst["checks"] = chk["checks"]
        self.add_time("test_s", time.perf_counter() - t0)
        self.cc.build("test")
        self.release_engine("STEM")
        t1 = time.perf_counter()
        y = self.labels("test")
        B = int(self.S["batch_size"])
        out: dict[str, Any] = {"states": {}, "probes": {}, "lock_sha256": self.state["lock_sha256"], "n": int(len(y))}
        cdir = ensure_dir(self.dir / "confusion")
        for s in STATES:
            cond = CONDS[0] if s == "INITIAL" else state_cond(s)
            eng, W, b = self.load_state(s, cond)
            sha = self.state_id_sha(s)
            if sha != (lock["states"][s].get("params_sha256") or lock["states"][s].get("snapshot_sha256")):
                raise IntegrityError(f"{s} 의 해시가 선택 잠금과 다르다.")
            head = None
            if s in lock["probes"]:
                Wp, bp, mu, sig, hsha, nsha = self._load_probe_head(s)
                if hsha != lock["probes"][s]["best_head_sha256"] or nsha != lock["probes"][s]["normalization_sha256"]:
                    raise IntegrityError(f"{s} IT 판독기의 head·정규화 해시가 선택 잠금과 다르다.")
                head = (Wp, bp, mu, sig, EvalAcc())
            mm = self.cc.open(COND_INPUT[cond], "test", cond)
            main_acc = EvalAcc()
            with torch.no_grad():
                for a0, a1 in chunk_rows(len(y), B):
                    if self.stop.requested:
                        raise Interrupted("test 평가 도중 멈춤 (이어 갈 때 같은 snapshot 을 다시 평가한다)")
                    h_t = eng.forward(eng.tt.f(mm[a0:a1]))["h"]
                    h = eng.tt.to_np(h_t).astype(np.float64)
                    _z, p, logp = head_forward(W, b, h)
                    main_acc.add(p, logp, y[a0:a1])
                    if head is not None:
                        probe_head_eval(h_t, y[a0:a1], head[0], head[1], head[2], head[3], head[4], self.device)
            out["states"][s] = {"main_head": main_acc.result(), "state_sha256": sha, "engine_scope": cond}
            write_csv(cdir / f"test_{s}.csv", [{"true": k, **{f"pred_{j}": out["states"][s]["main_head"]["confusion"][k][j] for j in range(N_CLASSES)}}
                                               for k in range(N_CLASSES)], ["true"] + [f"pred_{j}" for j in range(N_CLASSES)])
            if head is not None:
                out["probes"][s] = head[4].result()
            say(f"  {s}: 원래 head test {fmt_pct(out['states'][s]['main_head']['accuracy'])} · CE {out['states'][s]['main_head']['ce']:.4f}"
                + (f" | IT 판독기 test {fmt_pct(out['probes'][s]['accuracy'])} · CE {out['probes'][s]['ce']:.4f}" if head is not None else ""))
        self.release_engine()
        self.add_time("test_s", time.perf_counter() - t1)
        out["re_evaluation"] = tst["attempts"] > 1
        out["utc"] = utc_now()
        tst["result"] = out
        write_json(self.dir / "test_results.json", out)
        return {"n": out["n"], "states": len(out["states"]), "probes": len(out["probes"])}


# ======================================================================
# 메뉴 5: 저장 상태 상세 진단 (사후 분석 — 기본 학습·selection_lock·기본 결과를 바꾸지 않는다; 결과는 run/detail/ 에만 쓴다)
#   ① V1/L3 · V2/L3 · IT/L3 층별 선형 판독 (INITIAL · A_BEST · B_BEST · C_BEST). 같은 snapshot 특징은 실제 gain 해시로 묶어 공유한다
#      (기본 구조에서는 V1: INITIAL=A=B, V2: INITIAL=A → 서로 다른 판독은 최대 9 개, 기본 IT 판독 3 개는 재사용).
#   ② 같은 snapshot·같은 작은 train anchor 배치에서 TRACE 후보 대 정확 CE 하강 방향 (gain-only 층별, head 포함 수치는 따로). 무학습 진단.
# ======================================================================
DETAIL_LAYERS = ("V1/L3", "V2/L3", "IT/L3")


def layer_gain_hash(arrays: dict[str, np.ndarray] | None, layer: str) -> str:
    """층 하나의 실제 gain 잔차 해시. 배열이 없거나 모두 0 이면 'zero' (gain = 1 과 같은 함수)."""
    if not arrays:
        return "zero"
    pre = f"g.{layer.replace('/', '.')}."
    ks = sorted(k for k in arrays if k.startswith(pre))
    if not ks or all(not np.any(arrays[k]) for k in ks):
        return "zero"
    h = hashlib.sha256()
    for k in ks:
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(arrays[k], np.float32).tobytes())
    return h.hexdigest()


def _ce(W: np.ndarray, b: np.ndarray, h: np.ndarray, y: np.ndarray) -> float:
    _z, _p, logp = head_forward(W, b, h)
    return float(-logp[np.arange(len(y)), y].mean())


def grad_compare(run: Any, state: str) -> dict[str, Any]:
    """같은 snapshot 에서 TRACE 후보 Δres (raw, 적용 전) 와 정확 ∂CE/∂res (min·ReLU·L6 자기/이웃 미분 포함, v13 관례) 비교. 적용하지 않는다."""
    S = run.S
    cond = CONDS[-1] if state == "INITIAL" else state_cond(state)
    eng, W, b = run.load_state(state, cond)
    rows = run.anchor_rows()[:int(S["detail"]["grad_samples"])]
    mm, y_all = run.input_rows(cond, "train")
    x_np = np.asarray(mm[rows], np.float32)
    y = np.asarray(y_all[rows], np.int64)
    n = len(y)
    eta_h, eta_e = float(S["eta_head"]), float(S["eta_edge"])
    before = eng.gains_sha()
    t0 = time.perf_counter()
    with torch.no_grad():
        rec = eng.forward(eng.tt.f(x_np), record="trace")
    h = eng.tt.to_np(rec["h"]).astype(np.float64)
    _z, p, logp = head_forward(W, b, h)
    ce0 = float(-logp[np.arange(n), y].mean())
    tgt = onehot(y, n)
    dz = tgt - p
    dW, db = eta_h * (dz.T @ h) / n, eta_h * dz.mean(axis=0)
    eng.route_back(rec, eng.tt.f(head_route_trace(W, h, dz)))
    del rec
    deltas = eng.trace_deltas(eta_e, n)
    t_trace = time.perf_counter() - t0
    out: dict[str, Any] = {"state": state, "engine_scope": cond, "mask": list(eng.learn), "rows_sha256": sha256_array(rows), "n": n,
                           "ce_before": ce0, "eta_head": eta_h, "eta_edge": eta_e, "time_trace_s": round(t_trace, 3),
                           "per_sample_graph": cond == CONDS[-1], "conventions": CONVENTIONS}
    t1 = time.perf_counter()
    try:
        ex = eng.exact_grads(eng.tt.f(x_np), W, b, y, per_sample=(cond == CONDS[-1]))
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        eng.clear_grads()
        gc.collect()
        if eng.tt.dev.type == "cuda":
            torch.cuda.empty_cache()
        out.update(status="not_run", reason_ko=f"정확 미분 그래프의 메모리가 부족하다 ({str(exc)[:200]}). 이 상태의 비교는 실행하지 않았다 (가짜 수치로 채우지 않는다).")
        return out
    out["time_exact_s"] = round(time.perf_counter() - t1, 3)
    out["exact_forward_h_max_abs_diff"] = float(np.abs(ex["h"] - h).max())
    gW = ((p - tgt).T @ h) / n
    gb = (p - tgt).mean(axis=0)
    acc: dict[str, np.ndarray] = {}
    for pp, d, g in zip(eng.learn_parts, deltas, ex["grads"]):
        if pp.valid_t is None:
            pp.valid_t = eng.tt.bool_(pp.valid_np)
        v = pp.valid_t
        dv = (d[v] if d is not None else torch.zeros_like(g[v])).double()
        gv = g[v].double()
        both = (dv != 0) & (gv != 0)
        st = torch.stack([(dv * gv).sum(), (dv * dv).sum(), (gv * gv).sum(), both.sum().double(), (both & (torch.sign(dv) == -torch.sign(gv))).sum().double(),
                          (dv != 0).sum().double(), (gv != 0).sum().double(), dv.new_tensor(float(dv.numel()))]).cpu().numpy()
        acc[pp.layer] = acc.get(pp.layer, np.zeros(8)) + st
    rows_l: list[dict[str, Any]] = []

    def summ(name: str, a: np.ndarray) -> dict[str, Any]:
        dot, dd, gg, both, agree, dnz, gnz, nn = (float(x) for x in a)
        den = math.sqrt(dd * gg)
        return {"layer": name, "n_gains": int(nn), "dot_grad_delta": dot, "pred_dCE_first_order": dot,
                "cos_delta_vs_neg_grad": (-dot / den) if den > 0 else None, "delta_norm": math.sqrt(dd), "grad_norm": math.sqrt(gg),
                "norm_ratio_vs_sgd_same_eta": (math.sqrt(dd) / (eta_e * math.sqrt(gg))) if gg > 0 else None,
                "sign_agree_frac": (agree / both) if both > 0 else None, "delta_nonzero_frac": dnz / max(1.0, nn), "grad_nonzero_frac": gnz / max(1.0, nn)}

    for L in eng.layers:
        if L.key in acc:
            rows_l.append(summ(L.key, acc[L.key]))
    tot = sum(acc.values(), np.zeros(8))
    gain_total = summ("gain_total", tot)
    hv_d = np.concatenate([dW.ravel(), db])
    hv_g = np.concatenate([gW.ravel(), gb])
    dot_h = float(hv_d @ hv_g)
    head = {"layer": "head", "n_params": int(hv_d.size), "dot_grad_delta": dot_h, "pred_dCE_first_order": dot_h,
            "cos_delta_vs_neg_grad": -dot_h / (np.linalg.norm(hv_d) * np.linalg.norm(hv_g)) if np.linalg.norm(hv_g) > 0 else None,
            "norm_ratio_vs_sgd_same_eta": float(np.linalg.norm(hv_d) / (eta_h * np.linalg.norm(hv_g))) if np.linalg.norm(hv_g) > 0 else None,
            "note_ko": "head 갱신 ΔW = η_head·(t − p)ᵀh/n 은 정확 CE gradient 의 음의 방향과 같다 (cos = 1 이 기대값). gain 정렬과 섞지 않는다."}
    num = -(eta_h * dot_h + eta_e * float(tot[0]))
    den = math.sqrt(float(hv_d @ hv_d) + float(tot[1])) * math.sqrt(eta_h ** 2 * float(hv_g @ hv_g) + eta_e ** 2 * float(tot[2]))
    both_all = {"layer": "head+gain", "dot_grad_delta": dot_h + float(tot[0]), "pred_dCE_first_order": dot_h + float(tot[0]),
                "cos_vs_same_eta_sgd_step": (num / den) if den > 0 else None,
                "note_ko": "비교 벡터 = 같은 η 의 SGD 한 걸음 (−η_head·∂CE/∂(W,b), −η_edge·∂CE/∂res). head 가 크면 이 값이 gain 오정렬을 가릴 수 있다."}
    saved = [(pp, pp.res) for pp in eng.learn_parts]
    try:
        todo = eng.propose(deltas)
        eng.commit(todo)
        with torch.no_grad():
            h1 = eng.tt.to_np(eng.forward(eng.tt.f(x_np))["h"]).astype(np.float64)
    finally:
        for pp, r in saved:
            pp.set_res(r)
    if eng.gains_sha() != before:
        raise IntegrityError("정확 미분 비교 뒤 gain 이 원래대로 돌아오지 않았다.")
    finite = {"ce_before": ce0, "ce_after_gain_only_step": _ce(W, b, h1, y), "ce_after_head_only_step": _ce(W + dW, b + db, h, y),
              "ce_after_full_step": _ce(W + dW, b + db, h1, y),
              "note_ko": "같은 16 표본에서 실제로 한 걸음 (gain 은 투영 포함) 적용한 뒤의 CE (진단 뒤 원래 상태로 되돌림). 1차 예측 (dot) 과 다를 수 있다."}
    for k in ("gain_only", "head_only", "full"):
        finite[f"actual_dCE_{k}"] = finite[f"ce_after_{k}_step"] - ce0
    out.update(status="ok", layers=rows_l, gain_total=gain_total, head=head, head_and_gain=both_all, finite_step=finite,
               note_ko="TRACE 는 L6 g 를 고정 배율로 쓰고 P 에 λ 를 곱하지 않는다. 정확 미분은 min·ReLU·L6 의 자기/이웃 미분을 포함한다 (q·threshold·주소 고정). "
                       "dot < 0 이나 작은 batch 결과만으로 장기 성능 개선을 보장하지 않는다.")
    run.release_engine()
    return out


class DetailRun:
    FORMAT = "cortex_v14/detail_state/1"

    def __init__(self, run: Any):
        self.run = run
        self.dir = run.dir / "detail"
        self.p = self.dir / "detail_state.json"
        self.st: dict[str, Any] = {}

    # ---------------------------------------------------------------- 특징 묶음 (실제 gain 해시)
    def feature_key(self, state: str, layer: str) -> dict[str, Any]:
        run = self.run
        arrays = None if state == "INITIAL" else run.state_params(state)["gains"]
        upto = ALL_KEYS[:ALL_KEYS.index(layer) + 1]
        qt = run.initial_params()["meta"]["q_thr_sha256_by_layer"]
        return {"format": "cortex_v14/detail_feature_key/1", "layer": layer, "input_id": run.cfg["input"]["input_id"],
                "struct_hash": {a: run.ctx["hashes"][a] for a in AREAS}, "q_thr_sha256": {L: qt[L] for L in upto},
                "gains_by_layer": {L: layer_gain_hash(arrays, L) for L in upto}}

    def make_groups(self) -> dict[str, list[dict[str, Any]]]:
        run = self.run
        basic = run.results("probes")
        out: dict[str, list[dict[str, Any]]] = {}
        for layer in DETAIL_LAYERS:
            g: dict[str, dict[str, Any]] = {}
            for s in STATES:
                k = self.feature_key(s, layer)
                ks = sha256_text(dumps(k, indent=None))
                g.setdefault(ks, {"layer": layer, "sha": ks, "key": k, "states": []})["states"].append(s)
            for grp in g.values():
                zero = all(v == "zero" for v in grp["key"]["gains_by_layer"].values())
                if layer != "IT/L3" and zero:
                    grp["source"] = {"kind": "cache", "layer": layer, "note_ko": "gain = 1 고정 줄기 공통 캐시 (같은 함수)"}
                elif layer == "IT/L3":
                    grp["source"] = {"kind": "basic", "state": grp["states"][0], "note_ko": "기본 고정 재평가 때 만든 IT/L3 특징"}
                else:
                    owner = next((s for s in grp["states"] if s != "INITIAL" and layer in COND_LEARN[state_cond(s)]), None)
                    if owner is None:
                        raise IntegrityError(f"{layer} 묶음 {grp['states']} 의 특징을 계산할 엔진이 없다.")
                    grp["source"] = {"kind": "detail", "owner": owner}
                grp["reuse_basic_probe"] = next((s for s in grp["states"] if layer == "IT/L3" and s in basic), None)
                grp["pid"] = f"dprobe:{layer}:{grp['sha'][:16]}"
            out[layer] = list(g.values())
            if len({grp["pid"] for grp in out[layer]}) != len(out[layer]):
                raise IntegrityError(f"{layer} 상세 판독 ID 가 겹친다 (특징 묶음 해시 충돌).")
        return out

    def plan(self) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        owners: dict[str, list[str]] = {}
        for layer, gl in self.st["groups"].items():
            for g in gl:
                if g["source"]["kind"] == "detail":
                    owners.setdefault(g["source"]["owner"], []).append(layer)
        for s in STATES:
            if s in owners:
                jobs.append({"id": f"dfeat:{s}", "layers": owners[s], "status": "pending"})
        for layer, gl in self.st["groups"].items():
            for g in gl:
                if g["reuse_basic_probe"] is None:
                    jobs.append({"id": g["pid"], "status": "pending"})
        for s in STATES:
            jobs.append({"id": f"dgrad:{s}", "status": "pending"})
        for j in ("dlock", "dtest", "dsummary"):
            jobs.append({"id": j, "status": "pending"})
        return jobs

    def _group(self, pid: str) -> dict[str, Any]:
        for gl in self.st["groups"].values():
            for g in gl:
                if g["pid"] == pid:
                    return g
        raise V14Error(f"알 수 없는 상세 판독 {pid}")

    def _save(self) -> None:
        with self.run.stop.critical():
            self.st["utc"] = utc_now()
            write_json(self.p, self.st)

    # ---------------------------------------------------------------- 특징 파일
    def feat_path(self, g: dict[str, Any], split: str) -> Path:
        return self.dir / "features" / g["sha"][:16] / f"{g['layer'].replace('/', '_')}_{split}.npy"

    def features(self, g: dict[str, Any], split: str) -> np.ndarray:
        run = self.run
        src = g["source"]
        if src["kind"] == "cache":
            return run.cc.open(g["layer"], split)
        if src["kind"] == "basic":
            return run.open_features(src["state"], split)
        p = self.feat_path(g, split)
        ent = ((self.st.get("features") or {}).get(g["sha"]) or {}).get(split) or {}
        if not p.is_file() or not ent or p.stat().st_size != ent.get("bytes") or sha256_file(p) != ent.get("sha256"):
            raise IntegrityError(f"상세 특징 {p} 가 없거나 기록과 다르다.")
        return np.load(p, mmap_mode="r")

    def job_features(self, state: str, layers: Sequence[str]) -> dict[str, Any]:
        run = self.run
        cond = state_cond(state)
        eng, _W, _b = run.load_state(state)
        grps = [g for L in layers for g in self.st["groups"][L] if g["source"]["kind"] == "detail" and g["source"]["owner"] == state]
        B = int(run.S["batch_size"])
        t0 = time.perf_counter()
        for split in ("train", "dev"):
            mm, y = run.input_rows(cond, split)
            outs = {}
            for g in grps:
                ensure_dir(self.feat_path(g, split).parent)
                outs[g["sha"]] = np.lib.format.open_memmap(self.feat_path(g, split), mode="w+", dtype=np.float32,
                                                            shape=(len(y), int(run.ctx["specs"][g["layer"]].n)))
            with torch.no_grad():
                for a0, a1 in chunk_rows(len(y), B):
                    if run.stop.requested:
                        raise Interrupted(f"상세 특징 ({state} {split}) 도중 멈춤 (이어 갈 때 이 작업을 다시 한다)")
                    rec = eng.forward(eng.tt.f(mm[a0:a1]), record="outs")
                    for g in grps:
                        outs[g["sha"]][a0:a1] = eng.tt.to_np(rec["layers"][g["layer"]]["out"])
            for g in grps:
                outs[g["sha"]].flush()
                p = self.feat_path(g, split)
                del outs[g["sha"]]
                self.st.setdefault("features", {}).setdefault(g["sha"], {})[split] = {"file": str(p.relative_to(run.dir)), "sha256": sha256_file(p),
                                                                                    "bytes": int(p.stat().st_size), "rows_sha256": sha256_array(run.split_rows(split)),
                                                                                    "backend": run.backend}
        run.release_engine()
        run.add_time("detail_features_s", time.perf_counter() - t0)
        return {"groups": [g["pid"] for g in grps], "time_s": round(time.perf_counter() - t0, 2)}

    def job_probe(self, pid: str) -> dict[str, Any]:
        run = self.run
        P = run.S["probe"]
        g = self._group(pid)
        X_tr, X_dv = self.features(g, "train"), self.features(g, "dev")
        fkey = {"group_sha256": g["sha"], "layer": g["layer"], "states": g["states"], "source": g["source"], "standardize": "train z-score"}
        say(f"\n[detail probe] {g['layer']} · 상태 {', '.join(g['states'])} (특징 공유) · d = {X_tr.shape[1]:,} → 10 · 출처 {g['source']['kind']}")
        pr = LBFGSProbe(run, pid=pid, kind="probe", state="+".join(g["states"]), layer=g["layer"],
                        out_dir=self.dir / "probes" / g["layer"].replace("/", "_") / g["sha"][:16], X_tr=X_tr, y_tr=run.labels("train"), X_dv=X_dv,
                        y_dv=run.labels("dev"), standardize=True, penalty=float(P["penalty"]), W0=None, b0=None, feature_key=fkey,
                        shared_states=g["states"])
        res = pr.execute()
        self.st.setdefault("probes", {})[pid] = res
        del pr, X_tr, X_dv                                                      # memmap 을 닫은 뒤 지운다 (Windows 는 열린 memmap 파일을 지우지 못한다)
        gc.collect()
        if g["source"]["kind"] == "detail":                                     # 큰 상세 특징은 판독기 뒤 지운다 (test 특징은 잠금 뒤 다시 계산)
            left = []
            for split in ("train", "dev"):
                try:
                    self.feat_path(g, split).unlink()
                except OSError:
                    left.append(self.feat_path(g, split).name)
            self.st.setdefault("features_released", []).append(g["sha"])
            if left:
                say(f"  [참고] 상세 특징 파일을 지우지 못했다 (직접 지워도 된다): {', '.join(left)}")
        say(f"  → {res['termination']} · best it {res['best']['iteration']} dev {fmt_pct(res['best']['dev_accuracy'])} · train {fmt_pct(res['best']['train_accuracy'])}")
        return {"termination": res["termination"], "best_dev_accuracy": res["best"]["dev_accuracy"]}

    def all_probes(self) -> list[dict[str, Any]]:
        """9 개 이하의 (층, 특징 묶음) 판독 결과 — 기본 IT 판독은 재사용으로 표시."""
        run = self.run
        rows = []
        for layer, gl in self.st["groups"].items():
            for g in gl:
                if g["reuse_basic_probe"] is not None:
                    r = run.results("probes").get(g["reuse_basic_probe"])
                    src = "기본 IT 판독 재사용"
                    tr = (((run.state.get("test") or {}).get("result") or {}).get("probes") or {}).get(g["reuse_basic_probe"])
                else:
                    r = (self.st.get("probes") or {}).get(g["pid"])
                    src = "상세 판독 (사후)"
                    tr = ((self.st.get("test") or {}).get("probes") or {}).get(g["pid"])
                if r is None:
                    continue
                rows.append({"layer": layer, "states": "+".join(g["states"]), "group_sha256": g["sha"][:16], "source": src, "features": g["source"]["kind"],
                             "dim": r["dim"], "train_accuracy": r["best"]["train_accuracy"], "train_ce": r["best"]["train_ce"],
                             "dev_accuracy": r["best"]["dev_accuracy"], "dev_ce": r["best"]["dev_ce"], "test_accuracy": (tr or {}).get("accuracy"),
                             "test_ce": (tr or {}).get("ce"), "termination": r["termination"], "accepted_iterations": r["accepted_iterations"],
                             "closures_computed": r["closures_computed"], "best_iteration": r["best"]["iteration"], "final_grad_inf": r["final"]["grad_inf"]})
        return rows

    def job_lock(self) -> dict[str, Any]:
        run = self.run
        post = bool(((run.state.get("test") or {}).get("result")))
        lock = {"format": "cortex_v14/detail_lock/1", "utc": utc_now(), "run": run.dir.name, "main_lock_sha256": run.state.get("lock_sha256"),
                "post_hoc_after_main_test": post, "program_sha256": run.cfg["program_sha256"], "probes": {},
                "groups": {L: [{"states": g["states"], "sha": g["sha"], "source": g["source"]["kind"]} for g in gl] for L, gl in self.st["groups"].items()},
                "rule_ko": "상세 판독기는 train 으로 학습하고 dev (정확도 → CE → 이른 iteration) 로 골랐다. test 는 이 파일 저장 뒤에만 읽는다.",
                "note_ko": ("기본 세 조건의 test 결과를 본 뒤 실행한 사후 탐색이다. " if post else "") +
                           "기존 selection_lock.json 과 기본 결과는 바꾸지 않았다."}
        for pid, r in (self.st.get("probes") or {}).items():
            lock["probes"][pid] = {k: r.get(k) for k in ("layer", "best_head_sha256", "normalization_sha256", "feature_key_sha256", "termination")}
            lock["probes"][pid].update(best_iteration=r["best"]["iteration"], dev_accuracy=r["best"]["dev_accuracy"])
        p = self.dir / "detail_lock.json"
        with run.stop.critical():
            write_json(p, lock)
            self.st["lock_sha256"] = sha256_file(p)
        return {"post_hoc": post, "probes": len(lock["probes"])}

    def job_test(self) -> dict[str, Any]:
        run = self.run
        if run.smoke:
            self.st["test"] = {"skipped_ko": "SMOKE_ONLY 실행 — test 를 열지 않는다."}
            return {"skipped": "SMOKE_ONLY"}
        if not run.test_unlocked():
            self.st["test"] = {"skipped_ko": "기본 selection_lock.json 이 없거나 바뀌어 test 를 열지 않는다."}
            return {"skipped": "no main lock"}
        lp = self.dir / "detail_lock.json"
        if not lp.is_file() or sha256_file(lp) != self.st.get("lock_sha256"):
            raise IntegrityError("detail_lock.json 이 없거나 바뀌었다 (상세 판독 test 를 읽지 않는다).")
        say("\n[detail test] 상세 판독기 test 평가 (사후 탐색 표시, 기본 결과는 그대로)")
        baseline_test_checks(run.ctx, run.mnist)
        run._test_y = np.asarray(run.ctx["test_y_split"], np.int64)
        run.cc.build("test")
        y = run.labels("test")
        B = int(run.S["batch_size"])
        res: dict[str, Any] = {}
        heads: dict[str, list[tuple[str, Any]]] = {}
        for pid in (self.st.get("probes") or {}):
            g = self._group(pid)
            d = self.dir / "probes" / g["layer"].replace("/", "_") / g["sha"][:16]
            arrs, _m = load_npz(d / "best.npz")
            na, _n = load_npz(d / "normalization.npz")
            mu, sg = np.asarray(na["mu"], np.float64), np.asarray(na["sigma"], np.float64)
            W, b = np.asarray(arrs["W"], np.float64), np.asarray(arrs["b"], np.float64)
            lk = read_json(lp)["probes"][pid]
            if sha256_array(W, b) != lk["best_head_sha256"] or sha256_text(sha256_array(mu) + sha256_array(sg)) != lk["normalization_sha256"]:
                raise IntegrityError(f"{pid} head·정규화 해시가 detail_lock 과 다르다.")
            prov = f"cache:{g['layer']}" if g["source"]["kind"] == "cache" else f"state:{g['states'][0] if g['source']['kind'] == 'basic' else g['source']['owner']}"
            heads.setdefault(prov, []).append((pid, (g["layer"], W, b, mu, np.maximum(sg, float(run.S["probe"]["sigma_floor"])), EvalAcc())))
        for prov, lst in heads.items():
            kind, _, what = prov.partition(":")
            if kind == "cache":
                mm = run.cc.open(what, "test")
                for a0, a1 in chunk_rows(len(y), 512):
                    for _pid, (_L, W, b, mu, sg, acc) in lst:
                        probe_head_eval(mm[a0:a1], y[a0:a1], W, b, mu, sg, acc, run.device)
            else:
                state = what
                cond = CONDS[0] if state == "INITIAL" else state_cond(state)
                eng, _W, _b = run.load_state(state, cond)
                mm = run.cc.open(COND_INPUT[cond], "test", cond)
                with torch.no_grad():
                    for a0, a1 in chunk_rows(len(y), B):
                        rec = eng.forward(eng.tt.f(mm[a0:a1]), record="outs")
                        for _pid, (L, W, b, mu, sg, acc) in lst:
                            probe_head_eval(rec["layers"][L]["out"], y[a0:a1], W, b, mu, sg, acc, run.device)
                run.release_engine()
            for pid, (_L, *_r, acc) in lst:
                res[pid] = acc.result()
        self.st["test"] = {"probes": res, "utc": utc_now(), "post_hoc": True, "n": int(len(y))}
        return {"probes": len(res)}

    def job_summary(self) -> dict[str, Any]:
        run = self.run
        prow = self.all_probes()
        write_csv(self.dir / "detail_probe_comparison.csv", prow)
        grow = []
        for s in STATES:
            r = (self.st.get("grad") or {}).get(s) or {}
            if r.get("status") != "ok":
                grow.append({"state": s, "layer": "-", "status": r.get("status"), "note": r.get("reason_ko")})
                continue
            for x in r["layers"] + [r["gain_total"], r["head"]]:
                grow.append({"state": s, "layer": x["layer"], "status": "ok", "cos_delta_vs_neg_grad": x.get("cos_delta_vs_neg_grad"),
                             "norm_ratio_vs_sgd_same_eta": x.get("norm_ratio_vs_sgd_same_eta"), "dot_grad_delta": x.get("dot_grad_delta"),
                             "sign_agree_frac": x.get("sign_agree_frac"), "delta_nonzero_frac": x.get("delta_nonzero_frac"),
                             "grad_nonzero_frac": x.get("grad_nonzero_frac"), "n": x.get("n_gains", x.get("n_params"))})
            hb = r["head_and_gain"]
            grow.append({"state": s, "layer": "head+gain", "status": "ok", "cos_delta_vs_neg_grad": hb["cos_vs_same_eta_sgd_step"],
                         "dot_grad_delta": hb["dot_grad_delta"]})
        write_csv(self.dir / "trace_vs_exact_gradient.csv", grow)
        L: list[str] = [f"상세 진단 (메뉴 5, 사후 분석) — {run.dir.name}   {utc_now()}", "",
                        "기본 학습·selection_lock.json·기본 결과는 바꾸지 않았다. 아래 판독기는 새 classifier 이며 원 모델 정확도가 아니다.", ""]
        L.append("[층별 선형 판독 — 같은 snapshot 특징은 실제 gain 해시로 묶음]")
        for r in prow:
            L.append(f"  {r['layer']:<6} {r['states']:<36} dev {fmt_pct(r['dev_accuracy'])} · CE {fmt_f(r['dev_ce'])}  train {fmt_pct(r['train_accuracy'])}  "
                     f"test {fmt_pct(r['test_accuracy'])}  ({r['source']}, {r['termination']}, it {r['accepted_iterations']})")
        L += ["", "[TRACE 후보 대 정확 CE 하강 방향 — 같은 16 개 train anchor, 적용하지 않음]"]
        for s in STATES:
            r = (self.st.get("grad") or {}).get(s) or {}
            if r.get("status") != "ok":
                L.append(f"  {s}: 실행하지 않음 — {r.get('reason_ko', '기록 없음')}")
                continue
            gt = r["gain_total"]
            L.append(f"  {s} (범위 {COND_SHORT[r['engine_scope']]}): gain 전체 cos {fmt_f(gt['cos_delta_vs_neg_grad'], 4)} · 노름비 {fmt_f(gt['norm_ratio_vs_sgd_same_eta'], 4)} · "
                     f"1차 예측 ΔCE {fmt_f(gt['dot_grad_delta'], 3)} · 실제 ΔCE (gain 한 걸음) {fmt_f(r['finite_step']['actual_dCE_gain_only'], 3)} | head cos "
                     f"{fmt_f(r['head']['cos_delta_vs_neg_grad'], 6)}")
            L.append("     층별 cos: " + " · ".join(f"{x['layer']} {fmt_f(x['cos_delta_vs_neg_grad'], 3)}" for x in r["layers"]))
        L += ["", "해석 주의: cos·dot 는 작은 batch 의 미소 방향 비교다. 유한한 갱신과 장기 학습 결과는 다를 수 있고, dot < 0 만으로 성능 개선을 보장하지 않는다.",
              "판독 정확도는 그 층 특징의 선형 판독 가능성 (이 예산·규칙) 이며 이론적 최대 정보량이 아니다."]
        if self.st.get("post_hoc"):
            L.append("이 상세 진단은 기본 test 결과를 본 뒤 실행되었다 (사후 탐색).")
        atomic_write_bytes(self.dir / "detail_summary_ko.txt", ("\n".join(L) + "\n").encode("utf-8"))
        return {"probes": len(prow)}

    # ---------------------------------------------------------------- 실행
    def execute(self) -> None:
        run = self.run
        if (run.state.get("phase") != "done"):
            raise V14Error("상세 진단은 기본 실행 (메뉴 1·2) 이 끝난 run 폴더에서만 한다 (INITIAL·A/B/C best 가 필요하다).")
        ensure_dir(self.dir)
        if self.p.is_file():
            self.st = read_json(self.p)
            if self.st.get("format") != self.FORMAT or self.st.get("program_sha256") != run.cfg["program_sha256"]:
                raise IntegrityError(f"{self.p} 는 이 소스로 만든 상세 진단 상태가 아니다.")
        else:
            self.st = {"format": self.FORMAT, "program_sha256": run.cfg["program_sha256"], "created_utc": utc_now(),
                       "post_hoc": bool(((run.state.get("test") or {}).get("result")))}
            self.st["groups"] = self.make_groups()
            self.st["jobs"] = self.plan()
            self._save()
        n_new = sum(1 for j in self.st["jobs"] if j["id"].startswith("dprobe:"))
        n_all = sum(len(gl) for gl in self.st["groups"].values())
        say(f"\n[상세 진단] 서로 다른 (층, 특징) 판독 {n_all} 개 (새로 학습 {n_new} · 기본 IT 재사용 {n_all - n_new}) · 정확 미분 비교 {len(STATES)} 상태"
            + (" · 기본 test 결과를 본 뒤의 사후 탐색" if self.st.get("post_hoc") else ""))
        for L, gl in self.st["groups"].items():
            say(f"  {L}: " + " | ".join(f"{'='.join(g['states'])} ({g['source']['kind']})" for g in gl))
        with StopFlag() as stop:
            run.stop = stop
            for job in self.st["jobs"]:
                if job["status"] != "pending":
                    continue
                t0 = time.perf_counter()
                jid = job["id"]
                if jid.startswith("dfeat:"):
                    brief = self.job_features(jid.split(":", 1)[1], job["layers"])
                elif jid.startswith("dprobe:"):
                    brief = self.job_probe(jid)
                elif jid.startswith("dgrad:"):
                    s = jid.split(":", 1)[1]
                    say(f"\n[detail grad] {s}: TRACE 후보 대 정확 ∂CE/∂res (train anchor {run.S['detail']['grad_samples']} 개)")
                    r = grad_compare(run, s)
                    self.st.setdefault("grad", {})[s] = r
                    write_json(ensure_dir(self.dir / "grad") / f"{s}.json", r)
                    brief = {"status": r.get("status")}
                    if r.get("status") == "ok":
                        say(f"  gain cos {fmt_f(r['gain_total']['cos_delta_vs_neg_grad'], 4)} · head cos {fmt_f(r['head']['cos_delta_vs_neg_grad'], 6)} · "
                            f"정확 미분 {fmt_s(r['time_exact_s'])}")
                elif jid == "dlock":
                    brief = self.job_lock()
                elif jid == "dtest":
                    brief = self.job_test()
                else:
                    brief = self.job_summary()
                with stop.critical():
                    job["status"] = "done"
                    job["seconds"] = round(time.perf_counter() - t0, 2)
                    job["brief"] = brief
                    self._save()
                if stop.requested:
                    raise Interrupted(f"상세 진단 작업 {jid} 뒤 멈춤 (메뉴 5 로 이어 간다)")
            run.release_engine()
        say(f"\n상세 진단 완료: {self.dir / 'detail_summary_ko.txt'}")


# ======================================================================
# 결과 정리: epoch_metrics.csv · main_comparison.csv · layer_diagnostics.csv · probe_comparison.csv · timing.json · summary_ko.txt · figures/
#   실제로 계산한 값만 쓴다. 해석은 '관측 결과 / 가능한 설명 / 아직 검증되지 않은 가설' 로 나눈다.
# ======================================================================
EPOCH_COLS = ("cond", "short", "epoch", "train_ce_running", "train_accuracy_running", "train_n", "dev_accuracy", "dev_ce", "new_best", "best_epoch",
              "best_dev_accuracy_so_far", "upd_W_l2_mean", "gain_changed", "gain_ge_1pct", "gain_ge_10pct", "gain_at_min", "gain_at_max",
              "epoch_train_s", "epoch_dev_s", "cum_train_s", "cum_dev_s", "cum_train_dev_s", "samples_per_s", "batch_s_mean", "perm_sha256", "utc")


def _histories(run: Any) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for c in CONDS:
        p = run.dir / COND_DIR[c] / "history.json"
        if p.is_file():
            with contextlib.suppress(Exception):
                out[c] = read_json(p).get("history") or []
    return out


def write_epochs_csv(run: Any) -> None:
    rows = []
    for c, hist in _histories(run).items():
        for r in hist:
            rr = {k: r.get(k) for k in EPOCH_COLS}
            rr["short"] = COND_SHORT[c]
            rr["cum_train_dev_s"] = (r.get("cum_train_s") or 0.0) + (r.get("cum_dev_s") or 0.0)
            for k, v in (r.get("upd_by_layer") or {}).items():
                rr[f"applied_rms.{k}"] = v.get("applied_rms")
                rr[f"applied_nonzero_frac.{k}"] = v.get("applied_nonzero_frac")
            for k, v in (r.get("gain_by_layer") or {}).items():
                rr[f"gain_mean.{k}"] = v.get("mean")
                rr[f"gain_ge_1pct_frac.{k}"] = v["n_ge_1pct"] / max(1, v["n"])
                rr[f"gain_at_bound_frac.{k}"] = (v["n_at_min"] + v["n_at_max"]) / max(1, v["n"])
            rows.append(rr)
    cols = list(EPOCH_COLS) + [f"{m}.{k}" for m in ("applied_rms", "applied_nonzero_frac", "gain_mean", "gain_ge_1pct_frac", "gain_at_bound_frac")
                               for k in ALL_KEYS]
    write_csv(run.dir / "epoch_metrics.csv", rows, cols)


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
    if a is None or b is None:
        return "-"
    return f"{100.0 * (float(a) - float(b)):+.2f}%p"


def equal_time_compare(hist: dict[str, list[dict[str, Any]]]) -> dict[str, Any] | None:
    """추가 학습 없이 로그만으로: 가장 빨리 끝난 조건의 (학습 + dev 평가) 누적 시간 T* 이하에서 마지막으로 완료한 epoch 과 그때까지의 best dev.
    epoch 사이를 보간하지 않는다. 공통 준비 (캐시·검증) 시간은 넣지 않고 따로 보고한다."""
    tot = {c: (h[-1].get("cum_train_s") or 0.0) + (h[-1].get("cum_dev_s") or 0.0) for c, h in hist.items() if h}
    if len(tot) < 2:
        return None
    tstar = min(tot.values())
    out: dict[str, Any] = {"t_star_s": tstar, "t_star_cond": min(tot, key=tot.get), "total_train_dev_s": tot, "by_cond": {},
                           "note_ko": "같은 실제 운용 시간 (캐시 허용, 이 PC·장치) 비교다. 같은 계산량의 알고리즘 비교가 아니며 epoch 사이를 보간하지 않는다."}
    for c, h in hist.items():
        ok = [r for r in h if (r.get("cum_train_s") or 0.0) + (r.get("cum_dev_s") or 0.0) <= tstar * (1 + 1e-9) + 1e-9]
        if not ok:
            out["by_cond"][c] = {"epoch": None}
            continue
        best = None
        for r in ok:
            if better(r["dev_accuracy"], r["dev_ce"], best):
                best = {"epoch": r["epoch"], "dev_accuracy": r["dev_accuracy"], "dev_ce": r["dev_ce"]}
        out["by_cond"][c] = {"epoch": ok[-1]["epoch"], "best_epoch_within": best["epoch"], "best_dev_accuracy_within": best["dev_accuracy"],
                             "best_dev_ce_within": best["dev_ce"], "time_s": (ok[-1].get("cum_train_s") or 0.0) + (ok[-1].get("cum_dev_s") or 0.0)}
    return out


def fairness_record(run: Any) -> dict[str, Any]:
    m = run.results("main")
    conds = [c for c in CONDS if c in m]
    if not conds:
        return {}
    perms = {c: m[c].get("perm_sha256_by_epoch") or {} for c in conds}
    common = sorted(set.intersection(*(set(p) for p in perms.values())), key=int) if perms else []
    return {"conditions": conds, "initial_snapshot_equal": len({m[c].get("initial_snapshot_sha256") for c in conds}) == 1,
            "start_head_equal": len({m[c].get("start_head_sha256") for c in conds}) == 1,
            "perm_equal_all_epochs": all(len({perms[c][e] for c in conds}) == 1 for e in common), "epochs_compared": len(common),
            "samples_seen": {c: m[c].get("samples_seen") for c in conds},
            "note_ko": "세 조건이 같은 공통 초기 snapshot · 같은 head 시작값 · epoch 마다 같은 순열 (같은 미니배치 ID) 을 썼는지 대조했다. "
                       "학습률·epoch 이 같다는 것은 같은 총 갱신량이나 같은 계산량을 뜻하지 않는다 (학습 파라미터 수와 경로가 다르다)."}


def _diag(run: Any, state: str) -> dict[str, Any] | None:
    p = run.dir / "diagnostics" / f"anchor_{state}.json"
    return read_json(p) if p.is_file() else None


def _collect(run: Any) -> dict[str, Any]:
    R = run.state.get("results") or {}
    test = (run.state.get("test") or {}).get("result") or {}
    hist = _histories(run)
    main = R.get("main") or {}
    fixed = R.get("fixed") or {}
    probes = R.get("probes") or {}
    diags = {s: _diag(run, s) for s in STATES}
    rows = []
    T = run.state.get("time") or {}
    ini = fixed.get("INITIAL") or {}
    rows.append({"cond": "INITIAL", "short": "-", "learn_areas": "없음 (공통 출발점)", "input_boundary": "V2/L3 (A 엔진)", "learnable_gains": 0,
                 "head_params": N_CLASSES * int(run.ctx["specs"]["IT/L3"].n) + N_CLASSES, "best_epoch": 0,
                 "fixed_best_train_accuracy": (ini.get("train") or {}).get("accuracy"), "fixed_best_train_ce": (ini.get("train") or {}).get("ce"),
                 "best_dev_accuracy": (ini.get("dev") or {}).get("accuracy"), "best_dev_ce": (ini.get("dev") or {}).get("ce"),
                 "best_test_accuracy": (((test.get("states") or {}).get("INITIAL") or {}).get("main_head") or {}).get("accuracy"),
                 "best_test_ce": (((test.get("states") or {}).get("INITIAL") or {}).get("main_head") or {}).get("ce"), "smoke_only": run.smoke})
    eqt = equal_time_compare(hist)
    for c in CONDS:
        r = main.get(c) or {}
        fb, fl = fixed.get(f"{c}_BEST") or {}, fixed.get(f"{c}_LAST") or {}
        ts = (((test.get("states") or {}).get(f"{c}_BEST") or {}).get("main_head") or {})
        pr = probes.get(f"{c}_BEST") or {}
        pt = (test.get("probes") or {}).get(f"{c}_BEST") or {}
        h = hist.get(c) or []
        hb = next((x for x in h if x["epoch"] == r.get("best_epoch")), {})
        tm = r.get("time") or {}
        mem = r.get("memory") or {}
        spd = [x["samples_per_s"] for x in h if x.get("samples_per_s")]
        bt = [x["batch_s_mean"] for x in h if x.get("batch_s_mean")]
        nlearn = run.ctx["edges_cond"][c]
        rows.append({"cond": c, "short": COND_SHORT[c], "learn_areas": COND_AREAS_KO[c], "input_boundary": COND_INPUT[c], "learnable_gains": nlearn,
                     "head_params": N_CLASSES * int(run.ctx["specs"]["IT/L3"].n) + N_CLASSES, "completed_epochs": r.get("completed_epochs"),
                     "best_epoch": r.get("best_epoch"),
                     "fixed_best_train_accuracy": (fb.get("train") or {}).get("accuracy"), "fixed_best_train_ce": (fb.get("train") or {}).get("ce"),
                     "best_dev_accuracy": (fb.get("dev") or {}).get("accuracy", r.get("best_dev_accuracy")), "best_dev_ce": (fb.get("dev") or {}).get("ce", r.get("best_dev_ce")),
                     "best_test_accuracy": ts.get("accuracy"), "best_test_ce": ts.get("ce"), "last_epoch": fl.get("epoch"),
                     "last_train_accuracy": (fl.get("train") or {}).get("accuracy"), "last_train_ce": (fl.get("train") or {}).get("ce"),
                     "last_dev_accuracy": (fl.get("dev") or {}).get("accuracy"), "last_dev_ce": (fl.get("dev") or {}).get("ce"),
                     "gain_changed_at_best": hb.get("gain_changed"), "gain_changed_frac_at_best": (hb.get("gain_changed") or 0) / max(1, nlearn) if hb else None,
                     "gain_ge_1pct_at_best": hb.get("gain_ge_1pct"), "gain_ge_10pct_at_best": hb.get("gain_ge_10pct"),
                     "gain_at_bound_at_best": (hb.get("gain_at_min") or 0) + (hb.get("gain_at_max") or 0) if hb else None,
                     "train_s": tm.get("train_s"), "dev_eval_s": tm.get("dev_s"), "train_dev_s": (tm.get("train_s") or 0.0) + (tm.get("dev_s") or 0.0),
                     "save_s": T.get(f"{COND_SHORT[c]}_save_s"), "samples_per_s_mean": float(np.mean(spd)) if spd else None,
                     "batch_s_mean": float(np.mean(bt)) if bt else None,
                     "fixed_eval_s": sum((fb.get(s) or {}).get("time_s") or 0.0 for s in ("train", "dev")) + sum((fl.get(s) or {}).get("time_s") or 0.0 for s in ("train", "dev")),
                     "probe_s": pr.get("time_s"), "cuda_peak_allocated_bytes": mem.get("cuda_peak_allocated_bytes"),
                     "cuda_peak_reserved_bytes": mem.get("cuda_peak_reserved_bytes"), "cpu_peak_rss_bytes_process": mem.get("cpu_peak_rss_bytes"),
                     "model_state_bytes": r.get("state_bytes"), "probe_termination": pr.get("termination"),
                     "probe_dev_accuracy": (pr.get("best") or {}).get("dev_accuracy"), "probe_dev_ce": (pr.get("best") or {}).get("dev_ce"),
                     "probe_train_accuracy": (pr.get("best") or {}).get("train_accuracy"), "probe_test_accuracy": pt.get("accuracy"), "probe_test_ce": pt.get("ce"),
                     "equal_time_epoch": ((eqt or {}).get("by_cond") or {}).get(c, {}).get("epoch"),
                     "equal_time_best_dev_accuracy": ((eqt or {}).get("by_cond") or {}).get(c, {}).get("best_dev_accuracy_within"),
                     "smoke_only": run.smoke})
    return {"rows": rows, "hist": hist, "main": main, "fixed": fixed, "probes": probes, "test": test, "diags": diags, "equal_time": eqt,
            "fair": fairness_record(run)}


def _flat_layer(kind: str, cond: str, state: str, epoch: Any, k: str, r: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row = {"kind": kind, "cond": cond, "state": state, "epoch": epoch, "layer": k}
    for kk, v in r.items():
        if isinstance(v, (int, float, bool)) or v is None:
            row[kk] = v
    if extra:
        row.update(extra)
    return row


def write_csvs(run: Any, d: dict[str, Any]) -> None:
    write_csv(run.dir / "main_comparison.csv", d["rows"], list(dict.fromkeys(k for r in d["rows"] for k in r)))
    lrows: list[dict[str, Any]] = []
    for c, hist in d["hist"].items():
        for r in hist:
            sm = r.get("sampled") or {}
            for k, v in (sm.get("layers") or {}).items():
                lrows.append(_flat_layer("sampled", c, "", r["epoch"], k, v, {"n_samples": sm.get("n_samples")}))
            for k, v in (r.get("upd_by_layer") or {}).items():
                lrows.append(_flat_layer("epoch_applied_update", c, "", r["epoch"], k, v))
    for s, dg in d["diags"].items():
        if not dg:
            continue
        ch = dg.get("output_change_vs_initial") or {}
        for k, v in (dg["diag"].get("layers") or {}).items():
            ex = {"n_samples": dg["diag"].get("n_samples")}
            if k in ch and isinstance(ch[k], dict):
                ex.update(out_rel_change_mean=ch[k].get("rel_change_mean"), out_cos_mean=ch[k].get("cos_mean"))
            lrows.append(_flat_layer("anchor", dg.get("cond_engine", ""), s, "", k, v, ex))
    fixed = ["kind", "cond", "state", "epoch", "layer", "learn", "n_samples"]
    cols = fixed + sorted({k for r in lrows for k in r if k not in fixed})
    write_csv(run.dir / "layer_diagnostics.csv", lrows, cols)
    prow = []
    for s, r in d["probes"].items():
        tst = (d["test"].get("probes") or {}).get(s) or {}
        fx = d["fixed"].get(s) or {}
        mh = (((d["test"].get("states") or {}).get(s) or {}).get("main_head") or {})
        prow.append({"state": s, "layer": r["layer"], "dim": r["dim"], "n_params": r["n_params"], "termination": r["termination"],
                     "accepted_iterations": r["accepted_iterations"], "closures_computed": r["closures_computed"], "best_iteration": r["best"]["iteration"],
                     "best_is_final": r.get("best_is_final"), "probe_train_accuracy": r["best"]["train_accuracy"], "probe_train_ce": r["best"]["train_ce"],
                     "probe_objective": r["best"]["objective"], "probe_dev_accuracy": r["best"]["dev_accuracy"], "probe_dev_ce": r["best"]["dev_ce"],
                     "probe_test_accuracy": tst.get("accuracy"), "probe_test_ce": tst.get("ce"), "head_train_accuracy": (fx.get("train") or {}).get("accuracy"),
                     "head_dev_accuracy": (fx.get("dev") or {}).get("accuracy"), "head_dev_ce": (fx.get("dev") or {}).get("ce"),
                     "head_test_accuracy": mh.get("accuracy"), "head_test_ce": mh.get("ce"), "final_grad_inf": r["final"]["grad_inf"],
                     "n_constant_features": (r.get("normalization") or {}).get("n_constant"), "budget_max_iter": r["budget"]["max_iter"],
                     "budget_max_evals": r["budget"]["max_evals"], "time_s": r["time_s"], "smoke_only": run.smoke})
    write_csv(run.dir / "probe_comparison.csv", prow, list(dict.fromkeys(k for r in prow for k in r)) if prow else ["state"])
    cdir = ensure_dir(run.dir / "confusion")
    for s in STATES:
        fx = d["fixed"].get(s) or {}
        conf = (fx.get("dev") or {}).get("confusion")
        if conf:
            write_csv(cdir / f"dev_{s}.csv", [{"true": k, **{f"pred_{j}": conf[k][j] for j in range(N_CLASSES)}} for k in range(N_CLASSES)],
                      ["true"] + [f"pred_{j}" for j in range(N_CLASSES)])


def write_timing(run: Any, d: dict[str, Any]) -> dict[str, Any]:
    T = dict(run.state.get("time") or {})
    out = {"format": "cortex_v14/timing/1", "utc": utc_now(), "buckets_s": T,
           "common_preparation_s": {k: T.get(k) for k in ("input_s", "cache_s", "engine_build_s", "consistency_s")},
           "by_condition": {}, "jobs": [{k: j.get(k) for k in ("id", "status", "seconds_last_session", "utc_done")} for j in run.state.get("jobs") or []],
           "equal_time": d["equal_time"], "memory_note_ko": "CPU 최고 RSS 는 프로세스 전체의 지금까지 최고값이다 (조건별로 되돌릴 수 없다). CUDA 값은 조건 시작 때 초기화한 조건별 최고값.",
           "eta_note_ko": "남은 시간 추정은 각 조건의 처음 20 배치 측정 뒤에만 보였다 (C 의 처음 배치 전에는 C 의 시간을 단정하지 않았다)."}
    for r in d["rows"]:
        if r["cond"] in CONDS:
            out["by_condition"][r["cond"]] = {k: r.get(k) for k in ("train_s", "dev_eval_s", "train_dev_s", "save_s", "samples_per_s_mean", "batch_s_mean",
                                                                     "fixed_eval_s", "probe_s", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes",
                                                                     "cpu_peak_rss_bytes_process", "model_state_bytes")}
            out["by_condition"][r["cond"]]["chunk_log"] = (run.results("main").get(r["cond"]) or {}).get("chunk_log")
    write_json(run.dir / "timing.json", out)
    return out


# ---------------------------------------------------------------------- 그림 (선택; Matplotlib 이 없으면 건너뛴다)
SERIES = {CONDS[0]: "#257de0", CONDS[1]: "#f47230", CONDS[2]: "#00b894"}      # 조건 고정 색 (검증한 범주 팔레트 1~3 번; 색 = 조건)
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
    rc = {"font.family": kf} if kf else {}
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
        items = [(x, y, t) for x, y, t in items if y is not None and not (isinstance(y, float) and math.isnan(y))]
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
        p = fdir / name
        fig.savefig(p, facecolor=SURFACE)
        plt.close(fig)
        made.append(p.name)

    hist = d["hist"]
    with plt.rc_context(rc):
        if hist:
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150, facecolor=SURFACE)
            for ax, key, lab in ((axes[0], "dev_accuracy", T("dev 정확도 (%)", "dev accuracy (%)")), (axes[1], "dev_ce", "dev CE")):
                style(ax)
                ends = []
                for c in CONDS:
                    h = hist.get(c) or []
                    if not h:
                        continue
                    xs = [r["epoch"] for r in h]
                    ys = [(100.0 if key == "dev_accuracy" else 1.0) * r[key] for r in h]
                    ax.plot(xs, ys, color=SERIES[c], linewidth=1.0, label=f"{COND_SHORT[c]} {COND_AREAS_KO[c]}")
                    be = (d["main"].get(c) or {}).get("best_epoch")
                    if be is not None:
                        yb = next(((100.0 if key == "dev_accuracy" else 1.0) * r[key] for r in h if r["epoch"] == be), None)
                        if yb is not None:
                            ax.plot([be], [yb], marker="o", markersize=4.5, color=SERIES[c], markeredgecolor=SURFACE, markeredgewidth=1.0, linestyle="none")
                    ends.append((xs[-1], ys[-1], COND_SHORT[c]))
                x0, x1 = ax.get_xlim()
                ax.set_xlim(x0, x1 + 0.08 * (x1 - x0))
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
            for c in CONDS:
                h = hist.get(c) or []
                if not h:
                    continue
                xs = [((r.get("cum_train_s") or 0.0) + (r.get("cum_dev_s") or 0.0)) / 60.0 for r in h]
                ys = [100.0 * r["dev_accuracy"] for r in h]
                ax.plot(xs, ys, color=SERIES[c], linewidth=1.0, marker="o", markersize=3, markeredgecolor=SURFACE, markeredgewidth=0.6,
                        label=f"{COND_SHORT[c]} {COND_AREAS_KO[c]}")
                ends.append((xs[-1], ys[-1], COND_SHORT[c]))
            x0, x1 = ax.get_xlim()
            ax.set_xlim(x0, x1 + 0.08 * (x1 - x0))
            end_labels(ax, ends)
            ax.set_xlabel(T("누적 학습 + dev 평가 시간 (분, 이 PC)", "cumulative train + dev time (min, this PC)"))
            ax.set_ylabel(T("dev 정확도 (%)", "dev accuracy (%)"))
            ax.set_title(T("시간 대비 dev 정확도 (공통 캐시 준비 시간 제외)", "dev accuracy vs time (shared cache time excluded)"), color=INK, fontsize=10, loc="left")
            ax.legend(frameon=False, fontsize=8, labelcolor=INK)
            save(fig, "dev_accuracy_vs_time.png")
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=150, facecolor=SURFACE)
            xs = list(range(len(ALL_KEYS)))
            for ax, what in zip(axes, ("rms", "gain")):
                style(ax)
                for c in CONDS:
                    h = hist.get(c) or []
                    if len(h) < 2:
                        continue
                    if what == "rms":
                        vals = []
                        for k in ALL_KEYS:
                            v = [r["upd_by_layer"][k]["applied_rms"] for r in h[1:] if k in (r.get("upd_by_layer") or {})]
                            vals.append(float(np.mean(v)) if v else np.nan)
                    else:
                        last = h[-1].get("gain_by_layer") or {}
                        vals = [100.0 * last[k]["n_ge_1pct"] / max(1, last[k]["n"]) if k in last else np.nan for k in ALL_KEYS]
                    if all(np.isnan(vals)):
                        continue
                    ax.plot(xs, vals, color=SERIES[c], linewidth=1.0, marker="o", markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1.0,
                            label=f"{COND_SHORT[c]} {COND_AREAS_KO[c]}")
                ax.set_xticks(xs)
                ax.set_xticklabels(ALL_KEYS, rotation=40, ha="right", fontsize=7)
                if what == "rms":
                    ax.set_yscale("log")
                    ax.set_ylabel(T("실제 적용 Δres RMS (epoch 평균)", "applied Δres RMS (epoch mean)"))
                    ax.set_title(T("층별 실제 갱신 크기", "applied update size by layer"), color=INK, fontsize=10, loc="left")
                else:
                    ax.set_ylabel(T("|γ − 1| ≥ 1% 인 유효 gain (%)", "gains with |γ−1| ≥ 1% (%)"))
                    ax.set_title(T(f"층별 gain 변화 (epoch {h[-1]['epoch'] if h else '-'})", "gain change by layer (last epoch)"), color=INK, fontsize=10, loc="left")
            axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
            save(fig, "layer_update_and_gain_change.png")
        rows = [r for r in d["rows"] if r["cond"] in CONDS and r.get("probe_dev_accuracy") is not None]
        if rows:
            split = "test" if any(r.get("best_test_accuracy") is not None for r in rows) else "dev"
            fig, ax = plt.subplots(figsize=(7, 2.8), dpi=150, facecolor=SURFACE)
            style(ax)
            ys = list(range(len(rows)))[::-1]
            for yv, r in zip(ys, rows):
                a = r.get(f"best_{split}_accuracy")
                pa = r.get(f"probe_{split}_accuracy")
                if a is None or pa is None:
                    continue
                ax.plot([100 * a, 100 * pa], [yv, yv], color=AXIS, linewidth=1.0, zorder=1)
                ax.plot([100 * a], [yv], marker="o", markersize=6, color=SERIES[r["cond"]], markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=2,
                        linestyle="none")
                ax.plot([100 * pa], [yv], marker="o", markersize=6, markerfacecolor=SURFACE, markeredgecolor=SERIES[r["cond"]], markeredgewidth=1.6, zorder=2,
                        linestyle="none")
            ax.set_yticks(ys)
            ax.set_yticklabels([f"{r['short']} {r['learn_areas']}" for r in rows], fontsize=8)
            ax.set_xlabel(T(f"{split} 정확도 (%) — 채운 점 = 원래 head, 빈 점 = IT/L3 새 판독기", f"{split} accuracy (%) — filled = original head, open = IT/L3 probe"))
            ax.set_title(T("원래 head 와 IT 판독기 (판독기는 새 classifier)", "original head vs IT probe (probe = new classifier)"), color=INK, fontsize=10, loc="left")
            save(fig, "head_vs_probe.png")
    return made


# ---------------------------------------------------------------------- 한국어 요약
def interpretations(run: Any, d: dict[str, Any]) -> list[str]:
    rows = {r["cond"]: r for r in d["rows"]}
    A, B, C = CONDS
    sp = "test" if rows.get(A, {}).get("best_test_accuracy") is not None else "dev"
    L = ["[관측 결과] (이번 실행에서 계산한 값)"]
    for c in CONDS:
        r = rows.get(c) or {}
        L.append(f"  · {COND_SHORT[c]} ({COND_AREAS_KO[c]}, gain {r.get('learnable_gains', 0):,}): best epoch {r.get('best_epoch')} · dev {fmt_pct(r.get('best_dev_accuracy'))} "
                 f"(CE {fmt_f(r.get('best_dev_ce'))})" + (f" · test {fmt_pct(r.get('best_test_accuracy'))} (CE {fmt_f(r.get('best_test_ce'))})" if sp == "test" else "")
                 + f" · 마지막 epoch dev {fmt_pct(r.get('last_dev_accuracy'))} · 학습+dev {fmt_s(r.get('train_dev_s') or 0.0)}")
    for c in (B, C):
        if rows.get(c) and rows.get(A):
            L.append(f"  · {COND_SHORT[c]} − A: dev {_pp(rows[c].get('best_dev_accuracy'), rows[A].get('best_dev_accuracy'))}"
                     + (f" · test {_pp(rows[c].get('best_test_accuracy'), rows[A].get('best_test_accuracy'))}" if sp == "test" else "")
                     + f" · IT 판독기 dev {_pp(rows[c].get('probe_dev_accuracy'), rows[A].get('probe_dev_accuracy'))}")
    for c in CONDS:
        r = rows.get(c) or {}
        if r.get("probe_dev_accuracy") is not None:
            L.append(f"  · {COND_SHORT[c]} IT/L3 새 판독기 − 원래 head: dev {_pp(r.get('probe_dev_accuracy'), r.get('best_dev_accuracy'))}"
                     + (f" · test {_pp(r.get('probe_test_accuracy'), r.get('best_test_accuracy'))}" if sp == "test" else ""))
    dg = d["diags"]
    for c in CONDS:
        x = dg.get(f"{c}_BEST")
        if not x:
            continue
        lay = x["diag"]["layers"]
        ch = x.get("output_change_vs_initial") or {}
        parts = []
        for k in ("V1/L2", "V2/L2", "V4/L2", "IT/L2"):
            if k in lay and lay[k].get("learn"):
                parts.append(f"{k} gain≥1% {fmt_pct(lay[k].get('gain_ge_1pct_frac'))} · 상쇄 {fmt_f(lay[k].get('trace_sign_cancel'), 3)}")
        chs = [f"{k} 상대변화 {fmt_f((ch.get(k) or {}).get('rel_change_mean'), 3)}" for k in ("V1/L3", "V2/L3", "V4/L3", "IT/L3")
               if isinstance(ch.get(k), dict) and not ch[k].get("frozen")]
        L.append(f"  · {COND_SHORT[c]} best anchor 진단: " + (" | ".join(parts) if parts else "-") + (" | 출력 " + ", ".join(chs) if chs else ""))
    eq = d.get("equal_time")
    if eq:
        L.append(f"  · 같은 실제 시간 비교 (T* = {fmt_s(eq['t_star_s'])}, {COND_SHORT[eq['t_star_cond']]} 의 전체 학습+dev 시간): "
                 + " · ".join((f"{COND_SHORT[c]} epoch {v.get('epoch')} 까지 best dev {fmt_pct(v.get('best_dev_accuracy_within'))}" if v.get("epoch") is not None
                               else f"{COND_SHORT[c]} T* 안에 끝난 epoch 없음") for c, v in eq["by_cond"].items()))
    L += ["", "[가능한 설명] (위 관측과 맞을 수 있는 후보 — 이 실행만으로 원인을 확정하지 않는다)"]
    rA, rC = rows.get(A) or {}, rows.get(C) or {}
    if rA.get("best_dev_accuracy") is not None and rC.get("best_dev_accuracy") is not None:
        if rC["best_dev_accuracy"] < rA["best_dev_accuracy"]:
            L.append("  · C 가 A 보다 낮다면 후보: 초기 V1/V2 특징의 변화 (anchor 출력 상대변화·V1/L2 필터 진단), raw TRACE 의 신용 할당이 앞 영역에서 정확 미분과 "
                     "다른 방향일 가능성 (메뉴 5 의 정확 미분 비교로 확인), 같은 η 에서 층마다 다른 실제 갱신 규모, head 가 바뀐 특징을 따라가지 못한 것 "
                     "(IT 판독기와 원래 head 의 차), 고정 구조 (q·threshold·주소) 제약. V1 학습 자체가 항상 해롭다는 뜻은 아니다.")
        elif rC["best_dev_accuracy"] > rA["best_dev_accuracy"]:
            L.append("  · C 가 A 보다 높다면 후보: 앞 영역 gain 이 하위 특징을 과제에 맞게 바꾼 효과, 더 많은 학습 파라미터, 갱신 규모 차이. "
                     "이것이 raw TRACE 가 정확한 오차 미분을 한다는 뜻은 아니다.")
        else:
            L.append("  · A 와 C 의 best dev 정확도가 같다. CE·test·판독기 결과를 함께 본다.")
    L.append("  · IT 판독기가 원래 head 보다 높으면 '최종 표현의 선형 판독 가능성' 에 비해 기존 head 가 덜 최적화된 상태일 수 있다 (판독기는 새 classifier 다).")
    L.append("  · 앞 영역의 gain 변화 비율이 작거나 부호 상쇄가 크면, 교정이 앞 영역에 도달해도 실제 연결 갱신으로 덜 이어진 것일 수 있다.")
    L += ["", "[아직 검증되지 않은 가설] (이 실행은 한 seed 의 짝지은 비교다)",
          "  · 차이가 seed·분할을 바꿔도 유지되는가 (반복 실행 없음).",
          "  · 같은 계산량이나 학습률 조정 (층별 정규화 등) 에서도 같은 순서인가 (이번 실험은 같은 η 만 썼다).",
          "  · 앞 영역에서 TRACE 방향과 정확 CE 하강 방향의 정렬이 학습 내내 비슷한가 (메뉴 5 는 저장 상태 몇 개만 본다).",
          "  · V1 필터의 ON/OFF·위상 대칭 변화가 성능 변화의 원인인가 (진단은 상관만 보인다)."]
    return L


def write_summary(run: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    write_epochs_csv(run)
    d = _collect(run)
    write_csvs(run, d)
    tim = write_timing(run, d)
    figs = make_figures(run, d)
    st, cfg, S = run.state, run.cfg, run.S
    fair = d["fair"]
    test_ok = bool(d["test"])
    L: list[str] = [f"TRACE 학습 범위 비교 결과 요약 ({PROGRAM} {VERSION})", f"실행 폴더: {run.dir}", f"작성: {utc_now()}"]
    if run.smoke:
        L += ["", "*** SMOKE_ONLY — 빠른 동작 검사 (작은 실제 MNIST 부분집합, test 미사용). 정규 실험 결과와 섞지 않는다. ***"]
    L += ["", "[설정]",
          f"  epoch {S['epochs']} · 배치 {S['batch_size']} · η_head {S['eta_head']} · η_edge {S['eta_edge']} · γ ∈ [{S['gain_min']}, {S['gain_max']}] · seed {run.seed} (한 seed 짝지은 비교)",
          f"  train {len(run.labels('train')):,} · dev {len(run.labels('dev')):,}" + ("" if run.smoke else " · test 10,000 (선택 잠금 뒤)"),
          f"  장치 {cfg['backend'].get('device_type')} · PyTorch {cfg['backend'].get('torch')} · NumPy {cfg['backend'].get('numpy')} · 소스 SHA256 {cfg['program_sha256'][:16]}…",
          "  학습률·epoch·배치·순열·초기 상태가 같다는 것은 같은 총 갱신량이나 같은 계산량을 뜻하지 않는다 (학습 파라미터 수가 다르다).", "",
          "[공정성 대조]",
          f"  공통 초기 snapshot 같음: {fair.get('initial_snapshot_equal')} · head 시작값 같음: {fair.get('start_head_equal')} · "
          f"epoch 순열 같음 ({fair.get('epochs_compared')} epoch): {fair.get('perm_equal_all_epochs')} · 본 표본 수 {fair.get('samples_seen')}"]
    cons = (st.get("results") or {}).get("consistency") or {}
    if cons:
        L.append(f"  같은 첫 배치 대조 (A·B·C 공통 V4/IT·head·gain 후보, B·C 의 V2, 캐시 대 직접 순방향): {cons.get('n_rows')} 항목 · 비트 일치 {cons.get('n_bitwise')} · "
                 f"최대 상대 차 {fmt_f(cons.get('max_rel'), 3)} · 허용 {cons.get('tolerance_rel')}")
    v12 = (st.get("results") or {}).get("v12_cache_compare") or {}
    if v12:
        L.append("  기존 v12 V2 캐시 대조: " + (" · ".join(f"{s} {v12[s].get('status')}" for s in ("train", "dev") if isinstance(v12.get(s), dict))
                                         if v12.get("available") else str(v12.get("note_ko"))))
    L += ["", "[주 결과 — 고정 best 재평가 (원래 head) · epoch 마지막 상태]"]
    hdr = ["조건", "학습 영역", "gain 수", "best ep", "train", "dev", "dev CE"] + (["test", "test CE"] if test_ok else []) + ["마지막 dev", "IT 판독 dev"] + \
          (["IT 판독 test"] if test_ok else []) + ["학습+dev 시간"]
    tab = []
    for r in d["rows"]:
        row = [r["cond"] if r["cond"] == "INITIAL" else f"{r['short']} {r['cond']}", r["learn_areas"], f"{r['learnable_gains']:,}", r.get("best_epoch"),
               fmt_pct(r.get("fixed_best_train_accuracy")), fmt_pct(r.get("best_dev_accuracy")), fmt_f(r.get("best_dev_ce"))]
        if test_ok:
            row += [fmt_pct(r.get("best_test_accuracy")), fmt_f(r.get("best_test_ce"))]
        row += [fmt_pct(r.get("last_dev_accuracy")), fmt_pct(r.get("probe_dev_accuracy"))]
        if test_ok:
            row += [fmt_pct(r.get("probe_test_accuracy"))]
        row += [fmt_s(r["train_dev_s"]) if r.get("train_dev_s") else "-"]
        tab.append(row)
    L += _table(hdr, tab)
    L += ["  · epoch 중 train 정확도는 서로 다른 상태에서 모은 진행 평균이라 표의 train 은 고정 best 를 다시 평가한 값이다.",
          "  · IT 판독기는 best IT/L3 146 차원에 새로 학습한 선형 softmax (train z-score, L-BFGS) 다. 원 모델 정확도가 아니다."]
    eq = d.get("equal_time")
    if eq:
        L += ["", "[같은 실제 시간 비교 — 로그만 사용, 보간 없음]", f"  T* = {fmt_s(eq['t_star_s'])} ({COND_SHORT[eq['t_star_cond']]} 의 전체 학습+dev 시간)"]
        for c, v in eq["by_cond"].items():
            if v.get("epoch") is None:
                L.append(f"  {COND_SHORT[c]}: T* 안에 끝난 epoch 이 없다 (epoch 0 의 dev 평가 시간만으로 T* 를 넘음)")
                continue
            L.append(f"  {COND_SHORT[c]}: T* 안 마지막 완료 epoch {v.get('epoch')} · 그때까지 best dev {fmt_pct(v.get('best_dev_accuracy_within'))} (epoch {v.get('best_epoch_within')})")
        L.append("  " + eq["note_ko"])
    L += ["", "[시간·메모리]"]
    cp = tim["common_preparation_s"]
    L.append("  공통 준비: " + " · ".join(f"{k} {fmt_s(v)}" for k, v in cp.items() if v) + " (세 조건이 함께 쓰는 비용, 조건별 시간에 넣지 않음)")
    for c, v in tim["by_condition"].items():
        mem = []
        if isinstance(v.get("cuda_peak_allocated_bytes"), int):
            mem.append(f"CUDA 최고 할당 {fmt_bytes(v['cuda_peak_allocated_bytes'])} · 예약 {fmt_bytes(v['cuda_peak_reserved_bytes'])}")
        if isinstance(v.get("cpu_peak_rss_bytes_process"), int):
            mem.append(f"CPU 최고 RSS (프로세스) {fmt_bytes(v['cpu_peak_rss_bytes_process'])}")
        else:
            mem.append("CPU 최고 RSS unavailable")
        L.append(f"  {COND_SHORT[c]}: 학습 {fmt_s(v.get('train_s') or 0)} · dev 평가 {fmt_s(v.get('dev_eval_s') or 0)} · {fmt_f(v.get('samples_per_s_mean'), 1)} 표본/초 · "
                 f"배치 {fmt_f(v.get('batch_s_mean'), 4)} 초 · 모델 상태 {fmt_bytes(v.get('model_state_bytes') or 0)} · " + " · ".join(mem))
    Tb = st.get("time") or {}
    L.append(f"  고정 재평가 {fmt_s(Tb.get('fixed_eval_s', 0))} · 판독기 {fmt_s(Tb.get('probe_s', 0))} · 진단 {fmt_s(Tb.get('diagnostics_s', 0))} · "
             f"test {fmt_s(Tb.get('test_s', 0))} · 전체 경과 (저장 기준) {fmt_s(Tb.get('wall_s', 0))}")
    dC = d["diags"].get(f"{CONDS[2]}_BEST") or {}
    f1 = dC.get("v1l2_filter") or {}
    if f1.get("available") and f1.get("weight_cosine_vs_initial"):
        L += ["", "[C 의 V1/L2 필터 진단 (anchor 시점 best, 재정규화하지 않음)]",
              f"  수신 뉴런별 실효 가중치 cosine (초기 대비): 평균 {fmt_f(f1['weight_cosine_vs_initial'].get('mean'), 5)} · 최소 {fmt_f(f1['weight_cosine_vs_initial'].get('min'), 5)}",
              f"  ON/OFF 쌍 |w_on + w_off| 상대 잔여: 평균 {fmt_f((f1.get('onoff_pair_residual_rel') or {}).get('mean'), 5)} · 최대 {fmt_f((f1.get('onoff_pair_residual_rel') or {}).get('max'), 5)}",
              f"  ON 합/Σ|w|: 평균 {fmt_f((f1.get('on_sum_rel') or {}).get('mean'), 5)} · OFF 합/Σ|w|: 평균 {fmt_f((f1.get('off_sum_rel') or {}).get('mean'), 5)}",
              "  " + f1.get("note_ko", "")]
    L += [""] + interpretations(run, d)
    L += ["", "[주의]",
          "  · 공식 MNIST test 는 기존 실험에서 이미 쓴 자료라 blind test 가 아니다. 이번 실행에서는 selection_lock.json 저장 전에 test 를 학습·선택에 쓰지 않았다.",
          "  · 한 seed 의 결과다. 장치·라이브러리 판이 다르면 비트 단위로 같지 않을 수 있다.",
          f"  · 결정성 경고: {len(st.get('determinism_warnings') or [])} 건 (state.json)."]
    L += ["", "[파일]", "  main_comparison.csv · epoch_metrics.csv · layer_diagnostics.csv · probe_comparison.csv · timing.json · selection_lock.json · "
                        "test_results.json · confusion/ · diagnostics/ · checks/ · cond_*/ (last.npz · best.npz · history.json)"
          + (" · figures/ (" + ", ".join(figs) + ")" if figs else " · (Matplotlib 없음: 그림 생략)")]
    atomic_write_bytes(run.dir / "summary_ko.txt", ("\n".join(L) + "\n").encode("utf-8"))
    run.add_time("summary_s", time.perf_counter() - t0)
    return {"figures": figs, "rows": len(d["rows"])}


# ======================================================================
# 실행 만들기 · 이어하기 · 화면 · 명령 줄
# ======================================================================
def build_settings(epochs: int, batch: int, smoke: bool) -> dict[str, Any]:
    """실행 화면의 epoch·배치를 세 조건에 일괄 적용한다 (조건별로 바꾸지 않는다)."""
    s = json.loads(dumps(SETTINGS, indent=None))
    s["epochs"], s["batch_size"] = int(epochs), int(batch)
    s["mode"] = "SMOKE_ONLY" if smoke else "REGULAR"
    return s


def unique_run_dir(out_root: Path, smoke: bool) -> Path:
    base = Path(out_root) / f"run_{local_stamp()}{'_SMOKE_ONLY' if smoke else ''}"
    p, k = base, 2
    while p.exists():
        p, k = Path(f"{base}_{k}"), k + 1
    return p


def default_out_root() -> Path:
    try:
        return Path(__file__).resolve().parent / "runs_v14"
    except NameError:
        return Path.cwd() / "runs_v14"


def plan_text(ctx: dict[str, Any], S: dict[str, Any], smoke: bool, out_root: Path) -> list[str]:
    n = {s: len(ctx["rows"][s]) for s in ("train", "dev")}
    B = int(S["batch_size"])
    nb = int(math.ceil(n["train"] / B))
    est = struct_estimates(ctx, S)
    dims = {"LGN": int(ctx["specs"]["V1/L4"].n_src), "V1/L3": int(ctx["specs"]["V1/L3"].n), "V2/L3": int(ctx["specs"]["V2/L3"].n)}
    per_row = sum(dims.values()) * 4
    out = [f"  분할: train {n['train']:,} · dev {n['dev']:,}" + (" (SMOKE_ONLY 부분집합, 클래스 균형, 세 조건 같은 표본 ID) · test 미사용" if smoke
                                                               else f" · test {len(ctx['split']['test']['idx']):,} (선택 잠금 뒤에만)"),
           "  유효 간선 (수신 층 기준): " + " · ".join(f"{k} {ctx['edges'][k]:,}" for k in ALL_KEYS)]
    for c in CONDS:
        e = est[c]
        out.append(f"  {COND_SHORT[c]} {c}: {COND_AREAS_KO[c]} 학습 · 입력 {COND_INPUT[c]} 캐시 · 유효 gain {ctx['edges_cond'][c]:,} + head 1,470 · "
                   f"{S['epochs']} epoch × {nb:,} 배치 (배치 {B}) · 모델 상태 약 {fmt_bytes(e['state_bytes'])} · 가장 큰 층 {e['largest_layer']} "
                   f"({e['largest_slots']:,} 칸) · 가장 큰 임시 버퍼 약 {fmt_bytes(e['largest_temp_bytes'])}")
    out.append(f"  공통 고정 캐시 (LGN {dims['LGN']} + V1/L3 {dims['V1/L3']} + V2/L3 {dims['V2/L3']}, float32): train {fmt_bytes(n['train'] * per_row)} · "
               f"dev {fmt_bytes(n['dev'] * per_row)}" + ("" if smoke else f" · test {fmt_bytes(len(ctx['split']['test']['idx']) * per_row)} (잠금 뒤)"))
    ck = {c: sum(est["per_layer"][k]["F"] for k in COND_LEARN[c]) * 4 for c in CONDS}
    with contextlib.suppress(OSError):
        out.append(f"  결과 폴더 디스크 여유: {fmt_bytes(shutil.disk_usage(out_root).free)} · checkpoint (last·best 각, 비압축) 약 "
                   + " · ".join(f"{COND_SHORT[c]} {fmt_bytes(ck[c])}" for c in CONDS))
    out.append(f"  그다음: 고정 best/마지막 재평가 · IT/L3 판독기 3 개 (L-BFGS 수락 ≤ {S['probe']['max_iter']} · closure ≤ {S['probe']['max_evals']}) · "
               f"anchor {N_CLASSES * int(S['anchor']['per_class'])} 개 진단 (INITIAL·각 best) · 선택 잠금 · " + ("test 미사용" if smoke else "test · 요약"))
    out.append("  C 는 V1/L2 (패딩 포함 12,582,912 칸) 를 매 배치 순방향·역방향으로 지나가므로 A·B 보다 훨씬 오래 걸린다. 남은 시간은 각 조건의 처음 20 배치를 잰 뒤에만 보인다.")
    out.append("  실행 시간은 PC·장치마다 다르며 짧은 시간을 보장하지 않는다. 조건 사이에 다시 묻지 않고 끝까지 진행한다 (Ctrl+C = 안전한 경계에서 저장 후 멈춤).")
    return out


def prepare_mnist(raw: Any, allow_download: bool, ask_download: Callable[[list[str], Path], bool] | None) -> MnistData:
    root = clean_user_path(raw)
    miss = mnist_missing(root) if root.is_dir() else [nm for nm, *_r in MNIST_FILES]
    if miss:
        say(f"  MNIST 폴더 {root} 에 없는 파일: {', '.join(miss)}")
        go = allow_download or (ask_download is not None and ask_download(miss, root))
        if not go:
            raise InputError(f"MNIST 공식 gzip IDX 4 개 (train-images-idx3-ubyte.gz · train-labels-idx1-ubyte.gz · t10k-images-idx3-ubyte.gz · "
                             f"t10k-labels-idx1-ubyte.gz) 를 {root} (또는 그 안 MNIST/raw/, raw/) 에 둔다. 내려받기는 화면에서 '예' 를 고르거나 "
                             "--download-mnist 로만 한다 (자동으로 내려받지 않는다).")
        ensure_dir(root)
        mnist_download(root, miss)
    return MnistData(root)


def create_run(baseline: Any, mnist_dir: Any, out_root: Path, device_choice: str, epochs: int, batch: int, *, smoke: bool = False,
               allow_download: bool = False, ask_download: Callable[[list[str], Path], bool] | None = None,
               confirm: Callable[[], bool] | None = None) -> Run | None:
    if epochs < 1 or batch < 1:
        raise V14Error("epoch·배치는 1 이상이다.")
    device = torch_setup(device_choice)
    say(f"  계산 장치: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "") + f" · PyTorch {torch.__version__} · NumPy {np.__version__}")
    out_root = ensure_dir(out_root)
    t0 = time.perf_counter()
    bdir = find_baseline(baseline)
    say(f"  baseline: {bdir}")
    mn = prepare_mnist(mnist_dir, allow_download, ask_download)
    say(f"  MNIST: {mn.root}")
    smoke_cfg = {"train": int(SETTINGS["smoke"]["train"]), "dev": int(SETTINGS["smoke"]["dev"])} if smoke else None
    ctx = validate_inputs(bdir, mn, smoke=smoke_cfg)
    S = build_settings(epochs, batch, smoke)
    say("\n[실행 계획]")
    for ln in plan_text(ctx, S, smoke, out_root):
        say(ln)
    if confirm is not None and not confirm():
        say("  시작하지 않았다.")
        return None
    run_dir = unique_run_dir(out_root, smoke)
    ensure_dir(run_dir)
    jobs = plan_jobs(smoke)
    jobs[0]["status"] = "done"
    jobs[0]["utc_done"] = utc_now()
    req = [c for c in ctx["checks"] if c["required"]]
    opt_fail = [c["id"] for c in ctx["checks"] if not c["required"] and not c["ok"]]
    est = struct_estimates(ctx, S)
    cfg = {"format": RUN_FORMAT, "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "created_utc": utc_now(), "smoke": smoke,
           "result_label": "SMOKE_ONLY" if smoke else "REGULAR", "seed": ctx["seed"], "settings": S, "device_choice": device_choice,
           "device": device.type, "backend": backend_id(device), "out_root": str(out_root),
           "input": {"baseline": str(bdir), "mnist": str(mn.root), "input_id": ctx["input_id"], "files": ctx["files"],
                     "struct_hash": ctx["hashes"], "layer_ranges": ctx["ranges"], "valid_edges": ctx["edges"], "N": ctx["N"],
                     "checks_summary": {"required_total": len(req), "required_passed": sum(1 for c in req if c["ok"]), "optional_failed_ids": opt_fail}},
           "conditions": {c: {"short": COND_SHORT[c], "learn_layers": list(COND_LEARN[c]), "frozen_layers": [k for k in ALL_KEYS if k not in COND_LEARN[c]],
                              "input_boundary": COND_INPUT[c], "learnable_gains": ctx["edges_cond"][c], "head_params": 1470,
                              "trace_lowest_layer": COND_LEARN[c][0]} for c in CONDS},
           "estimates": {c: est[c] for c in CONDS}, "conventions": CONVENTIONS, "rng": rng_record(ctx["seed"]),
           "determinism": {"tf32": False, "amp": False, "deterministic_algorithms": "warn_only (경고는 state.json 에 기록)",
                           "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                           "note_ko": "같은 seed 라도 다른 장치·라이브러리 판에서 비트 단위 재현을 보장하지 않는다."},
           "rule_ko": {"trace": "raw TRACE (v13 와 같은 배분식·국소 gain 갱신식·head 갱신식), 모든 후보는 같은 갱신 전 snapshot 으로 계산하고 head 와 함께 적용",
                       "selection": "dev 정확도 최대 → CE 최소 → 이른 epoch (epoch 0 포함)",
                       "equal_lr": "같은 η 는 같은 총 갱신량·같은 계산량을 뜻하지 않는다"},
           "jobs_planned": [j["id"] for j in jobs]}
    split_info = {s: {"n": int(len(ctx["rows"][s])), "class_counts": np.bincount(ctx["split"][s]["y"][ctx["rows"][s]], minlength=N_CLASSES).tolist(),
                      "rows_sha256": sha256_array(ctx["rows"][s])} for s in ("train", "dev")}
    split_info["test"] = {"n": int(len(ctx["split"]["test"]["idx"])), "note_ko": "test 라벨·본문은 잠금 뒤에만 확인한다"}
    manifest = {"format": "cortex_v14/input_manifest/1", "utc": utc_now(), "baseline": str(bdir), "mnist": mn.record, "input_id": ctx["input_id"],
                "checks": ctx["checks"], "files": ctx["files"], "split": split_info, "split_meta": {k: ctx["split_meta"].get(k) for k in ("seed", "split_sha256", "order_sha256")},
                "stem": {k: ctx["stem_meta"].get(k) for k in ("format", "version", "seed", "N", "struct_hash", "layer_ranges", "stem", "source")},
                "structure": {"hash_recomputed": ctx["hashes"], "valid_edges": ctx["edges"], "learnable_gains": ctx["edges_cond"]},
                "v12_caches_found": ctx["v12_caches"], "smoke": smoke_cfg,
                "note_ko": "원본 baseline·MNIST·기존 캐시는 읽기만 했다. 결과는 이 run 폴더에만 쓴다."}
    write_json(run_dir / "config.json", cfg)
    write_json(run_dir / "input_manifest.json", manifest)
    state = {"format": STATE_FORMAT, "program": PROGRAM, "version": VERSION, "run": run_dir.name, "created_utc": utc_now(), "smoke": smoke,
             "phase": "validate_input", "current_job": None, "jobs": jobs, "seq": 0, "time": {"input_s": time.perf_counter() - t0}, "events": [],
             "identity": {"program_sha256": cfg["program_sha256"], "settings_sha256": sha256_text(dumps(S, indent=None)), "input_id": ctx["input_id"],
                          "backend": cfg["backend"], "smoke": smoke}, "results": {}, "test": {}}
    run = Run(run_dir, cfg, state)
    run.attach(ctx, mn, device)
    run.save_state()
    say(f"  새 v14 실행 폴더: {run_dir}")
    return run


def open_run(run_dir: Path, baseline_override: Any = None, mnist_override: Any = None) -> Run:
    run_dir = Path(run_dir)
    if not (run_dir / "config.json").is_file() or not (run_dir / "state.json").is_file():
        raise V14Error(f"{run_dir} 는 v14 실행 폴더가 아니다 (config.json·state.json 없음).")
    cfg, state = read_json(run_dir / "config.json"), read_json(run_dir / "state.json")
    if cfg.get("format") != RUN_FORMAT or state.get("format") != STATE_FORMAT:
        raise V14Error(f"{run_dir} 는 이 프로그램 ({RUN_FORMAT}) 의 실행 폴더가 아니다.")
    probs = []
    if state["identity"]["program_sha256"] != program_sha():
        probs.append("소스 파일이 실행을 만든 때와 다르다 (SHA256)")
    if sha256_text(dumps(cfg["settings"], indent=None)) != state["identity"]["settings_sha256"] or bool(cfg.get("smoke")) != bool(state["identity"].get("smoke")):
        probs.append("config.json 의 설정이 저장 상태와 다르다")
    if probs:
        raise V14Error(f"{run_dir} 를 이어 갈 수 없다 — " + "; ".join(probs) + ". 같은 소스·설정으로 이어 가야 연속 실행과 같은 결과를 기대할 수 있다.")
    device = torch_setup(cfg["device"])
    if backend_id(device) != state["identity"]["backend"]:
        raise V14Error(f"계산 장치·라이브러리 {backend_id(device)} 가 실행의 {state['identity']['backend']} 와 다르다. 같은 장치·판에서 이어 간다.")
    bdir = find_baseline(baseline_override or cfg["input"]["baseline"])
    mn = MnistData(clean_user_path(mnist_override or cfg["input"]["mnist"]))
    say(f"  입력 다시 확인: baseline {bdir} · MNIST {mn.root}")
    smoke_cfg = {"train": int(SETTINGS["smoke"]["train"]), "dev": int(SETTINGS["smoke"]["dev"])} if cfg.get("smoke") else None
    ctx = validate_inputs(bdir, mn, smoke=smoke_cfg)
    if ctx["input_id"] != cfg["input"]["input_id"]:
        raise V14Error("입력 (baseline 4 파일·MNIST train) 의 내용 해시가 실행을 만든 때와 다르다 (다른 입력). 이어 붙이지 않는다.")
    run = Run(run_dir, cfg, state)
    run.attach(ctx, mn, device)
    return run


def progress_text(state: dict[str, Any]) -> str:
    jobs = state.get("jobs") or []
    done = sum(1 for j in jobs if j["status"] == "done")
    nxt = next((j["id"] for j in jobs if j["status"] == "pending"), None)
    return f"작업 {done}/{len(jobs)} 완료 · 다음: {nxt or '없음 (완료)'} · 단계 {state.get('phase')}" + (" · SMOKE_ONLY" if state.get("smoke") else "")


def find_runs(root: Path) -> list[Path]:
    if (root / "state.json").is_file():
        return [root]
    out = []
    with contextlib.suppress(OSError):
        for c in sorted(root.iterdir()):
            if c.is_dir() and c.name.startswith("run_") and (c / "state.json").is_file():
                out.append(c)
    return out


# ---------------------------------------------------------------------- 화면 입력
class QuitRequested(Exception):
    pass


def ask(label: str, default: str = "") -> str:
    try:
        s = input(f"{label}{f' [{default}]' if default else ''}: ").strip()
    except EOFError:
        raise QuitRequested from None
    return s or default


def ask_int(label: str, default: int, lo: int = 1) -> int:
    while True:
        s = ask(label, str(default))
        try:
            v = int(s)
            if v >= lo:
                return v
        except ValueError:
            pass
        say(f"  {lo} 이상의 정수를 입력한다.")


def ask_yes(label: str, default_yes: bool = True) -> bool:
    s = ask(label + (" (Enter = 예, n = 아니오)" if default_yes else " (y = 예, Enter = 아니오)"), "y" if default_yes else "n").lower()
    return s in ("y", "yes", "예", "ㅇ")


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
        except V14Error as exc:
            say(f"  {exc}")
            continue
        if must_exist and not p.exists():
            say(f"  없는 경로다: {p}")
            continue
        return p


def _default_if_exists(p: str) -> str:
    with contextlib.suppress(OSError):
        if Path(p).exists():
            return p
    return ""


def run_and_report(run: Run) -> int:
    try:
        run.execute()
    except Interrupted as exc:
        say(f"\n[멈춤] {exc}\n  이어 가려면: 다시 Run → 메뉴 3 → {run.dir}   (명령 줄: --resume \"{run.dir}\")")
        return 130
    except KeyboardInterrupt:
        say(f"\n[즉시 멈춤] 마지막 저장 지점부터 이어 갈 수 있다 (메뉴 3 → {run.dir}).")
        return 130
    except V14Error as exc:
        with contextlib.suppress(Exception):
            run.state.setdefault("events", []).append({"utc": utc_now(), "error": str(exc)[:2000]})
            write_json(run.dir / "state.json", run.state)
        say(f"\n[오류] {exc}\n  실행 폴더: {run.dir}")
        return 1
    say(f"\n완료: {run.dir}\n  요약: {run.dir / 'summary_ko.txt'}\n  핵심 비교표: {run.dir / 'main_comparison.csv'}")
    return 0


def run_detail(run: Run) -> int:
    try:
        DetailRun(run).execute()
    except Interrupted as exc:
        say(f"\n[멈춤] {exc}\n  이어 가려면: 메뉴 5 → {run.dir}")
        return 130
    except KeyboardInterrupt:
        say("\n[즉시 멈춤] 메뉴 5 로 이어 갈 수 있다.")
        return 130
    except V14Error as exc:
        say(f"\n[오류] {exc}")
        return 1
    return 0


def show_summary(p: Path) -> int:
    runs = find_runs(p)
    if not runs:
        say(f"  {p} 에 v14 실행 폴더가 없다.")
        return 1
    for r in runs:
        st = read_json(r / "state.json")
        say(f"\n=== {r.name} — {progress_text(st)}")
        for f in ("summary_ko.txt", "detail/detail_summary_ko.txt"):
            if (r / f).is_file():
                say((r / f).read_text(encoding="utf-8"))
    return 0


def _ask_download(miss: list[str], root: Path) -> bool:
    say(f"  공식 MNIST 를 {MNIST_MIRROR} 에서 {root} 로 내려받을 수 있다 (약 11 MB, train 은 MD5 확인; test 는 잠금 뒤 확인).")
    return ask_yes("  지금 내려받는가?", default_yes=False)


def _menu_new(smoke: bool) -> int:
    out_default = str(default_out_root())
    b_def = _default_if_exists(DEFAULT_BASELINE)
    with contextlib.suppress(NameError, OSError):
        here = Path(__file__).resolve().parent / "baseline"
        if not b_def and all((here / f).is_file() for f in BASELINE_FILES):
            b_def = str(here)
    b = ask_path("baseline 폴더 (config.json · frozen_stem.npz · split_ids.npz · cache_manifest.json, 또는 v12 run 폴더)", b_def, must_exist=True)
    m = ask_path("MNIST 폴더 (공식 gzip IDX 4 개)", _default_if_exists(DEFAULT_MNIST) or DEFAULT_MNIST)
    o = ask_path("결과 루트 폴더", out_default)
    dev = ask("장치 (자동 / CPU / CUDA)", "자동")
    if smoke:
        epochs, batch = int(SETTINGS["smoke"]["epochs"]), int(SETTINGS["batch_size"])
        say(f"  빠른 검사: train {SETTINGS['smoke']['train']:,} · dev {SETTINGS['smoke']['dev']:,} · {epochs} epoch · 배치 {batch} (test 미사용, SMOKE_ONLY)")
    else:
        epochs = ask_int("공통 epoch (세 조건에 같이 적용)", int(SETTINGS["epochs"]))
        batch = ask_int("공통 배치 (실효 배치)", int(SETTINGS["batch_size"]))
    run = create_run(b, m, o, dev, epochs, batch, smoke=smoke, ask_download=_ask_download, confirm=lambda: ask_yes("\n위 계획으로 시작하는가?"))
    return 0 if run is None else run_and_report(run)


def _pick_run(label: str, pending_only: bool, need_done: bool = False) -> Path | None:
    p = ask_path(label, str(default_out_root()), must_exist=True)
    runs = find_runs(p)
    if pending_only:
        runs = [r for r in runs if read_json(r / "state.json").get("phase") != "done"]
    if need_done:
        runs = [r for r in runs if read_json(r / "state.json").get("phase") == "done"]
    if not runs:
        say("  해당하는 v14 실행 폴더가 없다.")
        return None
    if len(runs) > 1:
        for i, r in enumerate(runs, 1):
            say(f"    {i}. {r.name} — {progress_text(read_json(r / 'state.json'))}")
        k = ask_int("  번호", len(runs))
        return runs[min(max(k, 1), len(runs)) - 1]
    return runs[0]


def _open_with_prompt(r: Path) -> Run:
    cfg = read_json(r / "config.json")
    b_ov = m_ov = None
    if not Path(cfg["input"]["baseline"]).exists():
        b_ov = ask_path("기록된 baseline 경로가 없다. 같은 baseline 의 새 경로", "", must_exist=True)
    if not Path(cfg["input"]["mnist"]).exists():
        m_ov = ask_path("기록된 MNIST 경로가 없다. 같은 MNIST 의 새 경로", "", must_exist=True)
    return open_run(r, b_ov, m_ov)


def interactive() -> int:
    say(f"\nTRACE 학습 범위 비교: V4·IT / V2까지 / V1까지   ({PROGRAM} {VERSION})\n")
    say("  1. 세 범위 정규 전체 비교 (100 epoch 기본, IT 판독 포함)")
    say("  2. 세 범위 빠른 동작 검사 (작은 실제 MNIST subset, test 미사용)")
    say("  3. 중단한 실행 이어하기")
    say("  4. 저장 결과 요약 보기")
    say("  5. 저장 상태 상세 진단 (V1/V2/IT 층별 판독, 선택 정확 미분 비교)")
    say("  6. 자체 검사 (--self-test와 동일)")
    say("  0. 종료\n")
    try:
        c = ask("선택", "1")
        if c == "0":
            return 0
        if c in ("1", "2"):
            return _menu_new(smoke=(c == "2"))
        if c == "3":
            r = _pick_run("이어 갈 v14 실행 폴더 (또는 runs_v14 폴더)", pending_only=True)
            if r is None:
                return 1
            say(f"  {r.name}: {progress_text(read_json(r / 'state.json'))}")
            return run_and_report(_open_with_prompt(r))
        if c == "4":
            return show_summary(ask_path("v14 실행 폴더 (또는 runs_v14 폴더)", str(default_out_root()), must_exist=True))
        if c == "5":
            r = _pick_run("상세 진단할 완료된 v14 실행 폴더 (또는 runs_v14 폴더)", pending_only=False, need_done=True)
            if r is None:
                return 1
            return run_detail(_open_with_prompt(r))
        if c == "6":
            return self_test()
        say("  0~6 중에서 고른다.")
        return 1
    except QuitRequested:
        return 0
    except V14Error as exc:
        say(f"\n[중단] {exc}")
        return 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="TRACE 학습 범위 비교 (A V4·IT / B V2·V4·IT / C V1·V2·V4·IT). 인자 없이 실행하면 한국어 메뉴.")
    ap.add_argument("--baseline", help="baseline 폴더 (config.json · frozen_stem.npz · split_ids.npz · cache_manifest.json) 또는 v12 run 폴더")
    ap.add_argument("--mnist", help="공식 MNIST gzip IDX 4 개가 있는 폴더")
    ap.add_argument("--out", default=None, help="결과 루트 (기본: 이 .py 옆 runs_v14)")
    ap.add_argument("--menu", choices=("1", "2"), default="1", help="1 정규 전체 비교 · 2 빠른 동작 검사 (SMOKE_ONLY)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--epochs", type=int, default=None, help="공통 epoch (기본 100, 메뉴 2 는 2)")
    ap.add_argument("--batch", type=int, default=SETTINGS["batch_size"], help="공통 실효 배치 (기본 16)")
    ap.add_argument("--yes", action="store_true", help="실행 계획 확인 없이 시작")
    ap.add_argument("--download-mnist", action="store_true", help="MNIST 파일이 없으면 공식 미러에서 내려받는다 (명시할 때만)")
    ap.add_argument("--resume", default=None, help="이어 갈 v14 실행 폴더")
    ap.add_argument("--summary", default=None, help="v14 실행 폴더의 요약 보기")
    ap.add_argument("--detail", default=None, help="완료된 v14 실행 폴더의 상세 진단 (메뉴 5)")
    ap.add_argument("--self-test", action="store_true", help="작은 합성 자체 검사 (임시 폴더, 정규 실험과 분리)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    if np is None or torch is None or Image is None:
        say("필수 패키지가 없다 — 자동으로 설치하지 않는다.")
        if np is None:
            say(f"  NumPy: {_NUMPY_ERROR}\n    설치: pip install numpy")
        if torch is None:
            say(f"  PyTorch: {_TORCH_ERROR}\n    설치: https://pytorch.org 의 안내에서 자기 환경 (CPU / CUDA 판) 명령을 고른다 (예: pip install torch)")
        if Image is None:
            say(f"  Pillow: {_PIL_ERROR}\n    설치: pip install pillow")
        return 2
    if sys.version_info < (3, 10):
        say("Python 3.10 이상이 필요하다.")
        return 2
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(errors="replace")                              # 한글 외 기호를 못 쓰는 콘솔에서도 멈추지 않게 (v12 와 같다)
    args = build_parser().parse_args(argv)
    try:
        if args.self_test:
            return self_test()
        if args.summary:
            return show_summary(clean_user_path(args.summary))
        if args.resume:
            return run_and_report(open_run(clean_user_path(args.resume)))
        if args.detail:
            return run_detail(open_run(clean_user_path(args.detail)))
        if args.baseline or args.mnist:
            if not (args.baseline and args.mnist):
                raise V14Error("명령 줄 실행에는 --baseline 과 --mnist 가 모두 필요하다.")
            smoke = args.menu == "2"
            epochs = args.epochs if args.epochs is not None else (int(SETTINGS["smoke"]["epochs"]) if smoke else int(SETTINGS["epochs"]))
            out = clean_user_path(args.out) if args.out else default_out_root()
            run = create_run(args.baseline, args.mnist, out, args.device, epochs, args.batch, smoke=smoke, allow_download=args.download_mnist,
                             confirm=None if args.yes else (lambda: ask_yes("\n위 계획으로 시작하는가?")))
            return 0 if run is None else run_and_report(run)
    except QuitRequested:
        return 0
    except V14Error as exc:
        say(f"\n[중단] {exc}")
        return 1
    except KeyboardInterrupt:
        say("\n[중단] Ctrl+C — 실행을 만들기 전이라 저장한 것이 없다 (원본 입력은 그대로).")
        return 130
    try:
        return interactive()
    except KeyboardInterrupt:
        say("\n[중단] Ctrl+C")
        return 130


# ======================================================================
# 메뉴 6 / --self-test: 작은 합성 자체 검사 (임시 폴더, 합성 입력). 정규 실험 결과가 아니며 실제 MNIST smoke 와도 다르다.
# ======================================================================
TINY_L6 = {"enabled": True, "layers": ["L2", "L3"], "epsilon": 1e-6, "kappa": 0.25, "g_min": 0.5, "g_max": 2.0, "neighbor_grid_radius": 1,
           "include_self": False}


def _tiny_spec(area: str, name: str, src_key: str, n_src: int, rows_a: list[list[tuple[int, float]]],
               rows_b: list[list[tuple[int, float]]] | None = None, op_min: Sequence[int] = (), missing: Sequence[int] = ()) -> LayerSpec:
    n_pos, n_ch = 2, 2
    n = n_pos * n_ch
    c = CSR(n, n_src)
    for r, lst in enumerate(rows_a):
        for s, w in lst:
            c.add(r, s, w, "A")
    for r, lst in enumerate(rows_b or []):
        for s, w in lst:
            c.add(r, s, w, "B")
    om = np.zeros(n, bool)
    om[list(op_min)] = True
    ms = None
    if missing:
        ms = np.zeros(n, bool)
        ms[list(missing)] = True
    xs = np.arange(n, dtype=np.float64)
    return LayerSpec(area, name, src_key, n_src, n_pos, n_ch, ["c0", "c1"], ["tiny", "tiny"], {}, om, c.finalize(), xs, xs,
                     (np.arange(n_pos, dtype=np.float64), np.zeros(n_pos), np.ones(n_pos)), (1, n_pos), grid_neighbors(1, n_pos, 1), missing=ms)


def tiny_world() -> tuple[dict[str, LayerSpec], np.ndarray, np.ndarray]:
    """12 층 합성 구조: V1/L2 에 부호 있는 (ON/OFF 형) 간선, V2/L2·V4/L2·IT/L2 에 min 뉴런, V4/L2 에 구조상 비활성 1 개, V2/L2 에 q = 0 뉴런 1 개."""
    R4 = range(4)
    sp = {
        "V1/L4": _tiny_spec("V1", "L4", "LGN", 6, [[(0, 1.0)], [(1, 1.0)], [(2, 1.0), (3, 0.5)], [(4, 1.0), (5, 1.0)]]),
        "V1/L2": _tiny_spec("V1", "L2", "V1/L4", 4, [[(0, 0.8), (1, -0.8)], [(1, 0.6), (2, -0.3), (3, 0.5)], [(2, 1.0)], [(0, 0.3), (1, 0.4), (3, -0.9)]]),
        "V1/L3": _tiny_spec("V1", "L3", "V1/L2", 4, [[(r, 0.25), ((r + 1) % 4, 0.25), ((r + 2) % 4, 0.25), ((r + 3) % 4, 0.25)] for r in R4]),
        "V2/L4": _tiny_spec("V2", "L4", "V1/L3", 4, [[(r, 0.5), ((r + 2) % 4, 0.5)] for r in R4]),
        "V2/L2": _tiny_spec("V2", "L2", "V2/L4", 4, [[(0, 1.0)], [(1, 1.0), (2, -0.4)], [(2, 1.0)], [(3, 1.0), (0, 0.3)]],
                            [[(1, 1.0)], [], [(3, 1.0)], []], op_min=(0, 2)),
        "V2/L3": _tiny_spec("V2", "L3", "V2/L2", 4, [[(r, 1.0)] for r in R4]),
        "V4/L4": _tiny_spec("V4", "L4", "V2/L3", 4, [[(r, 0.7), ((r + 1) % 4, 0.3)] for r in R4]),
        "V4/L2": _tiny_spec("V4", "L2", "V4/L4", 4, [[(0, 1.0)], [(0, 0.5), (1, 0.5), (2, 0.25)], [(2, 1.0)], [(3, 1.0)]],
                            [[(1, 1.0)], [], [(3, 1.0)], []], op_min=(0, 2, 3), missing=(3,)),
        "V4/L3": _tiny_spec("V4", "L3", "V4/L2", 4, [[(r, 0.6), ((r + 2) % 4, 0.4)] for r in R4]),
        "IT/L4": _tiny_spec("IT", "L4", "V4/L3", 4, [[(r, 1.0), ((r + 1) % 4, 0.5)] for r in R4]),
        "IT/L2": _tiny_spec("IT", "L2", "IT/L4", 4, [[(0, 1.0)], [(1, 1.0), (2, 0.5)], [(2, 1.0)], [(3, 1.0)]],
                            [[(1, 1.0)], [], [], [(0, 1.0)]], op_min=(0, 3)),
        "IT/L3": _tiny_spec("IT", "L3", "IT/L2", 4, [[(r, 1.0)] for r in R4]),
    }
    N = 0
    for k in ALL_KEYS:
        sp[k].start, sp[k].end = N, N + sp[k].n
        N += sp[k].n
    q = np.ones(N, np.float32)
    thr = np.zeros(N, np.float32)
    thr[sp["V4/L3"].start] = 0.05
    q[sp["V2/L2"].start + 3] = 0.0
    return sp, q, thr


class _FakeRun:
    def __init__(self, device: Any, probe: dict[str, Any] | None = None):
        self.S = json.loads(dumps(SETTINGS, indent=None))
        if probe:
            self.S["probe"].update(probe)
        self.device = device
        self.stop = StopFlag()
        self.time: dict[str, float] = {}

    def add_time(self, k: str, v: float) -> None:
        self.time[k] = self.time.get(k, 0.0) + v


def head_init(seed: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([int(seed), 9090, int(dim)])
    return (rng.standard_normal((N_CLASSES, int(dim))) * (0.5 / math.sqrt(int(dim)))).astype(np.float64), np.zeros(N_CLASSES, np.float64)


def _cands(eng: Engine, x0: Any, W: np.ndarray, b: np.ndarray, y: np.ndarray, eta: float = 0.01) -> tuple[dict[str, np.ndarray], np.ndarray, Any]:
    with torch.no_grad():
        rec = eng.forward(x0, record="trace")
    h = eng.tt.to_np(rec["h"]).astype(np.float64)
    _z, p, logp = head_forward(W, b, h)
    dz = onehot(y, len(y)) - p
    eng.route_back(rec, eng.tt.f(head_route_trace(W, h, dz)))
    dl = eng.trace_deltas(eta, len(y))
    return {pp.name: eng.tt.to_np(d).copy() for pp, d in zip(eng.learn_parts, dl) if d is not None}, logp, dl


def self_test() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="cortex_v14_selftest_"))
    say(f"\n[self-test] 임시 폴더 {tmp} (정규 실험과 분리, 합성 입력만 사용 — 실제 MNIST smoke 가 아니다)")
    device = torch_setup("cpu")
    results: list[dict[str, Any]] = []

    def rec(name: str, ok: Any, detail: str = "") -> None:
        results.append({"check": name, "ok": bool(ok), "detail": detail})
        say(f"  [{'통과' if ok else '실패'}] {name}" + (f" — {detail}" if detail else ""))

    def guard(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:                                               # noqa: BLE001 — 검사 하나의 실패가 나머지를 막지 않게
            rec(name, False, f"{type(exc).__name__}: {exc}")

    sp, q, thr = tiny_world()
    model = {"l6": TINY_L6}

    def eng_of(dt: Any, keys: Sequence[str] = ALL_KEYS, learn: Sequence[str] | None = None, memory_mb: int = 1) -> Engine:
        return Engine(TT(device, dt, 1 << 20), sp, model, q, thr, keys=keys, learn=keys if learn is None else learn, gain_min=0.05, gain_max=4.0,
                      memory_mb=memory_mb)

    def part_at(L: GainLayer, grp: str, row: int) -> tuple[Part, int]:
        ELL = L.A if grp == "A" else L.B
        return ELL.parts[int(ELL.part_of_row[row])], int(ELL.local_of_row[row])

    # ---- 1. 비매끄러운 점의 미분 관례 (정확 미분 진단용, v13 관례)
    def t_conventions() -> None:
        x = torch.tensor([-1.0, 0.0, 2.0], dtype=torch.float64, requires_grad=True)
        (g,) = torch.autograd.grad(f_relu0(x).sum(), x)
        rec("ReLU 0 에서 미분 0", g.tolist() == [0.0, 0.0, 1.0], str(g.tolist()))
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float64, requires_grad=True)
        ga, gb = torch.autograd.grad(f_min2(a, b).sum(), (a, b))
        rec("min 미분: 작은 가지 1 · 큰 가지 0 · 동률 0.5/0.5", ga.tolist() == [1.0, 0.5, 0.0] and gb.tolist() == [0.0, 0.5, 1.0], f"{ga.tolist()} / {gb.tolist()}")
        x = torch.tensor([0.4, 0.5, 1.0, 2.0, 2.1], dtype=torch.float64, requires_grad=True)
        (g,) = torch.autograd.grad(f_clip_in(x, 0.5, 2.0).sum(), x)
        rec("L6 clip 미분: 밖 0 · 안 1 · 경계 1", g.tolist() == [0.0, 1.0, 1.0, 1.0, 0.0], str(g.tolist()))
    guard("미분 관례", t_conventions)

    # ---- 2. raw TRACE 예: min(A=1, B=10) 배분 P = 1/11·10/11, 국소 λ = 1·0 · 동률 0.5/0.5 · 음수 간선 · 분모 0
    def t_trace_examples() -> None:
        eng = eng_of(torch.float64)
        L = eng.by_key["V4/L2"]

        def route(Lx: GainLayer, xv: list[float], ellv: list[float]) -> Any:
            x = eng.tt.f(np.asarray([xv]))
            xe = eng.tt.pad_zero_col(x)
            sa = Lx.A.apply(eng.tt, xe)
            sb = Lx.B.apply(eng.tt, xe) if Lx.B is not None else None
            la, lb = eng._lambdas(Lx, {"sa": sa, "sb": sb})
            return eng._route_layer(Lx, x, eng.tt.f(np.asarray([ellv])), la, lb, need_src=True, stats=None)

        d = route(L, [1.0, 10.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        pa, ia = part_at(L, "A", 0)
        pb, ib = part_at(L, "B", 0)
        dgA, dgB = float(pa.dg[ia, 0]), float(pb.dg[ib, 0])
        eng.clear_grads()
        rec("min A=1·B=10: raw 배분 P = 1/11 · 10/11 (λ 를 곱하지 않음)", abs(float(d[0, 0]) - 1 / 11) < 1e-14 and abs(float(d[0, 1]) - 10 / 11) < 1e-14,
            f"d = {float(d[0, 0]):.6f}, {float(d[0, 1]):.6f}")
        rec("min A=1·B=10: 국소 gain 누적 λ = 1 · 0 (Σ ℓ·λ·x = 1 · 0)", dgA == 1.0 and dgB == 0.0, f"{dgA} / {dgB}")
        d = route(L, [2.0, 2.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        dgA, dgB = float(pa.dg[ia, 0]), float(pb.dg[ib, 0])
        eng.clear_grads()
        rec("min 동률 A=B=2: P = 0.5/0.5 · λ = 0.5/0.5", abs(float(d[0, 0]) - 0.5) < 1e-15 and abs(float(d[0, 1]) - 0.5) < 1e-15 and dgA == 1.0 and dgB == 1.0,
            f"d {float(d[0, 0])}, {float(d[0, 1])} · Σℓλx {dgA}, {dgB}")
        L1 = eng.by_key["V1/L2"]
        d = route(L1, [1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        p1, i1 = part_at(L1, "A", 0)
        dl = eng.trace_deltas(0.1, 1)
        k = next(i for i, pp in enumerate(eng.learn_parts) if pp is p1)
        dneg = float(dl[k][i1, 1])
        w_neg = float(np.float32(-0.8))                                       # w0 는 구조에서 float32 로 저장된다
        rec("음수 간선: score = |w·x| · 역전달 sign(w0) (d_src = +0.5, −0.5) · Δres = η·w0·ℓ·x < 0",
            abs(float(d[0, 0]) - 0.5) < 1e-15 and abs(float(d[0, 1]) + 0.5) < 1e-15 and abs(dneg - 0.1 * w_neg) < 1e-15 and dneg < 0,
            f"d = {float(d[0, 0])}, {float(d[0, 1])} · Δres(음수 간선) = {dneg:.4f}")
        d = route(L1, [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])
        p2, i2 = part_at(L1, "A", 2)
        z = float(d.abs().max())
        dg2 = float(p2.dg[i2].abs().max())
        eng.clear_grads()
        rec("분모 0 (Σ score = 0) → 배분 0 · x = 0 이면 gain 누적 0", z == 0.0 and dg2 == 0.0, f"max|d| {z} · max|Σℓλx| {dg2}")
    guard("TRACE 예제", t_trace_examples)

    # ---- 3. s = 0 · q = 0 뉴런은 들어오는 간선 gain 교정이 차단된다 (간선 삭제가 아니다) · 경계 투영 · NaN 거부
    def t_blocks() -> None:
        eng = eng_of(torch.float64)
        rng = np.random.default_rng(3)
        x0 = eng.tt.f(rng.uniform(0.1, 1.0, (1, 6)))
        W, b = head_init(1, 4)
        with torch.no_grad():
            r = eng.forward(x0, record="trace")
        h = eng.tt.to_np(r["h"]).astype(np.float64)
        _z, p, _lp = head_forward(W, b, h)
        eng.route_back(r, eng.tt.f(head_route_trace(W, h, onehot(np.asarray([3])) - p)))
        bad, n_s0 = [], 0
        for L in eng.layers:
            s = eng.tt.to_np(r["layers"][L.key]["s"])[0]
            qz = L.q_np == 0
            for j in np.flatnonzero((s == 0) | qz):
                n_s0 += 1
                for grp in ("A", "B"):
                    ELL = L.A if grp == "A" else L.B
                    if ELL is None or not ELL.parts or ELL.part_of_row[j] < 0:
                        continue
                    pp, ii = part_at(L, grp, j)
                    if pp.dg is not None and float(pp.dg[ii].abs().max()) != 0.0:
                        bad.append(f"{L.key}#{j}")
        eng.clear_grads()
        rec("s = 0 또는 q = 0 뉴런으로 들어오는 간선의 Σℓλx = 0", n_s0 > 0 and not bad, f"검사 뉴런 {n_s0} · 위반 {bad[:4]}")
        pp = eng.learn_parts[0]
        v = torch.from_numpy(pp.valid_np)
        pp.set_res(torch.where(v, torch.full_like(pp.res, 2.999), torch.zeros_like(pp.res)))
        todo = eng.propose([torch.where(v, torch.full_like(pp.res, 0.01), torch.zeros_like(pp.res))] + [None] * (len(eng.learn_parts) - 1))
        hi = float(todo[0][1][v].max())
        pp.set_res(torch.where(v, torch.full_like(pp.res, -0.949), torch.zeros_like(pp.res)))
        todo = eng.propose([torch.where(v, torch.full_like(pp.res, -0.01), torch.zeros_like(pp.res))] + [None] * (len(eng.learn_parts) - 1))
        lo = float(todo[0][1][v].min())
        rec("γ 경계 투영: res ∈ [−0.95, 3] (γ ∈ [0.05, 4])", hi == 3.0 and abs(lo + 0.95) < 1e-15, f"상한 {hi} · 하한 {lo}")
        before = pp.res.clone()
        try:
            eng.propose([torch.full_like(pp.res, float("nan"))] + [None] * (len(eng.learn_parts) - 1))
            rec("NaN 후보는 적용하지 않고 위치를 밝힌다", False, "예외 없음")
        except NumericalError as exc:
            rec("NaN 후보는 적용하지 않고 위치를 밝힌다", torch.equal(before, pp.res) and pp.name in str(exc), str(exc)[:80])
    guard("교정 차단·투영", t_blocks)

    # ---- 4. 배분 총합 보존 (음수 간선이 없고 분모가 양수인 합 연산 층에서만 요구한다)
    def t_conservation() -> None:
        eng = eng_of(torch.float64)
        L = eng.by_key["V4/L3"]
        rng = np.random.default_rng(5)
        x = eng.tt.f(rng.uniform(0.1, 1.0, (3, 4)))
        ell = eng.tt.f(rng.normal(0, 1, (3, 4)))
        d = eng._route_layer(L, x, ell, None, None, need_src=True, stats=None)
        eng.clear_grads()
        err = float((d.sum(1) - ell.sum(1)).abs().max())
        rec("배분 보존 Σ_src d = Σ_dst ℓ (양수 가중치 합 층)", err < 1e-12, f"최대 차 {err:.1e} — 억제성 간선이 있는 층에는 요구하지 않는다")
    guard("배분 보존", t_conservation)

    # ---- 5. 행·표본 조각 불변 (큰 층 경로 _route_big 을 아주 작은 조각으로 강제) — 분모는 A·B 전체 incoming 합
    def t_chunks() -> None:
        rng = np.random.default_rng(7)
        rep: dict[str, Any] = {}
        for dt in (torch.float32, torch.float64):
            worst, bits, nchk = 0.0, True, 0
            eng = eng_of(dt)
            for pp in eng.parts:
                pp.set_res(eng.tt.f(rng.uniform(-0.3, 0.3, (pp.r, pp.K)) * pp.valid_np))
            for L in eng.layers[1:]:
                B = 5
                x = eng.tt.f(np.maximum(rng.normal(0.3, 0.5, (B, L.n_src)), 0.0))
                ell = eng.tt.f(rng.normal(0, 1, (B, L.n)))
                xe = eng.tt.pad_zero_col(x)
                sa = L.A.apply(eng.tt, xe)
                sb = L.B.apply(eng.tt, xe) if L.B is not None else None
                la, lb = eng._lambdas(L, {"sa": sa, "sb": sb})
                eng.elem_budget = 1 << 20
                d0 = eng._route_small(L, x, ell, la, lb, True, None)
                g0 = [eng.tt.to_np(pp.dg).copy() for pp in L.parts()]
                eng.clear_grads()
                for budget in (1, 3, 7, 64):
                    eng.elem_budget = budget
                    d1 = eng._route_big(L, x, ell, la, lb, True, None)
                    g1 = [eng.tt.to_np(pp.dg).copy() for pp in L.parts()]
                    eng.clear_grads()
                    sc = max([1e-30, float(d0.abs().max())] + [float(np.abs(a).max()) for a in g0])
                    diff = max([float((d1 - d0).abs().max())] + [float(np.abs(a - c).max()) for a, c in zip(g0, g1)]) / sc
                    worst = max(worst, diff)
                    bits = bits and diff == 0.0
                    nchk += 1
            rep[str(dt).replace("torch.", "")] = (worst, bits, nchk)
        f32, f64 = rep["float32"], rep["float64"]
        rec("작은/큰 조각 (행 1·2·…, 표본 1~5) 의 교정 d_src · Σℓλx 일치 (허용: float32 상대 1e-5 · float64 상대 1e-12)",
            f32[0] <= 1e-5 and f64[0] <= 1e-12,
            f"float32 {f32[2]} 경우 최대 상대 차 {f32[0]:.1e} (비트 {f32[1]}) · float64 {f64[2]} 경우 {f64[0]:.1e} (비트 {f64[1]})")
        eng = eng_of(torch.float64)
        L = eng.by_key["V4/L2"]
        x = eng.tt.f(np.asarray([[1.0, 10.0, 0.0, 0.0]]))
        xe = eng.tt.pad_zero_col(x)
        la, lb = eng._lambdas(L, {"sa": L.A.apply(eng.tt, xe), "sb": L.B.apply(eng.tt, xe)})
        eng.elem_budget = 1
        d = eng._route_big(L, x, eng.tt.f(np.asarray([[1.0, 0.0, 0.0, 0.0]])), la, lb, True, None)
        eng.clear_grads()
        rec("행 하나씩 나눠도 분모 = A·B 전체 incoming 합 (P = 1/11 · 10/11)", abs(float(d[0, 0]) - 1 / 11) < 1e-14 and abs(float(d[0, 1]) - 10 / 11) < 1e-14,
            f"{float(d[0, 0]):.6f}, {float(d[0, 1]):.6f} · 조각 기록 {eng.chunk_log.get('V4/L2', {}).get('pass2_samples')}")
    guard("조각 불변", t_chunks)

    # ---- 6. 영역 마스크: 같은 초기 상태·같은 배치에서 A/B/C 범위의 공통 층 후보·head 갱신이 같고, 마스크 밖·고정 파라미터는 불변
    def t_masks() -> None:
        rng = np.random.default_rng(9)
        x_lgn = rng.uniform(0.0, 1.0, (5, 6))
        y = np.asarray([1, 4, 4, 7, 0])
        W, b = head_init(2, 4)
        engC = eng_of(torch.float32)
        with torch.no_grad():
            r = engC.forward(engC.tt.f(x_lgn), record="outs")
        v1, v2 = engC.tt.to_np(r["layers"]["V1/L3"]["out"]), engC.tt.to_np(r["layers"]["V2/L3"]["out"])
        cC, lpC, _ = _cands(engC, engC.tt.f(x_lgn), W, b, y)
        engB = eng_of(torch.float32, ALL_KEYS[3:])
        cB, lpB, _ = _cands(engB, engB.tt.f(v1), W, b, y)
        engA = eng_of(torch.float32, ALL_KEYS[6:])
        cA, lpA, _ = _cands(engA, engA.tt.f(v2), W, b, y)
        same_a = all(np.array_equal(cA[k], cB[k]) and np.array_equal(cA[k], cC[k]) for k in cA)
        same_b = all(np.array_equal(cB[k], cC[k]) for k in cB if k.startswith("V2."))
        rec("공통 V4/IT gain 후보 A = B = C · logit 같음 (비트)", same_a and np.array_equal(lpA, lpB) and np.array_equal(lpA, lpC), f"부품 {len(cA)}")
        rec("공통 V2 gain 후보 B = C (비트)", same_b, f"부품 {sum(1 for k in cB if k.startswith('V2.'))}")
        engM = eng_of(torch.float32, ALL_KEYS, ALL_KEYS[6:])
        fz0 = engM.frozen_sha()
        cM, _lpM, dl = _cands(engM, engM.tt.f(x_lgn), W, b, y)
        engM.commit(engM.propose(dl))
        frozen_zero = all(float(pp.res.abs().max()) == 0.0 for pp in engM.parts if pp not in engM.learn_parts)
        changed = any(float(pp.res.abs().max()) > 0.0 for pp in engM.learn_parts)
        rec("한 엔진 + 마스크 (V4·IT 만 학습): 후보 = A 엔진 · 마스크 밖 res = 0 · q·threshold·w0·주소 해시 불변 · 학습 층 res 변함",
            all(np.array_equal(cM[k], cA[k]) for k in cA) and frozen_zero and changed and engM.frozen_sha() == fz0, "")
        st = engA.gain_arrays("g")
        engA2 = eng_of(torch.float32, ALL_KEYS[6:])
        try:
            engA2.load_gain_arrays({**st, "g.V2.L2.A0": np.zeros((1, 1), np.float32)}, "g")
            rec("범위 밖 gain 배열이 든 상태는 읽지 않는다", False, "")
        except IntegrityError:
            rec("범위 밖 gain 배열이 든 상태는 읽지 않는다", True, "")
    guard("영역 마스크", t_masks)

    # ---- 7. 배치 평균은 한 번 · 마지막 작은 배치 · 진단은 표본 수 가중
    def t_batches() -> None:
        rng = np.random.default_rng(11)
        x = rng.uniform(0.0, 1.0, (3, 6))
        y = np.asarray([2, 5, 9])
        W, b = head_init(3, 4)
        eng = eng_of(torch.float64)
        cb, _lp, _ = _cands(eng, eng.tt.f(x), W, b, y)
        singles = [_cands(eng, eng.tt.f(x[i:i + 1]), W, b, y[i:i + 1])[0] for i in range(3)]
        err = max(float(np.abs(cb[k] - (singles[0][k] + singles[1][k] + singles[2][k]) / 3).max()) for k in cb)
        rec("배치 3 후보 = 표본별 후보의 평균 (Σ 를 배치 수로 한 번 나눔)", err < 1e-15, f"최대 차 {err:.1e}")
        d1 = state_diagnostics(eng, W, b, [(x, y)], 0.01, "sampled")
        d2 = state_diagnostics(eng, W, b, [(x[:2], y[:2]), (x[2:], y[2:])], 0.01, "sampled")
        ks = ("trace_d_rms", "trace_ell_rms", "s_zero_frac", "out_rms", "trace_sign_cancel")
        dd = max(abs((d1["layers"][L][k] or 0.0) - (d2["layers"][L][k] or 0.0)) for L in ALL_KEYS for k in ks if k in d1["layers"][L])
        rec("층 진단은 표본 수 가중 (배치 3 = 배치 2 + 1)", dd < 1e-12 and d2["n_samples"] == 3, f"최대 차 {dd:.1e}")
    guard("배치 평균", t_batches)

    # ---- 8. 정확 미분 (메뉴 5): VJP = 전체 Torch 그래프 · gradcheck · 표본별 그래프 = 배치 그래프 · 채움 칸 0
    def t_exact() -> None:
        eng = eng_of(torch.float64)
        found = None
        for sd in range(80):
            rng = np.random.default_rng([13, sd])
            for pp in eng.parts:
                pp.set_res(eng.tt.f(rng.uniform(-0.1, 0.1, (pp.r, pp.K)) * pp.valid_np))
            x = eng.tt.f(rng.uniform(0.2, 1.0, (4, 6)))
            with torch.no_grad():
                r = eng.forward(x, record="full")
            margins = []
            for Lk, L in eng.by_key.items():
                rr = r["layers"][Lk]
                ok = torch.from_numpy(~L.invalid_np & (L.q_np != 0))
                pv = rr["pre"][:, ok]
                pv = pv[pv != 0]                                               # 정확히 0 = q = 0 뉴런 하류의 구조적 0 입력 (매개변수와 무관하게 0)
                margins.append(float(pv.abs().min()) if pv.numel() else 1.0)
                if L.B is not None:
                    margins.append(float((rr["sa"] - rr["sb"]).abs()[:, torch.from_numpy(L.op_min_np & ~L.invalid_np)].min()))
                if rr.get("l6_x") is not None:
                    margins.append(float(torch.minimum((rr["l6_x"] - 0.5).abs(), (rr["l6_x"] - 2.0).abs()).min()))
            if min(margins) > 1e-3:
                found = (rng, x)
                break
        if found is None:
            rec("gradcheck 용 매끄러운 점", False, "경계에서 떨어진 점을 찾지 못함")
            return
        rng, x = found
        W = rng.normal(0, 0.5, (N_CLASSES, 4))
        b = rng.normal(0, 0.1, N_CLASSES)
        y = np.asarray([0, 3, 7, 3])
        out = eng.exact_grads(x, W, b, y)
        ps = eng.exact_grads(x, W, b, y, per_sample=True)
        base = [pp.res.detach().clone() for pp in eng.learn_parts]
        leaves = [t.clone().requires_grad_(True) for t in base]
        oh = torch.from_numpy(onehot(y))
        with torch.enable_grad():
            h = eng.forward(x, leaves=leaves)["h"]
            ce = -(torch.log_softmax(h @ torch.from_numpy(W).T + torch.from_numpy(b), dim=1) * oh).sum() / len(y)
            gfull = torch.autograd.grad(ce, leaves)
        diff = max(float((a - c).abs().max()) for a, c in zip(out["grads"], gfull))
        dps = max(float((a - c).abs().max()) for a, c in zip(out["grads"], ps["grads"]))
        rec("VJP (NumPy head 해석 미분 → autograd) = 전체 Torch 그래프 · 표본별 그래프 합 = 배치 그래프", diff <= 1e-12 and dps <= 1e-12,
            f"최대 차 {diff:.1e} / {dps:.1e}")
        sizes = [pp.r * pp.K for pp in eng.learn_parts]

        def fn(flat: Any) -> Any:
            parts, k = [], 0
            for pp, s in zip(eng.learn_parts, sizes):
                parts.append(flat[k:k + s].reshape(pp.r, pp.K))
                k += s
            hh = eng.forward(x, leaves=parts)["h"]
            return -(torch.log_softmax(hh @ torch.from_numpy(W).T + torch.from_numpy(b), dim=1) * oh).sum() / len(y)

        flat0 = torch.cat([t.reshape(-1) for t in base]).clone().requires_grad_(True)
        ok = torch.autograd.gradcheck(fn, (flat0,), eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=False)
        rec("gradcheck (float64, 매끄러운 점, min·ReLU·L6 자기/이웃 미분 포함)", ok, "eps 1e-6 · atol 1e-5 · rtol 1e-3")
        pad = max((float(g.abs()[torch.from_numpy(~pp.valid_np)].max()) if (~pp.valid_np).any() else 0.0) for g, pp in zip(out["grads"], eng.learn_parts))
        rec("채움·구조상 비활성 칸의 정확 gradient = 0", pad == 0.0, f"최대 {pad:.1e}")
    guard("정확 미분", t_exact)

    # ---- 9. 선형 판독기: train 만의 정규화 · microbatch 누적 · penalty 한 번 · 예산 종료·복원 · 이어하기
    def t_probe() -> None:
        rng = np.random.default_rng(11)
        N, d = 600, 6
        y = rng.integers(0, 3, N)
        X = rng.normal(0, 1, (N, d)).astype(np.float32)
        X[:, 0] = 3.0
        X[:, 1] = 0.0
        X[:, 2:] += y[:, None].astype(np.float32) * 0.8
        Xd = rng.normal(5, 3, (200, d)).astype(np.float32)
        yd = rng.integers(0, 3, 200)
        Xd[:, 2:] += yd[:, None].astype(np.float32) * 0.8

        def mk(sub: str, probe: dict[str, Any]) -> LBFGSProbe:
            fr = _FakeRun(device, probe)
            return LBFGSProbe(fr, pid=f"selftest:{sub}", kind="probe", state="SYN", layer="syn", out_dir=tmp / sub, X_tr=X, y_tr=y, X_dv=Xd,
                              y_dv=yd, standardize=True, penalty=1e-4, W0=None, b0=None, feature_key={"syn": sub})

        a = mk("mb", {"microbatch": 64})
        a._normalization()
        mu_tr = X.astype(np.float64).mean(0)
        rec("z-score 통계는 train 만 (dev 분포와 무관) · 상수열 σ = 0 표시", np.allclose(a.mu_np, mu_tr, atol=1e-12) and a.norm_info["n_constant"] == 2,
            f"상수열 {a.norm_info['n_constant']}")
        a.oh_tr, a.yt_tr = torch.from_numpy(onehot(y)), torch.from_numpy(y)
        a.W = torch.from_numpy(rng.normal(0, 0.3, (N_CLASSES, d))).requires_grad_(True)
        a.b = torch.from_numpy(rng.normal(0, 0.1, N_CLASSES)).requires_grad_(True)
        e1 = a._evaluate()
        a.mb = N
        e2 = a._evaluate()
        dg = max(float((e1["gW"] - e2["gW"]).abs().max()), float((e1["gb"] - e2["gb"]).abs().max()))
        pen = 0.5 * 1e-4 * float((a.W.detach() ** 2).sum())
        rec("microbatch CE 합 / N = 전체 계산 · penalty 는 한 번 (bias 제외)", abs(e1["obj"] - e2["obj"]) < 1e-13 and dg < 1e-13 and abs(e1["pen"] - pen) < 1e-15,
            f"objective 차 {abs(e1['obj'] - e2['obj']):.1e}")
        full = mk("full", {"max_iter": 12, "max_evals": 200})
        rf = full.execute()
        rec("L-BFGS 종료 사유 기록 · 선택은 수락 상태 (초기 포함)", rf["termination"] in ("converged", "stalled", "budget_exhausted") and full.history[0]["iteration"] == 0,
            f"{rf['termination']} · 수락 {rf['accepted_iterations']} · closure {rf['closures_computed']}")
        small = mk("budget", {"max_iter": 50, "max_evals": 4})
        rs = small.execute()
        rec("closure 예산 소진 → budget_exhausted (수렴으로 보고하지 않음) · 직전 수락 상태",
            rs["termination"] == "budget_exhausted" and sha256_array(small.W.detach().numpy(), small.b.detach().numpy()) == small.cur_key
            and rs["closures_computed"] <= 4, rs["termination_detail_ko"])
        part = mk("resume", {"max_iter": 12, "max_evals": 200})
        orig = part._record

        def stop_after_5(step_t: Any) -> None:
            orig(step_t)
            if part.it == 5:
                part.run.stop.requested = True
        part._record = stop_after_5                                            # type: ignore[method-assign]
        stopped = False
        try:
            part.execute()
        except Interrupted:
            stopped = True
        cont = mk("resume", {"max_iter": 12, "max_evals": 200})
        rc = cont.execute()
        same = (np.array_equal(cont.W.detach().numpy(), full.W.detach().numpy()) and rc["termination"] == rf["termination"]
                and [h["objective"] for h in cont.history] == [h["objective"] for h in full.history])
        rec("판독기 이어하기 = 연속 실행 (비트)", stopped and same, f"멈춤 {stopped} · 같음 {same}")
    guard("판독기", t_probe)

    # ---- 10. 입출력 · 경로 · 캐시 경계 거부 · test 잠금
    def t_io() -> None:
        p = tmp / "io" / "t.npz"
        save_npz(p, {"a": np.arange(5)}, {"k": "한글 값"})
        arr, meta = load_npz(p)
        rec("npz + 상태 JSON 원자적 저장·읽기", np.array_equal(arr["a"], np.arange(5)) and meta == {"k": "한글 값"}, "")
        cases = {'"C:\\Users\\홍 길동\\mnist cach"': "C:\\Users\\홍 길동\\mnist cach", "  'D:\\a b\\결과'  ": "D:\\a b\\결과",
                 "\u202a\"E:\\x\"": "E:\\x"}
        rec("붙여넣은 경로: 양쪽 따옴표·공백·한글·보이지 않는 방향 문자", all(str(clean_user_path(k)) == v for k, v in cases.items()), "")
        mat = {(k, c): cache_allowed(k, c) for k in CACHE_KEYS for c in CONDS}
        exp = {("LGN", c): True for c in CONDS} | {("V1/L3", CONDS[0]): True, ("V1/L3", CONDS[1]): True, ("V1/L3", CONDS[2]): False,
                                                  ("V2/L3", CONDS[0]): True, ("V2/L3", CONDS[1]): False, ("V2/L3", CONDS[2]): False}
        rec("학습하는 층의 초기 캐시는 학습 입력으로 거부 (B 의 V2/L3, C 의 V1/L3·V2/L3)", mat == exp, "")

        class _Stub:
            dir = tmp / "stub"
            smoke = False

            @staticmethod
            def test_unlocked() -> bool:
                return False

        cc = CommonCache(_Stub())
        refused = []
        for args in (("V2/L3", "train", CONDS[1]), ("V1/L3", "dev", CONDS[2]), ("LGN", "test", None)):
            try:
                cc.open(*args)
                refused.append(False)
            except IntegrityError:
                refused.append(True)
        rec("캐시 열기 거부: 잘못된 경계 · 잠금 전 test", all(refused), str(refused))
    guard("입출력·잠금", t_io)

    # ---- 11. import 부작용 없음 (같은 파일을 다른 이름으로 실행: 출력·파일 생성 없음)
    def t_import() -> None:
        import importlib.util                                                   # noqa: PLC0415
        wd = Path(tempfile.mkdtemp(prefix="cortex_v14_import_"))
        old = Path.cwd()
        buf = io.StringIO()
        try:
            os.chdir(wd)
            spec = importlib.util.spec_from_file_location("_cortex_v14_import_check", str(Path(__file__).resolve()))
            mod = importlib.util.module_from_spec(spec)
            with contextlib.redirect_stdout(buf):
                spec.loader.exec_module(mod)                                    # type: ignore[union-attr]
        finally:
            os.chdir(old)
        made = list(wd.iterdir())
        rec("import 만으로 메뉴·파일 생성·다운로드·학습을 하지 않는다", not made and buf.getvalue() == "" and hasattr(mod, "main"), f"파일 {len(made)} · 출력 {len(buf.getvalue())} 자")
        shutil.rmtree(wd, ignore_errors=True)
    guard("import", t_import)

    # ---- 12. 실제 기본 구조 (v12 기본 모델) 수량과 A 범위 엔진 한 걸음 (합성 V2/L3 입력)
    def t_real() -> None:
        t0 = time.perf_counter()
        pre = RetinaLGN(V12_MODEL_DEFAULT)
        specs, ranges = build_structure(V12_MODEL_DEFAULT, pre)
        edges = count_valid_edges(specs)
        exp = {"V1/L4": 4096, "V1/L2": 8841216, "V1/L3": 24576, "V2/L4": 6144, "V2/L2": 15168, "V2/L3": 6912, "V4/L4": 6912, "V4/L2": 3492,
               "V4/L3": 15840, "IT/L4": 2112, "IT/L2": 2640, "IT/L3": 146}
        ec = {c: sum(edges[k] for k in COND_LEARN[c]) for c in CONDS}
        rec("기본 구조: N 56,948 · 층별 유효 간선 · A/B/C = 31,142 / 59,366 / 8,929,254", ranges["IT/L3"][1] == 56948 and edges == exp
            and [ec[c] for c in CONDS] == [31142, 59366, 8929254], f"{[ec[c] for c in CONDS]} ({fmt_s(time.perf_counter() - t0)})")
        est = struct_estimates({"specs": specs}, SETTINGS)
        rec("V1/L2 ELL 칸 12,582,912 · V4/L2 구조상 비활성 78", est["per_layer"]["V1/L2"]["F"] == 12582912 and int(specs["V4/L2"].missing.sum()) == 78,
            f"V1/L2 칸 {est['per_layer']['V1/L2']['F']:,}")
        hs = struct_hashes(specs)
        say(f"    (참고) 구조 해시 V1 {hs['V1'][:12]} · V2 {hs['V2'][:12]} · V4 {hs['V4'][:12]} · IT {hs['IT'][:12]} — V4 는 OS·수학 라이브러리에 따라 다를 수 있어 "
            "실제 실행에서는 baseline 기록과 대조한다")
        N = ranges["IT/L3"][1]
        eng = Engine(TT(device, torch.float32, 1 << 25), specs, V12_MODEL_DEFAULT, np.ones(N, np.float32), np.zeros(N, np.float32), keys=COND_LEARN[CONDS[0]],
                     learn=COND_LEARN[CONDS[0]], gain_min=0.05, gain_max=4.0, memory_mb=1024)
        rng = np.random.default_rng(3)
        x = eng.tt.f(np.maximum(rng.normal(0.05, 0.1, (4, 6912)), 0.0))
        W, b = head_init(1, 146)
        y = np.asarray([1, 2, 3, 4])
        cand, _lp, dl = _cands(eng, x, W, b, y, 0.001)
        out = eng.exact_grads(x, W, b, y)
        pad = 0.0
        for g, pt in list(zip(out["grads"], eng.learn_parts)) + [(d, pt) for d, pt in zip(dl, eng.learn_parts) if d is not None]:
            m = ~pt.valid_np
            if m.any():
                pad = max(pad, float(g.abs()[torch.from_numpy(m)].max()))
        with torch.no_grad():
            h0 = eng.tt.to_np(eng.forward(x)["h"])
        rec("실제 구조 A 범위: TRACE·정확 미분 계산 · 채움/비활성 칸 0 · 미분 그래프 순방향 = 순방향", pad == 0.0 and eng.n_learnable == 31142
            and np.array_equal(out["h"].astype(np.float32), h0), f"유효 gain {eng.n_learnable:,} · 후보 부품 {len(cand)}")
    guard("실제 구조", t_real)

    n_ok = sum(1 for r in results if r["ok"])
    write_json(tmp / "selftest_report.json", {"program": PROGRAM, "version": VERSION, "utc": utc_now(), "results": results,
                                              "note_ko": "합성 입력만 쓴 작은 문법·수학 검사다 (SYNTHETIC_SELF_TEST). 정규 실험·실제 MNIST smoke 결과가 아니다."})
    say(f"\n[self-test] {n_ok}/{len(results)} 통과 (합성 입력) · 보고서 {tmp / 'selftest_report.json'}")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
