#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
정답을 억제하거나 오답을 지지한 연결의 흔적을 V1 까지 전달하는 MNIST 실험
cortex_v16_sign_selected_trace_all_regions.py (버전 16.0.0)

[한 조건 · 한 초기화 · 한 seed] LGN 입력 캐시 → V1 → V2 → V4 → IT (영역마다 L4 → L2 → L3, 12 층) → 출력 10 개.
  출력층 (한 표본 기준, b = 0 고정, W 는 v12 공통 초기값 W0 에서 시작):
    z = W·h,  p = softmax(z),  δ_k = 1[k = y] − p_k,  c_ki = W_ki·h_i,  M_ki = 1[δ_k·c_ki < 0],  a_ki = M_ki·|c_ki|,  S_k = Σ_i a_ki,
    R_ki = a_ki / S_k (S_k > 0, 아니면 0),  ΔW_ki = η_head·mean_batch(δ_k·h_i·R_ki),  d_i = Σ_k δ_k·sign(W_ki)·R_ki (IT/L3 로 가는 표본별 교정)
    정답 행은 c < 0 인 연결만, 오답 아홉 행은 c > 0 인 연결만 고른다. 분류에 성공한 표본도 같은 규칙으로 배운다 (가장 강한 오답 하나만 고르지 않는다).
    S = 0 인 행은 비운다 (균등 분배·임의 선택·미세 상수 없음). ΔW 에 sign(W) 를 다시 곱하지 않고 d 를 h·배치 크기로 다시 나누지 않는다.
  피질 (v14 raw TRACE 그대로, 12 층 모두 학습 · V1/L4 의 LGN 입력 gain 까지 갱신하고 LGN 에서 멈춘다):
    ℓ_j = d_j·q_j·g_j·1[s_j > 0]·valid_j,   T_ji = |w_ji·x_i| / Σ_m |w_jm·x_m|  (분모 = A·B 의 유효 입력 전체, 0 이면 0),
    앞 층 교정 d_i = Σ_j sign(w0_ji)·T_ji·ℓ_j,   Δres_ji = η_edge·w0_ji·mean_batch(ℓ_j·λ_ji·x_i)
    (합산 λ = 1, min 결합: 작은 가지 1 · 큰 가지 0 · 동률 1/2. λ 는 국소 갱신에만 쓰고 T 에는 곱하지 않는다.)
    w = w0·γ, γ = 1 + res, res = 0 에서 시작, 갱신 뒤 γ ∈ [0.05, 4] 로 투영. 패딩·구조상 비활성 연결은 순방향·역방향·갱신에 기여하지 않는다.
  한 학습 배치: 순방향 한 번 (예측 + 흔적) → 갱신 전 W·gain 으로 δ·c·M·R·d 와 모든 피질 갱신 후보 계산 → 역방향 한 번 (12 층) →
    W 와 12 층 gain 을 한꺼번에 적용. train 정확도·CE 는 갱신 전 예측에서 누적한다. dev·test 는 흔적 기록·갱신 없이 순방향만.
  학습 끝 → dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 epoch (epoch 1~E 가운데; epoch 0 = 학습 전 기준값, 선택 후보 아님)
    → selection.json 저장 → 그 상태로 test 1 회 (test 입력 본문·레이블은 이때 처음 연다).

[필수 패키지] — 자동으로 설치하지 않는다
  Python 3.10 이상 · NumPy · PyTorch (CUDA 판이면 GPU, 아니면 CPU 로 계산)
      pip install numpy
      PyTorch: https://pytorch.org 설치 안내에서 자기 환경 (CPU / CUDA) 명령을 고른다. 예) pip install torch
  Pillow·Matplotlib·MNIST 원본·예전 실험 소스는 필요 없다. 인터넷에 연결하지 않는다.

[입력] 읽기만 한다 (같은 메뉴에서 위치만 바꿀 수 있다)
  1) 초기값과 분할 (v12 run 폴더): config.json · frozen_stem.npz (q·threshold 56,948 · W0 (10,146) · b0 (10,)) · split_ids.npz · cache_manifest.json
     기본 C:\\Users\\ginok\\PyCharmMiscProject\\runs_v12\\run_20261123_043527
  2) LGN 입력 캐시 (v14 run 의 cache 폴더): cache_manifest_v14.json · lgn_train.npy · lgn_dev.npy · lgn_test.npy (행당 float32 4,096 개)
     기본 C:\\Users\\ginok\\PyCharmMiscProject\\runs_v14\\run_20261202_212654\\cache
     같은 폴더의 v1l3_*.npy · v2l3_*.npy (예전 gain 의 V1·V2 출력) 는 열지 않는다. 캐시를 다시 만들거나 내려받지 않는다.
  분할·라벨·캐시가 맞지 않으면 파일 이름과 원인을 보이고 멈춘다.

[PyCharm 에서 실행] 이 파일을 열고 Run → 메뉴 1 (Enter) → 두 입력 경로 (Enter = 그대로) → epoch 예산 (Enter = 10)
  → 경로·자료 확인 → 학습 → dev 로 최적 epoch 선택 → test 1 회 → 결과 경로 출력. 장치는 CUDA 가 되면 GPU, 아니면 CPU.
  명령 줄 (보조): python cortex_v16_sign_selected_trace_all_regions.py [--baseline <폴더>] [--lgn <폴더>] [--epochs N] [--device auto|cpu|cuda] [--yes] [--new]

[중단과 재개] Ctrl+C 한 번: 진행 중 배치를 끝까지 적용한 경계에서 저장하고 멈춘다 (두 번: 즉시 멈춤, 마지막 저장 지점은 그대로).
  다시 Run → 메뉴 1 → 같은 입력이면 미완료 실행을 찾아 이어 갈지 묻는다 (Enter = 이어 가기). 소스·설정·입력·장치가 같은 실행만 이어 간다.
  epoch 순서·배치 위치·W·12 층 gain·누적 지표를 복원한다. 강제 종료면 마지막 checkpoint (epoch 끝, epoch 중 약 10 분 간격) 부터 다시 계산한다.
  test 결과가 저장된 실행은 test 를 다시 하지 않는다.

[결과] 이 .py 옆 runs_v16/run_<날짜_시각>/
  config.json (설정·입력 출처·장치·구조) · state.json · epochs.csv · layers_by_epoch.csv · history.json · last.npz (재개용) · best.npz ·
  selection.json · test_result.json (test 정확도·CE·10×10 혼동행렬) · test_confusion.csv · summary_ko.txt

[계산 규모] 유효 gain 8,929,254 개 (V1/L2 8,841,216 개, ELL 칸 12,582,912 개) + W 1,460 개를 매 배치 갱신한다. 기본 10 epoch × 3,125 배치.
  남은 시간은 처음 배치들을 잰 뒤에만 표시한다 (측정 전 추정값을 쓰지 않는다).

[개발 검증 기록 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것] (Linux 컨테이너 CPU 4 코어 · Python 3.13 · PyTorch 2.10 CPU · NumPy 2.5)
  한 것:
   · 개발 검산 (--self-test, 메뉴에는 없다; 합성 소배치·작은 구조) 30/30:
     두 클래스 손계산 — logits (−1, 2) · t = 0.952574127 · 두 클래스 모두 첫 입력만 선택 · ΔW/η 행 (t, 0)·(−t, 0) · IT 교정 (−2t, 0) ·
     복수 선택 R = (1/4, 3/4, 0) · 빈 행·h = 0·δ = 0 에서 NaN 없이 0 · 표본·클래스별 반복문 참조와 일치 · 서로 다른 레이블의 배치 = 개별 평균 ·
     W·ΔW ≤ 0 · d_IT ≤ 0 · 작은 12 층 구조 (실제 구조 함수에 작은 설정): float64 엔진 = 간선 목록 밀집 참조 (순방향 상대 6e-16 · 12 층 모든
     유효 간선 Δres 4e-15 · V1/L4 입력 gain 까지 도달) · min 결합의 λ = 0 가지도 T 로 교정을 받음 · 억제성 간선 아래 양의 교정 ·
     조각 불변 (float64 2e-16, float32 9e-8) · 갱신 전 상태 · γ 투영 · NaN 거부 · 선택 전 test 거부 · 연속 = Ctrl+C 이어하기 = 강제 종료 이어하기 (비트 일치)
   · 실제 구조 (이 환경에서 만든 작은 v12 run: train 96 · dev 48 · test 48 과 그 run 으로 v14 가 만든 LGN 캐시):
     v16 엔진 = v14 엔진 비트 일치 (γ = 1 순방향 12 층 · v14 캐시의 V1/L3·V2/L3 행 · 임의 gain 의 순방향 · 같은 IT 교정에서 27 부품의 Δres) ·
     명령 줄 실행 (2 epoch → 선택 → test 1 회 → 요약) · Ctrl+C 와 kill -9 뒤 이어하기 = 연속 실행 (W·12 층 gain·epoch 기록·선택·test 비트 일치) ·
     메뉴 흐름 (표준 입력: 1 → 두 경로 → epoch 2 → Ctrl+C → 다시 Enter → 두 경로 → Enter = 이어 가기 → 완료, 결과는 명령 줄 연속 실행과 비트 일치; 0 = 종료) ·
     입력 거부: manifest 의 표본 순서 해시 변조 · lgn_train.npy 본문 1 바이트 변경 · lgn_test.npy 없음 → 시작 때 파일 이름·원인을 보이고 멈춤,
     lgn_test.npy 본문 손상 → 학습·선택 뒤 test 를 열 때에만 발견하고 멈춤
   · 전달된 baseline: 이 OS 에서는 V4 구조 해시가 기록과 달라 멈춘다 (아래 [주의]). V4 해시만 기록값으로 바꾼 개발용 확인에서 나머지 필수 검사 66 개 통과,
     전달된 cache_manifest_v14.json 의 기록·key 검사 36 개 통과 (lgn 배열 파일 3 개는 이 환경에 없다)
   · 이 CPU 에서 학습 배치 (16) 약 5.2 초 (순방향 + 12 층 TRACE + 적용)
  하지 못한 것: 사용자 LGN 배열 (50,000/10,000/10,000 행) 과 사용자 baseline 으로 실행 · CUDA·GPU 시간 · Windows·PyCharm 화면 · 10 epoch 정규 실행.
   이 실험의 정확도·시간은 측정하지 않았다.

[주의]
  · 구조 확인: V4 곡선 연결의 기하 경계 비교 (정확히 0 근처) 는 운영체제·수학 라이브러리에 따라 달라질 수 있다. 다시 만든 구조 해시가 baseline 기록과
    다르면 조용히 맞추지 않고 멈춘다 → v12·v14 를 실행한 PC 에서 실행한다.
  · 결정성: TF32·AMP 를 끄고 결정적 알고리즘을 요청한다 (warn_only). 같은 seed 라도 CPU/CUDA·PyTorch 판이 다르면 비트 단위로 같지 않을 수 있다.
  · test 는 예전 실험에서도 쓴 공식 MNIST test 라서 blind test 가 아니다. 한 seed 의 한 조건 결과다.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import functools
import gc
import hashlib
import io
import json
import math
import os
import signal
import sys
import tempfile
import threading
import time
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

VERSION = "16.0.0"
PROGRAM = "cortex_v16_sign_selected_trace_all_regions"
NUMERIC_IMPL = "v16-1 (v14 순방향·raw TRACE 연산 + 부호 선택 출력층)"

# ======================================================================
# 설정 — 한 조건. 실행 화면에서는 epoch 예산만 바꾼다 (seed·batch·η·gain 범위는 고정).
# ======================================================================
SETTINGS: dict[str, Any] = {
    "seed": 20251011, "epochs": 10, "batch_size": 16,
    "eta_head": 0.01, "eta_edge": 0.001,          # 가산 갱신 (momentum·Adam·decay·clipping·정규화 없음)
    "gain_min": 0.05, "gain_max": 4.0,            # γ ∈ [0.05, 4] ↔ res ∈ [−0.95, 3]
    "compute": {"memory_mb": 1024, "max_gather_elements": 1 << 25},     # v14 와 같은 조각 크기 (V1/L2 행·표본 조각)
    "save": {"min_seconds": 600.0},               # epoch 중 checkpoint 간격 (epoch 끝에는 항상 저장)
    "progress": {"min_seconds": 60.0},            # 진행 표시 간격
}

DEFAULT_BASELINE = r"C:\Users\ginok\PyCharmMiscProject\runs_v12\run_20261123_043527"
DEFAULT_LGN = r"C:\Users\ginok\PyCharmMiscProject\runs_v14\run_20261202_212654\cache"

V12_PROGRAM, V12_VERSION = "cortex_v12_frozen_v1v2_trace_v4it", "12.0.0"
V12_SOURCE_SHA256 = "8e250aff9734586bee8ee58e27fa2c3d5677c44cc5f75eed1112f0d99910bde4"
V12_RUN_FORMAT, V12_STEM_FORMAT, V12_CACHE_FORMAT = "cortex_v12/run_config/1", "cortex_v12/frozen_stem/1", "cortex_v12/feature_cache/1"
BASELINE_FILES = ("config.json", "frozen_stem.npz", "split_ids.npz", "cache_manifest.json")
V14_CACHE_FORMAT = "cortex_v14/common_cache/1"
LGN_MANIFEST = "cache_manifest_v14.json"
LGN_DIM = 4096
PREP_KEYS = ("image_size", "transparent_background", "retina", "logpolar")
EXPECTED = {"N": 56948, "valid_gains": 8929254, "valid_gains_V1/L2": 8841216, "head": (10, 146),
            "rows": {"train": 50000, "dev": 10000, "test": 10000}}

AREAS = ("V1", "V2", "V4", "IT")
LAYERS = ("L4", "L2", "L3")
ALL_KEYS = tuple(f"{a}/{l}" for a in AREAS for l in LAYERS)
N_CLASSES = 10
SPLITS = ("train", "dev", "test")
FIXED_MODE = "v4_fixed_geometry"
RUN_FORMAT = "cortex_v16/run_config/1"
STATE_FORMAT = "cortex_v16/train_state/1"
BEST_FORMAT = "cortex_v16/best/1"


# ======================================================================
# 공통 도구 (해시는 v12·v14 와 같은 방식 → 그 기록을 그대로 대조한다)
# ======================================================================
class V16Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류 (원인과 할 일을 담는다)."""


class InputError(V16Error):
    pass


class IntegrityError(V16Error):
    pass


class NumericalError(V16Error):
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
        raise V16Error("빈 경로다.")
    return Path(os.path.expandvars(os.path.expanduser(s)))


def ensure_dir(p: Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    probe = p / f".write_probe_{os.getpid()}_{time.time_ns()}"
    try:
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        raise V16Error(f"폴더에 쓸 수 없다: {p} ({exc})") from exc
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
    """Ctrl+C 첫 번째: 진행 중 배치를 끝까지 적용한 경계에서 저장하고 멈추도록 표시만 한다. 두 번째: 즉시 KeyboardInterrupt.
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
        say("\n[중단 요청] 진행 중 배치를 끝까지 적용한 경계에서 저장하고 멈춘다. 한 번 더 누르면 즉시 멈춘다 (마지막 저장 지점은 그대로).")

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
# PyTorch 계산 정책: float32 피질 (no_grad), float64 출력층 (NumPy), TF32·AMP 끔, 결정적 알고리즘 요청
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
    if not getattr(warnings.showwarning, "_v16", False):
        _orig = warnings.showwarning

        def _show(message: Any, category: Any, filename: Any, lineno: Any, file: Any = None, line: Any = None) -> None:
            txt = str(message)
            if "determinis" in txt and len(_DET_WARNINGS) < 50 and txt not in _DET_WARNINGS:
                _DET_WARNINGS.append(txt)
            _orig(message, category, filename, lineno, file, line)

        _show._v16 = True  # type: ignore[attr-defined]
        warnings.showwarning = _show
    if c in ("auto", "자동", ""):
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if c == "cpu":
        return torch.device("cpu")
    if c in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise V16Error("CUDA 장치를 쓸 수 없다 (torch.cuda.is_available() = False). 장치를 CPU 로 고르거나 CUDA 용 PyTorch 를 설치한다.")
        return torch.device("cuda")
    raise V16Error(f"장치는 자동 / CPU / CUDA 중 하나다 (입력: {choice!r}).")


def backend_id(device: "torch.device") -> dict[str, Any]:
    """이어하기 동일성에 쓰는 계산 구현 식별값 (장치 종류·라이브러리 판·GPU 이름)."""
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
    out["cpu_peak_rss_note_ko"] = "프로세스 전체의 지금까지 최고값"
    if device is not None and device.type == "cuda":
        out["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
        out["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
    else:
        out["cuda_peak_allocated_bytes"] = out["cuda_peak_reserved_bytes"] = "unavailable (CUDA 아님)"
    return out


class Meter:
    """계산 시간 계측기: lap() = 지난 기준점부터의 경과 (기준점을 옮긴다 → 같은 구간을 두 번 세지 않는다).
    재개하면 새 기준점에서 시작하므로 멈춰 있던 시간은 들어가지 않는다."""

    def __init__(self, clock: Callable[[], float] | None = None):
        self.clock = clock or time.perf_counter
        self.mark = self.clock()

    def lap(self) -> float:
        now = self.clock()
        dt, self.mark = max(0.0, now - self.mark), now
        return dt


def npy_header(path: Path) -> dict[str, Any]:
    """NPY 머리만 읽는다 (본문은 읽지 않는다): shape · dtype · fortran_order · 본문 시작 위치 · 예상 파일 크기."""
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


def npz_members(path: Path, names: Sequence[str]) -> tuple[dict[str, np.ndarray], dict[str, Any] | None, list[str]]:
    """NPZ 에서 이름을 지정한 배열만 읽는다 (나머지 배열 본문은 압축을 풀지 않는다). 반환: 배열 · __meta__ JSON · 전체 이름 목록."""
    try:
        with np.load(path, allow_pickle=False) as z:
            files = list(z.files)
            arrays = {k: np.asarray(z[k]).copy() for k in names if k in files}
            meta_raw = np.asarray(z["__meta__"]).copy() if "__meta__" in files else None
    except Exception as exc:                                    # noqa: BLE001 — 손상된 파일을 정상 상태로 읽지 않는다
        raise IntegrityError(f"{path} 를 읽을 수 없다 (손상되었거나 다른 형식): {type(exc).__name__}: {exc}") from exc
    meta = json.loads(bytes(meta_raw).decode("utf-8")) if meta_raw is not None else None
    return arrays, meta, files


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



class RetinaGeometry:
    """Retina/LGN 로그-극좌표 표본의 좌표·간격 (v12·v14 RetinaLGN.__init__ 과 같은 계산). 구조 재구성에만 쓴다.
    LGN 값 자체는 v14 가 만든 입력 캐시에서 읽으므로 영상 전처리 (흐림·표본) 는 이 파일에 없다."""

    def __init__(self, model: dict[str, Any]):
        lp = model["logpolar"]
        self.S = S = int(model["image_size"])
        self.cx = self.cy = (S - 1) / 2.0
        self.colors = list(model["areas"]["V1"]["color_channels"])
        self.maps = [f"{c}_{pol}" for c in self.colors for pol in ("on", "off")]
        self.n_maps = len(self.maps)
        self.r0 = float(lp["r0_px"])
        self.rmax = S / 2.0 - float(lp["rmax_margin_px"])
        self.phi_offset = float(lp["phi_offset_bins"])
        g = logpolar_positions(int(lp["n_r"]), int(lp["n_phi"]), self.r0, self.rmax, self.cx, self.cy, self.phi_offset)
        self.grid = g
        self.n_pos = int(lp["n_r"]) * int(lp["n_phi"])
        self.n_out = self.n_pos * self.n_maps
        x, y = g["x"], g["y"]
        if (x < 0).any() or (x > S - 1).any() or (y < 0).any() or (y > S - 1).any():
            raise V16Error("로그-극좌표 표본이 영상 밖에 있다 (MODEL logpolar.rmax_margin_px 확인).")
        self.sample_area_px2 = (g["spacing_r"] * g["spacing_phi"]).astype(np.float64)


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
            raise V16Error(f"{self.key}: 구조 배열 길이 오류")
        for g, ptr, src, w in (("A", self.a_ptr, self.a_src, self.a_w), ("B", self.b_ptr, self.b_src, self.b_w)):
            if len(ptr) != n + 1 or ptr[0] != 0 or (np.diff(ptr) < 0).any() or ptr[-1] != len(src) or len(src) != len(w):
                raise V16Error(f"{self.key}: 입력군 {g} CSR 형식 오류")
            if len(src) and (src.min() < 0 or src.max() >= self.n_src):
                raise V16Error(f"{self.key}: 입력군 {g} 주소가 원천 층 범위 밖")
            if not np.isfinite(w).all():
                raise V16Error(f"{self.key}: 입력군 {g} 가중치에 NaN/Inf")
        fa, fb = np.diff(self.a_ptr), np.diff(self.b_ptr)
        inact = self.missing if self.missing is not None else np.zeros(n, bool)
        if (fb[~self.op_min] > 0).any() or ((fa[self.op_min] == 0) | ((fb[self.op_min] == 0) & ~inact[self.op_min])).any():
            raise V16Error(f"{self.key}: min2 뉴런은 입력군 A·B 가 모두 있어야 하고 선형 뉴런에는 B 가 없어야 한다.")
        if self.name == "L3" and ((fa + fb) == 0).any():
            raise V16Error(f"{self.key}: 입력 없는 L3 출력이 있다.")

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
            raise V16Error(f"원천 주소 {src} 가 범위 [0,{self.n_src}) 밖이다.")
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


def _local_spacing(px: np.ndarray, py: np.ndarray, pre: RetinaGeometry, n_r: int, n_phi: int) -> np.ndarray:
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
def build_v1(m: dict[str, Any], pre: RetinaGeometry) -> list[LayerSpec]:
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
def build_v2(m: dict[str, Any], pre: RetinaGeometry, v1: LayerSpec) -> list[LayerSpec]:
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
def curve_candidates(pre: RetinaGeometry, l4: LayerSpec, l2_rf: np.ndarray, n_ch: int, chans: list[tuple[str, int, int]],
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
                    raise V16Error(f"V4 위치 {P} 와 {Q} 가 같은 좌표다.")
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


def build_v4(m: dict[str, Any], pre: RetinaGeometry, v2: LayerSpec) -> list[LayerSpec]:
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
def build_it(m: dict[str, Any], pre: RetinaGeometry, v4: LayerSpec) -> list[LayerSpec]:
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


def build_structure(m: dict[str, Any], pre: RetinaGeometry) -> tuple[dict[str, LayerSpec], dict[str, list[int]]]:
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
# 피질 엔진 (v14 Engine 의 순방향·raw TRACE 연산을 그대로 옮겼다 — PyTorch no_grad 전용, autograd 그래프를 만들지 않는다)
#   비매끄러운 점의 관례 (v14 와 같다): ReLU s = max(0, u − θ) 의 활성 = 1[s > 0] · min 결합 λ: 작은 가지 1 · 큰 가지 0 · 동률 1/2 ·
#   L6 g 는 그 순방향 값 그대로 고정 배율로 쓴다 · 구조상 비활성 뉴런·ELL 채움 칸은 0.
# ======================================================================
def _nograd(fn: Callable[..., Any]) -> Callable[..., Any]:
    """torch.no_grad 를 호출 때만 건다 (PyTorch 가 없어도 import 는 된다; 전역 grad 설정은 바꾸지 않는다)."""
    @functools.wraps(fn)
    def wrapper(*a: Any, **k: Any) -> Any:
        with torch.no_grad():
            return fn(*a, **k)
    return wrapper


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

    def gain(self, tt: TT, conf: Any) -> Any:
        B = int(conf.shape[0])
        pos_sum = conf.reshape(B, self.n_pos, self.n_ch).sum(-1)
        nb_sum = tt.pad_zero_col(pos_sum)[:, self.pos_nb].sum(-1)
        nb_n = torch.repeat_interleave(nb_sum, self.n_ch, dim=1)
        if not self.include_self:
            nb_n = torch.clamp(nb_n - conf, min=0.0)
        r = conf / (nb_n / self.nb_div + self.eps)
        x = 1.0 + self.kappa * (r - 1.0)
        return torch.where(self.has_nb, torch.clamp(x, min=self.g_min, max=self.g_max), torch.ones_like(x))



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
    """epoch 마다 실제 학습 배치 하나에서 잰 층별 교정 집계 (학습 갱신에는 쓰지 않는다): 도착한 교정 d 와 국소 신호 ℓ 의 |·| 평균·0·부호 비율."""

    def __init__(self) -> None:
        self.d: dict[str, dict[str, float]] = {}

    def _acc(self, key: str, name: str, t: Any) -> None:
        o = self.d.setdefault(key, {})
        tt = t.detach().double()
        o[f"{name}_n"] = o.get(f"{name}_n", 0.0) + float(tt.numel())
        o[f"{name}_sq"] = o.get(f"{name}_sq", 0.0) + float((tt * tt).sum().item())
        o[f"{name}_abs"] = o.get(f"{name}_abs", 0.0) + float(tt.abs().sum().item())
        o[f"{name}_zero"] = o.get(f"{name}_zero", 0.0) + float((tt == 0).sum().item())
        o[f"{name}_neg"] = o.get(f"{name}_neg", 0.0) + float((tt < 0).sum().item())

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
                    r[f"{nm}_neg_frac"] = o[f"{nm}_neg"] / n
                    r[f"{nm}_pos_frac"] = (n - o[f"{nm}_neg"] - o[f"{nm}_zero"]) / n
                    r[f"{nm}_n"] = int(n)
            if "cancel_abs_c" in o:
                den = o["cancel_abs_c"]
                r["sign_cancel"] = None if den == 0 else min(1.0, max(0.0, 1.0 - o["cancel_abs_dsrc"] / den))
            out[k] = r
        return out




class Engine:
    """12 층 사슬 (LGN → V1/L4 … IT/L3) 전체가 학습 대상. 순방향 하나 · raw TRACE 하나 (IT/L3 에서 출발해 V1/L4 의 입력 gain 까지, LGN 에서 멈춘다)."""

    def __init__(self, tt: TT, specs: dict[str, LayerSpec], model: dict[str, Any], q_full: np.ndarray, thr_full: np.ndarray, *,
                 gain_min: float, gain_max: float, memory_mb: int, keys: Sequence[str] = ALL_KEYS):
        self.tt = tt
        self.keys = tuple(keys)
        self.layers = [GainLayer(tt, specs[k], model, q_full[specs[k].start:specs[k].end], thr_full[specs[k].start:specs[k].end])
                       for k in self.keys]
        for li in range(1, len(self.layers)):
            if self.layers[li].src_key != self.layers[li - 1].key or self.layers[li].n_src != self.layers[li - 1].n:
                raise V16Error(f"엔진 층 사슬이 끊겼다: {self.layers[li - 1].key} → {self.layers[li].key}")
        self.by_key = {L.key: L for L in self.layers}
        for L in self.layers[1:]:
            L.ensure_T(tt)                                                  # 맨 아래 층 (V1/L4) 은 LGN 으로 교정을 보내지 않는다
        self.parts: list[Part] = [p for L in self.layers for p in L.parts()]
        self.in_key = specs[self.keys[0]].src_key
        self.in_dim = self.layers[0].n_src
        self.dim = self.layers[-1].n
        self.lo_res, self.hi_res = float(gain_min) - 1.0, float(gain_max) - 1.0
        self.elem_budget = max(1 << 16, int(int(memory_mb) * 2 ** 20 / 16))       # v12·v13·v14 와 같은 표본·칸 조각 상한
        self.n_learnable = sum(L.n_valid_edges for L in self.layers)
        self.chunk_log: dict[str, Any] = {}

    # ---------------------------------------------------------------- 순방향 (record: none / outs / trace)
    @_nograd
    def forward(self, x0: Any, *, record: str = "none") -> dict[str, Any]:
        """v14 와 같은 연산: A 합산 → (min2 뉴런) min(ΣA, ΣB) → 비활성 0 → 임계값 → ReLU → q → L6 배율."""
        tt = self.tt
        lay: dict[str, dict[str, Any]] = {}
        prev = x0
        for L in self.layers:
            xe = tt.pad_zero_col(prev)
            sa = L.A.apply(tt, xe)
            sb = L.B.apply(tt, xe) if L.B is not None else None
            if sb is not None:
                u = torch.where(L.op_min, torch.minimum(sa, sb), sa + sb)
                if L.invalid is not None:
                    u = torch.where(L.invalid, tt.zeros(u.shape), u)
            else:
                u = sa
            s = torch.clamp(u - L.thr, min=0.0)
            if L.invalid is not None:
                s = torch.where(L.invalid, tt.zeros(s.shape), s)
            conf = L.q * s
            g = L.l6.gain(tt, conf) if L.l6 is not None else None
            out = conf if g is None else g * conf
            if record == "outs":
                lay[L.key] = {"out": out}
            elif record == "trace":
                lay[L.key] = {"sa": sa, "sb": sb, "s": s, "g": g, "out": out}
            prev = out
        return {"x0": x0, "layers": lay, "h": prev}

    # ---------------------------------------------------------------- raw TRACE (v14 와 같은 식; 큰 층은 행·표본 조각)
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
        """d_top: IT/L3 출력에 도착한 표본별 교정 (B, 146). 층마다 ℓ = q·g·1[s>0]·valid·d 로 Σ_batch ℓ·λ·x 를 간선 칸마다 모으고
        (p.dg), 앞 층으로 d_src = Σ sign(w0)·T·ℓ 를 보낸다. V1/L4 에서는 갱신량만 모으고 끝낸다 (LGN 으로 보내지 않는다)."""
        d = d_top
        for li in range(len(self.layers) - 1, -1, -1):
            L = self.layers[li]
            r = rec["layers"][L.key]
            x = rec["x0"] if li == 0 else rec["layers"][self.layers[li - 1].key]["out"]
            ell = self._kappa(L, r) * d
            if stats is not None:
                stats.layer_in(L.key, d, ell)
            lamA, lamB = self._lambdas(L, r)
            d = self._route_layer(L, x, ell, lamA, lamB, need_src=(li > 0), stats=stats)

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
        """Δres = η_edge·w0·(Σ_batch ℓ·λ·x)/배치 표본 수 (v14 와 같은 곱 순서). 모은 값은 비운다. 부품 순서 = self.parts."""
        out = [None if p.dg is None else p.w0 * p.dg * (float(eta_edge) / float(n_batch)) for p in self.parts]
        self.clear_grads()
        return out

    @_nograd
    def propose(self, deltas: Sequence[Any]) -> list[tuple[Part, Any]]:
        """res_new = clip(res + Δ, γ_min − 1, γ_max − 1). NaN/Inf 가 있으면 어디인지 밝히고 적용하지 않는다."""
        todo, raws = [], []
        for p, d in zip(self.parts, deltas):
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

    # ---------------------------------------------------------------- 상태 (v12·v14 와 같은 이름 g.<영역>.<층>.<A|B><번호>)
    def gain_arrays(self, prefix: str = "g") -> dict[str, np.ndarray]:
        return {f"{prefix}.{p.name}": self.tt.to_np(p.res).astype(np.float32).copy() for p in self.parts}

    def load_gain_arrays(self, arrays: dict[str, np.ndarray], prefix: str = "g") -> None:
        names = {f"{prefix}.{p.name}" for p in self.parts}
        new = []
        for p in self.parts:
            k = f"{prefix}.{p.name}"
            if k not in arrays:
                raise IntegrityError(f"저장 상태에 gain 배열 {k} 가 없다 (다른 구조의 상태다).")
            a = np.asarray(arrays[k], np.float32)
            if a.shape != (p.r, p.K) or not np.isfinite(a).all() or a.min() < self.lo_res - 1e-6 or a.max() > self.hi_res + 1e-6:
                raise IntegrityError(f"gain 배열 {k} 의 모양·값이 올바르지 않다.")
            if np.any(a[~p.valid_np] != 0):
                raise IntegrityError(f"gain 배열 {k} 의 채움·비활성 칸이 0 이 아니다.")
            new.append(a)
        extra = [k for k in arrays if k.startswith(prefix + ".") and k not in names]
        if extra:
            raise IntegrityError(f"이 구조에 없는 gain 배열이 저장 상태에 있다: {extra[:4]}")
        for p, a in zip(self.parts, new):
            p.set_res(self.tt.f(a))

    def reset_gains(self) -> None:
        for p in self.parts:
            p.set_res(self.tt.zeros((p.r, p.K)))

    def gains_sha(self) -> str:
        h = hashlib.sha256()
        for p in self.parts:
            h.update(np.ascontiguousarray(self.tt.to_np(p.res).astype(np.float32)).tobytes())
        return h.hexdigest()

    def frozen_sha(self) -> str:
        """학습 중 바뀌면 안 되는 것: 모든 층의 q·threshold·w0·연결 주소."""
        h = hashlib.sha256()
        for L in self.layers:
            h.update(L.key.encode())
            h.update(self.tt.to_np(L.q).tobytes())
            h.update(self.tt.to_np(L.thr).tobytes())
            for p in L.parts():
                h.update(self.tt.to_np(p.w0).tobytes())
                h.update(self.tt.to_np(p.idx).tobytes())
        return h.hexdigest()

    @_nograd
    def gain_summary(self) -> dict[str, Any]:
        """층별 유효 간선의 γ 요약 (장치에서 줄인 뒤 스칼라만 옮긴다)."""
        out: dict[str, Any] = {}
        for L in self.layers:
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

    @_nograd
    def delta_summary(self, deltas: Sequence[Any]) -> dict[str, Any]:
        """한 배치의 gain 갱신 후보 Δres (투영 전) 를 층별로: 유효 간선 수 · 0 아닌 수 · |Δres| 평균."""
        acc: dict[str, list[float]] = {L.key: [0.0, 0.0] for L in self.layers}
        for p, d in zip(self.parts, deltas):
            if d is None:
                continue
            if p.valid_t is None:
                p.valid_t = self.tt.bool_(p.valid_np)
            v = d[p.valid_t]
            st = torch.stack([(v != 0).sum().double(), v.abs().double().sum()]).cpu().numpy()
            acc[p.layer][0] += float(st[0])
            acc[p.layer][1] += float(st[1])
        out = {}
        for L in self.layers:
            nz, sabs = acc[L.key]
            out[L.key] = {"valid": int(L.n_valid_edges), "nonzero": int(nz), "mean_abs": (sabs / L.n_valid_edges) if L.n_valid_edges else 0.0}
        return out

    def structure(self) -> list[dict[str, Any]]:
        return [{"layer": L.key, "n": L.n, "n_src": L.n_src, "edges": L.n_edges, "valid_edges": L.n_valid_edges,
                 "ell_slots": L.F, "inactive_neurons": int(L.invalid_np.sum()),
                 "min_neurons": int((L.op_min_np & ~L.invalid_np).sum()) if L.B is not None else 0, "q_zero_neurons": int((L.q_np == 0).sum()),
                 "l6": L.l6 is not None, "transposed_backward": L.T is not None,
                 "transposed_slots": (sum(int(i.numel()) for i, _w in L.T.parts) if L.T else 0)}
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
# 출력층 (float64, NumPy): b = 0 고정. 부호 선택 규칙 — 한 표본·한 클래스 행마다 선택과 정규화를 끝낸 뒤에만 배치 평균한다.
# ======================================================================
def onehot(y: np.ndarray, k: int = N_CLASSES) -> np.ndarray:
    y = np.asarray(y, np.int64)
    t = np.zeros((len(y), int(k)), np.float64)
    t[np.arange(len(y)), y] = 1.0
    return t


def head_forward(W: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z = h·Wᵀ (b = 0), p = softmax(z), log p = 안정적인 log-softmax (z − max − log Σ exp)."""
    with np.errstate(invalid="ignore", over="ignore"):
        z = h @ W.T
    if not np.isfinite(z).all():
        raise NumericalError("출력층 logit 에 NaN/Inf 가 있다 (피질 특징 또는 W 가 비유한).")
    m = z.max(axis=1, keepdims=True)
    e = np.exp(z - m)
    se = e.sum(axis=1, keepdims=True)
    return z, e / se, (z - m) - np.log(se)


def sign_selected_rule(W: np.ndarray, h: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """한 배치의 표본별 계산 (모두 갱신 전 W 로):
        δ = onehot(y) − p,  c_ki = W_ki·h_i,  M = 1[δ_k·c_ki < 0],  a = M·|c|,  S_k = Σ_i a_ki,  R = a/S (S > 0, 아니면 0),
        G_ki = δ_k·h_i·R_ki (표본별 출력 가중치 교정; 배치 평균은 호출한 쪽에서 실제 표본 수로 한 번),
        d_i = Σ_k δ_k·sign(W_ki)·R_ki (표본별 IT/L3 교정, h·배치 크기로 다시 나누지 않는다).
    클래스 수 K · 특징 수 D 에 무관하다 (개발 검산의 두 클래스 예에도 같은 함수를 쓴다)."""
    W = np.asarray(W, np.float64)
    h = np.asarray(h, np.float64)
    y = np.asarray(y, np.int64)
    K = W.shape[0]
    z, p, logp = head_forward(W, h)
    delta = onehot(y, K) - p                                          # (n, K)
    c = W[None, :, :] * h[:, None, :]                                 # (n, K, D) 실제 기여 W×h
    M = (delta[:, :, None] * c) < 0.0                                 # 정답 행: c < 0 · 오답 행: c > 0 (c = 0 · δ = 0 → 선택 안 함)
    a = np.where(M, np.abs(c), 0.0)
    S = a.sum(axis=2)                                                 # (n, K)
    R = np.divide(a, S[:, :, None], out=np.zeros_like(a), where=S[:, :, None] > 0.0)     # S = 0 인 행은 비운다
    G = delta[:, :, None] * h[:, None, :] * R
    d = (delta[:, :, None] * np.sign(W)[None, :, :] * R).sum(axis=1)  # (n, D)
    return {"z": z, "p": p, "logp": logp, "delta": delta, "M": M, "S": S, "R": R, "G": G, "G_sum": G.sum(axis=0), "d": d}


def rule_row_counts(r: dict[str, Any], y: np.ndarray) -> dict[str, float]:
    """S = 0 (빈 행) 수와 선택된 연결 수를 정답 행 · 오답 행으로 나눠 센다."""
    y = np.asarray(y, np.int64)
    n, K = r["S"].shape
    is_y = onehot(y, K).astype(bool)
    empty = r["S"] == 0.0
    sel = r["M"].sum(axis=2)
    return {"rows_correct": float(n), "rows_wrong": float(n * (K - 1)), "empty_correct": float(empty[is_y].sum()),
            "empty_wrong": float(empty[~is_y].sum()), "sel_correct": float(sel[is_y].sum()), "sel_wrong": float(sel[~is_y].sum())}


def margins(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """정답 점수 − 가장 큰 오답 점수 (표본별)."""
    i = np.arange(len(y))
    zo = z.copy()
    zo[i, y] = -np.inf
    return z[i, y] - zo.max(axis=1)


class EvalAcc:
    """분할 평가 누적 (배치 합을 float64 로 더한다): 정확도 · CE · 혼동행렬 · 평균 마진 · 평균 IT 활동 · (선택) 빈 행 비율."""

    def __init__(self) -> None:
        self.n = self.correct = 0
        self.ce = self.margin = self.h_sum = 0.0
        self.h_pos = self.h_cnt = 0
        self.conf = np.zeros((N_CLASSES, N_CLASSES), np.int64)
        self.rows: dict[str, float] = {}

    def add(self, z: np.ndarray, logp: np.ndarray, y: np.ndarray, h: np.ndarray, rule: dict[str, Any] | None = None) -> None:
        y = np.asarray(y, np.int64)
        i = np.arange(len(y))
        pred = z.argmax(axis=1)
        self.n += len(y)
        self.correct += int((pred == y).sum())
        self.ce += float((-logp[i, y]).sum())
        self.margin += float(margins(z, y).sum())
        self.h_sum += float(h.sum())
        self.h_pos += int((h > 0).sum())
        self.h_cnt += int(h.size)
        np.add.at(self.conf, (y, pred), 1)
        if rule is not None:
            for k, v in rule_row_counts(rule, y).items():
                self.rows[k] = self.rows.get(k, 0.0) + v

    def result(self) -> dict[str, Any]:
        n = max(1, self.n)
        out = {"n": self.n, "accuracy": self.correct / n if self.n else None, "correct": self.correct, "ce": self.ce / n,
               "margin_mean": self.margin / n, "it_mean": self.h_sum / max(1, self.h_cnt), "it_active_frac": self.h_pos / max(1, self.h_cnt),
               "confusion": self.conf.tolist()}
        if self.rows:
            out.update(rows_summary(self.rows))
        return out


def rows_summary(rows: dict[str, float]) -> dict[str, Any]:
    rc, rw = max(1.0, rows.get("rows_correct", 0.0)), max(1.0, rows.get("rows_wrong", 0.0))
    return {"empty_correct_frac": rows.get("empty_correct", 0.0) / rc, "empty_wrong_frac": rows.get("empty_wrong", 0.0) / rw,
            "selected_per_correct_row": rows.get("sel_correct", 0.0) / rc, "selected_per_wrong_row": rows.get("sel_wrong", 0.0) / rw}


def epoch_permutation(seed: int, epoch: int, n: int) -> np.ndarray:
    """train 순서: default_rng([seed, 1010, epoch(1부터), 11]).permutation(n) (v12·v14 epoch_permutation_main 과 같다)."""
    return np.random.default_rng([int(seed), 1010, int(epoch), 11]).permutation(int(n))


def better(acc: float | None, ce: float, best: dict[str, Any] | None) -> bool:
    """dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 epoch (나중 것은 엄격히 좋아야 한다)."""
    if acc is None:
        return False
    if best is None:
        return True
    return acc > best["dev_accuracy"] or (acc == best["dev_accuracy"] and ce < best["dev_ce"])


def W_stats(W: np.ndarray, W0: np.ndarray) -> dict[str, Any]:
    return {"W_l2": float(np.linalg.norm(W)), "W_abs_mean": float(np.abs(W).mean()), "W_zero": int((W == 0).sum()),
            "W_sign_changed_vs_W0": int((np.sign(W) != np.sign(W0)).sum()), "W_pos": int((W > 0).sum()), "W_neg": int((W < 0).sum())}


# ======================================================================
# 입력 검증: ① v12 run 폴더 (config · frozen_stem · split_ids · cache_manifest) ② v14 LGN 입력 캐시 (manifest + lgn_<분할>.npy).
#   맞지 않으면 파일 이름과 원인을 보이고 멈춘다 (조용히 맞추지 않는다). test 는 선택 전에는 기록·크기·NPY 머리·표본 ID 만 본다.
# ======================================================================
def _relpath(src: int, idx: int) -> str:
    return f"mnist/{'train' if int(src) == 0 else 'test'}/{int(idx):05d}.png"


def _jn(o: Any) -> Any:
    return json.loads(dumps(o, indent=None))


class Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.fails: list[str] = []

    def __call__(self, cid: str, ok: Any, detail: str, required: bool = True, fail: str | None = None) -> bool:
        """detail = 무엇을 확인했는가 (통과 기록에도 남는다), fail = 틀렸을 때 보일 원인 (없으면 detail)."""
        text = detail if (ok or not fail) else fail
        self.items.append({"id": cid, "ok": bool(ok), "required": required, "detail": text})
        if not ok and required:
            self.fails.append(f"[{cid}] {text}")
        return bool(ok)

    def stop_if_failed(self, what: str) -> None:
        if self.fails:
            raise InputError(f"{what} 실패 — 조용히 맞춰 읽지 않고 멈춘다:\n  " + "\n  ".join(self.fails))


def find_baseline(raw: Any) -> Path:
    """v12 run 폴더 (네 파일). 전달 패키지처럼 그 아래 baseline/ 에 있으면 그것을 쓴다."""
    p = clean_user_path(raw)
    if not p.is_dir():
        raise InputError(f"초기값·분할 폴더가 없다: {p}")
    for c in (p, p / "baseline"):
        if all((c / f).is_file() for f in BASELINE_FILES):
            return c.resolve()
    miss = [f for f in BASELINE_FILES if not (p / f).is_file()]
    raise InputError(f"초기값·분할 폴더 {p} 에 {', '.join(miss)} 이 없다. 필요한 파일: {', '.join(BASELINE_FILES)} (v12 run 폴더).")


def find_lgn(raw: Any) -> Path:
    """v14 LGN 입력 캐시 폴더 (cache_manifest_v14.json). v14 run 폴더를 고르면 그 아래 cache/ 를 쓴다."""
    p = clean_user_path(raw)
    if not p.is_dir():
        raise InputError(f"LGN 입력 캐시 폴더가 없다: {p}")
    for c in (p, p / "cache"):
        if (c / LGN_MANIFEST).is_file():
            return c.resolve()
    raise InputError(f"LGN 입력 캐시 폴더 {p} 에 {LGN_MANIFEST} 가 없다 (v14 run 폴더의 cache 폴더를 고른다).")


def baseline_identity(bdir: Path) -> dict[str, Any]:
    return {f: {"bytes": int((bdir / f).stat().st_size), "sha256": sha256_file(bdir / f)} for f in BASELINE_FILES}


def validate_baseline(bdir: Path) -> dict[str, Any]:
    """config.json (구조 설정) · frozen_stem.npz (q·threshold·W0·b0) · split_ids.npz (src·idx·y; test 레이블은 읽지 않는다) · v12 cache_manifest.json (출처)."""
    ck = Checks()
    t0 = time.perf_counter()
    files = baseline_identity(bdir)
    cfg = read_json(bdir / "config.json")
    ck("config.format", cfg.get("format") == V12_RUN_FORMAT, f"config.json 형식 {cfg.get('format')!r} (기대 {V12_RUN_FORMAT})")
    ck("config.program", cfg.get("program") == V12_PROGRAM and cfg.get("version") == V12_VERSION,
       f"config.json 프로그램 {cfg.get('program')} {cfg.get('version')} (기대 {V12_PROGRAM} {V12_VERSION})")
    ck("config.source_sha256", cfg.get("program_sha256") == V12_SOURCE_SHA256, f"config.json 출처 소스 SHA256 {str(cfg.get('program_sha256'))[:16]}…")
    settings, model = cfg.get("settings") or {}, cfg.get("model") or {}
    seed = settings.get("seed")
    ck("config.seed", isinstance(seed, int), f"config.json seed {seed!r}")
    ck("config.model_default", _jn(model) == _jn(V12_MODEL_DEFAULT), "config.json 모델 설정 = v12 기본 모델 (다르면 멈춘다: 확인된 기본 모델만 받는다)")
    ck.stop_if_failed("config.json 검증")
    seed = int(seed)
    say("  구조 재구성 (Retina/LGN 좌표 → V1 Gabor → V2 → V4 고정 기하 → IT) …")
    t1 = time.perf_counter()
    pre = RetinaGeometry(model)
    specs, ranges = build_structure(model, pre)
    hashes = struct_hashes(specs)
    edges = count_valid_edges(specs)
    N = ranges["IT/L3"][1]
    say(f"    {fmt_s(time.perf_counter() - t1)} · 뉴런 {N:,} · 유효 간선 {sum(edges.values()):,} (V1/L2 {edges['V1/L2']:,})")
    ck("structure.N", N == EXPECTED["N"], f"재구성 뉴런 수 {N:,} (기대 {EXPECTED['N']:,})")
    ck("structure.valid_gains", sum(edges.values()) == EXPECTED["valid_gains"] and edges["V1/L2"] == EXPECTED["valid_gains_V1/L2"],
       f"유효 gain {sum(edges.values()):,} · V1/L2 {edges['V1/L2']:,} (기대 {EXPECTED['valid_gains']:,} · {EXPECTED['valid_gains_V1/L2']:,})")
    st_arr, st_meta = load_npz(bdir / "frozen_stem.npz")
    st_meta = st_meta or {}
    ck("stem.format", st_meta.get("format") == V12_STEM_FORMAT and st_meta.get("version") == V12_VERSION, f"frozen_stem.npz 형식 {st_meta.get('format')!r}")
    ck("stem.seed", st_meta.get("seed") == seed, f"frozen_stem.npz seed {st_meta.get('seed')} / config {seed}")
    ck("stem.arrays", all(k in st_arr for k in ("q", "threshold", "W0", "b0")), f"frozen_stem.npz 배열 {sorted(st_arr)} (q·threshold·W0·b0 필요)")
    ck.stop_if_failed("frozen_stem.npz 검증")
    q, thr, W0, b0 = (st_arr[k] for k in ("q", "threshold", "W0", "b0"))
    ck("stem.N", st_meta.get("N") == N and q.shape == (N,) and thr.shape == (N,),
       f"frozen_stem.npz N 기록 {st_meta.get('N')} · q {q.shape} · threshold {thr.shape} / 재구성 {N}")
    ck("stem.dtype", q.dtype == np.float32 and thr.dtype == np.float32 and W0.dtype == np.float64 and b0.dtype == np.float64,
       f"frozen_stem.npz q {q.dtype} · threshold {thr.dtype} · W0 {W0.dtype} · b0 {b0.dtype}")
    ck("stem.layer_ranges", _jn(st_meta.get("layer_ranges")) == _jn(ranges), "frozen_stem.npz 12 층 뉴런 번호 범위 (기록 = 재구성; 길이만 보고 매핑하지 않는다)")
    sh = st_meta.get("struct_hash") or {}
    for a in AREAS:
        ck(f"structure.hash.{a}", sh.get(a) == hashes[a], f"frozen_stem.npz {a} 구조 해시 {hashes[a][:16]}… (기록 = 재구성)",
           fail=f"frozen_stem.npz {a} 구조 해시 기록 {str(sh.get(a))[:16]}… 이 재구성 {hashes[a][:16]}… 과 다르다"
           + (" — V4 곡선 연결의 기하 경계 비교 (정확히 0 근처) 는 운영체제·수학 라이브러리에 따라 달라질 수 있다. "
              "v12·v14 를 실행한 PC 에서 실행한다 (구조를 조용히 맞추지 않는다)." if a == "V4" else ""))
    ck("stem.head_shape", W0.shape == (N_CLASSES, specs["IT/L3"].n) == EXPECTED["head"] and b0.shape == (N_CLASSES,),
       f"frozen_stem.npz W0 {W0.shape} · b0 {b0.shape} (기대 {EXPECTED['head']} · (10,))")
    ck("stem.finite", all(np.isfinite(a).all() for a in (q, thr, W0, b0)), "frozen_stem.npz q·threshold·W0·b0 유한")
    ck.stop_if_failed("frozen_stem.npz 검증")
    ck("stem.W0_nonzero_signed", bool((W0 != 0).all() and (W0 > 0).any() and (W0 < 0).any()),
       f"W0 는 부호 있는 비영 행렬 (0 인 칸 {int((W0 == 0).sum())} · 양 {int((W0 > 0).sum())} · 음 {int((W0 < 0).sum())})")
    ck("stem.b0_zero", bool((b0 == 0).all()), f"b0 = 0 (이 실험은 b = 0 고정; 기록 b0 최대 |값| {float(np.abs(b0).max()):.3g})", required=False)
    v12k = [k for k in ALL_KEYS if k.split("/")[0] in ("V1", "V2")]
    stem_rec = st_meta.get("stem") or {}
    ck("stem.v1v2_q_thr_sha", stem_rec.get("q_sha256") == sha256_array(*[q[ranges[k][0]:ranges[k][1]] for k in v12k])
       and stem_rec.get("thr_sha256") == sha256_array(*[thr[ranges[k][0]:ranges[k][1]] for k in v12k]),
       "frozen_stem.npz V1·V2 q·threshold 해시 (기록 = 배열)")
    ck("stem.record_struct", (stem_rec.get("struct_hash") or {}).get("V1") == hashes["V1"] and (stem_rec.get("struct_hash") or {}).get("V2") == hashes["V2"],
       "frozen_stem.npz 줄기 기록의 V1·V2 구조 해시 = 재구성")
    ck("stem.q_range", float(q.min()) >= 0.0 and bool(np.isfinite(thr).all()), f"q ≥ 0 (최소 {float(q.min()):.4g}) · threshold 유한")
    ck.stop_if_failed("frozen_stem.npz 검증")
    # ---- split_ids.npz: train·dev 는 src·idx·y, test 는 src·idx 만 (test 레이블은 선택 뒤에)
    names = ["train.src", "train.idx", "train.y", "dev.src", "dev.idx", "dev.y", "test.src", "test.idx"]
    sp_arr, sp_meta, sp_files = npz_members(bdir / "split_ids.npz", names)
    sp_meta = sp_meta or {}
    ck("split.seed", sp_meta.get("seed") == seed, f"split_ids.npz seed {sp_meta.get('seed')} / config {seed}")
    ck("split.arrays", all(k in sp_arr for k in names) and "test.y" in sp_files, f"split_ids.npz 배열 (src·idx·y × train/dev/test) — 있는 것 {sorted(sp_files)}")
    ck.stop_if_failed("split_ids.npz 검증")
    split: dict[str, dict[str, np.ndarray]] = {}
    ids_sha, keys_ = {}, {}
    for s in SPLITS:
        a_src, a_idx = sp_arr[f"{s}.src"], sp_arr[f"{s}.idx"]
        ok_len = len(a_src) == len(a_idx) and (s == "test" or len(a_idx) == len(sp_arr[f"{s}.y"]))
        ck(f"split.{s}.dtype", a_src.dtype == np.int8 and a_idx.dtype == np.int64 and ok_len, f"split_ids.npz {s} src int8 · idx int64 · 길이 일치")
        ck(f"split.{s}.source", bool((a_src == (1 if s == "test" else 0)).all()), f"split_ids.npz {s} 출처 (train·dev = 공식 train, test = 공식 test)")
        lim = 60000 if s != "test" else 10000
        ck(f"split.{s}.idx_range", len(a_idx) > 0 and int(a_idx.min()) >= 0 and int(a_idx.max()) < lim, f"split_ids.npz {s} 번호 범위 0~{lim - 1}")
        key = a_src.astype(np.int64) * 1_000_000 + a_idx
        ck(f"split.{s}.unique", len(np.unique(key)) == len(key), f"split_ids.npz {s} 표본 ID 중복 없음 ({len(key):,})")
        keys_[s] = key
        ids_sha[s] = sha256_text("\n".join(sorted(_relpath(a, i) for a, i in zip(a_src.tolist(), a_idx.tolist()))))
        split[s] = {"src": a_src, "idx": a_idx}
        if s != "test":
            a_y = sp_arr[f"{s}.y"]
            split[s]["y"] = a_y.astype(np.int64)
            ck(f"split.{s}.labels", a_y.dtype.kind in "iu" and len(a_y) > 0 and int(a_y.min()) >= 0 and int(a_y.max()) < N_CLASSES,
               f"split_ids.npz {s} 레이블 0~9")
            ck(f"split.{s}.order_sha", (sp_meta.get("order_sha256") or {}).get(s) == sha256_array(a_src, a_idx, a_y),
               f"split_ids.npz {s} 행 순서 해시 (src·idx·y, 기록 = 배열)")
        if len(a_idx) != EXPECTED["rows"][s]:
            ck(f"split.{s}.expected_rows", False, f"split_ids.npz {s} {len(a_idx):,} 행 (사용자 v12 기록은 {EXPECTED['rows'][s]:,} 행) — 다른 분할이다",
               required=False)
    ck.stop_if_failed("split_ids.npz 검증")
    for s1, s2 in (("train", "dev"), ("train", "test"), ("dev", "test")):
        inter = int(np.intersect1d(keys_[s1], keys_[s2]).size)
        ck(f"split.disjoint.{s1}_{s2}", inter == 0, f"split_ids.npz {s1} ∩ {s2} = {inter}")
    ck("split.split_sha", sp_meta.get("split_sha256") == sha256_text(dumps({sp: ids_sha[sp] for sp in SPLITS}, indent=None)),
       "split_ids.npz 분할 해시 (ID 만)")
    # ---- v12 cache_manifest.json (분할·출처 확인용; v12 캐시 본문은 열지 않는다)
    book = read_json(bdir / "cache_manifest.json")
    ck("v12manifest.format", book.get("format") == V12_CACHE_FORMAT, f"cache_manifest.json 형식 {book.get('format')!r}")
    for s in SPLITS:
        ent = (book.get("files") or {}).get(f"cache_{s}") or {}
        key = ent.get("key") or {}
        if not ck(f"v12manifest.{s}.entry", bool(ent) and ent.get("key_sha256") == sha256_text(dumps(key, indent=None)),
                  f"cache_manifest.json cache_{s} 기록·키 해시"):
            continue
        ck(f"v12manifest.{s}.fields", key.get("split") == s and key.get("n") == len(split[s]["idx"]) and key.get("dim") == specs["V2/L3"].n
           and key.get("dtype") == "float32" and "V2/L3" in str(key.get("boundary")), f"cache_manifest.json cache_{s} 키 (분할·행·차원·경계)")
        ck(f"v12manifest.{s}.ids", key.get("ids_sha256") == ids_sha[s], f"cache_manifest.json cache_{s} 표본 ID 해시 = split_ids")
        if s != "test":
            ck(f"v12manifest.{s}.order", key.get("order_sha256") == sha256_array(split[s]["src"], split[s]["idx"], sp_arr[f"{s}.y"]),
               f"cache_manifest.json cache_{s} 행 순서 (레이블 포함)")
        ck(f"v12manifest.{s}.stem", _jn(key.get("stem")) == _jn(stem_rec), f"cache_manifest.json cache_{s} 동결 V1·V2 기록 = frozen_stem")
        ck(f"v12manifest.{s}.l6", _jn(key.get("l6")) == _jn(model.get("l6")), f"cache_manifest.json cache_{s} L6 설정 = config")
        prep = key.get("preprocessing") or {}
        ck(f"v12manifest.{s}.preprocessing", _jn({k: prep.get(k) for k in PREP_KEYS}) == _jn({k: model.get(k) for k in PREP_KEYS})
           and prep.get("color_channels") == model["areas"]["V1"]["color_channels"], f"cache_manifest.json cache_{s} 전처리 = config")
    ck.stop_if_failed("초기값·분할 폴더 검증")
    say(f"  초기값·분할 확인 ({fmt_s(time.perf_counter() - t0)}): train {len(split['train']['idx']):,} · dev {len(split['dev']['idx']):,} · "
        f"test {len(split['test']['idx']):,} (test 레이블은 선택 뒤에)")
    return {"cfg": cfg, "model": model, "seed": seed, "pre": pre, "specs": specs, "ranges": ranges, "hashes": hashes, "edges": edges, "N": N,
            "q": q, "thr": thr, "W0": np.asarray(W0, np.float64).copy(), "b0": np.asarray(b0, np.float64).copy(), "stem_meta": st_meta,
            "stem_rec": stem_rec, "split": split, "split_meta": sp_meta, "book": book, "files": files, "checks": ck.items, "bdir": bdir}


class LgnCache:
    """v14 LGN 입력 캐시 (cache_manifest_v14.json + lgn_<분할>.npy, 행당 float32 4,096). 읽기 전용 memmap 으로 필요한 배치만 읽는다.
    train·dev 는 시작할 때 본문 SHA256 까지, test 는 시작할 때 기록·크기·NPY 머리·표본 ID 만, 본문은 모델 선택 뒤 unlock_test() 에서."""

    def __init__(self, folder: Path):
        self.dir = Path(folder)
        self.man_path = self.dir / LGN_MANIFEST
        try:
            self.man = read_json(self.man_path)
        except (OSError, ValueError) as exc:
            raise InputError(f"{self.man_path} 를 읽을 수 없다: {exc}") from exc
        self.man_sha256 = sha256_file(self.man_path)
        self.verified: dict[str, dict[str, Any]] = {}
        self._mm: dict[str, Any] = {}

    def file(self, split: str) -> Path:
        return self.dir / f"lgn_{split}.npy"

    def identity(self) -> dict[str, Any]:
        """이어하기 판단용 (기록만, 본문을 읽지 않는다): manifest SHA256 · 분할별 key 해시 · 파일 SHA256·크기 기록."""
        out: dict[str, Any] = {"manifest_sha256": self.man_sha256}
        for s in SPLITS:
            ent = (self.man.get("splits") or {}).get(s) or {}
            fe = (ent.get("files") or {}).get("LGN") or {}
            out[s] = {"key_sha256": ent.get("key_sha256"), "sha256": fe.get("sha256"), "bytes": fe.get("bytes")}
        return out

    def check_split(self, ctx: dict[str, Any], split: str, ck: Checks, *, body: bool) -> None:
        man = self.man
        tag = f"{LGN_MANIFEST} splits['{split}']"
        if not ck("lgn.format", man.get("format") == V14_CACHE_FORMAT, f"{LGN_MANIFEST} 형식 {man.get('format')!r} (기대 {V14_CACHE_FORMAT})"):
            return
        ent = (man.get("splits") or {}).get(split)
        if not ck(f"lgn.{split}.entry", isinstance(ent, dict), f"{tag} 기록이 있다"):
            return
        key = ent.get("key") or {}
        sp = ctx["split"][split]
        n = len(sp["idx"])
        ck(f"lgn.{split}.complete", ent.get("complete") is True and ent.get("rows") == n and ent.get("rows_done") == n,
           f"{tag} 완료 표시 {ent.get('complete')} · 행 {ent.get('rows')} (완료 {ent.get('rows_done')}) / split_ids {split} {n:,} 행")
        ck(f"lgn.{split}.key_sha256", ent.get("key_sha256") == sha256_text(dumps(key, indent=None)), f"{tag} key 해시 (기록 = 다시 계산)",
           fail=f"{tag} key 해시가 기록과 다르다 — manifest 의 key 내용이 바뀌었다")
        ck(f"lgn.{split}.key_format", key.get("format") == V14_CACHE_FORMAT and key.get("split") == split and key.get("rows") == n,
           f"{tag} key 형식·분할·행 ({key.get('format')}, {key.get('split')}, {key.get('rows')})")
        ck(f"lgn.{split}.ids_order", key.get("ids_order_sha256") == sha256_array(sp["src"], sp["idx"]),
           f"{tag} 표본 ID 순서 해시 = split_ids.npz {split} (src·idx, v14 sha256_array 규약)",
           fail=f"{tag} 표본 ID 순서 해시가 split_ids.npz {split} (src·idx, v14 sha256_array 규약) 와 다르다 — 캐시 행이 이 분할의 표본·순서가 아니다")
        ck(f"lgn.{split}.preprocessing", _jn(key.get("preprocessing")) == _jn({k: ctx["model"][k] for k in PREP_KEYS}),
           f"{tag} 전처리 (영상 크기·Retina·로그-극좌표) = config.json")
        ck(f"lgn.{split}.struct_hash", _jn(key.get("struct_hash")) == _jn({a: ctx["hashes"][a] for a in ("V1", "V2")}),
           f"{tag} V1·V2 구조 해시 = 재구성")
        q, thr, rg = ctx["q"], ctx["thr"], ctx["ranges"]
        ks12 = {a: [k for k in ALL_KEYS if k.startswith(a)] for a in ("V1", "V2")}
        want = {a: sha256_array(*[q[rg[k][0]:rg[k][1]] for k in ks12[a]], *[thr[rg[k][0]:rg[k][1]] for k in ks12[a]]) for a in ("V1", "V2")}
        ck(f"lgn.{split}.stem_q_thr", _jn(key.get("stem_q_thr_sha256")) == want, f"{tag} V1·V2 q·threshold 해시 = frozen_stem.npz")
        ck(f"lgn.{split}.l6", _jn(key.get("l6")) == _jn(ctx["model"]["l6"]), f"{tag} L6 설정 = config.json")
        ck(f"lgn.{split}.dims", (key.get("dims") or {}).get("LGN") == LGN_DIM == ctx["specs"]["V1/L4"].n_src and key.get("dtype") == "float32",
           f"{tag} LGN 차원 {(key.get('dims') or {}).get('LGN')} · 형 {key.get('dtype')} (기대 {LGN_DIM} · float32)")
        fe = (ent.get("files") or {}).get("LGN") or {}
        fname = self.file(split).name
        ck(f"lgn.{split}.file_entry", fe.get("file") == fname and fe.get("dim") == LGN_DIM and isinstance(fe.get("bytes"), int)
           and isinstance(fe.get("sha256"), str), f"{tag} files.LGN 기록 (파일 {fe.get('file')!r} · 차원 {fe.get('dim')} · 크기·SHA256)")
        p = self.file(split)
        if not ck(f"lgn.{split}.file", p.is_file(), f"{p} 있음", fail=f"{p} 가 없다"):
            return
        size = int(p.stat().st_size)
        ck(f"lgn.{split}.bytes", size == fe.get("bytes"), f"{fname} 크기 {size:,} 바이트 = 기록",
           fail=f"{fname} 크기 {size:,} 바이트가 기록 {fe.get('bytes')} 와 다르다")
        try:
            hd = npy_header(p)
        except (OSError, ValueError, IntegrityError) as exc:
            ck(f"lgn.{split}.header", False, f"{fname} NPY 머리를 읽을 수 없다: {exc}")
            return
        ck(f"lgn.{split}.header", hd["shape"] == [n, LGN_DIM] and hd["dtype"] == "float32" and not hd["fortran_order"] and hd["expected_bytes"] == size,
           f"{fname} 모양 {hd['shape']} · 형 {hd['dtype']} (기대 [{n}, {LGN_DIM}] · float32 · C 순서 · 크기 일치)")
        if not body:
            return
        if ck.fails:
            return                                                       # 앞 검사에서 이미 틀렸으면 큰 본문을 해시하지 않는다
        t0 = time.perf_counter()
        sha = sha256_file(p)
        ck(f"lgn.{split}.sha256", sha == fe.get("sha256"), f"{fname} 본문 SHA256 {sha[:16]}… = 기록",
           fail=f"{fname} 본문 SHA256 {sha[:16]}… 가 기록 {str(fe.get('sha256'))[:16]}… 와 다르다 — 만든 뒤 바뀐 캐시")
        if sha == fe.get("sha256"):
            self.verified[split] = {"file": str(p), "bytes": size, "sha256": sha, "rows": n, "hash_s": round(time.perf_counter() - t0, 2),
                                    "key_sha256": ent.get("key_sha256"), "program_sha256": key.get("program_sha256"),
                                    "backend": key.get("backend"), "numeric_impl": key.get("numeric_impl"), "created_utc": ent.get("created_utc")}

    def validate_start(self, ctx: dict[str, Any]) -> dict[str, Any]:
        ck = Checks()
        t0 = time.perf_counter()
        for s in ("train", "dev"):
            self.check_split(ctx, s, ck, body=True)
        self.check_split(ctx, "test", ck, body=False)
        progs = {((self.man.get("splits") or {}).get(s) or {}).get("key", {}).get("program_sha256") for s in SPLITS}
        ck("lgn.same_program", len(progs) == 1, f"세 분할 캐시를 만든 프로그램 기록 {sorted(str(p)[:12] for p in progs)}", required=False)
        ck.stop_if_failed(f"LGN 입력 캐시 검증 ({self.dir})")
        say(f"  LGN 입력 캐시 확인 ({fmt_s(time.perf_counter() - t0)}): train {self.verified['train']['rows']:,} · dev {self.verified['dev']['rows']:,} 행 "
            f"(본문 SHA256 일치) · test 는 기록·크기·NPY 머리·표본 ID 만 (본문은 선택 뒤에)")
        return {"checks": ck.items, "verified": dict(self.verified), "identity": self.identity(), "dir": str(self.dir)}

    def unlock_test(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """모델 선택 (selection.json) 뒤에만 부른다: test 본문 SHA256 · test 레이블 · 레이블 포함 행 순서 해시."""
        ck = Checks()
        self.check_split(ctx, "test", ck, body=True)
        ck.stop_if_failed(f"test LGN 입력 검증 ({self.file('test')})")
        bdir = ctx["bdir"]
        arr, _meta, _f = npz_members(bdir / "split_ids.npz", ["test.y"])
        sp = ctx["split"]["test"]
        y = np.asarray(arr.get("test.y"))
        ck("test.labels", y.shape == sp["idx"].shape and y.dtype.kind in "iu" and int(y.min()) >= 0 and int(y.max()) < N_CLASSES,
           f"split_ids.npz test 레이블 {y.shape} · 범위 0~9")
        ck.stop_if_failed("test 레이블 검증")
        osha = sha256_array(sp["src"], sp["idx"], y)
        ck("test.order_sha", (ctx["split_meta"].get("order_sha256") or {}).get("test") == osha, "split_ids.npz test 행 순서 해시 (레이블 포함)")
        key = (((ctx["book"].get("files") or {}).get("cache_test") or {}).get("key") or {})
        ck("test.v12manifest_order", key.get("order_sha256") == osha, "cache_manifest.json cache_test 행 순서 해시 (레이블 포함)")
        ck.stop_if_failed("test 레이블 검증")
        return {"checks": ck.items, "y": y.astype(np.int64), "verified": self.verified["test"]}

    def open(self, split: str) -> np.ndarray:
        if split not in self.verified:
            raise IntegrityError(f"{self.file(split).name} 는 아직 확인되지 않았다" + (" (test 는 모델 선택 뒤에만 연다)." if split == "test" else "."))
        if split not in self._mm:
            mm = np.load(self.file(split), mmap_mode="r")
            if mm.shape != (int(self.verified[split]["rows"]), LGN_DIM) or mm.dtype != np.float32:
                raise IntegrityError(f"{self.file(split).name}: 모양·형이 확인한 기록과 다르다.")
            self._mm[split] = mm
        return self._mm[split]

    def close(self) -> None:
        self._mm.clear()
        gc.collect()


# ======================================================================
# 학습 (한 조건). 한 배치: 순방향 한 번 (record = trace) → 갱신 전 W 로 부호 선택 출력층 → 역방향 한 번 (12 층) →
#   W 와 12 층 gain 을 함께 적용 (반쯤 적용된 상태를 남기지 않는다). dev·test 는 순방향만 (흔적 기록·갱신 없음).
#   last.npz = 재개용 마지막 상태 (W·gain + 진행 상태 JSON, 원자적), best.npz = dev 선택 상태.
# ======================================================================
def evaluate(eng: Engine, W: np.ndarray, mm: Any, y: np.ndarray, B: int, stop: StopFlag | None = None, label: str = "",
             with_rule: bool = False) -> dict[str, Any]:
    """고정 상태 평가 (학습과 같은 배치 크기, 갱신 없음). with_rule = dev 의 빈 행 비율도 같은 순방향에서 센다."""
    acc = EvalAcc()
    for a0 in range(0, len(y), B):
        if stop is not None and stop.requested:
            raise Interrupted(f"{label} 평가 도중 멈춤 (이 평가는 이어 갈 때 처음부터 다시 한다)")
        h = eng.tt.to_np(eng.forward(eng.tt.f(mm[a0:a0 + B]))["h"]).astype(np.float64)
        yb = np.asarray(y[a0:a0 + B], np.int64)
        if with_rule:
            r = sign_selected_rule(W, h, yb)
            acc.add(r["z"], r["logp"], yb, h, r)
        else:
            z, _p, logp = head_forward(W, h)
            acc.add(z, logp, yb, h)
    return acc.result()


def gains_sha_of(arrays: dict[str, np.ndarray], eng: Engine, prefix: str = "g") -> str:
    """Engine.gains_sha() 와 같은 값 (이미 CPU 로 옮긴 배열에서 계산 → 장치에서 두 번 옮기지 않는다)."""
    h = hashlib.sha256()
    for p in eng.parts:
        h.update(np.ascontiguousarray(np.asarray(arrays[f"{prefix}.{p.name}"], np.float32)).tobytes())
    return h.hexdigest()


def params_sha_of(W: np.ndarray, gains_sha: str) -> str:
    return sha256_text(sha256_array(np.asarray(W, np.float64)) + gains_sha)


def where_text(st: dict[str, Any]) -> str:
    """저장 상태의 위치를 사람이 읽는 말로: 'epoch e 완료 · epoch e+1 배치 b 부터' 또는 '… 학습 배치를 모두 마쳤다 (dev 평가부터)'."""
    e, nb, b = int(st.get("epoch", -1)), st.get("batches_per_epoch"), int(st.get("next_batch", 0))
    if e < 0:
        return "학습 전 (epoch 0 기준 평가부터)"
    if nb and b >= int(nb):
        return f"epoch {e} 완료 · epoch {e + 1} 의 학습 배치 {int(nb):,} 개를 모두 마쳤다 (dev 평가부터)"
    return f"epoch {e} 완료 · epoch {e + 1} 배치 {b + 1:,}" + (f"/{int(nb):,}" if nb else "") + " 부터"


class Trainer:
    def __init__(self, run: Any):
        self.run = run
        S = run.S
        self.B, self.E = int(S["batch_size"]), int(S["epochs"])
        self.eta_h, self.eta_e = float(S["eta_head"]), float(S["eta_edge"])
        self.eng: Engine = run.engine
        self.W0 = np.asarray(run.W0, np.float64)
        self.W: np.ndarray = self.W0.copy()
        self.st: dict[str, Any] = {}
        self.meter = Meter(run.clock)

    # ---------------------------------------------------------------- 상태
    def params_sha(self) -> str:
        return params_sha_of(self.W, self.eng.gains_sha())

    def _init_state(self) -> None:
        self.eng.reset_gains()
        self.W = self.W0.copy()
        self.st = {"format": STATE_FORMAT, "epoch": -1, "next_batch": 0, "acc": {}, "probe": None, "history": [], "best": None, "seq": 0,
                   "perm_sha256_by_epoch": {}, "samples_seen": 0, "batches_done": 0,
                   "time": {"train_s": 0.0, "dev_s": 0.0, "save_s": 0.0, "ep_train_s": 0.0},
                   "start_params_sha256": self.params_sha(), "W0_sha256": sha256_array(self.W0), "frozen_sha": self.eng.frozen_sha(), "events": []}

    def _load(self) -> None:
        p = self.run.dir / "last.npz"
        if not p.is_file():
            self._init_state()
            return
        arrays, meta = load_npz(p)
        if not meta or meta.get("format") != STATE_FORMAT:
            raise IntegrityError(f"{p} 는 이 프로그램의 학습 상태가 아니다.")
        self.eng.load_gain_arrays(arrays, "g")
        W = np.asarray(arrays.get("W"), np.float64)
        if W.shape != self.W0.shape or not np.isfinite(W).all():
            raise IntegrityError(f"{p}: W 의 모양·값이 올바르지 않다.")
        self.W = W.copy()
        if params_sha_of(self.W, gains_sha_of(arrays, self.eng)) != meta.get("params_sha256"):
            raise IntegrityError(f"{p} 의 W·gain 해시가 상태 기록과 다르다 (손상된 저장).")
        if self.eng.frozen_sha() != meta.get("frozen_sha") or sha256_array(self.W0) != meta.get("W0_sha256"):
            raise IntegrityError(f"{p}: 고정 파라미터 (q·threshold·w0·주소) 또는 W0 가 시작 때와 다르다.")
        self.st = meta
        say(f"  저장된 상태를 읽었다: {where_text(meta)} · 본 표본 {int(meta.get('samples_seen', 0)):,}")

    def save(self, new_best: bool = False) -> None:
        """(새 best 이면 best.npz 먼저) → last.npz → history.json → state.json. 모두 임시 파일 + 교체로 원자적으로 쓴다."""
        run, st = self.run, self.st
        with run.stop.critical():
            st["seq"] = int(st.get("seq", 0)) + 1
            st["utc"] = utc_now()
            arrays = {"W": self.W, **self.eng.gain_arrays("g")}
            st["params_sha256"] = params_sha_of(self.W, gains_sha_of(arrays, self.eng))
            if new_best:
                if st["best"]["params_sha256"] != st["params_sha256"]:
                    raise IntegrityError("best 기록과 저장할 상태의 해시가 다르다.")
                save_npz(run.dir / "best.npz", arrays, {"format": BEST_FORMAT, "best": st["best"]}, compress=False)
            save_npz(run.dir / "last.npz", arrays, st, compress=False)
            write_json(run.dir / "history.json", {"format": "cortex_v16/history/1", "seq": st["seq"], "history": st.get("history", [])})
            run.on_trainer_save(st)

    # ---------------------------------------------------------------- 한 배치
    def step(self, x0: Any, y: np.ndarray, probe: bool) -> tuple[list[tuple[Part, Any]], np.ndarray, dict[str, Any], np.ndarray, dict[str, Any] | None]:
        """δ·c·M·R·d·ΔW 와 피질 갱신 후보를 모두 갱신 전 W·gain 으로 계산한다 (적용은 호출한 쪽에서 한 번에)."""
        eng, W = self.eng, self.W
        n = len(y)
        rec = eng.forward(x0, record="trace")                               # 예측과 흔적을 같은 순방향 한 번에서
        h = eng.tt.to_np(rec["h"]).astype(np.float64)
        r = sign_selected_rule(W, h, y)
        dW = self.eta_h * (r["G_sum"] / float(n))                         # ΔW = η_head·mean_batch(δ·h·R) — 실제 표본 수로 한 번
        stats = TraceStats() if probe else None
        try:
            eng.route_back(rec, eng.tt.f(r["d"]), stats)                   # d 는 표본별 그대로 (h·배치 크기로 다시 나누지 않는다)
        except BaseException:
            eng.clear_grads()
            raise
        del rec
        deltas = eng.trace_deltas(self.eta_e, n)                            # Δres = η_edge·w0·mean_batch(ℓ·λ·x)
        pr = self._probe(r, deltas, stats) if probe else None
        todo = eng.propose(deltas)
        Wn = W + dW
        if not np.isfinite(Wn).all():
            raise NumericalError("출력층 W 갱신 후보에 NaN/Inf 가 있다 (이 배치를 적용하지 않는다).")
        return todo, Wn, r, dW, pr

    def _probe(self, r: dict[str, Any], deltas: Sequence[Any], stats: TraceStats | None) -> dict[str, Any]:
        """epoch 의 첫 학습 배치 (실제 학습 배치) 에서: d_IT 부호 비율 · 층/영역별 도착 교정 |d| · 국소 신호 |ℓ| · gain 갱신 후보 Δres."""
        d = r["d"]
        ts = stats.result() if stats is not None else {}
        ds = self.eng.delta_summary(deltas)
        layers: dict[str, Any] = {}
        for L in self.eng.layers:
            t = ts.get(L.key, {})
            layers[L.key] = {"d_mean_abs": t.get("d_mean_abs", 0.0), "d_zero_frac": t.get("d_zero_frac"), "d_neg_frac": t.get("d_neg_frac"),
                             "d_pos_frac": t.get("d_pos_frac"), "ell_mean_abs": t.get("ell_mean_abs", 0.0), "ell_zero_frac": t.get("ell_zero_frac"),
                             "sign_cancel": t.get("sign_cancel"), "d_n": t.get("d_n", 0), "dres_valid": ds[L.key]["valid"],
                             "dres_nonzero": ds[L.key]["nonzero"], "dres_mean_abs": ds[L.key]["mean_abs"]}
        areas: dict[str, Any] = {}
        for a in AREAS:
            ks = [k for k in ALL_KEYS if k.startswith(a + "/") and k in layers]
            dn = sum(layers[k]["d_n"] for k in ks)
            ev = sum(layers[k]["dres_valid"] for k in ks)
            areas[a] = {"d_mean_abs": (sum(layers[k]["d_mean_abs"] * layers[k]["d_n"] for k in ks) / dn) if dn else 0.0,
                        "ell_mean_abs": (sum(layers[k]["ell_mean_abs"] * layers[k]["d_n"] for k in ks) / dn) if dn else 0.0,
                        "dres_nonzero": int(sum(layers[k]["dres_nonzero"] for k in ks)), "dres_valid": int(ev),
                        "dres_mean_abs": (sum(layers[k]["dres_mean_abs"] * layers[k]["dres_valid"] for k in ks) / ev) if ev else 0.0}
        return {"batch_n": int(d.shape[0]), "dIT_neg_frac": float((d < 0).mean()), "dIT_zero_frac": float((d == 0).mean()),
                "dIT_pos_frac": float((d > 0).mean()), "dIT_min": float(d.min()), "dIT_max": float(d.max()), "layers": layers, "areas": areas}

    def _accumulate(self, r: dict[str, Any], y: np.ndarray, dW: np.ndarray, cross: int) -> None:
        a = self.st.setdefault("acc", {})
        n = len(y)
        i = np.arange(n)
        add = rule_row_counts(r, y)
        add.update(n=float(n), correct=float((r["z"].argmax(axis=1) == y).sum()), ce_sum=float((-r["logp"][i, y]).sum()), batches=1.0,
                   cross=float(cross), dW_fro_sum=float(np.linalg.norm(dW)), dIT_neg=float((r["d"] < 0).sum()),
                   dIT_zero=float((r["d"] == 0).sum()), dIT_n=float(r["d"].size))
        for k, v in add.items():
            a[k] = float(a.get(k, 0.0)) + v
        a["dIT_max"] = max(float(a.get("dIT_max", -math.inf)), float(r["d"].max()))

    # ---------------------------------------------------------------- epoch 기록
    def _row(self, e: int, dev: dict[str, Any], train_s: float, dev_s: float) -> dict[str, Any]:
        a = self.st.get("acc") or {}
        n = int(a.get("n", 0))
        nbat = int(a.get("batches", 0))
        row: dict[str, Any] = {"epoch": e, "train_n": n, "train_accuracy": (a["correct"] / n) if n else None,
                               "train_ce": (a["ce_sum"] / n) if n else None}
        tr = rows_summary(a) if n else {}
        for k in ("empty_correct_frac", "empty_wrong_frac", "selected_per_correct_row", "selected_per_wrong_row"):
            row[f"train_{k}"] = tr.get(k)
        row.update(dev_accuracy=dev["accuracy"], dev_ce=dev["ce"], dev_margin_mean=dev["margin_mean"], dev_it_mean=dev["it_mean"],
                   dev_it_active_frac=dev["it_active_frac"])
        for k in ("empty_correct_frac", "empty_wrong_frac", "selected_per_correct_row", "selected_per_wrong_row"):
            row[f"dev_{k}"] = dev.get(k)
        row.update(W_stats(self.W, self.W0))
        row.update(W_sign_cross_events=int(a.get("cross", 0)), dW_fro_mean=(a["dW_fro_sum"] / nbat) if nbat else None,
                   train_dIT_neg_frac=(a["dIT_neg"] / a["dIT_n"]) if a.get("dIT_n") else None,
                   train_dIT_zero_frac=(a["dIT_zero"] / a["dIT_n"]) if a.get("dIT_n") else None,
                   train_dIT_max=a.get("dIT_max") if n else None)
        row.update(train_s=round(train_s, 3), dev_s=round(dev_s, 3), samples_per_s=(n / train_s) if (n and train_s > 0) else None,
                   batch_s_mean=(train_s / nbat) if (nbat and train_s > 0) else None, utc=utc_now(), dev_confusion=dev["confusion"],
                   probe=self.st.get("probe"), gain=self.eng.gain_summary())
        return row

    def _dev(self, mm: Any, y: np.ndarray, e: int) -> tuple[dict[str, Any], float]:
        sync(self.eng.tt.dev)
        self.st["time"]["ep_train_s"] = float(self.st["time"].get("ep_train_s", 0.0)) + (self.meter.lap() if e > 0 else 0.0)
        if e == 0:
            self.meter.lap()
        res = evaluate(self.eng, self.W, mm, y, self.B, self.run.stop, f"epoch {e} dev", with_rule=True)
        sync(self.eng.tt.dev)
        return res, self.meter.lap()

    # ---------------------------------------------------------------- 실행
    def execute(self) -> dict[str, Any]:
        run, eng = self.run, self.eng
        self._load()
        st = self.st
        mm_tr, y_tr = run.data("train")
        mm_dv, y_dv = run.data("dev")
        n = len(y_tr)
        nb = int(math.ceil(n / self.B))
        if st.get("batches_per_epoch") not in (None, nb):
            raise IntegrityError(f"저장 상태의 epoch 당 배치 수 ({st.get('batches_per_epoch')}) 가 지금 ({nb}) 과 다르다.")
        st["batches_per_epoch"] = nb
        self.meter = Meter(run.clock)
        say(f"\n[학습] {self.E} epoch × {nb:,} 배치 (배치 {self.B}, 마지막 배치 {n - (nb - 1) * self.B}) · 유효 gain {eng.n_learnable:,} + W {self.W.size:,} · "
            f"η_head {self.eta_h} · η_edge {self.eta_e} · 장치 {eng.tt.dev} · 모델 상태 약 {fmt_bytes(eng.state_bytes())}"
            + ("" if int(st["epoch"]) < 0 else f" — {where_text(st)} 에서 이어 간다"))
        if int(st["epoch"]) < 0:
            dev, dev_s = self._dev(mm_dv, y_dv, 0)
            row = self._row(0, dev, 0.0, dev_s)
            row.update(new_best=False, best_epoch=None)
            st["history"].append(row)
            st["time"]["dev_s"] = float(st["time"]["dev_s"]) + dev_s
            st["epoch"], st["next_batch"], st["acc"], st["probe"] = 0, 0, {}, None
            self.save()
            self.meter.lap()
            run.write_tables(st["history"])
            say(f"  [epoch 0/{self.E}] (학습 전 기준, 선택 후보 아님) dev {fmt_pct(row['dev_accuracy'])} · CE {row['dev_ce']:.4f} · "
                f"마진 {row['dev_margin_mean']:.4f} · IT 평균 {row['dev_it_mean']:.4g} · 빈 행 (정답/오답) {fmt_pct(row['dev_empty_correct_frac'])} / "
                f"{fmt_pct(row['dev_empty_wrong_frac'])} · dev {fmt_s(dev_s)}")
        save_every = float(run.S["save"]["min_seconds"])
        prog_every = float(run.S["progress"]["min_seconds"])
        t_save = t_prog = run.clock()
        b_sess, t_batches, eta_shown = 0, 0.0, False                       # 이 세션의 배치 수 · 배치 계산 시간 합 (dev·저장 제외)
        while int(st["epoch"]) < self.E:
            e = int(st["epoch"]) + 1
            perm = epoch_permutation(run.seed, e, n)
            psha = sha256_array(perm)
            old = st.setdefault("perm_sha256_by_epoch", {}).get(str(e))
            if old is not None and old != psha:
                raise IntegrityError(f"epoch {e} 의 train 순서가 저장 기록과 다르다 (seed·표본 수 확인).")
            st["perm_sha256_by_epoch"][str(e)] = psha
            for bi in range(int(st["next_batch"]), nb):
                t_b0 = run.clock()
                idx = perm[bi * self.B:(bi + 1) * self.B]
                y = np.asarray(y_tr[idx], np.int64)
                x0 = eng.tt.f(mm_tr[idx])
                try:
                    todo, Wn, r, dW, pr = self.step(x0, y, probe=(bi == 0))
                except NumericalError as exc:
                    st.setdefault("events", []).append({"utc": utc_now(), "numerical_error": str(exc), "epoch": e, "batch": bi + 1})
                    st["time"]["ep_train_s"] = float(st["time"].get("ep_train_s", 0.0)) + self.meter.lap()
                    self.save()                                             # 직전 일관된 상태 (이 배치는 적용하지 않았다) 와 오류 위치를 저장
                    raise NumericalError(f"epoch {e} 배치 {bi + 1}: {exc} — 직전 일관된 상태와 위치를 저장하고 멈춘다.") from None
                with run.stop.critical():                                   # W 와 12 층 gain 을 함께 적용
                    cross = int(np.count_nonzero(np.sign(Wn) != np.sign(self.W)))
                    eng.commit(todo)
                    self.W = Wn
                    self._accumulate(r, y, dW, cross)
                    if pr is not None:
                        st["probe"] = pr
                    st["next_batch"] = bi + 1
                    st["samples_seen"] = int(st.get("samples_seen", 0)) + len(y)
                    st["batches_done"] = int(st.get("batches_done", 0)) + 1
                del todo, r
                b_sess += 1
                if not eta_shown and b_sess == 10:
                    sync(eng.tt.dev)
                t_batches += run.clock() - t_b0
                if not eta_shown and b_sess == 10:
                    per = t_batches / b_sess
                    left = (self.E - e) * nb + (nb - bi - 1)
                    say(f"    처음 {b_sess} 배치 측정: {per:.3f} 초/배치 → 남은 학습 배치 약 {fmt_s(per * left)} (dev 평가·저장 제외, 이 실행의 측정값)")
                    eta_shown = True
                now = run.clock()
                if (bi + 1 < nb and now - t_save >= save_every) or run.stop.requested:
                    sync(eng.tt.dev)
                    st["time"]["ep_train_s"] = float(st["time"].get("ep_train_s", 0.0)) + self.meter.lap()
                    self.save()
                    st["time"]["save_s"] = float(st["time"].get("save_s", 0.0)) + self.meter.lap()
                    t_save = run.clock()
                if run.stop.requested:
                    raise Interrupted(f"epoch {e} 배치 {bi + 1}/{nb} 에서 멈춤 (이 배치까지 적용하고 저장했다)")
                if bi + 1 < nb and now - t_prog >= prog_every:
                    a = st["acc"]
                    done_b = (e - 1) * nb + bi + 1
                    per = t_batches / max(1, b_sess)
                    say(f"    epoch {e}/{self.E} 배치 {bi + 1:,}/{nb:,} (전체 {100.0 * done_b / (self.E * nb):.1f}%) · train (갱신 전 예측) 정확도 "
                        f"{fmt_pct(a['correct'] / max(1.0, a['n']))} · CE {a['ce_sum'] / max(1.0, a['n']):.4f} · {per:.3f} 초/배치 · "
                        f"남은 학습 약 {fmt_s(per * ((self.E - e) * nb + nb - bi - 1))}")
                    t_prog = now
            sync(eng.tt.dev)
            try:
                dev, dev_s = self._dev(mm_dv, y_dv, e)
            except Interrupted:
                self.save()
                raise
            train_s = float(st["time"]["ep_train_s"])
            row = self._row(e, dev, train_s, dev_s)
            new_best = better(dev["accuracy"], dev["ce"], st.get("best"))
            if new_best:
                st["best"] = {"epoch": e, "dev_accuracy": dev["accuracy"], "dev_ce": dev["ce"], "params_sha256": self.params_sha(), "utc": utc_now()}
            row.update(new_best=bool(new_best), best_epoch=st["best"]["epoch"])
            st["history"].append(row)
            st["time"]["train_s"] = float(st["time"]["train_s"]) + train_s
            st["time"]["dev_s"] = float(st["time"]["dev_s"]) + dev_s
            st["time"]["ep_train_s"] = 0.0
            st["epoch"], st["next_batch"], st["acc"], st["probe"] = e, 0, {}, None
            self.save(new_best=new_best)
            st["time"]["save_s"] = float(st["time"].get("save_s", 0.0)) + self.meter.lap()
            t_save = run.clock()
            run.write_tables(st["history"])
            mem = mem_record(eng.tt.dev)
            pr = row.get("probe") or {}
            say(f"  [epoch {e}/{self.E}] train (갱신 전) {fmt_pct(row['train_accuracy'])} · CE {row['train_ce']:.4f} | dev {fmt_pct(row['dev_accuracy'])} · "
                f"CE {row['dev_ce']:.4f} · 마진 {row['dev_margin_mean']:.4f} · IT 평균 {row['dev_it_mean']:.4g} | 빈 행 정답/오답 "
                f"{fmt_pct(row['train_empty_correct_frac'])}/{fmt_pct(row['train_empty_wrong_frac'])} · ‖W‖ {row['W_l2']:.4f} · 부호 교차 "
                f"{row['W_sign_cross_events']} | d_IT<0 {fmt_pct(pr.get('dIT_neg_frac'))} · V1/L4 Δres≠0 "
                f"{((pr.get('layers') or {}).get('V1/L4') or {}).get('dres_nonzero', 0):,} | best epoch {row['best_epoch']}"
                f"{' (새 최선)' if new_best else ''} | 학습 {fmt_s(train_s)} ({row['samples_per_s'] or 0:.1f} 표본/초) · dev {fmt_s(dev_s)}"
                + (f" · CUDA 최고 {fmt_bytes(mem['cuda_peak_allocated_bytes'])}" if isinstance(mem.get("cuda_peak_allocated_bytes"), int) else ""))
            if run.stop.requested and e < self.E:
                raise Interrupted(f"epoch {e} 평가·저장 뒤 멈춤")
        fz = eng.frozen_sha()
        if fz != st["frozen_sha"]:
            raise IntegrityError("학습 뒤 고정 파라미터 (q·threshold·w0·주소) 해시가 바뀌었다.")
        st["memory"] = mem_record(eng.tt.dev)
        st["chunk_log"] = eng.chunk_log
        self.save()
        return st


# ======================================================================
# 실행 폴더 (runs_v16/run_…): config.json (만들 때 한 번) · state.json (진행) · last/best.npz · 기록 · selection · test · 요약
# ======================================================================
EPOCH_COLS = ["epoch", "train_n", "train_accuracy", "train_ce", "dev_accuracy", "dev_ce", "dev_margin_mean", "dev_it_mean", "dev_it_active_frac",
              "train_empty_correct_frac", "train_empty_wrong_frac", "train_selected_per_correct_row", "train_selected_per_wrong_row",
              "dev_empty_correct_frac", "dev_empty_wrong_frac", "W_l2", "W_abs_mean", "W_zero", "W_sign_cross_events", "W_sign_changed_vs_W0",
              "dW_fro_mean", "train_dIT_neg_frac", "train_dIT_zero_frac", "train_dIT_max", "probe_dIT_neg_frac", "probe_dIT_zero_frac",
              "probe_dIT_pos_frac", "probe_absd_V1", "probe_absd_V2", "probe_absd_V4", "probe_absd_IT", "probe_dres_nonzero_V1L4",
              "new_best", "best_epoch", "train_s", "dev_s", "samples_per_s", "batch_s_mean", "utc"]
LAYER_COLS = ["epoch", "layer", "d_mean_abs", "d_zero_frac", "d_neg_frac", "d_pos_frac", "ell_mean_abs", "ell_zero_frac", "sign_cancel",
              "dres_valid", "dres_nonzero", "dres_mean_abs", "gamma_n", "gamma_mean", "gamma_min", "gamma_max", "gamma_changed",
              "gamma_ge_1pct", "gamma_ge_10pct", "gamma_at_min", "gamma_at_max"]


def settings_core(S: dict[str, Any]) -> dict[str, Any]:
    """이어하기 일치에 쓰는 설정 (epoch 예산·저장 간격·진행 표시 간격 제외 — 결과 계산에 영향 없는 값)."""
    return {k: S[k] for k in ("seed", "batch_size", "eta_head", "eta_edge", "gain_min", "gain_max", "compute")}


def run_identity(S: dict[str, Any], bfiles: dict[str, Any], lgn_ident: dict[str, Any], backend: dict[str, Any]) -> dict[str, Any]:
    return {"program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "settings": _jn(settings_core(S)),
            "baseline_files": _jn(bfiles), "lgn": _jn(lgn_ident), "backend": _jn(backend)}


def default_out_root() -> Path:
    try:
        return Path(__file__).resolve().parent / "runs_v16"
    except NameError:
        return Path.cwd() / "runs_v16"


def unique_run_dir(out_root: Path) -> Path:
    base = Path(out_root) / f"run_{local_stamp()}"
    p, k = base, 2
    while p.exists():
        p, k = Path(f"{base}_{k}"), k + 1
    return p


class Run:
    def __init__(self, run_dir: Path, cfg: dict[str, Any], state: dict[str, Any], *, engine: Engine, W0: np.ndarray,
                 ctx: dict[str, Any] | None = None, lgn: LgnCache | None = None, data: dict[str, tuple[Any, np.ndarray]] | None = None,
                 clock: Callable[[], float] | None = None):
        self.dir = Path(run_dir)
        self.cfg, self.state = cfg, state
        self.S = cfg["settings"]
        self.seed = int(self.S["seed"])
        self.engine, self.W0 = engine, np.asarray(W0, np.float64)
        self.ctx, self.lgn, self._data = ctx, lgn, data
        self.clock = clock or time.perf_counter
        self.stop = _NULL_STOP
        self._test_y: np.ndarray | None = None
        self._sess = {"start_utc": utc_now(), "start": self.clock(), "pid": os.getpid()}
        self.state.setdefault("sessions", []).append({"start_utc": self._sess["start_utc"], "last_utc": self._sess["start_utc"], "active_s": 0.0})

    # ---------------------------------------------------------------- 자료
    def test_unlocked(self) -> bool:
        return self.state.get("phase") in ("test", "summary", "done") and (self.dir / "selection.json").is_file()

    def data(self, split: str) -> tuple[Any, np.ndarray]:
        if split == "test" and not self.test_unlocked():
            raise IntegrityError("test 입력·레이블은 모델 선택 (selection.json) 뒤에만 연다.")
        if self._data is not None:
            return self._data[split]
        if split == "test":
            if self._test_y is None:
                raise IntegrityError("test 레이블을 아직 확인하지 않았다.")
            return self.lgn.open("test"), self._test_y
        return self.lgn.open(split), self.ctx["split"][split]["y"]

    # ---------------------------------------------------------------- 상태 파일
    def save_state(self) -> None:
        s = self.state["sessions"][-1]
        s["last_utc"] = utc_now()
        s["active_s"] = round(self.clock() - self._sess["start"], 3)
        write_json(self.dir / "state.json", self.state)

    def on_trainer_save(self, st: dict[str, Any]) -> None:
        self.state["progress"] = {"epoch": int(st["epoch"]), "next_batch": int(st["next_batch"]), "epochs": int(self.S["epochs"]),
                                  "batches_per_epoch": st.get("batches_per_epoch"),
                                  "samples_seen": int(st.get("samples_seen", 0)), "seq": int(st["seq"]), "params_sha256": st["params_sha256"]}
        self.state["best"] = st.get("best")
        self.state["train_time"] = dict(st.get("time") or {})
        self.save_state()

    def event(self, kind: str, msg: str) -> None:
        self.state.setdefault("events", []).append({"utc": utc_now(), kind: str(msg)[:4000]})
        with contextlib.suppress(Exception):
            self.save_state()

    def write_tables(self, history: list[dict[str, Any]]) -> None:
        rows, lrows = [], []
        for h in history:
            r = {k: h.get(k) for k in EPOCH_COLS}
            pr = h.get("probe") or {}
            r.update(probe_dIT_neg_frac=pr.get("dIT_neg_frac"), probe_dIT_zero_frac=pr.get("dIT_zero_frac"), probe_dIT_pos_frac=pr.get("dIT_pos_frac"))
            for a in AREAS:
                r[f"probe_absd_{a}"] = ((pr.get("areas") or {}).get(a) or {}).get("d_mean_abs")
            r["probe_dres_nonzero_V1L4"] = ((pr.get("layers") or {}).get("V1/L4") or {}).get("dres_nonzero")
            rows.append(r)
            for k in ALL_KEYS:
                lp = (pr.get("layers") or {}).get(k) or {}
                g = (h.get("gain") or {}).get(k) or {}
                lrows.append({"epoch": h["epoch"], "layer": k, **{c: lp.get(c) for c in LAYER_COLS[2:12]},
                              "gamma_n": g.get("n"), "gamma_mean": g.get("mean"), "gamma_min": g.get("min"), "gamma_max": g.get("max"),
                              "gamma_changed": g.get("n_changed"), "gamma_ge_1pct": g.get("n_ge_1pct"), "gamma_ge_10pct": g.get("n_ge_10pct"),
                              "gamma_at_min": g.get("n_at_min"), "gamma_at_max": g.get("n_at_max")})
        write_csv(self.dir / "epochs.csv", rows, EPOCH_COLS)
        write_csv(self.dir / "layers_by_epoch.csv", lrows, LAYER_COLS)

    # ---------------------------------------------------------------- 실행 전체 (학습 → 선택 → test → 요약)
    def execute(self) -> dict[str, Any]:
        with StopFlag() as stop:
            self.stop = stop
            try:
                if self.state["phase"] == "train":
                    st = Trainer(self).execute()
                    self.select(st)
                if self.state["phase"] == "test":
                    self.run_test()
                if self.state["phase"] == "summary":
                    write_summary(self)
                    self.state["phase"] = "done"
                    self.state["finished_utc"] = utc_now()
                    self.save_state()
            finally:
                self.stop = _NULL_STOP
                with contextlib.suppress(Exception):
                    self.save_state()
        return self.state

    def select(self, st: dict[str, Any]) -> None:
        """dev 정확도 최대 → CE 최소 → 이른 epoch (epoch 1~E). selection.json 을 먼저 쓴 뒤에만 test 를 연다."""
        hist = [h for h in st["history"] if int(h["epoch"]) >= 1]
        best = None
        for h in hist:
            if better(h["dev_accuracy"], h["dev_ce"], best):
                best = {"epoch": int(h["epoch"]), "dev_accuracy": h["dev_accuracy"], "dev_ce": h["dev_ce"]}
        b = st.get("best") or {}
        if best is None or best["epoch"] != b.get("epoch"):
            raise IntegrityError(f"dev 기록으로 다시 고른 epoch ({best and best['epoch']}) 이 학습 중 기록 ({b.get('epoch')}) 과 다르다.")
        arrays, meta = load_npz(self.dir / "best.npz")
        if not meta or meta.get("format") != BEST_FORMAT or (meta.get("best") or {}).get("params_sha256") != b["params_sha256"]:
            raise IntegrityError("best.npz 가 선택 기록과 맞지 않는다 (손상되었거나 다른 실행의 파일).")
        if params_sha_of(np.asarray(arrays["W"], np.float64), gains_sha_of(arrays, self.engine)) != b["params_sha256"]:
            raise IntegrityError("best.npz 의 W·gain 해시가 기록과 다르다 (손상된 저장).")
        e0 = next((h for h in st["history"] if int(h["epoch"]) == 0), None)
        sel = {"format": "cortex_v16/selection/1", "utc": utc_now(), "rule_ko": "dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 epoch (epoch 1~E)",
               "best_epoch": b["epoch"], "dev_accuracy": b["dev_accuracy"], "dev_ce": b["dev_ce"], "params_sha256": b["params_sha256"],
               "epochs_trained": int(st["epoch"]), "candidates": [{"epoch": int(h["epoch"]), "dev_accuracy": h["dev_accuracy"], "dev_ce": h["dev_ce"]} for h in hist],
               "epoch0_reference": {"dev_accuracy": e0["dev_accuracy"], "dev_ce": e0["dev_ce"]} if e0 else None,
               "note_ko": "test 는 이 파일을 쓴 뒤에 처음 연다. epoch 0 (학습 전) 은 기준값이며 선택 후보가 아니다."}
        with self.stop.critical():
            write_json(self.dir / "selection.json", sel)
            self.state["phase"] = "test"
            self.state["selection"] = {k: sel[k] for k in ("best_epoch", "dev_accuracy", "dev_ce", "params_sha256")}
            self.save_state()
        say(f"\n[선택] best epoch {b['epoch']} · dev {fmt_pct(b['dev_accuracy'])} · CE {b['dev_ce']:.4f} → {self.dir / 'selection.json'}")

    def run_test(self) -> None:
        out = self.dir / "test_result.json"
        sel = read_json(self.dir / "selection.json")
        if out.is_file():
            tr = read_json(out)
            if tr.get("format") == "cortex_v16/test/1" and tr.get("params_sha256") == sel["params_sha256"]:
                say(f"  저장된 test 결과를 쓴다 (다시 평가하지 않는다): {out}")
                self.state["phase"] = "summary"
                self.save_state()
                return
            raise IntegrityError(f"{out} 가 선택 기록과 맞지 않는다 — 덮어쓰지 않고 멈춘다.")
        say("\n[test] 선택한 상태로 test 1 회 (본문·레이블 확인 → 평가) …")
        if self._data is None:
            info = self.lgn.unlock_test(self.ctx)
            self._test_y = info["y"]
            tinfo = {"lgn_test": info["verified"]}
        else:
            tinfo = {"lgn_test": "synthetic"}
        arrays, meta = load_npz(self.dir / "best.npz")
        self.engine.load_gain_arrays(arrays, "g")
        W = np.asarray(arrays["W"], np.float64)
        if params_sha_of(W, gains_sha_of(arrays, self.engine)) != sel["params_sha256"] or self.engine.gains_sha() != gains_sha_of(arrays, self.engine):
            raise IntegrityError("best.npz 를 올린 상태의 해시가 selection.json 과 다르다.")
        mm, y = self.data("test")
        t0 = self.clock()
        res = evaluate(self.engine, W, mm, y, int(self.S["batch_size"]), self.stop, "test", with_rule=False)
        sync(self.engine.tt.dev)
        test_s = self.clock() - t0
        tr = {"format": "cortex_v16/test/1", "utc": utc_now(), "best_epoch": sel["best_epoch"], "params_sha256": sel["params_sha256"],
              "n": res["n"], "accuracy": res["accuracy"], "correct": res["correct"], "ce": res["ce"], "margin_mean": res["margin_mean"],
              "it_mean": res["it_mean"], "confusion": res["confusion"], "confusion_axes_ko": "행 = 정답 0~9, 열 = 예측 0~9",
              "time_s": round(test_s, 3), "samples_per_s": res["n"] / test_s if test_s > 0 else None, **tinfo,
              "note_ko": "이 test 는 예전 실험에서도 쓴 공식 MNIST test 이므로 blind test 가 아니다."}
        with self.stop.critical():
            write_json(out, tr)
            write_csv(self.dir / "test_confusion.csv", [{"true": k, **{f"pred_{j}": res["confusion"][k][j] for j in range(N_CLASSES)}}
                                                        for k in range(N_CLASSES)], ["true"] + [f"pred_{j}" for j in range(N_CLASSES)])
            self.state["phase"] = "summary"
            self.state["test"] = {k: tr[k] for k in ("accuracy", "ce", "n", "best_epoch", "time_s")}
            self.save_state()
        say(f"  test {fmt_pct(tr['accuracy'])} ({tr['correct']:,}/{tr['n']:,}) · CE {tr['ce']:.4f} · {fmt_s(test_s)} → {out}")


def _cell(v: Any, kind: str = "f") -> str:
    if v is None:
        return "-"
    if kind == "pct":
        return fmt_pct(v)
    if kind == "i":
        return f"{int(v):,}"
    return fmt_f(v, 4)


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    def w(s: str) -> int:
        return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)
    cols = [list(map(str, c)) for c in zip(headers, *rows)] if rows else [[h] for h in headers]
    width = [max(w(x) for x in c) for c in cols]
    out = []
    for r in [list(headers)] + [list(map(str, r)) for r in rows]:
        out.append("  " + " | ".join(x + " " * (width[i] - w(x)) for i, x in enumerate(r)))
        if len(out) == 1:
            out.append("  " + "-+-".join("-" * x for x in width))
    return out


def write_summary(run: Run) -> Path:
    hist = read_json(run.dir / "history.json")["history"]
    sel = read_json(run.dir / "selection.json")
    tr = read_json(run.dir / "test_result.json")
    cfg, st = run.cfg, run.state
    L: list[str] = []
    L.append(f"{PROGRAM} {VERSION} — 정답을 억제하거나 오답을 지지한 연결의 흔적을 V1 까지 전달하는 MNIST 실험 (한 조건)")
    L.append(f"실행 폴더: {run.dir}")
    L.append(f"만든 때: {cfg.get('created_utc')} · 소스 SHA256 {cfg.get('program_sha256', '')[:16]}… · 장치 {(cfg.get('device') or {}).get('device_type')}"
             + (f" ({(cfg.get('device') or {}).get('cuda_device')})" if (cfg.get('device') or {}).get('cuda_device') else ""))
    inp = cfg.get("inputs") or {}
    L.append(f"입력: 초기값·분할 {(inp.get('baseline') or {}).get('dir')} · LGN 캐시 {(inp.get('lgn') or {}).get('dir')}")
    S = cfg["settings"]
    L.append(f"설정: seed {S['seed']} · batch {S['batch_size']} · epoch {S['epochs']} · η_head {S['eta_head']} · η_edge {S['eta_edge']} · "
             f"γ ∈ [{S['gain_min']}, {S['gain_max']}] · b = 0 고정 · 유효 gain {(cfg.get('structure') or {}).get('valid_gains_total', 0):,}")
    L.append("")
    L.append("[epoch 별 지표] train 은 갱신 전 예측의 누적, dev 는 epoch 끝 상태의 같은 dev 순방향 (마진 = 정답 점수 − 가장 큰 오답 점수)")
    rows = []
    for h in hist:
        rows.append([h["epoch"], _cell(h.get("train_accuracy"), "pct"), _cell(h.get("train_ce")), _cell(h.get("dev_accuracy"), "pct"), _cell(h.get("dev_ce")),
                     _cell(h.get("dev_margin_mean")), _cell(h.get("dev_it_mean")), _cell(h.get("train_empty_correct_frac"), "pct"),
                     _cell(h.get("train_empty_wrong_frac"), "pct"), _cell(h.get("W_l2")), _cell(h.get("W_sign_cross_events"), "i"),
                     "*" if h.get("new_best") else ""])
    L += _table(["epoch", "train 정확도", "train CE", "dev 정확도", "dev CE", "dev 마진", "dev IT 평균", "빈 행 정답", "빈 행 오답", "‖W‖", "부호 교차", "best"], rows)
    L.append("")
    L.append("[교정 도달] epoch 마다 첫 학습 배치에서 잰 영역별 도착 교정 |d| 평균 · d_IT 부호 · V1/L4 입력 gain 갱신 후보 (0 이 아닌 수 / 유효 수)")
    rows = []
    for h in hist:
        pr = h.get("probe") or {}
        if not pr:
            continue
        ar = pr.get("areas") or {}
        l4 = (pr.get("layers") or {}).get("V1/L4") or {}
        rows.append([h["epoch"], _cell(pr.get("dIT_neg_frac"), "pct"), _cell(pr.get("dIT_zero_frac"), "pct"), _cell(pr.get("dIT_pos_frac"), "pct")]
                    + [fmt_f((ar.get(a) or {}).get("d_mean_abs"), 4) for a in ("IT", "V4", "V2", "V1")]
                    + [f"{int(l4.get('dres_nonzero', 0)):,} / {int(l4.get('dres_valid', 0)):,}"])
    L += _table(["epoch", "d_IT<0", "d_IT=0", "d_IT>0", "|d| IT", "|d| V4", "|d| V2", "|d| V1", "V1/L4 Δres≠0"], rows)
    zero_layers = sorted({k for h in hist for k, v in ((h.get("probe") or {}).get("layers") or {}).items() if not v.get("dres_nonzero")})
    L.append("  교정 계산이 0 인 층 (어느 epoch 에서든 그 배치의 Δres 가 모두 0): " + (", ".join(zero_layers) if zero_layers else "없음"))
    L.append("  층별 자세한 값: layers_by_epoch.csv (d · ℓ · Δres · γ 요약, 0 인 층도 행이 있다)")
    L.append("")
    L.append(f"[선택] {sel['rule_ko']}: best epoch {sel['best_epoch']} · dev {fmt_pct(sel['dev_accuracy'])} · CE {sel['dev_ce']:.4f}"
             + (f" (학습 전 epoch 0: dev {fmt_pct(sel['epoch0_reference']['dev_accuracy'])} · CE {sel['epoch0_reference']['dev_ce']:.4f})"
                if sel.get("epoch0_reference") else ""))
    L.append(f"[test 1 회] 정확도 {fmt_pct(tr['accuracy'])} ({tr['correct']:,}/{tr['n']:,}) · CE {tr['ce']:.4f} · 평균 마진 {tr['margin_mean']:.4f}")
    L.append("  혼동행렬 (행 = 정답, 열 = 예측):")
    L += _table([""] + [str(j) for j in range(N_CLASSES)], [[str(k)] + [str(v) for v in tr["confusion"][k]] for k in range(N_CLASSES)])
    L.append("")
    t = st.get("train_time") or {}
    n_tr = sum(int(h.get("train_n") or 0) for h in hist)
    L.append(f"[시간·처리량 — 이 실행의 측정값] 학습 {fmt_s(t.get('train_s', 0.0))} ({n_tr / t['train_s']:.1f} 표본/초)" if t.get("train_s") else "[시간] -")
    L[-1] += f" · dev 평가 {fmt_s(t.get('dev_s', 0.0))} · 저장 {fmt_s(t.get('save_s', 0.0))} · test {fmt_s(tr.get('time_s', 0.0))}"
    sess = st.get("sessions") or []
    L.append(f"  실행 세션 {len(sess)} 번 · 세션 활동 시간 합 {fmt_s(sum(float(s.get('active_s', 0.0)) for s in sess))} "
             "(강제 종료된 세션은 마지막 저장까지만 센다)")
    L.append("")
    L.append("[파일] epochs.csv · layers_by_epoch.csv · history.json · last.npz · best.npz · selection.json · test_result.json · test_confusion.csv · config.json")
    L.append("[주의] test 는 예전 실험에서도 쓴 공식 MNIST test 이므로 blind test 가 아니다. 한 seed 의 한 조건 결과다.")
    p = run.dir / "summary_ko.txt"
    atomic_write_bytes(p, ("\n".join(L) + "\n").encode("utf-8"))
    return p


# ======================================================================
# 시작 · 이어하기 · 화면 · 명령 줄
# ======================================================================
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


def ask_yes(label: str, yes_text: str = "예", no_text: str = "아니오") -> bool:
    try:
        s = _INPUT(f"{label} (Enter = {yes_text}, n = {no_text}): ").strip().lower()
    except EOFError:
        raise QuitRequested from None
    return s in ("", "y", "yes", "예", "ㅇ")


def ask_folder(label: str, default: str, finder: Callable[[Any], Path]) -> Path:
    while True:
        say(f"\n{label}")
        s = ask("  경로 (Enter = 그대로, 0 = 종료)", default)
        if s.strip() == "0":
            raise QuitRequested
        if not s.strip():
            say("  경로를 입력한다.")
            continue
        try:
            p = finder(s)
        except V16Error as exc:
            say(f"  {exc}")
            continue
        say(f"  → {p}")
        return p


def build_settings(epochs: int) -> dict[str, Any]:
    S = json.loads(dumps(SETTINGS, indent=None))
    S["epochs"] = int(epochs)
    return S


def progress_text(cfg: dict[str, Any], st: dict[str, Any]) -> str:
    pg = st.get("progress") or {}
    E = int((cfg.get("settings") or {}).get("epochs", 0))
    if st.get("phase") in ("test", "summary"):
        return f"학습·선택 완료 (best epoch {(st.get('selection') or {}).get('best_epoch')}), test·요약 남음"
    if not pg:
        return f"시작 직후 (epoch 0/{E})"
    return f"{where_text(pg)} (전체 {E} epoch) · 본 표본 {int(pg.get('samples_seen', 0)):,}"


def find_incomplete(out_root: Path, ident: dict[str, Any]) -> tuple[list[tuple[Path, dict[str, Any], dict[str, Any]]], list[tuple[Path, list[str]]]]:
    """runs_v16 의 미완료 실행 가운데 소스·설정·입력·장치 기록이 지금과 같은 것 (matches) 과 다른 것 (others: 다른 항목 이름)."""
    isha = sha256_text(dumps(ident, indent=None))
    matches, others = [], []
    if not Path(out_root).is_dir():
        return matches, others
    for c in sorted(Path(out_root).glob("run_*")):
        try:
            cfg, st = read_json(c / "config.json"), read_json(c / "state.json")
        except (OSError, ValueError):
            continue
        if cfg.get("format") != RUN_FORMAT or st.get("phase") == "done":
            continue
        if cfg.get("identity_sha256") == isha:
            matches.append((c, cfg, st))
        else:
            old = cfg.get("identity") or {}
            others.append((c, [k for k in ident if _jn(old.get(k)) != _jn(ident[k])]))
    return matches, others


IDENT_KO = {"program": "프로그램", "version": "판", "program_sha256": "소스", "settings": "설정", "baseline_files": "초기값·분할 파일",
            "lgn": "LGN 캐시", "backend": "장치·라이브러리"}


def start(bdir: Path, ldir: Path, *, epochs: int | None = None, device: str = "auto", out_root: Path | None = None,
          interactive: bool = True, force_new: bool = False, save_seconds: float | None = None) -> int:
    out_root = Path(out_root) if out_root else default_out_root()
    dev = torch_setup(device)
    backend = backend_id(dev)
    say(f"\n  장치: {dev}" + (f" ({backend.get('cuda_device')})" if dev.type == "cuda" else " (CUDA 를 쓸 수 없어 CPU 로 계산한다)" if device == "auto" else ""))
    bfiles = baseline_identity(bdir)
    lgn = LgnCache(ldir)
    ident = run_identity(SETTINGS, bfiles, lgn.identity(), backend)
    matches, others = find_incomplete(out_root, ident)
    resume = None
    if matches and not force_new:
        c, cfg, st = matches[-1]
        say(f"\n  같은 소스·설정·입력·장치의 미완료 실행이 있다: {c}\n    {progress_text(cfg, st)}")
        if not interactive or ask_yes("  이 실행을 이어 가는가?", "이어 가기", "새 실행"):
            resume = (c, cfg, st)
    elif others:
        for c, diff in others[-3:]:
            say(f"  (참고) 미완료 실행 {c.name} 은 {', '.join(IDENT_KO.get(k, k) for k in diff) or '기록'} 이 달라 이어 가지 않는다.")
    if resume is not None:
        S = dict(resume[1]["settings"])
        say(f"  epoch 예산은 그 실행의 기록 ({S['epochs']}) 을 쓴다.")
    else:
        if epochs is None:
            epochs = ask_int("\nepoch 예산", int(SETTINGS["epochs"])) if interactive else int(SETTINGS["epochs"])
        if int(epochs) < 1:
            raise V16Error("epoch 예산은 1 이상이다.")
        S = build_settings(int(epochs))
    if save_seconds is not None:
        S["save"] = {"min_seconds": float(save_seconds)}
    t0 = time.perf_counter()
    say("\n[입력 확인]")
    say(f"  초기값·분할: {bdir}\n  LGN 입력 캐시: {ldir}")
    ctx = validate_baseline(bdir)
    linfo = lgn.validate_start(ctx)
    say("  피질 엔진 준비 (12 층 연결 묶음·전치 묶음, float32) …")
    t1 = time.perf_counter()
    tt = TT(dev, torch.float32, int(S["compute"]["max_gather_elements"]))
    eng = Engine(tt, ctx["specs"], ctx["model"], ctx["q"], ctx["thr"], gain_min=float(S["gain_min"]), gain_max=float(S["gain_max"]),
                 memory_mb=int(S["compute"]["memory_mb"]))
    if eng.n_learnable != sum(ctx["edges"].values()) or eng.n_learnable != EXPECTED["valid_gains"]:
        raise IntegrityError(f"엔진의 학습 gain 수 {eng.n_learnable:,} 가 구조의 유효 간선 수 {sum(ctx['edges'].values()):,} 와 다르다.")
    say(f"    {fmt_s(time.perf_counter() - t1)} · 학습 gain {eng.n_learnable:,} (V1/L2 {eng.by_key['V1/L2'].n_valid_edges:,} · ELL 칸 "
        f"{eng.by_key['V1/L2'].F:,}) · 모델 상태 약 {fmt_bytes(eng.state_bytes())}")
    if resume is not None:
        run_dir, cfg, state = resume
        if cfg.get("identity_sha256") != sha256_text(dumps(ident, indent=None)):
            raise IntegrityError("이어 갈 실행의 기록이 지금 입력과 다르다.")
    else:
        run_dir = unique_run_dir(ensure_dir(out_root))
        ensure_dir(run_dir)
        cfg = {"format": RUN_FORMAT, "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "created_utc": utc_now(),
               "created_unix": time.time(), "settings": S, "identity": ident, "identity_sha256": sha256_text(dumps(ident, indent=None)),
               "inputs": {"baseline": {"dir": str(bdir), "files": bfiles, "seed": ctx["seed"],
                                       "rows": {s: int(len(ctx["split"][s]["idx"])) for s in SPLITS}, "checks": ctx["checks"]},
                          "lgn": {"dir": str(ldir), "manifest": LGN_MANIFEST, "manifest_sha256": lgn.man_sha256, "verified_at_start": linfo["verified"],
                                  "identity": linfo["identity"], "checks": linfo["checks"],
                                  "note_ko": "lgn_<분할>.npy 만 연다 (같은 폴더의 v1l3·v2l3 캐시는 쓰지 않는다). test 본문은 선택 뒤에."}},
               "structure": {"hashes": ctx["hashes"], "valid_edges": ctx["edges"], "valid_gains_total": int(sum(ctx["edges"].values())), "N": ctx["N"],
                             "layer_ranges": ctx["ranges"], "engine": eng.structure(), "state_bytes": eng.state_bytes()},
               "head": {"W0_shape": list(ctx["W0"].shape), "W0_sha256": sha256_array(ctx["W0"]), "b": "0 고정 (갱신하지 않는다)",
                        "b0_all_zero": bool((ctx["b0"] == 0).all())},
               "device": backend_describe(dev), "deterministic_warnings": list(_DET_WARNINGS),
               "rule_ko": {"head": "δ = onehot − p · c = W·h · M = 1[δ·c<0] · R = M|c|/S (S=0 → 0) · ΔW = η_head·mean(δ·h·R) · d = Σ_k δ·sign(W)·R",
                           "cortex": "ℓ = d·q·g·1[s>0]·valid · T = |w·x|/Σ_(A+B 유효) |w·x| · d_src = Σ sign(w0)·T·ℓ · Δres = η_edge·w0·mean(ℓ·λ·x) · γ ∈ [0.05, 4]",
                           "order": "한 배치: 순방향 1 회 → 갱신 전 W·gain 으로 모든 후보 → 역방향 1 회 → W·gain 함께 적용"}}
        state = {"format": "cortex_v16/run_state/1", "phase": "train", "created_utc": cfg["created_utc"], "events": [], "sessions": []}
        write_json(run_dir / "config.json", cfg)
        write_json(run_dir / "state.json", state)
    say(f"  입력 확인·준비 {fmt_s(time.perf_counter() - t0)} · 실행 폴더 {run_dir}")
    run = Run(run_dir, cfg, state, engine=eng, W0=ctx["W0"], ctx=ctx, lgn=lgn)
    run.S = S
    run.save_state()
    try:
        return run_and_report(run)
    finally:
        lgn.close()


def run_and_report(run: Run) -> int:
    try:
        run.execute()
    except Interrupted as exc:
        run.event("interrupted", str(exc))
        say(f"\n[멈춤] {exc}\n  이어 가려면 다시 Run → 메뉴 1 (같은 입력이면 이 실행을 찾아 묻는다): {run.dir}")
        return 130
    except KeyboardInterrupt:
        say(f"\n[즉시 멈춤] 마지막 checkpoint 부터 이어 갈 수 있다 (다시 Run → 메뉴 1): {run.dir}")
        return 130
    except V16Error as exc:
        run.event("error", str(exc))
        say(f"\n[오류] {exc}\n  실행 폴더: {run.dir}")
        return 1
    tr = read_json(run.dir / "test_result.json")
    say(f"\n완료: {run.dir}\n  test 정확도 {fmt_pct(tr['accuracy'])} · CE {tr['ce']:.4f} (best epoch {tr['best_epoch']})\n"
        f"  요약: {run.dir / 'summary_ko.txt'}\n  test 결과: {run.dir / 'test_result.json'} · {run.dir / 'test_confusion.csv'}\n"
        f"  epoch 기록: {run.dir / 'epochs.csv'} · {run.dir / 'layers_by_epoch.csv'}\n"
        f"  선택: {run.dir / 'selection.json'} · 상태: {run.dir / 'best.npz'} (선택) · {run.dir / 'last.npz'} (마지막)")
    return 0


def interactive() -> int:
    say(f"\n정답을 억제하거나 오답을 지지한 연결의 흔적을 V1 까지 전달하는 MNIST 실험   ({PROGRAM} {VERSION})\n")
    say("  1. 전 영역 선택 흔적 학습 실행")
    say("  0. 종료\n")
    try:
        while True:
            c = ask("선택", "1")
            if c == "0":
                return 0
            if c == "1":
                break
            say("  1 또는 0 을 고른다 (Enter = 1).")
        bdir = ask_folder("[초기값과 분할] v12 run 폴더 (config.json · frozen_stem.npz · split_ids.npz · cache_manifest.json)", DEFAULT_BASELINE, find_baseline)
        ldir = ask_folder("[LGN 입력 캐시] v14 cache 폴더 (cache_manifest_v14.json · lgn_train.npy · lgn_dev.npy · lgn_test.npy)", DEFAULT_LGN, find_lgn)
        return start(bdir, ldir, interactive=True)
    except QuitRequested:
        return 0
    except KeyboardInterrupt:
        say("\n[중단] Ctrl+C — 학습을 시작하기 전이라 저장할 상태가 없다.")
        return 130
    except V16Error as exc:
        say(f"\n[중단] {exc}")
        return 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="v16 전 영역 선택 흔적 학습. 인자 없이 실행하면 한국어 메뉴 (1 = 실행, 0 = 종료).")
    ap.add_argument("--baseline", help=f"v12 run 폴더 (기본 {DEFAULT_BASELINE})")
    ap.add_argument("--lgn", help=f"v14 LGN 입력 캐시 폴더 (기본 {DEFAULT_LGN})")
    ap.add_argument("--epochs", type=int, default=None, help="epoch 예산 (기본 10)")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--yes", action="store_true", help="묻지 않고 진행 (같은 입력의 미완료 실행이 있으면 이어 간다)")
    ap.add_argument("--new", action="store_true", help="미완료 실행이 있어도 새 실행을 만든다")
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--save-seconds", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(errors="replace")                       # type: ignore[union-attr]
    if sys.version_info < (3, 10):
        say("Python 3.10 이상이 필요하다.")
        return 2
    if np is None:
        say(f"NumPy 가 없다 — 자동으로 설치하지 않는다.\n  {_NUMPY_ERROR}\n  설치: pip install numpy")
        return 2
    if torch is None:
        say(f"PyTorch 가 없다 — 자동으로 설치하지 않는다.\n  {_TORCH_ERROR}\n  설치: https://pytorch.org 에서 자기 환경 (CPU / CUDA) 명령을 고른다 (예: pip install torch).")
        return 2
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if not (args.baseline or args.lgn or args.yes or args.new or args.epochs is not None or args.out or args.device != "auto"):
        return interactive()
    try:
        bdir = find_baseline(args.baseline or DEFAULT_BASELINE)
        ldir = find_lgn(args.lgn or DEFAULT_LGN)
        return start(bdir, ldir, epochs=args.epochs, device=args.device, out_root=Path(args.out) if args.out else None,
                     interactive=not args.yes, force_new=args.new, save_seconds=args.save_seconds)
    except QuitRequested:
        return 0
    except KeyboardInterrupt:
        say("\n[중단] Ctrl+C — 학습을 시작하기 전이라 저장할 상태가 없다.")
        return 130
    except V16Error as exc:
        say(f"\n[중단] {exc}")
        return 1



# ======================================================================
# 개발 검산 (--self-test; 사용자 메뉴에는 없다). 합성 소배치와 작은 구조만 쓴다 — 실제 실행에 끼워 넣지 않는다.
#   ① 출력층 손계산 (두 클래스 예 · 복수 선택 · 빈 행 · δ = 0) ② 표본별 반복문 참조와 비교 · 혼합 레이블 배치 = 개별 평균 · 부호 성질
#   ③ 작은 12 층 구조 (실제 구조 함수에 작은 설정): float64 엔진 = 밀집 참조 (순방향 · 층별 Δres, V1/L4 입력 gain 까지) · 조각 불변 ·
#      λ 를 T 에 곱하지 않음 · 억제성 간선의 부호 반전 · 혼합 배치 = 개별 평균 ④ 갱신 전 상태 · 투영 · NaN 거부
#   ⑤ 학습 실행기: 연속 = Ctrl+C 이어하기 = 강제 종료 이어하기 (비트 일치) · 선택 전 test 거부
# ======================================================================
class _Crash(Exception):
    pass


class _FakeClock:
    """모의 시계 (호출마다 1 초). trigger 번째 호출에서 SIGINT (Ctrl+C 와 같은 경로) 또는 _Crash (강제 종료 흉내)."""

    def __init__(self, trigger: int | None = None, mode: str = "sigint"):
        self.t, self.calls, self.trigger, self.mode = 0.0, 0, trigger, mode

    def __call__(self) -> float:
        self.calls += 1
        self.t += 1.0
        if self.trigger is not None and self.calls == self.trigger:
            self.trigger = None
            if self.mode == "sigint":
                signal.raise_signal(signal.SIGINT)
            else:
                raise _Crash("모의 강제 종료")
        return self.t


def _tiny_model() -> dict[str, Any]:
    m = json.loads(dumps(V12_MODEL_DEFAULT, indent=None))
    m["image_size"] = 32
    m["logpolar"].update(n_r=4, n_phi=8)
    m["areas"]["V1"].update(n_r=4, n_phi=8, orientations_deg=[0.0, 90.0])
    m["areas"]["V2"].update(n_r=2, n_phi=4, cross_diffs_deg=[90.0])
    m["areas"]["V4"].update(n_r=1, n_phi=2)
    m["areas"]["IT"].update(region_r=1, region_phi=2)
    return m


def _tiny_world(dtype: Any, seed: int = 5) -> dict[str, Any]:
    m = _tiny_model()
    specs, ranges = build_structure(m, RetinaGeometry(m))
    N = ranges["IT/L3"][1]
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.6, 1.4, N).astype(np.float32)
    thr = rng.uniform(0.0, 0.02, N).astype(np.float32)
    tt = TT(torch.device("cpu"), dtype, 1 << 20)
    eng = Engine(tt, specs, m, q, thr, gain_min=0.05, gain_max=4.0, memory_mb=1)
    return {"model": m, "specs": specs, "ranges": ranges, "q": q, "thr": thr, "eng": eng, "N": N}


def _random_gains(eng: Engine, rng: Any, scale: float = 0.4) -> dict[str, np.ndarray]:
    arr = {f"g.{p.name}": np.where(p.valid_np, rng.uniform(-scale, scale, (p.r, p.K)), 0.0).astype(np.float32) for p in eng.parts}
    eng.load_gain_arrays(arr)
    return arr


def _slot_map(L: GainLayer, grp: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CSR 간선 → (부품 번호, 부품 안 행, 열) — 엔진 묶음의 칸을 CSR 간선 순서로 다시 찾는다."""
    sp = L.sp
    ptr = sp.a_ptr if grp == "A" else sp.b_ptr
    ELL = L.A if grp == "A" else L.B
    row = np.repeat(np.arange(sp.n, dtype=np.int64), np.diff(ptr))
    col = np.arange(int(ptr[-1]), dtype=np.int64) - ptr[row]
    return ELL.part_of_row[row], ELL.local_of_row[row], col


def _ref_l6(conf: np.ndarray, sp: LayerSpec, l6: dict[str, Any]) -> np.ndarray:
    B = conf.shape[0]
    inc = bool(l6["include_self"])
    pos_sum = conf.reshape(B, sp.n_pos, sp.n_ch).sum(-1)
    nb_sum = np.concatenate([pos_sum, np.zeros((B, 1))], axis=1)[:, sp.pos_nb].sum(-1)
    nb_n = np.repeat(nb_sum, sp.n_ch, axis=1)
    cnt = np.repeat(sp.pos_nb_count * sp.n_ch, sp.n_ch) - (0 if inc else 1)
    if not inc:
        nb_n = np.maximum(nb_n - conf, 0.0)
    r = conf / (nb_n / np.maximum(cnt, 1) + float(l6["epsilon"]))
    x = 1.0 + float(l6["kappa"]) * (r - 1.0)
    return np.where(cnt > 0, np.clip(x, float(l6["g_min"]), float(l6["g_max"])), 1.0)


def _ref_edges(eng: Engine, key: str, gains: dict[str, np.ndarray]) -> list[dict[str, np.ndarray]]:
    L = eng.by_key[key]
    sp = L.sp
    out = []
    for grp, ptr, src, w in (("A", sp.a_ptr, sp.a_src, sp.a_w), ("B", sp.b_ptr, sp.b_src, sp.b_w)):
        if len(src) == 0:
            continue
        j = np.repeat(np.arange(sp.n, dtype=np.int64), np.diff(ptr))
        pi, lr, col = _slot_map(L, grp)
        ELL = L.A if grp == "A" else L.B
        res = np.asarray([gains[f"g.{ELL.parts[a].name}"][b, c] for a, b, c in zip(pi, lr, col)], np.float32)
        gam = (np.float32(1.0) + res).astype(np.float64) if eng.tt.dt == torch.float32 else 1.0 + res.astype(np.float64)   # 엔진과 같은 γ = 1 + res
        inv = sp.missing if sp.missing is not None else np.zeros(sp.n, bool)
        out.append({"grp": grp, "j": j, "i": np.asarray(src, np.int64), "w0": np.asarray(w, np.float64), "gam": gam,
                    "valid": (np.asarray(w) != 0) & ~inv[j], "pi": pi, "lr": lr, "col": col})
    return out


def _ref_chain(eng: Engine, model: dict[str, Any], gains: dict[str, np.ndarray], x0: np.ndarray, d_top: np.ndarray, eta: float) -> dict[str, Any]:
    """밀집 float64 참조: 순방향 (A 합 · min · 임계값 · ReLU · q · L6) 과 v16 피질 식 (ℓ · T · d_src · λ · Δres) 을 간선 목록으로 직접 계산."""
    B = x0.shape[0]
    recs: dict[str, dict[str, Any]] = {}
    x = np.asarray(x0, np.float64)
    for k in eng.keys:
        L = eng.by_key[k]
        sp = L.sp
        edges = _ref_edges(eng, k, gains)
        sums = {"A": np.zeros((B, sp.n)), "B": np.zeros((B, sp.n))}
        for E_ in edges:
            contrib = x[:, E_["i"]] * (E_["w0"] * E_["gam"])[None, :]
            for b in range(B):
                sums[E_["grp"]][b] += np.bincount(E_["j"], weights=contrib[b], minlength=sp.n)
        sa, sb = sums["A"], sums["B"]
        inv = sp.missing if sp.missing is not None else np.zeros(sp.n, bool)
        u = np.where(sp.op_min, np.minimum(sa, sb), sa + sb)
        u[:, inv] = 0.0
        s = np.maximum(u - L.thr_np.astype(np.float64), 0.0)
        s[:, inv] = 0.0
        conf = L.q_np.astype(np.float64) * s
        g = _ref_l6(conf, sp, model["l6"]) if L.l6 is not None else np.ones_like(conf)
        recs[k] = {"x": x, "sa": sa, "sb": sb, "s": s, "g": g, "out": g * conf, "edges": edges, "inv": inv}
        x = g * conf
    d = np.asarray(d_top, np.float64)
    deltas: dict[str, list[np.ndarray]] = {}
    d_at: dict[str, np.ndarray] = {}
    lam_unused = 0
    for k in reversed(eng.keys):
        L = eng.by_key[k]
        sp, r = L.sp, recs[k]
        valid = ~r["inv"]
        ell = d * L.q_np.astype(np.float64) * r["g"] * (r["s"] > 0) * valid
        d_at[k] = d
        S = np.zeros((B, sp.n))
        scores = []
        for E_ in r["edges"]:
            sc = np.abs(E_["w0"] * E_["gam"] * r["x"][:, E_["i"]]) * E_["valid"][None, :]
            scores.append(sc)
            for b in range(B):
                S[b] += np.bincount(E_["j"], weights=sc[b], minlength=sp.n)
        S = S * valid
        d_src = np.zeros((B, sp.n_src))
        deltas[k] = []
        for E_, sc in zip(r["edges"], scores):
            j = E_["j"]
            Sj = S[:, j]
            T = np.divide(sc, Sj, out=np.zeros_like(sc), where=Sj > 0)               # 분모 = 그 뉴런의 A·B 유효 입력 전체
            mn = sp.op_min[j][None, :]
            a_, b_ = r["sa"][:, j], r["sb"][:, j]
            if E_["grp"] == "A":
                lam = np.where(mn, np.where(a_ < b_, 1.0, np.where(a_ > b_, 0.0, 0.5)), 1.0)
            else:
                lam = np.where(mn, np.where(b_ < a_, 1.0, np.where(b_ > a_, 0.0, 0.5)), 1.0)
            lam_unused += int(((lam == 0.0) & (T > 0) & (ell[:, j] != 0)).sum())   # λ = 0 인 가지도 T 로는 교정을 받는다
            dg = (ell[:, j] * lam * r["x"][:, E_["i"]]).sum(axis=0)
            deltas[k].append(np.where(E_["valid"], eta * E_["w0"] * dg / B, 0.0))
            contrib = np.sign(E_["w0"])[None, :] * T * ell[:, j]
            for b in range(B):
                d_src[b] += np.bincount(E_["i"], weights=contrib[b], minlength=sp.n_src)
        d = d_src
    return {"recs": recs, "deltas": deltas, "d_at": d_at, "lam_zero_but_T": lam_unused}


def _engine_deltas_by_edge(eng: Engine, key: str, deltas: Sequence[Any], gains: dict[str, np.ndarray]) -> list[np.ndarray]:
    dmap = {p.name: eng.tt.to_np(d).astype(np.float64) for p, d in zip(eng.parts, deltas) if d is not None}
    out = []
    L = eng.by_key[key]
    for E_ in _ref_edges(eng, key, gains):
        ELL = L.A if E_["grp"] == "A" else L.B
        out.append(np.asarray([dmap[ELL.parts[a].name][b, c] for a, b, c in zip(E_["pi"], E_["lr"], E_["col"])], np.float64))
    return out


def _rel(a: Any, b: Any) -> float:
    a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a64.size == 0:
        return 0.0
    return float(np.abs(a64 - b64).max()) / max(1e-300, float(np.abs(b64).max()), float(np.abs(a64).max()))


def _ref_rule_loops(W: np.ndarray, h: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """표본·클래스·입력마다 반복문으로 쓴 참조 (식 그대로)."""
    n, D = h.shape
    K = W.shape[0]
    _z, p, _lp = head_forward(W, h)
    dW, d = np.zeros((K, D)), np.zeros((n, D))
    for s in range(n):
        for k in range(K):
            delta = (1.0 if k == y[s] else 0.0) - p[s, k]
            sel = [i for i in range(D) if delta * (W[k, i] * h[s, i]) < 0.0]
            Ssum = sum(abs(W[k, i] * h[s, i]) for i in sel)
            if Ssum <= 0.0:
                continue
            for i in sel:
                R = abs(W[k, i] * h[s, i]) / Ssum
                dW[k, i] += delta * h[s, i] * R / n
                d[s, i] += delta * math.copysign(1.0, W[k, i]) * R
    return dW, d


def self_test() -> int:
    say(f"\n[자체 검사] {PROGRAM} {VERSION} — 합성 소배치·작은 구조 (개발 검산용, 실제 실행과 무관)")
    torch_setup("cpu")
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: Any, detail: str = "") -> None:
        results.append((name, bool(ok), detail))
        say(f"  {'통과' if ok else '실패'}  {name}" + (f" — {detail}" if detail else ""))

    # ① 손계산 예
    W = np.array([[-2.0, 0.5], [3.0, -0.5]])
    r = sign_selected_rule(W, np.array([[1.0, 2.0]]), np.array([0]))
    t = 1.0 / (1.0 + math.exp(-3.0))
    check("두 클래스 예: logits = (−1, 2), t = softmax[1] ≈ 0.952574", np.allclose(r["z"], [[-1.0, 2.0]], rtol=0, atol=1e-15)
          and abs(r["p"][0, 1] - t) < 1e-15 and abs(t - 0.952574) < 5e-7, f"t = {r['p'][0, 1]:.9f}")
    check("두 클래스 예: 두 클래스 모두 첫 입력만 선택 (R 행 = (1, 0))", np.array_equal(r["M"][0], [[True, False], [True, False]])
          and np.allclose(r["R"][0], [[1.0, 0.0], [1.0, 0.0]], atol=0))
    check("두 클래스 예: ΔW/η 두 행 = (t, 0), (−t, 0)", np.allclose(r["G_sum"], [[t, 0.0], [-t, 0.0]], rtol=0, atol=1e-15), str(np.round(r["G_sum"], 9).tolist()))
    check("두 클래스 예: IT 교정 = (−2t, 0)", np.allclose(r["d"], [[-2.0 * t, 0.0]], rtol=0, atol=1e-15), str(np.round(r["d"], 9).tolist()))
    r = sign_selected_rule(np.array([[-1.0, -3.0, 5.0], [0.2, 0.1, -0.3]]), np.array([[1.0, 1.0, 1.0]]), np.array([0]))
    check("복수 선택: h = (1,1,1), 정답 행 W = (−1, −3, +5) → R = (1/4, 3/4, 0)", np.allclose(r["R"][0, 0], [0.25, 0.75, 0.0], rtol=0, atol=1e-15))
    r = sign_selected_rule(np.array([[1.0, 2.0], [-1.0, 3.0]]), np.array([[1.0, 1.0]]), np.array([0]))
    check("빈 행: 정답 행의 기여가 모두 양수 → S = 0, 그 행 R·ΔW = 0 (NaN 없음), 다른 행은 처리", r["S"][0, 0] == 0.0 and not r["R"][0, 0].any()
          and not r["G"][0, 0].any() and r["S"][0, 1] > 0 and np.isfinite(r["d"]).all() and np.isfinite(r["G_sum"]).all())
    r = sign_selected_rule(np.array([[1.0, -2.0]]), np.zeros((1, 2)), np.array([0]))
    check("h = 0 (c = 0): 선택 없음 · 교정 0 · NaN 없음", not r["M"].any() and not r["d"].any() and np.isfinite(r["R"]).all())
    r = sign_selected_rule(np.array([[400.0, -5.0], [-400.0, 5.0]]), np.array([[2.0, 1.0]]), np.array([0]))
    check("δ = 0 (p 가 정확히 1·0): 그 항은 선택하지 않는다", r["delta"][0, 0] == 0.0 and r["delta"][0, 1] == 0.0 and not r["M"].any() and not r["d"].any())

    # ② 반복문 참조 · 혼합 배치 · 부호 성질
    rng = np.random.default_rng(11)
    Wr = rng.normal(0.0, 0.3, (N_CLASSES, 146))
    hr = np.maximum(rng.normal(0.2, 0.5, (12, 146)), 0.0)
    yr = rng.integers(0, N_CLASSES, 12)
    r = sign_selected_rule(Wr, hr, yr)
    dW_ref, d_ref = _ref_rule_loops(Wr, hr, yr)
    check("10 클래스 · 146 특징: 배열 계산 = 표본·클래스별 반복문 참조 (ΔW/η · d)", _rel(r["G_sum"] / 12, dW_ref) < 1e-12 and _rel(r["d"], d_ref) < 1e-12,
          f"상대 차 {_rel(r['G_sum'] / 12, dW_ref):.1e} · {_rel(r['d'], d_ref):.1e}")
    ind = [sign_selected_rule(Wr, hr[i:i + 1], yr[i:i + 1]) for i in range(12)]
    mix_w = _rel(r["G_sum"] / 12, np.mean([x["G_sum"] for x in ind], axis=0))
    mix_d = max(_rel(r["d"][i], ind[i]["d"][0]) for i in range(12))
    check("서로 다른 레이블의 배치: ΔW = 개별 ΔW 의 평균 · d = 개별 d", mix_w < 1e-13 and mix_d < 1e-13,
          f"레이블 {sorted(set(yr.tolist()))} · 상대 차 {mix_w:.1e} · {mix_d:.1e} (행렬곱 합산 순서 차이만)")
    dW = r["G_sum"] / 12
    check("선택된 항마다 W·ΔW ≤ 0 (배치 평균도)", bool((Wr * dW <= 0).all()) and bool((Wr[None] * r["G"] <= 0).all()))
    check("h ≥ 0 이면 IT 에 처음 도착하는 d ≤ 0", bool((r["d"] <= 0).all()) and bool((r["d"] < 0).any()), f"최댓값 {r['d'].max():.3g}")

    # ③ 작은 12 층 구조 (실제 구조 함수, 작은 설정) — float64 엔진 vs 밀집 참조
    w64 = _tiny_world(torch.float64)
    eng = w64["eng"]
    st_ = eng.structure()
    n_min = sum(s["min_neurons"] for s in st_)
    n_neg = sum(int((L.sp.a_w < 0).sum() + (L.sp.b_w < 0).sum()) for L in eng.layers)
    n_inv = sum(s["inactive_neurons"] for s in st_)
    say(f"    작은 구조: 뉴런 {w64['N']:,} · 유효 간선 {eng.n_learnable:,} · min 결합 뉴런 {n_min} · 음수 간선 {n_neg} · 비활성 뉴런 {n_inv} · "
        f"IT/L3 {eng.dim} · L6 층 {sum(1 for s in st_ if s['l6'])}")
    rng = np.random.default_rng(3)
    gains = _random_gains(eng, rng)
    B = 6
    x0 = rng.uniform(0.0, 1.0, (B, eng.in_dim)) * (rng.uniform(0, 1, (B, eng.in_dim)) < 0.7)
    rec = eng.forward(eng.tt.f(x0), record="trace")
    h = eng.tt.to_np(rec["h"]).astype(np.float64)
    W0t = rng.normal(0.0, 0.5, (N_CLASSES, eng.dim))
    W0t[W0t == 0] = 0.1
    yt = rng.integers(0, N_CLASSES, B)
    rr = sign_selected_rule(W0t, h, yt)
    ref = _ref_chain(eng, w64["model"], gains, x0, rr["d"], 0.001)
    fw = max(_rel(eng.tt.to_np(rec["layers"][k]["out"]), ref["recs"][k]["out"]) for k in eng.keys)
    check("순방향 12 층 출력 (A 합·min·임계값·ReLU·q·L6, w = w0·γ) = 밀집 참조", fw < 1e-12, f"최대 상대 차 {fw:.1e}")
    eng.route_back(rec, eng.tt.f(rr["d"]))
    dl = eng.trace_deltas(0.001, B)
    worst, nz_v1l4 = 0.0, 0
    for k in eng.keys:
        mine = _engine_deltas_by_edge(eng, k, dl, gains)
        for a_, b_ in zip(mine, ref["deltas"][k]):
            worst = max(worst, _rel(a_, b_))
            if k == "V1/L4":
                nz_v1l4 += int((a_ != 0).sum())
    pad_zero = all(not np.asarray(eng.tt.to_np(d))[~p.valid_np].any() for p, d in zip(eng.parts, dl))
    check("12 층 모든 유효 간선의 Δres = 밀집 참조 (ℓ·T·d_src·λ·Δres, IT/L3 → V1/L4)", worst < 1e-10, f"최대 상대 차 {worst:.1e}")
    check("교정이 V1/L4 의 LGN 입력 gain 까지 도달 (Δres ≠ 0)", nz_v1l4 > 0, f"V1/L4 Δres ≠ 0: {nz_v1l4} / {eng.by_key['V1/L4'].n_valid_edges}")
    check("채움 칸·비활성 칸의 Δres = 0", pad_zero)
    check("min 결합의 큰 가지 (λ = 0) 도 T 로는 교정을 받는다 (λ 를 T 에 곱하지 않음; 참조와 일치)", ref["lam_zero_but_T"] > 0,
          f"해당 (표본·간선) {ref['lam_zero_but_T']}")
    pos_below = {k: int((ref["d_at"][k] > 0).sum()) for k in eng.keys}
    check("억제성 간선에서 부호 반전: IT 의 d ≤ 0 이어도 아래층에 양의 교정이 생긴다 (음수로 강제하지 않음)",
          (ref["d_at"]["IT/L3"] <= 0).all() and sum(pos_below.values()) > 0, f"양의 d 개수 {', '.join(f'{k} {v}' for k, v in pos_below.items() if v)}")
    # 조각 불변: 아주 작은 조각 (모든 층 _route_big · 행 1 개 · 표본 1 개) = 기본
    eng.elem_budget = 8
    rec2 = eng.forward(eng.tt.f(x0), record="trace")
    eng.route_back(rec2, eng.tt.f(rr["d"]))
    dl2 = eng.trace_deltas(0.001, B)
    ch = max(_rel(eng.tt.to_np(a_), eng.tt.to_np(b_)) for a_, b_ in zip(dl2, dl) if a_ is not None)
    check("조각 불변 (float64): 행·표본 조각을 아주 잘게 해도 Δres 동일 (분모를 먼저 완성)", ch < 1e-12, f"최대 상대 차 {ch:.1e} · 조각 기록 {len(eng.chunk_log)} 층")
    eng.elem_budget = max(1 << 16, int(1 * 2 ** 20 / 16))
    # 혼합 배치 = 개별 평균 (피질)
    sing = []
    for i in range(B):
        rec_i = eng.forward(eng.tt.f(x0[i:i + 1]), record="trace")
        eng.route_back(rec_i, eng.tt.f(rr["d"][i:i + 1]))
        sing.append([eng.tt.to_np(d) for d in eng.trace_deltas(0.001, 1)])
    mix = max(_rel(eng.tt.to_np(dl[j]), np.mean([s[j] for s in sing], axis=0)) for j in range(len(dl)))
    check("피질 Δres: 서로 다른 레이블의 배치 = 표본별 Δres 의 평균", mix < 1e-12, f"최대 상대 차 {mix:.1e}")
    # float32 엔진의 조각 불변
    w32 = _tiny_world(torch.float32)
    e32 = w32["eng"]
    _random_gains(e32, np.random.default_rng(3))
    outs = []
    for bud in (None, 8):
        if bud is not None:
            e32.elem_budget = bud
        rc = e32.forward(e32.tt.f(x0), record="trace")
        e32.route_back(rc, e32.tt.f(rr["d"]))
        outs.append([e32.tt.to_np(d) for d in e32.trace_deltas(0.001, B)])
    c32 = max(_rel(a_, b_) for a_, b_ in zip(outs[1], outs[0]))
    check("조각 불변 (float32 실제 경로)", c32 < 1e-5, f"최대 상대 차 {c32:.1e}")
    e32.elem_budget = max(1 << 16, int(1 * 2 ** 20 / 16))

    # ④ 갱신 전 상태 · 투영 · NaN 거부
    run_dir = Path(tempfile.mkdtemp(prefix="v16_selftest_"))
    try:
        S = build_settings(2)
        S["batch_size"] = 8
        S["save"] = {"min_seconds": 1e9}
        S["progress"] = {"min_seconds": 1e9}
        rng = np.random.default_rng(21)
        n_in = e32.in_dim
        data = {s: (rng.uniform(0.0, 1.0, (n, n_in)).astype(np.float32) * (rng.uniform(0, 1, (n, n_in)) < 0.6),
                    rng.integers(0, N_CLASSES, n).astype(np.int64)) for s, n in (("train", 40), ("dev", 16), ("test", 16))}
        W0s = rng.normal(0.0, 0.5, (N_CLASSES, e32.dim))
        W0s[W0s == 0] = 0.1

        def fresh_run(dirp: Path, clock: Any = None, S_: dict[str, Any] | None = None) -> Run:
            eng_ = _tiny_world(torch.float32)["eng"]
            cfg_p, st_p = dirp / "config.json", dirp / "state.json"
            if not cfg_p.is_file():
                ensure_dir(dirp)
                write_json(cfg_p, {"format": RUN_FORMAT, "settings": S_ or S, "created_utc": utc_now(), "program_sha256": "self-test",
                                   "device": {"device_type": "cpu"}, "inputs": {"baseline": {"dir": "합성"}, "lgn": {"dir": "합성"}},
                                   "structure": {"valid_gains_total": eng_.n_learnable}})
                write_json(st_p, {"format": "cortex_v16/run_state/1", "phase": "train", "events": [], "sessions": []})
            return Run(dirp, read_json(cfg_p), read_json(st_p), engine=eng_, W0=W0s, data=data, clock=clock)

        run0 = fresh_run(run_dir / "unit")
        tr = Trainer(run0)
        tr._init_state()
        g_before, W_before = tr.eng.gains_sha(), tr.W.copy()
        todo, Wn, r1, dW1, pr = tr.step(tr.eng.tt.f(data["train"][0][:8]), data["train"][1][:8], probe=True)
        check("한 배치의 모든 후보는 갱신 전 상태로 계산 (적용 전에는 W·gain 그대로)", tr.eng.gains_sha() == g_before and np.array_equal(tr.W, W_before)
              and len(todo) == len(tr.eng.parts))
        check("배치 진단: 12 층 모두 기록 (0 인 층 포함) · d_IT ≤ 0", set(pr["layers"]) == set(ALL_KEYS) and pr["dIT_pos_frac"] == 0.0,
              f"V1/L4 Δres≠0 {pr['layers']['V1/L4']['dres_nonzero']}")
        p0 = tr.eng.parts[0]
        big = [torch.full_like(p.res, 100.0) if p is p0 else None for p in tr.eng.parts]
        got = tr.eng.propose(big)[0][1]
        check("γ 투영: 큰 갱신 뒤 γ ≤ 4 (res ≤ 3)", float(got.max()) == np.float32(3.0) and float(got.min()) == np.float32(3.0))
        bad = [torch.full_like(p.res, float("nan")) if p is p0 else None for p in tr.eng.parts]
        try:
            tr.eng.propose(bad)
            ok_nan = False
        except NumericalError:
            ok_nan = True
        check("NaN 갱신 후보 거부", ok_nan)
        try:
            run0.data("test")
            ok_lock = False
        except IntegrityError:
            ok_lock = True
        check("모델 선택 (selection.json) 전에는 test 를 열지 않는다", ok_lock)

        # ⑤ 연속 실행 = Ctrl+C 이어하기 = 강제 종료 이어하기
        say("    학습 실행기: 연속 / Ctrl+C 뒤 이어하기 / 강제 종료 뒤 이어하기 (train 40 · dev 16 · test 16, 배치 8 → 5 배치, 2 epoch) …")
        with contextlib.redirect_stdout(io.StringIO()):
            fresh_run(run_dir / "cont", _FakeClock()).execute()
            rA = fresh_run(run_dir / "intr", _FakeClock(trigger=12, mode="sigint"))
            try:
                rA.execute()
                intr_ok = False
            except Interrupted:
                intr_ok = True
            st_mid = read_json(run_dir / "intr" / "state.json")
            fresh_run(run_dir / "intr", _FakeClock()).execute()
            S_k = dict(S)
            S_k["save"] = {"min_seconds": 7.0}                               # 모의 시계로 몇 배치마다 checkpoint → 그 뒤 배치 도중 강제 종료
            rK = fresh_run(run_dir / "kill", _FakeClock(trigger=26, mode="crash"), S_k)
            try:
                rK.execute()
                kill_ok = False
            except _Crash:
                kill_ok = True
            st_kill = read_json(run_dir / "kill" / "state.json")
            fresh_run(run_dir / "kill", _FakeClock(), S_k).execute()

        def final(dirp: Path) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
            arr, _m = load_npz(dirp / "last.npz")
            hist = read_json(dirp / "history.json")["history"]
            keep = [{k: v for k, v in h.items() if not (k.endswith("_s") or k in ("utc", "samples_per_s", "batch_s_mean"))} for h in hist]
            return arr, keep, read_json(dirp / "test_result.json")

        A0, H0, T0 = final(run_dir / "cont")
        for nm, dirp, ok_stop, stmid in (("Ctrl+C", run_dir / "intr", intr_ok, st_mid), ("강제 종료", run_dir / "kill", kill_ok, st_kill)):
            A1, H1, T1 = final(dirp)
            same = A0.keys() == A1.keys() and all(np.array_equal(A0[k], A1[k]) for k in A0) and _jn(H0) == _jn(H1) \
                and T0["accuracy"] == T1["accuracy"] and T0["ce"] == T1["ce"] and T0["confusion"] == T1["confusion"]
            pg = stmid.get("progress") or {}
            check(f"{nm} 뒤 이어하기 = 연속 실행 (W·12 층 gain 비트 일치 · epoch 기록 · test)", ok_stop and same,
                  f"마지막 저장: {where_text(pg)}")
        sel = read_json(run_dir / "cont" / "selection.json")
        check("선택 기록과 test: best epoch 의 상태로 test 1 회 · 요약 파일", T0["params_sha256"] == sel["params_sha256"]
              and (run_dir / "cont" / "summary_ko.txt").is_file() and read_json(run_dir / "cont" / "state.json")["phase"] == "done",
              f"best epoch {sel['best_epoch']} · test {fmt_pct(T0['accuracy'])}")
        stp = read_json(run_dir / "cont" / "state.json")
        stp["phase"] = "test"                                               # test 결과를 쓴 직후 멈춘 상황
        write_json(run_dir / "cont" / "state.json", stp)
        again = fresh_run(run_dir / "cont", _FakeClock())
        with contextlib.redirect_stdout(io.StringIO()):
            again.execute()
        check("test 결과가 저장된 실행은 이어 가도 test 를 다시 하지 않는다", read_json(run_dir / "cont" / "test_result.json")["utc"] == T0["utc"]
              and read_json(run_dir / "cont" / "state.json")["phase"] == "done")
    finally:
        gc.collect()
        with contextlib.suppress(OSError):
            import shutil                                                   # noqa: PLC0415
            shutil.rmtree(run_dir)
    n_ok = sum(1 for _n, ok, _d in results if ok)
    say(f"\n  자체 검사 {n_ok}/{len(results)} 통과")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
