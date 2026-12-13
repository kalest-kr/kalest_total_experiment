#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cortex_v20_dual_trace_conflict.py (버전 20.0.0)
전 구간 양수·음수 분리 TRACE 와 충돌에 따른 가중치 수정 — MNIST, 한 모델 · 한 조건 · 한 seed

[필요 패키지] 자동으로 설치하지 않는다. Python 3.10 이상 · NumPy · PyTorch (CUDA 판이면 GPU, 아니면 CPU float32)
    pip install numpy        PyTorch 는 https://pytorch.org 설치 안내에서 자기 환경 (CUDA / CPU) 명령을 고른다.
[PyCharm 실행] 이 파일을 열고 Run → 메뉴 "1. 전 구간 양수·음수 분리 TRACE 학습 실행" (Enter = 1) → 두 입력 폴더 (Enter = 기본 경로) →
    epoch 예산 (Enter = 10, 예: 100) → 입력 확인 → 학습 → dev 로 epoch 선택 → 선택한 best 로 test 1 회 → 이 .py 옆 runs_v20/run_<날짜_시각>/
    Ctrl+C 한 번 = 진행 중 배치를 마치고 저장한 뒤 멈춤. 다시 Run → 1 → 같은 입력의 중단된 v20 실행이 있을 때만 이어 갈지 묻는다.
    기본 입력: C:\\Users\\ginok\\PyCharmMiscProject\\runs_v12\\run_20261123_043527 (config.json · frozen_stem.npz · split_ids.npz ·
    cache_manifest.json) · C:\\Users\\ginok\\PyCharmMiscProject\\runs_v14\\run_20261202_212654\\cache (cache_manifest_v14.json · lgn_*.npy)

[모델] LGN 4096 → V1/L4 4096 → V1/L2 24576 → V1/L3 6144 → V2/L4 1536 → V2/L2 6912 → V2/L3 6912 → V4/L4 1728 → V4/L2 2112 → V4/L3 2112
    → IT/L4 528 → IT/L2 146 → IT/L3 146 → 숫자 10. 인접 층 완전연결 (행렬 [출력 수, 입력 수]): 피질 간선 357,532,772 + 출력 H 1,460 = 357,534,232.
    w0 = 부호/√n_in (부호 = PCG64(SeedSequence([20251011, 19, 층 번호, 출력 행])), v19 와 같은 비트·행 순서), r = 0, γ = 1 + r, w = w0·γ
    u = Σ_i w·x,  s = max(0, u − θ),  a = q·s,  h = g·a.  L4: g = 1. L2·L3: μ_j = (Σa − a_j)/(n − 1), g = clip(1 + 0.25(a/(μ + 1e−6) − 1), 0.5, 2)
    (합은 float64, 결과는 원래 자료형; n = 1 이면 g = 1; 출력층에는 없음). q·θ·H0 (W0 [10, 146]) 는 v12 frozen_stem.npz 에서 고정, 편향 0.

[두 교정 좌표] P ≥ 0 = 뉴런 출력을 높이라는 요청, N ≥ 0 = 낮추라는 요청. 계산은 D = P − N (부호 있는 W 로) 과 M = P + N (|W| 로) 을
    서로 다른 배열로 전달한다 (M 을 |D| 로 다시 만들거나 P·N 을 D 에서 되살리지 않는다; P = (M + D)/2 · N = (M − D)/2 는 표시·검산에만).
  출력층: δ = onehot − p (모든 표본·클래스), R_ki = |H_ki·h_i| / Σ_i |H_ki·h_i| (0 행은 0)
          D_IT = Σ_k sign(H_ki)·R_ki·δ_k,  M_IT = Σ_k R_ki·|δ_k|   (음수 H 는 P·N 의 목적지를 바꾼다, 0 인 H 는 보내지 않는다)
  피질 (IT/L3 → … → V1/L4, LGN 앞으로는 보내지 않는다):  b = q·g·1[s > 0],  L_D = b·D,  L_M = b·M,  X̃ = |X| / 표본별 최대 |X|
          S = X̃·|W|ᵀ,  D_prev = X̃ ⊙ ((L_D/S)·W),  M_prev = X̃ ⊙ ((L_M/S)·|W|)   (S ≤ 0 인 원소는 0, epsilon 없음)
          D·M 이 NaN/Inf 이거나 |D| ≤ M 이 반올림 허용을 넘어 깨지면 원인을 적고 멈춘다.
[간선별 충돌 반영 수정 — 이번 실험의 가설] 현재 미니배치의 요청을 간선마다 한 번 평가한다 (표본 안 경로 충돌 + 표본 사이 충돌이 함께 들어간다).
    U = mean_b(L_D·X) (실제 순방향 입력 X, 부호 포함),  V = mean_b(L_M·|X|);   V > 0: C = clip(|U|/V, 0, 1), K = 1 − C, F = 1 − 0.5·K
    V = 0: 수정 0 (무신호, 충돌 통계에서 뺀다).   피질 Δr = η_edge·n_in·w0·F·U, r = clip(r + Δr, −0.95, 3) (클리핑 전 Δw = η_edge·F·U)
    출력 U_H = mean_b(δ·h·R), V_H = mean_b(|δ|·|h|·R), ΔH = η_head·F(U_H, V_H)·U_H, H > 0 → max(H + ΔH, 0), H < 0 → min(·, 0), 0 → 0.
    F 는 그 간선의 갱신에만 한 번 곱한다 (D·M·L·R·T 전달에는 곱하지 않는다). 모든 전달과 수정은 같은 배치의 갱신 전 상태로 계산한다.
    η_head 0.01 · η_edge 0.001 · batch 16 (마지막 배치는 실제 크기로 평균) · 평가 묶음 256 · seed 20251011 · 최대 10 epoch (시작 때 변경).
    정확한 역전파·autograd·Adam·TF32·AMP 없음 (torch.no_grad, 결정적 알고리즘 요청). 피질 float32, 출력층·진단 합계 float64.
[가정] 충돌 계수 0.5 (F = 0.5 + 0.5·C) 는 이번 실험에서 정한 가설 하나다. 대조 조건·다른 seed 는 실행하지 않으며, 두 신호 분리만으로
    정확도가 좋아졌다고 해석하지 않는다. 선택: dev 정확도 최대 → dev CE 최소 → 이른 epoch (epoch 0 = 학습 전 기준값). test 는 선택 뒤 1 회.
[메모리] 상주: r float32 1.332 GiB + 부호 int8 0.333 GiB. 행 블록마다 버퍼 |W|→W→F·U · U · V · 마스크 (블록 크기는 여유 메모리로 정하고
    메모리 부족이면 줄인다 — 뉴런 수는 줄이지 않는다). checkpoint 한 개 약 1.48 GB → 결과 폴더에 약 4.5 GB 여유 필요.
[결과] config.json · state.json · history.json · epochs.csv · layers_by_epoch.csv · last.npz · best.npz · selection.json · test_result.json ·
    test_confusion.csv · summary_ko.txt (진단: 각 epoch 첫 학습 배치의 층별 경로 충돌·간선 충돌·상쇄 출처, epoch 끝 누적 r·실제 w 변화)

[검산 범위 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것]
  한 것 (Linux 컨테이너 · CPU 4 코어 · RAM 16 GB · Python 3.13 · PyTorch 2.10 (CPU 로 실행) · NumPy 2.5):
   · --self-test (메뉴에는 없음; 합성 소규모 구조) 51/51 — 13 개 행렬 모양·합계 · v19 와 같은 부호 흐름 · 순방향·L6 = 간선 반복문 ·
     출력층 분리 (D_IT·M_IT·U_H·V_H) = 클래스별 P·N 경로 반복문 · 피질 D·M 전달 = 양수 간선 유지·음수 간선 교환의 경로별 반복문
     (여러 층 · 부호 있는 입력 · 비활성 뉴런 · 전부 0 인 표본 · 0·극소 간선 · D = 0 행 · M = 0 행) · 제자리 블록 갱신 = 갱신 전 상태로 모두
     계산한 Δr = η·n_in·w0·F·U · 짧은 마지막 배치 · 블록 크기 불변 · η = 0 에서도 D·M 비트 동일 (F 가 전달에 없음) · 전달 총량 보존 ·
     |D| ≤ M · 클리핑 전 Δw = η·F·U · 출력 예시 D_IT (0, 0.3)·M_IT (0.9, 0.3) · 네 방향 · 배치 내 충돌 · 0 경계 · F 예시 (0.01 · 0.005049505 ·
     대칭) · 표본 간 상쇄 (U 0, V 1, J 1) · 경로 상쇄 (U 0, V 1, J 0) · V = 0 무신호 · F 는 배치 집계 뒤 한 번 · M = 1, D = 1e-12 의 D 독립 전달 ·
     r 변경과 float32 w 변경 구별 · 저장·복원 · v19 형식 거부 · 실행 폴더 잠금 · 학습 실행기 (연속 = Ctrl+C 이어하기 = 배치 도중 오류 = 메모리 부족 복구)
   · 실제 크기 (357,534,232) 를 이 CPU 에서, 이 환경에서 만든 작은 v12 run (train 96 · dev 48 · test 48) 과 그 v14 LGN 캐시로 1 epoch:
     학습 배치 (16) 약 7.5 초 (진단 배치 포함) · 최고 RSS 3.9 GB · checkpoint 한 개 1.47 GB · Ctrl+C 와 kill -9 뒤 이어하기 = 연속 실행
     (checkpoint 배열 sha256 · 진단 포함 epoch 기록 · test 일치) · 같은 실행 폴더로 시작한 두 번째 프로그램은 잠금으로 거절
   · 관찰 (위 작은 시험, epoch 1 의 진단 배치): Σ|D|/ΣM 이 IT/L3 0.53 → IT/L4 0.02 → V4/L4 6e-6 → V2/L4 7e-10 → V1/L4 4e-14 로 줄었고
     평균 M 은 층마다 약 0.002~0.02 로 남았다 (아래층은 경로 상쇄가 대부분, F ≈ 0.5). epoch 1 끝 V1·V2·V4/L4 의 float32 실제 w 는 그대로였다.
   · 전달된 baseline: 필수 검사 59 개 통과 · cache_manifest_v14.json: 36 개 통과 (lgn 배열 파일 3 개는 이 환경에 없다)
  하지 못한 것: 사용자 LGN 배열 (50,000/10,000/10,000 행) 로 실행 · CUDA·RTX 4070 의 시간·메모리 · Windows·PyCharm 화면 · 10 epoch 정규 실행.
   이 실험의 정확도·수렴은 측정하지 않았다.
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
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
import warnings
import zipfile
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

VERSION = "20.0.0"
PROGRAM = "cortex_v20_dual_trace_conflict"
ALGORITHM_ID = "cortex_v20/dual_trace_DM/edge_batch_conflict_F/1"
NUMERIC_IMPL = ("v20-1 (13 개 완전연결 행렬 · 양수·음수 분리 TRACE 를 D·M 두 좌표로 · 간선별 배치 집계 충돌 계수 F = 1 − 0.5·K · "
                "전체층 L6 · 입력 수 보정 Δr · 출력층 0 경계)")

# ======================================================================
# 설정 — 한 조건. 실행 화면에서는 epoch 예산만 바꾼다.
# ======================================================================
SETTINGS: dict[str, Any] = {
    "seed": 20251011, "epochs": 10, "batch_size": 16,
    "eta_head": 0.01, "eta_edge": 0.001,
    "r_min": -0.95, "r_max": 3.0,                 # γ = 1 + r ∈ [0.05, 4]
    "eval_batch": 256,                            # dev·test 순방향 묶음 (표본마다 독립인 계산; 학습 배치와 무관)
    "save": {"min_seconds": 600.0},               # epoch 중 last checkpoint 간격 (epoch 끝에는 항상)
    "progress": {"min_seconds": 60.0},
}
SIGN_STREAM_TAG = 19                              # 부호 흐름 = PCG64(SeedSequence([seed, 19, 층 번호, 출력 행])) (v19 와 같다)
L6_RULE = {"layers": ["L2", "L3"], "scope": "같은 층의 자기 자신을 뺀 모든 뉴런", "kappa": 0.25, "epsilon": 1e-6, "g_min": 0.5, "g_max": 2.0,
           "sum_dtype": "float64 (결과는 원래 자료형)"}
CORRECTION_RULE = "Δr_ji = η_edge·n_in·w0_ji·F(U_ji, V_ji)·U_ji (w0 = ±1/√n_in → 클리핑 전 Δw = η_edge·F·U)"
CONFLICT_RULE: dict[str, Any] = {
    "coef": 0.5,
    "aggregation": "간선마다 현재 미니배치의 요청을 실제 배치 크기로 평균한 뒤 한 번 평가 (표본별 F 를 먼저 적용하지 않는다)",
    "U": "U_ji = mean_b(L_D_bj·X_bi) (실제 순방향 입력 X, 부호 포함; 출력층 U_H_ki = mean_b(δ_bk·h_bi·R_bki))",
    "V": "V_ji = mean_b(L_M_bj·|X_bi|) (출력층 V_H_ki = mean_b(|δ_bk|·|h_bi|·R_bki))",
    "C": "V > 0: C = clip(|U|/V, 0, 1) (방향 일치도)", "K": "K = 1 − C (충돌도)", "F": "F = 1 − 0.5·K = 0.5 + 0.5·C",
    "V0": "V = 0: 수정 0 · 무신호 (충돌 통계에서 제외). V > 0 이고 U = 0 은 완전 충돌 (수정 0, 무신호 아님)",
    "apply": "F 는 그 간선의 갱신에만 한 번 곱한다 (D·M·L_D·L_M·R·T 전달에는 곱하지 않는다)",
}
DM_RTOL = {"float32": 1e-5, "float64": 1e-12}       # |D| ≤ M 검사의 반올림 허용 (상대; 더해서 비정규 수 몇 칸)
BLOCK_BUFFERS = 4                                 # 행 블록 버퍼 수: |W|→W→F·U · U · V · (마스크·행렬곱 작업 공간)

# (층, 입력 층, 입력 수, 출력 수) — 뉴런 수는 v12 frozen_stem 의 layer_ranges 와 같다 (q·θ 를 층별 구간으로 가져온다)
LAYER_TABLE: tuple[tuple[str, str, int, int], ...] = (
    ("V1/L4", "LGN", 4096, 4096), ("V1/L2", "V1/L4", 4096, 24576), ("V1/L3", "V1/L2", 24576, 6144),
    ("V2/L4", "V1/L3", 6144, 1536), ("V2/L2", "V2/L4", 1536, 6912), ("V2/L3", "V2/L2", 6912, 6912),
    ("V4/L4", "V2/L3", 6912, 1728), ("V4/L2", "V4/L4", 1728, 2112), ("V4/L3", "V4/L2", 2112, 2112),
    ("IT/L4", "V4/L3", 2112, 528), ("IT/L2", "IT/L4", 528, 146), ("IT/L3", "IT/L2", 146, 146),
)
HEAD_SHAPE = (10, 146)
EXPECTED = {"cortex_params": 357_532_772, "total_params": 357_534_232, "N": 56948,
            "edges": {"V1/L4": 16_777_216, "V1/L2": 100_663_296, "V1/L3": 150_994_944, "V2/L4": 9_437_184, "V2/L2": 10_616_832,
                      "V2/L3": 47_775_744, "V4/L4": 11_943_936, "V4/L2": 3_649_536, "V4/L3": 4_460_544, "IT/L4": 1_115_136,
                      "IT/L2": 77_088, "IT/L3": 21_316, "OUT": 1_460},
            "rows": {"train": 50000, "dev": 10000, "test": 10000}}

DEFAULT_BASELINE = r"C:\Users\ginok\PyCharmMiscProject\runs_v12\run_20261123_043527"
DEFAULT_LGN = r"C:\Users\ginok\PyCharmMiscProject\runs_v14\run_20261202_212654\cache"

# 기존 baseline·캐시의 출처 검증값 (v12·v14 원래 값 그대로)
V12_PROGRAM, V12_VERSION = "cortex_v12_frozen_v1v2_trace_v4it", "12.0.0"
V12_SOURCE_SHA256 = "8e250aff9734586bee8ee58e27fa2c3d5677c44cc5f75eed1112f0d99910bde4"
V12_RUN_FORMAT, V12_STEM_FORMAT, V12_CACHE_FORMAT = "cortex_v12/run_config/1", "cortex_v12/frozen_stem/1", "cortex_v12/feature_cache/1"
BASELINE_FILES = ("config.json", "frozen_stem.npz", "split_ids.npz", "cache_manifest.json")
V14_CACHE_FORMAT = "cortex_v14/common_cache/1"
LGN_MANIFEST = "cache_manifest_v14.json"
LGN_DIM = 4096
V12_V2L3_DIM = 6912                               # v12 캐시 (출처 기록) 의 차원
PREP_KEYS = ("image_size", "transparent_background", "retina", "logpolar")
N_CLASSES = 10
SPLITS = ("train", "dev", "test")
# v20 의 실행·저장 형식 (v19 이전 파일은 이어 가기에 쓰지 않는다)
RUN_FORMAT = "cortex_v20/run_config/1"
RUN_STATE_FORMAT = "cortex_v20/run_state/1"
STATE_FORMAT = "cortex_v20/train_state/1"
CKPT_FORMAT = "cortex_v20/checkpoint/1"
HISTORY_FORMAT = "cortex_v20/history/1"
SELECTION_FORMAT = "cortex_v20/selection/1"
TEST_FORMAT = "cortex_v20/test/1"

# v12 baseline 의 모델 설정 (출처 확인용 — 이 실험의 구조는 위 LAYER_TABLE 이고, 예전 구조는 만들지 않는다)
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


# ======================================================================
# 공통 도구 (해시는 v12·v14 와 같은 방식 → 그 기록을 그대로 대조한다)
# ======================================================================
class V20Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류 (원인과 할 일을 담는다)."""


class InputError(V20Error):
    pass


class IntegrityError(V20Error):
    pass


class NumericalError(V20Error):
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
        raise V20Error("빈 경로다.")
    return Path(os.path.expandvars(os.path.expanduser(s)))


def ensure_dir(p: Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    probe = p / f".write_probe_{os.getpid()}_{time.time_ns()}"
    try:
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        raise V20Error(f"폴더에 쓸 수 없다: {p} ({exc})") from exc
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


def fmt_g(x: Any, sig: int = 4) -> str:
    """요약용 수: None → '-', 정확히 0 → '0', 아주 작거나 큰 값은 과학적 표기 (0 이 아닌 값을 0 처럼 보이게 반올림하지 않는다)."""
    if x is None:
        return "-"
    x = float(x)
    if x == 0.0:
        return "0"
    if not math.isfinite(x):
        return str(x)
    if abs(x) < 1e-3 or abs(x) >= 1e6:
        return f"{x:.{max(1, sig - 1)}e}"
    return f"{x:.{sig}g}"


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
    torch.set_grad_enabled(False)                                     # 자동미분 끔 (모델 계산은 따로 torch.no_grad 안에서도 한다)
    torch.use_deterministic_algorithms(True, warn_only=True)          # 결정적 구현이 없는 연산은 경고 → 기록 (조용히 바꾸지 않는다)
    warnings.filterwarnings("always", message=".*deterministic.*")
    if not getattr(warnings.showwarning, "_v20", False):
        _orig = warnings.showwarning

        def _show(message: Any, category: Any, filename: Any, lineno: Any, file: Any = None, line: Any = None) -> None:
            txt = str(message)
            if "determinis" in txt and len(_DET_WARNINGS) < 50 and txt not in _DET_WARNINGS:
                _DET_WARNINGS.append(txt)
            _orig(message, category, filename, lineno, file, line)

        _show._v20 = True  # type: ignore[attr-defined]
        warnings.showwarning = _show
    if c in ("auto", "자동", ""):
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if c == "cpu":
        return torch.device("cpu")
    if c in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise V20Error("CUDA 장치를 쓸 수 없다 (torch.cuda.is_available() = False). 장치를 CPU 로 고르거나 CUDA 용 PyTorch 를 설치한다.")
        return torch.device("cuda")
    raise V20Error(f"장치는 자동 / CPU / CUDA 중 하나다 (입력: {choice!r}).")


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
# 메모리 여유 · OOM 판별
# ======================================================================
def available_ram_bytes() -> int | None:
    """지금 쓸 수 있는 RAM (바이트). Linux: MemAvailable 와 cgroup 한도 중 작은 값, Windows: GlobalMemoryStatusEx, 그 밖: sysconf. 모르면 None."""
    vals: list[int] = []
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="ascii") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        vals.append(int(line.split()[1]) * 1024)
                        break
            with contextlib.suppress(OSError, ValueError):
                lim = Path("/sys/fs/cgroup/memory.max").read_text().strip()
                cur = Path("/sys/fs/cgroup/memory.current").read_text().strip()
                if lim.isdigit() and cur.isdigit():
                    vals.append(max(0, int(lim) - int(cur)))
        elif sys.platform.startswith("win"):
            import ctypes                                                   # noqa: PLC0415

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                vals.append(int(ms.ullAvailPhys))
        else:
            vals.append(int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE")))
    except Exception:                                                       # noqa: BLE001
        pass
    return min(vals) if vals else None


def device_free_bytes(device: Any) -> int | None:
    """장치의 여유 메모리. CUDA: 드라이버 여유 + PyTorch 가 잡아 두었지만 비어 있는 캐시. CPU: available_ram_bytes()."""
    if device is not None and device.type == "cuda":
        free, _total = torch.cuda.mem_get_info(device)
        return int(free) + max(0, int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)))
    return available_ram_bytes()


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    oom_t = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None) if torch is not None else None
    if oom_t is not None and isinstance(exc, oom_t):
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and ("out of memory" in msg or "can't allocate memory" in msg or "not enough memory" in msg)


def free_cached(device: Any) -> None:
    gc.collect()
    if device is not None and device.type == "cuda":
        torch.cuda.empty_cache()


# ======================================================================
# 한 파일 checkpoint (비압축 .npz — np.load 로도 읽힌다): 배열을 행 조각으로 흘려 쓰고 읽으며 sha256 을 함께 잰다.
#   쓰기: 같은 폴더의 임시 파일 → fsync → os.replace (원자적 교체). 큰 행렬을 CPU 에 통째로 여러 벌 만들지 않는다.
# ======================================================================
class NpzStreamWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=str(self.path.parent))
        os.close(fd)
        self.tmp = Path(tmp)
        self.zf: zipfile.ZipFile | None = zipfile.ZipFile(self.tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True)
        self.hashes: dict[str, str] = {}
        self.nbytes = 0

    def add_rows(self, name: str, shape: Sequence[int], dtype: Any, chunks: Iterator[np.ndarray]) -> str:
        dt = np.dtype(dtype)
        shape = tuple(int(s) for s in shape)
        want = int(math.prod(shape)) * dt.itemsize
        h = hashlib.sha256()
        got = 0
        with self.zf.open(name + ".npy", "w", force_zip64=True) as f:
            np.lib.format.write_array_header_1_0(f, {"descr": np.lib.format.dtype_to_descr(dt), "fortran_order": False, "shape": shape})
            for c in chunks:
                c = np.ascontiguousarray(c, dtype=dt)
                mv = memoryview(c).cast("B")
                f.write(mv)
                h.update(mv)
                got += len(mv)
        if got != want:
            raise IntegrityError(f"checkpoint 배열 {name}: 쓴 바이트 {got:,} ≠ 모양 {shape} 의 {want:,}")
        self.hashes[name] = h.hexdigest()
        self.nbytes += got
        return self.hashes[name]

    def add_array(self, name: str, arr: np.ndarray) -> str:
        a = np.ascontiguousarray(arr)
        return self.add_rows(name, a.shape, a.dtype, iter([a]))

    def close(self) -> None:
        self.zf.close()
        self.zf = None
        with open(self.tmp, "rb+") as f:
            os.fsync(f.fileno())
        with contextlib.suppress(OSError):
            os.chmod(self.tmp, 0o644)
        for k in range(8):
            try:
                os.replace(self.tmp, self.path)
                return
            except PermissionError:
                if k == 7:
                    raise
                time.sleep(0.25 * (k + 1))

    def abort(self) -> None:
        with contextlib.suppress(Exception):
            if self.zf is not None:
                self.zf.close()
        with contextlib.suppress(OSError):
            os.unlink(self.tmp)


class NpzStreamReader:
    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            self.zf = zipfile.ZipFile(self.path, "r")
        except (OSError, zipfile.BadZipFile) as exc:
            raise IntegrityError(f"{self.path} 를 열 수 없다 (손상되었거나 다른 형식): {exc}") from exc
        self.names = {n[:-4] for n in self.zf.namelist() if n.endswith(".npy")}

    def _open(self, name: str) -> tuple[Any, tuple[int, ...], np.dtype]:
        if name not in self.names:
            raise IntegrityError(f"{self.path.name} 에 배열 {name} 이 없다.")
        f = self.zf.open(name + ".npy")
        ver = np.lib.format.read_magic(f)
        shape, fortran, dt = (np.lib.format.read_array_header_1_0(f) if ver == (1, 0) else np.lib.format.read_array_header_2_0(f))
        if fortran or dt.hasobject:
            f.close()
            raise IntegrityError(f"{self.path.name}: 배열 {name} 의 형식이 올바르지 않다.")
        return f, tuple(int(s) for s in shape), dt

    def read_small(self, name: str) -> np.ndarray:
        f, shape, dt = self._open(name)
        with f:
            data = f.read()
        if len(data) != int(math.prod(shape)) * dt.itemsize:
            raise IntegrityError(f"{self.path.name}: 배열 {name} 의 길이가 모양과 다르다.")
        return np.frombuffer(data, dt).reshape(shape).copy()

    def iter_rows(self, name: str, shape: Sequence[int], dtype: Any, rows: int, expect_sha: str | None) -> Iterator[tuple[int, int, np.ndarray]]:
        """행 조각 (j0, j1, 배열) 을 차례로 준다. 끝까지 읽으면 sha256 을 기록과 대조한다 (다르면 IntegrityError)."""
        f, shp, dt = self._open(name)
        want_shape, want_dt = tuple(int(s) for s in shape), np.dtype(dtype)
        if shp != want_shape or dt != want_dt:
            f.close()
            raise IntegrityError(f"{self.path.name}: 배열 {name} 의 모양·형 {shp} {dt} 이 기대 {want_shape} {want_dt} 와 다르다.")
        row_bytes = int(math.prod(shp[1:])) * dt.itemsize
        h = hashlib.sha256()
        with f:
            for j0 in range(0, shp[0], max(1, int(rows))):
                j1 = min(shp[0], j0 + max(1, int(rows)))
                buf = f.read((j1 - j0) * row_bytes)
                if len(buf) != (j1 - j0) * row_bytes:
                    raise IntegrityError(f"{self.path.name}: 배열 {name} 이 잘렸다.")
                h.update(buf)
                yield j0, j1, np.frombuffer(buf, dt).reshape((j1 - j0,) + shp[1:])
        if expect_sha is not None and h.hexdigest() != expect_sha:
            raise IntegrityError(f"{self.path.name}: 배열 {name} 의 sha256 이 기록과 다르다 (손상된 checkpoint).")

    def close(self) -> None:
        self.zf.close()


class RunLock:
    """실행 폴더 잠금 (운영체제 파일 잠금: Windows msvcrt · 그 밖 fcntl). 프로세스가 끝나면 (강제 종료 포함) 운영체제가 풀어 준다.
    같은 실행 폴더를 두 프로그램이 동시에 학습하지 않게 한다. 잠금을 지원하지 않는 파일 시스템이면 경고만 남기고 진행한다."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.f: Any = None
        self.note = ""

    def acquire(self) -> bool:
        import errno                                                        # noqa: PLC0415
        self.f = open(self.path, "a+b")
        try:
            if sys.platform.startswith("win"):
                import msvcrt                                               # noqa: PLC0415
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl                                                # noqa: PLC0415
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            busy = {errno.EAGAIN, errno.EACCES, getattr(errno, "EWOULDBLOCK", errno.EAGAIN), getattr(errno, "EDEADLK", -1),
                    getattr(errno, "EDEADLOCK", -1)}
            if exc.errno in busy:
                self.f.close()
                self.f = None
                return False
            self.note = f"폴더 잠금을 쓸 수 없는 파일 시스템이다 ({exc}) — 잠금 없이 진행한다."
        with contextlib.suppress(OSError):
            self.f.seek(0)
            self.f.truncate()
            self.f.write(f"pid {os.getpid()} · {utc_now()}\n".encode("utf-8"))
            self.f.flush()
        return True

    def release(self) -> None:
        if self.f is not None:
            with contextlib.suppress(Exception):
                if sys.platform.startswith("win"):
                    import msvcrt                                           # noqa: PLC0415
                    self.f.seek(0)
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
            with contextlib.suppress(Exception):
                self.f.close()
            self.f = None


def remove_stale_temp_files(folder: Path) -> list[tuple[str, int]]:
    """강제 종료 등으로 남은 원자적 쓰기의 임시 파일 (<이름>.<무작위>.tmp) 을 지운다. 잠금을 잡은 뒤에만 부른다."""
    out = []
    for p in Path(folder).glob("*.tmp"):
        parts = p.name.split(".")
        if len(parts) >= 3 and p.is_file():
            with contextlib.suppress(OSError):
                size = int(p.stat().st_size)
                p.unlink()
                out.append((p.name, size))
    return out


# ======================================================================
# 완전연결 피질 12 층 + 출력층 H. 상주 상태 = 층별 r (float32) · 초기 부호 (int8 ±1) · q·θ · H (float64, CPU).
#   유효 w = 부호·|w0|·(1 + r) 는 지금 계산하는 출력행 블록만 만든다 (모델을 여러 벌 복제하지 않는다).
#   교정은 두 좌표로 전달한다: D = P − N (부호 있는 행렬 W 로), M = P + N (|W| 로). 둘 다 [배치, 뉴런] 배열이며 한 배치 안에서만 쓴다.
# ======================================================================
def _nograd(fn: Callable[..., Any]) -> Callable[..., Any]:
    """torch.no_grad 를 호출 때만 건다 (PyTorch 가 없어도 import 는 된다; 전역 grad 설정은 바꾸지 않는다)."""
    @functools.wraps(fn)
    def wrapper(*a: Any, **k: Any) -> Any:
        with torch.no_grad():
            return fn(*a, **k)
    return wrapper


class FCLayer:
    def __init__(self, index: int, key: str, src: str, n_in: int, n_out: int, start: int):
        self.index, self.key, self.src = int(index), key, src
        self.n_in, self.n_out = int(n_in), int(n_out)
        self.start, self.end = int(start), int(start) + int(n_out)          # frozen_stem 의 q·θ 구간
        self.l6 = key.split("/")[-1] in L6_RULE["layers"]
        self.edges = self.n_in * self.n_out
        self.w0_abs = float(np.float32(1.0 / math.sqrt(self.n_in)))        # |w0| (float32 로 저장되는 값)


def build_layers(table: Sequence[tuple[str, str, int, int]] = LAYER_TABLE) -> list[FCLayer]:
    out, n = [], 0
    for i, (key, src, n_in, n_out) in enumerate(table):
        if i > 0 and (src != table[i - 1][0] or int(n_in) != int(table[i - 1][3])):
            raise V20Error(f"층 사슬이 끊겼다: {table[i - 1][0]} → {key}")
        if int(n_in) < 1 or int(n_out) < 1:
            raise V20Error(f"{key}: 입력·출력 수는 1 이상이다.")
        out.append(FCLayer(i, key, src, n_in, n_out, n))
        n += int(n_out)
    return out


def layer_ranges(layers: Sequence[FCLayer]) -> dict[str, list[int]]:
    return {L.key: [L.start, L.end] for L in layers}


def structure_record(layers: Sequence[FCLayer], head_shape: Sequence[int]) -> dict[str, Any]:
    mats = [{"index": L.index, "from": L.src, "to": L.key, "shape": [L.n_out, L.n_in], "n_in": L.n_in, "n_out": L.n_out,
             "connections": L.edges, "w0_abs": L.w0_abs, "l6": "전체층 평균 (자기 제외)" if L.l6 else "없음 (g = 1)"} for L in layers]
    k, d = int(head_shape[0]), int(head_shape[1])
    mats.append({"index": len(layers), "from": layers[-1].key, "to": "숫자 출력", "shape": [k, d], "n_in": d, "n_out": k, "connections": k * d,
                 "w0_abs": None, "l6": "적용하지 않음"})
    cortex = int(sum(L.edges for L in layers))
    return {"matrices": mats, "cortex_gains": cortex, "head_weights": k * d, "total_params": cortex + k * d,
            "neurons": int(sum(L.n_out for L in layers)), "matrix_order": "[출력 수, 입력 수]",
            "float32_gain_bytes": cortex * 4, "int8_sign_bytes": cortex,
            "largest_matrix": max(([L.n_out, L.n_in] for L in layers), key=lambda s: s[0] * s[1])}


def sign_rows(seed: int, li: int, j0: int, j1: int, n_in: int) -> np.ndarray:
    """층 li 의 출력행 j0..j1−1 부호 (int8 ±1). 행마다 PCG64(SeedSequence([seed, 19, li, j])) 의 독립 흐름 → 블록을 어떻게 나눠도 같다
    (v19 와 같은 비트 생성·행 순서)."""
    nbytes = (int(n_in) + 7) // 8
    out = np.empty((int(j1) - int(j0), int(n_in)), np.int8)
    for j in range(int(j0), int(j1)):
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), SIGN_STREAM_TAG, int(li), int(j)])))
        bits = np.unpackbits(np.frombuffer(g.bytes(nbytes), np.uint8), count=int(n_in))
        out[j - int(j0)] = bits.astype(np.int8) * 2 - 1
    return out


def l6_gain(a: Any) -> Any:
    """전체층 L6: μ_j = (Σ_m a_m − a_j)/(n − 1), g_j = clip(1 + κ(a_j/(μ_j + ε) − 1), g_min, g_max). n = 1 이면 g = 1.
    합은 float64 로 구하고 (a ≥ 0 이므로 반올림으로 생긴 음수 μ 는 0 으로 둔다) 결과는 원래 자료형으로 되돌린다."""
    n = int(a.shape[1])
    if n <= 1:
        return torch.ones_like(a)
    a64 = a.double()
    tot = a64.sum(dim=1, keepdim=True)
    mu = torch.clamp(tot - a64, min=0.0) / float(n - 1)
    g = 1.0 + float(L6_RULE["kappa"]) * (a64 / (mu + float(L6_RULE["epsilon"])) - 1.0)
    return torch.clamp(g, float(L6_RULE["g_min"]), float(L6_RULE["g_max"])).to(a.dtype)


def safe_ratio(num: Any, den: Any) -> Any:
    """num/den — 분모가 양수인 원소만 나누고 나머지는 0 (고정 epsilon 을 더하지 않는다)."""
    pos = den > 0
    return torch.where(pos, num / torch.where(pos, den, torch.ones_like(den)), torch.zeros_like(num))


def sample_scale(X: Any) -> tuple[Any, Any]:
    """X̃ = 표본마다 |X| 를 그 표본의 최대 |X| 로 나눈 값 (최대가 0 이면 모두 0) · |X|. 전달의 분모와 마지막 곱에 같은 X̃ 를 쓴다."""
    ax = X.abs()
    mx = ax.amax(dim=1, keepdim=True)
    return ax / torch.where(mx > 0, mx, torch.ones_like(mx)), ax


def dual_trace_block(Xr: Any, LD_b: Any, LM_b: Any, absw: Any, sgn: Any, gd: Any, gm: Any) -> None:
    """한 출력행 블록의 앞층 두 채널 기여를 누적한다 (갱신 전 w).
    S = X̃·|W|ᵀ (그 행의 모든 입력 — 분모가 블록 안에서 완성된다), A_D = L_D/S, A_M = L_M/S (S > 0 인 원소만),
    ① gm += A_M·|W|  ② 같은 버퍼에 부호를 곱해 W 로 바꾼 뒤 gd += A_D·W.  absw 버퍼는 W 로 바뀐다 (메모리 재사용).
    두 채널이 같은 분모 S 를 쓴다 (부호별로 따로 정규화하지 않는다)."""
    S = Xr @ absw.T
    A_D = safe_ratio(LD_b, S)
    A_M = safe_ratio(LM_b, S)
    gm.addmm_(A_M, absw)
    absw.mul_(sgn)
    gd.addmm_(A_D, absw)


@_nograd
def dual_trace_rows(X: Any, W: Any, LD: Any, LM: Any, rows: int | None = None) -> tuple[Any, Any]:
    """일반 행렬 W [n_out, n_in] (양수·음수·0) 의 두 채널 전달 (D_prev, M_prev) = (X̃ ⊙ Σ_블록 A_D·W, X̃ ⊙ Σ_블록 A_M·|W|).
    개발 검산에서 임의의 X·W 와 경로별 반복문 참조를 비교한다 (모델의 역방향과 같은 dual_trace_block 을 쓴다)."""
    Xr, _ax = sample_scale(X)
    gd = torch.zeros((int(X.shape[0]), int(W.shape[1])), dtype=X.dtype, device=X.device)
    gm = torch.zeros_like(gd)
    rb = int(W.shape[0]) if rows is None else max(1, int(rows))
    for j0 in range(0, int(W.shape[0]), rb):
        j1 = min(int(W.shape[0]), j0 + rb)
        dual_trace_block(Xr, LD[:, j0:j1], LM[:, j0:j1], W[j0:j1].abs(), torch.sign(W[j0:j1]).to(torch.int8), gd, gm)
    return Xr * gd, Xr * gm


class FCModel:
    def __init__(self, layers: Sequence[FCLayer], q_full: np.ndarray, thr_full: np.ndarray, H0: np.ndarray, *, device: Any,
                 seed: int, dtype: Any = None, block_elems: int | None = None, r_min: float | None = None, r_max: float | None = None):
        self.layers = list(layers)
        self.dev = device
        self.dt = dtype if dtype is not None else torch.float32
        self.np_dt = np.float32 if self.dt == torch.float32 else np.float64
        self.seed = int(seed)
        self.r_lo = float(SETTINGS["r_min"] if r_min is None else r_min)
        self.r_hi = float(SETTINGS["r_max"] if r_max is None else r_max)
        self.r = [torch.zeros((L.n_out, L.n_in), dtype=self.dt, device=device) for L in self.layers]
        self.sign = [torch.empty((L.n_out, L.n_in), dtype=torch.int8, device=device) for L in self.layers]
        self.q = [self._t(q_full[L.start:L.end]) for L in self.layers]
        self.thr = [self._t(thr_full[L.start:L.end]) for L in self.layers]
        self.H0 = np.asarray(H0, np.float64).copy()
        self.H = self.H0.copy()
        self.block_elems = int(block_elems or (1 << 26))
        self.sign_sha: list[str] = []
        self.sign_record: list[dict[str, Any]] = []
        self.dirty = False                                   # 배치 도중 r 을 바꾸기 시작했고 아직 그 배치를 끝내지 못했다
        self._fault: Callable[[str, int], None] | None = None  # 개발 검산의 오류 주입용 (실행에서는 None)
        fi = torch.finfo(self.dt)
        self.dm_rtol = DM_RTOL[np.dtype(self.np_dt).name]   # |D| ≤ M 검사의 반올림 허용 (상대)
        self.dm_atol = 8.0 * float(fi.tiny) * float(fi.eps)  # 비정규 수 몇 칸 (절대)

    def _t(self, a: Any) -> Any:
        return torch.from_numpy(np.array(a, dtype=self.np_dt, copy=True, order="C")).to(self.dev)

    def to_np(self, x: Any) -> np.ndarray:
        return x.detach().to("cpu").numpy()

    # ---------------------------------------------------------------- 초기화
    def init_signs(self, rows_per_chunk: int = 2048) -> list[dict[str, Any]]:
        """부호를 행 흐름으로 만들어 장치에 올린다. 층마다 packbits 의 sha256 · 서로 같은 행의 수를 기록한다."""
        self.sign_sha, self.sign_record = [], []
        for L in self.layers:
            h = hashlib.sha256()
            seen: set[bytes] = set()
            dup = 0
            for j0 in range(0, L.n_out, rows_per_chunk):
                j1 = min(L.n_out, j0 + rows_per_chunk)
                s = sign_rows(self.seed, L.index, j0, j1, L.n_in)
                packed = np.packbits(s > 0, axis=1)
                h.update(packed.tobytes())
                for row in packed:
                    b = row.tobytes()
                    if b in seen:
                        dup += 1
                    seen.add(b)
                self.sign[L.index][j0:j1].copy_(torch.from_numpy(s))
            del seen
            self.sign_sha.append(h.hexdigest())
            self.sign_record.append({"layer": L.key, "stream": f"PCG64(SeedSequence([{self.seed}, {SIGN_STREAM_TAG}, {L.index}, 출력행 j]))",
                                     "w0": f"±{L.w0_abs:.9g} (= ±1/√{L.n_in}, float32)", "packed_sign_sha256": self.sign_sha[-1],
                                     "duplicate_rows": dup})
        return self.sign_record

    def init_sha(self) -> str:
        return sha256_text("|".join(self.sign_sha))

    def reset(self) -> None:
        for r in self.r:
            r.zero_()
        self.H = self.H0.copy()
        self.dirty = False

    def bytes_resident(self) -> int:
        return sum(L.edges for L in self.layers) * (np.dtype(self.np_dt).itemsize + 1)

    # ---------------------------------------------------------------- 블록
    def rows_per_block(self, L: FCLayer) -> int:
        return max(1, min(L.n_out, int(self.block_elems) // L.n_in))

    def blocks(self, L: FCLayer) -> list[tuple[int, int]]:
        rb = self.rows_per_block(L)
        return [(j0, min(L.n_out, j0 + rb)) for j0 in range(0, L.n_out, rb)]

    def block_plan(self) -> dict[str, Any]:
        return {"block_elems": int(self.block_elems), "rows_per_block": {L.key: self.rows_per_block(L) for L in self.layers},
                "blocks": {L.key: len(self.blocks(L)) for L in self.layers}}

    def _absw(self, li: int, j0: int, j1: int) -> Any:
        """|w| = |w0|·(1 + r) (r 이 바뀌기 전의 값으로 새 버퍼를 만든다)."""
        a = self.r[li][j0:j1] + 1.0
        return a.mul_(self.layers[li].w0_abs)

    def w_rows(self, li: int, j0: int, j1: int) -> Any:
        return self._absw(li, j0, j1).mul_(self.sign[li][j0:j1])

    # ---------------------------------------------------------------- 순방향
    def _matmul_rows(self, li: int, x: Any) -> Any:
        L = self.layers[li]
        bl = self.blocks(L)
        if len(bl) == 1:
            return x @ self.w_rows(li, 0, L.n_out).T
        u = torch.empty((int(x.shape[0]), L.n_out), dtype=self.dt, device=self.dev)
        for j0, j1 in bl:
            u[:, j0:j1] = x @ self.w_rows(li, j0, j1).T
        return u

    @_nograd
    def forward(self, x0: Any, record: bool = False) -> tuple[Any, list[dict[str, Any]] | None]:
        """u = x·wᵀ → s = max(0, u − θ) → a = q·s → (L2·L3) g = 전체층 L6 → h = g·a. record = 이 배치의 역방향에 쓸 입력·활성·g 를 보관."""
        rec: list[dict[str, Any]] | None = [] if record else None
        x = x0
        for li, L in enumerate(self.layers):
            if self._fault is not None:
                self._fault("forward", li)
            u = self._matmul_rows(li, x)
            s = torch.clamp(u - self.thr[li], min=0.0)
            a = self.q[li] * s
            g = l6_gain(a) if L.l6 else None
            h = a if g is None else a * g
            if rec is not None:
                rec.append({"x": x, "act": s > 0, "g": g})
            x = h
        return x, rec

    def neuron_coef(self, li: int, R: dict[str, Any]) -> Any:
        """b = q·g·1[s > 0] (순방향 때의 g · 활성; L6 평균의 미분은 더하지 않는다)."""
        b = self.q[li] * R["act"].to(self.dt)
        return b if R["g"] is None else b * R["g"]

    def check_dm(self, D: Any, M: Any, where: str) -> None:
        """D·M 이 유한하고 M ≥ 0, |D| ≤ M (반올림 허용 안) 인지 확인한다. 깨지면 원인을 적어 안전하게 멈춘다."""
        if not (bool(torch.isfinite(D).all()) and bool(torch.isfinite(M).all())):
            raise NumericalError(f"{where}: 교정 D·M 에 NaN/Inf 가 있다 (앞 계산에서 비유한 값이 생겼다)")
        if bool((M < 0).any()):
            raise NumericalError(f"{where}: 상쇄 전 총량 M 에 음수가 있다")
        exc = D.abs() - M
        bad = exc > (self.dm_rtol * M + self.dm_atol)
        if bool(bad.any()):
            raise NumericalError(f"{where}: |D| ≤ M 이 반올림 오차를 넘어 깨졌다 ({int(bad.sum())} 개, 최대 |D| − M = {float(exc.max()):.3e})")

    # ---------------------------------------------------------------- 두 채널 전달 + 간선별 충돌 반영 갱신 (층 역순 · 출력행 블록마다 제자리)
    @_nograd
    def backward_update(self, rec: list[dict[str, Any]], D_top: Any, M_top: Any, eta_edge: float, n_batch: int,
                        probe: dict[str, Any] | None = None, collect: list[dict[str, Any]] | None = None) -> None:
        """D_top·M_top: IT/L3 에 도착한 표본별 두 좌표 [B, n]. 층마다 b = q·g·1[s>0], L_D = b·D, L_M = b·M.
        출력행 블록마다 (갱신 전 w 로) ① S = X̃·|W|ᵀ, gm += (L_M/S)·|W|, 같은 버퍼를 W 로 바꿔 gd += (L_D/S)·W
        ② U = L_Dᵀ·X (실제 X), V = L_Mᵀ·|X| (배치 합; 평균은 실제 배치 크기로), C = clip(|U|/V, 0, 1), F = 1 − 0.5·(1 − C),
           Δr = η_edge·n_in·w0·F·U/B (V = 0 → 0) 를 그 블록 r 에 더하고 [r_min, r_max] 로 자른다.
        모든 블록을 마친 뒤에야 D_prev = X̃ ⊙ gd, M_prev = X̃ ⊙ gm 로 아래층에 간다 (아래층은 그 뒤에 바꾼다). F 는 전달에 곱하지 않는다.
        V1/L4 에서도 LGN→V1/L4 간선을 갱신하지만 LGN 앞으로는 보내지 않는다."""
        D, M = D_top, M_top
        self.check_dm(D, M, f"{self.layers[-1].key} 도착 (출력층에서 분리)")
        c = float(CONFLICT_RULE["coef"])                                     # F = 1 − c·K = (1 − c) + c·C
        for li in range(len(self.layers) - 1, -1, -1):
            L, R = self.layers[li], rec[li]
            b = self.neuron_coef(li, R)
            LD, LM = D * b, M * b
            if collect is not None:
                collect.append({"layer": L.key, "D": D.clone(), "M": M.clone(), "LD": LD.clone(), "LM": LM.clone()})
            X = R["x"]
            need_src = li > 0
            Xr, aX = sample_scale(X)
            if need_src:
                gd = torch.zeros((int(X.shape[0]), L.n_in), dtype=self.dt, device=self.dev)
                gm = torch.zeros_like(gd)
            coef = float(eta_edge) * L.n_in * L.w0_abs / float(n_batch)        # Δr = coef·F·U_합·부호 = η·n_in·w0·F·mean_b(L_D·x)
            ps = self._probe_layer_start(L, D, M, LD, LM) if probe is not None else None
            for j0, j1 in self.blocks(L):
                sg = self.sign[li][j0:j1]
                LD_b, LM_b = LD[:, j0:j1], LM[:, j0:j1]
                Wb = None
                if need_src:
                    Wb = self._absw(li, j0, j1)                              # 갱신 전 |W|
                    dual_trace_block(Xr, LD_b, LM_b, Wb, sg, gd, gm)         # Wb 는 이제 W (더 쓰지 않는다)
                U = LD_b.T @ X                                               # Σ_b L_D·x (부호 있는 수정 요청)
                V = LM_b.T @ aX                                              # Σ_b L_M·|x| (상쇄 전 수정 요청 총량)
                if self._fault is not None:
                    self._fault("update", li)
                nov = V <= 0                                                 # 무신호 (V = 0)
                if ps is not None:
                    self._probe_requests(ps, LD_b, aX, U, V, nov)
                T = torch.abs(U, out=Wb) if Wb is not None else U.abs()     # 버퍼 재사용
                V.masked_fill_(nov, 1.0)
                T.div_(V).clamp_(max=1.0).mul_(c).add_(1.0 - c)              # F = 1 − c·(1 − C),  C = clip(|U|/V, 0, 1)
                T.masked_fill_(nov, 0.0)                                     # V = 0 → 수정 0 (무신호)
                if ps is not None:
                    ps["F_sum"] += _chunk_sum(T)                             # V > 0 인 간선의 F 합
                T.mul_(U)                                                    # F·U (간선마다 배치 집계 뒤 한 번)
                if ps is not None:
                    ps["FU_abs_sum"] += _chunk_sum(T, absolute=True)
                T.mul_(sg).mul_(coef)                                        # Δr 후보 = η·n_in·w0·F·U/B
                if not bool(torch.isfinite(T).all()):
                    raise NumericalError(f"{L.key} 행 {j0}~{j1 - 1}: 배율 갱신 후보에 NaN/Inf")
                r_b = self.r[li][j0:j1]
                if ps is None:
                    r_b.add_(T).clamp_(self.r_lo, self.r_hi)
                    self.dirty = True
                else:
                    self.dirty = True
                    self._update_probe(ps, r_b, T, L.w0_abs)
                del T, U, V, nov, Wb
            if ps is not None:
                probe[L.key] = self._probe_layer_end(ps, L, n_batch)
            if need_src:
                D, M = Xr * gd, Xr * gm
                del gd, gm
                self.check_dm(D, M, f"{L.key} → {L.src}")
            del Xr, aX

    # ---------------------------------------------------------------- 진단 (각 epoch 첫 학습 배치 한 개)
    def _probe_layer_start(self, L: FCLayer, D: Any, M: Any, LD: Any, LM: Any) -> dict[str, float]:
        """(가) 표본·뉴런의 경로 충돌: M > 0 에서 1 − |D|/M. 이 층에 도착한 D·M 과 활성으로 걸러진 L_D·L_M."""
        d, m = D.double(), M.double()
        ad = d.abs()
        pos = m > 0
        one = torch.ones_like(m)
        ratio = torch.where(pos, ad / torch.where(pos, m, one), torch.zeros_like(m))
        lD, lM = LD.double(), LM.double()
        st = torch.stack([ad.sum(), m.sum(), d.sum(), (~pos).sum().double(), pos.sum().double(), torch.where(pos, 1.0 - ratio, 0.0 * m).sum(),
                          (pos & (d == 0)).sum().double(), torch.where(pos, ratio - 1.0, 0.0 * m).max(), lD.abs().sum(), lM.sum(),
                          (lM == 0).sum().double(), (lM > 0).sum().double(), (d > 0).sum().double(), (d < 0).sum().double()]).cpu().numpy()
        z = {k: 0.0 for k in ("V_pos", "V_sum", "U_abs_sum", "J_sum", "full_conflict_edges", "F_sum", "FU_abs_sum", "cand_nz", "cand_abs",
                              "cand_max", "r_changed", "w_changed", "clipped")}
        z.update(n=float(d.numel()), absD_sum=float(st[0]), M_sum=float(st[1]), D_sum=float(st[2]), M_zero=float(st[3]), M_pos=float(st[4]),
                 pc_sum=float(st[5]), full_conflict_neurons=float(st[6]), dm_ratio_excess_max=float(st[7]), absLD_sum=float(st[8]),
                 LM_sum=float(st[9]), LM_zero=float(st[10]), LM_pos=float(st[11]), D_pos=float(st[12]), D_neg=float(st[13]))
        return z

    def _probe_requests(self, ps: dict[str, float], LD_b: Any, aX: Any, U: Any, V: Any, nov: Any) -> None:
        """(나)·(다) 블록의 간선 요청: V > 0 수 · ΣV · Σ|U| · 완전 충돌 (V > 0 이고 U = 0) · J = Σ_b |L_D·x| (진단 전용). 작은 조각으로 센다."""
        rows = max(1, (1 << 24) // max(1, int(U.shape[1])))
        acc = torch.zeros(5, dtype=torch.float64, device=U.device)
        for a in range(0, int(U.shape[0]), rows):
            u_, v_, nv_ = U[a:a + rows], V[a:a + rows], nov[a:a + rows]
            j_ = LD_b[:, a:a + rows].abs().T @ aX
            acc += torch.stack([(~nv_).sum().double(), v_.sum(dtype=torch.float64), u_.abs().sum(dtype=torch.float64), j_.sum(dtype=torch.float64),
                                ((~nv_) & (u_ == 0)).sum().double()])
            del j_
        st = acc.cpu().numpy()
        ps["V_pos"] += float(st[0])
        ps["V_sum"] += float(st[1])
        ps["U_abs_sum"] += float(st[2])
        ps["J_sum"] += float(st[3])
        ps["full_conflict_edges"] += float(st[4])

    def _update_probe(self, ps: dict[str, float], r_b: Any, T: Any, w0_abs: float) -> None:
        """조각마다 r 갱신 (전체 갱신과 같은 원소별 계산) 과 함께: 후보 Δr ≠ 0 · |Δr| 합·최대 · r 이 바뀐 수 ·
        실제 유효 w (float32 의 (1 + r)·|w0|) 가 바뀐 수 · 잘린 수."""
        rows = max(1, (1 << 24) // max(1, int(T.shape[1])))
        acc = torch.zeros(5, dtype=torch.float64, device=T.device)
        for a in range(0, int(T.shape[0]), rows):
            t_, rv = T[a:a + rows], r_b[a:a + rows]
            o_ = rv.clone()
            rv.add_(t_).clamp_(self.r_lo, self.r_hi)
            raw = o_ + t_
            acc += torch.stack([(t_ != 0).sum().double(), t_.abs().sum(dtype=torch.float64), (rv != o_).sum().double(),
                                ((rv + 1.0) * w0_abs != (o_ + 1.0) * w0_abs).sum().double(),
                                ((raw < self.r_lo) | (raw > self.r_hi)).sum().double()])
            if t_.numel():
                ps["cand_max"] = max(ps["cand_max"], float(t_.abs().max()))
            del o_, raw
        st = acc.cpu().numpy()
        ps["cand_nz"] += float(st[0])
        ps["cand_abs"] += float(st[1])
        ps["r_changed"] += float(st[2])
        ps["w_changed"] += float(st[3])
        ps["clipped"] += float(st[4])

    @staticmethod
    def _probe_layer_end(ps: dict[str, float], L: FCLayer, n_batch: int) -> dict[str, Any]:
        n, E, B = max(1.0, ps["n"]), float(L.edges), float(n_batch)
        Vs, Js, Us = ps["V_sum"] / B, ps["J_sum"] / B, ps["U_abs_sum"] / B
        Vp = ps["V_pos"]
        fmean = ps["F_sum"] / Vp if Vp > 0 else None
        return {"batch_n": int(n_batch), "neurons": int(L.n_out),
                # (가) 표본·뉴런의 경로 충돌
                "D_mean_abs": ps["absD_sum"] / n, "M_mean": ps["M_sum"] / n, "P_mean": (ps["M_sum"] + ps["D_sum"]) / (2 * n),
                "N_mean": (ps["M_sum"] - ps["D_sum"]) / (2 * n), "D_over_M": ps["absD_sum"] / ps["M_sum"] if ps["M_sum"] > 0 else None,
                "M_zero_frac": ps["M_zero"] / n, "path_conflict_mean": ps["pc_sum"] / ps["M_pos"] if ps["M_pos"] > 0 else None,
                "full_conflict_neurons": int(ps["full_conflict_neurons"]), "D_pos_frac": ps["D_pos"] / n, "D_neg_frac": ps["D_neg"] / n,
                "dm_ratio_excess_max": ps["dm_ratio_excess_max"], "LD_mean_abs": ps["absLD_sum"] / n, "LM_mean": ps["LM_sum"] / n,
                "LM_zero_frac": ps["LM_zero"] / n,
                # (나) 간선의 충돌과 수정
                "edges": int(E), "V_pos": int(Vp), "no_signal": int(E - Vp), "full_conflict_edges": int(ps["full_conflict_edges"]),
                "K_mean": (1.0 - fmean) / float(CONFLICT_RULE["coef"]) if fmean is not None else None, "F_mean": fmean,
                "U_mean_abs": Us / E, "FU_mean_abs": ps["FU_abs_sum"] / B / E,
                "dr_candidates_nonzero": int(ps["cand_nz"]), "dr_candidate_mean_abs": ps["cand_abs"] / E, "dr_candidate_max_abs": ps["cand_max"],
                "r_changed": int(ps["r_changed"]), "w_changed": int(ps["w_changed"]), "r_clipped": int(ps["clipped"]),
                # (다) 상쇄의 출처 (합계 기준)
                "V_total": Vs, "J_total": Js, "U_abs_total": Us,
                "path_cancel_ratio": (Vs - Js) / Vs if Vs > 0 else None, "sample_cancel_ratio": (Js - Us) / Vs if Vs > 0 else None,
                "total_cancel_ratio": 1.0 - Us / Vs if Vs > 0 else None}

    # ---------------------------------------------------------------- epoch 경계 요약 (전체 간선을 한 번 줄여서)
    @_nograd
    def r_summary(self) -> dict[str, Any]:
        """epoch 경계에서 한 번: 층별 누적 r (≠ 0 비율·|r| 평균·최대·경계) 과 실제 유효 w — float32 로 계산한 w = (1 + r)·|w0| 가
        초기 |w0| 와 다른 비율, 평균 |w − w0|/|w0|, ‖w‖/‖w0‖. 출력행 블록 (1,600 만 원소) 단위로 줄인다."""
        out: dict[str, Any] = {}
        for li, L in enumerate(self.layers):
            acc = torch.zeros(8, dtype=torch.float64, device=self.dev)
            mx = torch.zeros((), dtype=torch.float64, device=self.dev)
            rows = max(1, (1 << 24) // L.n_in)
            w0 = float(L.w0_abs)
            for j0 in range(0, L.n_out, rows):
                r32 = self.r[li][j0:j0 + rows]
                wv = (r32 + 1.0) * w0                                       # 순방향이 쓰는 |w| (모델 자료형)
                rel = (wv.double() - w0) / w0
                acc += torch.stack([r32.sum(dtype=torch.float64), r32.abs().sum(dtype=torch.float64), (r32 != 0).sum().double(),
                                    rel.abs().sum(), (wv != w0).sum().double(), ((wv.double() / w0) ** 2).sum(),
                                    (r32 <= self.r_lo + 1e-7).sum().double(), (r32 >= self.r_hi - 1e-7).sum().double()])
                mx = torch.maximum(mx, r32.abs().max().double())
                del wv, rel
            a = acc.cpu().numpy()
            n = float(L.edges)
            out[L.key] = {"edges": L.edges, "r_mean": a[0] / n, "r_mean_abs": a[1] / n, "r_nonzero_frac": a[2] / n, "r_max_abs": float(mx),
                          "w_changed_frac": a[4] / n, "w_changed": int(a[4]), "w_rel_change_mean": a[3] / n, "w_abs_change_mean": a[3] / n * w0,
                          "w_norm_ratio": math.sqrt(a[5] / n), "at_gamma_min": int(a[6]), "at_gamma_max": int(a[7])}
        return out

    def H_stats(self) -> dict[str, Any]:
        H = self.H
        return {"H_l2": float(np.linalg.norm(H)), "H_abs_mean": float(np.abs(H).mean()), "H_zero": int((H == 0).sum()),
                "H_pos": int((H > 0).sum()), "H_neg": int((H < 0).sum()), "H_rel_change": float(np.linalg.norm(H - self.H0) / max(1e-300, np.linalg.norm(self.H0)))}

    # ---------------------------------------------------------------- checkpoint (행 조각 단위로 흘려 쓰기·읽기)
    def _row_chunks(self, t: Any, L: FCLayer, itemsize: int) -> Iterator[np.ndarray]:
        rows = max(1, (64 << 20) // max(1, L.n_in * itemsize))
        for j0 in range(0, L.n_out, rows):
            yield self.to_np(t[j0:min(L.n_out, j0 + rows)])

    def _packed_sign_chunks(self, li: int) -> Iterator[np.ndarray]:
        L = self.layers[li]
        rows = max(1, (64 << 20) // max(1, L.n_in))
        for j0 in range(0, L.n_out, rows):
            yield np.packbits(self.to_np(self.sign[li][j0:min(L.n_out, j0 + rows)]) > 0, axis=1)

    def write_checkpoint(self, path: Path, state: dict[str, Any]) -> dict[str, Any]:
        """r (12 개) · 부호 (packbits) · H · 상태 JSON 을 한 파일로. 배열 sha256 과 params_sha256 (r·H) 을 상태에 넣는다."""
        if self.dirty:
            raise IntegrityError("배치 도중 바뀐 (부분 갱신) 모델은 저장하지 않는다.")
        w = NpzStreamWriter(path)
        try:
            isz = np.dtype(self.np_dt).itemsize
            for li, L in enumerate(self.layers):
                w.add_rows(f"r{li:02d}", (L.n_out, L.n_in), self.np_dt, self._row_chunks(self.r[li], L, isz))
                w.add_rows(f"sign{li:02d}", (L.n_out, (L.n_in + 7) // 8), np.uint8, self._packed_sign_chunks(li))
            w.add_array("H", self.H)
            meta = {"format": CKPT_FORMAT, "algorithm": ALGORITHM_ID, "program": PROGRAM, "version": VERSION, "utc": utc_now(),
                    "dtype": np.dtype(self.np_dt).name, "layers": [[L.key, L.n_in, L.n_out] for L in self.layers], "seed": self.seed,
                    "init_sha256": self.init_sha(), "r_range": [self.r_lo, self.r_hi], "arrays_sha256": dict(w.hashes),
                    "params_sha256": params_digest(w.hashes, len(self.layers)), "state": state}
            w.add_array("__meta__", np.frombuffer(dumps(meta, indent=None).encode("utf-8"), np.uint8))
            w.close()
        except BaseException:
            w.abort()
            raise
        return meta

    @_nograd
    def read_checkpoint(self, path: Path) -> dict[str, Any]:
        """같은 형식·알고리즘·구조·초기화 (부호) 의 v20 checkpoint 만 받는다. 읽는 도중 실패하면 모델은 부분 상태이므로 dirty 로 남긴다."""
        rd = NpzStreamReader(path)
        try:
            meta = json.loads(bytes(rd.read_small("__meta__")).decode("utf-8"))
            if meta.get("format") != CKPT_FORMAT or meta.get("algorithm") != ALGORITHM_ID:
                raise IntegrityError(f"{path.name} 는 이 프로그램 (v20 · {ALGORITHM_ID}) 의 checkpoint 가 아니다 (형식 {meta.get('format')}).")
            if meta.get("layers") != [[L.key, L.n_in, L.n_out] for L in self.layers] or meta.get("dtype") != np.dtype(self.np_dt).name:
                raise IntegrityError(f"{path.name}: 층 구조·자료형이 지금 모델과 다르다.")
            if meta.get("seed") != self.seed or meta.get("init_sha256") != self.init_sha():
                raise IntegrityError(f"{path.name}: 초기화 (seed·부호) 가 지금 모델과 다르다.")
            if meta.get("r_range") != [self.r_lo, self.r_hi]:
                raise IntegrityError(f"{path.name}: 배율 범위가 다르다.")
            sha = meta.get("arrays_sha256") or {}
            if params_digest(sha, len(self.layers)) != meta.get("params_sha256"):
                raise IntegrityError(f"{path.name}: 배열 해시 기록이 서로 맞지 않는다.")
            self.dirty = True
            isz = np.dtype(self.np_dt).itemsize
            for li, L in enumerate(self.layers):
                rows = max(1, (64 << 20) // max(1, L.n_in * isz))
                for j0, j1, a in rd.iter_rows(f"r{li:02d}", (L.n_out, L.n_in), self.np_dt, rows, sha.get(f"r{li:02d}")):
                    if not np.isfinite(a).all() or float(a.min()) < self.r_lo or float(a.max()) > self.r_hi:
                        raise IntegrityError(f"{path.name}: r{li:02d} 에 범위 밖 또는 비유한 값")
                    self.r[li][j0:j1].copy_(torch.from_numpy(a.copy()))
                srows = max(1, (64 << 20) // max(1, L.n_in))
                for j0, j1, a in rd.iter_rows(f"sign{li:02d}", (L.n_out, (L.n_in + 7) // 8), np.uint8, srows, sha.get(f"sign{li:02d}")):
                    mine = np.packbits(self.to_np(self.sign[li][j0:j1]) > 0, axis=1)
                    if not np.array_equal(mine, a):
                        raise IntegrityError(f"{path.name}: {L.key} 의 초기 부호가 지금 모델과 다르다.")
            H = rd.read_small("H")
            if H.shape != self.H0.shape or H.dtype != np.float64 or not np.isfinite(H).all() \
                    or hashlib.sha256(np.ascontiguousarray(H).tobytes()).hexdigest() != sha.get("H"):
                raise IntegrityError(f"{path.name}: H 의 모양·값·해시가 올바르지 않다.")
            self.H = H.copy()
            self.dirty = False
            return meta
        finally:
            rd.close()


def _chunk_sum(t: Any, absolute: bool = False) -> float:
    """큰 블록의 float64 합 (1,600 만 원소 조각)."""
    rows = max(1, (1 << 24) // max(1, int(t.shape[1])))
    tot = 0.0
    for a in range(0, int(t.shape[0]), rows):
        c = t[a:a + rows]
        tot += float((c.abs() if absolute else c).sum(dtype=torch.float64))
    return tot


def params_digest(hashes: dict[str, str], n_layers: int) -> str:
    """학습 파라미터 (r 12 개 + H) 의 식별값 = 배열 sha256 들을 이은 문자열의 sha256."""
    return sha256_text("|".join([hashes.get(f"r{li:02d}", "") for li in range(n_layers)] + [hashes.get("H", "")]))


def read_checkpoint_meta(path: Path) -> dict[str, Any]:
    rd = NpzStreamReader(path)
    try:
        return json.loads(bytes(rd.read_small("__meta__")).decode("utf-8"))
    finally:
        rd.close()


# ======================================================================
# 출력층 (float64, NumPy): 클래스마다 δ 를 P·N 으로 나누고 H 의 부호·R 로 IT/L3 에 두 좌표를 보낸다. 간선 요청 U_H·V_H 에 F 를 한 번. b = 0
# ======================================================================
def onehot(y: np.ndarray, k: int = N_CLASSES) -> np.ndarray:
    y = np.asarray(y, np.int64)
    t = np.zeros((len(y), int(k)), np.float64)
    t[np.arange(len(y)), y] = 1.0
    return t


def head_forward(H: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z = h·Hᵀ, p = softmax(z), log p = 안정적인 log-softmax (z − max − log Σ exp)."""
    with np.errstate(invalid="ignore", over="ignore"):
        z = h @ H.T
    if not np.isfinite(z).all():
        raise NumericalError("출력층 logit 에 NaN/Inf 가 있다 (피질 특징 또는 H 가 비유한).")
    m = z.max(axis=1, keepdims=True)
    e = np.exp(z - m)
    se = e.sum(axis=1, keepdims=True)
    return z, e / se, (z - m) - np.log(se)


def head_route(delta: np.ndarray, H: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """클래스를 합치기 전에 H 의 부호와 R 을 적용한다: 양수 간선은 (P, N) 그대로, 음수 간선은 바꿔서, 0 간선은 0 (R = 0).
    D_IT_i = Σ_k sign(H_ki)·R_ki·δ_k,  M_IT_i = Σ_k R_ki·|δ_k|   ([B, 146] 두 개)."""
    sH = np.sign(np.asarray(H, np.float64))[None, :, :]
    D_IT = (delta[:, :, None] * sH * R).sum(axis=1)
    M_IT = (np.abs(delta)[:, :, None] * R).sum(axis=1)
    return D_IT, M_IT


def conflict_factor(U: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """간선별 충돌 계수 (이번 실험의 가설): V > 0 이면 C = clip(|U|/V, 0, 1), K = 1 − C, F = 1 − 0.5·K. V = 0 이면 F = 0 (무신호).
    반환: F · C · (V > 0)."""
    U = np.asarray(U, np.float64)
    V = np.asarray(V, np.float64)
    pos = V > 0.0
    C = np.zeros_like(V)
    np.divide(np.abs(U), V, out=C, where=pos)
    C = np.clip(C, 0.0, 1.0)
    F = np.where(pos, 1.0 - float(CONFLICT_RULE["coef"]) * (1.0 - C), 0.0)
    return F, C, pos


def dual_head_rule(H: np.ndarray, h: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """모든 표본·클래스: δ = onehot − p (P = max(δ, 0), N = max(−δ, 0), D = δ, M = |δ|), c = H·h, S_k = Σ_i |c_ki|,
    R = |c|/S (S = 0 인 행은 0). IT/L3 로: D_IT·M_IT (head_route). 간선 요청 (실제 배치 크기 평균):
    U_H = mean_b(δ·h·R), V_H = mean_b(|δ|·|h|·R), J_H = V_H (출력 간선은 경로가 하나). ΔH = η_head·F(U_H, V_H)·U_H (호출한 쪽)."""
    H = np.asarray(H, np.float64)
    h = np.asarray(h, np.float64)
    y = np.asarray(y, np.int64)
    K = H.shape[0]
    z, p, logp = head_forward(H, h)
    delta = onehot(y, K) - p
    c = H[None, :, :] * h[:, None, :]
    ac = np.abs(c)
    S = ac.sum(axis=2)
    R = np.divide(ac, S[:, :, None], out=np.zeros_like(ac), where=(S > 0.0)[:, :, None])
    D_IT, M_IT = head_route(delta, H, R)
    U_H = (delta[:, :, None] * h[:, None, :] * R).mean(axis=0)
    V_H = (np.abs(delta)[:, :, None] * np.abs(h)[:, None, :] * R).mean(axis=0)
    F, C, pos = conflict_factor(U_H, V_H)
    for nm, a in (("D_IT", D_IT), ("M_IT", M_IT), ("U_H", U_H), ("V_H", V_H)):
        if not np.isfinite(a).all():
            raise NumericalError(f"출력층 {nm} 에 NaN/Inf 가 있다.")
    if (np.abs(D_IT) > M_IT * (1.0 + DM_RTOL["float64"]) + 1e-300).any():
        raise NumericalError("출력층에서 |D_IT| ≤ M_IT 가 깨졌다.")
    return {"z": z, "p": p, "logp": logp, "delta": delta, "S": S, "R": R, "D_IT": D_IT, "M_IT": M_IT,
            "U_H": U_H, "V_H": V_H, "F": F, "C": C, "V_pos": pos}


def apply_head(H: np.ndarray, dH: np.ndarray) -> tuple[np.ndarray, int]:
    """배치 순수정량을 더하되 약화로 부호를 넘으려는 H 는 0 에서 멈춘다. 0 인 H 는 0 으로 남는다. 반환: 새 H · 0 에서 멈춘 수."""
    prop = H + dH
    if not np.isfinite(prop).all():
        raise NumericalError("출력층 H 갱신 후보에 NaN/Inf 가 있다.")
    new = np.where(H > 0.0, np.maximum(prop, 0.0), np.where(H < 0.0, np.minimum(prop, 0.0), 0.0))
    stopped = int((((H > 0.0) & (prop < 0.0)) | ((H < 0.0) & (prop > 0.0))).sum())
    return new, stopped


def direction_counts(rule: dict[str, Any], H: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """이 배치에서 R > 0 이고 δ ≠ 0 인 (표본, 클래스, 입력) 항을 네 방향으로 센다."""
    y = np.asarray(y, np.int64)
    sel = (rule["R"] > 0.0) & (rule["delta"] != 0.0)[:, :, None]
    is_y = onehot(y, H.shape[0]).astype(bool)[:, :, None]
    pos = (H > 0.0)[None, :, :]
    return {"target_pos_strengthen": float((sel & is_y & pos).sum()), "target_neg_weaken": float((sel & is_y & ~pos).sum()),
            "wrong_neg_strengthen": float((sel & ~is_y & ~pos).sum()), "wrong_pos_weaken": float((sel & ~is_y & pos).sum()),
            "empty_rows": float((rule["S"] == 0.0).sum())}


def head_stats(rule: dict[str, Any], dH: np.ndarray, H_old: np.ndarray, H_new: np.ndarray, stopped: int) -> dict[str, float]:
    """출력층의 한 배치 통계 (합계 형태 — epoch 누적과 진단 배치가 같이 쓴다).
    출력 뉴런: D = δ, M = |δ| (경로 하나라 경로 충돌 0). IT/L3 로 보낸 D_IT·M_IT 의 경로 충돌. 출력 간선: V > 0 · 무신호 · 완전 충돌 ·
    F·K · |U|·|F·U| · ΣV·ΣJ (J_H = V_H)·Σ|U| · 바뀐 H · 0 에서 멈춘 H."""
    d, m = rule["D_IT"], rule["M_IT"]
    pos = m > 0.0
    ratio = np.divide(np.abs(d), m, out=np.zeros_like(m), where=pos)
    U, V, F = rule["U_H"], rule["V_H"], rule["F"]
    vp = rule["V_pos"]
    return {"it_n": float(d.size), "it_absD_sum": float(np.abs(d).sum()), "it_M_sum": float(m.sum()), "it_D_sum": float(d.sum()),
            "it_M_zero": float((~pos).sum()), "it_M_pos": float(pos.sum()), "it_pc_sum": float((1.0 - ratio)[pos].sum()),
            "it_full_conflict": float((pos & (d == 0.0)).sum()), "out_absD_sum": float(np.abs(rule["delta"]).sum()),
            "out_n": float(rule["delta"].size), "out_delta_zero": float((rule["delta"] == 0.0).sum()),
            "h_edges": float(U.size), "h_V_pos": float(vp.sum()), "h_no_signal": float((~vp).sum()), "h_full_conflict": float((vp & (U == 0.0)).sum()),
            "h_F_sum": float(F[vp].sum()), "h_U_abs_sum": float(np.abs(U).sum()), "h_FU_abs_sum": float(np.abs(F * U).sum()),
            "h_V_sum": float(V.sum()), "h_J_sum": float(V.sum()), "h_changed": float((H_new != H_old).sum()), "h_stopped": float(stopped),
            "h_dH_abs_sum": float(np.abs(dH).sum()), "h_dH_nonzero": float((dH != 0.0).sum()), "batches": 1.0}


def head_summary(a: dict[str, float]) -> dict[str, Any]:
    """head_stats 합계 → 비율·평균 (분모가 0 이면 미정 = None)."""
    def div(x: float, y: float) -> float | None:
        return x / y if y > 0 else None
    fm = div(a.get("h_F_sum", 0.0), a.get("h_V_pos", 0.0))
    vs, us = a.get("h_V_sum", 0.0), a.get("h_U_abs_sum", 0.0)
    on, oz = a.get("out_n", 0.0), a.get("out_delta_zero", 0.0)
    return {"out_D_mean_abs": div(a.get("out_absD_sum", 0.0), on), "out_M_mean": div(a.get("out_absD_sum", 0.0), on),
            "out_P_mean": div(0.5 * a.get("out_absD_sum", 0.0), on), "out_N_mean": div(0.5 * a.get("out_absD_sum", 0.0), on),
            "out_D_over_M": 1.0 if a.get("out_absD_sum", 0.0) > 0 else None, "out_M_zero_frac": div(oz, on),
            "out_path_conflict_mean": 0.0 if on - oz > 0 else None,
            "it_D_mean_abs": div(a.get("it_absD_sum", 0.0), a.get("it_n", 0.0)), "it_M_mean": div(a.get("it_M_sum", 0.0), a.get("it_n", 0.0)),
            "head_V_pos": int(a.get("h_V_pos", 0.0)), "head_dH_nonzero": int(a.get("h_dH_nonzero", 0.0)),
            "head_V_total": vs, "head_J_total": a.get("h_J_sum", 0.0), "head_U_abs_total": us,
            "it_D_over_M": div(a.get("it_absD_sum", 0.0), a.get("it_M_sum", 0.0)), "it_M_zero_frac": div(a.get("it_M_zero", 0.0), a.get("it_n", 0.0)),
            "it_path_conflict_mean": div(a.get("it_pc_sum", 0.0), a.get("it_M_pos", 0.0)), "it_full_conflict": int(a.get("it_full_conflict", 0.0)),
            "head_edges_per_batch": int(a.get("h_edges", 0.0) / max(1.0, a.get("batches", 1.0))),
            "head_V_pos_frac": div(a.get("h_V_pos", 0.0), a.get("h_edges", 0.0)), "head_no_signal": int(a.get("h_no_signal", 0.0)),
            "head_full_conflict": int(a.get("h_full_conflict", 0.0)), "head_F_mean": fm,
            "head_K_mean": (1.0 - fm) / float(CONFLICT_RULE["coef"]) if fm is not None else None,
            "head_U_mean_abs": div(us, a.get("h_edges", 0.0)), "head_FU_mean_abs": div(a.get("h_FU_abs_sum", 0.0), a.get("h_edges", 0.0)),
            "head_path_cancel_ratio": div(vs - a.get("h_J_sum", 0.0), vs), "head_sample_cancel_ratio": div(a.get("h_J_sum", 0.0) - us, vs),
            "head_total_cancel_ratio": (1.0 - us / vs) if vs > 0 else None, "head_changed": int(a.get("h_changed", 0.0)),
            "head_stopped": int(a.get("h_stopped", 0.0))}


def margins(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """정답 점수 − 가장 큰 오답 점수 (표본별)."""
    i = np.arange(len(y))
    zo = z.copy()
    zo[i, y] = -np.inf
    return z[i, y] - zo.max(axis=1)


class EvalAcc:
    def __init__(self, k: int = N_CLASSES) -> None:
        self.k = int(k)
        self.n = self.correct = 0
        self.ce = self.margin = self.h_sum = 0.0
        self.h_pos = self.h_cnt = 0
        self.conf = np.zeros((self.k, self.k), np.int64)

    def add(self, z: np.ndarray, logp: np.ndarray, y: np.ndarray, h: np.ndarray) -> None:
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

    def result(self) -> dict[str, Any]:
        n = max(1, self.n)
        return {"n": self.n, "accuracy": self.correct / n if self.n else None, "correct": self.correct, "ce": self.ce / n,
                "margin_mean": self.margin / n, "it_mean": self.h_sum / max(1, self.h_cnt), "it_active_frac": self.h_pos / max(1, self.h_cnt),
                "confusion": self.conf.tolist()}


def evaluate(model: FCModel, mm: Any, y: np.ndarray, B: int, stop: StopFlag | None = None, label: str = "") -> dict[str, Any]:
    """고정 상태 평가 (흔적 기록·갱신 없음). 표본마다 독립인 계산이므로 묶음 크기는 학습 배치와 달라도 된다."""
    acc = EvalAcc(model.H.shape[0])
    for a0 in range(0, len(y), B):
        if stop is not None and stop.requested:
            raise Interrupted(f"{label} 평가 도중 멈춤 (이 평가는 이어 갈 때 처음부터 다시 한다)")
        h_t, _ = model.forward(model._t(mm[a0:a0 + B]))
        h = model.to_np(h_t).astype(np.float64)
        z, _p, logp = head_forward(model.H, h)
        acc.add(z, logp, y[a0:a0 + B], h)
    return acc.result()


def epoch_permutation(seed: int, epoch: int, n: int) -> np.ndarray:
    """train 순서: default_rng([seed, 1010, epoch(1부터), 11]).permutation(n) (v12 이후·v19 와 같은 규칙)."""
    return np.random.default_rng([int(seed), 1010, int(epoch), 11]).permutation(int(n))


def better(acc: float | None, ce: float, best: dict[str, Any] | None) -> bool:
    """dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 epoch (나중 것은 엄격히 좋아야 한다)."""
    if acc is None:
        return False
    if best is None:
        return True
    return acc > best["dev_accuracy"] or (acc == best["dev_accuracy"] and ce < best["dev_ce"])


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
    """config.json (출처 확인) · frozen_stem.npz (q·threshold·W0·b0, layer_ranges = 이 실험의 층 크기) · split_ids.npz (src·idx·y; test 레이블은
    선택 뒤에) · v12 cache_manifest.json (분할·출처 확인). 예전 피질 구조는 다시 만들지 않는다 (이 실험의 구조 기록은 config.json 에 따로 쓴다)."""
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
    layers = build_layers()
    ranges = layer_ranges(layers)
    N = layers[-1].end
    st_arr, st_meta = load_npz(bdir / "frozen_stem.npz")
    st_meta = st_meta or {}
    ck("stem.format", st_meta.get("format") == V12_STEM_FORMAT and st_meta.get("version") == V12_VERSION, f"frozen_stem.npz 형식 {st_meta.get('format')!r}")
    ck("stem.seed", st_meta.get("seed") == seed, f"frozen_stem.npz seed {st_meta.get('seed')} / config {seed}")
    ck("stem.arrays", all(k in st_arr for k in ("q", "threshold", "W0", "b0")), f"frozen_stem.npz 배열 {sorted(st_arr)} (q·threshold·W0·b0 필요)")
    ck.stop_if_failed("frozen_stem.npz 검증")
    q, thr, W0, b0 = (st_arr[k] for k in ("q", "threshold", "W0", "b0"))
    ck("stem.N", st_meta.get("N") == N == EXPECTED["N"] and q.shape == (N,) and thr.shape == (N,),
       f"frozen_stem.npz N {st_meta.get('N')} · q {q.shape} · threshold {thr.shape} = 이 실험의 피질 뉴런 수 {N:,}")
    ck("stem.dtype", q.dtype == np.float32 and thr.dtype == np.float32 and W0.dtype == np.float64 and b0.dtype == np.float64,
       f"frozen_stem.npz q {q.dtype} · threshold {thr.dtype} · W0 {W0.dtype} · b0 {b0.dtype}")
    ck("stem.layer_ranges", _jn(st_meta.get("layer_ranges")) == _jn(ranges),
       "frozen_stem.npz layer_ranges = 이 실험의 12 층 크기 (q·θ 를 층별 구간으로 가져온다)",
       fail=f"frozen_stem.npz layer_ranges {st_meta.get('layer_ranges')} 가 이 실험의 층 크기 {ranges} 와 다르다")
    ck("stem.head_shape", W0.shape == HEAD_SHAPE and HEAD_SHAPE[1] == layers[-1].n_out and b0.shape == (N_CLASSES,),
       f"frozen_stem.npz W0 {W0.shape} · b0 {b0.shape} (기대 {HEAD_SHAPE} · (10,))")
    ck("stem.finite", all(np.isfinite(a).all() for a in (q, thr, W0, b0)), "frozen_stem.npz q·threshold·W0·b0 유한")
    ck.stop_if_failed("frozen_stem.npz 검증")
    ck("stem.W0_signs", True, f"W0 (초기 H): 양 {int((W0 > 0).sum())} · 음 {int((W0 < 0).sum())} · 0 {int((W0 == 0).sum())} (0 인 H 는 0 으로 남는다)",
       required=False)
    ck("stem.b0_zero", bool((b0 == 0).all()), f"b0 = 0 (이 실험은 편향 0 고정; 기록 b0 최대 |값| {float(np.abs(b0).max()):.3g})", required=False)
    v12k = [k for k, *_r in LAYER_TABLE if k.split("/")[0] in ("V1", "V2")]
    stem_rec = st_meta.get("stem") or {}
    ck("stem.v1v2_q_thr_sha", stem_rec.get("q_sha256") == sha256_array(*[q[ranges[k][0]:ranges[k][1]] for k in v12k])
       and stem_rec.get("thr_sha256") == sha256_array(*[thr[ranges[k][0]:ranges[k][1]] for k in v12k]),
       "frozen_stem.npz V1·V2 q·threshold 해시 (기록 = 배열)")
    sh = st_meta.get("struct_hash") or {}
    ck("stem.struct_hash_record", all(isinstance(sh.get(a), str) and len(sh.get(a)) == 64 for a in ("V1", "V2", "V4", "IT"))
       and (stem_rec.get("struct_hash") or {}).get("V1") == sh.get("V1") and (stem_rec.get("struct_hash") or {}).get("V2") == sh.get("V2"),
       "frozen_stem.npz 의 v12 구조 해시 기록 (LGN 캐시 출처 대조에만 쓴다; 이 실험은 그 구조를 만들지 않는다)")
    ck("stem.q_range", float(q.min()) >= 0.0, f"q ≥ 0 (최소 {float(q.min()):.4g}) · threshold 범위 {float(thr.min()):.4g} ~ {float(thr.max()):.4g}")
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
        ck(f"v12manifest.{s}.fields", key.get("split") == s and key.get("n") == len(split[s]["idx"]) and key.get("dim") == V12_V2L3_DIM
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
    return {"cfg": cfg, "model": model, "seed": seed, "layers": layers, "ranges": ranges, "stem_struct_hash": dict(sh), "N": N,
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
        ck(f"lgn.{split}.struct_hash", _jn(key.get("struct_hash")) == _jn({a: ctx["stem_struct_hash"].get(a) for a in ("V1", "V2")}),
           f"{tag} V1·V2 구조 해시 = frozen_stem.npz 기록 (같은 v12 baseline 에서 만든 캐시)")
        q, thr, rg = ctx["q"], ctx["thr"], ctx["ranges"]
        ks12 = {a: [k for k, *_r in LAYER_TABLE if k.startswith(a + "/")] for a in ("V1", "V2")}
        want = {a: sha256_array(*[q[rg[k][0]:rg[k][1]] for k in ks12[a]], *[thr[rg[k][0]:rg[k][1]] for k in ks12[a]]) for a in ("V1", "V2")}
        ck(f"lgn.{split}.stem_q_thr", _jn(key.get("stem_q_thr_sha256")) == want, f"{tag} V1·V2 q·threshold 해시 = frozen_stem.npz")
        ck(f"lgn.{split}.l6", _jn(key.get("l6")) == _jn(ctx["model"]["l6"]), f"{tag} L6 설정 = config.json")
        ck(f"lgn.{split}.dims", (key.get("dims") or {}).get("LGN") == LGN_DIM == ctx["layers"][0].n_in and key.get("dtype") == "float32",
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
# 학습 (한 조건). 한 배치: 순방향 한 번 (모든 층의 입력·활성·g 보관) → 갱신 전 H 로 출력층 분리 (D·M) → 층 역순·행 블록마다 두 채널
#   전달과 간선별 충돌 반영 r 갱신 → H 적용 → 누적 지표. 배치 도중 오류면 부분 갱신 모델을 저장하지 않는다 (메모리 부족이면 블록을 줄여
#   마지막 일관된 상태에서 다시). P·N (D·M) 은 한 배치 안에서만 쓰는 값이라 저장하지 않는다.
# ======================================================================
class _ReloadNeeded(Exception):
    """배치 도중 (r 을 바꾸기 시작한 뒤) 메모리가 부족했다 → 마지막 checkpoint 로 돌아가 같은 순서로 다시 한다."""


def where_text(st: dict[str, Any]) -> str:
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
        self.model: FCModel = run.model
        self.st: dict[str, Any] = {}
        self.meter = Meter(run.clock)

    # ---------------------------------------------------------------- 상태
    def _init_state(self) -> None:
        self.model.reset()
        self.st = {"format": STATE_FORMAT, "epoch": -1, "next_batch": 0, "acc": {}, "probe": None, "history": [], "best": None, "seq": 0,
                   "perm_sha256_by_epoch": {}, "perm_head_by_epoch": {}, "samples_seen": 0, "batches_done": 0,
                   "time": {"train_s": 0.0, "dev_s": 0.0, "save_s": 0.0, "ep_train_s": 0.0},
                   "H0_sha256": sha256_array(self.model.H0), "init_sha256": self.model.init_sha(), "events": []}

    def _load(self) -> None:
        p = self.run.dir / "last.npz"
        if not p.is_file():
            self._init_state()
            return
        t0 = time.perf_counter()
        meta = self.model.read_checkpoint(p)
        st = meta.get("state") or {}
        if st.get("format") != STATE_FORMAT or st.get("init_sha256") != self.model.init_sha() or st.get("H0_sha256") != sha256_array(self.model.H0):
            raise IntegrityError(f"{p}: 이 실행의 학습 상태가 아니다 (형식·초기화·초기 H 가 다르다).")
        st["params_sha256"] = meta["params_sha256"]
        self.st = st
        say(f"  저장된 상태를 읽었다 ({fmt_s(time.perf_counter() - t0)}): {where_text(st)} · 본 표본 {int(st.get('samples_seen', 0)):,}")

    def save(self, new_best: bool = False) -> None:
        """새 best 이면 best.npz 를 먼저, 그다음 last.npz (둘 다 전체 학습 상태) → history.json → state.json."""
        run, st = self.run, self.st
        with run.stop.critical():
            t0 = time.perf_counter()
            st["seq"] = int(st.get("seq", 0)) + 1
            st["utc"] = utc_now()
            if new_best:
                mb = self.model.write_checkpoint(run.dir / "best.npz", st)
                st["best"]["params_sha256"] = mb["params_sha256"]
            meta = self.model.write_checkpoint(run.dir / "last.npz", st)
            st["params_sha256"] = meta["params_sha256"]
            write_json(run.dir / "history.json", {"format": HISTORY_FORMAT, "seq": st["seq"], "history": st.get("history", [])})
            run.on_trainer_save(st, time.perf_counter() - t0)

    # ---------------------------------------------------------------- 메모리 부족 → 블록 줄이기
    def _shrink(self, where: str) -> None:
        m = self.model
        floor = max(L.n_in for L in m.layers)                           # 가장 넓은 층이 한 행씩 되는 크기
        old = int(m.block_elems)
        if old <= floor:
            raise V20Error(f"메모리가 부족하다 ({where}). 행 블록이 이미 한 행이다 — 다른 프로그램을 닫거나 여유가 더 큰 장치에서 실행한다 "
                           "(뉴런 수는 줄이지 않는다).")
        m.block_elems = max(floor, old // 2)
        free_cached(m.dev)
        ev = {"utc": utc_now(), "oom": where, "block_elems_from": old, "block_elems_to": int(m.block_elems)}
        self.st.setdefault("events", []).append(ev)
        self.run.event("oom", f"{where}: 블록 원소 {old:,} → {int(m.block_elems):,}")
        say(f"    [메모리 부족] {where} → 행 블록을 줄인다 (원소 {old:,} → {int(m.block_elems):,})")

    # ---------------------------------------------------------------- 한 배치
    def _batch(self, x_np: np.ndarray, y: np.ndarray, probe: bool, next_pos: int, where: tuple[int, int] = (0, 0)) -> dict[str, Any] | None:
        """한 배치: 순방향 (보관) → 갱신 전 H 로 출력층 분리 (D_IT·M_IT) 와 간선 요청 (U_H·V_H) → 층 역순 두 채널 전달·간선 수정 → H 적용."""
        model, run = self.model, self.run
        n = len(y)
        x0 = model._t(x_np)
        h_t, rec = model.forward(x0, record=True)                          # r 을 바꾸지 않는다
        h = model.to_np(h_t).astype(np.float64)
        rule = dual_head_rule(model.H, h, y)                               # 갱신 전 H
        dH = self.eta_h * rule["F"] * rule["U_H"]                          # 간선마다 배치 집계 뒤 F 한 번
        Hn, stopped = apply_head(model.H, dH)
        D_t, M_t = model._t(rule["D_IT"]), model._t(rule["M_IT"])
        pr: dict[str, Any] | None = {} if probe else None
        with run.stop.critical():                                          # 여기서부터 모델을 바꾼다 (배치를 끝까지 적용)
            model.backward_update(rec, D_t, M_t, self.eta_e, n, probe=pr)
            H_old = model.H
            model.H = Hn
            hs = head_stats(rule, dH, H_old, Hn, stopped)
            self._accumulate(rule, y, dH, H_old, hs)
            if pr is not None:
                pr = {"epoch": int(where[0]), "batch": int(where[1]), "batch_n": n, "layers": pr, "head": head_summary(hs),
                      "note_ko": "이 epoch 의 첫 실제 학습 배치 한 개에서 모은 진단 (epoch 전체 통계가 아니다)"}
                self.st["probe"] = pr
            self.st["next_batch"] = int(next_pos)                          # 모델·H·누적 지표·위치를 한 경계에서 함께 바꾼다
            self.st["samples_seen"] = int(self.st.get("samples_seen", 0)) + n
            self.st["batches_done"] = int(self.st.get("batches_done", 0)) + 1
            model.dirty = False
        return pr

    def _accumulate(self, rule: dict[str, Any], y: np.ndarray, dH: np.ndarray, H_old: np.ndarray, hs: dict[str, float]) -> None:
        """epoch 전체 (모든 학습 배치) 누적: 갱신 전 예측 정확도·CE, 출력층 네 방향 (갱신 전 H 의 부호), 출력층·IT/L3 의 두 좌표 통계."""
        a = self.st.setdefault("acc", {})
        n = len(y)
        i = np.arange(n)
        add = direction_counts(rule, H_old, y)
        add.update(hs)
        add.update(n=float(n), correct=float((rule["z"].argmax(axis=1) == y).sum()), ce_sum=float((-rule["logp"][i, y]).sum()), batches=1.0,
                   dH_fro_sum=float(np.linalg.norm(dH)))
        for k, v in add.items():
            a[k] = float(a.get(k, 0.0)) + v

    # ---------------------------------------------------------------- epoch 기록
    def _row(self, e: int, dev: dict[str, Any], train_s: float, dev_s: float) -> dict[str, Any]:
        a = self.st.get("acc") or {}
        n, nb = int(a.get("n", 0)), int(a.get("batches", 0))
        row: dict[str, Any] = {"epoch": e, "train_n": n, "train_accuracy": (a["correct"] / n) if n else None, "train_ce": (a["ce_sum"] / n) if n else None,
                               "dev_accuracy": dev["accuracy"], "dev_ce": dev["ce"], "dev_margin_mean": dev["margin_mean"], "dev_it_mean": dev["it_mean"],
                               "dev_it_active_frac": dev["it_active_frac"]}
        row.update(self.model.H_stats())
        row.update(H_stopped_at_zero=int(a.get("h_stopped", 0)), H_changed_total=int(a.get("h_changed", 0)),
                   dH_fro_mean=(a["dH_fro_sum"] / nb) if nb else None,
                   target_pos_strengthen=int(a.get("target_pos_strengthen", 0)), target_neg_weaken=int(a.get("target_neg_weaken", 0)),
                   wrong_neg_strengthen=int(a.get("wrong_neg_strengthen", 0)), wrong_pos_weaken=int(a.get("wrong_pos_weaken", 0)),
                   empty_rows=int(a.get("empty_rows", 0)))
        if nb:
            row.update({f"train_{k}": v for k, v in head_summary(a).items()})
        mem = mem_record(self.model.dev)
        row.update(train_s=round(train_s, 3), dev_s=round(dev_s, 3), samples_per_s=(n / train_s) if (n and train_s > 0) else None,
                   batch_s_mean=(train_s / nb) if (nb and train_s > 0) else None, utc=utc_now(), dev_confusion=dev["confusion"],
                   probe=self.st.get("probe"), r_summary=self.model.r_summary(), block_elems=int(self.model.block_elems),
                   cuda_peak_allocated_bytes=mem.get("cuda_peak_allocated_bytes") if isinstance(mem.get("cuda_peak_allocated_bytes"), int) else None,
                   cpu_peak_rss_bytes=mem.get("cpu_peak_rss_bytes") if isinstance(mem.get("cpu_peak_rss_bytes"), int) else None)
        return row

    def _dev(self, mm: Any, y: np.ndarray, e: int) -> tuple[dict[str, Any], float]:
        sync(self.model.dev)
        lap = self.meter.lap()
        if e > 0:
            self.st["time"]["ep_train_s"] = float(self.st["time"].get("ep_train_s", 0.0)) + lap
        while True:
            try:
                res = evaluate(self.model, mm, y, int(self.run.S["eval_batch"]), self.run.stop, f"epoch {e} dev")
                break
            except Exception as exc:                                       # noqa: BLE001
                if not is_oom(exc):
                    raise
                self._shrink(f"epoch {e} dev 평가")
                self.run.S["eval_batch"] = max(1, int(self.run.S["eval_batch"]) // 2)
        sync(self.model.dev)
        return res, self.meter.lap()

    # ---------------------------------------------------------------- 실행
    def execute(self) -> dict[str, Any]:
        self._load()
        while True:
            try:
                return self._run()
            except _ReloadNeeded as exc:
                say(f"    [되돌리기] {exc} — 부분 갱신된 모델은 버리고 마지막 checkpoint 에서 같은 순서로 다시 한다.")
                self.model.dirty = True
                self._load()

    def _run(self) -> dict[str, Any]:
        run, model = self.run, self.model
        st = self.st
        mm_tr, y_tr = run.data("train")
        mm_dv, y_dv = run.data("dev")
        n = len(y_tr)
        nb = int(math.ceil(n / self.B))
        if st.get("batches_per_epoch") not in (None, nb):
            raise IntegrityError(f"저장 상태의 epoch 당 배치 수 ({st.get('batches_per_epoch')}) 가 지금 ({nb}) 과 다르다.")
        st["batches_per_epoch"] = nb
        self.meter = Meter(run.clock)
        say(f"\n[학습] {self.E} epoch × {nb:,} 배치 (배치 {self.B}, 마지막 배치 {n - (nb - 1) * self.B}) · 피질 배율 "
            f"{sum(L.edges for L in model.layers):,} + H {model.H.size:,} · η_head {self.eta_h} · η_edge {self.eta_e} · 장치 {model.dev} · "
            f"행 블록 원소 {int(model.block_elems):,}" + ("" if int(st["epoch"]) < 0 else f" — {where_text(st)} 에서 이어 간다"))
        if int(st["epoch"]) < 0:
            dev, dev_s = self._dev(mm_dv, y_dv, 0)
            row = self._row(0, dev, 0.0, dev_s)
            row.update(new_best=False, best_epoch=None)
            st["history"].append(row)
            st["time"]["dev_s"] = float(st["time"]["dev_s"]) + dev_s
            st["epoch"], st["next_batch"], st["acc"], st["probe"] = 0, 0, {}, None
            self.save()                                                    # 첫 학습 배치 전: 초기 모델 + 다음 표본 위치
            self.meter.lap()
            run.write_tables(st["history"])
            say(f"  [epoch 0/{self.E}] (학습 전 기준, 선택 후보 아님) dev {fmt_pct(row['dev_accuracy'])} · CE {row['dev_ce']:.4f} · "
                f"마진 {row['dev_margin_mean']:.4g} · IT 평균 {row['dev_it_mean']:.4g} (활성 {fmt_pct(row['dev_it_active_frac'])}) · dev {fmt_s(dev_s)}")
        save_every = float(run.S["save"]["min_seconds"])
        prog_every = float(run.S["progress"]["min_seconds"])
        t_save = t_prog = run.clock()
        b_sess, t_batches, eta_shown = 0, 0.0, False
        while int(st["epoch"]) < self.E:
            e = int(st["epoch"]) + 1
            perm = epoch_permutation(run.seed, e, n)
            psha = sha256_array(perm)
            old = st.setdefault("perm_sha256_by_epoch", {}).get(str(e))
            if old is not None and old != psha:
                raise IntegrityError(f"epoch {e} 의 train 순서가 저장 기록과 다르다 (seed·표본 수 확인).")
            st["perm_sha256_by_epoch"][str(e)] = psha
            st.setdefault("perm_head_by_epoch", {})[str(e)] = [int(v) for v in perm[:8]]
            bi = int(st["next_batch"])
            while bi < nb:
                t_b0 = run.clock()
                idx = perm[bi * self.B:(bi + 1) * self.B]
                y = np.asarray(y_tr[idx], np.int64)
                try:
                    self._batch(np.asarray(mm_tr[idx], np.float32), y, probe=(bi == 0), next_pos=bi + 1, where=(e, bi + 1))
                except NumericalError as exc:
                    st.setdefault("events", []).append({"utc": utc_now(), "numerical_error": str(exc), "epoch": e, "batch": bi + 1})
                    if not model.dirty:
                        st["time"]["ep_train_s"] = float(st["time"].get("ep_train_s", 0.0)) + self.meter.lap()
                        self.save()                                        # 이 배치는 아직 아무것도 바꾸지 않았다 → 직전 일관된 상태
                        raise NumericalError(f"epoch {e} 배치 {bi + 1}: {exc} — 직전 일관된 상태를 저장하고 멈춘다.") from None
                    run.event("error", f"epoch {e} 배치 {bi + 1} 도중 수치 오류 (부분 갱신 모델은 저장하지 않음): {exc}")
                    raise NumericalError(f"epoch {e} 배치 {bi + 1} 도중: {exc} — 부분 갱신된 모델은 저장하지 않는다. "
                                         "다시 실행하면 마지막 checkpoint 부터 같은 순서로 이어 간다.") from None
                except Exception as exc:                                   # noqa: BLE001
                    if not is_oom(exc):
                        if model.dirty:
                            run.event("error", f"epoch {e} 배치 {bi + 1} 도중 {type(exc).__name__} (부분 갱신 모델은 저장하지 않음): {exc}")
                        raise
                    if model.dirty:
                        self._shrink(f"epoch {e} 배치 {bi + 1} 의 역방향 갱신 도중")
                        raise _ReloadNeeded(f"epoch {e} 배치 {bi + 1} 의 역방향 갱신 도중 메모리 부족") from None
                    self._shrink(f"epoch {e} 배치 {bi + 1} 의 순방향")
                    continue                                               # 아무것도 바꾸지 않았다 → 같은 배치를 작은 블록으로 다시
                bi += 1
                b_sess += 1
                if not eta_shown and b_sess == 5:
                    sync(model.dev)
                t_batches += run.clock() - t_b0
                if not eta_shown and b_sess == 5:
                    per = t_batches / b_sess
                    left = (self.E - e) * nb + (nb - bi)
                    mem = mem_record(model.dev)
                    say(f"    처음 {b_sess} 배치 측정: {per:.3f} 초/배치 · {self.B / per:.1f} 표본/초 → 남은 학습 배치 약 {fmt_s(per * left)} "
                        f"(dev 평가·저장 제외, 이 실행의 측정값)" + (f" · CUDA 최고 {fmt_bytes(mem['cuda_peak_allocated_bytes'])}"
                                                                      if isinstance(mem.get("cuda_peak_allocated_bytes"), int) else
                                                                      (f" · RSS 최고 {fmt_bytes(mem['cpu_peak_rss_bytes'])}"
                                                                       if isinstance(mem.get("cpu_peak_rss_bytes"), int) else "")))
                    eta_shown = True
                now = run.clock()
                if (bi < nb and now - t_save >= save_every) or run.stop.requested:
                    sync(model.dev)
                    st["time"]["ep_train_s"] = float(st["time"].get("ep_train_s", 0.0)) + self.meter.lap()
                    self.save()
                    st["time"]["save_s"] = float(st["time"].get("save_s", 0.0)) + self.meter.lap()
                    t_save = run.clock()
                if run.stop.requested:
                    raise Interrupted(f"epoch {e} 배치 {bi}/{nb} 에서 멈춤 (이 배치까지 적용하고 저장했다)")
                if bi < nb and now - t_prog >= prog_every:
                    a = st["acc"]
                    per = t_batches / max(1, b_sess)
                    done_b = (e - 1) * nb + bi
                    say(f"    epoch {e}/{self.E} 배치 {bi:,}/{nb:,} (전체 {100.0 * done_b / (self.E * nb):.1f}%) · train (갱신 전 예측) 정확도 "
                        f"{fmt_pct(a['correct'] / max(1.0, a['n']))} · CE {a['ce_sum'] / max(1.0, a['n']):.4f} · {per:.3f} 초/배치 · "
                        f"남은 학습 약 {fmt_s(per * ((self.E - e) * nb + nb - bi))}")
                    t_prog = now
            sync(model.dev)
            try:
                dev, dev_s = self._dev(mm_dv, y_dv, e)
            except Interrupted:
                self.save()
                raise
            train_s = float(st["time"]["ep_train_s"])
            row = self._row(e, dev, train_s, dev_s)
            new_best = better(dev["accuracy"], dev["ce"], st.get("best"))
            if new_best:
                st["best"] = {"epoch": e, "dev_accuracy": dev["accuracy"], "dev_ce": dev["ce"], "params_sha256": None, "utc": utc_now()}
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
            pr = row.get("probe") or {}
            lay = pr.get("layers") or {}
            l4, it = lay.get(model.layers[0].key) or {}, lay.get(model.layers[-1].key) or {}
            say(f"  [epoch {e}/{self.E}] train (갱신 전) {fmt_pct(row['train_accuracy'])} · CE {row['train_ce']:.4f} | dev {fmt_pct(row['dev_accuracy'])} · "
                f"CE {row['dev_ce']:.4f} · 마진 {row['dev_margin_mean']:.4g} · IT 평균 {row['dev_it_mean']:.4g} | ‖H‖ {row['H_l2']:.4g} · "
                f"0 에서 멈춘 H {row['H_stopped_at_zero']} | 진단 배치 {pr.get('batch')} ({pr.get('batch_n')} 표본): "
                f"Σ|D|/ΣM {model.layers[-1].key} {fmt_g(it.get('D_over_M'))} · {model.layers[0].key} {fmt_g(l4.get('D_over_M'))} · "
                f"{model.layers[0].key} F 평균 {fmt_g(l4.get('F_mean'))} · Δr≠0 {int(l4.get('dr_candidates_nonzero', 0)):,} · 실제 w 변경 "
                f"{int(l4.get('w_changed', 0)):,} | best epoch {row['best_epoch']}{' (새 최선)' if new_best else ''} | 학습 {fmt_s(train_s)} "
                f"({row['samples_per_s'] or 0:.2f} 표본/초) · dev {fmt_s(dev_s)}")
            if run.stop.requested and e < self.E:
                raise Interrupted(f"epoch {e} 평가·저장 뒤 멈춤")
        st["memory"] = mem_record(model.dev)
        return st


# ======================================================================
# 실행 폴더 (runs_v20/run_…): config.json (만들 때 한 번) · state.json (진행) · last/best.npz · 기록 · selection · test · 요약
# ======================================================================
EPOCH_COLS = ["epoch", "train_n", "train_accuracy", "train_ce", "dev_accuracy", "dev_ce", "dev_margin_mean", "dev_it_mean", "dev_it_active_frac",
              "H_l2", "H_abs_mean", "H_zero", "H_pos", "H_neg", "H_rel_change", "H_stopped_at_zero", "H_changed_total", "dH_fro_mean",
              "target_pos_strengthen", "target_neg_weaken", "wrong_neg_strengthen", "wrong_pos_weaken", "empty_rows",
              "train_it_D_mean_abs", "train_it_M_mean", "train_it_D_over_M", "train_it_M_zero_frac", "train_it_path_conflict_mean",
              "train_it_full_conflict", "train_head_V_pos_frac", "train_head_no_signal", "train_head_full_conflict", "train_head_F_mean",
              "train_head_K_mean", "train_head_U_mean_abs", "train_head_FU_mean_abs", "train_head_sample_cancel_ratio",
              "probe_epoch", "probe_batch", "probe_batch_n",
              "new_best", "best_epoch", "train_s", "dev_s", "samples_per_s", "batch_s_mean", "block_elems", "cuda_peak_allocated_bytes",
              "cpu_peak_rss_bytes", "utc"]
# 층별 (각 epoch 첫 학습 배치의 진단 + epoch 끝 누적). layer = OUT 은 출력층 (출력 뉴런의 δ · H 간선)
PROBE_COLS = ["neurons", "edges", "D_mean_abs", "M_mean", "P_mean", "N_mean", "D_over_M", "M_zero_frac", "path_conflict_mean",
              "full_conflict_neurons", "D_pos_frac", "D_neg_frac", "LD_mean_abs", "LM_mean", "LM_zero_frac", "dm_ratio_excess_max",
              "V_pos", "no_signal", "full_conflict_edges", "K_mean", "F_mean", "U_mean_abs", "FU_mean_abs",
              "dr_candidates_nonzero", "dr_candidate_mean_abs", "dr_candidate_max_abs", "r_changed", "w_changed", "r_clipped",
              "V_total", "J_total", "U_abs_total", "path_cancel_ratio", "sample_cancel_ratio", "total_cancel_ratio"]
SUMMARY_COLS = ["r_mean", "r_mean_abs", "r_max_abs", "r_nonzero_frac", "w_changed_frac", "w_rel_change_mean", "w_abs_change_mean",
                "w_norm_ratio", "at_gamma_min", "at_gamma_max", "H_zero"]
LAYER_COLS = ["epoch", "layer", "probe_batch", "probe_batch_n"] + PROBE_COLS + SUMMARY_COLS


def head_probe_row(hd: dict[str, Any], H_zero: Any = None, shape: Sequence[int] = HEAD_SHAPE) -> dict[str, Any]:
    """출력층 (OUT) 의 층별 행: 출력 뉴런은 D = δ, M = |δ| (경로 하나 → 경로 충돌 0), 간선은 H (J_H = V_H)."""
    return {"neurons": int(shape[0]), "edges": int(shape[0]) * int(shape[1]), "D_mean_abs": hd.get("out_D_mean_abs"), "M_mean": hd.get("out_M_mean"),
            "P_mean": hd.get("out_P_mean"), "N_mean": hd.get("out_N_mean"),
            "D_over_M": hd.get("out_D_over_M"), "M_zero_frac": hd.get("out_M_zero_frac"), "path_conflict_mean": hd.get("out_path_conflict_mean"),
            "full_conflict_neurons": 0, "V_pos": hd.get("head_V_pos"), "no_signal": hd.get("head_no_signal"),
            "full_conflict_edges": hd.get("head_full_conflict"), "K_mean": hd.get("head_K_mean"), "F_mean": hd.get("head_F_mean"),
            "U_mean_abs": hd.get("head_U_mean_abs"), "FU_mean_abs": hd.get("head_FU_mean_abs"), "dr_candidates_nonzero": hd.get("head_dH_nonzero"),
            "r_changed": hd.get("head_changed"), "w_changed": hd.get("head_changed"), "V_total": hd.get("head_V_total"),
            "J_total": hd.get("head_J_total"), "U_abs_total": hd.get("head_U_abs_total"), "path_cancel_ratio": hd.get("head_path_cancel_ratio"),
            "sample_cancel_ratio": hd.get("head_sample_cancel_ratio"), "total_cancel_ratio": hd.get("head_total_cancel_ratio"), "H_zero": H_zero}


def settings_core(S: dict[str, Any]) -> dict[str, Any]:
    """이어하기 일치에 쓰는 설정 (epoch 예산·저장·진행 표시 간격 제외). eval_batch 는 결과 반올림에 닿을 수 있어 넣는다."""
    return {k: S[k] for k in ("seed", "batch_size", "eta_head", "eta_edge", "r_min", "r_max", "eval_batch")}


def run_identity(S: dict[str, Any], bfiles: dict[str, Any], lgn_ident: dict[str, Any], backend: dict[str, Any]) -> dict[str, Any]:
    return {"program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "numeric_impl": NUMERIC_IMPL, "settings": _jn(settings_core(S)),
            "structure": [list(t) for t in LAYER_TABLE] + [["OUT", LAYER_TABLE[-1][0], HEAD_SHAPE[1], HEAD_SHAPE[0]]],
            "init": {"seed": int(S["seed"]), "sign_stream_tag": SIGN_STREAM_TAG},
            "rules": {"algorithm": ALGORITHM_ID, "l6": L6_RULE, "correction": CORRECTION_RULE, "conflict": CONFLICT_RULE, "dm_rtol": DM_RTOL},
            "baseline_files": _jn(bfiles), "lgn": _jn(lgn_ident), "backend": _jn(backend)}


def default_out_root() -> Path:
    try:
        return Path(__file__).resolve().parent / "runs_v20"
    except NameError:
        return Path.cwd() / "runs_v20"


def unique_run_dir(out_root: Path) -> Path:
    base = Path(out_root) / f"run_{local_stamp()}"
    p, k = base, 2
    while p.exists():
        p, k = Path(f"{base}_{k}"), k + 1
    return p


class Run:
    def __init__(self, run_dir: Path, cfg: dict[str, Any], state: dict[str, Any], *, model: FCModel,
                 ctx: dict[str, Any] | None = None, lgn: LgnCache | None = None, data: dict[str, tuple[Any, np.ndarray]] | None = None,
                 clock: Callable[[], float] | None = None):
        self.dir = Path(run_dir)
        self.cfg, self.state = cfg, state
        self.S = json.loads(dumps(cfg["settings"], indent=None))
        self.seed = int(self.S["seed"])
        self.model = model
        self.ctx, self.lgn, self._data = ctx, lgn, data
        self.clock = clock or time.perf_counter
        self.stop = _NULL_STOP
        self._test_y: np.ndarray | None = None
        self._sess = {"start_utc": utc_now(), "start": self.clock()}
        self.state.setdefault("sessions", []).append({"start_utc": self._sess["start_utc"], "last_utc": self._sess["start_utc"], "active_s": 0.0,
                                                       "block_plan": model.block_plan()})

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
        s["block_plan"] = self.model.block_plan()
        write_json(self.dir / "state.json", self.state)

    def on_trainer_save(self, st: dict[str, Any], save_s: float) -> None:
        self.state["progress"] = {"epoch": int(st["epoch"]), "next_batch": int(st["next_batch"]), "epochs": int(self.S["epochs"]),
                                  "batches_per_epoch": st.get("batches_per_epoch"), "samples_seen": int(st.get("samples_seen", 0)),
                                  "seq": int(st["seq"]), "params_sha256": st.get("params_sha256"), "last_save_s": round(save_s, 2)}
        self.state["best"] = st.get("best")
        self.state["train_time"] = dict(st.get("time") or {})
        ck = self.state.setdefault("checkpoint_time", {"saves": 0, "seconds": 0.0})
        ck["saves"] = int(ck.get("saves", 0)) + 1
        ck["seconds"] = round(float(ck.get("seconds", 0.0)) + float(save_s), 3)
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
            r.update(probe_epoch=pr.get("epoch"), probe_batch=pr.get("batch"), probe_batch_n=pr.get("batch_n"))
            rows.append(r)
            base = {"epoch": h["epoch"], "probe_batch": pr.get("batch"), "probe_batch_n": pr.get("batch_n")}
            orow = head_probe_row(pr.get("head") or {}, h.get("H_zero"), self.model.H.shape)
            lrows.append({**base, "layer": "OUT", **{c: orow.get(c) for c in PROBE_COLS + SUMMARY_COLS}})
            for L in reversed(self.model.layers):
                lp = (pr.get("layers") or {}).get(L.key) or {}
                rs = (h.get("r_summary") or {}).get(L.key) or {}
                lrows.append({**base, "layer": L.key, **{c: lp.get(c) for c in PROBE_COLS}, "neurons": L.n_out, "edges": L.edges,
                              **{c: rs.get(c) for c in SUMMARY_COLS}})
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
        if best is None or best["epoch"] != b.get("epoch") or not b.get("params_sha256"):
            raise IntegrityError(f"dev 기록으로 다시 고른 epoch ({best and best['epoch']}) 이 학습 중 기록 ({b.get('epoch')}) 과 다르다.")
        meta = read_checkpoint_meta(self.dir / "best.npz")
        if meta.get("format") != CKPT_FORMAT or meta.get("params_sha256") != b["params_sha256"] or int((meta.get("state") or {}).get("epoch", -1)) != b["epoch"]:
            raise IntegrityError("best.npz 가 선택 기록과 맞지 않는다 (손상되었거나 다른 실행의 파일).")
        e0 = next((h for h in st["history"] if int(h["epoch"]) == 0), None)
        sel = {"format": SELECTION_FORMAT, "utc": utc_now(), "rule_ko": "dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 epoch (epoch 1~E)",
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
            if tr.get("format") == TEST_FORMAT and tr.get("params_sha256") == sel["params_sha256"]:
                say(f"  저장된 test 결과를 쓴다 (다시 평가하지 않는다): {out}")
                self.state["phase"] = "summary"
                self.save_state()
                return
            raise IntegrityError(f"{out} 가 선택 기록과 맞지 않는다 — 덮어쓰지 않고 멈춘다.")
        say("\n[test] 선택한 상태로 test 1 회 (본문·레이블 확인 → best.npz 읽기 → 평가) …")
        if self._data is None:
            info = self.lgn.unlock_test(self.ctx)
            self._test_y = info["y"]
            tinfo: dict[str, Any] = {"lgn_test": info["verified"]}
        else:
            tinfo = {"lgn_test": "합성"}
        meta = self.model.read_checkpoint(self.dir / "best.npz")
        if meta.get("params_sha256") != sel["params_sha256"]:
            raise IntegrityError("best.npz 를 올린 상태의 해시가 selection.json 과 다르다.")
        mm, y = self.data("test")
        t0 = self.clock()
        while True:
            try:
                res = evaluate(self.model, mm, y, int(self.S["eval_batch"]), self.stop, "test")
                break
            except Exception as exc:                                       # noqa: BLE001
                if not is_oom(exc) or int(self.S["eval_batch"]) <= 1:
                    raise
                self.S["eval_batch"] = max(1, int(self.S["eval_batch"]) // 2)
                self.model.block_elems = max(max(L.n_in for L in self.model.layers), int(self.model.block_elems) // 2)
                free_cached(self.model.dev)
                self.event("oom", f"test 평가: 묶음 {self.S['eval_batch']} · 블록 원소 {self.model.block_elems:,} 로 다시")
        sync(self.model.dev)
        test_s = self.clock() - t0
        tr = {"format": TEST_FORMAT, "utc": utc_now(), "best_epoch": sel["best_epoch"], "params_sha256": sel["params_sha256"],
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
    dev_ = cfg.get("device") or {}
    layers = run.model.layers
    g = fmt_g
    L: list[str] = []
    L.append(f"{PROGRAM} {VERSION} — 전 구간 양수·음수 분리 TRACE 와 충돌에 따른 가중치 수정 (한 모델 · 한 조건 · 한 seed)")
    L.append(f"실행 폴더: {run.dir}")
    L.append(f"만든 때: {cfg.get('created_utc')} · 소스 SHA256 {str(cfg.get('program_sha256', ''))[:16]}… · 알고리즘 {cfg.get('algorithm', ALGORITHM_ID)} · "
             f"장치 {dev_.get('device_type')}" + (f" ({dev_.get('cuda_device')})" if dev_.get("cuda_device") else ""))
    inp = cfg.get("inputs") or {}
    L.append(f"입력: 초기값·분할 {(inp.get('baseline') or {}).get('dir')} · LGN 캐시 {(inp.get('lgn') or {}).get('dir')}")
    S = cfg["settings"]
    stc = cfg.get("structure") or {}
    L.append(f"설정: seed {S['seed']} · batch {S['batch_size']} · epoch {S['epochs']} · η_head {S['eta_head']} · η_edge {S['eta_edge']} · "
             f"γ ∈ [{1 + S['r_min']:.2f}, {1 + S['r_max']:.0f}] · 충돌 계수 {CONFLICT_RULE['coef']} (F = 1 − 0.5·K, 간선마다 배치 집계 뒤 한 번) · "
             f"피질 배율 {stc.get('cortex_gains', 0):,} + H {stc.get('head_weights', 0):,}")
    L.append("해석 주의: F 는 이번 실험에서 정한 가설 하나이고 대조 조건은 실행하지 않았다. 두 신호 분리만으로 정확도가 좋아졌다고 해석하지 않는다. "
             "P·N 의 계산 좌표는 D = P − N · M = P + N 이다 (표의 P·N 은 표시용 (M ± D)/2).")
    L.append("")
    L.append("[epoch 별 지표] train 은 실제 학습 배치의 갱신 전 예측 누적, dev 는 epoch 끝 상태 (마진 = 정답 점수 − 가장 강한 오답 점수)")
    rows = []
    for h in hist:
        rows.append([h["epoch"], _cell(h.get("train_accuracy"), "pct"), _cell(h.get("train_ce")), _cell(h.get("dev_accuracy"), "pct"), _cell(h.get("dev_ce")),
                     _cell(h.get("dev_margin_mean")), _cell(h.get("dev_it_mean")), _cell(h.get("H_l2")), _cell(h.get("H_zero"), "i"),
                     _cell(h.get("samples_per_s")), "*" if h.get("new_best") else ""])
    L += _table(["epoch", "train 정확도", "train CE", "dev 정확도", "dev CE", "dev 마진", "dev IT 평균", "‖H‖", "H=0", "표본/초", "best"], rows)
    L.append("")
    L.append("[출력층 — epoch 전체 (모든 학습 배치)] 네 방향 항 수 (R > 0 · δ ≠ 0) · H 가 바뀐 (간선·배치) 수 · 0 에서 멈춘 수 · 출력 간선 F 평균 · "
             "표본 간 상쇄 비율 · IT/L3 로 보낸 Σ|D|/ΣM · IT/L3 경로 충돌 평균")
    rows = [[h["epoch"], _cell(h.get("target_pos_strengthen"), "i"), _cell(h.get("target_neg_weaken"), "i"), _cell(h.get("wrong_neg_strengthen"), "i"),
             _cell(h.get("wrong_pos_weaken"), "i"), _cell(h.get("H_changed_total"), "i"), _cell(h.get("H_stopped_at_zero"), "i"),
             g(h.get("train_head_F_mean")), g(h.get("train_head_sample_cancel_ratio")), g(h.get("train_it_D_over_M")),
             g(h.get("train_it_path_conflict_mean"))] for h in hist if int(h["epoch"]) >= 1]
    L += _table(["epoch", "정답·양수 강화", "정답·음수 약화", "오답·음수 강화", "오답·양수 약화", "H 바뀜", "0 에서 멈춤", "F 평균", "표본 간 상쇄",
                 "IT Σ|D|/ΣM", "IT 경로 충돌"], rows)
    L.append("")
    last = next((h for h in reversed(hist) if h.get("probe")), None)
    if last:
        pr = last["probe"]
        lay = pr.get("layers") or {}
        hd = pr.get("head") or {}
        orow = head_probe_row(hd, last.get("H_zero"), run.model.H.shape)
        L.append(f"[진단 배치] epoch {pr.get('epoch')} 의 학습 배치 {pr.get('batch')} ({pr.get('batch_n')} 표본) — 이 배치 하나의 값이며 epoch 전체 통계가 아니다. "
                 "층 순서 = 전달 순서 (출력 → V1/L4)")
        L.append(" (가) 표본·뉴런 경로 충돌 = M > 0 에서 1 − |D|/M (그 층에 도착한 D·M; OUT 은 출력 뉴런의 δ). M = 0 은 무신호, M > 0 이고 D = 0 은 완전 충돌")
        rows = [["OUT", g(orow.get("D_mean_abs")), g(orow.get("M_mean")), g(orow.get("P_mean")), g(orow.get("N_mean")), g(orow.get("D_over_M")),
                 _cell(orow.get("M_zero_frac"), "pct"),
                 g(orow.get("path_conflict_mean")), "0"]]
        for Lr in reversed(layers):
            lp = lay.get(Lr.key) or {}
            rows.append([Lr.key, g(lp.get("D_mean_abs")), g(lp.get("M_mean")), g(lp.get("P_mean")), g(lp.get("N_mean")), g(lp.get("D_over_M")),
                         _cell(lp.get("M_zero_frac"), "pct"), g(lp.get("path_conflict_mean")), _cell(lp.get("full_conflict_neurons"), "i")])
        L += _table(["층", "평균 |D|", "평균 M", "평균 P", "평균 N", "Σ|D|/ΣM", "M=0", "경로 충돌 평균", "완전 충돌 뉴런"], rows)
        L.append(" (나) 간선 충돌과 수정: V > 0 · 무신호 (V = 0) · 완전 충돌 (V > 0, U = 0) · 평균 K·F (V > 0 간선) · 평균 |U| (F 전) · 평균 |F·U| (F 후, 전체 간선) ·")
        L.append("     Δr 후보 ≠ 0 · r 이 바뀐 수 · 실제 유효 w 가 바뀐 수 (float32 의 (1 + r)·|w0| 가 배치 전후에 다름). OUT 은 H (Δr 후보 = ΔH ≠ 0, 바뀜 = H 변경)")
        rows = [["OUT", _cell(orow.get("edges"), "i"), _cell(orow.get("V_pos"), "i"), _cell(orow.get("no_signal"), "i"), _cell(orow.get("full_conflict_edges"), "i"),
                 g(orow.get("K_mean")), g(orow.get("F_mean")), g(orow.get("U_mean_abs")), g(orow.get("FU_mean_abs")), _cell(orow.get("dr_candidates_nonzero"), "i"),
                 _cell(orow.get("r_changed"), "i"), _cell(orow.get("w_changed"), "i")]]
        for Lr in reversed(layers):
            lp = lay.get(Lr.key) or {}
            rows.append([Lr.key, _cell(lp.get("edges"), "i"), _cell(lp.get("V_pos"), "i"), _cell(lp.get("no_signal"), "i"), _cell(lp.get("full_conflict_edges"), "i"),
                         g(lp.get("K_mean")), g(lp.get("F_mean")), g(lp.get("U_mean_abs")), g(lp.get("FU_mean_abs")), _cell(lp.get("dr_candidates_nonzero"), "i"),
                         _cell(lp.get("r_changed"), "i"), _cell(lp.get("w_changed"), "i")])
        L += _table(["층", "간선", "V>0", "무신호", "완전 충돌", "평균 K", "평균 F", "평균 |U|", "평균 |F·U|", "Δr 후보≠0", "r 바뀜", "실제 w 바뀜"], rows)
        L.append(" (다) 상쇄의 출처 (합계 기준, 진단 전용 J = mean_b|L_D·x|; 출력은 J_H = V_H): 경로 상쇄 Σ(V − J)/ΣV · 표본 간 추가 상쇄 Σ(J − |U|)/ΣV ·")
        L.append("     둘의 합 = 1 − Σ|U|/ΣV. 간선별 K 의 단순 평균 ((나) 의 평균 K) 과는 다른 양이다. V = 0 뿐이면 미정 (-)")
        rows = [["OUT", g(orow.get("V_total")), g(orow.get("J_total")), g(orow.get("U_abs_total")), g(orow.get("path_cancel_ratio")),
                 g(orow.get("sample_cancel_ratio")), g(orow.get("total_cancel_ratio"))]]
        for Lr in reversed(layers):
            lp = lay.get(Lr.key) or {}
            rows.append([Lr.key, g(lp.get("V_total")), g(lp.get("J_total")), g(lp.get("U_abs_total")), g(lp.get("path_cancel_ratio")),
                         g(lp.get("sample_cancel_ratio")), g(lp.get("total_cancel_ratio"))])
        L += _table(["층", "ΣV", "ΣJ", "Σ|U|", "경로 상쇄", "표본 간 상쇄", "합 (1 − Σ|U|/ΣV)"], rows)
        L.append("")
    lastr = next((h for h in reversed(hist) if h.get("r_summary")), None)
    if lastr:
        L.append(f"[누적 변화] epoch {lastr['epoch']} 끝: 누적 r (≠ 0 비율·평균 |r|) 과 float32 로 계산한 실제 w 가 초기 w0 와 다른 비율 · 평균 |w − w0|/|w0| · "
                 f"‖w‖/‖w0‖ · 배율 경계 (γ = 0.05 / 4) · 출력 H = 0 {lastr.get('H_zero')} 개")
        rows = []
        for Lr in layers:
            rs = lastr["r_summary"].get(Lr.key) or {}
            rows.append([Lr.key, _cell(rs.get("r_nonzero_frac"), "pct"), g(rs.get("r_mean_abs")), _cell(rs.get("w_changed_frac"), "pct"),
                         g(rs.get("w_rel_change_mean")), g(rs.get("w_norm_ratio")), _cell(rs.get("at_gamma_min"), "i"), _cell(rs.get("at_gamma_max"), "i")])
        L += _table(["층", "r≠0", "평균 |r|", "실제 바뀐 w", "평균 |Δw|/|w0|", "‖w‖/‖w0‖", "γ=0.05", "γ=4"], rows)
        L.append("  층별 자세한 값: layers_by_epoch.csv (0 인 층도 행이 있다) · 후보 Δr ≠ 0 과 실제 w 변경은 다른 열이다")
        L.append("")
        first = layers[0].key.split("/")[0]
        v1 = [Lr for Lr in layers if Lr.key.split("/")[0] == first]                # 실제 구조에서는 V1 의 세 층
        fr = [(Lr.key, (lastr["r_summary"].get(Lr.key) or {})) for Lr in v1]
        changed = sum(int(rs.get("w_changed") or 0) for _k, rs in fr)
        L.append("[요약 — 측정값으로 답한다]")
        L.append(f"  · V1 의 유효 가중치가 실제로 달라졌는가 (epoch {lastr['epoch']} 끝, float32 w ≠ w0): " + ("예" if changed > 0 else "아니오") + " — "
                 + " · ".join(f"{k} {fmt_pct(rs.get('w_changed_frac'))} (r≠0 {fmt_pct(rs.get('r_nonzero_frac'))}, 평균 |r| {g(rs.get('r_mean_abs'))})"
                              for k, rs in fr))
        if last:
            lay = (last["probe"] or {}).get("layers") or {}
            parts = [f"{Lr.key} 평균 M {g((lay.get(Lr.key) or {}).get('M_mean'))} · 평균 |D| {g((lay.get(Lr.key) or {}).get('D_mean_abs'))} · "
                     f"Σ|D|/ΣM {g((lay.get(Lr.key) or {}).get('D_over_M'))}" for Lr in [layers[-1]] + [x for x in reversed(layers) if x.key.endswith("/L4")]]
            L.append(f"  · 총량 M 이 남아도 순교정 D 가 작았는가 (epoch {last['epoch']} 진단 배치, Σ|D|/ΣM = 상쇄 전 총량 중 순교정으로 남은 몫; 1 이면 상쇄 없음):")
            L += [f"      {p}" for p in parts]
        L.append("")
    L.append(f"[선택] {sel['rule_ko']}: best epoch {sel['best_epoch']} · dev {fmt_pct(sel['dev_accuracy'])} · CE {sel['dev_ce']:.4f}"
             + (f" (학습 전 epoch 0: dev {fmt_pct(sel['epoch0_reference']['dev_accuracy'])} · CE {sel['epoch0_reference']['dev_ce']:.4f})"
                if sel.get("epoch0_reference") else ""))
    L.append(f"[test 1 회] 정확도 {fmt_pct(tr['accuracy'])} ({tr['correct']:,}/{tr['n']:,}) · CE {tr['ce']:.4f} · 평균 마진 {tr['margin_mean']:.4g}")
    L.append("  혼동행렬 (행 = 정답, 열 = 예측):")
    L += _table([""] + [str(j) for j in range(N_CLASSES)], [[str(k)] + [str(v) for v in tr["confusion"][k]] for k in range(N_CLASSES)])
    L.append("")
    t = st.get("train_time") or {}
    n_tr = sum(int(h.get("train_n") or 0) for h in hist)
    L.append(f"[시간·처리량 — 이 실행의 측정값] 학습 {fmt_s(t.get('train_s', 0.0))}"
             + (f" ({n_tr / t['train_s']:.2f} 표본/초)" if t.get("train_s") else "")
             + f" · dev 평가 {fmt_s(t.get('dev_s', 0.0))} · test {fmt_s(tr.get('time_s', 0.0))}")
    ck = st.get("checkpoint_time") or {}
    L.append(f"  checkpoint 저장 {int(ck.get('saves', 0))} 번 · 합 {fmt_s(float(ck.get('seconds', 0.0)))} (마지막 {fmt_s(float((st.get('progress') or {}).get('last_save_s') or 0.0))}; "
             "best 를 함께 쓰는 epoch 끝은 파일 두 개)")
    sess = st.get("sessions") or []
    L.append(f"  실행 세션 {len(sess)} 번 · 세션 활동 시간 합 {fmt_s(sum(float(s.get('active_s', 0.0)) for s in sess))} (강제 종료된 세션은 마지막 저장까지만 센다)")
    oom = [e for e in st.get("events", []) if "oom" in e]
    L.append(f"  메모리 부족 뒤 블록 축소 {len(oom)} 번" + (f" (마지막: {oom[-1]['oom']})" if oom else ""))
    L.append("")
    L.append("[파일] epochs.csv · layers_by_epoch.csv · history.json · last.npz · best.npz · selection.json · test_result.json · test_confusion.csv · config.json")
    L.append("[주의] test 는 예전 실험에서도 쓴 공식 MNIST test 라서 blind test 가 아니다. 한 seed 의 한 조건 결과이며, 다른 모델·조건의 성능을 추정하지 않았다.")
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
        except V20Error as exc:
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


IDENT_KO = {"program": "프로그램", "version": "판", "program_sha256": "소스", "numeric_impl": "수치 구현", "settings": "설정", "structure": "구조",
            "init": "초기화", "rules": "규칙", "baseline_files": "초기값·분할 파일", "lgn": "LGN 캐시", "backend": "장치·라이브러리"}


def plan_block_elems(model: FCModel) -> int:
    """행 블록 하나의 원소 수. 블록마다 [행, n_in] 버퍼 BLOCK_BUFFERS (= 4) 개 분량을 쓴다: 갱신 전 |W| → W (두 전달 행렬곱) → F·U·Δr 후보 (같은
    버퍼 재사용) · U · V · (V = 0 마스크와 행렬곱 작업 공간). 진단 (J·이전 r) 은 1,600 만 원소 조각으로 따로 계산한다.
    실제 여유 메모리의 1/4 안에서 정하고, CUDA 2^28 · CPU 2^26 원소를 넘지 않는다."""
    floor = max(L.n_in for L in model.layers)
    cap = (1 << 28) if model.dev.type == "cuda" else (1 << 26)
    free = device_free_bytes(model.dev)
    elems = (1 << 24) if free is None else int(0.25 * free / (np.dtype(model.np_dt).itemsize * BLOCK_BUFFERS))
    return int(max(floor, min(cap, elems)))


def checkpoint_bytes(layers: Sequence[FCLayer]) -> int:
    return int(sum(L.edges * 4 + L.n_out * ((L.n_in + 7) // 8) for L in layers) + HEAD_SHAPE[0] * HEAD_SHAPE[1] * 8 + (2 << 20))


def start(bdir: Path, ldir: Path, *, epochs: int | None = None, device: str = "auto", out_root: Path | None = None, interactive: bool = True,
          force_new: bool = False, save_seconds: float | None = None, block_elems: int | None = None) -> int:
    out_root = Path(out_root) if out_root else default_out_root()
    dev = torch_setup(device)
    backend = backend_id(dev)
    say(f"\n  장치: {dev}" + (f" ({backend.get('cuda_device')})" if dev.type == "cuda" else " (CUDA 를 쓸 수 없어 CPU float32 로 계산한다)" if device == "auto" else ""))
    bfiles = baseline_identity(bdir)
    lgn = LgnCache(ldir)
    ident = run_identity(SETTINGS, bfiles, lgn.identity(), backend)
    matches, others = find_incomplete(out_root, ident)
    resume = None
    if matches and not force_new:
        c, cfg, st = matches[-1]
        say(f"\n  같은 소스·설정·초기화·구조·입력·장치의 미완료 실행이 있다: {c}\n    {progress_text(cfg, st)}")
        if not interactive or ask_yes("  이 실행을 이어 가는가?", "이어 가기", "새 실행"):
            resume = (c, cfg, st)
    elif others:
        for c, diff in others[-3:]:
            say(f"  (참고) 미완료 실행 {c.name} 은 {', '.join(IDENT_KO.get(k, k) for k in diff) or '기록'} 이 달라 이어 가지 않는다.")
    if resume is not None:
        S = json.loads(dumps(resume[1]["settings"], indent=None))
        say(f"  epoch 예산은 그 실행의 기록 ({S['epochs']}) 을 쓴다.")
    else:
        if epochs is None:
            epochs = ask_int("\nepoch 예산 (Enter = 기본 10, 예: 100)", int(SETTINGS["epochs"])) if interactive else int(SETTINGS["epochs"])
        if int(epochs) < 1:
            raise V20Error("epoch 예산은 1 이상이다.")
        S = build_settings(int(epochs))
    if save_seconds is not None:
        S["save"] = {"min_seconds": float(save_seconds)}
    t0 = time.perf_counter()
    say("\n[입력 확인]")
    say(f"  초기값·분할: {bdir}\n  LGN 캐시: {ldir}")
    ctx = validate_baseline(bdir)
    linfo = lgn.validate_start(ctx)
    layers = ctx["layers"]
    srec = structure_record(layers, HEAD_SHAPE)
    bad = [m for m in srec["matrices"] if m["connections"] != EXPECTED["edges"][m["to"] if m["to"] != "숫자 출력" else "OUT"]]
    if bad or srec["cortex_gains"] != EXPECTED["cortex_params"] or srec["total_params"] != EXPECTED["total_params"]:
        raise IntegrityError(f"행렬 모양·연결 수가 설계와 다르다: {bad[:3]} · 피질 {srec['cortex_gains']:,} · 전체 {srec['total_params']:,}")
    say(f"  13 개 행렬 모양 확인: 피질 배율 {srec['cortex_gains']:,} + 출력 {srec['head_weights']:,} = {srec['total_params']:,} · 최대 행렬 "
        f"{srec['largest_matrix'][0]:,} × {srec['largest_matrix'][1]:,}")
    ckb = checkpoint_bytes(layers)
    ensure_dir(out_root)
    free_disk = shutil.disk_usage(out_root).free
    need_disk = 3 * ckb if resume is None else 2 * ckb
    if free_disk < need_disk:
        raise V20Error(f"결과 폴더 {out_root} 의 디스크 여유 {fmt_bytes(free_disk)} 가 부족하다 (checkpoint 한 개 약 {fmt_bytes(ckb)}, last·best·임시 파일에 "
                       f"약 {fmt_bytes(need_disk)} 필요).")
    say(f"  모델 준비: r float32 {fmt_bytes(srec['float32_gain_bytes'])} + 초기 부호 int8 {fmt_bytes(srec['int8_sign_bytes'])} 를 {dev} 에 올리고 "
        "행마다 부호를 만든다 …")
    t1 = time.perf_counter()
    try:
        model = FCModel(layers, ctx["q"], ctx["thr"], ctx["W0"], device=dev, seed=int(S["seed"]))
        sign_rec = model.init_signs()
    except Exception as exc:                                               # noqa: BLE001
        if is_oom(exc):
            raise V20Error(f"{dev} 메모리에 모델 (r·부호 약 {fmt_bytes(model_bytes_estimate(layers))}) 을 올릴 수 없다: {exc}. "
                           "다른 프로그램을 닫거나 --device cpu 로 실행한다 (뉴런 수는 줄이지 않는다).") from None
        raise
    dups = [r for r in sign_rec if r["duplicate_rows"]]
    if dups:
        raise IntegrityError(f"같은 부호 행이 있는 층: {[(r['layer'], r['duplicate_rows']) for r in dups]}")
    model.block_elems = int(block_elems) if block_elems else plan_block_elems(model)
    plan = model.block_plan()
    say(f"    {fmt_s(time.perf_counter() - t1)} · 행 블록 원소 {plan['block_elems']:,} (블록 수 "
        + ", ".join(f"{k} {v}" for k, v in plan["blocks"].items() if v > 1) + (")" if any(v > 1 for v in plan["blocks"].values()) else "모두 1)")
        + f" · 여유 메모리 {fmt_bytes(device_free_bytes(dev) or 0)}")
    if resume is not None:
        run_dir, cfg, state = resume
        if cfg.get("identity_sha256") != sha256_text(dumps(ident, indent=None)):
            raise IntegrityError("이어 갈 실행의 기록이 지금 입력과 다르다.")
        if (cfg.get("init") or {}).get("init_sha256") != model.init_sha():
            raise IntegrityError("이어 갈 실행의 초기 부호와 지금 만든 부호가 다르다.")
    else:
        run_dir = unique_run_dir(out_root)
        ensure_dir(run_dir)
        cfg = {"format": RUN_FORMAT, "algorithm": ALGORITHM_ID, "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(),
               "created_utc": utc_now(),
               "created_unix": time.time(), "settings": S, "identity": ident, "identity_sha256": sha256_text(dumps(ident, indent=None)),
               "structure": srec,
               "init": {"seed": int(S["seed"]), "sign_stream": f"층 i · 출력행 j 마다 PCG64(SeedSequence([{int(S['seed'])}, {SIGN_STREAM_TAG}, i, j])) "
                                                           "→ n_in 비트 → 부호 ±1 (블록 크기와 무관)",
                        "w0": "w0_ji = 부호_ji / √n_in (float32), r = 0, γ = 1 + r", "layers": sign_rec, "init_sha256": model.init_sha(),
                        "head_init": "H = frozen_stem.npz 의 W0 (10 × 146), 편향 0"},
               "gain_range": {"r": [S["r_min"], S["r_max"]], "gamma": [1 + S["r_min"], 1 + S["r_max"]]},
               "correction": {"formula": CORRECTION_RULE, "input_count": "v19 의 입력 수 보정 유지 (w0² = 1/n_in 이라 n_in·w0 를 중복 곱하지 않는다)"},
               "conflict": dict(CONFLICT_RULE, coefficient=float(CONFLICT_RULE["coef"]),
                                note_ko="F 는 이번 실험에서 정한 가설이다. 충돌이 없으면 순수정량 그대로, 양방향 요청이 비슷할수록 0.5 배에 가깝게, 완전 충돌이면 U = 0 이라 0."),
               "l6": dict(L6_RULE, formula="μ_j = (Σ_m a_m − a_j)/(n_out − 1), g_j = clip(1 + 0.25·(a_j/(μ_j + 1e−6) − 1), 0.5, 2.0); L4 와 n_out = 1 은 g = 1"),
               "channels": {"definition": "P ≥ 0 = 뉴런 출력을 높이라는 요청, N ≥ 0 = 낮추라는 요청",
                            "coordinates": "D = P − N (부호 있는 W 로 전달), M = P + N (|W| 로 전달) — 두 배열을 따로 전달한다",
                            "display_only": "P = (M + D)/2, N = (M − D)/2 는 표시·검산에만 쓴다 (다음 D 를 P − N 으로 만들지 않는다)",
                            "check": "D·M 유한 · M ≥ 0 · |D| ≤ M (상대 허용 " + str(DM_RTOL) + ") — 깨지면 원인을 기록하고 멈춘다"},
               "head_rule": {"split": "δ = onehot − p (모든 표본·클래스), P = max(δ, 0), N = max(−δ, 0), D = δ, M = |δ|",
                             "route": "R_ki = |H_ki·h_i|/Σ_i|H_ki·h_i| (S = 0 행은 0), D_IT = Σ_k sign(H_ki)·R_ki·δ_k, M_IT = Σ_k R_ki·|δ_k| "
                                      "(양수 간선은 P·N 그대로, 음수 간선은 바꿔서, 0 간선은 0)",
                             "requests": "U_H = mean_b(δ·h·R), V_H = mean_b(|δ|·|h|·R), ΔH = η_head·F(U_H, V_H)·U_H (sign(H) 를 다시 곱하지 않는다)",
                             "zero_boundary": "H > 0 → max(H + ΔH, 0), H < 0 → min(H + ΔH, 0), H = 0 → 0", "bias": 0},
               "trace": {"coef": "b_j = q_j·g_j·1[s_j > 0] (순방향 때의 g; L6 평균의 미분 없음), L_D = b·D, L_M = b·M",
                         "ratio": "T_ji = |w_ji·x_i|/S_j, S_j = Σ_i |w_ji·x_i| (두 채널이 같은 분모)",
                         "paths": "P_prev_i = Σ_{w>0} T·L+ + Σ_{w<0} T·L−,  N_prev_i = Σ_{w>0} T·L− + Σ_{w<0} T·L+",
                         "matrix": "X̃ = |X|/표본별 최대 |X| (최대 0 → 0), S = X̃·|W|ᵀ, A_D = safe_div(L_D, S), A_M = safe_div(L_M, S), "
                                   "D_prev = X̃ ⊙ (A_D·W), M_prev = X̃ ⊙ (A_M·|W|)  (safe_div: S > 0 인 원소만, epsilon 없음)",
                         "edge_requests": "U = L_Dᵀ·X / B (실제 X), V = L_Mᵀ·|X| / B, 진단 배치에서만 J = |L_D|ᵀ·|X| / B",
                         "order": "출력 → IT/L3 → IT/L2 → IT/L4 → V4/L3 → V4/L2 → V4/L4 → V2/L3 → V2/L2 → V2/L4 → V1/L3 → V1/L2 → V1/L4 · "
                                  "층마다 출력행 블록별로 갱신 전 |W| 로 S·M_prev 누적 → 같은 버퍼를 W 로 바꿔 D_prev 누적 → 그 블록 r 갱신 · "
                                  "모든 블록을 더한 뒤 다음 층 · LGN 앞으로는 보내지 않는다"},
               "rng": {"train_order": "epoch e 의 순서 = default_rng([seed, 1010, e, 11]).permutation(n) (v19 epoch_permutation)",
                       "other": "학습 중 다른 난수는 쓰지 않는다 — 이어 가기는 epoch·다음 배치·순열 해시로 같은 순서를 되살린다"},
               "inputs": {"baseline": {"dir": str(bdir), "files": bfiles, "seed": ctx["seed"], "rows": {s: int(len(ctx["split"][s]["idx"])) for s in SPLITS},
                                       "layer_ranges": ctx["ranges"], "checks": ctx["checks"]},
                          "lgn": {"dir": str(ldir), "manifest": LGN_MANIFEST, "manifest_sha256": lgn.man_sha256, "verified_at_start": linfo["verified"],
                                  "identity": linfo["identity"], "checks": linfo["checks"],
                                  "note_ko": "lgn_<분할>.npy 만 연다 (같은 폴더의 v1l3·v2l3 캐시는 쓰지 않는다). test 본문·레이블은 선택 뒤에."},
                          "data_order": {"train": "epoch e 의 순서 = default_rng([seed, 1010, e, 11]).permutation(n) (state 에 순열 sha256 · 첫 8 개 기록)",
                                         "dev_test": "split_ids 순서 그대로"}},
               "memory": {"resident_model_bytes": model_bytes_estimate(layers), "checkpoint_bytes": ckb, "block_plan_at_start": plan,
                          "block_buffers": BLOCK_BUFFERS, "block_bytes_estimate": int(plan["block_elems"]) * BLOCK_BUFFERS * 4,
                          "formula_ko": "행 블록 원소 수 × 4 바이트 × 4 (|W|→W→F·U · U · V · 마스크·작업 공간) — 여유 메모리의 1/4 안"},
               "device": backend_describe(dev), "deterministic_warnings": list(_DET_WARNINGS)}
        state = {"format": RUN_STATE_FORMAT, "phase": "train", "created_utc": cfg["created_utc"], "events": [], "sessions": []}
        write_json(run_dir / "config.json", cfg)
        write_json(run_dir / "state.json", state)
    lock = RunLock(run_dir / "run.lock")
    if not lock.acquire():
        raise V20Error(f"다른 프로그램이 이 실행 폴더를 쓰고 있다 (잠김): {run_dir}. 먼저 실행한 창을 끝낸 뒤 다시 한다.")
    try:
        stale = remove_stale_temp_files(run_dir)
        say(f"  입력 확인·준비 {fmt_s(time.perf_counter() - t0)} · 실행 폴더 {run_dir}")
        run = Run(run_dir, cfg, state, model=model, ctx=ctx, lgn=lgn)
        if save_seconds is not None:
            run.S["save"] = {"min_seconds": float(save_seconds)}
        if stale:
            run.event("cleanup", f"강제 종료로 남은 임시 파일 {len(stale)} 개 ({fmt_bytes(sum(b for _n, b in stale))}) 를 지웠다: {[n for n, _b in stale]}")
            say(f"  강제 종료로 남은 임시 파일 {len(stale)} 개 ({fmt_bytes(sum(b for _n, b in stale))}) 를 지웠다 (완성된 checkpoint 는 그대로).")
        if lock.note:
            run.event("lock", lock.note)
            say(f"  (참고) {lock.note}")
        run.save_state()
        return run_and_report(run)
    finally:
        lock.release()
        lgn.close()


def model_bytes_estimate(layers: Sequence[FCLayer]) -> int:
    return int(sum(L.edges for L in layers) * 5)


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
    except V20Error as exc:
        run.event("error", str(exc))
        say(f"\n[오류] {exc}\n  실행 폴더: {run.dir}")
        return 1
    except Exception as exc:                                               # noqa: BLE001 — 예상하지 못한 오류: 내용을 보이고 기록한다
        run.event("error", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        say(f"\n[오류] {type(exc).__name__}: {exc}\n  배치 도중이었다면 부분 갱신된 모델은 저장하지 않았다. 다시 Run → 메뉴 1 → 마지막 checkpoint 부터 "
            f"같은 순서로 이어 간다.\n  실행 폴더: {run.dir}")
        return 1
    tr = read_json(run.dir / "test_result.json")
    say(f"\n완료: {run.dir}\n  test 정확도 {fmt_pct(tr['accuracy'])} · CE {tr['ce']:.4f} (best epoch {tr['best_epoch']})\n"
        f"  요약: {run.dir / 'summary_ko.txt'}\n  test 결과: {run.dir / 'test_result.json'} · {run.dir / 'test_confusion.csv'}\n"
        f"  epoch 기록: {run.dir / 'epochs.csv'} · {run.dir / 'layers_by_epoch.csv'}\n"
        f"  선택: {run.dir / 'selection.json'} · 상태: {run.dir / 'best.npz'} (선택) · {run.dir / 'last.npz'} (마지막)")
    return 0


def interactive() -> int:
    say(f"\n전 구간 양수·음수 분리 TRACE 와 충돌에 따른 가중치 수정 — MNIST   ({PROGRAM} {VERSION})\n")
    say("  1. 전 구간 양수·음수 분리 TRACE 학습 실행")
    say("  0. 종료\n")
    try:
        while True:
            c = ask("선택", "1")
            if c == "0":
                return 0
            if c == "1":
                break
            say("  1 또는 0 을 고른다 (Enter = 1).")
        bdir = ask_folder("[초기값·분할] v12 run 폴더 (config.json · frozen_stem.npz · split_ids.npz · cache_manifest.json)", DEFAULT_BASELINE, find_baseline)
        ldir = ask_folder("[LGN 캐시] v14 cache 폴더 (cache_manifest_v14.json · lgn_train.npy · lgn_dev.npy · lgn_test.npy)", DEFAULT_LGN, find_lgn)
        return start(bdir, ldir, interactive=True)
    except QuitRequested:
        return 0
    except KeyboardInterrupt:
        say("\n[중단] Ctrl+C — 학습을 시작하기 전이라 저장할 상태가 없다.")
        return 130
    except V20Error as exc:
        say(f"\n[중단] {exc}")
        return 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="v20 전 구간 양수·음수 분리 TRACE 학습. 인자 없이 실행하면 한국어 메뉴 (1 = 실행, 0 = 종료).")
    ap.add_argument("--baseline", help=f"v12 run 폴더 (기본 {DEFAULT_BASELINE})")
    ap.add_argument("--lgn", help=f"v14 LGN 캐시 폴더 (기본 {DEFAULT_LGN})")
    ap.add_argument("--epochs", type=int, default=None, help="epoch 예산 (기본 10)")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--yes", action="store_true", help="묻지 않고 진행 (같은 입력의 미완료 실행이 있으면 이어 간다)")
    ap.add_argument("--new", action="store_true", help="미완료 실행이 있어도 새 실행을 만든다")
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--save-seconds", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--block-elems", type=int, default=None, help=argparse.SUPPRESS)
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
                     interactive=not args.yes, force_new=args.new, save_seconds=args.save_seconds, block_elems=args.block_elems)
    except QuitRequested:
        return 0
    except KeyboardInterrupt:
        say("\n[중단] Ctrl+C — 학습을 시작하기 전이라 저장할 상태가 없다.")
        return 130
    except V20Error as exc:
        say(f"\n[중단] {exc}")
        return 1


# ======================================================================
# 개발 검산 (--self-test; 사용자 메뉴에는 없다). 합성 소규모 구조·합성 자료만 쓴다 — 실제 학습을 시작하지 않는다.
#   참조 계산은 경로별 반복문 (P·N 을 양수·음수 간선으로 직접 나눠 보냄) 으로 따로 썼다 — 행렬 구현의 함수를 쓰지 않는다.
# ======================================================================
TINY_TABLE: tuple[tuple[str, str, int, int], ...] = (
    ("A/L4", "LGN", 7, 5), ("A/L2", "A/L4", 5, 6), ("A/L3", "A/L2", 6, 4),
    ("B/L4", "A/L3", 4, 3), ("B/L2", "B/L4", 3, 4), ("B/L3", "B/L2", 4, 5),
)
TINY_ONE: tuple[tuple[str, str, int, int], ...] = (("C/L4", "LGN", 3, 2), ("C/L2", "C/L4", 2, 1), ("C/L3", "C/L2", 1, 3))
UNIT_TABLE: tuple[tuple[str, str, int, int], ...] = (("U/L4", "LGN", 1, 1),)


class _FakeClock:
    """모의 시계 (호출마다 1 초). trigger 번째 호출에서 SIGINT (Ctrl+C 와 같은 경로) 를 보낸다."""

    def __init__(self, trigger: int | None = None):
        self.t, self.calls, self.trigger = 0.0, 0, trigger

    def __call__(self) -> float:
        self.calls += 1
        self.t += 1.0
        if self.trigger is not None and self.calls == self.trigger:
            self.trigger = None
            signal.raise_signal(signal.SIGINT)
        return self.t


def _rel(a: Any, b: Any) -> float:
    a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a64.size == 0:
        return 0.0
    return float(np.abs(a64 - b64).max()) / max(1e-300, float(np.abs(b64).max()), float(np.abs(a64).max()))


def _scaled(a: Any, b: Any, scale: Any) -> float:
    """|a − b| 의 최대를 주어진 규모 (예: 그 층의 최대 M) 로 나눈 값."""
    a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a64.size == 0:
        return 0.0
    return float(np.abs(a64 - b64).max()) / max(1e-300, float(np.max(np.abs(np.asarray(scale, np.float64)))))


def _tiny_model(dtype: Any, seed: int = 7, k: int = 3, table: Sequence[tuple[str, str, int, int]] = TINY_TABLE,
                thr_zero: bool = False) -> FCModel:
    layers = build_layers(table)
    N = layers[-1].end
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.6, 1.4, N).astype(np.float32)
    thr = (np.zeros(N) if thr_zero else np.where(rng.uniform(0, 1, N) < 0.8, 0.0, rng.uniform(0.0, 0.01, N))).astype(np.float32)
    H0 = rng.normal(0.0, 0.5, (k, layers[-1].n_out))
    H0[0, 0] = 0.0                                                         # 정확히 0 인 출력 가중치 하나
    m = FCModel(layers, q, thr, H0, device=torch.device("cpu"), seed=seed, dtype=dtype, block_elems=1 << 20)
    m.init_signs()
    return m


def _unit_model() -> FCModel:
    """입력 1 · 출력 1 인 한 층 (w0 = +1, q = 1, θ = 0) — 간선 하나의 충돌 예시를 모델의 실제 갱신 경로로 계산한다."""
    m = FCModel(build_layers(UNIT_TABLE), np.ones(1, np.float32), np.zeros(1, np.float32), np.zeros((2, 1)), device=torch.device("cpu"),
                seed=1, dtype=torch.float64, block_elems=1 << 20)
    m.init_signs()
    m.sign[0].fill_(1)
    return m


def _unit_update(D: Sequence[float], M: Sequence[float], eta: float = 1.0) -> tuple[float, dict[str, Any]]:
    """표본마다 x = 1, b = 1 → U = mean(D), V = mean(M), J = mean(|D|). 반환: Δr (= η·1·1·F·U) · 진단."""
    m = _unit_model()
    _h, rec = m.forward(m._t(np.ones((len(D), 1))), record=True)
    pr: dict[str, Any] = {}
    m.backward_update(rec, m._t(np.asarray(D, np.float64).reshape(-1, 1)), m._t(np.asarray(M, np.float64).reshape(-1, 1)), eta, len(D), probe=pr)
    return float(m.to_np(m.r[0])[0, 0]), pr["U/L4"]


def _set_random_r(m: FCModel, rng: Any, scale: float = 0.5) -> None:
    for li, L in enumerate(m.layers):
        m.r[li].copy_(torch.from_numpy(rng.uniform(-scale, scale, (L.n_out, L.n_in)).astype(m.np_dt)))


def _W_ref(m: FCModel, li: int) -> np.ndarray:
    """참조용 w = 부호·|w0|·(1 + r) (float64, 모델의 w_rows 를 쓰지 않는다)."""
    L = m.layers[li]
    return m.to_np(m.sign[li]).astype(np.float64) * L.w0_abs * (1.0 + m.to_np(m.r[li]).astype(np.float64))


def _ref_forward(m: FCModel, x0: np.ndarray) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """간선마다 반복문으로 쓴 참조 (float64): u = Σ_i w·x, s = max(0, u − θ), a = q·s, g = 전체층 L6 (n = 1 → 1), h = g·a."""
    B = x0.shape[0]
    recs, x = [], np.asarray(x0, np.float64)
    for li, L in enumerate(m.layers):
        W = _W_ref(m, li)
        q, thr = m.to_np(m.q[li]).astype(np.float64), m.to_np(m.thr[li]).astype(np.float64)
        u = np.zeros((B, L.n_out))
        for b in range(B):
            for j in range(L.n_out):
                acc = 0.0
                for i in range(L.n_in):
                    acc += W[j, i] * x[b, i]
                u[b, j] = acc
        s = np.maximum(u - thr, 0.0)
        a = q * s
        g = np.ones_like(a)
        if L.l6 and L.n_out > 1:
            for b in range(B):
                tot = sum(a[b, mm] for mm in range(L.n_out))
                for j in range(L.n_out):
                    mu = max(0.0, tot - a[b, j]) / (L.n_out - 1)
                    g[b, j] = min(2.0, max(0.5, 1.0 + 0.25 * (a[b, j] / (mu + 1e-6) - 1.0)))
        recs.append({"x": x, "s": s, "g": g, "q": q})
        x = g * a
    return x, recs


def _ref_route(W: np.ndarray, X: np.ndarray, Lp: np.ndarray, Lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """경로별 전달 (반복문): T = |w·x|/Σ_i|w·x| (S = 0 행은 보내지 않음), 양수 간선은 (L+, L−) 를 그대로, 음수 간선은 바꿔서, 0 간선은 0."""
    B, n_in = X.shape
    n_out = W.shape[0]
    Pp, Np = np.zeros((B, n_in)), np.zeros((B, n_in))
    for b in range(B):
        for j in range(n_out):
            Sj = 0.0
            for i in range(n_in):
                Sj += abs(W[j, i] * X[b, i])
            if Sj <= 0.0:
                continue
            for i in range(n_in):
                T = abs(W[j, i] * X[b, i]) / Sj
                if W[j, i] > 0.0:
                    Pp[b, i] += T * Lp[b, j]
                    Np[b, i] += T * Lm[b, j]
                elif W[j, i] < 0.0:
                    Pp[b, i] += T * Lm[b, j]
                    Np[b, i] += T * Lp[b, j]
    return Pp, Np


def _ref_dual(m: FCModel, recs: list[dict[str, np.ndarray]], P_top: np.ndarray, N_top: np.ndarray, eta: float) -> dict[str, Any]:
    """모든 층을 순방향 당시 값 (갱신 전 w) 으로, P·N 경로별 반복문 (float64):
    L+ = b·P, L− = b·N (b = q·g·1[s>0]); 간선 ji 의 표본별 양방향 요청: x > 0 → (올림 L+·x, 내림 L−·x), x < 0 → (L−·|x|, L+·|x|);
    U = mean(올림 − 내림), V = mean(올림 + 내림), J = mean|올림 − 내림|; V > 0 → F = 1 − 0.5·(1 − min(|U|/V, 1)), Δr = η·n_in·w0·F·U."""
    P, N = np.asarray(P_top, np.float64), np.asarray(N_top, np.float64)
    B = P.shape[0]
    nL = len(m.layers)
    out: dict[str, Any] = {"P": {}, "N": {}, "dr": [None] * nL, "U": [None] * nL, "V": [None] * nL, "J": [None] * nL, "S_pos": {}}
    for li in range(nL - 1, -1, -1):
        L, R = m.layers[li], recs[li]
        W = _W_ref(m, li)
        sg = m.to_np(m.sign[li]).astype(np.float64)
        X = R["x"]
        out["P"][L.key], out["N"][L.key] = P.copy(), N.copy()
        bco = R["q"] * R["g"] * (R["s"] > 0)
        Lp, Lm = bco * P, bco * N
        U, V, J, dr = (np.zeros((L.n_out, L.n_in)) for _ in range(4))
        for j in range(L.n_out):
            for i in range(L.n_in):
                su = sd = sj = 0.0
                for b in range(B):
                    x = X[b, i]
                    if x > 0.0:
                        up, dn = Lp[b, j] * x, Lm[b, j] * x
                    elif x < 0.0:
                        up, dn = Lm[b, j] * (-x), Lp[b, j] * (-x)
                    else:
                        up = dn = 0.0
                    su += up
                    sd += dn
                    sj += abs(up - dn)
                U[j, i], V[j, i], J[j, i] = (su - sd) / B, (su + sd) / B, sj / B
                if V[j, i] > 0.0:
                    Fv = 1.0 - 0.5 * (1.0 - min(abs(U[j, i]) / V[j, i], 1.0))
                    dr[j, i] = eta * L.n_in * (sg[j, i] * L.w0_abs) * Fv * U[j, i]
        out["dr"][li], out["U"][li], out["V"][li], out["J"][li] = dr, U, V, J
        out["S_pos"][L.key] = np.array([[sum(abs(W[j, i] * X[b, i]) for i in range(L.n_in)) > 0.0 for j in range(L.n_out)] for b in range(B)])
        if li > 0:
            P, N = _ref_route(W, X, Lp, Lm)
    return out


def _ref_head_paths(H: np.ndarray, h: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """출력층 경로별 반복문: δ_k → P_k = max(δ, 0), N_k = max(−δ, 0); 양수 H 는 (P, N) 그대로, 음수 H 는 바꿔서 IT 로.
    U_H = mean_b(δ·h·R), V_H = mean_b(|δ|·|h|·R)."""
    B, Dd = h.shape
    K = H.shape[0]
    P_IT, N_IT, U, V = np.zeros((B, Dd)), np.zeros((B, Dd)), np.zeros((K, Dd)), np.zeros((K, Dd))
    for b in range(B):
        zs = [sum(H[k, i] * h[b, i] for i in range(Dd)) for k in range(K)]
        mx = max(zs)
        ex = [math.exp(z - mx) for z in zs]
        se = sum(ex)
        for k in range(K):
            dl = (1.0 if k == y[b] else 0.0) - ex[k] / se
            Pk, Nk = max(dl, 0.0), max(-dl, 0.0)
            Sk = sum(abs(H[k, i] * h[b, i]) for i in range(Dd))
            for i in range(Dd):
                Rv = abs(H[k, i] * h[b, i]) / Sk if Sk > 0.0 else 0.0
                if H[k, i] > 0.0:
                    P_IT[b, i] += Rv * Pk
                    N_IT[b, i] += Rv * Nk
                elif H[k, i] < 0.0:
                    P_IT[b, i] += Rv * Nk
                    N_IT[b, i] += Rv * Pk
                U[k, i] += dl * h[b, i] * Rv / B
                V[k, i] += abs(dl) * abs(h[b, i]) * Rv / B
    return P_IT, N_IT, U, V


def self_test() -> int:
    say(f"\n[자체 검사] {PROGRAM} {VERSION} — 합성 소규모 구조·합성 자료 (개발 검산용; 실제 학습을 시작하지 않는다)")
    torch_setup("cpu")
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: Any, detail: str = "") -> None:
        results.append((name, bool(ok), detail))
        say(f"  {'통과' if ok else '실패'}  {name}" + (f" — {detail}" if detail else ""))

    # ---- A. 실제 표의 모양·합계 (배열을 만들지 않고 산술로)
    real = build_layers(LAYER_TABLE)
    srec = structure_record(real, HEAD_SHAPE)
    okA = all(m["connections"] == m["n_in"] * m["n_out"] == EXPECTED["edges"]["OUT" if m["to"] == "숫자 출력" else m["to"]] for m in srec["matrices"])
    check("13 개 행렬의 연결 수 = n_in × n_out = 설계표", okA and len(srec["matrices"]) == 13,
          f"피질 {srec['cortex_gains']:,} · 전체 {srec['total_params']:,} · 뉴런 {srec['neurons']:,} · 최대 {srec['largest_matrix']}")
    check("합계 357,532,772 · 357,534,232 · float32 r 1.332 GiB · 최대 행렬 576 MiB",
          srec["cortex_gains"] == EXPECTED["cortex_params"] and srec["total_params"] == EXPECTED["total_params"] and srec["neurons"] == EXPECTED["N"]
          and abs(srec["float32_gain_bytes"] / 2 ** 30 - 1.332) < 5e-4 and srec["largest_matrix"] == [6144, 24576]
          and 6144 * 24576 * 4 == 576 * 2 ** 20)
    check("layer_ranges 가 v12 기록과 같은 순서·크기", layer_ranges(real) == {
        "V1/L4": [0, 4096], "V1/L2": [4096, 28672], "V1/L3": [28672, 34816], "V2/L4": [34816, 36352], "V2/L2": [36352, 43264],
        "V2/L3": [43264, 50176], "V4/L4": [50176, 51904], "V4/L2": [51904, 54016], "V4/L3": [54016, 56128], "IT/L4": [56128, 56656],
        "IT/L2": [56656, 56802], "IT/L3": [56802, 56948]})

    # ---- B. 초기화 (v19 와 같은 부호 흐름)
    one = sign_rows(20251011, 3, 0, 40, 146)
    parts = np.concatenate([sign_rows(20251011, 3, a, b, 146) for a, b in ((0, 7), (7, 8), (8, 40))])
    check("부호: 블록을 어떻게 나눠도 같은 행렬 (행마다 독립 흐름, 태그 19)", np.array_equal(one, parts) and SIGN_STREAM_TAG == 19)
    other = sign_rows(20251011, 4, 0, 40, 146)
    check("부호: 모두 ±1 · 서로 다른 행 · 층마다 다른 흐름", set(np.unique(one).tolist()) == {-1, 1}
          and len({r.tobytes() for r in one}) == 40 and not np.array_equal(one, other))
    m64 = _tiny_model(torch.float64)
    w_init = [_W_ref(m64, li) for li in range(len(m64.layers))]
    check("w0 는 0 이 아니고 크기 = 1/√n_in (float32), r = 0 → γ = 1",
          all(np.all(np.abs(w) == L.w0_abs) and np.all(w != 0) for w, L in zip(w_init, m64.layers)))
    sha_a = list(m64.sign_sha)
    m64.init_signs()
    check("부호를 다시 만들어도 같다 (재현)", sha_a == m64.sign_sha)

    # ---- C. 순방향 (float64) = 간선 반복문 · 부호 있는 LGN 입력
    rng = np.random.default_rng(3)
    _set_random_r(m64, rng)
    B = 5
    x0 = rng.uniform(-1.0, 1.0, (B, 7)) * (rng.uniform(0, 1, (B, 7)) < 0.8)  # 부호 있는 입력
    x0[1, :] = np.abs(x0[1, :]) * 1e-30                                    # 극소 입력 표본
    x0[2, :] = 0.0                                                         # 모두 0 인 표본 (모든 층에서 S = 0)
    h_ref, recs_ref = _ref_forward(m64, x0)
    h_t, rec = m64.forward(m64._t(x0), record=True)
    fw = max(_rel(m64.to_np(rec[li + 1]["x"]), recs_ref[li + 1]["x"]) for li in range(len(m64.layers) - 1))
    check("순방향 (가중합·θ·ReLU·q·전체층 L6) = 간선 반복문 참조 (부호 있는 LGN 입력)", fw < 1e-12 and _rel(m64.to_np(h_t), h_ref) < 1e-12
          and bool((x0 < 0).any()), f"최대 상대 차 {fw:.1e}")
    m_one = _tiny_model(torch.float64, table=TINY_ONE)
    _h1, rec1 = m_one.forward(m_one._t(np.random.default_rng(4).uniform(0, 1, (3, 3))), record=True)
    check("L6: n_out = 1 인 L2 층은 g = 1, L4 층은 g 없음 (= 1), L2·L3 은 전체층 g (float64 합 → 원래 자료형)", rec1[1]["g"] is not None
          and bool((rec1[1]["g"] == 1).all()) and rec[0]["g"] is None and rec[3]["g"] is None and rec[1]["g"] is not None
          and bool((rec[1]["g"] != 1).any()) and rec[1]["g"].dtype == m64.dt)
    W0m = _W_ref(m64, 0)
    eps = 1e-6
    jac = np.zeros_like(W0m)
    base = m64.to_np(m64._matmul_rows(0, m64._t(x0[:1])))
    for i in range(7):
        xp = x0[:1].copy()
        xp[0, i] += eps
        jac[:, i] = (m64.to_np(m64._matmul_rows(0, m64._t(xp))) - base)[0] / eps
    check("완전연결: 모든 원천 i 가 모든 목적지 j 의 u 에 들어간다 (∂u_j/∂x_i = w_ji ≠ 0)", np.all(np.abs(jac) > 0) and _rel(jac, W0m) < 1e-6)

    # ---- D. 출력층 분리 (float64) = 경로별 반복문
    hh = m64.to_np(h_t).astype(np.float64)
    yb = np.array([0, 1, 2, 1, 0])
    rule = dual_head_rule(m64.H, hh, yb)
    Pi, Ni, Uh, Vh = _ref_head_paths(m64.H, hh, yb)
    hm_ = float(np.abs(rule["M_IT"]).max())
    check("출력층: 클래스별 δ 를 P·N 으로 나눠 H 부호로 보낸 반복문 = D_IT·M_IT 행렬식 · U_H·V_H 일치 (0 인 H 포함)",
          _scaled(rule["D_IT"], Pi - Ni, hm_) < 1e-13 and _scaled(rule["M_IT"], Pi + Ni, hm_) < 1e-13 and _rel(rule["U_H"], Uh) < 1e-13
          and _rel(rule["V_H"], Vh) < 1e-13 and bool((np.abs(rule["D_IT"]) <= rule["M_IT"]).all()),
          f"D {_scaled(rule['D_IT'], Pi - Ni, hm_):.1e} · M {_scaled(rule['M_IT'], Pi + Ni, hm_):.1e}")

    # ---- E. 피질 두 채널 전달 + 간선별 충돌 반영 Δr (float64): 제자리 블록 갱신 = 순방향 당시 값으로 모두 계산한 참조
    eta = 0.003
    D_top, M_top = rule["D_IT"], rule["M_IT"]
    ref = _ref_dual(m64, recs_ref, (M_top + D_top) / 2.0, (M_top - D_top) / 2.0, eta)
    r_before = [m64.to_np(r).copy() for r in m64.r]
    w_before = [_W_ref(m64, li) for li in range(len(m64.layers))]
    col: list[dict[str, Any]] = []
    pr64: dict[str, Any] = {}
    m64.backward_update(rec, m64._t(D_top), m64._t(M_top), eta, B, probe=pr64, collect=col)
    r_after = [m64.to_np(r).copy() for r in m64.r]
    r_ref = [np.clip(rb + dr, m64.r_lo, m64.r_hi) for rb, dr in zip(r_before, ref["dr"])]
    by = {c_["layer"]: c_ for c_ in col}
    dm_err = 0.0
    for Lr in m64.layers:
        Mmax = float(np.abs(ref["P"][Lr.key] + ref["N"][Lr.key]).max())
        dm_err = max(dm_err, _scaled(m64.to_np(by[Lr.key]["D"]), ref["P"][Lr.key] - ref["N"][Lr.key], Mmax),
                     _scaled(m64.to_np(by[Lr.key]["M"]), ref["P"][Lr.key] + ref["N"][Lr.key], Mmax))
    live_dr = [int((dr != 0).sum()) for dr in ref["dr"]]
    live_d = [int((np.abs(ref["P"][Lr.key] - ref["N"][Lr.key]) > 0).sum()) for Lr in m64.layers]
    live_m = [int(((ref["P"][Lr.key] + ref["N"][Lr.key]) > 0).sum()) for Lr in m64.layers]
    inactive = sum(int((~(R_["s"] > 0)).sum()) for R_ in recs_ref)
    say(f"    참조의 층별 Δr≠0 {live_dr} · D≠0 {live_d} · M>0 {live_m} · 비활성 (표본·뉴런) {inactive} (모든 층에서 0 이 아니어야 의미가 있다)")
    check("두 채널 전달: P·N 경로별 반복문 (양수 간선 유지·음수 간선 교환) = D·M 행렬식 — 여러 층·부호 있는 입력·비활성 뉴런·전부 0 인 표본",
          dm_err < 1e-12 and all(live_d) and all(live_m) and inactive > 0, f"최대 차 / 층 최대 M = {dm_err:.1e}")
    worst = max(_scaled(a, b, np.abs(dr).max() + 1e-300) for a, b, dr in zip(r_after, r_ref, ref["dr"]))
    check("층 역순·행 블록 제자리 갱신 = 순방향 당시 값으로 모든 Δr = η·n_in·w0·F·U 를 먼저 계산해 적용 (모든 층에서 Δr ≠ 0)",
          worst < 1e-10 and all(live_dr), f"r 차 / 층 최대 |Δr| = {worst:.1e}")
    nz_l4 = int((r_after[0] != r_before[0]).sum())
    check("교정이 V1/L4 에 해당하는 첫 층 (LGN 입력 간선) 까지 도달해 그 간선을 갱신한다", nz_l4 > 0, f"바뀐 r {nz_l4} / {m64.layers[0].edges}")
    pv = max(abs(pr64[Lr.key]["V_total"] - ref["V"][li].sum()) / max(1e-300, ref["V"][li].sum()) for li, Lr in enumerate(m64.layers))
    pj = max(abs(pr64[Lr.key]["J_total"] - ref["J"][li].sum()) / max(1e-300, ref["V"][li].sum()) for li, Lr in enumerate(m64.layers))
    pu = max(abs(pr64[Lr.key]["U_abs_total"] - np.abs(ref["U"][li]).sum()) / max(1e-300, ref["V"][li].sum()) for li, Lr in enumerate(m64.layers))
    cnt = all(pr64[Lr.key]["V_pos"] == int((ref["V"][li] > 0).sum()) and pr64[Lr.key]["no_signal"] == int((ref["V"][li] == 0).sum())
              for li, Lr in enumerate(m64.layers))
    sums_ok = all(pr64[Lr.key]["path_cancel_ratio"] is None or abs(pr64[Lr.key]["path_cancel_ratio"] + pr64[Lr.key]["sample_cancel_ratio"]
                                                                   - pr64[Lr.key]["total_cancel_ratio"]) < 1e-12 for Lr in m64.layers)
    check("진단: ΣV·ΣJ·Σ|U|·V>0·무신호 수 = 반복문 참조 · 경로 상쇄 + 표본 간 상쇄 = 1 − Σ|U|/ΣV", pv < 1e-12 and pj < 1e-12 and pu < 1e-12 and cnt
          and sums_ok, f"ΣV {pv:.1e} · ΣJ {pj:.1e} · Σ|U| {pu:.1e}")
    cons = 0.0
    for li in range(1, len(m64.layers)):
        Lr, Ld = m64.layers[li], m64.layers[li - 1]
        LMj = m64.to_np(by[Lr.key]["LM"]) * ref["S_pos"][Lr.key]
        cons = max(cons, _rel(m64.to_np(by[Ld.key]["M"]).sum(axis=1), LMj.sum(axis=1)))
    dmax = max(float((np.abs(m64.to_np(c_["D"])) - m64.to_np(c_["M"])).max()) for c_ in col)
    check("표본마다 Σ_i M_prev_i = Σ_{j: S_j>0} L_M_j (전달 총량 보존) · 모든 층 |D| ≤ M", cons < 1e-12 and dmax <= 0.0,
          f"보존 상대 차 {cons:.1e} · 최대 |D| − M {dmax:.1e}")
    ell_by = {c_["layer"]: (m64.to_np(c_["LD"]), m64.to_np(c_["LM"])) for c_ in col}
    dw_formula = dw_ideal = 0.0
    rep = max(abs(L.n_in * L.w0_abs ** 2 - 1.0) for L in m64.layers + real)
    for li, L in enumerate(m64.layers):
        LD_, LM_ = ell_by[L.key]
        X_ = recs_ref[li]["x"]
        U_, V_ = LD_.T @ X_ / B, LM_.T @ np.abs(X_) / B
        F_ = np.where(V_ > 0, 0.5 + 0.5 * np.minimum(np.abs(U_) / np.where(V_ > 0, V_, 1.0), 1.0), 0.0)
        unclipped = (r_ref[li] == r_before[li] + ref["dr"][li])
        dw = (_W_ref(m64, li) - w_before[li])[unclipped]
        dw_formula = max(dw_formula, _rel(dw, (eta * L.n_in * L.w0_abs ** 2 * F_ * U_)[unclipped]))
        dw_ideal = max(dw_ideal, _rel(dw, (eta * F_ * U_)[unclipped]))
    check("보정식: 클리핑 전 실제 Δw = w0·Δr = η_edge·n_in·w0²·F·U = η_edge·F·U (w0·n_in 중복 없음, F 는 한 번)",
          dw_formula < 1e-10 and dw_ideal < 3.0 * rep + 1e-10,
          f"식 그대로 {dw_formula:.1e} · η·F·U 와 {dw_ideal:.1e} (|w0| = float32(1/√n_in) 라서 |n_in·w0² − 1| ≤ {rep:.1e})")

    # 마지막 짧은 배치 (표본 3 개): 평균은 실제 배치 크기로
    m_s = _tiny_model(torch.float64)
    _set_random_r(m_s, np.random.default_rng(3))
    xs3 = x0[[0, 3, 4]]
    _hs3, recs3 = _ref_forward(m_s, xs3)
    ht3, rc3 = m_s.forward(m_s._t(xs3), record=True)
    rl3 = dual_head_rule(m_s.H, m_s.to_np(ht3).astype(np.float64), np.array([2, 0, 1]))
    ref3 = _ref_dual(m_s, recs3, (rl3["M_IT"] + rl3["D_IT"]) / 2, (rl3["M_IT"] - rl3["D_IT"]) / 2, eta)
    rb3 = [m_s.to_np(r).copy() for r in m_s.r]
    m_s.backward_update(rc3, m_s._t(rl3["D_IT"]), m_s._t(rl3["M_IT"]), eta, 3)
    w3 = max(_scaled(m_s.to_np(m_s.r[li]), np.clip(rb3[li] + ref3["dr"][li], m_s.r_lo, m_s.r_hi), np.abs(ref3["dr"][li]).max() + 1e-300)
             for li in range(len(m_s.layers)))
    check("마지막 짧은 배치 (B = 3): U·V 를 실제 배치 크기로 평균한 참조와 같다", w3 < 1e-10, f"r 차 / 층 최대 |Δr| = {w3:.1e}")

    # 블록 크기 불변 · 진단 경로 (조각 갱신) 와 일반 경로가 같다 · 전달은 갱신 (F·η) 과 무관
    m_a, m_b, m_c, m_e = (_tiny_model(torch.float64) for _ in range(4))
    for mm in (m_a, m_b, m_c, m_e):
        _set_random_r(mm, np.random.default_rng(3))
    m_b.block_elems = 1
    outs = []
    for mm, use_probe, et in ((m_a, False, eta), (m_b, False, eta), (m_c, True, eta), (m_e, False, 0.0)):
        ht, rc = mm.forward(mm._t(x0), record=True)
        cl: list[dict[str, Any]] = []
        mm.backward_update(rc, mm._t(D_top), mm._t(M_top), et, B, probe={} if use_probe else None, collect=cl)
        outs.append(([mm.to_np(r) for r in mm.r], [(mm.to_np(c_["D"]), mm.to_np(c_["M"])) for c_ in cl], mm.to_np(ht)))
    bw = max([_rel(a, b) for a, b in zip(outs[0][0], outs[1][0])] + [_rel(a[0], b[0]) + _rel(a[1], b[1]) for a, b in zip(outs[0][1], outs[1][1])])
    check("블록 크기 불변: 한 행씩 나눠도 층 전체와 같다 (float64, r·D·M)", bw < 1e-13 and len(m_b.blocks(m_b.layers[1])) == m_b.layers[1].n_out,
          f"최대 상대 차 {bw:.1e}")
    same_probe = all(np.array_equal(a, b) for a, b in zip(outs[0][0], outs[2][0]))
    same_dm = all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(outs[0][1], outs[3][1]))
    check("진단 배치 (조각 단위 r 갱신) 와 일반 배치의 r 이 비트 단위로 같다 · η = 0 이어도 D·M 전달이 비트 단위로 같다 (F·갱신이 전달에 끼지 않는다)",
          same_probe and same_dm and all(np.array_equal(r, np.asarray(rb)) for r, rb in zip(outs[3][0], r_before)))

    # 일반 X·W (양수·음수·0·극소 · 부호 있는 입력 · 전부 0 인 행 · D = 0 이고 M > 0 인 행 · M = 0 인 행) 의 두 채널 행렬식 = 경로별 반복문
    Xg = rng.normal(0, 1, (5, 9))
    Xg[0, :3] = 0.0
    Xg[1] *= 1e-30
    Xg[2, 4] = -1e-35
    Xg[3] = 0.0
    Wg = rng.normal(0, 1, (6, 9))
    Wg[0, :] = 0.0
    Wg[1, 2] = 0.0
    Wg[2, 5] = 1e-40
    Wg[3] *= -1e-20
    LMg = np.abs(rng.normal(0, 1, (5, 6)))
    LDg = LMg * rng.uniform(-1, 1, (5, 6))
    LDg[:, 1] = 0.0                                                        # P = N > 0 (D = 0, M > 0)
    LMg[:, 4] = 0.0
    LDg[:, 4] = 0.0                                                        # M = 0
    Pg, Ng = _ref_route(Wg, Xg, (LMg + LDg) / 2, (LMg - LDg) / 2)
    d64, mm64 = (t.numpy() for t in dual_trace_rows(torch.from_numpy(Xg), torch.from_numpy(Wg), torch.from_numpy(LDg), torch.from_numpy(LMg), rows=2))
    d32, mm32 = (t.numpy() for t in dual_trace_rows(*(torch.from_numpy(a.astype(np.float32)) for a in (Xg, Wg, LDg, LMg))))
    sc = np.maximum((Pg + Ng).max(axis=1, keepdims=True), 1e-300)
    ok_g = (np.abs(d64 - (Pg - Ng)) / sc).max() < 1e-12 and (np.abs(mm64 - (Pg + Ng)) / sc).max() < 1e-12 and np.isfinite(d32).all() \
        and np.isfinite(mm32).all() and (np.abs(d32 - (Pg - Ng)) / sc).max() < 1e-5 and (np.abs(mm32 - (Pg + Ng)) / sc).max() < 1e-5 \
        and not d64[3].any() and not mm64[3].any() and bool((np.abs(d64) <= mm64).all())
    check("임의 X·W (양수·음수·0·극소 · 전부 0 인 행 · D = 0 행 · M = 0 행) 의 두 채널 행렬식 = 경로별 반복문 (float64 · float32)", ok_g,
          f"float64 D {float((np.abs(d64 - (Pg - Ng)) / sc).max()):.1e} · float32 M {float((np.abs(mm32 - (Pg + Ng)) / sc).max()):.1e}")
    # 극소 규모 입력 (1e-36): float32 에서도 넘침 없이 float64 와 같다
    m32 = _tiny_model(torch.float32, thr_zero=True)
    _set_random_r(m32, np.random.default_rng(3))
    m64z = _tiny_model(torch.float64, thr_zero=True)
    _set_random_r(m64z, np.random.default_rng(3))
    xt = np.random.default_rng(9).uniform(0.1, 1.0, (3, 7)) * 1e-36
    dz = []
    for mm in (m32, m64z):
        ht, rc = mm.forward(mm._t(xt), record=True)
        rl = dual_head_rule(mm.H, mm.to_np(ht).astype(np.float64) * 1e36, np.array([0, 1, 2]))
        cl = []
        mm.backward_update(rc, mm._t(rl["D_IT"]), mm._t(rl["M_IT"]), 0.0, 3, collect=cl)
        dz.append([np.concatenate([mm.to_np(c_["D"]).ravel(), mm.to_np(c_["M"]).ravel()]).astype(np.float64) for c_ in cl])
    fin = all(np.isfinite(a).all() for a in dz[0])
    z32 = max(float(np.abs(a - b).max() / max(1e-30, np.abs(b).max())) for a, b in zip(dz[0], dz[1]))
    check("극소 입력 (1e-36): 표본별 최대값으로 나눈 X̃ → float32 에서도 D·M 이 넘침 없이 float64 와 같다", fin and z32 < 1e-4, f"상대 차 {z32:.1e}")

    # ---- F. 두 채널의 규칙 (양수 유지 · 음수 교환 · 두 번 교환은 복원 · D = 0 이어도 M 유지 · M = 0 이면 수정 0)
    one1 = torch.ones((1, 1), dtype=torch.float64)
    Dv, Mv = torch.tensor([[0.5]], dtype=torch.float64), torch.tensor([[0.9]], dtype=torch.float64)   # P = 0.7, N = 0.2
    dpos, mpos = dual_trace_rows(one1, one1, Dv, Mv)
    dneg, mneg = dual_trace_rows(one1, -one1, Dv, Mv)
    dneg2, mneg2 = dual_trace_rows(one1, -one1, dneg, mneg)
    pn = [((float(m_) + float(d_)) / 2, (float(m_) - float(d_)) / 2) for d_, m_ in ((dpos, mpos), (dneg, mneg), (dneg2, mneg2))]
    check("양수 간선은 (P, N) 유지 · 음수 간선은 교환 · 연속 두 음수 간선은 원래 순서 복원", np.allclose(pn[0], (0.7, 0.2), atol=1e-15)
          and np.allclose(pn[1], (0.2, 0.7), atol=1e-15) and np.allclose(pn[2], (0.7, 0.2), atol=1e-15), f"{[tuple(round(v, 3) for v in p) for p in pn]}")
    m_z = _tiny_model(torch.float64)
    _set_random_r(m_z, np.random.default_rng(3))
    _hz, rcz = m_z.forward(m_z._t(x0), record=True)
    clz: list[dict[str, Any]] = []
    prz: dict[str, Any] = {}
    rbz = [m_z.to_np(r).copy() for r in m_z.r]
    m_z.backward_update(rcz, m_z._t(np.zeros_like(D_top)), m_z._t(np.ones_like(M_top)), 0.5, B, probe=prz, collect=clz)
    alive = all(float(m_z.to_np(c_["M"]).max()) > 0 and not m_z.to_np(c_["D"]).any() for c_ in clz)
    unchanged = all(np.array_equal(m_z.to_np(r), rb) for r, rb in zip(m_z.r, rbz))
    fc = sum(prz[Lr.key]["full_conflict_edges"] for Lr in m_z.layers)
    check("P = N > 0 (D = 0): 활성·유효한 행에서 M 이 모든 층까지 살아 있고, 간선은 완전 충돌 (V > 0 · U = 0) 로 수정 0 (무신호 아님)",
          alive and unchanged and fc > 0 and all(prz[Lr.key]["V_pos"] > 0 for Lr in m_z.layers), f"완전 충돌 간선 {fc}")
    m_0 = _tiny_model(torch.float64)
    _h0, rc0 = m_0.forward(m_0._t(x0), record=True)
    pr0: dict[str, Any] = {}
    m_0.backward_update(rc0, m_0._t(np.zeros_like(D_top)), m_0._t(np.zeros_like(M_top)), 0.5, B, probe=pr0)
    check("M = 0 이면 수정 0: 모든 간선이 무신호 (V = 0) · 충돌 통계 미정 · r 그대로",
          all(not r.any() for r in (m_0.to_np(r_) for r_ in m_0.r)) and all(pr0[Lr.key]["no_signal"] == Lr.edges and pr0[Lr.key]["F_mean"] is None
                                                                           and pr0[Lr.key]["path_cancel_ratio"] is None for Lr in m_0.layers))

    # ---- G. 출력층: 예시 · 네 방향 · 배치 내 충돌 · 0 경계 · 빈 행
    d2, m2 = head_route(np.array([[0.6, -0.6]]), np.array([[1.0, 1.0], [1.0, -1.0]]), np.array([[[0.75, 0.25], [0.75, 0.25]]]))
    check("출력층 예시: δ = (+0.6, −0.6), R 두 행 (0.75, 0.25), H 부호 (+,+)·(+,−) → D_IT = (0, 0.3), M_IT = (0.9, 0.3)",
          np.allclose(d2, [[0.0, 0.3]], atol=1e-15) and np.allclose(m2, [[0.9, 0.3]], atol=1e-15), f"D_IT {d2.round(6).tolist()} · M_IT {m2.round(6).tolist()}")
    Hs = np.array([[0.5, -0.4, 0.3, -0.2], [0.6, -0.5, 0.2, -0.1], [-0.3, 0.4, -0.2, 0.0]])
    hs = np.array([[1.0, 2.0, 0.5, 1.5]])
    r1 = dual_head_rule(Hs, hs, np.array([0]))
    g1 = r1["F"] * r1["U_H"]
    tgt, wr = g1[0], g1[1:]
    dirs = (tgt[[0, 2]] > 0).all() and (tgt[[1, 3]] > 0).all() and (wr[Hs[1:] < 0] < 0).all() and (wr[Hs[1:] > 0] < 0).all()
    Hn, _st = apply_head(Hs, 0.01 * g1)
    grow = (np.abs(Hn[0, [0, 2]]) > np.abs(Hs[0, [0, 2]])).all() and (np.abs(Hn[0, [1, 3]]) < np.abs(Hs[0, [1, 3]])).all() \
        and (np.abs(Hn[1:][Hs[1:] < 0]) > np.abs(Hs[1:][Hs[1:] < 0])).all() and (np.abs(Hn[1:][Hs[1:] > 0]) < np.abs(Hs[1:][Hs[1:] > 0])).all()
    check("출력층 네 방향 (한 표본, F = 1): 정답 양수·오답 음수는 |H| 증가, 정답 음수·오답 양수는 |H| 감소 · sign(H) 를 다시 곱하지 않는다",
          dirs and grow and np.allclose(r1["F"][r1["V_pos"]], 1.0))
    hb = np.array([[1.0, 2.0, 0.5, 1.5], [1.0, 2.0, 0.5, 1.5]])
    rb_ = dual_head_rule(Hs, hb, np.array([0, 1]))
    Fexp = np.where(rb_["V_H"] > 0, 0.5 + 0.5 * np.minimum(np.abs(rb_["U_H"]) / np.where(rb_["V_H"] > 0, rb_["V_H"], 1.0), 1.0), 0.0)
    conflict_rows = (rb_["F"][:2] < 1.0 - 1e-9).all()
    check("출력층 배치 내 충돌: 두 표본이 같은 H 에 반대 방향을 요구하면 F < 1 (간선별 배치 집계 뒤 F = 0.5 + 0.5·|U_H|/V_H 한 번)",
          conflict_rows and _rel(rb_["F"], Fexp) < 1e-15, f"F (클래스 0·1) 범위 {float(rb_['F'][:2].min()):.4f}~{float(rb_['F'][:2].max()):.4f}")
    Hz, stopped = apply_head(Hs, 100.0 * g1)
    check("0 경계: 약화로 부호를 넘으려는 H 는 0 에서 멈추고, 0 인 H 는 0 으로 남는다", stopped > 0 and Hz[2, 3] == 0.0
          and not ((np.sign(Hz) != np.sign(Hs)) & (Hz != 0)).any() and bool((Hz[np.sign(Hs) != np.sign(Hz)] == 0).all()), f"0 에서 멈춘 수 {stopped}")
    rz = dual_head_rule(Hz, hs, np.array([0]))
    Hz2, _s2 = apply_head(Hz, 100.0 * rz["F"] * rz["U_H"])
    check("한 번 0 이 된 H 는 그 뒤에도 0 (R = 0 이라 전달·요청 모두 0)", bool((Hz2[Hz == 0] == 0).all()) and not rz["R"][0][Hz == 0].any())
    r0 = dual_head_rule(Hs, np.zeros((1, 4)), np.array([1]))
    check("빈 입력 행 (h = 0): S = 0 → R = 0, D_IT·M_IT·U_H·V_H = 0, F = 0 (무신호), NaN 없음", not r0["R"].any() and not r0["D_IT"].any()
          and not r0["M_IT"].any() and not r0["U_H"].any() and not r0["V_H"].any() and not r0["F"].any() and np.isfinite(r0["R"]).all())

    # ---- H. 간선 충돌 규칙 F (모델의 실제 갱신 경로, 간선 하나)
    Fa, _c, _p = conflict_factor(np.array([0.01, 0.01, -0.01, -0.01, 0.0, 0.0]), np.array([0.01, 1.01, 0.01, 1.01, 1.0, 0.0]))
    FU = Fa * np.array([0.01, 0.01, -0.01, -0.01, 0.0, 0.0])
    check("F 예시: (U, V) = (0.01, 0.01) → F·U = 0.01 · (0.01, 1.01) → 0.005049505 · 반대 부호는 대칭 · V > 0·U = 0 → F 0.5·수정 0 · V = 0 → F 0",
          abs(FU[0] - 0.01) < 1e-15 and abs(FU[1] - 0.01 * (0.5 + 0.5 * 0.01 / 1.01)) < 1e-15 and abs(FU[1] - 0.005049505) < 1e-9
          and FU[2] == -FU[0] and FU[3] == -FU[1] and Fa[4] == 0.5 and FU[4] == 0.0 and Fa[5] == 0.0, f"F·U = {[float(f'{v:.9g}') for v in FU]}")
    dr_a, _pa = _unit_update([0.01], [0.01])
    dr_b, _pb = _unit_update([0.01], [1.01])
    dr_c, _pc = _unit_update([-0.01], [0.01])
    dr_d, _pd = _unit_update([-0.01], [1.01])
    check("간선 갱신 (η = 1, n_in = 1, w0 = +1): (P, N) = (0.01, 0) → Δr 0.01 · (0.51, 0.50) → 0.005049505 · 반대 부호 대칭",
          abs(dr_a - 0.01) < 1e-15 and abs(dr_b - 0.01 * (0.5 + 0.5 * 0.01 / 1.01)) < 1e-15 and dr_c == -dr_a and dr_d == -dr_b,
          f"{dr_a:.9g} · {dr_b:.9g} · {dr_c:.9g} · {dr_d:.9g}")
    dr_e, pe = _unit_update([1.0, -1.0], [1.0, 1.0])
    dr_f, pf = _unit_update([0.0], [1.0])
    dr_g, pg = _unit_update([0.0], [0.0])
    check("표본 간 상쇄: 두 표본이 +1·−1 → U = 0, V = 1, J = 1 (표본 간 상쇄 1, 경로 상쇄 0) · 완전 충돌 1 · 수정 0",
          dr_e == 0.0 and pe["V_total"] == 1.0 and pe["J_total"] == 1.0 and pe["U_abs_total"] == 0.0 and pe["sample_cancel_ratio"] == 1.0
          and pe["path_cancel_ratio"] == 0.0 and pe["full_conflict_edges"] == 1 and pe["no_signal"] == 0)
    check("경로 상쇄: 한 표본 안 P = N = 0.5 → U = 0, V = 1, J = 0 (경로 상쇄 1, 표본 간 상쇄 0) · 완전 충돌 1 · 수정 0",
          dr_f == 0.0 and pf["V_total"] == 1.0 and pf["J_total"] == 0.0 and pf["path_cancel_ratio"] == 1.0 and pf["sample_cancel_ratio"] == 0.0
          and pf["full_conflict_edges"] == 1 and pf["no_signal"] == 0)
    check("V = 0 과 V > 0·U = 0 의 구별: M = 0 이면 무신호 1 · 완전 충돌 0 · F·비율 미정", dr_g == 0.0 and pg["no_signal"] == 1 and pg["V_pos"] == 0
          and pg["full_conflict_edges"] == 0 and pg["F_mean"] is None and pg["total_cancel_ratio"] is None)
    dr_h, _ph = _unit_update([0.5, 0.1], [1.0, 0.3])
    Ub, Vb = 0.3, 0.65
    batch_once = Ub * (0.5 + 0.5 * Ub / Vb)
    per_sample = (0.5 * (0.5 + 0.5 * 0.5) + 0.1 * (0.5 + 0.5 * (0.1 / 0.3))) / 2
    double = per_sample * (0.5 + 0.5 * per_sample / Vb)
    check("F 는 간선마다 배치 집계 뒤 한 번: Δr = F(U, V)·U (표본별 F 를 먼저 곱한 값·이중 감쇠와 다르다)",
          abs(dr_h - batch_once) < 1e-15 and abs(dr_h - per_sample) > 1e-4 and abs(dr_h - double) > 1e-4,
          f"배치 {batch_once:.6f} · 표본별 먼저 {per_sample:.6f} · 이중 {double:.6f} · 실제 {dr_h:.6f}")

    # ---- I. 아주 작은 순교정: M = 1, D = 1e-12 에서 D 가 독립적으로 전달된다 · r 변화와 float32 실제 w 변화는 따로
    m32t = _tiny_model(torch.float32, seed=9, thr_zero=True)
    m64t = _tiny_model(torch.float64, seed=9, thr_zero=True)
    xs_e = np.random.default_rng(12).uniform(0.0, 1.0, (4, 7))
    outs_t, prt = [], {}
    for mm in (m32t, m64t):
        _ht, rct = mm.forward(mm._t(xs_e), record=True)
        clt: list[dict[str, Any]] = []
        n_it = mm.layers[-1].n_out
        mm.backward_update(rct, mm._t(np.full((4, n_it), 1e-12)), mm._t(np.ones((4, n_it))), 0.001, 4, probe=prt if mm is m32t else None, collect=clt)
        outs_t.append({c_["layer"]: (mm.to_np(c_["D"]).astype(np.float64), mm.to_np(c_["M"]).astype(np.float64)) for c_ in clt})
    d_rel = max(_scaled(outs_t[0][k][0], outs_t[1][k][0], outs_t[1][k][0]) for k in outs_t[1])
    first = m32t.layers[0].key
    naive = float(np.float32((np.float32(1.0) + np.float32(1e-12)) / np.float32(2.0)) - np.float32((np.float32(1.0) - np.float32(1e-12)) / np.float32(2.0)))
    check("M = 1, D = 1e-12: D 가 M 과 따로 모든 층에 전달된다 (float32 = float64 참조, 첫 층에서도 D ≠ 0) — P − N 으로 다시 빼면 float32 에서 0",
          d_rel < 1e-4 and bool((outs_t[0][first][0] != 0).any()) and float(outs_t[0][first][1].max()) > 0 and naive == 0.0,
          f"D 상대 차 {d_rel:.1e} · 첫 층 |D| 최대 {float(np.abs(outs_t[0][first][0]).max()):.2e} · M 최대 {float(outs_t[0][first][1].max()):.3g}")
    rch = sum(v["r_changed"] for v in prt.values())
    wch = sum(v["w_changed"] for v in prt.values())
    rs_t = m32t.r_summary()
    m_big = _tiny_model(torch.float32, seed=9, thr_zero=True)
    _hb, rcb = m_big.forward(m_big._t(xs_e), record=True)
    prb: dict[str, Any] = {}
    nb_it = m_big.layers[-1].n_out
    m_big.backward_update(rcb, m_big._t(np.ones((4, nb_it))), m_big._t(np.ones((4, nb_it))), 0.05, 4, probe=prb)
    check("아주 작은 Δr: 후보 ≠ 0 · r 변경은 있어도 float32 실제 w (= (1 + r)·|w0|) 는 그대로 — 두 지표를 따로 센다 (큰 교정에서는 w 도 바뀐다)",
          rch > 0 and wch == 0 and sum(v["r_nonzero_frac"] for v in rs_t.values()) > 0 and sum(v["w_changed_frac"] for v in rs_t.values()) == 0
          and sum(v["w_changed"] for v in prb.values()) > 0, f"r 바뀜 {rch} · 실제 w 바뀜 {wch} / 큰 교정 실제 w {sum(v['w_changed'] for v in prb.values())}")

    # ---- J. 저장·복원 · 다른 형식 거부
    tmp = Path(tempfile.mkdtemp(prefix="v20_selftest_"))
    try:
        mA = _tiny_model(torch.float32, k=10)
        _set_random_r(mA, np.random.default_rng(5), 0.7)
        mA.H = mA.H + 0.01
        meta = mA.write_checkpoint(tmp / "ck.npz", {"x": 1})
        mB = _tiny_model(torch.float32, k=10)
        mB.read_checkpoint(tmp / "ck.npz")
        same = all(torch.equal(a, b) for a, b in zip(mA.r, mB.r)) and np.array_equal(mA.H, mB.H)
        xs = np.random.default_rng(6).uniform(-1, 1, (4, 7)).astype(np.float32)
        ys = np.array([1, 5, 9, 0])
        res = []
        for mm in (mA, mB):
            ht, rc = mm.forward(mm._t(xs), record=True)
            rl = dual_head_rule(mm.H, mm.to_np(ht).astype(np.float64), ys)
            mm.backward_update(rc, mm._t(rl["D_IT"]), mm._t(rl["M_IT"]), 0.001, 4)
            res.append((mm.to_np(ht), [mm.to_np(r) for r in mm.r]))
        check("저장·복원: r·H 비트 일치 · 복원 뒤 출력과 다음 배치 (두 채널) 갱신이 같다", same and np.array_equal(res[0][0], res[1][0])
              and all(np.array_equal(a, b) for a, b in zip(res[0][1], res[1][1])), f"checkpoint {fmt_bytes((tmp / 'ck.npz').stat().st_size)}")
        with np.load(tmp / "ck.npz") as z:
            npz_ok = z["r01"].shape == (6, 5) and z["sign00"].dtype == np.uint8 and z["H"].shape == (10, 5)
        mC = FCModel(build_layers(TINY_TABLE), np.ones(mA.layers[-1].end, np.float32), np.zeros(mA.layers[-1].end, np.float32), mA.H0,
                     device=torch.device("cpu"), seed=8, block_elems=1 << 20)
        mC.init_signs()
        try:
            mC.read_checkpoint(tmp / "ck.npz")
            refused = False
        except IntegrityError:
            refused = True
        g_ = globals()
        saved_fmt = g_["CKPT_FORMAT"]
        try:
            g_["CKPT_FORMAT"] = "cortex_v19/checkpoint/1"
            _tiny_model(torch.float32, k=10).write_checkpoint(tmp / "v19.npz", {})
        finally:
            g_["CKPT_FORMAT"] = saved_fmt
        try:
            _tiny_model(torch.float32, k=10).read_checkpoint(tmp / "v19.npz")
            refused19 = False
        except IntegrityError:
            refused19 = True
        check("checkpoint 는 np.load 로도 열리고, 초기화가 다른 모델·v19 형식 checkpoint 는 받지 않는다", npz_ok and refused and refused19
              and meta["params_sha256"] and meta["algorithm"] == ALGORITHM_ID)
        mA.dirty = True
        try:
            mA.write_checkpoint(tmp / "dirty.npz", {})
            no_dirty = False
        except IntegrityError:
            no_dirty = not (tmp / "dirty.npz").exists()
        check("배치 도중 (부분 갱신) 모델은 checkpoint 로 쓰지 않는다", no_dirty)

        lk1, lk2 = RunLock(tmp / "run.lock"), RunLock(tmp / "run.lock")
        first_l, second_l = lk1.acquire(), lk2.acquire()
        lk1.release()
        third_l = lk2.acquire()
        lk2.release()
        (tmp / "last.npz.abc123.tmp").write_bytes(b"x" * 10)
        (tmp / "keep.txt").write_bytes(b"y")
        removed = remove_stale_temp_files(tmp)
        check("실행 폴더 잠금 (두 번째 프로그램은 거절, 풀린 뒤에는 잡힘) · 강제 종료로 남은 임시 파일만 정리",
              first_l and not second_l and third_l and removed == [("last.npz.abc123.tmp", 10)] and (tmp / "keep.txt").is_file())

        # ---- K. 학습 실행기: 연속 = Ctrl+C 이어하기 = 배치 도중 오류 뒤 이어하기 = 메모리 부족 복구 (마지막 배치는 짧다)
        say("    학습 실행기 (작은 구조 · train 44 · dev 16 · test 16 · 배치 8 → 6 배치 (마지막 4) · 2 epoch): 연속 / Ctrl+C / 배치 도중 오류 / 메모리 부족 …")
        S = build_settings(2)
        S["batch_size"] = 8
        S["eval_batch"] = 6
        S["save"] = {"min_seconds": 1e9}
        S["progress"] = {"min_seconds": 1e9}
        drng = np.random.default_rng(21)
        data = {s: (drng.uniform(-0.3, 1.0, (n, 7)).astype(np.float32) * (drng.uniform(0, 1, (n, 7)) < 0.8),
                    drng.integers(0, N_CLASSES, n).astype(np.int64)) for s, n in (("train", 44), ("dev", 16), ("test", 16))}

        def fresh_run(dirp: Path, clock: Any = None, S_: dict[str, Any] | None = None, fault: Any = None) -> Run:
            mm = _tiny_model(torch.float32, seed=9, k=10)                   # 모든 층에 활성 뉴런이 있는 구성 (실제로 학습되는 작은 예)
            mm._fault = fault
            if not (dirp / "config.json").is_file():
                ensure_dir(dirp)
                write_json(dirp / "config.json", {"format": RUN_FORMAT, "algorithm": ALGORITHM_ID, "settings": S_ or S, "created_utc": utc_now(),
                                                  "program_sha256": "self-test", "device": {"device_type": "cpu"},
                                                  "inputs": {"baseline": {"dir": "합성"}, "lgn": {"dir": "합성"}},
                                                  "structure": structure_record(mm.layers, (10, mm.layers[-1].n_out))})
                write_json(dirp / "state.json", {"format": RUN_STATE_FORMAT, "phase": "train", "events": [], "sessions": []})
            return Run(dirp, read_json(dirp / "config.json"), read_json(dirp / "state.json"), model=mm, data=data, clock=clock)

        class Fault:
            def __init__(self, stage: str, at: int, msg: str):
                self.stage, self.at, self.msg, self.n = stage, at, msg, 0

            def __call__(self, stage: str, li: int) -> None:
                if stage == self.stage:
                    self.n += 1
                    if self.n == self.at:
                        raise RuntimeError(self.msg)

        quiet = contextlib.redirect_stdout(io.StringIO())
        with quiet:
            fresh_run(tmp / "cont", _FakeClock()).execute()
            rI = fresh_run(tmp / "intr", _FakeClock(trigger=14))
            try:
                rI.execute()
                intr_ok = False
            except Interrupted:
                intr_ok = True
            st_i = read_json(tmp / "intr" / "state.json")
            fresh_run(tmp / "intr", _FakeClock()).execute()
            rE = fresh_run(tmp / "err", _FakeClock(), fault=Fault("update", 15, "의도한 배치 도중 오류"))
            try:
                rE.execute()
                err_ok = False
            except RuntimeError:
                err_ok = True
            meta_err = read_checkpoint_meta(tmp / "err" / "last.npz")
            seq_before = int(meta_err["state"]["seq"])
            st_e = read_json(tmp / "err" / "state.json")
            fresh_run(tmp / "err", _FakeClock()).execute()
            rO = fresh_run(tmp / "oom", _FakeClock(), fault=Fault("update", 15, "CUDA out of memory (모의)"))
            rO.execute()
            rF = fresh_run(tmp / "oomf", _FakeClock(), fault=Fault("forward", 20, "CUDA out of memory (모의, 순방향)"))
            rF.execute()

        def final(dirp: Path) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
            with np.load(dirp / "last.npz") as z:
                arr = {k: z[k] for k in z.files if k != "__meta__"}
            hist = read_json(dirp / "history.json")["history"]
            keep = [{k: v for k, v in h.items() if not (k.endswith("_s") or k in ("utc", "samples_per_s", "batch_s_mean", "block_elems",
                                                                                       "cuda_peak_allocated_bytes", "cpu_peak_rss_bytes"))} for h in hist]
            return arr, keep, read_json(dirp / "test_result.json")

        A0, H0, T0 = final(tmp / "cont")
        m_ref = _tiny_model(torch.float32, seed=9, k=10)
        moved = [int((A0[f"r{li:02d}"] != 0).sum()) for li in range(len(m_ref.layers))]
        check("학습 실행기의 연속 실행에서 모든 층의 r 과 H 가 실제로 바뀌었다 (아래 이어하기 비교가 의미 있다)",
              all(moved) and not np.array_equal(A0["H"], m_ref.H0), f"층별 r ≠ 0 수 {moved} · ‖ΔH‖ {float(np.linalg.norm(A0['H'] - m_ref.H0)):.3e}")

        def same_as_cont(dirp: Path) -> bool:
            A1, H1, T1 = final(dirp)
            return A0.keys() == A1.keys() and all(np.array_equal(A0[k], A1[k]) for k in A0) and _jn(H0) == _jn(H1) \
                and T0["accuracy"] == T1["accuracy"] and T0["ce"] == T1["ce"] and T0["confusion"] == T1["confusion"]

        check("Ctrl+C 뒤 이어하기 = 연속 실행 (r·H 비트 일치 · epoch 기록·진단 · test)", intr_ok and same_as_cont(tmp / "intr"),
              f"마지막 저장: {where_text(st_i.get('progress') or {})}")
        check("배치 도중 오류: 부분 갱신 모델은 저장하지 않고, 마지막 checkpoint 에서 같은 순서로 이어 가면 연속 실행과 같다",
              err_ok and same_as_cont(tmp / "err") and any("error" in e for e in st_e.get("events", [])),
              f"오류 뒤 last.npz = {where_text(meta_err['state'])} (seq {seq_before})")
        ev_o = read_json(tmp / "oom" / "state.json").get("events", [])
        check("역방향 도중 메모리 부족: 블록을 줄이고 마지막 checkpoint 로 돌아가 다시 → 연속 실행과 같다", same_as_cont(tmp / "oom")
              and any("oom" in e for e in ev_o), f"사건 {len([e for e in ev_o if 'oom' in e])} 번")
        check("순방향 메모리 부족: 아무것도 바꾸기 전이라 같은 배치를 작은 블록으로 다시 → 연속 실행과 같다", same_as_cont(tmp / "oomf"))
        sel = read_json(tmp / "cont" / "selection.json")
        hist_c = read_json(tmp / "cont" / "history.json")["history"]
        pr_c = hist_c[-1].get("probe") or {}
        lay_ok = len(hist_c) == 3 and pr_c.get("batch") == 1 and pr_c.get("batch_n") == 8 \
            and set((pr_c.get("layers") or {}).keys()) == {L.key for L in build_layers(TINY_TABLE)} and (pr_c.get("head") or {}).get("head_V_pos") is not None
        csv_rows = (tmp / "cont" / "layers_by_epoch.csv").read_text(encoding="utf-8").strip().splitlines()
        check("선택 → test 1 회 → 요약 · 진단 (각 epoch 첫 학습 배치: 배치 번호·표본 수 · 층별 + OUT) · 층별 CSV",
              T0["params_sha256"] == sel["params_sha256"] and (tmp / "cont" / "summary_ko.txt").is_file() and lay_ok
              and read_json(tmp / "cont" / "state.json")["phase"] == "done" and len(csv_rows) == 1 + 3 * (len(TINY_TABLE) + 1)
              and T0["format"] == TEST_FORMAT, f"best epoch {sel['best_epoch']} · 마지막 배치 {44 - 5 * 8} 표본")
        stp = read_json(tmp / "cont" / "state.json")
        stp["phase"] = "test"
        write_json(tmp / "cont" / "state.json", stp)
        with contextlib.redirect_stdout(io.StringIO()):
            fresh_run(tmp / "cont", _FakeClock()).execute()
        check("test 결과가 저장된 실행은 이어 가도 test 를 다시 하지 않는다", read_json(tmp / "cont" / "test_result.json")["utc"] == T0["utc"])
        rL = fresh_run(tmp / "lock", _FakeClock())
        try:
            rL.data("test")
            lock_ok = False
        except IntegrityError:
            lock_ok = True
        check("모델 선택 전에는 test 를 열지 않는다", lock_ok)
    finally:
        gc.collect()
        with contextlib.suppress(OSError):
            shutil.rmtree(tmp)
    n_ok = sum(1 for _n, ok, _d in results if ok)
    say(f"\n  자체 검사 {n_ok}/{len(results)} 통과")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
