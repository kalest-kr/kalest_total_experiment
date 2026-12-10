#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
모든 인접 층을 완전연결로 구성하는 MNIST TRACE 실험
cortex_v19_all_layers_fully_connected.py (버전 19.0.0)

[한 조건 · 한 초기화 · 한 seed] 입력 = v14 LGN 캐시의 4,096 값. LGN → V1/L4 → V1/L2 → V1/L3 → V2/L4 → V2/L2 → V2/L3 → V4/L4 →
  V4/L2 → V4/L3 → IT/L4 → IT/L2 → IT/L3 → 숫자 0~9. 각 뉴런은 바로 앞 층의 모든 뉴런에서 입력받는다 (13 개 완전연결 행렬).
  V1·V2·V4·IT 는 단계 이름일 뿐이다. 예전의 방향·곡선·끝점·교차 채널 역할, Gabor 간선 제한, 3×3 마스크, A/B min 결합, 기하 후보,
  고정 풀링·평균, IT 특징군 결합, L2→L3 일대일 연결은 이 모델의 순방향에 없다. 모든 피질 층이 같은 가중합을 계산한다.

    입력 → 출력          입력 수   출력 수     학습 연결 수
    LGN   → V1/L4         4,096    4,096      16,777,216
    V1/L4 → V1/L2         4,096   24,576     100,663,296
    V1/L2 → V1/L3        24,576    6,144     150,994,944
    V1/L3 → V2/L4         6,144    1,536       9,437,184
    V2/L4 → V2/L2         1,536    6,912      10,616,832
    V2/L2 → V2/L3         6,912    6,912      47,775,744
    V2/L3 → V4/L4         6,912    1,728      11,943,936
    V4/L4 → V4/L2         1,728    2,112       3,649,536
    V4/L2 → V4/L3         2,112    2,112       4,460,544
    V4/L3 → IT/L4         2,112      528       1,115,136
    IT/L4 → IT/L2           528      146          77,088
    IT/L2 → IT/L3           146      146          21,316
    IT/L3 → 숫자 0~9        146       10           1,460
    피질 간선 배율 γ 357,532,772 개 + 출력 가중치 H 1,460 개 = 학습 파라미터 357,534,232 개 (시작 전에 모양·합계를 검증한다)

[이번 설계에서 함께 바꾼 두 가지 — 결과를 해석할 때 연결 확대와 함께 달라졌다는 점을 기억한다]
  ① L6 비교 범위: L2·L3 의 g 는 같은 층의 자기 자신을 뺀 모든 뉴런의 평균과 비교한다 (예전: 격자 이웃).
       μ_j = (Σ_m a_m − a_j)/(n_out − 1),  g_j = clip(1 + 0.25·(a_j/(μ_j + 1e−6) − 1), 0.5, 2.0)   (L4 는 g = 1, n_out = 1 이면 g = 1)
       행 블록으로 계산해도 분모는 층 전체 기준이다. 10 개 클래스 확률에는 적용하지 않는다.
  ② 입력 수 보정: Δr_ji = η_edge·n_in·w0_ji·mean_batch(ℓ_j·x_i). w0 = ±1/√n_in 이므로 실제 가중치 변화는
       Δw = w0·Δr = η_edge·n_in·w0²·mean(ℓ·x) = η_edge·mean(ℓ·x) — 초기 가중치가 작다는 이유로 수정량이 1/n_in 로 더 줄지 않게 한
       명시적 학습량 변경이다 (w0 나 n_in 을 두 번 곱하지 않는다).

[피질 순방향] 층마다 행렬은 [출력 수, 입력 수].  w0_ji = s_ji/√n_in (s = ±1, 독립 부호), r = 0 에서 시작, γ = 1 + r, w = w0·γ
  u_j = Σ_i w_ji·x_i,  s_j = max(0, u_j − θ_j),  a_j = q_j·s_j,  h_j = g_j·a_j.   q·θ 는 frozen_stem.npz 의 층별 구간 (고정), 학습은 γ.
  부호 s_ji 는 seed 20251011 에서 (층 번호, 출력 행) 마다 따로 만든 PCG64 흐름으로 뽑는다 → 계산 블록 크기와 무관하게 같은 행렬.

[출력층 — 네 가지 강화·약화] 출력 가중치 H (10 × 146) 는 frozen_stem.npz 의 W0 에서 시작, 편향 0.
  z = H·h, p = softmax(z), δ_k = 1[k=y] − p_k, c_ki = H_ki·h_i, S_k = Σ_i |c_ki|,
  R_ki = |c_ki|/S_k (S_k > 0 이고 δ_k ≠ 0), 그 밖에는 0,  ΔH_ki = η_head·mean_batch(δ_k·h_i·R_ki),  d_i = Σ_k δ_k·sign(H_ki)·R_ki
  → 정답의 양수 연결·오답의 음수 연결은 절댓값이 커지고, 정답의 음수 연결·오답의 양수 연결은 절댓값이 줄어든다.
    이미 맞힌 표본과 아홉 오답 노드도 계산한다. 배치의 순수정량을 더할 때 약화로 부호를 넘으려는 H 는 0 에서 멈추고, 0 인 H 는 0 으로 남는다.
  CE = −log p_y 는 안정적인 log-softmax 로 기록한다.

[전체 층 TRACE] IT/L3 에서 시작해 V1/L4 로 들어오는 간선까지 갱신하고 LGN (저장된 입력값) 에서 멈춘다.
  ℓ_j = d_j·q_j·g_j·1[s_j > 0] (순방향 때의 g 를 그대로 쓰고 L6 평균의 미분은 더하지 않는다. 숨은 층에 정답·오답 마스크를 다시 쓰지 않는다)
  S_j = Σ_i |w_ji·x_i|,  T_ji = |w_ji·x_i|/S_j (S_j > 0, 아니면 0),  d_prev_i = Σ_j sign(w_ji)·T_ji·ℓ_j
  행렬식: S = |X̃|·|w|ᵀ, F = ℓ/S (S = 0 → 0), d_prev = |X̃| ⊙ (F·w)  (X̃ = 표본마다 |X| 를 그 최대값으로 나눈 값 — 비율은 같고
          극소 입력에서 나눗셈이 넘치지 않는다; 배율 갱신에는 실제 X 를 쓴다),  배율 갱신용 배치 합 = ℓᵀ·X
  r_new = clip(r + Δr, −0.95, 3.0) → γ ∈ [0.05, 4] 라서 피질 가중치의 초기 부호는 바뀌지 않는다.
  한 배치: 순방향 한 번 (모든 층의 입력·활성·g 보관) → 갱신 전 H 로 출력층 교정 → 층을 역순으로, 층 안에서는 출력행 블록마다
  [갱신 전 w 로 분모·앞층 교정 기여를 먼저 더한 뒤 그 블록의 r 을 갱신]. 아래층 교정이 완성되기 전에 아래층을 바꾸지 않는다 → H 적용.
  기본 η_head = 0.01, η_edge = 0.001, batch 16 (마지막 배치는 실제 표본 수로 평균), 최대 10 epoch. 정확한 역전파·autograd·Adam·모멘텀·
  weight decay·보조 손실·학습률 탐색은 없다.

[메모리] r (float32) 한 벌 약 1.332 GiB, 초기 부호 (int8) 약 0.333 GiB 가 장치에 상주한다. 유효 w 는 지금 필요한 출력행 블록만 만든다.
  최대 행렬 [6,144 × 24,576] 은 float32 576 MiB. 행 블록 크기는 실제 여유 메모리 (CUDA: mem_get_info, CPU: 사용 가능 RAM) 로 정하고,
  메모리 부족 (OOM) 이면 블록을 줄여 마지막 일관된 상태 (갱신 전이면 그 배치, 갱신 도중이면 마지막 checkpoint) 에서 다시 한다.
  뉴런 수는 줄이지 않는다. checkpoint 한 개는 약 1.48 GB (r·부호·H·상태) 이므로 결과 폴더에 약 4.5 GB 여유가 필요하다 (last·best·임시).

[필수 패키지] — 자동으로 설치하지 않는다
  Python 3.10 이상 · NumPy · PyTorch (CUDA 판이면 GPU, 아니면 CPU float32 행렬곱)
      pip install numpy
      PyTorch: https://pytorch.org 설치 안내에서 자기 환경 (CPU / CUDA) 명령을 고른다. 예) pip install torch
  Matplotlib·Pillow·MNIST 원본·예전 프로그램은 필요 없다. 인터넷에 연결하지 않는다.

[입력] 읽기만 한다 (시작 화면에서 위치를 바꿀 수 있다)
  1) 초기값·분할 (v12 run 폴더): config.json · frozen_stem.npz (q·threshold 56,948 · W0 (10,146)) · split_ids.npz · cache_manifest.json
     기본 C:\\Users\\ginok\\PyCharmMiscProject\\runs_v12\\run_20261123_043527
  2) LGN 캐시 (v14 run 의 cache 폴더): cache_manifest_v14.json · lgn_train.npy · lgn_dev.npy · lgn_test.npy (행당 float32 4,096)
     기본 C:\\Users\\ginok\\PyCharmMiscProject\\runs_v14\\run_20261202_212654\\cache
     같은 폴더의 v1l3_*·v2l3_* (예전 V1·V2 출력) 와 예전 학습 완료 모델은 쓰지 않는다. 캐시를 다시 만들거나 내려받지 않는다.
  표본 순서·모양·형·파일 정보가 manifest·split_ids 와 맞지 않으면 파일 이름과 이유를 보이고 멈춘다. test 본문·레이블은 모델 선택 뒤에 연다.

[PyCharm 에서 실행] 이 파일을 열고 Run → 메뉴 1 (Enter) → 두 입력 경로 (Enter = 그대로) → epoch 예산 (Enter = 10)
  → 입력 확인 → 학습 → dev 로 epoch 선택 (정확도 최대 → CE 최소 → 이른 epoch; epoch 0 = 학습 전 기준값) → test 1 회 → 결과 경로 출력.
  명령 줄 (보조): python cortex_v19_all_layers_fully_connected.py [--baseline <폴더>] [--lgn <폴더>] [--epochs N] [--device auto|cpu|cuda] [--yes] [--new]

[중단과 재개] Ctrl+C 한 번: 진행 중 배치를 끝까지 적용한 뒤 저장하고 멈춘다 (두 번: 즉시 멈춤 — 마지막 저장 지점은 그대로).
  학습 전 초기 모델과 다음 표본 위치를 먼저 저장한다. 배치 도중 오류가 나면 부분 갱신된 모델은 저장하지 않고, 마지막으로 저장한
  완성 배치 상태로 돌아가 같은 표본 순서로 다시 한다. 다시 Run → 메뉴 1 → 같은 입력이면 이어 갈지 묻는다 (Enter = 이어 가기).
  소스·설정·초기화·구조·입력·장치가 같은 실행만 이어 간다. 완료한 test 는 저장된 결과를 쓴다.

[결과] 이 .py 옆 runs_v19/run_<날짜_시각>/
  config.json (13 개 행렬 모양·연결 수, 초기화 seed·층별 난수 흐름, 배율 범위, 입력 수 보정식, L6 전체층 평균, 자료 출처·해시, 소스 해시, 장치) ·
  state.json · epochs.csv · layers_by_epoch.csv · history.json · last.npz (재개용) · best.npz · selection.json · test_result.json ·
  test_confusion.csv · summary_ko.txt

[개발 검증 기록 — 이 파일을 만들 때 실제로 한 것 / 하지 못한 것] (Linux 컨테이너 CPU 4 코어 · RAM 16 GB · Python 3.13 · PyTorch 2.10 CPU · NumPy 2.5)
  한 것:
   · 개발 검산 (--self-test, 메뉴에는 없다; 합성 소규모 구조) 34/34: 13 개 행렬 모양·연결 수·합계 · 부호 흐름 (블록 분할과 무관·±1·행과 층마다
     다름·재현) · w0 = ±1/√n_in · 순방향 (가중합·θ·ReLU·q·전체층 L6, n_out = 1 → g = 1) = 간선 반복문 · 완전연결 (∂u_j/∂x_i = w_ji ≠ 0) ·
     층 역순·행 블록 제자리 갱신 = 순방향 당시 값으로 모든 Δr 를 먼저 계산한 결과 (모든 층에서 Δr·d ≠ 0) · TRACE 전달 d = 반복문 ·
     Δw = w0·Δr = η·n_in·w0²·mean(ℓx) (상대 2e-13) = η·mean(ℓx) (|w0| 의 float32 표현 차 7e-8 안) · 블록 크기 불변 ·
     임의 X·W (양수·음수·0·극소) 의 TRACE 행렬식 = 반복문 · 극소 입력 1e-36 에서 넘침 없음 · 후보 Δr·r 변경·실제 w 변경 구별 ·
     출력층 네 방향·0 경계·0 유지·빈 행·혼합 정답 배치 = 개별 평균 = 반복문 · 저장·복원 (비트 일치, 복원 뒤 출력·다음 배치 같음, np.load 호환,
     다른 초기화 거부, 부분 갱신 모델 저장 거부) · 실행 폴더 잠금 (두 번째 프로그램 거절) · 강제 종료로 남은 임시 파일만 정리 ·
     연속 = Ctrl+C 이어하기 = 배치 도중 오류 뒤 이어하기 = 역방향 도중 메모리 부족 복구 = 순방향 메모리 부족 재시도 (비트 일치) ·
     선택 전 test 거부 · 저장된 test 재사용
   · 실제 크기 (학습 파라미터 357,534,232 개) 를 이 CPU 에서, 이 환경에서 만든 작은 v12 run (train 96 · dev 48 · test 48) 과 그 v14 LGN 캐시로:
     명령 줄 1 epoch (초기 checkpoint → 학습 6 배치 → dev → best·last → 선택 → test → 요약) · Ctrl+C 와 kill -9 뒤 이어하기 = 연속 실행
     (checkpoint 배열 sha256·epoch 기록·test 일치) · 이어 가는 동안 같은 실행 폴더로 시작한 두 번째 프로그램은 잠금으로 거절 ·
     남은 임시 파일 정리 · 모델 준비 (부호 생성 포함) 3~5 초 · 학습 배치 (16) 4.8~5.8 초 (2.7~3.3 표본/초) · checkpoint 한 개
     (1.47 GB) 쓰기 약 6~9 초 · 최고 RSS 3.2~4.2 GB · 행 블록 원소 67,108,864 (V1/L2 2 블록, V1/L3 3 블록)
   · 전달된 baseline (사용자 v12 run): 이 환경에서 필수 검사 59 개 통과 (예전 구조를 다시 만들지 않으므로 V4 구조 해시 문제가 없다).
     전달된 cache_manifest_v14.json: 기록·key 검사 36 개 통과 (lgn 배열 파일 3 개는 이 환경에 없다)
   · 관찰 (위 작은 시험의 첫 epoch 6 배치): 첫 학습 배치의 층별 |Δr 후보| 평균이 IT/L3 약 2e-6 → V4/L3 약 5e-9 → V2/L3 약 1e-12 →
     V1/L4 약 2e-18 로 층마다 줄었다 (무작위 부호 완전연결에서 교정이 서로 상쇄된다). float32 에서 |r| < 약 6e-8 이면 γ = 1 + r 이 1 로 남아
     실제 w 가 바뀌지 않으므로, epoch 1 끝에 실제로 바뀐 w 는 IT 층 (52~64 %) · V4/L3 8 % · V4/L2 0.2 % 뿐이고 V1·V2·V4/L4 는 0 이었다.
     기록은 후보 Δr ≠ 0 · r 변경 · 실제 유효 w 변경을 따로 남긴다 (epochs.csv · layers_by_epoch.csv · summary_ko.txt).
  하지 못한 것: 사용자 LGN 배열 (50,000/10,000/10,000 행) 로 실행 · CUDA·RTX 4070 의 시간·메모리 · Windows·PyCharm 화면 · 10 epoch 정규 실행.
   이 실험의 정확도·수렴·GPU 시간은 측정하지 않았다.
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

VERSION = "19.0.0"
PROGRAM = "cortex_v19_all_layers_fully_connected"
NUMERIC_IMPL = "v19-1 (13 개 완전연결 행렬 · 행 블록 행렬곱 TRACE · 전체층 L6 · 입력 수 보정 Δr · 네 방향 출력 교정)"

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
SIGN_STREAM_TAG = 19                              # 부호 흐름 = PCG64(SeedSequence([seed, 19, 층 번호, 출력 행]))
L6_RULE = {"layers": ["L2", "L3"], "scope": "같은 층의 자기 자신을 뺀 모든 뉴런", "kappa": 0.25, "epsilon": 1e-6, "g_min": 0.5, "g_max": 2.0}
CORRECTION_RULE = "Δr_ji = η_edge·n_in·w0_ji·mean_batch(ℓ_j·x_i) (w0 = ±1/√n_in → Δw = η_edge·mean_batch(ℓ_j·x_i))"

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
RUN_FORMAT = "cortex_v19/run_config/1"
STATE_FORMAT = "cortex_v19/train_state/1"
CKPT_FORMAT = "cortex_v19/checkpoint/1"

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
class V19Error(RuntimeError):
    """사용자에게 그대로 보여 주는 오류 (원인과 할 일을 담는다)."""


class InputError(V19Error):
    pass


class IntegrityError(V19Error):
    pass


class NumericalError(V19Error):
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
        raise V19Error("빈 경로다.")
    return Path(os.path.expandvars(os.path.expanduser(s)))


def ensure_dir(p: Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    probe = p / f".write_probe_{os.getpid()}_{time.time_ns()}"
    try:
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        raise V19Error(f"폴더에 쓸 수 없다: {p} ({exc})") from exc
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
    if not getattr(warnings.showwarning, "_v19", False):
        _orig = warnings.showwarning

        def _show(message: Any, category: Any, filename: Any, lineno: Any, file: Any = None, line: Any = None) -> None:
            txt = str(message)
            if "determinis" in txt and len(_DET_WARNINGS) < 50 and txt not in _DET_WARNINGS:
                _DET_WARNINGS.append(txt)
            _orig(message, category, filename, lineno, file, line)

        _show._v19 = True  # type: ignore[attr-defined]
        warnings.showwarning = _show
    if c in ("auto", "자동", ""):
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if c == "cpu":
        return torch.device("cpu")
    if c in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise V19Error("CUDA 장치를 쓸 수 없다 (torch.cuda.is_available() = False). 장치를 CPU 로 고르거나 CUDA 용 PyTorch 를 설치한다.")
        return torch.device("cuda")
    raise V19Error(f"장치는 자동 / CPU / CUDA 중 하나다 (입력: {choice!r}).")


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
            raise V19Error(f"층 사슬이 끊겼다: {table[i - 1][0]} → {key}")
        if int(n_in) < 1 or int(n_out) < 1:
            raise V19Error(f"{key}: 입력·출력 수는 1 이상이다.")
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
    """층 li 의 출력행 j0..j1−1 부호 (int8 ±1). 행마다 PCG64(SeedSequence([seed, 19, li, j])) 의 독립 흐름 → 블록을 어떻게 나눠도 같다."""
    nbytes = (int(n_in) + 7) // 8
    out = np.empty((int(j1) - int(j0), int(n_in)), np.int8)
    for j in range(int(j0), int(j1)):
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), SIGN_STREAM_TAG, int(li), int(j)])))
        bits = np.unpackbits(np.frombuffer(g.bytes(nbytes), np.uint8), count=int(n_in))
        out[j - int(j0)] = bits.astype(np.int8) * 2 - 1
    return out


def l6_gain(a: Any) -> Any:
    """전체층 L6: μ_j = (Σ_m a_m − a_j)/(n − 1), g_j = clip(1 + κ(a_j/(μ_j + ε) − 1), g_min, g_max). n = 1 이면 g = 1.
    합은 float64 로 구한다 (a ≥ 0 이므로 반올림으로 생긴 음수 μ 는 0 으로 둔다)."""
    n = int(a.shape[1])
    if n <= 1:
        return torch.ones_like(a)
    a64 = a.double()
    tot = a64.sum(dim=1, keepdim=True)
    mu = torch.clamp(tot - a64, min=0.0) / float(n - 1)
    g = 1.0 + float(L6_RULE["kappa"]) * (a64 / (mu + float(L6_RULE["epsilon"])) - 1.0)
    return torch.clamp(g, float(L6_RULE["g_min"]), float(L6_RULE["g_max"])).to(a.dtype)


def trace_block(Xt: Any, ell_b: Any, absw: Any, sgn: Any) -> Any:
    """한 출력행 블록의 앞층 교정 기여 F·w. S = X̃·|w|ᵀ (그 행의 모든 입력 — 분모가 블록 안에서 완성된다), F = ℓ/S (S = 0 → 0).
    absw = |w| (갱신 전), sgn = sign(w) (int8, 0 도 된다). absw 버퍼는 w 로 바뀐다 (메모리 재사용)."""
    S = Xt @ absw.T
    pos = S > 0
    F = torch.where(pos, ell_b / torch.where(pos, S, torch.ones_like(S)), torch.zeros_like(S))
    return F @ absw.mul_(sgn)


@_nograd
def trace_rows(X: Any, W: Any, ell: Any, rows: int | None = None) -> Any:
    """일반 행렬 W [n_out, n_in] 의 TRACE 앞층 교정 d_prev = |X̃| ⊙ Σ_블록 F·w (개발 검산에서 임의의 X·W 와 반복문 참조를 비교한다)."""
    ax = X.abs()
    mx = ax.amax(dim=1, keepdim=True)
    Xt = ax / torch.where(mx > 0, mx, torch.ones_like(mx))
    acc = torch.zeros((int(X.shape[0]), int(W.shape[1])), dtype=X.dtype, device=X.device)
    rb = int(W.shape[0]) if rows is None else max(1, int(rows))
    for j0 in range(0, int(W.shape[0]), rb):
        j1 = min(int(W.shape[0]), j0 + rb)
        acc.add_(trace_block(Xt, ell[:, j0:j1], W[j0:j1].abs(), torch.sign(W[j0:j1]).to(torch.int8)))
    return Xt * acc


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
        """u = x·wᵀ → s = max(0, u − θ) → a = q·s → (L2·L3) g = 전체층 L6 → h = g·a. record = 이 배치의 TRACE 에 쓸 입력·활성·g 를 보관."""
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

    # ---------------------------------------------------------------- TRACE + 배율 갱신 (층 역순 · 출력행 블록마다 제자리 갱신)
    @_nograd
    def backward_update(self, rec: list[dict[str, Any]], d_top: Any, eta_edge: float, n_batch: int, probe: dict[str, Any] | None = None,
                        collect: list[Any] | None = None) -> None:
        """d_top: IT/L3 에 도착한 표본별 교정 [B, n]. 층마다 ℓ = d·q·g·1[s>0]. 출력행 블록마다 ① 갱신 전 |w| 로 S = |X̃|·|w|ᵀ,
        F = ℓ/S, 앞층 교정 누적 += F·w ② Δr = η_edge·n_in·w0·(ℓᵀ·X)/B 를 그 블록 r 에 더하고 [r_min, r_max] 로 자른다.
        모든 블록을 마친 뒤 앞층 교정 d = |X̃| ⊙ 누적 (그 아래층은 그 뒤에야 바꾼다). V1/L4 에서는 LGN 으로 보내지 않는다."""
        d = d_top
        for li in range(len(self.layers) - 1, -1, -1):
            L, R = self.layers[li], rec[li]
            ell = d * self.q[li]
            if R["g"] is not None:
                ell = ell * R["g"]
            ell = ell * R["act"].to(self.dt)
            if collect is not None:
                collect.append((L.key, d.clone(), ell.clone()))
            X = R["x"]
            need_src = li > 0
            if need_src:
                ax = X.abs()
                mx = ax.amax(dim=1, keepdim=True)
                Xt = ax / torch.where(mx > 0, mx, torch.ones_like(mx))     # 표본마다 최대값으로 나눈 |X| — 비율 T 는 그대로
                dacc = torch.zeros((int(X.shape[0]), L.n_in), dtype=self.dt, device=self.dev)
            coef = float(eta_edge) * L.n_in * L.w0_abs / float(n_batch)    # Δr = η·n_in·|w0|·부호·Σ_b ℓx / B
            ps = self._probe_layer_start(L, d, ell) if probe is not None else None
            for j0, j1 in self.blocks(L):
                ell_b = ell[:, j0:j1]
                if need_src:
                    dacc.add_(trace_block(Xt, ell_b, self._absw(li, j0, j1), self.sign[li][j0:j1]))     # 갱신 전 w 로
                G = ell_b.T @ X                                            # Σ_b ℓ_j·x_i (실제 X)
                G.mul_(self.sign[li][j0:j1]).mul_(coef)                    # Δr 후보
                if self._fault is not None:
                    self._fault("update", li)
                if not bool(torch.isfinite(G).all()):
                    raise NumericalError(f"{L.key} 행 {j0}~{j1 - 1}: 배율 갱신 후보에 NaN/Inf")
                r_b = self.r[li][j0:j1]
                old = r_b.clone() if ps is not None else None
                r_b.add_(G).clamp_(self.r_lo, self.r_hi)
                self.dirty = True
                if ps is not None:
                    self._probe_block(ps, G, old, r_b)
                del G, old
            if ps is not None:
                probe[L.key] = self._probe_layer_end(ps, L)
            if need_src:
                d = Xt * dacc
                del dacc, Xt, ax
                if not bool(torch.isfinite(d).all()):
                    raise NumericalError(f"{L.key} → {L.src}: 앞층 교정에 NaN/Inf")

    def _probe_layer_start(self, L: FCLayer, d: Any, ell: Any) -> dict[str, float]:
        dd, ee = d.double(), ell.double()
        st = torch.stack([(dd > 0).sum().double(), (dd < 0).sum().double(), (dd == 0).sum().double(), dd.abs().sum(),
                          ee.abs().sum(), (ee == 0).sum().double()]).cpu().numpy()
        n = float(dd.numel())
        return {"n_d": n, "d_pos": float(st[0]), "d_neg": float(st[1]), "d_zero": float(st[2]), "d_abs": float(st[3]),
                "ell_abs": float(st[4]), "ell_zero": float(st[5]), "cand_nz": 0.0, "cand_abs": 0.0, "cand_max": 0.0,
                "changed": 0.0, "w_changed": 0.0, "clipped": 0.0}

    def _probe_block(self, ps: dict[str, float], G: Any, old: Any, new: Any) -> None:
        """후보 Δr ≠ 0 · r 이 바뀐 수 · 실제 유효 w 가 바뀐 수 (순방향이 쓰는 γ = 1 + r 을 모델 자료형으로 비교) · 잘린 수. 작은 조각으로 센다."""
        rows = max(1, (1 << 24) // max(1, int(G.shape[1])))
        acc = torch.zeros(6, dtype=torch.float64, device=G.device)
        for a in range(0, int(G.shape[0]), rows):
            g_, o_, n_ = G[a:a + rows], old[a:a + rows], new[a:a + rows]
            raw = o_ + g_
            acc += torch.stack([(g_ != 0).sum().double(), g_.abs().double().sum(), torch.zeros((), dtype=torch.float64, device=G.device),
                                (n_ != o_).sum().double(),
                                ((n_ + 1.0) != (o_ + 1.0)).sum().double(), ((raw < self.r_lo) | (raw > self.r_hi)).sum().double()])
            ps["cand_max"] = max(ps["cand_max"], float(g_.abs().max()))
            del raw
        st = acc.cpu().numpy()
        ps["cand_nz"] += float(st[0])
        ps["cand_abs"] += float(st[1])
        ps["changed"] += float(st[3])
        ps["w_changed"] += float(st[4])
        ps["clipped"] += float(st[5])

    @staticmethod
    def _probe_layer_end(ps: dict[str, float], L: FCLayer) -> dict[str, Any]:
        n = max(1.0, ps["n_d"])
        return {"d_pos_frac": ps["d_pos"] / n, "d_neg_frac": ps["d_neg"] / n, "d_zero_frac": ps["d_zero"] / n, "d_mean_abs": ps["d_abs"] / n,
                "ell_mean_abs": ps["ell_abs"] / n, "ell_zero_frac": ps["ell_zero"] / n, "edges": L.edges,
                "dr_candidates_nonzero": int(ps["cand_nz"]), "dr_candidate_mean_abs": ps["cand_abs"] / L.edges,
                "dr_candidate_max_abs": ps["cand_max"], "r_changed": int(ps["changed"]), "w_changed": int(ps["w_changed"]),
                "r_clipped": int(ps["clipped"])}

    # ---------------------------------------------------------------- epoch 경계 요약 (전체 간선을 한 번 줄여서)
    @_nograd
    def r_summary(self) -> dict[str, Any]:
        """epoch 경계에서 한 번: 층별 누적 r (≠ 0 비율·|r| 평균·최대·경계) 과 실제 유효 w 변화 — 순방향이 쓰는 γ = 1 + r (모델 자료형) 가
        1 과 다른 비율, 평균 |γ − 1| (= 평균 |w − w0|/|w0|), ‖w‖/‖w0‖. float32 에서는 |r| < 약 6e-8 이면 γ = 1 로 남아 w 가 바뀌지 않는다.
        작은 조각 (1,600 만 원소) 으로 줄여 메모리를 거의 더 쓰지 않는다."""
        out: dict[str, Any] = {}
        for li, L in enumerate(self.layers):
            acc = torch.zeros(8, dtype=torch.float64, device=self.dev)
            mx = torch.zeros((), dtype=torch.float64, device=self.dev)
            rows = max(1, (1 << 24) // L.n_in)
            for j0 in range(0, L.n_out, rows):
                r32 = self.r[li][j0:j0 + rows]
                g = r32 + 1.0
                acc += torch.stack([r32.double().sum(), r32.abs().double().sum(), (r32 != 0).sum().double(), (g - 1.0).abs().double().sum(),
                                    (g != 1.0).sum().double(), (g.double() ** 2).sum(), (r32 <= self.r_lo + 1e-7).sum().double(),
                                    (r32 >= self.r_hi - 1e-7).sum().double()])
                mx = torch.maximum(mx, r32.abs().max().double())
                del g
            a = acc.cpu().numpy()
            n = float(L.edges)
            out[L.key] = {"edges": L.edges, "r_mean": a[0] / n, "r_mean_abs": a[1] / n, "r_nonzero_frac": a[2] / n, "r_max_abs": float(mx),
                          "w_changed_frac": a[4] / n, "w_rel_change_mean": a[3] / n, "w_abs_change_mean": a[3] / n * L.w0_abs,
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
            meta = {"format": CKPT_FORMAT, "program": PROGRAM, "version": VERSION, "utc": utc_now(), "dtype": np.dtype(self.np_dt).name,
                    "layers": [[L.key, L.n_in, L.n_out] for L in self.layers], "seed": self.seed, "init_sha256": self.init_sha(),
                    "r_range": [self.r_lo, self.r_hi], "arrays_sha256": dict(w.hashes),
                    "params_sha256": params_digest(w.hashes, len(self.layers)), "state": state}
            w.add_array("__meta__", np.frombuffer(dumps(meta, indent=None).encode("utf-8"), np.uint8))
            w.close()
        except BaseException:
            w.abort()
            raise
        return meta

    @_nograd
    def read_checkpoint(self, path: Path) -> dict[str, Any]:
        """같은 구조·초기화 (부호) 의 checkpoint 만 받는다. 읽는 도중 실패하면 모델은 부분 상태이므로 dirty 로 남긴다."""
        rd = NpzStreamReader(path)
        try:
            meta = json.loads(bytes(rd.read_small("__meta__")).decode("utf-8"))
            if meta.get("format") != CKPT_FORMAT:
                raise IntegrityError(f"{path.name} 는 이 프로그램의 checkpoint 가 아니다.")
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
# 출력층 (float64, NumPy): 네 가지 강화·약화, b = 0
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


def four_way_rule(H: np.ndarray, h: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """표본·클래스마다: δ = onehot − p, c = H·h, S_k = Σ_i |c_ki|, R = |c|/S (S > 0 이고 δ ≠ 0 인 행, 아니면 0),
    G = δ·h·R (배치 평균은 호출한 쪽에서 실제 표본 수로), d_i = Σ_k δ_k·sign(H_ki)·R_ki (IT/L3 교정)."""
    H = np.asarray(H, np.float64)
    h = np.asarray(h, np.float64)
    y = np.asarray(y, np.int64)
    K = H.shape[0]
    z, p, logp = head_forward(H, h)
    delta = onehot(y, K) - p
    c = H[None, :, :] * h[:, None, :]
    ac = np.abs(c)
    S = ac.sum(axis=2)
    live = (S > 0.0) & (delta != 0.0)
    R = np.divide(ac, S[:, :, None], out=np.zeros_like(ac), where=live[:, :, None])
    G = delta[:, :, None] * h[:, None, :] * R
    d = (delta[:, :, None] * np.sign(H)[None, :, :] * R).sum(axis=1)
    return {"z": z, "p": p, "logp": logp, "delta": delta, "S": S, "R": R, "G": G, "G_sum": G.sum(axis=0), "d": d}


def apply_head(H: np.ndarray, dH: np.ndarray) -> tuple[np.ndarray, int]:
    """배치 순수정량을 더하되 약화로 부호를 넘으려는 H 는 0 에서 멈춘다. 0 인 H 는 0 으로 남는다. 반환: 새 H · 0 에서 멈춘 수."""
    prop = H + dH
    if not np.isfinite(prop).all():
        raise NumericalError("출력층 H 갱신 후보에 NaN/Inf 가 있다.")
    new = np.where(H > 0.0, np.maximum(prop, 0.0), np.where(H < 0.0, np.minimum(prop, 0.0), 0.0))
    stopped = int((((H > 0.0) & (prop < 0.0)) | ((H < 0.0) & (prop > 0.0))).sum())
    return new, stopped


def direction_counts(rule: dict[str, Any], H: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """이 배치에서 R > 0 인 (표본, 클래스, 입력) 항을 네 방향으로 센다."""
    y = np.asarray(y, np.int64)
    sel = rule["R"] > 0.0
    is_y = onehot(y, H.shape[0]).astype(bool)[:, :, None]
    pos = (H > 0.0)[None, :, :]
    return {"target_pos_strengthen": float((sel & is_y & pos).sum()), "target_neg_weaken": float((sel & is_y & ~pos).sum()),
            "wrong_neg_strengthen": float((sel & ~is_y & ~pos).sum()), "wrong_pos_weaken": float((sel & ~is_y & pos).sum()),
            "empty_rows": float((rule["S"] == 0.0).sum())}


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
    """train 순서: default_rng([seed, 1010, epoch(1부터), 11]).permutation(n) (v12 이후 같은 규칙)."""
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
# 학습 (한 조건). 한 배치: 순방향 한 번 (모든 층의 입력·활성·g 보관) → 갱신 전 H 로 출력층 교정 → 층 역순·행 블록마다 TRACE 와 r 갱신 →
#   H 적용 → 누적 지표. 배치 도중 오류면 부분 갱신 모델을 저장하지 않는다 (메모리 부족이면 블록을 줄여 마지막 일관된 상태에서 다시).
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
            write_json(run.dir / "history.json", {"format": "cortex_v19/history/1", "seq": st["seq"], "history": st.get("history", [])})
            run.on_trainer_save(st, time.perf_counter() - t0)

    # ---------------------------------------------------------------- 메모리 부족 → 블록 줄이기
    def _shrink(self, where: str) -> None:
        m = self.model
        floor = max(L.n_in for L in m.layers)                           # 가장 넓은 층이 한 행씩 되는 크기
        old = int(m.block_elems)
        if old <= floor:
            raise V19Error(f"메모리가 부족하다 ({where}). 행 블록이 이미 한 행이다 — 다른 프로그램을 닫거나 여유가 더 큰 장치에서 실행한다 "
                           "(뉴런 수는 줄이지 않는다).")
        m.block_elems = max(floor, old // 2)
        free_cached(m.dev)
        ev = {"utc": utc_now(), "oom": where, "block_elems_from": old, "block_elems_to": int(m.block_elems)}
        self.st.setdefault("events", []).append(ev)
        self.run.event("oom", f"{where}: 블록 원소 {old:,} → {int(m.block_elems):,}")
        say(f"    [메모리 부족] {where} → 행 블록을 줄인다 (원소 {old:,} → {int(m.block_elems):,})")

    # ---------------------------------------------------------------- 한 배치
    def _batch(self, x_np: np.ndarray, y: np.ndarray, probe: bool, next_pos: int) -> dict[str, Any] | None:
        model, run = self.model, self.run
        n = len(y)
        x0 = model._t(x_np)
        h_t, rec = model.forward(x0, record=True)                          # r 을 바꾸지 않는다
        h = model.to_np(h_t).astype(np.float64)
        rule = four_way_rule(model.H, h, y)                                # 갱신 전 H
        dH = self.eta_h * (rule["G_sum"] / float(n))
        Hn, stopped = apply_head(model.H, dH)
        pr: dict[str, Any] | None = {} if probe else None
        with run.stop.critical():                                          # 여기서부터 모델을 바꾼다 (배치를 끝까지 적용)
            model.backward_update(rec, model._t(rule["d"]), self.eta_e, n, probe=pr)
            model.H = Hn
            self._accumulate(rule, y, dH, stopped)
            if pr is not None:
                pr = {"layers": pr, "dIT_pos_frac": float((rule["d"] > 0).mean()), "dIT_neg_frac": float((rule["d"] < 0).mean()),
                      "dIT_zero_frac": float((rule["d"] == 0).mean()), "batch_n": n}
                self.st["probe"] = pr
            self.st["next_batch"] = int(next_pos)                          # 모델·H·누적 지표·위치를 한 경계에서 함께 바꾼다
            self.st["samples_seen"] = int(self.st.get("samples_seen", 0)) + n
            self.st["batches_done"] = int(self.st.get("batches_done", 0)) + 1
            model.dirty = False
        return pr

    def _accumulate(self, rule: dict[str, Any], y: np.ndarray, dH: np.ndarray, stopped: int) -> None:
        a = self.st.setdefault("acc", {})
        n = len(y)
        i = np.arange(n)
        add = direction_counts(rule, self.model.H, y)
        add.update(n=float(n), correct=float((rule["z"].argmax(axis=1) == y).sum()), ce_sum=float((-rule["logp"][i, y]).sum()), batches=1.0,
                   H_stopped=float(stopped), dH_fro_sum=float(np.linalg.norm(dH)), dIT_pos=float((rule["d"] > 0).sum()),
                   dIT_neg=float((rule["d"] < 0).sum()), dIT_zero=float((rule["d"] == 0).sum()), dIT_n=float(rule["d"].size))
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
        row.update(H_stopped_at_zero=int(a.get("H_stopped", 0)), dH_fro_mean=(a["dH_fro_sum"] / nb) if nb else None,
                   target_pos_strengthen=int(a.get("target_pos_strengthen", 0)), target_neg_weaken=int(a.get("target_neg_weaken", 0)),
                   wrong_neg_strengthen=int(a.get("wrong_neg_strengthen", 0)), wrong_pos_weaken=int(a.get("wrong_pos_weaken", 0)),
                   empty_rows=int(a.get("empty_rows", 0)),
                   train_dIT_pos_frac=(a["dIT_pos"] / a["dIT_n"]) if a.get("dIT_n") else None,
                   train_dIT_neg_frac=(a["dIT_neg"] / a["dIT_n"]) if a.get("dIT_n") else None,
                   train_dIT_zero_frac=(a["dIT_zero"] / a["dIT_n"]) if a.get("dIT_n") else None)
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
                    self._batch(np.asarray(mm_tr[idx], np.float32), y, probe=(bi == 0), next_pos=bi + 1)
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
            l4 = ((pr.get("layers") or {}).get(model.layers[0].key) or {})
            say(f"  [epoch {e}/{self.E}] train (갱신 전) {fmt_pct(row['train_accuracy'])} · CE {row['train_ce']:.4f} | dev {fmt_pct(row['dev_accuracy'])} · "
                f"CE {row['dev_ce']:.4f} · 마진 {row['dev_margin_mean']:.4g} · IT 평균 {row['dev_it_mean']:.4g} | ‖H‖ {row['H_l2']:.4g} · "
                f"0 에서 멈춘 H {row['H_stopped_at_zero']} | d_IT +/− {fmt_pct(pr.get('dIT_pos_frac'))}/{fmt_pct(pr.get('dIT_neg_frac'))} · "
                f"{model.layers[0].key} Δr≠0 {int(l4.get('dr_candidates_nonzero', 0)):,} · 실제 w 변경 {int(l4.get('w_changed', 0)):,} | best epoch "
                f"{row['best_epoch']}{' (새 최선)' if new_best else ''} | 학습 {fmt_s(train_s)} ({row['samples_per_s'] or 0:.2f} 표본/초) · dev {fmt_s(dev_s)}")
            if run.stop.requested and e < self.E:
                raise Interrupted(f"epoch {e} 평가·저장 뒤 멈춤")
        st["memory"] = mem_record(model.dev)
        return st


# ======================================================================
# 실행 폴더 (runs_v19/run_…): config.json (만들 때 한 번) · state.json (진행) · last/best.npz · 기록 · selection · test · 요약
# ======================================================================
EPOCH_COLS = ["epoch", "train_n", "train_accuracy", "train_ce", "dev_accuracy", "dev_ce", "dev_margin_mean", "dev_it_mean", "dev_it_active_frac",
              "H_l2", "H_abs_mean", "H_zero", "H_pos", "H_neg", "H_rel_change", "H_stopped_at_zero", "dH_fro_mean",
              "target_pos_strengthen", "target_neg_weaken", "wrong_neg_strengthen", "wrong_pos_weaken", "empty_rows",
              "train_dIT_pos_frac", "train_dIT_neg_frac", "train_dIT_zero_frac", "probe_dIT_pos_frac", "probe_dIT_neg_frac", "probe_dIT_zero_frac",
              "new_best", "best_epoch", "train_s", "dev_s", "samples_per_s", "batch_s_mean", "block_elems", "cuda_peak_allocated_bytes",
              "cpu_peak_rss_bytes", "utc"]
LAYER_COLS = ["epoch", "layer", "edges", "d_pos_frac", "d_neg_frac", "d_zero_frac", "d_mean_abs", "ell_mean_abs", "ell_zero_frac",
              "dr_candidates_nonzero", "dr_candidate_mean_abs", "dr_candidate_max_abs", "r_changed", "w_changed", "r_clipped",
              "r_mean", "r_mean_abs", "r_max_abs", "r_nonzero_frac", "w_changed_frac", "w_rel_change_mean", "w_abs_change_mean", "w_norm_ratio",
              "at_gamma_min", "at_gamma_max"]
PROBE_COLS, SUMMARY_COLS = LAYER_COLS[3:15], LAYER_COLS[15:]


def settings_core(S: dict[str, Any]) -> dict[str, Any]:
    """이어하기 일치에 쓰는 설정 (epoch 예산·저장·진행 표시 간격 제외). eval_batch 는 결과 반올림에 닿을 수 있어 넣는다."""
    return {k: S[k] for k in ("seed", "batch_size", "eta_head", "eta_edge", "r_min", "r_max", "eval_batch")}


def run_identity(S: dict[str, Any], bfiles: dict[str, Any], lgn_ident: dict[str, Any], backend: dict[str, Any]) -> dict[str, Any]:
    return {"program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "numeric_impl": NUMERIC_IMPL, "settings": _jn(settings_core(S)),
            "structure": [list(t) for t in LAYER_TABLE] + [["OUT", LAYER_TABLE[-1][0], HEAD_SHAPE[1], HEAD_SHAPE[0]]],
            "init": {"seed": int(S["seed"]), "sign_stream_tag": SIGN_STREAM_TAG}, "rules": {"l6": L6_RULE, "correction": CORRECTION_RULE},
            "baseline_files": _jn(bfiles), "lgn": _jn(lgn_ident), "backend": _jn(backend)}


def default_out_root() -> Path:
    try:
        return Path(__file__).resolve().parent / "runs_v19"
    except NameError:
        return Path.cwd() / "runs_v19"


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
            r.update(probe_dIT_pos_frac=pr.get("dIT_pos_frac"), probe_dIT_neg_frac=pr.get("dIT_neg_frac"), probe_dIT_zero_frac=pr.get("dIT_zero_frac"))
            rows.append(r)
            for L in self.model.layers:
                lp = (pr.get("layers") or {}).get(L.key) or {}
                rs = (h.get("r_summary") or {}).get(L.key) or {}
                lrows.append({"epoch": h["epoch"], "layer": L.key, "edges": L.edges, **{c: lp.get(c) for c in PROBE_COLS},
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
        sel = {"format": "cortex_v19/selection/1", "utc": utc_now(), "rule_ko": "dev 정확도 최대 → 동률이면 dev CE 최소 → 다시 동률이면 이른 epoch (epoch 1~E)",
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
            if tr.get("format") == "cortex_v19/test/1" and tr.get("params_sha256") == sel["params_sha256"]:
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
        tr = {"format": "cortex_v19/test/1", "utc": utc_now(), "best_epoch": sel["best_epoch"], "params_sha256": sel["params_sha256"],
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
    L: list[str] = []
    L.append(f"{PROGRAM} {VERSION} — 모든 인접 층을 완전연결로 구성한 MNIST TRACE 실험 (한 조건 · 한 초기화 · 한 seed)")
    L.append(f"실행 폴더: {run.dir}")
    L.append(f"만든 때: {cfg.get('created_utc')} · 소스 SHA256 {str(cfg.get('program_sha256', ''))[:16]}… · 장치 {dev_.get('device_type')}"
             + (f" ({dev_.get('cuda_device')})" if dev_.get("cuda_device") else ""))
    inp = cfg.get("inputs") or {}
    L.append(f"입력: 초기값·분할 {(inp.get('baseline') or {}).get('dir')} · LGN 캐시 {(inp.get('lgn') or {}).get('dir')}")
    S = cfg["settings"]
    stc = cfg.get("structure") or {}
    L.append(f"설정: seed {S['seed']} · batch {S['batch_size']} · epoch {S['epochs']} · η_head {S['eta_head']} · η_edge {S['eta_edge']} · "
             f"γ ∈ [{1 + S['r_min']:.2f}, {1 + S['r_max']:.0f}] · 피질 배율 {stc.get('cortex_gains', 0):,} + H {stc.get('head_weights', 0):,}")
    L.append("해석 주의: 이 실행은 예전 실험과 비교해 ① 모든 인접 층 완전연결 ② L6 비교 범위 (층 전체, 자기 제외) ③ 입력 수 보정 학습량 "
             "(Δw = η_edge·mean(ℓx)) 이 함께 달라졌다. 결과 차이를 어느 하나의 효과로 나누지 않는다.")
    L.append("")
    L.append("[epoch 별 지표] train 은 실제 학습 배치의 갱신 전 예측 누적, dev 는 epoch 끝 상태 (마진 = 정답 점수 − 가장 강한 오답 점수)")
    rows = []
    for h in hist:
        rows.append([h["epoch"], _cell(h.get("train_accuracy"), "pct"), _cell(h.get("train_ce")), _cell(h.get("dev_accuracy"), "pct"), _cell(h.get("dev_ce")),
                     _cell(h.get("dev_margin_mean")), _cell(h.get("dev_it_mean")), _cell(h.get("H_l2")), _cell(h.get("H_zero"), "i"),
                     _cell(h.get("samples_per_s")), "*" if h.get("new_best") else ""])
    L += _table(["epoch", "train 정확도", "train CE", "dev 정확도", "dev CE", "dev 마진", "dev IT 평균", "‖H‖", "H=0", "표본/초", "best"], rows)
    L.append("")
    L.append("[출력층 네 방향] epoch 동안 R > 0 이던 (표본·클래스·입력) 항 수 · 0 에서 멈춘 H 수")
    rows = [[h["epoch"], _cell(h.get("target_pos_strengthen"), "i"), _cell(h.get("target_neg_weaken"), "i"), _cell(h.get("wrong_neg_strengthen"), "i"),
             _cell(h.get("wrong_pos_weaken"), "i"), _cell(h.get("H_stopped_at_zero"), "i")] for h in hist if int(h["epoch"]) >= 1]
    L += _table(["epoch", "정답·양수 강화", "정답·음수 약화", "오답·음수 강화", "오답·양수 약화", "0 에서 멈춤"], rows)
    L.append("")
    L.append("[교정 도달] epoch 마다 첫 학습 배치: 층별 도착 교정 d 의 양/음/0 비율 · Δr 후보 ≠ 0 · r 이 바뀐 수 · 실제 유효 w 가 바뀐 수 (마지막 epoch)")
    L.append("  (실제 w 변경 = 순방향이 쓰는 γ = 1 + r 이 이 배치 전후에 다른 간선. float32 에서는 |r| < 약 6e-8 이면 γ = 1 로 남아 w 가 그대로다)")
    last = next((h for h in reversed(hist) if h.get("probe")), None)
    if last:
        rows = []
        for Lr in run.model.layers:
            lp = (last["probe"].get("layers") or {}).get(Lr.key) or {}
            rows.append([Lr.key, _cell(lp.get("d_pos_frac"), "pct"), _cell(lp.get("d_neg_frac"), "pct"), _cell(lp.get("d_zero_frac"), "pct"),
                         _cell(lp.get("dr_candidates_nonzero"), "i"), _cell(lp.get("r_changed"), "i"), _cell(lp.get("w_changed"), "i"),
                         _cell(lp.get("dr_candidate_mean_abs"))])
        L.append(f"  (epoch {last['epoch']})")
        L += _table(["층", "d>0", "d<0", "d=0", "Δr 후보≠0", "r 바뀜", "실제 w 바뀜", "|Δr 후보| 평균"], rows)
    L.append("")
    lastr = next((h for h in reversed(hist) if h.get("r_summary")), None)
    if lastr:
        L.append(f"[누적 변화] epoch {lastr['epoch']} 끝: 누적 r (≠ 0 비율·평균 |r|) 과 실제 유효 w (순방향의 γ = 1 + r 이 1 과 다른 비율 · "
                 "평균 |w − w0|/|w0|) · ‖w‖/‖w0‖ · γ 경계")
        rows = []
        for Lr in run.model.layers:
            rs = lastr["r_summary"].get(Lr.key) or {}
            rows.append([Lr.key, _cell(rs.get("r_nonzero_frac"), "pct"), _cell(rs.get("r_mean_abs")), _cell(rs.get("w_changed_frac"), "pct"),
                         _cell(rs.get("w_rel_change_mean")), _cell(rs.get("w_norm_ratio")), _cell(rs.get("at_gamma_min"), "i"),
                         _cell(rs.get("at_gamma_max"), "i")])
        L += _table(["층", "r≠0", "평균 |r|", "실제 바뀐 w", "평균 |Δw|/|w0|", "‖w‖/‖w0‖", "γ=0.05", "γ=4"], rows)
    L.append("  층별 자세한 값: layers_by_epoch.csv (0 인 층도 행이 있다)")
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
    L.append("[주의] test 는 예전 실험에서도 쓴 공식 MNIST test 라서 blind test 가 아니다. 한 seed 의 한 조건 결과이며, 성능이나 수렴을 다른 실험과 대조하지 않았다.")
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
        except V19Error as exc:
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
    """행 블록 하나의 원소 수 (버퍼 세 개: |w|·w, Δr 후보, 진단용 이전 r). 실제 여유 메모리의 1/4 안, CUDA 2^28 · CPU 2^26 이하."""
    floor = max(L.n_in for L in model.layers)
    cap = (1 << 28) if model.dev.type == "cuda" else (1 << 26)
    free = device_free_bytes(model.dev)
    elems = (1 << 24) if free is None else int(0.25 * free / (np.dtype(model.np_dt).itemsize * 3))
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
            epochs = ask_int("\nepoch 예산", int(SETTINGS["epochs"])) if interactive else int(SETTINGS["epochs"])
        if int(epochs) < 1:
            raise V19Error("epoch 예산은 1 이상이다.")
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
        raise V19Error(f"결과 폴더 {out_root} 의 디스크 여유 {fmt_bytes(free_disk)} 가 부족하다 (checkpoint 한 개 약 {fmt_bytes(ckb)}, last·best·임시 파일에 "
                       f"약 {fmt_bytes(need_disk)} 필요).")
    say(f"  모델 준비: r float32 {fmt_bytes(srec['float32_gain_bytes'])} + 초기 부호 int8 {fmt_bytes(srec['int8_sign_bytes'])} 를 {dev} 에 올리고 "
        "행마다 부호를 만든다 …")
    t1 = time.perf_counter()
    try:
        model = FCModel(layers, ctx["q"], ctx["thr"], ctx["W0"], device=dev, seed=int(S["seed"]))
        sign_rec = model.init_signs()
    except Exception as exc:                                               # noqa: BLE001
        if is_oom(exc):
            raise V19Error(f"{dev} 메모리에 모델 (r·부호 약 {fmt_bytes(model_bytes_estimate(layers))}) 을 올릴 수 없다: {exc}. "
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
        cfg = {"format": RUN_FORMAT, "program": PROGRAM, "version": VERSION, "program_sha256": program_sha(), "created_utc": utc_now(),
               "created_unix": time.time(), "settings": S, "identity": ident, "identity_sha256": sha256_text(dumps(ident, indent=None)),
               "structure": srec,
               "init": {"seed": int(S["seed"]), "sign_stream": f"층 i · 출력행 j 마다 PCG64(SeedSequence([{int(S['seed'])}, {SIGN_STREAM_TAG}, i, j])) "
                                                           "→ n_in 비트 → 부호 ±1 (블록 크기와 무관)",
                        "w0": "w0_ji = 부호_ji / √n_in (float32), r = 0, γ = 1 + r", "layers": sign_rec, "init_sha256": model.init_sha(),
                        "head_init": "H = frozen_stem.npz 의 W0 (10 × 146), 편향 0"},
               "gain_range": {"r": [S["r_min"], S["r_max"]], "gamma": [1 + S["r_min"], 1 + S["r_max"]]},
               "correction": {"formula": CORRECTION_RULE, "note_ko": "이번 실험에서 명시적으로 추가한 학습량 변경 (초기 가중치가 작아 생기는 추가 1/n_in 효과를 없앤다)"},
               "l6": dict(L6_RULE, formula="μ_j = (Σ_m a_m − a_j)/(n_out − 1), g_j = clip(1 + 0.25·(a_j/(μ_j + 1e−6) − 1), 0.5, 2.0); L4 와 n_out = 1 은 g = 1"),
               "head_rule": {"rule": "δ = onehot − p, c = H·h, S = Σ|c|, R = |c|/S (S>0·δ≠0), ΔH = η_head·mean(δ·h·R), d = Σ_k δ·sign(H)·R",
                             "zero_boundary": "약화로 부호를 넘으려는 H 는 0 에서 멈추고 0 인 H 는 0 으로 남는다", "bias": 0},
               "trace": {"ell": "ℓ = d·q·g·1[s>0] (순방향 때의 g)", "ratio": "T = |w·x|/Σ_i |w·x| (0 → 0), d_prev = Σ_j sign(w)·T·ℓ",
                         "matrix": "S = |X̃|·|w|ᵀ, F = ℓ/S, d_prev = |X̃|⊙(F·w), Σ_b ℓx = ℓᵀ·X (X̃ = 표본별 최대값으로 나눈 |X|)",
                         "order": "층 역순 · 출력행 블록마다 갱신 전 w 로 교정 기여를 먼저 더한 뒤 그 블록 r 갱신 · LGN 에서 멈춤"},
               "design_note_ko": "이번 설계에서 연결 확대 · L6 범위 (층 전체) · 입력 수 보정 학습량이 함께 달라졌다 — 결과를 해석할 때 함께 고려한다.",
               "inputs": {"baseline": {"dir": str(bdir), "files": bfiles, "seed": ctx["seed"], "rows": {s: int(len(ctx["split"][s]["idx"])) for s in SPLITS},
                                       "layer_ranges": ctx["ranges"], "checks": ctx["checks"]},
                          "lgn": {"dir": str(ldir), "manifest": LGN_MANIFEST, "manifest_sha256": lgn.man_sha256, "verified_at_start": linfo["verified"],
                                  "identity": linfo["identity"], "checks": linfo["checks"],
                                  "note_ko": "lgn_<분할>.npy 만 연다 (같은 폴더의 v1l3·v2l3 캐시는 쓰지 않는다). test 본문·레이블은 선택 뒤에."},
                          "data_order": {"train": "epoch e 의 순서 = default_rng([seed, 1010, e, 11]).permutation(n) (state 에 순열 sha256 · 첫 8 개 기록)",
                                         "dev_test": "split_ids 순서 그대로"}},
               "memory": {"resident_model_bytes": model_bytes_estimate(layers), "checkpoint_bytes": ckb, "block_plan_at_start": plan},
               "device": backend_describe(dev), "deterministic_warnings": list(_DET_WARNINGS)}
        state = {"format": "cortex_v19/run_state/1", "phase": "train", "created_utc": cfg["created_utc"], "events": [], "sessions": []}
        write_json(run_dir / "config.json", cfg)
        write_json(run_dir / "state.json", state)
    lock = RunLock(run_dir / "run.lock")
    if not lock.acquire():
        raise V19Error(f"다른 프로그램이 이 실행 폴더를 쓰고 있다 (잠김): {run_dir}. 먼저 실행한 창을 끝낸 뒤 다시 한다.")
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
    except V19Error as exc:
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
    say(f"\n모든 인접 층을 완전연결로 구성하는 MNIST TRACE 실험   ({PROGRAM} {VERSION})\n")
    say("  1. 전체 층 완전연결 TRACE 학습 실행")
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
    except V19Error as exc:
        say(f"\n[중단] {exc}")
        return 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="v19 전체 층 완전연결 TRACE 학습. 인자 없이 실행하면 한국어 메뉴 (1 = 실행, 0 = 종료).")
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
    except V19Error as exc:
        say(f"\n[중단] {exc}")
        return 1


# ======================================================================
# 개발 검산 (--self-test; 사용자 메뉴에는 없다). 합성 소규모 구조·합성 자료만 쓴다 — 실제 학습을 시작하지 않는다.
# ======================================================================
TINY_TABLE: tuple[tuple[str, str, int, int], ...] = (
    ("A/L4", "LGN", 7, 5), ("A/L2", "A/L4", 5, 6), ("A/L3", "A/L2", 6, 4),
    ("B/L4", "A/L3", 4, 3), ("B/L2", "B/L4", 3, 4), ("B/L3", "B/L2", 4, 5),
)
TINY_ONE: tuple[tuple[str, str, int, int], ...] = (("C/L4", "LGN", 3, 2), ("C/L2", "C/L4", 2, 1), ("C/L3", "C/L2", 1, 3))


class _Crash(Exception):
    pass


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


def _set_random_r(m: FCModel, rng: Any, scale: float = 0.5) -> None:
    for li, L in enumerate(m.layers):
        m.r[li].copy_(torch.from_numpy(rng.uniform(-scale, scale, (L.n_out, L.n_in)).astype(m.np_dt)))


def _W_np(m: FCModel, li: int) -> np.ndarray:
    L = m.layers[li]
    return m.to_np(m.w_rows(li, 0, L.n_out)).astype(np.float64)


def _ref_forward(m: FCModel, x0: np.ndarray) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """간선마다 반복문으로 쓴 참조 (float64): u = Σ_i w·x, s = max(0, u − θ), a = q·s, g = 전체층 L6 (n = 1 → 1), h = g·a."""
    B = x0.shape[0]
    recs, x = [], np.asarray(x0, np.float64)
    for li, L in enumerate(m.layers):
        W = _W_np(m, li)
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


def _ref_trace(m: FCModel, recs: list[dict[str, np.ndarray]], d_top: np.ndarray, eta: float) -> tuple[list[np.ndarray], dict[str, np.ndarray]]:
    """모든 층을 순방향 당시 값 (갱신 전 w) 으로: ℓ = d·q·g·1[s>0], T = |w·x|/Σ|w·x|, d_prev = Σ_j sign(w)·T·ℓ,
    Δr = η·n_in·w0·mean_b(ℓ·x). 반복문으로 계산한다."""
    d = np.asarray(d_top, np.float64)
    B = d.shape[0]
    drs: list[np.ndarray] = [np.zeros(0)] * len(m.layers)
    d_at: dict[str, np.ndarray] = {}
    for li in range(len(m.layers) - 1, -1, -1):
        L, R = m.layers[li], recs[li]
        W = _W_np(m, li)
        sg = m.to_np(m.sign[li]).astype(np.float64)
        w0 = sg * L.w0_abs
        X = R["x"]
        ell = d * R["q"] * R["g"] * (R["s"] > 0)
        d_at[L.key] = d
        dr = np.zeros((L.n_out, L.n_in))
        for j in range(L.n_out):
            for i in range(L.n_in):
                dr[j, i] = eta * L.n_in * w0[j, i] * sum(ell[b, j] * X[b, i] for b in range(B)) / B
        drs[li] = dr
        if li > 0:
            dp = np.zeros((B, L.n_in))
            for b in range(B):
                for j in range(L.n_out):
                    Sj = sum(abs(W[j, mm] * X[b, mm]) for mm in range(L.n_in))
                    if Sj <= 0.0:
                        continue
                    for i in range(L.n_in):
                        dp[b, i] += np.sign(W[j, i]) * abs(W[j, i] * X[b, i]) / Sj * ell[b, j]
            d = dp
    return drs, d_at


def _ref_head(H: np.ndarray, h: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, D = h.shape
    K = H.shape[0]
    _z, p, _lp = head_forward(H, h)
    dH, d = np.zeros((K, D)), np.zeros((n, D))
    for s in range(n):
        for k in range(K):
            delta = (1.0 if k == y[s] else 0.0) - p[s, k]
            Sk = sum(abs(H[k, i] * h[s, i]) for i in range(D))
            if Sk <= 0.0 or delta == 0.0:
                continue
            for i in range(D):
                R = abs(H[k, i] * h[s, i]) / Sk
                dH[k, i] += delta * h[s, i] * R / n
                d[s, i] += delta * np.sign(H[k, i]) * R
    return dH, d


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

    # ---- B. 초기화
    one = sign_rows(20251011, 3, 0, 40, 146)
    parts = np.concatenate([sign_rows(20251011, 3, a, b, 146) for a, b in ((0, 7), (7, 8), (8, 40))])
    check("부호: 블록을 어떻게 나눠도 같은 행렬 (행마다 독립 흐름)", np.array_equal(one, parts))
    other = sign_rows(20251011, 4, 0, 40, 146)
    check("부호: 모두 ±1 · 서로 다른 행 · 층마다 다른 흐름", set(np.unique(one).tolist()) == {-1, 1}
          and len({r.tobytes() for r in one}) == 40 and not np.array_equal(one, other))
    m64 = _tiny_model(torch.float64)
    w_init = [_W_np(m64, li) for li in range(len(m64.layers))]
    check("w0 는 0 이 아니고 크기 = 1/√n_in (float32), r = 0 → γ = 1",
          all(np.all(np.abs(w) == L.w0_abs) and np.all(w != 0) for w, L in zip(w_init, m64.layers)))
    sha_a = list(m64.sign_sha)
    m64.init_signs()
    check("부호를 다시 만들어도 같다 (재현)", sha_a == m64.sign_sha)

    # ---- C. 순방향 (float64) = 간선 반복문
    rng = np.random.default_rng(3)
    _set_random_r(m64, rng)
    B = 5
    x0 = rng.uniform(0.0, 1.0, (B, 7)) * (rng.uniform(0, 1, (B, 7)) < 0.75)
    x0[1, :] = rng.uniform(0.0, 1.0, 7) * 1e-30                           # 극소 입력 표본
    x0[2, :] = 0.0                                                         # 모두 0 인 표본
    h_ref, recs_ref = _ref_forward(m64, x0)
    h_t, rec = m64.forward(m64._t(x0), record=True)
    fw = max(_rel(m64.to_np(rec[li + 1]["x"]), recs_ref[li + 1]["x"]) for li in range(len(m64.layers) - 1))
    check("순방향 (가중합·θ·ReLU·q·전체층 L6) = 간선 반복문 참조", fw < 1e-12 and _rel(m64.to_np(h_t), h_ref) < 1e-12, f"최대 상대 차 {fw:.1e}")
    m_one = _tiny_model(torch.float64, table=TINY_ONE)
    _h1, rec1 = m_one.forward(m_one._t(np.random.default_rng(4).uniform(0, 1, (3, 3))), record=True)
    check("L6: n_out = 1 인 L2 층은 g = 1, L4 층은 g 없음 (= 1), L2·L3 은 전체층 g", rec1[1]["g"] is not None and bool((rec1[1]["g"] == 1).all())
          and rec[0]["g"] is None and rec[3]["g"] is None and rec[1]["g"] is not None and bool((rec[1]["g"] != 1).any()))
    W0m = _W_np(m64, 0)
    eps = 1e-6
    jac = np.zeros_like(W0m)
    base = m64.to_np(m64._matmul_rows(0, m64._t(x0[:1])))
    for i in range(7):
        xp = x0[:1].copy()
        xp[0, i] += eps
        jac[:, i] = (m64.to_np(m64._matmul_rows(0, m64._t(xp))) - base)[0] / eps
    check("완전연결: 모든 원천 i 가 모든 목적지 j 의 u 에 들어간다 (∂u_j/∂x_i = w_ji ≠ 0)", np.all(np.abs(jac) > 0) and _rel(jac, W0m) < 1e-6)

    # ---- D. TRACE + 보정된 Δr (float64): 제자리 블록 갱신 = 순방향 당시 값으로 모두 계산한 뒤 적용
    hh = m64.to_np(h_t).astype(np.float64)
    yb = np.array([0, 1, 2, 1, 0])
    rule = four_way_rule(m64.H, hh, yb)
    eta = 0.003
    drs_ref, d_ref = _ref_trace(m64, recs_ref, rule["d"], eta)
    r_before = [m64.to_np(r).copy() for r in m64.r]
    w_before = [_W_np(m64, li) for li in range(len(m64.layers))]
    col: list[Any] = []
    m64.backward_update(rec, m64._t(rule["d"]), eta, B, collect=col)
    r_after = [m64.to_np(r).copy() for r in m64.r]
    r_ref = [np.clip(rb + dr, m64.r_lo, m64.r_hi) for rb, dr in zip(r_before, drs_ref)]
    worst = max(_rel(a, b) for a, b in zip(r_after, r_ref))
    dworst = max(_rel(m64.to_np(dv), d_ref[k]) for k, dv, _e in col)
    live = [int((dr != 0).sum()) for dr in drs_ref]
    dlive = [int((d_ref[L.key] != 0).sum()) for L in m64.layers]
    say(f"    참조의 층별 Δr≠0 수 {live} · 도착 교정 d≠0 수 {dlive} (모든 층에서 0 이 아니어야 검사가 의미 있다)")
    check("층 역순·행 블록 제자리 갱신 = 순방향 당시 값으로 모든 Δr 를 먼저 계산해 적용", worst < 1e-12 and all(live), f"r 최대 상대 차 {worst:.1e}")
    check("TRACE 전달 d (T 분모 = 그 행의 모든 입력, sign(w)) = 반복문 참조 · 극소·0 입력 표본 포함", dworst < 1e-12 and all(dlive),
          f"최대 상대 차 {dworst:.1e} · 양·음 교정 {int(sum((d_ref[k] > 0).sum() for k in d_ref))}/{int(sum((d_ref[k] < 0).sum() for k in d_ref))}")
    nz_l4 = int((r_after[0] != r_before[0]).sum())
    check("교정이 V1/L4 에 해당하는 첫 층 (LGN 입력 간선) 까지 도달", nz_l4 > 0, f"바뀐 r {nz_l4} / {m64.layers[0].edges}")
    ell_by = {k: m64.to_np(e) for k, _dv, e in col}
    dw_formula = dw_ideal = 0.0
    rep = max(abs(L.n_in * L.w0_abs ** 2 - 1.0) for L in m64.layers + real)
    for li, L in enumerate(m64.layers):
        mean_lx = (ell_by[L.key].T @ recs_ref[li]["x"]) / B
        unclipped = (r_ref[li] == r_before[li] + drs_ref[li])
        dw = (_W_np(m64, li) - w_before[li])[unclipped]
        dw_formula = max(dw_formula, _rel(dw, (eta * L.n_in * L.w0_abs ** 2 * mean_lx)[unclipped]))
        dw_ideal = max(dw_ideal, _rel(dw, (eta * mean_lx)[unclipped]))
    check("보정식: 클리핑이 없으면 실제 Δw = w0·Δr = η_edge·n_in·w0²·mean(ℓ·x) = η_edge·mean(ℓ·x) (w0·n_in 중복 없음)",
          dw_formula < 1e-12 and dw_ideal < 3.0 * rep + 1e-12,
          f"식 그대로 {dw_formula:.1e} · η·mean(ℓx) 와 {dw_ideal:.1e} (|w0| = float32(1/√n_in) 라서 |n_in·w0² − 1| ≤ {rep:.1e})")
    # 블록 크기 불변 (한 행씩 vs 층 전체)
    m_a, m_b = _tiny_model(torch.float64), _tiny_model(torch.float64)
    for mm in (m_a, m_b):
        _set_random_r(mm, np.random.default_rng(3))
    m_b.block_elems = 1
    outs = []
    for mm in (m_a, m_b):
        ht, rc = mm.forward(mm._t(x0), record=True)
        cl: list[Any] = []
        mm.backward_update(rc, mm._t(rule["d"]), eta, B, collect=cl)
        outs.append(([mm.to_np(r) for r in mm.r], [mm.to_np(dv) for _k, dv, _e in cl], mm.to_np(ht)))
    bw = max([_rel(a, b) for a, b in zip(outs[0][0], outs[1][0])] + [_rel(a, b) for a, b in zip(outs[0][1], outs[1][1])] + [_rel(outs[0][2], outs[1][2])])
    check("블록 크기 불변: 한 행씩 나눠도 층 전체와 같다 (float64)", bw < 1e-13 and len(m_b.blocks(m_b.layers[1])) == m_b.layers[1].n_out,
          f"최대 상대 차 {bw:.1e}")
    # 일반 X·W (양수·음수·0·극소) 의 TRACE 행렬식 = 반복문
    Xg = rng.normal(0, 1, (4, 9))
    Xg[0, :3] = 0.0
    Xg[1] *= 1e-30
    Xg[2, 4] = -1e-35
    Wg = rng.normal(0, 1, (6, 9))
    Wg[0, :] = 0.0
    Wg[1, 2] = 0.0
    Wg[2, 5] = 1e-40
    Wg[3] *= -1e-20
    eg = rng.normal(0, 1, (4, 6))
    dp_ref = np.zeros((4, 9))
    for b in range(4):
        for j in range(6):
            Sj = sum(abs(Wg[j, mm] * Xg[b, mm]) for mm in range(9))
            if Sj > 0:
                for i in range(9):
                    dp_ref[b, i] += np.sign(Wg[j, i]) * abs(Wg[j, i] * Xg[b, i]) / Sj * eg[b, j]
    t64 = trace_rows(torch.from_numpy(Xg), torch.from_numpy(Wg), torch.from_numpy(eg), rows=2).numpy()
    t32 = trace_rows(torch.from_numpy(Xg.astype(np.float32)), torch.from_numpy(Wg.astype(np.float32)), torch.from_numpy(eg.astype(np.float32))).numpy()
    sc = np.abs(dp_ref).max(axis=1, keepdims=True)
    sc = np.where(sc > 0, sc, 1.0)
    check("임의 X·W (양수·음수·0·극소) 의 TRACE 행렬식 = 반복문 (float64 · float32 표본별 비율)", _rel(t64, dp_ref) < 1e-12
          and np.isfinite(t32).all() and float(np.abs(t32 - dp_ref).max() / 1.0) < 1e-4 * float(np.abs(dp_ref).max() + 1)
          and float(np.abs((t32 - dp_ref) / sc).max()) < 1e-4, f"float64 {_rel(t64, dp_ref):.1e}")
    # float32 실제 경로 vs float64 참조, 극소 규모 입력 (1e-36) 에서 넘침 없음
    m32 = _tiny_model(torch.float32, thr_zero=True)
    _set_random_r(m32, np.random.default_rng(3))
    m64z = _tiny_model(torch.float64, thr_zero=True)
    _set_random_r(m64z, np.random.default_rng(3))
    xt = np.random.default_rng(9).uniform(0.1, 1.0, (3, 7)) * 1e-36
    dz = []
    for mm in (m32, m64z):
        ht, rc = mm.forward(mm._t(xt), record=True)
        rl = four_way_rule(mm.H, mm.to_np(ht).astype(np.float64) * 1e36, np.array([0, 1, 2]))
        cl = []
        mm.backward_update(rc, mm._t(rl["d"]), 0.0, 3, collect=cl)
        dz.append([mm.to_np(dv).astype(np.float64) for _k, dv, _e in cl])
    fin = all(np.isfinite(a).all() for a in dz[0])
    z32 = max(float(np.abs(a - b).max() / max(1e-30, np.abs(b).max())) for a, b in zip(dz[0], dz[1]))
    check("극소 입력 (1e-36): 표본별 최대값으로 나눈 비율 → float32 에서도 넘침 없이 float64 와 같다", fin and z32 < 1e-4, f"상대 차 {z32:.1e}")

    # 후보 Δr ≠ 0 · r 변경 · 실제 유효 w 변경 (float32 γ) 을 구별한다
    xs_e = np.random.default_rng(12).uniform(0.0, 1.0, (4, 7)).astype(np.float32)
    ys_e = np.array([0, 1, 2, 1])
    stats_e = []
    act_e = []
    for eta_e in (1e-12, 0.05):
        me = _tiny_model(torch.float32, seed=9, thr_zero=True)               # r = 0 에서 시작 (모든 층에 활성 뉴런이 있는 작은 구성)
        ht, rc = me.forward(me._t(xs_e), record=True)
        act_e.append(min(int(r_["act"].sum()) for r_ in rc))
        rl = four_way_rule(me.H, me.to_np(ht).astype(np.float64), ys_e)
        pr_e: dict[str, Any] = {}
        me.backward_update(rc, me._t(rl["d"]), eta_e, 4, probe=pr_e)
        rs_e = me.r_summary()
        stats_e.append((sum(v["dr_candidates_nonzero"] for v in pr_e.values()), sum(v["r_changed"] for v in pr_e.values()),
                        sum(v["w_changed"] for v in pr_e.values()), sum(v["r_nonzero_frac"] for v in rs_e.values()),
                        sum(v["w_changed_frac"] for v in rs_e.values())))
    (c1, r1, w1, rn1, wf1), (c2, r2, w2, rn2, wf2) = stats_e
    check("후보 Δr ≠ 0 · r 변경 · 실제 유효 w 변경을 따로 센다: 아주 작은 Δr 는 r 만 바꾸고 float32 γ = 1 + r 은 그대로",
          min(act_e) > 0 and c1 > 0 and r1 > 0 and w1 == 0 and rn1 > 0 and wf1 == 0 and w2 > 0 and wf2 > 0,
          f"η 1e-12: 후보 {c1} · r {r1} · 실제 w {w1} / η 0.05: 실제 w {w2}")

    # ---- E. 출력층 네 방향 · 0 경계 · 빈 행 · 혼합 배치
    Hs = np.array([[0.5, -0.4, 0.3, -0.2], [0.6, -0.5, 0.2, -0.1], [-0.3, 0.4, -0.2, 0.0]])
    hs = np.array([[1.0, 2.0, 0.5, 1.5]])
    r1 = four_way_rule(Hs, hs, np.array([0]))
    g1 = r1["G_sum"]
    tgt, wr = g1[0], g1[1:]
    dirs = (tgt[[0, 2]] > 0).all() and (tgt[[1, 3]] > 0).all() and (wr[Hs[1:] < 0] < 0).all() and (wr[Hs[1:] > 0] < 0).all()
    Hn, _st = apply_head(Hs, 0.01 * g1)
    grow = (np.abs(Hn[0, [0, 2]]) > np.abs(Hs[0, [0, 2]])).all() and (np.abs(Hn[0, [1, 3]]) < np.abs(Hs[0, [1, 3]])).all() \
        and (np.abs(Hn[1:][Hs[1:] < 0]) > np.abs(Hs[1:][Hs[1:] < 0])).all() and (np.abs(Hn[1:][Hs[1:] > 0]) < np.abs(Hs[1:][Hs[1:] > 0])).all()
    check("출력층 네 방향: 정답 양수·오답 음수는 |H| 증가, 정답 음수·오답 양수는 |H| 감소", dirs and grow)
    Hz, stopped = apply_head(Hs, 100.0 * g1)
    check("0 경계: 약화로 부호를 넘으려는 H 는 0 에서 멈추고, 0 인 H 는 0 으로 남는다", stopped > 0 and Hz[2, 3] == 0.0
          and not ((np.sign(Hz) != np.sign(Hs)) & (Hz != 0)).any() and bool((Hz[np.sign(Hs) != np.sign(Hz)] == 0).all()),
          f"0 에서 멈춘 수 {stopped}")
    Hz2, _s2 = apply_head(Hz, 100.0 * four_way_rule(Hz, hs, np.array([0]))["G_sum"])
    check("한 번 0 이 된 H 는 그 뒤에도 0 (기여가 없어 R = 0)", bool((Hz2[Hz == 0] == 0).all()))
    r0 = four_way_rule(Hs, np.zeros((1, 4)), np.array([1]))
    check("빈 입력 행 (h = 0): S = 0 → R = 0, 교정·갱신 0, NaN 없음", not r0["R"].any() and not r0["G_sum"].any() and not r0["d"].any()
          and np.isfinite(r0["R"]).all())
    hm = np.abs(rng.normal(0.5, 0.5, (6, 4)))
    hm[3] = 0.0
    ym = np.array([0, 1, 2, 0, 1, 2])
    rm = four_way_rule(Hs, hm, ym)
    ind = [four_way_rule(Hs, hm[i:i + 1], ym[i:i + 1]) for i in range(6)]
    dH_ref, d_ref2 = _ref_head(Hs, hm, ym)
    check("혼합 정답 배치: ΔH = 개별 ΔH 평균 · d = 개별 d · 반복문 참조와 일치",
          _rel(rm["G_sum"] / 6, np.mean([x["G_sum"] for x in ind], axis=0)) < 1e-13
          and max(_rel(rm["d"][i], ind[i]["d"][0]) for i in range(6)) < 1e-13 and _rel(rm["G_sum"] / 6, dH_ref) < 1e-13 and _rel(rm["d"], d_ref2) < 1e-13)

    # ---- F. 저장·복원
    tmp = Path(tempfile.mkdtemp(prefix="v19_selftest_"))
    try:
        mA = _tiny_model(torch.float32, k=10)
        _set_random_r(mA, np.random.default_rng(5), 0.7)
        mA.H = mA.H + 0.01
        meta = mA.write_checkpoint(tmp / "ck.npz", {"x": 1})
        mB = _tiny_model(torch.float32, k=10)
        mB.read_checkpoint(tmp / "ck.npz")
        same = all(torch.equal(a, b) for a, b in zip(mA.r, mB.r)) and np.array_equal(mA.H, mB.H)
        xs = np.random.default_rng(6).uniform(0, 1, (4, 7)).astype(np.float32)
        ys = np.array([1, 5, 9, 0])
        res = []
        for mm in (mA, mB):
            ht, rc = mm.forward(mm._t(xs), record=True)
            rl = four_way_rule(mm.H, mm.to_np(ht).astype(np.float64), ys)
            mm.backward_update(rc, mm._t(rl["d"]), 0.001, 4)
            res.append((mm.to_np(ht), [mm.to_np(r) for r in mm.r]))
        check("저장·복원: r·H 비트 일치 · 복원 뒤 출력과 다음 배치 갱신이 같다", same and np.array_equal(res[0][0], res[1][0])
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
        check("checkpoint 는 np.load 로도 열리고, 초기화 (seed·부호) 가 다른 모델에는 올리지 않는다", npz_ok and refused and meta["params_sha256"])
        mA.dirty = True
        try:
            mA.write_checkpoint(tmp / "dirty.npz", {})
            no_dirty = False
        except IntegrityError:
            no_dirty = not (tmp / "dirty.npz").exists()
        check("배치 도중 (부분 갱신) 모델은 checkpoint 로 쓰지 않는다", no_dirty)

        lk1, lk2 = RunLock(tmp / "run.lock"), RunLock(tmp / "run.lock")
        first, second = lk1.acquire(), lk2.acquire()
        lk1.release()
        third = lk2.acquire()
        lk2.release()
        (tmp / "last.npz.abc123.tmp").write_bytes(b"x" * 10)
        (tmp / "keep.txt").write_bytes(b"y")
        removed = remove_stale_temp_files(tmp)
        check("실행 폴더 잠금 (두 번째 프로그램은 거절, 풀린 뒤에는 잡힘) · 강제 종료로 남은 임시 파일만 정리",
              first and not second and third and removed == [("last.npz.abc123.tmp", 10)] and (tmp / "keep.txt").is_file())

        # ---- G. 학습 실행기: 연속 = Ctrl+C 이어하기 = 배치 도중 오류 뒤 이어하기 = 메모리 부족 복구
        say("    학습 실행기 (작은 구조 · train 40 · dev 16 · test 16 · 배치 8 → 5 배치 · 2 epoch): 연속 / Ctrl+C / 배치 도중 오류 / 메모리 부족 …")
        S = build_settings(2)
        S["batch_size"] = 8
        S["eval_batch"] = 6
        S["save"] = {"min_seconds": 1e9}
        S["progress"] = {"min_seconds": 1e9}
        drng = np.random.default_rng(21)
        data = {s: (drng.uniform(0.0, 1.0, (n, 7)).astype(np.float32) * (drng.uniform(0, 1, (n, 7)) < 0.8),
                    drng.integers(0, N_CLASSES, n).astype(np.int64)) for s, n in (("train", 40), ("dev", 16), ("test", 16))}

        def fresh_run(dirp: Path, clock: Any = None, S_: dict[str, Any] | None = None, fault: Any = None) -> Run:
            mm = _tiny_model(torch.float32, k=10)
            mm._fault = fault
            if not (dirp / "config.json").is_file():
                ensure_dir(dirp)
                write_json(dirp / "config.json", {"format": RUN_FORMAT, "settings": S_ or S, "created_utc": utc_now(), "program_sha256": "self-test",
                                                  "device": {"device_type": "cpu"}, "inputs": {"baseline": {"dir": "합성"}, "lgn": {"dir": "합성"}},
                                                  "structure": structure_record(mm.layers, (10, mm.layers[-1].n_out))})
                write_json(dirp / "state.json", {"format": "cortex_v19/run_state/1", "phase": "train", "events": [], "sessions": []})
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
            seq_before = None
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

        def same_as_cont(dirp: Path) -> bool:
            A1, H1, T1 = final(dirp)
            return A0.keys() == A1.keys() and all(np.array_equal(A0[k], A1[k]) for k in A0) and _jn(H0) == _jn(H1) \
                and T0["accuracy"] == T1["accuracy"] and T0["ce"] == T1["ce"] and T0["confusion"] == T1["confusion"]

        check("Ctrl+C 뒤 이어하기 = 연속 실행 (r·H 비트 일치 · epoch 기록 · test)", intr_ok and same_as_cont(tmp / "intr"),
              f"마지막 저장: {where_text(st_i.get('progress') or {})}")
        check("배치 도중 오류: 부분 갱신 모델은 저장하지 않고, 마지막 checkpoint 에서 같은 순서로 이어 가면 연속 실행과 같다",
              err_ok and same_as_cont(tmp / "err") and any("error" in e for e in st_e.get("events", [])),
              f"오류 뒤 last.npz = {where_text(meta_err['state'])} (seq {seq_before})")
        ev_o = read_json(tmp / "oom" / "state.json").get("events", [])
        check("역방향 도중 메모리 부족: 블록을 줄이고 마지막 checkpoint 로 돌아가 다시 → 연속 실행과 같다", same_as_cont(tmp / "oom")
              and any("oom" in e for e in ev_o), f"사건 {len([e for e in ev_o if 'oom' in e])} 번")
        check("순방향 메모리 부족: 아무것도 바꾸기 전이라 같은 배치를 작은 블록으로 다시 → 연속 실행과 같다", same_as_cont(tmp / "oomf"))
        sel = read_json(tmp / "cont" / "selection.json")
        check("선택 → test 1 회 → 요약 (best epoch 의 best.npz)", T0["params_sha256"] == sel["params_sha256"]
              and (tmp / "cont" / "summary_ko.txt").is_file() and read_json(tmp / "cont" / "state.json")["phase"] == "done", f"best epoch {sel['best_epoch']}")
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
