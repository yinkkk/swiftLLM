"""
GPU specs and the roofline model.

    gpus.py       datasheet numbers per GPU model, with sources
    measured/     ceilings measured on our own cards (<host>-gpu<N>.json), from measure.py
    roofline.py   time lower bound of an op from FLOPs and bytes
    measure.py    measure achievable GEMM TFLOPS and memory bandwidth on one GPU

Background notes on each GPU go in docs/hardware/.
"""

import json
import os
import socket

from runspec.hardware.gpus import GPUS, UNITS, GPUSpec
from runspec.hardware.roofline import bound, ceilings

MEASURED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "measured")


def measured_path(physical_gpu: str, host: str | None = None) -> str:
    return os.path.join(MEASURED_DIR, f"{host or socket.gethostname()}-gpu{physical_gpu}.json")


def load_measured(physical_gpu: str, host: str | None = None) -> dict | None:
    path = measured_path(physical_gpu, host)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
