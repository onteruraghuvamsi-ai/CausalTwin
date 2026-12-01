
from pathlib import Path
from importlib.metadata import version
from datetime import datetime

import platform
import subprocess
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "benchmarks"

OUTPUT.mkdir(exist_ok=True)


def powershell(command):

    try:

        result = subprocess.check_output(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                command
            ],
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        return result.strip()

    except Exception:

        return "Unavailable"


def get_version(package):

    try:
        return version(package)

    except Exception:
        return "Not installed"


cpu = powershell(
    "(Get-CimInstance Win32_Processor).Name"
)

cores = powershell(
    "(Get-CimInstance Win32_Processor).NumberOfCores"
)

ram = powershell(
    "[math]::Round("
    "(Get-CimInstance Win32_ComputerSystem)"
    ".TotalPhysicalMemory / 1GB, 2)"
)

gpu = powershell(
    "(Get-CimInstance Win32_VideoController).Name"
)

profile = {
    "project": "CausalTwin",

    "generated_at": datetime.now()
        .astimezone().isoformat(),

    "hardware": {
        "processor": cpu,
        "physical_cores": cores,
        "logical_processors": os.cpu_count(),
        "installed_ram_gib": ram,
        "graphics_adapters": gpu.splitlines(),
        "architecture": platform.machine()
    },

    "software": {
        "operating_system": platform.platform(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "nodejs": powershell("node --version"),
        "npm": powershell("npm --version")
    },

    "ai_libraries": {
        package: get_version(package)

        for package in [
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "tigramite",
            "joblib",
            "networkx",
            "matplotlib",
            "fastapi",
            "uvicorn",
            "pydantic"
        ]
    },

    "ai_configuration": {
        "failure_prediction": "Random Forest",
        "causal_discovery": "PCMCI",
        "structural_mechanisms": 7,
        "adaptation_model": "Logistic Regression",
        "monte_carlo_paths": 128,
        "forecast_horizon_minutes": 40,
        "observational_records": 20000,
        "system_events": 791,
        "intervention_records": 2000,
        "data_type": "Synthetic",
        "compute_mode": "CPU-based ML",
        "runtime_llm_required": False,
        "runtime_token_usage": "Not applicable",
        "vector_database_required": False
    }
}

try:

    gpu_details = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader"
        ],
        text=True,
        stderr=subprocess.DEVNULL
    ).strip()

    profile["hardware"]["nvidia_gpu_details"] = (
        gpu_details
    )

except Exception:

    profile["hardware"]["nvidia_gpu_details"] = (
        "Unavailable through nvidia-smi"
    )


print("=" * 65)
print("CAUSALTWIN - HARDWARE AND SOFTWARE PROFILE")
print("=" * 65)

for section in [
    "hardware",
    "software",
    "ai_libraries",
    "ai_configuration"
]:

    print(f"\n{section.upper()}")
    print("-" * 65)

    for key, value in profile[section].items():

        print(f"{key:32s}: {value}")


path = OUTPUT / "hardware_profile.json"

with open(path, "w", encoding="utf-8") as file:

    json.dump(
        profile,
        file,
        indent=4
    )


print("\n" + "=" * 65)
print("HARDWARE PROFILING COMPLETED")
print("=" * 65)

print(f"Report saved in: {path}")
