#!/usr/bin/env python3
"""Create minimal synthetic datasets at paths expected by static_defines.py (Linux cwd-relative)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)
N = 120

DATAPATH = Path(r"G:\Drives compartilhados\MED-DCC\Outros_Projetos\TDAH")
EDUARDO = Path(
    r"D:\OneDrive - Universidade Federal de Minas Gerais\01_pesquisa\TDAH\Base de Dados Eduardo"
)


def _mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def build_nitida() -> pd.DataFrame:
    data: dict[str, object] = {}

    data["TDAH"] = RNG.integers(0, 2, size=N)

    for col in [
        "Enurese",
        "Encoprese",
        "TOD",
        "TC",
        "Pânico",
        "TAS",
        "Fobia.Social",
        "Ago.FE",
        "TAG",
        "TOC",
        "Tiques",
        "Depressão",
        "Mania",
        "Psicose",
        "TEPT",
        "Anorexia",
        "Bulimia",
        "Fumo",
        "Alcool",
        "TEA",
    ]:
        data[col] = RNG.integers(0, 2, size=N)

    for i in range(1, 25):
        data[f"SNAP.{i}"] = RNG.integers(0, 4, size=N)

    for prefix in ("ASRS.mãe", "ASRS.pai", "BDI.mãe", "BDI.pai"):
        for i in range(1, 22):
            data[f"{prefix}.{i}"] = RNG.integers(0, 4, size=N)

    for suffix in (
        "esporte.",
        "atividades.",
        "organização.",
        "tarefas.",
        "interação.",
        "desempenho.",
        "amigos",
    ):
        data[f"CBCL.{suffix}"] = RNG.integers(0, 3, size=N)

    data["idade_meses"] = RNG.integers(72, 180, size=N)
    data["sono.em.horas"] = RNG.integers(6, 11, size=N)
    data["numero.de.irmaos"] = RNG.integers(0, 4, size=N)
    data["comprimento.nascimento.cm"] = RNG.integers(45, 55, size=N)
    data["IRS"] = RNG.integers(0, 5, size=N)

    data["Medicação.Atual"] = RNG.choice([0.0, 1.0, 3.0, 4.0, 6.0, 7.0], size=N)
    data["Origem"] = RNG.integers(0, 2, size=N)
    data["Instituição"] = RNG.integers(0, 2, size=N)
    data["TDAH.subtipo"] = RNG.integers(0, 2, size=N)
    data["Diagnóstico.relatado"] = RNG.integers(0, 2, size=N)
    data["CCEB.2015_Classe"] = RNG.integers(0, 3, size=N)

    data["IDATE.mãe.Estado"] = RNG.integers(1, 5, size=N)
    data["IDATE.mãe.Traço"] = RNG.integers(1, 5, size=N)
    data["IDATE.pai.Estado"] = RNG.integers(1, 5, size=N)
    data["IDATE.pai.Traço"] = RNG.integers(1, 5, size=N)

    data["Peso.ATUAL.estudante"] = RNG.uniform(20.0, 40.0, size=N).round(1)
    data["Altura.ATUAL.estudante"] = RNG.uniform(120.0, 160.0, size=N).round(1)

    # Columns dropped by regex filters (harmless if present)
    # Date columns are excluded by treatment; keep numeric to avoid mixed dtypes in pandas 3.
    data["Data_aplicação"] = np.arange(N)
    data["Data_nascimento"] = np.arange(N) + 1000
    data["Informante"] = RNG.integers(0, 2, size=N)
    data["KSADS.foo"] = RNG.integers(0, 2, size=N)
    data["CARS.foo"] = RNG.integers(0, 2, size=N)

    return pd.DataFrame(data)


def build_snap_adhd() -> pd.DataFrame:
    cols = {f"SNAP.{i}": RNG.integers(0, 4, size=N) for i in range(1, 25)}
    cols["TDAH"] = RNG.integers(0, 2, size=N)
    return pd.DataFrame(cols)


def build_treated_nitida() -> pd.DataFrame:
    snap_cols = [f"SNAP.{i}" for i in range(1, 25)]
    df = pd.DataFrame({c: RNG.integers(0, 4, size=N) for c in snap_cols})
    df["diag_TDAH"] = RNG.integers(0, 2, size=N)
    return df


def main() -> None:
    _mkdir(DATAPATH)
    _mkdir(EDUARDO)
    os.makedirs("results/treated", exist_ok=True)
    os.makedirs("results/analisys", exist_ok=True)

    nitida = build_nitida()
    # Match static_defines string concat (backslash before filename, not Path "/").
    nitida_path = str(DATAPATH) + "\\" + "nitida24dez2020_preprocessed.xlsx"
    nitida.to_excel(nitida_path, index=False)

    snap = build_snap_adhd()
    snap_path = str(EDUARDO) + "\\" + "ADHD_SNAP.xlsx"
    snap.to_excel(snap_path, index=False)

    treated = build_treated_nitida()
    treated_path = str(EDUARDO) + "\\" + "nitida_treated.csv"
    treated.to_csv(treated_path, index=False)

    print(f"Wrote NITIDA ({nitida.shape}) -> {DATAPATH}")
    print(f"Wrote SNAP_ADHD ({snap.shape}) -> {EDUARDO}")
    print(f"Wrote TREATED_NITIDA ({treated.shape}) -> {EDUARDO}")


if __name__ == "__main__":
    main()
