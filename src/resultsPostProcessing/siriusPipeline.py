"""Export-independent SIRIUS pipeline: download SIRIUS, fix MGF files and run SIRIUS on them.

Ported from the pipe_MZMine scripts (sirius_pipeline.py and fix_SIRIUS_mgfs.py).
"""

import re
import shutil
import subprocess
import tempfile
import traceback
import urllib.request
import zipfile
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Callable

SIRIUS_VERSION = "6.5.4"
SIRIUS_URL = f"https://github.com/sirius-ms/sirius/releases/download/v{SIRIUS_VERSION}/sirius-{SIRIUS_VERSION}-win-x64.zip"
SIRIUS_LOG_NAME = "sirius_annotation.log"
SIRIUS_LOGIN_ERROR = "Login ERROR"

POLARITY_FALLBACK_ADDUCTS = {
    "+": "--AdductSettings.fallback=[[M+H]+,[M+Na]+,[M+K]+,[M-H]-]",
    "-": "--AdductSettings.fallback=[[M-H]-]",
}

PumpEvents = Callable[[], None]


def get_sirius_folder() -> Path:
    """Return <MetExtract root>\\ext_sw\\sirius_<version>, where this SIRIUS version is installed."""
    return Path(__file__).resolve().parent.parent.parent / "ext_sw" / f"sirius_{SIRIUS_VERSION}"


def find_sirius_executable(folder: Path) -> Path | None:
    """Return the SIRIUS command line executable below *folder* (the archive contains its own sirius subfolder)."""
    if not folder.is_dir():
        return None
    return next(folder.rglob("sirius.exe"), None)


def find_sirius_gui_executable(folder: Path) -> Path | None:
    """Return the SIRIUS graphical user interface executable below *folder*, used to start SIRIUS for the login."""
    if not folder.is_dir():
        return None
    return next(folder.rglob("sirius-gui.exe"), None)


def ensure_sirius_executable(pump_events: PumpEvents | None = None) -> Path:
    """Return the SIRIUS executable, downloading and extracting SIRIUS if it is not available yet."""
    existing = find_sirius_executable(get_sirius_folder())
    if existing is not None:
        return existing

    folder = get_sirius_folder()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary_directory:
        archive = Path(temporary_directory) / f"sirius-{SIRIUS_VERSION}-win-x64.zip"

        def update_download_progress(_block_count, _block_size, _total_size):
            if pump_events:
                pump_events()

        urllib.request.urlretrieve(SIRIUS_URL, archive, reporthook=update_download_progress)
        with zipfile.ZipFile(archive) as archive_file:
            for member in archive_file.infolist():
                archive_file.extract(member, folder)
                if pump_events:
                    pump_events()

    executable = find_sirius_executable(folder)
    if executable is None:
        raise RuntimeError(f"SIRIUS executable (sirius.exe) was not found after extraction in {folder}")
    return executable


def _parse_mgf(file_path: Path) -> OrderedDict:
    """Parse an MGF file into an ordered mapping FEATURE_ID -> list of blocks."""
    blocks = OrderedDict()
    current_block = OrderedDict()
    current_feature_id = None

    with open(file_path, "r") as file:
        for line in file:
            line = line.strip()
            if line == "BEGIN IONS":
                current_block = OrderedDict()
            elif line == "END IONS":
                if current_feature_id is None:
                    raise ValueError(f"No FEATURE_ID found in a block of {file_path}")
                blocks.setdefault(current_feature_id, []).append(current_block)
                current_block = OrderedDict()
                current_feature_id = None
            elif line.startswith("Num peaks"):
                current_block.setdefault("spectrumData", []).append(line)
            elif "=" in line:
                key, value = line.split("=", 1)
                if key == "FEATURE_ID":
                    current_feature_id = value.strip()
                current_block[key.strip()] = value.strip()
            else:
                current_block.setdefault("spectrumData", []).append(line)
    return blocks


def _write_mgf(blocks: OrderedDict, file_path: Path) -> None:
    with open(file_path, "w") as file:
        for feature_blocks in blocks.values():
            for block in feature_blocks:
                file.write("BEGIN IONS\n")
                for key, value in block.items():
                    if key != "spectrumData":
                        file.write(f"{key}={value}\n")
                for line in block.get("spectrumData", []):
                    file.write(f"{line}\n")
                file.write("END IONS\n\n")


def fix_mgf_file(file_path: Path) -> None:
    """Make FEATURE_IDs unique per MS/MS spectrum (in place) and attach the MS1 spectrum to each MS/MS spectrum."""
    blocks = _parse_mgf(file_path)

    new_blocks = OrderedDict()
    unique_id_counter = 1
    for feature_blocks in blocks.values():
        ms1_blocks = [block for block in feature_blocks if block.get("MSLEVEL") == "1"]
        ms2_blocks = [block for block in feature_blocks if block.get("MSLEVEL") == "2"]
        if len(ms1_blocks) > 1:
            raise ValueError(f"More than one MS1 spectrum for FEATURE_ID {feature_blocks[0].get('FEATURE_ID')} in {file_path}")

        for ms2_block in ms2_blocks:
            ms2_block = ms2_block.copy()
            feature_id = ms2_block["FEATURE_ID"]
            if re.match(r"^\d+__", feature_id):
                feature_id = f"{unique_id_counter}_{feature_id}"
                ms2_block["FEATURE_ID"] = feature_id
            unique_id_counter += 1

            if ms1_blocks:
                ms1 = ms1_blocks[0].copy()
                ms1["FEATURE_ID"] = feature_id
                new_blocks.setdefault(feature_id, []).extend([ms1, ms2_block])
            else:
                new_blocks.setdefault(feature_id, []).append(ms2_block)

    _write_mgf(new_blocks, file_path)


def _sirius_command(sirius: Path, work_mgf: Path, output: Path, polarity: str) -> list[str]:
    return [
        str(sirius),
        "--input",
        str(work_mgf),
        "--output",
        str(output),
        "config",
        "--IsotopeSettings.filter=true",
        "--CandidateFormulas=,",
        "--FormulaSettings.enforced=H,C,N,O,P",
        "--Timeout.secondsPerInstance=0",
        "--AlgorithmProfile=orbitrap",
        "--AdductSettings.ignoreDetectedAdducts=false",
        "--AdductSettings.prioritizeInputFileAdducts=true",
        "--UseHeuristic.useHeuristicAboveMz=300",
        "--IsotopeMs2Settings=IGNORE",
        "--MS2MassDeviation.allowedMassDeviation=15.0ppm",
        "--FormulaSearchSettings.performDeNovoBelowMz=400.0",
        "--FormulaSearchSettings.applyFormulaConstraintsToDatabaseCandidates=false",
        "--EnforceElGordoFormula=true",
        "--NumberOfCandidatesPerIonization=1",
        POLARITY_FALLBACK_ADDUCTS[polarity],
        "--FormulaSearchSettings.performBottomUpAboveMz=0",
        "--FormulaSearchSettings.applyFormulaConstraintsToBottomUp=false",
        "--UseHeuristic.useOnlyHeuristicAboveMz=650",
        "--FormulaSearchDB=,",
        "--Timeout.secondsPerTree=0",
        "--AdductSettings.enforced=,",
        "--FormulaSettings.detectable=B,S,Cl,Se,Br",
        "--NumberOfCandidates=10",
        "--FormulaResultThreshold=true",
        "--ExpansiveSearchConfidenceMode.confidenceScoreSimilarityMode=APPROXIMATE",
        "--StructureSearchDB=BOKU_iBAM,CHEBI,COCONUT,GNPS,KEGG,LOTUS,PLANTCYC,SUPERNATURAL",
        "--RecomputeResults=false",
        "spectra-search",
        "formulas",
        "fingerprints",
        "classes",
        "structures",
        "summaries",
        "--top-k-summary=15",
    ]


def write_sirius_log(log_path: Path, message: str) -> None:
    """Append a timestamped line to the SIRIUS log file in the results folder."""
    with open(log_path, "a", encoding="utf-8") as file:
        file.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}\n")


def write_sirius_exception(log_path: Path, context: str, ex: BaseException) -> None:
    """Append an error message with its traceback to the SIRIUS log file."""
    write_sirius_log(log_path, f"ERROR {context}: {ex}\n{''.join(traceback.format_exception(type(ex), ex, ex.__traceback__))}")


def annotate_mgf(mgf: Path, polarity: str, sirius: Path, log_path: Path) -> Path:
    """Copy *mgf* into its own output folder, fix it and run SIRIUS on it. Returns the output folder."""
    outdir = mgf.parent / mgf.stem
    outdir.mkdir(exist_ok=True)
    work_mgf = outdir / mgf.name
    shutil.copy2(mgf, work_mgf)
    fix_mgf_file(work_mgf)

    command = _sirius_command(sirius, work_mgf, outdir / f"{mgf.stem}.sirius", polarity)
    write_sirius_log(log_path, f"Running SIRIUS on {work_mgf} (working folder {outdir})")
    write_sirius_log(log_path, f"Command: {' '.join(command)}")
    process = subprocess.Popen(command, cwd=outdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    assert process.stdout is not None
    login_error = False
    for line in process.stdout:
        write_sirius_log(log_path, f"    {line.rstrip()}")
        login_error = login_error or SIRIUS_LOGIN_ERROR in line
    returncode = process.wait()
    write_sirius_log(log_path, f"SIRIUS finished for {mgf.name} with exit code {returncode}")
    # SIRIUS 6 exits with code 0 when it is not logged in, so the output is checked as well
    if login_error:
        raise RuntimeError(f"SIRIUS is not logged in: start SIRIUS, log in and rerun the annotation (see {log_path})")
    if returncode != 0:
        raise RuntimeError(f"SIRIUS failed for {mgf.name} (exit code {returncode}); see {log_path}")
    return outdir


def run_sirius_pipeline(mgfs_by_polarity: dict[str, list[Path]], sirius: Path, log_path: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Run SIRIUS on all MGF files. Returns the output folders per polarity and the error messages of failed files."""
    folders_by_polarity: dict[str, list[str]] = {}
    errors: list[str] = []
    write_sirius_log(log_path, f"SIRIUS {SIRIUS_VERSION} executable: {sirius}")
    for polarity, mgfs in mgfs_by_polarity.items():
        for mgf in mgfs:
            try:
                folders_by_polarity.setdefault(polarity, []).append(str(annotate_mgf(mgf, polarity, sirius, log_path)))
            except Exception as ex:
                write_sirius_exception(log_path, f"annotating {mgf.name}", ex)
                errors.append(str(ex))
    return folders_by_polarity, errors
