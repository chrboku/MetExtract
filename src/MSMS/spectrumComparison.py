"""Spectrum identifiers (USI) of loaded MS/MS spectra and matchms based comparison of two spectra."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

try:
    from matchms import Spectrum as MatchmsSpectrum
    from matchms import similarity as matchms_similarity
    from matchms.filtering import normalize_intensities as matchms_normalize_intensities

    MATCHMS_AVAILABLE = True
except Exception:  # pragma: no cover - matchms is optional
    MATCHMS_AVAILABLE = False

USI_COLLECTION = "MetExtract"
_RAW_EXTENSIONS = (".mzxml", ".mzml")
_USI_PATTERN = re.compile(r"^\s*mzspec:([^:]+):(.+?):scan:(\d+)\s*$", re.IGNORECASE)


def _run_name(file_key: str) -> str:
    name = os.path.basename(str(file_key))
    if name.lower().endswith(_RAW_EXTENSIONS):
        name = os.path.splitext(name)[0]
    return name


def build_usi(file_key: str, scan_id: int) -> str:
    """Builds the identifier of an MS/MS spectrum.

    Args:
        file_key (str): Path or name of the raw file the spectrum was measured in.
        scan_id (int): Id (scan number) of the MS/MS spectrum in that file.

    Returns:
        str: The identifier, e.g. ``mzspec:MetExtract:sample01:scan:1234``.
    """
    return f"mzspec:{USI_COLLECTION}:{_run_name(file_key)}:scan:{int(scan_id)}"


def parse_usi(usi: str) -> Tuple[str, int]:
    """Splits a spectrum identifier into raw file name (without extension) and scan id.

    Args:
        usi (str): Identifier as created by build_usi.

    Returns:
        Tuple[str, int]: The raw file name and the spectrum id.

    Raises:
        ValueError: If the text is not a valid identifier.
    """
    match = _USI_PATTERN.match(usi or "")
    if match is None:
        raise ValueError(f"'{usi}' is not a valid spectrum identifier (expected mzspec:{USI_COLLECTION}:<file name>:scan:<id>)")
    return match.group(2), int(match.group(3))


@dataclass
class SpectrumData:
    """A centroided MS/MS spectrum, sorted by m/z."""

    usi: str
    mz: np.ndarray
    intensity: np.ndarray
    precursor_mz: float = 0.0
    description: str = ""

    @classmethod
    def from_scan(cls, scan: Any, file_key: str) -> "SpectrumData":
        mz = np.asarray(scan.mz_list, dtype=float)
        intensity = np.asarray(scan.intensity_list, dtype=float)
        order = np.argsort(mz)
        precursor = float(getattr(scan, "precursor_mz", 0.0) or 0.0)
        description = f"precursor m/z {precursor:.4f}, RT {float(scan.retention_time) / 60.0:.2f} min, {len(mz)} fragments"
        return cls(build_usi(file_key, scan.id), mz[order], intensity[order], precursor, description)

    def filtered(self, min_relative_intensity_pct: float) -> "SpectrumData":
        """Returns the spectrum without fragments below a percentage of its most abundant fragment."""
        if min_relative_intensity_pct <= 0.0 or self.intensity.size == 0:
            return self
        keep = self.intensity >= self.intensity.max() * min_relative_intensity_pct / 100.0
        return SpectrumData(self.usi, self.mz[keep], self.intensity[keep], self.precursor_mz, self.description)

    def relative_intensity(self) -> np.ndarray:
        """Intensities in percent of the most abundant fragment."""
        top = self.intensity.max() if self.intensity.size else 0.0
        return self.intensity / top * 100.0 if top > 0 else np.zeros_like(self.intensity)

    def to_matchms(self) -> Any:
        spectrum = MatchmsSpectrum(mz=self.mz, intensities=self.intensity, metadata={"precursor_mz": self.precursor_mz})
        return matchms_normalize_intensities(spectrum)


def find_spectrum(loaded_files: Mapping[str, Any], usi: str) -> SpectrumData:
    """Looks up the MS/MS spectrum with the given identifier in the loaded raw files.

    Args:
        loaded_files (Mapping[str, Any]): Loaded raw files (file path -> object with an ``MS2_list``).
        usi (str): Identifier as created by build_usi.

    Returns:
        SpectrumData: The spectrum.

    Raises:
        ValueError: If the identifier is invalid, the file is not loaded or the file has no such spectrum.
    """
    run, scan_id = parse_usi(usi)
    candidates = [key for key in loaded_files if str(key).lower().endswith(_RAW_EXTENSIONS) and _run_name(key).lower() == run.lower()]
    if not candidates:
        raise ValueError(f"The raw file '{run}' is not loaded.")
    for key in candidates:
        for scan in getattr(loaded_files[key], "MS2_list", None) or []:
            if scan.id == scan_id:
                return SpectrumData.from_scan(scan, key)
    raise ValueError(f"The file '{run}' does not contain the MS/MS spectrum {scan_id}.")


@dataclass
class Param:
    """A parameter of a matchms similarity class."""

    name: str
    label: str
    default: Any
    minimum: float = 0.0
    maximum: float = 1.0e6
    choices: Optional[List[str]] = None
    tooltip: str = ""


_TOL = Param("tolerance", "m/z tolerance (Da)", 0.01, 0.0001, 10.0, tooltip="Fragments closer than this are matched")
_MZ_POWER = Param("mz_power", "m/z power", 0.0, 0.0, 10.0, tooltip="Weights fragments by m/z^power")
_INT_POWER = Param("intensity_power", "Intensity power", 1.0, 0.0, 10.0, tooltip="Weights fragments by intensity^power")
_BIN_WIDTH = Param("bin_width", "Bin width (Da)", 1.0, 0.0001, 100.0, tooltip="Width of the m/z bins")


@dataclass
class Algorithm:
    """A matchms similarity algorithm with its parameters."""

    name: str
    cls_name: str
    params: List[Param]

    def create(self, values: Dict[str, Any]) -> Any:
        return getattr(matchms_similarity, self.cls_name)(**self.values(values))

    def values(self, shared: Dict[str, Any]) -> Dict[str, Any]:
        """Defaults of all parameters, overridden by the shared parameters this algorithm uses.

        bin_width is only applied to BinnedEmbeddingSimilarity; the binning of BlinkCosine is a fine internal
        grid rather than a comparison resolution."""
        result = {p.name: p.default for p in self.params}
        for name, value in shared.items():
            if name in result and (name != "bin_width" or self.cls_name == "BinnedEmbeddingSimilarity"):
                result[name] = value
        return result


ALGORITHMS: Dict[str, Algorithm] = {}
if MATCHMS_AVAILABLE:
    _cosine_params = [_TOL, _MZ_POWER, _INT_POWER]
    _candidates = [
        Algorithm("CosineGreedy", "CosineGreedy", _cosine_params),
        Algorithm("CosineHungarian", "CosineHungarian", _cosine_params),
        Algorithm("CosineLinear", "CosineLinear", _cosine_params),
        Algorithm("ModifiedCosineGreedy", "ModifiedCosineGreedy", _cosine_params),
        Algorithm("ModifiedCosineHungarian", "ModifiedCosineHungarian", _cosine_params),
        Algorithm(
            "NeutralLossesCosine",
            "NeutralLossesCosine",
            _cosine_params + [Param("ignore_peaks_above_precursor", "Ignore fragments above precursor", True)],
        ),
        Algorithm(
            "BlinkCosine",
            "BlinkCosine",
            [
                _TOL,
                Param("bin_width", "Bin width (Da)", 0.001, 0.0001, 100.0, tooltip="Width of the m/z bins"),
                _MZ_POWER,
                _INT_POWER,
                Param("min_relative_intensity", "Min. rel. intensity (0-1)", 0.01, 0.0, 1.0),
                Param("crop_above_precursor", "Crop fragments above precursor", True),
                Param("clip_to_one", "Clip score to 1", True),
            ],
        ),
        Algorithm(
            "FlashSimilarity",
            "FlashSimilarity",
            [
                Param("score_type", "Score type", "spectral_entropy", choices=["spectral_entropy", "cosine"]),
                Param("matching_mode", "Matching mode", "fragment", choices=["fragment", "neutral_loss", "hybrid"]),
                Param("tolerance", "m/z tolerance", 0.02, 0.0001, 1000.0, tooltip="In Da, or in ppm if 'Tolerance in ppm' is checked"),
                Param("use_ppm", "Tolerance in ppm", False),
                Param("remove_precursor", "Remove precursor", False),
                Param("noise_cutoff", "Noise cutoff (0-1)", 0.01, 0.0, 1.0),
            ],
        ),
        Algorithm(
            "BinnedEmbeddingSimilarity",
            "BinnedEmbeddingSimilarity",
            [
                Param("similarity", "Similarity", "cosine", choices=["cosine", "euclidean"]),
                Param("max_mz", "Max. m/z", 1005.0, 1.0, 100000.0),
                _BIN_WIDTH,
                _INT_POWER,
            ],
        ),
    ]
    ALGORITHMS = {a.name: a for a in _candidates if hasattr(matchms_similarity, a.cls_name)}


def _extract_score(result: Any) -> Tuple[Optional[float], Optional[int]]:
    """Returns (score, number of matched fragments) of the result of a matchms pair() call."""
    try:
        return float(result["score"]), (int(result["matches"]) if "matches" in result.dtype.names else None)
    except (TypeError, IndexError, ValueError, KeyError, AttributeError):
        pass
    try:
        return float(result), None
    except (TypeError, ValueError):
        pass
    try:
        return float(result[0]), int(result[1])
    except (TypeError, IndexError, ValueError):
        return None, None


def score_pair(algorithm: Algorithm, values: Dict[str, Any], spec_a: SpectrumData, spec_b: SpectrumData) -> Tuple[Optional[float], Optional[int], str]:
    """Scores two spectra.

    Returns:
        Tuple[Optional[float], Optional[int], str]: Score and number of matched fragments (None if not
        available) and an error message (empty on success).
    """
    if spec_a.mz.size == 0 or spec_b.mz.size == 0:
        return None, None, "A spectrum has no fragments"
    try:
        result = algorithm.create(values).pair(spec_a.to_matchms(), spec_b.to_matchms())
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"
    score, matches = _extract_score(result)
    return score, matches, "" if score is not None else "No score returned"


def match_fragments(spec_a: SpectrumData, spec_b: SpectrumData, tolerance: float) -> Tuple[np.ndarray, np.ndarray]:
    """Determines which fragments of each spectrum have a counterpart in the other spectrum.

    Args:
        spec_a (SpectrumData): First spectrum.
        spec_b (SpectrumData): Second spectrum.
        tolerance (float): Maximum m/z difference (Da) of matching fragments.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Boolean arrays (matched in A, matched in B).
    """
    if spec_a.mz.size == 0 or spec_b.mz.size == 0:
        return np.zeros(spec_a.mz.size, dtype=bool), np.zeros(spec_b.mz.size, dtype=bool)
    pairs = np.abs(spec_a.mz[:, None] - spec_b.mz[None, :]) <= tolerance
    return pairs.any(axis=1), pairs.any(axis=0)


def intensity_explained(spectrum: SpectrumData, matched: np.ndarray) -> Tuple[float, float]:
    """Returns the percentage of the total fragment intensity of a spectrum carried by matching and by unique fragments."""
    total = float(spectrum.intensity.sum())
    if total <= 0.0:
        return 0.0, 0.0
    matching = float(spectrum.intensity[matched].sum()) / total * 100.0
    return matching, 100.0 - matching
