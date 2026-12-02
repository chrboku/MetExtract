"""Import the results of a SIRIUS annotation session (CANOPUS, de novo structures, molecular
formulas, spectral library matches and structure database predictions) into the
"5_Annotated_Compounds" / "5_Annotated_SumFormulas" sheets of a MetExtract results file.

SIRIUS identifies features via the column "mappingFeatureId", which corresponds to the "Num" column of the results file (it is written
as FEATURE_ID into the MGF files exported by MetExtract).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Callable

import polars as pl

from ..formulaTools import formulaTools
from ..isotopeScoring import compute_isotope_pattern, isotope_ratio_columns
from ..PolarsDB import PolarsDB

COMPOUNDS_SHEET = "5_Annotated_Compounds"
SUMFORMULAS_SHEET = "5_Annotated_SumFormulas"
SIRIUS_PREFIX = "SIRIUS //"
SIRIUS_COLUMN_PREFIX = "SIRIUS_"
PROBABILITY_SUFFIX = " Probability"

# Sheets (most processed first) the feature information is taken from
FEATURE_SHEETS = ["5_Annotated", "4_Convoluted", "3_Reintegrated", "2_StatColumns", "1_Bracketed"]

# Maximum allowed deviation (Da) between SIRIUS' "ionMass" (rounded to 3 decimals) and the
# feature's native (MZ) or labeled (L_MZ) m/z for a mappingFeatureId <-> Num match to be accepted
ION_MASS_TOLERANCE = 0.01

_fT = formulaTools()


@dataclass(frozen=True)
class SiriusFile:
    """Description of one SIRIUS summary file and where its rows are imported to.

    Attributes:
        file_name (str): Name of the tsv file in the SIRIUS output folder.
        kind (str): "canopus", "structure", "spectral" or "formula" (determines the column mapping).
        type_label (str): Annotation type written into the DB name ("SIRIUS // <type> // <hit>").
        hit_label (str): Hit label written into the DB name.
        id_column (str): Column holding the feature id (corresponds to "Num" of the results file).
    """

    file_name: str
    kind: str
    type_label: str
    hit_label: str
    id_column: str = "mappingFeatureId"

    @property
    def db_name(self) -> str:
        """str: Name written to the DB_Name (compounds) or Element_Class (sum formulas) column."""
        return f"{SIRIUS_PREFIX} {self.type_label} // {self.hit_label}"

    @property
    def target_sheet(self) -> str:
        """str: Name of the results-file sheet the rows of this file are added to."""
        return SUMFORMULAS_SHEET if self.kind == "formula" else COMPOUNDS_SHEET


SIRIUS_FILES = [
    SiriusFile("canopus_formula_summary.tsv", "canopus", "Canopus", "top1"),
    SiriusFile("canopus_formula_summary-15.tsv", "canopus", "Canopus", "top15"),
    SiriusFile("canopus_structure_summary.tsv", "canopus", "Canopus", "structure"),
    SiriusFile("denovo_structure_identifications.tsv", "structure", "De Novo Structure Annotations", "top1"),
    SiriusFile("denovo_structure_identifications_top-15.tsv", "structure", "De Novo Structure Annotations", "top15"),
    SiriusFile("spectral_matches.tsv", "spectral", "Spectral Matches", "top1"),
    SiriusFile("spectral_matches_top-15.tsv", "spectral", "Spectral Matches", "top15"),
    SiriusFile("structure_identifications.tsv", "structure", "Structure Annotations", "top1"),
    SiriusFile("structure_identifications_top-15.tsv", "structure", "Structure Annotations", "top15"),
    SiriusFile("formula_identifications.tsv", "formula", "Formulas", "top1"),
    SiriusFile("formula_identifications_top-15.tsv", "formula", "Formulas", "top15"),
]


def _feature_key(value) -> str | None:
    """Normalize a feature id (int, float, or string such as "69" / "69.0") to a comparable string.

    Args:
        value (object): Raw feature id.

    Returns:
        str | None: Normalized id, or None if the value is empty.
    """
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        as_float = float(text)
        if as_float.is_integer():
            return str(int(as_float))
    except ValueError:
        pass
    return text


def _to_float(value) -> float | None:
    """Convert a value to float, returning None for empty or unparsable values.

    Args:
        value (object): Value to convert.

    Returns:
        float | None: Converted value.
    """
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _formula_mass(formula) -> float | None:
    """Monoisotopic mass of a sum formula; charged formulas (e.g. "C6H13O6+") yield the ion m/z.

    Args:
        formula (str | None): Sum formula.

    Returns:
        float | None: Mass, or None if the formula cannot be parsed.
    """
    if not formula:
        return None
    try:
        elems, charge = _fT.parseFormulaWithCharge(str(formula))
        return _fT.calcMolWeight(elems, charge=charge)
    except Exception:
        return None


def _cast_sirius_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Cast all-string SIRIUS columns to Int64/Float64 where every non-empty value is numeric.

    Id columns (e.g. "formulaId", "alignedFeatureId") are kept as strings as they exceed the
    precision of Excel numbers. Non-finite values (e.g. SIRIUS' "-Infinity" confidence scores)
    become empty, as they cannot be written to Excel.

    Args:
        df (pl.DataFrame): Table read with all columns as strings.

    Returns:
        pl.DataFrame: Table with numeric columns converted.
    """
    casts = []
    for col in df.columns:
        if col.lower().endswith("id") or col.lower().endswith("ids"):
            continue
        series = df[col].replace("", None)
        non_null = series.drop_nulls()
        if non_null.len() == 0:
            continue
        for dtype in (pl.Int64, pl.Float64):
            converted = series.cast(dtype, strict=False)
            if converted.drop_nulls().len() == non_null.len():
                casts.append(converted.alias(col))
                break
    if not casts:
        return df
    df = df.with_columns(casts)
    float_cols = [s.name for s in casts if s.dtype == pl.Float64]
    return df.with_columns(pl.when(pl.col(c).is_finite()).then(pl.col(c)).alias(c) for c in float_cols)


def read_sirius_file(path: str) -> pl.DataFrame:
    """Read a SIRIUS summary tsv file in one go.

    Args:
        path (str): Path to the tsv file.

    Returns:
        pl.DataFrame: File contents with numeric columns converted (see _cast_sirius_columns).
    """
    df = pl.read_csv(path, separator="\t", infer_schema=False, quote_char=None)
    return _cast_sirius_columns(df)


def _feature_columns(feature: dict) -> dict:
    """Feature_* columns describing the results-file feature an annotation belongs to.

    Args:
        feature (dict): Row of the results-file feature sheet.

    Returns:
        dict: Feature_* columns, same as written by the database/sum formula annotation.
    """
    return {
        "Feature_Num": feature.get("Num"),
        "Feature_OGroup": feature.get("OGroup"),
        "Feature_RT": _to_float(feature.get("RT")),
        "Feature_MZ": _to_float(feature.get("MZ")),
        "Feature_Xn": feature.get("Xn"),
        "Feature_Ionisation_Mode": feature.get("Ionisation_Mode"),
        "Feature_Charge": feature.get("Charge"),
        "Feature_M": None if feature.get("M") is None else str(feature.get("M")),
        "Feature_Ion": feature.get("Ion"),
        "Feature_Loss": feature.get("Loss"),
        "Feature_Relative_peakarea_in_group": _to_float(feature.get("Relative_peakarea_in_group")),
        "Feature_Average_peakarea": _to_float(feature.get("Average_peakarea")),
    }


def _ion_mass_matches(ion_mass, feature: dict) -> bool:
    """Check whether SIRIUS' ionMass corresponds to the native or labeled m/z of a feature.

    Args:
        ion_mass (object): SIRIUS "ionMass" value (an empty value is accepted).
        feature (dict): Row of the results-file feature sheet.

    Returns:
        bool: True if the m/z values agree within ION_MASS_TOLERANCE or no ionMass is given.
    """
    ion_mass = _to_float(ion_mass)
    if ion_mass is None:
        return True
    for col in ("MZ", "L_MZ"):
        mz = _to_float(feature.get(col))
        if mz is not None and abs(mz - ion_mass) <= ION_MASS_TOLERANCE:
            return True
    return False


def _mass_error(precursor_formula, feature_mz) -> tuple[float | None, float | None]:
    """Mass error (ppm and Da) of the feature m/z relative to the theoretical m/z of SIRIUS' precursor formula.

    Args:
        precursor_formula (str | None): Charged precursor formula (e.g. "C6H13O6+").
        feature_mz (float | None): Measured feature m/z.

    Returns:
        tuple[float | None, float | None]: (error in ppm, error in Da), or (None, None).
    """
    theoretical = _formula_mass(precursor_formula)
    if theoretical is None or feature_mz is None or theoretical == 0:
        return None, None
    delta = feature_mz - theoretical
    return delta / theoretical * 1e6, delta


def _compound_columns(spec: SiriusFile, row: dict, feature: dict, polarity: str) -> dict:
    """Map a SIRIUS row onto the standard columns of the "5_Annotated_Compounds" sheet.

    Args:
        spec (SiriusFile): Description of the source file.
        row (dict): Row of the SIRIUS file.
        feature (dict): Matched row of the results-file feature sheet.
        polarity (str): Polarity ("+" or "-") of the SIRIUS session.

    Returns:
        dict: Standard compound-sheet columns (without the appended SIRIUS_* columns).
    """
    feature_mz = _to_float(feature.get("MZ"))
    if spec.kind == "spectral":
        name = row.get("referenceName")
        formula = None
        mz = _to_float(row.get("referencePrecursorMz"))
        hit_type = row.get("referenceAdduct")
        smiles = row.get("referenceSmiles")
        ppm, da = (None, None)
        if mz is not None and feature_mz is not None and mz != 0:
            da = feature_mz - mz
            ppm = da / mz * 1e6
    else:
        formula = row.get("molecularFormula")
        hit_type = row.get("adduct")
        mz = _formula_mass(row.get("precursorFormula"))
        ppm, da = _mass_error(row.get("precursorFormula"), feature_mz)
        if spec.kind == "structure":
            name = row.get("name")
            smiles = row.get("smiles")
        else:
            name = row.get("ClassyFire#most specific class") or row.get("NPC#class")
            smiles = None

    iso_ae, iso_ratios = compute_isotope_pattern(formula, feature.get("Other_Isotopologs")) if formula else (None, {})
    return {
        "DB_Name": spec.db_name,
        "DB_Num": None,
        "DB_CompoundName": None if name is None else str(name),
        "DB_SumFormula": formula,
        "DB_Mass": _formula_mass(formula),
        "DB_RT_min": None,
        "DB_MZ": mz,
        "DB_Polarity": polarity,
        "HitType": hit_type,
        "MatchErrorPPM": ppm,
        "MatchErrorMass": da,
        "Iso_AE": iso_ae,
        **isotope_ratio_columns(iso_ratios),
        **_feature_columns(feature),
        "DB_Info_SMILES": None if not smiles else str(smiles),
    }


def _sumformula_columns(spec: SiriusFile, row: dict, feature: dict) -> dict:
    """Map a SIRIUS formula row onto the standard columns of the "5_Annotated_SumFormulas" sheet.

    Args:
        spec (SiriusFile): Description of the source file.
        row (dict): Row of the SIRIUS file.
        feature (dict): Matched row of the results-file feature sheet.

    Returns:
        dict: Standard sum-formula-sheet columns (without the appended SIRIUS_* columns).
    """
    formula = row.get("molecularFormula")
    ppm, da = _mass_error(row.get("precursorFormula"), _to_float(feature.get("MZ")))
    iso_ae, iso_ratios = compute_isotope_pattern(formula, feature.get("Other_Isotopologs")) if formula else (None, {})
    return {
        "Source": "SIRIUS",
        "SumFormula": formula,
        "Element_Class": spec.db_name,
        "Ion_Adduct": row.get("adduct"),
        "MassErrorPPM": ppm,
        "MassErrorMass": da,
        "Iso_AE": iso_ae,
        **isotope_ratio_columns(iso_ratios),
        **_feature_columns(feature),
    }


@dataclass
class ImportStats:
    """Counts of imported / skipped SIRIUS rows of one file.

    Attributes:
        file (str): Path of the SIRIUS file.
        imported (int): Rows added to the results file.
        missing_id (int): Rows without a feature id.
        unknown_feature (int): Rows whose feature id is not a Num of the results file.
        wrong_polarity (int): Rows matched to a feature of the other polarity.
        mz_mismatch (int): Rows whose ionMass does not match the feature's m/z.
        labeling_mismatch (int): Rows whose number of labeling atoms does not match the feature.
    """

    file: str
    imported: int = 0
    missing_id: int = 0
    unknown_feature: int = 0
    wrong_polarity: int = 0
    mz_mismatch: int = 0
    labeling_mismatch: int = 0

    @property
    def skipped(self) -> int:
        """int: Total number of rows that were not imported."""
        return self.missing_id + self.unknown_feature + self.wrong_polarity + self.mz_mismatch + self.labeling_mismatch


def _labeling_matches(formula, feature: dict, element: str, mode: str) -> bool:
    """Check whether the number of labeling atoms of a SIRIUS formula agrees with the feature.

    Args:
        formula (object): SIRIUS "molecularFormula" value.
        feature (dict): Matched row of the results-file feature sheet (labeled atom count in "Xn").
        element (str): Labeling element symbol (e.g. "C").
        mode (str): "exact" (equal counts) or "minimal" (SIRIUS count may be higher than "Xn").

    Returns:
        bool: True if the labeling counts are compatible with the selected mode.
    """
    expected = _to_float(feature.get("Xn")) or 0
    if not formula:
        return False
    try:
        found = formulaTools().parseFormula(str(formula)).get(element, 0)
    except Exception:
        return False
    if mode == "minimal":
        return found >= expected
    return found == expected


def _merge_class_probabilities(row: dict) -> dict:
    """Combine each SIRIUS class column with its "<class> Probability" column into "<class> (<prob>)".

    Args:
        row (dict): Row of the SIRIUS file.

    Returns:
        dict: Row without the "<name> Probability" columns; "<name>" holds the combined text.
    """
    merged = dict(row)
    for col in row:
        if not col.endswith(PROBABILITY_SUFFIX):
            continue
        base = col[: -len(PROBABILITY_SUFFIX)]
        if base not in row:
            continue
        cls, prob = row[base], row[col]
        if cls in (None, ""):
            merged[base] = None
        elif prob is None:
            merged[base] = str(cls)
        else:
            prob_text = f"{prob:g}" if isinstance(prob, (int, float)) else str(prob)
            merged[base] = f"{cls} ({prob_text})"
        del merged[col]
    return merged


def convert_sirius_table(
    spec: SiriusFile,
    df: pl.DataFrame,
    features: dict[str, dict],
    polarity: str,
    stats: ImportStats,
    labeling_mode: str = "ignore",
    labeling_element: str | None = None,
) -> list[dict]:
    """Convert a SIRIUS table to rows of the compound or sum formula sheet.

    Every SIRIUS row is mapped to its feature via its id column (== Num). Rows with a missing or
    unknown id, a feature of the other polarity, or an ionMass not matching the feature's m/z are
    skipped (and counted in `stats`). For structure, spectral and formula files the number of
    labeling atoms is additionally compared with the feature's "Xn" (see `_labeling_matches`);
    CANOPUS files are never filtered by labeling.

    Args:
        spec (SiriusFile): Description of the source file.
        df (pl.DataFrame): Contents of the SIRIUS file.
        features (dict[str, dict]): Results-file feature rows keyed by normalized Num.
        polarity (str): Polarity ("+" or "-") of the SIRIUS session.
        stats (ImportStats): Statistics object updated in place.
        labeling_mode (str): "exact", "minimal" or "ignore" (no labeling filter).
        labeling_element (str | None): Labeling element symbol required for the "exact" / "minimal" modes.

    Returns:
        list[dict]: Standard sheet columns followed by all SIRIUS columns (prefixed "SIRIUS_").
    """
    if spec.id_column not in df.columns:
        raise ValueError(f"Column '{spec.id_column}' not found in SIRIUS file '{stats.file}'")
    apply_labeling = spec.kind != "canopus" and labeling_mode in ("exact", "minimal") and labeling_element is not None

    rows = []
    for row in df.iter_rows(named=True):
        key = _feature_key(row.get(spec.id_column))
        if key is None:
            stats.missing_id += 1
            continue
        feature = features.get(key)
        if feature is None:
            stats.unknown_feature += 1
            continue
        if feature.get("Ionisation_Mode") not in (None, "", polarity):
            stats.wrong_polarity += 1
            continue
        if not _ion_mass_matches(row.get("ionMass"), feature):
            stats.mz_mismatch += 1
            continue
        if apply_labeling and not _labeling_matches(row.get("molecularFormula"), feature, labeling_element, labeling_mode):
            stats.labeling_mismatch += 1
            continue

        if spec.kind == "formula":
            out = _sumformula_columns(spec, row, feature)
        else:
            out = _compound_columns(spec, row, feature, polarity)
        for col, value in _merge_class_probabilities(row).items():
            out[f"{SIRIUS_COLUMN_PREFIX}{col}"] = value
        rows.append(out)
        stats.imported += 1
    return rows


def _rows_to_frame(rows: list[dict]) -> pl.DataFrame:
    """Build a DataFrame from row dicts with heterogeneous keys, keeping only Int64/Float64/Utf8 types.

    Args:
        rows (list[dict]): Rows to convert.

    Returns:
        pl.DataFrame: Combined table (columns in order of first appearance).
    """
    columns = list(dict.fromkeys(col for row in rows for col in row))
    data = {col: [row.get(col) for row in rows] for col in columns}
    series = []
    for col, values in data.items():
        try:
            s = pl.Series(col, values, strict=False)
        except Exception:
            s = pl.Series(col, [None if v is None else str(v) for v in values], dtype=pl.Utf8)
        if s.dtype not in (pl.Int64, pl.Float64, pl.Utf8):
            s = s.cast(pl.Float64) if s.dtype.is_numeric() else s.cast(pl.Utf8)
        series.append(s)
    return pl.DataFrame(series)


def _merge_into_sheet(plDB: PolarsDB, sheet: str, label_column: str, new_df: pl.DataFrame | None) -> None:
    """Replace previously imported SIRIUS rows of a sheet by the newly imported ones.

    Args:
        plDB (PolarsDB): Opened results file.
        sheet (str): Sheet name.
        label_column (str): Column holding the "SIRIUS // ..." label (DB_Name / Element_Class).
        new_df (pl.DataFrame | None): Newly imported rows (None or empty: only remove old rows).
    """
    existing = plDB.get_table(sheet) if plDB.has_table(sheet) else None
    if existing is not None and label_column in existing.columns:
        existing = existing.filter(~pl.col(label_column).cast(pl.Utf8).fill_null("").str.starts_with(SIRIUS_PREFIX))
        # drop SIRIUS_* columns left over from a previous import that are now completely empty
        empty_cols = [c for c in existing.columns if c.startswith(SIRIUS_COLUMN_PREFIX) and existing[c].null_count() == existing.height]
        existing = existing.drop(empty_cols)

    frames = [df for df in (existing, new_df) if df is not None and df.width > 0]
    if not frames:
        return
    merged = pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]
    if merged.height == 0:
        plDB.remove_table(sheet)
        return
    sort_cols = [c for c in (label_column, "Feature_Num") if c in merged.columns]
    merged = merged.sort(sort_cols, nulls_last=True)
    if "Source" in merged.columns:
        # sum formulas computed by MetExtract before the "Source" column existed
        merged = merged.with_columns(pl.col("Source").fill_null("MetExtract"))
    leading = [c for c in ("Feature_Num", "Source") if c in merged.columns]
    plDB.set_table(sheet, merged.select(leading + [c for c in merged.columns if c not in leading]))


def _load_features(plDB: PolarsDB) -> tuple[str, dict[str, dict]]:
    """Load the feature rows of the most processed feature sheet of the results file.

    Args:
        plDB (PolarsDB): Opened results file.

    Returns:
        tuple[str, dict[str, dict]]: Sheet name and feature rows keyed by normalized Num.

    Raises:
        ValueError: If the results file contains no feature sheet.
    """
    for sheet in FEATURE_SHEETS:
        if plDB.has_table(sheet):
            df = plDB.get_table(sheet)
            if "Num" not in df.columns:
                continue
            features = {}
            for row in df.iter_rows(named=True):
                key = _feature_key(row.get("Num"))
                if key is not None:
                    features[key] = row
            return sheet, features
    raise ValueError(f"The results file contains none of the feature sheets {FEATURE_SHEETS}")


def _sirius_summary_folders(folders: list[str]) -> list[str]:
    """Return the folders that contain SIRIUS summary files: the selected folder itself, or its direct
    subfolders (the SIRIUS output of an exported MGF is stored one level below the export folder)."""
    summary_names = {spec.file_name for spec in SIRIUS_FILES}
    result = []
    for folder in folders:
        candidates = [folder]
        if os.path.isdir(folder):
            candidates += [os.path.join(folder, name) for name in sorted(os.listdir(folder)) if os.path.isdir(os.path.join(folder, name))]
        for candidate in candidates:
            if os.path.isdir(candidate) and any(name in summary_names for name in os.listdir(candidate)):
                result.append(candidate)
    return result


def import_sirius_results(
    results_file: str,
    folders_by_polarity: dict[str, str | list[str]],
    pwMaxSet: Callable[[int], None] | None = None,
    pwValSet: Callable[[int], None] | None = None,
    pwTextSet: Callable[[str], None] | None = None,
    labeling_mode: str = "ignore",
    labeling_element: str | None = None,
) -> tuple[str, list[ImportStats]]:
    """Import SIRIUS summary files into the annotation sheets of a results file.

    CANOPUS, de novo structure, spectral match and structure identification files are added to
    "5_Annotated_Compounds" (DB_Name "SIRIUS // <type> // <hit>"), formula identifications to
    "5_Annotated_SumFormulas" (Element_Class "SIRIUS // Formulas // <hit>"). All SIRIUS columns
    are appended with the prefix "SIRIUS_". Previously imported SIRIUS rows are replaced.

    Args:
        results_file (str): Path to the results xlsx file.
        folders_by_polarity (dict[str, str | list[str]]): SIRIUS output folder(s) per polarity ("+" / "-").
        pwMaxSet (Callable[[int], None] | None): Progress callback for the maximum value.
        pwValSet (Callable[[int], None] | None): Progress callback for the current value.
        pwTextSet (Callable[[str], None] | None): Progress callback for a status text.
        labeling_mode (str): "exact", "minimal" or "ignore" (see `convert_sirius_table`).
        labeling_element (str | None): Labeling element symbol (e.g. "C") for the labeling filter.

    Returns:
        tuple[str, list[ImportStats]]: Name of the feature sheet used and per-file import statistics.

    Raises:
        ValueError: If no SIRIUS summary file is found or the results file contains no features.
    """
    jobs = []
    for polarity, folders in folders_by_polarity.items():
        for folder in _sirius_summary_folders([folders] if isinstance(folders, str) else folders):
            for spec in SIRIUS_FILES:
                path = os.path.join(folder, spec.file_name)
                if os.path.isfile(path):
                    jobs.append((polarity, spec, path))
    if not jobs:
        raise ValueError("No SIRIUS summary files (e.g. 'structure_identifications.tsv') found in the selected folder(s).")

    if pwMaxSet is not None:
        pwMaxSet(len(jobs) + 2)
    if pwTextSet is not None:
        pwTextSet("Loading results file")
    plDB = PolarsDB(results_file, format="xlsx", load_all_tables=True)
    feature_sheet, features = _load_features(plDB)

    compound_rows, sumformula_rows, all_stats = [], [], []
    for i, (polarity, spec, path) in enumerate(jobs, start=1):
        if pwValSet is not None:
            pwValSet(i)
        if pwTextSet is not None:
            pwTextSet(f"Importing {spec.file_name} ({polarity})")
        stats = ImportStats(file=path)
        rows = convert_sirius_table(spec, read_sirius_file(path), features, polarity, stats, labeling_mode, labeling_element)
        (sumformula_rows if spec.target_sheet == SUMFORMULAS_SHEET else compound_rows).extend(rows)
        all_stats.append(stats)
        logging.info(f"SIRIUS import of '{path}': {stats}")

    if pwTextSet is not None:
        pwTextSet("Saving results file")
    _merge_into_sheet(plDB, COMPOUNDS_SHEET, "DB_Name", _rows_to_frame(compound_rows) if compound_rows else None)
    _merge_into_sheet(plDB, SUMFORMULAS_SHEET, "Element_Class", _rows_to_frame(sumformula_rows) if sumformula_rows else None)
    plDB.close()
    if pwValSet is not None:
        pwValSet(len(jobs) + 2)
    return feature_sheet, all_stats
