"""
rpipe — a thin wrapper around the Roman WFI calibration pipeline (romancal),
modelled on the jpipe wrapper for JWST.

Roman has two pipeline levels instead of JWST's three:

    ExposurePipeline  (roman_elp)   _uncal.asdf  ->  _cal.asdf (+ _cat, _segm, _wcs)
        dq_init, saturation, refpix, dark_decay, wfi18_transient, linearity,
        dark_current, rampfit (with built-in jump detection), assign_wcs,
        flatfield, photom, source_catalog, tweakreg

    MosaicPipeline    (roman_mos)   association of _cal.asdf  ->  _coadd.asdf (+ _cat, _segm)
        flux, skymatch, outlier_detection, resample, source_catalog

Usage
-----
    from rpipe import rpipe

    pipe = rpipe(
        input_files=sorted(glob("raw/*_uncal.asdf")),
        out_dir="reduced",
        product_name="F158_mosaic",
        crds_dir="~/crds_cache",
        n_cores="half",
        corr_snowball=True,
    )
    pipe()
"""

import os
import multiprocessing as mp
from pathlib import Path
import roman_datamodels as rdm
from astropy.io import fits
import numpy as np

class rpipe:

    def __init__(
        self,
        input_files,
        out_dir=".",
        product_name="roman_mosaic",
        target=None,
        crds_context=None,
        crds_dir=".",
        n_cores=None,
        **kwargs,
    ):

        # ---------------- Configuration ---------------- #

        self.config = {
            # --- ExposurePipeline (L1 -> L2) ---
            "corr_snowball": True,          # rampfit.expand_large_events
            "ramp_algorithm": "likely",     # 'likely' (default) or 'ols_cas22' (deprecated)
            "jump_threshold": 4.5,          # rampfit.rejection_threshold (CR sigma)
            "use_ramp_jump_detection": True,
            "skip_dark_decay": False,
            "skip_wfi18_transient": False,
            "skip_elp_tweakreg": False,     # per-exposure alignment to Gaia
            "skip_elp_source_catalog": False,
            # --- MosaicPipeline (L2 -> L3) ---
            "skip_skymatch": False,
            "skip_outlier_detection": False,
            "resample_on_skycell": True,    # only matters if target is a skycell name
            "skip_mos_source_catalog": False,
            # --- Memory ---
            "on_disk": False,               # use temp files instead of holding all models in RAM
        }
        unknown = set(kwargs) - set(self.config)
        if unknown:
            raise KeyError(f"Unknown config option(s): {sorted(unknown)}")
        self.config.update(kwargs)

        self.product_name = product_name
        self.target = target

        # Cores for ramp fitting. romancal accepts an int (as string) or
        # 'quarter' / 'half' / 'all'.
        if n_cores is None:
            self.n_cores = "half"
        elif isinstance(n_cores, str):
            self.n_cores = n_cores
        else:
            self.n_cores = str(min(int(n_cores), mp.cpu_count()))

        # ---------------- CRDS Setup ---------------- #
        # CRDS env vars must be set BEFORE romancal / crds are imported,
        # which is why the romancal imports live inside the methods below.

        crds_dir = Path(crds_dir).expanduser()
        crds_dir.mkdir(parents=True, exist_ok=True)

        os.environ["CRDS_PATH"] = str(crds_dir)
        os.environ["CRDS_SERVER_URL"] = "https://roman-crds.stsci.edu"
        if crds_context is not None:
            # e.g. "roman_0123.pmap"; leave as None to use the server's latest
            os.environ["CRDS_CONTEXT"] = crds_context

        # ---------------- Input Files ---------------- #

        if not input_files:
            raise ValueError("Input files list CANNOT be empty!")

        self.input_files = [str(Path(f).expanduser().resolve()) for f in input_files]

        # ---------------- Output Directories ---------------- #

        self.out_dir = Path(out_dir).expanduser().resolve()
        self.elp_dir = self.out_dir / "elp"      # Level 2 (_cal)
        self.mos_dir = self.out_dir / "mosaic"   # Level 3 (_coadd)
        self.elp_dir.mkdir(parents=True, exist_ok=True)
        self.mos_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================================
    #                 HELPERS
    # ==========================================================

    def _cal_name(self, uncal_file):
        """Expected _cal output path for an _uncal input."""
        name = Path(uncal_file).name.replace("_uncal", "_cal")
        return self.elp_dir / name

    # ==========================================================
    #         LEVEL 2 — EXPOSURE LEVEL PROCESSING (ELP)
    # ==========================================================

    def exposure_pipeline(self, filename):

        from romancal.pipeline import ExposurePipeline

        c = self.config
        steps_elp = {
            "dark_decay": {"skip": c["skip_dark_decay"]},
            "wfi18_transient": {"skip": c["skip_wfi18_transient"]},
            "rampfit": {
                "algorithm": c["ramp_algorithm"],
                "use_ramp_jump_detection": c["use_ramp_jump_detection"],
                "rejection_threshold": c["jump_threshold"],
                "expand_large_events": c["corr_snowball"],
                "maximum_cores": self.n_cores,
            },
            "source_catalog": {"skip": c["skip_elp_source_catalog"]},
            "tweakreg": {"skip": c["skip_elp_tweakreg"]},
        }

        ExposurePipeline.call(
            filename,
            output_dir=str(self.elp_dir),
            save_results=True,
            on_disk=c["on_disk"],
            steps=steps_elp,
        )

    # ==========================================================
    #             LEVEL 3 — MOSAIC LEVEL PROCESSING
    # ==========================================================

    def make_association(self, cal_files):
        """Write a mosaic association (JSON) for the given _cal files."""

        from romancal.associations.asn_from_list import asn_from_list

        kwargs = {"product_name": self.product_name}
        if self.target is not None:
            # A valid skycell name here makes the mosaic land on the skycell grid
            kwargs["target"] = self.target

        asn = asn_from_list([str(f) for f in cal_files], **kwargs)
        _, serialized = asn.dump()

        asn_file = self.mos_dir / f"{self.product_name}_asn.json"
        asn_file.write_text(serialized)
        return asn_file

    def mosaic_pipeline(self, asn_file):

        from romancal.pipeline import MosaicPipeline

        c = self.config
        steps_mos = {
            "skymatch": {"skip": c["skip_skymatch"]},
            "outlier_detection": {"skip": c["skip_outlier_detection"]},
            "source_catalog": {"skip": c["skip_mos_source_catalog"]},
        }

        # Memory heavy — run once per association
        MosaicPipeline.call(
            str(asn_file),
            output_dir=str(self.mos_dir),
            save_results=True,
            on_disk=c["on_disk"],
            resample_on_skycell=c["resample_on_skycell"],
            steps=steps_mos,
        )

    # ==========================================================
    #                       MASTER CALL
    # ==========================================================
    def asdf_to_fits(asdf_file, fits_file=None,
                 extensions=("data", "err", "dq", "weight", "context")):
        """Convert a Roman _cal or _coadd ASDF file into a multi-extension FITS file."""
        fits_file = fits_file or str(asdf_file).replace(".asdf", ".fits")
    
        with rdm.open(asdf_file) as model:
            data = np.asarray(getattr(model.data, "value", model.data))
            ny, nx = data.shape[-2:]
    
            # --- WCS: approximate the gwcs with a FITS TAN-SIP header ---
            hdr = fits.Header()
            wcs = getattr(model.meta, "wcs", None)
            if wcs is not None:
                bbox = ((-0.5, nx - 0.5), (-0.5, ny - 0.5))
                hdr.update(wcs.to_fits_sip(bounding_box=bbox, max_pix_error=0.01))
    
            # --- a few useful metadata keywords ---
            meta = model.meta
            for key, path in {
                "TELESCOP": "telescope",
                "INSTRUME": "instrument.name",
                "DETECTOR": "instrument.detector",
                "FILTER":   "instrument.optical_element",
                "EXPTIME":  "exposure.effective_exposure_time",
            }.items():
                try:
                    val = meta
                    for p in path.split("."):
                        val = val[p]
                    hdr[key] = str(val) if not isinstance(val, (int, float)) else val
                except (KeyError, AttributeError, TypeError):
                    pass
    
            hdus = [fits.PrimaryHDU()]
            for ext in extensions:
                if ext in model:
                    arr = getattr(model, ext)
                    arr = np.asarray(getattr(arr, "value", arr))  # strip astropy units if present
                    hdus.append(fits.ImageHDU(arr, header=hdr, name=ext.upper()))
    
        fits.HDUList(hdus).writeto(fits_file, overwrite=True)
        return fits_file
                     
    def __call__(self, run_mosaic=True):

        # ---------------- Level 2 (ELP) ---------------- #

        uncal_files = [f for f in self.input_files if "_uncal" in Path(f).name]

        cal_files = []
        for f in uncal_files:
            cal_f = self._cal_name(f)
            cal_files.append(cal_f)
            if not cal_f.exists():          # resume: skip finished exposures
                self.exposure_pipeline(f)

        # Also accept already-calibrated _cal files passed in directly
        cal_files += [
            Path(f) for f in self.input_files if "_cal" in Path(f).name
        ]

        # ---------------- Level 3 (Mosaic) ---------------- #

        if not run_mosaic:
            return cal_files

        cal_files = [f for f in cal_files if f.exists()]
        if not cal_files:
            raise RuntimeError("No _cal files found to mosaic.")

        asn_file = self.make_association(cal_files)
        self.mosaic_pipeline(asn_file)

        self.asdf_to_fits(self.mos_dir / f"{self.product_name}_coadd.asdf")
        
        return self.mos_dir / f"{self.product_name}_coadd.asdf"
