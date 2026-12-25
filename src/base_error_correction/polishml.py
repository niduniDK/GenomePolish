import argparse
import os
import webbrowser
from pathlib import Path

import pandas as pd
import onnx
import time
import threading
import psutil

from .utils.correction_utils import (
    correct_assemblies,
    write_fasta,
)
from .inference import ErrorDetectionModel, FEATURE_COLUMNS, build_feature_table
from .aligner import Aligner, get_alignments
from .base_polisher import CLASSES, Calibration, polish_bases, summarize, write_reports
from .features_v4 import build_feature_table as build_base_features, load_feature_order
from visualizer.feature_contribution import onnx_to_tree_dict
from visualizer.visualize import render_dashboard, start_dashboard_server
from visualizer.feature_contribution import MulticlassShap
from visualizer.prediction_adapters import PredictionFacade


# from jinja2 import Environment, FileSystemLoader

class StageTracker:
    """Records wall time, CPU time (incl. waited-for children) and peak RSS."""

    def __init__(self, name, interval=0.1):
        self.name = name
        self.interval = interval
        self._proc = psutil.Process()
        self._stop = threading.Event()

    def _rss(self):
        total = self._proc.memory_info().rss
        for child in self._proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total

    def _cpu(self):
        t = self._proc.cpu_times()
        return t.user + t.system + t.children_user + t.children_system

    def _run(self):
        while not self._stop.is_set():
            self.peak_rss = max(self.peak_rss, self._rss())
            self._stop.wait(self.interval)

    def __enter__(self):
        self.start_rss = self.peak_rss = self._rss()
        self._cpu0 = self._cpu()
        self._wall0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.wall = time.perf_counter() - self._wall0
        self.cpu = self._cpu() - self._cpu0
        self._stop.set()
        self._thread.join()
        self.peak_rss = max(self.peak_rss, self._rss())
        mb = 1024 ** 2
        print(
            f"[{self.name}] wall: {self.wall:.2f}s | cpu: {self.cpu:.2f}s | "
            f"start RSS: {self.start_rss / mb:.1f} MB | "
            f"peak RSS: {self.peak_rss / mb:.1f} MB "
            f"(+{(self.peak_rss - self.start_rss) / mb:.1f} MB)"
        )

def run_base_model(args, bam_paths, model_dir, model_path):
    """Base model: features -> bases -> calibrated events -> corrected genome -> dashboard."""
    output_directory = Path(args.output_dir)
    output_fasta = output_directory / "corrected.fasta"
    dashboard_path = output_directory / "dashboard.html"
    feature_names = load_feature_order(os.path.join(model_dir, "features.json"))
    calibration = Calibration.load(os.path.join(model_dir, "base_calibration.json"))

    with StageTracker("features (121 columns)"):
        meta, X, draft = build_base_features(
            args.assembly_fasta, bam_paths["illumina"], bam_paths["ont"],
            os.path.join(model_dir, "features.json"),
        )

    with StageTracker("onnx inference"):
        facade = PredictionFacade.create(model_path, kind="base", classes=CLASSES)
        table = facade.predict(meta, X, feature_names)
        del meta, X

    with StageTracker("calibration, decisions and correction"):
        result = polish_bases(table, draft, calibration)
        output_directory.mkdir(parents=True, exist_ok=True)
        write_fasta(output_fasta, result.corrected)
        reports = write_reports(result, output_directory)
    print(summarize(result))
    for path in (output_fasta, *reports):
        print(f"wrote {path}")

    with StageTracker("dashboard generation"):
        chunk_store = render_dashboard(
            output_fasta,
            dashboard_path,
            raw_fasta=Path(args.assembly_fasta),
            prediction_dataframe=result.table,
            model=facade,
            feature_columns=feature_names,
            alignment_window_bases=args.alignment_window_bases,
            chunk_bases=args.chunk_bases,
            bam_paths=bam_paths,
            base_result=result,
        )

    with StageTracker("shap model"):
        shap_model = MulticlassShap(
            model_path, result.table, feature_names, class_names=list(CLASSES), exact_covers=True)
    server, dashboard_url = start_dashboard_server(
        dashboard_path,
        bam_paths,
        prediction_dataframe=result.table,
        feature_names=feature_names,
        shap_model=shap_model,
        chunk_store=chunk_store,
    )
    print(f"dashboard available at {dashboard_url} (press Ctrl+click to open in browser)")
    webbrowser.open(dashboard_url)
    try:
        threading.Event().wait()             # the server already runs in its own thread
    except KeyboardInterrupt:
        server.shutdown()


def main():
    parser = argparse.ArgumentParser(prog="base-correct", description=__doc__)
    parser.add_argument(
        "--illumina-bam",
        help="Illumina BAM aligned to the assembly",
    )
    parser.add_argument(
        "--ont-bam",
        help="ONT BAM aligned to the assembly",
    )
    parser.add_argument(
        "--assembly-fasta",
        required=True,
        help="original assembly FASTA being corrected",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="path for the directory containing all output files",
    )
    parser.add_argument("--illumina-r1", help="Illumina R1 FASTQ for alignment")
    parser.add_argument("--illumina-r2", help="Illumina R2 FASTQ for alignment")
    parser.add_argument("--ont-fastq", help="ONT FASTQ for alignment")
    parser.add_argument("--error-type-col", default="predicted_label")
    parser.add_argument("--proba-col", default="error_proba")
    parser.add_argument(
        "--correction-threshold", type=float, default=0.95,
        help="error_type model only; the base model uses models/base_calibration.json",
    )
    parser.add_argument(
        "--alignment-window-bases",
        type=int,
        default=256,
        help="number of bases visible in the dashboard window",
    )
    parser.add_argument(
        "--chunk-bases",
        type=int,
        default=256,
        help="number of bases written per cached JSON chunk; must be >= --alignment-window-bases",
    )
    parser.add_argument(
        "--aligner",
        action="store_true",
        help="align FASTQ reads to the draft assembly",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        choices=["error_type", "base"],
        help="select model type for prediction; 'error_type' predicts error types, 'base' predicts corrected bases",
    )
    args = parser.parse_args()
    output_directory = Path(args.output_dir)
    output_fasta = output_directory / "corrected.fasta"
    dashboard_path = output_directory / "dashboard.html"
    kind = args.model_type if args.model_type else "error_type"

    bam_paths = {}

    # t0 = time.perf_counter()
    with StageTracker("feature extraction"):
        if not args.illumina_bam and not args.ont_bam and not args.aligner:
            parser.error("at least one of --illumina-bam / --ont-bam is required")

        if not args.illumina_bam and not args.ont_bam and args.aligner:
            if all(
                value is not None
                for value in (
                    args.assembly_fasta,
                    args.illumina_r1,
                    args.illumina_r2,
                    args.ont_fastq,
                )
            ):
                illumina_bam, ont_bam = get_alignments(
                    args.assembly_fasta,
                    args.illumina_r1,
                    args.illumina_r2,
                    args.ont_fastq,
                    output_directory,
                )
                bam_paths["illumina"] = illumina_bam
                bam_paths["ont"] = ont_bam
            else:
                parser.error(
                    "Provide assembly FASTA, Illumina R1/R2 and ONT FASTQ files for alignment"
                )

        if args.illumina_bam:
            bam_paths["illumina"] = args.illumina_bam
        if args.ont_bam:
            bam_paths["ont"] = args.ont_bam

        if "illumina" not in bam_paths or "ont" not in bam_paths:
            parser.error(
                "--predictions-csv or both --illumina-bam and --ont-bam are required"
            )
        Aligner().ensure_bwa_index(args.assembly_fasta)
        model_dir = os.path.join(os.path.dirname(__file__), "models")
        model_path = os.path.join(
            model_dir,
            "lgbm_base_polisher.onnx" if kind == "base" else "lightgbm_model_base_error.onnx",
        )

    if kind == "base":
        run_base_model(args, bam_paths, model_dir, model_path)
        return

    predictions = pd.DataFrame()
    
    # with StageTracker("prediction"):
    #     base_model = ErrorDetectionModel(model_path)
    #     predictions = base_model.predict(
    #         assembly_fasta=args.assembly_fasta,
    #         illumina_bam=bam_paths["illumina"],
    #         ont_bam=bam_paths["ont"],
    #     )

    with StageTracker("feature table (extraction + seq features + merge)"):
        feature_table = build_feature_table(
            bam_paths["illumina"], bam_paths["ont"], args.assembly_fasta
        )

    with StageTracker("onnx inference"):
        # base_model = ErrorDetectionModel(model_path)
        # predictions = base_model.predict(feature_table)
        facade = PredictionFacade.create(model_path, classes=("correct", "mismatch", "insertion", "deletion"))                       # current model
        # facade = PredictionFacade.create("base_model.onnx", kind=kind, classes=("A", "C", "G", "T", "-"))  # new model
        predictions = facade.predict(feature_table)

    
    with StageTracker("correction"):
        if kind == "error_type":
            corrected = correct_assemblies(
            predictions,
            bam_paths,
            args.assembly_fasta,
            error_type_col=args.error_type_col,
            proba_col=args.proba_col,
            correction_threshold=args.correction_threshold,
        )
        else:
            corrected = predictions["predicted_label"].to_dict()
        output_directory.mkdir(parents=True, exist_ok=True)
        write_fasta(output_fasta, corrected)

    print(f"wrote {output_fasta}")

    chunk_store=None

    with StageTracker("dashboard generattion"):
        chunk_store = render_dashboard(
            output_fasta,
            dashboard_path,
            raw_fasta=Path(args.assembly_fasta),
            prediction_dataframe=predictions,
            model=facade,
            feature_columns=FEATURE_COLUMNS,
            alignment_window_bases=args.alignment_window_bases,
            chunk_bases=args.chunk_bases,
            bam_paths=bam_paths,
        )
        
    print(f"dashboard written to {dashboard_path}")

    dashboard_url = f"file://{dashboard_path.resolve()}"
    server = None

    with StageTracker("shap model generation and dashboard rendering"):
        shap_model = MulticlassShap(
            model_path,                    
            predictions,         
            FEATURE_COLUMNS,
            class_names=predictions["predicted_label"].unique().tolist(),
        )
        server, dashboard_url = start_dashboard_server(
            dashboard_path,
            bam_paths,
            prediction_dataframe=predictions,
            feature_names=FEATURE_COLUMNS,
            # shap_model=onnx_to_tree_dict(
            #     model_path,
            #     predictions.loc[:, list(FEATURE_COLUMNS)],
            # ),
            shap_model=shap_model,
            chunk_store=chunk_store,
        )
        print(f"dashboard available at {dashboard_url} (press Ctrl+click to open in browser)")
    
    webbrowser.open(dashboard_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    # env = Environment(loader=FileSystemLoader("/home/cse_g2/Niduni/genome-polish-tool/src/visualizer/templates"))
    # template = env.get_template("dashboard.html.j2")
    # out_path = Path(__file__).parent / "out.html"
    # out_path.write_text(template.render(**context))


if __name__ == "__main__":
    main()
