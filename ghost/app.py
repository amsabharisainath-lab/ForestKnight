"""Step 7 & 9: Gradio ZeroGPU App for Beyond the Canopy (Member 2 — Image Module)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

try:
    import spaces
    HAS_SPACES = True
except ImportError:
    HAS_SPACES = False

from src.dataset import build_location_disjoint_split, download_caltech_metadata, download_split_images
from src.embeddings import BioCLIP2Embedder, DINOv2Embedder, GlobalBioCLIPClassifier
from src.pipeline import BeyondTheCanopyPipeline, ReferenceIndex, cluster_unknown_embeddings
from src.step1_detection import MegaDetectorRunner, load_and_filter_images

ARTIFACTS_DIR = Path("artifacts")
EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"
SAMPLES_DIR = Path("samples")

_MODELS: Dict[str, Any] = {}


def _gpu_decorator(fn):
    if HAS_SPACES:
        return spaces.GPU(fn)
    return fn


def _ensure_models() -> BeyondTheCanopyPipeline:
    """Lazy-load MegaDetector, BioCLIP 2, DINOv2-base, and the reference index."""
    if "pipeline" in _MODELS:
        return _MODELS["pipeline"]

    detector = MegaDetectorRunner(version="MDV6-yolov10-e", conf_threshold=0.25)
    bioclip = BioCLIP2Embedder()
    dinov2 = DINOv2Embedder()
    global_clf = GlobalBioCLIPClassifier(species_cutoff=0.50, rank_cutoff=0.55)

    if not (ARTIFACTS_DIR / "reference_index.npz").exists():
        # Bootstrap reference index from LILA Caltech Camera Traps (10 known species)
        work = Path("bootstrap_data")
        meta_json = download_caltech_metadata(work)
        manifest = build_location_disjoint_split(meta_json, n_known=10, n_hidden=3, max_per_species=24, max_noise=12)
        downloaded = download_split_images({"splits": {"reference": manifest["splits"]["reference"]}}, work / "imgs")

        ref_crops, ref_species, ref_files = [], [], []
        for rec in downloaded["reference"]:
            lp = Path(rec["local_path"])
            det = detector.detect_image(lp)
            animals = [b for b in det["boxes"] if b.class_id == 0]
            if not animals:
                continue
            best = max(animals, key=lambda b: (b.xyxy[2] - b.xyxy[0]) * (b.xyxy[3] - b.xyxy[1]))
            with Image.open(lp) as im:
                crop = im.convert("RGB").crop(best.xyxy)
            ref_crops.append(crop)
            ref_species.append(rec["species"])
            ref_files.append(lp.name)

        ref_embs = bioclip.encode_images(ref_crops)
        ref_index = ReferenceIndex(
            embeddings=ref_embs,
            species=ref_species,
            files=ref_files,
            method="zero_shot",
            unknown_distance_threshold=0.100,
            margin_threshold=0.03,
            k=5,
        )
        ref_index.save(ARTIFACTS_DIR)
    else:
        ref_index = ReferenceIndex.load(ARTIFACTS_DIR)

    pipeline = BeyondTheCanopyPipeline(
        detector=detector,
        bioclip=bioclip,
        dinov2=dinov2,
        ref_index=ref_index,
        embedding_dir=EMBEDDINGS_DIR,
        global_classifier=global_clf,
    )
    _MODELS["pipeline"] = pipeline
    return pipeline


@_gpu_decorator
def run_single_image(
    image_path: Optional[str],
    station: str,
    time_str: str,
) -> Tuple[Optional[Image.Image], str, str, str]:
    """Analyze one uploaded or sample camera-trap image."""
    if not image_path:
        return None, "Please upload an image or click a sample first.", "", "[]"

    try:
        pipeline = _ensure_models()
        records, annotated = pipeline.analyze_image(
            path=image_path,
            station=(station or "").strip(),
            time=(time_str or "").strip(),
        )
    except Exception as exc:
        return None, f"Error analyzing image: {exc}", "", "[]"

    animal_count = sum(1 for r in records if r["status"] != "noise")
    elapsed_ms = records[0].get("elapsed_ms", 0.0) if records else 0.0
    count_banner = f"**at least {animal_count} detected** ({len(records)} total record(s), `{elapsed_ms} ms`)"

    explanations = []
    for i, r in enumerate(records, start=1):
        qflags = ", ".join(r.get("quality", {}).get("flags", []))
        dist = r.get("distance")
        dist_str = f"{dist:.3f}" if dist is not None else "N/A"
        thresh_str = f"{r.get('threshold', 0.22):.3f}"
        top3_str = ", ".join(
            f"{t.get('common_name', t['species'])} ({t['species']}, {t['score']:.2f})"
            if t.get("common_name") else f"{t['species']} ({t['score']:.2f})"
            for t in r.get("top3", [])
        ) or "N/A"
        tax = r.get("taxonomy") or {}
        tax_str = (
            f"Class `{tax.get('class', '-')}` | Family `{tax.get('family', '-')}` | Genus `{tax.get('genus', '-')}`"
            if tax else "N/A"
        )
        nearest_str = ", ".join(
            f"{n['species']} [{n['file']}, sim={n['similarity']:.2f}]"
            for n in r.get("nearest_examples", [])
        ) or "N/A"

        explanations.append(
            f"### Detection #{i}\n"
            f"- **Global ID:** `{r.get('global_id', r['species'])}`\n"
            f"- **Local status:** `{r['status'].upper()}` (`{r['species']}`)\n"
            f"- **Taxonomy:** {tax_str}\n"
            f"- **Explanation:** {r['explanation']}\n"
            f"- **Distance vs Threshold:** `{dist_str}` vs `{thresh_str}`\n"
            f"- **Quality Flags:** `{qflags}`\n"
            f"- **Top-3 Candidates:** {top3_str}\n"
            f"- **3 Nearest Reference Photos:** {nearest_str}"
        )

    return np.asarray(annotated), count_banner, "\n\n".join(explanations), json.dumps(records, indent=2)


@_gpu_decorator
def run_batch_and_cluster(
    files: Optional[List[str]],
    station: str,
    time_str: str,
) -> Tuple[str, str, Optional[Image.Image]]:
    """Analyze multiple images, filter broken/duplicates, and group unknowns with DINOv2 + HDBSCAN."""
    if not files:
        return "Please upload 2 or more images to run batch unknown grouping.", "[]", None

    batch = load_and_filter_images(files)
    if not batch.valid_paths:
        return "All uploaded files were broken or unreadable.", "[]", None

    pipeline = _ensure_models()
    all_records: List[Dict[str, Any]] = []
    unknown_indices: List[int] = []
    unknown_embs: List[np.ndarray] = []

    for p in batch.valid_paths:
        recs, _ = pipeline.analyze_image(p, station=(station or "").strip(), time=(time_str or "").strip())
        for r in recs:
            idx = len(all_records)
            all_records.append(r)
            if r["status"] == "unknown" and r["embedding_path"]:
                unknown_indices.append(idx)
                unknown_embs.append(np.load(r["embedding_path"]))

    umap_img = None
    if unknown_embs:
        emb_mat = np.vstack(unknown_embs)
        cl_res = cluster_unknown_embeddings(emb_mat, min_cluster_size=3, min_samples=2)
        for rec_idx, gname in zip(unknown_indices, cl_res["group_names"]):
            all_records[rec_idx]["unknown_group"] = gname

        if len(emb_mat) >= 4:
            import umap
            pts = umap.UMAP(n_neighbors=min(5, len(emb_mat) - 1), random_state=42).fit_transform(emb_mat)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(pts[:, 0], pts[:, 1], c=cl_res["labels"], cmap="tab10", s=70)
            ax.set_title("UMAP of Unknown Animals (DINOv2 + HDBSCAN)")
            tmp_plot = Path(tempfile.gettempdir()) / "btc_umap.png"
            fig.savefig(tmp_plot, dpi=140, bbox_inches="tight")
            plt.close(fig)
            umap_img = Image.open(tmp_plot)

    summary = (
        f"**Processed:** {len(batch.valid_paths)} valid image(s) | "
        f"**Skipped broken:** {len(batch.skipped_broken)} | "
        f"**Skipped duplicates:** {len(batch.skipped_duplicates)} | "
        f"**Unknowns found:** {len(unknown_indices)}"
    )
    return summary, json.dumps(all_records, indent=2), umap_img


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Beyond the Canopy — Camera-Trap AI", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Beyond the Canopy — Camera-Trap Biodiversity & Unknown Species AI\n"
            "Member 2 Standalone Image Module: **MegaDetector V6** (detection) + **BioCLIP 2** (naming & unknown detection) "
            "+ **DINOv2-base & HDBSCAN** (unknown grouping)."
        )

        with gr.Tab("Single Image Analysis"):
            with gr.Row():
                with gr.Column():
                    img_in = gr.Image(type="filepath", label="Upload Camera-Trap Photo")
                    station_in = gr.Textbox(label="Station (optional)", placeholder="e.g. CAM-04")
                    time_in = gr.Textbox(label="Time (optional)", placeholder="e.g. 2026-10-14 06:30:00")
                    run_btn = gr.Button("Analyze Image", variant="primary")
                with gr.Column():
                    img_out = gr.Image(type="numpy", label="Detections (Green=Animal, Orange=Person, Red=Vehicle)")
                    count_out = gr.Markdown(label="Count")
                    expl_out = gr.Markdown(label="Explanation")
            json_out = gr.Code(language="json", label="Structured Records (analyze_image output)")

            run_btn.click(
                fn=run_single_image,
                inputs=[img_in, station_in, time_in],
                outputs=[img_out, count_out, expl_out, json_out],
            )

        with gr.Tab("Batch & Unknown Grouping"):
            files_in = gr.File(file_count="multiple", type="filepath", label="Upload Multiple Camera-Trap Photos")
            with gr.Row():
                b_station = gr.Textbox(label="Station (optional)")
                b_time = gr.Textbox(label="Time (optional)")
            batch_btn = gr.Button("Run Batch & Group Unknowns", variant="primary")
            batch_summary = gr.Markdown()
            umap_out = gr.Image(type="pil", label="Unknown Clusters (UMAP Plot Only)")
            batch_json = gr.Code(language="json", label="Batch Records with UNK-001 / UNK-002 Groups")

            batch_btn.click(
                fn=run_batch_and_cluster,
                inputs=[files_in, b_station, b_time],
                outputs=[batch_summary, batch_json, umap_out],
            )

        with gr.Tab("Ghost Population (Occupancy)"):
            gr.Markdown(
                "### The Ghost Population — Multi-Season Occupancy, Real Losses & Priority Sites\n"
                "Offline analysis from `python -m ghost.run` (outputs in `ghost/outputs/`)."
            )
            ghost_refresh = gr.Button("Load / Refresh Ghost Population Results", variant="secondary")
            ghost_cv_md = gr.Markdown()
            ghost_prio_df = gr.Dataframe(label="Top Priority Sites for Audit (site_priority.csv)", interactive=False)
            ghost_loss_df = gr.Dataframe(label="Species Loss Classification (losses.csv — top 100)", interactive=False)
            ghost_occ_df = gr.Dataframe(label="Occupancy Estimates with Bootstrap 90% CI (occupancy.csv — top 100)", interactive=False)

            def _load_ghost_outputs():
                import pandas as pd
                gdir = Path("ghost/outputs")
                if not (gdir / "occupancy.csv").exists():
                    return "Run `python -m ghost.run` first to generate `ghost/outputs/`.", None, None, None
                cv = json.loads((gdir / "cv_metrics.json").read_text(encoding="utf-8"))
                m, nv = cv["model"], cv["naive_detected_eq_present"]
                cv_text = (
                    f"**5-Fold Grouped CV (60 CAL sites, {cv['total_cal_site_species_waves']} pairs):** "
                    f"Model Brier=`{m['brier_score']}` (Naive=`{nv['brier_score']}`) | "
                    f"Model AUROC=`{m['auroc']}` (Naive=`{nv['auroc']}`) | "
                    f"Model ECE=`{m['ece']}` (Naive=`{nv['ece']}`) | "
                    f"W0->W3 Loss AUROC=`{cv['loss_cv']['auroc']}`"
                )
                prio = pd.read_csv(gdir / "site_priority.csv").head(50)
                loss = pd.read_csv(gdir / "losses.csv").sort_values("loss_probability", ascending=False).head(100)
                occ = pd.read_csv(gdir / "occupancy.csv").head(100)
                return cv_text, prio, loss, occ

            ghost_refresh.click(
                fn=_load_ghost_outputs,
                inputs=[],
                outputs=[ghost_cv_md, ghost_prio_df, ghost_loss_df, ghost_occ_df],
            )

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
