"""
Streamlit demo for the oil-spill segmentation model.

Run from the project root:
    streamlit run app/app.py
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict import (  # noqa: E402
    VERDICT_MIN_PATCH_SHARE,
    VERDICT_STRONG_CONFIDENCE,
    VERDICT_STRONG_COVERAGE,
    build_overlay,
    class_table,
    colorize_mask,
    load_model,
    palette_for,
    segment_array,
    verdict_from_prediction,
)
from utils import (  # noqa: E402
    MODELS_DIR,
    RESULTS_DIR,
    class_names_for,
    get_dataset_root,
    load_split,
)
from classifier import (  # noqa: E402
    SCENE_CLASSES,
    fuse_with_segmentation,
    load_scene_cnn,
    predict_scene,
)
from report import build_report_pdf  # noqa: E402

st.set_page_config(
    page_title="Oil Spill Detection - SAR",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

LILAC = "#6c5a9e"

CSS = """
<style>
  .stApp { background:#ffffff; }
  .block-container { padding-top:1.5rem; padding-bottom:3rem; max-width:1280px; }
  h1,h2,h3,h4 { color:#3c3260; letter-spacing:.1px; }
  [data-testid="stHeader"] { background:transparent; }
  [data-testid="stToolbar"], [data-testid="stDecoration"] { display:none; }

  .hero {
    background:linear-gradient(135deg,#f7f3ff 0%,#fdfcff 60%,#ffffff 100%);
    border:1px solid #e8e1fb; border-radius:20px;
    padding:1.5rem 1.7rem; margin-bottom:1.1rem;
  }
  .hero h1 { font-size:1.85rem; margin:0 0 .35rem 0; }
  .hero p { color:#5b5570; margin:0; font-size:.98rem; max-width:70ch; }
  .chips { margin-top:.85rem; display:flex; flex-wrap:wrap; gap:.4rem; }
  .chip {
    background:#fff; border:1px solid #e4dbfa; color:#5b4b8a;
    border-radius:999px; padding:.2rem .68rem; font-size:.77rem; white-space:nowrap;
  }

  .verdict { border-radius:18px; padding:1.15rem 1.4rem; border:1px solid; margin-bottom:1rem; }
  .verdict .tag { font-size:.7rem; letter-spacing:.1em; text-transform:uppercase; opacity:.72; }
  .verdict .label { font-size:1.6rem; font-weight:700; line-height:1.2; margin:.18rem 0 .3rem 0; }
  .verdict .detail { font-size:.94rem; opacity:.92; }
  .verdict-none     { background:#eefaf2; border-color:#bfe6cd; color:#186b3f; }
  .verdict-likely   { background:#fff8e8; border-color:#f0dcab; color:#8a5a00; }
  .verdict-detected { background:#fdf0ef; border-color:#f3c7c3; color:#a5231a; }
  .verdict-unreliable { background:#f5f5f8; border-color:#d7d7e0; color:#4b4b57; }
  .verdict-unreliable .label { font-size:1.25rem; }
  .verdict-lookalike { background:#eef4fb; border-color:#c3d9ef; color:#1c4f7a; }
  .verdict-uncertain { background:#f6f2fc; border-color:#ddd1f4; color:#4b3f74; }

  .stats { display:flex; flex-wrap:wrap; gap:.55rem; margin-top:.95rem; }
  .stat {
    background:rgba(255,255,255,.72); border:1px solid rgba(0,0,0,.07);
    border-radius:12px; padding:.45rem .8rem; min-width:7.2rem;
  }
  .stat b { display:block; font-size:1.02rem; }
  .stat span { font-size:.7rem; text-transform:uppercase; letter-spacing:.06em; opacity:.7; }

  .panel {
    background:#faf8ff; border:1px solid #ece5fb; border-radius:16px;
    padding:1rem 1.15rem; margin-bottom:.8rem;
  }
  .step { display:flex; gap:.65rem; align-items:flex-start; margin-bottom:.75rem; }
  .step .n {
    flex:0 0 1.55rem; height:1.55rem; border-radius:50%; background:#efe8ff;
    color:#5b4b8a; font-weight:700; display:flex; align-items:center;
    justify-content:center; font-size:.8rem;
  }
  .step b { color:#3c3260; }
  .step p { margin:.1rem 0 0 0; color:#5b5570; font-size:.9rem; }

  .legend { display:flex; flex-wrap:wrap; gap:.9rem; font-size:.87rem; color:#4a4460; }
  .legend i { width:.72rem; height:.72rem; border-radius:3px; display:inline-block;
              margin-right:.35rem; vertical-align:middle; }

  .small-note { color:#6b6580; font-size:.85rem; }
  section[data-testid="stSidebar"] { background:#faf8ff; border-right:1px solid #f0ebfd; }
  div[data-testid="stMetricValue"] { color:#5b4b8a; font-size:1.35rem; }
  div[data-testid="stMetricLabel"] { color:#6b6580; }
  [data-testid="stFileUploaderDropzone"] {
    background:#faf8ff; border:1.5px dashed #d9cffa; border-radius:14px;
  }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

ENCODER_NAMES = {"binary": "SEA / SLICK", "three": "SEA / OIL SPILL / SEEPAGE"}
LEVEL_TITLES = {
    "none": "Image-level verdict",
    "likely": "Image-level verdict - needs review",
    "detected": "Image-level verdict",
    "unreliable": "No verdict - input outside training distribution",
    "lookalike": "Two-stage verdict - natural look-alike",
    "uncertain": "Two-stage verdict - needs a human",
}
SCENE_CHECKPOINT = MODELS_DIR / "scene_cnn.pt"
OFFICIAL_REPORTING = (
    ("Indian Coast Guard - Report a Spill (MRCC)",
     "https://indiancoastguard.gov.in/report-spill"),
    ("US National Response Center (US waters)",
     "https://nrc.uscg.mil/"),
)


@st.cache_resource(show_spinner=False)
def get_model(checkpoint: str, device_name: str):
    model, config, payload = load_model(checkpoint, device_name)
    return model, config, payload.get("epoch"), payload.get("val_metrics", {})


@st.cache_resource(show_spinner=False)
def get_scene_model(checkpoint: str, device_name: str):
    model, config, payload = load_scene_cnn(checkpoint, device_name)
    return model, config, payload.get("epoch"), payload.get("val_metrics", {})


@st.cache_data(show_spinner=False)
def classifier_metrics() -> dict:
    """Scene-CNN metrics written by src/train_classifier.py, flattened."""
    path = RESULTS_DIR / "classifier_metrics.csv"
    if not path.is_file():
        return {}
    frame = pd.read_csv(path)
    return {f"{row.scope}_{row.metric}": row.value for row in frame.itertuples()}


@st.cache_data(show_spinner=False)
def dataset_tiles() -> list[dict]:
    """A few real dataset test tiles, so the app can be checked without a upload."""
    try:
        root = get_dataset_root()
        frame = load_split(root, "test")
    except Exception:
        return []
    return [
        {"id": str(row.sample_id), "path": str(row.image_path), "mask": str(row.mask_path)}
        for row in frame.itertuples()
    ]


def decode_upload(data: bytes, name: str) -> np.ndarray:
    """Decode an uploaded PNG/JPG to HxWx3 uint8 RGB.

    GeoTIFFs are not accepted: their 16-bit rendering differs from the 8-bit
    RGB tiles the models were trained on, so a prediction on one would not be
    comparable with the measured metrics.
    """
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode this file as a PNG or JPG image.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def probability_view(probabilities: np.ndarray, mode: str) -> np.ndarray:
    """Slick probability as a magma heat map (0 = sea, bright = slick)."""
    if mode == "three":
        slick = probabilities[..., 1] + probabilities[..., 2]
    else:
        slick = probabilities[..., 1]
    heat = cv2.applyColorMap(
        np.clip(slick * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def header() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>AI-Based Oil Spill Detection Using SAR Images</h1>
          <p>Two models decide together. A <b>CNN scene classifier</b> asks whether
          the slick is an oil spill or a natural seepage look-alike, then a
          <b>U-Net with a ResNet18 encoder</b> labels every pixel of the Sentinel-1
          SAR tile as sea or slick. Predictions are model outputs, not confirmed
          oil spills.</p>
          <div class="chips">
            <span class="chip">Stage 1 - CNN scene classifier</span>
            <span class="chip">Stage 2 - U-Net + ResNet18</span>
            <span class="chip">Pixel-level segmentation</span>
            <span class="chip">Any Sentinel-1 SAR tile</span>
            <span class="chip">No region lock-in</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar(config: dict, trained_epoch, val_metrics: dict, alpha: float,
            scene_metrics: dict, scene_epoch) -> float:
    with st.sidebar:
        st.markdown("### Models")
        st.markdown(
            f"""
            <div class="panel" style="margin-bottom:.9rem">
              <div class="small-note">Checkpoint</div>
              <div style="font-weight:600;color:#3c3260;font-size:.88rem;
                          word-break:break-all">best_model.pt</div>
              <div class="small-note" style="margin-top:.5rem">Classes</div>
              <div style="font-weight:600;color:#3c3260;font-size:.88rem">
                {ENCODER_NAMES.get(config['mode'], config['mode'])}</div>
              <div class="small-note" style="margin-top:.5rem">Trained epochs ·
                validation foreground IoU</div>
              <div style="font-weight:600;color:#3c3260;font-size:.88rem">
                {trained_epoch if trained_epoch is not None else '?'} ·
                {f"{float(val_metrics.get('mean_iou_foreground', 0)):.3f}"
                 if val_metrics else 'n/a'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if scene_metrics:
            st.markdown(
                f"""
                <div class="panel" style="margin-bottom:.9rem">
                  <div class="small-note">Stage 1 - CNN scene classifier</div>
                  <div style="font-weight:600;color:#3c3260;font-size:.88rem">
                    OIL SPILL vs SEEPAGE look-alike</div>
                  <div class="small-note" style="margin-top:.5rem">Checkpoint</div>
                  <div style="font-weight:600;color:#3c3260;font-size:.88rem;
                              word-break:break-all">scene_cnn.pt</div>
                  <div class="small-note" style="margin-top:.5rem">Epochs -
                    validation macro F1</div>
                  <div style="font-weight:600;color:#3c3260;font-size:.88rem">
                    {scene_epoch if scene_epoch is not None else '?'} -
                    {float(scene_metrics.get('val_macro_f1', 0)):.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption(
                "No CNN checkpoint yet: run `python src/train_classifier.py` to add "
                "the oil-spill vs seepage stage."
            )

        st.markdown("### Legend")
        names = class_names_for(config["mode"])
        palette = palette_for(config["mode"])
        chips = ['<span><i style="background:#f0f0f5;border:1px solid #dcdce6"></i>SEA</span>']
        for cls, colour in palette.items():
            chips.append(
                f'<span><i style="background:rgb{colour}"></i>{names[cls]}</span>')
        st.markdown(f'<div class="legend">{"".join(chips)}</div>',
                    unsafe_allow_html=True)

        st.markdown("### Display")
        alpha = st.slider("Overlay opacity", 0.1, 0.8, alpha, 0.05)

        with st.expander("Verdict thresholds"):
            st.markdown(
                f"""
                - **Detected** - slick covers at least
                  **{VERDICT_STRONG_COVERAGE:.0%}** of the image *and* mean pixel
                  confidence is at least **{VERDICT_STRONG_CONFIDENCE:.0%}**.
                - **Likely** - something is detected above speckle level, but the
                  slick is small, fragmented or uncertain.
                - **No slick** - the largest predicted patch is under
                  **{VERDICT_MIN_PATCH_SHARE:.2%}** of the image.
                """
            )
            st.caption(
                "Thresholds were calibrated on the held-out test split; see the "
                "\"How it decides\" tab."
            )

        st.markdown("---")
        st.markdown(
            '<p class="small-note">Retrain:<br>'
            "<code>python src/train.py --epochs 12</code><br>"
            "Re-evaluate:<br><code>python src/evaluate.py</code></p>",
            unsafe_allow_html=True,
        )
    return alpha


def verdict_card(verdict: dict, mode: str, names: dict) -> None:
    label = verdict["label"].replace(" - ", " — ")
    level = verdict["level"]
    st.markdown(
        f"""
        <div class="verdict verdict-{level}">
          <div class="tag">{LEVEL_TITLES[level]}</div>
          <div class="label">{label}</div>
          <div class="detail">{verdict['detail']}.</div>
          <div class="stats">
            <div class="stat"><span>slick coverage</span>
                 <b>{verdict['coverage']:.2%}</b></div>
            <div class="stat"><span>largest patch</span>
                 <b>{verdict['patch_share']:.2%}</b></div>
            <div class="stat"><span>patches</span>
                 <b>{verdict['patch_count']}</b></div>
            <div class="stat"><span>pixel confidence</span>
                 <b>{verdict['mean_confidence']:.0%}</b></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


DECISION_TAGS = {
    "detected": "Two-stage verdict - oil spill indicated",
    "likely": "Two-stage verdict - needs review",
    "lookalike": "Two-stage verdict - natural look-alike",
    "uncertain": "Two-stage verdict - needs a human",
    "none": "Two-stage verdict",
}


def decision_card(fused: dict) -> None:
    """Combined two-stage banner (CNN scene type + U-Net slick extent)."""
    level = fused["level"]
    st.markdown(
        f"""
        <div class="verdict verdict-{level}">
          <div class="tag">{DECISION_TAGS.get(level, 'Two-stage verdict')}</div>
          <div class="label">{fused['label']}</div>
          <div class="detail">{fused['detail']}.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def next_steps(fused: dict) -> list[dict]:
    """The four response steps, worded for this result and kept short."""
    seepage = fused["level"] == "lookalike"
    return [
        {
            "title": "Preserve the evidence",
            "body": (
                "Download this report and keep the original SAR file untouched - "
                "no cropping, recolouring or resampling."
            ),
        },
        {
            "title": "Confirm the scene",
            "body": (
                "Note the place, the acquisition date and time, and the satellite "
                "from the scene metadata. Check a second image of the same area: "
                "wind, rain and ship wakes look like slicks in SAR."
            ),
        },
        {
            "title": (
                "Ask for confirmation before reporting" if seepage else
                "Notify the authority for those waters"
            ),
            "body": (
                "The CNN reads this slick as natural seepage, which is not pollution. "
                "Have a duty officer confirm it before it is reported as a spill."
                if seepage else
                "Contact the MRCC covering the area - the Indian Coast Guard for "
                "Indian waters, the US National Response Center for US waters, or "
                "the coast guard or pollution authority of the country whose waters "
                "the tile covers. Describe what was observed, not what the model "
                "predicted."
            ),
        },
        {
            "title": "Send the notification",
            "body": (
                "Include the place, date and time, the observation, this report and "
                "your contact details. The buttons below open the official pages; "
                "nothing is sent for you."
            ),
        },
    ]


def show_what_next(fused: dict, out_of_distribution: bool) -> None:
    st.subheader("What next?")
    if out_of_distribution:
        st.warning(
            "There is no result to act on: this input was rejected as unlike a SAR "
            "tile. Nothing here should be reported."
        )
        return

    st.caption(
        "The models only produce evidence. A person has to review it and, if it holds "
        "up, tell the authority that covers those waters."
    )
    steps = next_steps(fused)
    body = "".join(
        f'<div class="step"><div class="n">{index}</div><div>'
        f'<b>{step["title"]}</b><p>{step["body"]}</p></div></div>'
        for index, step in enumerate(steps, start=1)
    )
    st.markdown(f'<div class="panel">{body}</div>', unsafe_allow_html=True)

    if fused["level"] == "lookalike":
        st.info(
            "This run points to natural seepage, so the advice is to confirm before "
            "reporting rather than to report. The official pages stay available in "
            "case a human analyst disagrees with the model."
        )

    columns = st.columns(len(OFFICIAL_REPORTING))
    for column, (label, url) in zip(columns, OFFICIAL_REPORTING):
        column.link_button(label, url, width="stretch")

    st.warning(
        "This app does not notify anyone. Nothing is sent when you open these pages "
        "or download the report - contacting the authority is your own step. Model "
        "output is not proof of a spill."
    )


def make_report(*, image_name: str, fused: dict, verdict: dict, scene: dict | None,
                class_rows: list[dict], rgb: np.ndarray,
                heat: np.ndarray, mask_view: np.ndarray, overlay: np.ndarray,
                trained_epoch, val_metrics: dict, scene_epoch, scene_metrics: dict,
                mode: str) -> bytes:
    """Build the incident PDF for the image currently on screen."""
    unet_epoch = trained_epoch if trained_epoch is not None else "?"
    if val_metrics:
        unet_score = f"{unet_epoch} / {float(val_metrics.get('mean_iou_foreground', 0)):.3f}"
    else:
        unet_score = "n/a"
    if scene_metrics:
        cnn_score = (f"{scene_epoch if scene_epoch is not None else '?'} / "
                     f"{float(scene_metrics.get('val_macro_f1', 0)):.3f}")
    else:
        cnn_score = "not trained"

    model_info = {
        "Stage 2 - U-Net checkpoint": "outputs/models/best_model.pt",
        "Stage 2 - epochs / validation foreground IoU": unet_score,
        "Stage 1 - CNN checkpoint": "outputs/models/scene_cnn.pt",
        "Stage 1 - epochs / validation macro F1": cnn_score,
        "Slick classes in this checkpoint": ENCODER_NAMES.get(mode, mode),
        "Input size": "256 x 256 (resized from the original tile)",
    }
    notes = [
        "The CNN is trained on OIL SPILL and SEEPAGE tiles only; it has no clean-sea "
        "class, so 'no slick' is always decided by the U-Net stage.",
        "Mixed-signature tiles were excluded from CNN training rather than relabelled.",
    ]
    return build_report_pdf(
        image_name=image_name,
        generated_at=datetime.datetime.now(),
        fused=fused,
        seg_verdict=verdict,
        scene=scene,
        class_rows=class_rows,
        images={
            "input": rgb,
            "cnn": cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR),
            "probability": heat,
            "mask": mask_view,
            "overlay": overlay,
        },
        model_info=model_info,
        next_steps=next_steps(fused),
        notes=notes,
    )


def show_method(verdict: dict | None, mode: str) -> None:
    st.subheader("Where the classification actually happens")
    st.markdown(
        """
        <div class="panel">
          <div class="step"><div class="n">1</div><div>
            <b>Scene classification (CNN)</b>
            <p>The tile is resized to 256×256 and passed through the scene CNN. It
            returns two scores - oil spill and natural seepage - and the larger one
            names the scene. This stage answers <i>what kind</i> of slick it is.</p>
          </div></div>
          <div class="step"><div class="n">2</div><div>
            <b>Pixel classification (U-Net)</b>
            <p>The same tile goes through the U-Net, which returns one score per class
            for every pixel, turned into probabilities with softmax.</p>
          </div></div>
          <div class="step"><div class="n">3</div><div>
            <b>Mask</b>
            <p>Each pixel takes its highest-probability class (<code>argmax</code>).
            That is the entire prediction: a label map, nothing more. It is
            upsampled back to the size of your image.</p>
          </div></div>
          <div class="step"><div class="n">4</div><div>
            <b>Image-level verdict</b>
            <p>The U-Net never says "oil" or "no oil" directly. The app counts
            slick pixels, measures the largest connected patch and averages pixel
            confidence, then combines that with the CNN's scene type to name the
            image.</p>
          </div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**The rule**")
    st.markdown(
        f"""
| Verdict | Condition |
|---|---|
| No oil slick detected | largest patch < {VERDICT_MIN_PATCH_SHARE:.2%} of the image (speckle only) |
| Likely slick — review | anything above speckle, but coverage < {VERDICT_STRONG_COVERAGE:.0%} **or** pixel confidence < {VERDICT_STRONG_CONFIDENCE:.0%} |
| Slick detected | coverage ≥ {VERDICT_STRONG_COVERAGE:.0%} **and** pixel confidence ≥ {VERDICT_STRONG_CONFIDENCE:.0%} |
| Unreliable input — no verdict | image intensity spread < 3/255 (near-uniform, not a SAR tile): the rule is skipped entirely |
"""
    )

    if verdict is not None:
        st.markdown("**This image against the rule**")
        rows = [
            ("Slick pixels", f"{verdict['slick_pixels']:,} of {verdict['total_pixels']:,}",
             f"{verdict['coverage']:.4%} of the image"),
            ("Largest patch", f"{verdict['largest_patch_px']:,} px",
             f"{verdict['patch_share']:.4%} · needs ≥ {verdict['min_patch_px']:,} px"),
            ("Mean pixel confidence", f"{verdict['mean_confidence']:.3f}",
             f"needs ≥ {VERDICT_STRONG_CONFIDENCE:.2f} for \"detected\""),
        ]
        st.dataframe(
            pd.DataFrame(rows, columns=["measure", "value", "context"]),
            hide_index=True, use_container_width=True,
        )

    st.markdown("**In the code**")
    st.markdown(
        """
- `src/predict.py::segment_array` — the network forward pass, softmax and `argmax`
  that produce the pixel mask.
- `src/predict.py::verdict_from_prediction` — the image-level rule above.
- `app/app.py` — decoding the upload, overlaying the mask and building the verdict.
"""
    )
    st.info(
        "The rule is a decision layer on top of the segmentation, not a second "
        "trained classifier. Its cut-offs are calibrated on 22 held-out tiles, all "
        "of which contain some slick — so a confident \"no slick\" has not been "
        "validated against real clean-sea tiles."
    )


def main() -> None:
    header()

    default_checkpoint = str(MODELS_DIR / "best_model.pt")
    checkpoint = st.session_state.get("checkpoint", default_checkpoint)

    if not Path(checkpoint).is_file():
        st.warning(
            "No checkpoint found at `outputs/models/best_model.pt`. Run "
            "`python src/train.py --smoke` (quick) or `--epochs 12` (full)."
        )
        return

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model, config, trained_epoch, val_metrics = get_model(checkpoint, device_name)
    except Exception as exc:
        st.error(f"Could not load the checkpoint: {exc}")
        return

    mode = config["mode"]
    names = class_names_for(mode)

    # Stage 1 is optional: without its checkpoint the app still segments, and says so.
    scene_model = scene_config = None
    scene_epoch = None
    scene_metrics = classifier_metrics()
    cnn_error = None
    if SCENE_CHECKPOINT.is_file():
        try:
            scene_model, scene_config, scene_epoch, _ = get_scene_model(
                str(SCENE_CHECKPOINT), device_name)
        except Exception as exc:
            cnn_error = str(exc)
    else:
        cnn_error = ("no checkpoint at outputs/models/scene_cnn.pt - run "
                     "`python src/train_classifier.py`")

    alpha = sidebar(config, trained_epoch, val_metrics, 0.45, scene_metrics,
                    scene_epoch)

    st.markdown("#### 1 · Choose a SAR image")
    source = st.radio(
        "Image source",
        ["Upload an image", "Use a dataset test tile"],
        horizontal=True,
        label_visibility="collapsed",
    )

    upload = None
    sample = None
    if source == "Upload an image":
        upload = st.file_uploader(
            "Upload a SAR tile (PNG or JPG)",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
        )
    else:
        tiles = dataset_tiles()
        if not tiles:
            st.info("Dataset not found, so there are no built-in tiles to show.")
        else:
            options = [tile["id"] for tile in tiles]
            # a genuine OIL SPILL test tile, so the demo shows both stages agreeing
            preferred = "IMG_17_TILE_004"
            index = options.index(preferred) if preferred in options else 0
            chosen = st.selectbox("Dataset test tile", options, index=index)
            sample = next(tile for tile in tiles if tile["id"] == chosen)
            st.caption(
                "One sample dataset, read in place - nothing is copied. Uploads are "
                "not restricted to it: any 8-bit PNG/JPG SAR tile from any region "
                "goes through the same two models."
            )

    if upload is None and sample is None:
        st.markdown("#### How it works")
        show_method(None, mode)
        return

    try:
        if upload is not None:
            rgb = decode_upload(upload.getvalue(), upload.name)
            image_name = upload.name
        else:
            data = Path(sample["path"]).read_bytes()
            rgb = decode_upload(data, Path(sample["path"]).name)
            image_name = Path(sample["path"]).name
    except Exception as exc:
        st.error(f"Could not read the image: {exc}")
        return

    with st.spinner("Segmenting the image..."):
        result = segment_array(model, rgb, config["image_size"], device_name)

    prediction = result["prediction"]
    overlay = build_overlay(rgb, prediction, mode, alpha)
    mask_view = colorize_mask(prediction, mode)
    heat = probability_view(result["probabilities"], mode)
    rows = class_table(prediction, result["confidence"], mode)
    verdict = verdict_from_prediction(prediction, result["confidence"], mode)

    slick_ids = [c for c in names if c != 0]
    slick_mask = np.isin(prediction, slick_ids)

    # Guard rail: both models were trained on textured SAR tiles. A near-uniform
    # image is outside that distribution, so the mask below is not meaningful.
    grey_std = float(np.asarray(rgb, dtype=np.float32).std())
    out_of_distribution = grey_std < 3.0

    scene = None
    if scene_model is not None and not out_of_distribution:
        with st.spinner("Classifying the scene..."):
            scene = predict_scene(
                scene_model, rgb, int(scene_config.get("image_size", 256)),
                device_name)
    fused = fuse_with_segmentation(scene, verdict)

    st.markdown("#### 2 · Result")

    if out_of_distribution:
        st.warning(
            f"This image has almost no contrast (intensity spread {grey_std:.1f}/255). "
            "It does not look like a SAR tile, so the model's output for it is not a "
            "usable answer. No verdict is given."
        )
        st.markdown(
            """
            <div class="verdict verdict-unreliable">
              <div class="tag">No verdict - input rejected</div>
              <div class="label">UNRELIABLE INPUT</div>
              <div class="detail">The tile is near-uniform, which no real Sentinel-1
              SAR crop is. The network was trained only on textured, slick-bearing
              SAR tiles, so on flat input it defaults to large confident blob masks.
              Anything it says here - oil, likely or not - should be disregarded.
              Feed it a real SAR tile instead - a PNG/JPG from IMAGES/IMG-RGB/ or
              one of the dataset test tiles.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        decision_card(fused)
        if scene is not None:
            stages = st.columns(4)
            stages[0].metric("Stage 1 - CNN", scene["label"],
                             f"{scene['confidence']:.0%} sure")
            for offset, (name, value) in enumerate(
                    scene["probabilities"].items(), start=1):
                stages[offset].metric(name, f"{value:.1%}")
            stages[3].metric("Stage 2 - U-Net coverage",
                             f"{verdict['coverage']:.2%}")
            st.caption(
                "The CNN types the slick, the U-Net measures how much of the tile "
                f"is slick. Combined call: {fused['stages']}."
            )
        else:
            verdict_card(verdict, mode, names)
            if cnn_error:
                st.caption(f"Stage 1 CNN not used: {cnn_error}")

    tabs = st.tabs(["Detection", "What Next?", "How it decides"])

    with tabs[0]:
        if out_of_distribution:
            st.caption(
                "Raw model output on a rejected input, shown for transparency only - "
                "these four panels are not evidence of a slick."
            )
        view = st.columns(4)
        view[0].image(rgb, caption=f"Input · {image_name}", use_container_width=True)
        view[1].image(
            heat, caption="Slick probability (bright = slick)",
            use_container_width=True,
        )
        view[2].image(mask_view, caption="Predicted mask", use_container_width=True)
        view[3].image(overlay, caption="Overlay on the SAR image", use_container_width=True)

        metrics = st.columns(4)
        metrics[0].metric("Slick pixels", f"{int(slick_mask.sum()):,}")
        metrics[1].metric("Share of image", f"{verdict['coverage']:.2%}")
        metrics[2].metric("Largest patch", f"{verdict['patch_share']:.2%}")
        metrics[3].metric("Pixel confidence", f"{verdict['mean_confidence']:.3f}")

        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Pixels per class**")
            table = pd.DataFrame(rows)[["class", "pixels", "share", "mean_confidence"]]
            st.dataframe(
                table.style.format({"share": "{:.3%}", "mean_confidence": "{:.3f}"}),
                hide_index=True, use_container_width=True,
            )
        with right:
            st.markdown("**Reading the verdict**")
            if out_of_distribution:
                st.write(
                    "No verdict is shown for this image because it is outside the "
                    "distribution the model was trained on (see the note above). "
                    "The numbers in this tab describe the raw mask, not an oil call."
                )
            elif verdict["level"] == "detected":
                st.write(
                    f"A coherent slick covers {verdict['coverage']:.1%} of the tile in "
                    f"{verdict['patch_count']} patch(es), and the model is confident "
                    "about those pixels."
                )
            elif verdict["level"] == "likely":
                st.write(
                    "Something slick-like is present, but it is small, fragmented or "
                    "low-confidence. Sentinel-1 look-alikes (low wind, natural films, "
                    "ship wakes) behave the same way, so this needs a human check."
                )
            else:
                st.write(
                    "The mask is empty or only speckle. On this dataset most tiles do "
                    "contain a little slick, so treat this as \"nothing actionable\" "
                    "rather than proof of clean water."
                )
            st.caption(
                "Slick = " + " + ".join(names[c] for c in slick_ids) +
                " in this checkpoint's label mode."
            )

    with tabs[1]:
        show_what_next(fused, out_of_distribution)
        if not out_of_distribution:
            st.markdown("---")
            st.markdown("**Report**")
            st.caption(
                "One page: the result, the three images, both models' numbers and "
                "these four steps."
            )
            try:
                pdf = make_report(
                    image_name=image_name, fused=fused, verdict=verdict, scene=scene,
                    class_rows=rows, rgb=rgb, heat=heat,
                    mask_view=mask_view, overlay=overlay, trained_epoch=trained_epoch,
                    val_metrics=val_metrics, scene_epoch=scene_epoch,
                    scene_metrics=scene_metrics, mode=mode,
                )
            except Exception as exc:
                st.error(f"Could not build the PDF report: {exc}")
            else:
                st.download_button(
                    "Download the PDF report",
                    data=pdf,
                    file_name=f"oil_spill_report_{Path(image_name).stem}.pdf",
                    mime="application/pdf",
                )

    with tabs[2]:
        show_method(verdict, mode)

    st.caption(
        "A segmentation output is a hypothesis, not proof of an oil spill. "
        "Low-wind areas and natural films produce look-alikes in SAR."
    )


if __name__ == "__main__":
    main()
