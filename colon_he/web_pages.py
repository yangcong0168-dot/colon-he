"""Render the upload form and result pages using Python and escaped HTML."""

from flask import url_for
from markupsafe import Markup


# Integer percentages keep zoom steps exact in both the form and the layout.
ZOOM_LEVELS = tuple(range(100, 301, 25))
OPACITY_LEVELS = tuple(range(0, 101, 5))
REFERENCE_LEGEND = (
    "Cyan outlines predicted crypts. Gold outlines the predicted mucosa."
)


def element(tag, *content, **attributes):
    """Build one HTML element, escaping text and attribute values."""
    attributes_html = Markup("").join(
        Markup(' {}="{}"').format(key.rstrip("_").replace("_", "-"), value)
        for key, value in attributes.items()
        if value is not None
    )
    start = Markup("<{}{}>").format(tag, attributes_html)
    if tag in {"img", "input", "link", "meta"}:
        return start
    return start + Markup("").join(content) + Markup("</{}>").format(tag)


def page(title, *content):
    """Wrap main content in the shared document header and navigation."""
    head = element(
        "head",
        element("meta", charset="utf-8"),
        element(
            "meta",
            name="viewport",
            content="width=device-width,initial-scale=1",
        ),
        element("title", f"{title} · Colon H&E"),
        element("link", rel="stylesheet", href=url_for("stylesheet")),
    )
    header = element(
        "header",
        element("a", "Colon H&E", href=url_for("home")),
        element("span", "Mouse colon histomorphometry"),
    )
    body = element("body", header, element("main", *content))
    return Markup("<!doctype html>\n") + element("html", head, body, lang="en")


def upload_page(error=None):
    """Render the single-ring upload and its native calibration options."""
    form = element(
        "form",
        element("label", "H&E image", for_="image"),
        element(
            "input",
            type="file",
            id="image",
            name="image",
            accept=".png,.jpg,.jpeg,.tif,.tiff,.svs,.ndpi",
            required="",
        ),
        element(
            "p",
            "PNG, JPEG, TIFF, or a single-ring SVS or NDPI slide. "
            "Maximum file size 500 MB.",
            class_="hint",
        ),
        element(
            "label", "Source pixel size ", element("span", "µm/px"), for_="mpp"
        ),
        element(
            "input",
            type="number",
            id="mpp",
            name="mpp",
            min=".02",
            max="8",
            step="any",
            placeholder="Leave blank for calibrated scans",
        ),
        element(
            "p",
            "Microscope PNG and JPEG exports usually need a pixel size. "
            "For a full-page figure, crop the image to a single ring first.",
            class_="hint",
        ),
        element(
            "label",
            element("input", type="checkbox", name="shan", checked=""),
            " Use the Shan scale of 0.5 µm/px for a preview if calibration "
            "is missing. Confirm the original scale before including the "
            "result in a statistical analysis.",
            class_="option",
        ),
        element("button", "Run analysis", type="submit"),
        element(
            "p",
            "Keep this page open while the section is analyzed.",
            class_="hint",
        ),
        action=url_for("upload"),
        method="post",
        enctype="multipart/form-data",
    )
    return page(
        "Section analysis",
        element("h1", "Analyze a colon cross-section"),
        element(
            "p",
            "Upload a color H&E image of one transverse colon ring. "
            "DSS crypt refinement outlines the crypts within the predicted "
            "mucosa. A separate model estimates epithelial injury on a "
            "0–3 scale.",
            class_="intro",
        ),
        element("p", error, class_="error", role="alert") if error else "",
        form,
    )


def _metric(label, value, detail="", small=False):
    """Display a measured value or quality status with its units or context."""
    return element(
        "div",
        element("h2", label),
        element("strong", value, class_="small" if small else None),
        element("span", detail) if detail else "",
    )


def _metrics(data, bands):
    """Display area and injury independently, honoring withheld results."""
    status = data.get("measurement_status")
    fraction = data.get("crypt_area_pct")
    title = (
        "Crypt area fraction in this field"
        if status == "review_partial_field"
        else "Crypt area fraction in mucosa"
    )
    area_title = "Crypt area / mucosal area"
    if data.get("scale_source") == "assumed_profile":
        area_title += " (assumed scale)"
    if status in {
        "review_color_cast",
        "review_crypt_calibration",
        "review_crypt_whitepoint",
        "review_mucosa_extent",
        "review_no_detected_crypts",
    } or (fraction is None and "unreviewed_crypt_area_pct" in data):
        relative = _metric(title, "Needs review")
        absolute = _metric(area_title, "Needs review", small=True)
    else:
        relative = _metric(
            title, "Unavailable" if fraction is None else f"{fraction:.1f}%"
        )
        absolute = _metric(
            area_title,
            f"{data['crypt_area_mm2']:.3f} / {data['mucosa_area_mm2']:.3f}",
            " mm²",
            small=True,
        )
    impc = data.get("impc_epithelial_injury") or {}
    if impc.get("grade") is not None:
        severity = _metric(
            "IMPC epithelial injury estimate",
            f"{impc['grade']} / 3",
            f"Continuous estimate {impc['score']:.2f}",
        )
    else:
        injury = data.get("injury") or {}
        score = injury.get("score_z")
        severity = _metric(
            "Exploratory epithelial injury grade",
            bands.get(injury.get("band"), "Unavailable"),
            f" z = {score:.2f}"
            if injury.get("band") and score is not None
            else "",
        )
    return element("section", relative, absolute, severity, class_="metrics")


def _figure(url, alt, caption):
    """Render an analysis image beside its text alternative and legend."""
    return element(
        "figure",
        element("img", alt=alt, src=url, loading="lazy"),
        element("figcaption", caption),
    )


def _scale_option(name, label, choices, selected):
    """Render only the discrete magnification or opacity choices we support."""
    options = []
    for value in choices:
        text = f"{value / 100:g}×" if name == "zoom" else f"{value}%"
        options.append(
            element(
                "option",
                text,
                value=value,
                selected="" if value == selected else None,
            )
        )
    return element(
        "label",
        label,
        element("select", *options, name=name, id=f"detail-{name}"),
        for_=f"detail-{name}",
    )


def _detail(key, zoom, opacity, expanded, research_status, legend):
    """Render calibrated image layers and controls for a server-side redraw."""
    controls = element(
        "form",
        _scale_option("zoom", "Zoom", ZOOM_LEVELS, zoom),
        _scale_option("opacity", "Overlay opacity", OPACITY_LEVELS, opacity),
        element("button", "Apply view", type="submit"),
        element(
            "input", type="hidden", name="experimental", value=research_status
        )
        if research_status in {"needs_calibration", "failed"}
        else "",
        method="get",
        action=url_for("result", key=key, _anchor="detail-view"),
        class_="detail-controls",
    )
    stage = element(
        "div",
        element(
            "img",
            alt="Colon H&E in its original colors",
            loading="lazy",
            src=url_for("detail_layer", key=key, name="source.jpg"),
        ),
        element(
            "img",
            alt="",
            class_="detail-mask",
            loading="lazy",
            src=url_for("detail_layer", key=key, name="labels.png"),
            style=f"opacity:{opacity / 100:g}",
        ),
        class_="detail-stage",
        style=f"width:{zoom}%",
    )
    return element(
        "details",
        element(
            "summary", "Inspect crypts and mucosa at higher magnification"
        ),
        controls,
        element(
            "p",
            f"{legend} Set opacity to 0% to see the original H&E. "
            "Apply the view, then scroll to inspect a region.",
            class_="detail-hint",
        ),
        element(
            "div",
            stage,
            class_="detail-viewport",
            tabindex="0",
            role="region",
            aria_label="Scrollable tissue image",
        ),
        class_="detail-view",
        id="detail-view",
        open="" if expanded else None,
    )


def _score_notes(data, bands, evidence):
    """Explain both study endpoints and report their available estimates."""
    notes = []
    impc = data.get("impc_epithelial_injury") or {}
    if impc.get("grade") is not None:
        note = (
            "IMPC records epithelial injury on a 0–3 scale. The model uses "
            f"this image to estimate {impc['endpoint']}. The displayed grade "
            "is the rounded continuous estimate."
        )
        if evidence:
            error = evidence["single_section_mouse_macro_mae"]
            note += (
                f" In {evidence['n_mice']} held-out mice from the same "
                f"source, the single-image mean absolute error was "
                f"{error:.2f} points."
            )
        notes.append(element("p", note))
    injury = data.get("injury") or {}
    band = injury.get("band")
    relative = bands.get(band, "Unavailable")
    if band and injury.get("score_z") is not None:
        relative += f" (z = {injury['score_z']:.2f})"
    notes.append(
        element(
            "p",
            f"The relative grade in the Shan cohort is {relative}. "
            "This score estimates the mouse’s mean epithelial injury. A "
            "z score below −0.5 is lower, −0.5 to 0.5 is intermediate, "
            "and above 0.5 is higher. Missed crypts and an inaccurate "
            "mucosal boundary can affect the measured area fraction.",
        )
    )
    return notes


def _download(key, name, label, *, research=False, primary=False):
    """Link to an allowed artifact from the matching analysis branch."""
    endpoint = "experimental_download" if research else "download"
    return element(
        "a",
        label,
        href=url_for(endpoint, key=key, name=name),
        class_="download" if primary else "secondary",
    )


def _research(key, research, status):
    """Display optional experimental estimates and branch-specific failures."""
    refined = research and research.get("crypt_method") == "dss-refined"
    title = (
        "DSS crypt refinement"
        if refined
        else "Experimental crypt segmentation"
    )
    heading = element("h2", title, id="research-heading")
    if research:
        legend = (
            REFERENCE_LEGEND
            if "gold" in research.get("overlay_key", {})
            else "Teal outlines predicted mucosa and bright green "
            "outlines predicted crypts."
        )
        fraction = research["measurement"]["research_fraction_after_qc"]
        if fraction is None:
            estimate = (
                "The experimental area fraction needs review. See the quality "
                "checks in the experimental measurements JSON."
            )
        else:
            estimate = Markup("{}{}{}").format(
                "The experimental model estimates that crypts occupy ",
                element("strong", f"{100 * fraction:.2f}%"),
                " of the predicted mucosal area.",
            )
        items = (
            element(
                "p",
                estimate,
                " This result is separate from the epithelial "
                "injury estimate and the default experiment statistics. "
                "Inspect the overlay at higher magnification. Manual crypt "
                "outlines are still needed to validate the model on external "
                "microscope images.",
            ),
            element(
                "details",
                element("summary", "View experimental overlay"),
                _figure(
                    url_for(
                        "experimental_download", key=key, name="overlay.png"
                    ),
                    "Predicted crypt and mucosal boundaries on the H&E image",
                    legend,
                ),
            ),
            _download(
                key, "overlay.png", "Open experimental overlay", research=True
            ),
            _download(
                key,
                "experimental_mask.png",
                "Experimental mask (PNG)",
                research=True,
            ),
            _download(
                key,
                "experimental_result.json",
                "Experimental measurements (JSON)",
                research=True,
            ),
        )
    elif status == "needs_calibration":
        items = (
            element(
                "p",
                "Experimental segmentation requires microscope calibration. "
                "Enter the native pixel size in µm/px or upload a file "
                "with OME or scanner calibration metadata. The main "
                "analysis results above "
                "have been saved.",
            ),
        )
    elif status == "failed":
        items = (
            element(
                "p",
                "Experimental segmentation failed. The main analysis results "
                "above were saved and are available to download.",
            ),
        )
    else:
        return ""
    return element(
        "section", heading, *items, aria_labelledby="research-heading"
    )


def result_page(
    key,
    data,
    bands,
    flags,
    evidence,
    research,
    research_status,
    has_detail,
    zoom,
    opacity,
    expanded,
):
    """Render a saved result with QC decisions, aligned masks and downloads."""
    active = data.get("qc_flags", [])
    legend = (
        REFERENCE_LEGEND
        if data.get("overlay_palette") == "human-reference-v1"
        else "Gold shading marks predicted crypts. "
        "Teal outlines the predicted mucosa."
    )
    items = [
        element("li", flags.get(flag, flag))
        for flag in active
        if flag != "no_detected_crypts"
        or "review_no_detected_crypts" not in active
    ]
    return page(
        "Analysis results",
        element(
            "div",
            element(
                "div",
                element(
                    "h1",
                    "DSS crypt refinement"
                    if data.get("crypt_method") == "dss-refined"
                    else "Crypt analysis results",
                ),
                element("p", data["input_name"], class_="intro"),
            ),
            element("a", "Analyze another image", href=url_for("home")),
            class_="topline",
        ),
        element("ul", *items, class_="checks") if items else "",
        _metrics(data, bands),
        _figure(
            url_for("download", key=key, name="overlay.png"),
            "Original H&E next to predicted crypts and mucosa",
            f"Original H&E on the left. Model overlay on the right. {legend}",
        ),
        _detail(key, zoom, opacity, expanded, research_status, legend)
        if has_detail
        else "",
        *_score_notes(data, bands, evidence),
        _download(
            key,
            "results.zip",
            "Download main analysis results (ZIP)"
            if research
            else "Download all results",
            primary=True,
        ),
        _download(key, "crypt_components.csv", "Crypt components (CSV)"),
        _download(key, "summary.json", "Measurements (JSON)"),
        _research(key, research, research_status),
    )
