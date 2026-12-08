"""Describe the local web interface styling as Python data."""

BASE = {
    ":root": {
        "font-family": '"Source Sans 3",system-ui,sans-serif',
        "color": "#273630",
        "background": "#f6f7f2",
        "font-size": "16px",
    },
    "*": {
        "box-sizing": "border-box",
    },
    "body": {
        "margin": "0",
    },
    "header": {
        "border-bottom": "1px solid #cdd4c7",
        "display": "flex",
        "align-items": "baseline",
        "gap": "1rem",
        "padding": "1.1rem max(5vw,calc((100% - 1000px)/2))",
    },
    "header a": {
        "font": "600 1.65rem Georgia,serif",
        "color": "#183c36",
        "text-decoration": "none",
        "white-space": "nowrap",
    },
    "header span,.hint,figcaption": {
        "color": "#53635c",
        "font-size": ".9rem",
    },
    "main": {
        "width": "min(1000px,90%)",
        "margin": "3rem auto 5rem",
    },
    "h1": {
        "font-size": "clamp(1.7rem,4vw,2.8rem)",
        "margin": "0 0 .45rem",
        "letter-spacing": "-.04em",
    },
    ".intro": {
        "font-size": "1.07rem",
        "margin": "0 0 1.8rem",
        "overflow-wrap": "anywhere",
    },
    "p,li": {
        "line-height": "1.65",
    },
    "form,figure,.metrics": {
        "border": "1px solid #cdd4c7",
        "background": "white",
    },
    "form": {
        "max-width": "710px",
        "padding": "clamp(1.2rem,3vw,2rem)",
        "border-radius": "6px",
    },
    "label": {
        "display": "block",
        "font-weight": "650",
        "margin": ".4rem 0 .55rem",
    },
    "label span,.metrics span": {
        "font-size": ".87rem",
        "font-weight": "400",
    },
    "input[type=file],input[type=number],select": {
        "font": "inherit",
        "width": "100%",
        "border": "1px solid #aebbb2",
        "border-radius": "4px",
        "padding": ".7rem",
        "background": "#fafbf8",
    },
    "input[type=file]::file-selector-button": {
        "border": "0",
        "border-radius": "3px",
        "margin-right": ".7rem",
        "background": "#dfeae3",
        "padding": ".45rem .85rem",
        "color": "#173f34",
    },
    "input[type=number]": {
        "max-width": "310px",
    },
    ".hint": {
        "margin": ".35rem 0 1.3rem",
    },
    ".option": {
        "display": "flex",
        "gap": ".45rem",
        "align-items": "center",
        "font-size": ".94rem",
        "font-weight": "400",
        "margin": "1.1rem 0 1.6rem",
    },
    "button,.download": {
        "border": "0",
        "border-radius": "4px",
        "background": "#145144",
        "color": "white",
        "font": "600 1rem inherit",
        "padding": ".8rem 1.3rem",
        "cursor": "pointer",
        "text-decoration": "none",
        "display": "inline-block",
    },
    "button": {
        "font-family": "inherit",
        "font-size": "1rem",
    },
    ".error,.checks": {
        "background": "#fbf1d9",
        "padding": ".9rem 1.4rem",
        "color": "#604419",
        "border-left": "3px solid #b08136",
    },
    ".checks": {
        "padding-left": "2.2rem",
    },
    ".topline": {
        "display": "flex",
        "justify-content": "space-between",
        "gap": "1em",
    },
    ".topline a,.secondary": {
        "color": "#145144",
    },
    ".metrics": {
        "display": "grid",
        "grid-template-columns": "repeat(3,1fr)",
        "padding": "1rem",
        "gap": "1rem",
        "border-radius": "5px",
    },
    ".metrics h2": {
        "font-size": ".94rem",
        "color": "#51665c",
        "margin": "0 0 .4rem",
    },
    ".metrics strong": {
        "font-size": "1.75rem",
        "color": "#173f34",
    },
    ".metrics strong.small": {
        "font-size": "1.25rem",
    },
    "figure": {
        "margin": "1.25rem 0",
        "padding": ".65rem",
        "border-radius": "5px",
    },
    "img": {
        "width": "100%",
        "height": "auto",
        "display": "block",
    },
    "figcaption": {
        "margin": ".4rem",
    },
    ".secondary": {
        "margin": ".75rem",
    },
    ":is(a, button, input, select):focus-visible": {
        "outline": "3px solid #bd893d",
        "outline-offset": "2px",
    },
    ".detail-view": {
        "margin": "1.25rem 0",
        "padding": ".85rem 1rem",
        "border": "1px solid #cdd4c7",
        "border-radius": "5px",
        "background": "white",
    },
    ".detail-view summary": {
        "color": "#173f34",
        "font-weight": "650",
        "cursor": "pointer",
    },
    ".detail-controls": {
        "display": "flex",
        "flex-wrap": "wrap",
        "gap": ".3rem 2rem",
        "margin-top": ".7rem",
        "align-items": "end",
        "border": "none",
        "padding": "0",
        "max-width": "100%",
    },
    ".detail-controls label": {
        "display": "grid",
        "gap": ".25rem",
        "min-width": "7rem",
        "font-size": ".93rem",
        "margin": "0",
    },
    ".detail-hint": {
        "margin": ".35rem 0 .7rem",
        "color": "#53635c",
        "font-size": ".9rem",
    },
    ".detail-viewport": {
        "overflow": "auto",
        "max-height": "min(72vh, 850px)",
        "background": "#f1f3ef",
        "border": "1px solid #d5ddd4",
    },
    ".detail-stage": {
        "position": "relative",
        "width": "100%",
    },
    ".detail-mask": {
        "position": "absolute",
        "inset": "0",
        "opacity": ".5",
        "pointer-events": "none",
    },
    ".detail-viewport:focus-visible,\n.detail-view summary:focus-visible": {
        "outline": "3px solid #bd893d",
        "outline-offset": "2px",
    },
    ".detail-controls select": {
        "padding": ".5rem",
        "font": "inherit",
        "border": "1px solid #aebbb2",
        "border-radius": "4px",
        "background": "#fafbf8",
    },
}

NARROW = {
    "main": {
        "margin-top": "1.7rem",
    },
    ".metrics": {
        "grid-template-columns": "1fr",
    },
    ".topline": {
        "display": "block",
    },
    ".topline a": {
        "display": "inline-block",
        "margin-bottom": "1rem",
    },
    ".secondary": {
        "display": "inline-block",
    },
}


def _rules(selectors):
    """Serialize static selector and declaration pairs for the browser."""
    blocks = []
    for selector, declarations in selectors.items():
        rules = ";".join(
            f"{name}:{value}" for name, value in declarations.items()
        )
        blocks.append(f"{selector}{{{rules}}}")
    return "\n".join(blocks)


STYLESHEET = _rules(BASE) + "\n@media(max-width:650px){" + _rules(NARROW) + "}"
