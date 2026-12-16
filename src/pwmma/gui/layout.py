# src/pwmma/gui/layout.py
"""Dash component tree for the pwmma GUI. Built per page load so saved defaults apply.

Desktop-EDA skeleton: title bar / toolbar / body (inputs left, results right) /
status bar. All theming lives in assets/style.css; the few inline styles here
are one-off height/spacing tweaks only.
"""
from __future__ import annotations

from dash import dcc, html

from . import defaults
from .callbacks import render_chain_header, render_chain_rows


def _field(label: str, component) -> html.Div:
    """A small column label stacked above its input."""
    return html.Div([html.Div(label, className="lbl"), component], className="field")


def _cache_field(label, component_id, value):
    options = [{"label": "Off", "value": "off"},
               {"label": "Read only", "value": "read"},
               {"label": "Write only", "value": "write"},
               {"label": "Read and write", "value": "readwrite"}]
    return _field(label, dcc.Dropdown(id=component_id, clearable=False, options=options,
                                      value=value, style={"width": "155px"}))


def _titlebar() -> html.Div:
    return html.Div([
        html.Div(className="logo"),
        html.Span("pwmma", className="title"),
        html.Span("Mode-Matching Analyzer", className="subtitle"),
    ], className="titlebar")


def _toolbar(d: dict) -> html.Div:
    return html.Div([
        html.Button("▶ Run", id="run-button", n_clicks=0, className="btn-primary"),
        html.Button("⏹ Stop", id="stop-button", n_clicks=0, disabled=True),
        html.Button("💾 Save as default", id="save-default", n_clicks=0),
        html.Div(className="toolbar-sep"),
        html.Span("precision", className="lbl"),
        dcc.Dropdown(id="precision", options=["single", "double"],
                     value=d.get("precision", "single"), clearable=False,
                     className="dd-small"),
        dcc.Checklist(id="use-gpu", options=[{"label": " GPU", "value": "gpu"}],
                      value=d.get("use_gpu", ["gpu"]), className="inline-check"),
        html.Div(className="toolbar-sep"),
        html.Span("compute", className="lbl"),
        dcc.Dropdown(id="compute-select",
                     options=[{"label": "Both", "value": "both"},
                              {"label": "S-parameters", "value": "spars"},
                              {"label": "Mode analysis", "value": "energy"}],
                     value=d.get("compute", "both"), clearable=False,
                     className="dd-small"),
    ], className="toolbar")


def _left_panel(d: dict) -> html.Div:
    return html.Div([
        html.Fieldset([
            html.Legend("Structure preview"),
            dcc.RadioItems(id="preview-axis", options=[{"label": "z–x", "value": "x"},
                                                       {"label": "z–y", "value": "y"}],
                           value="x", inline=True, className="inline-check"),
            dcc.Graph(id="structure-preview", config={"displayModeBar": False},
                      style={"height": "216px"}),
        ], className="group"),

        html.Fieldset([
            html.Legend("Waveguide chain"),
            html.Div([
                render_chain_header(),
                html.Div(id="chain-rows", children=render_chain_rows(d["rows"])),
            ], className="chain-scroll"),
            html.Div([
                html.Button("+ add waveguide", id="add-wg", n_clicks=0,
                            className="btn-small"),
                dcc.Checklist(id="sym",
                              options=[{"label": " symmetric (sym)", "value": "sym"}],
                              value=d.get("sym", ["sym"]), className="inline-check"),
            ], className="row", style={"marginTop": "6px"}),
            html.Div(
                "a/r = rect width a or circle radius r · b = rect height (rect only) · "
                "x0, y0 = transverse center (blank = 0) · l = length · N = modes · εr = permittivity. "
                "Geometry in mm. For each sidewall σ (S/m), leave blank or enter PEC for a perfect conductor.",
                className="hint",
            ),
        ], className="group"),

        html.Fieldset([
            html.Legend("Solver settings"),
            html.Div([
                # One pipeline-wide "use about this many cores" budget: caps the
                # BLAS threads of the coupling-matrix build and the S-matrix sweep.
                _field("nproc (BLAS threads)",
                       dcc.Input(id="nproc", type="number",
                                 value=d.get("nproc", 8),
                                 className="num-input")),
                _field("Junction σ (S/m)",
                       dcc.Input(id="junction-sigma", type="text",
                                 value=d["junction_sigma"], placeholder="PEC",
                                 style={"width": "112px"})),
            ], className="row"),
            html.Div("Junction σ applies to all metal end faces. Leave blank or enter PEC for a perfect conductor. "
                     "Mode analysis always uses lossless walls and junctions.", className="hint"),
            html.Div([
                _field("Port excitation",
                       dcc.Dropdown(id="excitation-mode", clearable=False,
                                    options=[{"label": "all", "value": "all"},
                                             {"label": "0 (first mode)", "value": 0}],
                                    value=d.get("excitation_mode", "all"),
                                    style={"width": "165px"})),
            ], className="row", style={"marginTop": "6px"}),
            html.Div("Select 0 to reduce the S-parameter solve on centered chains. "
                     "Uniform sweeps keep all response modes.", className="hint"),
            html.Div([
                _cache_field("Coupling cache (C)", "cache-mode", d["cache_mode"]),
                _cache_field("End-face cache (G)", "surface-cache-mode", d["surface_cache_mode"]),
            ], className="row", style={"marginTop": "6px"}),
            html.Div([
                dcc.Input(id="cache-dir", type="text", value=d["cache_dir"],
                          placeholder="cache directory", className="grow-input"),
                html.Button("Prune cache", id="prune-cache", n_clicks=0,
                            className="btn-small"),
                html.Span(id="prune-status", className="hint"),
            ], className="row", style={"marginTop": "6px"}),
        ], className="group"),

        html.Fieldset([
            html.Legend("Frequency sampling"),
            html.Div([
                _field("start", dcc.Input(id="f-start", type="number",
                                          value=d.get("f_start", 28.0),
                                          className="num-input")),
                html.Span("–", className="lbl range-dash"),
                _field("stop", dcc.Input(id="f-stop", type="number",
                                         value=d.get("f_stop", 34.0),
                                         className="num-input")),
                html.Span("GHz ×", className="lbl range-dash"),
                _field("points", dcc.Input(id="f-n", type="number", min=3,
                                           value=d.get("f_n", 61),
                                           className="num-input")),
                # points (min 3: both ends + center) defines the uniform grid
                # in BOTH modes. Checked = AFS refines on top of that grid
                # (fundamental-mode line); unchecked = the plain uniform
                # research line. Either way the S-parameter display ends in
                # an AAA rational fit of the solved samples.
                dcc.Checklist(
                    id="sweep-mode",
                    options=[{"label": " adaptive (AFS)", "value": "adaptive"}],
                    value=["adaptive"] if d.get("sweep") == "adaptive" else [],
                    className="inline-check"),
            ], className="row"),
        ], className="group"),
    ], className="left-panel")


def _right_panel() -> html.Div:
    return html.Div([
        dcc.Tabs(id="result-tab", value="energy", className="eda-tabs", children=[
            dcc.Tab(label="S-parameters", value="spars",
                    className="eda-tab", selected_className="eda-tab--selected"),
            dcc.Tab(label="Energy coupling", value="energy",
                    className="eda-tab", selected_className="eda-tab--selected"),
        ]),
        html.Div([
            html.Div([
                html.Span("output mode(s)", className="lbl"),
                dcc.Dropdown(id="spars-out-modes", multi=True, value=[0],
                             options=[{"label": "0", "value": 0}], clearable=False,
                             className="dd-modes"),
                html.Span("input mode(s)", className="lbl"),
                dcc.Dropdown(id="spars-in-modes", multi=True, value=[0],
                             options=[{"label": "0", "value": 0}], clearable=False,
                             className="dd-modes"),
                html.Span("· |S11| reflection + |S21| transmission, dB",
                          className="hint"),
            ], id="spars-controls", className="energy-controls-row"),
            html.Div([
                html.Span("section", className="lbl"),
                dcc.Dropdown(id="section-select", placeholder="section",
                             className="dd-small"),
                dcc.RadioItems(id="plot-kind", options=["line", "heatmap"],
                               value="line", inline=True, className="inline-check"),
                html.Div(dcc.Slider(id="mode-threshold", min=0.0, max=0.2,
                                    step=0.01, value=0.04), className="slider-box"),
                dcc.Checklist(id="db-toggle", options=[{"label": " dB", "value": "db"}],
                              value=["db"], className="inline-check"),
                html.Span("mode", className="lbl"),
                dcc.Dropdown(id="mode-type-filter", options=["TE", "TM"],
                             placeholder="TE+TM", className="dd-small dd-xs"),
                dcc.Input(id="m-filter", type="number", placeholder="m", min=0,
                          debounce=True, className="num-xs"),
                dcc.Input(id="n-filter", type="number", placeholder="n", min=0,
                          debounce=True, className="num-xs"),
                html.Span("band", className="lbl"),
                dcc.Input(id="ef-lo", type="number", placeholder="min",
                          debounce=True, className="num-xs"),
                html.Span("–", className="lbl"),
                dcc.Input(id="ef-hi", type="number", placeholder="max",
                          debounce=True, className="num-xs"),
                html.Span("GHz", className="lbl"),
            ], id="energy-controls", className="energy-controls-row"),
            dcc.Graph(id="sparam-graph", className="result-graph", responsive=True),
            dcc.Graph(id="energy-graph", className="result-graph", responsive=True),
            html.Div(id="status", className="error-text"),
        ], className="plot-frame"),
    ], className="right-panel")


def _statusbar() -> html.Div:
    # Three blocks: fixed-width status word + LED (so the bar never shifts),
    # the bar itself, then the dynamic run info alongside the config summary.
    return html.Div([
        html.Div([
            html.Span(id="run-led", className="led led-idle"),
            html.Span("idle", id="run-status"),
        ], className="cell cell-status"),
        html.Div([
            html.Progress(id="run-progress", value="0", max="100",
                          className="eda-progress"),
        ], className="cell"),
        html.Div([
            html.Span(id="run-info", className="num run-info"),
            html.Span(id="config-summary", className="num"),
        ], className="cell grow"),
    ], className="statusbar")


def build_layout() -> html.Div:
    d = defaults.load_defaults()
    d["rows"] = [dict(row, _id=str(i)) for i, row in enumerate(d["rows"])]
    return html.Div([
        _titlebar(),
        _toolbar(d),
        html.Div([_left_panel(d), _right_panel()], className="app-body"),
        _statusbar(),
        dcc.Store(id="chain-store", data=d["rows"]),
        dcc.Store(id="chain-move"),
        dcc.Store(id="result-store"),  # holds a cache token + meta, not the heavy arrays
        dcc.Store(id="save-tick"),  # server output for the "save as default" button
    ], id="app-root")
