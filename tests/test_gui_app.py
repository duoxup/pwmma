import importlib


def test_gui_package_imports_without_dash_in_core():
    # Importing the core must not require the GUI deps.
    import pwmma  # noqa: F401
    # The gui subpackage exists and is importable on its own.
    mod = importlib.import_module("pwmma.gui")
    assert mod is not None


def test_layout_has_core_component_ids():
    from pwmma.gui.layout import build_layout
    root = build_layout()
    ids = set()

    def walk(c):
        cid = getattr(c, "id", None)
        if isinstance(cid, str):
            ids.add(cid)
        children = getattr(c, "children", None)
        if isinstance(children, (list, tuple)):
            for child in children:
                walk(child)
        elif children is not None:
            walk(children)

    walk(root)
    for required in ["chain-store", "result-store", "run-button", "stop-button",
                     "save-default", "structure-preview", "sparam-graph", "energy-graph",
                     "status", "run-led", "run-status", "run-progress", "config-summary",
                     "mode-type-filter", "m-filter", "n-filter", "ef-lo", "ef-hi",
                     "junction-sigma", "surface-cache-mode", "excitation-mode",
                     "compute-select", "cache-mode", "cache-dir", "prune-cache", "prune-status",
                     "spars-controls", "spars-out-modes", "spars-in-modes"]:
        assert required in ids, f"missing component id {required}"


def test_render_chain_rows_builds_inputs_per_row():
    from pwmma.gui.callbacks import render_chain_rows
    rows = [{"kind": "rec", "a": 7.0, "b": 3.0, "l": 2.0, "N": 24, "er": "1", "sigma": "5.8e7"}]
    children = render_chain_rows(rows)
    assert len(children) == 1
    sigma = next(c for c in children[0].children
                 if isinstance(getattr(c, "id", None), dict) and c.id.get("f") == "sigma")
    assert sigma.value == "5.8e7"
    assert sigma.placeholder == "PEC"


def test_preview_callback_returns_figure():
    import plotly.graph_objects as go

    from pwmma.gui.callbacks import update_structure_preview
    rows = [
        {"kind": "rec", "a": 7.0, "b": 3.0, "l": 2.0, "N": 24, "er": "1", "sigma": "5.8e7"},
        {"kind": "cir", "r": 4.2, "l": 1.5, "N": 64, "er": "1", "sigma": "5.8e7"},
    ]
    fig = update_structure_preview(rows, ["sym"])
    assert isinstance(fig, go.Figure)


def test_create_app_builds_dash_app():
    from pwmma.gui.app import create_app
    app = create_app()
    assert app.layout is not None
    # callbacks registered
    assert len(app.callback_map) > 0


def test_run_analysis_core_produces_result_payload():
    # The pure compute helper behind the background callback.
    from pwmma.gui.callbacks import compute_payload
    rows = [
        {"kind": "rec", "a": 7.112, "b": 3.556, "l": 2.0, "N": 24, "er": "1", "sigma": "5.8e7"},
        {"kind": "cir", "r": 4.2, "l": 1.5, "N": 64, "er": "1", "sigma": "5.8e7"},
        {"kind": "cir", "r": 5.4, "l": 0.26, "N": 96, "er": "9.2", "sigma": "5.8e7"},
    ]
    form = {"rows": rows, "sym": True, "f_start": 28.0, "f_stop": 34.0, "f_n": 3,
            "nproc": 2, "use_gpu": False, "precision": "complex64"}
    progress = []
    payload, error = compute_payload(form, lambda d, t: progress.append((d, t)))
    assert error is None
    assert payload["section_indices"] == [0, 1, 2, 3, 4]
    assert progress and progress[-1] == (6, 6)  # energy sweep (3) + S-param sweep (3)


def test_render_plots_from_payload():
    import plotly.graph_objects as go

    from pwmma.gui.callbacks import compute_payload, render_energy, render_spars
    rows = [
        {"kind": "rec", "a": 7.112, "b": 3.556, "l": 2.0, "N": 24, "er": "1", "sigma": "5.8e7"},
        {"kind": "cir", "r": 4.2, "l": 1.5, "N": 64, "er": "1", "sigma": "5.8e7"},
        {"kind": "cir", "r": 5.4, "l": 0.26, "N": 96, "er": "9.2", "sigma": "5.8e7"},
    ]
    form = {"rows": rows, "sym": True, "f_start": 28.0, "f_stop": 34.0, "f_n": 3,
            "nproc": 2, "use_gpu": False, "precision": "complex64"}
    payload, _ = compute_payload(form, lambda d, t: None)
    assert isinstance(render_spars(payload), go.Figure)
    assert isinstance(render_energy(payload, section=2, kind="heatmap",
                                    threshold=0.04, db=True), go.Figure)


def test_result_payload_survives_diskcache_roundtrip(tmp_path):
    import diskcache
    import plotly.graph_objects as go

    from pwmma.gui.callbacks import compute_payload, render_energy, render_spars
    rows = [
        {"kind": "rec", "a": 7.112, "b": 3.556, "l": 2.0, "N": 24, "er": "1", "sigma": "5.8e7"},
        {"kind": "cir", "r": 4.2, "l": 1.5, "N": 64, "er": "1", "sigma": "5.8e7"},
        {"kind": "cir", "r": 5.4, "l": 0.26, "N": 96, "er": "9.2", "sigma": "5.8e7"},
    ]
    form = {"rows": rows, "sym": True, "f_start": 28.0, "f_stop": 34.0, "f_n": 3,
            "nproc": 2, "use_gpu": False, "precision": "complex64"}
    payload, err = compute_payload(form, lambda d, t: None)
    assert err is None
    # The background worker and the main process communicate ONLY through the
    # diskcache, so the payload must survive a pickle round-trip and stay usable.
    cache = diskcache.Cache(str(tmp_path / "c"))
    try:
        cache.set("tok", payload)
        got = cache.get("tok")
    finally:
        cache.close()
    assert got is not None
    assert got["section_indices"] == payload["section_indices"]
    sec_id = got["section_indices"][0]
    assert isinstance(render_spars(got), go.Figure)
    assert isinstance(render_energy(got, section=sec_id, kind="line",
                                    threshold=0.04, db=True), go.Figure)


def test_store_payload_detects_payload_too_large_for_cache(tmp_path):
    """diskcache culls any value bigger than its size_limit right after set (the
    value vanishes yet set() still returns truthy), which surfaced as a confusing
    'Run first'. store_payload must report that non-persistence."""
    import diskcache
    import numpy as np

    from pwmma.gui.callbacks import store_payload
    cache = diskcache.Cache(str(tmp_path / "c"), size_limit=2**20)  # 1 MB
    try:
        too_big = {"spars": {"s11": np.zeros(2**20, dtype=np.float64)}}  # ~8 MB
        assert store_payload(cache, "big", too_big) is False
        assert "big" not in cache
        small = {"spars": {"s11": np.zeros(8, dtype=np.float64)}}
        assert store_payload(cache, "small", small) is True
        assert cache.get("small") is not None
    finally:
        cache.close()


def test_too_large_message_tells_user_to_reduce_modes(tmp_path):
    import diskcache
    import numpy as np

    from pwmma.gui.callbacks import payload_too_large_message
    cache = diskcache.Cache(str(tmp_path / "c"), size_limit=2**20)
    try:
        payload = {"spars": {"s11": np.zeros((3, 800, 800), dtype=np.complex128)}}
        msg = payload_too_large_message(payload, cache)
    finally:
        cache.close()
    assert "N" in msg and "too large" in msg.lower()


def test_defaults_save_load_roundtrip(tmp_path, monkeypatch):
    from pwmma.gui import defaults
    monkeypatch.setattr(defaults, "_PATH", str(tmp_path / "d.json"))

    # built-in defaults when no file exists
    d0 = defaults.load_defaults()
    assert "rows" in d0 and d0["precision"] == "single"

    # saved values override the built-ins, missing keys fall back to built-in
    defaults.save_defaults({"f_n": 123, "precision": "double"})
    d1 = defaults.load_defaults()
    assert d1["f_n"] == 123
    assert d1["precision"] == "double"
    assert "rows" in d1


def test_tab_visibility_switches_views():
    from pwmma.gui.callbacks import tab_visibility
    sp, en, en_ctrl, sp_ctrl = tab_visibility("spars")
    assert sp["display"] == "block" and en["display"] == "none"
    assert en_ctrl["display"] == "none" and sp_ctrl["display"] == "flex"
    sp, en, en_ctrl, sp_ctrl = tab_visibility("energy")
    assert sp["display"] == "none" and en["display"] == "block"
    assert en_ctrl["display"] == "flex" and sp_ctrl["display"] == "none"


def test_assets_css_present_and_packaged():
    from pathlib import Path

    import pwmma.gui as gui
    css = Path(gui.__file__).parent / "assets" / "style.css"
    assert css.is_file()
    text = css.read_text(encoding="utf-8")
    # the design-system anchors the rest of the plan relies on
    for needle in [":root", ".titlebar", ".toolbar", ".statusbar", ".chain-row",
                   ".led-sweep", ".eda-tab", "--accent"]:
        assert needle in text, f"style.css missing {needle}"
    # the wheel must ship the assets dir (setuptools package-data)
    pyproject = Path(gui.__file__).parents[3] / "pyproject.toml"  # src layout: repo root
    assert '"pwmma.gui" = ["assets/*"]' in pyproject.read_text(encoding="utf-8")


def test_figures_use_shared_eda_theme():
    import numpy as np

    from pwmma.gui import figures

    fig = figures.empty_figure("x")
    assert fig.layout.plot_bgcolor == "#ffffff"

    spars = {"freqs": np.array([28e9, 29e9]),
             "s11": np.full((2, 1, 1), 0.5 + 0j), "s21": np.full((2, 1, 1), 0.5 + 0j)}
    fig2 = figures.sparam_figure(spars)
    assert fig2.layout.colorway[0] == "#1d5a9e"
    assert fig2.layout.xaxis.gridcolor == "#eef0f4"


def test_sparam_figure_default_is_mode_00():
    import numpy as np

    from pwmma.gui import figures
    spars = {"freqs": np.array([28e9, 29e9]),
             "s11": np.full((2, 1, 1), 0.5 + 0j), "s21": np.full((2, 1, 1), 0.5 + 0j)}
    fig = figures.sparam_figure(spars)
    lines = {t.name for t in fig.data if t.mode != "markers"}
    assert lines == {"S11[0,0]", "S21[0,0]"}


def test_sparam_figure_plots_cartesian_product_of_selected_modes():
    import numpy as np

    from pwmma.gui import figures
    nf = 3
    s11 = np.zeros((nf, 2, 2), complex)
    s21 = np.zeros((nf, 2, 2), complex)
    for i in range(2):
        for j in range(2):
            s11[:, i, j] = 0.1 * (i + 1) + 0.01 * (j + 1)
            s21[:, i, j] = 0.5 * (i + 1) + 0.02 * (j + 1)
    spars = {"freqs": np.linspace(28e9, 34e9, nf), "s11": s11, "s21": s21}

    fig = figures.sparam_figure(spars, out_modes=[0, 1], in_modes=[0])
    # {0,1} x {0} cartesian product, each pair -> an S11 and an S21 curve
    lines = {t.name for t in fig.data if t.mode != "markers"}
    assert lines == {"S11[0,0]", "S21[0,0]", "S11[1,0]", "S21[1,0]"}

    # the S21[1,0] curve carries |s21[:,1,0]| in dB
    s21_10 = next(t for t in fig.data if t.name == "S21[1,0]")
    assert np.allclose(np.asarray(s21_10.y), 20 * np.log10(abs(0.5 * 2 + 0.02)))


def _synthetic_section():
    """A 5-point, 2-mode section: mode 0 always propagating, mode 1 cut off
    below the third frequency point (negative net contribution while cut off)."""
    import numpy as np

    from pwmma.analysis import SectionEnergyCoupling

    freqs = np.linspace(28e9, 34e9, 5)
    modal_power = np.array([
        [0.9, -0.06],
        [0.9, -0.05],
        [0.9, 0.30],
        [0.9, 0.32],
        [0.9, 0.35],
    ])
    prop = np.array([
        [True, False],
        [True, False],
        [True, True],
        [True, True],
        [True, True],
    ])
    z = np.zeros((5, 2), dtype=complex)
    zf = np.zeros(5)
    return SectionEnergyCoupling(
        section_index=1, freqs=freqs, mode_ids=np.arange(2),
        modal_power=modal_power, propagating_mask=prop, evanescent_mask=~prop,
        forward_left=z, backward_left=z, forward_right=z, backward_right=z,
        reflection_power=zf, total_reflected_power=zf, transmission_power=zf,
        power_balance=np.ones(5),
    )


def test_energy_line_shows_cutoff_segments_dotted():
    import numpy as np

    from pwmma.gui import figures

    fig = figures.energy_line_figure(_synthetic_section(), mode_threshold=0.04, dB=False)
    by_name = {t.name: t for t in fig.data}

    # cutoff (evanescent) segment: dotted twin in the same color as the solid trace
    solid, dotted = by_name["1"], by_name["1 (evan.)"]
    assert dotted.line.dash == "dot"
    assert dotted.line.color == solid.line.color
    solid_y = np.asarray(solid.y, dtype=float)
    dotted_y = np.asarray(dotted.y, dtype=float)
    assert np.isnan(solid_y[:2]).all() and np.isfinite(solid_y[2:]).all()
    assert np.isfinite(dotted_y[:2]).all() and np.isnan(dotted_y[2:]).all()

    # mode 0 never cuts off: no dotted twin
    assert "0 (evan.)" not in by_name

    # total evanescent contribution gets its own summary trace
    assert "Σ evan." in by_name


def test_energy_heatmap_marks_cutoff_boundary_and_filters_modes():
    import numpy as np

    from pwmma.gui import figures

    sec = _synthetic_section()
    fig = figures.energy_heatmap_figure(sec)
    by_name = {t.name: t for t in fig.data if t.name}
    boundary = np.asarray(by_name["cutoff"].y, dtype=float)
    # mode 1 (position 1) is evanescent at the first two points: boundary at 0.5
    assert boundary[0] == 0.5 and boundary[1] == 0.5
    # everything propagates from the third point on: no boundary there
    assert np.isnan(boundary[2:]).all()

    # mode_mask drops filtered modes from the rows
    fig2 = figures.energy_heatmap_figure(sec, mode_mask=np.array([False, True]))
    assert np.asarray(fig2.data[0].z).shape[0] == 1


def test_result_figures_have_dynamic_height():
    """Result figures must not pin a pixel height, so the graph can fill its flex
    container; only the small left-panel structure preview stays fixed-size."""
    import numpy as np

    from pwmma.gui import figures

    spars = {"freqs": np.array([28e9, 29e9]),
             "s11": np.full((2, 1, 1), 0.5 + 0j), "s21": np.full((2, 1, 1), 0.5 + 0j)}
    dynamic = [
        figures.empty_figure("x"),
        figures.sparam_figure(spars),
        figures.energy_line_figure(_synthetic_section(), dB=False),
        figures.energy_heatmap_figure(_synthetic_section()),
    ]
    for fig in dynamic:
        assert fig.layout.height is None, "result figures must not pin a height"
        assert fig.layout.autosize is True

    preview = figures.structure_preview_figure(
        [{"kind": "rec", "a": 7.0, "b": 3.0, "l": 2.0}], False)
    assert preview.layout.height == 216


def test_result_graphs_are_responsive_and_flex():
    from pwmma.gui.layout import build_layout
    root = build_layout()
    found = {}

    def walk(c):
        cid = getattr(c, "id", None)
        if cid in ("sparam-graph", "energy-graph"):
            found[cid] = c
        children = getattr(c, "children", None)
        if isinstance(children, (list, tuple)):
            for child in children:
                walk(child)
        elif children is not None:
            walk(children)

    walk(root)
    for cid in ("sparam-graph", "energy-graph"):
        g = found[cid]
        assert getattr(g, "responsive", None) is True, f"{cid} must be responsive"
        assert "result-graph" in (getattr(g, "className", "") or ""), \
            f"{cid} must use the result-graph class"


def test_css_result_graph_has_flex_and_min_height():
    from pathlib import Path

    import pwmma.gui as gui
    text = (Path(gui.__file__).parent / "assets" / "style.css").read_text(encoding="utf-8")
    assert ".result-graph" in text, "style.css missing .result-graph rule"
    idx = text.index(".result-graph")
    rule = text[idx:idx + 200]
    assert "flex" in rule and "min-height" in rule


def test_mode_filter_mask_parses_te_tm_m_n():
    from pwmma.gui.callbacks import mode_filter_mask

    labels = ["TE1,0", "TM1,1", "TE1,1C", "TM0,1S", "7"]
    # no active filter: everything passes, even unparseable labels
    assert mode_filter_mask(labels).tolist() == [True] * 5
    assert mode_filter_mask(labels, mode_type="TE").tolist() == \
        [True, False, True, False, False]
    assert mode_filter_mask(labels, m=1).tolist() == [True, True, True, False, False]
    assert mode_filter_mask(labels, mode_type="TM", n=1).tolist() == \
        [False, True, False, True, False]


def test_band_slice_restricts_frequency_range():

    from pwmma.gui.callbacks import band_slice

    sec = _synthetic_section()  # 5 points, 28..34 GHz
    sub = band_slice(sec, 30.5, None)
    assert (sub.freqs >= 30.5e9).all()
    assert sub.modal_power.shape == (len(sub.freqs), 2)
    # dominant-mode ranking now only sees the selected band
    assert len(sub.freqs) == 3

    assert band_slice(sec, None, None) is sec
    assert band_slice(sec, 40.0, 50.0) is None  # outside the sweep


def test_sweep_progress_reports_current_frequency():
    from pwmma.gui.callbacks import sweep_progress

    text, value, vmax, led, info, bar = sweep_progress(38, 122, 28.0, 34.0, 61)
    assert (value, vmax) == ("38", "122")
    assert led == "led led-sweep"
    assert text == "sweeping"                  # short fixed word (cell 1)
    assert "31.700 GHz" in info                # dynamic detail in cell 3
    assert bar == "eda-progress"

    # the S-parameter sweep (second half) wraps back to the sweep start
    *_, info2, _bar = sweep_progress(62, 122, 28.0, 34.0, 61)
    assert "28.000 GHz" in info2


def test_sweep_progress_tolerates_bad_inputs():
    from pwmma.gui.callbacks import sweep_progress

    text, value, vmax, led, info, bar = sweep_progress(1, 2, None, None, None)
    assert text == "sweeping"
    assert info == "1/2"                       # falls back to the bare count
    assert led == "led led-sweep"

    # degenerate sweep sizes must not raise (modulo/slope guards)
    *_, info1, _b1 = sweep_progress(1, 2, 28.0, 34.0, 1)
    assert "28.000 GHz" in info1
    *_, info0, _b0 = sweep_progress(1, 2, 28.0, 34.0, 0)
    assert info0 == "1/2"


def test_compute_selection_gates_which_sweeps_run():
    from pwmma.gui.callbacks import compute_selection

    assert compute_selection("both") == (True, True)
    assert compute_selection("spars") == (True, False)
    assert compute_selection("energy") == (False, True)
    # missing / unknown values fall back to computing both (backward compatible)
    assert compute_selection(None) == (True, True)
    assert compute_selection("nonsense") == (True, True)


def test_result_tab_for_follows_single_selection():
    from pwmma.gui.callbacks import result_tab_for

    assert result_tab_for("spars") == "spars"
    assert result_tab_for("energy") == "energy"
    # "both" (and unknown) leave the user's current tab untouched
    assert result_tab_for("both") is None
    assert result_tab_for(None) is None


def _small_chain_form(compute):
    rows = [
        {"kind": "rec", "a": 7.112, "b": 3.556, "l": 2.0, "N": 12, "er": "1", "sigma": "5.8e7"},
        {"kind": "cir", "r": 4.2, "l": 1.5, "N": 20, "er": "1", "sigma": "5.8e7"},
        {"kind": "cir", "r": 5.4, "l": 0.26, "N": 24, "er": "9.2", "sigma": "5.8e7"},
    ]
    return {"rows": rows, "sym": True, "f_start": 28.0, "f_stop": 34.0, "f_n": 3,
            "nproc": 2, "use_gpu": False, "precision": "complex64",
            "compute": compute}


def test_compute_payload_spars_only_skips_energy():
    from pwmma.gui.callbacks import compute_payload

    progress = []
    payload, error = compute_payload(_small_chain_form("spars"),
                                     lambda d, t: progress.append((d, t)))
    assert error is None
    assert payload["spars"] is not None
    assert payload["result"] is None
    assert payload["section_indices"] == []
    assert payload["compute"] == "spars"
    assert progress[-1] == (3, 3)  # a single sweep, not 2 * n


def test_gui_first_mode_preserves_uniform_response_and_energy_modes():
    import numpy as np

    from pwmma.gui.callbacks import compute_payload

    form = _small_chain_form("both")
    form.update(precision="double", junction_sigma="4.5e6")
    full, error = compute_payload(form, lambda d, t: None)
    assert error is None
    form["excitation_mode"] = 0
    first, error = compute_payload(form, lambda d, t: None)
    assert error is None
    assert first["n_in"] == 1 and first["n_out"] == full["n_out"] == 12
    for key in ("s11", "s12", "s21", "s22"):
        np.testing.assert_allclose(first["spars"][key], full["spars"][key][..., :1], atol=1e-11)
    np.testing.assert_array_equal(first["result"].sections[2].modal_power,
                                  full["result"].sections[2].modal_power)


def test_gui_port_setting_roundtrip_and_mode_controls(monkeypatch, tmp_path):
    from pwmma.gui import defaults
    from pwmma.gui.app import create_app

    monkeypatch.setattr(defaults, "_PATH", tmp_path / "settings.json")
    app = create_app()
    assert app.layout()["excitation-mode"].value == "all"
    save = app.callback_map["save-tick.data"]
    values = {"chain-store": _small_chain_form("spars")["rows"], "excitation-mode": 0}
    save["callback"].__wrapped__(1, *(values.get(s["id"]) for s in save["state"]))
    assert defaults.load_defaults()["excitation_mode"] == 0
    assert app.layout()["excitation-mode"].value == 0
    options = next(v for k, v in app.callback_map.items() if "spars-in-modes.options" in k)
    out, inc, disable_out, disable_in, selection = options["callback"].__wrapped__(
        {"sweep": "uniform", "n_in": 1, "n_out": 12})
    assert len(out) == 12 and len(inc) == 1
    assert disable_in and not disable_out and selection == [0]


def test_gui_junction_loss_changes_spars_only(tmp_path):
    import numpy as np

    from pwmma.gui.callbacks import compute_payload

    form = _small_chain_form("both")
    form.update(cache_dir=str(tmp_path), surface_cache_mode="readwrite")
    pec, error = compute_payload(form, lambda d, t: None)
    assert error is None
    assert not list(tmp_path.rglob("*.npy"))
    form["junction_sigma"] = "4.5e6"
    lossy, error = compute_payload(form, lambda d, t: None)
    assert error is None
    assert len(list(tmp_path.rglob("*.npy"))) == 2
    assert not np.allclose(pec["spars"]["s11"], lossy["spars"]["s11"])
    np.testing.assert_array_equal(pec["result"].sections[2].modal_power,
                                  lossy["result"].sections[2].modal_power)


def test_gui_pec_matches_infinite_conductivity_and_preserves_power():
    import numpy as np

    from pwmma.gui.callbacks import compute_payload

    form = _small_chain_form("spars")
    form.update(precision="double", junction_sigma="PEC")
    for row in form["rows"]:
        row["sigma"] = ""
    pec, error = compute_payload(form, lambda d, t: None)
    assert error is None
    s = pec["spars"]
    power = abs(s["s11"][:, 0, 0])**2 + abs(s["s21"][:, 0, 0])**2
    np.testing.assert_allclose(power, 1, atol=1e-12, rtol=0)

    form["junction_sigma"] = ""
    for row in form["rows"]:
        row["sigma"] = "inf"
    reference, error = compute_payload(form, lambda d, t: None)
    assert error is None
    for key in ("s11", "s12", "s21", "s22"):
        np.testing.assert_array_equal(s[key], reference["spars"][key])

    form["rows"][0]["sigma"] = "9e9"
    finite, error = compute_payload(form, lambda d, t: None)
    assert error is None
    t = finite["spars"]
    assert np.all(abs(t["s11"][:, 0, 0])**2 + abs(t["s21"][:, 0, 0])**2 < 1)


def test_compute_payload_both_for_two_misaligned_guides():
    from pwmma.gui.callbacks import compute_payload

    guide = {"kind": "cir", "r": 4.2, "l": 5.0, "N": 24, "er": "1", "sigma": "inf"}
    form = _small_chain_form("both")
    form.update(rows=[guide, dict(guide, x0=0.5, y0=1.0)], sym=False, f_start=25, f_stop=27)
    payload, error = compute_payload(form, lambda d, t: None)
    assert error is None
    assert payload["compute"] == "both"
    assert payload["section_indices"] == [0, 1]
    assert payload["spars"]["s11"].shape == (3, 24, 24)
    assert payload["result"].max_power_balance_error() < 1e-5


def test_compute_payload_energy_only_skips_spars():
    from pwmma.gui.callbacks import compute_payload

    progress = []
    payload, error = compute_payload(_small_chain_form("energy"),
                                     lambda d, t: progress.append((d, t)))
    assert error is None
    assert payload["spars"] is None
    assert payload["result"] is not None
    assert payload["section_indices"]  # non-empty
    assert payload["compute"] == "energy"
    assert progress[-1] == (3, 3)


def test_render_placeholder_when_result_type_not_computed():
    from pwmma.gui.callbacks import render_energy, render_spars

    spars_fig = render_spars({"spars": None})
    energy_fig = render_energy({"result": None}, section=None,
                               kind="line", threshold=0.04, db=True)
    assert "not computed" in spars_fig.layout.annotations[0].text.lower()
    assert "not computed" in energy_fig.layout.annotations[0].text.lower()


def test_format_prune_summary_reports_counts():
    from pwmma.gui.callbacks import format_prune_summary

    msg = format_prune_summary(
        {"removed": ["a", "b"], "temp_removed": ["t"], "kept": 3, "freed_bytes": 2_500_000})
    assert msg.startswith("pruned 2 file")
    assert "2.5 MB" in msg
    assert "kept 3" in msg
    assert "cleaned 1" in msg

    empty = format_prune_summary(
        {"removed": [], "temp_removed": [], "kept": 0, "freed_bytes": 0})
    assert empty.startswith("pruned 0 file")
    assert "cleaned" not in empty  # no temp note when nothing stray


def test_gui_prune_cache_smoke(tmp_path):
    from pwmma.gui.callbacks import prune_cache

    summary = prune_cache(str(tmp_path))  # empty dir -> no-op
    assert summary["removed"] == [] and summary["kept"] == 0


def test_browser_opens_only_in_initial_process(monkeypatch):
    # Under --debug, Werkzeug re-executes the entry point in a reload child
    # (WERKZEUG_RUN_MAIN=true). The browser must open only in the initial
    # process, or every hot reload spawns a new tab.
    from pwmma.gui.app import _should_open_browser

    monkeypatch.delenv("WERKZEUG_RUN_MAIN", raising=False)
    assert _should_open_browser(no_browser=False) is True
    assert _should_open_browser(no_browser=True) is False

    monkeypatch.setenv("WERKZEUG_RUN_MAIN", "true")  # reloader child
    assert _should_open_browser(no_browser=False) is False


# ---- adaptive sweep line -------------------------------------------------------

_ADAPTIVE_ROWS = [
    {"kind": "rec", "a": 7.112, "b": 3.556, "l": 2.0, "N": 10, "er": "1", "sigma": "5.8e7"},
    {"kind": "cir", "r": 4.2, "l": 1.5, "N": 24, "er": "1", "sigma": "5.8e7"},
]


def _adaptive_form(compute):
    return {"rows": _ADAPTIVE_ROWS, "sym": True, "f_start": 28.0, "f_stop": 34.0,
            "f_n": 3, "nproc": 2, "use_gpu": False, "precision": "complex64",
            "compute": compute, "sweep": "adaptive"}


def test_compute_payload_adaptive_spars_only():
    from pwmma.gui.callbacks import compute_payload, render_spars
    payload, err = compute_payload(_adaptive_form("spars"), lambda d, t: None)
    assert err is None
    assert payload["spars"] is None
    mp = payload["spars_model"]
    assert mp["n_solves"] == len(mp["s11"]["F"]) > 0
    assert payload["sweep"] == "adaptive"
    assert payload["n_in"] == payload["n_out"] == 1
    import plotly.graph_objects as go
    assert isinstance(render_spars(payload), go.Figure)


def test_gui_adaptive_uses_first_mode_basis(monkeypatch):
    from pwmma.gui import adapter
    from pwmma.gui.callbacks import compute_payload

    original = adapter.run_adaptive_spars

    def check(solver, freqs, **kwargs):
        assert solver._basis.wgs[0].N < solver.chain.wgs[0].N
        return original(solver, freqs, **kwargs)

    monkeypatch.setattr(adapter, "run_adaptive_spars", check)
    form = dict(_adaptive_form("spars"), excitation_mode=0)
    payload, error = compute_payload(form, lambda d, t: None)
    assert error is None
    assert payload["spars_model"]["n_solves"] >= form["f_n"]


def test_compute_payload_adaptive_energy_only_runs_on_afs_grid():
    import numpy as np

    from pwmma.gui.callbacks import compute_payload
    payload, err = compute_payload(_adaptive_form("energy"), lambda d, t: None)
    assert err is None
    # energy-only + AFS is valid (the uniform grid is the base): the AFS
    # loop runs as the sampler, energy uses its final grid, and the
    # S-parameter model — an unrequested byproduct — is dropped
    assert payload["compute"] == "energy"
    assert payload["spars_model"] is None
    assert payload["result"] is not None
    assert payload["afs_confident"] is True
    sec = payload["result"].get_section(1)
    grid = np.linspace(28e9, 34e9, 3)            # f_n=3 -> the AFS seed grid
    assert np.isin(grid, sec.freqs).all()
    assert np.all(np.diff(sec.freqs) > 0)        # sorted AFS grid


def test_progress_helpers_six_fields():
    from pwmma.gui.callbacks import adaptive_progress, sweep_progress
    text, val, vmax, led, info, bar = sweep_progress(3, 6, 28.0, 34.0, 3)
    assert text == "sweeping"                    # short fixed word (cell 1)
    assert (val, vmax) == ("3", "6")
    assert "GHz" in info and "3/6" in info       # dynamic detail moved to cell 3
    assert bar == "eda-progress"
    text, val, vmax, led, info, bar = adaptive_progress(7, 703.2e9)
    assert text == "solving"
    assert "7" in info and "703.2" in info
    assert bar.endswith("dim")                   # greyed bar while total unknown


def test_defaults_sweep_key():
    from pwmma.gui.defaults import BUILTIN_DEFAULTS
    assert BUILTIN_DEFAULTS.get("sweep") == "uniform"


def test_sweep_mode_value_maps_checklist_to_string():
    from pwmma.gui.callbacks import sweep_mode_value
    assert sweep_mode_value(["adaptive"]) == "adaptive"
    assert sweep_mode_value([]) == "uniform"
    assert sweep_mode_value(None) == "uniform"


def test_compute_payload_adaptive_builds_energy_model_and_renders_dense():
    import numpy as np
    import plotly.graph_objects as go

    from pwmma.gui.callbacks import compute_payload, render_energy

    payload, err = compute_payload(_adaptive_form("both"), lambda d, t: None)
    assert err is None
    em = payload["energy_model"]
    assert em is not None
    assert set(em) == set(payload["section_indices"])
    sec_idx = payload["section_indices"][0]
    m = em[sec_idx]
    assert m["freqs"].shape == (2001,)
    assert m["modal_power"].shape == (2001, m["mode_ids"].size)
    assert m["mode_ids"].size > 0                  # dominant modes got curves

    fig = render_energy(payload, section=sec_idx, kind="line",
                        threshold=0.04, db=True)
    assert isinstance(fig, go.Figure)
    assert any(len(np.asarray(t.x)) == 2001 for t in fig.data)      # dense curve
    assert any(t.mode == "markers" for t in fig.data)               # sample dots

    # band filter slices the dense grid too
    fig_band = render_energy(payload, section=sec_idx, kind="line",
                             threshold=0.04, db=True, f_lo=29.0, f_hi=31.0)
    dense_lens = [len(np.asarray(t.x)) for t in fig_band.data
                  if t.mode != "markers"]
    assert all(length < 2001 for length in dense_lens)


def test_compute_payload_uniform_has_no_energy_model():
    from pwmma.gui.callbacks import compute_payload
    payload, err = compute_payload(_small_chain_form("energy"), lambda d, t: None)
    assert err is None
    assert payload["energy_model"] is None


def test_compute_payload_points_seed_the_afs_loop():
    import numpy as np

    from pwmma.gui.callbacks import compute_payload

    # the uniform grid (points) IS the AFS seed: every grid frequency is
    # solved, and the loop only adds refinement samples on top of it
    form = dict(_adaptive_form("spars"), f_n=17)
    payload, err = compute_payload(form, lambda d, t: None)
    assert err is None
    mp = payload["spars_model"]
    assert mp["n_solves"] >= 17
    grid = np.linspace(28.0, 34.0, 17) * 1e9
    assert np.isin(grid, mp["s11"]["F"]).all()

    # points < 3 (ends + center) is rejected in BOTH modes
    bad, err_bad = compute_payload(dict(_adaptive_form("spars"), f_n=2),
                                   lambda d, t: None)
    assert bad is None and "point count" in err_bad
