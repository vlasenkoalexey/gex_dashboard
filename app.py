"""
GEX Dashboard — Gamma Exposure visualizer with multiple data providers.
Run: python app.py
Then open http://localhost:8051
"""

import json
import logging
from datetime import datetime, date

import nest_asyncio
nest_asyncio.apply()

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html, ctx, dash_table
from dash.exceptions import PreventUpdate

from ib_data import (SYMBOL_CONFIG, IBClient, compute_key_levels,
                     fetch_gex as fetch_gex_data, get_expirations,
                     cache_clear, PROVIDER_INFO, provider_ready,
                     symbol_supported, unsupported_reason, TRADIER_TOKEN)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global IB client (one connection, reused across requests)
# ---------------------------------------------------------------------------
ib = IBClient(host="127.0.0.1", port=7496, client_id=10)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY, dbc.icons.BOOTSTRAP],
    title="GEX Dashboard",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
    suppress_callback_exceptions=True,
)
server = app.server

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
C = {
    "bg":        "#0d1117",
    "surface":   "#161b22",
    "border":    "#30363d",
    "text":      "#e6edf3",
    "muted":     "#8b949e",
    "green":     "#3fb950",
    "red":       "#f85149",
    "blue":      "#58a6ff",
    "yellow":    "#d29922",
    "purple":    "#bc8cff",
    "card_bg":   "#1c2128",
}

CARD_STYLE = {
    "backgroundColor": C["card_bg"],
    "border": f"1px solid {C['border']}",
    "borderRadius": "8px",
    "padding": "16px",
    "height": "100%",
}

# ---------------------------------------------------------------------------
# Toggle button config
# ---------------------------------------------------------------------------
LAYER_BUTTONS = {
    "btn-net-gex":    {"layer": "net_gex",    "label": "Net GEX",    "on_color": "#22B5FF", "text_color": "white"},
    "btn-ag":         {"layer": "ag",         "label": "AG",         "on_color": "#915BF8", "text_color": "white"},
    "btn-call-oi":    {"layer": "call_oi",    "label": "Call OI",    "on_color": "#02D432", "text_color": "white"},
    "btn-put-oi":     {"layer": "put_oi",     "label": "Put OI",     "on_color": "#F32D35", "text_color": "white"},
    "btn-call-vol":   {"layer": "call_vol",   "label": "Call Vol",   "on_color": "#003CFE", "text_color": "white"},
    "btn-put-vol":    {"layer": "put_vol",    "label": "Put Vol",    "on_color": "#E55F04", "text_color": "white"},
    "btn-power-zone": {"layer": "power_zone", "label": "Power Zone", "on_color": "#E8CA01", "text_color": "black"},
}

_BTN_BASE = {
    "border": "none", "padding": "6px 16px", "margin": "4px",
    "borderRadius": "4px", "cursor": "pointer",
    "fontWeight": "bold", "fontSize": "13px",
}

_btn_ids = list(LAYER_BUTTONS.keys())

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def stat_card(title: str, card_id: str, color: str = C["blue"]) -> dbc.Col:
    return dbc.Col(
        html.Div(
            [
                html.P(title, style={"color": C["muted"], "fontSize": "12px",
                                     "marginBottom": "4px", "textTransform": "uppercase",
                                     "letterSpacing": "0.05em"}),
                html.H3("—", id=card_id, style={"color": color, "margin": 0,
                                                  "fontWeight": "700", "fontSize": "1.5rem"}),
            ],
            style=CARD_STYLE,
        ),
        xs=6, md=3, className="mb-3",
    )


def labeled_dropdown(label: str, **kwargs) -> html.Div:
    return html.Div(
        [
            html.Label(label, style={"color": C["muted"], "fontSize": "11px",
                                      "textTransform": "uppercase", "letterSpacing": "0.05em",
                                      "marginBottom": "4px", "display": "block"}),
            dcc.Dropdown(
                style={
                    "backgroundColor": C["surface"],
                    "color": C["text"],
                    "border": f"1px solid {C['border']}",
                    "borderRadius": "6px",
                },
                className="dark-dropdown",
                # remember the last choice across reloads
                persistence=True,
                persistence_type="local",
                **kwargs,
            ),
        ],
        style={"minWidth": "140px"},
    )


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Strike board (per-strike options table)
# ---------------------------------------------------------------------------
BOARD_COLUMNS = [
    {"name": "Strike",         "id": "strike"},
    {"name": "Net GEX",        "id": "net_gex"},
    {"name": "Abs GEX",        "id": "abs_gex"},
    {"name": "Notional Delta", "id": "notional_delta"},
    {"name": "Total OI",       "id": "total_oi"},
    {"name": "Call OI",        "id": "call_oi"},
    {"name": "Put OI",         "id": "put_oi"},
    {"name": "Total Vol",      "id": "total_vol"},
    {"name": "cVol",           "id": "cvol"},
    {"name": "pVol",           "id": "pvol"},
    {"name": "%",              "id": "pct"},
]

# Columns whose per-column maximum gets highlighted
BOARD_MAX_COLS = ["net_gex", "abs_gex", "notional_delta", "total_oi",
                  "call_oi", "put_oi", "total_vol", "cvol", "pvol"]

_HL = "#647865"          # key-level / column-max highlight
_BOARD_BG = "#1e1e1e"
_BOARD_BORDER = "#3a3a3e"

BOARD_STYLE_TABLE = {
    "overflowX": "auto", "overflowY": "auto", "maxHeight": "850px",
    "borderRadius": "12px", "border": "1px solid " + _BOARD_BORDER,
    "backgroundColor": _BOARD_BG,
}
BOARD_STYLE_CELL = {
    "backgroundColor": _BOARD_BG, "color": "#e0e0e0", "border": "none",
    "borderBottom": "1px solid " + _BOARD_BORDER,
    "borderRight": "1px solid " + _BOARD_BORDER,
    "textAlign": "right", "padding": "10px 12px", "fontSize": "13px",
    "fontFamily": '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
    "minWidth": "80px", "whiteSpace": "normal",
}
BOARD_STYLE_HEADER = {
    "backgroundColor": _BOARD_BG, "color": "#aaa", "fontWeight": "600",
    "border": "none", "borderBottom": "2px solid #4a4a4e",
    "borderRight": "1px solid #4a4a4e", "textAlign": "right",
    "padding": "12px 12px", "fontSize": "13px", "letterSpacing": "0.5px",
    "textTransform": "uppercase", "position": "sticky", "top": "0", "zIndex": "10",
}
BOARD_STYLE_CELL_COND = [
    {"if": {"column_id": "strike"}, "textAlign": "left", "paddingLeft": "16px",
     "fontWeight": "600", "color": "white", "borderRight": "1px solid #5a5a5e",
     "position": "sticky", "left": "0", "zIndex": "5", "backgroundColor": _BOARD_BG},
    {"if": {"state": "hover"}, "backgroundColor": "rgba(30, 30, 30, 0.9)"},
]


def _board_style_data_conditional() -> list:
    """Row/cell colouring: key-level rows, per-column maxima, spot row, sign colours."""
    rules = [{"if": {"filter_query": "{row_highlight} = dark"},
              "backgroundColor": _HL, "color": "white"}]
    # per-column maximum (only when the row is not already a key-level row)
    rules += [
        {"if": {"column_id": c, "filter_query": '{sm_%s} = "yes"' % c},
         "backgroundColor": _HL, "color": "white"}
        for c in BOARD_MAX_COLS
    ]
    # strike nearest spot
    rules.append({"if": {"filter_query": '{is_spot} = true && {row_highlight} = ""'},
                  "backgroundColor": "rgba(255, 165, 0, 0.15)", "fontWeight": "bold"})
    # signed / side colouring
    rules += [
        {"if": {"column_id": "net_gex", "filter_query": '{net_gex_raw} >= 0 && {row_highlight} = ""'}, "color": "#22b5ff"},
        {"if": {"column_id": "net_gex", "filter_query": '{net_gex_raw} < 0 && {row_highlight} = ""'},  "color": "#f32d35"},
        {"if": {"column_id": "abs_gex",        "filter_query": '{row_highlight} = ""'}, "color": "#7ec8ff"},
        {"if": {"column_id": "notional_delta", "filter_query": '{row_highlight} = ""'}, "color": "#c9a0dc"},
        {"if": {"column_id": "total_oi",       "filter_query": '{row_highlight} = ""'}, "color": "#e0e0e0", "fontWeight": "600"},
        {"if": {"column_id": "call_oi",        "filter_query": '{row_highlight} = ""'}, "color": "#7ec8ff"},
        {"if": {"column_id": "put_oi",         "filter_query": '{row_highlight} = ""'}, "color": "#ff7a7a"},
        {"if": {"column_id": "cvol",           "filter_query": '{row_highlight} = ""'}, "color": "#22b5ff"},
        {"if": {"column_id": "pvol",           "filter_query": '{row_highlight} = ""'}, "color": "#f32d35"},
        {"if": {"column_id": "total_vol",      "filter_query": '{row_highlight} = ""'}, "color": "#e0e0e0", "fontWeight": "600"},
        {"if": {"column_id": "pct", "filter_query": '{pct_raw} >= 0 && {row_highlight} = ""'}, "color": "#22b5ff", "fontWeight": "600"},
        {"if": {"column_id": "pct", "filter_query": '{pct_raw} < 0 && {row_highlight} = ""'},  "color": "#f32d35", "fontWeight": "600"},
        {"if": {"state": "active"}, "backgroundColor": "rgba(74, 158, 255, 0.2)"},
    ]
    return rules


def _provider_options() -> list:
    """Provider list, disabling any whose credentials are absent."""
    opts = []
    for key, info in PROVIDER_INFO.items():
        ready = provider_ready(key)
        label = info["label"] if ready else f"{info['label']} — set {info['needs']}"
        opts.append({"label": label, "value": key, "disabled": not ready})
    return opts


def _symbol_options(provider: str) -> list:
    """Symbol list for a provider, disabling pairs that cannot produce GEX."""
    opts = []
    for sym in SYMBOL_CONFIG:
        ok = symbol_supported(sym, provider)
        label = sym if ok else f"{sym} — no OI on {PROVIDER_INFO[provider]['label']}"
        opts.append({"label": label, "value": sym, "disabled": not ok})
    return opts


app.layout = dbc.Container(
    fluid=True,
    style={"backgroundColor": C["bg"], "minHeight": "100vh", "padding": "0"},
    children=[
        # ── Header ────────────────────────────────────────────────────────
        html.Div(
            dbc.Row(
                [
                    dbc.Col(
                        html.H4(
                            [html.I(className="bi bi-bar-chart-fill me-2"),
                             "GEX Dashboard"],
                            style={"color": C["text"], "margin": 0, "fontWeight": "700"},
                        ),
                        width="auto",
                        className="d-flex align-items-center",
                    ),
                    dbc.Col(width=True),  # spacer
                    # Controls
                    dbc.Col(
                        labeled_dropdown(
                            "Provider",
                            id="dd-provider",
                            options=_provider_options(),
                            value="yahoo",
                            clearable=False,
                        ),
                        width="auto",
                    ),
                    dbc.Col(
                        labeled_dropdown(
                            "Symbol",
                            id="dd-symbol",
                            options=_symbol_options("yahoo"),
                            value="SPY",
                            clearable=False,
                        ),
                        width="auto",
                    ),
                    dbc.Col(
                        labeled_dropdown(
                            "Strike range",
                            id="dd-strikes",
                            options=[
                                {"label": "±5%",  "value": 0.05},
                                {"label": "±10%", "value": 0.10},
                                {"label": "±15%", "value": 0.15},
                                {"label": "±20%", "value": 0.20},
                            ],
                            value=0.10,
                            clearable=False,
                        ),
                        width="auto",
                    ),
                ],
                align="end",
                className="g-3",
            ),
            style={
                "backgroundColor": C["surface"],
                "borderBottom": f"1px solid {C['border']}",
                "padding": "12px 24px",
            },
        ),

        # ── Expiry selection bar ──────────────────────────────────────────
        html.Div(
            dbc.Row(
                [
                    # Preset buttons
                    dbc.Col(
                        html.Div(
                            [
                                html.Label("Expiry presets", style={
                                    "color": C["muted"], "fontSize": "11px",
                                    "textTransform": "uppercase", "letterSpacing": "0.05em",
                                    "marginBottom": "6px", "display": "block"}),
                                html.Div([
                                    html.Button("0DTE", id="btn-preset-0dte", n_clicks=0, className="preset-btn"),
                                    html.Button("Week", id="btn-preset-week", n_clicks=0, className="preset-btn active"),
                                    html.Button("Monthly", id="btn-preset-monthly", n_clicks=0, className="preset-btn"),
                                    html.Button("All", id="btn-preset-all", n_clicks=0, className="preset-btn"),
                                ], style={"display": "flex", "gap": "4px"}),
                            ],
                        ),
                        width="auto",
                        className="d-flex align-items-end",
                    ),
                    # Multi-select expiry checklist
                    dbc.Col(
                        html.Div(
                            [
                                html.Label("Expiry dates", style={
                                    "color": C["muted"], "fontSize": "11px",
                                    "textTransform": "uppercase", "letterSpacing": "0.05em",
                                    "marginBottom": "6px", "display": "block"}),
                                html.Div(
                                    dcc.Checklist(
                                        id="cl-expiry-dates",
                                        options=[],
                                        value=[],
                                        inline=True,
                                        persistence=True,
                                        persistence_type="local",
                                        labelStyle={
                                            "display": "inline-flex", "alignItems": "center",
                                            "marginRight": "8px", "marginBottom": "2px",
                                            "color": C["text"], "fontSize": "13px",
                                            "cursor": "pointer",
                                        },
                                        inputStyle={"marginRight": "4px", "cursor": "pointer"},
                                    ),
                                    id="expiry-dates-container",
                                    style={
                                        "maxHeight": "60px", "overflowY": "auto",
                                        "padding": "4px 8px",
                                        "backgroundColor": C["surface"],
                                        "border": f"1px solid {C['border']}",
                                        "borderRadius": "6px",
                                    },
                                ),
                            ],
                        ),
                        width=True,
                    ),
                ],
                align="end",
                className="g-3",
            ),
            style={
                "backgroundColor": C["bg"],
                "borderBottom": f"1px solid {C['border']}",
                "padding": "8px 24px",
            },
        ),

        # ── Body ──────────────────────────────────────────────────────────
        dbc.Container(
            fluid=True,
            style={"padding": "20px 24px"},
            children=[
                # Alert area
                html.Div(id="alert-area", className="mb-3"),

                # Stat cards
                dbc.Row(
                    [
                        stat_card("Total Net GEX ($B)",  "stat-total-gex",  C["blue"]),
                        stat_card("Gamma Flip",           "stat-gamma-flip", C["yellow"]),
                        stat_card("Call Wall",            "stat-call-wall",  C["green"]),
                        stat_card("Put Wall",             "stat-put-wall",   C["red"]),
                    ],
                    className="mb-2",
                ),

                # Toggle buttons bar
                html.Div(
                    [
                        html.Div(
                            [html.Button(
                                info["label"], id=btn_id,
                                n_clicks=1 if btn_id == "btn-net-gex" else 0,
                            ) for btn_id, info in LAYER_BUTTONS.items()],
                            style={"display": "inline-block"},
                        ),
                        html.Button(
                            "\u21bb Refresh", id="btn-refresh", n_clicks=0,
                            title="Re-fetch the chain, bypassing the cache",
                            style={**_BTN_BASE, "backgroundColor": "#444",
                                   "color": "white", "marginLeft": "16px"},
                        ),
                        html.Div(
                            [
                                html.Label("Range: ", style={"color": C["muted"],
                                           "fontSize": "12px", "marginRight": "4px"}),
                                dcc.Slider(
                                    id="strike-range-slider",
                                    min=2, max=15, step=1, value=5,
                                    persistence=True,
                                    persistence_type="local",
                                    marks={i: f"±{i}%" for i in [2, 5, 8, 10, 15]},
                                    tooltip={"placement": "bottom"},
                                ),
                            ],
                            style={"display": "inline-block", "width": "280px",
                                   "verticalAlign": "middle", "marginLeft": "20px"},
                        ),
                    ],
                    style={"textAlign": "center", "marginTop": "4px", "marginBottom": "8px"},
                ),

                # Main GEX profile chart
                html.Div(
                    dcc.Loading(
                        [
                            dcc.Graph(
                                id="chart-gex-profile",
                                config={"scrollZoom": True},
                                style={"height": "72vh"},
                            ),
                            # fetch_gex writes here, so the spinner covers the
                            # data fetch itself and not just the redraw. Without
                            # it the chart is idle during the slow part and the
                            # app looks frozen.
                            html.Div(id="fetch-status", style={"display": "none"}),
                        ],
                        type="circle",
                        color=C["blue"],
                        # dim the stale chart and spin on top of it
                        overlay_style={"visibility": "visible", "opacity": 0.25,
                                       "filter": "blur(1px)"},
                        delay_show=120,     # no flicker on instant cache hits
                        delay_hide=120,
                    ),
                    style={**CARD_STYLE, "padding": "8px"},
                    className="mb-3",
                ),

                # Strike board -- per-strike options table
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span("Strike Board",
                                          style={"color": C["text"], "fontSize": "14px",
                                                 "fontWeight": "600", "marginRight": "12px"}),
                                html.Span(id="board-info",
                                          style={"color": C["muted"], "fontSize": "12px"}),
                            ],
                            style={"padding": "4px 6px 10px 6px"},
                        ),
                        dcc.Loading(
                            dash_table.DataTable(
                                id="strike-board",
                                columns=BOARD_COLUMNS,
                                data=[],
                                cell_selectable=False,
                                row_selectable=False,
                                page_action="none",
                                sort_action="native",
                                sort_mode="multi",
                                style_table=BOARD_STYLE_TABLE,
                                style_cell=BOARD_STYLE_CELL,
                                style_header=BOARD_STYLE_HEADER,
                                style_cell_conditional=BOARD_STYLE_CELL_COND,
                                style_data_conditional=_board_style_data_conditional(),
                            ),
                            type="circle",
                            color=C["blue"],
                            overlay_style={"visibility": "visible", "opacity": 0.3},
                            delay_show=120,
                            delay_hide=120,
                        ),
                    ],
                    style={**CARD_STYLE, "padding": "8px"},
                    className="mb-3",
                ),

                # Footer / last update
                html.Div(
                    id="footer-ts",
                    style={"color": C["muted"], "fontSize": "12px", "textAlign": "right",
                           "paddingTop": "4px"},
                ),
            ],
        ),

        # Hidden stores
        dcc.Store(id="store-gex"),
        # html.Button has no persistence prop in Dash 4, so the layer toggles
        # are persisted by hand: update_charts writes their state here, and
        # restore_layers plays it back into n_clicks once on load.
        dcc.Store(id="store-layers", storage_type="local"),
        dcc.Store(id="layers-restored", data=False),
    ],
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            /* Dash dropdown button — dark background + light text */
            button.dash-dropdown.dark-dropdown {
                background-color: #161b22 !important;
                border: 1px solid #30363d !important;
                border-radius: 6px !important;
                color: #e6edf3 !important;
            }
            button.dash-dropdown.dark-dropdown:hover,
            button.dash-dropdown.dark-dropdown:focus {
                border-color: #58a6ff !important;
                outline: none !important;
            }
            /* Dropdown menu (rendered via Radix popover) */
            .dash-dropdown-content {
                background-color: #161b22 !important;
                border: 1px solid #30363d !important;
                border-radius: 6px !important;
            }
            .dash-dropdown-search-container {
                background-color: #161b22 !important;
            }
            .dash-dropdown-search {
                background-color: #1c2128 !important;
                color: #e6edf3 !important;
                border-color: #30363d !important;
            }
            .dash-dropdown-options {
                background-color: #161b22 !important;
            }
            .dash-dropdown-option {
                background-color: #161b22 !important;
                color: #e6edf3 !important;
            }
            .dash-dropdown-option:hover {
                background-color: #30363d !important;
                color: #ffffff !important;
            }
            .dash-dropdown-option.selected {
                background-color: #1c2128 !important;
                color: #58a6ff !important;
            }
            .dark-dropdown .dash-dropdown-trigger-icon {
                color: #8b949e !important;
            }
            /* Expiry preset buttons */
            .preset-btn {
                background-color: #21262d !important;
                color: #e6edf3 !important;
                border: 1px solid #30363d !important;
                border-radius: 4px !important;
                padding: 5px 14px !important;
                font-size: 12px !important;
                font-weight: 600 !important;
                cursor: pointer !important;
                transition: all 0.15s ease !important;
            }
            .preset-btn:hover {
                background-color: #30363d !important;
                border-color: #58a6ff !important;
            }
            .preset-btn.active {
                background-color: #1f6feb !important;
                border-color: #58a6ff !important;
                color: #fff !important;
            }
            /* Expiry checklist checkboxes */
            #cl-expiry-dates input[type="checkbox"] {
                accent-color: #58a6ff;
            }
            /* Scrollbar for expiry dates container */
            #expiry-dates-container::-webkit-scrollbar {
                height: 6px;
                width: 6px;
            }
            #expiry-dates-container::-webkit-scrollbar-thumb {
                background: #30363d;
                border-radius: 3px;
            }
            #expiry-dates-container::-webkit-scrollbar-track {
                background: transparent;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

# -- Populate expiry dates when symbol/provider change -----------------------
@app.callback(
    Output("cl-expiry-dates", "options"),
    Output("cl-expiry-dates", "value"),
    Input("dd-provider", "value"),
    Input("dd-symbol",   "value"),
    State("cl-expiry-dates", "value"),
)
def populate_expiry_dates(provider, symbol, current_sel):
    """Fetch available expirations and pre-select the first week.

    Any currently-selected expiry that still exists is kept, so a selection
    restored from local storage on page load survives instead of being reset
    to the default week.
    """
    try:
        exps = get_expirations(symbol, provider or "yahoo")
    except Exception:
        exps = []
    if not exps:
        return [], []

    today = date.today()
    options = []
    default_sel = []
    for exp_str in exps:
        try:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        days_out = (exp_dt - today).days
        if days_out < 0:
            continue
        # Label: "Apr 14 (2d)" style
        label = f"{exp_dt.strftime('%b %d')} ({days_out}d)"
        options.append({"label": label, "value": exp_str})
        if days_out <= 7:
            default_sel.append(exp_str)

    # If nothing within 7 days, select the first 3
    if not default_sel and options:
        default_sel = [o["value"] for o in options[:3]]

    # Keep a restored/existing selection when those expiries still exist.
    valid = {o["value"] for o in options}
    kept = [v for v in (current_sel or []) if v in valid]
    return options, (kept or default_sel)


# -- Preset buttons update the checklist selection ---------------------------
PRESET_IDS = ["btn-preset-0dte", "btn-preset-week", "btn-preset-monthly", "btn-preset-all"]

@app.callback(
    Output("cl-expiry-dates",   "value", allow_duplicate=True),
    Output("btn-preset-0dte",   "className"),
    Output("btn-preset-week",   "className"),
    Output("btn-preset-monthly","className"),
    Output("btn-preset-all",    "className"),
    Input("btn-preset-0dte",    "n_clicks"),
    Input("btn-preset-week",    "n_clicks"),
    Input("btn-preset-monthly", "n_clicks"),
    Input("btn-preset-all",     "n_clicks"),
    State("cl-expiry-dates",    "options"),
    prevent_initial_call=True,
)
def apply_preset(n0, nw, nm, na, all_options):
    triggered = ctx.triggered_id
    today = date.today()

    selected = []
    for opt in (all_options or []):
        exp_str = opt["value"]
        try:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        days_out = (exp_dt - today).days

        if triggered == "btn-preset-0dte" and days_out == 0:
            selected.append(exp_str)
        elif triggered == "btn-preset-week" and 0 <= days_out <= 7:
            selected.append(exp_str)
        elif triggered == "btn-preset-monthly" and 0 <= days_out <= 30:
            selected.append(exp_str)
        elif triggered == "btn-preset-all":
            selected.append(exp_str)

    # 0DTE: if nothing expires today (weekend, holiday, or a symbol without
    # daily expiries), fall back to the nearest expiry instead of selecting
    # nothing -- an empty selection makes the dashboard look frozen.
    if triggered == "btn-preset-0dte" and not selected:
        future = []
        for opt in (all_options or []):
            try:
                d = (datetime.strptime(opt["value"], "%Y-%m-%d").date() - today).days
            except ValueError:
                continue
            if d >= 0:
                future.append((d, opt["value"]))
        if future:
            selected = [min(future)[1]]

    # Highlight active preset
    classes = []
    for pid in PRESET_IDS:
        classes.append("preset-btn active" if pid == triggered else "preset-btn")

    return selected, *classes


# -- Fetch GEX data when checklist or strike range changes -------------------
@app.callback(
    Output("store-gex",    "data"),
    Output("alert-area",   "children"),
    Output("footer-ts",    "children"),
    Output("fetch-status", "children"),
    Input("dd-provider",   "value"),
    Input("dd-symbol",     "value"),
    Input("dd-strikes",    "value"),
    Input("cl-expiry-dates", "value"),
    Input("btn-refresh",   "n_clicks"),
)
def fetch_gex(provider, symbol, strike_pct, expiry_dates, n_refresh):
    # Clear rather than no_update: leaving the old frame on screen under a new
    # symbol/preset is what made an empty selection look like a frozen app.
    if not expiry_dates:
        return (
            None,
            dbc.Alert("Select at least one expiry date", color="warning",
                      duration=4000),
            "No expiry selected",
            "",
        )

    forced = ctx.triggered_id == "btn-refresh"
    if forced:
        cache_clear()
    try:
        df, spot, meta = fetch_gex_data(
            symbol,
            provider=provider or "yahoo",
            strike_pct=strike_pct,
            ib_client=ib,
            expiry_dates=expiry_dates,
            force_refresh=forced,
            return_meta=True,
        )
        levels = compute_key_levels(df, spot)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        provider_label = {"yahoo": "Yahoo Finance", "alpaca": "Alpaca",
                          "tradier": "Tradier", "ib": "IB TWS"}.get(provider, provider)

        payload = {
            "df": df.to_dict("records"),
            "spot": spot,
            "levels": levels,
            "symbol": symbol,
            "ts": ts,
        }
        n_dates = len(expiry_dates)
        extra = f" — {n_dates} expir{'y' if n_dates == 1 else 'ies'}"
        if meta.get("cached"):
            freshness = f"cached {meta['age_s']:.0f}s ago"
            stamp = datetime.fromtimestamp(meta["fetched_at"]).strftime("%H:%M:%S")
        else:
            freshness = "fresh"
            stamp = ts
        return (
            json.dumps(payload),
            dbc.Alert(f"{symbol} via {provider_label} — {len(df)} strikes{extra}"
                      f" ({freshness})",
                      color="success", duration=4000, dismissable=True),
            f"Last updated: {stamp} — {provider_label} — {freshness}"
            f" — Refresh to re-fetch",
            ts,
        )
    except Exception as exc:
        logger.exception("fetch_gex error")
        # Clear the store rather than no_update: leaving the previous symbol's
        # data in place renders SPY numbers under an SPX header.
        return (
            None,
            dbc.Alert(
                [html.Strong(f"{symbol}: "), str(exc)],
                color="danger", dismissable=True,
            ),
            f"No data for {symbol} - last attempt "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
        )


@app.callback(
    Output("stat-total-gex",     "children"),
    Output("stat-gamma-flip",    "children"),
    Output("stat-call-wall",     "children"),
    Output("stat-put-wall",      "children"),
    Output("chart-gex-profile",  "figure"),
    Output("btn-net-gex",        "style"),
    Output("btn-ag",             "style"),
    Output("btn-call-oi",        "style"),
    Output("btn-put-oi",         "style"),
    Output("btn-call-vol",       "style"),
    Output("btn-put-vol",        "style"),
    Output("btn-power-zone",     "style"),
    Output("store-layers",       "data"),
    Input("store-gex",           "data"),
    Input("btn-net-gex",         "n_clicks"),
    Input("btn-ag",              "n_clicks"),
    Input("btn-call-oi",         "n_clicks"),
    Input("btn-put-oi",          "n_clicks"),
    Input("btn-call-vol",        "n_clicks"),
    Input("btn-put-vol",         "n_clicks"),
    Input("btn-power-zone",      "n_clicks"),
    Input("strike-range-slider", "value"),
    State("chart-gex-profile",   "relayoutData"),
    prevent_initial_call=True,
)
def update_charts(store_json, n_net, n_ag, n_coi, n_poi, n_cvol, n_pvol, n_pz,
                  strike_pct, relayout_data):
    # ── Toggle state: odd clicks = ON ──────────────────────────────────
    n_clicks_map = {
        "btn-net-gex": n_net, "btn-ag": n_ag,
        "btn-call-oi": n_coi, "btn-put-oi": n_poi,
        "btn-call-vol": n_cvol, "btn-put-vol": n_pvol,
        "btn-power-zone": n_pz,
    }
    states = {bid: (n_clicks_map[bid] or 0) % 2 == 1 for bid in _btn_ids}

    styles = []
    for bid in _btn_ids:
        info = LAYER_BUTTONS[bid]
        active = states[bid]
        bg = info["on_color"] if active else "#444"
        fg = info["text_color"] if active else "white"
        styles.append({**_BTN_BASE, "backgroundColor": bg, "color": fg})

    visible_layers = {LAYER_BUTTONS[bid]["layer"] for bid in _btn_ids if states[bid]}

    if not store_json:
        return ("—", "—", "—", "—", _empty_fig("Loading…"), *styles, states)

    payload = json.loads(store_json)
    df     = pd.DataFrame(payload["df"])
    spot   = payload["spot"]
    levels = payload["levels"]
    symbol = payload["symbol"]

    tgex  = levels.get("total_gex")
    gflip = levels.get("gamma_flip")
    cwall = levels.get("call_wall")
    pwall = levels.get("put_wall")

    def fmt_gex(v):
        if v is None: return "—"
        return f"${v / 1e9:+.2f}B"

    def fmt_price(v):
        if v is None: return "—"
        return f"{v:,.2f}"

    pct = (strike_pct or 5) / 100
    lo = spot * (1 - pct)
    hi = spot * (1 + pct)
    df = df[(df["strike"] >= lo) & (df["strike"] <= hi)].copy()

    profile_fig = _build_profile(df, spot, levels, symbol, visible_layers)

    triggered = ctx.triggered_id
    if triggered != "store-gex" and relayout_data:
        xkw, ykw = {}, {}
        if "xaxis.range[0]" in relayout_data:
            xkw["range"] = [relayout_data["xaxis.range[0]"],
                            relayout_data["xaxis.range[1]"]]
        if "yaxis.range[0]" in relayout_data:
            ykw["range"] = [relayout_data["yaxis.range[0]"],
                            relayout_data["yaxis.range[1]"]]
        if xkw or ykw:
            profile_fig.update_layout(xaxis=xkw, yaxis=ykw)

    return (fmt_gex(tgex), fmt_price(gflip), fmt_price(cwall), fmt_price(pwall),
            profile_fig, *styles, states)


# ---------------------------------------------------------------------------
# Grey out symbols the selected provider cannot serve
# ---------------------------------------------------------------------------

@app.callback(
    Output("dd-symbol", "options"),
    Output("dd-symbol", "value"),
    Input("dd-provider", "value"),
    State("dd-symbol", "value"),
)
def sync_symbol_options(provider, current):
    """Disable index symbols on providers without index open interest.

    If the persisted symbol is one of those (e.g. SPX restored while Yahoo is
    selected), move to the first supported symbol rather than leaving a
    disabled value selected and erroring on fetch.
    """
    provider = provider or "yahoo"
    opts = _symbol_options(provider)
    if current and not symbol_supported(current, provider):
        current = next((s for s in SYMBOL_CONFIG if symbol_supported(s, provider)),
                       current)
    return opts, current


# ---------------------------------------------------------------------------
# Restore persisted layer toggles (once per page load)
# ---------------------------------------------------------------------------

@app.callback(
    [Output(bid, "n_clicks") for bid in _btn_ids] + [Output("layers-restored", "data")],
    Input("store-layers", "modified_timestamp"),
    State("store-layers", "data"),
    State("layers-restored", "data"),
)
def restore_layers(_ts, saved, already_done):
    """Play the saved on/off state back into n_clicks, exactly once.

    update_charts writes store-layers on every interaction, which re-fires this
    callback; the layers-restored flag (memory, so it resets each load) keeps it
    to a single application per page load instead of fighting the user.
    """
    if already_done or not saved:
        raise PreventUpdate
    return [1 if saved.get(bid) else 0 for bid in _btn_ids] + [True]


# ---------------------------------------------------------------------------
# Strike board callback
# ---------------------------------------------------------------------------

def _fmt_int(v) -> str:
    try:
        return "{:,}".format(int(round(float(v))))
    except Exception:
        return "-"


def _fmt_usd(v) -> str:
    try:
        return "${:,}".format(int(round(float(v))))
    except Exception:
        return "-"


def _fmt_strike(v: float) -> str:
    return "{:,.0f}".format(v) if float(v).is_integer() else "{:,.2f}".format(v)


@app.callback(
    Output("strike-board", "data"),
    Output("board-info",   "children"),
    Input("store-gex",           "data"),
    Input("strike-range-slider", "value"),
)
def update_strike_board(store_json, strike_pct):
    if not store_json:
        return [], "-"

    payload = json.loads(store_json)
    df      = pd.DataFrame(payload["df"])
    spot    = payload["spot"]
    levels  = payload.get("levels") or {}
    symbol  = payload.get("symbol", "")

    if df.empty:
        return [], "No data"

    # Same strike window as the chart, so table and chart always agree
    pct = (strike_pct or 5) / 100
    df = df[(df["strike"] >= spot * (1 - pct)) & (df["strike"] <= spot * (1 + pct))].copy()
    if df.empty:
        return [], "No strikes in the selected range"

    df["total_oi"]  = df["call_oi"] + df["put_oi"]
    df["total_vol"] = df["call_vol"] + df["put_vol"]
    if "abs_gex" not in df.columns:            # older cached payloads
        df["abs_gex"] = df["call_gex"] - df["put_gex"]
    if "notional_delta" not in df.columns:
        df["notional_delta"] = 0.0

    # Each strike's share of total absolute gamma, signed by its net GEX
    total_abs = float(df["abs_gex"].abs().sum())
    df["pct_raw"] = (df["net_gex"] / total_abs * 100.0) if total_abs else 0.0

    # -- Key-level strikes get a highlighted row --------------------------
    key_strikes = set()

    def _nearest(value):
        if value is None:
            return None
        return float(df.iloc[(df["strike"] - float(value)).abs().argmin()]["strike"])

    for lvl in ("gamma_flip", "call_wall", "put_wall"):
        k = _nearest(levels.get(lvl))
        if k is not None:
            key_strikes.add(k)
    for col, how in (("abs_gex", "max"), ("net_gex", "max"), ("net_gex", "min")):
        idx = df[col].idxmax() if how == "max" else df[col].idxmin()
        key_strikes.add(float(df.loc[idx, "strike"]))

    spot_strike = _nearest(spot)

    # -- Per-column maxima (skipped on rows already highlighted) ----------
    col_src = {c: ("call_vol" if c == "cvol" else "put_vol" if c == "pvol" else c)
               for c in BOARD_MAX_COLS}
    col_max = {c: float(df[src].max()) for c, src in col_src.items() if src in df.columns}

    df = df.sort_values("strike", ascending=False)

    rows = []
    for _, r in df.iterrows():
        strike = float(r["strike"])
        is_key = strike in key_strikes
        row = {
            "strike":         _fmt_strike(strike),
            "net_gex":        _fmt_int(r["net_gex"]),
            "abs_gex":        _fmt_int(r["abs_gex"]),
            "notional_delta": _fmt_usd(r["notional_delta"]),
            "total_oi":       _fmt_int(r["total_oi"]),
            "call_oi":        _fmt_int(r["call_oi"]),
            "put_oi":         _fmt_int(r["put_oi"]),
            "total_vol":      _fmt_int(r["total_vol"]),
            "cvol":           _fmt_int(r["call_vol"]),
            "pvol":           _fmt_int(r["put_vol"]),
            "pct":            "{:+.2f}%".format(r["pct_raw"]),
            # raw values drive the conditional styling
            "net_gex_raw":    float(r["net_gex"]),
            "abs_gex_raw":    float(r["abs_gex"]),
            "pct_raw":        float(r["pct_raw"]),
            "is_spot":        strike == spot_strike,
            "row_highlight":  "dark" if is_key else "",
        }
        for c, src in col_src.items():
            hit = (not is_key and src in df.columns and c in col_max
                   and float(r[src]) == col_max[c])
            row["sm_" + c] = "yes" if hit else ""
        rows.append(row)

    total_gex = levels.get("total_gex")
    regime = "-"
    if total_gex is not None:
        regime = "Positive" if total_gex >= 0 else "Negative"
    if total_gex is None:
        gamma_txt = "-"
    elif abs(total_gex) >= 1e9:
        gamma_txt = "${:+.2f} Bn".format(total_gex / 1e9)
    else:
        gamma_txt = "${:+.1f} Mn".format(total_gex / 1e6)
    info = ("Spot: {:,.2f}  |  Total Gamma: {}  |  Regime: {}  |  {} strikes  |  {}"
            .format(spot, gamma_txt, regime, len(rows), symbol))
    return rows, info


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _empty_fig(msg: str = "Waiting for data…") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=msg, xref="paper", yref="paper", x=0.5, y=0.5,
        font=dict(size=14, color="#555"), showarrow=False,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=C["card_bg"], plot_bgcolor=C["card_bg"],
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


def _build_profile(df: pd.DataFrame, spot: float, levels: dict,
                   symbol: str, visible_layers: set) -> go.Figure:
    if df.empty:
        return _empty_fig()

    fig = go.Figure()

    if "net_gex" in visible_layers:
        colors = ["#22b5ff" if v >= 0 else C["red"] for v in df["net_gex"]]
        fig.add_trace(go.Bar(
            x=df["strike"], y=df["net_gex"] / 1e9,
            name="Net GEX", marker_color=colors,
            hovertemplate="$%{x:.0f}  Net GEX: $%{y:.3f}B<extra></extra>",
        ))

    if "ag" in visible_layers:
        fig.add_trace(go.Scatter(
            x=df["strike"], y=df["ag"] / 1e9,
            name="AG", fill="tozeroy",
            marker=dict(color="#915BF8"),
            line=dict(color="#915BF8", width=1.5),
            hovertemplate="$%{x:.0f}  AG: $%{y:.3f}B<extra></extra>",
        ))

    if "call_oi" in visible_layers:
        fig.add_trace(go.Scatter(
            x=df["strike"], y=df["call_oi"],
            name="Call OI", fill="tozeroy",
            marker=dict(color="#02D432"),
            line=dict(color="#02D432", width=1.5), yaxis="y2",
            hovertemplate="$%{x:.0f}  Call OI: %{y:,.0f}<extra></extra>",
        ))

    if "put_oi" in visible_layers:
        fig.add_trace(go.Scatter(
            x=df["strike"], y=df["put_oi"],
            name="Put OI", fill="tozeroy",
            marker=dict(color="#F32D35"),
            line=dict(color="#F32D35", width=1.5), yaxis="y2",
            hovertemplate="$%{x:.0f}  Put OI: %{y:,.0f}<extra></extra>",
        ))

    if "call_vol" in visible_layers:
        fig.add_trace(go.Scatter(
            x=df["strike"], y=df["call_vol"],
            name="Call Volume", fill="tozeroy",
            marker=dict(color="#003CFE"),
            line=dict(color="#003CFE", width=1.5), yaxis="y2",
            hovertemplate="$%{x:.0f}  Call Vol: %{y:,.0f}<extra></extra>",
        ))

    if "put_vol" in visible_layers:
        fig.add_trace(go.Scatter(
            x=df["strike"], y=df["put_vol"],
            name="Put Volume", fill="tozeroy",
            marker=dict(color="#E55F04"),
            line=dict(color="#E55F04", width=1.5), yaxis="y2",
            hovertemplate="$%{x:.0f}  Put Vol: %{y:,.0f}<extra></extra>",
        ))

    if "power_zone" in visible_layers:
        fig.add_trace(go.Scatter(
            x=df["strike"], y=df["ag"] / 1e9,
            name="Power Zone", fill="tozeroy",
            marker=dict(color="#E8CA01"),
            line=dict(color="#E8CA01", width=1.5, shape="spline", smoothing=0.7),
            hovertemplate="$%{x:.0f}  Power Zone: $%{y:.3f}B<extra></extra>",
        ))

    gflip = levels.get("gamma_flip")
    if gflip is not None:
        fig.add_vline(x=gflip, line=dict(color="white", width=1.5, dash="dash"))
        fig.add_trace(go.Scatter(
            x=[None], y=[None], name=f"GEX Flip {gflip:,.0f}",
            mode="lines", line=dict(color="white", dash="dash", width=1.5),
            showlegend=True,
        ))

    fig.add_vline(x=spot, line=dict(color="#ffcc00", width=1.5))
    fig.add_annotation(
        x=spot, y=1.0, yref="paper",
        text=f"Spot: ${spot:,.2f}",
        showarrow=False, font=dict(size=11, color="#ffcc00"),
        yshift=10, xanchor="right", xshift=-5,
    )
    fig.add_trace(go.Scatter(
        x=[None], y=[None], name=f"Spot ${spot:,.2f}",
        mode="lines", line=dict(color="#ffcc00", width=1.5),
        showlegend=True,
    ))

    cwall = levels.get("call_wall")
    if cwall is not None:
        fig.add_vline(x=cwall, line=dict(color=C["green"], width=1, dash="dash"))
        fig.add_annotation(
            x=cwall, y=1.0, yref="paper",
            text=f"Call Wall ${cwall:,.0f}",
            showarrow=False, font=dict(size=10, color=C["green"]),
            yshift=10, xanchor="left", xshift=5,
        )

    pwall = levels.get("put_wall")
    if pwall is not None:
        fig.add_vline(x=pwall, line=dict(color=C["red"], width=1, dash="dash"))
        fig.add_annotation(
            x=pwall, y=1.0, yref="paper",
            text=f"Put Wall ${pwall:,.0f}",
            showarrow=False, font=dict(size=10, color=C["red"]),
            yshift=10, xanchor="right", xshift=-5,
        )

    has_oi = bool({"call_oi", "put_oi", "call_vol", "put_vol"} & visible_layers)
    title = f"{symbol} — GEX Profile  |  Spot ${spot:,.2f}"

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=C["bg"], plot_bgcolor=C["bg"],
        title=dict(text=title, font=dict(size=13, color=C["muted"]), x=0.01),
        legend=dict(
            orientation="v", xanchor="left", x=1.01,
            yanchor="top", y=1, font=dict(size=12),
            bgcolor="rgba(13,17,23,0.8)",
            bordercolor="#1e2530", borderwidth=1,
        ),
        margin=dict(l=60, r=140, t=50, b=40),
        hovermode="x unified", bargap=0.1,
        xaxis=dict(showgrid=True, gridcolor="#1e2530", tickprefix="$",
                   title_text="Strike"),
        yaxis=dict(showgrid=True, gridcolor="#1e2530",
                   title_text="GEX ($B)"),
    )

    if has_oi:
        fig.update_layout(
            yaxis2=dict(overlaying="y", side="right", showgrid=False,
                        title_text="Open Interest / Volume",
                        tickfont=dict(color="#888")),
        )

    return fig


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n  GEX Dashboard starting…")
    print("  Open http://localhost:8051 in your browser\n")
    app.run(debug=False, host="0.0.0.0", port=8051)
