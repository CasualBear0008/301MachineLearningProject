import base64
import io

import pandas as pd
import plotly.express as px

from dash import Dash, dcc, html, Input, Output, State
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, r2_score

app = Dash(__name__, suppress_callback_exceptions=True)
server = app.server
app.title = "Data Analysis & Prediction App"

stored = {"df": None, "model": None, "feature_cols": None, "target": None}

backGround = {"backgroundColor": "#e9e9e9", "padding": "12px 20px", "marginBottom": "4px"}


def preprocess(df):
    df = df.copy()
    
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)
    
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(0)
    
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(0)
    
    return df


app.layout = html.Div([

    html.Div(
        dcc.Upload(id="upload-data", children=html.Div("Upload File"), style={"textAlign": "center", "cursor": "pointer", "width": "100%"}, multiple=False),
        style=backGround
    ),

    html.Div(
        html.Div([
            html.Label("Select Target:", style={"fontWeight": "500", "marginRight": "10px"}),
            dcc.Dropdown(id="target-dropdown", placeholder="", clearable=True, style={"minWidth": "180px", "display": "inline-block", "verticalAlign": "middle"})
        ], 
        style={"display": "flex", "alignItems": "center"}),
        style=backGround
    ),

    html.Div(id="upload-status", style={"padding": "4px 20px", "fontSize": "12px", "color": "grey"}),

    html.Div([
        html.Div([
            dcc.RadioItems(id="cat-radio", inline=True, inputStyle={"marginRight": "4px", "marginLeft": "10px"},
                style={"marginBottom": "8px"}),

            dcc.Graph(id="avg-target-chart", config={"displayModeBar": False})], 
                style={"width": "50%", "display": "inline-block", "verticalAlign": "top"}),

        html.Div([
            dcc.Graph(id="corr-chart", config={"displayModeBar": False})], style={"width": "50%", "display": "inline-block", "verticalAlign": "top"})
    ], 
        style={"padding": "10px 20px"}),

    html.Div(
        dcc.Checklist(id="feature-checklist", options=[], value=[], inline=True, inputStyle={"marginRight": "3px", "marginLeft": "8px"}), style={"textAlign": "center", "padding": "10px 20px"}
    ),

    html.Div(
        html.Button("Train", id="train-btn",
            style={"width": "180px", "padding": "6px", "border": "1px solid #aaa", "backgroundColor": "#f8f8f8", "cursor": "pointer", "fontSize": "14px"}),
            style={"textAlign": "center", "marginBottom": "8px"}
    ),

    html.Div(id="train-result", style={"textAlign": "center", "marginBottom": "12px", "fontSize": "14px"}),

    html.Div([
        dcc.Input(id="predict-input", placeholder="", debounce=False, style={"width": "300px", "padding": "6px", "border": "1px solid #ccc", "marginRight": "6px"}),

        html.Button("Predict", id="predict-btn",
            style={"padding": "6px 12px", "border": "1px solid #aaa", "backgroundColor": "#f8f8f8", "cursor": "pointer", "fontSize": "14px", "marginRight": "10px"}),

        html.Span(id="predict-result", style={"fontSize": "14px"})
    ], 
        style={"textAlign": "center", "padding": "0 20px 30px 20px"})

], style={"fontFamily": "sans-serif", "maxWidth": "1200px", "margin": "0 auto"})


@app.callback(
    Output("upload-status", "children"),
    Output("target-dropdown", "options"),
    Output("target-dropdown", "value"),
    Input("upload-data", "contents"),
    State("upload-data", "filename"),
    prevent_initial_call=True
)

def parse_upload(contents, filename):
    if contents is None:
        return "", [], None
    
    _, content_string = contents.split(",")

    decoded = base64.b64decode(content_string)

    try:
        df = pd.read_csv(io.StringIO(decoded.decode("utf-8")))
    except Exception as e:
        return f"Error reading file: {e}", [], None
    
    df = preprocess(df)
    stored["df"] = df
    
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

    options = [{"label": c, "value": c} for c in num_cols]

    return (f"Loaded: {filename} ({df.shape[0]} rows, {df.shape[1]} cols)", options, num_cols[0] if num_cols else None)


@app.callback(
    Output("cat-radio", "options"),
    Output("cat-radio", "value"),
    Output("corr-chart", "figure"),
    Output("feature-checklist", "options"),
    Output("feature-checklist", "value"),
    Output("predict-input", "placeholder"),
    Input("target-dropdown", "value"),
    prevent_initial_call=True
)


def update_on_target(target):
    df = stored.get("df")

    if df is None or target is None:
        return [], None, {}, [], [], ""

    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c != target]

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != target]

    feature_cols = [c for c in df.columns if c != target]

    stored["feature_cols"] = feature_cols

    corrs = df[num_cols].corrwith(
        df[target] if pd.api.types.is_numeric_dtype(df[target])
        else df[target].map({v: i for i, v in enumerate(df[target].unique())})
    ).abs().sort_values(ascending=False)

    fig_corr = px.bar(
        x=corrs.index, y=corrs.values,
        labels={"x": "Numerical Variables", "y": "Correlation Strength (Absolute Value)"},
        title=f"Correlation Strength of Numerical Variables with {target}",
        template="simple_white",
        text_auto=".2f"
    )

    fig_corr.update_layout(title_x=0.5, height=400)
    fig_corr.update_traces(marker_color="mediumpurple")

    checklist_opts = [{"label": f" {c}", "value": c} for c in feature_cols]

    sample = []

    for c in feature_cols:
        try:
            val = df[c].iloc[0]
            sample.append(str(round(float(val), 2)) if pd.api.types.is_numeric_dtype(df[c]) else str(val))
        except:
            sample.append("")

    placeholder = f"e.g. {', '.join(sample)}"

    radio_opts = [{"label": c, "value": c} for c in cat_cols]

    return (radio_opts, cat_cols[0] if cat_cols else None, fig_corr, checklist_opts, feature_cols, placeholder)


@app.callback(
    Output("avg-target-chart", "figure"),
    Input("cat-radio", "value"),
    State("target-dropdown", "value"),
    prevent_initial_call=True
)


def update_avg_chart(cat_col, target):
    df = stored.get("df")

    if df is None or cat_col is None or target is None:
        return {}

    is_classification = not pd.api.types.is_numeric_dtype(df[target])

    if is_classification:

        count_df = df.groupby([cat_col, target]).size().reset_index(name="count")

        fig = px.bar(
            count_df, x=cat_col, y="count", color=target,
            title=f"{target} Distribution by {cat_col}",
            template="simple_white",
            barmode="group",
            text_auto=True
        )

        fig.update_layout(title_x=0.5, height=400)

    else:

        avg = df.groupby(cat_col)[target].mean().reset_index()

        fig = px.bar(
            avg, x=cat_col, y=target,
            title=f"Average {target} by {cat_col}",
            template="simple_white",
            text_auto=".4f"
        )

        fig.update_layout(title_x=0.5, yaxis_title=f"{target} (average)", height=400)

        fig.update_traces(marker_color="lightsteelblue")

    return fig


@app.callback(
    Output("train-result", "children"),
    Input("train-btn", "n_clicks"),
    State("feature-checklist", "value"),
    State("target-dropdown", "value"),
    prevent_initial_call=True
)


def train_model(n_clicks, selected_features, target):
    df = stored.get("df")

    if not selected_features:
        selected_features = stored.get("feature_cols")

    if df is None or not selected_features or target is None:
        return "⚠️ Please upload data and select a target first."

    X = df[selected_features].copy()

    y = df[target].copy()

    num_cols = [c for c in selected_features if pd.api.types.is_numeric_dtype(df[c])]

    cat_cols = [c for c in selected_features if not pd.api.types.is_numeric_dtype(df[c])]

    for c in cat_cols:
        X[c] = X[c].astype(str)

    transformers = []

    if num_cols:
        transformers.append(
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), num_cols)
        )

    if cat_cols:
        transformers.append(
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), cat_cols)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    is_classification = not pd.api.types.is_numeric_dtype(df[target])

    model = LogisticRegression(max_iter=1000) if is_classification else LinearRegression()

    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])

    pipeline.fit(X, y)

    y_pred = pipeline.predict(X)

    stored["model"] = pipeline
    stored["feature_cols"] = selected_features
    stored["target"] = target

    if is_classification:
        uniq = list(y.unique())
        y_enc = y.map({v: i for i, v in enumerate(uniq)})
        y_pred_enc = pd.Series(y_pred).map({v: i for i, v in enumerate(uniq)})
        r2 = r2_score(y_enc, y_pred_enc)
    else:
        r2 = r2_score(y, y_pred)

    return f"The R2 score is: {r2:.2f}"


@app.callback(
    Output("predict-result", "children"),
    Input("predict-btn", "n_clicks"),
    State("predict-input", "value"),
    prevent_initial_call=True
)


def predict(n_clicks, raw_input):
    model = stored.get("model")
    feature_cols = stored.get("feature_cols")
    target = stored.get("target")
    df = stored.get("df")

    if model is None:
        return "⚠️ Train the model first."

    if not raw_input or not raw_input.strip():
        return "⚠️ Please enter comma-separated feature values."

    values = [v.strip() for v in raw_input.split(",")]

    if len(values) != len(feature_cols):
        return f"⚠️ Expected {len(feature_cols)} values, got {len(values)}."

    row = {}

    for col, val in zip(feature_cols, values):

        if not val:
            return f"⚠️ Missing value for '{col}'."

        if pd.api.types.is_numeric_dtype(df[col]):
            try:
                row[col] = float(val)
            except ValueError:
                return f"⚠️ '{col}' must be a number, got '{val}'."
        else:
            row[col] = str(val)

    try:
        prediction = model.predict(pd.DataFrame([row]))[0]
        return f"Predicted {target} is : {prediction}"

    except Exception as e:
        return f"⚠️ Prediction error: {e}"


if __name__ == "__main__":
    app.run(debug=True)