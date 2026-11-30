import json

import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq

MODEL = "openai/gpt-oss-120b"
MAX_STEPS = 6


# ---------- Pandas analysis (runs on the full dataset) ----------

def find_date_columns(df):
    """Return {column: parsed dates} for columns that look like dates."""
    dates = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or s.dropna().empty:
            continue
        parsed = pd.to_datetime(s, errors="coerce", format="mixed")
        if parsed.notna().sum() >= 0.8 * s.notna().sum():
            dates[col] = parsed
    return dates


def overview(df):
    return {
        "rows": len(df),
        "columns": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(n) for c, n in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "date_columns": list(find_date_columns(df)),
    }


def column_summary(df, column):
    return json.loads(df[column].describe().to_json(date_format="iso"))


def query_data(df, agg, column=None, group_by=None, filters=None):
    data = df
    for f in filters or []:
        s, op, v = data[f["column"]], f["op"], f["value"]
        if op == "contains":
            mask = s.astype(str).str.contains(str(v), case=False, regex=False)
        else:
            if pd.api.types.is_numeric_dtype(s):
                v = float(v)
            ops = {"==": s.eq, "!=": s.ne, ">": s.gt, ">=": s.ge, "<": s.lt, "<=": s.le}
            mask = ops[op](v)
        data = data[mask]
    if agg != "count" and column is None:
        raise ValueError("column is required for this aggregation")
    if group_by:
        grouped = data.groupby(group_by)
        result = grouped.size() if column is None else grouped[column].agg(agg)
        result = result.sort_values(ascending=False)
        return {"groups": len(result), "top_20": json.loads(result.head(20).to_json())}
    value = len(data) if column is None else data[column].agg(agg)
    return {"matching_rows": len(data), "result": None if pd.isna(value) else float(value)}


def correlations(df):
    num = df.select_dtypes("number")
    corr = num.corr()
    pairs = [
        (a, b, round(float(corr.loc[a, b]), 3))
        for i, a in enumerate(corr.columns)
        for b in corr.columns[i + 1:]
        if pd.notna(corr.loc[a, b])
    ]
    return sorted(pairs, key=lambda p: abs(p[2]), reverse=True)[:10]


def trend_series(df, date_column, value_column, agg="sum"):
    dates = find_date_columns(df)[date_column]
    s = pd.Series(df[value_column].values, index=dates)
    s = s[s.index.notna()].sort_index()
    freq = "MS" if (s.index.max() - s.index.min()).days > 60 else "D"
    return s.resample(freq).agg(agg, **({"min_count": 1} if agg == "sum" else {})).dropna()


def detect_trend(df, date_column, value_column, agg="sum"):
    s = trend_series(df, date_column, value_column, agg)
    if len(s) < 3:
        return {"trend": "not enough periods"}
    x = (s.index - s.index[0]).days.to_numpy()
    slope = np.polyfit(x, s.to_numpy(dtype=float), 1)[0]
    change = slope * x[-1]
    scale = abs(s.mean()) or 1
    if abs(change) / scale < 0.05:
        direction = "roughly flat"
    else:
        direction = "increasing" if change > 0 else "decreasing"
    return {
        "trend": direction,
        "periods": len(s),
        "first_period": float(s.iloc[0]),
        "last_period": float(s.iloc[-1]),
        "highest": {"period": str(s.idxmax().date()), "value": float(s.max())},
        "lowest": {"period": str(s.idxmin().date()), "value": float(s.min())},
        "note": "first and last periods may be incomplete",
    }


# ---------- Agent: the LLM picks tools, Pandas does the maths ----------

def tool(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties or {},
                       "required": required or []},
    }}


TEXT = {"type": "string"}
AGG = {"type": "string", "enum": ["count", "sum", "mean", "median", "min", "max", "nunique"]}

TOOLS = [
    tool("overview", "Row count, column types, missing values, duplicates, date columns."),
    tool("column_summary", "Summary statistics for one column.", {"column": TEXT}, ["column"]),
    tool("query_data", "Filter, group and aggregate the full dataset. Omit column to count rows.",
         {"agg": AGG, "column": TEXT, "group_by": TEXT,
          "filters": {"type": "array", "items": {
              "type": "object",
              "properties": {"column": TEXT,
                             "op": {"type": "string", "enum": ["==", "!=", ">", ">=", "<", "<=", "contains"]},
                             "value": {"type": ["string", "number"]}},
              "required": ["column", "op", "value"]}}},
         ["agg"]),
    tool("correlations", "Strongest correlations between numeric columns."),
    tool("detect_trend", "Trend of a numeric column over a date column.",
         {"date_column": TEXT, "value_column": TEXT,
          "agg": {"type": "string", "enum": ["sum", "mean"]}},
         ["date_column", "value_column"]),
]

FUNCTIONS = {f.__name__: f for f in
             (overview, column_summary, query_data, correlations, detect_trend)}


def run_agent(client, df, question):
    messages = [
        {"role": "system", "content":
            "You are a data analyst. Use the tools to get every number; never guess. "
            "If the tools cannot answer the question, say so. Answer concisely."},
        {"role": "user", "content": f"Columns: {list(df.columns)}\nQuestion: {question}"},
    ]
    steps = []
    for _ in range(MAX_STEPS):
        reply = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, max_completion_tokens=2000
        ).choices[0].message
        if not reply.tool_calls:
            return reply.content or "No answer returned.", steps
        messages.append({"role": "assistant", "content": reply.content or "", "tool_calls": [
            {"id": c.id, "type": "function",
             "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in reply.tool_calls]})
        for call in reply.tool_calls:
            args = {}
            try:
                args = json.loads(call.function.arguments or "{}")
                result = FUNCTIONS[call.function.name](df, **args)
            except Exception as e:  # sent back so the model can correct itself
                result = {"error": f"{type(e).__name__}: {e}"}
            steps.append({"tool": call.function.name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result, default=str)[:6000]})
    return "I could not finish within the step limit. Try a more specific question.", steps


# ---------- UI ----------

def main():
    st.set_page_config(page_title="AI Data Analyst Agent", layout="wide")
    st.title("AI Data Analyst Agent")
    st.caption("Automated EDA, trend detection and plain-English questions")

    uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
    if not uploaded:
        st.info("Upload a CSV or Excel file above to get started.")
        return

    df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
    df.columns = df.columns.astype(str)
    info = overview(df)

    st.subheader("Data Preview")
    st.dataframe(df.head(100))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", info["rows"])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", sum(info["missing_values"].values()))
    c4.metric("Duplicate Rows", info["duplicate_rows"])

    eda, trends, ask = st.tabs(["Automated EDA", "Trends", "Ask a question"])

    with eda:
        st.write("**Column types and missing values**")
        st.dataframe(pd.DataFrame({"type": df.dtypes.astype(str), "missing": df.isna().sum()}))
        st.write("**Summary statistics**")
        st.dataframe(df.describe(include="all").T.astype(str))
        pairs = correlations(df)
        if pairs:
            st.write("**Strongest correlations**")
            st.dataframe(pd.DataFrame(pairs, columns=["column A", "column B", "correlation"]))

    with trends:
        date_cols = info["date_columns"]
        num_cols = list(df.select_dtypes("number").columns)
        if not date_cols or not num_cols:
            st.info("Trend detection needs a date column and a numeric column.")
        else:
            d = st.selectbox("Date column", date_cols)
            v = st.selectbox("Value column", num_cols)
            agg = st.radio("Combine values by", ["sum", "mean"], horizontal=True)
            st.line_chart(trend_series(df, d, v, agg))
            st.json(detect_trend(df, d, v, agg))

    with ask:
        question = st.text_area("Ask a question about your data",
                                placeholder="e.g. How many rows have sales greater than 1000?")
        if st.button("Run Analysis"):
            if not question.strip():
                st.warning("Please enter a question first.")
                return
            with st.spinner("Analyzing..."):
                try:
                    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
                    answer, steps = run_agent(client, df, question)
                except Exception as e:
                    st.error(f"Error: {e}")
                    return
            st.success("Analysis Result")
            st.write(answer)
            if steps:
                with st.expander("How this was calculated"):
                    st.json(steps)


if __name__ == "__main__":
    main()
