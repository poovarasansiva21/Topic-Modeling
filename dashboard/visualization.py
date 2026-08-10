import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def make_bar_chart(df, x_col, y_col, title):
    if df is None or df.empty:
        return go.Figure()
    fig = px.bar(df, x=x_col, y=y_col, title=title)
    fig.update_layout(height=350)
    return fig


def make_pie_chart(df, names_col, values_col, title):
    if df is None or df.empty:
        return go.Figure()
    fig = px.pie(df, names=names_col, values=values_col, title=title)
    fig.update_layout(height=350)
    return fig


def make_line_chart(df, x_col, y_col, color_col=None, title="Trend"):
    if df is None or df.empty:
        return go.Figure()
    fig = px.line(df, x=x_col, y=y_col, color=color_col, title=title)
    fig.update_layout(height=350)
    return fig


def make_heatmap(df, x_col, y_col, value_col, title):
    if df is None or df.empty:
        return go.Figure()
    fig = px.density_heatmap(df, x=x_col, y=y_col, z=value_col, title=title)
    fig.update_layout(height=350)
    return fig


def make_topic_heatmap(df, topic_id_col="topic_id", value_col="stability_score", title="Topic Stability Heatmap"):
    if df is None or df.empty:
        return go.Figure()
    pivot = df.pivot_table(index=topic_id_col, columns="seed", values=value_col, aggfunc="mean")
    fig = px.imshow(pivot.values, labels=dict(x="Seed", y="Topic ID", color=value_col), x=list(pivot.columns), y=list(pivot.index), title=title)
    fig.update_layout(height=350)
    return fig


def make_similarity_matrix(df, title="Similarity Matrix"):
    if df is None or df.empty:
        return go.Figure()
    if "topic_id" in df.columns and "matched_reference_topic" in df.columns:
        matrix = df.pivot_table(index="topic_id", columns="matched_reference_topic", values="stability_score", aggfunc="mean")
        fig = px.imshow(matrix.values, labels=dict(x="Reference Topic", y="Topic ID", color="Stability"), x=list(matrix.columns), y=list(matrix.index), title=title)
        fig.update_layout(height=350)
        return fig
    fig = px.imshow([[0]])
    fig.update_layout(height=350)
    return fig
