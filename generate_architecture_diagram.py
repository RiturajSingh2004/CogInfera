"""
CogInfera v2 — Programmatic ByteByteGo-Style System Architecture Diagram

Generates a crisp, 300-DPI, white-background vector-style engineering diagram
at `system_architecture_diagram.png` with numbered flow steps, pastel boxes,
dashed zone containers, and zero overlapping text.
"""

import os
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(ROOT, "system_architecture_diagram.png")

# ByteByteGo-inspired light pastel palette
BG = "#FAFBFD"
INK = "#0F172A"
MUTED = "#475569"
BORDER_SUBTLE = "#CBD5E1"

PALETTE = {
    "blue": ("#EFF6FF", "#2563EB", "#1E3A8A"),
    "teal": ("#F0FDFA", "#0D9488", "#115E59"),
    "purple": ("#F5F3FF", "#7C3AED", "#4C1D95"),
    "amber": ("#FFFBEB", "#D97706", "#78350F"),
    "green": ("#F0FDF4", "#16A34A", "#14532D"),
    "slate": ("#F8FAFC", "#64748B", "#1E293B"),
    "gcp": ("#EFF6FF", "#1A73E8", "#174EA6"),
}


def draw_zone(ax, x, y, w, h, title, color_key="slate", dashed=True, pill_x_offset=0.22):
    fill, border, title_color = PALETTE[color_key]
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor=fill if not dashed else "#FFFFFF",
        edgecolor=border,
        linewidth=1.5,
        linestyle="--" if dashed else "-",
        zorder=1,
    )
    ax.add_patch(rect)
    # Zone header pill
    pill_w = max(len(title) * 0.095 + 0.35, 2.1)
    pill = FancyBboxPatch(
        (x + pill_x_offset, y + h - 0.18),
        pill_w,
        0.34,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor=fill,
        edgecolor=border,
        linewidth=1.2,
        zorder=3,
    )
    ax.add_patch(pill)
    ax.text(
        x + pill_x_offset + pill_w / 2,
        y + h - 0.01,
        title,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    title,
    subtitle="",
    color_key="blue",
    step=None,
    dashed=False,
    title_size=9.3,
    sub_size=7.6,
):
    fill, border, title_color = PALETTE[color_key]
    # Subtle drop shadow
    shadow = FancyBboxPatch(
        (x + 0.04, y - 0.04),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#E2E8F0",
        edgecolor="none",
        alpha=0.55,
        zorder=2,
    )
    ax.add_patch(shadow)

    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=fill,
        edgecolor=border,
        linewidth=1.6,
        linestyle="--" if dashed else "-",
        zorder=3,
    )
    ax.add_patch(box)

    if subtitle:
        title_frac = 0.76 if h >= 1.6 else 0.66
        sub_frac = 0.36 if h >= 1.6 else 0.29
        ax.text(
            x + w / 2,
            y + h * title_frac,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * sub_frac,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=MUTED,
            linespacing=1.35,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )

    if step is not None:
        badge = Circle(
            (x + 0.02, y + h - 0.02),
            radius=0.19,
            facecolor=border,
            edgecolor="#FFFFFF",
            linewidth=1.5,
            zorder=6,
        )
        ax.add_patch(badge)
        ax.text(
            x + 0.02,
            y + h - 0.02,
            str(step),
            ha="center",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color="#FFFFFF",
            zorder=7,
        )


def draw_arrow(
    ax,
    start,
    end,
    color="#334155",
    label=None,
    label_offset=(0.0, 0.16),
    dashed=False,
    rad=0.0,
    both=False,
):
    style = "<|-|>" if both else "-|>"
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle=f"{style},head_length=6,head_width=3.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=1.5,
        linestyle="--" if dashed else "-",
        zorder=5,
    )
    ax.add_patch(arrow)

    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=color,
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="#FFFFFF",
                edgecolor=BORDER_SUBTLE,
                linewidth=0.8,
            ),
            zorder=8,
        )


def build_diagram():
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(18, 10.6), dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10.6)
    ax.axis("off")

    # ── Header ──────────────────────────────────────────────────────
    ax.text(
        0.55,
        10.18,
        "CogInfera v2 — System Architecture",
        ha="left",
        va="center",
        fontsize=19,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0.55,
        9.78,
        "Agentic Hybrid RAG  •  BEIR Retrieval Ablation & MLflow Versioning  •  Gemini API (hydrogen)  •  Optional GCP",
        ha="left",
        va="center",
        fontsize=10.2,
        color=MUTED,
    )
    ax.plot([0.55, 17.45], [9.52, 9.52], color=BORDER_SUBTLE, linewidth=1.1)

    # ================================================================
    # ZONE 1: CLIENTS & SERVING (Left)
    # ================================================================
    draw_zone(ax, 0.55, 3.65, 3.55, 5.55, "1. CLIENTS & API SERVING", "blue")

    draw_box(
        ax, 0.82, 7.85, 3.0, 0.92,
        "Streamlit UI & REST Clients",
        "Upload PDF  •  Live SSE Stream",
        color_key="slate",
    )
    draw_box(
        ax, 0.82, 5.15, 3.0, 2.05,
        "FastAPI v2 Server",
        "POST /ingest  •  POST /query/stream\nGET /health  •  GET /ready\nGET /metrics (Prometheus)\nGET /eval/latest",
        color_key="blue",
        step=1,
        sub_size=7.4,
    )
    draw_box(
        ax, 0.82, 3.90, 3.0, 0.82,
        "Orchestrator Adapter",
        "Lazy model init • SSE keepalives",
        color_key="blue",
    )

    draw_arrow(ax, (2.32, 7.85), (2.32, 7.24), color="#2563EB", label="HTTP / SSE", label_offset=(0.68, 0.0))
    draw_arrow(ax, (2.32, 5.15), (2.32, 4.76), color="#2563EB")

    # ================================================================
    # ZONE 2: INGESTION & HYBRID INDEXING (Top-Center)
    # ================================================================
    draw_zone(ax, 4.45, 7.10, 9.05, 2.10, "2. INGESTION & HYBRID INDEXING", "teal")

    draw_box(
        ax, 4.70, 7.45, 2.25, 1.15,
        "PDF Parser &\nSemantic Chunker",
        "PyMuPDF • 512 tok / 64 overlap",
        color_key="teal",
        step=2,
        title_size=8.7,
    )
    draw_box(
        ax, 7.35, 7.45, 2.35, 1.15,
        "Embedder &\nHierarchy Builder",
        "BAAI/bge-small-en (384d)\nLLM section summaries",
        color_key="teal",
        title_size=8.7,
    )
    draw_box(
        ax, 10.15, 8.12, 3.10, 0.72,
        "FAISS Dense Index",
        "IndexFlatIP (cosine) + chunks.json",
        color_key="teal",
        title_size=8.6,
        sub_size=7.2,
    )
    draw_box(
        ax, 10.15, 7.26, 3.10, 0.72,
        "BM25 Sparse Index",
        "BM25Okapi lexical inverted index",
        color_key="teal",
        title_size=8.6,
        sub_size=7.2,
    )

    draw_arrow(ax, (3.86, 6.65), (4.68, 8.00), color="#0D9488", label="/ingest", label_offset=(-0.05, 0.25), rad=-0.12)
    draw_arrow(ax, (6.99, 8.02), (7.31, 8.02), color="#0D9488")
    draw_arrow(ax, (9.74, 8.20), (10.11, 8.46), color="#0D9488")
    draw_arrow(ax, (9.74, 7.85), (10.11, 7.62), color="#0D9488")

    # ================================================================
    # ZONE 3: AGENTIC RETRIEVAL & REASONING PIPELINE (Middle-Center)
    # ================================================================
    draw_zone(ax, 4.45, 3.65, 9.05, 3.12, "3. AGENTIC RETRIEVAL & REASONING PIPELINE", "purple")

    # Top row (left -> right): Query Planner -> Hybrid Retriever -> Cross-Encoder Reranker
    draw_box(
        ax, 4.70, 5.38, 2.55, 1.02,
        "Query Planner",
        "Complexity check &\nsub-query decomposition",
        color_key="purple",
        step=3,
    )
    draw_box(
        ax, 7.68, 5.38, 2.70, 1.02,
        "Hybrid Retriever",
        "Dense + BM25 → RRF (k=60)\nIterative controller (≤3 hops)",
        color_key="purple",
        step=4,
    )
    draw_box(
        ax, 10.80, 5.38, 2.45, 1.02,
        "Cross-Encoder Reranker",
        "ms-marco-MiniLM-L-6-v2\nTop-20 → Top-10",
        color_key="purple",
        step=5,
    )

    # Bottom row (right -> left): Context Compressor -> Graph & Multi-Pass -> Self-RAG Validator
    draw_box(
        ax, 10.80, 3.92, 2.45, 1.02,
        "Context Compressor",
        "Extractive relevance filtering\nfor token budget",
        color_key="purple",
        step=6,
    )
    draw_box(
        ax, 7.68, 3.92, 2.70, 1.02,
        "Graph & Multi-Pass\nReasoner",
        "Entity graph + iterative\nfact synthesis",
        color_key="purple",
        step=7,
        title_size=8.8,
    )
    draw_box(
        ax, 4.70, 3.92, 2.55, 1.02,
        "Self-RAG Validator",
        "Faithfulness check &\nrefinement retry loop",
        color_key="purple",
        step=8,
    )

    # Pipeline arrows
    draw_arrow(ax, (3.86, 5.90), (4.66, 5.90), color="#7C3AED", label="/query", label_offset=(0.0, 0.22))
    draw_arrow(ax, (7.29, 5.90), (7.64, 5.90), color="#7C3AED")
    draw_arrow(ax, (10.42, 5.90), (10.76, 5.90), color="#7C3AED")
    draw_arrow(ax, (12.02, 5.34), (12.02, 4.98), color="#7C3AED")
    draw_arrow(ax, (10.76, 4.43), (10.42, 4.43), color="#7C3AED")
    draw_arrow(ax, (7.64, 4.43), (7.29, 4.43), color="#7C3AED")
    # Answer returns to FastAPI / SSE stream
    draw_arrow(ax, (4.66, 4.43), (3.86, 4.30), color="#2563EB", label="SSE", label_offset=(0.0, -0.22))
    # Indexes feed into Hybrid Retriever
    draw_arrow(ax, (11.20, 7.22), (9.20, 6.44), color="#0D9488", label="top-k lookup", label_offset=(0.15, 0.05))

    # ================================================================
    # ZONE 4: LLM PROVIDER ABSTRACTION (Right)
    # ================================================================
    draw_zone(ax, 13.85, 3.65, 3.60, 5.55, "4. LLM PROVIDER LAYER", "amber")

    draw_box(
        ax, 14.32, 7.80, 2.86, 0.96,
        "Unified LLMClient",
        "chat() & chat_json()\nNative JSON + fence fallback",
        color_key="amber",
    )
    draw_box(
        ax, 14.32, 6.25, 2.86, 1.10,
        "Gemini API (Default)",
        "Model: hydrogen\nSDK: google-genai (.env key)",
        color_key="amber",
    )
    draw_box(
        ax, 14.32, 4.98, 2.86, 0.90,
        "Vertex AI (Optional GCP)",
        "GCP_USE_VERTEX_AI=true\ngeminisprints26blr-3913",
        color_key="gcp",
        dashed=True,
        title_size=8.6,
    )
    draw_box(
        ax, 14.32, 3.88, 2.86, 0.84,
        "OpenRouter (Fallback)",
        "LLM_PROVIDER=openrouter",
        color_key="slate",
        dashed=True,
        title_size=8.6,
    )

    # Clean orthogonal bus on the left side of Zone 4 (no crossing over boxes)
    bus_x = 14.04
    ax.plot([14.28, bus_x, bus_x], [8.28, 8.28, 4.30], color="#94A3B8", linewidth=1.4, linestyle="--", zorder=4)
    draw_arrow(ax, (15.75, 7.76), (15.75, 7.39), color="#D97706")
    draw_arrow(ax, (bus_x, 5.43), (14.28, 5.43), color="#1A73E8", dashed=True)
    draw_arrow(ax, (bus_x, 4.30), (14.28, 4.30), color="#64748B", dashed=True)

    # LLM calls from Reasoning Pipeline
    draw_arrow(ax, (13.52, 5.95), (14.00, 8.28), color="#D97706", dashed=True, both=True, rad=-0.08)
    draw_arrow(ax, (13.52, 4.43), (14.28, 6.80), color="#D97706", dashed=True, both=True, rad=0.06)

    # ================================================================
    # ZONE 5: MLOPS, EVALUATION & OPTIONAL GCP (Bottom)
    # ================================================================
    draw_zone(ax, 0.55, 0.45, 16.90, 2.82, "5. EVALUATION, MLOPS & OPTIONAL GCP DEPLOYMENT", "green", pill_x_offset=3.95)

    # Left sub-card: Project 12 Retrieval Ablation
    draw_box(
        ax, 0.85, 0.78, 5.15, 1.98,
        "RAG Retrieval Ablation (Project 12)",
        "Dataset: BEIR (scifact, nfcorpus, fiqa) + offline smoke set\n"
        "Compares: BM25  vs  Dense  vs  Hybrid (RRF)  vs  Hybrid + Rerank\n"
        "Metrics: Recall@10, nDCG@10, MRR@10, p50/p95 Latency\n"
        "Stats: 95% Bootstrap CI + Paired t-test & Wilcoxon",
        color_key="green",
        title_size=9.4,
        sub_size=7.6,
    )

    # Middle sub-card: Project 14 MLflow & GitHub Actions
    draw_box(
        ax, 6.50, 0.78, 4.85, 1.98,
        "MLflow & GitHub Actions CI/CD (Project 14)",
        "MLflow: versions params, Recall@10, nDCG@10, artifacts\n"
        "CI Workflow: ruff lint + pytest + Recall@10 regression gate\n"
        "Scheduled Eval: weekly cron job + history.jsonl trend\n"
        "Exports latest_eval.json → /eval/latest & /metrics",
        color_key="green",
        title_size=9.4,
        sub_size=7.6,
    )

    # Right sub-card: Optional GCP
    draw_box(
        ax, 11.85, 0.78, 5.30, 1.98,
        "Optional GCP (GCP_ENABLED=true)",
        "Project: geminisprints26blr-3913  •  devstar3913@gcplab.me\n"
        "Cloud Run API + Cloud Run Scheduled Eval Job\n"
        "GCS Bucket: persists FAISS index, chunks & eval reports\n"
        "Secret Manager: stores GEMINI_API_KEY securely",
        color_key="gcp",
        dashed=True,
        title_size=9.4,
        sub_size=7.6,
    )

    # Connecting arrows in bottom zone
    draw_arrow(ax, (6.04, 1.77), (6.46, 1.77), color="#16A34A")
    draw_arrow(ax, (11.39, 1.77), (11.81, 1.77), color="#1A73E8", dashed=True, label="sync", label_offset=(0.0, 0.24))

    # Vertical links between Eval/MLOps and Serving/Index
    draw_arrow(ax, (2.32, 3.60), (2.32, 2.80), color="#16A34A", dashed=True, both=True, label="/metrics & /eval", label_offset=(0.82, 0.0))

    # Footer note
    ax.text(
        17.45,
        0.16,
        "Generated programmatically via generate_architecture_diagram.py  •  Dashed borders indicate optional components",
        ha="right",
        va="center",
        fontsize=7.5,
        color="#64748B",
    )

    plt.tight_layout(pad=0.35)
    fig.savefig(OUT_PATH, dpi=300, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clean architecture diagram -> {OUT_PATH}")


if __name__ == "__main__":
    build_diagram()
