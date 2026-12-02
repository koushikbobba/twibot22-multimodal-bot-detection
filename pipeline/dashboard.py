"""Streamlit dashboard: live detections, running metrics, drill-down and offline results."""

import json
import re

import pandas as pd
import streamlit as st

from common.config import DATA_DIR, RESULTS_DIR, fused_threshold, nli_threshold
from common.db_adapter import id_to_uid, read_conversation_details, uid_to_id
from common.metrics import rule_fired, summarize_outcomes
from db import repository

LIVE_REFRESH_S = 2
CONVERSATIONS_REFRESH_S = 5
DEMO_PAIRING_NOTE = (
    "DECODE dialogue (demo pairing). TwiBot-22 has no conversations, so each DECODE dialogue is "
    "assigned to a replayed account to demonstrate the Stage-2 rule. It is not that account's real conversation."
)
MODE_NOTE = (
    "Live: tweet attention networks, fusion and NLI. From batch stores: RGCN graph scores "
    "(the model scores the whole graph in one pass) and the LightGBM half of the tweet module."
)
OFFLINE_IMAGES = {
    "Fusion v2": ["fusion_v2/fusion_v2_results.png", "fusion_v2/stacker_importance.png"],
    "Tweet module v13": ["tweet_module_v13/v13_confusion.png", "tweet_module_v13/v13_roc_curves_importance.png"],
    "RGCN v3": ["rgcn_v3/ablations.png"],
    "NLI (DECODE)": ["nli/decode_test_diagnostics.png"],
}
OFFLINE_TABLES = {
    "Fusion v2": "fusion_v2/fusion_test_results.csv",
    "Tweet module v13": "tweet_module_v13/v13_results_table.csv",
    "RGCN v3": "rgcn_v3_overall_metrics/overall_model_metrics.csv",
    "NLI (DECODE)": "nli_overall_metrics/overall_model_metrics.csv",
}


def format_metric(value, percent=True):
    if value is None:
        return "n/a"
    return f"{value:.1%}" if percent else f"{value:.3f}"


def parse_uid(raw):
    """Return a numeric account id from 'u123' or '123', or None if it is not one."""
    match = re.fullmatch(r"u?(\d{1,19})", (raw or "").strip())
    return int(match.group(1)) if match else None


def correct_mark(label, verdict):
    if label is None or verdict is None:
        return "-"
    return "correct" if label == verdict else "wrong"


def verdict_name(verdict):
    return {0: "human", 1: "bot"}.get(verdict, "undecided")


def label_name(label):
    return {0: "human", 1: "bot"}.get(label, "unknown")


@st.cache_data(ttl=LIVE_REFRESH_S - 0.1, show_spinner=False)
def load_live(fused_cut):
    return repository.get_live_snapshot(10, 25, fused_cut)


@st.cache_data(ttl=5, show_spinner=False)
def load_conversations():
    return repository.get_recent_conversations(25)


@st.cache_data(ttl=300, show_spinner=False)
def load_account_tweets(uid):
    frame = pd.read_parquet(DATA_DIR / "demo_tweets.parquet", filters=[("uid", "==", uid)])
    return frame.text.tolist()


@st.cache_resource(show_spinner="Loading the NLI model...")
def load_try_it_model():
    from common.models import load_nli

    return load_nli()


def score_typed_pair(premise, hypothesis):
    from common.models import score_nli

    tokenizer, model, device = load_try_it_model()
    return float(score_nli(tokenizer, model, device, [premise], [hypothesis])[0])


def recent_table(recent):
    return pd.DataFrame(
        [
            {
                "uid": id_to_uid(row["account_id"]),
                "RGCN": row["rgcn_score"],
                "Tweet": row["ai_text_score"],
                "Fusion": row["fusion_score"],
                "NLI": row["nli_score"],
                "Verdict": verdict_name(row["final_verdict"]),
                "True label": label_name(row["label"]),
                "Result": correct_mark(row["label"], row["final_verdict"]),
                "Mode": "graph-only fallback"
                if row["with_tweets"] and row["ai_text_score"] is None and row["rgcn_score"] is not None
                else ("with tweets" if row["with_tweets"] else "graph-only"),
            }
            for row in recent
        ],
        columns=["uid", "RGCN", "Tweet", "Fusion", "NLI", "Verdict", "True label", "Result", "Mode"],
    )


def metrics_table(summary):
    rows = []
    for name, key in (
        ("All, final rule", "all"),
        ("All, Stage 1 only", "stage1"),
        ("With tweets", "with_tweets"),
        ("Graph-only", "graph_only"),
    ):
        metrics = summary[key]
        rows.append(
            {
                "Accounts": name,
                "n": metrics["n"],
                "Accuracy": format_metric(metrics["accuracy"]),
                "Balanced accuracy": format_metric(metrics["balanced_accuracy"]),
                "Macro-F1": format_metric(metrics["macro_f1"], percent=False),
                "Bot recall": format_metric(metrics["bot_recall"]),
                "Human recall": format_metric(metrics["human_recall"]),
            }
        )
    return pd.DataFrame(rows)


def confusion_table(metrics):
    return pd.DataFrame(
        {"Predicted human": [metrics["tn"], metrics["fn"]], "Predicted bot": [metrics["fp"], metrics["tp"]]},
        index=["True human", "True bot"],
    )


def render_live(fused_cut, nli_cut):
    live = load_live(fused_cut)
    summary = summarize_outcomes(live["outcomes"])

    columns = st.columns(5)
    columns[0].metric("Processed", f"{summary['processed']:,}")
    columns[1].metric("Bots", f"{summary['bots']:,}")
    columns[2].metric("Humans", f"{summary['humans']:,}")
    columns[3].metric("Degraded", f"{summary['degraded']:,}", help="Tweet score did not arrive in time; decided graph-only.")
    columns[4].metric("Rows/sec", f"{live['throughput']:.1f}", help="Detection rows written in the last 10 seconds.")

    st.subheader("Latest detections")
    if live["recent"]:
        st.dataframe(recent_table(live["recent"]), hide_index=True, width="stretch")
    else:
        st.info("No detections yet. Start the pipeline with: python pipeline/run_all.py")

    st.subheader("Running metrics against the true labels")
    st.caption(f"Each account's latest verdict. Fused threshold {fused_cut}; NLI threshold {nli_cut:.2f}.")
    st.caption(
        "Stage 2 flags here come from demo-paired DECODE dialogues, which say nothing about the account "
        "they are paired with. Compare \"All, Stage 1 only\" with the report's numbers."
    )
    st.dataframe(metrics_table(summary), hide_index=True, width="stretch")
    st.markdown("**Confusion matrix (all accounts)**")
    st.dataframe(confusion_table(summary["all"]), width="stretch")


def render_drilldown(fused_cut, nli_cut):
    raw = st.text_input("Account id", placeholder="u1153736660187844608", key="drilldown_uid")
    if not raw:
        st.caption("Enter an id from the live table.")
        return
    account_id = parse_uid(raw)
    if account_id is None:
        st.error("That is not a valid account id. Use a form like u1153736660187844608.")
        return
    account = repository.get_account(account_id)
    if account is None:
        st.warning(f"Account {id_to_uid(account_id)} has not been replayed yet.")
        return

    history = repository.get_detection_history(account_id)
    if not history:
        st.warning("This account has no detection yet.")
        return
    latest = history[0]

    columns = st.columns(5)
    columns[0].metric("Verdict", verdict_name(latest["final_verdict"]))
    columns[1].metric("True label", label_name(account.label))
    columns[2].metric("RGCN", format_metric(latest["rgcn_score"], percent=False))
    columns[3].metric("Tweet", format_metric(latest["ai_text_score"], percent=False))
    columns[4].metric("Fusion", format_metric(latest["fusion_score"], percent=False))
    st.write(f"**Rule:** {rule_fired(latest['fusion_score'], latest['nli_score'], latest['final_verdict'], fused_cut, nli_cut)}")
    if latest["nli_score"] is not None:
        st.write(f"**NLI score:** {latest['nli_score']:.3f} ({DEMO_PAIRING_NOTE})")
    if (account.features or {}).get("has_tweets") and latest["ai_text_score"] is None:
        st.warning("Graph-only fallback: the tweet score had not arrived when this was decided.")

    st.markdown("**Detection history (newest first, append-only)**")
    st.dataframe(
        pd.DataFrame(history).assign(final_verdict=lambda f: f.final_verdict.map(verdict_name)).drop(columns=["id"]).rename(
            columns={
                "rgcn_score": "RGCN", "ai_text_score": "Tweet", "fusion_score": "Fusion", "nli_score": "NLI",
                "conversation_id": "Conversation", "final_verdict": "Verdict", "timestamp": "Time",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    tweets = load_account_tweets(id_to_uid(account_id))
    st.markdown(f"**Tweets ({len(tweets)})**")
    if tweets:
        st.dataframe(pd.DataFrame({"Tweet": tweets}), hide_index=True, width="stretch")
    else:
        st.caption("This account has no tweets in the demo data.")


def render_conversations(nli_cut):
    st.info(DEMO_PAIRING_NOTE)
    conversations = load_conversations()
    if not conversations:
        st.caption("No conversations have been scored yet.")
        return

    details = read_conversation_details()
    summary = pd.DataFrame(
        [
            {
                "Conversation": row["id"],
                "Linked account": id_to_uid(row["linked_account_id"]) if row["linked_account_id"] else "-",
                "Max contradiction": row["nli_score"],
                "Fires Stage 2": "-" if row["nli_score"] is None else ("yes" if row["nli_score"] >= nli_cut else "no"),
                "Account verdict": verdict_name(row["final_verdict"]),
                "Type": "DECODE dialogue (demo pairing)",
            }
            for row in conversations
        ]
    )
    st.dataframe(summary, hide_index=True, width="stretch")

    chosen = st.selectbox("Inspect a conversation", [row["id"] for row in conversations], key="conversation_choice")
    entry = details.get(chosen)
    if entry:
        st.markdown(f"**Pair scores, DECODE record {entry.get('record_id')}**")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Earlier message": p["premise"], "Later message": p["hypothesis"], "Contradiction": p["score"]}
                    for p in entry.get("pairs", [])
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("Per-pair scores are only kept on the machine that ran this conversation. Stored messages:")
        messages = repository.get_messages_for_conversation(chosen)
        st.dataframe(pd.DataFrame({"Message": [m.text for m in messages]}), hide_index=True, width="stretch")


def render_try_it(nli_cut):
    st.caption("Runs the NLI model live on your text. Both messages should come from the same speaker.")
    with st.form("try_it"):
        premise = st.text_area("Earlier message", placeholder="I have never left my home town.", max_chars=2000)
        hypothesis = st.text_area("Later message", placeholder="I loved living in Paris for ten years.", max_chars=2000)
        submitted = st.form_submit_button("Check for contradiction")
    if submitted:
        if not premise.strip() or not hypothesis.strip():
            st.session_state.pop("try_it_score", None)
            st.warning("Please enter both messages.")
        else:
            st.session_state["try_it_score"] = score_typed_pair(premise.strip(), hypothesis.strip())

    # Kept in session state so the result survives reruns from other panels.
    score = st.session_state.get("try_it_score")
    if score is None:
        return
    st.metric("Contradiction probability", f"{score:.3f}")
    if score >= nli_cut:
        st.error(f"Contradiction: at or above the threshold of {nli_cut:.2f}. This would fire the Stage-2 rule.")
    else:
        st.success(f"No contradiction: below the threshold of {nli_cut:.2f}.")


def render_offline():
    st.caption("Training-time test-set metrics for each module. These do not change during the live demo.")
    batch_metrics = RESULTS_DIR / "batch_metrics.json"
    if batch_metrics.exists():
        with open(batch_metrics, encoding="utf-8") as f:
            metrics = json.load(f)
        st.markdown("**Full test set (`batch_score.py`, same code as the live pipeline)**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Accounts": name,
                        "n": values["n"],
                        "AUC": format_metric(values.get("auc"), percent=False),
                        "Accuracy": format_metric(values["accuracy"]),
                        "Macro-F1": format_metric(values["macro_f1"], percent=False),
                        "Bot recall": format_metric(values["bot_recall"]),
                    }
                    for name, values in metrics["splits"].items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    for name, tab in zip(OFFLINE_IMAGES, st.tabs(list(OFFLINE_IMAGES))):
        with tab:
            table = RESULTS_DIR / OFFLINE_TABLES[name]
            if table.exists():
                st.dataframe(pd.read_csv(table), hide_index=True, width="stretch")
            for image in OFFLINE_IMAGES[name]:
                path = RESULTS_DIR / image
                if path.exists():
                    st.image(str(path), width="stretch")


def database_guard(render, *args):
    try:
        render(*args)
    except repository.DATABASE_ERRORS as error:
        st.error("Cannot reach the database, retrying. Check that the Supabase project is running.")
        st.caption(str(error).splitlines()[0])


def main():
    st.set_page_config(page_title="Bot Detection, Team 195", layout="wide")
    st.title("Real-time bot detection")
    st.caption(MODE_NOTE)

    fused_cut = fused_threshold()
    nli_cut, _ = nli_threshold()

    # Fragments refresh only their own panel, so typing and results elsewhere are not disturbed.
    auto = st.sidebar.toggle("Auto-refresh", value=True, help="Live panel every 2 s, conversations every 5 s.")
    live_panel = st.fragment(lambda: database_guard(render_live, fused_cut, nli_cut), run_every=LIVE_REFRESH_S if auto else None)
    conversation_panel = st.fragment(
        lambda: database_guard(render_conversations, nli_cut), run_every=CONVERSATIONS_REFRESH_S if auto else None
    )

    tabs = st.tabs(["Live", "Account drill-down", "Conversations", "Try it", "Offline evaluation"])
    with tabs[0]:
        live_panel()
    with tabs[1]:
        database_guard(render_drilldown, fused_cut, nli_cut)
    with tabs[2]:
        conversation_panel()
    with tabs[3]:
        render_try_it(nli_cut)
    with tabs[4]:
        render_offline()


if __name__ == "__main__":
    main()
