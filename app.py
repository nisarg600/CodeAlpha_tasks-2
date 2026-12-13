"""
Optional Streamlit Web Interface for the FAQ Customer Support Chatbot.

Author: Nisarg Pawar
"""

import streamlit as st

__author__ = "Nisarg Pawar"
from chatbot import DEFAULT_THRESHOLD, FAQBot

st.set_page_config(
    page_title="SupportAI | Customer Support FAQ Chatbot",
    page_icon="🤖",
    layout="wide",
)

if "bot" not in st.session_state:
    st.session_state.bot = FAQBot()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I am your Customer Support FAQ Assistant. "
                "Ask me anything about orders, tracking, shipping, returns, payments, or your account."
            ),
        }
    ]

bot: FAQBot = st.session_state.bot

with st.sidebar:
    st.title("⚙️ Settings & Explorer")
    st.markdown(
        "Powered by **TF-IDF vectorization** (unigrams + bigrams) and **Cosine Similarity**."
    )

    threshold = st.slider(
        "Similarity Threshold",
        min_value=0.05,
        max_value=0.80,
        value=DEFAULT_THRESHOLD,
        step=0.05,
        help="Queries scoring below this threshold receive a fallback response with close suggestions.",
    )

    st.divider()
    st.subheader("💡 Example Queries")
    sample_queries = [
        "I forgot my password, what should I do?",
        "Where do I get help?",
        "Can I stop an order?",
        "What payment cards are accepted?",
        "What is the weather today in Tokyo?",
    ]
    for sq in sample_queries:
        if st.button(sq, key=f"btn_{sq}", use_container_width=True):
            st.session_state.preset_query = sq

    st.divider()
    selected_cat = st.selectbox(
        "Filter Knowledge Base by Category",
        ["All", *bot.get_categories()],
    )
    with st.expander("📚 Knowledge Base FAQs"):
        faqs = bot.list_faqs(None if selected_cat == "All" else selected_cat)
        for item in faqs:
            st.markdown(f"**[{item['id']}] {item['question']}**")
            st.caption(f"*{item['category']}* — {item['answer']}")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = st.session_state.messages[:1]
        st.rerun()

    st.divider()
    st.caption(f"Developed by **{__author__}** • CodeAlpha Project 2")


st.title("🤖 Customer Support FAQ Chatbot")
st.caption(
    f"TF-IDF & Cosine Similarity | {len(bot.faqs)} FAQs across {len(bot.get_categories())} categories | By {__author__}"
)


def _render_meta(meta: dict) -> None:
    if meta.get("is_match"):
        st.caption(
            f"🎯 **{meta['confidence']}** ({meta['score']:.2f}) | "
            f"`{meta['matched_id']}` • *{meta['category']}* | "
            f"Matched: *{meta['matched_question']}* | {meta.get('latency_ms', 0):.1f} ms"
        )
    else:
        st.caption(
            f"⚠️ No confident match (best score: **{meta['score']:.2f}** < threshold {threshold:.2f})"
        )
        suggestions = meta.get("suggestions") or []
        if suggestions:
            sug_text = " | ".join(
                f"{s['question']} ({s['score']:.2f})" for s in suggestions
            )
            st.caption(f"💡 Did you mean: {sug_text}")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "meta" in msg:
            _render_meta(msg["meta"])


user_query = st.chat_input(
    "Ask a question about orders, accounts, shipping, payments..."
)
if st.session_state.get("preset_query"):
    user_query = st.session_state.preset_query
    st.session_state.preset_query = None

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    response = bot.get_response(user_query, threshold=threshold)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response["answer"],
            "meta": response,
        }
    )

    with st.chat_message("assistant"):
        st.markdown(response["answer"])
        _render_meta(response)
