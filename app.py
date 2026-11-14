import streamlit as st
import json
from chatbot import FAQBot, load_faqs

# Page configuration
st.set_page_config(
    page_title="FAQ Assistant | Customer Support Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Initialize chatbot in session state
if "bot" not in st.session_state:
    st.session_state.bot = FAQBot()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your Customer Support FAQ Assistant. How can I help you today?"}
    ]

# Sidebar configuration
with st.sidebar:
    st.title("⚙️ Settings & Info")
    st.markdown("This chatbot uses **TF-IDF vectorization** and **Cosine Similarity** to match your queries against the knowledge base.")

    # Threshold slider
    threshold = st.slider(
        "Similarity Threshold",
        min_value=0.05,
        max_value=0.80,
        value=0.20,
        step=0.05,
        help="Questions scoring below this cosine similarity threshold will receive the fallback response."
    )

    st.divider()
    st.subheader("💡 Example Queries")
    sample_queries = [
        "How do I reset my password?",
        "Where do I get help?",
        "Can I stop an order?",
        "What payment methods are supported?",
        "What is the weather in Paris?" # Out-of-domain
    ]
    for sq in sample_queries:
        if st.button(sq, key=f"btn_{sq}"):
            st.session_state.preset_query = sq

    st.divider()
    with st.expander("📚 View All FAQs in Knowledge Base"):
        faqs = load_faqs()
        for idx, item in enumerate(faqs, 1):
            st.markdown(f"**{idx}. {item['question']}**")
            st.caption(item["answer"])

# Main Header
st.title("🤖 Customer Support FAQ Chatbot")
st.caption("Powered by TF-IDF & Cosine Similarity | CodeAlpha Internship Project")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "meta" in msg:
            meta = msg["meta"]
            if meta.get("is_match"):
                st.caption(f"🎯 Matched FAQ: *{meta['matched_question']}* | Similarity Score: **{meta['score']:.2f}**")
            else:
                st.caption(f"⚠️ Similarity Score: **{meta['score']:.2f}** (Below threshold {threshold:.2f})")

# Determine query input
user_query = st.chat_input("Ask a question about orders, accounts, shipping, payments...")
if "preset_query" in st.session_state and st.session_state.preset_query:
    user_query = st.session_state.preset_query
    st.session_state.preset_query = None

# Handle user query
if user_query:
    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Compute response
    response = st.session_state.bot.get_response(user_query, threshold=threshold)

    # Append assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": response["answer"],
        "meta": response
    })

    with st.chat_message("assistant"):
        st.markdown(response["answer"])
        if response["is_match"]:
            st.caption(f"🎯 Matched FAQ: *{response['matched_question']}* | Similarity Score: **{response['score']:.2f}**")
        else:
            st.caption(f"⚠️ Similarity Score: **{response['score']:.2f}** (Below threshold {threshold:.2f})")
