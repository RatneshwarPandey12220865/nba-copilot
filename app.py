"""Demo: streamlit run app.py"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd
import streamlit as st
from langgraph.types import Command

from nba.agent import build, resources
from nba.config import LLM_MODEL
from nba.data import FEATURES, synthetic_profile
from nba.recommend import next_best_action, rank_cards

st.set_page_config(page_title="Next best action copilot", page_icon=":material/credit_card:", layout="wide")


@st.cache_resource(show_spinner="Loading models")
def load():
    return resources(), build()


@st.cache_data(show_spinner="Scoring customers")
def worklist():
    m, customers, _ = load()[0]
    p = m["clf"].predict_proba(customers[FEATURES])[:, 1]
    rows = []
    for (cid, r), prob in zip(customers.iterrows(), p):
        prof = synthetic_profile(cid, r.spend_180)
        n = next_best_action(prof, prob, r.spend_cv)
        rows.append(dict(customer_id=int(cid), company=prof["company"], sector=prof["sector"], action=n["action"], card=n["product"],
                         chance_of_order=prob, est_value=n["net_value"], priority=n["priority"]))
    return pd.DataFrame(rows).sort_values("priority", ascending=False, ignore_index=True)


(_, customers, rag), app = load()
work = worklist()

st.title("Next best action copilot")
st.caption("Order history is real (UCI Online Retail II). Company names, contacts, total spend and spend mix are synthetic. "
           "This is an independent portfolio project, not affiliated with American Express. Nothing is ever emailed.")

with st.sidebar:
    st.header("Filter")
    sector = st.selectbox("Sector", ["All", *sorted(work.sector.unique())])
    action = st.segmented_control("Action", ["pitch", "nurture"], default="pitch")
    st.caption(f"Model: {LLM_MODEL}")

view = work[((sector == "All") | (work.sector == sector)) & ((action is None) | (work.action == action))].head(200).reset_index(drop=True)
st.subheader("Who to contact first")
event = st.dataframe(view, hide_index=True, height=260, on_select="rerun", selection_mode="single-row", column_config={
    "customer_id": "Customer", "company": "Company (synthetic)", "sector": "Sector", "action": None, "card": "Recommended card",
    "chance_of_order": st.column_config.ProgressColumn("Chance of order", min_value=0, max_value=1, format="percent"),
    "est_value": st.column_config.NumberColumn("Yearly value", format="$%d"),
    "priority": st.column_config.NumberColumn("Priority", format="%d")})
if view.empty:
    st.stop()
cid = int(view.customer_id[event.selection.rows[0] if event.selection.rows else 0])
row, prof = customers.loc[cid], synthetic_profile(cid, customers.loc[cid].spend_180)

left, right = st.columns([2, 3])
with left.container(border=True, height="stretch"):
    st.subheader(prof["company"])
    st.markdown(f":gray-badge[Synthetic profile] {prof['sector']}")
    with st.container(horizontal=True):
        st.metric("Orders, last 180 days", int(row.orders_180))
        st.metric("Spend, last 180 days", f"£{row.spend_180:,.0f}")
        st.metric("Days since last order", int(row.recency))
    st.caption(f"Assumed total card spend: ${prof['annual_spend_usd']:,.0f} a year. Travel brand: {prof['travel_brand']}. "
               f"Prefers {prof['reward_preference']}.")
with right.container(border=True, height="stretch"):
    st.subheader("Why this card")
    ranked = pd.DataFrame(rank_cards(prof)[:4])
    st.dataframe(ranked[["product", "net_value", "rewards", "credits", "fee"]], hide_index=True, column_config={
        "product": "Card", **{k: st.column_config.NumberColumn(v, format="$%d") for k, v in
                              dict(net_value="Net value", rewards="Rewards", credits="Credits", fee="Fee").items()}})
    st.caption("Net value = rewards + half of the fitting credits - annual fee. Point values are assumptions, see config.py.")

if st.session_state.get("customer") != cid:
    st.session_state.update(customer=cid, result=None, decision=None)

if st.button("Draft outreach", type="primary", icon=":material/edit:"):
    st.session_state.thread = {"configurable": {"thread_id": str(uuid.uuid4())}}
    with st.spinner("Drafting and checking. A local model on a CPU can take a minute or two."):
        try:
            st.session_state.result = app.invoke({"customer_id": cid}, st.session_state.thread)
            st.session_state.decision = None
        except Exception as e:  # most often: the LLM server is not running
            st.error(f"The language model call failed. Is Ollama running? ({type(e).__name__})")

res = st.session_state.get("result")
if res and res.get("status") == "nurture":
    st.info("The chance of an order is low, so the recommended action is to nurture, not to pitch a card.")
elif res:
    a, b = st.columns(2)
    with a.container(border=True):
        st.subheader("Draft for review")
        st.markdown(f"**To:** {res['email']['to']}  \n**Subject:** {res['email']['subject']}")
        body = st.text_area("Email", res["email"]["body"], height=300, disabled=bool(st.session_state.decision))
        if st.session_state.decision:
            st.success(f"Marked as {st.session_state.decision}. Saved locally, not sent.")
        else:
            with st.container(horizontal=True):
                ok = st.button("Approve", type="primary", icon=":material/check:")
                no = st.button("Reject", icon=":material/close:")
            if ok or no:
                out = app.invoke(Command(resume=dict(approved=ok, approver="demo user", body=body)), st.session_state.thread)
                st.session_state.decision = out["status"]
                st.rerun()
    with b.container(border=True):
        st.subheader("Claim check")
        for f in res["flags"]:
            st.warning(f, icon=":material/shield:")
        for c in res["checks"]:
            if c["ok"]:
                src = rag.by_id[c["source"]]
                st.markdown(f":green-badge[Supported] {c['text'].replace('$', chr(92) + '$')} [{src['title']}]({src['source_url']})")
            else:
                st.markdown(f":red-badge[Blocked] {c['text'].replace('$', chr(92) + '$')} :gray[{c['reason']}]")
        st.caption("Blocked sentences are not in the draft. Edits you make by hand are not re-checked.")
