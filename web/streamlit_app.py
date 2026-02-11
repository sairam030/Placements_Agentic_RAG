"""Streamlit chatbot interface for Placement RAG Agent."""

import os
import sys
import time
import json

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

st.set_page_config(page_title="Placement RAG Assistant", layout="wide")

# Import agent after streamlit config
from agent.orchestrator import create_agent


@st.cache_resource
def load_agent():
    """Load and cache the placement agent."""
    return create_agent(use_llm=True)


@st.cache_resource
def load_linkedin_tool():
    """Load LinkedIn tool (separate cache so agent works even if LinkedIn fails)."""
    try:
        from tools.linkedin_tool import LinkedInTool
        tool = LinkedInTool(college_name="Manipal School of Information Science")
        if tool.client is not None:
            return tool
    except Exception as e:
        pass
    return None


# Load agent
agent = load_agent()
companies_list = agent.get_companies()
linkedin_tool = load_linkedin_tool()

# ── Sidebar ──────────────────────────────────────────────────────────
st.sidebar.header("🎓 Placement Assistant")

mode = st.sidebar.radio(
    "Mode:",
    ["💬 Chat (RAG)", "🔗 LinkedIn Alumni", "🏢 LinkedIn Company"],
    index=0
)

st.sidebar.markdown("---")

if mode == "💬 Chat (RAG)":
    st.sidebar.header("⚙️ Query Options")
    show_debug = st.sidebar.checkbox("Show Debug Info", value=False)
    show_retrieved = st.sidebar.checkbox("Show Retrieved Data", value=True)
    show_linkedin = st.sidebar.checkbox("Also fetch LinkedIn data", value=True)

    st.sidebar.markdown("---")
    st.sidebar.header("🏢 Filter by Company")
    company_filter = st.sidebar.selectbox(
        "Select Company (optional)",
        options=["(none)"] + sorted(companies_list),
        index=0
    )
    if company_filter == "(none)":
        company_filter = None

    st.sidebar.markdown("---")
    st.sidebar.header("💡 Example Queries")

    example_queries = [
        "What is the selection process for Dell?",
        "Companies hiring in Bangalore",
        "Stipend offered by Intel",
        "Skills required for data science roles",
        "Compare Dell and Bosch",
        "List companies with stipend > 40000",
        "Find alumni at Google",
        "Connect with people at Microsoft",
    ]

    for eq in example_queries:
        if st.sidebar.button(eq, key=f"ex_{eq[:20]}", use_container_width=True):
            st.session_state.query_input = eq

    st.sidebar.markdown("---")
    st.sidebar.header("📊 Stats")
    st.sidebar.write(f"Companies in DB: **{len(companies_list)}**")
    linkedin_status = "✅ Connected" if linkedin_tool else "❌ Not configured"
    st.sidebar.write(f"LinkedIn: **{linkedin_status}**")

# ── Main Area ────────────────────────────────────────────────────────

if mode == "💬 Chat (RAG)":
    st.title("🎓 Placement RAG Assistant")

    default_query = st.session_state.get("query_input", "")
    query = st.text_input(
        "Enter your question about placements/internships",
        value=default_query,
        placeholder="e.g. What is the selection process for Dell?  /  Find alumni at Intel"
    )

    if "query_input" in st.session_state:
        del st.session_state.query_input

    submit = st.button("🔍 Ask", type="primary")

    if submit and query.strip():
        actual_query = query.strip()
        if company_filter and company_filter.lower() not in actual_query.lower():
            actual_query = f"{actual_query} for {company_filter}"

        with st.spinner("🔄 Retrieving and generating answer..."):
            start_time = time.time()

            try:
                response = agent.query(actual_query, verbose=False)
                elapsed = time.time() - start_time

                # Display answer
                st.subheader("📝 Answer")
                st.markdown(response.answer)

                # Confidence indicator
                conf = response.feedback.confidence_score

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Confidence", f"{conf:.0%}")
                with col2:
                    st.metric("Time", f"{elapsed:.2f}s")
                with col3:
                    st.metric("Intent", response.plan.intent)
                with col4:
                    st.metric("Retries", response.retries)

                # ── Auto LinkedIn enrichment ──────────────────────
                detected_companies = response.plan.companies_mentioned
                if show_linkedin and linkedin_tool and detected_companies:
                    st.markdown("---")
                    st.subheader("🔗 LinkedIn Intelligence")

                    for comp in detected_companies[:3]:  # cap at 3 companies
                        with st.expander(f"🏢 {comp.title()} – LinkedIn", expanded=True):
                            tab_info, tab_alumni = st.tabs(["Company Info", "Alumni"])

                            with tab_info:
                                with st.spinner(f"Fetching LinkedIn data for {comp}…"):
                                    info_result = linkedin_tool.execute(
                                        query=comp, action="get_company_info", company=comp
                                    )
                                if info_result.success and info_result.data:
                                    d = info_result.data
                                    c1, c2, c3 = st.columns(3)
                                    c1.metric("Industry", d.get("industry", "N/A"))
                                    c2.metric("Size", str(d.get("size", "N/A")))
                                    c3.metric("Founded", str(d.get("founded", "N/A")))
                                    st.write(f"**HQ:** {d.get('headquarters', 'N/A')}")
                                    if d.get("website") and d["website"] != "N/A":
                                        st.write(f"**Website:** {d['website']}")
                                    if d.get("tagline") and d["tagline"] != "N/A":
                                        st.caption(d["tagline"])
                                    if d.get("about") and d["about"] != "N/A":
                                        st.write(d["about"][:500])
                                    if d.get("specialties"):
                                        st.write(f"**Specialties:** {', '.join(d['specialties'][:8])}")
                                    if d.get("linkedin_url") and d["linkedin_url"] != "N/A":
                                        st.link_button("View on LinkedIn", d["linkedin_url"])
                                else:
                                    st.info("No LinkedIn company data available")

                            with tab_alumni:
                                with st.spinner(f"Searching Manipal alumni at {comp}…"):
                                    alumni_result = linkedin_tool.execute(
                                        query=comp, action="search_alumni", company=comp, limit=5
                                    )
                                if alumni_result.success and alumni_result.data:
                                    profiles = alumni_result.data.get("profiles", [])
                                    total = alumni_result.data.get("total_found", 0)
                                    if total > 0:
                                        st.success(f"Found **{total}** Manipal alumni at {comp.title()}")
                                        for i, p in enumerate(profiles, 1):
                                            st.markdown(
                                                f"**{i}. {p['name']}**  \n"
                                                f"📌 {p['headline']}  \n"
                                                f"📍 {p['location']}"
                                            )
                                            if p.get("profile_url"):
                                                st.link_button(
                                                    f"View {p['name']}'s profile",
                                                    p["profile_url"],
                                                    key=f"li_{comp}_{i}"
                                                )
                                            st.markdown("---")
                                    else:
                                        st.info(f"No Manipal alumni found at {comp.title()}")
                                else:
                                    st.info(f"Could not search alumni: {alumni_result.message}")

                # Debug info
                if show_debug:
                    st.subheader("🔍 Debug Info")
                    with st.expander("Query Plan", expanded=False):
                        st.json({
                            "intent": response.plan.intent,
                            "tools": [t.get("tool") for t in response.plan.tools_to_use],
                            "companies_detected": response.plan.companies_mentioned,
                            "attributes": response.plan.attributes_requested,
                            "reasoning": response.plan.reasoning
                        })
                    with st.expander("Critic Feedback", expanded=False):
                        st.json({
                            "is_complete": response.feedback.is_complete,
                            "is_relevant": response.feedback.is_relevant,
                            "confidence": response.feedback.confidence_score,
                            "reasoning": response.feedback.reasoning,
                            "missing_info": response.feedback.missing_info
                        })

                # Retrieved data
                if show_retrieved and response.execution.enriched_results:
                    st.subheader(f"📚 Retrieved Data ({len(response.execution.enriched_results)} companies)")
                    for company_name, data in response.execution.enriched_results.items():
                        with st.expander(f"🏢 {company_name.upper()}", expanded=False):
                            facts = data.get("facts", [])
                            if facts:
                                st.markdown("**📋 Roles & Facts:**")
                                for fact in facts:
                                    if isinstance(fact, dict):
                                        role = fact.get('role', fact.get('role_title', 'N/A'))
                                        stipend = fact.get('stipend', fact.get('stipend_salary', {}))
                                        if isinstance(stipend, dict) and stipend.get('amount'):
                                            st.write(f"• **{role}**: ₹{stipend.get('amount')}/month")
                                        else:
                                            st.write(f"• **{role}**")
                                        location = fact.get('location', [])
                                        if location:
                                            loc_str = ', '.join(location) if isinstance(location, list) else location
                                            st.caption(f"  📍 Location: {loc_str}")
                                        elig = fact.get('eligibility', {})
                                        if isinstance(elig, dict):
                                            cgpa = elig.get('cgpa_pg') or elig.get('cgpa_ug')
                                            if cgpa:
                                                st.caption(f"  📚 Min CGPA: {cgpa}")

                            semantic = data.get("semantic", {})
                            if semantic.get("interview_process"):
                                st.markdown("**🎯 Interview Process:**")
                                st.info(semantic["interview_process"][:800])
                            if semantic.get("skills_required"):
                                st.markdown("**🛠️ Skills Required:**")
                                st.info(semantic["skills_required"][:600])

                # Tool results
                if show_retrieved:
                    for tool_result in response.execution.tool_results:
                        if tool_result.success and tool_result.data:
                            if "results" in tool_result.data or "companies" in tool_result.data:
                                with st.expander(f"📊 {tool_result.tool_name} Results", expanded=False):
                                    if "companies" in tool_result.data:
                                        st.write(f"Found {len(tool_result.data['companies'])} companies")
                                        st.write(", ".join(tool_result.data["companies"][:20]))
                                    if "results" in tool_result.data:
                                        st.write(f"Found {len(tool_result.data['results'])} results")
                                        for r in tool_result.data["results"][:10]:
                                            if isinstance(r, dict):
                                                st.write(f"• {r.get('company', 'N/A')} - {r.get('role', r.get('role_title', ''))}")

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("Please try rephrasing your question or check if the company name is correct.")

    else:
        st.info("💡 Enter a query above and press **Ask** to get started.")
        st.markdown("---")
        st.subheader("📊 Database Overview")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Companies", len(companies_list))
        with col2:
            st.metric("Query Types", "5 (Facts, Semantic, Hybrid, Compare, LinkedIn)")
        with col3:
            st.metric("LinkedIn", "✅" if linkedin_tool else "❌")
        st.markdown("### 🏢 Available Companies")
        st.write(", ".join(sorted(companies_list)))


# ── LinkedIn Alumni Page ─────────────────────────────────────────────
elif mode == "🔗 LinkedIn Alumni":
    st.title("🔗 Find Manipal Alumni at Companies")

    if not linkedin_tool:
        st.error("❌ LinkedIn is not configured. Add LINKEDIN_COOKIE and LINKEDIN_JSESSIONID to your .env file.")
        st.stop()

    col1, col2 = st.columns([3, 1])
    with col1:
        company = st.text_input("Company name:", placeholder="e.g. Google, Intel, Microsoft")
    with col2:
        limit = st.number_input("Max results:", min_value=1, max_value=20, value=10)

    if st.button("🔍 Search Alumni", type="primary") and company:
        with st.spinner(f"Searching for Manipal alumni at {company}…"):
            result = linkedin_tool.execute(query=company, action="search_alumni", company=company, limit=limit)

        if result.success and result.data:
            profiles = result.data.get("profiles", [])
            total = result.data.get("total_found", 0)

            if total > 0:
                st.success(f"✅ Found **{total}** verified Manipal alumni at **{company.title()}**")

                for i, p in enumerate(profiles, 1):
                    with st.container():
                        c1, c2 = st.columns([3, 1])
                        with c1:
                            st.markdown(f"### {i}. {p['name']}")
                            st.write(f"**Headline:** {p['headline']}")
                            st.write(f"**Location:** {p['location']}")
                        with c2:
                            if p.get("profile_url"):
                                st.link_button("🔗 View Profile", p["profile_url"], use_container_width=True)
                        st.markdown("---")
            else:
                st.warning(f"No Manipal alumni found at {company}. Try a different spelling.")
        else:
            st.error(f"Search failed: {result.message}")


# ── LinkedIn Company Page ────────────────────────────────────────────
elif mode == "🏢 LinkedIn Company":
    st.title("🏢 Company Intelligence from LinkedIn")

    if not linkedin_tool:
        st.error("❌ LinkedIn is not configured. Add LINKEDIN_COOKIE and LINKEDIN_JSESSIONID to your .env file.")
        st.stop()

    company = st.text_input("Company name:", placeholder="e.g. Google, Intel, Microsoft")

    if st.button("🔍 Get Company Info", type="primary") and company:
        with st.spinner(f"Fetching LinkedIn data for {company}…"):
            result = linkedin_tool.execute(query=company, action="get_company_info", company=company)

        if result.success and result.data:
            d = result.data
            st.success(f"✅ {d.get('name', company)}")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Industry", d.get("industry", "N/A"))
            c2.metric("Employees", str(d.get("size", "N/A")))
            c3.metric("Founded", str(d.get("founded", "N/A")))
            c4.metric("Type", d.get("company_type", "N/A"))

            st.markdown("---")

            col_l, col_r = st.columns(2)
            with col_l:
                st.write(f"**Headquarters:** {d.get('headquarters', 'N/A')}")
                if d.get("website") and d["website"] != "N/A":
                    st.write(f"**Website:** {d['website']}")
                if d.get("linkedin_url") and d["linkedin_url"] != "N/A":
                    st.link_button("View on LinkedIn", d["linkedin_url"])
            with col_r:
                if d.get("tagline") and d["tagline"] != "N/A":
                    st.info(f"*{d['tagline']}*")

            if d.get("about") and d["about"] != "N/A":
                st.subheader("About")
                st.write(d["about"][:1000])

            if d.get("specialties"):
                st.subheader("Specialties")
                cols = st.columns(4)
                for idx, spec in enumerate(d["specialties"][:12]):
                    cols[idx % 4].write(f"• {spec}")

            # Also show alumni
            st.markdown("---")
            st.subheader(f"🎓 Manipal Alumni at {d.get('name', company)}")
            with st.spinner("Searching alumni…"):
                alumni_res = linkedin_tool.execute(query=company, action="search_alumni", company=company, limit=5)

            if alumni_res.success and alumni_res.data:
                profiles = alumni_res.data.get("profiles", [])
                if profiles:
                    st.write(f"Found **{len(profiles)}** alumni:")
                    for i, p in enumerate(profiles, 1):
                        st.markdown(
                            f"**{i}. {p['name']}** – {p['headline']}  \n"
                            f"📍 {p['location']}"
                        )
                        if p.get("profile_url"):
                            st.link_button(f"View profile", p["profile_url"], key=f"comp_li_{i}")
                else:
                    st.info("No Manipal alumni found at this company")
            else:
                st.info("Could not search alumni")
        else:
            st.error(f"Failed: {result.message}")


st.markdown("---")
st.caption("🎓 Placement RAG Assistant • Built with Streamlit & LLM • LinkedIn Integration")
