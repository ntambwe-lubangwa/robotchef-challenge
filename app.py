"""
Robotic Chef Platform - Multi-Agent AI System
===============================================
Session 5: The Challenge - Agent-to-Agent (A2A) Integration

This Streamlit app integrates two AI agents:
- Agent 1: Food Analysis Agent (analyses dishes using Recipe MCP Server)
- Agent 2: Robotics Agent (designs robots using Robotics MCP Server)

All LLM calls go through llm_client (local LLM service via requests).

Run with:
    streamlit run app.py
"""

import streamlit as st
import asyncio
import os
from dotenv import load_dotenv

from agents import run_robotic_chef_pipeline
import llm_client

load_dotenv()

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Robotic Chef Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("How It Works")
    st.markdown(
        """
        This platform demonstrates **Agent-to-Agent (A2A)** communication
        between two specialised AI agents:

        **1. Food Analysis Agent**
        - Connects to the Recipe MCP Server
        - Analyses the dish: ingredients, techniques, equipment, safety
        - Produces a structured task specification

        **2. Robotics Designer Agent**
        - Receives the task specification from Agent 1
        - Connects to the Robotics MCP Server
        - Searches component databases
        - Designs a complete robotic cooking platform

        The output of Agent 1 flows directly into Agent 2 -- this is
        the A2A pattern in action.
        """
    )

    st.divider()
    st.header("Example Dishes to Try")
    st.markdown(
        """
        - Pasta Carbonara
        - Cheese Souffle
        - Sushi Rolls
        - Pizza Margherita
        - Beef Stir-Fry
        - Chocolate Cake
        - Fish and Chips
        - Pad Thai
        - French Omelette
        - Artisan Bread
        - Lentil Curry
        - Bean Chili
        - Tofu Rice Bowl
        """
    )

    st.divider()
    st.caption(
        "AI Workshop - Session 5: The Challenge\n\n"
        "University of Hertfordshire"
    )

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title("Robotic Chef Platform")
st.markdown("### Agent-to-Agent Multi-Agent System")
st.markdown(
    """
    Enter your meal planning requirements below and the system will:
    1. **Analyse and select** a suitable meal using the Food Analysis Agent
    2. **Design** a custom robotic platform using the Robotics Agent

    The Food Analysis Agent's output is automatically passed to the Robotics Agent
    as a structured task specification -- demonstrating A2A communication.
    """
)

# ---------------------------------------------------------------------------
# Check for LLM service connectivity
# ---------------------------------------------------------------------------

llm_url = os.getenv("LLM_SERVICE_URL", "http://localhost:8000")
llm_token = os.getenv("LLM_API_TOKEN", "")

if not llm_token or llm_token == "your-token-here":
    st.warning(
        "**LLM API token not configured.** "
        "Please create a `.env` file in the session5 directory with:\n\n"
        "```\nLLM_SERVICE_URL=http://localhost:8000\nLLM_API_TOKEN=your-token\n```\n\n"
        "Or copy `.env.example` to `.env` and fill in your token."
    )

# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

st.subheader("Meal Planning Inputs")

col1, col2 = st.columns(2)

with col1:
    budget = st.slider("Budget (£)", min_value=5, max_value=30, value=12)
    people = st.number_input(
        "Number of people",
        min_value=1,
        max_value=8,
        value=2,
        step=1,
    )

with col2:
    vegetarian = st.checkbox("Vegetarian meal")
    nutrition_goal = st.selectbox(
        "Nutrition goal",
        ["Balanced", "High protein"],
    )

dish_hint = st.text_input(
    "Optional dish idea",
    placeholder="e.g. pasta, curry, stir-fry, rice bowl...",
)

user_prompt = st.text_area(
    "Meal request",
    value="I have £12 for two people. We need a high-protein meal. Design a robot to cook it.",
    height=120,
)

run_button = st.button(
    "Plan Meal + Design Robot",
    type="primary",
    use_container_width=True,
)

# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------

if run_button:
    dietary_text = "vegetarian" if vegetarian else "non-vegetarian or vegetarian"
    hint_text = f" Preferred dish style: {dish_hint}." if dish_hint.strip() else ""

    agent_request = (
        f"User request: {user_prompt}\n\n"
        f"Constraints:\n"
        f"- Budget: £{budget}\n"
        f"- Number of people: {people}\n"
        f"- Dietary preference: {dietary_text}\n"
        f"- Nutrition goal: {nutrition_goal}\n"
        f"{hint_text}\n"
        f"Choose the best meal based on budget, servings, and nutrition. "
        f"Then design a cooking robot for that selected meal."
    )

    status_container = st.status(
        f"Planning meal and robot for **{people}** people with **£{budget}** budget",
        expanded=True,
    )
    status_lines = []

    def status_callback(msg: str):
        """Callback to update the Streamlit status display."""
        status_lines.append(msg)
        with status_container:
            st.text(msg)

    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as pool:
                result = pool.submit(
                    asyncio.run,
                    run_robotic_chef_pipeline(agent_request, status_callback),
                ).result()
        else:
            result = asyncio.run(
                run_robotic_chef_pipeline(agent_request, status_callback)
            )

        status_container.update(
            label="Pipeline complete!",
            state="complete",
            expanded=False,
        )

        st.divider()

        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Meal Constraints Summary")
            st.markdown(f"**Budget:** £{budget}")
            st.markdown(f"**People:** {people}")
            st.markdown(f"**Vegetarian:** {'Yes' if vegetarian else 'No'}")
            st.markdown(f"**Nutrition goal:** {nutrition_goal}")
            if dish_hint.strip():
                st.markdown(f"**Dish hint:** {dish_hint}")

        with col_b:
            st.subheader("Submitted Request")
            st.code(agent_request)

        with st.expander("Agent 1: Food Analysis / Meal Planning", expanded=True):
            st.markdown(result["food_analysis"])

        with st.expander("Agent 2: Robot Design", expanded=True):
            st.markdown(result["robot_design"])

    except Exception as e:
        status_container.update(label="Pipeline failed", state="error")
        st.error(f"An error occurred: {e}")
        st.exception(e)