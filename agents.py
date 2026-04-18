"""
Multi-Agent System: Recipe Agent + Robotics Agent with A2A Communication.
=========================================================================
Session 5: The Challenge - Robotic Chef Platform

This module implements the Agent-to-Agent (A2A) pipeline:
1. Food Analysis Agent receives a meal-planning request
2. It calls the Recipe MCP Server tools directly
3. It selects the best meal based on budget / people / nutrition
4. It creates a structured task specification for the Robotics Agent
5. The Robotics Agent calls the Robotics MCP Server tools directly
6. The final robot specification is returned

Unlike the earlier version, this implementation does not rely on the LLM to
decide whether to call tools. Tool use is executed directly in Python, which
makes the challenge workflow much more reliable.
"""

import asyncio
import json
import re
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import llm_client

SERVER_DIR = Path(__file__).parent


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _status(status_callback, msg: str):
    if status_callback:
        status_callback(msg)


def _safe_json_loads(text: str):
    try:
        return json.loads(text)
    except Exception:
        return None


def _extract_text_from_mcp_result(result) -> str:
    output = ""
    if getattr(result, "content", None):
        for content_block in result.content:
            if hasattr(content_block, "text"):
                output += content_block.text
    return output.strip()


async def _call_tool(session, tool_name: str, arguments: dict, status_callback=None):
    _status(status_callback, f"Calling tool: {tool_name}")
    try:
        result = await session.call_tool(tool_name, arguments)
        text = _extract_text_from_mcp_result(result)
        parsed = _safe_json_loads(text)
        return {
            "ok": True,
            "tool": tool_name,
            "arguments": arguments,
            "text": text,
            "parsed": parsed,
        }
    except Exception as e:
        return {
            "ok": False,
            "tool": tool_name,
            "arguments": arguments,
            "text": json.dumps({"error": str(e)}, indent=2),
            "parsed": {"error": str(e)},
        }


def _parse_constraints(user_message: str) -> dict:
    """
    Parse the structured request coming from app.py.
    """

    budget = 12.0
    people = 2
    nutrition_goal = "Balanced"
    vegetarian_only = False
    dish_hint = ""

    budget_match = re.search(r"Budget:\s*£?(\d+(?:\.\d+)?)", user_message, re.IGNORECASE)
    if budget_match:
        budget = float(budget_match.group(1))

    people_match = re.search(r"Number of people:\s*(\d+)", user_message, re.IGNORECASE)
    if people_match:
        people = int(people_match.group(1))

    nutrition_match = re.search(r"Nutrition goal:\s*(.+)", user_message, re.IGNORECASE)
    if nutrition_match:
        nutrition_goal = nutrition_match.group(1).strip()

    dietary_match = re.search(r"Dietary preference:\s*(.+)", user_message, re.IGNORECASE)
    if dietary_match:
        dietary_value = dietary_match.group(1).strip().lower()
        if dietary_value == "vegetarian":
            vegetarian_only = True

    if re.search(r"\bvegetarian\b", user_message, re.IGNORECASE) and not re.search(
        r"non-vegetarian or vegetarian", user_message, re.IGNORECASE
    ):
        vegetarian_only = True

    hint_match = re.search(r"Preferred dish style:\s*(.+)", user_message, re.IGNORECASE)
    if hint_match:
        dish_hint = hint_match.group(1).strip()

    return {
        "budget": budget,
        "people": people,
        "nutrition_goal": nutrition_goal,
        "vegetarian_only": vegetarian_only,
        "dish_hint": dish_hint,
        "raw_request": user_message,
    }


def _select_best_dish(dishes: list, constraints: dict):
    """
    Choose the best dish based on:
    - budget
    - number of people
    - vegetarian requirement
    - nutrition goal
    - optional dish hint
    """

    budget = constraints["budget"]
    people = constraints["people"]
    nutrition_goal = constraints["nutrition_goal"].lower()
    dish_hint = constraints["dish_hint"].lower().strip()

    candidates = []

    for dish in dishes:
        base_servings = dish.get("servings", 1) or 1
        base_price = dish.get("price_gbp", 999)
        protein_total = dish.get("protein_g", 0) or 0
        calories_total = dish.get("calories_kcal", 0) or 0

        estimated_price = round(base_price * (people / base_servings), 2)
        protein_per_person = protein_total / base_servings
        calories_per_person = calories_total / base_servings

        within_budget = estimated_price <= budget

        score = 0.0

        if within_budget:
            score += 100
        else:
            score -= (estimated_price - budget) * 20

        if "high protein" in nutrition_goal:
            score += protein_per_person * 5
            score -= estimated_price
        else:
            if 450 <= calories_per_person <= 750:
                score += 25
            score += protein_per_person * 2
            score -= estimated_price * 0.8

        if dish_hint:
            name_l = dish.get("name", "").lower()
            if dish_hint in name_l:
                score += 20
            elif any(word in name_l for word in dish_hint.split()):
                score += 10

        candidates.append(
            {
                "dish": dish,
                "estimated_price_gbp": estimated_price,
                "protein_per_person_g": round(protein_per_person, 1),
                "calories_per_person_kcal": round(calories_per_person, 1),
                "within_budget": within_budget,
                "score": round(score, 2),
            }
        )

    candidates.sort(key=lambda x: x["score"], reverse=True)

    selected = candidates[0] if candidates else None
    alternatives = candidates[1:4] if len(candidates) > 1 else []

    return selected, alternatives


def _choose_equipment_to_lookup(equipment_list: list) -> list:
    """
    Map recipe equipment names to equipment DB entries that actually exist.
    """
    mappings = {
        "wok": "wok",
        "oven": "oven",
        "deep fryer": "deep fryer",
        "electric mixer": "electric mixer",
        "rice cooker": "rice cooker",
        "non-stick pan": "non-stick pan",
        "dutch oven": "dutch oven",
        "saucepan": "saucepan",
    }

    found = []
    for item in equipment_list:
        lower_item = item.lower()
        for key, mapped in mappings.items():
            if key in lower_item and mapped not in found:
                found.append(mapped)

    return found[:3]


def _llm_summarise(system_prompt: str, user_prompt: str) -> str:
    """
    Use the LLM only for summarisation / formatting, not for tool execution.
    Works whether llm_client.chat returns a dict or a plain string.
    """
    try:
        response = llm_client.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

        if isinstance(response, str):
            return response.strip()

        if isinstance(response, dict):
            return (
                response.get("content")
                or response.get("raw")
                or str(response)
            ).strip()

        return str(response).strip()

    except Exception as e:
        return f"LLM summary failed: {e}"


# ---------------------------------------------------------------------------
# Agent 1: Food Analysis Agent
# ---------------------------------------------------------------------------

FOOD_SUMMARY_SYSTEM_PROMPT = """\
You are the Food Analysis Agent for a Smart Budget RobotChef system.

Your job is to produce a polished markdown report from the structured recipe data.
Do NOT output tool call JSON. Do NOT ask to call tools.
Write the final answer directly.

Your report must include these sections:

## Selected Meal
- Chosen dish
- Why it was selected
- Budget fit
- Servings
- Nutrition fit
- Dietary fit

## Budget and Nutrition Summary
- Estimated total price
- Protein
- Calories
- Key vitamins
- Alternative dishes briefly

## Dish Overview
- Name, cuisine, difficulty, prep time, cook time, servings

## Cooking Techniques
- Key cooking techniques
- Precision / temperature requirements
- Failure risks

## Equipment to Operate
- Main equipment and why it matters

## Safety Requirements
- Main hazards and precautions

## Robotics Task Specification
- Manipulation tasks
- Sensing requirements
- Temperature / timing constraints
- Safety constraints

Be concise but specific. Use bullet points where useful.
"""


async def run_food_analysis_agent(user_request: str, status_callback=None) -> str:
    """
    Agent 1:
    - parses the request
    - calls recipe tools directly
    - selects the best meal
    - gathers food analysis data
    - produces a structured markdown task spec
    """

    constraints = _parse_constraints(user_request)
    server_script = str(SERVER_DIR / "recipe_mcp_server.py")

    _status(status_callback, "Food Analysis Agent: parsing constraints")
    _status(
        status_callback,
        f"Parsed constraints -> budget £{constraints['budget']}, "
        f"people {constraints['people']}, "
        f"vegetarian_only={constraints['vegetarian_only']}, "
        f"goal={constraints['nutrition_goal']}",
    )

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_script],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            _status(status_callback, "Recipe MCP session initialised")

            listed = await _call_tool(
                session,
                "list_dishes",
                {"vegetarian_only": constraints["vegetarian_only"]},
                status_callback,
            )

            listed_json = listed["parsed"] or {}
            dishes = listed_json.get("dishes", [])

            if not dishes:
                return (
                    "## Selected Meal\n"
                    "No dishes were returned from the recipe database.\n\n"
                    "Please try a different request."
                )

            selected, alternatives = _select_best_dish(dishes, constraints)

            if not selected:
                return (
                    "## Selected Meal\n"
                    "No suitable dish could be selected from the available dishes."
                )

            selected_dish = selected["dish"]
            selected_name = selected_dish["name"]
            _status(status_callback, f"Selected meal: {selected_name}")

            analysis = await _call_tool(
                session, "analyse_dish", {"dish_name": selected_name}, status_callback
            )
            nutrition = await _call_tool(
                session, "get_nutrition", {"dish_name": selected_name}, status_callback
            )
            price = await _call_tool(
                session,
                "get_price",
                {"dish_name": selected_name, "servings": constraints["people"]},
                status_callback,
            )
            budget_check = await _call_tool(
                session,
                "is_within_budget",
                {
                    "dish_name": selected_name,
                    "budget_gbp": constraints["budget"],
                    "servings": constraints["people"],
                },
                status_callback,
            )
            techniques = await _call_tool(
                session,
                "get_cooking_techniques",
                {"dish_name": selected_name},
                status_callback,
            )
            safety = await _call_tool(
                session,
                "get_safety_requirements",
                {"dish_name": selected_name},
                status_callback,
            )

            analysis_json = analysis["parsed"] or {}
            equipment_names = analysis_json.get("equipment", [])
            equipment_to_lookup = _choose_equipment_to_lookup(equipment_names)

            equipment_specs = []
            for eq in equipment_to_lookup:
                spec = await _call_tool(
                    session,
                    "get_equipment_specs",
                    {"equipment_name": eq},
                    status_callback,
                )
                equipment_specs.append(spec["parsed"] or spec["text"])

    summary_payload = {
        "user_request": constraints["raw_request"],
        "constraints": constraints,
        "selected_candidate": selected,
        "alternative_candidates": alternatives,
        "analysis": analysis["parsed"] or analysis["text"],
        "nutrition": nutrition["parsed"] or nutrition["text"],
        "price": price["parsed"] or price["text"],
        "budget_check": budget_check["parsed"] or budget_check["text"],
        "techniques": techniques["parsed"] or techniques["text"],
        "safety": safety["parsed"] or safety["text"],
        "equipment_specs": equipment_specs,
    }

    user_prompt = (
        "Create the final Food Analysis / Meal Planning report in markdown.\n\n"
        f"{json.dumps(summary_payload, indent=2)}"
    )

    final_report = _llm_summarise(FOOD_SUMMARY_SYSTEM_PROMPT, user_prompt)

    if not final_report.strip():
        final_report = (
            f"## Selected Meal\n"
            f"**{selected_name}** was selected.\n\n"
            f"- Estimated total price: £{selected['estimated_price_gbp']}\n"
            f"- Protein per person: {selected['protein_per_person_g']}g\n"
            f"- Calories per person: {selected['calories_per_person_kcal']} kcal\n"
        )

    return final_report


# ---------------------------------------------------------------------------
# Agent 2: Robotics Designer Agent
# ---------------------------------------------------------------------------

ROBOTICS_SUMMARY_SYSTEM_PROMPT = """\
You are the Robotics Designer Agent for Smart Budget RobotChef.

You already have:
- the final food-analysis task specification
- robotics MCP outputs for platform recommendation and component searches

Write a polished markdown report.
Do NOT output tool call JSON. Do NOT ask to call tools.

Use these sections:

## Robot Design Overview
- Platform concept
- Why it matches the selected meal

## Selected Components
- Main platform / robot arms / core elements
- Explain choices using the returned data

## Sensor Suite
- Vision, temperature, force, safety sensing recommendations

## Actuators and End-Effectors
- Grippers, dispensing, stirring, heating interaction, plating actions

## Motion and Control Requirements
- Degrees of freedom
- Precision
- Timing coordination

## Safety and Compliance
- Heat safety
- Food safety
- Human-robot safety

## Estimated Capabilities
- What can be automated fully
- What may need human oversight

Be practical and readable. Reference any component IDs or names visible in the data.
"""


async def run_robotics_agent(task_specification: str, status_callback=None) -> str:
    """
    Agent 2:
    - connects to robotics MCP directly
    - gathers platform / component / sensor / actuator recommendations
    - produces a clean robotics design writeup
    """

    server_script = str(SERVER_DIR / "robotics_mcp_server.py")

    meal_name_match = re.search(r"\*\*(.+?)\*\* was selected", task_specification)
    inferred_meal = meal_name_match.group(1) if meal_name_match else "selected meal"

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_script],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            _status(status_callback, "Robotics MCP session initialised")

            platform = await _call_tool(
                session,
                "recommend_platform",
                {
                    "task_description": (
                        f"a robot that can prepare {inferred_meal} including "
                        f"food handling, chopping, stirring, heating control, and plating"
                    )
                },
                status_callback,
            )

            robot_arms = await _call_tool(
                session,
                "search_components",
                {"category": "robot_arm", "task": "cooking"},
                status_callback,
            )

            sensors = await _call_tool(
                session,
                "search_sensors",
                {"sensor_type": "", "task": "cooking"},
                status_callback,
            )

            actuators = await _call_tool(
                session,
                "search_actuators",
                {"actuator_type": "", "task": "cooking"},
                status_callback,
            )

    summary_payload = {
        "task_specification": task_specification,
        "platform_recommendation": platform["parsed"] or platform["text"],
        "robot_arm_options": robot_arms["parsed"] or robot_arms["text"],
        "sensor_options": sensors["parsed"] or sensors["text"],
        "actuator_options": actuators["parsed"] or actuators["text"],
    }

    user_prompt = (
        "Create the final robotics design report in markdown.\n\n"
        f"{json.dumps(summary_payload, indent=2)}"
    )

    final_report = _llm_summarise(ROBOTICS_SUMMARY_SYSTEM_PROMPT, user_prompt)

    if not final_report.strip():
        final_report = (
            "## Robot Design Overview\n"
            "A modular cooking robot platform is recommended based on the retrieved robotics data."
        )

    return final_report


# ---------------------------------------------------------------------------
# Pipeline: Full Robotic Chef Pipeline (A2A)
# ---------------------------------------------------------------------------

async def run_robotic_chef_pipeline(user_request: str, status_callback=None) -> dict:
    """
    Full A2A pipeline:
    1. Food Analysis Agent selects and analyses the meal
    2. Robotics Agent designs the robot based on that task spec
    """

    _status(status_callback, "=== Stage 1: Food Analysis Agent ===")
    food_analysis = await run_food_analysis_agent(
        user_request=user_request,
        status_callback=status_callback,
    )
    _status(status_callback, "Food Analysis Agent complete")

    _status(status_callback, "=== Stage 2: Robotics Designer Agent ===")
    robot_design = await run_robotics_agent(
        task_specification=food_analysis,
        status_callback=status_callback,
    )
    _status(status_callback, "Robotics Designer Agent complete")

    return {
        "food_analysis": food_analysis,
        "robot_design": robot_design,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

async def _main():
    import argparse

    parser = argparse.ArgumentParser(description="Robotic Chef Pipeline - CLI")
    parser.add_argument(
        "request",
        nargs="?",
        default="I have £12 for two people. We need a high-protein meal. Design a robot to cook it.",
        help="Meal planning request",
    )
    args = parser.parse_args()

    def print_status(msg: str):
        print(f"  [{msg}]")

    print("\nRobotic Chef Pipeline")
    print("=" * 60)

    result = await run_robotic_chef_pipeline(
        user_request=args.request,
        status_callback=print_status,
    )

    print("\n" + "=" * 60)
    print("FOOD ANALYSIS (Agent 1)")
    print("=" * 60)
    print(result["food_analysis"])

    print("\n" + "=" * 60)
    print("ROBOT DESIGN (Agent 2)")
    print("=" * 60)
    print(result["robot_design"])


if __name__ == "__main__":
    asyncio.run(_main())