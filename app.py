
import streamlit as st
import numpy as np
import sys
import os

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import heapq
import time

project_path = os.path.dirname(os.path.abspath(__file__))
source_path = os.path.join(project_path, "source_code")
model_path = os.path.join(project_path, "models")

sys.path.append(source_path)

from prediction import RescuePrediction
from pathfinding import bfs, dfs, astar
from rescue_agent import RescueAgent

st.set_page_config(
    page_title="Smart Rescue System",
    page_icon="🚑",
    layout="wide"
)

st.title("Smart Rescue & Emergency Response System")
st.write("AI-Based Emergency Risk Prediction and Rescue Route Planning")

@st.cache_resource
def load_prediction():
    return RescuePrediction(model_path)

try:
    rescue_ai = load_prediction()
except Exception as error:
    st.error("Model loading failed: " + str(error))
    st.stop()

# Create rescue grid
grid = np.zeros((10, 10), dtype=int)

grid[1, 3] = 1
grid[2, 3] = 1
grid[3, 3] = 1

grid[5, 5] = 1
grid[6, 5] = 1
grid[7, 5] = 1

grid[2, 6] = 2
grid[3, 6] = 2
grid[4, 6] = 2

menu = st.sidebar.selectbox(
    "Select System Feature",
    [
        "Emergency Risk Prediction",
        "Find Rescue Route",
        "Compare Search Algorithms",
        "Rescue Agent",
        "Dynamic Rescue Replanning",
        "Multi-Target Rescue Planning",
        "AI Risk-Aware Route Planning"
    ]
)

# Emergency Prediction
if menu == "Emergency Risk Prediction":

    st.header("Emergency Details")

    with st.form("emergency_form"):

        distance = st.number_input(
            "Distance", min_value=1, max_value=49, value=25
        )

        traffic = st.number_input(
            "Traffic", min_value=1, max_value=9, value=5
        )

        severity = st.number_input(
            "Severity", min_value=1, max_value=5, value=3
        )

        weather = st.number_input(
            "Weather", min_value=0, max_value=2, value=1
        )

        road_condition = st.number_input(
            "Road Condition", min_value=0, max_value=2, value=1
        )

        predict_button = st.form_submit_button(
            "Predict Emergency Risk"
        )

    if predict_button:

        try:
            risk, response_time, cluster, ann_risk = (
                rescue_ai.predict_emergency(
                    distance,
                    traffic,
                    severity,
                    weather,
                    road_condition
                )
            )

            st.subheader("AI Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric("KNN Risk", str(risk))
            col2.metric("ANN Risk", str(ann_risk))

            col1.metric(
                "Estimated Response Time",
                str(round(float(response_time), 2))
            )

            col2.metric("K-Means Cluster", str(cluster))

        except Exception as error:
            st.error("Prediction failed: " + str(error))


# Rescue Route

elif menu == "Find Rescue Route":

            
    st.header("Rescue Route Finder")

    col1, col2 = st.columns(2)

    with col1:
        start_row = st.number_input("Start Row", 0, 9, 0)
        start_col = st.number_input("Start Column", 0, 9, 0)

    with col2:
        goal_row = st.number_input("Goal Row", 0, 9, 9)
        goal_col = st.number_input("Goal Column", 0, 9, 9)

    if st.button("Find Rescue Route"):

        start = (int(start_row), int(start_col))
        goal = (int(goal_row), int(goal_col))

        if start == goal:
            st.warning("Start and destination are the same.")

        elif grid[start] == 1 or grid[goal] == 1:
            st.error("Start or destination is blocked.")

        else:
            path, cost, nodes = astar(grid, start, goal)

            if path is not None:

                st.success("Rescue Route Found!")

                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Path Cost", cost)
                metric2.metric("Route Length", len(path) - 1)
                metric3.metric("Nodes Expanded", nodes)

                display_grid = grid.copy()

                for position in path:
                    if display_grid[position] == 0:
                        display_grid[position] = 3

                display_grid[start] = 4
                display_grid[goal] = 5

                colors = [
                    "white",       # Normal
                    "black",       # Blocked
                    "orange",      # High cost
                    "limegreen",   # Route
                    "dodgerblue",  # Start
                    "red"          # Goal
                ]

                cmap = ListedColormap(colors)

                fig, ax = plt.subplots(figsize=(8, 7))

                ax.imshow(display_grid, cmap=cmap, vmin=0, vmax=5)

                ax.set_xticks(range(10))
                ax.set_yticks(range(10))
                ax.set_xticks(
                    [x - 0.5 for x in range(1, 10)],
                    minor=True
                )
                ax.set_yticks(
                    [y - 0.5 for y in range(1, 10)],
                    minor=True
                )
                ax.grid(which="minor", color="gray", linewidth=1)

                ax.set_title("A* Rescue Route Map")
                ax.set_xlabel("Column")
                ax.set_ylabel("Row")

                legend_items = [
                    Patch(color="white", label="Normal Road"),
                    Patch(color="black", label="Blocked Road"),
                    Patch(color="orange", label="High Cost"),
                    Patch(color="limegreen", label="Rescue Route"),
                    Patch(color="dodgerblue", label="Start"),
                    Patch(color="red", label="Goal")
                ]

                ax.legend(
                    handles=legend_items,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.10),
                    ncol=3
                )

                st.pyplot(fig)
                plt.close(fig)

            else:
                st.error("No path exists.")


# Search Comparison

elif menu == "Compare Search Algorithms":

    
    st.header("Search Algorithm Comparison")

    start = (0, 0)
    goal = (9, 9)

    algorithms = [
        ("BFS", bfs),
        ("DFS", dfs),
        ("A*", astar)
    ]

    results = []

    for name, algorithm in algorithms:

        path, cost, nodes = algorithm(grid, start, goal)

        if path is not None:
            results.append({
                "Algorithm": name,
                "Path Length": len(path) - 1,
                "Path Cost": cost,
                "Nodes Expanded": nodes
            })

        else:
            results.append({
                "Algorithm": name,
                "Path Length": 0,
                "Path Cost": 0,
                "Nodes Expanded": nodes
            })

    st.subheader("Performance Results")
    st.table(results)

    st.subheader("Algorithm Graph Comparison")

    graph_columns = [
        ("Path Length", "Path Length Comparison"),
        ("Path Cost", "Path Cost Comparison"),
        ("Nodes Expanded", "Nodes Expanded Comparison")
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, (column, title) in zip(axes, graph_columns):

        names = [item["Algorithm"] for item in results]
        values = [item[column] for item in results]

        ax.bar(names, values)
        ax.set_title(title)
        ax.set_ylabel(column)
        ax.set_xlabel("Algorithm")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# Rescue Agent

elif menu == "Rescue Agent":

            
    st.header("Rescue Agent")

    st.caption(
        "Observe the surroundings and select the next safe movement."
    )

    col1, col2 = st.columns(2)

    with col1:
        row = st.number_input("Agent Row", 0, 9, 0)

    with col2:
        col = st.number_input("Agent Column", 0, 9, 0)

    if st.button("Run Rescue Agent"):

        position = (int(row), int(col))

        if grid[position] == 1:
            st.error("Agent cannot start on a blocked cell.")

        else:
            agent = RescueAgent()

            agent.observe(position, grid)
            action = agent.choose_action(position, grid)

            st.subheader("Agent Status")

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric("Visited Cells", len(agent.visited))
            metric2.metric("Detected Blockages", len(agent.blocked))

            if action is not None:
                metric3.metric("Next Movement", str(action))
                st.success("Agent selected its next safe movement.")
            else:
                metric3.metric("Next Movement", "None")
                st.warning("No unvisited safe neighboring cell found.")

            display_grid = grid.copy()

            # Mark visited cells
            for cell in agent.visited:
                if display_grid[cell] == 0:
                    display_grid[cell] = 3

            # Mark detected blocked cells
            for cell in agent.blocked:
                display_grid[cell] = 6

            # Mark next movement
            if action is not None:
                display_grid[action] = 5

            # Mark current agent position
            display_grid[position] = 4

            colors = [
                "white",       # Normal
                "black",       # Blocked
                "orange",      # High cost
                "lightgreen",  # Visited
                "dodgerblue",  # Agent
                "purple",      # Next movement
                "red"          # Detected blockage
            ]

            cmap = ListedColormap(colors)

            fig, ax = plt.subplots(figsize=(8, 7))

            ax.imshow(display_grid, cmap=cmap, vmin=0, vmax=6)

            ax.set_xticks(range(10))
            ax.set_yticks(range(10))

            ax.set_xticks(
                [x - 0.5 for x in range(1, 10)],
                minor=True
            )

            ax.set_yticks(
                [y - 0.5 for y in range(1, 10)],
                minor=True
            )

            ax.grid(which="minor", color="gray", linewidth=1)

            ax.set_title("Rescue Agent Movement Map")
            ax.set_xlabel("Column")
            ax.set_ylabel("Row")

            legend_items = [
                Patch(color="white", label="Normal Road"),
                Patch(color="black", label="Blocked Road"),
                Patch(color="orange", label="High Cost"),
                Patch(color="lightgreen", label="Visited"),
                Patch(color="dodgerblue", label="Agent"),
                Patch(color="purple", label="Next Movement"),
                Patch(color="red", label="Detected Blockage")
            ]

            ax.legend(
                handles=legend_items,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.10),
                ncol=3
            )

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


# Dynamic Rescue Replanning
elif menu == "Dynamic Rescue Replanning":

            
    st.header("Dynamic Rescue Replanning")

    st.caption(
        "Detect a road blockage and automatically calculate "
        "an alternative rescue route."
    )

    col1, col2 = st.columns(2)

    with col1:
        start_row = st.number_input(
            "Start Row", 0, 9, 0, key="dynamic_start_row"
        )
        start_col = st.number_input(
            "Start Column", 0, 9, 0, key="dynamic_start_col"
        )

    with col2:
        goal_row = st.number_input(
            "Goal Row", 0, 9, 9, key="dynamic_goal_row"
        )
        goal_col = st.number_input(
            "Goal Column", 0, 9, 9, key="dynamic_goal_col"
        )

    st.subheader("New Road Blockage")

    col3, col4 = st.columns(2)

    with col3:
        block_row = st.number_input(
            "Blocked Road Row", 0, 9, 0, key="block_row"
        )

    with col4:
        block_col = st.number_input(
            "Blocked Road Column", 0, 9, 3, key="block_col"
        )

    if st.button("Detect Blockage and Replan"):

        start = (int(start_row), int(start_col))
        goal = (int(goal_row), int(goal_col))
        new_block = (int(block_row), int(block_col))

        if grid[start] == 1 or grid[goal] == 1:
            st.error("Start or destination is already blocked.")

        elif new_block == start or new_block == goal:
            st.error("Choose a different cell for the new blockage.")

        elif grid[new_block] == 1:
            st.error("This road is already blocked.")

        else:

            initial_path, initial_cost, initial_nodes = astar(
                grid, start, goal
            )

            if initial_path is None:
                st.error("No initial route exists.")

            elif new_block not in initial_path:
                st.error(
                    "Choose a road cell that belongs to the original route."
                )

            else:

                block_index = initial_path.index(new_block)

                if block_index == 0:
                    st.error("Cannot block the starting position.")

                else:

                    agent_position = initial_path[block_index - 1]

                    changed_grid = grid.copy()
                    changed_grid[new_block] = 1

                    agent = RescueAgent()
                    agent.observe(agent_position, changed_grid)

                    new_path, new_cost, new_nodes = astar(
                        changed_grid, agent_position, goal
                    )

                    if new_path is not None:

                        st.success(
                            "Road blockage detected. Alternative route found!"
                        )

                        # Prepare original route visualization
                        original_display = grid.copy()

                        for position in initial_path:
                            if original_display[position] == 0:
                                original_display[position] = 3

                        original_display[start] = 4
                        original_display[goal] = 5

                        # Prepare updated route visualization
                        updated_display = changed_grid.copy()

                        for position in new_path:
                            if updated_display[position] == 0:
                                updated_display[position] = 3

                        updated_display[new_block] = 6
                        updated_display[agent_position] = 4
                        updated_display[goal] = 5

                        colors = [
                            "#E8EDF3",  # Normal road
                            "#333333",  # Existing blocked road
                            "#F4B942",  # High cost road
                            "#20A464",  # Route
                            "#F28C28",  # Agent
                            "#F1C40F",  # Goal
                            "#E53935"   # New blockage
                        ]

                        cmap = ListedColormap(colors)

                        fig, axes = plt.subplots(
                            1, 2, figsize=(12, 5)
                        )

                        axes[0].imshow(
                            original_display,
                            cmap=cmap,
                            vmin=0,
                            vmax=6
                        )

                        axes[0].set_title("Original Rescue Route")

                        axes[1].imshow(
                            updated_display,
                            cmap=cmap,
                            vmin=0,
                            vmax=6
                        )

                        axes[1].set_title("Replanned Rescue Route")

                        for ax in axes:
                            ax.set_xticks(range(10))
                            ax.set_yticks(range(10))
                            ax.set_xticks(
                                [x - 0.5 for x in range(1, 10)],
                                minor=True
                            )
                            ax.set_yticks(
                                [y - 0.5 for y in range(1, 10)],
                                minor=True
                            )
                            ax.grid(
                                which="minor",
                                color="white",
                                linewidth=1.5
                            )
                            ax.tick_params(length=0)

                        legend_items = [
                            Patch(color=colors[0], label="Normal Road"),
                            Patch(color=colors[1], label="Blocked Road"),
                            Patch(color=colors[2], label="High Cost"),
                            Patch(color=colors[3], label="Rescue Route"),
                            Patch(color=colors[4], label="Agent"),
                            Patch(color=colors[5], label="Goal"),
                            Patch(color=colors[6], label="New Blockage")
                        ]

                        fig.legend(
                            handles=legend_items,
                            loc="lower center",
                            ncol=4,
                            bbox_to_anchor=(0.5, -0.04)
                        )

                        plt.tight_layout(rect=[0, 0.12, 1, 1])

                        st.pyplot(fig)
                        plt.close(fig)

                        # Short result summary
                        st.subheader("Replanning Results")

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Original Cost",
                            initial_cost
                        )

                        col2.metric(
                            "New Route Cost",
                            new_cost
                        )

                        col3.metric(
                            "Nodes Expanded",
                            new_nodes
                        )

                        st.caption(
                            f"Agent Position: {agent_position} | "
                            f"Blocked Road: {new_block} | "
                            f"New Route Length: {len(new_path) - 1} steps"
                        )

                        if new_block in agent.blocked:
                            st.success(
                                "Dynamic replanning completed successfully."
                            )
                        else:
                            st.warning(
                                "Alternative route found, but agent "
                                "did not detect the blockage as a neighbor."
                            )

                    else:
                        st.error(
                            "No alternative route exists after the blockage."
                        )



# Multi-Target Rescue Planning
elif menu == "Multi-Target Rescue Planning":

            
    st.header("Multi-Target Rescue Planning")

    st.write(
        "Enter details for three emergency locations. "
        "AI will predict their risk and arrange rescue priorities."
    )

    start_row = st.number_input(
        "Rescue Starting Row", 0, 9, 0,
        key="multi_start_row"
    )

    start_col = st.number_input(
        "Rescue Starting Column", 0, 9, 0,
        key="multi_start_col"
    )

    targets = []
    target_names = ["Target A", "Target B", "Target C"]

    for i, target_name in enumerate(target_names):

        with st.expander(target_name + " Details", expanded=True):

            col1, col2 = st.columns(2)

            with col1:
                row = st.number_input(
                    "Target Row", 0, 9, 3 + i * 2,
                    key="multi_row_" + str(i)
                )

                distance = st.number_input(
                    "Distance", 1, 49, 15 + i * 5,
                    key="multi_distance_" + str(i)
                )

                severity = st.number_input(
                    "Severity", 1, 5, 3,
                    key="multi_severity_" + str(i)
                )

                road_condition = st.number_input(
                    "Road Condition (0-2)", 0, 2, 1,
                    key="multi_road_" + str(i)
                )

            with col2:
                col = st.number_input(
                    "Target Column", 0, 9, 5 + i,
                    key="multi_col_" + str(i)
                )

                traffic = st.number_input(
                    "Traffic", 1, 9, 5,
                    key="multi_traffic_" + str(i)
                )

                weather = st.number_input(
                    "Weather (0-2)", 0, 2, 1,
                    key="multi_weather_" + str(i)
                )

            targets.append({
                "name": target_name,
                "position": (int(row), int(col)),
                "distance": int(distance),
                "traffic": int(traffic),
                "severity": int(severity),
                "weather": int(weather),
                "road_condition": int(road_condition)
            })

    if st.button("Predict Priorities and Plan Rescue"):

        current_position = (int(start_row), int(start_col))

        if grid[current_position] == 1:
            st.error("Starting position is blocked.")

        else:
            results = []

            try:
                # Predict risk and response time
                for target in targets:

                    position = target["position"]

                    if grid[position] == 1:
                        st.error(
                            target["name"] +
                            " is located on a blocked cell."
                        )
                        st.stop()

                    risk, response_time, cluster, ann_risk = (
                        rescue_ai.predict_emergency(
                            target["distance"],
                            target["traffic"],
                            target["severity"],
                            target["weather"],
                            target["road_condition"]
                        )
                    )

                    risk_name = str(risk).strip().lower()

                    if risk_name == "high":
                        risk_value = 3
                    elif risk_name == "medium":
                        risk_value = 2
                    else:
                        risk_value = 1

                    priority_score = (
                        risk_value * 100
                        + target["severity"] * 10
                        + float(response_time) / 100
                    )

                    results.append({
                        "Target": target["name"],
                        "Position": position,
                        "Risk": str(risk),
                        "ANN Risk": str(ann_risk),
                        "Response Time": round(
                            float(response_time), 2
                        ),
                        "Cluster": int(cluster),
                        "Priority Score": round(
                            priority_score, 2
                        )
                    })

                # Highest priority first
                results.sort(
                    key=lambda item: item["Priority Score"],
                    reverse=True
                )

                st.subheader("AI Emergency Priority Results")

                # Show priority results as a readable table
                st.table(results)

                # Priority graph
                st.subheader("Emergency Priority Graph")

                target_labels = [
                    item["Target"] for item in results
                ]

                priority_values = [
                    item["Priority Score"] for item in results
                ]

                fig, ax = plt.subplots(figsize=(8, 4))

                bars = ax.bar(
                    target_labels,
                    priority_values
                )

                ax.set_title("Target Priority Comparison")
                ax.set_xlabel("Emergency Targets")
                ax.set_ylabel("Priority Score")

                ax.bar_label(bars, fmt="%.2f", padding=3)
                ax.grid(axis="y", linestyle="--", alpha=0.4)

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                # Plan routes in priority order
                st.subheader("Rescue Route Planning")

                total_cost = 0
                complete_route = [current_position]
                route_success = True
                route_details = []

                for target in results:

                    destination = target["Position"]

                    path, cost, nodes = astar(
                        grid,
                        current_position,
                        destination
                    )

                    if path is None:
                        st.error(
                            "No route exists to " + target["Target"]
                        )
                        route_success = False
                        break

                    route_details.append({
                        "Target": target["Target"],
                        "Destination": destination,
                        "Route Cost": cost,
                        "Route Steps": len(path) - 1,
                        "Nodes Expanded": nodes
                    })

                    total_cost += cost

                    # Join route segments without repeating connection
                    complete_route.extend(path[1:])

                    current_position = destination

                if route_success:

                    st.success(
                        "All three emergency targets planned successfully!"
                    )

                    st.subheader("Rescue Priority Order")

                    priority_table = []

                    for number, target in enumerate(results, start=1):
                        priority_table.append({
                            "Priority": number,
                            "Target": target["Target"],
                            "Risk": target["Risk"]
                        })

                    st.table(priority_table)

                    st.subheader("Individual Route Results")
                    st.table(route_details)

                    # Summary metrics
                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Route Cost",
                        total_cost
                    )

                    col2.metric(
                        "Total Route Steps",
                        len(complete_route) - 1
                    )

                    col3.metric(
                        "Targets Rescued",
                        len(results)
                    )

                    # Prepare combined route map
                    display_grid = grid.copy()

                    for position in complete_route:
                        if display_grid[position] == 0:
                            display_grid[position] = 3

                    display_grid[complete_route[0]] = 4

                    for target in results:
                        display_grid[target["Position"]] = 5

                    colors = [
                        "#E8EDF3",  # Normal road
                        "#333333",  # Blocked road
                        "#F4B942",  # High cost road
                        "#20A464",  # Rescue route
                        "#2878D0",  # Starting point
                        "#E53935"   # Emergency targets
                    ]

                    cmap = ListedColormap(colors)

                    fig, ax = plt.subplots(figsize=(8, 7))

                    ax.imshow(
                        display_grid,
                        cmap=cmap,
                        vmin=0,
                        vmax=5
                    )

                    ax.set_title("Complete Multi-Target Rescue Route")
                    ax.set_xlabel("Grid Column")
                    ax.set_ylabel("Grid Row")

                    ax.set_xticks(range(10))
                    ax.set_yticks(range(10))

                    ax.set_xticks(
                        [x - 0.5 for x in range(1, 10)],
                        minor=True
                    )

                    ax.set_yticks(
                        [y - 0.5 for y in range(1, 10)],
                        minor=True
                    )

                    ax.grid(
                        which="minor",
                        color="white",
                        linewidth=1.5
                    )

                    ax.tick_params(length=0)

                    legend_items = [
                        Patch(color=colors[0], label="Normal Road"),
                        Patch(color=colors[1], label="Blocked Road"),
                        Patch(color=colors[2], label="High Cost"),
                        Patch(color=colors[3], label="Rescue Route"),
                        Patch(color=colors[4], label="Start"),
                        Patch(color=colors[5], label="Emergency Target")
                    ]

                    ax.legend(
                        handles=legend_items,
                        loc="upper center",
                        bbox_to_anchor=(0.5, -0.10),
                        ncol=3
                    )

                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

            except Exception as error:
                st.error(
                    "Multi-Target planning failed: " + str(error)
                )


# AI Risk-Aware Route Planning
elif menu == "AI Risk-Aware Route Planning":

            
    st.header("AI Risk-Aware Route Planning")

    st.write(
        "Compare the normal shortest route with an AI risk-aware route. "
        "The predicted emergency risk changes the cost of high-cost roads."
    )

    col1, col2 = st.columns(2)

    with col1:
        distance = st.number_input(
            "Emergency Distance", 1, 49, 25,
            key="risk_distance"
        )

        traffic = st.number_input(
            "Traffic Level", 1, 9, 5,
            key="risk_traffic"
        )

        severity = st.number_input(
            "Emergency Severity", 1, 5, 3,
            key="risk_severity"
        )

    with col2:
        weather = st.number_input(
            "Weather (0-2)", 0, 2, 1,
            key="risk_weather"
        )

        road_condition = st.number_input(
            "Road Condition (0-2)", 0, 2, 1,
            key="risk_road"
        )

    if st.button("Compare Normal and AI Routes"):

        try:
            # Predict emergency risk
            risk, response_time, cluster, ann_risk = (
                rescue_ai.predict_emergency(
                    distance,
                    traffic,
                    severity,
                    weather,
                    road_condition
                )
            )

            risk_name = str(risk).strip().lower()

            if risk_name == "high":
                risk_penalty = 4
            elif risk_name == "medium":
                risk_penalty = 2
            else:
                risk_penalty = 0

            st.subheader("AI Emergency Prediction")

            col1, col2, col3 = st.columns(3)

            col1.metric("Predicted Risk", str(risk))
            col2.metric(
                "Response Time",
                round(float(response_time), 2)
            )
            col3.metric("Risk Penalty", risk_penalty)

            # Risk-aware A* function
            def risk_aware_astar(
                route_grid, start, goal, penalty
            ):

                rows, cols = route_grid.shape

                def heuristic(position):
                    return (
                        abs(position[0] - goal[0])
                        + abs(position[1] - goal[1])
                    )

                open_list = []
                heapq.heappush(
                    open_list,
                    (heuristic(start), 0, start)
                )

                came_from = {}
                cost_so_far = {start: 0}
                nodes_expanded = 0

                while open_list:

                    current_priority, current_cost, current = (
                        heapq.heappop(open_list)
                    )

                    if current_cost != cost_so_far.get(current):
                        continue

                    nodes_expanded += 1

                    if current == goal:

                        path = [current]

                        while current in came_from:
                            current = came_from[current]
                            path.append(current)

                        path.reverse()

                        return (
                            path,
                            cost_so_far[goal],
                            nodes_expanded
                        )

                    neighbors = [
                        (current[0] - 1, current[1]),
                        (current[0] + 1, current[1]),
                        (current[0], current[1] - 1),
                        (current[0], current[1] + 1)
                    ]

                    for neighbor in neighbors:

                        r, c = neighbor

                        if not (
                            0 <= r < rows and
                            0 <= c < cols
                        ):
                            continue

                        if route_grid[neighbor] == 1:
                            continue

                        move_cost = 1

                        if route_grid[neighbor] == 2:
                            move_cost = 5 + penalty

                        new_cost = (
                            cost_so_far[current] + move_cost
                        )

                        if (
                            neighbor not in cost_so_far
                            or new_cost < cost_so_far[neighbor]
                        ):

                            cost_so_far[neighbor] = new_cost
                            came_from[neighbor] = current

                            priority = (
                                new_cost + heuristic(neighbor)
                            )

                            heapq.heappush(
                                open_list,
                                (
                                    priority,
                                    new_cost,
                                    neighbor
                                )
                            )

                return None, float("inf"), nodes_expanded

            start = (0, 0)
            goal = (9, 9)

            if grid[start] == 1 or grid[goal] == 1:
                st.error("Start or destination is blocked.")

            else:

                # Create a separate test grid
                # High-risk roads are placed on the direct route
                risk_test_grid = grid.copy()

                risk_test_grid[0, 4] = 2
                risk_test_grid[0, 5] = 2
                risk_test_grid[0, 6] = 2

                # Normal A* ignores risk penalties
                normal_grid = risk_test_grid.copy()
                normal_grid[normal_grid == 2] = 0

                normal_start = time.time()

                normal_path, normal_cost, normal_nodes = astar(
                    normal_grid, start, goal
                )

                normal_time = (
                    time.time() - normal_start
                ) * 1000

                # AI risk-aware route
                ai_start = time.time()

                ai_path, ai_cost, ai_nodes = (
                    risk_aware_astar(
                        risk_test_grid, start, goal, risk_penalty
                    )
                )

                ai_time = (
                    time.time() - ai_start
                ) * 1000

                if normal_path is None or ai_path is None:
                    st.error("A route could not be found.")

                else:

                    st.subheader("Route Comparison")

                    comparison = [
                        {
                            "Method": "Normal A*",
                            "Path Length": len(normal_path) - 1,
                            "Route Cost": normal_cost,
                            "Nodes Expanded": normal_nodes,
                            "Time (ms)": round(normal_time, 3)
                        },
                        {
                            "Method": "AI Risk-Aware A*",
                            "Path Length": len(ai_path) - 1,
                            "Route Cost": ai_cost,
                            "Nodes Expanded": ai_nodes,
                            "Time (ms)": round(ai_time, 3)
                        }
                    ]

                    st.table(comparison)

                    # Comparison metric cards
                    st.subheader("Performance Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Normal A* Cost",
                        normal_cost
                    )

                    col2.metric(
                        "AI Route Cost",
                        ai_cost
                    )

                    col3.metric(
                        "AI Path Steps",
                        len(ai_path) - 1
                    )

                    # Performance comparison graphs
                    st.subheader("Algorithm Performance Graphs")

                    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

                    graph_values = [
                        (
                            "Path Length",
                            len(normal_path) - 1,
                            len(ai_path) - 1
                        ),
                        (
                            "Route Cost",
                            normal_cost,
                            ai_cost
                        ),
                        (
                            "Nodes Expanded",
                            normal_nodes,
                            ai_nodes
                        )
                    ]

                    for axis, item in zip(axes, graph_values):

                        axis.bar(
                            ["Normal A*", "AI Risk-Aware"],
                            [item[1], item[2]]
                        )

                        axis.set_title(item[0])
                        axis.tick_params(
                            axis="x",
                            rotation=15
                        )
                        axis.grid(
                            axis="y",
                            linestyle="--",
                            alpha=0.4
                        )

                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)


                    # Draw both routes
                    fig, axes = plt.subplots(
                        1, 2, figsize=(12, 5)
                    )

                    for axis, path, title in [
                        (axes[0], normal_path, "Normal A* Route"),
                        (axes[1], ai_path, "AI Risk-Aware Route")
                    ]:

                        axis.imshow(risk_test_grid, cmap="viridis")

                        route_rows = [p[0] for p in path]
                        route_cols = [p[1] for p in path]

                        axis.plot(
                            route_cols,
                            route_rows,
                            marker="o"
                        )

                        axis.set_title(title)
                        axis.set_xticks(range(10))
                        axis.set_yticks(range(10))
                        axis.grid(True)

                        axis.scatter(
                            start[1], start[0],
                            marker="s", s=100
                        )

                        axis.scatter(
                            goal[1], goal[0],
                            marker="*", s=150
                        )

                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    st.success(
                        "Normal and AI risk-aware route comparison completed!"
                    )

        except Exception as error:
            st.error(
                "Risk-aware route planning failed: " + str(error)
            )
