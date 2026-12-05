
import numpy as np
import os

from pathfinding import bfs, dfs, astar
from rescue_agent import RescueAgent
from prediction import RescuePrediction
from input_validation import validate_emergency_record


# Load AI Models
model_folder = os.path.join(
    os.path.dirname(__file__), "..", "models")

rescue_ai = RescuePrediction(model_folder)


# Create Rescue Grid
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


# Start and Goal
start = (0, 0)
goal = (9, 9)


# Main Menu
def main():

    while True:

        print("\\n================================")
        print("       SMART RESCUE SYSTEM")
        print("================================")
        print("1. Predict Emergency Risk")
        print("2. Find Rescue Route")
        print("3. Compare Search Algorithms")
        print("4. Rescue Agent")
        print("5. Exit")
        print("================================")

        choice = input("Enter your choice: ")

        # Option 1: AI Prediction
        if choice == "1":

            try:
                print("\\nENTER EMERGENCY DETAILS")

                distance = int(input("Distance (1-49): "))
                traffic = int(input("Traffic (1-9): "))
                severity = int(input("Severity (1-5): "))
                weather = int(input("Weather (0-2): "))
                road_condition = int(input("Road Condition (0-2): "))

                validate_emergency_record(
                    distance, traffic, severity,
                    weather, road_condition
                )

                risk, response_time, cluster, ann_risk = (
                    rescue_ai.predict_emergency(
                        distance, traffic, severity,
                        weather, road_condition
                    )
                )

                print("\\nAI PREDICTION RESULTS")
                print("---------------------")
                print("KNN Risk:", risk)
                print("Response Time:", round(float(response_time), 2))
                print("K-Means Cluster:", cluster)
                print("ANN Risk:", ann_risk)

            except ValueError as error:
                print("Invalid Input:", error)

            except Exception as error:
                print("Prediction Error:", error)


        # Option 2: Find Route Using A*
        elif choice == "2":

            path, cost, nodes = astar(grid, start, goal)

            print("\\nA* RESCUE ROUTE")
            print("----------------")

            if path is not None:
                print("Route:", path)
                print("Path Cost:", cost)
                print("Nodes Expanded:", nodes)
            else:
                print("No path exists.")


        # Option 3: Compare Algorithms
        elif choice == "3":

            print("\\nSEARCH ALGORITHM COMPARISON")
            print("---------------------------")

            algorithms = [
                ("BFS", bfs),
                ("DFS", dfs),
                ("A*", astar)
            ]

            for name, algorithm in algorithms:

                path, cost, nodes = algorithm(
                    grid, start, goal
                )

                print("\\nAlgorithm:", name)

                if path is not None:
                    print("Path Length:", len(path) - 1)
                    print("Path Cost:", cost)
                    print("Nodes Expanded:", nodes)
                else:
                    print("No path exists.")


        # Option 4: Rescue Agent
        elif choice == "4":

            agent = RescueAgent()

            agent.observe(start, grid)

            action = agent.choose_action(start, grid)

            print("\\nRESCUE AGENT RESULTS")
            print("--------------------")
            print("Current Position:", start)
            print("Visited Cells:", agent.visited)
            print("Blocked Cells:", agent.blocked)
            print("Selected Action:", action)


        # Option 5: Exit
        elif choice == "5":

            print("\\nThank you for using Smart Rescue System!")
            break


        else:
            print("Invalid choice! Please select 1 to 5.")


# Start Application
if __name__ == "__main__":
    main()
