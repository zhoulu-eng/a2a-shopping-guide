from agents.coordinator_agent.coordinator_agent import CoordinatorAgent


if __name__ == "__main__":
    agent = CoordinatorAgent()

    result = agent.run("waterproof bluetooth shower speaker")

    print("\n====================")
    print("TASK ID:", result["task_id"])
    print("\nFINAL ANSWER:\n")
    print(result["final_answer"])

    print("\nARTIFACT PATH:")
    print(result["artifacts_path"])

    print("\nTRACE:")
    for step in result["trace"]:
        print(step)