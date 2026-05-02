from langchain.tools import tool

@tool
def health_check(service_name: str) -> str:
    """
    Runs health check for a given service.
    """

    # Simulated response
    health_status = {
        "auth": "OK",
        "payment": "DEGRADED",
        "database": "HIGH LATENCY"
    }

    return f"{service_name} status: {health_status.get(service_name.lower(), 'UNKNOWN')}"