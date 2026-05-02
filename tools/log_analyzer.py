from langchain.tools import tool

@tool
def analyze_logs(log_text: str) -> str:
    """
    Analyze logs and identify issue.
    """

    if "access denied" in log_text.lower():
        return "Issue: Access Denied → Check user roles or token"
    elif "timeout" in log_text.lower():
        return "Issue: Timeout → Check network or API latency"
    elif "locked" in log_text.lower():
        return "Issue: Account Locked → Too many login attempts"
    else:
        return "No clear issue found in logs"