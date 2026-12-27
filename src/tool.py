from datetime import datetime, timezone
from langchain.tools import tool

@tool
def multiply(a: int, b:int) -> int:
    """Multiply two integers and return their product."""
    print(f"[tool] multiply({a},{b})")
    return a * b

@tool
def get_current_utc_time() -> str:
    """Read the current UTC date and time from the system clock."""
    print("[tool] get_current_utc_time()")
    return datetime.now(timezone.utc).isoformat()

 