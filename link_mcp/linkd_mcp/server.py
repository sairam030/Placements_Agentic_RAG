"""
LinkedIn MCP Server for RAG Systems
====================================
Provides 3 tools for LinkedIn integration:
  1. get_company_info  - Look up company details from LinkedIn
  2. search_alumni     - Find alumni from Manipal School of Information Science at a company
  3. send_message      - Send a LinkedIn message to a profile

Run with:
  python server.py           (stdio transport - for Claude Desktop / MCP clients)
  mcp dev server.py          (MCP Inspector for testing)
"""

import os
import json
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from clients.linkedin_client import LinkedInClient

# Load environment variables
load_dotenv()

# ── Initialize MCP Server ────────────────────────────────────────────
mcp = FastMCP(
    "linkd-mcp",
    instructions="LinkedIn MCP Server — company info, alumni search, and messaging for RAG systems",
)

# ── Helpers ───────────────────────────────────────────────────────────

def _get_client() -> LinkedInClient:
    """Get a LinkedIn client, raising a clear error if cookies are missing."""
    li_at = os.getenv("LINKEDIN_COOKIE", "")
    jsessionid = os.getenv("LINKEDIN_JSESSIONID", "")

    if not li_at or li_at == "your-li_at-cookie-here":
        raise ValueError(
            "LINKEDIN_COOKIE is not set. "
            "Please add your LinkedIn li_at cookie to the .env file.\n"
            "To get it: Log into LinkedIn → DevTools (F12) → Application → Cookies → linkedin.com → copy 'li_at' value."
        )
    if not jsessionid or jsessionid == "your-jsessionid-cookie-here":
        raise ValueError(
            "LINKEDIN_JSESSIONID is not set. "
            "Please add your LinkedIn JSESSIONID cookie to the .env file.\n"
            "To get it: Log into LinkedIn → DevTools (F12) → Application → Cookies → linkedin.com → copy 'JSESSIONID' value."
        )
    return LinkedInClient(li_at_cookie=li_at, jsessionid_cookie=jsessionid)


# ── Tool 1: Get Company Info ─────────────────────────────────────────

@mcp.tool()
async def get_company_info(company_name: str) -> str:
    """
    Look up detailed company information from LinkedIn.

    Retrieves company name, description, industry, website, employee count,
    specialties, headquarters, and more for any company on LinkedIn.

    Args:
        company_name: The name of the company to search for (e.g., "Google", "Microsoft")

    Returns:
        JSON string with detailed company information.
    """
    try:
        client = _get_client()
        result = client.get_company_info(company_name)

        if "error" in result:
            return json.dumps({"status": "error", "message": result["error"]}, indent=2)

        return json.dumps({"status": "success", "company": result}, indent=2)

    except ValueError as e:
        return json.dumps({"status": "error", "message": str(e)}, indent=2)
    except Exception as e:
        return json.dumps(
            {"status": "error", "message": f"Failed to fetch company info: {str(e)}"},
            indent=2,
        )


# ── Tool 2: Search Alumni ────────────────────────────────────────────

@mcp.tool()
async def search_alumni(company_name: str, limit: int = 10) -> str:
    """
    Search for alumni from Manipal School of Information Science who work at a given company.

    Finds people from your college network at the specified company, returning their
    name, headline, location, current company, and LinkedIn profile URL. Use these
    profile URLs with the send_message tool to reach out to them.

    Args:
        company_name: The company to search for alumni at (e.g., "Google", "Amazon")
        limit: Maximum number of alumni to return (default: 10, max: 20)

    Returns:
        JSON string with a list of alumni profiles.
    """
    try:
        client = _get_client()
        people = client.search_alumni(
            company_name=company_name,
            school="Manipal School of Information Science",
            limit=limit,
        )

        # Check if the first result is an error
        if people and "error" in people[0]:
            return json.dumps({"status": "error", "message": people[0]["error"]}, indent=2)

        if not people:
            return json.dumps(
                {
                    "status": "success",
                    "message": f"No alumni from Manipal School of Information Science found at {company_name}.",
                    "alumni": [],
                    "count": 0,
                },
                indent=2,
            )

        return json.dumps(
            {
                "status": "success",
                "message": f"Found {len(people)} alumni from Manipal School of Information Science at {company_name}.",
                "alumni": people,
                "count": len(people),
            },
            indent=2,
        )

    except ValueError as e:
        return json.dumps({"status": "error", "message": str(e)}, indent=2)
    except Exception as e:
        return json.dumps(
            {"status": "error", "message": f"Failed to search alumni: {str(e)}"},
            indent=2,
        )


# ── Tool 3: Add Connection ───────────────────────────────────────────

@mcp.tool()
async def add_connection(profile_url: str, message: str = "") -> str:
    """
    Send a LinkedIn connection request to a person using their profile URL or ID.

    Sends a connection request to the specified LinkedIn user. An optional
    message can be included (recommended for 2nd/3rd degree connections).

    Use the search_alumni tool first to find profile URLs, then use this tool
    to send connection requests before messaging.

    Args:
        profile_url: LinkedIn profile URL (e.g., "https://www.linkedin.com/in/john-doe-123")
                     or just the profile ID (e.g., "john-doe-123")
        message: Optional personalized message to include with the connection request
                 (recommended for people you don't know directly)

    Returns:
        JSON string indicating success or failure.
    """
    try:
        client = _get_client()
        result = client.add_connection(profile_id=profile_url, message=message)
        return json.dumps(result, indent=2)

    except ValueError as e:
        return json.dumps({"success": False, "error": str(e)}, indent=2)
    except Exception as e:
        return json.dumps(
            {"success": False, "error": f"Failed to send connection request: {str(e)}"},
            indent=2,
        )


# ── Tool 4: Send Message ─────────────────────────────────────────────

@mcp.tool()
async def send_message(profile_url: str, message: str) -> str:
    """
    Send a LinkedIn message to a person using their profile URL or ID.

    Sends a direct message to the specified LinkedIn user. Requires a valid
    LinkedIn li_at cookie to be configured in the .env file.

    Use the search_alumni tool first to find profile URLs, then use this tool
    to send the crafted outreach message.

    Args:
        profile_url: LinkedIn profile URL (e.g., "https://www.linkedin.com/in/john-doe-123")
                     or just the profile ID (e.g., "john-doe-123")
        message: The message text to send to the person.

    Returns:
        JSON string indicating success or failure.
    """
    try:
        client = _get_client()
        result = client.send_message(profile_id=profile_url, message_text=message)
        return json.dumps(result, indent=2)

    except ValueError as e:
        return json.dumps({"success": False, "error": str(e)}, indent=2)
    except Exception as e:
        return json.dumps(
            {"success": False, "error": f"Failed to send message: {str(e)}"},
            indent=2,
        )


# ── Run Server ────────────────────────────────────────────────────────

if __name__ == "__main__":
    mcp.run()
