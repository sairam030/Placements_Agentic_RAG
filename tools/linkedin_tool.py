"""
LinkedIn Tool - Integrates the linkd_mcp LinkedIn client into the RAG agent.

Provides:
  - search_alumni   : Find Manipal alumni at a company via LinkedIn
  - get_company_info: Get company details from LinkedIn
  - send_connection_request: Send connection request to a profile
"""

import os
import sys
import json
import logging
from typing import Dict, Any, List

from tools.base_tool import BaseTool, ToolResult

# Add the link_mcp package to path so we can import the client
_LINK_MCP_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "link_mcp", "linkd_mcp"
)
if _LINK_MCP_DIR not in sys.path:
    sys.path.insert(0, _LINK_MCP_DIR)

from clients.linkedin_client import LinkedInClient
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load env from project root AND from link_mcp/.env
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
load_dotenv(os.path.join(_LINK_MCP_DIR, ".env"))


def _build_client() -> LinkedInClient | None:
    """Build a LinkedInClient from environment cookies."""
    li_at = os.getenv("LINKEDIN_COOKIE", "")
    jsessionid = os.getenv("LINKEDIN_JSESSIONID", "")

    if not li_at or li_at.startswith("your-"):
        logger.warning("LINKEDIN_COOKIE not set – LinkedIn features disabled")
        return None
    if not jsessionid or jsessionid.startswith("your-"):
        logger.warning("LINKEDIN_JSESSIONID not set – LinkedIn features disabled")
        return None

    try:
        client = LinkedInClient(li_at_cookie=li_at, jsessionid_cookie=jsessionid)
        logger.info("✅ LinkedIn client initialised (cookie auth)")
        return client
    except Exception as e:
        logger.error(f"❌ LinkedIn client init failed: {e}")
        return None


class LinkedInTool(BaseTool):
    """LinkedIn integration tool using the linkd_mcp client."""

    name = "linkedin_tool"
    description = "Search LinkedIn for alumni, company info, and send connection requests"

    def __init__(self, college_name: str = "Manipal School of Information Science"):
        self.college_name = college_name
        self._client: LinkedInClient | None = None
        self._init_attempted = False

    # Lazy init so import never crashes even if creds are missing
    @property
    def client(self) -> LinkedInClient | None:
        if not self._init_attempted:
            self._init_attempted = True
            self._client = _build_client()
        return self._client

    # ── BaseTool interface ────────────────────────────────────────

    def execute(self, query: str = "", **kwargs) -> ToolResult:
        """Route to the correct LinkedIn action."""
        action = kwargs.get("action", "search_alumni")

        if self.client is None:
            return ToolResult(
                success=False,
                data=None,
                message="LinkedIn client not available. Set LINKEDIN_COOKIE and LINKEDIN_JSESSIONID in .env",
                tool_name=self.name,
                query=query,
            )

        try:
            if action == "search_alumni":
                return self._search_alumni(query, **kwargs)
            elif action == "get_company_info":
                return self._get_company_info(query, **kwargs)
            elif action == "send_connection_request":
                return self._send_connection_request(query, **kwargs)
            elif action == "get_profile_details":
                return self._get_profile_details(query, **kwargs)
            else:
                return ToolResult(
                    success=False, data=None,
                    message=f"Unknown LinkedIn action: {action}",
                    tool_name=self.name, query=query,
                )
        except Exception as e:
            logger.error(f"LinkedIn tool error ({action}): {e}")
            return ToolResult(
                success=False, data=None,
                message=f"LinkedIn error: {str(e)}",
                tool_name=self.name, query=query,
            )

    def get_capabilities(self) -> List[str]:
        return [
            "search_alumni",
            "get_company_info",
            "send_connection_request",
            "get_profile_details",
        ]

    def _get_parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query or company name",
                },
                "action": {
                    "type": "string",
                    "enum": ["search_alumni", "get_company_info", "send_connection_request", "get_profile_details"],
                    "description": "The LinkedIn action to perform",
                },
                "company": {
                    "type": "string",
                    "description": "Company name for alumni search or company info",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max number of results to return",
                    "default": 10,
                },
                "profile_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "LinkedIn profile IDs for connection requests or profile details",
                },
                "message": {
                    "type": "string",
                    "description": "Optional message for connection requests",
                },
            },
            "required": ["action"],
        }

    # ── Actions ───────────────────────────────────────────────────

    def _search_alumni(self, query: str, **kwargs) -> ToolResult:
        company = kwargs.get("company", "")
        limit = kwargs.get("limit", 10)

        if not company:
            return ToolResult(
                success=False, data=None,
                message="Company name is required for alumni search",
                tool_name=self.name, query=query,
            )

        logger.info(f"🔍 Searching alumni at {company} from {self.college_name} (limit={limit})")
        alumni = self.client.search_alumni(
            company_name=company,
            school=self.college_name,
            limit=limit,
        )

        # The client returns [{"error": ...}] on failure
        if alumni and isinstance(alumni[0], dict) and "error" in alumni[0]:
            return ToolResult(
                success=False, data=None,
                message=alumni[0]["error"],
                tool_name=self.name, query=query,
            )

        # Normalise to the schema the synthesizer expects
        profiles = []
        for person in alumni:
            profiles.append({
                "name": person.get("name", "N/A"),
                "headline": person.get("headline", "N/A"),
                "position": person.get("headline", "N/A"),
                "location": person.get("location", "N/A"),
                "current_company": person.get("current_company", company),
                "profile_url": person.get("profile_url", ""),
                "profile_id": person.get("profile_id", ""),
                "graduation_year": "N/A",
                "mutual_connections": 0,
            })

        return ToolResult(
            success=True,
            data={
                "profiles": profiles,
                "total_found": len(profiles),
                "company": company,
                "college": self.college_name,
            },
            message=f"Found {len(profiles)} alumni from {self.college_name} at {company}",
            tool_name=self.name,
            query=query,
        )

    def _get_company_info(self, query: str, **kwargs) -> ToolResult:
        company = kwargs.get("company", "")

        if not company:
            return ToolResult(
                success=False, data=None,
                message="Company name is required",
                tool_name=self.name, query=query,
            )

        logger.info(f"🏢 Fetching LinkedIn company info for {company}")
        info = self.client.get_company_info(company)

        if "error" in info:
            return ToolResult(
                success=False, data=None,
                message=info["error"],
                tool_name=self.name, query=query,
            )

        # Map to the schema the synthesizer expects
        data = {
            "name": info.get("name", company),
            "about": info.get("description", "N/A"),
            "industry": info.get("industry", "N/A"),
            "size": info.get("employee_count_range", info.get("employee_count", "N/A")),
            "headquarters": info.get("headquarters", "N/A"),
            "founded": info.get("founded_year", "N/A"),
            "specialties": info.get("specialties", []),
            "website": info.get("website", "N/A"),
            "linkedin_url": info.get("linkedin_url", "N/A"),
            "company_type": info.get("company_type", "N/A"),
            "tagline": info.get("tagline", "N/A"),
        }

        return ToolResult(
            success=True, data=data,
            message=f"Fetched LinkedIn info for {data['name']}",
            tool_name=self.name, query=query,
        )

    def _send_connection_request(self, query: str, **kwargs) -> ToolResult:
        profile_ids = kwargs.get("profile_ids", [])
        message = kwargs.get("message", "")

        if not profile_ids:
            return ToolResult(
                success=False, data=None,
                message="At least one profile_id is required",
                tool_name=self.name, query=query,
            )

        results = []
        for pid in profile_ids[:5]:  # cap at 5
            result = self.client.add_connection(profile_id=pid, message=message)
            results.append(result)

        successes = sum(1 for r in results if r.get("success"))

        return ToolResult(
            success=successes > 0,
            data={"results": results, "sent": successes, "total": len(results)},
            message=f"Sent {successes}/{len(results)} connection requests",
            tool_name=self.name, query=query,
        )

    def _get_profile_details(self, query: str, **kwargs) -> ToolResult:
        profile_ids = kwargs.get("profile_ids", [])

        if not profile_ids:
            return ToolResult(
                success=False, data=None,
                message="At least one profile_id is required",
                tool_name=self.name, query=query,
            )

        # Use the underlying linkedin-api client for full profile fetch
        client = self.client._get_client()
        profiles = []
        for pid in profile_ids[:5]:
            try:
                profile = client.get_profile(pid)
                profiles.append({
                    "name": f"{profile.get('firstName', '')} {profile.get('lastName', '')}".strip(),
                    "headline": profile.get("headline", "N/A"),
                    "location": profile.get("locationName", "N/A"),
                    "summary": (profile.get("summary") or "N/A")[:300],
                    "profile_url": f"https://www.linkedin.com/in/{pid}",
                })
            except Exception as e:
                logger.warning(f"Could not fetch profile {pid}: {e}")

        return ToolResult(
            success=len(profiles) > 0,
            data={"profiles": profiles},
            message=f"Fetched {len(profiles)} profile(s)",
            tool_name=self.name, query=query,
        )
