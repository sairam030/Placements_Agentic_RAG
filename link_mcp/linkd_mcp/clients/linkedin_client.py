"""
LinkedIn Client
Uses the `linkedin-api` package with li_at cookie authentication for all operations:
  - Company info lookup
  - People/alumni search
  - Messaging
"""

import re
from requests.cookies import RequestsCookieJar
from linkedin_api import Linkedin


class LinkedInClient:
    """
    Unified LinkedIn client using cookie-based authentication.
    Handles company lookup, alumni search, and messaging.
    """

    def __init__(self, li_at_cookie: str, jsessionid_cookie: str):
        """
        Initialize the client with LinkedIn cookies.

        Args:
            li_at_cookie: The li_at cookie value from your browser session.
            jsessionid_cookie: The JSESSIONID cookie value from your browser session.
        """
        self.li_at_cookie = li_at_cookie
        self.jsessionid_cookie = jsessionid_cookie
        self._client: Linkedin | None = None

    def _get_client(self) -> Linkedin:
        """Lazily initialize the LinkedIn client with cookie auth."""
        if self._client is None:
            cookie_jar = RequestsCookieJar()
            cookie_jar.set("li_at", self.li_at_cookie, domain=".linkedin.com", path="/")
            cookie_jar.set("JSESSIONID", self.jsessionid_cookie, domain=".linkedin.com", path="/")
            self._client = Linkedin("", "", cookies=cookie_jar)
        return self._client

    # ── Company Info ──────────────────────────────────────────────

    def _resolve_company(self, company_name: str) -> tuple[str, str]:
        """
        Resolve a company name to its URN ID and universal name.

        Returns:
            Tuple of (urn_id, universal_name).
        """
        client = self._get_client()
        results = client.search_companies(keywords=company_name, limit=1)
        if not results:
            return ("", "")

        urn_id = results[0].get("urn_id", "")
        # search_companies doesn't always return universalName,
        # so we derive slugs to try with get_company
        return (urn_id, results[0].get("name", company_name))

    def get_company_info(self, company_name: str) -> dict:
        """
        Get detailed company information from LinkedIn.

        Args:
            company_name: The company name or LinkedIn company username.

        Returns:
            Dictionary with formatted company details.
        """
        try:
            client = self._get_client()
            urn_id, display_name = self._resolve_company(company_name)

            if not urn_id and not display_name:
                return {"error": f"No company found matching '{company_name}'."}

            # Try multiple slug variations to find the company profile
            slugs_to_try = [
                company_name.lower().replace(" ", "-").replace(",", ""),           # "intel corporation" -> "intel-corporation"
                company_name.lower().replace(" ", "").replace(",", ""),             # "intel corporation" -> "intelcorporation"
                company_name.lower().replace(" ", "-"),                             # keep commas
                display_name.lower().replace(" ", "-").replace(",", ""),            # from search result name
            ]
            # Deduplicate while preserving order
            seen = set()
            slugs_to_try = [s for s in slugs_to_try if not (s in seen or seen.add(s))]

            company = None
            for slug in slugs_to_try:
                try:
                    company = client.get_company(slug)
                    if company and company.get("name"):
                        break
                except Exception:
                    continue

            if not company or not company.get("name"):
                # Return basic info from search
                return {
                    "name": display_name,
                    "urn_id": urn_id,
                    "linkedin_url": f"https://www.linkedin.com/company/{urn_id}",
                    "note": "Limited data available. Try using the exact LinkedIn company slug.",
                }

            return self._format_company(company)

        except Exception as e:
            return {"error": f"Failed to get company info: {str(e)}"}

    # ── Alumni Search ─────────────────────────────────────────────

    def search_alumni(
        self,
        company_name: str,
        school: str = "Manipal School of Information Science",
        limit: int = 10,
    ) -> list[dict]:
        """
        Search for people from a school who work at a given company.

        Uses LinkedIn's Voyager GraphQL API to search people, then
        fetches each profile's education data to verify they actually
        attended the specified school.

        Args:
            company_name: Company to search alumni at.
            school: School/university name.
            limit: Maximum number of results.

        Returns:
            List of formatted person profiles with verified education.
        """
        try:
            client = self._get_client()

            # Resolve company name to URN ID
            urn_id, _ = self._resolve_company(company_name)

            if not urn_id:
                return []

            # Search for people at the company with school keyword
            # (cast a wider net to fetch more candidates - request more than limit
            # since we'll filter by education afterward)
            search_limit = min(limit * 3, 50)  # Request 3x more candidates for filtering
            url = (
                f'/graphql?variables='
                f'(start:0,count:{search_limit},origin:COMPANY_PAGE_CANNED_SEARCH,'
                f'query:(flagshipSearchIntent:SEARCH_SRP,'
                f'queryParameters:List('
                f'(key:currentCompany,value:List({urn_id})),'
                f'(key:keywords,value:List({school})),'
                f'(key:resultType,value:List(PEOPLE))'
                f'),includeFiltersInResponse:false))'
                f'&queryId=voyagerSearchDashClusters.b0928897b71bd00a5a7291755dcd64f0'
            )

            response = client._fetch(url)
            data = response.json()

            # Parse the GraphQL response
            clusters = data.get('data', {}).get('searchDashClustersByAll', {})
            elements = clusters.get('elements', [])

            # Extract profile IDs from search results
            candidates = []
            for elem in elements:
                items = elem.get('items', [])
                for item in items:
                    entity = item.get('item', {}).get('entityResult', {})
                    if entity:
                        title = entity.get('title', {}).get('text', 'N/A')
                        subtitle = entity.get('primarySubtitle', {}).get('text', 'N/A')
                        secondary_subtitle = entity.get('secondarySubtitle', {}).get('text', '')
                        nav_url = entity.get('navigationUrl', '')
                        
                        # Extract profile ID
                        if '/in/' in nav_url:
                            profile_id = nav_url.split('/in/')[1].split('?')[0].rstrip('/')
                            candidates.append({
                                'profile_id': profile_id,
                                'name': title,
                                'headline': subtitle,
                                'location': secondary_subtitle,
                                'profile_url': f'https://www.linkedin.com/in/{profile_id}',
                            })
            
            # Now verify each candidate's education
            verified_alumni = []
            school_lower = school.lower()
            
            for candidate in candidates:
                if len(verified_alumni) >= limit:
                    break
                    
                try:
                    # Fetch profile education data
                    profile_id = candidate['profile_id']
                    edu_url = (
                        f'{client.client.API_BASE_URL}/identity/dash/profiles?'
                        f'q=memberIdentity&memberIdentity={profile_id}&'
                        f'decorationId=com.linkedin.voyager.dash.deco.identity.profile.TopCardSupplementary-115'
                    )
                    
                    edu_res = client.client.session.get(
                        edu_url, 
                        headers=client.client.session.headers,
                        allow_redirects=False,  # Prevent redirect loops
                        timeout=10
                    )
                    
                    if edu_res.status_code == 200:
                        edu_data = edu_res.json()
                        elements = edu_data.get('elements', [])
                        
                        if elements:
                            profile = elements[0]
                            top_education = profile.get('profileTopEducation', {})
                            edu_elements = top_education.get('elements', [])
                            
                            # Check if any education entry matches the target school
                            for edu_entry in edu_elements:
                                school_info = edu_entry.get('school', {})
                                school_name = school_info.get('name', '')
                                
                                # Match school name (case-insensitive, partial match)
                                if school_lower in school_name.lower() or school_name.lower() in school_lower:
                                    verified_alumni.append(candidate)
                                    break
                except Exception:
                    # Skip profiles that fail to fetch (timeout, redirect, etc.)
                    continue
            
            return verified_alumni

        except Exception as e:
            return [{"error": f"Failed to search alumni: {str(e)}"}]

    # ── Messaging & Connections ───────────────────────────────────

    def add_connection(self, profile_id: str, message: str = "") -> dict:
        """
        Send a connection request to a LinkedIn user.

        Args:
            profile_id: LinkedIn profile ID or full profile URL.
            message: Optional message to include with the connection request.

        Returns:
            Dictionary with success status and details.
        """
        profile_id = self._extract_profile_id(profile_id)

        if not profile_id:
            return {
                "success": False,
                "error": "Invalid profile URL or ID. Expected: 'john-doe-123' or 'https://linkedin.com/in/john-doe-123'",
            }

        try:
            client = self._get_client()

            # Send connection request
            # Note: message is optional and only used for 2nd/3rd degree connections
            client.add_connection(profile_public_id=profile_id, message=message)

            return {
                "success": True,
                "message": f"Connection request sent successfully to {profile_id}.",
                "recipient_profile": f"https://www.linkedin.com/in/{profile_id}",
            }

        except Exception as e:
            error_msg = str(e)
            if "CHALLENGE" in error_msg.upper():
                return {
                    "success": False,
                    "error": "LinkedIn challenge detected. Your li_at cookie may have expired. "
                    "Re-extract it from your browser.",
                }
            if "400" in error_msg or "already connected" in error_msg.lower():
                return {
                    "success": False,
                    "error": f"Cannot send connection request. You may already be connected or the request is pending.",
                }
            return {"success": False, "error": f"Failed to send connection request: {error_msg}"}

    def send_message(self, profile_id: str, message_text: str) -> dict:
        """
        Send a direct message to a LinkedIn user.

        Args:
            profile_id: LinkedIn profile ID or full profile URL.
            message_text: The message content to send.

        Returns:
            Dictionary with success status and details.
        """
        profile_id = self._extract_profile_id(profile_id)

        if not profile_id:
            return {
                "success": False,
                "error": "Invalid profile URL or ID. Expected: 'john-doe-123' or 'https://linkedin.com/in/john-doe-123'",
            }

        if not message_text.strip():
            return {"success": False, "error": "Message text cannot be empty."}

        try:
            client = self._get_client()

            # Get the profile to find the URN for messaging
            profile = client.get_profile(profile_id)
            if not profile:
                return {"success": False, "error": f"Could not find profile '{profile_id}'."}

            member_urn_id = profile.get("profile_id") or profile.get("member_urn_id")
            if not member_urn_id:
                member_urn_id = profile_id

            # Send the message
            client.send_message(message_body=message_text, recipients=[member_urn_id])

            return {
                "success": True,
                "message": f"Message sent successfully to {profile.get('firstName', '')} {profile.get('lastName', profile_id)}.",
                "recipient_profile": f"https://www.linkedin.com/in/{profile_id}",
            }

        except Exception as e:
            error_msg = str(e)
            if "CHALLENGE" in error_msg.upper():
                return {
                    "success": False,
                    "error": "LinkedIn challenge detected. Your li_at cookie may have expired. "
                    "Re-extract it from your browser.",
                }
            return {"success": False, "error": f"Failed to send message: {error_msg}"}

    # ── Formatting Helpers ────────────────────────────────────────

    def _format_company(self, company: dict) -> dict:
        """Format detailed company data."""
        return {
            "name": company.get("name", "N/A"),
            "description": company.get("description", "N/A"),
            "tagline": company.get("tagline", "N/A"),
            "industry": self._extract_industry(company),
            "website": company.get("callToAction", {}).get("url", company.get("companyPageUrl", "N/A")),
            "employee_count": company.get("staffCount", "N/A"),
            "employee_count_range": self._extract_staff_range(company),
            "headquarters": self._extract_headquarters(company),
            "founded_year": (company.get("foundedOn") or {}).get("year", "N/A"),
            "specialties": company.get("specialities", company.get("specialties", [])),
            "company_type": company.get("companyType", {}).get("localizedName", "N/A"),
            "linkedin_url": f"https://www.linkedin.com/company/{company.get('universalName', '')}",
            "logo": company.get("logo", {}).get("image", {}).get("rootUrl", "N/A") if isinstance(company.get("logo"), dict) else "N/A",
        }

    def _format_search_company(self, result: dict) -> dict:
        """Format company data from search results (less detail)."""
        return {
            "name": result.get("name", "N/A"),
            "headline": result.get("headline", "N/A"),
            "location": result.get("location", "N/A"),
            "linkedin_url": f"https://www.linkedin.com/company/{result.get('universalName', result.get('urn_id', ''))}",
        }

    def _format_person(self, person: dict) -> dict:
        """Format person data from search results."""
        public_id = person.get("public_id", "")
        return {
            "name": person.get("name", "N/A"),
            "headline": person.get("jobtitle", person.get("headline", "N/A")),
            "location": person.get("location", "N/A"),
            "current_company": person.get("company", "N/A"),
            "profile_url": f"https://www.linkedin.com/in/{public_id}" if public_id else "N/A",
            "profile_id": public_id,
        }

    @staticmethod
    def _extract_industry(company: dict) -> str:
        industries = company.get("companyIndustries", [])
        if industries:
            return industries[0].get("localizedName", "N/A")
        return company.get("industry", {}).get("localizedName", "N/A") if isinstance(company.get("industry"), dict) else "N/A"

    @staticmethod
    def _extract_headquarters(company: dict) -> str:
        hq = company.get("headquarter", {})
        if hq:
            parts = [hq.get("city", ""), hq.get("geographicArea", ""), hq.get("country", "")]
            return ", ".join(p for p in parts if p)
        return "N/A"

    @staticmethod
    def _extract_staff_range(company: dict) -> str:
        sr = company.get("staffCountRange", {})
        if sr:
            start = sr.get("start", "")
            end = sr.get("end", "")
            if start and end:
                return f"{start}-{end}"
            elif start:
                return f"{start}+"
        return "N/A"

    @staticmethod
    def _extract_profile_id(profile_input: str) -> str | None:
        """Extract LinkedIn profile ID from a URL or return as-is."""
        profile_input = profile_input.strip().rstrip("/")
        url_pattern = r"(?:https?://)?(?:www\.)?linkedin\.com/in/([a-zA-Z0-9\-]+)"
        match = re.match(url_pattern, profile_input)
        if match:
            return match.group(1)
        if re.match(r"^[a-zA-Z0-9\-]+$", profile_input):
            return profile_input
        return None
