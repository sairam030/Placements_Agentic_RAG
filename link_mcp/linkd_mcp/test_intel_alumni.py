"""
Test Script: Find Manipal SoIS Alumni at Intel
===============================================
Tests the full MCP server flow:
  1. Get Intel company info
  2. Search for Manipal School of Information Science alumni at Intel
  3. Display results ready for outreach

Usage:
  source venv/bin/activate
  python test_intel_alumni.py

Requires: LINKEDIN_COOKIE set in .env
"""

import asyncio
import json
import os
import sys
from dotenv import load_dotenv

load_dotenv()


def check_cookies():
    """Verify the LinkedIn cookies are configured."""
    cookie = os.getenv("LINKEDIN_COOKIE", "")
    jsessionid = os.getenv("LINKEDIN_JSESSIONID", "")

    if not cookie or cookie == "your-li_at-cookie-here" or not jsessionid or jsessionid == "your-jsessionid-cookie-here":
        print("❌ LinkedIn cookies not set!")
        print()
        print("To fix:")
        print("  1. Log into LinkedIn in your browser")
        print("  2. Open DevTools (F12) → Application → Cookies → linkedin.com")
        print("  3. Copy BOTH cookie values:")
        print("     • li_at")
        print("     • JSESSIONID")
        print("  4. Create .env file: cp .env.example .env")
        print("  5. Paste both values into .env")
        sys.exit(1)
    print("✅ LinkedIn cookies found (li_at + JSESSIONID)")


async def test_company_info():
    """Test 1: Get Intel company info."""
    from server import get_company_info

    print("\n" + "=" * 60)
    print("TEST 1: Get Intel Company Info")
    print("=" * 60)

    result = await get_company_info("ericsson")
    data = json.loads(result)

    if data.get("status") == "error":
        print(f"❌ Error: {data['message']}")
        return False

    company = data.get("company", {})
    print(f"  Name:          {company.get('name', 'N/A')}")
    print(f"  Industry:      {company.get('industry', 'N/A')}")
    print(f"  Website:       {company.get('website', 'N/A')}")
    print(f"  Employees:     {company.get('employee_count', 'N/A')}")
    print(f"  Range:         {company.get('employee_count_range', 'N/A')}")
    print(f"  Headquarters:  {company.get('headquarters', 'N/A')}")
    print(f"  Founded:       {company.get('founded_year', 'N/A')}")
    print(f"  Description:   {(company.get('description', 'N/A') or 'N/A')[:150]}...")
    print(f"  LinkedIn URL:  {company.get('linkedin_url', 'N/A')}")

    specialties = company.get("specialties", [])
    if specialties:
        print(f"  Specialties:   {', '.join(specialties[:5])}")

    print("✅ Company info retrieved successfully!")
    return True


async def test_alumni_search():
    """Test 2: Search for Manipal SoIS alumni at Intel."""
    from server import search_alumni

    print("\n" + "=" * 60)
    print("TEST 2: Search Alumni — Manipal SoIS at Intel")
    print("=" * 60)

    result = await search_alumni(company_name="ericsson", limit=10)
    data = json.loads(result)

    if data.get("status") == "error":
        print(f"❌ Error: {data['message']}")
        return False

    alumni = data.get("alumni", [])
    count = data.get("count", 0)

    print(f"  {data.get('message', '')}")
    print()

    if count == 0:
        print("  No alumni found. This could mean:")
        print("  - No one from Manipal SoIS currently works at Intel on LinkedIn")
        print("  - The search keywords didn't match exactly")
        print("  (The tool still works — just no results for this query)")
        return True

    for i, person in enumerate(alumni, 1):
        print(f"  [{i}] {person.get('name', 'N/A')}")
        print(f"      Headline:  {person.get('headline', 'N/A')}")
        print(f"      Company:   {person.get('current_company', 'N/A')}")
        print(f"      Location:  {person.get('location', 'N/A')}")
        print(f"      Profile:   {person.get('profile_url', 'N/A')}")
        print()

    print(f"✅ Found {count} alumni! You can use send_message with their profile URLs.")
    return True


async def main():
    print("🔗 LinkedIn MCP Server — Integration Test")
    print("  Target: Intel + Manipal School of Information Science")
    print()

    # Check cookie
    check_cookies()

    # Run tests
    results = []

    print("\n⏳ Fetching Intel company info...")
    results.append(await test_company_info())

    print("\n⏳ Searching for alumni at Intel...")
    results.append(await test_alumni_search())

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"  Tests passed: {passed}/{total}")

    if all(results):
        print("  🎉 All tests passed! Your MCP server is working.")
        print()
        print("  Next steps:")
        print("    • Run 'mcp dev server.py' to test interactively")
        print("    • Use send_message tool with a profile URL to reach out")
        print("    • Connect to your RAG system for automated outreach")
    else:
        print("  ⚠️  Some tests failed. Check the errors above.")
        print("  Common fixes:")
        print("    • Refresh your li_at cookie (it expires periodically)")
        print("    • Check your internet connection")


if __name__ == "__main__":
    asyncio.run(main())
