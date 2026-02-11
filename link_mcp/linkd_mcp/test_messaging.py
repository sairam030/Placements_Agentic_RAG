#!/usr/bin/env python3
"""
Test script for LinkedIn messaging and connection features.

This tests:
1. Sending a direct message to a LinkedIn profile
2. Sending a connection request to a LinkedIn profile
"""

import os
from dotenv import load_dotenv
from clients.linkedin_client import LinkedInClient

# Load environment variables
load_dotenv()

# Initialize client
client = LinkedInClient(
    li_at_cookie=os.getenv('LINKEDIN_COOKIE'),
    jsessionid_cookie=os.getenv('LINKEDIN_JSESSIONID'),
)

print("🔗 LinkedIn MCP Server — Messaging & Connection Test\n")

# Check cookies
if not os.getenv('LINKEDIN_COOKIE') or not os.getenv('LINKEDIN_JSESSIONID'):
    print("❌ Error: LinkedIn cookies not found in .env file")
    print("   Please set LINKEDIN_COOKIE and LINKEDIN_JSESSIONID")
    exit(1)

print("✅ LinkedIn cookies found\n")

# Test profile - use a profile from your network
# You can replace this with any LinkedIn profile URL or ID
test_profile = input("Enter a LinkedIn profile URL or ID to test: ").strip()

if not test_profile:
    print("❌ No profile provided. Exiting.")
    exit(1)

print(f"\n{'='*60}")
print("TEST 1: Send Connection Request")
print('='*60)

try:
    # Note: We need to add this method to the client
    result = client.add_connection(
        profile_id=test_profile,
        message="Hi! I'm testing my LinkedIn automation tool. Would love to connect!"
    )
    
    if result.get('success'):
        print(f"✅ {result.get('message')}")
    else:
        print(f"❌ Error: {result.get('error')}")
except AttributeError:
    print("⚠️  add_connection method not yet implemented in LinkedInClient")
    print("   We'll add this feature next")
except Exception as e:
    print(f"❌ Error: {str(e)}")

print(f"\n{'='*60}")
print("TEST 2: Send Direct Message")
print('='*60)

message = "Hi! This is a test message from my LinkedIn automation tool."
print(f"\nMessage to send: \"{message}\"\n")

try:
    result = client.send_message(
        profile_id=test_profile,
        message_text=message
    )
    
    if result.get('success'):
        print(f"✅ {result.get('message')}")
        print(f"   Profile: {result.get('recipient_profile')}")
    else:
        print(f"❌ Error: {result.get('error')}")
except Exception as e:
    print(f"❌ Error: {str(e)}")

print(f"\n{'='*60}")
print("SUMMARY")
print('='*60)
print("\n⚠️  IMPORTANT NOTES:")
print("  • You can only message 1st-degree connections")
print("  • Connection requests may require a message for 2nd/3rd degree")
print("  • LinkedIn rate limits apply (avoid sending too many at once)")
print("  • Your cookies may expire - refresh them from your browser")
print("\nNext steps:")
print("  • Test with profiles from your network")
print("  • Use in your RAG system for automated outreach")
