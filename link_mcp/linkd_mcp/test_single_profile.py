#!/usr/bin/env python3
"""
Quick test: Send connection request and message to a specific profile
"""

import os
from dotenv import load_dotenv
from clients.linkedin_client import LinkedInClient

load_dotenv()

# Check cookies
if not os.getenv('LINKEDIN_COOKIE') or not os.getenv('LINKEDIN_JSESSIONID'):
    print("❌ ERROR: LinkedIn cookies not found in .env file")
    print("Please set LINKEDIN_COOKIE and LINKEDIN_JSESSIONID")
    exit(1)

print("✅ LinkedIn cookies found\n")

# Initialize client
client = LinkedInClient(
    li_at_cookie=os.getenv('LINKEDIN_COOKIE'),
    jsessionid_cookie=os.getenv('LINKEDIN_JSESSIONID'),
)

# Target profile
profile_url = "https://www.linkedin.com/in/sa-sai-ram/"

print("=" * 70)
print("Testing LinkedIn Connection & Messaging")
print("=" * 70)
print(f"\nTarget Profile: {profile_url}\n")

# Test 1: Send Connection Request
print("=" * 70)
print("TEST 1: Send Connection Request")
print("=" * 70)

connection_message = """Hi! I'm testing my LinkedIn automation tool built with the Model Context Protocol. Would love to connect!"""

print(f"\nSending connection request with message:")
print(f'"{connection_message}"\n')

try:
    result = client.add_connection(
        profile_id=profile_url,
        message=connection_message
    )
    
    if result.get('success'):
        print(f"✅ SUCCESS: {result.get('message')}")
        print(f"   Profile: {result.get('recipient_profile')}")
    else:
        print(f"❌ FAILED: {result.get('error')}")
        
except Exception as e:
    print(f"❌ ERROR: {str(e)}")

# Test 2: Send Direct Message
print(f"\n{'=' * 70}")
print("TEST 2: Send Direct Message")
print("=" * 70)

direct_message = """Hi! This is a test message from my LinkedIn MCP server. Hope you're doing well!"""

print(f"\nAttempting to send direct message:")
print(f'"{direct_message}"\n')

try:
    result = client.send_message(
        profile_id=profile_url,
        message_text=direct_message
    )
    
    if result.get('success'):
        print(f"✅ SUCCESS: {result.get('message')}")
        print(f"   Profile: {result.get('recipient_profile')}")
    else:
        print(f"❌ FAILED: {result.get('error')}")
        print("\n💡 NOTE: You can only send messages to 1st-degree connections.")
        print("   If the connection request above succeeded, wait for them to accept first.")
        
except Exception as e:
    print(f"❌ ERROR: {str(e)}")

print(f"\n{'=' * 70}")
print("SUMMARY")
print("=" * 70)
print("\n📝 What happened:")
print("  1. Connection request was sent (or failed if already connected/pending)")
print("  2. Direct message was attempted (will fail if not connected)")
print("\n⏳ Next steps:")
print("  • Wait for the person to accept your connection request")
print("  • Once connected, you can send direct messages")
print("  • Check your LinkedIn for confirmation")
