#!/usr/bin/env python3
"""
Demo: Test LinkedIn messaging and connection features

This demonstrates how the MCP server can:
1. Send connection requests
2. Send direct messages

IMPORTANT: 
- You can only send messages to 1st-degree connections
- For 2nd/3rd degree connections, send a connection request first
- LinkedIn may rate-limit you if you send too many at once
"""

import os
from dotenv import load_dotenv
from clients.linkedin_client import LinkedInClient

load_dotenv()

def main():
    print("=" * 70)
    print("LinkedIn MCP — Messaging & Connection Test")
    print("=" * 70)
    
    # Check if cookies are set
    if not os.getenv('LINKEDIN_COOKIE') or not os.getenv('LINKEDIN_JSESSIONID'):
        print("\n❌ ERROR: LinkedIn cookies not found!")
        print("\nTo fix this:")
        print("1. Open LinkedIn in your browser")
        print("2. Press F12 → Application → Cookies → https://www.linkedin.com")
        print("3. Copy the values for 'li_at' and 'JSESSIONID'")
        print("4. Add them to your .env file:")
        print("   LINKEDIN_COOKIE=<your-li_at-value>")
        print("   LINKEDIN_JSESSIONID=<your-jsessionid-value>")
        return
    
    print("\n✅ LinkedIn cookies found")
    
    # Initialize client
    client = LinkedInClient(
        li_at_cookie=os.getenv('LINKEDIN_COOKIE'),
        jsessionid_cookie=os.getenv('LINKEDIN_JSESSIONID'),
    )
    
    print("\n" + "=" * 70)
    print("FEATURE 1: Add Connection")
    print("=" * 70)
    print("\nSends a connection request to a LinkedIn profile.")
    print("Use this for people you're not connected with yet.\n")
    
    # Example profile (won't actually send unless you uncomment and add a real profile)
    test_profile_1 = "https://www.linkedin.com/in/sa-sai-ram/"
    
    print(f"Example code:")
    print(f'''
    result = client.add_connection(
        profile_id="{test_profile_1}",
        message="Hi! I noticed we both studied at Manipal. Would love to connect!"
    )
    ''')
    
    print("\n⚠️  Note: Uncomment and replace with a real profile ID to test")
    
    print("\n" + "=" * 70)
    print("FEATURE 2: Send Message")
    print("=" * 70)
    print("\nSends a direct message to a 1st-degree connection.")
    print("You must be connected with the person first.\n")
    
    test_profile_2 = "YOUR-CONNECTED-PROFILE-ID-HERE"
    
    print(f"Example code:")
    print(f'''
    result = client.send_message(
        profile_id="{test_profile_2}",
        message_text="Hi! I'm reaching out about potential collaboration opportunities."
    )
    ''')
    
    print("\n⚠️  Note: Uncomment and replace with a real profile ID to test")
    
    print("\n" + "=" * 70)
    print("FULL WORKFLOW EXAMPLE")
    print("=" * 70)
    print('''
1. Search for alumni at a company:
   alumni = client.search_alumni("Intel Corporation", "Manipal School of Information Science")

2. For each alumnus, send a connection request:
   for person in alumni:
       result = client.add_connection(
           profile_id=person["profile_id"],
           message="Hi! Fellow Manipal alum here. Would love to connect!"
       )

3. After they accept, send a personalized message:
   result = client.send_message(
       profile_id=person["profile_id"],
       message_text="Thanks for connecting! I'm interested in learning about..."
   )
    ''')
    
    print("\n" + "=" * 70)
    print("TESTING INSTRUCTIONS")
    print("=" * 70)
    print("""
To test these features:

1. Make sure your LinkedIn cookies are fresh (not expired)
2. Edit test_messaging_demo.py and replace:
   - test_profile_1 with a LinkedIn profile ID (for connection request)
   - test_profile_2 with a profile ID of someone you're connected with
3. Uncomment the actual function calls at the bottom of this file
4. Run: python test_messaging_demo.py

WARNINGS:
• Don't spam - LinkedIn will rate limit or ban you
• Only message people you have a legitimate reason to contact
• Include personalized messages, not generic templates
• Test with 1-2 profiles first before scaling up
    """)
    
    print("\n✅ Setup complete! Edit this file to test with real profiles.")
    
    # Uncomment these to test with real profiles:
    print("\n" + "=" * 70)
    print("TESTING...")
    print("=" * 70)
    
    # Test connection request
    result1 = client.add_connection(
        profile_id="https://www.linkedin.com/in/sa-sai-ram/",
        message="Hi! Would love to connect!"
    )
    print(f"\nConnection request result: {result1}")
    
    # # Test message
    # result2 = client.send_message(
    #     profile_id="your-connected-profile-id-here",
    #     message_text="Hi! This is a test message."
    # )
    # print(f"\nMessage result: {result2}")

if __name__ == "__main__":
    main()
