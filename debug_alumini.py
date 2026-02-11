"""
Debug LinkedIn Alumni Search
"""

import os
from dotenv import load_dotenv
from linkedin_mcp_server.linkedin_client import LinkedInClient
import json

load_dotenv()

def test_alumni_search():
    print("🔍 Debugging Alumni Search\n")
    
    # Initialize client
    client = LinkedInClient(
        username=os.getenv('LINKEDIN_EMAIL'),
        password=os.getenv('LINKEDIN_PASSWORD')
    )
    
    # Test different search strategies
    test_cases = [
        {
            'company': 'Google',
            'school': 'Stanford University',
            'limit': 5
        },
        {
            'company': 'Microsoft',
            'school': 'MIT',
            'limit': 5
        },
        {
            'company': 'Amazon',
            'school': 'University of Washington',
            'limit': 5
        },
        # ADD YOUR COLLEGE HERE
        {
            'company': 'Google',
            'school': 'YOUR_COLLEGE_NAME',  # Change this
            'limit': 10
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*60}")
        print(f"Test {i}: {test['school']} → {test['company']}")
        print('='*60)
        
        try:
            # Try different search approaches
            
            # Approach 1: Direct search
            print("\n📍 Approach 1: Direct alumni search")
            alumni = client.search_alumni(
                company_name=test['company'],
                school_name=test['school'],
                limit=test['limit']
            )
            
            if alumni:
                print(f"✅ Found {len(alumni)} alumni")
                for person in alumni[:2]:  # Show first 2
                    print(f"\n  👤 {person['name']}")
                    print(f"     Position: {person['current_position']}")
                    print(f"     Location: {person['location']}")
            else:
                print("⚠️  No alumni found with direct search")
                
                # Approach 2: Try broader search
                print("\n📍 Approach 2: Broader people search")
                broad_search = client.api.search_people(
                    keywords=test['school'],
                    current_company=[test['company']],
                    limit=5
                )
                
                if broad_search:
                    print(f"✅ Found {len(broad_search)} people in broader search")
                    print("\nSample results:")
                    print(json.dumps(broad_search[0], indent=2))
                else:
                    print("⚠️  Still no results")
                    
                    # Approach 3: Company-only search
                    print("\n📍 Approach 3: Search company employees only")
                    company_search = client.api.search_people(
                        current_company=[test['company']],
                        limit=5
                    )
                    
                    if company_search:
                        print(f"✅ Found {len(company_search)} employees at {test['company']}")
                        print("\nSample employee:")
                        print(json.dumps(company_search[0], indent=2))
                
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_alumni_search()
