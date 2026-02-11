# 🔗 LinkedIn MCP Server (`linkd-mcp`)

An MCP (Model Context Protocol) server that provides LinkedIn integration tools for RAG systems. Search companies, find alumni from **Manipal School of Information Science**, and send outreach messages — all through standardized MCP tools.

## ✨ Tools

| Tool | Description |
|------|-------------|
| `get_company_info` | Look up company details (description, industry, website, employee count, specialties) |
| `search_alumni` | Find Manipal SoIS alumni at a specific company (verifies education data) |
| `add_connection` | Send a LinkedIn connection request to someone |
| `send_message` | Send a LinkedIn direct message to a 1st-degree connection |

## 🚀 Quick Setup

### 1. Get Your LinkedIn Cookies

1. Open [linkedin.com](https://linkedin.com) in your browser and log in
2. Open DevTools: `F12` (or `Ctrl+Shift+I`)
3. Go to **Application** tab → **Cookies** → `https://www.linkedin.com`
4. Find and copy both:
   - `li_at` cookie value
   - `JSESSIONID` cookie value

### 2. Configure Environment

```bash
cp .env.example .env
```

Edit `.env`:
```env
LINKEDIN_COOKIE=your-li_at-cookie-value
LINKEDIN_JSESSIONID=your-jsessionid-cookie-value
```

### 3. Install Dependencies

```bash
source venv/bin/activate
pip install "mcp[cli]>=1.2.0" "linkedin-api>=2.2.0" "python-dotenv>=1.0.0"
```

### 4. Run & Test

```bash
# Test with MCP Inspector (interactive browser UI)
mcp dev server.py

# Or run directly (stdio transport for MCP clients)
python server.py
```

## 🔌 Connect to Claude Desktop

Add this to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "linkd-mcp": {
      "command": "/home/ram/linkd_mcp/venv/bin/python",
      "args": ["/home/ram/linkd_mcp/server.py"]
    }
  }
}
```

## 📁 Project Structure

```
linkd_mcp/
├── server.py                 # Main MCP server (3 tools)
├── clients/
│   ├── __init__.py
│   └── linkedin_client.py    # Unified LinkedIn client (cookie auth)
├── .env.example              # Template for credentials
├── pyproject.toml            # Project dependencies
└── README.md
```

## ⚠️ Important Notes

- **Cookie expires periodically** — re-extract from your browser when things stop working.
- Uses the **unofficial `linkedin-api`** package — use cautiously, may violate LinkedIn ToS.
- Your LinkedIn account could face restrictions if used aggressively. Keep usage moderate.
