.PHONY: install api dev up down logs mcp mcp-google mcp-microsoft mcp-github clean help test eval

# Cross-platform: use `uv run` instead of hard-coded venv paths

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies
	uv sync
	@echo ""
	@echo "✅ Dependencies installed. Run 'make api' to start the backend."

# This machine only by default: the API has no login. NOVA_ALLOW_LAN=true opens
# it to the local network (and lets its origin guard accept LAN addresses);
# NOVA_HOST picks the address explicitly.
NOVA_HOST ?= $(if $(filter true 1 yes on,$(NOVA_ALLOW_LAN)),0.0.0.0,127.0.0.1)

api: ## Run the FastAPI backend (127.0.0.1:8000; NOVA_ALLOW_LAN=true for the LAN)
	@uv run uvicorn api.main:app --reload --host $(NOVA_HOST) --port 8000 --reload-exclude .venv

dev: ## Run the API and the web UI natively, together (Ctrl+C stops both)
	@./scripts/dev.sh

up: ## Build and start NOVA in containers (API, UI on :5173, code sandbox)
	@mkdir -p "$${NOVA_WORKSPACE:-$$HOME/NOVA}" "$${NOVA_SYS_DIR:-../nova-sys}" data
	docker compose up -d --build
	@echo ""
	@echo "✅ NOVA is starting at http://localhost:5173 (Ollama must be running on this machine)."

down: ## Stop the containers (data/ is kept)
	docker compose down

logs: ## Follow the containers' logs
	docker compose logs -f --tail=100

mcp: ## Run the MCP server (stdio)
	@uv run python -m nova_mcp.server

mcp-http: ## Run the MCP server (HTTP/SSE)
	@MCP_TRANSPORT=http uv run python -m nova_mcp.server

mcp-google: ## Run the Google MCP server (stdio)
	@uv run python -m nova_mcp.servers.google

mcp-microsoft: ## Run the Microsoft MCP server (stdio)
	@uv run python -m nova_mcp.servers.microsoft

mcp-github: ## Run the GitHub MCP server (stdio)
	@uv run python -m nova_mcp.servers.github

eval: ## Run the agent evals against the real model (ARGS="--tag files -n 3")
	@uv run python -m evals.run $(ARGS)

test: ## Run tests
	@uv run pytest tests/ -v

clean: ## Remove build artifacts and cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache build dist *.egg-info
