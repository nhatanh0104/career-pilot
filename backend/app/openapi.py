"""Print the API's OpenAPI spec as JSON: `python -m app.openapi > ../frontend/openapi.json`."""

import json

from app.main import app

if __name__ == "__main__":
    print(json.dumps(app.openapi(), indent=2))
