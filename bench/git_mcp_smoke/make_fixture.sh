#!/usr/bin/env bash
set -euo pipefail
FIX="${1:-/tmp/rebar-arch-fixture}"
rm -rf "$FIX"
mkdir -p "$FIX/archdemo" "$FIX/tests"
cat > "$FIX/archdemo/__init__.py" <<'PY'
"""archdemo package."""
PY
cat > "$FIX/archdemo/models.py" <<'PY'
from dataclasses import dataclass

@dataclass
class Item:
    id: int
    name: str
    price: float
PY
cat > "$FIX/archdemo/store.py" <<'PY'
from .models import Item

class Store:
    def __init__(self):
        self._items = {}

    def put(self, item):
        self._items[item.id] = item

    def get(self, item_id):
        return self._items.get(item_id)

    def all(self):
        return list(self._items.values())
PY
cat > "$FIX/archdemo/service.py" <<'PY'
from .store import Store
from .models import Item

class CatalogService:
    def __init__(self, store):
        self.store = store

    def create_item(self, name, price):
        item = Item(id=len(self.store.all()) + 1, name=name, price=price)
        self.store.put(item)
        return item

    def total_value(self):
        return sum(item.price for item in self.store.all())
PY
cat > "$FIX/archdemo/api.py" <<'PY'
import json
from .service import CatalogService

class Api:
    def __init__(self, service):
        self.service = service

    def handle(self, method, path, body=None):
        if method == "POST" and path == "/items":
            data = json.loads(body or "{}")
            item = self.service.create_item(data["name"], data["price"])
            return 201, {"id": item.id, "name": item.name, "price": item.price}
        if method == "GET" and path == "/total":
            return 200, {"total": self.service.total_value()}
        return 404, {"error": "not found"}
PY
cat > "$FIX/archdemo/cli.py" <<'PY'
from .store import Store
from .service import CatalogService
from .api import Api

def main():
    api = Api(CatalogService(Store()))
    print(api.handle("GET", "/total"))

if __name__ == "__main__":
    main()
PY
cat > "$FIX/tests/test_api.py" <<'PY'
from archdemo.api import Api
from archdemo.service import CatalogService
from archdemo.store import Store

def test_create_and_total():
    api = Api(CatalogService(Store()))
    status, item = api.handle("POST", "/items", '{"name": "pen", "price": 2.5}')
    assert status == 201 and item["id"] == 1
    status, total = api.handle("GET", "/total")
    assert status == 200 and total["total"] == 2.5
PY
cat > "$FIX/pyproject.toml" <<'EOF'
[project]
name = "archdemo"
version = "0.1.0"
EOF
cd "$FIX"
git init -q -b main
git add .
git -c user.name=fixture -c user.email=fixture@example.invalid commit -q -m "initial archdemo"
