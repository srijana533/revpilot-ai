"""Run only against a dedicated QA API. Creates disposable accounts and workspace data."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import httpx

PASSWORD = "workspace-qa-only-password"
FILE = b"id,date,amount\nreport-001,2026-01-03,112.00\n"


def create_account(http: httpx.Client) -> dict[str, str]:
    result = http.post(
        "/accounts/register",
        json={"email": f"{uuid4().hex}@qa.example.test", "password": PASSWORD},
    )
    result.raise_for_status()
    return {"Authorization": "Bearer " + result.json()["token"]}


def checked(http: httpx.Client, method: str, path: str, **kwargs: object) -> httpx.Response:
    response = http.request(method, path, **kwargs)  # type: ignore[arg-type]
    response.raise_for_status()
    return response


def run(base: str) -> None:
    with httpx.Client(base_url=base.rstrip("/") + "/api/v1", timeout=30) as http:
        owner = create_account(http)
        other = create_account(http)
        created = checked(
            http, "POST", "/workspaces", headers=owner, json={"name": "QA concurrent"}
        )
        company = f"/workspaces/{created.json()['id']}"
        assert http.get(company + "/analytics", headers=other).status_code == 404
        assert http.get(company + "/analytics").status_code == 401
        try:
            upload = company + "/imports/revenue"
            params = {
                "filename": "concurrent.csv",
                "mapping": json.dumps({"revenue_id": "id", "date": "date", "revenue": "amount"}),
            }
            preview = checked(
                http, "POST", upload + "/preview", params=params, content=FILE, headers=owner
            ).json()
            params["token"] = preview["preview_token"]

            def confirm() -> dict:
                response = checked(
                    http, "POST", upload + "/confirm", params=params, content=FILE, headers=owner
                )
                return response.json()

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: confirm(), range(2)))
            assert sorted(entry["imported"] for entry in results) == [0, 1]
            assert sum(entry["skipped"] for entry in results) == 1
            context = checked(http, "GET", company + "/analytics", headers=owner).json()
            assert context["metrics"]["total_revenue"]["value"] == 112
            assert http.get(company + "/imports", headers=other).status_code == 404
            print("PASS concurrent Postgres import, tenant isolation, and company revenue")
        finally:
            checked(
                http, "DELETE", company, headers=owner, params={"confirm_name": "QA concurrent"}
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--qa-only", action="store_true", required=True)
    run(parser.parse_args().base_url)
