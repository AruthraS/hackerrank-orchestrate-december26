import argparse
import json

from data.request_loader import RequestLoader
from tools.performance_tool import performance_tool


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case-id",
        default="case_01",
    )

    parser.add_argument(
        "--scored",
        action="store_true",
        help="Load from scored marketing requests",
    )

    args = parser.parse_args()

    loader = RequestLoader()

    request = loader.get_request(
        args.case_id,
        sample=not args.scored,
    )

    print("\nMARKETING REQUEST")
    print("=" * 70)
    print(request.model_dump_json(indent=2))

    results = performance_tool.run(request)

    print("\nPERFORMANCE EVIDENCE")
    print("=" * 70)

    for result in results:

        print(json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ))

    print("\nSUMMARY")
    print("=" * 70)

    for result in results:

        primary = result["primary"]
        secondary = result["secondary"]

        print(
            f"Ad: {result['ad_id']} | "
            f"Scope: {result['scope_id']} | "
            f"Primary: {primary['value']} "
            f"({primary['status']}) | "
            f"Secondary: {secondary['value']} "
            f"({secondary['status']}) | "
            f"Meets limit: {secondary['meets_limit']}"
        )

    print(f"\nTotal ad-scope groups: {len(results)}")


if __name__ == "__main__":
    main()
