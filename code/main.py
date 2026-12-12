import argparse
import json

from data.request_loader import RequestLoader
from tools.performance_tool import performance_tool
from tools.eligibility_tool import eligibility_tool
from engine.evidence import evidence_engine
from engine.constraints import constraint_engine
from engine.optimizer import budget_optimizer
from schemas.optimization import OptimizationContext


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

    parser.add_argument(
        "--verify-capacity",
        nargs=2,
        action="append",
        default=[],
        metavar=("AD_ID", "SCOPE_ID"),
        help="Explicitly verified capacity units",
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

    performances = evidence_engine.analyze(request)


    results = [
        item.model_dump(mode="json")
        for item in performances
    ]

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

    typed_candidates = constraint_engine.analyze(
        request,
        performances,
    )


    candidates = [
        item.model_dump(mode="json")
        for item in typed_candidates
    ]

    print("\nALLOCATION CANDIDATES")
    print("=" * 70)

    for candidate in candidates:

        print(json.dumps(
            candidate,
            indent=2,
            ensure_ascii=False,
        ))

    print("\nELIGIBILITY SUMMARY")
    print("=" * 70)

    for candidate in candidates:

        print(
            f"Ad: {candidate['ad_id']} | "
            f"Scope: {candidate['scope_id']} | "
            f"Eligible: {candidate['eligible']} | "
            f"Max spend: "
            f"${candidate['max_allocation_usd']:.2f}"
        )

        for reason in candidate["rejection_reasons"]:
            print(f"  Rejected: {reason}")

        for warning in candidate["warnings"]:
            print(f"  Warning: {warning}")

    eligible_count = sum(
        candidate["eligible"]
        for candidate in candidates
    )

    print(
        f"\nEligible candidates: "
        f"{eligible_count}/{len(candidates)}"
    )

    context = OptimizationContext(
        verified_capacity_pairs={
            tuple(pair)
            for pair in args.verify_capacity
        }
    )

    optimization = budget_optimizer.optimize(
        request=request,
        candidates=typed_candidates,
        context=context,
    )

    print("\nOPTIMIZATION RESULT")
    print("=" * 70)

    print(json.dumps(
        optimization.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
    ))

    print("\nOPTIMIZATION SUMMARY")
    print("=" * 70)

    print(f"Status: {optimization.status}")

    for allocation in optimization.allocations:

        print(
            f"Ad: {allocation.ad_id} | "
            f"Scope: {allocation.scope_id} | "
            f"Allocation: "
            f"${allocation.allocation_usd:.2f} | "
            f"Projected outcomes: "
            f"{allocation.projected_outcomes:.2f}"
        )

    print(
        f"\nTotal budget: "
        f"${optimization.budget_usd:.2f}"
    )

    print(
        f"Allocated: "
        f"${optimization.allocated_budget_usd:.2f}"
    )

    print(
        f"Unallocated: "
        f"${optimization.unallocated_budget_usd:.2f}"
    )

    print(
        f"Projected outcomes: "
        f"{optimization.projected_outcomes:.2f}"
    )

    if optimization.projected_cost_per_outcome is not None:

        print(
            f"Projected CPA: "
            f"${optimization.projected_cost_per_outcome:.2f}"
        )

    if optimization.projected_net_value_usd is not None:

        print(
            f"Projected net value: "
            f"${optimization.projected_net_value_usd:.2f}"
        )

if __name__ == "__main__":
    main()
