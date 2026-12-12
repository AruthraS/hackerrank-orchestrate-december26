import json

from data.request_loader import RequestLoader
from data.repository import repository
from data.brief_loader import brief_loader


def print_section(title: str, data):
    print(f"\n{'=' * 70}")
    print(title)
    print("=" * 70)

    if isinstance(data, str):
        print(data)
    else:
        print(json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str,
        ))


def main():
    loader = RequestLoader()

    # Load marketing requests
    requests = loader.load_all()
    samples = loader.load_samples()

    print_section("DATASET SUMMARY", {
        "total_requests": len(requests),
        "sample_requests": len(samples),
        "campaign_briefs": len(
            brief_loader.list_campaigns()
        ),
    })

    # Select a sample request
    request = loader.get_request(
        "case_01",
        sample=True,
    )

    case_id = request.case_id
    campaign_id = request.campaign_id
    cutoff = request.as_of.isoformat()

    print_section(
        "MARKETING REQUEST",
        request.model_dump(mode="json"),
    )

    # Retrieve campaign brief
    brief = brief_loader.load(campaign_id)

    print_section("CAMPAIGN BRIEF", brief)

    print_section(
        "CAMPAIGN BRIEF SOURCE",
        str(brief_loader.get_path(campaign_id)),
    )

    # Retrieve case scopes
    scopes = repository.get_scopes(case_id)

    print_section("CASE SCOPES", scopes)

    # Retrieve campaign and peer ads
    ads = repository.get_ads(campaign_id)

    print_section("AD VARIANTS", ads)

    # Retrieve historical deliveries
    deliveries = repository.get_deliveries(
        case_id,
        cutoff,
    )

    print_section("DELIVERY REPORTS", deliveries)

    # Retrieve ad-specific limits
    ad_limits = repository.get_ad_limits(
        case_id,
        cutoff,
    )

    print_section("AD LIMITS", ad_limits)

    # Retrieve completed comparison records
    comparisons = repository.get_comparisons(
        case_id,
        cutoff,
    )

    print_section("A/B TEST COMPARISONS", comparisons)

    # Retrieve delivery-level evidence
    for delivery in deliveries:

        delivery_id = delivery["delivery_id"]

        outcomes = repository.get_outcomes(
            delivery_id,
            cutoff,
        )

        secondary_reports = (
            repository.get_secondary_reports(
                delivery_id,
                cutoff,
            )
        )

        video_segments = repository.get_video_segments(
            delivery_id,
            cutoff,
        )

        print_section(
            f"EVIDENCE: {delivery_id}",
            {
                "delivery": delivery,
                "outcomes": outcomes,
                "secondary_reports": secondary_reports,
                "video_segments": video_segments,
            },
        )

    # Integration summary
    print_section("RETRIEVAL SUMMARY", {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": cutoff,
        "scopes": len(scopes),
        "ad_variants": len(ads),
        "deliveries": len(deliveries),
        "ad_limits": len(ad_limits),
        "comparison_records": len(comparisons),
        "status": "SUCCESS",
    })


if __name__ == "__main__":
    main()
