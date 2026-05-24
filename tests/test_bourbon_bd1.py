"""
Test: BOURBON Chemical Tanker should get Berth BD1 as #1 recommendation.

Historical ground truth:
  - IMO 9283722, Chemical Tanker, LOA 183.2m, Beam 32.2m, DWT 46921
  - Dec 22: Draft 9.5m → BD1 (Oil Terminal)
  - Nov 14: Draft 10.2m → BD1 (Oil Terminal)
"""
import sys
sys.path.insert(0, ".")

from decision_engine.recommender import recommend_berth


def test_vessel(name, draft):
    vessel = {
        "name": name,
        "loa": 183.20,
        "draft": draft,
        "adraft": draft,
        "beam": 32.224,
        "dwt": 46921,
        "vessel_type": "CHEMICAL TANKER",
        "cargo_type": "Chemical",
        "cargo_tons": 40000,
    }

    print("=" * 70)
    print(f"VESSEL: {name} - LOA 183.2m, Draft {draft}m, Beam 32.2m")
    print("=" * 70)

    options = recommend_berth(vessel, "chennai", top_k=5)

    for opt in options:
        marker = " <<<" if "BD1" in opt.berth_code or "5355" in opt.berth_code else ""
        print(f"  Rank {opt.rank}: {opt.berth_code} ({opt.berth_name}){marker}")
        print(f"    Confidence: {opt.confidence:.1f}%")
        print(f"    Suitability: {opt.suitability_score:.1f}%")
        print(f"    Wait: {opt.expected_wait_hours:.1f}h, Service: {opt.expected_service_hours:.1f}h")
        if opt.pros:
            for p in opt.pros[:3]:
                print(f"    + {p}")
        if opt.cons:
            for c in opt.cons[:2]:
                print(f"    - {c}")
        print()

    top = options[0].berth_code if options else "NONE"
    is_bd1 = "BD1" in top or "5355" in top
    return top, is_bd1


if __name__ == "__main__":
    top1, ok1 = test_vessel("BOURBON (Dec 22, Draft 9.5m)", 9.50)
    print()
    top2, ok2 = test_vessel("BOURBON (Nov 14, Draft 10.2m)", 10.20)

    print("\n" + "=" * 70)
    print(f"Vessel 1 top berth: {top1} {'PASS' if ok1 else 'MISS - Expected BD1'}")
    print(f"Vessel 2 top berth: {top2} {'PASS' if ok2 else 'MISS - Expected BD1'}")
    print("=" * 70)

    # Check if BD1 appears anywhere in recommendations
    for name, draft in [("V1", 9.50), ("V2", 10.20)]:
        vessel = {
            "name": name, "loa": 183.20, "draft": draft, "beam": 32.224,
            "dwt": 46921, "vessel_type": "CHEMICAL TANKER", "cargo_type": "Chemical",
        }
        options = recommend_berth(vessel, "chennai", top_k=10)
        bd1_found = [o for o in options if "BD1" in o.berth_code or "5355" in o.berth_code]
        if bd1_found:
            print(f"  {name}: BD1 found at rank {bd1_found[0].rank}")
        else:
            codes = [o.berth_code for o in options]
            print(f"  {name}: BD1 NOT in recommendations. Available: {codes}")
